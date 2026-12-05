#!/usr/bin/env python
"""A minimal OpenAI-compatible /v1/embeddings server for bge-small.

Serves BAAI/bge-small-en-v1.5 the way local fastembed does (CLS pooling,
L2-normalised, 512-token limit) so pdf-mcp's remote backend
(`[embedding].backend = "openai"`) passes its startup cosine check and
writes the same vectors as the CPU path. Built for the cross-hardware
benchmark's Inferentia2 arm; the torch backend is the local rehearsal of the
same code path.

  compile  trace the model for every (batch, sequence) bucket with
           torch_neuronx (fp32: --auto-cast none) and save the traces.
           Neuron runs fixed shapes, so this is setup, not indexing.
  serve    load the traces (or, with --backend torch, the plain model on
           cpu or cuda) and answer POST /v1/embeddings and GET /health.

Every request is tokenised with the model's own tokenizer and cut to 512
tokens (pdf-mcp already cuts, this is the server's own guard: an over-long
input must never fail). Texts are sorted by length and packed into rows of
the compiled batch size; each pack is padded to the smallest sequence
bucket that holds its longest text. Padding is masked, so a padded row
gives the vector an unpadded one would.

Only the standard library is imported at module level: the server runs in
the Neuron SDK's own venv, and the tests import this file without torch.

Run:
  python scripts/hwbench_embed_server.py compile --out DIR
  python scripts/hwbench_embed_server.py serve --backend neuron --model-dir DIR
  python scripts/hwbench_embed_server.py serve --backend torch --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Sequence

MODEL_ID = "BAAI/bge-small-en-v1.5"
MAX_TOKENS = 512
BUCKETS = (64, 128, 256, 512)
CORE_BATCH = 8  # rows per NeuronCore per call
META = "meta.json"

Tokenize = Callable[[list[str]], list[list[int]]]


# ---------------------------------------------------------------- pure logic


def clip_ids(ids: list[int], max_len: int, sep_id: int) -> list[int]:
    """Cut a token-id list to max_len, keeping the closing [SEP]."""
    if len(ids) <= max_len:
        return ids
    return ids[: max_len - 1] + [sep_id]


def plan(
    lengths: Sequence[int], rows: int, buckets: Sequence[int]
) -> list[tuple[list[int], int]]:
    """Group text indices into packs of at most `rows`, longest first, each
    with the smallest bucket that holds its longest text. Sorting by length
    keeps short texts from being padded to a long neighbour's bucket."""
    order = sorted(range(len(lengths)), key=lambda i: (-lengths[i], i))
    packs = []
    for start in range(0, len(order), rows):
        idx = order[start : start + rows]
        longest = max(lengths[i] for i in idx)
        fits = [b for b in buckets if b >= longest]
        if not fits:
            raise ValueError(f"{longest} tokens exceed the largest bucket")
        packs.append((idx, min(fits)))
    return packs


def pack(
    id_lists: Sequence[list[int]], idx: Sequence[int], rows: int, seq: int, pad_id: int
) -> tuple[Any, Any]:
    """(rows, seq) int64 ids and attention mask; rows past len(idx) are dummy
    rows (one [PAD] token, masked in) whose outputs are dropped."""
    import numpy as np

    ids = np.full((rows, seq), pad_id, dtype=np.int64)
    mask = np.zeros((rows, seq), dtype=np.int64)
    for r, i in enumerate(idx):
        toks = id_lists[i]
        ids[r, : len(toks)] = toks
        mask[r, : len(toks)] = 1
    mask[len(idx) :, 0] = 1  # an all-zero mask row can produce NaN
    return ids, mask


def cls_pool(hidden: Any) -> Any:
    """bge-small pooling, as fastembed does it: the [CLS] token's state."""
    return hidden[:, 0]


def l2_normalize(vecs: Any) -> Any:
    import numpy as np

    vecs = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.clip(norms, 1e-12, None)


class Embedder:
    """Tokenise, bucket, run, pool, normalise. `run(ids, mask)` takes
    (rows, seq) int64 arrays and returns the (rows, dim) CLS states."""

    def __init__(
        self,
        tokenize: Tokenize,
        run: Callable[[Any, Any], Any],
        rows: int,
        buckets: Sequence[int],
        pad_id: int,
        sep_id: int,
    ):
        self.tokenize = tokenize
        self.run = run
        self.rows = rows
        self.buckets = tuple(buckets)
        self.pad_id = pad_id
        self.sep_id = sep_id
        self.lock = threading.Lock()  # one device call at a time

    def embed(self, texts: list[str]) -> tuple[Any, int]:
        import numpy as np

        ids = [
            clip_ids(t, max(self.buckets), self.sep_id) for t in self.tokenize(texts)
        ]
        lengths = [len(t) for t in ids]
        out: list[Any] = [None] * len(texts)
        for idx, seq in plan(lengths, self.rows, self.buckets):
            a, m = pack(ids, idx, self.rows, seq, self.pad_id)
            with self.lock:
                cls = np.asarray(self.run(a, m), dtype=np.float32)
            for r, i in enumerate(idx):
                out[i] = cls[r]
        return l2_normalize(np.stack(out)), sum(lengths)


def parse_request(body: bytes) -> list[str]:
    """The `input` of an OpenAI embeddings request, as a list of strings."""
    req = json.loads(body)
    texts = req.get("input") if isinstance(req, dict) else None
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts:
        raise ValueError("'input' must be a string or a non-empty list of strings")
    if not all(isinstance(t, str) for t in texts):
        raise ValueError("every 'input' item must be a string")
    return texts


def response_body(vecs: Any, model: str, tokens: int) -> dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"object": "embedding", "index": i, "embedding": [float(x) for x in v]}
            for i, v in enumerate(vecs)
        ],
        "model": model,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }


def make_handler(embedder: Embedder, info: dict[str, Any]) -> type:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802 - http.server API
            if self.path.rstrip("/") in ("/health", "/v1/models"):
                self._send(200, {"ok": True, **info})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802 - http.server API
            if self.path.rstrip("/") != "/v1/embeddings":
                self._send(404, {"error": {"message": "not found"}})
                return
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                texts = parse_request(body)
            except ValueError as exc:  # includes json.JSONDecodeError
                self._send(400, {"error": {"message": str(exc)}})
                return
            try:
                vecs, tokens = embedder.embed(texts)
            except Exception as exc:  # noqa: BLE001 - reported to the client
                self._send(500, {"error": {"message": repr(exc)}})
                return
            self._send(200, response_body(vecs, info["model"], tokens))

        def log_message(self, fmt: str, *args: Any) -> None:
            pass  # one line per request would drown the box's log

    return Handler


# ------------------------------------------------------------- model backends


def _tokenizer(model_id: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_id)


def _hf_tokenize(tok: Any) -> Tokenize:
    def tokenize(texts: list[str]) -> list[list[int]]:
        enc = tok(texts, truncation=True, max_length=MAX_TOKENS)
        return [list(x) for x in enc["input_ids"]]

    return tokenize


def _cls_module(model_id: str) -> Any:
    """bge-small as one-input torch module: (rows, 2, seq) ids+mask -> CLS.
    One stacked input keeps torch_neuronx.DataParallel's split simple."""
    import torch
    from transformers import AutoModel

    # fp32 is the default dtype. Eager attention: plain matmuls trace into
    # every backend, where SDPA's fused kernel may not lower on Neuron.
    model = AutoModel.from_pretrained(model_id, attn_implementation="eager")
    model.eval()

    class Cls(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = model

        def forward(self, x: Any) -> Any:
            ids, mask = x[:, 0], x[:, 1]
            out = self.model(
                input_ids=ids,
                attention_mask=mask,
                token_type_ids=torch.zeros_like(ids),
                return_dict=False,
            )
            return cls_pool(out[0])

    return Cls().eval()


def cmd_compile(args: argparse.Namespace) -> int:
    import torch
    import torch_neuronx

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    module = _cls_module(args.model)
    _tokenizer(args.model).save_pretrained(out / "tokenizer")
    meta: dict[str, Any] = {
        "model": args.model,
        "core_batch": args.core_batch,
        "buckets": list(args.buckets),
        "compiler_args": args.compiler_args,
        "torch": torch.__version__,
        "torch_neuronx": getattr(torch_neuronx, "__version__", "?"),
        "compile_s": {},
    }
    for seq in args.buckets:
        example = torch.zeros((args.core_batch, 2, seq), dtype=torch.int64)
        example[:, 1, 0] = 1
        t0 = time.perf_counter()
        trace = torch_neuronx.trace(
            module,
            example,
            compiler_args=args.compiler_args.split(),
            compiler_workdir=str(out / f"work_{seq}"),
        )
        torch.jit.save(trace, str(out / f"bge_b{args.core_batch}_s{seq}.pt"))
        meta["compile_s"][str(seq)] = round(time.perf_counter() - t0, 1)
        print(f"compiled seq {seq} in {meta['compile_s'][str(seq)]} s", flush=True)
    (out / META).write_text(json.dumps(meta, indent=1) + "\n")
    return 0


def _neuron_embedder(model_dir: Path, cores: int) -> tuple[Embedder, dict[str, Any]]:
    import numpy as np
    import torch
    import torch_neuronx

    meta = json.loads((model_dir / META).read_text())
    b = int(meta["core_batch"])
    models = {}
    for seq in meta["buckets"]:
        trace = torch.jit.load(str(model_dir / f"bge_b{b}_s{seq}.pt"))
        if cores > 1:
            dp = torch_neuronx.DataParallel(trace, device_ids=list(range(cores)), dim=0)
            dp.disable_dynamic_batching()
            models[int(seq)] = dp
        else:
            models[int(seq)] = trace

    def run(ids: Any, mask: Any) -> Any:
        x = torch.from_numpy(np.stack([ids, mask], axis=1))
        with torch.no_grad():
            return models[ids.shape[1]](x).numpy()

    tok = _tokenizer(str(model_dir / "tokenizer"))
    emb = Embedder(
        _hf_tokenize(tok),
        run,
        rows=b * cores,
        buckets=meta["buckets"],
        pad_id=tok.pad_token_id,
        sep_id=tok.sep_token_id,
    )
    info = {**meta, "backend": "neuron", "cores": cores, "rows_per_call": b * cores}
    return emb, info


def _torch_embedder(
    model_id: str, device: str, rows: int
) -> tuple[Embedder, dict[str, Any]]:
    """The same pipeline on plain torch, fixed shapes and all: the local
    rehearsal of the Neuron path (and a usable cuda server)."""
    import numpy as np
    import torch

    module = _cls_module(model_id).to(device)

    def run(ids: Any, mask: Any) -> Any:
        x = torch.from_numpy(np.stack([ids, mask], axis=1)).to(device)
        with torch.no_grad():
            return module(x).float().cpu().numpy()

    tok = _tokenizer(model_id)
    emb = Embedder(
        _hf_tokenize(tok),
        run,
        rows=rows,
        buckets=BUCKETS,
        pad_id=tok.pad_token_id,
        sep_id=tok.sep_token_id,
    )
    info = {
        "model": model_id,
        "backend": f"torch-{device}",
        "torch": torch.__version__,
        "rows_per_call": rows,
        "buckets": list(BUCKETS),
    }
    return emb, info


def cmd_serve(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    if args.backend == "neuron":
        emb, info = _neuron_embedder(Path(args.model_dir), args.cores)
    else:
        emb, info = _torch_embedder(args.model, args.device, args.rows)
    # Run every bucket once before reporting healthy: a broken trace or a
    # runtime that cannot load must fail here, not inside the first warm.
    for seq in emb.buckets:
        emb.embed(["warm up " * max(1, seq // 3 - 2)])
    info["load_s"] = round(time.perf_counter() - t0, 1)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(emb, info))
    print(f"serving {json.dumps(info)} on {args.host}:{args.port}", flush=True)
    server.serve_forever()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("--out", required=True)
    c.add_argument("--model", default=MODEL_ID)
    c.add_argument("--core-batch", type=int, default=CORE_BATCH)
    c.add_argument("--buckets", type=int, nargs="+", default=list(BUCKETS))
    # fp32 end to end: neuronx-cc's default auto-casts matmuls to bf16, which
    # would likely miss the 0.999 cosine bar and fall back to CPU.
    c.add_argument("--compiler-args", default="--auto-cast none")
    s = sub.add_parser("serve")
    s.add_argument("--backend", choices=("neuron", "torch"), required=True)
    s.add_argument("--model-dir", help="compile --out (neuron)")
    s.add_argument("--cores", type=int, default=2, help="NeuronCores (neuron)")
    s.add_argument("--model", default=MODEL_ID, help="(torch)")
    s.add_argument("--device", default="cpu", help="(torch) cpu or cuda")
    s.add_argument("--rows", type=int, default=2 * CORE_BATCH, help="(torch)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8090)
    args = ap.parse_args(argv)
    if args.cmd == "serve" and args.backend == "neuron" and not args.model_dir:
        ap.error("--backend neuron needs --model-dir")
    return cmd_compile(args) if args.cmd == "compile" else cmd_serve(args)


if __name__ == "__main__":
    sys.exit(main())
