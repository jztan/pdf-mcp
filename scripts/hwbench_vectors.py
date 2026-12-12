#!/usr/bin/env python
"""Vector check for the cross-hardware benchmark: same vectors as the Mac?

  sample   draw a seeded sample of embedding units (the exact texts pdf-mcp
           embeds: whole page plus its windows) from a warm cache, written to
           a JSON file. The file holds document text: keep it out of any repo.
  encode   embed the sample with this machine's active embedding path and
           save the vectors (.npy); with --ref, also report the cosine of each
           vector against the reference vectors (minimum, mean, and how many
           fall below the product's own 0.999 bar).

Arms that run the same model file as the reference (CPU and CUDA ONNX) only
need this check; arms with a different engine also get the graded quality run.

Run:
  uv run python scripts/hwbench_vectors.py sample --cache-dir C --out U.json
  uv run python scripts/hwbench_vectors.py encode U.json --out V.npy \
      [--ref R.npy --json J.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

THRESHOLD = 0.999


def cosine_report(vecs: Any, ref: Any, threshold: float = THRESHOLD) -> dict:
    import numpy as np

    if vecs.shape != ref.shape:
        raise ValueError(f"shape {vecs.shape} != reference {ref.shape}")
    a = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)
    b = ref / np.linalg.norm(ref, axis=1, keepdims=True)
    cos = (a * b).sum(axis=1)
    return {
        "units": int(len(cos)),
        "min": round(float(cos.min()), 6),
        "mean": round(float(cos.mean()), 6),
        "below_threshold": int((cos < threshold).sum()),
        "threshold": threshold,
    }


def cmd_sample(args: argparse.Namespace) -> int:
    from pdf_mcp.extractor import page_embedding_units

    con = sqlite3.connect(str(Path(args.cache_dir) / "cache.db"))
    rows = con.execute(
        "SELECT file_path, page_num, text FROM page_text"
        " WHERE ocr_lang = '' ORDER BY file_path, page_num"
    ).fetchall()
    con.close()
    units = [u for _, _, text in rows for u in page_embedding_units(text)]
    if len(units) < args.n:
        print(f"ERROR: only {len(units)} units in the cache")
        return 2
    texts = random.Random(args.seed).sample(units, args.n)
    Path(args.out).write_text(
        json.dumps({"seed": args.seed, "pool": len(units), "texts": texts})
    )
    print(f"sampled {args.n} of {len(units)} units -> {args.out}")
    return 0


def cmd_encode(args: argparse.Namespace) -> int:
    import time

    import numpy as np

    from pdf_mcp import embedder, remote_embedding_check
    from pdf_mcp.config import PDFConfig

    cfg = PDFConfig()
    remote_embedding_check.configure_remote_backend(cfg)
    texts = json.loads(Path(args.units).read_text())["texts"]
    t0 = time.perf_counter()
    vecs = np.asarray(embedder.encode(texts, cfg.embedding_model), dtype=np.float32)
    secs = time.perf_counter() - t0
    np.save(args.out, vecs)
    out: dict[str, Any] = {"units": len(texts), "encode_s": round(secs, 2)}
    if args.ref:
        out["cosine"] = cosine_report(vecs, np.load(args.ref))
    print(json.dumps(out))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    if args.ref and out["cosine"]["below_threshold"]:
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--cache-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=2000)
    s.add_argument("--seed", type=int, default=2026)
    e = sub.add_parser("encode")
    e.add_argument("units")
    e.add_argument("--out", required=True)
    e.add_argument("--ref")
    e.add_argument("--json")
    args = ap.parse_args(argv)
    return cmd_sample(args) if args.cmd == "sample" else cmd_encode(args)


if __name__ == "__main__":
    sys.exit(main())
