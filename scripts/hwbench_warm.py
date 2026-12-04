#!/usr/bin/env python
"""Time one indexing run for the cross-hardware benchmark.

Does what `pdf-mcp-warm` does (corpus.warm_docs with no budget, embeddings
and sections on) but records the split `pdf-mcp-warm` throws away: import,
model load, the warm itself, and inside it embedding seconds versus the rest
(extraction, chunking, cache writes). Exits 2 unless the active embedding
path is the one --arm names, so a silent fallback (CUDA to CPU, or a remote
endpoint that failed its startup check) can never be timed as the arm.

Run:
  uv run python scripts/hwbench_warm.py --arm cpu --cache-dir C --out J.json PDF_DIR
  uv run python scripts/hwbench_warm.py --arm cuda --check-only

--check-only loads the model (or runs the remote startup check), prints the
active path and exits 0 or 2 without indexing: the box runs it as a setup
step, so a wrong path fails setup instead of every measured step.

Exit codes: 0 every doc indexed, 1 some doc skipped or unprocessed,
2 wrong active path or setup error.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

ARMS = ("cpu", "cuda", "remote")


def active_path(remote: bool, providers: list[str]) -> str:
    """Which embedding path is really in use: remote, cuda or cpu."""
    if remote:
        return "remote"
    return "cuda" if providers[:1] == ["CUDAExecutionProvider"] else "cpu"


def unit_count(db_path: Path) -> int:
    """Embedding units (rows of page_embeddings) in a cache database."""
    import sqlite3

    con = sqlite3.connect(str(db_path))
    try:
        return int(con.execute("SELECT COUNT(*) FROM page_embeddings").fetchone()[0])
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    t_start = time.perf_counter()
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--cache-dir")
    ap.add_argument("--out")
    ap.add_argument("--label", default="")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args(argv)
    if not args.check_only and not (args.folder and args.cache_dir and args.out):
        ap.error("folder, --cache-dir and --out are required unless --check-only")
    if args.cache_dir:
        os.environ["PDF_MCP_CACHE_DIR"] = args.cache_dir
    os.environ.setdefault("PDF_MCP_BACKGROUND_EMBED", "0")

    from bench_env import environment

    from pdf_mcp import corpus, embedder, remote_embedding_check
    from pdf_mcp.cache import PDFCache
    from pdf_mcp.config import PDFConfig

    t_import = time.perf_counter() - t_start

    cfg = PDFConfig()
    setup = remote_embedding_check.configure_remote_backend(cfg)
    model = cfg.embedding_model
    t0 = time.perf_counter()
    embedder.encode(["warm-up one", "warm-up two"], model)
    t_model = time.perf_counter() - t0

    remote = embedder._remote_spec is not None
    providers = [] if remote else embedder._providers(embedder._get_model(model))
    active = active_path(remote, providers)
    if active != args.arm:
        print(f"ERROR: arm {args.arm} but the active path is {active} {providers}")
        return 2
    if args.check_only:
        check = getattr(setup.check_result, "reason", None)
        print(json.dumps({"active": active, "providers": providers, "check": check}))
        return 0

    files = sorted(glob.glob(os.path.join(args.folder, "*.pdf")))
    res = corpus.resolve_corpus(files, recursive=False, check_path=cfg.check_path)
    if "error" in res:
        print(f"ERROR: {res['error']}")
        return 2
    cache = PDFCache(cache_dir=Path(args.cache_dir), ttl_hours=100 * 8760)
    if not str(cache.db_path).startswith(str(Path(args.cache_dir))):
        print(f"ERROR: cache opened at {cache.db_path}, not {args.cache_dir}")
        return 2

    def _embed(texts: list[str]) -> list[bytes]:
        return [v.tobytes() for v in embedder.encode(texts, model)]

    units_before = unit_count(cache.db_path)
    t0 = time.perf_counter()
    warm = corpus.warm_docs(
        res["files"],
        budget_seconds=float("inf"),
        cache=cache,
        embeddings=True,
        model_name=model,
        embed=_embed,
        sections=True,
    )
    t_warm = time.perf_counter() - t0
    stats: dict[str, Any] = warm["embed_stats"]
    out = {
        "label": args.label,
        "arm": args.arm,
        "active": active,
        "providers": providers,
        "remote_check": getattr(setup.check_result, "reason", None),
        "model": model,
        "docs": len(res["files"]),
        "skipped": len(res["skipped"]) + len(warm["skipped"]),
        "unprocessed": len(warm["unprocessed"]),
        "warmed_this_call": warm["warmed_this_call"],
        "import_s": round(t_import, 2),
        "model_load_s": round(t_model, 2),
        "warm_s": round(t_warm, 2),
        "embed_s": stats["seconds"],
        "embed_pages": stats["pages"],
        "embed_units": unit_count(cache.db_path) - units_before,
        "non_embed_s": round(t_warm - stats["seconds"], 2),
        "total_s": round(time.perf_counter() - t_start, 2),
        "cpu_count": os.cpu_count(),
        "environment": environment(),
    }
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "environment"}))
    return 0 if out["unprocessed"] == 0 and out["skipped"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
