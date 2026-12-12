#!/usr/bin/env python
"""Search latency for the cross-hardware benchmark, over an already-built index.

Runs every query text through pdf_corpus_search in each mode (hybrid `auto`,
`semantic`, `keyword`) over the folder the timing run indexed: one unmeasured
warm-up pass, then one measured pass. Nothing is scored, so no quality corpus
has to be warmed on the box. Each query's time is split into embedding the
query (the part an accelerator or remote endpoint can change) and the rest.

Run:
  uv run python scripts/hwbench_latency.py --cache-dir C --queries Q.json \
      --out J.json PDF_DIR

Q.json is {"queries": [{"id": ..., "query": ...}, ...]}.
Exit codes: 0 ran, 2 setup error (cache not warm, search error).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

MODES = ("auto", "semantic", "keyword")
TOP_K = 10


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, -(-len(ordered) * q // 100))
    return ordered[int(rank) - 1]


class StageTimer:
    """Wall time spent inside ``module.attr`` while active. The search code
    looks these names up at call time, so wrapping the module attribute
    catches every call. Nested stages are timed independently (the excerpt
    build contains the excerpt embedding)."""

    def __init__(self, module: Any, attr: str):
        self._module = module
        self._attr = attr
        self.seconds = 0.0

    def __enter__(self) -> "StageTimer":
        self._orig = orig = getattr(self._module, self._attr)

        def timed(*args: Any, **kwargs: Any) -> Any:
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - t0

        setattr(self._module, self._attr, timed)
        return self

    def __exit__(self, *exc: Any) -> None:
        setattr(self._module, self._attr, self._orig)

    def take(self) -> float:
        out, self.seconds = self.seconds, 0.0
        return out


class EncodeTimer(StageTimer):
    """Time inside ``pdf_mcp.embedder.encode``: during a search that is the
    excerpt step embedding candidate spans, which an accelerator speeds up."""

    def __init__(self, module: Any = None):
        if module is None:
            from pdf_mcp import embedder as module
        super().__init__(module, "encode")


# Stages of one corpus search, by the part of the hardware that runs them.
# GPU-able: query_embed_s + excerpt_embed_s. CPU only: keyword_s, the vector
# scan (numpy over cached vectors), and the rest of the excerpt build.
STAGES = (
    ("keyword_s", "_corpus_keyword_arm"),
    ("vector_scan_s", "_corpus_semantic_scores"),
    ("excerpt_build_s", "_finalize_corpus_matches"),
)


def split_query(total: float, parts: dict[str, float]) -> dict[str, float]:
    """One query's breakdown: GPU-able (query and excerpt embedding) vs CPU
    (keyword arm, vector scan, excerpt build minus its embedding, other)."""
    excerpt_cpu = max(0.0, parts["excerpt_build_s"] - parts["excerpt_embed_s"])
    gpu = parts["query_embed_s"] + parts["excerpt_embed_s"]
    cpu_named = parts["keyword_s"] + parts["vector_scan_s"] + excerpt_cpu
    return {
        "s": round(total, 4),
        **{k: round(v, 4) for k, v in parts.items()},
        "embedding_s": round(gpu, 4),
        "other_s": round(max(0.0, total - gpu - cpu_named), 4),
    }


def summarize(
    times: list[float], embed: list[float], excerpt: list[float] | None = None
) -> dict[str, Any]:
    excerpt = excerpt or [0.0] * len(times)
    rest = [t - e - x for t, e, x in zip(times, embed, excerpt)]
    return {
        "queries": len(times),
        "p50_s": round(percentile(times, 50), 4),
        "p95_s": round(percentile(times, 95), 4),
        "p99_s": round(percentile(times, 99), 4),
        "max_s": round(max(times), 4),
        "mean_s": round(statistics.fmean(times), 4),
        "query_embed_mean_s": round(statistics.fmean(embed), 4),
        "excerpt_embed_mean_s": round(statistics.fmean(excerpt), 4),
        "rest_p50_s": round(percentile(rest, 50), 4),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--queries", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--warmup-passes", type=int, default=1)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    os.environ["PDF_MCP_CACHE_DIR"] = args.cache_dir
    os.environ.setdefault("PDF_MCP_CACHE_TTL", "8760")
    os.environ.setdefault("PDF_MCP_BACKGROUND_EMBED", "0")

    from bench_env import environment
    from benchmark_corpus_modes import QueryEmbedTimer

    from pdf_mcp import _core
    from pdf_mcp.server import pdf_corpus_search
    from pdf_mcp.tools import corpus_tools

    if not str(_core.cache.db_path).startswith(str(Path(args.cache_dir))):
        print(f"ERROR: cache opened at {_core.cache.db_path}")
        return 2
    paths = sorted(glob.glob(os.path.join(args.folder, "*.pdf")))
    queries = json.loads(Path(args.queries).read_text())["queries"]

    results: dict[str, Any] = {}
    for mode in MODES:
        for _ in range(args.warmup_passes):
            for q in queries:
                pdf_corpus_search(paths, q["query"], mode=mode, top_k=TOP_K)
        times: list[float] = []
        embed: list[float] = []
        excerpt: list[float] = []
        rows: list[dict[str, Any]] = []
        reported: set[str] = set()
        for q in queries:
            stages = [StageTimer(corpus_tools, attr) for _, attr in STAGES]
            with QueryEmbedTimer() as qt, EncodeTimer() as et, ExitStack() as st:
                for t in stages:
                    st.enter_context(t)
                t0 = time.perf_counter()
                res = pdf_corpus_search(paths, q["query"], mode=mode, top_k=TOP_K)
                times.append(time.perf_counter() - t0)
            embed.append(qt.take())
            excerpt.append(et.take())
            parts = {name: t.take() for (name, _), t in zip(STAGES, stages)}
            parts["query_embed_s"] = embed[-1]
            parts["excerpt_embed_s"] = excerpt[-1]
            rows.append({"id": q.get("id"), **split_query(times[-1], parts)})
            if "error" in res:
                print(f"ERROR {mode} {q.get('id')}: {res['error']}")
                return 2
            reported.add(res.get("search_mode", "?"))
        results[mode] = dict(
            summarize(times, embed, excerpt),
            search_mode=sorted(reported),
            # per query, in query order: the tail cannot be read from p95 alone
            stage_means={
                k: round(statistics.fmean(r[k] for r in rows), 4)
                for k in rows[0]
                if k.endswith("_s") and k != "s"
            },
            per_query=rows,
        )
        shown = {k: v for k, v in results[mode].items() if k != "per_query"}
        print(f"{mode:9s} {json.dumps(shown)}", flush=True)

    Path(args.out).write_text(
        json.dumps(
            {
                "label": args.label,
                "docs": len(paths),
                "warmup_passes": args.warmup_passes,
                "top_k": TOP_K,
                "modes": results,
                "environment": environment(),
            },
            indent=1,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
