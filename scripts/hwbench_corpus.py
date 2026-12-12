#!/usr/bin/env python
"""Timing corpus for the cross-hardware indexing benchmark.

  pick         seeded pick of public PDFs (SEC 10-K filings plus arXiv
               distractors) up to about --target-pages, plus --held docs
               near the median page count held back for the incremental
               re-index test; writes a manifest with sha256 and page counts.
  materialize  copy the manifest's PDFs into OUT/corpus and OUT/held,
               verifying each sha256, so the folder can be shipped to a box.
  verify       check a materialized folder against the manifest (exit 2 on
               any missing file or digest mismatch).

Every PDF is a public filing or an arXiv paper that the fetch scripts
download; nothing here redistributes them.

Run:
  uv run python scripts/hwbench_corpus.py pick --out M.json
  uv run python scripts/hwbench_corpus.py materialize M.json OUT
  python3 scripts/hwbench_corpus.py verify M.json OUT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
TENK_DIR = "benchmark_data/.financial_pdfs"
ARXIV_DIR = "benchmark_data/.corpus_distractors"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def page_count(path: Path) -> int:
    import pypdfium2

    doc = pypdfium2.PdfDocument(str(path))
    try:
        return len(doc)
    finally:
        doc.close()


def pick(
    tenk: list[dict[str, Any]],
    arxiv: list[dict[str, Any]],
    *,
    seed: int,
    n_tenk: int,
    target_pages: int,
    n_held: int,
) -> list[dict[str, Any]]:
    """Seeded pick. Each candidate is {"path", "pages"}; returns the chosen
    docs with a "set" ("10k" or "arxiv") and a "held" flag.

    The held docs come from the arXiv pool, nearest the pool's median page
    count, so the incremental test adds typical files, and they do not count
    toward target_pages."""
    rng = random.Random(seed)
    tenk = sorted(tenk, key=lambda d: d["path"])
    arxiv = sorted(arxiv, key=lambda d: d["path"])
    chosen = [dict(d, set="10k", held=False) for d in rng.sample(tenk, n_tenk)]
    pool = arxiv[:]
    rng.shuffle(pool)
    pages = sorted(d["pages"] for d in pool)
    median = pages[len(pages) // 2]
    by_median = sorted(pool, key=lambda d: (abs(d["pages"] - median), d["path"]))
    held = by_median[:n_held]
    held_paths = {d["path"] for d in held}
    total = sum(d["pages"] for d in chosen)
    for d in pool:
        if total >= target_pages:
            break
        if d["path"] in held_paths:
            continue
        chosen.append(dict(d, set="arxiv", held=False))
        total += d["pages"]
    chosen += [dict(d, set="arxiv", held=True) for d in held]
    return chosen


def cmd_pick(args: argparse.Namespace) -> int:
    def scan(rel: str) -> list[dict[str, Any]]:
        return [
            {"path": str(p.relative_to(REPO)), "pages": page_count(p)}
            for p in sorted((REPO / rel).glob("*.pdf"))
        ]

    docs = pick(
        scan(TENK_DIR),
        scan(ARXIV_DIR),
        seed=args.seed,
        n_tenk=args.n_10k,
        target_pages=args.target_pages,
        n_held=args.held,
    )
    for d in docs:
        d["sha256"] = sha256(REPO / d["path"])
    main = [d for d in docs if not d["held"]]
    manifest = {
        "description": "Timing corpus for the cross-hardware indexing benchmark.",
        "seed": args.seed,
        "target_pages": args.target_pages,
        "docs_main": len(main),
        "pages_main": sum(d["pages"] for d in main),
        "docs_held": len(docs) - len(main),
        "pages_held": sum(d["pages"] for d in docs if d["held"]),
        "docs": docs,
    }
    Path(args.out).write_text(json.dumps(manifest, indent=1) + "\n")
    print(
        f"{manifest['docs_main']} docs / {manifest['pages_main']} pages,"
        f" held {manifest['docs_held']} / {manifest['pages_held']} -> {args.out}"
    )
    return 0


def _dest(out: Path, d: dict[str, Any]) -> Path:
    return out / ("held" if d["held"] else "corpus") / Path(d["path"]).name


def cmd_materialize(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    out = Path(args.out)
    for d in manifest["docs"]:
        src = REPO / d["path"]
        if sha256(src) != d["sha256"]:
            print(f"ERROR: digest mismatch {src}")
            return 2
        dst = _dest(out, d)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    print(f"copied {len(manifest['docs'])} PDFs to {out}")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    manifest = json.loads(Path(args.manifest).read_text())
    out = Path(args.out)
    bad = [
        str(_dest(out, d))
        for d in manifest["docs"]
        if not _dest(out, d).exists() or sha256(_dest(out, d)) != d["sha256"]
    ]
    extra = {p.name for p in (out / "corpus").glob("*.pdf")} - {
        Path(d["path"]).name for d in manifest["docs"] if not d["held"]
    }
    if bad or extra:
        print(f"ERROR: bad or missing {bad[:5]}, unexpected {sorted(extra)[:5]}")
        return 2
    print(f"ok: {len(manifest['docs'])} PDFs match the manifest")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--n-10k", type=int, default=6)
    p.add_argument("--target-pages", type=int, default=3000)
    p.add_argument("--held", type=int, default=10)
    m = sub.add_parser("materialize")
    m.add_argument("manifest")
    m.add_argument("out")
    v = sub.add_parser("verify")
    v.add_argument("manifest")
    v.add_argument("out")
    args = ap.parse_args(argv)
    return {"pick": cmd_pick, "materialize": cmd_materialize, "verify": cmd_verify}[
        args.cmd
    ](args)


if __name__ == "__main__":
    sys.exit(main())
