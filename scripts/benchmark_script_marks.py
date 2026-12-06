"""Keyword benchmark for scripts that use combining marks (Indic, Arabic, Hebrew).

Two arms, both keyword mode through ``PDFCache.search_fts`` on a fresh cache
directory (never the user's cache):

- synthetic: cache-level pages and queries from
  ``benchmark_data/script_marks/synthetic.json`` (no PDF rendering). Gated:
  no false positives on trap and negative queries, every exact, in-run and
  cross query finds a gold page.
- real: pinned PDFs listed in ``real_manifest.json`` (url + sha256), text
  extracted with the shipped backend. Truth is computed: the pages whose
  extracted text contains the word as a literal substring. Documents marked
  ``gated`` must match that truth exactly; the rest are reported only.

Exit codes: 0 pass bar met, 1 bar missed, 2 setup error (missing link,
sha256 mismatch, unreadable file).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sqlite3
import sys
import tempfile
from pathlib import Path
from typing import Any

from pdf_mcp.cache import PDFCache

DATA_DIR = Path(__file__).resolve().parent.parent / "benchmark_data" / "script_marks"

_PRESENTATION_RANGES = ((0xFB50, 0xFDFF), (0xFE70, 0xFEFF), (0xFB1D, 0xFB4F))
_HIT_KINDS = ("exact", "inrun", "cross")
_FP_KINDS = ("trap", "negative")


class SetupError(Exception):
    """Corpus or environment problem: exit 2, never a quality verdict."""


def presentation_form_chars(text: str) -> int:
    """Count Arabic/Hebrew presentation-form codepoints in *text*."""
    return sum(
        1 for ch in text if any(lo <= ord(ch) <= hi for lo, hi in _PRESENTATION_RANGES)
    )


def _touch_pdf(directory: Path, name: str) -> str:
    path = directory / f"{name}.pdf"
    path.write_bytes(b"%PDF-1.4\n")
    return str(path)


def _search_pages(cache: PDFCache, path: str, query: str, n_pages: int) -> list[int]:
    rows = cache.search_fts(path, query, max(n_pages, 1), 120, allow_or_fallback=False)
    return [int(r["page"]) for r in rows]


def run_synthetic(spec: dict[str, Any], work_dir: Path) -> dict[str, Any]:
    """Score the synthetic arm on a fresh cache under *work_dir*."""
    cache = PDFCache(cache_dir=work_dir / "cache_synthetic", ttl_hours=8760)
    docs_dir = work_dir / "docs_synthetic"
    docs_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for name, pages in spec["docs"].items():
        paths[name] = _touch_pdf(docs_dir, name)
        for i, text in enumerate(pages):
            cache.save_page_text(paths[name], i, text)

    rows = []
    totals = {f"{k}_queries": 0 for k in _HIT_KINDS}
    totals.update({f"{k}_queries_hit": 0 for k in _HIT_KINDS})
    totals.update({f"{k}_false_positives": 0 for k in _FP_KINDS})
    for q in spec["queries"]:
        n_pages = len(spec["docs"][q["doc"]])
        returned = _search_pages(cache, paths[q["doc"]], q["query"], n_pages)
        gold = set(q["gold_pages"])
        hit = bool(gold & set(returned))
        false_positives = len([p for p in returned if p not in gold])
        kind = q["kind"]
        if kind in _HIT_KINDS:
            totals[f"{kind}_queries"] += 1
            totals[f"{kind}_queries_hit"] += int(hit)
        else:
            totals[f"{kind}_false_positives"] += false_positives
        rows.append(
            {
                "id": q["id"],
                "kind": kind,
                "returned": returned,
                "gold": sorted(gold),
                "hit": hit,
                "false_positives": false_positives,
            }
        )
    return {**totals, "rows": rows}


def verify_manifest(manifest_path: Path, pdf_dir: Path) -> list[dict[str, Any]]:
    """Return manifest docs after checking each file's sha256; SetupError if not."""
    if not manifest_path.exists():
        raise SetupError(f"missing {manifest_path}")
    docs = json.loads(manifest_path.read_text("utf-8"))["docs"]
    for doc in docs:
        path = pdf_dir / doc["file"]
        if not path.exists():
            raise SetupError(f"missing PDF {path} (fetch from {doc['url']})")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != doc["sha256"]:
            raise SetupError(f"sha256 mismatch for {path}: {digest}")
    return docs


def _extract_pages(path: Path) -> list[str]:
    from pdf_mcp import docopen
    from pdf_mcp.extractor import extract_text_from_page

    doc = docopen.open_pdf(str(path))
    try:
        return [extract_text_from_page(doc[i]) for i in range(len(doc))]
    finally:
        doc.close()


def run_real(data_dir: Path, work_dir: Path) -> dict[str, Any]:
    """Score the real arm: search results against literal-substring truth."""
    pdf_dir = data_dir / "pdfs"
    docs = verify_manifest(data_dir / "real_manifest.json", pdf_dir)
    words = json.loads((data_dir / "real_queries.json").read_text("utf-8"))["words"]
    cache = PDFCache(cache_dir=work_dir / "cache_real", ttl_hours=8760)
    per_doc = []
    gated_deviations = 0
    for doc in docs:
        pages = _extract_pages(pdf_dir / doc["file"])
        stand_in = _touch_pdf(work_dir, doc["id"])
        for i, text in enumerate(pages):
            cache.save_page_text(stand_in, i, text)
        rows = []
        deviations = 0
        for word in words.get(doc["id"], []):
            truth = sorted(i + 1 for i, text in enumerate(pages) if word in text)
            returned = sorted(_search_pages(cache, stand_in, word, len(pages)))
            if returned != truth:
                deviations += 1
            rows.append({"word": word, "truth": truth, "returned": returned})
        if doc.get("gated"):
            gated_deviations += deviations
        per_doc.append(
            {
                "id": doc["id"],
                "lang": doc["lang"],
                "gated": bool(doc.get("gated")),
                "pages": len(pages),
                "words": len(rows),
                "deviations": deviations,
                "presentation_form_chars": sum(map(presentation_form_chars, pages)),
                "presentation_form_pages": sum(
                    1 for p in pages if presentation_form_chars(p)
                ),
                "rows": rows,
            }
        )
    return {"gated_deviations": gated_deviations, "docs": per_doc}


def passes(synthetic: dict[str, Any], real_gated_deviations: int) -> bool:
    """The pass bar from the spec: no false positives, every hit query hits."""
    if synthetic["trap_false_positives"] or synthetic["negative_false_positives"]:
        return False
    for kind in _HIT_KINDS:
        key = f"{kind}_queries"
        if synthetic.get(f"{key}_hit", 0) != synthetic.get(key, 0):
            return False
    return real_gated_deviations == 0


def _environment() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "platform": platform.platform(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", choices=("synthetic", "real", "all"), default="all")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args(argv)

    try:
        if not args.data_dir.exists():
            raise SetupError(f"missing {args.data_dir} (link the bench repo)")
        report: dict[str, Any] = {"environment": _environment()}
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            synthetic: dict[str, Any] = {
                "trap_false_positives": 0,
                "negative_false_positives": 0,
            }
            if args.arm in ("synthetic", "all"):
                spec = json.loads((args.data_dir / "synthetic.json").read_text("utf-8"))
                synthetic = run_synthetic(spec, work)
                report["synthetic"] = synthetic
            real_dev = 0
            if args.arm in ("real", "all"):
                real = run_real(args.data_dir, work)
                report["real"] = real
                real_dev = real["gated_deviations"]
    except SetupError as exc:
        print(f"SETUP ERROR: {exc}", file=sys.stderr)
        return 2

    ok = passes(synthetic, real_dev)
    report["pass"] = ok
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(text + "\n", "utf-8")
    summary = {k: v for k, v in synthetic.items() if k != "rows"}
    print(json.dumps(summary, ensure_ascii=False))
    if "real" in report:
        for d in report["real"]["docs"]:
            print(
                f"{d['id']}: gated={d['gated']} deviations={d['deviations']}"
                f"/{d['words']} presentation_form_pages={d['presentation_form_pages']}"
            )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
