#!/usr/bin/env python
"""
scripts/benchmark_corpus_modes.py

Retrieval quality of the PRODUCTION `pdf_corpus_search` tool, all three
modes, with REAL embeddings, against the stage-2 graded ground truth
(benchmark_data/corpus_search/queries.json, 64 queries over 100 docs).

This closes the evidence gap left by the stage-2 spike, which compared
keyword-arm DESIGNS on scratch FTS tables: here the actual tool is called
per query (isolated cache, warmed once), so the numbers measure exactly
what an agent receives, semantic and hybrid included.

Sanity cross-check: the keyword mode reuses the design the spike selected
(per-doc doc-local BM25 + RRF fusion), so its overall NDCG@10 should land
near the spike's arm-B result (~0.547 at the 100-doc re-run). A large
deviation means a wiring bug, not a quality change.

Run:  uv run python scripts/benchmark_corpus_modes.py
Writes benchmark_data/corpus_search/modes_results.{json,md}. Exits 0
(informational; the committed md is the record).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import sys
import tempfile
import time

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import _retrieval_metrics as rm  # noqa: E402
from _query_classes import (  # noqa: E402
    PARAPHRASE,
    legend_lines,
    normalize_class,
    normalize_rows,
)

DEFAULT_DATA = REPO / "benchmark_data" / "corpus_search"
TOP_K = 10
MODES = ("keyword", "semantic", "auto")
#: The `search_mode` each requested mode must echo. `auto` answers by keyword
#: alone while embeddings are pending (#73); scoring that as hybrid is wrong.
EXPECTED_SEARCH_MODE = {"keyword": "keyword", "semantic": "semantic", "auto": "hybrid"}


def degraded_mode_error(mode: str, res: dict) -> str | None:
    """Error text when a response did not run the mode it is graded as."""
    got = res.get("search_mode")
    if got != EXPECTED_SEARCH_MODE[mode] or res.get("semantic_pending"):
        return (
            f"mode={mode} answered as search_mode={got}"
            f" semantic_pending={bool(res.get('semantic_pending'))}"
        )
    return None


def warm_corpus(paths: list[str], budget_seconds: int = 900) -> dict:
    """Warm text and embeddings into the ACTIVE cache, looping until nothing
    is unprocessed. The caller must still check `warm_incomplete_error`: a
    doc whose embedding fails is skipped, not left unprocessed."""
    from pdf_mcp.server import pdf_corpus_warm

    warm = pdf_corpus_warm(paths, budget_seconds=budget_seconds, embeddings=True)
    while warm.get("unprocessed"):
        warm = pdf_corpus_warm(paths, budget_seconds=budget_seconds, embeddings=True)
    return warm


def warm_incomplete_error(warm: dict) -> str | None:
    """Error text unless the warm envelope says every doc is fully warm.

    Looping on `unprocessed` alone is not enough: a doc whose embedding fails
    goes to `skipped`, the loop ends, and auto mode then searches it by
    keyword only."""
    if warm.get("warm_complete") is not True:
        return (
            f"warm incomplete: warm_complete={warm.get('warm_complete')} "
            f"unwarmed={warm.get('unwarmed')} skipped={warm.get('skipped')}"
        )
    return None


def class_names(queries: dict) -> list[str]:
    """Query classes present in the dataset, sorted. Data-driven replacement
    for a hardcoded class tuple."""
    return sorted({q["class"] for q in queries["queries"]})


def nonlatin_ids(manifest: dict) -> set[str]:
    """Doc ids whose lang is not English. The English-only embedding model is
    expected to underperform on these, so they are reported as a subset."""
    return {d["id"] for d in manifest["docs"] if d.get("lang", "en") != "en"}


def load_distractor_paths(manifest_path: Path, repo: Path) -> list[str]:
    """Absolute paths of distractor PDFs present on disk. Unlabeled: they
    only add rank competition; never graded."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: list[str] = []
    for d in man["docs"]:
        p = Path(d["path"])
        p = p if p.is_absolute() else repo / p
        if p.exists():
            out.append(str(p))
    return out


def apply_cap(corpus_module, total: int) -> None:
    """Raise the in-process corpus cap to fit `total`; never lowers it."""
    corpus_module.CORPUS_MAX_FILES = max(corpus_module.CORPUS_MAX_FILES, total)


class QueryEmbedTimer:
    """Time spent inside ``pdf_mcp.embedder.encode_query`` while active.

    Corpus search looks ``encode_query`` up on the embedder module at call
    time, so wrapping the module attribute splits each query's latency into
    embedding the query (the part an accelerator or remote endpoint can
    change) and everything else (FTS, vector scan, fusion, excerpts).
    """

    def __init__(self, module=None):
        if module is None:
            from pdf_mcp import embedder as module
        self._module = module
        self.seconds = 0.0
        self._orig = None

    def __enter__(self) -> "QueryEmbedTimer":
        self._orig = self._module.encode_query
        orig = self._orig

        def timed(*args, **kwargs):
            t0 = time.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                self.seconds += time.perf_counter() - t0

        self._module.encode_query = timed
        return self

    def __exit__(self, *exc) -> None:
        self._module.encode_query = self._orig

    def take(self) -> float:
        """Seconds accumulated since the last take(), then reset."""
        out, self.seconds = self.seconds, 0.0
        return out


def build_ranked(
    matches: list[dict], id_by_path: dict[str, str]
) -> list[tuple[str, int]]:
    """(doc_id, page) for each match, in rank order. A match whose path is
    not a gold doc (a distractor) keeps its slot but gets its path as a
    synthetic id, absent from every label, so it scores gain 0 and dilutes
    NDCG rather than crashing the grader or being hidden."""
    return [(id_by_path.get(m["path"], m["path"]), m["page"]) for m in matches]


def agg(rows: dict, key=lambda r: True) -> dict[str, float]:
    sel = [r for r in rows.values() if key(r)]
    if not sel:
        return {"ndcg": 0.0, "doc_ndcg": 0.0, "dochit3": 0.0, "n": 0}
    paged = [r for r in sel if r["ndcg"] is not None]
    return {
        # None, not 0.0, when nothing in the selection carries page labels.
        # The route class has no page-level score to report, and printing
        # 0.000 there reads as "scored zero" rather than "not applicable".
        "ndcg": (
            round(sum(r["ndcg"] for r in paged) / len(paged), 4) if paged else None
        ),
        "doc_ndcg": round(sum(r["doc_ndcg"] for r in sel) / len(sel), 4),
        "dochit3": round(sum(r["dochit3"] for r in sel) / len(sel), 4),
        "n": len(sel),
    }


def fmt(value: float | None) -> str:
    """Format an NDCG cell; page-level score is n/a for page-less classes."""
    return "n/a" if value is None else f"{value:.3f}"


def grade_query(query: dict, ranked: list[tuple[str, int]], top_k: int) -> dict:
    """Grade one query's ranked (doc_id, page) results.

    Labels carrying a `page` grade page-level NDCG. Labels without one
    (the route class: "which document answers this?") grade only at doc
    level, and the query's page-level NDCG is None so it is excluded from
    the page-level mean rather than counted as a zero.
    """
    page_labels = {
        (lb["doc"], lb["page"]): float(lb["gain"])
        for lb in query["labels"]
        if "page" in lb
    }
    doc_gains: dict[str, float] = {}
    for lb in query["labels"]:
        doc_gains[lb["doc"]] = max(doc_gains.get(lb["doc"], 0.0), float(lb["gain"]))
    gold_docs = {d for d, g in doc_gains.items() if g >= 2}

    ndcg = None
    if page_labels:
        gains = [page_labels.get(item, 0.0) for item in ranked]
        ndcg = rm.ndcg_at_k(gains, list(page_labels.values()), top_k)

    # Doc-level NDCG: dedupe ranked docs in rank order, gain = the doc's
    # best labeled gain. Separates "wrong doc" from "right doc, unlabeled
    # page" -- page-level NDCG floors on label sparsity when a gold doc
    # matches the query on many pages.
    seen: set[str] = set()
    doc_ranked_gains = []
    for doc_id, _page in ranked:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        doc_ranked_gains.append(doc_gains.get(doc_id, 0.0))

    return {
        "ndcg": ndcg,
        "doc_ndcg": rm.ndcg_at_k(doc_ranked_gains, list(doc_gains.values()), top_k),
        "dochit3": int(bool({d for d, _p in ranked[:3]} & gold_docs)),
    }


def single_doc_queries(queries: dict) -> list[tuple[str, str]]:
    """(query_id, doc_id) pairs eligible for the single-doc arm: queries with
    page-level labels concentrated in exactly one gold doc. Multi-doc
    queries have no single 'the' document to search, and route queries carry
    no page labels to grade against."""
    out: list[tuple[str, str]] = []
    for q in queries["queries"]:
        paged = [lb for lb in q["labels"] if "page" in lb]
        if not paged:
            continue
        docs = {lb["doc"] for lb in paged}
        if len(docs) == 1:
            out.append((q["id"], docs.pop()))
    return out


_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Whitespace-collapse + casefold for evidence matching."""
    return _WS.sub(" ", text).strip().casefold()


MIN_PARAPHRASE_TOKENS = 5

_TOKEN = re.compile(r"[a-z0-9]+")

# Small closed list: enough to stop function words counting toward the
# paraphrase-query floor without pulling in a dependency.
_STOPWORDS = {
    "about",
    "after",
    "also",
    "been",
    "before",
    "being",
    "between",
    "both",
    "does",
    "each",
    "from",
    "have",
    "into",
    "more",
    "most",
    "other",
    "over",
    "same",
    "some",
    "such",
    "than",
    "that",
    "then",
    "there",
    "these",
    "they",
    "this",
    "those",
    "through",
    "under",
    "were",
    "what",
    "when",
    "where",
    "which",
    "while",
    "with",
    "would",
}


def stem(token: str) -> str:
    """Crude suffix stripper standing in for FTS5's porter tokenizer.

    The gate below asks whether a query token is ABSENT from the gold page.
    FTS5 stems, so "declines" against a page saying "decline" is found by
    the real search; scoring it absent would admit a query that never
    exercises the AND path and make the gate weaker than it claims to be.
    This is not porter and will not always agree with it. Measured against
    real FTS5 `porter unicode61`, it errs the UNSAFE way on 7 of the 25
    shipped queries: it calls a genuinely-present token absent (an
    inflection pair the crude rules here miss, e.g. "companies"/"company",
    "coding"/"code"), which is the wrong direction for a gate whose job is
    to reject lifted queries -- a lifted query using such a pair could be
    wrongly admitted as "paraphrase". All 25 shipped queries were
    re-verified against real porter and none has a true margin of 0, so
    none is misclassified today; this is a documentation-accuracy note,
    not a behaviour change.

    The trailing-"e" strip is not cosmetic: without it "declines" reduces
    to "declin" while "decline" stays whole, so the two never match and the
    stemmer fails the one job it has. The output is not required to be a
    real word, only to be the same for every inflection of one word.
    """
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            token = token[: -len(suffix)]
            break
    return token[:-1] if len(token) > 4 and token.endswith("e") else token


def content_tokens(text: str) -> list[str]:
    """Tokens longer than 3 characters that are not function words."""
    return [
        t for t in _TOKEN.findall(text.casefold()) if len(t) > 3 and t not in _STOPWORDS
    ]


def validate_paraphrase_queries(queries: dict, page_text_lookup) -> list[str]:
    """Enforce the paraphrased-not-named property mechanically.

    A paraphrase query must (a) carry at least MIN_PARAPHRASE_TOKENS content
    tokens and (b) have at least one content token that appears on none of
    its labeled pages. (b) is the AND-cliff condition: the financial case
    that exposed it was "decline" against a filing saying "decreased".
    Without this check the property erodes silently as queries are edited.
    """
    errors: list[str] = []
    for q in queries["queries"]:
        if normalize_class(q.get("class", "")) != PARAPHRASE:
            continue
        toks = content_tokens(q["query"])
        if len(toks) < MIN_PARAPHRASE_TOKENS:
            errors.append(
                f"{q['id']}: {len(toks)} content tokens, need"
                f" {MIN_PARAPHRASE_TOKENS}: {toks}"
            )
        docs = {lb["doc"] for lb in q["labels"]}
        if len(docs) > 1:
            errors.append(
                f"{q['id']}: paraphrase queries must be single-gold-document,"
                f" got {sorted(docs)}"
            )
        paged = [lb for lb in q["labels"] if "page" in lb]
        if not paged:
            errors.append(f"{q['id']}: paraphrase query has no page labels")
            continue
        page_toks = set()
        for lb in paged:
            page_toks |= {
                stem(t) for t in content_tokens(page_text_lookup(lb["doc"], lb["page"]))
            }
        if toks and all(stem(t) in page_toks for t in toks):
            errors.append(
                f"{q['id']}: every content token appears on a labeled page;"
                " query is lifted, not paraphrased"
            )
    return errors


def validate_fidelity_questions(
    questions: dict, queries: dict, page_text_lookup
) -> list[str]:
    """Check the fidelity questions against the graded queries.

    answer_span is the string the excerpt must contain, so it has to be
    both a real substring of the reference fact (or it could drift into
    checking something the fact does not claim) and verbatim present on a
    labeled page (or no excerpt could ever carry it).
    """
    errors: list[str] = []
    by_id = {q["id"]: q for q in queries["queries"]}
    for item in questions["questions"]:
        qid = item["id"]
        query = by_id.get(qid)
        if query is None:
            errors.append(f"{qid}: no query with this id in queries.json")
            continue
        span = normalize(item["answer_span"])
        if span not in normalize(item["reference_fact"]):
            errors.append(f"{qid}: answer_span is not a substring of reference_fact")
        labeled = [
            lb
            for lb in query["labels"]
            if "page" in lb and lb["doc"] == item["expect_doc"]
        ]
        if not labeled:
            errors.append(
                f"{qid}: expect_doc {item['expect_doc']} has no page labels"
                " in queries.json"
            )
            continue
        if not any(
            span in normalize(page_text_lookup(lb["doc"], lb["page"])) for lb in labeled
        ):
            errors.append(
                f"{qid}: answer_span not found on any labeled page of"
                f" {item['expect_doc']}: {item['answer_span']!r}"
            )
    return errors


def validate_queries(manifest: dict, queries: dict, page_text_lookup) -> list[str]:
    """Check every label: the doc exists in the manifest, and (for labels
    carrying a page) the evidence substring is present in that page's
    extracted text. page_text_lookup(doc_id, page_1indexed) -> str.
    Returns a list of human-readable error strings."""
    from benchmark_bedrock_kb import contain

    known = {d["id"] for d in manifest["docs"]}
    errors: list[str] = []
    for q in queries["queries"]:
        for label in q["labels"]:
            if label["doc"] not in known:
                errors.append(f"{q['id']}: unknown doc {label['doc']}")
                continue
            if "page" not in label:
                continue
            text = page_text_lookup(label["doc"], label["page"])
            # The scorer's own rule, not normalize(): casefold() turns the
            # "\ufb00" ligature into "ff", so it passes a label that
            # contain() (lower()) can never score.
            if contain(text, label["evidence"]) == "missing":
                errors.append(
                    f"{q['id']}: evidence not found on"
                    f" {label['doc']} p{label['page']}:"
                    f" {label['evidence']!r}"
                )
    return errors


def _run_validate(data: Path, manifest: dict, queries: dict, lookup) -> int:
    errors = validate_queries(manifest, queries, lookup)
    errors += validate_paraphrase_queries(queries, lookup)
    fidelity_path = data / "fidelity_questions.json"
    n_questions = 0
    if fidelity_path.exists():
        fidelity = json.loads(fidelity_path.read_text(encoding="utf-8"))
        n_questions = len(fidelity["questions"])
        errors += validate_fidelity_questions(fidelity, queries, lookup)
    for err in errors:
        print(f"INVALID {err}")
    print(
        f"\n{len(queries['queries'])} queries and {n_questions} fidelity"
        f" questions checked, {len(errors)} errors"
    )
    return 1 if errors else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA,
        help="dataset directory holding manifest.json and queries.json",
    )
    ap.add_argument(
        "--validate",
        action="store_true",
        help="check ground-truth labels against the cached page text, then exit",
    )
    ap.add_argument(
        "--single-doc-arm",
        action="store_true",
        help="also measure per-document pdf_search on single-gold-doc queries",
    )
    ap.add_argument(
        "--distractor-manifest",
        type=Path,
        default=None,
        help="manifest of unlabeled distractor PDFs to add to the corpus",
    )
    ap.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="cap the total corpus (gold + distractors) to this many docs",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="use and keep this directory as the cache instead of a temp dir",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="write modes_results.{json,md} here instead of --data-dir "
        "(keeps a scratch run from overwriting the recorded results)",
    )
    ap.add_argument(
        "--warmup-passes",
        type=int,
        default=0,
        help="untimed, unscored passes over every query per mode before the "
        "timed pass, so first-query cold costs stay out of the latency",
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data = args.data_dir if args.data_dir.is_absolute() else REPO / args.data_dir

    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    queries = normalize_rows(
        json.loads((data / "queries.json").read_text(encoding="utf-8"))
    )
    classes = class_names(queries)
    subset_ids = nonlatin_ids(manifest)
    id_by_path = {str((REPO / d["path"]).resolve()): d["id"] for d in manifest["docs"]}

    if args.validate:
        # Validate the CACHED text the harnesses score, never a re-extraction:
        # the two disagree (ligatures, spacing, line breaks), which produced
        # both false alarms and missed failures.
        import benchmark_corpus_search as bcs

        paths_by_id = {d["id"]: str(REPO / d["path"]) for d in manifest["docs"]}
        cached = bcs.cached_page_text_lookup(
            paths_by_id, bcs.open_validation_cache(bcs.active_cache_dir())
        )

        def lookup(doc_id: str, page: int) -> str:
            text = cached(doc_id, page)
            if text is None:
                raise bcs.CorpusNotWarm(f"{doc_id} p{page}")
            return str(text)

        try:
            return _run_validate(data, manifest, queries, lookup)
        except bcs.CorpusNotWarm as exc:
            print(
                f"SETUP ERROR: corpus not warm in the active cache ({exc} has no"
                " cached text). Warm it (text is enough) and point"
                " PDF_MCP_CACHE_DIR at that cache."
            )
            return 2

    # Imported after the validate branch on purpose: importing the server
    # opens the active cache and runs its startup cleanup (any
    # PDF_MCP_CACHE_TTL, the size cap), which could purge a warm cache
    # before --validate read it.
    from pdf_mcp import _core
    from pdf_mcp.cache import PDFCache
    from pdf_mcp.server import pdf_corpus_search

    paths = [p for p in id_by_path if Path(p).exists()]
    if len(paths) != len(manifest["docs"]):
        print(
            f"WARNING: {len(manifest['docs']) - len(paths)} manifest docs "
            "missing locally; proceeding with the rest"
        )
    if not paths:
        print("ERROR: no corpus docs available")
        return 2

    gold_n = len(paths)
    if args.distractor_manifest is not None:
        import pdf_mcp.corpus as corpus_module

        distractors = load_distractor_paths(args.distractor_manifest, REPO)
        if args.max_docs is not None:
            distractors = distractors[: max(0, args.max_docs - gold_n)]
        paths = paths + distractors
        apply_cap(corpus_module, len(paths))
        print(
            f"corpus: {gold_n} gold + {len(distractors)} distractors "
            f"= {len(paths)} docs (cap -> {corpus_module.CORPUS_MAX_FILES})"
        )

    single: dict[str, dict] = {}
    if args.cache_dir is not None:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        cache_scope: contextlib.AbstractContextManager = contextlib.nullcontext(
            str(args.cache_dir)
        )
        # A kept cache must survive a later open: a 24 h TTL purges it.
        cache_ttl = 100 * 8760
    else:
        cache_scope = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cache_ttl = 24
    with cache_scope as tmp:
        prev_cache = _core.cache
        _core.cache = PDFCache(cache_dir=Path(tmp), ttl_hours=cache_ttl)
        try:
            t0 = time.perf_counter()
            warm = warm_corpus(paths, budget_seconds=300)
            warm_s = time.perf_counter() - t0
            err = warm_incomplete_error(warm)
            if err:
                print(f"ERROR: {err}. Refusing to score a partial corpus.")
                return 2
            print(
                f"warmed {len(paths)} docs (text+embeddings) in {warm_s:.0f}s"
                f" ({len(warm.get('skipped', []))} skipped)"
            )

            per_mode: dict[str, dict] = {}
            for mode in MODES:
                rows: dict[str, dict] = {}
                times: list[float] = []
                reported_mode: set[str] = set()
                for _ in range(args.warmup_passes):
                    for q in queries["queries"]:
                        pdf_corpus_search(paths, q["query"], mode=mode, top_k=TOP_K)
                for q in queries["queries"]:
                    with QueryEmbedTimer() as qt:
                        tq = time.perf_counter()
                        res = pdf_corpus_search(
                            paths, q["query"], mode=mode, top_k=TOP_K
                        )
                        times.append(time.perf_counter() - tq)
                    embed_s = qt.take()
                    if "error" in res:
                        print(f"ERROR {mode} {q['id']}: {res['error']}")
                        return 2
                    reported_mode.add(res["search_mode"])
                    err = degraded_mode_error(mode, res)
                    if err:
                        print(f"ERROR {q['id']}: {err}")
                        return 2
                    if res["coverage"]["searched"] != len(paths):
                        print(
                            f"ERROR {mode} {q['id']}: partial coverage "
                            f"{res['coverage']}"
                        )
                        return 2
                    ranked = build_ranked(res["matches"], id_by_path)
                    graded = grade_query(q, ranked, TOP_K)
                    gold_docs = {
                        lb["doc"] for lb in q["labels"] if float(lb["gain"]) >= 2
                    }
                    rows[q["id"]] = {
                        "class": q["class"],
                        "cjk": any(d in subset_ids for d in gold_docs),
                        "ndcg": graded["ndcg"],
                        "doc_ndcg": graded["doc_ndcg"],
                        "dochit3": graded["dochit3"],
                        "seconds": round(times[-1], 3),
                        # Of which embedding the query (0 in keyword mode).
                        "query_embed_seconds": round(embed_s, 4),
                        # Ranked (doc, page) list, for top-k overlap
                        # between runs on different hardware.
                        "top": [[d, p] for d, p in ranked],
                    }
                per_mode[mode] = {
                    "search_mode_reported": sorted(reported_mode),
                    "per_query": rows,
                    "mean_query_seconds": round(sum(times) / len(times), 3),
                }
                print(
                    f"{mode}: done ({per_mode[mode]['mean_query_seconds']}s"
                    f"/query, reported={sorted(reported_mode)})"
                )

            if args.single_doc_arm:
                from pdf_mcp.server import pdf_search

                path_by_id = {v: k for k, v in id_by_path.items()}
                query_by_id = {q["id"]: q for q in queries["queries"]}
                eligible = [
                    (qid, doc)
                    for qid, doc in single_doc_queries(queries)
                    if path_by_id.get(doc) in paths
                ]
                for mode in MODES:
                    scores = []
                    for qid, doc_id in eligible:
                        q = query_by_id[qid]
                        res = pdf_search(
                            path_by_id[doc_id],
                            q["query"],
                            mode=mode,
                            max_results=TOP_K,
                        )
                        if "error" in res:
                            print(f"ERROR single-doc {mode} {qid}: {res['error']}")
                            return 2
                        ranked = [(doc_id, m["page"]) for m in res["matches"]]
                        scores.append(grade_query(q, ranked, TOP_K)["ndcg"])
                    single[mode] = {
                        "ndcg": (
                            round(sum(scores) / len(scores), 4) if scores else 0.0
                        ),
                        "n": len(scores),
                    }
                    print(f"single-doc {mode}: NDCG@10 {single[mode]['ndcg']:.3f}")
        finally:
            _core.cache = prev_cache

    summary: dict[str, dict] = {}
    for mode in MODES:
        rows = per_mode[mode]["per_query"]
        summary[mode] = {
            "overall": agg(rows),
            "by_class": {c: agg(rows, lambda r, c=c: r["class"] == c) for c in classes},
            "cjk_subset": agg(rows, lambda r: r["cjk"]),
            "non_cjk": agg(rows, lambda r: not r["cjk"]),
            "mean_query_seconds": per_mode[mode]["mean_query_seconds"],
            "search_mode_reported": per_mode[mode]["search_mode_reported"],
        }

    from bench_env import environment, markdown_line

    env = environment()
    out = {
        "environment": env,
        "corpus_docs": len(paths),
        "top_k": TOP_K,
        "warmup_passes": args.warmup_passes,
        "queries": len(queries["queries"]),
        "summary": summary,
        "single_doc": single,
        "per_query": {m: per_mode[m]["per_query"] for m in MODES},
    }
    out_dir = args.out_dir or data
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "modes_results.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    dataset_note = manifest.get("results_note", "graded ground truth, stage-2")
    # Dataset-neutral by design: any expected-value cross-check belongs in the
    # dataset's manifest `sanity_note`, not here. A hardcoded reference
    # silently outlives the run it came from and then contradicts the
    # hand-written Interpretation spliced in below it (2026-08-03: the default
    # still asserted ~0.547 for keyword overall after the query set grew to 89
    # and moved it to 0.459).
    sanity_note = manifest.get(
        "sanity_note",
        "Interpretation is appended by hand after the run.",
    )
    class_header = " | ".join(classes)
    lines = [
        "# pdf_corpus_search mode benchmark (production tool, real embeddings)",
        "",
        markdown_line(env),
        "",
        f"Corpus: {len(paths)} docs. Queries: {len(queries['queries'])}"
        f" ({dataset_note}). top_k={TOP_K}. The tool itself is"
        " called per query on a warmed isolated cache, so numbers measure the"
        " agent-facing contract end to end.",
        "",
        *legend_lines(classes),
        f"| mode | overall NDCG@10 | {class_header} | doc-hit@3 | s/query |",
        "|---|---|" + "---|" * len(classes) + "---|---|",
    ]
    for mode in MODES:
        s = summary[mode]
        cells = "".join(f" {fmt(s['by_class'][c]['ndcg'])} |" for c in classes)
        lines.append(
            f"| {mode} ({'/'.join(s['search_mode_reported'])}) |"
            f" {fmt(s['overall']['ndcg'])} |"
            f"{cells}"
            f" {s['overall']['dochit3']:.3f} |"
            f" {s['mean_query_seconds']:.2f} |"
        )
    lines += [
        "",
        "## Doc-level NDCG@10 (ranked docs deduped, gain = doc's best label)",
        "",
        'Separates "wrong doc" from "right doc, unlabeled page": sparse page'
        " labels grade only a few (doc, page) pairs while a gold doc matches"
        " the query on many pages, so page-level NDCG floors on label"
        " sparsity. Doc-level is the honest ceiling-side read wherever gold"
        " docs match on many more pages than are labeled.",
        "",
        f"| mode | overall | {class_header} |",
        "|---|---|" + "---|" * len(classes),
    ]
    for mode in MODES:
        s = summary[mode]
        cells = "".join(f" {s['by_class'][c]['doc_ndcg']:.3f} |" for c in classes)
        lines.append(f"| {mode} | {s['overall']['doc_ndcg']:.3f} |{cells}")
    if subset_ids:
        lines += [
            "",
            "## CJK subset (5 exact_match queries on Japanese docs; embedding model is"
            " English bge-small, so the semantic arm is expected to be weak"
            " there)",
            "",
            "| mode | CJK NDCG@10 (n=5) | non-CJK NDCG@10 |",
            "|---|---|---|",
        ]
        for mode in MODES:
            s = summary[mode]
            lines.append(
                f"| {mode} | {s['cjk_subset']['ndcg']:.3f} |"
                f" {s['non_cjk']['ndcg']:.3f} |"
            )
    if single:
        lines += [
            "",
            "## Single-doc arm (pdf_search against the one gold document)",
            "",
            "The common agent flow: a question asked of a single known"
            " document, not the whole corpus. Same page labels, restricted"
            " to queries whose gold pages sit in exactly one document.",
            "",
            "| mode | NDCG@10 | n |",
            "|---|---|---|",
        ]
        for mode in MODES:
            lines.append(
                f"| {mode} | {single[mode]['ndcg']:.3f} | {single[mode]['n']} |"
            )
    lines += ["", sanity_note, ""] if sanity_note else ["", ""]
    # Preserve the hand-appended interpretation section across reruns.
    md_path = out_dir / "modes_results.md"
    interp = ""
    if md_path.exists():
        prev = md_path.read_text(encoding="utf-8")
        idx = prev.find("## Interpretation")
        if idx != -1:
            interp = prev[idx:]
    md_path.write_text("\n".join(lines) + interp, encoding="utf-8")
    print("\nwrote modes_results.{json,md}")
    for mode in MODES:
        s = summary[mode]
        per_class = " ".join(f"{c}={fmt(s['by_class'][c]['ndcg'])}" for c in classes)
        print(
            f"  {mode:8s} overall={fmt(s['overall']['ndcg'])} "
            f"{per_class} "
            f"dochit3={s['overall']['dochit3']:.3f} "
            f"doc_ndcg={s['overall']['doc_ndcg']:.3f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
