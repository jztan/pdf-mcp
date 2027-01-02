"""Corpus resolution and warm orchestration for multi-document tools.

Pure-logic module (no MCP dependency). ``resolve_corpus`` turns a
directory or explicit path list into a validated file list;
``warm_docs`` (Task 2) runs the budgeted warm loop that extracts text
(and optionally embeddings) into the existing per-doc cache. All
SQLite writes go through the ``PDFCache`` instance passed in by the
caller; this module owns no storage of its own.
"""

from __future__ import annotations

import os
import logging
import math
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, wait
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, Callable, NamedTuple


from .backend.bytesopen import is_password_locked
from .cache import TEXT_BLANK_CHARS, has_text
from .concurrency import BackgroundStopped, background_access, yield_pdf_access
from .docopen import open_pdf

from .extractor import (
    _warm_extract_worker,
    guess_page_title,
    page_embedding_units,
    stale_layout_pages,
)
from .parallel import resolve_workers
from .warm_pool import WarmPool

__all__ = [
    "CORPUS_MAX_FILES",
    "CORPUS_LISTING_MAX",
    "CORPUS_RRF_K",
    "CORPUS_DOC_ARM_WEIGHT",
    "CORPUS_KW_FULL_WEIGHT",
    "PROFILE_HEAD_CHARS",
    "PROFILE_TERM_LIMIT",
    "CORPUS_TERM_RE",
    "resolve_corpus",
    "warm_docs",
    "text_coverage_label",
    "about_terms",
    "build_overview_card",
    "rrf_fuse_doc_rankings",
    "rrf_fuse_rankings_scored",
    "rrf_fuse_two_rankings",
    "rrf_fuse_two_rankings_scored",
    "profile_terms",
    "DocProfile",
    "build_doc_profile",
    "backfill_doc_profiles",
    "backfill_sections",
]

logger = logging.getLogger(__name__)

# Hard ceiling on corpus size. Beyond this, corpus tools return an inline
# error instead of silently truncating. Raised from 100 to 500 once the
# document arm held paraphrase-query recall flat at the 500-doc rung; 1,000
# waits on the 900-distractor rung (hybrid latency grows with corpus size).
CORPUS_MAX_FILES = 500

# Appended to every over-cap hint: a corpus near the cap cannot warm inside
# one client call, and an empty `unprocessed` only means the budget held.
_MULTI_CALL_WARM = (
    " A corpus of hundreds of files warms over several calls (500 docs: text"
    " about 90 s, so keyword search works almost at once; embeddings for"
    " hybrid and semantic search about 27 minutes, which continue in the"
    " server between calls): re-issue pdf_corpus_warm"
    " with the same paths until warm_complete is true; an empty unprocessed"
    " is not enough."
)

# Most names an over-cap error lists back. A folder above the cap cannot be
# surveyed by the corpus tools, and no tool lists files, so the error itself
# carries the names; this bounds that payload (about 20 to 60 KB).
CORPUS_LISTING_MAX = 1000

# RRF constant for cross-document fusion; matches tools/search.py's
# _RRF_K so corpus fusion and single-doc hybrid fusion share one k.
# Design decided by the stage-2 ranking benchmark: per-document fusion,
# not corpus-wide FTS.
CORPUS_RRF_K = 60

# Weight of the document arm in hybrid corpus fusion. Measured on the 500-doc
# distractor rung (spike 2026-08-26, race 2): head vector at 0.25 and 0.5 are
# indistinguishable (paraphrase hit@3 0.68, exact_match 1.000,
# lexical_distractor 0.985); 0.25 is the lighter touch and keeps 100-doc
# doc-NDCG flat. An equal-weight (1.0) third list dilutes needles the page
# arms had already nailed. Not a tool parameter: re-measure, never tune.
CORPUS_DOC_ARM_WEIGHT = 0.25
# Weight of the keyword list in hybrid corpus fusion when the keyword arm
# matched the phrase or every term (partial matches keep 1.0). At equal
# weight, a document's best semantic page plus its doc-arm bonus
# (1/(60+r) + 0.25/(60+d), about 0.019) outranks the keyword arm's rank 1
# (1/60, about 0.0167) even when semantic found nothing relevant. Measured
# 2026-09-27 on the 184-query set, paired: page NDCG@10 +0.022, multi_doc
# +0.073 at 100 docs; +0.023, multi_doc +0.058, exact_match +0.065 at 500
# docs; paraphrase queries are partial-tier and unchanged. Weighting partial
# matches too cost paraphrase doc-hit@3 0.096. Not a tool parameter.
CORPUS_KW_FULL_WEIGHT = 2.0
# Head text = page 1's first N characters: title, authors and abstract on
# arXiv papers; cover plus summary on a 10-K. From the spike; not tuned.
PROFILE_HEAD_CHARS = 1500
PROFILE_TERM_LIMIT = 200
# Latin word tokens. Shared with tools/_search_common.py's
# _corpus_query_terms so profile terms and query terms agree on what a
# term is; 4+ chars filters function words.
CORPUS_TERM_RE = re.compile(r"[a-z0-9]+")

# Concurrent-warm pool sizing (benchmark: warm_concurrency_results.md).
# Text warm scales to 8 workers (3.87x); embeddings warm is encode-bound
# and plateaus at ~4 workers (1.62x; extra processes oversubscribe the
# encode's own threads). Every cold doc extracts in the pool, even one:
# in-process extraction cannot stop at the deadline, so one long scan
# held a call past Claude Desktop's 4-minute cancel (issue #82). The pool
# costs ~0.3 s on the first cold call (spawn plus import, measured
# 2026-10-27); PDF_MCP_MAX_WORKERS=1 still forces the in-process path.
WARM_DOC_GATE = 1
WARM_TEXT_CAP = 8
WARM_EMBED_CAP = 4

# Extraction jobs shared by every warm call in the process; see warm_pool.
WARM_POOL = WarmPool(lambda: resolve_workers(WARM_TEXT_CAP, 1, cap=WARM_TEXT_CAP))
# Pages per durable embedding batch: ~5s of encoding on the reference
# machine (measured 0.197s/page, 5 units/page, bge-small, 2026-09-03).
# One batch is the overshoot bound and the per-call progress floor.
WARM_EMBED_BATCH_PAGES = 24

# A cold pdf_corpus_search spends at most this long embedding after it has
# extracted text, then answers by keyword (cold first-call spike
# 2026-09-28). A later call that extracts nothing gets its full budget.
SEARCH_EMBED_SLICE_SECONDS = 5.0


def _validate_file(
    entry: str, check_path: Callable[[str], None] | None
) -> tuple[str, None] | tuple[None, str]:
    """Validate one corpus entry.

    Returns (resolved_path, None) on success or (None, reason).
    Mirrors the local branch of _core.py's _resolve_path: absolute-ise,
    resolve symlinks, extension check, config allow/deny, existence.
    URLs are rejected outright (corpus calls are local-only).
    """
    if "://" in entry:
        return None, (
            "URLs are not supported in corpus calls; fetch via a"
            " single-doc tool first"
        )
    path = Path(entry).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    resolved = path.resolve()
    if resolved.suffix.lower() != ".pdf":
        return None, f"not a .pdf file: {resolved.suffix or 'no extension'}"
    if check_path is not None:
        try:
            check_path(str(resolved))
        except ValueError as e:
            return None, str(e)
    if not resolved.exists():
        return None, "file not found"
    if is_password_locked(str(resolved)):
        return None, "password_required"
    return str(resolved), None


def _is_denied(entry: str, check_path: Callable[[str], None] | None) -> bool:
    """True when the [paths] rules refuse the file ``entry`` resolves to."""
    if check_path is None:
        return False
    try:
        check_path(str(Path(entry).resolve()))
    except ValueError:
        return True
    return False


def _over_cap_error(
    n_files: int,
    names: list[str] | None,
    root: Path | None,
    recursive: bool,
    skipped: list[dict[str, str]],
) -> dict[str, Any]:
    """Inline error for a corpus above CORPUS_MAX_FILES.

    Directory mode (``root`` set) lists the validated PDFs relative to
    ``root`` so a caller without a shell can pass a subset back, plus
    per-subfolder counts when recursive. Explicit-list mode adds nothing:
    the caller already holds the list.
    """
    cap = CORPUS_MAX_FILES
    err: dict[str, Any] = {
        "error": f"Corpus has {n_files} PDFs, above the {cap}-file cap",
    }
    if root is None or names is None:
        err["hint"] = (
            f"Pass up to {cap} of these paths per call. Scores from separate"
            " calls are not comparable, so run one query over one subset."
            + _MULTI_CALL_WARM
        )
        err["skipped"] = skipped
        return err
    names = sorted(names)
    err["hint"] = (
        f"Pass up to {cap} of these as an explicit list (join each name to"
        " root), or narrow to a subfolder. Scores from separate calls are"
        " not comparable, so run one query over one subset." + _MULTI_CALL_WARM
    )
    err["root"] = str(root)
    err["files"] = names[:CORPUS_LISTING_MAX]
    err["files_truncated"] = len(names) > CORPUS_LISTING_MAX
    if recursive:
        counts: dict[str, int] = {}
        for name in names:
            head, sep, _ = name.partition("/")
            key = head if sep else "."
            counts[key] = counts.get(key, 0) + 1
        err["subfolders"] = dict(sorted(counts.items()))
    err["skipped"] = skipped
    return err


def resolve_corpus(
    paths: str | list[str],
    recursive: bool = False,
    check_path: Callable[[str], None] | None = None,
    check_dir: Callable[[Path, str], dict[str, str] | None] | None = None,
) -> dict[str, Any]:
    """Resolve a directory or path list into a validated corpus.

    Returns ``{"files": [...], "skipped": [{"path", "reason"}]}`` on
    success, or an inline ``{"error", "hint"}`` payload (missing
    directory, empty corpus, cap exceeded; over the cap, directory mode
    also lists the folder's PDFs, see ``_over_cap_error``). Directory mode is
    non-recursive by default and matches ``*.pdf`` case-insensitively;
    results are sorted for determinism.

    ``check_dir(resolved_root, paths)`` runs before the folder is looked
    at and may return an error payload to refuse it. A denied PDF found by
    the walk is counted, never named: the caller did not supply that name,
    so echoing it would disclose files the [paths] rules hide.
    """
    skipped: list[dict[str, str]] = []
    root: Path | None = None

    if isinstance(paths, str):
        if "://" in paths:
            return {
                "error": f"URLs are not accepted: {paths}",
                "hint": (
                    "Corpus tools operate on local files only. Use"
                    " single-doc tools (pdf_info, pdf_search) for URLs,"
                    " or download the file locally first."
                ),
            }
        root = Path(paths).expanduser()
        if not root.is_absolute():
            root = Path.cwd() / root
        root = root.resolve()
        # Before is_dir(), so a refused folder reads the same whether or
        # not it exists.
        refusal = check_dir(root, paths) if check_dir is not None else None
        if refusal is not None:
            return dict(refusal)
        if not root.is_dir():
            return {
                "error": f"Not a directory: {paths}",
                "hint": (
                    "Pass a directory containing PDFs, or an explicit"
                    " list of .pdf paths."
                ),
            }
        walker = root.rglob("*") if recursive else root.iterdir()
        candidates = sorted(
            str(p) for p in walker if p.is_file() and p.suffix.lower() == ".pdf"
        )
        visible = [c for c in candidates if not _is_denied(c, check_path)]
        n_denied = len(candidates) - len(visible)
        candidates = visible
        if n_denied:
            skipped.append(
                {
                    "path": str(root),
                    "reason": (
                        f"{n_denied} PDF(s) in this folder are denied by the"
                        " [paths] rules and are not named"
                    ),
                }
            )
    else:
        candidates = list(paths)

    files: list[str] = []
    names: list[str] = []
    seen: set[str] = set()
    for entry in candidates:
        resolved, reason = _validate_file(entry, check_path)
        if resolved is None:
            skipped.append({"path": entry, "reason": reason or ""})
        elif resolved not in seen:
            seen.add(resolved)
            files.append(resolved)
            if root is not None:
                # Name as found in the folder, before symlink resolution:
                # always under root, and root/name resolves to this file.
                names.append(Path(entry).relative_to(root).as_posix())

    if not files:
        return {
            "error": "No PDF files found in corpus",
            "hint": (
                "Check the directory or paths; see `skipped` for" " per-file reasons."
            ),
            "skipped": skipped,
        }
    if len(files) > CORPUS_MAX_FILES:
        return _over_cap_error(
            len(files),
            names if root is not None else None,
            root,
            recursive,
            skipped,
        )
    return {"files": files, "skipped": skipped}


# Per-process memo of positive warm verdicts. Every pdf_corpus_search call
# re-verifies that each document is fully warm, and that verification
# re-chunks every page to check the stored unit layout (stale_layout_pages):
# on a 100-document corpus it was the largest per-query cost (profile
# 2026-09-17), and it grew with the window count. Key: path, file mtime,
# cache db, embeddings flag, model, extraction version. Only positive
# verdicts are stored; a document that is not warm is re-checked every time
# so a warm that completes later is seen. Writers call forget_warm_verdict;
# cache clears call clear_warm_memo.
_WARM_MEMO: dict[tuple[Any, ...], int] = {}
_WARM_MEMO_MAX = 10_000


def clear_warm_memo() -> None:
    _WARM_MEMO.clear()


def forget_warm_verdict(path: str) -> None:
    for key in [k for k in _WARM_MEMO if k[0] == path]:
        _WARM_MEMO.pop(key, None)
    # A write to the doc's warm state also invalidates its stacked vector
    # matrix (same key across a partial -> complete embedding).
    from .vector_cache import CACHE

    CACHE.forget(path)


def _warm_memo_key(
    path: str, cache: Any, embeddings: bool, model_name: str | None
) -> tuple[Any, ...] | None:
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        return None
    from .cache import _EXTRACTION_VERSION

    db = getattr(cache, "db_path", None)
    try:
        db_ino = os.stat(db).st_ino if db is not None else None
    except OSError:
        db_ino = None
    return (path, mtime, str(db), db_ino, embeddings, model_name, _EXTRACTION_VERSION)


def _cached_pages(
    path: str,
    cache: Any,
    embeddings: bool,
    model_name: str | None,
) -> int | None:
    """Memoised ``_cached_pages_check``: see ``_WARM_MEMO``."""
    key = _warm_memo_key(path, cache, embeddings, model_name)
    if key is not None:
        hit = _WARM_MEMO.get(key)
        if hit is not None:
            return hit
    pages = _cached_pages_check(path, cache, embeddings, model_name)
    if key is not None and pages is not None:
        if len(_WARM_MEMO) >= _WARM_MEMO_MAX:
            _WARM_MEMO.clear()
        _WARM_MEMO[key] = pages
    return pages


def _cached_pages_check(
    path: str,
    cache: Any,
    embeddings: bool,
    model_name: str | None,
) -> int | None:
    """Return the doc's page count if it is fully warm in cache, else None.

    Fully warm = valid metadata row including a text_coverage map, all
    pages' text cached, and (when ``embeddings``) embeddings cached for
    every non-empty page. Staleness is handled by the cache layer's
    mtime checks: invalid rows simply come back missing.
    """
    meta = cache.get_metadata(path)
    if not meta or meta.get("text_coverage") is None:
        return None
    pages: int = meta["page_count"]
    texts = cache.get_pages_text(path, list(range(pages)))
    if len(texts) < pages:
        return None
    if embeddings:
        non_empty = [pn for pn, t in texts.items() if t.strip()]
        embs = cache.get_page_embeddings(path, non_empty, model_name)
        if len(embs) < len(non_empty):
            return None
        # Presence is not completeness: a page-level row written by an older
        # server into this newer cache must count as uncached, not as done.
        if stale_layout_pages(texts, embs):
            return None
    return pages


def _missing_embed_pages(
    texts: dict[int, str], stored: dict[int, list[bytes]]
) -> list[int]:
    """Non-empty pages needing (re-)embedding: no stored chunk rows, or
    a stored unit count current code would not write (stale layout)."""
    missing = {pn for pn, t in texts.items() if t.strip() and not stored.get(pn)}
    missing.update(stale_layout_pages(texts, stored))
    return sorted(missing)


def _embedded_pages_count(path: str, cache: Any, model_name: str) -> int | None:
    """Cache-read count of non-empty pages with valid chunk rows, or
    None when the doc's text is not (or no longer) fully warm."""
    pages = _cached_pages(path, cache, False, model_name)
    if pages is None:
        return None
    texts = cache.get_pages_text(path, list(range(pages)))
    non_empty = {pn: t for pn, t in texts.items() if t.strip()}
    stored = cache.get_page_embeddings(path, sorted(non_empty), model_name)
    return len(non_empty) - len(_missing_embed_pages(texts, stored))


def pending_embed_pages(path: str, cache: Any, model_name: str) -> int:
    """Non-empty pages of a text-warm doc still needing embeddings (0 when
    the doc's text is not fully cached: nothing is known to embed yet)."""
    pages = _cached_pages(path, cache, False, model_name)
    if pages is None:
        return 0
    texts = cache.get_pages_text(path, list(range(pages)))
    non_empty = sorted(pn for pn, t in texts.items() if t.strip())
    stored = cache.get_page_embeddings(path, non_empty, model_name)
    return len(_missing_embed_pages(texts, stored))


def profile_terms(texts: dict[int, str]) -> dict[str, int]:
    """Top PROFILE_TERM_LIMIT tokens (4+ chars, lowercase) by count across
    all pages. Ties break by term so the result is deterministic."""
    counts: dict[str, int] = {}
    for text in texts.values():
        for tok in CORPUS_TERM_RE.findall(text.lower()):
            if len(tok) > 3:
                counts[tok] = counts.get(tok, 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return dict(top[:PROFILE_TERM_LIMIT])


class DocProfile(NamedTuple):
    """A document's profile: head vector (None when no page has text), term
    counts, and the 0-based page the head came from (-1 when none)."""

    vector: "bytes | None"
    terms: dict[str, int]
    head_page: int


def build_doc_profile(
    texts: dict[int, str],
    embed: Callable[[list[str]], list[bytes]],
) -> DocProfile:
    """The per-document profile.

    The head vector embeds the first PROFILE_HEAD_CHARS characters of the
    first page with text (a scanned cover or blank page 1 is skipped), with
    the same callable used for pages, so it lives in the same space as the
    page embeddings and the query. No text anywhere means no vector (None),
    never a vector of an empty string. Only when that slice is all blank
    (leading whitespace longer than PROFILE_HEAD_CHARS) is the page's
    leading blank run skipped first.
    """
    head_page = next((pn for pn in sorted(texts) if has_text(texts[pn])), -1)
    head = texts[head_page][:PROFILE_HEAD_CHARS] if head_page >= 0 else ""
    if head_page >= 0 and not has_text(head):
        head = texts[head_page].lstrip(TEXT_BLANK_CHARS)[:PROFILE_HEAD_CHARS]
    vec: bytes | None = None
    if has_text(head):
        vec = embed([head])[0]
    return DocProfile(vec, profile_terms(texts), head_page)


def backfill_doc_profiles(
    paths: list[str],
    cache: Any,
    model_name: str,
    embed: Callable[[list[str]], list[bytes]],
) -> int:
    """Write profiles for warm docs that lack a valid one, from cached text.

    Covers caches warmed before profiles existed, and model changes. Also
    rebuilds a row whose stored head_page is no longer the document's first
    page with text (OCR added text to an earlier page, a later empty OCR
    row hid it, or a writer raced an OCR write), and heals legacy rows with
    no head_page. A row with head 0 is checked only when page 0 holds more
    than one page_text row, and a row with head -1 (no text) only when a
    page_text row with text was written at or after the profile, so the
    common case costs one small query each; a checked row with head k
    reads only pages 0..k.
    Reads only page_text (no PDF open, no page re-embed); one encode per
    doc (batching measured no faster); all new rows in one transaction.
    Returns how many rows were written. A doc whose encode raises is
    logged and skipped so the rest still land.
    """
    heads = cache.get_doc_profile_heads(paths, model_name)
    check = [p for p, h in heads.items() if h is None or h > 0]
    head0 = [p for p, h in heads.items() if h == 0]
    if head0:
        check += sorted(cache.multi_row_pages(head0, 0))
    # A no-text doc can gain text only through a newer page_text row.
    no_text = [p for p, h in heads.items() if h == -1]
    if no_text:
        check += sorted(cache.paths_with_text_rows_since_profile(no_text))
    stale: set[str] = set()
    if check:
        # Pages 0..k decide whether head k is stale: text added before k
        # shows as a lower first page, and text lost from page k (a newer
        # empty OCR row) shows as -1 or a lower page, never k. Either way
        # the row is rebuilt from every page, which finds a later head.
        # -1 and unrecorded heads scan the whole document.
        bound = {p: h for p in check if (h := heads[p]) is not None and h >= 0}
        first = cache.first_text_pages(check, max_page=bound)
        stale = {p for p in check if p in first and first[p] != heads[p]}
    pending = [p for p in paths if p not in heads or p in stale]
    if not pending:
        return 0
    built: list[tuple[str, DocProfile]] = []
    for path in pending:
        meta = cache.get_metadata(path)
        if meta is None:
            continue
        texts = cache.get_pages_text(path, list(range(meta["page_count"])))
        if not texts:
            continue
        try:
            profile = build_doc_profile(texts, embed)
        except Exception as exc:  # noqa: BLE001 - never a search/warm error
            logger.warning("doc profile backfill skipped %s: %s", path, exc)
            continue
        built.append((path, profile))
    if not built:
        return 0
    with cache.write_transaction() as conn:
        for path, prof in built:
            cache.save_doc_profile(
                path,
                PROFILE_HEAD_CHARS,
                prof.vector,
                prof.terms,
                model_name,
                conn=conn,
                head_page=prof.head_page,
            )
    return len(built)


def backfill_sections(
    paths: list[str],
    cache: Any,
    deadline: float = float("inf"),
    clock: Callable[[], float] = time.monotonic,
) -> tuple[int, list[str]]:
    """Index sections for docs that lack a section index yet.

    Covers a corpus warmed before ``sections=True`` was requested (or
    before section warming existed): a `pdf_search(granularity="section")`
    call used to build this on that document's first section-mode query
    (tools/search.py's ``_pdf_search_section_mode``) regardless of how
    warm the rest of the cache was, which is the gap this closes. Reads
    only the PDF itself via ``derive_sections`` (no cache text dependency, no
    embed callback); a doc whose detection raises is logged and skipped
    so the rest still land. Returns ``(written, deferred)``: how many
    docs were (re-)indexed, and which of ``paths`` were never attempted
    because ``deadline`` passed first.

    ``derive_sections`` costs real time -- ~20ms/page measured on a real
    10-K filing (benchmark_data/warm_parallelism_strix.md) -- so a large
    already-cached corpus can add tens of seconds here alone. The clock
    is checked before each doc (same shape as ``_warm_sequential``); once
    ``deadline`` passes, every remaining path is returned in ``deferred``
    untouched, for the caller to fold into ``unprocessed`` so
    ``warm_complete`` reports honestly instead of silently overrunning
    the budget. With the default ``deadline=inf`` (the CLI's case, which
    has no budget to protect) nothing is ever deferred.

    Like ``get_section_fts_coverage`` everywhere else in this codebase,
    coverage 0 cannot distinguish "never indexed" from "indexed, no
    sections found" -- a genuinely section-less doc gets re-derived on
    every call that requests sections. Pre-existing behaviour (the same
    ambiguity tools/search.py's lazy path already has), not introduced
    here.

    A doc with coverage != 0 is skipped even if its underlying file has
    since changed: the section tables carry no mtime (unlike page_text),
    so a file edit invalidates and re-extracts text/embeddings on the
    next warm but leaves a stale section index untouched, serving old
    sections indefinitely. Same pre-existing gap as above, from the same
    cause -- listed separately because it is a staleness bug, not just an
    ambiguous count, and `pdf-mcp-warm` is exactly the tool someone
    reaches for right after a corpus changes.
    """
    from .section_detector import derive_sections

    written = 0
    for i, path in enumerate(paths):
        if i:
            # Let calls queued behind this backfill run between documents,
            # same reason as _warm_sequential's between-documents yield.
            yield_pdf_access()
        if clock() > deadline:
            return written, paths[i:]
        if cache.get_section_fts_coverage(path) != 0:
            continue
        try:
            sections = derive_sections(path)
        except Exception as exc:  # noqa: BLE001 - never a search/warm error
            logger.warning("section backfill skipped %s: %s", path, exc)
            continue
        cache.index_sections(path, sections)
        written += 1
    return written, []


def _embed_doc_batched(
    path: str,
    texts: dict[int, str],
    cache: Any,
    model_name: str,
    embed: Callable[[list[str]], list[bytes]],
    deadline: float,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[bool, int]:
    """Embed a doc's missing pages in durable batches (contract A).

    Each batch commits in its own transaction; the clock is checked
    BETWEEN batches, so at least one batch lands per call (progress
    floor) and overshoot is bounded by one batch. On completion the doc
    profile is written last, as the completion marker. Returns
    (complete, embedded_pages) where embedded_pages counts non-empty
    pages holding valid chunk rows after this call.
    """
    non_empty = {pn: t for pn, t in texts.items() if t.strip()}
    stored = cache.get_page_embeddings(path, sorted(non_empty), model_name)
    missing = _missing_embed_pages(texts, stored)
    done = len(non_empty) - len(missing)
    idx = 0
    while idx < len(missing):
        if idx > 0:
            yield_pdf_access()
            if clock() > deadline:
                return False, done
        batch = missing[idx : idx + WARM_EMBED_BATCH_PAGES]
        per_page = {pn: page_embedding_units(non_empty[pn]) for pn in batch}
        flat = [c for pn in batch for c in per_page[pn]]
        vecs = embed(flat)
        blobs: dict[int, list[bytes]] = {}
        cursor = 0
        for pn in batch:
            count = len(per_page[pn])
            blobs[pn] = vecs[cursor : cursor + count]
            cursor += count
        forget_warm_verdict(path)
        with cache.write_transaction() as conn:
            cache.save_page_embeddings(path, blobs, model_name, conn=conn)
        done += len(batch)
        idx += len(batch)
    profile: "DocProfile | None" = None
    try:
        profile = build_doc_profile(texts, embed)
    except Exception as exc:  # noqa: BLE001 - profile is optional
        logger.warning("doc profile skipped for %s: %s", path, exc)
    if profile is not None:
        with cache.write_transaction() as conn:
            cache.save_doc_profile(
                path,
                PROFILE_HEAD_CHARS,
                profile.vector,
                profile.terms,
                model_name,
                conn=conn,
                head_page=profile.head_page,
            )
    return True, done


def _finalize_doc(
    path: str,
    page_count: int,
    metadata: dict[str, Any],
    toc: list[Any],
    texts: dict[int, str],
    coverage: list[dict[str, int]],
    cache: Any,
    embeddings: bool,
    model_name: str | None,
    embed: Callable[[list[str]], list[bytes]] | None,
    layout: "dict[int, tuple[list[Any], tuple[float, float], bool]] | None" = None,
    deadline: float = float("inf"),
    clock: Callable[[], float] = time.monotonic,
    sections: "list[Any] | None" = None,
) -> tuple[int, bool, int]:
    """Parent-side tail of warming one doc: OCR preservation, the atomic
    text transaction, then the durable batched embedding loop (which may
    stop at the deadline). Returns (page_count, emb_complete,
    embedded_pages); emb_complete is True when embeddings were not
    requested. Always runs in the parent process — every SQLite touch
    is here.

    ``sections``, when not None, is the worker's already-computed section
    list (see ``extractor._warm_extract_worker``'s ``want_sections``); it
    is indexed via ``cache.index_sections`` as its own write, outside the
    metadata/text transaction above -- matching how the live
    ``pdf_search(granularity="section")`` path already writes it
    (tools/search.py's ``_pdf_search_section_mode``), which is a separate,
    non-atomic call too. None means either sections were not requested
    for this warm, or they were requested but detection failed -- in
    both cases nothing is written, so a doc's previously-indexed sections
    (if any) survive untouched. ``[]`` means detection genuinely ran and
    found nothing, and IS written, replacing any stale rows with an
    authoritative empty index.
    """
    forget_warm_verdict(path)
    # Preserve previously-OCR'd pages: a scanned doc's page may already
    # carry non-empty OCR text (via pdf_read_pages(ocr=True)) even though
    # this doc was never "fully warm" (e.g. missing metadata/text_coverage
    # or missing embeddings). Native re-extraction of such a page returns
    # empty text, which would otherwise clobber the OCR text and reset
    # its cache row's `source` label back to 'extracted' via the bulk
    # REPLACE in save_pages_text. Stale (mtime-mismatched) rows are
    # already excluded by get_pages_source, so a genuinely modified file
    # still re-extracts and re-writes in full. Merge the OCR text into
    # ``texts`` before embedding so embeddings benefit from it too.
    sources = cache.get_pages_source(path, list(range(page_count)))
    ocr_pages = [pn for pn, src in sources.items() if src == "ocr"]
    preserved: set[int] = set()
    if ocr_pages:
        cached_ocr_text = cache.get_pages_text(path, ocr_pages)
        for pn, cached_text in cached_ocr_text.items():
            if cached_text:
                texts[pn] = cached_text
                preserved.add(pn)

    to_save = {pn: t for pn, t in texts.items() if pn not in preserved}

    # ONE transaction for the whole document. Each of these writes used to
    # open its own connection, and leaving that block commits, which is an
    # fsync. Measured on same-spec CI runners, warming a 6-document corpus
    # spent 3.18s of 3.39s in commits on Windows against 0.05s on Linux,
    # while extraction itself was FASTER on Windows (0.205s vs 0.253s). So
    # warm was dominated by durability barriers, not by work.
    #
    # It is also more correct: a document's metadata, text, embeddings and
    # layout now land together or not at all, which is the atomicity
    # _warm_one_doc already aims for by extracting fully before writing.
    with cache.write_transaction() as conn:
        cache.save_metadata(
            path, page_count, metadata, toc, text_coverage=coverage, conn=conn
        )
        cache.save_pages_text(path, to_save, conn=conn)
        if layout:
            # Written AFTER page_text: the hidden flag lives on page_text
            # rows, and blocks are keyed independently by mtime.
            cache.save_page_blocks(
                path,
                {pn: (blocks, size) for pn, (blocks, size, _h) in layout.items()},
                conn=conn,
            )
            cache.save_pages_hidden_flag(
                path,
                {pn: hidden for pn, (_b, _s, hidden) in layout.items()},
                conn=conn,
            )
    if sections is not None:
        # Best-effort, like detection itself (extractor.py's want_sections):
        # the metadata/text transaction above has already committed by this
        # point, so a write failure here (e.g. a locked database -- this
        # cache file may be shared with a running server) must not turn an
        # otherwise-fully-warmed document into a `skipped` "warm failed"
        # row. Matches backfill_sections and the resume branch's own
        # try/except around the same call.
        try:
            cache.index_sections(path, sections)
        except Exception as exc:  # noqa: BLE001
            logger.warning("section indexing failed for %s: %s", path, exc)

    emb_complete, embedded = True, 0
    if embeddings:
        assert embed is not None and model_name is not None
        emb_complete, embedded = _embed_doc_batched(
            path, texts, cache, model_name, embed, deadline, clock
        )
    return page_count, emb_complete, embedded


def _warm_one_doc(
    path: str,
    cache: Any,
    embeddings: bool,
    model_name: str | None,
    embed: Callable[[list[str]], list[bytes]] | None,
    deadline: float = float("inf"),
    clock: Callable[[], float] = time.monotonic,
    want_sections: bool = False,
) -> tuple[int, bool, int]:
    """Extract everything for one doc, then write: text atomically,
    embeddings in durable batches (may stop at the deadline).

    Extraction completes fully before any write, so a failure leaves
    the cache untouched.
    """
    forget_warm_verdict(path)
    page_count, metadata, toc, texts, coverage, layout, sections = _warm_extract_worker(
        path, want_sections
    )
    return _finalize_doc(
        path,
        page_count,
        metadata,
        toc,
        texts,
        coverage,
        cache,
        embeddings,
        model_name,
        embed,
        layout=layout,
        deadline=deadline,
        clock=clock,
        sections=sections if want_sections else None,
    )


def _warm_worker_count(n_uncached: int, embeddings: bool) -> int:
    """Docs one call keeps in flight in the pool (mode-dependent cap,
    PDF_MCP_MAX_WORKERS clamps; never below 1)."""
    cap = WARM_EMBED_CAP if embeddings else WARM_TEXT_CAP
    return max(1, resolve_workers(n_uncached, 1, cap=cap))


def _warm_in_process(n_uncached: int) -> bool:
    """Whether cold docs extract in-process instead of in the pool: below
    the gate, or PDF_MCP_MAX_WORKERS forces sequential (a value <= 1, as
    in parallel.resolve_workers)."""
    if n_uncached < WARM_DOC_GATE:
        return True
    env = os.environ.get("PDF_MCP_MAX_WORKERS")
    if env is None:
        return False
    try:
        return int(env) <= 1
    except ValueError:
        return False


def _warm_sequential(
    pending: list[tuple[str, int]],
    budget_seconds: float,
    start: float,
    clock: Callable[[], float],
    cache: Any,
    embeddings: bool,
    model_name: str | None,
    embed: Callable[[list[str]], list[bytes]] | None,
    docs: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    emb_cached: Callable[[str], bool],
    want_sections: bool = False,
) -> tuple[list[str], bool, int]:
    """Sequential warm loop (today's semantics, verbatim): clock checked
    before each doc; per-doc failure -> skipped; appends to docs/skipped
    in place. A doc the budget interrupts mid-embedding is reported as a
    partial row and joins unprocessed; a doc whose text is already
    cached resumes through the batch loop without re-extraction.
    Returns (unprocessed, budget_exhausted, warmed)."""
    warmed = 0
    unprocessed: list[str] = []
    budget_exhausted = False
    deadline = start + budget_seconds
    for i, (path, _pages) in enumerate(pending):
        if i:
            # Let calls queued behind this warm run between documents, so
            # a quick pdf_info never waits out a whole corpus warm.
            yield_pdf_access()
        if clock() - start > budget_seconds:
            unprocessed = [p for p, _ in pending[i:]]
            budget_exhausted = True
            break
        try:
            text_pages = (
                _cached_pages(path, cache, False, model_name)
                if embeddings and model_name is not None
                else None
            )
            if text_pages is not None:
                # RESUME: text is warm, embed only the missing pages. This
                # doc never goes through _warm_one_doc (no re-extraction),
                # so it also never gets extractor.py's want_sections pass --
                # do it here instead, same best-effort/no-cost-if-already-
                # indexed shape as backfill_sections.
                assert embed is not None and model_name is not None
                if want_sections and cache.get_section_fts_coverage(path) == 0:
                    try:
                        from .section_detector import derive_sections

                        cache.index_sections(path, derive_sections(path))
                    except Exception as exc:  # noqa: BLE001 - best-effort
                        logger.warning(
                            "section indexing skipped for resume doc %s: %s",
                            path,
                            exc,
                        )
                texts = cache.get_pages_text(path, list(range(text_pages)))
                complete, embedded = _embed_doc_batched(
                    path, texts, cache, model_name, embed, deadline, clock
                )
                page_count = text_pages
            else:
                page_count, complete, embedded = _warm_one_doc(
                    path,
                    cache,
                    embeddings,
                    model_name,
                    embed,
                    deadline=deadline,
                    clock=clock,
                    want_sections=want_sections,
                )
        except Exception as e:
            skipped.append({"path": path, "reason": f"warm failed: {e}"})
            continue
        if not complete:
            docs.append(
                {
                    "path": path,
                    "status": "partial",
                    "pages": page_count,
                    "embeddings_cached": False,
                    "embedded_pages": embedded,
                    "text_coverage": _doc_coverage_label(path, cache),
                }
            )
            unprocessed = [path] + [p for p, _ in pending[i + 1 :]]
            budget_exhausted = True
            break
        warmed += 1
        docs.append(
            {
                "path": path,
                "status": "warmed",
                "pages": page_count,
                "embeddings_cached": emb_cached(path),
                "text_coverage": _doc_coverage_label(path, cache),
            }
        )
    return unprocessed, budget_exhausted, warmed


def _warm_concurrent(
    uncached: list[tuple[str, int]],
    workers: int,
    budget_seconds: float,
    start: float,
    clock: Callable[[], float],
    cache: Any,
    embeddings: bool,
    model_name: str | None,
    embed: Callable[[list[str]], list[bytes]] | None,
    docs: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    emb_cached: Callable[[str], bool],
    want_sections: bool = False,
) -> tuple[list[str], bool, int]:
    """Pool-scheduled warm: extraction in spawn workers, finalize in parent.

    Spawn context explicitly, on every OS: uniform cross-platform
    behavior, matches the benchmark, and avoids forking a parent whose
    onnxruntime threads (embeddings model) are not fork-safe. Jobs go to
    the shared ``WARM_POOL`` and outlive this call: at the deadline the
    call stops waiting, reports its in-flight docs as unprocessed and
    returns, and the next warm call collects or adopts those jobs
    (issue #82; see warm_pool). Workers never touch SQLite. On
    BrokenProcessPool, or an OSError from pool creation/submission or a
    worker dying on an OS-level failure (fd/semaphore exhaustion --
    EMFILE/EAGAIN surface here, not as BrokenProcessPool, since workers
    spawn lazily inside submit()), the pool is reset and the un-handled
    remainder finishes sequentially in-parent rather than escaping the
    tool.
    """
    warmed = 0
    pending = list(uncached)
    unprocessed: list[str] = []
    budget_exhausted = False
    handled: set[str] = set()
    deadline = start + budget_seconds
    in_flight: dict[Future[Any], str] = {}
    try:
        while pending or in_flight:
            while pending and len(in_flight) < workers:
                if clock() - start > budget_seconds:
                    budget_exhausted = True
                    unprocessed = [p for p, _ in pending]
                    pending = []
                    break
                path, _pages = pending.pop(0)
                fut = WARM_POOL.submit(_warm_extract_worker, path, want_sections)
                in_flight[fut] = path
            if not in_flight:
                break
            remaining = deadline - clock()
            if remaining <= 0:
                # Out of budget with extractions still running: leave them
                # to WARM_POOL for the next call instead of waiting here.
                budget_exhausted = True
                unprocessed += [p for p, _ in pending] + sorted(in_flight.values())
                pending = []
                in_flight = {}
                break
            done, _ = wait(
                list(in_flight),
                # The offline CLI passes an infinite budget, which wait()
                # cannot take as a timeout (OverflowError).
                timeout=remaining if math.isfinite(remaining) else None,
                return_when=FIRST_COMPLETED,
            )
            for fut in done:
                path = in_flight.pop(fut)
                WARM_POOL.forget(path, fut)
                try:
                    (
                        page_count_w,
                        metadata_w,
                        toc_w,
                        texts_w,
                        coverage_w,
                        layout_w,
                        sections_w,
                    ) = fut.result()
                    page_count, _complete, _embedded = _finalize_doc(
                        path,
                        page_count_w,
                        metadata_w,
                        toc_w,
                        texts_w,
                        coverage_w,
                        cache,
                        embeddings,
                        model_name,
                        embed,
                        layout=layout_w,
                        deadline=start + budget_seconds,
                        clock=clock,
                        sections=sections_w if want_sections else None,
                    )
                except BrokenProcessPool:
                    raise
                except OSError:
                    # Worker died on an OS-level failure (not a pool
                    # crash): treat like BrokenProcessPool -- re-raise
                    # to trigger the sequential fallback below rather
                    # than silently skipping just this doc, since the
                    # same OS pressure likely affects the rest of the
                    # pool too.
                    raise
                except Exception as e:
                    handled.add(path)
                    skipped.append({"path": path, "reason": f"warm failed: {e}"})
                else:
                    handled.add(path)
                    if not _complete:
                        docs.append(
                            {
                                "path": path,
                                "status": "partial",
                                "pages": page_count,
                                "embeddings_cached": False,
                                "embedded_pages": _embedded,
                                "text_coverage": _doc_coverage_label(path, cache),
                            }
                        )
                        unprocessed.append(path)
                        budget_exhausted = True
                    else:
                        warmed += 1
                        docs.append(
                            {
                                "path": path,
                                "status": "warmed",
                                "pages": page_count,
                                "embeddings_cached": emb_cached(path),
                                "text_coverage": _doc_coverage_label(path, cache),
                            }
                        )
                # Let calls queued behind this warm run between
                # documents, so a quick pdf_info never waits out a
                # whole corpus warm. BrokenProcessPool/OSError above
                # re-raise before reaching here, which is correct: the
                # pool is being torn down, not paused between docs.
                yield_pdf_access()
    except (BrokenProcessPool, OSError):
        # The pool is unusable: drop it and every job in it, and
        # re-extract the un-handled docs sequentially below (rare path,
        # accepted).
        WARM_POOL.reset()
        rest = [item for item in uncached if item[0] not in handled]
        unprocessed, budget_exhausted, seq_warmed = _warm_sequential(
            rest,
            budget_seconds,
            start,
            clock,
            cache,
            embeddings,
            model_name,
            embed,
            docs,
            skipped,
            emb_cached,
            want_sections,
        )
        return unprocessed, budget_exhausted, warmed + seq_warmed
    WARM_POOL.release_if_idle()
    return unprocessed, budget_exhausted, warmed


def _collect_background(cache: Any) -> None:
    """Write extractions an earlier warm call left running (issue #82).

    Text only, like phase 1 of a two-phase warm: a doc that also needs
    embeddings resumes from this cached text in the normal flow. A job
    that failed is logged and dropped; the doc is extracted again when a
    call needs it.
    """
    for path, fut in WARM_POOL.take_finished():
        try:
            page_count, metadata, toc, texts, coverage, layout, sections = fut.result()
            _finalize_doc(
                path,
                page_count,
                metadata,
                toc,
                texts,
                coverage,
                cache,
                False,
                None,
                None,
                layout=layout,
                sections=sections,
            )
        except Exception as exc:  # noqa: BLE001 - one doc, retried later
            logger.warning("background extraction of %s failed: %s", path, exc)


class BackgroundEmbedder:
    """Embeds, between calls, the docs a warm call left text-only (#89).

    A 500-doc warm had its text in 90 s but needed 35 more calls (about
    27 minutes) for embeddings, because embedding stopped whenever a call
    returned. After a call, this thread keeps embedding those docs from
    cached text, smallest first, in the same durable batches.

    It writes from the server process under ``PDF_ACCESS`` like any call,
    but takes the lock only when no call holds or waits for it and gives
    it up at every yield until waiting calls are done (``background_access``).
    Any embedding warm call, ``pdf_cache_clear`` and server exit stop it; a batch
    encoded after the stop is dropped, never written.
    ``PDF_MCP_BACKGROUND_EMBED=0`` turns it off.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stop: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._pending: list[str] = []

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("PDF_MCP_BACKGROUND_EMBED", "1").strip() != "0"

    def start(
        self,
        docs: list[tuple[str, int]],
        cache: Any,
        model_name: str,
        embed: Callable[[list[str]], list[bytes]],
    ) -> int:
        """Embed ``docs`` ((path, pages) pairs) in the background; returns
        how many were handed over (0 when off or nothing is pending)."""
        self.stop()
        if not docs or not self.enabled():
            return 0
        order = [p for p, _ in sorted(docs, key=lambda d: (d[1], d[0]))]
        stop = threading.Event()
        thread = threading.Thread(
            target=self._run,
            args=(order, cache, model_name, embed, stop),
            name="pdf-mcp-background-embed",
            daemon=True,
        )
        with self._lock:
            self._stop = stop
            self._thread = thread
            self._pending = list(order)
        thread.start()
        return len(order)

    def stop(self) -> None:
        """Ask the thread to stop. Never waits: the caller may hold the
        lock the thread needs to finish its current step."""
        with self._lock:
            if self._stop is not None:
                self._stop.set()
            self._stop = None
            self._pending = []

    def pending(self) -> list[str]:
        with self._lock:
            return list(self._pending)

    def join(self, timeout: float) -> bool:
        """Wait for the thread to end (tests, shutdown); True if it did."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _done(self, stop: threading.Event, path: str) -> None:
        with self._lock:
            if self._stop is stop and path in self._pending:
                self._pending.remove(path)

    def _run(
        self,
        paths: list[str],
        cache: Any,
        model_name: str,
        embed: Callable[[list[str]], list[bytes]],
        stop: threading.Event,
    ) -> None:
        def guarded(texts: list[str]) -> list[bytes]:
            vecs = embed(texts)
            if stop.is_set():
                raise BackgroundStopped
            return vecs

        for path in paths:
            if stop.is_set():
                return
            try:
                with background_access(stop):
                    pages = _cached_pages(path, cache, False, model_name)
                    if pages is not None:
                        texts = cache.get_pages_text(path, list(range(pages)))
                        _embed_doc_batched(
                            path, texts, cache, model_name, guarded, float("inf")
                        )
            except BackgroundStopped:
                return
            except Exception as exc:  # noqa: BLE001 - one doc; a call retries it
                logger.warning("background embedding of %s failed: %s", path, exc)
            self._done(stop, path)


BACKGROUND_EMBED = BackgroundEmbedder()


def _warm_batch(
    items: list[tuple[str, int]],
    budget_seconds: float,
    start: float,
    clock: Callable[[], float],
    cache: Any,
    embeddings: bool,
    model_name: str | None,
    embed: Callable[[list[str]], list[bytes]] | None,
    docs: list[dict[str, Any]],
    skipped: list[dict[str, str]],
    emb_cached: Callable[[str], bool],
    sections: bool,
) -> tuple[list[str], bool, int]:
    """Warm `items` sequentially or in the spawn pool (worker count from
    the mode-dependent cap). Returns (unprocessed, budget_exhausted, warmed)."""
    if _warm_in_process(len(items)):
        return _warm_sequential(
            items,
            budget_seconds,
            start,
            clock,
            cache,
            embeddings,
            model_name,
            embed,
            docs,
            skipped,
            emb_cached,
            sections,
        )
    return _warm_concurrent(
        items,
        _warm_worker_count(len(items), embeddings),
        budget_seconds,
        start,
        clock,
        cache,
        embeddings,
        model_name,
        embed,
        docs,
        skipped,
        emb_cached,
        sections,
    )


def warm_docs(
    files: list[str],
    budget_seconds: float,
    cache: Any,
    embeddings: bool = False,
    model_name: str | None = None,
    embed: Callable[[list[str]], list[bytes]] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sections: bool = False,
    cold_embed_slice_seconds: float | None = None,
    text_first: bool = True,
    keep_failed_pending: bool = False,
) -> dict[str, Any]:
    """Budgeted warm loop over a resolved corpus.

    With ``embeddings`` (and an encoder) the warm runs in two phases:
    text for every cold doc first, then embeddings for the resume docs
    and the docs just extracted, from cached text. Docs left without
    complete embeddings come back in ``emb_pending`` (rows ``text_only``
    or ``partial``) and stay in ``unprocessed``.
    ``cold_embed_slice_seconds``, when set and this call extracted at
    least one doc, caps the embedding phase at that many seconds so a
    cold search can answer by keyword quickly; a call that extracts
    nothing keeps its full budget for embeddings.
    ``text_first=False`` keeps the single pass per doc (extract, then
    embed) for callers that cannot use text alone (semantic search).
    ``keep_failed_pending``: an embedding failure normally files the doc
    under ``skipped`` with its reason, so callers looping on
    ``unprocessed`` terminate; a keyword-first search passes True to keep
    the doc searchable as a ``text_only`` row carrying ``embed_error``.

    ``sections``, when true, also builds the section-granularity FTS5
    index (see ``backfill_sections`` and ``extractor._warm_extract_worker``'s
    ``want_sections``) for every doc this call touches -- both newly
    extracted and already-cached. Off by default: it adds real per-doc
    cost (~32ms/page for a heuristic-fallback doc with no TOC, measured
    in benchmark_data/warm_parallelism_strix.md) on top of text
    extraction, which a budget-constrained caller may not want to spend.
    Unlike the newly-extracted case (charged against the budget like the
    rest of that doc's warm), backfilling an already-cached doc's section
    index has no other budgeted work to piggyback on -- so it is checked
    against ``budget_seconds`` on its own (see ``backfill_sections``); a
    doc the deadline cuts off there joins ``unprocessed`` rather than
    running unbounded.

    Cached docs' text/embeddings are free (never charged against the
    budget). Uncached
    docs warm smallest-first, atomically per doc, extracted in the
    shared ``WARM_POOL``. At the deadline the call stops waiting: docs
    still extracting are reported unprocessed and left running, and the
    next call writes their results first (issue #82). Only the
    in-process path (``PDF_MCP_MAX_WORKERS`` <= 1) checks the clock
    between docs and can overshoot by one doc. Per-doc failures land
    in ``skipped`` and never abort the batch. The returned ``docs``
    list is sorted by path so successive envelopes (first warm vs
    resume) diff cleanly.

    Every reported row is re-read from the cache before the envelope is
    returned, and ``warm_complete``/``unwarmed`` report that verified
    state. A ``docs`` row therefore means the cache holds the document,
    not merely that a write was attempted.

    Each doc row carries ``embeddings_cached``: actual embeddings cache
    state for ``model_name`` (not an echo of the ``embeddings`` request
    flag), so a text-only call still answers whether an embeddings pass
    is needed. Pass ``model_name`` even when ``embeddings`` is False to
    get that report; with ``model_name=None`` it reads False.
    """

    def _emb_cached(path: str) -> bool:
        if model_name is None:
            return False
        # Same gate warm uses to skip a doc, so the envelope cannot report a
        # doc as embedded that warm would still re-embed (layout included).
        return _cached_pages(path, cache, True, model_name) is not None

    start = clock()
    docs: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    uncached: list[tuple[str, int]] = []
    if embeddings and embed is not None:
        # This call embeds now; the tool hands what is still pending back
        # to the background thread when it returns. A text-only call leaves
        # it running: it only works while no call holds the lock anyway.
        BACKGROUND_EMBED.stop()
    _collect_background(cache)

    for path in files:
        pages = _cached_pages(path, cache, embeddings, model_name)
        if pages is not None:
            docs.append(
                {
                    "path": path,
                    "status": "cached",
                    "pages": pages,
                    "embeddings_cached": _emb_cached(path),
                    "text_coverage": _doc_coverage_label(path, cache),
                }
            )
            continue
        try:
            with open_pdf(path) as probe:
                uncached.append((path, len(probe)))
        except Exception as e:
            skipped.append({"path": path, "reason": f"unreadable: {e}"})

    # Profiles are new relative to existing caches: an explicit embeddings
    # warm repairs coverage on docs that are otherwise fully cached, so a
    # caller who warms gets the document arm without a search. Cheap
    # (~17ms per doc) and never charged against the budget, like cached
    # docs themselves.
    if embeddings and embed is not None and model_name is not None:
        cached_paths = [d["path"] for d in docs if d["status"] == "cached"]
        try:
            backfill_doc_profiles(cached_paths, cache, model_name, embed)
        except Exception as exc:  # noqa: BLE001
            logger.warning("doc profile backfill failed: %s", exc)

    warmed = 0
    unprocessed: list[str] = []
    budget_exhausted = False

    # Same idea for the section index: a doc already fully cached (from a
    # prior call, or from this call's own embeddings-only pass above) may
    # still lack it if this is the first call to request sections=True for
    # it. Cheap per doc relative to extraction/embedding, but real in
    # aggregate on a large already-cached corpus (~20ms/page measured,
    # benchmark_data/warm_parallelism_strix.md) -- so unlike the profile
    # backfill above, this one respects the budget: a doc the deadline
    # cuts off joins `unprocessed` instead of running unbounded, so
    # `warm_complete` stays honest and the next call picks up where this
    # one stopped.
    if sections:
        cached_paths = [d["path"] for d in docs if d["status"] == "cached"]
        try:
            _written, deferred = backfill_sections(
                cached_paths, cache, deadline=start + budget_seconds, clock=clock
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("section backfill failed: %s", exc)
        else:
            if deferred:
                unprocessed += deferred
                budget_exhausted = True

    uncached.sort(key=lambda item: item[1])
    resume = [
        item
        for item in uncached
        if embeddings
        and model_name is not None
        and _cached_pages(item[0], cache, False, model_name) is not None
    ]
    cold = [item for item in uncached if item not in resume]

    extracted_this_call = 0
    embed_stats: dict[str, Any] = {"pages": 0, "seconds": 0.0}
    two_phase = (
        text_first and embeddings and embed is not None and model_name is not None
    )
    if two_phase and not budget_exhausted:
        assert embed is not None and model_name is not None
        # Phase 1: text for every cold doc, text worker cap, no embeddings.
        # Keyword search needs only text, so text always takes the budget
        # first (cold first-call spike 2026-09-28: 42 of 100 docs searched
        # when text and embeddings shared one pass per doc).
        text_rows: list[dict[str, Any]] = []
        p1_unproc, budget_exhausted, _ = _warm_batch(
            cold,
            budget_seconds,
            start,
            clock,
            cache,
            False,
            model_name,
            None,
            text_rows,
            skipped,
            _emb_cached,
            sections,
        )
        extracted = [(str(r["path"]), int(r["pages"])) for r in text_rows]
        extracted_this_call = len(extracted)
        pages_of = dict(resume + extracted)
        # Phase 2: embed resume docs and the docs Phase 1 just extracted,
        # smallest first, from cached text (the resume branch of
        # _warm_sequential; no re-extraction).
        to_embed = sorted(resume + extracted, key=lambda item: item[1])
        p2_start = clock()
        p2_budget = max(0.0, budget_seconds - (p2_start - start))
        if cold_embed_slice_seconds is not None and extracted_this_call:
            p2_budget = min(p2_budget, cold_embed_slice_seconds)
        before = {
            p: _embedded_pages_count(p, cache, model_name) or 0 for p, _ in to_embed
        }
        emb_rows: list[dict[str, Any]] = []
        p2_errors: list[dict[str, str]] = []
        p2_unproc, p2_exhausted, _ = _warm_sequential(
            to_embed,
            p2_budget,
            p2_start,
            clock,
            cache,
            True,
            model_name,
            embed,
            emb_rows,
            p2_errors,
            _emb_cached,
            sections,
        )
        embed_stats["seconds"] = round(max(0.0, clock() - p2_start), 3)
        embed_errors = {e["path"]: e["reason"] for e in p2_errors}
        for path_err, reason in embed_errors.items():
            logger.warning("embedding failed for %s: %s", path_err, reason)
        if keep_failed_pending:
            # The text is cached and keyword-searchable: keep the doc
            # pending (with the reason) so the search still covers it.
            p2_unproc += list(embed_errors)
        else:
            skipped.extend(p2_errors)
        by_path: dict[str, dict[str, Any]] = {
            str(r["path"]): r for r in text_rows if r["path"] not in embed_errors
        }
        for r in emb_rows:
            by_path[str(r["path"])] = r
        for p in p2_unproc:
            if by_path.get(p, {}).get("status") != "partial":
                by_path[p] = {
                    "path": p,
                    "status": "text_only",
                    "pages": pages_of.get(p, 0),
                    "embeddings_cached": False,
                    "text_coverage": _doc_coverage_label(p, cache),
                }
            if p in embed_errors:
                by_path[p]["embed_error"] = embed_errors[p]
        docs.extend(by_path.values())
        unprocessed += p1_unproc + [p for p in p2_unproc if p not in unprocessed]
        budget_exhausted = budget_exhausted or p2_exhausted
        embed_stats["pages"] = sum(
            max(0, (_embedded_pages_count(p, cache, model_name) or 0) - before[p])
            for p, _ in to_embed
        )
    elif two_phase:
        unprocessed += [p for p, _ in resume + cold]
    else:
        if resume and not budget_exhausted:
            # Resume docs first: they need no extraction, so they never go
            # to the pool, and finishing an interrupted giant is the
            # natural convergence order.
            unprocessed, budget_exhausted, warmed = _warm_sequential(
                resume,
                budget_seconds,
                start,
                clock,
                cache,
                embeddings,
                model_name,
                embed,
                docs,
                skipped,
                _emb_cached,
                sections,
            )
        elif resume:
            unprocessed += [p for p, _ in resume]
        if cold and not budget_exhausted:
            more_unproc, budget_exhausted, more_warmed = _warm_batch(
                cold,
                budget_seconds,
                start,
                clock,
                cache,
                embeddings,
                model_name,
                embed,
                docs,
                skipped,
                _emb_cached,
                sections,
            )
            unprocessed += more_unproc
            warmed += more_warmed
        elif cold:
            unprocessed += [p for p, _ in cold]

    # Verification pass. Every row above is a claim about which branch
    # ran, not about what landed in SQLite, so a write that never became
    # visible was invisible to the caller too: a 500-doc field warm
    # returned `unprocessed: []` while 21 documents held no metadata row,
    # and the benchmark built on that cache read a uniform doc-NDCG 0.929
    # on every arm before anyone checked. Re-reading cache state here is
    # the only way the envelope can be trusted. Measured at ~0.9ms per
    # doc (88ms per 100, 490ms per 500), which about doubles an
    # all-cached resume call and is noise against any call that actually
    # warms something. A doc that fails the re-read is routed by what it
    # claimed: a doc just *warmed* whose row will not read back has a
    # real problem that a retry under the same conditions repeats, so it
    # is reported skipped and the loop is allowed to end; a doc the
    # pre-scan read as *cached* was invalidated mid-call (file touched,
    # TTL sweep) and is genuinely retryable, so it joins `unprocessed`.
    verified: list[dict[str, Any]] = []
    for row in docs:
        row_path = str(row["path"])
        if row["status"] == "partial":
            # Partial progress is re-read from the cache, never echoed
            # from the loop; the path is already in unprocessed. A doc
            # whose text was invalidated mid-call drops its row and
            # stays retryable via unprocessed.
            count = _embedded_pages_count(row_path, cache, model_name or "")
            if count is None:
                continue
            row["embedded_pages"] = count
            verified.append(row)
            continue
        if row["status"] == "text_only":
            # Text-ready, embeddings pending: verified against the text
            # only. A doc whose text vanished drops its row; it is already
            # in unprocessed.
            if _cached_pages(row_path, cache, False, model_name) is not None:
                verified.append(row)
            continue
        if _cached_pages(row_path, cache, embeddings, model_name) is not None:
            verified.append(row)
            continue
        if row["status"] == "warmed":
            warmed -= 1
            skipped.append(
                {
                    "path": row_path,
                    "reason": "warmed but not readable back from cache",
                }
            )
        else:
            unprocessed.append(row_path)

    emb_pending = sorted(
        str(r["path"]) for r in verified if r["status"] in ("partial", "text_only")
    )
    warmed = sum(1 for r in verified if r["status"] == "warmed")
    unwarmed = len(unprocessed) + len(skipped)
    return {
        "docs": sorted(verified, key=lambda d: str(d["path"])),
        "unprocessed": unprocessed,
        "skipped": skipped,
        "warmed_this_call": warmed,
        "budget_exhausted": budget_exhausted,
        "emb_pending": emb_pending,
        "extracted_this_call": extracted_this_call,
        "embed_stats": embed_stats,
        # Authoritative "is this corpus usable now" signal, read from the
        # cache rather than inferred. `unprocessed` alone answers only
        # "did the budget run out".
        "warm_complete": unwarmed == 0,
        "unwarmed": unwarmed,
    }


def _doc_coverage_label(path: str, cache: Any) -> str:
    """text_coverage_label for a doc already in cache (any warm row site).

    Reads the metadata row's coverage map, counting OCR text as text
    (issue #103); a missing row reads "none" (defensive: every caller runs
    after a successful warm or cache hit).
    """
    from .corpus_ocr import effective_coverage

    return text_coverage_label(effective_coverage(path, cache))


def text_coverage_label(coverage: list[dict[str, int]]) -> str:
    """Collapse a per-page coverage map into a triage label.

    "full" when every page has text, "none" when no page does,
    else "partial". An empty map (zero-page doc) reads as "none".
    """
    pages_with_text = sum(1 for c in coverage if c["text_chars"] > 0)
    if coverage and pages_with_text == len(coverage):
        return "full"
    if pages_with_text == 0:
        return "none"
    return "partial"


def about_terms(cache: Any, paths: list[str], limit: int = 8) -> dict[str, list[str]]:
    """Each document's most distinctive stored terms relative to the corpus.

    tf * log(1 + N / df) over the cached term lists only (no page text
    read). A readability aid on overview cards, validated by inspection;
    it makes no retrieval claim. Latin tokens only: CJK documents get an
    empty list (documented limitation).
    """
    terms_by_doc = cache.get_doc_terms(paths)
    n_docs = len(paths)
    df: dict[str, int] = {}
    for terms in terms_by_doc.values():
        for t in terms:
            df[t] = df.get(t, 0) + 1
    out: dict[str, list[str]] = {}
    for path in paths:
        terms = terms_by_doc.get(path)
        if not terms:
            out[path] = []
            continue
        ranked = sorted(
            terms.items(),
            key=lambda kv: (-kv[1] * math.log(1.0 + n_docs / df[kv[0]]), kv[0]),
        )
        out[path] = [t for t, _c in ranked[:limit]]
    return out


# Exporter boilerplate that reads as "no title" for triage purposes.
# Matched case-insensitively; "untitled" is a prefix match (iWork
# exports produce e.g. "Untitled 3.pages").
_PLACEHOLDER_TITLES = {"pdf document"}

# Tooling residue in the title field, measured on 579 local PDFs: the arXiv
# stamp, Word's export prefix, SEC accession numbers, a print-driver name,
# source file names, and a typesetter's "<job id> <first>..<last>" page range
# (14 of the 120 journal PDFs in DocHop-QA).
_JUNK_TITLE = re.compile(
    r"^(?:arxiv:|microsoft (?:word|powerpoint|excel) - |printmgr\b)"
    r"|^\d{10}-\d{2}-\d{6}$"
    r"|^\S+ \d+\.\.\d+$"
    r"|\.(?:docx?|pptx?|xlsx?|indd|qxd|qxp|pmd|dvi|tex|eps|ps|ren|fm|pdf)$",
    re.IGNORECASE,
)


def _clean_title(title: Any) -> str | None:
    """Null out empty/whitespace and known-placeholder titles."""
    if not isinstance(title, str):
        return None
    stripped = title.strip()
    if not stripped:
        return None
    low = stripped.lower()
    if low in _PLACEHOLDER_TITLES or low.startswith("untitled"):
        return None
    # Scanner/exporter artifacts: underscore-wrapped (e.g. _WATERMARKED_)
    # or an embedded triple-underscore marker (real field sample:
    # "506673___CLEANLPDF_LAN_...PDF"). Three underscores, not two, so
    # legitimate titles mentioning dunder names (__init__) survive.
    if stripped.startswith("_") and stripped.endswith("_"):
        return None
    if "___" in stripped:
        return None
    if _JUNK_TITLE.search(stripped) or sum(c.isalpha() for c in stripped) < 2:
        return None
    return stripped


def doc_title(path: str, meta: dict[str, Any] | None, cache: Any) -> str:
    """The never-null title: clean metadata, then page 1, then the filename.

    Page 1 is read on first use, not at warm, so documents already in a cache
    get a title without being warmed again. Callers hold the PDF lock. A read
    that fails is not recorded, so the next call tries again.
    """
    stem = Path(path).stem
    if meta is None:
        return stem
    title = _clean_title((meta.get("metadata") or {}).get("title"))
    if title:
        return title
    guess = meta.get("title_guess")
    if guess is None:
        try:
            doc = open_pdf(path)
            try:
                guess = guess_page_title(doc[0]) if len(doc) else None
            finally:
                doc.close()
        except Exception as exc:  # noqa: BLE001 - a title is never worth failing
            logger.debug("no page 1 title for %s: %s", path, exc)
            return stem
        guess = guess or ""
        cache.save_title_guess(path, guess)
    return str(guess) or stem


def build_overview_card(
    path: str,
    cache: Any,
    from_cache: bool,
    about: list[str] | None = None,
) -> dict[str, Any]:
    """Build one triage card from cached data only (doc must be warm).

    Junk metadata is filtered rather than passed through: whitespace-only
    TOC entries are dropped and placeholder titles fall back to the
    page 1 and then the filename stem (never null, unified with search's
    doc_title), since the cards exist for orientation."""
    meta = cache.get_metadata(path)
    toc = meta.get("toc") or []
    title = doc_title(path, meta, cache)
    toc_top = [
        (e.get("title") or "").strip()
        for e in toc
        if e["level"] == 1 and (e.get("title") or "").strip()
    ]
    return {
        "path": path,
        "title": title,
        "pages": meta["page_count"],
        "toc_top": toc_top[:8],
        # Post-filter reality: a TOC whose every title is whitespace is
        # junk for orientation and section titling alike, so it reads
        # as no TOC. Any level counts, not just the level-1 preview.
        "has_toc": any((e.get("title") or "").strip() for e in toc),
        "text_coverage": _doc_coverage_label(path, cache),
        "about": list(about or []),
        "size_bytes": meta["file_size"],
        "from_cache": from_cache,
    }


def rrf_fuse_doc_rankings(
    rank_lists: list[list[tuple[str, int]]],
    k: int = CORPUS_RRF_K,
    top_k: int | None = None,
    scores: dict[tuple[str, int], float] | None = None,
) -> list[tuple[str, int]]:
    """Fuse per-document rank lists into one global ranking via RRF.

    Each inner list is one document's (doc_path, page) hits, best first.
    Every item appears in exactly one list, so the fused score is
    1 / (k + rank): items interleave by within-document rank.

    That leaves every document's rank-1 page tied at 1/(k+0), and the
    tie covers the whole top of the ranking whenever many documents
    match. `scores` breaks those ties by relevance -- pass the per-page
    BM25 relevance from the per-document search, higher meaning better.
    Without it the tie falls to (doc_path, page), i.e. alphabetical
    order, which carries no relevance at all: a query matching 98 of 100
    documents returned the 10 alphabetically-first ones and scored 0.000
    doc-NDCG, and the same degeneracy silently inflated the stage-2
    spike's multi_doc class, whose labelled documents sorted early.

    BM25 here is computed per document, so scores are not calibrated
    across documents the way a corpus-wide index would calibrate them.
    They are still a real signal -- a document where the query terms are
    rare scores above one where they are boilerplate -- and any relevance
    signal beats sorting by filename. Ranking quality is measured by the
    `paraphrase` class in `benchmark_data/corpus_search`.

    Ties in `scores` (and missing entries, which sort last) fall back to
    (doc_path, page) so the result stays deterministic.
    """
    lookup = scores or {}
    scored: list[tuple[float, float, str, int]] = []
    for hits in rank_lists:
        for rank, (doc, page) in enumerate(hits):
            relevance = lookup.get((doc, page), float("-inf"))
            scored.append((1.0 / (k + rank), relevance, doc, page))
    scored.sort(key=lambda t: (-t[0], -t[1], t[2], t[3]))
    fused = [(doc, page) for _s, _r, doc, page in scored]
    return fused[:top_k] if top_k is not None else fused


def rrf_fuse_rankings_scored(
    rankings: list[tuple[list[tuple[str, int]], float]],
    k: int = CORPUS_RRF_K,
    top_k: int | None = None,
) -> list[tuple[tuple[str, int], float]]:
    """Weighted RRF across N global rankings, returning fused scores.

    Each entry is (ranking, weight); an item's score is the sum of
    weight / (k + rank) over every list it appears in (Cormack et al.
    2009, with the per-list weight extension). Hybrid corpus search
    passes [(keyword, 1.0 or CORPUS_KW_FULL_WEIGHT on a full match),
    (semantic, 1.0), (doc_arm, CORPUS_DOC_ARM_WEIGHT)]. Ties break by
    (doc_path, page), so a document rename never reorders results except
    at exact ties.
    """
    scores: dict[tuple[str, int], float] = {}
    for ranking, weight in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + weight / (k + rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1]))
    return ordered[:top_k] if top_k is not None else ordered


def rrf_fuse_two_rankings_scored(
    a: list[tuple[str, int]],
    b: list[tuple[str, int]],
    k: int = CORPUS_RRF_K,
    top_k: int | None = None,
) -> list[tuple[tuple[str, int], float]]:
    """Two-list RRF at weight 1.0 each (single-doc hybrid and the keyword
    paths). A wrapper over rrf_fuse_rankings_scored so both stay
    byte-identical to the pre-document-arm fusion."""
    return rrf_fuse_rankings_scored([(a, 1.0), (b, 1.0)], k=k, top_k=top_k)


def rrf_fuse_two_rankings(
    a: list[tuple[str, int]],
    b: list[tuple[str, int]],
    k: int = CORPUS_RRF_K,
    top_k: int | None = None,
) -> list[tuple[str, int]]:
    """RRF across two global rankings (auto mode: keyword + semantic).

    The same (doc_path, page) may appear in both lists; its RRF
    contributions add. Ties break deterministically by (doc_path, page).
    """
    ordered = rrf_fuse_two_rankings_scored(a, b, k=k, top_k=top_k)
    return [item for item, _s in ordered]
