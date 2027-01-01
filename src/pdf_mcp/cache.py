"""
SQLite-based cache for PDF data persistence across MCP server restarts.
"""

import contextlib
import json
import logging
import os
import re
import shutil
import sqlite3
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from pdf_mcp import content_trust
from pdf_mcp.script_marks import has_strippable, strip_marks, strip_with_map
from pdf_mcp.chart_extractor import CHART_EXTRACTION_VERSION
from pdf_mcp.extractor import (
    EXCERPT_ELLIPSIS,
    TABLE_EXTRACTION_VERSION,
    widen_to_token_bounds,
)
from pdf_mcp.embedder import DEFAULT_MODEL
from pdf_mcp.layout_tables import LAYOUT_TABLE_VERSION
from pdf_mcp.section_detector import Section

logger = logging.getLogger(__name__)


def _unlink_quietly(path: str) -> None:
    """Best-effort delete of a cached image or render file.

    Losing the file is never worth failing the caller for: a second server
    starting on the same cache deletes the same expired files at the same
    moment, and on Windows the loser gets PermissionError (WinError 5), not
    FileNotFoundError, which used to abort startup during import (#74). A
    file another process holds open (WinError 32) is also left behind; the
    DB rows go regardless, so the cost is one orphan PNG.
    """
    if path == "__sentinel__":
        return
    try:
        Path(path).unlink()
    except OSError as exc:
        logger.debug("Could not delete cached file %s: %s", path, exc)


# FTS5 virtual table schema for full-text search with Porter stemmer.
# Must be created in a separate conn.execute() call (not inside executescript)
# so that FTS5 unavailability can be caught in isolation.
_FTS5_TABLE_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS pdf_search_fts USING fts5("
    "file_path UNINDEXED, "
    "page_num UNINDEXED, "
    "text, "
    "orig_text UNINDEXED, "
    "tokenize='porter unicode61'"
    ")"
)

_FTS5_SECTION_TABLE_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS pdf_section_fts USING fts5("
    "file_path UNINDEXED, "
    "section_id UNINDEXED, "
    "title, "
    "text, "
    "start_page UNINDEXED, "
    "end_page UNINDEXED, "
    "title_source UNINDEXED, "
    "orig_title UNINDEXED, "
    "orig_text UNINDEXED, "
    "tokenize='porter unicode61'"
    ")"
)

# Segmented (CJK + Indic) tables. Their tokenizer keeps combining marks
# inside a token so an Indic syllable ("की") is one term and never matches a
# different vowel sign ("के"). Probed once per process (`_probe_segmented_
# tokenizer`); a SQLite build without the `categories` option gets the legacy
# string, and the literal-substring post-filter in `_cjk_excerpt` still keeps
# results exact.
_TOKENIZER_SEGMENTED = "unicode61 categories 'L* N* Co M*'"
_TOKENIZER_SEGMENTED_LEGACY = "unicode61"


def _cjk_table_schema(tokenizer: str) -> str:
    return (
        "CREATE VIRTUAL TABLE IF NOT EXISTS pdf_search_fts_cjk USING fts5("
        "file_path UNINDEXED, "
        "page_num UNINDEXED, "
        "text, "
        f'tokenize="{tokenizer}"'
        ")"
    )


def _cjk_section_table_schema(tokenizer: str) -> str:
    return (
        "CREATE VIRTUAL TABLE IF NOT EXISTS pdf_section_fts_cjk USING fts5("
        "file_path UNINDEXED, "
        "section_id UNINDEXED, "
        "title, "
        "text, "
        "start_page UNINDEXED, "
        "end_page UNINDEXED, "
        "title_source UNINDEXED, "
        f'tokenize="{tokenizer}"'
        ")"
    )


def _probe_segmented_tokenizer() -> str:
    """Return the segmented tokenizer string this SQLite build accepts."""
    try:
        with contextlib.closing(sqlite3.connect(":memory:")) as conn:
            conn.execute(
                "CREATE VIRTUAL TABLE probe USING fts5("
                f'x, tokenize="{_TOKENIZER_SEGMENTED}")'
            )
        return _TOKENIZER_SEGMENTED
    except sqlite3.OperationalError as exc:
        logger.warning(
            "SQLite %s rejected the FTS5 unicode61 'categories' option (%s); "
            "Indic keyword search falls back to the legacy tokenizer.",
            sqlite3.sqlite_version,
            exc,
        )
        return _TOKENIZER_SEGMENTED_LEGACY


# German mirror tables ([fts] language = "de"). Stemming is done in Python
# (snowballstemmer) before insert/query, so the tokenizer here only needs
# unicode61's word-boundary + diacritic-folding behavior, same as the CJK
# tables — porter would double-stem (English rules) whatever the German
# stemmer already normalized.
_FTS5_DE_TABLE_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS pdf_search_fts_de USING fts5("
    "file_path UNINDEXED, "
    "page_num UNINDEXED, "
    "text, "
    "tokenize='unicode61'"
    ")"
)

_FTS5_DE_SECTION_TABLE_SCHEMA = (
    "CREATE VIRTUAL TABLE IF NOT EXISTS pdf_section_fts_de USING fts5("
    "file_path UNINDEXED, "
    "section_id UNINDEXED, "
    "title, "
    "text, "
    "start_page UNINDEXED, "
    "end_page UNINDEXED, "
    "title_source UNINDEXED, "
    "tokenize='unicode61'"
    ")"
)


# Bump when text-extraction logic changes so cached text + everything derived
# from it (embeddings, FTS indexes) is dropped and rebuilt. v1: column-aware
# reading order for multi-column PDFs. v2: suppress the column path on sparse
# grids (e.g. author/affiliation blocks on academic title pages) that v1
# mis-read column-major — drops v1's scrambled title-page text/embeddings/FTS.
# 14: purge text that v3.0.0 to v3.2.0 may have cached from the WRONG page:
#     grouped blocks were memoized under id(lines), so after the in-process
#     line cache evicted a page, a later page whose line list reused that
#     address got the dead page's text. Affected rows cannot be told apart.
# 13: ff/ffi ligature halves kept
# 12: spanning bands must be wide, not just two-sided (table cells)
# 11: spanning rows no longer split at the gutter
# 10: layout-checked chunked embeddings (9 was interim)
_EXTRACTION_VERSION = 14

# Per-connection pragmas. Both reset on every open, unlike journal_mode which
# is persistent in the database file (see _connect / _init_db).
_BUSY_TIMEOUT_MS = 5000

_FTS_TOKEN_STRIP = re.compile(r'["()*:^]')
_NO_MATCH_SENTINEL = '"__pdfmcp_no_match_sentinel__"'

# Unicode blocks treated as CJK for character-split FTS tokenization. Covers
# the high-frequency core; rarer blocks (CJK Ext-B+, Hangul Jamo) intentionally
# fall through to whole-token (old behavior) — a documented gap, not a surprise.
_CJK_RANGES: tuple[tuple[int, int], ...] = (
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0x3400, 0x4DBF),  # CJK Extension A
    (0x3040, 0x309F),  # Hiragana
    (0x30A0, 0x30FF),  # Katakana
    (0xAC00, 0xD7AF),  # Hangul Syllables
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0xFF00, 0xFFEF),  # Halfwidth/Fullwidth Forms
)

# Indic blocks share the segmented index with CJK. Their combining marks
# (vowel signs, virama, nukta) are part of the syllable, so a syllable is one
# token: a base character plus every mark after it. Whole words would fail
# on extracted text that lost its inter-word spaces (measured on a CDC Hindi
# PDF); syllables keep the literal-substring contract of the CJK path.
_INDIC_RANGES: tuple[tuple[int, int], ...] = (
    (0x0900, 0x0DFF),  # Devanagari through Sinhala
    (0xA8E0, 0xA8FF),  # Devanagari Extended
)

_SEGMENTED_RANGES = _CJK_RANGES + _INDIC_RANGES
_MARK_CATEGORIES = frozenset({"Mn", "Mc", "Me"})


def _char_class(codepoints: list[int]) -> str:
    """Regex character-class body covering *codepoints*, as compact ranges."""
    parts: list[str] = []
    run_start = prev = None
    for cp in sorted(codepoints) + [-2]:
        if prev is not None and cp == prev + 1:
            prev = cp
            continue
        if run_start is not None and prev is not None:
            lo, hi = re.escape(chr(run_start)), re.escape(chr(prev))
            parts.append(lo if run_start == prev else f"{lo}-{hi}")
        run_start = prev = cp
    return "".join(parts)


def _indic_codepoints(marks: bool) -> list[int]:
    return [
        cp
        for lo, hi in _INDIC_RANGES
        for cp in range(lo, hi + 1)
        if (unicodedata.category(chr(cp)) in _MARK_CATEGORIES) == marks
    ]


_CJK_CLASS = _char_class([cp for lo, hi in _CJK_RANGES for cp in range(lo, hi + 1)])
_SEGMENTED_RE = re.compile(
    "["
    + _char_class([cp for lo, hi in _SEGMENTED_RANGES for cp in range(lo, hi + 1)])
    + "]"
)
# One token per CJK character, one per Indic syllable (a base character and
# the combining marks after it).
_SEGMENT_TOKEN_RE = re.compile(
    f"[{_CJK_CLASS}]"
    f"|[{_char_class(_indic_codepoints(marks=False))}]"
    f"[{_char_class(_indic_codepoints(marks=True))}]*"
)


# Every table that holds rows for one document, keyed by file_path. A purge
# (file changed, file gone, TTL, size cap, invalidation) deletes from all of
# them; a table missing here leaks rows past every purge.
_PER_DOC_TABLES = (
    "pdf_metadata",
    "doc_usage",
    "page_text",
    "page_images",
    "page_tables",
    "page_layout_tables",
    "page_reread_tables",
    "page_embeddings",
    "page_blocks",
    "page_renders",
    "page_charts",
    "doc_profiles",
    "section_embeddings",
    "pdf_search_fts",
    "pdf_search_fts_cjk",
    "pdf_search_fts_de",
    "pdf_section_fts",
    "pdf_section_fts_cjk",
    "pdf_section_fts_de",
)
# Days a cached PDF may be missing before its rows are purged. Long enough
# that an external or network drive unplugged over a week keeps its cache.
_MISSING_GRACE_DAYS = 7
# Kept when a PDF changed on disk (see _purge_paths): the section index,
# and the document's usage record, which tracks use rather than content.
_KEPT_WHEN_CHANGED = frozenset(
    ("pdf_section_fts", "pdf_section_fts_cjk", "pdf_section_fts_de", "doc_usage")
)
# Last use of a document: the later of the two access stamps. Used by the
# TTL and the size cap over doc_usage u LEFT JOIN pdf_metadata m.
_LAST_USED_SQL = "MAX(u.accessed_at, COALESCE(m.accessed_at, u.accessed_at))"
# On-disk bytes per byte of _doc_size_estimates content: B-tree pages,
# indexes and FTS5 structure. Measured 1.27 on a 500-document warm cache
# (estimate 240.6 MB, file 305.2 MB). A constant, not a live ratio: FTS5
# deletes free almost no pages, so a ratio read from the file would grow
# after every eviction and evict more on every restart.
_ESTIMATE_TO_DISK = 1.3
# Wall-clock limit for stat-ing every cached path at startup. A stat on a
# dead hard-mounted network share can block for minutes, and the sweep runs
# before the server answers initialize; paths not stat-ed in time are left
# exactly as they are until the next sweep.
_STAT_DEADLINE_S = 5.0
# Seconds between touch() writes for one path: least-recently-used order
# only needs hour resolution, and a write per read would contend with warms.
_TOUCH_INTERVAL_S = 3600.0
# Paths per DELETE ... IN (...): under the 999-variable limit of old SQLite.
_PURGE_CHUNK = 500


def _whole_token_snippet(snippet: str, text: str) -> str:
    """Re-cut an FTS5 ``snippet()`` fragment on whole-token boundaries.

    snippet() emits a verbatim substring of the column, cut at tokenizer
    separators, with ``...`` added where it cut. Locating that substring in
    the page text and widening it (`widen_to_token_bounds`) restores the
    split token ("variable-length", not "length"; "0.30", not "30") and
    recomputes the markers from what was actually cut. Fail-safe: a fragment
    that cannot be located comes back unchanged.
    """
    if not snippet or not text:
        return snippet
    body = snippet
    if body.startswith(EXCERPT_ELLIPSIS):
        body = body[len(EXCERPT_ELLIPSIS) :]
    if body.endswith(EXCERPT_ELLIPSIS):
        body = body[: -len(EXCERPT_ELLIPSIS)]
    if not body.strip():
        return snippet
    i = text.find(body)
    if i < 0:
        return snippet
    return widen_to_token_bounds(text, i, i + len(body))


def _fts_pair(text: str | None) -> tuple[str | None, str | None]:
    """(indexed, original) for a porter FTS column.

    The indexed value has Arabic/Hebrew optional marks stripped; the original
    is kept only when stripping changed something, so Latin rows store NULL.
    """
    if text is None:
        return None, None
    stripped = strip_marks(text)
    return stripped, (text if stripped is not text else None)


def _locate_original(snippet: str, stored: str, original: str | None) -> str:
    """Whole-token excerpt in the ORIGINAL text for a porter ``snippet()``.

    ``stored`` is the indexed (mark-stripped) text the snippet was cut from;
    ``original`` is the row's ``orig_text`` (None when nothing was stripped,
    in which case this is exactly `_whole_token_snippet`). The snippet is
    found in ``stored``, its span mapped to ``original`` through
    `strip_with_map`, and widened there, so the excerpt keeps its marks.
    Fail-safe: an unlocatable fragment comes back as `_whole_token_snippet`
    would return it.
    """
    if original is None:
        return _whole_token_snippet(snippet, stored)
    body = snippet
    if body.startswith(EXCERPT_ELLIPSIS):
        body = body[len(EXCERPT_ELLIPSIS) :]
    if body.endswith(EXCERPT_ELLIPSIS):
        body = body[: -len(EXCERPT_ELLIPSIS)]
    stripped, index = strip_with_map(original)
    i = stripped.find(body) if body.strip() else -1
    if i < 0:
        return _whole_token_snippet(snippet, stored)
    return widen_to_token_bounds(original, index[i], index[i + len(body)])


def _strip_for_match(original: str) -> tuple[str, list[int] | None]:
    """(text to match against, offset map or None) for an excerpt builder.

    Pages without Arabic/Hebrew optional marks come back unchanged with no
    map, so the common path is untouched.
    """
    if not has_strippable(original):
        return original, None
    return strip_with_map(original)


def _find_token(text: str, token: str) -> tuple[int, int] | None:
    """Span of the first literal occurrence of a query token in *text*.

    A token with CJK or Indic characters must match exactly; a Latin token
    matches case-insensitively, as the FTS5 tokenizer already did.
    """
    if _contains_segmented(token):
        i = text.find(token)
        return None if i < 0 else (i, i + len(token))
    m = re.search(re.escape(token), text, re.IGNORECASE)
    return None if m is None else (m.start(), m.end())


def _count_token(text: str, token: str) -> int:
    """Occurrences of a query token in *text*, with `_find_token`'s rule."""
    if _contains_segmented(token):
        return text.count(token)
    return len(re.findall(re.escape(token), text, re.IGNORECASE))


def _contains_segmented(text: str) -> bool:
    """True if text contains any CJK or Indic character."""
    return _SEGMENTED_RE.search(text) is not None


def _segment_split(text: str) -> str:
    """Space out every CJK character and every Indic syllable.

    An Indic combining mark stays attached to the character before it, so
    "हिन्दी" becomes "हि न् दी". Other runs pass through. Defines the token
    boundary for BOTH the write path and the query escaper, so the two token
    streams cannot diverge. Idempotent. Arabic/Hebrew optional marks are
    stripped first (`strip_marks`), as on every keyword path.
    """
    spaced = _SEGMENT_TOKEN_RE.sub(r" \g<0> ", strip_marks(text))
    return " ".join(spaced.split())


def _escape_fts5_query(query: str) -> str:
    """
    Escape a user-supplied query for FTS5 MATCH expressions.

    Tokenises the query on whitespace, strips FTS5 reserved characters
    from each token, wraps each non-empty token in double-quotes, and
    joins with spaces. FTS5 treats space-separated quoted tokens as an
    implicit AND, so all words must appear on the same page; BM25 then
    ranks pages by combined token frequency. Word order does not matter.

    Returns a sentinel token that matches nothing when the query has no
    extractable tokens (e.g. only punctuation).
    """
    tokens: list[str] = []
    for raw in strip_marks(query).split():
        cleaned = _FTS_TOKEN_STRIP.sub("", raw)
        if cleaned:
            tokens.append(f'"{cleaned}"')
    if not tokens:
        return _NO_MATCH_SENTINEL
    return " ".join(tokens)


def _fts5_or_fallback(query: str) -> str | None:
    """
    OR-joined variant of `_escape_fts5_query`, or None when the query does
    not qualify for a retry.

    Callers run this only after the AND form matched no rows. A question-
    shaped query ("Greater China net sales decline in 2024") otherwise
    returns nothing whenever a single word is absent from the page --
    "decline" where the filing says "decreased" -- even though the rest of
    the query identifies the page precisely. BM25 still ranks pages
    carrying more (and rarer) query terms first, so recovered results stay
    ordered sensibly.

    Queries of one or two tokens do NOT qualify. Two terms is a deliberate
    conjunction ("pgvector unicorn"), where AND's guarantee that every term
    is present is the point; relaxing it there would trade precision for
    recall in exactly the case the caller was being specific. The fallback
    targets longer queries, where some words are incidental connective
    tissue rather than search terms.
    """
    tokens: list[str] = []
    for raw in strip_marks(query).split():
        cleaned = _FTS_TOKEN_STRIP.sub("", raw)
        if cleaned:
            tokens.append(f'"{cleaned}"')
    if len(tokens) < 3:
        return None
    return " OR ".join(tokens)


# Function words dropped from the corpus-wide partial-match tier. BM25's
# IDF already discounts them, but a page matching ONLY "how does the" would
# still enter the ranking; dropping them keeps every partial match on at
# least one content term.
_PARTIAL_MATCH_STOPWORDS = frozenset(
    "a an the of in on for to and or with by from as at is are was were be"
    " been this that these those it its which what how why when where who"
    " whom do does did can could should would will may might into about"
    " over than then there their they them we our you your i".split()
)


def _fts5_corpus_tiers(query: str) -> tuple[str | None, str | None, str | None]:
    """(phrase, all_terms, partial) FTS5 expressions for corpus-wide search.

    `phrase` is the whole query as one FTS5 phrase (None for a one-token
    query, where it equals `all_terms`). `all_terms` is `_escape_fts5_query`'s
    AND form. `partial` ORs the non-stopword tokens and follows
    `_fts5_or_fallback`'s rule: None for queries of fewer than three tokens,
    where the conjunction is deliberate. Any of the three is None when the
    query has no usable tokens.
    """
    tokens = [
        cleaned
        for raw in strip_marks(query).split()
        if (cleaned := _FTS_TOKEN_STRIP.sub("", raw))
    ]
    if not tokens:
        return None, None, None
    phrase = '"' + " ".join(tokens) + '"' if len(tokens) > 1 else None
    all_terms = " ".join(f'"{t}"' for t in tokens)
    partial = None
    if len(tokens) >= 3:
        content = [
            t
            for t in tokens
            if t.strip(".,;:!?'").lower() not in _PARTIAL_MATCH_STOPWORDS
        ] or tokens
        partial = " OR ".join(f'"{t}"' for t in content)
    return phrase, all_terms, partial


@dataclass
class CorpusKeywordResult:
    """What `PDFCache.search_fts_corpus` returns.

    `matches` are best-first dicts with path, page (1-indexed), excerpt and
    score. `doc_match_counts` counts matching pages per document for the tier
    that produced `matches` (capped at max_results each);
    `and_doc_match_counts` counts only pages carrying every term, and
    `and_doc_count` is how many documents have one. `partial` is True when
    `matches` came from the partial-match tier (no page held every term).
    """

    matches: list[dict[str, Any]] = field(default_factory=list)
    doc_match_counts: dict[str, int] = field(default_factory=dict)
    and_doc_match_counts: dict[str, int] = field(default_factory=dict)
    partial: bool = False

    @property
    def and_doc_count(self) -> int:
        return len(self.and_doc_match_counts)


def _escape_fts5_query_cjk(query: str) -> str:
    """Escape a query for the char-split CJK FTS index.

    Delegates each whitespace token to _segment_split (the same function the write
    path uses, guaranteeing identical tokenization), strips FTS5 reserved
    characters, and wraps the split token in one double-quoted phrase so the
    chars must be positionally adjacent. Tokens are AND-joined.
    """
    phrases: list[str] = []
    for raw in query.split():
        split = _segment_split(raw)
        cleaned = _FTS_TOKEN_STRIP.sub("", split).strip()
        if cleaned:
            phrases.append(f'"{cleaned}"')
    if not phrases:
        return _NO_MATCH_SENTINEL
    return " ".join(phrases)


_GERMAN_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_german_stemmer: Any = None


def _get_german_stemmer() -> Any:
    """Lazy-init the German Snowball stemmer.

    Import deferred to here (not module top) so environments that never set
    [fts] language = "de" never pay for it, and so a missing/broken
    snowballstemmer install only breaks German mode, not the whole cache
    module.
    """
    global _german_stemmer
    if _german_stemmer is None:
        import snowballstemmer

        _german_stemmer = snowballstemmer.stemmer("german")
    return _german_stemmer


def _german_normalize(text: str) -> str:
    """Lowercase, tokenize, and Snowball-stem every word.

    Defines the German token stream for BOTH the write path and the query
    escaper (`_escape_fts5_query_de`), the same contract `_segment_split` holds
    for CJK: whatever transform runs at index time must run identically at
    query time, or the two token streams diverge and nothing matches.

    No manual ä/ö/ü/ß-spelling folding is needed here: the German Snowball
    algorithm already normalizes umlauts, ß, and their ASCII-transliteration
    spellings (ue/oe/ae/ss) to the same stem on its own -- verified directly
    (`kündigung`/`kuendigung`/`kundigung` -> `kundig`; `straße`/`strasse` ->
    `strass`). Non-alphanumeric runs (punctuation, whitespace, `§`) are
    dropped as separators -- unicode61 would drop them anyway, so this just
    does it before stemming instead of after. Digit runs ARE kept as tokens
    (unlike an earlier version of this regex, which dropped them): a
    citation like "§ 626 BGB" must still match a query for "626", and the
    Snowball stemmer is the identity on digit-only and alphanumeric tokens
    ("626" -> "626", "2023" -> "2023"), so no special-casing is needed here.
    """
    tokens = _GERMAN_TOKEN_RE.findall(strip_marks(text).lower())
    if not tokens:
        return ""
    stemmed = _get_german_stemmer().stemWords(tokens)
    return " ".join(stemmed)


def _escape_fts5_query_de(query: str) -> str:
    """Escape a query for the German-stemmed FTS mirror index.

    Runs the whole query through `_german_normalize` (same transform the
    write path applies), then quotes each resulting stem as its own AND
    term — structurally the twin of `_escape_fts5_query_cjk`.
    """
    normalized = _german_normalize(query)
    if not normalized:
        return _NO_MATCH_SENTINEL
    return " ".join(f'"{stem}"' for stem in normalized.split())


def _fts5_or_fallback_de(query: str) -> str | None:
    """OR-joined German-stem variant of `_escape_fts5_query_de`.

    The German twin of `_fts5_or_fallback`: same retry, but built from
    stems (like `_escape_fts5_query_de`) instead of raw tokens, so it stays
    consistent with whatever tokenization `_german_normalize` applied at
    index time.

    Qualification is delegated to `_fts5_or_fallback` itself (its
    "3+ whitespace tokens" rule) rather than re-derived from the stem
    count, so "de" qualifies for the retry in exactly the same cases the
    default path does -- not more, not fewer. That matters because the two
    counts can differ: "§ 626 BGB" is 3 raw tokens but only 2 German stems
    (`_german_normalize` drops "§" as a separator). A stem-count threshold
    would silently exclude that exact query from the retry.

    Returns None when the query doesn't qualify (delegated check) or when
    it stems down to fewer than 2 terms (the OR form would be identical to
    the AND form -- nothing to gain from a second MATCH).
    """
    if _fts5_or_fallback(query) is None:
        return None
    stems = _german_normalize(query).split()
    if len(stems) < 2:
        return None
    return " OR ".join(f'"{stem}"' for stem in stems)


def _get_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Return column names for a table, or empty set if the table does not exist."""
    cursor = conn.execute(f"PRAGMA table_info({table_name})")
    return {row[1] for row in cursor.fetchall()}


# One row per page, chosen deterministically. With ocr_lang in the primary key
# a page can hold several rows, so every read must say which one it means.
#
# Language-aware callers (the OCR path) pass a language and match either that
# row or the '' sentinel, since extracted text is language-independent and
# suppresses OCR whatever was asked for. Precedence within that:
#   1. usable text first: extracting a scanned page yields '', and that empty
#      row must not shadow real OCR text or the page would be re-OCR'd.
#      Tested with `text = ''` rather than LENGTH(text) = 0, because LENGTH
#      stops at an embedded NUL and real cached pages do contain them
#   2. then the extracted row, because a page with a real text layer is never
#      OCR'd whatever language is requested
#   3. then most recent
#
# Language-unaware callers get the most recently written row. created_at has
# one-second resolution, so rowid is what actually breaks ties.
#
# ROW_NUMBER() needs SQLite 3.25+ (2018). Verified 3.51 on the dev machine
# and 3.46 in the python:3.13-slim runtime image the Dockerfile builds on.
_PICK_BY_LANG = """
    SELECT {columns} FROM (
        SELECT {columns}, ROW_NUMBER() OVER (
            PARTITION BY page_num
            ORDER BY (text = '') ASC,
                     (ocr_lang = '') DESC,
                     rowid DESC
        ) AS rn
        FROM page_text
        WHERE file_path = ? AND page_num IN ({placeholders})
          AND ocr_lang IN (?, '')
    ) WHERE rn = 1
"""

# Characters that make a page "blank" for the document profile. Not
# str.strip()'s default set: that also strips non-breaking space, which is
# content. scripts/doc_profile_census.py keeps a copy; a test pins them equal.
TEXT_BLANK_CHARS = " \t\n\r\f\v"


def has_text(text: "str | None") -> bool:
    """True when ``text`` holds anything beyond TEXT_BLANK_CHARS."""
    return bool(text and text.strip(TEXT_BLANK_CHARS))


_PICK_LATEST = """
    SELECT {columns} FROM (
        SELECT {columns}, ROW_NUMBER() OVER (
            PARTITION BY page_num
            ORDER BY created_at DESC, rowid DESC
        ) AS rn
        FROM page_text
        WHERE file_path = ? AND page_num IN ({placeholders})
    ) WHERE rn = 1
"""


# Latest page_text row per page for one document (same ordering as
# _PICK_LATEST), for callers that need every page.
_LATEST_PAGE_ROWS_FOR_DOC = """
    SELECT page_num, text FROM (
        SELECT page_num, text, ROW_NUMBER() OVER (
            PARTITION BY page_num
            ORDER BY created_at DESC, rowid DESC
        ) AS rn
        FROM page_text
        WHERE file_path = ?
    ) WHERE rn = 1 ORDER BY page_num
"""


# Same rule across the whole cache, for the keyword-index rebuild.
_LATEST_PAGE_ROWS_ALL = """
    SELECT file_path, page_num, text FROM (
        SELECT file_path, page_num, text, ROW_NUMBER() OVER (
            PARTITION BY file_path, page_num
            ORDER BY created_at DESC, rowid DESC
        ) AS rn
        FROM page_text
    ) WHERE rn = 1
"""

# Small key/value table for the keyword-index migration: pending mirror
# refills ("refill:<table>") and the porter rowid already checked for
# unstripped legacy rows ("restrip_rowid").
_FTS_STATE_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS fts_state (key TEXT PRIMARY KEY, value INTEGER)"
)

# GLOB pattern matching any character of the Hebrew or Arabic blocks that
# `script_marks` strips from (a superset filter; Python confirms).
_STRIP_BLOCK_GLOB = "*[\u0590-\u06ff\u0870-\u08ff]*"


def _page_rows_query(columns: str, n_pages: int, by_lang: bool) -> str:
    """Build a one-row-per-page SELECT over page_text."""
    template = _PICK_BY_LANG if by_lang else _PICK_LATEST
    return template.format(columns=columns, placeholders=",".join("?" * n_pages))


def _page_text_pk(conn: sqlite3.Connection) -> list[str]:
    """Primary-key column names for page_text, in key order."""
    rows = conn.execute("PRAGMA table_info(page_text)").fetchall()
    keyed = [(row[5], row[1]) for row in rows if row[5]]
    return [name for _, name in sorted(keyed)]


def _migrate_page_text_pk(conn: sqlite3.Connection) -> bool:
    """Widen page_text's PK to (file_path, page_num, ocr_lang).

    SQLite cannot ALTER a primary key, so this is create-copy-drop-rename.
    Detected by PK shape rather than a version counter, because
    _EXTRACTION_VERSION DROPS page_text and this migration must preserve every
    cached page (issue #27).

    Returns True when a migration ran. Idempotent: a no-op once the key has
    three columns, and on fresh databases created with the current schema.
    """
    if _page_text_pk(conn) != ["file_path", "page_num"]:
        return False

    # Old tables predate several columns (created_at is never added by an
    # ALTER, and has_hidden_text may not exist yet), so the copy cannot name
    # columns it has not checked for. Missing ones fall back to the default
    # the current schema would have given them.
    old_cols = _get_columns(conn, "page_text")
    fallbacks = {
        "source": "'extracted'",
        "created_at": "CURRENT_TIMESTAMP",
        "has_hidden_text": "NULL",
        "ocr_lang": "''",
    }
    select_terms = []
    for column in (
        "file_path",
        "page_num",
        "file_mtime",
        "text",
        "text_length",
        "source",
        "created_at",
        "has_hidden_text",
        "ocr_lang",
    ):
        if column == "ocr_lang":
            select_terms.append(
                "LOWER(TRIM(COALESCE(ocr_lang, '')))" if column in old_cols else "''"
            )
        elif column in old_cols:
            select_terms.append(column)
        else:
            select_terms.append(fallbacks[column])

    conn.executescript(
        """
        CREATE TABLE page_text_new (
            file_path TEXT NOT NULL,
            page_num INTEGER NOT NULL,
            file_mtime REAL NOT NULL,
            text TEXT NOT NULL,
            text_length INTEGER NOT NULL,
            source TEXT DEFAULT 'extracted',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            has_hidden_text INTEGER DEFAULT NULL,
            ocr_lang TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (file_path, page_num, ocr_lang)
        );
        INSERT INTO page_text_new
            (file_path, page_num, file_mtime, text, text_length,
             source, created_at, has_hidden_text, ocr_lang)
        SELECT """
        + ", ".join(select_terms)
        + """
        FROM page_text;
        DROP TABLE page_text;
        ALTER TABLE page_text_new RENAME TO page_text;
        CREATE INDEX IF NOT EXISTS idx_page_text_path
            ON page_text(file_path);
        """
    )
    return True


def normalize_ocr_lang(lang: str | None) -> str:
    """Canonical cache-key form of an ocr_lang argument.

    Case and surrounding whitespace never change what Tesseract does, so they
    must not create separate cache rows. Language ORDER does change Tesseract's
    output, so it is preserved exactly (issue #27).

    The '' return is the sentinel for "not OCR text" and is what non-OCR rows
    store in page_text.ocr_lang.
    """
    return (lang or "").strip().lower()


class PDFCache:
    """
    SQLite-based cache for PDF metadata and page text.

    Persists data to disk so it survives MCP server process restarts.
    Uses file modification time for cache invalidation.
    """

    def __init__(
        self,
        cache_dir: Path | None = None,
        ttl_hours: int | None = None,
        max_bytes: int | None = None,
        images_dir: Path | None = None,
        fts_language: str | None = None,
    ):
        """
        Initialize the cache.

        Args:
            cache_dir: Directory to store cache database. Defaults to ~/.cache/pdf-mcp
            ttl_hours: Opt-in time expiry: drop a document not accessed for
                this many hours. None (default) keeps it while its PDF exists.
            max_bytes: Size cap; over it the sweep evicts least recently
                used documents. None (default) means no cap.
            images_dir: Directory to store extracted images.
                Defaults to cache_dir/images
            fts_language: None (default porter/English FTS) or "de" to
                additionally maintain and query the German-stemmed FTS
                mirror tables (pdf_search_fts_de / pdf_section_fts_de).
                Mirrors PDFConfig.fts_language; a whole-cache setting, not
                per-document.
        """
        if cache_dir is None:
            cache_dir = Path.home() / ".cache" / "pdf-mcp"

        self.fts_language = fts_language
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        # Tighten perms on the cache dir itself (images/renders subdirs
        # already get 0o700 below). Closes a multi-user info-leak gap
        # where cached PDF text was readable via the user's umask.
        os.chmod(str(self.cache_dir), 0o700)
        self.db_path = self.cache_dir / "cache.db"
        self.ttl_hours = ttl_hours
        self.max_bytes = max_bytes
        # path -> monotonic time of this process's last touch() write.
        self._touched: dict[str, float] = {}
        self.images_dir = images_dir or (self.cache_dir / "images")
        self.images_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(self.images_dir), 0o700)
        self.renders_dir = self.cache_dir / "renders"
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(self.renders_dir), 0o700)
        self.fts_tokenizer_segmented = _probe_segmented_tokenizer()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        """Open a cache connection with the per-connection pragmas applied.

        `journal_mode` is persistent in the database file and is set once in
        `_init_db`. `synchronous` and `busy_timeout` are per-connection and
        revert on every open, so they belong here: the cache opens ~42
        connections and a pragma set only at init would lapse on all but one.
        """
        conn = sqlite3.connect(self.db_path)
        conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
        # NORMAL is only safe under WAL, where it costs at most the most
        # recent transactions on an OS crash and the database stays intact.
        # Under a rollback journal it weakens the write ordering that keeps
        # the journal recoverable, so leave SQLite's FULL default alone.
        if getattr(self, "journal_mode", None) == "wal":
            conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_db(self) -> None:
        """
        Initialize database schema.

        Side effect: sets self.fts_available (bool) indicating whether
        the SQLite build supports FTS5 virtual tables.
        """
        migrated_pk = False
        with self._connect() as conn:
            # WAL is persistent in the database file, so it is set once here
            # rather than on every connect. It must run before any statement
            # opens an implicit transaction: journal_mode is a no-op inside
            # one. PRAGMA returns the resulting mode, so a filesystem that
            # refuses WAL (network mounts) is detected by value, not by
            # exception, and simply stays in rollback mode.
            self.journal_mode = str(
                conn.execute("PRAGMA journal_mode=wal").fetchone()[0]
            ).lower()
            if self.journal_mode != "wal":
                logger.warning(
                    "SQLite refused WAL mode at %s (got %r); cache stays in "
                    "rollback mode. Cache writes will be slower on Windows.",
                    self.db_path,
                    self.journal_mode,
                )

            # Extraction-logic version: drop cached text and all text-derived
            # tables when the extraction algorithm changes, forcing re-extract.
            # Only runs when the DB is non-empty (user_version=0 on a brand-new
            # DB is indistinguishable from a pre-v1 cache; guard on the
            # presence of the page_text table to avoid wiping a fresh init).
            (extraction_version,) = conn.execute("PRAGMA user_version").fetchone()
            has_page_text = bool(_get_columns(conn, "page_text"))
            if extraction_version < _EXTRACTION_VERSION and has_page_text:
                conn.execute("DROP TABLE IF EXISTS page_text")
                conn.execute("DROP TABLE IF EXISTS page_embeddings")
                conn.execute("DROP TABLE IF EXISTS pdf_search_fts")
                conn.execute("DROP TABLE IF EXISTS pdf_section_fts")
                # Char-split CJK mirrors are rebuilt from page_text on open;
                # stale rows must go with it or the backfill skips them.
                conn.execute("DROP TABLE IF EXISTS pdf_search_fts_cjk")
                conn.execute("DROP TABLE IF EXISTS pdf_section_fts_cjk")
                # German stemmed mirrors: same rebuild-on-open contract.
                conn.execute("DROP TABLE IF EXISTS pdf_search_fts_de")
                conn.execute("DROP TABLE IF EXISTS pdf_section_fts_de")
                # Derived from the same extraction pipeline as page_text.
                conn.execute("DROP TABLE IF EXISTS page_blocks")
                # Head text and term counts derive from page_text.
                conn.execute("DROP TABLE IF EXISTS doc_profiles")
                # Table add-on cells are filled from the same page words.
                conn.execute("DROP TABLE IF EXISTS page_layout_tables")
                conn.execute("DROP TABLE IF EXISTS page_reread_tables")
            if extraction_version < _EXTRACTION_VERSION:
                conn.execute(f"PRAGMA user_version = {_EXTRACTION_VERSION}")

            # page_images: drop if old binary schema OR missing geometry_json
            # (adds bbox/placements). Column-presence drop re-extracts images
            # only — deliberately NOT an _EXTRACTION_VERSION bump, which would
            # also wipe page_text/page_embeddings/FTS and force a re-embed.
            cols = _get_columns(conn, "page_images")
            if (
                "data" in cols
                or (cols and "file_path_on_disk" not in cols)
                or (cols and "geometry_json" not in cols)
            ):
                conn.execute("DROP TABLE IF EXISTS page_images")

            # page_tables: introduced in v1.5.0 — older caches may lack 'data'.
            # A cache without 'extraction_version' was written before tables
            # were extracted out-of-process, so every numeric cell in it may
            # have a detached decimal point ("4.5" stored as "45\n."). Those
            # rows are not merely stale, they are wrong, so drop rather than
            # migrate. Deliberately NOT an _EXTRACTION_VERSION bump, which
            # would also wipe page_text/page_embeddings/FTS and force a
            # re-embed of every warmed corpus.
            cols = _get_columns(conn, "page_tables")
            if cols and ("data" not in cols or "extraction_version" not in cols):
                conn.execute("DROP TABLE IF EXISTS page_tables")

            # pdf_metadata: drop if missing any required column
            cols = _get_columns(conn, "pdf_metadata")
            if cols and not {"file_path", "page_count", "file_mtime"}.issubset(cols):
                conn.execute("DROP TABLE IF EXISTS pdf_metadata")

            # page_text: drop if missing any required column
            cols = _get_columns(conn, "page_text")
            if cols and not {"file_path", "page_num", "text"}.issubset(cols):
                conn.execute("DROP TABLE IF EXISTS page_text")

            # page_embeddings: only drop if schema is actually broken — preserve
            # existing embeddings (expensive to regenerate) whenever possible
            cols = _get_columns(conn, "page_embeddings")
            if cols and "embedding" not in cols:
                conn.execute("DROP TABLE IF EXISTS page_embeddings")

            # page_renders: drop if missing required columns. codec/quality
            # joined the PRIMARY KEY (a JPEG must not be served to a caller who
            # asked for the same page and DPI as PNG), and SQLite cannot ALTER
            # a primary key, so an old table is dropped. Unlink its images
            # first: dropping the rows alone would strand the files in the
            # renders dir with nothing left pointing at them.
            cols = _get_columns(conn, "page_renders")
            if cols and not {
                "file_path",
                "page_num",
                "dpi",
                "codec",
                "quality",
                "file_path_on_disk",
            }.issubset(cols):
                for (stale,) in conn.execute(
                    "SELECT file_path_on_disk FROM page_renders"
                ).fetchall():
                    _unlink_quietly(stale)
                conn.execute("DROP TABLE IF EXISTS page_renders")

            conn.executescript("""
                -- PDF metadata cache
                CREATE TABLE IF NOT EXISTS pdf_metadata (
                    file_path TEXT PRIMARY KEY,
                    file_mtime REAL NOT NULL,
                    file_size INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    metadata JSON,
                    toc JSON,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    content_trust_json TEXT DEFAULT NULL
                );

                -- One row per cached document, whichever tool cached it:
                -- pdf_read_pages, pdf_search and pdf_render_pages cache page
                -- rows without a pdf_metadata row. accessed_at is the last
                -- use (with pdf_metadata.accessed_at, the later wins);
                -- missing_since is when the cleanup first found the PDF
                -- gone (#88).
                CREATE TABLE IF NOT EXISTS doc_usage (
                    file_path TEXT PRIMARY KEY,
                    accessed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    missing_since TIMESTAMP DEFAULT NULL
                );

                -- Global content-trust version stamp (single row, id=0).
                -- Replaces per-document trust_version in pdf_metadata.
                CREATE TABLE IF NOT EXISTS content_trust_meta (
                    id INTEGER PRIMARY KEY CHECK (id = 0),
                    trust_version INTEGER NOT NULL
                );

                -- Page text cache. ocr_lang is part of the primary key: the
                -- same page OCR'd under two language strings is two different
                -- results (Tesseract's output depends on language order), so
                -- they coexist rather than evict each other (issue #27).
                -- '' is the sentinel for non-OCR text. NOT NULL because SQLite
                -- permits NULL in a non-INTEGER primary key column, which
                -- would stop extracted rows being unique.
                CREATE TABLE IF NOT EXISTS page_text (
                    file_path TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    file_mtime REAL NOT NULL,
                    text TEXT NOT NULL,
                    text_length INTEGER NOT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    has_hidden_text INTEGER DEFAULT NULL,
                    ocr_lang TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (file_path, page_num, ocr_lang)
                );

                -- Page images cache (stores file paths)
                CREATE TABLE IF NOT EXISTS page_images (
                    file_path TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    image_index INTEGER NOT NULL,
                    file_mtime REAL NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    format TEXT NOT NULL,
                    file_path_on_disk TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    geometry_json TEXT DEFAULT NULL,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (file_path, page_num, image_index)
                );

                -- Indexes for faster lookups
                CREATE INDEX IF NOT EXISTS idx_page_text_path
                    ON page_text(file_path);
                CREATE INDEX IF NOT EXISTS idx_page_images_path
                    ON page_images(file_path);
                CREATE INDEX IF NOT EXISTS idx_metadata_accessed
                    ON pdf_metadata(accessed_at);

                -- Page tables cache
                CREATE TABLE IF NOT EXISTS page_tables (
                    file_path  TEXT    NOT NULL,
                    page_num   INTEGER NOT NULL,
                    file_mtime REAL    NOT NULL,
                    data       TEXT    NOT NULL,
                    extraction_version INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (file_path, page_num)
                );

                CREATE INDEX IF NOT EXISTS idx_page_tables_path
                    ON page_tables(file_path);

                -- Opt-in table add-on (layout_tables.py): keyed by the
                -- pinned model pair, merged with page_tables at response time.
                CREATE TABLE IF NOT EXISTS page_layout_tables (
                    file_path  TEXT    NOT NULL,
                    page_num   INTEGER NOT NULL,
                    model_id   TEXT    NOT NULL,
                    file_mtime REAL    NOT NULL,
                    data       TEXT    NOT NULL,
                    extraction_version INTEGER NOT NULL,
                    PRIMARY KEY (file_path, page_num, model_id)
                );

                CREATE INDEX IF NOT EXISTS idx_page_layout_tables_path
                    ON page_layout_tables(file_path);

                -- Opt-in re-read of scanned table cells: one list per page,
                -- aligned with that page's page_layout_tables entry.
                CREATE TABLE IF NOT EXISTS page_reread_tables (
                    file_path  TEXT    NOT NULL,
                    page_num   INTEGER NOT NULL,
                    model_id   TEXT    NOT NULL,
                    file_mtime REAL    NOT NULL,
                    data       TEXT    NOT NULL,
                    PRIMARY KEY (file_path, page_num, model_id)
                );

                CREATE INDEX IF NOT EXISTS idx_page_reread_tables_path
                    ON page_reread_tables(file_path);

                -- Page embeddings cache (raw float32 BLOBs for semantic search)
                CREATE TABLE IF NOT EXISTS page_embeddings (
                    file_path   TEXT    NOT NULL,
                    page_num    INTEGER NOT NULL,
                    chunk_idx   INTEGER NOT NULL DEFAULT 0,
                    file_mtime  REAL    NOT NULL,
                    embedding   BLOB    NOT NULL,
                    model       TEXT    NOT NULL DEFAULT 'BAAI/bge-small-en-v1.5',
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (file_path, page_num, chunk_idx)
                );

                CREATE INDEX IF NOT EXISTS idx_page_embeddings_path
                    ON page_embeddings(file_path);

                -- Per-document profile: head vector (first page with text,
                -- first PROFILE_HEAD_CHARS chars) for the corpus search's document
                -- arm, plus term counts for overview `about`. One row per
                -- document; mtime + model validated on read like
                -- page_embeddings. embedding is NULL when no page had text.
                -- head_page: 0-based page the head came from, -1 when none,
                -- NULL when not recorded.
                CREATE TABLE IF NOT EXISTS doc_profiles (
                    file_path   TEXT    NOT NULL,
                    file_mtime  REAL    NOT NULL,
                    model       TEXT    NOT NULL,
                    head_chars  INTEGER NOT NULL,
                    embedding   BLOB,
                    terms       TEXT    NOT NULL,
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    head_page   INTEGER,
                    PRIMARY KEY (file_path)
                );

                -- Section embeddings cache (Phase-1 validation shim;
                -- mirrors page_embeddings, keyed by section_id within a PDF).
                CREATE TABLE IF NOT EXISTS section_embeddings (
                    file_path   TEXT    NOT NULL,
                    section_id  INTEGER NOT NULL,
                    section_key TEXT    NOT NULL,
                    file_mtime  REAL    NOT NULL,
                    embedding   BLOB    NOT NULL,
                    model       TEXT    NOT NULL,
                    created_at  TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (file_path, section_id)
                );

                CREATE INDEX IF NOT EXISTS idx_section_embeddings_path
                    ON section_embeddings(file_path);

                -- Page render cache (full-page PNG renders)
                CREATE TABLE IF NOT EXISTS page_renders (
                    file_path          TEXT    NOT NULL,
                    page_num           INTEGER NOT NULL,
                    file_mtime         REAL    NOT NULL,
                    dpi                INTEGER NOT NULL,
                    codec              TEXT    NOT NULL DEFAULT 'png',
                    quality            INTEGER NOT NULL DEFAULT 0,
                    file_path_on_disk  TEXT    NOT NULL,
                    size_bytes         INTEGER NOT NULL,
                    width              INTEGER NOT NULL,
                    height             INTEGER NOT NULL,
                    created_at         TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (file_path, page_num, dpi, codec, quality)
                );

                CREATE INDEX IF NOT EXISTS idx_page_renders_path
                    ON page_renders(file_path);

                -- Chart-extraction results cache (issue #23)
                CREATE TABLE IF NOT EXISTS page_charts (
                    file_path                 TEXT    NOT NULL,
                    page_num                  INTEGER NOT NULL,
                    file_mtime                REAL    NOT NULL,
                    hints_hash                TEXT    NOT NULL,
                    max_points                INTEGER NOT NULL,
                    chart_extraction_version  INTEGER NOT NULL,
                    result_json               TEXT    NOT NULL,
                    created_at                TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY (file_path, page_num, hints_hash, max_points)
                );

                CREATE INDEX IF NOT EXISTS idx_page_charts_path
                    ON page_charts(file_path);
            """)

            # page_charts: version-scoped invalidation — drop rows produced by
            # an older chart-extraction algorithm so stale results never leak
            # back out after a logic change (mirrors _EXTRACTION_VERSION for
            # page_text, but scoped to just this table).
            conn.execute(
                "DELETE FROM page_charts WHERE chart_extraction_version != ?",
                (CHART_EXTRACTION_VERSION,),
            )

            # page_text: add source column to existing tables (safe ALTER TABLE)
            cols = _get_columns(conn, "page_text")
            if cols and "source" not in cols:
                conn.execute(
                    "ALTER TABLE page_text ADD COLUMN source TEXT DEFAULT 'extracted'"
                )

            # page_text: record which language produced an OCR row, so a
            # request for a different language is a miss rather than a silent
            # hit on the first language ever used (issue #25). Rows written
            # before this column exist with NULL: unknown language, re-OCR once.
            if cols and "ocr_lang" not in cols:
                conn.execute(
                    "ALTER TABLE page_text ADD COLUMN ocr_lang TEXT DEFAULT NULL"
                )

            # page_text: widen the primary key to include ocr_lang so two
            # language spellings for one page stop evicting each other
            # (issue #27). Preserves every cached row.
            migrated_pk = _migrate_page_text_pk(conn)

            # pdf_metadata: add text_coverage_json column to existing tables
            cols = _get_columns(conn, "pdf_metadata")
            if cols and "text_coverage_json" not in cols:
                conn.execute(
                    "ALTER TABLE pdf_metadata"
                    " ADD COLUMN text_coverage_json TEXT DEFAULT NULL"
                )

            # pdf_metadata: content-trust scan cache (migrate old tables that
            # lack the column; trust_version column dropped — now global).
            cols = _get_columns(conn, "pdf_metadata")
            if cols and "content_trust_json" not in cols:
                conn.execute(
                    "ALTER TABLE pdf_metadata"
                    " ADD COLUMN content_trust_json TEXT DEFAULT NULL"
                )

            # pdf_metadata: title read from page 1 when the embedded title is
            # unusable. NULL = not read yet, "" = read and nothing usable.
            # Filled on first use, so old caches keep every row.
            cols = _get_columns(conn, "pdf_metadata")
            if cols and "title_guess" not in cols:
                conn.execute(
                    "ALTER TABLE pdf_metadata ADD COLUMN title_guess TEXT DEFAULT NULL"
                )

            # doc_profiles: which page the head vector came from. Develop only
            # ever encoded page 0, so rows that hold a vector are exactly
            # page 0 and must not be re-encoded; NULL-vector rows stay NULL
            # and get re-checked. Runs only in the branch that adds the column.
            cols = _get_columns(conn, "doc_profiles")
            if cols and "head_page" not in cols:
                conn.execute("ALTER TABLE doc_profiles ADD COLUMN head_page INTEGER")
                conn.execute(
                    "UPDATE doc_profiles SET head_page = 0 WHERE embedding IS NOT NULL"
                )

            # page_text: per-page hidden-text flag (NULL = not yet computed)
            cols = _get_columns(conn, "page_text")
            if cols and "has_hidden_text" not in cols:
                conn.execute(
                    "ALTER TABLE page_text"
                    " ADD COLUMN has_hidden_text INTEGER DEFAULT NULL"
                )

            # Global content-trust invalidation via content_trust_meta.
            # On a fresh/never-stamped DB: record the current version (nothing
            # to wipe). When the stored version is below current: null both
            # caches and advance the stamp. Runs after page_text and
            # pdf_metadata tables exist.
            cur_tv = content_trust._TRUST_VERSION
            row = conn.execute(
                "SELECT trust_version FROM content_trust_meta WHERE id = 0"
            ).fetchone()
            stored_tv = row[0] if row else None
            if stored_tv is None:
                conn.execute(
                    "INSERT OR REPLACE INTO content_trust_meta (id, trust_version)"
                    " VALUES (0, ?)",
                    (cur_tv,),
                )
            elif stored_tv < cur_tv:
                conn.execute("UPDATE page_text SET has_hidden_text = NULL")
                conn.execute("UPDATE pdf_metadata SET content_trust_json = NULL")
                conn.execute(
                    "UPDATE content_trust_meta SET trust_version = ? WHERE id = 0",
                    (cur_tv,),
                )

            # page_embeddings: add model column to existing tables
            cols = _get_columns(conn, "page_embeddings")
            if cols and "model" not in cols:
                conn.execute(
                    f"ALTER TABLE page_embeddings"
                    f" ADD COLUMN model TEXT NOT NULL DEFAULT '{DEFAULT_MODEL}'"
                )

            # FTS5 virtual table must be in a separate execute() call so that
            # OperationalError from missing FTS5 support can be caught in isolation.
            try:
                conn.execute(_FTS5_TABLE_SCHEMA)
                self.fts_available = True
            except sqlite3.OperationalError:
                self.fts_available = False

            # Whether pdf_search_fts_de / pdf_section_fts_de exist in THIS
            # database file, regardless of this instance's fts_language.
            # Every writer below is gated on this flag, not on fts_language,
            # so a cache opened without [fts] language = "de" (e.g.
            # pdf-mcp-warm run under an older config, or a second server
            # process on the same cache_dir) still keeps the mirror complete
            # once another process has turned it on -- set further down,
            # once we know whether this instance itself creates the tables.
            self._de_tables_exist = False

            if self.fts_available:
                # Section FTS table: drop and recreate if the title_source
                # column is missing (pre-1.13 cache). FTS5 virtual tables
                # don't support ALTER ADD COLUMN, so a drop+recreate is
                # the only path. Sections are cheap to re-derive lazily on
                # the next section-mode search.
                section_cols = _get_columns(conn, "pdf_section_fts")
                if section_cols and "title_source" not in section_cols:
                    conn.execute("DROP TABLE IF EXISTS pdf_section_fts")
                try:
                    conn.execute(_FTS5_SECTION_TABLE_SCHEMA)
                except sqlite3.OperationalError:
                    # Section table failed but page table succeeded — unusual.
                    # Leave fts_available=True since page search still works.
                    pass

                cjk_existed = bool(
                    conn.execute(
                        "SELECT name FROM sqlite_master"
                        " WHERE type='table' AND name='pdf_search_fts_cjk'"
                    ).fetchone()
                )
                try:
                    conn.execute(_cjk_table_schema(self.fts_tokenizer_segmented))
                    conn.execute(
                        _cjk_section_table_schema(self.fts_tokenizer_segmented)
                    )
                except sqlite3.OperationalError:
                    # CJK tables failed but porter tables succeeded — leave
                    # fts_available=True; CJK queries degrade to no-match.
                    pass
                else:
                    if not cjk_existed and bool(_get_columns(conn, "page_text")):
                        self._backfill_cjk_tables(conn)

                # German mirror tables: only CREATED when this cache is
                # opened with fts_language="de" (a whole-cache setting — see
                # __init__). Not content-detected like CJK, since German text
                # can't be told apart from English by character range. Once
                # created (by this instance or an earlier one on the same
                # cache_dir), every writer maintains them -- see
                # _de_tables_exist above, checked instead of fts_language at
                # every write site so a plain PDFCache (e.g. a warm run
                # before [fts] language was set) doesn't leave the mirror
                # incomplete for the next "de" open to silently miss.
                if self.fts_language == "de":
                    try:
                        conn.execute(_FTS5_DE_TABLE_SCHEMA)
                        conn.execute(_FTS5_DE_SECTION_TABLE_SCHEMA)
                    except sqlite3.OperationalError:
                        pass
                    else:
                        self._de_tables_exist = True
                        if bool(_get_columns(conn, "page_text")):
                            self._sync_de_tables(conn)
                else:
                    self._de_tables_exist = bool(
                        conn.execute(
                            "SELECT name FROM sqlite_master"
                            " WHERE type='table' AND name='pdf_search_fts_de'"
                        ).fetchone()
                    )

        if self.fts_available:
            self._migrate_fts_indexes()

        # The PK migration's drop-and-rename leaves the freed pages in the
        # file (~50% growth, measured). VACUUM reclaims them and cannot run
        # inside a transaction, so it follows the commit above.
        if migrated_pk:
            with self._connect() as vac:
                vac.execute("VACUUM")

        # One line recording what this SQLite build actually gave us. No
        # minimum version is enforced (see server_info -> storage), and both
        # capabilities degrade silently, so a bug report about slow writes or
        # poor keyword ranking is otherwise indistinguishable from a corpus
        # problem.
        logger.debug(
            "SQLite %s at %s: journal_mode=%s, fts5=%s",
            sqlite3.sqlite_version,
            self.db_path,
            self.journal_mode,
            self.fts_available,
        )

        # Startup cleanup is best-effort: a server that cannot prune expired
        # entries still serves correctly, while one that raises here exits
        # during import before answering initialize (#74).
        # pdf_cache_clear calls clear_expired() unguarded, so a real fault
        # still surfaces when a user asks for cleanup.
        try:
            self.clear_expired()
        except Exception:
            logger.warning("startup cache cleanup failed; continuing", exc_info=True)

    # ==================== Keyword index migration ====================

    def _migrate_fts_indexes(self) -> None:
        """Bring keyword tables written by an older server up to date.

        Runs on every open, after `_init_db`'s connection block has closed so
        no long transaction holds the write lock. Cheap when nothing is stale:
        four `sqlite_master` reads, one `fts_state` read, and a scan of only
        the porter rows written since the last open.

        Mirror refills are recorded as pending in `fts_state` by the same
        transaction that recreates the tables, and cleared only once done, so
        a refill cut short (process killed, database locked) resumes on the
        next open instead of leaving a mirror empty for good.
        """
        start = time.monotonic()
        swapped = self._swap_fts_schema()
        for table in self._pending_refills():
            try:
                self._refill_mirror_per_doc(
                    table, strippable_only=(table == "pdf_search_fts_de")
                )
            except sqlite3.OperationalError as exc:
                logger.warning(
                    "keyword index refill of %s deferred to the next start: %s",
                    table,
                    exc,
                )
                continue
            with self._connect() as conn:
                conn.execute(
                    "DELETE FROM fts_state WHERE key = ?", (f"refill:{table}",)
                )
        restripped = self._restrip_legacy_rows()
        if swapped or restripped:
            logger.info(
                "rebuilt keyword index tables %s (%d legacy rows re-stripped)"
                " in %.2f s",
                sorted(swapped),
                restripped,
                time.monotonic() - start,
            )

    def _stale_fts_tables(self, conn: sqlite3.Connection) -> set[str]:
        sql = dict(
            conn.execute(
                "SELECT name, sql FROM sqlite_master WHERE type = 'table' AND name IN"
                " ('pdf_search_fts', 'pdf_section_fts',"
                " 'pdf_search_fts_cjk', 'pdf_section_fts_cjk')"
            ).fetchall()
        )
        want_categories = "categories" in self.fts_tokenizer_segmented
        stale = set()
        if "pdf_search_fts" in sql and "orig_text" not in sql["pdf_search_fts"]:
            stale.add("pdf_search_fts")
        if "pdf_section_fts" in sql and "orig_title" not in sql["pdf_section_fts"]:
            stale.add("pdf_section_fts")
        for name in ("pdf_search_fts_cjk", "pdf_section_fts_cjk"):
            if name in sql and ("categories" in sql[name]) != want_categories:
                stale.add(name)
        return stale

    def _swap_fts_schema(self) -> set[str]:
        """Recreate stale keyword tables in ONE write transaction.

        `BEGIN IMMEDIATE` takes the write lock before the staleness check is
        repeated, so a second server opening the same old cache waits, then
        finds the new schema and does nothing (two unlocked rebuilds would
        each refill, doubling every row). The porter page table is refilled
        here from the latest page_text row per page; the segmented and German
        page mirrors are refilled afterwards, one document per transaction;
        section tables are left empty and re-derived lazily.
        """
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            conn.execute(_FTS_STATE_SCHEMA)
            conn.commit()
            if not self._stale_fts_tables(conn):
                return set()
            conn.isolation_level = None
            conn.execute(f"PRAGMA busy_timeout={_BUSY_TIMEOUT_MS}")
            conn.execute("BEGIN IMMEDIATE")
            try:
                stale = self._stale_fts_tables(conn)
                schemas = {
                    "pdf_search_fts": _FTS5_TABLE_SCHEMA,
                    "pdf_section_fts": _FTS5_SECTION_TABLE_SCHEMA,
                    "pdf_search_fts_cjk": _cjk_table_schema(
                        self.fts_tokenizer_segmented
                    ),
                    "pdf_section_fts_cjk": _cjk_section_table_schema(
                        self.fts_tokenizer_segmented
                    ),
                }
                for name in sorted(stale):
                    conn.execute(f"DROP TABLE IF EXISTS {name}")
                    conn.execute(schemas[name])
                if "pdf_search_fts" in stale:
                    rows = conn.execute(_LATEST_PAGE_ROWS_ALL).fetchall()
                    conn.executemany(
                        "INSERT INTO pdf_search_fts"
                        " (file_path, page_num, text, orig_text) VALUES (?, ?, ?, ?)",
                        [(fp, pn, *_fts_pair(txt)) for fp, pn, txt in rows],
                    )
                    # Every row now is stripped: legacy scans start after them.
                    (top,) = conn.execute(
                        "SELECT COALESCE(MAX(rowid), 0) FROM pdf_search_fts"
                    ).fetchone()
                    conn.execute(
                        "INSERT OR REPLACE INTO fts_state VALUES ('restrip_rowid', ?)",
                        (int(top),),
                    )
                pending = []
                if stale & {"pdf_search_fts", "pdf_search_fts_cjk"}:
                    pending.append("pdf_search_fts_cjk")
                if "pdf_search_fts" in stale and self._de_tables_exist:
                    pending.append("pdf_search_fts_de")
                conn.executemany(
                    "INSERT OR REPLACE INTO fts_state VALUES (?, 1)",
                    [(f"refill:{t}",) for t in pending],
                )
                conn.execute("COMMIT")
            except BaseException:
                conn.execute("ROLLBACK")
                raise
        return stale

    def _pending_refills(self) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT key FROM fts_state WHERE key LIKE 'refill:%' ORDER BY key"
            ).fetchall()
        tables = [key.split(":", 1)[1] for (key,) in rows]
        if "pdf_search_fts_de" in tables and not self._de_tables_exist:
            tables.remove("pdf_search_fts_de")
        return tables

    def _refill_mirror_per_doc(self, table: str, strippable_only: bool = False) -> None:
        """Refill a page mirror from page_text, one transaction per document.

        Each document is `DELETE ... WHERE file_path = ?` then INSERT inside
        its own transaction, so a concurrent refill by another process ends
        with exactly one row per page, and no single transaction is long
        enough to hold the write lock past another process's busy timeout.
        """
        with contextlib.closing(self._connect()) as conn:
            paths = [
                r[0] for r in conn.execute("SELECT DISTINCT file_path FROM page_text")
            ]
        for path in paths:
            with self._connect() as conn:
                rows = conn.execute(_LATEST_PAGE_ROWS_FOR_DOC, (path,)).fetchall()
                if table == "pdf_search_fts_cjk":
                    inserts = [
                        (path, pn, _segment_split(txt))
                        for pn, txt in rows
                        if txt and _contains_segmented(txt)
                    ]
                else:
                    if strippable_only and not any(
                        txt and has_strippable(txt) for _, txt in rows
                    ):
                        continue
                    inserts = [(path, pn, _german_normalize(txt)) for pn, txt in rows]
                conn.execute(f"DELETE FROM {table} WHERE file_path = ?", (path,))
                if inserts:
                    conn.executemany(
                        f"INSERT INTO {table} (file_path, page_num, text)"
                        " VALUES (?, ?, ?)",
                        inserts,
                    )

    def _restrip_legacy_rows(self) -> int:
        """Strip porter rows an older server wrote into an upgraded cache.

        An old server inserts raw text with ``orig_text`` NULL. Only rows
        written since the last open are read (FTS5 gives each new row a rowid
        above every existing one); a table whose highest rowid fell below the
        stored mark (rows deleted, then rowids reused) is scanned in full.
        GLOB narrows the scan to rows holding an Arabic/Hebrew-block character
        before Python confirms there is a mark to strip.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value FROM fts_state WHERE key = 'restrip_rowid'"
            ).fetchone()
            (top,) = conn.execute(
                "SELECT COALESCE(MAX(rowid), 0) FROM pdf_search_fts"
            ).fetchone()
            mark = int(row[0]) if row else 0
            if mark > top:
                mark = 0
            candidates = conn.execute(
                "SELECT rowid, text FROM pdf_search_fts"
                " WHERE rowid > ? AND orig_text IS NULL AND text GLOB ?",
                (mark, _STRIP_BLOCK_GLOB),
            ).fetchall()
            updates = [
                (strip_marks(txt), txt, rowid)
                for rowid, txt in candidates
                if txt and has_strippable(txt)
            ]
            if updates:
                conn.executemany(
                    "UPDATE pdf_search_fts SET text = ?, orig_text = ?"
                    " WHERE rowid = ?",
                    updates,
                )
            if top != mark or row is None:
                conn.execute(
                    "INSERT OR REPLACE INTO fts_state VALUES ('restrip_rowid', ?)",
                    (int(top),),
                )
        return len(updates)

    def _backfill_cjk_tables(self, conn: sqlite3.Connection) -> None:
        """One-time rebuild of CJK FTS tables from already-cached text.

        Reads original page_text and porter section rows; inserts char-split
        copies for CJK-containing rows only. No re-extraction, no re-embedding.
        """
        page_rows = conn.execute(
            "SELECT file_path, page_num, text FROM page_text"
        ).fetchall()
        page_inserts = [
            (fp, pn, _segment_split(txt))
            for fp, pn, txt in page_rows
            if txt and _contains_segmented(txt)
        ]
        if page_inserts:
            conn.executemany(
                "INSERT INTO pdf_search_fts_cjk (file_path, page_num, text)"
                " VALUES (?, ?, ?)",
                page_inserts,
            )
        if bool(_get_columns(conn, "pdf_section_fts")):
            sec_rows = conn.execute(
                "SELECT file_path, section_id, title, text, start_page,"
                " end_page, title_source FROM pdf_section_fts"
            ).fetchall()
            sec_inserts = [
                (
                    fp,
                    sid,
                    _segment_split(title or ""),
                    _segment_split(text or ""),
                    sp,
                    ep,
                    ts,
                )
                for fp, sid, title, text, sp, ep, ts in sec_rows
                if _contains_segmented(title or "") or _contains_segmented(text or "")
            ]
            if sec_inserts:
                conn.executemany(
                    "INSERT INTO pdf_section_fts_cjk"
                    " (file_path, section_id, title, text,"
                    " start_page, end_page, title_source)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    sec_inserts,
                )

    def _sync_de_tables(self, conn: sqlite3.Connection) -> None:
        """Bring the German FTS mirror tables in sync with page_text /
        pdf_section_fts, on EVERY open with [fts] language = "de" -- not
        only the first time the mirror tables are created.

        A per-row write (save_page_text et al.) keeps the mirror current
        for writes made through THIS cache instance. But a document can
        also land in page_text / pdf_section_fts through a different
        PDFCache instance that never had fts_language="de" -- a
        pdf-mcp-warm run before the config option was turned on, or a
        second server process on the same cache_dir that hasn't picked up
        the new config yet -- and that instance's writes never touch
        pdf_search_fts_de. Comparing per-document page/section COUNTs
        (cheap even on a large cache, since page_text/pdf_section_fts are
        indexed on file_path -- only pdf_search_fts_de itself, an FTS5
        virtual table, is scanned in full) against the mirror finds
        documents that are MISSING or have a different row count there,
        re-stemming only those -- not every document on every open. This
        does not catch same-page-count content drift (a document
        re-extracted with different text but an unchanged page count,
        written by an instance that never touched the mirror) -- that
        narrower case stays stale until the document's page count changes
        or it is rewritten by an instance that does maintain the mirror.
        A document with zero rows here after a page_text delete is purged
        the same way (0 != its old mirror count triggers the delete, and
        the empty page_text means nothing is re-inserted). No
        re-extraction, no re-embedding.
        """
        page_counts = dict(
            conn.execute(
                "SELECT file_path, COUNT(*) FROM page_text GROUP BY file_path"
            ).fetchall()
        )
        de_page_counts = dict(
            conn.execute(
                "SELECT file_path, COUNT(*) FROM pdf_search_fts_de"
                " GROUP BY file_path"
            ).fetchall()
        )
        stale_paths = [
            fp
            for fp in set(page_counts) | set(de_page_counts)
            if page_counts.get(fp, 0) != de_page_counts.get(fp, 0)
        ]
        for path in stale_paths:
            conn.execute("DELETE FROM pdf_search_fts_de WHERE file_path = ?", (path,))
            rows = conn.execute(
                "SELECT page_num, text FROM page_text WHERE file_path = ?",
                (path,),
            ).fetchall()
            # No `if txt` filter: the writers (save_page_text et al.) insert
            # one mirror row per page_text row regardless of whether the
            # page's text is empty, so the count comparison above only
            # agrees once this loop does the same -- filtering out empty
            # pages here left a permanent count mismatch for any document
            # with a blank page, re-stemming that document's FULL text on
            # every single "de" open, forever (found in review).
            inserts = [(path, pn, _german_normalize(txt)) for pn, txt in rows]
            if inserts:
                conn.executemany(
                    "INSERT INTO pdf_search_fts_de (file_path, page_num, text)"
                    " VALUES (?, ?, ?)",
                    inserts,
                )

        if not bool(_get_columns(conn, "pdf_section_fts")):
            return
        sec_counts = dict(
            conn.execute(
                "SELECT file_path, COUNT(*) FROM pdf_section_fts GROUP BY file_path"
            ).fetchall()
        )
        de_sec_counts = dict(
            conn.execute(
                "SELECT file_path, COUNT(*) FROM pdf_section_fts_de"
                " GROUP BY file_path"
            ).fetchall()
        )
        stale_sec_paths = [
            fp
            for fp in set(sec_counts) | set(de_sec_counts)
            if sec_counts.get(fp, 0) != de_sec_counts.get(fp, 0)
        ]
        for path in stale_sec_paths:
            conn.execute("DELETE FROM pdf_section_fts_de WHERE file_path = ?", (path,))
            rows = conn.execute(
                "SELECT file_path, section_id, title, text, start_page,"
                " end_page, title_source FROM pdf_section_fts WHERE file_path = ?",
                (path,),
            ).fetchall()
            sec_inserts = [
                (
                    fp,
                    sid,
                    _german_normalize(title or ""),
                    _german_normalize(text or ""),
                    sp,
                    ep,
                    ts,
                )
                for fp, sid, title, text, sp, ep, ts in rows
            ]
            if sec_inserts:
                conn.executemany(
                    "INSERT INTO pdf_section_fts_de"
                    " (file_path, section_id, title, text,"
                    " start_page, end_page, title_source)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    sec_inserts,
                )

    def _stat_mtimes(self, paths: list[str]) -> dict[str, float | None]:
        """mtime per path, None when the stat failed (missing or unreadable).

        Stats run in a daemon thread joined for ``_STAT_DEADLINE_S``; a path
        whose stat has not returned by then is absent from the result
        (unknown). A daemon thread stuck in a stat does not block exit.
        """
        found: dict[str, float | None] = {}

        def run() -> None:
            for path in paths:
                try:
                    found[path] = self._get_file_info(path)[0]
                except OSError:
                    found[path] = None

        worker = threading.Thread(target=run, name="pdf-mcp-stat", daemon=True)
        worker.start()
        worker.join(_STAT_DEADLINE_S)
        snapshot = dict(found)
        if worker.is_alive():
            logger.warning(
                "cache sweep: %d of %d cached paths did not answer a stat"
                " within %.0f s (unresponsive mount?); left as they are",
                len(paths) - len(snapshot),
                len(paths),
                _STAT_DEADLINE_S,
            )
        return snapshot

    def _get_file_info(self, path: str) -> tuple[float, int]:
        """Get file modification time and size."""
        stat = os.stat(path)
        return stat.st_mtime, stat.st_size

    def _is_cache_valid(self, path: str, cached_mtime: float) -> bool:
        """Check if cache entry is still valid based on file mtime."""
        try:
            current_mtime, _ = self._get_file_info(path)
            return current_mtime == cached_mtime
        except OSError:
            return False

    # ==================== Metadata Operations ====================

    def get_metadata(self, path: str) -> dict[str, Any] | None:
        """
        Get cached metadata for a PDF file.

        Args:
            path: Path to PDF file

        Returns:
            Cached metadata dict or None if not cached/invalid
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """SELECT file_mtime, file_size, page_count,
                   metadata, toc, text_coverage_json, content_trust_json,
                   title_guess
                   FROM pdf_metadata WHERE file_path = ?""",
                (path,),
            ).fetchone()

            if row is None:
                return None

            # Validate cache
            if not self._is_cache_valid(path, row["file_mtime"]):
                self._invalidate_file(path)
                return None

            # Update access time
            conn.execute(
                "UPDATE pdf_metadata SET accessed_at = CURRENT_TIMESTAMP"
                " WHERE file_path = ?",
                (path,),
            )

            return {
                "file_path": path,
                "file_size": row["file_size"],
                "page_count": row["page_count"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                "toc": json.loads(row["toc"]) if row["toc"] else [],
                "text_coverage": (
                    json.loads(row["text_coverage_json"])
                    if row["text_coverage_json"]
                    else None
                ),
                "content_trust": (
                    json.loads(row["content_trust_json"])
                    if row["content_trust_json"]
                    else None
                ),
                "title_guess": row["title_guess"],
            }

    def touch(self, path: str) -> None:
        """Mark a cached document as used, for the size cap and the TTL.

        ``get_metadata`` stamps ``pdf_metadata``; this stamps ``doc_usage``,
        which also covers documents cached without a metadata row. Tools
        call it once per call through ``_resolve_path``. Throttled to one write
        per path per ``_TOUCH_INTERVAL_S`` in this process, and best-effort:
        a locked database never fails the caller's tool call.
        """
        now = time.monotonic()
        last = self._touched.get(path)
        if last is not None and now - last < _TOUCH_INTERVAL_S:
            return
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT OR IGNORE INTO doc_usage (file_path) VALUES (?)", (path,)
                )
                conn.execute(
                    "UPDATE doc_usage SET accessed_at = CURRENT_TIMESTAMP"
                    " WHERE file_path = ?",
                    (path,),
                )
        except sqlite3.OperationalError:
            logger.debug("touch(%s) skipped: database busy", path)
            return
        self._touched[path] = now

    @contextlib.contextmanager
    def write_transaction(self) -> Any:
        """One connection, and so one commit, for a group of writes.

        Pass the yielded connection to each ``save_*`` call's ``conn``
        argument. See ``_write_conn`` for why this matters.
        """
        with self._connect() as conn:
            yield conn

    @contextlib.contextmanager
    def _write_conn(self, conn: "sqlite3.Connection | None" = None) -> Any:
        """Yield a connection, reusing the caller's if it owns a transaction.

        Every write here otherwise opens its own connection, and leaving
        that ``with`` block commits, which is an fsync. That is ~1ms on
        Linux and far more on Windows: warming a 6-document corpus spent
        3.18s of its 3.39s in commits there, against 0.05s on Linux, with
        extraction itself measured FASTER on Windows (0.205s vs 0.253s).
        Passing one connection through a document's writes turns four
        fsyncs into one, and keeps the document atomic as a bonus.
        """
        if conn is not None:
            yield conn
        else:
            with self._connect() as owned:
                yield owned

    def save_metadata(
        self,
        path: str,
        page_count: int,
        metadata: dict[str, Any],
        toc: list[Any],
        text_coverage: list[dict[str, Any]] | None = None,
        conn: "sqlite3.Connection | None" = None,
    ) -> None:
        """Save PDF metadata to cache, including optional text_coverage."""
        mtime, size = self._get_file_info(path)

        with self._write_conn(conn) as conn:
            conn.execute(
                """INSERT OR REPLACE INTO pdf_metadata
                   (file_path, file_mtime, file_size,
                    page_count, metadata, toc,
                    text_coverage_json, accessed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)""",
                (
                    path,
                    mtime,
                    size,
                    page_count,
                    json.dumps(metadata),
                    json.dumps(toc),
                    json.dumps(text_coverage) if text_coverage is not None else None,
                ),
            )

    def save_title_guess(self, path: str, title: str) -> None:
        """Persist the page-1 title; "" records that none was usable.

        ``save_metadata`` replaces the row, so a changed file reads page 1
        again.
        """
        with self._connect() as conn:
            conn.execute(
                "UPDATE pdf_metadata SET title_guess = ? WHERE file_path = ?",
                (title, path),
            )

    def save_content_trust(self, path: str, scan: dict[str, Any]) -> None:
        """Persist the content-trust scan without touching other metadata."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE pdf_metadata SET content_trust_json = ? WHERE file_path = ?",
                (json.dumps(scan), path),
            )

    def get_content_trust(self, path: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content_trust_json, file_mtime FROM pdf_metadata"
                " WHERE file_path = ?",
                (path,),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        if not self._is_cache_valid(path, row[1]):
            return None
        return cast(dict[str, Any], json.loads(row[0]))

    def save_page_blocks(
        self,
        path: str,
        blocks_by_page: "dict[int, tuple[list[Any], tuple[float, float]]]",
        conn: "sqlite3.Connection | None" = None,
    ) -> None:
        """Persist the sorted text-blocks shape per page (0-indexed).

        Written at warm time (and write-through on first live use) so the
        search excerpt path can build paragraph excerpts without touching
        the PDF at all. Keyed by mtime like page_text; dropped wholesale
        on an _EXTRACTION_VERSION bump because it derives from the same
        pipeline.
        """
        if not blocks_by_page:
            return
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return
        with self._write_conn(conn) as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS page_blocks (
                    file_path TEXT NOT NULL,
                    page_num INTEGER NOT NULL,
                    mtime REAL NOT NULL,
                    blocks TEXT NOT NULL,
                    page_size TEXT NOT NULL,
                    PRIMARY KEY (file_path, page_num)
                )""")
            conn.executemany(
                "INSERT OR REPLACE INTO page_blocks"
                " (file_path, page_num, mtime, blocks, page_size)"
                " VALUES (?, ?, ?, ?, ?)",
                [
                    (
                        path,
                        pn,
                        mtime,
                        json.dumps(blocks, ensure_ascii=False),
                        json.dumps(size),
                    )
                    for pn, (blocks, size) in blocks_by_page.items()
                ],
            )

    def get_page_blocks(
        self, path: str, page_num: int
    ) -> "tuple[list[Any], tuple[float, float]] | None":
        """Cached blocks + (width, height) for one page, or None."""
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            return None
        try:
            with self._connect() as conn:
                row = conn.execute(
                    "SELECT blocks, page_size, mtime FROM page_blocks"
                    " WHERE file_path = ? AND page_num = ?",
                    (path, page_num),
                ).fetchone()
        except sqlite3.OperationalError:
            return None
        if row is None or abs(row[2] - mtime) > 1e-6:
            return None
        blocks = [tuple(b) for b in json.loads(row[0])]
        width, height = json.loads(row[1])
        return blocks, (float(width), float(height))

    def save_pages_hidden_flag(
        self,
        path: str,
        flags: dict[int, bool],
        conn: "sqlite3.Connection | None" = None,
    ) -> None:
        """Persist per-page hidden-text booleans (page_num is 0-indexed)."""
        if not flags:
            return
        with self._write_conn(conn) as conn:
            conn.executemany(
                "UPDATE page_text SET has_hidden_text = ?"
                " WHERE file_path = ? AND page_num = ?",
                [(1 if v else 0, path, pn) for pn, v in flags.items()],
            )

    def get_pages_hidden_flag(
        self, path: str, page_nums: list[int]
    ) -> dict[int, bool | None]:
        """Per-page flag: True/False if computed, None if not yet computed.
        Missing or stale pages are omitted."""
        if not page_nums:
            return {}
        placeholders = ",".join("?" * len(page_nums))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT page_num, has_hidden_text, file_mtime FROM page_text"
                f" WHERE file_path = ? AND page_num IN ({placeholders})",
                (path, *page_nums),
            ).fetchall()
        out: dict[int, bool | None] = {}
        for page_num, flag, mtime in rows:
            if not self._is_cache_valid(path, mtime):
                continue
            out[int(page_num)] = None if flag is None else bool(flag)
        return out

    # ==================== Page Text Operations ====================

    def get_page_text(self, path: str, page_num: int) -> str | None:
        """
        Get cached text for a specific page.

        Args:
            path: Path to PDF file
            page_num: Page number (0-indexed)

        Returns:
            Cached text or None if not cached/invalid
        """
        with self._connect() as conn:
            row = conn.execute(
                _page_rows_query("page_num, text, file_mtime", 1, by_lang=False),
                (path, page_num),
            ).fetchone()

            if row is None:
                return None

            if not self._is_cache_valid(path, row[2]):
                return None

            return str(row[1])

    def get_pages_text(
        self, path: str, page_nums: list[int], ocr_lang: str | None = None
    ) -> dict[int, str]:
        """
        Get cached text for multiple pages.

        With ocr_lang, returns the row for that language (or the extracted
        row, which answers any language). Without it, returns the most
        recently written row per page.

        Args:
            path: Path to PDF file
            page_nums: List of page numbers (0-indexed)

        Returns:
            Dict mapping page_num to text for cached pages
        """
        if not page_nums:
            return {}

        by_lang = ocr_lang is not None
        query = _page_rows_query("page_num, text, file_mtime", len(page_nums), by_lang)
        params: tuple[object, ...] = (path, *page_nums)
        if by_lang:
            params = (*params, normalize_ocr_lang(ocr_lang))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()

            result = {}
            for page_num, text, mtime in rows:
                if self._is_cache_valid(path, mtime):
                    result[page_num] = text

            return result

    def save_page_text(
        self,
        path: str,
        page_num: int,
        text: str,
        source: str = "extracted",
        ocr_lang: str | None = None,
    ) -> None:
        """Save page text to cache with optional source label ('extracted' or
        'ocr') and, for OCR text, the Tesseract language that produced it.

        `source` stays coarse because it is a user-facing response field; the
        language lives in its own column so it can key the cache without
        leaking into responses.
        """
        mtime, _ = self._get_file_info(path)

        # Case and whitespace never change what Tesseract does, so they must
        # not create separate rows. Order IS preserved: it changes the output.
        # The caller's original string still goes to the -l flag (issue #27).
        stored_lang = normalize_ocr_lang(ocr_lang)

        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO page_text
                   (file_path, page_num, file_mtime,
                    text, text_length, source, ocr_lang)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (path, page_num, mtime, text, len(text), source, stored_lang),
            )

            if self.fts_available:
                # DELETE + INSERT for de-duplication (FTS5 has no PRIMARY KEY)
                conn.execute(
                    "DELETE FROM pdf_search_fts"
                    " WHERE file_path = ? AND page_num = ?",
                    (path, page_num),
                )
                conn.execute(
                    "INSERT INTO pdf_search_fts"
                    " (file_path, page_num, text, orig_text) VALUES (?, ?, ?, ?)",
                    (path, page_num, *_fts_pair(text)),
                )
                if _contains_segmented(text):
                    conn.execute(
                        "DELETE FROM pdf_search_fts_cjk"
                        " WHERE file_path = ? AND page_num = ?",
                        (path, page_num),
                    )
                    conn.execute(
                        "INSERT INTO pdf_search_fts_cjk"
                        " (file_path, page_num, text) VALUES (?, ?, ?)",
                        (path, page_num, _segment_split(text)),
                    )
                if self._de_tables_exist:
                    conn.execute(
                        "DELETE FROM pdf_search_fts_de"
                        " WHERE file_path = ? AND page_num = ?",
                        (path, page_num),
                    )
                    conn.execute(
                        "INSERT INTO pdf_search_fts_de"
                        " (file_path, page_num, text) VALUES (?, ?, ?)",
                        (path, page_num, _german_normalize(text)),
                    )

    def get_page_source(self, path: str, page_num: int) -> str | None:
        """Return 'extracted', 'ocr', or None (page not cached)."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT source, file_mtime FROM page_text"
                " WHERE file_path = ? AND page_num = ?",
                (path, page_num),
            ).fetchone()
            if row is None:
                return None
            if not self._is_cache_valid(path, row[1]):
                return None
            return str(row[0]) if row[0] else "extracted"

    def get_pages_source(
        self, path: str, page_nums: list[int], ocr_lang: str | None = None
    ) -> dict[int, str]:
        """Bulk lookup of source for multiple pages. Missing/stale pages
        omitted. Row selection matches get_pages_text so the two never
        describe different rows of the same page."""
        if not page_nums:
            return {}
        by_lang = ocr_lang is not None
        query = _page_rows_query(
            "page_num, source, file_mtime", len(page_nums), by_lang
        )
        params: tuple[object, ...] = (path, *page_nums)
        if by_lang:
            params = (*params, normalize_ocr_lang(ocr_lang))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return {
            int(page_num): (str(source) if source else "extracted")
            for page_num, source, mtime in rows
            if self._is_cache_valid(path, mtime)
        }

    def get_pages_ocr_lang(
        self, path: str, page_nums: list[int], ocr_lang: str | None = None
    ) -> dict[int, str | None]:
        """Bulk lookup of the OCR language per page. Missing/stale pages are
        omitted; a row holding the '' sentinel maps to None (it is extracted
        text, or a legacy row whose language was never recorded, and either
        way no language describes it)."""
        if not page_nums:
            return {}
        by_lang = ocr_lang is not None
        query = _page_rows_query(
            "page_num, ocr_lang, file_mtime", len(page_nums), by_lang
        )
        params: tuple[object, ...] = (path, *page_nums)
        if by_lang:
            params = (*params, normalize_ocr_lang(ocr_lang))
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return {
            int(page_num): (str(lang) if lang else None)
            for page_num, lang, mtime in rows
            if self._is_cache_valid(path, mtime)
        }

    def get_ocr_rows(
        self, path: str, page_nums: list[int], ocr_lang: str | None
    ) -> dict[int, str]:
        """Text of the OCR rows (source 'ocr') for these 0-indexed pages.

        With ``ocr_lang``, only that language's row counts, empty or not:
        an empty row means OCR ran and found nothing (issue #103). With
        None, any language counts and a non-empty row wins over an empty
        one. Missing and stale pages are omitted.
        """
        if not page_nums:
            return {}
        sql = (
            "SELECT page_num, text, file_mtime FROM page_text"
            " WHERE file_path = ? AND source = 'ocr'"
            f" AND page_num IN ({','.join('?' * len(page_nums))})"
        )
        params: tuple[object, ...] = (path, *page_nums)
        if ocr_lang is not None:
            sql += " AND ocr_lang = ?"
            params = (*params, normalize_ocr_lang(ocr_lang))
        sql += " ORDER BY (text = '') DESC, rowid"
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: dict[int, str] = {}
        # Empty rows first, so a non-empty row for the same page overwrites.
        for page_num, text, mtime in rows:
            if self._is_cache_valid(path, mtime):
                out[int(page_num)] = text or ""
        return out

    def get_ocr_text_lengths(
        self, path: str, page_nums: list[int], ocr_lang: str | None
    ) -> dict[int, int]:
        """Trimmed text length of the OCR rows for these 0-indexed pages.

        Same row rules as ``get_ocr_rows`` (with ``ocr_lang`` that language
        only, a 0 meaning OCR ran and found nothing; with None any language,
        longest wins), but reads lengths, not text, and stats the file once:
        it runs for every page of every scanned doc on every corpus call.
        """
        if not page_nums:
            return {}
        try:
            current_mtime, _ = self._get_file_info(path)
        except OSError:
            return {}
        sql = (
            "SELECT page_num, LENGTH(TRIM(text)), file_mtime FROM page_text"
            " WHERE file_path = ? AND source = 'ocr'"
            f" AND page_num IN ({','.join('?' * len(page_nums))})"
        )
        params: tuple[object, ...] = (path, *page_nums)
        if ocr_lang is not None:
            sql += " AND ocr_lang = ?"
            params = (*params, normalize_ocr_lang(ocr_lang))
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out: dict[int, int] = {}
        for page_num, length, mtime in rows:
            if mtime == current_mtime:
                pn = int(page_num)
                out[pn] = max(out.get(pn, 0), int(length or 0))
        return out

    def save_pages_text(
        self,
        path: str,
        pages: dict[int, str],
        conn: "sqlite3.Connection | None" = None,
    ) -> None:
        """
        Save multiple page texts to cache.

        Args:
            path: Path to PDF file
            pages: Dict mapping page_num to text
        """
        if not pages:
            return

        mtime, _ = self._get_file_info(path)

        with self._write_conn(conn) as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO page_text
                   (file_path, page_num, file_mtime,
                    text, text_length)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (path, page_num, mtime, text, len(text))
                    for page_num, text in pages.items()
                ],
            )

            if self.fts_available:
                page_nums = list(pages.keys())
                placeholders = ",".join("?" * len(page_nums))
                conn.execute(
                    f"DELETE FROM pdf_search_fts"
                    f" WHERE file_path = ? AND page_num IN ({placeholders})",
                    (path, *page_nums),
                )
                conn.executemany(
                    "INSERT INTO pdf_search_fts"
                    " (file_path, page_num, text, orig_text) VALUES (?, ?, ?, ?)",
                    [(path, pn, *_fts_pair(txt)) for pn, txt in pages.items()],
                )
                # CJK mirror, exactly as save_page_text maintains it. This
                # batch path skipped it, and the one-time backfill only runs
                # when the CJK tables are first created -- so a CJK document
                # warmed via pdf_corpus_warm had no rows in
                # pdf_search_fts_cjk and CJK keyword search found nothing in
                # it despite the text being cached.
                cjk = {pn: txt for pn, txt in pages.items() if _contains_segmented(txt)}
                if cjk:
                    cjk_nums = list(cjk.keys())
                    cjk_ph = ",".join("?" * len(cjk_nums))
                    conn.execute(
                        f"DELETE FROM pdf_search_fts_cjk"
                        f" WHERE file_path = ? AND page_num IN ({cjk_ph})",
                        (path, *cjk_nums),
                    )
                    conn.executemany(
                        "INSERT INTO pdf_search_fts_cjk"
                        " (file_path, page_num, text) VALUES (?, ?, ?)",
                        [(path, pn, _segment_split(txt)) for pn, txt in cjk.items()],
                    )
                # German mirror, whole-cache setting (not per-row content
                # detection like CJK above) -- see fts_language in __init__.
                # Gated on _de_tables_exist (not fts_language) so a plain
                # cache writing into a cache_dir another process opened with
                # [fts] language = "de" still keeps the mirror complete.
                if self._de_tables_exist:
                    conn.execute(
                        f"DELETE FROM pdf_search_fts_de"
                        f" WHERE file_path = ? AND page_num IN ({placeholders})",
                        (path, *page_nums),
                    )
                    conn.executemany(
                        "INSERT INTO pdf_search_fts_de"
                        " (file_path, page_num, text) VALUES (?, ?, ?)",
                        [
                            (path, pn, _german_normalize(txt))
                            for pn, txt in pages.items()
                        ],
                    )

    # ==================== Image Operations ====================

    def get_page_images(self, path: str, page_num: int) -> list[dict[str, Any]] | None:
        """
        Get cached images for a specific page.

        Args:
            path: Path to PDF file
            page_num: Page number (0-indexed)

        Returns:
            List of image dicts or None if not cached/invalid
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT image_index, width, height,
                   format, file_path_on_disk, size_bytes, file_mtime,
                   geometry_json
                   FROM page_images
                   WHERE file_path = ? AND page_num = ?
                   ORDER BY image_index""",
                (path, page_num),
            ).fetchall()

            if not rows:
                return None

            # Check if any row is invalid
            if not all(self._is_cache_valid(path, row["file_mtime"]) for row in rows):
                return None

            real_rows = [row for row in rows if row["image_index"] >= 0]

            for row in real_rows:
                if not Path(row["file_path_on_disk"]).exists():
                    return None  # triggers re-extraction

            result = []
            for row in real_rows:
                d = {
                    "page": page_num + 1,
                    "index": row["image_index"],
                    "width": row["width"],
                    "height": row["height"],
                    "format": row["format"],
                    "path": row["file_path_on_disk"],
                    "size_bytes": row["size_bytes"],
                }
                if row["geometry_json"]:
                    g = json.loads(row["geometry_json"])
                    d["bbox"] = g["bbox"]
                    if "placements" in g:
                        d["placements"] = g["placements"]
                result.append(d)
            return result

    def save_page_images(
        self, path: str, page_num: int, images: list[dict[str, Any]]
    ) -> None:
        """
        Save page images to cache.

        Args:
            path: Path to PDF file
            page_num: Page number (0-indexed)
            images: List of image dicts with width, height, format, path, size_bytes
        """
        mtime, _ = self._get_file_info(path)

        with self._connect() as conn:
            if not images:
                old_rows = conn.execute(
                    "SELECT file_path_on_disk FROM page_images"
                    " WHERE file_path = ? AND page_num = ?",
                    (path, page_num),
                ).fetchall()
                for row in old_rows:
                    _unlink_quietly(row[0])
                conn.execute(
                    "DELETE FROM page_images" " WHERE file_path = ? AND page_num = ?",
                    (path, page_num),
                )
                conn.execute(
                    "INSERT INTO page_images (file_path, page_num,"
                    " image_index, file_mtime, width, height, format,"
                    " file_path_on_disk, size_bytes, geometry_json)"
                    " VALUES (?, ?, -1, ?, 0, 0, 'sentinel',"
                    " '__sentinel__', 0, NULL)",
                    (path, page_num, mtime),
                )
                return

            # Query existing file paths for orphan cleanup
            old_rows = conn.execute(
                "SELECT file_path_on_disk FROM page_images"
                " WHERE file_path = ? AND page_num = ?",
                (path, page_num),
            ).fetchall()
            old_paths = {row[0] for row in old_rows}
            new_paths = {img["path"] for img in images}
            orphans = old_paths - new_paths

            # Delete orphan files from disk
            for orphan_path in orphans:
                _unlink_quietly(orphan_path)

            # Clear existing DB rows for this page
            conn.execute(
                "DELETE FROM page_images WHERE file_path = ? AND page_num = ?",
                (path, page_num),
            )

            # Insert new images
            conn.executemany(
                """INSERT INTO page_images
                   (file_path, page_num, image_index,
                    file_mtime, width, height, format,
                    file_path_on_disk, size_bytes, geometry_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        path,
                        page_num,
                        img.get("index", i),
                        mtime,
                        img["width"],
                        img["height"],
                        img["format"],
                        img["path"],
                        img["size_bytes"],
                        (
                            json.dumps(
                                {
                                    "bbox": img["bbox"],
                                    **(
                                        {"placements": img["placements"]}
                                        if "placements" in img
                                        else {}
                                    ),
                                }
                            )
                            if "bbox" in img
                            else None
                        ),
                    )
                    for i, img in enumerate(images)
                ],
            )

    # ==================== Table Operations ====================

    def get_page_tables(self, path: str, page_num: int) -> list[dict[str, Any]] | None:
        """Get cached tables for a specific page. Returns None if not cached/invalid."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data, file_mtime FROM page_tables"
                " WHERE file_path = ? AND page_num = ?"
                " AND extraction_version = ?",
                (path, page_num, TABLE_EXTRACTION_VERSION),
            ).fetchone()
            if row is None:
                return None
            if not self._is_cache_valid(path, row[1]):
                return None
            return cast(list[dict[str, Any]], json.loads(row[0]))

    def save_page_tables(
        self, path: str, page_num: int, tables: list[dict[str, Any]]
    ) -> None:
        """Save page tables to cache. Stores empty list [] as sentinel for tableless pages."""  # noqa: E501
        mtime, _ = self._get_file_info(path)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO page_tables"
                " (file_path, page_num, file_mtime, data, extraction_version)"
                " VALUES (?, ?, ?, ?, ?)",
                (path, page_num, mtime, json.dumps(tables), TABLE_EXTRACTION_VERSION),
            )

    def get_layout_tables(
        self, path: str, page_num: int, model_id: str
    ) -> list[dict[str, Any]] | None:
        """Cached add-on tables for a page, or None when absent or stale."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data, file_mtime FROM page_layout_tables"
                " WHERE file_path = ? AND page_num = ? AND model_id = ?"
                " AND extraction_version = ?",
                (path, page_num, model_id, LAYOUT_TABLE_VERSION),
            ).fetchone()
            if row is None or not self._is_cache_valid(path, row[1]):
                return None
            return cast(list[dict[str, Any]], json.loads(row[0]))

    def save_layout_tables(
        self, path: str, page_num: int, model_id: str, tables: list[dict[str, Any]]
    ) -> None:
        """Save add-on tables; [] means inference ran and found none."""
        mtime, _ = self._get_file_info(path)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO page_layout_tables"
                " (file_path, page_num, model_id, file_mtime, data,"
                " extraction_version) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    path,
                    page_num,
                    model_id,
                    mtime,
                    json.dumps(tables),
                    LAYOUT_TABLE_VERSION,
                ),
            )

    def get_reread_tables(
        self, path: str, page_num: int, key: str
    ) -> list[dict[str, Any] | None] | None:
        """Cached re-reads of a page's add-on tables, or None when absent or stale."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT data, file_mtime FROM page_reread_tables"
                " WHERE file_path = ? AND page_num = ? AND model_id = ?",
                (path, page_num, key),
            ).fetchone()
            if row is None or not self._is_cache_valid(path, row[1]):
                return None
            return cast("list[dict[str, Any] | None]", json.loads(row[0]))

    def save_reread_tables(
        self, path: str, page_num: int, key: str, rereads: list[dict[str, Any] | None]
    ) -> None:
        """Save one entry per add-on table of the page (None: not re-read)."""
        mtime, _ = self._get_file_info(path)
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO page_reread_tables"
                " (file_path, page_num, model_id, file_mtime, data)"
                " VALUES (?, ?, ?, ?, ?)",
                (path, page_num, key, mtime, json.dumps(rereads)),
            )

    # ==================== Embedding Operations ====================

    def get_page_embeddings(
        self, path: str, page_nums: list[int], model_name: str
    ) -> dict[int, list[bytes]]:
        """
        Get cached raw embedding bytes for multiple pages.

        Deletes any rows stored under a different model before querying,
        so the caller always gets embeddings consistent with model_name.

        Returns a dict mapping 0-indexed page_num to an ORDERED list of raw
        float32 blobs, one per sub-page chunk (ascending chunk_idx), for each
        page whose mtime is still valid. Pages not in cache or with a stale
        mtime are omitted.

        The caller is responsible for converting bytes to a numpy array:
            np.frombuffer(blob, dtype=np.float32).copy()

        Returns {} when page_nums is empty.
        """
        if not page_nums:
            return {}

        placeholders = ",".join("?" * len(page_nums))
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM page_embeddings WHERE file_path = ? AND model != ?",
                (path, model_name),
            )
            rows = conn.execute(
                f"SELECT page_num, chunk_idx, embedding, file_mtime"
                f" FROM page_embeddings"
                f" WHERE file_path = ? AND page_num IN ({placeholders})"
                f" AND model = ?"
                f" ORDER BY page_num, chunk_idx",
                (path, *page_nums, model_name),
            ).fetchall()

        result: dict[int, list[bytes]] = {}
        for page_num, _chunk_idx, blob, mtime in rows:
            if self._is_cache_valid(path, mtime):
                result.setdefault(int(page_num), []).append(bytes(blob))
        return result

    def save_page_embeddings(
        self,
        path: str,
        embeddings: dict[int, list[bytes]],
        model_name: str,
        conn: "sqlite3.Connection | None" = None,
    ) -> None:
        """
        Save raw embedding bytes to cache, one row per sub-page chunk.

        Args:
            path: Path to PDF file.
            embeddings: Dict mapping 0-indexed page_num to an ORDERED list of
                        raw float32 blobs, one per chunk. List position is
                        chunk_idx. An empty list stores nothing for that page.
            model_name: fastembed model identifier (stored alongside the blob).
        """
        if not embeddings:
            return

        mtime, _ = self._get_file_info(path)
        rows = [
            (path, page_num, idx, mtime, blob, model_name)
            for page_num, blobs in embeddings.items()
            for idx, blob in enumerate(blobs)
        ]
        if not rows:
            return
        with self._write_conn(conn) as conn:
            # Clear the page's existing chunks first: a page that shrinks from
            # three chunks to two would otherwise strand the third, because
            # INSERT OR REPLACE keys on (path, page, chunk_idx).
            conn.executemany(
                "DELETE FROM page_embeddings"
                " WHERE file_path = ? AND page_num = ? AND model = ?",
                [(path, page_num, model_name) for page_num in embeddings],
            )
            conn.executemany(
                "INSERT OR REPLACE INTO page_embeddings"
                " (file_path, page_num, chunk_idx, file_mtime, embedding, model)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )

    def embeddings_complete(self, path: str, model_name: str) -> bool:
        """True when cached page text exists for `path` and every
        embedding-eligible cached page has an embedding for
        `model_name` (all rows mtime-valid).

        Eligibility MUST match the embedder's page predicate,
        ``text.strip()`` — the same one corpus warm's skip logic uses —
        or the two disagree forever on docs with whitespace-only pages
        (text_length > 0 but never embedded; real 368-page field
        sample). SQL narrows to unembedded text-bearing pages (zero
        rows on a healthy doc, so page text is normally never read),
        then Python ``strip()`` gives exact parity on the residue.

        Backs the corpus warm envelope's per-doc `embeddings_cached`
        field. Scoped to the pages currently cached; corpus warm
        callers only see it on docs that are fully text-warm.
        """
        try:
            mtime, _ = self._get_file_info(path)
        except OSError:
            return False
        with self._connect() as conn:
            (n_rows,) = conn.execute(
                "SELECT COUNT(*) FROM page_text"
                " WHERE file_path = ? AND file_mtime = ?",
                (path, mtime),
            ).fetchone()
            if int(n_rows) == 0:
                return False
            rows = conn.execute(
                "SELECT pt.text FROM page_text pt"
                " LEFT JOIN page_embeddings pe"
                "   ON pe.file_path = pt.file_path"
                "   AND pe.page_num = pt.page_num"
                "   AND pe.file_mtime = pt.file_mtime"
                "   AND pe.model = ?"
                " WHERE pt.file_path = ? AND pt.file_mtime = ?"
                "   AND pt.text_length > 0 AND pe.page_num IS NULL",
                (model_name, path, mtime),
            ).fetchall()
        return all(not (text or "").strip() for (text,) in rows)

    def save_doc_profile(
        self,
        path: str,
        head_chars: int,
        embedding: "bytes | None",
        terms: dict[str, int],
        model_name: str,
        conn: "sqlite3.Connection | None" = None,
        head_page: "int | None" = None,
    ) -> None:
        """Persist one document's profile (see corpus.build_doc_profile).

        ``embedding`` is None when no page carried text; the row is
        still written so a backfill does not retry it forever. Keyed on
        file_path alone: a new model or mtime simply replaces the row.
        ``head_page=None`` marks the row legacy (head unrecorded), so the
        next backfill re-checks and rewrites it; callers that know the
        head must pass it.
        """
        mtime, _ = self._get_file_info(path)
        with self._write_conn(conn) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO doc_profiles"
                " (file_path, file_mtime, model, head_chars, embedding, terms,"
                " head_page) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    path,
                    mtime,
                    model_name,
                    head_chars,
                    embedding,
                    json.dumps(terms),
                    head_page,
                ),
            )

    def _doc_profile_rows(self, paths: list[str]) -> list[tuple[Any, ...]]:
        """Raw doc_profiles rows for paths whose stored mtime matches the
        file's current mtime. Files that no longer exist are skipped."""
        if not paths:
            return []
        current: dict[str, float] = {}
        for p in paths:
            try:
                current[p] = self._get_file_info(p)[0]
            except OSError:
                continue
        if not current:
            return []
        out: list[tuple[Any, ...]] = []
        keys = list(current)
        with self._connect() as conn:
            for i in range(0, len(keys), 500):
                chunk = keys[i : i + 500]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    "SELECT file_path, file_mtime, model, embedding, terms,"
                    f" head_page FROM doc_profiles WHERE file_path IN ({placeholders})",
                    chunk,
                ).fetchall()
                out.extend(r for r in rows if r[1] == current[r[0]])
        return out

    def get_doc_profiles(
        self, paths: list[str], model_name: str
    ) -> "dict[str, bytes | None]":
        """{path: head-vector blob or None} for valid (mtime, model) rows.

        None means "profiled, but no page had text": the document has no
        vector and the caller should not score it.
        """
        return {r[0]: r[3] for r in self._doc_profile_rows(paths) if r[2] == model_name}

    def get_doc_profile_heads(
        self, paths: list[str], model_name: str
    ) -> "dict[str, int | None]":
        """{path: head page (0-based, -1 none, None unrecorded)} for the
        same valid rows get_doc_profiles returns."""
        return {r[0]: r[5] for r in self._doc_profile_rows(paths) if r[2] == model_name}

    def first_text_pages(
        self, paths: list[str], max_page: "dict[str, int] | None" = None
    ) -> dict[str, int]:
        """{path: lowest page with text, -1 when none} as get_pages_text
        (no language) would read it.

        Same order of operations as get_pages_text: pick the latest row per
        page (_PICK_LATEST's ordering, any ocr_lang), then keep only rows
        whose file_mtime is the file's current mtime. Blank means only
        TEXT_BLANK_CHARS (see has_text); trim(), not LENGTH(), so an
        embedded NUL still counts as text. Paths with no mtime-valid row
        in range, or whose file is gone, are omitted: there is nothing to
        build from.

        ``max_page`` bounds a path's scan to pages ``0..max_page[path]``
        (paths not in it scan every page), so a profile check reads only
        the pages at or before its head instead of the whole document.
        One query per 400-path chunk (two parameters per path, under
        SQLite's old 999-parameter limit).
        """
        bounds = max_page or {}
        current: dict[str, float] = {}
        for p in paths:
            try:
                current[p] = self._get_file_info(p)[0]
            except OSError:
                continue
        out: dict[str, int] = {}
        keys = list(current)
        with self._connect() as conn:
            for i in range(0, len(keys), 400):
                chunk = keys[i : i + 400]
                values = ",".join("(?, ?)" for _ in chunk)
                params: list[object] = []
                for p in chunk:
                    params += [p, bounds.get(p)]
                rows = conn.execute(
                    f"WITH b(p, k) AS (VALUES {values})"
                    " SELECT file_path, file_mtime, MIN(CASE WHEN text IS NOT NULL"
                    "   AND trim(text, ' ' || char(9, 10, 13, 12, 11)) != ''"
                    "   THEN page_num END)"
                    " FROM ("
                    "   SELECT pt.file_path, pt.page_num, pt.file_mtime, pt.text,"
                    "     ROW_NUMBER() OVER ("
                    "       PARTITION BY pt.file_path, pt.page_num"
                    "       ORDER BY pt.created_at DESC, pt.rowid DESC"
                    "     ) AS rn"
                    "   FROM b JOIN page_text pt ON pt.file_path = b.p"
                    "     AND (b.k IS NULL OR pt.page_num <= b.k)"
                    " ) WHERE rn = 1"
                    " GROUP BY file_path, file_mtime",
                    params,
                ).fetchall()
                for path, mtime, first in rows:
                    if mtime == current[path]:
                        out[path] = -1 if first is None else int(first)
        return out

    def multi_row_pages(self, paths: list[str], page_num: int) -> set[str]:
        """Paths holding more than one page_text row for ``page_num`` (any
        mtime, any ocr_lang): the only way that page's latest row can differ
        from the one a profile was built from."""
        out: set[str] = set()
        with self._connect() as conn:
            for i in range(0, len(paths), 500):
                chunk = paths[i : i + 500]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    "SELECT file_path FROM page_text"
                    f" WHERE page_num = ? AND file_path IN ({placeholders})"
                    " GROUP BY file_path HAVING COUNT(*) > 1",
                    (page_num, *chunk),
                ).fetchall()
                out.update(r[0] for r in rows)
        return out

    def paths_with_text_rows_since_profile(self, paths: list[str]) -> set[str]:
        """Paths holding a page_text row with text (any page, mtime or
        ocr_lang) written at or after their doc_profiles row.

        A profile with no text can only go stale through such a row.
        created_at has one-second resolution on both tables, so ``>=``
        also catches a same-second write (a harmless extra check).
        """
        out: set[str] = set()
        with self._connect() as conn:
            for i in range(0, len(paths), 500):
                chunk = paths[i : i + 500]
                placeholders = ",".join("?" * len(chunk))
                rows = conn.execute(
                    "SELECT DISTINCT dp.file_path FROM doc_profiles dp"
                    " JOIN page_text pt ON pt.file_path = dp.file_path"
                    f" WHERE dp.file_path IN ({placeholders})"
                    "   AND pt.created_at >= dp.created_at"
                    "   AND trim(pt.text, ' ' || char(9, 10, 13, 12, 11)) != ''",
                    chunk,
                ).fetchall()
                out.update(r[0] for r in rows)
        return out

    def get_doc_terms(self, paths: list[str]) -> dict[str, dict[str, int]]:
        """{path: {term: count}} for mtime-valid rows, any model."""
        return {r[0]: json.loads(r[4]) for r in self._doc_profile_rows(paths)}

    def get_section_embeddings(
        self, path: str, section_ids: list[int]
    ) -> dict[int, bytes]:
        """Get cached raw embedding bytes for multiple sections of a PDF.

        Returns {section_id: blob} for sections whose mtime is still
        valid. Sections not in cache or with stale mtime are omitted.
        """
        if not section_ids:
            return {}

        placeholders = ",".join("?" * len(section_ids))
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT section_id, embedding, file_mtime"
                f" FROM section_embeddings"
                f" WHERE file_path = ? AND section_id IN ({placeholders})",
                (path, *section_ids),
            ).fetchall()

        result: dict[int, bytes] = {}
        for section_id, blob, mtime in rows:
            if self._is_cache_valid(path, mtime):
                result[int(section_id)] = bytes(blob)
        return result

    def save_section_embeddings(
        self,
        path: str,
        embeddings: dict[int, bytes],
        section_keys: dict[int, str],
        model: str,
    ) -> None:
        """Save section embedding blobs (idempotent INSERT OR REPLACE).

        Args:
            path: Path to PDF file.
            embeddings: {section_id: float32 blob}.
            section_keys: {section_id: stable string key}.
            model: Embedding model identifier.
        """
        if not embeddings:
            return

        mtime, _ = self._get_file_info(path)
        with self._connect() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO section_embeddings"
                " (file_path, section_id, section_key, file_mtime,"
                "  embedding, model)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (path, sid, section_keys[sid], mtime, blob, model)
                    for sid, blob in embeddings.items()
                ],
            )

    # ==================== Render Operations ====================

    def get_page_render(
        self,
        path: str,
        page_num: int,
        dpi: int,
        codec: str = "png",
        quality: int = 0,
    ) -> dict[str, Any] | None:
        """Get cached render for a page at a specific DPI, codec and quality.

        codec/quality are part of the key: a lossy JPEG must never satisfy a
        request for the lossless PNG at the same DPI.

        Returns None if not cached."""
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """SELECT file_path_on_disk, size_bytes, width, height,
                          file_mtime, codec, quality
                   FROM page_renders
                   WHERE file_path = ? AND page_num = ? AND dpi = ?
                     AND codec = ? AND quality = ?""",
                (path, page_num, dpi, codec, quality),
            ).fetchone()
            if row is None:
                return None
            if not self._is_cache_valid(path, row["file_mtime"]):
                return None
            if not Path(row["file_path_on_disk"]).exists():
                return None
            return {
                "file_path_on_disk": row["file_path_on_disk"],
                "size_bytes": row["size_bytes"],
                "width": row["width"],
                "height": row["height"],
                "codec": row["codec"],
                "quality": row["quality"],
            }

    def save_page_render(
        self,
        path: str,
        page_num: int,
        file_mtime: float,
        dpi: int,
        render_dict: dict[str, Any],
    ) -> None:
        """Save a render to cache.

        Unlinks the old image if the path changed (orphan guard)."""
        codec = render_dict.get("codec", "png")
        quality = render_dict.get("quality", 0)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT file_path_on_disk FROM page_renders"
                " WHERE file_path = ? AND page_num = ? AND dpi = ?"
                " AND codec = ? AND quality = ?",
                (path, page_num, dpi, codec, quality),
            ).fetchone()
            if existing and existing[0] != render_dict["file_path_on_disk"]:
                _unlink_quietly(existing[0])
            conn.execute(
                """INSERT OR REPLACE INTO page_renders
                   (file_path, page_num, file_mtime, dpi, codec, quality,
                    file_path_on_disk, size_bytes, width, height)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    path,
                    page_num,
                    file_mtime,
                    dpi,
                    codec,
                    quality,
                    render_dict["file_path_on_disk"],
                    render_dict["size_bytes"],
                    render_dict["width"],
                    render_dict["height"],
                ),
            )

    # ==================== Chart Extraction Operations ====================

    def get_page_charts(
        self, path: str, page_num: int, hints_hash: str, max_points: int
    ) -> dict[str, Any] | None:
        """Get cached chart-extraction result for a page.

        Keyed on (path, page_num, hints_hash, max_points). Returns None if
        not cached, or if the source file's mtime has changed since caching.
        """
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                # version filter on READ, not just the purge at open: with
                # per-conversation STDIO servers, an older-code process can
                # re-populate old-version rows AFTER this process's open-time
                # purge — without the filter those rows would be served as
                # current.
                """SELECT result_json, file_mtime
                   FROM page_charts
                   WHERE file_path = ? AND page_num = ?
                     AND hints_hash = ? AND max_points = ?
                     AND chart_extraction_version = ?""",
                (path, page_num, hints_hash, max_points, CHART_EXTRACTION_VERSION),
            ).fetchone()
            if row is None:
                return None
            if not self._is_cache_valid(path, row["file_mtime"]):
                return None
            result: dict[str, Any] = json.loads(row["result_json"])
            return result

    def save_page_charts(
        self,
        path: str,
        page_num: int,
        hints_hash: str,
        max_points: int,
        result: dict[str, Any],
    ) -> None:
        """Save a chart-extraction result to cache."""
        mtime, _ = self._get_file_info(path)

        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO page_charts
                   (file_path, page_num, file_mtime, hints_hash, max_points,
                    chart_extraction_version, result_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    path,
                    page_num,
                    mtime,
                    hints_hash,
                    max_points,
                    CHART_EXTRACTION_VERSION,
                    json.dumps(result),
                ),
            )

    # ==================== Cache Management ====================

    def _purge_paths(
        self, conn: sqlite3.Connection, paths: list[str], changed: bool = False
    ) -> None:
        """Delete every cached row and file for ``paths``.

        The one place a document leaves the cache, so a table added later
        only has to be listed in ``_PER_DOC_TABLES``. Tables that a cache
        may not have (FTS5 missing, ``page_blocks`` created on first write,
        the German pair) are skipped.

        ``changed=True`` is for a PDF that still exists but changed on disk:
        its section index is kept, because those tables carry no mtime and
        the next warm replaces them only when re-detection succeeds (a failed
        detection must not wipe a good index). Its ``doc_usage`` row is kept
        too, so the document stays tracked.
        """
        if not paths:
            return
        present = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        for start in range(0, len(paths), _PURGE_CHUNK):
            chunk = paths[start : start + _PURGE_CHUNK]
            placeholders = ",".join("?" * len(chunk))
            # Files on disk first: once the rows are gone nothing points at them.
            for table in ("page_images", "page_renders"):
                for (on_disk,) in conn.execute(
                    f"SELECT file_path_on_disk FROM {table}"
                    f" WHERE file_path IN ({placeholders})",
                    chunk,
                ).fetchall():
                    _unlink_quietly(on_disk)
            for table in _PER_DOC_TABLES:
                if changed and table in _KEPT_WHEN_CHANGED:
                    continue
                if table in present:
                    conn.execute(
                        f"DELETE FROM {table} WHERE file_path IN ({placeholders})",
                        chunk,
                    )

    def _invalidate_file(self, path: str) -> None:
        """Remove all cache entries for a file."""
        with self._connect() as conn:
            self._purge_paths(conn, [path], changed=True)

    def clear_expired(self) -> int:
        """
        Remove cache entries that can no longer be served or are not wanted.

        A document's rows stay while its PDF exists unchanged. The sweep
        drops a document whose PDF changed on disk, or has been missing for
        ``_MISSING_GRACE_DAYS`` (the wait spares an unmounted drive), or was
        not accessed within ``ttl_hours`` when that is set. Then, over
        ``max_bytes``, it evicts least recently used documents.

        Returns:
            Number of files cleared
        """
        with self._connect() as conn:
            purged: list[str] = []
            changed: list[str] = []
            present: list[str] = []
            missing: list[str] = []
            docs, cached_mtimes = self._cached_docs(conn)
            render_rows = conn.execute(
                "SELECT file_path, MIN(file_mtime) FROM page_renders"
                " GROUP BY file_path"
            ).fetchall()
            mtimes = self._stat_mtimes(
                list(dict.fromkeys(docs + [r[0] for r in render_rows]))
            )
            for path in docs:
                if path not in mtimes:
                    continue  # stat did not answer in time: leave it be
                mtime = mtimes[path]
                if mtime is None:
                    # Not found, or unreadable for now (permissions, a
                    # flaky network share): both wait out the grace period.
                    missing.append(path)
                    continue
                cached_mtime = cached_mtimes.get(path)
                if cached_mtime is None or mtime == cached_mtime:
                    present.append(path)
                else:
                    changed.append(path)  # rows can never be served
            for start in range(0, len(missing), _PURGE_CHUNK):
                chunk = missing[start : start + _PURGE_CHUNK]
                marks = ",".join("?" * len(chunk))
                conn.execute(
                    "UPDATE doc_usage SET missing_since = CURRENT_TIMESTAMP"
                    f" WHERE missing_since IS NULL AND file_path IN ({marks})",
                    chunk,
                )
                # Same clock and format as CURRENT_TIMESTAMP (see TTL below).
                purged.extend(
                    row[0]
                    for row in conn.execute(
                        "SELECT file_path FROM doc_usage"
                        " WHERE missing_since < datetime('now', ?)"
                        f" AND file_path IN ({marks})",
                        [f"-{_MISSING_GRACE_DAYS} days", *chunk],
                    ).fetchall()
                )
            for start in range(0, len(present), _PURGE_CHUNK):
                chunk = present[start : start + _PURGE_CHUNK]
                marks = ",".join("?" * len(chunk))
                conn.execute(
                    "UPDATE doc_usage SET missing_since = NULL"
                    f" WHERE missing_since IS NOT NULL AND file_path IN ({marks})",
                    chunk,
                )

            if self.ttl_hours is not None:
                # Compute the cutoff with SQLite's own clock: accessed_at is
                # written via CURRENT_TIMESTAMP (UTC, "YYYY-MM-DD HH:MM:SS"),
                # so comparing it against a Python datetime.now().isoformat()
                # (local timezone, "T" separator) mis-sorts fresh rows as
                # expired. datetime('now', ?) keeps both sides in the same
                # clock and format.
                purged.extend(
                    row[0]
                    for row in conn.execute(
                        "SELECT u.file_path FROM doc_usage u"
                        " LEFT JOIN pdf_metadata m USING (file_path)"
                        f" WHERE {_LAST_USED_SQL} < datetime('now', ?)",
                        (f"-{self.ttl_hours} hours",),
                    ).fetchall()
                )

            removed = set(purged)
            self._purge_paths(conn, list(removed))
            changed = [p for p in changed if p not in removed]
            self._purge_paths(conn, changed, changed=True)
            evicted = self._evict_over_cap(conn)
            expired_paths = [*removed, *changed, *evicted]

        # Renders of a PDF that changed on disk, including renders of a
        # document with no metadata row. A missing PDF keeps its renders:
        # they follow the document's grace period above.
        with self._connect() as conn2:
            for rpath, rmtime in render_rows:
                current = mtimes.get(rpath)
                if current is None or current == rmtime:
                    continue
                for (fp,) in conn2.execute(
                    "SELECT file_path_on_disk FROM page_renders WHERE file_path = ?",
                    (rpath,),
                ).fetchall():
                    _unlink_quietly(fp)
                conn2.execute("DELETE FROM page_renders WHERE file_path = ?", (rpath,))

        return len(expired_paths)

    def _cached_docs(
        self, conn: sqlite3.Connection
    ) -> tuple[list[str], dict[str, float]]:
        """Every document with cached rows, and the mtime they were cached at.

        A document is any path in any per-document table, so one cached only
        by pdf_read_pages, pdf_search or pdf_render_pages counts too. Each
        gets a ``doc_usage`` row if it has none: from its metadata's last use
        when it has metadata, else starting now (rows cached before the table
        existed must not read as never used). The mtime comes from
        ``pdf_metadata``, else the newest ``page_text`` or ``page_embeddings``
        row; a document with neither is tracked by existence alone.
        """
        present = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        union = " UNION ".join(
            f"SELECT file_path FROM {t}" for t in _PER_DOC_TABLES if t in present
        )
        docs = sorted(row[0] for row in conn.execute(union).fetchall())
        # A document with metadata starts from its last recorded use.
        conn.execute(
            "INSERT OR IGNORE INTO doc_usage (file_path, accessed_at)"
            " SELECT file_path, accessed_at FROM pdf_metadata"
        )
        conn.executemany(
            "INSERT OR IGNORE INTO doc_usage (file_path) VALUES (?)",
            [(path,) for path in docs],
        )
        cached: dict[str, float] = {}
        for sql in (
            "SELECT file_path, MAX(file_mtime) FROM page_embeddings"
            " GROUP BY file_path",
            "SELECT file_path, MAX(file_mtime) FROM page_text GROUP BY file_path",
            "SELECT file_path, file_mtime FROM pdf_metadata",
        ):
            # Later queries win: metadata over text over embeddings.
            cached.update(conn.execute(sql).fetchall())
        return docs, cached

    def _evict_over_cap(self, conn: sqlite3.Connection) -> list[str]:
        """Evict least recently used documents until under ``max_bytes``.

        One pass driven by the content estimate, never by re-measuring the
        file (see ``_ESTIMATE_TO_DISK``). Live bytes only gate the pass: they
        never read below the content, so under the cap means nothing to do.
        """
        if self.max_bytes is None or self._live_bytes(conn) <= self.max_bytes:
            return []
        order = [
            row[0]
            for row in conn.execute(
                "SELECT u.file_path FROM doc_usage u"
                " LEFT JOIN pdf_metadata m USING (file_path)"
                f" ORDER BY {_LAST_USED_SQL}, u.file_path"
            ).fetchall()
        ]
        est = self._doc_size_estimates(conn)
        total = sum(est.get(path, 0) for path in order)
        victims: list[str] = []
        for path in order:
            if total * _ESTIMATE_TO_DISK <= self.max_bytes:
                break
            victims.append(path)
            total -= est.get(path, 0)
        self._purge_paths(conn, victims)
        return victims

    def _live_bytes(self, conn: sqlite3.Connection) -> int:
        """Bytes in use: SQLite pages holding data plus image/render files."""
        page_count = conn.execute("PRAGMA page_count").fetchone()[0]
        free = conn.execute("PRAGMA freelist_count").fetchone()[0]
        page_size = conn.execute("PRAGMA page_size").fetchone()[0]
        return int((page_count - free) * page_size) + self._files_bytes()

    def _files_bytes(self) -> int:
        """Bytes of extracted images and renders on disk."""
        try:
            images = sum(f.stat().st_size for f in self.images_dir.glob("*.png"))
        except FileNotFoundError:
            images = 0
        try:
            # "*" not "*.png": render_pages also writes ".jpg" files
            # (the JPEG fallback ladder), which "*.png" silently missed.
            renders = sum(
                f.stat().st_size for f in self.renders_dir.glob("*") if f.is_file()
            )
        except FileNotFoundError:
            renders = 0
        return images + renders

    def _doc_size_estimates(self, conn: sqlite3.Connection) -> dict[str, int]:
        """Estimated content bytes per cached document.

        Text counts three times (the row plus the porter and CJK indexes);
        everything else once. ``_ESTIMATE_TO_DISK`` turns this into file size.
        """
        queries = [
            "SELECT file_path, 3 * SUM(length(CAST(text AS BLOB)))"
            " FROM page_text GROUP BY file_path",
            "SELECT file_path, SUM(length(embedding))"
            " FROM page_embeddings GROUP BY file_path",
            "SELECT file_path, SUM(length(embedding))"
            " FROM section_embeddings GROUP BY file_path",
            "SELECT file_path, SUM(length(CAST(data AS BLOB)))"
            " FROM page_tables GROUP BY file_path",
            "SELECT file_path, SUM(size_bytes) FROM page_images GROUP BY file_path",
            "SELECT file_path, SUM(size_bytes) FROM page_renders GROUP BY file_path",
        ]
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'page_blocks'"
        ).fetchone():
            queries.append(
                "SELECT file_path, SUM(length(CAST(blocks AS BLOB)))"
                " FROM page_blocks GROUP BY file_path"
            )
        est: dict[str, int] = {}
        for sql in queries:
            for path, size in conn.execute(sql).fetchall():
                est[path] = est.get(path, 0) + int(size or 0)
        return est

    def clear_all(self) -> int:
        """Clear entire cache. Returns number of files cleared."""
        # Delete all image files and render files
        shutil.rmtree(self.images_dir, ignore_errors=True)
        self.images_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(self.images_dir), 0o700)
        shutil.rmtree(self.renders_dir, ignore_errors=True)
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(str(self.renders_dir), 0o700)

        with self._connect() as conn:
            count = conn.execute("SELECT COUNT(*) FROM pdf_metadata").fetchone()[0]
            conn.execute("DELETE FROM pdf_metadata")
            conn.execute("DELETE FROM page_text")
            conn.execute("DELETE FROM page_images")
            conn.execute("DELETE FROM page_tables")
            conn.execute("DELETE FROM page_layout_tables")
            conn.execute("DELETE FROM page_reread_tables")
            conn.execute("DELETE FROM page_embeddings")
            conn.execute("DELETE FROM doc_profiles")
            conn.execute("DELETE FROM section_embeddings")
            conn.execute("DELETE FROM page_renders")
            conn.execute("DELETE FROM page_charts")
            # page_blocks is created on first write, so it may not exist yet.
            if conn.execute(
                "SELECT 1 FROM sqlite_master"
                " WHERE type = 'table' AND name = 'page_blocks'"
            ).fetchone():
                conn.execute("DELETE FROM page_blocks")
            if self.fts_available:
                conn.execute("DELETE FROM pdf_search_fts")
                conn.execute("DELETE FROM pdf_search_fts_cjk")
                conn.execute("DELETE FROM pdf_section_fts")
                conn.execute("DELETE FROM pdf_section_fts_cjk")
                if self._de_tables_exist:
                    conn.execute("DELETE FROM pdf_search_fts_de")
                    conn.execute("DELETE FROM pdf_section_fts_de")
            # Return freed pages to the filesystem, or the DB file keeps
            # its high-water size and cache_size_bytes reports megabytes
            # of residual after a full clear. VACUUM cannot run inside a
            # transaction, so commit the deletes first.
            conn.commit()
            conn.execute("VACUUM")
            # In WAL mode VACUUM's rebuilt pages land in the -wal sidecar, so
            # the main database file keeps its high-water size until a
            # checkpoint folds them back in. TRUNCATE also resets the sidecar
            # itself, so cache_size_bytes reports the real post-clear size
            # instead of megabytes of residual.
            #
            # Suppressed: the TRUNCATE argument needs SQLite 3.8.8, and this
            # project declares no minimum SQLite version (requires-python is
            # the only floor). It also no-ops while another connection reads.
            # Either way a checkpoint is an optimisation and must not be able
            # to fail a cache clear.
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            return int(count)

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        with self._connect() as conn:
            stats = {}

            # Count files
            stats["total_files"] = conn.execute(
                "SELECT COUNT(*) FROM pdf_metadata"
            ).fetchone()[0]

            # Count pages, not rows: one page can hold several ocr_lang rows.
            stats["total_pages"] = conn.execute(
                "SELECT COUNT(*) FROM"
                " (SELECT DISTINCT file_path, page_num FROM page_text)"
            ).fetchone()[0]

            # Count images (exclude sentinel rows)
            stats["total_images"] = conn.execute(
                "SELECT COUNT(*) FROM page_images WHERE image_index >= 0"
            ).fetchone()[0]

            stats["total_tables"] = conn.execute(
                "SELECT COALESCE(SUM(json_array_length(data)), 0) FROM page_tables"
            ).fetchone()[0]

            stats["total_layout_tables"] = conn.execute(
                "SELECT COALESCE(SUM(json_array_length(data)), 0)"
                " FROM page_layout_tables"
            ).fetchone()[0]

            stats["embedding_pages"] = conn.execute(
                "SELECT COUNT(DISTINCT file_path || ':' || page_num)"
                " FROM page_embeddings"
            ).fetchone()[0]

            stats["total_renders"] = conn.execute(
                "SELECT COUNT(*) FROM page_renders"
            ).fetchone()[0]

            stats["total_charts"] = conn.execute(
                "SELECT COUNT(*) FROM page_charts"
            ).fetchone()[0]

            # FTS5 indexed page count
            if self.fts_available:
                stats["fts_indexed_pages"] = conn.execute(
                    "SELECT COUNT(*) FROM pdf_search_fts"
                ).fetchone()[0]
            else:
                stats["fts_indexed_pages"] = 0

            # Total text size
            row = conn.execute("SELECT SUM(text_length) FROM page_text").fetchone()
            stats["total_text_chars"] = row[0] or 0

            # Database file size + image directory size + renders directory size
            files_size = self._files_bytes()
            # Fold the WAL back into the main database before sizing it.
            # Summing cache.db* instead would report a number that moves with
            # checkpoint timing: the -wal sidecar grows as pages are written
            # and drops back on every auto-checkpoint, so the reported cache
            # size could FALL right after a caller added a document. This is
            # a diagnostic call, so paying a checkpoint here buys a stable,
            # monotonic number. TRUNCATE is best-effort: it no-ops while
            # another connection is reading, which only leaves some bytes in
            # the sidecar, so both files are still counted below.
            with contextlib.suppress(sqlite3.OperationalError):
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db_size = sum(
                f.stat().st_size
                for f in self.cache_dir.glob(self.db_path.name + "*")
                if f.is_file()
            )
            stats["cache_size_bytes"] = db_size + files_size
            stats["cache_size_mb"] = round(stats["cache_size_bytes"] / (1024 * 1024), 2)

            return stats

    # ==================== FTS5 Search Operations ====================

    def _cjk_excerpt(
        self, path: str, page_num: int, query: str, context_chars: int
    ) -> str | None:
        """Build an excerpt from ORIGINAL page text for a CJK match.

        Query tokens (whitespace-split, AND semantics matching the FTS5 query)
        are checked independently: EACH token must appear as a literal
        substring of the page text. This is the contiguity post-filter that
        drops rare cross-separator false positives, applied per token rather
        than to the whole query, so a multi-term query is not required to
        appear as one contiguous run. Returns None when any token's literal
        substring is absent. Otherwise returns a context window centered on
        the earliest-occurring token (lowest string index) among those found.
        """
        original = self.get_page_text(path, page_num) or ""
        text, index = _strip_for_match(original)
        tokens = strip_marks(query).split()
        if not tokens:
            return None
        best_idx: int | None = None
        best_len = 0
        for token in tokens:
            span = _find_token(text, token)
            if span is None:
                return None
            if best_idx is None or span[0] < best_idx:
                best_idx, best_len = span[0], span[1] - span[0]
        assert best_idx is not None
        half = max(0, (context_chars - best_len) // 2)
        start = max(0, best_idx - half)
        end = min(len(text), best_idx + best_len + half)
        if index is not None:
            return widen_to_token_bounds(original, index[start], index[end])
        return widen_to_token_bounds(text, start, end)

    def _german_excerpt(
        self, path: str, page_num: int, query: str, context_chars: int
    ) -> str | None:
        """Build an excerpt from ORIGINAL page text for a German-stemmed match.

        Unlike the CJK excerpt (literal substring per token), a German match
        is stem-EQUAL, not literal: the query word and the page's word can be
        different inflections of the same stem ("Kündigungen" vs. the page's
        "kündigen"). Re-tokenizes the original page text with the same rule
        `_german_normalize` uses, stems each token, and returns the window
        around the earliest page token whose stem is among the query's
        stems -- keeping the ORIGINAL (unstemmed) span for display. Returns
        None if no query stem occurs anywhere on the page (should not happen
        for a page FTS5 already matched; a safety net, not the common path).
        """
        original = self.get_page_text(path, page_num) or ""
        text, index = _strip_for_match(original)
        query_stems = set(_german_normalize(query).split())
        if not query_stems:
            return None
        stemmer = _get_german_stemmer()
        for m in _GERMAN_TOKEN_RE.finditer(text):
            if stemmer.stemWord(m.group(0).lower()) in query_stems:
                half = max(0, (context_chars - (m.end() - m.start())) // 2)
                start = max(0, m.start() - half)
                end = min(len(text), m.end() + half)
                if index is not None:
                    return widen_to_token_bounds(original, index[start], index[end])
                return widen_to_token_bounds(text, start, end)
        return None

    @staticmethod
    def _doc_has_segmented_text(conn: sqlite3.Connection, path: str) -> bool:
        """True if any cached page of ``path`` holds a CJK or Indic character.

        Reads ``page_text`` (the rows `_build_temp_page_fts` indexes), not the
        ``pdf_search_fts_cjk`` mirror, so the answer cannot be wrong for a
        document whose mirror rows are missing.
        """
        rows = conn.execute(
            "SELECT text FROM page_text WHERE file_path = ?", (path,)
        ).fetchall()
        return any(text and _contains_segmented(text) for (text,) in rows)

    def _build_temp_page_fts(
        self, conn: sqlite3.Connection, path: str, cjk: bool, de: bool = False
    ) -> None:
        """Build a connection-local FTS index over one document's pages.

        FTS5 ``bm25()`` derives IDF from term statistics over the ENTIRE
        virtual table, so ranking against the shared ``pdf_search_fts`` table
        depends on every other cached PDF (issue #17). Rebuilding a temp index
        holding only this document's pages makes ``bm25()`` IDF document-local,
        so a PDF's page ranking is stable regardless of what else is cached.
        The temp table is dropped automatically when ``conn`` closes.

        ``cjk`` and ``de`` are mutually exclusive (callers never set both).
        """
        tokenizer = (
            self.fts_tokenizer_segmented
            if cjk
            else "unicode61" if de else "porter unicode61"
        )
        conn.execute("DROP TABLE IF EXISTS temp.doc_fts")
        conn.execute(
            "CREATE VIRTUAL TABLE temp.doc_fts USING fts5("
            "page_num UNINDEXED, text, orig_text UNINDEXED,"
            f' tokenize="{tokenizer}")'
        )
        if de:
            # Copy already-stemmed rows from the shared mirror instead of
            # re-stemming this document's pages on every query -- stemming
            # is the expensive part (~1s/query on a 121-page document,
            # measured, vs ~5ms for the porter/CJK paths below, which are
            # cheap enough to redo per query). The mirror is kept complete
            # by every writer plus the open-time sync (see
            # _sync_de_tables), so this is normally a plain copy.
            rows = conn.execute(
                "SELECT page_num, text FROM pdf_search_fts_de WHERE file_path = ?",
                (path,),
            ).fetchall()
            # Compare against page_text's count (indexed on file_path, so
            # cheap) rather than just checking "rows is empty": a document
            # PARTIALLY present in the mirror -- e.g. one page written by an
            # instance whose _de_tables_exist was still False when it wrote,
            # after this cache's own open-time sync already ran -- would
            # otherwise silently search only that partial set instead of
            # falling back. A stale-but-same-length mirror (re-extracted
            # text, same page count) is not caught by a count check; that
            # narrower window is closed by the next full cache open, not
            # here (see _sync_de_tables).
            (page_text_count,) = conn.execute(
                "SELECT COUNT(*) FROM page_text WHERE file_path = ?", (path,)
            ).fetchone()
            if len(rows) != page_text_count:
                page_rows = conn.execute(
                    "SELECT page_num, text FROM page_text WHERE file_path = ?",
                    (path,),
                ).fetchall()
                rows = [(pn, _german_normalize(txt)) for pn, txt in page_rows]
            conn.executemany(
                "INSERT INTO temp.doc_fts (page_num, text) VALUES (?, ?)",
                rows,
            )
        elif cjk:
            rows = conn.execute(
                "SELECT page_num, text FROM page_text WHERE file_path = ?",
                (path,),
            ).fetchall()
            conn.executemany(
                "INSERT INTO temp.doc_fts (page_num, text) VALUES (?, ?)",
                [(pn, _segment_split(txt)) for pn, txt in rows],
            )
        else:
            # Copy the already-stripped shared rows (pure SQL) when they cover
            # every cached page; otherwise strip the latest page_text row per
            # page here. DISTINCT: a page OCR'd in two languages has two
            # page_text rows but one FTS row.
            (indexed,) = conn.execute(
                "SELECT COUNT(*) FROM pdf_search_fts WHERE file_path = ?", (path,)
            ).fetchone()
            (cached,) = conn.execute(
                "SELECT COUNT(DISTINCT page_num) FROM page_text WHERE file_path = ?",
                (path,),
            ).fetchone()
            if indexed == cached:
                conn.execute(
                    "INSERT INTO temp.doc_fts (page_num, text, orig_text)"
                    " SELECT page_num, text, orig_text FROM pdf_search_fts"
                    " WHERE file_path = ? ORDER BY page_num",
                    (path,),
                )
            else:
                rows = conn.execute(_LATEST_PAGE_ROWS_FOR_DOC, (path,)).fetchall()
                conn.executemany(
                    "INSERT INTO temp.doc_fts (page_num, text, orig_text)"
                    " VALUES (?, ?, ?)",
                    [(pn, *_fts_pair(txt)) for pn, txt in rows],
                )

    def search_fts(
        self,
        path: str,
        query: str,
        max_results: int,
        context_chars: int,
        allow_or_fallback: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Search the FTS5 index for pages matching query.

        Returns at most max_results results sorted by descending BM25 relevance.
        Each result has keys: page (1-indexed), excerpt (str), score (float >= 0).
        Results recovered by the OR retry also carry ``_partial: True`` (they
        may lack some query terms); callers report it as ``keyword_match``
        and drop the key before returning matches.
        Returns [] when fts_available is False or no matches found.

        Args:
            path: Path to PDF file (must match the value stored at index time)
            query: Search query (Porter stemming applied; FTS5 operators escaped)
            allow_or_fallback: retry an unmatched multi-word query with the
                tokens OR-joined (see `_fts5_or_fallback`). Callers that
                search MANY documents and compare them must pass False:
                relaxing every document independently floods the comparison
                with loose single-term hits and destroys the discrimination
                that "this document matched and that one did not" provides.
            max_results: Maximum number of results to return
            context_chars: Approximate characters of context in excerpts
        """
        if not self.fts_available:
            return []

        if _contains_segmented(query):
            escaped = _escape_fts5_query_cjk(query)
            with self._connect() as conn:
                # Every phrase is AND-required, so when one holds a segmented
                # character only a page carrying one can match. A document
                # with none returns [] here instead of re-segmenting and
                # indexing every page: that rebuild was the whole multi-second
                # tail of a CJK query over an English corpus. The skip is per
                # document, never per page, so doc-local BM25 is unchanged.
                if _contains_segmented(escaped) and not self._doc_has_segmented_text(
                    conn, path
                ):
                    return []
                try:
                    self._build_temp_page_fts(conn, path, cjk=True)
                    rows = conn.execute(
                        "SELECT page_num, -bm25(doc_fts)"
                        " FROM doc_fts"
                        " WHERE doc_fts MATCH ?"
                        " ORDER BY bm25(doc_fts) LIMIT ?",
                        (escaped, max_results),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return []
            out: list[dict[str, Any]] = []
            for page_num, score in rows:
                excerpt = self._cjk_excerpt(path, int(page_num), query, context_chars)
                if excerpt is None:
                    continue  # contiguity post-filter: cross-separator false hit
                out.append(
                    {
                        "page": int(page_num) + 1,
                        "excerpt": excerpt,
                        "score": float(score),
                    }
                )
            return out

        if self.fts_language == "de":
            escaped = _escape_fts5_query_de(query)
            sql = (
                "SELECT page_num, -bm25(doc_fts)"
                " FROM doc_fts"
                " WHERE doc_fts MATCH ?"
                " ORDER BY bm25(doc_fts) LIMIT ?"
            )
            with self._connect() as conn:
                try:
                    self._build_temp_page_fts(conn, path, cjk=False, de=True)
                    rows = conn.execute(sql, (escaped, max_results)).fetchall()
                    partial = False
                    if not rows and allow_or_fallback:
                        # Mirror the default path's OR retry (an unmatched
                        # multi-word query keeps one absent stem from
                        # zeroing an otherwise precise query). Excluded
                        # from the multi-document comparison path (which
                        # passes allow_or_fallback=False), same reason as
                        # the default path: relaxing every document
                        # independently there would flood the comparison
                        # with loose single-term hits.
                        alt = _fts5_or_fallback_de(query)
                        if alt is not None:
                            rows = conn.execute(sql, (alt, max_results)).fetchall()
                            partial = bool(rows)
                except sqlite3.OperationalError:
                    return []
            out = []
            for page_num, score in rows:
                # _german_excerpt windows around the EARLIEST page token
                # whose stem is in the query's stem set (an ANY match, not
                # ALL), so an OR-recovered page -- one missing some query
                # stems -- still produces a valid excerpt here.
                excerpt = self._german_excerpt(
                    path, int(page_num), query, context_chars
                )
                if excerpt is None:
                    continue
                out.append(
                    {
                        "page": int(page_num) + 1,
                        "excerpt": excerpt,
                        "score": float(score),
                        **({"_partial": True} if partial else {}),
                    }
                )
            return out

        escaped = _escape_fts5_query(query)
        # Map context_chars to FTS5 snippet token count (approximate)
        num_tokens = max(4, min(64, context_chars // 5))

        with self._connect() as conn:
            try:
                self._build_temp_page_fts(conn, path, cjk=False)
                sql = (
                    "SELECT page_num,"
                    " snippet(doc_fts, 1, '', '', '...', ?),"
                    " -bm25(doc_fts), text, orig_text"
                    " FROM doc_fts"
                    " WHERE doc_fts MATCH ?"
                    " ORDER BY bm25(doc_fts)"
                    " LIMIT ?"
                )
                rows = conn.execute(sql, (num_tokens, escaped, max_results)).fetchall()
                partial = False
                if not rows and allow_or_fallback:
                    # Every AND token must share a page; one absent word
                    # zeroes an otherwise precise question-shaped query.
                    alt = _fts5_or_fallback(query)
                    if alt is not None:
                        rows = conn.execute(
                            sql, (num_tokens, alt, max_results)
                        ).fetchall()
                        partial = bool(rows)
            except sqlite3.OperationalError:
                return []

        return [
            {
                "page": int(page_num) + 1,
                "excerpt": _locate_original(excerpt or "", text or "", orig),
                "score": float(score),
                **({"_partial": True} if partial else {}),
            }
            for page_num, excerpt, score, text, orig in rows
        ]

    def search_fts_corpus(
        self,
        paths: list[str],
        query: str,
        max_results: int,
        context_chars: int,
    ) -> CorpusKeywordResult | None:
        """Rank pages across ``paths`` with ONE BM25 query on ``pdf_search_fts``.

        ``search_fts`` scores each document against its own temp index, so
        its scores cannot be compared across documents; corpus search had to
        fuse per-document rank lists, which gives every document's best page
        the same fused score. Here IDF comes from the shared table (every
        cached document), so a document that matches clearly better can hold
        several top slots.

        Tiers, best first: pages holding the query as an exact phrase, then
        pages holding every term, and only when NO listed document holds
        every term, pages holding any non-stopword term. Mixing partial
        matches in next to full ones was measured to push exact needle hits
        down after fusion, so the partial tier is a fallback, not a tail.

        Returns None when the shared index cannot answer faithfully and the
        caller should use the per-document path: FTS5 unavailable, a CJK
        query or German mode (their own tokenisation and tables), or a
        listed document whose pages are not all in ``pdf_search_fts``.
        """
        if not self.fts_available or not paths:
            return None
        if _contains_segmented(query) or self.fts_language == "de":
            return None
        phrase, all_terms, partial = _fts5_corpus_tiers(query)
        if all_terms is None:
            return CorpusKeywordResult()

        num_tokens = max(4, min(64, context_chars // 5))
        placeholders = ",".join("?" * len(paths))
        in_paths = f"file_path IN ({placeholders})"
        rank_sql = (
            "SELECT file_path, page_num,"
            " snippet(pdf_search_fts, 2, '', '', '...', ?),"
            " -bm25(pdf_search_fts), text, orig_text"
            " FROM pdf_search_fts"
            f" WHERE pdf_search_fts MATCH ? AND {in_paths}"
            " ORDER BY bm25(pdf_search_fts) LIMIT ?"
        )
        count_sql = (
            "SELECT file_path, COUNT(*) FROM pdf_search_fts"
            f" WHERE pdf_search_fts MATCH ? AND {in_paths} GROUP BY file_path"
        )

        with self._connect() as conn:
            try:
                indexed = dict(
                    conn.execute(
                        "SELECT file_path, COUNT(*) FROM pdf_search_fts"
                        f" WHERE {in_paths} GROUP BY file_path",
                        paths,
                    ).fetchall()
                )
                cached = dict(
                    conn.execute(
                        "SELECT file_path, COUNT(DISTINCT page_num) FROM page_text"
                        f" WHERE {in_paths} GROUP BY file_path",
                        paths,
                    ).fetchall()
                )
                if any(indexed.get(p, 0) != cached.get(p, 0) for p in paths):
                    return None

                def ranked(expr: str) -> list[tuple[Any, ...]]:
                    return conn.execute(
                        rank_sql, (num_tokens, expr, *paths, max_results)
                    ).fetchall()

                def counts(expr: str) -> dict[str, int]:
                    return {
                        path: min(int(n), max_results)
                        for path, n in conn.execute(
                            count_sql, (expr, *paths)
                        ).fetchall()
                    }

                and_counts = counts(all_terms)
                used_partial = False
                if and_counts:
                    rows = (ranked(phrase) if phrase else []) + ranked(all_terms)
                    tier_counts = and_counts
                elif partial is not None:
                    rows = ranked(partial)
                    tier_counts = counts(partial)
                    used_partial = bool(rows)
                else:
                    rows, tier_counts = [], {}
            except sqlite3.OperationalError:
                return None

        matches: list[dict[str, Any]] = []
        seen: set[tuple[str, int]] = set()
        for path, page_num, excerpt, score, text, orig in rows:
            key = (path, int(page_num))
            if key in seen:
                continue
            seen.add(key)
            matches.append(
                {
                    "path": path,
                    "page": int(page_num) + 1,
                    "excerpt": _locate_original(excerpt or "", text or "", orig),
                    "score": float(score),
                }
            )
            if len(matches) == max_results:
                break
        return CorpusKeywordResult(matches, tier_counts, and_counts, used_partial)

    def get_fts_page_counts(self, path: str, query: str) -> dict[int, int]:
        """
        Return per-page token-occurrence counts for query.

        Queries the FTS5 index for ALL matching pages (no LIMIT) using the
        same tokenised AND semantics as `_escape_fts5_query`. For each
        matched page, sums case-insensitive occurrences of every query
        token in the stored text — a per-page intensity signal that
        agrees with the retrieval path (so pages returned in `matches`
        are guaranteed to appear here).

        Returns a dict mapping 0-indexed page_num to total token-occurrence
        count. Returns {} when fts_available is False, the query has no
        usable tokens, or no pages match.
        """
        if not self.fts_available:
            return {}

        if _contains_segmented(query):
            escaped = _escape_fts5_query_cjk(query)
            tokens = strip_marks(query).split()
            with self._connect() as conn:
                try:
                    rows = conn.execute(
                        "SELECT page_num FROM pdf_search_fts_cjk"
                        " WHERE pdf_search_fts_cjk MATCH ? AND file_path = ?",
                        (escaped, path),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return {}
            counts: dict[int, int] = {}
            for (page_num,) in rows:
                text = strip_marks(self.get_page_text(path, int(page_num)) or "")
                per_token = [_count_token(text, tok) for tok in tokens]
                count = sum(per_token) if all(per_token) else 0
                if count > 0:
                    counts[int(page_num)] = count
            return counts

        if self.fts_language == "de":
            escaped = _escape_fts5_query_de(query)
            query_stems = set(_german_normalize(query).split())
            if not query_stems:
                return {}
            with self._connect() as conn:
                try:
                    # Build the same connection-local, always-in-sync temp
                    # index search_fts uses (falls back to stemming from
                    # page_text when the shared mirror is missing or partial
                    # for this path -- see _build_temp_page_fts) instead of
                    # querying pdf_search_fts_de directly, so this always
                    # agrees with what search_fts actually matched.
                    self._build_temp_page_fts(conn, path, cjk=False, de=True)
                    sql = "SELECT page_num, text FROM doc_fts WHERE doc_fts MATCH ?"
                    rows = conn.execute(sql, (escaped,)).fetchall()
                    if not rows:
                        # Mirror search_fts's OR retry so the "pages in
                        # matches also appear here" invariant keeps holding.
                        alt = _fts5_or_fallback_de(query)
                        if alt is not None:
                            rows = conn.execute(sql, (alt,)).fetchall()
                except sqlite3.OperationalError:
                    return {}
            # Count against the temp index's text, which is already the
            # `_german_normalize` stem stream. Re-stemming each matched
            # page's raw text instead cost 4-5 s per query on a 490-page
            # document once the OR fallback matched nearly every page.
            de_counts: dict[int, int] = {}
            for page_num, stemmed_text in rows:
                count = sum(1 for tok in stemmed_text.split() if tok in query_stems)
                if count > 0:
                    de_counts[int(page_num)] = count
            return de_counts

        tokens_lower = [
            _FTS_TOKEN_STRIP.sub("", tok).lower() for tok in strip_marks(query).split()
        ]
        tokens_lower = [t for t in tokens_lower if t]
        if not tokens_lower:
            return {}

        escaped = _escape_fts5_query(query)

        with self._connect() as conn:
            try:
                sql = (
                    "SELECT page_num, text"
                    " FROM pdf_search_fts"
                    " WHERE pdf_search_fts MATCH ? AND file_path = ?"
                )
                rows = conn.execute(sql, (escaped, path)).fetchall()
                if not rows:
                    # Mirror search_fts's fallback so the documented
                    # invariant holds: every page in `matches` appears here.
                    alt = _fts5_or_fallback(query)
                    if alt is not None:
                        rows = conn.execute(sql, (alt, path)).fetchall()
            except sqlite3.OperationalError:
                return {}

        result: dict[int, int] = {}
        for page_num, text in rows:
            text_lower = text.lower()
            count = sum(text_lower.count(t) for t in tokens_lower)
            if count > 0:
                result[int(page_num)] = count
        return result

    def get_fts_index_coverage(self, path: str) -> tuple[int, int]:
        """
        Return (fts_indexed_pages, total_cached_pages) for path.

        When fts_available is False, returns (0, page_text_count) so that
        the FTS eligibility check (indexed == total > 0) never fires
        on a file that has cached page_text rows but no FTS rows.
        """
        with self._connect() as conn:
            # DISTINCT page_num: a page holds one row per ocr_lang, but FTS
            # holds one row per page, so counting rows here would make the
            # `indexed == total == doc_pages` check fail on any document with
            # a page cached in two languages and silently drop it onto the
            # slower per-query index (issue #27).
            total = conn.execute(
                "SELECT COUNT(DISTINCT page_num) FROM page_text" " WHERE file_path = ?",
                (path,),
            ).fetchone()[0]

            if not self.fts_available:
                return (0, int(total))

            indexed = conn.execute(
                "SELECT COUNT(*) FROM pdf_search_fts WHERE file_path = ?",
                (path,),
            ).fetchone()[0]

        return (int(indexed), int(total))

    def index_sections(self, path: str, sections: list[Section]) -> None:
        """
        Replace the cached section FTS5 entries for `path` with the given list.

        Uses DELETE + INSERT for atomic replacement (FTS5 lacks PRIMARY KEY,
        matching the existing pattern for page indexing).

        No-op if FTS5 is unavailable on this SQLite build.
        """
        if not self.fts_available:
            return
        with self._connect() as conn:
            conn.execute("DELETE FROM pdf_section_fts WHERE file_path = ?", (path,))
            if sections:
                conn.executemany(
                    "INSERT INTO pdf_section_fts"
                    " (file_path, section_id, title, text,"
                    " start_page, end_page, title_source, orig_title, orig_text)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            path,
                            i,
                            _fts_pair(s.title)[0],
                            _fts_pair(s.text)[0],
                            s.start_page,
                            s.end_page,
                            s.title_source,
                            _fts_pair(s.title)[1],
                            _fts_pair(s.text)[1],
                        )
                        for i, s in enumerate(sections)
                    ],
                )
            conn.execute("DELETE FROM pdf_section_fts_cjk WHERE file_path = ?", (path,))
            cjk_sections = [
                (
                    path,
                    i,
                    _segment_split(s.title or ""),
                    _segment_split(s.text or ""),
                    s.start_page,
                    s.end_page,
                    s.title_source,
                )
                for i, s in enumerate(sections)
                if _contains_segmented(s.title or "")
                or _contains_segmented(s.text or "")
            ]
            if cjk_sections:
                conn.executemany(
                    "INSERT INTO pdf_section_fts_cjk"
                    " (file_path, section_id, title, text,"
                    " start_page, end_page, title_source)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    cjk_sections,
                )
            if self._de_tables_exist:
                conn.execute(
                    "DELETE FROM pdf_section_fts_de WHERE file_path = ?", (path,)
                )
                de_sections = [
                    (
                        path,
                        i,
                        _german_normalize(s.title or ""),
                        _german_normalize(s.text or ""),
                        s.start_page,
                        s.end_page,
                        s.title_source,
                    )
                    for i, s in enumerate(sections)
                ]
                if de_sections:
                    conn.executemany(
                        "INSERT INTO pdf_section_fts_de"
                        " (file_path, section_id, title, text,"
                        " start_page, end_page, title_source)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?)",
                        de_sections,
                    )

    def _build_temp_section_fts(
        self, conn: sqlite3.Connection, path: str, cjk: bool, de: bool = False
    ) -> None:
        """Build a connection-local section FTS index over one document.

        Same document-local IDF rationale as ``_build_temp_page_fts`` (issue
        #17). Rows are copied from the shared section table (already
        tokenized at index time) for this ``path`` only. Dropped when
        ``conn`` closes.

        ``cjk`` and ``de`` are mutually exclusive (callers never set both).
        """
        src = (
            "pdf_section_fts_de"
            if de
            else "pdf_section_fts_cjk" if cjk else "pdf_section_fts"
        )
        tokenizer = (
            self.fts_tokenizer_segmented
            if cjk
            else "unicode61" if de else "porter unicode61"
        )
        conn.execute("DROP TABLE IF EXISTS temp.doc_sec_fts")
        conn.execute(
            "CREATE VIRTUAL TABLE temp.doc_sec_fts USING fts5("
            "section_id UNINDEXED, title, text,"
            " start_page UNINDEXED, end_page UNINDEXED,"
            " title_source UNINDEXED, orig_title UNINDEXED,"
            f' tokenize="{tokenizer}")'
        )
        orig = "orig_title" if src == "pdf_section_fts" else "NULL"
        conn.execute(
            "INSERT INTO temp.doc_sec_fts"
            " (section_id, title, text, start_page, end_page, title_source,"
            " orig_title)"
            " SELECT section_id, title, text, start_page, end_page,"
            f" title_source, {orig} FROM {src} WHERE file_path = ?",
            (path,),
        )

    def search_section_fts(
        self,
        path: str,
        query: str,
        max_results: int,
    ) -> list[dict[str, Any]]:
        """
        Search the section FTS5 index for sections matching the query.

        Returns at most max_results results sorted by descending BM25 relevance.
        Each result has keys: section_id (int), title (str), start_page (int),
        end_page (int), score (float >= 0).

        Returns [] when fts_available is False or no matches found.

        Args:
            path: Path to PDF file (must match the value stored at index time)
            query: Search query (Porter stemming applied; FTS5 operators escaped)
            max_results: Maximum number of results to return
        """
        if not self.fts_available:
            return []
        if _contains_segmented(query):
            escaped = _escape_fts5_query_cjk(query)
            with self._connect() as conn:
                try:
                    self._build_temp_section_fts(conn, path, cjk=True)
                    rows = conn.execute(
                        "SELECT section_id, title, start_page, end_page,"
                        " title_source, -bm25(doc_sec_fts)"
                        " FROM doc_sec_fts"
                        " WHERE doc_sec_fts MATCH ?"
                        " ORDER BY bm25(doc_sec_fts)"
                        " LIMIT ?",
                        (escaped, max_results),
                    ).fetchall()
                except sqlite3.OperationalError:
                    return []
                # Restore original (unsplit) titles from the porter section
                # table for clean display — unchanged from prior behavior.
                orig = conn.execute(
                    "SELECT section_id, COALESCE(orig_title, title)"
                    " FROM pdf_section_fts"
                    " WHERE file_path = ?",
                    (path,),
                ).fetchall()
                title_by_id = {int(s): t for s, t in orig}
            return [
                {
                    "section_id": int(sid),
                    "title": title_by_id.get(int(sid), title),
                    "start_page": int(sp),
                    "end_page": int(ep),
                    "title_source": title_source,
                    "score": float(score),
                }
                for sid, title, sp, ep, title_source, score in rows
            ]
        if self.fts_language == "de":
            escaped = _escape_fts5_query_de(query)
            sql = (
                "SELECT section_id, title, start_page, end_page,"
                " title_source, -bm25(doc_sec_fts)"
                " FROM doc_sec_fts"
                " WHERE doc_sec_fts MATCH ?"
                " ORDER BY bm25(doc_sec_fts)"
                " LIMIT ?"
            )
            with self._connect() as conn:
                try:
                    self._build_temp_section_fts(conn, path, cjk=False, de=True)
                    rows = conn.execute(sql, (escaped, max_results)).fetchall()
                    if not rows:
                        # Mirror the default section path's OR retry.
                        alt = _fts5_or_fallback_de(query)
                        if alt is not None:
                            rows = conn.execute(sql, (alt, max_results)).fetchall()
                except sqlite3.OperationalError:
                    return []
                # Restore original (unstemmed) titles from the porter
                # section table for clean display, same as the CJK path.
                orig = conn.execute(
                    "SELECT section_id, COALESCE(orig_title, title)"
                    " FROM pdf_section_fts"
                    " WHERE file_path = ?",
                    (path,),
                ).fetchall()
                title_by_id = {int(s): t for s, t in orig}
            return [
                {
                    "section_id": int(sid),
                    "title": title_by_id.get(int(sid), title),
                    "start_page": int(sp),
                    "end_page": int(ep),
                    "title_source": title_source,
                    "score": float(score),
                }
                for sid, title, sp, ep, title_source, score in rows
            ]
        escaped = _escape_fts5_query(query)
        with self._connect() as conn:
            try:
                self._build_temp_section_fts(conn, path, cjk=False)
                sql = (
                    "SELECT section_id, COALESCE(orig_title, title),"
                    " start_page, end_page, title_source, -bm25(doc_sec_fts)"
                    " FROM doc_sec_fts"
                    " WHERE doc_sec_fts MATCH ?"
                    " ORDER BY bm25(doc_sec_fts)"
                    " LIMIT ?"
                )
                rows = conn.execute(sql, (escaped, max_results)).fetchall()
                if not rows:
                    alt = _fts5_or_fallback(query)
                    if alt is not None:
                        rows = conn.execute(sql, (alt, max_results)).fetchall()
            except sqlite3.OperationalError:
                return []
        return [
            {
                "section_id": int(sid),
                "title": title,
                "start_page": int(sp),
                "end_page": int(ep),
                "title_source": title_source,
                "score": float(score),
            }
            for sid, title, sp, ep, title_source, score in rows
        ]

    def get_section_fts_coverage(self, path: str) -> int:
        """
        Return the number of indexed sections for `path`. 0 means no index
        populated yet (or FTS5 unavailable).
        """
        if not self.fts_available:
            return 0
        with self._connect() as conn:
            try:
                row = conn.execute(
                    "SELECT COUNT(*) FROM pdf_section_fts WHERE file_path = ?",
                    (path,),
                ).fetchone()
            except sqlite3.OperationalError:
                return 0
        return int(row[0]) if row else 0

    def get_section_embeddings_coverage(self, path: str) -> int:
        """Return the number of cached, valid section embeddings for `path`."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT file_mtime FROM section_embeddings WHERE file_path = ?",
                (path,),
            ).fetchall()
        return sum(1 for (mtime,) in rows if self._is_cache_valid(path, mtime))
