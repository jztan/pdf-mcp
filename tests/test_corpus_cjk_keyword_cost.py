"""Cost of a CJK keyword query in the per-document corpus arm.

A CJK (or Indic) query cannot use the corpus-wide porter index, so the
corpus keyword arm searches each document against a temp index rebuilt from
its page text. On a 3,010-page English corpus that rebuild was the whole
multi-second tail of corpus search, paid even when no document could match,
and paid twice in keyword mode by an OR retry that does nothing for these
queries. These tests pin the two exact shortcuts: a document with no
segmented character is skipped without a rebuild, and the retry does not
run when it would repeat the same search. Results must not change.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from pdf_mcp import _core
from pdf_mcp.cache import PDFCache
from pdf_mcp.tools import corpus_tools

ENGLISH = "The committee reviewed the annual schedule and adjourned early."
JAPANESE = "ブルーベリー ファーム では 生産者 の 誇り を 伝える。"


def _pdf(tmp_path: Path, name: str) -> str:
    doc = pymupdf.open()
    doc.new_page()
    p = tmp_path / name
    doc.save(p)
    doc.close()
    return str(p)


def _save(cache: PDFCache, path: str, pages: list[str]) -> None:
    for i, text in enumerate(pages):
        cache.save_page_text(path, i, text)


@pytest.fixture
def fts_cache(isolated_server):
    cache, _ = isolated_server
    if not cache.fts_available:
        pytest.skip("FTS5 not available in this SQLite build")
    return cache


class _Spy:
    """Count calls to ``obj.attr`` while delegating to the original."""

    def __init__(self, monkeypatch, obj, attr):
        self.calls = 0
        orig = getattr(obj, attr)

        def wrapped(*args, **kwargs):
            self.calls += 1
            return orig(*args, **kwargs)

        monkeypatch.setattr(obj, attr, wrapped)


class TestSearchFtsSkipsDocumentsWithoutSegmentedText:
    def test_english_document_returns_nothing_without_a_rebuild(
        self, fts_cache, tmp_path, monkeypatch
    ):
        path = _pdf(tmp_path, "english.pdf")
        _save(fts_cache, path, [ENGLISH, ENGLISH * 3])
        build = _Spy(monkeypatch, fts_cache, "_build_temp_page_fts")

        assert fts_cache.search_fts(path, "生産者 誇り", 10, 200) == []
        assert build.calls == 0

    def test_document_with_one_japanese_page_is_still_searched(
        self, fts_cache, tmp_path
    ):
        path = _pdf(tmp_path, "mixed.pdf")
        _save(fts_cache, path, [ENGLISH, JAPANESE, ENGLISH])

        hits = fts_cache.search_fts(path, "生産者 誇り", 10, 200)

        assert [h["page"] for h in hits] == [2]

    def test_mixed_script_query_still_needs_the_segmented_page(
        self, fts_cache, tmp_path
    ):
        """A Latin term next to a CJK term: the AND still requires the CJK
        phrase, so an English-only document cannot match it either."""
        jp = _pdf(tmp_path, "jp.pdf")
        en = _pdf(tmp_path, "en.pdf")
        _save(fts_cache, jp, [ENGLISH, JAPANESE + " committee"])
        _save(fts_cache, en, [ENGLISH])

        assert [
            h["page"] for h in fts_cache.search_fts(jp, "誇り committee", 10, 200)
        ] == [2]
        assert fts_cache.search_fts(en, "誇り committee", 10, 200) == []

    def test_scores_are_unchanged_for_a_searched_document(
        self, fts_cache, tmp_path, monkeypatch
    ):
        """The skip is per document, never per page: a page dropped from the
        temp index would move doc-local BM25 for the pages that stay."""
        path = _pdf(tmp_path, "scores.pdf")
        _save(
            fts_cache,
            path,
            [ENGLISH, JAPANESE, ENGLISH * 4, JAPANESE + " " + JAPANESE, ENGLISH],
        )
        got = fts_cache.search_fts(path, "生産者 誇り", 10, 200)

        monkeypatch.setattr(PDFCache, "_doc_has_segmented_text", lambda *a: True)
        forced = fts_cache.search_fts(path, "生産者 誇り", 10, 200)

        assert got == forced and len(got) == 2


class TestCorpusRankingsDoNotRepeatAnIdenticalRetry:
    def test_cjk_query_in_keyword_mode_searches_each_document_once(
        self, fts_cache, tmp_path, monkeypatch
    ):
        files = [_pdf(tmp_path, f"d{i}.pdf") for i in range(3)]
        for f in files:
            _save(fts_cache, f, [ENGLISH])
        search = _Spy(monkeypatch, _core.cache, "search_fts")

        rank_lists, counts, payload = corpus_tools._corpus_keyword_rankings(
            files, "四十八願 議論 本願", 10, 200, allow_or_fallback=True
        )

        assert (rank_lists, counts, payload) == ([], {}, {})
        assert search.calls == len(files)

    def test_python_fallback_searches_each_document_once(
        self, fts_cache, tmp_path, monkeypatch
    ):
        """Without FTS5 the per-document Python search has no OR mode, so
        the retry would repeat it exactly."""
        files = [_pdf(tmp_path, f"p{i}.pdf") for i in range(3)]
        for f in files:
            _save(fts_cache, f, [ENGLISH])
            fts_cache.save_metadata(f, page_count=1, metadata={}, toc=[])
        monkeypatch.setattr(fts_cache, "fts_available", False)
        hits = _Spy(monkeypatch, corpus_tools, "_corpus_python_keyword_hits")

        corpus_tools._corpus_keyword_rankings(
            files, "glacier calving", 10, 200, allow_or_fallback=True
        )

        assert hits.calls == len(files)

    def test_latin_query_still_retries_relaxed(self, fts_cache, tmp_path, monkeypatch):
        files = [_pdf(tmp_path, f"l{i}.pdf") for i in range(2)]
        _save(fts_cache, files[0], ["Glacier fronts were measured."])
        _save(fts_cache, files[1], ["Calving season notes."])
        search = _Spy(monkeypatch, _core.cache, "search_fts")

        rank_lists, _counts, _payload = corpus_tools._corpus_keyword_rankings(
            files, "glacier calving season", 10, 200, allow_or_fallback=True
        )

        assert search.calls == 2 * len(files)
        assert len(rank_lists) == 2
