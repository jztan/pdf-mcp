# tests/test_server.py
"""Tests for MCP server tools."""

import base64
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pymupdf
import pytest

from unittest.mock import patch, Mock

import httpx

import pdf_mcp.server as server
from pdf_mcp import _core
from pdf_mcp._core import _resolve_path
from pdf_mcp.tools._render import _bbox_to_clip
from pdf_mcp.tools._search_common import _python_search
from pdf_mcp.tools.search import _rrf_fuse
from pdf_mcp.server import (
    pdf_info,
    pdf_read_pages,
    pdf_read_all,
    pdf_search,
    pdf_get_toc,
    pdf_corpus_warm,
    pdf_corpus_overview,
    pdf_corpus_search,
    pdf_cache_stats,
    pdf_cache_clear,
    pdf_render_pages,
)
from pdf_mcp.url_fetcher import URLFetcher
from pdf_mcp.parallel import PageError
from tests.tmpfiles import unlink_quietly


class TestURLDownloadCacheWiring:
    """The server wires URL downloads under the main cache root."""

    def test_url_downloads_live_under_cache_root(self):
        """url_fetcher.cache_dir is cache.cache_dir/downloads, so it tracks
        PDF_MCP_CACHE_DIR like every other cache artifact (issue #15)."""
        from pdf_mcp import _core as core_module

        assert (
            core_module.url_fetcher.cache_dir
            == core_module.cache.cache_dir / "downloads"
        )


class TestRrfFuse:
    """Unit tests for _rrf_fuse() — pure RRF math, no PDF required."""

    def test_scores_both_lists(self):
        """Page in both lists accumulates both RRF terms."""
        # page 5: kw_rank=1 → 1/61; sem_rank=2 → 1/62
        # page 10: kw_rank=2 → 1/62; sem_rank=1 → 1/61
        # Both equal → tie broken by ascending page: [5, 10]
        result = _rrf_fuse([5, 10], [10, 5], max_results=10)
        scores = dict(result)
        assert abs(scores[5] - (1 / 61 + 1 / 62)) < 1e-6
        assert abs(scores[10] - (1 / 62 + 1 / 61)) < 1e-6
        pages = [p for p, _ in result]
        assert pages == [5, 10]  # tie broken by ascending page

    def test_keyword_only_page(self):
        """Page in keyword list only gets 1/(60+rank), semantic term = 0."""
        result = _rrf_fuse([3], [], max_results=10)
        assert len(result) == 1
        page, score = result[0]
        assert page == 3
        assert abs(score - 1 / 61) < 1e-6

    def test_semantic_only_page(self):
        """Page in semantic list only gets 1/(60+rank), keyword term = 0."""
        result = _rrf_fuse([], [7], max_results=10)
        assert len(result) == 1
        page, score = result[0]
        assert page == 7
        assert abs(score - 1 / 61) < 1e-6

    def test_tie_breaking_ascending_page(self):
        """Equal RRF scores (both rank 1 in different lists) → ascending page wins."""
        result = _rrf_fuse([20], [5], max_results=10)
        pages = [p for p, _ in result]
        assert pages == [5, 20]

    def test_max_results_honored(self):
        """Result truncated to max_results even with many candidates."""
        result = _rrf_fuse(list(range(20)), list(range(20, 40)), max_results=5)
        assert len(result) == 5

    def test_sorted_descending_score(self):
        """Pages that appear in both lists rank above pages in only one."""
        # Pages 1,2,3 appear in both lists — higher RRF score
        # Pages 4,5,6 appear only in keyword list — lower RRF score
        result = _rrf_fuse([1, 2, 3, 4, 5, 6], [1, 2, 3], max_results=10)
        scores = [s for _, s in result]
        assert scores == sorted(scores, reverse=True)
        # First 3 results should be pages 1, 2, 3
        top_pages = [p for p, _ in result[:3]]
        assert set(top_pages) == {1, 2, 3}


class TestPdfSearchModes:
    """Tests for pdf_search mode parameter routing."""

    # ── helpers ─────────────────────────────────────────────────────────

    def _make_encode(self, dim: int = 384):
        """
        Return (encode, encode_query) mocks with deterministic vectors.
        Page i gets a unit vector at dimension (i % dim).
        Query gets a unit vector at dimension 0 → page 0 scores highest.
        """

        def encode(texts, model_name="BAAI/bge-small-en-v1.5"):
            result = np.zeros((len(texts), dim), dtype=np.float32)
            for i in range(len(texts)):
                result[i, i % dim] = 1.0
            return result

        def encode_query(text, model_name="BAAI/bge-small-en-v1.5"):
            v = np.zeros(dim, dtype=np.float32)
            v[0] = 1.0
            return v

        return encode, encode_query

    # ── mode validation ──────────────────────────────────────────────────

    def test_invalid_mode_returns_error(self, sample_pdf, isolated_server):
        """Unknown mode string returns error dict before opening the PDF."""
        result = pdf_search(sample_pdf, "page", mode="fuzzy")

        assert "error" in result
        assert "fuzzy" in result["error"]
        assert "auto" in result["error"]
        assert "keyword" in result["error"]
        assert "semantic" in result["error"]

    def test_invalid_mode_includes_query(self, sample_pdf, isolated_server):
        """Error response includes the original query for context."""
        result = pdf_search(sample_pdf, "hello", mode="bad")
        assert result.get("query") == "hello"

    # ── mode="keyword" ───────────────────────────────────────────────────

    def test_keyword_mode_returns_search_mode_keyword(
        self, sample_pdf, isolated_server
    ):
        """mode='keyword' always returns search_mode='keyword'."""
        result = pdf_search(sample_pdf, "page", mode="keyword")

        assert result.get("search_mode") == "keyword"

    def test_keyword_mode_has_total_matches(self, sample_pdf, isolated_server):
        """mode='keyword' response includes total_matches and page_match_counts."""
        result = pdf_search(sample_pdf, "page", mode="keyword")

        assert "total_matches" in result
        assert "page_match_counts" in result

    def test_keyword_mode_ignores_fastembed(self, sample_pdf, isolated_server):
        """mode='keyword' never calls embedder even when fastembed is installed."""
        with patch("pdf_mcp.embedder.encode") as mock_encode:
            pdf_search(sample_pdf, "page", mode="keyword")
            mock_encode.assert_not_called()

    # ── mode="semantic", no fastembed ────────────────────────────────────

    def test_semantic_mode_no_fastembed_returns_error(
        self, sample_pdf, isolated_server
    ):
        """mode='semantic' without fastembed returns error + install_hint."""
        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ImportError("fastembed not installed"),
        ):
            result = pdf_search(sample_pdf, "query", mode="semantic")

        assert "error" in result
        assert "install_hint" in result

    def test_semantic_mode_no_fastembed_check_before_path(
        self, isolated_server, tmp_path
    ):
        """mode='semantic' fastembed check happens before path resolution."""
        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ImportError("fastembed not installed"),
        ):
            # Non-existent path — should still return error, not FileNotFoundError
            result = pdf_search("/nonexistent/file.pdf", "query", mode="semantic")

        assert "error" in result
        assert "install_hint" in result

    # ── mode="semantic", fastembed available ─────────────────────────────

    def test_semantic_mode_returns_search_mode_semantic(
        self, sample_pdf, isolated_server
    ):
        """mode='semantic' with fastembed returns search_mode='semantic'."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "test", mode="semantic")

        assert result.get("search_mode") == "semantic"

    def test_semantic_mode_includes_count_fields(self, sample_pdf, isolated_server):
        """mode='semantic' response includes total_matches matching len(matches)."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "test", mode="semantic")

        assert "total_matches" in result
        assert "page_match_counts" in result
        assert result["total_matches"] == len(result["matches"])

    def test_semantic_mode_low_confidence_flagged_when_score_below_threshold(
        self, sample_pdf, isolated_server
    ):
        """Each semantic match carries low_confidence; response carries the
        threshold and a roll-up flag. With a deterministic encode that yields
        cosine ~0 we expect all_results_low_confidence=True."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "unrelated", mode="semantic")

        assert "confidence_threshold" in result
        assert "all_results_low_confidence" in result
        for m in result["matches"]:
            assert "low_confidence" in m
            assert isinstance(m["low_confidence"], bool)
            assert m["low_confidence"] is (m["score"] < result["confidence_threshold"])

    def test_hybrid_mode_low_confidence_flag(self, sample_pdf, isolated_server):
        """Hybrid match without keyword hit and with semantic cosine below
        the threshold is flagged low_confidence; pages with keyword hits
        are not flagged (literal terms appear)."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            # "page" appears literally in the corpus → keyword hits → confident
            kw_result = pdf_search(sample_pdf, "page", mode="auto")
            # Unrelated query → no keyword hits and tiny cosine scores
            none_result = pdf_search(sample_pdf, "unrelated", mode="auto")

        for m in kw_result["matches"]:
            assert "low_confidence" in m
            assert "semantic_score" in m
        # The "unrelated" query should have at least one low-confidence match
        # and the top-level rollup should reflect that
        assert "all_results_low_confidence" in none_result
        assert any(m["low_confidence"] for m in none_result["matches"])
        # Returned, not dropped — agent decides what to do
        assert len(none_result["matches"]) > 0

    def _make_unrelated_encode(self, dim: int = 384):
        """Every page unit is orthogonal to the query, so every cosine is 0."""

        def encode(texts, model_name="BAAI/bge-small-en-v1.5"):
            result = np.zeros((len(texts), dim), dtype=np.float32)
            for i in range(len(texts)):
                result[i, i % (dim - 1)] = 1.0
            return result

        def encode_query(text, model_name="BAAI/bge-small-en-v1.5"):
            v = np.zeros(dim, dtype=np.float32)
            v[dim - 1] = 1.0
            return v

        return encode, encode_query

    def test_hybrid_partial_keyword_hits_do_not_count_as_confident(
        self, sample_pdf, isolated_server
    ):
        """Pages found only by the any-term keyword retry hold some query
        terms, not all, so they must not make a low-cosine hit confident
        (issue #101). Corpus search already leaves them out."""
        encode, encode_query = self._make_unrelated_encode()
        query = "content zebra xylophone"  # only "content" is in the PDF

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            kw = pdf_search(sample_pdf, query, mode="keyword")
            result = pdf_search(sample_pdf, query, mode="auto")

        assert kw["keyword_match"] == "partial"  # premise: the OR retry fired
        assert result["search_mode"] == "hybrid"
        assert result["matches"]
        assert all(m["low_confidence"] for m in result["matches"])
        assert result["all_results_low_confidence"] is True

    def test_hybrid_full_keyword_hits_stay_confident(self, sample_pdf, isolated_server):
        """A page holding every query term is confident even at cosine 0."""
        encode, encode_query = self._make_unrelated_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            kw = pdf_search(sample_pdf, "sample text", mode="keyword")
            result = pdf_search(sample_pdf, "sample text", mode="auto")

        assert kw["keyword_match"] == "full"
        kw_pages = {m["page"] for m in kw["matches"]}
        hits = [m for m in result["matches"] if m["page"] in kw_pages]
        assert hits
        assert not any(m["low_confidence"] for m in hits)
        assert result["all_results_low_confidence"] is False

    def test_confidence_threshold_is_calibrated_for_bge_small(
        self, sample_pdf, isolated_server
    ):
        """0.65 is the measured bge-small floor (issue #101): below every
        answerable top hit in corpus search, at most 1% single-document."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            sem = pdf_search(sample_pdf, "unrelated", mode="semantic")
            hyb = pdf_search(sample_pdf, "unrelated", mode="auto")

        assert sem["confidence_threshold"] == 0.65
        assert hyb["confidence_threshold"] == 0.65

    def test_semantic_mode_matches_shape(self, sample_pdf, isolated_server):
        """mode='semantic' matches have page, excerpt, score, position."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "test", mode="semantic")

        assert "matches" in result
        assert len(result["matches"]) > 0
        for m in result["matches"]:
            assert "page" in m
            assert "excerpt" in m
            assert "score" in m
            assert "position" in m
            assert m["position"] == 0

    def test_semantic_mode_excerpt_uses_context_chars(
        self, sample_pdf, isolated_server
    ):
        """mode='semantic' excerpt is first context_chars chars of page text."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result_50 = pdf_search(
                sample_pdf, "test", mode="semantic", context_chars=50
            )
            result_200 = pdf_search(
                sample_pdf, "test", mode="semantic", context_chars=200
            )

        # Shorter context produces shorter excerpts
        lens_50 = [len(m["excerpt"]) for m in result_50["matches"]]
        lens_200 = [len(m["excerpt"]) for m in result_200["matches"]]
        assert max(lens_50) <= max(lens_200)

    def test_semantic_mode_returns_inline_error_on_encode_failure(
        self, sample_pdf, isolated_server
    ):
        """mode='semantic' has no keyword fallback (unlike 'auto'), so a
        remote backend dying mid-session (PR #47 review item 4) must
        surface as an inline {"error": ...}, not an uncaught
        RemoteEmbeddingError."""
        from pdf_mcp.remote_embedder import RemoteEmbeddingError

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch(
                "pdf_mcp.embedder.encode",
                side_effect=RemoteEmbeddingError("endpoint unreachable"),
            ),
        ):
            result = pdf_search(sample_pdf, "test", mode="semantic")

        assert "error" in result
        assert "endpoint unreachable" in result["error"]
        assert result.get("query") == "test"

    def test_semantic_mode_returns_inline_error_on_encode_query_failure(
        self, sample_pdf, isolated_server
    ):
        """Same as above, but the failure happens in encode_query() after
        page embeddings are already cached."""
        from pdf_mcp.remote_embedder import RemoteEmbeddingError

        encode, _ = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch(
                "pdf_mcp.embedder.encode_query",
                side_effect=RemoteEmbeddingError("endpoint unreachable"),
            ),
        ):
            result = pdf_search(sample_pdf, "test", mode="semantic")

        assert "error" in result
        assert "endpoint unreachable" in result["error"]

    # ── mode="auto" hybrid ───────────────────────────────────────────────

    def test_auto_mode_no_fastembed_returns_keyword(self, sample_pdf, isolated_server):
        """mode='auto' without fastembed falls back to search_mode='keyword'."""
        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ImportError("fastembed not installed"),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert result.get("search_mode") == "keyword"
        assert "total_matches" in result
        assert "page_match_counts" in result

    def test_auto_mode_falls_back_on_encode_failure(self, sample_pdf, isolated_server):
        """mode='auto' degrades to keyword when embedder.encode() raises
        (model load failure, network outage, etc.)."""
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch(
                "pdf_mcp.embedder.encode",
                side_effect=ValueError("Could not load model BAAI/bge-small-en-v1.5"),
            ),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert result.get("search_mode") == "keyword"
        assert result.get("semantic_unavailable") is True
        assert "semantic_unavailable_reason" in result
        assert "Could not load model" in result["semantic_unavailable_reason"]

    def test_auto_mode_falls_back_on_encode_query_failure(
        self, sample_pdf, isolated_server
    ):
        """mode='auto' degrades to keyword when encode_query() raises after
        page embeddings are already cached."""
        encode, _ = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch(
                "pdf_mcp.embedder.encode_query",
                side_effect=ValueError("Could not load model"),
            ),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert result.get("search_mode") == "keyword"
        assert result.get("semantic_unavailable") is True

    def test_auto_mode_no_fastembed_sets_unavailable_flag(
        self, sample_pdf, isolated_server
    ):
        """ImportError fallback (fastembed missing) sets semantic_unavailable
        with an actionable install hint, matching pdf_corpus_search. Silent
        keyword degradation hid that the default install runs without the
        semantic arm every benchmark validates."""
        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ImportError(
                "pdf_search semantic mode requires the 'fastembed' package. "
                "It ships with the default install; restore it with: "
                "pip install fastembed"
            ),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert result.get("search_mode") == "keyword"
        assert result.get("semantic_unavailable") is True
        assert "fastembed" in result["semantic_unavailable_reason"]

    def test_auto_mode_with_fastembed_returns_hybrid(self, sample_pdf, isolated_server):
        """mode='auto' with fastembed available returns search_mode='hybrid'."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert result.get("search_mode") == "hybrid"

    def test_hybrid_total_matches_equals_len_matches(self, sample_pdf, isolated_server):
        """Hybrid mode: total_matches equals len(matches) after RRF fusion."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert "total_matches" in result
        assert "page_match_counts" in result
        assert result["total_matches"] == len(result["matches"])

    def test_hybrid_max_results_honored(self, sample_pdf, isolated_server):
        """Hybrid mode returns at most max_results matches."""
        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto", max_results=2)

        assert len(result["matches"]) <= 2

    def test_hybrid_semantic_only_pages_appear(self, isolated_server, tmp_path):
        """Pages with no keyword match but high semantic score appear in results."""
        import pymupdf as _pymupdf

        # Page 1: has keyword "banana"; page 2: unrelated text, wins semantically
        pdf_path = str(tmp_path / "hybrid_test.pdf")
        doc = _pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 50), "banana is a yellow fruit")
        p2 = doc.new_page()
        p2.insert_text((50, 50), "unrelated filler text here for page two content")
        doc.save(pdf_path)
        doc.close()

        dim = 384

        def encode(texts, model_name="BAAI/bge-small-en-v1.5"):
            # Page 0 (banana page): unit vec at dim 1
            # Page 1 (filler page): unit vec at dim 0
            result = np.zeros((len(texts), dim), dtype=np.float32)
            result[0, 1] = 1.0
            if len(texts) > 1:
                result[1, 0] = 1.0
            return result

        def encode_query(text, model_name="BAAI/bge-small-en-v1.5"):
            # Query matches dim 0 → page 1 (filler) wins semantically
            v = np.zeros(dim, dtype=np.float32)
            v[0] = 1.0
            return v

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(pdf_path, "banana", mode="auto", max_results=5)

        assert result["search_mode"] == "hybrid"
        pages_returned = {m["page"] for m in result["matches"]}
        # Page 2 (1-indexed) should appear even though it has no "banana" keyword
        assert 2 in pages_returned

    def test_hybrid_excerpt_source(self, isolated_server, tmp_path):
        """Keyword-hit pages use FTS snippet; semantic-only pages use truncated text."""
        import pymupdf as _pymupdf

        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        # Page 1 has keyword; page 2 is semantic-only
        pdf_path = str(tmp_path / "excerpt_test.pdf")
        keyword_text = "the quick brown fox jumps over the lazy dog"
        filler_text = "unrelated content fills this second page entirely"
        doc = _pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 50), keyword_text)
        p2 = doc.new_page()
        p2.insert_text((50, 50), filler_text)
        doc.save(pdf_path)
        doc.close()

        dim = 384

        def encode(texts, model_name="BAAI/bge-small-en-v1.5"):
            result = np.zeros((len(texts), dim), dtype=np.float32)
            result[0, 1] = 1.0  # page 0: dim 1
            if len(texts) > 1:
                result[1, 0] = 1.0  # page 1: dim 0 → wins query
            return result

        def encode_query(text, model_name="BAAI/bge-small-en-v1.5"):
            v = np.zeros(dim, dtype=np.float32)
            v[0] = 1.0
            return v

        # Pre-populate FTS index
        pdf_read_pages(pdf_path, "1-2")

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(pdf_path, "fox", mode="auto", max_results=5)

        assert result["search_mode"] == "hybrid"
        by_page = {m["page"]: m for m in result["matches"]}

        # Page 1 (keyword hit) — FTS snippet should contain the matched word
        assert 1 in by_page, "Page 1 (keyword hit) must appear in hybrid results"
        assert "fox" in by_page[1]["excerpt"].lower()

        # Page 2 (semantic only) — excerpt is raw page text prefix, not FTS snippet
        assert 2 in by_page, "Page 2 (semantic-only) must appear in hybrid results"
        assert by_page[2]["excerpt"].startswith(filler_text[:20])

    def test_hybrid_embedding_cache_used_on_second_call(
        self, sample_pdf, isolated_server
    ):
        """Second hybrid call hits embedding cache (encode not called again)."""
        encode, encode_query = self._make_encode()
        encode_mock = Mock(side_effect=encode)

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode_mock),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            pdf_search(sample_pdf, "page", mode="auto")  # first call — encodes
            call_count_after_first = encode_mock.call_count

            pdf_search(sample_pdf, "content", mode="auto")  # second call — cache hit
            call_count_after_second = encode_mock.call_count

        # encode() for page texts should not be called again on second query
        assert call_count_after_second == call_count_after_first

    def test_default_mode_is_auto(self, sample_pdf, isolated_server):
        """Calling pdf_search without mode defaults to 'auto' behaviour."""
        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ImportError("no fastembed"),
        ):
            result = pdf_search(sample_pdf, "page")

        # auto + no fastembed → keyword
        assert result.get("search_mode") == "keyword"

    def test_total_matches_equals_len_matches_property(
        self, sample_pdf, isolated_server
    ):
        """Property: total_matches == len(matches) across every mode and
        every query, including multi-word tokenised queries that the
        1.12.0 LLM evaluation surfaced as the schema regression.

        This is the codified-in-CI version of the cross-mode matrix in
        the evaluation reports. If a future change reintroduces a
        meaning-mismatch on total_matches, this test fails the build.
        """
        encode, encode_query = self._make_encode()
        queries = [
            "page",
            "pgvector latency",
            "this string definitely does not appear",
            "xyznonexistent",
        ]
        modes = ["keyword", "semantic", "auto"]

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            for mode in modes:
                for query in queries:
                    result = pdf_search(sample_pdf, query, mode=mode)
                    assert (
                        "matches" in result
                    ), f"mode={mode} query={query!r}: missing matches"
                    assert (
                        "total_matches" in result
                    ), f"mode={mode} query={query!r}: missing total_matches"
                    assert result["total_matches"] == len(result["matches"]), (
                        f"mode={mode} query={query!r}: "
                        f"total_matches={result['total_matches']} vs "
                        f"len(matches)={len(result['matches'])}"
                    )

    # ── hidden-text flag on keyword / auto hits ──────────────────────────

    def test_keyword_hidden_hit_is_flagged(self, pdf_with_hidden_text, isolated_server):
        result = pdf_search(pdf_with_hidden_text, "zebra", mode="keyword")
        assert result["matches"], "expected a keyword hit on the hidden token"
        hit = next(m for m in result["matches"] if m["page"] == 1)
        assert hit["hidden_text"] is True
        assert result["hidden_text_detected"] is True

    def test_keyword_clean_hit_not_flagged(self, pdf_with_hidden_text, isolated_server):
        result = pdf_search(pdf_with_hidden_text, "omega", mode="keyword")
        hit = next(m for m in result["matches"] if m["page"] == 2)
        assert hit["hidden_text"] is False
        assert result["hidden_text_detected"] is False

    def test_keyword_empty_result_parity(self, pdf_with_hidden_text, isolated_server):
        result = pdf_search(pdf_with_hidden_text, "nosuchtoken", mode="keyword")
        assert result["matches"] == []
        assert result["hidden_text_detected"] is False

    def test_auto_no_fastembed_carries_hidden_flag(
        self, pdf_with_hidden_text, isolated_server
    ):
        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ImportError("fastembed not installed"),
        ):
            result = pdf_search(pdf_with_hidden_text, "zebra", mode="auto")
        assert result["search_mode"] == "keyword"
        assert all("hidden_text" in m for m in result["matches"])
        assert result["hidden_text_detected"] is True

    def test_hybrid_hidden_hit_is_flagged(self, pdf_with_hidden_text, isolated_server):
        encode, encode_query = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(pdf_with_hidden_text, "zebra", mode="auto")
        assert result["search_mode"] == "hybrid"
        assert all("hidden_text" in m for m in result["matches"])
        hit = next(m for m in result["matches"] if m["page"] == 1)
        assert hit["hidden_text"] is True
        assert result["hidden_text_detected"] is True

    def test_semantic_hidden_hit_is_flagged(
        self, pdf_with_hidden_text, isolated_server
    ):
        encode, encode_query = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(pdf_with_hidden_text, "zebra", mode="semantic")
        assert all("hidden_text" in m for m in result["matches"])
        assert any(m["page"] == 1 and m["hidden_text"] for m in result["matches"])
        assert result["hidden_text_detected"] is True

    def test_semantic_empty_embeddings_parity(self, isolated_server, tmp_path):
        # A blank page yields no extractable text -> no embeddings -> the
        # semantic `if not cached_embeddings` early return. It must still
        # carry hidden_text_detected for response-shape parity.
        path = str(tmp_path / "blank.pdf")
        doc = pymupdf.open()
        doc.new_page()
        doc.save(path)
        doc.close()
        encode, encode_query = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(path, "anything", mode="semantic")
        assert result["matches"] == []
        assert result["hidden_text_detected"] is False


class TestPdfInfo:
    """Tests for pdf_info tool."""

    def test_pdf_info_basic(self, sample_pdf, isolated_server):
        """Valid PDF returns expected fields."""
        result = pdf_info(sample_pdf)

        assert result["page_count"] == 5
        assert result["from_cache"] is False
        assert "metadata" in result
        assert "toc" in result
        assert "toc_entry_count" in result
        assert "file_size_bytes" in result
        assert "file_size_mb" in result
        assert "estimated_tokens" in result
        assert "content_warning" in result

    def test_pdf_info_cached(self, sample_pdf, isolated_server):
        """Second call returns from_cache=True."""
        result1 = pdf_info(sample_pdf)
        assert result1["from_cache"] is False

        result2 = pdf_info(sample_pdf)
        assert result2["from_cache"] is True
        assert result2["page_count"] == result1["page_count"]

    def test_invalid_path_returns_inline_error(self, isolated_server):
        """Invalid path returns inline error dict (no raise)."""
        result = pdf_info("/nonexistent/path.pdf")
        assert "error" in result
        assert "PDF file not found" in result["error"]
        assert "hint" in result

    def test_pdf_info_metadata_fields(self, sample_pdf, isolated_server):
        """All metadata fields present."""
        result = pdf_info(sample_pdf)

        metadata = result["metadata"]
        assert isinstance(metadata, dict)
        # PyMuPDF metadata keys
        assert "title" in metadata or metadata == {}

    def test_pdf_info_estimated_tokens(self, sample_pdf, isolated_server):
        """Token estimation is reasonable."""
        result = pdf_info(sample_pdf)

        # 5 pages * 800 tokens/page estimate
        assert result["estimated_tokens"] == 5 * 800

    def test_pdf_info_with_toc(self, sample_pdf_with_toc, isolated_server):
        """PDF with bookmarks returns toc inline when within limit."""
        result = pdf_info(sample_pdf_with_toc)

        assert result["toc_entry_count"] == 3
        assert len(result["toc"]) == 3
        assert result["toc"][0]["title"] == "Chapter 1"
        assert "toc_truncated" not in result

    def test_pdf_info_with_toc_entry_count(self, sample_pdf_with_toc, isolated_server):
        """Small TOC includes toc_entry_count."""
        result = pdf_info(sample_pdf_with_toc)

        assert result["toc_entry_count"] == 3
        assert "toc" in result
        assert "toc_truncated" not in result

    def test_pdf_info_large_toc_truncated(
        self, sample_pdf_with_large_toc, isolated_server
    ):
        """TOC with >50 entries is omitted; toc_truncated and toc_entry_count set."""
        result = pdf_info(sample_pdf_with_large_toc)

        assert result["toc_entry_count"] == 60
        assert result["toc_truncated"] is True
        assert "toc" not in result

    def test_pdf_info_large_toc_truncated_cached(
        self, sample_pdf_with_large_toc, isolated_server
    ):
        """Truncation logic applies on cache-hit path too."""
        pdf_info(sample_pdf_with_large_toc)  # populate cache
        result = pdf_info(sample_pdf_with_large_toc)  # cache hit

        assert result["from_cache"] is True
        assert result["toc_entry_count"] == 60
        assert result["toc_truncated"] is True
        assert "toc" not in result

    def test_pdf_info_from_url(self, mock_url_to_pdf, isolated_server):
        """URL source works (mocked)."""
        result = pdf_info("https://example.com/test.pdf")

        assert result["page_count"] == 5
        assert "content_warning" in result


class TestPdfReadPages:
    """Tests for pdf_read_pages tool."""

    def test_read_pages_single(self, sample_pdf, isolated_server):
        """Single page '1' returns one page."""
        result = pdf_read_pages(sample_pdf, "1")

        assert len(result["pages"]) == 1
        assert result["pages"][0]["page"] == 1
        assert "page 1" in result["pages"][0]["text"].lower()
        assert result["cache_hits"] == 0
        assert result["cache_misses"] == 1

    def test_read_pages_range(self, sample_pdf, isolated_server):
        """Range '1-3' returns three pages."""
        result = pdf_read_pages(sample_pdf, "1-3")

        assert len(result["pages"]) == 3
        assert [p["page"] for p in result["pages"]] == [1, 2, 3]

    def test_read_pages_comma_list(self, sample_pdf, isolated_server):
        """List '1,3,5' returns specific pages."""
        result = pdf_read_pages(sample_pdf, "1,3,5")

        assert len(result["pages"]) == 3
        assert [p["page"] for p in result["pages"]] == [1, 3, 5]

    def test_read_pages_empty_result(self, sample_pdf, isolated_server):
        """Out of bounds pages returns error dict."""
        result = pdf_read_pages(sample_pdf, "100")

        assert "error" in result
        assert result["page_count"] == 5

    def test_read_pages_caching(self, sample_pdf, isolated_server):
        """Second call has cache_hits > 0."""
        pdf_read_pages(sample_pdf, "1-3")
        result = pdf_read_pages(sample_pdf, "1-3")

        assert result["cache_hits"] == 3
        assert result["cache_misses"] == 0

    def test_read_pages_total_chars(self, sample_pdf, isolated_server):
        """Character count is accurate."""
        result = pdf_read_pages(sample_pdf, "1")

        expected_chars = sum(p["chars"] for p in result["pages"])
        assert result["total_chars"] == expected_chars

    def test_read_pages_max_pages_limit_truncation(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """Requesting more pages than MAX_PAGES_LIMIT truncates to the limit."""
        from pdf_mcp.tools import read as read_tools
        from pdf_mcp.tools import render as render_tools

        monkeypatch.setattr(read_tools, "MAX_PAGES_LIMIT", 2)
        monkeypatch.setattr(render_tools, "MAX_PAGES_LIMIT", 2)
        result = pdf_read_pages(sample_pdf, "1-5")

        assert len(result["pages"]) == 2

    def test_read_pages_with_images(self, sample_pdf_with_images, isolated_server):
        """Pages with images surface an opaque image_id, never the disk path."""
        result = pdf_read_pages(sample_pdf_with_images, "1")
        page = result["pages"][0]
        assert page["image_count"] > 0
        img = page["images"][0]
        # Wire-format invariant: image_id is the basename, no absolute path
        # crosses the wire.
        assert "image_id" in img
        assert "path" not in img
        assert "/" not in img["image_id"] and "\\" not in img["image_id"]
        assert "data" not in img


class TestPdfReadAll:
    """Tests for pdf_read_all tool."""

    def test_read_all_small_pdf(self, sample_pdf, isolated_server):
        """Full document, truncated=False."""
        result = pdf_read_all(sample_pdf)

        assert result["page_count"] == 5
        assert result["total_pages"] == 5
        assert result["truncated"] is False
        assert "full_text" in result
        assert result["total_chars"] > 0

    def test_read_all_truncation(self, sample_pdf, isolated_server):
        """max_pages=2 truncates."""
        result = pdf_read_all(sample_pdf, max_pages=2)

        assert result["page_count"] == 2
        assert result["total_pages"] == 5
        assert result["truncated"] is True

    def test_read_all_content_joined(self, sample_pdf, isolated_server):
        """Pages joined with double newline."""
        result = pdf_read_all(sample_pdf, max_pages=2)

        # Should contain page separator
        assert "\n\n" in result["full_text"]

    def test_read_all_caching(self, sample_pdf, isolated_server):
        """Pages cached for subsequent calls."""
        pdf_read_all(sample_pdf)

        # Second call via pdf_read_pages should hit cache
        result = pdf_read_pages(sample_pdf, "1-5")
        assert result["cache_hits"] == 5

    def test_read_all_cache_hit_path(self, sample_pdf, isolated_server):
        """Second pdf_read_all call hits cached text path and returns correct data."""
        result1 = pdf_read_all(sample_pdf)
        result2 = pdf_read_all(sample_pdf)

        assert result2["page_count"] == 5
        assert "full_text" in result2
        assert result2["full_text"] == result1["full_text"]

    def test_invalid_path_returns_inline_error(self, isolated_server):
        """Invalid path returns inline error dict (no raise)."""
        result = pdf_read_all("/nonexistent/path.pdf")
        assert "error" in result
        assert "PDF file not found" in result["error"]
        assert "hint" in result

    def test_read_all_docstring_mentions_images(self):
        """pdf_read_all docstring directs users to pdf_read_pages for images."""
        assert "pdf_read_pages" in pdf_read_all.__doc__
        assert "image" in pdf_read_all.__doc__.lower()


class TestPdfSearch:
    """Tests for pdf_search tool."""

    def test_search_found(self, sample_pdf, isolated_server):
        """Returns matches with page, excerpt, position."""
        result = pdf_search(sample_pdf, "page 1")

        assert result["total_matches"] >= 1
        assert len(result["matches"]) >= 1

        match = result["matches"][0]
        assert "page" in match
        assert "excerpt" in match
        assert "position" in match

    def test_search_not_found(self, sample_pdf, isolated_server):
        """Keyword mode: no keyword match returns empty matches."""
        result = pdf_search(sample_pdf, "xyznonexistent", mode="keyword")

        assert result["total_matches"] == 0
        assert len(result["matches"]) == 0

    def test_search_case_insensitive(self, sample_pdf, isolated_server):
        """'PAGE' finds 'page'."""
        result = pdf_search(sample_pdf, "PAGE")

        assert result["total_matches"] >= 1

    def test_search_max_results(self, sample_pdf, isolated_server):
        """Respects limit."""
        result = pdf_search(sample_pdf, "page", max_results=2)

        assert len(result["matches"]) <= 2

    def test_search_multiple_pages(self, sample_pdf, isolated_server):
        """Finds across pages — use page_match_counts instead of pages_with_matches."""
        result = pdf_search(sample_pdf, "content")

        # "content" appears on all 5 pages
        assert len(result["page_match_counts"]) >= 2

    def test_search_context_chars(self, sample_pdf, isolated_server):
        """Custom context size works; score field present."""
        result_small = pdf_search(sample_pdf, "page", context_chars=20)
        result_large = pdf_search(sample_pdf, "page", context_chars=100)

        if result_small["matches"] and result_large["matches"]:
            assert len(result_large["matches"][0]["excerpt"]) >= len(
                result_small["matches"][0]["excerpt"]
            )
        if result_small["matches"]:
            assert "score" in result_small["matches"][0]


class TestPdfGetToc:
    """Tests for pdf_get_toc tool."""

    def test_get_toc_with_toc(self, sample_pdf_with_toc, isolated_server):
        """PDF with bookmarks returns toc."""
        result = pdf_get_toc(sample_pdf_with_toc)

        assert result["has_toc"] is True
        assert result["entry_count"] == 3
        assert len(result["toc"]) == 3

    def test_get_toc_no_toc(self, sample_pdf, isolated_server):
        """PDF without bookmarks returns empty."""
        result = pdf_get_toc(sample_pdf)

        assert result["has_toc"] is False
        assert result["entry_count"] == 0
        assert result["toc"] == []

    def test_get_toc_cached(self, sample_pdf_with_toc, isolated_server):
        """TOC cached after pdf_info populates metadata."""
        # pdf_get_toc reads from cache set by pdf_info
        pdf_info(sample_pdf_with_toc)  # Populates metadata cache including TOC

        result = pdf_get_toc(sample_pdf_with_toc)
        assert result["from_cache"] is True

    def test_get_toc_entry_structure(self, sample_pdf_with_toc, isolated_server):
        """Entries have level, title, page."""
        result = pdf_get_toc(sample_pdf_with_toc)

        entry = result["toc"][0]
        assert "level" in entry
        assert "title" in entry
        assert "page" in entry

    def test_get_toc_file_not_found(self, isolated_server):
        """Invalid path returns inline error dict (no raise)."""
        result = pdf_get_toc("/nonexistent/path.pdf")
        assert "error" in result
        assert "PDF file not found" in result["error"]
        assert "hint" in result


class TestPdfCacheStats:
    """Tests for pdf_cache_stats tool."""

    def test_cache_stats_empty(self, isolated_server):
        """Fresh cache returns zeros."""
        result = pdf_cache_stats()

        assert result["total_files"] == 0
        assert result["total_pages"] == 0

    def test_cache_stats_after_operations(self, sample_pdf, isolated_server):
        """Non-zero after reading."""
        pdf_info(sample_pdf)
        pdf_read_pages(sample_pdf, "1")

        result = pdf_cache_stats()

        assert result["total_files"] >= 1
        assert result["total_pages"] >= 1

    def test_cache_stats_includes_url_cache(self, isolated_server):
        """Has url_cache section."""
        result = pdf_cache_stats()

        assert "url_cache" in result
        assert "cached_files" in result["url_cache"]

    def test_cache_stats_structure(self, isolated_server):
        """All expected keys present, including fts_indexed_pages."""
        result = pdf_cache_stats()

        expected_keys = [
            "total_files",
            "total_pages",
            "total_images",
            "fts_indexed_pages",
            "cache_size_bytes",
            "cache_size_mb",
            "url_cache",
        ]
        for key in expected_keys:
            assert key in result

    def test_cache_stats_counts_jpeg_renders(self, isolated_server, big_scan_pdf):
        """F5: cache_size_bytes must count cached .jpg render files, not
        just .png. big_scan_pdf at dpi=200 recompresses to JPEG (see
        TestRenderEncodeCascade), so a renders_dir glob restricted to
        "*.png" would silently miss it."""
        cache_instance, _ = isolated_server
        before = pdf_cache_stats()["cache_size_bytes"]

        result = pdf_render_pages(big_scan_pdf, "1", dpi=200)
        assert result[0]["render_recompressed"][0]["codec"] == "jpeg"

        jpg_files = list(cache_instance.renders_dir.glob("*.jpg"))
        assert jpg_files, "expected a cached .jpg render file"
        jpg_bytes = sum(f.stat().st_size for f in jpg_files)

        after = pdf_cache_stats()["cache_size_bytes"]
        assert after >= before + jpg_bytes

    def test_cache_stats_includes_fts_indexed_pages(self, isolated_server):
        """pdf_cache_stats response includes fts_indexed_pages."""
        result = pdf_cache_stats()

        assert "fts_indexed_pages" in result
        assert isinstance(result["fts_indexed_pages"], int)
        assert result["fts_indexed_pages"] == 0  # empty cache

    def test_cache_stats_fts_pages_nonzero_after_search(
        self, sample_pdf, isolated_server
    ):
        """fts_indexed_pages > 0 after pdf_search builds the FTS index."""
        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        pdf_search(sample_pdf, "page")
        result = pdf_cache_stats()

        assert result["fts_indexed_pages"] > 0


class TestPdfCacheClear:
    """Tests for pdf_cache_clear tool."""

    def test_cache_clear_empty_cache(self, isolated_server):
        """No error on empty cache."""
        result = pdf_cache_clear()

        assert "message" in result
        assert result["cleared_files"] == 0

    def test_cache_clear_all(self, sample_pdf, isolated_server):
        """Removes everything."""
        pdf_info(sample_pdf)
        pdf_read_pages(sample_pdf, "1-3")

        result = pdf_cache_clear(expired_only=False)

        assert result["expired_only"] is False
        # Note: cleared_files is -1 when expired_only=False (see server.py:551)

        stats = pdf_cache_stats()
        assert stats["total_files"] == 0
        assert stats["total_pages"] == 0

    def test_cache_clear_expired_only(self, sample_pdf, isolated_server):
        """expired_only=True flag is respected."""
        pdf_info(sample_pdf)

        result = pdf_cache_clear(expired_only=True)

        assert result["expired_only"] is True
        # Returns a cleared count (may vary based on datetime handling)
        assert "cleared_files" in result

    def test_cache_clear_returns_count(self, isolated_server):
        """Returns cleared count."""
        result = pdf_cache_clear()

        assert "cleared_files" in result
        assert isinstance(result["cleared_files"], int)


class TestToolIntegration:
    """Integration tests for tool workflows."""

    def test_info_then_read_uses_cache(self, sample_pdf, isolated_server):
        """Tools share cache."""
        pdf_info(sample_pdf)

        # Metadata cached, but page text not yet
        result = pdf_read_pages(sample_pdf, "1")
        assert result["cache_misses"] == 1

        # Now page text is cached
        result2 = pdf_read_pages(sample_pdf, "1")
        assert result2["cache_hits"] == 1

    def test_search_then_read_workflow(self, sample_pdf, isolated_server):
        """Search → read pattern — updated for page_match_counts."""
        search_result = pdf_search(sample_pdf, "page 3")

        if search_result["page_match_counts"]:
            page_num = int(list(search_result["page_match_counts"].keys())[0])
            read_result = pdf_read_pages(sample_pdf, str(page_num))

            assert len(read_result["pages"]) == 1

    def test_full_workflow_with_cache_clear(self, sample_pdf, isolated_server):
        """End-to-end with clear."""
        # Build up cache
        pdf_info(sample_pdf)
        pdf_read_all(sample_pdf)

        stats_before = pdf_cache_stats()
        assert stats_before["total_pages"] == 5

        # Clear
        pdf_cache_clear(expired_only=False)

        stats_after = pdf_cache_stats()
        assert stats_after["total_pages"] == 0


class TestErrorCases:
    """Error handling tests."""

    def test_corrupted_pdf(self, temp_cache_dir, isolated_server):
        """Corrupted file handled."""
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            # This site writes THROUGH the handle, so close after the write.
            # Windows refuses to write or replace a path that is still open,
            # which turned into 639 errors the first time CI ran there.
            # delete=False means closing does not remove the file.
            f.write(b"not a valid pdf content")
            f.close()
            corrupt_path = f.name

        try:
            assert pdf_info(corrupt_path)["error_code"] == "pdf_unreadable"
        finally:
            unlink_quietly(corrupt_path)


class TestSecurityMitigations:
    """Tests for security hardening measures."""

    def test_non_pdf_extension_rejected(self, isolated_server):
        """Non-PDF file extensions return inline error dict."""
        import tempfile

        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not a pdf")
            # Close after writing through the handle, not before:
            # same Windows rule, but this site writes via the handle.
            f.close()
            txt_path = f.name

        try:
            result = pdf_info(txt_path)
            assert "error" in result
            assert "Only PDF files are supported" in result["error"]
            assert "hint" in result
        finally:
            unlink_quietly(txt_path)

    def test_content_warning_in_read_pages(self, sample_pdf, isolated_server):
        """Read pages includes content warning."""
        result = pdf_read_pages(sample_pdf, "1")
        assert "content_warning" in result

    def test_content_warning_in_read_all(self, sample_pdf, isolated_server):
        """Read all includes content warning."""
        result = pdf_read_all(sample_pdf)
        assert "content_warning" in result

    def test_content_warning_in_search(self, sample_pdf, isolated_server):
        """Search includes content warning."""
        result = pdf_search(sample_pdf, "page")
        assert "content_warning" in result

    def test_content_warning_in_info(self, sample_pdf, isolated_server):
        """Info includes content warning."""
        result = pdf_info(sample_pdf)
        assert "content_warning" in result

    def test_max_pages_clamped(self, sample_pdf, isolated_server):
        """Excessively large max_pages is clamped."""
        # Should not raise or OOM - clamped to MAX_PAGES_LIMIT
        result = pdf_read_all(sample_pdf, max_pages=999999)
        assert result["page_count"] == 5  # Only 5 pages in the sample

    def test_max_results_clamped(self, sample_pdf, isolated_server):
        """Excessively large max_results is clamped to 100."""
        result = pdf_search(sample_pdf, "page", max_results=999999)
        # Should not crash, results limited
        assert isinstance(result["matches"], list)

    def test_file_path_not_leaked_in_info(self, sample_pdf, isolated_server):
        """Local file paths are not exposed in cached info responses."""
        pdf_info(sample_pdf)
        result = pdf_info(sample_pdf)  # Second call hits cache
        assert result["from_cache"] is True
        # file_path key should not be in the response
        assert "file_path" not in result

    def test_content_warning_in_get_toc(self, sample_pdf, isolated_server):
        """Get TOC includes content warning."""
        result = pdf_get_toc(sample_pdf)
        assert "content_warning" in result

    def test_file_size_bytes_in_cached_info(self, sample_pdf, isolated_server):
        """Cached pdf_info response includes file_size_bytes."""
        result1 = pdf_info(sample_pdf)
        assert "file_size_bytes" in result1

        result2 = pdf_info(sample_pdf)
        assert result2["from_cache"] is True
        assert "file_size_bytes" in result2
        assert result2["file_size_bytes"] == result1["file_size_bytes"]


class TestResolvePath:
    """Tests for _resolve_path helper — inline-error contract.

    _resolve_path returns (path, None) on success or
    (None, {"error", "hint"}) on failure. It does not raise for
    user-recoverable failures.
    """

    def test_relative_path_resolved(self, sample_pdf, isolated_server):
        """Relative path is resolved to an absolute string with no error."""
        try:
            rel_path = os.path.relpath(sample_pdf)
        except ValueError:
            # Windows: the fixture lands on the TEMP drive (C:) while the
            # checkout is on another (D: on GitHub runners), and a
            # relative path between two drives does not exist. The
            # scenario is unrepresentable rather than broken.
            pytest.skip("no relative path exists across Windows drives")
        local_path, err = _resolve_path(rel_path)
        assert err is None
        assert local_path is not None
        assert os.path.isabs(local_path)

    def test_tilde_path_expands(self, tmp_path, monkeypatch, isolated_server):
        """~/... paths expand to the home directory, matching the corpus
        tools (field feedback: pdf_get_toc rejected ~/Downloads/x.pdf)."""
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(tmp_path / "home_doc.pdf"))
        doc.close()
        monkeypatch.setenv("HOME", str(tmp_path))
        # Windows' expanduser reads USERPROFILE (then HOMEDRIVE+HOMEPATH),
        # not HOME, so setting HOME alone leaves ~ unexpanded there and
        # the test measures nothing.
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
        local_path, err = _resolve_path("~/home_doc.pdf")
        assert err is None
        assert local_path == str((tmp_path / "home_doc.pdf").resolve())

    def test_url_http_status_error_inline(self, isolated_server):
        """HTTPStatusError from URL fetch returns inline error dict."""
        mock_response = Mock()
        mock_response.status_code = 404
        error = httpx.HTTPStatusError(
            "Not Found", request=Mock(), response=mock_response
        )
        with patch.object(URLFetcher, "is_url", return_value=True):
            with patch.object(URLFetcher, "fetch", side_effect=error):
                local_path, err = _resolve_path("https://example.com/missing.pdf")
        assert local_path is None
        assert err is not None
        assert "HTTP 404" in err["error"]
        assert "redirect" in err["hint"].lower()

    def test_url_http_error_inline(self, isolated_server):
        """Generic HTTPError from URL fetch returns inline error dict."""
        error = httpx.ConnectError("Connection refused")
        with patch.object(URLFetcher, "is_url", return_value=True):
            with patch.object(URLFetcher, "fetch", side_effect=error):
                local_path, err = _resolve_path("https://example.com/unreachable.pdf")
        assert local_path is None
        assert err is not None
        assert "ConnectError" in err["error"]
        assert "accessible" in err["hint"].lower()

    def test_url_value_error_inline(self, isolated_server):
        """ValueError from URL fetch surfaces fetcher message verbatim.

        Fetcher composes self-describing errors (SSRF deny list,
        HTTPS-only, content-type mismatch). _resolve_path preserves them.
        """
        error = ValueError("URL does not appear to be a PDF")
        with patch.object(URLFetcher, "is_url", return_value=True):
            with patch.object(URLFetcher, "fetch", side_effect=error):
                local_path, err = _resolve_path("https://example.com/fake.pdf")
        assert local_path is None
        assert err is not None
        assert err["error"] == "URL does not appear to be a PDF"
        assert "https://" in err["hint"]

    @pytest.mark.parametrize(
        "fetcher_msg,hint_keyword",
        [
            ("Only HTTPS URLs are supported (got: http)", "https://"),
            (
                "URL host resolves to a blocked IP on the SSRF deny list",
                "SSRF deny list",
            ),
            ("URL host denied by config: evil.example.com", "[urls]"),
            ("URL host not in allowed list: foo.example.com", "[urls]"),
            ("URL content-type 'text/html' is not a PDF", "content-type"),
            ("URL does not appear to be a PDF", "%PDF"),
            ("PDF file too large: 999 bytes", "size limit"),
            ("PDF download exceeded maximum size", "size limit"),
            ("Too many redirects (max 5)", "redirects"),
            ("DNS resolution failed for foo: ...", "resolve"),
            ("Could not extract hostname from URL: ...", "resolve"),
        ],
    )
    def test_url_value_error_per_cause_hint(
        self, isolated_server, fetcher_msg, hint_keyword
    ):
        """Each fetcher ValueError variant maps to a per-cause hint."""
        with patch.object(URLFetcher, "is_url", return_value=True):
            with patch.object(URLFetcher, "fetch", side_effect=ValueError(fetcher_msg)):
                local_path, err = _resolve_path("https://example.com/x.pdf")
        assert local_path is None
        assert err is not None
        assert err["error"] == fetcher_msg
        assert hint_keyword.lower() in err["hint"].lower()

    def test_bad_extension_inline(self, isolated_server, tmp_path):
        """Non-.pdf extension returns inline error dict."""
        not_pdf = tmp_path / "notes.txt"
        not_pdf.write_text("hi", encoding="utf-8")
        local_path, err = _resolve_path(str(not_pdf))
        assert local_path is None
        assert err is not None
        assert "Only PDF files are supported" in err["error"]
        assert ".pdf" in err["hint"]

    def test_not_found_inline(self, isolated_server, tmp_path):
        """Missing file returns inline error dict."""
        missing = tmp_path / "does_not_exist.pdf"
        local_path, err = _resolve_path(str(missing))
        assert local_path is None
        assert err is not None
        assert "PDF file not found" in err["error"]
        assert "exists" in err["hint"]


class TestResolvePathInlineParity:
    """Every tool that calls _resolve_path returns the same inline
    {error, hint} shape on path/URL failure.

    Satisfies the ROADMAP deliverable "shape tests across every
    affected tool" by exercising one local (not-found) failure and
    one URL (HTTPStatusError) failure per tool.
    """

    # (tool, extra kwargs needed on top of `path`)
    TOOLS: list[tuple[Any, dict[str, Any]]] = [
        (pdf_info, {}),
        (pdf_read_pages, {"pages": "1"}),
        (pdf_read_all, {}),
        (pdf_search, {"query": "anything"}),
        (pdf_get_toc, {}),
        (pdf_render_pages, {"pages": "1"}),
    ]

    @staticmethod
    def _extract_err(result: Any) -> dict[str, Any]:
        """pdf_render_pages wraps its error in a single-element list."""
        if isinstance(result, list):
            assert len(result) >= 1
            return result[0]
        assert isinstance(result, dict)
        return result

    @pytest.mark.parametrize(
        "tool,extra",
        TOOLS,
        ids=[t.__name__ for t, _ in TOOLS],
    )
    def test_not_found_returns_inline_error(
        self, isolated_server, tmp_path, tool, extra
    ):
        missing = tmp_path / "missing.pdf"
        result = tool(path=str(missing), **extra)
        err = self._extract_err(result)
        assert "error" in err, f"{tool.__name__} did not return inline error"
        assert "PDF file not found" in err["error"]
        assert "hint" in err
        assert "exists" in err["hint"].lower()

    @pytest.mark.parametrize(
        "tool,extra",
        TOOLS,
        ids=[t.__name__ for t, _ in TOOLS],
    )
    def test_url_http_status_returns_inline_error(self, isolated_server, tool, extra):
        mock_response = Mock()
        mock_response.status_code = 503
        error = httpx.HTTPStatusError(
            "Service Unavailable", request=Mock(), response=mock_response
        )
        with patch.object(URLFetcher, "is_url", return_value=True):
            with patch.object(URLFetcher, "fetch", side_effect=error):
                result = tool(path="https://example.com/x.pdf", **extra)
        err = self._extract_err(result)
        assert "error" in err
        assert "HTTP 503" in err["error"]
        assert "hint" in err


class TestSearchWordBoundaryAndEllipsis:
    """Tests for search excerpt word-boundary adjustment and ellipsis."""

    @pytest.fixture
    def long_text_pdf(self):
        """Create a PDF with long text to trigger word-boundary logic."""
        import pymupdf

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc = pymupdf.open()
            page = doc.new_page()

            # Build text with target in the middle
            prefix = " ".join(f"word{i}" for i in range(50))
            suffix = " ".join(f"word{i}" for i in range(50, 100))
            target = "UNIQUETARGET"
            long_text = f"{prefix} {target} {suffix}"

            # Use textwriter to insert long text with wrapping
            tw = pymupdf.TextWriter(page.rect)
            tw.fill_textbox(
                pymupdf.Rect(50, 50, 550, 750),
                long_text,
                fontsize=10,
            )
            tw.write_text(page)

            doc.save(f.name)
            doc.close()

            yield f.name

            unlink_quietly(f.name)

    def test_search_excerpt_has_ellipsis(self, long_text_pdf, isolated_server):
        """Search match in middle of long text gets ellipsis on both sides."""
        result = pdf_search(
            long_text_pdf, "UNIQUETARGET", context_chars=50, excerpt_style="snippet"
        )

        assert result["total_matches"] >= 1
        match = result["matches"][0]
        excerpt = match["excerpt"]
        # Match is in the middle of long text, so excerpt should have ellipsis
        assert "..." in excerpt
        assert "UNIQUETARGET" in excerpt


class TestReadPagesCachedImages:
    """Tests for cached image retrieval in pdf_read_pages."""

    def test_images_served_from_cache(self, sample_pdf_with_images, isolated_server):
        """Second call returns cached images; image_id resolves to the disk PNG."""
        from pdf_mcp import _core

        result1 = pdf_read_pages(sample_pdf_with_images, "1")
        imgs1 = result1["pages"][0]["images"]

        result2 = pdf_read_pages(sample_pdf_with_images, "1")
        imgs2 = result2["pages"][0]["images"]

        assert len(imgs1) > 0
        assert len(imgs2) == len(imgs1)
        for img in imgs2:
            assert "image_id" in img
            assert "path" not in img
            assert "data" not in img
            assert (_core.cache.images_dir / img["image_id"]).exists()


class TestReadPagesInlineImages:
    """Tests for always-inline per-page images in pdf_read_pages."""

    def test_read_pages_always_includes_images_field(self, sample_pdf, isolated_server):
        """Each page dict always has 'images' and 'image_count' fields."""
        result = pdf_read_pages(sample_pdf, "1")
        page = result["pages"][0]
        assert "images" in page
        assert "image_count" in page
        assert page["images"] == []
        assert page["image_count"] == 0

    def test_read_pages_images_nested_per_page(
        self, sample_pdf_with_images, isolated_server
    ):
        """Images are nested inside each page dict, not in a flat top-level list."""
        result = pdf_read_pages(sample_pdf_with_images, "1")
        assert "images" not in result  # no top-level 'images' key
        page = result["pages"][0]
        assert "images" in page
        assert isinstance(page["images"], list)
        assert page["image_count"] == len(page["images"])

    def test_read_pages_no_include_images_param(self):
        """pdf_read_pages no longer accepts include_images parameter."""
        import inspect

        sig = inspect.signature(pdf_read_pages)
        assert "include_images" not in sig.parameters

    def test_read_pages_total_images_in_response(
        self, sample_pdf_with_images, isolated_server
    ):
        """Response includes total_images summing all pages."""
        result = pdf_read_pages(sample_pdf_with_images, "1")
        expected = sum(p["image_count"] for p in result["pages"])
        assert result["total_images"] == expected

    def test_read_pages_image_dict_structure(
        self, sample_pdf_with_images, isolated_server
    ):
        """Each image dict has expected keys; no absolute disk path crosses the wire."""
        result = pdf_read_pages(sample_pdf_with_images, "1")
        page = result["pages"][0]
        assert page["image_count"] > 0
        img = page["images"][0]
        assert "index" in img
        assert "width" in img
        assert "height" in img
        assert "format" in img
        assert "image_id" in img
        assert "path" not in img  # absolute path no longer on the wire
        # Basename only — no slash, no parent dirs, no home prefix.
        assert "/" not in img["image_id"]
        assert "\\" not in img["image_id"]
        assert "size_bytes" in img
        assert "page" not in img  # stripped — redundant with parent

    def test_read_pages_no_images_empty_list(self, sample_pdf, isolated_server):
        """Text-only pages all return images: [], image_count: 0."""
        result = pdf_read_pages(sample_pdf, "1-3")
        for page in result["pages"]:
            assert page["images"] == []
            assert page["image_count"] == 0

    def test_read_pages_cache_miss_re_extraction(
        self, sample_pdf_with_images, isolated_server
    ):
        """If cached PNG deleted from disk, re-extraction occurs via pdf_read_pages."""
        result1 = pdf_read_pages(sample_pdf_with_images, "1")
        for img in result1["pages"][0]["images"]:
            (_core.cache.images_dir / img["image_id"]).unlink()

        result2 = pdf_read_pages(sample_pdf_with_images, "1")
        assert result2["pages"][0]["image_count"] == result1["pages"][0]["image_count"]
        for img in result2["pages"][0]["images"]:
            assert (_core.cache.images_dir / img["image_id"]).exists()

    def test_imageless_page_sentinel_cached(self, sample_pdf, isolated_server):
        """extract_images_from_page called only once for imageless page."""
        with patch(
            "pdf_mcp.tools.read.extract_images_from_page", return_value=[]
        ) as mock_extract:
            pdf_read_pages(sample_pdf, "1")
            assert mock_extract.call_count == 1

            pdf_read_pages(sample_pdf, "1")
            assert mock_extract.call_count == 1  # not called again

    def test_pdf_read_pages_dedups_repeated_image(
        self, sample_pdf_dup_image, isolated_server
    ):
        """An image placed twice yields a single images[] entry."""
        result = pdf_read_pages(sample_pdf_dup_image, "1")
        page = result["pages"][0]
        assert page["image_count"] == 1
        assert len(page["images"]) == 1
        assert result["total_images"] == 1

    def test_pdf_info_raster_count_is_distinct(
        self, sample_pdf_dup_image, isolated_server
    ):
        """pdf_info counts distinct raster images, not placements."""
        result = pdf_info(sample_pdf_dup_image, detail=True)
        assert result["text_coverage"]["raster_images_per_page"][0] == 1

    def test_pdf_info_raster_count_counts_distinct_images(
        self, sample_pdf_two_distinct_images, isolated_server
    ):
        """Two different images on a page are both counted."""
        result = pdf_info(sample_pdf_two_distinct_images, detail=True)
        assert result["text_coverage"]["raster_images_per_page"][0] == 2

    def test_cache_clear_deletes_image_files_via_read_pages(
        self, sample_pdf_with_images, isolated_server
    ):
        """pdf_cache_clear removes image files extracted by pdf_read_pages."""
        from pdf_mcp import _core

        result = pdf_read_pages(sample_pdf_with_images, "1")
        paths = [
            _core.cache.images_dir / img["image_id"]
            for img in result["pages"][0]["images"]
        ]
        assert all(p.exists() for p in paths)

        pdf_cache_clear(expired_only=False)
        assert all(not p.exists() for p in paths)

    def test_cache_stats_includes_image_size_via_read_pages(
        self, sample_pdf_with_images, isolated_server
    ):
        """Cache stats reflect image files extracted via pdf_read_pages."""
        stats_before = pdf_cache_stats()
        pdf_read_pages(sample_pdf_with_images, "1")
        stats_after = pdf_cache_stats()
        assert stats_after["cache_size_bytes"] > stats_before["cache_size_bytes"]

    def test_pdf_extract_images_tool_removed(self):
        """pdf_extract_images is no longer a registered MCP tool."""
        import asyncio

        import pdf_mcp.server as mod

        registered = {t.name for t in asyncio.run(mod.mcp.list_tools())}
        assert "pdf_read_pages" in registered  # the listing is not empty
        assert "pdf_extract_images" not in registered


class TestReadPagesInlineTables:
    """Tests for always-inline per-page tables in pdf_read_pages."""

    def test_read_pages_always_includes_tables_field(self, sample_pdf, isolated_server):
        """Every page dict has 'tables' (list) and 'table_count' (int)."""
        result = pdf_read_pages(sample_pdf, "1")
        page = result["pages"][0]
        assert "tables" in page
        assert "table_count" in page
        assert isinstance(page["tables"], list)
        assert isinstance(page["table_count"], int)
        assert page["tables"] == []
        assert page["table_count"] == 0

    def test_read_pages_tables_nested_per_page(
        self, sample_pdf_with_table, isolated_server
    ):
        """Tables are nested per-page; total_tables is at the top level."""
        result = pdf_read_pages(sample_pdf_with_table, "1")
        assert "tables" not in result  # no top-level 'tables' key
        assert "total_tables" in result
        page = result["pages"][0]
        assert "tables" in page
        assert isinstance(page["tables"], list)
        assert page["table_count"] == len(page["tables"])

    def test_read_pages_tables_structure(self, sample_pdf_with_table, isolated_server):
        """Each table dict has required keys; row_count == 1 + len(rows)."""
        result = pdf_read_pages(sample_pdf_with_table, "1")
        page = result["pages"][0]
        assert page["table_count"] > 0
        table = page["tables"][0]
        assert "index" in table
        assert "bbox" in table
        assert "row_count" in table
        assert "col_count" in table
        assert "header" in table
        assert "rows" in table
        assert "page" not in table
        assert isinstance(table["bbox"], list)
        assert len(table["bbox"]) == 4
        assert isinstance(table["header"], list)
        assert isinstance(table["rows"], list)
        assert table["row_count"] == 1 + len(table["rows"])

    def test_read_pages_tables_cached(self, sample_pdf_with_table, isolated_server):
        """Second call returns identical table data from cache."""
        result1 = pdf_read_pages(sample_pdf_with_table, "1")
        tables1 = result1["pages"][0]["tables"]

        result2 = pdf_read_pages(sample_pdf_with_table, "1")
        tables2 = result2["pages"][0]["tables"]

        assert len(tables1) > 0
        assert tables1 == tables2

    def test_read_pages_total_tables_count(
        self, sample_pdf_with_table, isolated_server
    ):
        """Top-level total_tables equals sum of table_count across all page dicts."""
        result = pdf_read_pages(sample_pdf_with_table, "1")
        expected = sum(p["table_count"] for p in result["pages"])
        assert result["total_tables"] == expected

    def test_tableless_page_cached(self, sample_pdf, isolated_server):
        """One isolated extraction; [] cached as sentinel, not re-extracted.

        Extraction is dispatched to a clean `python -m` subprocess, because
        in-process `find_tables` returns corrupt cells once pymupdf4llm has
        been imported. Patching that dispatch is what counts the extraction
        now.
        """
        with (
            patch(
                "pdf_mcp.tools.read.extract_tables_for_pages",
                return_value={"tables": {"0": []}},
            ) as mock_extract,
            patch(
                "pdf_mcp.tools._tables.extract_tables_for_pages",
                return_value={"tables": {"0": []}},
            ),
        ):
            pdf_read_pages(sample_pdf, "1")
            assert mock_extract.call_count == 1

            pdf_read_pages(sample_pdf, "1")
            assert mock_extract.call_count == 1  # not called again


class TestPdfSearchFTS5:
    """Tests for FTS5-upgraded pdf_search tool."""

    def test_search_empty_query_returns_error(self, sample_pdf, isolated_server):
        """Empty string query returns error dict without opening the PDF."""
        result = pdf_search(sample_pdf, "")

        assert "error" in result
        assert "query" in result
        assert result["query"] == ""
        assert "matches" not in result

    def test_search_whitespace_only_query_returns_error(
        self, sample_pdf, isolated_server
    ):
        """Whitespace-only query is rejected as empty."""
        result = pdf_search(sample_pdf, "   ")

        assert "error" in result

    def test_search_result_has_score_field(self, sample_pdf, isolated_server):
        """Each match dict includes a 'score' field."""
        result = pdf_search(sample_pdf, "page")

        assert "matches" in result
        if result["matches"]:
            match = result["matches"][0]
            assert "score" in match
            assert isinstance(match["score"], float)
            assert match["score"] >= 0.0

    def test_search_result_has_search_mode_field(self, sample_pdf, isolated_server):
        """Response includes 'search_mode' string field."""
        result = pdf_search(sample_pdf, "page")

        assert "search_mode" in result
        assert result["search_mode"] in ("keyword", "hybrid", "semantic")

    def test_search_uses_fts_after_read_pages(self, sample_pdf, isolated_server):
        """After pdf_read_pages populates page text cache, pdf_search uses FTS index."""
        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        pdf_read_pages(sample_pdf, "1-5")
        result = pdf_search(sample_pdf, "content")

        assert result["search_mode"] in ("keyword", "hybrid")

    def test_search_fallback_when_not_indexed(self, sample_pdf, isolated_server):
        """Without prior pdf_read_pages, pdf_search still returns results via scan."""
        result = pdf_search(sample_pdf, "page")

        assert "matches" in result
        assert result["total_matches"] >= 1
        assert "search_mode" in result

    def test_search_indexes_pages_during_scan(self, sample_pdf, isolated_server):
        """After pdf_search completes a scan, FTS index is populated for that file."""
        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        pdf_search(sample_pdf, "page")

        indexed, total = cache_instance.get_fts_index_coverage(sample_pdf)
        assert indexed == total
        assert total == 5  # sample_pdf has 5 pages

    def test_search_second_call_uses_fts(self, sample_pdf, isolated_server):
        """Second pdf_search after first scan returns keyword or hybrid mode."""
        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        pdf_search(sample_pdf, "page")  # First call — builds index
        result2 = pdf_search(sample_pdf, "content")  # Second call — should use FTS

        assert result2["search_mode"] in ("keyword", "hybrid")

    def test_search_page_match_counts_returned(self, sample_pdf, isolated_server):
        """Response has 'page_match_counts' dict, not 'pages_with_matches' list."""
        result = pdf_search(sample_pdf, "page")

        assert "page_match_counts" in result
        assert "pages_with_matches" not in result
        assert isinstance(result["page_match_counts"], dict)

    def test_search_page_match_counts_keys_are_page_numbers(
        self, sample_pdf, isolated_server
    ):
        """page_match_counts keys are strings of 1-indexed page numbers."""
        result = pdf_search(sample_pdf, "page")

        for key in result["page_match_counts"]:
            assert isinstance(key, str)
            assert int(key) >= 1

    def test_search_total_matches_equals_len_matches_across_max_results(
        self, sample_pdf, isolated_server
    ):
        """total_matches equals len(matches) for every max_results.

        The pre-1.13 contract was total_matches = total occurrences across
        the document (intentionally independent of max_results). That was
        the source of the LLM-visible schema disagreement: total_matches
        could exceed len(matches) without any signal that the rest had
        been truncated. The schema-parity contract now makes total_matches
        always equal len(matches); the doc-wide signal lives in
        page_match_counts.
        """
        result_limited = pdf_search(sample_pdf, "page", max_results=1)
        result_full = pdf_search(sample_pdf, "page", max_results=100)

        assert result_limited["total_matches"] == len(result_limited["matches"])
        assert result_full["total_matches"] == len(result_full["matches"])
        assert result_limited["total_matches"] == 1
        assert result_full["total_matches"] >= 5

    def test_search_stemming_via_fts(self, isolated_server, tmp_path):
        """FTS5 stemming: query 'search' finds pages with 'searching'."""
        import pymupdf

        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        pdf_path = str(tmp_path / "stemming_test.pdf")
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "We are searching for the document")
        doc.save(pdf_path)
        doc.close()

        pdf_read_pages(pdf_path, "1")
        result = pdf_search(pdf_path, "search")

        assert result["total_matches"] >= 1, (
            "Porter stemmer should match 'searching'; also 'search' is a literal "
            "substring of 'searching' ensuring total_matches > 0"
        )
        assert result["search_mode"] in ("keyword", "hybrid")
        assert len(result["matches"]) >= 1

    def test_search_no_matches_empty_page_match_counts(
        self, sample_pdf, isolated_server
    ):
        """No keyword matches: total_matches=0, page_match_counts={}, matches=[]."""
        result = pdf_search(sample_pdf, "xyznonexistent", mode="keyword")

        assert result["total_matches"] == 0
        assert result["page_match_counts"] == {}
        assert result["matches"] == []

    def test_search_max_results_clamped_to_100(self, sample_pdf, isolated_server):
        """max_results=999999 is clamped to 100."""
        result = pdf_search(sample_pdf, "page", max_results=999999)
        assert len(result["matches"]) <= 100

    def test_search_content_warning_present(self, sample_pdf, isolated_server):
        """Response always includes content_warning."""
        result = pdf_search(sample_pdf, "page")
        assert "content_warning" in result

    def test_search_query_in_response(self, sample_pdf, isolated_server):
        """Response echoes back the query string."""
        result = pdf_search(sample_pdf, "some text")
        assert result["query"] == "some text"

    def test_search_searched_pages_equals_document_length(
        self, sample_pdf, isolated_server
    ):
        """searched_pages reflects total page count of document."""
        result = pdf_search(sample_pdf, "page")
        assert result["searched_pages"] == 5  # sample_pdf has 5 pages

    def test_search_returns_matches_when_fts_unavailable(self, tmp_path):
        """F3: pdf_search returns non-empty matches even when fts_available=False."""
        import pymupdf
        from pdf_mcp.cache import PDFCache

        pdf_path = str(tmp_path / "fts_off_test.pdf")
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "The quick brown fox jumps over the lazy dog")
        doc.save(pdf_path)
        doc.close()

        no_fts_cache = PDFCache(cache_dir=tmp_path / "cache_no_fts", ttl_hours=1)
        no_fts_cache.fts_available = False

        original_cache = _core.cache
        _core.cache = no_fts_cache
        try:
            result = pdf_search(pdf_path, "fox")
        finally:
            _core.cache = original_cache

        assert result["search_mode"] in ("keyword", "hybrid")
        assert result["total_matches"] >= 1
        assert len(result["matches"]) >= 1
        assert result["matches"][0]["excerpt"]


class TestPythonSearch:
    """Tests for _python_search word-boundary snapping and ellipsis logic."""

    def test_word_boundary_and_ellipsis(self):
        """Match in long text triggers word-boundary snapping and ellipsis."""
        prefix = "word " * 20  # 100 chars, many spaces for rfind
        suffix = "word " * 20
        text = prefix + "TARGET" + suffix
        matches, _ = _python_search(
            {0: text}, "TARGET", max_results=5, context_chars=20
        )
        assert len(matches) == 1
        excerpt = matches[0]["excerpt"]
        assert excerpt.startswith("...")  # ellipsis prepended (ctx_start > 0)
        assert excerpt.endswith("...")  # ellipsis appended (ctx_end < len(text))


class TestSearchScanCacheHit:
    """Test that the scan path reuses already-cached page text (server.py:528)."""

    def test_scan_uses_cached_text_for_partially_indexed_file(
        self, sample_pdf, isolated_server
    ):
        """Scan path hits the cached-text branch when FTS is only partially indexed."""
        cache_instance, _ = isolated_server
        if not cache_instance.fts_available:
            pytest.skip("FTS5 not available in this SQLite build")

        # Pre-cache page 0 → FTS has 1 of 5 pages (partial coverage → scan path taken)
        cache_instance.save_page_text(sample_pdf, 0, "pre-cached page zero content")

        result = pdf_search(sample_pdf, "page")

        assert "matches" in result
        # After scan, all pages should be indexed
        indexed, total = cache_instance.get_fts_index_coverage(sample_pdf)
        assert indexed == total


class TestPdfInfoTextCoverage:
    """Tests for text_coverage field in pdf_info."""

    def test_text_coverage_present(self, sample_pdf, isolated_server):
        """pdf_info response includes a summary-only text_coverage by default."""
        result = pdf_info(sample_pdf)
        assert "text_coverage" in result
        cov = result["text_coverage"]
        assert isinstance(cov, dict)
        assert "summary" in cov
        assert cov["detail_included"] is False
        # Per-page arrays omitted by default (keeps payload bounded on big PDFs)
        assert "text_chars_per_page" not in cov
        assert "raster_images_per_page" not in cov

    def test_text_coverage_detail_includes_per_page_arrays(
        self, sample_pdf, isolated_server
    ):
        """detail=True returns the parallel per-page arrays."""
        result = pdf_info(sample_pdf, detail=True)
        cov = result["text_coverage"]
        assert cov["detail_included"] is True
        # sample_pdf has 5 pages
        assert len(cov["text_chars_per_page"]) == 5
        assert len(cov["raster_images_per_page"]) == 5
        assert all(isinstance(c, int) for c in cov["text_chars_per_page"])
        assert all(isinstance(r, int) for r in cov["raster_images_per_page"])

    def test_text_coverage_text_pages_have_chars(self, sample_pdf, isolated_server):
        """Pages with text have text_chars > 0 across the array."""
        result = pdf_info(sample_pdf, detail=True)
        chars = result["text_coverage"]["text_chars_per_page"]
        assert all(c > 0 for c in chars)

    def test_text_coverage_image_only_pages(self, sample_pdf_scanned, isolated_server):
        """Image-only pages: text_chars == 0, raster > 0; summary reflects them."""
        result = pdf_info(sample_pdf_scanned, detail=True)
        cov = result["text_coverage"]
        assert cov["text_chars_per_page"][0] == 0
        assert cov["raster_images_per_page"][0] > 0
        assert cov["summary"]["pages_with_only_images"] >= 1
        # OCR candidate listing surfaces this page (1-indexed)
        assert 1 in cov["summary"]["ocr_candidate_pages"]

    def test_text_coverage_summary_counts(self, sample_pdf, isolated_server):
        """Summary rollups equal direct counts over the parallel arrays."""
        result = pdf_info(sample_pdf, detail=True)
        cov = result["text_coverage"]
        chars = cov["text_chars_per_page"]
        raster = cov["raster_images_per_page"]
        assert cov["summary"]["pages_with_text"] == sum(1 for c in chars if c > 0)
        assert cov["summary"]["total_text_chars"] == sum(chars)
        assert cov["summary"]["pages_with_raster_images"] == sum(
            1 for r in raster if r > 0
        )

    def test_text_coverage_summary_independent_of_detail(
        self, sample_pdf, isolated_server
    ):
        """The summary section is identical whether detail is requested or not."""
        default_summary = pdf_info(sample_pdf)["text_coverage"]["summary"]
        detailed_summary = pdf_info(sample_pdf, detail=True)["text_coverage"]["summary"]
        assert default_summary == detailed_summary

    def test_text_coverage_cached_on_second_call(self, sample_pdf, isolated_server):
        """Second pdf_info call returns same coverage from cache."""
        r1 = pdf_info(sample_pdf, detail=True)
        r2 = pdf_info(sample_pdf, detail=True)
        assert r2["from_cache"] is True
        assert r2["text_coverage"] == r1["text_coverage"]

    def test_text_coverage_lazy_backfill(self, sample_pdf, isolated_server):
        """Existing cached row with no coverage gets backfilled on next pdf_info."""
        from pdf_mcp import _core

        # Manually save metadata without coverage to simulate pre-v1.9.0 cache
        _core.cache.save_metadata(sample_pdf, 5, {}, [], text_coverage=None)
        result = pdf_info(sample_pdf, detail=True)
        cov = result["text_coverage"]
        assert cov is not None
        assert len(cov["text_chars_per_page"]) == 5

    def test_pdf_info_cold_500_page_under_2s(self, isolated_server, tmp_path):
        """Cold pdf_info on a 500-page PDF completes under 2 seconds.

        The 2s budget is the intent; Windows CI runners get 2x headroom
        because a shared runner under xdist load once measured exactly
        2.00s and failed on rounding (develop CI run 33223392779) with no
        code change involved. A guard that trips on runner noise gets
        ignored, which defeats it.
        """
        import sys
        import time
        import pymupdf as _pymupdf

        budget = 4.0 if sys.platform == "win32" else 2.0

        pdf_path = str(tmp_path / "big.pdf")
        doc = _pymupdf.open()
        for i in range(500):
            page = doc.new_page()
            page.insert_text((50, 50), f"Page {i + 1} content here.")
        doc.save(pdf_path)
        doc.close()

        start = time.monotonic()
        pdf_info(pdf_path)
        elapsed = time.monotonic() - start
        assert (
            elapsed < budget
        ), f"pdf_info took {elapsed:.2f}s on 500-page PDF (budget {budget:.1f}s)"


class TestPdfReadPagesRender:
    """Tests for render_dpi parameter on pdf_read_pages."""

    def test_render_dpi_adds_render_id(self, sample_pdf, isolated_server):
        """render_dpi set -> each page dict has opaque render_id (basename only)."""
        from pdf_mcp import _core

        result = pdf_read_pages(sample_pdf, "1", render_dpi=72)
        page = result["pages"][0]
        assert "render_id" in page
        assert "render_path" not in page  # absolute path no longer on the wire
        assert "/" not in page["render_id"]
        assert "\\" not in page["render_id"]
        assert (_core.cache.renders_dir / page["render_id"]).exists()

    def test_render_dpi_adds_render_size_bytes(self, sample_pdf, isolated_server):
        """render_dpi set -> each page dict has render_size_bytes > 0."""
        result = pdf_read_pages(sample_pdf, "1", render_dpi=72)
        assert result["pages"][0]["render_size_bytes"] > 0

    def test_render_id_resolves_under_renders_dir(self, sample_pdf, isolated_server):
        """Rendered PNG (resolved via renders_dir) lives under renders_dir."""
        from pdf_mcp import _core

        result = pdf_read_pages(sample_pdf, "1", render_dpi=72)
        render_path = _core.cache.renders_dir / result["pages"][0]["render_id"]
        assert render_path.exists()
        assert _core.cache.renders_dir in render_path.parents

    def test_render_dpi_response_includes_dpi_fields(self, sample_pdf, isolated_server):
        """Response includes render_dpi_used and render_dpi_requested."""
        result = pdf_read_pages(sample_pdf, "1", render_dpi=200)
        assert result["render_dpi_used"] == 200
        assert result["render_dpi_requested"] == 200

    def test_render_dpi_clamped_high(self, sample_pdf, isolated_server):
        """render_dpi above 400 is clamped to 400."""
        result = pdf_read_pages(sample_pdf, "1", render_dpi=1000)
        assert result["render_dpi_used"] == 400
        assert result["render_dpi_requested"] == 1000

    def test_render_dpi_clamped_low(self, sample_pdf, isolated_server):
        """render_dpi below 72 is clamped to 72."""
        result = pdf_read_pages(sample_pdf, "1", render_dpi=10)
        assert result["render_dpi_used"] == 72

    def test_render_dpi_cache_hit(self, sample_pdf, isolated_server):
        """Second call with same render_dpi hits the cache (no re-render)."""
        from unittest.mock import patch

        pdf_read_pages(sample_pdf, "1", render_dpi=72)  # first call — renders
        with patch("pdf_mcp.tools.chart.render_page_as_png") as mock_render:
            pdf_read_pages(sample_pdf, "1", render_dpi=72)  # cache hit
            mock_render.assert_not_called()

    def test_render_dpi_not_set_no_render_id(self, sample_pdf, isolated_server):
        """Without render_dpi, pages have no render_id key."""
        result = pdf_read_pages(sample_pdf, "1")
        page = result["pages"][0]
        assert "render_id" not in page
        assert "render_path" not in page  # legacy absolute-path key also absent
        assert "render_dpi_used" not in result

    def test_cache_clear_removes_render_png(self, sample_pdf, isolated_server):
        """pdf_cache_clear removes PNGs created by pdf_read_pages render_dpi."""
        result = pdf_read_pages(sample_pdf, "1", render_dpi=72)
        png_path = _core.cache.renders_dir / result["pages"][0]["render_id"]
        assert png_path.exists()
        pdf_cache_clear(expired_only=False)
        assert not png_path.exists()

    def test_no_absolute_paths_in_response(
        self, sample_pdf_with_images, isolated_server
    ):
        """Wire-format invariant: pdf_read_pages response carries no
        absolute filesystem paths. The image/render IDs are content-
        addressed basenames; absolute paths are unstable across runs
        and across PDF_MCP_CACHE_DIR changes, so they shouldn't be
        part of the public response shape."""
        import json

        result = pdf_read_pages(sample_pdf_with_images, "1", render_dpi=72)
        serialised = json.dumps(result)
        # No POSIX absolute paths.
        assert "/Users/" not in serialised
        assert "/home/" not in serialised
        assert "/tmp/" not in serialised
        assert "/var/" not in serialised
        # No Windows-style absolute paths.
        assert ":\\\\" not in serialised

    def test_bidirectional_cache_read_then_render_tool(
        self, sample_pdf, isolated_server
    ):
        """pdf_read_pages(render_dpi=72) populates cache; pdf_render_pages is a hit."""
        from unittest.mock import patch

        pdf_read_pages(sample_pdf, "1", render_dpi=72)
        # pdf_render_pages at same DPI should hit the cache
        with patch("pdf_mcp.tools.chart.render_page_as_png") as mock_render:
            from pdf_mcp.server import pdf_render_pages

            pdf_render_pages(sample_pdf, "1", dpi=72)
            mock_render.assert_not_called()


class TestPdfRenderPages:
    """Tests for pdf_render_pages tool."""

    def test_returns_list(self, sample_pdf, isolated_server):
        """pdf_render_pages returns a list (not a dict)."""
        result = pdf_render_pages(sample_pdf, "1", dpi=72)
        assert isinstance(result, list)

    def test_first_element_is_summary_dict(self, sample_pdf, isolated_server):
        """First list element is a dict with pages_rendered and dpi_used."""
        result = pdf_render_pages(sample_pdf, "1", dpi=72)
        summary = result[0]
        assert isinstance(summary, dict)
        assert "pages_rendered" in summary
        assert "dpi_used" in summary
        assert 1 in summary["pages_rendered"]

    def test_subsequent_elements_are_images(self, sample_pdf, isolated_server):
        """Elements after the summary are MCP ImageContent blocks."""
        from mcp.types import ImageContent

        result = pdf_render_pages(sample_pdf, "1", dpi=72)
        assert len(result) == 2  # summary + 1 image
        assert isinstance(result[1], ImageContent)

    def test_dpi_clamped(self, sample_pdf, isolated_server):
        """DPI above 400 is clamped; dpi_requested vs dpi_used differ."""
        result = pdf_render_pages(sample_pdf, "1", dpi=1000)
        summary = result[0]
        assert summary["dpi_used"] == 400
        assert summary["dpi_requested"] == 1000

    def test_max_inline_pages_truncation(self, sample_pdf, isolated_server):
        """Requesting more than MAX_RENDER_INLINE_PAGES returns truncated_render."""
        from pdf_mcp.tools import render as render_tools
        from mcp.types import ImageContent

        original = render_tools.MAX_RENDER_INLINE_PAGES
        render_tools.MAX_RENDER_INLINE_PAGES = 2
        try:
            result = pdf_render_pages(sample_pdf, "1-5", dpi=72)
        finally:
            render_tools.MAX_RENDER_INLINE_PAGES = original
        image_count = sum(1 for x in result if isinstance(x, ImageContent))
        assert image_count == 2
        assert result[0].get("truncated_render") is True

    def test_does_not_have_ocr_parameter(self):
        """pdf_render_pages does not accept ocr parameter — tools are orthogonal."""
        import inspect

        sig = inspect.signature(pdf_render_pages)
        assert "ocr" not in sig.parameters

    def test_bidirectional_cache_render_tool_then_read_pages(
        self, sample_pdf, isolated_server
    ):
        """pdf_render_pages populates cache; pdf_read_pages(render_dpi=72) is a hit."""
        from unittest.mock import patch

        pdf_render_pages(sample_pdf, "1", dpi=72)
        with patch("pdf_mcp.tools.chart.render_page_as_png") as mock_render:
            pdf_read_pages(sample_pdf, "1", render_dpi=72)
            mock_render.assert_not_called()

    def test_rendering_does_not_run_ocr(self, sample_pdf_scanned, isolated_server):
        """Calling pdf_render_pages does not make pages searchable via pdf_search."""
        pdf_render_pages(sample_pdf_scanned, "1", dpi=72)
        # sample_pdf_scanned has no extractable text
        result = pdf_search(sample_pdf_scanned, "the", mode="keyword")
        assert result["total_matches"] == 0

    def test_docstring_mentions_vision_models(self):
        """Tool docstring explicitly mentions vision models."""
        assert "vision" in pdf_render_pages.__doc__.lower()

    def test_invalid_pages_returns_error_in_summary(self, sample_pdf, isolated_server):
        """Out-of-range pages returns error in summary dict; no images appended."""
        result = pdf_render_pages(sample_pdf, "100", dpi=72)
        assert result[0]["error"]
        assert len(result) == 1  # images list is empty in error case

    def test_image_blocks_carry_page_in_meta(self, sample_pdf, isolated_server):
        """Each image content block carries its page number in MCP _meta."""
        result = pdf_render_pages(sample_pdf, "1-2", dpi=72)
        blocks = result[1:]
        assert len(blocks) == 2
        assert blocks[0].meta == {"page": 1, "dpi": 72, "codec": "png"}
        assert blocks[1].meta == {"page": 2, "dpi": 72, "codec": "png"}

    def test_pages_rendered_aligns_with_image_blocks(self, sample_pdf, isolated_server):
        """Lockstep invariant: pages_rendered[i] == _meta['page'] of result[i+1]."""
        result = pdf_render_pages(sample_pdf, "1-3", dpi=72)
        summary = result[0]
        blocks = result[1:]
        assert len(blocks) == len(summary["pages_rendered"])
        for i, block in enumerate(blocks):
            assert block.meta["page"] == summary["pages_rendered"][i]

    def test_invariant_holds_when_one_page_read_fails(
        self, sample_pdf, isolated_server
    ):
        """OSError on page 2 must not misalign pages_rendered or image _meta."""
        from pathlib import Path
        from unittest.mock import patch

        real_read_bytes = Path.read_bytes
        call_count = {"n": 0}

        def fake_read_bytes(self):
            call_count["n"] += 1
            if call_count["n"] == 2:
                raise OSError("simulated disk failure")
            return real_read_bytes(self)

        with patch.object(Path, "read_bytes", fake_read_bytes):
            result = pdf_render_pages(sample_pdf, "1-3", dpi=72)

        summary = result[0]
        blocks = result[1:]
        assert summary["pages_rendered"] == [1, 3]
        assert summary["render_failed_pages"] == [2]
        assert len(blocks) == 2
        assert blocks[0].meta["page"] == 1
        assert blocks[1].meta["page"] == 3


class TestRenderBudget:
    def test_common_case_summary_byte_identical(self, sample_pdf, isolated_server):
        """Generous budget: no downsample/oversized keys; dpi_used == requested."""
        result = pdf_render_pages(sample_pdf, "1", dpi=72)
        summary = result[0]
        assert summary["dpi_used"] == 72
        assert "render_downsampled" not in summary
        assert "render_oversized_pages" not in summary
        # image block carries _meta.dpi (intentional always-on addition)
        block = result[1]
        assert block.meta["page"] == 1
        assert block.meta["dpi"] == 72

    def test_total_encoded_bytes_within_budget(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        monkeypatch.setattr("pdf_mcp._core.RENDER_RESULT_BYTE_BUDGET", 50_000)
        result = pdf_render_pages(sample_pdf, "1", dpi=300)
        total = sum(len(b.data) for b in result[1:])  # b.data is already base64 ascii
        assert total <= 50_000

    def test_downsample_reported(self, sample_pdf, isolated_server, monkeypatch):
        # sample_pdf page 1 encodes to ~66k base64 at 300 DPI but only ~8.8k at
        # the 72-DPI floor, so a 50k budget deterministically forces a
        # downsample-to-fit (not the common case, not the oversized fallback).
        monkeypatch.setattr("pdf_mcp._core.RENDER_RESULT_BYTE_BUDGET", 50_000)
        result = pdf_render_pages(sample_pdf, "1", dpi=300)
        summary = result[0]
        assert summary["pages_rendered"] == [1]
        assert "render_downsampled" in summary
        ds = summary["render_downsampled"][0]
        assert ds["page"] == 1
        assert ds["dpi_requested"] == 300
        assert ds["dpi_used"] < ds["dpi_requested"]
        # the inline image block reports the actual (downsampled) render DPI
        assert result[1].meta["dpi"] == ds["dpi_used"]

    def test_downsample_entry_teaches_clip_and_full_res_path(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """A downsampled page must route the caller to the escape hatches.

        Real-world failure this guards (agent feedback, 2026-08-09): phone
        scans blew the transport budget, every page came back at the 72-DPI
        floor, and the agent concluded the tool had no crop option, because
        only the oversized fallback taught clip. The downsampled entry must
        carry the same file_path_on_disk + suggestions contract, plus (task
        6) the single-page-alone remedy and clip-first ordering.
        """
        monkeypatch.setattr("pdf_mcp._core.RENDER_RESULT_BYTE_BUDGET", 50_000)
        result = pdf_render_pages(sample_pdf, "1", dpi=300)
        ds = result[0]["render_downsampled"][0]
        assert os.path.exists(ds["file_path_on_disk"])
        assert isinstance(ds["suggestions"], list)
        assert len(ds["suggestions"]) == 3
        assert ds["suggestions"][0].startswith("Render a specific region")
        assert "clip=" in ds["suggestions"][0]
        assert "single page alone" in ds["suggestions"][1]
        assert "file_path_on_disk" in ds["suggestions"][2]

    def test_oversized_fallback(self, sample_pdf, isolated_server, monkeypatch):
        """Tiny budget: page can't fit at 72 -> oversized entry, no image block."""
        monkeypatch.setattr("pdf_mcp._core.RENDER_RESULT_BYTE_BUDGET", 500)
        result = pdf_render_pages(sample_pdf, "1", dpi=300)
        summary = result[0]
        assert summary["pages_rendered"] == []
        assert len(result) == 1  # no image blocks
        assert "render_oversized_pages" in summary
        entry = summary["render_oversized_pages"][0]
        assert entry["page"] == 1
        assert os.path.exists(entry["file_path_on_disk"])
        assert isinstance(entry["suggestions"], list)
        assert any("file_path_on_disk" in s for s in entry["suggestions"])
        assert any("clip=" in s for s in entry["suggestions"])


class TestPdfReadPagesOcr:
    """Tests for ocr and ocr_lang parameters on pdf_read_pages."""

    def test_ocr_error_when_tesseract_missing(self, sample_pdf, isolated_server):
        """ocr=True returns error dict when Tesseract not installed."""
        from unittest.mock import patch

        with patch(
            "pdf_mcp._core.check_tesseract_available",
            side_effect=RuntimeError("Tesseract not found."),
        ):
            result = pdf_read_pages(sample_pdf, "1", ocr=True)
        assert "error" in result
        assert "install_hint" in result

    def test_ocr_error_before_path_resolution(self, isolated_server):
        """Tesseract check fires before path resolution (no FileNotFoundError)."""
        from unittest.mock import patch

        with patch(
            "pdf_mcp._core.check_tesseract_available",
            side_effect=RuntimeError("Tesseract not found."),
        ):
            result = pdf_read_pages("/nonexistent/file.pdf", "1", ocr=True)
        assert "error" in result
        assert "install_hint" in result

    def test_ocr_false_no_source_in_page(self, sample_pdf, isolated_server):
        """Without ocr=True, page dicts have no 'source' key."""
        result = pdf_read_pages(sample_pdf, "1")
        assert "source" not in result["pages"][0]

    def test_ocr_true_page_has_source(self, sample_pdf, isolated_server, monkeypatch):
        """ocr=True adds 'source' to each page dict."""
        from unittest.mock import patch

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "ocr text here"),
            ):
                result = pdf_read_pages(sample_pdf, "1", ocr=True)
        assert "source" in result["pages"][0]

    def test_ocr_true_writes_source_ocr_to_cache(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """OCR result is stored with source='ocr' in cache."""
        from unittest.mock import patch

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "hello from ocr"),
            ):
                pdf_read_pages(sample_pdf, "1", ocr=True)
        source = _core.cache.get_page_source(sample_pdf, 0)
        assert source == "ocr"

    def test_ocr_cache_hit_does_not_re_ocr(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """Second ocr=True call does not re-run OCR if source='ocr' cached."""
        from unittest.mock import patch, MagicMock

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        mock_worker = MagicMock(side_effect=lambda args: (args[1], "ocr result"))
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", mock_worker):
                pdf_read_pages(sample_pdf, "1", ocr=True)
                call_count_first = mock_worker.call_count
                pdf_read_pages(sample_pdf, "1", ocr=True)
                call_count_second = mock_worker.call_count
        assert call_count_second == call_count_first  # not called again

    def test_ocr_different_lang_is_cache_miss(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """A different ocr_lang re-runs OCR instead of serving the first
        language's text (issue #25)."""
        from unittest.mock import patch, MagicMock

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        mock_worker = MagicMock(
            side_effect=lambda args: (args[1], f"text-in-{args[2]}")
        )
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", mock_worker):
                pdf_read_pages(sample_pdf, "1", ocr=True)  # eng
                result = pdf_read_pages(sample_pdf, "1", ocr=True, ocr_lang="khm")

        langs = [call.args[0][2] for call in mock_worker.call_args_list]
        assert langs == ["eng", "khm"]
        assert result["pages"][0]["text"] == "text-in-khm"

    def test_ocr_same_lang_still_cache_hit(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """Re-requesting the language already cached does not re-run OCR."""
        from unittest.mock import patch, MagicMock

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        mock_worker = MagicMock(side_effect=lambda args: (args[1], "khmer text"))
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", mock_worker):
                pdf_read_pages(sample_pdf, "1", ocr=True, ocr_lang="khm")
                first = mock_worker.call_count
                pdf_read_pages(sample_pdf, "1", ocr=True, ocr_lang="khm")
                second = mock_worker.call_count
        assert second == first

    def test_ocr_lang_not_leaked_into_source_field(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """The user-facing 'source' label stays the coarse 'ocr', with the
        language kept out of it."""
        from unittest.mock import patch

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "khmer text"),
            ):
                fresh = pdf_read_pages(sample_pdf, "1", ocr=True, ocr_lang="khm")
                cached = pdf_read_pages(sample_pdf, "1", ocr=True, ocr_lang="khm")
        assert fresh["pages"][0]["source"] == "ocr"
        assert cached["pages"][0]["source"] == "ocr"

    def test_ocr_empty_result_not_cached_and_retriggered(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """Empty OCR result is NOT cached; subsequent calls re-trigger OCR."""
        from unittest.mock import patch, MagicMock

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        mock_worker = MagicMock(side_effect=lambda args: (args[1], ""))
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", mock_worker):
                pdf_read_pages(sample_pdf, "1", ocr=True)
                assert _core.cache.get_page_source(sample_pdf, 0) is None  # NOT cached
                pdf_read_pages(sample_pdf, "1", ocr=True)
        assert mock_worker.call_count == 2  # called again because not cached

    def test_ocr_skip_page_with_native_text(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """Page with source='extracted' and non-empty text is not re-OCR'd."""
        from unittest.mock import patch, MagicMock

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        _core.cache.save_page_text(
            sample_pdf, 0, "native text here", source="extracted"
        )
        mock_worker = MagicMock(
            side_effect=lambda args: (args[1], "should not be called")
        )
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", mock_worker):
                pdf_read_pages(sample_pdf, "1", ocr=True)
        mock_worker.assert_not_called()

    def test_ocr_max_pages_limit_truncation(
        self, sample_pdf, isolated_server, monkeypatch
    ):
        """Requesting more than MAX_OCR_PAGES_LIMIT pages sets truncated_ocr."""
        from unittest.mock import patch
        from pdf_mcp.tools import read as read_tools

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")  # force sequential (no pickle)
        original = read_tools.MAX_OCR_PAGES_LIMIT
        read_tools.MAX_OCR_PAGES_LIMIT = 2
        try:
            with patch("pdf_mcp._core.check_tesseract_available"):
                with patch(
                    "pdf_mcp.tools.read._ocr_page_worker",
                    side_effect=lambda args: (args[1], "text"),
                ):
                    result = pdf_read_pages(sample_pdf, "1-5", ocr=True)
        finally:
            read_tools.MAX_OCR_PAGES_LIMIT = original
        assert result.get("truncated_ocr") is True
        assert len(result["pages"]) == 2

    def test_ocr_lang_passed_to_ocr_page(self, sample_pdf, isolated_server):
        """ocr_lang parameter is forwarded to _ocr_page_worker args."""
        from unittest.mock import patch

        captured = []

        def mock_worker(args):
            captured.append(args)
            return (args[1], "text")

        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", mock_worker):
                pdf_read_pages(sample_pdf, "1", ocr=True, ocr_lang="fra")
        assert len(captured) == 1
        # args = (local_path, page_num, ocr_lang, dpi, tessdata, full)
        assert captured[0][2] == "fra"

    def test_ocr_text_searchable_via_pdf_search(
        self, sample_pdf_scanned, isolated_server
    ):
        """OCR'd text is found by pdf_search after pdf_read_pages(ocr=True)."""
        from unittest.mock import patch

        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "the quick brown fox"),
            ):
                pdf_read_pages(sample_pdf_scanned, "1", ocr=True)
        result = pdf_search(sample_pdf_scanned, "fox", mode="keyword")
        assert result["total_matches"] >= 1

    def test_ocr_install_hint_uses_exact_winget_id(self, sample_pdf, isolated_server):
        from unittest.mock import patch

        with patch(
            "pdf_mcp._core.check_tesseract_available",
            side_effect=RuntimeError("Tesseract not found."),
        ):
            result = pdf_read_pages(sample_pdf, "1", ocr=True)
        assert "UB-Mannheim.TesseractOCR" in result["install_hint"]
        assert "TESSDATA_PREFIX" in result["install_hint"]


class TestPdfSearchSource:
    """Tests for source field on pdf_search matches (v1.10.0)."""

    def test_search_match_has_source_field(self, sample_pdf, isolated_server):
        """Each search match includes a 'source' field."""
        result = pdf_search(sample_pdf, "page", mode="keyword")
        assert len(result["matches"]) > 0
        for match in result["matches"]:
            assert "source" in match

    def test_search_match_source_extracted_for_native_text(
        self, sample_pdf, isolated_server
    ):
        """Matches from native extraction have source='extracted'."""
        pdf_read_pages(sample_pdf, "1-5")  # populates page_text with source='extracted'
        result = pdf_search(sample_pdf, "page", mode="keyword")
        for match in result["matches"]:
            assert match["source"] == "extracted"

    def test_search_match_source_ocr_for_ocr_text(
        self, sample_pdf_scanned, isolated_server
    ):
        """Matches from OCR'd pages have source='ocr'."""
        from pdf_mcp import _core

        _core.cache.save_page_text(
            sample_pdf_scanned, 0, "ocr content here", source="ocr"
        )
        result = pdf_search(sample_pdf_scanned, "ocr", mode="keyword")
        assert len(result["matches"]) > 0
        assert result["matches"][0]["source"] == "ocr"


class TestPdfSearchGranularityValidation:
    """Granularity parameter validation. Section-mode dispatch is tested
    in a later task (P-C2)."""

    def test_default_granularity_preserves_page_behaviour(
        self, sample_pdf, isolated_server
    ):
        # Calling without `granularity` should behave exactly as before:
        # returns page-mode shape with `matches`, `search_mode`, etc.
        result = pdf_search(sample_pdf, "Sample")
        assert "matches" in result
        assert "search_mode" in result
        # Should NOT contain section-mode keys
        assert "sections" not in result

    def test_invalid_granularity_returns_error(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "Sample", granularity="bogus")
        assert "error" in result
        assert "granularity" in result["error"].lower()

    def test_explicit_granularity_page_works(self, sample_pdf, isolated_server):
        # Explicit granularity="page" should work identically to default
        result = pdf_search(sample_pdf, "Sample", granularity="page")
        assert "matches" in result
        assert "sections" not in result


class TestPdfSearchSectionMode:
    """Section-mode dispatch: TOC-first index, BM25 ranking."""

    def test_returns_sections_shape(
        self, isolated_server, sample_pdf_with_toc_sections
    ):
        result = pdf_search(
            sample_pdf_with_toc_sections, "graph attention", granularity="section"
        )
        assert "sections" in result
        assert result["search_mode"] == "section"
        # No page-mode keys leak through
        assert "matches" not in result

    def test_returns_ranked_sections(
        self, isolated_server, sample_pdf_with_toc_sections
    ):
        result = pdf_search(
            sample_pdf_with_toc_sections, "graph attention", granularity="section"
        )
        sections = result["sections"]
        assert len(sections) >= 1
        # "Methods" body has the strongest match for "graph attention"
        assert sections[0]["title"] == "Methods"
        # Each section dict has the expected keys
        sec = sections[0]
        for key in ("section_id", "title", "start_page", "end_page", "score"):
            assert key in sec

    def test_dangling_bookmark_does_not_break_section_search(
        self, isolated_server, tmp_path
    ):
        """A bookmark with no destination raised IndexError(-2) out of the
        tool instead of returning sections (issue #82)."""
        path = tmp_path / "dangling.pdf"
        doc = pymupdf.open()
        for body in ("intro text", "cover note text", "graph attention body"):
            doc.new_page().insert_text((50, 100), body, fontsize=11)
        doc.set_toc([[1, "Intro", 1], [1, "Cover note", 2], [1, "Methods", 3]])
        xref = doc.get_outline_xrefs()[1]
        doc.xref_set_key(xref, "Dest", "null")
        doc.xref_set_key(xref, "A", "null")
        doc.save(str(path))
        doc.close()

        result = pdf_search(str(path), "graph attention", granularity="section")
        assert "error" not in result
        assert [s["title"] for s in result["sections"]] == ["Methods"]
        assert result["total_sections"] == 2

    def test_no_keyword_match_returns_empty_sections(
        self, isolated_server, sample_pdf_with_toc_sections
    ):
        result = pdf_search(
            sample_pdf_with_toc_sections,
            "zebra octopus xylophone",
            granularity="section",
        )
        assert result["sections"] == []
        assert result["search_mode"] == "section"

    def test_title_source_is_toc_when_pdf_has_toc(
        self, isolated_server, sample_pdf_with_toc_sections
    ):
        """title_source == "toc" for sections derived from PyMuPDF's TOC.

        Regression: an earlier implementation derived title_source from
        the cached pdf_metadata, which meant a pdf_search call BEFORE
        pdf_info populated the metadata cache would report
        title_source="heading_detected" on every match — even when
        derive_sections actually took the TOC path. The fix records
        title_source on the Section dataclass at detection time and
        persists it on the FTS row, so the field is correct regardless
        of call order.
        """
        # Call section search FIRST — pdf_info has not run yet, so the
        # metadata cache is empty for this path. The fix should still
        # report "toc" because derive_sections takes the TOC path.
        result = pdf_search(
            sample_pdf_with_toc_sections, "graph", granularity="section"
        )
        assert result["sections"], "fixture should produce matches"
        for sec in result["sections"]:
            assert "title_source" in sec
            assert sec["title_source"] == "toc"
            assert sec["title"] is not None

    def test_total_sections_reflects_indexed_count(
        self, isolated_server, sample_pdf_with_toc_sections
    ):
        result = pdf_search(
            sample_pdf_with_toc_sections, "graph", granularity="section"
        )
        # The fixture has 5 TOC entries -> 5 sections indexed
        assert result["total_sections"] == 5

    def test_caches_after_first_call(
        self, isolated_server, sample_pdf_with_toc_sections
    ):
        # First call populates the cache; second call should reuse it.
        # Both should return the same shape.
        r1 = pdf_search(sample_pdf_with_toc_sections, "graph", granularity="section")
        r2 = pdf_search(sample_pdf_with_toc_sections, "graph", granularity="section")
        assert r1["total_sections"] == r2["total_sections"]
        assert [s["title"] for s in r1["sections"]] == [
            s["title"] for s in r2["sections"]
        ]


class TestSearchResponseModelField:
    """pdf_search response includes model field on semantic/hybrid paths."""

    def _make_encode(self, dim: int = 4):
        def encode(texts, model_name="BAAI/bge-small-en-v1.5"):
            return np.ones((len(texts), dim), dtype=np.float32)

        def encode_query(text, model_name="BAAI/bge-small-en-v1.5"):
            return np.ones(dim, dtype=np.float32)

        return encode, encode_query

    def test_semantic_response_has_model_field(self, sample_pdf, isolated_server):
        """mode='semantic' response includes model field with configured model name."""
        from pdf_mcp.server import pdf_search

        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "test", mode="semantic")

        assert "model" in result
        assert result["model"] == "BAAI/bge-small-en-v1.5"

    def test_hybrid_response_has_model_field(self, sample_pdf, isolated_server):
        """mode='auto' with fastembed returns model field."""
        from pdf_mcp.server import pdf_search

        encode, encode_query = self._make_encode()

        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(sample_pdf, "test", mode="auto")

        if result.get("search_mode") == "hybrid":
            assert "model" in result
            assert result["model"] == "BAAI/bge-small-en-v1.5"

    def test_auto_mode_invalid_model_returns_error(self, sample_pdf, isolated_server):
        """mode='auto' with invalid model name propagates ValueError as error."""
        from pdf_mcp.server import pdf_search

        with patch(
            "pdf_mcp.embedder.check_available",
            side_effect=ValueError("Unknown embedding model 'bad-model'"),
        ):
            result = pdf_search(sample_pdf, "page", mode="auto")

        assert "error" in result


class TestCacheStatsEmbeddingModel:
    """pdf_cache_stats includes embedding_model field."""

    def test_cache_stats_has_embedding_model(self, isolated_server):
        """pdf_cache_stats response includes embedding_model key."""
        from pdf_mcp.server import pdf_cache_stats

        result = pdf_cache_stats()

        assert "embedding_model" in result
        assert result["embedding_model"] == "BAAI/bge-small-en-v1.5"


class TestExcerptStyle:
    """Tests for excerpt_style parameter in pdf_search."""

    def test_invalid_excerpt_style_returns_error(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "content", excerpt_style="bogus")
        assert "error" in result
        assert "excerpt_style" in result["error"]

    def test_default_excerpt_style_is_paragraph(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "content")
        assert result.get("excerpt_style") == "paragraph"

    def test_explicit_snippet_style(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "content", excerpt_style="snippet")
        assert "error" not in result

    def test_keyword_paragraph_excerpt_contains_query_terms(
        self, sample_pdf, isolated_server
    ):
        """Paragraph excerpt must contain at least one query term."""
        result = pdf_search(
            sample_pdf, "content", mode="keyword", excerpt_style="paragraph"
        )
        assert "error" not in result
        assert result["excerpt_style"] == "paragraph"
        assert len(result["matches"]) > 0
        for m in result["matches"]:
            assert "content" in m["excerpt"].lower()

    def test_paragraph_picks_correct_block_with_repeated_terms(self, isolated_server):
        """Regression: on a page with multiple blocks sharing a term,
        paragraph mode must pick the block with the MOST query-term
        overlap, not the first block on the page."""
        import tempfile
        import pymupdf
        from pathlib import Path

        doc = pymupdf.open()
        page = doc.new_page()
        # Block 0: shares "engineering" but not the distinguishing terms
        page.insert_text((50, 50), "Define the constructs of engineering.")
        # Block 1: the target — has "engineering" AND "best practices"
        page.insert_text(
            (50, 200),
            "Identify best practices for engineering improvement.",
        )
        # Block 2: unrelated
        page.insert_text((50, 350), "Unrelated content about cooking.")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc.save(f.name)
            doc.close()
            path = str(Path(f.name).resolve())
            try:
                result = pdf_search(
                    path,
                    "best practices engineering",
                    mode="keyword",
                    excerpt_style="paragraph",
                )
                assert "error" not in result
                assert len(result["matches"]) > 0
                excerpt = result["matches"][0]["excerpt"].lower()
                assert "best practices" in excerpt
            finally:
                unlink_quietly(path)

    def test_upgrade_deduplicates_same_block(self, isolated_server):
        """_upgrade_excerpts_to_paragraphs collapses matches in the same block."""
        import pymupdf
        from pdf_mcp.tools._search_common import _upgrade_excerpts_to_paragraphs
        import tempfile

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "alpha beta gamma delta")
        page.insert_text((50, 200), "epsilon zeta eta theta")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc.save(f.name)
            doc.close()
            doc2 = pymupdf.open(f.name)
            # Simulate two matches on page 1 whose snippets land in block 0
            fake_matches = [
                {"page": 1, "excerpt": "alpha beta", "score": 0.9, "position": 0},
                {"page": 1, "excerpt": "beta gamma", "score": 0.8, "position": 6},
            ]
            upgraded = _upgrade_excerpts_to_paragraphs(fake_matches, doc2, "alpha")
            # Both snippets are in block 0 → deduped to one match
            assert len(upgraded) == 1
            assert upgraded[0]["score"] == 0.9  # kept higher score
            doc2.close()
            unlink_quietly(f.name)

    def test_keyword_explicit_snippet_mode(self, sample_pdf, isolated_server):
        """Explicit snippet mode works and sets excerpt_style='snippet'."""
        result = pdf_search(
            sample_pdf, "content", mode="keyword", excerpt_style="snippet"
        )
        assert "error" not in result
        assert len(result["matches"]) > 0
        assert result.get("excerpt_style") == "snippet"

    @staticmethod
    def _make_encode(dim: int = 384):
        import numpy as np

        def encode(texts, model_name="BAAI/bge-small-en-v1.5"):
            result = np.zeros((len(texts), dim), dtype=np.float32)
            for i in range(len(texts)):
                result[i, i % dim] = 1.0
            return result

        def encode_query(text, model_name="BAAI/bge-small-en-v1.5"):
            v = np.zeros(dim, dtype=np.float32)
            v[0] = 1.0
            return v

        return encode, encode_query

    def test_semantic_paragraph_excerpt_contains_query_terms(
        self, sample_pdf, isolated_server
    ):
        """Semantic paragraph excerpt must contain at least one query term."""
        encode, encode_query = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(
                sample_pdf, "content", mode="semantic", excerpt_style="paragraph"
            )
            assert "error" not in result
            assert result.get("excerpt_style") == "paragraph"
            assert len(result["matches"]) > 0
            for m in result["matches"]:
                assert "content" in m["excerpt"].lower()

    def test_hybrid_paragraph_excerpt_contains_query_terms(
        self, sample_pdf, isolated_server
    ):
        """Hybrid paragraph excerpt must contain at least one query term."""
        encode, encode_query = self._make_encode()
        with (
            patch("pdf_mcp.embedder.check_available"),
            patch("pdf_mcp.embedder.encode", encode),
            patch("pdf_mcp.embedder.encode_query", encode_query),
        ):
            result = pdf_search(
                sample_pdf, "content", mode="auto", excerpt_style="paragraph"
            )
            assert "error" not in result
            assert result.get("excerpt_style") == "paragraph"
            for m in result["matches"]:
                assert "content" in m["excerpt"].lower()

    def test_python_fallback_paragraph_mode(self, isolated_server):
        """When FTS5 is unavailable, python fallback also supports paragraph mode."""
        import pymupdf
        from pathlib import Path

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "The quick brown fox jumps.")
        page.insert_text((50, 200), "Lazy dog sleeps all day.")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc.save(f.name)
            doc.close()
            path = str(Path(f.name).resolve())
            try:
                cache, _ = isolated_server
                orig = cache.fts_available
                cache.fts_available = False
                result = pdf_search(
                    path, "fox", mode="keyword", excerpt_style="paragraph"
                )
                cache.fts_available = orig
                assert "error" not in result
                if result["matches"]:
                    assert result.get("excerpt_style") == "paragraph"
            finally:
                unlink_quietly(path)

    def test_section_granularity_ignores_excerpt_style(
        self, sample_pdf, isolated_server
    ):
        """Section mode ignores excerpt_style — no error, no excerpt_style key."""
        result = pdf_search(
            sample_pdf, "content", granularity="section", excerpt_style="paragraph"
        )
        assert "error" not in result
        assert "excerpt_style" not in result

    def test_auto_keyword_fallback_paragraph_mode(self, sample_pdf, isolated_server):
        """Auto mode falling back to keyword still applies paragraph upgrade."""
        with patch("pdf_mcp.embedder.check_available", side_effect=ImportError):
            result = pdf_search(
                sample_pdf, "content", mode="auto", excerpt_style="paragraph"
            )
        assert "error" not in result
        assert result.get("search_mode") == "keyword"
        assert result.get("excerpt_style") == "paragraph"

    def test_hybrid_keyword_excerpt_anchors_block_selection(self, isolated_server):
        """In hybrid mode, keyword excerpt anchors paragraph to the
        block containing the FTS5 snippet, not the first block with
        the most token overlap."""
        from pdf_mcp.tools._search_common import _upgrade_excerpts_to_paragraphs
        import tempfile
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        # Block 0: has "alpha" but not "beta"
        page.insert_text((50, 50), "alpha concepts and constructs overview")
        # Block 1: has "alpha" AND "beta" — the FTS5 snippet came from here
        page.insert_text((50, 200), "alpha beta best practices for improvement")
        # Block 2: unrelated
        page.insert_text((50, 350), "unrelated content about cooking")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc.save(f.name)
            doc.close()
            doc2 = pymupdf.open(f.name)
            fake_matches = [
                {"page": 1, "excerpt": "alpha beta", "score": 0.9},
            ]
            upgraded = _upgrade_excerpts_to_paragraphs(
                fake_matches,
                doc2,
                "alpha",
                keyword_excerpts={0: "alpha beta"},
            )
            assert len(upgraded) == 1
            assert "beta" in upgraded[0]["excerpt"].lower()
            doc2.close()
            unlink_quietly(f.name)

    def test_keyword_excerpt_not_found_falls_back_to_token_overlap(
        self, isolated_server
    ):
        """When the FTS5 snippet doesn't appear verbatim in any block,
        falls back to get_best_paragraph_for_query."""
        from pdf_mcp.tools._search_common import _upgrade_excerpts_to_paragraphs
        import tempfile
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "alpha gamma delta")
        page.insert_text((50, 200), "epsilon zeta eta")
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc.save(f.name)
            doc.close()
            doc2 = pymupdf.open(f.name)
            fake_matches = [
                {"page": 1, "excerpt": "snippet", "score": 0.5},
            ]
            # keyword_excerpts has text that doesn't appear in any block
            upgraded = _upgrade_excerpts_to_paragraphs(
                fake_matches,
                doc2,
                "alpha gamma",
                keyword_excerpts={0: "nonexistent snippet text"},
            )
            assert len(upgraded) == 1
            # Falls back to token overlap — picks block with "alpha gamma"
            assert "alpha" in upgraded[0]["excerpt"].lower()
            doc2.close()
            unlink_quietly(f.name)

    def test_short_block_skipped_in_favor_of_body_paragraph(self, isolated_server):
        """Heading/caption blocks under the minimum-length floor are
        skipped; the picker retries with the floor and finds a
        substantive body block instead."""
        from pdf_mcp.tools._search_common import _upgrade_excerpts_to_paragraphs
        import tempfile
        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        # Block 0: short heading (< 80 chars) — has "attention"
        page.insert_text((50, 50), "Scaled Dot-Product Attention")
        # Block 1: body paragraph (> 80 chars) — also has "attention"
        page.insert_text(
            (50, 200),
            (
                "The attention mechanism computes a weighted sum of"
                " values based on the compatibility of a query with"
                " the corresponding keys using scaled dot products."
            ),
        )
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.close()  # see above: Windows open-handle rule
            doc.save(f.name)
            doc.close()
            doc2 = pymupdf.open(f.name)
            fake_matches = [
                {"page": 1, "excerpt": "attention", "score": 0.5},
            ]
            upgraded = _upgrade_excerpts_to_paragraphs(fake_matches, doc2, "attention")
            assert len(upgraded) == 1
            excerpt = upgraded[0]["excerpt"]
            # Must pick the body paragraph, not the heading
            assert len(excerpt) > 80
            assert "weighted sum" in excerpt.lower()
            doc2.close()
            unlink_quietly(f.name)


class TestSearchGeometry:
    """Paragraph-style pdf_search hits carry bbox/page_rect/clip evidence."""

    def test_search_paragraph_hit_has_geometry(self, isolated_server, tmp_path):
        pdf = tmp_path / "geo.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 200),
            "Revenue recognition follows the transfer of control to the "
            "customer over time as obligations are satisfied.",
            fontsize=11,
        )
        page.insert_text(
            (72, 500),
            "Unrelated second block about depreciation schedules and "
            "useful life estimates for fixed assets.",
            fontsize=11,
        )
        doc.save(str(pdf))
        doc.close()

        res = pdf_search(
            str(pdf),
            "revenue recognition control",
            mode="keyword",
            excerpt_style="paragraph",
        )
        hit = res["matches"][0]
        assert "bbox" in hit and len(hit["bbox"]) == 4
        assert "page_rect" in hit and hit["page_rect"] == [0.0, 0.0, 612.0, 792.0]
        assert "clip" in hit and len(hit["clip"]) == 4
        # clip is the server-computed fraction of bbox within page_rect
        assert hit["clip"] == _bbox_to_clip(hit["bbox"], hit["page_rect"])
        # bbox round-trips: clip region re-extracts the excerpt
        # (punctuation-normalized)
        d2 = pymupdf.open(str(pdf))
        clip_txt = d2[0].get_text(clip=pymupdf.Rect(hit["bbox"]))
        d2.close()

        def norm(s: str) -> str:
            return " ".join(s.lower().replace("-", " ").split())

        assert norm(hit["excerpt"])[:40] in norm(clip_txt)

    @pytest.mark.parametrize("mode", ["keyword", "semantic", "auto"])
    def test_search_geometry_all_modes(self, isolated_server, tmp_path, mode):
        if mode == "semantic":
            try:
                import fastembed  # noqa: F401
            except ImportError:
                pytest.skip("fastembed not installed")

        pdf = tmp_path / f"geo_{mode}.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 200),
            "Transformer models use scaled dot product attention "
            "across multiple heads in parallel.",
            fontsize=11,
        )
        page.insert_text(
            (72, 500),
            "Convolutional networks apply learned filters over "
            "local receptive fields of the input.",
            fontsize=11,
        )
        doc.save(str(pdf))
        doc.close()
        res = pdf_search(
            str(pdf),
            "scaled dot product attention",
            mode=mode,
            excerpt_style="paragraph",
        )
        assert res["matches"], f"no matches in {mode} mode"
        assert "bbox" in res["matches"][0]
        assert "clip" in res["matches"][0]

    def test_search_snippet_style_has_no_geometry(self, isolated_server, tmp_path):
        pdf = tmp_path / "snip.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 200),
            "Alpha beta gamma delta epsilon revenue recognition zeta eta " "theta.",
            fontsize=11,
        )
        doc.save(str(pdf))
        doc.close()
        res = pdf_search(
            str(pdf), "revenue recognition", mode="keyword", excerpt_style="snippet"
        )
        assert "bbox" not in res["matches"][0]
        assert "page_rect" not in res["matches"][0]
        assert "clip" not in res["matches"][0]

    def test_search_bbox_is_picked_block_not_first_term(
        self, isolated_server, tmp_path
    ):
        # Two blocks both contain "model"; picker should choose the
        # query-dense block and bbox must belong to THAT block.
        pdf = tmp_path / "multi.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        page.insert_text(
            (72, 150),
            "The model is mentioned here once briefly.",
            fontsize=11,
        )
        page.insert_text(
            (72, 500),
            "The language model was pretrained then the model was "
            "fine-tuned and the model was evaluated.",
            fontsize=11,
        )
        doc.save(str(pdf))
        doc.close()
        res = pdf_search(
            str(pdf),
            "model pretrained fine-tuned evaluated",
            mode="keyword",
            excerpt_style="paragraph",
        )
        hit = res["matches"][0]
        # bbox's vertical position should be the lower (second) block
        assert hit["bbox"][1] > 300

    def test_search_geometry_cjk(self, isolated_server, tmp_path):
        # Geometry is writing-direction-agnostic (bbox comes from the block
        # rect regardless of horizontal/vertical script), so a CJK block is
        # sufficient coverage; a separate vertical fixture would exercise the
        # same code path.
        pdf = tmp_path / "cjk.pdf"
        doc = pymupdf.open()
        page = doc.new_page(width=612, height=792)
        # CJK block with a distinctive term
        page.insert_text(
            (72, 200),
            "厚木基地 の 面積 と 歴史 について 説明 します。",
            fontsize=14,
            fontname="japan-s",
        )
        doc.save(str(pdf))
        doc.close()
        res = pdf_search(
            str(pdf), "厚木基地", mode="keyword", excerpt_style="paragraph"
        )
        assert res["matches"], "CJK keyword search returned no hits"
        hit = res["matches"][0]
        assert "bbox" in hit and len(hit["bbox"]) == 4
        assert hit["bbox"][2] > hit["bbox"][0] and hit["bbox"][3] > hit["bbox"][1]


class TestForceOcrAndScanHint:
    """force_ocr re-OCRs pages that have a text layer; the scan hint says when.

    Motivating case: a journal scan (Fisher 1936) whose embedded text was
    the vendor's poor OCR. ocr=True returned that layer unchanged.
    """

    def _force(self, path, worker):
        from unittest.mock import patch

        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch("pdf_mcp.tools.read._ocr_page_worker", worker):
                return pdf_read_pages(path, "1", force_ocr=True)

    def test_force_ocr_requests_full_ocr_and_records_source(
        self, raised_dot_table_pdf, isolated_server, monkeypatch
    ):
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        pdf_read_pages(raised_dot_table_pdf, "1")  # caches the text layer
        captured = []

        def worker(args):
            captured.append(args)
            return (args[1], "tesseract text")

        result = self._force(raised_dot_table_pdf, worker)
        # args = (local_path, page_num, ocr_lang, dpi, tessdata, full)
        assert captured and captured[0][5] is True
        page = result["pages"][0]
        assert page["source"] == "ocr"
        assert page["text"] == "tesseract text"
        rows = _core.cache.get_pages_source(raised_dot_table_pdf, [0], "eng")
        langs = _core.cache.get_pages_ocr_lang(raised_dot_table_pdf, [0], "eng")
        # The extracted row still wins a plain lookup; the OCR row sits
        # beside it under its language.
        assert rows[0] == "extracted" and langs[0] is None
        texts = _core.cache.get_pages_text(raised_dot_table_pdf, [0])
        assert texts[0] == "tesseract text"  # latest row, as pdf_search sees

    def test_force_ocr_ignores_cached_ocr_row(
        self, raised_dot_table_pdf, isolated_server, monkeypatch
    ):
        """ocr=True on a page with a text layer caches the LAYER as 'ocr';
        force_ocr must not serve that back."""
        from unittest.mock import patch

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "vendor layer 5-4"),
            ):
                pdf_read_pages(raised_dot_table_pdf, "1", ocr=True)
        calls = []

        def worker(args):
            calls.append(args)
            return (args[1], "fresh 5·4")

        result = self._force(raised_dot_table_pdf, worker)
        assert len(calls) == 1
        assert result["pages"][0]["text"] == "fresh 5·4"
        assert result["cache_hits"] == 0

    def test_hint_fires_on_scan_with_vendor_text_layer(
        self, raised_dot_table_vendor_ocr_pdf, isolated_server
    ):
        result = pdf_read_pages(raised_dot_table_vendor_ocr_pdf, "1")
        assert result["scan_text_layer_pages"] == [1]
        assert "force_ocr" in result["hint"]
        # content_trust still reads an invisible layer over a scan as an
        # OCR layer, not as hidden text.
        assert result["pages"][0]["hidden_text"] is False
        assert result["hidden_text_detected"] is False

    def test_hint_quiet_on_born_digital_pages(
        self, raised_dot_table_pdf, sample_pdf_with_images, isolated_server
    ):
        for path in (raised_dot_table_pdf, sample_pdf_with_images):
            result = pdf_read_pages(path, "1")
            assert "scan_text_layer_pages" not in result
            assert "hint" not in result

    def test_hint_quiet_on_scan_without_text_layer(
        self, raised_dot_table_scan_pdf, isolated_server
    ):
        result = pdf_read_pages(raised_dot_table_scan_pdf, "1")
        assert "scan_text_layer_pages" not in result

    def test_hint_absent_when_ocr_requested(
        self, raised_dot_table_vendor_ocr_pdf, isolated_server, monkeypatch
    ):
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        result = self._force(
            raised_dot_table_vendor_ocr_pdf,
            lambda args: (args[1], "Iris versicolor 5·4"),
        )
        assert result["pages"][0]["source"] == "ocr"
        assert "scan_text_layer_pages" not in result


class TestSuspectCells:
    """A scan's OCR layer: cells that break their decimal column are named.

    The fixture reproduces the error kinds in the publisher's OCR layer of
    Fisher (1936) Table I, where this check flagged 51 of 51 malformed cells
    and none of the 548 correct ones.
    """

    def test_flags_exactly_the_malformed_cells(
        self, fisher_scan_ocr_layer_pdf, isolated_server
    ):
        from tests.conftest import FISHER_FLAGGED

        result = pdf_read_pages(fisher_scan_ocr_layer_pdf, "1")
        cells = result["pages"][0]["suspect_cells"]
        assert {c["text"] for c in cells} == FISHER_FLAGGED
        for c in cells:
            assert c["expected"] == "9.9"
            assert all(0.0 <= v <= 1.0 for v in c["clip"])
        assert f"{len(FISHER_FLAGGED)} cells" in result["hint"]

    def test_hint_puts_the_render_before_force_ocr(
        self, fisher_scan_ocr_layer_pdf, isolated_server
    ):
        # force_ocr returned 0 of 600 values on the real Fisher scan, where
        # the stored layer had 548 exact: it must not read as the fix.
        hint = pdf_read_pages(fisher_scan_ocr_layer_pdf, "1")["hint"]
        assert hint.index("pdf_render_pages") < hint.index("force_ocr")
        assert "only if most of the text is unreadable" in hint

    def test_never_checks_born_digital_text(
        self, fisher_born_digital_garbled_pdf, isolated_server
    ):
        # Same garbled cells, printed: born-digital text is the truth.
        result = pdf_read_pages(fisher_born_digital_garbled_pdf, "1")
        assert "suspect_cells" not in result["pages"][0]
        assert "hint" not in result

    def test_absent_when_ocr_ran(
        self, fisher_scan_ocr_layer_pdf, isolated_server, monkeypatch
    ):
        from unittest.mock import patch

        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "5.1 4.9 4.7"),
            ):
                result = pdf_read_pages(fisher_scan_ocr_layer_pdf, "1", force_ocr=True)
        assert "suspect_cells" not in result["pages"][0]


class TestOcrParallelOrchestration:
    def _two_page_scanned(self, tmp_path):
        import base64
        import pymupdf

        png = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
        )
        path = str(tmp_path / "scanned2.pdf")
        doc = pymupdf.open()
        for _ in range(2):
            page = doc.new_page()
            page.insert_image(pymupdf.Rect(50, 50, 400, 600), stream=png)
        doc.save(path)
        doc.close()
        return path

    def test_ocr_failure_is_isolated_and_not_cached(
        self, isolated_server, tmp_path, monkeypatch
    ):
        cache_instance, _ = isolated_server
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")  # force sequential path
        path = self._two_page_scanned(tmp_path)

        from pdf_mcp import _core
        from pdf_mcp.tools import read as read_tools

        # No-op the Tesseract gate so this orchestration test runs in CI
        # without the binary; the worker is mocked anyway.
        monkeypatch.setattr(_core, "check_tesseract_available", lambda: None)
        monkeypatch.setattr(
            read_tools,
            "_ocr_page_worker",
            lambda args: (args[1], PageError("RuntimeError('ocr exploded')")),
        )

        result = pdf_read_pages(path, "1-2", ocr=True)
        assert "error" not in result
        sources = [p.get("source") for p in result["pages"]]
        assert sources == ["ocr_failed", "ocr_failed"]
        assert all(p["text"] == "" for p in result["pages"])
        # Failure must NOT be cached -> page source still absent.
        assert cache_instance.get_pages_source(path, [0, 1]) == {}

    def test_ocr_response_shape_unchanged(self, isolated_server, tmp_path, monkeypatch):
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        path = self._two_page_scanned(tmp_path)

        from pdf_mcp import _core
        from pdf_mcp.tools import read as read_tools

        # No-op Tesseract + mock the worker so the response-shape check runs in
        # CI without the binary or real OCR.
        monkeypatch.setattr(_core, "check_tesseract_available", lambda: None)
        monkeypatch.setattr(
            read_tools, "_ocr_page_worker", lambda args: (args[1], "ocr text")
        )

        result = pdf_read_pages(path, "1-2", ocr=True)
        assert set(["pages", "total_chars", "cache_hits", "cache_misses"]).issubset(
            result.keys()
        )
        assert len(result["pages"]) == 2

    def test_ocr_run_pages_bare_sentinel_is_isolated_and_not_cached(
        self, isolated_server, tmp_path, monkeypatch
    ):
        """run_pages itself (not the worker) can yield a bare PageError

        sentinel for a page it never ran (pool timeout/kill) rather than the
        worker's usual (page_num, payload) tuple. pdf_read_pages must consume
        that bare sentinel without raising, and treat it as an isolated,
        non-cached OCR failure — same contract as a worker-reported error.

        This guards the real zip/consumption code in server.py, not a
        reimplementation of it: if that loop ever regressed to
        `for pn, res in run_pages(...)` (unpacking each yielded item as a
        2-tuple), the unpack would TypeError on the bare PageError (not
        iterable). That TypeError is swallowed by the surrounding
        `except Exception` — which then silently falls back to sequential
        per-page `ocr_page()` calls — so the response shape alone would not
        catch the regression. The `ocr_page` call-count assertion below
        closes that gap: it fails if the fallback path was entered at all.
        """
        cache_instance, _ = isolated_server
        path = self._two_page_scanned(tmp_path)

        from pdf_mcp import _core
        from pdf_mcp.tools import read as read_tools
        from unittest.mock import MagicMock

        # No-op the Tesseract gate; run_pages itself is mocked below so no
        # real worker/pool involvement is needed.
        monkeypatch.setattr(_core, "check_tesseract_available", lambda: None)
        monkeypatch.setattr(
            read_tools,
            "run_pages",
            lambda *args, **kwargs: [PageError("timeout"), PageError("timeout")],
        )
        fallback_ocr_page = MagicMock(side_effect=AssertionError("should not run"))
        monkeypatch.setattr(read_tools, "ocr_page", fallback_ocr_page)

        result = pdf_read_pages(path, "1-2", ocr=True)

        assert "error" not in result
        sources = [p.get("source") for p in result["pages"]]
        assert sources == ["ocr_failed", "ocr_failed"]
        assert all(p["text"] == "" for p in result["pages"])
        # Failure must NOT be cached -> page source still absent, and the
        # call returned normally (bounded — no hang on the mocked pool).
        assert cache_instance.get_pages_source(path, [0, 1]) == {}
        # The bare sentinel must be consumed directly, never triggering the
        # except-Exception sequential fallback (which would call ocr_page()).
        fallback_ocr_page.assert_not_called()


class TestRenderParallelOrchestration:
    def _multi_page_pdf(self, tmp_path, n=3):
        import pymupdf

        path = str(tmp_path / f"render{n}.pdf")
        doc = pymupdf.open()
        for i in range(n):
            page = doc.new_page()
            page.insert_text((50, 50), f"Render page {i + 1}.")
        doc.save(path)
        doc.close()
        return path

    def test_render_failure_listed_and_not_cached(
        self, isolated_server, tmp_path, monkeypatch
    ):
        cache_instance, _ = isolated_server
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        path = self._multi_page_pdf(tmp_path, 2)

        from pdf_mcp.tools import read as read_tools

        monkeypatch.setattr(
            read_tools,
            "_render_page_worker",
            lambda args: (args[1], PageError("RuntimeError('render exploded')")),
        )

        result = pdf_read_pages(path, "1-2", render_dpi=72)
        assert "error" not in result
        assert result["render_failed_pages"] == [1, 2]
        # No render_id on failed pages
        assert all("render_id" not in p for p in result["pages"])
        # Failure not cached
        assert cache_instance.get_page_render(path, 0, 72) is None

    def test_render_success_shape_unchanged(
        self, isolated_server, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        path = self._multi_page_pdf(tmp_path, 2)
        result = pdf_read_pages(path, "1-2", render_dpi=72)
        assert "render_failed_pages" not in result  # absent when none failed
        assert all("render_id" in p for p in result["pages"])
        assert result["render_dpi_used"] == 72


class TestRenderPagesStaysSequential:
    def test_inline_cap_is_below_render_gate(self):
        # The 5-page inline cap must stay below the render gate, so
        # resolve_workers returns 1 (sequential) for any pdf_render_pages call.
        from pdf_mcp.tools import read as read_tools
        from pdf_mcp.tools import render as render_tools
        from pdf_mcp.parallel import resolve_workers

        assert render_tools.MAX_RENDER_INLINE_PAGES < read_tools._RENDER_PARALLEL_GATE
        assert (
            resolve_workers(
                render_tools.MAX_RENDER_INLINE_PAGES,
                read_tools._RENDER_PARALLEL_GATE,
                read_tools._MAX_PARALLEL_WORKERS,
            )
            == 1
        )


class TestRenderRealSpawnCorrectness:
    def _multi_page_pdf(self, tmp_path, n=4):
        import pymupdf

        path = str(tmp_path / f"spawn{n}.pdf")
        doc = pymupdf.open()
        for i in range(n):
            page = doc.new_page()
            page.insert_text((50, 50), f"Spawn render page {i + 1}.")
        doc.save(path)
        doc.close()
        return path

    def test_parallel_render_matches_sequential(
        self, isolated_server, tmp_path, monkeypatch
    ):
        from pdf_mcp.tools import read as read_tools

        # Lower the render gate so 4 pages actually spawn a real pool.
        monkeypatch.setattr(read_tools, "_RENDER_PARALLEL_GATE", 2)
        path = self._multi_page_pdf(tmp_path, 4)

        # Sequential baseline.
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        seq = pdf_read_pages(path, "1-4", render_dpi=72)

        # Clear renders so the parallel run recomputes, then go parallel.
        cache_instance, _ = isolated_server
        cache_instance.clear_all()
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "4")
        par = pdf_read_pages(path, "1-4", render_dpi=72)

        seq_ids = [p["render_id"] for p in seq["pages"]]
        par_ids = [p["render_id"] for p in par["pages"]]
        # Deterministic filenames (pdf_hash+page+dpi) -> identical ids + order.
        assert par_ids == seq_ids
        assert [p["render_size_bytes"] for p in par["pages"]] == [
            p["render_size_bytes"] for p in seq["pages"]
        ]


class TestNoCJKKeywordWarning:
    def test_no_cjk_keyword_warning_in_any_mode(self, sample_pdf, isolated_server):
        for mode in ("keyword", "semantic", "auto"):
            resp = pdf_search(sample_pdf, "厚木基地", mode=mode)
            assert "cjk_keyword_warning" not in resp


class TestEncodedLen:
    def test_matches_base64_formula(self):
        from pdf_mcp._core import _encoded_len

        for n in (0, 1, 2, 3, 4, 1000, 1001, 1002):
            raw = b"x" * n
            assert _encoded_len(raw) == len(base64.b64encode(raw))

    def test_budget_is_conservative(self):
        assert _core.RENDER_RESULT_BYTE_BUDGET == 900_000


class TestRenderClip:
    def test_clip_renders_inline_subregion(self, sample_pdf, isolated_server):
        result = pdf_render_pages(sample_pdf, "1", dpi=150, clip=[0.0, 0.0, 0.5, 0.5])
        summary = result[0]
        assert summary["clip"] == [0.0, 0.0, 0.5, 0.5]
        assert summary["pages_rendered"] == [1]
        block = result[1]
        assert block.meta["clip"] == [0.0, 0.0, 0.5, 0.5]
        assert block.meta["dpi"] == 150

    def test_clip_clamps_out_of_range(self, sample_pdf, isolated_server):
        result = pdf_render_pages(sample_pdf, "1", clip=[0.0, 0.0, 1.03, 1.0])
        summary = result[0]
        assert summary["clip"] == [0.0, 0.0, 1.0, 1.0]

    def test_clip_bad_length_errors(self, sample_pdf, isolated_server):
        result = pdf_render_pages(sample_pdf, "1", clip=[0.0, 0.0, 1.0])
        assert "error" in result[0]

    def test_clip_non_numeric_errors(self, sample_pdf, isolated_server):
        result = pdf_render_pages(sample_pdf, "1", clip=[0.0, 0.0, "x", 1.0])
        assert "error" in result[0]

    def test_clip_multipage_errors(self, sample_pdf_with_toc, isolated_server):
        result = pdf_render_pages(sample_pdf_with_toc, "1-2", clip=[0.0, 0.0, 0.5, 0.5])
        assert "error" in result[0]
        assert "hint" in result[0]

    def test_clip_zero_area_errors(self, sample_pdf, isolated_server):
        result = pdf_render_pages(sample_pdf, "1", clip=[0.5, 0.0, 0.5, 1.0])
        assert "error" in result[0]

    def test_clip_bypasses_render_cache(self, sample_pdf, isolated_server):
        from pdf_mcp import _core

        before = _core.cache.get_stats()["total_renders"]
        pdf_render_pages(sample_pdf, "1", clip=[0.0, 0.0, 0.5, 0.5])
        after = _core.cache.get_stats()["total_renders"]
        # no page_renders row written for the clip
        assert after == before


class TestClipEncodeCascade:
    def test_oversized_clip_falls_back_to_jpeg(self, isolated_server, big_scan_pdf):
        """A crop whose PNG misses the budget comes back as JPEG at the
        requested DPI instead of an oversized error. This is the escape hatch
        render_downsampled teaches, so it must not dead-end."""
        from pdf_mcp import server

        result = server.pdf_render_pages(
            big_scan_pdf, "1", dpi=200, clip=[0.0, 0.0, 1.0, 0.36]
        )
        summary = result[0]

        assert "render_oversized_pages" not in summary
        assert summary["pages_rendered"] == [1]
        assert summary["render_recompressed"] == [
            {"page": 1, "codec": "jpeg", "quality": 80, "lossy": True}
        ]
        assert result[1].mime_type == "image/jpeg"

    def test_small_clip_stays_png(self, isolated_server, big_scan_pdf):
        """A crop that fits losslessly must stay PNG."""
        from pdf_mcp import server

        result = server.pdf_render_pages(
            big_scan_pdf, "1", dpi=72, clip=[0.0, 0.0, 0.5, 0.2]
        )
        summary = result[0]

        assert "render_recompressed" not in summary
        assert result[1].mime_type == "image/png"

    def test_clip_dpi_is_never_reduced(self, isolated_server, big_scan_pdf):
        """Quality may drop; resolution may not. The caller asked for a
        specific region at a specific DPI."""
        from pdf_mcp import server

        result = server.pdf_render_pages(
            big_scan_pdf, "1", dpi=200, clip=[0.0, 0.0, 1.0, 0.36]
        )
        assert result[1].meta["dpi"] == 200
        assert "render_downsampled" not in result[0]


class TestRenderNativeDpiCap:
    def test_scan_page_is_not_rendered_above_native_dpi(
        self, isolated_server, scanned_page_pdf
    ):
        """A 144 DPI scan requested at 400 DPI renders at 144, not 400."""
        result = pdf_render_pages(scanned_page_pdf, "1", dpi=400)
        summary = result[0]

        assert summary["dpi_requested"] == 400
        assert summary["dpi_used"] == 144
        assert summary["native_dpi_cap"] == 144

    def test_text_page_is_not_capped(self, isolated_server, sample_pdf):
        result = pdf_render_pages(sample_pdf, "1", dpi=300)
        summary = result[0]

        assert summary["dpi_used"] == 300
        assert "native_dpi_cap" not in summary

    def test_clip_reports_native_dpi_cap(self, isolated_server, native_cap_257_pdf):
        """F8: a clip on a 257 DPI native page requested at 400 DPI must
        report native_dpi_cap in its summary, same as the whole-page path,
        rather than leaving dpi_used < dpi_requested unexplained."""
        result = pdf_render_pages(
            native_cap_257_pdf, "1", dpi=400, clip=[0.0, 0.0, 1.0, 0.36]
        )
        summary = result[0]

        assert summary["dpi_used"] == 257
        assert summary["dpi_requested"] == 400
        assert summary["native_dpi_cap"] == 257


class TestRenderEncodeCascade:
    def test_scan_inlines_jpeg_at_requested_dpi(self, isolated_server, big_scan_pdf):
        """A page whose PNG blows the budget comes back as JPEG at the
        REQUESTED dpi, not downsampled."""
        result = pdf_render_pages(big_scan_pdf, "1", dpi=200)
        summary, block = result[0], result[1]

        assert summary["pages_rendered"] == [1]
        assert "render_downsampled" not in summary
        assert len(summary["render_recompressed"]) == 1
        entry = summary["render_recompressed"][0]
        assert entry["page"] == 1
        assert entry["codec"] == "jpeg"
        assert entry["quality"] == 80
        assert entry["lossy"] is True
        assert entry["file_path_on_disk"].endswith(".png")
        assert Path(entry["file_path_on_disk"]).exists()
        assert block.mime_type == "image/jpeg"
        assert block.meta["dpi"] == 200
        assert block.meta["codec"] == "jpeg"

    def test_born_digital_page_stays_png(self, isolated_server, sample_pdf):
        """JPEG must never displace PNG on a page that fits as PNG."""
        result = pdf_render_pages(sample_pdf, "1", dpi=200)
        summary, block = result[0], result[1]

        assert "render_recompressed" not in summary
        assert block.mime_type == "image/png"
        assert block.meta["codec"] == "png"

    def test_budget_is_measured_in_base64_bytes(self, isolated_server, big_scan_pdf):
        """Guards the 1.33x unit trap: the inlined payload must fit the
        budget AFTER base64 expansion, not before."""
        import base64

        result = pdf_render_pages(big_scan_pdf, "1", dpi=200)
        block = result[1]
        assert len(base64.b64decode(block.data)) * 4 / 3 <= 900_000

    def test_multipage_call_downsamples_but_stays_jpeg(
        self, isolated_server, big_scan_pdf
    ):
        """Budget division still forces a DPI drop; the codec stays JPEG and
        the page is reported in BOTH lists."""
        result = pdf_render_pages(big_scan_pdf, "1-3", dpi=200)
        summary = result[0]

        downsampled_pages = [e["page"] for e in summary["render_downsampled"]]
        recompressed_pages = [e["page"] for e in summary["render_recompressed"]]
        assert 1 in downsampled_pages
        assert 1 in recompressed_pages
        entry = summary["render_downsampled"][0]
        assert entry["dpi_used"] < entry["dpi_requested"]


class TestFitDpiLadder:
    """`_fit_page_inline`'s DPI ladder must re-estimate from a real measured
    render each time it misses budget, not collapse straight to
    RENDER_DPI_MIN on the first near-miss.

    The fake `_render_page_at` below models a real measurement (a scanned
    page, `benchmark_data/.render_legibility_pdfs/scan-tutorial-1.pdf` at a
    180,000-byte per-page target, 5-page request, dpi=200): the single-shot
    sqrt estimate (187 DPI, JPEG q60) still misses budget by 1.3%
    (182,388 > 180,000 base64 bytes), while 180 DPI fits (169,268). The
    JPEG-vs-dpi curve is a power law fit through the two measured endpoints
    (200 DPI -> 205,696 bytes, 72 DPI -> 35,380 bytes), which is close
    enough to real JPEG behavior to reproduce the near-miss deterministically
    without depending on libjpeg's exact bytes.
    """

    _CURVE_K = 205696 / (200**1.723)
    _CURVE_P = 1.723

    @classmethod
    def _jpeg_q60_size(cls, dpi: int) -> int:
        raw = round(cls._CURVE_K * dpi**cls._CURVE_P)
        return (raw // 4) * 4  # keep it a clean base64-length multiple of 4

    @classmethod
    def _fake_render_page_at(cls, oversized_always: bool = False):
        def fake(local_path, doc, page_num, dpi, codec="png", quality=0):
            info = {"file_path_on_disk": "/fake/does-not-exist.png"}
            if codec == "png" or oversized_always:
                # A scan's PNG (or, for the floor-fallback test, everything)
                # always blows the budget: raw bytes, not base64.
                return info, b"\x00" * 5_000_000
            if quality == 80:
                # q80 misses too, at roughly the q60 curve times a constant
                # ringing overhead.
                size = round(cls._jpeg_q60_size(dpi) * 1.15)
                return info, b"\x00" * size
            # quality == 60 (lowest rung): the modeled curve.
            return info, b"\x00" * cls._jpeg_q60_size(dpi)

        return fake

    def test_near_miss_reestimates_instead_of_collapsing(self, monkeypatch):
        """The estimate landing a hair over target must cost one more
        render, not 6x the pixels. Regression for the 187-DPI-misses ->
        straight-to-72 collapse."""
        from pdf_mcp.tools import _render as render_impl

        monkeypatch.setattr(
            "pdf_mcp.tools._render._render_page_at", self._fake_render_page_at()
        )
        result = render_impl._fit_page_inline(
            "unused.pdf", None, 0, dpi=200, page_target=180_000
        )

        assert result["outcome"] == "inline"
        assert result["dpi_used"] > render_impl.RENDER_DPI_MIN * 1.5
        assert result["codec"] == "jpeg"

    def test_returned_page_always_fits_the_per_page_target(self, monkeypatch):
        """No matter how many ladder iterations it takes, the loop must
        never return a page over its byte budget."""
        from pdf_mcp.tools import _render as render_impl

        monkeypatch.setattr(
            "pdf_mcp.tools._render._render_page_at", self._fake_render_page_at()
        )
        page_target = 180_000
        result = render_impl._fit_page_inline(
            "unused.pdf", None, 0, dpi=200, page_target=page_target
        )

        assert result["outcome"] == "inline"
        assert result["encoded_len"] <= page_target

    def test_floor_fallback_still_works_when_nothing_above_fits(
        self, isolated_server, big_scan_pdf, monkeypatch
    ):
        """When even the ladder's re-estimates can't fit, the existing
        RENDER_DPI_MIN floor fallback must still produce a page (not
        oversized), constructed via a very small real byte budget rather
        than a synthetic huge fixture."""
        # 41k, not the historical 58k. The budget must sit just above
        # the floor render's base64 length and below every above-floor
        # rung: the backend's JPEG encoder produces ~30KB raw (~40.2KB
        # base64) at the 72dpi floor where PyMuPDF's produced more, so
        # at 58k a legitimate above-floor rung now fits, which exercises
        # the ladder rather than the floor fallback this test pins.
        monkeypatch.setattr("pdf_mcp._core.RENDER_RESULT_BYTE_BUDGET", 41_000)
        result = pdf_render_pages(big_scan_pdf, "1", dpi=300)
        summary = result[0]

        assert summary["pages_rendered"] == [1]
        ds = summary["render_downsampled"][0]
        assert ds["dpi_used"] == _core.RENDER_DPI_MIN


class TestNativeCapDownsampleSignal:
    """F3: a page is downsampled when it renders below the smaller of what
    was requested and what its OWN native raster can supply, never when it
    lands exactly on either ceiling."""

    def test_render_at_own_native_cap_is_not_downsampled(
        self, isolated_server, native_cap_257_pdf
    ):
        """Requesting below a page's own 257 DPI native cap, alone, renders
        at exactly the requested DPI and must not be flagged."""
        result = pdf_render_pages(native_cap_257_pdf, "1", dpi=200)
        summary = result[0]

        assert summary["pages_rendered"] == [1]
        assert summary["dpi_used"] == 200
        assert "render_downsampled" not in summary

    def test_sibling_page_native_cap_still_flags_the_higher_res_page(
        self, isolated_server, mixed_native_cap_pdf
    ):
        """Page 1 (400 DPI native) and page 2 (100 DPI native) requested
        together at 300 DPI: the cross-page min() pulls both down to 100.
        Page 1 had headroom of its own (up to 400) that the sibling ate
        into, so it must be flagged with a full render_downsampled entry.
        Page 2 rendered at exactly its own native cap and must not be."""
        result = pdf_render_pages(mixed_native_cap_pdf, "1-2", dpi=300)
        summary = result[0]

        assert summary["pages_rendered"] == [1, 2]
        assert summary["dpi_used"] == 100

        downsampled_pages = {e["page"]: e for e in summary["render_downsampled"]}
        assert 1 in downsampled_pages
        assert 2 not in downsampled_pages

        entry = downsampled_pages[1]
        assert entry["dpi_used"] == 100
        assert entry["dpi_requested"] == 300
        w, h = entry["pixels"]
        assert w > 0 and h > 0
        assert isinstance(entry["likely_illegible_for_fine_detail"], bool)

    def test_native_cap_alone_is_not_downsampled_but_explains_the_gap(
        self, isolated_server, native_cap_257_pdf
    ):
        """Requesting 400 DPI on a lone 257 DPI native page renders at 257
        because of the native cap, not the byte budget. That is not a
        degradation (nothing higher-resolution was available), so it must
        not appear in render_downsampled; native_dpi_cap in the summary
        explains the gap between requested and used DPI instead."""
        result = pdf_render_pages(native_cap_257_pdf, "1", dpi=400)
        summary = result[0]

        assert summary["dpi_used"] == 257
        assert summary["dpi_requested"] == 400
        assert summary["native_dpi_cap"] == 257
        assert "render_downsampled" not in summary


class TestDownsampledEntryContract:
    def _entry(self, path):
        from pdf_mcp import server

        summary = server.pdf_render_pages(path, "1-3", dpi=200)[0]
        return summary["render_downsampled"][0]

    def test_has_three_suggestions_with_clip_first(self, isolated_server, big_scan_pdf):
        entry = self._entry(big_scan_pdf)
        assert len(entry["suggestions"]) == 3
        assert entry["suggestions"][0].startswith("Render a specific region")
        assert "single page alone" in entry["suggestions"][1]
        assert "file_path_on_disk" in entry["suggestions"][2]

    def test_reports_pixels_not_just_dpi(self, isolated_server, big_scan_pdf):
        entry = self._entry(big_scan_pdf)
        w, h = entry["pixels"]
        assert w > 0 and h > 0
        assert isinstance(entry["likely_illegible_for_fine_detail"], bool)

    def test_suggested_clips_are_valid_fractions(self, isolated_server, big_scan_pdf):
        entry = self._entry(big_scan_pdf)
        assert len(entry["suggested_clips"]) == 3
        for x0, y0, x1, y1 in entry["suggested_clips"]:
            assert 0.0 <= x0 < x1 <= 1.0
            assert 0.0 <= y0 < y1 <= 1.0

    def test_suggested_clip_is_accepted_by_the_tool(
        self, isolated_server, big_scan_pdf
    ):
        """The suggested arguments must actually work when pasted back, at
        the original DPI. big_scan_pdf's raster is deliberately
        incompressible noise (to force the full-page downsample this class
        exercises), so a full-width band clip at 200 DPI still blows the PNG
        transport budget; the clip JPEG fallback (task 9) is what makes this
        inline instead of dead-ending in render_oversized_pages."""
        from pdf_mcp import server

        entry = self._entry(big_scan_pdf)
        result = server.pdf_render_pages(
            big_scan_pdf, "1", dpi=200, clip=entry["suggested_clips"][0]
        )
        assert "error" not in result[0]
        assert result[0]["pages_rendered"] == [1]
        assert len(result) == 2
        assert result[1].mime_type in ("image/png", "image/jpeg")

    def test_flag_set_when_far_below_native_resolution(
        self, isolated_server, big_scan_pdf, monkeypatch
    ):
        from pdf_mcp import server

        # A tight budget forces a much harder downsample than the plain
        # 3-page/900_000 split; the render lands well under half the
        # 1200 px native raster width (measured: 468px at this budget).
        monkeypatch.setattr("pdf_mcp._core.RENDER_RESULT_BYTE_BUDGET", 200_000)
        result = server.pdf_render_pages(big_scan_pdf, "1-3", dpi=200)
        entry = result[0]["render_downsampled"][0]
        assert entry["pixels"][0] < 600
        assert entry["likely_illegible_for_fine_detail"] is True

    def test_file_path_on_disk_points_at_the_lossless_png(
        self, isolated_server, big_scan_pdf
    ):
        entry = self._entry(big_scan_pdf)
        assert entry["file_path_on_disk"].endswith(".png")
        assert Path(entry["file_path_on_disk"]).exists()


# ---------------------------------------------------------------------------
# content_trust integration tests
# ---------------------------------------------------------------------------


def _make_pdf_with_hidden_text(path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "visible body paragraph text here", fontsize=12)
    page.insert_text(
        (72, 200), "white hidden secret content", fontsize=12, color=(1, 1, 1)
    )
    doc.save(str(path))
    doc.close()


def test_pdf_info_default_has_no_content_trust(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    res = pdf_info(str(p))
    assert "content_trust" not in res


def test_pdf_info_content_trust_flags_hidden(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    res = pdf_info(str(p), content_trust=True)
    ct = res["content_trust"]
    assert ct["suspicious"] is True
    assert ct["signals"]["white_on_white"] >= 1
    assert "spans" not in ct  # detail=False


def test_pdf_info_content_trust_detail_includes_spans(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    res = pdf_info(str(p), content_trust=True, detail=True)
    ct = res["content_trust"]
    assert ct["detail_included"] is True
    assert isinstance(ct["spans"], list) and ct["spans"]


def test_pdf_info_content_trust_is_cached(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    pdf_info(str(p), content_trust=True)
    # Second call should serve the persisted scan (still correct).
    res = pdf_info(str(p), content_trust=True)
    assert res["content_trust"]["suspicious"] is True


def test_pdf_info_content_trust_uses_configured_phrases(
    tmp_path, isolated_server, monkeypatch
):
    from pdf_mcp import _core
    from pdf_mcp.config import PDFConfig

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[content_trust]\ninjection_phrases = ["purchase the premium plan"]\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(_core, "pdf_config", PDFConfig(config_path=cfg_path))

    p = tmp_path / "hidden_promo.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    tw = pymupdf.TextWriter(page.rect)
    tw.append((72, 100), "purchase the premium plan immediately")
    tw.write_text(page, render_mode=3)  # invisible render mode
    doc.save(str(p))
    doc.close()

    res = pdf_info(str(p), content_trust=True)
    # "purchase the premium plan" is NOT a built-in; only the config makes it
    # count, proving config flows config -> server -> summarize -> count.
    assert res["content_trust"]["injection_in_hidden"] >= 1


def test_pdf_info_content_trust_malformed_config_degrades_gracefully(
    tmp_path, isolated_server, monkeypatch
):
    """Malformed injection_phrases config must surface as an error block,
    not raise — the never-raise contract for _content_trust_block."""
    from pdf_mcp import _core
    from pdf_mcp.config import PDFConfig

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        '[content_trust]\ninjection_phrases = "not a list"\n', encoding="utf-8"
    )
    monkeypatch.setattr(_core, "pdf_config", PDFConfig(config_path=cfg_path))

    p = tmp_path / "simple.pdf"
    _make_pdf_with_hidden_text(p)

    res = pdf_info(str(p), content_trust=True)
    ct = res["content_trust"]
    assert "error" in ct, "malformed config must produce an error key"
    assert ct["suspicious"] is False


# ---------------------------------------------------------------------------
# Task 6: read-path hidden_text flag
# ---------------------------------------------------------------------------


def test_read_pages_flags_hidden_text(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    res = pdf_read_pages(str(p), "1")
    assert res["hidden_text_detected"] is True
    assert res["pages"][0]["hidden_text"] is True


def test_read_pages_clean_pdf_not_flagged(tmp_path, isolated_server):
    p = tmp_path / "c.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "ordinary visible text body", fontsize=12)
    doc.save(str(p))
    doc.close()
    res = pdf_read_pages(str(p), "1")
    assert res["hidden_text_detected"] is False
    assert res["pages"][0]["hidden_text"] is False


def test_read_pages_flag_is_cached(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    pdf_read_pages(str(p), "1")
    res = pdf_read_pages(str(p), "1")  # cache hit
    assert res["cache_hits"] >= 1
    assert res["pages"][0]["hidden_text"] is True


def test_read_all_flags_hidden_text(tmp_path, isolated_server):
    p = tmp_path / "h.pdf"
    _make_pdf_with_hidden_text(p)
    res = pdf_read_all(str(p))
    assert res["hidden_text_detected"] is True


def test_bbox_to_clip_zero_origin():
    # Letter page, origin (0,0)
    clip = _bbox_to_clip([153.0, 396.0, 459.0, 594.0], [0.0, 0.0, 612.0, 792.0])
    assert clip == [0.25, 0.5, 0.75, 0.75]


def test_bbox_to_clip_nonzero_origin():
    # MANDATORY: proves the origin subtraction. Without it, a non-zero
    # MediaBox origin yields wrong fractions and every crop is off.
    # page rect origin (100, 200), size 612x792
    clip = _bbox_to_clip([253.0, 596.0, 559.0, 794.0], [100.0, 200.0, 712.0, 992.0])
    assert clip == [0.25, 0.5, 0.75, 0.75]


def test_bbox_to_clip_clamps_and_rounds():
    clip = _bbox_to_clip([-10.0, -10.0, 700.0, 900.0], [0.0, 0.0, 612.0, 792.0])
    assert clip == [0.0, 0.0, 1.0, 1.0]


def test_read_pages_page_rect_and_image_clip(isolated_server, sample_pdf_with_images):
    from pdf_mcp import server

    res = server.pdf_read_pages(sample_pdf_with_images, "1")
    page = res["pages"][0]
    assert "page_rect" in page and len(page["page_rect"]) == 4
    img = page["images"][0]
    assert "bbox" in img
    assert "clip" in img
    assert img["clip"] == _bbox_to_clip(img["bbox"], page["page_rect"])


def test_read_pages_table_bbox_and_clip(isolated_server, tmp_path):
    import pymupdf
    from pdf_mcp import server

    pdf = tmp_path / "tbl.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    # a simple ruled table PyMuPDF find_tables can detect
    page.insert_text((72, 100), "Q1\tQ2\tQ3")
    page.draw_line((72, 90), (300, 90))
    page.draw_line((72, 130), (300, 130))
    for x in (72, 148, 224, 300):
        page.draw_line((x, 90), (x, 130))
    doc.save(str(pdf))
    doc.close()

    res = server.pdf_read_pages(str(pdf), "1")
    page0 = res["pages"][0]
    if page0["tables"]:  # detection is heuristic; only assert when found
        t = page0["tables"][0]
        assert "bbox" in t
        assert "clip" in t
        assert t["clip"] == _bbox_to_clip(t["bbox"], page0["page_rect"])


def test_search_clip_renders_region(isolated_server, tmp_path):
    from pdf_mcp import server
    import pymupdf

    pdf = tmp_path / "e2e.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (72, 300),
        "Distinctive marker phrase greppable target "
        "sitting in the middle of the page body.",
        fontsize=12,
    )
    doc.save(str(pdf))
    doc.close()

    hit = server.pdf_search(
        str(pdf),
        "distinctive marker phrase greppable",
        mode="keyword",
        excerpt_style="paragraph",
    )["matches"][0]
    out = server.pdf_render_pages(str(pdf), pages="1", clip=hit["clip"])
    assert isinstance(out, list) and out
    assert "error" not in out[0]


def test_clip_arg_coerces_json_string_at_type_level():
    # The _ClipArg type coerces a stringified array to a real list, so a
    # client that stringifies the argument still validates.
    from pydantic import TypeAdapter

    from pdf_mcp.tools._render import _ClipArg

    ta = TypeAdapter(_ClipArg)
    assert ta.validate_python("[0.1, 0.2, 0.3, 0.4]") == [0.1, 0.2, 0.3, 0.4]
    assert ta.validate_python([0.1, 0.2]) == [0.1, 0.2]  # real list still ok
    assert ta.validate_python(None) is None


def test_clip_schema_still_advertises_array():
    # Coercion must not degrade the published schema: compliant clients must
    # still see clip typed as array|null, not a bare untyped default.
    import asyncio

    from pdf_mcp import server

    async def _schema():
        t = await server.mcp.get_tool("pdf_render_pages")
        return getattr(t, "parameters", None) or getattr(t, "inputSchema", None)

    props = asyncio.run(_schema())["properties"]["clip"]
    variants = props.get("anyOf", [props])
    assert any(v.get("type") == "array" for v in variants), props


def test_render_clip_accepts_stringified_array_at_mcp_boundary(
    isolated_server, tmp_path
):
    # A client that stringifies the array arg (observed in the wild) must not
    # get a hard ValidationError — the paste-the-clip loop has to survive it.
    import asyncio

    import pymupdf

    from pdf_mcp import server

    pdf = tmp_path / "clip_str.pdf"
    doc = pymupdf.open()
    doc.new_page(width=612, height=792).insert_text((72, 200), "hello target")
    doc.save(str(pdf))
    doc.close()

    async def _call():
        t = await server.mcp.get_tool("pdf_render_pages")
        return await t.run(
            {"path": str(pdf), "pages": "1", "clip": "[0.1, 0.1, 0.5, 0.5]"}
        )

    result = asyncio.run(_call())  # must not raise ValidationError
    assert result is not None


def test_geometry_on_shifted_mediabox_pdf(isolated_server, tmp_path):
    # A PDF whose MediaBox has a non-zero origin: PyMuPDF normalizes page.rect
    # to (0,0) and reports get_text bboxes in that same normalized space, so
    # the whole pipeline (bbox -> page_rect -> clip -> render) stays correct.
    # This is the end-to-end backing for the coordinate-convention design; the
    # raw origin-subtraction math is unit-tested in test_bbox_to_clip_*.
    from pdf_mcp import server

    pdf = tmp_path / "shifted.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (150, 300),
        "ORIGINSHIFT distinctive marker paragraph block with enough words "
        "to be a real body paragraph here.",
        fontsize=12,
    )
    doc.xref_set_key(page.xref, "MediaBox", "[100 200 712 992]")
    doc.save(str(pdf))
    doc.close()

    # Confirm the fixture really has a non-zero MediaBox origin...
    check = pymupdf.open(str(pdf))
    assert check[0].mediabox.x0 == 100 and check[0].mediabox.y0 == 200
    # ...yet PyMuPDF normalizes page.rect to origin (0,0).
    assert check[0].rect.x0 == 0 and check[0].rect.y0 == 0
    check.close()

    hit = server.pdf_search(
        str(pdf),
        "ORIGINSHIFT distinctive marker paragraph",
        mode="keyword",
        excerpt_style="paragraph",
    )["matches"][0]

    assert hit["page_rect"] == [0.0, 0.0, 612.0, 792.0]
    assert hit["clip"] == _bbox_to_clip(hit["bbox"], hit["page_rect"])

    # bbox faithfully frames the excerpt in the normalized space
    d2 = pymupdf.open(str(pdf))
    clip_txt = d2[0].get_text(clip=pymupdf.Rect(hit["bbox"]))
    d2.close()
    assert "ORIGINSHIFT" in clip_txt

    # the emitted clip renders without error
    out = server.pdf_render_pages(str(pdf), pages="1", clip=hit["clip"])
    assert isinstance(out, list) and "error" not in out[0]


class TestPdfCorpusWarm:
    def test_warms_directory(self, corpus_dir, isolated_server):
        result = pdf_corpus_warm(str(corpus_dir))
        assert "error" not in result
        assert result["corpus_size"] == 3
        assert result["warmed_this_call"] == 3
        assert result["unprocessed"] == []
        assert result["budget_exhausted"] is False
        assert {d["status"] for d in result["docs"]} == {"warmed"}

    def test_second_call_all_cached(self, corpus_dir, isolated_server):
        pdf_corpus_warm(str(corpus_dir))
        result = pdf_corpus_warm(str(corpus_dir))
        assert result["warmed_this_call"] == 0
        # Cached docs are counted, not listed (issue #86).
        assert result["docs"] == []
        assert result["cached_docs"] == 3
        assert result["cached_without_embeddings"] == 3
        assert result["warm_complete"] is True

    def test_detail_lists_cached_rows(self, corpus_dir, isolated_server):
        pdf_corpus_warm(str(corpus_dir))
        result = pdf_corpus_warm(str(corpus_dir), detail=True)
        assert len(result["docs"]) == 3
        assert {d["status"] for d in result["docs"]} == {"cached"}
        assert result["cached_docs"] == 3

    def test_resume_lists_only_what_this_call_changed(
        self, corpus_dir, isolated_server
    ):
        """A 500-doc warm returned a row per doc on each of its 37 calls
        (3.7 MB in all); a resume call now lists only the docs it warmed."""
        pdf_corpus_warm([str(corpus_dir / "alpha.pdf")])
        result = pdf_corpus_warm(str(corpus_dir))
        assert sorted(Path(d["path"]).name for d in result["docs"]) == [
            "bravo.pdf",
            "charlie.pdf",
        ]
        assert {d["status"] for d in result["docs"]} == {"warmed"}
        assert result["cached_docs"] == 1
        assert result["corpus_size"] == 3

    def test_missing_directory_inline_error(self, isolated_server):
        result = pdf_corpus_warm("/nonexistent-dir-for-corpus")
        assert "error" in result
        assert "hint" in result

    def test_text_warm_reports_embeddings_cache_state(
        self, corpus_dir, isolated_server
    ):
        """A text-only warm reports per-doc embeddings_cached from actual
        cache state (no fastembed needed for the check), so a client can
        decide whether an embeddings pass is required."""
        result = pdf_corpus_warm(str(corpus_dir))
        assert all(d["embeddings_cached"] is False for d in result["docs"])
        assert all("embeddings" not in d for d in result["docs"])

    def test_list_mode_reports_skipped(self, corpus_dir, tmp_path, isolated_server):
        result = pdf_corpus_warm(
            [str(corpus_dir / "alpha.pdf"), str(tmp_path / "ghost.pdf")]
        )
        assert result["corpus_size"] == 1
        assert len(result["skipped"]) == 1
        assert "not found" in result["skipped"][0]["reason"]


CORPUS_ENVELOPE_KEYS = {
    "docs",
    "unprocessed",
    "skipped",
    "corpus_size",
    "warmed_this_call",
    "budget_exhausted",
    "warm_complete",
    "unwarmed",
}


class TestPdfCorpusOverview:
    def test_over_cap_error_lists_folder(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        monkeypatch.setattr("pdf_mcp.corpus.CORPUS_MAX_FILES", 2)
        result = pdf_corpus_overview(str(corpus_dir))
        assert result["error"] == "Corpus has 3 PDFs, above the 2-file cap"
        assert result["root"] == str(corpus_dir.resolve())
        assert result["files"] == ["alpha.pdf", "bravo.pdf", "charlie.pdf"]
        assert result["files_truncated"] is False
        assert "subfolders" not in result
        assert "docs" not in result

    def test_cards_for_all_docs(self, corpus_dir, isolated_server):
        result = pdf_corpus_overview(str(corpus_dir))
        assert "error" not in result
        assert len(result["docs"]) == 3
        card = result["docs"][0]
        assert set(card.keys()) == {
            "path",
            "title",
            "pages",
            "toc_top",
            "has_toc",
            "text_coverage",
            "about",
            "size_bytes",
            "from_cache",
        }
        paths = [c["path"] for c in result["docs"]]
        assert paths == sorted(paths)

    def test_second_call_from_cache(self, corpus_dir, isolated_server):
        pdf_corpus_overview(str(corpus_dir))
        result = pdf_corpus_overview(str(corpus_dir))
        assert result["warmed_this_call"] == 0
        assert all(c["from_cache"] for c in result["docs"])

    def test_envelope_parity_with_warm(self, corpus_dir, isolated_server):
        warm = pdf_corpus_warm(str(corpus_dir))
        overview = pdf_corpus_overview(str(corpus_dir))
        search = pdf_corpus_search(str(corpus_dir), "budget", mode="keyword")
        assert CORPUS_ENVELOPE_KEYS <= set(warm.keys())
        assert CORPUS_ENVELOPE_KEYS <= set(overview.keys())
        # search returns `matches`, not `docs`; the rest of the envelope
        # is shared.
        assert (CORPUS_ENVELOPE_KEYS - {"docs"}) <= set(search.keys())

    def test_completeness_is_reported_by_every_corpus_tool(
        self, corpus_dir, isolated_server
    ):
        """A file the corpus could not deliver keeps every corpus tool's
        `warm_complete` false. Search matters most: its ranking is
        computed over whatever is warm, so a silent hole reads as a
        clean, wrong result rather than as an error."""
        (corpus_dir / "corrupt.pdf").write_bytes(b"not a real pdf")
        for result in (
            pdf_corpus_warm(str(corpus_dir)),
            pdf_corpus_overview(str(corpus_dir)),
            pdf_corpus_search(str(corpus_dir), "budget", mode="keyword"),
        ):
            assert result["warm_complete"] is False
            assert result["unwarmed"] == 1

        (corpus_dir / "corrupt.pdf").unlink()
        for result in (
            pdf_corpus_warm(str(corpus_dir)),
            pdf_corpus_overview(str(corpus_dir)),
            pdf_corpus_search(str(corpus_dir), "budget", mode="keyword"),
        ):
            assert result["warm_complete"] is True
            assert result["unwarmed"] == 0

    def test_metadata_invalidated_during_call_is_skipped_not_raised(
        self, corpus_dir, isolated_server
    ):
        """cache.get_metadata(path) can return None if the file's mtime
        changes between warm_docs validating it and the card build. The
        tool must route that doc to `skipped` instead of crashing.

        warm_docs' own verification pass now catches this first (it
        re-reads every row it is about to report), so the reason comes
        from there; the card loop keeps its own guard for the narrower
        window between that check and the card build."""
        test_cache, _ = isolated_server
        pdf_corpus_overview(str(corpus_dir))

        target_path = str(corpus_dir / "alpha.pdf")
        original_get_metadata = test_cache.get_metadata

        def flaky_get_metadata(path):
            if path == target_path:
                return None
            return original_get_metadata(path)

        test_cache.get_metadata = flaky_get_metadata

        result = pdf_corpus_overview(str(corpus_dir))

        assert "error" not in result
        skipped_paths = {s["path"]: s["reason"] for s in result["skipped"]}
        assert skipped_paths[target_path] in (
            "warmed but not readable back from cache",
            "cache invalidated during call",
        )
        card_paths = [c["path"] for c in result["docs"]]
        assert target_path not in card_paths
        assert len(result["docs"]) == 2
        # And the caller is told the corpus is not fully warm.
        assert result["warm_complete"] is False
        assert result["unwarmed"] == 1

    def test_cards_carry_about(self, corpus_dir, isolated_server, monkeypatch):
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        pdf_corpus_warm(str(corpus_dir), embeddings=True)
        result = pdf_corpus_overview(str(corpus_dir))
        assert all(isinstance(c["about"], list) for c in result["docs"])
        assert any("budget" in c["about"] for c in result["docs"])

    def test_about_is_empty_list_without_profiles(self, corpus_dir, isolated_server):
        result = pdf_corpus_overview(str(corpus_dir))
        assert all(c["about"] == [] for c in result["docs"])


class TestPdfCorpusSearchKeyword:
    def test_cross_doc_keyword_hits_with_provenance(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="keyword")
        assert "error" not in result
        assert result["search_mode"] == "keyword"
        assert result["total_matches"] == len(result["matches"]) > 0
        paths = {m["path"] for m in result["matches"]}
        assert len(paths) >= 2  # "budget" appears in every corpus doc
        for m in result["matches"]:
            assert m["page"] >= 1 and "excerpt" in m and "doc_title" in m

    def test_hit_fieldset_is_single_doc_plus_provenance(
        self, corpus_dir, isolated_server
    ):
        single = pdf_search(
            str(corpus_dir / "alpha.pdf"),
            "budget",
            mode="keyword",
            excerpt_style="snippet",
        )
        multi = pdf_corpus_search(
            str(corpus_dir), "budget", mode="keyword", excerpt_style="snippet"
        )
        single_fields = set(single["matches"][0].keys())
        multi_fields = set(multi["matches"][0].keys())
        assert multi_fields == single_fields | {"path", "doc_title"}

    def test_doc_match_counts_and_coverage(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="keyword")
        # every doc that produced a match is counted, with a positive count
        for m in result["matches"]:
            assert result["doc_match_counts"][m["path"]] >= 1
        assert result["coverage"] == {"searched": 3, "corpus": 3}

    def test_empty_query_inline_error(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(str(corpus_dir), "   ", mode="keyword")
        assert "error" in result

    def test_no_hits_returns_empty_not_error(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(str(corpus_dir), "zzzqqqxyzzy", mode="keyword")
        assert result["matches"] == [] and result["total_matches"] == 0

    def test_paragraph_style_carries_geometry(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(
            str(corpus_dir), "budget", mode="keyword", excerpt_style="paragraph"
        )
        assert result["matches"]
        geo = [m for m in result["matches"] if "bbox" in m]
        assert geo and all("clip" in m and "page_rect" in m for m in geo)


class TestPdfCorpusSearchDocTitle:
    """doc_title falls back to the filename stem when PDF metadata has
    no usable title, so hits stay readable for clients rendering them."""

    def test_missing_metadata_title_falls_back_to_stem(
        self, corpus_dir, isolated_server
    ):
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="keyword")
        assert result["matches"]
        for m in result["matches"]:
            assert m["doc_title"] == Path(m["path"]).stem

    def test_real_metadata_title_wins_over_stem(self, tmp_path, isolated_server):
        d = tmp_path / "titled_corpus"
        d.mkdir()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Report section 1. The quarterly budget grew.")
        page.insert_text((50, 300), "Second block. Budget details and notes.")
        doc.set_metadata({"title": "Quarterly Report FY2026"})
        doc.save(str(d / "q4.pdf"))
        doc.close()
        result = pdf_corpus_search(str(d), "budget", mode="keyword")
        assert result["matches"]
        assert result["matches"][0]["doc_title"] == "Quarterly Report FY2026"

    def test_placeholder_metadata_title_falls_back_to_stem(
        self, tmp_path, isolated_server
    ):
        d = tmp_path / "placeholder_corpus"
        d.mkdir()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Report section 1. The quarterly budget grew.")
        page.insert_text((50, 300), "Second block. Budget details and notes.")
        doc.set_metadata({"title": "Untitled 3"})
        doc.save(str(d / "annual-report.pdf"))
        doc.close()
        result = pdf_corpus_search(str(d), "budget", mode="keyword")
        assert result["matches"]
        assert result["matches"][0]["doc_title"] == "annual-report"


class TestPdfCorpusSearchSemanticAuto:
    @staticmethod
    def _fake_embedder(monkeypatch):
        import numpy as np
        import pdf_mcp.embedder as emb

        def fake_check(model):
            return None

        def fake_encode(texts, model):
            # deterministic unit vectors: dim0 weighted by "budget" count
            out = []
            for t in texts:
                v = np.zeros(4, dtype=np.float32)
                v[0] = 1.0 + t.lower().count("budget")
                v[1] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        def fake_encode_query(text, model):
            v = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
            return v / np.linalg.norm(v)

        monkeypatch.setattr(emb, "check_available", fake_check)
        monkeypatch.setattr(emb, "encode", fake_encode)
        monkeypatch.setattr(emb, "encode_query", fake_encode_query)

    def test_semantic_mode_confidence_signals(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="semantic")
        assert "error" not in result
        assert result["search_mode"] == "semantic"
        assert result["confidence_threshold"] == 0.65
        assert all("low_confidence" in m for m in result["matches"])
        assert all("score" in m for m in result["matches"])
        assert not any("semantic_score" in m for m in result["matches"])
        assert "all_results_low_confidence" in result
        assert result["total_matches"] == len(result["matches"])

    def test_semantic_hit_fieldset_matches_single_doc_plus_provenance(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        single = pdf_search(
            str(corpus_dir / "alpha.pdf"),
            "budget",
            mode="semantic",
            excerpt_style="snippet",
        )
        multi = pdf_corpus_search(
            str(corpus_dir), "budget", mode="semantic", excerpt_style="snippet"
        )
        single_fields = set(single["matches"][0].keys())
        multi_fields = set(multi["matches"][0].keys())
        assert multi_fields == single_fields | {"path", "doc_title"}

    def test_auto_mode_fuses_and_reports_hybrid(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert result["search_mode"] == "hybrid"
        assert result["matches"]
        for m in result["matches"]:
            assert "score" in m
            assert "semantic_score" in m
            assert "low_confidence" in m
        assert "all_results_low_confidence" in result
        assert result["confidence_threshold"] == 0.65

    def test_auto_degrades_without_fastembed(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        import pdf_mcp.embedder as emb

        def boom(model):
            raise ImportError("fastembed not installed")

        monkeypatch.setattr(emb, "check_available", boom)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert result["search_mode"] == "keyword"
        assert result["semantic_unavailable"] is True

    def test_semantic_mode_error_without_fastembed(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        import pdf_mcp.embedder as emb

        def boom(model):
            raise ImportError("fastembed not installed")

        monkeypatch.setattr(emb, "check_available", boom)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="semantic")
        assert "error" in result

    def test_semantic_mode_returns_inline_error_when_encode_query_dies(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        """mode='semantic' has no keyword fallback, so a remote backend
        dying mid-session (PR #47 review item 4) must surface as an inline
        {"error": ...} rather than an uncaught RemoteEmbeddingError."""
        import pdf_mcp.embedder as emb
        from pdf_mcp.remote_embedder import RemoteEmbeddingError

        def boom(text, model):
            raise RemoteEmbeddingError("endpoint unreachable")

        monkeypatch.setattr(emb, "check_available", lambda model: None)
        monkeypatch.setattr(emb, "encode_query", boom)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="semantic")
        assert "error" in result
        assert "endpoint unreachable" in result["error"]

    def test_auto_mode_degrades_to_keyword_when_encode_query_dies(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        """mode='auto' falls back to the keyword-only response (like a
        missing fastembed) instead of raising, when encode_query() fails
        mid-session."""
        import pdf_mcp.embedder as emb
        from pdf_mcp.remote_embedder import RemoteEmbeddingError

        self._fake_embedder(monkeypatch)

        def boom(text, model):
            raise RemoteEmbeddingError("endpoint unreachable")

        monkeypatch.setattr(emb, "encode_query", boom)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert result["search_mode"] == "keyword"
        assert result["semantic_unavailable"] is True
        assert "endpoint unreachable" in result["semantic_unavailable_reason"]

    def test_hybrid_carries_doc_arm_fields(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert result["search_mode"] == "hybrid"
        cov = result["doc_profile_coverage"]
        assert cov == {"profiled": 3, "searched": 3}
        for m in result["matches"]:
            assert "doc_score" in m
            assert m["doc_score"] is None or isinstance(m["doc_score"], float)
        assert any(m["doc_score"] is not None for m in result["matches"])

    def test_hybrid_backfills_profiles_on_a_pre_existing_cache(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        cache, _ = isolated_server
        # Warm with embeddings, then delete the profiles to simulate a cache
        # written before profiles existed.
        pdf_corpus_warm(str(corpus_dir), embeddings=True)
        import sqlite3

        with sqlite3.connect(cache.db_path) as conn:
            conn.execute("DELETE FROM doc_profiles")
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert result["doc_profile_coverage"]["profiled"] == 3

    def test_doc_score_is_null_for_an_unprofiled_doc(
        self, corpus_dir, isolated_server, monkeypatch, caplog
    ):
        import sqlite3

        import pdf_mcp.embedder as emb

        self._fake_embedder(monkeypatch)
        cache, _ = isolated_server
        # A document with no text on any page: a drawn rectangle only.
        blank = str(corpus_dir / "delta.pdf")
        doc = pymupdf.open()
        for _ in range(2):
            doc.new_page().draw_rect(pymupdf.Rect(50, 50, 200, 200))
        doc.save(blank)
        doc.close()
        model = _core.pdf_config.embedding_model
        pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        # Drop the rows the warm wrote, so the search's real backfill
        # builds them from cached text.
        with sqlite3.connect(cache.db_path) as conn:
            conn.execute("DELETE FROM doc_profiles")
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto", top_k=20)
        assert "doc profile backfill failed" not in caplog.text
        # A valid row with a NULL vector means "no page had text".
        assert cache.get_doc_profile_heads([blank], model) == {blank: -1}
        assert cache.get_doc_profiles([blank], model) == {blank: None}
        assert result["doc_profile_coverage"] == {"profiled": 3, "searched": 4}
        assert not any(m["path"] == blank for m in result["matches"])
        assert all(m["doc_score"] is not None for m in result["matches"])
        # A second search does not re-encode it.
        encoded: list[str] = []
        real_encode = emb.encode

        def spy(texts, model):
            encoded.extend(texts)
            return real_encode(texts, model)

        monkeypatch.setattr(emb, "encode", spy)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto", top_k=20)
        assert encoded == []
        assert result["doc_profile_coverage"] == {"profiled": 3, "searched": 4}
        assert "doc profile backfill failed" not in caplog.text

    def test_doc_arm_docs_appear_in_doc_match_counts(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        for m in result["matches"]:
            assert result["doc_match_counts"].get(m["path"], 0) >= 1

    def test_keyword_and_semantic_responses_have_no_doc_arm_fields(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        for mode in ("keyword", "semantic"):
            result = pdf_corpus_search(str(corpus_dir), "budget", mode=mode)
            assert "doc_profile_coverage" not in result
            assert not any("doc_score" in m for m in result["matches"])

    def test_single_doc_pdf_search_hybrid_unchanged(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        single = pdf_search(str(corpus_dir / "alpha.pdf"), "budget", mode="auto")
        assert "doc_profile_coverage" not in single
        assert not any("doc_score" in m for m in single["matches"])

    def test_hybrid_wires_doc_arm_into_rrf_fusion(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        """Pins the call site: three arms, in order, at weights
        (CORPUS_KW_FULL_WEIGHT, 1.0, CORPUS_DOC_ARM_WEIGHT) when every
        query term matched; a substituted weight or a swapped list here
        would slip past every other test."""
        from pdf_mcp import corpus

        self._fake_embedder(monkeypatch)
        cache, _ = isolated_server
        top_k = 10

        real_fuse = corpus.rrf_fuse_rankings_scored
        captured: dict[str, Any] = {}

        def spy(rankings, k=corpus.CORPUS_RRF_K, top_k=None):
            captured["rankings"] = rankings
            return real_fuse(rankings, k=k, top_k=top_k)

        monkeypatch.setattr(corpus, "rrf_fuse_rankings_scored", spy)

        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto", top_k=top_k)
        assert result["search_mode"] == "hybrid"

        rankings = captured["rankings"]
        assert len(rankings) == 3
        weights = tuple(w for _list, w in rankings)
        assert weights == (
            corpus.CORPUS_KW_FULL_WEIGHT,
            1.0,
            corpus.CORPUS_DOC_ARM_WEIGHT,
        )
        kw_list, sem_list, doc_list = (r for r, _w in rankings)

        # Third arm: one best page per profiled doc, no duplicate docs.
        assert doc_list
        assert all(isinstance(page, int) and page >= 1 for _p, page in doc_list)
        assert len(doc_list) == len({p for p, _pg in doc_list})
        profiled = cache.get_doc_profiles(
            [p for p, _pg in doc_list], _core.pdf_config.embedding_model
        )
        assert all(profiled.get(p) is not None for p, _pg in doc_list)

        # First arm: byte-identical to the keyword-only fused ranking a
        # plain keyword search produces for the same query and top_k.
        kw_result = pdf_corpus_search(
            str(corpus_dir), "budget", mode="keyword", top_k=top_k
        )
        kw_order = [(m["path"], m["page"]) for m in kw_result["matches"]]
        assert kw_list == kw_order

        # Second arm: a page-level shortlist, strictly larger than the
        # doc-level one (distinguishes it from the doc arm at a glance).
        assert len(sem_list) > len(doc_list)
        assert all(isinstance(page, int) and page >= 1 for _p, page in sem_list)

    def test_partial_keyword_match_keeps_equal_keyword_weight(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        """No document holds all three terms (partial matching needs three
        or more), so the keyword arm falls back to partial matches, which
        rank pages but are weak evidence: the keyword list keeps weight
        1.0. Weighting partial matches up cost paraphrase-query routing
        (described doc-hit@3 -0.096)."""
        from pdf_mcp import corpus

        self._fake_embedder(monkeypatch)
        real_fuse = corpus.rrf_fuse_rankings_scored
        captured: dict[str, Any] = {}

        def spy(rankings, k=corpus.CORPUS_RRF_K, top_k=None):
            captured["rankings"] = rankings
            return real_fuse(rankings, k=k, top_k=top_k)

        monkeypatch.setattr(corpus, "rrf_fuse_rankings_scored", spy)

        result = pdf_corpus_search(
            str(corpus_dir), "budget zzqxunmatched yyqwmissing", mode="auto"
        )
        assert result["search_mode"] == "hybrid"
        kw_list, kw_weight = captured["rankings"][0]
        assert kw_list, "partial tier should still rank the 'budget' pages"
        assert kw_weight == 1.0

    def test_full_keyword_match_outranks_doc_arm_pages(self):
        """The mechanism behind CORPUS_KW_FULL_WEIGHT: at equal weight a
        semantic page carrying the doc-arm bonus beats keyword's rank 1;
        at the full-match weight keyword's rank 1 wins."""
        from pdf_mcp import corpus

        kw = [("k.pdf", 1)]
        sem = [(f"s{i}.pdf", 1) for i in range(10)]
        doc = list(sem)

        def top(kw_weight):
            return corpus.rrf_fuse_rankings_scored(
                [(kw, kw_weight), (sem, 1.0), (doc, corpus.CORPUS_DOC_ARM_WEIGHT)]
            )[0][0]

        assert top(1.0) == ("s0.pdf", 1)
        assert top(corpus.CORPUS_KW_FULL_WEIGHT) == ("k.pdf", 1)

    def test_doc_arm_changes_the_fused_order(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        """corpus_dir's three docs carry identical per-page 'budget'
        counts, so keyword+semantic alone tie every page and the RRF
        tie-break (alphabetical path) always puts alpha.pdf first. A
        document arm that favours charlie.pdf (alphabetically last)
        must be able to overturn that tie; an arm that never runs
        (empty doc_cos) must not."""
        from pdf_mcp.tools import corpus_tools

        self._fake_embedder(monkeypatch)
        charlie = str(corpus_dir / "charlie.pdf")

        def favor_charlie(paths, model_name, query_vec):
            return {charlie: 5.0}

        monkeypatch.setattr(corpus_tools, "_corpus_doc_scores", favor_charlie)
        favored = pdf_corpus_search(str(corpus_dir), "budget", mode="auto", top_k=10)
        assert favored["matches"][0]["path"] == charlie

        def no_doc_arm(paths, model_name, query_vec):
            return {}

        monkeypatch.setattr(corpus_tools, "_corpus_doc_scores", no_doc_arm)
        unfavored = pdf_corpus_search(str(corpus_dir), "budget", mode="auto", top_k=10)
        assert unfavored["matches"][0]["path"] != charlie


class TestPdfCorpusSearchSourceLabel:
    """Corpus hits report real per-page text provenance ('ocr' vs
    'extracted'), matching single-doc pdf_search's source contract."""

    @pytest.fixture
    def mixed_corpus(self, tmp_path):
        """One image-only (scan-like) PDF plus one text PDF, both
        matching the query 'budget'."""
        d = tmp_path / "mixed_corpus"
        d.mkdir()
        png_data = base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
            "AAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="
        )
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(50, 50, 400, 600), stream=png_data)
        doc.save(str(d / "scanned.pdf"))
        doc.close()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Report section 1. The quarterly budget grew.")
        page.insert_text((50, 300), "Second block. Budget details and notes.")
        doc.save(str(d / "textdoc.pdf"))
        doc.close()
        return d

    @staticmethod
    def _ocr_scanned(scanned_path, monkeypatch):
        """OCR the scanned doc via the mocked worker (no Tesseract)."""
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        with patch("pdf_mcp._core.check_tesseract_available"):
            with patch(
                "pdf_mcp.tools.read._ocr_page_worker",
                side_effect=lambda args: (args[1], "Scanned budget memo."),
            ):
                result = pdf_read_pages(scanned_path, "1", ocr=True)
        assert "error" not in result

    def _sources_by_path(self, result, mixed_corpus):
        scanned = str((mixed_corpus / "scanned.pdf").resolve())
        textdoc = str((mixed_corpus / "textdoc.pdf").resolve())
        assert "error" not in result
        scanned_hits = [m for m in result["matches"] if m["path"] == scanned]
        text_hits = [m for m in result["matches"] if m["path"] == textdoc]
        assert scanned_hits and text_hits
        return scanned_hits, text_hits

    def test_keyword_hit_from_ocr_page_reports_source_ocr(
        self, mixed_corpus, isolated_server, monkeypatch
    ):
        scanned = str((mixed_corpus / "scanned.pdf").resolve())
        self._ocr_scanned(scanned, monkeypatch)
        result = pdf_corpus_search(str(mixed_corpus), "budget", mode="keyword")
        scanned_hits, text_hits = self._sources_by_path(result, mixed_corpus)
        assert all(m["source"] == "ocr" for m in scanned_hits)
        assert all(m["source"] == "extracted" for m in text_hits)

    def test_semantic_hit_from_ocr_page_reports_source_ocr(
        self, mixed_corpus, isolated_server, monkeypatch
    ):
        scanned = str((mixed_corpus / "scanned.pdf").resolve())
        self._ocr_scanned(scanned, monkeypatch)
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(mixed_corpus), "budget", mode="semantic")
        scanned_hits, text_hits = self._sources_by_path(result, mixed_corpus)
        assert all(m["source"] == "ocr" for m in scanned_hits)
        assert all(m["source"] == "extracted" for m in text_hits)

    def test_hybrid_hit_from_ocr_page_reports_source_ocr(
        self, mixed_corpus, isolated_server, monkeypatch
    ):
        scanned = str((mixed_corpus / "scanned.pdf").resolve())
        self._ocr_scanned(scanned, monkeypatch)
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(mixed_corpus), "budget", mode="auto")
        assert result["search_mode"] == "hybrid"
        scanned_hits, text_hits = self._sources_by_path(result, mixed_corpus)
        assert all(m["source"] == "ocr" for m in scanned_hits)
        assert all(m["source"] == "extracted" for m in text_hits)


class TestPdfCorpusSearchNoFts:
    """Without FTS5, corpus keyword search falls back to Python token
    matching (parity with single-doc pdf_search) instead of silently
    returning zero matches."""

    def test_keyword_mode_returns_matches_without_fts(
        self, corpus_dir, isolated_server
    ):
        cache_instance, _ = isolated_server
        cache_instance.fts_available = False
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="keyword")
        assert "error" not in result
        assert result["total_matches"] >= 1
        paths = {m["path"] for m in result["matches"]}
        assert len(paths) >= 2  # "budget" appears in every corpus doc
        for m in result["matches"]:
            assert m["excerpt"]
        for path, count in result["doc_match_counts"].items():
            assert count >= 1

    def test_auto_degraded_returns_matches_without_fts(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        import pdf_mcp.embedder as emb

        def boom(model):
            raise ImportError("fastembed not installed")

        monkeypatch.setattr(emb, "check_available", boom)
        cache_instance, _ = isolated_server
        cache_instance.fts_available = False
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert result["search_mode"] == "keyword"
        assert result["semantic_unavailable"] is True
        assert result["total_matches"] >= 1

    def test_fallback_ranks_by_occurrence_within_doc(self, tmp_path, isolated_server):
        """The fallback re-ranks a doc's hits best-first by token
        occurrences so RRF fusion sees a relevance-ordered rank list."""
        d = tmp_path / "one_doc_corpus"
        d.mkdir()
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Intro block mentioning budget once.")
        page.insert_text((50, 300), "Unrelated filler text block.")
        page = doc.new_page()
        page.insert_text((50, 50), "Budget summary: the budget grew.")
        page.insert_text((50, 300), "Detailed budget appendix table.")
        doc.save(str(d / "single.pdf"))
        doc.close()

        cache_instance, _ = isolated_server
        cache_instance.fts_available = False
        result = pdf_corpus_search(str(d), "budget", mode="keyword")
        assert "error" not in result
        assert [m["page"] for m in result["matches"]] == [2, 1]


class TestParagraphBlockTokenGuard:
    """excerpt_style='paragraph' must not swap a high-coverage short
    block for a longer block with lower query-token coverage
    (field-reported: a datasheet table hit was replaced by an ESD note
    block containing only one query term, with a bbox pointing at the
    wrong region)."""

    QUERY = "reverse standoff voltage"

    @pytest.fixture
    def datasheet_pdf(self, tmp_path):
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text(
            (50, 60),
            "The SP05 series provides transient protection for data lines.",
        )
        # Table-like region: short cell blocks.
        page.insert_text((50, 150), "Parameter")
        page.insert_text((250, 150), "Symbol")
        page.insert_text((400, 150), "Value")
        page.insert_text((50, 180), "Reverse Standoff Voltage")
        page.insert_text((250, 180), "VRWM")
        page.insert_text((400, 180), "5 V")
        # Long note block (>80 chars) containing exactly one query token.
        note = (
            "Note: 1. ESD voltage applied between channel pins and ground "
            "per IEC 61000-4-2 using the contact discharge method under "
            "ambient conditions as specified in the qualification report."
        )
        page.insert_textbox(pymupdf.Rect(50, 300, 550, 400), note)
        p = tmp_path / "sp05.pdf"
        doc.save(str(p))
        doc.close()
        import pathlib

        return str(pathlib.Path(p).resolve())

    def test_single_doc_keeps_matching_table_block(
        self, datasheet_pdf, isolated_server
    ):
        result = pdf_search(
            datasheet_pdf, self.QUERY, mode="keyword", excerpt_style="paragraph"
        )
        assert result["matches"], result
        m = result["matches"][0]
        ex = m["excerpt"].lower()
        assert "reverse standoff voltage" in ex
        assert not ex.startswith("note:")
        # Geometry stays on the true hit block, not the note.
        assert "bbox" in m

    def test_corpus_keeps_matching_table_block(self, datasheet_pdf, isolated_server):
        result = pdf_corpus_search(
            [datasheet_pdf], self.QUERY, mode="keyword", excerpt_style="paragraph"
        )
        assert result["matches"], result
        ex = result["matches"][0]["excerpt"].lower()
        assert "reverse standoff voltage" in ex
        assert not ex.startswith("note:")

    def test_retry_still_upgrades_on_equal_coverage(self, tmp_path, isolated_server):
        """The min-chars retry keeps working when the substantive block
        matches at least as well (existing caption-skip design)."""
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 60), "Budget overview")  # short heading, 1 token
        page.insert_textbox(
            pymupdf.Rect(50, 150, 550, 250),
            "The quarterly budget increased across departments this year, "
            "with detailed allocations described in the appendix tables.",
        )
        p = tmp_path / "prose.pdf"
        doc.save(str(p))
        doc.close()
        import pathlib

        path = str(pathlib.Path(p).resolve())
        result = pdf_search(path, "budget", mode="keyword", excerpt_style="paragraph")
        assert result["matches"], result
        assert result["matches"][0]["excerpt"].startswith("The quarterly")


class TestCorpusKeywordOrFallbackScope:
    """The OR fallback rescues a keyword-only search that found nothing.
    In hybrid mode the semantic arm already covers that gap, so injecting
    loose single-term matches into RRF only dilutes a good ranking --
    measured on two corpora, hybrid regressed when it fired there."""

    def test_keyword_mode_rescues_a_question_shaped_query(
        self, corpus_dir, isolated_server
    ):
        result = pdf_corpus_search(
            str(corpus_dir),
            "what does the budget say about unicorn provisioning",
            mode="keyword",
        )
        assert "error" not in result
        assert result["total_matches"] >= 1, (
            "keyword-only mode should fall back to OR when the strict"
            " AND query matches nothing anywhere"
        )

    def test_auto_mode_does_not_use_the_keyword_or_fallback(
        self, corpus_dir, isolated_server
    ):
        from pdf_mcp.tools.corpus_tools import _corpus_keyword_rankings

        files = sorted(str(p) for p in corpus_dir.glob("*.pdf"))
        pdf_corpus_warm(files)
        query = "what does the budget say about unicorn provisioning"

        rescued, _, _ = _corpus_keyword_rankings(
            files, query, 10, 200, allow_or_fallback=True
        )
        strict, _, _ = _corpus_keyword_rankings(
            files, query, 10, 200, allow_or_fallback=False
        )
        assert rescued, "precondition: the fallback finds something"
        assert not strict, "strict mode must stay empty for the hybrid arm"


class TestCorpusSearchExcerptStyleDefault:
    """pdf_search moved its default from "snippet" to "paragraph" after
    benchmarking 97% vs 80% answer containment. pdf_corpus_search was built
    later and kept the legacy default, so the same query against the same
    page returned the answer sentence from one tool and a fixed-width window
    over a table header from the other."""

    def test_default_excerpt_style_is_paragraph(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(str(corpus_dir), "budget")
        assert "error" not in result
        assert result["excerpt_style"] == "paragraph"

    def test_default_matches_carry_block_geometry(self, corpus_dir, isolated_server):
        """Paragraph mode adds bbox/clip; snippet mode does not. Asserting on
        the geometry proves the paragraph path actually ran, rather than the
        echoed field alone."""
        result = pdf_corpus_search(str(corpus_dir), "budget")
        assert result["matches"], "precondition: query returned matches"
        assert any(
            "bbox" in m for m in result["matches"]
        ), "paragraph mode should attach block geometry to at least one match"

    def test_snippet_remains_available_explicitly(self, corpus_dir, isolated_server):
        result = pdf_corpus_search(str(corpus_dir), "budget", excerpt_style="snippet")
        assert result["excerpt_style"] == "snippet"


class TestHybridDocMatchCounts:
    """In hybrid mode doc_match_counts came from the keyword arm alone, so a
    question-shaped query (which the keyword arm cannot match, by design)
    reported {} even when the semantic arm found pages in several documents.
    That is the one signal telling an agent "other documents also matched --
    go ask them separately", and it was blank exactly when it mattered."""

    def test_keyword_counts_survive_when_semantic_adds_nothing(self):
        from pdf_mcp.tools.corpus_tools import _merge_doc_match_counts

        assert _merge_doc_match_counts({"a.pdf": 3}, []) == {"a.pdf": 3}

    def test_semantic_only_docs_are_reported(self):
        from pdf_mcp.tools.corpus_tools import _merge_doc_match_counts

        # The bug: keyword matched nothing, so the caller saw {}.
        out = _merge_doc_match_counts({}, [("a.pdf", 1), ("a.pdf", 7), ("b.pdf", 2)])
        assert out == {"a.pdf": 2, "b.pdf": 1}

    def test_overlapping_arms_do_not_double_count(self):
        from pdf_mcp.tools.corpus_tools import _merge_doc_match_counts

        # Both arms saw the same document; the count is "at least this many
        # pages matched", not the sum of two views of the same pages.
        out = _merge_doc_match_counts({"a.pdf": 5}, [("a.pdf", 1), ("a.pdf", 2)])
        assert out == {"a.pdf": 5}

    def test_semantic_wins_when_it_saw_more_pages(self):
        from pdf_mcp.tools.corpus_tools import _merge_doc_match_counts

        out = _merge_doc_match_counts({"a.pdf": 1}, [("a.pdf", 1), ("a.pdf", 2)])
        assert out == {"a.pdf": 2}


class TestCorpusCoverageScoring:
    """Cross-document relevance for keyword fusion.

    Every document's rank-1 page ties at 1/(k+0) in RRF, so whatever
    breaks that tie IS the cross-document ranking. It used to be filename
    order, which scored 0.000 doc-NDCG on the described-query class.
    """

    def test_query_terms_drop_function_words(self):
        from pdf_mcp.tools._search_common import _corpus_query_terms

        terms = _corpus_query_terms(
            "does normalizing layer inputs converge at equal accuracy"
        )
        assert "normalizing" in terms and "accuracy" in terms
        # 3-char tokens are in nearly every document and would flatten
        # the signal rather than sharpen it.
        assert "at" not in terms and "does" in terms

    def test_query_terms_are_lowercased_and_split_on_punctuation(self):
        from pdf_mcp.tools._search_common import _corpus_query_terms

        assert _corpus_query_terms("Batch-Normalization, ReLU!") == {
            "batch",
            "normalization",
            "relu",
        }

    def test_rarer_terms_outweigh_ubiquitous_ones(self):
        from pdf_mcp.tools.corpus_tools import _corpus_coverage_scores

        # "transformer" is in every document; "grokking" in one. The
        # document with the single distinctive term must outrank the
        # documents with the common one.
        covered = {
            "a.pdf": {"transformer"},
            "b.pdf": {"transformer"},
            "c.pdf": {"transformer"},
            "d.pdf": {"grokking"},
        }
        scores = _corpus_coverage_scores(covered)
        assert scores["d.pdf"] > scores["a.pdf"]

    def test_more_covered_terms_scores_higher_all_else_equal(self):
        from pdf_mcp.tools.corpus_tools import _corpus_coverage_scores

        covered = {"a.pdf": {"alpha", "bravo"}, "b.pdf": {"alpha"}}
        scores = _corpus_coverage_scores(covered)
        assert scores["a.pdf"] > scores["b.pdf"]

    def test_document_covering_nothing_scores_zero(self):
        from pdf_mcp.tools.corpus_tools import _corpus_coverage_scores

        scores = _corpus_coverage_scores({"a.pdf": set(), "b.pdf": {"x"}})
        assert scores["a.pdf"] == 0.0
        assert scores["b.pdf"] > 0.0

    def test_empty_input(self):
        from pdf_mcp.tools.corpus_tools import _corpus_coverage_scores

        assert _corpus_coverage_scores({}) == {}

    def test_scores_do_not_depend_on_document_names(self):
        from pdf_mcp.tools.corpus_tools import _corpus_coverage_scores

        # The property both shipped bugs violated.
        covered = {"a.pdf": {"x", "y"}, "m.pdf": {"x"}, "z.pdf": {"y", "q"}}
        renamed = {"z9.pdf": {"x", "y"}, "m9.pdf": {"x"}, "a9.pdf": {"y", "q"}}
        s1 = _corpus_coverage_scores(covered)
        s2 = _corpus_coverage_scores(renamed)
        assert s1["a.pdf"] == s2["z9.pdf"]
        assert s1["z.pdf"] == s2["a9.pdf"]

    def test_covered_terms_returns_empty_without_cache(self, monkeypatch):
        from pdf_mcp.tools.corpus_tools import _doc_covered_terms

        monkeypatch.setattr(_core, "cache", None)
        assert _doc_covered_terms("x.pdf", [1], {"alpha"}) == set()

    def test_covered_terms_survives_a_cache_error(self, monkeypatch):
        from pdf_mcp.tools.corpus_tools import _doc_covered_terms

        class Boom:
            def get_pages_text(self, *a, **k):
                raise RuntimeError("cache unavailable")

        monkeypatch.setattr(_core, "cache", Boom())
        assert _doc_covered_terms("x.pdf", [1], {"alpha"}) == set()


class TestHTTPTransportEntryPoint:
    """`main_http()` is the remote entry point; it must fail closed."""

    def test_missing_token_refuses_to_start(self, monkeypatch):
        monkeypatch.delenv("PDF_MCP_AUTH_TOKEN", raising=False)
        called = []
        monkeypatch.setattr(server.mcp, "run", lambda **kw: called.append(kw))

        with pytest.raises(SystemExit) as exc:
            server.main_http()

        assert "PDF_MCP_AUTH_TOKEN" in str(exc.value)
        assert called == []

    def test_empty_token_refuses_to_start(self, monkeypatch):
        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "   ")
        called = []
        monkeypatch.setattr(server.mcp, "run", lambda **kw: called.append(kw))

        with pytest.raises(SystemExit):
            server.main_http()

        assert called == []

    def test_token_is_wired_into_a_static_verifier(self, monkeypatch):
        from fastmcp.server.auth.providers.jwt import StaticTokenVerifier

        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.setenv("PDF_MCP_ALLOW_ANY_PATH", "1")
        monkeypatch.setattr(server.mcp, "run", lambda **kw: None)
        monkeypatch.setattr(server.mcp, "auth", None, raising=False)

        server.main_http()

        assert isinstance(server.mcp.auth, StaticTokenVerifier)
        assert "s3cret" in server.mcp.auth.tokens
        assert server.mcp.auth.tokens["s3cret"]["client_id"] == "pdf-mcp"

    def test_mcp_route_rejects_missing_or_wrong_token(self, tmp_path, monkeypatch):
        """Proves enforcement over HTTP, not just that `mcp.auth` got set.

        `test_token_is_wired_into_a_static_verifier` only proves the
        assignment happened; it would still pass if a future fastmcp
        stopped consuming `self.auth`. This hits the real ASGI app so a
        broken wiring shows up as a non-401 response instead.
        """
        from starlette.testclient import TestClient

        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.setattr(_core, "pdf_config", self._allowlisted_config(tmp_path))
        monkeypatch.setattr(server.mcp, "run", lambda **kw: None)

        server.main_http()

        app = server.mcp.http_app(path="/mcp")
        body = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1"},
            },
        }
        headers = {"Accept": "application/json, text/event-stream"}
        with TestClient(app) as client:
            no_auth = client.post("/mcp", json=body, headers=headers)
            wrong_auth = client.post(
                "/mcp",
                json=body,
                headers={**headers, "Authorization": "Bearer wrong-token"},
            )

        assert no_auth.status_code == 401
        assert wrong_auth.status_code == 401

    def test_defaults_bind_loopback(self, monkeypatch):
        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.setenv("PDF_MCP_ALLOW_ANY_PATH", "1")
        for var in ("PDF_MCP_HTTP_HOST", "PDF_MCP_HTTP_PORT", "PDF_MCP_HTTP_PATH"):
            monkeypatch.delenv(var, raising=False)
        captured = {}
        monkeypatch.setattr(server.mcp, "run", lambda **kw: captured.update(kw))

        server.main_http()

        assert captured == {
            "transport": "http",
            "host": "127.0.0.1",
            "port": 8000,
            "path": "/mcp",
            "show_banner": False,
        }

    def test_host_port_path_come_from_env(self, monkeypatch):
        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.setenv("PDF_MCP_ALLOW_ANY_PATH", "1")
        monkeypatch.setenv("PDF_MCP_HTTP_HOST", "0.0.0.0")
        monkeypatch.setenv("PDF_MCP_HTTP_PORT", "9123")
        monkeypatch.setenv("PDF_MCP_HTTP_PATH", "/pdf")
        captured = {}
        monkeypatch.setattr(server.mcp, "run", lambda **kw: captured.update(kw))

        server.main_http()

        assert captured["host"] == "0.0.0.0"
        assert captured["port"] == 9123
        assert captured["path"] == "/pdf"

    def test_stdio_main_is_untouched(self, monkeypatch):
        captured = {}
        monkeypatch.setattr(server.mcp, "run", lambda **kw: captured.update(kw))
        server.main()
        assert captured == {"transport": "stdio", "show_banner": False}

    def _allowlisted_config(self, tmp_path):
        cfg = tmp_path / "config.toml"
        cfg.write_text('[paths]\nallow = ["/data/pdfs/**"]\n', encoding="utf-8")
        from pdf_mcp.config import PDFConfig

        return PDFConfig(config_path=cfg)

    def test_missing_allowlist_refuses_to_start(self, tmp_path, monkeypatch):
        from pdf_mcp.config import PDFConfig

        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.delenv("PDF_MCP_ALLOW_ANY_PATH", raising=False)
        monkeypatch.setattr(
            _core, "pdf_config", PDFConfig(config_path=tmp_path / "none.toml")
        )
        called = []
        monkeypatch.setattr(server.mcp, "run", lambda **kw: called.append(kw))

        with pytest.raises(SystemExit) as exc:
            server.main_http()

        assert "allow" in str(exc.value).lower()
        assert str(tmp_path / "none.toml") in str(exc.value)
        assert called == []

    def test_allowlist_present_starts(self, tmp_path, monkeypatch):
        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.delenv("PDF_MCP_ALLOW_ANY_PATH", raising=False)
        monkeypatch.setattr(_core, "pdf_config", self._allowlisted_config(tmp_path))
        captured = {}
        monkeypatch.setattr(server.mcp, "run", lambda **kw: captured.update(kw))

        server.main_http()

        assert captured["transport"] == "http"

    def test_override_env_allows_start_without_allowlist(self, tmp_path, monkeypatch):
        from pdf_mcp.config import PDFConfig

        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.setenv("PDF_MCP_ALLOW_ANY_PATH", "1")
        monkeypatch.setattr(
            _core, "pdf_config", PDFConfig(config_path=tmp_path / "none.toml")
        )
        captured = {}
        monkeypatch.setattr(server.mcp, "run", lambda **kw: captured.update(kw))

        server.main_http()

        assert captured["transport"] == "http"

    def test_token_check_runs_before_allowlist_check(self, tmp_path, monkeypatch):
        from pdf_mcp.config import PDFConfig

        monkeypatch.delenv("PDF_MCP_AUTH_TOKEN", raising=False)
        monkeypatch.setattr(
            _core, "pdf_config", PDFConfig(config_path=tmp_path / "none.toml")
        )
        monkeypatch.setattr(server.mcp, "run", lambda **kw: None)

        with pytest.raises(SystemExit) as exc:
            server.main_http()

        assert "PDF_MCP_AUTH_TOKEN" in str(exc.value)

    def test_stdio_main_ignores_the_allowlist_guard(self, tmp_path, monkeypatch):
        from pdf_mcp.config import PDFConfig

        monkeypatch.setattr(
            _core, "pdf_config", PDFConfig(config_path=tmp_path / "none.toml")
        )
        captured = {}
        monkeypatch.setattr(server.mcp, "run", lambda **kw: captured.update(kw))

        server.main()

        assert captured == {"transport": "stdio", "show_banner": False}

    def test_health_route_is_registered_and_unauthenticated(
        self, tmp_path, monkeypatch
    ):
        from starlette.testclient import TestClient

        monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
        monkeypatch.setattr(_core, "pdf_config", self._allowlisted_config(tmp_path))
        monkeypatch.setattr(server.mcp, "run", lambda **kw: None)

        server.main_http()

        app = server.mcp.http_app(path="/mcp")
        with TestClient(app) as client:
            response = client.get("/health")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["version"] == server.__version__


class TestOcrLangCacheThrash:
    """Alternating ocr_lang spellings for one page must stop re-running OCR
    every call (issue #27).

    OCR is stubbed at the extractor boundary, so these need neither Tesseract
    nor language packs. Keep the page range at "1": ocr_page is called
    in-parent only when parallel.resolve_workers returns sequential (the OCR
    gate is 2 pages). Ask for more pages and the work goes to a spawned
    process where this monkeypatch does not exist.
    """

    @staticmethod
    def _stub_ocr(monkeypatch, calls):
        """Stub the picklable worker, not ocr_page.

        pdf_read_pages always dispatches OCR through run_pages(
        _ocr_page_worker, ...); the in-parent ocr_page call is only the
        exception fallback. With one page, resolve_workers gates to
        sequential and run_pages calls the worker in-parent, so patching the
        name server.py imported is enough.

        The availability probe has to be stubbed as well. pdf_read_pages
        calls check_tesseract_available() before it looks at the cache at
        all, and returns an inline error dict when the binary is missing, so
        on a machine without Tesseract (CI) these tests would never reach the
        code they are about to exercise. What is under test here is cache
        keying, not binary detection.
        """

        def fake_worker(args):
            path, page_num, lang, dpi, tessdata, _full = args
            calls.append(lang)
            return page_num, f"text produced by {lang}"

        from pdf_mcp.tools import read as read_tools

        monkeypatch.setattr(_core, "check_tesseract_available", lambda: None)
        monkeypatch.setattr(read_tools, "_ocr_page_worker", fake_worker)

    def test_alternating_languages_still_hit_cache(
        self, isolated_server, sample_pdf_synthetic_scan, monkeypatch
    ):
        calls: list[str] = []
        self._stub_ocr(monkeypatch, calls)
        path = sample_pdf_synthetic_scan

        server.pdf_read_pages(path, "1", ocr=True, ocr_lang="khm+eng")
        server.pdf_read_pages(path, "1", ocr=True, ocr_lang="eng+khm")
        third = server.pdf_read_pages(path, "1", ocr=True, ocr_lang="khm+eng")

        # One OCR run per distinct language. The third call reuses the first
        # call's row instead of re-running it.
        assert calls == ["khm+eng", "eng+khm"]
        assert third["cache_hits"] == 1
        assert third["cache_misses"] == 0
        assert third["pages"][0]["text"] == "text produced by khm+eng"

    def test_case_variant_hits_cache(
        self, isolated_server, sample_pdf_synthetic_scan, monkeypatch
    ):
        calls: list[str] = []
        self._stub_ocr(monkeypatch, calls)
        path = sample_pdf_synthetic_scan

        server.pdf_read_pages(path, "1", ocr=True, ocr_lang="khm+eng")
        second = server.pdf_read_pages(path, "1", ocr=True, ocr_lang="KHM+ENG")

        assert calls == ["khm+eng"]
        assert second["cache_hits"] == 1

    def test_each_language_keeps_its_own_text(
        self, isolated_server, sample_pdf_synthetic_scan, monkeypatch
    ):
        """The point of keeping both rows: neither language is served the
        other's text."""
        calls: list[str] = []
        self._stub_ocr(monkeypatch, calls)
        path = sample_pdf_synthetic_scan

        server.pdf_read_pages(path, "1", ocr=True, ocr_lang="khm+eng")
        server.pdf_read_pages(path, "1", ocr=True, ocr_lang="eng+khm")

        kh = server.pdf_read_pages(path, "1", ocr=True, ocr_lang="khm+eng")
        en = server.pdf_read_pages(path, "1", ocr=True, ocr_lang="eng+khm")

        assert kh["pages"][0]["text"] == "text produced by khm+eng"
        assert en["pages"][0]["text"] == "text produced by eng+khm"
        assert calls == ["khm+eng", "eng+khm"]


class TestExcerptWindow:
    """excerpt_style="window": the anchor block plus contiguous neighbours
    up to a token budget. Built from the Bedrock anchor spike (2026-08-30):
    on every picker miss where the page was returned and the text intact,
    a ~600-token contiguous window around the best-scoring unit or the
    page top held the graded span, while a single selected block did not."""

    def _three_block_pdf(self):
        import tempfile
        from pathlib import Path

        import pymupdf

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Nested Processes for Layered Topic Models")
        page.insert_text((50, 120), "Alice Author and Bob Writer, Some University")
        page.insert_text(
            (50, 200),
            "We develop a nested hierarchical process for topic models where "
            "each document follows its own path through a shared tree.",
        )
        page.insert_text((50, 400), "Unrelated closing remark about weather.")
        f = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        f.close()
        doc.save(f.name)
        doc.close()
        return str(Path(f.name).resolve())

    def test_window_style_is_accepted(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "content", excerpt_style="window")
        assert "error" not in result
        assert result["excerpt_style"] == "window"

    def test_invalid_style_error_names_window(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "content", excerpt_style="bogus")
        assert "window" in result["error"]

    def test_window_includes_title_above_keyword_anchor(self, isolated_server):
        """The keyword hit is in the abstract (block 2); the window must
        reach back to the title in block 0, which paragraph mode cannot
        return because it is under the 80-char floor."""
        path = self._three_block_pdf()
        try:
            result = pdf_search(
                path,
                "nested hierarchical topic",
                mode="keyword",
                excerpt_style="window",
            )
            assert "error" not in result
            m = result["matches"][0]
            assert "Nested Processes for Layered Topic Models" in m["excerpt"]
            assert "nested hierarchical process" in m["excerpt"]
            assert m["window_blocks"] == [0, 2] or m["window_blocks"] == [0, 3]
            assert m["anchor"] == "keyword"
            assert "bbox" in m and "clip" in m
        finally:
            unlink_quietly(path)

    def test_window_respects_token_budget(self, isolated_server):
        path = self._three_block_pdf()
        try:
            result = pdf_search(
                path,
                "nested hierarchical topic",
                mode="keyword",
                excerpt_style="window",
                window_tokens=30,
            )
            m = result["matches"][0]
            # the anchor block alone is ~30 tokens; nothing else fits
            assert m["window_blocks"] == [2, 2]
            assert "Nested Processes" not in m["excerpt"]
        finally:
            unlink_quietly(path)

    def test_expand_window_helper(self):
        from pdf_mcp.tools._search_common import _expand_block_window

        sizes = [10, 10, 10, 10, 10]  # token cost per block
        assert _expand_block_window(sizes, anchor=0, budget=25) == (0, 1)
        assert _expand_block_window(sizes, anchor=2, budget=35) == (1, 3)
        assert _expand_block_window(sizes, anchor=4, budget=100) == (0, 4)
        # anchor always kept even when over budget
        assert _expand_block_window(sizes, anchor=2, budget=5) == (2, 2)

    def test_window_real_paper_title_reachable(self, isolated_server):
        """trap-22 from the Bedrock anchor: query hits the abstract, the
        graded span is the title on the same page."""
        from pathlib import Path

        real = Path(__file__).parent.parent / "benchmark_data" / ".reading_order_pdfs"
        pdf = real / "1301.3570.pdf"
        if not pdf.exists():
            pytest.skip("real corpus not fetched")
        result = pdf_search(
            str(pdf),
            "model hierarchical topic nested",
            mode="keyword",
            excerpt_style="window",
        )
        assert "error" not in result
        first_page = [m for m in result["matches"] if m["page"] == 1]
        assert first_page, result["matches"][:2]
        assert "Nested HDP for Hierarchical Topic Models" in first_page[0]["excerpt"]


class TestCorpusExcerptStyleAuto:
    """`excerpt_style="auto"` (mode="auto" only) routes the excerpt unit per
    query from the number of documents holding an AND keyword match: 0 ->
    paragraph, 1 -> window of `window_tokens`, 2+ -> snippet. Shipped form
    of the Bedrock-anchor `P-auto` arm; ranking is untouched. The response
    carries `excerpt_routing` (unit, reason, keyword_doc_count,
    matching_doc_count, window_tokens_applied) and `excerpt_style` echoes
    the unit actually used. Renamed from the pre-release `evidence_budget`
    parameter after an LLM consumer tryout (2026-09-01) found the name
    misleading and the allocation echo dishonest."""

    @pytest.fixture
    def routed_corpus(self, tmp_path):
        d = tmp_path / "routed"
        d.mkdir()
        shared = "The quarterly budget increased across every division this year."
        for name, unique in [
            ("alpha.pdf", "The zebrafinch colony was relocated in March."),
            ("bravo.pdf", "Bravo notes cover procurement and staffing plans."),
            ("charlie.pdf", "Charlie notes cover logistics and vendor reviews."),
        ]:
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_text((50, 60), "Annual Report Overview")
            page.insert_textbox(
                pymupdf.Rect(50, 100, 550, 200),
                shared + " Figures are reported in thousands of dollars and "
                "reconciled against the prior year's audited statements.",
            )
            page.insert_textbox(
                pymupdf.Rect(50, 260, 550, 360),
                unique + " This block is long enough to clear the paragraph "
                "floor so the picker can return it as a unit.",
            )
            doc.save(str(d / name))
            doc.close()
        return d

    def test_rule_mapping_is_the_harness_rule(self):
        from pdf_mcp.tools._search_common import _route_evidence_unit

        assert _route_evidence_unit(0) == "paragraph"
        assert _route_evidence_unit(1) == "window"
        assert _route_evidence_unit(2) == "snippet"
        assert _route_evidence_unit(7) == "snippet"

    def test_absent_by_default(self, routed_corpus, isolated_server, monkeypatch):
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(routed_corpus), "budget")
        assert "excerpt_routing" not in result
        assert result["excerpt_style"] == "paragraph"

    def test_many_docs_route_to_snippet(
        self, routed_corpus, isolated_server, monkeypatch
    ):
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(routed_corpus), "budget", excerpt_style="auto")
        assert "error" not in result, result
        assert result["search_mode"] == "hybrid"
        r = result["excerpt_routing"]
        assert r["unit"] == "snippet"
        assert r["keyword_doc_count"] == 3
        assert r["matching_doc_count"] >= 3
        assert r["window_tokens_applied"] is None
        assert "3" in r["reason"] and "snippet" in r["reason"]
        assert result["excerpt_style"] == "snippet"
        assert result["matches"]
        assert not any("unit" in m for m in result["matches"])
        # F6 (2026-09-01 tryout): auto-routed snippet hits carry geometry
        # so render-and-cite works on the multi-document case.
        top = result["matches"][0]
        assert "bbox" in top and "page_rect" in top and "clip" in top
        assert "budget" in top["excerpt"].lower()

    def test_explicit_snippet_style_stays_geometry_free(
        self, routed_corpus, isolated_server, monkeypatch
    ):
        """The legacy explicit style is byte-stable: geometry is attached
        only when routing chose snippet (excerpt_style='auto')."""
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(
            str(routed_corpus), "budget", excerpt_style="snippet"
        )
        assert result["matches"]
        assert not any("bbox" in m for m in result["matches"])

    def test_single_doc_routes_to_window_sized_by_window_tokens(
        self, routed_corpus, isolated_server, monkeypatch
    ):
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(
            str(routed_corpus), "zebrafinch", excerpt_style="auto", window_tokens=25
        )
        assert "error" not in result, result
        r = result["excerpt_routing"]
        assert r["unit"] == "window"
        assert r["keyword_doc_count"] == 1
        assert r["window_tokens_applied"] == 25
        assert result["excerpt_style"] == "window"
        top = result["matches"][0]
        assert "window_blocks" in top and "bbox" in top
        assert "zebrafinch" in top["excerpt"]

    def test_no_keyword_docs_route_to_paragraph(
        self, routed_corpus, isolated_server, monkeypatch
    ):
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(
            str(routed_corpus), "how did spending change", excerpt_style="auto"
        )
        assert "error" not in result, result
        r = result["excerpt_routing"]
        assert r["unit"] == "paragraph"
        assert r["keyword_doc_count"] == 0
        assert r["window_tokens_applied"] is None
        assert result["excerpt_style"] == "paragraph"
        assert result["matches"], "semantic arm should still return pages"

    def test_degraded_auto_without_embeddings_still_routes(
        self, routed_corpus, isolated_server, monkeypatch
    ):
        import pdf_mcp.embedder as emb

        def unavailable(model):
            raise ImportError("fastembed missing")

        monkeypatch.setattr(emb, "check_available", unavailable)
        result = pdf_corpus_search(str(routed_corpus), "budget", excerpt_style="auto")
        assert "error" not in result, result
        assert result["search_mode"] == "keyword"
        assert result["semantic_unavailable"] is True
        assert result["excerpt_routing"]["unit"] == "snippet"
        assert result["excerpt_routing"]["matching_doc_count"] == 3

    @pytest.mark.parametrize("mode", ["keyword", "semantic"])
    def test_requires_auto_mode(
        self, routed_corpus, isolated_server, monkeypatch, mode
    ):
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(
            str(routed_corpus), "budget", mode=mode, excerpt_style="auto"
        )
        assert "error" in result
        assert "auto" in result["error"]

    def test_evidence_budget_parameter_is_gone(self, routed_corpus, isolated_server):
        with pytest.raises(TypeError):
            pdf_corpus_search(str(routed_corpus), "budget", evidence_budget=600)

    def test_single_doc_pdf_search_rejects_auto(self, sample_pdf, isolated_server):
        result = pdf_search(sample_pdf, "content", excerpt_style="auto")
        assert "error" in result


class TestCorpusSnippetSemanticAnchoring:
    """F1 from the 2026-09-01 LLM consumer tryout: hybrid snippet excerpts
    for pages with no keyword hit were `text[:context_chars]` -- the top of
    the page -- so a routed snippet could omit the query's subject entirely
    (3/5 excerpts on the tryout's Q1). Fix: anchor on the page's
    best-scoring sub-page chunk (already computed for window anchoring)."""

    @pytest.fixture
    def deep_answer_corpus(self, tmp_path):
        """Two docs; the semantic target ('zonkey' content) sits far from
        the page top in a page long enough to split into several chunks."""
        d = tmp_path / "deep"
        d.mkdir()
        filler = (
            "Routine administrative preface text about formatting, "
            "circulation lists, and archival numbering. " * 30
        )
        answer = (
            "The zonkey enclosure was rebuilt with reinforced fencing after "
            "the spring flood, and zonkey feeding schedules moved to dawn. "
            "Zonkey welfare reports are filed monthly. " * 5
        )
        for name, body in [
            ("target.pdf", filler + answer),
            ("other.pdf", filler + "Nothing notable happened this quarter. " * 20),
        ]:
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), body[:4000])
            doc.save(str(d / name))
            doc.close()
        return d

    @staticmethod
    def _zonkey_embedder(monkeypatch):
        import numpy as np
        import pdf_mcp.embedder as emb

        def fake_check(model):
            return None

        def fake_encode(texts, model):
            out = []
            for t in texts:
                v = np.zeros(4, dtype=np.float32)
                v[0] = 1.0 + t.lower().count("zonkey")
                v[1] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        def fake_encode_query(text, model):
            v = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
            return v / np.linalg.norm(v)

        monkeypatch.setattr(emb, "check_available", fake_check)
        monkeypatch.setattr(emb, "encode", fake_encode)
        monkeypatch.setattr(emb, "encode_query", fake_encode_query)

    def test_semantic_only_snippet_anchors_on_best_chunk(
        self, deep_answer_corpus, isolated_server, monkeypatch
    ):
        self._zonkey_embedder(monkeypatch)
        # 'quagga' appears nowhere: keyword arm finds nothing, hits are
        # purely semantic. The excerpt must come from the zonkey chunk,
        # not the administrative page top.
        result = pdf_corpus_search(
            str(deep_answer_corpus), "quagga", excerpt_style="snippet"
        )
        assert "error" not in result, result
        assert result["matches"], "semantic arm should return pages"
        top = result["matches"][0]
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()

    def test_semantic_mode_snippet_anchors_on_best_chunk(
        self, deep_answer_corpus, isolated_server, monkeypatch
    ):
        # Pure semantic mode had the same page-top excerpt as the hybrid
        # path before F1; it must anchor the same way.
        self._zonkey_embedder(monkeypatch)
        result = pdf_corpus_search(
            str(deep_answer_corpus),
            "quagga",
            mode="semantic",
            excerpt_style="snippet",
        )
        assert "error" not in result, result
        assert result["search_mode"] == "semantic", result
        assert result["matches"], result
        top = result["matches"][0]
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()

    def test_term_outside_best_chunk_widens_to_page(
        self, tmp_path, isolated_server, monkeypatch
    ):
        """p34, second form: the best-scoring CHUNK holds no query term
        (header/bibliography soup) while the term sits elsewhere on the
        page. The span search must widen to the full page text."""
        import numpy as np

        import pdf_mcp.embedder as emb

        d = tmp_path / "widen"
        d.mkdir()
        decoy = "Decoy citation soup robust markov scaling references. " * 24
        answer = (
            "The quagga herd count was assessed via repeated field trials "
            "and quagga migration was tabulated by season. " * 4
        )
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), (decoy + answer)[:3600])
        doc.save(str(d / "widen.pdf"))
        doc.close()

        def fake_check(model):
            return None

        def fake_encode(texts, model):
            # Density-based: a PURE decoy chunk outscores the mixed whole
            # page, so the header/bibliography chunk wins argmax -- the
            # exact shape of the p34 failure.
            out = []
            for t in texts:
                low = t.lower()
                v = np.zeros(3, dtype=np.float32)
                v[0] = 1.0 + 5.0 * low.count("decoy") / (
                    1.0 + 10.0 * low.count("quagga")
                )
                v[1] = 1.0 + low.count("quagga")
                v[2] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        def fake_encode_query(text, model):
            v = np.array([1.0, 0.05, 0.0], dtype=np.float32)
            return v / np.linalg.norm(v)

        monkeypatch.setattr(emb, "check_available", fake_check)
        monkeypatch.setattr(emb, "encode", fake_encode)
        monkeypatch.setattr(emb, "encode_query", fake_encode_query)
        # 'stampede' appears nowhere so the AND keyword arm misses;
        # 'quagga' exists on the page but not in the decoy-heavy chunk
        # the fake embedder scores highest.
        result = pdf_corpus_search(str(d), "quagga stampede", excerpt_style="snippet")
        assert "error" not in result, result
        assert result["matches"]
        assert "quagga" in result["matches"][0]["excerpt"].lower(), result["matches"][
            0
        ]["excerpt"]

    def test_keyword_hit_snippet_still_carries_query_term(
        self, deep_answer_corpus, isolated_server, monkeypatch
    ):
        self._zonkey_embedder(monkeypatch)
        result = pdf_corpus_search(
            str(deep_answer_corpus), "zonkey", excerpt_style="snippet"
        )
        assert "error" not in result, result
        kw_hits = [m for m in result["matches"] if m["path"].endswith("target.pdf")]
        assert kw_hits, "keyword-matched doc should be in matches"
        assert all("zonkey" in m["excerpt"].lower() for m in kw_hits)


class TestSingleDocSnippetSemanticAnchoring:
    """Parity with the corpus hybrid F1 fix: single-doc pdf_search returned
    text[:context_chars] (the page top) for every semantic hit in
    mode='semantic', and for semantic-only hits in mode='auto'. Every
    semantic-only snippet now goes through _semantic_snippet_excerpt."""

    @pytest.fixture
    def deep_answer_pdf(self, tmp_path):
        """One page: a long administrative preface, then the 'zonkey'
        content, far enough down that the page splits into several
        embedding chunks."""
        filler = (
            "Routine administrative preface text about formatting, "
            "circulation lists, and archival numbering. " * 30
        )
        answer = (
            "The zonkey enclosure was rebuilt with reinforced fencing after "
            "the spring flood, and zonkey feeding schedules moved to dawn. "
            "Zonkey welfare reports are filed monthly. " * 5
        )
        path = tmp_path / "target.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(40, 40, 560, 800), (filler + answer)[:4000])
        doc.save(str(path))
        doc.close()
        return str(path)

    @staticmethod
    def _zonkey_embedder(monkeypatch):
        import numpy as np
        import pdf_mcp.embedder as emb

        def fake_check(model):
            return None

        def fake_encode(texts, model):
            out = []
            for t in texts:
                v = np.zeros(4, dtype=np.float32)
                v[0] = 1.0 + t.lower().count("zonkey")
                v[1] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        def fake_encode_query(text, model):
            v = np.array([1.0, 0.05, 0.0, 0.0], dtype=np.float32)
            return v / np.linalg.norm(v)

        monkeypatch.setattr(emb, "check_available", fake_check)
        monkeypatch.setattr(emb, "encode", fake_encode)
        monkeypatch.setattr(emb, "encode_query", fake_encode_query)

    def test_semantic_mode_snippet_anchors_on_best_chunk(
        self, deep_answer_pdf, isolated_server, monkeypatch
    ):
        self._zonkey_embedder(monkeypatch)
        result = pdf_search(
            deep_answer_pdf, "quagga", mode="semantic", excerpt_style="snippet"
        )
        assert "error" not in result, result
        assert result["matches"], "semantic mode should return the page"
        top = result["matches"][0]
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()

    def test_semantic_mode_paragraph_keeps_anchored_span_on_blockless_page(
        self, tmp_path, isolated_server, monkeypatch
    ):
        """Why there is no encode gate on excerpt_style: on a page with no
        text blocks (image-only page whose text came from OCR) the
        paragraph upgrade has nothing to pick and keeps the incoming
        excerpt, so that excerpt must already be the anchored span."""
        self._zonkey_embedder(monkeypatch)
        cache, _ = isolated_server
        path = tmp_path / "scan.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
        pix.clear_with(255)
        page.insert_image(pymupdf.Rect(40, 40, 240, 240), pixmap=pix)
        doc.save(str(path))
        doc.close()
        filler = (
            "Routine administrative preface text about formatting, "
            "circulation lists, and archival numbering. " * 30
        )
        answer = (
            "The zonkey enclosure was rebuilt with reinforced fencing after "
            "the spring flood, and zonkey feeding schedules moved to dawn. "
            "Zonkey welfare reports are filed monthly. " * 5
        )
        cache.save_page_text(str(path), 0, filler + answer, source="ocr")
        result = pdf_search(
            str(path), "quagga", mode="semantic", excerpt_style="paragraph"
        )
        assert "error" not in result, result
        assert result["matches"], result
        top = result["matches"][0]
        assert top["source"] == "ocr"
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()

    def test_auto_mode_semantic_only_snippet_anchors_on_best_chunk(
        self, deep_answer_pdf, isolated_server, monkeypatch
    ):
        # 'quagga' appears nowhere: the keyword arm finds nothing, the
        # hit is purely semantic, and the excerpt must come from the
        # zonkey chunk rather than the administrative page top.
        self._zonkey_embedder(monkeypatch)
        result = pdf_search(
            deep_answer_pdf, "quagga", mode="auto", excerpt_style="snippet"
        )
        assert "error" not in result, result
        assert result["search_mode"] == "hybrid", result
        assert result["matches"], result
        top = result["matches"][0]
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()

    def test_auto_mode_keyword_hit_keeps_fts_excerpt(
        self, deep_answer_pdf, isolated_server, monkeypatch
    ):
        # A page with a keyword hit keeps the FTS excerpt: the helper is
        # only for pages the keyword arm did not reach.
        self._zonkey_embedder(monkeypatch)
        result = pdf_search(
            deep_answer_pdf, "archival", mode="auto", excerpt_style="snippet"
        )
        assert "error" not in result, result
        assert result["matches"], result
        top = result["matches"][0]
        assert "archival" in top["excerpt"].lower(), top["excerpt"]


class TestBestSpanLexicalBackoff:
    """p34 residual from the 2026-09-01 re-verification: pure cosine can
    prefer a header/bibliography window over the window holding a literal
    query term (bge scores citation-title soup high). When any candidate
    window contains a query term, the picker must choose among those."""

    def test_term_window_beats_higher_cosine_decoy(self, monkeypatch):
        import numpy as np

        import pdf_mcp.embedder as emb
        from pdf_mcp.tools._search_common import _best_span_in_text

        decoy = "decoy citation soup robust markov scaling. " * 12  # ~500 chars
        middle = "neutral filler text about nothing in particular. " * 10
        answer = (
            "the quagga herd simulation was assessed via repeated trials "
            "and the quagga results are tabulated below. "
        )
        text = decoy + middle + answer + middle

        def fake_encode(texts, model):
            out = []
            for t in texts:
                v = np.zeros(3, dtype=np.float32)
                v[0] = 1.0 + 5.0 * t.lower().count("decoy")  # decoy scores high
                v[1] = 1.0 + t.lower().count("quagga")
                v[2] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        monkeypatch.setattr(emb, "encode", fake_encode)
        qv = np.array([1.0, 0.3, 0.0], dtype=np.float32)  # loves decoy windows
        span = _best_span_in_text(text, qv, "fake-model", 200, query="quagga stampede")
        assert "quagga" in span.lower(), span

    def test_no_term_anywhere_keeps_pure_cosine(self, monkeypatch):
        import numpy as np

        import pdf_mcp.embedder as emb
        from pdf_mcp.tools._search_common import _best_span_in_text

        a = "alpha section text. " * 15
        b = "bravo section text. " * 15

        def fake_encode(texts, model):
            out = []
            for t in texts:
                v = np.zeros(2, dtype=np.float32)
                v[0] = 1.0 + t.lower().count("bravo")
                v[1] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        monkeypatch.setattr(emb, "encode", fake_encode)
        qv = np.array([1.0, 0.05], dtype=np.float32)
        span = _best_span_in_text(a + b, qv, "fake-model", 200, query="no match here")
        assert "bravo" in span.lower()


class TestRound3Refinements:
    """The three measured refinements from the 2026-09-02 round-3 consumer
    eval: (1) v2 boundary snap -- the chosen window opens at the last
    sentence/paragraph boundary BEFORE the first in-window query term, so
    an excerpt leads with the on-topic sentence instead of the tail of the
    previous one; (2) snippet geometry is the union of the located blocks
    covering the excerpt, not just the anchor block; (3) an auto-routed
    snippet hit whose block cannot be located carries
    geometry: "unlocatable" instead of silent absence."""

    # -- (1) v2 boundary snap ------------------------------------------
    def test_snap_opens_at_boundary_before_first_term(self, monkeypatch):
        import numpy as np

        import pdf_mcp.embedder as emb
        from pdf_mcp.tools._search_common import _best_span_in_text

        text = (
            "Unrelated preamble sentence that runs on for a while here. "
            "Tail of a citation, Journal of Things, 37(2):288-300, 2012.\n\n"
            "Appendix A. Quagga Details\n\n"
            "A.1. Design. We evaluate the quagga methods in a synthetic "
            "environment with repeated trials and tabulated quagga output."
        )

        def fake_encode(texts, model):
            out = []
            for t in texts:
                v = np.zeros(2, dtype=np.float32)
                v[0] = 1.0 + t.lower().count("quagga")
                v[1] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        monkeypatch.setattr(emb, "encode", fake_encode)
        qv = np.array([1.0, 0.05], dtype=np.float32)
        span = _best_span_in_text(text, qv, "fake", 200, query="quagga stampede")
        assert span.startswith("Appendix A. Quagga Details"), repr(span[:60])

    def test_snap_never_drops_every_term(self, monkeypatch):
        import numpy as np

        import pdf_mcp.embedder as emb
        from pdf_mcp.tools._search_common import _best_span_in_text

        # Term sits at the very start of the window; any forward snap
        # would lose it, so the original window must be kept.
        text = "quagga count rises. " + ("Filler sentence follows here. " * 30)

        def fake_encode(texts, model):
            out = []
            for t in texts:
                v = np.zeros(2, dtype=np.float32)
                v[0] = 1.0 + t.lower().count("quagga")
                v[1] = 1.0
                out.append(v / np.linalg.norm(v))
            return out

        monkeypatch.setattr(emb, "encode", fake_encode)
        qv = np.array([1.0, 0.05], dtype=np.float32)
        span = _best_span_in_text(text, qv, "fake", 120, query="quagga stampede")
        assert "quagga" in span.lower()

    # -- (2) union-of-blocks bbox --------------------------------------
    def test_spanning_excerpt_gets_union_bbox(self, isolated_server):
        from pdf_mcp.tools._search_common import _attach_snippet_geometry
        from pdf_mcp.docopen import open_pdf
        import tempfile
        from pathlib import Path

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_textbox(
            pymupdf.Rect(50, 60, 550, 120),
            "Heading About Quagga Migration Patterns In The Wild",
        )
        page.insert_textbox(
            pymupdf.Rect(50, 300, 550, 380),
            "Body paragraph: the quagga herd moved north across the plain "
            "and the count was tabulated for every season of the survey.",
        )
        f = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        f.close()
        doc.save(f.name)
        doc.close()
        try:
            path = str(Path(f.name).resolve())
            # Excerpt spans both blocks (head in block 0, tail in block 1).
            excerpt = (
                "Heading About Quagga Migration Patterns In The Wild\n"
                "Body paragraph: the quagga herd moved north across the plain"
            )
            d = open_pdf(path)
            try:
                out = _attach_snippet_geometry(
                    [{"path": path, "page": 1, "excerpt": excerpt}], d
                )
            finally:
                d.close()
            m = out[0]
            assert "bbox" in m, m
            # Union must cover both blocks: from the heading's top (~60)
            # down into the body block (>=300).
            assert m["bbox"][1] < 130 and m["bbox"][3] > 300, m["bbox"]
            assert "geometry" not in m
        finally:
            unlink_quietly(f.name)

    # -- (3) unlocatable flag ------------------------------------------
    def test_unlocatable_excerpt_carries_marker(self, isolated_server):
        from pdf_mcp.tools._search_common import _attach_snippet_geometry
        from pdf_mcp.docopen import open_pdf
        import tempfile
        from pathlib import Path

        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 60), "Entirely different page content here.")
        f = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        f.close()
        doc.save(f.name)
        doc.close()
        try:
            path = str(Path(f.name).resolve())
            d = open_pdf(path)
            try:
                out = _attach_snippet_geometry(
                    [
                        {
                            "path": path,
                            "page": 1,
                            "excerpt": "text not on the page at all",
                        }
                    ],
                    d,
                )
            finally:
                d.close()
            m = out[0]
            assert m.get("geometry") == "unlocatable"
            assert "bbox" not in m
        finally:
            unlink_quietly(f.name)

    def test_auto_snippet_response_has_geometry_or_marker(
        self, isolated_server, monkeypatch, tmp_path
    ):
        d = tmp_path / "gm"
        d.mkdir()
        for name in ("a.pdf", "b.pdf"):
            doc = pymupdf.open()
            page = doc.new_page()
            page.insert_textbox(
                pymupdf.Rect(50, 60, 550, 200),
                f"The quarterly budget increased in file {name} and the "
                "figures were reconciled against audited statements.",
            )
            doc.save(str(d / name))
            doc.close()
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        result = pdf_corpus_search(str(d), "budget", excerpt_style="auto")
        assert result["excerpt_routing"]["unit"] == "snippet"
        for m in result["matches"]:
            assert ("bbox" in m) or (m.get("geometry") == "unlocatable"), m

    # -- (2b) geometry must be validated against its own crop ----------
    def test_snippet_bbox_always_contains_its_excerpt(self, isolated_server):
        """Round-4 finding: an excerpt's head-line probe can match the
        wrong block (cached column-aware text vs layout blocks), producing
        a bbox that does not overlap the quoted text at all (1803.03635
        p26: bbox pointed at a figure region 200pt above the sentence).
        Invariant: every emitted snippet bbox, cropped, must contain a
        fragment of its own excerpt; otherwise degrade to a validated
        single block (geometry: 'partial') or 'unlocatable'."""
        from pathlib import Path

        real = Path(__file__).parent.parent / "benchmark_data" / ".reading_order_pdfs"
        docs = [real / "1803.03635.pdf", real / "2205.14135.pdf"]
        if not all(d.exists() for d in docs):
            pytest.skip("real corpus not fetched")
        # Both documents AND-match the query, so auto routes to snippet
        # even in this two-doc corpus (fast to warm in the isolated cache).
        result = pdf_corpus_search(
            [str(d) for d in docs],
            "lottery ticket pruning",
            excerpt_style="auto",
            top_k=10,
            budget_seconds=120,
        )
        assert result["excerpt_routing"]["unit"] == "snippet", result["excerpt_routing"]
        assert "error" not in result, result
        checked = 0
        for m in result["matches"]:
            if "bbox" not in m:
                continue
            checked += 1
            from pdf_mcp.backend.geometry import Rect as GeomRect
            from pdf_mcp.docopen import open_pdf

            doc = open_pdf(m["path"])
            try:
                crop = doc[m["page"] - 1].get_text(clip=GeomRect(*m["bbox"]))
            finally:
                doc.close()
            frag = m["excerpt"].replace("...", "").strip()
            mid = " ".join(frag[len(frag) // 2 - 30 : len(frag) // 2 + 30].split())
            head = " ".join(frag[:50].split())
            crop_n = " ".join(crop.split())
            assert (mid and mid in crop_n) or (head and head in crop_n), (
                m["page"],
                m["bbox"],
                m["excerpt"][:60],
            )
        assert checked, "no geometry-carrying hits to validate"


class TestScannedDocSignals:
    """Truth-telling signals for scanned/zero-text documents (2026-09-03
    spec): a zero-hit search over unextractable text must be
    distinguishable from a true negative."""

    def test_server_info_ocr_description_is_opt_in(self, isolated_server):
        from pdf_mcp.server import server_info

        desc = server_info()["features"]["extraction"]["ocr"]["description"]
        assert "auto-detected" not in desc
        assert "opt-in" in desc.lower()
        assert "ocr=true" in desc.lower()
        # Issue #103: corpus warm OCRs image-only pages by default.
        assert "pdf_corpus_warm" in desc
        assert "never run ocr" not in desc.lower()

    def test_warm_rows_carry_text_coverage(
        self, corpus_dir, sample_pdf_scanned, isolated_server
    ):
        paths = [str(corpus_dir / "alpha.pdf"), sample_pdf_scanned]
        result = pdf_corpus_warm(paths)
        by_path = {d["path"]: d for d in result["docs"]}
        assert by_path[str(corpus_dir / "alpha.pdf")]["text_coverage"] == "full"
        assert by_path[sample_pdf_scanned]["text_coverage"] == "none"

        # A cached doc with no extractable text stays listed: it needs
        # OCR, and the count alone would hide that.
        again = pdf_corpus_warm(paths)
        by_path = {d["path"]: d for d in again["docs"]}
        assert {d["status"] for d in again["docs"]} == {"cached"}
        assert list(by_path) == [sample_pdf_scanned]
        assert by_path[sample_pdf_scanned]["text_coverage"] == "none"
        assert again["cached_docs"] == 2

        # detail=True lists the full-text cached doc with its label too
        full = pdf_corpus_warm(paths, detail=True)
        by_path = {d["path"]: d for d in full["docs"]}
        assert by_path[str(corpus_dir / "alpha.pdf")]["text_coverage"] == "full"

    def test_corpus_search_flags_low_text_coverage(
        self, corpus_dir, sample_pdf_scanned, isolated_server
    ):
        paths = [str(corpus_dir / "alpha.pdf"), sample_pdf_scanned]
        pdf_corpus_warm(paths)
        result = pdf_corpus_search(paths, "budget", mode="keyword")
        assert result["low_text_coverage"] == {sample_pdf_scanned: "none"}

    def test_corpus_search_low_text_coverage_empty_when_healthy(
        self, corpus_dir, isolated_server
    ):
        pdf_corpus_warm(str(corpus_dir))
        result = pdf_corpus_search(str(corpus_dir), "budget", mode="keyword")
        assert result["low_text_coverage"] == {}

    def test_pdf_search_reports_text_coverage_none(
        self, sample_pdf_scanned, isolated_server
    ):
        result = pdf_search(sample_pdf_scanned, "budget", mode="keyword")
        assert "error" not in result
        assert result["total_matches"] == 0
        assert result["text_coverage"] == "none"

    def test_pdf_search_reports_text_coverage_full_and_partial(
        self, sample_pdf, sample_pdf_mixed, isolated_server
    ):
        assert (
            pdf_search(sample_pdf, "budget", mode="keyword")["text_coverage"] == "full"
        )
        assert (
            pdf_search(sample_pdf_mixed, "text", mode="keyword")["text_coverage"]
            == "partial"
        )


class TestLazySemanticSpan:
    """Paragraph and window styles compute the anchored semantic span
    only when they fall back to the incoming excerpt (blockless page),
    never up front for every semantic-only hit: the span search encodes
    candidate windows and doubled pure-semantic paragraph latency."""

    @pytest.fixture
    def text_pdf(self, tmp_path):
        filler = (
            "Routine administrative preface text about formatting, "
            "circulation lists, and archival numbering. " * 30
        )
        answer = (
            "The zonkey enclosure was rebuilt with reinforced fencing after "
            "the spring flood, and zonkey feeding schedules moved to dawn. "
            "Zonkey welfare reports are filed monthly. " * 5
        )
        d = tmp_path / "corpus"
        d.mkdir()
        other = "Nothing notable happened this quarter. " * 20
        # Several blocks per page, each under the paragraph cap, so the
        # paragraph picker has something to choose; the page as a whole
        # is long enough to split into several embedding chunks.
        for name, tail in [("target.pdf", answer), ("other.pdf", other)]:
            doc = pymupdf.open()
            page = doc.new_page()
            y = 40
            for third in range(3):
                piece = filler[third * 1000 : (third + 1) * 1000]
                page.insert_textbox(pymupdf.Rect(40, y, 560, y + 170), piece)
                y += 185
            page.insert_textbox(pymupdf.Rect(40, y, 560, y + 200), tail)
            doc.save(str(d / name))
            doc.close()
        return d

    @pytest.fixture
    def scan_pdf(self, tmp_path, isolated_server):
        cache, _ = isolated_server
        path = tmp_path / "scan.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 200, 200), False)
        pix.clear_with(255)
        page.insert_image(pymupdf.Rect(40, 40, 240, 240), pixmap=pix)
        doc.save(str(path))
        doc.close()
        filler = (
            "Routine administrative preface text about formatting, "
            "circulation lists, and archival numbering. " * 30
        )
        answer = (
            "The zonkey enclosure was rebuilt with reinforced fencing after "
            "the spring flood, and zonkey feeding schedules moved to dawn. "
            "Zonkey welfare reports are filed monthly. " * 5
        )
        cache.save_page_text(str(path), 0, filler + answer, source="ocr")
        return str(path)

    @staticmethod
    def _count_spans(monkeypatch):
        from pdf_mcp.tools import _search_common

        TestSingleDocSnippetSemanticAnchoring._zonkey_embedder(monkeypatch)
        real = _search_common._semantic_snippet_excerpt
        calls: list[int] = []

        def counting(*args, **kwargs):
            calls.append(1)
            return real(*args, **kwargs)

        monkeypatch.setattr(_search_common, "_semantic_snippet_excerpt", counting)
        return calls

    @staticmethod
    def _assert_clean(matches):
        assert matches
        for m in matches:
            private = [k for k in m if k.startswith("_")]
            assert not private, private
            assert isinstance(m["excerpt"], str) and m["excerpt"], m

    # Window anchors on the best embedding chunk, so it never needs the
    # span on a page with text blocks, whatever the query. Paragraph picks
    # by query-token overlap, so it only skips the span when a query
    # token is on the page; in pure semantic mode that page is still a
    # semantic-only hit (the keyword arm does not run).
    @pytest.mark.parametrize(
        "mode, style, query",
        [
            ("semantic", "window", "quagga"),
            ("auto", "window", "quagga"),
            ("semantic", "paragraph", "zonkey"),
        ],
    )
    def test_single_doc_text_page_skips_span(
        self, text_pdf, isolated_server, monkeypatch, mode, style, query
    ):
        calls = self._count_spans(monkeypatch)
        result = pdf_search(
            str(text_pdf / "target.pdf"), query, mode=mode, excerpt_style=style
        )
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        assert "zonkey" in result["matches"][0]["excerpt"].lower()
        assert calls == [], f"span computed {len(calls)}x on a text page"

    @pytest.mark.parametrize(
        "mode, style, query",
        [
            ("semantic", "window", "quagga"),
            ("auto", "window", "quagga"),
            ("semantic", "paragraph", "zonkey"),
        ],
    )
    def test_corpus_text_page_skips_span(
        self, text_pdf, isolated_server, monkeypatch, mode, style, query
    ):
        calls = self._count_spans(monkeypatch)
        result = pdf_corpus_search(str(text_pdf), query, mode=mode, excerpt_style=style)
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        # Paragraph falls back (and computes the span) on hits whose page
        # holds no query token: here that is other.pdf in semantic mode.
        expected = (
            sum(1 for m in result["matches"] if not m["path"].endswith("target.pdf"))
            if style == "paragraph"
            else 0
        )
        assert len(calls) == expected, f"span computed {len(calls)}x, want {expected}"

    @pytest.mark.parametrize("mode", ["semantic", "auto"])
    def test_paragraph_without_query_token_falls_back_to_span(
        self, text_pdf, isolated_server, monkeypatch, mode
    ):
        # No block holds a query token, so the picker has nothing and the
        # paragraph step keeps the incoming excerpt: the span is computed
        # then, once per hit, and it is the anchored zonkey text rather
        # than the page top.
        calls = self._count_spans(monkeypatch)
        result = pdf_search(
            str(text_pdf / "target.pdf"),
            "quagga",
            mode=mode,
            excerpt_style="paragraph",
        )
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        top = result["matches"][0]
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()
        assert len(calls) == len(result["matches"]), calls

    def test_single_doc_snippet_stays_eager(
        self, text_pdf, isolated_server, monkeypatch
    ):
        calls = self._count_spans(monkeypatch)
        result = pdf_search(
            str(text_pdf / "target.pdf"),
            "quagga",
            mode="semantic",
            excerpt_style="snippet",
        )
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        assert calls, "snippet path must compute the anchored span"

    def test_corpus_snippet_stays_eager(self, text_pdf, isolated_server, monkeypatch):
        calls = self._count_spans(monkeypatch)
        result = pdf_corpus_search(
            str(text_pdf), "quagga", mode="semantic", excerpt_style="snippet"
        )
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        assert calls, "snippet path must compute the anchored span"

    @pytest.mark.parametrize("style", ["paragraph", "window"])
    def test_blockless_page_resolves_span_on_fallback(
        self, scan_pdf, isolated_server, monkeypatch, style
    ):
        calls = self._count_spans(monkeypatch)
        result = pdf_search(scan_pdf, "quagga", mode="semantic", excerpt_style=style)
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        top = result["matches"][0]
        assert top["source"] == "ocr"
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert "administrative preface" not in top["excerpt"].lower()
        assert len(calls) == 1, calls

    def test_corpus_blockless_page_resolves_span_on_fallback(
        self, scan_pdf, tmp_path, isolated_server, monkeypatch
    ):
        calls = self._count_spans(monkeypatch)
        result = pdf_corpus_search(
            [scan_pdf], "quagga", mode="semantic", excerpt_style="paragraph"
        )
        assert "error" not in result, result
        self._assert_clean(result["matches"])
        top = result["matches"][0]
        assert "zonkey" in top["excerpt"].lower(), top["excerpt"]
        assert len(calls) == 1, calls


class TestSemanticSnippetWholeTokens:
    """Semantic-only snippet excerpts were raw character windows: they
    ended mid-word ("atte|ntion") and never carried the "..." markers that
    keyword excerpts do, so one response mixed two excerpt shapes. The
    span is now widened to whole tokens and marked against the PAGE text,
    since a span at the start of a sub-page chunk is not the page start."""

    PAGE = (
        "Section 3.2.2 compares heads. While single-head attention is 0.9 "
        "BLEU worse than the best setting, quality also drops off with too "
        "many heads, as the table shows."
    )

    def _run(self, monkeypatch, span, chunk=None):
        from pdf_mcp.tools import _search_common

        monkeypatch.setattr(_core.cache, "get_page_text", lambda p, n: self.PAGE)
        monkeypatch.setattr(_search_common, "_best_span_in_text", lambda *a, **k: span)
        return _search_common._semantic_snippet_excerpt(
            "doc.pdf", 0, "attention heads", None, "fake", 60, chunk
        )

    def test_mid_word_end_is_widened_and_marked(self, monkeypatch):
        start = self.PAGE.index("While")
        end = self.PAGE.index("attention") + 4  # "atte|ntion"
        out = self._run(monkeypatch, self.PAGE[start:end])
        assert out == "...While single-head attention..."

    def test_mid_word_start_is_widened(self, monkeypatch):
        start = self.PAGE.index("single-head") + 3  # "sin|gle-head"
        end = self.PAGE.index(" BLEU")
        out = self._run(monkeypatch, self.PAGE[start:end])
        assert out == "...single-head attention is 0.9..."

    def test_span_from_a_chunk_is_marked_against_the_page(self, monkeypatch):
        chunk = self.PAGE[self.PAGE.index("quality") :]
        out = self._run(monkeypatch, chunk[:40], chunk=chunk)
        assert out.startswith("...quality also drops"), out
        assert out.endswith("..."), out

    def test_whole_page_span_has_no_markers(self, monkeypatch):
        assert self._run(monkeypatch, self.PAGE) == self.PAGE

    def test_unlocatable_span_is_returned_unchanged(self, monkeypatch):
        assert self._run(monkeypatch, "text from elsewhere") == "text from elsewhere"


class TestCorpusSearchSemanticPending:
    _fake_embedder = staticmethod(TestPdfCorpusSearchSemanticAuto._fake_embedder)

    @staticmethod
    def _failing_encoder(monkeypatch):
        import pdf_mcp.embedder as emb

        def boom(texts, model):
            raise RuntimeError("remote embedding backend died")

        def no_query(text, model):
            raise AssertionError("query must not be encoded while pending")

        monkeypatch.setattr(emb, "encode", boom)
        monkeypatch.setattr(emb, "encode_query", no_query)

    def test_pending_branch_on_encode_failure(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        self._failing_encoder(monkeypatch)
        r = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert "error" not in r
        assert r["search_mode"] == "keyword"
        assert r["semantic_pending"] is True
        assert "semantic_unavailable" not in r
        assert r["coverage"]["searched"] == 3
        assert r["matches"]
        assert r["unprocessed"] == []
        assert r["skipped"] == []
        assert r["warm_complete"] is False
        assert r["unwarmed"] == 3
        assert len(r["semantic_unprocessed"]) == 3
        assert r["keyword_match"] == "full"
        assert r["hint"].startswith("Keyword-only ranking: 3 of 3 documents")
        assert r["embeddings_pending"]["docs"] == 3
        assert r["embeddings_pending"]["pages"] == 7
        assert "est_seconds" not in r["embeddings_pending"]
        assert "died" in r["embeddings_pending"]["last_error"]
        assert r["next_call"] == {
            "tool": "pdf_corpus_warm",
            "args": {
                "paths": str(corpus_dir),
                "recursive": False,
                "embeddings": True,
                "budget_seconds": 300,
            },
        }

    def test_partial_and_none_tiers(self, corpus_dir, isolated_server, monkeypatch):
        self._fake_embedder(monkeypatch)
        self._failing_encoder(monkeypatch)
        partial = pdf_corpus_search(
            str(corpus_dir), "budget zebra quantum", mode="auto"
        )
        assert partial["keyword_match"] == "partial"
        assert "no page matched every query term" in partial["hint"]
        assert "following up per document" in partial["hint"]
        none = pdf_corpus_search(str(corpus_dir), "zzqxv", mode="auto")
        assert none["keyword_match"] == "none"
        assert none["matches"] == []

    def test_next_call_echoes_recursive(self, corpus_dir, isolated_server, monkeypatch):
        self._fake_embedder(monkeypatch)
        self._failing_encoder(monkeypatch)
        r = pdf_corpus_search(str(corpus_dir), "budget", mode="auto", recursive=True)
        assert r["next_call"]["args"]["recursive"] is True

    def test_converges_to_hybrid(self, corpus_dir, isolated_server, monkeypatch):
        self._fake_embedder(monkeypatch)
        self._failing_encoder(monkeypatch)
        first = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert first["semantic_pending"] is True
        self._fake_embedder(monkeypatch)  # encoder healthy again
        second = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert second["search_mode"] == "hybrid"
        assert second["warm_complete"] is True

    def test_fully_embedded_has_no_pending_keys(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        r = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert r["search_mode"] == "hybrid"
        for key in (
            "semantic_pending",
            "keyword_match",
            "hint",
            "embeddings_pending",
            "next_call",
        ):
            assert key not in r

    def test_semantic_mode_ignores_slice(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        from pdf_mcp import corpus

        # negative, not 0.0: a coarse clock (Windows, ~15 ms) can read an
        # elapsed 0.0 and let a zero slice embed after all
        monkeypatch.setattr(corpus, "SEARCH_EMBED_SLICE_SECONDS", -1.0)
        self._fake_embedder(monkeypatch)
        r = pdf_corpus_search(str(corpus_dir), "budget", mode="semantic")
        assert r["search_mode"] == "semantic"
        assert r["semantic_unprocessed"] == []

    def test_cold_auto_takes_the_slice(self, corpus_dir, isolated_server, monkeypatch):
        from pdf_mcp import corpus

        monkeypatch.setattr(corpus, "SEARCH_EMBED_SLICE_SECONDS", -1.0)
        self._fake_embedder(monkeypatch)
        r = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        # a negative slice embeds nothing on the extracting call
        assert r["search_mode"] == "keyword"
        assert r["semantic_pending"] is True

    def test_excerpt_auto_routes_on_pending_branch(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        self._fake_embedder(monkeypatch)
        self._failing_encoder(monkeypatch)
        r = pdf_corpus_search(
            str(corpus_dir), "budget", mode="auto", excerpt_style="auto"
        )
        assert "excerpt_routing" in r
        assert r["semantic_pending"] is True

    def test_semantic_mode_uses_single_pass_warm(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        from pdf_mcp import corpus

        seen = {}
        real = corpus.warm_docs

        def spy(*a, **k):
            seen.update(k)
            return real(*a, **k)

        monkeypatch.setattr(corpus, "warm_docs", spy)
        self._fake_embedder(monkeypatch)
        pdf_corpus_search(str(corpus_dir), "budget", mode="semantic")
        assert seen["text_first"] is False
        pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert seen["text_first"] is True

    def test_semantic_mode_never_hides_a_partial_doc(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        import time as _time

        from pdf_mcp import corpus

        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        self._fake_embedder(monkeypatch)
        import pdf_mcp.embedder as emb

        fast = emb.encode

        def slow(texts, model):
            _time.sleep(0.4)
            return fast(texts, model)

        monkeypatch.setattr(emb, "encode", slow)
        r = pdf_corpus_search(
            str(corpus_dir), "budget", mode="semantic", budget_seconds=1
        )
        model = r["model_name"]
        from pdf_mcp import _core

        incomplete = [
            p
            for p in (
                str(corpus_dir / n) for n in ("alpha.pdf", "bravo.pdf", "charlie.pdf")
            )
            if corpus._cached_pages(p, _core.cache, True, model) is None
        ]
        assert incomplete
        for p in incomplete:
            assert p in r["unprocessed"] or p in r["semantic_unprocessed"], p


class TestBackgroundEmbeddingAfterCorpusCalls:
    """Issue #89: what a corpus call leaves text-only keeps embedding after
    it returns, so the next call finds it embedded."""

    @pytest.fixture(autouse=True)
    def _enabled(self, monkeypatch):
        from pdf_mcp import corpus

        monkeypatch.setenv("PDF_MCP_BACKGROUND_EMBED", "1")
        # negative, not 0.0: a coarse clock (Windows) can read 0.0 elapsed
        monkeypatch.setattr(corpus, "SEARCH_EMBED_SLICE_SECONDS", -1.0)
        TestPdfCorpusSearchSemanticAuto._fake_embedder(monkeypatch)
        yield
        corpus.BACKGROUND_EMBED.stop()
        corpus.BACKGROUND_EMBED.join(5)

    def test_auto_search_hands_pending_docs_to_the_background(
        self, corpus_dir, isolated_server
    ):
        from pdf_mcp import corpus

        first = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert first["semantic_pending"] is True
        assert first["embeddings_pending"]["in_background"] == 3
        assert corpus.BACKGROUND_EMBED.join(15)

        again = pdf_corpus_search(str(corpus_dir), "budget", mode="auto")
        assert "semantic_pending" not in again
        assert again["search_mode"] == "hybrid"

    def test_warm_reports_and_finishes_in_the_background(
        self, corpus_dir, isolated_server, monkeypatch
    ):
        from pdf_mcp import corpus

        real = corpus._warm_sequential

        def no_embed_budget(pending, budget_seconds, start, clock, cache, emb, *a):
            # the embedding phase gets no time, as when text fills a budget
            if emb:
                budget_seconds = -1.0
            return real(pending, budget_seconds, start, clock, cache, emb, *a)

        monkeypatch.setattr(corpus, "_warm_sequential", no_embed_budget)
        first = pdf_corpus_warm(str(corpus_dir), embeddings=True)
        assert first["warm_complete"] is False
        assert first["embedding_in_background"] == 3
        assert corpus.BACKGROUND_EMBED.join(15)

        monkeypatch.setattr(corpus, "_warm_sequential", real)
        again = pdf_corpus_warm(str(corpus_dir), embeddings=True)
        assert again["warm_complete"] is True
        assert again["cached_without_embeddings"] == 0
        assert again["embedding_in_background"] == 0

    def test_cache_clear_stops_it(self, corpus_dir, isolated_server, monkeypatch):
        from pdf_mcp import corpus

        stopped = []
        monkeypatch.setattr(
            corpus.BACKGROUND_EMBED, "stop", lambda: stopped.append(True)
        )
        pdf_cache_clear(expired_only=False)
        assert stopped == [True]


@pytest.mark.skipif(
    __import__("sys").platform == "win32", reason="the fake Tesseract is a sh script"
)
def test_single_page_ocr_hang_fails_that_page_and_frees_the_server(
    isolated_server, sample_pdf_synthetic_scan, tmp_path, monkeypatch
):
    """One page OCRs in the server process while the call holds the PDF
    lock. A Tesseract that never finishes used to keep the lock forever and
    block every later tool call; now the page fails at the time limit and
    the next call runs."""
    import time

    from pdf_mcp import _core, extractor
    from pdf_mcp.backend import raster
    from tests.backend.test_raster import _hanging_tesseract

    exe, tessdata = _hanging_tesseract(tmp_path)
    monkeypatch.setenv("PDF_MCP_OCR", "pytesseract")
    monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
    monkeypatch.setattr(_core, "check_tesseract_available", lambda: None)
    monkeypatch.setattr(extractor, "find_tesseract", lambda: exe)
    monkeypatch.setattr(extractor, "_TESSDATA_PATH", tessdata)
    monkeypatch.setattr(raster, "OCR_TIMEOUT_SECONDS", 1)

    start = time.monotonic()
    result = pdf_read_pages(sample_pdf_synthetic_scan, "1", ocr=True)
    assert time.monotonic() - start < 30
    assert "error" not in result
    assert result["pages"][0]["source"] == "ocr_failed"

    after = pdf_info(sample_pdf_synthetic_scan)
    assert "error" not in after
