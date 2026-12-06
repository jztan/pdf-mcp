"""Keyword search on scripts with combining marks (Indic, Arabic, Hebrew)."""

import logging
import sqlite3

import pytest

import pdf_mcp.cache as cache_mod
from pdf_mcp.cache import PDFCache, _segment_split
from pdf_mcp.section_detector import Section


def _touch_pdf(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"%PDF-1.4\n")
    return str(p)


@pytest.fixture
def cache(tmp_path):
    return PDFCache(cache_dir=tmp_path / "c", ttl_hours=1)


def _schema(cache_obj, table):
    with sqlite3.connect(cache_obj.db_path) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
        ).fetchone()
    return row[0] if row else None


# --- Indic through the segmented path -------------------------------------


def test_segment_split_attaches_indic_marks():
    assert _segment_split("हिन्दी की") == "हि न् दी की"
    assert _segment_split(_segment_split("हिन्दी")) == _segment_split("हिन्दी")


def test_segment_split_cjk_unchanged():
    assert _segment_split("東京abc") == "東 京 abc"


def test_matra_trap_no_longer_matches(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "राम के घर")
    cache.save_page_text(p, 1, "सीता की बात")
    assert [r["page"] for r in cache.search_fts(p, "की", 10, 100)] == [2]


def test_word_inside_space_dropped_run_matches(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "उपयोगकरनेकी आवश्यकता")
    assert [r["page"] for r in cache.search_fts(p, "करने", 10, 100)] == [1]


def test_hindi_excerpt_is_original_text(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "यह हिन्दी भाषा है")
    assert "हिन्दी" in cache.search_fts(p, "हिन्दी", 10, 100)[0]["excerpt"]


def test_corpus_search_routes_indic_to_per_doc(cache, tmp_path):
    p1 = _touch_pdf(tmp_path, "a.pdf")
    p2 = _touch_pdf(tmp_path, "b.pdf")
    cache.save_page_text(p1, 0, "राम के घर")
    cache.save_page_text(p2, 0, "सीता की बात")
    assert cache.search_fts_corpus([p1, p2], "की", 10, 100) is None


def test_section_search_indic_title(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "परिचय यह एक परीक्षण है")
    cache.index_sections(
        p,
        [
            Section(
                title="परिचय",
                start_page=1,
                end_page=1,
                text="परिचय यह एक परीक्षण है",
                title_source="heading_detected",
            )
        ],
    )
    hits = cache.search_section_fts(p, "परीक्षण", 5)
    assert [h["title"] for h in hits] == ["परिचय"]


def test_mixed_english_hindi_query(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "COVID टीके सुरक्षित हैं")
    cache.save_page_text(p, 1, "COVID tests")
    assert [r["page"] for r in cache.search_fts(p, "COVID टीके", 10, 100)] == [1]


def test_probe_rejected_falls_back_without_rebuild_loop(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(cache_mod, "_TOKENIZER_SEGMENTED", "unicode61 nosuchoption 1")
    with caplog.at_level(logging.WARNING, logger="pdf_mcp.cache"):
        c = PDFCache(cache_dir=tmp_path / "c", ttl_hours=1)
    assert c.fts_tokenizer_segmented == "unicode61"
    assert "categories" in caplog.text
    first = _schema(c, "pdf_search_fts_cjk")
    PDFCache(cache_dir=tmp_path / "c", ttl_hours=1)
    PDFCache(cache_dir=tmp_path / "c", ttl_hours=1)
    assert _schema(c, "pdf_search_fts_cjk") == first


def test_segmented_tables_use_probed_tokenizer(cache):
    assert cache.fts_tokenizer_segmented == "unicode61 categories 'L* N* Co M*'"
    assert "categories" in _schema(cache, "pdf_search_fts_cjk")
    assert "categories" in _schema(cache, "pdf_section_fts_cjk")


def test_porter_tokenizer_unchanged(cache):
    assert "tokenize='porter unicode61'" in _schema(cache, "pdf_search_fts")
    assert "categories" not in _schema(cache, "pdf_search_fts")
