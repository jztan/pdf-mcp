"""page_layout_tables: the opt-in table add-on's cache rows."""

import os

import pytest

from pdf_mcp import layout_tables
from pdf_mcp.cache import PDFCache

TABLES = [{"header": ["", "2024"], "rows": [["Net sales", "1,234"]]}]


@pytest.fixture
def pdf(tmp_path):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"%PDF-1.4 stub")
    return str(p)


@pytest.fixture
def cache(tmp_path):
    return PDFCache(cache_dir=tmp_path / "cache")


def test_roundtrip(cache, pdf):
    cache.save_layout_tables(pdf, 3, "m1", TABLES)
    assert cache.get_layout_tables(pdf, 3, "m1") == TABLES


def test_empty_list_is_a_hit(cache, pdf):
    assert cache.get_layout_tables(pdf, 0, "m1") is None
    cache.save_layout_tables(pdf, 0, "m1", [])
    assert cache.get_layout_tables(pdf, 0, "m1") == []


def test_other_model_id_misses(cache, pdf):
    cache.save_layout_tables(pdf, 0, "m1", TABLES)
    assert cache.get_layout_tables(pdf, 0, "m2") is None


def test_version_bump_misses(cache, pdf, monkeypatch):
    cache.save_layout_tables(pdf, 0, "m1", TABLES)
    monkeypatch.setattr(
        "pdf_mcp.cache.LAYOUT_TABLE_VERSION", layout_tables.LAYOUT_TABLE_VERSION + 1
    )
    assert cache.get_layout_tables(pdf, 0, "m1") is None


def test_layout_rows_purged_with_doc(cache, pdf):
    cache.save_layout_tables(pdf, 0, "m1", TABLES)
    st = os.stat(pdf)
    os.utime(pdf, (st.st_atime, st.st_mtime + 10))
    assert cache.get_layout_tables(pdf, 0, "m1") is None  # stale by mtime
    cache._invalidate_file(pdf)
    with cache._connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM page_layout_tables").fetchone()[0]
    assert n == 0


def test_cache_clear_removes_rows(cache, pdf):
    cache.save_layout_tables(pdf, 0, "m1", TABLES)
    cache.clear_all()
    assert cache.get_layout_tables(pdf, 0, "m1") is None
    with cache._connect() as conn:
        n = conn.execute("SELECT COUNT(*) FROM page_layout_tables").fetchone()[0]
    assert n == 0


def test_stats_count_layout_tables(cache, pdf):
    cache.save_layout_tables(pdf, 0, "m1", TABLES)
    cache.save_layout_tables(pdf, 1, "m1", [])
    assert cache.get_stats()["total_layout_tables"] == 1


def test_dropped_on_extraction_version_bump(cache, pdf, tmp_path):
    """Add-on cells are filled from the same words page_text comes from, so a
    text-extraction change must not leave old add-on cells cached."""
    import sqlite3

    cache.save_layout_tables(pdf, 0, "m1", TABLES)
    with sqlite3.connect(cache.db_path) as conn:
        conn.execute("PRAGMA user_version = 1")
    reopened = PDFCache(cache_dir=cache.cache_dir, ttl_hours=1)
    assert reopened.get_layout_tables(pdf, 0, "m1") is None
