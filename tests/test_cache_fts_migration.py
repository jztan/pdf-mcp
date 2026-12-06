"""Existing caches pick up the combining-mark keyword fix on open.

A cache written before the change has porter tables without the ``orig_*``
columns and segmented (CJK) tables with the plain ``unicode61`` tokenizer.
Opening it must rebuild those tables from ``page_text`` (no re-extraction),
atomically, so that two servers opening it at once cannot double the rows.
"""

import multiprocessing
import os
import sqlite3

import pytest

from pdf_mcp.cache import PDFCache

_OLD_PORTER = (
    "CREATE VIRTUAL TABLE pdf_search_fts USING fts5("
    "file_path UNINDEXED, page_num UNINDEXED, text, "
    "tokenize='porter unicode61')"
)
_OLD_PORTER_SECTION = (
    "CREATE VIRTUAL TABLE pdf_section_fts USING fts5("
    "file_path UNINDEXED, section_id UNINDEXED, title, text, "
    "start_page UNINDEXED, end_page UNINDEXED, title_source UNINDEXED, "
    "tokenize='porter unicode61')"
)
_OLD_CJK = (
    "CREATE VIRTUAL TABLE pdf_search_fts_cjk USING fts5("
    "file_path UNINDEXED, page_num UNINDEXED, text, tokenize='unicode61')"
)
_OLD_CJK_SECTION = (
    "CREATE VIRTUAL TABLE pdf_section_fts_cjk USING fts5("
    "file_path UNINDEXED, section_id UNINDEXED, title, text, "
    "start_page UNINDEXED, end_page UNINDEXED, title_source UNINDEXED, "
    "tokenize='unicode61')"
)


def _touch_pdf(tmp_path, name):
    p = tmp_path / name
    p.write_bytes(b"%PDF-1.4\n")
    return str(p)


def _make_legacy_cache(cache_dir, docs, fts_language=None):
    """A cache whose FTS tables carry the pre-change schema and raw text.

    ``docs`` maps path -> list of page texts. page_text is written through
    the normal API; the FTS tables are then replaced by old-schema copies
    filled the way an old server filled them (raw text, no stripping, CJK
    mirror only for CJK pages).
    """
    cache = PDFCache(cache_dir=cache_dir, ttl_hours=None, fts_language=fts_language)
    for path, pages in docs.items():
        for i, text in enumerate(pages):
            cache.save_page_text(path, i, text)
    with sqlite3.connect(cache.db_path) as conn:
        for table in (
            "pdf_search_fts",
            "pdf_section_fts",
            "pdf_search_fts_cjk",
            "pdf_section_fts_cjk",
        ):
            conn.execute(f"DROP TABLE IF EXISTS {table}")
        for ddl in (_OLD_PORTER, _OLD_PORTER_SECTION, _OLD_CJK, _OLD_CJK_SECTION):
            conn.execute(ddl)
        for path, pages in docs.items():
            for i, text in enumerate(pages):
                conn.execute(
                    "INSERT INTO pdf_search_fts (file_path, page_num, text)"
                    " VALUES (?, ?, ?)",
                    (path, i, text),
                )
            conn.execute(
                "INSERT INTO pdf_section_fts (file_path, section_id, title, text,"
                " start_page, end_page, title_source) VALUES (?, 0, 't', 'x', 1, 1,"
                " 'heading_detected')",
                (path,),
            )
    return cache


def _schema(db_path, table):
    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = ?", (table,)
        ).fetchone()
    return row[0] if row else None


def _count(db_path, sql, args=()):
    with sqlite3.connect(db_path) as conn:
        return conn.execute(sql, args).fetchone()[0]


def test_old_schema_cache_rebuilt_without_reextraction(tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    legacy = _make_legacy_cache(tmp_path / "c", {p: ["قَالَ القَاضِي", "page two"]})
    before = _count(legacy.db_path, "SELECT COUNT(*) FROM page_text")

    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)

    assert "orig_text" in _schema(cache.db_path, "pdf_search_fts")
    assert "categories" in _schema(cache.db_path, "pdf_search_fts_cjk")
    assert [r["page"] for r in cache.search_fts(p, "قال", 10, 100)] == [1]
    assert "قَالَ" in cache.search_fts(p, "قال", 10, 100)[0]["excerpt"]
    assert _count(cache.db_path, "SELECT COUNT(*) FROM page_text") == before


def test_corpus_search_works_after_rebuild(tmp_path):
    p1 = _touch_pdf(tmp_path, "a.pdf")
    p2 = _touch_pdf(tmp_path, "b.pdf")
    _make_legacy_cache(tmp_path / "c", {p1: ["قَالَ القَاضِي"], p2: ["other"]})
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    result = cache.search_fts_corpus([p1, p2], "القاضي", 10, 100)
    assert result is not None
    assert [m["path"] for m in result.matches] == [p1]


def test_current_cache_is_not_rebuilt(tmp_path, caplog):
    p = _touch_pdf(tmp_path, "a.pdf")
    first = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    first.save_page_text(p, 0, "hello world")
    with sqlite3.connect(first.db_path) as conn:
        rowid = conn.execute("SELECT rowid FROM pdf_search_fts").fetchone()[0]
    with caplog.at_level("INFO", logger="pdf_mcp.cache"):
        PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert "rebuilt keyword index" not in caplog.text
    with sqlite3.connect(first.db_path) as conn:
        assert conn.execute("SELECT rowid FROM pdf_search_fts").fetchone()[0] == rowid


def _open_cache(cache_dir):
    os.environ.pop("PDF_MCP_CACHE_TTL", None)
    PDFCache(cache_dir=cache_dir, ttl_hours=None)


def test_concurrent_opens_leave_one_row_per_page(tmp_path):
    docs = {
        _touch_pdf(tmp_path, f"d{i}.pdf"): [f"page {j} قَالَ" for j in range(30)]
        for i in range(10)
    }
    legacy = _make_legacy_cache(tmp_path / "c", docs)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_open_cache, args=(tmp_path / "c",)) for _ in range(3)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(60)
        assert proc.exitcode == 0
    fts = _count(legacy.db_path, "SELECT COUNT(*) FROM pdf_search_fts")
    pages = _count(
        legacy.db_path,
        "SELECT COUNT(*) FROM (SELECT DISTINCT file_path, page_num FROM page_text)",
    )
    assert fts == pages == 300


def test_refill_picks_latest_row_per_page_with_two_ocr_langs(tmp_path):
    p = _touch_pdf(tmp_path, "o.pdf")
    legacy = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    legacy.save_page_text(p, 0, "older ocr text", source="ocr", ocr_lang="eng")
    legacy.save_page_text(p, 0, "newer ocr قَالَ", source="ocr", ocr_lang="ara")
    with sqlite3.connect(legacy.db_path) as conn:
        conn.execute("DROP TABLE pdf_search_fts")
        conn.execute(_OLD_PORTER)
        conn.execute(
            "INSERT INTO pdf_search_fts (file_path, page_num, text) VALUES (?, 0, ?)",
            (p, "newer ocr قَالَ"),
        )
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert (
        _count(
            cache.db_path,
            "SELECT COUNT(*) FROM pdf_search_fts WHERE file_path = ?",
            (p,),
        )
        == 1
    )
    assert [r["page"] for r in cache.search_fts(p, "قال", 10, 100)] == [1]


def test_section_tables_recreated_empty(tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    _make_legacy_cache(tmp_path / "c", {p: ["text"]})
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert "orig_title" in _schema(cache.db_path, "pdf_section_fts")
    assert _count(cache.db_path, "SELECT COUNT(*) FROM pdf_section_fts") == 0
    assert cache.get_section_fts_coverage(p) == 0


def test_segmented_mirror_refilled_with_indic_pages(tmp_path):
    hindi = _touch_pdf(tmp_path, "h.pdf")
    cjk = _touch_pdf(tmp_path, "j.pdf")
    latin = _touch_pdf(tmp_path, "l.pdf")
    _make_legacy_cache(
        tmp_path / "c",
        {hindi: ["राम के घर", "सीता की बात"], cjk: ["東京の話"], latin: ["plain"]},
    )
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    paths = {
        r[0]
        for r in sqlite3.connect(cache.db_path).execute(
            "SELECT file_path FROM pdf_search_fts_cjk"
        )
    }
    assert paths == {hindi, cjk}
    assert cache.get_fts_page_counts(hindi, "की") == {1: 1}


def test_german_mirror_restemmed_for_strippable_docs(tmp_path):
    ar = _touch_pdf(tmp_path, "a.pdf")
    de = _touch_pdf(tmp_path, "d.pdf")
    legacy = _make_legacy_cache(
        tmp_path / "c", {ar: ["قَالَ القَاضِي"], de: ["Die Kündigung"]}, "de"
    )
    with sqlite3.connect(legacy.db_path) as conn:
        conn.execute(
            "UPDATE pdf_search_fts_de SET text = ? WHERE file_path = ?",
            ("قَالَ القَاضِي", ar),
        )
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None, fts_language="de")
    assert [r["page"] for r in cache.search_fts(ar, "قال", 10, 100)] == [1]
    assert [r["page"] for r in cache.search_fts(de, "kündigen", 10, 100)] == [1]


def test_old_server_rows_restripped_at_open(tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    cache.save_page_text(p, 0, "placeholder")
    with sqlite3.connect(cache.db_path) as conn:
        conn.execute("DELETE FROM pdf_search_fts")
        conn.execute(
            "INSERT INTO pdf_search_fts (file_path, page_num, text) VALUES (?, 0, ?)",
            (p, "قَالَ القَاضِي"),
        )
    reopened = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert [
        r["page"] for r in reopened.search_fts_corpus([p], "قال", 10, 100).matches
    ] == [1]


def test_cache_clear_removes_all_fts_rows(tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    cache.save_page_text(p, 0, "قَالَ القَاضِي 東京 हिन्दी")
    cache.clear_all()
    for table in ("pdf_search_fts", "pdf_search_fts_cjk", "pdf_section_fts"):
        assert _count(cache.db_path, f"SELECT COUNT(*) FROM {table}") == 0


@pytest.mark.parametrize("swap_twice", [False, True])
def test_rebuild_is_idempotent(tmp_path, swap_twice):
    p = _touch_pdf(tmp_path, "a.pdf")
    _make_legacy_cache(tmp_path / "c", {p: ["قَالَ", "two"]})
    PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    if swap_twice:
        PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert _count(cache.db_path, "SELECT COUNT(*) FROM pdf_search_fts") == 2


# --- final review fixes -----------------------------------------------------


def test_interrupted_refill_resumes_on_next_open(tmp_path, monkeypatch):
    hindi = _touch_pdf(tmp_path, "h.pdf")
    _make_legacy_cache(tmp_path / "c", {hindi: ["राम के घर", "सीता की बात"]})

    def boom(self, *args, **kwargs):
        raise RuntimeError("killed mid refill")

    monkeypatch.setattr(PDFCache, "_refill_mirror_per_doc", boom)
    with pytest.raises(RuntimeError):
        PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    monkeypatch.undo()

    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert cache.get_fts_page_counts(hindi, "की") == {1: 1}


def test_locked_refill_does_not_abort_startup(tmp_path, monkeypatch):
    hindi = _touch_pdf(tmp_path, "h.pdf")
    _make_legacy_cache(tmp_path / "c", {hindi: ["राम के घर", "सीता की बात"]})

    def locked(self, *args, **kwargs):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(PDFCache, "_refill_mirror_per_doc", locked)
    PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)  # must not raise
    monkeypatch.undo()
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert cache.get_fts_page_counts(hindi, "की") == {1: 1}


def test_restrip_scans_only_rows_written_since_last_open(tmp_path, monkeypatch):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache = PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    for i in range(5):
        cache.save_page_text(p, i, f"page {i}")
    PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    assert (
        _count(cache.db_path, "SELECT value FROM fts_state WHERE key='restrip_rowid'")
        >= 5
    )
    seen = []
    real_connect = PDFCache._connect

    def traced(self):
        conn = real_connect(self)
        conn.set_trace_callback(seen.append)
        return conn

    monkeypatch.setattr(PDFCache, "_connect", traced)
    PDFCache(cache_dir=tmp_path / "c", ttl_hours=None)
    scans = [sql for sql in seen if "orig_text IS NULL" in sql]
    assert scans and all("rowid >" in sql for sql in scans)
