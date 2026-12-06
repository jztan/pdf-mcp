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


# --- Arabic/Hebrew optional marks ------------------------------------------


def _pages(results):
    return [r["page"] for r in results]


def test_unvoweled_query_finds_voweled_page(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache.save_page_text(p, 0, "قَالَ القَاضِي إِنَّ الحُكْمَ نِهَائِيٌّ")
    assert _pages(cache.search_fts(p, "قال", 10, 100)) == [1]


def test_voweled_query_finds_unvoweled_page(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache.save_page_text(p, 0, "قال القاضي إن الحكم نهائي")
    assert _pages(cache.search_fts(p, "قَالَ", 10, 100)) == [1]


def test_hebrew_points_ignored(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "בְּרֵאשִׁית בָּרָא אֱלֹהִים")
    assert _pages(cache.search_fts(p, "בראשית", 10, 100)) == [1]


def test_excerpt_keeps_original_marks(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache.save_page_text(p, 0, "قَالَ القَاضِي إِنَّ الحُكْمَ نِهَائِيٌّ")
    assert "قَالَ" in cache.search_fts(p, "قال", 10, 100)[0]["excerpt"]


def test_corpus_search_excerpt_keeps_marks(cache, tmp_path):
    p1 = _touch_pdf(tmp_path, "a.pdf")
    p2 = _touch_pdf(tmp_path, "b.pdf")
    cache.save_page_text(p1, 0, "قَالَ القَاضِي كلمة")
    cache.save_page_text(p2, 0, "شيء آخر")
    result = cache.search_fts_corpus([p1, p2], "القاضي", 10, 100)
    assert [m["path"] for m in result.matches] == [p1]
    assert "القَاضِي" in result.matches[0]["excerpt"]


def test_section_title_keeps_marks(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "בְּרֵאשִׁית בָּרָא")
    cache.index_sections(
        p,
        [
            Section(
                title="בְּרֵאשִׁית",
                start_page=1,
                end_page=1,
                text="בְּרֵאשִׁית בָּרָא",
            )
        ],
    )
    hits = cache.search_section_fts(p, "בראשית", 5)
    assert [h["title"] for h in hits] == ["בְּרֵאשִׁית"]


def test_cjk_section_title_restore_keeps_marks(cache, tmp_path):
    p = _touch_pdf(tmp_path, "m.pdf")
    title = "東京 قَالَ"
    cache.save_page_text(p, 0, title)
    cache.index_sections(
        p, [Section(title=title, start_page=1, end_page=1, text=title)]
    )
    hits = cache.search_section_fts(p, "東京", 5)
    assert [h["title"] for h in hits] == [title]


def test_cjk_excerpt_matches_unvoweled_query_on_voweled_page(cache, tmp_path):
    p = _touch_pdf(tmp_path, "m.pdf")
    cache.save_page_text(p, 0, "東京 قَالَ القَاضِي")
    hits = cache.search_fts(p, "東京 قال", 10, 100)
    assert _pages(hits) == [1]
    assert "قَالَ" in hits[0]["excerpt"]


def test_mixed_script_page_english_excerpt_unchanged(tmp_path):
    text = "The court ruled on Monday. قَالَ القَاضِي إِنَّ الحُكْمَ نِهَائِيٌّ"
    latin_only = "The court ruled on Monday."
    a = PDFCache(cache_dir=tmp_path / "a", ttl_hours=1)
    b = PDFCache(cache_dir=tmp_path / "b", ttl_hours=1)
    pa = _touch_pdf(tmp_path, "x.pdf")
    a.save_page_text(pa, 0, text)
    b.save_page_text(pa, 0, latin_only)
    excerpt = a.search_fts(pa, "court", 10, 40)[0]["excerpt"]
    assert excerpt.startswith(b.search_fts(pa, "court", 10, 40)[0]["excerpt"][:20])


def test_marks_only_query_returns_empty(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache.save_page_text(p, 0, "قَالَ القَاضِي")
    assert cache.search_fts(p, "ـَـ", 10, 100) == []


def test_snippet_boundary_on_stripped_mark(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    words = ["كَلِمَةٌ"] * 40 + ["القَاضِي"] + ["كَلِمَةٌ"] * 40
    cache.save_page_text(p, 0, " ".join(words))
    excerpt = cache.search_fts(p, "القاضي", 10, 60)[0]["excerpt"]
    body = excerpt.strip(".").strip()
    assert "القَاضِي" in body
    for token in body.split():
        assert token in ("كَلِمَةٌ", "القَاضِي"), token


def test_latin_rows_store_null_orig(cache, tmp_path):
    p = _touch_pdf(tmp_path, "l.pdf")
    cache.save_page_text(p, 0, "plain latin text")
    with sqlite3.connect(cache.db_path) as conn:
        (orig,) = conn.execute("SELECT orig_text FROM pdf_search_fts").fetchone()
    assert orig is None


def test_temp_fill_with_two_ocr_langs_still_searches(cache, tmp_path):
    p = _touch_pdf(tmp_path, "o.pdf")
    cache.save_page_text(p, 0, "قَالَ القَاضِي", source="ocr", ocr_lang="ara")
    cache.save_page_text(p, 0, "قَالَ القَاضِي", source="ocr", ocr_lang="ara+eng")
    assert _pages(cache.search_fts(p, "قال", 10, 100)) == [1]


# --- other query-vs-text comparisons ---------------------------------------


def test_page_counts_agree_with_match_on_voweled_query(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache.save_page_text(p, 0, "قال القاضي")
    assert _pages(cache.search_fts(p, "قَالَ", 10, 100)) == [1]
    assert cache.get_fts_page_counts(p, "قَالَ") == {0: 1}


def test_page_counts_unvoweled_query_on_voweled_page(cache, tmp_path):
    p = _touch_pdf(tmp_path, "a.pdf")
    cache.save_page_text(p, 0, "قَالَ القَاضِي")
    assert cache.get_fts_page_counts(p, "قال") == {0: 1}


def test_segmented_page_counts_ignore_marks(cache, tmp_path):
    p = _touch_pdf(tmp_path, "m.pdf")
    # The segmented count joins query words into one needle (existing rule),
    # so the page holds the run without a space.
    cache.save_page_text(p, 0, "東京قَالَ")
    assert cache.get_fts_page_counts(p, "東京قال") == {0: 1}


# --- final review fixes -----------------------------------------------------


def test_mixed_query_latin_token_is_case_insensitive(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "COVID-19 Vaccine information. टीके सुरक्षित हैं")
    for q in ("Vaccine टीके", "vaccine टीके", "VACCINE टीके"):
        assert _pages(cache.search_fts(p, q, 10, 100)) == [1], q


def test_multi_word_indic_page_counts(cache, tmp_path):
    p = _touch_pdf(tmp_path, "h.pdf")
    cache.save_page_text(p, 0, "यह हिन्दी भाषा है और information")
    assert _pages(cache.search_fts(p, "हिन्दी भाषा", 10, 100)) == [1]
    assert cache.get_fts_page_counts(p, "हिन्दी भाषा") == {0: 2}
    assert cache.get_fts_page_counts(p, "information हिन्दी") == {0: 2}


def _per_char_contains(text):
    """The pre-fix implementation: a Python loop over every character."""
    from pdf_mcp.cache import _SEGMENTED_RANGES

    return any(any(lo <= ord(ch) <= hi for lo, hi in _SEGMENTED_RANGES) for ch in text)


def _per_char_split(text):
    """The pre-fix `_segment_split` loop, kept as a timing reference."""
    import unicodedata

    from pdf_mcp.cache import _INDIC_RANGES, _SEGMENTED_RANGES

    out = []
    for ch in text:
        seg = any(lo <= ord(ch) <= hi for lo, hi in _SEGMENTED_RANGES)
        indic = any(lo <= ord(ch) <= hi for lo, hi in _INDIC_RANGES)
        if indic and unicodedata.category(ch) in ("Mn", "Mc", "Me"):
            if out and out[-1] == " ":
                out.pop()
            out += [ch, " "]
        elif seg:
            out += [" ", ch, " "]
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def _best_time(fn, arg, repeat):
    import time

    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        for _ in range(repeat):
            fn(arg)
        best = min(best, time.perf_counter() - start)
    return best


# Timing is relative to the pre-fix per-character implementation measured in
# the same process, so a slow or loaded CI runner cancels out.
def test_contains_segmented_is_fast_on_latin_pages():
    from pdf_mcp.cache import _contains_segmented

    page = "The quick brown fox jumps over the lazy dog. " * 100  # ~4.5 KB
    assert not _contains_segmented(page)
    new = _best_time(_contains_segmented, page, 50)
    old = _best_time(_per_char_contains, page, 50)
    assert new < old / 5, (new, old)


def test_segment_split_is_fast_on_indic_pages():
    page = "यह हिन्दी भाषा का एक लंबा वाक्य है। " * 120  # ~4.5 KB
    assert _segment_split(page) == _per_char_split(page)
    new = _best_time(_segment_split, page, 20)
    old = _best_time(_per_char_split, page, 20)
    # Measured 9.1x locally (macOS, Python 3.13) and 2.0x on the Windows
    # Python 3.11 CI runner; 1.5x still fails a return to the per-char loop.
    assert new < old / 1.5, (new, old)


def test_segment_split_mixed_runs():
    assert _segment_split("टीकेabc") == "टी के abc"
    assert _segment_split("abc東京def") == "abc 東 京 def"


def test_tied_pages_keep_page_order_when_written_out_of_order(cache, tmp_path):
    p = _touch_pdf(tmp_path, "t.pdf")
    for i in (2, 0, 1):
        cache.save_page_text(p, i, "alpha beta gamma")
    assert _pages(cache.search_fts(p, "alpha", 10, 100)) == [1, 2, 3]
