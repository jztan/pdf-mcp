"""pdf_read_pages with the opt-in table add-on (stubbed model output)."""

import pymupdf
import pytest

from pdf_mcp import _core, layout_tables, model_store
from pdf_mcp.docopen import open_pdf
from pdf_mcp.tools import _layout_addon
from pdf_mcp.tools.read import pdf_read_pages

PROSE = (
    "Net sales rose in 2024 as described in Note 4. Net sales in 2023 were "
    "lower, and the 2024 figures below compare the two years."
)


@pytest.fixture(autouse=True)
def _in_process_inference(monkeypatch):
    """Stub sessions cannot cross into the worker process."""
    monkeypatch.setattr(layout_tables, "ISOLATE", False)


def _financial_page(doc):
    """Prose that repeats the table's terms, an unruled two-year table, and a
    ruled datasheet table, on one page."""
    page = doc.new_page(width=612, height=792)
    for i in range(3):
        page.insert_text((50, 60 + 14 * i), PROSE[:90] if i % 2 else PROSE[90:])
    y = 140
    page.insert_text((300, y), "2024")
    page.insert_text((400, y), "2023")
    for label, a, b in [
        ("Net sales", "1,234", "5,678"),
        ("Cost", "10", "20"),
        ("Total", "1,244", "5,698"),
    ]:
        y += 16
        page.insert_text((60, y), label)
        page.insert_text((300, y), a)
        page.insert_text((400, y), b)
    # Ruled datasheet table, grid lines in both directions.
    x0, y0, cw, rh = 60, 400, 120, 20
    for r in range(4):
        page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
    for c in range(4):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
    cells = [["Param", "MIN", "MAX"], ["Vcc", "4.5", "16"], ["Icc", "3", "6"]]
    for r, row in enumerate(cells):
        for c, text in enumerate(row):
            page.insert_text((x0 + c * cw + 5, y0 + r * rh + 14), text)


ADDON_TABLE = {
    "bbox": [55.0, 128.0, 450.0, 192.0],
    "row_count": 4,
    "col_count": 3,
    "header": ["", "2024", "2023"],
    "rows": [
        ["Net sales", "1,234", "5,678"],
        ["Cost", "10", "20"],
        ["Total", "1,244", "5,698"],
    ],
    "row_bboxes": [
        [55.0, 145.0, 450.0, 160.0],
        [55.0, 161.0, 450.0, 176.0],
        [55.0, 177.0, 450.0, 192.0],
    ],
    "columns_reliable": True,
    "split_cells": 0,
}


@pytest.fixture
def fin_pdf(tmp_path):
    doc = pymupdf.open()
    _financial_page(doc)
    page = doc.new_page(width=612, height=792)  # page 2: image only, no text
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), 0)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 300, 300), pixmap=pix)
    path = tmp_path / "fin.pdf"
    doc.save(path)
    doc.close()
    return str(path)


@pytest.fixture
def addon_on(isolated_server, monkeypatch):
    calls = []

    def fake_extract(image, words, rect, sessions):
        calls.append(len(words))
        return [dict(ADDON_TABLE)]

    monkeypatch.setattr(_core, "TABLE_ADDON", True)
    monkeypatch.setattr(model_store, "ensure", lambda **kw: ("ready", "/models"))
    monkeypatch.setattr(layout_tables.Sessions, "get", classmethod(lambda c, d: None))
    monkeypatch.setattr(layout_tables, "extract_page", fake_extract)
    return calls


def _layout_rows(cache):
    with cache._connect() as conn:
        return conn.execute("SELECT COUNT(*) FROM page_layout_tables").fetchone()[0]


def test_off_output_has_no_addon_fields(isolated_server, fin_pdf, monkeypatch):
    monkeypatch.setattr(_core, "TABLE_ADDON", False)
    out = pdf_read_pages(fin_pdf, "1")
    page = out["pages"][0]
    assert "table_model" not in page
    for t in page["tables"]:
        assert "source" not in t and "group_id" not in t


def test_off_ignores_cached_layout_rows(isolated_server, fin_pdf, monkeypatch):
    cache, _ = isolated_server
    monkeypatch.setattr(_core, "TABLE_ADDON", False)
    before = pdf_read_pages(fin_pdf, "1")
    cache.save_layout_tables(fin_pdf, 0, model_store.model_id(), [ADDON_TABLE])
    assert pdf_read_pages(fin_pdf, "1")["pages"] == before["pages"]


def test_on_appends_layout_tables_with_source(addon_on, fin_pdf):
    page = pdf_read_pages(fin_pdf, "1")["pages"][0]
    sources = [t["source"] for t in page["tables"]]
    assert sources[-1] == "layout_model"
    added = page["tables"][-1]
    assert added["header"] == ["", "2024", "2023"]
    assert added["rows"][0] == ["Net sales", "1,234", "5,678"]
    assert "clip" in added
    assert page["table_model"]["status"] == "ran"
    assert page["table_count"] == len(page["tables"])
    # The page text is untouched by the add-on.
    assert "Net sales | 2024" not in page["text"]


def test_on_ruled_table_keeps_index_and_split_cells(addon_on, fin_pdf, monkeypatch):
    monkeypatch.setattr(_core, "TABLE_ADDON", False)
    off = pdf_read_pages(fin_pdf, "1")["pages"][0]["tables"]
    assert off, "the ruled datasheet table must be found natively"
    monkeypatch.setattr(_core, "TABLE_ADDON", True)
    on = pdf_read_pages(fin_pdf, "1")["pages"][0]["tables"]
    for a, b in zip(off, on):
        assert b["source"] == "native"
        assert {k: v for k, v in b.items() if k not in ("source", "group_id")} == a


def test_second_read_is_cached(addon_on, fin_pdf):
    pdf_read_pages(fin_pdf, "1")
    page = pdf_read_pages(fin_pdf, "1")["pages"][0]
    assert page["table_model"]["status"] == "cached"
    assert len(addon_on) == 1


def test_downloading_status_not_cached(isolated_server, fin_pdf, monkeypatch):
    cache, _ = isolated_server
    monkeypatch.setattr(_core, "TABLE_ADDON", True)
    monkeypatch.setattr(
        model_store, "ensure", lambda **kw: ("downloading", model_store.PREFETCH_HINT)
    )
    page = pdf_read_pages(fin_pdf, "1")["pages"][0]
    assert page["table_model"]["status"] == "downloading"
    assert "pdf-mcp-warm --table-models" in page["table_model"]["reason"]
    assert all(t["source"] == "native" for t in page["tables"])
    assert _layout_rows(cache) == 0


def test_failure_not_cached(addon_on, isolated_server, fin_pdf, monkeypatch):
    cache, _ = isolated_server

    def boom(*a, **kw):
        raise RuntimeError("onnx exploded")

    monkeypatch.setattr(layout_tables, "extract_page", boom)
    page = pdf_read_pages(fin_pdf, "1")["pages"][0]
    assert page["table_model"]["status"] == "unavailable"
    assert "onnx exploded" in page["table_model"]["reason"]
    assert _layout_rows(cache) == 0


def test_on_download_failing_native_plus_unavailable(
    isolated_server, fin_pdf, monkeypatch
):
    monkeypatch.setattr(_core, "TABLE_ADDON", False)
    off = pdf_read_pages(fin_pdf, "1")["pages"][0]
    monkeypatch.setattr(_core, "TABLE_ADDON", True)
    monkeypatch.setattr(
        model_store, "ensure", lambda **kw: ("unavailable", "offline, retried")
    )
    on = pdf_read_pages(fin_pdf, "1")["pages"][0]
    assert on["table_model"] == {
        "status": "unavailable",
        "seconds": on["table_model"]["seconds"],
        "reason": "offline, retried",
    }
    stripped = [
        {k: v for k, v in t.items() if k not in ("source", "group_id")}
        for t in on["tables"]
    ]
    assert stripped == off["tables"]
    assert {k: v for k, v in on.items() if k != "table_model"} == {
        **off,
        "tables": on["tables"],
    }


def test_scanned_page_reports_no_text_layer(addon_on, isolated_server, fin_pdf):
    cache, _ = isolated_server
    page = pdf_read_pages(fin_pdf, "2")["pages"][0]
    assert page["table_model"]["status"] == "no_text_layer"
    assert addon_on == []
    assert _layout_rows(cache) == 0


def test_prose_page_no_table_cached_empty(
    addon_on, isolated_server, fin_pdf, monkeypatch
):
    cache, _ = isolated_server
    monkeypatch.setattr(layout_tables, "extract_page", lambda *a: [])
    page = pdf_read_pages(fin_pdf, "1")["pages"][0]
    assert page["table_model"]["status"] == "ran"
    assert cache.get_layout_tables(fin_pdf, 0, model_store.model_id()) == []


def test_ocr_page_skipped(addon_on, isolated_server, fin_pdf):
    cache, _ = isolated_server
    with open_pdf(fin_pdf) as doc:
        out = _layout_addon.layout_tables_for_pages(
            fin_pdf, doc, [0], cache, page_sources={0: "ocr"}
        )
    assert out[0]["status"] == "ocr_page"
    assert addon_on == []


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_row_bboxes_in_pdf_points_on_rotated_page(
    addon_on, isolated_server, tmp_path, monkeypatch, rotation
):
    """The image extract_page gets and the words it gets share one frame on
    a rotated page, so cells (words placed by image boxes / SCALE) and
    row_bboxes land on the right text."""
    cache, _ = isolated_server
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=1008)
    page.insert_text((100, 200), "Revenue 1,234", fontsize=14)
    page.set_rotation(rotation)
    path = tmp_path / "rot.pdf"
    doc.save(path)
    doc.close()
    seen = {}

    def capture(image, words, rect, sessions):
        seen.update(image=image.convert("L"), words=words, rect=rect)
        return []

    monkeypatch.setattr(layout_tables, "extract_page", capture)
    with open_pdf(str(path)) as d:
        _layout_addon.layout_tables_for_pages(str(path), d, [0], cache)
    img, words, rect = seen["image"], seen["words"], seen["rect"]
    s = layout_tables.SCALE
    assert (round(rect[2] * s), round(rect[3] * s)) == img.size
    for w in words:
        x0, y0, x1, y1 = (v * s for v in w[:4])
        assert 0 <= x0 < x1 <= img.width and 0 <= y0 < y1 <= img.height
        crop = img.crop((int(x0), int(y0), int(x1) + 1, int(y1) + 1))
        assert crop.getextrema()[0] < 128, f"no ink under word {w[4]!r}"


@pytest.fixture
def three_page_pdf(tmp_path):
    doc = pymupdf.open()
    for _ in range(3):
        _financial_page(doc)
    path = tmp_path / "fin3.pdf"
    doc.save(path)
    doc.close()
    return str(path)


class TestPerCallBounds:
    """Final review findings: the read path calls the add-on once per page,
    so lock yields, the download check and failure bounds must span the
    whole tool call, not one page."""

    def test_read_yields_pdf_lock_between_inference_pages(
        self, addon_on, three_page_pdf, monkeypatch
    ):
        yields = []
        monkeypatch.setattr(_layout_addon, "yield_pdf_access", lambda: yields.append(1))
        r = pdf_read_pages(three_page_pdf, "1-3")
        assert [p["table_model"]["status"] for p in r["pages"]] == ["ran"] * 3
        assert len(yields) == 2

    def test_ensure_runs_once_per_read_call(
        self, addon_on, three_page_pdf, monkeypatch
    ):
        seen = []

        def ensure(**kw):
            seen.append(1)
            return ("ready", "/models")

        monkeypatch.setattr(model_store, "ensure", ensure)
        pdf_read_pages(three_page_pdf, "1-3")
        assert len(seen) == 1

    def test_worker_failure_stops_the_rest_of_the_call(
        self, addon_on, three_page_pdf, monkeypatch
    ):
        calls = []

        def dead(*a):
            calls.append(1)
            raise layout_tables.WorkerFailed("the table model worker stopped")

        monkeypatch.setattr(layout_tables, "extract_page_isolated", dead)
        r = pdf_read_pages(three_page_pdf, "1-3")
        statuses = [p["table_model"] for p in r["pages"]]
        assert len(calls) == 1
        assert all(s["status"] == "unavailable" for s in statuses)
        assert "earlier in this call" in statuses[2]["reason"]

    def test_search_cap_counts_failed_attempts(
        self, addon_on, three_page_pdf, monkeypatch
    ):
        calls = []

        def flaky(*a):
            calls.append(1)
            raise RuntimeError("bad page")

        monkeypatch.setattr(layout_tables, "extract_page_isolated", flaky)
        with open_pdf(three_page_pdf) as doc:
            out = _layout_addon.layout_tables_for_pages(
                three_page_pdf, doc, [0, 1, 2], _core.cache, cap=2
            )
        assert len(calls) == 2
        assert out[2]["status"] == "skipped_cap"

    def test_page_access_error_stays_inline(
        self, addon_on, three_page_pdf, monkeypatch
    ):
        class Boom:
            def __getitem__(self, n):
                raise RuntimeError("cannot load page")

        out = _layout_addon.layout_tables_for_pages(
            three_page_pdf, Boom(), [0], _core.cache
        )
        assert out[0]["status"] == "unavailable"
