"""pdf_search table context with the opt-in table add-on (stubbed models)."""

import copy

import pymupdf
import pytest

from pdf_mcp import _core, layout_tables, model_store
from pdf_mcp.docopen import open_pdf
from pdf_mcp.tools._tables import _attach_table_context

UNRULED = {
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
# The add-on's reading of the ruled datasheet table, differing from native.
RULED = {
    "bbox": [60.0, 400.0, 420.0, 460.0],
    "row_count": 3,
    "col_count": 3,
    "header": ["Param", "MIN", "MAX (V)"],
    "rows": [["Vcc", "4.5", "16"], ["Icc", "3", "6"]],
    "row_bboxes": [[60.0, 420.0, 420.0, 440.0], [60.0, 440.0, 420.0, 460.0]],
    "columns_reliable": True,
    "split_cells": 0,
}


@pytest.fixture(autouse=True)
def _in_process_inference(monkeypatch):
    """Stub sessions cannot cross into the worker process."""
    monkeypatch.setattr(layout_tables, "ISOLATE", False)


def _page(doc):
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (50, 60), "Net sales rose in 2024; see Note 4 for the 2023 figures."
    )
    y = 140
    page.insert_text((300, y), "2024")
    page.insert_text((400, y), "2023")
    for label, a, b in [
        ("Net sales", "1,234", "5,678"),
        ("Cost", "10", "20"),
        ("Total", "1,244", "5,698"),
    ]:
        y += 16
        for x, text in ((60, label), (300, a), (400, b)):
            page.insert_text((x, y), text)
    x0, y0, cw, rh = 60, 400, 120, 20
    for r in range(4):
        page.draw_line((x0, y0 + r * rh), (x0 + 3 * cw, y0 + r * rh))
    for c in range(4):
        page.draw_line((x0 + c * cw, y0), (x0 + c * cw, y0 + 3 * rh))
    for r, row in enumerate(
        [["Param", "MIN", "MAX"], ["Vcc", "4.5", "16"], ["Icc", "3", "6"]]
    ):
        for c, text in enumerate(row):
            page.insert_text((x0 + c * cw + 5, y0 + r * rh + 14), text)


@pytest.fixture
def pdf(tmp_path):
    doc = pymupdf.open()
    for _ in range(5):
        _page(doc)
    path = tmp_path / "fin.pdf"
    doc.save(path)
    doc.close()
    return str(path)


@pytest.fixture
def addon(isolated_server, monkeypatch):
    calls = []
    result = {"tables": [UNRULED, RULED]}

    def fake(image, words, rect, sessions):
        calls.append(1)
        return copy.deepcopy(result["tables"])

    monkeypatch.setattr(_core, "TABLE_ADDON", True)
    monkeypatch.setattr(model_store, "ensure", lambda **kw: ("ready", "/m"))
    monkeypatch.setattr(layout_tables.Sessions, "get", classmethod(lambda c, d: None))
    monkeypatch.setattr(layout_tables, "extract_page", fake)
    return calls, result


def _attach(pdf, matches, cache):
    with open_pdf(pdf) as doc:
        return _attach_table_context(matches, pdf, cache, doc)


def test_numeric_hit_on_unruled_page_gets_layout_context(addon, isolated_server, pdf):
    cache, _ = isolated_server
    [m] = _attach(
        pdf, [{"page": 1, "bbox": [300, 147, 330, 158], "excerpt": "1,234"}], cache
    )
    ctx = m["table_context"]
    assert ctx["source"] == "layout_model"
    assert ctx["header"] == ["", "2024", "2023"]
    assert ctx["rows"] == [["Net sales", "1,234", "5,678"]]
    assert "table_context_alternates" not in m


def test_native_and_layout_both_match_gives_alternates(addon, isolated_server, pdf):
    cache, _ = isolated_server
    [m] = _attach(
        pdf, [{"page": 1, "bbox": [60, 422, 400, 438], "excerpt": "Vcc 4.5 16"}], cache
    )
    assert m["table_context"]["source"] == "native"
    [alt] = m["table_context_alternates"]
    assert alt["source"] == "layout_model"
    assert alt["group_id"] is not None


def test_header_and_row_from_same_table(addon, isolated_server, pdf):
    cache, _ = isolated_server
    [m] = _attach(
        pdf, [{"page": 1, "bbox": [60, 422, 400, 438], "excerpt": "Vcc 4.5 16"}], cache
    )
    [alt] = m["table_context_alternates"]
    assert alt["header"] == RULED["header"]
    assert alt["rows"] == [["Vcc", "4.5", "16"]]
    native = m["table_context"]
    assert "MAX (V)" not in native["header"]


def test_layout_header_not_rewritten(addon, isolated_server, pdf):
    cache, _ = isolated_server
    calls, result = addon
    blank = dict(UNRULED, header=["", "", ""])
    result["tables"] = [blank]
    [m] = _attach(
        pdf, [{"page": 1, "bbox": [300, 147, 330, 158], "excerpt": "1,234"}], cache
    )
    assert m["table_context"]["header"] == ["", "", ""]
    assert m["table_context"]["rows"] == [["Net sales", "1,234", "5,678"]]


def test_cap_three_pages_skipped_cap(addon, isolated_server, pdf):
    cache, _ = isolated_server
    calls, _ = addon
    matches = [
        {"page": p, "bbox": [300, 147, 330, 158], "excerpt": "1,234"}
        for p in range(1, 6)
    ]
    out = _attach(pdf, matches, cache)
    assert len(calls) == 3
    assert [m["table_context"]["source"] for m in out[:3]] == ["layout_model"] * 3
    for m in out[3:]:
        assert m["table_model"]["status"] == "skipped_cap"
        assert "table_context" not in m


def test_off_search_has_no_addon_fields(isolated_server, pdf, monkeypatch):
    cache, _ = isolated_server
    monkeypatch.setattr(_core, "TABLE_ADDON", False)
    called = []
    monkeypatch.setattr(layout_tables, "extract_page", lambda *a: called.append(1))
    [m] = _attach(
        pdf, [{"page": 1, "bbox": [60, 422, 400, 438], "excerpt": "Vcc 4.5 16"}], cache
    )
    assert called == []
    assert "source" not in m.get("table_context", {})
    assert "table_context_alternates" not in m and "table_model" not in m
