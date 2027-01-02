"""The scanned-table re-read through pdf_read_pages (stubbed worker)."""

import numpy as np
import pymupdf
import pytest

from pdf_mcp import _core, layout_tables, model_store, reread_models
from pdf_mcp.merge_tables import merge
from pdf_mcp.tools import _layout_addon
from pdf_mcp.tools.read import pdf_read_pages

TABLE = {
    "bbox": [55.0, 128.0, 450.0, 192.0],
    "row_count": 2,
    "col_count": 2,
    "header": ["", "1924"],
    "rows": [["Smelts", "48.'1"]],
    "row_bboxes": [[55.0, 161.0, 450.0, 176.0]],
    "columns_reliable": True,
    "split_cells": 0,
}
REREAD = {
    "cells": [["", "1924"], ["Smelts", "48.7"]],
    "status": [["none", "confirmed"], ["none", "unconfirmed"]],
    "confirmed": 1,
    "unconfirmed": 1,
    "readers": ["pp-ocrv5", "pp-ocrv6"],
}


def _scan(tmp_path, with_image=True):
    """A page of text over a full-page picture, as a scanner's OCR leaves it."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    if with_image:
        pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 61, 79), 0)
        pix.clear_with(230)
        page.insert_image(page.rect, pixmap=pix)
    page.insert_text((300, 140), "1924")
    page.insert_text((60, 170), "Smelts")
    page.insert_text((300, 170), "48.'1")
    path = tmp_path / ("scan.pdf" if with_image else "digital.pdf")
    doc.save(path)
    doc.close()
    return str(path)


@pytest.fixture
def reread_on(isolated_server, monkeypatch):
    """Add-on and re-read on; the worker is replaced by a recorder."""
    calls = []

    def fake_worker(image, words, rect, models_dir, reread=None):
        calls.append(reread)
        table = dict(TABLE)
        if reread:
            table["reread"] = dict(REREAD)
        return [table]

    monkeypatch.setattr(_core, "TABLE_ADDON", True)
    monkeypatch.setattr(_core, "TABLE_REREAD", True)
    monkeypatch.setattr(model_store, "ensure", lambda **kw: ("ready", "/models"))
    monkeypatch.setattr(reread_models, "ensure", lambda **kw: ("ready", "/readers"))
    monkeypatch.setattr(layout_tables, "extract_page_isolated", fake_worker)
    return calls


def _addon_table(path):
    page = pdf_read_pages(path, "1")["pages"][0]
    return page, [t for t in page["tables"] if t.get("source") == "layout_model"][0]


class TestSwitch:
    def test_config_or_environment(self):
        assert reread_models.enabled(True, {}) is True
        assert reread_models.enabled(False, {"PDF_MCP_TABLE_REREAD": "1"}) is False
        assert reread_models.enabled(None, {"PDF_MCP_TABLE_REREAD": "1"}) is True
        assert reread_models.enabled(None, {}) is False

    def test_cache_key_names_both_model_sets_and_the_version(self):
        key = reread_models.cache_key("abc")
        assert key.startswith("abc:") and key.endswith(
            f":{reread_models.REREAD_VERSION}"
        )

    def test_pins_name_the_two_readers(self):
        assets = reread_models.load_pins()["assets"]
        assert set(assets) == {"main", "second"}
        assert all(len(a["sha256"]) == 64 and a["size"] > 0 for a in assets.values())

    def test_models_already_on_disk_are_ready(self, tmp_path):
        pins = {
            "tag": "t",
            "assets": {
                "main": {
                    "file": "m.onnx",
                    "size": 3,
                    "sha256": "ba7816bf8f01cfea414140de5dae2223"
                    "b00361a396177a9cb410ff61f20015ad",
                }
            },
        }
        root = tmp_path / "models" / "t"
        root.mkdir(parents=True)
        (root / "m.onnx").write_bytes(b"abc")
        assert reread_models.ensure(cache_dir=tmp_path, pins=pins) == (
            "ready",
            str(root),
        )


class TestReadPages:
    def test_scan_page_tables_carry_the_reread(self, reread_on, tmp_path):
        page, table = _addon_table(_scan(tmp_path))
        assert table["header"] == TABLE["header"] and table["rows"] == TABLE["rows"]
        assert table["reread"]["cells"] == REREAD["cells"]
        assert table["reread"]["status"] == REREAD["status"]
        assert table["reread"]["note"] == _layout_addon.REREAD_NOTE
        assert page["table_model"]["reread"] == "ran"
        request = reread_on[0]
        assert request["models"] == "/readers" and request["factor"] == 1.0
        width, height = request["size"]
        assert (width, height) == (3400, 4400)
        assert len(request["data"]) == width * height

    def test_second_read_comes_from_the_cache(self, reread_on, tmp_path):
        path = _scan(tmp_path)
        first = _addon_table(path)[1]
        page, again = _addon_table(path)
        assert len(reread_on) == 1
        assert again["reread"] == first["reread"]
        assert page["table_model"]["status"] == "cached"
        assert page["table_model"]["reread"] == "cached"

    def test_born_digital_page_is_not_reread(self, reread_on, tmp_path):
        page, table = _addon_table(_scan(tmp_path, with_image=False))
        assert reread_on == [None]
        assert "reread" not in table and "reread" not in page["table_model"]

    def test_switch_off_leaves_the_tables_as_they_were(
        self, reread_on, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(_core, "TABLE_REREAD", False)
        page, table = _addon_table(_scan(tmp_path))
        assert reread_on == [None]
        assert "reread" not in table and "reread" not in page["table_model"]

    def test_tables_cached_before_the_switch_are_reread_once(
        self, reread_on, tmp_path, monkeypatch
    ):
        path = _scan(tmp_path)
        monkeypatch.setattr(_core, "TABLE_REREAD", False)
        _addon_table(path)
        monkeypatch.setattr(_core, "TABLE_REREAD", True)
        page, table = _addon_table(path)
        assert table["reread"]["confirmed"] == 1
        assert [bool(c) for c in reread_on] == [False, True]

    def test_reader_models_still_downloading(self, reread_on, tmp_path, monkeypatch):
        monkeypatch.setattr(
            reread_models, "ensure", lambda **kw: ("downloading", "wait")
        )
        page, table = _addon_table(_scan(tmp_path))
        assert "reread" not in table
        assert page["table_model"]["reread"] == "downloading"
        assert reread_on == [None]

    def test_failed_reread_keeps_cached_tables(self, reread_on, tmp_path, monkeypatch):
        path = _scan(tmp_path)
        monkeypatch.setattr(_core, "TABLE_REREAD", False)
        _addon_table(path)
        monkeypatch.setattr(_core, "TABLE_REREAD", True)

        def boom(*a, **kw):
            raise RuntimeError("no")

        monkeypatch.setattr(layout_tables, "extract_page_isolated", boom)
        page, table = _addon_table(path)
        assert table["rows"] == TABLE["rows"] and "reread" not in table
        assert page["table_model"]["reread"] == "unavailable"


class TestMerge:
    def test_reread_survives_a_table_that_collapses_into_the_native_one(self):
        native = {k: v for k, v in TABLE.items()}
        addon = {**TABLE, "reread": REREAD}
        out = merge([native], [addon])
        assert len(out) == 1 and out[0]["confirmed_by"] == "layout_model"
        assert out[0]["reread"] == REREAD


class TestExtractPage:
    def test_callback_result_is_attached_to_its_table(self, monkeypatch):
        seen = []

        def again(box, cols):
            seen.append((box, cols))
            return {"cells": [["1"]]}

        monkeypatch.setattr(
            layout_tables,
            "find_tables",
            lambda image, s: [[100.0, 100.0, 500.0, 300.0]],
        )
        monkeypatch.setattr(
            layout_tables,
            "structure",
            lambda crop, s, off: [
                (layout_tables.TATR_ROW, [0.0, 40.0, 460.0, 70.0]),
                (layout_tables.TATR_COLUMN, [30.0, 0.0, 200.0, 260.0]),
                (layout_tables.TATR_COLUMN, [220.0, 0.0, 430.0, 260.0]),
            ],
        )
        from PIL import Image

        image = Image.fromarray(np.full((800, 1200, 3), 255, np.uint8))
        words = [(60.0, 58.0, 90.0, 66.0, "Smelts"), (170.0, 58.0, 200.0, 66.0, "48.7")]
        rect = (0.0, 0.0, 600.0, 400.0)
        plain = layout_tables.extract_page(image, words, rect, None)
        got = layout_tables.extract_page(image, words, rect, None, again)
        assert got[0]["reread"] == {"cells": [["1"]]}
        assert {k: v for k, v in got[0].items() if k != "reread"} == plain[0]
        box, cols = seen[0]
        assert box == [50.0, 50.0, 250.0, 150.0] and len(cols) == 2

    def test_failing_callback_leaves_the_table(self, monkeypatch):
        def again(box, cols):
            raise ValueError("no")

        monkeypatch.setattr(
            layout_tables,
            "find_tables",
            lambda image, s: [[100.0, 100.0, 500.0, 300.0]],
        )
        monkeypatch.setattr(
            layout_tables,
            "structure",
            lambda crop, s, off: [
                (layout_tables.TATR_ROW, [0.0, 40.0, 460.0, 70.0]),
                (layout_tables.TATR_COLUMN, [30.0, 0.0, 430.0, 260.0]),
            ],
        )
        from PIL import Image

        image = Image.fromarray(np.full((800, 1200, 3), 255, np.uint8))
        words = [(60.0, 58.0, 90.0, 66.0, "Smelts")]
        got = layout_tables.extract_page(image, words, (0, 0, 600, 400), None, again)
        assert len(got) == 1 and "reread" not in got[0]


class TestServerInfo:
    def test_reports_the_switch_and_the_models(self, isolated_server, monkeypatch):
        from pdf_mcp.tools.admin import server_info

        off = server_info()["features"]["extraction"]["table_addon"]["reread"]
        assert off["enabled"] is False and off["status"] == "off"
        monkeypatch.setattr(_core, "TABLE_REREAD", True)
        on = server_info()["features"]["extraction"]["table_addon"]["reread"]
        assert on["enabled"] is True and on["status"] == "not_downloaded"


class _Heron:
    """One query: a box over the page's upper half, scored as given."""

    def __init__(self, table_score):
        self.table_score = table_score

    def heron(self, x):
        logits = np.full((1, 1, 17), -9.0, dtype=np.float32)
        p = self.table_score
        logits[0, 0, layout_tables.HERON_TABLE] = np.log(p / (1 - p))
        return logits, np.array([[[0.5, 0.25, 1.0, 0.5]]], dtype=np.float32)


def _words(rows):
    """Three words a line, down the page, in points."""
    return [
        (50.0 + 60 * j, 20.0 + 14 * i, 90.0 + 60 * j, 30.0 + 14 * i, w)
        for i, row in enumerate(rows)
        for j, w in enumerate(row)
    ]


class TestMissedTable:
    NUMBERS = [["12.5", "48.1", "7.0"]] * 4
    PROSE = [["the", "yields", "were"]] * 4

    def _image(self):
        from PIL import Image

        scale = int(layout_tables.SCALE)
        return Image.new("RGB", (300 * scale, 200 * scale), "white")

    def test_low_scored_box_of_numbers_is_found(self):
        got = layout_tables.find_missed_table(
            self._image(), _words(self.NUMBERS), _Heron(0.2)
        )
        assert len(got) == 1

    def test_box_of_prose_is_not_a_table(self):
        assert not layout_tables.find_missed_table(
            self._image(), _words(self.PROSE), _Heron(0.2)
        )

    def test_score_below_the_floor_is_ignored(self):
        assert not layout_tables.find_missed_table(
            self._image(), _words(self.NUMBERS), _Heron(0.05)
        )

    def test_only_tried_for_a_reread(self, monkeypatch):
        seen = []
        monkeypatch.setattr(layout_tables, "find_tables", lambda *a: [])
        monkeypatch.setattr(
            layout_tables, "find_missed_table", lambda *a: seen.append(1) or []
        )
        args = (self._image(), _words(self.NUMBERS), (0, 0, 300, 200), object())
        layout_tables.extract_page(*args)
        assert not seen
        layout_tables.extract_page(*args, lambda box, cols: None)
        assert seen

    def test_found_table_is_filed_with_the_reread(
        self, reread_on, tmp_path, monkeypatch
    ):
        path = _scan(tmp_path)
        found = {**TABLE, "reread": dict(REREAD), "reread_only": "low_score"}
        monkeypatch.setattr(
            layout_tables,
            "extract_page_isolated",
            lambda *a: [dict(found)] if a[4] else [],
        )
        _, table = _addon_table(path)
        assert table["reread_only"] == "low_score"
        assert table["reread"]["note"] == _layout_addon.REREAD_NOTE
        page, again = _addon_table(path)
        assert page["table_model"]["reread"] == "cached"
        assert again["reread"]["cells"] == REREAD["cells"]
        # With the re-read off the add-on found nothing on this page.
        monkeypatch.setattr(_core, "TABLE_REREAD", False)
        page = pdf_read_pages(path, "1")["pages"][0]
        assert not [t for t in page["tables"] if t.get("source") == "layout_model"]


def _bare_scan(tmp_path):
    """A full-page picture with no text at all."""
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    pix = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 61, 79), 0)
    pix.clear_with(230)
    page.insert_image(page.rect, pixmap=pix)
    path = tmp_path / "bare.pdf"
    doc.save(path)
    doc.close()
    return str(path)


class TestNoTextLayer:
    def test_table_without_stored_text_is_its_reread(self, monkeypatch):
        from PIL import Image

        scale = int(layout_tables.SCALE)
        image = Image.new("RGB", (300 * scale, 200 * scale), "white")
        box = [20.0 * scale, 20.0 * scale, 280.0 * scale, 180.0 * scale]
        row = [0.0, 0.0, 260.0 * scale, 20.0 * scale]
        col = [0.0, 0.0, 130.0 * scale, 160.0 * scale]
        monkeypatch.setattr(layout_tables, "find_tables", lambda *a: [box])
        monkeypatch.setattr(
            layout_tables,
            "structure",
            lambda *a: [
                (layout_tables.TATR_ROW, row),
                (layout_tables.TATR_COLUMN, col),
            ],
        )
        args = (image, [], (0, 0, 300, 200), object())
        assert layout_tables.extract_page(*args) == []
        (table,) = layout_tables.extract_page(*args, lambda b, c: dict(REREAD))
        assert table["reread_only"] == "no_text"
        assert table["header"] == REREAD["cells"][0]
        assert table["rows"] == REREAD["cells"][1:]

    def test_bare_scan_page_gets_the_reread_table(
        self, reread_on, tmp_path, monkeypatch
    ):
        path = _bare_scan(tmp_path)
        found = {**TABLE, "reread": dict(REREAD), "reread_only": "no_text"}
        seen = []

        def worker(image, words, rect, models_dir, reread=None):
            seen.append(len(words))
            return [dict(found)] if reread else []

        monkeypatch.setattr(layout_tables, "extract_page_isolated", worker)
        page, table = _addon_table(path)
        assert seen == [0]
        assert page["table_model"]["status"] == "no_text_layer"
        assert page["table_model"]["reread"] == "ran"
        assert table["reread"]["note"] == _layout_addon.REREAD_NOTE
        page, _ = _addon_table(path)
        assert page["table_model"]["reread"] == "cached" and seen == [0]
        monkeypatch.setattr(_core, "TABLE_REREAD", False)
        page = pdf_read_pages(path, "1")["pages"][0]
        assert not page["tables"]
        assert page["table_model"] == {
            "status": "no_text_layer",
            "seconds": page["table_model"]["seconds"],
            "reason": "this page has no text layer",
        }
