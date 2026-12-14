"""Opt-in table add-on: Heron + TATR post-processing, with stub ONNX sessions."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pdf_mcp import layout_tables as lt

# A 600 x 800 pt page rendered at SCALE 2 -> 1200 x 1600 px.
PAGE = (0.0, 0.0, 600.0, 800.0)
IMG = Image.new("RGB", (1200, 1600), "white")


def _cxcywh(box, w, h):
    x0, y0, x1, y1 = box
    return [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h, (x1 - x0) / w, (y1 - y0) / h]


class StubSessions:
    """Heron finds `tables` (px boxes); TATR returns `rows`/`cols`/`headers`
    as boxes relative to the padded crop it is given."""

    def __init__(self, tables, rows=(), cols=(), headers=()):
        self.tables, self.rows, self.cols, self.headers = tables, rows, cols, headers
        self.crop_offset = None

    def heron(self, x):
        n = max(len(self.tables), 1)
        logits = np.full((1, n, 17), -10.0, dtype=np.float32)
        boxes = np.zeros((1, n, 4), dtype=np.float32)
        for i, box in enumerate(self.tables):
            logits[0, i, lt.HERON_TABLE] = 10.0
            boxes[0, i] = _cxcywh(box, IMG.width, IMG.height)
        return logits, boxes

    def tatr(self, x, crop_size, crop_offset):
        objs = (
            [(1, c) for c in self.cols]
            + [(2, r) for r in self.rows]
            + [(3, h) for h in self.headers]
        )
        w, h = crop_size
        ox, oy = crop_offset
        logits = np.full((1, max(len(objs), 1), 7), -10.0, dtype=np.float32)
        boxes = np.zeros((1, max(len(objs), 1), 4), dtype=np.float32)
        for i, (label, (x0, y0, x1, y1)) in enumerate(objs):
            logits[0, i, label] = 10.0
            boxes[0, i] = _cxcywh((x0 - ox, y0 - oy, x1 - ox, y1 - oy), w, h)
        return logits, boxes


def _word(x0, y0, x1, y1, text):
    return (x0, y0, x1, y1, text)


# Table at px (200, 400)-(1000, 700) => pt (100, 200)-(500, 350).
TABLE = (200.0, 400.0, 1000.0, 700.0)
COLS = [
    (200.0, 400.0, 600.0, 700.0),
    (600.0, 400.0, 800.0, 700.0),
    (800.0, 400.0, 1000.0, 700.0),
]
ROWS = [
    (200.0, 400.0, 1000.0, 460.0),
    (200.0, 460.0, 1000.0, 520.0),
    (200.0, 520.0, 1000.0, 580.0),
    (200.0, 580.0, 1000.0, 640.0),
]


def _words(cells):
    """cells[r][c] text at the centre of that grid cell, in points."""
    out = []
    for r, row in enumerate(cells):
        y0, y1 = ROWS[r][1] / 2, ROWS[r][3] / 2
        for c, text in enumerate(row):
            if text:
                x0, x1 = COLS[c][0] / 2, COLS[c][2] / 2
                out.append(_word(x0 + 5, y0 + 5, x1 - 5, y1 - 5, text))
    return out


def test_no_table_returns_empty():
    assert lt.extract_page(IMG, [], PAGE, StubSessions([])) == []


def test_words_fill_cells_by_centre():
    cells = [
        ["As of", "", ""],
        ["", "2024", "2023"],
        ["Net sales", "1,234", "5,678"],
        ["Cost", "10", "20"],
    ]
    [t] = lt.extract_page(IMG, _words(cells), PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["rows"][0] == ["Net sales", "1,234", "5,678"]
    assert t["col_count"] == 3
    assert t["row_count"] == 1 + len(t["rows"])
    assert t["split_cells"] == 0
    assert t["bbox"] == [100.0, 200.0, 500.0, 350.0]


def _line(y_px, cells):
    """One text line centred at y_px: a word per non-empty column cell."""
    out = []
    for c, text in enumerate(cells):
        if text:
            x0, x1 = COLS[c][0] / 2, COLS[c][2] / 2
            out.append(_word(x0 + 5, y_px / 2 - 4, x1 - 5, y_px / 2 + 4, text))
    return out


def test_dense_overlapping_rows_keep_every_line_once():
    """TATR sometimes predicts rows at half the line pitch, each box one line
    tall and overlapping its neighbours (Alphabet FY2025 10-K p49). Every
    text line must land in exactly one row: no line dropped, none merged."""
    lines = [
        (410, ["", "2024", "2025"]),
        (450, ["Accounts payable", "7,987", "12,200"]),
        (490, ["Accrued compensation", "15,069", "17,546"]),
        (530, ["Accrued expenses", "51,228", "55,557"]),
        (570, ["Deferred revenue", "5,036", "6,578"]),
        (610, ["Total current liabilities", "89,122", "102,745"]),
    ]
    words = [w for y, cells in lines for w in _line(y, cells)]
    # Boxes 40 px tall every 20 px: half the line pitch, as on the real page.
    rows = [(200.0, y, 1000.0, y + 40.0) for y in range(390, 611, 20)]
    sess = StubSessions([TABLE], rows, COLS)
    [t] = lt.extract_page(IMG, words, PAGE, sess)
    assert t["header"] == ["", "2024", "2025"]
    assert t["rows"] == [cells for _, cells in lines[1:]]
    assert len(t["row_bboxes"]) == len(t["rows"])


def _phrase(y_px, spans):
    """Words of one header line at explicit x ranges (points)."""
    return [_word(x0, y_px / 2 - 4, x1, y_px / 2 + 4, t) for x0, x1, t in spans]


def test_spanning_header_phrase_names_every_column_it_covers():
    """ "As of December 31," is centred over both value columns (Alphabet
    FY2025 10-K p49); split word by word it read "As of / 2024" and
    "December 31, / 2025"."""
    words = (
        _phrase(
            430,
            [
                (364, 372, "As"),
                (375, 383, "of"),
                (386, 412, "December"),
                (415, 425, "31,"),
            ],
        )
        + _line(490, ["", "2024", "2025"])
        + _line(550, ["Net sales", "1,234", "5,678"])
        + _line(610, ["Cost", "10", "20"])
    )
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["header"] == [
        "",
        "As of December 31, / 2024",
        "As of December 31, / 2025",
    ]
    assert t["rows"] == [["Net sales", "1,234", "5,678"], ["Cost", "10", "20"]]


def test_close_header_numbers_stay_in_their_own_columns():
    words = _phrase(430, [(385, 398, "2024"), (401, 414, "2025")]) + _line(
        550, ["Net sales", "1,234", "5,678"]
    )
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["header"] == ["", "2024", "2025"]


def test_header_value_with_a_sign_is_not_spread():
    """A value printed in a header row ("32 %", JPMorgan FY2024 p106) is not
    a label: "%" alone must not make it span."""
    words = _phrase(430, [(385, 396, "32"), (402, 408, "%")]) + _line(
        550, ["Net sales", "1,234", "5,678"]
    )
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["header"] == ["", "32", "%"]


def test_body_phrases_are_never_spread_across_columns():
    words = _line(430, ["", "2024", "2025"]) + _phrase(
        490,
        [
            (250, 290, "Total"),
            (293, 298, "net"),
            (301, 320, "1,234"),
            (420, 440, "5,678"),
        ],
    )
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["rows"] == [["Total net", "1,234", "5,678"]]


def test_year_row_header_fallback():
    cells = [
        ["As of", "", ""],
        ["", "2024", "2023"],
        ["Net sales", "1,234", "5,678"],
        ["Cost", "10", "20"],
    ]
    [t] = lt.extract_page(IMG, _words(cells), PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["header"] == ["As of", "2024", "2023"]
    assert t["rows"] == [["Net sales", "1,234", "5,678"], ["Cost", "10", "20"]]


def test_tatr_header_rows_joined():
    cells = [
        ["", "As of", "As of"],
        ["", "2024", "2023"],
        ["Net sales", "1", "2"],
        ["Cost", "3", "4"],
    ]
    header_box = (200.0, 400.0, 1000.0, 520.0)  # covers rows 0 and 1
    sess = StubSessions([TABLE], ROWS, COLS, headers=[header_box])
    [t] = lt.extract_page(IMG, _words(cells), PAGE, sess)
    assert t["header"] == ["", "As of / 2024", "As of / 2023"]
    assert t["rows"][0] == ["Net sales", "1", "2"]


def test_notes_due_year_not_a_header():
    cells = [
        ["", "2024", "2023"],
        ["Term loan", "2,014.2", "-"],
        ["Notes due 2024", "-", "5.1"],
        ["Total", "4,055.8", "4,602.3"],
    ]
    [t] = lt.extract_page(IMG, _words(cells), PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["header"] == ["", "2024", "2023"]
    assert ["Notes due 2024", "-", "5.1"] in t["rows"]
    assert t["rows"][-1] == ["Total", "4,055.8", "4,602.3"]


def test_row_bboxes_in_pdf_points():
    cells = [["", "2024", "2023"], ["A", "1", "2"], ["B", "3", "4"], ["C", "5", "6"]]
    [t] = lt.extract_page(IMG, _words(cells), PAGE, StubSessions([TABLE], ROWS, COLS))
    assert len(t["row_bboxes"]) == len(t["rows"])
    assert t["row_bboxes"][0] == [100.0, 230.0, 500.0, 260.0]
    for x0, y0, x1, y1 in t["row_bboxes"]:
        assert PAGE[0] <= x0 < x1 <= PAGE[2] and PAGE[1] <= y0 < y1 <= PAGE[3]


def test_two_value_lines_in_one_box_stay_two_rows():
    """One tall box over two lines that both carry values (Amazon FY2024
    10-K p43): merging them would pair one label with the other's values."""
    lines = [
        (410, ["", "2024", "2025"]),
        (450, ["Asset-backed securities", "450", "262"]),
        (480, ["Weighted average rate", "3.19 %", "4.74 %"]),
    ]
    words = [w for y, cells in lines for w in _line(y, cells)]
    rows = [(200.0, 390.0, 1000.0, 430.0), (200.0, 430.0, 1000.0, 500.0)]
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], rows, COLS))
    assert t["rows"] == [cells for _, cells in lines[1:]]
    assert len(t["row_bboxes"]) == 2


def test_wrapped_label_joins_its_value_line():
    """A label printed on two lines with its values on the second stays one row."""
    lines = [
        (410, ["", "2024", "2025"]),
        (450, ["Accrued expenses and", "", ""]),
        (472, ["other liabilities", "51,228", "55,557"]),
    ]
    words = [w for y, cells in lines for w in _line(y, cells)]
    rows = [(200.0, 390.0, 1000.0, 430.0), (200.0, 430.0, 1000.0, 490.0)]
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], rows, COLS))
    assert t["rows"] == [["Accrued expenses and other liabilities", "51,228", "55,557"]]


def test_wrapped_description_with_numbers_stays_one_row():
    """An exhibit index: a description wraps onto a second line and carries
    rates and years in its own column. That is not a second value line."""
    lines = [
        (410, ["Exhibit", "Description", "Form"]),
        (450, ["4.9", "Certificate for 1.000% Notes", "8-K"]),
        (472, ["", "due 2021 and 2.250% Notes", ""]),
    ]
    words = [w for y, cells in lines for w in _line(y, cells)]
    rows = [(200.0, 390.0, 1000.0, 430.0), (200.0, 430.0, 1000.0, 490.0)]
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], rows, COLS))
    assert t["rows"] == [
        ["4.9", "Certificate for 1.000% Notes due 2021 and 2.250% Notes", "8-K"]
    ]


def test_dash_values_count_as_a_value_line():
    """A nil value prints as a dash (AMC FY2024 10-K p77); a line of dashes
    is still a value line and must not merge with the next one."""
    lines = [
        (410, ["", "2024", "2023"]),
        (450, ["Deferred financing costs", "$ 0.2", "$ —"]),
        (480, ["Extinguishment of notes", "$ 263.6", "$ 238.6"]),
    ]
    words = [w for y, cells in lines for w in _line(y, cells)]
    rows = [(200.0, 390.0, 1000.0, 430.0), (200.0, 430.0, 1000.0, 500.0)]
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], rows, COLS))
    assert t["rows"] == [cells for _, cells in lines[1:]]


def test_prose_across_value_columns_is_not_a_value_line():
    """A long exhibit description crosses into the next column and carries
    rates (Amazon FY2024 10-K p86); it is a wrapped description, not values."""
    lines = [
        (410, ["Exhibit", "Description", "Form"]),
        (450, ["4.2", "Officers' Certificate with Form of", "8-K"]),
        (472, ["", "2.730% Note and Form of", "3.000% Note and Form of"]),
    ]
    words = [w for y, cells in lines for w in _line(y, cells)]
    rows = [(200.0, 390.0, 1000.0, 430.0), (200.0, 430.0, 1000.0, 490.0)]
    [t] = lt.extract_page(IMG, words, PAGE, StubSessions([TABLE], rows, COLS))
    assert len(t["rows"]) == 1
    assert t["rows"][0][0] == "4.2"


def test_table_with_no_words_is_dropped():
    """A detection holding no text (a chart or picture) is not a table."""
    assert lt.extract_page(IMG, [], PAGE, StubSessions([TABLE], ROWS, COLS)) == []


def test_scale_constant_used(monkeypatch):
    monkeypatch.setattr(lt, "SCALE", 3.0)
    img = Image.new("RGB", (1800, 2400), "white")
    t3 = (300.0, 600.0, 1500.0, 1050.0)  # the same table in points at scale 3

    class S3(StubSessions):
        def heron(self, x):
            logits, boxes = super().heron(x)
            boxes[0, 0] = _cxcywh(t3, img.width, img.height)
            return logits, boxes

    [t] = lt.extract_page(
        img,
        [_word(110, 205, 190, 215, "Net sales")],
        PAGE,
        S3(
            [TABLE],
            [tuple(v * 1.5 for v in r) for r in ROWS],
            [tuple(v * 1.5 for v in c) for c in COLS],
        ),
    )
    assert t["bbox"] == [100.0, 200.0, 500.0, 350.0]


def test_columns_reliable_flags_packed_cells():
    cells = [["", "2024", "2023"], ["A", "1 2", "3"], ["B", "4", "5"], ["C", "6", "7"]]
    [t] = lt.extract_page(IMG, _words(cells), PAGE, StubSessions([TABLE], ROWS, COLS))
    assert t["columns_reliable"] is False


MODELS = Path(lt.__file__).parents[2].parent / "pdf-mcp-bench/table_structure"
PARITY = MODELS / "addon_before_after_2026-12-09/onnx"


@pytest.mark.slow
def test_onnx_parity_20_pages():
    """Identical thresholded detections against the accepted export
    (bench 111241c amendment 2) on the 20 reference pages."""
    if not (PARITY / "heron.onnx").exists():
        pytest.skip("ONNX models not present")
    sess = lt.Sessions.get(str(PARITY))
    for i in range(20):
        ref = np.load(PARITY / f"page20_{i:02d}.npz")
        logits, _ = sess.heron(ref["pixels"])
        got = lt.heron_table_queries(logits)
        want = lt.heron_table_queries(ref["logits"])
        assert got == want, f"page {i}"


class TestIsolatedWorker:
    """Inference runs in a child process that is restarted every
    RECYCLE_PAGES pages, so the server's memory stays bounded (onnxruntime
    grew an in-process add-on to 4 GB over 150 report pages)."""

    @pytest.fixture(autouse=True)
    def _worker(self, monkeypatch):
        monkeypatch.setattr(lt, "ISOLATE", True)
        lt._WORKER.close()
        yield
        lt._WORKER.close()

    def test_runs_in_a_child_process(self):
        import os

        out = lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        assert out == []
        assert lt._WORKER.pid not in (None, os.getpid())

    def test_recycled_every_n_pages(self, monkeypatch):
        monkeypatch.setattr(lt, "RECYCLE_PAGES", 2)
        pids = []
        for _ in range(5):
            lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
            pids.append(lt._WORKER.pid)
        assert pids[0] == pids[1] != pids[2] == pids[3] != pids[4]

    def test_dead_child_is_replaced(self):
        lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        first = lt._WORKER.pid
        lt._WORKER.proc.kill()
        lt._WORKER.proc.join()
        assert lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS) == []
        assert lt._WORKER.pid != first

    def test_child_error_raises_in_parent(self):
        with pytest.raises(RuntimeError, match="boom"):
            lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS + ":raise")

    def test_timeout_kills_child(self, monkeypatch):
        monkeypatch.setattr(lt, "PAGE_TIMEOUT", 0.5)
        with pytest.raises(TimeoutError):
            lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS + ":hang")
        assert lt._WORKER.proc is None

    def test_idle_child_shuts_down(self, monkeypatch):
        import time

        monkeypatch.setattr(lt, "IDLE_SECONDS", 0.3)
        lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        proc = lt._WORKER.proc
        assert proc is not None
        deadline = time.monotonic() + 5
        while lt._WORKER.proc is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert lt._WORKER.proc is None
        assert not proc.is_alive()

    def test_idle_timer_firing_early_still_shuts_down(self, monkeypatch):
        """Windows' monotonic clock ticks in ~16 ms steps, so a timer can
        fire before the clock says IDLE_SECONDS have passed. With no page
        since the timer was set, the child must still go."""
        monkeypatch.setattr(lt, "IDLE_SECONDS", 3600)
        lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        lt._WORKER.timer.cancel()
        lt._WORKER._idle_check(lt._WORKER.generation)
        assert lt._WORKER.proc is None

    def test_stale_idle_timer_spares_a_used_child(self, monkeypatch):
        monkeypatch.setattr(lt, "IDLE_SECONDS", 3600)
        lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        stale = lt._WORKER.generation
        lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        lt._WORKER._idle_check(stale)
        assert lt._WORKER.proc is not None

    def test_busy_child_is_not_shut_down(self, monkeypatch):
        import time

        monkeypatch.setattr(lt, "IDLE_SECONDS", 0.5)
        lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        first = lt._WORKER.pid
        for _ in range(4):
            time.sleep(0.2)
            lt.extract_page_isolated(IMG, [], PAGE, lt.STUB_MODELS)
        assert lt._WORKER.pid == first

    def test_in_process_when_not_isolated(self, monkeypatch):
        monkeypatch.setattr(lt, "ISOLATE", False)
        sess = StubSessions([])
        monkeypatch.setattr(lt.Sessions, "get", classmethod(lambda c, d: sess))
        assert lt.extract_page_isolated(IMG, [], PAGE, "/models") == []
        assert lt._WORKER.proc is None
