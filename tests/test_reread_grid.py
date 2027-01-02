"""Rows and columns from the ink, on a drawn table."""

import numpy as np

from pdf_mcp import reread_grid as rg
from pdf_mcp.reread_ink import SCALE as S


def _page(
    col_x: list[int], n_rows: int = 8, skip: set[tuple[int, int]] = frozenset()
) -> np.ndarray:
    """White page with a block of ink per cell: 28 px tall lines, 60 px pitch."""
    page = np.full((800, 1200), 255, np.uint8)
    for r in range(n_rows):
        for c, x in enumerate(col_x):
            if (r, c) in skip:
                continue
            y = 100 + 60 * r
            for k in range(4):  # four digit-like marks
                page[y : y + 28, x + 22 * k : x + 22 * k + 16] = 0
    return page


def _pt(a: float, b: float) -> tuple[float, float]:
    return (a / S, b / S)


BOX = [40 / S, 60 / S, 1160 / S, 640 / S]
COLS3 = [_pt(90, 200), _pt(390, 500), _pt(690, 800)]


class TestRows:
    def test_one_band_per_line(self):
        rows = rg.ink_rows(_page([100, 400, 700]), BOX, COLS3)
        assert len(rows) == 8
        tops = [round(t * S) for t, _ in rows]
        assert tops == [100 + 60 * r for r in range(8)]
        assert all(27 <= (b - t) * S <= 30 for t, b in rows)

    def test_blank_box_has_no_rows(self):
        page = np.full((800, 1200), 255, np.uint8)
        assert rg.ink_rows(page, BOX, COLS3) == []

    def test_table_rows_ignores_a_printed_rule(self):
        page = _page([100, 400, 700])
        page[80:620, 300:303] = 0  # a vertical rule between two columns
        page[392:395, 60:1100] = 0  # a horizontal rule between two lines
        cols = [_pt(90, 320), _pt(320, 500), _pt(690, 800)]
        assert len(rg.table_rows(page, BOX, cols)) == 8

    def test_table_rows_keeps_a_sparse_line(self):
        skip = {(3, 1), (3, 2)}  # one line with a single value
        page = _page([100, 400, 700], skip=skip)
        assert len(rg.table_rows(page, BOX, COLS3)) == 8


class TestGlyphHeight:
    def test_middle_height_of_the_marks(self):
        page = _page([100, 400, 700])
        assert rg.glyph_height(page < 140) == 28

    def test_too_few_marks(self):
        ink = np.zeros((100, 100), bool)
        ink[10:40, 10:20] = True
        assert rg.glyph_height(ink) is None


class TestRefineCols:
    def test_edge_through_ink_moves_to_the_blank_strip(self):
        page = _page([100, 400, 700])
        rows = rg.ink_rows(page, BOX, COLS3)
        cut = [_pt(90, 430), _pt(430, 500), _pt(690, 800)]  # edge inside column 2
        out = rg.refine_cols(page, rows, cut)
        assert 182 < out[0][1] * S < 400
        assert out[0][1] == out[1][0]
        assert out[2] == cut[2]

    def test_clean_edges_stay(self):
        page = _page([100, 400, 700])
        rows = rg.ink_rows(page, BOX, COLS3)
        assert rg.refine_cols(page, rows, COLS3) == COLS3


class TestTableCells:
    def _cells(self, page, cols):
        rows = rg.ink_rows(page, BOX, cols)
        return rows, *rg.table_cells(page, BOX, rows, cols)

    def test_every_cell_gets_a_box_around_its_ink(self):
        rows, cols, cells = self._cells(_page([100, 400, 700]), COLS3)
        assert len(cols) == 3 and cells is not None
        assert len(cells) == 8 * 3
        y0, y1, x0, x1 = cells[2, 1]
        assert x0 * S <= 400 and x1 * S >= 482
        assert abs(y0 * S - 220) <= 2 and abs(y1 * S - 248) <= 2

    def test_skipped_column_is_added(self):
        page = _page([100, 400, 700, 950])
        rows, cols, cells = self._cells(page, COLS3)  # detector missed the 4th
        assert len(cols) == 4 and cells is not None
        assert cols[3][0] * S <= 950 and cols[3][1] * S >= 1032

    def test_merged_column_is_split(self):
        page = _page([100, 400, 700])
        wide = [_pt(90, 200), _pt(390, 800)]  # two columns detected as one
        rows, cols, cells = self._cells(page, wide)
        assert len(cols) == 3

    def test_spaced_number_is_joined_into_one_column(self):
        # '.939 1483': a second group a small, steady gap to the right,
        # which the detector reported as a column of its own
        page = _page([100, 700])
        for r in range(8):
            y = 100 + 60 * r
            for k in range(4):
                x = 196 + 22 * k
                page[y : y + 28, x : x + 16] = 0
        cols = [_pt(90, 189), _pt(189, 310), _pt(690, 800)]
        rows, out, cells = self._cells(page, cols)
        assert len(out) == 2
        assert out[0][0] * S <= 100 and out[0][1] * S >= 278

    def test_unusable_rows_give_no_cells(self):
        page = _page([100, 400, 700])
        cols, cells = rg.table_cells(page, BOX, [], COLS3)
        assert cells is None and cols == COLS3
