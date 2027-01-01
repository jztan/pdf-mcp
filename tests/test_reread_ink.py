"""Ink primitives of the scanned-table re-read."""

import numpy as np

from pdf_mcp import reread_ink as ri


def _mask(rows: list[str]) -> np.ndarray:
    return np.array([[c == "#" for c in r] for r in rows])


class TestRuns:
    def test_spans(self):
        m = np.array([0, 1, 1, 0, 0, 1], bool)
        assert ri.runs(m) == [(1, 3), (5, 6)]

    def test_empty_and_full(self):
        assert ri.runs(np.zeros(4, bool)) == []
        assert ri.runs(np.ones(4, bool)) == [(0, 4)]


class TestMarks:
    def test_corner_touch_is_one_mark(self):
        marks = ri.Marks(_mask(["#..", ".#.", "..#"]))
        assert marks.count == 1
        assert tuple(marks.box[1]) == (0, 3, 0, 3)
        assert marks.size[1] == 3

    def test_separate_marks_in_reading_order(self):
        marks = ri.Marks(_mask(["..##.", ".....", "#...#", "#...."]))
        assert marks.count == 3
        assert marks.labels[0, 2] == 1
        assert marks.labels[2, 0] == 2
        assert marks.labels[2, 4] == 3
        assert tuple(marks.box[2]) == (2, 4, 0, 1)
        assert list(marks.height[1:]) == [1, 2, 1]
        assert list(marks.width[1:]) == [2, 1, 1]

    def test_u_shape_joins_late(self):
        marks = ri.Marks(_mask(["#.#", "#.#", "###"]))
        assert marks.count == 1
        assert marks.size[1] == 7
        assert np.array_equal(marks.labels > 0, _mask(["#.#", "#.#", "###"]))

    def test_blank(self):
        marks = ri.Marks(np.zeros((3, 4), bool))
        assert marks.count == 0
        assert not marks.labels.any()


class TestLongRuns:
    def test_keeps_only_long_vertical_runs(self):
        m = _mask(["#.#", "#.#", "#..", "#.#"])
        assert np.array_equal(
            ri.long_runs(m, 3, 0), _mask(["#..", "#..", "#..", "#.."])
        )

    def test_horizontal(self):
        m = _mask(["###.#", "##.##"])
        assert np.array_equal(ri.long_runs(m, 3, 1), _mask(["###..", "....."]))


class TestSpreadAndGrow:
    def test_spread_along_one_axis(self):
        m = _mask([".....", "..#..", "....."])
        assert np.array_equal(ri.spread(m, 1, 1), _mask([".....", ".###.", "....."]))
        assert np.array_equal(ri.spread(m, 1, 0), _mask(["..#..", "..#..", "..#.."]))

    def test_grow_is_a_diamond(self):
        m = np.zeros((5, 5), bool)
        m[2, 2] = True
        want = _mask(["..#..", ".###.", "#####", ".###.", "..#.."])
        assert np.array_equal(ri.grow(m, 2), want)


def test_no_rules_drops_a_printed_line_and_keeps_digits():
    ink = np.zeros((60, 120), bool)
    ink[:, 50:52] = True  # a vertical rule
    ink[30, :] = True  # a horizontal rule
    ink[10:20, 10:16] = True  # a digit-sized mark
    out = ri.no_rules(ink, 10.0)
    assert out[10:20, 10:16].all()
    assert not out[:, 50:52].any()
    assert not out[30].any()


class TestLevelPage:
    def test_clean_page_is_untouched(self):
        page = np.full((240, 240), 255, np.uint8)
        page[100:110, 50:150] = 20
        assert ri.level_page(page) is page

    def test_grey_page_is_whitened(self):
        page = np.full((240, 240), 150, np.uint8)
        page[100:140, 40:200] = 60
        out = ri.level_page(page)
        assert np.median(out) >= 240
        assert out[120, 120] < 140

    def test_tiny_page_is_untouched(self):
        page = np.full((10, 10), 100, np.uint8)
        assert ri.level_page(page) is page
