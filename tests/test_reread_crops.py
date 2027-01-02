"""Cell pictures and the two rules that look at them."""

import numpy as np

from pdf_mcp import reread_crops as rc
from pdf_mcp.reread_ink import SCALE as S


def _page() -> np.ndarray:
    """Three lines (28 px tall, 60 px pitch) of one four-digit number."""
    page = np.full((400, 600), 255, np.uint8)
    for r in range(3):
        y = 100 + 60 * r
        for k in range(4):
            page[y : y + 28, 200 + 22 * k : 216 + 22 * k] = 0
    return page


ROWS = [((100 + 60 * r) / S, (128 + 60 * r) / S) for r in range(3)]
X0, X1 = 180 / S, 310 / S


class TestBandLimits:
    def test_grows_towards_each_neighbour_by_at_most_half_its_height(self):
        top, bottom = rc.band_limits(ROWS, 1, 400 / S)
        assert abs(top * S - 146) < 1e-6
        assert abs(bottom * S - 202) < 1e-6

    def test_outer_rows_grow_by_at_most_half_their_height(self):
        top, _ = rc.band_limits(ROWS, 0, 400 / S)
        _, bottom = rc.band_limits(ROWS, 2, 400 / S)
        assert abs(top * S - 86) < 1e-6
        assert abs(bottom * S - 262) < 1e-6

    def test_stays_on_the_page(self):
        rows = [(0.5, 5.0)]
        assert rc.band_limits(rows, 0, 6.0) == (0, 6.0)


class TestCropPlain:
    def test_trimmed_to_the_ink_with_a_margin(self):
        top, bottom = rc.band_limits(ROWS, 1, 400 / S)
        crop = rc.crop_plain(_page(), X0, X1, top, bottom)
        assert crop is not None
        assert crop.shape == (28 + 12, 82 + 12)

    def test_blank_cell(self):
        assert rc.crop_plain(_page(), 400 / S, 500 / S, *ROWS[1]) is None


class TestCropClean:
    def _crop(self, page: np.ndarray) -> np.ndarray | None:
        grown = rc.band_limits(ROWS, 1, 400 / S)
        return rc.crop_clean(page, X0, X1, ROWS[1], grown, ROWS)

    def test_plain_number_comes_back_whole(self):
        crop = self._crop(_page())
        assert crop is not None
        assert crop.shape == (28 + 12, 82 + 12)
        assert (crop < 140).sum() == 4 * 16 * 28

    def test_vertical_rule_and_ink_beyond_it_are_blanked(self):
        page = _page()
        page[60:300, 296:299] = 0  # a rule right of the number
        page[160:188, 302:308] = 0  # ink of the next column
        crop = self._crop(page)
        assert crop is not None
        assert crop.shape == (28 + 12, 82 + 12)

    def test_rule_joined_to_the_bottom_rule_is_blanked(self):
        # Where a column rule meets the table's bottom rule the two are one
        # wide mark; the rule must still leave the last line's picture.
        page = _page()
        page[60:300, 296:299] = 0  # a rule right of the number
        page[300:303, 170:320] = 0  # the bottom rule it runs into
        grown = rc.band_limits(ROWS, 2, 400 / S)
        crop = rc.crop_clean(page, X0, X1, ROWS[2], grown, ROWS)
        assert crop is not None
        assert crop.shape == (28 + 12, 82 + 12)
        assert (crop < 140).sum() == 4 * 16 * 28

    def test_touching_lines_with_no_level_rule_stay_whole(self):
        # Stems that touch from line to line (stacked brackets) make a tall
        # wide mark too, but no level rule joins them: nothing is cut out.
        page = _page()
        page[90:270, 190:194] = 0  # a stem through all three lines
        page[100:104, 190:200] = 0  # joined to the first digit of a line
        page[160:164, 190:200] = 0
        crop = self._crop(page)
        assert crop is not None
        assert (crop[:, :12] < 140).any()

    def test_leader_dot_at_the_end_is_blanked(self):
        page = _page()
        page[182:187, 184:189] = 0  # a small mark well left of the number
        crop = self._crop(page)
        assert crop is not None
        assert crop.shape == (28 + 12, 82 + 12)

    def test_speck_is_blanked(self):
        page = _page()
        page[150:152, 240:243] = 0  # six pixels between the lines
        crop = self._crop(page)
        assert crop is not None
        assert (crop < 140).sum() == 4 * 16 * 28

    def test_blank_cell(self):
        grown = rc.band_limits(ROWS, 1, 400 / S)
        blank = rc.crop_clean(_page(), 400 / S, 500 / S, ROWS[1], grown, ROWS)
        assert blank is None


def _digits(dot: tuple[int, int, int, int] | None) -> np.ndarray:
    """Two digit-sized marks with an optional (y0, y1, x0, x1) mark between."""
    pic = np.full((60, 90), 255, np.uint8)
    pic[10:50, 10:30] = 0
    pic[10:50, 55:75] = 0
    if dot:
        pic[dot[0] : dot[1], dot[2] : dot[3]] = 0
    return pic


class TestRaisedDot:
    def test_round_mark_between_digits_is_a_point(self):
        assert rc.raised_dot(_digits((22, 30, 38, 46)), "54") == "5.4"

    def test_reader_saw_a_mark_there(self):
        assert rc.raised_dot(_digits((22, 30, 38, 46)), "5-4") == "5.4"

    def test_dash_is_left_alone(self):
        assert rc.raised_dot(_digits((27, 31, 34, 50)), "5-4") == "5-4"

    def test_no_mark(self):
        assert rc.raised_dot(_digits(None), "54") == "54"

    def test_colon_is_not_a_point(self):
        # 8:44 is a time: the upper dot has the lower one under it.
        pic = _digits((22, 30, 38, 46))
        pic[42:50, 38:46] = 0
        assert rc.raised_dot(pic, "5:4") == "5:4"

    def test_piece_of_a_broken_digit_is_not_a_point(self):
        # The ball of a 2 broken off its stroke sits over the digit's own foot.
        pic = _digits((14, 22, 38, 46))
        pic[38:50, 36:50] = 0
        assert rc.raised_dot(pic, "52") == "52"

    def test_ball_over_its_own_digit_is_not_a_point(self):
        # The ball of a 6 broken off its stroke sits over the 6's bowl, which
        # is as tall as a digit.
        pic = _digits((14, 22, 38, 46))
        pic[26:50, 36:50] = 0
        assert rc.raised_dot(pic, "56") == "56"

    def test_reading_with_a_point_or_comma_is_left_alone(self):
        pic = _digits((22, 30, 38, 46))
        assert rc.raised_dot(pic, "5.4") == "5.4"
        assert rc.raised_dot(pic, "5,4") == "5,4"

    def test_nothing_to_look_at(self):
        assert rc.raised_dot(None, "54") == "54"
        assert rc.raised_dot(_digits(None), None) is None


class TestSignOf:
    def _pic(self, h: int, w: int) -> np.ndarray:
        return np.zeros((h + 12, w + 12), np.uint8)

    def test_flat_mark_is_a_minus_whatever_was_read(self):
        assert rc.sign_of("f", self._pic(4, 20)) == "-"

    def test_square_mark_read_as_a_cross_is_a_plus(self):
        assert rc.sign_of("t", self._pic(18, 18)) == "+"

    def test_square_mark_read_as_something_else_is_unknown(self):
        assert rc.sign_of("8", self._pic(18, 18)) is None

    def test_reading_decides_without_a_picture(self):
        assert rc.sign_of("\u2212", None) == "-"
        assert rc.sign_of("+", None) == "+"
        assert rc.sign_of("", None) is None
