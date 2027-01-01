"""Page size and sideways checks."""

import numpy as np

from pdf_mcp import reread_page as rp
from pdf_mcp.reread_ink import SCALE as S


def _marks(tall: bool) -> np.ndarray:
    """A page of 60 glyph-sized marks, 30 x 18 px, upright or on their side."""
    page = np.full((600, 900), 255, np.uint8)
    h, w = (30, 18) if tall else (18, 30)
    for r in range(6):
        for c in range(10):
            page[60 + 80 * r : 60 + 80 * r + h, 60 + 80 * c : 60 + 80 * c + w] = 0
    return page


BOX = [0, 0, 900 / S, 600 / S]


class TestPageFactor:
    def test_book_sized_pages_are_left_alone(self):
        assert rp.page_factor(612, 792) == 1.0
        assert rp.page_factor(5 * 72, 4 * 72) == 1.0

    def test_huge_and_tiny_pages_go_to_book_size(self):
        assert rp.page_factor(50 * 72, 30 * 72) == 10 / 50
        assert rp.page_factor(2 * 72, 3 * 72) == 10 / 3


class TestUprightScore:
    def test_upright_marks(self):
        assert rp.upright_score(_marks(True), BOX) == 1.0

    def test_marks_on_their_side(self):
        assert rp.upright_score(_marks(False), BOX) == 0.0

    def test_turning_the_page_flips_the_score(self):
        assert rp.upright_score(rp.turn_page(_marks(False), "L"), [0, 0, 999, 999]) == 1

    def test_too_few_marks(self):
        assert rp.upright_score(np.full((600, 900), 255, np.uint8), BOX) is None
        assert rp.upright_score(_marks(True), [0, 0, 0, 0]) is None


class TestTurning:
    def test_box_follows_the_ink(self):
        page = np.full((400, 600), 255, np.uint8)
        page[40:80, 100:300] = 0  # x 100-300, y 40-80 of a 600 x 400 page
        for way in "LR":
            x0, y0, x1, y1 = rp.turn_box((100, 40, 300, 80), 600, 400, way)
            turned = rp.turn_page(page, way)
            assert turned.shape == (600, 400)
            assert (turned[int(y0) : int(y1), int(x0) : int(x1)] == 0).all()
            assert int((turned == 0).sum()) == 40 * 200

    def test_words_keep_their_text(self):
        got = rp.turn_words([(100, 40, 300, 80, "12.5", 0)], 600, 400, "R")
        assert got == [(320, 100, 360, 300, "12.5", 0)]


class TestNumberLike:
    def test_numbers(self):
        for t in ("12.5", "1,234", "-0.5", "48", "5·4", "1 234,567"[:5]):
            assert rp.number_like(t), t

    def test_not_numbers(self):
        for t in (None, "", "7", "Wheat", "12 bushels", "a1"):
            assert not rp.number_like(t), t


class TestPickTurn:
    def test_surely_sideways_marks_always_turn(self):
        assert rp.pick_turn(0.1, 50, 3, 40) == "R"
        assert rp.pick_turn(0.1, 50, 40, 3) == "L"

    def test_near_tie_between_the_turns_goes_right(self):
        assert rp.pick_turn(0.1, 0, 12, 10) == "R"

    def test_doubtful_marks_need_a_clear_win(self):
        assert rp.pick_turn(0.4, 40, 3, 45) == "U"
        assert rp.pick_turn(0.4, 10, 3, 45) == "R"

    def test_no_score_counts_as_sideways(self):
        assert rp.pick_turn(None, 40, 3, 45) == "R"
