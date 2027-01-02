"""One table re-read end to end, with stand-in readers on a drawn page."""

import numpy as np

from pdf_mcp import reread_table as rt
from pdf_mcp.reread_ink import SCALE as S

BOX = [40 / S, 60 / S, 1160 / S, 640 / S]
COL_X = [100, 400, 700]
COLS = [(90 / S, 200 / S), (390 / S, 500 / S), (690 / S, 800 / S)]
ROWS = 8


def _page(marks: int = 4) -> np.ndarray:
    """White page with a block of ink per cell: 28 px tall lines, 60 px pitch."""
    page = np.full((800, 1200), 255, np.uint8)
    for r in range(ROWS):
        for x in COL_X:
            y = 100 + 60 * r
            for k in range(marks):
                page[y : y + 28, x + 22 * k : x + 22 * k + 16] = 0
    return page


def _words(text: str = "1234") -> list[tuple[float, float, float, float, str]]:
    return [
        (x / S, (100 + 60 * r) / S, (x + 82) / S, (128 + 60 * r) / S, text)
        for r in range(ROWS)
        for x in COL_X
    ]


def _readers(main: str = "1234", second: str = "1234", tess: str | None = None):
    many = (lambda pictures: [tess] * len(pictures)) if tess else None
    return rt.Readers(lambda a: main, lambda a: second, many)


class TestStoredIn:
    def test_words_by_centre_left_to_right(self):
        words = [(30, 10, 40, 20, "b"), (10, 10, 20, 20, "a"), (10, 50, 20, 60, "c")]
        assert rt.stored_in(words, 0, 50, 0, 30) == "a b"

    def test_no_word(self):
        assert rt.stored_in([], 0, 50, 0, 30) is None


class TestRereadTable:
    def test_a_reading_the_stored_text_and_second_reader_share_is_confirmed(self):
        got = rt.reread_table(_page(), BOX, COLS, _words(), _readers())
        assert got is not None and not got.refused
        assert (len(got.rows), len(got.cols)) == (ROWS, 3)
        assert len(got.cells) == ROWS * 3
        assert {got.status(r, c) for r, c in got.cells} == {"confirmed"}
        assert got.cells[0, 0].reading == "1234"
        assert got.cells[0, 0].stored == "1234"

    def test_a_reading_nothing_else_supports_is_unconfirmed(self):
        readers = _readers(second="1284")
        got = rt.reread_table(_page(), BOX, COLS, _words("9999"), readers)
        assert got is not None
        assert {got.status(r, c) for r, c in got.cells} == {"unconfirmed"}

    def test_readers_that_disagree_across_the_table_refuse_it(self):
        readers = _readers(second="1284")
        got = rt.reread_table(_page(), BOX, COLS, _words(), readers)
        assert got is not None and got.refused
        assert {got.status(r, c) for r, c in got.cells} == {"unconfirmed"}

    def test_three_readers_confirm_without_stored_text(self):
        got = rt.reread_table(_page(), BOX, COLS, [], _readers(tess="1234"))
        assert got is not None
        assert {got.status(r, c) for r, c in got.cells} == {"confirmed"}
        assert got.cells[0, 0].tesseract == "1234"

    def test_two_readers_alone_do_not_confirm(self):
        got = rt.reread_table(_page(), BOX, COLS, [], _readers())
        assert got is not None
        assert {got.status(r, c) for r, c in got.cells} == {"unconfirmed"}

    def test_a_label_has_no_status(self):
        readers = _readers(main="Wheat", second="Wheat")
        got = rt.reread_table(_page(), BOX, COLS, _words("Wheat"), readers)
        assert got is not None
        assert {got.status(r, c) for r, c in got.cells} == {"none"}
        assert got.cells[0, 0].second is None  # labels are not read twice

    def test_cell_outside_the_grid_has_no_status(self):
        got = rt.reread_table(_page(), BOX, COLS, _words(), _readers())
        assert got is not None and got.status(99, 0) == "none"

    def test_no_columns_or_no_ink(self):
        blank = np.full((800, 1200), 255, np.uint8)
        assert rt.reread_table(_page(), BOX, [], _words(), _readers()) is None
        assert rt.reread_table(blank, BOX, COLS, [], _readers()) is None

    def test_reader_names(self):
        assert _readers().names == ["pp-ocrv5", "pp-ocrv6"]
        assert _readers(tess="1").names[-1] == "tesseract"


class TestSigns:
    def _text(self, signs: list[str]) -> dict[tuple[int, int], str | None]:
        text: dict[tuple[int, int], str | None] = {}
        for r, s in enumerate(signs):
            text[r, 0] = s
            text[r, 1] = "12.5"
        return text

    def test_minus_column_signs_the_number_to_its_right(self):
        text = self._text(["-", "+", "-", "+", "-"])
        unsure = rt._apply_signs(text, {}, 5, 2)
        assert [text[r, 1] for r in range(5)] == ["-12.5", "12.5"] * 2 + ["-12.5"]
        assert unsure == set()

    def test_sign_that_cannot_be_told_marks_the_number_unsure(self):
        text = self._text(["-", "+", "-", "+", "l"])
        assert rt._apply_signs(text, {}, 5, 2) == {(4, 1)}
        assert text[4, 1] == "12.5"

    def test_flat_ink_is_a_minus_whatever_was_read(self):
        text = self._text(["-", "+", "-", "+", "f"])
        dash = np.full((16, 42), 255, np.uint8)
        assert rt._apply_signs(text, {(4, 0): dash}, 5, 2) == set()
        assert text[4, 1] == "-12.5"

    def test_a_column_of_numbers_is_not_a_sign_column(self):
        text = {(r, c): "12.5" for r in range(5) for c in range(2)}
        assert rt._apply_signs(text, {}, 5, 2) == set()
        assert text[0, 1] == "12.5"


class TestRaisedDotComma:
    def test_comma_reading_without_a_raised_mark_is_kept(self):
        picture = np.full((40, 120), 255, np.uint8)
        assert rt._raised_dot(picture, "29,759") == "29,759"


class TestSideways:
    def test_upright_table_is_read_as_printed(self):
        def never(way, box):
            raise AssertionError("an upright table is not turned")

        got, way = rt.reread_any_way(_page(), BOX, COLS, _words(), _readers(), never)
        assert way == "U" and got is not None
        assert {got.status(r, c) for r, c in got.cells} == {"confirmed"}

    def test_table_printed_sideways_is_turned_and_read(self):
        from pdf_mcp import reread_page as rp

        upright = np.full((800, 1200), 255, np.uint8)
        for r in range(ROWS):  # marks taller than wide, so the turn shows
            for x in COL_X:
                y = 100 + 60 * r
                for k in range(4):
                    upright[y : y + 28, x + 22 * k : x + 22 * k + 14] = 0
        printed = rp.turn_page(upright, "L")  # turning it right puts it upright
        w, h = printed.shape[1] / S, printed.shape[0] / S
        # the upright page's boxes, carried into the page as printed
        back = lambda b: list(rp.turn_box(b, 1200 / S, 800 / S, "L"))  # noqa: E731
        box = back(BOX)
        words = rp.turn_words(_words(), 1200 / S, 800 / S, "L")
        cols_here = [(40 / S, (40 + 600) / S)]

        def columns_for(way, b):
            return COLS if way == "R" else [(b[0], b[2])]

        # number-like only where each cell shows one whole number
        readers = rt.Readers(
            lambda a: "1234" if a.shape[1] > 2 * a.shape[0] else "x",
            lambda a: "1234",
        )
        got, way = rt.reread_any_way(
            printed, box, cols_here, words, readers, columns_for
        )
        assert (w, h) == (800 / S, 1200 / S)
        assert way == "R" and got is not None
        assert (len(got.rows), len(got.cols)) == (ROWS, 3)
        assert {got.status(r, c) for r, c in got.cells} == {"confirmed"}


class TestGrids:
    def test_text_and_status_line_up(self):
        from pdf_mcp.reread_rules import CellReadings

        got = rt.Reread(
            rows=[(0, 10), (10, 20)],
            cols=[(0, 50), (50, 100)],
            cells={
                (0, 0): CellReadings("Wheat", stored="Whcat"),
                (0, 1): CellReadings("48.7", stored="48.7", second="48.7"),
                (1, 1): CellReadings("17.5", stored="Tes"),
            },
            refused=False,
        )
        text, status = got.grids()
        assert text == [["Whcat", "48.7"], ["", "17.5"]]
        assert status == [["none", "confirmed"], ["none", "unconfirmed"]]
