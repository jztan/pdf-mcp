"""Rules behind the re-read of scanned-table cells (issue #117)."""

import pytest

from pdf_mcp.reread_rules import (
    CellReadings,
    canon,
    cell_status,
    clean,
    column_format,
    is_confirmed,
    matches_stored,
    table_refused,
)


class TestCanon:
    @pytest.mark.parametrize(
        "text,value",
        [
            ("48.7", "48.7"),
            ("1,234", "1234.0"),
            ("·0154", "0.0154"),
            ("-3.1", "-3.1"),
            ("−3.1", "-3.1"),
            ("+4", "4.0"),
            ("-0", "0.0"),
            ("12 *", "12.0"),
        ],
    )
    def test_one_number(self, text, value):
        assert canon(text) == value

    @pytest.mark.parametrize("text", [None, "", "—", "12-34", "B-105", "Tes"])
    def test_not_a_number(self, text):
        assert canon(text) is None

    def test_sign_is_kept(self):
        assert canon("-3.1") != canon("3.1")


class TestClean:
    def test_zero_comma_is_a_decimal(self):
        assert clean("0,106") == "0.106"

    def test_spaced_decimal_is_joined(self):
        assert clean(".939 1483") == ".9391483"

    def test_lost_raised_point_in_a_column_of_them(self):
        fmt = column_format(["01548", "02310", "00971", "01102", "01333"])
        assert clean("01548", fmt) == ".01548"

    def test_thousands_read_as_decimal(self):
        fmt = column_format(["1,134", "2,250", "980", "1,410", "1,002"])
        assert clean("1.134", fmt) == "1,134"

    def test_decimal_column_keeps_its_point(self):
        fmt = column_format(["1.134", "0.250", "0.980", "1.410", "0.002"])
        assert clean("1.134", fmt) == "1.134"

    def test_no_digit_is_left_alone(self):
        assert clean("Tes") == "Tes"


class TestMatchesStored:
    def test_same_number(self):
        assert matches_stored("48.7", "48.7")

    def test_garbled_form_of_the_same_digits(self):
        assert matches_stored("48.7", "48'7")

    def test_other_digits(self):
        assert not matches_stored("48.7", "43.1")

    def test_no_stored_text(self):
        assert not matches_stored("48.7", None)

    def test_reading_is_part_of_a_number(self):
        assert not matches_stored("27", "16 27")


class TestIsConfirmed:
    def test_stored_text_and_second_reader_agree(self):
        assert is_confirmed(CellReadings("48.7", "48.7", second="48.7"))

    def test_stored_text_alone_is_not_enough(self):
        assert not is_confirmed(CellReadings("48.7", "48.7", second="43.7"))

    def test_readers_agree_without_stored_text(self):
        cell = CellReadings("48.7", None, second="48.7", tesseract="48.7")
        assert is_confirmed(cell)

    def test_without_tesseract_readers_alone_do_not_confirm(self):
        assert not is_confirmed(CellReadings("48.7", None, second="48.7"))

    def test_readers_overrule_unrelated_stored_text(self):
        cell = CellReadings("48.7", "Tes", second="48.7", tesseract="48.7")
        assert is_confirmed(cell)

    def test_stored_text_one_digit_off_is_a_warning(self):
        cell = CellReadings("48.7", "43.7", second="48.7", tesseract="48.7")
        assert not is_confirmed(cell)

    def test_plain_picture_reader_sees_another_number(self):
        cell = CellReadings("48.7", "48.7", second="48.7", plain="148.7")
        assert not is_confirmed(cell)

    def test_sign_must_match(self):
        cell = CellReadings("3.1", None, second="-3.1", tesseract="3.1")
        assert not is_confirmed(cell)

    def test_unknown_sign(self):
        cell = CellReadings("3.1", "3.1", second="3.1", sign_unsure=True)
        assert not is_confirmed(cell)


class TestTable:
    def test_readers_disagree_too_often(self):
        good = [CellReadings(f"{n}.5", second=f"{n}.5") for n in range(10, 17)]
        bad = [CellReadings("21.5", second="27.5"), CellReadings("22.5", second="2")]
        assert table_refused(good + bad)
        assert not table_refused(good + bad[:1])

    def test_small_table_is_never_refused(self):
        cells = [CellReadings("21.5", second="27.5")] * 5
        assert not table_refused(cells)

    def test_status(self):
        cell = CellReadings("48.7", "48.7", second="48.7")
        assert cell_status(cell) == "confirmed"
        assert cell_status(cell, refused=True) == "unconfirmed"
        assert cell_status(CellReadings("Smelts", "Smelts")) == "none"
        assert cell_status(CellReadings(None, "48.7")) == "none"
