"""Arabic/Hebrew mark stripping used by the keyword index."""

import unicodedata

from pdf_mcp.script_marks import (
    STRIP_CHARS,
    has_strippable,
    strip_marks,
    strip_with_map,
)


def test_strips_harakat_and_tatweel():
    assert strip_marks("قَالَ") == "قال"
    assert strip_marks("كـتـاب") == "كتاب"


def test_strips_hebrew_points_keeps_punctuation():
    assert strip_marks("שָׁלוֹם") == "שלום"
    assert strip_marks("בית־ספר") == "בית־ספר"  # maqaf U+05BE kept
    assert "׃" in strip_marks("סוף׃")  # sof pasuq kept


def test_keeps_separators_and_lm_letters():
    for ch in "۝۞۩ۥۦ":
        assert ch in strip_marks("ا" + ch + "ب")


def test_strips_quranic_0610_range_and_extended_a():
    assert strip_marks("بؐ") == "ب"
    assert strip_marks("بࣰ") == "ب"


def test_indic_and_latin_untouched_same_object():
    s = "हिन्दी Café"
    assert strip_marks(s) is s
    assert not has_strippable(s)


def test_has_strippable_on_voweled_arabic():
    assert has_strippable("قَالَ")
    assert not has_strippable("قال")


def test_idempotent():
    assert strip_marks(strip_marks("قَالَ")) == strip_marks("قَالَ")


def test_map_points_to_original_indices():
    original = "قَالَ x"
    out, index = strip_with_map(original)
    assert out == "قال x"
    assert [original[index[i]] for i in range(len(out))] == list(out)
    assert index[-1] == len(original)


def test_map_identity_when_nothing_stripped():
    out, index = strip_with_map("abc")
    assert out == "abc"
    assert index == [0, 1, 2, 3]


def test_strip_set_matches_unicode_data():
    def mn_in(lo, hi):
        return sum(1 for c in range(lo, hi + 1) if unicodedata.category(chr(c)) == "Mn")

    in_block = [c for c in STRIP_CHARS if 0x0590 <= ord(c) <= 0x05FF]
    assert len(in_block) == mn_in(0x0590, 0x05FF)
    arabic = [c for c in STRIP_CHARS if 0x0600 <= ord(c) <= 0x06FF]
    assert len(arabic) == mn_in(0x0600, 0x06FF) + 1  # plus tatweel U+0640
    assert "ـ" in STRIP_CHARS


def test_python_search_strips_both_sides():
    from pdf_mcp.tools._search_common import _python_search

    matches, counts = _python_search({0: "قَالَ القَاضِي"}, "قال", 5, 40)
    assert counts == {0: 1}
    assert "قَالَ" in matches[0]["excerpt"]


def test_count_query_tokens_ignores_marks():
    from pdf_mcp.extractor import count_query_tokens

    assert count_query_tokens("قال القاضي", "قَالَ") == 1
    assert count_query_tokens("قَالَ القَاضِي", "قال") == 1


def test_fold_for_match_latin_unchanged():
    from pdf_mcp.extractor import _fold_for_match

    assert _fold_for_match("Pre-training") == "pretraining"
