"""Linking native and layout-model tables (spec shape C)."""

import copy

from pdf_mcp.merge_tables import merge, normalise_cell


def _t(bbox, header, rows, **kw):
    return {"bbox": bbox, "header": header, "rows": rows, **kw}


NATIVE = _t(
    [100, 100, 500, 300],
    ["", "2024", "2023"],
    [["Net sales", "1,234", "5,678"]],
    index=0,
    split_cells=2,
)


def test_no_overlap_appends_with_null_group():
    addon = _t([100, 400, 500, 600], ["", "2024"], [["Cost", "1"]])
    out = merge([dict(NATIVE)], [addon])
    assert [t["source"] for t in out] == ["native", "layout_model"]
    assert [t["index"] for t in out] == [0, 1]
    assert out[0]["group_id"] is None and out[1]["group_id"] is None
    assert out[0]["split_cells"] == 2


def test_identical_pair_collapses_with_confirmed_by():
    addon = _t(
        [102, 98, 498, 305], ["", "2024", "2023"], [["Net sales", "1,234", "5,678"]]
    )
    out = merge([dict(NATIVE)], [addon])
    assert len(out) == 1
    assert out[0]["source"] == "native"
    assert out[0]["confirmed_by"] == "layout_model"


def test_header_only_difference_stays_grouped():
    addon = _t([100, 100, 500, 300], ["", "FY2024", "2023"], NATIVE["rows"])
    out = merge([dict(NATIVE)], [addon])
    assert len(out) == 2
    assert out[0]["group_id"] == out[1]["group_id"] is not None
    assert "confirmed_by" not in out[0]


def test_split_dollar_native_vs_addon_stays_grouped():
    native = _t(
        [0, 0, 400, 100],
        ["", "2024", "2023"],
        [["Total deposits", "$ 2,4", "06,032 $", "2,400,688"]],
        index=0,
    )
    addon = _t(
        [0, 0, 400, 100],
        ["", "2024", "2023"],
        [["Total deposits", "$ 2,406,032", "$ 2,400,688"]],
    )
    out = merge([native], [addon])
    assert len(out) == 2
    assert out[0]["group_id"] == out[1]["group_id"] == 0


def test_dollar_glue_counts_as_identical():
    addon = _t(
        [100, 100, 500, 300], ["", "2024", "2023"], [["Net  sales", "$1,234", "5,678"]]
    )
    native = _t(
        [100, 100, 500, 300],
        ["", "2024", "2023"],
        [["Net sales", "$ 1,234", "5,678"]],
        index=0,
    )
    assert len(merge([native], [addon])) == 1
    assert normalise_cell(" $ 1,234 ") == "$1,234"
    assert normalise_cell("12 %") == "12%"


def test_greedy_one_to_one():
    a1 = _t([100, 100, 500, 300], ["x"], [["1"]])
    a2 = _t([110, 110, 490, 290], ["y"], [["2"]])
    out = merge([dict(NATIVE)], [a1, a2])
    groups = [t["group_id"] for t in out]
    assert groups.count(0) == 2 and groups.count(None) == 1


def test_inputs_not_mutated():
    native = [copy.deepcopy(NATIVE)]
    addon = [_t([100, 100, 500, 300], ["x"], [["1"]])]
    before = copy.deepcopy((native, addon))
    merge(native, addon)
    assert (native, addon) == before
