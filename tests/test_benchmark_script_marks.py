"""Fast tests for scripts/benchmark_script_marks.py (no bench link needed)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))

import benchmark_script_marks as bench  # noqa: E402


def _synthetic(docs, queries):
    return {"docs": docs, "queries": queries}


def test_trap_false_positive_counted(tmp_path):
    spec = _synthetic(
        {"hi": ["राम के घर", "सीता की बात"]},
        [
            {
                "id": "t",
                "doc": "hi",
                "kind": "trap",
                "query": "की",
                "gold_pages": [2],
            }
        ],
    )
    result = bench.run_synthetic(spec, tmp_path)
    # Page 1 holds only "के"; any returned page outside gold is a false positive.
    assert result["trap_false_positives"] == result["rows"][0]["false_positives"]
    assert result["rows"][0]["returned"] in ([2], [1, 2], [2, 1])


def test_cross_query_hit_requires_a_gold_page(tmp_path):
    spec = _synthetic(
        {"en": ["alpha beta", "gamma"]},
        [
            {
                "id": "x",
                "doc": "en",
                "kind": "cross",
                "query": "gamma",
                "gold_pages": [2],
            }
        ],
    )
    result = bench.run_synthetic(spec, tmp_path)
    assert result["cross_queries_hit"] == 1
    assert result["cross_queries"] == 1


def test_pass_bar_fails_on_any_false_positive():
    synthetic = {
        "trap_false_positives": 1,
        "negative_false_positives": 0,
        "exact_queries": 0,
        "exact_queries_hit": 0,
        "cross_queries": 0,
        "cross_queries_hit": 0,
    }
    assert bench.passes(synthetic, real_gated_deviations=0) is False


def test_exit_2_on_sha256_mismatch(tmp_path):
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-1.4 not the pinned bytes")
    manifest = {
        "docs": [
            {
                "id": "x",
                "file": "x.pdf",
                "url": "https://example.invalid/x.pdf",
                "sha256": "0" * 64,
                "lang": "hi",
                "gated": True,
            }
        ]
    }
    (tmp_path / "real_manifest.json").write_text(json.dumps(manifest), "utf-8")
    try:
        bench.verify_manifest(tmp_path / "real_manifest.json", tmp_path)
    except bench.SetupError as exc:
        assert "sha256" in str(exc)
    else:
        raise AssertionError("expected SetupError")


def test_presentation_form_census_counts_fb50_fe70_fb1d_ranges():
    text = "aﭐbﹰcיִdا"
    assert bench.presentation_form_chars(text) == 3
