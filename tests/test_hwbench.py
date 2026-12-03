"""Tests for the cross-hardware benchmark scripts (scripts/hwbench_*)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str):
    if str(SCRIPTS) not in sys.path:
        sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


corpus = _load("hwbench_corpus")
warm = _load("hwbench_warm")
latency = _load("hwbench_latency")
vectors = _load("hwbench_vectors")
launch = _load("hwbench_launch")
scanned = _load("benchmark_scanned_corpus")


def _pool(prefix: str, pages: list[int]) -> list[dict]:
    return [{"path": f"{prefix}/{i:03d}.pdf", "pages": p} for i, p in enumerate(pages)]


class TestPick:
    def test_seeded_pick_is_reproducible(self):
        tenk = _pool("tenk", [100, 120, 150, 200, 300, 90, 80, 110])
        arxiv = _pool("arxiv", [10, 20, 30, 20, 25, 15, 40, 20, 18, 22] * 10)
        a = corpus.pick(tenk, arxiv, seed=7, n_tenk=3, target_pages=800, n_held=4)
        b = corpus.pick(tenk, arxiv, seed=7, n_tenk=3, target_pages=800, n_held=4)
        assert a == b

    def test_held_docs_are_median_sized_arxiv_and_not_counted(self):
        tenk = _pool("tenk", [100, 120, 150])
        arxiv = _pool("arxiv", [5, 20, 20, 20, 60, 70, 20, 8, 9, 100] * 3)
        docs = corpus.pick(tenk, arxiv, seed=1, n_tenk=2, target_pages=300, n_held=3)
        held = [d for d in docs if d["held"]]
        main = [d for d in docs if not d["held"]]
        assert len(held) == 3
        assert all(d["set"] == "arxiv" and d["pages"] == 20 for d in held)
        assert sum(d["set"] == "10k" for d in main) == 2
        assert not {d["path"] for d in held} & {d["path"] for d in main}
        total = sum(d["pages"] for d in main)
        assert total >= 300
        assert total - main[-1]["pages"] < 300  # stops at the first doc past target

    def test_verify_flags_a_changed_file(self, tmp_path):
        pdf = tmp_path / "src.pdf"
        pdf.write_bytes(b"%PDF-1.4 one")
        manifest = {
            "docs": [
                {
                    "path": "x/src.pdf",
                    "held": False,
                    "sha256": corpus.sha256(pdf),
                }
            ]
        }
        man = tmp_path / "m.json"
        man.write_text(json.dumps(manifest))
        out = tmp_path / "out"
        (out / "corpus").mkdir(parents=True)
        (out / "corpus" / "src.pdf").write_bytes(b"%PDF-1.4 one")
        assert corpus.main(["verify", str(man), str(out)]) == 0
        (out / "corpus" / "src.pdf").write_bytes(b"%PDF-1.4 two")
        assert corpus.main(["verify", str(man), str(out)]) == 2


class TestActivePath:
    @pytest.mark.parametrize(
        "remote,providers,want",
        [
            (True, [], "remote"),
            (False, ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"),
            (False, ["CPUExecutionProvider"], "cpu"),
            (False, [], "cpu"),
        ],
    )
    def test_active_path(self, remote, providers, want):
        assert warm.active_path(remote, providers) == want


class TestLatencySummary:
    def test_percentile_nearest_rank(self):
        values = [float(i) for i in range(1, 101)]
        assert latency.percentile(values, 50) == 50.0
        assert latency.percentile(values, 95) == 95.0
        assert latency.percentile([3.0], 95) == 3.0

    def test_summary_splits_query_embed_from_the_rest(self):
        s = latency.summarize([0.30, 0.10, 0.20], [0.01, 0.01, 0.01])
        assert s["queries"] == 3
        assert s["p50_s"] == 0.2
        assert s["query_embed_mean_s"] == 0.01
        assert s["rest_p50_s"] == pytest.approx(0.19)


class TestCosineReport:
    def test_identical_vectors_pass(self):
        v = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)
        r = vectors.cosine_report(v, v.copy())
        assert r["below_threshold"] == 0
        assert r["min"] == pytest.approx(1.0, abs=1e-6)

    def test_a_drifted_vector_is_counted(self):
        v = np.eye(4, dtype=np.float32)
        w = v.copy()
        w[2] = [0, 0, 1, 1]
        r = vectors.cosine_report(w, v)
        assert r["below_threshold"] == 1
        assert r["min"] == pytest.approx(0.707107, abs=1e-5)

    def test_shape_mismatch_raises(self):
        with pytest.raises(ValueError):
            vectors.cosine_report(np.ones((2, 3)), np.ones((3, 3)))


class TestOcrSeconds:
    def test_from_first_running_poll_to_first_done_poll(self):
        polls = [
            {"t": 2.0, "status": "setting_up"},
            {"t": 7.0, "status": "running"},
            {"t": 900.0, "status": "running"},
            {"t": 905.5, "status": "done"},
            {"t": 906.0, "status": "done"},
        ]
        assert scanned.ocr_seconds(polls) == 903.5

    def test_none_without_ocr_work_or_without_an_end(self):
        assert scanned.ocr_seconds([{"t": 1.0, "status": None}]) is None
        assert scanned.ocr_seconds([{"t": 1.0, "status": "running"}]) is None


class TestUserData:
    def test_boot_script_always_uploads_and_terminates(self):
        ud = launch.user_data("GET", "PUTRES", "PUTLOG", "c8g.2xlarge", "cpu")
        assert ud.startswith("#!/bin/bash\nshutdown -h +360\n")
        assert ud.rstrip().endswith("shutdown -h now")
        assert "hwbench_box.sh 'c8g.2xlarge' 'cpu'" in ud
        assert "--upload-file /root/results.tgz 'PUTRES'" in ud
        assert len(ud.encode()) < 16 * 1024  # EC2 user-data limit, before URLs
