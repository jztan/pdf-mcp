"""Tests for the cross-hardware benchmark scripts (scripts/hwbench_*)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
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
server = _load("hwbench_embed_server")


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
        assert s["max_s"] == 0.3 and s["p99_s"] == 0.3


class TestLatencyStages:
    def test_split_separates_gpu_able_from_cpu_work(self):
        r = latency.split_query(
            1.0,
            {
                "keyword_s": 0.5,
                "vector_scan_s": 0.1,
                "excerpt_build_s": 0.3,
                "query_embed_s": 0.01,
                "excerpt_embed_s": 0.2,
            },
        )
        assert r["embedding_s"] == 0.21
        assert r["other_s"] == pytest.approx(0.09)

    def test_stage_timer_times_and_restores(self):
        import types

        mod = types.SimpleNamespace(f=lambda: 7)
        with latency.StageTimer(mod, "f") as t:
            assert mod.f() == 7
        assert t.take() >= 0.0
        assert mod.f() == 7 and not hasattr(mod.f, "__wrapped__")

    def test_stage_names_exist_in_corpus_tools(self):
        from pdf_mcp.tools import corpus_tools

        for _, attr in latency.STAGES:
            assert callable(getattr(corpus_tools, attr))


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

    def test_steps_default_to_all_and_pass_through(self):
        ud = launch.user_data("GET", "PUTRES", "PUTLOG", "c8g.2xlarge", "cpu")
        assert "hwbench_box.sh 'c8g.2xlarge' 'cpu' 'all'" in ud
        ud = launch.user_data(
            "GET", "PUTRES", "PUTLOG", "c8g.2xlarge", "cpu", "latency"
        )
        assert "hwbench_box.sh 'c8g.2xlarge' 'cpu' 'latency'" in ud


class TestArmLaunch:
    def test_cpu_keeps_the_stock_ubuntu_ami_and_arm64_default(self):
        assert launch.resolve_arch("cpu", None) == "arm64"
        assert launch.resolve_arch("cpu", "amd64") == "amd64"
        assert launch.ami_param("cpu", "arm64") == launch.UBUNTU_AMI_PARAM.format(
            arch="arm64"
        )

    def test_accelerator_arms_default_to_their_dlami_on_amd64(self):
        assert launch.resolve_arch("cuda", None) == "amd64"
        assert launch.resolve_arch("remote", None) == "amd64"
        cuda = launch.ami_param("cuda", "amd64")
        neuron = launch.ami_param("remote", "amd64")
        assert cuda.startswith("/aws/service/deeplearning/ami/x86_64/")
        assert "nvidia-driver-gpu-ubuntu-24.04" in cuda
        assert neuron == (
            "/aws/service/neuron/dlami/pytorch-2.9/ubuntu-24.04/latest/image_id"
        )

    def test_accelerator_arm_on_arm64_is_refused(self):
        with pytest.raises(ValueError):
            launch.resolve_arch("cuda", "arm64")
        with pytest.raises(ValueError):
            launch.resolve_arch("remote", "arm64")

    def test_ami_param_override_wins(self):
        assert launch.ami_param("cuda", "amd64", "/my/param") == "/my/param"

    @pytest.mark.parametrize(
        "machine,arm", [("g6.xlarge", "cuda"), ("inf2.xlarge", "remote")]
    )
    def test_user_data_passes_the_arm_to_the_box(self, machine, arm):
        ud = launch.user_data("GET", "PUTRES", "PUTLOG", machine, arm)
        assert f"hwbench_box.sh '{machine}' '{arm}'" in ud
        assert ud.rstrip().endswith("shutdown -h now")


class TestBoxScript:
    BOX = SCRIPTS / "hwbench_box.sh"

    # The scripts run only on a Linux box and the Mac. On the Windows runner
    # `bash` exits 1 with no syntax error even on stdin (the WSL launcher),
    # so the Linux and macOS jobs carry this check.
    @pytest.mark.skipif(
        sys.platform == "win32" or shutil.which("bash") is None,
        reason="needs a POSIX bash",
    )
    def test_parses(self):
        # LF endings: a CRLF checkout is not what the box runs.
        for script in (self.BOX, self.BOX.with_name("hwbench_mac.sh")):
            text = script.read_text(encoding="utf-8").replace("\r\n", "\n")
            subprocess.run(["bash", "-n"], input=text, text=True, check=True)

    def test_latency_steps_skip_everything_but_index_and_latency(self):
        text = self.BOX.read_text(encoding="utf-8")
        body = text[text.index("phase setup_done") :]
        guarded = body.split('if [ "$STEPS" = all ]; then')
        assert len(guarded) == 3  # recheck, then incremental..ocr
        assert "phase index" in guarded[0]
        assert "phase latency" in guarded[1].split("fi\n", 1)[1]
        assert "phase recheck" in guarded[1].split("fi\n", 1)[0]
        tail = guarded[2].split("\nfi\n", 1)[0]
        for step in ("incremental", "vectors", "ocr"):
            assert f"phase {step}" in tail

    def test_accelerator_setup_fails_fast_before_setup_done(self):
        text = self.BOX.read_text(encoding="utf-8")
        done = text.index("phase setup_done")
        for check in (
            "hwbench_warm.py --arm cuda --check-only",
            "hwbench_warm.py --arm remote --check-only",
        ):
            assert text.index(check) < done
        # cpu and remote pin the CPU path; only cuda may pick the GPU.
        assert '[ "$ARM" != cuda ] && export PDF_MCP_CUDA=0' in text


class TestWarmCheckOnly:
    def test_indexing_args_required_without_check_only(self):
        with pytest.raises(SystemExit) as exc:
            warm.main(["--arm", "cpu"])
        assert exc.value.code == 2


def _fake_tokenize(texts):
    """[CLS]=101 + one id per word + [SEP]=102, no truncation (the server's
    own clip must handle over-long inputs)."""
    return [[101] + [1000 + len(w) for w in t.split()] + [102] for t in texts]


def _fake_run(ids, mask):
    """A stand-in model whose CLS state depends only on unmasked tokens, as
    a real encoder's does: [sum of ids, token count, first id, 1]."""
    m = mask.astype(np.float64)
    return np.stack(
        [(ids * m).sum(1), m.sum(1), ids[:, 0].astype(np.float64), np.ones(len(ids))],
        axis=1,
    )


def _fake_embedder(rows=4, buckets=(8, 16, 512)):
    return server.Embedder(
        _fake_tokenize, _fake_run, rows=rows, buckets=buckets, pad_id=0, sep_id=102
    )


class TestEmbedServerLogic:
    def test_clip_keeps_sep_and_limit(self):
        ids = [101] + list(range(1, 700)) + [102]
        out = server.clip_ids(ids, 512, 102)
        assert len(out) == 512 and out[0] == 101 and out[-1] == 102
        assert server.clip_ids([101, 5, 102], 512, 102) == [101, 5, 102]

    def test_plan_sorts_by_length_and_picks_smallest_bucket(self):
        packs = server.plan([3, 20, 7, 500, 9], rows=2, buckets=(8, 16, 32, 512))
        assert packs == [([3, 1], 512), ([4, 2], 16), ([0], 8)]
        covered = sorted(i for idx, _ in packs for i in idx)
        assert covered == [0, 1, 2, 3, 4]

    def test_plan_refuses_a_text_over_the_largest_bucket(self):
        with pytest.raises(ValueError):
            server.plan([513], rows=4, buckets=(512,))

    def test_pack_pads_masks_and_fills_dummy_rows(self):
        ids, mask = server.pack([[101, 7, 102], [101, 102]], [1, 0], 4, 8, 0)
        assert ids.shape == mask.shape == (4, 8)
        assert ids.dtype == np.int64
        assert ids[0].tolist()[:2] == [101, 102] and mask[0].sum() == 2
        assert ids[1].tolist()[:3] == [101, 7, 102] and mask[1].sum() == 3
        assert mask[2].tolist() == [1, 0, 0, 0, 0, 0, 0, 0]  # dummy, never all-zero

    def test_cls_pooling_and_l2_normalisation(self):
        hidden = np.zeros((2, 5, 3), dtype=np.float32)
        hidden[0, 0] = [3, 4, 0]
        hidden[1, 0] = [0, 0, 2]
        hidden[:, 1:] = 9.0  # non-CLS tokens must not leak into the vector
        vecs = server.l2_normalize(server.cls_pool(hidden))
        np.testing.assert_allclose(vecs, [[0.6, 0.8, 0.0], [0.0, 0.0, 1.0]])
        np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0)

    def test_embed_keeps_input_order_and_padding_does_not_change_vectors(self):
        texts = ["a bb ccc", "dddd", "e " * 12, "ff gg"]
        emb = _fake_embedder()
        vecs, tokens = emb.embed(texts)
        assert vecs.shape == (4, 4)
        assert tokens == sum(len(t) for t in _fake_tokenize(texts))
        for i, t in enumerate(texts):
            alone, _ = _fake_embedder(rows=1, buckets=(512,)).embed([t])
            np.testing.assert_allclose(vecs[i], alone[0], rtol=1e-6)

    def test_over_long_input_is_cut_not_failed(self):
        vecs, tokens = _fake_embedder().embed(["w " * 3000, "short"])
        assert vecs.shape == (2, 4) and tokens == 512 + 3

    def test_parse_request(self):
        assert server.parse_request(b'{"input": "one"}') == ["one"]
        assert server.parse_request(b'{"input": ["a", "b"], "model": "m"}') == [
            "a",
            "b",
        ]
        for bad in (b'{"input": []}', b'{"input": [1]}', b"{}", b"[]"):
            with pytest.raises(ValueError):
                server.parse_request(bad)
        with pytest.raises(ValueError):
            server.parse_request(b"not json")


class TestEmbedServerHttp:
    @pytest.fixture
    def url(self):
        info = {"model": "bge-small-en-v1.5", "backend": "fake"}
        httpd = server.ThreadingHTTPServer(
            ("127.0.0.1", 0), server.make_handler(_fake_embedder(), info)
        )
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
        httpd.shutdown()
        httpd.server_close()

    @staticmethod
    def _post(url, payload: bytes):
        req = urllib.request.Request(
            url + "/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_openai_shape(self, url):
        status, body = self._post(url, json.dumps({"input": ["x y", "z"]}).encode())
        assert status == 200
        assert body["object"] == "list"
        assert [d["index"] for d in body["data"]] == [0, 1]
        assert all(d["object"] == "embedding" for d in body["data"])
        assert len(body["data"][0]["embedding"]) == 4
        assert body["usage"]["prompt_tokens"] == body["usage"]["total_tokens"] == 7

    def test_bad_request_is_400_with_message(self, url):
        status, body = self._post(url, b'{"input": []}')
        assert status == 400 and "input" in body["error"]["message"]

    def test_health(self, url):
        with urllib.request.urlopen(url + "/health", timeout=10) as r:
            assert json.loads(r.read())["ok"] is True

    def test_pdf_mcp_remote_client_reads_the_response(self, url):
        from pdf_mcp import remote_embedder

        spec = remote_embedder.RemoteSpec(
            base_url=url + "/v1", model="bge-small-en-v1.5"
        )
        vecs = np.asarray(remote_embedder.encode(["one two", "three"], spec))
        assert vecs.shape == (2, 4)
        np.testing.assert_allclose(np.linalg.norm(vecs, axis=1), 1.0, rtol=1e-6)
