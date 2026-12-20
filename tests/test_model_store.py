"""Opt-in table add-on: pinned ONNX models fetched on first use."""

import hashlib
import http.server
import threading
import time
from pathlib import Path

import pytest

from pdf_mcp import model_store as ms
from pdf_mcp.config import PDFConfig

HERON = b"heron-model-bytes" * 100
TATR = b"tatr-model-bytes" * 100


def _pins(heron: bytes = HERON, tatr: bytes = TATR) -> dict:
    return {
        "tag": "t1",
        "assets": {
            "heron": {
                "file": "heron.onnx",
                "size": len(heron),
                "sha256": hashlib.sha256(heron).hexdigest(),
            },
            "tatr_structure": {
                "file": "tatr_structure.onnx",
                "size": len(tatr),
                "sha256": hashlib.sha256(tatr).hexdigest(),
            },
        },
    }


@pytest.fixture
def server():
    """Local HTTP server: routes[path] = bytes | float (hang seconds)."""
    routes: dict[str, object] = {}
    hits: dict[str, int] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - stdlib name
            hits[self.path] = hits.get(self.path, 0) + 1
            route = routes.get(self.path)
            if route is None:
                self.send_response(404)
                self.end_headers()
                return
            if isinstance(route, float):
                time.sleep(route)
                route = b"late"
            assert isinstance(route, bytes)
            self.send_response(200)
            self.send_header("Content-Length", str(len(route)))
            self.end_headers()
            self.wfile.write(route)

        def log_message(self, *args):
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.routes = routes
    httpd.hits = hits
    httpd.base = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield httpd
    ms._reset_for_tests()  # finish any download before the server goes
    httpd.shutdown()
    httpd.server_close()


@pytest.fixture(autouse=True)
def _reset():
    ms._reset_for_tests()
    yield
    ms._reset_for_tests()


def _serve(server, heron=HERON, tatr=TATR):
    server.routes["/t1/heron.onnx"] = heron
    server.routes["/t1/tatr_structure.onnx"] = tatr


def _wait_ready(cache, pins, base, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        state, detail = ms.ensure(cache_dir=cache, pins=pins, base=base)
        if state != "downloading":
            return state, detail
        time.sleep(0.05)
    raise AssertionError("download never finished")


def test_config_wins_over_env():
    assert ms.enabled(False, {"PDF_MCP_TABLE_MODEL": "1"}) is False
    assert ms.enabled(True, {}) is True


def test_env_fallback():
    assert ms.enabled(None, {"PDF_MCP_TABLE_MODEL": "1"}) is True
    assert ms.enabled(None, {}) is False


def test_config_property(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text("[tables]\nlayout_model = true\n")
    assert PDFConfig(config_path=cfg).table_layout_model is True
    assert PDFConfig(config_path=tmp_path / "none.toml").table_layout_model is None


def test_malformed_config_raises(tmp_path):
    cfg = tmp_path / "config.toml"
    cfg.write_text('[tables]\nlayout_model = "yes"\n')
    with pytest.raises(ValueError, match="layout_model"):
        PDFConfig(config_path=cfg).table_layout_model


def test_ensure_returns_downloading_immediately(server, tmp_path):
    server.routes["/t1/heron.onnx"] = 2.0
    server.routes["/t1/tatr_structure.onnx"] = 2.0
    t = time.time()
    state, reason = ms.ensure(cache_dir=tmp_path, pins=_pins(), base=server.base)
    assert state == "downloading"
    assert time.time() - t < 0.5
    assert "pdf-mcp-warm --table-models" in reason


def test_ready_after_download(server, tmp_path):
    _serve(server)
    state, models_dir = _wait_ready(tmp_path, _pins(), server.base)
    assert state == "ready"
    root = Path(models_dir)
    assert root == tmp_path / "models" / "t1"
    assert (root / "heron.onnx").read_bytes() == HERON
    assert not list(root.parent.rglob("*.part"))


def test_hash_mismatch_no_retry(server, tmp_path):
    _serve(server, heron=b"x" * len(HERON))
    state, reason = _wait_ready(tmp_path, _pins(), server.base)
    assert state == "unavailable"
    assert "restart" in reason
    before = server.hits.get("/t1/heron.onnx", 0)
    state, _ = ms.ensure(cache_dir=tmp_path, pins=_pins(), base=server.base)
    assert state == "unavailable"
    assert server.hits.get("/t1/heron.onnx", 0) == before


def test_offline_retries_next_call(tmp_path):
    dead = "http://127.0.0.1:9"  # discard port: connection refused
    state, reason = _wait_ready(tmp_path, _pins(), dead)
    assert state == "unavailable"
    assert "restart" not in reason
    state, _ = ms.ensure(cache_dir=tmp_path, pins=_pins(), base=dead)
    assert state == "downloading"  # a new attempt started


def test_timeout_is_retryable(server, tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "TIMEOUT_SECONDS", 0.2)
    server.routes["/t1/heron.onnx"] = 1.0
    state, reason = _wait_ready(tmp_path, _pins(), server.base)
    assert state == "unavailable"
    assert "restart" not in reason


def test_concurrent_ensure_single_download(server, tmp_path):
    _serve(server)
    threads = [
        threading.Thread(
            target=ms.ensure,
            kwargs={"cache_dir": tmp_path, "pins": _pins(), "base": server.base},
        )
        for _ in range(8)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert _wait_ready(tmp_path, _pins(), server.base)[0] == "ready"
    assert server.hits["/t1/heron.onnx"] == 1
    assert server.hits["/t1/tatr_structure.onnx"] == 1


def test_partial_file_ignored_and_replaced(server, tmp_path):
    root = tmp_path / "models" / "t1"
    root.mkdir(parents=True)
    (root / "heron.onnx.part").write_bytes(b"half")
    _serve(server)
    assert _wait_ready(tmp_path, _pins(), server.base)[0] == "ready"
    assert (root / "heron.onnx").read_bytes() == HERON
    assert not (root / "heron.onnx.part").exists()


def test_tampered_file_not_loaded(server, tmp_path):
    _serve(server)
    assert _wait_ready(tmp_path, _pins(), server.base)[0] == "ready"
    ms._reset_for_tests()  # a new server process: no verified-file memo
    (tmp_path / "models" / "t1" / "heron.onnx").write_bytes(b"tampered")
    state, _ = ms.ensure(cache_dir=tmp_path, pins=_pins(), base=server.base)
    assert state != "ready"
    assert _wait_ready(tmp_path, _pins(), server.base)[0] == "ready"
    assert (tmp_path / "models" / "t1" / "heron.onnx").read_bytes() == HERON


def test_extra_missing_unavailable(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_runtime_available", lambda: False)
    state, reason = ms.ensure(cache_dir=tmp_path, pins=_pins())
    assert state == "unavailable"
    assert "pdf-mcp[tables]" in reason


def test_model_id_stable():
    assert ms.model_id(_pins()) == ms.model_id(_pins())
    assert ms.model_id() == "f1c6967516e1"  # the shipped pins


def test_shipped_pins_match_the_accepted_export():
    pins = ms.load_pins()
    assert pins["assets"]["heron"]["size"] == 171726783
    assert pins["assets"]["heron"]["sha256"] == (
        "3371891d9f51dc9064edaf5fb1670af43729c01006b7fdff6e0df41e66e40051"
    )
    assert pins["assets"]["tatr_structure"]["size"] == 115802902
    assert pins["assets"]["tatr_structure"]["sha256"] == (
        "eb3f73bcb70e0ea12984ab556be7c1c24a73f7b7e062aca70f25b67bf0031692"
    )


def _place(root: Path, heron: bytes = HERON, tatr: bytes = TATR) -> None:
    (root / "models" / "t1").mkdir(parents=True)
    (root / "models" / "t1" / "heron.onnx").write_bytes(heron)
    (root / "models" / "t1" / "tatr_structure.onnx").write_bytes(tatr)


def test_status_off_when_disabled(tmp_path):
    s = ms.status(False, cache_dir=tmp_path, pins=_pins())
    assert s == {
        "enabled": False,
        "status": "off",
        "model_id": ms.model_id(_pins()),
    }


def test_status_never_downloads(server, tmp_path):
    _serve(server)
    s = ms.status(True, cache_dir=tmp_path, pins=_pins())
    assert s["status"] == "not_downloaded"
    assert "pdf-mcp-warm --table-models" in s["reason"]
    time.sleep(0.2)
    assert server.hits == {}
    assert not (tmp_path / "models").exists()


def test_status_downloaded_without_hashing(tmp_path, monkeypatch):
    _place(tmp_path)
    monkeypatch.setattr(ms, "_sha256", lambda p: pytest.fail("status hashed"))
    s = ms.status(True, cache_dir=tmp_path, pins=_pins())
    assert s["status"] == "downloaded"
    assert "reason" not in s


def test_status_wrong_size_is_not_downloaded(tmp_path):
    _place(tmp_path, heron=b"short")
    assert ms.status(True, cache_dir=tmp_path, pins=_pins())["status"] == (
        "not_downloaded"
    )


def test_status_downloading(server, tmp_path):
    server.routes["/t1/heron.onnx"] = 2.0
    server.routes["/t1/tatr_structure.onnx"] = 2.0
    ms.ensure(cache_dir=tmp_path, pins=_pins(), base=server.base)
    assert ms.status(True, cache_dir=tmp_path, pins=_pins())["status"] == (
        "downloading"
    )


def test_status_failed_check(server, tmp_path):
    _serve(server, heron=b"x" * len(HERON))
    _wait_ready(tmp_path, _pins(), server.base)
    s = ms.status(True, cache_dir=tmp_path, pins=_pins())
    assert s["status"] == "failed"
    assert "restart" in s["reason"]


def test_status_reports_last_error_without_consuming_it(tmp_path):
    dead = "http://127.0.0.1:9"
    _wait_ready(tmp_path, _pins(), dead)  # consumes the first error
    ms.ensure(cache_dir=tmp_path, pins=_pins(), base=dead)
    deadline = time.time() + 10
    while ms._thread is not None and ms._thread.is_alive():
        assert time.time() < deadline
        time.sleep(0.05)
    first = ms.status(True, cache_dir=tmp_path, pins=_pins())
    assert first["status"] == "not_downloaded"
    assert "failed" in first["reason"]
    state, reason = ms.ensure(cache_dir=tmp_path, pins=_pins(), base=dead)
    assert state == "unavailable" and "failed" in reason  # still reported


def test_status_missing_extra(tmp_path, monkeypatch):
    monkeypatch.setattr(ms, "_runtime_available", lambda: False)
    s = ms.status(True, cache_dir=tmp_path, pins=_pins())
    assert s["status"] == "missing_extra"
    assert "pdf-mcp[tables]" in s["reason"]
