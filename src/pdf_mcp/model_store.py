"""Opt-in table add-on: fetch the pinned ONNX table models on first use.

Off unless ``[tables] layout_model = true`` or ``PDF_MCP_TABLE_MODEL=1``;
the config value always wins. The two models (Heron layout, Apache-2.0;
TATR structure v1.1-all, MIT; see THIRD_PARTY_NOTICES.md) come from a
jztan/pdf-mcp-table-models release, ~290 MB in all, so a tool call never
waits for them: the first call starts a background download and reports
"downloading". A file is used only after its size and SHA-256 match the
pin shipped in this package; a file that fails the check on disk is
fetched again.

Retry rule (same as portable_tesseract): a download that does not match its
pin is not retried until the server restarts; any other failure (offline,
timeout) is reported once and retried on the next call.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable, Mapping

logger = logging.getLogger(__name__)

ENV_VAR = "PDF_MCP_TABLE_MODEL"
PINS_PATH = Path(__file__).with_name("table_model_pins.json")
DOWNLOAD_BASE = "https://github.com/jztan/pdf-mcp-table-models/releases/download"
TIMEOUT_SECONDS = 60.0
PREFETCH_HINT = (
    "downloading the table models (~290 MB) in the background; run "
    "`pdf-mcp-warm --table-models` to fetch them ahead of time"
)
EXTRA_HINT = "the table add-on needs onnxruntime: install pdf-mcp[tables]"

_TRUTHY = frozenset({"1", "true", "yes", "on"})

_cache_dir: Path | None = None
_lock = threading.Lock()
_thread: threading.Thread | None = None
#: Set after a pin mismatch: no retry until the server restarts.
_failed: str | None = None
#: Set after any other failure; reported once, then the next call retries.
_last_error: str | None = None
#: Files already hashed in this process, keyed by (path, size, mtime_ns).
_verified: set[tuple[str, int, int]] = set()


class IntegrityError(Exception):
    """The download is not the pinned file."""


def configure(cache_dir: Path) -> None:
    """Called once by the server with its cache directory."""
    global _cache_dir  # noqa: PLW0603
    _cache_dir = Path(cache_dir)


def enabled(
    config_value: bool | None, environ: Mapping[str, str] | None = None
) -> bool:
    if config_value is not None:
        return config_value
    env = os.environ if environ is None else environ
    return env.get(ENV_VAR, "").strip().lower() in _TRUTHY


def load_pins(path: Path = PINS_PATH) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def model_id(pins: dict[str, Any] | None = None) -> str:
    """Short identity of the pinned model pair; keys the layout-table cache."""
    pins = load_pins() if pins is None else pins
    digest = hashlib.sha256()
    for name in sorted(pins["assets"]):
        digest.update(f"{name}:{pins['assets'][name]['sha256']};".encode())
    return digest.hexdigest()[:12]


def models_dir(cache_dir: Path, tag: str) -> Path:
    return Path(cache_dir) / "models" / tag


def _runtime_available() -> bool:
    try:
        import numpy  # noqa: F401
        import onnxruntime  # type: ignore[import-untyped]  # noqa: F401
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_ok(path: Path, asset: dict[str, Any]) -> bool:
    try:
        st = path.stat()
    except OSError:
        return False
    if st.st_size != asset["size"]:
        return False
    key = (str(path), st.st_size, st.st_mtime_ns)
    if key in _verified:
        return True
    if _sha256(path) != asset["sha256"]:
        return False
    _verified.add(key)
    return True


def installed(cache_dir: Path, pins: dict[str, Any]) -> str | None:
    """The models directory when every pinned file is present and verified."""
    root = models_dir(cache_dir, pins["tag"])
    for asset in pins["assets"].values():
        if not _file_ok(root / asset["file"], asset):
            return None
    return str(root)


def download(
    url: str,
    dest: Path,
    *,
    expected_sha: str,
    max_bytes: int,
    timeout: float,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> None:
    """Stream url to dest.part, hashing as it goes; rename only on a match."""
    part = dest.with_name(dest.name + ".part")
    digest = hashlib.sha256()
    total = 0
    try:
        with opener(url, timeout=timeout) as resp, open(part, "wb") as out:
            while chunk := resp.read(1 << 16):
                total += len(chunk)
                if total > max_bytes:
                    raise IntegrityError(
                        f"download is larger than the pinned {max_bytes} bytes"
                    )
                digest.update(chunk)
                out.write(chunk)
        if digest.hexdigest() != expected_sha:
            raise IntegrityError(
                f"sha256 {digest.hexdigest()} does not match the pinned "
                f"{expected_sha}"
            )
        os.replace(part, dest)
    finally:
        if part.exists():
            part.unlink()


def _worker(cache_dir: Path, pins: dict[str, Any], base: str) -> None:
    global _failed, _last_error  # noqa: PLW0603
    root = models_dir(cache_dir, pins["tag"])
    try:
        root.mkdir(parents=True, exist_ok=True)
        for asset in pins["assets"].values():
            dest = root / asset["file"]
            if _file_ok(dest, asset):
                continue
            download(
                f"{base}/{pins['tag']}/{asset['file']}",
                dest,
                expected_sha=asset["sha256"],
                max_bytes=int(asset["size"] * 1.1) + 1024,
                timeout=TIMEOUT_SECONDS,
            )
        _last_error = None
    except IntegrityError as exc:
        _failed = str(exc)
        logger.warning("table models rejected: %s", exc)
    except Exception as exc:  # noqa: BLE001 - offline etc.: retry next call
        _last_error = str(exc) or type(exc).__name__
        logger.info("table model download failed: %s", exc)


def ensure(
    *,
    cache_dir: Path | None = None,
    pins: dict[str, Any] | None = None,
    base: str = DOWNLOAD_BASE,
) -> tuple[str, str | None]:
    """("ready", models_dir) | ("downloading", reason) | ("unavailable", reason).

    Never blocks on the network.
    """
    global _thread, _last_error  # noqa: PLW0603
    if not _runtime_available():
        return "unavailable", EXTRA_HINT
    cache_dir = _cache_dir if cache_dir is None else cache_dir
    if cache_dir is None:
        return "unavailable", "no cache directory configured"
    if pins is None:
        try:
            pins = load_pins()
        except (OSError, ValueError) as exc:
            return "unavailable", f"no table model pins shipped: {exc}"
    with _lock:
        if _thread is not None and _thread.is_alive():
            return "downloading", PREFETCH_HINT
        ready = installed(cache_dir, pins)
        if ready:
            return "ready", ready
        if _failed:
            return "unavailable", (
                f"the downloaded table models failed their check ({_failed}); "
                "not retried until the server restarts"
            )
        if _last_error is not None:
            reason, _last_error = _last_error, None
            return "unavailable", (
                f"the table model download failed ({reason}); "
                "it is retried on the next call"
            )
        _thread = threading.Thread(
            target=_worker,
            args=(cache_dir, pins, base),
            name="pdf-mcp-table-model-download",
            daemon=True,
        )
        _thread.start()
    return "downloading", PREFETCH_HINT


def status(
    enabled: bool,
    *,
    cache_dir: Path | None = None,
    pins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read-only add-on state for server_info: never downloads, never hashes.

    status is off | missing_extra | not_downloaded | downloading |
    downloaded | failed. "downloaded" means every pinned file is present at
    its pinned size; the sha256 check still runs on first use.
    """
    pins = load_pins() if pins is None else pins
    out: dict[str, Any] = {"enabled": enabled, "model_id": model_id(pins)}

    def done(state: str, reason: str | None = None) -> dict[str, Any]:
        out["status"] = state
        if reason:
            out["reason"] = reason
        return out

    if not enabled:
        return done("off")
    if not _runtime_available():
        return done("missing_extra", EXTRA_HINT)
    if _thread is not None and _thread.is_alive():
        return done("downloading", PREFETCH_HINT)
    if _failed:
        return done(
            "failed",
            f"the downloaded table models failed their check ({_failed}); "
            "not retried until the server restarts",
        )
    cache_dir = _cache_dir if cache_dir is None else cache_dir
    if cache_dir is not None:
        root = models_dir(cache_dir, pins["tag"])
        sizes_ok = True
        for asset in pins["assets"].values():
            try:
                sizes_ok &= (root / asset["file"]).stat().st_size == asset["size"]
            except OSError:
                sizes_ok = False
        if sizes_ok:
            return done("downloaded")
    if _last_error is not None:
        return done(
            "not_downloaded",
            f"the last table model download failed ({_last_error}); "
            "it is retried on the next call",
        )
    return done(
        "not_downloaded",
        "the models (about 290 MB) download on the first call that needs "
        "them; run pdf-mcp-warm --table-models to fetch them ahead of time",
    )


def _reset_for_tests() -> None:
    global _thread, _failed, _last_error  # noqa: PLW0603
    if _thread is not None:
        _thread.join(timeout=5)
    _thread = None
    _failed = None
    _last_error = None
    _verified.clear()
