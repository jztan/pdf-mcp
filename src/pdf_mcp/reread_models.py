"""The two text-reading models of the scanned-table re-read (issue #117).

Pinned and fetched like the table models (model_store), in their own
directory and on their own switch: ``[tables] reread = true`` or
``PDF_MCP_TABLE_REREAD=1``, and only with the table add-on on.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any, Mapping

from . import model_store

logger = logging.getLogger(__name__)

ENV_VAR = "PDF_MCP_TABLE_REREAD"
PINS_PATH = Path(__file__).with_name("reread_model_pins.json")
#: Bump when the re-read's output for the same page and models changes.
REREAD_VERSION = 1
HINT = "the re-read models (about 28 MB) are downloading; they are used once ready"

_lock = threading.Lock()
_thread: threading.Thread | None = None
_failed: str | None = None
_last_error: str | None = None


def enabled(
    config_value: bool | None, environ: Mapping[str, str] | None = None
) -> bool:
    if config_value is not None:
        return config_value
    env = os.environ if environ is None else environ
    return env.get(ENV_VAR, "").strip().lower() in model_store._TRUTHY


def load_pins(path: Path = PINS_PATH) -> dict[str, Any]:
    return model_store.load_pins(path)


def cache_key(layout_model_id: str, pins: dict[str, Any] | None = None) -> str:
    """Identity of everything a cached re-read depends on."""
    own = model_store.model_id(load_pins() if pins is None else pins)
    return f"{layout_model_id}:{own}:{REREAD_VERSION}"


def _worker(cache_dir: Path, pins: dict[str, Any], base: str) -> None:
    global _failed, _last_error  # noqa: PLW0603
    root = model_store.models_dir(cache_dir, pins["tag"])
    try:
        root.mkdir(parents=True, exist_ok=True)
        for asset in pins["assets"].values():
            dest = root / asset["file"]
            if model_store._file_ok(dest, asset):
                continue
            model_store.download(
                f"{base}/{pins['tag']}/{asset['file']}",
                dest,
                expected_sha=asset["sha256"],
                max_bytes=int(asset["size"] * 1.1) + 1024,
                timeout=model_store.TIMEOUT_SECONDS,
            )
        _last_error = None
    except model_store.IntegrityError as exc:
        _failed = str(exc)
        logger.warning("re-read models rejected: %s", exc)
    except Exception as exc:  # noqa: BLE001 - offline etc.: retry next call
        _last_error = str(exc) or type(exc).__name__
        logger.info("re-read model download failed: %s", exc)


def ensure(
    *,
    cache_dir: Path | None = None,
    pins: dict[str, Any] | None = None,
    base: str = model_store.DOWNLOAD_BASE,
) -> tuple[str, str | None]:
    """("ready", models_dir) | ("downloading", reason) | ("unavailable", reason).

    Never blocks on the network.
    """
    global _thread, _last_error  # noqa: PLW0603
    cache_dir = model_store._cache_dir if cache_dir is None else cache_dir
    if cache_dir is None:
        return "unavailable", "no cache directory configured"
    pins = load_pins() if pins is None else pins
    with _lock:
        if _thread is not None and _thread.is_alive():
            return "downloading", HINT
        ready = model_store.installed(cache_dir, pins)
        if ready:
            return "ready", ready
        if _failed:
            return "unavailable", (
                f"the downloaded re-read models failed their check ({_failed}); "
                "not retried until the server restarts"
            )
        if _last_error is not None:
            reason, _last_error = _last_error, None
            return "unavailable", (
                f"the re-read model download failed ({reason}); "
                "it is retried on the next call"
            )
        _thread = threading.Thread(
            target=_worker,
            args=(cache_dir, pins, base),
            name="pdf-mcp-reread-model-download",
            daemon=True,
        )
        _thread.start()
    return "downloading", HINT


def status(enabled: bool, *, cache_dir: Path | None = None) -> dict[str, Any]:
    """Read-only state for server_info: never downloads, never hashes.

    status is off | downloading | downloaded | failed | not_downloaded.
    """
    if not enabled:
        return {"enabled": False, "status": "off"}
    if _thread is not None and _thread.is_alive():
        return {"enabled": True, "status": "downloading"}
    if _failed:
        return {"enabled": True, "status": "failed", "reason": _failed}
    cache_dir = model_store._cache_dir if cache_dir is None else cache_dir
    pins = load_pins()
    if cache_dir is not None:
        root = model_store.models_dir(cache_dir, pins["tag"])
        try:
            if all(
                (root / a["file"]).stat().st_size == a["size"]
                for a in pins["assets"].values()
            ):
                return {"enabled": True, "status": "downloaded"}
        except OSError:
            pass
    out: dict[str, Any] = {"enabled": True, "status": "not_downloaded"}
    if _last_error is not None:
        out["reason"] = f"the last download failed ({_last_error})"
    return out


def _reset_for_tests() -> None:
    global _thread, _failed, _last_error  # noqa: PLW0603
    if _thread is not None:
        _thread.join(timeout=5)
    _thread = None
    _failed = None
    _last_error = None
