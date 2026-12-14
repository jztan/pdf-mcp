"""Drop folder for remote callers (issue #111).

A caller on another machine (a cloud session driving this server) cannot
pass a file that exists only on its side. server_info names a folder on
this machine to copy it into, and the not-found hint names it too.
"""

from pathlib import Path

import pytest

from pdf_mcp._core import resolve_inbox
from pdf_mcp.config import PDFConfig


def _config(tmp_path: Path, text: str) -> PDFConfig:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return PDFConfig(path)


def test_default_inbox():
    assert resolve_inbox({}, None) == Path.home() / "pdf-mcp-inbox"


def test_config_inbox_expands_user():
    assert resolve_inbox({}, "~/x") == Path.home() / "x"


def test_env_wins(tmp_path):
    assert resolve_inbox({"PDF_MCP_INBOX": str(tmp_path)}, "~/x") == tmp_path


def test_empty_env_is_unset():
    assert resolve_inbox({"PDF_MCP_INBOX": " "}, None) == (
        Path.home() / "pdf-mcp-inbox"
    )


def test_config_inbox_must_be_a_string(tmp_path):
    with pytest.raises(ValueError, match=r"\[paths\] inbox"):
        _config(tmp_path, "[paths]\ninbox = 3\n").inbox


def test_config_inbox_absent_is_none(tmp_path):
    assert _config(tmp_path, "").inbox is None


def test_config_inbox_read(tmp_path):
    assert _config(tmp_path, '[paths]\ninbox = "~/drop"\n').inbox == "~/drop"
