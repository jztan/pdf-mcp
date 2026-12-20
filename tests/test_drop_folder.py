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


# ---- drop_folder(), server_info, the not-found hint ------------------------

PLAIN_HINT = "Check the path and that the file exists."


@pytest.fixture
def inbox(tmp_path, monkeypatch):
    from pdf_mcp import _core

    folder = tmp_path / "in box é"  # spaces and non-ASCII, as in real homes
    monkeypatch.setattr(_core, "_INBOX", folder)
    monkeypatch.setattr(_core, "_INBOX_ENABLED", True)
    monkeypatch.setattr(_core, "_INBOX_SOURCE", None)  # the default inbox
    monkeypatch.setattr(_core, "pdf_config", _config(tmp_path, ""))
    return folder


def _use_config(monkeypatch, tmp_path, text):
    from pdf_mcp import _core

    monkeypatch.setattr(_core, "pdf_config", _config(tmp_path, text))


def _missing(tmp_path):
    from pdf_mcp.server import pdf_info

    docs = tmp_path / "docs"
    return pdf_info(str(docs / "missing.pdf"))


def test_server_info_reports_inbox_without_creating_it(inbox):
    from pdf_mcp.server import server_info

    d = server_info()["documents"]
    assert d["inbox"] == str(inbox)
    assert not inbox.exists()
    assert d["roots"] == [] and d["access_mode"] == "unrestricted"


def test_not_found_creates_inbox_and_names_it(inbox, tmp_path):
    r = _missing(tmp_path)
    assert r["error"].startswith("PDF file not found")
    assert str(inbox) in r["hint"]
    assert "unique file name" in r["hint"]
    assert r["hint"].startswith(PLAIN_HINT)
    assert inbox.is_dir()


def test_deleted_inbox_is_recreated_on_next_not_found(inbox, tmp_path):
    _missing(tmp_path)
    inbox.rmdir()
    _missing(tmp_path)
    assert inbox.is_dir()


def test_allowlist_refusing_inbox_gives_null_and_plain_hint(
    inbox, tmp_path, monkeypatch
):
    from pdf_mcp.server import server_info

    _use_config(
        monkeypatch, tmp_path, f'[paths]\nallow = ["{tmp_path.as_posix()}/docs/**"]\n'
    )
    assert server_info()["documents"]["inbox"] is None
    assert _missing(tmp_path)["hint"] == PLAIN_HINT
    assert not inbox.exists()


def test_deny_covering_inbox_gives_null(inbox, tmp_path, monkeypatch):
    from pdf_mcp.server import server_info

    _use_config(monkeypatch, tmp_path, f'[paths]\ndeny = ["{inbox.as_posix()}/**"]\n')
    assert server_info()["documents"]["inbox"] is None


def test_allowlist_permitting_inbox_advertises_it(inbox, tmp_path, monkeypatch):
    from pdf_mcp.server import server_info

    _use_config(
        monkeypatch, tmp_path, f'[paths]\nallow = ["{tmp_path.as_posix()}/**"]\n'
    )
    assert server_info()["documents"]["inbox"] == str(inbox)


def test_inbox_path_is_a_file_keeps_plain_hint(inbox, tmp_path):
    inbox.write_text("not a folder", encoding="utf-8")
    assert _missing(tmp_path)["hint"] == PLAIN_HINT


def test_http_transport_turns_inbox_off(inbox, tmp_path, monkeypatch):
    from pdf_mcp import _core
    from pdf_mcp.server import server_info

    monkeypatch.setattr(_core, "_INBOX_ENABLED", False)
    assert server_info()["documents"]["inbox"] is None
    hint = _missing(tmp_path)["hint"]
    assert hint.startswith(PLAIN_HINT)
    assert "Paths resolve on the server" in hint
    assert "https:// URL" in hint
    assert str(inbox) not in hint and not inbox.exists()


def test_http_hint_names_the_allowed_folders(inbox, tmp_path, monkeypatch):
    """Over HTTP the caller cannot see the server's disk: name where to look."""
    from pdf_mcp import _core

    docs = tmp_path / "docs"
    docs.mkdir()
    _use_config(monkeypatch, tmp_path, f'[paths]\nallow = ["{docs.as_posix()}/**"]\n')
    monkeypatch.setattr(_core, "_INBOX_ENABLED", False)
    hint = _missing(tmp_path)["hint"]
    assert f"pass a path under {docs.resolve()}," in hint
    assert "https:// URL" in hint


def test_http_hint_caps_the_folder_list(inbox, tmp_path, monkeypatch):
    from pdf_mcp import _core

    dirs = [tmp_path / f"d{i}" for i in range(7)]
    for d in dirs:
        d.mkdir()
    allow = ", ".join(f'"{d.as_posix()}/**"' for d in dirs + [tmp_path / "docs"])
    (tmp_path / "docs").mkdir()
    _use_config(monkeypatch, tmp_path, f"[paths]\nallow = [{allow}]\n")
    monkeypatch.setattr(_core, "_INBOX_ENABLED", False)
    hint = _missing(tmp_path)["hint"]
    assert "and 3 more (see server_info)" in hint


def test_blocked_configured_inbox_warns(inbox, tmp_path, monkeypatch, caplog):
    from pdf_mcp import _core

    _use_config(
        monkeypatch,
        tmp_path,
        f'[paths]\ninbox = "{inbox.as_posix()}"\n'
        f'allow = ["{tmp_path.as_posix()}/docs/**"]\n',
    )
    monkeypatch.setattr(_core, "_INBOX_SOURCE", "[paths] inbox")
    with caplog.at_level("WARNING", logger="pdf_mcp._core"):
        _core._warn_if_inbox_blocked()
    assert str(inbox) in caplog.text
    assert "[paths] inbox" in caplog.text


def test_default_inbox_blocked_does_not_warn(inbox, tmp_path, monkeypatch, caplog):
    from pdf_mcp import _core

    _use_config(
        monkeypatch, tmp_path, f'[paths]\nallow = ["{tmp_path.as_posix()}/docs/**"]\n'
    )
    with caplog.at_level("WARNING", logger="pdf_mcp._core"):
        _core._warn_if_inbox_blocked()
    assert caplog.text == ""


def test_main_http_turns_inbox_off_even_with_allow_any_path(inbox, monkeypatch):
    """An HTTP caller cannot copy a file onto the server host, so the inbox
    is off however the HTTP server was allowed to start."""
    from pdf_mcp import _core, server

    monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
    monkeypatch.setenv("PDF_MCP_ALLOW_ANY_PATH", "1")
    monkeypatch.setattr(server.mcp, "run", lambda **kw: None)
    monkeypatch.setattr(server.mcp, "auth", None, raising=False)
    server.main_http()
    assert _core.drop_folder() is None
    assert server.server_info()["documents"]["inbox"] is None


# ---- follow-ups: leaks, odd inbox values, warning source -------------------


def test_main_http_without_a_fixture(monkeypatch):
    """Runs main_http the way test_server.py does, with no inbox fixture."""
    from pdf_mcp import server

    monkeypatch.setenv("PDF_MCP_AUTH_TOKEN", "s3cret")
    monkeypatch.setenv("PDF_MCP_ALLOW_ANY_PATH", "1")
    monkeypatch.setattr(server.mcp, "run", lambda **kw: None)
    monkeypatch.setattr(server.mcp, "auth", None, raising=False)
    server.main_http()


def test_inbox_switch_does_not_leak_out_of_a_main_http_test():
    """Must run right after the test above: main_http turned the inbox off
    for that test only."""
    from pdf_mcp import _core

    assert _core._INBOX_ENABLED is True


def test_inbox_that_is_a_file_is_not_advertised(inbox):
    from pdf_mcp.server import server_info

    inbox.write_text("not a folder", encoding="utf-8")
    assert server_info()["documents"]["inbox"] is None


def test_relative_inbox_is_not_advertised(inbox, tmp_path, monkeypatch):
    from pdf_mcp import _core
    from pdf_mcp.server import server_info

    monkeypatch.setattr(_core, "_INBOX", resolve_inbox({"PDF_MCP_INBOX": "drop"}, None))
    assert server_info()["documents"]["inbox"] is None
    assert _missing(tmp_path)["hint"] == PLAIN_HINT


def test_resolve_inbox_keeps_a_relative_value_relative():
    assert resolve_inbox({"PDF_MCP_INBOX": "drop"}, None) == Path("drop")


def test_path_check_runtime_error_means_no_inbox(inbox, tmp_path, monkeypatch):
    """A symlink loop raises RuntimeError from Path.resolve on 3.11/3.12."""
    from pdf_mcp import _core
    from pdf_mcp.server import server_info

    real_check = _core.pdf_config.check_path

    def loop(path):
        if path.startswith(str(inbox)):
            raise RuntimeError(f"Symlink loop from {path!r}")
        real_check(path)

    monkeypatch.setattr(_core.pdf_config, "check_path", loop)
    assert server_info()["documents"]["inbox"] is None
    assert _missing(tmp_path)["hint"] == PLAIN_HINT


def test_symlink_loop_inbox_is_not_advertised(inbox, tmp_path):
    from pdf_mcp.server import server_info

    try:
        inbox.symlink_to(inbox)
    except OSError:
        pytest.skip("symlinks unavailable")
    assert server_info()["documents"]["inbox"] is None
    assert _missing(tmp_path)["hint"] == PLAIN_HINT


def test_config_inbox_is_stripped(tmp_path):
    assert _config(tmp_path, '[paths]\ninbox = "  ~/drop  "\n').inbox == "~/drop"


def test_blocked_env_inbox_warns_and_names_the_env_var(
    inbox, tmp_path, monkeypatch, caplog
):
    from pdf_mcp import _core

    _use_config(
        monkeypatch, tmp_path, f'[paths]\nallow = ["{tmp_path.as_posix()}/docs/**"]\n'
    )
    monkeypatch.setattr(_core, "_INBOX_SOURCE", "PDF_MCP_INBOX")
    with caplog.at_level("WARNING", logger="pdf_mcp._core"):
        _core._warn_if_inbox_blocked()
    assert "PDF_MCP_INBOX" in caplog.text
    assert "[paths] inbox" not in caplog.text
    assert str(inbox) in caplog.text


def test_relative_configured_inbox_warns(inbox, monkeypatch, caplog):
    from pdf_mcp import _core

    monkeypatch.setattr(_core, "_INBOX", Path("drop"))
    monkeypatch.setattr(_core, "_INBOX_SOURCE", "PDF_MCP_INBOX")
    with caplog.at_level("WARNING", logger="pdf_mcp._core"):
        _core._warn_if_inbox_blocked()
    assert "absolute" in caplog.text


def test_inbox_source():
    from pdf_mcp._core import inbox_source

    assert inbox_source({"PDF_MCP_INBOX": "/x"}, "/y") == "PDF_MCP_INBOX"
    assert inbox_source({"PDF_MCP_INBOX": " "}, "/y") == "[paths] inbox"
    assert inbox_source({}, None) is None
