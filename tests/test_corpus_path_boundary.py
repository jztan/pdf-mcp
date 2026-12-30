"""[paths] rules at the corpus tools: a folder walk must not name PDFs the
rules deny, nor tell a caller what exists outside the allow list."""

import json
from pathlib import Path

import pymupdf
import pytest

from pdf_mcp import _core, corpus
from pdf_mcp.config import PDFConfig
from pdf_mcp.server import (
    pdf_corpus_overview,
    pdf_corpus_search,
    pdf_corpus_warm,
)


def _pdf(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    doc.new_page().insert_text((50, 50), "quarterly revenue report")
    doc.save(str(path))
    doc.close()


@pytest.fixture
def tree(tmp_path):
    root = tmp_path.resolve()
    _pdf(root / "allowed" / "public.pdf")
    _pdf(root / "secret" / "hr" / "Smith_letter.pdf")
    (root / "secret" / "bare").mkdir()
    return root


@pytest.fixture
def set_rules(monkeypatch, isolated_server):
    def _set(**rules: list[str]) -> None:
        config = PDFConfig.__new__(PDFConfig)
        config._data = {"paths": rules}
        config._remote_backend_disabled = False
        monkeypatch.setattr(_core, "pdf_config", config)

    return _set


def _call(tool, paths, **kwargs):
    if tool is pdf_corpus_search:
        kwargs.update(query="revenue", mode="keyword")
    return tool(paths=paths, **kwargs)


TOOLS = [pdf_corpus_overview, pdf_corpus_warm, pdf_corpus_search]


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: t.__name__)
class TestEveryCorpusTool:
    def test_folder_outside_allow_list_is_refused(self, tool, tree, set_rules):
        set_rules(allow=[str(tree / "allowed" / "*")])
        res = _call(tool, str(tree / "secret"), recursive=True)
        assert "not in allowed list" in res["error"]
        assert str(tree / "allowed") in res["hint"]
        assert "Smith" not in json.dumps(res)
        assert "hr" not in json.dumps(res.get("skipped", []))

    def test_allowed_folder_still_works(self, tool, tree, set_rules):
        set_rules(allow=[str(tree / "allowed" / "*")])
        res = _call(tool, str(tree / "allowed"))
        assert "error" not in res
        assert res["corpus_size"] == 1
        assert res["skipped"] == []
        assert res["warm_complete"] is True

    def test_denied_file_in_allowed_folder_is_not_named(self, tool, tree, set_rules):
        folder = tree / "allowed"
        _pdf(folder / "payroll_a.pdf")
        _pdf(folder / "payroll_b.pdf")
        set_rules(allow=[str(folder / "*")], deny=[str(folder / "payroll*")])
        res = _call(tool, str(folder))
        assert res["corpus_size"] == 1
        assert "payroll" not in json.dumps(res)
        assert [s["path"] for s in res["skipped"]] == [str(folder)]
        assert "2 PDF" in res["skipped"][0]["reason"]
        assert res["warm_complete"] is False


class TestFolderCheck:
    def test_existing_empty_and_missing_folders_read_the_same(self, tree, set_rules):
        set_rules(allow=[str(tree / "allowed" / "*")])
        shapes = set()
        for name in ("secret", "secret/bare", "missing"):
            path = str(tree / name)
            res = pdf_corpus_overview(paths=path)
            shapes.add(json.dumps(res).replace(json.dumps(path)[1:-1], "P"))
        assert len(shapes) == 1

    def test_refused_folder_is_not_walked(self, tree, set_rules, monkeypatch):
        set_rules(allow=[str(tree / "allowed" / "*")])

        def boom(*_a, **_k):
            raise AssertionError("walked a folder outside the allow list")

        monkeypatch.setattr(Path, "rglob", boom)
        monkeypatch.setattr(Path, "iterdir", boom)
        for recursive in (False, True):
            res = pdf_corpus_overview(paths=str(tree / "secret"), recursive=recursive)
            assert "not in allowed list" in res["error"]

    def test_parent_of_allowed_folder_is_refused(self, tree, set_rules):
        set_rules(allow=[str(tree / "allowed" / "*")])
        res = pdf_corpus_overview(paths=str(tree), recursive=True)
        assert "not in allowed list" in res["error"]

    def test_sibling_sharing_a_name_prefix_is_refused(self, tree, set_rules):
        _pdf(tree / "allowed-old" / "x.pdf")
        set_rules(allow=[str(tree / "allowed" / "*")])
        res = pdf_corpus_overview(paths=str(tree / "allowed-old"))
        assert "not in allowed list" in res["error"]

    def test_dotdot_out_of_allowed_folder_is_refused(self, tree, set_rules):
        set_rules(allow=[str(tree / "allowed" / "*")])
        res = pdf_corpus_overview(paths=str(tree / "allowed" / ".." / "secret"))
        assert "not in allowed list" in res["error"]

    def test_glob_in_the_middle_hides_denied_siblings(self, tree, set_rules):
        """/data/*/pub/* roots at /data, so the folder check lets the call
        through; the walk still must not name what the rule denies."""
        _pdf(tree / "team" / "pub" / "ok.pdf")
        set_rules(allow=[str(tree / "*" / "pub" / "*")])
        res = pdf_corpus_overview(paths=str(tree), recursive=True)
        assert [Path(d["path"]).name for d in res["docs"]] == ["ok.pdf"]
        assert "Smith" not in json.dumps(res)
        assert "public.pdf" not in json.dumps(res)

    def test_pattern_with_no_literal_prefix_keeps_working(self, tree, set_rules):
        set_rules(allow=["*allowed*"])
        res = pdf_corpus_overview(paths=str(tree / "allowed"))
        assert "error" not in res
        assert res["corpus_size"] == 1

    def test_no_allow_list_leaves_folders_open(self, tree, set_rules):
        set_rules()
        res = pdf_corpus_overview(paths=str(tree / "secret"), recursive=True)
        assert res["corpus_size"] == 1


class TestExplicitList:
    def test_denied_path_the_caller_passed_is_still_reported(self, tree):
        def deny(path: str) -> None:
            raise ValueError("path denied by config")

        entry = str(tree / "allowed" / "public.pdf")
        res = corpus.resolve_corpus([entry], check_path=deny)
        assert res["skipped"] == [{"path": entry, "reason": "path denied by config"}]


def test_symlink_to_a_denied_file_does_not_name_its_target(tree, set_rules):
    link = tree / "allowed" / "link.pdf"
    try:
        link.symlink_to(tree / "secret" / "hr" / "Smith_letter.pdf")
    except OSError:
        pytest.skip("symlinks need extra rights on this Windows runner")
    set_rules(allow=[str(tree / "allowed" / "*")])
    res = pdf_corpus_overview(paths=str(tree / "allowed"))
    assert res["corpus_size"] == 1
    assert "Smith" not in json.dumps(res)
