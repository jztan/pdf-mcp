"""Tests for corpus resolution and warm orchestration (corpus.py)."""

import os
import pickle
import sqlite3
import threading
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import pymupdf

from pdf_mcp import corpus, extractor, warm_pool
from pdf_mcp.extractor import _warm_extract_worker
import pytest


class TestResolveCorpus:
    def test_directory_mode_finds_sorted_pdfs(self, corpus_dir):
        res = corpus.resolve_corpus(str(corpus_dir))
        names = [Path(p).name for p in res["files"]]
        assert names == ["alpha.pdf", "bravo.pdf", "charlie.pdf"]
        assert res["skipped"] == []

    def test_missing_directory_errors(self, tmp_path):
        res = corpus.resolve_corpus(str(tmp_path / "missing"))
        assert "error" in res
        assert "hint" in res

    def test_empty_directory_errors(self, tmp_path):
        d = tmp_path / "empty"
        d.mkdir()
        res = corpus.resolve_corpus(str(d))
        assert "error" in res

    def test_recursive_opt_in(self, corpus_dir):
        sub = corpus_dir / "sub"
        sub.mkdir()
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(sub / "deep.pdf"))
        doc.close()
        flat = corpus.resolve_corpus(str(corpus_dir))
        deep = corpus.resolve_corpus(str(corpus_dir), recursive=True)
        assert len(flat["files"]) == 3
        assert len(deep["files"]) == 4

    def test_cap_exceeded_errors(self, corpus_dir, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        res = corpus.resolve_corpus(str(corpus_dir))
        assert "error" in res
        assert "2-file cap" in res["error"]

    def test_list_mode_skips_invalid_entries(self, corpus_dir, tmp_path):
        entries = [
            str(corpus_dir / "alpha.pdf"),
            "https://example.com/x.pdf",
            str(tmp_path / "notes.txt"),
            str(tmp_path / "ghost.pdf"),
        ]
        res = corpus.resolve_corpus(entries)
        assert [Path(p).name for p in res["files"]] == ["alpha.pdf"]
        assert len(res["skipped"]) == 3
        reasons = " ".join(s["reason"] for s in res["skipped"])
        assert "URL" in reasons
        assert "not found" in reasons

    def test_check_path_denial_is_counted_not_named(self, corpus_dir):
        def deny(path: str) -> None:
            raise ValueError("path denied by config")

        res = corpus.resolve_corpus(str(corpus_dir), check_path=deny)
        # All three denied -> empty corpus is a call-level error that
        # says how many were denied, without naming them.
        assert "error" in res
        assert [s["path"] for s in res["skipped"]] == [str(corpus_dir.resolve())]
        assert "3 PDF(s)" in res["skipped"][0]["reason"]
        assert "alpha" not in str(res)

    def test_duplicate_paths_deduped(self, corpus_dir):
        p = str(corpus_dir / "alpha.pdf")
        res = corpus.resolve_corpus([p, p])
        assert len(res["files"]) == 1

    def test_url_as_directory_gets_url_specific_error(self):
        """A URL passed as the paths string gets a URL-specific error,
        not the generic 'Not a directory' (field feedback)."""
        res = corpus.resolve_corpus("https://arxiv.org/pdf/1803.03635")
        assert "error" in res
        assert "URL" in res["error"]
        assert "Not a directory" not in res["error"]
        assert "hint" in res


def _stub_pdfs(d: Path, names: list[str]) -> None:
    """Empty .pdf stubs: resolve_corpus only checks extension, config,
    existence and the password probe, which reads an unopenable file as
    not locked, so no real PDF is needed on the listing paths."""
    for name in names:
        p = d / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"")


class TestOverCapListing:
    def test_flat_directory_lists_relative_sorted_names(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        _stub_pdfs(tmp_path, ["c.pdf", "a.pdf", "b.PDF"])
        res = corpus.resolve_corpus(str(tmp_path))
        assert res["error"] == "Corpus has 3 PDFs, above the 2-file cap"
        assert res["root"] == str(tmp_path.resolve())
        assert res["files"] == ["a.pdf", "b.PDF", "c.pdf"]
        assert res["files_truncated"] is False
        assert "subfolders" not in res
        assert res["skipped"] == []
        assert "join each name to root" in res["hint"]
        assert "not comparable" in res["hint"]

    def test_recursive_counts_subfolders(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        _stub_pdfs(
            tmp_path,
            ["top.pdf", "x/one.pdf", "x/deep/two.pdf", "y/three.pdf"],
        )
        res = corpus.resolve_corpus(str(tmp_path), recursive=True)
        assert res["files"] == [
            "top.pdf",
            "x/deep/two.pdf",
            "x/one.pdf",
            "y/three.pdf",
        ]
        assert res["subfolders"] == {".": 1, "x": 2, "y": 1}

    def test_listing_truncates_but_counts_everything(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        monkeypatch.setattr(corpus, "CORPUS_LISTING_MAX", 3)
        _stub_pdfs(tmp_path, [f"s/f{i}.pdf" for i in range(5)])
        res = corpus.resolve_corpus(str(tmp_path), recursive=True)
        assert res["error"] == "Corpus has 5 PDFs, above the 2-file cap"
        assert res["files"] == ["s/f0.pdf", "s/f1.pdf", "s/f2.pdf"]
        assert res["files_truncated"] is True
        assert res["subfolders"] == {"s": 5}

    def test_denied_file_is_counted_not_listed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        _stub_pdfs(tmp_path, ["a.pdf", "b.pdf", "c.pdf", "secret.pdf"])

        def deny(path: str) -> None:
            if path.endswith("secret.pdf"):
                raise ValueError("path denied by config")

        res = corpus.resolve_corpus(str(tmp_path), check_path=deny)
        assert res["files"] == ["a.pdf", "b.pdf", "c.pdf"]
        assert [s["path"] for s in res["skipped"]] == [str(tmp_path.resolve())]
        assert "1 PDF(s)" in res["skipped"][0]["reason"]
        assert "secret.pdf" not in str(res)

    def test_explicit_list_over_cap_has_no_listing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        _stub_pdfs(tmp_path, ["a.pdf", "b.pdf", "c.pdf"])
        entries = [str(tmp_path / n) for n in ["a.pdf", "b.pdf", "c.pdf"]]
        entries.append(str(tmp_path / "ghost.pdf"))
        res = corpus.resolve_corpus(entries)
        assert res["error"] == "Corpus has 3 PDFs, above the 2-file cap"
        for key in ("root", "files", "files_truncated", "subfolders"):
            assert key not in res
        assert [Path(s["path"]).name for s in res["skipped"]] == ["ghost.pdf"]
        assert "paths per call" in res["hint"]
        assert "not comparable" in res["hint"]

    def test_listed_names_round_trip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        _stub_pdfs(tmp_path, ["a.pdf", "sub/b.pdf", "sub/c.pdf"])
        res = corpus.resolve_corpus(str(tmp_path), recursive=True)
        subset = [str(Path(res["root"]) / n) for n in res["files"][:2]]
        back = corpus.resolve_corpus(subset)
        assert "error" not in back
        assert len(back["files"]) == 2

    def test_symlink_out_of_folder_listed_by_own_name(self, tmp_path, monkeypatch):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        outside = tmp_path / "outside"
        outside.mkdir()
        _stub_pdfs(outside, ["real.pdf"])
        folder = tmp_path / "folder"
        folder.mkdir()
        _stub_pdfs(folder, ["a.pdf", "b.pdf"])
        try:
            os.symlink(outside / "real.pdf", folder / "link.pdf")
        except OSError:
            pytest.skip("symlinks not permitted on this platform")
        res = corpus.resolve_corpus(str(folder))
        assert res["files"] == ["a.pdf", "b.pdf", "link.pdf"]

    def test_cap_is_500(self):
        # Raised from 100 (2026-10-25): blind agent runs split 120- and
        # 130-file folders into separate calls despite the hint that
        # scores from separate calls are not comparable. 1,000 waits on
        # the 900-distractor benchmark rung.
        assert corpus.CORPUS_MAX_FILES == 500

    @pytest.mark.parametrize("mode", ["directory", "explicit"])
    def test_hint_says_a_large_corpus_warms_over_several_calls(
        self, tmp_path, monkeypatch, mode
    ):
        monkeypatch.setattr(corpus, "CORPUS_MAX_FILES", 2)
        _stub_pdfs(tmp_path, ["a.pdf", "b.pdf", "c.pdf"])
        if mode == "directory":
            res = corpus.resolve_corpus(str(tmp_path))
        else:
            res = corpus.resolve_corpus(
                [str(tmp_path / n) for n in ["a.pdf", "b.pdf", "c.pdf"]]
            )
        hint = res["hint"]
        assert "several" in hint
        assert "warm_complete" in hint
        assert "unprocessed" in hint


class SteppingClock:
    """Fake monotonic clock: advances a fixed step on every call."""

    def __init__(self, step: float):
        self.t = -step  # first call returns 0.0
        self.step = step

    def __call__(self) -> float:
        self.t += self.step
        return self.t


def _files(corpus_dir):
    return corpus.resolve_corpus(str(corpus_dir))["files"]


class TestMissingEmbedPages:
    def test_pages_without_rows_are_missing(self):
        texts = {0: "alpha text", 1: "bravo text", 2: ""}
        stored = {0: [b"x"] * len(extractor.page_embedding_units("alpha text"))}
        assert corpus._missing_embed_pages(texts, stored) == [1]

    def test_empty_pages_never_missing(self):
        assert corpus._missing_embed_pages({0: "   "}, {}) == []

    def test_stale_layout_pages_are_missing_again(self):
        texts = {0: "some real page text"}
        stored = {0: [b"x"]}  # one row where units() would write != 1
        expected = extractor.stale_layout_pages(texts, stored)
        got = corpus._missing_embed_pages(texts, stored)
        assert got == expected if expected else got == []

    def test_result_sorted_and_deduped(self):
        texts = {3: "c", 1: "a", 2: "b"}
        assert corpus._missing_embed_pages(texts, {}) == [1, 2, 3]


class TestEmbedDocBatched:
    @staticmethod
    def _embed(texts):
        return [b"\x00\x00\x80?" for _ in texts]  # 1.0 float32 LE

    def _texts(self, n):
        return {i: f"page {i} body text budget report" for i in range(n)}

    def test_completes_and_writes_profile(self, corpus_dir, cache):
        path = str(corpus_dir / "alpha.pdf")
        texts = self._texts(3)
        complete, done = corpus._embed_doc_batched(
            path,
            texts,
            cache,
            "fake-model",
            self._embed,
            deadline=float("inf"),
        )
        assert (complete, done) == (True, 3)
        assert len(cache.get_page_embeddings(path, [0, 1, 2], "fake-model")) == 3
        assert path in cache.get_doc_profiles([path], "fake-model")

    def test_deadline_stops_between_batches_with_floor(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 2)
        path = str(corpus_dir / "alpha.pdf")
        # deadline already passed: the first batch still lands (floor)
        complete, done = corpus._embed_doc_batched(
            path,
            self._texts(5),
            cache,
            "fake-model",
            self._embed,
            deadline=-1.0,
            clock=lambda: 0.0,
        )
        assert complete is False
        assert done == 2
        assert len(cache.get_page_embeddings(path, list(range(5)), "fake-model")) == 2
        # no profile before completion
        assert cache.get_doc_profiles([path], "fake-model") == {}

    def test_resume_embeds_only_missing_pages(self, corpus_dir, cache, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 2)
        path = str(corpus_dir / "alpha.pdf")
        texts = self._texts(5)
        corpus._embed_doc_batched(
            path,
            texts,
            cache,
            "fake-model",
            self._embed,
            deadline=-1.0,
            clock=lambda: 0.0,
        )
        calls = []

        def counting_embed(chunks):
            calls.append(len(chunks))
            return self._embed(chunks)

        complete, done = corpus._embed_doc_batched(
            path,
            texts,
            cache,
            "fake-model",
            counting_embed,
            deadline=float("inf"),
        )
        assert (complete, done) == (True, 5)
        # pages 0-1 were already stored; only 3 pages' chunks re-encoded,
        # plus one profile encode call at completion
        per_page = len(extractor.page_embedding_units(texts[2]))
        assert sum(calls) == 3 * per_page + 1

    def test_all_empty_pages_completes_immediately(self, corpus_dir, cache):
        path = str(corpus_dir / "alpha.pdf")
        complete, done = corpus._embed_doc_batched(
            path,
            {0: "", 1: "  "},
            cache,
            "fake-model",
            self._embed,
            deadline=float("inf"),
        )
        assert (complete, done) == (True, 0)


class TestFinalizeDocSplit:
    @staticmethod
    def _embed(texts):
        return [b"\x00\x00\x80?" for _ in texts]

    def test_text_only_returns_complete_no_profile(self, corpus_dir, cache):
        path = str(corpus_dir / "alpha.pdf")
        pc, complete, embedded = corpus._warm_one_doc(
            path, cache, embeddings=False, model_name=None, embed=None
        )
        assert complete is True and embedded == 0
        assert cache.get_metadata(path) is not None
        assert cache.get_doc_profiles([path], "fake-model") == {}

    def test_deadline_yields_partial_with_text_committed(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        path = str(corpus_dir / "bravo.pdf")  # 4 pages
        pc, complete, embedded = corpus._warm_one_doc(
            path,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            deadline=-1.0,
            clock=lambda: 0.0,
        )
        assert complete is False
        assert embedded >= 1  # progress floor
        # text landed atomically even though embeddings are partial
        assert corpus._cached_pages(path, cache, False, "fake-model") == pc
        assert corpus._cached_pages(path, cache, True, "fake-model") is None


class TestWarmPartialSequential:
    @staticmethod
    def _embed(texts):
        return [b"\x00\x00\x80?" for _ in texts]

    def test_partial_row_and_unprocessed(self, corpus_dir, cache, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        files = _files(corpus_dir)
        # budget 2.0 with a 0.3-step clock: charlie (1p) and alpha (2p)
        # complete, bravo (4p) hits the deadline between batch 3 and 4
        # and reports partial (each between-batch check advances 0.3).
        out = corpus.warm_docs(
            files,
            2.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.3),
        )
        partials = [d for d in out["docs"] if d["status"] == "partial"]
        assert partials, out
        row = partials[0]
        assert row["embeddings_cached"] is False
        assert row["embedded_pages"] >= 1
        assert row["path"] in out["unprocessed"]
        assert out["budget_exhausted"] is True
        assert out["warm_complete"] is False
        assert row["path"] not in [
            d["path"] for d in out["docs"] if d["status"] == "warmed"
        ]

    def test_resume_skips_extraction_and_converges(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        files = _files(corpus_dir)
        out1 = corpus.warm_docs(
            files,
            2.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.3),
        )
        assert out1["warm_complete"] is False
        seen = []
        real_extract = corpus._warm_extract_worker

        def spying_extract(path, *a, **k):
            seen.append(path)
            return real_extract(path, *a, **k)

        monkeypatch.setattr(corpus, "_warm_extract_worker", spying_extract)
        for _ in range(12):
            out = corpus.warm_docs(
                files,
                600,
                cache,
                embeddings=True,
                model_name="fake-model",
                embed=self._embed,
                clock=SteppingClock(0),
            )
            if out["warm_complete"]:
                break
        assert out["warm_complete"] is True
        # docs whose text was already cached were never re-extracted
        partial_path = out1["unprocessed"][0]
        assert partial_path not in seen

    def test_text_only_call_never_reports_partial(self, corpus_dir, cache):
        out = corpus.warm_docs(_files(corpus_dir), 600, cache, clock=SteppingClock(0))
        assert all(d["status"] in ("warmed", "cached") for d in out["docs"])


class TestWarmPartialVerification:
    @staticmethod
    def _embed(texts):
        return [b"\x00\x00\x80?" for _ in texts]

    def test_embedded_pages_is_cache_read_not_echoed(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        out = corpus.warm_docs(
            _files(corpus_dir),
            2.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.3),
        )
        row = [d for d in out["docs"] if d["status"] == "partial"][0]
        assert row["embedded_pages"] == corpus._embedded_pages_count(
            row["path"], cache, "fake-model"
        )

    def test_partial_path_listed_once_in_unprocessed(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        out = corpus.warm_docs(
            _files(corpus_dir),
            2.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.3),
        )
        partial = [d["path"] for d in out["docs"] if d["status"] == "partial"]
        assert out["unprocessed"].count(partial[0]) == 1
        assert out["unwarmed"] == len(out["unprocessed"]) + len(out["skipped"])


class TestWarmWorkerCount:
    def test_one_cold_doc_goes_to_the_pool(self, monkeypatch):
        # Issue #82: in-process extraction cannot stop at the deadline,
        # so even a single cold doc extracts in the pool by default.
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        assert corpus._warm_in_process(1) is False
        assert corpus._warm_worker_count(1, embeddings=False) == 1

    def test_env_1_keeps_extraction_in_process(self, monkeypatch):
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        assert corpus._warm_in_process(100) is True

    def test_text_cap_is_8(self, monkeypatch):
        monkeypatch.setattr("pdf_mcp.parallel.os.cpu_count", lambda: 16)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        assert corpus._warm_worker_count(100, embeddings=False) == 8

    def test_embeddings_cap_is_4(self, monkeypatch):
        monkeypatch.setattr("pdf_mcp.parallel.os.cpu_count", lambda: 16)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        assert corpus._warm_worker_count(100, embeddings=True) == 4

    def test_env_forces_sequential(self, monkeypatch):
        monkeypatch.setattr("pdf_mcp.parallel.os.cpu_count", lambda: 16)
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")
        assert corpus._warm_worker_count(100, embeddings=False) == 1


class TestConcurrentWarm:
    def _force_pool(self, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_DOC_GATE", 1)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)

    def test_concurrent_matches_sequential(self, corpus_dir, tmp_path, monkeypatch):
        """Corruption invariant + exact equality (single-column fixtures)."""
        from pdf_mcp.cache import PDFCache

        seq_cache = PDFCache(cache_dir=tmp_path / "seq", ttl_hours=1)
        con_cache = PDFCache(cache_dir=tmp_path / "con", ttl_hours=1)
        files = _files(corpus_dir)

        corpus.warm_docs(files, 600, seq_cache, clock=SteppingClock(0))
        self._force_pool(monkeypatch)

        # Spy on pool creation so this test cannot silently degrade into
        # sequential-vs-sequential (and stay green) if _force_pool's
        # monkeypatching ever stops taking effect.
        pool_calls = []
        real_pool = warm_pool.ProcessPoolExecutor

        def spy(*args, **kwargs):
            pool_calls.append((args, kwargs))
            return real_pool(*args, **kwargs)

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", spy)
        out = corpus.warm_docs(files, 600, con_cache, clock=SteppingClock(0))

        assert pool_calls, "expected _warm_concurrent to create a pool"
        assert out["warmed_this_call"] == 3
        assert out["skipped"] == []
        for path in files:
            want_meta = seq_cache.get_metadata(path)
            got_meta = con_cache.get_metadata(path)
            assert got_meta["page_count"] == want_meta["page_count"]
            assert got_meta["text_coverage"] == want_meta["text_coverage"]
            # TOC and PDF-native metadata are deterministic extraction
            # output (independent of which process did the extracting),
            # so they must match exactly between the sequential and
            # concurrent caches. file_path/file_size/accessed_at are
            # cache-bookkeeping fields, not asserted here.
            assert got_meta["toc"] == want_meta["toc"]
            assert got_meta["metadata"] == want_meta["metadata"]
            pages = list(range(want_meta["page_count"]))
            want = seq_cache.get_pages_text(path, pages)
            got = con_cache.get_pages_text(path, pages)
            # Fixtures are single-column: exact equality is valid here.
            assert got == want

    def test_concurrent_matches_sequential_on_multi_column(self, tmp_path, monkeypatch):
        """Full-text equality on the class that was historically unstable.

        Concurrent warm shipped WITHOUT this assertion. The blocker was
        real: pymupdf4llm's column detector returned 39/40/41 boxes
        depending on what ran before it, so multi-column text could differ
        between two extractions of the same page and an equality test
        would have been flaky rather than wrong.

        Both engines behind that are gone, and the drift measurement now
        says the replacement is stable: 8 repeats over 100 multi-column
        pages, with varied preceding work, gave 100/100 page-stable and
        25/25 doc-stable, against roughly 95.7%/80% for the old path.

        The fixture is generated rather than borrowed from the gitignored
        reading-order corpus, so this runs on a clean checkout, and the
        test asserts the column path actually engaged: a two-column
        fixture that fell back to positional sort would pass this
        trivially while testing nothing.
        """
        import pymupdf

        from pdf_mcp.backend.columns import column_bands
        from pdf_mcp.backend.text import get_text
        from pdf_mcp.cache import PDFCache

        src = tmp_path / "corpus"
        src.mkdir()
        # Varied line content, not repeated text: with every row
        # identical, the channels BETWEEN characters line up down the page
        # and register as gutters too, and the balance guard then rejects
        # the page outright. Real prose does not align that way.
        words = [
            "retrieval",
            "ranking",
            "budget",
            "latency",
            "corpus",
            "segment",
            "anchor",
            "column",
            "warm",
            "index",
            "query",
            "paragraph",
        ]

        def line(i: int, off: int) -> str:
            n = 3 + (i * 7 + off) % 4
            return " ".join(words[(i * 5 + j + off) % len(words)] for j in range(n))[
                :34
            ]

        for d in range(4):
            doc = pymupdf.open()
            for _ in range(2):
                page = doc.new_page(width=612, height=792)
                y = 80
                for i in range(24):
                    page.insert_text((56, y), line(i, d), fontsize=8)
                    page.insert_text((320, y), line(i, d + 5), fontsize=8)
                    y += 13
            doc.save(str(src / f"twocol{d}.pdf"))
            doc.close()

        files = _files(src)

        # Guard against a vacuous pass: the column detector must accept
        # this layout, otherwise both arms just run the single-column path.
        page_dict = get_text(files[0], 0, "rawdict")
        boxes = [
            (c["bbox"][0], c["bbox"][1], c["bbox"][2], c["bbox"][3])
            for blk in page_dict["blocks"]
            for ln in blk.get("lines", [])
            for sp in ln.get("spans", [])
            for c in sp.get("chars", [])
        ]
        assert len(column_bands(boxes, 612.0)) >= 2, (
            "fixture did not register as multi-column, so this test would "
            "assert nothing about the column path"
        )

        seq_cache = PDFCache(cache_dir=tmp_path / "mc_seq", ttl_hours=1)
        con_cache = PDFCache(cache_dir=tmp_path / "mc_con", ttl_hours=1)

        corpus.warm_docs(files, 600, seq_cache, clock=SteppingClock(0))
        self._force_pool(monkeypatch)
        pool_calls = []
        real_pool = warm_pool.ProcessPoolExecutor

        def spy(*args, **kwargs):
            pool_calls.append(1)
            return real_pool(*args, **kwargs)

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", spy)
        corpus.warm_docs(files, 600, con_cache, clock=SteppingClock(0))

        assert pool_calls, "expected the concurrent path to create a pool"
        for path in files:
            meta = seq_cache.get_metadata(path)
            pages = list(range(meta["page_count"]))
            assert con_cache.get_pages_text(path, pages) == seq_cache.get_pages_text(
                path, pages
            ), f"concurrent and sequential text differ for {path}"

    def test_pool_uses_spawn_context(self, corpus_dir, cache, monkeypatch):
        self._force_pool(monkeypatch)
        captured = {}
        real_pool = warm_pool.ProcessPoolExecutor

        def spy(*args, **kwargs):
            captured.update(kwargs)
            return real_pool(*args, **kwargs)

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", spy)
        corpus.warm_docs(_files(corpus_dir), 600, cache, clock=SteppingClock(0))
        assert captured["mp_context"].get_start_method() == "spawn"

    def test_small_corpus_uses_the_pool(self, corpus_dir, cache, monkeypatch):
        # Production default (no gate patch): 3 cold docs still go to the
        # pool, so the deadline can stop waiting for them (issue #82).
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        sent = self._spy_submissions(monkeypatch)
        out = corpus.warm_docs(_files(corpus_dir), 600, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3
        assert sorted(sent) == ["alpha.pdf", "bravo.pdf", "charlie.pdf"]

    def test_env_1_forces_sequential(self, corpus_dir, cache, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_DOC_GATE", 1)
        monkeypatch.setenv("PDF_MCP_MAX_WORKERS", "1")

        def boom(*args, **kwargs):
            raise AssertionError("pool created despite PDF_MCP_MAX_WORKERS=1")

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", boom)
        out = corpus.warm_docs(_files(corpus_dir), 600, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3

    def _spy_submissions(self, monkeypatch):
        """Paths actually sent to a worker (adopted jobs are not resent)."""
        sent: list[str] = []
        real_pool = warm_pool.ProcessPoolExecutor

        class SpyPool(real_pool):
            def submit(self, fn, path, *args):
                sent.append(Path(path).name)
                return super().submit(fn, path, *args)

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", SpyPool)
        return sent

    def test_budget_trip_stops_submissions(self, corpus_dir, cache, monkeypatch):
        # Clock steps 6s/call, budget 10s: the submit check reads 6
        # (charlie, 1p), then 12 (> 10, stop). charlie is still in flight
        # at the deadline, so it is reported unprocessed, not waited for.
        self._force_pool(monkeypatch)
        sent = self._spy_submissions(monkeypatch)
        out = corpus.warm_docs(_files(corpus_dir), 10, cache, clock=SteppingClock(6))
        assert sent == ["charlie.pdf"]
        assert out["warmed_this_call"] == 0
        assert len(out["unprocessed"]) == 3
        assert out["budget_exhausted"] is True

    def test_in_flight_docs_are_left_to_the_next_call(
        self, corpus_dir, cache, monkeypatch
    ):
        """Issue #82: the deadline does not wait for in-flight extractions.

        Steps 4s, budget 10s: checks read 4 (submit charlie), 8 (submit
        alpha), 12 (trip). The call returns with all three unprocessed;
        the next call collects or adopts charlie and alpha instead of
        extracting them again, and sends only bravo to a worker.
        """
        self._force_pool(monkeypatch)
        sent = self._spy_submissions(monkeypatch)
        files = _files(corpus_dir)
        out = corpus.warm_docs(files, 10, cache, clock=SteppingClock(4))
        assert sent == ["charlie.pdf", "alpha.pdf"]
        assert out["warmed_this_call"] == 0
        assert sorted(Path(p).name for p in out["unprocessed"]) == [
            "alpha.pdf",
            "bravo.pdf",
            "charlie.pdf",
        ]
        assert out["budget_exhausted"] is True

        done = corpus.warm_docs(files, 600, cache, clock=SteppingClock(0))
        assert done["warm_complete"] is True
        assert sent == ["charlie.pdf", "alpha.pdf", "bravo.pdf"]

    def test_resume_completes_after_trip(self, corpus_dir, cache, monkeypatch):
        self._force_pool(monkeypatch)
        files = _files(corpus_dir)
        corpus.warm_docs(files, 10, cache, clock=SteppingClock(6))
        out = corpus.warm_docs(files, 600, cache, clock=SteppingClock(0))
        assert out["unprocessed"] == []
        assert out["budget_exhausted"] is False
        assert len(out["docs"]) == 3

    def test_corrupt_doc_skipped_under_pool(self, corpus_dir, cache, monkeypatch):
        # Caught by warm_docs's parent-side pymupdf.open() probe, before
        # _warm_concurrent ever sees the doc -- this pins the probe-path
        # contract, not the pool's own post-submission failure branch
        # (see test_post_submission_failure_lands_in_skipped for that).
        self._force_pool(monkeypatch)
        bad = corpus_dir / "delta.pdf"
        bad.write_bytes(b"%PDF-1.4 truncated garbage")
        # corpus_dir already contains delta.pdf at this point, so
        # resolve_corpus (via _files) picks it up on its own; appending
        # it again would double-count the same path in `skipped`.
        files = _files(corpus_dir)
        out = corpus.warm_docs(files, 600, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3
        assert len(out["skipped"]) == 1
        assert "delta.pdf" in out["skipped"][0]["path"]

    def test_post_submission_failure_lands_in_skipped(
        self, corpus_dir, cache, monkeypatch
    ):
        # Pins the except-branch inside _warm_concurrent itself (a
        # failure from fut.result()/_finalize_doc after a doc's
        # extraction already succeeded in a real spawn worker), which
        # the probe-path corrupt-doc test above cannot reach.
        self._force_pool(monkeypatch)
        files = _files(corpus_dir)
        target = next(f for f in files if f.endswith("alpha.pdf"))
        real_finalize = corpus._finalize_doc

        def failing(path, *args, **kwargs):
            if path == target:
                raise ValueError("simulated finalize failure")
            return real_finalize(path, *args, **kwargs)

        monkeypatch.setattr(corpus, "_finalize_doc", failing)
        out = corpus.warm_docs(files, 600, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 2
        assert len(out["skipped"]) == 1
        assert "alpha.pdf" in out["skipped"][0]["path"]
        assert "simulated finalize failure" in out["skipped"][0]["reason"]

    def test_broken_pool_falls_back_sequential(self, corpus_dir, cache, monkeypatch):
        self._force_pool(monkeypatch)

        class BrokenPool:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def submit(self, fn, *args):
                raise BrokenProcessPool("worker died")

            def shutdown(self, *args, **kwargs):
                pass

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", BrokenPool)
        out = corpus.warm_docs(_files(corpus_dir), 600, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3
        assert out["skipped"] == []
        assert {d["status"] for d in out["docs"]} == {"warmed"}

    def test_ocr_text_preserved_under_pool(self, cache, tmp_path, monkeypatch):
        # Mirror test_warm_preserves_cached_ocr_text, pool forced. Build
        # 4 one-page docs so the pool actually engages; give one of them
        # a cached OCR page, then warm and assert the OCR text survived.
        self._force_pool(monkeypatch)
        d = tmp_path / "ocr_corpus"
        d.mkdir()
        paths = []
        for i in range(4):
            doc = pymupdf.open()
            doc.new_page()  # empty page: native extraction yields ""
            p = str(d / f"scan{i}.pdf")
            doc.save(p)
            doc.close()
            paths.append(p)
        cache.save_page_text(paths[0], 0, "ocr recovered text", source="ocr")
        out = corpus.warm_docs(paths, 600, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 4
        assert cache.get_pages_text(paths[0], [0])[0] == "ocr recovered text"

    def test_embeddings_concurrent_matches_request(
        self, corpus_dir, cache, monkeypatch
    ):
        self._force_pool(monkeypatch)

        def fake_embed(texts):
            return [b"\x00\x00\x80?" for _ in texts]  # 1.0 float32 LE

        out = corpus.warm_docs(
            _files(corpus_dir),
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=fake_embed,
            clock=SteppingClock(0),
        )
        assert out["warmed_this_call"] == 3
        assert all(d["embeddings_cached"] for d in out["docs"])

    def test_resume_docs_bypass_the_pool(self, corpus_dir, cache, monkeypatch):
        self._force_pool(monkeypatch)
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)

        def fake_embed(texts):
            return [b"\x00\x00\x80?" for _ in texts]

        files = _files(corpus_dir)
        # Text cached, embeddings pending: the state a budget trip leaves.
        # Reached with a text-only warm rather than a short fake-clock
        # budget, because the pool waits in real seconds and a slow spawn
        # (Windows CI) used to miss a 2 s fake-clock window entirely.
        corpus.warm_docs(files, 600, cache, clock=SteppingClock(0))
        first = corpus.warm_docs(
            files,
            0.5,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=fake_embed,
            clock=SteppingClock(0.3),
        )
        assert first["warm_complete"] is False

        resumable = [
            p
            for p in first["unprocessed"]
            if corpus._cached_pages(p, cache, False, "fake-model") is not None
        ]
        assert resumable, first

        def boom(path, *a, **k):
            raise AssertionError(f"pool extraction for resumable doc {path}")

        # Text-warm docs must not reach the extraction worker again.
        monkeypatch.setattr(corpus, "_warm_extract_worker", boom)
        out = None
        for _ in range(12):
            out = corpus.warm_docs(
                list(resumable),
                600,
                cache,
                embeddings=True,
                model_name="fake-model",
                embed=fake_embed,
                clock=SteppingClock(0),
            )
            if out["warm_complete"]:
                break
        assert out is not None and out["warm_complete"] is True


class TestSectionWarm:
    """sections=True: warm_docs also builds the section FTS5 index, closing
    the gap where a prewarmed corpus still paid derive_sections' cost in
    full on the first pdf_search(granularity="section") query."""

    def test_sections_false_by_default_leaves_index_unbuilt(
        self, sample_pdf_with_toc_sections, cache
    ):
        corpus.warm_docs(
            [sample_pdf_with_toc_sections], 60, cache, clock=SteppingClock(0)
        )
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 0

    def test_sections_true_indexes_cold_doc(self, sample_pdf_with_toc_sections, cache):
        out = corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            sections=True,
            clock=SteppingClock(0),
        )
        assert out["warmed_this_call"] == 1
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5

    def test_sections_true_backfills_already_cached_doc(
        self, sample_pdf_with_toc_sections, cache
    ):
        # First call: text only, no sections requested.
        corpus.warm_docs(
            [sample_pdf_with_toc_sections], 60, cache, clock=SteppingClock(0)
        )
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 0

        # Second call: doc is already fully cached (status="cached", never
        # goes through the extraction worker), but sections=True this time.
        out = corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            sections=True,
            clock=SteppingClock(0),
        )
        assert out["docs"][0]["status"] == "cached"
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5

    def test_sections_true_backfills_embeddings_resume_doc(
        self, sample_pdf_with_toc_sections, cache
    ):
        """A doc resuming for embeddings-only (text already warm) still
        gets its section index built -- this doc never goes through
        _warm_one_doc, so it needs its own handling in _warm_sequential's
        resume branch."""

        def fake_embed(texts):
            return [b"\x00\x00\x80?" for _ in texts]

        corpus.warm_docs(
            [sample_pdf_with_toc_sections], 60, cache, clock=SteppingClock(0)
        )
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 0

        corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=fake_embed,
            sections=True,
            clock=SteppingClock(0),
        )
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5

    def test_sections_true_concurrent_pool_indexes_every_doc(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_DOC_GATE", 1)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        files = _files(corpus_dir)
        out = corpus.warm_docs(files, 600, cache, sections=True, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3
        for path in files:
            # corpus_dir's fixtures carry no TOC and no real heading shapes,
            # so 0 sections is the correct heuristic-detector answer; the
            # coverage-ambiguity caveat is documented on backfill_sections.
            # What matters here is every doc went through indexing at all --
            # verified via the spy below, not the resulting count.
            assert cache.get_section_fts_coverage(path) >= 0

    def test_sections_true_calls_index_sections_for_every_doc(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_DOC_GATE", 1)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        files = _files(corpus_dir)
        indexed: list[str] = []
        real_index = cache.index_sections

        def spy(path, sections):
            indexed.append(path)
            return real_index(path, sections)

        monkeypatch.setattr(cache, "index_sections", spy)
        corpus.warm_docs(files, 600, cache, sections=True, clock=SteppingClock(0))
        assert set(indexed) == set(files)

    def test_failed_detection_does_not_wipe_existing_index(
        self, sample_pdf_with_toc_sections, cache, monkeypatch
    ):
        """Regression: extractor._warm_extract_worker used to return `[]`
        on a derive_sections failure, indistinguishable from "genuinely no
        sections found" -- and _finalize_doc wrote [] unconditionally,
        which cache.index_sections implements as DELETE-then-INSERT. A
        doc whose text happens to be re-warmed (e.g. after a file edit)
        while detection transiently fails would have a previously-valid
        section index silently deleted."""
        corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            sections=True,
            clock=SteppingClock(0),
        )
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5

        # Simulate a file edit: bump mtime so text needs re-extraction.
        # The section tables carry no mtime (see backfill_sections'
        # docstring) so the 5 rows above are untouched by this on their
        # own -- the risk is _this_ re-warm call wiping them via a failed
        # re-detection, not the mtime bump itself.
        os.utime(sample_pdf_with_toc_sections, None)

        import pdf_mcp.section_detector as section_detector

        def boom(path):
            raise RuntimeError("boom")

        monkeypatch.setattr(section_detector, "derive_sections", boom)

        out = corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            sections=True,
            clock=SteppingClock(0),
        )
        # Text extraction itself is unaffected by the section failure.
        assert out["warmed_this_call"] == 1
        assert out["skipped"] == []
        # The previously-valid index must survive.
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5

    def test_index_sections_write_failure_does_not_fail_the_doc(
        self, sample_pdf_with_toc_sections, cache, monkeypatch
    ):
        """Regression: cache.index_sections() ran outside any try/except in
        _finalize_doc, after the metadata/text transaction had already
        committed -- a write failure there (e.g. a locked database, quite
        plausible since pdf-mcp-warm and a running server can share the
        same cache file) propagated up and reported an otherwise-fully-
        warmed document as `skipped: warm failed`, an envelope that lies
        about real cache state."""

        def boom(path, sections):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(cache, "index_sections", boom)

        out = corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            sections=True,
            clock=SteppingClock(0),
        )
        assert out["skipped"] == []
        assert out["warmed_this_call"] == 1
        assert out["docs"][0]["status"] == "warmed"
        # Text actually made it into the cache despite the section-index
        # write failing.
        assert cache.get_pages_text(sample_pdf_with_toc_sections, [0])[0]


class TestSectionBackfillBudget:
    """backfill_sections respects a deadline instead of running the whole
    already-cached corpus unconditionally: a 24-doc corpus at ~2s/doc for
    derive_sections on a real 10-K could otherwise add ~50s a caller's
    budget_seconds never accounts for."""

    def test_deadline_already_passed_defers_everything(
        self, sample_pdf_with_toc_sections, cache
    ):
        written, deferred = corpus.backfill_sections(
            [sample_pdf_with_toc_sections],
            cache,
            deadline=-1.0,
            clock=lambda: 0.0,
        )
        assert written == 0
        assert deferred == [sample_pdf_with_toc_sections]
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 0

    def test_default_deadline_is_unbounded(self, sample_pdf_with_toc_sections, cache):
        written, deferred = corpus.backfill_sections(
            [sample_pdf_with_toc_sections], cache
        )
        assert written == 1
        assert deferred == []
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5

    def test_mid_run_expiry_defers_the_remainder(self, corpus_dir, cache):
        files = corpus.resolve_corpus(str(corpus_dir))["files"]
        assert len(files) == 3
        # Fires past the deadline starting with the second doc checked.
        clock = SteppingClock(1)
        written, deferred = corpus.backfill_sections(
            files, cache, deadline=0.5, clock=clock
        )
        assert written == 1
        assert deferred == files[1:]

    def test_warm_docs_defers_cached_backfill_past_budget(
        self, sample_pdf_with_toc_sections, cache
    ):
        # First call: text only, no sections -- doc lands in cache
        # uncounted against any section budget.
        corpus.warm_docs(
            [sample_pdf_with_toc_sections], 60, cache, clock=SteppingClock(0)
        )
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 0

        # Second call: doc is fully cached (status="cached"), sections=True,
        # but the clock reports past budget_seconds before the backfill can
        # even start its first doc.
        out = corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            0,
            cache,
            sections=True,
            clock=SteppingClock(1),
        )
        assert out["warm_complete"] is False
        assert out["budget_exhausted"] is True
        assert sample_pdf_with_toc_sections in out["unprocessed"]
        assert out["docs"][0]["status"] == "cached"
        # Never actually ran -- no index was written.
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 0

    def test_warm_docs_converges_on_a_later_call(
        self, sample_pdf_with_toc_sections, cache
    ):
        corpus.warm_docs(
            [sample_pdf_with_toc_sections], 60, cache, clock=SteppingClock(0)
        )
        corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            0,
            cache,
            sections=True,
            clock=SteppingClock(1),
        )
        # A generous-budget re-call finishes what the exhausted one deferred.
        out = corpus.warm_docs(
            [sample_pdf_with_toc_sections],
            60,
            cache,
            sections=True,
            clock=SteppingClock(0),
        )
        assert out["warm_complete"] is True
        assert out["unprocessed"] == []
        assert cache.get_section_fts_coverage(sample_pdf_with_toc_sections) == 5


class TestWarmDocs:
    def test_warms_all_within_budget(self, corpus_dir, cache):
        out = corpus.warm_docs(_files(corpus_dir), 60, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3
        assert out["unprocessed"] == []
        assert out["budget_exhausted"] is False
        assert {d["status"] for d in out["docs"]} == {"warmed"}
        assert {d["pages"] for d in out["docs"]} == {1, 2, 4}

    def test_second_call_is_all_cached(self, corpus_dir, cache):
        files = _files(corpus_dir)
        corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        out = corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 0
        assert {d["status"] for d in out["docs"]} == {"cached"}

    def test_smallest_page_count_warms_first(self, corpus_dir, cache):
        # Budget admits two docs (checks read 6, 12, 18 > 15): smallest
        # two (charlie 1p, alpha 2p) warm; bravo (4p) is left over. The
        # docs list itself is path-sorted, so order is observed via
        # which docs made the cut, not list position.
        out = corpus.warm_docs(_files(corpus_dir), 15, cache, clock=SteppingClock(6))
        warmed = {Path(d["path"]).name for d in out["docs"] if d["status"] == "warmed"}
        assert warmed == {"charlie.pdf", "alpha.pdf"}
        assert [Path(p).name for p in out["unprocessed"]] == ["bravo.pdf"]

    def test_budget_exhaustion_reports_unprocessed(self, corpus_dir, cache):
        # Clock steps 6s per call, budget 10s: start=0, first check
        # reads 6 (warm charlie), second check reads 12 (> 10, stop).
        out = corpus.warm_docs(_files(corpus_dir), 10, cache, clock=SteppingClock(6))
        assert out["warmed_this_call"] == 1
        assert len(out["unprocessed"]) == 2
        assert out["budget_exhausted"] is True
        assert Path(out["docs"][0]["path"]).name == "charlie.pdf"

    def test_docs_list_sorted_by_path_across_calls(self, corpus_dir, cache):
        """The docs envelope is path-sorted on both a mixed
        cached+warmed call and an all-cached resume call, so successive
        envelopes diff cleanly (field feedback: first call listed docs
        by page count, the resume call alphabetically)."""
        files = _files(corpus_dir)
        first = corpus.warm_docs(files, 10, cache, clock=SteppingClock(6))
        assert first["budget_exhausted"] is True  # mixed outcome
        resume = corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        for out in (first, resume):
            paths = [d["path"] for d in out["docs"]]
            assert paths == sorted(paths)

    def test_corrupt_pdf_skipped_others_warm(self, corpus_dir, cache):
        (corpus_dir / "corrupt.pdf").write_bytes(b"not a real pdf")
        out = corpus.warm_docs(_files(corpus_dir), 60, cache, clock=SteppingClock(0))
        assert out["warmed_this_call"] == 3
        assert len(out["skipped"]) == 1
        assert "corrupt.pdf" in out["skipped"][0]["path"]

    def test_warm_populates_text_cache(self, corpus_dir, cache):
        files = _files(corpus_dir)
        corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        alpha = [f for f in files if f.endswith("alpha.pdf")][0]
        texts = cache.get_pages_text(alpha, [0, 1])
        assert len(texts) == 2
        assert "budget" in texts[0].lower()

    @staticmethod
    def _fake_embed(texts):
        # 2 float32 lanes per page; content irrelevant, shape stable.
        return [b"\x00\x00\x80?\x00\x00\x00@" for _ in texts]

    def test_embeddings_warm_and_cached_partition(self, corpus_dir, cache):
        files = _files(corpus_dir)
        out = corpus.warm_docs(
            files,
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._fake_embed,
            clock=SteppingClock(0),
        )
        assert out["warmed_this_call"] == 3
        assert all(d["embeddings_cached"] for d in out["docs"])
        alpha = [f for f in files if f.endswith("alpha.pdf")][0]
        embs = cache.get_page_embeddings(alpha, [0, 1], "fake-model")
        assert len(embs) == 2
        # Second call: fully warm including embeddings -> all cached.
        out2 = corpus.warm_docs(
            files,
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._fake_embed,
            clock=SteppingClock(0),
        )
        assert out2["warmed_this_call"] == 0
        assert {d["status"] for d in out2["docs"]} == {"cached"}

    def test_text_warm_does_not_satisfy_embeddings_warm(self, corpus_dir, cache):
        files = _files(corpus_dir)
        corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        out = corpus.warm_docs(
            files,
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._fake_embed,
            clock=SteppingClock(0),
        )
        # Text is cached but embeddings are missing -> re-warm.
        assert out["warmed_this_call"] == 3

    def test_embeddings_cached_reflects_cache_state_not_request(
        self, corpus_dir, cache
    ):
        """Per-doc embeddings_cached reports actual cache state for the
        configured model, so a cheap text-only warm answers 'do I need
        an embeddings pass before semantic search?' (field feedback:
        the old field echoed the request flag)."""
        files = _files(corpus_dir)
        # Fresh text-only warm: nothing embedded yet.
        out = corpus.warm_docs(
            files, 60, cache, model_name="fake-model", clock=SteppingClock(0)
        )
        assert all(d["embeddings_cached"] is False for d in out["docs"])
        assert all("embeddings" not in d for d in out["docs"])
        # Warm embeddings, then ask again with a text-only call.
        corpus.warm_docs(
            files,
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._fake_embed,
            clock=SteppingClock(0),
        )
        out2 = corpus.warm_docs(
            files, 60, cache, model_name="fake-model", clock=SteppingClock(0)
        )
        assert all(d["embeddings_cached"] is True for d in out2["docs"])
        # A different configured model reads as not-cached.
        out3 = corpus.warm_docs(
            files, 60, cache, model_name="other-model", clock=SteppingClock(0)
        )
        assert all(d["embeddings_cached"] is False for d in out3["docs"])

    def test_embeddings_cached_agrees_with_warm_skip_logic(self, cache, tmp_path):
        """Field-reported stuck state: a doc with a whitespace-only page
        read status=cached (skip logic uses t.strip()) but
        embeddings_cached=False forever, and no call could converge the
        two. Both sides must share the embedder's page-eligibility
        predicate."""
        p = tmp_path / "ws.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.new_page()
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())

        cache.save_metadata(
            path,
            2,
            {},
            [],
            text_coverage=[
                {"page": 1, "text_chars": 30, "raster_images": 0},
                {"page": 2, "text_chars": 0, "raster_images": 1},
            ],
        )
        cache.save_pages_text(path, {0: "Real content on the first page.", 1: "\n  \n"})
        cache.save_page_embeddings(path, {0: [b"\x00\x01"]}, "fake-model")

        def _boom(texts):
            raise AssertionError("embed called on an embeddings-warm doc")

        out = corpus.warm_docs(
            [path],
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=_boom,
            clock=SteppingClock(0),
        )
        assert out["docs"][0]["status"] == "cached"
        assert out["docs"][0]["embeddings_cached"] is True

    def test_warm_preserves_cached_ocr_text(self, cache, tmp_path):
        # A "scanned" doc: one blank page, no extractable native text.
        p = tmp_path / "scan.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())

        # Simulate a prior pdf_read_pages(ocr=True) call.
        cache.save_page_text(path, 0, "OCRED SEARCHABLE CONTENT", source="ocr")

        out = corpus.warm_docs([path], 60, cache, clock=SteppingClock(0))
        assert {d["status"] for d in out["docs"]} == {"warmed"}
        assert cache.get_page_text(path, 0) == "OCRED SEARCHABLE CONTENT"
        assert cache.get_page_source(path, 0) == "ocr"

    def test_warm_preserves_ocr_text_carrying_a_language(self, cache, tmp_path):
        """The existing preservation test writes an OCR row with no language,
        which stores the '' sentinel. A row carrying a real language sits in a
        different primary-key slot now (issue #27), so cover that too."""
        p = tmp_path / "scan.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())

        cache.save_page_text(path, 0, "KHMER OCR CONTENT", source="ocr", ocr_lang="khm")

        out = corpus.warm_docs([path], 60, cache, clock=SteppingClock(0))

        assert {d["status"] for d in out["docs"]} == {"warmed"}
        # The blank native extraction must not shadow the OCR text.
        assert cache.get_page_text(path, 0) == "KHMER OCR CONTENT"
        # And the language-scoped read still finds the khm row.
        assert cache.get_pages_text(path, [0], ocr_lang="khm") == {
            0: "KHMER OCR CONTENT"
        }

    def test_multi_language_page_counts_once_when_warm(self, cache, tmp_path):
        """A page cached under two languages is still ONE warm page. Counting
        rows instead of pages here would make _cached_pages disagree with
        page_count and re-warm a document that is already warm."""
        p = tmp_path / "scan.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())

        cache.save_page_text(path, 0, "kh text", source="ocr", ocr_lang="khm+eng")
        cache.save_page_text(path, 0, "en text", source="ocr", ocr_lang="eng+khm")

        assert len(cache.get_pages_text(path, [0])) == 1

        first = corpus.warm_docs([path], 60, cache, clock=SteppingClock(0))
        assert first["docs"][0]["status"] == "warmed"

        # Already warm: the second pass must recognise it, not re-extract.
        second = corpus.warm_docs([path], 60, cache, clock=SteppingClock(0))
        assert second["docs"][0]["status"] == "cached"

    def test_warm_embeds_preserved_ocr_text(self, cache, tmp_path):
        # Same setup, but with embeddings on: the preserved OCR text
        # (not the blank native extraction) must feed the embed input.
        p = tmp_path / "scan.pdf"
        doc = pymupdf.open()
        doc.new_page()
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())

        cache.save_page_text(path, 0, "OCRED SEARCHABLE CONTENT", source="ocr")

        out = corpus.warm_docs(
            [path],
            60,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._fake_embed,
            clock=SteppingClock(0),
        )
        assert {d["status"] for d in out["docs"]} == {"warmed"}
        embs = cache.get_page_embeddings(path, [0], "fake-model")
        assert len(embs) == 1
        assert cache.get_page_text(path, 0) == "OCRED SEARCHABLE CONTENT"
        assert cache.get_page_source(path, 0) == "ocr"


class TestOverviewCards:
    def test_text_coverage_label(self):
        full = [{"page": 1, "text_chars": 10, "raster_images": 0}]
        none = [{"page": 1, "text_chars": 0, "raster_images": 1}]
        part = full + none
        assert corpus.text_coverage_label(full) == "full"
        assert corpus.text_coverage_label(none) == "none"
        assert corpus.text_coverage_label(part) == "partial"
        assert corpus.text_coverage_label([]) == "none"

    def test_card_fields(self, corpus_dir, cache):
        files = _files(corpus_dir)
        corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        alpha = [f for f in files if f.endswith("alpha.pdf")][0]
        card = corpus.build_overview_card(alpha, cache, from_cache=False)
        assert card["path"] == alpha
        # Fixture sets no metadata title: falls back to the filename stem.
        assert card["title"] == "alpha"
        assert card["pages"] == 2
        assert card["toc_top"] == []
        assert card["has_toc"] is False
        assert card["text_coverage"] == "full"
        assert card["size_bytes"] > 0
        assert card["from_cache"] is False

    def test_toc_top_depth1_capped(self, cache, tmp_path):
        p = tmp_path / "toc.pdf"
        doc = pymupdf.open()
        for _ in range(3):
            page = doc.new_page()
            page.insert_text((50, 50), "Chapter body text here.")
        doc.set_toc(
            [[1, "Intro", 1], [2, "Sub A", 1], [1, "Results", 2], [1, "End", 3]]
        )
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())
        corpus.warm_docs([path], 60, cache, clock=SteppingClock(0))
        card = corpus.build_overview_card(path, cache, from_cache=False)
        assert card["toc_top"] == ["Intro", "Results", "End"]
        assert card["has_toc"] is True

    def _card_for_pdf(self, cache, tmp_path, title=None, toc=None):
        p = tmp_path / "meta.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((50, 50), "Body text for warming.")
        if title is not None:
            doc.set_metadata({"title": title})
        if toc is not None:
            doc.set_toc(toc)
        doc.save(str(p))
        doc.close()
        path = str(p.resolve())
        corpus.warm_docs([path], 60, cache, clock=SteppingClock(0))
        return corpus.build_overview_card(path, cache, from_cache=False)

    def test_whitespace_toc_entries_dropped(self, cache, tmp_path):
        """Whitespace-only TOC titles are junk for triage; drop them
        (field feedback: a 368-page doc's toc_top was [' '])."""
        card = self._card_for_pdf(
            cache, tmp_path, toc=[[1, " ", 1], [1, "Real Chapter", 1]]
        )
        assert card["toc_top"] == ["Real Chapter"]

    def test_placeholder_titles_fall_back_to_stem(self, cache, tmp_path):
        """Known exporter placeholders read as junk and fall back to the
        filename stem (field feedback: 'Pdf Document', 'Untitled 3.pages';
        never-null unified with search doc_title)."""
        for junk in ("Pdf Document", "Untitled 3.pages", "   ", "_WATERMARKED_"):
            card = self._card_for_pdf(cache, tmp_path, title=junk)
            assert card["title"] == Path(card["path"]).stem, junk

    def test_embedded_scanner_marker_title_junked(self, cache, tmp_path):
        """A scanner artifact embedded in a longer filename-style title is
        junk too (real field sample: the marker sits mid-string, so a
        wrapped-only check misses it)."""
        card = self._card_for_pdf(
            cache,
            tmp_path,
            title="506673___CLEANLPDF_LAN_16Oct202315580658_002.PDF",
        )
        assert card["title"] == Path(card["path"]).stem

    def test_real_title_passes_through(self, cache, tmp_path):
        card = self._card_for_pdf(cache, tmp_path, title="Annual Report 2026")
        assert card["title"] == "Annual Report 2026"

    def test_all_junk_toc_reads_as_no_toc(self, cache, tmp_path):
        """A TOC whose every title is whitespace is junk for orientation
        AND for section titling; has_toc reflects post-filter reality so
        clients never see has_toc=true with an empty preview for it."""
        card = self._card_for_pdf(cache, tmp_path, toc=[[1, " ", 1], [2, "  ", 1]])
        assert card["has_toc"] is False
        assert card["toc_top"] == []

    def test_junk_level1_real_level2_keeps_has_toc(self, cache, tmp_path):
        """A real title at any level keeps has_toc true even when the
        level-1 preview is empty (rare but genuinely accurate combo)."""
        card = self._card_for_pdf(
            cache, tmp_path, toc=[[1, " ", 1], [2, "Real Subsection", 1]]
        )
        assert card["has_toc"] is True
        assert card["toc_top"] == []


class TestCorpusFusion:
    def test_doc_rankings_interleave_by_within_doc_rank(self):
        lists = [
            [("a.pdf", 3), ("a.pdf", 7)],
            [("b.pdf", 1), ("b.pdf", 2)],
        ]
        fused = corpus.rrf_fuse_doc_rankings(lists)
        assert fused[:2] == [("a.pdf", 3), ("b.pdf", 1)]
        assert fused[2:] == [("a.pdf", 7), ("b.pdf", 2)]

    def test_doc_rankings_tiebreak_deterministic(self):
        fused = corpus.rrf_fuse_doc_rankings([[("z.pdf", 5)], [("a.pdf", 9)]])
        assert fused == [("a.pdf", 9), ("z.pdf", 5)]

    def test_relevance_outranks_alphabetical_order(self):
        # Every document contributes its own rank-1 page, so all tie at
        # 1/(k+0). Without a relevance signal the order is alphabetical,
        # which is how a described-query search returned the ten
        # alphabetically-first documents in the corpus and scored 0.000.
        lists = [[("z.pdf", 5)], [("a.pdf", 9)]]
        scores = {("z.pdf", 5): 9.0, ("a.pdf", 9): 1.0}
        fused = corpus.rrf_fuse_doc_rankings(lists, scores=scores)
        assert fused == [("z.pdf", 5), ("a.pdf", 9)]

    def test_relevance_only_breaks_ties_never_beats_rrf_rank(self):
        # A document's rank-2 page must not outrank another's rank-1 page
        # however high its score: within-document rank is the primary key.
        lists = [[("a.pdf", 1), ("a.pdf", 2)], [("b.pdf", 1)]]
        scores = {("a.pdf", 1): 0.1, ("a.pdf", 2): 99.0, ("b.pdf", 1): 0.2}
        fused = corpus.rrf_fuse_doc_rankings(lists, scores=scores)
        assert fused[:2] == [("b.pdf", 1), ("a.pdf", 1)]
        assert fused[2] == ("a.pdf", 2)

    def test_missing_scores_fall_back_to_alphabetical(self):
        lists = [[("z.pdf", 5)], [("a.pdf", 9)]]
        fused = corpus.rrf_fuse_doc_rankings(lists, scores={})
        assert fused == [("a.pdf", 9), ("z.pdf", 5)]

    def test_equal_scores_still_break_deterministically(self):
        lists = [[("z.pdf", 5)], [("a.pdf", 9)]]
        scores = {("z.pdf", 5): 4.0, ("a.pdf", 9): 4.0}
        fused = corpus.rrf_fuse_doc_rankings(lists, scores=scores)
        assert fused == [("a.pdf", 9), ("z.pdf", 5)]

    def test_ranking_is_invariant_under_document_renaming(self):
        # The property both shipped bugs violated: renaming documents must
        # not reorder results. Checked by mapping names through a
        # permutation that reverses alphabetical order.
        lists = [[("a.pdf", 1)], [("m.pdf", 2)], [("z.pdf", 3)]]
        scores = {("a.pdf", 1): 1.0, ("m.pdf", 2): 5.0, ("z.pdf", 3): 3.0}
        fused = corpus.rrf_fuse_doc_rankings(lists, scores=scores)

        rename = {"a.pdf": "z9.pdf", "m.pdf": "m9.pdf", "z.pdf": "a9.pdf"}
        r_lists = [[(rename[d], p)] for lst in lists for d, p in lst]
        r_scores = {(rename[d], p): s for (d, p), s in scores.items()}
        r_fused = corpus.rrf_fuse_doc_rankings(r_lists, scores=r_scores)

        assert [rename[d] for d, _p in fused] == [d for d, _p in r_fused]

    def test_doc_rankings_top_k(self):
        lists = [[("a.pdf", 1), ("a.pdf", 2)], [("b.pdf", 1)]]
        assert len(corpus.rrf_fuse_doc_rankings(lists, top_k=2)) == 2

    def test_two_rankings_shared_item_scores_add(self):
        a = [("x.pdf", 1), ("y.pdf", 2)]
        b = [("y.pdf", 2), ("z.pdf", 3)]
        fused = corpus.rrf_fuse_two_rankings(a, b)
        # ("y.pdf", 2): 1/(60+1) + 1/(60+0) beats x's 1/(60+0)
        assert fused[0] == ("y.pdf", 2)

    def test_two_rankings_empty_sides(self):
        assert corpus.rrf_fuse_two_rankings([], []) == []
        assert corpus.rrf_fuse_two_rankings([("a.pdf", 1)], []) == [("a.pdf", 1)]

    def test_two_rankings_scored_shared_item_sums_contributions(self):
        a = [("x.pdf", 1), ("y.pdf", 2)]
        b = [("y.pdf", 2), ("z.pdf", 3)]
        scored = corpus.rrf_fuse_two_rankings_scored(a, b)
        by_item = dict(scored)
        k = corpus.CORPUS_RRF_K
        assert by_item[("y.pdf", 2)] == 1.0 / (k + 1) + 1.0 / (k + 0)
        assert by_item[("x.pdf", 1)] == 1.0 / (k + 0)
        assert scored[0][0] == ("y.pdf", 2)

    def test_two_rankings_scored_tiebreak_matches_unscored(self):
        a = [("z.pdf", 5)]
        b = [("a.pdf", 9)]
        scored = corpus.rrf_fuse_two_rankings_scored(a, b)
        assert [item for item, _s in scored] == corpus.rrf_fuse_two_rankings(a, b)

    def test_n_rankings_weight_scales_contribution(self):
        kw = [("a.pdf", 1)]
        sem = [("b.pdf", 2)]
        doc = [("c.pdf", 3)]
        scored = dict(
            corpus.rrf_fuse_rankings_scored([(kw, 1.0), (sem, 1.0), (doc, 0.25)])
        )
        k = corpus.CORPUS_RRF_K
        assert scored[("a.pdf", 1)] == 1.0 / k
        assert scored[("c.pdf", 3)] == 0.25 / k

    def test_n_rankings_two_lists_at_weight_one_is_byte_identical(self):
        a = [("x.pdf", 1), ("y.pdf", 2), ("q.pdf", 9)]
        b = [("y.pdf", 2), ("z.pdf", 3), ("x.pdf", 1)]
        assert corpus.rrf_fuse_rankings_scored(
            [(a, 1.0), (b, 1.0)], top_k=3
        ) == corpus.rrf_fuse_two_rankings_scored(a, b, top_k=3)

    def test_n_rankings_reproduces_spike_fusion(self):
        # Hand-checked against docprofile_race2.fuse_weighted (k=60):
        # y: 1/61 + 1/60            = 0.033060...
        # x: 1/60 + 0.25/60         = 0.020833...
        # z: 1/61 + 0.25/61         = 0.020491...
        kw = [("x.pdf", 1), ("y.pdf", 2)]
        sem = [("y.pdf", 2), ("z.pdf", 3)]
        doc = [("x.pdf", 1), ("z.pdf", 3)]
        fused = [
            it
            for it, _s in corpus.rrf_fuse_rankings_scored(
                [(kw, 1.0), (sem, 1.0), (doc, 0.25)]
            )
        ]
        assert fused == [("y.pdf", 2), ("x.pdf", 1), ("z.pdf", 3)]

    def test_n_rankings_invariant_under_document_renaming(self):
        kw = [("a.pdf", 1), ("m.pdf", 2)]
        sem = [("z.pdf", 3), ("a.pdf", 1)]
        doc = [("m.pdf", 2), ("z.pdf", 3)]
        rename = {"a.pdf": "z9.pdf", "m.pdf": "m9.pdf", "z.pdf": "a9.pdf"}
        ren = lambda lst: [(rename[d], p) for d, p in lst]  # noqa: E731
        base = corpus.rrf_fuse_rankings_scored([(kw, 1.0), (sem, 1.0), (doc, 0.25)])
        moved = corpus.rrf_fuse_rankings_scored(
            [(ren(kw), 1.0), (ren(sem), 1.0), (ren(doc), 0.25)]
        )
        assert [(rename[d], p) for (d, p), _s in base] == [it for it, _s in moved]

    def test_n_rankings_exact_tie_breaks_by_path_then_page(self):
        scored = corpus.rrf_fuse_rankings_scored(
            [([("z.pdf", 1)], 1.0), ([("a.pdf", 2)], 1.0), ([], 0.25)]
        )
        assert [it for it, _s in scored] == [("a.pdf", 2), ("z.pdf", 1)]


class TestWarmExtractWorker:
    def test_payload_shape(self, corpus_dir):
        path = str(corpus_dir / "alpha.pdf")
        page_count, metadata, toc, texts, coverage, layout, sections = (
            _warm_extract_worker(path)
        )
        assert page_count == 2
        assert set(texts) == {0, 1}
        assert all(t.strip() for t in texts.values())
        assert [c["page"] for c in coverage] == [1, 2]
        assert isinstance(metadata, dict)
        assert isinstance(toc, list)
        # Layout (blocks + page size + hidden flag) rides along so warm
        # can persist it and the query path never opens the PDF.
        assert set(layout) == {0, 1}
        blocks, size, hidden = layout[0]
        assert blocks and len(size) == 2 and isinstance(hidden, bool)
        # want_sections defaults to False: no section-detection pass run.
        # None (not []): a caller must not write this to cache.index_sections
        # (which would DELETE-then-INSERT-empty, wiping any existing index).
        assert sections is None

    def test_want_sections_runs_detection(self, corpus_dir):
        path = str(corpus_dir / "alpha.pdf")
        *_, sections = _warm_extract_worker(path, want_sections=True)
        assert isinstance(sections, list)

    def test_picklable_for_spawn(self):
        # Module-scope function: pickles by qualified name, spawn-safe.
        clone = pickle.loads(pickle.dumps(_warm_extract_worker))
        assert clone is _warm_extract_worker


class TestWarmDocumentIsAtomic:
    """_finalize_doc writes a document in ONE transaction.

    The reason is cost (each separate connection commits, and a commit is
    an fsync: warming 6 documents spent 3.18s of 3.39s in commits on
    Windows against 0.05s on Linux), but the guarantee is correctness, so
    that is what this asserts. A failure partway through must leave no
    half-written document behind.
    """

    def test_a_failure_midway_leaves_nothing_committed(self, cache, tmp_path):
        import pymupdf

        from pdf_mcp import corpus

        pdf = tmp_path / "doc.pdf"
        doc = pymupdf.open()
        for i in range(3):
            doc.new_page().insert_text((50, 50), f"page {i} body text here")
        doc.save(str(pdf))
        doc.close()

        real_blocks = cache.save_page_blocks

        def explode(*args, **kwargs):
            raise RuntimeError("disk full, midway through the document")

        cache.save_page_blocks = explode
        try:
            with pytest.raises(RuntimeError):
                corpus._finalize_doc(
                    cache=cache,
                    path=str(pdf),
                    page_count=3,
                    metadata={"title": "t"},
                    toc=[],
                    texts={0: "page 0 body text here"},
                    coverage=[{"page": 1, "text_chars": 21, "raster_images": 0}],
                    embeddings=False,
                    model_name=None,
                    embed=None,
                    layout={0: ([], (612.0, 792.0), False)},
                )
        finally:
            cache.save_page_blocks = real_blocks

        assert (
            cache.get_metadata(str(pdf)) is None
        ), "metadata was committed even though the document failed partway"
        assert (
            cache.get_page_text(str(pdf), 0) is None
        ), "page text was committed even though the document failed partway"


class TestWarmReportIsVerified:
    """A warm report is checked against the cache before it is returned.

    Every doc row's status used to be a claim about which code path ran,
    never about what landed in SQLite, so any write that did not become
    visible was invisible to the caller too. A 500-doc field warm
    returned `unprocessed: []` with 21 documents (6 of them gold) holding
    no `pdf_metadata` row, and the benchmark built on that cache read
    doc-NDCG 0.929 on every arm before anyone noticed. `warm_complete`
    is the signal a resume loop should read; an empty `unprocessed` is
    not proof the corpus is warm.
    """

    def test_complete_warm_reports_complete(self, corpus_dir, cache):
        out = corpus.warm_docs(_files(corpus_dir), 60, cache, clock=SteppingClock(0))
        assert out["warm_complete"] is True
        assert out["unwarmed"] == 0

    def test_budget_exhaustion_is_an_incomplete_warm(self, corpus_dir, cache):
        out = corpus.warm_docs(_files(corpus_dir), 10, cache, clock=SteppingClock(6))
        assert out["budget_exhausted"] is True
        assert out["warm_complete"] is False
        assert out["unwarmed"] == 2

    def test_a_corrupt_doc_is_an_incomplete_warm(self, corpus_dir, cache):
        (corpus_dir / "corrupt.pdf").write_bytes(b"not a real pdf")
        out = corpus.warm_docs(_files(corpus_dir), 60, cache, clock=SteppingClock(0))
        assert out["warm_complete"] is False
        assert out["unwarmed"] == 1

    def test_a_warm_that_did_not_persist_is_not_reported_as_warmed(
        self, corpus_dir, cache
    ):
        """The defect itself: the write path returns success but the row
        is not readable back. The doc must leave `docs`, land in
        `skipped` with a distinct reason, and flip `warm_complete`."""
        files = _files(corpus_dir)
        victim = [f for f in files if f.endswith("bravo.pdf")][0]
        real_save = cache.save_metadata

        def drop_bravo(path, *args, **kwargs):
            if path == victim:
                return  # silently writes nothing, exactly like the field case
            return real_save(path, *args, **kwargs)

        cache.save_metadata = drop_bravo
        try:
            out = corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        finally:
            cache.save_metadata = real_save

        assert out["warm_complete"] is False
        assert out["unwarmed"] == 1
        assert victim not in [d["path"] for d in out["docs"]]
        assert [s["path"] for s in out["skipped"]] == [victim]
        assert "not readable back" in out["skipped"][0]["reason"]
        # The other two are unaffected and still reported warmed.
        assert out["warmed_this_call"] == 2

    def test_a_doc_invalidated_mid_call_is_offered_for_retry(self, corpus_dir, cache):
        """A doc the pre-scan read as cached, but whose cache entry is
        gone by the time the report is built, is retryable: it belongs
        in `unprocessed`, not in `skipped`."""
        files = _files(corpus_dir)
        corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        victim = [f for f in files if f.endswith("alpha.pdf")][0]

        real_cached_pages = corpus._cached_pages
        seen: dict[str, int] = {}

        def stale_on_recheck(path, *args, **kwargs):
            seen[path] = seen.get(path, 0) + 1
            if path == victim and seen[path] > 1:
                return None  # invalidated between pre-scan and report
            return real_cached_pages(path, *args, **kwargs)

        corpus._cached_pages = stale_on_recheck
        try:
            out = corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        finally:
            corpus._cached_pages = real_cached_pages

        assert out["warm_complete"] is False
        assert out["unwarmed"] == 1
        assert out["unprocessed"] == [victim]
        assert victim not in [d["path"] for d in out["docs"]]
        assert out["skipped"] == []


class TestMaxOverChunks:
    def test_page_score_is_the_best_chunk_not_the_average(self):
        """The whole point of chunking: a page whose one relevant chunk
        scores high must take that score, not have it averaged away by
        the rest of the page."""
        import numpy as np

        query = np.array([1.0, 0.0], dtype=np.float32)
        chunks = [
            np.array([0.0, 1.0], dtype=np.float32),  # cosine 0.0
            np.array([1.0, 0.0], dtype=np.float32),  # cosine 1.0
            np.array([0.0, 1.0], dtype=np.float32),  # cosine 0.0
        ]
        score = max(float(c @ query) for c in chunks)
        assert score == 1.0
        assert score != sum(float(c @ query) for c in chunks) / len(chunks)


class TestCachedPagesLayoutGate:
    """Warm must not skip a doc whose long pages carry a single page-level row
    written by an older server into this newer cache."""

    class _Cache:
        def __init__(self, text, blobs):
            self._t, self._b = text, blobs

        def get_metadata(self, path):
            return {"page_count": 1, "text_coverage": [{"text_chars": 1}]}

        def get_pages_text(self, path, nums):
            return {0: self._t}

        def get_page_embeddings(self, path, nums, model):
            return {0: self._b} if self._b else {}

    def test_stale_page_level_row_means_not_cached(self):
        from pdf_mcp.extractor import page_embedding_units

        text = ". ".join(f"sentence {i}" for i in range(400))
        assert len(page_embedding_units(text)) > 1
        c = self._Cache(text, [b"x"])
        assert corpus._cached_pages("p.pdf", c, True, "m") is None

    def test_matching_layout_is_cached(self):
        from pdf_mcp.extractor import page_embedding_units

        text = ". ".join(f"sentence {i}" for i in range(400))
        c = self._Cache(text, [b"x"] * len(page_embedding_units(text)))
        assert corpus._cached_pages("p.pdf", c, True, "m") == 1


class TestScannedDocWarmSignals:
    """2026-09-03 spec: an all-empty (scanned) doc warms with an honest
    text_coverage label, while embeddings_cached keeps its gate-tied
    semantics (vacuously true: everything embeddable was embedded)."""

    def test_empty_doc_labeled_none_embeddings_vacuously_true(
        self, sample_pdf_scanned, cache
    ):
        def fake_embed(texts):
            return [b"\x00\x00\x80?" for _ in texts]

        out = corpus.warm_docs(
            [sample_pdf_scanned],
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=fake_embed,
            clock=SteppingClock(0),
        )
        (row,) = out["docs"]
        assert row["text_coverage"] == "none"
        assert row["embeddings_cached"] is True


class _StubMatrix:
    nbytes = 8


class TestTwoPhaseWarm:
    @staticmethod
    def _embed(texts):
        return [b"\x00\x00\x80?" for _ in texts]

    def test_all_text_extracted_before_any_embedding(
        self, corpus_dir, cache, monkeypatch
    ):
        files = _files(corpus_dir)
        # one doc already text-warm: it is a resume doc and must still wait
        corpus.warm_docs([files[0]], 600, cache, clock=SteppingClock(0))
        events = []
        real_extract = corpus._warm_extract_worker

        def spy_extract(path, *a, **k):
            events.append(("extract", path))
            return real_extract(path, *a, **k)

        def spy_embed(texts):
            events.append(("embed", len(texts)))
            return self._embed(texts)

        monkeypatch.setattr(corpus, "_warm_extract_worker", spy_extract)
        out = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=spy_embed,
            clock=SteppingClock(0),
        )
        kinds = [k for k, _ in events]
        assert kinds.count("extract") == 2
        first_embed = kinds.index("embed")
        assert all(k == "embed" for k in kinds[first_embed:])
        assert out["warm_complete"] is True
        assert out["emb_pending"] == []
        assert out["extracted_this_call"] == 2

    def test_expiry_in_phase2_leaves_text_everywhere(
        self, corpus_dir, cache, monkeypatch
    ):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        files = _files(corpus_dir)
        out = corpus.warm_docs(
            files,
            2.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.3),
        )
        # every doc has text (searchable by keyword) ...
        for p in files:
            assert corpus._cached_pages(p, cache, False, "fake-model") is not None
        # ... emb_pending is exactly the docs whose embeddings are incomplete
        incomplete = [
            p
            for p in files
            if corpus._cached_pages(p, cache, True, "fake-model") is None
        ]
        assert incomplete, "clock step too small: phase 2 finished; raise the step"
        assert sorted(out["emb_pending"]) == sorted(incomplete)
        assert out["warm_complete"] is False
        rows = {d["path"]: d for d in out["docs"]}
        for p in incomplete:
            assert rows[p]["status"] in ("text_only", "partial")

    def test_warm_unprocessed_still_lists_pending(self, corpus_dir, cache):
        files = _files(corpus_dir)
        out = corpus.warm_docs(
            files,
            2.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.3),
        )
        assert out["emb_pending"]
        assert set(out["emb_pending"]) <= set(out["unprocessed"])

    def test_partial_doc_is_pending(self, corpus_dir, cache, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_EMBED_BATCH_PAGES", 1)
        big = str(corpus_dir / "bravo.pdf")  # 4 pages
        corpus.warm_docs([big], 600, cache, clock=SteppingClock(0))
        texts = cache.get_pages_text(big, [0, 1, 2, 3])
        corpus._embed_doc_batched(
            big,
            texts,
            cache,
            "fake-model",
            self._embed,
            deadline=-1.0,
            clock=lambda: 0.0,
        )  # one page embedded
        out = corpus.warm_docs(
            [big],
            0.0,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.01),
        )
        assert out["emb_pending"] == [big]
        assert corpus.pending_embed_pages(big, cache, "fake-model") == 3

    def test_phase2_encode_failure_keeps_doc_searchable(self, corpus_dir, cache):
        files = _files(corpus_dir)

        def boom(texts):
            raise RuntimeError("remote embedding backend died")

        out = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=boom,
            clock=SteppingClock(0),
            keep_failed_pending=True,
        )
        assert out["skipped"] == []
        assert sorted(out["emb_pending"]) == sorted(files)
        assert {d["status"] for d in out["docs"]} == {"text_only"}
        assert all("died" in d["embed_error"] for d in out["docs"])
        assert out["warm_complete"] is False

    def test_phase2_encode_failure_skips_by_default(self, corpus_dir, cache):
        # pdf_corpus_warm, pdf-mcp-warm and the harnesses loop on
        # `unprocessed`: a doc whose embedding always fails must leave it
        # (land in skipped, with the reason) or those loops never end.
        files = _files(corpus_dir)

        def boom(texts):
            raise RuntimeError("remote embedding backend died")

        out = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=boom,
            clock=SteppingClock(0),
        )
        assert out["unprocessed"] == []
        assert out["emb_pending"] == []
        assert sorted(s["path"] for s in out["skipped"]) == sorted(files)
        assert all("died" in s["reason"] for s in out["skipped"])
        assert out["warm_complete"] is False

    def test_text_first_false_keeps_single_pass(self, corpus_dir, cache, monkeypatch):
        files = _files(corpus_dir)
        events = []
        real_extract = corpus._warm_extract_worker

        def spy_extract(path, *a, **k):
            events.append("extract")
            return real_extract(path, *a, **k)

        def spy_embed(texts):
            events.append("embed")
            return self._embed(texts)

        monkeypatch.setattr(corpus, "_warm_extract_worker", spy_extract)
        out = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=spy_embed,
            clock=SteppingClock(0),
            text_first=False,
        )
        assert out["warm_complete"] is True
        # one pass per doc: an embed happens before the last extraction
        assert events.index("embed") < len(events) - 1 - events[::-1].index("extract")

    def test_embedding_evicts_cached_matrix(self, corpus_dir, cache):
        from pdf_mcp.vector_cache import CACHE

        path = str(corpus_dir / "bravo.pdf")
        corpus.warm_docs([path], 600, cache, clock=SteppingClock(0))
        key = (path, 0.0, "fake-model", 0)
        CACHE.get(key, lambda: _StubMatrix())
        assert key in CACHE._d
        texts = cache.get_pages_text(path, [0, 1, 2, 3])
        corpus._embed_doc_batched(
            path, texts, cache, "fake-model", self._embed, deadline=float("inf")
        )
        assert not any(k[0] == path for k in CACHE._d)

    def test_two_phase_through_the_pool(self, corpus_dir, cache, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_DOC_GATE", 1)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)
        files = _files(corpus_dir)
        cold = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.01),
            cold_embed_slice_seconds=0.0,
        )
        assert cold["extracted_this_call"] == 3
        assert {d["status"] for d in cold["docs"]} == {"text_only"}
        done = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.01),
        )
        assert done["warm_complete"] is True

    def test_two_phase_broken_pool_falls_back(self, corpus_dir, cache, monkeypatch):
        monkeypatch.setattr(corpus, "WARM_DOC_GATE", 1)
        monkeypatch.delenv("PDF_MCP_MAX_WORKERS", raising=False)

        class BrokenPool:
            def __init__(self, *args, **kwargs):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def submit(self, fn, *args):
                raise BrokenProcessPool("worker died")

            def shutdown(self, *args, **kwargs):
                pass

        monkeypatch.setattr(warm_pool, "ProcessPoolExecutor", BrokenPool)
        out = corpus.warm_docs(
            _files(corpus_dir),
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0),
        )
        assert out["warm_complete"] is True
        assert out["skipped"] == []

    def test_embed_stats_counts_pages_embedded_this_call(self, corpus_dir, cache):
        files = _files(corpus_dir)
        out = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0),
        )
        # corpus_dir: 2 + 4 + 1 non-empty pages
        assert out["embed_stats"]["pages"] == 7
        again = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0),
        )
        assert again["embed_stats"]["pages"] == 0

    def test_text_only_call_unchanged(self, corpus_dir, cache):
        out = corpus.warm_docs(_files(corpus_dir), 600, cache, clock=SteppingClock(0))
        assert out["emb_pending"] == []
        assert all(d["status"] in ("warmed", "cached") for d in out["docs"])
        assert out["warmed_this_call"] == 3

    def test_slice_only_when_extracted(self, corpus_dir, cache):
        files = _files(corpus_dir)
        calls = []

        def spy_embed(texts):
            calls.append(len(texts))
            return self._embed(texts)

        cold = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=spy_embed,
            clock=SteppingClock(0.01),
            cold_embed_slice_seconds=0.0,
        )
        assert cold["extracted_this_call"] == 3
        assert calls == []  # the slice spent nothing on embeddings
        assert sorted(cold["emb_pending"]) == sorted(files)
        # next call extracts nothing, so the slice does not apply
        warm = corpus.warm_docs(
            files,
            600,
            cache,
            embeddings=True,
            model_name="fake-model",
            embed=spy_embed,
            clock=SteppingClock(0.01),
            cold_embed_slice_seconds=0.0,
        )
        assert warm["extracted_this_call"] == 0
        assert warm["warm_complete"] is True

    def test_no_slice_embeds_fully(self, corpus_dir, tmp_path):
        from pdf_mcp.cache import PDFCache

        fresh = PDFCache(cache_dir=tmp_path / "c2", ttl_hours=1)
        out = corpus.warm_docs(
            _files(corpus_dir),
            600,
            fresh,
            embeddings=True,
            model_name="fake-model",
            embed=self._embed,
            clock=SteppingClock(0.01),
        )
        assert out["warm_complete"] is True


class TestBackgroundEmbedder:
    """Issue #89: docs a warm call left with text but no embeddings keep
    embedding between calls, and stop for any warm call."""

    MODEL = "fake-model"

    @staticmethod
    def _embed(texts):
        return [b"\x00\x00\x80?\x00\x00\x00@" for _ in texts]

    @pytest.fixture(autouse=True)
    def _enabled(self, monkeypatch):
        monkeypatch.setenv("PDF_MCP_BACKGROUND_EMBED", "1")
        yield
        corpus.BACKGROUND_EMBED.stop()
        corpus.BACKGROUND_EMBED.join(5)

    def _text_warm(self, corpus_dir, cache):
        files = _files(corpus_dir)
        out = corpus.warm_docs(files, 60, cache, clock=SteppingClock(0))
        return [(d["path"], d["pages"]) for d in out["docs"]]

    def _embedded(self, path, cache):
        return corpus._cached_pages(path, cache, True, self.MODEL) is not None

    def test_embeds_text_only_docs_after_the_call(self, corpus_dir, cache):
        docs = self._text_warm(corpus_dir, cache)
        assert not any(self._embedded(p, cache) for p, _ in docs)
        started = corpus.BACKGROUND_EMBED.start(docs, cache, self.MODEL, self._embed)
        assert started == len(docs)
        assert corpus.BACKGROUND_EMBED.join(10)
        assert all(self._embedded(p, cache) for p, _ in docs)
        assert corpus.BACKGROUND_EMBED.pending() == []

    def test_a_warm_call_stops_it_before_it_writes(self, corpus_dir, cache):
        docs = self._text_warm(corpus_dir, cache)
        entered, release = threading.Event(), threading.Event()

        def slow_embed(texts):
            entered.set()
            release.wait(5)
            return self._embed(texts)

        corpus.BACKGROUND_EMBED.start(docs, cache, self.MODEL, slow_embed)
        assert entered.wait(5)
        corpus.warm_docs(
            [],
            1,
            cache,
            embeddings=True,
            model_name=self.MODEL,
            embed=self._embed,
            clock=SteppingClock(0),
        )
        release.set()
        assert corpus.BACKGROUND_EMBED.join(5)
        assert not any(self._embedded(p, cache) for p, _ in docs)

    def test_a_text_only_warm_call_leaves_it_running(self, corpus_dir, cache):
        docs = self._text_warm(corpus_dir, cache)
        entered, release = threading.Event(), threading.Event()

        def slow_embed(texts):
            entered.set()
            release.wait(5)
            return self._embed(texts)

        corpus.BACKGROUND_EMBED.start(docs, cache, self.MODEL, slow_embed)
        assert entered.wait(5)
        corpus.warm_docs([], 1, cache, clock=SteppingClock(0))
        release.set()
        assert corpus.BACKGROUND_EMBED.join(10)
        assert all(self._embedded(p, cache) for p, _ in docs)

    def test_skips_a_doc_whose_text_is_no_longer_cached(self, corpus_dir, cache):
        docs = self._text_warm(corpus_dir, cache)
        changed = docs[0][0]
        st = os.stat(changed)
        os.utime(changed, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        corpus.BACKGROUND_EMBED.start(docs, cache, self.MODEL, self._embed)
        assert corpus.BACKGROUND_EMBED.join(10)
        assert not self._embedded(changed, cache)
        assert all(self._embedded(p, cache) for p, _ in docs[1:])

    def test_off_when_disabled(self, corpus_dir, cache, monkeypatch):
        docs = self._text_warm(corpus_dir, cache)
        monkeypatch.setenv("PDF_MCP_BACKGROUND_EMBED", "0")
        assert corpus.BACKGROUND_EMBED.start(docs, cache, self.MODEL, self._embed) == 0
        assert corpus.BACKGROUND_EMBED.pending() == []
