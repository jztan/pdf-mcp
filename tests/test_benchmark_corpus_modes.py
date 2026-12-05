"""Tests for the corpus-modes benchmark runner (pure logic only)."""

from scripts.benchmark_corpus_modes import (
    MIN_PARAPHRASE_TOKENS,
    agg,
    class_names,
    content_tokens,
    degraded_mode_error,
    grade_query,
    nonlatin_ids,
    stem,
    validate_paraphrase_queries,
    validate_fidelity_questions,
    validate_queries,
    warm_incomplete_error,
)


class TestClassNames:
    def test_sorted_unique_classes_from_queries(self):
        queries = {
            "queries": [
                {"id": "a", "class": "lexical_distractor"},
                {"id": "b", "class": "exact_match"},
                {"id": "c", "class": "lexical_distractor"},
            ]
        }
        assert class_names(queries) == ["exact_match", "lexical_distractor"]

    def test_all_three_classes_sort_alphabetically(self):
        queries = {
            "queries": [
                {"id": "a", "class": "multi_doc"},
                {"id": "b", "class": "exact_match"},
                {"id": "c", "class": "lexical_distractor"},
            ]
        }
        assert class_names(queries) == [
            "exact_match",
            "lexical_distractor",
            "multi_doc",
        ]


class TestNonlatinIds:
    def test_selects_docs_whose_lang_is_not_en(self):
        manifest = {
            "docs": [
                {"id": "x", "lang": "en"},
                {"id": "y", "lang": "cjk"},
                {"id": "z"},
            ]
        }
        assert nonlatin_ids(manifest) == {"y"}


class TestAgg:
    def test_means_and_count(self):
        rows = {
            "q1": {"ndcg": 1.0, "doc_ndcg": 0.5, "dochit3": 1, "class": "exact_match"},
            "q2": {
                "ndcg": 0.0,
                "doc_ndcg": 0.5,
                "dochit3": 0,
                "class": "lexical_distractor",
            },
        }
        assert agg(rows) == {"ndcg": 0.5, "doc_ndcg": 0.5, "dochit3": 0.5, "n": 2}

    def test_filtered_selection(self):
        rows = {
            "q1": {"ndcg": 1.0, "doc_ndcg": 1.0, "dochit3": 1, "class": "exact_match"},
            "q2": {
                "ndcg": 0.0,
                "doc_ndcg": 0.0,
                "dochit3": 0,
                "class": "lexical_distractor",
            },
        }
        out = agg(rows, lambda r: r["class"] == "exact_match")
        assert out["n"] == 1 and out["ndcg"] == 1.0

    def test_empty_selection_is_zeroed(self):
        assert agg({}, lambda r: True) == {
            "ndcg": 0.0,
            "doc_ndcg": 0.0,
            "dochit3": 0.0,
            "n": 0,
        }


class TestGradeQuery:
    def test_page_labels_produce_page_level_ndcg(self):
        q = {
            "id": "n1",
            "class": "exact_match",
            "labels": [{"doc": "a", "page": 3, "gain": 2}],
        }
        perfect = grade_query(q, [("a", 3), ("b", 1)], 10)
        assert perfect["ndcg"] == 1.0
        assert perfect["dochit3"] == 1
        missed = grade_query(q, [("b", 1), ("c", 2)], 10)
        assert missed["ndcg"] == 0.0
        assert missed["dochit3"] == 0

    def test_route_labels_have_no_page_ndcg(self):
        q = {
            "id": "r1",
            "class": "route",
            "labels": [{"doc": "a", "gain": 2}, {"doc": "b", "gain": 1}],
        }
        out = grade_query(q, [("a", 7), ("a", 9), ("b", 2)], 10)
        assert out["ndcg"] is None
        assert out["doc_ndcg"] == 1.0
        assert out["dochit3"] == 1

    def test_doc_ndcg_dedupes_docs_and_takes_best_gain(self):
        q = {
            "id": "s1",
            "class": "multi_doc",
            "labels": [
                {"doc": "a", "page": 1, "gain": 1},
                {"doc": "a", "page": 5, "gain": 2},
            ],
        }
        out = grade_query(q, [("a", 9), ("a", 1)], 10)
        assert out["doc_ndcg"] == 1.0

    def test_gain_one_docs_are_not_gold_for_dochit3(self):
        q = {"id": "r2", "class": "route", "labels": [{"doc": "b", "gain": 1}]}
        assert grade_query(q, [("b", 1)], 10)["dochit3"] == 0


class TestAggSkipsRouteQueries:
    def test_none_ndcg_rows_are_excluded_from_the_page_mean(self):
        rows = {
            "q1": {"ndcg": 1.0, "doc_ndcg": 1.0, "dochit3": 1, "class": "exact_match"},
            "q2": {"ndcg": None, "doc_ndcg": 0.0, "dochit3": 0, "class": "route"},
        }
        out = agg(rows)
        assert out["ndcg"] == 1.0
        assert out["doc_ndcg"] == 0.5
        assert out["n"] == 2


class TestValidateQueries:
    manifest = {"docs": [{"id": "a", "lang": "en"}, {"id": "b", "lang": "en"}]}

    def test_accepts_matching_evidence(self):
        queries = {
            "queries": [
                {
                    "id": "n1",
                    "class": "exact_match",
                    "labels": [
                        {"doc": "a", "page": 2, "gain": 2, "evidence": "Total  revenue"}
                    ],
                }
            ]
        }
        errors = validate_queries(
            self.manifest, queries, lambda d, p: "TOTAL REVENUE increased"
        )
        assert errors == []

    def test_rejects_missing_evidence(self):
        queries = {
            "queries": [
                {
                    "id": "n1",
                    "class": "exact_match",
                    "labels": [{"doc": "a", "page": 2, "gain": 2, "evidence": "nope"}],
                }
            ]
        }
        errors = validate_queries(self.manifest, queries, lambda d, p: "other text")
        assert len(errors) == 1 and "evidence not found" in errors[0]

    def test_rejects_a_ligature_label_the_scorer_cannot_match(self):
        # casefold() would turn the ligature into "ff" and pass this label,
        # but the span scorer (benchmark_bedrock_kb.contain) uses lower().
        queries = {
            "queries": [
                {
                    "id": "t1",
                    "class": "lexical_distractor",
                    "labels": [
                        {"doc": "a", "page": 1, "gain": 2, "evidence": "Eﬀects"}
                    ],
                }
            ]
        }
        errors = validate_queries(self.manifest, queries, lambda d, p: "Effects")
        assert len(errors) == 1 and "evidence not found" in errors[0]

    def test_rejects_unknown_doc(self):
        queries = {
            "queries": [
                {"id": "r1", "class": "route", "labels": [{"doc": "zz", "gain": 2}]}
            ]
        }
        errors = validate_queries(self.manifest, queries, lambda d, p: "")
        assert len(errors) == 1 and "unknown doc" in errors[0]

    def test_route_labels_need_no_evidence(self):
        queries = {
            "queries": [
                {"id": "r1", "class": "route", "labels": [{"doc": "a", "gain": 2}]}
            ]
        }
        assert validate_queries(self.manifest, queries, lambda d, p: "") == []


class TestToolContracts:
    """The single-doc arm calls the production tools directly. Assert the
    keyword arguments it sends actually exist -- a rename would otherwise
    only surface as a crash minutes into a benchmark run."""

    def test_pdf_search_accepts_the_kwargs_the_single_doc_arm_sends(self):
        import inspect

        from pdf_mcp.server import pdf_search

        params = inspect.signature(pdf_search).parameters
        for kw in ("path", "query", "mode", "max_results"):
            assert kw in params, f"pdf_search lost the {kw} parameter"

    def test_pdf_corpus_search_accepts_the_kwargs_the_corpus_arm_sends(self):
        import inspect

        from pdf_mcp.server import pdf_corpus_search

        params = inspect.signature(pdf_corpus_search).parameters
        for kw in ("paths", "query", "mode", "top_k"):
            assert kw in params, f"pdf_corpus_search lost the {kw} parameter"


class TestAggPageLevelNotApplicable:
    def test_all_route_selection_reports_none_not_zero(self):
        rows = {
            "r1": {"ndcg": None, "doc_ndcg": 1.0, "dochit3": 1, "class": "route"},
            "r2": {"ndcg": None, "doc_ndcg": 0.8, "dochit3": 1, "class": "route"},
        }
        out = agg(rows)
        assert out["ndcg"] is None, "page-level score is n/a, not a zero score"
        assert out["doc_ndcg"] == 0.9
        assert out["n"] == 2

    def test_fmt_renders_none_as_na(self):
        from scripts.benchmark_corpus_modes import fmt

        assert fmt(None) == "n/a"
        assert fmt(0.6741) == "0.674"


class TestContentTokens:
    def test_drops_short_tokens_and_stopwords(self):
        assert content_tokens("does this method need labeled data") == [
            "method",
            "need",
            "labeled",
            "data",
        ]

    def test_casefolds_and_splits_on_punctuation(self):
        assert content_tokens("Noetherian-type, splitting!") == [
            "noetherian",
            "type",
            "splitting",
        ]


class TestStem:
    def test_inflections_of_one_word_collapse_together(self):
        # The ONLY property that matters: all forms must agree with each
        # other. The stem itself is not required to be a real word.
        forms = {stem(w) for w in ("decline", "declines", "declined", "declining")}
        assert len(forms) == 1

    def test_collapses_plural_with_singular(self):
        assert stem("label") == stem("labels")
        assert stem("time") == stem("times")

    def test_leaves_short_tokens_alone(self):
        assert stem("gas") == "gas"

    def test_does_not_collapse_unrelated_words(self):
        assert stem("decline") != stem("decrease")


class TestValidateDescribedQueries:
    def _lookup(self, text):
        return lambda doc, page: text

    def test_accepts_query_with_an_absent_content_token(self):
        queries = {
            "queries": [
                {
                    "id": "described-01",
                    "class": "paraphrase",
                    "query": "does this method need labeled data at inference",
                    "labels": [{"doc": "d1", "page": 4, "gain": 2}],
                }
            ]
        }
        lookup = self._lookup("the method needs labeled data at test time")
        assert validate_paraphrase_queries(queries, lookup) == []

    def test_rejects_query_whose_every_token_is_present(self):
        queries = {
            "queries": [
                {
                    "id": "described-02",
                    "class": "paraphrase",
                    "query": "does this method need labeled data at inference",
                    "labels": [{"doc": "d1", "page": 4, "gain": 2}],
                }
            ]
        }
        lookup = self._lookup("method need labeled data inference")
        errors = validate_paraphrase_queries(queries, lookup)
        assert len(errors) == 1
        assert "lifted" in errors[0]

    def test_absence_is_checked_after_stemming(self):
        queries = {
            "queries": [
                {
                    "id": "described-03",
                    "class": "paraphrase",
                    "query": "why did revenue declines follow supplier changes",
                    "labels": [{"doc": "d1", "page": 1, "gain": 2}],
                }
            ]
        }
        lookup = self._lookup("revenue decline followed supplier change")
        errors = validate_paraphrase_queries(queries, lookup)
        assert len(errors) == 1
        assert "lifted" in errors[0]

    def test_rejects_query_under_the_token_floor(self):
        queries = {
            "queries": [
                {
                    "id": "described-04",
                    "class": "paraphrase",
                    "query": "splitting families noetherian",
                    "labels": [{"doc": "d1", "page": 1, "gain": 2}],
                }
            ]
        }
        errors = validate_paraphrase_queries(queries, self._lookup("unrelated"))
        assert any(str(MIN_PARAPHRASE_TOKENS) in e for e in errors)

    def test_rejects_multi_document_paraphrase_query(self):
        queries = {
            "queries": [
                {
                    "id": "described-05",
                    "class": "paraphrase",
                    "query": "does this method need labeled data at inference",
                    "labels": [
                        {"doc": "d1", "page": 1, "gain": 2},
                        {"doc": "d2", "page": 1, "gain": 2},
                    ],
                }
            ]
        }
        errors = validate_paraphrase_queries(queries, self._lookup("unrelated"))
        assert any("single-gold-document" in e for e in errors)

    def test_ignores_non_paraphrase_classes(self):
        queries = {
            "queries": [
                {
                    "id": "needle-01",
                    "class": "exact_match",
                    "query": "short lifted phrase",
                    "labels": [{"doc": "d1", "page": 1, "gain": 2}],
                }
            ]
        }
        assert validate_paraphrase_queries(queries, self._lookup("short lifted")) == []


QUERIES = {
    "queries": [
        {
            "id": "described-01",
            "class": "paraphrase",
            "query": "does this method need labeled data at inference",
            "labels": [{"doc": "d1", "page": 4, "gain": 2}],
        }
    ]
}


def _question(**over):
    base = {
        "id": "described-01",
        "type": "method",
        "question": "does this method need labeled data at inference",
        "expect_doc": "d1",
        "reference_fact": "requires no labeled examples at test time, offline",
        "answer_span": "no labeled examples at test time",
    }
    base.update(over)
    return {"questions": [base]}


class TestValidateFidelityQuestions:
    def test_accepts_a_well_formed_question(self):
        lookup = (  # noqa: E731
            lambda doc, page: "it requires no labeled examples at test time"
        )
        assert validate_fidelity_questions(_question(), QUERIES, lookup) == []

    def test_rejects_span_not_inside_the_reference_fact(self):
        lookup = lambda doc, page: "anything"  # noqa: E731
        errors = validate_fidelity_questions(
            _question(answer_span="computed offline in advance"), QUERIES, lookup
        )
        assert any("reference_fact" in e for e in errors)

    def test_rejects_span_absent_from_every_labeled_page(self):
        lookup = (  # noqa: E731
            lambda doc, page: "an unrelated paragraph about convergence"
        )
        errors = validate_fidelity_questions(_question(), QUERIES, lookup)
        assert any("not found on any labeled page" in e for e in errors)

    def test_rejects_question_with_no_matching_query_id(self):
        lookup = lambda doc, page: "anything"  # noqa: E731
        errors = validate_fidelity_questions(
            _question(id="described-99"), QUERIES, lookup
        )
        assert any("no query with this id" in e for e in errors)

    def test_rejects_expect_doc_with_no_page_labels(self):
        lookup = lambda doc, page: "anything"  # noqa: E731
        errors = validate_fidelity_questions(
            _question(expect_doc="d2"), QUERIES, lookup
        )
        assert any("no page labels" in e for e in errors)


class TestKeywordFirstGuards:
    """Since keyword-first warm (#73) `auto` can answer by keyword alone while
    embeddings are pending, and a doc whose embedding fails is skipped rather
    than left unprocessed. Either would score a keyword run as hybrid."""

    def test_auto_must_report_hybrid(self):
        err = degraded_mode_error("auto", {"search_mode": "keyword"})
        assert err and "keyword" in err

    def test_auto_with_semantic_pending_is_an_error(self):
        res = {"search_mode": "hybrid", "semantic_pending": True}
        assert degraded_mode_error("auto", res)

    def test_each_mode_accepts_its_own_search_mode(self):
        assert degraded_mode_error("auto", {"search_mode": "hybrid"}) is None
        assert degraded_mode_error("keyword", {"search_mode": "keyword"}) is None
        assert degraded_mode_error("semantic", {"search_mode": "semantic"}) is None

    def test_semantic_reporting_keyword_is_an_error(self):
        assert degraded_mode_error("semantic", {"search_mode": "keyword"})

    def test_warm_must_be_complete(self):
        assert warm_incomplete_error({"warm_complete": False, "unwarmed": 2})
        assert warm_incomplete_error({"unprocessed": []})  # field absent
        assert warm_incomplete_error({"warm_complete": True, "unwarmed": 0}) is None


class TestHardwareRunFlags:
    """Flags the hardware benchmark relies on: a scratch run must not
    overwrite the recorded results, latency needs a warm-up pass, and the
    top-k lists must be kept for cross-machine overlap."""

    def test_defaults_keep_the_recorded_behaviour(self):
        from scripts.benchmark_corpus_modes import build_parser

        args = build_parser().parse_args([])
        assert args.out_dir is None
        assert args.warmup_passes == 0

    def test_out_dir_and_warmup_parse(self, tmp_path):
        from scripts.benchmark_corpus_modes import build_parser

        args = build_parser().parse_args(
            ["--out-dir", str(tmp_path), "--warmup-passes", "1"]
        )
        assert args.out_dir == tmp_path
        assert args.warmup_passes == 1


class TestQueryEmbedTimer:
    def test_times_encode_query_and_restores_it(self):
        import time
        import types

        from scripts.benchmark_corpus_modes import QueryEmbedTimer

        def slow(text, model):
            time.sleep(0.02)
            return text

        mod = types.SimpleNamespace(encode_query=slow)
        with QueryEmbedTimer(mod) as qt:
            assert mod.encode_query("q", "m") == "q"
            mod.encode_query("q", "m")
        assert mod.encode_query is slow
        took = qt.take()
        assert 0.04 <= took < 0.5
        assert qt.take() == 0.0

    def test_corpus_search_looks_encode_query_up_on_the_module(self):
        """The timer patches the embedder module attribute; that only
        measures anything if corpus search reads it at call time."""
        from pathlib import Path

        src = Path("src/pdf_mcp/tools/corpus_tools.py").read_text(encoding="utf-8")
        assert "_embedder.encode_query(" in src
