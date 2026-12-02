"""Tests for EvalRunner and run_eval.

Mocks the full pipeline stack so no LLM, no GPU, no live stores needed.
"""

import json
from unittest.mock import MagicMock, Mock, patch

import pytest

from rag_lab import config, query_engine
from rag_lab.cache import query_cache
from rag_lab.evaluation import e2e_runner
from rag_lab.evaluation.e2e_runner import EvalRunner, run_eval
from rag_lab.evaluation.types import EvalResult, EvalSample
from rag_lab.generation.prompt_builder import PromptPlan


def _make_sample(qid: str = "q001", question: str = "What is SDMX?") -> EvalSample:
    return EvalSample.from_yaml_entry(
        {
            "id": qid,
            "text": question,
            "language": "en",
            "category": "glossary_definition",
            "doc_relevance": {"SDMX_Glossary": 3},
        }
    )


def _make_verification_mock():
    from rag_lab.verification.verifier import CitationStatus

    cit = MagicMock()
    cit.chunk_id = "chunk_abc"
    cit.status = CitationStatus.VALID
    cit.matched_chunk = {"doc_id": "SDMX_Glossary", "line_start": 1, "line_end": 10}

    score = MagicMock()
    score.final_score = 0.85
    score.confidence_level.value = "HIGH"

    ver = MagicMock()
    ver.citation_results = [cit]
    ver.score_result = score
    return ver


def _mock_chunk():
    return {
        "chunk_id": "chunk_abc",
        "doc_id": "SDMX_Glossary",
        "heading_path": "## Glossary",
        "text": "SDMX is a standard for data exchange.",
        "rerank_score": 0.9,
        "rrf_score": 0.8,
    }


@pytest.fixture(autouse=True)
def mock_stores():
    with (
        patch("rag_lab.evaluation.e2e_runner.VectorStore") as vs,
        patch("rag_lab.evaluation.e2e_runner.FTSStore") as fs,
        patch("rag_lab.evaluation.e2e_runner.DocStore") as ds,
    ):
        vs.return_value.initialize.return_value = None
        fs.return_value.initialize.return_value = None
        ds.return_value.initialize.return_value = None
        ds.return_value.close.return_value = None
        fs.return_value.close.return_value = None
        yield


@pytest.fixture(autouse=True)
def mock_pipeline():
    import numpy as np

    with (
        patch.object(query_engine, "process_query") as pq,
        patch.object(query_engine, "encode_chunks") as ec,
        patch.object(query_engine, "hybrid_search") as hs,
        patch.object(query_engine, "rerank") as rr,
        patch.object(query_engine, "build_prompt_plan") as bp,
        patch.object(query_engine, "generate_response") as gr,
        patch.object(query_engine, "verify_and_score") as vs,
    ):
        pq.return_value = [{"text": "What is SDMX?", "use_for_sparse": True}]
        ec.return_value = (np.array([[0.1] * 128]), {"chunk_abc": {1: 0.5}})
        hs.return_value = [_mock_chunk()]
        rr.side_effect = lambda question, chunks, top_k, device: chunks[: top_k or config.RERANK_TOP_K]
        bp.side_effect = lambda question, chunks: PromptPlan(
            "sys prompt", "user prompt", used_chunks=chunks, prompt_tokens=127, output_tokens=42
        )
        gr.return_value = "SDMX is a standard."
        vs.return_value = _make_verification_mock()
        yield


class TestEvalRunnerSingle:
    def test_run_single_returns_eval_result(self):
        runner = EvalRunner()
        result = runner.run_single(_make_sample())
        assert isinstance(result, EvalResult)

    def test_run_single_captures_answer(self):
        runner = EvalRunner()
        result = runner.run_single(_make_sample())
        assert result.answer == "SDMX is a standard."

    def test_run_single_forwards_evaluation_parameters_and_stores(self):
        sample = _make_sample()
        runner = EvalRunner(
            embedding_device="embedding-device",
            rerank_device="rerank-device",
            top_k=31,
            rerank_top_k=7,
            temperature=0.25,
        )
        with patch.object(e2e_runner, "run_query", wraps=query_engine.run_query) as run_query:
            result = runner.run_single(sample)

        assert result.error is None
        run_query.assert_called_once_with(
            query_engine.QueryRequest(
                question=sample.question,
                hyde=False,
                rewrite=False,
                retrieval_top_k=31,
                rerank_top_k=7,
                context_top_k=7,
                rerank_candidate_limit=20,
                embedding_device="embedding-device",
                reranker_device="rerank-device",
                temperature=0.25,
                use_cache=False,
                verify_on_empty_retrieval=True,
                verify_on_empty_response=True,
                enable_consistency_check=True,
            ),
            query_engine.QueryStores(runner._vector_store, runner._fts_store, runner._doc_store),
        )
        query_engine.generate_response.assert_called_once_with(
            "sys prompt", "user prompt", temperature=0.25, prompt_tokens=127, total_max_tokens=42
        )

    def test_run_single_captures_contexts(self):
        runner = EvalRunner()
        result = runner.run_single(_make_sample())
        assert len(result.contexts) == 1
        assert "SDMX" in result.contexts[0]

    def test_run_single_exports_used_chunks_and_preserves_citations(self):
        used = _mock_chunk()
        dropped = {**used, "chunk_id": "dropped", "text": "No fit in the prompt budget"}
        query_engine.hybrid_search.return_value = [used, dropped]
        query_engine.build_prompt_plan.side_effect = None
        query_engine.build_prompt_plan.return_value = PromptPlan(
            "system", "user", used_chunks=[used], dropped_chunks=[dropped]
        )
        answer = "SDMX is a standard [[1] Fuente: SDMX_Glossary | Líneas: 1-10]."
        query_engine.generate_response.return_value = answer
        result = EvalRunner().run_single(_make_sample())

        assert result.answer == answer
        assert result.answer_for_eval == "SDMX is a standard."
        assert result.contexts == [used["text"]]
        assert result.context_metadata == [
            {"chunk_id": "chunk_abc", "doc_id": "SDMX_Glossary", "heading_path": "## Glossary", "rerank_score": 0.9}
        ]
        assert result.citations == [
            {"chunk_id": "chunk_abc", "doc_id": "SDMX_Glossary", "lines": "1-10", "status": "VALID"}
        ]
        query_engine.verify_and_score.assert_called_once_with(answer, [used], [0.9], enable_consistency_check=True)

    def test_run_single_captures_trust_score(self):
        runner = EvalRunner()
        result = runner.run_single(_make_sample())
        assert result.trust_score == pytest.approx(0.85)
        assert result.trust_level == "HIGH"

    def test_run_single_records_latency_in_milliseconds(self):
        with patch.object(e2e_runner, "time") as clock:
            clock.monotonic.side_effect = [10.0, 10.125]
            result = EvalRunner().run_single(_make_sample())
        assert result.latency_ms == 125

    def test_run_single_no_error_on_success(self):
        runner = EvalRunner()
        result = runner.run_single(_make_sample())
        assert result.error is None

    @pytest.mark.parametrize("rerank_top_k", [8, 0, -1])
    def test_run_single_verifies_empty_context_without_generating(self, rerank_top_k, monkeypatch):
        monkeypatch.setattr(config, "ENABLE_CONSISTENCY_CHECK", False)
        query_engine.hybrid_search.return_value = (
            [] if rerank_top_k == 8 else [_mock_chunk(), {**_mock_chunk(), "chunk_id": "other"}]
        )

        result = EvalRunner(rerank_top_k=rerank_top_k).run_single(_make_sample())

        assert result.error is None
        assert result.answer == ""
        assert result.contexts == []
        assert result.trust_score == pytest.approx(0.85)
        query_engine.generate_response.assert_not_called()
        query_engine.verify_and_score.assert_called_once_with("", [], [], enable_consistency_check=True)

    def test_run_single_verifies_empty_llm_response(self):
        query_engine.generate_response.return_value = ""

        result = EvalRunner().run_single(_make_sample())

        assert result.error is None
        assert result.answer == ""
        assert result.contexts == [_mock_chunk()["text"]]
        query_engine.verify_and_score.assert_called_once_with("", [_mock_chunk()], [0.9], enable_consistency_check=True)

    def test_run_single_deduplicates_missing_and_repeated_chunk_ids(self):
        sample = _make_sample()
        first_unkeyed = {"text": "First chunk without an ID"}
        second_unkeyed = {"chunk_id": None, "text": "Second chunk without an ID"}
        first_keyed = _mock_chunk()
        second_keyed = {**first_keyed, "text": "Another copy of the same chunk"}

        with (
            patch(
                "rag_lab.query_engine.hybrid_search",
                return_value=[first_unkeyed, first_keyed, second_unkeyed, second_keyed],
            ),
            patch("rag_lab.query_engine.rerank", return_value=[]) as rerank,
        ):
            runner = EvalRunner()
            result = runner.run_single(sample)

        assert result.error is None
        rerank.assert_called_once_with(
            sample.question, [first_unkeyed, first_keyed], top_k=runner.rerank_top_k, device=runner.rerank_device
        )

    def test_run_single_captures_error_on_llm_failure(self):
        with patch.object(query_engine, "generate_response") as gr:
            gr.side_effect = Exception("LLM timeout")
            runner = EvalRunner()
            result = runner.run_single(_make_sample())
        assert result.error is not None
        assert "LLM timeout" in result.error
        assert result.answer == ""


class TestRunEval:
    def test_run_eval_writes_jsonl(self, tmp_path):
        out = tmp_path / "test_run.jsonl"
        samples = [_make_sample("q001"), _make_sample("q002", "Second question")]
        run_eval(samples, output_path=out)

        lines = out.read_text().strip().split("\n")
        assert len(lines) == 2

    def test_run_eval_never_reads_or_writes_query_cache_when_globally_enabled(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "QUERY_CACHE_ENABLED", True)
        cache = Mock(spec=query_cache.QueryCache)
        cache.get.return_value = None
        out = tmp_path / "without-cache.jsonl"

        with (
            patch.object(query_cache, "get_cache", return_value=cache) as get_cache,
            patch.object(query_cache, "get_corpus_fingerprint", return_value="corpus") as get_fingerprint,
        ):
            run_eval([_make_sample("first"), _make_sample("second")], output_path=out)

        rows = [json.loads(line) for line in out.read_text().splitlines()]
        assert [(row["query_id"], row["error"]) for row in rows] == [("first", None), ("second", None)]
        assert query_engine.hybrid_search.call_count == 2
        get_fingerprint.assert_not_called()
        get_cache.assert_not_called()
        cache.get.assert_not_called()
        cache.set.assert_not_called()

    def test_run_eval_output_schema(self, tmp_path):
        out = tmp_path / "test_run.jsonl"
        run_eval([_make_sample()], output_path=out)

        row = json.loads(out.read_text().strip())
        required = {
            "query_id",
            "question",
            "language",
            "category",
            "answer",
            "answer_for_eval",
            "contexts",
            "context_metadata",
            "citations",
            "trust_score",
            "trust_level",
            "latency_ms",
            "expected_answer",
            "expected_doc_ids",
            "doc_relevance",
            "error",
            "prompt_strategy",
            "query_type",
            "n_used_chunks",
            "n_dropped_chunks",
            "prompt_tokens",
            "output_tokens",
        }
        assert required == set(row.keys())

    def test_run_eval_creates_parent_dirs(self, tmp_path):
        out = tmp_path / "nested" / "deep" / "run.jsonl"
        run_eval([_make_sample()], output_path=out)
        assert out.exists()

    def test_run_eval_partial_run_preserved(self, tmp_path):
        """If a query fails mid-run, previous lines are not lost."""
        out = tmp_path / "partial.jsonl"
        samples = [_make_sample("q001"), _make_sample("q002"), _make_sample("q003")]
        query_engine.generate_response.side_effect = ["first", RuntimeError("simulated failure"), "last"]
        run_eval(samples, output_path=out)

        lines = [json.loads(line) for line in out.read_text().strip().split("\n")]
        assert [(row["answer"], row["error"]) for row in lines] == [
            ("first", None),
            ("", "simulated failure"),
            ("last", None),
        ]

    def test_run_eval_propagates_prompt_strategy_and_context_window_and_telemetry(self, tmp_path):
        used = _mock_chunk()
        dropped = {**used, "chunk_id": "dropped_1"}
        query_engine.hybrid_search.return_value = [used, dropped]
        query_engine.build_prompt_plan.side_effect = None
        query_engine.build_prompt_plan.return_value = PromptPlan(
            "sys", "usr", used_chunks=[used], dropped_chunks=[dropped], prompt_tokens=321, output_tokens=640
        )

        out = tmp_path / "ab_run.jsonl"
        run_eval(
            [_make_sample("q001", "How to configure SDMX?")],
            output_path=out,
            prompt_strategy="e8",
            context_window=32768,
        )

        bp_kwargs = query_engine.build_prompt_plan.call_args.kwargs
        assert bp_kwargs["window"] == 32768
        assert "DIRECTIVAS E8" in bp_kwargs["system_prompt"]
        assert query_engine.generate_response.call_args.kwargs["context_window"] == 32768

        row = json.loads(out.read_text().strip())
        assert row["prompt_strategy"] == "e8"
        assert row["query_type"] == "procedural"
        assert row["n_used_chunks"] == 1
        assert row["n_dropped_chunks"] == 1
        assert row["prompt_tokens"] == 321
        assert row["output_tokens"] == 640
