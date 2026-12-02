"""Offline unit tests for rag_lab.query_engine."""

from __future__ import annotations

import ast
import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import rag_lab.cache.query_cache as qc
import rag_lab.config as cfg
import rag_lab.query_engine as qe
from rag_lab.cache.query_cache import CorpusFingerprintError, QueryCache
from rag_lab.exceptions import LLMContextOverflowError
from rag_lab.generation.prompt_builder import PromptPlan
from rag_lab.query_engine import QueryRequest, QueryResult, QueryStores, run_query
from rag_lab.storage.docstore import DocStore


def _make_chunk(
    chunk_id: str | None = "c1",
    doc_id: str = "doc_a",
    *,
    rerank_score: float | None = 0.9,
    rrf_score: float | None = 0.7,
    score: float | None = None,
) -> dict:
    chunk: dict = {
        "doc_id": doc_id,
        "text": f"Text for {chunk_id or 'unkeyed'}",
        "heading_path": "## Section",
        "line_start": 1,
        "line_end": 5,
    }
    if chunk_id is not None:
        chunk["chunk_id"] = chunk_id
    if rerank_score is not None:
        chunk["rerank_score"] = rerank_score
    if rrf_score is not None:
        chunk["rrf_score"] = rrf_score
    if score is not None:
        chunk["score"] = score
    return chunk


def _make_verification(response: str = "Verified answer.") -> MagicMock:
    ver = MagicMock()
    ver.response = response
    return ver


def _make_stores(tmp_path: Path, *, cache: QueryCache | None = None) -> tuple[QueryStores, DocStore]:
    doc_store = DocStore(db_path=tmp_path / "docstore.sqlite")
    doc_store.initialize()
    stores = QueryStores(
        vector_store=MagicMock(),
        fts_store=MagicMock(),
        doc_store=doc_store,
        cache=cache,
    )
    return stores, doc_store


def test_no_typer_rich_or_print_dependencies() -> None:
    module_path = Path(qe.__file__)
    tree = ast.parse(module_path.read_text(encoding="utf-8"))

    imported: set[str] = set()
    print_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            print_calls += 1

    assert "typer" not in imported
    assert "rich" not in imported
    assert print_calls == 0


def test_standard_pipeline_happy_path(tmp_path: Path) -> None:
    cache = QueryCache(db_path=tmp_path / "cache.sqlite")
    cache.initialize()
    stores, doc_store = _make_stores(tmp_path, cache=cache)
    chunk = _make_chunk("c1", "doc_a", rerank_score=0.88)
    plan = PromptPlan(
        system="sys",
        user="usr",
        used_chunks=[chunk],
        dropped_chunks=[],
        prompt_tokens=42,
        output_tokens=256,
    )
    verification = _make_verification("SDMX is a data exchange standard. [1]")

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "What is SDMX?", "type": "original"}]) as pq,
            patch.object(qe, "encode_chunks", return_value=([[0.1, 0.2]], {"0": {1: 0.8}})) as ec,
            patch.object(qe, "hybrid_search", return_value=[chunk]) as hs,
            patch.object(qe, "rerank", return_value=[chunk]) as rr,
            patch.object(qe, "build_prompt_plan", return_value=plan) as bp,
            patch.object(qe, "generate_response", return_value="SDMX is a data exchange standard. [1]") as gr,
            patch.object(qe, "verify_and_score", return_value=verification) as vs,
        ):
            req = QueryRequest(
                question="What is SDMX?",
                embedding_device="cpu",
                reranker_device="cpu",
                temperature=0.0,
                retrieval_top_k=12,
                rerank_top_k=4,
            )
            result = run_query(req, stores)

        assert isinstance(result, QueryResult)
        assert result.question == "What is SDMX?"
        assert result.response == "SDMX is a data exchange standard. [1]"
        assert result.chunks == [chunk]
        assert result.retrieved_chunks == [chunk]
        assert result.prompt_plan is plan
        assert result.verification is verification
        assert result.verification_error is None
        assert result.cache_hit is False
        assert result.cache_key is not None
        assert result.corpus_fingerprint is not None
        assert result.phase_durations == {}

        pq.assert_called_once_with("What is SDMX?", use_hyde=False, use_rewriting=False)
        ec.assert_called_once_with([{"text": "What is SDMX?"}], batch_size=1, device="cpu")
        hs.assert_called_once()
        assert hs.call_args.kwargs["top_k"] == 12
        rr.assert_called_once_with("What is SDMX?", [chunk], top_k=4, device="cpu")
        bp.assert_called_once_with("What is SDMX?", [chunk])
        gr.assert_called_once_with("sys", "usr", prompt_tokens=42, total_max_tokens=256, temperature=0.0)
        vs.assert_called_once_with(
            "SDMX is a data exchange standard. [1]",
            [chunk],
            [0.88],
            enable_consistency_check=cfg.ENABLE_CONSISTENCY_CHECK,
        )
    finally:
        cache.close()
        doc_store.close()


def test_use_for_sparse_false_clears_sparse_vector(tmp_path: Path) -> None:
    stores, doc_store = _make_stores(tmp_path)
    queries = [
        {"text": "original query", "type": "original"},
        {"text": "hypothetical passage", "type": "hyde", "use_for_sparse": False},
    ]

    def fake_encode(chunks: list[dict], **kwargs: object) -> tuple[list[list[float]], dict[str, dict[int, float]]]:
        text = chunks[0]["text"]
        return [[1.0 if "original" in text else 2.0]], {"0": {7: 0.9}}

    try:
        with (
            patch.object(qe, "process_query", return_value=queries),
            patch.object(qe, "encode_chunks", side_effect=fake_encode),
            patch.object(qe, "hybrid_search", return_value=[]) as hs,
        ):
            run_query(
                QueryRequest(question="What is SDMX?", hyde=True, use_cache=False),
                stores,
            )

        assert hs.call_count == 2
        assert hs.call_args_list[0].kwargs["query_sparse"] == {7: 0.9}
        assert hs.call_args_list[1].kwargs["query_sparse"] == {}
    finally:
        doc_store.close()


def test_deduplication_by_chunk_id_including_none(tmp_path: Path) -> None:
    stores, doc_store = _make_stores(tmp_path)
    first_unkeyed = {"doc_id": "doc_a", "text": "first unkeyed"}
    first_keyed = _make_chunk("c1", "doc_a")
    second_unkeyed = {"chunk_id": None, "doc_id": "doc_a", "text": "second unkeyed"}
    duplicate_keyed = _make_chunk("c1", "doc_a")
    duplicate_keyed["text"] = "duplicate c1"

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(
                qe,
                "hybrid_search",
                return_value=[first_unkeyed, first_keyed, second_unkeyed, duplicate_keyed],
            ),
            patch.object(qe, "rerank", return_value=[]) as rr,
        ):
            result = run_query(
                QueryRequest(
                    question="q",
                    use_cache=False,
                    rerank_top_k=5,
                    reranker_device="cpu",
                ),
                stores,
            )

        rr.assert_called_once_with(
            "q",
            [first_unkeyed, first_keyed],
            top_k=5,
            device="cpu",
        )
        assert result.retrieved_chunks == []
    finally:
        doc_store.close()


def test_doc_ids_forwarded_and_post_filtered(tmp_path: Path) -> None:
    stores, doc_store = _make_stores(tmp_path)
    chunk_a = _make_chunk("c1", "doc_a")
    chunk_b = _make_chunk("c2", "doc_b")
    chunk_c = _make_chunk("c3", "doc_c")

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk_a, chunk_c, chunk_b]) as hs,
            patch.object(qe, "rerank", side_effect=lambda q, chunks, **kw: chunks) as rr,
            patch.object(
                qe,
                "build_prompt_plan",
                side_effect=lambda q, chunks: PromptPlan(
                    "s", "u", used_chunks=chunks, prompt_tokens=1, output_tokens=5
                ),
            ),
            patch.object(qe, "generate_response", return_value="ok"),
            patch.object(qe, "verify_and_score", return_value=_make_verification("ok")),
        ):
            result = run_query(
                QueryRequest(question="q", doc_ids=["doc_b", "doc_a"], use_cache=False),
                stores,
            )

        assert hs.call_args.kwargs["doc_ids"] == ["doc_b", "doc_a"]
        assert rr.call_args.args[1] == [chunk_a, chunk_b]
        assert result.chunks == [chunk_a, chunk_b]

        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk_a]) as hs_empty,
            patch.object(qe, "generate_response") as gr_empty,
        ):
            empty_result = run_query(
                QueryRequest(question="q", doc_ids=[], use_cache=False),
                stores,
            )

        assert hs_empty.call_args.kwargs["doc_ids"] == []
        assert empty_result.retrieved_chunks == []
        assert empty_result.chunks == []
        gr_empty.assert_not_called()
    finally:
        doc_store.close()


def test_fast_mode_skips_rerank_and_uses_rrf_score(tmp_path: Path) -> None:
    stores, doc_store = _make_stores(tmp_path)
    c_rrf = _make_chunk("c1", rerank_score=None, rrf_score=0.61)
    c_score = _make_chunk("c2", rerank_score=None, rrf_score=None, score=0.42)
    c_default = _make_chunk("c3", rerank_score=None, rrf_score=None, score=None)
    chunks = [c_rrf, c_score, c_default]

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=chunks),
            patch.object(qe, "rerank") as rr,
            patch.object(
                qe,
                "build_prompt_plan",
                side_effect=lambda q, c: PromptPlan("s", "u", used_chunks=c, prompt_tokens=1, output_tokens=5),
            ),
            patch.object(qe, "generate_response", return_value="answer"),
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")) as vs,
        ):
            result = run_query(
                QueryRequest(question="q", fast=True, profile=True, use_cache=False),
                stores,
            )

        rr.assert_not_called()
        assert vs.call_args.args[2] == [0.61, 0.42, 0.5]
        assert "reranking" not in result.phase_durations
        assert set(result.phase_durations) == {
            "query_processing",
            "embedding",
            "hybrid_search",
            "llm_generation",
            "verification",
        }
    finally:
        doc_store.close()


def test_prompt_plan_budget_enforces_rag08_effective_chunks(tmp_path: Path) -> None:
    stores, doc_store = _make_stores(tmp_path)
    c1 = _make_chunk("c1", rerank_score=0.95)
    c2 = _make_chunk("c2", rerank_score=0.40)
    plan = PromptPlan(
        system="sys",
        user="usr",
        used_chunks=[c1],
        dropped_chunks=[c2],
        prompt_tokens=100,
        output_tokens=300,
    )

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[c1, c2]),
            patch.object(qe, "rerank", return_value=[c1, c2]),
            patch.object(qe, "build_prompt_plan", return_value=plan),
            patch.object(qe, "generate_response", return_value="answer") as gr,
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")) as vs,
        ):
            result = run_query(QueryRequest(question="q", use_cache=False), stores)

        assert result.chunks == [c1]
        assert result.retrieved_chunks == [c1, c2]
        gr.assert_called_once_with("sys", "usr", prompt_tokens=100, total_max_tokens=300)
        vs.assert_called_once_with(
            "answer",
            [c1],
            [0.95],
            enable_consistency_check=cfg.ENABLE_CONSISTENCY_CHECK,
        )

        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[c1]),
            patch.object(qe, "rerank", return_value=[c1]),
            patch.object(
                qe,
                "build_prompt_plan",
                side_effect=LLMContextOverflowError("too large", required_tokens=9000, budget_tokens=7400, window=8192),
            ),
        ):
            with pytest.raises(LLMContextOverflowError):
                run_query(QueryRequest(question="q", use_cache=False), stores)
    finally:
        doc_store.close()


def test_profile_records_phase_durations_on_miss_and_hit(tmp_path: Path) -> None:
    cache = QueryCache(db_path=tmp_path / "cache.sqlite")
    cache.initialize()
    stores, doc_store = _make_stores(tmp_path, cache=cache)
    chunk = _make_chunk("c1")
    plan = PromptPlan("s", "u", used_chunks=[chunk], prompt_tokens=10, output_tokens=20)

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk]),
            patch.object(qe, "rerank", return_value=[chunk]),
            patch.object(qe, "build_prompt_plan", return_value=plan),
            patch.object(qe, "generate_response", return_value="answer"),
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")),
        ):
            miss_result = run_query(QueryRequest(question="q", profile=True), stores)
            hit_result = run_query(QueryRequest(question="q", profile=True), stores)

        assert miss_result.cache_hit is False
        assert set(miss_result.phase_durations) == {
            "query_processing",
            "embedding",
            "hybrid_search",
            "reranking",
            "llm_generation",
            "verification",
        }
        assert hit_result.cache_hit is True
        assert set(hit_result.phase_durations) == {"llm_generation", "verification"}
    finally:
        cache.close()
        doc_store.close()


def test_cache_hit_namespace_and_filters_isolation(tmp_path: Path) -> None:
    cache = QueryCache(db_path=tmp_path / "cache.sqlite")
    cache.initialize()
    stores, doc_store = _make_stores(tmp_path, cache=cache)
    chunk_a = _make_chunk("c1", "doc_a")
    chunk_b = _make_chunk("c2", "doc_b")

    def fake_search(*args: object, doc_ids: list[str] | None = None, **kwargs: object) -> list[dict]:
        if doc_ids == ["doc_b"]:
            return [chunk_b]
        return [chunk_a]

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]) as pq,
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", side_effect=fake_search) as hs,
            patch.object(qe, "rerank", side_effect=lambda q, chunks, **kw: chunks),
            patch.object(
                qe,
                "build_prompt_plan",
                side_effect=lambda q, chunks: PromptPlan(
                    "s", "u", used_chunks=chunks, prompt_tokens=1, output_tokens=5
                ),
            ),
            patch.object(qe, "generate_response", return_value="answer") as gr,
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")) as vs,
        ):
            r1 = run_query(QueryRequest(question="q", cache_namespace="cli"), stores)
            r2 = run_query(QueryRequest(question="q", cache_namespace="cli"), stores)
            assert r1.cache_hit is False
            assert r2.cache_hit is True
            assert r2.cache_key == r1.cache_key
            assert pq.call_count == 1
            assert hs.call_count == 1
            assert gr.call_count == 2
            assert vs.call_count == 2

            r_chat = run_query(QueryRequest(question="q", cache_namespace="chat"), stores)
            assert r_chat.cache_hit is False
            assert r_chat.cache_key != r1.cache_key

            r_doc_a = run_query(
                QueryRequest(question="q", cache_namespace="chat", doc_ids=["doc_a"]),
                stores,
            )
            r_doc_b = run_query(
                QueryRequest(question="q", cache_namespace="chat", doc_ids=["doc_b"]),
                stores,
            )
            assert r_doc_a.cache_hit is False
            assert r_doc_b.cache_hit is False
            assert len({r_chat.cache_key, r_doc_a.cache_key, r_doc_b.cache_key}) == 3

            r_ab_1 = run_query(
                QueryRequest(question="q", cache_namespace="chat", doc_ids=["doc_b", "doc_a"]),
                stores,
            )
            r_ab_2 = run_query(
                QueryRequest(question="q", cache_namespace="chat", doc_ids=["doc_a", "doc_b"]),
                stores,
            )
            assert r_ab_1.cache_hit is False
            assert r_ab_2.cache_hit is True
            assert r_ab_1.cache_key == r_ab_2.cache_key

            r_empty_filter = run_query(
                QueryRequest(question="q", cache_namespace="custom", cache_filters={}),
                stores,
            )
            r_none_filter = run_query(
                QueryRequest(question="q", cache_namespace="custom", cache_filters=None),
                stores,
            )
            assert r_empty_filter.cache_key != r_none_filter.cache_key

        with (
            patch.object(cache, "get", wraps=cache.get) as get_spy,
            patch.object(cache, "set", wraps=cache.set) as set_spy,
            patch.object(qc, "get_corpus_fingerprint") as fp_spy,
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk_a]),
            patch.object(qe, "rerank", return_value=[chunk_a]),
            patch.object(
                qe,
                "build_prompt_plan",
                side_effect=lambda q, chunks: PromptPlan(
                    "s", "u", used_chunks=chunks, prompt_tokens=1, output_tokens=5
                ),
            ),
            patch.object(qe, "generate_response", return_value="answer"),
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")),
        ):
            r_no_cache = run_query(QueryRequest(question="q", use_cache=False), stores)
            assert r_no_cache.cache_hit is False
            assert fp_spy.call_count == 0
            assert get_spy.call_count == 0
            assert set_spy.call_count == 0

            with patch.object(cfg, "QUERY_CACHE_ENABLED", False):
                r_cfg_off = run_query(QueryRequest(question="q", use_cache=True), stores)
            assert r_cfg_off.cache_hit is False
            assert fp_spy.call_count == 0
            assert get_spy.call_count == 0
            assert set_spy.call_count == 0

        with (
            patch.object(cache, "set", wraps=cache.set) as set_spy_empty,
            patch.object(qe, "process_query", return_value=[{"text": "empty", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[]),
        ):
            r_empty = run_query(QueryRequest(question="empty query"), stores)
            assert r_empty.retrieved_chunks == []
            assert set_spy_empty.call_count == 0
    finally:
        cache.close()
        doc_store.close()


def test_corpus_fingerprint_error_and_closed_docstore_bypass_cache(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    cache = QueryCache(db_path=tmp_path / "cache.sqlite")
    cache.initialize()
    stores, doc_store = _make_stores(tmp_path, cache=cache)
    chunk = _make_chunk("c1")
    plan = PromptPlan("s", "u", used_chunks=[chunk], prompt_tokens=1, output_tokens=5)

    try:
        with (
            caplog.at_level(logging.WARNING, logger="rag_lab.query_engine"),
            patch.object(cache, "get", wraps=cache.get) as get_spy,
            patch.object(cache, "set", wraps=cache.set) as set_spy,
            patch.object(qc, "get_corpus_fingerprint", side_effect=CorpusFingerprintError("db unreadable")),
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk]),
            patch.object(qe, "rerank", return_value=[chunk]),
            patch.object(qe, "build_prompt_plan", return_value=plan),
            patch.object(qe, "generate_response", return_value="answer"),
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")),
        ):
            r_fp_err = run_query(QueryRequest(question="q"), stores)

        assert r_fp_err.cache_hit is False
        assert r_fp_err.cache_key is None
        assert r_fp_err.corpus_fingerprint is None
        assert r_fp_err.response == "answer"
        assert get_spy.call_count == 0
        assert set_spy.call_count == 0
        assert "corpus fingerprint unavailable" in caplog.text

        caplog.clear()
        doc_store.close()
        with (
            caplog.at_level(logging.WARNING, logger="rag_lab.query_engine"),
            patch.object(cache, "get", wraps=cache.get) as get_spy2,
            patch.object(cache, "set", wraps=cache.set) as set_spy2,
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk]),
            patch.object(qe, "rerank", return_value=[chunk]),
            patch.object(qe, "build_prompt_plan", return_value=plan),
            patch.object(qe, "generate_response", return_value="answer"),
            patch.object(qe, "verify_and_score", return_value=_make_verification("answer")),
        ):
            r_closed = run_query(QueryRequest(question="q"), stores)

        assert r_closed.cache_hit is False
        assert r_closed.cache_key is None
        assert r_closed.corpus_fingerprint is None
        assert get_spy2.call_count == 0
        assert set_spy2.call_count == 0
        assert "DocStore connection is unavailable" in caplog.text
    finally:
        cache.close()
        doc_store.close()


def test_empty_retrieval_and_empty_response_verification_controls(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stores, doc_store = _make_stores(tmp_path)
    chunk = _make_chunk("c1")
    plan = PromptPlan("s", "u", used_chunks=[chunk], prompt_tokens=1, output_tokens=5)

    try:
        # 1. Empty retrieval controls
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[]),
            patch.object(qe, "verify_and_score", return_value=_make_verification("")) as vs_empty_ret,
        ):
            res_skip = run_query(
                QueryRequest(question="q", use_cache=False, verify_on_empty_retrieval=False),
                stores,
            )
            assert res_skip.verification is None
            vs_empty_ret.assert_not_called()

            res_verify = run_query(
                QueryRequest(
                    question="q",
                    use_cache=False,
                    verify_on_empty_retrieval=True,
                    enable_consistency_check=True,
                ),
                stores,
            )
            assert res_verify.verification is not None
            vs_empty_ret.assert_called_once_with("", [], [], enable_consistency_check=True)

        # 2. Empty response controls + consistency check flag resolution
        with (
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk]),
            patch.object(qe, "rerank", return_value=[chunk]),
            patch.object(qe, "build_prompt_plan", return_value=plan),
            patch.object(qe, "generate_response", return_value=""),
            patch.object(qe, "verify_and_score", return_value=_make_verification("fallback")) as vs_empty_resp,
        ):
            r_no_ver = run_query(
                QueryRequest(question="q", use_cache=False, verify_on_empty_response=False),
                stores,
            )
            assert r_no_ver.verification is None
            vs_empty_resp.assert_not_called()

            with patch.object(cfg, "ENABLE_CONSISTENCY_CHECK", False):
                r_ver_blank = run_query(
                    QueryRequest(question="q", use_cache=False, verify_on_empty_response=True),
                    stores,
                )
            assert r_ver_blank.verification is not None
            assert vs_empty_resp.call_args.args[0] == ""
            assert vs_empty_resp.call_args.kwargs["enable_consistency_check"] is False

            r_ver_fallback = run_query(
                QueryRequest(
                    question="q",
                    use_cache=False,
                    verify_on_empty_response=True,
                    empty_response_fallback="No se pudo generar una respuesta.",
                    enable_consistency_check=True,
                ),
                stores,
            )
            assert r_ver_fallback.verification is not None
            assert vs_empty_resp.call_args.args[0] == "No se pudo generar una respuesta."
            assert vs_empty_resp.call_args.kwargs["enable_consistency_check"] is True

        # 3. Verification exception handling
        with (
            caplog.at_level(logging.WARNING, logger="rag_lab.query_engine"),
            patch.object(qe, "process_query", return_value=[{"text": "q", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk]),
            patch.object(qe, "rerank", return_value=[chunk]),
            patch.object(qe, "build_prompt_plan", return_value=plan),
            patch.object(qe, "generate_response", return_value="raw answer"),
            patch.object(qe, "verify_and_score", side_effect=RuntimeError("verifier down")),
        ):
            with pytest.raises(RuntimeError, match="verifier down"):
                run_query(
                    QueryRequest(question="q", use_cache=False, raise_on_verification_error=True),
                    stores,
                )

            res_captured = run_query(
                QueryRequest(question="q", use_cache=False, raise_on_verification_error=False),
                stores,
            )

        assert res_captured.response == "raw answer"
        assert res_captured.verification is None
        assert isinstance(res_captured.verification_error, RuntimeError)
        assert "verifier down" in str(res_captured.verification_error)
        assert "Verification layer failed" in caplog.text
    finally:
        doc_store.close()


def test_prompt_strategy_and_context_window_propagation(tmp_path: Path) -> None:
    stores, doc_store = _make_stores(tmp_path)
    chunk = _make_chunk("c1", "doc_a")
    plan = PromptPlan(system="sys", user="usr", used_chunks=[chunk], prompt_tokens=120, output_tokens=512)
    verification = _make_verification("Answer [1]")

    try:
        with (
            patch.object(qe, "process_query", return_value=[{"text": "What is SDMX?", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[chunk]),
            patch.object(qe, "rerank", return_value=[chunk]),
            patch.object(qe, "build_prompt_plan", return_value=plan) as bp,
            patch.object(qe, "generate_response", return_value="Answer [1]") as gr,
            patch.object(qe, "verify_and_score", return_value=verification) as vs,
        ):
            res_e8 = run_query(
                QueryRequest(
                    question="What is SDMX?",
                    use_cache=False,
                    prompt_strategy="e8",
                    context_window=32768,
                ),
                stores,
            )
            assert res_e8.query_type == "definition"
            assert res_e8.prompt_strategy == "e8"
            bp_kwargs = bp.call_args.kwargs
            assert bp_kwargs["window"] == 32768
            assert "DIRECTIVAS E8" in bp_kwargs["system_prompt"]
            assert bp_kwargs["user_prompt_template"] == cfg.USER_PROMPT_TEMPLATE
            assert gr.call_args.kwargs["context_window"] == 32768
            assert vs.call_args.kwargs["context_window"] == 32768

            bp.reset_mock()
            gr.reset_mock()
            vs.reset_mock()
            res_default = run_query(
                QueryRequest(question="Compare A vs B", use_cache=False),
                stores,
            )
            assert res_default.query_type == "comparison"
            assert res_default.prompt_strategy == "baseline"
            bp.assert_called_once_with("Compare A vs B", [chunk])
            assert "context_window" not in gr.call_args.kwargs
            assert "context_window" not in vs.call_args.kwargs

        with (
            patch.object(qe, "process_query", return_value=[{"text": "empty", "type": "original"}]),
            patch.object(qe, "encode_chunks", return_value=([[0.1]], {})),
            patch.object(qe, "hybrid_search", return_value=[]),
            patch.object(qe, "verify_and_score", return_value=_make_verification("")) as vs_empty,
        ):
            run_query(
                QueryRequest(
                    question="empty",
                    use_cache=False,
                    verify_on_empty_retrieval=True,
                    context_window=32768,
                ),
                stores,
            )
            assert vs_empty.call_args.kwargs["context_window"] == 32768

            vs_empty.reset_mock()
            run_query(
                QueryRequest(
                    question="empty",
                    use_cache=False,
                    verify_on_empty_retrieval=True,
                ),
                stores,
            )
            assert "context_window" not in vs_empty.call_args.kwargs

        with pytest.raises(ValueError, match="Unknown prompt strategy"):
            run_query(QueryRequest(question="What is SDMX?", use_cache=False, prompt_strategy="unknown"), stores)
    finally:
        doc_store.close()
