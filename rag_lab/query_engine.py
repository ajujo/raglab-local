"""Shared RAG query execution engine (CLI, chat, and evaluation).

Orchestrates query processing, embedding, hybrid retrieval, deduplication,
optional reranking, budgeted prompt construction, LLM generation, and
verification without any Typer or Rich dependencies.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, cast

import rag_lab.cache.query_cache as _query_cache
import rag_lab.config as _config
from rag_lab.cache.query_cache import CorpusFingerprintError, QueryCache
from rag_lab.embedding.encoder import encode_chunks
from rag_lab.generation.llm_client import generate_response
from rag_lab.generation.prompt_builder import PromptPlan, build_prompt_plan
from rag_lab.generation.prompt_profiles import PromptStrategy, resolve_prompt_spec
from rag_lab.performance.timer import PhaseTimer
from rag_lab.retrieval.hybrid_search import hybrid_search
from rag_lab.retrieval.query_processor import process_query
from rag_lab.retrieval.reranker import rerank
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.fts_store import FTSStore
from rag_lab.storage.vector_store import VectorStore
from rag_lab.verification.pipeline import VerificationResult, verify_and_score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryRequest:
    """Configuration for a single RAG query execution."""

    question: str
    hyde: bool = False
    rewrite: bool = False
    fast: bool = False
    retrieval_top_k: int | None = None
    rerank_top_k: int | None = None
    context_top_k: int | None = None
    rerank_candidate_limit: int = 20
    doc_ids: Sequence[str] | None = None
    embedding_device: str | None = None
    reranker_device: str | None = None
    temperature: float | None = None
    prompt_strategy: str | None = None
    context_window: int | None = None
    use_cache: bool = True
    cache_namespace: str = "cli"
    cache_variant: str | None = None
    cache_filters: dict[str, Any] | None = None
    profile: bool = False
    enable_consistency_check: bool | None = None
    verify_on_empty_retrieval: bool = False
    verify_on_empty_response: bool = False
    empty_response_fallback: str | None = None
    raise_on_verification_error: bool = True


@dataclass(frozen=True)
class QueryStores:
    """Initialized store instances (and optional cache override) for a query."""

    vector_store: VectorStore
    fts_store: FTSStore
    doc_store: DocStore
    cache: QueryCache | None = None


@dataclass
class QueryResult:
    """Structured output of a RAG query execution."""

    question: str
    response: str = ""
    chunks: list[dict[str, Any]] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    prompt_plan: PromptPlan | None = None
    query_type: str | None = None
    prompt_strategy: str | None = None
    verification: VerificationResult | None = None
    verification_error: Exception | None = None
    cache_hit: bool = False
    cache_key: str | None = None
    corpus_fingerprint: str | None = None
    phase_durations: dict[str, float] = field(default_factory=dict)


@contextmanager
def _timed_phase(timer: PhaseTimer, phase: str, enabled: bool) -> Iterator[None]:
    """Measure a pipeline phase only when profiling is enabled."""
    if not enabled:
        yield
        return
    timer.start(phase)
    try:
        yield
    finally:
        if timer._current_phase == phase:
            timer.stop()


def _resolve_cache_filters(
    doc_ids: Sequence[str] | None,
    cache_filters: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Build deterministic cache filters while preserving None vs {} distinction."""
    if doc_ids is None and cache_filters is None:
        return None
    resolved: dict[str, Any] = dict(cache_filters) if cache_filters is not None else {}
    if doc_ids is not None and "doc_ids" not in resolved:
        resolved["doc_ids"] = sorted(doc_ids)
    return resolved


def _deduplicate_chunks(chunks: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate chunks by chunk_id (including None/missing), preserving order."""
    seen: set[Any] = set()
    unique: list[dict[str, Any]] = []
    for chunk in chunks:
        cid = chunk.get("chunk_id")
        if cid not in seen:
            seen.add(cid)
            unique.append(chunk)
    return unique


def _extract_retrieval_score(chunk: dict[str, Any]) -> float:
    """Return the highest-priority retrieval/rerank score available on a chunk."""
    for key in ("rerank_score", "rrf_score", "score"):
        val = chunk.get(key)
        if val is not None:
            return float(val)
    return 0.5


def run_query(request: QueryRequest, stores: QueryStores) -> QueryResult:
    """Execute the full RAG retrieval, generation, and verification pipeline."""
    eff_strategy: PromptStrategy = (
        cast(PromptStrategy, request.prompt_strategy) if request.prompt_strategy is not None else "baseline"
    )
    prompt_spec = resolve_prompt_spec(request.question, strategy=eff_strategy)
    eff_retrieval_top_k = request.retrieval_top_k if request.retrieval_top_k is not None else _config.RETRIEVAL_TOP_K
    eff_rerank_top_k = request.rerank_top_k if request.rerank_top_k is not None else _config.RERANK_TOP_K
    eff_context_top_k = request.context_top_k if request.context_top_k is not None else eff_rerank_top_k
    eff_embedding_device = request.embedding_device or _config.EMBEDDING_DEVICE
    eff_reranker_device = request.reranker_device or _config.RERANKER_DEVICE
    eff_doc_ids = list(request.doc_ids) if request.doc_ids is not None else None
    eff_consistency = (
        _config.ENABLE_CONSISTENCY_CHECK
        if request.enable_consistency_check is None
        else request.enable_consistency_check
    )
    effective_use_cache = bool(request.use_cache and _config.QUERY_CACHE_ENABLED)
    timer = PhaseTimer()

    cache_hit = False
    cache_key: str | None = None
    corpus_fp: str | None = None
    unique_results: list[dict[str, Any]] = []
    cache_client: QueryCache | None = None

    if effective_use_cache:
        try:
            conn = stores.doc_store._conn
            if conn is None:
                raise CorpusFingerprintError("DocStore connection is unavailable")
            corpus_fp = _query_cache.get_corpus_fingerprint(conn)
        except Exception as exc:
            logger.warning("Query cache bypassed: corpus fingerprint unavailable (%s)", exc)
            effective_use_cache = False
            corpus_fp = None
        else:
            effective_filters = _resolve_cache_filters(eff_doc_ids, request.cache_filters)
            cache_key = _query_cache.make_cache_key(
                request.question,
                namespace=request.cache_namespace,
                variant=request.cache_variant,
                filters=effective_filters,
                top_k=eff_retrieval_top_k,
                fast=request.fast,
                reranking=not request.fast,
                hyde_enabled=request.hyde,
                rewrite=request.rewrite,
                embedding_device=eff_embedding_device,
                reranker_device=eff_reranker_device,
                corpus_fingerprint=corpus_fp,
            )
            cache_client = stores.cache if stores.cache is not None else _query_cache.get_cache()
            cached = cache_client.get(cache_key, corpus_fp)
            if cached is not None:
                unique_results = cached
                cache_hit = True

    if not cache_hit:
        with _timed_phase(timer, "query_processing", request.profile):
            queries = process_query(
                request.question,
                use_hyde=request.hyde,
                use_rewriting=request.rewrite,
            )

        all_query_data: list[tuple[Any, dict[int, float]]] = []
        with _timed_phase(timer, "embedding", request.profile):
            for q in queries:
                dense_emb, sparse_dict = encode_chunks(
                    [{"text": q["text"]}],
                    batch_size=1,
                    device=eff_embedding_device,
                )
                query_dense = dense_emb[0]
                query_sparse: dict[int, float] = {}
                if q.get("use_for_sparse", True) and sparse_dict:
                    first_sparse = next(iter(sparse_dict.values()), None)
                    if isinstance(first_sparse, dict):
                        query_sparse = first_sparse
                all_query_data.append((query_dense, query_sparse))

        all_results: list[dict[str, Any]] = []
        with _timed_phase(timer, "hybrid_search", request.profile):
            for query_dense, query_sparse in all_query_data:
                results = hybrid_search(
                    request.question,
                    stores.vector_store,
                    stores.doc_store,
                    stores.fts_store,
                    query_dense=query_dense,
                    query_sparse=query_sparse,
                    top_k=eff_retrieval_top_k,
                    doc_ids=eff_doc_ids,
                )
                all_results.extend(results)

        if eff_doc_ids is not None:
            allowed_docs = set(eff_doc_ids)
            all_results = [r for r in all_results if r.get("doc_id") in allowed_docs]

        unique_results = _deduplicate_chunks(all_results)

        if not request.fast and unique_results:
            with _timed_phase(timer, "reranking", request.profile):
                unique_results = rerank(
                    request.question,
                    unique_results[: request.rerank_candidate_limit],
                    top_k=eff_rerank_top_k,
                    device=eff_reranker_device,
                )

        if effective_use_cache and unique_results and cache_key is not None and corpus_fp is not None:
            norm_q = " ".join(request.question.strip().lower().split())
            active_cache = cache_client or stores.cache or _query_cache.get_cache()
            active_cache.set(cache_key, corpus_fp, unique_results, query_norm=norm_q)

    prompt_plan: PromptPlan | None = None
    effective_chunks: list[dict[str, Any]] = []
    response = ""
    verification: VerificationResult | None = None
    verification_error: Exception | None = None

    if not unique_results:
        if request.verify_on_empty_retrieval:
            verify_empty_kwargs: dict[str, Any] = {
                "enable_consistency_check": eff_consistency,
            }
            if request.context_window is not None:
                verify_empty_kwargs["context_window"] = request.context_window
            with _timed_phase(timer, "verification", request.profile):
                try:
                    verification = verify_and_score(
                        "",
                        [],
                        [],
                        **verify_empty_kwargs,
                    )
                except Exception as exc:
                    if request.raise_on_verification_error:
                        raise
                    verification_error = exc
                    logger.warning("Verification layer failed: %s", exc)
    else:
        plan_kwargs: dict[str, Any] = {}
        if request.prompt_strategy is not None:
            plan_kwargs["system_prompt"] = prompt_spec.system_prompt
            plan_kwargs["user_prompt_template"] = prompt_spec.user_prompt_template
        if request.context_window is not None:
            plan_kwargs["window"] = request.context_window

        prompt_plan = build_prompt_plan(
            request.question,
            unique_results[:eff_context_top_k],
            **plan_kwargs,
        )
        effective_chunks = list(prompt_plan.used_chunks)

        gen_kwargs: dict[str, Any] = {
            "prompt_tokens": prompt_plan.prompt_tokens,
            "total_max_tokens": prompt_plan.output_tokens,
        }
        if request.temperature is not None:
            gen_kwargs["temperature"] = request.temperature
        if request.context_window is not None:
            gen_kwargs["context_window"] = request.context_window

        with _timed_phase(timer, "llm_generation", request.profile):
            response = generate_response(
                prompt_plan.system,
                prompt_plan.user,
                **gen_kwargs,
            )

        if bool(response) or request.verify_on_empty_response:
            text_to_verify = response if response else (request.empty_response_fallback or "")
            retrieval_scores = [_extract_retrieval_score(c) for c in effective_chunks]
            verify_kwargs: dict[str, Any] = {
                "enable_consistency_check": eff_consistency,
            }
            if request.context_window is not None:
                verify_kwargs["context_window"] = request.context_window
            with _timed_phase(timer, "verification", request.profile):
                try:
                    verification = verify_and_score(
                        text_to_verify,
                        effective_chunks,
                        retrieval_scores,
                        **verify_kwargs,
                    )
                except Exception as exc:
                    if request.raise_on_verification_error:
                        raise
                    verification_error = exc
                    logger.warning("Verification layer failed: %s", exc)

    return QueryResult(
        question=request.question,
        response=response,
        chunks=effective_chunks,
        retrieved_chunks=unique_results,
        prompt_plan=prompt_plan,
        query_type=prompt_spec.query_type.value,
        prompt_strategy=prompt_spec.strategy,
        verification=verification,
        verification_error=verification_error,
        cache_hit=cache_hit,
        cache_key=cache_key,
        corpus_fingerprint=corpus_fp,
        phase_durations=timer.get_all_durations() if request.profile else {},
    )
