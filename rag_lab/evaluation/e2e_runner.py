"""E2E evaluation runner.

Runs the full RAG pipeline for each EvalSample and writes JSONL output
incrementally. Each line is a self-contained EvalResult serialized as JSON.

Design rules (from V1.21_RAGAS_EVAL_PLAN.md):
- Uses the shared query engine.
- Cache is always disabled for reproducibility.
- temperature=0 for deterministic LLM output.
- Errors on individual queries are captured; the run continues.
- Output is written line-by-line so partial runs are preserved.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from rag_lab.config import EMBEDDING_DEVICE, RERANKER_DEVICE
from rag_lab.evaluation.config import (
    EVAL_RERANK_TOP_K,
    EVAL_TEMPERATURE,
    EVAL_TOP_K,
)
from rag_lab.evaluation.eval_utils import strip_inline_citations_for_eval
from rag_lab.evaluation.types import EvalResult, EvalSample
from rag_lab.query_engine import QueryRequest, QueryStores, run_query
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.fts_store import FTSStore
from rag_lab.storage.vector_store import VectorStore

logger = logging.getLogger("rag_lab")


class EvalRunner:
    """Runs EvalSamples through the full RAG pipeline.

    Stores are initialized once and reused across all queries.
    """

    def __init__(
        self,
        embedding_device: str | None = None,
        rerank_device: str | None = None,
        top_k: int = EVAL_TOP_K,
        rerank_top_k: int = EVAL_RERANK_TOP_K,
        temperature: float = EVAL_TEMPERATURE,
        prompt_strategy: str | None = None,
        context_window: int | None = None,
    ):
        self.embedding_device = embedding_device or EMBEDDING_DEVICE
        self.rerank_device = rerank_device or RERANKER_DEVICE
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
        self.temperature = temperature
        self.prompt_strategy = prompt_strategy
        self.context_window = context_window
        self._stores_initialized = False

    def _init_stores(self) -> None:
        if self._stores_initialized:
            return
        self._vector_store = VectorStore()
        self._fts_store = FTSStore()
        self._doc_store = DocStore()
        try:
            self._vector_store.initialize()
            self._fts_store.initialize()
            self._doc_store.initialize()
        except Exception:
            self._close_stores()
            raise
        self._stores_initialized = True
        logger.info("EvalRunner: stores initialized")

    def _close_stores(self) -> None:
        for attr in ("_vector_store", "_doc_store", "_fts_store"):
            store = getattr(self, attr, None)
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()
        self._stores_initialized = False

    def run_single(self, sample: EvalSample) -> EvalResult:
        """Run one sample through the full pipeline.

        Query errors are captured in EvalResult.error.
        """
        self._init_stores()
        t0 = time.monotonic()

        try:
            rerank_top_k = self.rerank_top_k
            context_top_k = rerank_top_k
            # A zero limit previously verified an empty context without generating.
            candidate_limit = 0 if rerank_top_k == 0 else 20
            if rerank_top_k < 0:
                # Combine the two negative slices before the engine decides to generate.
                rerank_top_k *= 2
                context_top_k = candidate_limit

            result = run_query(
                QueryRequest(
                    question=sample.question,
                    hyde=False,
                    rewrite=False,
                    retrieval_top_k=self.top_k,
                    rerank_top_k=rerank_top_k,
                    context_top_k=context_top_k,
                    rerank_candidate_limit=candidate_limit,
                    embedding_device=self.embedding_device,
                    reranker_device=self.rerank_device,
                    temperature=self.temperature,
                    prompt_strategy=self.prompt_strategy,
                    context_window=self.context_window,
                    use_cache=False,
                    verify_on_empty_retrieval=True,
                    verify_on_empty_response=True,
                    enable_consistency_check=True,
                ),
                QueryStores(vector_store=self._vector_store, fts_store=self._fts_store, doc_store=self._doc_store),
            )
            verification = result.verification
            if verification is None:
                raise RuntimeError("Query engine returned no verification for evaluation")
            latency_ms = int((time.monotonic() - t0) * 1000)
            answer = result.response
            top_chunks = result.chunks

            contexts = [c.get("text", "") for c in top_chunks]
            context_metadata = [
                {
                    "chunk_id": c.get("chunk_id", ""),
                    "doc_id": c.get("doc_id", ""),
                    "heading_path": c.get("heading_path", ""),
                    "rerank_score": c.get("rerank_score", c.get("rrf_score", 0.0)),
                }
                for c in top_chunks
            ]
            citations = [
                {
                    "chunk_id": cr.chunk_id,
                    "doc_id": cr.matched_chunk.get("doc_id") if cr.matched_chunk else None,
                    "lines": (
                        f"{cr.matched_chunk.get('line_start')}-{cr.matched_chunk.get('line_end')}"
                        if cr.matched_chunk
                        else None
                    ),
                    "status": cr.status.value,
                }
                for cr in verification.citation_results
            ]

            prompt_plan = result.prompt_plan
            n_used_chunks = len(prompt_plan.used_chunks) if prompt_plan is not None else 0
            n_dropped_chunks = len(prompt_plan.dropped_chunks) if prompt_plan is not None else 0
            prompt_tokens = prompt_plan.prompt_tokens if prompt_plan is not None else 0
            output_tokens = prompt_plan.output_tokens if prompt_plan is not None else 0

            return EvalResult(
                sample=sample,
                answer=answer,
                answer_for_eval=strip_inline_citations_for_eval(answer),
                contexts=contexts,
                context_metadata=context_metadata,
                citations=citations,
                trust_score=verification.score_result.final_score,
                trust_level=verification.score_result.confidence_level.value,
                latency_ms=latency_ms,
                error=None,
                prompt_strategy=result.prompt_strategy,
                query_type=result.query_type,
                n_used_chunks=n_used_chunks,
                n_dropped_chunks=n_dropped_chunks,
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
            )

        except Exception as exc:
            latency_ms = int((time.monotonic() - t0) * 1000)
            logger.error("EvalRunner: query %s failed: %s", sample.query_id, exc)
            return EvalResult(
                sample=sample,
                answer="",
                contexts=[],
                context_metadata=[],
                citations=[],
                trust_score=0.0,
                trust_level="LOW",
                latency_ms=latency_ms,
                error=str(exc),
                prompt_strategy=self.prompt_strategy,
            )


def run_eval(
    samples: list[EvalSample],
    output_path: Path,
    embedding_device: str | None = None,
    rerank_device: str | None = None,
    top_k: int = EVAL_TOP_K,
    rerank_top_k: int = EVAL_RERANK_TOP_K,
    temperature: float = EVAL_TEMPERATURE,
    prompt_strategy: str | None = None,
    context_window: int | None = None,
) -> Path:
    """Run the full E2E evaluation and write results to a JSONL file.

    Writes one JSON line per query immediately — partial runs are preserved
    if the process is interrupted.

    Args:
        samples: Queries to evaluate.
        output_path: Destination JSONL file.
        embedding_device: Override embedding device.
        rerank_device: Override reranker device.
        top_k: Retrieval pool size before reranking.
        rerank_top_k: Top-K chunks passed to LLM.
        temperature: LLM temperature (default 0.0 for determinism).
        prompt_strategy: Optional prompt strategy override (baseline, e8, e9, e8+e9).
        context_window: Optional LLM context window override in tokens.

    Returns:
        The output_path that was written.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    runner = EvalRunner(
        embedding_device=embedding_device,
        rerank_device=rerank_device,
        top_k=top_k,
        rerank_top_k=rerank_top_k,
        temperature=temperature,
        prompt_strategy=prompt_strategy,
        context_window=context_window,
    )

    logger.info("EvalRunner: starting %d queries → %s", len(samples), output_path)

    try:
        with open(output_path, "w", encoding="utf-8") as fh:
            for i, sample in enumerate(samples, 1):
                logger.info("EvalRunner: [%d/%d] %s", i, len(samples), sample.query_id)
                result = runner.run_single(sample)
                fh.write(result.to_jsonl_line() + "\n")
                fh.flush()
    finally:
        runner._close_stores()

    logger.info("EvalRunner: done — %d lines written to %s", len(samples), output_path)
    return output_path
