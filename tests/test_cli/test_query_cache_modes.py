"""RED/regression tests for the effective-request query cache (RAG-06/07/17).

Covers:
  - CLI modes (normal / fast / HyDE / rewrite) have distinct keys and routes
  - effective query expansion, HyDE routing and reranker heading policy are signed
  - benchmark variants and namespaces cannot reuse each other's entries
  - same-cardinality COMMITTED publications invalidate the corpus fingerprint
  - an unreadable fingerprint bypasses cache reads and writes, never a frozen hit
"""

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

import rag_lab.cache.query_cache as qc
import rag_lab.cli as cli
import rag_lab.config as cfg
import rag_lab.query_engine as qe
from rag_lab.benchmark.runner import BenchmarkRunner
from rag_lab.cache.query_cache import (
    QueryCache,
    get_corpus_fingerprint,
    make_cache_key,
)
from rag_lab.storage.docstore import DocStore


QUESTION = "¿Qué es SDMX?"


class _CliHarness:
    """CLI with sentinels at every expensive seam, real cache and real DocStore."""

    def __init__(self, tmp_path: Path) -> None:
        self.doc_store = DocStore(db_path=tmp_path / "docstore.sqlite")
        self.doc_store.initialize()
        self.cache = QueryCache(db_path=tmp_path / "cache.sqlite")
        self.cache.initialize()
        self.counts = {"process": 0, "encode": 0, "search": 0, "rerank": 0}
        self.observed = []
        self._patches = None

    def _process(self, question, use_hyde=False, use_rewriting=False):
        self.counts["process"] += 1
        mode = "rewrite" if use_rewriting else "hyde" if use_hyde else "normal"
        return [{"text": mode}]

    def _encode(self, chunks, **kwargs):
        self.counts["encode"] += 1
        return [[chunks[0]["text"]]], {}

    def _search(self, *args, query_dense=None, **kwargs):
        self.counts["search"] += 1
        mode = query_dense[0]
        return [
            {
                "chunk_id": f"{mode}-search",
                "text": "context",
                "doc_id": "doc",
                "heading_path": "Section",
                "line_start": 1,
                "line_end": 2,
            }
        ]

    def _rerank(self, question, chunks, **kwargs):
        self.counts["rerank"] += 1
        return [dict(c, chunk_id=c["chunk_id"] + "-reranked", rerank_score=0.9) for c in chunks]

    def _plan(self, question, chunks):
        self.observed.append([c["chunk_id"] for c in chunks])
        return SimpleNamespace(
            used_chunks=chunks,
            system="",
            user="",
            prompt_tokens=1,
            output_tokens=10,
        )

    def __enter__(self):
        cli_patches = {
            "setup_logging": lambda *a, **k: None,
            "VectorStore": MagicMock,
            "FTSStore": MagicMock,
            "DocStore": lambda: self.doc_store,
        }
        qe_patches = {
            "process_query": self._process,
            "encode_chunks": self._encode,
            "hybrid_search": self._search,
            "rerank": self._rerank,
            "build_prompt_plan": self._plan,
            "generate_response": lambda *a, **k: "",
        }
        self._patch_cli = patch.multiple(cli, **cli_patches)
        self._patch_qe = patch.multiple(qe, **qe_patches)
        self._patch_cache = patch.object(qc, "get_cache", return_value=self.cache)
        self._patch_cli.start()
        self._patch_qe.start()
        self._patch_cache.start()
        return self

    def __exit__(self, *exc):
        self._patch_cache.stop()
        self._patch_qe.stop()
        self._patch_cli.stop()
        self.cache.close()
        self.doc_store.close()

    def run(self, extra):
        before = dict(self.counts)
        result = CliRunner().invoke(
            cli.app,
            ["query", QUESTION, "--no-feedback", "--cpu-embedding", "--cpu-reranker", *extra],
        )
        assert result.exit_code == 0, (result.output, result.exception)
        delta = {k: self.counts[k] - before[k] for k in self.counts}
        cache_hit = "cache hit" in result.output
        return result, delta, cache_hit, self.observed[-1]


# ---------------------------------------------------------------------------
# CLI modes
# ---------------------------------------------------------------------------


def test_cli_cache_separates_fast_hyde_rewrite(tmp_path):
    with _CliHarness(tmp_path) as env:
        # Cold normal query.
        _, delta, hit, ids = env.run([])
        assert hit is False
        assert delta["search"] == 1
        assert ids == ["normal-search-reranked"]

        modes = [
            ("fast", ["--fast"], ["normal-search"]),
            ("hyde", ["--hyde"], ["hyde-search-reranked"]),
            ("rewrite", ["--rewrite"], ["rewrite-search-reranked"]),
        ]
        first_ids = {}
        for label, extra, expected in modes:
            _, delta, hit, ids = env.run(extra)
            assert hit is False, f"{label} reused another mode's entry"
            assert delta["search"] > 0, f"{label} did not execute its own retrieval"
            assert delta["process"] > 0
            assert ids == expected
            first_ids[label] = ids

        # Repeating each mode is a hit for *its own* entry and does no work.
        for label, extra, _ in modes:
            _, delta, hit, ids = env.run(extra)
            assert hit is True, f"{label} repeat did not hit its own entry"
            assert delta["search"] == 0
            assert ids == first_ids[label]

        # Reverse order: fast first, normal after it. Normal must not inherit fast.
        env.cache.clear()
        _, delta, hit, ids = env.run(["--fast"])
        assert hit is False and delta["search"] > 0
        assert ids == ["normal-search"]
        _, delta, hit, ids = env.run([])
        assert hit is False, "normal inherited the fast entry"
        assert delta["search"] > 0
        assert ids == ["normal-search-reranked"]


def test_no_cache_skips_cache_reads_and_writes(tmp_path):
    with _CliHarness(tmp_path) as env:
        with (
            patch.object(env.cache, "get", wraps=env.cache.get) as get_spy,
            patch.object(env.cache, "set", wraps=env.cache.set) as set_spy,
        ):
            _, delta, hit, ids = env.run(["--no-cache"])
        assert hit is False
        assert delta["search"] > 0
        assert ids == ["normal-search-reranked"]
        assert get_spy.call_count == 0
        assert set_spy.call_count == 0


def test_fingerprint_error_bypasses_cache(tmp_path):
    with _CliHarness(tmp_path) as env:
        with (
            patch.object(env.cache, "get", wraps=env.cache.get) as get_spy,
            patch.object(env.cache, "set", wraps=env.cache.set) as set_spy,
            patch.object(
                qc,
                "get_corpus_fingerprint",
                side_effect=RuntimeError("state unreadable"),
            ),
        ):
            result, delta, hit, ids = env.run([])

        # The query still answers/executes retrieval; it never serves a frozen hit.
        assert result.exit_code == 0
        assert hit is False
        assert delta["search"] > 0
        assert ids == ["normal-search-reranked"]
        assert get_spy.call_count == 0
        assert set_spy.call_count == 0


# ---------------------------------------------------------------------------
# Effective expansion / reranking / identity
# ---------------------------------------------------------------------------


def test_cache_separates_expansion_and_reranking():
    import importlib

    hs = importlib.import_module("rag_lab.retrieval.hybrid_search")
    qp = importlib.import_module("rag_lab.retrieval.query_processor")
    rr = importlib.import_module("rag_lab.retrieval.reranker")

    base = make_cache_key("q")

    # Effective flags live in the module that executes the step, not in the
    # constants captured by query_cache at import time.
    with patch.object(qp, "QUERY_VARIANT_STOPWORD_ENABLED", True):
        assert make_cache_key("q") != base
    with patch.object(qp, "QUERY_VARIANT_LAST_TERMS_ENABLED", True):
        assert make_cache_key("q") != base
    with patch.object(qp, "HYDE_USE_FOR_BM25", True):
        assert make_cache_key("q") != base
    with patch.object(rr, "RERANKER_USE_HEADING_CONTEXT", False):
        assert make_cache_key("q") != base
    with patch.object(hs, "MMR_LAMBDA", 0.123):
        assert make_cache_key("q") != base

    # Explicit effective request parameters.
    assert make_cache_key("q", fast=False, reranking=True) != make_cache_key("q", fast=True, reranking=False)
    assert make_cache_key("q", hyde_enabled=True) != make_cache_key("q", hyde_enabled=False)
    assert make_cache_key("q", rewrite=True) != make_cache_key("q", rewrite=False)
    assert make_cache_key("q", filters=None) != make_cache_key("q", filters={})
    assert make_cache_key("q", doc_cap=3) != make_cache_key("q", doc_cap=5)
    assert make_cache_key("q", mmr_lambda=0.5) != make_cache_key("q", mmr_lambda=0.8)

    # Model identities are signed without loading weights.
    assert make_cache_key("q", embedding_model_version="2024-09") != make_cache_key(
        "q", embedding_model_version="2025-01"
    )
    assert make_cache_key("q", embedding_model="model-a") != make_cache_key("q", embedding_model="model-b")
    assert make_cache_key("q", reranker_model="reranker-a") != make_cache_key("q", reranker_model="reranker-b")

    # Same effective request remains stable.
    assert make_cache_key("q") == base


def test_missing_effective_axes():
    """H2: every parameter of the effective request must be signed.

    HyDE/rewrite parameters, the LLM that produces the expansion, the encoder
    max length and the reranker heading truncation all change what a cached
    entry would mean, so each must change the key on its own.
    """
    import importlib

    qp = importlib.import_module("rag_lab.retrieval.query_processor")
    lc = importlib.import_module("rag_lab.generation.llm_client")
    enc = importlib.import_module("rag_lab.embedding.encoder")
    rr = importlib.import_module("rag_lab.retrieval.reranker")

    axes = [
        (qp, "HYDE_MAX_TOKENS", 77),
        (qp, "HYDE_TEMPERATURE", 0.8),
        (qp, "HYDE_FORCE_NO_THINKING", False),
        (qp, "HYDE_TIMEOUT_SECONDS", 1),
        (qp, "QUERY_REWRITING_MAX_TOKENS", 77),
        (qp, "QUERY_REWRITING_TEMPERATURE", 0.8),
        (qp, "QUERY_REWRITING_TIMEOUT_SECONDS", 1),
        (lc, "LLM_MODEL", "different-served-model"),
        (lc, "LLM_BASE_URL", "http://different-endpoint/v1"),
        (lc, "LLM_CONTEXT_WINDOW", 4096),
        (lc, "LLM_CONTEXT_SAFETY_MARGIN", 700),
        (lc, "LLM_MIN_OUTPUT_TOKENS", 400),
        (lc, "_THINKING_TOKEN_MULTIPLIER", 2),
        (lc, "LLM_MAX_TOKENS", 999),
        (lc, "LLM_TEMPERATURE", 0.9),
        (lc, "LLM_THINKING_TOKEN_MULTIPLIER", 2),
        (cfg, "LLM_CONTEXT_WINDOW", 4096),
        (cfg, "LLM_CONTEXT_SAFETY_MARGIN", 700),
        (cfg, "LLM_MIN_OUTPUT_TOKENS", 400),
        (cfg, "LLM_TOKEN_ESTIMATE_FACTOR", 1.9),
        (cfg, "LLM_TOKENIZER_PATH", "/tmp/other-tokenizer"),
        (cfg, "LLM_TOKENIZER_MODEL", "other/tokenizer"),
        (enc, "EMBEDDING_MAX_LENGTH", 512),
        (rr, "_HEADING_PATH_MAX_LEN", 4),
    ]
    for module, name, value in axes:
        before = make_cache_key("q", hyde_enabled=True, rewrite=True)
        with patch.object(module, name, value):
            after = make_cache_key("q", hyde_enabled=True, rewrite=True)
        assert after != before, f"{module.__name__}.{name} is not signed"


def test_hyde_budget_change_must_miss(tmp_path):
    """H2: a changed HyDE budget cannot reuse the previous expansion.

    Real query processor, deterministic LLM boundary keyed on the effective
    budget. 300 -> 77 must be a miss; an identical request is still a hit.
    """
    import importlib

    qp = importlib.import_module("rag_lab.retrieval.query_processor")

    def real_process(question, use_hyde=False, use_rewriting=False):
        return qp.process_query(question, use_hyde=use_hyde, use_rewriting=use_rewriting)

    def fake_llm(system, user, **kwargs):
        return f"generated-{kwargs.get('max_tokens')}-{kwargs.get('temperature')}"

    with _CliHarness(tmp_path) as env:
        with (
            patch.object(qe, "process_query", side_effect=real_process),
            patch.object(qp, "generate_response", side_effect=fake_llm),
            patch.object(qp, "_count_tokens", return_value=10),
        ):
            _, delta, hit, ids = env.run(["--hyde"])
            assert hit is False and delta["search"] > 0
            assert any("generated-300" in i for i in ids), ids

            with patch.object(qp, "HYDE_MAX_TOKENS", 77):
                _, delta, hit, ids = env.run(["--hyde"])
                assert hit is False, "stale HyDE expansion survived a budget change"
                assert delta["search"] > 0
                assert any("generated-77" in i for i in ids), ids

                # Identical effective request still hits its own entry.
                _, delta, hit, ids = env.run(["--hyde"])
                assert hit is True and delta["search"] == 0
                assert any("generated-77" in i for i in ids), ids


def test_window_change_must_miss_with_real_client_budget(tmp_path):
    """N2: la ventana de contexto del cliente LLM entra en la firma.

    Se usa el presupuesto real de ``llm_client.generate_response`` y el
    ``query_processor`` real; solo se fija la frontera HTTP y el contador de
    tokens. Con la ventana reducida el presupuesto ya no cabe y la ejecución
    fresca descarta la expansión; la petición con caché debe hacer lo mismo,
    no servir la expansión antigua.
    """
    import importlib

    qp = importlib.import_module("rag_lab.retrieval.query_processor")
    lc = importlib.import_module("rag_lab.generation.llm_client")

    requests = []

    def create(**kwargs):
        requests.append(kwargs["max_tokens"])
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=f"generated-budget-{kwargs['max_tokens']}",
                        reasoning_content=None,
                    ),
                    finish_reason="stop",
                )
            ],
            usage=None,
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def real_process(question, use_hyde=False, use_rewriting=False):
        return qp.process_query(question, use_hyde=use_hyde, use_rewriting=use_rewriting)

    with (
        _CliHarness(tmp_path) as env,
        patch.object(qe, "process_query", side_effect=real_process),
        patch.object(qp, "generate_response", lc.generate_response),
        patch.object(lc, "_get_client", return_value=client),
        patch.object(lc, "estimate_prompt_tokens", return_value=3350),
        patch.object(qp, "_count_tokens", return_value=10),
    ):
        _, delta, hit, ids = env.run(["--hyde"])
        assert hit is False and delta["search"] > 0
        assert any("generated-budget-" in i for i in ids), ids

        # Ventana reducida entre peticiones: 4096 - 3350 - 512 = 234 < 256.
        with patch.object(lc, "LLM_CONTEXT_WINDOW", 4096):
            _, delta, hit, ids = env.run(["--hyde"])
            assert hit is False, "stale expansion survived a context-window change"
            assert delta["search"] > 0
            _, _, _, fresh_ids = env.run(["--hyde", "--no-cache"])

        assert ids == fresh_ids, (ids, fresh_ids)

        # Un cambio de margen o del mínimo de salida también cambia la clave.
        base = make_cache_key("q", hyde_enabled=True)
        with patch.object(lc, "LLM_CONTEXT_SAFETY_MARGIN", 700):
            assert make_cache_key("q", hyde_enabled=True) != base
        with patch.object(lc, "LLM_MIN_OUTPUT_TOKENS", 400):
            assert make_cache_key("q", hyde_enabled=True) != base


# ---------------------------------------------------------------------------
# Benchmark variants / namespaces
# ---------------------------------------------------------------------------


def _bench_harness(tmp_path: Path, doc_cap: int, mmr_lambda: float):
    ds = DocStore(db_path=tmp_path / "docstore.sqlite")
    ds.initialize()
    calls = []

    def fake_variant(name, *args, **kwargs):
        calls.append(name)
        return [dict(chunk_id=name, text=name, doc_id=name)], {"latency_ms": 1.0}

    runner = BenchmarkRunner(
        top_k=10,
        rrf_k=20,
        embedding_device="cpu",
        rerank_device="cpu",
        doc_cap=doc_cap,
        mmr_lambda=mmr_lambda,
    )
    runner._stores_initialized = True
    runner.doc_store = ds
    runner.vector_store = MagicMock()
    runner.fts_store = MagicMock()
    runner._encode = lambda text: ([0.0], {})
    runner._close_stores = lambda: None
    return runner, ds, calls, fake_variant


@pytest.mark.parametrize("doc_cap,mmr_lambda", [(3, 0.6), (5, 0.8)])
def test_benchmark_cache_separates_variants_and_cli(tmp_path, doc_cap, mmr_lambda):
    runner, ds, calls, fake_variant = _bench_harness(tmp_path, doc_cap, mmr_lambda)
    queries = [
        {
            "id": "q1",
            "text": "What is SDMX?",
            "doc_relevance": {"dense": 1, "full": 1},
        }
    ]
    cache_path = tmp_path / f"cache-{doc_cap}-{mmr_lambda}.sqlite"

    def run(runner_obj, variants, path):
        calls.clear()
        with (
            patch.object(cfg, "QUERY_CACHE_PATH", path),
            patch("rag_lab.benchmark.runner.run_variant", side_effect=fake_variant),
        ):
            return runner_obj.run(
                queries,
                variants=variants,
                warmup=False,
                use_cache=True,
            )

    # dense then full: full must execute, not inherit dense's entry.
    result = run(runner, ["dense", "full"], cache_path)
    assert calls == ["dense", "full"]
    assert result["results"]["dense"]["per_query"][0]["top5_doc_ids"] == ["dense"]
    assert result["results"]["full"]["per_query"][0]["top5_doc_ids"] == ["full"]
    assert cache_path.is_file()

    # Reverse order, with a fresh cache so each variant executes on its first
    # access rather than legitimately hitting its own previous entry.
    cache_data_dir = tmp_path / "runtime-data"
    reverse_path = cache_data_dir / "query_cache.sqlite"
    with patch.object(cfg, "DATA_DIR", cache_data_dir):
        result = run(runner, ["full", "dense"], cfg._DEFAULT_QUERY_CACHE_PATH)
    assert reverse_path.is_file()
    assert calls == ["full", "dense"]
    assert result["results"]["full"]["per_query"][0]["top5_doc_ids"] == ["full"]
    assert result["results"]["dense"]["per_query"][0]["top5_doc_ids"] == ["dense"]

    # Repeating the same variants is a cache hit.
    run(runner, ["dense", "full"], reverse_path)
    assert calls == []

    # A different effective doc_cap/lambda cannot reuse the old entries.
    runner2, ds2, calls2, fake_variant2 = _bench_harness(
        tmp_path,
        doc_cap + 1,
        mmr_lambda + 0.1,
    )
    with (
        patch.object(cfg, "QUERY_CACHE_PATH", reverse_path),
        patch("rag_lab.benchmark.runner.run_variant", side_effect=fake_variant2),
    ):
        runner2.run(queries, variants=["dense", "full"], warmup=False, use_cache=True)
    assert calls2 == ["dense", "full"]
    ds2.close()

    # CLI and benchmark never share a namespace even for the same variant/query.
    assert make_cache_key("q", namespace="cli", variant="full") != make_cache_key(
        "q", namespace="benchmark", variant="full"
    )
    ds.close()


# ---------------------------------------------------------------------------
# Corpus publication / fingerprint failure
# ---------------------------------------------------------------------------


def test_same_count_committed_run_invalidates_cache(tmp_path):
    db_path = tmp_path / "docstore.sqlite"
    ds = DocStore(db_path=db_path)
    ds.initialize()
    ds._conn.execute("INSERT INTO chunks (chunk_id, doc_id, text) VALUES ('c1', 'd1', 'old')")
    ds._conn.execute(
        "INSERT INTO ingest_runs (run_id, doc_id, started_at, status) "
        "VALUES ('ffffffffffff', 'd1', '2026-01-01T00:00:00', 'COMMITTED')"
    )
    ds._conn.commit()

    # Second real connection, as a separate reader/publication path.
    conn2 = sqlite3.connect(str(db_path))
    before = get_corpus_fingerprint(conn2)

    cache = QueryCache(db_path=tmp_path / "cache.sqlite")
    cache.initialize()
    key_before = make_cache_key("q", corpus_fingerprint=before)
    cache.set(key_before, before, [{"chunk_id": "c1", "text": "old"}])
    assert cache.get(key_before, before) is not None

    # Same number of chunks, new COMMITTED run whose UUID is lexicographically
    # smaller than the existing maximum. MAX(id)/MAX(run_id) cannot detect this.
    conn2.execute(
        "INSERT INTO ingest_runs (run_id, doc_id, started_at, status) "
        "VALUES ('000-p1-probe', 'd1', '2026-01-02T00:00:00', 'COMMITTED')"
    )
    conn2.execute("UPDATE chunks SET text = 'new' WHERE chunk_id = 'c1'")
    conn2.commit()

    after = get_corpus_fingerprint(conn2)
    assert after != before, "same-count COMMITTED publication did not change fingerprint"
    assert after.split(":")[0] == before.split(":")[0]
    assert conn2.execute("SELECT MAX(run_id) FROM ingest_runs").fetchone()[0] != "000-p1-probe"

    # The new fingerprint is a miss, and both connections agree on the state.
    assert cache.get(make_cache_key("q", corpus_fingerprint=after), after) is None
    assert get_corpus_fingerprint(ds._conn) == after

    cache.close()
    conn2.close()
    ds.close()
