"""Persistent query cache for retrieval+reranking results.

Caches the ranked chunk list produced by hybrid_search + reranker for a given
(query, config, corpus) combination. Does NOT cache LLM responses.

Cache key is a SHA-256 of the *effective* retrieval request:
  - namespace (cli / benchmark) and runner variant
  - normalized query text and filter spec (None and {} are distinct)
  - pipeline parameters actually used (top_k, rrf_k, weights, diversity, MMR,
    doc_cap, fast/reranking, HyDE, rewriting, query expansion and signal routes)
  - parameters of the LLM that produces HyDE/rewrite expansions: the complete
    request configuration (window, safety margin, min/max output, thinking
    multiplier, tokenizer selectors, temperature, timeout, served model and
    endpoint)
  - model identities/versions (embedding, reranker, sparse format) and the
    embedding/reranker truncation limits
  - retrieval policy and corpus fingerprint

The key format/policy has its own revision so entries written by older code are
automatic misses. The corpus fingerprint is a digest of the ordered set of
COMMITTED ingest runs plus chunk count and cache_revision; it automatically
invalidates entries when the corpus is published or metadata changes.

Backend: SQLite (data/query_cache.sqlite). WAL mode for concurrent reads.
"""

import hashlib
import importlib
import json
import logging
import sqlite3
import sys
import time
from pathlib import Path
from typing import List, Optional

import rag_lab.config as _config
from rag_lab.config import (
    BM25_RRF_WEIGHT,
    DENSE_RRF_WEIGHT,
    EMBEDDING_MODEL_VERSION,
    HYDE_ENABLED,
    MMR_ENABLED,
    MMR_LAMBDA,
    QUERY_CACHE_ENABLED,
    QUERY_CACHE_PATH,
    QUERY_CACHE_TTL_SECONDS,
    RERANKER_USE_HEADING_CONTEXT,
    RRF_K,
    RETRIEVAL_TOP_K,
    SPARSE_FORMAT_VERSION,
    SPARSE_RRF_WEIGHT,
)

logger = logging.getLogger("rag_lab")

_SCHEMA_VERSION = 1
# Bump whenever the key format or the fields feeding it change. Old keys become
# misses without needing a migration or deleting the cache table.
# rev 3: la petición al LLM que genera HyDE/rewrite se firma completa
#        (ventana de contexto, márgenes, multiplicador de thinking, tokenizer),
#        no una lista cerrada de campos.
_CACHE_KEY_REVISION = 3


class CorpusFingerprintError(RuntimeError):
    """Raised when the corpus state needed for cache invalidation is unreadable."""


def _live_attr(module_name: str, attr: str, default):
    """Read an attribute from the module that actually executes the step.

    Imported-by-value constants in this module are not live configuration.  The
    retrieval, query-processing and reranking modules read their own copies at
    import time, so that is where the effective value must be read from.
    """
    module = sys.modules.get(module_name)
    if module is None:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            return default
    return getattr(module, attr, default)


class QueryCache:
    """SQLite-backed persistent cache for retrieval results.

    Thread-safe for concurrent readers; single-writer (WAL mode).
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self._path = db_path or QUERY_CACHE_PATH
        self._conn: Optional[sqlite3.Connection] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def initialize(self) -> None:
        """Open the cache DB and create schema if needed."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self._path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS query_cache (
                cache_key       TEXT PRIMARY KEY,
                corpus_fp       TEXT NOT NULL,
                created_at      INTEGER NOT NULL,
                last_accessed_at INTEGER NOT NULL,
                hit_count       INTEGER NOT NULL DEFAULT 0,
                query_norm      TEXT,
                result_json     TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_qc_created ON query_cache(created_at)"
        )
        self._conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    def _ensure_open(self) -> sqlite3.Connection:
        conn = self._conn
        if conn is None:
            self.initialize()
            conn = self._conn
        if conn is None:
            raise sqlite3.ProgrammingError("Query cache connection is unavailable")
        return conn

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def get(self, cache_key: str, corpus_fp: str) -> Optional[List[dict]]:
        """Return cached results if the key and corpus fingerprint match.

        Returns None on any miss (key absent, corpus changed, or TTL expired).
        Updates hit_count and last_accessed_at on a hit.
        """
        conn = self._ensure_open()
        now = int(time.time())
        row = conn.execute(
            "SELECT result_json, corpus_fp, created_at FROM query_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None

        result_json, stored_fp, created_at = row

        if stored_fp != corpus_fp:
            return None

        if QUERY_CACHE_TTL_SECONDS > 0 and (now - created_at) >= QUERY_CACHE_TTL_SECONDS:
            return None

        conn.execute(
            "UPDATE query_cache SET hit_count = hit_count + 1, last_accessed_at = ? "
            "WHERE cache_key = ?",
            (now, cache_key),
        )
        conn.commit()
        return json.loads(result_json)

    def set(
        self,
        cache_key: str,
        corpus_fp: str,
        results: List[dict],
        query_norm: str = "",
    ) -> None:
        """Store retrieval results under the given key."""
        conn = self._ensure_open()
        now = int(time.time())
        conn.execute(
            """
            INSERT OR REPLACE INTO query_cache
                (cache_key, corpus_fp, created_at, last_accessed_at, hit_count, query_norm, result_json)
            VALUES (?, ?, ?, ?, 0, ?, ?)
            """,
            (cache_key, corpus_fp, now, now, query_norm, json.dumps(results)),
        )
        conn.commit()

    def invalidate(self, cache_key: str) -> bool:
        """Remove a single entry. Returns True if it existed."""
        conn = self._ensure_open()
        cur = conn.execute(
            "DELETE FROM query_cache WHERE cache_key = ?", (cache_key,)
        )
        conn.commit()
        return cur.rowcount > 0

    def clear(self) -> int:
        """Remove all entries. Returns number of rows deleted."""
        conn = self._ensure_open()
        cur = conn.execute("DELETE FROM query_cache")
        conn.commit()
        return cur.rowcount

    def vacuum(self) -> None:
        """Remove expired or stale entries, then VACUUM the DB."""
        conn = self._ensure_open()
        now = int(time.time())
        if QUERY_CACHE_TTL_SECONDS > 0:
            conn.execute(
                "DELETE FROM query_cache WHERE ? - created_at >= ?",
                (now, QUERY_CACHE_TTL_SECONDS),
            )
        conn.commit()
        conn.execute("VACUUM")

    def stats(self) -> dict:
        """Return summary statistics for the cache."""
        conn = self._ensure_open()
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_entries,
                COALESCE(SUM(hit_count), 0) AS total_hits,
                COALESCE(MIN(created_at), 0) AS oldest_entry,
                COALESCE(MAX(last_accessed_at), 0) AS latest_access
            FROM query_cache
            """
        ).fetchone()
        total_entries, total_hits, oldest_entry, latest_access = row
        size_bytes = self._path.stat().st_size if self._path.exists() else 0
        return {
            "total_entries": total_entries,
            "total_hits": int(total_hits),
            "oldest_entry_age_s": int(time.time()) - oldest_entry if oldest_entry else 0,
            "latest_access_age_s": int(time.time()) - latest_access if latest_access else 0,
            "db_size_bytes": size_bytes,
            "ttl_seconds": QUERY_CACHE_TTL_SECONDS,
            "enabled": QUERY_CACHE_ENABLED,
        }

    def inspect(self, cache_key: str) -> Optional[dict]:
        """Return metadata for one entry (without the full result payload)."""
        conn = self._ensure_open()
        row = conn.execute(
            """
            SELECT cache_key, corpus_fp, created_at, last_accessed_at, hit_count, query_norm
            FROM query_cache WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        now = int(time.time())
        return {
            "cache_key": row[0],
            "corpus_fp": row[1],
            "created_at": row[2],
            "age_s": now - row[2],
            "last_accessed_at": row[3],
            "hit_count": row[4],
            "query_norm": row[5],
        }


# ------------------------------------------------------------------
# Cache key construction
# ------------------------------------------------------------------

def _llm_request_axes() -> dict:
    """Configuración completa de la petición al LLM que genera las expansiones.

    No se enumera una lista cerrada de campos: se firma *todo* atributo de
    configuración ``LLM_*`` del módulo de configuración y del ejecutor, más los
    multiplicadores internos del ejecutor. Cualquier parámetro que altere el
    prompt, el presupuesto de salida, la temperatura, la ventana de contexto, el
    margen, el mínimo de salida, los selectores del tokenizer, el modelo o el
    endpoint entra en la clave sin necesidad de tocar esta función.

    Se firman ambas fuentes por separado porque un reinicio del cliente recoge
    los valores de ``config`` (p. ej. ``LLM_CONTEXT_WINDOW`` por entorno) aunque
    el ejecutor importado conserve los suyos.
    """
    executor = sys.modules.get("rag_lab.generation.llm_client")
    if executor is None:
        try:
            executor = importlib.import_module("rag_lab.generation.llm_client")
        except Exception:
            executor = None

    def _scalar(value):
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return repr(value)

    axes: dict = {}
    for label, source in (("config", _config), ("executor", executor)):
        if source is None:
            continue
        axes[label] = {
            name: _scalar(getattr(source, name))
            for name in dir(source)
            if name.startswith("LLM_")
        }

    # Multiplicador interno del presupuesto de thinking: no es constante pública
    # pero cambia el ``max_tokens`` efectivo cuando no se fuerza no-thinking.
    axes.setdefault("executor", {})["_THINKING_TOKEN_MULTIPLIER"] = _scalar(
        getattr(executor, "_THINKING_TOKEN_MULTIPLIER", None) if executor else None
    )
    return axes


def make_cache_key(
    query: str,
    *,
    namespace: str = "cli",
    variant: Optional[str] = None,
    filters: Optional[dict] = None,
    top_k: int = None,
    rrf_k: int = None,
    dense_weight: float = None,
    bm25_weight: float = None,
    sparse_weight: float = None,
    mmr_enabled: bool = None,
    mmr_lambda: float = None,
    doc_cap_enabled: bool = None,
    doc_cap: int = None,
    fast: bool = None,
    reranking: bool = None,
    rerank_enabled: bool = None,
    reranker_use_heading_context: bool = None,
    hyde_enabled: bool = None,
    rewrite: bool = None,
    rewrite_enabled: bool = None,
    query_variant_stopword: bool = None,
    query_variant_last_terms: bool = None,
    hyde_use_for_dense: bool = None,
    hyde_use_for_bm25: bool = None,
    hyde_use_for_sparse: bool = None,
    embedding_model: str = None,
    embedding_model_name: str = None,
    embedding_model_version: str = None,
    embedding_dim: int = None,
    reranker_model: str = None,
    reranker_model_name: str = None,
    sparse_format_version: int = None,
    embedding_device: str = None,
    reranker_device: str = None,
    retrieval_policy: Optional[dict] = None,
    corpus_fingerprint: str = "",
) -> str:
    """Compute a stable SHA-256 cache key for an *effective* retrieval request.

    Explicit keyword arguments are the request/runner overrides.  When an
    argument is omitted, the value is read live from the module that executes
    that step (hybrid_search, query_processor, reranker, encoder, llm_client or
    config), never from the constants captured when this module was imported.
    """
    hf = "rag_lab.retrieval.hybrid_search"
    qp = "rag_lab.retrieval.query_processor"
    rr = "rag_lab.retrieval.reranker"
    lc = "rag_lab.generation.llm_client"
    enc = "rag_lab.embedding.encoder"

    def cfg(name, default=None):
        return getattr(_config, name, default)

    def eff(value, fallback):
        return fallback if value is None else value

    eff_fast = eff(fast, bool(cfg("FAST_MODE", False)))
    eff_reranking = reranking
    if eff_reranking is None:
        eff_reranking = rerank_enabled
    if eff_reranking is None:
        eff_reranking = not eff_fast
    eff_rewrite = rewrite
    if eff_rewrite is None:
        eff_rewrite = rewrite_enabled
    if eff_rewrite is None:
        eff_rewrite = bool(cfg("QUERY_REWRITING_ENABLED", False))

    eff_embedding_model = embedding_model or embedding_model_name or _live_attr(
        "rag_lab.embedding.encoder", "EMBEDDING_MODEL", cfg("EMBEDDING_MODEL", "")
    )
    eff_reranker_model = reranker_model or reranker_model_name or cfg("RERANKER_MODEL", "")
    eff_sparse_cov = _live_attr(
        hf, "SPARSE_COVERAGE_THRESHOLD", cfg("SPARSE_COVERAGE_THRESHOLD", 0.0)
    )

    if retrieval_policy is None:
        retrieval_policy = {
            "candidate_multiplier": _live_attr(hf, "_CANDIDATE_MULTIPLIER", 3),
            "sparse_coverage_threshold": eff_sparse_cov,
        }

    norm_query = " ".join(query.strip().lower().split())
    components = {
        "key_rev": _CACHE_KEY_REVISION,
        "ns": namespace,
        "variant": variant,
        "q": norm_query,
        # None (no filter) and {} (explicit empty filter) are different requests.
        "filters": filters,
        "top_k": eff(top_k, cfg("RETRIEVAL_TOP_K")),
        "rrf_k": eff(rrf_k, _live_attr(hf, "RRF_K", cfg("RRF_K"))),
        "dw": eff(dense_weight, _live_attr(hf, "DENSE_RRF_WEIGHT", cfg("DENSE_RRF_WEIGHT"))),
        "bw": eff(bm25_weight, _live_attr(hf, "BM25_RRF_WEIGHT", cfg("BM25_RRF_WEIGHT"))),
        "sw": eff(sparse_weight, _live_attr(hf, "SPARSE_RRF_WEIGHT", cfg("SPARSE_RRF_WEIGHT"))),
        "mmr": eff(mmr_enabled, _live_attr(hf, "MMR_ENABLED", cfg("MMR_ENABLED"))),
        "mmr_l": eff(mmr_lambda, _live_attr(hf, "MMR_LAMBDA", cfg("MMR_LAMBDA"))),
        "doc_cap_on": eff(
            doc_cap_enabled, _live_attr(hf, "DOC_CAP_ENABLED", cfg("DOC_CAP_ENABLED"))
        ),
        "doc_cap": eff(doc_cap, _live_attr(hf, "DOC_CAP_N", cfg("DOC_CAP_N"))),
        "fast": eff_fast,
        "rerank": eff_reranking,
        "rhc": eff(
            reranker_use_heading_context,
            _live_attr(rr, "RERANKER_USE_HEADING_CONTEXT", cfg("RERANKER_USE_HEADING_CONTEXT")),
        ),
        "hyde": eff(hyde_enabled, bool(cfg("HYDE_ENABLED", False))),
        "rewrite": eff_rewrite,
        "qvar_sw": eff(
            query_variant_stopword,
            _live_attr(
                qp,
                "QUERY_VARIANT_STOPWORD_ENABLED",
                cfg("QUERY_VARIANT_STOPWORD_ENABLED", False),
            ),
        ),
        "qvar_last": eff(
            query_variant_last_terms,
            _live_attr(
                qp,
                "QUERY_VARIANT_LAST_TERMS_ENABLED",
                cfg("QUERY_VARIANT_LAST_TERMS_ENABLED", False),
            ),
        ),
        "hyde_dense": eff(
            hyde_use_for_dense, _live_attr(qp, "HYDE_USE_FOR_DENSE", cfg("HYDE_USE_FOR_DENSE"))
        ),
        "hyde_bm25": eff(
            hyde_use_for_bm25, _live_attr(qp, "HYDE_USE_FOR_BM25", cfg("HYDE_USE_FOR_BM25"))
        ),
        "hyde_sparse": eff(
            hyde_use_for_sparse, _live_attr(qp, "HYDE_USE_FOR_SPARSE", cfg("HYDE_USE_FOR_SPARSE"))
        ),
        # Parámetros efectivos que generan las expansiones HyDE/rewrite. La
        # respuesta final no se cachea, pero su expansión sí: si cambian el
        # presupuesto, la temperatura, el timeout o el modelo/endpoint que la
        # produjo, la petición efectiva es otra y la entrada anterior no vale.
        "hyde_max_tokens": _live_attr(qp, "HYDE_MAX_TOKENS", cfg("HYDE_MAX_TOKENS")),
        "hyde_temp": _live_attr(qp, "HYDE_TEMPERATURE", cfg("HYDE_TEMPERATURE")),
        "hyde_no_think": _live_attr(
            qp, "HYDE_FORCE_NO_THINKING", cfg("HYDE_FORCE_NO_THINKING")
        ),
        "hyde_timeout": _live_attr(qp, "HYDE_TIMEOUT_SECONDS", cfg("HYDE_TIMEOUT_SECONDS")),
        "rewrite_max_tokens": _live_attr(
            qp, "QUERY_REWRITING_MAX_TOKENS", cfg("QUERY_REWRITING_MAX_TOKENS")
        ),
        "rewrite_temp": _live_attr(
            qp, "QUERY_REWRITING_TEMPERATURE", cfg("QUERY_REWRITING_TEMPERATURE")
        ),
        "rewrite_timeout": _live_attr(
            qp, "QUERY_REWRITING_TIMEOUT_SECONDS", cfg("QUERY_REWRITING_TIMEOUT_SECONDS")
        ),
        "llm_model": _live_attr(lc, "LLM_MODEL", cfg("LLM_MODEL")),
        "llm_base_url": _live_attr(lc, "LLM_BASE_URL", cfg("LLM_BASE_URL")),
        # Firma completa de la petición efectiva al LLM de expansiones: ventana
        # de contexto, margen de seguridad, mínimo de salida, multiplicador de
        # thinking, factor/selectores del tokenizer, etc. Si cambia cualquier
        # valor que altere la petición, la clave cambia.
        "llm_request": _llm_request_axes(),
        "emb_max_length": _live_attr(
            enc, "EMBEDDING_MAX_LENGTH", cfg("EMBEDDING_MAX_LENGTH")
        ),
        "rhc_max_len": _live_attr(rr, "_HEADING_PATH_MAX_LEN", 200),
        "emb_model": eff_embedding_model,
        "emb_v": eff(embedding_model_version, cfg("EMBEDDING_MODEL_VERSION")),
        "emb_dim": eff(embedding_dim, cfg("EMBEDDING_DIM")),
        "rerank_model": eff_reranker_model,
        "sfv": eff(sparse_format_version, cfg("SPARSE_FORMAT_VERSION")),
        "emb_dev": eff(embedding_device, cfg("EMBEDDING_DEVICE")),
        "rerank_dev": eff(reranker_device, cfg("RERANKER_DEVICE")),
        "retrieval_policy": retrieval_policy,
        "corpus": corpus_fingerprint,
    }
    canonical = json.dumps(components, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def get_corpus_fingerprint(conn: sqlite3.Connection) -> str:
    """Return a deterministic fingerprint of the current corpus state.

    The second component is a SHA-256 over the ordered set of COMMITTED ingest
    runs ``(run_id, doc_id)``.  It intentionally does not use ``MAX(run_id)``:
    UUIDs are not ordered, so a newer run can be lexicographically smaller.

    The first component is the chunk count and the third is the metadata
    ``cache_revision`` (tags/document mutations).

    Raises:
        CorpusFingerprintError: if the required state cannot be read. Callers
            must bypass cache reads/writes rather than use a frozen value.
    """
    started_tx = False
    try:
        # Read count, runs and revision from one consistent snapshot.
        if not getattr(conn, "in_transaction", False):
            conn.execute("BEGIN")
            started_tx = True
        n_chunks = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        run_rows = conn.execute(
            "SELECT run_id, doc_id FROM ingest_runs "
            "WHERE status = 'COMMITTED' ORDER BY run_id, doc_id"
        ).fetchall()
        rev_row = conn.execute(
            "SELECT value FROM cache_revision WHERE key = 'retrieval'"
        ).fetchone()
        revision = int(rev_row[0]) if rev_row and rev_row[0] is not None else 0
        if started_tx:
            conn.commit()
    except Exception as exc:
        if started_tx:
            try:
                conn.rollback()
            except Exception:
                pass
        logger.warning("Corpus fingerprint unavailable: %s", exc)
        raise CorpusFingerprintError(str(exc)) from exc

    digest = hashlib.sha256()
    for run_id, doc_id in run_rows:
        digest.update(
            json.dumps(
                [str(run_id), str(doc_id)],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return f"{int(n_chunks)}:{digest.hexdigest()}:{revision}"


# ------------------------------------------------------------------
# Module-level singleton (lazy)
# ------------------------------------------------------------------

_cache_instance: Optional[QueryCache] = None


def get_cache() -> QueryCache:
    """Return the module-level cache singleton, initialized on first call."""
    global _cache_instance
    if _cache_instance is None:
        _cache_instance = QueryCache()
        _cache_instance.initialize()
    return _cache_instance


def reset_cache_instance() -> None:
    """Reset the singleton (used in tests to get a fresh instance per tmp_path)."""
    global _cache_instance
    if _cache_instance is not None:
        _cache_instance.close()
        _cache_instance = None
