"""Shared fixtures and configuration for all tests.

This module ensures that:
1. GPU is hidden during tests (CUDA_VISIBLE_DEVICES="")
2. Embedding and reranker caches are reset before each test
3. The embedding and reranker models run on CPU for tests to avoid OOM on GPU
4. Test assets directory is available

Usage:
    pytest tests/ -v
"""

import hashlib
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path

import pytest

# Hide GPU entirely during tests to prevent any GPU memory allocation
os.environ["CUDA_VISIBLE_DEVICES"] = ""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "llm_required: mark test as requiring a live LLM server — skipped when unavailable",
    )
    config.addinivalue_line(
        "markers",
        "integration: mark test as using the session copy of the real corpus (never production)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip llm_required tests when the LLM server is not reachable."""
    import urllib.request
    llm_url = os.getenv("LLM_BASE_URL", "http://localhost:8000/v1")
    try:
        urllib.request.urlopen(f"{llm_url}/models", timeout=2)
        llm_available = True
    except Exception:
        llm_available = False

    if not llm_available:
        skip_marker = pytest.mark.skip(reason="LLM server not available (set LLM_BASE_URL or start server)")
        for item in items:
            if item.get_closest_marker("llm_required"):
                item.add_marker(skip_marker)

# Force CPU for all ML models in tests to avoid OOM on GPU
os.environ["EMBEDDING_DEVICE"] = "cpu"
os.environ["RERANKER_DEVICE"] = "cpu"

# Explicitly patch config just in case it was already imported
try:
    import rag_lab.config as config
    config.EMBEDDING_DEVICE = "cpu"
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Session-wide corpus isolation + production write guard
# ---------------------------------------------------------------------------
# Ningún test —integration incluido— trabaja sobre los stores de producción.
# Una sola vez por sesión se hace una copia consistente del corpus real en un
# directorio temporal y se redirigen TODOS los bindings de ruta a esa copia.
# El marcador `integration` significa ahora "usa la copia del corpus real", no
# "toca producción".
#
# Al final de la sesión se recalculan los sha256 de los ficheros de producción:
# si alguno cambió, la sesión falla. Es la guarda que detecta una fuga futura
# sin depender de que nadie compare hashes a mano.

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_PROD_STORAGE = _PROJECT_ROOT / "storage"
_PROD_DATA = _PROJECT_ROOT / "data"

# Ficheros de producción que la suite NUNCA debe modificar. Los cuatro primeros
# son los exigidos por el contrato; los dos últimos son también bases/índices
# de producción y se vigilan por el mismo motivo.
_GUARDED_PRODUCTION_FILES = (
    _PROD_STORAGE / "docstore.sqlite",
    _PROD_STORAGE / "chroma_db" / "chroma.sqlite3",
    _PROD_DATA / "query_cache.sqlite",
    _PROD_DATA / "ingested.jsonl",
    _PROD_STORAGE / "doc_manager.db",
    _PROD_STORAGE / "sparse_index.json",
)

# SQLite escribe los sidecars WAL/SHM aunque la conexión principal se abra con
# ``mode=ro``; también son estado de producción y la guarda los vigila.
_GUARDED_SIDECAR_SUFFIXES = ("-wal", "-shm")


def _guarded_production_paths():
    """Ficheros principales vigilados más sus sidecars WAL/SHM."""
    paths = []
    for path in _GUARDED_PRODUCTION_FILES:
        paths.append(path)
        for suffix in _GUARDED_SIDECAR_SUFFIXES:
            paths.append(path.with_name(path.name + suffix))
    return tuple(paths)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _snapshot_production_hashes(paths) -> dict:
    return {
        str(path): (_sha256_file(path) if path.exists() else "<missing>")
        for path in paths
    }


def _sqlite_backup(src: Path, dst: Path) -> None:
    """Copy a SQLite database using the backup API (never a plain file copy).

    The source is **never opened** by SQLite: production is only read with
    ``shutil.copy2`` into a throwaway staging directory, together with its
    ``-wal``/``-shm`` sidecars when they exist, and the backup is produced from
    those copies. Opening the original with ``mode=ro`` is not enough: SQLite
    still opens the WAL/SHM siblings with ``O_RDWR|O_CREAT``.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.unlink(missing_ok=True)

    staging = Path(tempfile.mkdtemp(prefix="rag-lab-sqlite-snapshot-"))
    try:
        staged = staging / src.name
        shutil.copy2(src, staged)
        for suffix in _GUARDED_SIDECAR_SUFFIXES:
            sibling = src.with_name(src.name + suffix)
            if sibling.exists():
                shutil.copy2(sibling, staging / sibling.name)

        # Only the staged copies are opened for SQLite; they are disposable and
        # never production.
        src_conn = sqlite3.connect(f"file:{staged.as_posix()}?mode=ro", uri=True)
        try:
            dst_conn = sqlite3.connect(str(dst))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
        finally:
            src_conn.close()
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _copy_data_tree(src: Path, dst: Path) -> None:
    """Copy every read fixture under data/ (cache DB handled by backup API)."""
    ignore = shutil.ignore_patterns(
        "query_cache.sqlite",
        "query_cache.sqlite-wal",
        "query_cache.sqlite-shm",
        "*-wal",
        "*-shm",
    )
    shutil.copytree(src, dst, ignore=ignore)
    cache = src / "query_cache.sqlite"
    if cache.exists():
        _sqlite_backup(cache, dst / "query_cache.sqlite")


def _copy_storage_tree(src: Path, dst: Path) -> None:
    """Copy storage/: docstore via backup API, ChromaDB as a whole directory."""
    dst.mkdir(parents=True, exist_ok=True)
    for entry in src.iterdir():
        if entry.name == "docstore.sqlite":
            _sqlite_backup(entry, dst / entry.name)
        elif entry.name == "chroma_db":
            shutil.copytree(entry, dst / entry.name)
        elif entry.name.endswith(("-wal", "-shm")):
            continue
        else:
            shutil.copy2(entry, dst / entry.name)


# (module, attribute, resolver) — resolver maps the session tmpdir to the copy.
# Se parchean tanto los bindings de `rag_lab.config` como las copias por valor
# que cada módulo capturó en el import.
_PATH_BINDINGS = (
    ("rag_lab.config", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.config", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.config", "VECTOR_STORE_PATH", lambda t: t / "storage" / "chroma_db"),
    ("rag_lab.config", "FEEDBACK_DB_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.config", "QUERY_CACHE_PATH", lambda t: t / "data" / "query_cache.sqlite"),
    ("rag_lab.config", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.storage.docstore", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.storage.docstore", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.storage.vector_store", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.storage.vector_store", "VECTOR_STORE_PATH", lambda t: t / "storage" / "chroma_db"),
    ("rag_lab.storage.metadata_store", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.storage.fts_store", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    # `manifest`/`cleaner` resolve DATA_DIR at call time: module binding wins
    # when patched, otherwise config wins. Redirect both, including the import
    # sentinel, so config-only monkeypatches in individual tests keep working.
    ("rag_lab.ingest.manifest", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.ingest.manifest", "_DATA_DIR_AT_IMPORT", lambda t: t / "data"),
    ("rag_lab.ingest.cleaner", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.ingest.cleaner", "_DATA_DIR_AT_IMPORT", lambda t: t / "data"),
    ("rag_lab.cache.query_cache", "QUERY_CACHE_PATH", lambda t: t / "data" / "query_cache.sqlite"),
    ("rag_lab.feedback.store", "FEEDBACK_DB_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.feedback.feedback_store", "FEEDBACK_DB_PATH", lambda t: t / "storage" / "feedback.db"),
    ("rag_lab.doc_manager.doc_store", "DB_PATH", lambda t: t / "storage" / "doc_manager.db"),
    ("rag_lab.doc_manager.doc_store", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.doc_manager.doc_store", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.doc_manager.cli", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.cli_docs", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.cli_eval", "EVAL_OUTPUT_DIR", lambda t: t / "data" / "eval_runs"),
    ("rag_lab.evaluation.config", "EVAL_OUTPUT_DIR", lambda t: t / "data" / "eval_runs"),
    ("rag_lab.evaluation.config", "EVAL_BENCHMARK_QUERIES_PATH", lambda t: t / "data" / "benchmark_queries.yaml"),
    ("rag_lab.evaluation.ragas_applicability", "DEFAULT_BENCHMARK_YAML", lambda t: t / "data" / "benchmark_queries.yaml"),
    ("rag_lab.benchmark.calibrate", "_DEFAULT_QUERIES", lambda t: t / "data" / "benchmark_queries.yaml"),
    ("rag_lab.benchmark.__main__", "_DEFAULT_QUERIES", lambda t: t / "data" / "benchmark_queries.yaml"),
    ("rag_lab.maintenance.hnsw_profiles", "VECTOR_STORE_PATH", lambda t: t / "storage" / "chroma_db"),
    ("rag_lab.maintenance.migrate_to_v2", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.maintenance.migrate_to_v2", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.maintenance.migrate_to_v3", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.maintenance.migrate_to_v3", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.maintenance.migrate_to_v3", "DOC_MANAGER_DB_PATH", lambda t: t / "storage" / "doc_manager.db"),
    ("rag_lab.maintenance.backfill_sparse", "DOCDSTORE_SQLITE_PATH", lambda t: t / "storage" / "docstore.sqlite"),
    ("rag_lab.cli", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.cli", "STORAGE_DIR", lambda t: t / "storage"),
    ("rag_lab.cli_chat", "DATA_DIR", lambda t: t / "data"),
    ("rag_lab.cli_chat", "STORAGE_DIR", lambda t: t / "storage"),
)


@pytest.fixture(scope="session", autouse=True)
def isolate_production_stores():
    """Run the whole session against a consistent copy of the real corpus.

    Copies ``storage/docstore.sqlite`` (SQLite backup API), ``storage/chroma_db``
    (whole directory), ``data/query_cache.sqlite`` (backup API), the rest of
    ``data/`` (manifest, benchmark/eval read fixtures) and the remaining
    production stores. Redirects every path binding to the copy, then verifies
    at teardown that no production file changed.
    """
    import importlib

    before = _snapshot_production_hashes(_guarded_production_paths())
    tmp = Path(tempfile.mkdtemp(prefix="rag-lab-tests-"))
    restored = []
    try:
        _copy_data_tree(_PROD_DATA, tmp / "data")
        _copy_storage_tree(_PROD_STORAGE, tmp / "storage")

        for module_name, attr, resolve in _PATH_BINDINGS:
            try:
                module = importlib.import_module(module_name)
            except (ImportError, SyntaxError):
                # Optional/legacy modules that this interpreter cannot import
                # are not exercised by the suite; nothing to redirect.
                continue
            if not hasattr(module, attr):
                continue
            restored.append((module, attr, getattr(module, attr)))
            setattr(module, attr, resolve(tmp))

        yield tmp
    finally:
        # Close singletons that may still hold a handle into the copy.
        try:
            from rag_lab.cache.query_cache import reset_cache_instance
            reset_cache_instance()
        except Exception:
            pass
        try:
            from rag_lab.feedback.store import reset_feedback_store_instance
            reset_feedback_store_instance()
        except Exception:
            pass

        for module, attr, value in reversed(restored):
            setattr(module, attr, value)

        after = _snapshot_production_hashes(_guarded_production_paths())
        shutil.rmtree(tmp, ignore_errors=True)

        changed = {
            path: (before[path], after[path])
            for path in before
            if before[path] != after[path]
        }
        if changed:
            details = "\n".join(
                f"  {path}\n    before: {old}\n    after:  {new}"
                for path, (old, new) in sorted(changed.items())
            )
            pytest.fail(
                "PRODUCTION STORE MODIFIED BY TEST SUITE — isolation leak.\n"
                "No test may write to production databases, caches or indexes:\n"
                f"{details}",
                pytrace=False,
            )


@pytest.fixture(autouse=True)
def reset_ml_caches():
    """Reset global model caches before each test.

    This ensures that each test starts with a clean slate — no cached
    models from previous tests that might be running on a different device.
    """
    # Reset embedding model cache
    from rag_lab.embedding.encoder import reset_embedding_cache
    reset_embedding_cache()

    # Reset reranker cache
    from rag_lab.retrieval.reranker import reset_reranker_cache
    reset_reranker_cache()

    yield


@pytest.fixture
def sample_text():
    """Sample text for testing chunking.

    Contains headings, paragraphs, and a table to test various chunking scenarios.

    Returns:
        str: Sample text with various markdown elements.
    """
    return """# Section 1: Introduction
This is the first section. It contains some text about the topic.

## Subsection 1.1: Details
More detailed content here.

## Subsection 1.2: More Details
Even more content.

# Section 2: Methods
Another section with different content.

| Header 1 | Header 2 | Header 3 |
|----------|----------|----------|
| A        | B        | C        |
| D        | E        | F        |

# Section 3: Results
Final section with results.
"""


@pytest.fixture
def sample_headings():
    """Sample headings for testing parser.

    Returns:
        list: List of heading dicts with title, level, and position.
    """
    return [
        {"title": "Section 1: Introduction", "level": 1, "position": 1},
        {"title": "Subsection 1.1: Details", "level": 2, "position": 5},
        {"title": "Subsection 1.2: More Details", "level": 2, "position": 9},
        {"title": "Section 2: Methods", "level": 1, "position": 13},
        {"title": "Section 3: Results", "level": 1, "position": 17},
    ]


@pytest.fixture
def sample_chunks():
    """Sample chunks for testing retrieval and generation.

    Returns:
        list: List of chunk dicts with 'text' key and metadata.
    """
    return [
        {
            "chunk_id": "abc123",
            "doc_id": "sdmx_tech_notes_2.1",
            "text": "SDMX-ML is an XML-based format for data exchange.",
            "heading_path": "Section 1 > SDMX-ML",
            "tipo": "texto",
            "posicion_relativa": 0.1,
            "n_tokens": 10,
        },
        {
            "chunk_id": "def456",
            "doc_id": "sdmx_tech_notes_2.1",
            "text": "SDMX-EDI is a text-based format for statistical data.",
            "heading_path": "Section 1 > SDMX-EDI",
            "tipo": "texto",
            "posicion_relativa": 0.3,
            "n_tokens": 12,
        },
        {
            "chunk_id": "ghi789",
            "doc_id": "sdmx_tech_notes_2.1",
            "text": "The DSD defines the structure of statistical data.",
            "heading_path": "Section 2 > DSD",
            "tipo": "texto",
            "posicion_relativa": 0.5,
            "n_tokens": 11,
        },
    ]


@pytest.fixture
def sample_query():
    """Sample query for testing.

    Returns:
        str: A sample question about SDMX standards.
    """
    return "What is SDMX-ML?"


@pytest.fixture
def test_assets_dir():
    """Path to test assets directory.

    Returns:
        pathlib.Path: Path to the test assets directory.
    """
    from pathlib import Path
    return Path(__file__).parent / "assets"
