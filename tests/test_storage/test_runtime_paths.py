"""Verify path injection after the consumers have been imported."""

from rag_lab import config
from rag_lab.cache.query_cache import QueryCache
from rag_lab.feedback.store import FeedbackStore
from rag_lab.ingest.cleaner import clean_document
from rag_lab.ingest.manifest import create_manifest
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.fts_store import FTSStore
from rag_lab.storage.metadata_store import MetadataStore
from rag_lab.storage.vector_store import VectorStore


def test_stores_resolve_defaults_at_construction(tmp_path, monkeypatch):
    docstore = tmp_path / "corpus.sqlite"
    vectors = tmp_path / "vectors"
    feedback = tmp_path / "feedback.sqlite"
    cache = tmp_path / "cache.sqlite"
    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", docstore)
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", vectors)
    monkeypatch.setattr(config, "FEEDBACK_DB_PATH", feedback)
    monkeypatch.setattr(config, "QUERY_CACHE_PATH", cache)

    assert DocStore().db_path == docstore
    assert FTSStore().db_path == docstore
    assert VectorStore().storage_path == vectors
    assert FeedbackStore()._path == feedback
    assert QueryCache()._path == cache
    metadata = MetadataStore()
    try:
        assert metadata._db_path == docstore
    finally:
        metadata.close()


def test_ingest_resolves_data_directory_on_each_call(tmp_path, monkeypatch):
    source = tmp_path / "source.md"
    source.write_text("# Example\n\nSynthetic content.", encoding="utf-8")

    for data_dir in (tmp_path / "first", tmp_path / "second"):
        monkeypatch.setattr(config, "DATA_DIR", data_dir)
        cleaned = clean_document(source)
        assert cleaned.is_relative_to(data_dir / "cleaned")
        assert create_manifest(source, cleaned) == data_dir / "ingested.jsonl"

    explicit = tmp_path / "explicit"
    assert clean_document(source, output_dir=explicit).is_relative_to(explicit)
