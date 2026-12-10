"""Tests for storage/vector_store.py

Tests:
- VectorStore initialization
- add and query methods
- count and delete_all
"""

import os
import sys
from types import SimpleNamespace

import pytest
import tempfile
from pathlib import Path

from rag_lab.storage.vector_store import VectorStore
import numpy as np


class TestVectorStore:
    @pytest.fixture
    def temp_dir(self):
        """Create a temporary directory for ChromaDB."""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def store(self, temp_dir):
        """Create a VectorStore instance."""
        s = VectorStore(
            collection_name="test_collection",
            storage_path=temp_dir / "chroma_db",
        )
        yield s
        s.close()

    def test_initialization(self, store):
        store.initialize()
        assert store._collection is not None

    def test_add_and_query(self, store):
        store.initialize()
        embeddings = np.random.rand(3, 1024)
        ids = ["1", "2", "3"]
        docs = ["doc1", "doc2", "doc3"]
        metadatas = [
            {"heading_path": "Section 1"},
            {"heading_path": "Section 2"},
            {"heading_path": "Section 3"},
        ]
        store.add(ids, embeddings, docs, metadatas)
        assert store.count() == 3

        query = np.random.rand(1024)
        results = store.query(query, top_k=2)
        assert len(results["ids"]) == 2
        assert len(results["documents"]) == 2

    def test_add_empty(self, store):
        store.initialize()
        # ChromaDB requires non-empty lists, so we test that an empty list
        # is handled gracefully
        embeddings = np.random.rand(0, 1024)
        ids = []
        docs = []
        metadatas = []
        # ChromaDB raises ValueError for empty lists, so we expect that
        with pytest.raises(ValueError, match="non-empty"):
            store.add(ids, embeddings, docs, metadatas)

    def test_query_empty_store(self, store):
        store.initialize()
        query = np.random.rand(1024)
        # When store is empty, query should return empty results
        results = store.query(query, top_k=1)
        assert len(results["ids"]) == 0

    def test_delete_all(self, store):
        store.initialize()
        embeddings = np.random.rand(2, 1024)
        metadatas = [
            {"heading_path": "Section 1"},
            {"heading_path": "Section 2"},
        ]
        store.add(["1", "2"], embeddings, ["doc1", "doc2"], metadatas)
        assert store.count() == 2
        # Delete all by using a wildcard filter
        store.delete_all()
        assert store.count() == 0

    def test_with_metadatas(self, store):
        store.initialize()
        embeddings = np.random.rand(2, 1024)
        metadatas = [
            {"heading_path": "Section 1"},
            {"heading_path": "Section 2"},
        ]
        store.add(["1", "2"], embeddings, ["doc1", "doc2"], metadatas)
        results = store.query(np.random.rand(1024), top_k=2)
        assert len(results["metadatas"]) == 2

    def test_lazy_open_operations_and_empty_doc_ids_filter(self, store):
        assert store.count() == 0

        embeddings = np.random.rand(2, 1024)
        store.add(
            ["c1", "c2"],
            embeddings,
            ["doc1 chunk", "doc2 chunk"],
            [{"doc_id": "doc1"}, {"doc_id": "doc2"}],
        )
        assert store.count() == 2

        empty_filter = store.query(np.random.rand(1024), top_k=2, doc_ids=[])
        assert empty_filter == {
            "ids": [],
            "distances": [],
            "documents": [],
            "metadatas": [],
        }

        fetched = store.get_by_doc_id("doc1")
        assert fetched["ids"] == ["c1"]
        assert fetched["documents"] == ["doc1 chunk"]

        assert store.delete_ids(["c1"]) == 1
        assert store.count() == 1

        store.restore_vectors(
            fetched["ids"],
            fetched["embeddings"],
            fetched["documents"],
            fetched["metadatas"],
        )
        assert store.count() == 2

        assert store.delete_by_doc_id("doc1") == 1
        assert store.count() == 1

    def test_unavailable_collection_raises_runtime_error(self, store, monkeypatch):
        monkeypatch.setattr(store, "initialize", lambda: None)

        with pytest.raises(RuntimeError, match="unavailable"):
            store.count()

    def test_query_handles_optional_none_columns(self, store):
        class FakeCollection:
            def count(self):
                return 1

            def query(self, **kwargs):
                return {
                    "ids": [["c1"]],
                    "distances": None,
                    "documents": None,
                    "metadatas": None,
                }

        store._collection = FakeCollection()
        result = store.query(np.random.rand(4), top_k=1)
        assert result == {
            "ids": ["c1"],
            "distances": [],
            "documents": [],
            "metadatas": [],
        }

    def test_close_is_idempotent_and_clears_state(self, store):
        store.initialize()
        assert store._client is not None
        assert store._collection is not None

        store.close()
        assert store._client is None
        assert store._collection is None

        # Second close must be a safe no-op
        store.close()
        assert store._client is None
        assert store._collection is None

    def test_initialize_closes_client_on_error(self, tmp_path, monkeypatch):
        closed = []

        class FailingClient:
            def list_collections(self):
                raise RuntimeError("list_collections failed")

            def close(self):
                closed.append(True)

        monkeypatch.setitem(
            sys.modules,
            "chromadb",
            SimpleNamespace(PersistentClient=lambda path: FailingClient()),
        )

        store = VectorStore(collection_name="test_err", storage_path=tmp_path / "chroma_err")
        with pytest.raises(RuntimeError, match="list_collections failed"):
            store.initialize()

        assert closed == [True]
        assert store._client is None
        assert store._collection is None

    def test_initialize_closes_client_on_keyboard_interrupt(self, tmp_path, monkeypatch):
        closed = []

        class InterruptingClient:
            def list_collections(self):
                raise KeyboardInterrupt("user interrupt")

            def close(self):
                closed.append(True)

        monkeypatch.setitem(
            sys.modules,
            "chromadb",
            SimpleNamespace(PersistentClient=lambda path: InterruptingClient()),
        )

        store = VectorStore(collection_name="test_kb_int", storage_path=tmp_path / "chroma_kb")
        with pytest.raises(KeyboardInterrupt, match="user interrupt"):
            store.initialize()

        assert closed == [True]
        assert store._client is None
        assert store._collection is None

    def test_reinitialize_closes_previous_client(self, tmp_path, monkeypatch):
        clients = []

        class FakeClient:
            def __init__(self, path: str):
                self.path = path
                self.close_calls = 0
                clients.append(self)

            def list_collections(self):
                return []

            def create_collection(self, name: str, metadata=None):
                return SimpleNamespace(count=lambda: 0)

            def close(self):
                self.close_calls += 1

        monkeypatch.setitem(
            sys.modules,
            "chromadb",
            SimpleNamespace(PersistentClient=FakeClient),
        )

        store = VectorStore(collection_name="test_reinit", storage_path=tmp_path / "chroma_reinit")
        store.initialize()
        store.initialize()
        assert len(clients) == 2
        assert clients[0].close_calls == 1
        assert clients[1].close_calls == 0

        store.close()
        assert clients[1].close_calls == 1

    def test_context_manager_closes_store(self, store):
        with store as s:
            s.initialize()
            assert s._client is not None
            assert s._collection is not None

        assert store._client is None
        assert store._collection is None

    def test_repeated_initialize_and_close_does_not_leak_fds(self, tmp_path):
        fd_dir = Path("/proc/self/fd")
        if not fd_dir.exists():
            pytest.skip("/proc/self/fd unavailable on this platform")

        # Warm up one store so one-time library/SQLite/Chroma globals are already open
        warm = VectorStore(collection_name="warm", storage_path=tmp_path / "warm")
        warm.initialize()
        warm.count()
        warm.close()

        baseline_fds = len(os.listdir(fd_dir))

        for i in range(30):
            vs = VectorStore(collection_name=f"col_{i}", storage_path=tmp_path / f"db_{i}")
            vs.initialize()
            assert vs.count() == 0
            vs.close()

        after_fds = len(os.listdir(fd_dir))
        assert after_fds - baseline_fds <= 5, f"Leaked file descriptors: {baseline_fds} -> {after_fds}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
