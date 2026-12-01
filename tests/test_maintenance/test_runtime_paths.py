"""Verify runtime path resolution for rag_lab.maintenance modules."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rag_lab import config
from rag_lab.maintenance import backfill_sparse, hnsw_profiles, migrate_to_v2, migrate_to_v3
from rag_lab.storage.docstore import DocStore


def _sample_chunk(chunk_id: str, doc_id: str) -> dict[str, object]:
    return {
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "text": f"Text for {chunk_id}",
        "heading_path": "Section",
        "tipo": "texto",
        "posicion_relativa": 0.1,
        "n_tokens": 4,
        "line_start": 1,
        "line_end": 2,
    }


def test_backfill_sparse_resolves_docstore_dynamically(tmp_path: Path, monkeypatch) -> None:
    first_db = tmp_path / "first.sqlite"
    ds1 = DocStore(db_path=first_db)
    ds1.initialize()
    ds1.add([_sample_chunk("c1", "d1")])
    ds1.close()

    second_db = tmp_path / "second.sqlite"
    ds2 = DocStore(db_path=second_db)
    ds2.initialize()
    ds2.close()

    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", first_db)
    first_res = backfill_sparse.backfill_sparse(dry_run=True)
    assert first_res == {"total_missing": 1, "processed": 0, "errors": 0, "dry_run": True}

    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", second_db)
    second_res = backfill_sparse.backfill_sparse(dry_run=True)
    assert second_res == {"total_missing": 0, "processed": 0, "errors": 0}


def test_migrate_to_v2_resolves_storage_and_docstore_dynamically(tmp_path: Path, monkeypatch) -> None:
    storage_dir = tmp_path / "storage"
    storage_dir.mkdir()
    db_path = storage_dir / "docstore.sqlite"

    ds = DocStore(db_path=db_path)
    ds.initialize()
    ds.add([_sample_chunk("c1", "d1")])
    ds.close()

    sparse_payload = {"c1": {"sparse": {"10": 0.75, "20": 0.25}}}
    (storage_dir / "sparse_index.json").write_text(json.dumps(sparse_payload), encoding="utf-8")

    monkeypatch.setattr(config, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", config._DEFAULT_DOCSTORE_SQLITE_PATH)
    monkeypatch.setattr(config, "DOCDSTORE_SQLITE_PATH", config._DEFAULT_DOCSTORE_SQLITE_PATH)

    result = migrate_to_v2.migrate()
    assert result["sparse_migrated_from_json"] == 1
    assert result["chunks_without_sparse"] == 0


def test_migrate_to_v3_resolves_doc_manager_path_dynamically(tmp_path: Path, monkeypatch) -> None:
    first_storage = tmp_path / "storage_a"
    second_storage = tmp_path / "storage_b"

    monkeypatch.setattr(config, "STORAGE_DIR", first_storage)
    assert migrate_to_v3.get_doc_manager_db_path() == first_storage / "doc_manager.db"

    monkeypatch.setattr(config, "STORAGE_DIR", second_storage)
    assert migrate_to_v3.get_doc_manager_db_path() == second_storage / "doc_manager.db"


def test_hnsw_profiles_resolves_vector_store_dynamically(tmp_path: Path, monkeypatch) -> None:
    loaded_paths: list[Path] = []
    client_paths: list[str] = []

    class _FakeClient:
        def __init__(self, path: str) -> None:
            client_paths.append(path)

        def get_collection(self, name: str) -> object:
            return object()

    fake_chromadb = SimpleNamespace(PersistentClient=_FakeClient)
    monkeypatch.setitem(sys.modules, "chromadb", fake_chromadb)

    def _fake_load(production_path: Path):
        loaded_paths.append(production_path)
        return ["c1"], np.zeros((1, 4), dtype=np.float32), ["doc"], [{}]

    monkeypatch.setattr(hnsw_profiles, "_load_production_embeddings", _fake_load)
    monkeypatch.setattr(hnsw_profiles, "_build_temp_collection", lambda *args, **kwargs: (object(), 1.0))
    monkeypatch.setattr(hnsw_profiles, "_measure_query_latency", lambda *args, **kwargs: (1.0, 2.0, 3.0))
    monkeypatch.setattr(hnsw_profiles, "_compute_recall", lambda *args, **kwargs: 1.0)

    first_vs = tmp_path / "custom_chroma"
    second_vs = tmp_path / "other_chroma"

    monkeypatch.setattr(config, "VECTOR_STORE_PATH", first_vs)
    hnsw_profiles.run_profile_benchmark()

    monkeypatch.setattr(config, "VECTOR_STORE_PATH", second_vs)
    hnsw_profiles.run_profile_benchmark()

    assert loaded_paths == [first_vs, second_vs]
    assert client_paths == [str(first_vs), str(second_vs)]
