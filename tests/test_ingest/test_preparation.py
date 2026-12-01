import json
from pathlib import Path
from threading import current_thread

import numpy as np
import pytest

from rag_lab import config
from rag_lab.chunking import splitter
from rag_lab.ingest import preparation
from rag_lab.ingest.manifest import compute_md5, manifest_has_hash
from rag_lab.utils import tokenizer


@pytest.fixture
def isolated_data(tmp_path, monkeypatch):
    data_dir = tmp_path / "isolated"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)

    def count_words(text):
        return len(text.split())

    monkeypatch.setattr(tokenizer, "count_tokens", count_words)
    monkeypatch.setattr(splitter, "_count_tokens", count_words)
    return data_dir


def test_prepare_document_validates_cleans_chunks_and_extracts_frontmatter(tmp_path, isolated_data):
    source = tmp_path / "source.md"
    source.write_text(
        '---\ndoc_id: " record "\ntitle: Catalog title\ndomain: Stats\nsource_type: Guide\n'
        'language: en\nversion: "2"\ntags: [manual]\n---\n# Heading\n\n'
        + "A reusable paragraph for a Markdown preparation test.\n" * 12
        + "![screenshot](data:image/png;base64,AAAA)\n",
        encoding="utf-8",
    )

    result = preparation.prepare_document(source, strict=True)

    assert isinstance(result, preparation.PrepResult)
    assert result.ok, result.error
    assert result.source_path == source
    assert result.doc_id == "record"
    assert result.content_hash == compute_md5(source)
    assert result.fm_title == "Catalog title"
    assert (result.fm_domain, result.fm_source_type, result.fm_language, result.fm_version) == (
        "Stats",
        "Guide",
        "en",
        "2",
    )
    assert result.fm_tags == ["manual"]
    assert result.fm_derived_tags == ["domain:stats", "source_type:guide", "lang:en", "version:2"]
    assert result.chunk_dicts
    assert all(chunk["doc_id"] == "record" and "base64" not in chunk["text"] for chunk in result.chunk_dicts)
    assert list((isolated_data / "cleaned").glob("*/source.md"))
    assert not (isolated_data / "ingested.jsonl").exists()


def test_prepare_document_preserves_legacy_identity_and_strict_warning_behavior(tmp_path, isolated_data):
    source = tmp_path / "legacy.md"
    source.write_text("# Legacy title\n\n" + "A paragraph without document frontmatter.\n" * 12, encoding="utf-8")

    rejected = preparation.prepare_document(source, strict=True)
    assert not rejected.ok
    assert rejected.error == f"validation failed: {rejected.validation_summary}"
    assert "warning" in rejected.validation_summary
    assert rejected.content_hash == compute_md5(source)
    assert not (isolated_data / "cleaned").exists()

    accepted = preparation.prepare_document(source, strict=False)
    assert accepted.ok, accepted.error
    assert accepted.doc_id == "legacy"
    assert accepted.fm_title == "Legacy title"
    assert accepted.validation_summary == rejected.validation_summary


def test_prepare_document_reports_validation_and_file_errors(tmp_path, isolated_data):
    empty = tmp_path / "empty.md"
    empty.touch()
    rejected = preparation.prepare_document(empty, strict=False)
    assert not rejected.ok
    assert rejected.content_hash == compute_md5(empty)
    assert rejected.error == "validation failed: 1 error"
    assert not rejected.chunk_dicts

    missing = preparation.prepare_document(tmp_path / "missing.md", strict=False)
    assert not missing.ok
    assert missing.doc_id == "missing"
    assert missing.content_hash == ""
    assert missing.error and "missing.md" in missing.error
    assert not isolated_data.exists()


@pytest.mark.parametrize("workers", [1, 2])
def test_prepare_documents_dispatches_and_preserves_results_by_path(tmp_path, monkeypatch, workers):
    paths = [tmp_path / "first.md", tmp_path / "second.md"]

    def prepare(path, strict):
        assert strict is True
        in_worker = current_thread().name.startswith("ingest-prep")
        assert in_worker == (workers > 1)
        return preparation.PrepResult(path, path.stem, path.name)

    monkeypatch.setattr(preparation, "prepare_document", prepare)
    assert preparation.prepare_documents_parallel(paths, strict=True, workers=workers) == {
        path: preparation.PrepResult(path, path.stem, path.name) for path in paths
    }
    assert preparation.prepare_documents_parallel([], strict=False, workers=workers) == {}


def test_parallel_worker_exception_only_fails_its_document(tmp_path, monkeypatch):
    failed, success = tmp_path / "failed.md", tmp_path / "success.md"

    def prepare(path, strict):
        if path == failed:
            raise RuntimeError("worker failed")
        return preparation.PrepResult(path, path.stem, "digest")

    monkeypatch.setattr(preparation, "prepare_document", prepare)
    results = preparation.prepare_documents_parallel([failed, success], strict=False, workers=2)

    assert results[failed] == preparation.PrepResult(failed, "failed", "", ok=False, error="worker failed")
    assert results[success].ok


def test_collect_markdown_paths_uses_config_explicit_path_or_sorted_directory(tmp_path, monkeypatch, caplog):
    configured = [Path("default.md")]
    monkeypatch.setattr(config, "SOURCES", configured)
    defaults = preparation.collect_markdown_paths(None)
    assert defaults == configured
    assert defaults is not configured
    for name in ("z.md", "a.md", "ignored.txt"):
        (tmp_path / name).touch()
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "hidden.md").touch()
    assert preparation.collect_markdown_paths(str(tmp_path)) == [tmp_path / "a.md", tmp_path / "z.md"]
    assert preparation.collect_markdown_paths(tmp_path / "explicit.markdown") == [tmp_path / "explicit.markdown"]

    empty = tmp_path / "empty"
    empty.mkdir()
    assert preparation.collect_markdown_paths(empty) == []
    assert f"No .md files found in {empty}" in caplog.messages


def test_attach_embedding_metadata_serializes_sparse_vectors_in_place(monkeypatch):
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "offline-model")
    monkeypatch.setattr(config, "EMBEDDING_MODEL_VERSION", "offline-version")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 3)
    monkeypatch.setattr(config, "SPARSE_FORMAT_VERSION", 42)
    chunks = [{"chunk_id": chunk_id, "text": "body"} for chunk_id in ("full", "empty", "missing")]

    preparation.attach_embedding_metadata(chunks, {"full": {9: 0.25, 2: 1.5}, "empty": []})

    assert np.frombuffer(chunks[0]["sparse_tokens"], dtype=np.int32).tolist() == [9, 2]
    assert np.frombuffer(chunks[0]["sparse_weights"], dtype=np.float32).tolist() == [0.25, 1.5]
    for chunk in chunks[1:]:
        assert chunk["sparse_tokens"] is None
        assert chunk["sparse_weights"] is None
    for chunk in chunks:
        assert chunk["text"] == "body"
        assert chunk["embedding_model_name"] == "offline-model"
        assert chunk["embedding_model_version"] == "offline-version"
        assert chunk["embedding_dim"] == 3
        assert chunk["sparse_format_version"] == 42


def test_manifest_has_hash_matches_identity_and_hash_in_the_current_data_dir(tmp_path, isolated_data, monkeypatch):
    source = tmp_path / "source.md"
    assert not manifest_has_hash(source, "digest")
    isolated_data.mkdir()
    entries = [{"doc_id": "record", "hash": "digest"}, {"doc_id": "source", "hash": "other"}]
    (isolated_data / "ingested.jsonl").write_text(
        "not-json\n\nnull\n" + "\n".join(json.dumps(entry) for entry in entries), encoding="utf-8"
    )

    assert manifest_has_hash(source, "digest", "record")
    assert manifest_has_hash(source, "other")
    assert not manifest_has_hash(source, "digest")
    assert not manifest_has_hash(source, "", "record")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path / "elsewhere")
    assert not manifest_has_hash(source, "digest", "record")
