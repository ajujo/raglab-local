"""Scope guard: verify dataset-related commands and options were removed."""

from unittest.mock import Mock, call

import typer
import pytest
from typer.testing import CliRunner

from rag_lab.cli_docs import docs_app
from rag_lab.retrieval.filters import FilterSpec
from rag_lab.storage.metadata_store import MetadataStore


def _docs_command_names():
    return {cmd.name for cmd in docs_app.registered_commands}


def test_docs_delete_resolves_both_store_paths_at_invocation(tmp_path, monkeypatch):
    db_path = tmp_path / "docs.sqlite"
    vector_path = tmp_path / "vectors"
    monkeypatch.setattr("rag_lab.config.DOCSTORE_SQLITE_PATH", db_path)
    monkeypatch.setattr("rag_lab.config.VECTOR_STORE_PATH", vector_path)
    doc_store = Mock()
    doc_store.return_value.count_chunks.return_value = 1
    vector_store = Mock()
    monkeypatch.setattr("rag_lab.storage.docstore.DocStore", doc_store)
    monkeypatch.setattr("rag_lab.storage.vector_store.VectorStore", vector_store)

    result = CliRunner().invoke(docs_app, ["delete", "test-doc", "--force"])

    assert result.exit_code == 0, result.output
    assert doc_store.call_args_list == [call(db_path=db_path), call(db_path=db_path)]
    vector_store.assert_called_once_with(storage_path=vector_path)


class TestDatasetScopeRemoved:
    def test_no_set_dataset_command(self):
        assert "set-dataset" not in _docs_command_names()

    def test_no_dataset_option_in_list(self):
        import inspect
        from rag_lab.cli_docs import docs_list
        sig = inspect.signature(docs_list)
        assert "dataset" not in sig.parameters

    def test_filter_spec_has_no_dataset_id(self):
        spec = FilterSpec()
        assert not hasattr(spec, "dataset_id")

    def test_metadata_store_has_no_upsert_dataset(self):
        assert not hasattr(MetadataStore, "upsert_dataset")

    def test_metadata_store_has_no_list_datasets(self):
        assert not hasattr(MetadataStore, "list_datasets")

    def test_list_documents_has_no_dataset_id_param(self):
        import inspect
        sig = inspect.signature(MetadataStore.list_documents)
        assert "dataset_id" not in sig.parameters
