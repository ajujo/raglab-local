"""Unit tests for canonical path constants and dynamic getters in rag_lab.config."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import rag_lab.config as config


def test_docstore_sqlite_path_alias_on_fresh_import() -> None:
    """DOCSTORE_SQLITE_PATH and legacy DOCDSTORE_SQLITE_PATH must match on import."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import rag_lab.config as c; assert c.DOCSTORE_SQLITE_PATH == c.DOCDSTORE_SQLITE_PATH",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_getters_follow_direct_monkeypatch(tmp_path: Path, monkeypatch) -> None:
    """Each getter must reflect direct monkeypatches on its corresponding config constant."""
    custom_data = tmp_path / "custom_data"
    custom_storage = tmp_path / "custom_storage"
    custom_docstore = tmp_path / "custom_docstore.sqlite"
    custom_vector = tmp_path / "custom_chroma"
    custom_feedback = tmp_path / "custom_feedback.sqlite"
    custom_cache = tmp_path / "custom_cache.sqlite"

    monkeypatch.setattr(config, "DATA_DIR", custom_data)
    monkeypatch.setattr(config, "STORAGE_DIR", custom_storage)
    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", custom_docstore)
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", custom_vector)
    monkeypatch.setattr(config, "FEEDBACK_DB_PATH", custom_feedback)
    monkeypatch.setattr(config, "QUERY_CACHE_PATH", custom_cache)

    assert config.get_data_dir() == custom_data
    assert config.get_storage_dir() == custom_storage
    assert config.get_docstore_path() == custom_docstore
    assert config.get_vector_store_path() == custom_vector
    assert config.get_feedback_db_path() == custom_feedback
    assert config.get_query_cache_path() == custom_cache


def test_docstore_getter_falls_back_to_legacy_alias_when_patched(tmp_path: Path, monkeypatch) -> None:
    """get_docstore_path must honor monkeypatches to legacy DOCDSTORE_SQLITE_PATH."""
    legacy_docstore = tmp_path / "legacy_docstore.sqlite"
    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", config._DEFAULT_DOCSTORE_SQLITE_PATH)
    monkeypatch.setattr(config, "DOCDSTORE_SQLITE_PATH", legacy_docstore)

    assert config.get_docstore_path() == legacy_docstore


def test_derived_getters_follow_storage_and_data_dir_monkeypatch(tmp_path: Path, monkeypatch) -> None:
    """Derived path getters must follow STORAGE_DIR and DATA_DIR when not overridden."""
    new_data = tmp_path / "data_root"
    new_storage = tmp_path / "storage_root"

    monkeypatch.setattr(config, "DATA_DIR", new_data)
    monkeypatch.setattr(config, "STORAGE_DIR", new_storage)
    monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", config._DEFAULT_DOCSTORE_SQLITE_PATH)
    monkeypatch.setattr(config, "DOCDSTORE_SQLITE_PATH", config._DEFAULT_DOCSTORE_SQLITE_PATH)
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", config._DEFAULT_VECTOR_STORE_PATH)
    monkeypatch.setattr(config, "FEEDBACK_DB_PATH", config._DEFAULT_FEEDBACK_DB_PATH)
    monkeypatch.setattr(config, "QUERY_CACHE_PATH", config._DEFAULT_QUERY_CACHE_PATH)

    assert config.get_docstore_path() == new_storage / "docstore.sqlite"
    assert config.get_vector_store_path() == new_storage / "chroma_db"
    assert config.get_feedback_db_path() == new_storage / "docstore.sqlite"
    assert config.get_query_cache_path() == new_data / "query_cache.sqlite"


def test_getters_coerce_str_to_path(tmp_path: Path, monkeypatch) -> None:
    """Getters must return Path instances even if constants are patched with strings."""
    monkeypatch.setattr(config, "DATA_DIR", str(tmp_path / "str_data"))
    monkeypatch.setattr(config, "STORAGE_DIR", str(tmp_path / "str_storage"))

    data_dir = config.get_data_dir()
    storage_dir = config.get_storage_dir()

    assert isinstance(data_dir, Path)
    assert isinstance(storage_dir, Path)
    assert data_dir == tmp_path / "str_data"
    assert storage_dir == tmp_path / "str_storage"
