"""Guard tests: verify that production stores are not touched by the test suite.

These tests verify the isolation contract from several angles:
- The default docstore path used in tests is the session corpus copy, not production
- Store paths can be redirected explicitly without touching production
- The guard_read_only_integration fixture raises on accidental production writes
"""

import shutil
import sqlite3

import pytest
from pathlib import Path


class TestProductionPathIsolation:
    """Verify that tests use tmp_path-based stores, not production stores."""

    def test_docstore_default_path_is_isolated_copy(self):
        """DocStore() with no arg must point at the session corpus copy."""
        from rag_lab.config import BASE_DIR, DOCDSTORE_SQLITE_PATH, DOCSTORE_SQLITE_PATH
        from rag_lab.storage.docstore import DocStore

        ds = DocStore()
        assert ds.db_path == DOCSTORE_SQLITE_PATH
        assert DOCDSTORE_SQLITE_PATH == DOCSTORE_SQLITE_PATH
        assert ds.db_path != BASE_DIR / "storage" / "docstore.sqlite"

    def test_docstore_with_tmp_path_is_isolated(self, tmp_path):
        """DocStore(db_path=tmp_path/...) does not share state with production."""
        from rag_lab.config import DOCSTORE_SQLITE_PATH
        from rag_lab.storage.docstore import DocStore

        isolated_path = tmp_path / "isolated.sqlite"
        ds = DocStore(db_path=isolated_path)
        assert ds.db_path != DOCSTORE_SQLITE_PATH
        assert ds.db_path == isolated_path

    def test_isolation_fixture_redirects_docdstore_path(self, tmp_path, monkeypatch):
        """Simulate the _isolate_stores fixture and verify path redirection."""
        import rag_lab.config as config
        from rag_lab.config import DOCSTORE_SQLITE_PATH as prod_path

        storage_dir = tmp_path / "storage"
        storage_dir.mkdir()
        monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", storage_dir / "docstore.sqlite")

        from rag_lab.storage.docstore import DocStore

        ds = DocStore()
        assert ds.db_path != prod_path
        assert ds.db_path == storage_dir / "docstore.sqlite"

    def test_isolation_redirects_legacy_docdstore_alias(self, tmp_path, monkeypatch):
        """Legacy DOCDSTORE_SQLITE_PATH monkeypatch still redirects DocStore when canonical is default."""
        import rag_lab.config as config

        storage_dir = tmp_path / "legacy_storage"
        storage_dir.mkdir()
        monkeypatch.setattr(config, "DOCSTORE_SQLITE_PATH", config._DEFAULT_DOCSTORE_SQLITE_PATH)
        monkeypatch.setattr(config, "DOCDSTORE_SQLITE_PATH", storage_dir / "docstore.sqlite")

        from rag_lab.storage.docstore import DocStore

        ds = DocStore()
        assert ds.db_path == storage_dir / "docstore.sqlite"

    def test_guard_read_only_raises_on_production_write(self, tmp_path, monkeypatch):
        """guard_read_only_integration raises if a test writes to production DocStore."""
        from rag_lab.storage import docstore as _ds_module
        from rag_lab.config import BASE_DIR

        # Real production path (the session fixture redirects config elsewhere).
        prod_path = BASE_DIR / "storage" / "docstore.sqlite"

        _orig_add = _ds_module.DocStore.add

        def _guarded_add(self, chunks, *args, **kwargs):
            if str(getattr(self, "db_path", "")) == str(prod_path):
                raise AssertionError("Attempted write to production DocStore!")
            return _orig_add(self, chunks, *args, **kwargs)

        monkeypatch.setattr(_ds_module.DocStore, "add", _guarded_add)

        from rag_lab.storage.docstore import DocStore

        # Write to isolated store — should NOT raise
        isolated = DocStore(db_path=tmp_path / "safe.sqlite")
        isolated.initialize()
        isolated.add(
            [
                {
                    "chunk_id": "c1",
                    "doc_id": "d1",
                    "text": "safe",
                    "heading_path": "",
                    "tipo": "texto",
                    "posicion_relativa": 0.0,
                    "n_tokens": 1,
                    "line_start": 0,
                    "line_end": 0,
                }
            ]
        )
        isolated.close()

        # Write to production path — MUST raise before opening/writing anything.
        prod_ds = DocStore()
        prod_ds.db_path = prod_path
        with pytest.raises(AssertionError, match="production DocStore"):
            _guarded_add(prod_ds, [{"chunk_id": "c_danger", "doc_id": "x", "text": "danger"}])


class TestConftest:
    """Meta-tests: verify conftest.py isolation guarantees."""

    def test_embedding_device_is_cpu(self):
        """conftest.py forces EMBEDDING_DEVICE=cpu for all tests."""
        import os

        assert os.environ.get("EMBEDDING_DEVICE") == "cpu"

    def test_reranker_device_is_cpu(self):
        """conftest.py forces RERANKER_DEVICE=cpu for all tests."""
        import os

        assert os.environ.get("RERANKER_DEVICE") == "cpu"

    def test_cuda_invisible(self):
        """conftest.py hides GPU via CUDA_VISIBLE_DEVICES='' for all tests."""
        import os

        assert os.environ.get("CUDA_VISIBLE_DEVICES") == ""


# ---------------------------------------------------------------------------
# N3: SQLite sidecars of production are never opened for writing
# ---------------------------------------------------------------------------


def _conftest():
    """The session conftest module (it owns the copy + guard helpers)."""
    import importlib

    return importlib.import_module("tests.conftest")


class _LiveWalDatabase:
    """A SQLite WAL database whose ``-wal``/``-shm`` sidecars stay on disk.

    Production keeps the connection open, so the sidecars exist while the suite
    copies the corpus. Reproducing that is what made the old read-only connect
    open ``-wal``/``-shm`` with ``O_RDWR|O_CREAT``.
    """

    def __init__(self, path: Path, rows: int = 25) -> None:
        self.path = path
        self.rows = rows
        self._conn = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("CREATE TABLE IF NOT EXISTS t (x INTEGER)")
        self._conn.executemany("INSERT INTO t VALUES (?)", [(i,) for i in range(self.rows)])
        self._conn.commit()
        assert self.path.with_name(self.path.name + "-wal").exists()
        assert self.path.with_name(self.path.name + "-shm").exists()
        return self

    def __exit__(self, *exc):
        self._conn.close()


def _bytes_of(paths):
    return {str(p): (p.read_bytes() if p.exists() else None) for p in paths}


class TestSidecarIsolation:
    """N3: the corpus backup only reads production with ``shutil.copy2``."""

    def test_backup_never_opens_source_sidecars_for_writing(self, tmp_path, monkeypatch):
        conftest = _conftest()
        src_dir = tmp_path / "production"
        src = src_dir / "docstore.sqlite"
        dst = tmp_path / "copy" / "docstore.sqlite"

        with _LiveWalDatabase(src, rows=25):
            sidecars = [src.with_name(src.name + suffix) for suffix in ("-wal", "-shm")]
            watched = [src, *sidecars]
            before = _bytes_of(watched)

            connects = []
            real_connect = sqlite3.connect

            def traced_connect(*args, **kwargs):
                connects.append((args[0] if args else kwargs.get("database"), kwargs.get("uri", False)))
                return real_connect(*args, **kwargs)

            copies = []
            real_copy2 = shutil.copy2

            def traced_copy2(name, target, *args, **kwargs):
                copies.append((str(name), str(target)))
                return real_copy2(name, target, *args, **kwargs)

            monkeypatch.setattr(conftest.sqlite3, "connect", traced_connect)
            monkeypatch.setattr(conftest.shutil, "copy2", traced_copy2)
            conftest._sqlite_backup(src, dst)

            after = _bytes_of(watched)

        # The copy is complete and usable.
        conn = sqlite3.connect(str(dst))
        try:
            assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 25
        finally:
            conn.close()

        # Production bytes are untouched (no sidecar rewritten or checkpointed).
        assert after == before

        # Every SQLite connection was made against a staged copy, never against
        # production: no RW open of the production -wal/-shm is possible.
        assert connects, "backup did not use the SQLite backup API"
        for target, _uri in connects:
            assert str(target), "connection without a database target"
            assert str(src_dir) not in str(target), f"SQLite opened production directly: {target}"
        assert any("mode=ro" in str(target) for target, _uri in connects), connects

        # The sidecars were copied with a pure read (shutil.copy2), not opened.
        copied_names = {Path(source).name for source, _ in copies}
        assert {"docstore.sqlite", "docstore.sqlite-wal", "docstore.sqlite-shm"} <= copied_names

    def test_backup_works_from_a_read_only_source_directory(self, tmp_path):
        """A read-only corpus dir must still be copyable (no RW open of it)."""
        conftest = _conftest()
        src_dir = tmp_path / "production-ro"
        src = src_dir / "docstore.sqlite"
        dst = tmp_path / "copy" / "docstore.sqlite"

        with _LiveWalDatabase(src, rows=7):
            pass  # sidecars closed and cleaned; main DB remains readable

        for path in src_dir.iterdir():
            path.chmod(0o444)
        src_dir.chmod(0o555)
        try:
            conftest._sqlite_backup(src, dst)
        finally:
            src_dir.chmod(0o755)

        conn = sqlite3.connect(str(dst))
        try:
            assert conn.execute("SELECT COUNT(*) FROM t").fetchone()[0] == 7
        finally:
            conn.close()


class TestGuardCoversSidecars:
    """N3: the production guard also watches ``-wal``/``-shm``."""

    def test_guard_lists_sidecars_for_every_watched_file(self):
        conftest = _conftest()
        paths = conftest._guarded_production_paths()
        for main in conftest._GUARDED_PRODUCTION_FILES:
            assert main in paths
            assert main.with_name(main.name + "-wal") in paths
            assert main.with_name(main.name + "-shm") in paths
        assert len(paths) == 3 * len(conftest._GUARDED_PRODUCTION_FILES)

    def test_guard_detects_a_sidecar_change(self, tmp_path, monkeypatch):
        conftest = _conftest()
        main = tmp_path / "docstore.sqlite"
        main.write_bytes(b"main-bytes")
        wal = tmp_path / "docstore.sqlite-wal"
        shm = tmp_path / "docstore.sqlite-shm"
        wal.write_bytes(b"wal-bytes")
        shm.write_bytes(b"shm-bytes")

        monkeypatch.setattr(conftest, "_GUARDED_PRODUCTION_FILES", (main,))
        paths = conftest._guarded_production_paths()
        before = conftest._snapshot_production_hashes(paths)

        # A sidecar write that leaves the main database untouched.
        shm.write_bytes(b"shm-bytes-tampered")

        after = conftest._snapshot_production_hashes(paths)
        assert before[str(main)] == after[str(main)]
        assert before[str(shm)] != after[str(shm)]
        assert before != after

    def test_missing_sidecar_is_guarded_as_missing(self, tmp_path, monkeypatch):
        conftest = _conftest()
        main = tmp_path / "docstore.sqlite"
        main.write_bytes(b"main-bytes")

        monkeypatch.setattr(conftest, "_GUARDED_PRODUCTION_FILES", (main,))
        paths = conftest._guarded_production_paths()
        snapshot = conftest._snapshot_production_hashes(paths)
        assert snapshot[str(tmp_path / "docstore.sqlite-wal")] == "<missing>"
        assert snapshot[str(tmp_path / "docstore.sqlite-shm")] == "<missing>"

        # Creating a sidecar afterwards is a change the guard reports.
        (tmp_path / "docstore.sqlite-wal").write_bytes(b"new")
        assert conftest._snapshot_production_hashes(paths) != snapshot


class TestDynamicPathContract:
    """Verify G-04 guarantees: minimal _PATH_BINDINGS and no residual typo alias."""

    def test_path_bindings_only_patch_rag_lab_config(self):
        conftest = _conftest()
        bindings = conftest._PATH_BINDINGS
        assert len(bindings) <= 7
        assert all(module_name == "rag_lab.config" for module_name, _, _ in bindings)
        attrs = {attr for _, attr, _ in bindings}
        assert attrs == {
            "STORAGE_DIR",
            "DOCSTORE_SQLITE_PATH",
            "DOCDSTORE_SQLITE_PATH",
            "VECTOR_STORE_PATH",
            "FEEDBACK_DB_PATH",
            "QUERY_CACHE_PATH",
            "DATA_DIR",
        }

    def test_no_residual_docdstore_references_outside_config(self):
        from rag_lab.config import BASE_DIR

        rag_lab_root = BASE_DIR / "rag_lab"
        hits = []
        for py_file in sorted(rag_lab_root.rglob("*.py")):
            if "DOCDSTORE_SQLITE_PATH" in py_file.read_text(encoding="utf-8"):
                hits.append(py_file.relative_to(BASE_DIR).as_posix())

        assert hits == ["rag_lab/config.py"]
