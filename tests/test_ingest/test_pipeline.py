from __future__ import annotations

import ast
import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from rag_lab import config
from rag_lab.chunking import splitter
from rag_lab.ingest import manifest, ownership, pipeline, transaction, versioning
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.metadata_store import MetadataStore
from rag_lab.utils import tokenizer


class FakeVectorStore:
    """In-memory VectorStore double supporting full versioning snapshot/restore."""

    supports_versioning = True

    def __init__(self) -> None:
        self.vectors: dict[str, tuple[str, str, list[float], dict[str, Any]]] = {}
        self.add_threads: list[str] = []
        self.fail_on_add = False

    def initialize(self) -> None:
        return None

    def add(
        self,
        ids: list[str],
        embeddings: Any = None,
        documents: list[str] | None = None,
        metadatas: list[dict[str, Any]] | None = None,
    ) -> None:
        self.add_threads.append(threading.current_thread().name)
        if self.fail_on_add:
            raise RuntimeError("simulated chroma failure")
        docs = list(documents or [])
        metas = list(metadatas or [])
        emb_list = embeddings.tolist() if hasattr(embeddings, "tolist") else list(embeddings or [])
        for idx, cid in enumerate(ids):
            meta = dict(metas[idx]) if idx < len(metas) else {}
            doc_id = str(meta.get("doc_id", ""))
            text = docs[idx] if idx < len(docs) else ""
            emb = [float(x) for x in emb_list[idx]] if idx < len(emb_list) else [0.0, 0.0, 0.0]
            self.vectors[str(cid)] = (doc_id, text, emb, meta)

    def delete_by_doc_id(self, doc_id: str) -> int:
        to_remove = [cid for cid, (did, _, _, _) in self.vectors.items() if did == str(doc_id)]
        for cid in to_remove:
            del self.vectors[cid]
        return len(to_remove)

    def delete_ids(self, ids: list[str]) -> None:
        for cid in ids:
            self.vectors.pop(str(cid), None)

    def get_by_doc_id(self, doc_id: str) -> dict[str, list[Any]]:
        entries = [(cid, text, emb, meta) for cid, (did, text, emb, meta) in self.vectors.items() if did == str(doc_id)]
        return {
            "ids": [e[0] for e in entries],
            "documents": [e[1] for e in entries],
            "embeddings": [e[2] for e in entries],
            "metadatas": [e[3] for e in entries],
        }

    def restore_vectors(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ) -> None:
        self.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, DocStore, FakeVectorStore]:
    data_dir = tmp_path / "isolated_data"
    monkeypatch.setattr(config, "DATA_DIR", data_dir)
    monkeypatch.setattr(config, "EMBEDDING_MODEL", "offline-bge")
    monkeypatch.setattr(config, "EMBEDDING_MODEL_VERSION", "v-test")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 3)
    monkeypatch.setattr(config, "SPARSE_FORMAT_VERSION", 2)

    def count_words(text: str) -> int:
        return len(text.split())

    monkeypatch.setattr(tokenizer, "count_tokens", count_words)
    monkeypatch.setattr(splitter, "_count_tokens", count_words)

    def fake_encode(
        chunk_dicts: list[dict[str, Any]],
        batch_size: int = 8,
        device: str = "cpu",
    ) -> tuple[np.ndarray, dict[str, dict[int, float]]]:
        n = len(chunk_dicts)
        dense = np.arange(n * 3, dtype=np.float32).reshape(n, 3) + 0.5
        sparse = {str(c["chunk_id"]): {idx + 1: 0.75} for idx, c in enumerate(chunk_dicts)}
        return dense, sparse

    monkeypatch.setattr(pipeline.encoder, "encode_chunks", fake_encode)

    ds = DocStore(db_path=tmp_path / "docstore.sqlite")
    ds.initialize()
    vs = FakeVectorStore()
    yield data_dir, ds, vs
    ds.close()


def _write_md(
    directory: Path,
    name: str,
    *,
    doc_id: str | None = None,
    title: str = "Test Document",
    body_text: str = "This paragraph provides enough words for semantic chunking and validation checks.",
) -> Path:
    frontmatter_lines = []
    if doc_id is not None:
        frontmatter_lines = [
            "---",
            f"doc_id: {doc_id}",
            f"title: {title}",
            "domain: stats",
            "source_type: guide",
            "language: en",
            'version: "1.0"',
            "tags: [core]",
            "---",
        ]
    content = "\n".join(frontmatter_lines + [f"# {title}", "", "## Section", "", body_text * 3, ""])
    path = directory / f"{name}.md"
    path.write_text(content, encoding="utf-8")
    return path


def test_pipeline_has_zero_cli_ui_dependencies_and_no_chunks_jsonl() -> None:
    source = Path(pipeline.__file__).read_text(encoding="utf-8")
    assert "chunks.jsonl" not in source

    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    forbidden = {"typer", "rich", "rag_lab.cli_ingest", "cli_ingest"}
    for mod in imported:
        assert mod.split(".")[0] not in forbidden
        assert "cli_ingest" not in mod


def test_run_batch_ingest_happy_path_commits_stores_manifest_and_events(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
) -> None:
    data_dir, ds, vs = isolated_env
    doc_path = _write_md(tmp_path, "alpha_file", doc_id="alpha-id", title="Alpha Catalog")
    events: list[pipeline.IngestEvent] = []

    summary = pipeline.run_batch_ingest(
        [doc_path],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=True,
        source_desc="unit-suite",
        on_event=events.append,
    )

    assert summary["batch_id"] is not None
    assert summary["committed"] == 1
    assert summary["skipped"] == 0
    assert summary["failed"] == 0
    assert summary["total_chunks"] > 0

    batch = transaction.IngestBatchStore(ds._conn).get(summary["batch_id"])
    assert batch is not None
    assert batch["status"] == "COMPLETED"
    assert batch["committed_docs"] == 1

    batch_docs = transaction.IngestDocumentStore(ds._conn).list_by_batch(summary["batch_id"])
    assert len(batch_docs) == 1
    assert batch_docs[0]["doc_id"] == "alpha-id"
    assert batch_docs[0]["status"] == "COMMITTED"
    assert batch_docs[0]["run_id"] is not None

    run = transaction.IngestRunStore(ds._conn).get(batch_docs[0]["run_id"])
    assert run is not None
    assert run["status"] == "COMMITTED"
    assert run["chunks_written_sparse"] == summary["total_chunks"]

    ms = MetadataStore(conn=ds._conn)
    doc_meta = ms.get_document("alpha-id")
    assert doc_meta is not None
    assert doc_meta["title"] == "Alpha Catalog"
    assert set(doc_meta["tags"]) >= {"core", "domain:stats", "source_type:guide", "lang:en", "version:1.0"}

    assert ds.count_chunks("alpha-id") == summary["total_chunks"]
    assert (
        ds._conn.execute("SELECT COUNT(*) FROM chunks_fts WHERE doc_id='alpha-id'").fetchone()[0]
        == summary["total_chunks"]
    )
    assert len(vs.get_by_doc_id("alpha-id")["ids"]) == summary["total_chunks"]

    manifest_path = data_dir / "ingested.jsonl"
    assert manifest_path.exists()
    entries = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any(e["doc_id"] == "alpha-id" and e["hash"] == manifest.compute_md5(doc_path) for e in entries)

    kinds = [ev.kind for ev in events]
    assert kinds == ["batch_started", "doc_committed"]
    assert events[1].chunks_count == summary["total_chunks"]


def test_run_batch_ingest_recovers_pending_ops_first_and_aborts_on_failure(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ds, vs = isolated_env
    doc_path = _write_md(tmp_path, "doc_recover", doc_id="doc-recover")
    call_order: list[str] = []

    original_create = transaction.IngestBatchStore.create

    def tracked_create(self: transaction.IngestBatchStore, source_path: Any = None) -> str:
        call_order.append("create_batch")
        return original_create(self, source_path=source_path)

    def tracked_recover(conn: Any, vector_store: Any = None) -> int:
        call_order.append("recover")
        return 0

    monkeypatch.setattr(transaction.IngestBatchStore, "create", tracked_create)
    monkeypatch.setattr(versioning, "recover_pending_ops", tracked_recover)

    summary = pipeline.run_batch_ingest([doc_path], ds, vs, force=False, device="cpu", strict=False)
    assert summary["committed"] == 1
    assert call_order[:2] == ["recover", "create_batch"]

    events: list[pipeline.IngestEvent] = []

    def fail_recover(conn: Any, vector_store: Any = None) -> int:
        raise versioning.VersioningError("corrupt journal")

    monkeypatch.setattr(versioning, "recover_pending_ops", fail_recover)
    batches_before = len(transaction.IngestBatchStore(ds._conn).list_batches(limit=50))

    aborted = pipeline.run_batch_ingest(
        [doc_path],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=False,
        on_event=events.append,
    )
    assert aborted == {
        "batch_id": None,
        "committed": 0,
        "skipped": 0,
        "failed": 1,
        "total_chunks": 0,
        "elapsed_s": 0.0,
    }
    assert len(transaction.IngestBatchStore(ds._conn).list_batches(limit=50)) == batches_before
    assert [ev.kind for ev in events] == ["recovery_failed"]


def test_run_batch_ingest_enforces_single_writer_with_parallel_workers(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
) -> None:
    _, ds, vs = isolated_env
    paths = [
        _write_md(tmp_path, f"worker_{i}", doc_id=f"worker-{i}", body_text=f"Unique worker body {i}. ")
        for i in range(3)
    ]
    docstore_threads: list[str] = []
    original_add = ds.add

    def recording_add(chunks: list[dict[str, Any]]) -> None:
        docstore_threads.append(threading.current_thread().name)
        original_add(chunks)

    ds.add = recording_add  # type: ignore[method-assign]
    summary = pipeline.run_batch_ingest(paths, ds, vs, force=False, device="cpu", strict=False, workers=2)

    assert summary["committed"] == 3
    assert docstore_threads and all("ingest-prep" not in t for t in docstore_threads)
    assert vs.add_threads and all("ingest-prep" not in t for t in vs.add_threads)


def test_run_batch_ingest_deduplicates_doc_id_using_normalize_path(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
) -> None:
    _, ds, vs = isolated_env
    first = _write_md(tmp_path, "first", doc_id="shared-id", body_text="First file content with words. ")
    second = _write_md(tmp_path, "second", doc_id="shared-id", body_text="Second file content with words. ")
    alias = tmp_path / "alias_to_first.md"
    alias.symlink_to(first)

    events: list[pipeline.IngestEvent] = []
    first_summary = pipeline.run_batch_ingest(
        [first, second],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=False,
        on_event=events.append,
    )

    assert first_summary["committed"] == 1
    assert first_summary["skipped"] == 0
    assert first_summary["failed"] == 1

    failed_events = [ev for ev in events if ev.kind == "doc_failed"]
    assert len(failed_events) == 1
    assert failed_events[0].path == second
    assert failed_events[0].details.get("stage") == "duplicate_doc_id"
    assert "duplicate doc_id 'shared-id'" in failed_events[0].message

    recheck_events: list[pipeline.IngestEvent] = []
    second_summary = pipeline.run_batch_ingest(
        [first, second, alias],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=False,
        on_event=recheck_events.append,
    )
    assert second_summary["committed"] == 0
    assert second_summary["skipped"] == 2
    assert second_summary["failed"] == 1

    skipped_paths = [ev.path for ev in recheck_events if ev.kind == "doc_skipped"]
    assert skipped_paths == [first, alias]
    recheck_failed = [ev for ev in recheck_events if ev.kind == "doc_failed"]
    assert len(recheck_failed) == 1 and recheck_failed[0].details.get("stage") == "duplicate_doc_id"


def test_run_batch_ingest_ownership_noop_equivalent_and_deny(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ds, vs = isolated_env
    owner = _write_md(tmp_path, "owner", doc_id="owned-doc", body_text="Exact canonical text for ownership. ")
    equivalent = _write_md(tmp_path, "equiv", doc_id="owned-doc", body_text="Exact canonical text for ownership. ")
    intruder = _write_md(tmp_path, "intruder", doc_id="owned-doc", body_text="Conflicting modified content! ")

    assert pipeline.run_batch_ingest([owner], ds, vs, force=False, device="cpu", strict=False)["committed"] == 1

    encode_calls = 0
    real_encode = pipeline.encoder.encode_chunks

    def counting_encode(*args: Any, **kwargs: Any) -> Any:
        nonlocal encode_calls
        encode_calls += 1
        return real_encode(*args, **kwargs)

    monkeypatch.setattr(pipeline.encoder, "encode_chunks", counting_encode)

    events_noop: list[pipeline.IngestEvent] = []
    res_owner = pipeline.run_batch_ingest(
        [owner], ds, vs, force=False, device="cpu", strict=False, on_event=events_noop.append
    )
    res_equiv = pipeline.run_batch_ingest(
        [equivalent], ds, vs, force=False, device="cpu", strict=False, on_event=events_noop.append
    )
    res_deny = pipeline.run_batch_ingest(
        [intruder], ds, vs, force=False, device="cpu", strict=False, on_event=events_noop.append
    )

    assert res_owner["skipped"] == 1 and res_owner["committed"] == 0
    assert res_equiv["skipped"] == 1 and res_equiv["committed"] == 0
    assert res_deny["failed"] == 1 and res_deny["committed"] == 0
    assert encode_calls == 0

    skipped = [ev for ev in events_noop if ev.kind == "doc_skipped"]
    assert skipped[0].details["label"] == "SKIPPED"
    assert skipped[1].details["label"] == "NOOP-EQUIV"
    denied = [ev for ev in events_noop if ev.kind == "doc_denied"]
    assert len(denied) == 1 and denied[0].details["decision"] == ownership.DecisionKind.DENY_NOT_OWNER.value


def test_run_batch_ingest_toctou_revalidation_blocks_changed_decision(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, ds, vs = isolated_env
    doc_path = _write_md(tmp_path, "toctou", doc_id="toctou-doc")
    real_evaluate = ownership.evaluate
    calls = 0

    def drifting_evaluate(*args: Any, **kwargs: Any) -> ownership.Decision:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_evaluate(*args, **kwargs)
        return ownership.Decision(ownership.DecisionKind.DENY_INCOHERENT, "drifted before publish")

    monkeypatch.setattr(ownership, "evaluate", drifting_evaluate)
    events: list[pipeline.IngestEvent] = []
    summary = pipeline.run_batch_ingest(
        [doc_path], ds, vs, force=False, device="cpu", strict=False, on_event=events.append
    )

    assert summary["committed"] == 0
    assert summary["failed"] == 1
    assert ds.count_chunks("toctou-doc") == 0
    assert not (data_dir / "ingested.jsonl").exists()
    assert any(ev.kind == "doc_revalidation_failed" for ev in events)


def test_run_batch_ingest_rolls_back_and_skips_manifest_on_publish_failure(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, ds, vs = isolated_env
    doc_path = _write_md(tmp_path, "rollback_doc", doc_id="rb-doc", body_text="Original committed body text. ")
    assert pipeline.run_batch_ingest([doc_path], ds, vs, force=False, device="cpu", strict=False)["committed"] == 1

    original_chunks = ds._conn.execute(
        "SELECT chunk_id, text FROM chunks WHERE doc_id='rb-doc' ORDER BY chunk_id"
    ).fetchall()
    original_hash = manifest.compute_md5(doc_path)

    doc_path.write_text(
        "---\ndoc_id: rb-doc\ntitle: Updated\n---\n# Updated\n\n## New\n\nBroken second version content. " * 3,
        encoding="utf-8",
    )

    def failing_docstore_add(_chunks: list[dict[str, Any]]) -> None:
        raise RuntimeError("sqlite write error")

    monkeypatch.setattr(ds, "add", failing_docstore_add)
    events: list[pipeline.IngestEvent] = []

    summary = pipeline.run_batch_ingest(
        [doc_path], ds, vs, force=True, device="cpu", strict=False, on_event=events.append
    )

    assert summary["committed"] == 0
    assert summary["failed"] == 1
    assert (
        ds._conn.execute("SELECT chunk_id, text FROM chunks WHERE doc_id='rb-doc' ORDER BY chunk_id").fetchall()
        == original_chunks
    )
    assert len(vs.get_by_doc_id("rb-doc")["ids"]) == len(original_chunks)

    batch_docs = transaction.IngestDocumentStore(ds._conn).list_by_batch(summary["batch_id"])
    assert batch_docs[0]["status"] == "ROLLED_BACK"
    assert any(ev.kind == "doc_rolled_back" for ev in events)

    manifest_entries = [
        json.loads(line) for line in (data_dir / "ingested.jsonl").read_text(encoding="utf-8").splitlines() if line
    ]
    assert manifest_entries[0]["hash"] == original_hash


def test_advisory_manifest_failure_does_not_abort_commit(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ds, vs = isolated_env
    doc_path = _write_md(tmp_path, "manifest_err", doc_id="manifest-err")

    def boom(*args: Any, **kwargs: Any) -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(manifest, "create_manifest", boom)
    summary = pipeline.run_batch_ingest([doc_path], ds, vs, force=False, device="cpu", strict=False)

    assert summary["committed"] == 1
    assert summary["failed"] == 0
    assert ds.count_chunks("manifest-err") > 0


def test_run_batch_ingest_resume_and_partial_failures(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, ds, vs = isolated_env
    good = _write_md(tmp_path, "good", doc_id="good-doc")
    pending = _write_md(tmp_path, "pending", doc_id="pending-doc")
    bad = tmp_path / "bad.md"
    bad.write_text("   ", encoding="utf-8")

    bs = transaction.IngestBatchStore(ds._conn)
    idc = transaction.IngestDocumentStore(ds._conn)
    batch_id = bs.create(source_path="resume-test")
    bs.update(batch_id, total_docs=2)
    row_good = idc.create(batch_id, good.stem, str(good))
    idc.set_status(row_good, "COMMITTED", chunks_count=1)
    row_pending = idc.create(batch_id, pending.stem, str(pending))
    idc.set_status(row_pending, "FAILED", retry_count=1, error_message="old error")

    events: list[pipeline.IngestEvent] = []
    resumed = pipeline.run_batch_ingest(
        [good, pending],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=False,
        resume_batch_id=batch_id,
        on_event=events.append,
    )
    assert resumed["committed"] == 1
    assert ds.count_chunks("good-doc") == 0
    assert ds.count_chunks("pending-doc") > 0
    assert idc.get_by_id(row_pending)["retry_count"] == 2

    empty_events: list[pipeline.IngestEvent] = []
    already_done = pipeline.run_batch_ingest(
        [good, pending],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=False,
        resume_batch_id=batch_id,
        on_event=empty_events.append,
    )
    assert already_done["committed"] == 0
    assert [ev.kind for ev in empty_events] == ["batch_empty"]

    embed_fail_doc = _write_md(tmp_path, "embed_fail", doc_id="embed-fail-doc")

    def flaky_encode(chunk_dicts: list[dict[str, Any]], **kwargs: Any) -> Any:
        if chunk_dicts and chunk_dicts[0]["doc_id"] == "embed-fail-doc":
            raise RuntimeError("encoder OOM")
        dense = np.ones((len(chunk_dicts), 3), dtype=np.float32)
        return dense, {}

    monkeypatch.setattr(pipeline.encoder, "encode_chunks", flaky_encode)
    ok_doc = _write_md(tmp_path, "ok_doc", doc_id="ok-doc")
    partial_events: list[pipeline.IngestEvent] = []
    partial = pipeline.run_batch_ingest(
        [ok_doc, bad, embed_fail_doc],
        ds,
        vs,
        force=False,
        device="cpu",
        strict=False,
        on_event=partial_events.append,
    )
    assert partial["committed"] == 1
    assert partial["failed"] == 2
    assert bs.get(partial["batch_id"])["status"] == "PARTIAL"
    assert any(ev.kind == "doc_failed" and ev.path == bad for ev in partial_events)
    assert any(ev.kind == "doc_embed_failed" and ev.path == embed_fail_doc for ev in partial_events)


def test_ingest_single_document_paths_and_toctou(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, ds, vs = isolated_env
    events: list[pipeline.IngestEvent] = []

    missing = tmp_path / "missing.md"
    assert pipeline.ingest_single_document(missing, ds, vs, force=False, device="cpu", on_event=events.append) == 0
    assert events[-1].kind == "doc_missing"

    warn_only = tmp_path / "warn_only.md"
    warn_only.write_text("## No H1\n\nSome content words for warning check.\n" * 4, encoding="utf-8")
    assert (
        pipeline.ingest_single_document(
            warn_only, ds, vs, force=False, device="cpu", strict=True, on_event=events.append
        )
        == 0
    )
    assert any(ev.kind == "validation_issue" for ev in events)
    assert events[-1].kind == "validation_blocked"

    valid = _write_md(tmp_path, "single_doc", doc_id="single-id")
    n_chunks = pipeline.ingest_single_document(
        valid, ds, vs, force=False, device="cpu", strict=True, on_event=events.append
    )
    assert n_chunks > 0
    assert events[-1].kind == "doc_committed"
    assert events[-1].chunks_count == n_chunks
    assert (data_dir / "ingested.jsonl").exists()

    noop_events: list[pipeline.IngestEvent] = []
    assert pipeline.ingest_single_document(valid, ds, vs, force=False, device="cpu", on_event=noop_events.append) == 0
    assert noop_events[-1].kind == "doc_skipped"

    other = _write_md(tmp_path, "other_single", doc_id="single-id", body_text="Different text from non-owner. ")
    deny_events: list[pipeline.IngestEvent] = []
    assert pipeline.ingest_single_document(other, ds, vs, force=False, device="cpu", on_event=deny_events.append) == 0
    assert deny_events[-1].kind == "doc_denied"

    valid.write_text(
        "---\ndoc_id: single-id\ntitle: Updated\n---\n# Updated\n\n## S\n\nUpdated text for TOCTOU test. " * 3,
        encoding="utf-8",
    )
    real_eval = ownership.evaluate
    calls = 0

    def drift(*args: Any, **kwargs: Any) -> ownership.Decision:
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_eval(*args, **kwargs)
        return ownership.Decision(ownership.DecisionKind.DENY_INCOHERENT, "state changed")

    monkeypatch.setattr(ownership, "evaluate", drift)
    toctou_events: list[pipeline.IngestEvent] = []
    assert pipeline.ingest_single_document(valid, ds, vs, force=True, device="cpu", on_event=toctou_events.append) == 0
    assert toctou_events[-1].kind == "doc_revalidation_failed"


def test_resume_or_retry_legacy_runs_handles_empty_missing_and_reingest(
    tmp_path: Path,
    isolated_env: tuple[Path, DocStore, FakeVectorStore],
) -> None:
    _, ds, vs = isolated_env

    empty_events: list[pipeline.IngestEvent] = []
    empty_res = pipeline.resume_or_retry_legacy_runs(
        doc_store=ds,
        vector_store=vs,
        device="cpu",
        strict=False,
        resume=True,
        retry_failed=True,
        on_event=empty_events.append,
    )
    assert empty_res == {"targets": 0, "reingested": 0, "skipped_missing": 0, "chunks": 0}
    assert [ev.kind for ev in empty_events] == ["legacy_nothing_to_do"]

    existing_path = _write_md(tmp_path, "legacy_ok", doc_id="legacy-ok")
    missing_path = tmp_path / "gone.md"

    run_store = transaction.IngestRunStore(ds._conn)
    run_store.create("stale-run-1", "legacy-ok", str(existing_path))
    ds._conn.execute("UPDATE ingest_runs SET started_at = datetime('now', '-120 minutes') WHERE run_id = 'stale-run-1'")
    run_store.create("failed-run-2", "legacy-missing", str(missing_path))
    run_store.update("failed-run-2", status="FAILED")
    ds._conn.commit()

    events: list[pipeline.IngestEvent] = []
    res = pipeline.resume_or_retry_legacy_runs(
        doc_store=ds,
        vector_store=vs,
        device="cpu",
        strict=False,
        resume=True,
        retry_failed=True,
        on_event=events.append,
    )

    assert res["targets"] == 2
    assert res["reingested"] == 1
    assert res["skipped_missing"] == 1
    assert res["chunks"] == ds.count_chunks("legacy-ok")
    assert run_store.get("stale-run-1")["status"] == "ROLLED_BACK"
    assert run_store.get("failed-run-2")["status"] == "ROLLED_BACK"

    event_kinds = [ev.kind for ev in events]
    assert "legacy_runs_found" in event_kinds
    assert "legacy_reingesting" in event_kinds
    assert "legacy_source_missing" in event_kinds
    assert "doc_committed" in event_kinds
