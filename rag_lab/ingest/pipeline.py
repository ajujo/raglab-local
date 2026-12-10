"""Transactional ingest orchestration without Typer or Rich dependencies."""

from __future__ import annotations

import logging
import sqlite3
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from rag_lab import config
from rag_lab.chunking import splitter
from rag_lab.embedding import encoder
from rag_lab.ingest import (
    cleaner,
    frontmatter,
    manifest,
    markdown_contract,
    ownership,
    preparation,
    transaction,
    versioning,
)
from rag_lab.ingest.preparation import PrepResult
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.metadata_store import MetadataStore
from rag_lab.storage.vector_store import VectorStore

logger = logging.getLogger(__name__)

__all__ = [
    "EventCallback",
    "IngestEvent",
    "ingest_single_document",
    "resume_or_retry_legacy_runs",
    "run_batch_ingest",
]


@dataclass(frozen=True)
class IngestEvent:
    """Structured progress or diagnostic event emitted by the ingest pipeline."""

    kind: str
    message: str = ""
    doc_id: str | None = None
    path: Path | None = None
    batch_id: str | None = None
    run_id: str | None = None
    chunks_count: int | None = None
    details: dict[str, Any] = field(default_factory=dict)


EventCallback = Callable[[IngestEvent], None]


def _emit(on_event: EventCallback | None, event: IngestEvent) -> None:
    if on_event is not None:
        on_event(event)


def _get_conn(doc_store: Any) -> sqlite3.Connection:
    conn = getattr(doc_store, "_conn", None)
    if isinstance(conn, sqlite3.Connection):
        return conn
    require_conn = getattr(doc_store, "_require_conn", None)
    if callable(require_conn):
        resolved = require_conn()
        if isinstance(resolved, sqlite3.Connection):
            return resolved
    if conn is not None:
        return conn
    raise sqlite3.ProgrammingError("DocStore connection is unavailable")


def _classification_for_prep(prep: PrepResult) -> ownership.Classification:
    return ownership.classification_from_fields(
        prep.fm_title,
        prep.fm_domain,
        prep.fm_source_type,
        prep.fm_language,
        prep.fm_version,
        prep.fm_tags + prep.fm_derived_tags,
    )


def _evaluate_ownership(
    conn: sqlite3.Connection,
    vector_store: Any,
    prep: PrepResult,
    *,
    force: bool,
) -> ownership.Decision:
    return ownership.evaluate(
        conn,
        vector_store,
        doc_id=prep.doc_id,
        origin_path=prep.source_path,
        content_hash=prep.content_hash,
        chunk_dicts=prep.chunk_dicts,
        classification=_classification_for_prep(prep),
        force=force,
    )


def _revalidate_ownership(
    conn: sqlite3.Connection,
    vector_store: Any,
    prep: PrepResult,
    initial_decision: ownership.Decision,
    *,
    force: bool,
) -> tuple[bool, ownership.Decision]:
    """Re-check ownership immediately before publish to guard against TOCTOU drift."""
    revalidate = _evaluate_ownership(conn, vector_store, prep, force=force)
    unchanged = (
        not revalidate.is_denied()
        and not revalidate.is_noop()
        and revalidate.kind is initial_decision.kind
        and revalidate.active_run_id == initial_decision.active_run_id
        and revalidate.generation == initial_decision.generation
    )
    return unchanged, revalidate


def _publish_document(
    *,
    prep: PrepResult,
    dense_embeddings: Any,
    doc_store: DocStore,
    vector_store: Any,
    on_txn_started: Callable[[str | None], None] | None = None,
) -> str | None:
    """Write vectors, chunks, FTS5 and metadata inside one transaction, then update manifest."""
    conn = _get_conn(doc_store)
    doc_id = prep.doc_id
    chunk_dicts = prep.chunk_dicts
    chunk_ids = [str(chunk.get("chunk_id", "")) for chunk in chunk_dicts]
    n_sparse = sum(1 for chunk in chunk_dicts if chunk.get("sparse_tokens") is not None)

    with transaction.IngestTransaction(
        doc_id,
        prep.source_path,
        doc_store,
        vector_store=vector_store,
        chunk_ids=chunk_ids,
        content_hash=prep.content_hash,
    ) as txn:
        if on_txn_started is not None:
            on_txn_started(txn.run_id)

        txn.update(chunks_expected=len(chunk_dicts))
        vector_store.add(
            ids=chunk_ids,
            embeddings=dense_embeddings,
            documents=[str(chunk.get("text", "")) for chunk in chunk_dicts],
            metadatas=[{"heading_path": chunk.get("heading_path", ""), "doc_id": doc_id} for chunk in chunk_dicts],
        )
        txn.update(chunks_written_chroma=len(chunk_dicts))

        doc_store.add(chunk_dicts)
        txn.update(
            chunks_written_docstore=len(chunk_dicts),
            chunks_written_fts5=len(chunk_dicts),
            chunks_written_sparse=n_sparse,
        )

        ms = MetadataStore(conn=conn)
        ms.upsert_document(
            doc_id,
            path=str(prep.source_path),
            content_hash=prep.content_hash,
            title=prep.fm_title,
            domain=prep.fm_domain,
            source_type=prep.fm_source_type,
            language=prep.fm_language,
            version=prep.fm_version,
        )
        for tag in prep.fm_tags + prep.fm_derived_tags:
            ms.assign_tag(doc_id, tag)
        txn.update(metadata_written=1)
        run_id = txn.run_id

    try:
        manifest.create_manifest(prep.source_path, force=True, doc_id=doc_id)
    except Exception as exc:
        logger.warning("Advisory manifest update failed for %r: %s", doc_id, exc)

    return run_id


def run_batch_ingest(
    paths: Sequence[Path],
    doc_store: DocStore,
    vector_store: Any,
    force: bool,
    device: str,
    strict: bool,
    workers: int = 1,
    source_desc: str = "",
    resume_batch_id: str | None = None,
    *,
    on_event: EventCallback | None = None,
) -> dict[str, Any]:
    """Run parallel-prepare, sequential-embed and single-writer transactional publish."""
    t_start = time.time()
    conn = _get_conn(doc_store)
    batch_store = transaction.IngestBatchStore(conn)
    idc_store = transaction.IngestDocumentStore(conn)

    try:
        versioning.recover_pending_ops(conn, vector_store)
    except Exception as exc:
        logger.error("Aborting ingest; pending version operations could not be recovered: %s", exc)
        _emit(on_event, IngestEvent(kind="recovery_failed", message=str(exc)))
        return {
            "batch_id": None,
            "committed": 0,
            "skipped": 0,
            "failed": len(paths),
            "total_chunks": 0,
            "elapsed_s": 0.0,
        }

    if resume_batch_id:
        batch_id = resume_batch_id
    else:
        batch_id = batch_store.create(source_path=source_desc or None)
        batch_store.update(batch_id, total_docs=len(paths))

    pending_ids: dict[Path, int] = {}
    if resume_batch_id:
        existing = {row["path"]: row for row in idc_store.list_by_batch(batch_id)}
        for sp in paths:
            key = str(sp)
            if key in existing:
                row = existing[key]
                if row["status"] in ("COMMITTED", "SKIPPED"):
                    continue
                idc_store.set_status(
                    row["id"],
                    "PENDING",
                    retry_count=row["retry_count"] + 1,
                    error_message=None,
                )
                pending_ids[sp] = row["id"]
            else:
                pending_ids[sp] = idc_store.create(batch_id, sp.stem, key)
    else:
        for sp in paths:
            pending_ids[sp] = idc_store.create(batch_id, sp.stem, str(sp))

    paths_to_process = [sp for sp in paths if sp in pending_ids]
    if not paths_to_process:
        _emit(
            on_event,
            IngestEvent(
                kind="batch_empty",
                batch_id=batch_id,
                message="Nothing to process — all documents already completed.",
            ),
        )
        batch_store.finalize(batch_id)
        return {
            "batch_id": batch_id,
            "committed": 0,
            "skipped": 0,
            "failed": 0,
            "total_chunks": 0,
            "elapsed_s": 0.0,
        }

    _emit(
        on_event,
        IngestEvent(
            kind="batch_started",
            batch_id=batch_id,
            details={"total_docs": len(paths_to_process), "workers": workers},
        ),
    )

    prep_results = preparation.prepare_documents_parallel(
        paths_to_process,
        strict=strict,
        workers=workers,
    )

    validated_preps: list[tuple[int, PrepResult, ownership.Decision]] = []
    skipped_count = 0
    failed_count = 0
    seen_doc_ids: dict[str, str] = {}

    for sp in paths_to_process:
        entry_id = pending_ids[sp]
        result = prep_results[sp]

        if not result.ok:
            idc_store.set_status(
                entry_id,
                "FAILED",
                error_message=result.error,
                validation_summary=result.validation_summary,
                finished_at=transaction._now(),
            )
            failed_count += 1
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_failed",
                    doc_id=result.doc_id,
                    path=sp,
                    batch_id=batch_id,
                    message=result.error or "",
                    details={"stage": "prepare"},
                ),
            )
            continue

        idc_store.update(
            entry_id,
            doc_id=result.doc_id,
            content_hash=result.content_hash or None,
        )

        prior_path = seen_doc_ids.get(result.doc_id)
        if prior_path is not None and ownership.normalize_path(prior_path) != ownership.normalize_path(
            result.source_path
        ):
            conflict = f"duplicate doc_id {result.doc_id!r}: already claimed by {prior_path!r} in this batch"
            idc_store.set_status(
                entry_id,
                "FAILED",
                error_message=conflict,
                finished_at=transaction._now(),
            )
            failed_count += 1
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_failed",
                    doc_id=result.doc_id,
                    path=sp,
                    batch_id=batch_id,
                    message=conflict,
                    details={"stage": "duplicate_doc_id"},
                ),
            )
            continue
        seen_doc_ids[result.doc_id] = str(result.source_path)

        decision = _evaluate_ownership(conn, vector_store, result, force=force)
        if decision.is_denied():
            idc_store.set_status(
                entry_id,
                "FAILED",
                error_message=f"{decision.kind.value}: {decision.reason}",
                finished_at=transaction._now(),
            )
            failed_count += 1
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_denied",
                    doc_id=result.doc_id,
                    path=sp,
                    batch_id=batch_id,
                    message=decision.reason,
                    details={"decision": decision.kind.value},
                ),
            )
            continue
        if decision.is_noop():
            label = "SKIPPED" if decision.kind is ownership.DecisionKind.NOOP_OWNER else "NOOP-EQUIV"
            idc_store.set_status(
                entry_id,
                "SKIPPED",
                content_hash=result.content_hash,
                validation_summary=f"{decision.kind.value}: {decision.reason}",
                finished_at=transaction._now(),
            )
            skipped_count += 1
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_skipped",
                    doc_id=result.doc_id,
                    path=sp,
                    batch_id=batch_id,
                    message=decision.reason,
                    details={"label": label, "decision": decision.kind.value},
                ),
            )
            continue

        idc_store.set_status(
            entry_id,
            "VALIDATED",
            content_hash=result.content_hash,
            validation_summary=result.validation_summary,
        )
        validated_preps.append((entry_id, result, decision))

    embedded_preps: list[tuple[int, PrepResult, Any, ownership.Decision]] = []
    for entry_id, result, decision in validated_preps:
        idc_store.set_status(entry_id, "EMBEDDING")
        try:
            dense_embs, sparse_embs = encoder.encode_chunks(
                result.chunk_dicts,
                batch_size=config.EMBEDDING_BATCH_SIZE,
                device=device,
            )
            preparation.attach_embedding_metadata(result.chunk_dicts, sparse_embs)
            embedded_preps.append((entry_id, result, dense_embs, decision))
        except Exception as exc:
            idc_store.set_status(
                entry_id,
                "FAILED",
                error_message=str(exc)[:500],
                finished_at=transaction._now(),
            )
            failed_count += 1
            logger.error("Embedding failed for %s: %s", result.source_path, exc)
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_embed_failed",
                    doc_id=result.doc_id,
                    path=result.source_path,
                    batch_id=batch_id,
                    message=str(exc),
                ),
            )

    committed_count = 0
    total_chunks_written = 0

    for entry_id, result, dense_embs, decision in embedded_preps:
        unchanged, revalidate = _revalidate_ownership(conn, vector_store, result, decision, force=force)
        if not unchanged:
            idc_store.set_status(
                entry_id,
                "FAILED",
                error_message=(f"authorization changed before publish: {revalidate.kind.value}: {revalidate.reason}"),
                finished_at=transaction._now(),
            )
            failed_count += 1
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_revalidation_failed",
                    doc_id=result.doc_id,
                    path=result.source_path,
                    batch_id=batch_id,
                    message=revalidate.reason,
                    details={"decision": revalidate.kind.value},
                ),
            )
            continue

        idc_store.set_status(entry_id, "WRITING")

        def _link_run(run_id: str | None, *, _entry_id: int = entry_id) -> None:
            if run_id is not None:
                idc_store.update(_entry_id, run_id=run_id)

        try:
            run_id = _publish_document(
                prep=result,
                dense_embeddings=dense_embs,
                doc_store=doc_store,
                vector_store=vector_store,
                on_txn_started=_link_run,
            )
            idc_store.set_status(
                entry_id,
                "COMMITTED",
                chunks_count=len(result.chunk_dicts),
                finished_at=transaction._now(),
            )
            committed_count += 1
            total_chunks_written += len(result.chunk_dicts)
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_committed",
                    doc_id=result.doc_id,
                    path=result.source_path,
                    batch_id=batch_id,
                    run_id=run_id,
                    chunks_count=len(result.chunk_dicts),
                ),
            )
        except Exception as exc:
            idc_store.set_status(
                entry_id,
                "ROLLED_BACK",
                error_message=str(exc)[:500],
                finished_at=transaction._now(),
            )
            failed_count += 1
            logger.error("Publish failed and rolled back for %s: %s", result.source_path, exc)
            _emit(
                on_event,
                IngestEvent(
                    kind="doc_rolled_back",
                    doc_id=result.doc_id,
                    path=result.source_path,
                    batch_id=batch_id,
                    message=str(exc),
                ),
            )

    batch_store.finalize(batch_id)
    elapsed = time.time() - t_start

    return {
        "batch_id": batch_id,
        "committed": committed_count,
        "skipped": skipped_count,
        "failed": failed_count,
        "total_chunks": total_chunks_written,
        "elapsed_s": elapsed,
    }


def ingest_single_document(
    source_path: Path,
    doc_store: DocStore,
    vector_store: Any,
    force: bool,
    device: str,
    strict: bool = False,
    *,
    on_event: EventCallback | None = None,
) -> int:
    """Validate, chunk, embed and transactionally publish a single Markdown document."""
    if not source_path.exists():
        logger.warning("Source file not found: %s — skipping", source_path)
        _emit(on_event, IngestEvent(kind="doc_missing", path=source_path))
        return 0

    report = markdown_contract.validate_markdown(source_path)
    for issue in report.issues:
        _emit(
            on_event,
            IngestEvent(
                kind="validation_issue",
                path=source_path,
                message=issue.message,
                details={
                    "severity": issue.severity.value,
                    "code": issue.code,
                    "line_number": issue.line_number,
                },
            ),
        )

    if report.has_errors or (strict and report.has_warnings):
        reason = "validation errors" if report.has_errors else "validation warnings (--strict mode)"
        _emit(
            on_event,
            IngestEvent(kind="validation_blocked", path=source_path, message=reason),
        )
        return 0

    _emit(on_event, IngestEvent(kind="doc_started", path=source_path))

    content_hash = manifest.compute_md5(source_path)
    raw_text = source_path.read_text(encoding="utf-8")
    fm = frontmatter.parse_frontmatter(raw_text)
    title = fm.title or frontmatter.extract_h1_title(raw_text)
    doc_id = (fm.doc_id or "").strip() or source_path.stem

    cleaned_path = cleaner.clean_document(source_path)
    cleaned_text = cleaned_path.read_text(encoding="utf-8")
    chunks = splitter.chunk_document(
        cleaned_text,
        doc_id=doc_id,
        max_tokens=config.CHUNK_MAX_TOKENS,
        overlap=config.CHUNK_OVERLAP,
    )
    logger.info("Created %d chunks from %s", len(chunks), source_path.name)

    prep = PrepResult(
        source_path=source_path,
        doc_id=doc_id,
        content_hash=content_hash,
        chunk_dicts=[chunk.to_dict() for chunk in chunks],
        validation_summary=report.summary(),
        fm_title=title,
        fm_domain=fm.domain,
        fm_source_type=fm.source_type,
        fm_language=fm.language,
        fm_version=fm.version,
        fm_tags=fm.tags,
        fm_derived_tags=fm.derived_tags,
    )

    conn = _get_conn(doc_store)
    decision = _evaluate_ownership(conn, vector_store, prep, force=force)
    if decision.is_denied():
        _emit(
            on_event,
            IngestEvent(
                kind="doc_denied",
                doc_id=prep.doc_id,
                path=source_path,
                message=decision.reason,
                details={"decision": decision.kind.value},
            ),
        )
        return 0
    if decision.is_noop():
        label = (
            "NO-OP (owner)" if decision.kind is ownership.DecisionKind.NOOP_OWNER else "NO-OP (equivalent other source)"
        )
        _emit(
            on_event,
            IngestEvent(
                kind="doc_skipped",
                doc_id=prep.doc_id,
                path=source_path,
                message=decision.reason,
                details={"label": label, "decision": decision.kind.value},
            ),
        )
        return 0

    dense_embeddings, sparse_embeddings = encoder.encode_chunks(
        prep.chunk_dicts,
        batch_size=config.EMBEDDING_BATCH_SIZE,
        device=device,
    )
    preparation.attach_embedding_metadata(prep.chunk_dicts, sparse_embeddings)

    unchanged, revalidate = _revalidate_ownership(conn, vector_store, prep, decision, force=force)
    if not unchanged:
        _emit(
            on_event,
            IngestEvent(
                kind="doc_revalidation_failed",
                doc_id=prep.doc_id,
                path=source_path,
                message=revalidate.reason,
                details={"decision": revalidate.kind.value},
            ),
        )
        return 0

    run_id = _publish_document(
        prep=prep,
        dense_embeddings=dense_embeddings,
        doc_store=doc_store,
        vector_store=vector_store,
    )
    _emit(
        on_event,
        IngestEvent(
            kind="doc_committed",
            doc_id=prep.doc_id,
            path=source_path,
            run_id=run_id,
            chunks_count=len(prep.chunk_dicts),
        ),
    )
    return len(prep.chunk_dicts)


def resume_or_retry_legacy_runs(
    *,
    doc_store: DocStore,
    vector_store: Any,
    device: str,
    strict: bool,
    resume: bool,
    retry_failed: bool,
    on_event: EventCallback | None = None,
) -> dict[str, int]:
    """Roll back and re-ingest legacy stale IN_PROGRESS or FAILED ingest_runs."""
    conn = _get_conn(doc_store)
    store = transaction.IngestRunStore(conn)
    targets: list[dict[str, Any]] = []

    if resume:
        stale = store.get_stale_in_progress()
        if stale:
            _emit(
                on_event,
                IngestEvent(
                    kind="legacy_runs_found",
                    details={"status": "IN_PROGRESS", "count": len(stale)},
                ),
            )
        targets.extend(stale)

    if retry_failed:
        failed = store.get_failed()
        if failed:
            _emit(
                on_event,
                IngestEvent(
                    kind="legacy_runs_found",
                    details={"status": "FAILED", "count": len(failed)},
                ),
            )
        targets.extend(failed)

    if not targets:
        _emit(on_event, IngestEvent(kind="legacy_nothing_to_do"))
        return {"targets": 0, "reingested": 0, "skipped_missing": 0, "chunks": 0}

    owns_vs = vector_store is None
    resolved_vs = VectorStore() if vector_store is None else vector_store
    reingested = 0
    skipped_missing = 0
    total_chunks = 0

    try:
        if owns_vs:
            try:
                resolved_vs.initialize()
            except Exception as exc:
                logger.warning("Legacy vector store initialization failed: %s", exc)

        for run in targets:
            versioning.admin_rollback(run["run_id"], conn, resolved_vs)

            source_path = Path(run["source_path"]) if run["source_path"] else None
            if not source_path or not source_path.exists():
                _emit(
                    on_event,
                    IngestEvent(
                        kind="legacy_source_missing",
                        doc_id=run.get("doc_id"),
                        run_id=run["run_id"],
                        details={"source_path": run.get("source_path")},
                    ),
                )
                skipped_missing += 1
                continue

            _emit(
                on_event,
                IngestEvent(
                    kind="legacy_reingesting",
                    doc_id=run.get("doc_id"),
                    path=source_path,
                    run_id=run["run_id"],
                ),
            )
            chunks = ingest_single_document(
                source_path=source_path,
                doc_store=doc_store,
                vector_store=resolved_vs,
                force=True,
                device=device,
                strict=strict,
                on_event=on_event,
            )
            if chunks > 0:
                reingested += 1
                total_chunks += chunks

        return {
            "targets": len(targets),
            "reingested": reingested,
            "skipped_missing": skipped_missing,
            "chunks": total_chunks,
        }
    finally:
        if owns_vs:
            close_fn = getattr(resolved_vs, "close", None)
            if callable(close_fn):
                close_fn()
