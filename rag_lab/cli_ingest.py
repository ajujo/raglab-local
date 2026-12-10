"""CLI sub-app for document ingestion and ingest-run management.

Commands::

    rag-lab ingest [--doc PATH|DIR] [--force] [--resume] [--retry-failed]
                   [--workers N] [--strict] [--cpu-embedding]
    rag-lab ingest runs     [--doc DOC_ID] [--status STATUS] [--limit N]
    rag-lab ingest batches  [--limit N]
    rag-lab ingest show     RUN_ID
    rag-lab ingest rollback RUN_ID [--force]
    rag-lab ingest retry    RUN_ID [--force]
"""

from pathlib import Path
from typing import Any, List, Optional, Sequence

import typer
from rich.console import Console
from rich.table import Table

from rag_lab import config
from rag_lab.ingest import versioning
from rag_lab.ingest.manifest import manifest_has_hash
from rag_lab.ingest.pipeline import IngestEvent, ingest_single_document, resume_or_retry_legacy_runs, run_batch_ingest
from rag_lab.ingest.preparation import PrepResult, collect_markdown_paths, prepare_document
from rag_lab.ingest.transaction import IngestBatchStore, IngestDocumentStore, IngestRunStore
from rag_lab.logging_config import setup_logging

console = Console()
ingest_app = typer.Typer(
    name="ingest", help="Ingest documents and manage ingest-run history.", invoke_without_command=True
)
_PrepResult = PrepResult

_EVENT_TEMPLATES = {
    "recovery_failed": "[red]Aborting ingest: pending version operations could not be recovered:[/red] {msg}",
    "batch_empty": "[dim]Nothing to process — all documents already completed.[/dim]",
    "doc_missing": "[yellow]Source file not found: {path} — skipping[/yellow]",
    "validation_blocked": "[red]Skipping {name}: {msg}[/red]",
    "doc_started": "[bold cyan]Ingesting: {name}[/bold cyan]",
    "doc_failed": "[red]Failed {name}: {msg}[/red]",
    "doc_embed_failed": "[red]Failed {name}: {msg}[/red]",
    "doc_rolled_back": "[red]Failed {name}: {msg}[/red]",
    "doc_denied": "[red]Denied {name}: {msg}[/red]",
    "doc_revalidation_failed": "[red]Authorization changed before publish: {msg}[/red]",
    "doc_committed": "[bold green]Ingested {chunks} chunks from {name}[/bold green]",
    "legacy_nothing_to_do": "[green]Nothing to resume or retry.[/green]",
    "legacy_reingesting": "[cyan]Re-ingesting {doc_id!r} (previous run={run_id})[/cyan]",
}


def _render_ingest_event(event: IngestEvent) -> None:
    """Render structured pipeline events to the Rich console."""
    kind = event.kind
    name = event.path.name if event.path is not None else (event.doc_id or "")

    if kind == "batch_started":
        d = event.details
        console.print(
            f"[bold cyan]Batch {event.batch_id}: preparing {d.get('total_docs', 0)} document(s) "
            f"(workers={d.get('workers', 1)})...[/bold cyan]"
        )
    elif kind == "validation_issue":
        sev = str(event.details.get("severity", "INFO"))
        color = {"ERROR": "red", "WARN": "yellow", "INFO": "dim"}.get(sev, "white")
        console.print(f"  [{color}]{sev:<5}[/{color}] [{event.details.get('code', '')}]: {event.message}")
    elif kind == "doc_skipped":
        console.print(f"[dim]{event.details.get('label', 'SKIPPED')}: {name}[/dim]")
    elif kind == "legacy_runs_found":
        d = event.details
        console.print(f"[yellow]Found {d.get('count', 0)} {d.get('status', '')} run(s) — rolling back...[/yellow]")
    elif kind == "legacy_source_missing":
        console.print(
            f"[red]Source file missing for run {event.run_id}: {event.details.get('source_path')!r} — skipped[/red]"
        )
    elif (template := _EVENT_TEMPLATES.get(kind)) is not None:
        console.print(
            template.format(
                name=name,
                path=event.path,
                msg=event.message,
                chunks=event.chunks_count or 0,
                doc_id=event.doc_id,
                run_id=event.run_id,
            )
        )


def _open_doc_store() -> Any:
    from rag_lab.storage.docstore import DocStore

    ds = DocStore()
    ds.initialize()
    return ds


def _open_vector_store() -> Any:
    from rag_lab.storage.vector_store import VectorStore

    vs = VectorStore()
    vs.initialize()
    return vs


def _require_run_for_mutation(ds: Any, run_id: str, force: bool, action: str) -> dict[str, Any]:
    """Fetch an ingest run and verify it is eligible for rollback or retry."""
    run = IngestRunStore(ds._conn).get(run_id)
    if not run:
        console.print(f"[red]Run not found: {run_id}[/red]")
        raise typer.Exit(1)
    if run["status"] not in ("FAILED", "IN_PROGRESS") and not force:
        console.print(f"[yellow]Run {run_id} has status {run['status']!r}. Use --force to {action} anyway.[/yellow]")
        raise typer.Exit(1)
    return run


def _prepare_no_db(source_path: Path, strict: bool) -> _PrepResult:
    """Compatibility wrapper around ``rag_lab.ingest.preparation.prepare_document``."""
    return prepare_document(source_path, strict)


def _manifest_has_hash(source_path: Path, content_hash: str, doc_id: Optional[str] = None) -> bool:
    """Compatibility wrapper around ``rag_lab.ingest.manifest.manifest_has_hash``."""
    return manifest_has_hash(source_path, content_hash, doc_id=doc_id)


def _collect_paths(doc_arg: Optional[str]) -> List[Path]:
    """Resolve --doc argument to a list of Markdown paths."""
    paths = collect_markdown_paths(doc_arg)
    if doc_arg is not None and Path(doc_arg).is_dir() and not paths:
        console.print(f"[yellow]No .md files found in {doc_arg}[/yellow]")
    return paths


def _run_batch_ingest(
    paths: List[Path],
    doc_store: Any,
    vector_store: Any,
    force: bool,
    device: str,
    strict: bool,
    workers: int = 1,
    source_desc: str = "",
    resume_batch_id: Optional[str] = None,
) -> dict[str, Any]:
    """Compatibility wrapper around ``rag_lab.ingest.pipeline.run_batch_ingest``."""
    return run_batch_ingest(
        paths=paths,
        doc_store=doc_store,
        vector_store=vector_store,
        force=force,
        device=device,
        strict=strict,
        workers=workers,
        source_desc=source_desc,
        resume_batch_id=resume_batch_id,
        on_event=_render_ingest_event,
    )


def _ingest_one(
    source_path: Path,
    doc_store: Any,
    vector_store: Any,
    force: bool,
    device: str,
    strict: bool = False,
) -> int:
    """Compatibility wrapper around ``rag_lab.ingest.pipeline.ingest_single_document``."""
    return ingest_single_document(
        source_path=source_path,
        doc_store=doc_store,
        vector_store=vector_store,
        force=force,
        device=device,
        strict=strict,
        on_event=_render_ingest_event,
    )


def _handle_legacy_resume_retry(
    *,
    doc_store: Any,
    vector_store: Any,
    device: str,
    strict: bool,
    workers: int,
    resume: bool,
    retry_failed: bool,
) -> None:
    """Delegate legacy stale/failed ingest_runs recovery to the pipeline."""
    del workers
    resume_or_retry_legacy_runs(
        doc_store=doc_store,
        vector_store=vector_store,
        device=device,
        strict=strict,
        resume=resume,
        retry_failed=retry_failed,
        on_event=_render_ingest_event,
    )


def _print_batch_summary(summary: dict[str, Any]) -> None:
    """Print a human-readable ingest summary."""
    e = summary["elapsed_s"]
    elapsed_str = f"{e:.1f}s" if e < 60 else f"{int(e) // 60}m{int(e) % 60:02d}s"
    console.print(f"\n[bold]Ingest batch {summary['batch_id']} completed:[/bold]")
    for key in ("committed", "skipped", "failed"):
        console.print(f"  {key:<12}{summary[key]}")
    console.print(f"  chunks      {summary['total_chunks']}")
    console.print(f"  elapsed     {elapsed_str}")
    if summary["failed"] > 0:
        console.print("\n[yellow]To retry failed documents:[/yellow]\n  rag-lab ingest --retry-failed")


@ingest_app.callback(invoke_without_command=True)
def ingest_main(
    ctx: typer.Context,
    doc: Optional[str] = typer.Option(None, "--doc", help="Path to a document file or directory of .md files."),
    force: bool = typer.Option(False, "--force", help="Force re-ingestion even if content hash unchanged."),
    resume: bool = typer.Option(
        False, "--resume", help="Resume the most recent incomplete batch (PENDING/FAILED docs)."
    ),
    retry_failed: bool = typer.Option(False, "--retry-failed", help="Re-ingest all FAILED/ROLLED_BACK documents."),
    workers: Optional[int] = typer.Option(
        None, "--workers", "-w", help="Worker threads for parallel validation+chunking (default: INGEST_MAX_WORKERS)."
    ),
    cpu_embedding: bool = typer.Option(False, "--cpu-embedding", help="Run embedding on CPU."),
    strict: bool = typer.Option(False, "--strict", help="Treat validation warnings as errors."),
) -> None:
    """Ingest one or more Markdown documents: validate, chunk, embed, and store."""
    if ctx.invoked_subcommand is not None:
        return

    setup_logging("INFO")
    n_workers = workers if workers is not None else config.INGEST_MAX_WORKERS
    device = "cpu" if cpu_embedding else config.EMBEDDING_DEVICE
    doc_store = _open_doc_store()
    vector_store = None
    try:
        vector_store = _open_vector_store()
        try:
            versioning.recover_pending_ops(doc_store._conn, vector_store)
        except Exception as exc:
            console.print(f"[red]Aborting ingest: pending version operations could not be recovered:[/red] {exc}")
            raise typer.Exit(1)

        if resume:
            batch_id = IngestBatchStore(doc_store._conn).get_latest_incomplete()
            if batch_id is None:
                console.print("[yellow]No incomplete batch found. Checking for stale IN_PROGRESS runs...[/yellow]")
                _handle_legacy_resume_retry(
                    doc_store=doc_store,
                    vector_store=vector_store,
                    device=device,
                    strict=strict,
                    workers=n_workers,
                    resume=True,
                    retry_failed=False,
                )
            else:
                resumable = IngestDocumentStore(doc_store._conn).list_resumable(batch_id)
                if not resumable:
                    console.print(f"[green]Batch {batch_id} has no pending documents.[/green]")
                else:
                    console.print(f"[yellow]Resuming batch {batch_id}: {len(resumable)} document(s) pending[/yellow]")
                    summary = _run_batch_ingest(
                        paths=[Path(r["path"]) for r in resumable],
                        doc_store=doc_store,
                        vector_store=vector_store,
                        force=True,
                        device=device,
                        strict=strict,
                        workers=n_workers,
                        resume_batch_id=batch_id,
                    )
                    _print_batch_summary(summary)
            return

        if retry_failed:
            failed_docs = IngestDocumentStore(doc_store._conn).list_failed()
            if not failed_docs:
                console.print(
                    "[yellow]No failed documents in ingest_documents. Checking legacy ingest_runs...[/yellow]"
                )
                _handle_legacy_resume_retry(
                    doc_store=doc_store,
                    vector_store=vector_store,
                    device=device,
                    strict=strict,
                    workers=n_workers,
                    resume=False,
                    retry_failed=True,
                )
            else:
                console.print(f"[yellow]Re-ingesting {len(failed_docs)} failed document(s)...[/yellow]")
                summary = _run_batch_ingest(
                    paths=[Path(r["path"]) for r in failed_docs],
                    doc_store=doc_store,
                    vector_store=vector_store,
                    force=True,
                    device=device,
                    strict=strict,
                    workers=n_workers,
                )
                _print_batch_summary(summary)
            return

        paths = _collect_paths(doc)
        if paths:
            summary = _run_batch_ingest(
                paths=paths,
                doc_store=doc_store,
                vector_store=vector_store,
                force=force,
                device=device,
                strict=strict,
                workers=n_workers,
                source_desc=doc or "SOURCES",
            )
            _print_batch_summary(summary)
    finally:
        for store in (vector_store, doc_store):
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()


def _render_table(title: str, columns: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> None:
    t = Table(title=title)
    for col in columns:
        t.add_column(col, no_wrap=True)
    for row in rows:
        t.add_row(*row)
    console.print(t)


@ingest_app.command("runs")
def ingest_runs(
    doc_id: Optional[str] = typer.Option(None, "--doc", help="Filter by doc_id."),
    status: Optional[str] = typer.Option(
        None, "--status", help="Filter by status (IN_PROGRESS, COMMITTED, FAILED, ROLLED_BACK)."
    ),
    limit: int = typer.Option(20, "--limit", help="Maximum rows to show."),
) -> None:
    """List recent ingest runs (low-level per-document transaction records)."""
    ds = _open_doc_store()
    runs = IngestRunStore(ds._conn).list_runs(doc_id=doc_id, status=status, limit=limit)
    ds.close()
    if not runs:
        console.print("[dim]No ingest runs found.[/dim]")
        return

    colors = {"COMMITTED": "green", "FAILED": "red", "ROLLED_BACK": "yellow", "IN_PROGRESS": "cyan", "PENDING": "dim"}
    cols = (
        "run_id",
        "doc_id",
        "status",
        "started_at",
        "finished_at",
        "chunks_expected",
        "chunks_written_chroma",
        "chunks_written_docstore",
    )
    rows = [
        (
            r["run_id"],
            r["doc_id"],
            f"[{colors.get(r['status'], 'white')}]{r['status']}[/{colors.get(r['status'], 'white')}]",
            r["started_at"] or "",
            r["finished_at"] or "",
            str(r["chunks_expected"]),
            str(r["chunks_written_chroma"]),
            str(r["chunks_written_docstore"]),
        )
        for r in runs
    ]
    _render_table(f"Ingest runs ({len(runs)})", cols, rows)


@ingest_app.command("batches")
def ingest_batches_cmd(limit: int = typer.Option(20, "--limit", help="Maximum rows to show.")) -> None:
    """List recent ingest batches."""
    ds = _open_doc_store()
    batches = IngestBatchStore(ds._conn).list_batches(limit=limit)
    ds.close()
    if not batches:
        console.print("[dim]No ingest batches found.[/dim]")
        return

    colors = {"COMPLETED": "green", "PARTIAL": "yellow", "FAILED": "red", "IN_PROGRESS": "cyan"}
    cols = (
        "batch_id",
        "status",
        "started_at",
        "finished_at",
        "committed_docs",
        "skipped_docs",
        "failed_docs",
        "total_chunks",
    )
    rows = [
        (
            b["batch_id"],
            f"[{colors.get(b['status'], 'white')}]{b['status']}[/{colors.get(b['status'], 'white')}]",
            (b["started_at"] or "")[:16],
            (b["finished_at"] or "")[:16],
            str(b["committed_docs"]),
            str(b["skipped_docs"]),
            str(b["failed_docs"]),
            str(b["total_chunks"]),
        )
        for b in batches
    ]
    _render_table(f"Ingest batches ({len(batches)})", cols, rows)


@ingest_app.command("show")
def ingest_show(run_id: str = typer.Argument(..., help="Run ID to display.")) -> None:
    """Show full details for a specific ingest run."""
    ds = _open_doc_store()
    run = IngestRunStore(ds._conn).get(run_id)
    ds.close()

    if not run:
        console.print(f"[red]Run not found: {run_id}[/red]")
        raise typer.Exit(1)
    for k, v in run.items():
        console.print(f"  [bold]{k:<30}[/bold] {v}")


@ingest_app.command("rollback")
def ingest_rollback(
    run_id: str = typer.Argument(..., help="Run ID to roll back."),
    force: bool = typer.Option(False, "--force", help="Roll back even if run is COMMITTED or already ROLLED_BACK."),
) -> None:
    """Roll back a FAILED or stale IN_PROGRESS run (compensation delete)."""
    ds = _open_doc_store()
    vs = None
    try:
        run = _require_run_for_mutation(ds, run_id, force, "roll back")
        vs = _open_vector_store()
        result = versioning.admin_rollback(run_id, ds._conn, vs)
    finally:
        for store in (vs, ds):
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()

    if result["status"] in ("error", "refused"):
        color = "red" if result["status"] == "error" else "yellow"
        console.print(f"[{color}]{result['reason']}[/{color}]")
        raise typer.Exit(1)
    console.print(
        f"[green]Rolled back run {run_id} (doc_id={run['doc_id']!r}); "
        f"restored_previous_version={result.get('restored_previous')}[/green]"
    )


@ingest_app.command("retry")
def ingest_retry(
    run_id: str = typer.Argument(..., help="Run ID of a FAILED run to retry."),
    force: bool = typer.Option(False, "--force", help="Retry even if run is not in FAILED status."),
    cpu_embedding: bool = typer.Option(False, "--cpu-embedding"),
    strict: bool = typer.Option(False, "--strict", help="Treat validation warnings as errors."),
) -> None:
    """Roll back a FAILED run and re-ingest the document from scratch."""
    setup_logging("INFO")
    device = "cpu" if cpu_embedding else config.EMBEDDING_DEVICE
    ds = _open_doc_store()
    vs = None
    try:
        run = _require_run_for_mutation(ds, run_id, force, "retry")
        vs = _open_vector_store()

        if run["status"] in ("FAILED", "IN_PROGRESS"):
            result = versioning.admin_rollback(run_id, ds._conn, vs)
            if result["status"] == "refused":
                console.print(f"[yellow]{result['reason']}[/yellow]")

        source_path = Path(run["source_path"]) if run["source_path"] else None
        if not source_path or not source_path.exists():
            console.print(f"[red]Source file not found: {run['source_path']!r}. Cannot retry.[/red]")
            raise typer.Exit(1)

        _ingest_one(source_path=source_path, doc_store=ds, vector_store=vs, force=True, device=device, strict=strict)
    finally:
        for store in (vs, ds):
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()
