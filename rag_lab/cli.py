"""CLI interface for the RAG-Lab system.

Provides commands for ingesting documents and querying the system.
"""

import os
import sys
from pathlib import Path

import typer
from rich.console import Console

from rag_lab.cli_chat import run_chat
from rag_lab.config import (
    EMBEDDING_DEVICE,
    RERANK_TOP_K,
)
from rag_lab.exceptions import RAGLabError, LLMConnectionError, LLMContextOverflowError
from rag_lab.storage.vector_store import VectorStore
from rag_lab.storage.fts_store import FTSStore
from rag_lab.storage.docstore import DocStore
from rag_lab.query_engine import QueryRequest, QueryStores, run_query
from rag_lab.feedback.store import (
    parse_feedback_answer,
    record_response_feedback,
)
from rag_lab.performance.report import generate_report, save_report_json
from rag_lab.logging_config import setup_logging
from rag_lab.cli_docs import docs_app, tags_app
from rag_lab.cli_eval import eval_app
from rag_lab.cli_ingest import ingest_app

app = typer.Typer(
    name="rag-lab",
    help="RAG system for SDMX Technical Notes",
    add_completion=True,
)
app.add_typer(ingest_app, name="ingest")
app.add_typer(docs_app, name="docs")
app.add_typer(tags_app, name="tags")
app.add_typer(eval_app, name="eval")

cache_app = typer.Typer(name="cache", help="Query cache management.")
app.add_typer(cache_app, name="cache")

feedback_app = typer.Typer(name="feedback", help="Chunk-level feedback management.")
app.add_typer(feedback_app, name="feedback")

console = Console()


@app.command()
def query(
    question: str = typer.Argument(..., help="The question to ask."),
    hyde: bool = typer.Option(False, "--hyde", help="Enable HyDE."),
    rewrite: bool = typer.Option(False, "--rewrite", help="Enable query rewriting."),
    fast: bool = typer.Option(False, "--fast", help="Skip reranking."),
    top_k: int = typer.Option(5, "--top-k", help="Number of chunks to retrieve."),
    no_feedback: bool = typer.Option(False, "--no-feedback", help="Disable feedback prompt."),
    profile: bool = typer.Option(False, "--profile", help="Show performance metrics."),
    no_cache: bool = typer.Option(False, "--no-cache", help="Bypass query cache for this run."),
    cpu_embedding: bool = typer.Option(
        False,
        "--cpu-embedding",
        help="Run embedding model on CPU to free GPU VRAM.",
    ),
    cpu_reranker: bool = typer.Option(
        False,
        "--cpu-reranker",
        help="Run reranker on CPU to free GPU VRAM.",
    ),
) -> None:
    """Query the RAG system with a natural language question."""
    setup_logging("INFO")
    console = Console()

    console.print(f"[bold cyan]❓ Query:[/bold cyan] {question}")

    # Determine devices
    emb_device = "cpu" if cpu_embedding else EMBEDDING_DEVICE
    rerank_device = "cpu" if cpu_reranker else os.getenv("RERANKER_DEVICE", "cuda")

    # Initialize stores early — needed for corpus fingerprint
    vector_store = VectorStore()
    fts_store = FTSStore()
    doc_store = DocStore()
    try:
        vector_store.initialize()
        fts_store.initialize()
        doc_store.initialize()

        request = QueryRequest(
            question=question,
            hyde=hyde,
            rewrite=rewrite,
            fast=fast,
            retrieval_top_k=top_k * 2,
            rerank_top_k=top_k * 2,
            context_top_k=RERANK_TOP_K,
            embedding_device=emb_device,
            reranker_device=rerank_device,
            use_cache=not no_cache,
            cache_namespace="cli",
            profile=profile,
            raise_on_verification_error=False,
        )
        stores = QueryStores(
            vector_store=vector_store,
            fts_store=fts_store,
            doc_store=doc_store,
        )

        try:
            result = run_query(request, stores)
        except LLMConnectionError as e:
            console.print(f"[bold red]LLM Error:[/bold red] {e}")
            return
        except LLMContextOverflowError as e:
            console.print(f"[bold red]Context Error:[/bold red] {e}")
            return
        except RAGLabError as e:
            console.print(f"[bold red]RAG-Lab Error:[/bold red] {e}")
            return
        except Exception as e:
            console.print(f"[bold red]Unexpected Error:[/bold red] {e}")
            return

        if result.cache_hit:
            cache_key_short = result.cache_key[:12] if result.cache_key else ""
            console.print(f"[dim]cache hit · key={cache_key_short}… · corpus={result.corpus_fingerprint}[/dim]")

        if not result.retrieved_chunks:
            console.print("[bold yellow]⚠️ No results found.[/bold yellow]")
            return

        if not result.response:
            console.print("\n[bold yellow]⚠️ El LLM no devolvió respuesta.[/bold yellow]")
            return

        if result.verification_error is not None or result.verification is None:
            console.print(f"\n[bold green]🤖 Response:[/bold green]\n{result.response}")
            if result.verification_error is not None:
                console.print(
                    f"\n[bold yellow]⚠️ Error en la capa de verificación: {result.verification_error}[/bold yellow]"
                )
            return

        verification = result.verification
        console.print(f"\n[bold green]🤖 Response:[/bold green]\n{verification.response}")

        for warning in verification.get_warnings():
            console.print(f"[bold yellow]⚠️ {warning}[/bold yellow]")

        console.print(f"\n{verification.format_verification_block()}")

        _print_feedback_hints(
            question,
            result.chunks,
            result.cache_hit,
            result.cache_key,
        )

        if profile:
            console.print(f"\n{generate_report(result.phase_durations)}")
            save_report_json(result.phase_durations)

        if not no_feedback:
            _collect_feedback(
                question=question,
                rewritten_query=None,
                hyde_used=hyde,
                chunks=result.chunks,
                final_score=verification.score_result.final_score,
                score_level=verification.score_result.confidence_level.value,
                pipeline_variant="fast" if fast else ("hyde" if hyde else "standard"),
                cache_hit=result.cache_hit,
                cache_key=result.cache_key,
                corpus_fingerprint=result.corpus_fingerprint or "",
            )
    finally:
        for store in (vector_store, fts_store, doc_store):
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()


@app.command()
def chat(
    cpu_embedding: bool = typer.Option(
        False,
        "--cpu-embedding",
        help="Run embedding model on CPU to free GPU VRAM.",
    ),
    cpu_reranker: bool = typer.Option(
        False,
        "--cpu-reranker",
        help="Run reranker model on CPU to free GPU VRAM.",
    ),
    profile: bool = typer.Option(
        False,
        "--profile",
        help="Show performance metrics per query.",
    ),
    no_cache: bool = typer.Option(
        False,
        "--no-cache",
        help="Bypass query cache for this session.",
    ),
) -> None:
    """Start an interactive chat session with document filtering."""
    setup_logging("INFO")
    run_chat(
        cpu_embedding=cpu_embedding,
        cpu_reranker=cpu_reranker,
        profile=profile,
        no_cache=no_cache,
    )


# =============================================================================
# Cache management sub-commands
# =============================================================================


@cache_app.command("stats")
def cache_stats() -> None:
    """Show query cache statistics."""
    from rag_lab.cache.query_cache import get_cache

    setup_logging("WARNING")
    s = get_cache().stats()
    console.print("[bold]Query Cache Statistics[/bold]")
    console.print(f"  enabled:        {s['enabled']}")
    console.print(f"  total entries:  {s['total_entries']}")
    console.print(f"  total hits:     {s['total_hits']}")
    console.print(f"  db size:        {s['db_size_bytes'] / 1024:.1f} KB")
    if s["oldest_entry_age_s"]:
        console.print(f"  oldest entry:   {s['oldest_entry_age_s'] // 3600}h ago")
    if s["latest_access_age_s"] and s["total_entries"]:
        console.print(f"  last accessed:  {s['latest_access_age_s'] // 60}m ago")
    ttl = s["ttl_seconds"]
    console.print(f"  TTL:            {'none' if ttl == 0 else f'{ttl // 86400}d'}")


@cache_app.command("clear")
def cache_clear(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Remove all query cache entries."""
    from rag_lab.cache.query_cache import get_cache

    setup_logging("WARNING")
    if not yes:
        typer.confirm("Clear all cache entries?", abort=True)
    n = get_cache().clear()
    console.print(f"[bold green]Cache cleared — {n} entries removed.[/bold green]")


@cache_app.command("vacuum")
def cache_vacuum() -> None:
    """Remove expired entries and compact the cache database."""
    from rag_lab.cache.query_cache import get_cache

    setup_logging("WARNING")
    get_cache().vacuum()
    console.print("[bold green]Cache vacuumed.[/bold green]")


@cache_app.command("inspect")
def cache_inspect(
    cache_key: str = typer.Argument(..., help="Full or partial cache key to inspect."),
) -> None:
    """Show metadata for a specific cache entry."""
    from rag_lab.cache.query_cache import get_cache

    setup_logging("WARNING")
    info = get_cache().inspect(cache_key)
    if info is None:
        console.print(f"[bold yellow]No entry found for key: {cache_key}[/bold yellow]")
        raise typer.Exit(1)
    console.print(f"  cache_key:   {info['cache_key'][:32]}…")
    console.print(f"  corpus_fp:   {info['corpus_fp']}")
    console.print(f"  query:       {info['query_norm']}")
    console.print(f"  age:         {info['age_s'] // 60}m")
    console.print(f"  hits:        {info['hit_count']}")


# =============================================================================
# Feedback sub-commands
# =============================================================================


@feedback_app.command("add")
def feedback_add(
    query: str = typer.Option(..., "--query", "-q", help="Query text."),
    chunk_id: str = typer.Option(..., "--chunk-id", "-c", help="Chunk ID."),
    feedback: str = typer.Option(
        ...,
        "--feedback",
        "-f",
        help=f"Feedback type: {', '.join(sorted(__import__('rag_lab.feedback.store', fromlist=['VALID_FEEDBACK']).VALID_FEEDBACK))}",
    ),
    doc_id: str = typer.Option("", "--doc-id", help="Document ID (optional if chunk-id is unique)."),
    rank: int = typer.Option(None, "--rank", help="Rank position of chunk in results."),
    rating: int = typer.Option(None, "--rating", help="Numeric rating 1-5 (optional)."),
    reason: str = typer.Option(None, "--reason", help="Short reason (optional)."),
    note: str = typer.Option(None, "--note", help="Free-text note (optional)."),
) -> None:
    """Record chunk-level feedback for a retrieval result."""
    from rag_lab.feedback.store import FeedbackStore, VALID_FEEDBACK

    setup_logging("WARNING")
    if feedback not in VALID_FEEDBACK:
        console.print(f"[bold red]Invalid feedback {feedback!r}. Valid: {sorted(VALID_FEEDBACK)}[/bold red]")
        raise typer.Exit(1)
    store = FeedbackStore()
    store.initialize()
    row_id = store.add(
        query,
        chunk_id=chunk_id,
        doc_id=doc_id,
        rank=rank,
        feedback=feedback,
        rating=rating,
        reason=reason,
        user_note=note,
    )
    store.close()
    console.print(f"[bold green]Feedback recorded (id={row_id}).[/bold green]")


@feedback_app.command("list")
def feedback_list(
    limit: int = typer.Option(20, "--limit", "-n", help="Max rows to show."),
    query_hash: str = typer.Option(None, "--query-hash", help="Filter by query hash."),
    chunk_id: str = typer.Option(None, "--chunk-id", help="Filter by chunk ID."),
    feedback_type: str = typer.Option(None, "--feedback", help="Filter by feedback type."),
) -> None:
    """List recent feedback events."""
    from rag_lab.feedback.store import FeedbackStore

    setup_logging("WARNING")
    store = FeedbackStore()
    store.initialize()
    rows = store.list(
        query_hash=query_hash,
        chunk_id=chunk_id,
        feedback=feedback_type,
        limit=limit,
    )
    store.close()
    if not rows:
        console.print("[dim]No feedback events found.[/dim]")
        return
    console.print(f"[bold]Feedback events[/bold] (showing {len(rows)})")
    for r in rows:
        chunk_short = r["chunk_id"][:16] + "…" if len(r["chunk_id"]) > 16 else r["chunk_id"]
        console.print(
            f"  [{r['id']}] {r['created_at'][:16]}  rank={r['rank'] or '-':>3}  "
            f"{r['feedback']:<12}  {chunk_short:<18}  {r['doc_id']}"
        )


@feedback_app.command("stats")
def feedback_stats() -> None:
    """Show feedback aggregate statistics."""
    from rag_lab.feedback.store import FeedbackStore

    setup_logging("WARNING")
    store = FeedbackStore()
    store.initialize()
    s = store.stats()
    store.close()
    console.print("[bold]Feedback Statistics[/bold]")
    console.print(f"  total events:    {s['total_events']}")
    console.print(f"  unique queries:  {s['unique_queries']}")
    console.print(f"  unique chunks:   {s['unique_chunks']}")
    if s["by_feedback_type"]:
        console.print("  by type:")
        for ftype, count in sorted(s["by_feedback_type"].items()):
            console.print(f"    {ftype:<16} {count}")


@feedback_app.command("export")
def feedback_export(
    output: str = typer.Option(None, "--output", "-o", help="Output file path (default: stdout)."),
    fmt: str = typer.Option("jsonl", "--format", help="Export format (only 'jsonl' supported)."),
) -> None:
    """Export all feedback events to JSONL."""
    from rag_lab.feedback.store import FeedbackStore

    setup_logging("WARNING")
    if fmt != "jsonl":
        console.print(f"[bold red]Unsupported format {fmt!r}. Only 'jsonl' is supported.[/bold red]")
        raise typer.Exit(1)
    store = FeedbackStore()
    store.initialize()
    out_path = Path(output) if output else None
    jsonl = store.export_jsonl(path=out_path)
    store.close()
    if output:
        console.print(f"[bold green]Exported to {output}[/bold green]")
    else:
        console.print(jsonl)


@feedback_app.command("clear")
def feedback_clear(
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    """Delete all feedback events."""
    from rag_lab.feedback.store import FeedbackStore

    setup_logging("WARNING")
    if not yes:
        typer.confirm("Delete all feedback events?", abort=True)
    store = FeedbackStore()
    store.initialize()
    n = store.clear()
    store.close()
    console.print(f"[bold green]Cleared — {n} events deleted.[/bold green]")


# =============================================================================
# Operational commands — thin pass-through wrappers for argparse-based tools
# =============================================================================

_OPS_CTX = {"allow_extra_args": True, "ignore_unknown_options": True}


@app.command("doctor", context_settings=_OPS_CTX, add_help_option=False)
def cmd_doctor(ctx: typer.Context) -> None:
    """System health checks (config, stores, reconcile, test query)."""
    from rag_lab.doctor import main as _main

    raise typer.Exit(_main(ctx.args))


@app.command("benchmark", context_settings=_OPS_CTX, add_help_option=False)
def cmd_benchmark(ctx: typer.Context) -> None:
    """Retrieval benchmark — compare pipeline variants.

    Examples:
      rag-lab benchmark --suite official --variants full --no-cache
      rag-lab benchmark run --suite official --variants full --no-cache
    """
    args = list(ctx.args)
    # Accept 'run' as a compatibility sub-command alias — strip before forwarding.
    if args and args[0] == "run":
        args = args[1:]
    from rag_lab.benchmark.__main__ import main as _main

    raise typer.Exit(_main(args))


@app.command("reconcile", context_settings=_OPS_CTX, add_help_option=False)
def cmd_reconcile(ctx: typer.Context) -> None:
    """Cross-store consistency check (DocStore vs ChromaDB vs FTS5)."""
    from rag_lab.maintenance.reconcile import main as _main

    raise typer.Exit(_main(ctx.args))


@app.command("diagnose", context_settings=_OPS_CTX, add_help_option=False)
def cmd_diagnose(ctx: typer.Context) -> None:
    """Full system diagnostic with optional test query."""
    from rag_lab.maintenance.diagnose import main as _main

    raise typer.Exit(_main(ctx.args))


def _print_feedback_hints(
    question: str,
    chunks: list[dict],
    cache_hit: bool,
    cache_key: str | None,
) -> None:
    """Print a compact table of top chunks with feedback command hints."""
    if not chunks:
        return
    console.print("\n[dim]── Retrieved chunks (for feedback) ──[/dim]")
    for i, c in enumerate(chunks, 1):
        cid = c.get("chunk_id", "")
        cid_short = cid[:20] + "…" if len(cid) > 20 else cid
        score = c.get("rerank_score", c.get("rrf_score", 0.0))
        doc = c.get("doc_id", "")
        console.print(f"  [dim]{i:>2}. chunk={cid_short}  doc={doc}  score={score:.3f}[/dim]")
    # Show one example command for the top chunk
    top = chunks[0]
    top_cid = top.get("chunk_id", "")
    q_escaped = question.replace('"', '\\"')
    console.print(
        f'\n[dim]  To give feedback: rag-lab feedback add --query "{q_escaped}" '
        f'--chunk-id "{top_cid}" --feedback relevant[/dim]'
    )


def _collect_feedback(
    question: str,
    rewritten_query: str | None,
    hyde_used: bool,
    chunks: list[dict],
    final_score: float,
    score_level: str,
    *,
    pipeline_variant: str = "",
    cache_hit: bool = False,
    cache_key: str | None = None,
    corpus_fingerprint: str = "",
) -> None:
    """Prompt the user for feedback and save to FeedbackStore (docstore.sqlite)."""
    console.print("\n¿Esta respuesta fue útil? [s/n] (Enter para omitir): ", end="")
    try:
        answer = sys.stdin.readline()
    except (EOFError, KeyboardInterrupt):
        return

    useful = parse_feedback_answer(answer)
    if useful is None:
        return

    record_response_feedback(
        question=question,
        chunks=chunks,
        useful=useful,
        source="cli_query",
        pipeline_variant=pipeline_variant,
        cache_hit=cache_hit,
        cache_key=cache_key,
        corpus_fingerprint=corpus_fingerprint,
        final_score=final_score,
        score_level=score_level,
        hyde_used=hyde_used,
        rewritten_query=rewritten_query,
    )
    if useful:
        console.print("[bold green]✅ Feedback guardado: Útil[/bold green]")
    else:
        console.print("[bold yellow]⚠️ Feedback guardado: No útil[/bold yellow]")


if __name__ == "__main__":
    app()
