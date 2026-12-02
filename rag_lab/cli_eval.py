"""CLI subcommands for E2E evaluation.

rag-lab eval run   — execute the pipeline on a query suite, write JSONL
rag-lab eval list  — list previous eval runs
rag-lab eval show  — print a summary of a specific run
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from rag_lab.evaluation.config import EVAL_DEFAULT_SUITE, get_eval_output_dir
from rag_lab.logging_config import setup_logging

eval_app = typer.Typer(name="eval", help="E2E evaluation commands.")
console = Console()


@eval_app.command("run")
def eval_run(
    suite: str = typer.Option(EVAL_DEFAULT_SUITE, "--suite", help="Query suite to evaluate."),
    output: str = typer.Option(
        None,
        "--output",
        "-o",
        help="Output JSONL path. Defaults to data/eval_runs/<suite>_<timestamp>.jsonl",
    ),
    limit: int = typer.Option(None, "--limit", "-n", help="Evaluate only the first N queries."),
    queries: str = typer.Option(
        None,
        "--queries",
        help="Comma-separated query IDs to evaluate (e.g. q001,q002).",
    ),
    no_cache: bool = typer.Option(True, "--no-cache/--cache", help="Bypass query cache (default: on)."),
    top_k: int = typer.Option(50, "--top-k", help="Retrieval pool size before reranking."),
    rerank_top_k: int = typer.Option(8, "--rerank-top-k", help="Top-K chunks passed to the LLM."),
    temperature: float = typer.Option(0.0, "--temperature", help="LLM temperature."),
    with_reference_only: bool = typer.Option(
        False,
        "--with-reference-only",
        help="Keep only queries that have a non-empty expected_answer.",
    ),
    prompt_strategy: str | None = typer.Option(
        None,
        "--prompt-strategy",
        help="Prompt strategy (baseline, e8, e9, e8+e9).",
    ),
    context_window: int | None = typer.Option(
        None,
        "--context-window",
        help="Override LLM context window in tokens.",
    ),
) -> None:
    """Run the full pipeline on a query suite and write results to JSONL."""
    from rag_lab.evaluation.dataset import load_eval_samples, EvaluationError
    from rag_lab.evaluation.e2e_runner import run_eval

    setup_logging("INFO")

    if prompt_strategy is not None and prompt_strategy not in ("baseline", "e8", "e9", "e8+e9"):
        console.print(
            f"[bold red]Invalid --prompt-strategy:[/bold red] {prompt_strategy!r} "
            "(expected one of: baseline, e8, e9, e8+e9)"
        )
        raise typer.Exit(1)
    if context_window is not None and context_window <= 0:
        console.print(f"[bold red]Invalid --context-window:[/bold red] {context_window} (must be > 0)")
        raise typer.Exit(1)

    # Load samples
    try:
        samples = load_eval_samples(suite=suite, with_expected_answer_only=with_reference_only)
    except (FileNotFoundError, EvaluationError) as exc:
        console.print(f"[bold red]Error loading queries:[/bold red] {exc}")
        raise typer.Exit(1)

    # Filter by explicit query IDs
    if queries:
        ids = {q.strip() for q in queries.split(",")}
        samples = [s for s in samples if s.query_id in ids]
        if not samples:
            console.print(f"[bold red]No queries matched: {queries}[/bold red]")
            raise typer.Exit(1)

    # Apply limit
    if limit is not None:
        samples = samples[:limit]

    if not samples:
        if with_reference_only:
            console.print("[bold yellow]No samples with a reference answer to evaluate.[/bold yellow]")
        else:
            console.print("[bold yellow]No samples to evaluate.[/bold yellow]")
        raise typer.Exit(0)

    # Resolve output path
    if output:
        out_path = Path(output)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = get_eval_output_dir() / f"{suite}_{ts}.jsonl"
        out_path.parent.mkdir(parents=True, exist_ok=True)

    extra_flags = ""
    if prompt_strategy is not None:
        extra_flags += f", prompt_strategy={prompt_strategy}"
    if context_window is not None:
        extra_flags += f", context_window={context_window}"
    console.print(
        f"[bold cyan]Evaluating[/bold cyan] {len(samples)} queries "
        f"(suite={suite}, top_k={top_k}, rerank_top_k={rerank_top_k}, T={temperature}{extra_flags})"
    )
    console.print(f"[dim]Output → {out_path}[/dim]")

    run_eval(
        samples=samples,
        output_path=out_path,
        top_k=top_k,
        rerank_top_k=rerank_top_k,
        temperature=temperature,
        prompt_strategy=prompt_strategy,
        context_window=context_window,
    )

    # Summary
    n_errors = 0
    with open(out_path, encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    n_errors = sum(1 for item in lines if item.get("error"))
    avg_score = sum(item["trust_score"] for item in lines if not item.get("error")) / max(1, len(lines) - n_errors)
    avg_latency = sum(item["latency_ms"] for item in lines) // max(1, len(lines))
    used_chunks_vals = [
        item["n_used_chunks"] for item in lines if not item.get("error") and item.get("n_used_chunks") is not None
    ]

    console.print(f"\n[bold green]Done.[/bold green] {len(lines)} results written.")
    console.print(f"  Errors         : {n_errors}")
    console.print(f"  Avg trust score: {avg_score:.3f}")
    console.print(f"  Avg latency    : {avg_latency} ms")
    if used_chunks_vals:
        console.print(f"  Avg used chunks: {sum(used_chunks_vals) / len(used_chunks_vals):.2f}")
    console.print(f"  File           : {out_path}")


@eval_app.command("list")
def eval_list(
    n: int = typer.Option(10, "--limit", "-n", help="Max runs to show."),
) -> None:
    """List previous eval runs in data/eval_runs/."""
    setup_logging("WARNING")
    run_dir = get_eval_output_dir()
    if not run_dir.exists():
        console.print("[dim]No eval runs yet.[/dim]")
        return

    files = sorted(run_dir.glob("*.jsonl"), key=lambda f: f.stat().st_mtime, reverse=True)
    if not files:
        console.print("[dim]No eval runs yet.[/dim]")
        return

    table = Table(title="Eval Runs")
    table.add_column("File", style="cyan")
    table.add_column("Queries", justify="right")
    table.add_column("Errors", justify="right")
    table.add_column("Avg score", justify="right")
    table.add_column("Modified")

    for f in files[:n]:
        n_errs: int | str
        try:
            with open(f, encoding="utf-8") as fh:
                lines = [json.loads(line) for line in fh if line.strip()]
            n_errs = sum(1 for item in lines if item.get("error"))
            scores = [item["trust_score"] for item in lines if not item.get("error")]
            avg_s = f"{sum(scores) / len(scores):.3f}" if scores else "—"
        except Exception:
            lines, n_errs, avg_s = [], "?", "?"

        mtime = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        table.add_row(f.name, str(len(lines)), str(n_errs), str(avg_s), mtime)

    console.print(table)


@eval_app.command("show")
def eval_show(
    run_id: str = typer.Argument(..., help="Run file name (or prefix) from data/eval_runs/."),
) -> None:
    """Print a detailed summary of an eval run."""
    setup_logging("WARNING")
    run_dir = get_eval_output_dir()

    # Accept full name or prefix
    candidates = list(run_dir.glob(f"{run_id}*")) if run_dir.exists() else []
    if not candidates:
        console.print(f"[bold red]No run found matching '{run_id}'[/bold red]")
        raise typer.Exit(1)
    f = sorted(candidates)[-1]

    with open(f, encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]

    if not lines:
        console.print("[bold yellow]File is empty.[/bold yellow]")
        return

    errors = [item for item in lines if item.get("error")]
    ok = [item for item in lines if not item.get("error")]
    scores = [item["trust_score"] for item in ok]
    avg_score = sum(scores) / len(scores) if scores else 0.0
    avg_latency = sum(item["latency_ms"] for item in lines) // len(lines)

    used_chunks_vals = [item["n_used_chunks"] for item in ok if item.get("n_used_chunks") is not None]

    console.print(f"[bold]Run:[/bold] {f.name}")
    console.print(f"  Queries    : {len(lines)}")
    console.print(f"  Errors     : {len(errors)}")
    console.print(f"  Avg score  : {avg_score:.3f}")
    console.print(f"  Avg latency: {avg_latency} ms")
    if used_chunks_vals:
        console.print(f"  Avg used chunks: {sum(used_chunks_vals) / len(used_chunks_vals):.2f}")

    by_level: dict[str, int] = {}
    for item in ok:
        by_level[item["trust_level"]] = by_level.get(item["trust_level"], 0) + 1
    if by_level:
        console.print("  Trust levels:")
        for lvl in ("HIGH", "MEDIUM", "LOW"):
            if lvl in by_level:
                console.print(f"    {lvl:<8} {by_level[lvl]}")

    if errors:
        console.print("\n[bold red]Errors:[/bold red]")
        for e in errors:
            console.print(f"  [{e['query_id']}] {e['error']}")
