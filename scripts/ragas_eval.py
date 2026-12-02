"""RAGAS evaluator — runs in the 'ragas' conda env, NOT in rag-lab.

Reads a JSONL file produced by `rag-lab eval run` and evaluates it with
RAGAS metrics using an external LLM-as-judge (DeepSeek via OpenRouter).

Usage (from ragas env):
    python scripts/ragas_eval.py --input data/eval_runs/v1.21_baseline.jsonl
    python scripts/ragas_eval.py --input /tmp/f3_smoke.jsonl --metrics faithfulness
    python scripts/ragas_eval.py --input FILE --metrics faithfulness,answer_relevancy

Environment variables required (in .env or shell):
    OPENROUTER_API_KEY          API key for OpenRouter
    OPENROUTER_JUDGE_MODEL      Model slug (default: deepseek/deepseek-v4-flash)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Force embeddings to CPU — GPU is occupied by the local LLM server
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

# Allow importing rag_lab modules (applicability helpers) when running from
# the ragas env, where rag_lab is not installed as a package.
_REPO_ROOT = Path(__file__).parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Conservative concurrency for the judge: OpenRouter answers 402
# in_flight_budget_exhausted (and sometimes TimeoutError) when too many
# 8-chunk prompts are judged at once.
DEFAULT_MAX_WORKERS = 3


def _positive_int(value: str) -> int:
    """argparse type for ``--max-workers``: an integer >= 1."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--max-workers must be an integer >= 1, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"--max-workers must be >= 1, got {parsed}")
    return parsed


def load_env() -> None:
    """Load .env from repo root if present."""
    env_path = _REPO_ROOT / ".env"
    if env_path.exists():
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())


def get_judge_llm():
    """Build a ragas-compatible LLM wrapper pointing at OpenRouter/DeepSeek."""
    from langchain_openai import ChatOpenAI
    from ragas.llms import LangchainLLMWrapper

    api_key = os.environ.get("OPENROUTER_API_KEY")
    model = os.environ.get("OPENROUTER_JUDGE_MODEL", "deepseek/deepseek-v4-flash")

    if not api_key:
        sys.exit("ERROR: OPENROUTER_API_KEY not set. Add it to .env or export it.")

    chat_llm = ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
        model=model,
        temperature=0,
        default_headers={
            "HTTP-Referer": "https://github.com/ajujo/raglab-local",
            "X-Title": "RAG-Lab evaluation",
        },
    )
    return LangchainLLMWrapper(chat_llm)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_ragas_dataset(
    rows: list[dict],
    answer_field: str = "answer_for_eval",
    include_ground_truth: bool = False,
):
    """Convert eval JSONL rows to a RAGAS Dataset.

    Args:
        rows: Parsed JSONL rows from `rag-lab eval run`.
        answer_field: Which field to use as the answer for RAGAS metrics.
            Defaults to ``answer_for_eval`` (inline citations stripped),
            which gives cleaner answer_relevancy scores. Falls back to
            ``answer`` when ``answer_for_eval`` is absent or empty (e.g.
            JSONL files produced before this field was added).
        include_ground_truth: When True, include ``ground_truth`` column from
            ``expected_answer`` (required by ragas==0.1.21 reference metrics).
    """
    from datasets import Dataset

    answers = []
    for r in rows:
        if answer_field == "answer_for_eval":
            # Prefer answer_for_eval; fall back to answer for old JSONL
            ans = r.get("answer_for_eval") or r.get("answer", "")
        else:
            ans = r.get(answer_field, r.get("answer", ""))
        answers.append(ans)

    data: dict[str, list[Any]] = {
        "question": [r["question"] for r in rows],
        "answer": answers,
        "contexts": [r["contexts"] for r in rows],
    }
    if include_ground_truth:
        data["ground_truth"] = [str(r.get("expected_answer") or "").strip() for r in rows]
    return Dataset.from_dict(data)


METRIC_MAP = {
    "faithfulness": lambda: __import__("ragas.metrics", fromlist=["faithfulness"]).faithfulness,
    "answer_relevancy": lambda: __import__("ragas.metrics", fromlist=["answer_relevancy"]).answer_relevancy,
    "answer_correctness": lambda: __import__("ragas.metrics", fromlist=["answer_correctness"]).answer_correctness,
    "context_recall": lambda: __import__("ragas.metrics", fromlist=["context_recall"]).context_recall,
    "context_precision": lambda: __import__("ragas.metrics", fromlist=["context_precision"]).context_precision,
}


def _configure_metric(metric: Any, judge: Any, embeddings: Any) -> None:
    """Propagate judge LLM and embeddings to a RAGAS metric and nested answer_similarity."""
    metric.llm = judge
    if hasattr(metric, "embeddings"):
        metric.embeddings = embeddings
    answer_similarity = getattr(metric, "answer_similarity", None)
    if answer_similarity is not None:
        if hasattr(answer_similarity, "llm"):
            answer_similarity.llm = judge
        if hasattr(answer_similarity, "embeddings"):
            answer_similarity.embeddings = embeddings


def _fmt(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "  N/A"


def _to_score(val: Any) -> float | None:
    if val is None:
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    import math

    return None if math.isnan(fval) else fval


def main() -> None:
    parser = argparse.ArgumentParser(description="RAGAS evaluator for RAG-Lab JSONL output")
    parser.add_argument("--input", required=True, help="Path to eval JSONL file")
    parser.add_argument(
        "--metrics",
        default="faithfulness",
        help=(
            "Comma-separated metrics: faithfulness, answer_relevancy, "
            "answer_correctness, context_recall, context_precision, or 'auto' "
            "(default: faithfulness)"
        ),
    )
    parser.add_argument("--output", default=None, help="Save results JSON to this path")
    parser.add_argument(
        "--answer-field",
        default="answer_for_eval",
        choices=["answer", "answer_for_eval"],
        help=(
            "Which JSONL field to pass as the answer to RAGAS. "
            "Default: answer_for_eval (inline citations stripped). "
            "Use --answer-field answer to evaluate the raw answer with citations."
        ),
    )
    parser.add_argument(
        "--queries-yaml",
        default=None,
        help=(
            "Path to benchmark_queries.yaml for applicability metadata. "
            "Defaults to data/benchmark_queries.yaml in the repo root. "
            "Pass 'none' to disable applicability splitting."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default="BAAI/bge-small-en-v1.5",
        help="HuggingFace embedding model for RAGAS metrics (default: BAAI/bge-small-en-v1.5)",
    )
    parser.add_argument(
        "--no-hydrate-reference",
        action="store_true",
        default=False,
        help="Do not hydrate missing expected_answer values from benchmark_queries.yaml",
    )
    parser.add_argument(
        "--max-workers",
        type=_positive_int,
        default=DEFAULT_MAX_WORKERS,
        help=(
            "Maximum concurrent RAGAS judge requests (default: 3). "
            "Lower it if OpenRouter returns 402 in_flight_budget_exhausted or TimeoutError."
        ),
    )
    args = parser.parse_args()

    load_env()

    input_path = Path(args.input)
    if not input_path.exists():
        sys.exit(f"ERROR: Input file not found: {input_path}")

    rows = load_jsonl(input_path)
    # Skip rows that errored during eval run
    ok_rows = [r for r in rows if not r.get("error")]
    if not ok_rows:
        sys.exit("ERROR: No valid rows in input (all have errors).")

    print(f"Loaded {len(rows)} rows ({len(ok_rows)} valid, {len(rows) - len(ok_rows)} errors skipped)")

    # Resolve queries YAML path (used for applicability and reference hydration)
    queries_yaml_arg = args.queries_yaml
    yaml_path: Path | None
    if queries_yaml_arg and queries_yaml_arg.lower() == "none":
        yaml_path = None
    elif queries_yaml_arg:
        yaml_path = Path(queries_yaml_arg)
    else:
        yaml_path = _REPO_ROOT / "data" / "benchmark_queries.yaml"

    from rag_lab.evaluation.reference_eval import (
        build_reference_report,
        hydrate_expected_answers,
        load_reference_map,
        partition_rows_by_reference,
        plan_metric_execution,
    )

    if not args.no_hydrate_reference and yaml_path is not None and yaml_path.exists():
        ref_map = load_reference_map(yaml_path)
        if ref_map:
            ok_rows = hydrate_expected_answers(ok_rows, ref_map)

    with_ref_rows, _ = partition_rows_by_reference(ok_rows)

    try:
        plan = plan_metric_execution(args.metrics, n_with_reference=len(with_ref_rows), n_total=len(ok_rows))
    except ValueError as exc:
        sys.exit(f"ERROR: {exc}")

    for warning in plan.warnings:
        print(f"WARNING: {warning}")

    all_metrics = list(plan.all_metrics)
    print(f"Metrics: {all_metrics}")

    # Build judge LLM
    judge = get_judge_llm()
    model_name = os.environ.get("OPENROUTER_JUDGE_MODEL", "deepseek/deepseek-v4-flash")
    print(f"Judge: {model_name} via OpenRouter")

    # Check answer_for_eval availability
    answer_field = args.answer_field
    n_with_eval = sum(1 for r in ok_rows if r.get("answer_for_eval"))
    if answer_field == "answer_for_eval" and n_with_eval == 0:
        print("WARNING: answer_for_eval not found in any row — falling back to answer.")
        print("         Run `rag-lab eval run` again to generate answer_for_eval fields.")
    else:
        print(f"Answer field: {answer_field} ({n_with_eval}/{len(ok_rows)} rows have answer_for_eval)")

    # Load applicability map
    applicability_map: dict = {}
    if yaml_path is None:
        print("Applicability splitting: disabled (--queries-yaml none)")
    elif yaml_path.exists():
        try:
            from rag_lab.evaluation.ragas_applicability import load_applicability_map

            applicability_map = load_applicability_map(yaml_path)
            n_not_applicable = sum(1 for e in applicability_map.values() if not e.applicable)
            print(f"Applicability map: {len(applicability_map)} queries, {n_not_applicable} not applicable")
        except Exception as exc:
            print(f"WARNING: Could not load applicability map: {exc}")
    else:
        print(f"Applicability map: {yaml_path} not found — all queries treated as applicable")

    # Configure metrics with judge LLM + local embeddings (CPU)
    from ragas import evaluate
    from ragas.embeddings import HuggingfaceEmbeddings
    from ragas.run_config import RunConfig

    run_config = RunConfig(max_workers=args.max_workers)
    embeddings = HuggingfaceEmbeddings(model=args.embedding_model)
    if hasattr(embeddings, "set_run_config"):
        embeddings.set_run_config(run_config)

    per_query: list[dict[str, Any]] = [
        {
            "query_id": row.get("query_id", f"row_{i}"),
            "question": row.get("question", ""),
            "category": row.get("category", ""),
            **{name: None for name in all_metrics},
        }
        for i, row in enumerate(ok_rows)
    ]
    scores: dict[str, float | None] = {name: None for name in all_metrics}

    if plan.reference_free:
        dataset_p1 = build_ragas_dataset(ok_rows, answer_field=answer_field, include_ground_truth=False)
        print(f"Dataset (pass 1 — reference-free): {len(dataset_p1)} rows")
        metrics_p1 = [METRIC_MAP[m]() for m in plan.reference_free]
        for metric in metrics_p1:
            _configure_metric(metric, judge, embeddings)
        print("\nRunning RAGAS evaluation (pass 1: reference-free)...")
        result_p1 = evaluate(
            dataset_p1,
            metrics=metrics_p1,
            llm=judge,
            embeddings=embeddings,
            run_config=run_config,
        )
        df_p1 = result_p1.to_pandas()
        for i in range(len(ok_rows)):
            for name in plan.reference_free:
                if name in df_p1.columns:
                    per_query[i][name] = _to_score(df_p1.iloc[i][name])
        for name in plan.reference_free:
            scores[name] = _to_score(result_p1[name])

    with_ref_ids = {id(r) for r in with_ref_rows}
    if plan.reference_based:
        ref_indices = [i for i, r in enumerate(ok_rows) if id(r) in with_ref_ids]
        dataset_p2 = build_ragas_dataset(with_ref_rows, answer_field=answer_field, include_ground_truth=True)
        print(f"Dataset (pass 2 — reference-based): {len(dataset_p2)} rows")
        metrics_p2 = [METRIC_MAP[m]() for m in plan.reference_based]
        for metric in metrics_p2:
            _configure_metric(metric, judge, embeddings)
        print("\nRunning RAGAS evaluation (pass 2: reference-based)...")
        result_p2 = evaluate(
            dataset_p2,
            metrics=metrics_p2,
            llm=judge,
            embeddings=embeddings,
            run_config=run_config,
        )
        df_p2 = result_p2.to_pandas()
        for j, orig_idx in enumerate(ref_indices):
            for name in plan.reference_based:
                if name in df_p2.columns:
                    per_query[orig_idx][name] = _to_score(df_p2.iloc[j][name])
        for name in plan.reference_based:
            scores[name] = _to_score(result_p2[name])

    # Build applicability report + no_answer_correctness
    if applicability_map:
        from rag_lab.evaluation.ragas_applicability import (
            build_applicability_report,
            compute_no_answer_correctness,
        )

        applicability_report = build_applicability_report(per_query, applicability_map, all_metrics)
        # no_answer_correctness uses the original ok_rows (need trust_score + answer)
        ok_rows_by_id = {r.get("query_id", f"row_{i}"): r for i, r in enumerate(ok_rows)}
        rows_with_answers = [
            {
                **pq,
                "answer": ok_rows_by_id.get(pq["query_id"], {}).get("answer", ""),
                "trust_score": ok_rows_by_id.get(pq["query_id"], {}).get("trust_score"),
            }
            for pq in per_query
        ]
        no_answer_report = compute_no_answer_correctness(rows_with_answers, applicability_map)
    else:
        applicability_report = None
        no_answer_report = None

    reference_report: dict[str, Any] | None = None
    if plan.reference_based:
        ref_report_rows = [
            {
                **pq,
                "language": ok_rows[i].get("language", ""),
                "has_reference": id(ok_rows[i]) in with_ref_ids,
            }
            for i, pq in enumerate(per_query)
        ]
        reference_report = build_reference_report(ref_report_rows, plan.reference_based)

    # ── Console output ──────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("RAGAS Results — ALL queries")
    print("=" * 60)
    for name in all_metrics:
        print(f"  {name:<22} {_fmt(scores.get(name))}")
    print(f"  n queries: {len(ok_rows)}  |  judge: {model_name}")
    print("=" * 60)

    if reference_report:
        n_ref = reference_report["n_with_reference"]
        n_tot = reference_report["n_total"]
        print(f"\n{'=' * 60}")
        print(f"RAGAS Reference Metrics  (n={n_ref}/{n_tot} with ground_truth)")
        print("=" * 60)
        for name in reference_report["metrics"]:
            v = reference_report["scores"].get(name)
            print(f"  {name:<22} {_fmt(v)}")
        if reference_report["by_language"]:
            print("-" * 60)
            print("  By language:")
            for lang, info in reference_report["by_language"].items():
                parts = "  ".join(f"{m}={_fmt(info['scores'].get(m)).strip()}" for m in reference_report["metrics"])
                print(f"    {lang:<10} (n={info['n']:<2}) {parts}")
        if reference_report["by_category"]:
            print("-" * 60)
            print("  By category:")
            for cat, info in reference_report["by_category"].items():
                parts = "  ".join(f"{m}={_fmt(info['scores'].get(m)).strip()}" for m in reference_report["metrics"])
                print(f"    {cat:<18} (n={info['n']:<2}) {parts}")
        print("=" * 60)

    if applicability_report:
        n_a = applicability_report["n_applicable"]
        n_na = applicability_report["n_not_applicable"]

        print(f"\n{'=' * 60}")
        print(f"RAGAS Results — APPLICABLE only  (n={n_a})")
        print("=" * 60)
        for name in all_metrics:
            v = applicability_report["scores_applicable"].get(name)
            print(f"  {name:<22} {_fmt(v)}")
        print("=" * 60)

        print(f"\n{'=' * 60}")
        print(f"RAGAS Results — NOT APPLICABLE   (n={n_na}, scores preserved for reference)")
        print("=" * 60)
        for name in all_metrics:
            v = applicability_report["scores_not_applicable"].get(name)
            print(f"  {name:<22} {_fmt(v)}")
        print("=" * 60)

        print(f"\nNot-applicable queries ({n_na}):")
        header = f"  {'ID':<8} {'reason':<38} {'decision':<25}"
        for name in all_metrics:
            header += f" {name[:8]:<8}"
        print(header)
        for q in applicability_report["not_applicable_queries"]:
            row_str = f"  {q['query_id']:<8} {q['reason']:<38} {q['decision']:<25}"
            for name in all_metrics:
                v = q.get(name)
                row_str += f" {_fmt(v):<8}"
            print(row_str)

        print(f"\n  Recommended primary metric: answer_relevancy (applicable, n={n_a})")

    if no_answer_report and no_answer_report["n_negative"] > 0:
        n_neg = no_answer_report["n_negative"]
        n_cor = no_answer_report["n_correct_abstentions"]
        nac = no_answer_report["no_answer_correctness"]
        print(f"\n{'=' * 60}")
        print(f"no_answer_correctness  (n={n_neg} negative queries in input)")
        print("=" * 60)
        print(f"  correct abstentions: {n_cor}/{n_neg}   score: {_fmt(nac)}")
        for q in no_answer_report["per_query"]:
            mark = "✓" if q["abstained_correctly"] else "✗"
            ts = q["trust_score"]
            ts_str = f"{ts:.3f}" if ts is not None else " N/A"
            print(f"  {mark} {q['query_id']:<8} trust={ts_str}  {q['answer_snippet'][:60]}")
        print("=" * 60)
    elif no_answer_report is not None:
        print("\n  no_answer_correctness: no negative queries in this input (run --suite negative to evaluate)")

    # ── JSON output ─────────────────────────────────────────────────────────
    if args.output:
        out: dict[str, Any] = {
            "input": str(input_path),
            "n_queries": len(ok_rows),
            "judge_model": model_name,
            "answer_field": answer_field,
            "scores": scores,
            "per_query": per_query,
        }
        if applicability_report:
            out["applicability"] = applicability_report
        if no_answer_report and no_answer_report["n_negative"] > 0:
            out["no_answer_correctness"] = no_answer_report
        if reference_report:
            out["reference_metrics"] = reference_report

        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2, ensure_ascii=False)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
