"""Reference-based RAGAS evaluation helpers (pure Python, no ragas/datasets).

Provides metric catalogs, expected-answer hydration from
``benchmark_queries.yaml``, row partitioning, two-pass execution planning,
reference metric reporting (with language/category breakdowns), and annotation
validation.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rag_lab.evaluation.config import get_benchmark_queries_path

logger = logging.getLogger(__name__)

REFERENCE_FREE_METRICS: frozenset[str] = frozenset({"faithfulness", "answer_relevancy"})
REFERENCE_BASED_METRICS: frozenset[str] = frozenset({"answer_correctness", "context_recall", "context_precision"})
ALL_METRICS: frozenset[str] = REFERENCE_FREE_METRICS | REFERENCE_BASED_METRICS

_DEFAULT_REFERENCE_FREE_ORDER: tuple[str, ...] = ("faithfulness", "answer_relevancy")
_DEFAULT_REFERENCE_BASED_ORDER: tuple[str, ...] = (
    "answer_correctness",
    "context_recall",
    "context_precision",
)


@dataclass(frozen=True)
class MetricExecutionPlan:
    """Two-pass execution plan for reference-free and reference-based metrics."""

    reference_free: tuple[str, ...]
    reference_based: tuple[str, ...]
    dropped_metrics: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    @property
    def all_metrics(self) -> tuple[str, ...]:
        """All metrics scheduled across both passes."""
        return self.reference_free + self.reference_based


def _has_non_empty_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_reference_map(yaml_path: Path | str | None = None) -> dict[str, str]:
    """Return ``{query_id: expected_answer}`` for annotated queries in YAML.

    Queries without a non-empty ``expected_answer`` are omitted. Returns ``{}``
    if *yaml_path* does not exist.
    """
    path = Path(yaml_path) if yaml_path else get_benchmark_queries_path()
    if not path.exists():
        return {}

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        return {}

    result: dict[str, str] = {}
    for entry in data.get("queries", []) or []:
        if not isinstance(entry, dict):
            continue
        qid = entry.get("id")
        expected = entry.get("expected_answer")
        if qid and _has_non_empty_text(expected):
            result[str(qid)] = str(expected).strip()

    return result


def hydrate_expected_answers(
    rows: Sequence[dict[str, Any]],
    reference_map: Mapping[str, str],
    *,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Return shallow-copied rows with ``expected_answer`` populated from *reference_map*.

    Existing non-empty ``expected_answer`` values are preserved unless
    ``overwrite=True``.
    """
    hydrated: list[dict[str, Any]] = []
    for row in rows:
        copy = dict(row)
        qid = str(copy.get("query_id", ""))
        has_existing = _has_non_empty_text(copy.get("expected_answer"))
        if qid in reference_map and (overwrite or not has_existing):
            copy["expected_answer"] = reference_map[qid]
        hydrated.append(copy)
    return hydrated


def partition_rows_by_reference(
    rows: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split *rows* into ``(with_reference, without_reference)``.

    A row has a reference iff ``expected_answer`` is a non-empty string.
    """
    with_reference: list[dict[str, Any]] = []
    without_reference: list[dict[str, Any]] = []
    for row in rows:
        if _has_non_empty_text(row.get("expected_answer")):
            with_reference.append(row)
        else:
            without_reference.append(row)
    return with_reference, without_reference


def _normalize_requested_metrics(requested_metrics: Sequence[str] | str) -> list[str]:
    if isinstance(requested_metrics, str):
        tokens = [m.strip() for m in requested_metrics.split(",") if m.strip()]
    else:
        tokens = [str(m).strip() for m in requested_metrics if str(m).strip()]

    if not tokens:
        raise ValueError("At least one metric must be requested.")

    deduped: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token not in seen:
            seen.add(token)
            deduped.append(token)
    return deduped


def plan_metric_execution(
    requested_metrics: Sequence[str] | str,
    n_with_reference: int,
    n_total: int,
) -> MetricExecutionPlan:
    """Plan reference-free and reference-based passes based on reference coverage.

    - ``"auto"`` selects ``faithfulness, answer_relevancy`` plus all
      reference-based metrics when ``n_with_reference > 0``.
    - Mixed requests (both reference-free and reference-based) degrade
      gracefully when ``n_with_reference == 0`` by dropping reference-based
      metrics with a warning.
    - Pure reference-based requests with ``n_with_reference == 0`` raise
      ``ValueError``.
    """
    tokens = _normalize_requested_metrics(requested_metrics)

    if tokens == ["auto"]:
        ref_free = _DEFAULT_REFERENCE_FREE_ORDER
        if n_with_reference > 0:
            return MetricExecutionPlan(
                reference_free=ref_free,
                reference_based=_DEFAULT_REFERENCE_BASED_ORDER,
            )
        warning = f"No rows with expected_answer (0/{n_total}); running reference-free metrics only."
        logger.warning(warning)
        return MetricExecutionPlan(
            reference_free=ref_free,
            reference_based=(),
            warnings=(warning,),
        )

    expanded: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        candidates = (
            list(_DEFAULT_REFERENCE_FREE_ORDER) + list(_DEFAULT_REFERENCE_BASED_ORDER) if token == "auto" else [token]
        )
        for name in candidates:
            if name not in ALL_METRICS:
                raise ValueError(f"Unknown metric '{name}'. Valid metrics: {sorted(ALL_METRICS)} or 'auto'.")
            if name not in seen:
                seen.add(name)
                expanded.append(name)

    ref_free_list = [m for m in expanded if m in REFERENCE_FREE_METRICS]
    ref_based_list = [m for m in expanded if m in REFERENCE_BASED_METRICS]

    if ref_based_list and n_with_reference <= 0:
        if not ref_free_list:
            raise ValueError(
                f"Reference-based metrics {ref_based_list} requested, but 0/{n_total} rows have expected_answer."
            )
        warning = f"Dropping reference-based metrics {ref_based_list} because 0/{n_total} rows have expected_answer."
        logger.warning(warning)
        return MetricExecutionPlan(
            reference_free=tuple(ref_free_list),
            reference_based=(),
            dropped_metrics=tuple(ref_based_list),
            warnings=(warning,),
        )

    return MetricExecutionPlan(
        reference_free=tuple(ref_free_list),
        reference_based=tuple(ref_based_list),
    )


def _mean_metric(rows: Sequence[dict[str, Any]], metric: str) -> float | None:
    values: list[float] = []
    for row in rows:
        raw = row.get(metric)
        if raw is None:
            continue
        val = float(raw)
        if not math.isnan(val):
            values.append(val)
    if not values:
        return None
    return sum(values) / len(values)


def _group_scores(
    rows: Sequence[dict[str, Any]],
    field: str,
    metrics: Sequence[str],
) -> dict[str, dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        raw_key = row.get(field)
        key = str(raw_key).strip() if raw_key else "unknown"
        if not key:
            key = "unknown"
        buckets[key].append(row)

    grouped: dict[str, dict[str, Any]] = {}
    for key in sorted(buckets):
        group_rows = buckets[key]
        grouped[key] = {
            "n": len(group_rows),
            "scores": {m: _mean_metric(group_rows, m) for m in metrics},
        }
    return grouped


def build_reference_report(
    per_query: Sequence[dict[str, Any]],
    metric_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Aggregate reference-based scores globally and by language/category."""
    metrics = tuple(metric_names) if metric_names is not None else _DEFAULT_REFERENCE_BASED_ORDER

    ref_rows = [
        row
        for row in per_query
        if _has_non_empty_text(row.get("expected_answer"))
        or bool(row.get("has_reference"))
        or any(row.get(m) is not None for m in metrics)
    ]

    return {
        "n_total": len(per_query),
        "n_with_reference": len(ref_rows),
        "n_without_reference": len(per_query) - len(ref_rows),
        "metrics": list(metrics),
        "scores": {m: _mean_metric(ref_rows, m) for m in metrics},
        "by_language": _group_scores(ref_rows, "language", metrics),
        "by_category": _group_scores(ref_rows, "category", metrics),
    }


def _validate_source_entry(
    qid: str,
    idx: int,
    source: Any,
    doc_relevance: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if isinstance(source, dict):
        doc_id = source.get("doc_id")
        section = source.get("section")
        if not _has_non_empty_text(doc_id):
            errors.append(f"Query {qid}: expected_answer_sources[{idx}] missing non-empty 'doc_id'.")
            return errors
        if not _has_non_empty_text(section):
            errors.append(f"Query {qid}: expected_answer_sources[{idx}] missing non-empty 'section'.")
        if str(doc_id) not in doc_relevance:
            errors.append(f"Query {qid}: expected_answer_sources[{idx}] doc_id '{doc_id}' not found in doc_relevance.")
        return errors

    if isinstance(source, str) and source.strip():
        doc_id_str = source.split("#", 1)[0].strip()
        if doc_id_str not in doc_relevance:
            errors.append(
                f"Query {qid}: expected_answer_sources[{idx}] doc_id '{doc_id_str}' not found in doc_relevance."
            )
        return errors

    errors.append(f"Query {qid}: expected_answer_sources[{idx}] must be a dict or non-empty string.")
    return errors


def validate_reference_annotations(yaml_path: Path | str | None = None) -> list[str]:
    """Validate ``expected_answer`` and ``expected_answer_sources`` in YAML.

    Returns a list of human-readable error strings (empty list means valid).
    """
    path = Path(yaml_path) if yaml_path else get_benchmark_queries_path()
    if not path.exists():
        return [f"Queries file not found: {path}"]

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or not isinstance(data.get("queries"), list):
        return [f"Invalid benchmark YAML structure in {path}: missing 'queries' list."]

    errors: list[str] = []
    for entry in data["queries"]:
        if not isinstance(entry, dict):
            errors.append("Query entry is not a mapping.")
            continue
        qid = str(entry.get("id") or "<missing-id>")
        has_answer_key = "expected_answer" in entry and entry["expected_answer"] is not None
        sources = entry.get("expected_answer_sources")

        if has_answer_key:
            if not _has_non_empty_text(entry["expected_answer"]):
                errors.append(f"Query {qid}: expected_answer must be a non-empty string.")
            if entry.get("suite") != "official":
                errors.append(
                    f"Query {qid}: expected_answer is only allowed on suite='official' (found {entry.get('suite')!r})."
                )
            if entry.get("validated") is not True:
                errors.append(f"Query {qid}: expected_answer requires validated=true.")

            ragas_meta = entry.get("ragas") or {}
            if isinstance(ragas_meta, dict) and ragas_meta.get("answer_relevancy_applicable", True) is not True:
                errors.append(f"Query {qid}: expected_answer requires ragas.answer_relevancy_applicable=true.")

            if not isinstance(sources, list) or not sources:
                errors.append(f"Query {qid}: expected_answer requires a non-empty expected_answer_sources list.")
            else:
                doc_relevance = entry.get("doc_relevance") or {}
                if not isinstance(doc_relevance, dict):
                    errors.append(f"Query {qid}: doc_relevance must be a mapping.")
                else:
                    for idx, src in enumerate(sources):
                        errors.extend(_validate_source_entry(qid, idx, src, doc_relevance))
        elif sources:
            errors.append(f"Query {qid}: expected_answer_sources provided without expected_answer.")

    return errors
