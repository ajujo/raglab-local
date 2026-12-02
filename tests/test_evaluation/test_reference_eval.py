"""Offline unit tests for rag_lab.evaluation.reference_eval."""

from __future__ import annotations

import ast
import logging
import math
import textwrap
from pathlib import Path

import pytest

from rag_lab.evaluation.reference_eval import (
    ALL_METRICS,
    REFERENCE_BASED_METRICS,
    REFERENCE_FREE_METRICS,
    build_reference_report,
    hydrate_expected_answers,
    load_reference_map,
    partition_rows_by_reference,
    plan_metric_execution,
    validate_reference_annotations,
)


def _write_yaml(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "benchmark_queries.yaml"
    path.write_text(textwrap.dedent(content), encoding="utf-8")
    return path


def test_no_ragas_or_datasets_imports() -> None:
    module_path = Path("rag_lab/evaluation/reference_eval.py")
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "ragas" not in imported
    assert "datasets" not in imported


def test_metric_catalog_constants() -> None:
    assert REFERENCE_FREE_METRICS == {"faithfulness", "answer_relevancy"}
    assert REFERENCE_BASED_METRICS == {
        "answer_correctness",
        "context_recall",
        "context_precision",
    }
    assert ALL_METRICS == REFERENCE_FREE_METRICS | REFERENCE_BASED_METRICS


def test_load_reference_map_missing_and_valid(tmp_path: Path) -> None:
    assert load_reference_map(tmp_path / "missing.yaml") == {}

    yaml_path = _write_yaml(
        tmp_path,
        """\
        queries:
          - id: q001
            expected_answer: "  SDMX is Statistical Data and Metadata eXchange.  "
          - id: q002
            expected_answer: ""
          - id: q003
            expected_answer: null
          - id: q004
        """,
    )
    ref_map = load_reference_map(yaml_path)
    assert ref_map == {"q001": "SDMX is Statistical Data and Metadata eXchange."}


def test_hydrate_expected_answers_preserves_existing_unless_overwrite() -> None:
    rows = [
        {"query_id": "q001", "question": "Q1", "expected_answer": None},
        {"query_id": "q002", "question": "Q2", "expected_answer": "   "},
        {"query_id": "q003", "question": "Q3", "expected_answer": "existing"},
        {"query_id": "q004", "question": "Q4"},
    ]
    ref_map = {"q001": "ref1", "q002": "ref2", "q003": "ref3"}

    hydrated = hydrate_expected_answers(rows, ref_map)
    assert rows[0]["expected_answer"] is None  # input not mutated
    assert hydrated[0]["expected_answer"] == "ref1"
    assert hydrated[1]["expected_answer"] == "ref2"
    assert hydrated[2]["expected_answer"] == "existing"
    assert "expected_answer" not in hydrated[3]

    overwritten = hydrate_expected_answers(rows, ref_map, overwrite=True)
    assert overwritten[2]["expected_answer"] == "ref3"


@pytest.mark.parametrize(
    ("rows", "expected_with", "expected_without"),
    [
        (
            [{"query_id": "q1"}, {"query_id": "q2", "expected_answer": "  "}],
            [],
            ["q1", "q2"],
        ),
        (
            [
                {"query_id": "q1", "expected_answer": "ans1"},
                {"query_id": "q2", "expected_answer": None},
                {"query_id": "q3", "expected_answer": "ans3"},
            ],
            ["q1", "q3"],
            ["q2"],
        ),
        (
            [
                {"query_id": "q1", "expected_answer": "ans1"},
                {"query_id": "q2", "expected_answer": "ans2"},
            ],
            ["q1", "q2"],
            [],
        ),
    ],
)
def test_partition_rows_by_reference_zero_partial_full(
    rows: list[dict[str, object]],
    expected_with: list[str],
    expected_without: list[str],
) -> None:
    with_ref, without_ref = partition_rows_by_reference(rows)
    assert [r["query_id"] for r in with_ref] == expected_with
    assert [r["query_id"] for r in without_ref] == expected_without


def test_plan_metric_execution_auto_and_explicit() -> None:
    plan_auto_zero = plan_metric_execution("auto", n_with_reference=0, n_total=10)
    assert plan_auto_zero.reference_free == ("faithfulness", "answer_relevancy")
    assert plan_auto_zero.reference_based == ()
    assert plan_auto_zero.dropped_metrics == ()
    assert len(plan_auto_zero.warnings) == 1

    plan_auto_some = plan_metric_execution(["auto"], n_with_reference=3, n_total=10)
    assert plan_auto_some.reference_free == ("faithfulness", "answer_relevancy")
    assert plan_auto_some.reference_based == (
        "answer_correctness",
        "context_recall",
        "context_precision",
    )
    assert plan_auto_some.all_metrics == (
        "faithfulness",
        "answer_relevancy",
        "answer_correctness",
        "context_recall",
        "context_precision",
    )

    plan_explicit = plan_metric_execution(
        "context_recall,faithfulness,answer_correctness,faithfulness",
        n_with_reference=2,
        n_total=5,
    )
    assert plan_explicit.reference_free == ("faithfulness",)
    assert plan_explicit.reference_based == ("context_recall", "answer_correctness")


def test_plan_metric_execution_mixed_degradation(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        plan = plan_metric_execution(
            ["faithfulness", "answer_correctness", "context_recall"],
            n_with_reference=0,
            n_total=5,
        )
    assert plan.reference_free == ("faithfulness",)
    assert plan.reference_based == ()
    assert plan.dropped_metrics == ("answer_correctness", "context_recall")
    assert len(plan.warnings) == 1
    assert "Dropping reference-based metrics" in caplog.text


def test_plan_metric_execution_pure_reference_zero_raises() -> None:
    with pytest.raises(ValueError, match="0/5 rows have expected_answer"):
        plan_metric_execution("answer_correctness,context_recall", n_with_reference=0, n_total=5)


def test_plan_metric_execution_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="At least one metric"):
        plan_metric_execution([], n_with_reference=1, n_total=1)
    with pytest.raises(ValueError, match="Unknown metric"):
        plan_metric_execution(["unknown_metric"], n_with_reference=1, n_total=1)


def test_build_reference_report_with_language_and_category_breakdown() -> None:
    per_query = [
        {
            "query_id": "q1",
            "language": "en",
            "category": "definition",
            "expected_answer": "ref1",
            "answer_correctness": 0.8,
            "context_recall": 1.0,
            "context_precision": 0.5,
        },
        {
            "query_id": "q2",
            "language": "en",
            "category": "procedure",
            "expected_answer": "ref2",
            "answer_correctness": 0.6,
            "context_recall": 0.5,
            "context_precision": None,
        },
        {
            "query_id": "q3",
            "language": "es",
            "category": "definition",
            "expected_answer": "ref3",
            "answer_correctness": 1.0,
            "context_recall": math.nan,
            "context_precision": 1.0,
        },
        {
            "query_id": "q4",
            "language": "es",
            "category": "definition",
            "expected_answer": None,
            "answer_correctness": None,
            "context_recall": None,
            "context_precision": None,
        },
    ]

    report = build_reference_report(per_query)
    assert report["n_total"] == 4
    assert report["n_with_reference"] == 3
    assert report["n_without_reference"] == 1
    assert report["scores"]["answer_correctness"] == pytest.approx(0.8)
    assert report["scores"]["context_recall"] == pytest.approx(0.75)
    assert report["scores"]["context_precision"] == pytest.approx(0.75)

    assert report["by_language"]["en"]["n"] == 2
    assert report["by_language"]["en"]["scores"]["answer_correctness"] == pytest.approx(0.7)
    assert report["by_language"]["es"]["n"] == 1
    assert report["by_language"]["es"]["scores"]["answer_correctness"] == pytest.approx(1.0)
    assert report["by_language"]["es"]["scores"]["context_recall"] is None

    assert report["by_category"]["definition"]["n"] == 2
    assert report["by_category"]["definition"]["scores"]["answer_correctness"] == pytest.approx(0.9)
    assert report["by_category"]["procedure"]["n"] == 1
    assert report["by_category"]["procedure"]["scores"]["context_precision"] is None


def test_validate_reference_annotations_valid_and_invalid(tmp_path: Path) -> None:
    assert validate_reference_annotations(tmp_path / "missing.yaml")

    valid_yaml = _write_yaml(
        tmp_path,
        """\
        queries:
          - id: q001
            text: "What is SDMX?"
            suite: official
            validated: true
            doc_relevance:
              doc_a: 3
            ragas:
              answer_relevancy_applicable: true
            expected_answer: "SDMX is an international standard."
            expected_answer_sources:
              - doc_id: doc_a
                section: "1. Introduction"
          - id: q002
            text: "Unannotated query"
            suite: official
            validated: true
            doc_relevance:
              doc_a: 2
        """,
    )
    assert validate_reference_annotations(valid_yaml) == []

    invalid_yaml = _write_yaml(
        tmp_path,
        """\
        queries:
          - id: q001
            suite: negative
            validated: false
            doc_relevance:
              doc_a: 3
            ragas:
              answer_relevancy_applicable: false
            expected_answer: "Some answer"
            expected_answer_sources:
              - doc_id: doc_missing
                section: ""
          - id: q002
            suite: official
            validated: true
            expected_answer_sources:
              - doc_id: doc_a
                section: "Intro"
        """,
    )
    errors = validate_reference_annotations(invalid_yaml)
    joined = "\n".join(errors)
    assert "suite='official'" in joined
    assert "validated=true" in joined
    assert "answer_relevancy_applicable=true" in joined
    assert "missing non-empty 'section'" in joined
    assert "not found in doc_relevance" in joined
    assert "expected_answer_sources provided without expected_answer" in joined
