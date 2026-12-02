"""Offline unit tests for scripts/ragas_eval.py (no ragas/datasets/network required)."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "ragas_eval.py"


def _load_script_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("ragas_eval_script_under_test", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeDataset:
    def __init__(self, data: dict[str, list[Any]]) -> None:
        self.data = data
        self.column_names = list(data.keys())

    def __len__(self) -> int:
        if not self.data:
            return 0
        first_key = next(iter(self.data))
        return len(self.data[first_key])

    @classmethod
    def from_dict(cls, data: dict[str, list[Any]]) -> _FakeDataset:
        return cls(data)


class _FakeILoc:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._rows[idx]


class _FakeDataFrame:
    def __init__(self, rows: list[dict[str, Any]], columns: list[str]) -> None:
        self._rows = rows
        self.columns = columns
        self.iloc = _FakeILoc(rows)


class _FakeEvalResult:
    def __init__(self, rows: list[dict[str, Any]], scores: dict[str, float]) -> None:
        self._rows = rows
        self._scores = scores

    def __getitem__(self, key: str) -> float:
        return self._scores[key]

    def to_pandas(self) -> _FakeDataFrame:
        cols = list(self._scores.keys())
        return _FakeDataFrame(self._rows, cols)


@dataclass
class _FakeAnswerSimilarity:
    llm: Any = None
    embeddings: Any = None


@dataclass
class _FakeMetric:
    name: str
    llm: Any = None
    embeddings: Any = None
    answer_similarity: _FakeAnswerSimilarity | None = None


@dataclass
class _FakeRunConfig:
    timeout: int = 60
    max_workers: int = 1


@dataclass
class _FakeRagasHarness:
    evaluate_calls: list[dict[str, Any]] = field(default_factory=list)
    embedding_models: list[str] = field(default_factory=list)
    metrics_by_name: dict[str, _FakeMetric] = field(default_factory=dict)
    judge_obj: object = field(default_factory=object)

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        harness = self

        datasets_mod = types.ModuleType("datasets")
        datasets_mod.Dataset = _FakeDataset  # type: ignore[attr-defined]

        ragas_mod = types.ModuleType("ragas")

        def _fake_evaluate(dataset: Any, metrics: list[Any], **kwargs: Any) -> _FakeEvalResult:
            emb = kwargs.get("embeddings")
            harness.evaluate_calls.append(
                {
                    "dataset": dataset,
                    "metrics": metrics,
                    "kwargs": kwargs,
                    "run_config": kwargs.get("run_config"),
                    "embeddings_run_config": getattr(emb, "run_config", None),
                }
            )
            n = len(dataset)
            metric_names = [m.name for m in metrics]
            per_row: list[dict[str, Any]] = []
            agg_scores: dict[str, float] = {}
            for i in range(n):
                row_scores: dict[str, Any] = {}
                for idx_m, m_name in enumerate(metric_names):
                    row_scores[m_name] = round(0.5 + 0.05 * i + 0.02 * idx_m, 4)
                per_row.append(row_scores)
            for m_name in metric_names:
                vals = [r[m_name] for r in per_row]
                agg_scores[m_name] = sum(vals) / len(vals) if vals else 0.0
            return _FakeEvalResult(per_row, agg_scores)

        ragas_mod.evaluate = _fake_evaluate  # type: ignore[attr-defined]

        embeddings_mod = types.ModuleType("ragas.embeddings")

        class _FakeHFEmbeddings:
            def __init__(self, model: str) -> None:
                self.model = model
                harness.embedding_models.append(model)

            def set_run_config(self, run_config: Any) -> None:
                self.run_config = run_config

        embeddings_mod.HuggingfaceEmbeddings = _FakeHFEmbeddings  # type: ignore[attr-defined]

        run_config_mod = types.ModuleType("ragas.run_config")
        run_config_mod.RunConfig = _FakeRunConfig  # type: ignore[attr-defined]

        metrics_mod = types.ModuleType("ragas.metrics")
        harness.metrics_by_name = {
            "faithfulness": _FakeMetric(name="faithfulness"),
            "answer_relevancy": _FakeMetric(name="answer_relevancy"),
            "answer_correctness": _FakeMetric(
                name="answer_correctness",
                answer_similarity=_FakeAnswerSimilarity(),
            ),
            "context_recall": _FakeMetric(name="context_recall"),
            "context_precision": _FakeMetric(name="context_precision"),
        }
        for name, metric_obj in harness.metrics_by_name.items():
            setattr(metrics_mod, name, metric_obj)

        monkeypatch.setitem(sys.modules, "datasets", datasets_mod)
        monkeypatch.setitem(sys.modules, "ragas", ragas_mod)
        monkeypatch.setitem(sys.modules, "ragas.embeddings", embeddings_mod)
        monkeypatch.setitem(sys.modules, "ragas.run_config", run_config_mod)
        monkeypatch.setitem(sys.modules, "ragas.metrics", metrics_mod)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
    path.write_text(content, encoding="utf-8")


def _write_yaml(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


def test_reference_free_run_preserves_json_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    out_path = tmp_path / "out.json"
    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "What is SDMX?",
                "answer": "SDMX is a standard.",
                "answer_for_eval": "SDMX is a standard.",
                "contexts": ["SDMX stands for Statistical Data and Metadata eXchange."],
                "category": "definition",
            },
            {
                "query_id": "q002",
                "question": "What is DSD?",
                "answer": "DSD defines structure.",
                "answer_for_eval": "DSD defines structure.",
                "contexts": ["A Data Structure Definition describes structure."],
                "category": "definition",
            },
        ],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "faithfulness,answer_relevancy",
            "--queries-yaml",
            "none",
            "--output",
            str(out_path),
        ],
    )
    mod.main()

    assert len(harness.evaluate_calls) == 1
    call_ds = harness.evaluate_calls[0]["dataset"]
    assert "ground_truth" not in call_ds.column_names
    assert len(call_ds) == 2

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(payload.keys()) == {
        "input",
        "n_queries",
        "judge_model",
        "answer_field",
        "scores",
        "per_query",
    }
    assert set(payload["scores"].keys()) == {"faithfulness", "answer_relevancy"}
    assert "reference_metrics" not in payload
    assert all(
        set(pq.keys()) == {"query_id", "question", "category", "faithfulness", "answer_relevancy"}
        for pq in payload["per_query"]
    )


def test_auto_without_references_degrades_gracefully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    out_path = tmp_path / "out.json"
    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "What is SDMX?",
                "answer": "SDMX is a standard.",
                "contexts": ["SDMX context."],
                "category": "definition",
            }
        ],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "auto",
            "--queries-yaml",
            "none",
            "--output",
            str(out_path),
        ],
    )
    mod.main()

    captured = capsys.readouterr()
    assert "WARNING:" in captured.out
    assert len(harness.evaluate_calls) == 1

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert set(payload["scores"].keys()) == {"faithfulness", "answer_relevancy"}
    assert "reference_metrics" not in payload


def test_partial_reference_two_pass_and_propagation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    yaml_path = tmp_path / "queries.yaml"
    out_path = tmp_path / "out.json"

    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "Q1",
                "answer": "A1",
                "answer_for_eval": "A1",
                "contexts": ["C1"],
                "category": "definition",
                "language": "en",
            },
            {
                "query_id": "q002",
                "question": "Q2",
                "answer": "A2",
                "answer_for_eval": "A2",
                "contexts": ["C2"],
                "category": "procedure",
                "language": "es",
            },
            {
                "query_id": "q003",
                "question": "Q3",
                "answer": "A3",
                "answer_for_eval": "A3",
                "contexts": ["C3"],
                "category": "comparison",
                "language": "en",
            },
            {
                "query_id": "q004",
                "question": "Q4",
                "answer": "A4",
                "answer_for_eval": "A4",
                "contexts": ["C4"],
                "category": "procedure",
                "language": "es",
            },
            {
                "query_id": "q005",
                "question": "Q5",
                "answer": "A5",
                "answer_for_eval": "A5",
                "contexts": ["C5"],
                "category": "definition",
                "language": "en",
            },
        ],
    )
    _write_yaml(
        yaml_path,
        """\
queries:
  - id: q001
    expected_answer: "Expected answer 1"
  - id: q004
    expected_answer: "Respuesta esperada 4"
""",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "auto",
            "--queries-yaml",
            str(yaml_path),
            "--embedding-model",
            "custom/bge-test",
            "--output",
            str(out_path),
        ],
    )
    mod.main()

    assert harness.embedding_models == ["custom/bge-test"]
    assert len(harness.evaluate_calls) == 2

    # Pass 1: all 5 rows, no ground_truth
    pass1 = harness.evaluate_calls[0]
    assert len(pass1["dataset"]) == 5
    assert "ground_truth" not in pass1["dataset"].column_names
    assert pass1["kwargs"]["llm"] is harness.judge_obj
    assert pass1["kwargs"]["embeddings"].model == "custom/bge-test"

    # Pass 2: only the 2 hydrated rows, with ground_truth
    pass2 = harness.evaluate_calls[1]
    assert len(pass2["dataset"]) == 2
    assert "ground_truth" in pass2["dataset"].column_names
    assert pass2["dataset"].data["ground_truth"] == ["Expected answer 1", "Respuesta esperada 4"]
    assert pass2["kwargs"]["llm"] is harness.judge_obj
    assert pass2["kwargs"]["embeddings"].model == "custom/bge-test"

    # answer_correctness.answer_similarity must receive llm and embeddings
    ac_metric = harness.metrics_by_name["answer_correctness"]
    assert ac_metric.llm is harness.judge_obj
    assert ac_metric.embeddings.model == "custom/bge-test"
    assert ac_metric.answer_similarity is not None
    assert ac_metric.answer_similarity.llm is harness.judge_obj
    assert ac_metric.answer_similarity.embeddings.model == "custom/bge-test"

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    by_id = {entry["query_id"]: entry for entry in payload["per_query"]}

    for qid in ("q001", "q004"):
        assert by_id[qid]["answer_correctness"] is not None
        assert by_id[qid]["context_recall"] is not None
        assert by_id[qid]["context_precision"] is not None
    for qid in ("q002", "q003", "q005"):
        assert by_id[qid]["faithfulness"] is not None
        assert by_id[qid]["answer_relevancy"] is not None
        assert by_id[qid]["answer_correctness"] is None
        assert by_id[qid]["context_recall"] is None
        assert by_id[qid]["context_precision"] is None

    ref_metrics = payload["reference_metrics"]
    assert ref_metrics["n_total"] == 5
    assert ref_metrics["n_with_reference"] == 2
    assert ref_metrics["n_without_reference"] == 3
    assert set(ref_metrics["by_language"].keys()) == {"en", "es"}
    assert set(ref_metrics["by_category"].keys()) == {"definition", "procedure"}

    captured = capsys.readouterr()
    assert "RAGAS Reference Metrics" in captured.out


def test_no_hydrate_reference_skips_yaml_hydration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    yaml_path = tmp_path / "queries.yaml"
    out_path = tmp_path / "out.json"

    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "Q1",
                "answer": "A1",
                "contexts": ["C1"],
                "category": "definition",
            }
        ],
    )
    _write_yaml(
        yaml_path,
        """\
queries:
  - id: q001
    expected_answer: "Expected answer 1"
""",
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "auto",
            "--queries-yaml",
            str(yaml_path),
            "--no-hydrate-reference",
            "--output",
            str(out_path),
        ],
    )
    mod.main()

    assert len(harness.evaluate_calls) == 1
    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert "reference_metrics" not in payload


def test_pure_reference_metric_without_ground_truth_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)

    jsonl_path = tmp_path / "run.jsonl"
    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "Q1",
                "answer": "A1",
                "contexts": ["C1"],
            }
        ],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "answer_correctness",
            "--queries-yaml",
            "none",
        ],
    )
    with pytest.raises(SystemExit, match="ERROR:"):
        mod.main()


def test_embeddings_receive_run_config_before_evaluate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "Q1",
                "answer": "A1",
                "answer_for_eval": "A1",
                "expected_answer": "Ref 1",
                "contexts": ["C1"],
                "category": "definition",
                "language": "en",
            }
        ],
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "auto",
            "--queries-yaml",
            "none",
        ],
    )
    mod.main()

    assert len(harness.evaluate_calls) == 2
    assert isinstance(harness.evaluate_calls[0]["embeddings_run_config"], _FakeRunConfig)
    assert isinstance(harness.evaluate_calls[1]["embeddings_run_config"], _FakeRunConfig)
    ac_metric = harness.metrics_by_name["answer_correctness"]
    assert ac_metric.answer_similarity is not None
    assert isinstance(ac_metric.answer_similarity.embeddings.run_config, _FakeRunConfig)


def test_max_workers_default_is_propagated_to_evaluate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "Q1",
                "answer": "A1",
                "answer_for_eval": "A1",
                "contexts": ["C1"],
                "category": "definition",
            }
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "faithfulness",
            "--queries-yaml",
            "none",
        ],
    )

    mod.main()

    assert len(harness.evaluate_calls) == 1
    run_config = harness.evaluate_calls[0]["run_config"]
    assert isinstance(run_config, _FakeRunConfig)
    assert run_config.max_workers == mod.DEFAULT_MAX_WORKERS
    assert mod.DEFAULT_MAX_WORKERS == 3
    assert harness.evaluate_calls[0]["embeddings_run_config"] is run_config


def test_max_workers_flag_reaches_both_evaluate_calls(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_script_module()
    harness = _FakeRagasHarness()
    harness.install(monkeypatch)
    monkeypatch.setattr(mod, "load_env", lambda: None)
    monkeypatch.setattr(mod, "get_judge_llm", lambda: harness.judge_obj)

    jsonl_path = tmp_path / "run.jsonl"
    _write_jsonl(
        jsonl_path,
        [
            {
                "query_id": "q001",
                "question": "Q1",
                "answer": "A1",
                "answer_for_eval": "A1",
                "expected_answer": "Ref 1",
                "contexts": ["C1"],
                "category": "definition",
            }
        ],
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ragas_eval.py",
            "--input",
            str(jsonl_path),
            "--metrics",
            "auto",
            "--queries-yaml",
            "none",
            "--max-workers",
            "7",
        ],
    )

    mod.main()

    assert len(harness.evaluate_calls) == 2
    assert [call["run_config"].max_workers for call in harness.evaluate_calls] == [7, 7]
    assert all(isinstance(call["run_config"], _FakeRunConfig) for call in harness.evaluate_calls)


@pytest.mark.parametrize("value", ["0", "-2", "abc"])
def test_invalid_max_workers_exits_nonzero(
    value: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script_module()
    monkeypatch.setattr(
        sys,
        "argv",
        ["ragas_eval.py", "--input", "unused.jsonl", "--max-workers", value],
    )

    with pytest.raises(SystemExit) as excinfo:
        mod.main()

    assert excinfo.value.code != 0
    assert "--max-workers" in capsys.readouterr().err


def test_help_documents_max_workers_default(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_script_module()
    monkeypatch.setattr(sys, "argv", ["ragas_eval.py", "--help"])

    with pytest.raises(SystemExit) as excinfo:
        mod.main()

    assert excinfo.value.code == 0
    help_text = capsys.readouterr().out
    assert "--max-workers" in help_text
    assert "default: 3" in help_text
