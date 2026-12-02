"""Smoke tests for the rag-lab eval CLI commands."""

import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from rag_lab.cli import app
from rag_lab.evaluation.types import EvalResult, EvalSample


runner = CliRunner()


def _make_sample(qid: str) -> EvalSample:
    return EvalSample.from_yaml_entry(
        {
            "id": qid,
            "text": "What is SDMX?",
            "suite": "official",
            "validated": True,
            "doc_relevance": {"SDMX_Glossary": 3},
        }
    )


def _write_queries_yaml(tmp_path, *, with_answers: bool) -> None:
    lines = [
        "queries:",
        "  - id: q001",
        "    text: 'What is SDMX?'",
        "    suite: official",
        "    validated: true",
    ]
    if with_answers:
        lines.append("    expected_answer: 'SDMX is a standard.'")
    lines.extend(
        [
            "    doc_relevance: {}",
            "  - id: q002",
            "    text: 'Second question'",
            "    suite: official",
            "    validated: true",
            "    doc_relevance: {}",
        ]
    )
    (tmp_path / "benchmark_queries.yaml").write_text("\n".join(lines) + "\n")


def _make_result(sample: EvalSample) -> EvalResult:
    return EvalResult(
        sample=sample,
        answer="SDMX is a standard.",
        contexts=["chunk text"],
        context_metadata=[{"chunk_id": "c1", "doc_id": "SDMX_Glossary", "heading_path": "/h1", "rerank_score": 0.9}],
        citations=[{"chunk_id": "c1", "doc_id": "SDMX_Glossary", "lines": "1-10", "status": "valid"}],
        trust_score=0.85,
        trust_level="HIGH",
        latency_ms=200,
    )


class TestCliEvalRun:
    @pytest.mark.parametrize("explicit_output", [False, True])
    def test_eval_run_smoke(self, tmp_path, monkeypatch, explicit_output):
        data_dir = tmp_path / "configured"
        monkeypatch.setattr("rag_lab.config.DATA_DIR", data_dir)
        args = ["eval", "run", "--suite", "official"]
        if explicit_output:
            args.extend(["--output", str(tmp_path / "smoke.jsonl")])
        samples = [_make_sample("q001"), _make_sample("q002")]

        def write_fake_output(samples, output_path, **kwargs):
            with open(output_path, "w") as f:
                for s in samples:
                    f.write(_make_result(s).to_jsonl_line() + "\n")
            return output_path

        with (
            patch("rag_lab.evaluation.dataset.load_eval_samples", return_value=samples),
            patch("rag_lab.evaluation.e2e_runner.run_eval", side_effect=write_fake_output) as run_eval,
        ):
            result = runner.invoke(app, args)

        assert result.exit_code == 0, result.output
        out = run_eval.call_args.kwargs["output_path"]
        if explicit_output:
            assert out == tmp_path / "smoke.jsonl"
        else:
            assert out.parent == data_dir / "eval_runs"
            listed = runner.invoke(app, ["eval", "list"])
            shown = runner.invoke(app, ["eval", "show", out.name])
            assert listed.exit_code == shown.exit_code == 0
            assert "Eval Runs" in listed.output
            assert out.name in shown.output
        lines = [json.loads(line) for line in out.read_text().strip().split("\n")]
        assert len(lines) == 2

    def test_eval_run_with_limit(self, tmp_path):
        out = tmp_path / "limited.jsonl"
        samples = [_make_sample(f"q{i:03d}") for i in range(10)]

        captured = {}

        def write_fake(samples, output_path, **kwargs):
            captured["n"] = len(samples)
            with open(output_path, "w") as f:
                for s in samples:
                    f.write(_make_result(s).to_jsonl_line() + "\n")

        with (
            patch("rag_lab.evaluation.dataset.load_eval_samples", return_value=samples),
            patch("rag_lab.evaluation.e2e_runner.run_eval", side_effect=write_fake),
        ):
            runner.invoke(
                app,
                ["eval", "run", "--limit", "3", "--output", str(out)],
            )

        assert captured["n"] == 3

    def test_eval_run_with_reference_only_keeps_answered_samples(self, tmp_path, monkeypatch):
        monkeypatch.setattr("rag_lab.config.DATA_DIR", tmp_path)
        _write_queries_yaml(tmp_path, with_answers=True)
        out = tmp_path / "reference.jsonl"
        captured = {}

        def write_fake(samples, output_path, **kwargs):
            captured["ids"] = [s.query_id for s in samples]
            with open(output_path, "w") as f:
                for s in samples:
                    f.write(_make_result(s).to_jsonl_line() + "\n")

        with patch("rag_lab.evaluation.e2e_runner.run_eval", side_effect=write_fake):
            result = runner.invoke(app, ["eval", "run", "--with-reference-only", "--output", str(out)])

        assert result.exit_code == 0, result.output
        assert captured["ids"] == ["q001"]

    def test_eval_run_without_flag_keeps_identical_selection(self, tmp_path, monkeypatch):
        monkeypatch.setattr("rag_lab.config.DATA_DIR", tmp_path)
        _write_queries_yaml(tmp_path, with_answers=True)
        out = tmp_path / "all.jsonl"
        captured = {}

        def write_fake(samples, output_path, **kwargs):
            captured["ids"] = [s.query_id for s in samples]
            with open(output_path, "w") as f:
                for s in samples:
                    f.write(_make_result(s).to_jsonl_line() + "\n")

        with patch("rag_lab.evaluation.e2e_runner.run_eval", side_effect=write_fake):
            result = runner.invoke(app, ["eval", "run", "--output", str(out)])

        assert result.exit_code == 0, result.output
        assert captured["ids"] == ["q001", "q002"]

    def test_eval_run_with_reference_only_zero_samples_exits_cleanly(self, tmp_path, monkeypatch):
        monkeypatch.setattr("rag_lab.config.DATA_DIR", tmp_path)
        _write_queries_yaml(tmp_path, with_answers=False)
        out = tmp_path / "empty.jsonl"

        with patch("rag_lab.evaluation.e2e_runner.run_eval") as run_eval:
            result = runner.invoke(app, ["eval", "run", "--with-reference-only", "--output", str(out)])

        assert result.exit_code == 0, result.output
        assert "reference answer" in result.output.lower()
        assert not run_eval.called
        assert not out.exists()

    def test_eval_list_empty(self, tmp_path):
        with patch("rag_lab.config.DATA_DIR", tmp_path):
            result = runner.invoke(app, ["eval", "list"])
        assert result.exit_code == 0

    def test_eval_show_not_found(self, tmp_path):
        with patch("rag_lab.config.DATA_DIR", tmp_path):
            result = runner.invoke(app, ["eval", "show", "nonexistent_run"])
        assert result.exit_code != 0

    def test_eval_run_forwards_prompt_strategy_and_context_window_and_prints_avg_chunks(self, tmp_path):
        out = tmp_path / "ab.jsonl"
        samples = [_make_sample("q001"), _make_sample("q002")]
        captured = {}

        def write_fake(samples, output_path, **kwargs):
            captured["kwargs"] = kwargs
            with open(output_path, "w") as f:
                for idx, s in enumerate(samples):
                    res = _make_result(s)
                    res.n_used_chunks = 6 + idx * 2
                    f.write(res.to_jsonl_line() + "\n")
            return output_path

        with (
            patch("rag_lab.evaluation.dataset.load_eval_samples", return_value=samples),
            patch("rag_lab.evaluation.e2e_runner.run_eval", side_effect=write_fake),
        ):
            result = runner.invoke(
                app,
                [
                    "eval",
                    "run",
                    "--prompt-strategy",
                    "e8+e9",
                    "--context-window",
                    "32768",
                    "--output",
                    str(out),
                ],
            )

        assert result.exit_code == 0, result.output
        assert captured["kwargs"]["prompt_strategy"] == "e8+e9"
        assert captured["kwargs"]["context_window"] == 32768
        assert "Avg used chunks: 7.00" in result.output

    def test_eval_run_rejects_invalid_prompt_strategy_and_context_window(self, tmp_path):
        samples = [_make_sample("q001")]
        with patch("rag_lab.evaluation.dataset.load_eval_samples", return_value=samples):
            bad_strategy = runner.invoke(app, ["eval", "run", "--prompt-strategy", "bogus"])
            bad_window = runner.invoke(app, ["eval", "run", "--context-window", "0"])
        assert bad_strategy.exit_code != 0
        assert bad_window.exit_code != 0

    def test_eval_show_displays_avg_used_chunks_when_present_and_omits_when_absent(self, tmp_path, monkeypatch):
        monkeypatch.setattr("rag_lab.config.DATA_DIR", tmp_path)
        eval_dir = tmp_path / "eval_runs"
        eval_dir.mkdir(parents=True)

        with_chunks = eval_dir / "with_chunks.jsonl"
        with_chunks.write_text(
            json.dumps(
                {"query_id": "q1", "trust_score": 0.9, "trust_level": "HIGH", "latency_ms": 100, "n_used_chunks": 5}
            )
            + "\n"
            + json.dumps(
                {"query_id": "q2", "trust_score": 0.8, "trust_level": "HIGH", "latency_ms": 200, "n_used_chunks": 7}
            )
            + "\n"
        )
        legacy = eval_dir / "legacy.jsonl"
        legacy.write_text(
            json.dumps({"query_id": "q1", "trust_score": 0.9, "trust_level": "HIGH", "latency_ms": 100}) + "\n"
        )

        res_new = runner.invoke(app, ["eval", "show", "with_chunks.jsonl"])
        res_legacy = runner.invoke(app, ["eval", "show", "legacy.jsonl"])

        assert res_new.exit_code == 0, res_new.output
        assert "Avg used chunks: 6.00" in res_new.output
        assert res_legacy.exit_code == 0, res_legacy.output
        assert "Avg used chunks" not in res_legacy.output
