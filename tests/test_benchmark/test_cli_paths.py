"""Verify benchmark and calibration query paths with offline runners."""

import pytest

from rag_lab import config
from rag_lab.benchmark import __main__ as benchmark_cli
from rag_lab.benchmark import calibrate as calibration_cli
from rag_lab.benchmark.calibration import CalibrationRunner
from rag_lab.benchmark.runner import BenchmarkRunner


@pytest.mark.parametrize(
    ("cli", "runner_class"),
    [(benchmark_cli, BenchmarkRunner), (calibration_cli, CalibrationRunner)],
)
def test_query_path_uses_runtime_default_or_explicit_argument(cli, runner_class, tmp_path, monkeypatch):
    data_dir = tmp_path / "configured"
    data_dir.mkdir()
    (data_dir / "benchmark_queries.yaml").write_text("queries:\n  - id: default\n    text: test\n", encoding="utf-8")
    explicit = tmp_path / "explicit.yaml"
    explicit.write_text("queries:\n  - id: explicit\n    text: test\n", encoding="utf-8")
    monkeypatch.setattr(config, "DATA_DIR", data_dir)

    loaded_ids = []

    def run_offline(self, queries, **kwargs):
        loaded_ids.extend(query["id"] for query in queries)
        return {}

    monkeypatch.setattr(runner_class, "run", run_offline)

    assert cli.main(["--no-markdown"]) == 0
    assert cli.main(["--no-markdown", "--queries", str(explicit)]) == 0
    assert loaded_ids == ["default", "explicit"]
