"""Configuration for the E2E evaluation module."""

from pathlib import Path

from rag_lab import config

EVAL_DEFAULT_SUITE = "official"
EVAL_TEMPERATURE = 0.0
EVAL_TOP_K = 50
EVAL_RERANK_TOP_K = 8
EVAL_DISABLE_CACHE = True


def get_eval_output_dir() -> Path:
    """Return the directory for evaluation runs under the configured data directory."""
    return config.get_data_dir() / "eval_runs"


def get_benchmark_queries_path() -> Path:
    """Return the benchmark queries file under the configured data directory."""
    return config.get_data_dir() / "benchmark_queries.yaml"
