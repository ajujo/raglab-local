"""Tests for CLI commands (mocked)

Tests:
- ingest command
- query command
"""

import pytest
from unittest.mock import Mock, patch
from typer.testing import CliRunner

from rag_lab.cli import app


class TestCLI:
    @pytest.fixture
    def runner(self):
        return CliRunner()

    def test_ingest_command(self, runner):
        with (
            patch("rag_lab.storage.docstore.DocStore") as mock_ds_cls,
            patch("rag_lab.storage.vector_store.VectorStore") as mock_vs_cls,
        ):
            mock_ds = Mock()
            mock_ds._conn = Mock()
            mock_ds_cls.return_value = mock_ds
            mock_vs_cls.return_value = Mock()
            with patch("rag_lab.config.SOURCES", []):
                result = runner.invoke(app, ["ingest"])
            # Should not crash
            assert result.exit_code == 0 or result.exit_code == 1

    def test_query_command(self, runner):
        with patch("rag_lab.query_engine.process_query") as mock_process:
            mock_process.return_value = []
            result = runner.invoke(app, ["query", "test question"])
            # Should not crash
            assert result.exit_code == 0

    def test_query_delegates_to_run_query_with_profile_and_feedback(self, runner):
        from rag_lab.exceptions import LLMConnectionError, LLMContextOverflowError, RAGLabError
        from rag_lab.query_engine import QueryResult

        verification = Mock()
        verification.response = "Verified answer"
        verification.get_warnings.return_value = ["Check citation"]
        verification.format_verification_block.return_value = "[Verification: HIGH]"
        verification.score_result.final_score = 0.92
        verification.score_result.confidence_level.value = "HIGH"

        qr = QueryResult(
            question="What is SDMX?",
            response="Verified answer",
            chunks=[{"chunk_id": "c1", "doc_id": "d1", "rerank_score": 0.9}],
            retrieved_chunks=[{"chunk_id": "c1", "doc_id": "d1"}],
            verification=verification,
            cache_hit=True,
            cache_key="abcdef1234567890",
            corpus_fingerprint="fp-1",
            phase_durations={"llm_generation": 0.1},
        )

        with (
            patch("rag_lab.cli.setup_logging"),
            patch("rag_lab.cli.VectorStore"),
            patch("rag_lab.cli.FTSStore"),
            patch("rag_lab.cli.DocStore"),
            patch("rag_lab.cli.run_query", return_value=qr) as mock_run,
            patch("rag_lab.cli._print_feedback_hints") as mock_hints,
            patch("rag_lab.cli.generate_report", return_value="PERF REPORT"),
            patch("rag_lab.cli.save_report_json") as mock_save_report,
            patch("rag_lab.cli._collect_feedback") as mock_feedback,
        ):
            result = runner.invoke(app, ["query", "What is SDMX?", "--profile"])

        assert result.exit_code == 0
        req = mock_run.call_args[0][0]
        assert req.cache_namespace == "cli"
        assert req.profile is True
        assert req.raise_on_verification_error is False
        assert "cache hit" in result.output
        assert "Verified answer" in result.output
        assert "Check citation" in result.output
        assert "[Verification: HIGH]" in result.output
        assert "PERF REPORT" in result.output
        mock_hints.assert_called_once()
        mock_save_report.assert_called_once_with({"llm_generation": 0.1})
        mock_feedback.assert_called_once()

        for exc, label in [
            (LLMConnectionError("conn down"), "LLM Error:"),
            (LLMContextOverflowError("too long"), "Context Error:"),
            (RAGLabError("rag fail"), "RAG-Lab Error:"),
        ]:
            with (
                patch("rag_lab.cli.setup_logging"),
                patch("rag_lab.cli.VectorStore"),
                patch("rag_lab.cli.FTSStore"),
                patch("rag_lab.cli.DocStore"),
                patch("rag_lab.cli.run_query", side_effect=exc),
            ):
                err_res = runner.invoke(app, ["query", "What is SDMX?", "--no-feedback"])
            assert err_res.exit_code == 0
            assert label in err_res.output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
