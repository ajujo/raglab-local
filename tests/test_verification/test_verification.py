"""Tests para la Verification Layer.

Verifica los tres componentes: verifier, consistency, y scoring.
"""

import pytest
from rag_lab.verification.verifier import (
    verify_citations_layer,
    CitationResult,
    CitationStatus,
)
from rag_lab.verification.scoring import calculate_score, ConfidenceLevel
from rag_lab.verification.consistency import ConsistencyResult, run_consistency_check, _parse_response, _compute_score
from rag_lab.verification.pipeline import verify_and_score, VerificationResult, _score_bar


class TestScoreBar:
    """Tests para la función auxiliar de barra visual."""

    def test_score_bar_full(self):
        bar = _score_bar(1.0)
        assert bar == "█" * 10

    def test_score_bar_empty(self):
        bar = _score_bar(0.0)
        assert bar == "░" * 10

    def test_score_bar_half(self):
        bar = _score_bar(0.5)
        assert bar == "█" * 5 + "░" * 5


class TestVerifier:
    """Tests para el componente de verificación de citas."""

    def test_verify_valid_citation(self):
        response = "SDMX es un estándar [[1] Fuente: doc1 | Sección: Section 1 | Líneas: 10-20]"
        chunks = [{"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Section 1", "line_start": 10, "line_end": 20}]
        results = verify_citations_layer(response, chunks)
        assert len(results) == 1
        assert results[0].status == CitationStatus.VALID
        assert results[0].matched_chunk is not None

    def test_verify_invalid_citation(self):
        response = "Algo [[1] Fuente: doc_missing | Sección: Section X | Líneas: 99-100]"
        chunks = [{"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Section 1", "line_start": 10, "line_end": 20}]
        results = verify_citations_layer(response, chunks)
        assert len(results) == 1
        assert results[0].status == CitationStatus.INVALID
        assert results[0].matched_chunk is None

    def test_verify_partial_citation(self):
        response = "Dato [[1] Fuente: doc1 | Sección: Section 1 | Líneas: 10-30]"
        chunks = [{"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Section 1", "line_start": 10, "line_end": 20}]
        results = verify_citations_layer(response, chunks)
        assert len(results) == 1
        assert results[0].status == CitationStatus.PARTIAL

    def test_no_citations(self):
        response = "Esta respuesta no tiene citas."
        chunks = [{"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Section 1", "line_start": 10, "line_end": 20}]
        results = verify_citations_layer(response, chunks)
        assert len(results) == 0


class TestConsistency:
    """Tests para el componente de consistency check."""

    def test_parse_response_valid(self):
        raw = "UNSUPPORTED: NO\nCONTRADICTIONS: NO\nHALLUCINATIONS: NO\nDETAILS:"
        result = _parse_response(raw)
        assert result is not None
        assert result["UNSUPPORTED"] == "NO"
        assert result["CONTRADICTIONS"] == "NO"
        assert result["HALLUCINATIONS"] == "NO"

    def test_parse_response_invalid(self):
        raw = "ALGO: SI\nOTRA: NO"
        result = _parse_response(raw)
        assert result is None

    def test_compute_score_hallucinations(self):
        parsed = {
            "UNSUPPORTED": "NO",
            "CONTRADICTIONS": "NO",
            "HALLUCINATIONS": "SI",
            "DETAILS": "Hallucination detected",
        }
        assert _compute_score(parsed) == 0.0

    def test_compute_score_unsupported(self):
        parsed = {"UNSUPPORTED": "SI", "CONTRADICTIONS": "NO", "HALLUCINATIONS": "NO", "DETAILS": "Unsupported claim"}
        assert _compute_score(parsed) == 0.5

    def test_compute_score_ok(self):
        parsed = {"UNSUPPORTED": "NO", "CONTRADICTIONS": "NO", "HALLUCINATIONS": "NO", "DETAILS": ""}
        assert _compute_score(parsed) == 1.0

    def test_run_consistency_check_mock(self):
        def mock_llm_call(prompt):
            return "UNSUPPORTED: NO\nCONTRADICTIONS: NO\nHALLUCINATIONS: NO\nDETAILS:"

        result = run_consistency_check(
            response="Respuesta de prueba",
            retrieved_chunks=[{"text": "Chunk 1"}, {"text": "Chunk 2"}],
            llm_call=mock_llm_call,
            max_retries=2,
        )
        assert result.parse_success is True
        assert result.score == 1.0
        assert result.has_hallucinations is False


class TestScoring:
    """Tests para el componente de scoring."""

    def test_score_all_valid(self):
        consistency = ConsistencyResult(
            has_unsupported_claims=False,
            has_contradictions=False,
            has_hallucinations=False,
            details="",
            score=1.0,
            parse_success=True,
        )
        citation_results = [
            CitationResult(citation_text="[[1] ...", status=CitationStatus.VALID, matched_chunk={"chunk_id": "c1"}),
            CitationResult(citation_text="[[2] ...", status=CitationStatus.VALID, matched_chunk={"chunk_id": "c2"}),
        ]
        retrieval_scores = [0.9, 0.85, 0.8]
        score = calculate_score(citation_results, retrieval_scores, consistency, 3)
        assert score.citation_score == 1.0
        assert score.consistency_score == 1.0
        assert score.coverage_score == pytest.approx(1.0)  # 2/2 citations verified
        assert score.final_score > 0.75
        assert score.confidence_level == ConfidenceLevel.HIGH

    def test_score_with_invalid(self):
        consistency = ConsistencyResult(
            has_unsupported_claims=False,
            has_contradictions=False,
            has_hallucinations=False,
            details="",
            score=1.0,
            parse_success=True,
        )
        citation_results = [
            CitationResult(citation_text="[[1] ...", status=CitationStatus.VALID, matched_chunk={"chunk_id": "c1"}),
            CitationResult(citation_text="[[2] ...", status=CitationStatus.INVALID, matched_chunk=None),
        ]
        retrieval_scores = [0.5, 0.4]
        score = calculate_score(citation_results, retrieval_scores, consistency, 2)
        assert score.citation_score == 0.5
        assert score.confidence_level == ConfidenceLevel.MEDIUM

    def test_score_low_confidence(self):
        consistency = ConsistencyResult(
            has_unsupported_claims=True,
            has_contradictions=True,
            has_hallucinations=False,
            details="Issues found",
            score=0.0,
            parse_success=True,
        )
        citation_results = [
            CitationResult(citation_text="[[1] ...", status=CitationStatus.INVALID, matched_chunk=None),
            CitationResult(citation_text="[[2] ...", status=CitationStatus.INVALID, matched_chunk=None),
        ]
        retrieval_scores = [0.2, 0.1]
        score = calculate_score(citation_results, retrieval_scores, consistency, 5)
        # citation=0.0, retrieval=0.5(norm), consistency=0.0, coverage=0.0
        # final = 0.0*0.35 + 0.5*0.30 + 0.0*0.25 + 0.0*0.10 = 0.15
        assert score.confidence_level == ConfidenceLevel.LOW


class TestPipeline:
    """Tests para el pipeline de verificación."""

    def test_pipeline_basic(self):
        response = "Respuesta [[1] Fuente: doc1 | Sección: Sec1 | Líneas: 10-20]"
        chunks = [
            {"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Sec1", "line_start": 10, "line_end": 20},
            {"chunk_id": "c2", "doc_id": "doc1", "heading_path": "Sec2", "line_start": 30, "line_end": 40},
        ]
        retrieval_scores = [0.9, 0.8]

        result = verify_and_score(response, chunks, retrieval_scores, enable_consistency_check=False)

        assert isinstance(result, VerificationResult)
        assert len(result.citation_results) == 1
        assert result.score_result.final_score > 0
        assert result.format_verification_block() is not None

    def test_pipeline_warnings(self):
        response = "Respuesta [[1] Fuente: doc_missing | Sección: SecX | Líneas: 99-100]"
        chunks = [
            {"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Sec1", "line_start": 10, "line_end": 20},
        ]
        retrieval_scores = [0.9]

        result = verify_and_score(response, chunks, retrieval_scores, enable_consistency_check=False)
        warnings = result.get_warnings()
        assert len(warnings) == 1
        assert "inválida" in warnings[0].lower() or "invalid" in warnings[0].lower()

    def test_pipeline_low_score_warning(self):
        """Warning fires when score spread is < 0.5 (reranker can't differentiate)."""
        response = "Respuesta [[1] Fuente: doc1 | Sección: Sec1 | Líneas: 10-20]"
        chunks = [
            {"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Sec1", "line_start": 10, "line_end": 20},
            {"chunk_id": "c2", "doc_id": "doc1", "heading_path": "Sec2", "line_start": 30, "line_end": 40},
        ]
        # Spread = 0.3 < 0.5 → warning should fire
        retrieval_scores = [0.5, 0.2]

        result = verify_and_score(response, chunks, retrieval_scores, enable_consistency_check=False)
        warnings = result.get_warnings()
        low_score_warning = [w for w in warnings if "relevancia baja" in w.lower()]
        assert len(low_score_warning) == 1

    def test_verification_block_format(self):
        response = "Respuesta"
        chunks = [
            {"chunk_id": "c1", "doc_id": "doc1", "heading_path": "Sec1", "line_start": 10, "line_end": 20},
            {"chunk_id": "c2", "doc_id": "doc1", "heading_path": "Sec2", "line_start": 30, "line_end": 40},
            {"chunk_id": "c3", "doc_id": "doc2", "heading_path": "Sec3", "line_start": 50, "line_end": 60},
        ]
        retrieval_scores = [0.91, 0.74, 0.61]

        result = verify_and_score(response, chunks, retrieval_scores, enable_consistency_check=False)
        block = result.format_verification_block()

        # Verify structure
        assert "Fragmentos recuperados:" in block
        assert "[1]" in block
        assert "[2]" in block
        assert "[3]" in block
        assert "█" in block
        assert "░" in block

    def test_verify_and_score_consistency_check_passes_bounded_kwargs(self):
        from unittest.mock import patch

        chunks = [
            {
                "chunk_id": "1",
                "doc_id": "doc.md",
                "text": "SDMX is a standard.",
                "line_start": 1,
                "line_end": 5,
            }
        ]
        response = "SDMX es un estándar. [[1] Fuente: doc.md | Sección: Intro | Líneas: 1-5]"

        with patch(
            "rag_lab.verification.pipeline.generate_response",
            return_value="UNSUPPORTED: NO\nCONTRADICTIONS: NO\nHALLUCINATIONS: NO\nDETAILS:",
        ) as mock_gen:
            result = verify_and_score(
                response,
                chunks,
                [0.9],
                enable_consistency_check=True,
            )

        assert result.consistency_result.parse_success is True
        mock_gen.assert_called_once()
        _, kwargs = mock_gen.call_args
        assert kwargs["force_no_thinking"] is True
        assert kwargs["max_tokens"] == 256
        assert kwargs["temperature"] == 0.0
        assert "context_window" not in kwargs

    def test_verify_and_score_propagates_context_window(self):
        from unittest.mock import patch

        chunks = [
            {
                "chunk_id": "1",
                "doc_id": "doc.md",
                "text": "SDMX is a standard.",
                "line_start": 1,
                "line_end": 5,
            }
        ]
        response = "SDMX es un estándar. [[1] Fuente: doc.md | Sección: Intro | Líneas: 1-5]"

        with patch(
            "rag_lab.verification.pipeline.generate_response",
            return_value="UNSUPPORTED: NO\nCONTRADICTIONS: NO\nHALLUCINATIONS: NO\nDETAILS:",
        ) as mock_gen:
            result = verify_and_score(
                response,
                chunks,
                [0.9],
                enable_consistency_check=True,
                context_window=32768,
            )

        assert result.consistency_result.parse_success is True
        mock_gen.assert_called_once()
        _, kwargs = mock_gen.call_args
        assert kwargs["force_no_thinking"] is True
        assert kwargs["max_tokens"] == 256
        assert kwargs["temperature"] == 0.0
        assert kwargs["context_window"] == 32768


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
