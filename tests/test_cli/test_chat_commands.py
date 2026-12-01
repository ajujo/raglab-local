"""Tests para los comandos del modo chat."""

import pytest
from rag_lab.cli_chat import ChatSession


class TestChatCommands:
    """Tests para los comandos /hyde, /rewrite, /feedback."""

    @pytest.fixture
    def session(self):
        """Crear una sesión de chat sin conectar a bases de datos reales."""
        # No inicializar almacenes reales para los tests
        session = object.__new__(ChatSession)
        session.history = []
        session.active_docs = None
        session.mode = "standard"
        session.temperature = 0.1
        session.top_k = 20
        session.rerank_top_k = 8
        session.embedding_device = "cpu"
        session.reranker_device = "cpu"
        session.hyde_enabled = False
        session.rewrite_enabled = False
        session.feedback_enabled = True
        return session

    def test_hyde_on(self, session):
        result = session.handle_command("/hyde", "on")
        assert session.hyde_enabled is True
        assert "activado" in result

    def test_hyde_off(self, session):
        session.hyde_enabled = True
        result = session.handle_command("/hyde", "off")
        assert session.hyde_enabled is False
        assert "desactivado" in result

    def test_hyde_status(self, session):
        session.hyde_enabled = True
        result = session.handle_command("/hyde")
        assert "activado" in result

    def test_rewrite_on(self, session):
        result = session.handle_command("/rewrite", "on")
        assert session.rewrite_enabled is True
        assert "activado" in result

    def test_rewrite_off(self, session):
        session.rewrite_enabled = True
        result = session.handle_command("/rewrite", "off")
        assert session.rewrite_enabled is False
        assert "desactivado" in result

    def test_feedback_on(self, session):
        session.feedback_enabled = False
        result = session.handle_command("/feedback", "on")
        assert session.feedback_enabled is True
        assert "activado" in result

    def test_feedback_off(self, session):
        result = session.handle_command("/feedback", "off")
        assert session.feedback_enabled is False
        assert "desactivado" in result

    def test_mode_hyde_sets_hyde_flag(self, session):
        session.handle_command("/mode", "hyde")
        assert session.mode == "hyde"
        assert session.hyde_enabled is True

    def test_mode_standard_clears_hyde_flag(self, session):
        session.hyde_enabled = True
        session.mode = "hyde"
        session.handle_command("/mode", "standard")
        assert session.mode == "standard"
        assert session.hyde_enabled is False

    def test_unknown_command(self, session):
        result = session.handle_command("/unknown")
        assert "desconocido" in result

    def test_quit_command(self, session):
        result = session.handle_command("/quit")
        assert result == "__QUIT__"

    def test_help_command(self, session):
        result = session.handle_command("/help")
        assert "/hyde" in result
        assert "/rewrite" in result
        assert "/feedback" in result
        assert "/cache" in result

    def test_cache_on_off_status_and_invalid(self, session):
        assert "activada" in session.handle_command("/cache")
        result_off = session.handle_command("/cache", "off")
        assert session.use_cache is False
        assert "desactivada" in result_off
        assert "desactivada" in session.handle_command("/cache")

        result_on = session.handle_command("/cache", "on")
        assert session.use_cache is True
        assert "activada" in result_on

        result_bad = session.handle_command("/cache", "maybe")
        assert "Uso: /cache [on|off]" in result_bad


class TestChatStatePersistence:
    """Tests para la persistencia del estado entre turnos."""

    @pytest.fixture
    def session(self):
        session = object.__new__(ChatSession)
        session.history = []
        session.active_docs = None
        session.mode = "standard"
        session.temperature = 0.1
        session.top_k = 20
        session.rerank_top_k = 8
        session.embedding_device = "cpu"
        session.reranker_device = "cpu"
        session.hyde_enabled = False
        session.rewrite_enabled = False
        session.feedback_enabled = True
        return session

    def test_state_persists_across_turns(self, session):
        # Activar HyDE
        session.handle_command("/hyde", "on")
        assert session.hyde_enabled is True

        # Simular otro turno — el estado se mantiene
        assert session.hyde_enabled is True
        assert session.rewrite_enabled is False
        assert session.feedback_enabled is True

    def test_multiple_flags_independent(self, session):
        session.handle_command("/hyde", "on")
        session.handle_command("/rewrite", "on")
        session.handle_command("/feedback", "off")

        assert session.hyde_enabled is True
        assert session.rewrite_enabled is True
        assert session.feedback_enabled is False


class TestChatEngineDelegationAndCache:
    """Tests offline para delegación al motor compartido, caché, sparse y --profile."""

    def _make_bare_session(self) -> ChatSession:
        session = object.__new__(ChatSession)
        session.history = []
        session.active_docs = None
        session.mode = "standard"
        session.temperature = 0.1
        session.top_k = 20
        session.rerank_top_k = 8
        session.embedding_device = "cpu"
        session.reranker_device = "cpu"
        session.hyde_enabled = False
        session.rewrite_enabled = False
        session.feedback_enabled = False
        session.vector_store = object()
        session.fts_store = object()
        session.doc_store = object()
        return session

    def test_run_query_delegates_with_object_new_compatibility(self):
        from unittest.mock import MagicMock, patch
        from rag_lab.query_engine import QueryResult

        session = self._make_bare_session()
        session.active_docs = ["doc_b", "doc_a"]

        verification = MagicMock()
        verification.response = "Respuesta verificada"
        qr = QueryResult(
            question="¿Qué es SDMX?",
            response="Respuesta verificada",
            chunks=[
                {"chunk_id": "c1", "doc_id": "doc_a", "rerank_score": 0.9},
                {"chunk_id": "c2", "doc_id": "other_doc", "rerank_score": 0.8},
            ],
            retrieved_chunks=[{"chunk_id": "c1", "doc_id": "doc_a"}],
            verification=verification,
        )

        with patch("rag_lab.cli_chat.run_query", return_value=qr) as mock_run:
            resp, sources, ver, chunks = session._run_query("¿Qué es SDMX?")

        req, stores = mock_run.call_args[0]
        assert req.cache_namespace == "chat"
        assert req.doc_ids == ["doc_b", "doc_a"]
        assert req.use_cache is True
        assert req.profile is False
        assert stores.doc_store is session.doc_store
        assert resp == "Respuesta verificada"
        assert ver is verification
        assert sources == ["doc_a"]
        assert [c["chunk_id"] for c in chunks] == ["c1"]

    def test_run_query_empty_retrieval_returns_4_tuple(self):
        from unittest.mock import patch
        from rag_lab.query_engine import QueryResult

        session = self._make_bare_session()
        qr = QueryResult(question="Nada", retrieved_chunks=[])
        with patch("rag_lab.cli_chat.run_query", return_value=qr):
            resp, sources, ver, chunks = session._run_query("Nada")

        assert resp == "No se encontraron resultados relevantes."
        assert sources == []
        assert ver is None
        assert chunks == []

    def test_chat_cache_filters_active_docs_and_respects_toggle(self, tmp_path):
        from unittest.mock import MagicMock, patch
        import numpy as np
        from rag_lab.cache.query_cache import QueryCache, make_cache_key
        from rag_lab.storage.docstore import DocStore

        doc_store = DocStore(db_path=tmp_path / "docstore.sqlite")
        doc_store.initialize()
        cache = QueryCache(db_path=tmp_path / "query_cache.sqlite")
        cache.initialize()

        session = self._make_bare_session()
        session.mode = "fast"
        session.doc_store = doc_store
        session.cache = cache
        session.use_cache = True
        session.active_docs = ["doc_b", "doc_a"]

        fake_chunks = [{"chunk_id": "c1", "doc_id": "doc_a", "text": "hello", "score": 0.9}]

        def fake_encode(items, batch_size=1, device="cpu"):
            return np.zeros((len(items), 4), dtype="float32"), {0: {1: 0.5}}

        verification = MagicMock()
        verification.response = "ok"

        with (
            patch("rag_lab.query_engine.process_query", return_value=[{"text": "q", "type": "original"}]),
            patch("rag_lab.query_engine.encode_chunks", side_effect=fake_encode),
            patch("rag_lab.query_engine.hybrid_search", return_value=fake_chunks) as mock_hs,
            patch(
                "rag_lab.query_engine.build_prompt_plan",
                return_value=MagicMock(
                    system="sys", user="usr", prompt_tokens=10, output_tokens=50, used_chunks=fake_chunks
                ),
            ),
            patch("rag_lab.query_engine.generate_response", return_value="ok"),
            patch("rag_lab.query_engine.verify_and_score", return_value=verification),
        ):
            session._run_query("q")
            assert session._last_result.cache_hit is False
            assert mock_hs.call_count == 1

            # Second call with same active_docs (even in different order) hits cache
            session.active_docs = ["doc_a", "doc_b"]
            session._run_query("q")
            assert session._last_result.cache_hit is True
            assert mock_hs.call_count == 1

            # Verify cache key was built with filters={"doc_ids": sorted(active_docs)}
            expected_key = make_cache_key(
                "q",
                namespace="chat",
                filters={"doc_ids": ["doc_a", "doc_b"]},
                top_k=session.top_k,
                fast=True,
                reranking=False,
                hyde_enabled=False,
                rewrite=False,
                embedding_device="cpu",
                reranker_device="cpu",
                corpus_fingerprint=session._last_result.corpus_fingerprint,
            )
            assert session._last_result.cache_key == expected_key

            # /cache off bypasses cache
            session.handle_command("/cache", "off")
            session._run_query("q")
            assert session._last_result.cache_hit is False
            assert mock_hs.call_count == 2

        cache.close()
        doc_store.close()

    def test_use_for_sparse_false_does_not_contaminate_sparse_vector(self):
        from unittest.mock import MagicMock, patch
        import numpy as np

        session = self._make_bare_session()
        session.mode = "fast"
        session.use_cache = False
        session.hyde_enabled = True

        queries = [
            {"text": "original q", "type": "original", "use_for_sparse": True},
            {"text": "hypothetical doc", "type": "hyde", "use_for_sparse": False},
        ]
        sparse_calls = []

        def fake_encode(items, batch_size=1, device="cpu"):
            return np.zeros((1, 4), dtype="float32"), {"k": {42: 0.99}}

        def fake_hybrid_search(*args, **kwargs):
            sparse_calls.append(kwargs.get("query_sparse"))
            return [{"chunk_id": "c1", "doc_id": "d1", "text": "t", "score": 0.8}]

        verification = MagicMock()
        verification.response = "ok"

        with (
            patch("rag_lab.query_engine.process_query", return_value=queries),
            patch("rag_lab.query_engine.encode_chunks", side_effect=fake_encode),
            patch("rag_lab.query_engine.hybrid_search", side_effect=fake_hybrid_search),
            patch(
                "rag_lab.query_engine.build_prompt_plan",
                return_value=MagicMock(
                    system="sys",
                    user="usr",
                    prompt_tokens=10,
                    output_tokens=50,
                    used_chunks=[{"chunk_id": "c1", "doc_id": "d1", "text": "t", "score": 0.8}],
                ),
            ),
            patch("rag_lab.query_engine.generate_response", return_value="ok"),
            patch("rag_lab.query_engine.verify_and_score", return_value=verification),
        ):
            session._run_query("original q")

        assert sparse_calls == [{42: 0.99}, {}]

    def test_chat_loop_profile_prints_and_saves_report_per_turn(self):
        from unittest.mock import MagicMock, patch
        from rag_lab.query_engine import QueryResult

        session = self._make_bare_session()
        session.profile = True
        session.use_cache = True

        verification = MagicMock()
        verification.response = "Respuesta"
        verification.get_warnings.return_value = []
        verification.format_verification_block.return_value = "[OK]"

        qr = QueryResult(
            question="Hola",
            response="Respuesta",
            chunks=[{"chunk_id": "c1", "doc_id": "d1"}],
            retrieved_chunks=[{"chunk_id": "c1", "doc_id": "d1"}],
            verification=verification,
            phase_durations={"llm_generation": 0.25},
        )

        with (
            patch("rag_lab.cli_chat.run_query", return_value=qr),
            patch("rag_lab.cli_chat.console.input", side_effect=["Hola", "/quit"]),
            patch("rag_lab.cli_chat.console.print") as mock_print,
            patch("rag_lab.cli_chat.generate_report", return_value="PROFILE_TABLE") as mock_gen_report,
            patch("rag_lab.cli_chat.save_report_json") as mock_save_report,
        ):
            session.chat_loop()

        mock_gen_report.assert_called_once_with({"llm_generation": 0.25})
        mock_save_report.assert_called_once_with({"llm_generation": 0.25})
        printed = "\n".join(str(call.args[0]) for call in mock_print.call_args_list if call.args)
        assert "Caché=ON" in printed
        assert "PROFILE_TABLE" in printed

    def test_cli_chat_no_cache_flag_passes_through(self):
        from unittest.mock import patch
        from typer.testing import CliRunner
        from rag_lab.cli import app

        runner = CliRunner()
        with patch("rag_lab.cli.setup_logging"), patch("rag_lab.cli.run_chat") as mock_run_chat:
            res = runner.invoke(app, ["chat", "--no-cache", "--profile", "--cpu-embedding", "--cpu-reranker"])

        assert res.exit_code == 0
        mock_run_chat.assert_called_once_with(
            cpu_embedding=True,
            cpu_reranker=True,
            profile=True,
            no_cache=True,
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
