"""Offline unit tests for unified [s/n] response feedback on FeedbackStore."""

import io
import json
from pathlib import Path

import pytest

import rag_lab.cli as cli_module
import rag_lab.feedback.store as feedback_store_module
from rag_lab.cli_chat import ChatSession
from rag_lab.feedback.store import (
    FeedbackStore,
    parse_feedback_answer,
    record_response_feedback,
)


def _sample_chunks() -> list[dict]:
    return [
        {"chunk_id": "chunk-1", "doc_id": "sdmx_glossary", "rerank_score": 0.91},
        {"chunk_id": "chunk-2", "doc_id": "sdmx_guide", "score": 0.74},
    ]


def _make_chat_session(mode: str = "standard") -> ChatSession:
    session = object.__new__(ChatSession)
    session.mode = mode
    session.hyde_enabled = mode == "hyde"
    session.rewrite_enabled = False
    session.feedback_enabled = True
    return session


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("s", True),
        ("S\n", True),
        ("sí", True),
        (" si ", True),
        ("yes", True),
        ("Y", True),
        ("n", False),
        ("NO\n", False),
        ("", None),
        ("\n", None),
        ("maybe", None),
    ],
)
def test_parse_feedback_answer(raw: str, expected: bool | None) -> None:
    assert parse_feedback_answer(raw) is expected


def test_record_response_feedback_useful_persists_per_chunk(tmp_path: Path) -> None:
    db = tmp_path / "docstore.sqlite"
    row_ids = record_response_feedback(
        question="What is SDMX?",
        chunks=_sample_chunks(),
        useful=True,
        source="cli_query",
        pipeline_variant="hyde",
        cache_hit=True,
        cache_key="key-123",
        corpus_fingerprint="10:2:0",
        final_score=0.875,
        score_level="HIGH",
        hyde_used=True,
        rewritten_query="SDMX definition",
        db_path=db,
    )

    assert len(row_ids) == 2

    store = FeedbackStore(db_path=db)
    try:
        rows = sorted(store.list(), key=lambda r: r["rank"])
        stats = store.stats()
    finally:
        store.close()

    assert [r["chunk_id"] for r in rows] == ["chunk-1", "chunk-2"]
    assert [r["doc_id"] for r in rows] == ["sdmx_glossary", "sdmx_guide"]
    assert [r["rank"] for r in rows] == [1, 2]
    assert all(r["feedback"] == "useful" for r in rows)
    assert all(r["source"] == "cli_query" for r in rows)
    assert all(r["pipeline_variant"] == "hyde" for r in rows)
    assert all(r["cache_hit"] == 1 for r in rows)
    assert all(r["cache_key"] == "key-123" for r in rows)
    assert all(r["corpus_fingerprint"] == "10:2:0" for r in rows)

    note = json.loads(rows[0]["user_note"])
    assert note == {
        "final_score": 0.875,
        "hyde_used": True,
        "rewritten_query": "SDMX definition",
        "score_level": "HIGH",
    }
    assert stats["total_events"] == 2
    assert stats["unique_queries"] == 1
    assert stats["unique_chunks"] == 2
    assert stats["by_feedback_type"] == {"useful": 2}


def test_record_response_feedback_not_useful_and_empty_chunks(tmp_path: Path) -> None:
    db = tmp_path / "docstore.sqlite"
    row_ids = record_response_feedback(
        question="Unanswered question",
        chunks=[],
        useful=False,
        source="cli_chat",
        db_path=db,
    )

    assert len(row_ids) == 1

    store = FeedbackStore(db_path=db)
    try:
        rows = store.list()
    finally:
        store.close()

    assert len(rows) == 1
    assert rows[0]["feedback"] == "not_useful"
    assert rows[0]["chunk_id"] == ""
    assert rows[0]["doc_id"] == ""
    assert rows[0]["rank"] is None
    assert rows[0]["user_note"] is None


def test_record_response_feedback_reuses_injected_store_without_closing(tmp_path: Path) -> None:
    db = tmp_path / "docstore.sqlite"
    store = FeedbackStore(db_path=db)
    store.initialize()
    try:
        row_ids = record_response_feedback(
            question="What is a DSD?",
            chunks=[{"chunk_id": "c-dsd", "doc_id": "sdmx_dsd"}],
            useful=True,
            user_note="manual note",
            store=store,
        )
        assert len(row_ids) == 1
        assert store._conn is not None
        rows = store.list()
        assert len(rows) == 1
        assert rows[0]["user_note"] == "manual note"
    finally:
        store.close()


@pytest.mark.parametrize(
    ("stdin_value", "expected_feedback"),
    [
        ("s\n", "useful"),
        ("n\n", "not_useful"),
    ],
)
def test_cli_collect_feedback_persists_to_docstore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdin_value: str,
    expected_feedback: str,
) -> None:
    db = tmp_path / "docstore.sqlite"
    monkeypatch.setattr(feedback_store_module, "FEEDBACK_DB_PATH", db)
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_value))

    cli_module._collect_feedback(
        question="What is SDMX?",
        rewritten_query=None,
        hyde_used=False,
        chunks=_sample_chunks(),
        final_score=0.9,
        score_level="HIGH",
        pipeline_variant="standard",
        cache_hit=False,
        cache_key="k1",
        corpus_fingerprint="5:1:0",
    )

    store = FeedbackStore(db_path=db)
    try:
        rows = store.list()
    finally:
        store.close()

    assert len(rows) == 2
    assert {r["feedback"] for r in rows} == {expected_feedback}
    assert {r["source"] for r in rows} == {"cli_query"}
    assert not (tmp_path / "feedback.db").exists()


@pytest.mark.parametrize("stdin_value", ["\n", "invalid\n"])
def test_cli_collect_feedback_skips_empty_or_invalid_input(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdin_value: str,
) -> None:
    db = tmp_path / "docstore.sqlite"
    monkeypatch.setattr(feedback_store_module, "FEEDBACK_DB_PATH", db)
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_value))

    cli_module._collect_feedback(
        question="What is SDMX?",
        rewritten_query=None,
        hyde_used=False,
        chunks=_sample_chunks(),
        final_score=0.8,
        score_level="HIGH",
    )

    assert not db.exists()


@pytest.mark.parametrize("exc_cls", [EOFError, KeyboardInterrupt])
def test_cli_collect_feedback_handles_interrupted_stdin(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exc_cls: type[BaseException],
) -> None:
    db = tmp_path / "docstore.sqlite"
    monkeypatch.setattr(feedback_store_module, "FEEDBACK_DB_PATH", db)

    class _BrokenStdin:
        def readline(self) -> str:
            raise exc_cls()

    monkeypatch.setattr("sys.stdin", _BrokenStdin())

    cli_module._collect_feedback(
        question="What is SDMX?",
        rewritten_query=None,
        hyde_used=False,
        chunks=_sample_chunks(),
        final_score=0.8,
        score_level="HIGH",
    )

    assert not db.exists()


@pytest.mark.parametrize(
    ("stdin_value", "expected_feedback"),
    [
        ("sí\n", "useful"),
        ("no\n", "not_useful"),
    ],
)
def test_chat_collect_feedback_persists_to_docstore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdin_value: str,
    expected_feedback: str,
) -> None:
    db = tmp_path / "docstore.sqlite"
    monkeypatch.setattr(feedback_store_module, "FEEDBACK_DB_PATH", db)
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_value))

    session = _make_chat_session(mode="fast")
    session._collect_feedback(
        question="How does codelist work?",
        rewritten_query=None,
        hyde_used=False,
        chunks=_sample_chunks(),
        final_score=0.65,
        score_level="MEDIUM",
    )

    store = FeedbackStore(db_path=db)
    try:
        rows = store.list()
    finally:
        store.close()

    assert len(rows) == 2
    assert {r["feedback"] for r in rows} == {expected_feedback}
    assert {r["source"] for r in rows} == {"cli_chat"}
    assert {r["pipeline_variant"] for r in rows} == {"fast"}
    assert not (tmp_path / "feedback.db").exists()


def test_chat_collect_feedback_skips_on_enter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = tmp_path / "docstore.sqlite"
    monkeypatch.setattr(feedback_store_module, "FEEDBACK_DB_PATH", db)
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))

    session = _make_chat_session(mode="standard")
    session._collect_feedback(
        question="How does codelist work?",
        rewritten_query=None,
        hyde_used=False,
        chunks=_sample_chunks(),
        final_score=0.65,
        score_level="MEDIUM",
    )

    assert not db.exists()
