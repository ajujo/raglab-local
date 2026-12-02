"""RAG-08 regression: context-window budgeting.

These tests use an injected deterministic token counter so they do not depend
on the BGE tokenizer being present.  They assert the invariants:

  * prompt + output + safety margin never exceeds the window;
  * lowest-ranked chunks are dropped (not silently truncated) to fit;
  * an impossible base prompt raises LLMContextOverflowError;
  * generate_response caps max_tokens against the window and refuses to send
    when no minimum output budget is left.
"""

from unittest.mock import Mock, patch

import pytest

from rag_lab.config import (
    LLM_CONTEXT_SAFETY_MARGIN,
    LLM_CONTEXT_WINDOW,
    LLM_MIN_OUTPUT_TOKENS,
)
from rag_lab.exceptions import LLMContextOverflowError
from rag_lab.generation.prompt_builder import build_prompt, build_prompt_plan


def _counter(text: str) -> int:
    # Deterministic, cheap: 1 token per 4 chars.
    return max(1, len(text) // 4)


def _chunk(i: int, words: int = 40) -> dict:
    return {
        "chunk_id": f"c{i}",
        "doc_id": "doc",
        "heading_path": f"H{i}",
        "text": "palabra " * words,
        "line_start": i,
        "line_end": i + 1,
    }


class TestPromptBudget:
    def test_fits_within_window(self):
        chunks = [_chunk(i) for i in range(50)]
        plan = build_prompt_plan(
            "¿Qué es SDMX?",
            chunks,
            system_prompt="sys",
            window=1024,
            max_output_tokens=128,
            safety_margin=64,
            min_output_tokens=32,
            token_counter=_counter,
        )
        assert plan.prompt_tokens + plan.output_tokens + 64 <= 1024

    def test_drops_lowest_ranked_chunks(self):
        chunks = [_chunk(i) for i in range(50)]
        plan = build_prompt_plan(
            "question",
            chunks,
            system_prompt="sys",
            window=900,
            max_output_tokens=128,
            safety_margin=64,
            min_output_tokens=32,
            token_counter=_counter,
        )
        assert plan.dropped_chunks, "expected some chunks to be dropped"
        # Kept chunks must be a prefix of the ranking (best first).
        assert plan.used_chunks == chunks[: len(plan.used_chunks)]

    def test_huge_base_raises_explicit_error(self):
        with pytest.raises(LLMContextOverflowError):
            build_prompt_plan(
                "q" * 10000,
                [_chunk(0)],
                window=512,
                max_output_tokens=64,
                safety_margin=32,
                min_output_tokens=16,
                token_counter=_counter,
            )

    def test_output_budget_never_exceeds_requested(self):
        plan = build_prompt_plan(
            "q",
            [_chunk(i) for i in range(5)],
            window=8192,
            max_output_tokens=256,
            safety_margin=64,
            min_output_tokens=32,
            token_counter=_counter,
        )
        from rag_lab.config import LLM_THINKING_TOKEN_MULTIPLIER

        assert plan.output_tokens <= 256 * LLM_THINKING_TOKEN_MULTIPLIER

    def test_compat_build_prompt_still_returns_tuple(self):
        system, user = build_prompt("What is SDMX?", [_chunk(0)])
        assert isinstance(system, str) and isinstance(user, str)
        assert "palabra" in user


class TestGenerateResponseBudget:
    def _fake_client(self, captured):
        client = Mock()

        def create(**kwargs):
            captured.update(kwargs)
            resp = Mock()
            resp.choices = [Mock()]
            resp.choices[0].message.content = "ok"
            resp.choices[0].message.reasoning_content = ""
            resp.choices[0].finish_reason = "stop"
            resp.usage = None
            return resp

        client.chat.completions.create.side_effect = create
        return client

    def test_caps_max_tokens_against_window(self):
        captured = {}
        with patch("rag_lab.generation.llm_client._get_client", return_value=self._fake_client(captured)):
            from rag_lab.generation.llm_client import generate_response

            generate_response(
                "sys",
                "user",
                max_tokens=2048,
                prompt_tokens=4000,
                context_window=8192,
            )
        assert captured["max_tokens"] <= 8192 - 4000 - LLM_CONTEXT_SAFETY_MARGIN

    def test_total_budget_from_plan_is_respected(self):
        captured = {}
        with patch("rag_lab.generation.llm_client._get_client", return_value=self._fake_client(captured)):
            from rag_lab.generation.llm_client import generate_response

            generate_response(
                "sys",
                "user",
                prompt_tokens=1000,
                context_window=8192,
                total_max_tokens=3000,
            )
        assert captured["max_tokens"] == 3000

    def test_no_room_raises(self):
        with patch("rag_lab.generation.llm_client._get_client", return_value=self._fake_client({})):
            from rag_lab.generation.llm_client import generate_response

            with pytest.raises(LLMContextOverflowError):
                generate_response(
                    "sys",
                    "user",
                    prompt_tokens=8192,
                    context_window=8192,
                )

    def test_real_config_defaults_are_consistent(self):
        # The shipped defaults must leave room for a minimum answer.
        assert LLM_CONTEXT_WINDOW - LLM_CONTEXT_SAFETY_MARGIN >= LLM_MIN_OUTPUT_TOKENS


class TestPromptBudgetHardeningB42:
    def test_strict_ranking_prefix_with_heterogeneous_chunks(self):
        small_0 = {
            "chunk_id": "c0",
            "doc_id": "doc",
            "heading_path": "H0",
            "text": "a " * 20,
            "line_start": 1,
            "line_end": 2,
        }
        huge_1 = {
            "chunk_id": "c1",
            "doc_id": "doc",
            "heading_path": "H1",
            "text": "b " * 400,
            "line_start": 3,
            "line_end": 10,
        }
        small_2 = {
            "chunk_id": "c2",
            "doc_id": "doc",
            "heading_path": "H2",
            "text": "c " * 10,
            "line_start": 11,
            "line_end": 12,
        }
        small_3 = {
            "chunk_id": "c3",
            "doc_id": "doc",
            "heading_path": "H3",
            "text": "d " * 10,
            "line_start": 13,
            "line_end": 14,
        }
        chunks = [small_0, huge_1, small_2, small_3]
        plan = build_prompt_plan(
            "question",
            chunks,
            system_prompt="sys",
            window=500,
            max_output_tokens=100,
            safety_margin=50,
            min_output_tokens=32,
            token_counter=_counter,
        )
        assert plan.used_chunks == [small_0]
        assert plan.dropped_chunks == [huge_1, small_2, small_3]

    def test_reserves_desired_output_before_packing_chunks(self):
        chunks = [_chunk(i, words=30) for i in range(20)]
        plan = build_prompt_plan(
            "question",
            chunks,
            system_prompt="sys",
            window=1000,
            max_output_tokens=400,
            safety_margin=50,
            min_output_tokens=50,
            token_counter=_counter,
        )
        assert plan.output_tokens >= 400
        assert plan.prompt_tokens + plan.output_tokens + 50 <= 1000

    def test_desired_output_falls_back_to_min_output_when_base_is_large(self):
        base_question = "word " * 80  # ~100 tokens with _counter
        plan = build_prompt_plan(
            base_question,
            [_chunk(0, words=5)],
            system_prompt="sys",
            window=500,
            max_output_tokens=400,
            safety_margin=50,
            min_output_tokens=50,
            token_counter=_counter,
        )
        assert plan.output_tokens >= 50
        assert plan.prompt_tokens + plan.output_tokens + 50 <= 500

    def test_user_prompt_template_override(self):
        chunk = _chunk(0, words=5)
        custom_template = "CUSTOM_CTX:\n{context}\nCUSTOM_Q:\n{question}"
        plan = build_prompt_plan(
            "What is SDMX?",
            [chunk],
            system_prompt="sys",
            user_prompt_template=custom_template,
            window=2048,
            max_output_tokens=128,
            safety_margin=64,
            min_output_tokens=32,
            token_counter=_counter,
        )
        assert plan.user.startswith("CUSTOM_CTX:\n")
        assert "CUSTOM_Q:\nWhat is SDMX?" in plan.user
        assert "palabra" in plan.user

    def test_config_env_overrides_and_defaults(self, monkeypatch):
        import importlib

        import rag_lab.config as cfg

        try:
            for key in ("LLM_MAX_TOKENS", "LLM_THINKING_TOKEN_MULTIPLIER", "PROMPT_STRATEGY"):
                monkeypatch.delenv(key, raising=False)
            importlib.reload(cfg)
            assert cfg.LLM_MAX_TOKENS == 2048
            assert cfg.LLM_THINKING_TOKEN_MULTIPLIER == 4
            assert cfg.PROMPT_STRATEGY == "baseline"

            monkeypatch.setenv("LLM_MAX_TOKENS", "1024")
            monkeypatch.setenv("LLM_THINKING_TOKEN_MULTIPLIER", "2")
            monkeypatch.setenv("PROMPT_STRATEGY", "e8")
            importlib.reload(cfg)
            assert cfg.LLM_MAX_TOKENS == 1024
            assert cfg.LLM_THINKING_TOKEN_MULTIPLIER == 2
            assert cfg.PROMPT_STRATEGY == "e8"
        finally:
            monkeypatch.undo()
            importlib.reload(cfg)
