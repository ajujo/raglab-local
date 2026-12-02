"""Offline tests for the pure prompt profiles (E8 + E9)."""

import re
import time
from pathlib import Path

import pytest

from rag_lab import config
from rag_lab.generation import prompt_profiles
from rag_lab.generation.prompt_profiles import (
    ABSTENTION_PHRASE,
    CITATION_FORMAT,
    E9_FEW_SHOT_EXAMPLES,
    PromptSpec,
    QueryType,
    classify_query,
    resolve_prompt_spec,
)


class TestClassifyQuery:
    @pytest.mark.parametrize(
        "question,expected",
        [
            ("¿Qué es una red neuronal?", QueryType.DEFINITION),
            ("What is a transformer model?", QueryType.DEFINITION),
            ("Define entropy in information theory.", QueryType.DEFINITION),
            ("¿Cuál es la diferencia entre HTTP y HTTPS?", QueryType.COMPARISON),
            ("What is the difference between TCP and UDP?", QueryType.COMPARISON),
            ("Compara el plan A con el plan B.", QueryType.COMPARISON),
            ("¿Cómo instalo el paquete?", QueryType.PROCEDURAL),
            ("¿Cuáles son los pasos para exportar el informe?", QueryType.PROCEDURAL),
            ("How do I install the package?", QueryType.PROCEDURAL),
            ("Resume los puntos clave del informe.", QueryType.GENERAL),
            ("Summarize the key points of the report.", QueryType.GENERAL),
            ("", QueryType.GENERAL),
        ],
    )
    def test_classifies_bilingual_examples(self, question, expected):
        assert classify_query(question) is expected

    def test_is_case_and_accent_tolerant(self):
        assert classify_query("¿QUE ES UN PROTOCOLO?") is QueryType.DEFINITION
        assert classify_query("¿Como se configura el servidor?") is QueryType.PROCEDURAL
        assert classify_query("HOW TO EXPORT A REPORT") is QueryType.PROCEDURAL

    def test_is_deterministic_and_fast(self):
        questions = [
            "¿Qué es una red neuronal?",
            "What is the difference between TCP and UDP?",
            "¿Cómo instalo el paquete?",
            "Resume los puntos clave del informe.",
        ]
        first = [classify_query(q) for q in questions]
        for _ in range(200):
            assert [classify_query(q) for q in questions] == first

        start = time.perf_counter()
        for _ in range(2000):
            classify_query("¿Cuál es la diferencia entre A y B?")
        average = (time.perf_counter() - start) / 2000
        assert average < 0.001


class TestResolvePromptSpec:
    def test_baseline_is_bit_identical_to_config(self):
        spec = resolve_prompt_spec("¿Qué es una red neuronal?", "baseline")
        assert spec.system_prompt is config.SYSTEM_PROMPT
        assert spec.user_prompt_template is config.USER_PROMPT_TEMPLATE
        assert spec.system_prompt.encode("utf-8") == config.SYSTEM_PROMPT.encode("utf-8")
        assert spec.user_prompt_template.encode("utf-8") == config.USER_PROMPT_TEMPLATE.encode("utf-8")

    @pytest.mark.parametrize("strategy", ["e8", "e9", "e8+e9"])
    def test_generated_prompts_keep_citation_and_abstention(self, strategy):
        spec = resolve_prompt_spec("¿Qué es una red neuronal?", strategy)
        assert CITATION_FORMAT in spec.system_prompt
        assert ABSTENTION_PHRASE in spec.system_prompt
        assert spec.user_prompt_template is config.USER_PROMPT_TEMPLATE

    def test_e8_directives_depend_on_query_type(self):
        definition = resolve_prompt_spec("¿Qué es una red neuronal?", "e8")
        comparison = resolve_prompt_spec("¿Diferencia entre HTTP y HTTPS?", "e8")
        procedural = resolve_prompt_spec("¿Cómo instalo el paquete?", "e8")
        assert definition.query_type is QueryType.DEFINITION
        assert comparison.query_type is QueryType.COMPARISON
        assert procedural.query_type is QueryType.PROCEDURAL
        assert len({definition.system_prompt, comparison.system_prompt, procedural.system_prompt}) == 3
        assert "definición directa" in definition.system_prompt
        assert "diferencias y similitudes" in comparison.system_prompt
        assert "pasos" in procedural.system_prompt

    def test_e8_plus_e9_combines_both_blocks(self):
        spec = resolve_prompt_spec("¿Cómo instalo el paquete?", "e8+e9")
        assert "DIRECTIVAS E8" in spec.system_prompt
        assert "EJEMPLOS DE ESTILO (E9)" in spec.system_prompt
        assert spec.system_prompt.startswith(config.SYSTEM_PROMPT)

    def test_spec_metadata(self):
        spec = resolve_prompt_spec("What is a transformer model?", "e8+e9")
        assert isinstance(spec, PromptSpec)
        assert spec.query_type is QueryType.DEFINITION
        assert spec.strategy == "e8+e9"

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="Unknown prompt strategy"):
            resolve_prompt_spec("¿Qué es X?", "e10")


class TestFewShotExamples:
    def test_uses_one_or_two_examples(self):
        assert 1 <= len(E9_FEW_SHOT_EXAMPLES) <= 2

    def test_has_no_benchmark_terms(self):
        joined = "\n".join(E9_FEW_SHOT_EXAMPLES).casefold()
        for term in ("sdmx", "dataflow", "key family", "sdmx_glossary", "sdmx_guide"):
            assert term not in joined

    def test_uses_exact_citation_format_and_abstention(self):
        joined = "\n".join(E9_FEW_SHOT_EXAMPLES)
        assert re.search(r"\[\[\d+\] Fuente: [^|\n]+ \| Sección: [^|\n]+ \| Líneas: \d+-\d+\]", joined)
        assert ABSTENTION_PHRASE in joined


class TestModulePurity:
    def test_does_not_import_cli_or_ui_libraries(self):
        source = Path(prompt_profiles.__file__).read_text(encoding="utf-8")
        imports = "\n".join(
            line.strip() for line in source.splitlines() if line.startswith(("import ", "from "))
        ).lower()
        assert "typer" not in imports
        assert "rich" not in imports
