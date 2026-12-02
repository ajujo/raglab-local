"""Pure prompt profiles for the E8 (query-type directives) and E9 (few-shot) experiments.

The module is intentionally free of I/O and of CLI/UI dependencies: it only
classifies a question deterministically and returns the prompt pair to use.
``baseline`` returns :data:`rag_lab.config.SYSTEM_PROMPT` and
:data:`rag_lab.config.USER_PROMPT_TEMPLATE` untouched (same objects), so the
default behaviour cannot drift from the current pipeline.

Classification precedence, from strongest to weakest signal:

1. ``COMPARISON`` — explicit difference/versus markers.
2. ``PROCEDURAL`` — explicit how-to markers, because "how do I define X?"
   asks for steps rather than for a definition.
3. ``DEFINITION`` — "what is" / "qué es" / "define" markers.
4. ``GENERAL`` — everything else.

Both English and Spanish markers are checked; matching is case-insensitive.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Literal

from rag_lab import config

CITATION_FORMAT = "[[N] Fuente: <doc_id> | Sección: <heading_path> | Líneas: <line_start>-<line_end>]"
ABSTENTION_PHRASE = "No encuentro esta información en los documentos proporcionados."


class QueryType(str, Enum):
    """Question shape that drives the E8 structural directives."""

    DEFINITION = "definition"
    COMPARISON = "comparison"
    PROCEDURAL = "procedural"
    GENERAL = "general"


PromptStrategy = Literal["baseline", "e8", "e9", "e8+e9"]

_VALID_STRATEGIES: tuple[str, ...] = ("baseline", "e8", "e9", "e8+e9")


@dataclass(frozen=True)
class PromptSpec:
    """Prompt pair to send to the LLM plus the classification metadata."""

    system_prompt: str
    user_prompt_template: str
    query_type: QueryType
    strategy: PromptStrategy


_COMPARISON_PATTERNS = re.compile(
    r"\bdiferenc|\bversus\b|\bvs\.?\b|\bcompar|\bfrente a\b|\bdifference|\bcompare\b|\bcomparison\b"
)
_PROCEDURAL_PATTERNS = re.compile(
    r"\bcómo\b|\bcomo se\b|\bcomo puedo\b|\bcomo hacer\b|\bpasos\b|\bprocedimiento\b"
    r"|\bproceso de\b|\bhow to\b|\bhow do\b|\bhow can\b|\bsteps\b|\bprocedure\b"
)
_DEFINITION_PATTERNS = re.compile(
    r"\bqué es\b|\bque es\b|\bqué son\b|\bque son\b|\bdefinici|\bdefine\b"
    r"|\bdefinition\b|\bsignifica\b|\bwhat is\b|\bwhat are\b|\bmeaning of\b"
)


def classify_query(question: str) -> QueryType:
    """Classify ``question`` with compiled regexes, without LLM or network.

    Rules are the documented precedence above: comparison, procedural,
    definition, general. An empty or unknown question falls back to
    ``QueryType.GENERAL``.
    """
    text = (question or "").casefold()
    if _COMPARISON_PATTERNS.search(text):
        return QueryType.COMPARISON
    if _PROCEDURAL_PATTERNS.search(text):
        return QueryType.PROCEDURAL
    if _DEFINITION_PATTERNS.search(text):
        return QueryType.DEFINITION
    return QueryType.GENERAL


_E8_HEADER = (
    "## DIRECTIVAS E8 — COBERTURA COMPLETA\n"
    "Cubre todas las facetas que aparezcan en los fragmentos antes de concluir. "
    "No recortes ni resumas en exceso: la brevedad nunca justifica omitir información respaldada."
)

_E8_TYPE_DIRECTIVES: dict[QueryType, str] = {
    QueryType.DEFINITION: (
        "- Empieza con la definición directa en una oración.\n"
        "- Después cubre alcance, características, componentes y límites que aparezcan en los fragmentos.\n"
        "- No omitas ninguna faceta presente por ahorrar espacio."
    ),
    QueryType.COMPARISON: (
        "- Describe por separado cada elemento comparado, con sus rasgos respaldados.\n"
        "- Expón después diferencias y similitudes de forma explícita.\n"
        "- Usa una lista o tabla solo si el contenido lo justifica; no descartes facetas por brevedad."
    ),
    QueryType.PROCEDURAL: (
        "- Presenta los pasos en el orden en que aparecen en los fragmentos.\n"
        "- Incluye requisitos, condiciones y excepciones de cada paso.\n"
        "- No agrupes ni elimines pasos: la cobertura manda sobre la concisión."
    ),
    QueryType.GENERAL: (
        "- Recorre todas las facetas relevantes de los fragmentos antes de concluir.\n"
        "- Mantén cada afirmación respaldada y no recortes información por brevedad."
    ),
}

_FORMAT_FOOTER = (
    "## FORMATO OBLIGATORIO\n"
    "Cita cada afirmación factual al final de la oración con el formato EXACTO:\n"
    f"{CITATION_FORMAT}\n"
    "Si la información no está en los fragmentos, responde exactamente: "
    f'"{ABSTENTION_PHRASE}"'
)

E9_FEW_SHOT_EXAMPLES: tuple[str, ...] = (
    (
        "Pregunta: ¿Cuántas plantas de tomate caben en el invernadero?\n"
        "Respuesta: El invernadero admite hasta doce plantas de tomate. "
        "[[1] Fuente: Manual_Invernadero | Sección: Capacidad | Líneas: 10-14]"
    ),
    (f"Pregunta: ¿Qué precio tiene el abono?\nRespuesta: {ABSTENTION_PHRASE}"),
)

_E9_BLOCK = (
    "## EJEMPLOS DE ESTILO (E9)\n"
    "Los ejemplos son de un dominio sintético y solo ilustran el estilo de respuesta; "
    "no forman parte de la consulta ni de los fragmentos.\n\n"
    + "\n\n".join(E9_FEW_SHOT_EXAMPLES)
    + "\n\n"
    + _FORMAT_FOOTER
)


def _e8_block(query_type: QueryType) -> str:
    return f"{_E8_HEADER}\n{_E8_TYPE_DIRECTIVES[query_type]}\n\n{_FORMAT_FOOTER}"


def resolve_prompt_spec(question: str, strategy: PromptStrategy = "baseline") -> PromptSpec:
    """Return the prompt pair for ``strategy`` and the question type it targets.

    ``baseline`` returns the live ``config`` strings unchanged. ``e8`` appends
    the type-specific structural directives, ``e9`` appends the few-shot
    examples and ``e8+e9`` appends both. Every generated prompt keeps the exact
    citation format and the literal abstention sentence.
    """
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(f"Unknown prompt strategy: {strategy!r}")
    query_type = classify_query(question)
    if strategy == "baseline":
        return PromptSpec(
            system_prompt=config.SYSTEM_PROMPT,
            user_prompt_template=config.USER_PROMPT_TEMPLATE,
            query_type=query_type,
            strategy="baseline",
        )

    blocks: list[str] = []
    if strategy in ("e8", "e8+e9"):
        blocks.append(_e8_block(query_type))
    if strategy in ("e9", "e8+e9"):
        blocks.append(_E9_BLOCK)
    system_prompt = config.SYSTEM_PROMPT + "\n\n" + "\n\n".join(blocks)
    return PromptSpec(
        system_prompt=system_prompt,
        user_prompt_template=config.USER_PROMPT_TEMPLATE,
        query_type=query_type,
        strategy=strategy,
    )
