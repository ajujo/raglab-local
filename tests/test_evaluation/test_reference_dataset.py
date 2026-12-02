"""Offline validation tests for reference annotations in benchmark_queries.yaml."""

from __future__ import annotations

import re

import yaml

from rag_lab.evaluation.config import get_benchmark_queries_path
from rag_lab.evaluation.dataset import load_eval_samples
from rag_lab.evaluation.ragas_applicability import ApplicabilityEntry, load_applicability_map
from rag_lab.evaluation.reference_eval import load_reference_map, validate_reference_annotations

DEFINITION_IDS: frozenset[str] = frozenset({"q001", "q003", "q005", "q011", "q018", "q027", "q037", "q069"})
PROCEDURE_SPEC_IDS: frozenset[str] = frozenset({"q004", "q009", "q014", "q022", "q028", "q040", "q055", "q067", "q070"})
COMPARISON_TAXONOMY_IDS: frozenset[str] = frozenset({"q008", "q012", "q015", "q031", "q063", "q068", "q071"})
EXPECTED_REFERENCE_IDS: frozenset[str] = DEFINITION_IDS | PROCEDURE_SPEC_IDS | COMPARISON_TAXONOMY_IDS
EXPECTED_ES_IDS: frozenset[str] = frozenset({"q027", "q028", "q068", "q069", "q070"})

_INLINE_CITATION_RE = re.compile(r"\[\[|\[\d+\]")


def _load_queries() -> list[dict]:
    path = get_benchmark_queries_path()
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return list(data["queries"])


def test_validate_reference_annotations_passes_on_live_dataset() -> None:
    errors = validate_reference_annotations(get_benchmark_queries_path())
    assert errors == []


def test_reference_dataset_has_exact_24_official_applicable_queries() -> None:
    path = get_benchmark_queries_path()
    queries = _load_queries()
    by_id = {q["id"]: q for q in queries}
    ref_map = load_reference_map(path)
    amap = load_applicability_map(path)

    assert len(EXPECTED_REFERENCE_IDS) == 24
    assert set(ref_map) == EXPECTED_REFERENCE_IDS

    for qid in EXPECTED_REFERENCE_IDS:
        entry = by_id[qid]
        assert entry.get("suite") == "official"
        assert entry.get("validated") is True
        app_entry = amap.get(qid, ApplicabilityEntry(True, "normal_in_corpus"))
        assert app_entry.applicable is True

    for entry in queries:
        if entry.get("suite") in ("negative", "candidate"):
            assert not entry.get("expected_answer")
            assert not entry.get("expected_answer_sources")


def test_reference_dataset_language_and_answer_quality() -> None:
    queries = _load_queries()
    annotated = [q for q in queries if q["id"] in EXPECTED_REFERENCE_IDS]

    es_ids = {q["id"] for q in annotated if q.get("language") == "es"}
    en_ids = {q["id"] for q in annotated if q.get("language") == "en"}
    assert es_ids == EXPECTED_ES_IDS
    assert len(es_ids) == 5
    assert len(en_ids) == 19

    for entry in annotated:
        answer = entry["expected_answer"]
        assert isinstance(answer, str)
        assert answer == answer.strip()
        assert len(answer) >= 100
        assert not _INLINE_CITATION_RE.search(answer), f"Query {entry['id']} contains inline citation markup"


def test_reference_dataset_sources_match_doc_relevance() -> None:
    queries = _load_queries()
    annotated = [q for q in queries if q["id"] in EXPECTED_REFERENCE_IDS]

    for entry in annotated:
        qid = entry["id"]
        doc_relevance = entry.get("doc_relevance") or {}
        sources = entry.get("expected_answer_sources")
        assert isinstance(sources, list) and len(sources) >= 1
        for src in sources:
            assert isinstance(src, dict)
            doc_id = src.get("doc_id")
            section = src.get("section")
            assert isinstance(doc_id, str) and doc_id.strip()
            assert isinstance(section, str) and section.strip()
            assert doc_id in doc_relevance, f"{qid}: {doc_id} missing from doc_relevance"
            assert doc_relevance[doc_id] > 0, f"{qid}: {doc_id} has non-positive doc_relevance"


def test_load_eval_samples_with_expected_answer_only_returns_24() -> None:
    samples = load_eval_samples(
        suite="official",
        validated_only=True,
        with_expected_answer_only=True,
    )
    assert len(samples) == 24
    assert {s.query_id for s in samples} == EXPECTED_REFERENCE_IDS
    for sample in samples:
        assert isinstance(sample.expected_answer, str)
        assert sample.expected_answer.strip()
