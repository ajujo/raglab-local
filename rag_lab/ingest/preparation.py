"""Prepare Markdown documents for ingestion without opening any stores."""

import logging
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from rag_lab import config
from rag_lab.chunking.splitter import chunk_document
from rag_lab.ingest.cleaner import clean_document
from rag_lab.ingest.frontmatter import extract_h1_title, parse_frontmatter
from rag_lab.ingest.manifest import compute_md5
from rag_lab.ingest.markdown_contract import validate_markdown

logger = logging.getLogger(__name__)


@dataclass
class PrepResult:
    """Result of validation, cleaning and chunking a single source."""

    source_path: Path
    doc_id: str
    content_hash: str
    chunk_dicts: list[dict[str, Any]] = field(default_factory=list)
    validation_summary: str = ""
    ok: bool = True
    error: str | None = None
    fm_title: str | None = None
    fm_domain: str | None = None
    fm_source_type: str | None = None
    fm_language: str | None = None
    fm_version: str | None = None
    fm_tags: list[str] = field(default_factory=list)
    fm_derived_tags: list[str] = field(default_factory=list)


def prepare_document(source_path: Path, strict: bool) -> PrepResult:
    """Validate, clean and chunk a source, returning any failure as a result."""
    doc_id = source_path.stem
    try:
        content_hash = compute_md5(source_path)
        report = validate_markdown(source_path)
        validation_summary = report.summary()

        if report.has_errors or (strict and report.has_warnings):
            return PrepResult(
                source_path=source_path,
                doc_id=doc_id,
                content_hash=content_hash,
                validation_summary=validation_summary,
                ok=False,
                error=f"validation failed: {validation_summary}",
            )

        raw_text = source_path.read_text(encoding="utf-8")
        fm = parse_frontmatter(raw_text)
        title = fm.title or extract_h1_title(raw_text)
        resolved_doc_id = (fm.doc_id or "").strip() or doc_id

        cleaned_path = clean_document(source_path)
        cleaned_text = cleaned_path.read_text(encoding="utf-8")
        chunks = chunk_document(
            cleaned_text,
            doc_id=resolved_doc_id,
            max_tokens=config.CHUNK_MAX_TOKENS,
            overlap=config.CHUNK_OVERLAP,
        )
        return PrepResult(
            source_path=source_path,
            doc_id=resolved_doc_id,
            content_hash=content_hash,
            chunk_dicts=[chunk.to_dict() for chunk in chunks],
            validation_summary=validation_summary,
            fm_title=title,
            fm_domain=fm.domain,
            fm_source_type=fm.source_type,
            fm_language=fm.language,
            fm_version=fm.version,
            fm_tags=fm.tags,
            fm_derived_tags=fm.derived_tags,
        )
    except Exception as exc:
        return PrepResult(source_path=source_path, doc_id=doc_id, content_hash="", ok=False, error=str(exc))


def prepare_documents_parallel(paths: Sequence[Path], strict: bool, workers: int = 1) -> dict[Path, PrepResult]:
    """Prepare sources by path, using worker threads only when requested."""
    if workers <= 1:
        return {path: prepare_document(path, strict) for path in paths}

    results: dict[Path, PrepResult] = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ingest-prep") as pool:
        futures = {pool.submit(prepare_document, path, strict): path for path in paths}
        for future in as_completed(futures):
            path = futures[future]
            try:
                results[path] = future.result()
            except Exception as exc:
                results[path] = PrepResult(
                    source_path=path, doc_id=path.stem, content_hash="", ok=False, error=str(exc)
                )
    return results


def collect_markdown_paths(doc_arg: str | Path | None) -> list[Path]:
    """Use configured sources, a directory's sorted Markdown paths or one explicit path."""
    if doc_arg is None:
        return list(config.SOURCES)
    path = Path(doc_arg)
    if not path.is_dir():
        return [path]
    paths = sorted(path.glob("*.md"))
    if not paths:
        logger.warning("No .md files found in %s", path)
    return paths


def attach_embedding_metadata(
    chunk_dicts: Sequence[dict[str, Any]],
    sparse_embeddings: Mapping[str, Mapping[int, float] | list[object]],
) -> None:
    """Attach sparse vectors and model metadata to chunk dictionaries in place."""
    for chunk in chunk_dicts:
        sparse = sparse_embeddings.get(chunk["chunk_id"])
        if sparse:
            if isinstance(sparse, list):
                raise TypeError("Sparse embeddings must map token IDs to weights")
            chunk["sparse_tokens"] = np.array(list(sparse.keys()), dtype=np.int32).tobytes()
            chunk["sparse_weights"] = np.array(list(sparse.values()), dtype=np.float32).tobytes()
        else:
            chunk["sparse_tokens"] = None
            chunk["sparse_weights"] = None
        chunk["embedding_model_name"] = config.EMBEDDING_MODEL
        chunk["embedding_model_version"] = config.EMBEDDING_MODEL_VERSION
        chunk["embedding_dim"] = config.EMBEDDING_DIM
        chunk["sparse_format_version"] = config.SPARSE_FORMAT_VERSION
