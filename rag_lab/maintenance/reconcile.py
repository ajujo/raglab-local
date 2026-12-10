"""Reconcile: cross-store consistency check (DocStore vs ChromaDB).

Checks that every chunk_id in DocStore exists in ChromaDB and vice-versa.
Also reports sparse BLOB coverage, model-version / dimension mismatches, and
FTS5 duplicate rows (chunk_ids appearing more than once in chunks_fts).

Modes:
    python -m rag_lab.maintenance.reconcile                # report + exit code
    python -m rag_lab.maintenance.reconcile --check        # explicit CI mode (same behaviour)
    python -m rag_lab.maintenance.reconcile --repair       # remove orphaned IDs from ChromaDB
    python -m rag_lab.maintenance.reconcile --fix          # alias for --repair (backward compat)
    python -m rag_lab.maintenance.reconcile --repair-fts       # remove FTS5 duplicate rows
    python -m rag_lab.maintenance.reconcile --repair-metadata  # back-fill NULL model metadata
    python -m rag_lab.maintenance.reconcile --report-json out.json

Exit codes:
    0 = all consistent
    1 = issues detected (orphans, mismatches, duplicates, FTS5 duplicates, etc.)
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Union

from rag_lab.logging_config import setup_logging
from rag_lab.storage.docstore import DocStore
from rag_lab.storage.vector_store import VectorStore

logger = logging.getLogger("rag_lab")


def reconcile(
    fix: bool = False,
    repair: bool = False,
    repair_fts: bool = False,
    repair_metadata: bool = False,
    quiet: bool = False,
) -> dict:
    """Check consistency between DocStore, ChromaDB, FTS5, and sparse BLOBs.

    Args:
        fix:              Backward-compat alias for repair.
        repair:           If True, remove orphaned entries from ChromaDB.
        repair_fts:       If True, remove duplicate rows from chunks_fts.
        repair_metadata:  If True, back-fill NULL embedding_model_name /
                          embedding_model_version for chunks that have a
                          matching embedding_dim and sparse_tokens (safe to
                          do without re-embedding; only affects pre-v2
                          ingested chunks).
        quiet:            If True, suppress all stdout output.

    Returns:
        Extended dict with counts, orphan lists, mismatch lists, and
        fts_duplicate_chunk_ids (list of chunk_ids with > 1 FTS5 row).
    """
    from rag_lab.config import (
        EMBEDDING_DIM,
        EMBEDDING_MODEL_VERSION,
        SPARSE_FORMAT_VERSION,
    )

    do_repair = fix or repair

    ds = DocStore()
    vector_store = VectorStore()
    try:
        ds.initialize()
        conn = ds._conn
        assert conn is not None

        vector_store.initialize()
        collection = vector_store._collection

        # --- DocStore IDs (source of truth) ---
        docstore_ids = set(row[0] for row in conn.execute("SELECT chunk_id FROM chunks").fetchall())

        # --- ChromaDB IDs ---
        try:
            if collection is None:
                raise RuntimeError("VectorStore collection is unavailable")
            chroma_result = collection.get(include=[])
            chroma_ids = set(chroma_result["ids"])
        except Exception as e:
            logger.error(f"Failed to read ChromaDB: {e}")
            chroma_ids = set()

        # --- FTS5 coverage ---
        try:
            fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        except Exception:
            fts_count = 0

        # --- FTS5 duplicate chunk_ids (INSERT OR REPLACE bug — fixed in v1.16.1) ---
        try:
            fts_dup_rows = conn.execute(
                "SELECT chunk_id FROM chunks_fts GROUP BY chunk_id HAVING COUNT(*) > 1"
            ).fetchall()
            fts_duplicate_chunk_ids = [r[0] for r in fts_dup_rows]
        except Exception:
            fts_duplicate_chunk_ids = []

        # --- Chunks with missing embedding model metadata (pre-v2 ingest) ---
        try:
            missing_meta_count = conn.execute(
                "SELECT COUNT(*) FROM chunks "
                "WHERE (embedding_model_name IS NULL OR embedding_model_name = '') "
                "AND sparse_tokens IS NOT NULL"
            ).fetchone()[0]
        except Exception:
            missing_meta_count = 0

        # --- Sparse BLOB coverage ---
        try:
            sparse_count = conn.execute("SELECT COUNT(*) FROM chunks WHERE sparse_tokens IS NOT NULL").fetchone()[0]
        except Exception:
            sparse_count = 0

        # --- Duplicate chunk_ids (PK constraint should prevent these; belt-and-suspenders) ---
        try:
            dupe_rows = conn.execute("SELECT chunk_id FROM chunks GROUP BY chunk_id HAVING COUNT(*) > 1").fetchall()
            duplicate_chunk_ids = [r[0] for r in dupe_rows]
        except Exception:
            duplicate_chunk_ids = []

        # --- Model version mismatches ---
        try:
            rows = conn.execute(
                "SELECT chunk_id, embedding_model_version FROM chunks "
                "WHERE embedding_model_version IS NOT NULL AND embedding_model_version != '' "
                "AND embedding_model_version != ?",
                (EMBEDDING_MODEL_VERSION,),
            ).fetchall()
            model_version_mismatches = [
                {"chunk_id": r[0], "stored_version": r[1], "config_version": EMBEDDING_MODEL_VERSION} for r in rows
            ]
        except Exception:
            model_version_mismatches = []

        # --- Embedding dim mismatches ---
        try:
            rows = conn.execute(
                "SELECT chunk_id, embedding_dim FROM chunks "
                "WHERE embedding_dim IS NOT NULL AND embedding_dim != 0 "
                "AND embedding_dim != ?",
                (EMBEDDING_DIM,),
            ).fetchall()
            embedding_dim_mismatches = [
                {"chunk_id": r[0], "stored_dim": r[1], "config_dim": EMBEDDING_DIM} for r in rows
            ]
        except Exception:
            embedding_dim_mismatches = []

        # --- Sparse format version mismatches ---
        try:
            rows = conn.execute(
                "SELECT chunk_id, sparse_format_version FROM chunks "
                "WHERE sparse_format_version IS NOT NULL AND sparse_format_version != 0 "
                "AND sparse_format_version != ?",
                (SPARSE_FORMAT_VERSION,),
            ).fetchall()
            sparse_format_version_mismatches = [
                {"chunk_id": r[0], "stored_version": r[1], "config_version": SPARSE_FORMAT_VERSION} for r in rows
            ]
        except Exception:
            sparse_format_version_mismatches = []

        in_chroma_not_docstore = chroma_ids - docstore_ids
        in_docstore_not_chroma = docstore_ids - chroma_ids

        # --- v3 metadata checks (documents / tags / document_tags) ---
        # Documents with no chunks (orphaned document rows)
        try:
            rows = conn.execute(
                "SELECT doc_id FROM documents WHERE doc_id NOT IN (SELECT DISTINCT doc_id FROM chunks)"
            ).fetchall()
            orphaned_documents = [r[0] for r in rows]
        except Exception:
            orphaned_documents = []

        # Chunks whose doc_id has no matching documents row (only matters if migration ran)
        try:
            rows = conn.execute(
                "SELECT DISTINCT doc_id FROM chunks WHERE doc_id NOT IN (SELECT doc_id FROM documents)"
            ).fetchall()
            chunks_without_document = [r[0] for r in rows]
        except Exception:
            chunks_without_document = []

        # document_tags pointing to a doc_id not in documents
        try:
            rows = conn.execute(
                "SELECT DISTINCT doc_id FROM document_tags WHERE doc_id NOT IN (SELECT doc_id FROM documents)"
            ).fetchall()
            orphaned_document_tags = [r[0] for r in rows]
        except Exception:
            orphaned_document_tags = []

        # --- v1.19 frontmatter tag consistency ---
        # Documents with domain/source_type/language/version fields but missing the
        # corresponding derived tag (e.g., domain="sdmx" but no "domain:sdmx" tag).
        docs_missing_derived_tags: list = []
        try:
            _prefixes = {
                "domain": "domain:",
                "source_type": "source_type:",
                "language": "lang:",
                "version": "version:",
            }
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()}
            if all(col in existing_cols for col in _prefixes):
                rows = conn.execute("SELECT doc_id, domain, source_type, language, version FROM documents").fetchall()
                for row in rows:
                    _doc_id, _domain, _source_type, _lang, _ver = row
                    _existing_tags = {
                        r[0]
                        for r in conn.execute(
                            """
                            SELECT t.name FROM tags t
                            JOIN document_tags dt ON t.tag_id = dt.tag_id
                            WHERE dt.doc_id = ?
                            """,
                            (_doc_id,),
                        ).fetchall()
                    }
                    _missing = []
                    if _domain and f"domain:{_domain.strip().lower()}" not in _existing_tags:
                        _missing.append(f"domain:{_domain.strip().lower()}")
                    if _source_type and f"source_type:{_source_type.strip().lower()}" not in _existing_tags:
                        _missing.append(f"source_type:{_source_type.strip().lower()}")
                    if _lang and f"lang:{_lang.strip().lower()}" not in _existing_tags:
                        _missing.append(f"lang:{_lang.strip().lower()}")
                    if _ver and f"version:{str(_ver).strip()}" not in _existing_tags:
                        _missing.append(f"version:{str(_ver).strip()}")
                    if _missing:
                        docs_missing_derived_tags.append({"doc_id": _doc_id, "missing_tags": _missing})
        except Exception:
            docs_missing_derived_tags = []

        # --- v4 ingest transaction checks ---
        # Stale IN_PROGRESS runs (started > 30 min ago — likely crashed)
        try:
            rows = conn.execute(
                "SELECT run_id, doc_id, started_at FROM ingest_runs "
                "WHERE status = 'IN_PROGRESS' "
                "AND started_at < datetime('now', '-30 minutes')"
            ).fetchall()
            stale_ingest_runs = [{"run_id": r[0], "doc_id": r[1], "started_at": r[2]} for r in rows]
        except Exception:
            stale_ingest_runs = []

        # FAILED runs not yet rolled back
        try:
            rows = conn.execute(
                "SELECT run_id, doc_id, started_at, error_message FROM ingest_runs WHERE status = 'FAILED'"
            ).fetchall()
            failed_ingest_runs = [
                {"run_id": r[0], "doc_id": r[1], "started_at": r[2], "error_message": r[3]} for r in rows
            ]
        except Exception:
            failed_ingest_runs = []

        result = {
            "docstore_count": len(docstore_ids),
            "chroma_count": len(chroma_ids),
            "fts_count": fts_count,
            "fts_duplicate_chunk_ids": fts_duplicate_chunk_ids,
            "sparse_blob_count": sparse_count,
            "chroma_orphans": sorted(in_chroma_not_docstore),
            "missing_from_chroma": sorted(in_docstore_not_chroma),
            "duplicate_chunk_ids": duplicate_chunk_ids,
            "model_version_mismatches": model_version_mismatches,
            "embedding_dim_mismatches": embedding_dim_mismatches,
            "sparse_format_version_mismatches": sparse_format_version_mismatches,
            "orphaned_documents": orphaned_documents,
            "chunks_without_document": chunks_without_document,
            "orphaned_document_tags": orphaned_document_tags,
            "docs_missing_derived_tags": docs_missing_derived_tags,
            "stale_ingest_runs": stale_ingest_runs,
            "failed_ingest_runs": failed_ingest_runs,
            "missing_model_metadata_count": missing_meta_count,
            "repaired": False,
            "fts_repaired": False,
            "metadata_repaired": False,
        }

        if not quiet:
            _print_report(result, len(docstore_ids))

        if do_repair and in_chroma_not_docstore:
            assert collection is not None
            ids_to_delete = list(in_chroma_not_docstore)
            collection.delete(ids=ids_to_delete)
            result["repaired"] = True
            if not quiet:
                print(f"  ✓ Removed {len(ids_to_delete)} orphaned IDs from ChromaDB")
                sep = "─" * 50
                print(f"{sep}\n")

        if repair_fts and fts_duplicate_chunk_ids:
            # Rebuild chunks_fts for affected doc_ids: delete all rows for those
            # chunk_ids, then re-insert exactly once from the chunks table.
            affected = fts_duplicate_chunk_ids
            placeholders = ", ".join("?" * len(affected))
            # Collect (chunk_id, doc_id, text) from the canonical chunks table
            rows = conn.execute(
                f"SELECT chunk_id, doc_id, text FROM chunks WHERE chunk_id IN ({placeholders})",
                affected,
            ).fetchall()
            conn.execute(f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})", affected)
            for row in rows:
                conn.execute("INSERT INTO chunks_fts(chunk_id, doc_id, text) VALUES (?, ?, ?)", row)
            conn.commit()
            result["fts_repaired"] = True
            result["fts_duplicate_chunk_ids"] = []
            result["fts_count"] = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
            if not quiet:
                sep = "─" * 50
                print(f"  ✓ Removed {len(affected)} FTS5 duplicate chunk_id(s)")
                print(f"{sep}\n")

        if repair_metadata and missing_meta_count > 0:
            from rag_lab.config import EMBEDDING_MODEL as _EMBEDDING_MODEL

            # Back-fill embedding_model_name / embedding_model_version for chunks that
            # have a valid embedding_dim and sparse_tokens but no model metadata.
            # Safe without re-embedding: pre-v2 chunks were fully processed with the
            # current model; only the metadata columns were never recorded.
            conn.execute(
                "UPDATE chunks "
                "SET embedding_model_name = ?, embedding_model_version = ? "
                "WHERE (embedding_model_name IS NULL OR embedding_model_name = '') "
                "AND embedding_dim = ? "
                "AND sparse_tokens IS NOT NULL",
                (_EMBEDDING_MODEL, EMBEDDING_MODEL_VERSION, EMBEDDING_DIM),
            )
            conn.commit()
            result["metadata_repaired"] = True
            result["missing_model_metadata_count"] = 0
            if not quiet:
                sep = "─" * 50
                print(f"  ✓ Back-filled model metadata for {missing_meta_count} chunk(s)")
                print(f"{sep}\n")

        return result
    finally:
        for store in (vector_store, ds):
            close_fn = getattr(store, "close", None)
            if callable(close_fn):
                close_fn()


def _print_report(result: dict, docstore_count: int) -> None:
    """Render the reconcile report to stdout."""
    sep = "─" * 50
    print(f"\n{sep}")
    print("Reconcile Report")
    print(sep)
    print(f"  DocStore (SQLite):  {result['docstore_count']:6d} chunks")
    print(f"  ChromaDB:           {result['chroma_count']:6d} chunks")
    print(f"  FTS5 index:         {result['fts_count']:6d} chunks")
    sparse = result["sparse_blob_count"]
    pct = 100 * sparse // max(docstore_count, 1)
    print(f"  Sparse BLOBs:       {sparse:6d} chunks  ({pct}% coverage)")
    print()

    has_core_issues = bool(result["chroma_orphans"] or result["missing_from_chroma"])

    if not has_core_issues:
        print("  ✓ DocStore and ChromaDB are consistent.")
    else:
        if result["chroma_orphans"]:
            print(f"  ⚠ ChromaDB has {len(result['chroma_orphans'])} orphaned IDs (not in DocStore)")
        if result["missing_from_chroma"]:
            print(f"  ⚠ DocStore has {len(result['missing_from_chroma'])} IDs missing from ChromaDB")

    if result["duplicate_chunk_ids"]:
        print(f"  ⚠ {len(result['duplicate_chunk_ids'])} duplicate chunk_ids in DocStore")

    if result.get("fts_duplicate_chunk_ids"):
        n = len(result["fts_duplicate_chunk_ids"])
        print(f"  ⚠ {n} FTS5 duplicate chunk_id(s) — run: python -m rag_lab.maintenance.reconcile --repair-fts")

    if result.get("missing_model_metadata_count", 0) > 0:
        n = result["missing_model_metadata_count"]
        print(f"  ℹ {n} chunks with no model metadata (pre-v2 ingest) — run: rag-lab reconcile --repair-metadata")

    if result["model_version_mismatches"]:
        print(f"  ⚠ {len(result['model_version_mismatches'])} chunks with stale embedding_model_version")

    if result["embedding_dim_mismatches"]:
        print(f"  ⚠ {len(result['embedding_dim_mismatches'])} chunks with mismatched embedding_dim")

    if result["sparse_format_version_mismatches"]:
        print(f"  ⚠ {len(result['sparse_format_version_mismatches'])} chunks with stale sparse_format_version")

    if result.get("orphaned_documents"):
        print(f"  ⚠ {len(result['orphaned_documents'])} documents with no chunks")
    if result.get("chunks_without_document"):
        print(
            f"  ℹ {len(result['chunks_without_document'])} doc_ids in chunks missing from documents table"
            " — run: python -m rag_lab.maintenance.migrate_to_v3"
        )
    if result.get("orphaned_document_tags"):
        print(f"  ⚠ {len(result['orphaned_document_tags'])} document_tags pointing to non-existent documents")
    if result.get("docs_missing_derived_tags"):
        n = len(result["docs_missing_derived_tags"])
        print(f"  ℹ {n} document(s) have classification fields but missing derived tags")
        for entry in result["docs_missing_derived_tags"][:5]:
            print(f"    {entry['doc_id']}: missing {entry['missing_tags']}")
        if n > 5:
            print(f"    … and {n - 5} more")

    if result.get("stale_ingest_runs"):
        n = len(result["stale_ingest_runs"])
        ids = ", ".join(r["run_id"] for r in result["stale_ingest_runs"])
        print(f"  ⚠ {n} stale IN_PROGRESS ingest run(s): {ids}")
        print("    → run: rag-lab ingest --resume")

    if result.get("failed_ingest_runs"):
        n = len(result["failed_ingest_runs"])
        ids = ", ".join(r["run_id"] for r in result["failed_ingest_runs"])
        print(f"  ⚠ {n} FAILED ingest run(s): {ids}")
        print("    → run: rag-lab ingest --retry-failed  OR  rag-lab ingest rollback <run_id>")

    if sparse < docstore_count:
        missing = docstore_count - sparse
        print(f"  ℹ {missing} chunks without sparse BLOBs — run: python -m rag_lab.cli ingest --force")

    if result["fts_count"] < docstore_count:
        missing = docstore_count - result["fts_count"]
        print(f"  ℹ {missing} chunks not in FTS5 — run: python -m rag_lab.maintenance.migrate_to_v2")
    elif result["fts_count"] > docstore_count and not result.get("fts_duplicate_chunk_ids"):
        extra = result["fts_count"] - docstore_count
        print(
            f"  ⚠ FTS5 has {extra} extra row(s) vs DocStore — run: python -m rag_lab.maintenance.reconcile --repair-fts"
        )

    print(f"{sep}\n")


def save_report(result: dict, path: Union[str, Path]) -> None:
    """Serialize the reconcile result dict to a JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)


def _has_issues(result: dict) -> bool:
    return bool(
        result.get("chroma_orphans")
        or result.get("missing_from_chroma")
        or result.get("duplicate_chunk_ids")
        or result.get("fts_duplicate_chunk_ids")
        or result.get("model_version_mismatches")
        or result.get("embedding_dim_mismatches")
        or result.get("sparse_format_version_mismatches")
        or result.get("orphaned_documents")
        or result.get("orphaned_document_tags")
        or result.get("stale_ingest_runs")
        or result.get("failed_ingest_runs")
    )


def main(argv=None) -> int:
    setup_logging("INFO")
    parser = argparse.ArgumentParser(
        description="Reconcile RAG-Lab stores",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Exit codes:\n  0 = consistent\n  1 = issues detected\n"),
    )
    parser.add_argument("--fix", action="store_true", help="Alias for --repair (backward compat)")
    parser.add_argument("--repair", action="store_true", help="Remove orphaned entries from ChromaDB")
    parser.add_argument(
        "--repair-fts", action="store_true", help="Remove FTS5 duplicate rows (chunk_ids with >1 row in chunks_fts)"
    )
    parser.add_argument(
        "--repair-metadata",
        action="store_true",
        help="Back-fill NULL embedding_model_name/version for pre-v2 chunks "
        "(safe: does not re-embed; only annotates existing embeddings)",
    )
    parser.add_argument(
        "--check", action="store_true", help="CI mode: exit 0 if consistent, 1 if issues (default behaviour)"
    )
    parser.add_argument("--report-json", metavar="PATH", default=None, help="Save JSON report to this path")
    args = parser.parse_args(argv)

    result = reconcile(
        fix=args.fix,
        repair=args.repair,
        repair_fts=args.repair_fts,
        repair_metadata=args.repair_metadata,
    )

    if args.report_json:
        save_report(result, args.report_json)
        print(f"Report saved to {args.report_json}")

    return 1 if _has_issues(result) else 0


if __name__ == "__main__":
    sys.exit(main())
