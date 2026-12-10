"""ChromaDB wrapper for dense vector storage.

Provides methods to store and retrieve dense embeddings using ChromaDB
with HNSW and cosine similarity.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Union, cast

import numpy as np

if TYPE_CHECKING:
    from chromadb.api import ClientAPI
    from chromadb.api.models.Collection import Collection
    from chromadb.api.types import Metadata, Where

from rag_lab import config
from rag_lab.config import (
    VECTOR_HNSW_SPACE,
    VECTOR_HNSW_M,
    VECTOR_HNSW_CONSTRUCTION_EF,
    VECTOR_HNSW_SEARCH_EF,
)

logger = logging.getLogger("rag_lab")

# Keys used in ChromaDB collection metadata for HNSW configuration
_HNSW_META_SPACE = "hnsw:space"
_HNSW_META_M = "hnsw:M"
_HNSW_META_CONSTRUCTION_EF = "hnsw:construction_ef"
_HNSW_META_SEARCH_EF = "hnsw:search_ef"


class VectorStore:
    """ChromaDB wrapper for dense vector storage."""

    # Declares that this is a real store for document versioning.  Test doubles
    # (MagicMock, etc.) do not set this, so versioning keeps best-effort vector
    # handling for them while production fails closed.
    supports_versioning = True

    def __init__(
        self,
        collection_name: str = "sdmx_rag",
        storage_path: Optional[Path] = None,
    ):
        """Initialize the vector store.

        Args:
            collection_name: Name of the ChromaDB collection.
            storage_path: Path to store ChromaDB data.
        """
        self.collection_name = collection_name
        self.storage_path = storage_path or config.get_vector_store_path()
        self._client: Optional[ClientAPI] = None
        self._collection: Optional[Collection] = None

    def _ensure_collection(self) -> Collection:
        collection = self._collection
        if collection is None:
            self.initialize()
            collection = self._collection
        if collection is None:
            raise RuntimeError("VectorStore collection is unavailable")
        return collection

    def _hnsw_creation_metadata(self) -> dict:
        """Return the HNSW metadata dict for collection creation."""
        return {
            _HNSW_META_SPACE: VECTOR_HNSW_SPACE,
            _HNSW_META_M: VECTOR_HNSW_M,
            _HNSW_META_CONSTRUCTION_EF: VECTOR_HNSW_CONSTRUCTION_EF,
            _HNSW_META_SEARCH_EF: VECTOR_HNSW_SEARCH_EF,
        }

    def _hnsw_effective_params(self, collection: Collection) -> dict:
        """Return the actual build-time HNSW params for an existing collection.

        Reads from collection.configuration_json (the authoritative source written
        by the hnswlib index at creation time). Falls back to collection.metadata
        for collections created before ChromaDB 1.5 when configuration_json was
        unavailable.

        Returns a dict keyed by the standard hnsw: metadata keys so it can be
        passed directly to _check_hnsw_mismatch.

        Note: collection.metadata may contain stale annotations from past
        modify() calls (e.g. hnsw:search_ef=500) that do NOT reflect the running
        index. configuration_json is the ground truth.
        """
        try:
            cfg = collection.configuration_json
            hnsw = cfg.get("hnsw") or {}
            if hnsw:
                params = {}
                if hnsw.get("space") is not None:
                    params[_HNSW_META_SPACE] = hnsw["space"]
                if hnsw.get("max_neighbors") is not None:
                    params[_HNSW_META_M] = hnsw["max_neighbors"]
                if hnsw.get("ef_construction") is not None:
                    params[_HNSW_META_CONSTRUCTION_EF] = hnsw["ef_construction"]
                if hnsw.get("ef_search") is not None:
                    params[_HNSW_META_SEARCH_EF] = hnsw["ef_search"]
                return params
        except Exception:
            pass
        return collection.metadata or {}

    def _check_hnsw_mismatch(self, existing_meta: dict) -> None:
        """Warn if the existing collection's HNSW params differ from config.

        All HNSW parameters are build-time in ChromaDB 1.x — changing them in
        config.py without rebuilding the collection has no effect on the running
        index. This method logs a clear warning but never modifies or destroys
        the existing collection.
        """
        mismatches = []

        space = existing_meta.get(_HNSW_META_SPACE)
        if space and space != VECTOR_HNSW_SPACE:
            mismatches.append(
                f"hnsw:space existing={space!r} config={VECTOR_HNSW_SPACE!r}"
            )

        m = existing_meta.get(_HNSW_META_M)
        if m is not None and m != VECTOR_HNSW_M:
            mismatches.append(
                f"hnsw:M existing={m} config={VECTOR_HNSW_M}"
            )

        ef_c = existing_meta.get(_HNSW_META_CONSTRUCTION_EF)
        if ef_c is not None and ef_c != VECTOR_HNSW_CONSTRUCTION_EF:
            mismatches.append(
                f"hnsw:construction_ef existing={ef_c} config={VECTOR_HNSW_CONSTRUCTION_EF}"
            )

        ef_s = existing_meta.get(_HNSW_META_SEARCH_EF)
        if ef_s is not None and ef_s != VECTOR_HNSW_SEARCH_EF:
            mismatches.append(
                f"hnsw:search_ef existing={ef_s} config={VECTOR_HNSW_SEARCH_EF}"
            )

        if mismatches:
            logger.warning(
                "HNSW build-time parameter mismatch — collection %r was built with "
                "different parameters. Config changes have no effect on the running "
                "index; a full rebuild is required to apply them.\n"
                "  Mismatches: %s\n"
                "  Rebuild: delete storage/chroma_db and run `python -m rag_lab.cli ingest`.",
                self.collection_name,
                "; ".join(mismatches),
            )

    def initialize(self) -> None:
        """Initialize the ChromaDB connection and collection.

        If the collection already exists, reads its actual build-time HNSW
        parameters from configuration_json and warns if they differ from config.
        Does not modify or destroy the existing collection.

        If the collection does not exist, creates it with the HNSW parameters
        from config.py (VECTOR_HNSW_SPACE, VECTOR_HNSW_M,
        VECTOR_HNSW_CONSTRUCTION_EF, VECTOR_HNSW_SEARCH_EF).
        """
        self.close()
        try:
            import chromadb
        except ImportError:
            raise ImportError(
                "chromadb is not installed. Install with: pip install chromadb"
            )

        client = chromadb.PersistentClient(
            path=str(self.storage_path)
        )
        self._client = client

        try:
            existing_names = [c.name for c in client.list_collections()]

            if self.collection_name in existing_names:
                collection = client.get_collection(
                    name=self.collection_name
                )
                effective = self._hnsw_effective_params(collection)
                self._check_hnsw_mismatch(effective)
            else:
                collection = client.create_collection(
                    name=self.collection_name,
                    metadata=self._hnsw_creation_metadata(),
                )
            self._collection = collection

            logger.info(
                "Initialized ChromaDB collection: %s (%d vectors, M=%d, ef_c=%d, ef_s=%d, space=%s)",
                self.collection_name,
                collection.count(),
                VECTOR_HNSW_M,
                VECTOR_HNSW_CONSTRUCTION_EF,
                VECTOR_HNSW_SEARCH_EF,
                VECTOR_HNSW_SPACE,
            )
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        """Close the ChromaDB client and release underlying resources."""
        client = self._client
        try:
            if client is not None:
                close_fn = getattr(client, "close", None)
                if callable(close_fn):
                    close_fn()
        finally:
            self._client = None
            self._collection = None

    def __enter__(self) -> VectorStore:
        """Return self for context-manager usage."""
        return self

    def __exit__(self, *args: object) -> None:
        """Ensure the underlying ChromaDB client is closed on exit."""
        self.close()

    def add(
        self,
        ids: List[str],
        embeddings: np.ndarray,
        documents: List[str],
        metadatas: Optional[List[dict]] = None,
    ) -> None:
        """Add vectors to the store.

        Args:
            ids: List of unique IDs for each vector.
            embeddings: Numpy array of shape (n, 1024).
            documents: List of original text documents.
            metadatas: Optional list of metadata dicts.
        """
        collection = self._ensure_collection()
        if metadatas:
            collection.upsert(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=documents,
                metadatas=cast("List[Metadata]", metadatas),
            )
        else:
            collection.upsert(
                ids=ids,
                embeddings=embeddings.tolist(),
                documents=documents,
            )
        logger.info(f"Added {len(ids)} vectors to {self.collection_name}")

    def get_by_doc_id(self, doc_id: str) -> dict:
        """Return all vectors for a document (ids, embeddings, documents, metadatas).

        Used by document versioning to snapshot the previous version so it can
        be restored if a replacement fails (RAG-01).
        """
        collection = self._ensure_collection()
        result = collection.get(
            where=cast("Where", {"doc_id": {"$eq": doc_id}}),
            include=["embeddings", "documents", "metadatas"],
        )
        return {
            "ids": result.get("ids", []) or [],
            "embeddings": result.get("embeddings"),
            "documents": result.get("documents") or [],
            "metadatas": result.get("metadatas") or [],
        }

    def delete_ids(self, ids: List[str]) -> int:
        """Delete specific vector ids. Returns the number requested."""
        if not ids:
            return 0
        collection = self._ensure_collection()
        collection.delete(ids=list(ids))
        return len(ids)

    def restore_vectors(
        self,
        ids: List[str],
        embeddings: Any,
        documents: List[str],
        metadatas: List[dict],
    ) -> None:
        """Re-insert previously snapshotted vectors (upsert semantics)."""
        if not ids:
            return
        collection = self._ensure_collection()
        collection.upsert(
            ids=list(ids),
            embeddings=embeddings,
            documents=list(documents),
            metadatas=cast("List[Metadata]", list(metadatas)),
        )

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 20,
        doc_ids: Optional[List[str]] = None,
    ) -> dict:
        """Query the vector store.

        Args:
            query_embedding: Single embedding vector.
            top_k: Number of results to return.
            doc_ids: Optional list of doc_ids to filter by.

        Returns:
            Dict with 'ids', 'distances', 'documents', 'metadatas'.
        """
        collection = self._ensure_collection()

        query_2d = query_embedding.reshape(1, -1)
        count = collection.count()
        if count == 0:
            return {
                "ids": [],
                "distances": [],
                "documents": [],
                "metadatas": [],
            }

        # doc_ids semantics (RAG-03 invariant):
        #   None  -> no filter (search everything)
        #   []    -> explicit empty filter -> zero results (never "all")
        #   [...] -> restrict to those doc_ids
        if doc_ids is not None and len(doc_ids) == 0:
            return {
                "ids": [],
                "distances": [],
                "documents": [],
                "metadatas": [],
            }

        where_clause: Optional[Where] = None
        if doc_ids:
            where_clause = cast("Where", {"doc_id": {"$in": doc_ids}})

        results = collection.query(
            query_embeddings=cast(
                "List[Union[Sequence[float], Sequence[int]]]",
                query_2d.tolist(),
            ),
            n_results=min(top_k, count),
            where=where_clause,
        )

        distances = results["distances"]
        documents = results["documents"]
        metadatas = results["metadatas"]

        return {
            "ids": results["ids"][0],
            "distances": distances[0] if distances is not None else [],
            "documents": documents[0] if documents is not None else [],
            "metadatas": metadatas[0] if metadatas is not None else [],
        }

    def count(self) -> int:
        """Return the number of vectors in the store."""
        collection = self._ensure_collection()
        return collection.count()

    def delete_by_doc_id(self, doc_id: str) -> int:
        """Delete all vectors for a given doc_id. Returns count deleted."""
        collection = self._ensure_collection()
        result = collection.get(
            where=cast("Where", {"doc_id": {"$eq": doc_id}}),
            include=[],
        )
        ids = result.get("ids", [])
        if ids:
            collection.delete(ids=ids)
        logger.info(f"Deleted {len(ids)} vectors for doc_id={doc_id!r}")
        return len(ids)

    def delete_all(self) -> None:
        """Delete all vectors from the store."""
        collection = self._ensure_collection()
        all_ids = collection.get(include=[])["ids"]
        if all_ids:
            collection.delete(ids=all_ids)
        logger.info(f"Deleted all vectors from {self.collection_name}")
