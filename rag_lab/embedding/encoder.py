"""Generate embeddings using BGE-M3 model.

Handles both dense and sparse embeddings for all chunks.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Protocol, TypedDict, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rag_lab.config import (
    EMBEDDING_BATCH_SIZE,
    EMBEDDING_DEVICE,
    EMBEDDING_MAX_LENGTH,
    EMBEDDING_MODEL,
)
from rag_lab.exceptions import EmbeddingError

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("rag_lab")

_DenseEmbeddings = NDArray[np.generic]
_SparseVector = dict[int, float] | list[object]


class _EncodingResult(TypedDict, total=False):
    dense_vecs: ArrayLike
    lexical_weights: Sequence[object]


class _EmbeddingModel(Protocol):
    @property
    def device(self) -> str | torch.device: ...

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int,
        max_length: int,
        return_dense: bool,
        return_sparse: bool,
        return_colbert_vecs: bool,
    ) -> _EncodingResult: ...


# Global model cache
_model_cache: _EmbeddingModel | None = None


def reset_embedding_cache() -> None:
    """Reset the global embedding model cache.

    Useful for tests that need to load the model on a different device.

    Returns:
        None
    """
    global _model_cache
    _model_cache = None


def load_embedding_model(device: str = "cpu") -> _EmbeddingModel:
    """Load the BGE-M3 embedding model.

    Args:
        device: Device to run model on ('cuda' or 'cpu').

    Returns:
        The loaded BGE-M3 model.

    Raises:
        EmbeddingError: If model fails to load.
    """
    global _model_cache

    # If device differs from cached model, force reload
    if _model_cache is not None:
        # Check if cached model is on the same device
        cached_device = _model_cache.device
        if str(cached_device) != device:
            _model_cache = None

    if _model_cache is not None:
        return _model_cache

    try:
        from FlagEmbedding import BGEM3FlagModel
        
        # When device="cpu", hide GPU entirely to prevent any GPU memory allocation
        original_cuda_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
        if device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        
        # FlagEmbedding does not expose this interface to the type checker.
        _model_cache = cast(
            _EmbeddingModel,
            BGEM3FlagModel(
                EMBEDDING_MODEL,
                use_fp16=(device != "cpu"),
                device=device,
            ),
        )
        
        # Restore CUDA_VISIBLE_DEVICES only if it was originally set
        if original_cuda_devices is not None and original_cuda_devices != "":
            os.environ["CUDA_VISIBLE_DEVICES"] = original_cuda_devices
        
        logger.info(f"Loaded BGE-M3 model on {device}")
        return _model_cache
    except Exception as e:
        raise EmbeddingError(f"Failed to load BGE-M3 model: {e}")


def encode_chunks(
    chunks: list[dict],
    batch_size: int | None = None,
    device: str | None = None,
) -> tuple[_DenseEmbeddings, dict[str, _SparseVector]]:
    """Generate dense and sparse embeddings for all chunks.

    Args:
        chunks: List of chunk dicts with 'text' key.
        batch_size: Batch size for processing.
        device: Device to run model on. If None, uses EMBEDDING_DEVICE from config.

    Returns:
        Tuple of (dense_embeddings, sparse_embeddings) where:
        - dense_embeddings: numpy array of shape (n_chunks, 1024)
        - sparse_embeddings: dict mapping chunk IDs to token weights or legacy lists

    Raises:
        EmbeddingError: If embedding generation fails.
    """
    if not chunks:
        raise EmbeddingError("No chunks provided for embedding")

    batch_size = batch_size or EMBEDDING_BATCH_SIZE
    device = device or EMBEDDING_DEVICE

    # Extract texts
    texts = [chunk["text"] for chunk in chunks]

    try:
        model = load_embedding_model(device)

        # Process in smaller batches to avoid OOM
        all_dense: list[_DenseEmbeddings] = []
        all_sparse: dict[str, _SparseVector] = {}

        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            result = model.encode(
                batch_texts,
                batch_size=batch_size,
                max_length=EMBEDDING_MAX_LENGTH,
                return_dense=True,
                return_sparse=True,
                return_colbert_vecs=False,
            )

            # BGE-M3 returns: dense_vecs, lexical_weights, colbert_vecs
            # Use 'in' to check keys instead of direct comparison with arrays
            if "dense_vecs" in result:
                dense_emb = result["dense_vecs"]
                if isinstance(dense_emb, np.ndarray):
                    all_dense.append(dense_emb)
                elif hasattr(dense_emb, "numpy"):
                    to_numpy: Callable[[], _DenseEmbeddings] = dense_emb.numpy
                    all_dense.append(to_numpy())
                else:
                    all_dense.append(np.array(dense_emb))

            # Sparse embeddings are in lexical_weights (list of dicts)
            if "lexical_weights" in result:
                sparse_data = result["lexical_weights"]
                for j, chunk in enumerate(chunks[i:i + batch_size]):
                    chunk_id = chunk.get("chunk_id", str(i + j))
                    sw = sparse_data[j]
                    if isinstance(sw, dict):
                        all_sparse[chunk_id] = {int(k): float(v) for k, v in sw.items()}
                    elif isinstance(sw, list):
                        all_sparse[chunk_id] = sw
                    else:
                        all_sparse[chunk_id] = {}

        if not all_dense:
            raise EmbeddingError("No dense embeddings generated")

        dense_embeddings = np.vstack(all_dense)

        logger.info(
            f"Generated embeddings for {len(chunks)} chunks"
        )
        return dense_embeddings, all_sparse

    except Exception as e:
        raise EmbeddingError(f"Failed to generate embeddings: {e}")


