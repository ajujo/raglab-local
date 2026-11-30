"""Unit tests for model loading and embedding generation."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from rag_lab.embedding import encoder
from rag_lab.exceptions import EmbeddingError


@pytest.fixture
def model_factory(monkeypatch):
    flag_embedding = ModuleType("FlagEmbedding")
    factory = Mock()
    flag_embedding.BGEM3FlagModel = factory
    monkeypatch.setitem(sys.modules, "FlagEmbedding", flag_embedding)
    monkeypatch.setattr(encoder, "_model_cache", None)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    return factory


def test_load_uses_cpu_by_default_and_reuses_cached_model(model_factory):
    model = SimpleNamespace(device="cpu")
    model_factory.return_value = model

    assert encoder.load_embedding_model() is model
    assert encoder.load_embedding_model("cpu") is model
    model_factory.assert_called_once_with(encoder.EMBEDDING_MODEL, use_fp16=False, device="cpu")


def test_load_replaces_cached_model_when_device_changes(model_factory):
    cpu_model = SimpleNamespace(device="cpu")
    cuda_model = SimpleNamespace(device="cuda")
    model_factory.side_effect = [cpu_model, cuda_model]

    assert encoder.load_embedding_model("cpu") is cpu_model
    assert encoder.load_embedding_model("cuda") is cuda_model
    assert model_factory.call_args_list == [
        call(encoder.EMBEDDING_MODEL, use_fp16=False, device="cpu"),
        call(encoder.EMBEDDING_MODEL, use_fp16=True, device="cuda"),
    ]


def test_reset_forces_a_fresh_model_on_the_same_device(model_factory):
    original = SimpleNamespace(device="cpu")
    replacement = SimpleNamespace(device="cpu")
    model_factory.side_effect = [original, replacement]

    assert encoder.load_embedding_model("cpu") is original
    encoder.reset_embedding_cache()
    assert encoder.load_embedding_model("cpu") is replacement
    assert model_factory.call_count == 2


def test_load_wraps_model_initialization_error(model_factory):
    model_factory.side_effect = RuntimeError("model unavailable")

    with pytest.raises(EmbeddingError, match="Failed to load BGE-M3 model: model unavailable"):
        encoder.load_embedding_model("cpu")


def test_encode_rejects_empty_chunks_before_loading_model(monkeypatch):
    load_model = Mock()
    monkeypatch.setattr(encoder, "load_embedding_model", load_model)

    with pytest.raises(EmbeddingError, match="No chunks provided for embedding"):
        encoder.encode_chunks([])

    load_model.assert_not_called()


def test_encode_combines_dense_and_sparse_vectors_across_batches(monkeypatch):
    model = Mock()
    model.encode.side_effect = [
        {"dense_vecs": np.array([[1, 2], [3, 4]]), "lexical_weights": [{"10": 0.5}, {}]},
        {"dense_vecs": [[5, 6]], "lexical_weights": [{"20": 0.25}]},
    ]
    load_model = Mock(return_value=model)
    monkeypatch.setattr(encoder, "load_embedding_model", load_model)
    chunks = [
        {"chunk_id": "a", "text": "First chunk"},
        {"chunk_id": "b", "text": "Second chunk"},
        {"text": "Third chunk"},
    ]

    dense, sparse = encoder.encode_chunks(chunks, batch_size=2, device="cpu")

    load_model.assert_called_once_with("cpu")
    options = dict(
        batch_size=2,
        max_length=encoder.EMBEDDING_MAX_LENGTH,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    assert model.encode.call_args_list == [
        call(["First chunk", "Second chunk"], **options),
        call(["Third chunk"], **options),
    ]
    np.testing.assert_array_equal(dense, [[1, 2], [3, 4], [5, 6]])
    assert sparse == {"a": {10: 0.5}, "b": {}, "2": {20: 0.25}}


def test_encode_accepts_tensor_like_dense_values_and_legacy_sparse_lists(monkeypatch):
    dense_batch = Mock()
    dense_batch.numpy.return_value = np.array([[1, 2], [3, 4]])
    legacy_vector = [(10, 0.5)]
    model = Mock()
    model.encode.return_value = {
        "dense_vecs": dense_batch,
        "lexical_weights": [legacy_vector, None],
    }
    monkeypatch.setattr(encoder, "load_embedding_model", Mock(return_value=model))

    dense, sparse = encoder.encode_chunks([{"text": "First chunk"}, {"text": "Second chunk"}])

    dense_batch.numpy.assert_called_once_with()
    np.testing.assert_array_equal(dense, [[1, 2], [3, 4]])
    assert sparse == {"0": legacy_vector, "1": {}}
    assert sparse["0"] is legacy_vector
