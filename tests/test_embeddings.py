"""Unit tests for local Sentence Transformers embedding generation."""

import math
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend.app.retrieval.embeddings import (
    clear_embedding_cache,
    embed_query,
    embed_texts,
    get_embedding_model,
)

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _FakeSentenceTransformer:
    max_seq_length = 256

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **kwargs):
        self.calls.append({"texts": list(texts), **kwargs})
        vectors = []
        for idx, _ in enumerate(texts):
            vec = [0.0] * 384
            vec[idx % 384] = 0.6
            vec[(idx + 1) % 384] = 0.8
            vectors.append(vec)
        return vectors


def test_model_initialisation_and_reuse() -> None:
    """get_embedding_model caches and reuses loaded models."""
    clear_embedding_cache()
    fake_instance = _FakeSentenceTransformer()
    mock_cls = MagicMock(return_value=fake_instance)

    with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=mock_cls)}):
        first = get_embedding_model("all-MiniLM-L6-v2", "cpu")
        second = get_embedding_model("all-MiniLM-L6-v2", "cpu")

    assert first is second
    mock_cls.assert_called_once()
    clear_embedding_cache()


def test_single_and_batch_normalized_embeddings() -> None:
    """Single query and batch text embeddings produce normalized 384-dim vectors."""
    fake = _FakeSentenceTransformer()

    batch = embed_texts(
        ["First chunk text", "Second chunk text"],
        batch_size=16,
        model=fake,
    )
    query_vec = embed_query("How many paid leaves?", model=fake)

    assert len(batch) == 2
    assert len(batch[0]) == 384
    assert len(query_vec) == 384
    norm = math.sqrt(sum(v * v for v in query_vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-5)
    assert fake.calls[0]["batch_size"] == 16
    assert fake.calls[0]["normalize_embeddings"] is True


def test_empty_and_whitespace_inputs_rejected() -> None:
    """Empty lists, blank strings, and blank questions raise ValueError."""
    fake = _FakeSentenceTransformer()

    with pytest.raises(ValueError, match="must not be empty"):
        embed_texts([], model=fake)

    with pytest.raises(ValueError, match="must not be empty"):
        embed_texts(["valid", "   "], model=fake)

    with pytest.raises(ValueError, match="Question must not be empty"):
        embed_query("   ", model=fake)


def test_dimension_mismatch_raises_value_error() -> None:
    """Wrong output vector dimensions fail validation."""
    bad_model = MagicMock()
    bad_model.max_seq_length = 256
    bad_model.encode.return_value = [[0.1, 0.2, 0.3]]

    with pytest.raises(ValueError, match="dimension mismatch"):
        embed_texts(["sample"], expected_dimension=384, model=bad_model)


def test_oversized_chunk_rejected_without_silent_truncation() -> None:
    """Chunks exceeding the model token limit raise ValueError instead of truncating."""
    oversized_text = " ".join(f"word{i}" for i in range(260))

    with patch(
        "backend.app.retrieval.embeddings.get_embedding_model",
        return_value=_FakeSentenceTransformer(),
    ):
        with pytest.raises(ValueError, match="exceeding the embedding model limit"):
            embed_texts([oversized_text], model_name=LOCAL_TOKENIZER)


def test_model_loading_and_generation_failures() -> None:
    """Model load errors and encode errors raise clear RuntimeErrors."""
    clear_embedding_cache()
    failing_cls = MagicMock(side_effect=OSError("Download failed"))

    with patch.dict(sys.modules, {"sentence_transformers": SimpleNamespace(SentenceTransformer=failing_cls)}):
        with pytest.raises(RuntimeError, match="Failed to load embedding model"):
            get_embedding_model("missing-model", "cpu")

    failing_model = MagicMock()
    failing_model.max_seq_length = 256
    failing_model.encode.side_effect = RuntimeError("CUDA OOM")
    with pytest.raises(RuntimeError, match="Failed to generate local embeddings"):
        embed_texts(["hello"], model=failing_model)
    clear_embedding_cache()
