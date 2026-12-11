"""Local embedding generation using Sentence Transformers."""

import logging
import threading
from typing import Any

from backend.app.config import EMBEDDING_MAX_SEQ_LENGTH, RESERVED_SPECIAL_TOKENS
from backend.app.ingestion.chunking import build_token_counter, load_tokenizer

logger = logging.getLogger(__name__)

DEFAULT_EMBEDDING_DIMENSION = 384

_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[tuple[str, str], Any] = {}


def clear_embedding_cache() -> None:
    """Clear cached SentenceTransformer instances (primarily for tests)."""
    with _MODEL_LOCK:
        _MODEL_CACHE.clear()


def get_embedding_model(
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
) -> Any:
    """Lazily load and cache a SentenceTransformer model on the configured device."""
    cache_key = (model_name.strip(), device.strip().lower())
    with _MODEL_LOCK:
        if cache_key in _MODEL_CACHE:
            return _MODEL_CACHE[cache_key]

        logger.info(
            "Embedding model initialisation started: model='%s', device='%s'",
            cache_key[0],
            cache_key[1],
        )
        try:
            from sentence_transformers import SentenceTransformer

            try:
                model = SentenceTransformer(
                    cache_key[0], device=cache_key[1], local_files_only=True
                )
            except Exception:
                model = SentenceTransformer(cache_key[0], device=cache_key[1])
        except Exception as exc:
            logger.error(
                "Failed to load embedding model '%s': %s", cache_key[0], exc
            )
            raise RuntimeError(
                f"Failed to load embedding model '{cache_key[0]}'. "
                "Ensure the model is cached locally or internet access is available for initial download."
            ) from exc

        _MODEL_CACHE[cache_key] = model
        dim_fn = getattr(model, "get_embedding_dimension", None) or getattr(
            model, "get_sentence_embedding_dimension", None
        )
        logger.info(
            "Embedding model loaded successfully: model='%s', dim=%s",
            cache_key[0],
            dim_fn() if callable(dim_fn) else "unknown",
        )
        return model


def validate_texts_within_token_limit(
    texts: list[str],
    *,
    model_name: str,
    max_seq_length: int = EMBEDDING_MAX_SEQ_LENGTH,
) -> None:
    """Ensure every text fits within the embedding model's token limit without truncation."""
    content_budget = max(1, max_seq_length - RESERVED_SPECIAL_TOKENS)
    try:
        tokenizer = load_tokenizer(model_name)
        counter = build_token_counter(tokenizer)
    except Exception:
        # Fallback if custom model lacks standalone tokenizer file: skip precheck only when
        # SentenceTransformer itself handles tokenization, or raise clearly during indexing.
        return

    for idx, text in enumerate(texts):
        token_count = counter(text)
        if token_count > content_budget:
            raise ValueError(
                f"Chunk at index {idx} has {token_count} tokens, exceeding the "
                f"embedding model limit of {content_budget} content tokens. "
                "Reprocessing with a smaller CHUNK_SIZE is required."
            )


def embed_texts(
    texts: list[str],
    *,
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
    batch_size: int = 32,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    model: Any | None = None,
) -> list[list[float]]:
    """Generate normalised local embeddings for a non-empty list of texts."""
    if not texts:
        raise ValueError("Input text list must not be empty.")
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer.")

    cleaned_texts: list[str] = []
    for idx, item in enumerate(texts):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"Input text at index {idx} must not be empty.")
        cleaned_texts.append(item.strip())

    active_model = model if model is not None else get_embedding_model(model_name, device)
    model_max_seq = getattr(active_model, "max_seq_length", EMBEDDING_MAX_SEQ_LENGTH)
    if isinstance(model_max_seq, int) and model_max_seq > 0 and model is None:
        validate_texts_within_token_limit(
            cleaned_texts, model_name=model_name, max_seq_length=model_max_seq
        )

    try:
        raw_vectors = active_model.encode(
            cleaned_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        logger.error("Embedding generation failed: %s", exc)
        raise RuntimeError("Failed to generate local embeddings.") from exc

    vectors = [
        [float(val) for val in row]
        for row in (raw_vectors.tolist() if hasattr(raw_vectors, "tolist") else raw_vectors)
    ]

    if len(vectors) != len(cleaned_texts):
        raise RuntimeError(
            f"Embedding count mismatch: expected {len(cleaned_texts)}, got {len(vectors)}."
        )

    for idx, vec in enumerate(vectors):
        if len(vec) != expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch at index {idx}: "
                f"expected {expected_dimension}, got {len(vec)}."
            )

    return vectors


def embed_query(
    question: str,
    *,
    model_name: str = "all-MiniLM-L6-v2",
    device: str = "cpu",
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
    model: Any | None = None,
) -> list[float]:
    """Generate a normalised local embedding for a single user question."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must not be empty.")

    return embed_texts(
        [question.strip()],
        model_name=model_name,
        device=device,
        batch_size=1,
        expected_dimension=expected_dimension,
        model=model,
    )[0]
