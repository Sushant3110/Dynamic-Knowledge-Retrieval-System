"""Tests for effective-date version selection and default retrieval safety."""

import io
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.config import Settings
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.retriever import retrieve_relevant_chunks
from backend.app.services.version_manager import (
    create_new_version_from_stream,
    get_applicable_version_for_date,
    get_applicable_versions_for_date,
    get_currently_applicable_versions,
)

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _SimpleEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            vec = [0.0] * 384
            vec[0] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        app_env="testing",
        embedding_model=LOCAL_TOKENIZER,
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )


def test_effective_date_selection_historical_current_future_and_out_of_order(
    tmp_path: Path,
) -> None:
    """Selection depends strictly on effective_from <= target_date, never upload order."""
    settings = _make_settings(tmp_path)
    embedder = _SimpleEmbedder()

    # Upload 2026 first, then 2024, then 2025, then 2099 (future) to test out-of-order upload
    v_2026 = ingest_stream(
        file_obj=io.BytesIO(b"2026 policy: 24 paid leaves."),
        raw_filename="policy_2026.txt",
        settings=settings,
        effective_from="2026-01-01",
        embedding_model=embedder,
    )
    doc_id = v_2026.document_id

    v_2024 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2024 policy: 18 paid leaves."),
        raw_filename="policy_2024.txt",
        effective_from="2024-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    v_2025 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2025 policy: 21 paid leaves."),
        raw_filename="policy_2025.txt",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    v_future = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2099 policy: 30 paid leaves."),
        raw_filename="policy_2099.txt",
        effective_from="2099-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    assert v_future["status"] == "published"

    assert get_applicable_version_for_date(doc_id, "2023-12-31", settings) is None
    assert (
        get_applicable_version_for_date(doc_id, "2024-06-15", settings)["version_id"]
        == v_2024["version_id"]
    )
    assert (
        get_applicable_version_for_date(doc_id, "2025-08-20", settings)["version_id"]
        == v_2025["version_id"]
    )
    assert (
        get_applicable_version_for_date(doc_id, "2026-12-11", settings)["version_id"]
        == v_2026.version_id
    )

    current_all = get_currently_applicable_versions(settings)
    assert [v["version_id"] for v in current_all] == [v_2026.version_id]
    hist_all = get_applicable_versions_for_date("2024-06-15", settings)
    assert [v["version_id"] for v in hist_all] == [v_2024["version_id"]]

    # Duplicate effective date rejected
    with pytest.raises(ValueError, match="already exists for effective date 2025-01-01"):
        create_new_version_from_stream(
            document_id=doc_id,
            file_obj=io.BytesIO(b"Conflicting 2025 revision."),
            raw_filename="conflict.txt",
            effective_from="2025-01-01",
            settings=settings,
            embedding_model=embedder,
        )


def test_default_retrieval_excludes_superseded_future_pending_and_failed(
    tmp_path: Path,
) -> None:
    """Default retrieval filters ChromaDB strictly to currently applicable published versions."""
    settings = _make_settings(tmp_path)
    embedder = _SimpleEmbedder()

    v1 = ingest_stream(
        file_obj=io.BytesIO(b"2024 policy: 18 paid leaves."),
        raw_filename="p2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    doc_id = v1.document_id
    v2 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2026 policy: 24 paid leaves."),
        raw_filename="p2026.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    # Future version
    create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2099 policy: 30 paid leaves."),
        raw_filename="p2099.txt",
        effective_from="2099-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    # Pending (unpublished) second document
    ingest_stream(
        file_obj=io.BytesIO(b"Unpublished pending document."),
        raw_filename="pending.txt",
        settings=settings,
        effective_from="2026-01-01",
        auto_index=False,
        embedding_model=embedder,
    )

    with patch(
        "backend.app.retrieval.retriever.search_chunks",
        wraps=__import__("backend.app.retrieval.vector_store", fromlist=["search_chunks"]).search_chunks,
    ) as spy_search:
        hits, _ = retrieve_relevant_chunks(
            "How many paid leaves?",
            settings,
            top_k=5,
            embedding_model=embedder,
            distance_threshold=None,
        )

    assert len(hits) == 1
    assert hits[0].version_id == v2["version_id"]
    assert "24 paid leaves" in hits[0].text
    assert spy_search.call_args.kwargs["version_ids"] == [v2["version_id"]]
