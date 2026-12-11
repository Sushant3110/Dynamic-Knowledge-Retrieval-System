"""Tests for vector indexing, recovery, and semantic similarity retrieval."""

import io
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.config import Settings
from backend.app.database import get_version_by_id
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.retriever import (
    index_document_by_id,
    index_document_version,
    retrieve_relevant_chunks,
)
from backend.app.retrieval.vector_store import count_chunks, get_persistent_client, init_vector_collection

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _KeywordEmbedder:
    """Deterministic 384-dim embedder mapping keywords to orthogonal axes."""

    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "leave" in lower or "paid" in lower:
                vec[0] += 1.0
            if "manager" in lower or "approv" in lower:
                vec[1] += 1.0
            if "revenue" in lower or "finance" in lower:
                vec[2] += 1.0
            if sum(x * x for x in vec) == 0.0:
                vec[3] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    params = {
        "_env_file": None,
        "app_env": "testing",
        "embedding_model": LOCAL_TOKENIZER,
        "database_path": tmp_path / "metadata.db",
        "upload_dir": tmp_path / "uploads",
        "processed_dir": tmp_path / "processed",
        "monitored_dir": tmp_path / "monitored",
        "chroma_dir": tmp_path / "chroma",
    }
    params.update(overrides)
    return Settings(**params)


def test_index_previously_processed_document_and_skip_duplicate(tmp_path: Path) -> None:
    """Processed pending document indexes cleanly and skips redundant reindexing."""
    settings = _make_settings(tmp_path)
    embedder = _KeywordEmbedder()

    ingest_res = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 24 paid leaves annually."),
        raw_filename="leave.txt",
        settings=settings,
        auto_index=False,
    )
    assert ingest_res.processing_status == "processed"
    assert ingest_res.index_status == "pending"

    first_idx = index_document_by_id(
        ingest_res.document_id, settings, embedding_model=embedder
    )
    assert first_idx["index_status"] == "indexed"
    assert first_idx["indexed_chunk_count"] == 1
    assert first_idx["skipped"] is False

    second_idx = index_document_by_id(
        ingest_res.document_id, settings, embedding_model=embedder
    )
    assert second_idx["index_status"] == "indexed"
    assert second_idx["skipped"] is True

    version_row = get_version_by_id(settings.database_path, ingest_res.version_id)
    assert version_row is not None
    assert version_row["index_status"] == "indexed"
    assert version_row["indexed_chunk_count"] == 1


def test_automatic_indexing_on_upload_and_retry_via_duplicate_upload(tmp_path: Path) -> None:
    """Failed auto-indexing preserves processed doc and recovers on retry or re-upload."""
    settings = _make_settings(tmp_path)
    embedder = _KeywordEmbedder()
    content = b"Leave requests must be approved by the reporting manager."

    failing_embedder = _KeywordEmbedder()
    with patch.object(failing_embedder, "encode", side_effect=RuntimeError("Boom")):
        failed_res = ingest_stream(
            file_obj=io.BytesIO(content),
            raw_filename="approval.txt",
            settings=settings,
            auto_index=True,
            embedding_model=failing_embedder,
        )

    assert failed_res.status == "processed"
    assert failed_res.processing_status == "processed"
    assert failed_res.index_status == "failed"
    assert failed_res.indexed_chunk_count == 0

    # Incomplete/failed version must be excluded from retrieval
    results, _ = retrieve_relevant_chunks(
        "Who approves leave?", settings, embedding_model=embedder
    )
    assert results == []

    # Re-uploading identical content retries indexing and recovers
    retry_res = ingest_stream(
        file_obj=io.BytesIO(content),
        raw_filename="approval.txt",
        settings=settings,
        auto_index=True,
        embedding_model=embedder,
    )
    assert retry_res.status == "duplicate"
    assert retry_res.document_id == failed_res.document_id
    assert retry_res.index_status == "indexed"
    assert retry_res.indexed_chunk_count == 1


def test_missing_processed_json_and_partial_write_cleanup(tmp_path: Path) -> None:
    """Missing processed JSON and partial ChromaDB persistence mark indexing failed and clean up."""
    settings = _make_settings(tmp_path)
    embedder = _KeywordEmbedder()

    res = ingest_stream(
        file_obj=io.BytesIO(b"Sample text for partial write failure."),
        raw_filename="partial.txt",
        settings=settings,
        auto_index=False,
    )

    with patch("backend.app.retrieval.retriever.check_chunks_exist", return_value=False):
        with pytest.raises(RuntimeError, match="Vector verification failed"):
            index_document_version(res.version_id, settings, embedding_model=embedder)

    version_row = get_version_by_id(settings.database_path, res.version_id)
    assert version_row["index_status"] == "failed"

    client = get_persistent_client(settings.chroma_dir)
    col = init_vector_collection(
        client,
        settings.chroma_collection,
        embedding_model=settings.embedding_model,
        embedding_dimension=384,
    )
    assert count_chunks(col) == 0

    # Missing JSON test
    (settings.processed_dir / f"{res.version_id}.json").unlink()
    with pytest.raises(RuntimeError, match="Processed chunk data file could not be found"):
        index_document_version(res.version_id, settings, embedding_model=embedder)


def test_semantic_retrieval_filtering_topk_and_threshold(tmp_path: Path) -> None:
    """Retriever supports Top-K, document filtering, irrelevant filtering, and cosine scores."""
    settings = _make_settings(tmp_path, top_k=5, distance_threshold=0.5)
    embedder = _KeywordEmbedder()

    # Empty KB must not query ChromaDB
    with patch("backend.app.retrieval.retriever.search_chunks") as mock_search:
        empty_results, _ = retrieve_relevant_chunks(
            "How many paid leaves?", settings, embedding_model=embedder
        )
    assert empty_results == []
    mock_search.assert_not_called()

    doc_leave = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 24 paid leaves per year."),
        raw_filename="leave.txt",
        settings=settings,
        embedding_model=embedder,
    )
    doc_mgr = ingest_stream(
        file_obj=io.BytesIO(b"Reporting manager signs off on requests."),
        raw_filename="approval.txt",
        settings=settings,
        embedding_model=embedder,
    )

    leave_hits, latency = retrieve_relevant_chunks(
        "How many paid leaves?",
        settings,
        top_k=5,
        embedding_model=embedder,
    )
    assert latency >= 0.0
    assert len(leave_hits) == 1
    assert leave_hits[0].document_id == doc_leave.document_id
    assert leave_hits[0].cosine_distance == pytest.approx(0.0, abs=1e-5)
    assert leave_hits[0].cosine_similarity == pytest.approx(1.0, abs=1e-5)

    # Filtering to doc_mgr only excludes doc_leave
    filtered_hits, _ = retrieve_relevant_chunks(
        "How many paid leaves?",
        settings,
        document_ids=[doc_mgr.document_id],
        embedding_model=embedder,
        distance_threshold=None,
    )
    assert len(filtered_hits) == 1
    assert filtered_hits[0].document_id == doc_mgr.document_id

    # Irrelevant question filtered out by distance_threshold=0.5
    irrelevant_hits, _ = retrieve_relevant_chunks(
        "What is annual revenue?",
        settings,
        embedding_model=embedder,
    )
    assert irrelevant_hits == []
