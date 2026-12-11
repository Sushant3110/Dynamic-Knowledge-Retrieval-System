"""Tests for logical document version creation, historical preservation, and publication safety."""

from concurrent.futures import ThreadPoolExecutor
import io
import math
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.config import Settings
from backend.app.database import get_version_by_id, init_database, save_document_and_version
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.retriever import retrieve_relevant_chunks
from backend.app.retrieval.vector_store import (
    check_chunks_exist,
    get_persistent_client,
    init_vector_collection,
)
from backend.app.services.version_manager import (
    create_new_version_from_stream,
    get_current_version_with_warnings,
    get_document_version_history,
    reconcile_legacy_publications,
    retry_version_indexing_and_publish,
)

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _DeterministicEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "18" in lower:
                vec[0] = 1.0
            elif "21" in lower:
                vec[1] = 1.0
            elif "24" in lower:
                vec[2] = 1.0
            else:
                vec[3] = 1.0
            vec[4] = 0.5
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


def test_multiple_versions_preserve_doc_id_files_chunks_and_vectors(tmp_path: Path) -> None:
    """Creating multiple versions preserves document_id, snapshots, chunks, and vectors."""
    settings = _make_settings(tmp_path)
    embedder = _DeterministicEmbedder()

    v1 = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 18 paid leaves annually."),
        raw_filename="leave_policy_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    assert v1.status == "processed"
    assert v1.publication_status == "published"
    doc_id = v1.document_id

    v2 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"Employees receive 21 paid leaves annually."),
        raw_filename="leave_policy_2025.txt",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    v3 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"Employees receive 24 paid leaves annually."),
        raw_filename="updated_leave_policy.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )

    assert v2["status"] == "published"
    assert v3["status"] == "published"
    assert len({v1.version_id, v2["version_id"], v3["version_id"]}) == 3
    assert [v2["version_number"], v3["version_number"]] == [2, 3]

    history = get_document_version_history(doc_id, settings, as_of_date="2026-12-11")
    assert len(history) == 3
    assert [h["original_filename"] for h in history] == [
        "leave_policy_2024.txt",
        "leave_policy_2025.txt",
        "updated_leave_policy.txt",
    ]
    assert [h["is_currently_applicable"] for h in history] == [False, False, True]

    # All historical raw snapshots, processed JSONs, and ChromaDB vectors remain intact
    client = get_persistent_client(settings.chroma_dir)
    col = init_vector_collection(
        client,
        settings.chroma_collection,
        embedding_model=settings.embedding_model,
        embedding_dimension=384,
    )
    for vid in [v1.version_id, v2["version_id"], v3["version_id"]]:
        assert (settings.upload_dir / f"{vid}.txt").is_file()
        assert (settings.processed_dir / f"{vid}.json").is_file()
        assert check_chunks_exist(col, [f"{vid}-0001"]) is True


def test_publication_safety_on_extraction_embedding_chroma_and_sqlite_failures(
    tmp_path: Path,
) -> None:
    """Failures at any stage preserve prior published versions and exclude failed versions."""
    settings = _make_settings(tmp_path)
    embedder = _DeterministicEmbedder()

    v1 = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 18 paid leaves annually."),
        raw_filename="policy_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    doc_id = v1.document_id

    # 1. Extraction failure (empty/corrupted PDF)
    v2_extract_fail = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"%PDF-1.4\nbroken"),
        raw_filename="corrupt.pdf",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    assert v2_extract_fail["status"] == "failed"
    assert v2_extract_fail["processing_status"] == "failed"
    assert v2_extract_fail["publication_status"] == "failed"

    # 2. Embedding failure (preserves processed JSON for retry!)
    failing_embedder = _DeterministicEmbedder()
    with patch.object(failing_embedder, "encode", side_effect=RuntimeError("Embed boom")):
        v3_embed_fail = create_new_version_from_stream(
            document_id=doc_id,
            file_obj=io.BytesIO(b"Employees receive 21 paid leaves annually."),
            raw_filename="policy_2025.txt",
            effective_from="2025-01-01",
            settings=settings,
            embedding_model=failing_embedder,
        )
    assert v3_embed_fail["status"] == "failed"
    assert v3_embed_fail["processing_status"] == "processed"
    assert v3_embed_fail["index_status"] == "failed"
    assert v3_embed_fail["publication_status"] == "failed"

    # 3. Partial ChromaDB write failure
    with patch("backend.app.retrieval.retriever.check_chunks_exist", return_value=False):
        v4_chroma_fail = create_new_version_from_stream(
            document_id=doc_id,
            file_obj=io.BytesIO(b"Employees receive 24 paid leaves annually."),
            raw_filename="policy_2026.txt",
            effective_from="2026-01-01",
            settings=settings,
            embedding_model=embedder,
        )
    assert v4_chroma_fail["status"] == "failed"
    assert v4_chroma_fail["publication_status"] == "failed"

    # 4. SQLite publication failure
    with patch(
        "backend.app.services.version_manager.publish_version_in_db",
        side_effect=RuntimeError("SQLite error"),
    ):
        v5_pub_fail = create_new_version_from_stream(
            document_id=doc_id,
            file_obj=io.BytesIO(b"Employees receive 25 paid leaves annually."),
            raw_filename="policy_2026_b.txt",
            effective_from="2026-02-01",
            settings=settings,
            embedding_model=embedder,
        )
    assert v5_pub_fail["status"] == "failed"
    assert v5_pub_fail["publication_status"] == "failed"

    # Version 1 remains active & retrievable, with warning about newer failed updates
    current_info = get_current_version_with_warnings(
        doc_id, settings, as_of_date="2026-12-11"
    )
    assert current_info["current_version"]["version_id"] == v1.version_id
    assert any("failed" in w.lower() for w in current_info["warnings"])

    hits, _ = retrieve_relevant_chunks(
        "How many paid leaves?",
        settings,
        as_of_date="2026-12-11",
        embedding_model=embedder,
        distance_threshold=None,
    )
    assert [h.version_id for h in hits] == [v1.version_id]

    # Retry failed v3 indexing & publication succeeds
    retried = retry_version_indexing_and_publish(
        doc_id, v3_embed_fail["version_id"], settings, embedding_model=embedder
    )
    assert retried["index_status"] == "indexed"
    assert retried["publication_status"] == "published"


def test_concurrent_identical_version_updates_do_not_duplicate(tmp_path: Path) -> None:
    """Simultaneous identical version uploads to one document create only one published version."""
    settings = _make_settings(tmp_path)
    embedder = _DeterministicEmbedder()

    v1 = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 18 paid leaves annually."),
        raw_filename="policy_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )

    def upload_v2(_idx: int):
        try:
            return create_new_version_from_stream(
                document_id=v1.document_id,
                file_obj=io.BytesIO(b"Employees receive 21 paid leaves annually."),
                raw_filename="policy_2025.txt",
                effective_from="2025-01-01",
                settings=settings,
                embedding_model=embedder,
            )
        except ValueError as exc:
            return {"status": "rejected", "message": str(exc)}

    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes = list(pool.map(upload_v2, range(3)))

    published = [o for o in outcomes if o["status"] == "published"]
    assert len(published) == 1
    history = get_document_version_history(v1.document_id, settings)
    assert len([h for h in history if h["publication_status"] == "published"]) == 2


def test_reconcile_legacy_phase2_publications(tmp_path: Path) -> None:
    """Legacy Phase 2 processed+indexed rows become published only after vector verification."""
    settings = _make_settings(tmp_path)
    init_database(settings.database_path)
    embedder = _DeterministicEmbedder()

    res = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 24 paid leaves annually."),
        raw_filename="legacy.txt",
        settings=settings,
        auto_index=True,
        embedding_model=embedder,
    )
    # Simulate a pre-Phase-3 row with publication_status='pending' and indexed_at set
    from backend.app.database import get_connection

    with get_connection(settings.database_path) as conn:
        conn.execute(
            "UPDATE document_versions SET publication_status = 'pending', published_at = NULL WHERE version_id = ?;",
            (res.version_id,),
        )

    reconciled = reconcile_legacy_publications(settings)
    assert reconciled == 1
    row = get_version_by_id(settings.database_path, res.version_id)
    assert row["publication_status"] == "published"
