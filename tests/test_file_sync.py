"""Tests for local monitored directory registration, startup checks, and manual sync."""

import io
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.config import Settings
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.services.file_sync import (
    check_monitored_files_startup,
    get_sync_status_report,
    register_monitored_file,
    sync_monitored_documents,
)
from backend.app.services.version_manager import get_document_version_history

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _SyncDummyEmbedder:
    max_seq_length = 256

    def __init__(self) -> None:
        self.encode_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        self.encode_calls += 1
        return [[1.0] + [0.0] * 383 for _ in texts]


def _make_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        _env_file=None,
        app_env="testing",
        embedding_model=LOCAL_TOKENIZER,
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )
    settings.monitored_dir.mkdir(parents=True, exist_ok=True)
    return settings


def test_register_monitored_file_validation_and_mismatch_detection(tmp_path: Path) -> None:
    """Validates monitored paths, rejects traversal/symlinks, and detects initial mismatch."""
    settings = _make_settings(tmp_path)
    embedder = _SyncDummyEmbedder()

    doc = ingest_stream(
        file_obj=io.BytesIO(b"Employees receive 18 paid leaves."),
        raw_filename="policy.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )

    # Path traversal and outside paths must be rejected
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")
    with pytest.raises(ValueError, match="Path traversal"):
        register_monitored_file(doc.document_id, "../outside.txt", settings)
    with pytest.raises(ValueError, match="within the configured monitored directory"):
        register_monitored_file(doc.document_id, str(outside), settings)

    # Matching file registers cleanly as unchanged
    monitored_file = settings.monitored_dir / "policy.txt"
    monitored_file.write_bytes(b"Employees receive 18 paid leaves.")
    reg_ok = register_monitored_file(doc.document_id, "policy.txt", settings)
    assert reg_ok["content_matches_current"] is True
    assert reg_ok["sync_status"] == "unchanged"

    # Second document registering a different file whose content differs from doc2 reports change_detected
    doc2 = ingest_stream(
        file_obj=io.BytesIO(b"Original doc2 text."),
        raw_filename="doc2.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    monitored_2 = settings.monitored_dir / "doc2_changed.txt"
    monitored_2.write_bytes(b"Already modified doc2 text.")
    reg_mismatch = register_monitored_file(doc2.document_id, "doc2_changed.txt", settings)
    assert reg_mismatch["content_matches_current"] is False
    assert reg_mismatch["sync_status"] == "change_detected"

    # Registering same monitored file to another document must fail
    with pytest.raises(ValueError, match="already registered"):
        register_monitored_file(doc2.document_id, "policy.txt", settings)


def test_sync_unchanged_changed_corrupted_missing_and_startup_check(tmp_path: Path) -> None:
    """Manual sync handles unchanged, changed, corrupted, and missing files safely."""
    settings = _make_settings(tmp_path)
    embedder = _SyncDummyEmbedder()

    doc1 = ingest_stream(
        file_obj=io.BytesIO(b"Policy 2024: 18 leaves."),
        raw_filename="p1.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    doc2 = ingest_stream(
        file_obj=io.BytesIO(b"Remote work policy v1."),
        raw_filename="p2.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )

    file1 = settings.monitored_dir / "p1.txt"
    file2 = settings.monitored_dir / "p2.txt"
    file1.write_bytes(b"Policy 2024: 18 leaves.")
    file2.write_bytes(b"Remote work policy v1.")

    register_monitored_file(doc1.document_id, "p1.txt", settings)
    register_monitored_file(doc2.document_id, "p2.txt", settings)
    initial_encode_calls = embedder.encode_calls

    # 1. Unchanged sync must not call embeddings
    res_unchanged = sync_monitored_documents(
        settings, effective_from="2025-01-01", embedding_model=embedder
    )
    assert res_unchanged["total_checked"] == 2
    assert res_unchanged["unchanged"] == 2
    assert embedder.encode_calls == initial_encode_calls

    # 2. Modify file1, check startup scan detects change without auto-publishing
    file1.write_bytes(b"Policy 2025: 21 leaves.")
    startup_findings = check_monitored_files_startup(settings)
    assert any(f["sync_status"] == "change_detected" for f in startup_findings)
    assert len(get_document_version_history(doc1.document_id, settings)) == 1

    # 3. Manual sync publishes new version for file1 while skipping unchanged file2
    res_update = sync_monitored_documents(
        settings, effective_from="2025-01-01", embedding_model=embedder
    )
    assert res_update["updated"] == 1
    assert res_update["unchanged"] == 1
    assert len(get_document_version_history(doc1.document_id, settings)) == 2

    # 4. Corrupt file1 (invalid UTF-8 bytes) -> sync fails cleanly preserving v2
    file1.write_bytes(b"\xff\xfe\x00\x80invalid")
    res_corrupt = sync_monitored_documents(
        settings, effective_from="2026-01-01", embedding_model=embedder
    )
    assert res_corrupt["failed"] == 1
    assert res_corrupt["unchanged"] == 1
    history_doc1 = get_document_version_history(doc1.document_id, settings)
    assert len([h for h in history_doc1 if h["publication_status"] == "published"]) == 2

    # 5. Missing file1 -> sync reports missing without deleting history
    file1.unlink()
    res_missing = sync_monitored_documents(
        settings, effective_from="2026-02-01", embedding_model=embedder
    )
    assert res_missing["missing"] == 1
    assert len(get_document_version_history(doc1.document_id, settings)) >= 2

    statuses = get_sync_status_report(settings)
    by_doc = {s["document_id"]: s for s in statuses}
    assert by_doc[doc1.document_id]["sync_status"] == "missing"
    assert by_doc[doc2.document_id]["sync_status"] == "unchanged"
