"""Tests for SHA-256 change detection and historical content reactivation."""

import io
from pathlib import Path
from unittest.mock import MagicMock

from backend.app.config import Settings
from backend.app.ingestion.pipeline import calculate_sha256_bytes, ingest_stream
from backend.app.services.version_manager import (
    create_new_version_from_stream,
    get_document_version_history,
)

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _CountingEmbedder:
    max_seq_length = 256

    def __init__(self) -> None:
        self.encode_calls = 0

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        self.encode_calls += 1
        return [[1.0] + [0.0] * 383 for _ in texts]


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


def test_unchanged_and_renamed_content_skip_embedding_generation(tmp_path: Path) -> None:
    """Identical content (even with a different filename) skips processing and embedding."""
    settings = _make_settings(tmp_path)
    embedder = _CountingEmbedder()
    content_v1 = b"Employees receive 18 paid leaves annually."

    v1 = ingest_stream(
        file_obj=io.BytesIO(content_v1),
        raw_filename="leave_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    assert embedder.encode_calls == 1

    # Same content under a different filename must be treated as unchanged
    unchanged = create_new_version_from_stream(
        document_id=v1.document_id,
        file_obj=io.BytesIO(content_v1),
        raw_filename="renamed_leave_policy.txt",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    assert unchanged["status"] == "unchanged"
    assert embedder.encode_calls == 1
    assert len(get_document_version_history(v1.document_id, settings)) == 1

    # Changed content under the same filename creates Version 2
    changed = create_new_version_from_stream(
        document_id=v1.document_id,
        file_obj=io.BytesIO(b"Employees receive 21 paid leaves annually."),
        raw_filename="leave_2024.txt",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    assert changed["status"] == "published"
    assert changed["version_number"] == 2
    assert embedder.encode_calls == 2


def test_legitimate_historical_content_reactivation_a_b_a(tmp_path: Path) -> None:
    """Version 3 can legitimately reuse Version 1 content when effective period changes."""
    settings = _make_settings(tmp_path)
    embedder = _CountingEmbedder()
    content_a = b"Policy rule A: 18 paid leaves."
    content_b = b"Policy rule B: 21 paid leaves."

    v1 = ingest_stream(
        file_obj=io.BytesIO(content_a),
        raw_filename="policy_v1.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    v2 = create_new_version_from_stream(
        document_id=v1.document_id,
        file_obj=io.BytesIO(content_b),
        raw_filename="policy_v2.txt",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    v3 = create_new_version_from_stream(
        document_id=v1.document_id,
        file_obj=io.BytesIO(content_a),
        raw_filename="policy_v3_reverted.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )

    assert v2["status"] == "published"
    assert v3["status"] == "published"
    assert v3["version_number"] == 3
    history = get_document_version_history(v1.document_id, settings)
    assert len(history) == 3
    assert history[0]["content_hash"] == history[2]["content_hash"] == calculate_sha256_bytes(content_a)
