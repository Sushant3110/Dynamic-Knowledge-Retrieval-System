"""Tests for the end-to-end document ingestion pipeline."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

from docx import Document
import pymupdf
import pytest

from backend.app.config import Settings
from backend.app.database import get_connection, init_database, save_document_and_version
from backend.app.ingestion.pipeline import calculate_sha256_bytes, ingest_stream

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _DummyEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        return [[1.0] + [0.0] * 383 for _ in texts]


@pytest.fixture(autouse=True)
def _mock_offline_embedder():
    with patch(
        "backend.app.retrieval.embeddings.get_embedding_model",
        return_value=_DummyEmbedder(),
    ):
        yield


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


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _docx_bytes(text: str) -> bytes:
    doc = Document()
    doc.add_paragraph(text)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_ingest_pdf_txt_and_docx_files(tmp_path: Path) -> None:
    """PDF, TXT, and DOCX documents ingest cleanly and persist files and SQLite rows."""
    settings = _make_settings(tmp_path)
    pdf_data = _pdf_bytes("Leave Policy 2026: 24 paid leaves.")
    txt_data = "Employee Handbook\n\nRemote work policy updated for 2026.".encode("utf-8")
    docx_data = _docx_bytes("Benefits summary for full-time staff.")

    res_pdf = ingest_stream(
        file_obj=io.BytesIO(pdf_data), raw_filename="policy.pdf", settings=settings
    )
    res_txt = ingest_stream(
        file_obj=io.BytesIO(txt_data), raw_filename="handbook.txt", settings=settings
    )
    res_docx = ingest_stream(
        file_obj=io.BytesIO(docx_data), raw_filename="benefits.docx", settings=settings
    )

    for res, raw_bytes, ext in [
        (res_pdf, pdf_data, "pdf"),
        (res_txt, txt_data, "txt"),
        (res_docx, docx_data, "docx"),
    ]:
        assert res.status == "processed"
        assert res.document_id is not None
        assert res.version_id is not None
        assert res.version_number == 1
        assert res.chunk_count >= 1

        stored_file = settings.upload_dir / f"{res.version_id}.{ext}"
        processed_json = settings.processed_dir / f"{res.version_id}.json"
        assert stored_file.is_file()
        assert stored_file.read_bytes() == raw_bytes
        assert processed_json.is_file()

        payload = json.loads(processed_json.read_text(encoding="utf-8"))
        assert payload["document_id"] == res.document_id
        assert payload["version_id"] == res.version_id
        assert payload["content_hash"] == hashlib.sha256(raw_bytes).hexdigest()
        assert len(payload["chunks"]) == res.chunk_count
        assert payload["chunks"][0]["chunk_id"] == f"{res.version_id}-0001"


def test_sha256_hash_and_duplicate_detection(tmp_path: Path) -> None:
    """Identical bytes under same or different filenames trigger duplicate detection."""
    settings = _make_settings(tmp_path)
    content = b"Employee Leave Policy 2026: 24 paid leaves."
    renamed_content = b"Employee Leave Policy 2026: 24 paid leaves."

    assert calculate_sha256_bytes(content) == calculate_sha256_bytes(renamed_content)
    assert calculate_sha256_bytes(content) != calculate_sha256_bytes(b"Different content")

    first = ingest_stream(
        file_obj=io.BytesIO(content), raw_filename="leave_2026.txt", settings=settings
    )
    same_name_dup = ingest_stream(
        file_obj=io.BytesIO(content), raw_filename="leave_2026.txt", settings=settings
    )
    diff_name_dup = ingest_stream(
        file_obj=io.BytesIO(renamed_content),
        raw_filename="leave_2026_copy.txt",
        settings=settings,
    )

    assert first.status == "processed"
    assert same_name_dup.status == "duplicate"
    assert same_name_dup.version_id == first.version_id
    assert diff_name_dup.status == "duplicate"
    assert diff_name_dup.document_id == first.document_id
    assert diff_name_dup.version_id == first.version_id
    assert len(list(settings.processed_dir.glob("*.json"))) == 1


def test_different_content_same_filename_creates_separate_record(tmp_path: Path) -> None:
    """Different content uploaded with the same filename is not treated as duplicate."""
    settings = _make_settings(tmp_path)

    first = ingest_stream(
        file_obj=io.BytesIO(b"Policy version 2025: 21 paid leaves."),
        raw_filename="policy.txt",
        settings=settings,
    )
    second = ingest_stream(
        file_obj=io.BytesIO(b"Policy version 2026: 24 paid leaves."),
        raw_filename="policy.txt",
        settings=settings,
    )

    assert first.status == "processed"
    assert second.status == "processed"
    assert second.document_id != first.document_id
    assert second.version_id != first.version_id


def test_failed_ingestion_cleans_up_files_and_does_not_mark_success(tmp_path: Path) -> None:
    """If persistence fails midway, no stored file, processed JSON, or DB record remains."""
    settings = _make_settings(tmp_path)
    content = b"Valid text content that fails during SQLite write."

    with patch(
        "backend.app.ingestion.pipeline.save_document_and_version",
        side_effect=RuntimeError("Simulated DB error"),
    ):
        result = ingest_stream(
            file_obj=io.BytesIO(content), raw_filename="fail.txt", settings=settings
        )

    assert result.status == "failed"
    assert list(settings.upload_dir.iterdir()) == []
    assert list(settings.processed_dir.iterdir()) == []

    with get_connection(settings.database_path) as conn:
        count = conn.execute("SELECT COUNT(*) FROM document_versions;").fetchone()[0]
        assert count == 0


def test_retry_after_previously_failed_record_succeeds(tmp_path: Path) -> None:
    """A previously failed version row in SQLite must not block retrying the same content."""
    settings = _make_settings(tmp_path)
    init_database(settings.database_path)
    content = b"Retryable document content."
    content_hash = calculate_sha256_bytes(content)

    save_document_and_version(
        settings.database_path,
        document_id="failed-doc",
        title="retry",
        created_at="2026-01-01T00:00:00+00:00",
        version_id="failed-ver",
        version_number=1,
        original_filename="retry.txt",
        file_type="txt",
        file_size=len(content),
        content_hash=content_hash,
        stored_file_path=str(settings.upload_dir / "failed-ver.txt"),
        processed_file_path=None,
        uploaded_at="2026-01-01T00:00:00+00:00",
        processing_status="failed",
        chunk_count=0,
        error_message="Earlier error",
    )

    retried = ingest_stream(
        file_obj=io.BytesIO(content), raw_filename="retry.txt", settings=settings
    )

    assert retried.status == "processed"
    assert retried.version_id != "failed-ver"


def test_concurrent_duplicate_uploads_produce_one_processed_record(tmp_path: Path) -> None:
    """Concurrent uploads of identical content allow only one processed record."""
    settings = _make_settings(tmp_path)
    content = b"Concurrent policy text content for duplicate protection test."

    def upload_once(idx: int):
        return ingest_stream(
            file_obj=io.BytesIO(content),
            raw_filename=f"concurrent_{idx}.txt",
            settings=settings,
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(upload_once, range(4)))

    statuses = [o.status for o in outcomes]
    assert statuses.count("processed") == 1
    assert statuses.count("duplicate") == 3
    assert len(list(settings.processed_dir.glob("*.json"))) == 1
