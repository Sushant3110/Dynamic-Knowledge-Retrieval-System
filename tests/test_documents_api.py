"""Tests for FastAPI document upload, listing, detail, and chunk endpoints."""

import io
from pathlib import Path
from unittest.mock import patch

from docx import Document
from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.app.config import Settings
from backend.app.main import create_app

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


def _build_settings(
    tmp_path: Path,
    *,
    max_file_size_mb: int = 20,
    max_files_per_upload: int = 10,
    chunk_size: int = 220,
    chunk_overlap: int = 40,
) -> Settings:
    return Settings(
        _env_file=None,
        app_env="testing",
        embedding_model=LOCAL_TOKENIZER,
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
        max_file_size_mb=max_file_size_mb,
        max_files_per_upload=max_files_per_upload,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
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


def test_empty_document_list_and_unknown_document(tmp_path: Path) -> None:
    """GET /documents returns [] initially and unknown IDs return 404."""
    app = create_app(settings=_build_settings(tmp_path))

    with TestClient(app) as client:
        list_resp = client.get("/documents")
        assert list_resp.status_code == 200
        assert list_resp.json() == []

        detail_resp = client.get("/documents/does-not-exist")
        assert detail_resp.status_code == 404

        chunks_resp = client.get("/documents/does-not-exist/chunks")
        assert chunks_resp.status_code == 404


def test_single_and_multiple_file_upload_and_inspection(tmp_path: Path) -> None:
    """Upload PDF, TXT, DOCX, then inspect list, detail, and paginated chunks."""
    settings = _build_settings(tmp_path, chunk_size=20, chunk_overlap=5)
    app = create_app(settings=settings)

    long_txt = "\n".join(f"Line {i}: company policy detail number {i}." for i in range(1, 25))
    pdf_data = _pdf_bytes("Leave policy 2026 grants 24 paid leaves.")
    docx_data = _docx_bytes("Work from home guidelines 2026.")

    with TestClient(app) as client:
        single_resp = client.post(
            "/documents/upload",
            files=[("files", ("policy.pdf", pdf_data, "application/pdf"))],
        )
        assert single_resp.status_code == 200
        single_body = single_resp.json()
        assert single_body["total_files"] == 1
        assert single_body["successful"] == 1
        assert single_body["results"][0]["status"] == "processed"

        multi_resp = client.post(
            "/documents/upload",
            files=[
                ("files", ("handbook.txt", long_txt.encode("utf-8"), "text/plain")),
                (
                    "files",
                    (
                        "remote.docx",
                        docx_data,
                        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    ),
                ),
            ],
        )
        assert multi_resp.status_code == 200
        multi_body = multi_resp.json()
        assert multi_body["total_files"] == 2
        assert multi_body["successful"] == 2
        txt_doc_id = multi_body["results"][0]["document_id"]

        docs_resp = client.get("/documents")
        assert docs_resp.status_code == 200
        docs = docs_resp.json()
        assert len(docs) == 3

        detail_resp = client.get(f"/documents/{txt_doc_id}")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()
        assert detail["document_id"] == txt_doc_id
        assert len(detail["versions"]) == 1
        assert detail["versions"][0]["version_number"] == 1

        page1 = client.get(f"/documents/{txt_doc_id}/chunks?limit=2&offset=0")
        page2 = client.get(f"/documents/{txt_doc_id}/chunks?limit=2&offset=2")
        assert page1.status_code == 200
        assert page2.status_code == 200
        p1_data = page1.json()
        p2_data = page2.json()
        assert p1_data["total_chunks"] > 2
        assert len(p1_data["chunks"]) == 2
        assert p1_data["chunks"][0]["chunk_index"] == 1
        assert p2_data["chunks"][0]["chunk_index"] == 3


def test_upload_validation_and_mixed_batch_outcomes(tmp_path: Path) -> None:
    """Mixed batch handles valid, duplicate, unsupported, empty, unsafe, and corrupted files."""
    app = create_app(settings=_build_settings(tmp_path))
    valid_bytes = b"Unique policy text for mixed batch test."

    with TestClient(app) as client:
        # Initial valid upload
        first = client.post(
            "/documents/upload",
            files=[("files", ("base.txt", valid_bytes, "text/plain"))],
        )
        assert first.status_code == 200
        assert first.json()["successful"] == 1

        # Mixed batch: duplicate + unsupported + empty + unsafe + corrupted + valid new
        mixed = client.post(
            "/documents/upload",
            files=[
                ("files", ("base_copy.txt", valid_bytes, "text/plain")),
                ("files", ("script.exe", b"binary", "application/octet-stream")),
                ("files", ("empty.txt", b"", "text/plain")),
                ("files", ("../../traversal.txt", b"evil", "text/plain")),
                ("files", ("broken.pdf", b"%PDF-1.4\nbroken", "application/pdf")),
                ("files", ("fresh.txt", b"Fresh policy document.", "text/plain")),
            ],
        )
        assert mixed.status_code == 200
        body = mixed.json()
        assert body["total_files"] == 6
        assert body["successful"] == 1
        assert body["duplicates"] == 1
        assert body["failed"] == 4
        assert [r["status"] for r in body["results"]] == [
            "duplicate",
            "failed",
            "failed",
            "failed",
            "failed",
            "processed",
        ]


def test_oversized_file_and_too_many_files_rejected(tmp_path: Path) -> None:
    """Oversized files fail cleanly and requests over MAX_FILES_PER_UPLOAD return HTTP 400."""
    settings = _build_settings(tmp_path, max_file_size_mb=1, max_files_per_upload=2)
    app = create_app(settings=settings)
    oversized = b"a" * (1024 * 1024 + 10)

    with TestClient(app) as client:
        oversize_resp = client.post(
            "/documents/upload",
            files=[("files", ("big.txt", oversized, "text/plain"))],
        )
        assert oversize_resp.status_code == 200
        assert oversize_resp.json()["failed"] == 1
        assert "maximum allowed size" in oversize_resp.json()["results"][0]["message"]

        too_many_resp = client.post(
            "/documents/upload",
            files=[
                ("files", ("1.txt", b"one", "text/plain")),
                ("files", ("2.txt", b"two", "text/plain")),
                ("files", ("3.txt", b"three", "text/plain")),
            ],
        )
        assert too_many_resp.status_code == 400
        assert "Too many files uploaded" in too_many_resp.json()["detail"]
