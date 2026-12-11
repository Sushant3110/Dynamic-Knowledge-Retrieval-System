"""Document ingestion pipeline coordinating validation, hashing, extraction, chunking, and storage."""

from datetime import date, datetime, timezone
import hashlib
import json
import logging
import os
from pathlib import Path
import shutil
import threading
from typing import Any, BinaryIO, Callable
import uuid

from backend.app.config import Settings, ensure_data_directories
from backend.app.database import (
    get_processed_version_by_hash,
    init_database,
    mark_version_publication_failed,
    publish_version_in_db,
    save_document_and_version,
)
from backend.app.ingestion.chunking import chunk_extracted_units
from backend.app.ingestion.extractors import extract_document
from backend.app.retrieval.retriever import index_document_version
from backend.app.schemas.documents import DocumentUploadItemResult

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {"pdf", "txt", "docx"}
STREAM_CHUNK_BYTES = 65536

_HASH_LOCKS_GUARD = threading.Lock()
_HASH_LOCKS: dict[str, threading.Lock] = {}


def _get_hash_lock(content_hash: str) -> threading.Lock:
    """Return a per-content-hash threading lock to guard duplicate registration."""
    with _HASH_LOCKS_GUARD:
        if content_hash not in _HASH_LOCKS:
            _HASH_LOCKS[content_hash] = threading.Lock()
        return _HASH_LOCKS[content_hash]


def validate_filename(raw_filename: str | None) -> tuple[str, str]:
    """Validate an uploaded filename against traversal attempts and extension rules.

    Returns `(safe_filename, file_type)` where `file_type` is one of `pdf`, `txt`, `docx`.
    """
    if not raw_filename or not raw_filename.strip():
        raise ValueError("Uploaded file is missing a filename.")

    filename = raw_filename.strip()
    if (
        "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or ".." in filename
        or ":" in filename
        or Path(filename).name != filename
    ):
        raise ValueError("Unsafe or invalid filename.")

    suffix = Path(filename).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '.{suffix or 'unknown'}'. "
            "Supported formats are: .pdf, .txt, .docx."
        )

    return filename, suffix


def _resolve_initial_effective_date(raw_date: str | None) -> tuple[str, bool]:
    """Validate an optional YYYY-MM-DD effective date or default to local today."""
    if raw_date is None or not raw_date.strip():
        return date.today().isoformat(), True
    cleaned = raw_date.strip()
    if len(cleaned) != 10:
        raise ValueError("effective_from must use strict YYYY-MM-DD format.")
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid effective_from date '{cleaned}'. Expected YYYY-MM-DD."
        ) from exc
    return parsed.isoformat(), False


def calculate_sha256_bytes(data: bytes) -> str:
    """Calculate the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _stream_to_temp_and_hash(
    file_obj: BinaryIO,
    temp_path: Path,
    max_file_size_bytes: int,
) -> tuple[int, str]:
    """Stream file data to a temporary path while enforcing size limits and hashing."""
    hasher = hashlib.sha256()
    total_bytes = 0

    with temp_path.open("wb") as out_file:
        while True:
            chunk = file_obj.read(STREAM_CHUNK_BYTES)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_file_size_bytes:
                raise ValueError(
                    f"File exceeds the maximum allowed size of "
                    f"{max_file_size_bytes // (1024 * 1024)} MB."
                )
            hasher.update(chunk)
            out_file.write(chunk)

    if total_bytes == 0:
        raise ValueError("Uploaded file is empty.")

    return total_bytes, hasher.hexdigest()


def _safe_remove(path: Path | None) -> None:
    """Remove a temporary or incomplete file if it exists."""
    if path is None:
        return
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.warning("Failed to clean up file %s: %s", path, exc)


def _write_processed_json(processed_path: Path, payload: dict) -> None:
    """Atomically write processed document metadata and chunks to UTF-8 JSON."""
    tmp_json_path = processed_path.with_suffix(".json.tmp")
    try:
        with tmp_json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_json_path, processed_path)
    except Exception:
        _safe_remove(tmp_json_path)
        raise


def ingest_stream(
    *,
    file_obj: BinaryIO,
    raw_filename: str | None,
    settings: Settings,
    effective_from: str | None = None,
    token_counter: Callable[[str], int] | None = None,
    auto_index: bool = True,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
) -> DocumentUploadItemResult:
    """Run the full ingestion, indexing, and safe publication pipeline for a new document."""
    display_name = (raw_filename or "").strip() or "<unnamed>"
    logger.info("Document processing started: filename='%s'", display_name)

    try:
        filename, file_type = validate_filename(raw_filename)
        iso_effective, eff_inferred = _resolve_initial_effective_date(effective_from)
    except ValueError as exc:
        logger.warning("File validation failed for '%s': %s", display_name, exc)
        return DocumentUploadItemResult(
            filename=display_name,
            status="failed",
            processing_status="failed",
            index_status="pending",
            publication_status="failed",
            message=str(exc),
        )

    ensure_data_directories(settings)
    init_database(settings.database_path)

    temp_upload_path = settings.upload_dir / f".tmp_{uuid.uuid4().hex}.{file_type}"
    stored_file_path: Path | None = None
    processed_file_path: Path | None = None

    try:
        file_size, content_hash = _stream_to_temp_and_hash(
            file_obj=file_obj,
            temp_path=temp_upload_path,
            max_file_size_bytes=settings.max_file_size_bytes,
        )

        hash_lock = _get_hash_lock(content_hash)
        with hash_lock:
            existing = get_processed_version_by_hash(settings.database_path, content_hash)
            if existing is not None:
                logger.info(
                    "Duplicate content detected for '%s' (matches version_id=%s)",
                    filename,
                    existing["version_id"],
                )
                existing_index_status = existing.get("index_status") or "pending"
                existing_pub_status = existing.get("publication_status") or "pending"
                existing_indexed_count = int(existing.get("indexed_chunk_count") or 0)
                if auto_index and (
                    existing_index_status != "indexed"
                    or existing_pub_status != "published"
                ):
                    try:
                        idx_res = index_document_version(
                            existing["version_id"],
                            settings,
                            chroma_client=chroma_client,
                            embedding_model=embedding_model,
                        )
                        publish_version_in_db(
                            settings.database_path,
                            document_id=existing["document_id"],
                            version_id=existing["version_id"],
                            published_at=datetime.now(timezone.utc).isoformat(),
                        )
                        return DocumentUploadItemResult(
                            filename=filename,
                            document_id=existing["document_id"],
                            version_id=existing["version_id"],
                            version_number=existing["version_number"],
                            effective_from=existing.get("effective_from"),
                            status="duplicate",
                            processing_status="processed",
                            index_status=idx_res["index_status"],
                            publication_status="published",
                            chunk_count=existing["chunk_count"],
                            indexed_chunk_count=idx_res["indexed_chunk_count"],
                            message=(
                                f"Identical content already existed (original file: "
                                f"'{existing['original_filename']}'); vector indexing retried and published."
                            ),
                        )
                    except Exception as idx_exc:
                        mark_version_publication_failed(
                            settings.database_path,
                            existing["version_id"],
                            error_message=str(idx_exc),
                        )
                        return DocumentUploadItemResult(
                            filename=filename,
                            document_id=existing["document_id"],
                            version_id=existing["version_id"],
                            version_number=existing["version_number"],
                            effective_from=existing.get("effective_from"),
                            status="duplicate",
                            processing_status="processed",
                            index_status="failed",
                            publication_status="failed",
                            chunk_count=existing["chunk_count"],
                            indexed_chunk_count=0,
                            message=(
                                f"Identical content already exists (original file: "
                                f"'{existing['original_filename']}'), and vector indexing retry failed: {idx_exc}"
                            ),
                        )

                return DocumentUploadItemResult(
                    filename=filename,
                    document_id=existing["document_id"],
                    version_id=existing["version_id"],
                    version_number=existing["version_number"],
                    effective_from=existing.get("effective_from"),
                    status="duplicate",
                    processing_status="processed",
                    index_status=existing_index_status,
                    publication_status=existing_pub_status,
                    chunk_count=existing["chunk_count"],
                    indexed_chunk_count=existing_indexed_count,
                    message=(
                        f"Identical content already exists (original file: "
                        f"'{existing['original_filename']}')."
                    ),
                )

            extraction = extract_document(temp_upload_path, file_type, filename)

            document_id = uuid.uuid4().hex
            version_id = uuid.uuid4().hex
            version_number = 1
            uploaded_at = datetime.now(timezone.utc).isoformat()
            title = Path(filename).stem

            chunks = chunk_extracted_units(
                extraction.units,
                document_id=document_id,
                version_id=version_id,
                version_number=version_number,
                original_filename=filename,
                file_type=file_type,
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                embedding_model=settings.embedding_model,
                token_counter=token_counter,
            )
            if not chunks:
                raise ValueError(
                    "Document contains no usable text chunks after preprocessing."
                )

            stored_file_path = settings.upload_dir / f"{version_id}.{file_type}"
            processed_file_path = settings.processed_dir / f"{version_id}.json"

            if stored_file_path.exists() or processed_file_path.exists():
                raise RuntimeError("Generated file identifier collision detected.")

            shutil.move(str(temp_upload_path), str(stored_file_path))

            chunk_dicts = []
            for chunk in chunks:
                item = chunk.model_dump()
                item["effective_from"] = iso_effective
                chunk_dicts.append(item)

            processed_payload = {
                "document_id": document_id,
                "version_id": version_id,
                "version_number": version_number,
                "title": title,
                "original_filename": filename,
                "file_type": file_type,
                "file_size": file_size,
                "content_hash": content_hash,
                "effective_from": iso_effective,
                "uploaded_at": uploaded_at,
                "stored_file_path": str(stored_file_path),
                "processed_file_path": str(processed_file_path),
                "processing_status": "processed",
                "chunk_count": len(chunks),
                "warnings": extraction.warnings,
                "chunks": chunk_dicts,
            }
            _write_processed_json(processed_file_path, processed_payload)

            save_document_and_version(
                settings.database_path,
                document_id=document_id,
                title=title,
                created_at=uploaded_at,
                version_id=version_id,
                version_number=version_number,
                original_filename=filename,
                file_type=file_type,
                file_size=file_size,
                content_hash=content_hash,
                stored_file_path=str(stored_file_path),
                processed_file_path=str(processed_file_path),
                uploaded_at=uploaded_at,
                processing_status="processed",
                chunk_count=len(chunks),
                error_message=None,
                index_status="pending",
                effective_from=iso_effective,
                effective_date_inferred=eff_inferred,
                publication_status="pending",
                published_at=None,
                update_source="upload",
            )

            logger.info(
                "Document processing completed: filename='%s', version_id=%s, chunks=%d",
                filename,
                version_id,
                len(chunks),
            )

            if not auto_index:
                return DocumentUploadItemResult(
                    filename=filename,
                    document_id=document_id,
                    version_id=version_id,
                    version_number=version_number,
                    effective_from=iso_effective,
                    status="processed",
                    processing_status="processed",
                    index_status="pending",
                    publication_status="pending",
                    chunk_count=len(chunks),
                    indexed_chunk_count=0,
                    message="Document processed and registered successfully (indexing pending).",
                    warnings=extraction.warnings,
                )

            try:
                idx_res = index_document_version(
                    version_id,
                    settings,
                    chroma_client=chroma_client,
                    embedding_model=embedding_model,
                )
                publish_version_in_db(
                    settings.database_path,
                    document_id=document_id,
                    version_id=version_id,
                    published_at=datetime.now(timezone.utc).isoformat(),
                )
                return DocumentUploadItemResult(
                    filename=filename,
                    document_id=document_id,
                    version_id=version_id,
                    version_number=version_number,
                    effective_from=iso_effective,
                    status="processed",
                    processing_status="processed",
                    index_status=idx_res["index_status"],
                    publication_status="published",
                    chunk_count=len(chunks),
                    indexed_chunk_count=idx_res["indexed_chunk_count"],
                    message="Document processed, indexed, and published successfully.",
                    warnings=extraction.warnings,
                )
            except Exception as idx_exc:
                mark_version_publication_failed(
                    settings.database_path, version_id, error_message=str(idx_exc)
                )
                return DocumentUploadItemResult(
                    filename=filename,
                    document_id=document_id,
                    version_id=version_id,
                    version_number=version_number,
                    effective_from=iso_effective,
                    status="processed",
                    processing_status="processed",
                    index_status="failed",
                    publication_status="failed",
                    chunk_count=len(chunks),
                    indexed_chunk_count=0,
                    message=f"Document processed, but vector indexing failed: {idx_exc}",
                    warnings=extraction.warnings,
                )

    except ValueError as exc:
        logger.warning("Extraction or validation error for '%s': %s", filename, exc)
        _safe_remove(stored_file_path)
        _safe_remove(processed_file_path)
        return DocumentUploadItemResult(
            filename=filename,
            status="failed",
            processing_status="failed",
            index_status="pending",
            publication_status="failed",
            message=str(exc),
        )
    except Exception as exc:
        logger.exception("Unexpected storage/database failure for '%s': %s", filename, exc)
        _safe_remove(stored_file_path)
        _safe_remove(processed_file_path)
        return DocumentUploadItemResult(
            filename=filename,
            status="failed",
            processing_status="failed",
            index_status="pending",
            publication_status="failed",
            message="Failed to process and store document due to an internal error.",
        )
    finally:
        _safe_remove(temp_upload_path)
