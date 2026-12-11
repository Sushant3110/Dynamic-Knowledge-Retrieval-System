"""Logical document version management, effective-date selection, and safe publication."""

from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import shutil
import threading
from typing import Any, BinaryIO, Callable
import uuid

from backend.app.config import Settings, ensure_data_directories
from backend.app.database import (
    create_pending_version,
    get_applicable_version_for_document,
    get_applicable_versions,
    get_document_by_id,
    get_document_version,
    get_failed_newer_updates,
    get_latest_sync_log,
    get_latest_uploaded_version,
    get_legacy_pending_publications,
    get_next_version_number,
    get_versions_for_document,
    has_published_effective_date,
    init_database,
    mark_version_publication_failed,
    publish_version_in_db,
    update_version_index_status,
    update_version_processing,
)
from backend.app.ingestion.chunking import chunk_extracted_units
from backend.app.ingestion.extractors import extract_document
from backend.app.ingestion.pipeline import (
    _safe_remove,
    _stream_to_temp_and_hash,
    _write_processed_json,
    validate_filename,
)
from backend.app.retrieval.embeddings import DEFAULT_EMBEDDING_DIMENSION
from backend.app.retrieval.retriever import index_document_version
from backend.app.retrieval.vector_store import (
    check_chunks_exist,
    get_persistent_client,
    init_vector_collection,
)

logger = logging.getLogger(__name__)

_DOC_LOCKS_GUARD = threading.Lock()
_DOC_LOCKS: dict[str, threading.Lock] = {}


def _get_document_lock(document_id: str) -> threading.Lock:
    """Return a per-document lock to serialize version updates on one logical document."""
    with _DOC_LOCKS_GUARD:
        if document_id not in _DOC_LOCKS:
            _DOC_LOCKS[document_id] = threading.Lock()
        return _DOC_LOCKS[document_id]


def validate_effective_date(
    raw_date: str | date | None,
    *,
    required: bool = False,
) -> tuple[str, bool]:
    """Validate an ISO YYYY-MM-DD effective date or supply today's local date when optional.

    Returns `(iso_date_str, is_inferred)`.
    """
    if raw_date is None or (isinstance(raw_date, str) and not raw_date.strip()):
        if required:
            raise ValueError(
                "An explicit effective_from date (YYYY-MM-DD) is required."
            )
        return date.today().isoformat(), True

    if isinstance(raw_date, date) and not isinstance(raw_date, datetime):
        return raw_date.isoformat(), False

    cleaned = str(raw_date).strip()
    if len(cleaned) != 10:
        raise ValueError("effective_from must use strict YYYY-MM-DD format.")
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid effective_from date '{cleaned}'. Expected YYYY-MM-DD."
        ) from exc

    return parsed.isoformat(), False


def reconcile_legacy_publications(
    settings: Settings,
    *,
    chroma_client: Any | None = None,
    expected_dimension: int = DEFAULT_EMBEDDING_DIMENSION,
) -> int:
    """Verify and publish legacy Phase 2 indexed versions during Phase 3 startup."""
    init_database(settings.database_path)
    pending = get_legacy_pending_publications(settings.database_path)
    if not pending:
        return 0

    published_count = 0
    client = chroma_client or get_persistent_client(settings.chroma_dir)
    collection = init_vector_collection(
        client,
        settings.chroma_collection,
        embedding_model=settings.embedding_model,
        embedding_dimension=expected_dimension,
    )

    for version in pending:
        version_id = version["version_id"]
        document_id = version["document_id"]
        processed_path_val = version.get("processed_file_path")
        eff_date = version.get("effective_from")

        try:
            if not processed_path_val or not Path(processed_path_val).is_file():
                raise FileNotFoundError("Processed JSON missing during legacy reconciliation.")
            payload = json.loads(Path(processed_path_val).read_text(encoding="utf-8"))
            chunk_ids = [str(c["chunk_id"]) for c in payload.get("chunks", [])]
            if not chunk_ids or not check_chunks_exist(collection, chunk_ids):
                raise RuntimeError("Expected vectors missing in ChromaDB.")
            if eff_date and has_published_effective_date(
                settings.database_path,
                document_id,
                eff_date,
                exclude_version_id=version_id,
            ):
                raise ValueError("Ambiguous effective_from conflict during legacy migration.")

            publish_version_in_db(
                settings.database_path,
                document_id=document_id,
                version_id=version_id,
                published_at=version.get("indexed_at")
                or datetime.now(timezone.utc).isoformat(),
            )
            published_count += 1
        except Exception as exc:
            logger.warning(
                "Legacy version %s could not be marked published: %s", version_id, exc
            )
            update_version_index_status(
                settings.database_path,
                version_id,
                index_status="failed",
                indexed_at=None,
                indexed_chunk_count=0,
                indexing_error="Legacy vector verification failed during migration.",
            )
            mark_version_publication_failed(
                settings.database_path,
                version_id,
                error_message="Legacy vector verification failed during migration.",
            )
    return published_count


def _decorate_version(
    version: dict[str, Any], applicable_version_id: str | None
) -> dict[str, Any]:
    """Attach computed boolean flags cleanly for API serialization."""
    item = dict(version)
    item["effective_date_inferred"] = bool(item.get("effective_date_inferred"))
    item["is_currently_applicable"] = (
        applicable_version_id is not None and item["version_id"] == applicable_version_id
    )
    return item


def get_document_version_history(
    document_id: str,
    settings: Settings,
    *,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve all versions of a logical document with applicability marked."""
    init_database(settings.database_path)
    if get_document_by_id(settings.database_path, document_id) is None:
        raise KeyError(f"Document '{document_id}' not found.")

    ref_date = as_of_date or date.today().isoformat()
    applicable = get_applicable_version_for_document(
        settings.database_path, document_id, ref_date
    )
    applicable_id = applicable["version_id"] if applicable else None
    versions = get_versions_for_document(settings.database_path, document_id)
    return [_decorate_version(v, applicable_id) for v in versions]


def get_specific_version(
    document_id: str,
    version_id: str,
    settings: Settings,
    *,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Retrieve a specific version belonging to document_id."""
    init_database(settings.database_path)
    if get_document_by_id(settings.database_path, document_id) is None:
        raise KeyError(f"Document '{document_id}' not found.")
    version = get_document_version(settings.database_path, document_id, version_id)
    if version is None:
        raise KeyError(
            f"Version '{version_id}' not found for document '{document_id}'."
        )
    ref_date = as_of_date or date.today().isoformat()
    applicable = get_applicable_version_for_document(
        settings.database_path, document_id, ref_date
    )
    applicable_id = applicable["version_id"] if applicable else None
    return _decorate_version(version, applicable_id)


def get_latest_version_for_document(
    document_id: str, settings: Settings
) -> dict[str, Any] | None:
    """Retrieve the latest uploaded version for a logical document."""
    init_database(settings.database_path)
    if get_document_by_id(settings.database_path, document_id) is None:
        raise KeyError(f"Document '{document_id}' not found.")
    latest = get_latest_uploaded_version(settings.database_path, document_id)
    if latest is None:
        return None
    applicable = get_applicable_version_for_document(
        settings.database_path, document_id, date.today().isoformat()
    )
    return _decorate_version(
        latest, applicable["version_id"] if applicable else None
    )


def get_applicable_version_for_date(
    document_id: str,
    target_date: str | date,
    settings: Settings,
) -> dict[str, Any] | None:
    """Return the published & indexed version of a document applicable on target_date."""
    init_database(settings.database_path)
    if get_document_by_id(settings.database_path, document_id) is None:
        raise KeyError(f"Document '{document_id}' not found.")
    iso_date, _ = validate_effective_date(target_date, required=True)
    version = get_applicable_version_for_document(
        settings.database_path, document_id, iso_date
    )
    if version is None:
        return None
    return _decorate_version(version, version["version_id"])


def get_currently_applicable_versions(
    settings: Settings,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return the currently applicable published & indexed versions across documents."""
    init_database(settings.database_path)
    today_iso = date.today().isoformat()
    versions = get_applicable_versions(
        settings.database_path, today_iso, document_ids=document_ids
    )
    return [_decorate_version(v, v["version_id"]) for v in versions]


def get_applicable_versions_for_date(
    target_date: str | date,
    settings: Settings,
    document_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return applicable published & indexed versions across documents for a historical date."""
    init_database(settings.database_path)
    iso_date, _ = validate_effective_date(target_date, required=True)
    versions = get_applicable_versions(
        settings.database_path, iso_date, document_ids=document_ids
    )
    return [_decorate_version(v, v["version_id"]) for v in versions]


def get_current_version_with_warnings(
    document_id: str,
    settings: Settings,
    *,
    as_of_date: str | None = None,
) -> dict[str, Any]:
    """Return the currently applicable version and any staleness/failure warnings."""
    init_database(settings.database_path)
    doc = get_document_by_id(settings.database_path, document_id)
    if doc is None:
        raise KeyError(f"Document '{document_id}' not found.")

    ref_date = as_of_date or date.today().isoformat()
    current = get_applicable_version_for_document(
        settings.database_path, document_id, ref_date
    )
    warnings: list[str] = []

    failed_newer = get_failed_newer_updates(
        settings.database_path,
        document_id,
        ref_date,
        current_effective_from=current.get("effective_from") if current else None,
        current_version_number=current["version_number"] if current else 0,
    )
    if failed_newer:
        latest_failed = failed_newer[0]
        warnings.append(
            f"A newer update attempt (version {latest_failed['version_number']}) failed "
            "and is excluded from retrieval; active knowledge may be outdated."
        )

    sync_log = get_latest_sync_log(settings.database_path, document_id)
    if sync_log is not None:
        sync_status = sync_log["sync_status"]
        if sync_status == "missing":
            warnings.append(
                "Registered monitored file is missing; stored information may no longer be current."
            )
        elif sync_status == "change_detected":
            warnings.append(
                "Registered monitored file has un-synchronised changes awaiting manual refresh."
            )
        elif sync_status == "failed":
            warnings.append(
                "The latest monitored file synchronisation failed; retaining previous usable version."
            )

    if current is None:
        return {
            "document_id": document_id,
            "title": doc["title"],
            "has_applicable_version": False,
            "as_of_date": ref_date,
            "current_version": None,
            "warnings": warnings,
            "message": f"No applicable published version exists as of {ref_date}.",
        }

    return {
        "document_id": document_id,
        "title": doc["title"],
        "has_applicable_version": True,
        "as_of_date": ref_date,
        "current_version": _decorate_version(current, current["version_id"]),
        "warnings": warnings,
        "message": f"Version {current['version_number']} is applicable as of {ref_date}.",
    }


def _should_skip_unchanged_content(
    database_path: Path,
    document_id: str,
    content_hash: str,
    effective_from: str,
) -> dict[str, Any] | None:
    """Return an existing published version if the new upload represents unchanged content.

    Allows historical content reactivation (A -> B -> A) when the latest
    applicable version for `effective_from` has different content.
    """
    applicable_prior = get_applicable_version_for_document(
        database_path, document_id, effective_from
    )
    if applicable_prior is not None:
        if applicable_prior["content_hash"] == content_hash:
            return applicable_prior
        return None

    # If effective_from precedes existing versions, compare against the latest published version
    versions = [
        v
        for v in get_versions_for_document(database_path, document_id)
        if v["publication_status"] == "published"
    ]
    if versions:
        latest_pub = max(
            versions, key=lambda v: (v.get("effective_from") or "", v["version_number"])
        )
        if latest_pub["content_hash"] == content_hash:
            return latest_pub
    return None


def create_new_version_from_stream(
    *,
    document_id: str,
    file_obj: BinaryIO,
    raw_filename: str | None,
    effective_from: str | date | None,
    settings: Settings,
    update_source: str = "upload",
    token_counter: Callable[[str], int] | None = None,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
) -> dict[str, Any]:
    """Create, index, and safely publish a new version of an existing logical document."""
    ensure_data_directories(settings)
    init_database(settings.database_path)

    doc = get_document_by_id(settings.database_path, document_id)
    if doc is None:
        raise KeyError(f"Document '{document_id}' not found.")

    filename, file_type = validate_filename(raw_filename)
    iso_effective, eff_inferred = validate_effective_date(
        effective_from, required=True
    )

    doc_lock = _get_document_lock(document_id)
    with doc_lock:
        logger.info(
            "Version upload started: document_id=%s, filename='%s', effective_from=%s",
            document_id,
            filename,
            iso_effective,
        )

        if has_published_effective_date(
            settings.database_path, document_id, iso_effective
        ):
            raise ValueError(
                f"A published version already exists for effective date {iso_effective}."
            )

        temp_upload_path = settings.upload_dir / f".tmp_{uuid.uuid4().hex}.{file_type}"
        stored_file_path: Path | None = None
        processed_file_path: Path | None = None
        version_id: str | None = None

        try:
            file_size, content_hash = _stream_to_temp_and_hash(
                file_obj=file_obj,
                temp_path=temp_upload_path,
                max_file_size_bytes=settings.max_file_size_bytes,
            )

            unchanged_match = _should_skip_unchanged_content(
                settings.database_path, document_id, content_hash, iso_effective
            )
            if unchanged_match is not None:
                logger.info(
                    "Unchanged content detected for document_id=%s (matches version_id=%s)",
                    document_id,
                    unchanged_match["version_id"],
                )
                return {
                    "document_id": document_id,
                    "version_id": unchanged_match["version_id"],
                    "version_number": unchanged_match["version_number"],
                    "effective_from": unchanged_match.get("effective_from")
                    or iso_effective,
                    "status": "unchanged",
                    "processing_status": unchanged_match["processing_status"],
                    "index_status": unchanged_match["index_status"],
                    "publication_status": unchanged_match["publication_status"],
                    "chunk_count": unchanged_match["chunk_count"],
                    "indexed_chunk_count": unchanged_match["indexed_chunk_count"],
                    "message": (
                        f"Content is unchanged from version {unchanged_match['version_number']}; "
                        "no new version created."
                    ),
                    "warnings": [],
                }

            version_number = get_next_version_number(settings.database_path, document_id)
            version_id = uuid.uuid4().hex
            uploaded_at = datetime.now(timezone.utc).isoformat()
            stored_file_path = settings.upload_dir / f"{version_id}.{file_type}"
            shutil.move(str(temp_upload_path), str(stored_file_path))

            create_pending_version(
                settings.database_path,
                version_id=version_id,
                document_id=document_id,
                version_number=version_number,
                original_filename=filename,
                file_type=file_type,
                file_size=file_size,
                content_hash=content_hash,
                stored_file_path=str(stored_file_path),
                uploaded_at=uploaded_at,
                effective_from=iso_effective,
                effective_date_inferred=eff_inferred,
                update_source=update_source,
            )
            logger.info(
                "New version created (pending): document_id=%s, version_id=%s, v=%d",
                document_id,
                version_id,
                version_number,
            )

            try:
                extraction = extract_document(stored_file_path, file_type, filename)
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

                processed_file_path = settings.processed_dir / f"{version_id}.json"
                chunk_dicts = []
                for chunk in chunks:
                    item = chunk.model_dump()
                    item["effective_from"] = iso_effective
                    chunk_dicts.append(item)

                processed_payload = {
                    "document_id": document_id,
                    "version_id": version_id,
                    "version_number": version_number,
                    "title": doc["title"],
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

                update_version_processing(
                    settings.database_path,
                    version_id,
                    processing_status="processed",
                    processed_file_path=str(processed_file_path),
                    chunk_count=len(chunks),
                    error_message=None,
                )
            except Exception as proc_exc:
                err_msg = str(proc_exc)
                logger.warning(
                    "Version processing failed for version_id=%s: %s",
                    version_id,
                    err_msg,
                )
                _safe_remove(processed_file_path)
                update_version_processing(
                    settings.database_path,
                    version_id,
                    processing_status="failed",
                    processed_file_path=None,
                    chunk_count=0,
                    error_message=err_msg,
                    publication_status="failed",
                )
                return {
                    "document_id": document_id,
                    "version_id": version_id,
                    "version_number": version_number,
                    "effective_from": iso_effective,
                    "status": "failed",
                    "processing_status": "failed",
                    "index_status": "pending",
                    "publication_status": "failed",
                    "chunk_count": 0,
                    "indexed_chunk_count": 0,
                    "message": f"Version processing failed: {err_msg}",
                    "warnings": [],
                }

            try:
                idx_res = index_document_version(
                    version_id,
                    settings,
                    chroma_client=chroma_client,
                    embedding_model=embedding_model,
                )
            except Exception as idx_exc:
                err_msg = str(idx_exc)
                logger.error(
                    "Version indexing failed for version_id=%s: %s",
                    version_id,
                    err_msg,
                )
                mark_version_publication_failed(
                    settings.database_path, version_id, error_message=err_msg
                )
                return {
                    "document_id": document_id,
                    "version_id": version_id,
                    "version_number": version_number,
                    "effective_from": iso_effective,
                    "status": "failed",
                    "processing_status": "processed",
                    "index_status": "failed",
                    "publication_status": "failed",
                    "chunk_count": len(chunks),
                    "indexed_chunk_count": 0,
                    "message": (
                        f"Version processed, but vector indexing failed: {err_msg}. "
                        "Previous applicable version remains active."
                    ),
                    "warnings": extraction.warnings,
                }

            try:
                if has_published_effective_date(
                    settings.database_path,
                    document_id,
                    iso_effective,
                    exclude_version_id=version_id,
                ):
                    raise ValueError(
                        f"A published version already exists for effective date {iso_effective}."
                    )
                published_at = datetime.now(timezone.utc).isoformat()
                publish_version_in_db(
                    settings.database_path,
                    document_id=document_id,
                    version_id=version_id,
                    published_at=published_at,
                )
            except Exception as pub_exc:
                err_msg = str(pub_exc)
                logger.error(
                    "Version publication failed for version_id=%s: %s",
                    version_id,
                    err_msg,
                )
                mark_version_publication_failed(
                    settings.database_path, version_id, error_message=err_msg
                )
                return {
                    "document_id": document_id,
                    "version_id": version_id,
                    "version_number": version_number,
                    "effective_from": iso_effective,
                    "status": "failed",
                    "processing_status": "processed",
                    "index_status": "indexed",
                    "publication_status": "failed",
                    "chunk_count": len(chunks),
                    "indexed_chunk_count": idx_res["indexed_chunk_count"],
                    "message": (
                        f"Version publication failed: {err_msg}. "
                        "Previous applicable version remains active."
                    ),
                    "warnings": extraction.warnings,
                }

            logger.info(
                "Version publication completed: document_id=%s, version_id=%s, effective_from=%s",
                document_id,
                version_id,
                iso_effective,
            )
            return {
                "document_id": document_id,
                "version_id": version_id,
                "version_number": version_number,
                "effective_from": iso_effective,
                "status": "published",
                "processing_status": "processed",
                "index_status": "indexed",
                "publication_status": "published",
                "chunk_count": len(chunks),
                "indexed_chunk_count": idx_res["indexed_chunk_count"],
                "message": "New document version published successfully.",
                "warnings": extraction.warnings,
            }
        finally:
            _safe_remove(temp_upload_path)


def retry_version_indexing_and_publish(
    document_id: str,
    version_id: str,
    settings: Settings,
    *,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
) -> dict[str, Any]:
    """Retry indexing and safely publish an existing processed version."""
    init_database(settings.database_path)
    doc_lock = _get_document_lock(document_id)

    with doc_lock:
        if get_document_by_id(settings.database_path, document_id) is None:
            raise KeyError(f"Document '{document_id}' not found.")

        version = get_document_version(settings.database_path, document_id, version_id)
        if version is None:
            raise KeyError(
                f"Version '{version_id}' not found for document '{document_id}'."
            )

        if version["processing_status"] != "processed":
            raise ValueError(
                f"Version '{version_id}' cannot be indexed because processing_status is "
                f"'{version['processing_status']}'."
            )

        if (
            version["index_status"] == "indexed"
            and version["publication_status"] == "published"
        ):
            return {
                "document_id": document_id,
                "version_id": version_id,
                "version_number": version["version_number"],
                "index_status": "indexed",
                "publication_status": "published",
                "indexed_chunk_count": version["indexed_chunk_count"],
                "message": "Version is already indexed and published.",
            }

        eff_date = version.get("effective_from")
        if not eff_date:
            raise ValueError("Version is missing a valid effective_from date.")
        validate_effective_date(eff_date, required=True)

        if has_published_effective_date(
            settings.database_path,
            document_id,
            eff_date,
            exclude_version_id=version_id,
        ):
            raise ValueError(
                f"A published version already exists for effective date {eff_date}."
            )

        idx_res = index_document_version(
            version_id,
            settings,
            chroma_client=chroma_client,
            embedding_model=embedding_model,
        )

        published_at = datetime.now(timezone.utc).isoformat()
        publish_version_in_db(
            settings.database_path,
            document_id=document_id,
            version_id=version_id,
            published_at=published_at,
        )

        return {
            "document_id": document_id,
            "version_id": version_id,
            "version_number": version["version_number"],
            "index_status": "indexed",
            "publication_status": "published",
            "indexed_chunk_count": idx_res["indexed_chunk_count"],
            "message": "Version indexed and published successfully.",
        }
