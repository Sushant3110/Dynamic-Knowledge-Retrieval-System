"""Local monitored directory registration, startup checks, and manual synchronisation."""

from datetime import datetime, timezone
import hashlib
import logging
from pathlib import Path
from typing import Any, Callable
import uuid

from backend.app.config import Settings, ensure_data_directories
from backend.app.database import (
    get_applicable_version_for_document,
    get_document_by_id,
    get_document_by_monitored_path,
    get_latest_uploaded_version,
    init_database,
    insert_sync_log,
    list_latest_sync_statuses,
    list_monitored_documents,
    set_document_monitored_path,
)
from backend.app.ingestion.pipeline import SUPPORTED_EXTENSIONS
from backend.app.services.version_manager import (
    create_new_version_from_stream,
    validate_effective_date,
)

logger = logging.getLogger(__name__)


def _check_no_symlinks_under_root(root: Path, target: Path) -> None:
    """Reject symlinks on the target file or any intermediate directory inside root."""
    rel_parts = target.relative_to(root).parts
    current = root
    for part in rel_parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Symbolic links inside the monitored directory are not allowed.")


def resolve_monitored_file_path(
    raw_path: str,
    monitored_dir: Path,
    *,
    require_exists: bool = True,
) -> tuple[str, Path]:
    """Safely resolve a file reference inside `monitored_dir`.

    Returns `(relative_posix_path, resolved_absolute_path)`.
    Rejects path traversal, absolute paths outside `monitored_dir`, symlinks,
    and unsupported extensions.
    """
    if not raw_path or not raw_path.strip():
        raise ValueError("Monitored file path must not be empty.")

    cleaned = raw_path.strip()
    if "\x00" in cleaned:
        raise ValueError("Invalid monitored file path.")

    monitored_root = monitored_dir.resolve()
    candidate_input = Path(cleaned)

    if candidate_input.is_absolute():
        candidate = candidate_input
    else:
        if ".." in candidate_input.parts:
            raise ValueError("Path traversal is not permitted in monitored file paths.")
        candidate = monitored_dir / candidate_input

    if candidate.is_symlink():
        raise ValueError("Symbolic links are not permitted as monitored files.")

    resolved_candidate = candidate.resolve()
    if not resolved_candidate.is_relative_to(monitored_root):
        raise ValueError(
            "Monitored file path must stay within the configured monitored directory."
        )

    _check_no_symlinks_under_root(monitored_root, resolved_candidate)

    suffix = resolved_candidate.suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '.{suffix or 'unknown'}'. "
            "Supported formats are: .pdf, .txt, .docx."
        )

    if require_exists and not resolved_candidate.is_file():
        raise FileNotFoundError("Monitored file does not exist in monitored directory.")

    relative_posix = resolved_candidate.relative_to(monitored_root).as_posix()
    return relative_posix, resolved_candidate


def _hash_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a local file in chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(65536)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


def _reference_hash_for_document(database_path: Path, document_id: str) -> str | None:
    """Return the content hash of the latest published or uploaded version."""
    latest_pub = get_applicable_version_for_document(
        database_path, document_id, "9999-12-31"
    )
    if latest_pub is not None:
        return latest_pub["content_hash"]
    latest_any = get_latest_uploaded_version(database_path, document_id)
    return latest_any["content_hash"] if latest_any is not None else None


def register_monitored_file(
    document_id: str,
    raw_file_path: str,
    settings: Settings,
) -> dict[str, Any]:
    """Associate a file in `data/monitored/` with an existing logical document."""
    ensure_data_directories(settings)
    init_database(settings.database_path)

    doc = get_document_by_id(settings.database_path, document_id)
    if doc is None:
        raise KeyError(f"Document '{document_id}' not found.")

    rel_path, abs_path = resolve_monitored_file_path(
        raw_file_path, settings.monitored_dir, require_exists=True
    )

    existing_owner = get_document_by_monitored_path(settings.database_path, rel_path)
    if existing_owner is not None and existing_owner["document_id"] != document_id:
        raise ValueError(
            f"Monitored file '{rel_path}' is already registered to document "
            f"'{existing_owner['document_id']}'."
        )

    file_hash = _hash_file(abs_path)
    reference_hash = _reference_hash_for_document(settings.database_path, document_id)
    now = datetime.now(timezone.utc).isoformat()

    set_document_monitored_path(settings.database_path, document_id, rel_path, now)

    matches = reference_hash is not None and file_hash == reference_hash
    sync_status = "unchanged" if matches else "change_detected"
    message = (
        f"Monitored file '{rel_path}' registered and matches current document content."
        if matches
        else (
            f"Monitored file '{rel_path}' registered, but its content differs from the "
            "latest stored revision. Run manual synchronisation with an effective date to update."
        )
    )

    insert_sync_log(
        settings.database_path,
        sync_id=uuid.uuid4().hex,
        document_id=document_id,
        registered_file=rel_path,
        checked_at=now,
        sync_status=sync_status,
        detected_hash=file_hash,
        created_version_id=None,
        error_message=None,
    )
    logger.info(
        "Registered monitored file '%s' for document_id=%s (sync_status=%s)",
        rel_path,
        document_id,
        sync_status,
    )

    return {
        "document_id": document_id,
        "monitored_file": rel_path,
        "content_matches_current": matches,
        "sync_status": sync_status,
        "message": message,
    }


def check_monitored_files_startup(settings: Settings) -> list[dict[str, Any]]:
    """Lightweight startup scan detecting changed or missing monitored files without auto-publishing."""
    ensure_data_directories(settings)
    init_database(settings.database_path)

    monitored_docs = list_monitored_documents(settings.database_path)
    findings: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()

    for doc in monitored_docs:
        doc_id = doc["document_id"]
        rel_path = doc["monitored_file_path"]
        try:
            _, abs_path = resolve_monitored_file_path(
                rel_path, settings.monitored_dir, require_exists=True
            )
            file_hash = _hash_file(abs_path)
            reference_hash = _reference_hash_for_document(settings.database_path, doc_id)
            if reference_hash is not None and file_hash == reference_hash:
                status_val = "unchanged"
                err = None
            else:
                status_val = "change_detected"
                err = "Change detected on startup; run manual synchronisation with an effective date."
                logger.warning(
                    "Monitored file change detected at startup: document_id=%s, file='%s'",
                    doc_id,
                    rel_path,
                )
            insert_sync_log(
                settings.database_path,
                sync_id=uuid.uuid4().hex,
                document_id=doc_id,
                registered_file=rel_path,
                checked_at=now,
                sync_status=status_val,
                detected_hash=file_hash,
                error_message=err,
            )
            findings.append(
                {
                    "document_id": doc_id,
                    "registered_file": rel_path,
                    "sync_status": status_val,
                }
            )
        except FileNotFoundError:
            logger.warning(
                "Monitored file missing at startup: document_id=%s, file='%s'",
                doc_id,
                rel_path,
            )
            insert_sync_log(
                settings.database_path,
                sync_id=uuid.uuid4().hex,
                document_id=doc_id,
                registered_file=rel_path,
                checked_at=now,
                sync_status="missing",
                error_message="Registered monitored file is missing.",
            )
            findings.append(
                {
                    "document_id": doc_id,
                    "registered_file": rel_path,
                    "sync_status": "missing",
                }
            )
        except Exception as exc:
            logger.error(
                "Startup check failed for monitored file '%s': %s", rel_path, exc
            )
            insert_sync_log(
                settings.database_path,
                sync_id=uuid.uuid4().hex,
                document_id=doc_id,
                registered_file=rel_path,
                checked_at=now,
                sync_status="failed",
                error_message=str(exc),
            )
            findings.append(
                {
                    "document_id": doc_id,
                    "registered_file": rel_path,
                    "sync_status": "failed",
                }
            )

    return findings


def sync_monitored_documents(
    settings: Settings,
    *,
    effective_from: str | None = None,
    token_counter: Callable[[str], int] | None = None,
    chroma_client: Any | None = None,
    embedding_model: Any | None = None,
) -> dict[str, Any]:
    """Synchronise all registered local monitored files and create new versions when changed."""
    ensure_data_directories(settings)
    init_database(settings.database_path)

    iso_effective, _ = validate_effective_date(effective_from, required=False)
    monitored_docs = list_monitored_documents(settings.database_path)

    results: list[dict[str, Any]] = []
    unchanged_count = 0
    updated_count = 0
    failed_count = 0
    missing_count = 0

    for doc in monitored_docs:
        doc_id = doc["document_id"]
        title = doc["title"]
        rel_path = doc["monitored_file_path"]
        checked_at = datetime.now(timezone.utc).isoformat()

        try:
            _, abs_path = resolve_monitored_file_path(
                rel_path, settings.monitored_dir, require_exists=True
            )
        except FileNotFoundError:
            missing_count += 1
            msg = (
                f"Registered file '{rel_path}' is missing. Historical versions remain "
                "preserved, but stored knowledge may no longer be current."
            )
            logger.warning("Monitored file missing: document_id=%s, file='%s'", doc_id, rel_path)
            insert_sync_log(
                settings.database_path,
                sync_id=uuid.uuid4().hex,
                document_id=doc_id,
                registered_file=rel_path,
                checked_at=checked_at,
                sync_status="missing",
                error_message="Registered monitored file is missing.",
            )
            results.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "registered_file": rel_path,
                    "status": "missing",
                    "created_version_id": None,
                    "version_number": None,
                    "effective_from": None,
                    "message": msg,
                }
            )
            continue
        except Exception as exc:
            failed_count += 1
            err = str(exc)
            insert_sync_log(
                settings.database_path,
                sync_id=uuid.uuid4().hex,
                document_id=doc_id,
                registered_file=rel_path,
                checked_at=checked_at,
                sync_status="failed",
                error_message=err,
            )
            results.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "registered_file": rel_path,
                    "status": "failed",
                    "created_version_id": None,
                    "version_number": None,
                    "effective_from": None,
                    "message": err,
                }
            )
            continue

        try:
            file_hash = _hash_file(abs_path)
            reference_hash = _reference_hash_for_document(settings.database_path, doc_id)
            if reference_hash is not None and file_hash == reference_hash:
                unchanged_count += 1
                insert_sync_log(
                    settings.database_path,
                    sync_id=uuid.uuid4().hex,
                    document_id=doc_id,
                    registered_file=rel_path,
                    checked_at=checked_at,
                    sync_status="unchanged",
                    detected_hash=file_hash,
                )
                results.append(
                    {
                        "document_id": doc_id,
                        "title": title,
                        "registered_file": rel_path,
                        "status": "unchanged",
                        "created_version_id": None,
                        "version_number": None,
                        "effective_from": None,
                        "message": "File content is unchanged; no new version created.",
                    }
                )
                continue

            logger.info(
                "Monitored file change detected: document_id=%s, file='%s'",
                doc_id,
                rel_path,
            )
            with abs_path.open("rb") as handle:
                version_res = create_new_version_from_stream(
                    document_id=doc_id,
                    file_obj=handle,
                    raw_filename=abs_path.name,
                    effective_from=iso_effective,
                    settings=settings,
                    update_source="monitored_sync",
                    token_counter=token_counter,
                    chroma_client=chroma_client,
                    embedding_model=embedding_model,
                )

            if version_res["status"] == "published":
                updated_count += 1
                insert_sync_log(
                    settings.database_path,
                    sync_id=uuid.uuid4().hex,
                    document_id=doc_id,
                    registered_file=rel_path,
                    checked_at=checked_at,
                    sync_status="updated",
                    detected_hash=file_hash,
                    created_version_id=version_res["version_id"],
                )
                results.append(
                    {
                        "document_id": doc_id,
                        "title": title,
                        "registered_file": rel_path,
                        "status": "updated",
                        "created_version_id": version_res["version_id"],
                        "version_number": version_res["version_number"],
                        "effective_from": version_res["effective_from"],
                        "message": version_res["message"],
                    }
                )
            elif version_res["status"] == "unchanged":
                unchanged_count += 1
                insert_sync_log(
                    settings.database_path,
                    sync_id=uuid.uuid4().hex,
                    document_id=doc_id,
                    registered_file=rel_path,
                    checked_at=checked_at,
                    sync_status="unchanged",
                    detected_hash=file_hash,
                )
                results.append(
                    {
                        "document_id": doc_id,
                        "title": title,
                        "registered_file": rel_path,
                        "status": "unchanged",
                        "created_version_id": None,
                        "version_number": None,
                        "effective_from": None,
                        "message": version_res["message"],
                    }
                )
            else:
                failed_count += 1
                insert_sync_log(
                    settings.database_path,
                    sync_id=uuid.uuid4().hex,
                    document_id=doc_id,
                    registered_file=rel_path,
                    checked_at=checked_at,
                    sync_status="failed",
                    detected_hash=file_hash,
                    created_version_id=version_res.get("version_id"),
                    error_message=version_res["message"],
                )
                results.append(
                    {
                        "document_id": doc_id,
                        "title": title,
                        "registered_file": rel_path,
                        "status": "failed",
                        "created_version_id": version_res.get("version_id"),
                        "version_number": version_res.get("version_number"),
                        "effective_from": iso_effective,
                        "message": version_res["message"],
                    }
                )
        except Exception as exc:
            failed_count += 1
            err = str(exc)
            logger.warning(
                "Synchronisation failed for document_id=%s, file='%s': %s",
                doc_id,
                rel_path,
                err,
            )
            insert_sync_log(
                settings.database_path,
                sync_id=uuid.uuid4().hex,
                document_id=doc_id,
                registered_file=rel_path,
                checked_at=checked_at,
                sync_status="failed",
                error_message=err,
            )
            results.append(
                {
                    "document_id": doc_id,
                    "title": title,
                    "registered_file": rel_path,
                    "status": "failed",
                    "created_version_id": None,
                    "version_number": None,
                    "effective_from": iso_effective,
                    "message": err,
                }
            )

    logger.info(
        "Synchronisation completed: total=%d, updated=%d, unchanged=%d, failed=%d, missing=%d",
        len(results),
        updated_count,
        unchanged_count,
        failed_count,
        missing_count,
    )
    return {
        "total_checked": len(results),
        "unchanged": unchanged_count,
        "updated": updated_count,
        "failed": failed_count,
        "missing": missing_count,
        "results": results,
    }


def get_sync_status_report(settings: Settings) -> list[dict[str, Any]]:
    """Return latest known synchronisation status for all monitored documents."""
    init_database(settings.database_path)
    return list_latest_sync_statuses(settings.database_path)
