"""Document upload, version management, monitoring, and inspection API endpoints."""

from datetime import date
import json
import logging
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from backend.app.config import Settings
from backend.app.database import (
    get_applicable_version_for_document,
    get_document_details,
    get_initial_version_for_document,
    list_documents,
)
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.schemas.documents import (
    ChunkItem,
    DocumentChunksResponse,
    DocumentDetailResponse,
    DocumentIndexResponse,
    DocumentSummary,
    DocumentUploadItemResult,
    DocumentUploadResponse,
)
from backend.app.schemas.versions import (
    CurrentVersionResponse,
    MonitorFileRequest,
    MonitorFileResponse,
    VersionHistoryItem,
    VersionUploadResponse,
)
from backend.app.services.file_sync import register_monitored_file
from backend.app.services.version_manager import (
    create_new_version_from_stream,
    get_current_version_with_warnings,
    get_document_version_history,
    get_specific_version,
    retry_version_indexing_and_publish,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_documents(
    request: Request,
    files: list[UploadFile] = File(...),
    effective_from: str | None = Form(default=None),
) -> DocumentUploadResponse:
    """Upload one or more new documents (PDF, TXT, DOCX) for ingestion and indexing."""
    settings: Settings = request.app.state.settings

    if not files:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one file must be provided.",
        )

    if len(files) > settings.max_files_per_upload:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Too many files uploaded ({len(files)}). "
                f"Maximum allowed per request is {settings.max_files_per_upload}."
            ),
        )

    results: list[DocumentUploadItemResult] = []
    for upload in files:
        try:
            upload.file.seek(0)
            item_result = await run_in_threadpool(
                ingest_stream,
                file_obj=upload.file,
                raw_filename=upload.filename,
                settings=settings,
                effective_from=effective_from,
            )
            results.append(item_result)
        finally:
            await upload.close()

    successful = sum(1 for item in results if item.status == "processed")
    duplicates = sum(1 for item in results if item.status == "duplicate")
    failed = sum(1 for item in results if item.status == "failed")

    return DocumentUploadResponse(
        total_files=len(results),
        successful=successful,
        duplicates=duplicates,
        failed=failed,
        results=results,
    )


@router.get("", response_model=list[DocumentSummary])
async def get_documents(request: Request) -> list[DocumentSummary]:
    """Return registered documents and their latest version summary."""
    settings: Settings = request.app.state.settings
    rows = list_documents(settings.database_path)
    summaries: list[DocumentSummary] = []
    for row in rows:
        item = dict(row)
        item["effective_date_inferred"] = bool(item.get("effective_date_inferred"))
        summaries.append(DocumentSummary(**item))
    return summaries


@router.get("/{document_id}", response_model=DocumentDetailResponse)
async def get_document(document_id: str, request: Request) -> DocumentDetailResponse:
    """Return detailed metadata, sync status, and version history for a document."""
    settings: Settings = request.app.state.settings
    document = get_document_details(settings.database_path, document_id)
    if document is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    applicable = get_applicable_version_for_document(
        settings.database_path, document_id, date.today().isoformat()
    )
    applicable_id = applicable["version_id"] if applicable else None
    decorated_versions = []
    for ver in document["versions"]:
        item = dict(ver)
        item["effective_date_inferred"] = bool(item.get("effective_date_inferred"))
        item["is_currently_applicable"] = (
            applicable_id is not None and item["version_id"] == applicable_id
        )
        decorated_versions.append(item)
    document["versions"] = decorated_versions
    return DocumentDetailResponse(**document)


@router.get("/{document_id}/chunks", response_model=DocumentChunksResponse)
async def get_document_chunks(
    document_id: str,
    request: Request,
    limit: int = Query(default=20, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
) -> DocumentChunksResponse:
    """Return paginated processed chunks for a document's initial version."""
    settings: Settings = request.app.state.settings
    version = get_initial_version_for_document(settings.database_path, document_id)
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    processed_path_value = version.get("processed_file_path")
    if not processed_path_value:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Processed chunks are not available for this document.",
        )

    processed_path = Path(processed_path_value)
    if not processed_path.is_file():
        logger.error(
            "Processed chunk file missing for document_id=%s, version_id=%s",
            document_id,
            version["version_id"],
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Processed chunk data could not be loaded.",
        )

    try:
        payload = json.loads(processed_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("Failed reading processed chunk data: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Processed chunk data could not be loaded.",
        ) from exc

    all_chunks = payload.get("chunks", [])
    sliced = all_chunks[offset : offset + limit]

    return DocumentChunksResponse(
        document_id=document_id,
        version_id=version["version_id"],
        version_number=version["version_number"],
        total_chunks=len(all_chunks),
        limit=limit,
        offset=offset,
        chunks=[ChunkItem(**chunk) for chunk in sliced],
    )


@router.post("/{document_id}/index", response_model=DocumentIndexResponse)
async def index_document(document_id: str, request: Request) -> DocumentIndexResponse:
    """Manually index (and publish) a document's initial processed version."""
    settings: Settings = request.app.state.settings
    version = get_initial_version_for_document(settings.database_path, document_id)
    if version is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )
    try:
        result = await run_in_threadpool(
            retry_version_indexing_and_publish,
            document_id,
            version["version_id"],
            settings,
        )
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error("Manual indexing failed for document_id=%s: %s", document_id, exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    return DocumentIndexResponse(**result)


@router.post("/{document_id}/versions", response_model=VersionUploadResponse)
async def upload_document_version(
    document_id: str,
    request: Request,
    file: UploadFile = File(...),
    effective_from: str = Form(...),
) -> VersionUploadResponse:
    """Upload, index, and safely publish a new version of an existing document."""
    settings: Settings = request.app.state.settings
    try:
        file.file.seek(0)
        result = await run_in_threadpool(
            create_new_version_from_stream,
            document_id=document_id,
            file_obj=file.file,
            raw_filename=file.filename,
            effective_from=effective_from,
            settings=settings,
        )
        return VersionUploadResponse(**result)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    finally:
        await file.close()


@router.get("/{document_id}/versions", response_model=list[VersionHistoryItem])
async def list_document_versions(
    document_id: str,
    request: Request,
) -> list[VersionHistoryItem]:
    """Return complete version history for a logical document."""
    settings: Settings = request.app.state.settings
    try:
        versions = get_document_version_history(document_id, settings)
        return [VersionHistoryItem(**ver) for ver in versions]
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc


@router.get("/{document_id}/versions/{version_id}", response_model=VersionHistoryItem)
async def get_document_version_detail(
    document_id: str,
    version_id: str,
    request: Request,
) -> VersionHistoryItem:
    """Return details for a specific version belonging to document_id."""
    settings: Settings = request.app.state.settings
    try:
        version = get_specific_version(document_id, version_id, settings)
        return VersionHistoryItem(**version)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc).strip("'\""),
        ) from exc


@router.get("/{document_id}/current", response_model=CurrentVersionResponse)
async def get_current_document_version(
    document_id: str,
    request: Request,
) -> CurrentVersionResponse:
    """Return the currently applicable published version and any staleness warnings."""
    settings: Settings = request.app.state.settings
    try:
        result = get_current_version_with_warnings(document_id, settings)
        return CurrentVersionResponse(**result)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        ) from exc


@router.post(
    "/{document_id}/versions/{version_id}/index",
    response_model=DocumentIndexResponse,
)
async def retry_document_version_index(
    document_id: str,
    version_id: str,
    request: Request,
) -> DocumentIndexResponse:
    """Retry indexing and publish a processed version safely."""
    settings: Settings = request.app.state.settings
    try:
        result = await run_in_threadpool(
            retry_version_indexing_and_publish,
            document_id,
            version_id,
            settings,
        )
        return DocumentIndexResponse(**result)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc).strip("'\""),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.error(
            "Version retry indexing failed for document_id=%s, version_id=%s: %s",
            document_id,
            version_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc


@router.post("/{document_id}/monitor", response_model=MonitorFileResponse)
async def register_document_monitor(
    document_id: str,
    body: MonitorFileRequest,
    request: Request,
) -> MonitorFileResponse:
    """Register a local file inside `data/monitored/` as the source of a document."""
    settings: Settings = request.app.state.settings
    try:
        result = await run_in_threadpool(
            register_monitored_file,
            document_id,
            body.file_path,
            settings,
        )
        return MonitorFileResponse(**result)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc).strip("'\""),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
