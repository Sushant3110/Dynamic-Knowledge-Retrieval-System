"""Pydantic schemas for document version management, monitoring, and synchronisation."""

from pydantic import BaseModel, Field


class VersionUploadResponse(BaseModel):
    """Response returned from POST /documents/{document_id}/versions."""

    document_id: str
    version_id: str | None = None
    version_number: int | None = None
    effective_from: str
    status: str
    processing_status: str
    index_status: str
    publication_status: str
    chunk_count: int = 0
    indexed_chunk_count: int = 0
    message: str
    warnings: list[str] = Field(default_factory=list)


class VersionHistoryItem(BaseModel):
    """Version metadata entry returned in version history and detail endpoints."""

    version_id: str
    document_id: str
    version_number: int
    original_filename: str
    file_type: str
    file_size: int
    content_hash: str
    effective_from: str | None = None
    effective_date_inferred: bool = False
    uploaded_at: str
    published_at: str | None = None
    processing_status: str
    index_status: str
    publication_status: str
    update_source: str = "upload"
    chunk_count: int = 0
    indexed_chunk_count: int = 0
    error_message: str | None = None
    indexing_error: str | None = None
    is_currently_applicable: bool = False


class CurrentVersionResponse(BaseModel):
    """Response returned from GET /documents/{document_id}/current."""

    document_id: str
    title: str
    has_applicable_version: bool
    as_of_date: str
    current_version: VersionHistoryItem | None = None
    warnings: list[str] = Field(default_factory=list)
    message: str


class MonitorFileRequest(BaseModel):
    """Request body for POST /documents/{document_id}/monitor."""

    file_path: str


class MonitorFileResponse(BaseModel):
    """Response returned from POST /documents/{document_id}/monitor."""

    document_id: str
    monitored_file: str
    content_matches_current: bool
    sync_status: str
    message: str


class SyncRefreshRequest(BaseModel):
    """Optional request body for POST /sync/refresh."""

    effective_from: str | None = None


class SyncItemResult(BaseModel):
    """Per-document synchronisation result returned by POST /sync/refresh."""

    document_id: str
    title: str
    registered_file: str
    status: str
    created_version_id: str | None = None
    version_number: int | None = None
    effective_from: str | None = None
    message: str


class SyncRefreshResponse(BaseModel):
    """Batch summary returned from POST /sync/refresh."""

    total_checked: int
    unchanged: int
    updated: int
    failed: int
    missing: int
    results: list[SyncItemResult] = Field(default_factory=list)


class SyncStatusItem(BaseModel):
    """Latest synchronisation record for a monitored document."""

    document_id: str
    title: str
    registered_file: str
    sync_status: str
    checked_at: str
    detected_hash: str | None = None
    created_version_id: str | None = None
    error_message: str | None = None
