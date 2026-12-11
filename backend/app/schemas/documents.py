"""Pydantic schemas for document ingestion, indexing, listing, and chunk inspection."""

from typing import Any

from pydantic import BaseModel, Field


class DocumentUploadItemResult(BaseModel):
    """Per-file outcome returned from POST /documents/upload."""

    filename: str
    document_id: str | None = None
    version_id: str | None = None
    version_number: int | None = None
    effective_from: str | None = None
    status: str
    processing_status: str = "failed"
    index_status: str = "pending"
    publication_status: str = "pending"
    chunk_count: int = 0
    indexed_chunk_count: int = 0
    message: str
    warnings: list[str] = Field(default_factory=list)


class DocumentUploadResponse(BaseModel):
    """Batch upload response returned from POST /documents/upload."""

    total_files: int
    successful: int
    duplicates: int
    failed: int
    results: list[DocumentUploadItemResult]


class DocumentIndexResponse(BaseModel):
    """Response returned from POST /documents/{document_id}/index and version index."""

    document_id: str
    version_id: str
    version_number: int
    index_status: str
    publication_status: str = "pending"
    indexed_chunk_count: int = 0
    message: str


class DocumentSummary(BaseModel):
    """Summary entry returned in GET /documents."""

    document_id: str
    title: str
    original_filename: str
    version_id: str
    version_number: int
    file_type: str
    file_size: int
    content_hash: str
    effective_from: str | None = None
    effective_date_inferred: bool = False
    processing_status: str
    uploaded_at: str
    published_at: str | None = None
    chunk_count: int
    error_message: str | None = None
    index_status: str = "pending"
    indexed_at: str | None = None
    indexed_chunk_count: int = 0
    indexing_error: str | None = None
    publication_status: str = "pending"
    version_count: int = 1
    monitored_file_path: str | None = None


class DocumentVersionMetadata(BaseModel):
    """Public metadata for a single document version."""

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
    chunk_count: int
    error_message: str | None = None
    index_status: str = "pending"
    indexed_at: str | None = None
    indexed_chunk_count: int = 0
    indexing_error: str | None = None
    publication_status: str = "pending"
    update_source: str = "upload"
    is_currently_applicable: bool = False


class DocumentDetailResponse(BaseModel):
    """Detailed document response returned from GET /documents/{document_id}."""

    document_id: str
    title: str
    created_at: str
    updated_at: str | None = None
    monitored_file_path: str | None = None
    latest_sync_status: str | None = None
    latest_sync_checked_at: str | None = None
    versions: list[DocumentVersionMetadata]


class ChunkItem(BaseModel):
    """Chunk representation returned from GET /documents/{document_id}/chunks."""

    chunk_id: str
    document_id: str
    version_id: str
    version_number: int
    original_filename: str
    file_type: str
    chunk_index: int
    text: str
    token_count: int
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    table_indices: list[int] = Field(default_factory=list)
    extra: dict[str, Any] | None = None


class DocumentChunksResponse(BaseModel):
    """Paginated chunk response returned from GET /documents/{document_id}/chunks."""

    document_id: str
    version_id: str
    version_number: int
    total_chunks: int
    limit: int
    offset: int
    chunks: list[ChunkItem]
