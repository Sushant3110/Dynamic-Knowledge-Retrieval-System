"""Pydantic schemas for version-aware semantic search and RAG endpoints."""

from pydantic import BaseModel, Field, field_validator


class QueryRequest(BaseModel):
    """Request body for POST /query/search and POST /query/ask."""

    question: str
    mode: str = "auto"
    as_of_date: str | None = None
    comparison_dates: list[str] | None = None
    top_k: int | None = Field(default=None, ge=1)
    document_ids: list[str] = Field(default_factory=list)

    @field_validator("question")
    @classmethod
    def validate_question_non_empty(cls, value: str) -> str:
        """Reject empty or whitespace-only questions."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned

    @field_validator("mode")
    @classmethod
    def normalize_mode(cls, value: str) -> str:
        """Normalize query mode string."""
        cleaned = value.strip().lower()
        return cleaned or "auto"

    @field_validator("document_ids")
    @classmethod
    def normalize_document_ids(cls, values: list[str]) -> list[str]:
        """Strip whitespace and deduplicate optional document ID filters."""
        seen: list[str] = []
        for item in values:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.append(cleaned)
        return seen


class RetrievedChunkResult(BaseModel):
    """Single retrieved chunk returned by semantic retrieval."""

    chunk_id: str
    document_id: str
    document_title: str | None = None
    version_id: str
    version_number: int
    filename: str
    file_type: str
    effective_from: str | None = None
    reference_date: str | None = None
    period: str | None = None
    source_location: str
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    text: str
    cosine_distance: float
    cosine_similarity: float


class ComparisonSearchGroup(BaseModel):
    """Retrieved chunks grouped for one comparison period."""

    period: str
    reference_date: str
    applicable_version_ids: list[str] = Field(default_factory=list)
    retrieved_chunk_count: int
    results: list[RetrievedChunkResult] = Field(default_factory=list)


class SearchResponse(BaseModel):
    """Response returned from POST /query/search."""

    question: str
    query_mode: str = "current"
    status: str = "resolved"
    reference_date: str | None = None
    comparison_dates: list[str] | None = None
    applicable_version_ids: list[str] = Field(default_factory=list)
    top_k: int
    retrieved_chunk_count: int
    temporal_latency_ms: float = 0.0
    retrieval_latency_ms: float
    results: list[RetrievedChunkResult] = Field(default_factory=list)
    comparison_results: list[ComparisonSearchGroup] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    clarification_message: str | None = None


class CitationSource(BaseModel):
    """Structured citation metadata resolved from context supplied to Gemini."""

    source_id: str
    document_id: str
    document_title: str | None = None
    version_id: str
    version_number: int
    filename: str
    effective_from: str | None = None
    reference_date: str | None = None
    period: str | None = None
    source_location: str
    page_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    paragraph_start: int | None = None
    paragraph_end: int | None = None
    chunk_id: str
    excerpt: str


class AskResponse(BaseModel):
    """Response returned from POST /query/ask."""

    question: str
    answer: str
    status: str
    query_mode: str = "current"
    reference_date: str | None = None
    comparison_dates: list[str] | None = None
    eligible_version_ids: list[str] = Field(default_factory=list)
    sources: list[CitationSource] = Field(default_factory=list)
    retrieved_chunk_count: int
    context_chunk_count: int
    temporal_latency_ms: float = 0.0
    retrieval_latency_ms: float
    generation_latency_ms: float
    response_time_ms: float
    warnings: list[str] = Field(default_factory=list)
