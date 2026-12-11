"""Unit tests for version-aware citation extraction, validation, and source locations."""

from pathlib import Path
from unittest.mock import patch

from backend.app.config import Settings
from backend.app.retrieval.citations import (
    extract_cited_source_ids,
    validate_and_resolve_citations,
)
from backend.app.retrieval.rag_pipeline import build_comparison_context, run_rag_pipeline
from backend.app.retrieval.retriever import PeriodRetrievalResult
from backend.app.schemas.query import RetrievedChunkResult


def _chunk(
    *,
    chunk_id: str,
    version_id: str,
    version_number: int,
    filename: str,
    file_type: str = "pdf",
    effective_from: str = "2026-01-01",
    reference_date: str = "2026-12-11",
    period: str | None = None,
    page_number: int | None = None,
    line_start: int | None = None,
    line_end: int | None = None,
    paragraph_start: int | None = None,
    paragraph_end: int | None = None,
    source_location: str = "page 2",
    text: str = "Employees receive 24 paid leaves annually.",
) -> RetrievedChunkResult:
    return RetrievedChunkResult(
        chunk_id=chunk_id,
        document_id="doc-policy",
        document_title="Employee Leave Policy",
        version_id=version_id,
        version_number=version_number,
        filename=filename,
        file_type=file_type,
        effective_from=effective_from,
        reference_date=reference_date,
        period=period,
        source_location=source_location,
        page_number=page_number,
        line_start=line_start,
        line_end=line_end,
        paragraph_start=paragraph_start,
        paragraph_end=paragraph_end,
        text=text,
        cosine_distance=0.1,
        cosine_similarity=0.9,
    )


def test_citation_validation_preserves_metadata_and_locations() -> None:
    """Valid citations resolve version metadata and real PDF/TXT/DOCX source locations."""
    s1 = _chunk(
        chunk_id="v3-0001",
        version_id="ver-3",
        version_number=3,
        filename="leave_2026.pdf",
        file_type="pdf",
        page_number=2,
        source_location="page 2",
    )
    s2 = _chunk(
        chunk_id="v1-0001",
        version_id="ver-1",
        version_number=1,
        filename="leave_2024.txt",
        file_type="txt",
        effective_from="2024-01-01",
        reference_date="2024-06-15",
        line_start=4,
        line_end=9,
        source_location="lines 4-9",
        text="Employees receive 18 paid leaves annually.",
    )
    s3 = _chunk(
        chunk_id="v2-0001",
        version_id="ver-2",
        version_number=2,
        filename="leave_2025.docx",
        file_type="docx",
        effective_from="2025-01-01",
        reference_date="2025-06-15",
        paragraph_start=1,
        paragraph_end=3,
        source_location="paragraphs 1-3, table(s) 1",
        text="Employees receive 21 paid leaves annually.",
    )

    source_map = {"S1": s1, "S2": s2, "S3": s3}
    cited = extract_cited_source_ids("Current is 24 [S1], 2024 was 18 [S2], 2025 was 21 [S3, S9].")
    result = validate_and_resolve_citations(
        cited,
        source_map,
        eligible_version_ids={"ver-3", "ver-1", "ver-2"},
    )

    assert result.invalid_source_ids == ["S9"]
    assert result.ineligible_source_ids == []
    assert [src.source_id for src in result.sources] == ["S1", "S2", "S3"]
    assert result.sources[0].page_number == 2
    assert result.sources[0].effective_from == "2026-01-01"
    assert result.sources[0].document_title == "Employee Leave Policy"
    assert result.sources[1].line_start == 4 and result.sources[1].line_end == 9
    assert result.sources[2].paragraph_start == 1 and result.sources[2].paragraph_end == 3


def test_ineligible_and_comparison_period_citation_validation() -> None:
    """Citations belonging to an ineligible version or wrong comparison period are flagged."""
    c_a = _chunk(
        chunk_id="v1-0001",
        version_id="ver-1",
        version_number=1,
        filename="leave_2024.txt",
        effective_from="2024-01-01",
        reference_date="2024-12-31",
        period="2024",
    )
    c_b = _chunk(
        chunk_id="v3-0001",
        version_id="ver-3",
        version_number=3,
        filename="leave_2026.pdf",
        effective_from="2026-01-01",
        reference_date="2026-12-11",
        period="2026",
    )

    res = validate_and_resolve_citations(
        ["S1", "S2"],
        {"S1": c_a, "S2": c_b},
        eligible_version_ids_by_period={"2024": {"ver-1"}, "2026": {"ver-999"}},
    )
    assert [s.source_id for s in res.sources] == ["S1"]
    assert res.ineligible_source_ids == ["S2"]


def test_comparison_context_budget_and_missing_citations(tmp_path: Path) -> None:
    """Comparison context separates PERIOD A / PERIOD B fairly and missing citations become unverified."""
    p_a = PeriodRetrievalResult(
        period_label="2024",
        reference_date="2024-12-31",
        applicable_version_ids=["ver-1"],
        chunks=[
            _chunk(
                chunk_id="v1-0001",
                version_id="ver-1",
                version_number=1,
                filename="leave_2024.txt",
                effective_from="2024-01-01",
                reference_date="2024-12-31",
                period="2024",
                text="18 paid leaves " * 5,
            )
        ],
    )
    p_b = PeriodRetrievalResult(
        period_label="2026",
        reference_date="2026-12-11",
        applicable_version_ids=["ver-3"],
        chunks=[
            _chunk(
                chunk_id="v3-0001",
                version_id="ver-3",
                version_number=3,
                filename="leave_2026.pdf",
                effective_from="2026-01-01",
                reference_date="2026-12-11",
                period="2026",
                text="24 paid leaves " * 5,
            )
        ],
    )
    context_text, source_map = build_comparison_context([p_a, p_b], max_context_chars=2000)
    assert "PERIOD A: 2024" in context_text
    assert "PERIOD B: 2026" in context_text
    assert set(source_map.keys()) == {"S1", "S2"}

    settings = Settings(
        _env_file=None,
        app_env="testing",
        gemini_api_key="fake-key",
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )
    with (
        patch(
            "backend.app.retrieval.rag_pipeline.retrieve_relevant_chunks",
            return_value=([p_b.chunks[0]], 3.0),
        ),
        patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            return_value="Employees receive 24 paid leaves.",  # missing [S1]
        ),
    ):
        resp = run_rag_pipeline("How many paid leaves?", settings)

    assert resp.status == "unverified_answer"
    assert resp.sources == []
    assert any("explicit source citations" in w for w in resp.warnings)
