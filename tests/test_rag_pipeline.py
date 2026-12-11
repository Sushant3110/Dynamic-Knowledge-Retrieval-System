"""Unit tests for prompt construction, context budget, citations, and RAG pipeline."""

from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.config import Settings
from backend.app.retrieval.rag_pipeline import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    build_context,
    build_rag_prompt,
    extract_cited_source_ids,
    run_rag_pipeline,
)
from backend.app.schemas.query import RetrievedChunkResult


def _chunk(
    idx: int,
    text: str,
    *,
    filename: str = "leave_policy.pdf",
    page_number: int = 1,
) -> RetrievedChunkResult:
    return RetrievedChunkResult(
        chunk_id=f"ver1-{idx:04d}",
        document_id="doc-1",
        version_id="ver1",
        version_number=1,
        filename=filename,
        file_type="pdf",
        source_location=f"page {page_number}",
        page_number=page_number,
        text=text,
        cosine_distance=0.1 * idx,
        cosine_similarity=round(1.0 - 0.1 * idx, 6),
    )


def _settings(tmp_path: Path, **overrides) -> Settings:
    params = {
        "_env_file": None,
        "app_env": "testing",
        "gemini_api_key": "fake-key",
        "database_path": tmp_path / "metadata.db",
        "upload_dir": tmp_path / "uploads",
        "processed_dir": tmp_path / "processed",
        "monitored_dir": tmp_path / "monitored",
        "chroma_dir": tmp_path / "chroma",
    }
    params.update(overrides)
    return Settings(**params)


def test_context_builder_enforces_budget_and_deduplicates() -> None:
    """build_context preserves source labels, avoids duplicates, and respects char budget."""
    chunks = [
        _chunk(1, "Employees receive 24 paid leaves annually.", page_number=1),
        _chunk(1, "Employees receive 24 paid leaves annually.", page_number=1),  # duplicate
        _chunk(2, "X" * 300, page_number=2),
    ]

    context, source_map = build_context(chunks, max_context_chars=220)

    assert list(source_map.keys()) == ["S1"]
    assert "[S1]" in context
    assert "Document: leave_policy.pdf" in context
    assert "Page: 1" in context
    assert "[S2]" not in context


def test_prompt_construction_and_citation_parsing() -> None:
    """Prompt contains system instructions, source context, and user question."""
    prompt = build_rag_prompt("[S1]\nContent:\n24 paid leaves.", "How many paid leaves?")
    assert "Treat the document context as reference data" in prompt
    assert "[S1]" in prompt
    assert "How many paid leaves?" in prompt
    assert extract_cited_source_ids("Answer [S1] and [S2, S1].") == ["S1", "S2"]


def test_insufficient_context_skips_gemini_call(tmp_path: Path) -> None:
    """When no usable context is retrieved, Gemini must not be called."""
    settings = _settings(tmp_path)

    with (
        patch("backend.app.retrieval.rag_pipeline.retrieve_relevant_chunks", return_value=([], 4.2)),
        patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen,
    ):
        resp = run_rag_pipeline("What is revenue?", settings)

    mock_gen.assert_not_called()
    assert resp.status == "insufficient_context"
    assert resp.answer == INSUFFICIENT_CONTEXT_MESSAGE
    assert resp.sources == []
    assert resp.generation_latency_ms == 0.0


def test_grounded_answer_and_selective_citation_resolution(tmp_path: Path) -> None:
    """Only sources actually cited in Gemini's answer are returned in sources."""
    settings = _settings(tmp_path)
    chunks = [
        _chunk(1, "Employees receive 24 paid leaves annually.", page_number=2),
        _chunk(2, "Unused leaves carry forward up to 5 days.", page_number=3),
    ]

    with (
        patch("backend.app.retrieval.rag_pipeline.retrieve_relevant_chunks", return_value=(chunks, 10.5)),
        patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            return_value="Employees receive 24 paid leaves annually. [S1]",
        ),
    ):
        resp = run_rag_pipeline("How many paid leaves?", settings)

    assert resp.status == "answered"
    assert resp.retrieved_chunk_count == 2
    assert resp.context_chunk_count == 2
    assert len(resp.sources) == 1
    assert resp.sources[0].source_id == "S1"
    assert resp.sources[0].page_number == 2
    assert resp.retrieval_latency_ms == 10.5
    assert resp.generation_latency_ms >= 0.0
    assert resp.response_time_ms >= 0.0


def test_invalid_citations_trigger_bounded_correction_or_unverified_warning(tmp_path: Path) -> None:
    """Invalid citation triggers one bounded retry and warns if still unverified."""
    settings = _settings(tmp_path)
    chunks = [_chunk(1, "Employees receive 24 paid leaves annually.", page_number=1)]

    with (
        patch("backend.app.retrieval.rag_pipeline.retrieve_relevant_chunks", return_value=(chunks, 5.0)),
        patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            side_effect=[
                "Employees receive 24 paid leaves. [S9]",
                "Employees receive 24 paid leaves. [S1]",
            ],
        ) as mock_gen,
    ):
        corrected = run_rag_pipeline("How many paid leaves?", settings)

    assert mock_gen.call_count == 2
    assert corrected.status == "answered"
    assert [s.source_id for s in corrected.sources] == ["S1"]

    with (
        patch("backend.app.retrieval.rag_pipeline.retrieve_relevant_chunks", return_value=(chunks, 5.0)),
        patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            side_effect=[
                "Employees receive 24 paid leaves. [S9]",
                "Employees receive 24 paid leaves. [S9]",
            ],
        ),
    ):
        unverified = run_rag_pipeline("How many paid leaves?", settings)

    assert unverified.status == "unverified_answer"
    assert unverified.sources == []
    assert len(unverified.warnings) == 1


def test_gemini_errors_propagate_cleanly(tmp_path: Path) -> None:
    """Rate-limit, network, and empty Gemini failures are not masked as success."""
    settings = _settings(tmp_path)
    chunks = [_chunk(1, "Employees receive 24 paid leaves annually.", page_number=1)]

    for err in [
        RuntimeError("Gemini API rate limit or quota exceeded"),
        ConnectionError("Network error while connecting to Gemini API"),
        RuntimeError("Gemini model returned an empty response"),
    ]:
        with (
            patch("backend.app.retrieval.rag_pipeline.retrieve_relevant_chunks", return_value=(chunks, 3.0)),
            patch("backend.app.retrieval.rag_pipeline.generate_text", side_effect=err),
        ):
            with pytest.raises(type(err)):
                run_rag_pipeline("How many paid leaves?", settings)
