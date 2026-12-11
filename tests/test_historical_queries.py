"""Tests for historical year resolution and two-period comparison retrieval."""

from datetime import date
import io
import math
from pathlib import Path
from unittest.mock import patch

from backend.app.config import Settings
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.rag_pipeline import run_rag_pipeline
from backend.app.retrieval.retriever import retrieve_version_aware_chunks
from backend.app.retrieval.temporal import PeriodTarget, resolve_period_versions
from backend.app.services.version_manager import create_new_version_from_stream

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")
FIXED_TODAY = date(2026, 12, 11)


class _YearAndComparisonEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "leave" in lower or "paid" in lower:
                vec[0] = 1.0
            else:
                vec[1] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    params = {
        "_env_file": None,
        "app_env": "testing",
        "gemini_api_key": "fake-key",
        "embedding_model": LOCAL_TOKENIZER,
        "database_path": tmp_path / "metadata.db",
        "upload_dir": tmp_path / "uploads",
        "processed_dir": tmp_path / "processed",
        "monitored_dir": tmp_path / "monitored",
        "chroma_dir": tmp_path / "chroma",
    }
    params.update(overrides)
    return Settings(**params)


def test_historical_year_resolution_single_multi_empty_partial_and_future(
    tmp_path: Path,
) -> None:
    """Verify deterministic rules for year-only historical questions."""
    settings = _make_settings(tmp_path)
    embedder = _YearAndComparisonEmbedder()

    # Doc A: starts mid-2024 (2024-06-01), has TWO updates in 2025 (Jan 1 & Jul 1), one in 2026, one in 2099
    v_2024 = ingest_stream(
        file_obj=io.BytesIO(b"Mid-2024 policy: 18 paid leaves."),
        raw_filename="p2024.txt",
        settings=settings,
        effective_from="2024-06-01",
        embedding_model=embedder,
    )
    doc_a = v_2024.document_id
    create_new_version_from_stream(
        document_id=doc_a,
        file_obj=io.BytesIO(b"Early 2025 policy: 20 paid leaves."),
        raw_filename="p2025_jan.txt",
        effective_from="2025-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    create_new_version_from_stream(
        document_id=doc_a,
        file_obj=io.BytesIO(b"Mid 2025 policy: 21 paid leaves."),
        raw_filename="p2025_jul.txt",
        effective_from="2025-07-01",
        settings=settings,
        embedding_model=embedder,
    )
    v_2026 = create_new_version_from_stream(
        document_id=doc_a,
        file_obj=io.BytesIO(b"2026 policy: 24 paid leaves."),
        raw_filename="p2026.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )
    # Future update in current year (after FIXED_TODAY 2026-12-11)
    create_new_version_from_stream(
        document_id=doc_a,
        file_obj=io.BytesIO(b"Late Dec 2026 future policy: 30 paid leaves."),
        raw_filename="p2026_future.txt",
        effective_from="2026-12-25",
        settings=settings,
        embedding_model=embedder,
    )

    # Doc B only begins in 2025 -> partial cross-document coverage for 2024
    ingest_stream(
        file_obj=io.BytesIO(b"Remote handbook 2025: hybrid work allowed."),
        raw_filename="handbook_2025.txt",
        settings=settings,
        effective_from="2025-01-01",
        embedding_model=embedder,
    )

    # 2020: no versions
    r_2020 = resolve_period_versions(
        settings.database_path, PeriodTarget(label="2020", year=2020), today=FIXED_TODAY
    )
    assert r_2020.status == "resolved"
    assert r_2020.versions == []

    # 2024: single version for Doc A, with partial coverage disclosures
    r_2024 = resolve_period_versions(
        settings.database_path, PeriodTarget(label="2024", year=2024), today=FIXED_TODAY
    )
    assert r_2024.status == "resolved"
    assert [v["version_id"] for v in r_2024.versions] == [v_2024.version_id]
    assert any("starting 2024-06-01" in n for n in r_2024.coverage_notes)
    assert any("partial document coverage" in n for n in r_2024.coverage_notes)

    # 2025: ambiguous (2 versions in 2025 for Doc A) -> clarification_required
    r_2025 = resolve_period_versions(
        settings.database_path, PeriodTarget(label="2025", year=2025), today=FIXED_TODAY
    )
    assert r_2025.status == "clarification_required"
    assert "2025-01-01" in r_2025.clarification_message
    assert "2025-07-01" in r_2025.clarification_message

    # 2026 (current year): future 2026-12-25 version excluded!
    r_2026 = resolve_period_versions(
        settings.database_path,
        PeriodTarget(label="2026", year=2026),
        document_ids=[doc_a],
        today=FIXED_TODAY,
    )
    assert r_2026.status == "resolved"
    assert [v["version_id"] for v in r_2026.versions] == [v_2026["version_id"]]


def test_two_period_comparison_separate_retrieval_and_missing_period(
    tmp_path: Path,
) -> None:
    """Comparison embeds once, queries each period separately, and detects missing period."""
    settings = _make_settings(tmp_path)
    embedder = _YearAndComparisonEmbedder()

    v_2024 = ingest_stream(
        file_obj=io.BytesIO(b"2024 leave policy: 18 paid leaves."),
        raw_filename="policy_2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    doc_id = v_2024.document_id
    v_2026 = create_new_version_from_stream(
        document_id=doc_id,
        file_obj=io.BytesIO(b"2026 leave policy: 24 paid leaves."),
        raw_filename="policy_2026.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )

    bundle = retrieve_version_aware_chunks(
        "How did paid leave entitlement change between 2024 and today?",
        settings,
        today=FIXED_TODAY,
        embedding_model=embedder,
    )
    assert bundle.query_mode == "comparison"
    assert len(bundle.period_results) == 2
    assert bundle.period_results[0].chunks[0].version_id == v_2024.version_id
    assert bundle.period_results[1].chunks[0].version_id == v_2026["version_id"]

    with patch(
        "backend.app.retrieval.rag_pipeline.generate_text",
        return_value="Paid leaves increased from 18 in 2024 [S1] to 24 today [S2].",
    ) as mock_gen:
        comp_resp = run_rag_pipeline(
            "How did paid leave entitlement change between 2024 and 2026?",
            settings,
            today=FIXED_TODAY,
            embedding_model=embedder,
        )

    assert comp_resp.status == "answered"
    assert comp_resp.query_mode == "comparison"
    assert "PERIOD A: 2024" in mock_gen.call_args[0][0]
    assert "PERIOD B: 2026" in mock_gen.call_args[0][0]
    assert [s.period for s in comp_resp.sources] == ["2024", "2026"]

    # Missing evidence in one comparison period -> insufficient_context, no Gemini call
    with patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen:
        missing_comp = run_rag_pipeline(
            "Compare paid leaves between 2020 and 2026.",
            settings,
            today=FIXED_TODAY,
            embedding_model=embedder,
        )
    mock_gen.assert_not_called()
    assert missing_comp.status == "insufficient_context"
    assert "2020" in missing_comp.answer
