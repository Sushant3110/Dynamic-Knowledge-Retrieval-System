"""Tests for best-effort conflicting-information handling across logical documents."""

from datetime import date
import io
import math
from pathlib import Path
from unittest.mock import patch

from backend.app.config import Settings
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.rag_pipeline import run_rag_pipeline

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")
FIXED_TODAY = date(2026, 12, 11)


class _ConflictEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for _ in texts:
            vec = [0.0] * 384
            vec[0] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        app_env="testing",
        gemini_api_key="fake-key",
        embedding_model=LOCAL_TOKENIZER,
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )


def test_conflicting_information_across_documents_and_invalid_conflict_handling(
    tmp_path: Path,
) -> None:
    """Conflicting sources yield conflicting_information; invalid conflict citations fail safely."""
    settings = _settings(tmp_path)
    embedder = _ConflictEmbedder()

    ingest_stream(
        file_obj=io.BytesIO(b"Employee Leave Policy: Employees receive 24 paid leaves annually."),
        raw_filename="leave_policy.txt",
        settings=settings,
        effective_from="2026-01-01",
        embedding_model=embedder,
    )
    ingest_stream(
        file_obj=io.BytesIO(b"Employee Handbook: Employees receive 20 paid leaves annually."),
        raw_filename="employee_handbook.txt",
        settings=settings,
        effective_from="2026-01-01",
        embedding_model=embedder,
    )

    with patch(
        "backend.app.retrieval.rag_pipeline.generate_text",
        return_value=(
            "The available documents contain conflicting information. "
            "leave_policy.txt states 24 paid leaves [S1], while employee_handbook.txt "
            "states 20 paid leaves [S2]."
        ),
    ):
        resp = run_rag_pipeline(
            "How many paid leaves do employees receive?",
            settings,
            today=FIXED_TODAY,
            embedding_model=embedder,
        )

    assert resp.status == "conflicting_information"
    assert len(resp.sources) == 2
    assert {s.source_id for s in resp.sources} == {"S1", "S2"}

    # Invalid conflict response citing fabricated S9 -> unverified_answer with no fabricated sources
    with patch(
        "backend.app.retrieval.rag_pipeline.generate_text",
        side_effect=[
            "The available documents contain conflicting information [S1] vs [S9].",
            "The available documents contain conflicting information [S1] vs [S9].",
        ],
    ):
        bad_resp = run_rag_pipeline(
            "How many paid leaves do employees receive?",
            settings,
            today=FIXED_TODAY,
            embedding_model=embedder,
        )

    assert bad_resp.status == "unverified_answer"
    assert [s.source_id for s in bad_resp.sources] == ["S1"]
    assert any("S9" in w for w in bad_resp.warnings)
