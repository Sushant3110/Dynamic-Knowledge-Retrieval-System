"""Tests for the evaluation-only traditional RAG baseline."""

from datetime import date
import io
import math
from pathlib import Path
from unittest.mock import patch

from backend.app.config import Settings
from backend.app.ingestion.pipeline import ingest_stream
from backend.app.retrieval.retriever import retrieve_version_aware_chunks
from backend.app.services.version_manager import create_new_version_from_stream
from evaluation.baseline import run_baseline_rag, run_baseline_retrieval

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _BaselineDummyEmbedder:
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


def test_baseline_retrieves_all_published_versions_while_version_aware_filters(
    tmp_path: Path,
) -> None:
    """Traditional baseline ignores effective_from while version-aware selects strictly eligible version."""
    settings = _settings(tmp_path)
    embedder = _BaselineDummyEmbedder()

    v1 = ingest_stream(
        file_obj=io.BytesIO(b"2024 leave policy: 18 paid leaves annually."),
        raw_filename="p2024.txt",
        settings=settings,
        effective_from="2024-01-01",
        embedding_model=embedder,
    )
    v2 = create_new_version_from_stream(
        document_id=v1.document_id,
        file_obj=io.BytesIO(b"2026 leave policy: 24 paid leaves annually."),
        raw_filename="p2026.txt",
        effective_from="2026-01-01",
        settings=settings,
        embedding_model=embedder,
    )

    base_chunks, _ = run_baseline_retrieval(
        "How many paid leaves?", settings, embedding_model=embedder
    )
    assert {c.version_id for c in base_chunks} == {v1.version_id, v2["version_id"]}

    va_res = retrieve_version_aware_chunks(
        "How many paid leaves?",
        settings,
        mode="current",
        today=date(2026, 12, 11),
        embedding_model=embedder,
    )
    assert [c.version_id for c in va_res.chunks] == [v2["version_id"]]

    with patch(
        "evaluation.baseline.generate_text",
        return_value="Employees receive 24 paid leaves [S1].",
    ):
        resp = run_baseline_rag(
            "How many paid leaves?",
            settings,
            is_comparison=True,
            embedding_model=embedder,
        )
    assert resp.status == "answered"
    assert resp.sources[0].source_id == "S1"
