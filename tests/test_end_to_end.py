"""End-to-end regression tests for evaluation runner and demo seeding script."""

from pathlib import Path
from unittest.mock import patch

import math

from evaluation.run_evaluation import run_evaluation
from scripts.seed_demo_data import _build_settings_for_demo_dir, seed_demo_knowledge_base

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _E2EDummyEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "leave" in lower or "sick" in lower:
                vec[0] = 1.0
            elif "meal" in lower or "hotel" in lower or "travel" in lower:
                vec[1] = 1.0
            elif "password" in lower or "security" in lower or "laptop" in lower:
                vec[2] = 1.0
            else:
                vec[3] = 1.0
            norm = math.sqrt(sum(x * x for x in vec))
            vectors.append([x / norm for x in vec])
        return vectors


def test_retrieval_evaluation_runner_smoke(tmp_path: Path) -> None:
    """Verify full retrieval-only evaluation runner produces CSV, JSON, and Markdown report."""
    out_dir = tmp_path / "eval_results"
    with patch(
        "evaluation.run_evaluation.get_embedding_model",
        return_value=_E2EDummyEmbedder(),
    ):
        from backend.app.config import Settings

        fake_base = Settings(
            _env_file=None,
            app_env="testing",
            embedding_model=LOCAL_TOKENIZER,
            database_path=tmp_path / "never_touched.db",
        )
        with patch("evaluation.run_evaluation.get_settings", return_value=fake_base):
            summary = run_evaluation(
                mode="retrieval",
                limit=6,
                output_dir=out_dir,
            )

    assert summary["evaluation_mode"] == "retrieval"
    assert summary["configuration"]["dataset_questions"] == 6
    assert (out_dir / "retrieval_results.csv").is_file()
    assert (out_dir / "answer_results.csv").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "EVALUATION_REPORT.md").is_file()
    assert not (tmp_path / "never_touched.db").exists()


def test_seed_demo_knowledge_base_is_idempotent(tmp_path: Path) -> None:
    """Seeding demo data creates 3 versions once and skips duplicates when re-run."""
    demo_settings = _build_settings_for_demo_dir(tmp_path / "demo_data")
    # Point embedding_model to local fixture tokenizer while keeping dummy embedder
    demo_settings = demo_settings.model_copy(update={"embedding_model": LOCAL_TOKENIZER})

    with patch(
        "backend.app.retrieval.embeddings.get_embedding_model",
        return_value=_E2EDummyEmbedder(),
    ):
        first = seed_demo_knowledge_base(demo_settings)
        second = seed_demo_knowledge_base(demo_settings)

    assert first["created_versions"] == 3
    assert second["created_versions"] == 0
    assert second["skipped_versions"] == 3
