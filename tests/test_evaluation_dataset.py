"""Tests for the evaluation dataset schema, manifest integrity, and DB isolation."""

from datetime import date
import json
from pathlib import Path

import pytest

from backend.app.config import Settings
from evaluation.run_evaluation import build_isolated_eval_settings

DATASET_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "dataset"


def test_evaluation_manifest_and_questions_schema() -> None:
    """All committed documents, ISO dates, and 30 evaluation questions are valid."""
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    questions = json.loads((DATASET_DIR / "questions.json").read_text(encoding="utf-8"))

    eval_ref = date.fromisoformat(manifest["evaluation_reference_date"])
    assert len(manifest["documents"]) >= 4

    doc_versions: dict[str, set[int]] = {}
    file_types: set[str] = set()
    has_future = False

    for doc in manifest["documents"]:
        key = doc["document_key"]
        ver_nums: set[int] = set()
        for ver in doc["versions"]:
            fpath = DATASET_DIR / ver["file_path"]
            assert fpath.is_file(), f"Missing dataset file: {fpath}"
            eff = date.fromisoformat(ver["effective_from"])
            if eff > eval_ref:
                has_future = True
            file_types.add(ver["file_type"])
            ver_nums.add(int(ver["version_number"]))
        doc_versions[key] = ver_nums

    assert {"txt", "docx", "pdf"}.issubset(file_types)
    assert has_future is True
    assert len(questions) == 30

    seen_ids: set[str] = set()
    categories: set[str] = set()
    for q in questions:
        assert q["question_id"] not in seen_ids
        seen_ids.add(q["question_id"])
        categories.add(q["category"])
        for ev in q["expected_versions"]:
            assert ev["version_number"] in doc_versions[ev["document_key"]]

    assert {
        "current",
        "historical",
        "comparison",
        "insufficient_context",
        "ambiguous_temporal",
        "freshness_future_edge",
    }.issubset(categories)


def test_isolated_evaluation_settings_cannot_touch_dev_database(tmp_path: Path) -> None:
    """Evaluation runner must reject sharing the development database path."""
    dev_settings = Settings(
        _env_file=None,
        database_path=tmp_path / "dev_db.sqlite",
    )
    isolated = build_isolated_eval_settings(
        tmp_path / "eval_ws", base_settings=dev_settings
    )
    assert isolated.database_path != dev_settings.database_path

    with pytest.raises(RuntimeError, match="matches production database path"):
        build_isolated_eval_settings(tmp_path, base_settings=Settings(_env_file=None, database_path=tmp_path / "metadata.db"))
