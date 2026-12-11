"""API integration tests for Phase 4 version-aware search and Q&A endpoints."""

from datetime import date
import math
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from backend.app.config import Settings
from backend.app.main import create_app

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")
FIXED_TODAY = date(2026, 12, 11)


class _VersionApiEmbedder:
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


@pytest.fixture(autouse=True)
def _mock_embedder():
    with patch(
        "backend.app.retrieval.embeddings.get_embedding_model",
        return_value=_VersionApiEmbedder(),
    ):
        yield


def _build_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        app_env="testing",
        gemini_api_key="fake-api-key",
        embedding_model=LOCAL_TOKENIZER,
        database_path=tmp_path / "metadata.db",
        upload_dir=tmp_path / "uploads",
        processed_dir=tmp_path / "processed",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )


def test_version_aware_search_and_ask_endpoints(tmp_path: Path) -> None:
    """Test current, historical, year-auto, explicit date, comparison, and clarification APIs."""
    app = create_app(settings=_build_settings(tmp_path))

    with TestClient(app) as client:
        # Upload 2024 -> 2025 -> 2026 versions of one logical document
        u1 = client.post(
            "/documents/upload",
            data={"effective_from": "2024-01-01"},
            files=[("files", ("policy_2024.txt", b"Employees receive 18 paid leaves in 2024.", "text/plain"))],
        )
        assert u1.status_code == 200
        doc_id = u1.json()["results"][0]["document_id"]

        u2 = client.post(
            f"/documents/{doc_id}/versions",
            data={"effective_from": "2025-01-01"},
            files={"file": ("policy_2025.txt", b"Employees receive 21 paid leaves in 2025.", "text/plain")},
        )
        assert u2.status_code == 200

        u3 = client.post(
            f"/documents/{doc_id}/versions",
            data={"effective_from": "2026-01-01"},
            files={"file": ("policy_2026.txt", b"Employees receive 24 paid leaves in 2026.", "text/plain")},
        )
        assert u3.status_code == 200

        # 1. Search with historical explicit date (no Gemini call)
        with patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen:
            hist_search = client.post(
                "/query/search",
                json={
                    "question": "How many paid leaves?",
                    "mode": "historical",
                    "as_of_date": "2024-06-15",
                },
            )
        mock_gen.assert_not_called()
        assert hist_search.status_code == 200
        hs_json = hist_search.json()
        assert hs_json["query_mode"] == "historical"
        assert hs_json["reference_date"] == "2024-06-15"
        assert hs_json["results"][0]["version_number"] == 1
        assert hs_json["results"][0]["effective_from"] == "2024-01-01"

        # 2. Ask with auto year extraction -> Version 1 (2024)
        with patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            return_value="Employees received 18 paid leaves in 2024. [S1]",
        ):
            auto_hist = client.post(
                "/query/ask",
                json={"question": "How many paid leaves did employees receive in 2024?"},
            )
        assert auto_hist.status_code == 200
        ah_json = auto_hist.json()
        assert ah_json["status"] == "answered"
        assert ah_json["query_mode"] == "historical"
        assert ah_json["sources"][0]["version_number"] == 1
        assert ah_json["sources"][0]["effective_from"] == "2024-01-01"

        # 3. Ask current -> Version 3 (2026)
        with patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            return_value="Employees receive 24 paid leaves annually. [S1]",
        ):
            curr_ask = client.post(
                "/query/ask",
                json={"question": "How many paid leaves do employees receive?", "mode": "current"},
            )
        assert curr_ask.status_code == 200
        assert curr_ask.json()["sources"][0]["version_number"] == 3

        # 4. Comparison search + ask
        comp_search = client.post(
            "/query/search",
            json={
                "question": "Compare paid leaves",
                "mode": "comparison",
                "comparison_dates": ["2024-06-15", "2026-06-15"],
            },
        )
        assert comp_search.status_code == 200
        assert len(comp_search.json()["comparison_results"]) == 2
        assert comp_search.json()["comparison_results"][0]["results"][0]["version_number"] == 1
        assert comp_search.json()["comparison_results"][1]["results"][0]["version_number"] == 3

        with patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            return_value="Paid leaves rose from 18 [S1] to 24 [S2].",
        ):
            comp_ask = client.post(
                "/query/ask",
                json={
                    "question": "How did paid leave entitlement change between 2024 and 2026?",
                    "mode": "auto",
                },
            )
        assert comp_ask.status_code == 200
        ca_json = comp_ask.json()
        assert ca_json["status"] == "answered"
        assert ca_json["query_mode"] == "comparison"
        assert [s["version_number"] for s in ca_json["sources"]] == [1, 3]

        # 5. Clarification response & invalid request errors
        clarify = client.post(
            "/query/ask",
            json={"question": "What was the policy a long time ago?"},
        )
        assert clarify.status_code == 200
        assert clarify.json()["status"] == "clarification_required"

        assert (
            client.post(
                "/query/ask",
                json={"question": "What is policy?", "mode": "invalid_mode"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/query/ask",
                json={"question": "What is policy?", "mode": "historical", "as_of_date": "2025-02-30"},
            ).status_code
            == 400
        )
        assert (
            client.post(
                "/query/ask",
                json={"question": "What is policy?", "mode": "current", "as_of_date": "2024-06-15"},
            ).status_code
            == 400
        )
