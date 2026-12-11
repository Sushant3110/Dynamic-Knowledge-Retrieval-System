"""API tests for indexing, semantic search, and RAG question-answering endpoints."""

import math
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from backend.app.config import Settings
from backend.app.main import create_app

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _ApiDummyEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = [0.0] * 384
            if "leave" in lower or "paid" in lower or "manager" in lower:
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
        return_value=_ApiDummyEmbedder(),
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
        distance_threshold=0.5,
    )


def test_manual_indexing_search_and_ask_flow(tmp_path: Path) -> None:
    """Test upload, manual index skip, search (no Gemini), ask (mocked Gemini), and regressions."""
    app = create_app(settings=_build_settings(tmp_path))

    with TestClient(app) as client:
        # Phase 0 regression check
        assert client.get("/health").status_code == 200

        # Empty KB search & ask
        empty_search = client.post("/query/search", json={"question": "How many paid leaves?"})
        assert empty_search.status_code == 200
        assert empty_search.json()["retrieved_chunk_count"] == 0

        with patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen:
            empty_ask = client.post("/query/ask", json={"question": "How many paid leaves?"})
        assert empty_ask.status_code == 200
        assert empty_ask.json()["status"] == "insufficient_context"
        mock_gen.assert_not_called()

        # Upload a policy document (auto-indexed)
        upload = client.post(
            "/documents/upload",
            files=[
                (
                    "files",
                    (
                        "leave_policy.txt",
                        b"Employees are entitled to 24 paid leaves annually.",
                        "text/plain",
                    ),
                )
            ],
        )
        assert upload.status_code == 200
        doc_id = upload.json()["results"][0]["document_id"]
        assert upload.json()["results"][0]["index_status"] == "indexed"

        # Manual index endpoint on already-indexed document skips cleanly; unknown returns 404
        idx_ok = client.post(f"/documents/{doc_id}/index")
        assert idx_ok.status_code == 200
        assert idx_ok.json()["index_status"] == "indexed"
        assert client.post("/documents/unknown-id/index").status_code == 404

        # Retrieval-only search must not call Gemini
        with patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen:
            search_resp = client.post(
                "/query/search",
                json={"question": "How many paid leaves?", "top_k": 3},
            )
        assert search_resp.status_code == 200
        assert search_resp.json()["retrieved_chunk_count"] == 1
        mock_gen.assert_not_called()

        # Question answering calls Gemini and resolves citation
        with patch(
            "backend.app.retrieval.rag_pipeline.generate_text",
            return_value="Employees receive 24 paid leaves annually. [S1]",
        ):
            ask_resp = client.post(
                "/query/ask",
                json={"question": "How many paid leaves?", "document_ids": [doc_id]},
            )
        assert ask_resp.status_code == 200
        body = ask_resp.json()
        assert body["status"] == "answered"
        assert body["sources"][0]["filename"] == "leave_policy.txt"

        # Insufficient context for unrelated question
        with patch("backend.app.retrieval.rag_pipeline.generate_text") as mock_gen:
            irrelevant_ask = client.post(
                "/query/ask",
                json={"question": "What is annual revenue?"},
            )
        assert irrelevant_ask.status_code == 200
        assert irrelevant_ask.json()["status"] == "insufficient_context"
        mock_gen.assert_not_called()


def test_query_validation_and_error_responses(tmp_path: Path) -> None:
    """Validate empty question, invalid top_k, unknown filter, retrieval failure, and Gemini errors."""
    app = create_app(settings=_build_settings(tmp_path))

    with TestClient(app) as client:
        assert client.post("/query/ask", json={"question": "   "}).status_code == 422
        assert client.post("/query/search", json={"question": "leaves", "top_k": 0}).status_code == 422
        assert client.post("/query/search", json={"question": "leaves", "top_k": 50}).status_code == 400
        assert (
            client.post(
                "/query/search",
                json={"question": "leaves", "document_ids": ["nonexistent-doc"]},
            ).status_code
            == 404
        )

        # Retrieval failure -> HTTP 500
        with patch(
            "backend.app.api.query.retrieve_relevant_chunks",
            side_effect=RuntimeError("Chroma corrupted"),
        ):
            assert client.post("/query/search", json={"question": "leaves"}).status_code == 500

        # Gemini failure -> HTTP 502 / 503 / 504
        with patch(
            "backend.app.api.query.run_rag_pipeline",
            side_effect=ConnectionError("Network error while connecting to Gemini API"),
        ):
            assert client.post("/query/ask", json={"question": "leaves"}).status_code == 503

        with patch(
            "backend.app.api.query.run_rag_pipeline",
            side_effect=TimeoutError("Gemini request timed out"),
        ):
            assert client.post("/query/ask", json={"question": "leaves"}).status_code == 504

        with patch(
            "backend.app.api.query.run_rag_pipeline",
            side_effect=RuntimeError("Gemini API rate limit exceeded"),
        ):
            assert client.post("/query/ask", json={"question": "leaves"}).status_code == 502
