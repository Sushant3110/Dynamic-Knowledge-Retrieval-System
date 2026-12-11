"""API tests for document version management, monitoring, and synchronisation endpoints."""

import math
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from backend.app.config import Settings
from backend.app.main import create_app

LOCAL_TOKENIZER = str(Path(__file__).resolve().parent / "fixtures" / "local_tokenizer.json")


class _VersionApiEmbedder:
    max_seq_length = 256

    def get_sentence_embedding_dimension(self) -> int:
        return 384

    def encode(self, texts, **_kwargs):
        vectors = []
        for text in texts:
            vec = [0.0] * 384
            vec[0] = 1.0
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
    settings = Settings(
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
    settings.monitored_dir.mkdir(parents=True, exist_ok=True)
    return settings


def test_version_upload_history_current_and_ownership_endpoints(tmp_path: Path) -> None:
    """Test version upload, history, specific version, ownership checks, and retry indexing."""
    app = create_app(settings=_build_settings(tmp_path))

    with TestClient(app) as client:
        # Phase 0 & Phase 2 regression check
        assert client.get("/health").status_code == 200

        # Create doc1 and doc2
        r1 = client.post(
            "/documents/upload",
            data={"effective_from": "2024-01-01"},
            files=[("files", ("policy_2024.txt", b"18 paid leaves.", "text/plain"))],
        )
        r2 = client.post(
            "/documents/upload",
            data={"effective_from": "2024-01-01"},
            files=[("files", ("other.txt", b"Other policy.", "text/plain"))],
        )
        doc1_id = r1.json()["results"][0]["document_id"]
        v1_id = r1.json()["results"][0]["version_id"]
        doc2_id = r2.json()["results"][0]["document_id"]

        # Upload v2 of doc1
        v2_resp = client.post(
            f"/documents/{doc1_id}/versions",
            data={"effective_from": "2026-01-01"},
            files={"file": ("policy_2026.txt", b"24 paid leaves.", "text/plain")},
        )
        assert v2_resp.status_code == 200
        v2_body = v2_resp.json()
        assert v2_body["status"] == "published"
        assert v2_body["version_number"] == 2
        v2_id = v2_body["version_id"]

        # History & specific version & ownership validation
        hist = client.get(f"/documents/{doc1_id}/versions")
        assert hist.status_code == 200
        assert len(hist.json()) == 2
        assert hist.json()[1]["is_currently_applicable"] is True

        v2_detail = client.get(f"/documents/{doc1_id}/versions/{v2_id}")
        assert v2_detail.status_code == 200
        assert v2_detail.json()["effective_from"] == "2026-01-01"

        assert client.get(f"/documents/{doc2_id}/versions/{v2_id}").status_code == 404
        assert client.get("/documents/unknown-doc/versions").status_code == 404
        assert client.get(f"/documents/{doc1_id}/versions/unknown-ver").status_code == 404

        # Current applicable version
        cur = client.get(f"/documents/{doc1_id}/current")
        assert cur.status_code == 200
        assert cur.json()["has_applicable_version"] is True
        assert cur.json()["current_version"]["version_id"] == v2_id

        # Simulate failed indexing on v3, verify retry endpoint publishes it
        with patch(
            "backend.app.retrieval.retriever.embed_texts",
            side_effect=RuntimeError("Temporary embed error"),
        ):
            v3_fail = client.post(
                f"/documents/{doc1_id}/versions",
                data={"effective_from": "2026-06-01"},
                files={"file": ("policy_mid2026.txt", b"25 paid leaves.", "text/plain")},
            )
        assert v3_fail.status_code == 200
        assert v3_fail.json()["publication_status"] == "failed"
        v3_id = v3_fail.json()["version_id"]

        cur_with_warn = client.get(f"/documents/{doc1_id}/current")
        assert cur_with_warn.json()["current_version"]["version_id"] == v2_id
        assert len(cur_with_warn.json()["warnings"]) >= 1

        retry_ok = client.post(f"/documents/{doc1_id}/versions/{v3_id}/index")
        assert retry_ok.status_code == 200
        assert retry_ok.json()["publication_status"] == "published"


def test_monitor_and_sync_endpoints(tmp_path: Path) -> None:
    """Test monitor registration, manual refresh, sync status, and future-only current handling."""
    settings = _build_settings(tmp_path)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        # Future-only document returns has_applicable_version=False
        up = client.post(
            "/documents/upload",
            data={"effective_from": "2099-01-01"},
            files=[("files", ("future_policy.txt", b"Initial monitored content.", "text/plain"))],
        )
        doc_id = up.json()["results"][0]["document_id"]
        cur = client.get(f"/documents/{doc_id}/current")
        assert cur.status_code == 200
        assert cur.json()["has_applicable_version"] is False

        monitored_file = settings.monitored_dir / "future_policy.txt"
        monitored_file.write_bytes(b"Initial monitored content.")

        reg = client.post(
            f"/documents/{doc_id}/monitor",
            json={"file_path": "future_policy.txt"},
        )
        assert reg.status_code == 200
        assert reg.json()["content_matches_current"] is True

        # Unsafe path rejected
        assert (
            client.post(
                f"/documents/{doc_id}/monitor",
                json={"file_path": "../escape.txt"},
            ).status_code
            == 400
        )

        # Modify file and refresh
        monitored_file.write_bytes(b"Updated monitored content for 2026.")
        ref = client.post("/sync/refresh", json={"effective_from": "2026-01-01"})
        assert ref.status_code == 200
        assert ref.json()["updated"] == 1

        st = client.get("/sync/status")
        assert st.status_code == 200
        assert st.json()[0]["sync_status"] == "updated"
