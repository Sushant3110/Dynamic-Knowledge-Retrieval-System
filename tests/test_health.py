"""Tests for FastAPI root and health endpoints."""

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app


def _build_test_settings(tmp_path: Path) -> Settings:
    """Create isolated test settings pointing at temporary directories."""
    return Settings(
        _env_file=None,
        app_env="testing",
        gemini_api_key="",
        database_path=tmp_path / "test_metadata.db",
        upload_dir=tmp_path / "uploads",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )


def test_root_endpoint_returns_project_info(tmp_path: Path) -> None:
    """GET / returns HTTP 200 and expected application metadata."""
    settings = _build_test_settings(tmp_path)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": "Dynamic Knowledge Retrieval System",
        "version": "0.1.0",
        "message": "Backend is running",
    }


def test_health_endpoint_when_sqlite_is_available(tmp_path: Path) -> None:
    """GET /health returns HTTP 200 and connected status when SQLite works."""
    settings = _build_test_settings(tmp_path)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "healthy",
        "database": "connected",
    }


def test_health_endpoint_when_sqlite_is_unavailable(tmp_path: Path) -> None:
    """GET /health returns HTTP 503 when SQLite is unavailable."""
    settings = _build_test_settings(tmp_path)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        invalid_dir = tmp_path / "not_a_db_file"
        invalid_dir.mkdir()
        app.state.settings.database_path = invalid_dir

        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "unhealthy",
        "database": "unavailable",
    }


def test_health_endpoint_does_not_call_gemini(tmp_path: Path) -> None:
    """GET /health must never invoke the Gemini LLM integration."""
    settings = _build_test_settings(tmp_path)
    app = create_app(settings=settings)

    with patch("backend.app.services.llm.ChatGoogleGenerativeAI") as mock_llm:
        with TestClient(app) as client:
            response = client.get("/health")

    assert response.status_code == 200
    mock_llm.assert_not_called()


def test_swagger_docs_accessible(tmp_path: Path) -> None:
    """FastAPI OpenAPI Swagger UI must be accessible at /docs."""
    settings = _build_test_settings(tmp_path)
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/docs")

    assert response.status_code == 200
