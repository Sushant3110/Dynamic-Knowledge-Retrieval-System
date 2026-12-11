"""Tests for centralised application configuration."""

from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import ValidationError
import pytest

from backend.app.config import PROJECT_ROOT, Settings
from backend.app.main import create_app


def test_default_configuration_values(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default settings values when no environment overrides are set."""
    for key in [
        "APP_NAME",
        "APP_VERSION",
        "APP_ENV",
        "HOST",
        "PORT",
        "LOG_LEVEL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "EMBEDDING_MODEL",
        "DATABASE_PATH",
        "UPLOAD_DIR",
        "MONITORED_DIR",
        "CHROMA_DIR",
    ]:
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.app_name == "Dynamic Knowledge Retrieval System"
    assert settings.app_version == "0.1.0"
    assert settings.app_env == "development"
    assert settings.host == "127.0.0.1"
    assert settings.port == 8000
    assert settings.log_level == "INFO"
    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.embedding_model == "all-MiniLM-L6-v2"
    assert settings.has_gemini_api_key() is False


def test_environment_variable_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify environment variables override default configuration."""
    db_path = tmp_path / "custom.db"
    monkeypatch.setenv("APP_NAME", "Custom RAG")
    monkeypatch.setenv("APP_VERSION", "0.2.0")
    monkeypatch.setenv("APP_ENV", "testing")
    monkeypatch.setenv("PORT", "9001")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("DATABASE_PATH", str(db_path))

    settings = Settings(_env_file=None)

    assert settings.app_name == "Custom RAG"
    assert settings.app_version == "0.2.0"
    assert settings.app_env == "testing"
    assert settings.port == 9001
    assert settings.log_level == "DEBUG"
    assert settings.gemini_model == "gemini-2.5-flash"
    assert settings.database_path == db_path


def test_configurable_gemini_model_and_secret_masking() -> None:
    """Verify Gemini model is configurable and API key is masked in repr/str."""
    fake_secret = "test-secret-key-do-not-expose"
    settings = Settings(
        _env_file=None,
        gemini_model="gemini-3.5-flash-lite",
        gemini_api_key=fake_secret,
    )

    assert settings.gemini_model == "gemini-3.5-flash-lite"
    assert settings.has_gemini_api_key() is True
    assert settings.get_gemini_api_key() == fake_secret
    assert fake_secret not in repr(settings)
    assert fake_secret not in str(settings)


def test_missing_api_key_does_not_prevent_startup(tmp_path: Path) -> None:
    """Backend startup must succeed even when GEMINI_API_KEY is missing."""
    settings = Settings(
        _env_file=None,
        gemini_api_key="",
        database_path=tmp_path / "startup.db",
        upload_dir=tmp_path / "uploads",
        monitored_dir=tmp_path / "monitored",
        chroma_dir=tmp_path / "chroma",
    )
    app = create_app(settings=settings)

    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200


def test_invalid_configuration_values_raise_validation_error() -> None:
    """Invalid port, log level, or empty model must fail validation."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, port=70000)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="VERBOSE")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="invalid_env")

    with pytest.raises(ValidationError):
        Settings(_env_file=None, gemini_model="   ")


def test_relative_paths_resolve_against_project_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Relative paths must resolve against PROJECT_ROOT regardless of CWD."""
    monkeypatch.chdir(tmp_path)
    settings = Settings(_env_file=None)

    assert settings.database_path == (PROJECT_ROOT / "data/metadata.db").resolve()
    assert settings.upload_dir == (PROJECT_ROOT / "data/uploads").resolve()
    assert settings.processed_dir == (PROJECT_ROOT / "data/processed").resolve()
    assert settings.monitored_dir == (PROJECT_ROOT / "data/monitored").resolve()
    assert settings.chroma_dir == (PROJECT_ROOT / "data/chroma").resolve()


def test_phase1_ingestion_config_defaults_and_validation() -> None:
    """Phase 1 upload and chunking settings validate limits accurately."""
    defaults = Settings(_env_file=None)
    assert defaults.max_file_size_mb == 20
    assert defaults.max_files_per_upload == 10
    assert defaults.chunk_size == 220
    assert defaults.chunk_overlap == 40

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_file_size_mb=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_files_per_upload=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=255, chunk_overlap=20)


def test_phase2_retrieval_config_defaults_and_validation() -> None:
    """Phase 2 embedding, ChromaDB, and RAG settings validate accurately."""
    defaults = Settings(_env_file=None)
    assert defaults.embedding_model == "all-MiniLM-L6-v2"
    assert defaults.embedding_device == "cpu"
    assert defaults.embedding_batch_size == 32
    assert defaults.chroma_collection == "knowledge_chunks"
    assert defaults.top_k == 5
    assert defaults.max_top_k == 20
    assert defaults.max_question_length == 2000
    assert defaults.max_context_chars == 16000
    assert defaults.distance_threshold == 1.4

    disabled = Settings(_env_file=None, distance_threshold="")
    assert disabled.distance_threshold is None

    with pytest.raises(ValidationError):
        Settings(_env_file=None, top_k=25, max_top_k=20)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, embedding_batch_size=0)

    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_context_chars=0)
