"""Centralised environment-based application configuration."""

from functools import lru_cache
import logging
from pathlib import Path
from typing import Any

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VALID_LOG_LEVELS = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
VALID_APP_ENVS = {"development", "testing", "staging", "production"}

# all-MiniLM-L6-v2 supports up to 256 WordPiece tokens including [CLS] and [SEP].
EMBEDDING_MAX_SEQ_LENGTH = 256
RESERVED_SPECIAL_TOKENS = 2
MAX_CHUNK_TOKEN_BUDGET = EMBEDDING_MAX_SEQ_LENGTH - RESERVED_SPECIAL_TOKENS


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = Field(default="Dynamic Knowledge Retrieval System")
    app_version: str = Field(default="0.1.0")
    app_env: str = Field(default="development")
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = Field(default="INFO")

    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    gemini_model: str = Field(default="gemini-3.5-flash-lite")

    embedding_model: str = Field(default="all-MiniLM-L6-v2")
    embedding_device: str = Field(default="cpu")
    embedding_batch_size: int = Field(default=32, gt=0)
    chroma_collection: str = Field(default="knowledge_chunks")

    top_k: int = Field(default=5, gt=0)
    max_top_k: int = Field(default=20, gt=0)
    max_question_length: int = Field(default=2000, gt=0)
    max_context_chars: int = Field(default=16000, gt=0)
    distance_threshold: float | None = Field(default=1.4, ge=0.0, le=2.0)

    database_path: Path = Field(default=Path("data/metadata.db"))
    upload_dir: Path = Field(default=Path("data/uploads"))
    processed_dir: Path = Field(default=Path("data/processed"))
    monitored_dir: Path = Field(default=Path("data/monitored"))
    chroma_dir: Path = Field(default=Path("data/chroma"))

    max_file_size_mb: int = Field(default=20, gt=0)
    max_files_per_upload: int = Field(default=10, gt=0)
    chunk_size: int = Field(default=220, gt=0)
    chunk_overlap: int = Field(default=40, ge=0)

    @field_validator(
        "app_name",
        "app_version",
        "host",
        "gemini_model",
        "embedding_model",
        "embedding_device",
        "chroma_collection",
    )
    @classmethod
    def validate_non_empty_string(cls, value: str) -> str:
        """Ensure required string settings are not blank."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Configuration value must not be empty.")
        return cleaned

    @field_validator("distance_threshold", mode="before")
    @classmethod
    def parse_optional_threshold(cls, value: Any) -> Any:
        """Allow blank or 'none' values to disable the cosine-distance threshold."""
        if value is None:
            return None
        if isinstance(value, str) and value.strip().lower() in {"", "none", "null"}:
            return None
        return value

    @field_validator("app_env")
    @classmethod
    def validate_app_env(cls, value: str) -> str:
        """Validate the application environment name."""
        normalized = value.strip().lower()
        if normalized not in VALID_APP_ENVS:
            allowed = ", ".join(sorted(VALID_APP_ENVS))
            raise ValueError(f"APP_ENV must be one of: {allowed}.")
        return normalized

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Validate and normalize the logging level."""
        normalized = value.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            allowed = ", ".join(sorted(VALID_LOG_LEVELS))
            raise ValueError(f"LOG_LEVEL must be one of: {allowed}.")
        return normalized

    @model_validator(mode="after")
    def validate_and_resolve(self) -> "Settings":
        """Resolve local paths relative to PROJECT_ROOT and validate limits."""
        self.database_path = _resolve_path(self.database_path)
        self.upload_dir = _resolve_path(self.upload_dir)
        self.processed_dir = _resolve_path(self.processed_dir)
        self.monitored_dir = _resolve_path(self.monitored_dir)
        self.chroma_dir = _resolve_path(self.chroma_dir)

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE.")
        if self.chunk_size > MAX_CHUNK_TOKEN_BUDGET:
            raise ValueError(
                f"CHUNK_SIZE ({self.chunk_size}) exceeds embedding token budget "
                f"({MAX_CHUNK_TOKEN_BUDGET} content tokens within {EMBEDDING_MAX_SEQ_LENGTH} max sequence length)."
            )
        if self.top_k > self.max_top_k:
            raise ValueError("TOP_K must not exceed MAX_TOP_K.")
        return self

    @property
    def max_file_size_bytes(self) -> int:
        """Return the maximum permitted upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    def get_gemini_api_key(self) -> str:
        """Return the configured Gemini API key string without logging it."""
        return self.gemini_api_key.get_secret_value().strip()

    def has_gemini_api_key(self) -> bool:
        """Return True if a non-empty Gemini API key is configured."""
        return bool(self.get_gemini_api_key())


def _resolve_path(path_value: Path) -> Path:
    """Resolve a path relative to PROJECT_ROOT unless already absolute."""
    if not str(path_value).strip():
        raise ValueError("Configured path must not be empty.")
    if path_value.is_absolute():
        return path_value
    return (PROJECT_ROOT / path_value).resolve()


def configure_logging(log_level: str) -> None:
    """Configure standard Python logging with a readable format."""
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        level=numeric_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )


def ensure_data_directories(settings: Settings) -> None:
    """Create local data directories if they do not exist."""
    settings.database_path.parent.mkdir(parents=True, exist_ok=True)
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    settings.monitored_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
