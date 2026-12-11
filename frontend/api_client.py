"""Centralised HTTP API client for communicating with the FastAPI backend."""

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class FrontendConfig:
    """Frontend runtime configuration loaded from environment variables."""

    backend_api_url: str = "http://127.0.0.1:8000"
    api_timeout_seconds: float = 180.0
    health_timeout_seconds: float = 5.0
    default_top_k: int = 5
    max_top_k: int = 20
    max_file_size_mb: int = 20
    max_files_per_upload: int = 10


def _read_int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
        return parsed if parsed >= minimum else default
    except ValueError:
        return default


def _read_float_env(name: str, default: float, *, minimum: float = 0.5) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = float(raw.strip())
        return parsed if parsed >= minimum else default
    except ValueError:
        return default


def load_frontend_config() -> FrontendConfig:
    """Load non-sensitive frontend configuration without reading Gemini credentials."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)

    base_url = (
        os.getenv("BACKEND_API_URL") or "http://127.0.0.1:8000"
    ).strip().rstrip("/")
    max_top_k = _read_int_env("MAX_TOP_K", 20, minimum=1)
    default_top_k = min(_read_int_env("TOP_K", 5, minimum=1), max_top_k)

    return FrontendConfig(
        backend_api_url=base_url or "http://127.0.0.1:8000",
        api_timeout_seconds=_read_float_env("API_TIMEOUT_SECONDS", 180.0, minimum=1.0),
        health_timeout_seconds=_read_float_env("HEALTH_TIMEOUT_SECONDS", 5.0, minimum=0.5),
        default_top_k=default_top_k,
        max_top_k=max_top_k,
        max_file_size_mb=_read_int_env("MAX_FILE_SIZE_MB", 20, minimum=1),
        max_files_per_upload=_read_int_env("MAX_FILES_PER_UPLOAD", 10, minimum=1),
    )


class BackendAPIError(Exception):
    """Structured error raised when a FastAPI backend request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        kind: str = "api_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.kind = kind


def _extract_error_detail(response: requests.Response) -> str:
    """Extract safe, readable error details from FastAPI JSON or text responses."""
    try:
        payload = response.json()
    except ValueError:
        text = (response.text or "").strip()
        if text and len(text) <= 300:
            return text
        return f"Backend returned HTTP {response.status_code}."

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list) and detail:
            messages: list[str] = []
            for item in detail[:3]:
                if isinstance(item, dict) and item.get("msg"):
                    loc = item.get("loc")
                    prefix = (
                        f"{loc[-1]}: "
                        if isinstance(loc, (list, tuple)) and loc
                        else ""
                    )
                    messages.append(f"{prefix}{item['msg']}")
                else:
                    messages.append(str(item))
            return "; ".join(messages)
        if isinstance(payload.get("message"), str) and payload["message"].strip():
            return payload["message"].strip()

    return f"Backend returned HTTP {response.status_code}."


class BackendAPIClient:
    """HTTP client encapsulating all FastAPI endpoints used by Streamlit."""

    def __init__(
        self,
        config: FrontendConfig | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or load_frontend_config()
        self.base_url = self.config.backend_api_url.rstrip("/")
        self.session = session or requests.Session()

    def _url(self, path: str) -> str:
        clean_path = path if path.startswith("/") else f"/{path}"
        return f"{self.base_url}{clean_path}"

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        timeout_hint: str | None = None,
        **kwargs: Any,
    ) -> Any:
        effective_timeout = timeout or self.config.api_timeout_seconds
        url = self._url(path)
        try:
            response = self.session.request(
                method,
                url,
                timeout=effective_timeout,
                **kwargs,
            )
        except requests.Timeout as exc:
            base_msg = (
                f"Request to {path} timed out after {int(effective_timeout)}s."
            )
            if timeout_hint:
                base_msg = f"{base_msg} {timeout_hint}"
            raise BackendAPIError(base_msg, kind="timeout") from exc
        except requests.ConnectionError as exc:
            raise BackendAPIError(
                f"Unable to reach FastAPI backend at {self.base_url}. "
                "Verify that the backend server is running.",
                kind="connection",
            ) from exc
        except requests.RequestException as exc:
            raise BackendAPIError(
                f"HTTP request failed: {exc}",
                kind="request_error",
            ) from exc

        if response.status_code >= 400:
            detail = _extract_error_detail(response)
            kind = (
                "validation"
                if response.status_code in (400, 404, 422)
                else "server_error"
            )
            raise BackendAPIError(
                detail,
                status_code=response.status_code,
                kind=kind,
            )

        try:
            return response.json()
        except ValueError as exc:
            raise BackendAPIError(
                f"Backend returned invalid JSON from {path}.",
                status_code=response.status_code,
                kind="invalid_json",
            ) from exc

    def check_health(self) -> dict[str, Any]:
        """Check FastAPI health endpoint without caching failed connections forever."""
        url = self._url("/health")
        try:
            response = self.session.request(
                "GET",
                url,
                timeout=self.config.health_timeout_seconds,
            )
        except requests.Timeout:
            return {
                "state": "unavailable",
                "database": "unknown",
                "message": "Backend health check timed out.",
            }
        except requests.ConnectionError:
            return {
                "state": "unavailable",
                "database": "unknown",
                "message": f"Backend is not reachable at {self.base_url}.",
            }
        except requests.RequestException:
            return {
                "state": "unavailable",
                "database": "unknown",
                "message": "Backend health check failed.",
            }

        try:
            payload = response.json()
        except ValueError:
            return {
                "state": "unhealthy",
                "database": "unknown",
                "message": "Backend health endpoint returned invalid JSON.",
            }

        db_status = str(payload.get("database") or "unknown")
        if response.status_code == 200 and payload.get("status") == "healthy":
            return {
                "state": "online",
                "database": db_status,
                "message": "Backend online (SQLite connected).",
            }

        return {
            "state": "unhealthy",
            "database": db_status,
            "message": f"Backend unhealthy (database: {db_status}).",
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """Retrieve registered logical documents (`GET /documents`)."""
        data = self._request(
            "GET",
            "/documents",
            timeout=self.config.health_timeout_seconds * 3,
        )
        return list(data) if isinstance(data, list) else []

    def get_document_details(self, document_id: str) -> dict[str, Any]:
        """Retrieve detailed metadata and versions (`GET /documents/{document_id}`)."""
        return dict(self._request("GET", f"/documents/{document_id}"))

    def get_document_versions(self, document_id: str) -> list[dict[str, Any]]:
        """Retrieve complete version history (`GET /documents/{document_id}/versions`)."""
        data = self._request("GET", f"/documents/{document_id}/versions")
        return list(data) if isinstance(data, list) else []

    def get_document_version(
        self, document_id: str, version_id: str
    ) -> dict[str, Any]:
        """Retrieve metadata for one version (`GET /documents/{document_id}/versions/{version_id}`)."""
        return dict(
            self._request("GET", f"/documents/{document_id}/versions/{version_id}")
        )

    def get_current_version(self, document_id: str) -> dict[str, Any]:
        """Retrieve current applicable version & warnings (`GET /documents/{document_id}/current`)."""
        return dict(self._request("GET", f"/documents/{document_id}/current"))

    def upload_documents(
        self,
        files: list[tuple[str, bytes, str]],
        *,
        effective_from: str | None = None,
    ) -> dict[str, Any]:
        """Upload one or more new documents (`POST /documents/upload`). Never auto-retried."""
        multipart = [("files", file_tuple) for file_tuple in files]
        data: dict[str, str] = {}
        if effective_from and effective_from.strip():
            data["effective_from"] = effective_from.strip()

        return dict(
            self._request(
                "POST",
                "/documents/upload",
                files=multipart,
                data=data or None,
                timeout=self.config.api_timeout_seconds,
                timeout_hint=(
                    "Do not immediately re-upload; refresh the document list first "
                    "to check whether ingestion already completed."
                ),
            )
        )

    def upload_document_version(
        self,
        document_id: str,
        file_tuple: tuple[str, bytes, str],
        *,
        effective_from: str,
    ) -> dict[str, Any]:
        """Upload a new version for an existing document (`POST /documents/{document_id}/versions`)."""
        return dict(
            self._request(
                "POST",
                f"/documents/{document_id}/versions",
                files={"file": file_tuple},
                data={"effective_from": effective_from.strip()},
                timeout=self.config.api_timeout_seconds,
                timeout_hint=(
                    "Do not immediately re-submit; refresh version history first "
                    "to verify whether the new version was already processed."
                ),
            )
        )

    def retry_document_index(self, document_id: str) -> dict[str, Any]:
        """Retry indexing for a document's initial version (`POST /documents/{document_id}/index`)."""
        return dict(
            self._request(
                "POST",
                f"/documents/{document_id}/index",
                timeout=self.config.api_timeout_seconds,
            )
        )

    def retry_version_index(
        self, document_id: str, version_id: str
    ) -> dict[str, Any]:
        """Retry indexing for a specific version (`POST /documents/{document_id}/versions/{version_id}/index`)."""
        return dict(
            self._request(
                "POST",
                f"/documents/{document_id}/versions/{version_id}/index",
                timeout=self.config.api_timeout_seconds,
            )
        )

    def register_monitored_file(
        self, document_id: str, file_path: str
    ) -> dict[str, Any]:
        """Register a monitored local file (`POST /documents/{document_id}/monitor`)."""
        return dict(
            self._request(
                "POST",
                f"/documents/{document_id}/monitor",
                json={"file_path": file_path.strip()},
            )
        )

    def refresh_sync(self, *, effective_from: str | None = None) -> dict[str, Any]:
        """Trigger manual monitored-file sync (`POST /sync/refresh`)."""
        payload = (
            {"effective_from": effective_from.strip()}
            if effective_from and effective_from.strip()
            else {}
        )
        return dict(
            self._request(
                "POST",
                "/sync/refresh",
                json=payload,
                timeout=self.config.api_timeout_seconds,
            )
        )

    def get_sync_status(self) -> list[dict[str, Any]]:
        """Retrieve latest monitored-file sync status (`GET /sync/status`)."""
        data = self._request("GET", "/sync/status")
        return list(data) if isinstance(data, list) else []

    def ask_question(
        self,
        question: str,
        *,
        mode: str = "auto",
        as_of_date: str | None = None,
        comparison_dates: list[str] | None = None,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Submit a version-aware question to `POST /query/ask`."""
        payload: dict[str, Any] = {
            "question": question,
            "mode": mode,
            "document_ids": document_ids or [],
        }
        if as_of_date is not None:
            payload["as_of_date"] = as_of_date
        if comparison_dates is not None:
            payload["comparison_dates"] = comparison_dates
        if top_k is not None:
            payload["top_k"] = top_k

        return dict(
            self._request(
                "POST",
                "/query/ask",
                json=payload,
                timeout=self.config.api_timeout_seconds,
            )
        )

    def search_documents(
        self,
        question: str,
        *,
        mode: str = "auto",
        as_of_date: str | None = None,
        comparison_dates: list[str] | None = None,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Submit a retrieval-only request to `POST /query/search`."""
        payload: dict[str, Any] = {
            "question": question,
            "mode": mode,
            "document_ids": document_ids or [],
        }
        if as_of_date is not None:
            payload["as_of_date"] = as_of_date
        if comparison_dates is not None:
            payload["comparison_dates"] = comparison_dates
        if top_k is not None:
            payload["top_k"] = top_k

        return dict(
            self._request(
                "POST",
                "/query/search",
                json=payload,
                timeout=self.config.api_timeout_seconds,
            )
        )
