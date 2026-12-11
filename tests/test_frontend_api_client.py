"""Unit tests for frontend/api_client.py with mocked HTTP requests."""

import json
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from frontend.api_client import BackendAPIClient, BackendAPIError, FrontendConfig


def _mock_response(status_code: int, payload: Any = None, text: str = "") -> requests.Response:
    resp = MagicMock(spec=requests.Response)
    resp.status_code = status_code
    resp.text = text
    if payload is not None:
        resp.json.return_value = payload
        resp.text = json.dumps(payload)
    else:
        resp.json.side_effect = ValueError("No JSON")
    return resp


def _client(base_url: str = "http://127.0.0.1:8000/") -> tuple[BackendAPIClient, MagicMock]:
    session = MagicMock(spec=requests.Session)
    config = FrontendConfig(backend_api_url=base_url, api_timeout_seconds=120.0, health_timeout_seconds=3.0)
    return BackendAPIClient(config=config, session=session), session


def test_url_construction_and_health_states() -> None:
    """Client normalizes base URL and handles online, unhealthy, and unavailable health states."""
    client, session = _client("http://localhost:8000///")
    assert client.base_url == "http://localhost:8000"

    session.request.return_value = _mock_response(
        200, {"status": "healthy", "database": "connected"}
    )
    ok = client.check_health()
    assert ok["state"] == "online"
    assert session.request.call_args[0] == ("GET", "http://localhost:8000/health")

    session.request.return_value = _mock_response(
        503, {"status": "unhealthy", "database": "unavailable"}
    )
    bad = client.check_health()
    assert bad["state"] == "unhealthy"

    session.request.side_effect = requests.ConnectionError("refused")
    down = client.check_health()
    assert down["state"] == "unavailable"


def test_error_handling_connection_timeout_invalid_json_and_http_errors() -> None:
    """Connection errors, timeouts, invalid JSON, and HTTP errors raise BackendAPIError cleanly."""
    client, session = _client()

    session.request.side_effect = requests.ConnectionError("Connection refused")
    with pytest.raises(BackendAPIError) as exc_conn:
        client.list_documents()
    assert exc_conn.value.kind == "connection"

    session.request.side_effect = requests.Timeout("Read timed out")
    with pytest.raises(BackendAPIError) as exc_timeout:
        client.upload_documents([("a.txt", b"hello", "text/plain")])
    assert exc_timeout.value.kind == "timeout"
    assert "refresh the document list" in exc_timeout.value.message
    assert session.request.call_count == 2  # No automatic retry after timeout

    session.request.side_effect = None
    session.request.return_value = _mock_response(200, payload=None, text="<html>bad</html>")
    with pytest.raises(BackendAPIError) as exc_json:
        client.list_documents()
    assert exc_json.value.kind == "invalid_json"

    session.request.return_value = _mock_response(400, {"detail": "Duplicate effective date."})
    with pytest.raises(BackendAPIError) as exc_http:
        client.upload_document_version("doc-1", ("v2.txt", b"abc", "text/plain"), effective_from="2025-01-01")
    assert exc_http.value.status_code == 400
    assert "Duplicate effective date." in exc_http.value.message


def test_upload_query_and_sync_request_formatting_and_warnings() -> None:
    """Verify exact multipart/JSON request shapes and warning preservation."""
    client, session = _client()

    # Document upload
    session.request.return_value = _mock_response(200, {"total_files": 1, "successful": 1, "duplicates": 0, "failed": 0, "results": []})
    client.upload_documents([("policy.txt", b"data", "text/plain")], effective_from="2024-01-01")
    call_kwargs = session.request.call_args.kwargs
    assert session.request.call_args[0] == ("POST", "http://127.0.0.1:8000/documents/upload")
    assert call_kwargs["files"][0][0] == "files"
    assert call_kwargs["data"] == {"effective_from": "2024-01-01"}

    # Version upload
    client.upload_document_version("doc-1", ("policy_v2.pdf", b"%PDF", "application/pdf"), effective_from="2025-01-01")
    v_kwargs = session.request.call_args.kwargs
    assert session.request.call_args[0] == ("POST", "http://127.0.0.1:8000/documents/doc-1/versions")
    assert "file" in v_kwargs["files"]
    assert v_kwargs["data"] == {"effective_from": "2025-01-01"}

    # Current, historical, comparison query payloads + warning preservation
    session.request.return_value = _mock_response(
        200,
        {"question": "Q", "answer": "A [S1]", "status": "answered", "warnings": ["Update failed."]},
    )
    res_curr = client.ask_question("Leaves?", mode="current", top_k=3, document_ids=["doc-1"])
    assert res_curr["warnings"] == ["Update failed."]
    assert session.request.call_args.kwargs["json"] == {
        "question": "Leaves?",
        "mode": "current",
        "top_k": 3,
        "document_ids": ["doc-1"],
    }

    client.ask_question("Leaves?", mode="historical", as_of_date="2024-06-15")
    assert session.request.call_args.kwargs["json"]["as_of_date"] == "2024-06-15"

    client.ask_question("Compare", mode="comparison", comparison_dates=["2024-06-15", "2026-06-15"])
    assert session.request.call_args.kwargs["json"]["comparison_dates"] == ["2024-06-15", "2026-06-15"]

    # Sync endpoints
    session.request.return_value = _mock_response(200, {"total_checked": 1, "updated": 1, "unchanged": 0, "failed": 0, "missing": 0, "results": []})
    client.refresh_sync(effective_from="2026-06-01")
    assert session.request.call_args[0] == ("POST", "http://127.0.0.1:8000/sync/refresh")
    assert session.request.call_args.kwargs["json"] == {"effective_from": "2026-06-01"}
