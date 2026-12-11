"""Unit tests for the minimal Gemini LLM integration."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from backend.app.config import Settings
from backend.app.services.llm import generate_text


def _make_settings(api_key: str = "fake-test-key", model: str = "gemini-3.5-flash-lite") -> Settings:
    """Build isolated Settings for LLM unit tests."""
    return Settings(
        _env_file=None,
        gemini_api_key=api_key,
        gemini_model=model,
    )


def test_missing_api_key_raises_value_error() -> None:
    """Calling generate_text without GEMINI_API_KEY raises ValueError."""
    settings = _make_settings(api_key="")

    with pytest.raises(ValueError, match="GEMINI_API_KEY is not configured"):
        generate_text("Hello Gemini", settings=settings)


def test_empty_prompt_raises_value_error() -> None:
    """Calling generate_text with a blank prompt raises ValueError."""
    settings = _make_settings()

    with pytest.raises(ValueError, match="Prompt must not be empty"):
        generate_text("   ", settings=settings)


def test_successful_text_generation_and_model_passed() -> None:
    """Configured model name is passed to ChatGoogleGenerativeAI and text is returned."""
    settings = _make_settings(api_key="test-key-123", model="gemini-3.5-flash-lite")
    mock_client = MagicMock()
    mock_client.invoke.return_value = SimpleNamespace(
        content="Gemini connection successful."
    )

    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ) as mock_cls:
        result = generate_text("Reply with exactly: Gemini connection successful.", settings=settings)

    assert result == "Gemini connection successful."
    mock_cls.assert_called_once()
    call_kwargs = mock_cls.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.5-flash-lite"
    assert call_kwargs["google_api_key"] == "test-key-123"
    assert call_kwargs["timeout"] == 30.0
    mock_client.invoke.assert_called_once_with(
        "Reply with exactly: Gemini connection successful."
    )


def test_invalid_api_key_error_does_not_leak_secret() -> None:
    """Invalid credential errors raise PermissionError and redact the API key."""
    secret = "secret-invalid-key-999"
    settings = _make_settings(api_key=secret)
    mock_client = MagicMock()
    mock_client.invoke.side_effect = RuntimeError(
        f"401 API_KEY_INVALID for key {secret}"
    )

    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(PermissionError, match="authentication failed") as exc_info:
            generate_text("Hello", settings=settings)

    assert secret not in str(exc_info.value)


def test_model_not_found_error() -> None:
    """404 model-not-found errors raise a clear RuntimeError."""
    settings = _make_settings(model="gemini-nonexistent")
    mock_client = MagicMock()
    mock_client.invoke.side_effect = RuntimeError("404 Model gemini-nonexistent not found")

    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(RuntimeError, match="not found or is unsupported"):
            generate_text("Hello", settings=settings)


def test_service_unavailable_503_error() -> None:
    """503 Service Unavailable is not misclassified as 404 model not found."""
    settings = _make_settings(model="gemini-3.1-flash-lite")
    mock_client = MagicMock()
    mock_client.invoke.side_effect = RuntimeError(
        "503 Service Unavailable for models/gemini-3.1-flash-lite"
    )

    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(RuntimeError, match="temporarily unavailable \\(503\\)"):
            generate_text("Hello", settings=settings)


def test_rate_limit_error() -> None:
    """Rate-limit errors raise a clear RuntimeError."""
    settings = _make_settings()
    mock_client = MagicMock()
    mock_client.invoke.side_effect = RuntimeError("429 ResourceExhausted: quota exceeded")

    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(RuntimeError, match="rate limit or quota exceeded"):
            generate_text("Hello", settings=settings)


def test_network_and_timeout_failures() -> None:
    """Network and timeout errors raise ConnectionError and TimeoutError."""
    settings = _make_settings()
    mock_client = MagicMock()

    mock_client.invoke.side_effect = ConnectionError("Failed to establish connection")
    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(ConnectionError, match="Network error"):
            generate_text("Hello", settings=settings)

    mock_client.invoke.side_effect = TimeoutError("Request timed out")
    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(TimeoutError, match="timed out"):
            generate_text("Hello", settings=settings)

    mock_client.invoke.side_effect = RuntimeError(
        "504 DEADLINE_EXCEEDED: Deadline expired before operation could complete."
    )
    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(TimeoutError, match="timed out"):
            generate_text("Hello", settings=settings)


def test_empty_response_raises_runtime_error() -> None:
    """Empty or whitespace-only responses from Gemini raise RuntimeError."""
    settings = _make_settings()
    mock_client = MagicMock()
    mock_client.invoke.return_value = SimpleNamespace(content="   ")

    with patch(
        "backend.app.services.llm.ChatGoogleGenerativeAI", return_value=mock_client
    ):
        with pytest.raises(RuntimeError, match="empty response"):
            generate_text("Hello", settings=settings)
