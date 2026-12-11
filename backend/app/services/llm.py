"""Minimal Google Gemini integration using LangChain."""

import logging
from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI

from backend.app.config import Settings, get_settings

logger = logging.getLogger(__name__)

DEFAULT_REQUEST_TIMEOUT_SECONDS = 30.0


def _sanitize_error_message(message: str, api_key: str) -> str:
    """Remove any accidental API key exposure from error strings."""
    if api_key and api_key in message:
        return message.replace(api_key, "[REDACTED]")
    return message


def _extract_response_text(response: Any) -> str:
    """Extract plain text from a LangChain AIMessage or response object."""
    if response is None:
        return ""

    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts).strip()

    return str(content).strip() if content is not None else ""


def _classify_gemini_error(exc: Exception, model_name: str, api_key: str) -> Exception:
    """Translate Gemini SDK or transport errors into clear, safe exceptions."""
    raw_msg = _sanitize_error_message(str(exc), api_key)
    lower_msg = raw_msg.lower()
    exc_name = type(exc).__name__.lower()

    if (
        isinstance(exc, TimeoutError)
        or "timeout" in exc_name
        or "timed out" in lower_msg
        or "504" in lower_msg
        or "deadline_exceeded" in lower_msg
        or "deadline expired" in lower_msg
    ):
        return TimeoutError(
            f"Gemini request timed out while calling model '{model_name}'."
        )

    if (
        isinstance(exc, ConnectionError)
        or "connection" in exc_name
        or "connect" in lower_msg
        or "network" in lower_msg
        or "getaddrinfo" in lower_msg
    ):
        return ConnectionError(
            f"Network error while connecting to Gemini API for model '{model_name}'."
        )

    if (
        "401" in lower_msg
        or "403" in lower_msg
        or "api_key_invalid" in lower_msg
        or "invalid api key" in lower_msg
        or "authentication" in exc_name
        or "permissiondenied" in exc_name
        or "unauthenticated" in lower_msg
    ):
        return PermissionError(
            "Gemini API authentication failed. Check that GEMINI_API_KEY is valid."
        )

    if (
        "429" in lower_msg
        or "rate limit" in lower_msg
        or "ratelimit" in exc_name
        or "resourceexhausted" in lower_msg
        or "quota" in lower_msg
    ):
        return RuntimeError(
            f"Gemini API rate limit or quota exceeded for model '{model_name}'."
        )

    if (
        "503" in lower_msg
        or "service unavailable" in lower_msg
        or "overloaded" in lower_msg
        or "high demand" in lower_msg
    ):
        return RuntimeError(
            f"Gemini API service is temporarily unavailable (503) for model '{model_name}'."
        )

    if (
        "404" in lower_msg
        or "not found" in lower_msg
        or "notfound" in exc_name
    ):
        return RuntimeError(
            f"Configured Gemini model '{model_name}' was not found or is unsupported."
        )

    return RuntimeError(
        f"Gemini request failed for model '{model_name}': {raw_msg or type(exc).__name__}"
    )


def create_gemini_client(
    settings: Settings | None = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI:
    """Create a ChatGoogleGenerativeAI client from configuration.

    Initialises the client only when called. Raises ValueError if GEMINI_API_KEY
    is missing.
    """
    active_settings = settings or get_settings()
    api_key = active_settings.get_gemini_api_key()
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it in .env or environment variables."
        )

    client_kwargs: dict[str, Any] = {
        "model": active_settings.gemini_model,
        "google_api_key": api_key,
        "timeout": timeout,
        "max_retries": 0,
    }
    if temperature is not None:
        client_kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**client_kwargs)


def generate_text(
    prompt: str,
    settings: Settings | None = None,
    timeout: float = DEFAULT_REQUEST_TIMEOUT_SECONDS,
    temperature: float | None = None,
) -> str:
    """Send a text prompt to the configured Gemini model and return generated text."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise ValueError("Prompt must not be empty.")

    active_settings = settings or get_settings()
    api_key = active_settings.get_gemini_api_key()
    model_name = active_settings.gemini_model

    client = create_gemini_client(
        settings=active_settings,
        timeout=timeout,
        temperature=temperature,
    )
    try:
        response = client.invoke(cleaned_prompt)
    except Exception as exc:
        classified = _classify_gemini_error(exc, model_name=model_name, api_key=api_key)
        logger.error("Gemini generation error: %s", classified)
        raise classified from exc

    text = _extract_response_text(response)
    if not text:
        raise RuntimeError(
            f"Gemini model '{model_name}' returned an empty response."
        )

    return text
