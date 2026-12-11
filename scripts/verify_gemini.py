"""Standalone verification script for live Google Gemini connectivity."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import configure_logging, get_settings  # noqa: E402
from backend.app.services.llm import generate_text  # noqa: E402

VERIFICATION_PROMPT = "Reply with exactly: Gemini connection successful."


def main() -> int:
    """Verify configured Gemini model and live text generation."""
    settings = get_settings()
    configure_logging(settings.log_level)

    print(f"Configured Gemini model: {settings.gemini_model}")
    api_key_configured = settings.has_gemini_api_key()
    print(f"GEMINI_API_KEY configured: {'Yes' if api_key_configured else 'No'}")

    if not api_key_configured:
        print(
            "Verification status: PENDING - GEMINI_API_KEY is not configured. "
            "Add your key to .env and re-run this script."
        )
        return 1

    try:
        response_text = generate_text(VERIFICATION_PROMPT, settings=settings)
    except Exception as exc:
        print("Verification status: FAILED")
        print(f"Error: {exc}")
        return 1

    print("Verification status: SUCCESS")
    print(f"Generated response: {response_text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
