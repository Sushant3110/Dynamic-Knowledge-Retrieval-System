"""Tests for meaning-preserving text preprocessing."""

from backend.app.ingestion.preprocessing import preprocess_text


def test_whitespace_and_line_ending_normalisation() -> None:
    """Repeated horizontal spaces and CRLF endings are normalised cleanly."""
    raw = "Line   one\t\twith   spaces.\r\nLine\u00a0two.\rLine   three.   "
    cleaned = preprocess_text(raw)

    assert cleaned == "Line one with spaces.\nLine two.\nLine three."


def test_null_character_removal() -> None:
    """Null bytes are stripped without altering surrounding words."""
    raw = "Policy\x00 2026\x00 allows 24\x00 leaves."
    assert preprocess_text(raw) == "Policy 2026 allows 24 leaves."


def test_preserves_punctuation_numbers_dates_and_casing() -> None:
    """Preprocessing must not lowercase text or strip punctuation, numbers, or dates."""
    raw = "Effective Date: 2026-01-15! Paid Leaves: 24 (up from 21 in 2025) — HR Policy #4."
    assert preprocess_text(raw) == raw


def test_preserves_meaningful_paragraph_boundaries() -> None:
    """Excessive blank lines collapse to double newlines while keeping paragraphs."""
    raw = "Paragraph one.\n\n\n\n\nParagraph two.\n\nParagraph three."
    assert preprocess_text(raw) == "Paragraph one.\n\nParagraph two.\n\nParagraph three."


def test_whitespace_only_returns_empty_string() -> None:
    """Whitespace-only text becomes an empty string."""
    assert preprocess_text("   \r\n\t\n   ") == ""
