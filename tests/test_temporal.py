"""Unit tests for deterministic temporal query interpretation."""

from datetime import date

import pytest

from backend.app.retrieval.temporal import (
    interpret_temporal_query,
    validate_iso_date,
)


FIXED_TODAY = date(2026, 12, 11)


def test_current_and_dateless_questions_resolve_to_current_mode() -> None:
    """Dateless questions and explicit current cues default to current mode."""
    for question in (
        "What is the leave policy?",
        "How many paid leaves do employees currently receive?",
        "What is the latest reimbursement policy today?",
    ):
        res = interpret_temporal_query(question, today=FIXED_TODAY)
        assert res.status == "resolved"
        assert res.mode == "current"
        assert res.reference_date == "2026-12-11"
        assert res.periods[0].is_current is True


def test_four_digit_non_year_identifiers_do_not_trigger_historical_mode() -> None:
    """Employee IDs, codes, and room numbers like 2024 must not trigger historical retrieval."""
    for question in (
        "What is the leave entitlement for employee ID 2024?",
        "Does policy code 2025 apply to contractors?",
        "Where is room 2026 located?",
    ):
        res = interpret_temporal_query(question, today=FIXED_TODAY)
        assert res.status == "resolved"
        assert res.mode == "current"
        assert res.reference_date == "2026-12-11"


def test_explicit_year_and_iso_date_extraction() -> None:
    """Explicit temporal phrases extract years or strict ISO dates cleanly."""
    res_year = interpret_temporal_query(
        "How many paid leaves did employees receive in 2024?", today=FIXED_TODAY
    )
    assert res_year.status == "resolved"
    assert res_year.mode == "historical"
    assert res_year.periods[0].year == 2024

    res_during = interpret_temporal_query(
        "What was the policy during 2025?", today=FIXED_TODAY
    )
    assert res_during.status == "resolved"
    assert res_during.mode == "historical"
    assert res_during.periods[0].year == 2025

    res_iso = interpret_temporal_query(
        "What was the policy on 2025-06-15?", today=FIXED_TODAY
    )
    assert res_iso.status == "resolved"
    assert res_iso.mode == "historical"
    assert res_iso.reference_date == "2025-06-15"
    assert res_iso.periods[0].as_of_date == "2025-06-15"


def test_invalid_dates_are_rejected_strictly() -> None:
    """Invalid calendar dates or malformed formats raise ValueError."""
    with pytest.raises(ValueError):
        validate_iso_date("2025-02-30")
    with pytest.raises(ValueError):
        validate_iso_date("2025/06/15")
    with pytest.raises(ValueError):
        interpret_temporal_query(
            "What was the policy?",
            mode="historical",
            as_of_date="2025-02-30",
            today=FIXED_TODAY,
        )
    with pytest.raises(ValueError):
        interpret_temporal_query(
            "What was the policy on 2025-13-01?",
            today=FIXED_TODAY,
        )


def test_ambiguous_and_unsupported_temporal_phrases_request_clarification() -> None:
    """Vague temporal expressions never silently fall back to current retrieval."""
    for question in (
        "What was the policy a long time ago?",
        "What was the policy before the previous update?",
        "How many leaves did we get last year?",
    ):
        res = interpret_temporal_query(question, today=FIXED_TODAY)
        assert res.status == "clarification_required"
        assert res.clarification_message


def test_two_period_comparison_questions_and_limit() -> None:
    """Comparison cues extract two periods (years, dates, or year vs today) and reject >2."""
    res_years = interpret_temporal_query(
        "How did paid leave entitlement change between 2024 and 2026?",
        today=FIXED_TODAY,
    )
    assert res_years.status == "resolved"
    assert res_years.mode == "comparison"
    assert [p.label for p in res_years.periods] == ["2024", "2026"]

    res_pair = interpret_temporal_query(
        "Compare the 2024 and 2026 leave policies.",
        today=FIXED_TODAY,
    )
    assert res_pair.status == "resolved"
    assert res_pair.mode == "comparison"
    assert [p.label for p in res_pair.periods] == ["2024", "2026"]

    res_hist_curr = interpret_temporal_query(
        "Compare the leave policy between 2024 and today.",
        today=FIXED_TODAY,
    )
    assert res_hist_curr.status == "resolved"
    assert res_hist_curr.mode == "comparison"
    assert [p.label for p in res_hist_curr.periods] == ["2024", "2026-12-11"]

    res_too_many = interpret_temporal_query(
        "Compare the leave policy in 2024, 2025 and 2026.",
        today=FIXED_TODAY,
    )
    assert res_too_many.status == "clarification_required"


def test_explicit_request_dates_precedence_conflicts_and_incompatible_modes() -> None:
    """Explicit dates govern dateless questions, detect conflicts, and reject invalid combos."""
    explicit_ok = interpret_temporal_query(
        "How many paid leaves do employees receive?",
        mode="auto",
        as_of_date="2025-06-15",
        today=FIXED_TODAY,
    )
    assert explicit_ok.status == "resolved"
    assert explicit_ok.mode == "historical"
    assert explicit_ok.reference_date == "2025-06-15"

    conflict_year = interpret_temporal_query(
        "How many paid leaves did employees receive in 2024?",
        mode="auto",
        as_of_date="2025-06-15",
        today=FIXED_TODAY,
    )
    assert conflict_year.status == "clarification_required"

    conflict_curr = interpret_temporal_query(
        "How many paid leaves do employees currently receive?",
        mode="auto",
        as_of_date="2024-06-15",
        today=FIXED_TODAY,
    )
    assert conflict_curr.status == "clarification_required"

    with pytest.raises(ValueError, match="current mode"):
        interpret_temporal_query(
            "What is the policy?",
            mode="current",
            as_of_date="2024-06-15",
            today=FIXED_TODAY,
        )

    with pytest.raises(ValueError, match="comparison_dates"):
        interpret_temporal_query(
            "What is the policy?",
            mode="historical",
            comparison_dates=["2024-01-01", "2025-01-01"],
            today=FIXED_TODAY,
        )
