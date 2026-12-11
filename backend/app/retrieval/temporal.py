"""Deterministic temporal query interpretation and year-period version resolution."""

from dataclasses import dataclass, field
from datetime import date
import re
from pathlib import Path
from typing import Any

from backend.app.database import (
    get_applicable_versions,
    get_document_titles,
    get_published_versions_up_to,
)

VALID_QUERY_MODES = {"auto", "current", "historical", "comparison"}

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_BETWEEN_YEARS_RE = re.compile(
    r"\bbetween\s+(?:the\s+years?\s+)?(19\d{2}|20\d{2})\s+and\s+(?:the\s+years?\s+)?(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_FROM_TO_YEARS_RE = re.compile(
    r"\bfrom\s+(19\d{2}|20\d{2})\s+(?:to|until|through|and)\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_PREP_YEAR_RE = re.compile(
    r"\b(?:in|during|for|of|from|since|by|as\s+of|until|till|before|after)\s+"
    r"(?:the\s+year\s+|year\s+)?(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_PRE_NOUN_YEAR_RE = re.compile(
    r"\b(19\d{2}|20\d{2})\s+(?:leave|policy|policies|version|edition|guidelines|rules|handbook|entitlement|benefits?)\b",
    re.IGNORECASE,
)
_NON_TEMPORAL_NUMBER_PREFIX_RE = re.compile(
    r"\b(?:id|employee\s+id|user\s+id|doc(?:ument)?\s+id|room|code|pin|ext(?:ension)?|"
    r"invoice|order|ticket|ref(?:erence)?|serial|batch|form|number|no\.?)\s*#?\s*(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_CURRENT_CUE_RE = re.compile(
    r"\b(?:current|currently|latest|today|today's|right\s+now|present|presently|as\s+of\s+today)\b",
    re.IGNORECASE,
)
_COMPARISON_CUE_RE = re.compile(
    r"\b(?:compare|comparison|compared|change|changed|changes|difference|differences|diff|"
    r"versus|vs\.?|between)\b",
    re.IGNORECASE,
)
_AMBIGUOUS_TEMPORAL_RE = re.compile(
    r"\b(?:"
    r"a\s+long\s+time\s+ago|"
    r"years?\s+ago|"
    r"months?\s+ago|"
    r"weeks?\s+ago|"
    r"before\s+the\s+(?:previous|last|prior|latest|current)\s+(?:update|version|change|policy|revision)|"
    r"earlier\s+(?:version|policy|update)|"
    r"previous\s+(?:version|policy|year)|"
    r"last\s+year|"
    r"in\s+the\s+past|"
    r"previously|"
    r"used\s+to|"
    r"old\s+(?:policy|version|rules?)"
    r")\b",
    re.IGNORECASE,
)


@dataclass
class PeriodTarget:
    """Resolved time period used for SQLite applicable-version lookup."""

    label: str
    as_of_date: str | None = None
    year: int | None = None
    is_current: bool = False


@dataclass
class TemporalInterpretation:
    """Result of interpreting query mode, question text, and explicit request dates."""

    mode: str  # "current" | "historical" | "comparison"
    status: str = "resolved"  # "resolved" | "clarification_required"
    clarification_message: str | None = None
    periods: list[PeriodTarget] = field(default_factory=list)
    reference_date: str | None = None
    comparison_dates: list[str] | None = None


@dataclass
class ResolvedPeriodVersions:
    """Applicable published & indexed versions for one period."""

    period: PeriodTarget
    effective_reference_date: str
    versions: list[dict[str, Any]] = field(default_factory=list)
    status: str = "resolved"  # "resolved" | "clarification_required"
    clarification_message: str | None = None
    coverage_notes: list[str] = field(default_factory=list)

    @property
    def version_ids(self) -> list[str]:
        return [str(v["version_id"]) for v in self.versions]


def validate_iso_date(raw_date: str, *, field_name: str = "date") -> str:
    """Strictly validate an ISO YYYY-MM-DD calendar date without altering invalid dates."""
    if not isinstance(raw_date, str):
        raise ValueError(f"{field_name} must use strict YYYY-MM-DD format.")
    cleaned = raw_date.strip()
    if len(cleaned) != 10 or not _ISO_DATE_RE.fullmatch(cleaned):
        raise ValueError(f"{field_name} must use strict YYYY-MM-DD format.")
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {field_name} '{cleaned}'. Expected a valid YYYY-MM-DD calendar date."
        ) from exc
    return parsed.isoformat()


def _extract_question_cues(question: str) -> dict[str, Any]:
    """Extract validated ISO dates, temporal years, current cues, and vague phrases."""
    extracted_dates: list[str] = []
    for match in _ISO_DATE_RE.finditer(question):
        iso_token = match.group(1)
        validated = validate_iso_date(iso_token, field_name="date in question")
        if validated not in extracted_dates:
            extracted_dates.append(validated)

    # Mask out non-temporal 4-digit identifiers (e.g., "employee ID 2024") and full ISO dates
    masked_question = _ISO_DATE_RE.sub(" ", question)
    masked_question = _NON_TEMPORAL_NUMBER_PREFIX_RE.sub(" ", masked_question)

    year_positions: dict[int, int] = {}

    def _add_year(pos: int, y_str: str) -> None:
        y = int(y_str)
        if y not in year_positions or pos < year_positions[y]:
            year_positions[y] = pos

    for pattern in (_BETWEEN_YEARS_RE, _FROM_TO_YEARS_RE):
        for match in pattern.finditer(masked_question):
            _add_year(match.start(1), match.group(1))
            _add_year(match.start(2), match.group(2))

    for match in _PREP_YEAR_RE.finditer(masked_question):
        _add_year(match.start(1), match.group(1))

    for match in _PRE_NOUN_YEAR_RE.finditer(masked_question):
        _add_year(match.start(1), match.group(1))

    # Support year pairs inside comparison questions like "Compare the 2024 and 2026 leave policies"
    if _COMPARISON_CUE_RE.search(masked_question):
        for match in re.finditer(
            r"\b(19\d{2}|20\d{2})\s+(?:and|vs\.?|versus|to)\s+(19\d{2}|20\d{2})\b",
            masked_question,
            re.IGNORECASE,
        ):
            _add_year(match.start(1), match.group(1))
            _add_year(match.start(2), match.group(2))
        for match in re.finditer(
            r"\b(?:compare|comparing|between)\s+(?:the\s+)?(19\d{2}|20\d{2})\b",
            masked_question,
            re.IGNORECASE,
        ):
            _add_year(match.start(1), match.group(1))
        for match in re.finditer(
            r"\b(?:and|vs\.?|versus|to)\s+(?:the\s+)?(19\d{2}|20\d{2})\b",
            masked_question,
            re.IGNORECASE,
        ):
            _add_year(match.start(1), match.group(1))

    years = [y for y, _pos in sorted(year_positions.items(), key=lambda kv: kv[1])]

    # Filter out years that already came strictly from extracted ISO dates
    date_years = {int(d[:4]) for d in extracted_dates}
    standalone_years = [y for y in years if y not in date_years]

    has_current_cue = bool(_CURRENT_CUE_RE.search(question))
    has_comparison_cue = bool(_COMPARISON_CUE_RE.search(question))
    ambiguous_match = _AMBIGUOUS_TEMPORAL_RE.search(question)
    ambiguous_phrase = ambiguous_match.group(0) if ambiguous_match else None

    return {
        "dates": extracted_dates,
        "years": standalone_years,
        "has_current_cue": has_current_cue,
        "has_comparison_cue": has_comparison_cue,
        "ambiguous_phrase": ambiguous_phrase,
    }


def _clarification(mode: str, message: str) -> TemporalInterpretation:
    return TemporalInterpretation(
        mode=mode,
        status="clarification_required",
        clarification_message=message,
    )


def interpret_temporal_query(
    question: str,
    *,
    mode: str = "auto",
    as_of_date: str | None = None,
    comparison_dates: list[str] | None = None,
    today: date | None = None,
) -> TemporalInterpretation:
    """Resolve query mode and requested date(s)/period(s) deterministically."""
    normalized_mode = (mode or "auto").strip().lower()
    if normalized_mode not in VALID_QUERY_MODES:
        allowed = ", ".join(sorted(VALID_QUERY_MODES))
        raise ValueError(f"Unsupported query mode '{mode}'. Allowed values: {allowed}.")

    ref_today = today or date.today()
    today_iso = ref_today.isoformat()

    cleaned_as_of: str | None = (
        validate_iso_date(as_of_date, field_name="as_of_date")
        if as_of_date is not None and as_of_date.strip()
        else None
    )

    cleaned_comparison: list[str] | None = None
    if comparison_dates is not None:
        if len(comparison_dates) != 2:
            raise ValueError(
                "comparison_dates must contain exactly 2 ISO dates (YYYY-MM-DD)."
            )
        cleaned_comparison = [
            validate_iso_date(comparison_dates[0], field_name="comparison_dates[0]"),
            validate_iso_date(comparison_dates[1], field_name="comparison_dates[1]"),
        ]
        if cleaned_comparison[0] == cleaned_comparison[1]:
            raise ValueError("comparison_dates must specify two distinct dates.")

    # Validate incompatible explicit mode + date combinations
    if normalized_mode == "current":
        if cleaned_comparison is not None:
            raise ValueError("current mode cannot be combined with comparison_dates.")
        if cleaned_as_of is not None and cleaned_as_of != today_iso:
            raise ValueError(
                "current mode cannot be combined with a historical or future as_of_date."
            )

    if normalized_mode == "historical" and cleaned_comparison is not None:
        raise ValueError("historical mode cannot be combined with comparison_dates.")

    if normalized_mode == "comparison":
        if cleaned_as_of is not None:
            raise ValueError("comparison mode cannot be combined with as_of_date.")

    if cleaned_as_of is not None and cleaned_comparison is not None:
        raise ValueError("as_of_date and comparison_dates cannot both be specified.")

    cues = _extract_question_cues(question)
    q_dates: list[str] = cues["dates"]
    q_years: list[int] = cues["years"]
    has_current_cue: bool = cues["has_current_cue"]
    has_comparison_cue: bool = cues["has_comparison_cue"]
    ambiguous_phrase: str | None = cues["ambiguous_phrase"]

    # Check explicit comparison_dates first (used in comparison or auto mode)
    if cleaned_comparison is not None:
        if q_dates and set(q_dates) != set(cleaned_comparison):
            return _clarification(
                "comparison",
                "The explicit comparison_dates conflict with the dates mentioned in the question. "
                "Please clarify which two periods should be compared.",
            )
        if q_years and not all(str(y) in {d[:4] for d in cleaned_comparison} for y in q_years):
            return _clarification(
                "comparison",
                "The explicit comparison_dates conflict with the years mentioned in the question. "
                "Please clarify which two periods should be compared.",
            )
        periods = [
            PeriodTarget(
                label=d,
                as_of_date=d,
                is_current=(d == today_iso),
            )
            for d in cleaned_comparison
        ]
        return TemporalInterpretation(
            mode="comparison",
            status="resolved",
            periods=periods,
            reference_date=f"{cleaned_comparison[0]} vs {cleaned_comparison[1]}",
            comparison_dates=list(cleaned_comparison),
        )

    # Check explicit as_of_date (historical, or auto, or current==today)
    if cleaned_as_of is not None:
        if q_dates and (len(q_dates) > 1 or q_dates[0] != cleaned_as_of):
            return _clarification(
                "historical",
                f"The explicit as_of_date ({cleaned_as_of}) conflicts with the date mentioned "
                f"in the question ({', '.join(q_dates)}). Please specify one target date.",
            )
        if q_years and any(str(y) != cleaned_as_of[:4] for y in q_years):
            return _clarification(
                "historical",
                f"The explicit as_of_date ({cleaned_as_of}) conflicts with the year mentioned "
                f"in the question ({', '.join(str(y) for y in q_years)}). Please clarify which period to use.",
            )
        if has_current_cue and cleaned_as_of != today_iso and normalized_mode == "auto":
            return _clarification(
                "historical",
                f"The question asks for current information while as_of_date is set to {cleaned_as_of}. "
                "Please clarify whether you want current policy or information as of that date.",
            )
        target_mode = "current" if normalized_mode == "current" else "historical"
        return TemporalInterpretation(
            mode=target_mode,
            status="resolved",
            periods=[
                PeriodTarget(
                    label=cleaned_as_of,
                    as_of_date=cleaned_as_of,
                    is_current=(cleaned_as_of == today_iso),
                )
            ],
            reference_date=cleaned_as_of,
        )

    # Explicit current mode without conflicting request dates
    if normalized_mode == "current":
        if q_dates or q_years or ambiguous_phrase:
            return _clarification(
                "current",
                "The question mentions a historical or relative time reference while mode is set to 'current'. "
                "Switch mode to 'historical' or 'auto', or ask about the current policy.",
            )
        return TemporalInterpretation(
            mode="current",
            status="resolved",
            periods=[PeriodTarget(label=today_iso, as_of_date=today_iso, is_current=True)],
            reference_date=today_iso,
        )

    # Resolve comparison from question text (explicit comparison mode or auto with comparison cue)
    if normalized_mode == "comparison" or (
        normalized_mode == "auto"
        and has_comparison_cue
        and (len(q_dates) >= 2 or len(q_years) >= 2 or (len(q_dates) + len(q_years) >= 1 and has_current_cue))
    ):
        periods_from_q: list[PeriodTarget] = []
        for d in q_dates:
            periods_from_q.append(
                PeriodTarget(label=d, as_of_date=d, is_current=(d == today_iso))
            )
        for y in q_years:
            periods_from_q.append(
                PeriodTarget(label=str(y), year=y, is_current=False)
            )
        if has_current_cue and len(periods_from_q) == 1:
            periods_from_q.append(
                PeriodTarget(label=today_iso, as_of_date=today_iso, is_current=True)
            )

        if len(periods_from_q) != 2:
            return _clarification(
                "comparison",
                "Comparison mode requires exactly two distinct dates or years. "
                "Please provide two comparison dates (YYYY-MM-DD) or two explicit years.",
            )
        if periods_from_q[0].label == periods_from_q[1].label:
            return _clarification(
                "comparison",
                "Comparison periods must be distinct. Please specify two different dates or years.",
            )
        return TemporalInterpretation(
            mode="comparison",
            status="resolved",
            periods=periods_from_q,
            reference_date=f"{periods_from_q[0].label} vs {periods_from_q[1].label}",
            comparison_dates=[p.label for p in periods_from_q],
        )

    # Explicit historical mode or auto-detected historical references from question
    total_points = len(q_dates) + len(q_years)
    if normalized_mode == "historical":
        if total_points == 0:
            return _clarification(
                "historical",
                "Historical mode requires an explicit date (YYYY-MM-DD) or year (YYYY). "
                "Please provide as_of_date or include a clear year/date in your question.",
            )
        if total_points > 1:
            return _clarification(
                "historical",
                "Multiple dates or years were detected in the question. "
                "Please specify a single reference date or use comparison mode.",
            )
        if q_dates:
            d = q_dates[0]
            return TemporalInterpretation(
                mode="historical",
                status="resolved",
                periods=[PeriodTarget(label=d, as_of_date=d, is_current=(d == today_iso))],
                reference_date=d,
            )
        y = q_years[0]
        return TemporalInterpretation(
            mode="historical",
            status="resolved",
            periods=[PeriodTarget(label=str(y), year=y, is_current=False)],
            reference_date=str(y),
        )

    # Auto mode
    if has_comparison_cue and total_points < 2:
        return _clarification(
            "comparison",
            "Could not identify two clear periods to compare. "
            "Please specify two dates (YYYY-MM-DD) or two explicit years.",
        )

    if total_points > 1:
        return _clarification(
            "historical",
            "Multiple dates or years were detected in your question. "
            "Please ask about one specific date/year or use comparison mode.",
        )

    if len(q_dates) == 1:
        d = q_dates[0]
        return TemporalInterpretation(
            mode="historical",
            status="resolved",
            periods=[PeriodTarget(label=d, as_of_date=d, is_current=(d == today_iso))],
            reference_date=d,
        )

    if len(q_years) == 1:
        y = q_years[0]
        return TemporalInterpretation(
            mode="historical",
            status="resolved",
            periods=[PeriodTarget(label=str(y), year=y, is_current=False)],
            reference_date=str(y),
        )

    if ambiguous_phrase is not None:
        return _clarification(
            "historical",
            f"The temporal phrase '{ambiguous_phrase}' is ambiguous. "
            "Please specify an explicit year (e.g. 2024) or ISO date (YYYY-MM-DD).",
        )

    # Default to current mode when no historical/comparison/ambiguous temporal reference exists
    return TemporalInterpretation(
        mode="current",
        status="resolved",
        periods=[PeriodTarget(label=today_iso, as_of_date=today_iso, is_current=True)],
        reference_date=today_iso,
    )


def resolve_period_versions(
    database_path: Path,
    period: PeriodTarget,
    *,
    document_ids: list[str] | None = None,
    today: date | None = None,
) -> ResolvedPeriodVersions:
    """Resolve applicable published & indexed SQLite versions for a date or calendar year."""
    ref_today = today or date.today()
    today_iso = ref_today.isoformat()

    if period.as_of_date is not None:
        versions = get_applicable_versions(
            database_path, period.as_of_date, document_ids=document_ids
        )
        return ResolvedPeriodVersions(
            period=period,
            effective_reference_date=period.as_of_date,
            versions=versions,
            status="resolved",
        )

    if period.year is None:
        raise ValueError("PeriodTarget must specify either as_of_date or year.")

    year = period.year
    year_start = f"{year}-01-01"
    year_end = f"{year}-12-31"

    # Do not treat future years or future-effective versions within the current year as applicable.
    if year > ref_today.year:
        return ResolvedPeriodVersions(
            period=period,
            effective_reference_date=year_start,
            versions=[],
            status="resolved",
            coverage_notes=[
                f"Year {year} is in the future relative to {today_iso}; future-effective versions are not yet applicable."
            ],
        )

    relevant_end = today_iso if year == ref_today.year else year_end
    all_up_to_end = get_published_versions_up_to(
        database_path, relevant_end, document_ids=document_ids
    )
    titles = get_document_titles(database_path, document_ids=document_ids)

    versions_by_doc: dict[str, list[dict[str, Any]]] = {}
    for ver in all_up_to_end:
        versions_by_doc.setdefault(ver["document_id"], []).append(ver)

    selected_versions: list[dict[str, Any]] = []
    coverage_notes: list[str] = []

    for doc_id, doc_versions in versions_by_doc.items():
        v_before: dict[str, Any] | None = None
        v_during: list[dict[str, Any]] = []
        for ver in doc_versions:
            eff = str(ver["effective_from"])
            if eff <= year_start:
                v_before = ver
            elif year_start < eff <= relevant_end:
                v_during.append(ver)

        applicable_in_year: list[dict[str, Any]] = []
        if v_before is not None:
            applicable_in_year.append(v_before)
        applicable_in_year.extend(v_during)

        if not applicable_in_year:
            continue

        if len(applicable_in_year) > 1:
            dates_str = ", ".join(str(v["effective_from"]) for v in applicable_in_year)
            doc_title = titles.get(doc_id, doc_id)
            return ResolvedPeriodVersions(
                period=period,
                effective_reference_date=relevant_end,
                versions=[],
                status="clarification_required",
                clarification_message=(
                    f"Multiple versions of '{doc_title}' apply during {year} "
                    f"(effective dates: {dates_str}). Please specify an exact date (YYYY-MM-DD)."
                ),
            )

        chosen = applicable_in_year[0]
        selected_versions.append(chosen)

        chosen_eff = str(chosen["effective_from"])
        if chosen_eff > year_start:
            doc_title = titles.get(doc_id, doc_id)
            coverage_notes.append(
                f"Document '{doc_title}' only has coverage starting {chosen_eff} within {year} "
                f"(no published version applied from {year_start} to {chosen_eff})."
            )

    if year == ref_today.year and selected_versions:
        coverage_notes.append(
            f"Year {year} is evaluated up to {today_iso}; future-effective updates are excluded."
        )

    # Note any requested/known documents that have versions after `relevant_end` but zero coverage in `year`
    if selected_versions:
        docs_with_coverage = {v["document_id"] for v in selected_versions}
        docs_to_check = (
            [d for d in document_ids if d in titles] if document_ids else list(titles.keys())
        )
        missing_docs = [titles[d] for d in docs_to_check if d not in docs_with_coverage]
        if missing_docs:
            coverage_notes.append(
                f"Only partial document coverage exists for {year}: no version applied during {year} for "
                f"{', '.join(missing_docs)}."
            )

    return ResolvedPeriodVersions(
        period=period,
        effective_reference_date=relevant_end,
        versions=selected_versions,
        status="resolved",
        coverage_notes=coverage_notes,
    )
