"""Version-aware citation extraction, validation, and resolution.

Note: Citation validation verifies that cited source identifiers exist in the
supplied context and belong to SQLite-eligible document versions for the
requested period. It does not guarantee complete factual correctness of the
LLM's natural-language phrasing.
"""

from dataclasses import dataclass, field
import re

from backend.app.schemas.query import CitationSource, RetrievedChunkResult

_SOURCE_TAG_PATTERN = re.compile(r"\[([^\]]+)\]")
_SOURCE_ID_PATTERN = re.compile(r"\bS(\d+)\b")


@dataclass
class CitationValidationResult:
    """Validated citation sources and any invalid/ineligible IDs found in an answer."""

    sources: list[CitationSource] = field(default_factory=list)
    invalid_source_ids: list[str] = field(default_factory=list)
    ineligible_source_ids: list[str] = field(default_factory=list)


def extract_cited_source_ids(answer: str) -> list[str]:
    """Extract ordered unique source identifiers (e.g. S1, S2) cited in brackets."""
    cited: list[str] = []
    for bracket_body in _SOURCE_TAG_PATTERN.findall(answer):
        for num in _SOURCE_ID_PATTERN.findall(bracket_body):
            sid = f"S{num}"
            if sid not in cited:
                cited.append(sid)
    return cited


def _build_citation_source(sid: str, chunk: RetrievedChunkResult) -> CitationSource:
    """Build a structured CitationSource record from a retrieved context chunk."""
    excerpt = chunk.text.strip()
    if len(excerpt) > 300:
        excerpt = excerpt[:297].rstrip() + "..."
    return CitationSource(
        source_id=sid,
        document_id=chunk.document_id,
        document_title=chunk.document_title,
        version_id=chunk.version_id,
        version_number=chunk.version_number,
        filename=chunk.filename,
        effective_from=chunk.effective_from,
        reference_date=chunk.reference_date,
        period=chunk.period,
        source_location=chunk.source_location,
        page_number=chunk.page_number,
        line_start=chunk.line_start,
        line_end=chunk.line_end,
        paragraph_start=chunk.paragraph_start,
        paragraph_end=chunk.paragraph_end,
        chunk_id=chunk.chunk_id,
        excerpt=excerpt,
    )


def validate_and_resolve_citations(
    cited_ids: list[str],
    source_map: dict[str, RetrievedChunkResult],
    *,
    eligible_version_ids: set[str] | None = None,
    eligible_version_ids_by_period: dict[str, set[str]] | None = None,
) -> CitationValidationResult:
    """Resolve cited source IDs against supplied context and eligible version IDs."""
    sources: list[CitationSource] = []
    invalid_source_ids: list[str] = []
    ineligible_source_ids: list[str] = []

    for sid in cited_ids:
        chunk = source_map.get(sid)
        if chunk is None:
            invalid_source_ids.append(sid)
            continue

        if eligible_version_ids_by_period is not None and chunk.period is not None:
            allowed_for_period = eligible_version_ids_by_period.get(chunk.period, set())
            if chunk.version_id not in allowed_for_period:
                ineligible_source_ids.append(sid)
                continue
        elif eligible_version_ids is not None:
            if chunk.version_id not in eligible_version_ids:
                ineligible_source_ids.append(sid)
                continue

        sources.append(_build_citation_source(sid, chunk))

    return CitationValidationResult(
        sources=sources,
        invalid_source_ids=invalid_source_ids,
        ineligible_source_ids=ineligible_source_ids,
    )
