"""Deterministic evaluation metric calculations for retrieval, answers, citations, and latency."""

import math
import re
import statistics
from typing import Any

_NEGATION_WINDOW_RE = re.compile(
    r"(?:\b(?:not|no|never|neither|nor|without|except|instead\s+of|rather\s+than|previously\s+was|formerly)\b)",
    re.IGNORECASE,
)
_CITATION_TAG_STRIP_RE = re.compile(r"\[S\d+(?:\s*,\s*S\d+)*\]", re.IGNORECASE)
_ISO_DATE_STRIP_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


def normalize_text(text: str) -> str:
    """Collapse whitespace and lowercase text for reliable evidence matching."""
    return " ".join(text.split()).lower()


def map_evidence_to_chunks(
    supporting_evidence: list[str],
    expected_version_ids: set[str],
    chunks_by_version: dict[str, list[dict[str, Any]]],
) -> set[str]:
    """Identify the ground-truth relevant chunk IDs matching expected evidence passages."""
    if not supporting_evidence or not expected_version_ids:
        return set()

    relevant_ids: set[str] = set()
    for vid in expected_version_ids:
        for chunk in chunks_by_version.get(vid, []):
            norm_chunk = normalize_text(str(chunk.get("text", "")))
            for snippet in supporting_evidence:
                norm_snippet = normalize_text(snippet)
                if norm_snippet and norm_snippet in norm_chunk:
                    relevant_ids.add(str(chunk["chunk_id"]))
    return relevant_ids


def compute_recall_at_k(
    relevant_chunk_ids: set[str], retrieved_chunk_ids: list[str]
) -> float | None:
    """Compute evidence-based Recall@K, returning None when no ground-truth evidence exists."""
    if not relevant_chunk_ids:
        return None
    hits = relevant_chunk_ids.intersection(retrieved_chunk_ids)
    return round(len(hits) / len(relevant_chunk_ids), 4)


def check_correct_versions_retrieved(
    expected_version_ids: set[str],
    retrieved_version_ids: list[str],
) -> bool | None:
    """Return True if every expected version ID appears in retrieved chunks."""
    if not expected_version_ids:
        return None
    retrieved_set = set(retrieved_version_ids)
    return expected_version_ids.issubset(retrieved_set)


def check_stale_retrieval(
    retrieved_chunks: list[dict[str, Any]],
    applicable_versions_by_doc: dict[str, set[str]],
    *,
    is_eligible_period: bool,
) -> tuple[bool | None, bool | None]:
    """Check whether any retrieved chunk comes from a non-applicable (stale or future) version.

    Returns `(stale_or_ineligible, future_only_flag)`.
    """
    if not is_eligible_period:
        return None, None
    if not retrieved_chunks:
        return False, False

    has_ineligible = False
    has_future = False
    for chunk in retrieved_chunks:
        doc_id = str(chunk["document_id"])
        ver_id = str(chunk["version_id"])
        allowed = applicable_versions_by_doc.get(doc_id, set())
        if ver_id not in allowed:
            has_ineligible = True
            if chunk.get("is_future"):
                has_future = True
    return has_ineligible, has_future


def _fact_pattern(spec: str) -> re.Pattern[str]:
    alternatives = [re.escape(part.strip()) for part in spec.split("|") if part.strip()]
    joined = "|".join(alternatives)
    return re.compile(rf"(?<!\d)(?:{joined})(?!\d)", re.IGNORECASE)


def _contains_affirmed_fact(answer: str, fact_spec: str) -> bool:
    """Return True if fact_spec appears without immediate negation in the same clause."""
    pattern = _fact_pattern(fact_spec)
    for match in pattern.finditer(answer):
        start = max(0, match.start() - 35)
        clause_start = max(
            start,
            answer.rfind(".", start, match.start()) + 1,
            answer.rfind(";", start, match.start()) + 1,
            answer.rfind(",", start, match.start()) + 1,
        )
        prefix = answer[clause_start : match.start()]
        if not _NEGATION_WINDOW_RE.search(prefix):
            return True
    return False


def evaluate_answer_factuality(
    *,
    answer: str,
    actual_status: str,
    expected_status: str,
    expected_facts: list[str],
    stale_facts: list[str],
) -> dict[str, Any]:
    """Deterministically evaluate answer correctness, stale facts, and abstentions."""
    if actual_status in {"error", "skipped"}:
        return {
            "answer_correct": None,
            "stale_answer": None,
            "abstention_correct": None,
            "unnecessary_abstention": None,
            "review_method": "not_evaluated",
        }

    # Unsupported / abstention questions
    if expected_status == "insufficient_context":
        abstained = actual_status == "insufficient_context"
        return {
            "answer_correct": abstained,
            "stale_answer": None,
            "abstention_correct": abstained,
            "unnecessary_abstention": False,
            "review_method": "deterministic_status",
        }

    # Ambiguous temporal questions expecting clarification
    if expected_status == "clarification_required":
        clarified = actual_status == "clarification_required"
        return {
            "answer_correct": clarified,
            "stale_answer": None,
            "abstention_correct": None,
            "unnecessary_abstention": actual_status == "insufficient_context",
            "review_method": "deterministic_status",
        }

    # Answerable questions
    unnecessary_abstention = actual_status == "insufficient_context"
    if actual_status != "answered":
        return {
            "answer_correct": False,
            "stale_answer": False,
            "abstention_correct": None,
            "unnecessary_abstention": unnecessary_abstention,
            "review_method": "deterministic_status",
        }

    cleaned_answer = _CITATION_TAG_STRIP_RE.sub(" ", answer)
    cleaned_answer = _ISO_DATE_STRIP_RE.sub(" ", cleaned_answer)

    all_expected_present = all(
        _contains_affirmed_fact(cleaned_answer, spec) for spec in expected_facts
    )

    has_stale = False
    if stale_facts:
        for stale_spec in stale_facts:
            if _contains_affirmed_fact(cleaned_answer, stale_spec):
                has_stale = True
                break

    # If the answer missed expected facts AND affirmed a stale fact -> definitely stale & incorrect.
    # If the answer affirmed a stale fact directly as the current/target fact (e.g. "24 ... 18")
    # flag stale_answer unless expected facts were present and it wasn't contradicted.
    answer_correct = all_expected_present and not has_stale
    return {
        "answer_correct": answer_correct,
        "stale_answer": has_stale if stale_facts else False,
        "abstention_correct": None,
        "unnecessary_abstention": False,
        "review_method": "deterministic_rule",
    }


def evaluate_citations(
    *,
    actual_status: str,
    expected_status: str,
    sources: list[dict[str, Any]],
    expected_version_ids: set[str],
    supporting_evidence: list[str],
    chunk_texts_by_id: dict[str, str] | None = None,
) -> tuple[bool | None, bool | None]:
    """Evaluate `(citation_valid, citation_supported)` separately for answered responses."""
    if expected_status != "answered":
        return None, None
    if actual_status != "answered":
        return False if actual_status == "unverified_answer" else None, None

    if not sources:
        return False, False

    cited_versions = {str(src.get("version_id", "")) for src in sources}
    citation_valid = cited_versions.issubset(expected_version_ids) and expected_version_ids.issubset(cited_versions)

    cited_texts: list[str] = []
    for src in sources:
        cid = str(src.get("chunk_id", ""))
        if chunk_texts_by_id and cid in chunk_texts_by_id:
            cited_texts.append(chunk_texts_by_id[cid])
        else:
            cited_texts.append(str(src.get("excerpt", "")))

    excerpts_norm = " ".join(normalize_text(t) for t in cited_texts)
    if supporting_evidence:
        citation_supported = all(
            normalize_text(ev) in excerpts_norm for ev in supporting_evidence
        )
    else:
        citation_supported = bool(excerpts_norm)

    return citation_valid, citation_supported


def summarize_latencies(values_ms: list[float | None]) -> dict[str, Any]:
    """Compute mean, median, min, max, and nearest-rank p95 over non-None timings."""
    valid = sorted(float(v) for v in values_ms if v is not None)
    if not valid:
        return {
            "count": 0,
            "mean_ms": None,
            "median_ms": None,
            "min_ms": None,
            "max_ms": None,
            "p95_ms": None,
        }
    p95_idx = max(0, min(len(valid) - 1, math.ceil(0.95 * len(valid)) - 1))
    return {
        "count": len(valid),
        "mean_ms": round(statistics.mean(valid), 2),
        "median_ms": round(statistics.median(valid), 2),
        "min_ms": round(valid[0], 2),
        "max_ms": round(valid[-1], 2),
        "p95_ms": round(valid[p95_idx], 2),
    }


def safe_rate(flags: list[bool | None]) -> tuple[float | None, int, int]:
    """Return `(rate, positive_count, denominator)` excluding None values."""
    valid = [bool(f) for f in flags if f is not None]
    if not valid:
        return None, 0, 0
    positives = sum(1 for v in valid if v)
    return round(positives / len(valid), 4), positives, len(valid)


def safe_mean(values: list[float | None]) -> tuple[float | None, int]:
    """Return `(mean, denominator)` excluding None values."""
    valid = [float(v) for v in values if v is not None]
    if not valid:
        return None, 0
    return round(statistics.mean(valid), 4), len(valid)
