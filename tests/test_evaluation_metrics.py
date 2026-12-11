"""Unit tests for Phase 6 evaluation metric functions."""

from evaluation.metrics import (
    check_correct_versions_retrieved,
    check_stale_retrieval,
    compute_recall_at_k,
    evaluate_answer_factuality,
    evaluate_citations,
    map_evidence_to_chunks,
    safe_mean,
    safe_rate,
    summarize_latencies,
)


def test_recall_at_k_and_evidence_mapping() -> None:
    """Recall@K maps supporting evidence to expected chunks and handles empty ground truth."""
    chunks_by_ver = {
        "ver-3": [
            {"chunk_id": "ver-3-0001", "text": "Employees receive 24 days of annual paid leave."},
            {"chunk_id": "ver-3-0002", "text": "Carry forward up to 7 unused days."},
        ],
        "ver-1": [
            {"chunk_id": "ver-1-0001", "text": "Employees receive 18 days of annual paid leave."},
        ],
    }
    relevant = map_evidence_to_chunks(
        [
            "24 days of annual paid leave",
            "Carry forward up to 7",
        ],
        {"ver-3"},
        chunks_by_ver,
    )
    assert relevant == {"ver-3-0001", "ver-3-0002"}
    assert compute_recall_at_k(relevant, ["ver-3-0001", "ver-1-0001"]) == 0.5
    assert compute_recall_at_k(set(), ["ver-3-0001"]) is None


def test_version_retrieval_and_stale_or_future_detection() -> None:
    """Historical versions are valid when requested; superseded/future versions count as stale."""
    assert check_correct_versions_retrieved({"v1", "v3"}, ["v1", "v2", "v3"]) is True
    assert check_correct_versions_retrieved({"v1", "v3"}, ["v1", "v2"]) is False
    assert check_correct_versions_retrieved(set(), ["v1"]) is None

    # Historical query expecting v1: retrieving v1 is NOT stale; retrieving v3 IS stale
    stale_ok, future_ok = check_stale_retrieval(
        [{"document_id": "d1", "version_id": "v1", "is_future": False}],
        {"d1": {"v1"}},
        is_eligible_period=True,
    )
    assert (stale_ok, future_ok) == (False, False)

    stale_bad, future_bad = check_stale_retrieval(
        [{"document_id": "d1", "version_id": "v4", "is_future": True}],
        {"d1": {"v3"}},
        is_eligible_period=True,
    )
    assert (stale_bad, future_bad) == (True, True)

    # Ambiguous queries without resolved period are excluded (None)
    assert check_stale_retrieval([], {}, is_eligible_period=False) == (None, None)


def test_answer_factuality_negation_stale_abstention_and_errors() -> None:
    """Verify negation guard, stale fact detection, abstention accuracy, and error exclusion."""
    good = evaluate_answer_factuality(
        answer="Full-time employees receive 24 days of annual paid leave [S1].",
        actual_status="answered",
        expected_status="answered",
        expected_facts=["24"],
        stale_facts=["18", "21", "30"],
    )
    assert good["answer_correct"] is True
    assert good["stale_answer"] is False

    # Citation tag [S2] must not falsely trigger stale fact "2"
    cited_s2 = evaluate_answer_factuality(
        answer="Employees receive a remote work allowance of 4 days per week [S2].",
        actual_status="answered",
        expected_status="answered",
        expected_facts=["4"],
        stale_facts=["2", "3"],
    )
    assert cited_s2["answer_correct"] is True
    assert cited_s2["stale_answer"] is False

    negated = evaluate_answer_factuality(
        answer="Employees do not receive 24 days of paid leave [S1].",
        actual_status="answered",
        expected_status="answered",
        expected_facts=["24"],
        stale_facts=["18"],
    )
    assert negated["answer_correct"] is False

    stale = evaluate_answer_factuality(
        answer="Employees receive 18 days of annual paid leave [S1].",
        actual_status="answered",
        expected_status="answered",
        expected_facts=["24"],
        stale_facts=["18", "21"],
    )
    assert stale["answer_correct"] is False
    assert stale["stale_answer"] is True

    # Abstention & unnecessary abstention
    abst_ok = evaluate_answer_factuality(
        answer="Insufficient information.",
        actual_status="insufficient_context",
        expected_status="insufficient_context",
        expected_facts=[],
        stale_facts=[],
    )
    assert abst_ok["abstention_correct"] is True

    unnecessary = evaluate_answer_factuality(
        answer="Insufficient information.",
        actual_status="insufficient_context",
        expected_status="answered",
        expected_facts=["24"],
        stale_facts=[],
    )
    assert unnecessary["unnecessary_abstention"] is True
    assert unnecessary["answer_correct"] is False

    # Infrastructure error must NOT count as abstention or evaluation score
    err_eval = evaluate_answer_factuality(
        answer="",
        actual_status="error",
        expected_status="insufficient_context",
        expected_facts=[],
        stale_facts=[],
    )
    assert err_eval["abstention_correct"] is None
    assert err_eval["answer_correct"] is None


def test_citation_validation_and_latency_aggregation() -> None:
    """Check citation validity/support separation and latency summary statistics."""
    valid, supp = evaluate_citations(
        actual_status="answered",
        expected_status="answered",
        sources=[
            {
                "version_id": "v3",
                "excerpt": "Full-time employees receive 24 days of annual paid leave.",
            }
        ],
        expected_version_ids={"v3"},
        supporting_evidence=["24 days of annual paid leave"],
    )
    assert (valid, supp) == (True, True)

    bad_ver, _ = evaluate_citations(
        actual_status="answered",
        expected_status="answered",
        sources=[{"version_id": "v1", "excerpt": "18 days"}],
        expected_version_ids={"v3"},
        supporting_evidence=["24 days"],
    )
    assert bad_ver is False

    stats = summarize_latencies([10.0, None, 20.0, 30.0, 40.0])
    assert stats["count"] == 4
    assert stats["mean_ms"] == 25.0
    assert stats["median_ms"] == 25.0
    assert stats["min_ms"] == 10.0
    assert stats["max_ms"] == 40.0
    assert stats["p95_ms"] == 40.0

    assert safe_rate([True, False, None]) == (0.5, 1, 2)
    assert safe_mean([None]) == (None, 0)
