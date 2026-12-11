"""Streamlit AppTest tests for Knowledge Assistant and Document Management pages."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from frontend.api_client import FrontendConfig

APP_PATH = str(Path(__file__).resolve().parents[1] / "frontend" / "app.py")


def _fake_client(
    *,
    online: bool = True,
    documents: list[dict[str, Any]] | None = None,
    detail: dict[str, Any] | None = None,
    current_info: dict[str, Any] | None = None,
    sync_status: list[dict[str, Any]] | None = None,
    ask_response: dict[str, Any] | None = None,
) -> MagicMock:
    client = MagicMock()
    client.config = FrontendConfig()
    if online:
        client.check_health.return_value = {
            "state": "online",
            "database": "connected",
            "message": "Backend online (SQLite connected).",
        }
    else:
        client.check_health.return_value = {
            "state": "unavailable",
            "database": "unknown",
            "message": "Backend is not reachable at http://127.0.0.1:8000.",
        }
    client.list_documents.return_value = documents if documents is not None else []
    client.get_document_details.return_value = detail or {}
    client.get_current_version.return_value = current_info or {}
    client.get_sync_status.return_value = sync_status if sync_status is not None else []
    if ask_response is not None:
        client.ask_question.return_value = ask_response
    return client


def test_app_startup_offline_and_empty_kb_states() -> None:
    """App starts cleanly when backend is offline and shows empty KB prompt when online with 0 docs."""
    offline_client = _fake_client(online=False)
    with patch("frontend.api_client.BackendAPIClient", return_value=offline_client):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

    assert not at.exception
    assert any("not reachable" in err.value for err in at.error)
    assert at.chat_input[0].disabled is True

    empty_client = _fake_client(online=True, documents=[])
    with patch("frontend.api_client.BackendAPIClient", return_value=empty_client):
        at_empty = AppTest.from_file(APP_PATH, default_timeout=15)
        at_empty.run()

    assert not at_empty.exception
    assert any(
        "Upload and index documents in Document Management" in info.value
        for info in at_empty.info
    )


def test_query_modes_conditional_dates_chat_citations_warnings_and_clear() -> None:
    """Query mode switches show conditional dates, answers render citations/warnings, and clear resets chat."""
    docs = [
        {
            "document_id": "doc-1",
            "title": "Employee Leave Policy",
            "original_filename": "leave_2026.pdf",
            "version_number": 3,
            "version_count": 3,
            "effective_from": "2026-01-01",
            "index_status": "indexed",
            "publication_status": "published",
            "indexed_chunk_count": 2,
            "chunk_count": 2,
            "uploaded_at": "2026-12-11T10:00:00Z",
        }
    ]
    ask_payload = {
        "question": "How many paid leaves do employees receive?",
        "answer": "Employees receive 24 paid leaves annually. [S1]",
        "status": "answered",
        "query_mode": "current",
        "reference_date": "2026-12-11",
        "comparison_dates": None,
        "eligible_version_ids": ["ver-3"],
        "sources": [
            {
                "source_id": "S1",
                "document_id": "doc-1",
                "document_title": "Employee Leave Policy",
                "version_id": "ver-3",
                "version_number": 3,
                "filename": "leave_2026.pdf",
                "effective_from": "2026-01-01",
                "reference_date": "2026-12-11",
                "period": "2026-12-11",
                "source_location": "page 2",
                "page_number": 2,
                "chunk_id": "ver-3-0001",
                "excerpt": "Employees receive 24 paid leaves annually.",
            }
        ],
        "retrieved_chunk_count": 1,
        "context_chunk_count": 1,
        "temporal_latency_ms": 1.0,
        "retrieval_latency_ms": 15.0,
        "generation_latency_ms": 250.0,
        "response_time_ms": 266.0,
        "warnings": ["Newer update pending review."],
    }
    client = _fake_client(online=True, documents=docs, ask_response=ask_payload)

    with patch("frontend.api_client.BackendAPIClient", return_value=client):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        # Default Automatic mode has 0 date inputs
        assert len(at.sidebar.date_input) == 0

        # Historical shows 1 date input
        mode_radio = [r for r in at.sidebar.radio if r.key == "ka_query_mode_label"][0]
        mode_radio.set_value("Historical").run()
        assert len(at.sidebar.date_input) == 1

        # Comparison shows 2 date inputs
        mode_radio = [r for r in at.sidebar.radio if r.key == "ka_query_mode_label"][0]
        mode_radio.set_value("Comparison").run()
        assert len(at.sidebar.date_input) == 2

        # Submit a question
        mode_radio = [r for r in at.sidebar.radio if r.key == "ka_query_mode_label"][0]
        mode_radio.set_value("Automatic").run()
        at.chat_input[0].set_value("How many paid leaves do employees receive?").run()

        assert not at.exception
        assert any("24 paid leaves annually" in m.value for m in at.markdown)
        assert any("Newer update pending review." in w.value for w in at.warning)
        assert any("Employee Leave Policy" in exp.label for exp in at.expander)
        assert len(at.session_state["chat_messages"]) == 1

        # Clear conversation resets history
        clear_btn = [b for b in at.sidebar.button if b.key == "ka_clear_conversation"][0]
        clear_btn.click().run()
        assert len(at.session_state["chat_messages"]) == 0


def test_navigation_and_document_management_status_rendering() -> None:
    """Navigate to Document Management and verify document details, version lifecycle, and sync table."""
    docs = [
        {
            "document_id": "doc-1",
            "title": "Employee Leave Policy",
            "original_filename": "leave_2099.pdf",
            "version_number": 3,
            "version_count": 3,
            "effective_from": "2099-01-01",
            "index_status": "failed",
            "publication_status": "failed",
            "indexed_chunk_count": 0,
            "chunk_count": 1,
            "uploaded_at": "2026-12-11T10:00:00Z",
        }
    ]
    detail = {
        "document_id": "doc-1",
        "title": "Employee Leave Policy",
        "created_at": "2026-12-11T09:00:00Z",
        "monitored_file_path": "leave.txt",
        "latest_sync_status": "unchanged",
        "versions": [
            {
                "version_id": "ver-1",
                "document_id": "doc-1",
                "version_number": 1,
                "original_filename": "leave_2024.txt",
                "effective_from": "2024-01-01",
                "uploaded_at": "2026-12-11T09:00:00Z",
                "processing_status": "processed",
                "index_status": "indexed",
                "publication_status": "published",
                "chunk_count": 1,
                "indexed_chunk_count": 1,
                "is_currently_applicable": False,
            },
            {
                "version_id": "ver-2",
                "document_id": "doc-1",
                "version_number": 2,
                "original_filename": "leave_2026.pdf",
                "effective_from": "2026-01-01",
                "uploaded_at": "2026-12-11T09:30:00Z",
                "processing_status": "processed",
                "index_status": "indexed",
                "publication_status": "published",
                "chunk_count": 1,
                "indexed_chunk_count": 1,
                "is_currently_applicable": True,
            },
            {
                "version_id": "ver-3",
                "document_id": "doc-1",
                "version_number": 3,
                "original_filename": "leave_2099.pdf",
                "effective_from": "2026-06-01",
                "uploaded_at": "2026-12-11T10:00:00Z",
                "processing_status": "processed",
                "index_status": "failed",
                "publication_status": "failed",
                "chunk_count": 1,
                "indexed_chunk_count": 0,
                "indexing_error": "Chroma timeout",
                "is_currently_applicable": False,
            },
        ],
    }
    current_info = {
        "document_id": "doc-1",
        "title": "Employee Leave Policy",
        "has_applicable_version": True,
        "as_of_date": "2026-12-11",
        "current_version": detail["versions"][1],
        "warnings": ["Document 'doc-1' has a newer failed update (version 3)."],
        "message": "Version 2 is applicable.",
    }
    sync_rows = [
        {
            "document_id": "doc-1",
            "title": "Employee Leave Policy",
            "registered_file": "leave.txt",
            "sync_status": "unchanged",
            "checked_at": "2026-12-11T10:05:00Z",
            "error_message": None,
        }
    ]
    client = _fake_client(
        online=True,
        documents=docs,
        detail=detail,
        current_info=current_info,
        sync_status=sync_rows,
    )

    with patch("frontend.api_client.BackendAPIClient", return_value=client):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        nav_radio = [r for r in at.sidebar.radio if r.key == "active_page"][0]
        nav_radio.set_value("Document Management").run()

        assert not at.exception
        assert any("Document Management" in t.value for t in at.title)
        assert any("newer failed update" in w.value for w in at.warning)
        exp_labels = [e.label for e in at.expander]
        assert any("[Current]" in lbl for lbl in exp_labels)
        assert any("[Failed]" in lbl for lbl in exp_labels)
        assert any("[Historical]" in lbl for lbl in exp_labels)
        assert any(
            "Retry Indexing & Publish (Version 3)" in b.label for b in at.button
        )


def test_response_statuses_and_chat_persistence_across_navigation() -> None:
    """Verify insufficient_context, clarification_required, conflicting_information, unverified_answer, and history persistence."""
    docs = [
        {
            "document_id": "doc-1",
            "title": "Employee Leave Policy",
            "original_filename": "leave_2026.pdf",
            "version_number": 1,
            "version_count": 1,
            "effective_from": "2026-01-01",
            "index_status": "indexed",
            "publication_status": "published",
            "indexed_chunk_count": 1,
            "chunk_count": 1,
            "uploaded_at": "2026-12-11T10:00:00Z",
        }
    ]
    responses = [
        {
            "question": "Revenue?",
            "answer": "I could not find sufficient information in the uploaded documents to answer this question.",
            "status": "insufficient_context",
            "query_mode": "current",
            "reference_date": "2026-12-11",
            "sources": [],
            "retrieved_chunk_count": 0,
            "context_chunk_count": 0,
            "response_time_ms": 5.0,
            "warnings": [],
        },
        {
            "question": "Policy long ago?",
            "answer": "The temporal phrase 'long ago' is ambiguous.",
            "status": "clarification_required",
            "query_mode": "historical",
            "sources": [],
            "retrieved_chunk_count": 0,
            "context_chunk_count": 0,
            "response_time_ms": 2.0,
            "warnings": [],
        },
        {
            "question": "Paid leaves?",
            "answer": "Conflicting values: 24 [S1] vs 20 [S2].",
            "status": "conflicting_information",
            "query_mode": "current",
            "reference_date": "2026-12-11",
            "sources": [
                {
                    "source_id": "S1",
                    "document_id": "doc-1",
                    "document_title": "Leave Policy",
                    "version_id": "v1",
                    "version_number": 1,
                    "filename": "leave.txt",
                    "source_location": "line 1",
                    "chunk_id": "v1-0001",
                    "excerpt": "24 paid leaves",
                }
            ],
            "retrieved_chunk_count": 2,
            "context_chunk_count": 2,
            "response_time_ms": 120.0,
            "warnings": [],
        },
        {
            "question": "Carryover?",
            "answer": "Carryover is 5 days.",
            "status": "unverified_answer",
            "query_mode": "current",
            "reference_date": "2026-12-11",
            "sources": [],
            "retrieved_chunk_count": 1,
            "context_chunk_count": 1,
            "response_time_ms": 95.0,
            "warnings": ["No explicit citations."],
        },
    ]
    client = _fake_client(
        online=True,
        documents=docs,
        detail={"document_id": "doc-1", "title": "Employee Leave Policy", "versions": []},
        current_info={"has_applicable_version": False, "warnings": [], "message": "None"},
    )
    client.ask_question.side_effect = responses

    with patch("frontend.api_client.BackendAPIClient", return_value=client):
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        for q in ("Revenue?", "Policy long ago?", "Paid leaves?", "Carryover?"):
            at.chat_input[0].set_value(q).run()

        assert not at.exception
        assert any("could not find sufficient information" in i.value for i in at.info)
        assert any("ambiguous" in w.value for w in at.warning)
        assert any("Conflicting information detected" in w.value for w in at.warning)
        assert any("could not be fully validated" in w.value for w in at.warning)
        assert len(at.session_state["chat_messages"]) == 4

        # Switch to Document Management and back; conversation must persist without re-calling ask_question
        nav_radio = [r for r in at.sidebar.radio if r.key == "active_page"][0]
        nav_radio.set_value("Document Management").run()
        nav_radio = [r for r in at.sidebar.radio if r.key == "active_page"][0]
        nav_radio.set_value("Knowledge Assistant").run()
        assert len(at.session_state["chat_messages"]) == 4
        assert client.ask_question.call_count == 4

