"""Knowledge Assistant page: version-aware conversational Q&A UI."""

from datetime import date, timedelta
from typing import Any

import streamlit as st

from frontend.api_client import BackendAPIClient, BackendAPIError
from frontend.components.citations import render_citations

_MODE_LABELS = {
    "Automatic": "auto",
    "Current": "current",
    "Historical": "historical",
    "Comparison": "comparison",
}


def build_document_option_labels(documents: list[dict[str, Any]]) -> dict[str, str]:
    """Return display_label -> document_id mapping, disambiguating duplicate titles."""
    title_counts: dict[str, int] = {}
    for doc in documents:
        title = str(doc.get("title") or doc.get("original_filename") or "Untitled")
        title_counts[title] = title_counts.get(title, 0) + 1

    options: dict[str, str] = {}
    for doc in documents:
        doc_id = str(doc["document_id"])
        title = str(doc.get("title") or doc.get("original_filename") or doc_id)
        if title_counts.get(title, 0) > 1 or title in options:
            label = f"{title} ({doc_id[:8]})"
        else:
            label = title
        options[label] = doc_id
    return options


def _has_searchable_documents(documents: list[dict[str, Any]]) -> bool:
    """Return True when the backend has at least one indexed document or multi-version history."""
    return any(
        doc.get("index_status") == "indexed"
        or int(doc.get("indexed_chunk_count") or 0) > 0
        or int(doc.get("version_count") or 1) > 1
        for doc in documents
    )


def render_knowledge_assistant_sidebar(
    client: BackendAPIClient,
    documents: list[dict[str, Any]],
) -> dict[str, Any]:
    """Render Knowledge Assistant query controls in the sidebar."""
    st.sidebar.divider()
    st.sidebar.subheader("Query Settings")

    selected_mode_label = st.sidebar.radio(
        "Query Mode",
        options=list(_MODE_LABELS.keys()),
        index=0,
        key="ka_query_mode_label",
        help=(
            "Automatic detects explicit years/dates in your question. "
            "Current uses today's active policy; Historical and Comparison use selected dates."
        ),
    )
    mode = _MODE_LABELS[selected_mode_label]

    as_of_date_str: str | None = None
    comparison_dates_str: list[str] | None = None
    today = date.today()

    if mode == "historical":
        selected_date = st.sidebar.date_input(
            "Reference Date",
            value=st.session_state.get("ka_historical_date_default", today),
            key="ka_historical_date",
        )
        if isinstance(selected_date, date):
            as_of_date_str = selected_date.isoformat()

    elif mode == "comparison":
        default_a = date(today.year - 1, 1, 1) if today.year > 1900 else today - timedelta(days=365)
        date_a = st.sidebar.date_input(
            "First Date (Period A)",
            value=default_a,
            key="ka_comparison_date_a",
        )
        date_b = st.sidebar.date_input(
            "Second Date (Period B)",
            value=today,
            key="ka_comparison_date_b",
        )
        if isinstance(date_a, date) and isinstance(date_b, date):
            comparison_dates_str = [date_a.isoformat(), date_b.isoformat()]

    option_map = build_document_option_labels(documents)
    selected_labels = st.sidebar.multiselect(
        "Filter Documents",
        options=list(option_map.keys()),
        key="ka_selected_document_labels",
        placeholder="All registered documents",
        help="Leave empty to search across all eligible published documents.",
    )
    selected_doc_ids = [option_map[lbl] for lbl in selected_labels if lbl in option_map]

    with st.sidebar.expander("Retrieval Settings", expanded=False):
        top_k = st.slider(
            "Top-K Chunks",
            min_value=1,
            max_value=client.config.max_top_k,
            value=client.config.default_top_k,
            key="ka_top_k",
        )

    if st.sidebar.button(
        "Clear Conversation",
        key="ka_clear_conversation",
        width="stretch",
    ):
        st.session_state["chat_messages"] = []
        st.rerun()

    return {
        "mode": mode,
        "as_of_date": as_of_date_str,
        "comparison_dates": comparison_dates_str,
        "document_ids": selected_doc_ids,
        "top_k": top_k,
    }


def _render_answer_entry(entry: dict[str, Any]) -> None:
    """Render one stored or newly received assistant response cleanly."""
    status_label = entry.get("status", "answered")
    answer = str(entry.get("answer") or "")
    warnings = list(entry.get("warnings") or [])
    sources = list(entry.get("sources") or [])
    query_mode = entry.get("query_mode", "current")
    ref_date = entry.get("reference_date")
    comp_dates = entry.get("comparison_dates")
    chunk_count = int(entry.get("retrieved_chunk_count") or 0)
    response_ms = entry.get("response_time_ms")

    for warning_msg in warnings:
        st.warning(warning_msg)

    if status_label == "insufficient_context":
        st.info(answer)
    elif status_label == "clarification_required":
        st.warning(answer)
        st.caption(
            "Select a specific date in Historical/Comparison mode or include an explicit year/date (YYYY-MM-DD) in your question."
        )
    elif status_label == "conflicting_information":
        st.warning("Conflicting information detected across multiple sources.")
        st.markdown(answer)
    elif status_label == "unverified_answer":
        st.warning(
            "This answer or its source citations could not be fully validated against the retrieved context."
        )
        st.markdown(answer)
    else:
        st.markdown(answer)

    meta_parts = [f"Mode: {query_mode}"]
    if query_mode == "comparison" and comp_dates and len(comp_dates) == 2:
        meta_parts.append(f"Periods: {comp_dates[0]} vs {comp_dates[1]}")
    elif query_mode == "historical" and ref_date:
        meta_parts.append(f"Historical period: {ref_date}")
    elif ref_date:
        meta_parts.append(f"Reference date: {ref_date}")
    meta_parts.append(f"Retrieved chunks: {chunk_count}")
    if response_ms is not None:
        meta_parts.append(f"Response time: {response_ms} ms")

    st.caption(" | ".join(meta_parts))
    render_citations(sources)


def render_knowledge_assistant_page(
    client: BackendAPIClient,
    health: dict[str, Any],
    documents: list[dict[str, Any]],
    query_options: dict[str, Any],
) -> None:
    """Render the main Knowledge Assistant chat workspace."""
    st.title("Knowledge Assistant")
    st.caption(
        "Ask standalone questions over your knowledge base. Each question is evaluated independently "
        "against eligible document versions for the requested date or period."
    )

    backend_online = health.get("state") == "online"
    if not backend_online:
        st.error(
            f"{health.get('message', 'Backend unavailable.')} "
            "Start FastAPI with `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000` "
            "and click Retry Connection in the sidebar."
        )

    messages: list[dict[str, Any]] = st.session_state.setdefault("chat_messages", [])

    if backend_online and not _has_searchable_documents(documents) and not messages:
        st.info("Upload and index documents in Document Management to start asking questions.")
        if st.button("Go to Document Management", key="ka_goto_doc_mgmt"):
            st.session_state["active_page"] = "Document Management"
            st.rerun()

    if not messages:
        with st.container(border=True):
            st.markdown(
                "Ask questions about your uploaded documents and explore how information has changed over time."
            )
            st.caption("Example questions (applicable once matching documents are uploaded):")
            st.markdown(
                "- *What is the current employee leave policy?*\n"
                "- *What was the leave entitlement in 2024?*\n"
                "- *Compare the leave policy between 2024 and 2026.*"
            )

    for msg in messages:
        with st.chat_message("user"):
            st.markdown(msg["question"])
        with st.chat_message("assistant"):
            _render_answer_entry(msg["response"])

    prompt = st.chat_input(
        "Ask a question about your documents...",
        disabled=not backend_online,
        key="ka_chat_input",
    )

    if prompt and prompt.strip():
        cleaned_prompt = prompt.strip()
        mode = query_options["mode"]
        comp_dates = query_options["comparison_dates"]

        if mode == "comparison" and comp_dates and comp_dates[0] == comp_dates[1]:
            st.error("Comparison mode requires two distinct dates for Period A and Period B.")
            return

        with st.chat_message("user"):
            st.markdown(cleaned_prompt)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving eligible document versions and generating answer..."):
                try:
                    response = client.ask_question(
                        cleaned_prompt,
                        mode=mode,
                        as_of_date=query_options["as_of_date"],
                        comparison_dates=comp_dates,
                        top_k=query_options["top_k"],
                        document_ids=query_options["document_ids"],
                    )
                except BackendAPIError as exc:
                    if exc.kind == "connection":
                        st.error(f"Backend connection error: {exc.message}")
                    elif exc.kind == "timeout":
                        st.error(f"Request timed out: {exc.message}")
                    elif exc.kind == "validation":
                        st.warning(f"Invalid query request: {exc.message}")
                    else:
                        st.error(f"Backend error: {exc.message}")
                    return

            _render_answer_entry(response)
            messages.append({"question": cleaned_prompt, "response": response})
