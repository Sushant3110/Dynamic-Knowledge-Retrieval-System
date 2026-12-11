"""Streamlit frontend entrypoint for Dynamic Knowledge Retrieval System."""

from pathlib import Path
import sys
import time
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from frontend.api_client import BackendAPIClient, BackendAPIError, load_frontend_config
from frontend.views.document_management import render_document_management_page
from frontend.views.knowledge_assistant import (
    render_knowledge_assistant_page,
    render_knowledge_assistant_sidebar,
)

PAGES = ("Knowledge Assistant", "Document Management")
_HEALTH_CACHE_TTL_SECONDS = 10.0


def create_api_client() -> BackendAPIClient:
    """Create the configured BackendAPIClient instance."""
    return BackendAPIClient(config=load_frontend_config())


def _get_backend_health(client: BackendAPIClient, *, force: bool = False) -> dict[str, Any]:
    """Check backend health, briefly caching only healthy responses."""
    now = time.monotonic()
    cached = st.session_state.get("_cached_health")
    cached_at = float(st.session_state.get("_cached_health_at", 0.0))

    if (
        not force
        and isinstance(cached, dict)
        and cached.get("state") == "online"
        and (now - cached_at) < _HEALTH_CACHE_TTL_SECONDS
    ):
        return cached

    health = client.check_health()
    if health.get("state") == "online":
        st.session_state["_cached_health"] = health
        st.session_state["_cached_health_at"] = now
    else:
        st.session_state.pop("_cached_health", None)
        st.session_state.pop("_cached_health_at", None)
    return health


def _trigger_data_refresh() -> None:
    """Clear short-lived frontend caches so updated documents are reloaded."""
    st.session_state.pop("_cached_documents", None)
    st.session_state.pop("_cached_health", None)
    st.session_state.pop("_cached_health_at", None)


def _load_documents(
    client: BackendAPIClient, health: dict[str, Any]
) -> tuple[list[dict[str, Any]], str | None]:
    """Fetch registered documents cleanly when the backend is online."""
    if health.get("state") != "online":
        return [], None

    cached_docs = st.session_state.get("_cached_documents")
    if isinstance(cached_docs, list):
        return cached_docs, None

    try:
        docs = client.list_documents()
    except BackendAPIError as exc:
        return [], exc.message

    st.session_state["_cached_documents"] = docs
    return docs, None


def main() -> None:
    """Configure Streamlit page, sidebar navigation, health indicator, and active view."""
    st.set_page_config(
        page_title="Dynamic Knowledge Retrieval System",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    client = create_api_client()

    st.sidebar.title("Knowledge Retrieval")
    st.sidebar.caption("Dynamic Knowledge Retrieval System")

    st.session_state.setdefault("active_page", PAGES[0])
    active_page = st.sidebar.radio(
        "Navigation",
        options=PAGES,
        key="active_page",
    )

    st.sidebar.divider()
    st.sidebar.subheader("Backend Status")
    force_refresh = st.sidebar.button(
        "Retry Connection",
        key="sidebar_retry_connection",
        width="stretch",
    )
    if force_refresh:
        _trigger_data_refresh()

    health = _get_backend_health(client, force=force_refresh)
    state = health.get("state")
    if state == "online":
        st.sidebar.success("Backend online (SQLite connected)")
    elif state == "unhealthy":
        st.sidebar.warning(health.get("message", "Backend unhealthy."))
    else:
        st.sidebar.error(health.get("message", "Backend unavailable."))
        st.sidebar.caption(
            "Start backend: `python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000`"
        )

    documents, docs_error = _load_documents(client, health)
    if docs_error:
        st.sidebar.warning(f"Document list error: {docs_error}")

    if active_page == "Knowledge Assistant":
        query_options = render_knowledge_assistant_sidebar(client, documents)
        render_knowledge_assistant_page(client, health, documents, query_options)
    else:
        if st.sidebar.button(
            "Refresh Documents",
            key="sidebar_refresh_documents",
            width="stretch",
        ):
            _trigger_data_refresh()
            st.rerun()
        render_document_management_page(
            client, health, documents, on_refresh=_trigger_data_refresh
        )


if __name__ == "__main__":
    main()
