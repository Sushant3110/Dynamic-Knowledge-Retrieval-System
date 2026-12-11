"""Document Management page: uploads, versions, retries, monitoring, and sync."""

from datetime import date
from typing import Any, Callable

import pandas as pd
import streamlit as st

from frontend.api_client import BackendAPIClient, BackendAPIError
from frontend.views.knowledge_assistant import build_document_option_labels

SUPPORTED_EXTENSIONS = ["pdf", "txt", "docx"]


def classify_version_lifecycle(
    version: dict[str, Any], *, today_iso: str | None = None
) -> str:
    """Return a readable lifecycle label using backend-supplied applicability flags."""
    ref_today = today_iso or date.today().isoformat()
    if version.get("is_currently_applicable"):
        return "Current"
    if (
        version.get("processing_status") == "failed"
        or version.get("index_status") == "failed"
        or version.get("publication_status") == "failed"
    ):
        return "Failed"
    if version.get("publication_status") != "published":
        return "Pending"
    eff = str(version.get("effective_from") or "")
    if eff and eff > ref_today:
        return "Future-Effective (Scheduled)"
    return "Historical"


def _render_summary_metrics(documents: list[dict[str, Any]]) -> None:
    """Display top-level knowledge base metrics calculated strictly from backend data."""
    total_docs = len(documents)
    total_versions = sum(int(doc.get("version_count") or 1) for doc in documents)
    latest_indexed_chunks = sum(
        int(doc.get("indexed_chunk_count") or 0) for doc in documents
    )
    attention_needed = sum(
        1
        for doc in documents
        if doc.get("index_status") != "indexed"
        or doc.get("publication_status") != "published"
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Logical Documents", total_docs)
    col2.metric("Total Stored Versions", total_versions)
    col3.metric("Indexed Chunks (Latest)", latest_indexed_chunks)
    col4.metric("Pending / Failed Latest", attention_needed)


def _render_documents_and_versions_tab(
    client: BackendAPIClient,
    documents: list[dict[str, Any]],
    on_refresh: Callable[[], None],
) -> None:
    """Render registered document list, selected document details, history, and retries."""
    if not documents:
        st.info(
            "No documents are registered yet. Switch to the Upload Documents tab to add PDF, TXT, or DOCX files."
        )
        return

    table_rows = [
        {
            "Title": doc.get("title", ""),
            "Latest Version": f"v{doc.get('version_number', 1)}",
            "Versions": int(doc.get("version_count") or 1),
            "Effective Date": doc.get("effective_from") or "—",
            "Indexing": doc.get("index_status", "pending"),
            "Publication": doc.get("publication_status", "pending"),
            "Uploaded": str(doc.get("uploaded_at") or "")[:19].replace("T", " "),
        }
        for doc in documents
    ]
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)
    st.caption(
        "Each row is a logical document family. Multiple historical, current, or future versions live inside that same document—select it below to inspect its complete Version History."
    )

    option_map = build_document_option_labels(documents)
    selected_label = st.selectbox(
        "Inspect Logical Document",
        options=list(option_map.keys()),
        key="dm_selected_doc_label",
    )
    selected_doc_id = option_map[selected_label]
    st.session_state["selected_document_id"] = selected_doc_id

    try:
        detail = client.get_document_details(selected_doc_id)
        current_info = client.get_current_version(selected_doc_id)
    except BackendAPIError as exc:
        st.error(f"Could not load document details: {exc.message}")
        return

    st.divider()
    st.subheader(f"Selected Document: {detail.get('title', selected_doc_id)}")

    for warn_msg in current_info.get("warnings") or []:
        st.warning(warn_msg)

    current_ver = current_info.get("current_version")
    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.write(f"**Document ID:** `{detail.get('document_id')}`")
        if current_ver:
            st.write(
                f"**Current Applicable Version:** Version {current_ver['version_number']} "
                f"(`{current_ver.get('original_filename')}`)"
            )
            st.write(f"**Current Effective From:** {current_ver.get('effective_from')}")
            st.write(
                f"**Applicable Chunks:** {current_ver.get('indexed_chunk_count', 0)} / "
                f"{current_ver.get('chunk_count', 0)}"
            )
        else:
            st.write("**Current Applicable Version:** None published for today")
            st.caption(str(current_info.get("message") or ""))

    with info_col2:
        if current_ver:
            st.write(f"**Indexing Status:** {current_ver.get('index_status')}")
            st.write(f"**Publication Status:** {current_ver.get('publication_status')}")
            st.write(
                f"**Uploaded:** {str(current_ver.get('uploaded_at') or '')[:19].replace('T', ' ')}"
            )
        monitored_path = detail.get("monitored_file_path")
        sync_status = detail.get("latest_sync_status")
        if monitored_path:
            st.write(f"**Monitored File:** `{monitored_path}` ({sync_status or 'registered'})")
        else:
            st.write("**Monitored File:** Not registered")

    st.subheader("Version History")
    versions = list(detail.get("versions") or [])
    if not versions:
        st.info("No versions recorded for this document.")
        return

    today_iso = date.today().isoformat()
    for ver in sorted(versions, key=lambda v: int(v.get("version_number") or 0), reverse=True):
        lifecycle = classify_version_lifecycle(ver, today_iso=today_iso)
        ver_num = ver.get("version_number")
        ver_id = str(ver.get("version_id"))
        header = (
            f"Version {ver_num} — {ver.get('original_filename')} "
            f"[{lifecycle}] | Effective: {ver.get('effective_from') or 'N/A'}"
        )
        expanded = lifecycle in {"Current", "Failed", "Pending"}
        with st.expander(header, expanded=expanded):
            vcol1, vcol2, vcol3 = st.columns(3)
            vcol1.write(f"**Processing:** {ver.get('processing_status')}")
            vcol2.write(f"**Indexing:** {ver.get('index_status')}")
            vcol3.write(f"**Publication:** {ver.get('publication_status')}")

            st.caption(
                f"Version ID: {ver_id} | Chunks: {ver.get('indexed_chunk_count', 0)}/"
                f"{ver.get('chunk_count', 0)} indexed | Source: {ver.get('update_source', 'upload')} | "
                f"Uploaded: {str(ver.get('uploaded_at') or '')[:19].replace('T', ' ')}"
            )
            if ver.get("error_message"):
                st.error(f"Processing/Publication error: {ver['error_message']}")
            if ver.get("indexing_error"):
                st.error(f"Indexing error: {ver['indexing_error']}")

            can_retry = ver.get("processing_status") == "processed" and (
                ver.get("index_status") != "indexed"
                or ver.get("publication_status") != "published"
            )
            if can_retry:
                if st.button(
                    f"Retry Indexing & Publish (Version {ver_num})",
                    key=f"dm_retry_{selected_doc_id}_{ver_id}",
                ):
                    with st.spinner(f"Retrying indexing for Version {ver_num}..."):
                        try:
                            retry_res = client.retry_version_index(selected_doc_id, ver_id)
                        except BackendAPIError as exc:
                            st.error(f"Retry failed: {exc.message}")
                        else:
                            st.session_state["dm_last_operation"] = {
                                "level": "success",
                                "message": (
                                    f"Version {ver_num}: {retry_res.get('message', 'Retry complete')} "
                                    f"(index={retry_res.get('index_status')}, "
                                    f"publication={retry_res.get('publication_status')})."
                                ),
                            }
                            on_refresh()
                            st.rerun()


def _render_upload_documents_tab(
    client: BackendAPIClient,
    on_refresh: Callable[[], None],
) -> None:
    """Render new document upload form supporting PDF, TXT, DOCX batches."""
    st.subheader("Upload New Documents")
    st.caption(
        f"Supported formats: {', '.join(ext.upper() for ext in SUPPORTED_EXTENSIONS)} | "
        f"Max file size: {client.config.max_file_size_mb} MB | "
        f"Max files per upload: {client.config.max_files_per_upload}."
    )
    st.caption(
        "If no custom effective date is provided, the backend assigns today's local date as an inferred effective date. "
        "Upload documents with different effective dates in separate batches."
    )

    use_custom_date = st.checkbox(
        "Specify custom effective date for this upload",
        value=False,
        key="dm_upload_use_date",
    )
    effective_from_str: str | None = None
    if use_custom_date:
        chosen_date = st.date_input(
            "Effective From",
            value=date.today(),
            key="dm_upload_effective_date",
        )
        if isinstance(chosen_date, date):
            effective_from_str = chosen_date.isoformat()

    uploaded_files = st.file_uploader(
        "Choose PDF, TXT, or DOCX files",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=True,
        key="dm_new_upload_files",
    )

    if st.button(
        "Upload & Index Documents",
        type="primary",
        key="dm_submit_new_upload",
    ):
        if not uploaded_files:
            st.warning("Select at least one file before uploading.")
            return
        if len(uploaded_files) > client.config.max_files_per_upload:
            st.error(
                f"Too many files selected ({len(uploaded_files)}). "
                f"Maximum allowed per request is {client.config.max_files_per_upload}."
            )
            return

        max_bytes = client.config.max_file_size_mb * 1024 * 1024
        oversized = [f.name for f in uploaded_files if f.size > max_bytes]
        if oversized:
            st.error(
                f"File(s) exceed the {client.config.max_file_size_mb} MB limit: {', '.join(oversized)}."
            )
            return

        file_payload = [
            (f.name, f.getvalue(), f.type or "application/octet-stream")
            for f in uploaded_files
        ]
        with st.spinner("Uploading, extracting, chunking, and generating embeddings..."):
            try:
                outcome = client.upload_documents(
                    file_payload, effective_from=effective_from_str
                )
            except BackendAPIError as exc:
                st.error(f"Upload failed: {exc.message}")
                return

        st.session_state["dm_last_upload_result"] = outcome
        on_refresh()
        st.rerun()

    last_upload = st.session_state.get("dm_last_upload_result")
    if isinstance(last_upload, dict):
        st.divider()
        st.markdown("**Latest Upload Outcome**")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total", last_upload.get("total_files", 0))
        m2.metric("Processed", last_upload.get("successful", 0))
        m3.metric("Duplicates", last_upload.get("duplicates", 0))
        m4.metric("Failed", last_upload.get("failed", 0))

        for item in last_upload.get("results") or []:
            status_val = item.get("status")
            proc = item.get("processing_status")
            idx = item.get("index_status")
            pub = item.get("publication_status")
            summary = (
                f"**{item.get('filename')}** — {item.get('message')} "
                f"(processing={proc}, index={idx}, publication={pub}, "
                f"chunks={item.get('indexed_chunk_count', 0)}/{item.get('chunk_count', 0)})"
            )
            if status_val == "failed":
                st.error(summary)
            elif status_val == "duplicate" or idx != "indexed" or pub != "published":
                st.warning(summary)
            else:
                st.success(summary)
            for w in item.get("warnings") or []:
                st.warning(w)


def _render_upload_version_tab(
    client: BackendAPIClient,
    documents: list[dict[str, Any]],
    on_refresh: Callable[[], None],
) -> None:
    """Render form to attach a new version to an existing logical document."""
    st.subheader("Upload Updated Document Version")
    if not documents:
        st.info("Upload an initial logical document before adding new versions.")
        return

    option_map = build_document_option_labels(documents)
    selected_label = st.selectbox(
        "Target Logical Document",
        options=list(option_map.keys()),
        key="dm_version_target_label",
    )
    target_doc_id = option_map[selected_label]
    target_doc = next(
        (d for d in documents if d["document_id"] == target_doc_id), {}
    )
    st.info(
        f"Selected logical document: **{target_doc.get('title', target_doc_id)}** "
        f"(ID: `{target_doc_id}`, versions so far: {target_doc.get('version_count', 1)})"
    )

    version_file = st.file_uploader(
        "Choose updated document file (.pdf, .txt, .docx)",
        type=SUPPORTED_EXTENSIONS,
        accept_multiple_files=False,
        key="dm_version_upload_file",
    )
    effective_date = st.date_input(
        "Effective From Date (required)",
        value=date.today(),
        key="dm_version_effective_date",
    )

    if st.button(
        "Upload & Publish New Version",
        type="primary",
        key="dm_submit_version_upload",
    ):
        if version_file is None:
            st.warning("Select an updated file first.")
            return
        if not isinstance(effective_date, date):
            st.error("Select a valid effective date.")
            return

        max_bytes = client.config.max_file_size_mb * 1024 * 1024
        if version_file.size > max_bytes:
            st.error(
                f"File exceeds the {client.config.max_file_size_mb} MB limit."
            )
            return

        with st.spinner("Processing, indexing, and validating new version..."):
            try:
                res = client.upload_document_version(
                    target_doc_id,
                    (
                        version_file.name,
                        version_file.getvalue(),
                        version_file.type or "application/octet-stream",
                    ),
                    effective_from=effective_date.isoformat(),
                )
            except BackendAPIError as exc:
                st.error(f"Version upload failed: {exc.message}")
                return

        st.session_state["dm_last_version_result"] = res
        on_refresh()
        st.rerun()

    last_ver = st.session_state.get("dm_last_version_result")
    if isinstance(last_ver, dict):
        st.divider()
        st.markdown("**Latest Version Update Result**")
        v_status = last_ver.get("status")
        msg = (
            f"{last_ver.get('message', '')} — "
            f"Version: {last_ver.get('version_number') or 'N/A'} | "
            f"Effective: {last_ver.get('effective_from')} | "
            f"Processing: {last_ver.get('processing_status')} | "
            f"Indexing: {last_ver.get('index_status')} | "
            f"Publication: {last_ver.get('publication_status')}"
        )
        if v_status == "failed" or last_ver.get("publication_status") == "failed":
            st.error(msg)
        elif v_status == "unchanged":
            st.info(msg)
        else:
            st.success(msg)
        for w in last_ver.get("warnings") or []:
            st.warning(w)


def _render_monitored_and_sync_tab(
    client: BackendAPIClient,
    documents: list[dict[str, Any]],
    on_refresh: Callable[[], None],
) -> None:
    """Render monitored local file registration and manual synchronisation controls."""
    st.subheader("Monitored Files & Manual Synchronisation")
    st.info(
        "Monitored files must be located in the backend's configured monitored folder (`data/monitored/`). "
        "Manual synchronisation checks registered local files rather than every external source."
    )

    col_reg, col_sync = st.columns(2)
    with col_reg:
        st.markdown("**Register Monitored File**")
        if not documents:
            st.caption("Upload a logical document first before registering a monitored file.")
        else:
            option_map = build_document_option_labels(documents)
            selected_label = st.selectbox(
                "Logical Document",
                options=list(option_map.keys()),
                key="dm_monitor_doc_label",
            )
            rel_path = st.text_input(
                "Relative Path inside data/monitored/",
                placeholder="employee_leave_policy.txt",
                key="dm_monitor_rel_path",
            )
            if st.button("Register Monitored File", key="dm_submit_monitor"):
                if not rel_path.strip():
                    st.warning("Enter a relative filename or path inside data/monitored/.")
                else:
                    with st.spinner("Registering monitored local file..."):
                        try:
                            reg_res = client.register_monitored_file(
                                option_map[selected_label], rel_path.strip()
                            )
                        except BackendAPIError as exc:
                            st.error(f"Registration failed: {exc.message}")
                        else:
                            st.session_state["dm_last_monitor_result"] = reg_res
                            on_refresh()
                            st.rerun()

        last_reg = st.session_state.get("dm_last_monitor_result")
        if isinstance(last_reg, dict):
            if last_reg.get("content_matches_current"):
                st.success(str(last_reg.get("message") or "Monitored file registered."))
            else:
                st.warning(str(last_reg.get("message") or "Content mismatch detected."))

    with col_sync:
        st.markdown("**Run Manual Synchronisation**")
        use_sync_date = st.checkbox(
            "Specify Effective Date for detected updates",
            value=False,
            key="dm_sync_use_date",
        )
        sync_eff_str: str | None = None
        if use_sync_date:
            sync_date = st.date_input(
                "Synchronisation Effective Date",
                value=date.today(),
                key="dm_sync_effective_date",
            )
            if isinstance(sync_date, date):
                sync_eff_str = sync_date.isoformat()

        if st.button(
            "Run Manual Synchronisation",
            type="primary",
            key="dm_submit_sync_refresh",
        ):
            with st.spinner("Checking registered files and processing updates..."):
                try:
                    sync_res = client.refresh_sync(effective_from=sync_eff_str)
                except BackendAPIError as exc:
                    st.error(f"Synchronisation failed: {exc.message}")
                else:
                    st.session_state["dm_last_sync_result"] = sync_res
                    on_refresh()
                    st.rerun()

    last_sync = st.session_state.get("dm_last_sync_result")
    if isinstance(last_sync, dict):
        st.divider()
        st.markdown("**Latest Manual Synchronisation Summary**")
        s1, s2, s3, s4, s5 = st.columns(5)
        s1.metric("Checked", last_sync.get("total_checked", 0))
        s2.metric("Updated", last_sync.get("updated", 0))
        s3.metric("Unchanged", last_sync.get("unchanged", 0))
        s4.metric("Missing", last_sync.get("missing", 0))
        s5.metric("Failed", last_sync.get("failed", 0))
        for item in last_sync.get("results") or []:
            st_val = item.get("status")
            line = f"**{item.get('title')}** (`{item.get('registered_file')}`) — {st_val}: {item.get('message')}"
            if st_val in {"failed", "missing"}:
                st.error(line)
            elif st_val == "updated":
                st.success(line)
            else:
                st.info(line)

    st.divider()
    st.markdown("**Registered Monitored Files Status**")
    try:
        sync_rows = client.get_sync_status()
    except BackendAPIError as exc:
        st.error(f"Could not fetch sync status: {exc.message}")
        return

    if not sync_rows:
        st.caption("No monitored local files are registered yet.")
    else:
        formatted = [
            {
                "Title": r.get("title", ""),
                "Registered File": r.get("registered_file", ""),
                "Status": r.get("sync_status", ""),
                "Last Checked": str(r.get("checked_at") or "")[:19].replace("T", " "),
                "Error": r.get("error_message") or "—",
            }
            for r in sync_rows
        ]
        st.dataframe(pd.DataFrame(formatted), width="stretch", hide_index=True)


def render_document_management_page(
    client: BackendAPIClient,
    health: dict[str, Any],
    documents: list[dict[str, Any]],
    on_refresh: Callable[[], None],
) -> None:
    """Render the Document Management workspace."""
    st.title("Document Management")
    st.caption(
        "Upload new documents, inspect version applicability, attach updated revisions, "
        "retry failed indexing, and manually synchronise monitored local files."
    )

    if health.get("state") != "online":
        st.error(
            f"{health.get('message', 'Backend unavailable.')} "
            "Document management requires a running FastAPI backend."
        )
        return

    last_op = st.session_state.pop("dm_last_operation", None)
    if isinstance(last_op, dict) and last_op.get("message"):
        if last_op.get("level") == "error":
            st.error(last_op["message"])
        else:
            st.success(last_op["message"])

    _render_summary_metrics(documents)
    st.divider()

    tab_docs, tab_upload, tab_version, tab_sync = st.tabs(
        [
            "Documents & Versions",
            "Upload Documents",
            "Upload New Version",
            "Monitored Files & Sync",
        ]
    )

    with tab_docs:
        _render_documents_and_versions_tab(client, documents, on_refresh)
    with tab_upload:
        _render_upload_documents_tab(client, on_refresh)
    with tab_version:
        _render_upload_version_tab(client, documents, on_refresh)
    with tab_sync:
        _render_monitored_and_sync_tab(client, documents, on_refresh)
