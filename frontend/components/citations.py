"""Reusable version-aware source citation rendering component."""

from typing import Any

import streamlit as st


def format_source_location_label(source: dict[str, Any]) -> str:
    """Format a truthful source location label from backend citation fields."""
    if source.get("page_number") is not None:
        return f"Page {source['page_number']}"
    if source.get("source_location"):
        return str(source["source_location"])
    if source.get("line_start") is not None:
        start = source["line_start"]
        end = source.get("line_end") or start
        return f"Line {start}" if start == end else f"Lines {start}-{end}"
    if source.get("paragraph_start") is not None:
        p_start = source["paragraph_start"]
        p_end = source.get("paragraph_end") or p_start
        return (
            f"Paragraph {p_start}"
            if p_start == p_end
            else f"Paragraphs {p_start}-{p_end}"
        )
    return "Location unavailable"


def render_citations(sources: list[dict[str, Any]]) -> None:
    """Render cited sources cleanly inside expandable containers."""
    if not sources:
        return

    st.caption(f"Cited Sources ({len(sources)})")
    for idx, src in enumerate(sources):
        source_id = src.get("source_id") or f"S{idx + 1}"
        title = src.get("document_title") or src.get("filename") or "Document"
        version_number = src.get("version_number")
        period = src.get("period")

        header_parts = [f"[{source_id}] {title}"]
        if version_number is not None:
            header_parts.append(f"Version {version_number}")
        if period:
            header_parts.append(f"Period: {period}")

        with st.expander(" — ".join(header_parts), expanded=False):
            meta_col1, meta_col2 = st.columns(2)
            with meta_col1:
                st.write(f"**File:** {src.get('filename', 'Unknown')}")
                if version_number is not None:
                    st.write(f"**Version:** {version_number}")
                st.write(f"**Location:** {format_source_location_label(src)}")
            with meta_col2:
                if src.get("effective_from"):
                    st.write(f"**Effective from:** {src['effective_from']}")
                if src.get("reference_date"):
                    st.write(f"**Reference date:** {src['reference_date']}")
                if period:
                    st.write(f"**Period:** {period}")

            excerpt = (src.get("excerpt") or "").strip()
            if excerpt:
                st.caption("Supporting excerpt:")
                st.text(excerpt)
