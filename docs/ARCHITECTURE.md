# Architecture Overview

## 1. Purpose

**Dynamic Knowledge Retrieval System (RAG)** is a modular Retrieval-Augmented Generation application designed to answer natural language questions over uploaded and monitored documents while preventing outdated document versions from interfering with current retrieval and preserving historical knowledge.

> **Current Phase:** Phase 5 (Streamlit Frontend Development). The Streamlit presentation layer communicates strictly over HTTP REST with the Phase 0–4 FastAPI backend. Formal evaluation and final review (Phase 6) remain planned.

---

## 2. Frontend–Backend Separation

```text
Streamlit Frontend (frontend/)
   ├── app.py                     (navigation, sidebar health & page routing)
   ├── api_client.py              (centralised requests.Session REST client)
   ├── views/knowledge_assistant.py
   ├── views/document_management.py
   └── components/citations.py
        │
        │ HTTP REST JSON / multipart/form-data
        ▼
FastAPI Backend (backend/app/)
   ├── SQLite (documents, document_versions, sync_logs)
   ├── ChromaDB (PersistentClient vectors & version metadata)
   ├── Sentence Transformers (all-MiniLM-L6-v2 CPU embeddings)
   ├── Google Gemini (gemini-3.5-flash-lite answer generation)
   └── Local snapshots (data/uploads/, data/processed/, data/monitored/)
```

- **Strict Boundary:** The Streamlit frontend never touches SQLite, ChromaDB, local filesystem storage, `SentenceTransformer`, or Gemini directly, and never reads or exposes `GEMINI_API_KEY`.
- **Single Source of Truth:** All temporal query interpretation, effective-date applicability selection, SHA-256 change detection, vector indexing, citation validation, and freshness warning generation remain in the FastAPI backend.

---

## 3. Centralised API Client (`frontend/api_client.py`)

- Reads non-sensitive runtime settings from `.env` / environment (`BACKEND_API_URL`, `API_TIMEOUT_SECONDS`, `HEALTH_TIMEOUT_SECONDS`, `TOP_K`, `MAX_TOP_K`, `MAX_FILE_SIZE_MB`, `MAX_FILES_PER_UPLOAD`).
- Uses short timeouts (`HEALTH_TIMEOUT_SECONDS = 5s`) for `/health` and longer timeouts (`API_TIMEOUT_SECONDS = 180s`) for uploads, version publication, manual sync, and Gemini Q&A.
- Converts `ConnectionError`, `Timeout`, malformed JSON, `4xx` validation errors, and `5xx` server errors into safe `BackendAPIError` messages without surfacing Python tracebacks.
- **No automatic upload retries:** Mutating uploads (`POST /documents/upload` and `POST /documents/{id}/versions`) never auto-retry after a timeout; instead, the UI instructs the user to refresh document status first.

---

## 4. Streamlit Page Structure & Session State (`frontend/`)

- **Theme (`.streamlit/config.toml`):** Native light theme with restrained neutral background (`#FFFFFF` / `#F8FAFC`), dark text (`#0F172A`), and blue primary accent (`#1D4ED8`).
- **Backend Health Indicator:** Sidebar checks `GET /health`, caching only `"online"` responses for 10 seconds and never permanently caching failures. Offline/unhealthy states disable chat input and show clear backend startup instructions.
- **Navigation & Session State (`frontend/app.py`):**
  - Stable `active_page` radio (`"Knowledge Assistant"`, `"Document Management"`).
  - `chat_messages` preserves conversation exchanges, original citations, reference dates, warnings, and latencies across page switches and reruns without resending prior turns to Gemini or mutating historical answers when new versions arrive.
  - `_cached_documents` caches document summaries briefly during a session and is invalidated explicitly after uploads, version updates, retries, monitored registrations, and manual syncs.

---

## 5. Citation, Status, Error & Warning Presentation

- **Citations (`frontend/components/citations.py`):** Renders each cited source inside an expandable container showing `source_id`, `document_title`, `filename`, `version_number`, `effective_from`, `reference_date`, `period`, real backend location (`Page` / `Lines` / `Paragraphs`), and untrusted excerpt text rendered safely via `st.text` (no `unsafe_allow_html=True`).
- **Response Statuses (`frontend/views/knowledge_assistant.py`):** Explicitly distinguishes `answered`, `insufficient_context`, `clarification_required`, `conflicting_information`, `unverified_answer`, and backend HTTP/connection errors.
- **Freshness Warnings:** Displayed prominently with `st.warning` directly above answers and inside selected document details—never hidden inside collapsed citation expanders or invented client-side.

---

## 6. Known Architectural Limitations

- Cannot detect policy changes outside uploaded documents and registered files inside `data/monitored/`.
- Registered local files are checked at backend startup and via manual `POST /sync/refresh`, not continuously.
- Rule-based temporal interpretation does not handle every natural-language date expression.
- Vector similarity search may miss relevant chunks under poor phrasing or tight `TOP_K` / `DISTANCE_THRESHOLD`.
- Gemini can still produce unsupported phrasing; citation validation checks source identity and version eligibility rather than semantic truth.
- Conflict detection is best-effort and requires conflicting chunks to both be retrieved.
- Frontend conversation history is display-only (no multi-turn conversational memory).
