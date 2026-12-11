# Project Handoff — Dynamic Knowledge Retrieval System (RAG)

**Phase Status:** **Phase 5: Implemented — Ready for User Verification** *(Phases 0–4 complete; Phase 5 awaiting independent user verification)*

---

## 1. Project Objective

Build a modular, interview-ready Retrieval-Augmented Generation (RAG) system with a FastAPI backend and Streamlit frontend that prevents outdated documents from interfering with current retrieval while preserving historical versions and supporting current, historical, and comparative Q&A with version-aware citations.

## 2. Development Roadmap

- **Phase 0:** Project setup and environment configuration — **Complete**
- **Phase 1:** Document ingestion and chunking — **Complete**
- **Phase 2:** Embeddings, ChromaDB and basic RAG — **Complete**
- **Phase 3:** Document version management and change detection — **Complete**
- **Phase 4:** Version-aware RAG, historical retrieval and citations — **Complete**
- **Phase 5:** Streamlit frontend — **Implemented — Ready for User Verification**
- **Phase 6:** Testing, evaluation, documentation and final review — Pending

## 3. Completed Phase 5 Functionality

- **Frontend Theme & Config (`.streamlit/config.toml`, `.env.example`):** Native light theme (`primaryColor = "#1D4ED8"`, neutral surfaces, dark text) and non-sensitive frontend configuration (`BACKEND_API_URL`, `API_TIMEOUT_SECONDS`, `HEALTH_TIMEOUT_SECONDS`).
- **Centralised API Client (`frontend/api_client.py`):** Wraps all FastAPI endpoints (`/health`, `/documents`, `/documents/upload`, `/documents/{id}`, `/documents/{id}/versions`, `/documents/{id}/current`, `/documents/{id}/index`, `/documents/{id}/versions/{vid}/index`, `/documents/{id}/monitor`, `/sync/refresh`, `/sync/status`, `/query/ask`, `/query/search`), translates HTTP/connection/timeout/JSON failures into safe `BackendAPIError`s, avoids auto-retrying uploads after timeout, and never reads or exposes `GEMINI_API_KEY`.
- **Application Entrypoint (`frontend/app.py`):** Sidebar navigation between `Knowledge Assistant` (default) and `Document Management`, live backend status badge with retry button, brief caching of healthy checks only, and document list cache invalidation on mutations.
- **Knowledge Assistant (`frontend/views/knowledge_assistant.py`, `frontend/components/citations.py`):**
  - Query mode controls (`Automatic`, `Current`, `Historical` with 1 date input, `Comparison` with 2 distinct date inputs).
  - Document filter multiselect (with short-ID disambiguation for identical titles), `Top-K` slider (`1`–`20`), and Clear Conversation button.
  - Persistent display-only chat history (`st.session_state`), empty-KB navigation prompt, prominent `st.warning` freshness alerts, distinct status rendering (`answered`, `insufficient_context`, `clarification_required`, `conflicting_information`, `unverified_answer`), and safe expandable source citation cards (`st.text` for untrusted excerpts).
- **Document Management (`frontend/views/document_management.py`):**
  - Knowledge base metrics calculated strictly from backend responses.
  - Tabbed UI for Documents & Version History (`Current`, `Historical`, `Future-Effective (Scheduled)`, `Pending`, `Failed`), Retry Indexing & Publish buttons, Batch New Document Uploads, New Version Uploads for existing logical documents, Monitored File Registration (`data/monitored/`), and Manual Synchronisation.

## 4. Backend Modifications

None required. The existing Phase 0–4 FastAPI endpoints already exposed every metadata field, applicability flag, warning, retry hook, sync endpoint, and query mode needed by the frontend.

## 5. Files Created and Modified in Phase 5

- **Created:**
  - `.streamlit/config.toml`
  - `frontend/__init__.py`
  - `frontend/api_client.py`
  - `frontend/app.py`
  - `frontend/components/__init__.py`
  - `frontend/components/citations.py`
  - `frontend/views/__init__.py`
  - `frontend/views/knowledge_assistant.py`
  - `frontend/views/document_management.py`
  - `tests/test_frontend_api_client.py`
  - `tests/test_frontend.py`
- **Modified:**
  - `requirements.txt` (added `streamlit==1.68.0`, `requests==2.34.2`)
  - `.env.example` (added `BACKEND_API_URL`, `API_TIMEOUT_SECONDS`, `HEALTH_TIMEOUT_SECONDS`)
  - `README.md`
  - `docs/ARCHITECTURE.md`
  - `docs/PROJECT_HANDOFF.md`

## 6. Dependencies Introduced

- `streamlit==1.68.0`
- `requests==2.34.2`
- `.\.venv\Scripts\python.exe -m pip check` -> `No broken requirements found.`

## 7. Actual Verification Results

- **Automated tests (`.\.venv\Scripts\python.exe -m pytest -v`):**
  - Phase 5 API client unit tests (`tests/test_frontend_api_client.py`) and Streamlit `AppTest` UI tests (`tests/test_frontend.py`) + all Phase 0–4 backend tests verified passing after final edit (`121 passed, 0 failed, 1 skipped` optional `test_embedding_smoke.py`).
- **Live end-to-end verification (live `Uvicorn` + live `Streamlit` HTTP servers + real `all-MiniLM-L6-v2` + ChromaDB + `gemini-3.5-flash-lite` on `2026-12-11`):**
  - Verified batch upload + v2/v3 version uploads (`published`, v3 `is_currently_applicable=True`).
  - Verified live Streamlit `AppTest` over TCP HTTP against Uvicorn:
    - Current (`24` leaves, V3 `2026-01-01`), Auto 2025 (`21` leaves, V2 `2025-01-01`), Insufficient info (`insufficient_context`), Explicit Historical `2024-06-15` (`18` leaves, V1 `2024-01-01`), and Comparison `2024-06-15 vs 2026-06-15` (`18 [S1]` to `24 [S2]`).
    - Verified monitored file registration (`change_detected`), manual `POST /sync/refresh` (`updated=1`), Document Management navigation, and graceful backend-offline error display + disabled `chat_input`.

## 8. Known Limitations

- Visual interactive browser screenshots of the running Streamlit web page in Chrome/Edge were not captured in this session (verification covered headless `streamlit run` HTTP health + Streamlit `AppTest` against live Uvicorn).
- Conversation history is frontend display-only (`st.session_state`); no multi-turn conversation memory is sent to the backend.
- The application cannot detect external document changes outside uploaded documents and registered files inside `data/monitored/`.
- Single-user local deployment without authentication.

## 9. Pending Phase 6 Tasks

1. Formal RAG evaluation comparing basic RAG vs. version-aware RAG, documentation review, and final portfolio polish.
