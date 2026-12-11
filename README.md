# Dynamic Knowledge Retrieval System (RAG)

A modular Retrieval-Augmented Generation (RAG) application built with FastAPI, Streamlit, LangChain, Google Gemini, ChromaDB, Sentence Transformers, and SQLite.

> **Current Status:** **Phase 5 Implemented — Ready for User Verification** — Complete Streamlit frontend (`Knowledge Assistant` and `Document Management`) communicating over HTTP REST with the version-aware FastAPI backend. Phase 6 (formal evaluation & final review) remains planned.

---

## Project Objective

Build a document question-answering system where users can upload and monitor documents, inspect version history, ask current, historical, or comparative natural-language questions, and receive grounded answers with version-aware citations while preventing outdated versions from polluting current retrieval.

## Main Differentiating Feature (Version-Aware RAG)

- **Logical Document & Version Management:** A single logical document (`document_id`) tracks sequential versions (`version_number`, `version_id`, `effective_from` ISO date `YYYY-MM-DD`, separate `processing_status`, `index_status`, and `publication_status`).
- **SHA-256 Change Detection & Safe Publication:** Detects unchanged bytes (even when renamed), permits historical content reactivation (`A -> B -> A`), and verifies ChromaDB vectors before SQLite marks `publication_status='published'`.
- **Pre-Retrieval Metadata Filtering:** SQLite selects eligible published `version_id`s for the requested reference date/period *before* ChromaDB similarity search runs. Highest semantic similarity never overrides version eligibility.
- **Streamlit Web UI:** Two-page interface (`Knowledge Assistant` and `Document Management`) communicating strictly over HTTP REST via `frontend/api_client.py` without duplicating backend logic or handling Gemini keys.

---

## Finalised Technology Stack

| Component | Technology | Current Status |
|---|---|---|
| Language | Python 3.11 (`3.11.9`) | Active |
| Backend API | FastAPI + Uvicorn + `python-multipart` | Active |
| Frontend UI | Streamlit (`1.68.0`) + `requests` (`2.34.2`) | Active |
| Configuration | Pydantic Settings + `python-dotenv` | Active |
| LLM Integration | Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai` | Active |
| Document Parsing | PyMuPDF (`pymupdf`), `python-docx` | Active |
| Text Chunking | `langchain-text-splitters` + `tokenizers` (`all-MiniLM-L6-v2`) | Active |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`, CPU, 384-dim) | Active |
| Vector Store | ChromaDB (`PersistentClient`, cosine distance) | Active |
| Metadata & Versions | SQLite (`sqlite3`, no ORM) | Active (`documents`, `document_versions`, `sync_logs`) |
| Temporal Logic | Python `re` and `datetime` | Active |
| Testing | Pytest + HTTPX + Streamlit `AppTest` | Active (121 unit/integration + 1 optional smoke) |

---

## Development Roadmap

- **Phase 0:** Project setup and environment configuration *(Complete)*
- **Phase 1:** Document ingestion and chunking *(Complete)*
- **Phase 2:** Embeddings, ChromaDB and basic RAG *(Complete)*
- **Phase 3:** Document version management and change detection *(Complete)*
- **Phase 4:** Version-aware RAG, historical retrieval and citations *(Complete)*
- **Phase 5:** Streamlit frontend *(Implemented — Ready for User Verification)*
- **Phase 6:** Testing, evaluation, documentation and final review *(Planned)*

---

## Running the Application (Windows PowerShell)

### 1. Environment & Dependency Setup

```powershell
Set-Location "D:\Dynamic Knowledge Retrieval System (RAG)"
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

Ensure `.env` exists (copy `.env.example` if needed) and set `GEMINI_API_KEY` for the backend. The Streamlit frontend reads `BACKEND_API_URL` (default `http://127.0.0.1:8000`) and timeouts without requiring `GEMINI_API_KEY`.

### 2. Start Terminal 1 — FastAPI Backend

```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

### 3. Start Terminal 2 — Streamlit Frontend

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

Local URLs:
- **Streamlit Frontend:** `http://localhost:8501`
- **FastAPI Backend:** `http://127.0.0.1:8000`
- **Swagger API Docs:** `http://127.0.0.1:8000/docs`

---

## Streamlit Frontend Workflows

### Knowledge Assistant (Default Page)
- **Sidebar Controls:**
  - **Backend Status:** Live check against `GET /health` with manual **Retry Connection** button.
  - **Query Mode:** `Automatic` (default), `Current`, `Historical` (shows 1 Reference Date picker), and `Comparison` (shows First Date & Second Date pickers).
  - **Document Filter & Retrieval Settings:** Optional logical document multiselect and `Top-K Chunks` slider (`1`–`20`, default `5`).
  - **Clear Conversation:** Resets displayed frontend chat history.
- **Conversation & Citations:**
  - Each question is sent as an independent RAG request to `POST /query/ask` (no conversation memory; follow-ups should be self-contained).
  - Displays grounded answers, period/latency metadata, prominent `st.warning` freshness warnings, status banners (`insufficient_context`, `clarification_required`, `conflicting_information`, `unverified_answer`), and expandable cited-source cards (`[S1]`, document title, filename, version, effective date, location, and excerpt).

### Document Management
- **Knowledge Base Summary:** Metrics for Logical Documents, Total Stored Versions, Latest-View Indexed Chunks, and Pending/Failed Latest versions.
- **Documents & Versions:** Table of registered documents, selector to inspect current applicable version and full version history (`Current`, `Historical`, `Future-Effective (Scheduled)`, `Pending`, `Failed`), and **Retry Indexing & Publish** controls on eligible incomplete versions.
- **Upload Documents:** Batch upload for `.pdf`, `.txt`, and `.docx` files with optional batch `effective_from` date (backend defaults omitted dates to today's local date as inferred).
- **Upload New Version:** Select an existing logical document, attach a revised file, supply the required `effective_from` date, and publish safely without overwriting older versions.
- **Monitored Files & Sync:** Register relative paths located inside the backend's `data/monitored/` folder, inspect latest sync status (`GET /sync/status`), and trigger manual synchronisation (`POST /sync/refresh`) with optional effective date.

---

## Automated Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Known Limitations

- The system cannot detect external policy changes outside uploaded documents and registered files inside `data/monitored/`.
- Manual synchronisation checks registered files on demand or at backend startup, not continuously.
- Rule-based temporal interpretation does not handle every possible natural-language date phrasing.
- Semantic search may miss relevant chunks depending on query phrasing or `TOP_K` / `DISTANCE_THRESHOLD`.
- Gemini can still produce unsupported phrasing; citation validation checks source identity and version eligibility rather than semantic truth.
- Retrieved document excerpts are sent by the backend to Google Gemini during answer generation (use synthetic/non-sensitive documents for demonstrations).
- Frontend chat history is display-only (in `st.session_state`); no cross-turn conversation memory is implemented.
- Single-user local deployment without authentication or multi-user access control.
