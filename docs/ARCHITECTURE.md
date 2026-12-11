# Architecture Overview

## 1. System Purpose & High-Level Design

**Dynamic Knowledge Retrieval System (RAG)** prevents superseded or future-effective documents from polluting current answers while keeping historical snapshots queryable over time.

```mermaid
flowchart TB
    subgraph Frontend["Streamlit Frontend (frontend/)"]
        APP["app.py (Navigation & /health)"]
        KA["knowledge_assistant.py"]
        DM["document_management.py"]
        CIT["citations.py"]
        CLI["api_client.py (requests.Session)"]
        APP --> KA & DM
        KA --> CIT
        KA & DM & APP --> CLI
    end

    subgraph Backend["FastAPI Backend (backend/app/)"]
        API["REST Routers: /documents, /query, /sync, /health"]
        ING["Ingestion: extractors -> preprocessing -> chunking -> SHA-256"]
        VM["Version Manager & File Sync"]
        RET["Temporal Parser -> SQLite Filter -> Pre-filtered Chroma Search -> RAG Pipeline"]
        LLM["Gemini Integration (langchain-google-genai)"]
        API --> ING & VM & RET
        RET --> LLM
    end

    subgraph Storage["Local Persistence"]
        SQL[("SQLite (metadata.db)")]
        CHR[("ChromaDB (data/chroma/)")]
        FS[("data/uploads/, data/processed/, data/monitored/")]
    end

    CLI -->|"HTTP JSON / Multipart"| API
    ING & VM & RET --> SQL
    ING & VM --> FS
    RET & VM --> CHR
```

---

## 2. Backend Modules (`backend/app/`)

- **`config.py`:** Pydantic `Settings` loading `.env`, resolving paths relative to `PROJECT_ROOT`, enforcing chunk budgets (`<= 254` tokens for `all-MiniLM-L6-v2` within 256 max sequence length), and keeping `GEMINI_API_KEY` masked via `SecretStr`.
- **`main.py`:** FastAPI application with `lifespan` startup creating `data/` directories, migrating SQLite idempotently, reconciling legacy Phase 2 publications, and running startup monitored-file hash checks (`check_monitored_files_startup`).
- **`database.py`:** Pure `sqlite3` connection context manager (`PRAGMA foreign_keys = ON`, parameterized SQL) managing three tables:
  - `documents`: `document_id` (PK), `title`, `created_at`, `updated_at`, `monitored_file_path` (unique partial index).
  - `document_versions`: `version_id` (PK), `document_id` (FK), `version_number` (unique per doc), `original_filename`, `file_type`, `file_size`, `content_hash`, `stored_file_path`, `processed_file_path`, `uploaded_at`, `effective_from`, `effective_date_inferred`, `published_at`, `processing_status`, `index_status`, `publication_status`, `update_source`, `chunk_count`, `indexed_chunk_count`, `indexed_at`, `error_message`, `indexing_error`, plus partial unique index `idx_unique_published_effective_date` preventing two published versions of one document from sharing an `effective_from` date.
  - `sync_logs`: `sync_id` (PK), `document_id` (FK), `registered_file`, `checked_at`, `sync_status`, `detected_hash`, `created_version_id`, `error_message`.

---

## 3. Document Ingestion, Hashing, Embeddings & Safe Publication

1. **Extraction (`ingestion/extractors.py`):** Validates filename safety, file size bounds while streaming bytes, and real content using PyMuPDF (`.pdf`, 1-based page numbers, encrypted/image-only detection), UTF-8/BOM text (`.txt`, 1-based line ranges), and `python-docx` (`.docx`, document-order paragraphs and tables without fabricated page numbers).
2. **Preprocessing & Chunking (`preprocessing.py`, `chunking.py`):** Normalizes whitespace/nulls while keeping dates/numbers/casing intact, then splits via LangChain `RecursiveCharacterTextSplitter` sized with the `all-MiniLM-L6-v2` WordPiece tokenizer (`CHUNK_SIZE=220`, `CHUNK_OVERLAP=40`). Deterministic IDs follow `<version_id>-<chunk_index:04d>`.
3. **SHA-256 Change Detection (`pipeline.py`, `version_manager.py`):** Byte-level SHA-256 prevents duplicate initial uploads and skips unchanged updates/syncs even across filenames, while scoping version uniqueness per document so legitimate content reactivation (`A -> B -> A`) works under a new `effective_from`.
4. **Embeddings & Vector Store (`embeddings.py`, `vector_store.py`):** Lazily loads `all-MiniLM-L6-v2` on CPU (384-dim normalized vectors), rejects oversized chunks without silent truncation, and stores vectors in ChromaDB (`PersistentClient`, cosine space) with scalar metadata (`document_id`, `version_id`, `version_number`, `original_filename`, `source_location`, informational `effective_from`, and physical locations). Collection metadata enforces embedding model/dimension compatibility.
5. **Safe Publication Order (`version_manager.py`):** Inserts `pending` SQLite row -> extracts & chunks -> atomically writes `data/processed/<version_id>.json` -> embeds & upserts ChromaDB -> verifies `check_chunks_exist()` -> sets `publication_status='published'` in SQLite. Failures preserve earlier published versions and leave failed records retryable via `POST /documents/{id}/versions/{vid}/index`.

---

## 4. Effective-Date Selection & Version-Aware Retrieval

- **Effective-Date Query (`database.py`):** SQLite is the sole source of truth (`effective_from <= target_date AND processing_status='processed' AND index_status='indexed' AND publication_status='published' ORDER BY effective_from DESC, version_number DESC LIMIT 1`). No mutable `is_active` flags are stored in ChromaDB.
- **Temporal Interpretation (`temporal.py`):** Deterministic regex + `date` parsing supports `auto`, `current`, `historical`, and `comparison` modes, ignores non-temporal 4-digit IDs (`employee ID 2024`), rejects impossible calendar dates (`2025-02-30`), flags conflicts between explicit `as_of_date` and question text, and handles year-only ambiguity (1 version -> selected with coverage disclosure; >1 versions -> `clarification_required`; 0 versions -> `insufficient_context`).
- **Pre-Retrieval Filtering (`retriever.py`):** Passes SQLite-resolved `version_id`s directly into ChromaDB's `where` filter (`{"version_id": {"$in": eligible_version_ids}}`). Comparison mode embeds the question once and runs two separate filtered queries (`PERIOD A` and `PERIOD B`).
- **Context, Citations, Conflicts & Freshness (`rag_pipeline.py`, `citations.py`, `llm.py`):**
  - Formats `[S1]` blocks with document title, filename, version, effective date, reference date, and physical location, enforcing `MAX_CONTEXT_CHARS` (splitting fairly in comparison mode).
  - Gemini (`gemini-3.5-flash-lite`, `timeout=30s`, API key masked) answers from untrusted context with bounded 1-shot citation retry and best-effort `conflicting_information` reporting.
  - `citations.py` verifies cited tags exist in supplied context and belong to period-eligible `version_id`s.
  - `collect_freshness_warnings()` surfaces newer applicable failed/pending updates and (when `as_of_date >= today`) `missing`/`change_detected`/`failed` monitored sources.

---

## 5. Frontend Architecture (`frontend/`)

- Strict HTTP-only separation via `frontend/api_client.py` (`BackendAPIClient` + `BackendAPIError`); no direct SQLite, ChromaDB, embedding, or Gemini access and no auto-retry on upload timeouts.
- Sidebar displays live `/health` status (`online`, `unhealthy`, `unavailable`) and page navigation (`Knowledge Assistant` default, `Document Management`).
- `st.session_state["chat_messages"]` stores display-only exchanges preserving original citations, reference dates, warnings, and latencies across reruns without conversation memory; `citations.py` renders untrusted excerpts safely via `st.text`.

---

## 6. Evaluation Architecture (`evaluation/`)

- Isolated temporary workspace (`build_isolated_eval_settings`) guarantees production `data/` cannot be modified.
- Compares **Traditional Baseline (`evaluation/baseline.py`)** (all published & indexed versions searched together without effective-date filtering, equivalent comparison Top-K budget) against the real production `retrieve_version_aware_chunks` / `run_rag_pipeline` over 4 document families, 12 synthetic versions, and 30 questions fixed at `2026-12-11`.
- Computes evidence-mapped `Recall@K`, metadata version selection accuracy, stale/future retrieval rates, context-checked answer accuracy & stale answer rates, citation validity vs. support, abstention/clarification accuracy, and latency distributions (`retrieval_results.csv`, `answer_results.csv`, `summary.json`, `EVALUATION_REPORT.md`).

---

## 7. Known Limitations

- Cannot detect external policy changes outside uploaded documents and registered files inside `data/monitored/`.
- Local monitored files are checked at startup and via manual `POST /sync/refresh`, not continuously.
- Regex temporal interpretation covers standard years, ISO dates, and comparisons rather than arbitrary phrasing.
- Year-only queries without `document_ids` trigger clarification whenever *any* KB document had multiple updates during that year.
- Semantic retrieval can miss relevant passages under poor query phrasing or tight thresholds.
- Citation validation verifies source identity and version eligibility rather than semantic truth; conflict detection is best-effort.
- Frontend chat history is display-only (no cross-turn conversation memory).
