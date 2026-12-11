# Dynamic Knowledge Retrieval System (RAG)

A modular, version-aware Retrieval-Augmented Generation (RAG) system built with FastAPI, Streamlit, Google Gemini, LangChain, ChromaDB, Sentence Transformers, and SQLite. It allows users to upload and monitor multi-format documents, track document revisions over time, ask current, historical, or comparative natural-language questions, and receive grounded answers with version-aware citations.

> **Project Status:** **Phase 6: Implemented — Ready for Final User Verification** (Phases 0–6 implemented, evaluated against live Gemini & ChromaDB, and documented).

---

## Problem Statement

Traditional RAG systems retrieve chunks purely by semantic similarity. When multiple revisions of a policy exist (for example, Employee Leave Policy 2024 with 18 days, 2025 with 21 days, and 2026 with 24 days), outdated or future-effective versions often share identical vocabulary with current questions and rank inside Top-K results—causing the LLM to cite or blend superseded facts.

## Proposed Solution

**Dynamic Knowledge Retrieval System (RAG)** treats SQLite as the single source of truth for document version eligibility and enforces **pre-retrieval metadata filtering**:

1. **Logical Documents & Revisions:** Each logical document maintains sequential, immutable versions (`version_number`, unique `version_id`, raw file snapshot, processed JSON chunks, SHA-256 hash, and ISO `effective_from` date).
2. **Temporal Query Resolution:** A deterministic Python parser (`re` + `datetime`) classifies queries into `current`, `historical`, or `comparison` mode without an extra LLM.
3. **Pre-Retrieval Filtering:** SQLite selects eligible published & indexed `version_id`s for the requested reference date/period (`MAX(effective_from) <= target_date`) and applies `{"version_id": {"$in": ...}}` inside ChromaDB *before* cosine similarity search runs.
4. **Safe Publication & Freshness Warnings:** Versions are marked `published` only after extraction, embedding, and ChromaDB vector verification succeed; failed updates or unsynchronised monitored files trigger deterministic warnings without overwriting usable history.

---

## Key Features

- **Multi-format document ingestion:** PyMuPDF (`.pdf`), `python-docx` (`.docx`), and UTF-8 text (`.txt`) extraction with token-aware recursive chunking (`220` tokens, `40` overlap for `all-MiniLM-L6-v2`).
- **Local embeddings & persistent vectors:** CPU-based Sentence Transformers (`all-MiniLM-L6-v2`, 384 dimensions) stored in ChromaDB (`PersistentClient`, cosine distance).
- **Document version management:** Explicit version linkage, effective-date applicability selection, future-effective scheduling, and historical snapshot retention.
- **SHA-256 change detection:** Skips duplicate/unchanged content (even across renames) while allowing historical content reuse (`A -> B -> A`) under new effective dates.
- **Current, historical, and comparison Q&A:** Supports automatic date/year parsing, explicit `as_of_date`, two-period independent retrieval comparisons, and temporal clarification prompts.
- **Version-aware citations & freshness warnings:** Validates `[S1]`/`[S2]` tags against context and SQLite-eligible versions, displaying real page/line/paragraph locations and staleness warnings.
- **Manual monitored-file synchronisation:** Tracks registered files inside `data/monitored/` with path-traversal/symlink guards, startup checks, and manual `POST /sync/refresh`.
- **Streamlit web interface:** Two-page desktop-friendly UI (`Knowledge Assistant` and `Document Management`) communicating over HTTP REST.

---

## Technology Stack

| Layer | Technology | Role |
|---|---|---|
| Language | Python 3.11 (`3.11.9`) | Core runtime |
| Backend API | FastAPI + Uvicorn + Pydantic Settings | REST APIs, configuration, lifespan checks |
| Frontend UI | Streamlit (`1.68.0`) + `requests` (`2.34.2`) | Interactive web interface |
| LLM & Prompting | Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai` | Grounded answer generation |
| Ingestion & Chunking | PyMuPDF, `python-docx`, `langchain-text-splitters`, `tokenizers` | Text extraction and token-budget chunking |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) | Local CPU embeddings (384-dim) |
| Vector Store | ChromaDB (`PersistentClient`) | Persistent cosine similarity search + `where` filters |
| Metadata Store | SQLite (`sqlite3`, no ORM) | Document identity, effective dates, sync logs |
| Change Detection | Python `hashlib` (SHA-256) | Byte-level duplicate and change detection |
| Evaluation & Testing | Pytest, HTTPX, Streamlit `AppTest`, Python `csv`/`json`/`statistics` | Automated regression suite and RAG evaluation |

---

## System Architecture

```mermaid
flowchart LR
    UI["Streamlit Frontend (frontend/)"] -->|"HTTP REST (api_client.py)"| API["FastAPI Backend (backend/app/)"]
    API -->|"Version & Sync Metadata"| SQL[("SQLite (metadata.db)")]
    API -->|"Ingestion & Chunking"| ING["PyMuPDF / python-docx / Token Splitter"]
    ING -->|"Processed Chunks JSON"| PROC[("data/processed/")]
    API -->|"Local CPU Embeddings"| EMB["Sentence Transformers (all-MiniLM-L6-v2)"]
    EMB -->|"Filtered Vector Search ($in version_id)"| CHR[("ChromaDB (data/chroma/)")]
    API -->|"Grounded Prompt + Context"| GEM["Google Gemini (gemini-3.5-flash-lite)"]
```

### Version-Aware RAG Workflow

1. **Interpret Query:** `temporal.py` detects explicit ISO dates, temporal years, comparison pairs, or ambiguous phrases (`clarification_required`).
2. **Select Eligible Versions (SQLite):** `database.py` / `temporal.py` returns published & indexed `version_id`s applicable to the target date/year (`effective_from <= target_date`), excluding superseded, failed, pending, and future-effective versions.
3. **Pre-Filtered Search (ChromaDB):** If eligible versions exist, `retriever.py` embeds the question and filters ChromaDB *before* cosine ranking; comparison queries search Period A and Period B independently.
4. **Grounded Generation & Validation:** `rag_pipeline.py` builds labelled context blocks (`[S1]`, `PERIOD A` / `PERIOD B`), invokes Gemini (`temperature=0.1`), validates cited IDs and period eligibility via `citations.py` (with at most 1 bounded retry), and attaches deterministic SQLite freshness warnings.

### Traditional RAG vs. Version-Aware RAG

- **Traditional RAG** searches all published & indexed chunks together and relies on semantic similarity plus the LLM reading dates in text—meaning superseded and future-effective chunks regularly occupy Top-K slots.
- **Version-Aware RAG** eliminates ineligible versions deterministically in SQLite *before* similarity search runs, ensuring Top-K contains only valid evidence for the requested point in time.

---

## Measured Evaluation Results

Evaluated on an isolated synthetic benchmark (`evaluation/dataset/`: **4** logical documents, **12** multi-format versions across TXT/DOCX/PDF including a scheduled `2027-02-01` future policy and a multi-update `2025` document, **16** indexed chunks, **30** questions, fixed reference date `2026-12-11`, `TOP_K=5`, `all-MiniLM-L6-v2`, `gemini-3.5-flash-lite`). Recorded results live in [EVALUATION_REPORT.md](file:///D:/Dynamic%20Knowledge%20Retrieval%20System%20(RAG)/evaluation/results/EVALUATION_REPORT.md) and [summary.json](file:///D:/Dynamic%20Knowledge%20Retrieval%20System%20(RAG)/evaluation/results/summary.json).

| Metric | Traditional Baseline | Version-Aware RAG | Notes |
|---|---|---|---|
| **Evidence Recall@5** | 1.0000 (n=24) | 0.9583 (n=24) | Q013 missed in VA (multi-doc 2025 ambiguity check) |
| **Metadata Version Selection Accuracy** | N/A | 96.4% (27/28) | Deterministic SQLite/temporal routing |
| **Stale / Ineligible Retrieval Rate** | **100.0% (28/28)** | **0.0% (0/28)** | Superseded/future chunks completely blocked |
| **Future-Effective Leakage Rate** | 71.4% (20/28) | **0.0% (0/28)** | Scheduled `2027-02-01` policy blocked |
| **Answer Accuracy (Answerable, n=24)** | 95.8% (23/24) | 95.8% (23/24) | Baseline failed Q022; VA flagged Q013 for date |
| **Stale Answer Rate (n=24)** | 0.0% (0/24) | 0.0% (0/24) | Baseline received version/date headers in small corpus |
| **Temporal Clarification Accuracy (n=2)** | 0.0% (0/2) | **100.0% (2/2)** | Q027 (multi-2025) & Q028 (vague phrase) |
| **Citation Version Validity** | 95.8% (23/24) | **100.0% (23/23)** | All cited VA versions match target period |
| **Citation Evidence Support** | 100.0% (23/23) | **100.0% (23/23)** | Cited chunk contains supporting passage |
| **Abstention Accuracy (Unsupported, n=4)** | 100.0% (4/4) | 100.0% (4/4) | VA skips Gemini on empty historical periods |
| **Version Selection Latency** | N/A | mean `3.57 ms` (median `2.69 ms`) | Negligible overhead |
| **Retrieval Latency** | mean `76.89 ms` | mean `75.60 ms` | Comparable speed |
| **Total End-to-End Latency** | mean `3952.96 ms` (median `2579.31 ms`) | mean `3790.57 ms` (median `2158.39 ms`) | Dominated by LLM API time |

*Honest observation:* On this compact 16-chunk corpus where `TOP_K=5` fit multiple versions alongside explicit `Version` / `Effective from` prompt headers, the baseline LLM successfully disambiguated most single-document questions (`95.8%`), whereas version-aware RAG eliminated `100%` of stale/future retrieval (`28/28 -> 0/28`), enforced `100%` clarification on ambiguous temporal queries (`2/2`), and handled explicit API comparison dates (`Q022`) cleanly. Conversely, `Q013` demonstrated a real trade-off: without a `document_ids` filter, a mid-year revision in `remote_work_policy` (`2025`) caused conservative year-level clarification on an unrelated `2025` leave question.

---

## Screenshots

- Live browser screenshots of Chrome/Edge are not bundled inside `docs/screenshots/`; interactive UI rendering, sidebar health states, conditional date inputs, citation expanders, and Document Management workflows were verified via Streamlit `AppTest` and live headless `streamlit run` against Uvicorn.

---

## Installation & Setup (Windows PowerShell)

```powershell
Set-Location "D:\Dynamic Knowledge Retrieval System (RAG)"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
Copy-Item .env.example .env
```

Edit `.env` and add your Google Gemini API key (`GEMINI_API_KEY=...`). Verify live Gemini access with:
```powershell
.\.venv\Scripts\python.exe scripts\verify_gemini.py
```

---

## Running the Application

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`, Swagger at `/docs`):**
```powershell
Set-Location "D:\Dynamic Knowledge Retrieval System (RAG)"
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Streamlit Frontend (`http://localhost:8501`):**
```powershell
Set-Location "D:\Dynamic Knowledge Retrieval System (RAG)"
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

**(Optional) Seed Demo Data (2024/2025/2026 Leave Policies):**
```powershell
.\.venv\Scripts\python.exe scripts\seed_demo_data.py --confirm
```
*(Or pass `--demo-dir <path>` to test without modifying `data/`. Safe to re-run without creating duplicates.)*

---

## Running Tests & Evaluation

**Run Complete Automated Test Suite:**
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

**Run Retrieval-Only Evaluation (Offline, No Gemini Key Required):**
```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode retrieval
```

**Run Full Live Evaluation (Retrieval + Gemini Generation):**
```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode full --delay 4.5
```
*(Use `--limit 5` for quick smoke checks or `--resume` to continue after rate limits. Outputs save to `evaluation/results/`.)*

---

## Project Structure

```text
dynamic-knowledge-retrieval/
├── .streamlit/config.toml        # Restrained light UI theme
├── backend/app/
│   ├── main.py                   # FastAPI entrypoint & lifespan hooks
│   ├── config.py                 # Centralised Pydantic environment settings
│   ├── database.py               # SQLite schema, migrations & version queries
│   ├── api/                      # documents.py, query.py, sync.py
│   ├── ingestion/                # extractors.py, preprocessing.py, chunking.py, pipeline.py
│   ├── retrieval/                # embeddings.py, vector_store.py, retriever.py, temporal.py, citations.py, rag_pipeline.py
│   ├── schemas/                  # documents.py, versions.py, query.py
│   └── services/                 # llm.py, version_manager.py, file_sync.py
├── frontend/
│   ├── app.py                    # Streamlit entrypoint & sidebar navigation
│   ├── api_client.py             # Centralised HTTP REST client
│   ├── components/citations.py   # Expandable citation display
│   └── views/                    # knowledge_assistant.py, document_management.py
├── evaluation/
│   ├── dataset/                  # manifest.json, questions.json, 12 synthetic documents/
│   ├── results/                  # retrieval_results.csv, answer_results.csv, summary.json, EVALUATION_REPORT.md
│   ├── baseline.py               # Traditional RAG baseline (no effective-date filter)
│   ├── metrics.py                # Recall@K, stale rates, factuality, citations, latency
│   └── run_evaluation.py         # Isolated evaluation CLI runner
├── scripts/                      # verify_gemini.py, seed_demo_data.py
├── docs/                         # ARCHITECTURE.md, DEMO_GUIDE.md, PROJECT_HANDOFF.md
├── tests/                        # Unit, integration, AppTest, baseline & evaluation tests
├── .env.example
├── .gitignore
├── pytest.ini
├── README.md
└── requirements.txt
```

---

## Known Limitations

- Cannot detect external policy changes unless updated documents are uploaded or registered local files inside `data/monitored/` are synced.
- Monitored file sync runs at backend startup and via manual `POST /sync/refresh`, not continuously.
- Regex-based temporal interpretation covers common years, ISO dates, and comparisons, not arbitrary natural-language phrasing (`"Q2 last year"`).
- When `document_ids` is omitted on a year-only question (such as `2025`), a mid-year revision in any document triggers conservative date clarification (`Q013` finding).
- Semantic similarity search may miss evidence under unfavorable query wording or tight `TOP_K` / `DISTANCE_THRESHOLD` settings.
- Citation validation verifies source identity and version eligibility rather than complete semantic truth; Gemini can still make phrasing errors.
- Conflict detection (`conflicting_information`) is best-effort and requires conflicting chunks to both enter Top-K context.
- Single-user local deployment without authentication or multi-turn conversation memory (follow-up questions must be self-contained).
