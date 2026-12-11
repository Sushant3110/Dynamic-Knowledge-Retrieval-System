# Project Handoff — Dynamic Knowledge Retrieval System (RAG)

**Final Phase Status:** **Phase 6: Implemented — Ready for Final User Verification** *(All Phases 0–6 implemented, evaluated, and documented)*

---

## 1. Project Objective

Build a modular, interview-ready Retrieval-Augmented Generation (RAG) system (`FastAPI` + `Streamlit` + `Google Gemini` + `LangChain` + `ChromaDB` + `Sentence Transformers` + `SQLite`) that prevents outdated and future-effective document versions from polluting current answers while preserving historical versions and supporting historical and two-period comparison Q&A with version-aware citations.

## 2. Completed Development Roadmap

- **Phase 0:** Project setup and environment configuration — **Complete**
- **Phase 1:** Document ingestion and chunking — **Complete**
- **Phase 2:** Embeddings, ChromaDB and basic RAG — **Complete**
- **Phase 3:** Document version management and change detection — **Complete**
- **Phase 4:** Version-aware RAG, historical retrieval and citations — **Complete**
- **Phase 5:** Streamlit frontend — **Complete**
- **Phase 6:** Testing, evaluation and final documentation — **Implemented — Ready for Final User Verification**

## 3. Audit Fixes & Phase 6 Deliverables

- **Issues Identified & Resolved During Phase 6 Audit:**
  1. `evaluation/metrics.py`: Citation tags such as `[S2]` previously matched numeric stale fact checks (e.g., `"2"` days); stripped `[S1]`/`[S2]` tags and ISO dates before checking numeric facts.
  2. `evaluation/metrics.py` & `run_evaluation.py`: `evaluate_citations` checked the truncated 300-char `CitationSource.excerpt` rather than full cited chunk text, falsely penalizing longer chunks; resolved full `chunk_texts_by_id` for accurate support verification.
  3. `backend/app/retrieval/temporal.py`: Added `"present"` keyword to `_CURRENT_CUE_RE` for paraphrased current queries.
  4. `frontend/views/document_management.py`: Added a clarifying caption under the registered documents table explaining that versions live inside each logical document family.
- **Evaluation Suite (`evaluation/`):**
  - **Dataset (`evaluation/dataset/`):** 4 logical document families (`employee_leave_policy`, `travel_reimbursement_policy`, `it_security_policy`, `remote_work_policy`), 12 synthetic files across `.txt`, `.docx`, and 2-page `.pdf` (16 indexed chunks, fixed reference date `2026-12-11`, including future-effective `2027-02-01` and multi-update `2025`), and 30 questions in `questions.json`.
  - **Baseline (`evaluation/baseline.py`):** Traditional RAG baseline searching all published & indexed versions without effective-date filtering, sharing identical corpus, embeddings, `TOP_K`, context budget, Gemini model, and citation validation.
  - **Metrics & Runner (`evaluation/metrics.py`, `evaluation/run_evaluation.py`):** Supports offline `--mode retrieval`, live `--mode full`, `--limit`, `--delay`, and `--resume` inside strictly isolated temp storage.
  - **Demo Seeder (`scripts/seed_demo_data.py`):** Idempotent seeding of 2024/2025/2026 Leave Policy versions requiring explicit `--confirm` or `--demo-dir`.

## 4. Measured Evaluation Summary (2026-12-11, Fixed Ref `2026-12-11`)

- **Retrieval Comparison (30/30 questions completed):**
  - Evidence Recall@5: Baseline `1.0000` (24/24) vs. Version-Aware `0.9583` (24/24) *(Q013 triggered year clarification)*
  - Metadata Version Selection Accuracy: Version-Aware `96.4%` (`27/28`)
  - **Stale / Ineligible Retrieval Rate:** Baseline **`100.0%` (`28/28`)** vs. Version-Aware **`0.0%` (`0/28`)**
  - Future-Effective Leakage Rate: Baseline `71.4%` (`20/28`) vs. Version-Aware **`0.0%` (`0/28`)**
  - Version Selection Latency: mean `3.57 ms` (median `2.69 ms`, min `0.17 ms`, max `11.52 ms`)
  - Retrieval Latency: Baseline mean `76.89 ms` vs. Version-Aware mean `75.60 ms`
- **Live Answer Comparison (`gemini-3.5-flash-lite`, 30/30 questions completed, `--delay 4.5`):**
  - Answer Accuracy (Answerable, n=24): Baseline `95.8%` (`23/24`) vs. Version-Aware `95.8%` (`23/24`) *(Baseline failed Q022; Version-Aware returned `clarification_required` on Q013)*
  - Stale Answer Rate (n=24): Baseline `0.0%` (`0/24`) vs. Version-Aware `0.0%` (`0/24`)
  - Temporal Clarification Accuracy (n=2): Baseline `0.0%` (`0/2`) vs. Version-Aware **`100.0%` (`2/2`)**
  - Citation Version Validity: Baseline `95.8%` (`23/24`) vs. Version-Aware **`100.0%` (`23/23`)**
  - Citation Evidence Support: Baseline `100.0%` (`23/23`) vs. Version-Aware **`100.0%` (`23/23`)**
  - Abstention Accuracy (Unsupported, n=4): Baseline `100.0%` (`4/4`) vs. Version-Aware **`100.0%` (`4/4`)**
  - Unnecessary Abstention Rate (n=30): Baseline `3.3%` (`1/30`) vs. Version-Aware **`0.0%` (`0/30`)**
  - Total End-to-End Latency: Baseline mean `3952.96 ms` (median `2579.31 ms`) vs. Version-Aware mean `3790.57 ms` (median `2158.39 ms`)

## 5. Final Verification & Repo Readiness

- **Automated tests (`.\.venv\Scripts\python.exe -m pytest -v`):** **130 passed, 0 failed, 1 skipped** (`131 collected`, optional `tests/test_embedding_smoke.py` skipped unless `RUN_EMBEDDING_SMOKE=1`), executed in `65.94s` after final code edit.
- **Dependency check (`.\.venv\Scripts\python.exe -m pip check`):** `No broken requirements found.`
- **Live persistence & UI check:** Verified `scripts/seed_demo_data.py --demo-dir` idempotency, live Uvicorn + Streamlit HTTP workflows, Version 4 (`2026-12-01`, `26` leaves) update, Uvicorn restart persistence (`26` current / `18` historical in 2024), and graceful offline error handling.
- **Known Limitations:** Real browser screenshots in Chrome/Edge were not captured automatically in this session (`docs/screenshots/` not populated); Streamlit UI behaviour was verified via `AppTest` and live headless `streamlit run` against Uvicorn. `.gitignore` excludes `.env`, `.venv/`, runtime SQLite DBs, `data/`, caches, and `.streamlit/secrets.toml`, while keeping committed evaluation datasets and safe reports tracked. `rg` was unavailable in PowerShell; repository secret scan ran via PowerShell `Select-String` and git diff inspection with zero leaked keys found.

## 6. Reproducible Startup & Test Commands

See [README.md](file:///D:/Dynamic%20Knowledge%20Retrieval%20System%20(RAG)/README.md) and [DEMO_GUIDE.md](file:///D:/Dynamic%20Knowledge%20Retrieval%20System%20(RAG)/docs/DEMO_GUIDE.md) for full PowerShell commands, demo walkthrough, and interview Q&A.
