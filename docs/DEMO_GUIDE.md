# Interview Demonstration Guide (3–5 Minutes)

This guide outlines a reproducible 3–5 minute walkthrough of **Dynamic Knowledge Retrieval System (RAG)** for technical interviews and portfolio reviews.

---

## 1. Pre-Demo Setup (1 Minute)

Open two PowerShell terminals at the project root (`D:\Dynamic Knowledge Retrieval System (RAG)`).

**(Optional) Seed synthetic 2024/2025/2026 leave policy versions safely:**
```powershell
.\.venv\Scripts\python.exe scripts\seed_demo_data.py --confirm
```
*(Or skip seeding and upload files live during the demo via Streamlit **Document Management → Upload Documents / Upload New Version**.)*

**Terminal 1 — Start FastAPI backend:**
```powershell
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Start Streamlit frontend:**
```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run frontend/app.py
```

Open **`http://localhost:8501`**. Confirm the sidebar displays **`Backend online (SQLite connected)`**.

---

## 2. Live Demonstration Steps (3–5 Minutes)

1. **Ask a Current-Information Question (Knowledge Assistant):**
   - Keep **Query Mode** on **Automatic** (default).
   - Ask: `How many paid leaves do employees currently receive?`
   - **What to point out:** The system returns **24 paid leaves** and cites Version 3 (`effective_from: 2026-01-01`). Older 2024 (`18`) and 2025 (`21`) versions never pollute the prompt because SQLite pre-filtered ChromaDB *before* similarity search.

2. **Ask a Historical Question:**
   - Either keep **Automatic** and ask: `What was the annual paid leave entitlement in 2024?`
   - Or switch **Query Mode** to **Historical**, select `2024-06-15`, and ask: `How many paid leaves do employees receive?`
   - **What to point out:** The answer switches cleanly to **18 paid leaves** citing Version 1 (`effective_from: 2024-01-01`), proving historical snapshots remain intact.

3. **Ask a Two-Period Comparison Question:**
   - In **Automatic** (or **Comparison** with `2024-01-01` and `2026-01-01`), ask: `How did paid leave entitlement change between 2024 and 2026?`
   - **What to point out:** Backend embeds the question once, runs two separate filtered ChromaDB queries (`PERIOD A` and `PERIOD B`), and cites both `[S1]` (v1) and `[S2]` (v3).

4. **Inspect Document Version History:**
   - Navigate to **Document Management → Documents & Versions** and select the leave policy document.
   - **What to point out:** All three versions (`v1`, `v2`, `v3`) are listed with separate `processing_status`, `index_status`, and `publication_status`, with only `v3` marked `[Current]`.

5. **Upload a New Applicable Version Live:**
   - Create a quick text file `leave_policy_dec2026.txt` containing: `Employees receive 26 paid leaves annually starting December 1, 2026.`
   - Open **Document Management → Upload New Version**, choose the existing logical document, pick `leave_policy_dec2026.txt`, set **Effective From** to `2026-12-01` (avoiding `2024-01-01`, `2025-01-01`, `2026-01-01` already in use), and click **Upload & Publish New Version**.
   - **What to point out:** Version 4 is hashed, chunked, embedded, verified in ChromaDB, and atomically marked `published` in SQLite without deleting v1–v3.

6. **Re-Ask the Current Question:**
   - Return to **Knowledge Assistant** (note existing chat history remained intact during navigation) and ask: `How many paid leaves do employees currently receive?`
   - **What to point out:** The new answer immediately reflects **26 paid leaves** citing **Version 4**, while earlier historical chat entries preserve their original citations.

7. **Test Insufficient Information Handling:**
   - Ask: `What is the company's annual revenue?`
   - **What to point out:** Returns a neutral `insufficient_context` message without hallucinating.

8. **Present Measured Evaluation Results:**
   - Show [EVALUATION_REPORT.md](file:///D:/Dynamic%20Knowledge%20Retrieval%20System%20(RAG)/evaluation/results/EVALUATION_REPORT.md) contrasting Traditional RAG vs. Version-Aware RAG on stale retrieval and answer accuracy.

---

## 3. Backup Demonstration (When Live Gemini API Is Offline)

If network access or Gemini API quota is unavailable during an interview:
1. Open **Swagger UI** (`http://127.0.0.1:8000/docs`) and run **`POST /query/search`** (uses local `all-MiniLM-L6-v2` + ChromaDB + SQLite with **no Gemini API call**) to demonstrate live pre-retrieval version filtering across `current`, `historical`, and `comparison` modes.
2. Run offline retrieval evaluation:
   ```powershell
   .\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode retrieval
   ```
3. Reference previously recorded evaluation outputs in `evaluation/results/` (clearly stating they were recorded prior to the offline session).

---

## 4. Technical Interview Cheat Sheet (Simple Explanations)

- **What problem does this project solve?** Standard RAG mixes up old and new versions of updated documents when their text looks similar. This system guarantees outdated or future-effective documents never leak into current answers while keeping history searchable.
- **Why RAG?** LLMs don't know private/company policies and can hallucinate. RAG grounds answers in retrieved document passages with explicit citations.
- **Why Sentence Transformers (`all-MiniLM-L6-v2`)?** Runs locally on CPU with 384-dim embeddings—fast, reproducible, zero embedding API cost, and private for local indexing.
- **Why ChromaDB?** Persistent local vector database supporting fast cosine similarity search combined with metadata filtering (`where`).
- **Why is SQLite also needed?** Vector databases don't natively model logical document families, effective-date timelines, publication safety states, or SHA-256 sync logs. SQLite acts as the relational source of truth for which `version_id`s are eligible for a given date.
- **How are document changes detected?** Python `hashlib` calculates SHA-256 over raw file bytes so identical re-uploads/renames are skipped and real byte changes become new versions (while allowing legitimate `A -> B -> A` content reactivation under a new effective date).
- **How are current versions selected?** SQLite selects the published & indexed version with the largest `effective_from <= target_date` (never relying on filename or upload order alone).
- **Why filter metadata *before* retrieval rather than after?** Post-filtering Top-5 results can discard 3 outdated matches and leave only 2 chunks—or 0 relevant chunks—whereas pre-filtering guarantees all Top-5 slots come strictly from eligible versions.
- **How are failed updates handled safely?** A new version is only marked `published` in SQLite after extraction, chunking, embedding, and ChromaDB chunk verification succeed. Failures leave older published versions intact and attach deterministic freshness warnings.
- **What limitations remain?** Cannot detect changes outside uploaded/monitored files; manual sync is not continuous; regex temporal parsing has finite coverage; citation validation verifies source identity and version eligibility rather than full semantic truth.
