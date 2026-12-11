# Evaluation Suite

Evaluates **Traditional RAG (no effective-date filtering)** against **Version-Aware RAG (SQLite effective-date selection + ChromaDB pre-retrieval `version_id` filtering)** over a synthetic multi-format dataset (`evaluation/dataset/`).

- **Fixed evaluation reference date:** `2026-12-11` (so the scheduled `2027-02-01` leave policy remains future-effective regardless of when evaluation is re-run).
- **Corpus:** 4 logical document families, 12 committed versions across `.txt`, `.docx`, and `.pdf`, and 30 questions (`10` current, `8` historical, `4` comparison, `4` insufficient-context, `2` ambiguous temporal, `2` future-effective edge cases).
- **Isolated execution:** Uses a temporary directory for SQLite, uploads, processed JSON, and ChromaDB; never touches the user's development `data/` directory.

## Commands (Windows PowerShell)

Retrieval-only evaluation (offline, no Gemini API key needed):
```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode retrieval
```

Full evaluation (retrieval + live Gemini generation & citations):
```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode full
```

Quick smoke subset:
```powershell
.\.venv\Scripts\python.exe -m evaluation.run_evaluation --mode full --limit 5
```

Outputs are written to `evaluation/results/`:
- `retrieval_results.csv`
- `answer_results.csv`
- `summary.json`
- `EVALUATION_REPORT.md`
