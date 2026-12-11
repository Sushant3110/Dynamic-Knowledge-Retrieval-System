# Dynamic Knowledge Retrieval System (RAG)

A version-aware Retrieval-Augmented Generation (RAG) system that enables users to query documents, retrieve current and historical information, and track document changes with source citations.

Unlike conventional RAG systems that rely primarily on semantic similarity, this system uses document version management and effective-date-based metadata filtering to reduce outdated information retrieval.

## Features

- Multi-format document ingestion (PDF, DOCX, TXT).
- Semantic search using Sentence Transformers and ChromaDB.
- Context-aware answer generation using Google Gemini.
- Document version management and historical retrieval.
- SHA-256-based change detection and duplicate prevention.
- Effective-date-based metadata filtering.
- Source citations with document version information.
- Manual document synchronisation and freshness warnings.
- Interactive Streamlit interface.

## Tech Stack

**Language:** Python

**Backend:** FastAPI

**Frontend:** Streamlit

**Generative AI:** Google Gemini, LangChain, RAG

**Embeddings:** Sentence Transformers (all-MiniLM-L6-v2)

**Databases:** ChromaDB, SQLite

**Testing:** Pytest

## Architecture

```mermaid
flowchart TD
    A[Streamlit] --> B[FastAPI]
    B --> C[Document Ingestion]
    C --> D[Text Extraction and Chunking]
    D --> E[Sentence Transformers]
    E --> F[ChromaDB]
    C --> G[SQLite Version Management]
    B --> H[Version-Aware Retrieval]
    G --> H
    H -->|Metadata Filtering| F
    F --> I[Google Gemini]
    I --> J[Answer with Citations]
```

## Version-Aware Retrieval

Consider an employee leave policy with multiple versions:

| Version | Year | Paid Leaves |
|---------|------|-------------|
| V1 | 2024 | 18 days |
| V2 | 2025 | 21 days |
| V3 | 2026 | 24 days |

The system retrieves 24 days for a current query when V3 is applicable and 18 days for a historical query referring to 2024.

Document versions are filtered before semantic search, preventing superseded versions from entering the retrieved context.

## Getting Started

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file using `.env.example` and configure your Gemini API key.

### Start Backend

```bash
python -m uvicorn backend.app.main:app --port 8000
```

### Start Frontend

```bash
python -m streamlit run frontend/app.py
```

Access the application at `http://localhost:8501`.

API documentation is available at `http://localhost:8000/docs`.

## Evaluation

The system compares traditional RAG with version-aware RAG using:

- Recall@K
- Version Selection Accuracy
- Stale Retrieval Rate
- Answer Accuracy
- Citation Accuracy
- Response Latency

Run retrieval evaluation:

```bash
python -m evaluation.run_evaluation --mode retrieval
```

Run automated tests:

```bash
python -m pytest -v
```

## Project Structure

```text
├── backend/       # Backend and RAG pipeline
├── frontend/      # Streamlit application
├── evaluation/    # RAG evaluation
├── tests/         # Automated tests
├── scripts/       # Utility scripts
├── docs/          # Technical documentation
└── requirements.txt
```

## Limitations

- Designed for local, single-user usage.
- External document changes require manual synchronisation.
- Retrieval quality depends on document content and accurate version metadata.
- LLM-generated responses may still contain inaccuracies.
