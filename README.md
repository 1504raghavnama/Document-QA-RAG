# Document Q&A Assistant — RAG

A production-oriented **Document Question Answering Assistant** built on **Retrieval-Augmented Generation (RAG)**.
The goal is an end-to-end system that answers questions from user-provided documents while keeping hallucinations low through retrieval, relevance checks, source citations and fallback mechanisms.

> **Status:** 🚧 Early development — ingestion, chunking, LLM integration and the base API are done. Embeddings, vector search and grounded answering are next (see [Roadmap](#roadmap)).

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Running the API](#running-the-api)
- [API Reference](#api-reference)
- [Core Components](#core-components)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Contributing](#contributing)

---

## Features

| Capability | Status |
|---|---|
| FastAPI app with health check | ✅ Done |
| Centralised config via `.env` (pydantic-settings) | ✅ Done |
| Gemini LLM integration (`/chat`) | ✅ Done |
| PDF ingestion with page-level text extraction (PyMuPDF) | ✅ Done |
| Word-aligned chunking with configurable size & overlap | ✅ Done |
| Unit, API and integration test suites (pytest) | ✅ Done |
| DOCX / TXT / Markdown ingestion | 🔜 Planned |
| OCR fallback for scanned PDFs | 🔜 Planned |
| Embedding generation & vector store | 🔜 Planned |
| Hybrid retrieval (dense + keyword) and reranking | 🔜 Planned |
| Grounded answers with source citations | 🔜 Planned |
| Retrieval / generation fallbacks | 🔜 Planned |
| RAG evaluation | 🔜 Planned |
| Web interface | 🔜 Planned |
| Docker deployment | 🔜 Planned |

---

## Architecture

**Target pipeline** (solid = implemented, dashed = planned):

```mermaid
flowchart LR
    A[PDF upload] --> B[DocumentService<br/>page text extraction]
    B --> C[ChunkingService<br/>overlapping chunks]
    C -.-> D[Embeddings]
    D -.-> E[(Vector store)]
    Q[User question] -.-> F[Retriever<br/>hybrid + rerank]
    E -.-> F
    F -.-> G[Prompt builder<br/>context + citations]
    G -.-> H[LLMService<br/>Gemini]
    Q --> H
    H --> I[Answer]
```

**Request flow today:** `POST /chat` → `chat` route → `LLMService` (injected via FastAPI dependency) → Gemini → JSON response.

Design principles:

- **Layered:** `api` (HTTP) → `services` (business logic) → `models` (data contracts). Routes stay thin.
- **Config in one place:** every tunable value comes from `app/core/config.py`, backed by environment variables.
- **Testable:** external clients are injectable, so tests never hit the network unless explicitly asked to.
- **Citation-ready:** chunks never cross page boundaries and carry `document_name` + `page_number`.

---

## Project Structure

```
Document-QA-RAG/
├── app/
│   ├── main.py                    # FastAPI app factory + entry point
│   ├── api/
│   │   ├── router.py              # Aggregates all route modules
│   │   ├── dependencies.py        # DI providers (e.g. get_llm_service)
│   │   └── routes/
│   │       ├── health.py          # GET  /health
│   │       └── chat.py            # POST /chat
│   ├── core/
│   │   └── config.py              # Settings loaded from env / .env
│   ├── models/
│   │   ├── document.py            # DocumentPage, DocumentChunk
│   │   └── chat.py                # ChatRequest, ChatResponse
│   ├── services/
│   │   ├── document_service.py    # PDF → pages
│   │   ├── chunking_service.py    # pages → chunks
│   │   └── llm_service.py         # Gemini wrapper
│   └── rag/                       # (planned) embeddings, retrieval, generation
├── scripts/
│   └── check_gemini.py            # Manual API-key smoke test
├── tests/
│   ├── conftest.py                # Shared fixtures
│   ├── fixtures/                  # sample.pdf, empty.pdf
│   ├── unit/                      # Service-level tests (offline)
│   ├── api/                       # Endpoint tests with stubbed LLM
│   └── integration/               # Live Gemini tests (opt-in)
├── .env.example                   # Template for environment variables
├── pyproject.toml                 # Project metadata + pytest config
├── requirements.txt               # Runtime dependencies
├── requirements-dev.txt           # Runtime + test dependencies
└── README.md
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.10+ |
| API framework | FastAPI, Uvicorn |
| Validation & settings | Pydantic v2, pydantic-settings |
| PDF parsing | PyMuPDF |
| LLM | Google Gemini (`google-genai` SDK) |
| Testing | pytest, FastAPI `TestClient` (httpx) |

---

## Getting Started

### Prerequisites

- Python **3.10+**
- A **Gemini API key** from [Google AI Studio](https://aistudio.google.com/)

### Installation

```bash
# 1. Clone
git clone https://github.com/1504raghavnama/Document-QA-RAG.git
cd Document-QA-RAG

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies (dev includes pytest)
pip install -r requirements-dev.txt

# 4. Create your env file and add your key
cp .env.example .env        # Windows: copy .env.example .env
```

### Verify the Gemini key

```bash
python -m scripts.check_gemini
# → Gemini connection successful.
```

---

## Configuration

All settings live in `app/core/config.py` and are read from environment variables or `.env`.

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Document Q&A Assistant` | Title shown in API docs |
| `APP_VERSION` | `0.1.0` | API version |
| `ENVIRONMENT` | `development` | Runtime environment label |
| `GEMINI_API_KEY` | *(empty)* | **Required** for `/chat` |
| `GEMINI_MODEL` | `gemini-3.7-flash` | Gemini model name |
| `CHUNK_SIZE` | `500` | Max characters per chunk |
| `CHUNK_OVERLAP` | `50` | Max characters carried over between chunks (must be `< CHUNK_SIZE`) |

> `.env` is git-ignored. Never commit real keys.

---

## Running the API

```bash
uvicorn app.main:app --reload
```

- API: <http://127.0.0.1:8000>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

The server starts even without an API key; the Gemini client is created lazily on the first `/chat` call.

---

## API Reference

### `GET /health`

Liveness check.

```bash
curl http://127.0.0.1:8000/health
```

```json
{ "status": "healthy" }
```

### `POST /chat`

Sends a prompt straight to the LLM (no retrieval yet).

**Request body**

| Field | Type | Required | Notes |
|---|---|---|---|
| `prompt` | string | yes | Min length 1 |

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is retrieval-augmented generation?"}'
```

```json
{ "response": "Retrieval-augmented generation (RAG) is ..." }
```

| Status | Meaning |
|---|---|
| `200` | Success |
| `422` | Validation error (e.g. empty `prompt`) |

---

## Core Components

### `DocumentService` — PDF ingestion

```python
from app.services.document_service import DocumentService

pages = DocumentService().extract_text("tests/fixtures/sample.pdf")
# → [DocumentPage(document_name="sample.pdf", page_number=1, text="..."), ...]
```

- Returns one `DocumentPage` per page that has text; page numbers are **1-based**.
- Raises `ValueError` if the file is missing, not a valid PDF, or has no extractable text (e.g. scanned PDFs — OCR fallback is planned).

### `ChunkingService` — splitting text

```python
from app.services.chunking_service import ChunkingService

chunks = ChunkingService(chunk_size=500, chunk_overlap=50).chunk_pages(pages)
# chunk_id format: "<document_name>-<page_number>-<chunk_number>"  e.g. "sample.pdf-2-3"
```

How it works:

1. Page text is split into words; words are added until the next one would push the chunk past `chunk_size` characters.
2. The chunk is closed, and its trailing words (up to `chunk_overlap` characters) seed the next chunk, so context isn't lost at boundaries.
3. Chunks **never span pages**, so every chunk maps to an exact page for citations.
4. Chunk numbers restart at 1 for each page.

Invalid settings (`chunk_size <= 0`, negative overlap, or overlap `>=` size) raise `ValueError`.

### `LLMService` — Gemini wrapper

```python
from app.services.llm_service import LLMService

LLMService().generate("Summarise RAG in one line.")
```

Model and key come from settings; a custom `client` can be injected for testing.

---

## Testing

```bash
# Unit + API tests (offline, default)
pytest

# Verbose
pytest -v

# Only one suite
pytest tests/unit
pytest tests/api

# Live Gemini tests (needs GEMINI_API_KEY in .env)
pytest -m integration
```

| Suite | What it covers | Network |
|---|---|---|
| `tests/unit` | Document extraction, chunking rules & IDs, LLM wrapper (mocked) | No |
| `tests/api` | `/health`, `/chat`, request validation (LLM stubbed) | No |
| `tests/integration` | Real Gemini call | Yes (opt-in) |

---

## Roadmap

- [x] Project setup, config, health endpoint
- [x] Gemini LLM integration
- [x] PDF ingestion
- [x] Chunking with overlap
- [ ] `POST /documents` upload endpoint
- [ ] DOCX, TXT, Markdown loaders
- [ ] OCR fallback for scanned PDFs
- [ ] Embeddings + vector store (e.g. ChromaDB)
- [ ] Hybrid retrieval (BM25 + dense) and reranking
- [ ] Grounded answer generation with page-level citations
- [ ] Relevance checks and "I don't know" fallback
- [ ] RAG evaluation (faithfulness, answer relevance, context precision)
- [ ] Web UI
- [ ] Dockerfile and deployment

---

## Contributing

1. Create a branch: `git checkout -b feat/<feature-name>`
2. Follow the layering: routes in `app/api/routes`, logic in `app/services`, schemas in `app/models`.
3. Add tests under the matching `tests/` folder and run `pytest`.
4. Use conventional commits (`feat:`, `fix:`, `chore:`, `docs:`, `test:`).
5. Open a pull request.

---

## Author

**Raghav Nama** — [GitHub](https://github.com/1504raghavnama) · [LinkedIn](https://www.linkedin.com/in/raghavnama)
