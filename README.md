# Document Q&A Assistant — RAG

A production-oriented **Document Question Answering Assistant** built on **Retrieval-Augmented Generation (RAG)**.
Upload PDFs, Word files, text or Markdown (even scanned PDFs), ask questions, and get answers grounded in your files, with **page-level citations** and an honest **"I don't know"** when the documents don't contain the answer.

> **Status:** 🚧 Active development. The core RAG pipeline (ingest → embed → retrieve → grounded answer) is working. See [Roadmap](#roadmap).

---

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Configuration](#configuration)
- [Running the API](#running-the-api)
- [API Reference](#api-reference)
- [Core Components](#core-components)
- [Hallucination Safeguards](#hallucination-safeguards)
- [Evaluation](#evaluation)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Contributing](#contributing)

---

## Features

| Capability | Status |
|---|---|
| PDF ingestion with page-level text extraction | ✅ |
| DOCX, TXT and Markdown ingestion | ✅ |
| OCR fallback for scanned PDF pages (Tesseract) | ✅ |
| Word-aligned chunking with configurable size & overlap | ✅ |
| Gemini embeddings (`gemini-embedding-001`) | ✅ |
| Persistent vector store (ChromaDB, cosine similarity) | ✅ |
| Relevance-gated retrieval (top-k + similarity threshold) | ✅ |
| Hybrid retrieval: vector + BM25 keyword search, fused with RRF | ✅ |
| Optional Gemini reranking of candidates | ✅ |
| RAG evaluation: retrieval + answer metrics, LLM judge, mode comparison | ✅ |
| Grounded answers with numbered page citations | ✅ |
| Retrieval & generation fallbacks ("I don't know") | ✅ |
| Upload / list / delete documents via REST API | ✅ |
| Filter questions to a single document | ✅ |
| Offline test suite (Gemini mocked) + opt-in live tests | ✅ |
| Web UI: upload, manage documents, ask with highlighted citations | ✅ |
| Docker | 🔜 |

---

## How It Works

```mermaid
flowchart LR
    subgraph Ingestion
        A[POST /documents] --> B[DocumentService<br/>loader by file type<br/>+ OCR fallback]
        B --> C[ChunkingService<br/>pages → chunks]
        C --> D[EmbeddingService<br/>Gemini embeddings]
        D --> E[(ChromaDB)]
    end
    subgraph Question answering
        Q[POST /ask] --> R[Retriever<br/>vector + BM25 search<br/>RRF fusion + relevance gate<br/>optional rerank]
        E --> R
        R -->|no relevant chunks| F[Fallback answer]
        R -->|chunks| P[Prompt builder<br/>numbered context]
        P --> L[LLMService<br/>Gemini]
        L --> S[Answer + cited sources]
    end
```

1. **Ingest:** the uploaded file is turned into pages by a format-specific loader (scanned PDF pages go through OCR), each page into overlapping chunks. Chunks are embedded with Gemini (`RETRIEVAL_DOCUMENT` task type) and stored in ChromaDB with their document name and page number. Re-uploading a file replaces its old chunks.
2. **Retrieve:** the question is embedded (`RETRIEVAL_QUERY`) and searched two ways: by meaning in ChromaDB and by exact words with a BM25 keyword index (catches codes, names and numbers that embeddings miss). The two ranked lists are merged with Reciprocal Rank Fusion. A chunk survives the relevance gate if its cosine similarity is at least `MIN_SIMILARITY` **or** it contains at least `MIN_KEYWORD_COVERAGE` of the question's terms. Optionally, Gemini then reorders the survivors and drops irrelevant ones (`RERANK_ENABLED`, works in both modes), and the top `TOP_K` are kept.
3. **Answer:** the surviving chunks are numbered `[1]…[n]` and passed to Gemini with strict instructions to answer only from them and cite each fact. The response lists every source, flagging which ones the answer actually cited.

---

## Project Structure

```
Document-QA-RAG/
├── app/
│   ├── main.py                    # App factory, error handlers
│   ├── api/
│   │   ├── router.py              # Aggregates route modules
│   │   ├── dependencies.py        # DI providers (services, pipelines)
│   │   └── routes/
│   │       ├── health.py          # GET  /health
│   │       ├── documents.py       # POST/GET/DELETE /documents
│   │       ├── ask.py             # POST /ask   (RAG)
│   │       ├── web.py             # GET  /      (web UI)
│   │       └── chat.py            # POST /chat  (raw LLM)
│   ├── core/
│   │   ├── config.py              # Settings from env / .env
│   │   └── exceptions.py          # Domain errors → HTTP codes
│   ├── models/
│   │   ├── document.py            # DocumentPage, DocumentChunk
│   │   ├── rag.py                 # Ask/Ingest/Source schemas
│   │   └── chat.py                # ChatRequest, ChatResponse
│   ├── web/
│   │   └── index.html             # Single-page UI (no build step)
│   ├── services/
│   │   ├── document_service.py    # Picks a loader by file type
│   │   ├── loaders/
│   │   │   ├── pdf_loader.py      # PDF + OCR fallback
│   │   │   ├── docx_loader.py     # Word paragraphs + tables
│   │   │   ├── text_loader.py     # TXT / Markdown, encoding detection
│   │   │   ├── registry.py        # Extension → loader
│   │   │   └── base.py            # Loader interface, section paging
│   │   ├── chunking_service.py    # pages → chunks
│   │   ├── embedding_service.py   # Gemini embeddings
│   │   └── llm_service.py         # Gemini text generation
│   └── rag/
│       ├── vector_store.py        # ChromaDB wrapper
│       ├── ingestion.py           # Ingestion pipeline
│       ├── retriever.py           # Dense / hybrid search + relevance gate
│       ├── keyword_index.py       # BM25 index + tokenizer
│       ├── fusion.py              # Reciprocal Rank Fusion
│       ├── reranker.py            # Optional Gemini reranker
│       ├── prompts.py             # Grounded prompt + fallback text
│       └── qa.py                  # QA pipeline + citations
│   └── eval/
│       ├── dataset.py             # Eval question-set format
│       ├── metrics.py             # Hit rate, MRR, recall, fact recall
│       ├── judge.py               # LLM-as-judge (faithfulness, relevance)
│       └── runner.py              # Runs a dataset, builds the report
├── eval/
│   ├── corpus/                    # Sample documents for evaluation
│   └── dataset.json               # 16 questions incl. unanswerable ones
├── scripts/
│   ├── check_gemini.py            # API-key smoke test
│   ├── demo_rag.py                # Live end-to-end demo
│   └── run_eval.py                # Evaluation CLI
├── tests/
│   ├── conftest.py                # Fixtures + offline Gemini fakes
│   ├── fixtures/                  # sample.pdf, empty.pdf
│   ├── unit/                      # Services and RAG components
│   ├── api/                       # Endpoint tests
│   └── integration/               # Live Gemini tests (opt-in)
├── data/                          # Runtime: uploads + ChromaDB (git-ignored)
├── .env.example
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.10+ |
| API | FastAPI, Uvicorn, python-multipart |
| Validation & settings | Pydantic v2, pydantic-settings |
| File parsing | PyMuPDF (PDF), python-docx (Word) |
| OCR | Tesseract via pytesseract |
| Embeddings & LLM | Google Gemini (`google-genai` SDK) |
| Vector store | ChromaDB (persistent, cosine) |
| Testing | pytest, FastAPI `TestClient` |

---

## Getting Started

### Prerequisites

- Python **3.10+**
- A **Gemini API key** from [Google AI Studio](https://aistudio.google.com/)
- *(Optional, for scanned PDFs)* **Tesseract OCR**
  - Windows: install from the [UB Mannheim builds](https://github.com/UB-Mannheim/tesseract/wiki), then either add it to `PATH` or set `TESSERACT_CMD=C:/Program Files/Tesseract-OCR/tesseract.exe` in `.env` (forward slashes, no quotes)
  - macOS: `brew install tesseract` · Ubuntu: `sudo apt install tesseract-ocr`
  - Without Tesseract everything else works; image-only pages are skipped with a warning.

### Installation

```bash
git clone https://github.com/1504raghavnama/Document-QA-RAG.git
cd Document-QA-RAG

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements-dev.txt

cp .env.example .env        # Windows: copy .env.example .env
# then set GEMINI_API_KEY in .env
```

### Verify your setup

```bash
python -m scripts.check_gemini
python -m scripts.demo_rag tests/fixtures/sample.pdf "How long do customers have to request a refund?"
```

The demo indexes the PDF into `data/demo` (separate from your real index), asks the question with real Gemini calls, and prints the answer with its sources (`*` = cited).

---

## Configuration

Settings live in `app/core/config.py` and are read from environment variables or `.env`.

| Variable | Default | Description |
|---|---|---|
| `APP_NAME` | `Document Q&A Assistant` | Title in API docs |
| `APP_VERSION` | `0.2.0` | API version |
| `ENVIRONMENT` | `development` | Environment label |
| `GEMINI_API_KEY` | *(empty)* | **Required** for `/ask`, `/chat`, uploads |
| `GEMINI_MODEL` | `gemini-3.7-flash` | Text generation model |
| `GEMINI_MAX_RETRIES` | `4` | Retries for temporary errors (503 overloaded, 429 rate limit, timeouts) |
| `GEMINI_RETRY_BASE_DELAY` | `2.0` | First wait in seconds; doubles each retry (2, 4, 8, 16). If Gemini says "retry in N s", that wait is used instead |
| `GEMINI_MAX_RETRY_WAIT` | `90` | Longest requested wait accepted; longer (e.g. daily quota reset) fails immediately with the error |
| `EMBEDDING_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBEDDING_DIMENSIONS` | `768` | Vector size (changing it needs a fresh index) |
| `EMBEDDING_BATCH_SIZE` | `100` | Texts per embedding request |
| `EMBEDDING_TEXTS_PER_MINUTE` | `90` | Paces embedding under the free tier's 100/min. Large files take longer to index (≈1 min per 90 passages). `0` = no pacing |
| `CHUNK_SIZE` | `500` | Max characters per chunk |
| `CHUNK_OVERLAP` | `50` | Characters carried between chunks (`< CHUNK_SIZE`) |
| `TEXT_PAGE_CHARS` | `3000` | Section size for DOCX/TXT/MD (they have no real pages) |
| `OCR_ENABLED` | `true` | OCR scanned PDF pages |
| `OCR_LANGUAGE` | `eng` | Tesseract language(s), e.g. `eng+hin` |
| `OCR_DPI` | `300` | Render resolution for OCR |
| `OCR_MIN_CHARS` | `10` | Pages with less text than this are OCR'd |
| `TESSERACT_CMD` | *(empty)* | Path to `tesseract` if not on `PATH` |
| `DATA_DIR` | `data` | Holds `uploads/` and `chroma/` |
| `COLLECTION_NAME` | `documents` | ChromaDB collection |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `TOP_K` | `5` | Chunks retrieved per question |
| `RETRIEVAL_MODE` | `hybrid` | `hybrid` (vector + BM25) or `dense` (vector only) |
| `CANDIDATE_POOL` | `20` | Candidates taken from each search before fusion/rerank |
| `MIN_KEYWORD_COVERAGE` | `0.5` | Hybrid gate: keep chunks containing this share of the question's terms |
| `RERANK_ENABLED` | `false` | Gemini reorders candidates (one extra API call per question) |
| `MIN_SIMILARITY` | `0.6` | Cosine similarity cut-off (0–1). Raise for stricter answers, lower if relevant chunks are being dropped |

> `.env` and `data/` are git-ignored. Never commit real keys.
> If you change `EMBEDDING_MODEL` or `EMBEDDING_DIMENSIONS`, delete `data/chroma` and re-upload your documents.

---

## Running the API

```bash
uvicorn app.main:app --reload
```

- **Web app: <http://127.0.0.1:8000>**: add documents, ask questions, hover a citation number to highlight the passage it came from
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

The server starts without an API key; Gemini clients are created on first use.

---

## API Reference

### `GET /`

The web UI: a single HTML page with vanilla JavaScript that calls the endpoints below. No build step or extra dependencies.

### `GET /health`

```json
{ "status": "healthy" }
```

### `POST /documents` — upload and index a file

Multipart form with a `file` field. Supported: `.pdf`, `.docx`, `.txt`, `.md`, `.markdown`.

```bash
curl -F "file=@tests/fixtures/sample.pdf" http://127.0.0.1:8000/documents
```

```json
{ "document_name": "sample.pdf", "pages": 2, "chunks": 2, "ocr_pages": 0 }
```

Uploading a file with an existing name replaces the old version (names are matched case-insensitively, since Windows file names are). `ocr_pages` counts pages read with OCR.

> For DOCX, TXT and Markdown, `page_number` in sources is a **section number**: text is grouped into ~`TEXT_PAGE_CHARS`-character sections along paragraph boundaries.

### `GET /documents` — list indexed documents

```json
[ { "document_name": "sample.pdf", "chunks": 2 } ]
```

### `DELETE /documents/{document_name}`

Removes the document's chunks and stored file. Returns `204`.

### `POST /ask` — question answering with citations

| Field | Type | Required | Notes |
|---|---|---|---|
| `question` | string | yes | 1–2000 chars |
| `top_k` | int | no | 1–20, overrides `TOP_K` |
| `document_name` | string | no | Search only this document |

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How long do customers have to request a refund?"}'
```

On Windows (PowerShell), or just use Swagger UI at `/docs`:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/ask `
  -ContentType "application/json" `
  -Body '{"question": "How long do customers have to request a refund?"}'
```

```json
{
  "answer": "Customers can request a refund within 30 days of purchase [1].",
  "grounded": true,
  "sources": [
    {
      "index": 1,
      "document_name": "sample.pdf",
      "page_number": 2,
      "chunk_id": "sample.pdf-2-1",
      "score": 0.81,
      "snippet": "Refund Policy Customers can request a refund within 30 days of purchase.",
      "cited": true
    }
  ]
}
```

When nothing relevant is found:

```json
{ "answer": "I don't know based on the provided documents.", "grounded": false, "sources": [] }
```

### `POST /chat` — raw LLM (no retrieval)

```json
{ "prompt": "Explain RAG in one line." }
```

### Error responses

| Status | When |
|---|---|
| `400` | Missing file name |
| `404` | Deleting an unknown document |
| `409` | A document with the same name in different letter case exists |
| `413` | File larger than `MAX_UPLOAD_MB` |
| `415` | Unsupported file type |
| `422` | Invalid request body, or a file with no extractable text |
| `502` | Gemini call failed after retries, or `GEMINI_API_KEY` is missing (bad key, quota, network) |

---

## Core Components

| Component | File | Responsibility |
|---|---|---|
| `DocumentService` | `services/document_service.py` | Picks a loader by extension → `DocumentPage` list |
| `PdfLoader` | `services/loaders/pdf_loader.py` | Text layer per page; OCR when a page has under `OCR_MIN_CHARS` characters |
| `DocxLoader` | `services/loaders/docx_loader.py` | Paragraphs and table rows (`cell | cell`) in document order |
| `TextLoader` | `services/loaders/text_loader.py` | TXT/MD with BOM, UTF-8, cp1252 and latin-1 handling |
| `ChunkingService` | `services/chunking_service.py` | Word-aligned overlapping chunks, never across pages. IDs: `<doc>-<page>-<n>` |
| `EmbeddingService` | `services/embedding_service.py` | Batched Gemini embeddings, separate task types for documents and queries |
| `LLMService` | `services/llm_service.py` | Gemini text generation |
| `VectorStore` | `rag/vector_store.py` | ChromaDB upsert / search / filter / delete / list |
| `IngestionPipeline` | `rag/ingestion.py` | Extract → chunk → embed → replace in store |
| `Retriever` | `rag/retriever.py` | Dense or hybrid search, relevance gate, optional rerank |
| `BM25Index` | `rag/keyword_index.py` | Okapi BM25 over all chunks, kept in memory and rebuilt when the stored chunks change. Handles any script (Hindi, accented text) and keeps codes like `ERR-4012` whole |
| `reciprocal_rank_fusion` | `rag/fusion.py` | Merges ranked lists: score = Σ 1/(60 + rank) |
| `LLMReranker` | `rag/reranker.py` | Asks Gemini for a relevance order; keeps original order if the call or parsing fails |
| `QAPipeline` | `rag/qa.py` | Prompt, generate, detect fallback, map `[n]` citations to sources |

Every service takes its Gemini client as an optional argument, and every API dependency can be overridden, so the whole pipeline runs offline in tests.

---

## Hallucination Safeguards

1. **Relevance gate:** chunks below `MIN_SIMILARITY` (that also lack the question's key terms, in hybrid mode) never reach the model.
2. **Retrieval fallback:** if no chunk passes, the API returns the fallback answer **without calling the LLM**.
3. **Grounded prompt:** the model is told to use only the numbered passages, cite them, and reply with an exact fallback sentence otherwise.
4. **Generation fallback:** an empty reply or the fallback sentence is returned as `grounded: false` with no sources.
5. **Citation tracking:** each source has `cited: true/false`, so clients can show only what the answer relied on.
6. **Safe re-indexing:** a new upload is saved to a temp file and its embeddings are computed before the old chunks or file are replaced, so a failed upload never wipes existing data.

---

## Evaluation

Measure how well retrieval and answering work, and compare settings, with real Gemini calls:

```bash
python -m scripts.run_eval                                  # built-in set, hybrid mode
python -m scripts.run_eval --modes dense hybrid             # compare retrieval modes
python -m scripts.run_eval --modes hybrid --rerank --judge  # + reranking and LLM judge
python -m scripts.run_eval --dataset my_set.json --corpus my_docs/
```

The corpus is indexed once into `data/eval` (your real index is untouched) and shared by all modes. A comparison table is printed and the full per-question report is saved to `eval/results/`.

| Metric | Measures | Over |
|---|---|---|
| Hit rate | A relevant chunk was retrieved at all | Answerable questions |
| MRR | How high the first relevant chunk ranks (1 = top) | Answerable |
| Source recall | Share of expected sources retrieved | Answerable |
| Answer rate | Got a grounded answer instead of "I don't know" | Answerable |
| Fact recall | Share of `must_include` facts present in the answer | Answerable |
| Citation accuracy | The answer cited at least one relevant source | Grounded answers |
| Refusal accuracy | Correctly said "I don't know" | Unanswerable questions |
| Faithfulness / Relevance | LLM judge scores, 1–5 (`--judge`) | Grounded answers |

**Dataset format** (`eval/dataset.json`):

```json
{
  "name": "my-set",
  "questions": [
    {"id": "q1", "question": "How many days of paid leave?", "must_include": ["24"],
     "relevant": [{"document_name": "handbook.md", "page_number": 1}]},
    {"id": "q2", "question": "Who is the CEO?", "answerable": false}
  ]
}
```

`page_number` is optional (any page of the document counts). Unanswerable questions check the "I don't know" fallback.

Temporary Gemini errors (e.g. `503 UNAVAILABLE`, "model is experiencing high demand") are retried automatically. If a question still fails, it is marked `FAILED`, left out of the metrics, and the run continues.

> Cost: each question uses 1 embedding call + 1 answer call, plus 1 per question for `--rerank` and 1 for `--judge`, multiplied by the number of modes.

---

## Testing

```bash
pytest                    # offline unit + API tests (default)
pytest -v tests/unit      # one suite
pytest -m integration     # live Gemini tests (needs GEMINI_API_KEY)
```

| Suite | Covers | Network |
|---|---|---|
| `tests/unit` | Eval metrics/judge/runner, BM25, RRF, hybrid retrieval, reranker, PDF/DOCX/TXT/MD loaders, OCR, extraction, chunking, embeddings (mocked), vector store, retriever, prompts, QA fallbacks, ingestion | No |
| `tests/api` | Full upload → list → ask → delete flow, validation, size/type limits, path traversal, error codes | No |
| `tests/integration` | Real Gemini generation and embedding calls | Yes |

OCR tests are skipped automatically if Tesseract isn't installed. Offline tests use a deterministic bag-of-words `FakeEmbedder` and a `FakeLLM` (see `tests/conftest.py`), so retrieval behaves realistically without API calls.

---

## Roadmap

- [x] Project setup, config, health endpoint
- [x] Gemini LLM integration
- [x] PDF ingestion and chunking
- [x] Embeddings + ChromaDB vector store
- [x] Upload / list / delete endpoints
- [x] Relevance-gated retrieval
- [x] Grounded answers with page citations and fallbacks
- [x] DOCX, TXT, Markdown loaders
- [x] OCR fallback for scanned PDFs
- [x] Hybrid retrieval (BM25 + dense) and reranking
- [x] RAG evaluation (retrieval metrics, fact recall, refusal accuracy, LLM judge)
- [x] Web UI
- [ ] Docker

---

## Contributing

1. Branch: `git checkout -b feat/<feature-name>`
2. Keep the layering: routes in `app/api/routes`, business logic in `app/services` / `app/rag`, schemas in `app/models`.
3. Add tests in the matching `tests/` folder and run `pytest`.
4. Conventional commits (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
5. Open a pull request.

---

## Author

**Raghav Nama** — [GitHub](https://github.com/1504raghavnama) · [LinkedIn](https://www.linkedin.com/in/raghavnama)
