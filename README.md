# Conversational RAG with Interview Booking

A FastAPI backend with exactly **two business endpoints**:

| Endpoint | Purpose |
|---|---|
| `POST /api/v1/documents/ingest` | Upload a PDF/TXT, extract text, chunk it with a selectable strategy, embed it and store it in Qdrant + PostgreSQL |
| `POST /api/v1/chat` | Multi-turn chat that answers questions from the documents (custom RAG) **and** books interviews conversationally |

The RAG pipeline is written by hand. It does not use LangChain or LlamaIndex, prebuilt retrieval chains, FAISS or Chroma.

---

## Contents

1. [Features](#features)
2. [Technology stack](#technology-stack)
3. [Architecture](#architecture)
4. [Workflows](#workflows)
5. [Data model and why three databases](#data-model-and-why-three-databases)
6. [Folder structure](#folder-structure)
7. [Running with Docker](#running-with-docker)
8. [Running locally without Docker (Windows PowerShell)](#running-locally-without-docker-windows-powershell)
9. [Environment variables](#environment-variables)
10. [API documentation](#api-documentation)
11. [Testing](#testing)
12. [Design decisions and trade-offs](#design-decisions-and-trade-offs)
13. [Known limitations and future improvements](#known-limitations-and-future-improvements)
14. [Troubleshooting](#troubleshooting)

---

## Features

**Document ingestion**
- PDF (PyMuPDF) and TXT uploads. The file extension, the declared content type **and** the actual bytes are all checked (PDF magic number, binary detection for TXT).
- Configurable size limit, read in chunks so an oversized upload is rejected early.
- SHA-256 duplicate detection, checked before any embedding work is done.
- Whitespace normalisation that keeps paragraphs, and page numbers for every PDF chunk.
- Two chunking strategies behind a Strategy-pattern interface: `fixed` (sliding window) and `recursive` (paragraph → line → sentence → word → character).
- **Token-limit guard**: each chunk's word pieces are counted with the model's own tokenizer. If a chunk is longer than 256 tokens the request is rejected instead of being silently truncated.
- Batched, normalised embeddings (all-MiniLM-L6-v2, 384-d, cosine). The model loads once at startup, and identical chunks are embedded only once.
- A compensating rollback means a failed ingestion leaves no orphaned vectors and no half-written rows.

**Conversational RAG**
- Session memory in Redis: capped list, sliding TTL, isolated per session.
- An LLM intent router with structured output (Gemini `response_schema` + Pydantic validation).
- Follow-up questions ("Can I carry *them* forward?") are rewritten into standalone queries.
- Top-K Qdrant search with a relevance threshold and an optional `document_ids` filter.
- Grounded prompts with numbered, delimited excerpts. Document text is treated as untrusted data (prompt-injection defence).
- **No relevant context → no LLM call**: a fixed "not found" answer is returned, so the model has nothing to hallucinate from.
- Answers cite file names, page numbers and similarity scores.

**Interview booking (inside `/chat`)**
- Intents: book, provide info, modify, confirm, cancel, document query, general chat.
- The LLM *extracts* values (name, email, relative dates → ISO). Python *validates* them and *authorises* every state transition.
- Pydantic `EmailStr`, past-date and past-time rejection, business-hours and slot-boundary checks, and clarification when a date or time is ambiguous.
- Explicit confirmation is required. A booking is only reported as confirmed **after the PostgreSQL commit succeeds**.
- Duplicate bookings are prevented (one upcoming interview per email, serialised with a PostgreSQL advisory lock), and so are slot conflicts (a partial unique index makes concurrent double-booking impossible).

---

## Technology stack

| Concern | Choice | Why |
|---|---|---|
| API | FastAPI + Uvicorn | Async, typed, automatic OpenAPI/Swagger |
| Vectors | Qdrant | Open source, payload filtering, cosine distance, async client, an in-memory mode for tests |
| Relational | PostgreSQL 16 + SQLAlchemy 2.0 (async, asyncpg) + Alembic | ACID transactions, partial unique indexes, advisory locks |
| Memory | Redis 7 | Sub-millisecond reads, native TTL, atomic pipelines |
| LLM | Google Gemini (`google-genai` SDK) | Free tier, native JSON-schema structured output; model set by `GEMINI_MODEL` |
| Embeddings | Sentence-Transformers `all-MiniLM-L6-v2` | Free, local, 384-d, fast on CPU |
| PDF | PyMuPDF | Fast, accurate text extraction per page |
| Validation/config | Pydantic v2, pydantic-settings | Typed schemas and environment config |
| Quality | Pytest, HTTPX, fakeredis, Ruff, mypy (strict) | |

---

## Architecture

```mermaid
flowchart LR
    Client[Client / Swagger / Postman] -->|HTTP| API

    subgraph API[FastAPI application]
        R1[documents route] --> IS[IngestionService]
        R2[chat route] --> CS[ChatService]
        IS --> EX[ExtractionService]
        IS --> CH[Chunking strategies]
        IS --> EM[EmbeddingService]
        IS --> VS[VectorService]
        CS --> MS[MemoryService]
        CS --> INT[IntentService]
        CS --> RAG[RagService]
        CS --> BS[BookingService]
        RAG --> RS[RetrievalService]
        RS --> EM
        RS --> VS
        INT --> LLM[LLMService]
        RAG --> LLM
    end

    VS --> Qdrant[(Qdrant<br/>vectors + chunk text)]
    IS --> PG[(PostgreSQL<br/>documents, chunks, bookings)]
    BS --> PG
    MS --> Redis[(Redis<br/>history + pending booking)]
    LLM --> Gemini[[Google Gemini API]]
    EM --> Model[[all-MiniLM-L6-v2<br/>loaded once]]
```

The code is layered: **routes** (HTTP only) → **services** (business logic) → **repositories** (SQL) and **clients** (Qdrant, Redis, Gemini). Long-lived clients live in a `Container` that is built in FastAPI's lifespan. Services are created per request through `Depends`, which also lets the tests swap in fakes.

---

## Workflows

### Document ingestion

```mermaid
sequenceDiagram
    participant C as Client
    participant I as IngestionService
    participant P as PostgreSQL
    participant E as Embedder
    participant Q as Qdrant
    C->>I: multipart file + strategy + size + overlap
    I->>I: validate params, size limit, extension, MIME, magic bytes
    I->>I: SHA-256
    I->>P: hash exists?
    alt completed duplicate
        I-->>C: 409 duplicate_document
    end
    I->>I: extract per page → normalise → chunk per page
    I->>E: count tokens (reject > 256)
    I->>P: INSERT document (status=processing), COMMIT
    I->>E: embed unique chunk texts in batches
    I->>Q: upsert points (wait=true)
    I->>P: INSERT chunk refs, status=completed, COMMIT
    I-->>C: 201 + document summary
    Note over I,Q: on any failure after the first commit:<br/>delete document's vectors, mark row failed
```

### Conversational RAG

```mermaid
flowchart TD
    A[message + session_id] --> B[Load history + pending booking from Redis]
    B --> C[IntentService: Gemini structured output]
    C -->|document_query| D{history exists?}
    D -->|yes| E[Rewrite to standalone query]
    D -->|no| F[Use message as query]
    E --> G[Embed query]
    F --> G
    G --> H[Qdrant top-K, score ≥ threshold, optional document filter]
    H --> I{any hits?}
    I -->|no| J[Fixed 'not found' answer, no LLM call]
    I -->|yes| K[Grounded prompt: numbered, delimited excerpts]
    K --> L[Gemini answer with citations]
    C -->|booking intents| M[BookingService state machine]
    C -->|general_chat| N[Gemini small talk]
    J --> O[Save turn to Redis, return answer + sources]
    L --> O
    M --> O
    N --> O
```

### Interview booking state machine

```mermaid
stateDiagram-v2
    [*] --> collecting: book_interview / details given
    collecting --> collecting: provide or modify info (validated)
    collecting --> awaiting_confirmation: all 4 fields valid and slot free
    awaiting_confirmation --> awaiting_confirmation: modify (re-validated)
    awaiting_confirmation --> collecting: modified value invalid / slot taken
    awaiting_confirmation --> confirmed: confirm + DB commit succeeds
    awaiting_confirmation --> awaiting_confirmation: confirm but DB fails (NOT confirmed)
    collecting --> [*]: cancel
    awaiting_confirmation --> [*]: cancel
    confirmed --> [*]: Redis state cleared, row in PostgreSQL
```

The **LLM decides what the user meant**, and **Python decides what is allowed**. For example, `confirm_booking` only persists when the stored state is `awaiting_confirmation`, and every value is validated again at confirmation time.

---

## Data model and why three databases

```mermaid
erDiagram
    documents ||--o{ document_chunks : has
    documents {
        uuid id PK
        varchar file_name
        varchar file_type "pdf|txt (CHECK)"
        bigint file_size
        varchar file_hash UK "SHA-256"
        varchar chunking_strategy "fixed|recursive"
        int chunk_size
        int chunk_overlap
        int total_chunks
        int page_count
        varchar embedding_model
        varchar status "processing|completed|failed (indexed)"
        text error_message
        timestamptz created_at
        timestamptz updated_at
    }
    document_chunks {
        uuid id PK "= Qdrant point id"
        uuid document_id FK "ON DELETE CASCADE, indexed"
        int chunk_index "UNIQUE(document_id, chunk_index)"
        int page_number
        int char_count
        int token_count
        varchar content_hash
        timestamptz created_at
    }
    interview_bookings {
        uuid id PK "booking id"
        varchar full_name
        varchar email "indexed with scheduled_at"
        timestamptz scheduled_at "UNIQUE WHERE status='confirmed'"
        int duration_minutes
        varchar timezone
        varchar status "confirmed|cancelled"
        varchar session_id
        timestamptz created_at
        timestamptz updated_at
    }
```

**Qdrant point** – `id` (= chunk UUID), a 384-d vector, and a payload with `document_id`, `chunk_id`, `chunk_index`, `text`, `file_name`, `page_number`, `chunking_strategy` and `created_at`. A keyword payload index on `document_id` makes filtering fast.

**Redis keys** – `chat:{session_id}:messages` (a LIST of JSON messages, trimmed to `CHAT_MAX_MESSAGES`) and `chat:{session_id}:booking` (the pending booking as JSON). Both share a sliding TTL.

| Store | Holds | Why this store |
|---|---|---|
| **PostgreSQL** | Document metadata, chunk references, confirmed bookings | The system of record. It needs ACID transactions, constraints (unique hash, unique slot) and relational queries. Losing it means losing business data. |
| **Qdrant** | Embeddings + chunk text | Approximate-nearest-neighbour search over vectors with payload filters. PostgreSQL is not built for this. |
| **Redis** | Conversation history, in-progress bookings | Short-lived, per-session, read on every message. Native TTL means abandoned sessions clean themselves up, and losing it only costs context. |

---

## Folder structure

```
palmmind-rag/
├── app/
│   ├── main.py                 # app factory, lifespan, middleware, /health
│   ├── api/
│   │   ├── dependencies.py     # DI wiring (Depends providers)
│   │   └── routes/{documents,chat}.py
│   ├── core/
│   │   ├── config.py           # pydantic-settings
│   │   ├── container.py        # long-lived clients built at startup
│   │   ├── exceptions.py       # AppError hierarchy + handlers
│   │   └── logging.py          # JSON logging
│   ├── db/{base,session,redis,qdrant}.py
│   ├── models/{document,chunk,booking}.py
│   ├── schemas/{common,document,chat,booking}.py
│   ├── repositories/{document,booking}_repository.py
│   ├── services/               # ingestion, extraction, embedding, vector, retrieval,
│   │                           # rag, memory, llm, intent, booking, chat
│   ├── chunking/{base,fixed,recursive,factory}.py
│   ├── prompts/{common,rag,intent,query_rewrite,booking}.py
│   └── utils/{validators,file_utils}.py
├── alembic/                    # async env + 0001_initial_schema
├── tests/                      # unit/, api/, integration/, fakes.py, conftest.py
├── sample_documents/           # company_policy.txt, company_benefits.pdf, prompt_injection_test.txt
├── scripts/                    # docker-entrypoint.sh, generate_sample_pdf.py
├── docs/                       # postman_collection.json, sample_conversation.md, demo_script.md
├── Dockerfile, docker-compose.yml, alembic.ini, pyproject.toml, requirements.txt, .env.example
```

---

## Running with Docker

```bash
cp .env.example .env          # PowerShell: Copy-Item .env.example .env
# edit .env and set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)
docker compose up --build
```

- The API waits for PostgreSQL, Redis and Qdrant to pass their health checks, runs `alembic upgrade head` (with retries), then starts Uvicorn.
- The first start downloads the embedding model (~90 MB) into the `model_cache` volume. Later starts reuse it.
- Swagger UI: <http://localhost:8000/docs> · Health: <http://localhost:8000/health>
- Data persists in the `postgres_data`, `qdrant_data` and `redis_data` volumes. `docker compose down -v` resets everything.

Running migrations by hand:

```bash
docker compose exec api alembic upgrade head
docker compose exec api alembic current
```

---

## Running locally without Docker (Windows PowerShell)

The databases still run in containers. Only the API runs on your machine.

```powershell
# 1. Databases only
docker compose up -d postgres redis qdrant

# 2. Python environment (3.11+)
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
pip install --index-url https://download.pytorch.org/whl/cpu torch   # optional: smaller CPU build
pip install -r requirements.txt

# 3. Configuration: point at localhost
Copy-Item .env.example .env
# In .env set:
#   DATABASE_URL=postgresql+asyncpg://palmmind:change-me@localhost:5432/palmmind
#   REDIS_URL=redis://localhost:6379/0
#   QDRANT_URL=http://localhost:6333
#   GEMINI_API_KEY=<your key>

# 4. Migrate and run
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

On Linux/macOS use `source .venv/bin/activate` and `cp` instead.

---

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `DATABASE_URL` | `postgresql+asyncpg://…@localhost:5432/palmmind` | Async SQLAlchemy URL |
| `DATABASE_POOL_SIZE` / `DATABASE_MAX_OVERFLOW` | 5 / 10 | Connection pool |
| `REDIS_URL` | `redis://localhost:6379/0` | Chat memory |
| `REDIS_SOCKET_TIMEOUT_SECONDS` | 3 | Fail fast when Redis is down |
| `CHAT_HISTORY_TTL_SECONDS` | 86400 | Sliding session expiry |
| `CHAT_MAX_MESSAGES` | 20 | Messages kept per session |
| `CHAT_HISTORY_WINDOW` | 10 | Messages sent to the LLM as context |
| `QDRANT_URL` / `QDRANT_API_KEY` | `http://localhost:6333` / empty | Vector DB |
| `QDRANT_COLLECTION` | `document_chunks` | Created automatically, dimension validated |
| `QDRANT_TIMEOUT_SECONDS` / `QDRANT_UPSERT_BATCH_SIZE` | 10 / 128 | |
| `EMBEDDING_MODEL_NAME` | `sentence-transformers/all-MiniLM-L6-v2` | |
| `EMBEDDING_DIMENSION` | 384 | Must match the model (checked at startup) |
| `EMBEDDING_BATCH_SIZE` / `EMBEDDING_DEVICE` | 32 / `cpu` | |
| `GEMINI_API_KEY` | – | **Required for chat.** Without it, ingestion still works and chat returns 503 |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Any Gemini model with JSON-schema output |
| `LLM_TEMPERATURE` | 0.2 | Answer generation (structured calls use 0) |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` / `LLM_RETRY_BACKOFF_SECONDS` | 30 / 2 / 1 | Timeout, bounded exponential backoff on 429/5xx/timeouts |
| `MAX_UPLOAD_SIZE_MB` | 10 | |
| `DEFAULT_CHUNK_SIZE` / `DEFAULT_CHUNK_OVERLAP` / `MAX_CHUNK_SIZE` | 500 / 50 / 2000 | Characters |
| `RETRIEVAL_TOP_K` | 5 | |
| `RETRIEVAL_SCORE_THRESHOLD` | 0.35 | Minimum cosine similarity |
| `DEFAULT_TIMEZONE` | `Asia/Kathmandu` | Used to interpret booking dates and times |
| `INTERVIEW_SLOT_MINUTES` | 30 | Slot length and alignment |
| `BUSINESS_HOURS_START` / `BUSINESS_HOURS_END` | 9 / 18 | |
| `BOOKING_MAX_DAYS_AHEAD` | 90 | |
| `LOG_LEVEL` / `LOG_JSON` | INFO / true | |

---

## API documentation

All errors share one shape:

```json
{ "success": false, "error": { "code": "duplicate_document", "message": "...", "details": {} } }
```

| Status | Codes |
|---|---|
| 409 | `duplicate_document` |
| 413 | `file_too_large` |
| 422 | `validation_error`, `invalid_file`, `empty_document`, `invalid_chunking_parameters`, `token_limit_exceeded` |
| 500 | `ingestion_failed`, `embedding_failed`, `internal_error` |
| 503 | `llm_unavailable`, `vector_store_unavailable`, `database_unavailable` |

### `POST /api/v1/documents/ingest` (multipart/form-data)

| Field | Type | Default | Rules |
|---|---|---|---|
| `file` | file | required | `.pdf` or `.txt`, ≤ `MAX_UPLOAD_SIZE_MB` |
| `chunking_strategy` | `fixed` \| `recursive` | `recursive` | |
| `chunk_size` | int | 500 | 50 – 2000 characters |
| `chunk_overlap` | int | 50 | 0 ≤ overlap < chunk_size |

```bash
curl -X POST http://localhost:8000/api/v1/documents/ingest \
  -F "file=@sample_documents/company_policy.txt;type=text/plain" \
  -F "chunking_strategy=recursive" -F "chunk_size=500" -F "chunk_overlap=50"
```

PowerShell (`curl.exe`, not the `curl` alias):

```powershell
curl.exe -X POST http://localhost:8000/api/v1/documents/ingest `
  -F "file=@sample_documents/company_benefits.pdf;type=application/pdf" `
  -F "chunking_strategy=fixed" -F "chunk_size=400" -F "chunk_overlap=40"
```

Response `201`:

```json
{
  "success": true,
  "message": "Document ingested successfully",
  "data": {
    "document_id": "550e8400-e29b-41d4-a716-446655440000",
    "file_name": "company_policy.txt",
    "file_type": "txt",
    "file_size": 2990,
    "chunking_strategy": "recursive",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "total_chunks": 8,
    "page_count": null,
    "embedding_model": "all-MiniLM-L6-v2",
    "status": "completed"
  }
}
```

### `POST /api/v1/chat` (application/json)

```json
{ "session_id": null, "message": "What is the company's recruitment policy?", "document_ids": null }
```

```bash
curl -X POST http://localhost:8000/api/v1/chat -H "Content-Type: application/json" \
  -d '{"session_id": null, "message": "What is the company'\''s recruitment policy?"}'
```

PowerShell:

```powershell
$r = Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/chat -ContentType "application/json" `
  -Body (@{ session_id = $null; message = "What is the company's leave policy?" } | ConvertTo-Json)
$r.answer
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/v1/chat -ContentType "application/json" `
  -Body (@{ session_id = $r.session_id; message = "Can I carry them forward?" } | ConvertTo-Json)
```

Response `200`:

```json
{
  "success": true,
  "session_id": "1f0c6c7e-8a4e-4a53-9b0e-0c1f3d2b8f11",
  "intent": "document_query",
  "answer": "The recruitment process consists of three stages: HR screening, a technical interview and a final interview with the hiring manager [1].",
  "sources": [
    {
      "document_id": "550e8400-e29b-41d4-a716-446655440000",
      "file_name": "company_policy.txt",
      "page_number": null,
      "chunk_index": 7,
      "similarity_score": 0.71
    }
  ],
  "booking": null,
  "memory_available": true
}
```

During booking, `booking` describes the state:

```json
"booking": {
  "status": "awaiting_confirmation",
  "booking_id": null,
  "full_name": "Prabhat Kumar Sardar",
  "email": "prabhat@example.com",
  "date": "2026-12-23",
  "time": "11:00:00",
  "timezone": "Asia/Kathmandu",
  "missing_fields": []
}
```

`status` can be `collecting`, `awaiting_confirmation`, `confirmed` (with `booking_id`), `cancelled` or `duplicate`.

A full example conversation is in [docs/sample_conversation.md](docs/sample_conversation.md).

### Swagger

Open <http://localhost:8000/docs>, expand an endpoint, click **Try it out**, fill in the form (choose a file for ingestion), then **Execute**. To continue a conversation, copy the `session_id` from a response into the next request body.

### Postman

Import `docs/postman_collection.json`. A collection-level test script stores `session_id` and `document_id` automatically, so you can run requests 1 → 11 in order.

---

## Testing

```bash
pytest                         # unit + API tests (in-process fakes, no services needed)
pytest -m model                # loads the real all-MiniLM-L6-v2 model
pytest -m integration          # real PostgreSQL/Redis/Qdrant (see below)
ruff check . && ruff format --check .
mypy app
```

The default suite needs no running services. It uses the same SQLAlchemy models on SQLite, **fakeredis**, **Qdrant's in-memory mode** (the same client API), a deterministic hashing embedder, and a scripted fake LLM, so it never calls Gemini.

Integration tests (real databases):

```powershell
docker compose up -d postgres redis qdrant
$env:DATABASE_URL="postgresql+asyncpg://palmmind:change-me@localhost:5432/palmmind"; alembic upgrade head
$env:INTEGRATION_DATABASE_URL=$env:DATABASE_URL
$env:INTEGRATION_REDIS_URL="redis://localhost:6379/15"
$env:INTEGRATION_QDRANT_URL="http://localhost:6333"
pytest -m integration
```

**Verification status at submission:** 105 tests passed (the unit and API suites plus 3 real-model tests). Ruff lint and format are clean, `mypy --strict` reports no issues, and the Alembic migration upgrades, downgrades and shows no drift (`alembic check`). The PostgreSQL DDL was generated offline. A real-model retrieval smoke test scored relevant questions 0.51–0.79 and off-topic ones 0.08–0.12, so the 0.35 threshold leaves a clear margin. **Not run in the build environment:** `docker compose up`, the 4 integration tests against real PostgreSQL/Redis/Qdrant, and live Gemini calls (no API key; the LLM was mocked).

Coverage map: valid PDF/TXT, invalid type, fake PDF, empty file, oversized file, duplicate, both chunkers, invalid parameters, token limit, embedding de-duplication, vector-store failure rollback, DB failure after upsert (orphan cleanup), relevant/irrelevant retrieval, citations, multi-turn rewrite, session isolation, TTL expiry and trimming, Redis outage, LLM failure, prompt-injection delimiting, the booking flow across messages and in one message, invalid email, past date or time, relative-date calendar, ambiguity, corrections, confirmation rules, cancellation, duplicates, slot conflicts, concurrent confirmations, and DB failure that never claims success.

---

## Design decisions and trade-offs

- **No framework chains.** Every RAG step is a small, explicit service, which keeps it easy to debug and explain.
- **One structured LLM call for intent + extraction**, plus a rewrite call only for follow-up document questions. This is cheaper and faster than separate calls for each step.
- **Deterministic booking replies.** Booking messages report verified facts (what is stored, what is missing, whether the DB commit succeeded) from templates in `app/prompts/booking.py`. Letting the LLM phrase them could produce a "your booking is confirmed" before persistence. The LLM is still used to *understand* every booking message.
- **Calendar in the intent prompt.** The prompt includes the next 14 dates with their weekdays, so the model looks up "next Monday" instead of doing date arithmetic. Python then validates the result.
- **"Not found" without calling the LLM.** If nothing passes the similarity threshold, the model is not called, which is the strongest guard against hallucination.
- **Consistency across PostgreSQL and Qdrant** without distributed transactions: the record is created first as `processing`, then vectors are written, then the record is marked `completed`. On failure the vectors are deleted and the record is marked `failed`. Retrieval also drops hits from documents that are not `completed`, and a failed document can be re-uploaded.
- **Chunk text lives only in Qdrant.** PostgreSQL keeps references and hashes (normalised, so large text is not duplicated). The trade-off is that re-indexing needs the original file.
- **Slot conflicts** are enforced by a partial unique index (`scheduled_at WHERE status='confirmed'`) and fixed slot boundaries, which turns "no overlap" into "no duplicate start time" that the database can enforce. **Duplicate-email** checks are serialised with `pg_advisory_xact_lock`.
- **Graceful degradation.** If Redis is down, chat still answers (`memory_available: false`). Without `GEMINI_API_KEY`, ingestion still works.
- **CPU-bound work off the event loop**: PDF parsing, tokenisation and embedding run in `asyncio.to_thread`.

## Known limitations and future improvements

- Scanned PDFs without a text layer are rejected (no OCR). A future version could add Tesseract.
- Ingestion is synchronous within the request. Very large files would be better handled by a task queue (Celery/RQ/Arq) with a status endpoint.
- Character-based chunk sizes with a token guard; a token-based splitter would pack chunks more tightly.
- No authentication or rate limiting (out of scope); `session_id` is effectively a bearer token.
- Dense retrieval only; hybrid BM25 + vectors and a cross-encoder re-ranker would improve recall and precision.
- Bookings cannot be cancelled after confirmation through chat (only pending bookings). Email notifications and calendar invites are not implemented.
- Answers are not streamed (SSE could be added).
- Gemini's free tier has rate limits; retries handle short bursts only.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Chat returns `503 llm_unavailable` "GEMINI_API_KEY is not configured" | Set `GEMINI_API_KEY` in `.env`, then `docker compose up -d --force-recreate api` |
| `503 llm_unavailable` with a key set | Rate limit or bad model name: check `GEMINI_MODEL` and the API logs |
| API container restarts on start | `docker compose logs api`. Usually Postgres credentials in `.env` don't match an existing volume: `docker compose down -v` |
| `Collection ... has size=…` at startup | The collection was created with another model. Delete it or change `QDRANT_COLLECTION` |
| Every question gets "couldn't find information" | Lower `RETRIEVAL_SCORE_THRESHOLD` (e.g. 0.25), and check that ingestion returned `completed` |
| `token_limit_exceeded` on upload | Use a smaller `chunk_size` (≤ 1000 characters is safe for most text) |
| First start is slow | The model downloads once into the `model_cache` volume |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `curl` in PowerShell behaves oddly | Use `curl.exe` or `Invoke-RestMethod` |
| Port 5432/6379/6333 already in use | Stop the local service or change the host port in `docker-compose.yml` |
