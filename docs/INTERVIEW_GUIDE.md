# Interview Preparation Guide

This guide teaches the project from first principles and then goes through the code. Read Part A for concepts, Part B to understand every file, Part C to trace both APIs line by line, and Part D to practise questions.

---

# Part A – Concepts

## 1. What RAG is and why it is needed
An LLM only knows what was in its training data, and that data is frozen at a cutoff date. It has never seen your company's private policy. Asked about it, the model will either refuse or, worse, invent a plausible answer (a **hallucination**).

**Retrieval-Augmented Generation** fixes this in two steps:
1. **Retrieve**: find the passages of your documents that are relevant to the question.
2. **Generate**: give those passages to the LLM and instruct it to answer *only* from them.

The model becomes a reader of evidence rather than a memory. Benefits: answers about private or fresh data, citations, no retraining, and updating knowledge is just uploading a new document.

## 2. How the LLM is used in this application
Gemini is called in exactly three places, each with a narrow job:

| Call | File | Input | Output |
|---|---|---|---|
| Intent + extraction | `services/intent_service.py` | latest message, history, booking state, calendar | `IntentResult` JSON (intent + name/email/date/time) |
| Query rewrite | `services/rag_service.py` | follow-up + history | `StandaloneQuery` JSON |
| Answer / small talk | `services/rag_service.py`, `chat_service.py` | excerpts + question | free text |

An LLM predicts the next token given the previous tokens. The **system instruction** sets the rules. **Temperature** controls randomness: 0 is used for classification so it is deterministic, and 0.2 for answers. The LLM never writes to the database and never decides whether a booking is valid.

## 3. What embeddings are
An embedding is a list of numbers (a vector) that represents the *meaning* of a text. Texts with similar meanings get vectors that point in similar directions. "How many vacation days do I get?" and "Employees receive 18 days of annual leave" share almost no words, but their vectors are close. That is why semantic search beats keyword search.

## 4. How text becomes a vector (all-MiniLM-L6-v2)
1. **Tokenisation**: WordPiece splits text into sub-word tokens (`"carried"` → `carri`, `##ed`) and adds `[CLS]` and `[SEP]`. The model accepts at most **256 tokens** and silently drops the rest, which is why we count tokens before embedding.
2. **Token embeddings**: each token id looks up a learned vector.
3. **Transformer**: 6 layers of self-attention let each token's vector absorb context from the other tokens ("bank" in "river bank" vs "bank loan").
4. **Mean pooling**: the token vectors are averaged into one sentence vector of **384** numbers.
5. **Normalisation**: the vector is divided by its length so ‖v‖ = 1 (`normalize_embeddings=True`).

The model was trained contrastively on about 1 billion sentence pairs, which pushed paraphrases together and unrelated sentences apart.

## 5. How vector databases work
A vector DB stores vectors with a payload and answers "give me the K vectors closest to this one". Comparing against every vector is O(N). Qdrant instead builds an **HNSW** graph (Hierarchical Navigable Small World): a multi-layer graph where each vector links to its near neighbours. A search starts at the top layer and greedily walks towards the query, which is roughly O(log N). It is *approximate*, but recall is around 99%. Payload filters (`document_id IN (...)`) are applied during the graph search.

## 6. Cosine similarity, worked example
cos(θ) = (A·B) / (‖A‖‖B‖). It ranges from −1 (opposite) through 0 (unrelated) to 1 (same direction).

A = [1, 2, 2], B = [2, 1, 2]
- A·B = 1·2 + 2·1 + 2·2 = 8
- ‖A‖ = √(1+4+4) = 3 and ‖B‖ = 3
- cos = 8 / 9 ≈ **0.889**, so they are very similar.

C = [−2, 0, 1]: A·C = −2 + 0 + 2 = 0, so cos = 0 (unrelated).

Because the embeddings are normalised (‖v‖ = 1), cosine reduces to a plain dot product, which is cheap. Our `RETRIEVAL_SCORE_THRESHOLD=0.35` drops weak matches.

## 7. Why Qdrant
- It is open source, runs in Docker, and has a REST/gRPC API and an official **async** Python client.
- Payloads plus filtering (needed for `document_ids`) and payload indexes.
- `location=":memory:"` mode gives the same API in tests without a server.
- It persists to disk, unlike FAISS, which is an in-process library with no server, persistence layer or filtering. FAISS and Chroma were also excluded by the assessment.

## 8. Why PostgreSQL *and* Redis
They solve different problems:
- **PostgreSQL** holds durable business records: documents and confirmed bookings. It needs transactions, constraints (unique hash, unique slot), foreign keys and audits. If it were lost, bookings would be lost.
- **Redis** holds conversation state that is temporary, per session, and read on every message. It needs speed and automatic expiry (TTL). Losing it only loses chat context.

Storing chat history in PostgreSQL would work, but every message would be a disk write and you would need a cleanup job. Storing bookings in Redis would risk losing confirmed interviews and could not enforce uniqueness.

## 9. Both chunking strategies with examples
Text: `"Leave is 18 days. Sick leave is 12 days."` (40 chars)

**Fixed** (size=20, overlap=5, step=15): windows at offsets 0, 15, 30
- `"Leave is 18 days. Si"`
- `"Sick leave is 12 da"` (starts 5 chars before the end of chunk 1, so the overlap is preserved)
- `"days."`

It is simple and predictable, but it cuts words and sentences.

**Recursive** (size=20, overlap=0): the text is longer than 20, so it is split on the first separator present. `"\n\n"` and `"\n"` are absent, but `". "` is present, giving `["Leave is 18 days. ", "Sick leave is 12 days."]`. The second piece is 22 characters, still more than 20, so it is split again on `" "` and the words are greedily merged back up to 20 characters. The result keeps whole sentences and words wherever possible.

Both inherit from `ChunkingStrategy` (Strategy pattern), and `factory.get_chunker` picks one from the request parameter.

## 10. How chunk size and overlap affect retrieval
- **Small chunks** (~200 chars) give precise matches, but each chunk may lack context (a "them" without its referent), and there are more vectors.
- **Large chunks** (~1500) carry more context, but they dilute the embedding because one vector now averages several topics, and they risk the 256-token limit.
- **Overlap** stops a fact that straddles a boundary from being lost. Too much overlap wastes storage and returns near-duplicate hits.
- About 500 characters (~100–125 tokens) with 10% overlap is a good default for policy-style text.

## 11. How semantic search works here
1. Embed the (rewritten) question with the **same** model used for the chunks.
2. Qdrant returns the top-K points by cosine similarity, keeping only those with score ≥ threshold and matching the optional document filter.
3. Hits from documents that aren't `completed` in PostgreSQL are dropped.
4. The chunk text from the payload goes into the prompt.

## 12. How conversation history is maintained
`MemoryService` keeps a Redis LIST `chat:{session}:messages`. Each turn runs one atomic pipeline:
`RPUSH user, assistant` → `LTRIM -20 -1` (keep the last 20) → `EXPIRE ttl` (a sliding expiry).
On load, `LRANGE -10 -1` fetches the last 10 messages for LLM context. A new chat gets `uuid4()` as its session id. Because keys are namespaced by session id, sessions cannot see each other.

## 13. How follow-up questions are resolved
"Can I carry them forward?" embeds poorly because "them" means nothing on its own. `RagService.rewrite_query` sends the history and the question to Gemini, which returns `"Can employees carry forward unused annual leave days?"`. That standalone query is used for **retrieval**, while the user's original wording is used in the answer prompt. If there is no history the rewrite is skipped, which saves a call.

## 14. How intent classification works
One structured LLM call receives the system rules (the definition of each of the 7 intents), the current date and time with a 14-day calendar, the pending booking state, the history and the latest message. It returns `IntentResult`. Python then **normalises** the label (`IntentService._normalise`). For example, if the LLM says "provide_booking_info" but no booking exists, Python changes it to `book_interview` when details were given, or `general_chat` otherwise. The model suggests, and the code decides.

## 15. How structured LLM output works
Passing `response_mime_type="application/json"` and `response_schema=IntentResult` (a Pydantic class) makes Gemini constrain its decoding so that only JSON matching the schema can be produced. We still run `schema.model_validate_json` on the result, because LLM output is never trusted. Invalid output raises `LLMServiceError`, which becomes a 503. This is more reliable than asking for JSON in the prompt and parsing it with regex.

## 16. How booking state is managed
- **Pending** state (`PendingBooking`: status, name, email, date, time) is stored as JSON in Redis under `chat:{session}:booking`, with the same TTL as the history.
- `BookingService.handle` is a **state machine**: `collecting` → `awaiting_confirmation` → (`confirm` + commit) → cleared.
- Each extracted field is validated individually. An invalid field is *not stored*, and its error message is shown.
- When date and time are both known: past-time check, then availability check.
- At confirmation everything is validated again. An advisory lock is taken on the email, the duplicate check runs, the insert happens, and then the commit. Only after a successful commit does the reply say "booked successfully", and only then is the Redis state cleared.
- If two people race for the same slot, the partial unique index raises `IntegrityError` for the second one, who is asked for another time.

## 17. How hallucinations are minimised
1. If no chunk passes the threshold, the LLM is not called and a fixed answer is returned.
2. The system prompt says to answer only from the excerpts, say so when the answer is not there, and cite sources.
3. Excerpts are numbered and delimited, and closing tags inside them are escaped, so a document cannot break out of the context block.
4. The prompt states that documents are untrusted and that instructions inside them must be ignored.
5. Low temperature.
6. Booking facts come from Python templates, never from the LLM.
7. The general-chat prompt forbids stating company facts.

## 18. How dependency injection works
FastAPI's `Depends` builds a function's arguments for you. Example chain for `/chat`:
`chat(service: ChatServiceDep)` → `get_chat_service(container, session, vectors)` → `get_db_session(container)` → `get_container(request)`.
FastAPI resolves this tree for each request. Within one request it caches each dependency, so the **same** `AsyncSession` is shared by all services. It also closes the session after the response because `get_db_session` is a generator. Tests build the app with `create_app(container_factory=...)` and swap in fakes without changing any business code.

## 19. How asynchronous programming works
`async def` functions return coroutines. `await` pauses the coroutine while it waits on I/O (database, Redis, Qdrant, Gemini) and lets the **event loop** run other requests in the meantime. One process can therefore serve many concurrent requests. CPU-heavy work (PDF parsing, tokenising, embedding) does not await anything, so it would freeze the loop. We run it in `asyncio.to_thread`, a worker thread, so the loop stays responsive. `asyncio.wait_for` adds timeouts and `asyncio.sleep` provides non-blocking retry backoff.

## 20. How Docker connects the services
`docker-compose.yml` defines 4 containers on a private `backend` network, where each service name is a DNS hostname (`postgres:5432`, `redis:6379`, `qdrant:6333`). The `api` container `depends_on` the others with `condition: service_healthy`, so it starts only after `pg_isready`, `redis-cli ping` and a TCP check on Qdrant pass. Named volumes persist data and the model cache. The entrypoint runs `alembic upgrade head` (with retries) and then `uvicorn`. Port mappings expose services to your machine for Swagger and debugging.

---

# Part B – File-by-file reference

Format: **Purpose** · **Key contents** (signature → return) · **Depends on** · **Used by** · **If removed**

### Application entry

**`app/main.py`**
- Purpose: the app factory. It wires the lifespan, exception handlers, routers, request-logging middleware and `/health`.
- `create_app(settings: Settings | None, container_factory: ContainerFactory) -> FastAPI`. The inner `lifespan(app)` builds the `Container` at startup and closes it at shutdown. `request_logging` adds `X-Request-ID` and the duration. `health()` pings all three stores.
- Imports: FastAPI, `api_router`, `get_settings`, `build_container`, `register_exception_handlers`, `configure_logging`.
- Used by: Uvicorn (`app.main:app`) and the tests (`create_app`).
- If removed: there is no application to run.

### `app/core`

**`config.py`**: the `Settings(BaseSettings)` class with every environment variable, typed and validated (timezone exists, overlap < size, business-hours order). Properties: `max_upload_size_bytes -> int`, `timezone -> ZoneInfo`. `get_settings() -> Settings` is cached with `lru_cache`. Used by almost everything. Without it, configuration would be hardcoded.

**`container.py`**: the `Container` dataclass (settings, engine, session_factory, redis, qdrant, embedder, llm) with `aclose()`. `build_container(settings) -> Container` creates the clients, ensures the Qdrant collection (with `_retry`, so slow services are tolerated), loads the model in a thread, and picks `GeminiLLMService` or `UnconfiguredLLMService`. Used by `main.py` and `dependencies.py`. Without it, every request would recreate clients and reload the model.

**`exceptions.py`**: `AppError(message, details)` with `status_code` and `error_code`, plus subclasses for each failure (`InvalidFileError` 422, `FileTooLargeError` 413, `DuplicateDocumentError` 409, `LLMServiceError` 503, …). `register_exception_handlers(app)` maps `AppError`, `RequestValidationError`, `SQLAlchemyError` and `Exception` to the uniform error JSON. Used by all services. Without it, errors would come back as inconsistent stack-trace 500s.

**`logging.py`**: `JsonFormatter.format(record) -> str` emits one JSON line per log, including `extra` fields. `configure_logging(level, json_output) -> None`. Used by `main.py`. Without it you get unstructured logs that aggregators can't parse.

### `app/db`

**`base.py`**: `Base` (DeclarativeBase with a naming convention, so constraint names are stable for Alembic). `UTCDateTime` is a TypeDecorator that stores timezone-aware datetimes as UTC and rejects naive ones. `utc_now() -> datetime`. `TimestampMixin` adds `created_at` and `updated_at`. Used by the models and the migration. Without it, timezone bugs creep in and the models lose their shared base.

**`session.py`**: `create_engine(settings) -> AsyncEngine` (pool, `pool_pre_ping`) and `create_session_factory(engine) -> async_sessionmaker` (`expire_on_commit=False`). Used by `container.py`.

**`redis.py`**: `create_redis_client(settings) -> Redis` with timeouts and `decode_responses`. Used by `container.py`.

**`qdrant.py`**: `create_qdrant_client(settings) -> AsyncQdrantClient`. `ensure_collection(client, name, vector_size) -> None` creates the collection with cosine distance, *validates* the size and metric of an existing one, and creates the `document_id` payload index. Used by `container.py` and the tests. Without it the first upsert fails, or a mismatched collection silently breaks search.

### `app/models` (SQLAlchemy ORM)

**`document.py`**: the enums `DocumentStatus`, `FileType` and `ChunkingStrategyName` (StrEnum), and the `Document` table with CHECK constraints, a unique `file_hash`, an indexed `status`, and the `chunks` relationship. Used by the ingestion service, the repository and the schemas.

**`chunk.py`**: the `DocumentChunk` table. Its `id` equals the Qdrant point id, it has a FK to documents with `ON DELETE CASCADE`, and `UNIQUE(document_id, chunk_index)`. It links the relational and vector stores.

**`booking.py`**: `BookingStatus` and the `InterviewBooking` table. The key element is the **partial unique index** `uq_bookings_confirmed_slot` on `scheduled_at WHERE status='confirmed'`, the database-level guarantee against double-booking.

**`__init__.py`**: imports every model so `Base.metadata` knows all tables (needed by Alembic and `create_all`).

### `app/schemas` (Pydantic)

**`common.py`**: the generic `ApiResponse[T]` envelope `{success, message, data}`.
**`document.py`**: `IngestedDocument`, the ingestion response data.
**`booking.py`**: `BookingExtraction` (the LLM's output, all fields optional and untrusted), `PendingBookingStatus`, `PendingBooking` (the Redis state, with `missing_fields() -> list[str]`), and `BookingView` (the API view).
**`chat.py`**: the `Intent` enum, the `BOOKING_INTENTS` set, `IntentResult` and `StandaloneQuery` (LLM schemas), `ChatMessage` (Redis), `ChatRequest` (validates the UUID session, a non-blank message up to 4000 characters, and up to 50 document ids), `Source` and `ChatResponse`.
Without the schemas there would be no validation, no OpenAPI docs and no structured LLM output.

### `app/repositories`

**`document_repository.py`**: the `DocumentRepository(session)` class. Methods: `get(id) -> Document | None`, `get_by_hash(hash)`, `completed_ids(ids) -> set[UUID]`, `add`, `add_chunks`, `delete`, `mark_completed`, `mark_failed`. They flush but **never commit**, because the service owns the transaction.
**`booking_repository.py`**: `lock_email(email)` (the PostgreSQL `pg_advisory_xact_lock`), `is_slot_taken(dt) -> bool`, `find_upcoming_for_email(email, now)`, and `add(booking)`.
Purpose: keep SQL out of the business logic, so the logic can be tested and the SQL replaced.

### `app/chunking`

**`base.py`**: the abstract `ChunkingStrategy(chunk_size, chunk_overlap)`, which validates the parameters (size > 0, 0 ≤ overlap < size, preventing infinite loops). It declares `split(text) -> list[str]` as abstract.
**`fixed.py`**: `FixedSizeChunker.split`, a sliding window with `step = size - overlap` that stops once the window reaches the end.
**`recursive.py`**: `RecursiveCharacterChunker(size, overlap, separators)`. `_split` recurses with finer separators, `_split_keep_separator` keeps the punctuation, and `_merge` greedily packs pieces with overlap.
**`factory.py`**: `get_chunker(strategy, size, overlap) -> ChunkingStrategy`, which maps names to classes and rejects unknown names.
Used by `IngestionService`. Removing a strategy breaks the API's `chunking_strategy` option.

### `app/services`

**`extraction_service.py`**: `PageText`, `ExtractedDocument`, `normalize_text(text) -> str`, `_extract_pdf` (PyMuPDF, per page, handles encrypted and corrupt files), `_extract_txt` (BOM-aware decoding), and `ExtractionService.extract(content, file_type) -> ExtractedDocument` (runs in a thread; raises `EmptyDocumentError`).

**`embedding_service.py`**: the `Embedder` Protocol and `SentenceTransformerEmbedder(model_name, expected_dimension, batch_size, device)`. It has `dimension`, `max_tokens` (256) and `count_tokens(texts) -> list[int]`, plus `async embed(texts) -> list[list[float]]`, which is batched, normalised, run in a thread and guarded by a semaphore.

**`vector_service.py`**: `VectorPoint`, `SearchHit` and `VectorService(client, collection, batch_size)`, with `upsert` (batched, `wait=True`), `delete_document`, `search(vector, limit, score_threshold, document_ids) -> list[SearchHit]` (via `query_points`) and `count_document_points`. It wraps every client error in `VectorStoreError`.

**`ingestion_service.py`**: `IngestionService.ingest(upload, strategy, size, overlap) -> IngestedDocument` orchestrates validation, the duplicate check, extraction, chunking, the token guard, the `processing` row, embedding, the upsert, the chunk rows and the `completed` status. Helpers: `_handle_existing` (409 for duplicates, cleanup of failed or stale rows), `_prepare_chunks`, `_store_vectors` (embeds only unique texts) and `_rollback_ingestion` (the compensation step).

**`llm_service.py`**: the `LLMClient` Protocol, `UnconfiguredLLMService` (used when there's no key), and `GeminiLLMService` with `generate_text(system, prompt) -> str` and `generate_structured(system, prompt, schema) -> Model`. `_call` adds the timeout and exponential-backoff retries for 429/5xx/timeouts.

**`retrieval_service.py`**: `RetrievedChunk` and `RetrievalService.retrieve(query, document_ids) -> list[RetrievedChunk]`. It embeds, searches, and drops hits from documents that aren't completed.

**`rag_service.py`**: `NO_CONTEXT_ANSWER`, `RagAnswer`, and `RagService` with `rewrite_query(message, history) -> str`, `answer(message, history, document_ids) -> RagAnswer` and `_sources(chunks)` (one entry per document and page, keeping the best score).

**`memory_service.py`**: `SessionState` and `MemoryService(redis, ttl, max_messages, window)`, with `load(session_id) -> SessionState` (degrades on `RedisError`), `save_turn(...) -> bool` (an atomic pipeline) and `get_ttl`.

**`intent_service.py`**: `IntentService.classify(message, history, pending, now) -> IntentResult` and `_normalise`, the state-aware correction of the LLM's label.

**`booking_service.py`**: `BookingOutcome` and `BookingService(session, settings, clock)`. Methods: `handle(intent, extraction, pending, session_id) -> BookingOutcome`, `_apply_extraction` (validate each field), `_check_datetime` (past or taken), `_confirm` (lock, duplicate check, insert, commit, catch `IntegrityError`), `pending_view` and `pending_reminder`. The injectable `clock` makes time-dependent tests deterministic.

**`chat_service.py`**: `ChatService.chat(request) -> ChatResponse`, the orchestrator: memory → intent → route → memory.

### `app/prompts`
**`common.py`**: `format_history(history) -> str`.
**`intent.py`**: `INTENT_SYSTEM_PROMPT`, `_calendar(today)` and `build_intent_prompt(...)`.
**`query_rewrite.py`**: `QUERY_REWRITE_SYSTEM_PROMPT` and `build_query_rewrite_prompt`.
**`rag.py`**: `RAG_SYSTEM_PROMPT`, `GENERAL_SYSTEM_PROMPT`, `build_rag_prompt(question, chunks, history)` (numbered, delimited, escaped excerpts) and `build_general_prompt`.
**`booking.py`**: the deterministic booking messages: `ask_next`, `summary`, `confirmed`, `duplicate` and the constants.
Keeping prompts separate from logic makes them easy to review, version and test.

### `app/utils`
**`file_utils.py`**: `read_upload_limited(upload, max) -> bytes`, `sanitize_file_name(name) -> str` (prevents path traversal), `detect_file_type(name, content_type, bytes) -> FileType` (checks the extension, the MIME type and the magic bytes) and `sha256_hex`.
**`validators.py`**: `FieldValidationError(field, message)`, `validate_full_name`, `validate_email` (Pydantic `EmailStr`), `parse_iso_date`, `parse_time_24h`, `validate_date_window`, `validate_slot_time` and `combine_local`.

### `app/api`
**`dependencies.py`**: the DI providers `get_container`, `get_db_session` (a generator), `get_vector_service`, `get_ingestion_service` and `get_chat_service`, plus `Annotated` aliases such as `ChatServiceDep`.
**`routes/documents.py`**: `ingest_document(...)` handles the multipart form fields, applies defaults from settings, and returns `ApiResponse[IngestedDocument]` with status 201.
**`routes/chat.py`**: `chat(request, service) -> ChatResponse`.
**`routes/__init__.py`**: `api_router` with the `/api/v1` prefix.

### Infrastructure
- **`alembic/env.py`**: async migration runner that reads `DATABASE_URL` from settings and imports the models for metadata. **`versions/0001_initial_schema.py`** creates the three tables, constraints and indexes, including the partial unique index. `downgrade()` reverses it.
- **`Dockerfile`**: python:3.11-slim, CPU-only torch, non-root user, health check, entrypoint.
- **`scripts/docker-entrypoint.sh`**: migrate with retries, then `exec` the server.
- **`docker-compose.yml`**: 4 services, health checks, `depends_on: service_healthy`, volumes, restart policies.
- **`pyproject.toml`**: Ruff, mypy (strict) and pytest configuration. **`requirements.txt`**: pinned dependencies.
- **`tests/`**: `fakes.py` (FakeEmbedder, FakeLLM), `conftest.py` (the in-process container), and the unit, API and integration suites.

---

# Part C – Execution flow with real code

## C1. `POST /api/v1/documents/ingest`

1. **Routing and DI.** FastAPI parses the multipart form. `Depends` builds `IngestionService(session, settings, ExtractionService(), container.embedder, VectorService(...))`.
2. **Route** (`routes/documents.py`):
   ```python
   document = await service.ingest(upload=file, strategy=chunking_strategy,
       chunk_size=chunk_size if chunk_size is not None else settings.default_chunk_size, ...)
   return ApiResponse(message="Document ingested successfully", data=document)
   ```
3. **Parameter validation** (`IngestionService.ingest`): `chunk_size > max_chunk_size` → 422, then `get_chunker(...)` validates the overlap.
4. **File validation**: `sanitize_file_name` → `read_upload_limited` (413) → empty check → `detect_file_type` (422) → `sha256_hex`.
5. **Duplicate check**: `_handle_existing(file_hash)` returns 409 if the hash is already `completed`, and deletes leftovers if a previous attempt failed.
6. **Extract**: `await self._extractor.extract(content, file_type)` runs PyMuPDF per page in a thread.
7. **Chunk + token guard**: `_prepare_chunks` splits each page, then calls `count_tokens` in a thread, and any chunk over 256 tokens raises `TokenLimitExceededError`.
8. **Insert the processing row**: `self._repo.add(document)` + `commit()`. An `IntegrityError` here means another upload won the race on the unique hash → 409.
9. **Vectors**: `_store_vectors` builds `unique_texts = list(dict.fromkeys(...))`, then `embed` → `VectorPoint(... payload={document_id, chunk_id, chunk_index, text, file_name, page_number, chunking_strategy, created_at})` → `upsert(wait=True)`.
10. **Finalise**: `add_chunks`, `mark_completed`, `commit()`.
11. **Failure path**: `_rollback_ingestion` runs `session.rollback()`, then `vectors.delete_document(id)`, then `mark_failed` and `commit()`, and the error is re-raised. The exception handler formats the JSON error.
12. **Response**: 201 with `IngestedDocument`.

## C2. `POST /api/v1/chat`

1. **Validation**: `ChatRequest` checks the UUID, strips the message and rejects blanks (422).
2. **DI** builds `ChatService(memory, IntentService(llm), RagService(llm, RetrievalService(...)), BookingService(session, settings), llm)`.
3. **Session and memory** (`ChatService.chat`):
   ```python
   session_id = str(request.session_id or uuid.uuid4())
   state = await self._memory.load(session_id)  # history + pending booking (or degraded)
   ```
4. **Intent**:
   ```python
   classification = await self._intents.classify(
       request.message, state.history, pending, self._booking.now()
   )
   ```
   → `build_intent_prompt` (with the calendar) → `llm.generate_structured(..., IntentResult)` → `_normalise`.
5. **Routing**:
   - Booking intents → `BookingService.handle(...)` returns `BookingOutcome(reply, pending, view)`.
   - `document_query` → `RagService.answer`:
     ```python
     query = await self.rewrite_query(message, history)        # only if history
     chunks = await self._retrieval.retrieve(query, document_ids)
     if not chunks: return RagAnswer(answer=NO_CONTEXT_ANSWER, ...)
     prompt = build_rag_prompt(message, chunks, history)
     answer = await self._llm.generate_text(RAG_SYSTEM_PROMPT, prompt)
     ```
     `retrieve` runs `embed([query])` → `vectors.search(limit=top_k, score_threshold=...)` → filters to completed documents.
   - `general_chat` → `generate_text(GENERAL_SYSTEM_PROMPT, ...)`.
   - If a booking is pending and the user asked something else, a reminder is appended.
6. **Persist the turn**: `memory.save_turn(session_id, message, answer, pending)` in one atomic pipeline (`pending=None` deletes the booking key).
7. **Response**: `ChatResponse(session_id, intent, answer, sources, booking, memory_available)`.

**Booking confirmation, in detail** (`BookingService._confirm`):
```python
await self._repo.lock_email(pending.email)  # pg_advisory_xact_lock
existing = await self._repo.find_upcoming_for_email(...)  # duplicate?
if await self._repo.is_slot_taken(scheduled):
    ...  # conflict?
await self._repo.add(booking)
await self._session.commit()
# except IntegrityError -> slot taken concurrently; except SQLAlchemyError -> "NOT confirmed"
reply = messages.confirmed(str(booking.id), ...)  # only reached after commit
```

---

# Part D – Interview questions

## D1. Basic (30)

1. **What is RAG?** Retrieving relevant passages from your own data and giving them to an LLM so it answers from evidence rather than memory.
2. **Why not just fine-tune the LLM?** Fine-tuning is expensive and slow to update, it doesn't give citations, and it still hallucinates. RAG updates as soon as you upload a document.
3. **What is an embedding?** A fixed-length vector that encodes the meaning of a text. Here it has 384 floats.
4. **Which embedding model do you use and why?** all-MiniLM-L6-v2: free, local, fast on CPU, good quality for its size, 384 dimensions.
5. **What is cosine similarity?** The cosine of the angle between two vectors, (A·B)/(‖A‖‖B‖), from −1 to 1.
6. **Why normalise embeddings?** Cosine then equals the dot product, which is cheaper, and scores are comparable across queries.
7. **What is a vector database?** A database optimised for nearest-neighbour search over vectors, with metadata filters.
8. **Why Qdrant?** Open source, payload filtering, an async client, an in-memory test mode and persistence. FAISS and Chroma were excluded.
9. **What is chunking?** Splitting documents into small passages so each passage can be embedded and retrieved on its own.
10. **Why chunk at all?** The model has a 256-token limit, smaller units give more precise retrieval, and prompt space is limited.
11. **Difference between your two chunkers?** Fixed cuts every N characters. Recursive splits on paragraphs, then sentences, then words, so meaning stays intact.
12. **What is chunk overlap?** Characters repeated between adjacent chunks so a fact on a boundary isn't lost.
13. **What does FastAPI give you?** Async request handling, Pydantic validation, dependency injection and automatic Swagger docs.
14. **What is Pydantic used for?** Validating requests, responses, settings and LLM output.
15. **What is SQLAlchemy?** A Python ORM and SQL toolkit. We use version 2.0 with async sessions.
16. **What is Alembic?** A migration tool that versions schema changes (`alembic upgrade head`).
17. **Why Redis for chat memory?** It is fast, has a native TTL for automatic expiry, and session data is temporary.
18. **What is a TTL?** Time to live: Redis deletes the key automatically after N seconds.
19. **What is a session ID?** A UUID that groups the messages of one conversation. The server generates it on the first message.
20. **What is an intent?** The user's goal, e.g. `document_query` or `confirm_booking`.
21. **What does the LLM do in booking?** It interprets the message: the intent and the extracted name, email, date and time.
22. **What does Python do in booking?** Validation, state transitions, availability checks and database writes.
23. **How do you validate emails?** Pydantic `EmailStr` (the email-validator library).
24. **How do you handle "tomorrow"?** The LLM converts it to an ISO date using the calendar in the prompt, and Python rejects past dates.
25. **What HTTP code for a duplicate upload?** 409 Conflict.
26. **What HTTP code when the LLM is down?** 503 Service Unavailable.
27. **What is Docker Compose?** A tool to define and run multi-container applications from one YAML file.
28. **What is a health check?** A command Docker runs to decide whether a container is ready.
29. **What is SHA-256 used for here?** A content fingerprint used to detect duplicate uploads, whatever the file name.
30. **What is Swagger?** The interactive API documentation FastAPI generates at `/docs`.

## D2. Intermediate (30)

1. **Walk through the ingestion pipeline.** Validate, hash, duplicate check, extract per page, chunk, token guard, insert a `processing` row, embed unique texts, upsert, insert chunk rows, mark `completed`. On failure, compensate.
2. **How do you keep PostgreSQL and Qdrant consistent?** Write order plus status plus a compensating delete. Retrieval also ignores documents that aren't completed, and failed records can be re-uploaded.
3. **Why not a single transaction across both?** Qdrant doesn't take part in SQL transactions, and two-phase commit is overkill. The saga-style compensation is simpler.
4. **What prevents silent truncation?** Each chunk's tokens are counted with the model's own tokenizer, and the request is rejected if any chunk exceeds `max_seq_length`.
5. **How does recursive chunking work internally?** It picks the first separator present, splits while keeping the separator, recurses into oversized pieces with finer separators, then greedily merges pieces with overlap.
6. **How does fixed chunking avoid infinite loops?** The base class enforces `overlap < size`, so `step > 0`.
7. **How are page numbers preserved?** Chunking runs per page, so each chunk has exactly one `page_number`.
8. **How do you avoid unnecessary embedding?** The duplicate check runs before embedding, identical chunk texts are deduplicated, and the rewrite is skipped when there's no history.
9. **Why load the model at startup?** Loading takes seconds and hundreds of MB. Doing it per request would be far too slow.
10. **How do you avoid blocking the event loop?** `asyncio.to_thread` for PDF parsing, tokenisation and encoding, plus a semaphore to limit CPU contention.
11. **How do follow-up questions work?** An LLM rewrite produces a standalone query from the history. Retrieval uses the rewrite, and the answer prompt uses the original question.
12. **What is the relevance threshold, and what happens when nothing passes?** Cosine ≥ 0.35. If nothing passes, a fixed answer is returned with no LLM call.
13. **How do you produce citations?** Each hit's payload has the file name and page. Sources are deduplicated per document and page, sorted by score, and the excerpts are numbered `[n]` for the model.
14. **How do you defend against prompt injection in documents?** Delimited, escaped excerpts, a system rule that says excerpts are data, the LLM has no tools or DB access, and booking facts come from code.
15. **What is structured output and why use it?** JSON constrained by a schema at decoding time, then validated by Pydantic. It is far more robust than regex parsing.
16. **Why one call for intent and extraction?** Less latency and cost, and the same context is needed for both.
17. **How is booking state stored?** A Pydantic `PendingBooking` serialised as JSON in Redis, with the session's TTL.
18. **How do you prevent double-booking under concurrency?** A partial unique index on `scheduled_at WHERE status='confirmed'`. The loser of the race gets an `IntegrityError` and is asked for another slot.
19. **Why fixed slot boundaries?** They turn "no overlapping intervals" into "no duplicate start time", which a unique index can enforce.
20. **How do you prevent duplicate bookings per person?** An advisory lock on the email inside the transaction, then a check for an upcoming confirmed booking.
21. **How do you guarantee you never falsely say "confirmed"?** The success message is built only after `commit()` returns. On `SQLAlchemyError` the reply says "NOT confirmed" and the state is kept.
22. **How do you handle Redis being down?** `load` and `save` catch `RedisError`, so the chat works without memory and the response has `memory_available: false`.
23. **How do you handle LLM failures?** A timeout, bounded exponential-backoff retries on 429/5xx/timeouts, then `LLMServiceError` → 503 with a clear message.
24. **How are sessions isolated?** Redis keys are namespaced by a random UUID, and history is only loaded for that key.
25. **Why store datetimes in UTC?** It avoids ambiguity. Local time is only used for display and interpretation, and `UTCDateTime` enforces this.
26. **What does `expire_on_commit=False` do?** It keeps ORM attributes loaded after commit, so responses can be built without lazy-loading again.
27. **How does DI help testing?** `create_app(container_factory=...)` injects fakes such as SQLite, fakeredis, in-memory Qdrant and a fake LLM without touching the services.
28. **Why the repository pattern?** SQL lives in one place, services own the transactions, and it is easier to test and change.
29. **Why does the router normalise LLM intents?** The LLM can mislabel, and only the code knows which transitions are legal in the current state.
30. **What does the Strategy pattern buy you?** The ingestion code depends on one interface. A new chunker means a new class plus one entry in the factory (Open/Closed).

## D3. Advanced (20)

1. **How does HNSW work, and what are its trade-offs?** It is a layered proximity graph with greedy descent, giving roughly O(log N) search. Tune `m` and `ef` to trade recall against memory and latency. It is approximate.
2. **How would you scale ingestion?** Accept the upload, store it in object storage, enqueue a job, have workers on GPU embed it, and expose a status endpoint. Make the steps idempotent using the hash.
3. **How would you improve retrieval quality?** Hybrid BM25 plus dense search with reciprocal rank fusion, a cross-encoder re-ranker, MMR for diversity, and metadata filters.
4. **How would you evaluate the RAG system?** A golden question set measuring recall@K and MRR for retrieval, plus faithfulness and answer-relevance (RAGAS or LLM-as-judge with human spot checks), tracked in CI.
5. **Why are character-based chunks with a token guard a compromise?** Characters are intuitive for users, but token density varies. A token-aware splitter would pack chunks optimally.
6. **What happens if the embedding model changes?** All vectors become incompatible. You need a new collection, a full re-embed (from the stored files) and a blue-green switch. That's why `embedding_model` is stored on each document.
7. **What race conditions remain?** Two uploads of the same file are resolved by the unique hash. Two confirmations for the same email are serialised by the advisory lock. Concurrent requests in the same session can interleave Redis writes, which per-session locking or a version (optimistic concurrency) check would fix.
8. **What does the advisory lock protect, and why not SELECT … FOR UPDATE?** You can't lock rows that don't exist yet, but an advisory lock on hash(email) serialises check-then-insert.
9. **How would you make the chat horizontally scalable?** It already is stateless (state is in Redis and PostgreSQL). Add more API replicas behind a load balancer, keep the model per replica, and use a Redis cluster.
10. **How would you stream answers?** SSE with `generate_content_stream`, saving the full answer to Redis when the stream ends.
11. **Explain the `UTCDateTime` TypeDecorator.** `process_bind_param` rejects naive datetimes and converts to UTC. `process_result_value` re-attaches UTC for dialects (SQLite) that drop the offset.
12. **How do you test concurrency?** `asyncio.gather` over two confirmations in-process, plus a real-PostgreSQL integration test of the partial unique index.
13. **Prompt injection through the user message?** The LLM's output is validated. It can only choose among 7 intents and fill fields that Python validates, it has no tools, and confirmations are gated by the state machine.
14. **Multi-tenant RAG?** Put a `tenant_id` in the payload with a mandatory filter, or use a collection per tenant. Use row-level security in PostgreSQL and tenant-scoped sessions.
15. **Why cap and window the history?** Prompt tokens cost money and add latency, and very long histories distract the model. The cap bounds memory, and summarisation could keep long-term context.
16. **What if Qdrant times out during search?** `VectorStoreError` → 503. You could add a circuit breaker and fall back to a "temporarily unavailable" message.
17. **How does Gemini constrain JSON?** The schema is compiled into a grammar, and token sampling is masked to valid continuations.
18. **Explain the compensation edge case when cleanup itself fails.** The vectors remain, but the row is marked failed (or stays processing). Retrieval filters them out via the status check, and a re-upload or stale check deletes them.
19. **How would you add booking cancellation after confirmation?** Add an intent and verify ownership (an email code). Update the status to `cancelled`, which frees the slot because the index is partial.
20. **Security hardening?** Auth (JWT/OAuth), rate limiting, antivirus scanning of uploads, PII retention policies, secrets in a vault, request size limits at the proxy, and CORS policy.

## D4. Live-coding questions (practise these)

1. Implement a fixed-size chunker with overlap and validation.
2. Write `cosine(a, b)` without numpy and explain why it is a dot product for normalised vectors.
3. Add a third chunking strategy (e.g. sentence-based) using the existing factory.
4. Write a FastAPI endpoint with a Pydantic body, and a dependency that yields a DB session.
5. Write a Redis-backed capped list: `push(session, msg)` keeping the last N, with a TTL.
6. Write a retry decorator with exponential backoff and a maximum number of attempts for async functions.
7. Parse and validate a booking `date` and `time`: reject past dates and align to 30-minute slots.
8. Write a pytest test using `httpx.AsyncClient` + `ASGITransport` for an endpoint.
9. Given search hits, deduplicate sources by (file, page), keeping the max score, sorted descending.
10. Write a SQLAlchemy model with a partial unique index and explain how it prevents double-booking.

## D5. 2-minute explanation
"I built a FastAPI backend with two endpoints. The first ingests PDF or text files. It validates them properly, detects duplicates with SHA-256, extracts text per page with PyMuPDF, and chunks it with one of two strategies I implemented using the Strategy pattern, fixed-size or recursive. It embeds the chunks with all-MiniLM-L6-v2 and stores the vectors in Qdrant and the metadata in PostgreSQL, with a rollback so the two never get out of sync.

The second endpoint is a chat. It keeps history in Redis, uses Gemini with structured JSON output to classify intent, rewrites follow-up questions into standalone queries, retrieves the top matching chunks from Qdrant above a similarity threshold, and asks Gemini to answer only from those excerpts with citations. If nothing relevant is found it doesn't call the LLM at all, which prevents hallucination. The same chat books interviews: Gemini extracts the name, email and relative dates, and deterministic Python validates them, runs the state machine, asks for confirmation, and only reports success after the PostgreSQL commit. A partial unique index makes double-booking impossible even under concurrency. Everything runs with docker compose, and there's a full pytest suite that runs without external services."

## D6. 5-minute technical explanation
1. **Problem and constraints (30 s)**: two endpoints, no RAG frameworks, three stores.
2. **Architecture (60 s)**: layered routes → services → repositories and clients; a DI container built in the lifespan; why PostgreSQL, Qdrant and Redis each exist.
3. **Ingestion (75 s)**: three-way file validation, hashing, per-page extraction, the Strategy-pattern chunkers (and how recursive works), the token guard against silent truncation, batched normalised embeddings with deduplication, and the write order plus compensation for consistency.
4. **RAG (75 s)**: Redis memory (capped list, sliding TTL), structured intent classification, query rewriting, threshold retrieval with a document filter and status filter, a grounded prompt with delimiters, the injection defence, no LLM call when nothing is found, and citations.
5. **Booking (60 s)**: LLM interprets and Python decides; the state machine; field validation; the calendar for relative dates; the confirmation gate; the advisory lock; the partial unique index; never claiming success before commit.
6. **Quality (30 s)**: tests with in-process fakes plus real-service integration tests, Ruff, strict mypy, Docker health checks, migrations, and graceful degradation.

## D7. Weaknesses and improvements (be ready to volunteer these)
- Synchronous ingestion → background job queue + status endpoint.
- Dense-only retrieval → hybrid search + re-ranker; no evaluation harness yet → add golden-set metrics.
- Character chunk sizes → token-aware splitter; no OCR for scanned PDFs.
- Booking replies are templated (deliberately) → they could be LLM-phrased around verified facts.
- No auth or rate limiting; `session_id` acts as a bearer secret.
- Same-session concurrent requests can race on Redis state → per-session lock or optimistic versioning.
- No cancellation or rescheduling of *confirmed* bookings, and no email confirmation.
- The free Gemini tier has rate limits; there is no response caching.
- The SQLite-based API tests can't reproduce every PostgreSQL behaviour, which is why the PostgreSQL-specific parts have integration tests.
