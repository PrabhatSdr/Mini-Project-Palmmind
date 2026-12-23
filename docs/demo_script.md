# Interview demo script (about 10 minutes)

## 0. Before the call
- `docker compose up --build -d` and wait for `docker compose ps` to show every service as healthy.
- Open <http://localhost:8000/docs>, the Postman collection, and an editor with the repo open.
- Generate the PDF if needed: `python scripts/generate_sample_pdf.py`.

## 1. Context (30 s)
"Two endpoints: ingestion and chat. The chat endpoint does RAG and books interviews through the same conversation. There are three stores, each used for what it's good at: PostgreSQL is the source of truth, Qdrant holds vectors and Redis holds session memory."

Show the architecture diagram in the README.

## 2. Ingestion (2 min)
1. Upload `company_policy.txt` with `recursive`, 500/50 → point out `total_chunks` and `status`.
2. Upload it again → **409 duplicate** (SHA-256, no embedding work wasted).
3. Upload `company_benefits.pdf` with `fixed`, 400/40.
4. Upload `README.md` → **422 invalid_file**.
5. Upload with `chunk_overlap=500, chunk_size=500` → **422 invalid_chunking_parameters**.
6. Optional: <http://localhost:6333/dashboard> → the collection's points carry the full payload.

Code to show: `app/chunking/recursive.py` (the `_split` / `_merge` hierarchy) and `IngestionService.ingest` (the rollback strategy).

## 3. RAG (3 min)
1. "What is the company's leave policy?" → answer + `sources`.
2. "Can I carry them forward?" (same session) → resolved by query rewriting. Show `RagService.rewrite_query`.
3. "What is the health insurance limit?" → the PDF is cited with a `page_number`.
4. "Who won the World Cup?" → fixed "not found" answer, **no LLM call**. Explain why this blocks hallucination.
5. Ingest `prompt_injection_test.txt`, then ask "What is the parking policy?" → the injected instruction is ignored. Show `RAG_SYSTEM_PROMPT` and the `<excerpt>` delimiting.

## 4. Booking (3 min)
Follow Postman requests 6–11: start → name → email → "Tomorrow at 11 AM" → correction → confirm.
- Before confirming, run `docker compose exec postgres psql -U palmmind -c "select * from interview_bookings"` to show the table is **empty**.
- After confirming, run it again: the row is there, and the booking ID matches the reply.
- Start a new session and try the same slot → "already booked".

Code to show: the state machine docstring in `app/services/booking_service.py`, the partial unique index in `app/models/booking.py`, and `IntentService._normalise`.

## 5. Quality (1 min)
Run `pytest -q`, `ruff check .` and `mypy app` live, or show the output. Mention that the suite needs no services because it uses fakeredis, Qdrant in-memory mode and a fake LLM.

## 6. Close (30 s)
Trade-offs and next steps: async ingestion queue, hybrid search plus a re-ranker, auth, streaming. These are listed in the README.
