# Sample multi-turn conversation

This assumes `sample_documents/company_policy.txt` has been ingested. The assistant's wording on document answers comes from Gemini and will vary slightly. Booking replies are deterministic templates. Every turn below is one `POST /api/v1/chat` that reuses the `session_id` from the first response.

---

**Turn 1: document question (new session)**

```json
{ "session_id": null, "message": "What is the company's leave policy?" }
```

> **intent:** `document_query` · **sources:** `company_policy.txt` (score ≈ 0.6)
>
> Every full-time employee receives 18 days of paid annual leave per calendar year, accruing at 1.5 days per month. Requests must be made through the HR portal at least seven days in advance [1].

**Turn 2: follow-up with a pronoun**

```json
{ "session_id": "<from turn 1>", "message": "Can I carry them forward?" }
```

The query is rewritten to *"Can employees carry forward unused annual leave days?"* before retrieval.

> **intent:** `document_query`
>
> Yes. You can carry forward up to 5 unused annual leave days into the next year, but they must be used before 31 March or they expire [1].

**Turn 3: a question the documents don't answer**

```json
{ "session_id": "<same>", "message": "What is the CEO's favourite food?" }
```

> **intent:** `document_query` · **sources:** `[]` (no chunk above the threshold; the LLM is not called)
>
> I couldn't find information about that in the uploaded documents, so I can't answer it reliably. Try rephrasing the question or upload a document that covers it.

**Turn 4: start booking**

```json
{ "session_id": "<same>", "message": "I would like to book an interview." }
```

> **intent:** `book_interview` · **booking.status:** `collecting`
>
> Sure, I can help you book an interview. May I have your full name?

**Turn 5**

```json
{ "session_id": "<same>", "message": "Prabhat Kumar Sardar." }
```

> **intent:** `provide_booking_info`
>
> Thank you, Prabhat. Could you provide your email address?

**Turn 6: invalid email**

```json
{ "session_id": "<same>", "message": "prabhat@example" }
```

> 'prabhat@example' is not a valid email address. Thank you, Prabhat. Could you provide your email address?

**Turn 7**

```json
{ "session_id": "<same>", "message": "Sorry, it's prabhat@example.com" }
```

> What date and time would you prefer? (Times are in Asia/Kathmandu.)

**Turn 8: ambiguous time**

```json
{ "session_id": "<same>", "message": "Tomorrow at 5" }
```

The LLM resolves the date but flags the time as ambiguous.

> Did you mean 5 AM or 5 PM? What time would you prefer?

**Turn 9: relative date, clear time**

```json
{ "session_id": "<same>", "message": "Let's do 11 AM" }
```

> **booking.status:** `awaiting_confirmation`
>
> Please confirm your interview details:
>
> Name: Prabhat Kumar Sardar
> Email: prabhat@example.com
> Date: Wednesday, 23 December 2026
> Time: 11:00 AM (Asia/Kathmandu)
>
> Would you like me to confirm this booking? You can also correct any detail.

**Turn 10: correction**

```json
{ "session_id": "<same>", "message": "Actually make it 2:30 PM" }
```

> **intent:** `modify_booking`. The summary is shown again with `Time: 2:30 PM (Asia/Kathmandu)`.

**Turn 11: question in the middle of a booking**

```json
{ "session_id": "<same>", "message": "How long is the technical interview?" }
```

> The technical interview takes about 60 minutes with two engineers [1].
>
> Your interview booking is still awaiting confirmation; reply 'confirm' or 'cancel'.

**Turn 12: confirm**

```json
{ "session_id": "<same>", "message": "Yes, confirm it." }
```

> **intent:** `confirm_booking` · **booking.status:** `confirmed` · **booking.booking_id:** `8d3c…`
>
> Your interview has been booked successfully for Wednesday, 23 December 2026 at 2:30 PM (Asia/Kathmandu). Your booking ID is 8d3c….

**Turn 13: second booking attempt with the same email (new session)**

> You already have an interview booked on Wednesday, 23 December 2026 at 2:30 PM (Asia/Kathmandu), booking ID 8d3c…. Only one upcoming interview per email address is allowed.
