"""Chat request/response schemas and LLM structured-output models."""

import enum
import uuid
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.booking import BookingExtraction, BookingView


class Intent(enum.StrEnum):
    """What the user wants to do with their latest message."""

    DOCUMENT_QUERY = "document_query"
    BOOK_INTERVIEW = "book_interview"
    PROVIDE_BOOKING_INFO = "provide_booking_info"
    MODIFY_BOOKING = "modify_booking"
    CONFIRM_BOOKING = "confirm_booking"
    CANCEL_BOOKING = "cancel_booking"
    GENERAL_CHAT = "general_chat"


BOOKING_INTENTS = frozenset(
    {
        Intent.BOOK_INTERVIEW,
        Intent.PROVIDE_BOOKING_INFO,
        Intent.MODIFY_BOOKING,
        Intent.CONFIRM_BOOKING,
        Intent.CANCEL_BOOKING,
    }
)


class IntentResult(BaseModel):
    """Structured output of the intent-classification LLM call."""

    intent: Intent
    booking: BookingExtraction | None = Field(
        default=None, description="Booking details found in the latest message, if any."
    )


class StandaloneQuery(BaseModel):
    """Structured output of the query-rewriting LLM call."""

    query: str = Field(description="Self-contained search query with pronouns resolved.")


class ChatMessage(BaseModel):
    """One message in the conversation history stored in Redis."""

    role: Literal["user", "assistant"]
    content: str
    timestamp: str


class ChatRequest(BaseModel):
    """Body of ``POST /api/v1/chat``."""

    session_id: uuid.UUID | None = Field(
        default=None, description="Omit or null to start a new conversation."
    )
    message: str = Field(min_length=1, max_length=4000)
    document_ids: list[uuid.UUID] | None = Field(
        default=None, max_length=50, description="Restrict retrieval to these documents."
    )

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("message must not be blank")
        return stripped


class Source(BaseModel):
    """A document passage used to ground an answer."""

    document_id: uuid.UUID
    file_name: str
    page_number: int | None
    chunk_index: int
    similarity_score: float


class ChatResponse(BaseModel):
    """Body returned by ``POST /api/v1/chat``."""

    success: bool = True
    session_id: uuid.UUID
    intent: Intent
    answer: str
    sources: list[Source] = Field(default_factory=list)
    booking: BookingView | None = None
    memory_available: bool = Field(
        default=True, description="False when Redis was unreachable and history was not used."
    )
