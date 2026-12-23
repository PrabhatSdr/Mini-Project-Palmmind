"""Chat orchestration: memory -> intent -> (RAG | booking | small talk) -> memory."""

import logging
import uuid

from app.prompts.rag import GENERAL_SYSTEM_PROMPT, build_general_prompt
from app.schemas.booking import BookingView
from app.schemas.chat import BOOKING_INTENTS, ChatRequest, ChatResponse, Intent, Source
from app.services.booking_service import BookingService
from app.services.intent_service import IntentService
from app.services.llm_service import LLMClient
from app.services.memory_service import MemoryService
from app.services.rag_service import RagService

logger = logging.getLogger(__name__)


class ChatService:
    """Handles one chat turn end to end.

    The service is stateless; all conversational state lives in Redis and is
    keyed by ``session_id``, so any API replica can serve any turn.
    """

    def __init__(
        self,
        memory: MemoryService,
        intents: IntentService,
        rag: RagService,
        booking: BookingService,
        llm: LLMClient,
    ) -> None:
        self._memory = memory
        self._intents = intents
        self._rag = rag
        self._booking = booking
        self._llm = llm

    async def chat(self, request: ChatRequest) -> ChatResponse:
        """Process ``request`` and return the assistant's reply.

        Raises:
            LLMServiceError: If the LLM is unavailable (mapped to HTTP 503).
            VectorStoreError: If Qdrant is unavailable for a document query.
        """
        session_id = str(request.session_id or uuid.uuid4())
        state = await self._memory.load(session_id)
        pending = state.pending_booking

        classification = await self._intents.classify(
            request.message, state.history, pending, self._booking.now()
        )
        intent = classification.intent
        sources: list[Source] = []
        booking_view: BookingView | None = None

        if intent in BOOKING_INTENTS:
            outcome = await self._booking.handle(
                intent, classification.booking, pending, session_id
            )
            answer, pending, booking_view = outcome.reply, outcome.pending, outcome.view
        else:
            if intent is Intent.DOCUMENT_QUERY:
                rag_answer = await self._rag.answer(
                    request.message, state.history, request.document_ids
                )
                answer, sources = rag_answer.answer, rag_answer.sources
            else:
                answer = await self._llm.generate_text(
                    GENERAL_SYSTEM_PROMPT, build_general_prompt(request.message, state.history)
                )
            if pending is not None:
                answer = f"{answer}\n\n{self._booking.pending_reminder(pending)}"
                booking_view = self._booking.pending_view(pending)

        saved = False
        if state.available:
            saved = await self._memory.save_turn(session_id, request.message, answer, pending)
        logger.info("Chat turn completed", extra={"session_id": session_id, "intent": intent.value})
        return ChatResponse(
            session_id=uuid.UUID(session_id),
            intent=intent,
            answer=answer,
            sources=sources,
            booking=booking_view,
            memory_available=state.available and saved,
        )
