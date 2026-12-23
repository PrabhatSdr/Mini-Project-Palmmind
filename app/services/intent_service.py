"""LLM-based intent classification with deterministic guard rails."""

import datetime as dt
import logging

from app.prompts.intent import INTENT_SYSTEM_PROMPT, build_intent_prompt
from app.schemas.booking import PendingBooking, PendingBookingStatus
from app.schemas.chat import ChatMessage, Intent, IntentResult
from app.services.llm_service import LLMClient

logger = logging.getLogger(__name__)


class IntentService:
    """Classifies the latest message and extracts booking fields in one LLM call."""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def classify(
        self,
        message: str,
        history: list[ChatMessage],
        pending: PendingBooking | None,
        now: dt.datetime,
    ) -> IntentResult:
        """Return the intent for ``message``.

        The LLM's label is then normalised against the booking state, because
        some labels only make sense in certain states (Python, not the model,
        authorises state transitions).
        """
        result = await self._llm.generate_structured(
            INTENT_SYSTEM_PROMPT,
            build_intent_prompt(message, history, pending, now),
            IntentResult,
        )
        normalised = self._normalise(result, pending)
        logger.info(
            "Intent classified",
            extra={"intent": normalised.intent.value, "llm_intent": result.intent.value},
        )
        return normalised

    @staticmethod
    def _normalise(result: IntentResult, pending: PendingBooking | None) -> IntentResult:
        intent = result.intent
        has_details = result.booking is not None and any(
            (
                result.booking.full_name,
                result.booking.email,
                result.booking.date,
                result.booking.time,
            )
        )
        if pending is None and intent in {Intent.PROVIDE_BOOKING_INFO, Intent.MODIFY_BOOKING}:
            # Details without an active booking: start one only if details were given.
            intent = Intent.BOOK_INTERVIEW if has_details else Intent.GENERAL_CHAT
        elif (
            pending is not None
            and pending.status is PendingBookingStatus.COLLECTING
            and intent is Intent.CONFIRM_BOOKING
            and has_details
        ):
            intent = Intent.PROVIDE_BOOKING_INFO
        return result.model_copy(update={"intent": intent})
