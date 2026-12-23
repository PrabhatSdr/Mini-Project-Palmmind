"""Interview booking state machine.

The LLM only *interprets* messages (intent + extracted values). This module
decides, deterministically, what is valid, which state transitions are
allowed, whether a slot is free, and when something is written to the
database.

State machine (pending state lives in Redis)::

    (none) --book/provide--> COLLECTING --all fields valid--> AWAITING_CONFIRMATION
    AWAITING_CONFIRMATION --modify--> COLLECTING | AWAITING_CONFIRMATION
    AWAITING_CONFIRMATION --confirm + DB insert ok--> (none)  [row in PostgreSQL]
    COLLECTING | AWAITING_CONFIRMATION --cancel--> (none)
"""

import datetime as dt
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.models.booking import BookingStatus, InterviewBooking
from app.prompts import booking as messages
from app.repositories.booking_repository import BookingRepository
from app.schemas.booking import BookingExtraction, BookingView, PendingBooking, PendingBookingStatus
from app.schemas.chat import Intent
from app.utils.validators import (
    FieldValidationError,
    combine_local,
    parse_iso_date,
    parse_time_24h,
    validate_date_window,
    validate_email,
    validate_full_name,
    validate_slot_time,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BookingOutcome:
    """Result of one booking turn.

    Attributes:
        reply: Message for the user.
        pending: State to store in Redis; ``None`` clears it.
        view: Booking information for the API response.
    """

    reply: str
    pending: PendingBooking | None
    view: BookingView | None


class BookingService:
    """Applies booking intents to the pending state and persists confirmations."""

    def __init__(
        self,
        session: AsyncSession,
        settings: Settings,
        clock: Callable[[], dt.datetime] | None = None,
    ) -> None:
        self._session = session
        self._repo = BookingRepository(session)
        self._settings = settings
        self._tz = settings.timezone
        self._tz_name = settings.default_timezone
        self._clock = clock or (lambda: dt.datetime.now(self._tz))

    def now(self) -> dt.datetime:
        """Current time in the booking timezone (injectable for tests)."""
        return self._clock().astimezone(self._tz)

    async def handle(
        self,
        intent: Intent,
        extraction: BookingExtraction | None,
        pending: PendingBooking | None,
        session_id: str,
    ) -> BookingOutcome:
        """Process one booking-related message.

        Args:
            intent: Intent classified by the LLM.
            extraction: Values the LLM extracted from the latest message.
            pending: Current pending state from Redis, if any.
            session_id: Chat session (stored on the booking for traceability).
        """
        if intent is Intent.CANCEL_BOOKING:
            if pending is None:
                return BookingOutcome(messages.NOTHING_TO_CANCEL, None, None)
            return BookingOutcome(messages.CANCELLED, None, self._view(pending, "cancelled"))

        if intent is Intent.CONFIRM_BOOKING:
            if pending is None:
                return BookingOutcome(messages.NOTHING_TO_CONFIRM, None, None)
            if pending.status is PendingBookingStatus.AWAITING_CONFIRMATION:
                return await self._confirm(pending, session_id)
            # Confirming an incomplete booking: keep collecting instead.
            extraction = extraction or BookingExtraction()

        state = pending.model_copy() if pending else PendingBooking()
        notes = self._apply_extraction(state, extraction or BookingExtraction())
        notes.extend(await self._check_datetime(state))

        if intent is Intent.BOOK_INTERVIEW and pending is None and not notes:
            notes.insert(0, messages.START)

        if state.missing_fields():
            state.status = PendingBookingStatus.COLLECTING
            reply = messages.ask_next(state, self._tz_name, " ".join(notes) or None)
        else:
            state.status = PendingBookingStatus.AWAITING_CONFIRMATION
            prefix = (" ".join(notes) + "\n\n") if notes else ""
            reply = prefix + messages.summary(state, self._tz_name)
        return BookingOutcome(reply, state, self._view(state, state.status.value))

    def _apply_extraction(self, state: PendingBooking, extraction: BookingExtraction) -> list[str]:
        """Validate and merge extracted values; return user-facing notes for rejected ones."""
        notes: list[str] = []
        today = self.now().date()
        updates: list[tuple[str, str | None, Callable[[str], object]]] = [
            ("full_name", extraction.full_name, validate_full_name),
            ("email", extraction.email, validate_email),
            (
                "date",
                extraction.date,
                lambda v: validate_date_window(
                    parse_iso_date(v), today, self._settings.booking_max_days_ahead
                ),
            ),
            (
                "time",
                extraction.time,
                lambda v: validate_slot_time(
                    parse_time_24h(v),
                    self._settings.interview_slot_minutes,
                    self._settings.business_hours_start,
                    self._settings.business_hours_end,
                ),
            ),
        ]
        for field, raw_value, validator in updates:
            if raw_value is None or not raw_value.strip():
                continue
            try:
                setattr(state, field, validator(raw_value))
            except FieldValidationError as exc:
                notes.append(exc.message)
        if (extraction.date_is_ambiguous or extraction.time_is_ambiguous) and (
            extraction.clarification_question
        ):
            notes.append(extraction.clarification_question)
        return notes

    async def _check_datetime(self, state: PendingBooking) -> list[str]:
        """Once date and time are known, reject past times and taken slots."""
        if state.date is None or state.time is None:
            return []
        scheduled = combine_local(state.date, state.time, self._tz)
        if scheduled <= self.now():
            state.time = None
            return ["That time has already passed."]
        try:
            taken = await self._repo.is_slot_taken(scheduled)
        except SQLAlchemyError:
            logger.exception("Availability check failed")
            return []  # final check happens again at confirmation time
        if taken:
            state.time = None
            return [
                f"The {messages.format_time(scheduled.time())} slot on "
                f"{messages.format_date(state.date)} is already booked."
            ]
        return []

    async def _confirm(self, pending: PendingBooking, session_id: str) -> BookingOutcome:
        """Re-validate and persist. Only a committed row is reported as confirmed."""
        if not (pending.full_name and pending.email and pending.date and pending.time):
            # Defensive: state from Redis should never be incomplete here.
            state = pending.model_copy(update={"status": PendingBookingStatus.COLLECTING})
            return BookingOutcome(
                messages.ask_next(state, self._tz_name), state, self._view(state, "collecting")
            )
        scheduled = combine_local(pending.date, pending.time, self._tz)
        if scheduled <= self.now():
            state = pending.model_copy(
                update={"time": None, "status": PendingBookingStatus.COLLECTING}
            )
            reply = messages.ask_next(state, self._tz_name, "That time has already passed.")
            return BookingOutcome(reply, state, self._view(state, state.status.value))

        try:
            await self._repo.lock_email(pending.email)
            existing = await self._repo.find_upcoming_for_email(pending.email, self.now())
            if existing is not None:
                # Read attributes before rollback: rollback expires loaded ORM objects.
                local = existing.scheduled_at.astimezone(self._tz)
                existing_id = str(existing.id)
                await self._session.rollback()
                reply = messages.duplicate(local.date(), local.time(), existing_id, self._tz_name)
                return BookingOutcome(reply, None, self._view(pending, "duplicate"))
            if await self._repo.is_slot_taken(scheduled):
                await self._session.rollback()
                return self._slot_taken(pending)
            booking = InterviewBooking(
                id=uuid.uuid4(),
                full_name=pending.full_name,
                email=pending.email,
                scheduled_at=scheduled,
                duration_minutes=self._settings.interview_slot_minutes,
                timezone=self._tz_name,
                status=BookingStatus.CONFIRMED,
                session_id=session_id,
            )
            await self._repo.add(booking)
            await self._session.commit()
        except IntegrityError:
            # The partial unique index caught a concurrent booking of the same slot.
            await self._session.rollback()
            return self._slot_taken(pending)
        except SQLAlchemyError:
            await self._session.rollback()
            logger.exception("Booking persistence failed")
            return BookingOutcome(
                messages.SAVE_FAILED, pending, self._view(pending, pending.status.value)
            )

        logger.info("Interview booked", extra={"booking_id": str(booking.id)})
        view = self._view(pending, BookingStatus.CONFIRMED.value)
        view.booking_id = booking.id
        reply = messages.confirmed(str(booking.id), pending.date, pending.time, self._tz_name)
        return BookingOutcome(reply, None, view)

    def _slot_taken(self, pending: PendingBooking) -> BookingOutcome:
        state = pending.model_copy(update={"time": None, "status": PendingBookingStatus.COLLECTING})
        return BookingOutcome(messages.SLOT_TAKEN, state, self._view(state, state.status.value))

    def pending_view(self, pending: PendingBooking) -> BookingView:
        """Public view of a pending booking (shown while the user asks other questions)."""
        return self._view(pending, pending.status.value)

    def pending_reminder(self, pending: PendingBooking) -> str:
        """Short reminder appended to non-booking replies while a booking is open."""
        if pending.status is PendingBookingStatus.AWAITING_CONFIRMATION:
            return (
                "Your interview booking is still awaiting confirmation; "
                "reply 'confirm' or 'cancel'."
            )
        return "Your interview booking is still in progress. " + messages.ask_next(
            pending, self._tz_name
        )

    def _view(self, state: PendingBooking, status: str) -> BookingView:
        return BookingView(
            status=status,
            full_name=state.full_name,
            email=state.email,
            date=state.date,
            time=state.time,
            timezone=self._tz_name,
            missing_fields=state.missing_fields(),
        )
