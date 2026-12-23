"""Data access for interview bookings."""

from datetime import datetime

from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.booking import BookingStatus, InterviewBooking


class BookingRepository:
    """Encapsulates SQL for :class:`InterviewBooking`. Never commits."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def lock_email(self, email: str) -> None:
        """Serialize concurrent confirmations for the same email address.

        On PostgreSQL this takes a transaction-scoped advisory lock, so the
        "duplicate booking" check and the insert behave atomically. Other
        dialects (SQLite in tests) already serialize writers.
        """
        if self._session.get_bind().dialect.name == "postgresql":
            await self._session.execute(
                text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": email.lower()}
            )

    async def is_slot_taken(self, scheduled_at: datetime) -> bool:
        result = await self._session.execute(
            select(InterviewBooking.id).where(
                InterviewBooking.scheduled_at == scheduled_at,
                InterviewBooking.status == BookingStatus.CONFIRMED,
            )
        )
        return result.first() is not None

    async def find_upcoming_for_email(self, email: str, now: datetime) -> InterviewBooking | None:
        result = await self._session.execute(
            select(InterviewBooking)
            .where(
                func.lower(InterviewBooking.email) == email.lower(),
                InterviewBooking.status == BookingStatus.CONFIRMED,
                InterviewBooking.scheduled_at >= now,
            )
            .order_by(InterviewBooking.scheduled_at)
            .limit(1)
        )
        return result.scalar_one_or_none()

    async def add(self, booking: InterviewBooking) -> InterviewBooking:
        """Insert a booking. Raises ``IntegrityError`` if the slot was taken concurrently."""
        self._session.add(booking)
        await self._session.flush()
        return booking
