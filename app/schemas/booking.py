"""Booking schemas: LLM extraction output, Redis pending state and API view."""

import datetime as dt
import enum
import uuid

from pydantic import BaseModel, EmailStr, Field


class BookingExtraction(BaseModel):
    """Booking details the LLM extracted from the *latest* user message.

    Every field is optional because users provide details incrementally.
    The values are untrusted: Python validates each one before storing it.
    """

    full_name: str | None = Field(default=None, description="Candidate's full name, if stated.")
    email: str | None = Field(default=None, description="Email address exactly as written.")
    date: str | None = Field(
        default=None, description="Interview date resolved to ISO format YYYY-MM-DD."
    )
    time: str | None = Field(default=None, description="Interview time resolved to 24-hour HH:MM.")
    date_is_ambiguous: bool = Field(
        default=False, description="True if the date could reasonably mean more than one day."
    )
    time_is_ambiguous: bool = Field(
        default=False, description="True if AM/PM or the exact time is unclear (e.g. 'at 5')."
    )
    clarification_question: str | None = Field(
        default=None, description="A short question to resolve an ambiguous date or time."
    )


class PendingBookingStatus(enum.StrEnum):
    """States of a booking that has not been persisted yet."""

    COLLECTING = "collecting"
    AWAITING_CONFIRMATION = "awaiting_confirmation"


class PendingBooking(BaseModel):
    """Booking state stored in Redis between chat turns."""

    status: PendingBookingStatus = PendingBookingStatus.COLLECTING
    full_name: str | None = None
    email: EmailStr | None = None
    date: dt.date | None = None
    time: dt.time | None = None

    def missing_fields(self) -> list[str]:
        """Return the required fields that are still empty, in asking order."""
        order = ("full_name", "email", "date", "time")
        return [name for name in order if getattr(self, name) is None]


class BookingView(BaseModel):
    """Booking information returned to API clients."""

    status: str
    booking_id: uuid.UUID | None = None
    full_name: str | None = None
    email: str | None = None
    date: dt.date | None = None
    time: dt.time | None = None
    timezone: str
    missing_fields: list[str] = Field(default_factory=list)
