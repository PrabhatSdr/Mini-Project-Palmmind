"""Interview booking model."""

import enum
import uuid
from datetime import datetime

from sqlalchemy import Enum, Index, String, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin, UTCDateTime


class BookingStatus(enum.StrEnum):
    """Lifecycle of a persisted interview booking."""

    CONFIRMED = "confirmed"
    CANCELLED = "cancelled"


class InterviewBooking(TimestampMixin, Base):
    """A confirmed interview slot.

    Pending (unconfirmed) bookings live in Redis; only explicitly confirmed
    bookings are written here. The partial unique index guarantees that two
    concurrent requests can never both confirm the same slot.
    """

    __tablename__ = "interview_bookings"
    __table_args__ = (
        Index(
            "uq_bookings_confirmed_slot",
            "scheduled_at",
            unique=True,
            postgresql_where=text("status = 'confirmed'"),
            sqlite_where=text("status = 'confirmed'"),
        ),
        Index("ix_bookings_email_scheduled", "email", "scheduled_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(254), nullable=False)
    scheduled_at: Mapped[datetime] = mapped_column(UTCDateTime(), nullable=False)
    duration_minutes: Mapped[int] = mapped_column(nullable=False)
    timezone: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[BookingStatus] = mapped_column(
        Enum(
            BookingStatus,
            name="booking_status",
            native_enum=False,
            create_constraint=True,
            length=20,
            values_callable=lambda members: [m.value for m in members],
        ),
        nullable=False,
        default=BookingStatus.CONFIRMED,
    )
    session_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
