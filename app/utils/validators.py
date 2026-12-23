"""Deterministic validation of booking values produced by the LLM."""

import datetime as dt
import re

from pydantic import EmailStr, TypeAdapter, ValidationError

_EMAIL_ADAPTER: TypeAdapter[str] = TypeAdapter(EmailStr)
_NAME_PATTERN = re.compile(r"^[^\W\d_]+(?:[\s'.-]+[^\W\d_]+)*\.?$", re.UNICODE)


class FieldValidationError(ValueError):
    """A single booking field failed validation; the message is user-facing."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field
        self.message = message


def validate_full_name(value: str) -> str:
    """Normalise whitespace and check the name looks like a real name."""
    name = " ".join(value.split())
    if not 2 <= len(name) <= 120 or not _NAME_PATTERN.match(name):
        raise FieldValidationError("full_name", "That doesn't look like a valid full name.")
    return name


def validate_email(value: str) -> str:
    """Validate an email address with Pydantic's ``EmailStr`` (email-validator)."""
    try:
        return _EMAIL_ADAPTER.validate_python(value.strip())
    except ValidationError as exc:
        raise FieldValidationError(
            "email", f"'{value.strip()}' is not a valid email address."
        ) from exc


def parse_iso_date(value: str) -> dt.date:
    """Parse ``YYYY-MM-DD``."""
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError as exc:
        raise FieldValidationError("date", "I couldn't understand that date.") from exc


def parse_time_24h(value: str) -> dt.time:
    """Parse ``HH:MM`` (seconds are dropped)."""
    try:
        parsed = dt.time.fromisoformat(value.strip())
    except ValueError as exc:
        raise FieldValidationError("time", "I couldn't understand that time.") from exc
    return parsed.replace(second=0, microsecond=0, tzinfo=None)


def validate_date_window(date: dt.date, today: dt.date, max_days_ahead: int) -> dt.date:
    """Reject past dates and dates too far in the future."""
    if date < today:
        raise FieldValidationError(
            "date", f"{date:%A, %d %B %Y} is in the past. Please choose a future date."
        )
    if date > today + dt.timedelta(days=max_days_ahead):
        raise FieldValidationError(
            "date", f"Interviews can only be booked up to {max_days_ahead} days in advance."
        )
    return date


def validate_slot_time(time: dt.time, slot_minutes: int, start_hour: int, end_hour: int) -> dt.time:
    """Check the time is aligned to a slot boundary and within business hours."""
    minutes = time.hour * 60 + time.minute
    if minutes % slot_minutes != 0:
        raise FieldValidationError(
            "time", f"Interviews start on {slot_minutes}-minute boundaries (e.g. 10:00, 10:30)."
        )
    if minutes < start_hour * 60 or minutes + slot_minutes > end_hour * 60:
        raise FieldValidationError(
            "time",
            f"Interviews are available between {start_hour:02d}:00 and {end_hour:02d}:00.",
        )
    return time


def combine_local(date: dt.date, time: dt.time, tz: dt.tzinfo) -> dt.datetime:
    """Combine a local date and time into an aware datetime in ``tz``."""
    return dt.datetime.combine(date, time, tzinfo=tz)
