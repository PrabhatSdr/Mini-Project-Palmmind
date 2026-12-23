"""User-facing booking messages.

These are deliberately deterministic: booking replies state facts the
system has verified (what is stored, what is missing, whether the database
write succeeded). Generating them with the LLM would risk it paraphrasing a
pending booking as "confirmed", which the requirements forbid.
"""

import datetime as dt

from app.schemas.booking import PendingBooking

FIELD_QUESTIONS: dict[str, str] = {
    "full_name": "May I have your full name?",
    "email": "Could you provide your email address?",
    "date": "What date would you prefer for the interview?",
    "time": "What time would you prefer?",
}


def format_date(value: dt.date) -> str:
    return f"{value:%A, %d %B %Y}"


def format_time(value: dt.time) -> str:
    return value.strftime("%I:%M %p").lstrip("0")


def ask_next(pending: PendingBooking, timezone: str, acknowledgement: str | None = None) -> str:
    """Ask for the next missing field, combining date and time when both are missing."""
    missing = pending.missing_fields()
    if missing[:2] == ["date", "time"]:
        question = f"What date and time would you prefer? (Times are in {timezone}.)"
    else:
        question = FIELD_QUESTIONS[missing[0]]
    if missing[0] == "email" and pending.full_name:
        first_name = pending.full_name.split()[0]
        question = f"Thank you, {first_name}. {question}"
    return f"{acknowledgement} {question}".strip() if acknowledgement else question


def summary(pending: PendingBooking, timezone: str) -> str:
    """Confirmation summary shown before anything is saved."""
    if pending.date is None or pending.time is None:
        raise ValueError("summary() requires a date and a time")
    return (
        "Please confirm your interview details:\n\n"
        f"Name: {pending.full_name}\n"
        f"Email: {pending.email}\n"
        f"Date: {format_date(pending.date)}\n"
        f"Time: {format_time(pending.time)} ({timezone})\n\n"
        "Would you like me to confirm this booking? You can also correct any detail."
    )


def confirmed(booking_id: str, date: dt.date, time: dt.time, timezone: str) -> str:
    return (
        "Your interview has been booked successfully for "
        f"{format_date(date)} at {format_time(time)} ({timezone}). "
        f"Your booking ID is {booking_id}."
    )


START = "Sure, I can help you book an interview."
CANCELLED = "Your pending interview booking has been cancelled. Nothing was saved."
NOTHING_TO_CANCEL = "There is no interview booking in progress to cancel."
NOTHING_TO_CONFIRM = (
    "There is no interview booking waiting for confirmation. Would you like to book an interview?"
)
SLOT_TAKEN = "Sorry, that interview slot has just been taken. Please choose another time."
SAVE_FAILED = (
    "I couldn't save your booking because of a temporary problem, so it is NOT confirmed yet. "
    "Please reply 'confirm' to try again."
)


def duplicate(existing_date: dt.date, existing_time: dt.time, booking_id: str, tz: str) -> str:
    return (
        f"You already have an interview booked on {format_date(existing_date)} at "
        f"{format_time(existing_time)} ({tz}), booking ID {booking_id}. "
        "Only one upcoming interview per email address is allowed."
    )
