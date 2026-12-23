"""LLM-powered interview booking tests (through POST /api/v1/chat)."""

import asyncio
import datetime as dt
import uuid

from httpx import AsyncClient
from sqlalchemy import select

from app.core.config import Settings
from app.core.container import Container
from app.models.booking import BookingStatus, InterviewBooking
from app.prompts.intent import build_intent_prompt
from app.schemas.chat import Intent
from app.services.booking_service import BookingService
from tests.conftest import intent, kathmandu_today
from tests.fakes import FakeLLM


class Conversation:
    """Drives one chat session with scripted LLM intents."""

    def __init__(self, client: AsyncClient, llm: FakeLLM) -> None:
        self.client = client
        self.llm = llm
        self.session_id: str | None = None

    async def say(self, message: str, kind: Intent, **booking: object) -> dict:
        self.llm.intents.append(intent(kind, **booking))
        response = await self.client.post(
            "/api/v1/chat", json={"session_id": self.session_id, "message": message}
        )
        assert response.status_code == 200, response.text
        body: dict = response.json()
        self.session_id = body["session_id"]
        return body


async def _bookings(container: Container) -> list[InterviewBooking]:
    async with container.session_factory() as session:
        return list((await session.execute(select(InterviewBooking))).scalars())


def _tomorrow(settings: Settings) -> str:
    return (kathmandu_today(settings) + dt.timedelta(days=1)).isoformat()


async def test_full_booking_flow_across_messages(
    client: AsyncClient, fake_llm: FakeLLM, container: Container, settings: Settings
) -> None:
    chat = Conversation(client, fake_llm)

    reply = await chat.say("I would like to book an interview.", Intent.BOOK_INTERVIEW)
    assert reply["intent"] == "book_interview"
    assert "full name" in reply["answer"]
    assert reply["booking"]["status"] == "collecting"
    assert reply["booking"]["missing_fields"] == ["full_name", "email", "date", "time"]

    reply = await chat.say(
        "Prabhat Kumar Sardar.", Intent.PROVIDE_BOOKING_INFO, full_name="Prabhat Kumar Sardar"
    )
    assert reply["answer"].startswith("Thank you, Prabhat.")
    assert "email" in reply["answer"]

    reply = await chat.say(
        "prabhat@example.com", Intent.PROVIDE_BOOKING_INFO, email="prabhat@example.com"
    )
    assert "date and time" in reply["answer"]

    tomorrow = _tomorrow(settings)
    reply = await chat.say(
        "Tomorrow at 11 AM.", Intent.PROVIDE_BOOKING_INFO, date=tomorrow, time="11:00"
    )
    assert reply["booking"]["status"] == "awaiting_confirmation"
    assert "Please confirm your interview details" in reply["answer"]
    assert "Prabhat Kumar Sardar" in reply["answer"] and "11:00 AM" in reply["answer"]
    assert await _bookings(container) == []  # nothing saved before confirmation

    reply = await chat.say("Yes, confirm it.", Intent.CONFIRM_BOOKING)
    assert reply["booking"]["status"] == "confirmed"
    booking_id = reply["booking"]["booking_id"]
    assert f"Your booking ID is {booking_id}" in reply["answer"]

    [stored] = await _bookings(container)
    assert str(stored.id) == booking_id
    assert stored.email == "prabhat@example.com"
    assert stored.status is BookingStatus.CONFIRMED
    local = stored.scheduled_at.astimezone(settings.timezone)
    assert (local.date().isoformat(), local.time()) == (tomorrow, dt.time(11, 0))
    assert stored.scheduled_at.utcoffset() == dt.timedelta(0)  # stored as UTC
    # Pending state is cleared after success.
    assert await container.redis.get(f"chat:{chat.session_id}:booking") is None


async def test_all_details_in_one_message(
    client: AsyncClient, fake_llm: FakeLLM, settings: Settings
) -> None:
    chat = Conversation(client, fake_llm)
    reply = await chat.say(
        "Book an interview for Sita Sharma, sita@example.com, tomorrow at 2:30 PM",
        Intent.BOOK_INTERVIEW,
        full_name="Sita Sharma",
        email="sita@example.com",
        date=_tomorrow(settings),
        time="14:30",
    )
    assert reply["booking"]["status"] == "awaiting_confirmation"
    assert reply["booking"]["missing_fields"] == []


async def test_invalid_email_is_rejected(client: AsyncClient, fake_llm: FakeLLM) -> None:
    chat = Conversation(client, fake_llm)
    await chat.say("Book an interview, I'm Ram Thapa", Intent.BOOK_INTERVIEW, full_name="Ram Thapa")
    reply = await chat.say("ram@", Intent.PROVIDE_BOOKING_INFO, email="ram@")
    assert "not a valid email" in reply["answer"]
    assert reply["booking"]["email"] is None
    assert reply["booking"]["missing_fields"][0] == "email"


async def test_past_date_rejected(
    client: AsyncClient, fake_llm: FakeLLM, settings: Settings
) -> None:
    chat = Conversation(client, fake_llm)
    yesterday = (kathmandu_today(settings) - dt.timedelta(days=1)).isoformat()
    reply = await chat.say(
        "Yesterday at 10",
        Intent.BOOK_INTERVIEW,
        full_name="Ram Thapa",
        email="ram@example.com",
        date=yesterday,
        time="10:00",
    )
    assert "in the past" in reply["answer"]
    assert reply["booking"]["date"] is None
    assert reply["booking"]["status"] == "collecting"


async def test_past_time_today_rejected(settings: Settings, container: Container) -> None:
    fixed_now = dt.datetime.combine(
        kathmandu_today(settings), dt.time(15, 10), tzinfo=settings.timezone
    )
    async with container.session_factory() as session:
        service = BookingService(session, settings, clock=lambda: fixed_now)
        outcome = await service.handle(
            Intent.BOOK_INTERVIEW,
            intent(
                Intent.BOOK_INTERVIEW,
                full_name="Ram Thapa",
                email="ram@example.com",
                date=fixed_now.date().isoformat(),
                time="11:00",
            ).booking,
            None,
            "session",
        )
    assert "already passed" in outcome.reply
    assert outcome.pending is not None and outcome.pending.time is None


async def test_relative_date_context_given_to_llm(settings: Settings) -> None:
    """The LLM resolves 'tomorrow'/'next Monday' from an explicit calendar we provide."""
    now = dt.datetime(2026, 12, 22, 10, 0, tzinfo=settings.timezone)  # a Tuesday
    prompt = build_intent_prompt("next Monday at 10", [], None, now)
    assert "Tuesday, 2026-12-22 10:00" in prompt
    assert "- Wednesday 2026-12-23" in prompt  # tomorrow
    assert "- Monday 2026-12-28" in prompt  # next Monday
    assert "<latest_user_message>\nnext Monday at 10\n</latest_user_message>" in prompt


async def test_ambiguous_time_asks_for_clarification(
    client: AsyncClient, fake_llm: FakeLLM
) -> None:
    chat = Conversation(client, fake_llm)
    await chat.say(
        "Book an interview", Intent.BOOK_INTERVIEW, full_name="Ram Thapa", email="ram@example.com"
    )
    reply = await chat.say(
        "at 5",
        Intent.PROVIDE_BOOKING_INFO,
        time_is_ambiguous=True,
        clarification_question="Did you mean 5 AM or 5 PM?",
    )
    assert "Did you mean 5 AM or 5 PM?" in reply["answer"]
    assert reply["booking"]["time"] is None


async def test_booking_correction(
    client: AsyncClient, fake_llm: FakeLLM, settings: Settings
) -> None:
    chat = Conversation(client, fake_llm)
    tomorrow = _tomorrow(settings)
    await chat.say(
        "Book",
        Intent.BOOK_INTERVIEW,
        full_name="Ram Thapa",
        email="ram@example.com",
        date=tomorrow,
        time="10:00",
    )
    reply = await chat.say(
        "Actually make it 3 PM and my email is ram.thapa@example.com",
        Intent.MODIFY_BOOKING,
        time="15:00",
        email="ram.thapa@example.com",
    )
    assert reply["booking"]["status"] == "awaiting_confirmation"
    assert reply["booking"]["time"] == "15:00:00"
    assert reply["booking"]["email"] == "ram.thapa@example.com"
    assert "3:00 PM" in reply["answer"]


async def test_confirm_requires_complete_booking(
    client: AsyncClient, fake_llm: FakeLLM, container: Container
) -> None:
    chat = Conversation(client, fake_llm)
    reply = await chat.say("confirm", Intent.CONFIRM_BOOKING)
    assert "no interview booking waiting for confirmation" in reply["answer"]

    await chat.say("Book", Intent.BOOK_INTERVIEW, full_name="Ram Thapa")
    reply = await chat.say("yes confirm", Intent.CONFIRM_BOOKING)
    assert reply["booking"]["status"] == "collecting"
    assert await _bookings(container) == []


async def test_pending_booking_cancellation(
    client: AsyncClient, fake_llm: FakeLLM, container: Container
) -> None:
    chat = Conversation(client, fake_llm)
    await chat.say("Book", Intent.BOOK_INTERVIEW, full_name="Ram Thapa", email="ram@example.com")
    reply = await chat.say("Never mind, cancel it", Intent.CANCEL_BOOKING)
    assert reply["booking"]["status"] == "cancelled"
    assert "cancelled" in reply["answer"]
    assert await container.redis.get(f"chat:{chat.session_id}:booking") is None
    reply = await chat.say("cancel", Intent.CANCEL_BOOKING)
    assert "no interview booking in progress" in reply["answer"]
    assert await _bookings(container) == []


async def _book(
    client: AsyncClient, llm: FakeLLM, name: str, email: str, date: str, time: str
) -> dict:
    chat = Conversation(client, llm)
    await chat.say("Book", Intent.BOOK_INTERVIEW, full_name=name, email=email, date=date, time=time)
    return await chat.say("yes", Intent.CONFIRM_BOOKING)


async def test_duplicate_booking_prevented(
    client: AsyncClient, fake_llm: FakeLLM, container: Container, settings: Settings
) -> None:
    tomorrow = _tomorrow(settings)
    first = await _book(client, fake_llm, "Ram Thapa", "ram@example.com", tomorrow, "10:00")
    assert first["booking"]["status"] == "confirmed"
    second = await _book(client, fake_llm, "Ram Thapa", "RAM@example.com", tomorrow, "13:00")
    assert second["booking"]["status"] == "duplicate"
    assert "already have an interview booked" in second["answer"]
    assert len(await _bookings(container)) == 1


async def test_conflicting_slot_rejected(
    client: AsyncClient, fake_llm: FakeLLM, container: Container, settings: Settings
) -> None:
    tomorrow = _tomorrow(settings)
    await _book(client, fake_llm, "Ram Thapa", "ram@example.com", tomorrow, "10:00")

    chat = Conversation(client, fake_llm)
    reply = await chat.say(
        "Book",
        Intent.BOOK_INTERVIEW,
        full_name="Sita Sharma",
        email="sita@example.com",
        date=tomorrow,
        time="10:00",
    )
    assert "already booked" in reply["answer"]
    assert reply["booking"]["time"] is None
    assert len(await _bookings(container)) == 1


async def test_concurrent_confirmations_only_one_wins(
    client: AsyncClient, fake_llm: FakeLLM, container: Container, settings: Settings
) -> None:
    """Two sessions reach confirmation for the same slot; the DB index allows only one."""
    tomorrow = _tomorrow(settings)
    sessions = []
    for name, email in [("Ram Thapa", "ram@example.com"), ("Sita Sharma", "sita@example.com")]:
        chat = Conversation(client, fake_llm)
        await chat.say(
            "Book", Intent.BOOK_INTERVIEW, full_name=name, email=email, date=tomorrow, time="16:00"
        )
        sessions.append(chat)

    fake_llm.intents.extend([intent(Intent.CONFIRM_BOOKING), intent(Intent.CONFIRM_BOOKING)])
    responses = await asyncio.gather(
        *(
            client.post("/api/v1/chat", json={"session_id": c.session_id, "message": "yes"})
            for c in sessions
        )
    )
    statuses = sorted(r.json()["booking"]["status"] for r in responses)
    assert statuses == ["collecting", "confirmed"]
    assert len(await _bookings(container)) == 1


async def test_database_failure_never_claims_confirmation(
    client: AsyncClient, fake_llm: FakeLLM, container: Container, settings: Settings, monkeypatch
) -> None:
    from sqlalchemy.exc import OperationalError

    from app.repositories.booking_repository import BookingRepository

    chat = Conversation(client, fake_llm)
    await chat.say(
        "Book",
        Intent.BOOK_INTERVIEW,
        full_name="Ram Thapa",
        email="ram@example.com",
        date=_tomorrow(settings),
        time="10:00",
    )

    async def broken_add(self: BookingRepository, booking: InterviewBooking) -> None:
        raise OperationalError("INSERT", {}, Exception("db down"))

    monkeypatch.setattr(BookingRepository, "add", broken_add)
    reply = await chat.say("yes", Intent.CONFIRM_BOOKING)
    assert "NOT confirmed" in reply["answer"]
    assert reply["booking"]["status"] == "awaiting_confirmation"
    assert reply["booking"]["booking_id"] is None
    # Pending state kept so the user can retry.
    assert await container.redis.get(f"chat:{chat.session_id}:booking") is not None


async def test_document_question_during_booking_keeps_state(
    client: AsyncClient, fake_llm: FakeLLM
) -> None:
    chat = Conversation(client, fake_llm)
    await chat.say("Book", Intent.BOOK_INTERVIEW, full_name="Ram Thapa")
    fake_llm.rewrites.append("What is the leave policy?")
    reply = await chat.say("What is the leave policy?", Intent.DOCUMENT_QUERY)
    assert reply["intent"] == "document_query"
    assert "still in progress" in reply["answer"]
    assert reply["booking"]["full_name"] == "Ram Thapa"


async def test_booking_details_without_session_start_booking(
    client: AsyncClient, fake_llm: FakeLLM
) -> None:
    """The LLM says 'provide_booking_info' but no booking exists: Python normalises it."""
    chat = Conversation(client, fake_llm)
    reply = await chat.say(
        "My name is Ram Thapa", Intent.PROVIDE_BOOKING_INFO, full_name="Ram Thapa"
    )
    assert reply["intent"] == "book_interview"
    assert reply["booking"]["full_name"] == "Ram Thapa"


async def test_booking_id_is_uuid(
    client: AsyncClient, fake_llm: FakeLLM, settings: Settings
) -> None:
    reply = await _book(
        client, fake_llm, "Hari Rai", "hari@example.com", _tomorrow(settings), "09:00"
    )
    uuid.UUID(reply["booking"]["booking_id"])
