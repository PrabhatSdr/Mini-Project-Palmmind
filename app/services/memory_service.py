"""Session-scoped conversation memory and pending booking state in Redis."""

import logging
from dataclasses import dataclass, field

from pydantic import ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.db.base import utc_now
from app.schemas.booking import PendingBooking
from app.schemas.chat import ChatMessage

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SessionState:
    """Everything loaded from Redis at the start of a chat turn."""

    history: list[ChatMessage] = field(default_factory=list)
    pending_booking: PendingBooking | None = None
    available: bool = True


class MemoryService:
    """Stores chat history as a capped Redis list and booking state as a JSON string.

    Keys (all namespaced by session id, so sessions are isolated)::

        chat:{session_id}:messages  -> LIST of JSON messages, oldest first
        chat:{session_id}:booking   -> STRING (JSON PendingBooking)

    Both keys share a sliding TTL refreshed on every write. All Redis
    failures are caught and logged: chat keeps working without memory
    instead of returning an error.

    Args:
        redis: Async Redis client.
        ttl_seconds: Inactivity period after which a session expires.
        max_messages: Maximum messages retained per session (oldest trimmed).
        window: Number of recent messages loaded as LLM context.
    """

    def __init__(self, redis: Redis, ttl_seconds: int, max_messages: int, window: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds
        self._max_messages = max_messages
        self._window = window

    @staticmethod
    def _messages_key(session_id: str) -> str:
        return f"chat:{session_id}:messages"

    @staticmethod
    def _booking_key(session_id: str) -> str:
        return f"chat:{session_id}:booking"

    async def load(self, session_id: str) -> SessionState:
        """Load recent history and pending booking; degrade gracefully on failure."""
        try:
            async with self._redis.pipeline(transaction=False) as pipe:
                pipe.lrange(self._messages_key(session_id), -self._window, -1)
                pipe.get(self._booking_key(session_id))
                raw_messages, raw_booking = await pipe.execute()
        except RedisError:
            logger.warning("Redis unavailable; continuing without memory", exc_info=True)
            return SessionState(available=False)

        history: list[ChatMessage] = []
        for raw in raw_messages:
            try:
                history.append(ChatMessage.model_validate_json(raw))
            except ValidationError:
                logger.warning("Skipping corrupt chat message", extra={"session_id": session_id})
        pending: PendingBooking | None = None
        if raw_booking:
            try:
                pending = PendingBooking.model_validate_json(raw_booking)
            except ValidationError:
                logger.warning("Discarding corrupt booking state", extra={"session_id": session_id})
        return SessionState(history=history, pending_booking=pending)

    async def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        pending_booking: PendingBooking | None,
    ) -> bool:
        """Atomically append both messages, trim, update booking state and refresh TTLs.

        Returns:
            ``True`` if saved, ``False`` if Redis was unavailable.
        """
        messages_key = self._messages_key(session_id)
        booking_key = self._booking_key(session_id)
        now = utc_now().isoformat()
        entries = [
            ChatMessage(role="user", content=user_message, timestamp=now).model_dump_json(),
            ChatMessage(
                role="assistant", content=assistant_message, timestamp=now
            ).model_dump_json(),
        ]
        try:
            async with self._redis.pipeline(transaction=True) as pipe:
                pipe.rpush(messages_key, *entries)
                pipe.ltrim(messages_key, -self._max_messages, -1)
                pipe.expire(messages_key, self._ttl)
                if pending_booking is None:
                    pipe.delete(booking_key)
                else:
                    pipe.set(booking_key, pending_booking.model_dump_json(), ex=self._ttl)
                await pipe.execute()
        except RedisError:
            logger.warning("Failed to save conversation to Redis", exc_info=True)
            return False
        return True

    async def get_ttl(self, session_id: str) -> int:
        """Remaining TTL in seconds of the session's history (-2 if missing)."""
        return int(await self._redis.ttl(self._messages_key(session_id)))
