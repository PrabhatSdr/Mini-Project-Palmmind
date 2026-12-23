"""Google Gemini client with timeouts, bounded retries and structured output."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Protocol, TypeVar

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from app.core.config import Settings
from app.core.exceptions import LLMServiceError

logger = logging.getLogger(__name__)

ModelT = TypeVar("ModelT", bound=BaseModel)
ResultT = TypeVar("ResultT")


class LLMClient(Protocol):
    """Interface used by the services; tests substitute a scripted fake."""

    async def generate_text(self, system_prompt: str, user_prompt: str) -> str: ...

    async def generate_structured(
        self, system_prompt: str, user_prompt: str, schema: type[ModelT]
    ) -> ModelT: ...


class UnconfiguredLLMService:
    """Used when no API key is set: ingestion still works, chat fails clearly."""

    _MESSAGE = "The chat feature is unavailable: GEMINI_API_KEY is not configured"

    async def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        raise LLMServiceError(self._MESSAGE)

    async def generate_structured(
        self, system_prompt: str, user_prompt: str, schema: type[ModelT]
    ) -> ModelT:
        raise LLMServiceError(self._MESSAGE)


def _is_retryable(exc: Exception) -> bool:
    if isinstance(exc, asyncio.TimeoutError):
        return True
    if isinstance(exc, genai_errors.APIError):
        return exc.code in {429, 500, 502, 503, 504}
    return False


class GeminiLLMService:
    """Calls Gemini through the official ``google-genai`` SDK.

    Args:
        settings: Provides API key, model name, temperature, timeout and retry policy.

    Raises:
        LLMServiceError: At construction if no API key is configured.
    """

    def __init__(self, settings: Settings) -> None:
        if settings.gemini_api_key is None or not settings.gemini_api_key.get_secret_value():
            raise LLMServiceError("GEMINI_API_KEY is not configured")
        self._client = genai.Client(api_key=settings.gemini_api_key.get_secret_value())
        self._model = settings.gemini_model
        self._temperature = settings.llm_temperature
        self._timeout = settings.llm_timeout_seconds
        self._max_retries = settings.llm_max_retries
        self._backoff = settings.llm_retry_backoff_seconds

    async def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        """Generate a free-text completion."""
        config = types.GenerateContentConfig(
            system_instruction=system_prompt, temperature=self._temperature
        )
        response = await self._call(lambda: self._generate(user_prompt, config))
        text = (response.text or "").strip()
        if not text:
            raise LLMServiceError("The language model returned an empty response")
        return text

    async def generate_structured(
        self, system_prompt: str, user_prompt: str, schema: type[ModelT]
    ) -> ModelT:
        """Generate JSON constrained to ``schema`` and validate it with Pydantic.

        Gemini's ``response_schema`` constrains decoding; Pydantic validation
        is still applied because model output is never trusted blindly.
        """
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=schema,
        )
        response = await self._call(lambda: self._generate(user_prompt, config))
        try:
            if isinstance(response.parsed, schema):
                return response.parsed
            return schema.model_validate_json(response.text or "")
        except ValidationError as exc:
            logger.warning(
                "LLM returned invalid structured output", extra={"schema": schema.__name__}
            )
            raise LLMServiceError("The language model returned malformed output") from exc

    async def _generate(
        self, prompt: str, config: types.GenerateContentConfig
    ) -> types.GenerateContentResponse:
        return await self._client.aio.models.generate_content(
            model=self._model, contents=prompt, config=config
        )

    async def _call(self, factory: Callable[[], Awaitable[ResultT]]) -> ResultT:
        """Run ``factory`` with a timeout and exponential-backoff retries."""
        attempt = 0
        while True:
            try:
                return await asyncio.wait_for(factory(), timeout=self._timeout)
            except Exception as exc:
                if attempt >= self._max_retries or not _is_retryable(exc):
                    logger.error(
                        "LLM call failed",
                        extra={"attempts": attempt + 1, "error": type(exc).__name__},
                    )
                    raise LLMServiceError("The language model is currently unavailable") from exc
                delay = self._backoff * (2**attempt)
                logger.warning("Retrying LLM call", extra={"attempt": attempt + 1, "delay": delay})
                await asyncio.sleep(delay)
                attempt += 1
