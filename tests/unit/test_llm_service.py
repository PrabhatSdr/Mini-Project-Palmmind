"""GeminiLLMService tests: retries, timeouts and structured output (no network)."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from pydantic import SecretStr

from app.core.config import Settings
from app.core.exceptions import LLMServiceError
from app.schemas.chat import Intent, IntentResult, StandaloneQuery
from app.services.llm_service import GeminiLLMService, UnconfiguredLLMService


def _service(**overrides: Any) -> GeminiLLMService:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        gemini_api_key=SecretStr("test-key"),
        llm_retry_backoff_seconds=0,
        **overrides,
    )
    return GeminiLLMService(settings)


def _api_error(code: int) -> genai_errors.APIError:
    return genai_errors.APIError(code, {"error": {"message": "boom", "status": "X"}})


async def test_retries_transient_errors_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(llm_max_retries=2)
    calls = {"n": 0}

    async def flaky(prompt: str, config: Any) -> Any:
        calls["n"] += 1
        if calls["n"] < 3:
            raise _api_error(503)
        return SimpleNamespace(text="Hello", parsed=None)

    monkeypatch.setattr(service, "_generate", flaky)
    assert await service.generate_text("system", "hi") == "Hello"
    assert calls["n"] == 3


async def test_gives_up_after_max_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(llm_max_retries=1)
    calls = {"n": 0}

    async def always_429(prompt: str, config: Any) -> Any:
        calls["n"] += 1
        raise _api_error(429)

    monkeypatch.setattr(service, "_generate", always_429)
    with pytest.raises(LLMServiceError):
        await service.generate_text("system", "hi")
    assert calls["n"] == 2  # bounded: 1 try + 1 retry


async def test_non_retryable_error_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(llm_max_retries=3)
    calls = {"n": 0}

    async def bad_request(prompt: str, config: Any) -> Any:
        calls["n"] += 1
        raise _api_error(400)

    monkeypatch.setattr(service, "_generate", bad_request)
    with pytest.raises(LLMServiceError):
        await service.generate_text("system", "hi")
    assert calls["n"] == 1


async def test_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(llm_timeout_seconds=0.05, llm_max_retries=0)

    async def slow(prompt: str, config: Any) -> Any:
        await asyncio.sleep(1)

    monkeypatch.setattr(service, "_generate", slow)
    with pytest.raises(LLMServiceError):
        await service.generate_text("system", "hi")


async def test_structured_output_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()
    captured: dict[str, Any] = {}

    async def respond(prompt: str, config: Any) -> Any:
        captured["config"] = config
        return SimpleNamespace(text='{"intent": "book_interview", "booking": null}', parsed=None)

    monkeypatch.setattr(service, "_generate", respond)
    result = await service.generate_structured("system", "hi", IntentResult)
    assert result.intent is Intent.BOOK_INTERVIEW
    assert captured["config"].response_mime_type == "application/json"
    assert captured["config"].response_schema is IntentResult
    assert captured["config"].temperature == 0.0


async def test_malformed_structured_output(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()

    async def respond(prompt: str, config: Any) -> Any:
        return SimpleNamespace(text='{"intent": "hack_the_planet"}', parsed=None)

    monkeypatch.setattr(service, "_generate", respond)
    with pytest.raises(LLMServiceError, match="malformed"):
        await service.generate_structured("system", "hi", IntentResult)


async def test_empty_text_response(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service()

    async def respond(prompt: str, config: Any) -> Any:
        return SimpleNamespace(text="", parsed=None)

    monkeypatch.setattr(service, "_generate", respond)
    with pytest.raises(LLMServiceError, match="empty"):
        await service.generate_text("system", "hi")


async def test_unconfigured_service_raises() -> None:
    with pytest.raises(LLMServiceError, match="GEMINI_API_KEY"):
        await UnconfiguredLLMService().generate_text("s", "u")


@pytest.mark.parametrize("schema", [IntentResult, StandaloneQuery])
def test_schemas_convert_to_gemini_format(schema: type) -> None:
    """The SDK must accept our Pydantic models as response_schema."""
    from google.genai import _transformers, types

    converted = _transformers.t_schema(None, schema)  # type: ignore[arg-type]
    assert isinstance(converted, types.Schema)
