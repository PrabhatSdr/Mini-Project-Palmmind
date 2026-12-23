"""Deterministic test doubles for the embedding model and the LLM."""

import hashlib
import math
import re
from typing import TypeVar

from pydantic import BaseModel

from app.core.exceptions import EmbeddingError, LLMServiceError
from app.schemas.chat import IntentResult, StandaloneQuery

ModelT = TypeVar("ModelT", bound=BaseModel)
_WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Hashing bag-of-words embedder.

    Texts that share words get a high cosine similarity, which is enough to
    exercise retrieval logic without downloading a model.
    """

    def __init__(self, dimension: int = 384, max_tokens: int = 256) -> None:
        self._dimension = dimension
        self._max_tokens = max_tokens
        self.embedded_texts: list[str] = []
        self.fail = False

    @property
    def model_name(self) -> str:
        return "all-MiniLM-L6-v2"

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def count_tokens(self, texts: list[str]) -> list[int]:
        return [len(_WORD.findall(text.lower())) + 2 for text in texts]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise EmbeddingError("Failed to generate embeddings")
        self.embedded_texts.extend(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for word in _WORD.findall(text.lower()):
            if len(word) < 3:
                continue
            digest = hashlib.md5(word.encode(), usedforsecurity=False).digest()
            vector[int.from_bytes(digest[:4], "big") % self._dimension] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class FakeLLM:
    """Scripted LLM: queue the structured results and texts a test expects."""

    def __init__(self) -> None:
        self.intents: list[IntentResult] = []
        self.rewrites: list[str] = []
        self.texts: list[str] = []
        self.prompts: list[tuple[str, str]] = []
        self.fail = False

    async def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        self.prompts.append(("text", user_prompt))
        if self.fail:
            raise LLMServiceError("The language model is currently unavailable")
        return self.texts.pop(0) if self.texts else "Answer from the documents [1]."

    async def generate_structured(
        self, system_prompt: str, user_prompt: str, schema: type[ModelT]
    ) -> ModelT:
        self.prompts.append((schema.__name__, user_prompt))
        if self.fail:
            raise LLMServiceError("The language model is currently unavailable")
        if schema is IntentResult:
            result: BaseModel = self.intents.pop(0)
        elif schema is StandaloneQuery:
            result = StandaloneQuery(query=self.rewrites.pop(0))
        else:
            raise AssertionError(f"Unexpected schema {schema}")
        assert isinstance(result, schema)
        return result
