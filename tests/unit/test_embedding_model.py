"""Tests against the real all-MiniLM-L6-v2 model (marker: ``model``).

Run with ``pytest -m model``. The first run downloads ~90 MB from Hugging Face.
"""

import math

import pytest

from app.services.embedding_service import SentenceTransformerEmbedder

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(
        "sentence-transformers/all-MiniLM-L6-v2", expected_dimension=384, batch_size=8
    )


async def test_dimension_normalisation_and_similarity(
    embedder: SentenceTransformerEmbedder,
) -> None:
    vectors = await embedder.embed(
        [
            "Employees get 18 days of annual leave.",
            "How many vacation days do staff receive?",
            "The cafeteria serves lunch at noon.",
        ]
    )
    assert embedder.dimension == 384
    assert all(len(v) == 384 for v in vectors)
    assert all(math.isclose(sum(x * x for x in v), 1.0, rel_tol=1e-4) for v in vectors)

    def cosine(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert cosine(vectors[0], vectors[1]) > cosine(vectors[0], vectors[2])


def test_token_counting_matches_model_limit(embedder: SentenceTransformerEmbedder) -> None:
    assert embedder.max_tokens == 256
    short, long = embedder.count_tokens(["hello world", "word " * 400])
    assert short == 4  # [CLS] hello world [SEP]
    assert long > embedder.max_tokens


def test_wrong_dimension_is_rejected() -> None:
    with pytest.raises(RuntimeError, match="384-d"):
        SentenceTransformerEmbedder(
            "sentence-transformers/all-MiniLM-L6-v2", expected_dimension=768, batch_size=8
        )
