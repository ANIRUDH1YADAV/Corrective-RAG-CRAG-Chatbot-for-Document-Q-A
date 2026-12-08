from google import genai
from google.genai import types

from core.config import (
    EMBED_BATCH_SIZE,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    GEMINI_API_KEY,
)


_client = None


def _get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured in the environment."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def _embed(texts: list[str], task_type: str) -> list[list[float]]:
    if not texts:
        return []

    response = _get_client().models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=EMBEDDING_DIMENSION,
        ),
    )

    return [embedding.values for embedding in response.embeddings]


def embed_text(text: str) -> list[float]:
    """Embed a query for retrieval using Gemini Embeddings."""
    return _embed([text], "RETRIEVAL_QUERY")[0]


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed document chunks for retrieval using Gemini Embeddings.

    Sent in batches: the API rejects requests with too many inputs, which
    previously made large documents fail to index.
    """
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        vectors.extend(_embed(texts[start:start + EMBED_BATCH_SIZE], "RETRIEVAL_DOCUMENT"))
    if len(vectors) != len(texts):
        raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(vectors)}.")
    return vectors