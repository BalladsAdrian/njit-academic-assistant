"""Generate text embeddings with the Gemini API."""

from google import genai
from google.genai import types

from app.config import get_settings

EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIMENSIONS = 768  # must match vector(768) in db/schema.sql
BATCH_SIZE = 100


def _client() -> genai.Client:
    return genai.Client(api_key=get_settings().gemini_api_key)


def _embed(texts: list[str], task_type: str, client: genai.Client | None = None) -> list[list[float]]:
    client = client or _client()
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        result = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSIONS,
            ),
        )
        vectors.extend(list(e.values) for e in result.embeddings)
    return vectors


def embed_documents(texts: list[str], client: genai.Client | None = None) -> list[list[float]]:
    """Embed chunks of source documents (for storing in the database)."""
    return _embed(texts, "RETRIEVAL_DOCUMENT", client)


def embed_query(text: str, client: genai.Client | None = None) -> list[float]:
    """Embed a student's question (for searching the database)."""
    return _embed([text], "RETRIEVAL_QUERY", client)[0]
