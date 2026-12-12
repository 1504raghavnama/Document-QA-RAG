"""Text embeddings with the Gemini embedding API."""

from typing import Protocol

from google import genai
from google.genai import types

from app.core.config import settings
from app.core.exceptions import ExternalServiceError
from app.services.retry import call_with_retry


class Embedder(Protocol):
    """Anything that turns text into vectors (real service or test fake)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class EmbeddingService:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
        client=None,
    ):
        self.model = model or settings.embedding_model
        self.dimensions = dimensions or settings.embedding_dimensions
        self.batch_size = batch_size or settings.embedding_batch_size
        # `client` can be injected (e.g. a mock in tests)
        self.client = client or self._create_client(api_key or settings.gemini_api_key)

    @staticmethod
    def _create_client(api_key: str):
        # Fail with a clear 502 instead of the SDK's generic error
        if not api_key:
            raise ExternalServiceError("GEMINI_API_KEY is not set. Add it to your .env file.")
        return genai.Client(api_key=api_key)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed chunks for storage, in batches (API limit per request)."""
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors.extend(self._embed(batch, "RETRIEVAL_DOCUMENT"))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a user question (different task type improves retrieval)."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        try:
            # Temporary errors (e.g. 503 "high demand") are retried with backoff
            result = call_with_retry(
                lambda: self.client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self.dimensions,
                    ),
                )
            )
        except Exception as exc:  # SDK raises several error types
            raise ExternalServiceError(f"Embedding request failed: {exc}") from exc

        return [list(embedding.values) for embedding in result.embeddings]
