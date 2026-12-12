"""Text embeddings with the Gemini embedding API."""

import threading
import time
from collections import deque
from typing import Callable, Protocol

from google import genai
from google.genai import types

from app.core.config import settings
from app.core.exceptions import ExternalServiceError
from app.services.retry import call_with_retry


class Embedder(Protocol):
    """Anything that turns text into vectors (real service or test fake)."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class RateLimiter:
    """Sliding one-minute window: blocks until `count` more items fit under the limit.

    Shared by all requests in the process, so several uploads at once still stay under quota.
    """

    def __init__(self, per_minute: int, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        self.per_minute = per_minute
        self.clock = clock
        self.sleep = sleep
        self._sent: deque[tuple[float, int]] = deque()  # (timestamp, items)
        self._lock = threading.Lock()

    def acquire(self, count: int) -> None:
        if self.per_minute <= 0:
            return  # 0 disables pacing (e.g. paid tier)
        count = min(count, self.per_minute)
        with self._lock:
            while True:
                now = self.clock()
                # Forget batches older than a minute
                while self._sent and now - self._sent[0][0] >= 60:
                    self._sent.popleft()
                used = sum(n for _, n in self._sent)
                if used + count <= self.per_minute:
                    self._sent.append((now, count))
                    return
                # Wait until the oldest batch leaves the window
                self.sleep(60 - (now - self._sent[0][0]) + 0.05)


_shared_limiter: RateLimiter | None = None


def _default_limiter() -> RateLimiter:
    global _shared_limiter
    if _shared_limiter is None or _shared_limiter.per_minute != settings.embedding_texts_per_minute:
        _shared_limiter = RateLimiter(settings.embedding_texts_per_minute)
    return _shared_limiter


class EmbeddingService:
    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        dimensions: int | None = None,
        batch_size: int | None = None,
        client=None,
        rate_limiter: RateLimiter | None = None,
    ):
        self.model = model or settings.embedding_model
        self.dimensions = dimensions or settings.embedding_dimensions
        self.batch_size = batch_size or settings.embedding_batch_size
        self.rate_limiter = rate_limiter or _default_limiter()
        # A batch can't be bigger than the per-minute allowance
        if self.rate_limiter.per_minute > 0:
            self.batch_size = min(self.batch_size, self.rate_limiter.per_minute)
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
        # Pace requests so large documents don't hit the per-minute quota
        self.rate_limiter.acquire(len(texts))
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
