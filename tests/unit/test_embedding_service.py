from unittest.mock import MagicMock

import pytest

from app.core.exceptions import ExternalServiceError
from app.services.embedding_service import EmbeddingService


def _client_returning(dim: int = 3):
    """Mock client whose embed_content returns one vector per input text."""
    client = MagicMock()

    def embed_content(model, contents, config):
        result = MagicMock()
        result.embeddings = [MagicMock(values=[float(i)] * dim) for i, _ in enumerate(contents)]
        return result

    client.models.embed_content.side_effect = embed_content
    return client


def test_embed_documents_batches_requests():
    client = _client_returning()
    service = EmbeddingService(model="m", dimensions=3, batch_size=2, client=client)

    vectors = service.embed_documents(["a", "b", "c", "d", "e"])

    assert len(vectors) == 5
    assert client.models.embed_content.call_count == 3  # 2 + 2 + 1


def test_task_types_differ_for_documents_and_queries():
    client = _client_returning()
    service = EmbeddingService(client=client)

    service.embed_documents(["chunk"])
    service.embed_query("question")

    task_types = [c.kwargs["config"].task_type for c in client.models.embed_content.call_args_list]
    assert task_types == ["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


def test_empty_input_makes_no_call():
    client = _client_returning()
    assert EmbeddingService(client=client).embed_documents([]) == []
    client.models.embed_content.assert_not_called()


def test_api_errors_are_wrapped():
    client = MagicMock()
    client.models.embed_content.side_effect = RuntimeError("quota exceeded")

    with pytest.raises(ExternalServiceError):
        EmbeddingService(client=client).embed_query("q")


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.slept = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_rate_limiter_paces_by_texts_per_minute():
    from app.services.embedding_service import RateLimiter

    clock = FakeClock()
    limiter = RateLimiter(per_minute=90, clock=clock.time, sleep=clock.sleep)

    limiter.acquire(90)   # fills the minute
    limiter.acquire(10)   # must wait for the window to clear

    assert clock.slept and 59.9 < clock.slept[0] < 60.2


def test_embedding_batches_capped_by_rate_limit():
    from app.services.embedding_service import RateLimiter

    clock = FakeClock()
    client = _client_returning()
    service = EmbeddingService(client=client, batch_size=100,
                               rate_limiter=RateLimiter(90, clock=clock.time, sleep=clock.sleep))

    vectors = service.embed_documents([f"t{i}" for i in range(200)])

    assert len(vectors) == 200
    sizes = [len(c.kwargs["contents"]) for c in client.models.embed_content.call_args_list]
    assert sizes == [90, 90, 20]
    assert len(clock.slept) == 2  # waited twice for the minute window


def test_zero_disables_pacing():
    from app.services.embedding_service import RateLimiter

    limiter = RateLimiter(0, sleep=lambda s: pytest.fail("should not sleep"))
    limiter.acquire(10_000)
