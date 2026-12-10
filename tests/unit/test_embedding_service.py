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
