"""Live Gemini calls. Skipped by default; run with: pytest -m integration"""

import pytest

from app.core.config import settings
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not settings.gemini_api_key, reason="GEMINI_API_KEY not set"),
]


def test_gemini_responds():
    assert LLMService().generate("Reply with exactly: OK").strip()


def test_embeddings_have_configured_size():
    vector = EmbeddingService().embed_query("refund policy")
    assert len(vector) == settings.embedding_dimensions
