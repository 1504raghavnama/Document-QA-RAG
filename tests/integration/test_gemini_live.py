"""Live Gemini call. Skipped by default; run with: pytest -m integration"""

import pytest

from app.core.config import settings
from app.services.llm_service import LLMService

pytestmark = pytest.mark.integration


@pytest.mark.skipif(not settings.gemini_api_key, reason="GEMINI_API_KEY not set")
def test_gemini_responds():
    reply = LLMService().generate("Reply with exactly: OK")
    assert reply.strip()
