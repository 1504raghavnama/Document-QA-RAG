"""FastAPI dependency providers (overridable in tests)."""

from functools import lru_cache

from app.services.llm_service import LLMService


@lru_cache
def get_llm_service() -> LLMService:
    # Created lazily on first request, so the app can start without an API key
    return LLMService()
