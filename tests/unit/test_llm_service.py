from unittest.mock import MagicMock

from app.services.llm_service import LLMService


def test_generate_returns_model_text():
    # Mock the Gemini client so no network call is made
    client = MagicMock()
    client.models.generate_content.return_value.text = "LLM service working."

    llm = LLMService(model="test-model", client=client)

    assert llm.generate("ping") == "LLM service working."
    call = client.models.generate_content.call_args.kwargs
    assert (call["model"], call["contents"]) == ("test-model", "ping")
    assert call["config"].automatic_function_calling.disable is True


def test_generate_handles_empty_reply():
    client = MagicMock()
    client.models.generate_content.return_value.text = None

    assert LLMService(client=client).generate("ping") == ""


def test_missing_api_key_raises_clear_error(monkeypatch):
    import pytest

    from app.core.config import settings
    from app.core.exceptions import ExternalServiceError
    from app.services.embedding_service import EmbeddingService

    monkeypatch.setattr(settings, "gemini_api_key", "")
    with pytest.raises(ExternalServiceError, match="GEMINI_API_KEY"):
        LLMService()
    with pytest.raises(ExternalServiceError, match="GEMINI_API_KEY"):
        EmbeddingService()
