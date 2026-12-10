from unittest.mock import MagicMock

from app.services.llm_service import LLMService


def test_generate_returns_model_text():
    # Mock the Gemini client so no network call is made
    client = MagicMock()
    client.models.generate_content.return_value.text = "LLM service working."

    llm = LLMService(model="test-model", client=client)

    assert llm.generate("ping") == "LLM service working."
    client.models.generate_content.assert_called_once_with(model="test-model", contents="ping")


def test_generate_handles_empty_reply():
    client = MagicMock()
    client.models.generate_content.return_value.text = None

    assert LLMService(client=client).generate("ping") == ""
