"""Thin wrapper around the Google Gemini API."""

from google import genai

from app.core.config import settings
from app.core.exceptions import ExternalServiceError


class LLMService:
    def __init__(self, api_key: str | None = None, model: str | None = None, client=None):
        self.model = model or settings.gemini_model
        # `client` can be injected (e.g. a mock in tests)
        self.client = client or genai.Client(api_key=api_key or settings.gemini_api_key)

    def generate(self, prompt: str) -> str:
        """Send a prompt to Gemini and return the text reply."""
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
            )
        except Exception as exc:  # SDK raises several error types
            raise ExternalServiceError(f"LLM request failed: {exc}") from exc

        return response.text or ""
