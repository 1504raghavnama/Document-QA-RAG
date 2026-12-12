"""Thin wrapper around the Google Gemini API."""

from google import genai
from google.genai import types

from app.core.config import settings
from app.core.exceptions import ExternalServiceError
from app.services.retry import call_with_retry


# We never pass tools, so turn off the SDK's automatic function calling
# (also silences its "AFC" warnings in the console)
GENERATION_CONFIG = types.GenerateContentConfig(
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
)


class LLMService:
    def __init__(self, api_key: str | None = None, model: str | None = None, client=None):
        self.model = model or settings.gemini_model
        # `client` can be injected (e.g. a mock in tests)
        self.client = client or self._create_client(api_key or settings.gemini_api_key)

    @staticmethod
    def _create_client(api_key: str):
        # Fail with a clear 502 instead of the SDK's generic error
        if not api_key:
            raise ExternalServiceError("GEMINI_API_KEY is not set. Add it to your .env file.")
        return genai.Client(api_key=api_key)

    def generate(self, prompt: str) -> str:
        """Send a prompt to Gemini and return the text reply."""
        try:
            # Temporary errors (e.g. 503 "high demand") are retried with backoff
            response = call_with_retry(
                lambda: self.client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=GENERATION_CONFIG,
                )
            )
        except Exception as exc:  # SDK raises several error types
            raise ExternalServiceError(f"LLM request failed: {exc}") from exc

        return response.text or ""
