"""OCR with Gemini's vision model, for servers without Tesseract (e.g. Vercel)."""

from google import genai
from google.genai import types

from app.core.config import settings
from app.core.exceptions import ExternalServiceError
from app.services.retry import call_with_retry

OCR_PROMPT = (
    "Transcribe all text on this page exactly as written, in reading order. "
    "Keep headings and bullet points on separate lines. Output only the text."
)


class GeminiOCR:
    def __init__(self, client=None, model: str | None = None):
        self.model = model or settings.gemini_model
        # `client` can be injected (e.g. a mock in tests)
        self.client = client or genai.Client(api_key=settings.gemini_api_key)

    def image_to_text(self, png_bytes: bytes) -> str:
        try:
            response = call_with_retry(
                lambda: self.client.models.generate_content(
                    model=self.model,
                    contents=[types.Part.from_bytes(data=png_bytes, mime_type="image/png"), OCR_PROMPT],
                    config=types.GenerateContentConfig(
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                )
            )
        except Exception as exc:  # SDK raises several error types
            raise ExternalServiceError(f"OCR request failed: {exc}") from exc
        return (response.text or "").strip()
