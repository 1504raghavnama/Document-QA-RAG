"""Manual smoke test for the Gemini API key.

Usage:  python -m scripts.check_gemini
"""

from app.services.llm_service import LLMService


def main() -> None:
    reply = LLMService().generate("Reply with exactly: Gemini connection successful.")
    print(reply)


if __name__ == "__main__":
    main()
