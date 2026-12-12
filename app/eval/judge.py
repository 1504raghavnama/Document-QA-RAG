"""LLM-as-judge: Gemini scores faithfulness and relevance of an answer."""

import json
import logging
import re

from pydantic import BaseModel, Field, ValidationError

from app.core.exceptions import ExternalServiceError
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

JUDGE_PROMPT = """You are grading an answer produced by a retrieval-augmented assistant.

Score two things from 1 (worst) to 5 (best):
- faithfulness: is every claim in the answer supported by the context? (5 = fully supported, 1 = mostly invented)
- relevance: does the answer actually address the question? (5 = directly and completely, 1 = off-topic)

Reply with JSON only, e.g. {{"faithfulness": 5, "relevance": 4, "reason": "short explanation"}}

Question: {question}

Context:
{context}

Answer: {answer}
"""


class JudgeScore(BaseModel):
    faithfulness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    reason: str = ""


class LLMJudge:
    def __init__(self, llm: LLMService):
        self.llm = llm

    def score(self, question: str, answer: str, context: str) -> JudgeScore | None:
        """Return scores, or None if the call fails or the reply isn't valid JSON."""
        prompt = JUDGE_PROMPT.format(question=question, context=context, answer=answer)
        try:
            reply = self.llm.generate(prompt)
        except ExternalServiceError as exc:
            logger.warning("Judge call failed: %s", exc)
            return None
        return self._parse(reply)

    @staticmethod
    def _parse(reply: str) -> JudgeScore | None:
        # Models sometimes wrap JSON in ```json fences or add text around it
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        if not match:
            return None
        try:
            return JudgeScore.model_validate(json.loads(match.group(0)))
        except (json.JSONDecodeError, ValidationError):
            return None
