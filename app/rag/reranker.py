"""Optional LLM reranker: asks Gemini to order candidate chunks by relevance."""

import logging
import re

from app.core.exceptions import ExternalServiceError
from app.models.rag import RetrievedChunk
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

RERANK_PROMPT = """Rank the passages by how well they help answer the question.
Return ONLY the passage numbers, most relevant first, comma-separated (e.g. 3,1,2).
Leave out passages that are irrelevant.

Question: {question}

Passages:
{passages}

Ranking:"""

PASSAGE_PREVIEW = 600  # characters per passage sent to the reranker


class LLMReranker:
    def __init__(self, llm: LLMService):
        self.llm = llm

    def rerank(self, question: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return chunks in the model's order. On any failure keep the original order."""
        if len(chunks) < 2:
            return chunks

        passages = "\n\n".join(f"[{i}] {c.text[:PASSAGE_PREVIEW]}" for i, c in enumerate(chunks, start=1))
        try:
            reply = self.llm.generate(RERANK_PROMPT.format(question=question.strip(), passages=passages))
        except ExternalServiceError as exc:
            logger.warning("Reranking skipped: %s", exc)
            return chunks

        order = self._parse(reply, len(chunks))
        if not order:
            logger.warning("Reranking skipped: could not parse %r", reply[:100])
            return chunks
        # Chunks the model dropped are treated as irrelevant
        return [chunks[i - 1] for i in order]

    @staticmethod
    def _parse(reply: str, count: int) -> list[int]:
        """Extract unique, in-range passage numbers in order."""
        seen: list[int] = []
        for number in map(int, re.findall(r"\d+", reply)):
            if 1 <= number <= count and number not in seen:
                seen.append(number)
        return seen
