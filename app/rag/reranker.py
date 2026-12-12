"""Optional LLM reranker: asks Gemini to order candidate chunks by relevance."""

import json
import logging
import re

from app.core.exceptions import ExternalServiceError
from app.models.rag import RetrievedChunk
from app.services.llm_service import LLMService

logger = logging.getLogger(__name__)

RERANK_PROMPT = """Rank the passages by how well they help answer the question.
Return ONLY a JSON list of passage numbers, most relevant first, e.g. [3, 1].
Leave out irrelevant passages. If none are relevant, return [].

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
        if order is None:
            logger.warning("Reranking skipped: could not parse %r", reply[:100])
            return chunks
        # Chunks the model left out are treated as irrelevant ([] = none relevant)
        return [chunks[i - 1] for i in order]

    @staticmethod
    def _parse(reply: str, count: int) -> list[int] | None:
        """Read the first JSON list of passage numbers; None if there isn't a valid one."""
        match = re.search(r"\[[^\[\]]*\]", reply)
        if not match:
            return None
        try:
            values = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(values, list):
            return None
        order: list[int] = []
        for value in values:
            # Keep unique, in-range integers in the model's order
            if isinstance(value, int) and 1 <= value <= count and value not in order:
                order.append(value)
        return order
