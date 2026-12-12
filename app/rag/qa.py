"""Question answering: retrieve -> prompt -> generate -> attach citations."""

import re

from app.models.rag import AskResponse, RetrievedChunk, Source
from app.rag.prompts import FALLBACK_ANSWER, build_grounded_prompt
from app.rag.retriever import Retriever
from app.services.llm_service import LLMService

CITATION_PATTERN = re.compile(r"\[(\d+)\]")
NON_LETTERS = re.compile(r"[^a-z ]+")
SNIPPET_LENGTH = 200


def _normalise(text: str) -> str:
    """Lower-case, unify "don't"/"do not" and drop punctuation so fallback detection
    survives curly apostrophes and missing full stops."""
    text = text.lower().replace("\u2019", "'").replace("don't", "do not")
    return " ".join(NON_LETTERS.sub(" ", text).split())


class QAPipeline:
    def __init__(self, retriever: Retriever, llm: LLMService):
        self.retriever = retriever
        self.llm = llm

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        document_name: str | None = None,
        owners: list[str] | None = None,
    ) -> AskResponse:
        chunks = self.retriever.retrieve(question, top_k=top_k, document_name=document_name, owners=owners)
        return self.answer_from_chunks(question, chunks)

    def answer_from_chunks(self, question: str, chunks: list[RetrievedChunk]) -> AskResponse:
        """Generate the grounded answer for already-retrieved chunks (used by evaluation)."""
        # Retrieval fallback: nothing relevant -> don't call the LLM at all
        if not chunks:
            return AskResponse(answer=FALLBACK_ANSWER, grounded=False, sources=[])

        answer = self.llm.generate(build_grounded_prompt(question, chunks)).strip()

        # Generation fallback: model said it can't answer, or returned nothing
        if not answer or _normalise(FALLBACK_ANSWER) in _normalise(answer):
            return AskResponse(answer=FALLBACK_ANSWER, grounded=False, sources=[])

        cited = {int(n) for n in CITATION_PATTERN.findall(answer)}
        return AskResponse(
            answer=answer,
            grounded=True,
            sources=self._build_sources(chunks, cited),
        )

    @staticmethod
    def _build_sources(chunks: list[RetrievedChunk], cited: set[int]) -> list[Source]:
        return [
            Source(
                index=i,
                document_name=chunk.document_name,
                page_number=chunk.page_number,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                snippet=chunk.text[:SNIPPET_LENGTH],
                cited=i in cited,
            )
            for i, chunk in enumerate(chunks, start=1)
        ]
