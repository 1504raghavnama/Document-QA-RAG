"""Prompt templates for grounded answering."""

from app.models.rag import RetrievedChunk

# Exact reply the model must give when the context does not contain the answer
FALLBACK_ANSWER = "I don't know based on the provided documents."

GROUNDED_PROMPT = """You are a document question-answering assistant.

Answer the question using ONLY the numbered context passages below.
Rules:
- Cite every fact with the passage number in square brackets, e.g. [1] or [2][3].
- Do not use outside knowledge and do not guess.
- If the passages do not contain the answer, reply with exactly: {fallback}
- Be concise.

Context:
{context}

Question: {question}

Answer:"""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number each chunk and tag it with its source for the model."""
    return "\n\n".join(
        f"[{i}] (source: {chunk.document_name}, page {chunk.page_number})\n{chunk.text}"
        for i, chunk in enumerate(chunks, start=1)
    )


def build_grounded_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return GROUNDED_PROMPT.format(
        fallback=FALLBACK_ANSWER,
        context=build_context(chunks),
        question=question.strip(),
    )
