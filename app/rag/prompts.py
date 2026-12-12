"""Prompt templates for grounded answering."""

from app.models.rag import RetrievedChunk

# Exact reply the model must give when the context does not contain the answer
FALLBACK_ANSWER = "I don't know based on the provided documents."

GROUNDED_PROMPT = """You are a document question-answering assistant.

Answer the question using ONLY the numbered context passages below.
Rules:
- Cite every fact with the passage number in square brackets, e.g. [1] or [2][3].
- A passage's "document title" and "section" labels are part of the document and may be used,
  e.g. to name the unit or chapter. An "outline" passage lists the document's topics by page.
- Do not use outside knowledge and do not guess.
- If the passages do not contain the answer, reply with exactly: {fallback}
- Be concise.

Context:
{context}

Question: {question}

Answer:"""


def build_context(chunks: list[RetrievedChunk]) -> str:
    """Number each chunk and tag it with its source for the model."""
    return "\n\n".join(_passage(i, chunk) for i, chunk in enumerate(chunks, start=1))


def _passage(index: int, chunk: RetrievedChunk) -> str:
    if chunk.kind == "outline":
        return f"[{index}] (source: {chunk.document_name}, outline)\n{chunk.text}"
    header = f"[{index}] (source: {chunk.document_name}, page {chunk.page_number})"
    if chunk.context:
        # "Title > heading" -> tells the model which unit/section this passage is from
        header += f"\ndocument title / section: {chunk.context}"
    return f"{header}\n{chunk.text}"


def build_grounded_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    return GROUNDED_PROMPT.format(
        fallback=FALLBACK_ANSWER,
        context=build_context(chunks),
        question=question.strip(),
    )
