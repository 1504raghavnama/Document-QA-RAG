"""Pure metric functions for retrieval and answer quality."""

import re
from statistics import mean

from app.eval.dataset import RelevantSource


def _matches(document_name: str, page_number: int, source: RelevantSource) -> bool:
    if document_name != source.document_name:
        return False
    return source.page_number is None or source.page_number == page_number


def is_relevant(document_name: str, page_number: int, relevant: list[RelevantSource]) -> bool:
    return any(_matches(document_name, page_number, source) for source in relevant)


def reciprocal_rank(retrieved: list[tuple[str, int]], relevant: list[RelevantSource]) -> float:
    """1/rank of the first relevant chunk (0 if none). retrieved = [(document_name, page)]."""
    for rank, (name, page) in enumerate(retrieved, start=1):
        if is_relevant(name, page, relevant):
            return 1.0 / rank
    return 0.0


def source_recall(retrieved: list[tuple[str, int]], relevant: list[RelevantSource]) -> float:
    """Share of the expected sources found among the retrieved chunks."""
    if not relevant:
        return 0.0
    found = sum(any(_matches(name, page, source) for name, page in retrieved) for source in relevant)
    return found / len(relevant)


CITATION = re.compile(r"\[\d+\]")


def _mentions(text: str, fact: str) -> bool:
    """Whole-word, case-insensitive match: "3" matches "3 days" but not "30" or "[3]"."""
    return re.search(rf"(?<!\w){re.escape(fact)}(?!\w)", text, re.IGNORECASE) is not None


def fact_recall(answer: str, must_include: list[str]) -> float | None:
    """Share of required facts mentioned in the answer (None if none are defined)."""
    if not must_include:
        return None
    # Citation markers like [3] must not count as the number 3
    text = CITATION.sub(" ", answer)
    return sum(_mentions(text, fact) for fact in must_include) / len(must_include)


def safe_mean(values: list[float | None]) -> float | None:
    """Mean of the non-None values, rounded; None if there are none."""
    present = [v for v in values if v is not None]
    return round(mean(present), 4) if present else None
