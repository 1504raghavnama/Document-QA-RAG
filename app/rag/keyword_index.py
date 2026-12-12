"""BM25 keyword index for exact-term matching (codes, names, numbers).

Dense embeddings capture meaning but often miss exact tokens such as
"ERR-4012" or "Section 7.3"; BM25 catches those.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass

# Split on whitespace and punctuation except "-" and ".", so codes like "err-4012"
# and "v2.1" stay whole and any script (café, नमस्ते) is kept with its vowel marks
TOKEN = re.compile(r"[^\s!\"#$%&'()*+,/:;<=>?@\[\\\]^`{|}~“”‘’«»]+")

# Very common words that carry no search signal
STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or s that the this "
    "to was what when where which who why will with you your".split()
)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens; keeps codes like 'err-4012' or '7.3' intact.

    Hyphenated tokens also yield their parts ("unit-5" -> "unit-5", "unit", "5"),
    so a question saying "unit" still matches a heading written "Unit-5".
    """
    result: list[str] = []
    for token in (t.strip("-.") for t in TOKEN.findall(text.lower())):
        if not token:
            continue
        result.append(token)
        if "-" in token:
            result.extend(part for part in token.split("-") if part)
    return [t for t in result if t not in STOPWORDS]


@dataclass
class _Doc:
    chunk_id: str  # the store's unique key for the chunk
    document_name: str
    term_counts: Counter
    length: int
    owner: str = ""


class BM25Index:
    """In-memory BM25 (Okapi) index over chunk texts."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs: list[_Doc] = []
        self.doc_freq: Counter = Counter()
        self.avg_length = 0.0

    def build(self, chunks: list[tuple]) -> "BM25Index":
        """chunks: (key, document_name, text) or (key, document_name, text, owner) tuples."""
        self.docs = []
        self.doc_freq = Counter()
        for chunk_id, document_name, text, *rest in chunks:
            tokens = tokenize(text)
            counts = Counter(tokens)
            self.docs.append(_Doc(chunk_id, document_name, counts, len(tokens), rest[0] if rest else ""))
            self.doc_freq.update(counts.keys())
        self.avg_length = sum(d.length for d in self.docs) / len(self.docs) if self.docs else 0.0
        return self

    def search(
        self,
        query: str,
        top_n: int,
        document_name: str | None = None,
        owners: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Return (key, bm25_score) pairs with score > 0, best first.

        `owners` limits results to chunks those owners may see (their uploads + samples).
        """
        terms = set(tokenize(query))
        if not terms or not self.docs:
            return []

        total = len(self.docs)
        scored = []
        for doc in self.docs:
            if document_name and doc.document_name != document_name:
                continue
            if owners is not None and doc.owner not in owners:
                continue
            score = 0.0
            for term in terms:
                tf = doc.term_counts.get(term, 0)
                if not tf:
                    continue
                df = self.doc_freq[term]
                idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                # Length normalisation: long chunks don't win just by repeating words
                norm = self.k1 * (1 - self.b + self.b * doc.length / (self.avg_length or 1))
                score += idf * tf * (self.k1 + 1) / (tf + norm)
            if score > 0:
                scored.append((doc.chunk_id, score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:top_n]


def term_coverage(query: str, text: str) -> float:
    """Fraction of the query's meaningful terms that appear in the text (0-1)."""
    terms = set(tokenize(query))
    if not terms:
        return 0.0
    return len(terms & set(tokenize(text))) / len(terms)
