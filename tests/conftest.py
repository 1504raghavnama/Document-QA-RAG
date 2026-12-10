"""Shared pytest fixtures and offline fakes for Gemini."""

import hashlib
import math
import re
from pathlib import Path

import pytest

from app.models.document import DocumentChunk
from app.rag.vector_store import VectorStore

FIXTURES_DIR = Path(__file__).parent / "fixtures"
WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder.

    Texts that share words get similar vectors, so retrieval behaves
    realistically without calling the Gemini API.
    """

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for word in WORD.findall(text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimensions
            vector[bucket] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)


class FakeLLM:
    """Returns a fixed reply and records the prompts it received."""

    def __init__(self, reply: str = "Refunds are allowed within 30 days [1]."):
        self.reply = reply
        self.prompts: list[str] = []

    def generate(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture
def sample_pdf() -> Path:
    return FIXTURES_DIR / "sample.pdf"


@pytest.fixture
def empty_pdf() -> Path:
    return FIXTURES_DIR / "empty.pdf"


@pytest.fixture
def fake_embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM()


@pytest.fixture
def vector_store(tmp_path) -> VectorStore:
    # Unique collection per test keeps Chroma state isolated
    return VectorStore(tmp_path / "chroma", collection_name=f"test_{tmp_path.name}")


def make_chunk(text: str, name: str = "doc.pdf", page: int = 1, n: int = 1) -> DocumentChunk:
    return DocumentChunk(chunk_id=f"{name}-{page}-{n}", document_name=name, page_number=page, text=text)
