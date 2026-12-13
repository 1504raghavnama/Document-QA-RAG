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


@pytest.fixture(autouse=True)
def offline_settings(request, monkeypatch):
    """Offline tests never touch real Gemini, Qdrant Cloud or demo mode, whatever .env says."""
    if request.node.get_closest_marker("integration"):
        return
    from app.core.config import settings

    monkeypatch.setattr(settings, "gemini_api_key", "")
    monkeypatch.setattr(settings, "qdrant_url", "")
    monkeypatch.setattr(settings, "upstash_vector_url", "")
    monkeypatch.setattr(settings, "multi_user", False)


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


@pytest.fixture(params=["qdrant", "upstash"])
def vector_store(request, tmp_path):
    """Every store test runs on both backends: local Qdrant and (faked) Upstash Vector."""
    if request.param == "upstash":
        from app.rag.upstash_store import UpstashVectorStore
        from tests.fake_upstash import FakeUpstashIndex

        yield UpstashVectorStore(index=FakeUpstashIndex())
        return
    # A fresh on-disk Qdrant per test keeps state isolated
    store = VectorStore(tmp_path / "qdrant", collection_name="test")
    yield store
    store.client.close()


def qdrant_only(store) -> None:
    """Skip a test that checks Qdrant-specific behaviour."""
    if not isinstance(store, VectorStore):
        pytest.skip("Qdrant-specific")


def make_chunk(text: str, name: str = "doc.pdf", page: int = 1, n: int = 1) -> DocumentChunk:
    return DocumentChunk(chunk_id=f"{name}-{page}-{n}", document_name=name, page_number=page, text=text)


@pytest.fixture
def scanned_pdf(tmp_path) -> Path:
    """A PDF whose only page is an image of text (no text layer), like a scan."""
    import pymupdf

    with pymupdf.open() as source:
        page = source.new_page()
        page.insert_text((72, 100), "Warranty Policy", fontsize=28)
        page.insert_text((72, 150), "The warranty period is two years.", fontsize=20)
        png = page.get_pixmap(dpi=150).tobytes("png")

    path = tmp_path / "scanned.pdf"
    with pymupdf.open() as scanned:
        page = scanned.new_page()
        page.insert_image(page.rect, stream=png)
        scanned.save(path)
    return path


@pytest.fixture
def sample_docx(tmp_path) -> Path:
    import docx

    document = docx.Document()
    document.add_heading("Leave Policy", level=1)
    document.add_paragraph("Employees get 24 days of paid leave per year.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Type", "Days"
    table.cell(1, 0).text, table.cell(1, 1).text = "Sick", "10"
    document.add_paragraph("Unused leave can be carried forward.")

    path = tmp_path / "policy.docx"
    document.save(path)
    return path
