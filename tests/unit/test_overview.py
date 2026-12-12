"""Overview questions: document title, page headings, outline chunk and routing."""

import pytest

from app.models.document import DocumentPage
from app.rag.ingestion import IngestionPipeline
from app.rag.overview import (
    add_document_context,
    build_outline_chunk,
    document_title,
    is_overview_question,
    page_heading,
)
from app.rag.prompts import build_context
from app.rag.retriever import Retriever
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService


def _pages():
    # Mimics a lecture deck: title slide, then slides that start with their heading
    texts = [
        "Computer Vision\n\nUnit-5\nObject Detection using Deep learning\nby\nProf. X",
        "Review of CNN\n• CNNs learn features from pixels",
        "Review of CNN\n• Padding adds zeros around the border",
        "You Only Look Once (YOLO)\n• Single-stage detector",
    ]
    return [DocumentPage(document_name="cv.pdf", page_number=i, text=t) for i, t in enumerate(texts, start=1)]


@pytest.mark.parametrize(
    "question",
    [
        "what is the name of the unit?",
        "what are the topics in this unit",
        "Give me a summary of the document",
        "what is this pdf about?",
        "what does the chapter cover",
    ],
)
def test_overview_questions_detected(question):
    assert is_overview_question(question)


@pytest.mark.parametrize("question", ["what is padding?", "explain YOLO loss", "how does SSD match boxes"])
def test_fact_questions_not_overview(question):
    assert not is_overview_question(question)


def test_title_and_headings():
    pages = _pages()
    assert document_title(pages).startswith("Computer Vision Unit-5 Object Detection")
    assert page_heading(pages[3]) == "You Only Look Once (YOLO)"


def test_outline_merges_repeated_headings():
    pages = _pages()
    outline = build_outline_chunk("cv.pdf", document_title(pages), pages)

    assert outline.kind == "outline"
    assert "Title: Computer Vision Unit-5" in outline.text
    assert "- p. 2-3: Review of CNN" in outline.text
    assert "- p. 4: You Only Look Once (YOLO)" in outline.text


def test_chunks_get_title_and_heading_context():
    pages = _pages()
    chunks = add_document_context(ChunkingService().chunk_pages(pages), pages)
    padding = next(c for c in chunks if "Padding" in c.text)

    assert padding.context.endswith("> Review of CNN")
    assert padding.embedding_text().startswith("Computer Vision Unit-5")


def test_ingest_stores_outline_and_overview_question_gets_it(fake_embedder, vector_store, tmp_path):
    # Ingest from pages directly by stubbing the document service
    class PagesService(DocumentService):
        def extract_text(self, file_path, document_name=None):
            return _pages()

    pipeline = IngestionPipeline(PagesService(), ChunkingService(), fake_embedder, vector_store)
    pipeline.ingest(tmp_path / "cv.pdf", document_name="cv.pdf")

    assert [o.chunk_id for o in vector_store.get_outlines("cv.pdf")] == ["cv.pdf-outline"]

    retriever = Retriever(fake_embedder, vector_store, top_k=2, min_similarity=0.99)
    hits = retriever.retrieve("what is the name of the unit?")

    # Similarity gate would drop everything, but the outline is always included
    assert hits[0].kind == "outline"
    assert "Unit-5" in build_context(hits)


def test_fact_question_unaffected(fake_embedder, vector_store, tmp_path):
    class PagesService(DocumentService):
        def extract_text(self, file_path, document_name=None):
            return _pages()

    IngestionPipeline(PagesService(), ChunkingService(), fake_embedder, vector_store).ingest(
        tmp_path / "cv.pdf", document_name="cv.pdf"
    )
    hits = Retriever(fake_embedder, vector_store, top_k=1, min_similarity=0.1).retrieve("padding zeros border")

    assert "Padding" in hits[0].text
