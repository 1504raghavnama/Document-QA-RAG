"""End-to-end live check: index a PDF and ask a question with real Gemini calls.

Usage:
    python -m scripts.demo_rag tests/fixtures/sample.pdf "What is the refund window?"

Uses a separate data folder (data/demo) so your real index is untouched.
"""

import sys
from pathlib import Path

from app.core.config import settings
from app.rag.ingestion import IngestionPipeline
from app.rag.qa import QAPipeline
from app.rag.reranker import LLMReranker
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService


def main(pdf_path: str, question: str) -> None:
    # Separate local index so your real documents are untouched
    store = VectorStore(Path(settings.data_dir) / "demo-run", collection_name="demo")
    embedder = EmbeddingService()

    ingest = IngestionPipeline(DocumentService(), ChunkingService(), embedder, store).ingest(pdf_path)
    print(f"Indexed {ingest.document_name}: {ingest.pages} pages, {ingest.chunks} chunks\n")

    llm = LLMService()
    # Same retrieval settings as the API (hybrid / rerank come from .env)
    retriever = Retriever(
        embedder,
        store,
        top_k=settings.top_k,
        min_similarity=settings.min_similarity,
        mode=settings.retrieval_mode,
        candidate_pool=settings.candidate_pool,
        min_keyword_coverage=settings.min_keyword_coverage,
        reranker=LLMReranker(llm) if settings.rerank_enabled else None,
    )
    response = QAPipeline(retriever, llm).ask(question)
    print(f"Retrieval: {settings.retrieval_mode}, rerank: {settings.rerank_enabled}")

    print(f"Q: {question}\nA: {response.answer}\n")
    for source in response.sources:
        mark = "*" if source.cited else " "
        print(f" {mark}[{source.index}] {source.document_name} p.{source.page_number} (score {source.score})")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
