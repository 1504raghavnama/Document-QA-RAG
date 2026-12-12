"""Ingestion pipeline: file -> pages -> chunks -> embeddings -> vector store."""

from pathlib import Path

from app.core.exceptions import DocumentProcessingError, ExternalServiceError

from app.models.rag import IngestResponse
from app.rag.overview import add_document_context, build_outline_chunk, document_title
from app.rag.vector_store import LOCAL_OWNER, VectorStore
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import Embedder


class IngestionPipeline:
    def __init__(
        self,
        document_service: DocumentService,
        chunking_service: ChunkingService,
        embedder: Embedder,
        vector_store: VectorStore,
        max_chunks: int = 0,
    ):
        self.max_chunks = max_chunks  # 0 = no limit
        self.document_service = document_service
        self.chunking_service = chunking_service
        self.embedder = embedder
        self.vector_store = vector_store

    def ingest(
        self,
        file_path: str | Path,
        document_name: str | None = None,
        owner: str = LOCAL_OWNER,
    ) -> IngestResponse:
        """Index a file for `owner` (a visitor's session, "demo" for samples, "local" otherwise)."""
        name = document_name or Path(file_path).name

        pages = self.document_service.extract_text(file_path, document_name=name)
        chunks = self.chunking_service.chunk_pages(pages)
        # Give each chunk its document title + page heading, so chunks deep inside
        # the document still "know" which unit/chapter they belong to
        chunks = add_document_context(chunks, pages)
        # One outline chunk (title + page headings) answers "name of the unit" / "topics" questions
        chunks.append(build_outline_chunk(name, document_title(pages), pages))

        # Refuse before spending any embedding calls on an oversized document
        if self.max_chunks and len(chunks) > self.max_chunks:
            raise DocumentProcessingError(
                f"This document has {len(chunks)} passages; the online demo indexes up to "
                f"{self.max_chunks}. Upload a shorter document."
            )

        # Embed before touching the store, so a failed API call leaves old data intact
        embeddings = self.embedder.embed_documents([chunk.embedding_text() for chunk in chunks])
        if len(embeddings) != len(chunks):
            raise ExternalServiceError("Embedding service returned the wrong number of vectors.")

        # Re-uploading a document replaces its previous chunks
        self.vector_store.delete_document(name, owner=owner)
        self.vector_store.add_chunks(chunks, embeddings, owner=owner)

        return IngestResponse(
            document_name=name,
            pages=len(pages),
            chunks=len(chunks),
            ocr_pages=sum(page.ocr for page in pages),
        )
