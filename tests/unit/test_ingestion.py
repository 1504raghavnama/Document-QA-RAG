import pytest

from app.core.exceptions import ExternalServiceError
from app.rag.ingestion import IngestionPipeline
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService


def _pipeline(embedder, store):
    return IngestionPipeline(DocumentService(), ChunkingService(chunk_size=200, chunk_overlap=20), embedder, store)


def test_ingest_sample_pdf(sample_pdf, fake_embedder, vector_store):
    result = _pipeline(fake_embedder, vector_store).ingest(sample_pdf)

    assert result.document_name == "sample.pdf"
    assert result.pages == 2
    assert result.chunks == vector_store.count() >= 2


def test_reingest_replaces_old_chunks(sample_pdf, fake_embedder, vector_store):
    pipeline = _pipeline(fake_embedder, vector_store)
    first = pipeline.ingest(sample_pdf)
    pipeline.ingest(sample_pdf)

    assert vector_store.count() == first.chunks


def test_failed_embedding_keeps_existing_data(sample_pdf, fake_embedder, vector_store):
    _pipeline(fake_embedder, vector_store).ingest(sample_pdf)
    before = vector_store.count()

    class BrokenEmbedder:
        def embed_documents(self, texts):
            raise ExternalServiceError("down")

    with pytest.raises(ExternalServiceError):
        _pipeline(BrokenEmbedder(), vector_store).ingest(sample_pdf)

    assert vector_store.count() == before


def test_custom_document_name(sample_pdf, fake_embedder, vector_store):
    result = _pipeline(fake_embedder, vector_store).ingest(sample_pdf, document_name="policy.pdf")

    assert result.document_name == "policy.pdf"
    assert vector_store.list_documents()[0].document_name == "policy.pdf"


def test_wrong_embedding_count_keeps_existing_data(sample_pdf, fake_embedder, vector_store):
    _pipeline(fake_embedder, vector_store).ingest(sample_pdf)
    before = vector_store.count()

    class ShortEmbedder:
        def embed_documents(self, texts):
            return []

    with pytest.raises(ExternalServiceError):
        _pipeline(ShortEmbedder(), vector_store).ingest(sample_pdf)

    assert vector_store.count() == before
