"""FastAPI dependency providers (overridable in tests).

Services are created lazily on first use, so the app can start without an API key.
"""

from functools import lru_cache

from fastapi import Depends

from app.core.config import ON_VERCEL, settings
from app.core.exceptions import ConfigurationError
from app.rag.ingestion import IngestionPipeline
from app.rag.qa import QAPipeline
from app.rag.reranker import LLMReranker
from app.rag.retriever import Retriever
from app.rag.vector_store import VectorStore
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService


@lru_cache
def get_llm_service() -> LLMService:
    return LLMService()


@lru_cache
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


@lru_cache
def get_vector_store() -> VectorStore:
    # Upstash Vector or Qdrant Cloud when configured (one is required on Vercel), else local files
    if ON_VERCEL and not settings.uses_cloud_index:
        # A per-instance /tmp index would silently lose uploads between requests
        raise ConfigurationError(
            "No vector database is configured. Connect Upstash Vector to the Vercel project "
            "(Storage → Upstash → Vector) or set QDRANT_URL and QDRANT_API_KEY."
        )
    if settings.upstash_vector_url:
        from app.rag.upstash_store import UpstashVectorStore

        return UpstashVectorStore(settings.upstash_vector_url, settings.upstash_vector_token)
    if settings.qdrant_url:
        return VectorStore(
            collection_name=settings.collection_name,
            url=settings.qdrant_url,
            api_key=settings.qdrant_api_key,
        )
    return VectorStore(settings.qdrant_dir, settings.collection_name)


def get_ingestion_pipeline(
    embedder: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
) -> IngestionPipeline:
    return IngestionPipeline(
        document_service=DocumentService(),
        chunking_service=ChunkingService(),
        embedder=embedder,
        vector_store=vector_store,
        # Caps paid embedding work per public upload (a 4 MB text file can be ~9,000 passages)
        max_chunks=settings.max_chunks_per_upload if settings.multi_user else 0,
    )


def get_qa_pipeline(
    embedder: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStore = Depends(get_vector_store),
    llm: LLMService = Depends(get_llm_service),
) -> QAPipeline:
    retriever = Retriever(
        embedder=embedder,
        vector_store=vector_store,
        top_k=settings.top_k,
        min_similarity=settings.min_similarity,
        mode=settings.retrieval_mode,
        candidate_pool=settings.candidate_pool,
        min_keyword_coverage=settings.min_keyword_coverage,
        # Optional extra Gemini call that reorders candidates
        reranker=LLMReranker(llm) if settings.rerank_enabled else None,
    )
    return QAPipeline(retriever=retriever, llm=llm)
