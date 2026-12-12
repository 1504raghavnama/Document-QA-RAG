"""Embeds the question, searches the store and drops low-relevance hits."""

from app.models.rag import RetrievedChunk
from app.rag.vector_store import VectorStore
from app.services.embedding_service import Embedder


class Retriever:
    def __init__(self, embedder: Embedder, vector_store: VectorStore, top_k: int, min_similarity: float):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_name: str | None = None,
    ) -> list[RetrievedChunk]:
        query_embedding = self.embedder.embed_query(question)
        hits = self.vector_store.search(
            query_embedding,
            top_k=top_k or self.top_k,
            document_name=document_name,
        )
        # Relevance gate: weak matches are a main source of hallucinated answers
        return [hit for hit in hits if hit.score >= self.min_similarity]
