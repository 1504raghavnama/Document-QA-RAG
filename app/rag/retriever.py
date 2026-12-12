"""Retrieval: dense (vector) search, optionally fused with BM25 and reranked."""

import math
from typing import Literal

from app.models.rag import RetrievedChunk
from app.rag.fusion import reciprocal_rank_fusion
from app.rag.keyword_index import term_coverage
from app.rag.overview import is_overview_question
from app.rag.reranker import LLMReranker
from app.rag.vector_store import VectorStore
from app.services.embedding_service import Embedder

RetrievalMode = Literal["dense", "hybrid"]


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        top_k: int,
        min_similarity: float,
        mode: RetrievalMode = "dense",
        candidate_pool: int = 20,
        min_keyword_coverage: float = 0.5,
        reranker: LLMReranker | None = None,
    ):
        self.embedder = embedder
        self.vector_store = vector_store
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.mode = mode
        self.candidate_pool = candidate_pool
        self.min_keyword_coverage = min_keyword_coverage
        self.reranker = reranker

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_name: str | None = None,
        owners: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """`owners` restricts results to documents those owners may see (None = everything)."""
        k = top_k or self.top_k
        query_embedding = self.embedder.embed_query(question)

        # A reranker needs a wider pool to choose from
        pool = max(k, self.candidate_pool) if (self.reranker or self.mode == "hybrid") else k

        if self.mode == "dense":
            hits = self.vector_store.search(query_embedding, top_k=pool, document_name=document_name, owners=owners)
            # Relevance gate: weak matches are a main source of hallucinated answers
            candidates = [hit for hit in hits if hit.score >= self.min_similarity]
        else:
            candidates = self._hybrid_candidates(question, query_embedding, pool, document_name, owners)

        if self.reranker:
            candidates = self.reranker.rerank(question, candidates)

        # Overview questions ("name of the unit", "topics", "summary") can't be answered
        # from a few similar chunks: put the document outline(s) first, skipping the similarity gate
        if is_overview_question(question):
            outlines = self.vector_store.get_outlines(document_name, owners=owners)
            outline_keys = {o.key for o in outlines}
            rest = [c for c in candidates if c.key not in outline_keys]
            # Outlines are added on top of the k normal chunks, not instead of them
            return outlines + rest[:k]
        return candidates[:k]

    def _hybrid_candidates(
        self,
        question: str,
        query_embedding: list[float],
        pool: int,
        document_name: str | None,
        owners: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        dense_hits = self.vector_store.search(query_embedding, top_k=pool, document_name=document_name, owners=owners)
        keyword_hits = self.vector_store.keyword_index().search(
            question, top_n=pool, document_name=document_name, owners=owners
        )

        # Results are matched by the store's unique key (chunk ids repeat across visitors)
        by_id = {hit.key: hit for hit in dense_hits}
        keyword_scores = dict(keyword_hits)

        # Keyword-only hits need their text and a cosine score from the store
        missing = [key for key, _ in keyword_hits if key not in by_id]
        for chunk, embedding in self.vector_store.get_chunks(missing):
            by_id[chunk.key] = chunk.model_copy(update={"score": round(_cosine(query_embedding, embedding), 4)})

        fused = reciprocal_rank_fusion([
            [hit.key for hit in dense_hits],
            [key for key, _ in keyword_hits],
        ])

        results = []
        # Skip ids the keyword index knows but the store no longer has (deleted elsewhere)
        for chunk_id in (c for c in fused if c in by_id):
            chunk = by_id[chunk_id].model_copy(update={"keyword_score": round(keyword_scores.get(chunk_id, 0.0), 4)})
            # Keep a chunk if it is semantically close OR contains most of the query's terms
            if chunk.score >= self.min_similarity or term_coverage(question, chunk.text) >= self.min_keyword_coverage:
                results.append(chunk)
        return results
