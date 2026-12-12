"""Persistent vector store backed by ChromaDB."""

import threading
from pathlib import Path

import chromadb

from app.models.document import DocumentChunk
from app.rag.keyword_index import BM25Index
from app.models.rag import DocumentInfo, RetrievedChunk


class VectorStore:
    def __init__(self, persist_dir: str | Path, collection_name: str = "documents"):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        # Cosine distance so that similarity = 1 - distance
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        # Bumped on every write so caches (e.g. the BM25 index) know to rebuild
        self.version = 0
        self._bm25: BM25Index | None = None
        self._bm25_key: tuple[int, int] | None = None
        self._bm25_lock = threading.Lock()

    def add_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return

        # Chroma rejects batches above its max size, so write in slices
        batch_size = self.client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                embeddings=embeddings[start : start + batch_size],
                documents=[chunk.text for chunk in batch],
                metadatas=[
                    {
                        "document_name": chunk.document_name,
                        "page_number": chunk.page_number,
                        "context": chunk.context,
                        "kind": chunk.kind,
                    }
                    for chunk in batch
                ],
            )
        self.version += 1

    def keyword_index(self) -> BM25Index:
        """BM25 index over all chunks, rebuilt only after the store changes.

        The cache key combines this process's write counter with the stored
        chunk count, so most changes made by another process are noticed too.
        """
        with self._bm25_lock:
            # Read the key BEFORE building: a write during the build triggers a rebuild next time
            key = (self.version, self.collection.count())
            if self._bm25 is None or self._bm25_key != key:
                self._bm25 = BM25Index().build(self.all_chunk_texts())
                self._bm25_key = key
            return self._bm25

    def all_chunk_texts(self) -> list[tuple[str, str, str]]:
        """All stored chunks as (chunk_id, document_name, text), for keyword indexing.

        The context label (title > heading) is included so keyword search can match it too.
        """
        data = self.collection.get(include=["documents", "metadatas"])
        return [
            (chunk_id, meta["document_name"], f"{meta.get('context') or ''}\n{text}".strip())
            for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def get_outlines(self, document_name: str | None = None) -> list[RetrievedChunk]:
        """Outline chunks (one per document), optionally for a single document."""
        where = {"kind": "outline"}
        if document_name:
            where = {"$and": [where, {"document_name": document_name}]}
        data = self.collection.get(where=where, include=["documents", "metadatas"])
        return [
            _to_retrieved(chunk_id, text, meta, score=1.0)
            for chunk_id, text, meta in zip(data["ids"], data["documents"], data["metadatas"])
        ]

    def get_chunks(self, chunk_ids: list[str]) -> list[tuple[RetrievedChunk, list[float]]]:
        """Fetch chunks with their stored embeddings (score left at 0)."""
        if not chunk_ids:
            return []
        data = self.collection.get(ids=chunk_ids, include=["documents", "metadatas", "embeddings"])
        return [
            (_to_retrieved(chunk_id, text, meta, score=0.0), [float(v) for v in embedding])
            for chunk_id, text, meta, embedding in zip(
                data["ids"], data["documents"], data["metadatas"], data["embeddings"]
            )
        ]

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_name: str | None = None,
    ) -> list[RetrievedChunk]:
        if self.collection.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where={"document_name": document_name} if document_name else None,
            include=["documents", "metadatas", "distances"],
        )

        # Chroma returns one list per query; we sent a single query
        return [
            _to_retrieved(chunk_id, text, meta, score=round(1.0 - distance, 4))
            for chunk_id, text, meta, distance in zip(
                result["ids"][0],
                result["documents"][0],
                result["metadatas"][0],
                result["distances"][0],
            )
        ]

    def delete_document(self, document_name: str) -> int:
        """Remove all chunks of a document; returns how many were removed."""
        ids = self.collection.get(where={"document_name": document_name}, include=[])["ids"]
        if ids:
            self.collection.delete(ids=ids)
            self.version += 1
        return len(ids)

    def list_documents(self) -> list[DocumentInfo]:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        counts: dict[str, int] = {}
        for meta in metadatas:
            counts[meta["document_name"]] = counts.get(meta["document_name"], 0) + 1
        return [DocumentInfo(document_name=name, chunks=n) for name, n in sorted(counts.items())]

    def count(self) -> int:
        return self.collection.count()


def _to_retrieved(chunk_id: str, text: str, meta: dict, score: float) -> RetrievedChunk:
    """Build a RetrievedChunk from Chroma fields; older chunks may lack context/kind."""
    return RetrievedChunk(
        chunk_id=chunk_id,
        document_name=meta["document_name"],
        page_number=int(meta["page_number"]),
        text=text,
        score=score,
        context=meta.get("context") or "",
        kind=meta.get("kind") or "text",
    )
