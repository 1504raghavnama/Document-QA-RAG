"""Persistent vector store backed by ChromaDB."""

from pathlib import Path

import chromadb

from app.models.document import DocumentChunk
from app.models.rag import DocumentInfo, RetrievedChunk


class VectorStore:
    def __init__(self, persist_dir: str | Path, collection_name: str = "documents"):
        self.client = chromadb.PersistentClient(path=str(persist_dir))
        # Cosine distance so that similarity = 1 - distance
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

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
                    {"document_name": chunk.document_name, "page_number": chunk.page_number}
                    for chunk in batch
                ],
            )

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
            RetrievedChunk(
                chunk_id=chunk_id,
                document_name=meta["document_name"],
                page_number=int(meta["page_number"]),
                text=text,
                score=round(1.0 - distance, 4),
            )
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
        return len(ids)

    def list_documents(self) -> list[DocumentInfo]:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        counts: dict[str, int] = {}
        for meta in metadatas:
            counts[meta["document_name"]] = counts.get(meta["document_name"], 0) + 1
        return [DocumentInfo(document_name=name, chunks=n) for name, n in sorted(counts.items())]

    def count(self) -> int:
        return self.collection.count()
