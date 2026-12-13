"""Vector store backed by Upstash Vector (serverless, free tier without a card).

Same public methods as the Qdrant `VectorStore`, so the rest of the app doesn't care
which one is used. Chosen automatically when UPSTASH_VECTOR_REST_URL / _TOKEN are set
(the Vercel Marketplace integration adds both).

Design notes:
- Vector ids are "<owner>:<uuid>", so one owner's chunks can be listed by id prefix.
- Filters use a hash of the document name (`doc_key`), so names with quotes or other
  special characters never need escaping inside Upstash's SQL-like filter strings.
- Upstash rescales cosine similarity to 0..1 as (1 + cos) / 2; scores are converted
  back to plain cosine so MIN_SIMILARITY means the same thing on every backend.
"""

import hashlib
import time

from upstash_vector import Index

from app.core.exceptions import ConfigurationError
from app.models.document import DocumentChunk
from app.models.rag import DocumentInfo, RetrievedChunk
from app.rag.vector_store import DEMO_OWNER, LOCAL_OWNER, MAX_OUTLINES, KeywordCacheMixin, point_id

PAGE = 500  # vectors per range() page
UPSERT_BATCH = 500


def doc_key(document_name: str) -> str:
    """Filter-safe key for a document name (hex only)."""
    return hashlib.sha1(document_name.encode("utf-8")).hexdigest()


def _quote_list(values: list[str]) -> str:
    # Owner ids are "local", "demo" or "u-<hex>": no quotes possible, but strip any to be safe
    return ", ".join("'" + v.replace("'", "") + "'" for v in values)


class UpstashVectorStore(KeywordCacheMixin):
    def __init__(self, url: str | None = None, token: str | None = None, index: Index | None = None):
        # `index` can be injected (a fake in tests)
        self.index = index or Index(url=url, token=token)
        self._init_keyword_cache()

    # ---------- Filters ----------

    @staticmethod
    def _filter(
        owners: list[str] | None = None,
        document_name: str | None = None,
        kind: str | None = None,
    ) -> str:
        parts = []
        if owners is not None:
            if not owners:
                return "owner = '__none__'"  # empty list = nothing visible
            parts.append(f"owner IN ({_quote_list(owners)})")
        if document_name:
            parts.append(f"doc_key = '{doc_key(document_name)}'")
        if kind:
            parts.append(f"kind = '{kind}'")
        return " AND ".join(parts)

    # ---------- Writes ----------

    def _check_dimensions(self, dimensions: int) -> None:
        """One info() request per upload: fail clearly instead of a 500 on a misconfigured index."""
        size = getattr(self.index.info(), "dimension", None)
        if size and size != dimensions:
            raise ConfigurationError(
                f"The Upstash index stores {size}-dimensional vectors but the embedding model returns "
                f"{dimensions}. Create the index with dimension {dimensions} (metric COSINE) or set "
                f"EMBEDDING_DIMENSIONS={size}."
            )

    def add_chunks(self, chunks: list[DocumentChunk], embeddings: list[list[float]], owner: str = LOCAL_OWNER) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return
        self._check_dimensions(len(embeddings[0]))
        now = time.time()
        vectors = [
            (
                f"{owner}:{point_id(owner, chunk.chunk_id)}",
                embedding,
                {
                    "chunk_id": chunk.chunk_id,
                    "document_name": chunk.document_name,
                    "doc_key": doc_key(chunk.document_name),
                    "page_number": chunk.page_number,
                    "text": chunk.text,
                    "context": chunk.context,
                    "kind": chunk.kind,
                    "owner": owner,
                    "uploaded_at": now,
                },
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]
        for start in range(0, len(vectors), UPSERT_BATCH):
            self.index.upsert(vectors=vectors[start : start + UPSERT_BATCH])
        self.version += 1

    def delete_document(self, document_name: str, owner: str = LOCAL_OWNER) -> int:
        ids = [v.id for v in self._range(owner) if v.metadata.get("doc_key") == doc_key(document_name)]
        return self._delete_ids(ids)

    def delete_expired(self, older_than_seconds: float, keep_owners: list[str]) -> int:
        cutoff = time.time() - older_than_seconds
        ids = [
            v.id
            for v in self._range(None)
            if v.metadata.get("owner") not in keep_owners and v.metadata.get("uploaded_at", now_or_zero()) < cutoff
        ]
        return self._delete_ids(ids)

    def _delete_ids(self, ids: list[str]) -> int:
        if not ids:
            return 0
        for start in range(0, len(ids), UPSERT_BATCH):
            self.index.delete(ids=ids[start : start + UPSERT_BATCH])
        self.version += 1
        return len(ids)

    # ---------- Reads ----------

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_name: str | None = None,
        owners: list[str] | None = None,
        kind: str | None = "text",
    ) -> list[RetrievedChunk]:
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=self._filter(owners=owners, document_name=document_name, kind=kind),
        )
        # Undo Upstash's (1 + cos) / 2 rescaling
        return [_to_retrieved(r.id, r.metadata, score=round(2 * r.score - 1, 4)) for r in results if r.metadata]

    def get_chunks(self, keys: list[str]) -> list[tuple[RetrievedChunk, list[float]]]:
        if not keys:
            return []
        fetched = self.index.fetch(ids=keys, include_vectors=True, include_metadata=True)
        return [
            (_to_retrieved(v.id, v.metadata, score=0.0), [float(x) for x in v.vector])
            for v in fetched
            if v is not None and v.metadata
        ]

    def get_outlines(self, document_name: str | None = None, owners: list[str] | None = None) -> list[RetrievedChunk]:
        wanted = doc_key(document_name) if document_name else None
        outlines = [
            (v.metadata.get("owner") == DEMO_OWNER, _to_retrieved(v.id, v.metadata, score=1.0))
            for owner in (owners if owners is not None else [None])
            for v in self._range(owner)
            if v.metadata.get("kind") == "outline" and (wanted is None or v.metadata.get("doc_key") == wanted)
        ]
        outlines.sort(key=lambda item: item[0])  # own documents before shared samples
        chosen = [chunk for _, chunk in outlines]
        return chosen if document_name else chosen[:MAX_OUTLINES]

    def all_chunk_texts(self) -> list[tuple[str, str, str, str]]:
        return [
            (v.id, v.metadata["document_name"], f"{v.metadata.get('context') or ''}\n{v.metadata['text']}".strip(),
             v.metadata.get("owner", LOCAL_OWNER))
            for v in self._range(None)
            if v.metadata.get("kind", "text") == "text"
        ]

    def list_documents(self, owners: list[str] | None = None) -> list[DocumentInfo]:
        counts: dict[tuple[str, str], int] = {}
        for owner in owners if owners is not None else [None]:
            for v in self._range(owner):
                if v.metadata.get("kind", "text") != "text":
                    continue
                key = (v.metadata["document_name"], v.metadata.get("owner", LOCAL_OWNER))
                counts[key] = counts.get(key, 0) + 1
        return [
            DocumentInfo(document_name=name, chunks=n, shared=owner == DEMO_OWNER)
            for (name, owner), n in sorted(counts.items())
        ]

    def count(self, owners: list[str] | None = None) -> int:
        if owners is None:
            return int(getattr(self.index.info(), "vector_count", 0) or 0)
        return sum(1 for owner in owners for _ in self._range(owner))

    def ping(self) -> int:
        """Cheap request that keeps the index active."""
        return self.count()

    def _range(self, owner: str | None):
        """Yield every vector (with metadata), optionally only one owner's (id prefix)."""
        cursor = ""
        prefix = f"{owner}:" if owner is not None else None
        while True:
            page = self.index.range(cursor=cursor, limit=PAGE, include_metadata=True, prefix=prefix)
            for v in page.vectors:
                if v.metadata:
                    yield v
            cursor = page.next_cursor
            if not cursor:
                break


def now_or_zero() -> float:
    # Vectors without a timestamp (shouldn't happen) are treated as old
    return 0.0


def _to_retrieved(vid: str, meta: dict, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        key=str(vid),
        chunk_id=meta["chunk_id"],
        document_name=meta["document_name"],
        page_number=int(meta["page_number"]),
        text=meta["text"],
        score=score,
        context=meta.get("context") or "",
        kind=meta.get("kind") or "text",
    )
