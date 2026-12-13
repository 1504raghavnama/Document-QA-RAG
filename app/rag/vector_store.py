"""Vector store backed by Qdrant.

Runs in two modes with the same code:
- local: an on-disk Qdrant inside the app (no server), used for development and tests
- cloud: a Qdrant Cloud cluster (QDRANT_URL + QDRANT_API_KEY), used when deployed on Vercel,
  because serverless instances don't share a disk

Every chunk records an `owner`: "local" for single-user mode, a visitor's session id
for private uploads, or "demo" for the shared sample documents.
"""

import logging
import threading
import time
import uuid
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.core.exceptions import ConfigurationError
from app.models.document import DocumentChunk
from app.models.rag import DocumentInfo, RetrievedChunk
from app.rag.keyword_index import BM25Index

logger = logging.getLogger(__name__)

DEMO_OWNER = "demo"
# Rebuild the keyword index at least this often, so changes made by other server
# instances (which this one can't see in its write counter) show up within a minute
BM25_MAX_AGE_SECONDS = 60
# Overview questions without a selected document use at most this many outlines
MAX_OUTLINES = 3
LOCAL_OWNER = "local"
SCROLL_PAGE = 256
# Payload fields we filter on; Qdrant Cloud needs an index for each
INDEXED_FIELDS = {
    "owner": models.PayloadSchemaType.KEYWORD,
    "document_name": models.PayloadSchemaType.KEYWORD,
    "kind": models.PayloadSchemaType.KEYWORD,
    "uploaded_at": models.PayloadSchemaType.FLOAT,
}


class KeywordCacheMixin:
    """BM25 keyword index cached per store object, shared by every backend.

    Subclasses provide `version` (bumped on each write), `count()` and `all_chunk_texts()`.
    """

    def _init_keyword_cache(self) -> None:
        self.version = 0
        self._bm25: BM25Index | None = None
        self._bm25_key: tuple[int, int] | None = None
        self._bm25_built_at = 0.0
        self._lock = threading.Lock()

    def keyword_index(self) -> BM25Index:
        """BM25 index over all chunks, rebuilt only after the store changes.

        The cache key combines this object's write counter with the stored chunk count,
        and the index is also rebuilt at least every BM25_MAX_AGE_SECONDS, so changes made
        by other server instances show up too.
        """
        with self._lock:
            # Read the key BEFORE building: a write during the build triggers a rebuild next time
            key = (self.version, self.count())
            stale = time.monotonic() - self._bm25_built_at > BM25_MAX_AGE_SECONDS
            if self._bm25 is None or self._bm25_key != key or stale:
                self._bm25 = BM25Index().build(self.all_chunk_texts())
                self._bm25_key = key
                self._bm25_built_at = time.monotonic()
            return self._bm25


def point_id(owner: str, chunk_id: str) -> str:
    """Stable UUID per (owner, chunk): two visitors can upload files with the same name."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{owner}/{chunk_id}"))


class VectorStore(KeywordCacheMixin):
    def __init__(
        self,
        path: str | Path | None = None,
        collection_name: str = "documents",
        url: str | None = None,
        api_key: str | None = None,
        client: QdrantClient | None = None,
    ):
        """Use `url` (+ `api_key`) for Qdrant Cloud, else `path` for local on-disk storage.

        `client` lets several stores share one connection (local mode allows one per folder).
        """
        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url, api_key=api_key or None, timeout=30)
        elif path is not None:
            Path(path).mkdir(parents=True, exist_ok=True)
            try:
                self.client = QdrantClient(path=str(path))
            except RuntimeError as exc:
                # Local Qdrant allows one program per folder (e.g. the running app holds it)
                if "already accessed" in str(exc):
                    raise RuntimeError(
                        f"The local index in '{path}' is in use by another program "
                        "(probably the running app). Stop it first, or set QDRANT_URL to use Qdrant Cloud."
                    ) from exc
                raise
        else:
            self.client = QdrantClient(location=":memory:")
        self.collection = collection_name
        self.is_cloud = bool(url)

        # Write counter + cached BM25 index (see KeywordCacheMixin)
        self._init_keyword_cache()
        self._ready = False  # collection + indexes checked in this process

    # ---------- Collection setup ----------

    def _exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def _ensure_collection(self, dimensions: int) -> None:
        """Create the collection on first write (vector size comes from the embeddings)."""
        if not self._exists():
            try:
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
                )
            except Exception:
                # Another server instance may have created it at the same moment
                if not self._exists():
                    raise

        # An index built with another embedding size can't take these vectors
        size = self.client.get_collection(self.collection).config.params.vectors.size
        if size != dimensions:
            raise ConfigurationError(
                f"The index '{self.collection}' stores {size}-dimensional vectors but the embedding model "
                f"returns {dimensions}. Use a new COLLECTION_NAME or delete the old index, then re-upload."
            )

        # Payload indexes (needed for filters on Qdrant Cloud); safe to repeat
        if self.is_cloud and not self._ready:
            for field, schema in INDEXED_FIELDS.items():
                try:
                    self.client.create_payload_index(self.collection, field_name=field, field_schema=schema)
                except Exception as exc:  # already exists, or a transient error: retried next process
                    logger.debug("Payload index %s: %s", field, exc)
        self._ready = True

    # ---------- Filters ----------

    @staticmethod
    def _filter(
        owners: list[str] | None = None,
        document_name: str | None = None,
        kind: str | None = None,
        uploaded_before: float | None = None,
    ) -> models.Filter | None:
        must: list[models.Condition] = []
        if owners is not None:
            must.append(models.FieldCondition(key="owner", match=models.MatchAny(any=owners)))
        if document_name:
            must.append(models.FieldCondition(key="document_name", match=models.MatchValue(value=document_name)))
        if kind:
            must.append(models.FieldCondition(key="kind", match=models.MatchValue(value=kind)))
        if uploaded_before is not None:
            must.append(models.FieldCondition(key="uploaded_at", range=models.Range(lt=uploaded_before)))
        return models.Filter(must=must) if must else None

    # ---------- Writes ----------

    def add_chunks(
        self,
        chunks: list[DocumentChunk],
        embeddings: list[list[float]],
        owner: str = LOCAL_OWNER,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")
        if not chunks:
            return

        self._ensure_collection(len(embeddings[0]))
        now = time.time()
        points = [
            models.PointStruct(
                id=point_id(owner, chunk.chunk_id),
                vector=embedding,
                payload={
                    "chunk_id": chunk.chunk_id,
                    "document_name": chunk.document_name,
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
        # Upload in slices to keep each request small
        for start in range(0, len(points), SCROLL_PAGE):
            self.client.upsert(self.collection, points=points[start : start + SCROLL_PAGE], wait=True)
        self.version += 1

    def delete_document(self, document_name: str, owner: str = LOCAL_OWNER) -> int:
        """Remove one owner's chunks of a document; returns how many were removed."""
        if not self._exists():
            return 0
        flt = self._filter(owners=[owner], document_name=document_name)
        removed = self.client.count(self.collection, count_filter=flt, exact=True).count
        if removed:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)
            self.version += 1
        return removed

    def delete_expired(self, older_than_seconds: float, keep_owners: list[str]) -> int:
        """Delete chunks uploaded before the cutoff, except those of `keep_owners` (e.g. demo)."""
        if not self._exists():
            return 0
        flt = models.Filter(
            must=[models.FieldCondition(key="uploaded_at", range=models.Range(lt=time.time() - older_than_seconds))],
            must_not=[models.FieldCondition(key="owner", match=models.MatchAny(any=keep_owners))],
        )
        removed = self.client.count(self.collection, count_filter=flt, exact=True).count
        if removed:
            self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)
            self.version += 1
        return removed

    # ---------- Reads ----------

    def search(
        self,
        query_embedding: list[float],
        top_k: int,
        document_name: str | None = None,
        owners: list[str] | None = None,
        kind: str | None = "text",
    ) -> list[RetrievedChunk]:
        """Nearest chunks. Outline chunks are excluded unless kind=None (they're added
        separately for overview questions, and would otherwise crowd normal answers)."""
        if not self._exists():
            return []
        result = self.client.query_points(
            self.collection,
            query=query_embedding,
            limit=top_k,
            query_filter=self._filter(owners=owners, document_name=document_name, kind=kind),
            with_payload=True,
        )
        # Cosine collections return similarity directly (higher = closer)
        return [_to_retrieved(p.id, p.payload, score=round(p.score, 4)) for p in result.points]

    def get_chunks(self, keys: list[str]) -> list[tuple[RetrievedChunk, list[float]]]:
        """Fetch chunks (by point id) with their stored embeddings (score left at 0)."""
        if not keys or not self._exists():
            return []
        points = self.client.retrieve(self.collection, ids=keys, with_payload=True, with_vectors=True)
        return [(_to_retrieved(p.id, p.payload, score=0.0), [float(v) for v in p.vector]) for p in points]

    def get_outlines(self, document_name: str | None = None, owners: list[str] | None = None) -> list[RetrievedChunk]:
        """Outline chunks (one per document), optionally for a single document.

        Without a document, at most MAX_OUTLINES (the visitor's own uploads first),
        so prompts don't grow with every sample in the demo.
        """
        outlines = [
            (p.payload.get("owner") == DEMO_OWNER, _to_retrieved(p.id, p.payload, score=1.0))
            for p in self._scroll(self._filter(owners=owners, document_name=document_name, kind="outline"))
        ]
        outlines.sort(key=lambda item: item[0])  # own documents before shared samples
        chosen = [chunk for _, chunk in outlines]
        return chosen if document_name else chosen[:MAX_OUTLINES]

    def all_chunk_texts(self) -> list[tuple[str, str, str, str]]:
        """All text chunks as (key, document_name, text, owner), for keyword indexing.

        The context label (title > heading) is included so keyword search can match it too.
        """
        return [
            (str(p.id), p.payload["document_name"], f"{p.payload.get('context') or ''}\n{p.payload['text']}".strip(),
             p.payload.get("owner", LOCAL_OWNER))
            for p in self._scroll(self._filter(kind="text"))
        ]

    def list_documents(self, owners: list[str] | None = None) -> list[DocumentInfo]:
        """Documents visible to these owners, with chunk counts (outline chunks not counted)."""
        counts: dict[tuple[str, str], int] = {}
        for p in self._scroll(self._filter(owners=owners, kind="text"), with_text=False):
            key = (p.payload["document_name"], p.payload.get("owner", LOCAL_OWNER))
            counts[key] = counts.get(key, 0) + 1
        return [
            DocumentInfo(document_name=name, chunks=n, shared=owner == DEMO_OWNER)
            for (name, owner), n in sorted(counts.items())
        ]

    def count(self, owners: list[str] | None = None) -> int:
        if not self._exists():
            return 0
        return self.client.count(self.collection, count_filter=self._filter(owners=owners), exact=True).count

    def ping(self) -> int:
        """Cheap request that keeps a Qdrant Cloud free cluster from being suspended for inactivity."""
        return self.count()

    def _scroll(self, flt: models.Filter | None, with_text: bool = True):
        """Yield every point matching the filter, page by page."""
        if not self._exists():
            return
        payload = True if with_text else ["document_name", "owner", "kind"]
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, scroll_filter=flt, limit=SCROLL_PAGE, offset=offset, with_payload=payload
            )
            yield from points
            if offset is None:
                break


def _to_retrieved(pid, payload: dict, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        key=str(pid),
        chunk_id=payload["chunk_id"],
        document_name=payload["document_name"],
        page_number=int(payload["page_number"]),
        text=payload["text"],
        score=score,
        context=payload.get("context") or "",
        kind=payload.get("kind") or "text",
    )
