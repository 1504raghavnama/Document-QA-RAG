"""Schemas for ingestion, retrieval and question answering."""

from pydantic import BaseModel, ConfigDict, Field


class RetrievedChunk(BaseModel):
    """A stored chunk returned by vector search."""

    key: str = ""  # store's unique id (chunk ids repeat across visitors' copies of a file)
    chunk_id: str
    document_name: str
    page_number: int
    text: str
    score: float  # cosine similarity, higher = more relevant
    keyword_score: float | None = None  # BM25 score (hybrid mode only)
    context: str = ""  # "Title > page heading" label stored with the chunk
    kind: str = "text"  # "outline" for the per-document outline chunk


class IngestResponse(BaseModel):
    document_name: str
    pages: int
    chunks: int
    ocr_pages: int = 0  # pages whose text came from OCR


class DocumentInfo(BaseModel):
    document_name: str
    chunks: int
    shared: bool = False  # True for the preloaded sample documents (read-only)


class AskRequest(BaseModel):
    # Strip spaces so a whitespace-only question fails min_length
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20, description="Override TOP_K.")
    document_name: str | None = Field(default=None, description="Restrict search to one document.")


class Source(BaseModel):
    index: int  # number used in the answer, e.g. [1]
    document_name: str
    page_number: int
    chunk_id: str
    score: float
    snippet: str
    cited: bool  # True if the answer references this source


class AskResponse(BaseModel):
    answer: str
    grounded: bool  # False when the fallback answer was returned
    sources: list[Source]
