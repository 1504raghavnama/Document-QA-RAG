"""Domain models for documents, pages and chunks."""

from pydantic import BaseModel


class DocumentPage(BaseModel):
    """Text extracted from a single page of a document."""

    document_name: str
    page_number: int  # 1-based; a section number for formats without pages
    text: str
    ocr: bool = False  # True if the text came from OCR


class DocumentChunk(BaseModel):
    """A piece of page text sized for embedding / retrieval."""

    chunk_id: str  # format: <document_name>-<page_number>-<chunk_number>
    document_name: str
    page_number: int
    text: str
