"""Domain models for documents, pages and chunks."""

from typing import Literal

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
    # "Title > page heading" label; embedded and searched with the text, not shown as a snippet
    context: str = ""
    # "outline" = one per document, lists title + page headings (for overview questions)
    kind: Literal["text", "outline"] = "text"

    def embedding_text(self) -> str:
        """Text used for embeddings and keyword search: context label + chunk text."""
        return f"{self.context}\n{self.text}" if self.context else self.text
