"""Shared loader interface and helpers."""

from pathlib import Path
from typing import Protocol

from app.models.document import DocumentPage


class DocumentLoader(Protocol):
    def load(self, path: Path, document_name: str) -> list[DocumentPage]: ...


def paginate(blocks: list[str], document_name: str, page_chars: int) -> list[DocumentPage]:
    """Group text blocks (paragraphs) into virtual pages of ~page_chars characters.

    Formats like DOCX/TXT/MD have no fixed pages, so this gives every chunk a
    stable "page" (section) number for citations. Blocks are never split.
    """
    pages: list[DocumentPage] = []
    current: list[str] = []
    length = 0

    for block in (b.strip() for b in blocks):
        if not block:
            continue
        # Start a new page when this block would overflow the current one
        if current and length + len(block) > page_chars:
            pages.append(DocumentPage(document_name=document_name, page_number=len(pages) + 1, text="\n\n".join(current)))
            current, length = [], 0
        current.append(block)
        length += len(block) + 2  # +2 for the joining blank line

    if current:
        pages.append(DocumentPage(document_name=document_name, page_number=len(pages) + 1, text="\n\n".join(current)))

    return pages
