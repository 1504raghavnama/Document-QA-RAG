"""Plain text (.txt) and Markdown (.md) loader."""

import re
from pathlib import Path

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError
from app.models.document import DocumentPage
from app.services.loaders.base import paginate

# Tried in order after BOM detection: strict UTF-8 first, then common Windows encodings
ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")
BLANK_LINES = re.compile(r"\n\s*\n")


class TextLoader:
    def __init__(self, page_chars: int | None = None):
        self.page_chars = page_chars or settings.text_page_chars

    def load(self, path: Path, document_name: str) -> list[DocumentPage]:
        text = self._read(path)
        # Paragraphs (blank-line separated) are the units kept together on a page
        pages = paginate(BLANK_LINES.split(text), document_name, self.page_chars)
        if not pages:
            raise DocumentProcessingError("No extractable text found in the file.")
        return pages

    @staticmethod
    def _read(path: Path) -> str:
        raw = path.read_bytes()
        # UTF-16 only when a byte-order mark says so (Notepad "Unicode" files)
        encodings = ("utf-16",) if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else ENCODINGS
        for encoding in encodings:
            try:
                return raw.decode(encoding).replace("\r\n", "\n")
            except UnicodeDecodeError:
                continue
        raise DocumentProcessingError("Unable to decode the text file.")
