"""Word (.docx) loader: paragraphs and tables, in document order."""

from pathlib import Path

import docx
from docx.document import Document as DocxDocument
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError
from app.models.document import DocumentPage
from app.services.loaders.base import paginate


class DocxLoader:
    def __init__(self, page_chars: int | None = None):
        self.page_chars = page_chars or settings.text_page_chars

    def load(self, path: Path, document_name: str) -> list[DocumentPage]:
        try:
            document = docx.Document(str(path))
        except Exception as exc:  # python-docx raises several types for bad files
            raise DocumentProcessingError("Unable to read the DOCX file.") from exc

        pages = paginate(list(self._blocks(document)), document_name, self.page_chars)
        if not pages:
            raise DocumentProcessingError("No extractable text found in the DOCX file.")
        return pages

    @staticmethod
    def _blocks(document: DocxDocument):
        """Yield paragraph text and table rows in the order they appear."""
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                yield item.text
            elif isinstance(item, Table):
                for row in item.rows:
                    cells = []
                    previous = None
                    for cell in row.cells:
                        # Merged cells are returned once per grid column; keep one copy
                        if previous is not None and cell._tc is previous._tc:
                            continue
                        cells.append(cell.text.strip())
                        previous = cell
                    if any(cells):  # skip fully empty rows
                        # " | " keeps cell boundaries readable for the LLM
                        yield " | ".join(cells)
