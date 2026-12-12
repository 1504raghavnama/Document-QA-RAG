"""PDF ingestion: extract page-wise text with PyMuPDF."""

from pathlib import Path

import pymupdf

from app.core.exceptions import DocumentProcessingError
from app.models.document import DocumentPage


class DocumentService:
    def extract_text(self, file_path: str | Path, document_name: str | None = None) -> list[DocumentPage]:
        """Extract non-empty text from every page of a PDF.

        Args:
            file_path: path of the PDF on disk.
            document_name: name stored with each page (defaults to the file name).

        Raises:
            DocumentProcessingError (a ValueError): if the file is missing, unreadable,
            or has no extractable text.
        """
        path = Path(file_path)
        name = document_name or path.name

        if not path.is_file():
            raise DocumentProcessingError("Unable to read the PDF file.")

        try:
            # Context manager guarantees the file handle is closed on every path
            with pymupdf.open(path) as document:
                pages = [
                    DocumentPage(
                        document_name=name,
                        page_number=index + 1,  # PyMuPDF is 0-based
                        text=text,
                    )
                    for index, page in enumerate(document)
                    if (text := page.get_text("text").strip())
                ]
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise DocumentProcessingError("Unable to read the PDF file.") from exc

        if not pages:
            raise DocumentProcessingError("No extractable text found in the PDF.")

        return pages
