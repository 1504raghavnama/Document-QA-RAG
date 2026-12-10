"""PDF ingestion: extract page-wise text with PyMuPDF."""

from pathlib import Path

import pymupdf

from app.models.document import DocumentPage


class DocumentService:
    def extract_text(self, file_path: str | Path) -> list[DocumentPage]:
        """Extract non-empty text from every page of a PDF.

        Raises:
            ValueError: if the file is missing, unreadable, or has no extractable text
                        (e.g. scanned PDFs - OCR fallback is planned).
        """
        path = Path(file_path)

        if not path.is_file():
            raise ValueError("Unable to read the PDF file.")

        try:
            # Context manager guarantees the file handle is closed on every path
            with pymupdf.open(path) as document:
                pages = [
                    DocumentPage(
                        document_name=path.name,
                        page_number=index + 1,  # PyMuPDF is 0-based
                        text=text,
                    )
                    for index, page in enumerate(document)
                    if (text := page.get_text("text").strip())
                ]
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise ValueError("Unable to read the PDF file.") from exc

        if not pages:
            raise ValueError("No extractable text found in the PDF.")

        return pages
