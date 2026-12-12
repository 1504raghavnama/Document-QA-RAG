"""PDF loader with an OCR fallback for scanned (image-only) pages."""

import io
import logging
from pathlib import Path

import pymupdf

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError
from app.models.document import DocumentPage

logger = logging.getLogger(__name__)


class PdfLoader:
    def __init__(
        self,
        ocr_enabled: bool | None = None,
        ocr_language: str | None = None,
        ocr_dpi: int | None = None,
        ocr_min_chars: int | None = None,
    ):
        self.ocr_enabled = settings.ocr_enabled if ocr_enabled is None else ocr_enabled
        self.ocr_language = ocr_language or settings.ocr_language
        self.ocr_dpi = ocr_dpi or settings.ocr_dpi
        self.ocr_min_chars = settings.ocr_min_chars if ocr_min_chars is None else ocr_min_chars
        self._ocr_available: bool | None = None  # checked lazily, once

    def load(self, path: Path, document_name: str) -> list[DocumentPage]:
        try:
            # Context manager guarantees the file handle is closed on every path
            with pymupdf.open(path) as document:
                if document.needs_pass:
                    raise DocumentProcessingError("The PDF is password-protected. Remove the password and upload again.")
                pages = []
                for index, page in enumerate(document):
                    text, used_ocr = self._page_text(page)
                    if text:
                        pages.append(
                            DocumentPage(
                                document_name=document_name,
                                page_number=index + 1,  # PyMuPDF is 0-based
                                text=text,
                                ocr=used_ocr,
                            )
                        )
        except (pymupdf.FileDataError, RuntimeError) as exc:
            raise DocumentProcessingError("Unable to read the PDF file.") from exc

        if not pages:
            raise DocumentProcessingError("No extractable text found in the PDF.")
        return pages

    def _page_text(self, page) -> tuple[str, bool]:
        """Return (text, used_ocr). OCR only runs when the text layer is too thin."""
        text = page.get_text("text").strip()

        if len(text) >= self.ocr_min_chars or not self.ocr_enabled or not self._has_ocr():
            return text, False

        ocr_text = self._ocr(page)
        # Keep whichever version has more content
        return (ocr_text, True) if len(ocr_text) > len(text) else (text, False)

    def _ocr(self, page) -> str:
        import pytesseract
        from PIL import Image

        pixmap = page.get_pixmap(dpi=self.ocr_dpi)
        image = Image.open(io.BytesIO(pixmap.tobytes("png")))
        try:
            return pytesseract.image_to_string(image, lang=self.ocr_language).strip()
        except pytesseract.TesseractError as exc:
            logger.warning("OCR failed on page %s: %s", page.number + 1, exc)
            return ""

    def _has_ocr(self) -> bool:
        """True if pytesseract and the Tesseract binary are both available."""
        if self._ocr_available is None:
            try:
                import pytesseract

                if settings.tesseract_cmd:
                    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
                pytesseract.get_tesseract_version()
                self._ocr_available = True
            except Exception:  # ImportError or TesseractNotFoundError
                logger.warning("Tesseract not found: scanned PDF pages will be skipped.")
                self._ocr_available = False
        return self._ocr_available
