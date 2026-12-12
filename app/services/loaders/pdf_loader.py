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
        ocr_engine: str | None = None,
        gemini_ocr=None,
    ):
        self.ocr_enabled = settings.ocr_enabled if ocr_enabled is None else ocr_enabled
        self.ocr_language = ocr_language or settings.ocr_language
        self.ocr_dpi = ocr_dpi or settings.ocr_dpi
        self.ocr_min_chars = settings.ocr_min_chars if ocr_min_chars is None else ocr_min_chars
        self.ocr_engine = ocr_engine or settings.ocr_engine
        self.gemini_ocr = gemini_ocr  # injectable for tests
        self._ocr_available: bool | None = None  # Tesseract check, done lazily once

    def load(self, path: Path, document_name: str) -> list[DocumentPage]:
        try:
            # Context manager guarantees the file handle is closed on every path
            with pymupdf.open(path) as document:
                if document.needs_pass:
                    raise DocumentProcessingError("The PDF is password-protected. Remove the password and upload again.")
                self._check_gemini_budget(document)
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

        if len(text) >= self.ocr_min_chars or not self.ocr_enabled or self._engine() is None:
            return text, False

        ocr_text = self._ocr(page)
        # Keep whichever version has more content
        return (ocr_text, True) if len(ocr_text) > len(text) else (text, False)

    def _engine(self) -> str | None:
        """Which OCR engine to use: "tesseract", "gemini" or None (OCR unavailable)."""
        if self.ocr_engine in ("auto", "tesseract") and self._has_ocr():
            return "tesseract"
        if self.ocr_engine in ("auto", "gemini") and (self.gemini_ocr or settings.gemini_api_key):
            return "gemini"
        return None

    def _check_gemini_budget(self, document) -> None:
        """Gemini OCR costs one API call per page: refuse big scanned files with a clear message."""
        if not self.ocr_enabled or self._engine() != "gemini":
            return
        scanned = sum(1 for page in document if len(page.get_text("text").strip()) < self.ocr_min_chars)
        if scanned > settings.ocr_max_gemini_pages:
            raise DocumentProcessingError(
                f"This PDF has {scanned} scanned pages; the online demo reads up to "
                f"{settings.ocr_max_gemini_pages}. Upload a shorter file or a PDF with selectable text."
            )

    def _ocr(self, page) -> str:
        if self._engine() == "gemini":
            if self.gemini_ocr is None:
                from app.services.ocr import GeminiOCR

                self.gemini_ocr = GeminiOCR()
            # 150 dpi is plenty for a vision model and keeps requests small
            return self.gemini_ocr.image_to_text(page.get_pixmap(dpi=150).tobytes("png"))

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
                logger.info("Tesseract not found: scanned pages use Gemini OCR if configured.")
                self._ocr_available = False
        return self._ocr_available
