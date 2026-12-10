"""Document ingestion: pick a loader by file type and extract page-wise text."""

from pathlib import Path

from app.core.exceptions import DocumentProcessingError
from app.models.document import DocumentPage
from app.services.loaders import SUPPORTED_EXTENSIONS, get_loader


class DocumentService:
    supported_extensions = SUPPORTED_EXTENSIONS

    def extract_text(self, file_path: str | Path, document_name: str | None = None) -> list[DocumentPage]:
        """Extract non-empty text from a PDF, DOCX, TXT or Markdown file.

        Args:
            file_path: path of the file on disk.
            document_name: name stored with each page (defaults to the file name).

        Raises:
            DocumentProcessingError (a ValueError): if the file is missing,
            unsupported, unreadable, or has no extractable text.
        """
        path = Path(file_path)
        name = document_name or path.name

        if not path.is_file():
            raise DocumentProcessingError(f"Unable to read the {self._label(path)} file.")

        loader = get_loader(path.suffix)
        if loader is None:
            allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise DocumentProcessingError(f"Unsupported file type '{path.suffix}'. Allowed: {allowed}")

        return loader.load(path, name)

    @staticmethod
    def _label(path: Path) -> str:
        return path.suffix.lstrip(".").upper() or "input"
