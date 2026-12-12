"""Maps file extensions to loaders."""

from app.services.loaders.base import DocumentLoader
from app.services.loaders.docx_loader import DocxLoader
from app.services.loaders.pdf_loader import PdfLoader
from app.services.loaders.text_loader import TextLoader

_LOADERS: dict[str, type] = {
    ".pdf": PdfLoader,
    ".docx": DocxLoader,
    ".txt": TextLoader,
    ".md": TextLoader,
    ".markdown": TextLoader,
}

SUPPORTED_EXTENSIONS = frozenset(_LOADERS)


def get_loader(extension: str) -> DocumentLoader | None:
    """Return a loader instance for the extension (case-insensitive), or None."""
    loader_cls = _LOADERS.get(extension.lower())
    return loader_cls() if loader_cls else None
