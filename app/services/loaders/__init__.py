"""File loaders: one per format, each returning a list of DocumentPage."""

from app.services.loaders.base import DocumentLoader
from app.services.loaders.registry import SUPPORTED_EXTENSIONS, get_loader

__all__ = ["DocumentLoader", "SUPPORTED_EXTENSIONS", "get_loader"]
