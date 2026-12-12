"""Domain errors, mapped to HTTP responses in app.main."""


class AppError(Exception):
    """Base class for expected application errors."""

    status_code = 500


class DocumentProcessingError(AppError, ValueError):
    """File is missing, unsupported, unreadable or has no text."""

    status_code = 422


class DocumentNotFoundError(AppError):
    status_code = 404


class ConfigurationError(AppError):
    """The server is set up wrongly (missing setting, mismatched index)."""

    status_code = 500


class ExternalServiceError(AppError):
    """Gemini (LLM or embeddings) call failed."""

    status_code = 502
