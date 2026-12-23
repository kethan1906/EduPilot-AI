"""Application errors. Each carries the HTTP status the API should return.

Messages of these errors are shown to the user, so they must never contain
internal details (stack traces, hostnames, raw upstream responses). Those
are written to the server log instead.
"""


class EduPilotError(Exception):
    status_code = 500


class DocumentError(EduPilotError):
    """The uploaded PDF cannot be processed (empty, corrupt, encrypted, no text)."""
    status_code = 422


class DuplicateDocumentError(EduPilotError):
    """The same PDF (byte-for-byte) is already indexed."""
    status_code = 409


class IngestionError(EduPilotError):
    """Ingestion failed for a reason that is not the user's file."""
    status_code = 500


class DatabaseUnavailable(EduPilotError):
    status_code = 503


class EmbeddingError(EduPilotError):
    """The embedding model could not be loaded or run."""
    status_code = 503


class RetrievalError(EduPilotError):
    status_code = 503


class LLMError(EduPilotError):
    status_code = 502


class LLMBusyError(LLMError):
    """The free AI allowance is used up for now (per minute or per day)."""
    status_code = 429


class LLMTimeoutError(LLMError):
    status_code = 504
