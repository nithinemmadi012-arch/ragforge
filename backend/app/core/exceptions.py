"""Domain exceptions. The API layer maps each to an HTTP status in one place."""

from __future__ import annotations


class RAGForgeError(Exception):
    """Base class for all expected (non-bug) errors."""

    status_code: int = 400

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class NotFoundError(RAGForgeError):
    status_code = 404


class ConflictError(RAGForgeError):
    status_code = 409


class InvalidInputError(RAGForgeError):
    status_code = 422


class UnsupportedFileError(RAGForgeError):
    status_code = 415


class ComponentNotFoundError(NotFoundError):
    pass


class ComponentUnavailableError(RAGForgeError):
    """The component exists but its dependency / API key / service is missing."""

    status_code = 400


class PipelineError(RAGForgeError):
    """A stage failed while running a pipeline."""

    status_code = 500


class ExternalServiceError(RAGForgeError):
    """An upstream service (Ollama, a vector DB, a hosted API) failed."""

    status_code = 502
