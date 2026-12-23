"""Application exceptions and centralized FastAPI exception handlers."""

import logging
from http import HTTPStatus
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

logger = logging.getLogger(__name__)


class AppError(Exception):
    """Base class for expected, user-facing application errors.

    Attributes:
        status_code: HTTP status code returned to the client.
        error_code: Stable machine-readable error identifier.
        message: Human-readable description of the problem.
        details: Optional structured context for the client.
    """

    status_code: int = HTTPStatus.BAD_REQUEST
    error_code: str = "bad_request"

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidFileError(AppError):
    """The uploaded file is unsupported, corrupted or otherwise invalid."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    error_code = "invalid_file"


class FileTooLargeError(AppError):
    """The uploaded file exceeds the configured size limit."""

    status_code = HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    error_code = "file_too_large"


class EmptyDocumentError(AppError):
    """The document contains no extractable text."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    error_code = "empty_document"


class DuplicateDocumentError(AppError):
    """A document with identical content has already been ingested."""

    status_code = HTTPStatus.CONFLICT
    error_code = "duplicate_document"


class InvalidChunkingParametersError(AppError):
    """Chunk size / overlap values are invalid."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    error_code = "invalid_chunking_parameters"


class TokenLimitExceededError(AppError):
    """A chunk would be silently truncated by the embedding model."""

    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    error_code = "token_limit_exceeded"


class IngestionError(AppError):
    """Ingestion failed after processing started (vectors were rolled back)."""

    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    error_code = "ingestion_failed"


class VectorStoreError(AppError):
    """Qdrant is unavailable or rejected an operation."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    error_code = "vector_store_unavailable"


class EmbeddingError(AppError):
    """The embedding model failed to encode text."""

    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    error_code = "embedding_failed"


class LLMServiceError(AppError):
    """The LLM provider failed, timed out or returned unusable output."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    error_code = "llm_unavailable"


class DatabaseError(AppError):
    """PostgreSQL is unavailable or a transaction failed."""

    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    error_code = "database_unavailable"


def _error_body(code: str, message: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"success": False, "error": {"code": code, "message": message, "details": details or {}}}


async def _app_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, AppError)
    log = logger.error if exc.status_code >= 500 else logger.info
    log(
        "Request failed",
        extra={"path": request.url.path, "error_code": exc.error_code, "status": exc.status_code},
    )
    return JSONResponse(
        status_code=exc.status_code, content=_error_body(exc.error_code, exc.message, exc.details)
    )


async def _validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = [
        {"field": ".".join(str(part) for part in err["loc"]), "message": err["msg"]}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        content=_error_body("validation_error", "Request validation failed", {"errors": errors}),
    )


async def _database_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Database error", extra={"path": request.url.path, "error": type(exc).__name__})
    return JSONResponse(
        status_code=HTTPStatus.SERVICE_UNAVAILABLE,
        content=_error_body("database_unavailable", "The database is currently unavailable"),
    )


async def _unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error", extra={"path": request.url.path})
    return JSONResponse(
        status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        content=_error_body("internal_error", "An unexpected error occurred"),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Attach the centralized exception handlers to the FastAPI app."""
    app.add_exception_handler(AppError, _app_error_handler)
    app.add_exception_handler(RequestValidationError, _validation_error_handler)
    app.add_exception_handler(SQLAlchemyError, _database_error_handler)
    app.add_exception_handler(Exception, _unhandled_error_handler)
