"""Custom exception hierarchy — raised in services/, mapped to HTTP in core/errors.py."""

from __future__ import annotations


class AppError(Exception):
    """Base class for all application-raised errors."""


class NotFoundError(AppError):
    pass


class ValidationError(AppError):
    pass


class ExternalServiceError(AppError):
    """Raised when a downstream dependency (LLM, vector store, Redis) fails."""
