"""Exceptions shared across Knowledge Base exporter modules."""

from __future__ import annotations

import logging
import threading


class KnowledgeExportError(Exception):
    """Plain-language error raised when a knowledge export cannot proceed."""

    def __init__(self, message: str, *, page_ref: str = "") -> None:
        super().__init__(message)
        self.page_ref = page_ref


class ExportSizeLimitError(KnowledgeExportError):
    """Raised when rendered export bytes exceed ``ExportOptions.max_uncompressed_bytes``."""

    def __init__(self, limit_bytes: int, message: str) -> None:
        super().__init__(message)
        self.limit_bytes = limit_bytes


class ExportCancelledError(KnowledgeExportError):
    """Raised when an in-progress knowledge export is cancelled by the caller."""


def check_export_cancelled(cancel_event: threading.Event | None) -> None:
    """Abort an export worker thread promptly once its stop event is set."""

    if cancel_event is not None and cancel_event.is_set():
        raise ExportCancelledError("Knowledge export was cancelled.")


def wrap_page_render_error(
    page_ref: str,
    exc: Exception,
    *,
    logger: logging.Logger,
    event: str,
) -> KnowledgeExportError:
    """Log an unexpected per-page render exception and wrap it with ``page_ref`` (C33, C39)."""

    logger.exception("event=%s page=%s", event, page_ref)
    return KnowledgeExportError(f"Could not render {page_ref}: {exc}", page_ref=page_ref)
