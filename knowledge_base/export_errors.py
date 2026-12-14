"""Exceptions shared across Knowledge Base exporter modules."""

from __future__ import annotations


class KnowledgeExportError(Exception):
    """Plain-language error raised when a knowledge export cannot proceed."""


class ExportSizeLimitError(KnowledgeExportError):
    """Raised when rendered export bytes exceed ``ExportOptions.max_uncompressed_bytes``."""

    def __init__(self, limit_bytes: int, message: str) -> None:
        super().__init__(message)
        self.limit_bytes = limit_bytes
