"""Lightweight ``UA1_BLOBS`` exception types and pure-stdlib SHA-256 digest helpers.

Kept free of ``custom_messages.wire.*``, ``nats``, and ``pydantic`` imports so tool modules
and command-line gateways can reference ``BlobError`` subclasses and verify attachment digests
without eagerly loading the generated protocol 1 wire models.
"""

from __future__ import annotations

import base64
import hashlib
import re
from typing import Final

MAX_TASK_ATTACHMENT_BYTES: Final[int] = 64 * 1024 * 1024

_HEX_SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[0-9a-fA-F]{64}$")
_B64URL_SHA256_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9_-]{43}$")


class BlobError(Exception):
    """Base error for protocol 1 ``UA1_BLOBS`` operations."""


class BlobNotFound(BlobError):
    """The requested blob object does not exist in ``OBJ_UA1_BLOBS``."""


class BlobDeleted(BlobNotFound):
    """The requested blob object has a ``deleted: true`` metadata marker."""


class BlobCorrupted(BlobError):
    """Stored blob metadata or chunk bytes failed integrity verification."""


class BlobTooLarge(BlobError):
    """The blob exceeds the caller's maximum byte limit."""


class BlobWriteTimedOut(BlobError):
    """Writing chunks reached half the orphan-chunk grace window; metadata was not published."""


class BlobStoreFull(BlobError):
    """``OBJ_UA1_BLOBS`` refused a publish because its byte limit was reached (JetStream 10077)."""


class BlobConcurrentWrite(BlobError):
    """A metadata compare-and-set publish failed because another write moved the subject sequence."""


class BlobSubjectListShifted(BlobError):
    """Paginated ``STREAM.INFO`` subject listing shifted across pages on every attempt."""


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def sha256_unpadded(data: bytes) -> str:
    """Unpadded base64url SHA-256 digest of ``data``."""

    return _b64url_encode(hashlib.sha256(data).digest())


def validate_sha256(sha256: str) -> str:
    """Validate an unpadded canonical base64url SHA-256 digest (43 chars, 32 bytes)."""

    if not isinstance(sha256, str) or not _B64URL_SHA256_PATTERN.fullmatch(sha256):
        raise ValueError(f"invalid blob sha256: {sha256!r}")
    raw = base64.urlsafe_b64decode(sha256 + "=")
    if len(raw) != 32 or _b64url_encode(raw) != sha256:
        raise ValueError(f"invalid blob sha256: {sha256!r}")
    return sha256


def canonical_sha256_b64url(digest: str) -> str:
    """Accept either 64-char hex or 43-char unpadded base64url SHA-256; return base64url."""

    cleaned = str(digest or "").strip()
    if _HEX_SHA256_PATTERN.fullmatch(cleaned):
        return _b64url_encode(bytes.fromhex(cleaned))
    return validate_sha256(cleaned)


__all__ = [
    "BlobConcurrentWrite",
    "BlobCorrupted",
    "BlobDeleted",
    "BlobError",
    "BlobNotFound",
    "BlobStoreFull",
    "BlobSubjectListShifted",
    "BlobTooLarge",
    "BlobWriteTimedOut",
    "MAX_TASK_ATTACHMENT_BYTES",
    "canonical_sha256_b64url",
    "sha256_unpadded",
    "validate_sha256",
]
