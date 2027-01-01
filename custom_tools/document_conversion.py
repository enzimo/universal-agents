"""Sandboxed ``anydoc`` document conversion and content/binary-keyed caching.

Converts Office, OpenDocument, RTF, EPUB, and PDF bytes to Markdown by running
the bundled ``anydoc`` executable strictly inside ``custom_tools.code_sandbox``
(Landlock + seccomp socket blocking, no network, private single-file input and
output folders, wall-clock timeout, file-size limit, address-space memory
limit, core dumps disabled, and bounded concurrency).

Security and caching invariants:
- Never falls back to unsandboxed execution or an in-process parser.
- Computes ``content_sha256`` directly from the bytes being converted (never
  from a caller-supplied hash) so altered bytes can never poison another
  attachment's cache slot.
- Keys the cache on ``(content_sha256, sha256(anydoc_binary), staging_ext)`` so
  any rebuilt or patched converter invalidates stale output automatically.
- Reads converter output and cache entries with ``ua_kernel.safe_open``
  (``O_NOFOLLOW``, regular single-link file, strict size cap).
- Enforces a fixed maximum cache age on read and supports a post-write source
  liveness check so a conversion that finishes after the original upload is
  deleted immediately evicts its cached copy.
"""

from __future__ import annotations

import fcntl
import hashlib
import logging
import math
import os
import re
import shutil
import signal
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from custom_tools.code_sandbox import (
    CODE_SANDBOX_KIND_LANDLOCK,
    ENV_CODE_SANDBOX_MODE,
    SYSTEM_READ_PATHS,
    document_conversion_sandbox_refusal,
    prepare_sandboxed_command,
    sandbox_link_refusal_path,
)
from custom_tools.code_sandbox_exec import SANDBOX_FAILURE_EXIT_CODE
from custom_tools.document_reading import CONVERTIBLE_SUFFIX_TO_FORMAT
from custom_tools.shell_execution import CancelSignal, ProcessRequest, run_process
from old_file_cleanup import (
    CONVERSION_STAGING_LOCK_FILENAME,
    CONVERSION_STAGING_PREFIX,
    CONVERTED_DOCUMENTS_MAX_AGE_DAYS,
    converted_documents_staging_dir,
    ensure_private_staging_dir,
    remove_converted_document_cache,
)
from runtime_settings.code_sandbox_contract import CodeSandboxUnavailable
from ua_kernel import safe_open
from ua_kernel.safe_open import (
    REASON_NOT_FOUND,
    REASON_ROOT_UNAVAILABLE,
    REASON_TOO_LARGE,
    UnsafePath,
)

logger = logging.getLogger(__name__)

DEFAULT_CONVERSION_TIMEOUT_SECONDS = 30.0
MAX_CONVERTED_MARKDOWN_BYTES = 8 * 1024 * 1024
MAX_CONVERSION_MEMORY_BYTES = 512 * 1024 * 1024
MAX_CONCURRENT_CONVERSIONS = 2
MAX_STDERR_BYTES = 64 * 1024
MAX_DIAGNOSTIC_CHARS = 500
DEFAULT_CONVERTED_CACHE_MAX_AGE_DAYS = CONVERTED_DOCUMENTS_MAX_AGE_DAYS
DEFAULT_CONVERTED_CACHE_MAX_AGE_SECONDS = (
    DEFAULT_CONVERTED_CACHE_MAX_AGE_DAYS * 24 * 60 * 60
)

REASON_ANYDOC_UNAVAILABLE = "anydoc_unavailable"
REASON_SANDBOX_UNAVAILABLE = "sandbox_unavailable"
REASON_CONVERSION_START_FAILED = "conversion_start_failed"
REASON_CONVERSION_TIMEOUT = "conversion_timeout"
REASON_CONVERSION_BUSY = "conversion_busy"
REASON_CONVERSION_CANCELLED = "conversion_cancelled"
REASON_OUTPUT_TOO_LARGE = "output_too_large"
REASON_DOCUMENT_TOO_COMPLEX = "document_too_complex"
REASON_PDF_NO_TEXT = "pdf_no_extractable_text"
REASON_CONVERSION_FAILED = "conversion_failed"
REASON_TEMP_STORAGE_UNAVAILABLE = "temp_storage_unavailable"
REASON_SOURCE_DELETED = "source_deleted"
REASON_SOURCE_CHECK_FAILED = "source_check_failed"

_CONVERSION_RAYON_THREADS = 2
_DEFAULT_CONVERTER_PATH = "/usr/local/bin:/usr/bin:/bin"
_SANDBOX_SETTINGS_KEYS = (
    ENV_CODE_SANDBOX_MODE,
    "TEAM_INSTANCE_ROOT",
    "SECURE_TOOL_BROKER_CREDENTIALS_DIR",
)
_OOM_STDERR_MARKERS = (
    "memory allocation",
    "cannot allocate memory",
    "out of memory",
    "memoryerror",
    "bad_alloc",
    "enomem",
)
_RESOURCE_LIMIT_STDERR_MARKERS = (
    "resource limit exceeded",
)
_FSIZE_STDERR_MARKERS = (
    "file too large",
    "os error 27",
    "efbig",
)
_ENOSPC_STDERR_MARKERS = (
    "no space left on device",
    "os error 28",
    "enospc",
)
_PDF_NO_TEXT_MARKER = "no extractable text"
_PDF_IMAGE_ONLY_TYPE_RE = re.compile(r"\((?:imagebased|imageonly|scanned)\b")
_SANDBOX_LAUNCHER_PREFIX = "code sandbox: "
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_BINARY_HASH_LOCK = threading.Lock()
_BINARY_HASH_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}
_CONVERSION_SEMAPHORE = threading.BoundedSemaphore(MAX_CONCURRENT_CONVERSIONS)


@dataclass(frozen=True)
class ConversionResult:
    """Outcome of converting one document to Markdown."""

    ok: bool
    markdown: str = ""
    cached: bool = False
    content_sha256: str = ""
    version_hash: str = ""
    reason: str = ""
    error: str = ""
    next_step: str = ""
    detail: str = ""

    def to_error_inspection(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": "conversion_error",
            "reason": self.reason or REASON_CONVERSION_FAILED,
            "error": self.error,
            "next_step": self.next_step,
        }
        if self.detail:
            payload["detail"] = self.detail
        return payload


def _failure(
    reason: str,
    error: str,
    next_step: str,
    *,
    content_sha256: str = "",
    version_hash: str = "",
    detail: str = "",
) -> ConversionResult:
    return ConversionResult(
        ok=False,
        content_sha256=content_sha256,
        version_hash=version_hash,
        reason=reason,
        error=error,
        next_step=next_step,
        detail=detail,
    )


def resolve_anydoc_binary(binary_path: str | Path | None = None) -> str | None:
    """Locate and resolve the ``anydoc`` executable, or return None if unavailable."""

    candidate = str(binary_path).strip() if binary_path is not None else ""
    if not candidate:
        candidate = (
            shutil.which("anydoc", path=_DEFAULT_CONVERTER_PATH)
            or shutil.which("anydoc")
            or ""
        )
    if not candidate:
        return None
    resolved = os.path.realpath(candidate)
    if not os.path.isfile(resolved) or not os.access(resolved, os.X_OK):
        return None
    return resolved


def anydoc_binary_hash(binary_path: str | Path) -> str:
    """Return the SHA-256 hex digest of ``binary_path``, cached by file identity and mtime."""

    resolved = os.path.realpath(str(binary_path))
    info = os.stat(resolved)
    cache_key = (
        resolved,
        info.st_dev,
        info.st_ino,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_size,
    )
    with _BINARY_HASH_LOCK:
        cached = _BINARY_HASH_CACHE.get(cache_key)
        if cached is not None:
            return cached
    hasher = hashlib.sha256()
    with open(resolved, "rb") as handle:
        while chunk := handle.read(1024 * 1024):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    with _BINARY_HASH_LOCK:
        _BINARY_HASH_CACHE[cache_key] = digest
    return digest


def conversion_version_hash(binary_sha256: str, staging_extension: str) -> str:
    """Compute the short cache version key from converter binary digest and staging extension."""

    material = f"v1\0{binary_sha256}\0{staging_extension}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()[:24]


def _minimal_sandbox_settings(
    settings_env: Mapping[str, str] | None,
) -> dict[str, str]:
    """Pass only the sandbox-mode and protected-root keys, omitting operator extra paths."""

    source = os.environ if settings_env is None else settings_env
    return {
        key: str(source[key])
        for key in _SANDBOX_SETTINGS_KEYS
        if key in source and source[key] is not None
    }


def _under_system_read_paths(resolved_path: str) -> bool:
    for root in SYSTEM_READ_PATHS:
        real_root = os.path.realpath(root).rstrip("/") or "/"
        if resolved_path == real_root or resolved_path.startswith(real_root + "/"):
            return True
    return False


def _sanitize_diagnostic(text: str, *, redact_paths: tuple[str, ...]) -> str:
    cleaned = _CONTROL_CHARS_RE.sub(" ", text or "")
    for raw_path in redact_paths:
        if raw_path:
            cleaned = cleaned.replace(raw_path, "<sandbox>")
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > MAX_DIAGNOSTIC_CHARS:
        return cleaned[: MAX_DIAGNOSTIC_CHARS - 3].rstrip() + "..."
    return cleaned


def _read_cached_markdown(
    cache_dir: Path,
    content_sha256: str,
    version_hash: str,
    *,
    max_output_bytes: int,
    max_cache_age_seconds: float | None,
) -> str | None:
    parts = (content_sha256, f"{version_hash}.md")
    try:
        with safe_open.opened_file(cache_dir, parts) as (descriptor, info):
            if info.st_size > max_output_bytes:
                logger.warning(
                    "Ignoring oversized cached conversion. event=converted_document_cache_oversized "
                    "sha256=%s size_bytes=%d",
                    content_sha256[:12],
                    info.st_size,
                )
                return None
            if (
                max_cache_age_seconds is not None
                and (time.time() - info.st_mtime) > max_cache_age_seconds
            ):
                return None
            with os.fdopen(os.dup(descriptor), "rb") as reader:
                raw = reader.read(max_output_bytes + 1)
    except UnsafePath as exc:
        missing_root = exc.reason == REASON_ROOT_UNAVAILABLE and isinstance(
            exc.__cause__, FileNotFoundError
        )
        if exc.reason != REASON_NOT_FOUND and not missing_root:
            logger.warning(
                "Refused unsafe converted-document cache entry. "
                "event=converted_document_cache_read_rejected sha256=%s reason=%s",
                content_sha256[:12],
                exc.reason,
            )
        return None
    except OSError as exc:
        logger.warning(
            "Failed to read converted-document cache entry. "
            "event=converted_document_cache_read_failed sha256=%s error=%s",
            content_sha256[:12],
            exc,
        )
        return None
    if len(raw) > max_output_bytes:
        return None
    return raw.decode("utf-8", errors="replace")


def _write_cached_markdown(
    cache_dir: Path,
    content_sha256: str,
    version_hash: str,
    markdown: str,
) -> bool:
    try:
        os.makedirs(cache_dir, mode=0o700, exist_ok=True)
        safe_open.write_bytes(
            cache_dir,
            (content_sha256, f"{version_hash}.md"),
            markdown.encode("utf-8"),
            create_directories=True,
        )
        return True
    except (OSError, UnsafePath) as exc:
        logger.warning(
            "Failed to cache converted document. event=converted_document_cache_write_failed "
            "sha256=%s error=%s",
            content_sha256[:12],
            exc,
        )
        return False


def _evict_cache_quietly(cache_dir: Path, content_sha256: str) -> None:
    try:
        remove_converted_document_cache(cache_dir, content_sha256)
    except (OSError, ValueError) as exc:
        logger.warning(
            "Failed to evict converted-document cache after source deletion. "
            "event=converted_document_cache_evict_failed sha256=%s error=%s",
            content_sha256[:12],
            exc,
        )


def _check_source_live(
    verify_source_live: Callable[[], bool], content_sha256: str
) -> Literal["live", "deleted", "error"]:
    try:
        return "live" if bool(verify_source_live()) else "deleted"
    except Exception as exc:
        logger.warning(
            "Post-conversion source liveness check failed; evicting cache and refusing result. "
            "event=document_conversion_liveness_check_failed sha256=%s error=%s",
            content_sha256[:12],
            exc,
        )
        return "error"


def _source_liveness_failure(
    state: Literal["deleted", "error"],
    *,
    content_sha256: str,
    version_hash: str,
) -> ConversionResult:
    if state == "deleted":
        return _failure(
            REASON_SOURCE_DELETED,
            "The uploaded file was deleted while it was being converted.",
            "Ask the person to send the file again if it is still needed.",
            content_sha256=content_sha256,
            version_hash=version_hash,
        )
    return _failure(
        REASON_SOURCE_CHECK_FAILED,
        "Could not verify that the uploaded file is still available after conversion.",
        "Try inspecting the file again shortly; if the problem continues, tell the person.",
        content_sha256=content_sha256,
        version_hash=version_hash,
    )


def _acquire_slot(
    semaphore: threading.BoundedSemaphore,
    *,
    wait_timeout_seconds: float,
    cancel_event: CancelSignal | None,
) -> ConversionResult | None:
    deadline = time.monotonic() + wait_timeout_seconds
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return _failure(
                REASON_CONVERSION_CANCELLED,
                "Document conversion was stopped because the task was cancelled.",
                "Stop work for this cancelled task.",
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return _failure(
                REASON_CONVERSION_BUSY,
                (
                    f"Document conversion could not start within {wait_timeout_seconds:g} seconds "
                    "because other conversions are running."
                ),
                "Try inspecting the document again shortly.",
            )
        if semaphore.acquire(timeout=min(0.05, remaining)):
            return None


def _has_sandbox_launcher_error(stderr: str) -> bool:
    for line in (stderr or "").splitlines():
        if line.strip().lower().startswith(_SANDBOX_LAUNCHER_PREFIX):
            return True
    return False


def _classify_process_failure(
    *,
    exit_code: int,
    termination_reason: str,
    stderr: str,
    timeout_seconds: float,
    max_output_bytes: int,
    redact_paths: tuple[str, ...],
    content_sha256: str,
    version_hash: str,
) -> ConversionResult:
    if termination_reason == "timeout" or exit_code == 128 + signal.SIGXCPU:
        return _failure(
            REASON_CONVERSION_TIMEOUT,
            f"Document conversion timed out after {timeout_seconds:g} seconds.",
            (
                "Tell the person the document took too long to convert, or use "
                "copy_to_workspace=true to process it with a script if you have shell access."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
        )
    if termination_reason == "cancelled":
        return _failure(
            REASON_CONVERSION_CANCELLED,
            "Document conversion was stopped because the task was cancelled.",
            "Stop work for this cancelled task.",
            content_sha256=content_sha256,
            version_hash=version_hash,
        )
    if termination_reason == "spawn_error":
        detail = _sanitize_diagnostic(stderr, redact_paths=redact_paths)
        return _failure(
            REASON_CONVERSION_START_FAILED,
            "The document converter process could not be started on this host right now.",
            (
                "Try inspecting the file again shortly, or use copy_to_workspace=true if you "
                "have shell access."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
            detail=detail,
        )

    if exit_code == SANDBOX_FAILURE_EXIT_CODE and _has_sandbox_launcher_error(stderr):
        detail = _sanitize_diagnostic(stderr, redact_paths=redact_paths)
        return _failure(
            REASON_SANDBOX_UNAVAILABLE,
            "The document conversion sandbox could not be started on this host.",
            (
                "Use copy_to_workspace=true and the convert-documents-to-markdown skill if you "
                "have shell access, or tell the person this host cannot convert the file safely."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
            detail=detail,
        )

    lowered = (stderr or "").lower()
    if exit_code == 128 + signal.SIGXFSZ or any(
        marker in lowered for marker in _FSIZE_STDERR_MARKERS
    ):
        return _failure(
            REASON_OUTPUT_TOO_LARGE,
            f"Converted Markdown exceeded the {max_output_bytes} byte output limit.",
            (
                "Use copy_to_workspace=true and convert or filter the document in your workspace "
                "if you have shell access, or ask the person for a smaller excerpt."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
        )

    if any(marker in lowered for marker in _ENOSPC_STDERR_MARKERS):
        return _failure(
            REASON_TEMP_STORAGE_UNAVAILABLE,
            "This host ran out of temporary storage while converting the document.",
            (
                "Try inspecting the file again shortly, or tell the person this host "
                "had a temporary storage error while converting the file."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
        )

    if (
        exit_code in (128 + signal.SIGABRT, 128 + signal.SIGKILL)
        or any(marker in lowered for marker in _OOM_STDERR_MARKERS)
        or any(marker in lowered for marker in _RESOURCE_LIMIT_STDERR_MARKERS)
    ):
        return _failure(
            REASON_DOCUMENT_TOO_COMPLEX,
            (
                "The document exceeded the converter's complexity or memory limit "
                "and could not be converted safely."
            ),
            (
                "Tell the person the document is too large or complex to convert automatically, "
                "or ask for a smaller or simpler version."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
        )

    # anydoc detects PDF format from content regardless of the staged filename extension.
    # Say "scanned or image-only" only when the converter specifically reports an image-only PDF.
    if _PDF_NO_TEXT_MARKER in lowered:
        if _PDF_IMAGE_ONLY_TYPE_RE.search(lowered):
            return _failure(
                REASON_PDF_NO_TEXT,
                (
                    "This PDF has no extractable text (it appears to be scanned or image-only), "
                    "and OCR is not performed automatically."
                ),
                "Tell the person the PDF contains no searchable text and needs OCR or a text-based version.",
                content_sha256=content_sha256,
                version_hash=version_hash,
            )
        detail = _sanitize_diagnostic(stderr, redact_paths=redact_paths)
        return _failure(
            REASON_CONVERSION_FAILED,
            "This PDF did not produce usable text during conversion (its font encodings or layout could not be extracted).",
            (
                "Use copy_to_workspace=true if you have shell access to inspect the PDF with "
                "another tool, or ask the person for a text-based copy."
            ),
            content_sha256=content_sha256,
            version_hash=version_hash,
            detail=detail,
        )

    detail = _sanitize_diagnostic(stderr, redact_paths=redact_paths)
    return _failure(
        REASON_CONVERSION_FAILED,
        "The document could not be converted to Markdown.",
        (
            "Tell the person the file could not be converted (it may be damaged, encrypted, "
            "or in an unsupported variant), or use copy_to_workspace=true if you have shell access."
        ),
        content_sha256=content_sha256,
        version_hash=version_hash,
        detail=detail,
    )


def convert_document_to_markdown(
    data: bytes,
    *,
    staging_extension: str,
    is_pdf: bool = False,
    cache_dir: Path | None = None,
    anydoc_binary: str | Path | None = None,
    settings_env: Mapping[str, str] | None = None,
    timeout_seconds: float = DEFAULT_CONVERSION_TIMEOUT_SECONDS,
    slot_wait_timeout_seconds: float | None = None,
    max_output_bytes: int = MAX_CONVERTED_MARKDOWN_BYTES,
    max_memory_bytes: int = MAX_CONVERSION_MEMORY_BYTES,
    max_cache_age_seconds: float | None = DEFAULT_CONVERTED_CACHE_MAX_AGE_SECONDS,
    cancel_event: CancelSignal | None = None,
    on_spawn: Callable[[int], None] | None = None,
    verify_source_live: Callable[[], bool] | None = None,
    semaphore: threading.BoundedSemaphore | None = None,
) -> ConversionResult:
    """Convert raw document bytes to Markdown inside the Landlock+seccomp sandbox.

    Always hashes ``data`` directly (never accepts a caller-supplied hash) so
    cache entries are keyed strictly by the exact bytes converted and the
    converter binary's SHA-256 digest.
    """

    ext = str(staging_extension or "").lower()
    if ext not in CONVERTIBLE_SUFFIX_TO_FORMAT:
        raise ValueError(f"Unsupported staging extension for conversion: {staging_extension!r}")
    if isinstance(max_output_bytes, bool) or not isinstance(max_output_bytes, int) or max_output_bytes < 1:
        raise ValueError("max_output_bytes must be a positive integer.")
    if isinstance(max_memory_bytes, bool) or not isinstance(max_memory_bytes, int) or max_memory_bytes < 1:
        raise ValueError("max_memory_bytes must be a positive integer.")
    if timeout_seconds <= 0:
        raise ValueError("timeout_seconds must be greater than zero.")
    wait_timeout = timeout_seconds if slot_wait_timeout_seconds is None else slot_wait_timeout_seconds
    if wait_timeout <= 0:
        raise ValueError("slot_wait_timeout_seconds must be greater than zero.")

    content_sha256 = hashlib.sha256(data).hexdigest()
    if cancel_event is not None and cancel_event.is_set():
        return _failure(
            REASON_CONVERSION_CANCELLED,
            "Document conversion was stopped because the task was cancelled.",
            "Stop work for this cancelled task.",
            content_sha256=content_sha256,
        )

    resolved_bin = resolve_anydoc_binary(anydoc_binary)
    if resolved_bin is None:
        return _failure(
            REASON_ANYDOC_UNAVAILABLE,
            "The bundled anydoc converter is not installed or is not runnable on this host.",
            (
                "Tell the person this host cannot convert Office or PDF documents automatically, "
                "or use copy_to_workspace=true if another tool is available in your workspace."
            ),
            content_sha256=content_sha256,
        )

    minimal_settings = _minimal_sandbox_settings(settings_env)
    sandbox_refusal = document_conversion_sandbox_refusal(minimal_settings)
    if sandbox_refusal is not None:
        is_transient = "try again" in sandbox_refusal.lower()
        return _failure(
            REASON_SANDBOX_UNAVAILABLE,
            sandbox_refusal,
            (
                "Try inspecting the file again shortly, or use copy_to_workspace=true and the "
                "convert-documents-to-markdown skill if you have shell access."
                if is_transient
                else (
                    "Use copy_to_workspace=true and the convert-documents-to-markdown skill if you "
                    "have shell access, or tell the person this host cannot convert the file safely."
                )
            ),
            content_sha256=content_sha256,
        )

    try:
        binary_sha256 = anydoc_binary_hash(resolved_bin)
    except OSError:
        return _failure(
            REASON_ANYDOC_UNAVAILABLE,
            "The bundled anydoc converter could not be read on this host.",
            "Tell the person this host cannot convert Office or PDF documents automatically.",
            content_sha256=content_sha256,
        )
    version_hash = conversion_version_hash(binary_sha256, ext)

    if cache_dir is not None:
        cached_text = _read_cached_markdown(
            cache_dir,
            content_sha256,
            version_hash,
            max_output_bytes=max_output_bytes,
            max_cache_age_seconds=max_cache_age_seconds,
        )
        if cached_text is not None:
            return ConversionResult(
                ok=True,
                markdown=cached_text,
                cached=True,
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

    active_semaphore = _CONVERSION_SEMAPHORE if semaphore is None else semaphore
    slot_error = _acquire_slot(
        active_semaphore,
        wait_timeout_seconds=wait_timeout,
        cancel_event=cancel_event,
    )
    if slot_error is not None:
        return ConversionResult(
            ok=False,
            content_sha256=content_sha256,
            version_hash=version_hash,
            reason=slot_error.reason,
            error=slot_error.error,
            next_step=slot_error.next_step,
        )

    try:
        if cache_dir is not None:
            cached_text = _read_cached_markdown(
                cache_dir,
                content_sha256,
                version_hash,
                max_output_bytes=max_output_bytes,
                max_cache_age_seconds=max_cache_age_seconds,
            )
            if cached_text is not None:
                if verify_source_live is not None:
                    live_state = _check_source_live(verify_source_live, content_sha256)
                    if live_state != "live":
                        _evict_cache_quietly(cache_dir, content_sha256)
                        return _source_liveness_failure(
                            live_state,
                            content_sha256=content_sha256,
                            version_hash=version_hash,
                        )
                return ConversionResult(
                    ok=True,
                    markdown=cached_text,
                    cached=True,
                    content_sha256=content_sha256,
                    version_hash=version_hash,
                )

        # Start the document's own conversion time limit after the slot is acquired.
        return _run_sandboxed_conversion(
            data=data,
            ext=ext,
            is_pdf=is_pdf,
            resolved_bin=resolved_bin,
            minimal_settings=minimal_settings,
            content_sha256=content_sha256,
            version_hash=version_hash,
            cache_dir=cache_dir,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            max_memory_bytes=max_memory_bytes,
            cancel_event=cancel_event,
            on_spawn=on_spawn,
            verify_source_live=verify_source_live,
        )
    finally:
        active_semaphore.release()


def _run_sandboxed_conversion(
    *,
    data: bytes,
    ext: str,
    is_pdf: bool,
    resolved_bin: str,
    minimal_settings: Mapping[str, str],
    content_sha256: str,
    version_hash: str,
    cache_dir: Path | None,
    timeout_seconds: float,
    max_output_bytes: int,
    max_memory_bytes: int,
    cancel_event: CancelSignal | None,
    on_spawn: Callable[[int], None] | None,
    verify_source_live: Callable[[], bool] | None,
) -> ConversionResult:
    staging_parent: Path | None = None
    work_root: Path | None = None
    lock_fd: int | None = None
    try:
        try:
            staging_parent = ensure_private_staging_dir(
                converted_documents_staging_dir(cache_dir)
            )
            work_root = Path(
                tempfile.mkdtemp(prefix=CONVERSION_STAGING_PREFIX, dir=str(staging_parent))
            )
            # Hold an exclusive flock on .conversion.lock for the entire lifetime of
            # work_root (including teardown) so abandoned-folder sweeps never delete a
            # folder a live conversion is using, while a crashed process releases the
            # lock automatically and lets the sweep reclaim it immediately.
            lock_fd = os.open(
                str(work_root / CONVERSION_STAGING_LOCK_FILENAME),
                os.O_CREAT | os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW,
                0o600,
            )
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.write(lock_fd, f"{os.getpid()}\n".encode("ascii"))
            in_dir = work_root / "in"
            out_dir = work_root / "out"
            os.mkdir(in_dir, 0o700)
            os.mkdir(out_dir, 0o700)
            input_name = f"document{ext}"
            safe_open.write_bytes(in_dir, (input_name,), data)
            input_file = in_dir / input_name
            os.chmod(input_file, 0o400)
            output_file = out_dir / "output.md"
        except (OSError, UnsafePath) as exc:
            logger.warning(
                "Could not prepare temporary storage for document conversion. "
                "event=document_conversion_temp_setup_failed sha256=%s error=%s",
                content_sha256[:12],
                exc,
            )
            return _failure(
                REASON_TEMP_STORAGE_UNAVAILABLE,
                "This host could not prepare temporary storage to convert the document.",
                (
                    "Try inspecting the file again shortly, or tell the person this host "
                    "had a temporary storage error while converting the file."
                ),
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

        extra_read_roots = () if _under_system_read_paths(resolved_bin) else (resolved_bin,)
        # Limit glibc to a single malloc arena and cap rayon's worker thread pool:
        # anydoc's PDF parser spawns one rayon worker per core, and glibc reserves
        # a large virtual address-space arena (plus thread stack) per thread, which
        # counts against RLIMIT_AS even when resident memory is small and would
        # otherwise reject ordinary long PDFs on multi-core hosts.
        child_env = {
            "PATH": _DEFAULT_CONVERTER_PATH,
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "MALLOC_ARENA_MAX": "1",
            "RAYON_NUM_THREADS": str(_CONVERSION_RAYON_THREADS),
        }
        # RLIMIT_CPU sums CPU time across all threads (RAYON_NUM_THREADS=2), so
        # scale slightly above timeout_seconds * threads; combined with parent_pid
        # (PR_SET_PDEATHSIG), an orphaned converter ends on its own even if the
        # agent process is SIGKILLed.
        max_cpu_seconds = max(2, math.ceil(timeout_seconds * _CONVERSION_RAYON_THREADS) + 5)
        try:
            command = prepare_sandboxed_command(
                (resolved_bin, str(input_file), "--output", str(output_file)),
                task_roots=(),
                env=child_env,
                settings_env=minimal_settings,
                network=False,
                read_only_roots=extra_read_roots,
                granted_read_roots=(str(in_dir),),
                unconfined=False,
                scratch_dir=str(out_dir),
                block_sockets=True,
                max_file_bytes=max_output_bytes + 1,
                max_memory_bytes=max_memory_bytes,
                max_cpu_seconds=max_cpu_seconds,
                parent_pid=os.getpid(),
            )
        except CodeSandboxUnavailable as exc:
            is_transient = "try again" in str(exc).lower()
            return _failure(
                REASON_SANDBOX_UNAVAILABLE,
                str(exc),
                (
                    "Try inspecting the file again shortly, or use copy_to_workspace=true and the "
                    "convert-documents-to-markdown skill if you have shell access."
                    if is_transient
                    else (
                        "Use copy_to_workspace=true and the convert-documents-to-markdown skill if "
                        "you have shell access, or tell the person this host cannot convert the file."
                    )
                ),
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

        if command.sandbox != CODE_SANDBOX_KIND_LANDLOCK:
            return _failure(
                REASON_SANDBOX_UNAVAILABLE,
                "Document conversion requires the Landlock sandbox and never runs unconfined.",
                (
                    "Use copy_to_workspace=true and the convert-documents-to-markdown skill if "
                    "you have shell access, or tell the person this host cannot convert the file."
                ),
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

        process_result = run_process(
            ProcessRequest(
                argv=command.argv,
                cwd=str(out_dir),
                env=command.env,
                timeout_seconds=timeout_seconds,
                max_output_bytes=MAX_STDERR_BYTES,
            ),
            cancel_event=cancel_event,
            on_spawn=on_spawn,
        )

        redact_paths = (
            str(in_dir),
            str(out_dir),
            str(work_root),
            str(staging_parent),
            resolved_bin,
        )
        if process_result.termination_reason != "exited" or process_result.exit_code != 0:
            link_refusal = sandbox_link_refusal_path(
                command, process_result.exit_code, process_result.stderr
            )
            if link_refusal is not None:
                logger.warning(
                    "Document conversion sandbox refused a symlinked path. "
                    "event=document_conversion_symlink_refused sha256=%s",
                    content_sha256[:12],
                )
            return _classify_process_failure(
                exit_code=process_result.exit_code,
                termination_reason=process_result.termination_reason,
                stderr=process_result.stderr,
                timeout_seconds=timeout_seconds,
                max_output_bytes=max_output_bytes,
                redact_paths=redact_paths,
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

        try:
            markdown_bytes = safe_open.read_bytes(
                out_dir, ("output.md",), max_bytes=max_output_bytes
            )
        except UnsafePath as exc:
            if exc.reason == REASON_TOO_LARGE:
                return _failure(
                    REASON_OUTPUT_TOO_LARGE,
                    f"Converted Markdown exceeded the {max_output_bytes} byte output limit.",
                    (
                        "Use copy_to_workspace=true and convert or filter the document in your "
                        "workspace if you have shell access, or ask the person for a smaller excerpt."
                    ),
                    content_sha256=content_sha256,
                    version_hash=version_hash,
                )
            logger.warning(
                "Converter output could not be opened safely. "
                "event=document_conversion_unsafe_output sha256=%s reason=%s",
                content_sha256[:12],
                exc.reason,
            )
            return _failure(
                REASON_CONVERSION_FAILED,
                "The converter did not produce a readable Markdown output file.",
                "Tell the person the document could not be converted.",
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

        markdown = markdown_bytes.decode("utf-8", errors="replace")
        if is_pdf and not markdown.strip():
            return _failure(
                REASON_CONVERSION_FAILED,
                "This PDF produced no readable text during conversion.",
                (
                    "Use copy_to_workspace=true if you have shell access to inspect the PDF with "
                    "another tool, or ask the person for another copy."
                ),
                content_sha256=content_sha256,
                version_hash=version_hash,
            )

        if cache_dir is not None:
            _write_cached_markdown(cache_dir, content_sha256, version_hash, markdown)
        if verify_source_live is not None:
            live_state = _check_source_live(verify_source_live, content_sha256)
            if live_state != "live":
                if cache_dir is not None:
                    _evict_cache_quietly(cache_dir, content_sha256)
                return _source_liveness_failure(
                    live_state,
                    content_sha256=content_sha256,
                    version_hash=version_hash,
                )

        return ConversionResult(
            ok=True,
            markdown=markdown,
            cached=False,
            content_sha256=content_sha256,
            version_hash=version_hash,
        )
    finally:
        # Remove work_root while still holding lock_fd so an abandoned-folder
        # sweep can never observe the lock released before teardown finishes.
        if work_root is not None:
            shutil.rmtree(work_root, ignore_errors=True)
        if lock_fd is not None:
            try:
                os.close(lock_fd)
            except OSError:
                pass


__all__ = [
    "ConversionResult",
    "DEFAULT_CONVERSION_TIMEOUT_SECONDS",
    "DEFAULT_CONVERTED_CACHE_MAX_AGE_DAYS",
    "DEFAULT_CONVERTED_CACHE_MAX_AGE_SECONDS",
    "MAX_CONCURRENT_CONVERSIONS",
    "MAX_CONVERSION_MEMORY_BYTES",
    "MAX_CONVERTED_MARKDOWN_BYTES",
    "MAX_DIAGNOSTIC_CHARS",
    "MAX_STDERR_BYTES",
    "REASON_ANYDOC_UNAVAILABLE",
    "REASON_CONVERSION_BUSY",
    "REASON_CONVERSION_CANCELLED",
    "REASON_CONVERSION_FAILED",
    "REASON_CONVERSION_START_FAILED",
    "REASON_CONVERSION_TIMEOUT",
    "REASON_DOCUMENT_TOO_COMPLEX",
    "REASON_OUTPUT_TOO_LARGE",
    "REASON_PDF_NO_TEXT",
    "REASON_SANDBOX_UNAVAILABLE",
    "REASON_SOURCE_CHECK_FAILED",
    "REASON_SOURCE_DELETED",
    "REASON_TEMP_STORAGE_UNAVAILABLE",
    "anydoc_binary_hash",
    "conversion_version_hash",
    "convert_document_to_markdown",
    "resolve_anydoc_binary",
]
