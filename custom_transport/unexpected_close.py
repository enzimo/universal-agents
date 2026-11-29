"""Process-level exit trigger for an unexpected NATS connection close.

Kept separate from ``custom_transport.nats_adapter`` so long-lived process
entry points can import the exit signal and forced-exit watchdog policy without
mixing process termination logic into the message transport adapter.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Optional

UnexpectedCloseHandler = Callable[[Optional[BaseException]], Any]

# Default deadline for process cleanup after an unexpected NATS close before
# forcing os._exit(1) so a supervisor can restart a process whose cleanup hung
# on the dead connection.
DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS = 45.0
_ERROR_SUMMARY_TEXT_LIMIT = 240


def format_error_summary(
    exc: Optional[BaseException], *, text_limit: int = _ERROR_SUMMARY_TEXT_LIMIT
) -> str:
    """Short one-line summary of an exception for structured logs."""

    if exc is None:
        return "none"
    text = " ".join(str(exc).split())
    if text:
        return f"{type(exc).__name__}: {text[:text_limit]}"
    return type(exc).__name__


class UnexpectedCloseSignal:
    """Shared process-level trigger for an unexpected NATS client close.

    Records the trigger once, logs a structured event, invokes the caller's
    graceful stop callback, and optionally arms a daemon watchdog timer that
    forces ``os._exit(1)`` if cleanup hangs on the dead connection past the
    grace window. Call ``cancel_deadline()`` once normal cleanup finishes.
    """

    def __init__(
        self,
        *,
        force_exit_after_seconds: Optional[float] = None,
        force_exit_fn: Callable[[int], Any] = os._exit,
    ) -> None:
        self.triggered = False
        self.error: Optional[BaseException] = None
        self._force_exit_after_seconds = force_exit_after_seconds
        self._force_exit_fn = force_exit_fn
        self._lock = threading.Lock()
        self._timer: Optional[threading.Timer] = None

    def make_handler(
        self,
        logger: logging.Logger,
        *,
        event: str,
        stop: Callable[[], Any],
        extra_fields: Optional[dict[str, Any]] = None,
        forced_exit_event: Optional[str] = None,
    ) -> UnexpectedCloseHandler:
        """Build an at-most-once unexpected-close callback for one process entry point."""

        suffix = ""
        if extra_fields:
            suffix = " " + " ".join(f"{key}={value}" for key, value in extra_fields.items())
        force_event = forced_exit_event or f"{event}_exit_forced"

        def _on_unexpected_close(exc: Optional[BaseException]) -> None:
            with self._lock:
                if self.triggered:
                    return
                self.triggered = True
                self.error = exc
            logger.error(
                "The NATS connection closed unexpectedly; stopping so the supervisor can restart "
                "this process. event=%s error=%s%s",
                event,
                format_error_summary(exc),
                suffix,
            )
            self._arm_deadline(logger, force_event, suffix)
            try:
                stop()
            except Exception:
                logger.exception(
                    "Unexpected-close stop callback failed. event=%s_stop_failed%s",
                    event,
                    suffix,
                )

        return _on_unexpected_close

    def _arm_deadline(self, logger: logging.Logger, force_event: str, suffix: str) -> None:
        grace = self._force_exit_after_seconds
        if grace is None or grace <= 0:
            return

        def _force_exit() -> None:
            logger.error(
                "Cleanup did not finish within %.1fs after the NATS connection closed; "
                "forcing non-zero exit so the supervisor can restart this process. "
                "event=%s grace_seconds=%.1f%s",
                grace,
                force_event,
                grace,
                suffix,
            )
            self._force_exit_fn(1)

        timer = threading.Timer(grace, _force_exit)
        timer.daemon = True
        with self._lock:
            self._timer = timer
        timer.start()

    def cancel_deadline(self) -> None:
        """Disarm the forced-exit watchdog once graceful cleanup has finished."""

        with self._lock:
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()
