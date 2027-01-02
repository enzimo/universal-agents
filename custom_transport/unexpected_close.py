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
    """Shared trigger for an unexpected NATS client close, one per process or spawned worker.

    Records the trigger once, logs a structured event, invokes the caller's
    graceful stop callback, and optionally arms a daemon watchdog timer that
    calls ``force_exit_fn(1)`` (``os._exit`` by default) if cleanup hangs on
    the dead connection past the grace window. Process entry points call
    ``exit_if_triggered()`` after cleanup; a spawned worker thread passes a
    ``force_exit_fn`` that cancels its own run and calls ``cancel_deadline()``.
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
        self._deadline_cancelled = False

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

        force_event = forced_exit_event or f"{event}_exit_forced"
        field_items = tuple(extra_fields.items()) if extra_fields else ()

        def _format_suffix() -> str:
            if not field_items:
                return ""
            parts: list[str] = []
            for key, value in field_items:
                resolved = value() if callable(value) else value
                parts.append(f"{key}={resolved}")
            return " " + " ".join(parts)

        def _on_unexpected_close(exc: Optional[BaseException]) -> None:
            with self._lock:
                if self.triggered:
                    return
                self.triggered = True
                self.error = exc
            suffix = _format_suffix()
            logger.error(
                "The NATS connection closed unexpectedly and will not reconnect; stopping. "
                "event=%s error=%s%s",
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
            with self._lock:
                if self._deadline_cancelled:
                    return
            logger.error(
                "Cleanup did not finish within %.1fs after the NATS connection closed; "
                "forcing the stop. event=%s grace_seconds=%.1f%s",
                grace,
                force_event,
                grace,
                suffix,
            )
            self._force_exit_fn(1)

        timer = threading.Timer(grace, _force_exit)
        timer.daemon = True
        with self._lock:
            if self._deadline_cancelled:
                return
            self._timer = timer
        timer.start()

    def exit_if_triggered(self) -> None:
        """After the entry point's cleanup: exit non-zero if the connection closed unexpectedly.

        Raises ``SystemExit(1)`` so ``finally`` blocks still run and the
        supervisor (``docker/launch_headless.py``) restarts the process. The
        forced-exit watchdog stays armed on purpose: it also covers a hang
        after this point, such as interpreter shutdown joining a stuck thread,
        and its outcome (exit code 1) is the same.
        """

        if self.triggered:
            raise SystemExit(1)

    def cancel_deadline(self) -> None:
        """Disarm the watchdog once cleanup finished, where its action must not outlive it.

        Process entry points leave it armed (``exit_if_triggered``). A spawned
        worker thread's watchdog cancels the worker's run on its event loop
        instead of exiting the process, so the thread disarms it once that
        loop has finished (``custom_agents.strands_team``).
        """

        with self._lock:
            self._deadline_cancelled = True
            timer = self._timer
            self._timer = None
        if timer is not None:
            timer.cancel()
