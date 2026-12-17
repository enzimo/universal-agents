"""Non-blocking HTTP client for curated TaskActivityEvent and rich telemetry submission (C12, C91)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
from collections import deque
from dataclasses import dataclass
from time import monotonic
from typing import Any, Deque, Mapping, Optional

import aiohttp

from custom_agents.otel_runtime import current_trace_context
from custom_messages.contracts.activity_v1 import TaskActivityEvent
from env_secrets import get_env_with_file_fallback

logger = logging.getLogger(__name__)

# Keep serialized JSON batches comfortably under the collector's 1 MiB HTTP body limit
# even when debug_preview_enabled=true (4 KB previews) and batch_max_events is large.
DEFAULT_MAX_TELEMETRY_BATCH_BYTES = 768 * 1024
DEFAULT_CLOSE_FLUSH_TIMEOUT_SECONDS = 2.0
_RETRYABLE_HTTP_STATUSES = frozenset({408, 429})


class _CollectorHttpError(RuntimeError):
    """HTTP error returned by the collector, distinguishing retryable vs permanent failures (F14)."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.retryable = status in _RETRYABLE_HTTP_STATUSES or status >= 500


@dataclass(frozen=True)
class ActivityCollectorClientSettings:
    base_url: Optional[str]
    connect_timeout_seconds: float = 1.0
    request_timeout_seconds: float = 2.0
    batch_max_events: int = 25
    flush_interval_seconds: float = 1.0
    max_buffered_events: int = 500
    max_buffered_telemetry: int = 500
    max_batch_bytes: int = DEFAULT_MAX_TELEMETRY_BATCH_BYTES
    drop_when_unavailable: bool = True
    ingest_token_env_var: str = "ACTIVITY_COLLECTOR_INGEST_TOKEN"
    warning_interval_seconds: float = 30.0
    close_flush_timeout_seconds: float = DEFAULT_CLOSE_FLUSH_TIMEOUT_SECONDS

    @property
    def enabled(self) -> bool:
        return bool(str(self.base_url or "").strip())


class ActivityCollectorClient:
    """Best-effort async batching client with isolated activity vs telemetry buffers and flush tasks (C12, C91).

    ``_buffer`` holds live ``TaskActivityEvent`` progress/Inbox events on its own ``_flush_task``.
    ``_turn_buffer`` and ``_action_buffer`` hold rich telemetry records on an independent
    ``_telemetry_flush_task`` so slow telemetry requests never delay live activity batches.
    """

    def __init__(
        self,
        settings: ActivityCollectorClientSettings,
        *,
        logger: logging.Logger,
    ) -> None:
        self.settings = settings
        self._logger = logger
        self._buffer: Deque[TaskActivityEvent] = deque()
        self._turn_buffer: Deque[dict[str, Any]] = deque()
        self._action_buffer: Deque[dict[str, Any]] = deque()
        self._sequence = 0
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread_id: Optional[int] = None
        self._session: Optional[aiohttp.ClientSession] = None
        self._ingest_token: Optional[str] = None
        self._flush_task: Optional[asyncio.Task] = None
        self._telemetry_flush_task: Optional[asyncio.Task] = None
        self._periodic_task: Optional[asyncio.Task] = None
        self._last_warning_at: Optional[float] = None
        self._dropped_events = 0
        self._dropped_telemetry = 0
        self._closed = False

    @property
    def enabled(self) -> bool:
        return self.settings.enabled

    def next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    async def start(self) -> None:
        if not self.enabled or self._closed:
            return
        if self._loop is not None:
            return
        self._ingest_token = self._resolve_ingest_token()
        if not self._ingest_token:
            self._log_warning(
                "Activity collector submission is enabled, but the configured ingest token "
                f"env var {self.settings.ingest_token_env_var!r} is not set; disabling submissions."
            )
            return
        self._loop = asyncio.get_running_loop()
        self._loop_thread_id = threading.get_ident()
        timeout = aiohttp.ClientTimeout(
            total=self.settings.request_timeout_seconds,
            connect=self.settings.connect_timeout_seconds,
        )
        self._session = aiohttp.ClientSession(timeout=timeout)
        self._periodic_task = asyncio.create_task(
            self._periodic_flush_loop(),
            name="activity_collector_periodic_flush",
        )

    async def close(self) -> None:
        # F13: Yield one loop turn before closing so any foreign-thread call_soon_threadsafe
        # callbacks queued right before close() enqueue into the buffers before drain.
        if not self._closed:
            await asyncio.sleep(0)
        self._closed = True
        current_task = asyncio.current_task()
        try:
            if self._periodic_task is not None:
                self._periodic_task.cancel()
                try:
                    await self._periodic_task
                except asyncio.CancelledError:
                    if current_task is not None and current_task.cancelling():
                        raise
            self._periodic_task = None
            # Drain any pending buffered records before closing the HTTP session (C91, C93).
            if self._session is not None and self._ingest_token:
                flush_timeout = max(0.1, float(self.settings.close_flush_timeout_seconds))
                try:
                    await asyncio.wait_for(self.flush_now(), timeout=flush_timeout)
                except asyncio.CancelledError:
                    if current_task is not None and current_task.cancelling():
                        raise
                except (asyncio.TimeoutError, Exception) as exc:
                    logger.debug("Activity collector flush on close timed out or failed: %s", exc)
            for task in (self._flush_task, self._telemetry_flush_task):
                if task is not None and not task.done():
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        if current_task is not None and current_task.cancelling():
                            raise
                    except Exception as exc:
                        logger.debug("Activity collector flush task failed during close: %s", exc)
            self._flush_task = None
            self._telemetry_flush_task = None
        finally:
            self._flush_task = None
            self._telemetry_flush_task = None
            if self._session is not None:
                await self._session.close()
                self._session = None
            self._ingest_token = None

    def emit(self, event: TaskActivityEvent) -> None:
        if not self.enabled or self._closed:
            return
        trace_id, span_id = current_trace_context()
        if not event.trace_id:
            event.trace_id = trace_id
        if not event.span_id:
            event.span_id = span_id
        if self._loop is None:
            return
        # F13: Enqueue synchronously when already on the loop thread so emit() followed
        # immediately by await close() on the same turn never drops the record.
        if threading.get_ident() == self._loop_thread_id:
            self._enqueue_event(event)
        else:
            self._loop.call_soon_threadsafe(self._enqueue_event, event)

    def emit_turn(self, turn: Mapping[str, Any]) -> None:
        """Enqueue a per-turn telemetry record into the separate turn buffer (C12, F13)."""

        if not self.enabled or self._closed:
            return
        record = dict(turn)
        trace_id, span_id = current_trace_context()
        if not record.get("trace_id") and trace_id:
            record["trace_id"] = trace_id
        if not record.get("span_id") and span_id:
            record["span_id"] = span_id
        if self._loop is None:
            return
        if threading.get_ident() == self._loop_thread_id:
            self._enqueue_telemetry(self._turn_buffer, record)
        else:
            self._loop.call_soon_threadsafe(self._enqueue_telemetry, self._turn_buffer, record)

    def emit_action(self, action: Mapping[str, Any]) -> None:
        """Enqueue a correlated tool-action telemetry record into the separate action buffer (C12, F13)."""

        if not self.enabled or self._closed:
            return
        record = dict(action)
        trace_id, span_id = current_trace_context()
        if not record.get("trace_id") and trace_id:
            record["trace_id"] = trace_id
        if not record.get("span_id") and span_id:
            record["span_id"] = span_id
        if self._loop is None:
            return
        if threading.get_ident() == self._loop_thread_id:
            self._enqueue_telemetry(self._action_buffer, record)
        else:
            self._loop.call_soon_threadsafe(self._enqueue_telemetry, self._action_buffer, record)

    def _enqueue_event(self, event: TaskActivityEvent) -> None:
        if self._closed:
            return
        if len(self._buffer) >= self.settings.max_buffered_events:
            self._dropped_events += 1
            self._log_warning(
                "Dropping activity event because the collector buffer is full "
                f"(max_buffered_events={self.settings.max_buffered_events}, dropped={self._dropped_events})."
            )
            return
        self._buffer.append(event)
        if len(self._buffer) >= self.settings.batch_max_events:
            self._schedule_activity_flush()

    def _enqueue_telemetry(
        self, target: Deque[dict[str, Any]], record: dict[str, Any]
    ) -> None:
        if self._closed:
            return
        cap = max(1, int(self.settings.max_buffered_telemetry))
        if len(target) >= cap:
            target.popleft()
            self._dropped_telemetry += 1
            self._log_warning(
                "Evicting oldest telemetry record because the telemetry buffer is full "
                f"(max_buffered_telemetry={cap}, dropped={self._dropped_telemetry})."
            )
        target.append(record)
        if len(target) >= self.settings.batch_max_events:
            self._schedule_telemetry_flush()

    def _schedule_activity_flush(self) -> None:
        if self._flush_task is not None and not self._flush_task.done():
            return
        self._flush_task = asyncio.create_task(
            self._flush_activity_batch(), name="activity_collector_activity_flush"
        )

    def _schedule_telemetry_flush(self) -> None:
        if self._telemetry_flush_task is not None and not self._telemetry_flush_task.done():
            return
        self._telemetry_flush_task = asyncio.create_task(
            self._flush_telemetry_once(), name="activity_collector_telemetry_flush"
        )

    async def flush_now(self) -> None:
        """Drain currently buffered activity, turn, and action batches to the collector."""

        for task in (self._flush_task, self._telemetry_flush_task):
            if task is not None and not task.done():
                await task
        while self._buffer or self._turn_buffer or self._action_buffer:
            before = (len(self._buffer), len(self._turn_buffer), len(self._action_buffer))
            await self._flush_once()
            after = (len(self._buffer), len(self._turn_buffer), len(self._action_buffer))
            if after == before:
                break

    async def _periodic_flush_loop(self) -> None:
        while not self._closed:
            await asyncio.sleep(self.settings.flush_interval_seconds)
            if self._buffer:
                self._schedule_activity_flush()
            if self._turn_buffer or self._action_buffer:
                self._schedule_telemetry_flush()

    def _pop_byte_bounded_batch(
        self,
        source: Deque[dict[str, Any]],
        *,
        max_items: int,
        max_bytes: int,
    ) -> list[dict[str, Any]]:
        """Pop up to ``max_items`` records while keeping serialized JSON within ``max_bytes``."""

        batch: list[dict[str, Any]] = []
        running_bytes = 32  # outer wrapper overhead
        while source and len(batch) < max_items:
            candidate = source[0]
            try:
                encoded_len = len(json.dumps(candidate, separators=(",", ":")).encode("utf-8")) + 2
            except Exception:  # noqa: BLE001
                source.popleft()
                self._dropped_telemetry += 1
                continue
            if not batch and running_bytes + encoded_len > max_bytes:
                # F14: Drop a single oversized record that can never fit within the collector's
                # request body limit instead of trapping the queue in an infinite 413 retry loop.
                source.popleft()
                self._dropped_telemetry += 1
                self._log_warning(
                    f"Dropping oversized telemetry record ({encoded_len} bytes > max_batch_bytes={max_bytes})."
                )
                continue
            if batch and running_bytes + encoded_len > max_bytes:
                break
            source.popleft()
            batch.append(candidate)
            running_bytes += encoded_len
            if running_bytes >= max_bytes:
                break
        return batch

    async def _flush_once(self) -> None:
        if self._session is None or not self._ingest_token:
            return
        # Always prioritize live TaskActivityEvent batches ahead of telemetry turns/actions (C12).
        if self._buffer:
            await self._flush_activity_batch()
        if self._turn_buffer or self._action_buffer:
            await self._flush_telemetry_once()

    async def _flush_telemetry_once(self) -> None:
        if self._session is None or not self._ingest_token:
            return
        if self._turn_buffer:
            await self._flush_telemetry_batch(
                self._turn_buffer,
                path="/api/telemetry/turns/batch",
                key="turns",
                label="turn",
            )
        if self._action_buffer:
            await self._flush_telemetry_batch(
                self._action_buffer,
                path="/api/telemetry/actions/batch",
                key="actions",
                label="action",
            )

    async def _flush_activity_batch(self) -> None:
        if self._session is None or not self._buffer or not self._ingest_token:
            return
        batch: list[TaskActivityEvent] = []
        while self._buffer and len(batch) < self.settings.batch_max_events:
            batch.append(self._buffer.popleft())
        if not batch:
            return
        payload = [event.model_dump(mode="json") for event in batch]
        try:
            async with self._session.post(
                f"{self.settings.base_url}/api/activity/batch",
                json={"events": payload},
                headers={"Authorization": f"Bearer {self._ingest_token}"},
            ) as response:
                if response.status >= 300:
                    raise _CollectorHttpError(
                        response.status, f"collector returned HTTP {response.status}"
                    )
        except Exception as exc:
            retryable = not isinstance(exc, _CollectorHttpError) or exc.retryable
            if not retryable and len(batch) > 1:
                # C129(1): A single invalid event causes /api/activity/batch to return 400 for the
                # whole batch; isolate by re-sending each event individually once so valid live
                # progress events are preserved.
                await self._flush_activity_individually(batch)
                return
            if not self.settings.drop_when_unavailable and retryable:
                while batch and len(self._buffer) < self.settings.max_buffered_events:
                    self._buffer.appendleft(batch.pop())
                if batch:
                    self._dropped_events += len(batch)
                self._log_warning(
                    "Activity collector submission failed; re-queued buffered events where possible "
                    f"and dropped {len(batch)} overflow event(s): {exc}"
                )
                return
            self._dropped_events += len(batch)
            self._log_warning(
                f"Activity collector submission failed; dropped {len(batch)} event(s): {exc}"
            )

    async def _flush_activity_individually(self, batch: list[TaskActivityEvent]) -> None:
        if self._session is None or not self._ingest_token:
            return
        dropped = 0
        for event in batch:
            try:
                async with self._session.post(
                    f"{self.settings.base_url}/api/activity/events",
                    json=event.model_dump(mode="json"),
                    headers={"Authorization": f"Bearer {self._ingest_token}"},
                ) as response:
                    if response.status >= 300:
                        raise _CollectorHttpError(
                            response.status, f"collector returned HTTP {response.status}"
                        )
            except Exception as exc:
                retryable = not isinstance(exc, _CollectorHttpError) or exc.retryable
                if (
                    not self.settings.drop_when_unavailable
                    and retryable
                    and len(self._buffer) < self.settings.max_buffered_events
                ):
                    self._buffer.append(event)
                else:
                    dropped += 1
        if dropped:
            self._dropped_events += dropped
            self._log_warning(
                f"Activity batch had permanent 4xx rejection; isolated and dropped {dropped} "
                f"invalid event(s) out of {len(batch)}."
            )

    async def _flush_telemetry_batch(
        self,
        source: Deque[dict[str, Any]],
        *,
        path: str,
        key: str,
        label: str,
    ) -> None:
        if self._session is None or not source or not self._ingest_token:
            return
        batch = self._pop_byte_bounded_batch(
            source,
            max_items=self.settings.batch_max_events,
            max_bytes=max(4096, int(self.settings.max_batch_bytes)),
        )
        if not batch:
            return
        try:
            async with self._session.post(
                f"{self.settings.base_url}{path}",
                json={key: batch},
                headers={"Authorization": f"Bearer {self._ingest_token}"},
            ) as response:
                if response.status >= 300:
                    raise _CollectorHttpError(
                        response.status, f"collector returned HTTP {response.status}"
                    )
                with contextlib.suppress(Exception):
                    body = await response.json()
                    rejected = body.get("rejected") if isinstance(body, Mapping) else None
                    if isinstance(rejected, list) and rejected:
                        self._log_warning(
                            f"Telemetry collector accepted {body.get('accepted', 0)} {label}(s) and "
                            f"rejected {len(rejected)} invalid record(s)."
                        )
        except Exception as exc:
            retryable = not isinstance(exc, _CollectorHttpError) or exc.retryable
            if not self.settings.drop_when_unavailable and retryable:
                cap = max(1, int(self.settings.max_buffered_telemetry))
                while batch and len(source) < cap:
                    source.appendleft(batch.pop())
                if batch:
                    self._dropped_telemetry += len(batch)
                self._log_warning(
                    f"Telemetry {label} submission failed; re-queued where possible and dropped "
                    f"{len(batch)} overflow record(s): {exc}"
                )
                return
            self._dropped_telemetry += len(batch)
            self._log_warning(
                f"Telemetry {label} submission failed; dropped {len(batch)} record(s): {exc}"
            )

    def _log_warning(self, message: str) -> None:
        now = monotonic()
        if (
            self._last_warning_at is not None
            and now - self._last_warning_at < self.settings.warning_interval_seconds
        ):
            return
        self._last_warning_at = now
        self._logger.warning(message)

    def _resolve_ingest_token(self) -> Optional[str]:
        env_var = str(self.settings.ingest_token_env_var or "").strip() or "ACTIVITY_COLLECTOR_INGEST_TOKEN"
        return get_env_with_file_fallback(env_var)
