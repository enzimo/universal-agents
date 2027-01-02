"""Broker-native MCP SDK client; no agent SDK is loaded in this runtime."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from contextlib import AsyncExitStack
from datetime import timedelta
import logging
import math
from typing import Any

from mcp import ClientSession, types

from mcp_control import sdk_compat
from mcp_control.transports import build_mcp_transport

LOGGER = logging.getLogger(__name__)

# Grace window for normal session/transport teardown (covers stdio's EOF + SIGTERM->SIGKILL
# escalation without prematurely forcing task cancellation).
DEFAULT_SESSION_CLOSE_TIMEOUT_SECONDS = 5.0
# Extra window after cancelling a wedged session task before abandoning it.
DEFAULT_SESSION_CANCEL_TIMEOUT_SECONDS = 2.0

# JSON-RPC / MCP error codes that always indicate a broken, timed-out, or
# corrupted transport/session rather than an application-level tool error.
_ALWAYS_FATAL_MCP_ERROR_CODES = frozenset(
    {
        types.CONNECTION_CLOSED,
        types.REQUEST_TIMEOUT,
        types.PARSE_ERROR,
    }
)

# Transport-synthesized messages emitted by mcp.client.streamable_http when
# non-JSON HTTP errors, terminated sessions, or HTTP framing violations occur.
_STREAMABLE_HTTP_NON_JSON_ERROR_MESSAGE = "Server returned an error response"
_STREAMABLE_HTTP_SESSION_TERMINATED_MESSAGE = "Session terminated"
_STREAMABLE_HTTP_UNEXPECTED_202_MESSAGE = "server answered a request with 202 Accepted"
_STREAMABLE_HTTP_UNEXPECTED_CONTENT_TYPE_PREFIX = "Unexpected content type:"
_STREAMABLE_HTTP_UNFOLLOWED_REDIRECT_PREFIX = "Redirect to "


def _non_negative_timeout(value: Any, *, field_name: str, default: float) -> float:
    raw = default if value is None else value
    try:
        seconds = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"MCP `{field_name}` must be a non-negative number.") from exc
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError(f"MCP `{field_name}` must be a non-negative number.")
    return seconds


def _is_session_fatal_mcp_error(exc: sdk_compat.MCPError) -> bool:
    """Return True when an MCPError means the transport/session can no longer be trusted.

    Application-level JSON-RPC errors (e.g. ``INVALID_PARAMS``, ``METHOD_NOT_FOUND``,
    ``URL_ELICITATION_REQUIRED``, custom server errors) leave the underlying MCP
    session healthy and must not tear down concurrent calls on the same server.
    """

    error = getattr(exc, "error", None)
    code = getattr(error, "code", None)
    if code is None or code in _ALWAYS_FATAL_MCP_ERROR_CODES:
        return True
    message = str(getattr(error, "message", "") or "")
    data = getattr(error, "data", None)
    if (
        code == types.INTERNAL_ERROR
        and data is None
        and message == _STREAMABLE_HTTP_NON_JSON_ERROR_MESSAGE
    ):
        return True
    if code == types.INVALID_REQUEST and data is None and (
        message == _STREAMABLE_HTTP_SESSION_TERMINATED_MESSAGE
        or message == _STREAMABLE_HTTP_UNEXPECTED_202_MESSAGE
        or message.startswith(_STREAMABLE_HTTP_UNEXPECTED_CONTENT_TYPE_PREFIX)
        or message.startswith(_STREAMABLE_HTTP_UNFOLLOWED_REDIRECT_PREFIX)
    ):
        return True
    return False


def _should_discard_session(owner: _SessionOwner, exc: BaseException) -> bool:
    """Decide whether a failed/cancelled operation should tear down the shared session."""

    if not owner.is_alive():
        return True
    if isinstance(exc, asyncio.CancelledError):
        return False
    if isinstance(exc, sdk_compat.MCPError):
        return _is_session_fatal_mcp_error(exc)
    return True


class _SessionOwner:
    """Enter and exit SDK task groups in one task, independent of HTTP callers."""

    def __init__(
        self,
        config: Mapping[str, Any],
        timeout: timedelta,
        *,
        close_timeout_seconds: float = DEFAULT_SESSION_CLOSE_TIMEOUT_SECONDS,
        cancel_timeout_seconds: float = DEFAULT_SESSION_CANCEL_TIMEOUT_SECONDS,
    ) -> None:
        self.ready: asyncio.Future[ClientSession] = (
            asyncio.get_running_loop().create_future()
        )
        self._stop = asyncio.Event()
        self._close_timeout_seconds = _non_negative_timeout(
            close_timeout_seconds,
            field_name="session_close_timeout_seconds",
            default=DEFAULT_SESSION_CLOSE_TIMEOUT_SECONDS,
        )
        self._cancel_timeout_seconds = _non_negative_timeout(
            cancel_timeout_seconds,
            field_name="session_cancel_timeout_seconds",
            default=DEFAULT_SESSION_CANCEL_TIMEOUT_SECONDS,
        )
        self._close_task: asyncio.Task[None] | None = None
        self._close_timed_out = False
        self.task = asyncio.create_task(
            self._run(config, timeout), name="broker-mcp-session"
        )
        self.task.add_done_callback(self._finished)
        # A caller can be cancelled before consuming a failed initialization.
        self.ready.add_done_callback(
            lambda future: None if future.cancelled() else future.exception()
        )

    @property
    def close_timed_out(self) -> bool:
        return self._close_timed_out

    def is_alive(self) -> bool:
        """Return whether the owner task and underlying session dispatcher are still live."""

        if self.task.done() or self._stop.is_set():
            return False
        if self.ready.done():
            if self.ready.cancelled() or self.ready.exception() is not None:
                return False
            session = self.ready.result()
            dispatcher = getattr(session, "_dispatcher", None)
            if dispatcher is not None and bool(getattr(dispatcher, "_closed", False)):
                return False
        return True

    async def _run(self, config: Mapping[str, Any], timeout: timedelta) -> None:
        try:
            async with AsyncExitStack() as stack:
                transport = build_mcp_transport(config)
                streams = await stack.enter_async_context(transport())
                session = await stack.enter_async_context(
                    ClientSession(
                        streams[0],
                        streams[1],
                        read_timeout_seconds=sdk_compat.read_timeout(timeout),
                    )
                )
                await sdk_compat.negotiate(session)
                self.ready.set_result(session)
                await self._stop.wait()
        except BaseException as exc:
            if not self.ready.done():
                self.ready.set_exception(exc)
            raise

    def _finished(self, task: asyncio.Task[None]) -> None:
        if not self.ready.done():
            self.ready.cancel()
        if not task.cancelled() and (error := task.exception()) is not None:
            LOGGER.warning(
                "MCP session owner failed. event=mcp_session_owner_failed error_type=%s",
                type(error).__name__,
                exc_info=(type(error), error, error.__traceback__),
            )

    async def _close_bounded(self) -> None:
        if self.task.done():
            return
        if not self._stop.is_set():
            self._stop.set()
            # Initialization can still be waiting for an unresponsive peer.
            # Once initialized, let the owning task unwind its contexts normally.
            if not self.ready.done():
                self.task.cancel()

        done, _ = await asyncio.wait(
            {self.task}, timeout=self._close_timeout_seconds
        )
        if self.task in done:
            return

        LOGGER.warning(
            "MCP session close timed out waiting for graceful exit; cancelling session task. "
            "event=mcp_session_close_timed_out phase=grace close_timeout_seconds=%s cancel_timeout_seconds=%s",
            self._close_timeout_seconds,
            self._cancel_timeout_seconds,
        )
        self.task.cancel()
        done, _ = await asyncio.wait(
            {self.task}, timeout=self._cancel_timeout_seconds
        )
        if self.task in done:
            return

        self._close_timed_out = True
        LOGGER.warning(
            "MCP session close timed out after cancellation; abandoning unresponsive session task. "
            "event=mcp_session_close_timed_out phase=cancel close_timeout_seconds=%s cancel_timeout_seconds=%s",
            self._close_timeout_seconds,
            self._cancel_timeout_seconds,
        )

    async def close(self) -> None:
        if self.task.done():
            return
        if self._close_task is None:
            self._close_task = asyncio.create_task(
                self._close_bounded(), name="broker-mcp-session-close"
            )
        # Shield the bounded teardown from cancellation of a request awaiting cleanup.
        # Owner failures are logged in _finished, never substituted for an invocation error.
        await asyncio.shield(self._close_task)


class BrokerMCPClient:
    """Own one MCP session on the broker event loop."""

    def __init__(
        self,
        server_config: Mapping[str, Any],
        *,
        close_timeout_seconds: float | None = None,
        cancel_timeout_seconds: float | None = None,
    ) -> None:
        self._server_config = dict(server_config)
        self._owner: _SessionOwner | None = None
        self._owners: set[_SessionOwner] = set()
        self._cleanup_tasks: set[asyncio.Task[None]] = set()
        self._operation_timeout = timedelta(
            seconds=float(self._server_config.get("tool_timeout_seconds", 300))
        )
        self._close_timeout_seconds = _non_negative_timeout(
            (
                close_timeout_seconds
                if close_timeout_seconds is not None
                else self._server_config.get("session_close_timeout_seconds")
            ),
            field_name="session_close_timeout_seconds",
            default=DEFAULT_SESSION_CLOSE_TIMEOUT_SECONDS,
        )
        self._cancel_timeout_seconds = _non_negative_timeout(
            (
                cancel_timeout_seconds
                if cancel_timeout_seconds is not None
                else self._server_config.get("session_cancel_timeout_seconds")
            ),
            field_name="session_cancel_timeout_seconds",
            default=DEFAULT_SESSION_CANCEL_TIMEOUT_SECONDS,
        )

    def _schedule_owner_close(self, owner: _SessionOwner) -> None:
        task = asyncio.create_task(
            self._discard(owner),
            name="broker-mcp-session-discard",
        )
        self._cleanup_tasks.add(task)
        task.add_done_callback(self._cleanup_tasks.discard)

    async def _require_session(self) -> tuple[_SessionOwner, ClientSession]:
        # No await between checking and publishing the owner: concurrent HTTP
        # requests on this event loop share the same initialization future.
        stale_owner: _SessionOwner | None = None
        if self._owner is None or not self._owner.is_alive():
            if self._owner is not None and not self._owner.task.done():
                stale_owner = self._owner
            self._owner = _SessionOwner(
                self._server_config,
                self._operation_timeout,
                close_timeout_seconds=self._close_timeout_seconds,
                cancel_timeout_seconds=self._cancel_timeout_seconds,
            )
            self._owners.add(self._owner)
            owner = self._owner
            owner.task.add_done_callback(lambda _task: self._owners.discard(owner))
        owner = self._owner
        if stale_owner is not None:
            self._schedule_owner_close(stale_owner)
        try:
            return owner, await asyncio.shield(owner.ready)
        except asyncio.CancelledError:
            # Preserve an already-initialized healthy session if a caller is
            # cancelled before using it; cancel/discard a pending init attempt.
            if not owner.ready.done() or not owner.is_alive():
                await self._discard(owner)
            raise
        except BaseException:
            await self._discard(owner)
            raise

    async def _discard(self, owner: _SessionOwner) -> None:
        # A late failure from an old connection must not close its replacement.
        if self._owner is owner:
            self._owner = None
        try:
            await owner.close()
        finally:
            if owner.task.done() or owner.close_timed_out:
                self._owners.discard(owner)

    async def list_tools(self) -> tuple[types.Tool, ...]:
        owner, session = await self._require_session()
        tools: list[types.Tool] = []
        cursor: str | None = None
        try:
            while True:
                response = await session.list_tools(
                    params=sdk_compat.pagination_params(cursor)
                )
                tools.extend(response.tools)
                cursor = sdk_compat.next_cursor(response)
                if not cursor:
                    return tuple(tools)
        except BaseException as exc:
            if _should_discard_session(owner, exc):
                await self._discard(owner)
            raise

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any],
    ) -> types.CallToolResult:
        owner, session = await self._require_session()
        try:
            return await session.call_tool(
                name,
                dict(arguments),
                read_timeout_seconds=sdk_compat.read_timeout(self._operation_timeout),
            )
        except BaseException as exc:
            # Keep a healthy shared session alive across application-level JSON-RPC
            # errors and per-call cancellations; discard only on real transport,
            # timeout, or session failures. Failed invocations are never retried
            # because an MCP operation may have side effects.
            if _should_discard_session(owner, exc):
                await self._discard(owner)
            raise

    async def close(self) -> None:
        self._owner = None
        # Include owners already closing after a failed request.
        owners = tuple(self._owners)
        await asyncio.gather(*(owner.close() for owner in owners))
        for owner in owners:
            if owner.task.done() or owner.close_timed_out:
                self._owners.discard(owner)
        cleanup_tasks = tuple(self._cleanup_tasks)
        if cleanup_tasks:
            await asyncio.gather(*cleanup_tasks, return_exceptions=True)
