"""Exercise the broker with the real MCP/AnyIO session and a controlled Streamable HTTP peer."""

import asyncio
from contextlib import asynccontextmanager
import json
import logging
import time

import anyio
import httpx2
from mcp import types
from mcp.shared.message import SessionMessage
from mcp_control.sdk_compat import MCPError, is_error
import pytest

from mcp_control import sdk_compat, transports
from secure_tool_broker import mcp_client
from secure_tool_broker.mcp_client import BrokerMCPClient, _is_session_fatal_mcp_error
from tests.test_strands_mcp import _MockMcpStreamableHttpService


def client_for(monkeypatch, service, *, tool_timeout_seconds: float = 1, **client_kwargs):
    monkeypatch.setattr(
        "secure_tool_broker.mcp_client.build_mcp_transport",
        lambda _config: (
            lambda: transports._streamable_http_transport(
                "https://crawl.example.test/mcp",
                headers=None,
                timeout=5,
                sse_read_timeout=30,
                terminate_on_close=True,
                httpx_client_factory=service.client_factory,
            )
        ),
    )
    return BrokerMCPClient(
        {"tool_timeout_seconds": tool_timeout_seconds},
        **client_kwargs,
    )


@pytest.mark.asyncio
async def test_discovery_then_504_in_another_request_closes_and_reconnects(monkeypatch):
    service = _MockMcpStreamableHttpService(fail_first_tool_call=True)
    client = client_for(monkeypatch, service)
    try:
        tools = await asyncio.create_task(client.list_tools())
        assert tools[0].name == "screenshot"
        with pytest.raises((MCPError, httpx2.HTTPStatusError)):
            await asyncio.create_task(client.call_tool("screenshot", {}))
        assert service.tool_call_count == 1, "Never replay a failed side effect"
        result = await asyncio.create_task(client.call_tool("screenshot", {}))
        assert is_error(result) is False
        assert service.session_count == 2
        assert service.tool_call_count == 2
    finally:
        await client.close()


class _WaitingService(_MockMcpStreamableHttpService):
    def __init__(self, method):
        super().__init__()
        self.method = method
        self.waiting = asyncio.Event()

    async def __call__(self, request):
        if (
            request.method == "POST"
            and json.loads(request.content).get("method") == self.method
        ):
            if self.method == "initialize":
                self.session_count += 1
            self.waiting.set()
            await asyncio.Event().wait()
        return await super().__call__(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["initialize", "tools/call"])
async def test_cancelled_request_closes_session_in_its_owner_task(monkeypatch, method):
    service = _WaitingService(method)
    client = client_for(monkeypatch, service)
    task = asyncio.create_task(client.call_tool("screenshot", {}))
    await asyncio.wait_for(service.waiting.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await client.close()
    assert not client._owners
    # A subsequent explicit call may reconnect; the cancelled call is not replayed.
    service.method = "never"
    try:
        assert not is_error(await client.call_tool("screenshot", {}))
        assert service.session_count == 2
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_failed_initialization_does_not_poison_the_next_request(monkeypatch):
    service = _MockMcpStreamableHttpService()
    unauthorized = True

    async def respond(request):
        if unauthorized:
            return httpx2.Response(401, request=request)
        return await service(request)

    monkeypatch.setattr(
        service,
        "client_factory",
        lambda **kwargs: httpx2.AsyncClient(
            transport=httpx2.MockTransport(respond),
            **kwargs,
        ),
    )
    client = client_for(monkeypatch, service)
    try:
        with pytest.raises((ExceptionGroup, MCPError, httpx2.HTTPStatusError)) as caught:
            await asyncio.create_task(client.list_tools())
        assert "different task" not in str(caught.value)
        assert not client._owners
        unauthorized = False
        assert (await client.list_tools())[0].name == "screenshot"
    finally:
        await client.close()


@pytest.mark.parametrize(
    ("code", "message", "expected_fatal"),
    [
        (types.CONNECTION_CLOSED, "Connection closed", True),
        (types.REQUEST_TIMEOUT, "Request 'tools/call' timed out", True),
        (types.PARSE_ERROR, "Failed to parse JSON response", True),
        (types.INTERNAL_ERROR, "Server returned an error response", True),
        (types.INVALID_REQUEST, "Session terminated", True),
        (types.INVALID_REQUEST, "server answered a request with 202 Accepted", True),
        (types.INVALID_REQUEST, "Unexpected content type: text/html", True),
        (types.INVALID_REQUEST, "Redirect to http://example.test not followed", True),
        (types.INVALID_PARAMS, "Invalid params", False),
        (types.METHOD_NOT_FOUND, "Unknown tool", False),
        (types.URL_ELICITATION_REQUIRED, "Elicitation required", False),
        (types.INVALID_REQUEST, "Missing required filter field", False),
        (types.INTERNAL_ERROR, "Tool handler raised ValueError", False),
        (0, "Application tool failure", False),
    ],
)
def test_mcp_error_classification(code: int, message: str, expected_fatal: bool):
    exc = MCPError(code=code, message=message)
    assert _is_session_fatal_mcp_error(exc) is expected_fatal


class _ConcurrentControlService(_MockMcpStreamableHttpService):
    def __init__(self, *, app_error: tuple[int, str] | None = None) -> None:
        super().__init__()
        self.app_error = app_error
        self.sibling_arrived = asyncio.Event()
        self.release_sibling = asyncio.Event()
        self.cancel_target_arrived = asyncio.Event()

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "POST":
            message = json.loads(request.content)
            if message.get("method") == "tools/call":
                params = message.get("params") or {}
                tool_name = params.get("name")
                arguments = params.get("arguments") or {}
                if arguments.get("hold"):
                    self.tool_call_count += 1
                    self.sibling_arrived.set()
                    await self.release_sibling.wait()
                    return httpx2.Response(
                        200,
                        headers={"content-type": "application/json"},
                        json=self._response_for(message),
                        request=request,
                    )
                if arguments.get("wait_cancel"):
                    self.tool_call_count += 1
                    self.cancel_target_arrived.set()
                    await asyncio.Event().wait()
                if tool_name == "bad_call" and self.app_error is not None:
                    self.tool_call_count += 1
                    code, error_message = self.app_error
                    return httpx2.Response(
                        200,
                        headers={"content-type": "application/json"},
                        json={
                            "jsonrpc": "2.0",
                            "id": message["id"],
                            "error": {"code": code, "message": error_message},
                        },
                        request=request,
                    )
        return await super().__call__(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error_code", "error_message"),
    [
        (types.INVALID_PARAMS, "Invalid params"),
        (types.METHOD_NOT_FOUND, "Tool not found"),
        (types.INTERNAL_ERROR, "Tool crashed on bad input"),
    ],
)
async def test_application_mcp_error_preserves_shared_session(
    monkeypatch, error_code: int, error_message: str
):
    service = _ConcurrentControlService(app_error=(error_code, error_message))
    client = client_for(monkeypatch, service, tool_timeout_seconds=5)
    try:
        sibling = asyncio.create_task(client.call_tool("screenshot", {"hold": True}))
        await asyncio.wait_for(service.sibling_arrived.wait(), 3)
        owner = client._owner
        assert owner is not None

        with pytest.raises(MCPError) as caught:
            await client.call_tool("bad_call", {})
        assert caught.value.error.code == error_code
        assert client._owner is owner
        assert owner.is_alive()

        service.release_sibling.set()
        sibling_result = await asyncio.wait_for(sibling, 3)
        assert is_error(sibling_result) is False

        follow_up = await client.call_tool("screenshot", {})
        assert is_error(follow_up) is False
        assert client._owner is owner
        assert service.session_count == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_caller_cancellation_preserves_shared_session_for_sibling_and_next_calls(
    monkeypatch,
):
    service = _ConcurrentControlService()
    client = client_for(monkeypatch, service, tool_timeout_seconds=5)
    try:
        sibling = asyncio.create_task(client.call_tool("screenshot", {"hold": True}))
        await asyncio.wait_for(service.sibling_arrived.wait(), 3)
        owner = client._owner
        assert owner is not None

        cancelled_call = asyncio.create_task(
            client.call_tool("screenshot", {"wait_cancel": True})
        )
        await asyncio.wait_for(service.cancel_target_arrived.wait(), 3)
        cancelled_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await cancelled_call

        assert client._owner is owner
        assert owner.is_alive()

        service.release_sibling.set()
        sibling_result = await asyncio.wait_for(sibling, 3)
        assert is_error(sibling_result) is False

        follow_up = await client.call_tool("screenshot", {})
        assert is_error(follow_up) is False
        assert client._owner is owner
        assert service.session_count == 1
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_session_terminated_404_discards_and_reconnects(monkeypatch):
    service = _MockMcpStreamableHttpService()
    expire_once = True

    async def respond(request: httpx2.Request) -> httpx2.Response:
        nonlocal expire_once
        if (
            expire_once
            and request.method == "POST"
            and json.loads(request.content).get("method") == "tools/call"
        ):
            expire_once = False
            return httpx2.Response(404, request=request)
        return await service(request)

    monkeypatch.setattr(
        service,
        "client_factory",
        lambda **kwargs: httpx2.AsyncClient(
            transport=httpx2.MockTransport(respond),
            **kwargs,
        ),
    )
    client = client_for(monkeypatch, service, tool_timeout_seconds=5)
    try:
        assert (await client.list_tools())[0].name == "screenshot"
        assert service.session_count == 1

        with pytest.raises(MCPError) as caught:
            await client.call_tool("screenshot", {})
        assert caught.value.error.code == types.INVALID_REQUEST
        assert client._owner is None

        result = await client.call_tool("screenshot", {})
        assert is_error(result) is False
        assert service.session_count == 2
    finally:
        await client.close()


def _in_memory_mcp_transport(
    *,
    drop_on_first_tool_call: bool = False,
    exit_hang_mode: str | None = None,
    release_exit: asyncio.Event | None = None,
):
    """Build an in-memory JSON-RPC MCP transport for testing EOF and teardown bounds."""

    state = {"opens": 0}

    @asynccontextmanager
    async def transport():
        state["opens"] += 1
        attempt = state["opens"]
        read_writer, read_stream = anyio.create_memory_object_stream[
            SessionMessage | Exception
        ](16)
        write_stream, write_reader = anyio.create_memory_object_stream[SessionMessage](16)

        async def server_loop() -> None:
            async with write_reader, read_writer:
                async for incoming in write_reader:
                    payload = incoming.message.model_dump(
                        by_alias=True, mode="json", exclude_none=True
                    )
                    request_id = payload.get("id")
                    method = payload.get("method")
                    if request_id is None:
                        continue
                    if method == "server/discover":
                        reply = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "error": {"code": -32601, "message": "Method not found"},
                        }
                    elif method == "initialize":
                        reply = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": {
                                "protocolVersion": payload["params"]["protocolVersion"],
                                "capabilities": {},
                                "serverInfo": {"name": "mem-server", "version": "1.0"},
                            },
                        }
                    elif method == "tools/call":
                        if drop_on_first_tool_call and attempt == 1:
                            # Simulate sudden stream EOF / crashed stdio peer.
                            return
                        reply = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": {
                                "content": [{"type": "text", "text": "ok"}],
                                "isError": False,
                            },
                        }
                    else:
                        reply = {
                            "jsonrpc": "2.0",
                            "id": request_id,
                            "result": {"tools": []},
                        }
                    await read_writer.send(
                        SessionMessage(sdk_compat.jsonrpc_message(reply))
                    )

        try:
            async with anyio.create_task_group() as tg:
                tg.start_soon(server_loop)
                try:
                    yield read_stream, write_stream
                finally:
                    tg.cancel_scope.cancel()
        finally:
            if exit_hang_mode == "grace" and release_exit is not None:
                await release_exit.wait()
            elif exit_hang_mode == "unresponsive" and release_exit is not None:
                while not release_exit.is_set():
                    try:
                        await release_exit.wait()
                    except asyncio.CancelledError:
                        continue

    return transport, state


@pytest.mark.asyncio
async def test_stream_eof_discards_session_and_next_call_reconnects(monkeypatch):
    transport, state = _in_memory_mcp_transport(drop_on_first_tool_call=True)
    monkeypatch.setattr(
        "secure_tool_broker.mcp_client.build_mcp_transport",
        lambda _config: transport,
    )
    client = BrokerMCPClient({"tool_timeout_seconds": 5})
    try:
        with pytest.raises(MCPError) as caught:
            await client.call_tool("screenshot", {})
        assert caught.value.error.code == types.CONNECTION_CLOSED
        assert client._owner is None

        result = await client.call_tool("screenshot", {})
        assert is_error(result) is False
        assert state["opens"] == 2
    finally:
        await client.close()


@pytest.mark.asyncio
async def test_request_timeout_discards_session_and_reconnects(monkeypatch):
    service = _MockMcpStreamableHttpService(hang_tool_calls=True)
    client = client_for(monkeypatch, service, tool_timeout_seconds=0.1)
    try:
        with pytest.raises(MCPError) as caught:
            await client.call_tool("screenshot", {})
        assert caught.value.error.code == types.REQUEST_TIMEOUT
        assert client._owner is None

        service.hang_tool_calls = False
        result = await client.call_tool("screenshot", {})
        assert is_error(result) is False
        assert service.session_count == 2
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("hang_mode", ["grace", "unresponsive"])
async def test_session_owner_close_is_bounded_when_transport_hangs(
    monkeypatch, caplog, hang_mode: str
):
    release_exit = asyncio.Event()
    transport, _state = _in_memory_mcp_transport(
        exit_hang_mode=hang_mode, release_exit=release_exit
    )
    monkeypatch.setattr(
        "secure_tool_broker.mcp_client.build_mcp_transport",
        lambda _config: transport,
    )
    client = BrokerMCPClient(
        {"tool_timeout_seconds": 5},
        close_timeout_seconds=0.05,
        cancel_timeout_seconds=0.05,
    )
    try:
        result = await client.call_tool("screenshot", {})
        assert is_error(result) is False
        owner = client._owner
        assert owner is not None

        start = time.monotonic()
        with caplog.at_level(logging.WARNING, logger=mcp_client.LOGGER.name):
            await client.close()
        elapsed = time.monotonic() - start

        assert elapsed < 1.0, f"close() should stay bounded, took {elapsed:.2f}s"
        assert not client._owners
        messages = [
            record.getMessage()
            for record in caplog.records
            if record.name == mcp_client.LOGGER.name
        ]
        assert any("event=mcp_session_close_timed_out" in msg for msg in messages)
        if hang_mode == "unresponsive":
            assert owner.close_timed_out is True
            assert any("phase=cancel" in msg for msg in messages)
        else:
            assert owner.close_timed_out is False
            assert any("phase=grace" in msg for msg in messages)
    finally:
        release_exit.set()
        await asyncio.sleep(0)
