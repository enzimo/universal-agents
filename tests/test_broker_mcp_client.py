"""Exercise the broker with the real MCP/AnyIO session and a controlled Streamable HTTP peer."""

import asyncio
import json

import httpx2
from mcp_control.sdk_compat import MCPError, is_error
import pytest

from mcp_control import transports
from secure_tool_broker.mcp_client import BrokerMCPClient
from tests.test_strands_mcp import _MockMcpStreamableHttpService


def client_for(monkeypatch, service):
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
    return BrokerMCPClient({"tool_timeout_seconds": 1})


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
