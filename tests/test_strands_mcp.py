from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import httpx2
import pytest
import yaml

from custom_agents import access_runtime
from custom_agents.sdk.strands import mcp as strands_mcp
from mcp_control import transports as mcp_transports
from custom_messages.contracts.mcp_hosting_v1 import HostedMCPStartError
from storage.config import resolve_storage_settings
from tests.change_approval_support import SignedTaskManager, use_signed_contexts


def _brokered_client():
    return strands_mcp.BrokeredMCPClient(
        connection_id="mcp_conn_test_1234",
        record_digest="a" * 64,
        tool_name_prefix="crawl4ai",
        tool_timeout_seconds=30,
        named_agent_type="WebResearchAgent",
    )


def _empty_discovery_response() -> dict:
    return {
        "schema_version": 1,
        "record_type": "mcp_discovery_response",
        "connection_id": "mcp_conn_test_1234",
        "record_digest": "a" * 64,
        "descriptor_sha256": "b" * 64,
        "operation_catalog_sha256": "c" * 64,
        "tools": [],
    }


@pytest.mark.asyncio
async def test_brokered_transport_fails_closed_in_agent_process() -> None:
    with pytest.raises(
        RuntimeError,
        match="Brokered MCP clients do not open transports in agent processes",
    ):
        async with strands_mcp._unreachable_brokered_transport():
            pytest.fail("brokered transport unexpectedly opened in the agent process")


@pytest.mark.asyncio
async def test_pinned_network_backend_uses_only_attested_addresses() -> None:
    calls: list[tuple[str, int]] = []
    sentinel = object()

    class FakeBackend:
        async def connect_tcp(self, host, port, **_kwargs):
            calls.append((host, port))
            return sentinel

        async def sleep(self, _seconds):
            return None

    backend = mcp_transports._PinnedAsyncNetworkBackend(
        expected_host="mcp.example.test",
        expected_port=443,
        addresses=("203.0.113.10",),
    )
    backend._backend = FakeBackend()

    connected = await backend.connect_tcp("mcp.example.test", 443)
    assert connected is sentinel
    assert calls == [("203.0.113.10", 443)]

    with pytest.raises(mcp_transports.httpcore2.ConnectError, match="unapproved origin"):
        await backend.connect_tcp("rebound.example.test", 443)


@pytest.mark.asyncio
async def test_pinned_http_transport_rejects_cross_origin_redirect_target() -> None:
    transport = mcp_transports._PinnedAsyncHTTPTransport(
        expected_scheme="https",
        expected_host="mcp.example.test",
        expected_port=443,
        addresses=("203.0.113.10",),
    )
    try:
        with pytest.raises(httpx2.ConnectError, match="unapproved origin"):
            await transport.handle_async_request(
                httpx2.Request("GET", "https://other.example.test/mcp")
            )
    finally:
        await transport.aclose()


def test_pinned_streamable_http_transport_uses_address_pinning_factory(monkeypatch) -> None:
    observed = {}
    sentinel = object()

    def fake_streamable_http(url, **kwargs):
        observed["url"] = url
        observed.update(kwargs)
        return sentinel

    monkeypatch.setattr(mcp_transports, "_streamable_http_transport", fake_streamable_http)
    transport = mcp_transports.build_mcp_transport(
        {
            "transport": "streamable_http",
            "server_url": "https://mcp.example.test/mcp",
            "mcp_pinned_addresses": ["203.0.113.10"],
        }
    )

    assert transport() is sentinel
    assert observed["url"] == "https://mcp.example.test/mcp"
    assert observed["httpx_client_factory"] is not mcp_transports.create_mcp_http_client


def test_legacy_sse_transport_is_refused() -> None:
    with pytest.raises(ValueError, match="Legacy MCP SSE transport has been removed"):
        mcp_transports.build_mcp_transport(
            {
                "transport": "sse",
                "server_url": "https://mcp.example.test/sse",
            }
        )


class _MockMcpStreamableHttpService:
    def __init__(
        self,
        *,
        fail_first_tool_call: bool = False,
        hang_tool_calls: bool = False,
    ) -> None:
        self.fail_first_tool_call = fail_first_tool_call
        self.hang_tool_calls = hang_tool_calls
        self.tool_call_count = 0
        self.session_count = 0

    async def __call__(self, request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return httpx2.Response(405, request=request)
        if request.method == "DELETE":
            return httpx2.Response(200, request=request)

        message = json.loads(request.content)
        method = message.get("method")

        if method == "initialize":
            self.session_count += 1
            session_id = f"session-{self.session_count}"
            return httpx2.Response(
                200,
                headers={
                    "content-type": "application/json",
                    "mcp-session-id": session_id,
                },
                json=self._response_for(message),
                request=request,
            )

        if method == "tools/call":
            self.tool_call_count += 1
            if self.fail_first_tool_call and self.tool_call_count == 1:
                return httpx2.Response(504, request=request)
            if self.hang_tool_calls:
                await asyncio.Event().wait()

        response = self._response_for(message)
        if response is None:
            return httpx2.Response(202, request=request)
        return httpx2.Response(
            200,
            headers={"content-type": "application/json"},
            json=response,
            request=request,
        )

    @staticmethod
    def _response_for(message: dict) -> dict | None:
        request_id = message.get("id")
        if request_id is None:
            return None
        method = message["method"]
        if method == "server/discover":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "error": {"code": -32601, "message": "Method not found"},
            }
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "protocolVersion": message["params"]["protocolVersion"],
                    "capabilities": {},
                    "serverInfo": {"name": "mock-crawl4ai", "version": "0.9.2"},
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "tools": [
                        {
                            "name": "screenshot",
                            "description": "Capture a screenshot",
                            "inputSchema": {"type": "object"},
                        }
                    ]
                },
            }
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {
                    "content": [{"type": "text", "text": "screenshot ready"}],
                    "isError": False,
                },
            }
        raise AssertionError(f"Unexpected MCP method: {method}")

    def client_factory(self, **kwargs):
        return httpx2.AsyncClient(
            transport=httpx2.MockTransport(self),
            **kwargs,
        )


def _web_research_agent(tmp_path: Path, monkeypatch) -> SimpleNamespace:
    """A WebResearchAgent whose task a person asked for through the gateway (signed context)."""

    use_signed_contexts(monkeypatch)
    return SimpleNamespace(
        id="agent_web",
        team_id="team_ua",
        is_team_lead=False,
        named_agent_type="WebResearchAgent",
        authorization_config={"enabled": False},
        task_manager=SignedTaskManager(
            team_id="team_ua",
            person_id="user_ach",
            storage_settings=resolve_storage_settings(
                {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "manager.db")}}
            ),
            roles=("member",),
            task_id="task_mcp",
        ),
    )


@pytest.fixture
def _forget_cached_access():
    yield
    access_runtime._runtime_access.cache_clear()


@pytest.mark.asyncio
@pytest.mark.usefixtures("_forget_cached_access")
async def test_brokered_invocation_names_the_agent_and_its_signed_person(
    tmp_path: Path, monkeypatch
) -> None:
    """The broker decides the call from the agent and the person in the signed task context."""

    observed = {}
    client = _brokered_client()
    agent = _web_research_agent(tmp_path, monkeypatch)

    async def fake_post(suffix, payload):
        observed["suffix"] = suffix
        observed["payload"] = payload
        return {
            "schema_version": 1,
            "record_type": "mcp_invocation_response",
            "result": {"content": [{"type": "text", "text": "answer"}], "isError": False},
        }

    monkeypatch.setattr("custom_tools.runtime_context.get_agent_ref", lambda: agent)
    monkeypatch.setattr(client, "_post", fake_post)
    monkeypatch.setattr(client, "_handle_tool_result", lambda tool_use_id, _result: {"toolUseId": tool_use_id})

    result = await client.call_tool_async("call-1", "ask", {"query": "status"})

    payload = observed["payload"]
    assert observed["suffix"] == "invoke"
    assert result == {"toolUseId": "call-1"}
    assert payload["task_id"] == "task_mcp"
    assert payload["principal"] == {
        "principal_type": "Agent",
        "principal_id": "agent_web",
        "on_behalf_of_user_id": "user_ach",
        "team_id": "team_ua",
        "roles": ["worker"],
        "named_agent_type": "WebResearchAgent",
        "attributes": {},
    }
    from tests.broker_access_support import broker_authority_verifier

    verified = broker_authority_verifier().verify_root_task(payload["task_context"], team_id="team_ua")
    assert verified.person_id == "user_ach"


@pytest.mark.asyncio
async def test_brokered_invocation_without_an_agent_is_refused_before_the_broker(monkeypatch) -> None:
    client = _brokered_client()
    posted = []

    async def fake_post(suffix, payload):
        posted.append((suffix, payload))
        return {}

    monkeypatch.setattr("custom_tools.runtime_context.get_agent_ref", lambda: None)
    monkeypatch.setattr(client, "_post", fake_post)
    monkeypatch.setattr(
        client, "_handle_tool_execution_error", lambda tool_use_id, error: {"toolUseId": tool_use_id, "error": str(error)}
    )

    result = await client.call_tool_async("call-1", "ask", {})

    assert posted == []
    assert "no runtime agent context" in result["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize("with_task", [False, True])
@pytest.mark.usefixtures("_forget_cached_access")
async def test_brokered_discovery_names_only_the_connection_version_and_agent_type(
    tmp_path: Path, monkeypatch, with_task: bool
) -> None:
    """Listing tools needs no person or task: the broker checks the process and the attachment."""

    observed = {}
    client = _brokered_client()
    agent = _web_research_agent(tmp_path, monkeypatch) if with_task else None

    async def fake_post(suffix, payload):
        observed["suffix"] = suffix
        observed["payload"] = payload
        return _empty_discovery_response()

    monkeypatch.setattr("custom_tools.runtime_context.get_agent_ref", lambda: agent)
    monkeypatch.setattr(client, "_post", fake_post)

    assert await client.load_tools() == []
    assert observed == {
        "suffix": "tools",
        "payload": {
            "schema_version": 1,
            "record_type": "mcp_discovery_request",
            "record_digest": "a" * 64,
            "named_agent_type": "WebResearchAgent",
        },
    }


HOSTED_START_FAILED = (
    "The hosted MCP server echo cannot start: 127.0.0.1:41000 is already in use, most likely by its "
    "sidecar left over from an earlier broker run."
)


def _broker_answers(monkeypatch, status_code: int, text: str) -> None:
    """The secure broker's MCP routes, reached over HTTP by the agent's client."""

    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", "http://broker.test")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "test-token")
    real_client = httpx.AsyncClient

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, text=text, headers={"Content-Type": "application/json"})

    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs)
    )


def _start_failed_answer() -> str:
    return json.dumps({"error": HOSTED_START_FAILED, "reason_code": "hosted_mcp_start_failed"})


@pytest.mark.asyncio
async def test_a_hosted_server_that_could_not_start_is_not_a_refusal(monkeypatch) -> None:
    """The loader tries it again on its schedule; a refusal would wait for an access change that never comes."""

    client = _brokered_client()
    _broker_answers(monkeypatch, 503, _start_failed_answer())

    with pytest.raises(HostedMCPStartError) as failed:
        await client.load_tools()

    assert str(failed.value) == HOSTED_START_FAILED
    assert not isinstance(failed.value, PermissionError), "BrokerRefusal is a PermissionError"
    assert client._loaded_tools is None


@pytest.mark.asyncio
@pytest.mark.usefixtures("_forget_cached_access")
async def test_a_call_to_a_hosted_server_that_could_not_start_tells_the_model_why(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    client = _brokered_client()
    agent = _web_research_agent(tmp_path, monkeypatch)
    monkeypatch.setattr("custom_tools.runtime_context.get_agent_ref", lambda: agent)
    _broker_answers(monkeypatch, 503, _start_failed_answer())

    with caplog.at_level(logging.WARNING, logger=strands_mcp.LOGGER.name):
        result = await client.call_tool_async("call-1", "echo", {})

    assert result["status"] == "error"
    assert result["content"] == [{"text": f"Tool execution failed: {HOSTED_START_FAILED}"}]
    [record] = [item for item in caplog.records if item.name == strands_mcp.LOGGER.name]
    assert record.levelno == logging.WARNING and "event=mcp_broker_hosted_start_failed" in record.getMessage()
    assert record.exc_info is None, "expected while the server cannot start: no traceback"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    ['{"error": "The broker is busy."}', "Service Unavailable"],
    ids=["json-without-the-start-failure-code", "not-json"],
)
async def test_another_unavailable_answer_stays_an_http_error(monkeypatch, text: str) -> None:
    client = _brokered_client()
    _broker_answers(monkeypatch, 503, text)

    with pytest.raises(httpx.HTTPStatusError):
        await client.load_tools()


def test_shipped_crawl4ai_mcp_server_takes_its_token_from_a_linked_account():
    config = yaml.safe_load(Path("config.example.yaml").read_text(encoding="utf-8"))
    servers = config["agent"]["external_mcp_servers"]

    assert config["mcp"]["network_policy"] == {
        "allow_loopback": False,
        "allow_private_networks": False,
        "allowed_private_hosts": ["crawl4ai"],
    }
    assert servers == [
        {
            "name": "crawl4ai",
            "transport": "websocket",
            "server_url_env": "CRAWL4AI_MCP_SERVER_URL",
            # The token is the connection's linked account (/link mcp:crawl4ai team),
            # never an environment variable.
            "credential_injections": [
                {
                    "target_kind": "header",
                    "target_name": "Authorization",
                    "field_name": "api_token",
                    "template": "Bearer {value}",
                }
            ],
            "tool_name_prefix": "crawl4ai",
            "startup_timeout": 60,
            "timeout": 30,
            "sse_read_timeout": 300,
            "tool_timeout_seconds": 300,
            "max_message_bytes": 67108864,
        }
    ]


def _brokered_profile() -> dict:
    return {
        "name": "reports",
        "transport": "streamable_http",
        "tool_name_prefix": "reports",
        "mcp_brokered": True,
        "mcp_connection_id": "mcp_conn_reports_0123456789abcdef",
        "mcp_connection_record_digest": "a" * 64,
        "mcp_target_agent_type": "WebResearchAgent",
    }


@pytest.mark.parametrize("missing", ["mcp_connection_record_digest", "mcp_connection_id", "name", "mcp_brokered"])
def test_a_brokered_client_needs_its_installed_identity(missing: str) -> None:
    profile = _brokered_profile()
    del profile[missing]

    with pytest.raises(ValueError, match="missing its installed identity"):
        strands_mcp.brokered_mcp_client(profile)


def test_mcp_attachment_metadata_is_not_forwarded_to_transport() -> None:
    profile = {
        "transport": "streamable_http",
        "server_url": "https://example.test/rpc",
        "attachment": {"approver_class": "user", "risk": "high"},
    }

    stripped = strands_mcp.strip_mcp_attachment_metadata(profile)
    [resolved] = strands_mcp.resolve_mcp_profile_configs(["research"], {"research": profile})

    assert "attachment" not in stripped
    assert stripped["server_url"] == profile["server_url"]
    assert "attachment" not in resolved
    assert resolved["name"] == "research"


@pytest.mark.asyncio
async def test_brokered_mcp_client_reuses_pooled_http_client_on_same_event_loop(
    monkeypatch,
) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", "http://broker-pool.test")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "pool-token")

    real_client = httpx.AsyncClient
    created_clients: list[httpx.AsyncClient] = []
    created_kwargs: list[dict] = []
    seen_timeouts: list[object] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_empty_discovery_response())

    def tracked_client(**kwargs) -> httpx.AsyncClient:
        created_kwargs.append(dict(kwargs))
        instance = real_client(transport=httpx.MockTransport(handler), **kwargs)
        orig_post = instance.post

        async def tracked_post(*args, **post_kwargs):
            seen_timeouts.append(post_kwargs.get("timeout"))
            return await orig_post(*args, **post_kwargs)

        instance.post = tracked_post  # type: ignore[method-assign]
        created_clients.append(instance)
        return instance

    monkeypatch.setattr(httpx, "AsyncClient", tracked_client)
    first = _brokered_client()
    second = strands_mcp.BrokeredMCPClient(
        connection_id="mcp_conn_test_5678",
        record_digest="a" * 64,
        tool_name_prefix="docs",
        tool_timeout_seconds=45,
        named_agent_type="WebResearchAgent",
    )
    try:
        assert await first.load_tools() == []
        await first._post("tools", {"record_digest": "a" * 64})
        assert await second.load_tools() == []

        assert len(created_clients) == 1
        assert created_clients[0].is_closed is False
        assert created_kwargs[0]["trust_env"] is False
        limits = created_kwargs[0]["limits"]
        assert isinstance(limits, httpx.Limits)
        assert limits.max_connections == strands_mcp.DEFAULT_BROKER_HTTP_MAX_CONNECTIONS
        assert (
            limits.max_keepalive_connections
            == strands_mcp.DEFAULT_BROKER_HTTP_MAX_KEEPALIVE_CONNECTIONS
        )
        assert len(seen_timeouts) == 3
        assert isinstance(seen_timeouts[0], httpx.Timeout)
        assert seen_timeouts[0].read == 30.0
        assert isinstance(seen_timeouts[2], httpx.Timeout)
        assert seen_timeouts[2].read == 45.0

        await first.aclose()
        assert created_clients[0].is_closed is True

        # A subsequent call transparently opens a fresh pooled client.
        await second._post("tools", {"record_digest": "a" * 64})
        assert len(created_clients) == 2
        assert created_clients[1].is_closed is False
    finally:
        await strands_mcp.close_broker_http_clients()


def test_brokered_mcp_client_handles_separate_event_loops_cleanly(monkeypatch) -> None:
    monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", "http://broker-loops.test")
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", "loop-token")

    real_client = httpx.AsyncClient
    created_clients: list[httpx.AsyncClient] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_empty_discovery_response())

    def tracked_client(**kwargs) -> httpx.AsyncClient:
        instance = real_client(transport=httpx.MockTransport(handler), **kwargs)
        created_clients.append(instance)
        return instance

    monkeypatch.setattr(httpx, "AsyncClient", tracked_client)
    client = _brokered_client()

    async def run_first_loop() -> asyncio.AbstractEventLoop:
        loop = asyncio.get_running_loop()
        await client._post("tools", {"record_digest": "a" * 64})
        await client._post("tools", {"record_digest": "a" * 64})
        # Deliberately leave the pooled client open across loop exit to prove
        # the next event loop never reuses a closed-loop client.
        return loop

    async def run_second_loop(previous_loop: asyncio.AbstractEventLoop) -> None:
        try:
            await client._post("tools", {"record_digest": "a" * 64})
            assert previous_loop.is_closed()
            assert previous_loop not in strands_mcp._BROKER_HTTP_CLIENTS
        finally:
            await strands_mcp.close_broker_http_clients()

    first_loop = asyncio.run(run_first_loop())
    assert len(created_clients) == 1

    asyncio.run(run_second_loop(first_loop))
    assert len(created_clients) == 2
    assert created_clients[1].is_closed is True
