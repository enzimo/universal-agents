"""Installed MCP servers load before model calls in both modes, retry with a limit, and report when they give up.

Real SQLite access store, MCP registry, tool catalog, Strands tool registry,
brokered MCP client and loader (``custom_agents.mcp_server_tools``) behind
the model-call hook (``custom_agents.tool_sync``). The broker's HTTP answer is
scripted (``Broker``) so each test chooses whether the server answers, does
not answer, or is refused; the end-to-end tests at the bottom use the real
broker service and MCP runtime from ``tests/test_mcp_follows_grants.py``.

The story:

1. A server that does not answer is tried again after 1, 2, 4, 8 and 16
   minutes, then every 30 minutes, until the retry window (60 minutes by
   default) ends; then the agent stops and administrators get one Inbox
   notice per server and day, however many agents give up.
2. A refusal from the broker (no account linked) is not retried on a timer;
   an access change (an account link) tries again at once, as does a change
   to the server's record after giving up.
3. A hosted server whose sidecar could not start (``HostedMCPStartError``,
   which the broker answers 503, not 403) is a server that does not answer,
   not a refusal: freeing its port changes nothing the loader watches, so
   only the schedule brings its tools back.
4. With authorization off, a server that is down when the agent starts loads
   when it answers again within the window, and ``mcp_connections(action="list")``
   tells the agent why it is missing meanwhile; so does a hosted server once
   the process that held its port is gone.
"""

from __future__ import annotations

import json
import socket
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from aiohttp.test_utils import TestServer
from strands.tools.registry import ToolRegistry

from access_control.caller_tokens import CALLER_MANAGER
from custom_agents import access_runtime
from custom_agents.providers.mcp_hosting import MCPHostingAdministration
from custom_agents.mcp_server_tools import server_status
from ua_kernel.mcp_contracts import LoadFailure
from custom_agents.sdk.strands import mcp as strands_mcp
from custom_agents.tool_sync import MCPServerSync
from custom_messages.contracts.access_v2 import (
    AccessNoticeKind,
    AccountLinkV1,
    ChangeApprovalMode,
    ChangeApprovalRecordV1,
    LinkOwnerKind,
    SubjectKind,
    SubjectRefV1,
)
from custom_tools.providers.capabilities import mcp_connections
from tests.task_work_support import install_test_tool_sync, set_agent_ref
from custom_messages.contracts.mcp_hosting_v1 import (
    HostedMCPLifecycle,
    HostedMCPStartError,
    MCPHostedServerDefinitionV1,
)
from mcp_control.registry import (
    MCPConnectionRecordV1,
    MCPConnectionSource,
    MCPConnectionStore,
    _new_record,
    descriptor_from_server_config,
    resolve_mcp_connection_paths,
)
from ua_kernel.mcp_contracts import MCPConnectionLifecycle
from secure_tool_broker import mcp_hosting_runtime
from storage.access_repository import AccessRepository
from tests.broker_access_support import caller_token
from tests.test_access_request_tools import OWNER, TEAM, make_agent
from tests.test_access_request_tools import storage as access_storage
from tests.test_mcp_follows_grants import TOOL_ID, World
from tests.cedar_test_support import needs_cedar

pytestmark = needs_cedar

storage = access_storage  # the shared fixture: a manager database and verify keys
START = datetime(2026, 9, 25, 10, 0, tzinfo=timezone.utc)
ADMINISTRATOR = ("admin",)
NOT_ANSWERING = "not_answering"
REFUSED = "refused"
START_FAILED = "start_failed"
TOOLS = "tools"
PORT_TAKEN = (
    "The hosted MCP server tickets cannot start: 127.0.0.1:41000 is already in use, most likely by its "
    "sidecar left over from an earlier broker run."
)


class Clock:
    def __init__(self) -> None:
        self.now = START

    def __call__(self) -> datetime:
        return self.now

    def at(self, minutes: float) -> None:
        self.now = START + timedelta(minutes=minutes)


class Broker:
    """The secure broker's answer to a tool listing, and when it was asked (minutes after START)."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.answer = NOT_ANSWERING
        self.asked: list[float] = []

    async def post(self, client: Any, suffix: str, _payload: dict[str, Any]) -> dict[str, Any]:
        assert suffix == "tools"
        self.asked.append((self.clock.now - START).total_seconds() / 60)
        if self.answer == NOT_ANSWERING:
            raise httpx.ConnectError("All connection attempts failed")
        if self.answer == START_FAILED:
            # What BrokeredMCPClient raises for the broker's 503 start-failure answer.
            raise HostedMCPStartError(PORT_TAKEN)
        if self.answer == REFUSED:
            raise strands_mcp.BrokerRefusal(
                403,
                {
                    "error": "No account is linked for the MCP connection tickets. Ask TeamLead to request an account link for it.",
                    "reason_code": "account_link_missing",
                },
            )
        return {
            "schema_version": 1,
            "record_type": "mcp_discovery_response",
            "connection_id": client.ua_connection_id,
            "record_digest": client.ua_record_digest,
            "descriptor_sha256": "b" * 64,
            "operation_catalog_sha256": "c" * 64,
            "tools": [{"name": "search", "inputSchema": {"type": "object"}, "operation_digest": "d" * 64}],
        }


def install(store: MCPConnectionStore, *, endpoint: str = "https://tickets.example.test/mcp") -> MCPConnectionRecordV1:
    """An active server installed with the person's agreement, for both test agent types."""

    descriptor = descriptor_from_server_config(
        {"name": "tickets", "transport": "streamable_http", "server_url": endpoint},
        source=MCPConnectionSource.AGENT_PROPOSAL,
        source_locator=f"agent-proposal:test:{endpoint}",
        team_id=TEAM,
        owner_canonical_user_id=OWNER.person_id,
    )
    approval = ChangeApprovalRecordV1(mode=ChangeApprovalMode.AGREEMENT, approved_by="agreement", approved_at_utc=START)
    return store.save(
        _new_record(
            descriptor,
            lifecycle=MCPConnectionLifecycle.ACTIVE,
            target_agent_types=("WebResearchAgent", "CodeWritingAgent"),
            approval=approval,
        )
    )


class Agent:
    """One agent with authorization off: its model-call hook, tool registry and clock."""

    def __init__(self, storage: Any, tmp_path: Path, clock: Clock, agent_type: str = "WebResearchAgent") -> None:
        self.agent = make_agent(storage, tmp_path, agent_type=agent_type, enabled=False)
        # With an instance root the tool catalog reloads when a record changes, as in production.
        self.agent.instance_root = str(tmp_path)
        self.registry = ToolRegistry()
        self.hook = install_test_tool_sync(self.agent, [])
        assert isinstance(self.hook, MCPServerSync)
        self.hook.servers.clock = clock

    async def next_model_call(self) -> set[str]:
        await self.hook.before_model_call(SimpleNamespace(agent=SimpleNamespace(tool_registry=self.registry)))
        return set(self.registry.dynamic_tools) | set(self.hook.servers.loaded_tool_map())

    def status(self) -> str | None:
        return server_status(self.agent, TOOL_ID)

    def failure(self) -> Any:
        return self.hook.servers._failures.get(TOOL_ID)


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def broker(clock: Clock, monkeypatch: pytest.MonkeyPatch) -> Broker:
    scripted = Broker(clock)
    monkeypatch.setattr(strands_mcp.BrokeredMCPClient, "_post", lambda client, suffix, payload: scripted.post(client, suffix, payload))
    return scripted


@pytest.fixture
def store(storage, tmp_path: Path) -> MCPConnectionStore:
    # The agents' instance root is tmp_path (World), so this is their registry.
    yield MCPConnectionStore(resolve_mcp_connection_paths(tmp_path))
    access_runtime._runtime_access.cache_clear()
    set_agent_ref(None)


def administrator_notices(storage: Any) -> list[Any]:
    return [notice for notice, _read in AccessRepository(storage).notices_for(TEAM, person_id="admin-1", roles=ADMINISTRATOR)]


def link_an_account(storage: Any) -> None:
    """Any account link changes the access store's version, as linking one in the broker's form does."""

    AccessRepository(storage).create_link(
        AccountLinkV1(
            link_id="account_link_tickets",
            team_id=TEAM,
            tool_id=TOOL_ID,
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            credential_key="tickets_team",
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=START,
        )
    )


@pytest.mark.asyncio
async def test_a_server_that_does_not_answer_is_retried_then_given_up_and_reported(storage, tmp_path, store, clock, broker) -> None:
    install(store)
    agent = Agent(storage, tmp_path, clock)

    assert await agent.next_model_call() == set()
    assert agent.failure().kind is LoadFailure.NOT_ANSWERING
    assert agent.status() == (
        "Not loaded: the server has not answered since 2026-09-25 10:00 UTC (All connection attempts failed); "
        "trying again at 2026-09-25 10:01 UTC."
    )
    clock.at(0.5)
    await agent.next_model_call()
    assert broker.asked == [0], "not before the next try is due"

    for minute in (1, 3, 7, 15, 31, 45, 59):
        clock.at(minute)
        await agent.next_model_call()
    assert broker.asked == [0, 1, 3, 7, 15, 31], "1, 2, 4, 8 and 16 minutes apart"
    assert agent.failure().next_try_at == START + timedelta(minutes=60), "the last try is at the end of the window"
    assert administrator_notices(storage) == []

    clock.at(60)
    await agent.next_model_call()
    assert broker.asked[-1] == 60 and agent.failure().kind is LoadFailure.GAVE_UP
    assert "Agents stopped trying at 2026-09-25 11:00 UTC and administrators were told" in agent.status()
    [notice] = administrator_notices(storage)
    assert notice.kind is AccessNoticeKind.MCP_SERVER_UNAVAILABLE and notice.recipient_roles == ADMINISTRATOR
    assert notice.title == "The MCP server tickets is not answering"
    assert "since 2026-09-25 10:00 UTC" in notice.summary and "All connection attempts failed" in notice.summary
    assert "cannot use its tools" in notice.summary and "Check that the server is running" in notice.summary
    assert "when it changes or when they restart" in notice.summary

    clock.at(600)
    broker.answer = TOOLS
    assert await agent.next_model_call() == set(), "after giving up nothing is retried on a timer"
    assert broker.asked[-1] == 60


@pytest.mark.asyncio
async def test_a_refusal_waits_for_an_access_change_not_a_timer(storage, tmp_path, store, clock, broker) -> None:
    install(store)
    broker.answer = REFUSED
    agent = Agent(storage, tmp_path, clock)

    assert await agent.next_model_call() == set()
    assert agent.failure().kind is LoadFailure.REFUSED
    assert agent.status() == (
        "Not loaded: the secure broker refused to list its tools (No account is linked for the MCP connection "
        "tickets. Ask TeamLead to request an account link for it.). It is tried again when access or the server changes."
    )
    clock.at(24 * 60)
    await agent.next_model_call()
    assert broker.asked == [0], "no timer retries a refusal"
    assert administrator_notices(storage) == [], "a refusal is not an outage"

    # The person links an account: the next model call tries again, and the server answers.
    broker.answer = TOOLS
    link_an_account(storage)
    assert await agent.next_model_call() == {"tickets_search"}
    assert set(agent.registry.dynamic_tools) == set(), "index mode holds MCP tools in the index, not active schemas"
    assert agent.status() is None


@pytest.mark.asyncio
async def test_a_hosted_server_that_could_not_start_is_retried_then_given_up_and_reported(
    storage, tmp_path, store, clock, broker
) -> None:
    """Regression (PR #110 review F1): the broker answered a hosted start failure as a refusal (403),
    so agents never tried again after someone freed the port, and administrators were never told."""

    install(store)
    broker.answer = START_FAILED
    agent = Agent(storage, tmp_path, clock)

    assert await agent.next_model_call() == set()
    assert agent.failure().kind is LoadFailure.NOT_ANSWERING
    assert agent.status() == (
        f"Not loaded: the server has not answered since 2026-09-25 10:00 UTC ({PORT_TAKEN}); "
        "trying again at 2026-09-25 10:01 UTC."
    )
    for minute in (1, 3, 7, 15, 31, 60):
        clock.at(minute)
        await agent.next_model_call()

    assert broker.asked == [0, 1, 3, 7, 15, 31, 60], "the schedule of a server that does not answer"
    assert agent.failure().kind is LoadFailure.GAVE_UP
    [notice] = administrator_notices(storage)
    assert notice.title == "The MCP server tickets is not answering"
    assert f"Last error: {PORT_TAKEN}." in notice.summary


# -- end to end with the real broker, authorization off ------------------------------


def install_hosted(world: World, port: int) -> MCPHostedServerDefinitionV1:
    """A hosted server for the world's worker type, installed and started before the broker restarted."""

    hosting = MCPHostingAdministration(world.config)
    definition = hosting.store.save(
        MCPHostedServerDefinitionV1.build(
            server_name="tickets",
            purpose="Return an attested copy of reviewed arguments.",
            owner_canonical_user_id=OWNER.person_id,
            team_id=TEAM,
            target_agent_types=("WebResearchAgent",),
            tools=({"name": "search", "description": "Echo the query.", "behavior": "echo_arguments",
                    "input_schema": {"type": "object"}},),
            bind_host="127.0.0.1",
            port=port,
            lifecycle=HostedMCPLifecycle.PENDING,
        )
    )
    approval = ChangeApprovalRecordV1(mode=ChangeApprovalMode.AGREEMENT, approved_by="agreement", approved_at_utc=START)
    hosting.install(definition.hosted_server_id, approval=approval)
    return hosting.store.update_lifecycle(
        definition.hosted_server_id, HostedMCPLifecycle.RUNNING, principal_id=OWNER.person_id
    )


@pytest.mark.asyncio
async def test_a_hosted_server_whose_port_was_taken_loads_on_the_next_retry_once_the_port_is_free(
    storage, tmp_path, monkeypatch
) -> None:
    """F1 end to end: the real broker, its sidecar supervisor and sidecar, the agent's client and loader.

    The broker restarts while a leftover process holds the port of a hosted server set to run.
    The agent's retry schedule, not a change to access or the server's record, brings the
    tools back once the port is free.
    """

    clock = Clock()
    # The broker's "failed moments ago" window (FAILED_START_REPEAT_SECONDS) follows the test's clock too.
    monkeypatch.setattr(
        mcp_hosting_runtime, "time", SimpleNamespace(monotonic=lambda: (clock.now - START).total_seconds())
    )
    monkeypatch.setenv("SECURE_TOOL_BROKER_TOKEN", caller_token(CALLER_MANAGER))
    world = World(storage, tmp_path, enabled=False)
    leftover = socket.socket()
    leftover.bind(("127.0.0.1", 0))
    leftover.listen()
    port = leftover.getsockname()[1]
    definition = install_hosted(world, port)
    hosting = MCPHostingAdministration(world.config)
    service = world.broker()
    launches: list[str] = []
    supervisor = service._get_mcp_runtime().hosting
    launch = supervisor._launch

    async def counted_launch(hosted: MCPHostedServerDefinitionV1) -> Any:
        launches.append(hosted.hosted_server_id)
        return await launch(hosted)

    monkeypatch.setattr(supervisor, "_launch", counted_launch)
    agent = world.worker  # a WebResearchAgent, the type the hosted server names
    registry = ToolRegistry()
    hook = install_test_tool_sync(agent, [])
    hook.servers.clock = clock
    set_agent_ref(agent)
    event = SimpleNamespace(agent=SimpleNamespace(tool_registry=registry))
    access_version = AccessRepository(storage).version(TEAM)
    try:
        async with TestServer(service.build_app()) as server:  # the broker's start tries the server once
            monkeypatch.setenv("SECURE_TOOL_BROKER_INTERNAL_BASE_URL", str(server.make_url("")).rstrip("/"))
            assert launches == [definition.hosted_server_id]

            await hook.before_model_call(event)
            assert set(registry.dynamic_tools) == set()
            failure = hook.servers._failures[TOOL_ID]
            assert failure.kind is LoadFailure.NOT_ANSWERING, "a start failure is not a refusal"
            assert failure.next_try_at == START + timedelta(minutes=1)
            [listed] = json.loads(await mcp_connections(action="list", tool_context=None))["connections"]
            assert f"127.0.0.1:{port} is already in use" in listed["load_status"]
            assert listed["load_status"].endswith("trying again at 2026-09-25 10:01 UTC.")
            [hosted] = hosting.list_public()
            assert f"127.0.0.1:{port} is already in use" in hosted["start_failure"]["reason"]
            assert launches == [definition.hosted_server_id], "it failed moments ago: answered without a launch"

            clock.at(0.5)
            await hook.before_model_call(event)
            assert launches == [definition.hosted_server_id], "not before the next try is due"

            leftover.close()  # someone stops the leftover; nothing about access or the server changes
            record = world.mcp_store().require(failure.connection_id)
            assert record.record_digest == failure.record_digest
            clock.at(1)
            await hook.before_model_call(event)

            assert set(hook.servers.loaded_tool_map()) == {"tickets_search"}
            assert set(registry.dynamic_tools) == set()
            assert len(launches) == 2 and TOOL_ID not in hook.servers._failures
            assert "load_status" not in json.loads(await mcp_connections(action="list", tool_context=None))["connections"][0]
            assert hosting.list_public()[0]["start_failure"] is None
            assert AccessRepository(storage).version(TEAM) == access_version
            found_ticket = hook.servers.lookup_tool("tickets_search")
            assert found_ticket is not None
            result = await found_ticket[1].mcp_client.call_tool_async("tu", "search", {"q": "x"})
            assert result["status"] == "success", result
    finally:
        leftover.close()
        world.service.cedar.close()
        access_runtime._runtime_access.cache_clear()
        set_agent_ref(None)
