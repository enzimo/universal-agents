"""Unit tests for the decomposed Protocol 1 work bridge collaborator classes (Phase 3C A2, CP2a)."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.protocol1_custody_runtime import CONFIRMATION_TIMEOUT_REASON
from custom_agents.protocol1_work_bridge import (
    AgentBridgeHostContext,
    AgentBridgeOutboundCoordinator,
)
from custom_transport.protocol1.identity import HostIdentity
from storage.config import SqliteStorageSettings, StorageSettings

NOW = datetime(2026, 12, 18, 12, 0, 0, tzinfo=timezone.utc)


def _make_storage(tmp_path: Path) -> StorageSettings:
    return StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "bridge.sqlite"))


def _make_agent_and_host(
    tmp_path: Path,
    *,
    is_lead: bool = False,
    named_agent_type: str = "coder",
    team_id: str = "team_p2a",
    agent_id: str = "worker_1",
    host_blob_store: Optional[Any] = None,
    shared_outbox: Optional[Any] = None,
) -> tuple[Any, Any]:
    storage = _make_storage(tmp_path)
    agent = SimpleNamespace(
        id=agent_id,
        team_id=team_id,
        is_team_lead=is_lead,
        named_agent_type=named_agent_type,
        task_manager=SimpleNamespace(storage_settings=storage),
        protocol1=AgentProtocol1Collaborators(worker_launch=SimpleNamespace(launch_id="launch_42")),
        team_comms=SimpleNamespace(nats_ack_wait_seconds=45.0),
        instance_config_path=None,
        known_agents=SimpleNamespace(
            agent_map={
                "lead_99": SimpleNamespace(is_team_lead=True, named_agent_type="team_architect"),
            }
        ),
        logger=None,
    )
    host = SimpleNamespace(
        team=team_id,
        profile=SimpleNamespace(runtime="rt_worker_1"),
        host=None,
        team_view_reader=None,
        agents=None,
        team_agents=None,
    )
    if host_blob_store is not None:
        host.blob_store_handle = lambda: host_blob_store
    if shared_outbox is not None:
        host.ensure_work_outbox = lambda _settings, *, on_expired: shared_outbox
    return agent, host


def test_host_context_resolves_scopes_blob_store_lead_id_and_topologies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_blob_store = object()
    monkeypatch.setattr(
        "custom_agents.agent_requests.blob_store_for_host",
        lambda host, team: fake_blob_store,
    )
    agent, host = _make_agent_and_host(tmp_path, is_lead=False, named_agent_type="coder")
    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)

    assert ctx.team_id == "team_p2a"
    assert ctx.agent_id == "worker_1"
    assert ctx.replay_scope == "agent:team_p2a:worker_1"
    assert ctx.outbox_scope == "host:team_p2a:rt_worker_1"
    assert ctx.worker_pool_type == "coder"
    assert ctx.pool_ready_fn is not None
    assert ctx.ack_wait_seconds == 45.0
    assert ctx.blob_store is fake_blob_store
    with pytest.raises(AttributeError):
        ctx.blob_store = object()  # type: ignore[misc]

    # Lead replay scope uses shared role scope lead:<team>
    lead_agent, lead_host = _make_agent_and_host(tmp_path, is_lead=True, agent_id="lead_1")
    lead_ctx = AgentBridgeHostContext(agent=lead_agent, host=lead_host, clock=lambda: NOW)
    assert lead_ctx.replay_scope == "lead:team_p2a"
    assert lead_ctx.worker_pool_type is None
    assert lead_ctx.pool_ready_fn is None

    # resolve_team_lead_id reads known_agents
    assert ctx.resolve_team_lead_id() == "lead_99"

    # resolve_allowed_topologies follows host.team_view_reader -> process_host().team_view_reader
    # -> configured_allowed_topologies, and never calls snapshot() on TeamAgents (C13).
    team_agents_shaped = SimpleNamespace(live=lambda: {}, agent=lambda _aid: None)
    ctx.attach_bridge(SimpleNamespace(current_team_view_reader=lambda: team_agents_shaped))
    monkeypatch.setattr("custom_agents.agent_requests.process_host", lambda: None)
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke",)

    fake_proc_reader = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(topologies=SimpleNamespace(allowed=["hub_and_spoke", "all_peers"]))
    )
    monkeypatch.setattr(
        "custom_agents.agent_requests.process_host",
        lambda: SimpleNamespace(team_view_reader=fake_proc_reader),
    )
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke", "all_peers")

    fake_host_reader = SimpleNamespace(
        snapshot=lambda: SimpleNamespace(topologies=SimpleNamespace(allowed=["hub_and_spoke", "nested"]))
    )
    host.team_view_reader = fake_host_reader
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke", "nested")
    # Guard against a reader lacking snapshot() even when attached to host.
    host.team_view_reader = team_agents_shaped
    assert tuple(ctx.resolve_allowed_topologies()) == ("hub_and_spoke",)
    host.team_view_reader = None

    # identity_provider raises cleanly before join and returns HostIdentity once joined
    with pytest.raises(RuntimeError, match="has not joined yet"):
        ctx.identity_provider()
    ident = HostIdentity(
        keys=SimpleNamespace(runtime="rt_worker_1", key_id="k1"),  # type: ignore[arg-type]
        certificate=SimpleNamespace(runtime="rt_worker_1", key_id="k1"),  # type: ignore[arg-type]
    )
    host.host = SimpleNamespace(live=object(), identity=ident, nc=None)
    assert ctx.identity_provider() is ident
    assert ctx.js_provider() is None


@pytest.mark.asyncio
async def test_outbound_coordinator_handbacks_team_requests_and_expiry(tmp_path: Path) -> None:
    agent, host = _make_agent_and_host(tmp_path)
    sent_handbacks: list[dict[str, Any]] = []
    sent_team_calls: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    expired_calls: list[dict[str, Any]] = []

    async def _fake_ask_team(kind: str, body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        sent_team_calls.append((kind, body, kwargs))
        return {"outcome": "ok", "kind": kind}

    host.ask_team = _fake_ask_team

    async def _fake_send_handback(**kwargs: Any) -> None:
        sent_handbacks.append(kwargs)

    async def _fake_expired(entry: Any, **kwargs: Any) -> None:
        expired_calls.append({"entry": entry, "outbox": kwargs["outbox_provider"](), "agent": kwargs["agent_lookup"](None)})

    ctx = AgentBridgeHostContext(agent=agent, host=host, clock=lambda: NOW)
    ctx.attach_bridge(SimpleNamespace(send_task_handback=_fake_send_handback))
    outbound = AgentBridgeOutboundCoordinator(ctx, expired_handler=_fake_expired)
    assert outbound.owns_drainer is True
    assert outbound.outbox is None

    fake_outbox: Any = SimpleNamespace(name="bridge_outbox")
    outbound.attach_outbox(fake_outbox)
    assert outbound.outbox is fake_outbox

    await outbound.send_timeout_handback("task_1", "agent", "lead_1")
    await outbound.send_compensating_handback("task_2", "edge", "web", 3)
    assert sent_handbacks == [
        {
            "task_id": "task_1",
            "disposition": "not_started",
            "reason": CONFIRMATION_TIMEOUT_REASON,
            "reply_target": "agent",
            "reply_id": "lead_1",
            "launch_id": "launch_42",
        },
        {
            "task_id": "task_2",
            "disposition": "not_started",
            "reason": CONFIRMATION_TIMEOUT_REASON,
            "reply_target": "edge",
            "reply_id": "web",
            "custody_token": 3,
            "launch_id": "launch_42",
        },
    ]

    decide_resp = await outbound.send_custody_decide_body({"task_id": "task_1"}, timeout=5.0)
    withdraw_resp = await outbound.send_access_withdraw_body({"access_request_id": "ar_1"}, {"tok": 1}, timeout=4.0)
    assert decide_resp == {"outcome": "ok", "kind": "custody.decide"}
    assert withdraw_resp == {"outcome": "ok", "kind": "access.withdraw"}
    assert sent_team_calls[0][0] == "custody.decide"
    assert sent_team_calls[1][0] == "access.withdraw"
    assert sent_team_calls[1][2]["authority"] == {"tok": 1}

    fake_entry: Any = SimpleNamespace(message_id="m_exp")
    await outbound.on_expired(fake_entry)
    assert expired_calls == [{"entry": fake_entry, "outbox": fake_outbox, "agent": agent}]


def test_agent_work_bridge_public_blob_store_reader_and_reconnect_barrier(tmp_path: Path) -> None:
    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger
    from ua_kernel.ports.agent_state import AgentProtocol1WorkBridgeHandle

    storage = _make_storage(tmp_path)
    fake_blobs: Any = object()
    fake_reader: Any = object()
    fake_barrier: Any = object()

    async def _noop_task_request(_decoded: Any, _replay: Any) -> Any:
        return None

    bridge = create_agent_protocol1_work_bridge(
        team_id="team_p2a",
        agent_id="worker_1",
        outbox_repository=Protocol1DurableOutboxRepository(storage),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope="agent:team_p2a:worker_1"),
        js=lambda: None,
        owner_scope="host:team_p2a:rt_1",
        identity_provider=lambda: (_ for _ in ()).throw(RuntimeError("not joined")),
        on_task_request=_noop_task_request,
        blob_store=fake_blobs,
        team_view_reader_provider=lambda: fake_reader,
    )
    handle: AgentProtocol1WorkBridgeHandle = bridge
    assert handle.blob_store is fake_blobs
    with pytest.raises(AttributeError):
        bridge.blob_store = object()  # type: ignore[misc]
    assert handle.outbox is not None
    with pytest.raises(AttributeError):
        bridge.outbox = object()  # type: ignore[misc]
    assert handle.current_team_view_reader() is fake_reader
    assert not hasattr(bridge, "_current_team_view_reader")
    assert handle.reconnect_barrier is None
    handle.attach_reconnect_barrier(fake_barrier)
    assert handle.reconnect_barrier is fake_barrier
    with pytest.raises(AttributeError):
        bridge.reconnect_barrier = object()  # type: ignore[misc]


def test_build_agent_protocol1_work_bridge_wires_context_and_outbound_live(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge

    fake_blobs: Any = object()
    monkeypatch.setattr(
        "custom_agents.agent_requests.blob_store_for_host",
        lambda host, team: fake_blobs,
    )
    agent, host = _make_agent_and_host(tmp_path, is_lead=False, named_agent_type="coder")
    bridge = build_agent_protocol1_work_bridge(
        agent,
        host,
        inbox_ready=lambda: None,
        on_admitted=lambda: None,
        clock=lambda: NOW,
    )
    assert bridge.blob_store is fake_blobs
    assert bridge.outbox is not None
    assert bridge.reconnect_barrier is not None
    assert bridge.custody_coordinator is not None
