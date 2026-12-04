"""Stopped-receiver observability on protocol 1 and final-delivery settlement helpers."""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from assistant_gateway.protocol1_work import GatewayProtocol1WorkBridge
from custom_agents.protocol1_work import AgentProtocol1WorkBridge
from custom_agents.status_findings import agent_status_findings
from custom_messages.contracts.status_v1 import StatusSeverity
from custom_transport.base import FetchPolicy
from custom_transport.dead_letters import StoppedReceiver
from custom_transport.nats_adapter import NatsTransportAdapter, NatsTransportConfig
from custom_transport.nats_pull import ENDED, RETURNED, PullRunner, return_or_end
from tests.test_nats_pull_delivery import _JsMessage, _Subscription

# -- Ending a message on its last delivery --------------------------------------------


@pytest.mark.asyncio
async def test_return_or_end_returns_early_and_terminates_last_delivery() -> None:
    early, last = _JsMessage("early", delivered=2), _JsMessage("last", delivered=5)

    assert await return_or_end(early, max_deliver=5) == RETURNED
    assert not early.terminated
    assert await return_or_end(last, max_deliver=5) == ENDED
    assert last.terminated


# -- A receive loop that stops --------------------------------------------------------


def _runner_that_reports(stopped: list) -> PullRunner:
    return PullRunner(
        name="mailbox",
        jetstream=None,
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=AsyncMock(),
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull"),
        on_stopped=lambda name, error: stopped.append((name, type(error).__name__ if error else None)),
    )


@pytest.mark.asyncio
async def test_a_loop_that_ends_on_its_own_is_reported_and_not_restarted(caplog) -> None:
    stopped: list = []
    runner = _runner_that_reports(stopped)

    async def broken() -> None:
        raise RuntimeError("a defect in the loop")

    task = asyncio.create_task(broken())
    await asyncio.gather(task, return_exceptions=True)
    with caplog.at_level(logging.ERROR, logger="test.pull"):
        runner._loop_done(task)

    assert stopped == [("mailbox", "RuntimeError")]
    assert any("event=nats_pull_loop_stopped" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_a_loop_asked_to_stop_is_not_reported() -> None:
    stopped: list = []
    runner = _runner_that_reports(stopped)
    runner._subscription = _Subscription([])
    runner._task = asyncio.create_task(runner._run())
    runner._task.add_done_callback(runner._loop_done)

    await asyncio.sleep(0.05)
    await runner.unsubscribe()
    await asyncio.sleep(0)

    assert stopped == []


def test_agents_and_the_gateway_show_a_stopped_receiver_as_a_problem() -> None:
    receiver = StoppedReceiver(subscription="mailbox", stopped_at=datetime.now(timezone.utc), error_type="KeyError")
    agent = SimpleNamespace(
        named_agent_type="TeamArchitect",
        name="Nova",
        team_id="team_t",
        is_team_lead=True,
        _memory_graph_degraded_reason="",
        _skill_catalog_runtime_state=SimpleNamespace(last_error=""),
        _strands_parts=SimpleNamespace(sync=SimpleNamespace(servers=SimpleNamespace(failures=lambda: {}))),
        team_comms=SimpleNamespace(nats_adapter=SimpleNamespace(stopped_receivers=lambda: (receiver,))),
    )

    [finding] = [item for item in agent_status_findings(agent) if item.finding_id.startswith("receiver_stopped")]

    assert finding.severity is StatusSeverity.PROBLEM
    assert finding.finding_id == "receiver_stopped:TeamArchitect (Nova):mailbox"
    assert "KeyError" in (finding.details or "")


@pytest.mark.asyncio
async def test_the_gateway_status_page_lists_its_own_stopped_receivers(tmp_path) -> None:
    from tests.test_status_page import _config, _page

    page = _page(_config(tmp_path))
    receiver = StoppedReceiver(subscription="gateway_responses", stopped_at=datetime.now(timezone.utc), error_type=None)
    page._stopped_receivers = lambda: (receiver,)

    report = await page.report()

    assert "receiver_stopped:Gateway:gateway_responses" in [finding.finding_id for finding in report.findings]


# -- Protocol 1 stopped-receiver wiring (A4, C02) ------------------------------------


@pytest.mark.asyncio
async def test_protocol1_gateway_bridge_reports_stopped_edge_receiver_to_status_page(tmp_path) -> None:
    from tests.test_status_page import _config, _page

    gw_config = GatewayInstanceConfig.create(
        instance_name="stopped_gw",
        instance_root=str(tmp_path / "gw"),
        team_id="team_t",
        timezone="UTC",
        manager_agent_id="lead_1",
    )
    runtime = NatsGatewayManagerRuntime.from_gateway_config(gw_config)
    bridge = GatewayProtocol1WorkBridge(
        team_id="team_t",
        edge_ids=("web",),
        outbox=SimpleNamespace(),
        replay_ledger=SimpleNamespace(receiver_scope="gateway:gw:team_t", lookup=lambda *_a, **_kw: None),
        projection=SimpleNamespace(),
        requests=SimpleNamespace(),
        manager_client=SimpleNamespace(),
        identity_provider=lambda: SimpleNamespace(),
        admin_targets_resolver=lambda: (),
        on_stopped=runtime.record_stopped_receiver,
    )
    [edge_rx] = bridge.build_edge_receivers(
        js=SimpleNamespace(),
        live=SimpleNamespace(),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="gateway",
    )

    async def boom() -> None:
        raise RuntimeError("edge receiver failed")

    task = asyncio.create_task(boom())
    await asyncio.gather(task, return_exceptions=True)
    edge_rx._runner._loop_done(task)

    stopped = runtime.stopped_receivers()
    assert len(stopped) == 1
    assert stopped[0].subscription == "p1:edge:team_t:web"
    assert stopped[0].error_type == "RuntimeError"

    page = _page(_config(tmp_path))
    page._stopped_receivers = runtime.stopped_receivers
    report = await page.report()
    assert "receiver_stopped:Gateway:p1:edge:team_t:web" in [finding.finding_id for finding in report.findings]


@pytest.mark.asyncio
async def test_protocol1_agent_bridge_reports_own_receivers_but_not_gone_agent_drains() -> None:
    adapter = NatsTransportAdapter(config=NatsTransportConfig(), team_id="team_t")
    bridge = AgentProtocol1WorkBridge(
        team_id="team_t",
        agent_id="worker_1",
        pool_agent_type="Researcher",
        outbox=SimpleNamespace(),
        replay_ledger=SimpleNamespace(receiver_scope="lead:team_t", lookup=lambda *_a, **_kw: None),
        identity_provider=lambda: SimpleNamespace(),
        on_task_request=AsyncMock(),
        on_stopped=adapter.record_stopped_receiver,
    )

    control_rx, inbox_rx = bridge.build_receivers(
        js=SimpleNamespace(),
        live=SimpleNamespace(),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="worker-host",
    )
    pool_rx = bridge.build_pool_receiver(
        js=SimpleNamespace(),
        live=SimpleNamespace(),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="worker-host",
    )
    assert pool_rx is not None
    assert control_rx._on_stopped == adapter.record_stopped_receiver
    assert inbox_rx._on_stopped == adapter.record_stopped_receiver
    assert pool_rx._on_stopped == adapter.record_stopped_receiver

    # Gone-agent drain pairs must NOT carry on_stopped so transient drain retries
    # never leave permanent stale Status-page problems (C02).
    gone_control_rx, gone_inbox_rx = bridge._build_pair(
        target_agent_id="gone_lead_0",
        js=SimpleNamespace(),
        live=SimpleNamespace(),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="worker-host",
        partition_count=96,
        taken_over=True,
    )
    assert gone_control_rx._on_stopped is None
    assert gone_inbox_rx._on_stopped is None

    async def boom() -> None:
        raise ValueError("pool loop died")

    task = asyncio.create_task(boom())
    await asyncio.gather(task, return_exceptions=True)
    pool_rx._runner._loop_done(task)

    agent = SimpleNamespace(
        named_agent_type="Researcher",
        name="Ada",
        team_id="team_t",
        is_team_lead=False,
        _memory_graph_degraded_reason="",
        _skill_catalog_runtime_state=SimpleNamespace(last_error=""),
        _strands_parts=SimpleNamespace(sync=SimpleNamespace(servers=SimpleNamespace(failures=lambda: {}))),
        team_comms=SimpleNamespace(nats_adapter=adapter),
    )
    findings = [item for item in agent_status_findings(agent) if item.finding_id.startswith("receiver_stopped")]
    assert len(findings) == 1
    assert findings[0].finding_id == "receiver_stopped:Researcher (Ada):p1:pool:team_t:Researcher:worker_1"
    assert "ValueError" in (findings[0].details or "")


def test_adapter_stopped_receivers_is_thread_safe() -> None:
    adapter = NatsTransportAdapter(config=NatsTransportConfig(), team_id="team_t")
    errors: list[BaseException] = []

    def writer(worker_idx: int) -> None:
        try:
            for item_idx in range(50):
                adapter.record_stopped_receiver(f"sub_{worker_idx}_{item_idx}", RuntimeError("boom"))
                _ = adapter.stopped_receivers()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(idx,)) for idx in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)

    assert errors == []
    assert len(adapter.stopped_receivers()) == 200


@pytest.mark.asyncio
async def test_production_gateway_and_agent_builders_wire_stopped_receiver_and_is_closing(
    tmp_path, monkeypatch
) -> None:
    """TST-5 + F2: Production wiring in gateway.py and agent_host.py wires on_stopped, on_started,
    and is_closing into real Protocol1DurableReceivers; a real PullRunner.start() loop crash
    surfaces on Status and clears when restarted."""
    from assistant_gateway.config import GatewayInstanceConfig
    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.store import GatewayStateStore
    from custom_agents import agent_host as agent_host_mod
    from custom_agents.task_manager import TaskManager
    from custom_transport.protocol1.durable_receiver import Protocol1DurableReceiver

    # 1. Production gateway builder path (UserGateway -> _attach_gateway_protocol1_work_bridge)
    config = GatewayInstanceConfig.create(
        instance_name="gw_stopped_test",
        instance_root=str(tmp_path / "gw"),
        team_id="team_gw_wire",
        timezone="UTC",
        manager_agent_id="lead_1",
    )
    gw_adapter = NatsTransportAdapter(config=NatsTransportConfig(), team_id="team_gw_wire")
    gw_message_host = SimpleNamespace(
        runtime_id="gateway-1",
        edge_ids_for_team=lambda _team: ("web",),
        observe_team=lambda _view: None,
        observe_team_tasks=lambda _view: None,
        attach_work_bridge=lambda _bridge: None,
        host=None,
    )
    gw_runtime = NatsGatewayManagerRuntime.from_gateway_config(
        config,
        adapter=gw_adapter,
        message_host=gw_message_host,
    )
    gw = UserGateway(
        config,
        output_sink=None,
        state_store=GatewayStateStore(str(tmp_path / "gw_state.db")),
        manager_runtime=gw_runtime,
    )
    bridge = gw.protocol1_work_bridge
    assert bridge is not None
    assert bridge._on_stopped == gw_runtime.record_stopped_receiver
    assert bridge._on_started == gw_runtime.clear_stopped_receiver
    assert bridge._is_closing is not None
    assert bridge._is_closing() is False

    class _CrashingSub:
        pending_msgs = 0

        async def fetch(self, batch: int, *, timeout: float) -> list[Any]:
            del batch, timeout
            raise BaseException("fatal loop crash")

        async def unsubscribe(self) -> None:
            return None

    class _BindJs:
        def __init__(self, sub: Any) -> None:
            self._sub = sub

        async def pull_subscribe_bind(self, *, durable: str, stream: str) -> Any:
            del durable, stream
            return self._sub

    edge_rx = bridge.build_edge_receivers(
        js=_BindJs(_CrashingSub()),
        live=SimpleNamespace(nc=None),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="gateway-1",
    )[0]
    assert edge_rx._on_stopped == gw_runtime.record_stopped_receiver
    assert edge_rx._on_started == gw_runtime.clear_stopped_receiver
    # Run the REAL PullRunner.start() loop and let it crash naturally (no private _loop_done call).
    await edge_rx.start()
    assert edge_rx.runner.task is not None
    with pytest.raises(BaseException, match="fatal loop crash"):
        await edge_rx.runner.task
    await asyncio.sleep(0)
    assert len(gw_runtime.stopped_receivers()) == 1
    assert gw_runtime.stopped_receivers()[0].subscription == edge_rx.spec.name

    # Restarting the receiver cleanly clears the stale stopped-receiver alert (F2 / CON-4).
    class _IdleSub:
        pending_msgs = 0

        async def fetch(self, batch: int, *, timeout: float) -> list[Any]:
            del batch, timeout
            await asyncio.sleep(60)
            return []

        async def unsubscribe(self) -> None:
            return None

    edge_rx_restarted = bridge.build_edge_receivers(
        js=_BindJs(_IdleSub()),
        live=SimpleNamespace(nc=None),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="gateway-1",
    )[0]
    await edge_rx_restarted.start()
    assert gw_runtime.stopped_receivers() == ()
    await edge_rx_restarted.stop()

    # Deliberate adapter close flips bridge._is_closing() True so PullRunner suppresses false alerts.
    await gw_adapter.close()
    assert bridge._is_closing() is True

    # 2. Production agent_host.attach_agent path
    agent_adapter = NatsTransportAdapter(config=NatsTransportConfig(), team_id="team_ag_wire")
    agent_adapter._nc = SimpleNamespace(is_connected=True, is_closed=False)
    captured_bridge: list[Any] = []

    fake_host = agent_host_mod.AgentProcessHost.__new__(agent_host_mod.AgentProcessHost)
    fake_host.team = "team_ag_wire"
    fake_host.layout = config.layout
    fake_host.loop = asyncio.get_running_loop()
    fake_host.profile = SimpleNamespace(runtime="lead-1")
    fake_host.host = None
    fake_host.worker_pools = None
    fake_host.ensure_work_outbox = lambda *_a, **_kw: SimpleNamespace(  # type: ignore[method-assign]
        run_drainer=AsyncMock(),
        wait_in_flight=AsyncMock(),
    )
    fake_host.attach = lambda _ag, **kwargs: captured_bridge.append(kwargs.get("work_bridge"))  # type: ignore[method-assign]
    fake_host.logger = logging.getLogger("test.agent_host_wire")
    monkeypatch.setattr(agent_host_mod, "process_host", lambda: fake_host)
    fake_agent = SimpleNamespace(
        id="lead_wire_1",
        team_id="team_ag_wire",
        named_agent_type="TeamArchitect",
        is_team_lead=True,
        _recovered_previous_agent_ids=(),
        deferred_inbox=SimpleNamespace(),
        task_manager=TaskManager(db_path=str(tmp_path / "ag_wire.db")),
        team_comms=SimpleNamespace(
            nats_adapter=agent_adapter,
            set_protocol1_outbound_dispatcher=lambda _fn: None,
        ),
        _logger=logging.getLogger("test.agent_wire"),
    )
    agent_host_mod.attach_agent(fake_agent, agent_adapter)
    assert len(captured_bridge) == 1
    ag_bridge = captured_bridge[0]
    assert ag_bridge._on_stopped == agent_adapter.record_stopped_receiver
    assert ag_bridge._on_started == agent_adapter.clear_stopped_receiver
    assert ag_bridge._is_closing is not None
    assert ag_bridge._is_closing() is False
    ctrl_rx, inbox_rx = ag_bridge.build_receivers(
        js=_BindJs(_IdleSub()),
        live=SimpleNamespace(nc=None),
        dead_letter_setter=AsyncMock(),
        installation="inst_1",
        runtime_id="lead-1",
    )
    assert isinstance(ctrl_rx, Protocol1DurableReceiver)
    assert isinstance(inbox_rx, Protocol1DurableReceiver)
    assert ctrl_rx._is_closing() is False
    await agent_adapter.close()
    assert ctrl_rx._is_closing() is True
    assert inbox_rx._is_closing() is True


@pytest.mark.asyncio
async def test_agent_bridge_stop_isolates_receiver_cancellation_and_errors(tmp_path) -> None:
    """F2 (CON-1): A failing or cancelled stop() on one receiver still marks and stops sibling receivers."""
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "iso.db")))
    bridge = AgentProtocol1WorkBridge(
        team_id="team_iso",
        agent_id="worker_iso",
        outbox=SimpleNamespace(
            run_drainer=AsyncMock(),
            wait_in_flight=AsyncMock(),
        ),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope="agent:team_iso:worker_iso"),
        identity_provider=lambda: SimpleNamespace(installation="inst_1", runtime="rt_1"),
        on_task_request=AsyncMock(),
        agent_role="worker",
        pool_agent_type="WebResearchAgent",
        owns_outbox_drainer=False,
    )

    events: list[str] = []

    class _FakeRx:
        def __init__(self, name: str, *, fail_exc: BaseException | None = None) -> None:
            self.spec = SimpleNamespace(name=name)
            self._fail_exc = fail_exc
            self.marked = False

        async def start(self) -> None:
            events.append(f"start:{self.spec.name}")

        def mark_stopping(self) -> None:
            self.marked = True
            events.append(f"mark:{self.spec.name}")

        async def stop(self) -> None:
            events.append(f"stop:{self.spec.name}")
            if self._fail_exc is not None:
                raise self._fail_exc

    ctrl_rx = _FakeRx("ctrl")
    inbox_rx = _FakeRx("inbox")
    pool_rx = _FakeRx("pool", fail_exc=RuntimeError("pool stop failed"))

    bridge.build_receivers = lambda **_kw: (ctrl_rx, inbox_rx)  # type: ignore[method-assign]
    bridge.build_pool_receiver = lambda **_kw: pool_rx  # type: ignore[method-assign]
    bridge.rearm_awaiting_tasks_if_ready = AsyncMock()  # type: ignore[method-assign]

    stop = asyncio.Event()
    fake_nc = SimpleNamespace(jetstream=lambda: SimpleNamespace())
    fake_host = SimpleNamespace(
        nc=fake_nc,
        live=SimpleNamespace(nc=fake_nc),
        identity=SimpleNamespace(installation="inst_1", runtime="rt_1"),
    )

    async def _trigger_stop() -> None:
        await asyncio.sleep(0.05)
        stop.set()

    trigger = asyncio.create_task(_trigger_stop())
    await bridge.run(fake_host, stop)
    await trigger

    assert ctrl_rx.marked and inbox_rx.marked and pool_rx.marked
    assert "stop:pool" in events
    assert "stop:inbox" in events
    assert "stop:ctrl" in events
    # All receivers are marked stopping BEFORE any stop() runs.
    assert max(events.index("mark:pool"), events.index("mark:inbox"), events.index("mark:ctrl")) < events.index("stop:pool")


@pytest.mark.asyncio
async def test_detach_agent_stops_host_when_owning_loop_exits_even_with_lingering_worker(
    monkeypatch,
) -> None:
    """F2 (CON-1): detach_agent stops the whole host when its owning loop exits even if len(host.agents) > 1."""
    from custom_agents import agent_host as agent_host_mod

    loop = asyncio.get_running_loop()
    host = agent_host_mod.AgentProcessHost.__new__(agent_host_mod.AgentProcessHost)
    host.loop = loop
    host.agents = {"lead_1": SimpleNamespace(), "worker_lingering": SimpleNamespace()}
    host.logger = logging.getLogger("test.detach")
    stop_mock = AsyncMock()
    close_mock = AsyncMock()
    host.stop = stop_mock  # type: ignore[method-assign]
    host._close = close_mock  # type: ignore[method-assign]
    monkeypatch.setattr(agent_host_mod, "process_host", lambda: host)

    lead = SimpleNamespace(id="lead_1", _runtime_loop=loop)
    await agent_host_mod.detach_agent(lead)
    stop_mock.assert_awaited_once()
    close_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_send_agent_outbound_fails_directly_when_bridge_declines_without_double_dispatch() -> None:
    """F10 (ARCH-02/F-02): send_agent_outbound raises directly when bridge declines instead of calling team_comms.send_message."""
    from custom_agents.protocol1_work import send_agent_outbound
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import TaskStatus
    from custom_messages.enums import MessageMetaType

    tc_send = AsyncMock()
    agent = SimpleNamespace(
        id="agent_1",
        team_id="team_1",
        _protocol1_work_bridge=SimpleNamespace(),
        team_comms=SimpleNamespace(send_message=tc_send),
    )
    env = MessageEnvelope(
        msg_content=TaskStatus(task_id="t1", status_type=MessageMetaType.REQUEST),
        msg_header=MessageHeader(from_agent_id="agent_1", to_routing_path="lead_1"),
        msg_meta=MessageMeta(),
    )
    with pytest.raises(RuntimeError, match="Protocol 1 outbound dispatcher declined"):
        await send_agent_outbound(agent, message=env, routing_key="lead_1")
    tc_send.assert_not_awaited()
