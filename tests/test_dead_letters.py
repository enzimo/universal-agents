"""Stopped-receiver observability on protocol 1 and final-delivery settlement helpers."""

from __future__ import annotations

import asyncio
import logging
import threading
from datetime import datetime, timezone
from types import SimpleNamespace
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
async def test_a_message_is_set_aside_only_on_its_last_delivery() -> None:
    set_aside = AsyncMock(return_value=True)
    early, last = _JsMessage("early", delivered=2), _JsMessage("last", delivered=5)

    assert await return_or_end(early, max_deliver=5, set_aside=set_aside) == RETURNED
    set_aside.assert_not_awaited()
    assert await return_or_end(last, max_deliver=5, set_aside=set_aside) == ENDED
    set_aside.assert_awaited_once()
    assert last.terminated


@pytest.mark.asyncio
async def test_a_message_still_ends_when_setting_it_aside_fails() -> None:
    last = _JsMessage("last", delivered=3)

    outcome = await return_or_end(last, max_deliver=3, set_aside=AsyncMock(side_effect=RuntimeError("down")))

    assert outcome == ENDED and last.terminated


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
