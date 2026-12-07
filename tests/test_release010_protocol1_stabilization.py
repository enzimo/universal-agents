"""Regression tests for Release 0.10 Protocol 1 stabilization defects (A1.1-A1.4)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence
from uuid import uuid4

import pytest

from custom_agents.agent_requests import configure_process_host
from custom_agents.protocol1_delegation import build_delegated_task_request_body
from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
from custom_agents.task_manager import TaskManager
from custom_agents.team_view_reader import TeamViewReader
from custom_messages.wire.frame import body_model
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from custom_transport.protocol1.team_agents import TeamAgents
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import TeamCustodyRepository
from team_services.custody import TeamCustodyService
from team_services.team_view import TeamViewWriter
from tests.test_phase4_team_view import _setup_writer_env

TEAM_ID = "team_r010_stab"
INSTALL_ID = "inst_r010_stab"
NOW = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)


def _sqlite_settings(tmp_path: Path, name: str = "stab.db") -> StorageSettings:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


class _NoopTeamView:
    async def sync_record(self, _record: Any, *, now: datetime) -> None:
        return None


def _make_request_delivery(
    *,
    body: dict[str, Any],
    cert_roles: Sequence[str],
    issuer_agent: Optional[str],
    session_role: Optional[str],
    runtime: str = "lead-host-1",
    now: datetime = NOW,
) -> DurableDelivery:
    msg_id = str(uuid4())
    session = (
        SimpleNamespace(
            agent_role=session_role,
            agent=issuer_agent,
            runtime=runtime,
            session=f"sess_{issuer_agent or 'none'}",
        )
        if session_role is not None
        else None
    )
    verified = SimpleNamespace(
        frame=SimpleNamespace(
            kind="task.request",
            message_id=msg_id,
            causation_id=str(uuid4()),
            issuer=SimpleNamespace(runtime=runtime, agent=issuer_agent),
            audience=SimpleNamespace(target="team_services", id=TEAM_ID),
        ),
        raw={"body": body},
        certificate=SimpleNamespace(roles=tuple(cert_roles)),
        session=session,
        authority=None,
    )
    admission = ReplayAdmission(
        receiver_scope=f"team~{TEAM_ID}",
        installation=INSTALL_ID,
        runtime=runtime,
        membership_epoch=1,
        message_id=msg_id,
        kind="task.request",
        frame_digest=f"dig_{msg_id}",
        idempotency_key=f"ik_{msg_id}",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(days=7),
    )
    return DurableDelivery(
        verified=verified,  # type: ignore[arg-type]
        admission=admission,
        message=SimpleNamespace(),
        stored_at=now,
        arrived_on=f"ua.v1.{INSTALL_ID}.{TEAM_ID}.work.team",
    )


# ---------------------------------------------------------------------------
# A1.1: Colocated worker session on lead_host cert cannot send sideways requests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_topology",
    ["hub_and_spoke", "all_peers"],
    ids=["hub_and_spoke", "all_peers"],
)
async def test_a1_1_colocated_worker_on_lead_host_cert_cannot_send_sideways_task_request(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    requested_topology: str,
) -> None:
    """A1.1 / C03 Option (a): worker sessions sharing a lead_host cert are refused for agent-replying
    task.request copies across all topologies, while the actual lead session succeeds."""

    repo = TeamCustodyRepository(_sqlite_settings(tmp_path, "a1_1.db"))
    svc = TeamCustodyService(
        team_id=TEAM_ID,
        repository=repo,
        team_view=_NoopTeamView(),  # type: ignore[arg-type]
        outbox_fn=lambda: None,
        installation_fn=lambda: INSTALL_ID,
        clock=lambda: NOW,
    )

    adapter, _ = body_model("task.request")

    # 1. Colocated worker session sharing the lead_host certificate attempts sideways delegation.
    sideways_body = build_delegated_task_request_body(
        task_id="sub_sideways_1",
        target_kind="agent",
        target_id="worker_b",
        instructions="Handle this sideways task directly.",
        root_task_id="root_1",
        parent_task_id="sub_worker_a",
        reply_target="agent",
        reply_id="worker_a",
        topology=requested_topology,
    )
    adapter.validate_python(sideways_body)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(DeliveryRefused) as exc_info:
            await svc.handle_task_request_copy(
                _make_request_delivery(
                    body=sideways_body,
                    cert_roles=("lead_host",),
                    issuer_agent="worker_a",
                    session_role="worker",
                )
            )
    assert exc_info.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_ID, "sub_sideways_1") is None
    assert any(
        "event=team_custody_request_requester_refused" in rec.message
        and "session_role=worker" in rec.message
        and "issuer_agent=worker_a" in rec.message
        for rec in caplog.records
    )

    # 2. Same lead_host cert with missing session (session=None) is also refused.
    no_session_body = build_delegated_task_request_body(
        task_id="sub_no_session_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Missing session role.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
    )
    with pytest.raises(DeliveryRefused) as no_sess_exc:
        await svc.handle_task_request_copy(
            _make_request_delivery(
                body=no_session_body,
                cert_roles=("lead_host",),
                issuer_agent="lead_1",
                session_role=None,
            )
        )
    assert no_sess_exc.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_ID, "sub_no_session_1") is None

    # 3. Lead session attempting to spoof another agent as requester_id is refused.
    spoof_body = build_delegated_task_request_body(
        task_id="sub_spoof_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Spoofed requester.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="worker_a",
    )
    with pytest.raises(DeliveryRefused) as spoof_exc:
        await svc.handle_task_request_copy(
            _make_request_delivery(
                body=spoof_body,
                cert_roles=("lead_host",),
                issuer_agent="lead_1",
                session_role="lead",
            )
        )
    assert spoof_exc.value.reason == "edge_not_allowed"
    assert repo.get(TEAM_ID, "sub_spoof_1") is None

    # 4. Authenticated lead session on lead_host cert succeeds and records queued custody.
    lead_body = build_delegated_task_request_body(
        task_id="sub_lead_ok_1",
        target_kind="pool",
        target_id="Researcher",
        instructions="Legitimate lead delegation.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
    )
    adapter.validate_python(lead_body)
    status = await svc.handle_task_request_copy(
        _make_request_delivery(
            body=lead_body,
            cert_roles=("lead_host",),
            issuer_agent="lead_1",
            session_role="lead",
        )
    )
    assert status is ReplayStatus.NEW
    stored = repo.get(TEAM_ID, "sub_lead_ok_1")
    assert stored is not None
    assert stored.requester_target == "agent"
    assert stored.requester_id == "lead_1"


# ---------------------------------------------------------------------------
# A1.3: Worker allowed_topologies reads live TeamViewReader without TeamAgents.snapshot()
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a1_3_worker_allowed_topologies_reads_live_team_view_without_fallback_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A1.3: _resolve_allowed_topologies reads TeamViewReader.snapshot().topologies instead of
    calling missing TeamAgents.snapshot(), so live team-view updates reach running workers with
    zero protocol1_allowed_topologies_fallback warnings."""

    env = _setup_writer_env(tmp_path)
    records = env["records"]
    clock = env["clock"]
    team = env["writer"]._team_id

    reader = TeamViewReader(
        team,
        records_fn=lambda: records,
        trust_fn=lambda: env["trust"],
        clock=clock,
        liveness_interval_seconds=10.0,
    )
    # Construct a real TeamAgents instance (which has no .snapshot() method) and attach it
    # to the process host so any regression back to agent_requests.team_view().snapshot() fails.
    team_agents = TeamAgents(SimpleNamespace(clock=clock), team)
    team_agents.ready.set()
    assert not hasattr(team_agents, "snapshot")

    tm = TaskManager(storage_settings=_sqlite_settings(tmp_path, "worker_topo.db"))
    tm.set_owner_identity("worker_topo_1", "Worker", team, "Researcher")

    host = SimpleNamespace(
        team=team,
        profile=SimpleNamespace(runtime="worker-host-1"),
        host=None,
        team_agents=team_agents,
        team_view_reader=reader,
    )
    agent = SimpleNamespace(
        id="worker_topo_1",
        team_id=team,
        is_team_lead=False,
        named_agent_type="Researcher",
        task_manager=tm,
        instance_config_path=None,
        _logger=logging.getLogger("test.a1_3"),
    )

    configure_process_host(host)
    stop = asyncio.Event()
    watch_task = asyncio.create_task(reader.run(None, stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), timeout=2.0)

        bridge = build_agent_protocol1_work_bridge(
            agent,
            host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=clock,
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            # Before any topologies entry is published, falls back cleanly to configured default.
            assert bridge._current_allowed_topologies() == ("hub_and_spoke",)

            # Publish a live topologies update expanding allowed topologies.
            writer_expanded = TeamViewWriter(
                team_id=team,
                records_fn=lambda: records,
                repository=env["custody_repo"],
                clock=clock,
                allowed_topologies=("hub_and_spoke", "all_peers"),
                default_topology="hub_and_spoke",
            )
            assert await writer_expanded.sync_topologies(now=clock(), force=True) is True
            for _ in range(40):
                if bridge._current_allowed_topologies() == ("hub_and_spoke", "all_peers"):
                    break
                await asyncio.sleep(0.02)
            assert bridge._current_allowed_topologies() == ("hub_and_spoke", "all_peers")

            # Narrow allowed topologies back live while the worker is still running.
            writer_narrowed = TeamViewWriter(
                team_id=team,
                records_fn=lambda: records,
                repository=env["custody_repo"],
                clock=clock,
                allowed_topologies=("hub_and_spoke", "same_type_peers"),
                default_topology="hub_and_spoke",
            )
            assert await writer_narrowed.sync_topologies(now=clock() + timedelta(seconds=1), force=True) is True
            for _ in range(40):
                if bridge._current_allowed_topologies() == ("hub_and_spoke", "same_type_peers"):
                    break
                await asyncio.sleep(0.02)
            assert bridge._current_allowed_topologies() == ("hub_and_spoke", "same_type_peers")

            # Also verify when team_view_reader is absent (only TeamAgents present): no crash or warning.
            host.team_view_reader = None
            assert bridge._current_allowed_topologies() == ("hub_and_spoke",)

        fallback_warnings = [
            rec for rec in caplog.records if "protocol1_allowed_topologies_fallback" in rec.message
        ]
        assert fallback_warnings == []
    finally:
        stop.set()
        await asyncio.wait_for(watch_task, timeout=2.0)
        configure_process_host(None)
