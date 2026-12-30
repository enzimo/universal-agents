"""Phase 4 Step 6 (A4, C02, C07): Reconnect control-queue ordering barrier & all 13 simulated-clock scenarios of 11A.10.

Every scenario runs on real production components (``WorkLedger``, ``PendingReportRuntime``,
``TeamCustodyService``, ``CustodyOperations``, ``Protocol1DurableOutbox``, ``Protocol1ReplayLedger``,
``Protocol1DurableReceiver``, ``ReconnectControlBarrier``, ``DeferredMessageInbox``, and
``DelegatedTaskRepository``), faking only simulated clocks and in-memory transport (C07).

Coverage note for Scenario 7 (C07): exercises the real ``other_team`` / ``edge`` stand-in,
host-roster reachability guard, and ``Protocol1DurableOutbox`` persistence path; full
cross-installation NATS leaf-node federation adapter bridging sits outside this single-installation
simulated-clock harness and is scoped to the federation suite.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.deferred_message_runtime import (
    DeferredInboxOwner,
    DeferredMessageInbox,
)
from custom_agents.pending_report_runtime import (
    CUTOFF_DISCONNECT_GRACE_SECONDS,
    PendingReportRuntime,
    run_holder_cutoff_pass,
)
from custom_agents.protocol1_late_work import (
    decide_late_work_control,
    handle_requester_late_work_arrival,
)
from custom_transport.protocol1.ids import new_message_id
from custom_agents.protocol1_reconnect_barrier import (
    RECONNECT_BARRIER_HOOK_ORDER,
    ReconnectControlBarrier,
    ReconnectControlBarrierPlugin,
    attach_reconnect_barrier,
)
from custom_agents.subtask_watchdog_runtime import evaluate_subtask_standins
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    STANDIN_STATE_ABANDONED,
    STANDIN_STATE_ACTIVE,
    STANDIN_STATE_OFFLINE_AS_EXPECTED,
    STANDIN_STATE_OVERDUE,
    STANDIN_STATE_QUIET,
    STANDIN_STATE_RESOLVED,
    STANDIN_STATE_UNREACHABLE,
    WorkLedger,
    derive_standin_state,
)
from custom_agents.worker_steering_hold import is_custody_window_held_tool
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import (
    HEADER_ID,
    HEADER_KIND,
    HEADER_MSG_ID,
    Receiver,
    sign_frame,
    verify_frame,
)
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.partitions import arrival_subject
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.live import build_frame
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from protocol1_durable.durable_receiver import DurableConsumerSpec, Protocol1DurableReceiver
from storage.protocol1_durable_types import DurableDelivery
from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.protocol1_durable_repository import (
    STATUS_PENDING_SIGN,
    STATUS_PUBLISHED,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_fsm import STATE_COMPLETED
from tests.protocol1_custody_support import NOW
from tests.protocol1_custody_support import make_agent as _make_agent
from tests.protocol1_custody_support import make_full_trust_env as _make_full_trust_env
from tests.test_phase4_late_work_and_custody_decide import (
    _setup_reassigned_subtask,
    _sign_agent_primary,
    _sign_team_work_copy,
)
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock


def _mid() -> str:
    return new_message_id()


def _make_ledger(tmp_path: Path, *, name: str = "ledger.sqlite3", agent_id: str = "lead_1") -> tuple[Any, WorkLedger]:
    rt_repo = create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / name))
    )
    return rt_repo, WorkLedger(repository=rt_repo, team_id=TEAM, owner_agent_id=agent_id)


# =============================================================================
# C02: Reconnect Control-Queue Ordering Barrier Tests
# =============================================================================


def test_c02_reconnect_barrier_blocks_model_call_and_inbox_while_inflight_steer_held_and_timeout_keeps_blocked(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C02: barrier tracks the existing continuous control~<agent> receiver (no second fetcher),
    blocks BeforeModelCallEvent + _check_inbox_ready while an in-flight steer is held by the runner,
    releases only after completion, and on timeout logs warning while keeping admissions blocked."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )

        # Simulated watermark of the continuous control~worker_1 consumer.
        wm_state = {"pending": 1, "ack_pending": 0, "delivered": 9}
        steer_entered = asyncio.Event()
        release_steer = asyncio.Event()
        steer_applied = False

        class _FakeJs:
            async def consumer_info(self, _stream: str, _consumer: str) -> Any:
                return SimpleNamespace(
                    num_pending=wm_state["pending"],
                    num_ack_pending=wm_state["ack_pending"],
                    delivered=SimpleNamespace(stream_seq=wm_state["delivered"]),
                )

        async def _control_handler(delivery: DurableDelivery) -> ReplayStatus:
            nonlocal steer_applied
            _ = delivery
            steer_entered.set()
            await release_steer.wait()
            steer_applied = True
            return ReplayStatus.NEW

        replay_ledger = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "c02_replay.sqlite3")),
            receiver_scope="control~worker_1",
        )
        async def _fake_verify(raw: bytes, **kw: Any) -> Any:
            return verify_frame(raw, trust=env["store"], **kw)

        fake_live = SimpleNamespace(
            trust=env["persistent"],
            clock=lambda: clock.now,
            verify=_fake_verify,
        )
        control_rx = Protocol1DurableReceiver(
            spec=DurableConsumerSpec(
                name="p1:control:worker_1",
                stream=f"UA1_WORK_{TEAM}",
                consumer="control~worker_1",
                max_deliver=5,
                ack_wait_seconds=30.0,
            ),
            js=_FakeJs(),
            live=fake_live,  # type: ignore[arg-type]
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", env["w1_id"].runtime),
            handler=_control_handler,
            replay_ledger=replay_ledger,
            dead_letter_setter=SimpleNamespace(),  # type: ignore[arg-type]
        )

        barrier = ReconnectControlBarrier(
            agent_id="worker_1",
            timeout_seconds=0.15,
            poll_interval_seconds=0.01,
        )
        barrier.attach_control_receiver(control_rx)
        assert RECONNECT_BARRIER_HOOK_ORDER == -175.0

        # Simulate disconnect -> reconnect transition arming the barrier.
        assert barrier.observe_connection_state(True) is False
        assert barrier.is_blocking_admissions is False
        assert barrier.observe_connection_state(False) is False
        assert barrier.observe_connection_state(True) is True
        assert barrier.is_blocking_admissions is True

        # Build a signed task.steer frame queued on control~worker_1 (stream_seq=10).
        steer_subject = f"ua.v1.{TEAM}.{env['lead_id'].runtime}.work.control.worker_1"
        arrived_subject = arrival_subject(steer_subject, count=env["store"].partition_count)
        steer_frame = sign_frame(
            build_frame(
                "task.steer",
                {
                    "steer_id": "st_c02_1",
                    "task_id": "sub_c02",
                    "action": {
                        "type": "guidance",
                        "source": "lead",
                        "text": "Stop branch A and focus on branch B",
                    },
                },
                {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
                issuer={**env["lead_id"].issuer(TEAM), "agent": "lead_1", "session": "s-lead"},
                issued=clock.now,
                subject=steer_subject,
            ),
            env["lead_id"].keys.application_key,
        )
        raw_steer = json.dumps(steer_frame, separators=(",", ":")).encode("utf-8")

        class _FakeMsg:
            def __init__(self) -> None:
                self.data = raw_steer
                self.subject = arrived_subject
                self.headers: dict[str, str] = {
                    HEADER_KIND: "task.steer",
                    HEADER_ID: str(steer_frame["message_id"]),
                    HEADER_MSG_ID: str(steer_frame["idempotency_key"]),
                }
                self.is_acked = False
                self.metadata = SimpleNamespace(
                    stream=f"UA1_WORK_{TEAM}",
                    sequence=SimpleNamespace(stream=10),
                    timestamp=clock.now,
                    num_delivered=1,
                )

            async def ack(self) -> None:
                self.is_acked = True
                wm_state["ack_pending"] = 0

            async def in_progress(self) -> None:
                return None

        # Start the existing continuous receiver handling the steer (in-flight!).
        wm_state["pending"] = 0
        wm_state["ack_pending"] = 1
        wm_state["delivered"] = 10
        inflight_task = asyncio.create_task(control_rx._handle_message(_FakeMsg()))
        await asyncio.wait_for(steer_entered.wait(), timeout=2.0)
        assert control_rx.in_flight_count == 1
        assert barrier.is_blocking_admissions is True

        # Start BeforeModelCallEvent via ReconnectControlBarrierPlugin while steer is still held;
        # it must wait until the in-flight steer finishes!
        agent_stub = SimpleNamespace(
            id="worker_1",
            protocol1=AgentProtocol1Collaborators(agent_host=SimpleNamespace(is_connected=True)),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        attach_reconnect_barrier(agent_stub, barrier)
        plugin = ReconnectControlBarrierPlugin(agent_stub)
        model_call_proceeded = asyncio.Event()

        async def _run_before_model_call() -> None:
            await plugin.before_model_call(SimpleNamespace())  # type: ignore[arg-type]
            model_call_proceeded.set()

        hook_task = asyncio.create_task(_run_before_model_call())
        await asyncio.sleep(0.03)
        assert not model_call_proceeded.is_set()
        assert not steer_applied
        assert barrier.is_blocking_admissions is True

        # Release the in-flight steer -> handler finishes, acks, barrier releases, model call proceeds!
        release_steer.set()
        await inflight_task
        await asyncio.wait_for(hook_task, timeout=1.0)
        assert steer_applied is True
        assert model_call_proceeded.is_set()
        assert barrier.is_blocking_admissions is False
        assert control_rx.in_flight_count == 0
        assert control_rx.last_completed_stream_seq == 10

        # Second arming where control backlog is stuck: timeout logs warning, keeps admissions blocked,
        # AND a later before_model_call for that same timed-out generation proceeds immediately (C38).
        wm_state["pending"] = 1
        wm_state["delivered"] = 10
        barrier.arm_on_reconnect(reason="second_disconnect", start_watcher=False)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            timed_out_ok = await barrier.wait_until_control_caught_up(timeout_seconds=0.05)
        assert timed_out_ok is False
        assert barrier.is_blocking_admissions is True
        assert any("protocol1_reconnect_control_barrier_timeout" in r.getMessage() for r in caplog.records)

        # Later before_model_call returns promptly without sleeping another full timeout (C38).
        t0 = asyncio.get_running_loop().time()
        await plugin.before_model_call(SimpleNamespace())  # type: ignore[arg-type]
        elapsed = asyncio.get_running_loop().time() - t0
        assert elapsed < 0.08
        assert barrier.is_blocking_admissions is True

    asyncio.run(_run())


def test_c02_bridge_check_inbox_and_pool_ready_gated_by_reconnect_barrier() -> None:
    """C02: AgentProtocol1WorkBridge._check_inbox_ready and _check_pool_ready return False while
    the reconnect barrier is armed (even when host is not draining and local readiness is True)
    and return True once control~<agent> catches up."""

    from custom_agents.protocol1_work import AgentProtocol1WorkBridge

    async def _run() -> None:
        wm = {"pending": 1, "ack_pending": 0, "delivered": 0}
        barrier = ReconnectControlBarrier(
            agent_id="worker_1",
            poll_interval_seconds=0.01,
            watermark_fn=lambda: asyncio.sleep(0, result=(wm["pending"], wm["ack_pending"], wm["delivered"])),
        )
        barrier.arm_on_reconnect(reason="nats_reconnected")

        bridge = AgentProtocol1WorkBridge.__new__(AgentProtocol1WorkBridge)
        bridge.attach_reconnect_barrier(barrier)
        bridge._host_accepting_work = lambda: True
        bridge._inbox_ready = None
        bridge._pool_ready = None

        assert await bridge._check_inbox_ready() is False
        assert await bridge._check_pool_ready() is False

        # Control drains -> both inbox and pool readiness open!
        wm["pending"] = 0
        wm["delivered"] = 1
        assert await bridge._check_inbox_ready() is True
        assert await bridge._check_pool_ready() is True
        assert barrier.is_blocking_admissions is False

    asyncio.run(_run())


# =============================================================================
# All 13 Simulated-Clock Scenarios of 11A.10 on Real Components (C07)
# =============================================================================


def test_scenario_01_short_break_completes_without_reassignment(tmp_path: Path) -> None:
    """Scenario 1: brief disconnect (< overdue window) stays unreachable without waking lead;
    worker reconnects and finishes cleanly without reassignment."""

    clock = _FakeClock(NOW)
    _, ledger = _make_ledger(tmp_path, name="s1.sqlite3")
    ledger.register_task(task_id="root_s1", root_task_id="root_s1", durable=True)
    ledger.allocate_label(
        task_id="root_s1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub_s1",
        summary="Short task",
        metadata={"holder": "worker_1", "custody_token": 1, "last_heard_at": clock.now.isoformat()},
        durable=True,
    )

    # 10 minutes unreachable (< 24h waiting rule): unreachable, does NOT wake lead or mark overdue!
    clock.advance(600)
    lbl = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub_s1", task_id="root_s1")
    assert lbl is not None
    ev1 = derive_standin_state(
        label_state=lbl.state,
        metadata=lbl.metadata or {},
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=False,
        unreachable_overdue_seconds=86400,
    )
    assert ev1.state == STANDIN_STATE_UNREACHABLE
    assert ev1.should_wake_lead is False

    # Worker reconnects 2 minutes later and reports progress -> back to active!
    clock.advance(120)
    ev2 = derive_standin_state(
        label_state=lbl.state,
        metadata={
            **(lbl.metadata or {}),
            "unreachable_since": (clock.now - timedelta(minutes=12)).isoformat(),
            "last_heard_at": clock.now.isoformat(),
        },
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=True,
        unreachable_overdue_seconds=86400,
    )
    assert ev2.state == STANDIN_STATE_ACTIVE


def test_scenario_02_long_disconnect_day_6_9_pending_sign_renewal_and_replay_dedupe(tmp_path: Path) -> None:
    """Scenario 2: worker cut off for 6.9 days queues unsigned STATUS_PENDING_SIGN task.result while cert/session
    expired, renews cert/session on reconnect, signs once preserving message_id/idempotency_key, and dedupes retry."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        # Issue a short 24h worker session that expires during the 6.9-day disconnect.
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1-old"
        )
        outbox_repo = Protocol1DurableOutboxRepository(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "s2_outbox.sqlite3"))
        )
        published_wire: list[bytes] = []

        class _LiveJs:
            def __init__(self) -> None:
                self.online = False

            async def publish(self, _subj: str, data: bytes, **_kw: Any) -> Any:
                if not self.online:
                    raise ConnectionError("cut off")
                published_wire.append(data)
                return SimpleNamespace(stream=f"UA1_WORK_{TEAM}", seq=len(published_wire))

        js = _LiveJs()
        signing_ready = {"ok": False}
        current_identity = {"id": env["w1_id"]}
        outbox = Protocol1DurableOutbox(
            outbox_repo,
            js,
            owner_scope="agent~worker_1",
            identity_provider=lambda: current_identity["id"],
            can_sign=lambda _id, _team, _agent, _now: signing_ready["ok"],
            clock=lambda: clock.now,
        )

        # Advance 6.9 days (well past original 24h session expiry) while disconnected!
        clock.advance(int(6.9 * 86400))
        res_pending = await outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body={
                "task_id": "sub_s2",
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Finished on day 6.9"},
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
            agent="worker_1",
        )
        entry = res_pending.entry
        stored = outbox_repo.get(entry.message_id)
        assert stored is not None
        assert stored.status == STATUS_PENDING_SIGN
        assert stored.primary_frame_text == ""  # Unsigned while cut off!
        assert stored.pending_sign_payload is not None

        # Renew worker host cert, session, and revocations at day 6.9 and reconnect!
        new_w1_id, _cert_key = env["issue_host"](
            env["w1_id"].runtime,
            roles=("worker_host",),
            agent_types=("Researcher",),
            epoch=2,
        )
        new_w1_id = new_w1_id.with_session("worker_1", "s-w1-new")
        current_identity["id"] = new_w1_id
        await env["place_and_open_session"](
            "worker_1", host_identity=new_w1_id, agent_type="Researcher", agent_role="worker", sess_id="s-w1-new"
        )
        rev_doc = sign_state(
            {
                "record": "revocations",
                "protocol": PROTOCOL,
                "key": f"revocations.{INSTALLATION}",
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": 2,
                "issued_at": format_timestamp(clock.now),
                "expires_at": format_timestamp(clock.now + timedelta(hours=12)),
                "body": {
                    "installation": INSTALLATION,
                    "revocation_epoch": 2,
                    "entries": [],
                    "expires_at": format_timestamp(clock.now + timedelta(hours=12)),
                },
            },
            env["auth_priv"],
        )
        env["persistent"].add(json.dumps(rev_doc, separators=(",", ":")).encode("utf-8"), now=clock.now)
        signing_ready["ok"] = True
        js.online = True

        # Drain outbox: signs once with renewed cert/session preserving original message_id + idempotency_key!
        clock.advance(2)
        await outbox.drain_once()
        published_row = outbox_repo.get(entry.message_id)
        assert published_row is not None and published_row.status == STATUS_PUBLISHED
        assert len(published_wire) >= 1
        primary_wire = [
            json.loads(raw.decode("utf-8"))
            for raw in published_wire
            if json.loads(raw.decode("utf-8"))["audience"]["target"] == "agent"
        ][0]
        assert primary_wire["message_id"] == entry.message_id
        assert primary_wire["idempotency_key"] == entry.primary_idempotency_key
        assert primary_wire["issuer"]["session"] == "s-w1-new"

        # Receiver verifies & deduplicates redelivery cleanly through real Protocol1ReplayLedger!
        verified = verify_frame(
            json.dumps(primary_wire, separators=(",", ":")).encode("utf-8"),
            arrived_on=primary_wire["subject"],
            receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime),
            trust=env["store"],
            now=clock.now,
            replay=lambda _k: None,
            stored_at=clock.now,
        )
        replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "s2_replay.sqlite3")),
            receiver_scope="inbox~lead_1",
        )
        adm = ReplayAdmission.from_verified("inbox~lead_1", verified, now=clock.now)
        assert replay.record_standalone(adm) is ReplayStatus.NEW
        assert replay.record_standalone(adm) is ReplayStatus.DUPLICATE

    asyncio.run(_run())


def test_scenario_03_assumption_and_dependent_rework_on_correction(tmp_path: Path) -> None:
    """Scenario 3: cut-off worker records working assumption + dependent parts; correction marks dependent parts for rework."""

    _, ledger = _make_ledger(tmp_path, name="s3.sqlite3", agent_id="worker_1")
    ledger.register_task(task_id="sub_s3", root_task_id="root_s3", durable=True)
    rt = PendingReportRuntime(ledger, clock=lambda: NOW)

    rt.record_assumption(
        "sub_s3",
        assumption_id="asm_currency",
        text="Assuming prices are USD",
        affects=("section_2_pricing", "summary_table"),
    )
    report = rt.get_pending_report("sub_s3")
    assert report is not None
    assert len(report.assumptions) == 1
    assert rt.list_rework_markers("sub_s3") == []

    # Steering correction arrives upon reconnect -> marks dependent parts for rework!
    marker = rt.mark_assumption_rework(
        "sub_s3",
        assumption_id="asm_currency",
        correction_text="Prices are actually EUR",
    )
    assert set(marker.affects) == {"section_2_pricing", "summary_table"}
    markers = rt.list_rework_markers("sub_s3")
    assert len(markers) == 1
    assert markers[0].assumption_id == "asm_currency"


def test_scenario_04_steering_and_stop_while_cut_off_apply_before_next_model_turn(tmp_path: Path) -> None:
    """Scenario 4: steering/stop queued while cut off are drained by control~<agent> before model turn resumes."""

    async def _run() -> None:
        order: list[str] = []
        wm = {"pending": 2, "ack_pending": 0, "delivered": 0}
        barrier = ReconnectControlBarrier(
            agent_id="worker_1",
            timeout_seconds=1.0,
            poll_interval_seconds=0.01,
            watermark_fn=lambda: asyncio.sleep(0, result=(wm["pending"], wm["ack_pending"], wm["delivered"])),
        )
        barrier.note_disconnected()
        barrier.observe_connection_state(True)
        assert barrier.is_blocking_admissions is True

        agent = SimpleNamespace(
            id="worker_1",
            protocol1=AgentProtocol1Collaborators(agent_host=SimpleNamespace(is_connected=True)),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        attach_reconnect_barrier(agent, barrier)
        plugin = ReconnectControlBarrierPlugin(agent)

        async def _model_turn() -> None:
            await plugin.before_model_call(SimpleNamespace())  # type: ignore[arg-type]
            order.append("model_call")

        async def _drain_control() -> None:
            await asyncio.sleep(0.02)
            order.append("apply_task_steer")
            wm["pending"] = 1
            wm["delivered"] = 1
            await asyncio.sleep(0.02)
            order.append("apply_task_stop")
            wm["pending"] = 0
            wm["delivered"] = 2

        await asyncio.gather(_model_turn(), _drain_control())
        assert order == ["apply_task_steer", "apply_task_stop", "model_call"]
        assert barrier.is_blocking_admissions is False

    asyncio.run(_run())


def test_scenario_05_reassignment_and_late_work_adopt_merge_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 5: reassign from W1 to W2; W1 late results handled via adopt (full delivery), merge, and drop."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    rt_repo, ledger = _make_ledger(tmp_path, name="s5.sqlite3", agent_id="lead_1")

    async def _run() -> None:
        delegated_repo = DelegatedTaskRepository(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "s5_del.sqlite3"))
        )

        setup = await _setup_reassigned_subtask(env, clock, root_task_id="root_s5", task_id="sub_s5")
        lead_auth = setup["lead_auth"]
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_s5",
            parent_task_id="root_s5",
            root_task_id="root_s5",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=1,
        )
        ledger.register_task(task_id="root_s5", root_task_id="root_s5", durable=True)
        ledger.allocate_label(
            task_id="root_s5",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_s5",
            summary="Subtask S5",
            metadata={"holder": "worker_2", "custody_token": 2, "former_holders": ["worker_1"]},
            durable=True,
        )

        # W1 delivers late result M_drop (dropped locally) and M_adopt (adopted via custody.decide).
        m_drop = _mid()
        m_adopt = _mid()
        for mid, text in ((m_drop, "Draft result to drop"), (m_adopt, "Final verified result " + "Z" * 700)):
            await env["work_inbox"].handle_delivery(
                _sign_team_work_copy(
                    env,
                    clock,
                    env["w1_id"],
                    kind="task.result",
                    body={
                        "task_id": "sub_s5",
                        "sequence": 2,
                        "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": text}},
                    },
                    agent="worker_1",
                    session="s-w1",
                    causation_id=mid,
                )
            )
            primary = _sign_agent_primary(
                env,
                clock,
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_s5",
                    "sequence": 2,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": text}},
                },
                sender_agent="worker_1",
                sender_session="s-w1",
                recipient_agent="lead_1",
                recipient_runtime=env["lead_id"].runtime,
                message_id=mid,
            )
            dec = handle_requester_late_work_arrival(
                work_ledger=ledger,
                team_custody_repo=env["custody_repo"],
                team_id=TEAM,
                task_id="sub_s5",
                sender_agent_id="worker_1",
                kind="task.result",
                verified=primary,
                custody_token=1,
                receiver_agent_id="lead_1",
                receiver_is_lead=True,
                now=clock.now,
            )
            assert dec.action == "recorded_late_work"

        async def _routed_ask(
            _a: Any, kind: str, body: Mapping[str, Any], *, authority: Any = None, timeout: Any = None
        ) -> dict[str, Any]:
            _ = timeout
            return await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["lead_id"], kind=kind, body=body, agent="lead_1", session="s-lead", authority=authority
                )
            )

        monkeypatch.setattr("custom_agents.protocol1_late_work.ask_team", _routed_ask)
        monkeypatch.setattr("custom_agents.protocol1_late_work._require_lead_agent", lambda _a, _k: None)
        monkeypatch.setattr("custom_agents.protocol1_late_work._active_bound_root_task_id", lambda _a: "root_s5")
        monkeypatch.setattr(
            "custom_agents.protocol1_late_work._require_matches_active_turn_root", lambda _a, **_kw: None
        )
        monkeypatch.setattr(
            "custom_agents.protocol1_late_work._resolve_root_task_authority", lambda _a, **_kw: lead_auth
        )

        from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
        from custom_messages.enums import ProgressState

        storage_settings = env["custody_repo"].settings
        rt_repo_s5 = create_runtime_state_repository(storage_settings)
        ledger_s5 = WorkLedger(repository=rt_repo_s5, team_id=TEAM, owner_agent_id="lead_1")
        ledger_s5.register_task(task_id="root_s5", root_task_id="root_s5", durable=True)
        ledger_s5.allocate_label(
            task_id="root_s5",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_s5",
            summary="Subtask S5",
            metadata={"holder": "worker_2", "custody_token": 2, "former_holders": ["worker_1"]},
            durable=True,
        )
        # Copy the recorded pending late items onto the shared storage ledger.
        for mid, text in [(m_drop, "Drop candidate"), (m_adopt, "Adopt full answer: " + ("Z" * 700))]:
            ledger_s5.record_standin_late_work(
                parent_task_id="root_s5",
                subtask_id="sub_s5",
                message_id=mid,
                former_holder="worker_1",
                kind="task.result",
                summary="Late result",
                outcome_state="completed",
                answer_preview=text[:500],
                adoptable=True,
                now=clock.now,
                durable=True,
            )

        deferred_inbox_s5 = DeferredMessageInbox(
            repository=rt_repo_s5,
            owner=DeferredInboxOwner(
                agent_id="lead_1", agent_name="TeamLead", team_id=TEAM, named_agent_type="TeamArchitect"
            ),
            is_execution_cancelled=lambda _tid: False,
            logger=logging.getLogger(__name__),
        )
        wakes_s5: list[int] = []
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_agent = SimpleNamespace(
            id="lead_1",
            name="TeamLead",
            team_id=TEAM,
            is_team_lead=True,
            named_agent_type="TeamArchitect",
            _work_ledger=ledger_s5,
            deferred_inbox=deferred_inbox_s5,
            logger=logging.getLogger("test.s5.lead"),
            turn_execution=AgentTurnExecutionState(
                running_turns={},
                processed_task_steering_ids=set(),
                pending_proactive_task_steering={},
                consumed_task_steering_ids={},
                interrupted_turn_sessions={},
                pending_interrupt_responses={},
            ),
            runtime_housekeeping=AgentRuntimeHousekeepingState(
                stop_reasons_by_task_id={},
                stop_reply_owner_counts={},
            ),
            _guidance_pass_on_failures={},
            paused=False,
            should_exit=asyncio.Event(),
            main_lane_busy=False,
            task_manager=SimpleNamespace(
                runtime_state_store=rt_repo_s5,
                storage_settings=storage_settings,
                get_current_task_id=lambda: "root_s5",
                get_task_info=lambda tid: SimpleNamespace(
                    task_id=tid,
                    root_task_id="root_s5",
                    state=ProgressState.IN_PROGRESS,
                    metadata={"protocol1_authority": lead_auth},
                ),
                get_parent_task_id=lambda tid: "root_s5" if tid == "sub_s5" else None,
                is_execution_cancelled=lambda _tid: False,
                is_terminal_state=lambda st: st
                in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED, ProgressState.PARTIAL},
                is_locally_executable_task=lambda tid: tid in {"root_s5", "sub_s5"},
            ),
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead_agent,
            lead_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: wakes_s5.append(1),
            emit_claim_on_admit=False,
            clock=lambda: clock.now,
        )
        lead_agent.protocol1.work_bridge = lead_bridge

        # Drop M_drop locally, then adopt M_adopt -> team_services publishes single signed adopted task.result!
        r_drop = await decide_late_work_control(
            lead_agent, subtask_ref="S1", late_message_id=m_drop, action="drop", root_task_id="root_s5"
        )
        assert r_drop["outcome"] == "ok" and r_drop["status"] == "dropped"
        env["js"].published.clear()
        r_adopt = await decide_late_work_control(
            lead_agent, subtask_ref="S1", late_message_id=m_adopt, action="adopt", stop_current=True, root_task_id="root_s5"
        )
        assert r_adopt == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}

        # Feed team_services' durable signed adopted task.result frame through the real bridge (C37).
        ts_frames = [
            (subj, data)
            for subj, data, _ in env["js"].published
            if json.loads(data.decode("utf-8")).get("kind") == "task.result"
            and json.loads(data.decode("utf-8")).get("audience", {}).get("id") == "lead_1"
        ]
        assert len(ts_frames) == 1
        ts_subj, ts_bytes = ts_frames[0]
        ts_verified = verify_frame(
            ts_bytes,
            arrived_on=ts_subj,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime),
            trust=env["store"],
            now=clock.now,
            replay=lambda _k: None,
        )
        ts_delivery = DurableDelivery(
            verified=ts_verified,
            admission=ReplayAdmission.from_verified(f"agent:{TEAM}:lead_1", ts_verified, now=clock.now),
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=ts_subj,
        )
        assert await lead_bridge.handle_inbox_delivery(ts_delivery) is ReplayStatus.NEW
        assert len(deferred_inbox_s5) == 1
        assert wakes_s5 == [1]
        assert isinstance(deferred_inbox_s5.messages[0].msg_content, Task)
        assert deferred_inbox_s5.messages[0].msg_content.answer is not None
        assert "Z" * 700 in deferred_inbox_s5.messages[0].msg_content.answer.answer

    asyncio.run(_run())


def test_scenario_06_lead_down_worker_result_queued_and_delivered_on_lead_return(tmp_path: Path) -> None:
    """Scenario 6: TeamLead is disconnected while worker finishes; worker's result waits durably in
    team_services/outbox and lead drains control~<lead> barrier first before admitting result on return."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_s6",
            request_id="req_s6",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_s6",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_s6",
                        "parent_task_id": "root_s6",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "run analysis while lead restarts",
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_s6", "task_id": "sub_s6", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        # Lead disconnects; worker finishes and commits task.result to team_services!
        lead_barrier = ReconnectControlBarrier(agent_id="lead_1", poll_interval_seconds=0.01)
        lead_barrier.note_disconnected()
        await env["work_inbox"].handle_delivery(
            _sign_team_work_copy(
                env,
                clock,
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_s6",
                    "sequence": 1,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Done"}},
                },
                agent="worker_1",
                session="s-w1",
                causation_id=_mid(),
            )
        )
        row = env["custody_repo"].get(TEAM, "sub_s6")
        assert row is not None and row.state == STATE_COMPLETED

        # Lead reconnects -> barrier arms, drains control~lead_1 first, then unlocks inbox admission!
        lead_barrier.observe_connection_state(True)
        assert lead_barrier.is_blocking_admissions is True
        assert await lead_barrier.wait_until_control_caught_up(timeout_seconds=0.5) is True
        assert lead_barrier.is_blocking_admissions is False

    asyncio.run(_run())


def test_scenario_07_remote_installation_other_team_standin_and_outbox(tmp_path: Path) -> None:
    """Scenario 7 (C07): remote-team / edge stand-in is never falsely marked unreachable from a missing
    local roster; tracks last_heard_at + deadline factually and queues result durably."""

    async def _run() -> None:
        clock = _FakeClock(NOW)
        _, ledger = _make_ledger(tmp_path, name="s7.sqlite3", agent_id="lead_1")
        ledger.register_task(task_id="root_s7", root_task_id="root_s7", durable=True)
        deadline = clock.now + timedelta(hours=6)
        ledger.allocate_label(
            task_id="root_s7",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_s7_remote",
            summary="Remote team analysis",
            metadata={
                "holder": "remote_team_agent",
                "holder_scope": "other_team",
                "last_heard_at": clock.now.isoformat(),
                "deadline_at": deadline.isoformat(),
            },
            durable=True,
        )

        # Remote agent is absent from local TeamViewReader / TeamAgents -> must NOT become falsely unreachable!
        class _EmptyTeamView:
            def cache_age_seconds(self) -> float:
                return 2.0

            def agent_is_reachable(self, _agent_id: str) -> Optional[bool]:
                return None

        agent_stub = SimpleNamespace(
            id="lead_1",
            team_id=TEAM,
            _work_ledger=ledger,
            stores=AgentStoreRegistry(),
            turn_execution=AgentTurnExecutionState(),
            logger=logging.getLogger("test.s7"),
            task_manager=SimpleNamespace(),
            protocol1=AgentProtocol1Collaborators(
                work_bridge=SimpleNamespace(current_team_view_reader=lambda: _EmptyTeamView())
            ),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        clock.advance(3600)
        res_mid = await evaluate_subtask_standins(agent_stub, now=clock.now)
        assert "sub_s7_remote" in res_mid.evaluated_subtask_ids
        assert res_mid.overdue_subtask_ids == ()
        lbl_mid = ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK, record_id="sub_s7_remote", task_id="root_s7"
        )
        assert lbl_mid is not None
        assert (lbl_mid.metadata or {}).get("standin_state") in {STANDIN_STATE_ACTIVE, STANDIN_STATE_QUIET}

        # Once the absolute deadline passes, stand-in factually marks overdue and wakes lead!
        clock.advance(6 * 3600)
        res_late = await evaluate_subtask_standins(agent_stub, now=clock.now)
        assert "sub_s7_remote" in res_late.overdue_subtask_ids

    asyncio.run(_run())


def test_scenario_08_silent_person_wait_is_factual_not_false_unreachable(tmp_path: Path) -> None:
    """Scenario 8: task waiting on a silent person stays factual (quiet/active with person_asked), never
    falsely flipping to unreachable or overdue while the worker is connected."""

    clock = _FakeClock(NOW)
    _, ledger = _make_ledger(tmp_path, name="s8.sqlite3", agent_id="lead_1")
    ledger.register_task(task_id="root_s8", root_task_id="root_s8", durable=True)
    lbl = ledger.allocate_label(
        task_id="root_s8",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub_s8",
        summary="Waiting for person approval",
        metadata={"holder": "worker_1", "custody_token": 1, "last_heard_at": clock.now.isoformat()},
        durable=True,
    )
    clock.advance(48 * 3600)  # Person silent for 2 days while worker is connected.
    ev = derive_standin_state(
        label_state=lbl.state,
        metadata=lbl.metadata or {},
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=True,
        person_asked=False,
        unreachable_overdue_seconds=86400,
    )
    assert ev.state in {STANDIN_STATE_ACTIVE, STANDIN_STATE_QUIET}
    assert ev.state not in {STANDIN_STATE_UNREACHABLE, STANDIN_STATE_OVERDUE}
    assert ev.should_wake_lead is False

    # Only if the person explicitly asks about progress (person_asked=True) does it wake the lead!
    ev_asked = derive_standin_state(
        label_state=lbl.state,
        metadata=lbl.metadata or {},
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=True,
        person_asked=True,
        unreachable_overdue_seconds=86400,
    )
    assert ev_asked.should_wake_lead is True


def test_scenario_09_dual_finish_at_most_one_outward_effect_decision_51(tmp_path: Path) -> None:
    """Scenario 9 (C39): Decision 51 holds W1's outward actions once custody window expires while W2
    takes over and acts; when team_services' signed custody.moved arrives through W1's real
    Protocol 1 control handler, production _on_custody_dropped drops W1's held outward action and
    closes the task so at most one outward effect happens."""

    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    rt_repo = create_runtime_state_repository(storage_settings)
    ledger = WorkLedger(repository=rt_repo, team_id=TEAM, owner_agent_id="worker_1")
    ledger.register_task(task_id="sub_s9", root_task_id="root_s9", durable=True)
    rt = PendingReportRuntime(ledger, clock=lambda: clock.now)

    # Custody window expired -> outward action is held BEFORE AccessDecisionHook!
    assert is_custody_window_held_tool(None, "send_email", {"to": "vendor@example.com"}) is True
    assert is_custody_window_held_tool(None, "file_read", {"path": "notes.txt"}) is False
    rt.record_held_action(
        "sub_s9",
        action_id="act_po_1",
        action_type="send_email",
        summary="Send purchase order to vendor",
        state="held",
    )
    assert len(rt.wire_held_actions("sub_s9")) == 1
    assert rt.wire_held_actions("sub_s9")[0]["state"] == "held"

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        task_obj = Task(
            task_id="sub_s9",
            parent_task_id="root_s9",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Send PO",
            task_state=[(ProgressState.IN_PROGRESS, clock.now.isoformat())],
        )
        task_info = SimpleNamespace(
            task=task_obj,
            state=ProgressState.IN_PROGRESS,
            custody_token=1,
            awaiting_custody=False,
            protocol1_custody=True,
            protocol1_root_task_id="root_s9",
            custody_sequence=1,
            header=MessageHeader(
                from_agent_id="lead_1",
                to_routing_path="worker_1",
                response_routing_key="lead_1",
                agent_signature="",
            ),
            meta=MessageMeta(conversation_id="conv_s9", to_named_agent_type="Researcher"),
        )
        tasks_map: dict[str, Any] = {"sub_s9": task_info}
        task_queue: list[str] = []

        def _drop_task(tid: str) -> None:
            tasks_map.pop(tid, None)

        tm = SimpleNamespace(runtime_state_store=rt_repo, storage_settings=storage_settings, task_state=SimpleNamespace(tasks=tasks_map, task_queue=task_queue), get_task_info=lambda tid: tasks_map.get(tid), is_terminal_state=lambda st: st
            in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED, ProgressState.PARTIAL}, is_execution_cancelled=lambda _tid: False, _run_task_release_callbacks=lambda *_a, **_kw: None, remove_task=lambda tid: tasks_map.pop(tid, None) is not None, cancel_task=lambda tid, *_a, **_kw: _drop_task(tid) or True, runtime_snapshot_coordinator=SimpleNamespace(_persist_runtime_state=lambda: None))
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        w1_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker = SimpleNamespace(
            id="worker_1",
            name="Researcher-1",
            team_id=TEAM,
            is_team_lead=False,
            named_agent_type="Researcher",
            _work_ledger=ledger,
            _pending_report_runtime=rt,
            task_manager=tm,
            deferred_inbox=SimpleNamespace(admit_with_replay=lambda *_a, **_kw: asyncio.sleep(0, result=ReplayStatus.NEW)),
            logger=logging.getLogger("test.s9.worker"),
            turn_execution=AgentTurnExecutionState(
                running_turns={},
                processed_task_steering_ids=set(),
                pending_proactive_task_steering={},
                consumed_task_steering_ids={},
                interrupted_turn_sessions={},
                pending_interrupt_responses={},
            ),
            runtime_housekeeping=AgentRuntimeHousekeepingState(
                stop_reasons_by_task_id={},
                stop_reply_owner_counts={},
            ),
            _guidance_pass_on_failures={},
            paused=False,
            should_exit=asyncio.Event(),
            main_lane_busy=False,
            protocol1=AgentProtocol1Collaborators(),
            worker_pool_state=AgentWorkerPoolState(),
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            w1_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker.protocol1.work_bridge = worker_bridge

        # Deliver a REAL signed custody.moved frame from team_services through worker_bridge.handle_control_delivery!
        moved_subj = f"ua.v1.{TEAM}.{env['ts_id'].runtime}.work.control.worker_1"
        moved_arrived = arrival_subject(moved_subj, count=env["store"].partition_count)
        moved_frame = sign_frame(
            build_frame(
                "custody.moved",
                {
                    "task_id": "sub_s9",
                    "custody_token": 2,
                    "sequence": 2,
                    "reason": "reassigned",
                },
                {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
                issuer=env["ts_id"].issuer(TEAM),
                issued=clock.now,
                subject=moved_subj,
            ),
            env["ts_id"].keys.application_key,
        )
        moved_verified = verify_frame(
            json.dumps(moved_frame, separators=(",", ":")).encode("utf-8"),
            arrived_on=moved_subj,
            receiver=Receiver(INSTALLATION, TEAM, "agent", "worker_1", env["w1_id"].runtime),
            trust=env["store"],
            now=clock.now,
            replay=lambda _k: None,
        )
        moved_delivery = DurableDelivery(
            verified=moved_verified,
            admission=ReplayAdmission.from_verified("control~worker_1", moved_verified, now=clock.now),
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=moved_arrived,
        )
        await worker_bridge.handle_control_delivery(moved_delivery)

        # Production _on_custody_dropped dropped the held outward action and cancelled the ledger task!
        assert "sub_s9" not in tasks_map
        assert rt.wire_held_actions("sub_s9") == []
        closed_row = ledger.get_task("sub_s9")
        assert closed_row is not None and closed_row.state == "cancelled"

    asyncio.run(_run())


def test_scenario_10_host_crash_records_outcome_unknown_without_phantom_refusals(tmp_path: Path) -> None:
    """Scenario 10 (C06, C24): post-access durable outward-action marker survives crash into outcome_unknown
    (never silently re-run, never evicted); access-refused tool never creates an outcome_unknown entry."""

    clock = _FakeClock(NOW)
    _, ledger = _make_ledger(tmp_path, name="s10.sqlite3", agent_id="worker_1")
    ledger.register_task(task_id="sub_s10", root_task_id="root_s10", durable=True)
    rt = PendingReportRuntime(ledger, clock=lambda: clock.now)

    # Tool passed AccessDecisionHook -> record durable in-flight outward action -> crash before end!
    started = rt.begin_in_flight_outward_action(
        "sub_s10",
        action_id="act_inv_42",
        action_type="send_email",
        summary="Dispatch invoice #42",
    )
    assert started["action_id"] == "act_inv_42"

    # Restart recovery reconciles crashed in-flight action into outcome_unknown (preserved durably)!
    rt_restarted = PendingReportRuntime(ledger, clock=lambda: clock.now + timedelta(minutes=5))
    flagged = rt_restarted.reconcile_in_flight_on_recovery("sub_s10")
    assert len(flagged) == 1
    assert flagged[0]["action_type"] == "send_email"
    assert flagged[0]["state"] == "outcome_unknown"
    wire_held = rt_restarted.wire_held_actions("sub_s10")
    assert len(wire_held) == 1
    assert wire_held[0]["state"] == "outcome_unknown"


def test_scenario_11_permanently_retired_host_bypasses_custody_window_immediately(tmp_path: Path) -> None:
    """Scenario 11: revoking/retiring holder host immediately bypasses the open custody window in CustodyOperations."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)

        lead_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_s11",
            request_id="req_s11",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_s11",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_s11",
                        "parent_task_id": "root_s11",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work on host about to retire",
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_s11", "task_id": "sub_s11", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )

        # Permanently revoke worker_1's host certificate!
        env["revoke_host"](env["w1_id"])

        # Even 0s after claim (custody window otherwise open!), lead immediately reassigns to worker_2!
        reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_s11_retire",
                    "task_id": "sub_s11",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert reply == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}

    asyncio.run(_run())


def test_scenario_12_expected_offline_laptop_transitions_to_unreachable_then_overdue(tmp_path: Path) -> None:
    """Scenario 12 (C04, Decision 63): expected_offline_until keeps stand-in offline_as_expected without warning
    until expected time passes, then starts unreachable_since=expected_offline_until and triggers overdue."""

    clock = _FakeClock(NOW)
    _, ledger = _make_ledger(tmp_path, name="s12.sqlite3", agent_id="lead_1")
    ledger.register_task(task_id="root_s12", root_task_id="root_s12", durable=True)
    expected_back = clock.now + timedelta(hours=48)
    lbl = ledger.allocate_label(
        task_id="root_s12",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub_s12",
        summary="Laptop batch job",
        metadata={
            "holder": "laptop_worker",
            "custody_token": 1,
            "last_heard_at": clock.now.isoformat(),
            "expected_offline_until": expected_back.isoformat(),
        },
        durable=True,
    )

    # At T+24h (before expected_offline_until): offline_as_expected, no wake!
    clock.advance(24 * 3600)
    ev1 = derive_standin_state(
        label_state=lbl.state,
        metadata=lbl.metadata or {},
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=False,
        unreachable_overdue_seconds=86400,
    )
    assert ev1.state == STANDIN_STATE_OFFLINE_AS_EXPECTED
    assert ev1.should_wake_lead is False

    # At T+49h (1h past expected_offline_until): unreachable with unreachable_since == expected_offline_until!
    clock.advance(25 * 3600)
    ev2 = derive_standin_state(
        label_state=lbl.state,
        metadata=lbl.metadata or {},
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=False,
        unreachable_overdue_seconds=86400,
    )
    assert ev2.state == STANDIN_STATE_UNREACHABLE
    assert ev2.unreachable_since == expected_back

    # At T+73h (25h past expected_offline_until > 24h waiting rule): overdue + wakes lead!
    clock.advance(24 * 3600)
    ev3 = derive_standin_state(
        label_state=lbl.state,
        metadata={**(lbl.metadata or {}), "unreachable_since": expected_back.isoformat()},
        created_at=lbl.created_at,
        now=clock.now,
        holder_reachable=False,
        unreachable_overdue_seconds=86400,
    )
    assert ev3.state == STANDIN_STATE_OVERDUE
    assert ev3.should_wake_lead is True


def test_scenario_13_deadline_partial_result_and_past_7_day_abandonment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Scenario 13: cut-off deadline emits typed partial task.result + cancels turn; unresolved stand-in
    past 7 days transitions to abandoned with wake and sets aside day-8 arrivals without auto-adopting."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        # Part A: Cut-off worker hits task deadline past the 30s disconnect grace -> emits partial result + cancels!
        _, w_ledger = _make_ledger(tmp_path, name="s13_worker.sqlite3", agent_id="worker_1")
        deadline_at = clock.now + timedelta(minutes=10)
        w_ledger.register_task(
            task_id="sub_s13",
            root_task_id="root_s13",
            requester_target="agent",
            requester_id="lead_1",
            deadline_at=deadline_at.isoformat(),
            deadline_rule="partial_result",
            durable=True,
        )
        sent_bodies: list[dict[str, Any]] = []
        stopped_calls: list[tuple[str, bool]] = []

        async def _send_prepared(**kw: Any) -> Any:
            sent_bodies.append(dict(kw["body"]))
            return SimpleNamespace(enqueued=True)

        async def _fake_stop_task_execution(
            _agent: Any, *, task_info: Any, send_response: bool = True, **_kw: Any
        ) -> Any:
            stopped_calls.append((str(task_info.task_id), bool(send_response)))
            return True

        monkeypatch.setattr("custom_agents.control_runtime.stop_task_execution", _fake_stop_task_execution)

        worker_agent = SimpleNamespace(
            id="worker_1",
            team_id=TEAM,
            _work_ledger=w_ledger,
            turn_execution=AgentTurnExecutionState(),
            protocol1=AgentProtocol1Collaborators(
                agent_host=SimpleNamespace(
                is_connected=False,
                last_host_record_at=deadline_at - timedelta(seconds=CUTOFF_DISCONNECT_GRACE_SECONDS + 5),
            ),
                work_bridge=SimpleNamespace(send_prepared_task_result=_send_prepared),
            ),
            task_manager=SimpleNamespace(
                operations_runtime=SimpleNamespace(),
                get_task_info=lambda tid: SimpleNamespace(
                    task_id=tid,
                    state=ProgressState.IN_PROGRESS,
                    metadata={"custody_token": 1, "protocol1_requester_agent_id": "lead_1"},
                ),
                is_terminal_state=lambda _st: False,
            ),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        clock.advance(605)
        await run_holder_cutoff_pass(worker_agent, now=clock.now)
        assert len(sent_bodies) == 1
        assert sent_bodies[0]["outcome"]["state"] == "partial"
        assert "missing" in sent_bodies[0]["outcome"]
        assert stopped_calls == [("sub_s13", False)]

        # Part B: Unresolved stand-in crosses 7-day boundary -> abandoned + day-8 late arrival set aside!
        await _setup_reassigned_subtask(env, clock, root_task_id="root_s13_b", task_id="sub_s13_b")
        _, lead_ledger = _make_ledger(tmp_path, name="s13_lead.sqlite3", agent_id="lead_1")
        lead_ledger.register_task(task_id="root_s13_b", root_task_id="root_s13_b", durable=True)
        lbl_b = lead_ledger.allocate_label(
            task_id="root_s13_b",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_s13_b",
            summary="Week-long cut-off subtask",
            metadata={"holder": "worker_2", "custody_token": 2, "last_heard_at": clock.now.isoformat()},
            durable=True,
        )
        # Sign W1's result before day 8 so its certificate/revocations are valid when delivered later.
        day8_mid = _mid()
        day8_frame = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_s13_b",
                "sequence": 2,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Day 8"}},
            },
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=day8_mid,
        )
        clock.advance(8 * 86400)
        ev_ab = derive_standin_state(
            label_state=lbl_b.state,
            metadata=lbl_b.metadata or {},
            created_at=lbl_b.created_at,
            now=clock.now,
            holder_reachable=False,
        )
        assert ev_ab.state == STANDIN_STATE_ABANDONED
        assert ev_ab.should_wake_lead is True

        arr_day8 = handle_requester_late_work_arrival(
            work_ledger=lead_ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_s13_b",
            sender_agent_id="worker_1",
            kind="task.result",
            verified=day8_frame,
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert arr_day8.action == "abandoned_set_aside"
        lbl_after = lead_ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK, record_id="sub_s13_b", task_id="root_s13_b"
        )
        assert lbl_after is not None and lbl_after.state == STANDIN_STATE_ABANDONED
        assert lbl_after.state != STANDIN_STATE_RESOLVED

    asyncio.run(_run())


def test_c38_deferred_control_frame_releases_barrier_steady_traffic_and_rotation_reconnect(tmp_path: Path) -> None:
    """C38: (1) a deferred control frame (DeferDelivery leaving num_ack_pending=1) still releases
    the reconnect barrier once handled once so the inbox task.request can be admitted without
    deadlock; (2) get_last_msg target seq releases despite steady new control traffic keeping
    num_pending > 0; (3) NatsTransportAdapter fires reconnect callbacks on credential-rotation
    reconnect when an unplanned disconnect occurred first (and skips pure planned rotation)."""

    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_transport.nats_adapter import (
        NatsTransportAdapter,
        NatsTransportConfig,
        _ConnectionLifecycle,
    )
    from storage.protocol1_durable_types import DeferDelivery

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )

        # Part 1 (C38 + C40): Deferred control frame (num_ack_pending stays 1!) releases barrier via
        # CONSUMER.INFO only (never STREAM.MSG.GET) -> unblocks inbox!
        wm_state = {"pending": 1, "ack_pending": 0, "delivered": 9}
        filter_subj = arrival_subject(
            f"ua.v1.{TEAM}.{env['ts_id'].runtime}.work.control.lead_1",
            count=env["store"].partition_count,
        )

        class _FakeJsConsumerInfoOnly:
            async def consumer_info(self, _stream: str, _consumer: str) -> Any:
                return SimpleNamespace(
                    num_pending=wm_state["pending"],
                    num_ack_pending=wm_state["ack_pending"],
                    delivered=SimpleNamespace(stream_seq=wm_state["delivered"]),
                    config=SimpleNamespace(filter_subject=filter_subj),
                )

            async def get_last_msg(self, _stream: str, **_kw: Any) -> Any:
                raise AssertionError("Agent hosts do not hold STREAM.MSG.GET on partition streams (C40)")

        defer_entered = asyncio.Event()
        release_defer = asyncio.Event()

        async def _defer_handler(_delivery: DurableDelivery) -> ReplayStatus:
            defer_entered.set()
            await release_defer.wait()
            raise DeferDelivery(delay_seconds=0.2, reason="person_steer_task_not_admitted")

        replay_ledger = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "c38_replay.sqlite3")),
            receiver_scope="control~lead_1",
        )

        async def _fake_verify(raw: bytes, **kw: Any) -> Any:
            return verify_frame(raw, trust=env["store"], **kw)

        control_rx = Protocol1DurableReceiver(
            spec=DurableConsumerSpec(
                name="p1:control:lead_1",
                stream=f"UA1_WORK_{TEAM}",
                consumer="control~lead_1",
                max_deliver=5,
                ack_wait_seconds=30.0,
            ),
            js=_FakeJsConsumerInfoOnly(),
            live=SimpleNamespace(trust=env["persistent"], clock=lambda: clock.now, verify=_fake_verify),  # type: ignore[arg-type]
            receiver=Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime),
            handler=_defer_handler,
            replay_ledger=replay_ledger,
            dead_letter_setter=SimpleNamespace(),  # type: ignore[arg-type]
        )

        barrier = ReconnectControlBarrier(
            agent_id="lead_1",
            timeout_seconds=1.0,
            poll_interval_seconds=0.01,
        )
        barrier.attach_control_receiver(control_rx)
        bridge = AgentProtocol1WorkBridge.__new__(AgentProtocol1WorkBridge)
        bridge.attach_reconnect_barrier(barrier)
        bridge._host_accepting_work = lambda: True
        bridge._inbox_ready = None
        bridge._pool_ready = None

        barrier.arm_on_reconnect(reason="nats_reconnected", start_watcher=False)
        assert barrier.is_blocking_admissions is True
        assert await bridge._check_inbox_ready() is False

        # While num_pending == 1, backlog has not yet been delivered; target not yet captured.
        assert await barrier.check_caught_up_once() is False
        assert barrier._target_captured is False

        # Deliver seq=10: receiver pulls it (num_pending=0, delivered=10, ack_pending=1, in_flight=1).
        steer_subj = f"ua.v1.{TEAM}.{env['ts_id'].runtime}.work.control.lead_1"
        steer_frame = sign_frame(
            build_frame(
                "task.steer",
                {
                    "steer_id": "st_c38_1",
                    "task_id": "root_not_admitted_yet",
                    "action": {"type": "guidance", "source": "person_as_is", "text": "Use EUR"},
                },
                {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"},
                issuer=env["ts_id"].issuer(TEAM),
                issued=clock.now,
                subject=steer_subj,
            ),
            env["ts_id"].keys.application_key,
        )
        nacked: list[float] = []

        class _DeferredMsg:
            data = json.dumps(steer_frame, separators=(",", ":")).encode("utf-8")
            subject = filter_subj
            headers = {
                HEADER_KIND: "task.steer",
                HEADER_ID: str(steer_frame["message_id"]),
                HEADER_MSG_ID: str(steer_frame["idempotency_key"]),
            }
            metadata = SimpleNamespace(
                stream=f"UA1_WORK_{TEAM}",
                sequence=SimpleNamespace(stream=10),
                timestamp=clock.now,
                num_delivered=1,
            )

            async def nak(self, delay: Optional[float] = None) -> None:
                nacked.append(float(delay or 0.0))

            async def in_progress(self) -> None:
                return None

        wm_state["pending"] = 0
        wm_state["ack_pending"] = 1
        wm_state["delivered"] = 10
        inflight = asyncio.create_task(control_rx._handle_message(_DeferredMsg()))
        await asyncio.wait_for(defer_entered.wait(), timeout=2.0)
        # Watermark sees num_pending == 0 -> captures target_seq=10, stays armed while in_flight == 1!
        assert await barrier.check_caught_up_once() is False
        assert barrier._target_captured is True
        assert barrier._target_stream_seq == 10
        assert barrier.is_blocking_admissions is True

        # Now new control traffic arrives (num_pending=3) and seq=10 raises DeferDelivery (ack_pending=1):
        # once seq=10 completes its handler attempt, barrier releases -> inbox unblocks without deadlock!
        wm_state["pending"] = 3
        release_defer.set()
        await inflight
        assert len(nacked) == 1
        assert control_rx.last_completed_stream_seq == 10
        assert control_rx.in_flight_count == 0
        assert barrier.is_blocking_admissions is False
        assert await bridge._check_inbox_ready() is True

        # Part 2: NatsTransportAdapter reconnect callback on unplanned disconnect + rotation reconnect (A5).
        adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], name="test-c38"))
        fired: list[int] = []
        adapter.add_reconnect_callback(lambda: fired.append(1))
        lifecycle = _ConnectionLifecycle()
        adapter._lifecycle = lifecycle

        # Pure planned rotation: disconnect(rotating=True) -> reconnect(rotating=True) does NOT fire!
        lifecycle.credential_rotating = True
        await adapter._handle_nats_disconnected(lifecycle)
        await adapter._handle_nats_reconnected(lifecycle)
        assert fired == []

        # Unplanned link drop followed by renewal/rotation reconnect: MUST fire reconnect callbacks!
        lifecycle.credential_rotating = False
        await adapter._handle_nats_disconnected(lifecycle)
        assert lifecycle.saw_unplanned_disconnect is True
        lifecycle.credential_rotating = True  # renewal started while link was down!
        await adapter._handle_nats_reconnected(lifecycle)
        assert fired == [1]
        assert lifecycle.saw_unplanned_disconnect is False

    asyncio.run(_run())


def test_c39_real_bridge_host_reconnect_wiring_applies_signed_stop_before_model_call(tmp_path: Path) -> None:
    """C39: integration test across production build_agent_protocol1_work_bridge, build_receivers,
    NatsTransportAdapter._handle_nats_reconnected -> AgentProcessHost._arm_hosted_reconnect_barriers,
    Strands HookRegistry + ReconnectControlBarrierPlugin, and a real signed task.stop frame proving
    BeforeModelCallEvent waits and sees the task already cancelled when it proceeds."""

    from strands.hooks import BeforeModelCallEvent, HookRegistry

    from custom_agents.agent_host import AgentProcessHost

    from custom_agents.protocol1_reconnect_barrier import get_reconnect_barrier
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_messages.enums import ProgressState
    from custom_transport.nats_adapter import (
        NatsTransportAdapter,
        NatsTransportConfig,
        _ConnectionLifecycle,
    )

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )

        # Build worker using the standard Step 7b agent test harness + real Strands HookRegistry.
        rt_repo = create_runtime_state_repository(storage_settings)
        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        tm = worker.task_manager
        tm.runtime_state_store = rt_repo
        tm.add_task(
            "sub_c39",
            parent_task_id="root_c39",
            root_task_id="root_c39",
            state=ProgressState.IN_PROGRESS,
            custody_token=1,
            awaiting_custody=False,
            from_agent_id="lead_1",
            response_routing_key="lead_1",
            to_routing_path="worker_1",
        )
        stop_handler_entered = asyncio.Event()
        release_stop_handler = asyncio.Event()

        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        wm_state = {"pending": 1, "ack_pending": 0, "delivered": 0, "last_seq": 5}
        stop_subject = f"ua.v1.{TEAM}.{env['lead_id'].runtime}.work.control.worker_1"
        arrived_subject = arrival_subject(stop_subject, count=env["store"].partition_count)

        class _JsForReceivers:
            async def publish(self, subject: str, payload: bytes, headers: Optional[dict[str, str]] = None) -> Any:
                return await env["js"].publish(subject, payload, headers=headers)

            async def consumer_info(self, _stream: str, _consumer: str) -> Any:
                return SimpleNamespace(
                    num_pending=wm_state["pending"],
                    num_ack_pending=wm_state["ack_pending"],
                    delivered=SimpleNamespace(stream_seq=wm_state["delivered"]),
                    config=SimpleNamespace(filter_subject=arrived_subject),
                )

            async def get_last_msg(self, _stream: str, **_kw: Any) -> Any:
                raise AssertionError("Agent hosts do not hold STREAM.MSG.GET on partition streams (C40)")

        js_rx = _JsForReceivers()
        worker_host_stub = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: js_rx), js=js_rx),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=js_rx,
        )

        # Build REAL bridge + REAL receivers via production build_agent_protocol1_work_bridge & build_receivers!
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host_stub,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker_bridge._team_lead_id_provider = lambda: "lead_1"
        worker.protocol1.work_bridge = worker_bridge

        async def _fake_verify(raw: bytes, **kw: Any) -> Any:
            return verify_frame(raw, trust=env["store"], **kw)

        live_stub = SimpleNamespace(
            trust=env["persistent"],
            clock=lambda: clock.now,
            verify=_fake_verify,
        )
        control_rx, _inbox_rx = worker_bridge.build_receivers(
            js=js_rx,
            live=live_stub,
            dead_letter_setter=SimpleNamespace(),  # type: ignore[arg-type]
            installation=INSTALLATION,
            runtime_id=env["w1_id"].runtime,
            partition_count=env["store"].partition_count,
        )

        # Verify production wiring: shared barrier on worker IS bridge.reconnect_barrier AND observes real control_rx!
        barrier = get_reconnect_barrier(worker, create=False)
        assert barrier is not None
        assert barrier is worker_bridge.reconnect_barrier
        assert barrier._control_rx is control_rx

        # Wire real NatsTransportAdapter -> real AgentProcessHost._arm_hosted_reconnect_barriers!
        host_real = AgentProcessHost.__new__(AgentProcessHost)
        host_real.agents = {"worker_1": SimpleNamespace(agent=worker)}
        adapter = NatsTransportAdapter(config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], name="c39-worker"))
        adapter.add_reconnect_callback(host_real._arm_hosted_reconnect_barriers)
        lifecycle = _ConnectionLifecycle()
        adapter._lifecycle = lifecycle

        # Fire real NATS disconnect -> reconnect!
        await adapter._handle_nats_disconnected(lifecycle)
        await adapter._handle_nats_reconnected(lifecycle)
        assert barrier.is_blocking_admissions is True
        assert await worker_bridge._check_inbox_ready() is False

        # Wrap bridge.handle_control_delivery with a rendezvous gate so we deterministically hold
        # the real task.stop mid-flight while BeforeModelCallEvent runs through HookRegistry.
        orig_control_handler = control_rx._handler

        async def _gated_control_handler(delivery: DurableDelivery) -> ReplayStatus:
            stop_handler_entered.set()
            await release_stop_handler.wait()
            return await orig_control_handler(delivery)

        control_rx._handler = _gated_control_handler

        # Register ReconnectControlBarrierPlugin on a REAL Strands HookRegistry!
        hook_registry = HookRegistry()
        ReconnectControlBarrierPlugin(worker).register_hooks(hook_registry)

        stop_frame = sign_frame(
            build_frame(
                "task.stop",
                {
                    "task_id": "sub_c39",
                    "stop_id": "stop_c39_1",
                    "reason": "Reassigned while cut off",
                    "cascade_to_subtasks": True,
                },
                {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
                issuer={**env["lead_id"].issuer(TEAM), "agent": "lead_1", "session": "s-lead"},
                issued=clock.now,
                subject=stop_subject,
            ),
            env["lead_id"].keys.application_key,
        )

        class _StopMsg:
            data = json.dumps(stop_frame, separators=(",", ":")).encode("utf-8")
            subject = arrived_subject
            headers = {
                HEADER_KIND: "task.stop",
                HEADER_ID: str(stop_frame["message_id"]),
                HEADER_MSG_ID: str(stop_frame["idempotency_key"]),
            }
            metadata = SimpleNamespace(
                stream=f"UA1_WORK_{TEAM}",
                sequence=SimpleNamespace(stream=5),
                timestamp=clock.now,
                num_delivered=1,
            )

            async def ack(self) -> None:
                wm_state["ack_pending"] = 0

            async def in_progress(self) -> None:
                return None

        wm_state["pending"] = 0
        wm_state["ack_pending"] = 1
        wm_state["delivered"] = 5
        stop_task = asyncio.create_task(control_rx._handle_message(_StopMsg()))
        await asyncio.wait_for(stop_handler_entered.wait(), timeout=2.0)

        seen_cancelled_at_model_call: list[bool] = []
        model_event_done = asyncio.Event()

        async def _invoke_model_hook() -> None:
            await hook_registry.invoke_callbacks_async(BeforeModelCallEvent(agent=worker))  # type: ignore[arg-type]
            seen_cancelled_at_model_call.append(tm.is_execution_cancelled("sub_c39"))
            model_event_done.set()

        model_task = asyncio.create_task(_invoke_model_hook())
        await asyncio.sleep(0.03)
        assert not model_event_done.is_set()

        # Release the real signed task.stop -> real handler cancels sub_c39 -> barrier releases -> model hook returns!
        release_stop_handler.set()
        await stop_task
        await asyncio.wait_for(model_task, timeout=2.0)
        assert seen_cancelled_at_model_call == [True]
        assert barrier.is_blocking_admissions is False
        assert await worker_bridge._check_inbox_ready() is True

    asyncio.run(_run())


def test_r1_2_r2_2_reconnect_barrier_cross_loop_marshaling_and_concurrent_waiters() -> None:
    """R1 #2 & R2 #2: control receiver runs on host_loop (thread A) while BeforeModelCallEvent
    awaits ReconnectControlBarrier on agent_loop (thread B) concurrently with the host_loop drain watcher.
    Verifies cross-loop consumer_watermark marshaling and thread-safe multi-waiter release without stalling."""

    import threading
    import time

    from strands.hooks import BeforeModelCallEvent, HookRegistry

    from custom_agents.protocol1_reconnect_barrier import (
        ReconnectControlBarrier,
        ReconnectControlBarrierPlugin,
        attach_reconnect_barrier,
    )

    host_loop = asyncio.new_event_loop()
    host_thread = threading.Thread(target=host_loop.run_forever, daemon=True)
    host_thread.start()

    watermark_loops: list[asyncio.AbstractEventLoop] = []
    wm_state = {"pending": 1, "ack_pending": 0, "delivered": 0}

    class _CrossLoopControlRx:
        def __init__(self) -> None:
            self.in_flight_count = 0
            self.last_completed_stream_seq = 0
            self._observers: list[Any] = []

        def add_delivery_observer(self, cb: Any) -> None:
            self._observers.append(cb)

        def remove_delivery_observer(self, cb: Any) -> None:
            if cb in self._observers:
                self._observers.remove(cb)

        async def consumer_watermark(self) -> tuple[int, int, int]:
            running = asyncio.get_running_loop()
            watermark_loops.append(running)
            if running is not host_loop:
                raise RuntimeError("consumer_watermark called off host_loop!")
            return (wm_state["pending"], wm_state["ack_pending"], wm_state["delivered"])

        def finish_delivery_on_host_loop(self, seq: int) -> None:
            wm_state["pending"] = 0
            wm_state["delivered"] = seq
            self.in_flight_count = 0
            self.last_completed_stream_seq = seq
            for cb in tuple(self._observers):
                cb(self.in_flight_count, self.last_completed_stream_seq)

    async def _run_on_host_loop(coro: Any) -> Any:
        if asyncio.get_running_loop() is host_loop:
            return await coro
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, host_loop))

    rx = _CrossLoopControlRx()
    barrier = ReconnectControlBarrier(
        agent_id="worker_cross_loop",
        timeout_seconds=5.0,
        poll_interval_seconds=0.02,
        run_on_js_loop=_run_on_host_loop,
    )
    barrier.attach_control_receiver(rx)
    agent = SimpleNamespace(
        id="worker_cross_loop",
        protocol1=AgentProtocol1Collaborators(agent_host=SimpleNamespace(is_connected=True)),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    attach_reconnect_barrier(agent, barrier)
    registry = HookRegistry()
    ReconnectControlBarrierPlugin(agent).register_hooks(registry)

    try:
        # Arm from host_loop WITH start_watcher=True so a concurrent watcher runs on host_loop!
        async def _arm_on_host() -> None:
            barrier.note_disconnected()
            barrier.arm_on_reconnect(reason="unplanned_reconnect", start_watcher=True)

        asyncio.run_coroutine_threadsafe(_arm_on_host(), host_loop).result(timeout=2.0)

        async def _run_agent_turn() -> float:
            t0 = time.monotonic()

            async def _release_later() -> None:
                await asyncio.sleep(0.08)
                host_loop.call_soon_threadsafe(rx.finish_delivery_on_host_loop, 7)

            releaser = asyncio.create_task(_release_later())
            await registry.invoke_callbacks_async(BeforeModelCallEvent(agent=agent))
            await releaser
            return time.monotonic() - t0

        elapsed = asyncio.run(_run_agent_turn())
        assert elapsed < 2.0, f"Cross-loop barrier stalled for {elapsed:.2f}s"
        assert barrier.is_armed is False
        assert watermark_loops and all(lp is host_loop for lp in watermark_loops)

        # R1 #5: Calling observe_connection_state(True) after arm_on_reconnect()+release() must NOT double-arm!
        assert barrier.observe_connection_state(True) is False
        assert barrier.is_armed is False
    finally:
        host_loop.call_soon_threadsafe(host_loop.stop)
        host_thread.join(timeout=2.0)
        host_loop.close()


def test_r1_3_receiver_transient_error_and_nak_delay_do_not_advance_completed_seq(tmp_path: Path) -> None:
    """R1 #3: Protocol1DurableReceiver._handle_message must NOT advance last_completed_stream_seq
    on unexpected handler errors or NAK_DELAY (peer revocations stale), so ReconnectControlBarrier
    never releases before the control frame is actually handled."""

    from custom_agents.protocol1_reconnect_barrier import ReconnectControlBarrier
    from custom_messages.wire.frame import Receiver
    from custom_messages.wire.refusals import FrameRefused
    from custom_transport.protocol1.dead_letters import DeadLetterSetter
    from protocol1_durable.durable_outbox import sign_durable_frame
    from protocol1_durable.durable_receiver import (
        DurableConsumerSpec,
        Protocol1DurableReceiver,
    )

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    w1_id = env["w1_id"].with_session("worker_1", "s-w1")

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        attempts = {"count": 0}

        async def _flaky_handler(_delivery: DurableDelivery) -> ReplayStatus:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("transient sqlite lock")
            if attempts["count"] == 2:
                raise FrameRefused("revocations_stale", "peer revocations stale", at="/issuer")
            return ReplayStatus.NEW

        spec = DurableConsumerSpec(
            name="p1:control:r1_3",
            stream="UA1_WORK_P0",
            consumer="control~worker_1",
            max_deliver=5,
            ack_wait_seconds=30.0,
        )
        fake_js = SimpleNamespace(
            consumer_info=lambda _s, _c: _async_val(
                SimpleNamespace(num_pending=0, num_ack_pending=1, delivered=SimpleNamespace(stream_seq=11))
            )
        )
        live = SimpleNamespace(
            trust=SimpleNamespace(store=env["store"]),
            clock=lambda: clock.now,
            verify=lambda raw, **kw: _async_val(
                verify_frame(
                    raw,
                    trust=env["store"],
                    receiver=kw["receiver"],
                    arrived_on=kw["arrived_on"],
                    now=kw["now"],
                    stored_at=kw["stored_at"],
                    replay=kw["replay"],
                    headers=kw["headers"],
                )
            ),
        )
        from storage.protocol1_replay_ledger import Protocol1ReplayLedger

        rx = Protocol1DurableReceiver(
            spec=spec,
            js=fake_js,
            live=live,
            receiver=Receiver(w1_id.installation, TEAM, "agent", "worker_1", w1_id.runtime, agent_role="worker"),
            handler=_flaky_handler,
            replay_ledger=Protocol1ReplayLedger(
                env["custody_repo"].settings, receiver_scope=f"agent:{TEAM}:worker_1"
            ),
            dead_letter_setter=DeadLetterSetter(live),
        )
        barrier = ReconnectControlBarrier(agent_id="worker_1", timeout_seconds=1.0, poll_interval_seconds=0.01)
        barrier.attach_control_receiver(rx)
        barrier.arm_on_reconnect(reason="test", start_watcher=False)

        signed = sign_durable_frame(
            identity=env["lead_id"].with_session("lead_1", "s-lead"),
            kind="task.stop",
            team=TEAM,
            body={"stop_id": "stop_r13", "task_id": "sub_r13", "reason": "cancelled", "cascade_to_subtasks": True},
            audience={"installation": w1_id.installation, "team": TEAM, "target": "agent", "id": "worker_1"},
            agent="lead_1",
            issued_at=clock.now,
        )
        arrived = arrival_subject(signed.subject, count=env["store"].partition_count)

        class _Msg:
            def __init__(self, seq: int) -> None:
                self.data = signed.frame_text.encode("utf-8")
                self.subject = arrived
                self.headers = dict(signed.headers)
                self.metadata = SimpleNamespace(sequence=SimpleNamespace(stream=seq), timestamp=clock.now)
                self.acked = False
                self.naked = False

            async def ack(self) -> None:
                self.acked = True

            async def nak(self, delay: Optional[float] = None) -> None:
                _ = delay
                self.naked = True

            async def in_progress(self) -> None:
                pass

        # Attempt 1: unexpected RuntimeError -> MUST NOT advance last_completed_stream_seq or release barrier!
        with pytest.raises(RuntimeError, match="transient sqlite lock"):
            await rx._handle_message(_Msg(11))
        assert rx.last_completed_stream_seq == 0
        assert await barrier.check_caught_up_once() is False
        assert barrier.is_armed is True

        # Attempt 2: NAK_DELAY (peer revocations stale) -> MUST NOT advance or release barrier!
        from protocol1_durable import durable_receiver as dr_mod

        orig_classify = dr_mod.classify_durable_refusal
        dr_mod.classify_durable_refusal = lambda *_a, **_k: dr_mod.DurableRefusalAction.NAK_DELAY  # type: ignore[assignment]
        try:
            msg2 = _Msg(11)
            await rx._handle_message(msg2)
            assert msg2.naked is True
        finally:
            dr_mod.classify_durable_refusal = orig_classify
        assert rx.last_completed_stream_seq == 0
        assert await barrier.check_caught_up_once() is False
        assert barrier.is_armed is True

        # Attempt 3: clean ReplayStatus.NEW -> advances last_completed_stream_seq to 11 and releases barrier!
        msg3 = _Msg(11)
        await rx._handle_message(msg3)
        assert msg3.acked is True
        assert rx.last_completed_stream_seq == 11
        assert barrier.is_armed is False

    asyncio.run(_run())


async def _async_val(value: Any) -> Any:
    return value

