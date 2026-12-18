"""Live end-to-end operator-mode NATS 2.15.3 tests for Phase 4 Step 6: Cut-Off Work (A5, B3).

Runs real ``TeamWorkInbox`` + ``TeamCustodyService`` + ``StreamWithdrawalService`` +
``CustodyOperations`` (on ``svc.team``), ``Protocol1DurableOutbox``, ``Protocol1DurableReceiver``,
``ReconnectControlBarrier`` + ``ReconnectControlBarrierPlugin``, and
``AgentProtocol1WorkBridge`` against an isolated operator-mode ``nats-server`` (v2.15.3+)
with 96 partition mappings and generated role JWTs:

1. Verifies live ``nats-server`` binary is present and version >= 2.15.3 (fails loudly if not; never skips).
2. Sever worker NATS link -> ``Protocol1DurableOutbox`` queues unsigned ``STATUS_PENDING_SIGN``
   entries while cut off -> renew worker session & reconnect -> ``ReconnectControlBarrier``
   blocks ``BeforeModelCallEvent`` and inbox/pool admissions until queued ``control~<agent>``
   steering/stop frames apply, then re-signed outbox frames drain with preserved ``message_id``
   / ``idempotency_key`` and re-signed duplicates are dropped by ``Protocol1ReplayLedger``.
3. A5 late-work adoption & non-holder refusal: an unrelated non-holder ``task.result`` is refused
   with ``delivery.refused(not_holder)`` and creates no ``late_work``; after reassignment, former
   holder ``task.result`` is stored durably as ``late_work``, emits ``custody.moved`` +
   ``ledger.fact(late_work)`` without auto-adopting, and is adopted via live ``svc.team``
   ``custody.decide(adopt_late_work)`` which delivers ``team_services``' single signed adopted
   ``task.result`` (full >1,000-char answer + assumptions + updated ``custody_token``) into the
   lead's real ``DeferredMessageInbox``.
4. B3 rapid re-claim within 60 seconds: worker claims a pool task (``custody_token=1``),
   hands it back within 10s, and re-claims within 30s using a fresh ``claim_id`` -> receives
   ``custody.confirmed(custody_token=2)`` advancing ``custody_token`` cleanly.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import subprocess
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

from access_control.authority_verifier import (
    AuthorityTokenVerifier,
    use_process_verifier,
)
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.deferred_message_runtime import (
    DeferredInboxOwner,
    DeferredMessageInbox,
)
from custom_agents.protocol1_control_work import DecodedTaskSteer, DecodedTaskStop
from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
from custom_agents.protocol1_delegation import build_task_progress_body
from custom_agents.protocol1_reconnect_barrier import (
    ReconnectControlBarrier,
    ReconnectControlBarrierPlugin,
    attach_reconnect_barrier,
)
from custom_agents.protocol1_work import (
    DecodedProtocol1TaskRequest,
    build_agent_protocol1_work_bridge,
    create_agent_protocol1_work_bridge,
)
from custom_agents.work_ledger import LABEL_KIND_SUBTASK, WorkLedger
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.live import LiveHost, utc_now
from protocol1_durable.durable_outbox import (
    STATUS_PENDING_SIGN,
    Protocol1DurableOutbox,
)
from storage.config import SqliteStorageSettings, StorageSettings
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import (
    Protocol1ReplayLedger,
    ReplayAdmission,
    ReplayStatus,
)
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import STATE_CLAIMED, STATE_COMPLETED
from team_services.custody import CLOCK_SKEW_SECONDS, CONNECTED_CUSTODY_WINDOW_SECONDS
from team_services.sessions import SESSION_LIFETIME, session_key
from tests.test_live_delegation_custody import (
    ALICE_REF,
    LEAD_AGENT_ID,
    POOL_TYPE,
    WORKER1_AGENT_ID,
    WORKER2_AGENT_ID,
    _admit_into_tm,
    _connect_worker2,
    _issue_live_trust,
    _make_task_manager,
    _noop_timeout_handback,
    _run_in_stack,
    _seed_people,
    _wait_until,
)
from tests.test_live_message_contract import (
    COUNT,
    INSTALLATION,
    TEAM,
    connect,
    isolated_broker,  # noqa: F401 - pytest fixture
    nats_server,
)
from tests.test_live_step7b_stops_handbacks import (
    _MutableClock,
    _provision_step7b_topology,
    _start_step7b_team_services,
    _write_live_host_record,
)

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]


async def _record_standalone_async(ledger: Protocol1ReplayLedger, admission: ReplayAdmission) -> ReplayStatus:
    return ledger.record_standalone(admission)


async def _admit_async(
    tm: Any,
    decoded: DecodedProtocol1TaskRequest,
    ledger: Protocol1ReplayLedger,
    admission: ReplayAdmission,
) -> ReplayStatus:
    _admitted, status = _admit_into_tm(tm, decoded, ledger, admission)
    return status


def _parse_nats_version(raw: str) -> tuple[int, int, int]:
    match = re.search(r"v?(\d+)\.(\d+)\.(\d+)", raw)
    assert match is not None, f"Could not parse nats-server version from {raw!r}"
    return int(match.group(1)), int(match.group(2)), int(match.group(3))


def _issue_renewed_session_record(
    *,
    ts_id: HostIdentity,
    session_id: str,
    agent_id: str,
    agent_type: str,
    agent_role: str,
    runtime: str,
    now: datetime,
) -> bytes:
    """Sign a real ``agent_session`` state record under ``team_services`` for post-disconnect renewal."""

    doc = sign_state(
        {
            "record": "agent_session",
            "protocol": PROTOCOL,
            "key": session_key(INSTALLATION, TEAM, session_id),
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": ts_id.runtime,
                "membership_epoch": ts_id.certificate.membership_epoch,
                "key_id": ts_id.keys.key_id,
            },
            "sequence": 1,
            "issued_at": format_timestamp(now),
            "body": {
                "session": session_id,
                "installation": INSTALLATION,
                "team": TEAM,
                "agent": agent_id,
                "agent_type": agent_type,
                "agent_role": agent_role,
                "runtime": runtime,
                "placement_revision": 1,
                "started_at": format_timestamp(now),
                "ends_at": format_timestamp(now + SESSION_LIFETIME),
            },
        },
        ts_id.keys.application_key,
    )
    return json.dumps(doc).encode("utf-8")


def test_live_nats_server_version_at_least_2_15_3() -> None:
    """A5: require a real nats-server >= 2.15.3 binary (fail loudly if missing or older; never skip)."""

    binary = nats_server()
    assert binary and Path(binary).exists(), f"nats-server binary not found: {binary!r}"
    out = subprocess.check_output([binary, "--version"], text=True, stderr=subprocess.STDOUT)
    ver = _parse_nats_version(out)
    assert ver >= (2, 15, 3), f"Expected nats-server >= 2.15.3, got {ver} ({out.strip()!r})"


@pytest.mark.asyncio
async def test_live_worker_disconnect_outbox_resign_dedupe_and_reconnect_control_barrier(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5: sever worker NATS link -> outbox queues unsigned STATUS_PENDING_SIGN -> renew & reconnect ->
    queued control~<agent> steering/stop applies BEFORE next model turn via ReconnectControlBarrier
    and re-signed outbox duplicates are dropped cleanly by Protocol1ReplayLedger."""

    clock = _MutableClock(utc_now())
    trust_env = _issue_live_trust(tmp_path, clock.now)
    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "step6_live_recon.db")),
    )
    access_repo = _seed_people(storage, clock.now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin,
            agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID),
            pools=(POOL_TYPE,),
            with_state_buckets=True,
        )

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        ts_trust = trust_env["make_store"]("ts")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=clock)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=clock)
        inbox, _custody_svc, _custody_ops, custody_repo, _ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            clock=clock,
        )
        await _run_in_stack(stack, inbox.run)

        def _resolve_person(person_ref: str) -> Optional[str]:
            p = access_repo.team_person_by_ref(TEAM, person_ref)
            return p.person_id if p is not None else None

        # Lead bridge recording received task.progress frames on live JetStream.
        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lr.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        lead_progress_seen: list[str] = []

        async def _on_lead_progress(decoded: Any, verified: Any, adm: ReplayAdmission) -> ReplayStatus:
            _ = decoded
            lead_progress_seen.append(verified.frame.message_id)
            return lead_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(lead_replay, adm),
            on_task_progress=_on_lead_progress,
            agent_role="lead",
            person_resolver=_resolve_person,
            clock=clock,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )

        # 1) Connect worker 1 on its FIRST live NATS connection and claim task sub_live_recon.
        w1_outbox_repo = Protocol1DurableOutboxRepository(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1o.db")))
        )
        w1_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1r.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        w1_tm = _make_task_manager(tmp_path, "w1_recon_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w1_confirmed: list[str] = []
        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=w1_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: w1_confirmed.append(tid),
        )

        w1_stack_1 = AsyncExitStack()
        w1_conn_1 = await connect(w1_stack_1, isolated_broker, "worker")
        w1_live_1 = LiveHost(w1_conn_1.nc, trust_env["worker1_id"], w1_trust, clock=clock)
        w1_bridge_1 = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=w1_outbox_repo,
            replay_ledger=w1_replay,
            js=w1_conn_1.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda d, adm: _admit_async(w1_tm, d, w1_replay, adm),
            agent_role="worker",
            custody_coordinator=w1_coord,
            person_resolver=_resolve_person,
            clock=clock,
        )
        w1_stop_1 = asyncio.Event()
        w1_task_1 = asyncio.create_task(
            w1_bridge_1.run(
                SimpleNamespace(live=w1_live_1, identity=trust_env["worker1_id"], nc=w1_conn_1.nc),
                w1_stop_1,
            )
        )
        root_tid = "root_live_recon"
        sub_tid = "sub_live_recon"
        root_tok = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_tid,
            request_id="req_live_recon",
            issued=clock.now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=sub_tid,
                parent_task_id=root_tid,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Run analysis across disconnect",
            ),
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root_tid,
            authority=root_tok,
            parent_task_id=root_tid,
        )
        await _wait_until(lambda: sub_tid in w1_confirmed, timeout=10.0)
        row_claimed = custody_repo.get(TEAM, sub_tid)
        assert row_claimed is not None and row_claimed.custody_token == 1

        # 2) SEVER worker 1's live NATS connection!
        w1_stop_1.set()
        await asyncio.wait_for(w1_task_1, timeout=5.0)
        await w1_stack_1.aclose()
        assert w1_conn_1.nc.is_closed

        # 3) While cut off (cert/session expired -> can_sign returns False):
        #    (a) worker 1 queues task.progress into its durable outbox -> remains UNSIGNED STATUS_PENDING_SIGN!
        offline_outbox = Protocol1DurableOutbox(
            repository=w1_outbox_repo,
            js=w1_conn_1.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            can_sign=lambda *_a: False,
            clock=clock,
        )
        prog_body = build_task_progress_body(
            task_id=sub_tid,
            sequence=1,
            custody_token=1,
            status="Working locally while disconnected",
            state="working",
        )
        queued_entry = offline_outbox.enqueue(
            kind="task.progress",
            team=TEAM,
            body=prog_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            agent=WORKER1_AGENT_ID,
        )
        assert queued_entry.status == STATUS_PENDING_SIGN
        assert queued_entry.primary_frame_text == ""
        stored_offline = w1_outbox_repo.get(queued_entry.message_id)
        assert stored_offline is not None
        assert stored_offline.status == STATUS_PENDING_SIGN
        assert stored_offline.primary_frame_text == ""

        #    (b) lead queues BOTH a signed task.steer AND a signed task.stop onto worker 1's live JetStream control queue!
        await lead_bridge.send_task_steer(
            holder_agent_id=WORKER1_AGENT_ID,
            task_id=sub_tid,
            steer_id="steer_live_cutoff_1",
            action_type="guidance",
            guidance_source="lead",
            guidance_text="Switch to EU dataset before finishing",
        )
        await lead_bridge.send_task_stop(
            holder_agent_id=WORKER1_AGENT_ID,
            task_id=sub_tid,
            stop_id="stop_live_cutoff_1",
            reason="Cut-off task stopped by lead",
        )

        # 4) RENEW worker 1's signed session & RECONNECT on a fresh live NATS link!
        for sess_name in ("s-w1-renewed-2", "s-w1-renewed-3"):
            raw_sess = _issue_renewed_session_record(
                ts_id=trust_env["ts_id"],
                session_id=sess_name,
                agent_id=WORKER1_AGENT_ID,
                agent_type=POOL_TYPE,
                agent_role="worker",
                runtime=trust_env["worker1_id"].runtime,
                now=clock.now,
            )
            for store in (lead_trust, w1_trust, ts_trust):
                store.store.add(raw_sess, now=clock.now)

        renewed_w1_id = trust_env["worker1_id"].with_session(WORKER1_AGENT_ID, "s-w1-renewed-2")
        w1_conn_2 = await connect(stack, isolated_broker, "worker")
        w1_live_2 = LiveHost(w1_conn_2.nc, renewed_w1_id, w1_trust, clock=clock)
        events_order: list[str] = []
        steers_applied: list[str] = []
        stops_applied: list[str] = []

        async def _on_w1_steer(decoded: DecodedTaskSteer, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            steers_applied.append(decoded.steer_id)
            events_order.append(f"steer:{decoded.steer_id}")
            return w1_replay.record_standalone(adm)

        async def _on_w1_stop(decoded: DecodedTaskStop, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            stops_applied.append(decoded.stop_id)
            events_order.append(f"stop:{decoded.stop_id}")
            return w1_replay.record_standalone(adm)

        w1_barrier = ReconnectControlBarrier(
            agent_id=WORKER1_AGENT_ID,
            timeout_seconds=10.0,
            poll_interval_seconds=0.02,
        )
        w1_agent_stub = SimpleNamespace(
            id=WORKER1_AGENT_ID,
            protocol1=AgentProtocol1Collaborators(agent_host=SimpleNamespace(is_connected=True)),
        )
        attach_reconnect_barrier(w1_agent_stub, w1_barrier)
        w1_plugin = ReconnectControlBarrierPlugin(w1_agent_stub)

        w1_bridge_2 = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=w1_outbox_repo,
            replay_ledger=w1_replay,
            js=w1_conn_2.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: renewed_w1_id,
            on_task_request=lambda d, adm: _admit_async(w1_tm, d, w1_replay, adm),
            on_task_steer=_on_w1_steer,
            on_task_stop=_on_w1_stop,
            agent_role="worker",
            custody_coordinator=w1_coord,
            person_resolver=_resolve_person,
            clock=clock,
        )
        w1_bridge_2.attach_reconnect_barrier(w1_barrier)
        # Build real receivers on live JetStream FIRST (matching production startup), then arm the barrier!
        w1_dlq = DeadLetterSetter(w1_live_2)
        w1_control_rx, _w1_inbox_rx = w1_bridge_2.build_receivers(
            js=w1_conn_2.nc.jetstream(),
            live=w1_live_2,
            dead_letter_setter=w1_dlq,
            installation=INSTALLATION,
            runtime_id=renewed_w1_id.runtime,
            partition_count=COUNT,
        )
        assert w1_barrier._control_rx is w1_control_rx
        w1_barrier.arm_on_reconnect(reason="renewed_reconnect", start_watcher=False)
        assert w1_barrier.is_blocking_admissions is True
        assert await w1_bridge_2._check_inbox_ready() is False

        # Start BeforeModelCallEvent BEFORE control receiver begins pulling -> MUST wait for steer + stop!
        async def _next_model_turn() -> None:
            await w1_plugin.before_model_call(SimpleNamespace())  # type: ignore[arg-type]
            events_order.append("model_call")

        model_task = asyncio.create_task(_next_model_turn())
        await asyncio.sleep(0.05)
        assert "model_call" not in events_order
        assert w1_barrier.is_blocking_admissions is True

        # Start the live control~worker_1 pull runner -> drains BOTH steer and stop on live JetStream!
        # C40: barrier MUST release promptly via CONSUMER.INFO (< 1.5s, never stalling 5s on STREAM.MSG.GET)
        # with zero NATS permission errors on the worker connection!
        drain_started = asyncio.get_running_loop().time()
        await w1_control_rx.start()
        try:
            await asyncio.wait_for(model_task, timeout=2.0)
        finally:
            await w1_control_rx.stop()
        drain_elapsed = asyncio.get_running_loop().time() - drain_started
        assert drain_elapsed < 1.5, f"Reconnect barrier took {drain_elapsed:.2f}s (expected < 1.5s, C40)"
        assert w1_conn_2.errors.empty(), f"Unexpected NATS errors on worker_host: {w1_conn_2.errors.get_nowait()}"

        assert steers_applied == ["steer_live_cutoff_1"]
        assert "stop_live_cutoff_1" in stops_applied
        assert events_order.index("steer:steer_live_cutoff_1") < events_order.index("model_call")
        assert events_order.index("stop:stop_live_cutoff_1") < events_order.index("model_call")
        assert w1_barrier.is_blocking_admissions is False
        assert await w1_bridge_2._check_inbox_ready() is True

        # 5) Drain the unsigned offline outbox under the RENEWED session -> signs ONCE with SAME message_id &
        #    idempotency_key, delivers ONCE to lead_1, and a retry past JetStream's dedupe window is dropped cleanly!
        await w1_bridge_2._outbox.drain_once()
        await _wait_until(lambda: queued_entry.message_id in lead_progress_seen, timeout=10.0)
        assert lead_progress_seen.count(queued_entry.message_id) == 1
        signed_entry = w1_outbox_repo.get(queued_entry.message_id)
        assert signed_entry is not None
        assert signed_entry.primary_frame_text
        signed_doc = json.loads(signed_entry.primary_frame_text)
        assert signed_doc["message_id"] == queued_entry.message_id
        assert signed_doc["idempotency_key"] == queued_entry.primary_idempotency_key
        assert signed_doc["issuer"]["session"] == "s-w1-renewed-2"

        # Republish the signed frame with a fresh Nats-Msg-Id header (bypassing JetStream's 2-min
        # dedupe window) to prove lead's Protocol1ReplayLedger drops the duplicate on live JetStream!
        dup_headers = dict(signed_entry.primary_headers)
        dup_headers["Nats-Msg-Id"] = f"{queued_entry.primary_idempotency_key}-retry2"
        await w1_conn_2.nc.jetstream().publish(
            signed_entry.primary_subject,
            signed_entry.primary_frame_text.encode("utf-8"),
            headers=dup_headers,
        )
        await asyncio.sleep(0.3)
        # Duplicate frame dropped by lead's Protocol1ReplayLedger -> handler saw it strictly ONCE!
        assert lead_progress_seen.count(queued_entry.message_id) == 1


@pytest.mark.asyncio
async def test_live_late_work_adoption_and_non_holder_refusal_a5(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A5: unrelated non-holder task.result is refused with delivery.refused(not_holder) and
    creates no late_work; after reassignment, former holder task.result becomes late_work +
    emits custody.moved + ledger.fact(late_work) without auto-adopting; live svc.team
    custody.decide(adopt_late_work) adopts it and delivers team_services' single signed
    task.result (full >1,000-char answer + assumptions) into lead's DeferredMessageInbox."""

    clock = _MutableClock(utc_now())
    trust_env = _issue_live_trust(tmp_path, clock.now)
    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "step6_live_a5.db")),
    )
    access_repo = _seed_people(storage, clock.now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker1_conn = await connect(stack, isolated_broker, "worker")
        worker2_conn = await _connect_worker2(stack, isolated_broker)
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin,
            agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID, WORKER2_AGENT_ID),
            pools=(POOL_TYPE,),
            with_state_buckets=True,
        )

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        w2_trust = trust_env["make_store"]("w2")
        ts_trust = trust_env["make_store"]("ts")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        # Write valid live UA1_HOSTS records for worker-host-1 and worker-host-2 at clock.now;
        # later we advance the clock past Worker 1's custody window while refreshing only Worker 2.
        await _write_live_host_record(
            nc=worker1_conn.nc,
            identity=trust_env["worker1_id"],
            trust=w1_trust,
            issued_at=clock.now,
            started_at=clock.now,
        )
        await _write_live_host_record(
            nc=worker2_conn.nc,
            identity=trust_env["worker2_id"],
            trust=w2_trust,
            issued_at=clock.now,
            started_at=clock.now,
        )

        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=clock)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=clock)
        w1_live = LiveHost(worker1_conn.nc, trust_env["worker1_id"], w1_trust, clock=clock)
        w2_live = LiveHost(worker2_conn.nc, trust_env["worker2_id"], w2_trust, clock=clock)

        inbox, _custody_svc, custody_ops, custody_repo, ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            clock=clock,
        )
        from team_services.sessions import PLACEMENT, placement_key

        w2_sessions = ts_trust.store.agent_sessions_of_agent(INSTALLATION, TEAM, WORKER2_AGENT_ID)
        assert w2_sessions
        w2_p_key = placement_key(TEAM, WORKER2_AGENT_ID)
        w2_p_doc = ts_records.signed(
            PLACEMENT,
            w2_p_key,
            {
                "team": TEAM,
                "agent": WORKER2_AGENT_ID,
                "agent_type": POOL_TYPE,
                "host": "worker-host-2",
                "host_epoch": 1,
                "definition_sha256": "a" * 43,
                "placed_at": format_timestamp(w2_sessions[-1].started_at),
                "reason": "initial",
            },
            sequence=1,
            issued_at=clock.now,
        )
        await ts_records.put(PLACEMENT, w2_p_key, w2_p_doc)
        svc_sub = await ts_live.serve(
            "svc.team",
            Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1"),
            custody_ops.handle,
            side_by_side_kinds=frozenset({"custody.decide"}),
        )
        stack.push_async_callback(svc_sub.unsubscribe)
        await _run_in_stack(stack, inbox.run)

        # Wire REAL lead bridge via build_agent_protocol1_work_bridge with real DeferredMessageInbox + WorkLedger!
        rt_repo = create_runtime_state_repository(storage)
        lead_ledger = WorkLedger(repository=rt_repo, team_id=TEAM, owner_agent_id=LEAD_AGENT_ID)
        lead_deferred = DeferredMessageInbox(
            repository=rt_repo,
            owner=DeferredInboxOwner(
                agent_id=LEAD_AGENT_ID,
                agent_name="TeamLead",
                team_id=TEAM,
                named_agent_type="TeamArchitect",
            ),
            is_execution_cancelled=lambda _tid: False,
            logger=logging.getLogger("live.lead.deferred"),
        )
        lead_wakes: list[int] = []
        lead_late_facts: list[dict[str, Any]] = []
        root_tid = "root_live_a5"
        sub_tid = "sub_live_a5"
        lead_ledger.register_task(task_id=root_tid, root_task_id=root_tid, durable=True)
        lead_ledger.allocate_label(
            task_id=root_tid,
            label_kind=LABEL_KIND_SUBTASK,
            record_id=sub_tid,
            summary="Live A5 subtask",
            metadata={"holder": WORKER1_AGENT_ID, "custody_token": 1},
            durable=True,
        )
        delegated_repo = DelegatedTaskRepository(storage)
        delegated_repo.record_published(
            team_id=TEAM,
            task_id=sub_tid,
            parent_task_id=root_tid,
            root_task_id=root_tid,
            requester_agent_id=LEAD_AGENT_ID,
            named_agent_type=POOL_TYPE,
            target_agent_name=None,
            publish_sequence=1,
        )
        lead_agent = SimpleNamespace(
            id=LEAD_AGENT_ID,
            name="TeamLead",
            team_id=TEAM,
            is_team_lead=True,
            named_agent_type="TeamArchitect",
            _work_ledger=lead_ledger,
            deferred_inbox=lead_deferred,
            logger=logging.getLogger("live.lead"),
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
            protocol1=AgentProtocol1Collaborators(),
            stores=AgentStoreRegistry(),
            paused=False,
            should_exit=asyncio.Event(),
            main_lane_busy=False,
            task_manager=SimpleNamespace(
                runtime_state_store=rt_repo,
                storage_settings=storage,
                task_state=SimpleNamespace(tasks={}),
                get_current_task_id=lambda: root_tid,
                get_task_info=lambda tid: SimpleNamespace(
                    task_id=tid,
                    root_task_id=root_tid,
                    state=ProgressState.IN_PROGRESS,
                    metadata={},
                ),
                get_parent_task_id=lambda tid: root_tid if tid == sub_tid else None,
                is_execution_cancelled=lambda _tid: False,
                is_terminal_state=lambda st: st
                in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED, ProgressState.PARTIAL},
                is_locally_executable_task=lambda tid: tid in {root_tid, sub_tid},
            ),
        )
        lead_host_obj = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(
                identity=trust_env["lead_id"],
                nc=lead_conn.nc,
                js=lead_conn.nc.jetstream(),
            ),
            profile=SimpleNamespace(runtime=trust_env["lead_id"].runtime),
            js=lead_conn.nc.jetstream(),
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead_agent,
            lead_host_obj,
            inbox_ready=lambda: True,
            on_admitted=lambda: lead_wakes.append(1),
            emit_claim_on_admit=False,
            clock=clock,
        )
        orig_ledger_fact = lead_bridge._on_ledger_fact

        async def _spy_ledger_fact(
            decoded_fact: Any,
            verified: Any,
            adm: ReplayAdmission,
            taken_over_from: Optional[str] = None,
        ) -> ReplayStatus:
            body = verified.raw.get("body")
            if isinstance(body, Mapping):
                lead_late_facts.append(dict(body))
            if orig_ledger_fact is not None:
                return await orig_ledger_fact(decoded_fact, verified, adm, taken_over_from)
            return lead_bridge._replay_ledger.record_standalone(adm)

        lead_bridge._on_ledger_fact = _spy_ledger_fact
        lead_agent.protocol1.work_bridge = lead_bridge
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )

        # Worker 1 and Worker 2 bridges.
        w1_tm = _make_task_manager(tmp_path, "w1_a5_tm", WORKER1_AGENT_ID, POOL_TYPE)
        w2_tm = _make_task_manager(tmp_path, "w2_a5_tm", WORKER2_AGENT_ID, POOL_TYPE)
        w1_confirmed: list[str] = []
        w1_moved_reasons: list[str] = []
        w2_moved_reasons: list[str] = []
        w2_stops: list[str] = []
        w2_refusals: list[dict[str, Any]] = []

        w1_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER1_AGENT_ID,
            task_manager=w1_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
            on_confirmed=lambda tid: w1_confirmed.append(tid),
            on_dropped=lambda _tid, reason: w1_moved_reasons.append(reason),
        )
        w2_coord = Protocol1CustodyCoordinator(
            agent_id=WORKER2_AGENT_ID,
            task_manager=w2_tm,
            on_timeout_handback=_noop_timeout_handback,
            ack_wait_seconds=15.0,
        )
        w1_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1r_a5.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        w2_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2r_a5.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER2_AGENT_ID}",
        )

        async def _on_w1_moved(decoded: Any, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            w1_moved_reasons.append(decoded.reason)
            await w1_coord.handle_custody_moved(decoded)
            return w1_replay.record_standalone(adm)

        async def _on_w2_moved(decoded: Any, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            w2_moved_reasons.append(decoded.reason)
            await w2_coord.handle_custody_moved(decoded)
            return w2_replay.record_standalone(adm)

        async def _on_w2_stop(decoded: DecodedTaskStop, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            w2_stops.append(decoded.stop_id)
            return w2_replay.record_standalone(adm)

        async def _on_w2_control(delivery: Any) -> ReplayStatus:
            kind = delivery.verified.frame.kind
            body = dict(delivery.verified.raw.get("body") or {})
            if kind == "delivery.refused":
                w2_refusals.append(body)
            elif kind == "custody.moved":
                w2_moved_reasons.append(str(body.get("reason") or ""))
            elif kind == "task.stop":
                w2_stops.append(str(body.get("stop_id") or ""))
            return w2_replay.record_standalone(delivery.admission)

        w1_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1o_a5.db")))
            ),
            replay_ledger=w1_replay,
            js=worker1_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda d, adm: _admit_async(w1_tm, d, w1_replay, adm),
            on_custody_moved=_on_w1_moved,
            agent_role="worker",
            custody_coordinator=w1_coord,
            clock=clock,
        )
        w2_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER2_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w2o_a5.db")))
            ),
            replay_ledger=w2_replay,
            js=worker2_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-2",
            identity_provider=lambda: trust_env["worker2_id"],
            on_task_request=lambda d, adm: _admit_async(w2_tm, d, w2_replay, adm),
            on_custody_moved=_on_w2_moved,
            on_task_stop=_on_w2_stop,
            on_control_delivery=_on_w2_control,
            agent_role="worker",
            custody_coordinator=w2_coord,
            clock=clock,
        )
        await _run_in_stack(
            stack,
            lambda stop: w1_bridge.run(
                SimpleNamespace(live=w1_live, identity=trust_env["worker1_id"], nc=worker1_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: w2_bridge.run(
                SimpleNamespace(live=w2_live, identity=trust_env["worker2_id"], nc=worker2_conn.nc), stop
            ),
        )

        # 1) Lead delegates sub_live_a5 to worker 1 -> worker 1 claims & gets custody_token=1.
        root_tok = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_tid,
            request_id="req_live_a5",
            issued=clock.now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=sub_tid,
                parent_task_id=root_tid,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Generate full vendor audit",
            ),
            target_kind="agent",
            target_id=WORKER1_AGENT_ID,
            root_task_id=root_tid,
            authority=root_tok,
            parent_task_id=root_tid,
        )
        await _wait_until(lambda: sub_tid in w1_confirmed, timeout=10.0)

        # 2) A5: Before reassignment, Worker 2 is an UNRELATED NON-HOLDER -> sending task.result
        #    MUST be refused with delivery.refused(not_holder) and MUST NOT create late_work!
        await w2_bridge._outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body={
                "task_id": sub_tid,
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Spoofed non-holder result"},
                },
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            agent=WORKER2_AGENT_ID,
        )
        await _wait_until(
            lambda: any(r.get("reason") == "not_holder" and r.get("task_id") == sub_tid for r in w2_refusals),
            timeout=10.0,
        )
        assert custody_repo.list_late_work(TEAM, sub_tid) == []

        # 3) Advance clock past Worker 1's custody window + skew while keeping Worker 2's host fresh,
        #    then reassign sub_live_a5 from Worker 1 to Worker 2 via live svc.team custody.decide(reassign)!
        clock.advance(CONNECTED_CUSTODY_WINDOW_SECONDS + CLOCK_SKEW_SECONDS + 10)
        await _write_live_host_record(
            nc=worker2_conn.nc,
            identity=trust_env["worker2_id"],
            trust=w2_trust,
            issued_at=clock.now,
            started_at=clock.now - timedelta(minutes=5),
        )
        reassign_reply = await lead_live.request(
            "custody.decide",
            {
                "request_id": "dec_live_reassign_a5",
                "task_id": sub_tid,
                "seen_custody_token": 1,
                "decision": {
                    "type": "reassign",
                    "to": {"target": "agent", "agent": WORKER2_AGENT_ID},
                },
            },
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            team=TEAM,
            agent=LEAD_AGENT_ID,
            authority=root_tok,
            timeout=10.0,
        )
        assert reassign_reply.raw["body"] == {
            "outcome": "ok",
            "custody_token": 2,
            "holder": WORKER2_AGENT_ID,
        }
        await _wait_until(
            lambda: (custody_repo.get(TEAM, sub_tid) is not None and custody_repo.get(TEAM, sub_tid).custody_token == 2),
            timeout=5.0,
        )

        # 4) A5: Former holder Worker 1 sends its FULL >1,000-char late task.result with assumptions!
        full_answer = "LIVE_ADOPTED_FULL_ANSWER::" + ("Q" * 1150) + "::END"
        w1_assumptions = [
            {
                "assumption_id": "asm_live_1",
                "text": "Used audited Q4 ledger export",
                "affects": ["summary_totals"],
            }
        ]
        late_result_body = {
            "task_id": sub_tid,
            "sequence": 2,
            "summary": "Completed full audit before reconnect",
            "intent_version": 2,
            "assumptions": w1_assumptions,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": full_answer},
            },
        }
        primary_late_pub = await w1_bridge._outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body=late_result_body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": LEAD_AGENT_ID},
            agent=WORKER1_AGENT_ID,
        )
        primary_late_mid = primary_late_pub.entry.message_id

        # Verify team_services stored durable late_work, emitted custody.moved to W1 and ledger.fact(late_work) to lead,
        # WITHOUT auto-adopting!
        await _wait_until(
            lambda: len(custody_repo.list_late_work(TEAM, sub_tid)) == 1,
            timeout=10.0,
        )
        await _wait_until(
            lambda: any(
                isinstance(f.get("fact"), Mapping) and f["fact"].get("type") == "late_work"
                for f in lead_late_facts
            ),
            timeout=10.0,
        )
        await _wait_until(lambda: "reassigned" in w1_moved_reasons, timeout=10.0)
        assert len(lead_deferred) == 0  # NEVER auto-adopted!
        assert custody_repo.get(TEAM, sub_tid).state == STATE_CLAIMED

        # 5) Lead adopts W1's late work via live svc.team custody.decide(adopt_late_work)!
        adopt_reply = await lead_live.request(
            "custody.decide",
            {
                "request_id": "dec_live_adopt_a5",
                "task_id": sub_tid,
                "seen_custody_token": 2,
                "decision": {
                    "type": "adopt_late_work",
                    "late_message_id": primary_late_mid,
                    "stop_current": True,
                },
            },
            {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            team=TEAM,
            agent=LEAD_AGENT_ID,
            authority=root_tok,
            timeout=10.0,
        )
        assert adopt_reply.raw["body"] == {
            "outcome": "ok",
            "custody_token": 3,
            "holder": WORKER1_AGENT_ID,
        }

        # Verify:
        # - team_services row is terminal completed at custody_token=3 with holder=worker_1;
        # - W2 received BOTH custody.moved(adopted_elsewhere) AND task.stop;
        # - Lead's real DeferredMessageInbox received team_services' single signed adopted task.result
        #   with the FULL >1,000-char answer, parent_task_id=root_tid, from_agent_id=worker_1, and on_admitted fired ONCE!
        await _wait_until(lambda: len(lead_deferred) == 1, timeout=10.0, message="lead_deferred adopted result")
        await _wait_until(
            lambda: "adopted_elsewhere" in w2_moved_reasons,
            timeout=10.0,
            message=f"w2 custody.moved(adopted_elsewhere), got moved={w2_moved_reasons} stops={w2_stops}",
        )
        await _wait_until(
            lambda: len(w2_stops) >= 1,
            timeout=10.0,
            message=f"w2 task.stop, got moved={w2_moved_reasons} stops={w2_stops}",
        )
        final_row = custody_repo.get(TEAM, sub_tid)
        assert final_row is not None
        assert final_row.state == STATE_COMPLETED
        assert final_row.custody_token == 3
        assert final_row.holder_agent_id == WORKER1_AGENT_ID
        admitted = lead_deferred.messages[0]
        assert isinstance(admitted.msg_content, Task)
        assert admitted.msg_content.task_id == sub_tid
        assert admitted.msg_content.parent_task_id == root_tid
        assert admitted.msg_header.from_agent_id == WORKER1_AGENT_ID
        assert admitted.msg_content.answer is not None
        assert admitted.msg_content.answer.answer == full_answer
        assert lead_wakes == [1]


@pytest.mark.asyncio
async def test_live_rapid_reclaim_within_60s_advances_custody_token_b3(
    isolated_broker: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """B3: worker claims a pool task (custody_token=1), hands it back within 10s, and re-claims it
    within 30s (< 60s) with a fresh claim_id -> team_services emits custody.confirmed(custody_token=2)
    and advances custody_token cleanly."""

    clock = _MutableClock(utc_now())
    trust_env = _issue_live_trust(tmp_path, clock.now)
    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "step6_live_b3.db")),
    )
    access_repo = _seed_people(storage, clock.now)

    async with AsyncExitStack() as stack:
        admin = await connect(stack, isolated_broker, "admin")
        lead_conn = await connect(stack, isolated_broker, "lead")
        worker1_conn = await connect(stack, isolated_broker, "worker")
        services_conn = await connect(stack, isolated_broker, "services")
        await _provision_step7b_topology(
            admin,
            agents=(LEAD_AGENT_ID, WORKER1_AGENT_ID),
            pools=(POOL_TYPE,),
            with_state_buckets=True,
        )

        lead_trust = trust_env["make_store"]("lead")
        w1_trust = trust_env["make_store"]("w1")
        ts_trust = trust_env["make_store"]("ts")
        stack.enter_context(
            use_process_verifier(
                AuthorityTokenVerifier(trust=lambda: ts_trust.store, people=access_repo)
            )
        )

        ts_live = LiveHost(services_conn.nc, trust_env["ts_id"], ts_trust, clock=clock)
        lead_live = LiveHost(lead_conn.nc, trust_env["lead_id"], lead_trust, clock=clock)
        w1_live = LiveHost(worker1_conn.nc, trust_env["worker1_id"], w1_trust, clock=clock)

        inbox, _custody_svc, _custody_ops, custody_repo, _ts_records = _start_step7b_team_services(
            tmp_path=tmp_path,
            services_nc=services_conn.nc,
            ts_live=ts_live,
            ts_id=trust_env["ts_id"],
            ts_trust=ts_trust,
            storage=storage,
            clock=clock,
        )
        await _run_in_stack(stack, inbox.run)

        lead_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lr_b3.db"))),
            receiver_scope=f"lead:{TEAM}",
        )
        w1_replay = Protocol1ReplayLedger(
            StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1r_b3.db"))),
            receiver_scope=f"agent:{TEAM}:{WORKER1_AGENT_ID}",
        )
        confirmed_tokens: list[int] = []

        async def _on_w1_confirmed(decoded: Any, _v: Any, adm: ReplayAdmission) -> ReplayStatus:
            confirmed_tokens.append(int(decoded.custody_token))
            return w1_replay.record_standalone(adm)

        lead_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=LEAD_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lo_b3.db")))
            ),
            replay_ledger=lead_replay,
            js=lead_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:lead-host-1",
            identity_provider=lambda: trust_env["lead_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(lead_replay, adm),
            agent_role="lead",
            clock=clock,
        )
        w1_bridge = create_agent_protocol1_work_bridge(
            team_id=TEAM,
            agent_id=WORKER1_AGENT_ID,
            outbox_repository=Protocol1DurableOutboxRepository(
                StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "w1o_b3.db")))
            ),
            replay_ledger=w1_replay,
            js=worker1_conn.nc.jetstream(),
            owner_scope=f"host:{TEAM}:worker-host-1",
            identity_provider=lambda: trust_env["worker1_id"],
            on_task_request=lambda _d, adm: _record_standalone_async(w1_replay, adm),
            on_custody_confirmed=_on_w1_confirmed,
            agent_role="worker",
            emit_claim_on_admit=False,
            clock=clock,
        )
        await _run_in_stack(
            stack,
            lambda stop: lead_bridge.run(
                SimpleNamespace(live=lead_live, identity=trust_env["lead_id"], nc=lead_conn.nc), stop
            ),
        )
        await _run_in_stack(
            stack,
            lambda stop: w1_bridge.run(
                SimpleNamespace(live=w1_live, identity=trust_env["worker1_id"], nc=worker1_conn.nc), stop
            ),
        )

        # 1) Lead delegates pool task sub_live_b3.
        root_tid = "root_live_b3"
        sub_tid = "sub_live_b3"
        root_tok = root_task_token(
            trust_env["gw_id"],
            team=TEAM,
            person_ref=ALICE_REF,
            root_task_id=root_tid,
            request_id="req_live_b3",
            issued=clock.now,
        )
        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=sub_tid,
                parent_task_id=root_tid,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Rapid re-claim B3 verification",
            ),
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_tid,
            authority=root_tok,
            parent_task_id=root_tid,
        )
        await _wait_until(lambda: custody_repo.get(TEAM, sub_tid) is not None, timeout=10.0)

        # 2) Worker 1 claims with claim_id="clm_b3_1" -> custody.confirmed(custody_token=1).
        await w1_bridge._outbox.enqueue_and_publish(
            kind="task.claimed",
            team=TEAM,
            body={"claim_id": "clm_b3_1", "task_id": sub_tid, "recovered": False},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            agent=WORKER1_AGENT_ID,
        )
        await _wait_until(lambda: 1 in confirmed_tokens, timeout=10.0)
        row1 = custody_repo.get(TEAM, sub_tid)
        assert row1 is not None
        assert row1.state == STATE_CLAIMED
        assert row1.holder_agent_id == WORKER1_AGENT_ID
        assert row1.custody_token == 1

        # 3) 10 seconds later (< 60s), worker 1 hands the task back!
        clock.advance(10)
        await w1_bridge._outbox.enqueue_and_publish(
            kind="task.handback",
            team=TEAM,
            body={
                "handback_id": "hb_b3_1",
                "task_id": sub_tid,
                "custody_token": 1,
                "disposition": "not_started",
                "launch_id": "launch_b3_1",
                "reason": "overload",
                "actions": [],
            },
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            agent=WORKER1_AGENT_ID,
        )
        await _wait_until(
            lambda: (custody_repo.get(TEAM, sub_tid) is not None and custody_repo.get(TEAM, sub_tid).holder_agent_id is None),
            timeout=10.0,
        )

        # Lead re-dispatches the handed-back pool task with body.reassignment so it returns to STATE_QUEUED!
        from custom_messages.contracts.redispatch_v1 import TaskRedispatchNoticeV1

        await lead_bridge.send_delegated_task_request(
            task=Task(
                task_id=sub_tid,
                parent_task_id=root_tid,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Rapid re-claim B3 verification (redispatched)",
            ),
            target_kind="pool",
            target_id=POOL_TYPE,
            root_task_id=root_tid,
            authority=root_tok,
            parent_task_id=root_tid,
            reassignment_notice=TaskRedispatchNoticeV1(
                handback_id="hb_b3_1",
                prior_disposition="not_started",
                prior_worker_agent_id=WORKER1_AGENT_ID,
                interruption_count=0,
                interrupted_at_utc=clock.now,
            ),
        )
        await _wait_until(
            lambda: (custody_repo.get(TEAM, sub_tid) is not None and custody_repo.get(TEAM, sub_tid).state == "queued"),
            timeout=10.0,
        )

        # 4) 20 seconds later (30s total, STILL well within 60s!), worker 1 re-claims with FRESH claim_id="clm_b3_2"!
        clock.advance(20)
        await w1_bridge._outbox.enqueue_and_publish(
            kind="task.claimed",
            team=TEAM,
            body={"claim_id": "clm_b3_2", "task_id": sub_tid, "recovered": False},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
            agent=WORKER1_AGENT_ID,
        )
        await _wait_until(lambda: 2 in confirmed_tokens, timeout=10.0)
        row2 = custody_repo.get(TEAM, sub_tid)
        assert row2 is not None
        assert row2.state == STATE_CLAIMED
        assert row2.holder_agent_id == WORKER1_AGENT_ID
        assert row2.custody_token == 2
        assert row2.custody_sequence > row1.custody_sequence
        assert confirmed_tokens == [1, 2]
