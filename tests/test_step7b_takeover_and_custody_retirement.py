"""End-to-end tests for Step 7b Checkpoint 5 (A4):

1. Gone-holder custody takeover through ``recover_runtime_after_restart`` ->
   ``prepare_protocol1_takeover_tasks`` -> ``rearm_awaiting_tasks_if_ready`` ->
   ``custody.decide`` -> ``team_services`` ``CustodyOperations``:
   - Former holder receives ``custody.moved(reason="adopted_elsewhere")`` ->
     ``custody_loss.release_tasks`` interrupts active turn and drops the task
     without sending a result or cancelling it.
   - New holder receives ``custody.confirmed(reason="reassigned", custody_token=2)`` ->
     clears ``awaiting_custody`` and unlocks execution.
   - ``UA1_TEAM_VIEW_<team>`` is updated to the new holder.
2. ``custody_window_open`` schedules bounded retry with a fresh ``request_id`` and
   succeeds once the window closes; ``stale_custody`` retries once with refreshed token;
   ``request_closed`` / ``not_allowed`` drops adopted work cleanly without results.
3. Locally-started scheduled worker runs under takeover:
   - Adopted via ``ScheduleStore`` receipt transfer inside ``commit_task_runtime_recovery``;
   - Explicitly kept directly runnable (``awaiting_custody=False``) WITHOUT calling
     ``custody.decide`` (zero ``not_found`` drop).
4. Retirement and idempotent drop of ``runtime_task_custody`` across SQLite (including
   ``0.9-sqlite.sql`` fixture) and real PostgreSQL (with ``LIVE_TEST_POSTGRES_DSN``).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from custom_agents import runtime_recovery
from custom_agents.custody_loss import install_custody_listeners
from custom_agents.protocol1_custody_runtime import PendingCustodyTakeover
from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.durable_receiver import DurableDelivery
from storage.config import SqliteStorageSettings, StorageSettings, resolve_storage_settings
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.runtime_state_repository import create_runtime_state_repository
from storage.schedule_occurrences import occurrence_index_columns
from storage.team_custody_repository import (
    LEGACY_CUSTODY_TABLE,
    STATE_CLAIMED,
    NewTaskCustodyRequest,
    TeamCustodyRepository,
)
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_step7b_protocol1_stops_and_steering import NOW
from tests.test_step7b_team_services_withdrawal_and_custody_decide import _make_full_trust_env


def _delivery_from_raw(
    env: dict[str, Any],
    subj: str,
    raw: bytes,
    *,
    receiver: Receiver,
    scope: str,
    now: datetime,
) -> DurableDelivery:
    verified = verify_frame(
        raw,
        arrived_on=subj,
        receiver=receiver,
        trust=env["store"],
        now=now,
        replay=lambda _k: None,
        stored_at=now,
    )
    return DurableDelivery(
        verified=verified,
        admission=ReplayAdmission.from_verified(scope, verified, now=now),
        message=SimpleNamespace(is_acked=False),
        stored_at=now,
        arrived_on=subj,
    )


def _real_agent(
    storage_settings: StorageSettings,
    *,
    agent_id: str,
    named_agent_type: str = "Researcher",
    is_team_lead: bool = False,
) -> SimpleNamespace:
    tm = TaskManager(storage_settings=storage_settings)
    tm.set_owner_identity(agent_id, agent_id, TEAM, named_agent_type)
    return SimpleNamespace(
        id=agent_id,
        name=agent_id,
        team_id=TEAM,
        named_agent_type=named_agent_type,
        is_team_lead=is_team_lead,
        same_role_runtime_takeover_enabled=True,
        task_manager=tm,
        _logger=logging.getLogger(f"test.a4.{agent_id}"),
        deferred_inbox=SimpleNamespace(
            stored_team_id=AsyncMock(return_value=TEAM),
            restore_role=AsyncMock(return_value=False),
            restore=AsyncMock(return_value=False),
        ),
        _recovery_retry_deadline_seconds=lambda: None,
        _protocol1_work_bridge=None,
        _schedule_store=None,
        _active_turn_task_id=None,
        _active_turn_handle=None,
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        _request_subtask_stop=AsyncMock(return_value=True),
    )


def test_a4_gone_holder_takeover_moves_custody_interrupts_former_holder_and_updates_team_view(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4 end-to-end:
    1. worker_1 holds a protocol 1 task (custody_token=1) whose host record has expired.
    2. worker_2 recovers worker_1's saved snapshot -> task is gated (awaiting_custody=True).
    3. worker_2's bridge sends custody.decide to team_services CustodyOperations ->
       team_services moves custody to worker_2 (custody_token=2), updates UA1_TEAM_VIEW,
       and emits custody.moved(adopted_elsewhere) to worker_1 + custody.confirmed(reassigned) to worker_2.
    4. worker_1 receives custody.moved -> custody_loss interrupts its active turn and drops
       the task without sending a result or cancelling it.
    5. worker_2 receives custody.confirmed -> clears awaiting_custody and unlocks execution."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "a4_e2e", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        # worker_1's host record was written at startup; then 10 minutes pass with worker_1 silent
        # (past team_services' own startup grace + custody window + clock tolerance) while worker_2 is live.
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        clock.advance(600)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)

        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        task_id = "task_a4_takeover_1"
        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=task_id,
            request_id="req_a4_1",
            issued=clock.now - timedelta(minutes=20),
            lifetime_seconds=3600,
        )

        # Seed claimed custody on worker_1 in team_services.
        env["custody_repo"].record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=task_id,
                root_task_id=task_id,
                parent_task_id=None,
                request_id="req_a4_1",
                task_number=1,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id="msg_a4_1",
                authority_token=auth,
                person_ref=env["alice_ref"],
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=1),
                now=clock.now - timedelta(minutes=20),
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        claim_outcome = env["custody_repo"].process_claim(
            team_id=TEAM,
            task_id=task_id,
            claimant_agent_id="worker_1",
            claimant_runtime_id=env["w1_id"].runtime,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            claimant_session_id="s-w1",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now - timedelta(minutes=20),
        )
        assert claim_outcome.record is not None and claim_outcome.record.holder_agent_id == "worker_1"
        await env["team_view"].flush_dirty_and_expired(now=clock.now)

        # Persist worker_1's saved snapshot (simulating a worker_1 that looked gone / partitioned).
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1.task_manager.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Investigate metrics"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(
                from_agent_name="lead_1",
                to_named_agent_type="Researcher",
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=task_id,
            protocol1_origin="delegation",
            awaiting_custody=False,
            custody_token=1,
            custody_sequence=1,
        )
        # Attach real custody_loss listener + active running turn on worker_1.
        interrupted_turns: list[str] = []

        async def _interrupt_turn(_agent: Any, *, root_task_id: str, **_kw: Any) -> Any:
            interrupted_turns.append(root_task_id)
            return SimpleNamespace(task_id=root_task_id)

        worker_1._running_turns = {"turn_1": SimpleNamespace(task_id=task_id)}
        install_custody_listeners(worker_1, interrupt_turn=_interrupt_turn)

        w1_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        w1_bridge = build_agent_protocol1_work_bridge(
            worker_1, w1_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now,
        )
        w1_bridge._session_ready = True
        worker_1._protocol1_work_bridge = w1_bridge

        # Build replacement worker_2 and wire its custody_decide_sender to real CustodyOperations!
        from access_control.authority_verifier import AuthorityTokenVerifier

        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        worker_2.task_manager.runtime_state_store._repository._authority_verifier = AuthorityTokenVerifier(  # type: ignore[attr-defined]
            trust=env["store"],
            people=env["people"].store,
            clock=lambda: clock.now,
        )
        decide_requests: list[dict[str, Any]] = []
        decide_replies: list[dict[str, Any]] = []
        decide_done = asyncio.Event()

        async def _send_custody_decide(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            decide_requests.append(dict(body))
            verified = env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body=body,
                agent="worker_2",
                session="s-w2",
            )
            reply = await env["custody_ops"].handle(verified)
            decide_replies.append(reply)
            decide_done.set()
            return reply

        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2,
            w2_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        w2_bridge._custody_decide_sender = _send_custody_decide
        w2_bridge._session_ready = True
        worker_2._protocol1_work_bridge = w2_bridge

        # 1. Replacement worker_2 runs startup recovery adopting worker_1's saved snapshot.
        monkeypatch.setattr(
            runtime_recovery,
            "gone_owner_ids",
            AsyncMock(side_effect=lambda _agent, ids, **_kw: [o for o in ids if o == "worker_1"]),
        )
        await runtime_recovery.recover_runtime_after_restart(worker_2)

        # Before team_services confirms, worker_2 MUST gate the adopted task behind awaiting_custody!
        adopted_info = worker_2.task_manager.get_task_info(task_id)
        assert adopted_info is not None
        assert adopted_info.protocol1_custody is True
        assert adopted_info.awaiting_custody is True
        assert worker_2.task_manager.get_next_task_to_process() is None

        # 2. Rearm triggers custody.decide -> team_services approves takeover!
        env["js"].published.clear()
        rearmed = await w2_bridge.rearm_awaiting_tasks_if_ready()
        assert rearmed == 1
        await asyncio.wait_for(decide_done.wait(), timeout=5.0)
        for _ in range(5):
            await asyncio.sleep(0)
        assert len(decide_requests) == 1
        assert decide_replies == [{"outcome": "ok", "custody_token": 2, "holder": "worker_2"}], decide_replies
        assert decide_requests[0]["task_id"] == task_id
        assert decide_requests[0]["seen_custody_token"] == 1
        assert decide_requests[0]["decision"] == {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}}

        await env["outbox"].drain_once()
        await env["team_view"].flush_dirty_and_expired(now=clock.now)

        # Verify team_services DB + UA1_TEAM_VIEW updated to worker_2 with custody_token=2.
        updated = env["custody_repo"].get(TEAM, task_id)
        assert updated is not None
        assert updated.state == STATE_CLAIMED
        assert updated.holder_agent_id == "worker_2"
        assert updated.custody_token == 2
        assert updated.custody_sequence == 3

        from team_services.team_view import team_view_task_key

        tv = await env["records"].read_report("team_view", team_view_task_key(TEAM, task_id), now=clock.now)
        assert tv is not None
        assert tv.record.body.holder == "worker_2"
        assert tv.record.body.custody_token == 2

        # 3. Inspect outbox frames: custody.moved -> worker_1 AND custody.confirmed -> worker_2.
        moved_frames = [
            (s, json.loads(d.decode("utf-8")), d)
            for s, d, _h in env["js"].published
            if ".work.control.worker_1" in s
        ]
        confirmed_frames = [
            (s, json.loads(d.decode("utf-8")), d)
            for s, d, _h in env["js"].published
            if ".work.control.worker_2" in s
        ]
        assert len(moved_frames) == 1
        assert moved_frames[0][1]["kind"] == "custody.moved"
        assert moved_frames[0][1]["body"]["reason"] == "adopted_elsewhere"
        assert moved_frames[0][1]["body"]["custody_token"] == 1

        assert len(confirmed_frames) == 1
        assert confirmed_frames[0][1]["kind"] == "custody.confirmed"
        assert confirmed_frames[0][1]["body"]["reason"] == "reassigned"
        assert confirmed_frames[0][1]["body"]["custody_token"] == 2

        # 4. Deliver custody.moved to former holder worker_1 -> interrupts active turn & drops without result/cancel!
        w1_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_1", env["w1_id"].runtime, agent_role="worker")
        moved_deliv = _delivery_from_raw(
            env, moved_frames[0][0], moved_frames[0][2], receiver=w1_receiver, scope=f"agent:{TEAM}:worker_1", now=clock.now
        )
        env["js"].published.clear()
        assert await w1_bridge.handle_control_delivery(moved_deliv) is ReplayStatus.NEW
        for _ in range(5):
            await asyncio.sleep(0)
        assert interrupted_turns == [task_id]
        assert worker_1.task_manager.get_task_info(task_id) is None
        assert not worker_1.task_manager.is_execution_cancelled(task_id)
        assert env["js"].published == []  # dropped without sending any task.result!

        # 5. Deliver custody.confirmed(reassigned) to worker_2 -> unlocks execution!
        w2_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_2", env["w2_id"].runtime, agent_role="worker")
        conf_deliv = _delivery_from_raw(
            env, confirmed_frames[0][0], confirmed_frames[0][2], receiver=w2_receiver, scope=f"agent:{TEAM}:worker_2", now=clock.now
        )
        assert await w2_bridge.handle_control_delivery(conf_deliv) is ReplayStatus.NEW
        confirmed_info = worker_2.task_manager.get_task_info(task_id)
        assert confirmed_info is not None
        assert confirmed_info.awaiting_custody is False
        assert confirmed_info.custody_token == 2
        assert confirmed_info.custody_sequence == 3
        assert worker_2.task_manager.get_next_task_to_process() == task_id

        assert w1_bridge._custody_coordinator is not None and w2_bridge._custody_coordinator is not None
        await w1_bridge._custody_coordinator.close()
        await w2_bridge._custody_coordinator.close()

    asyncio.run(_run())


def test_a4_takeover_window_open_retries_with_fresh_request_id_and_terminal_refusal_drops(
    tmp_path: Path,
) -> None:
    """A4: custody_window_open retries with a fresh request_id after window_ends_at and succeeds once
    the window closes; stale_custody retries once with updated token; request_closed drops cleanly."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "a4_retries", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        # worker_1 host record is FRESH -> custody window is still open!
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)

        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")

        for tid in ("task_win_open", "task_closed_refuse", "task_stale_retry"):
            worker_2.task_manager.add_task(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=tid),
                MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", agent_signature=""),
                MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
                owner_person_id="usr_alice",
                protocol1_custody=True,
                protocol1_root_task_id=tid,
                protocol1_origin="delegation",
                awaiting_custody=True,
                awaiting_custody_since=clock.now.isoformat(),
                custody_token=1,
            )

        # Seed task_win_open in team_services with worker_1 holding a fresh custody window.
        env["custody_repo"].record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="task_win_open",
                root_task_id="task_win_open",
                parent_task_id=None,
                request_id="req_win_open",
                task_number=1,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id="msg_win_open",
                authority_token=None,
                person_ref=env["alice_ref"],
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=1),
                now=clock.now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        env["custody_repo"].process_claim(
            team_id=TEAM,
            task_id="task_win_open",
            claimant_agent_id="worker_1",
            claimant_runtime_id=env["w1_id"].runtime,
            claimant_agent_type="Researcher",
            claimant_roles=frozenset({"worker_host"}),
            claimant_agent_types=frozenset({"Researcher"}),
            claimant_session_role="worker",
            claimant_session_id="s-w1",
            custody_window={"renewed_by": "host_record", "seconds": 300},
            now=clock.now,
        )

        seen_request_ids: list[str] = []

        async def _send_custody_decide(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            seen_request_ids.append(body["request_id"])
            verified = env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body=body,
                agent="worker_2",
                session="s-w2",
            )
            return await env["custody_ops"].handle(verified)

        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2,
            w2_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        w2_bridge._custody_decide_sender = _send_custody_decide
        coord = w2_bridge._custody_coordinator
        assert coord is not None

        async def _bridge_decide(tid: str, token: int) -> dict[str, Any]:
            return await w2_bridge.request_custody_decide(task_id=tid, seen_custody_token=token)

        # 1. First attempt while window is open -> retry_window with positive delay; task stays gated!
        tk = PendingCustodyTakeover(task_id="task_win_open", from_holder_agent_id="worker_1", seen_custody_token=1)
        status1, delay1, tk1 = await coord.run_custody_takeover_once(tk, send_custody_decide=_bridge_decide)
        assert status1 == "retry_window"
        assert delay1 is not None and delay1 > 0
        assert worker_2.task_manager.get_task_info("task_win_open") is not None
        assert worker_2.task_manager.get_task_info("task_win_open").awaiting_custody is True

        # Advance clock past custody window + clock tolerance -> second attempt uses a FRESH request_id and succeeds!
        clock.advance(600)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        status2, delay2, _ = await coord.run_custody_takeover_once(
            tk1, send_custody_decide=_bridge_decide, window_retry_attempt=1
        )
        assert status2 == "ok" and delay2 is None
        assert len(seen_request_ids) == 2
        assert seen_request_ids[0] != seen_request_ids[1]

        # 2. Terminal refusal (request_closed) drops adopted task cleanly without sending any result!
        async def _reply_closed(_tid: str, _token: int) -> dict[str, Any]:
            return {"outcome": "request_closed", "message": "Already closed."}

        env["js"].published.clear()
        tk_closed = PendingCustodyTakeover(
            task_id="task_closed_refuse", from_holder_agent_id="worker_1", seen_custody_token=1
        )
        status_c, _, _ = await coord.run_custody_takeover_once(tk_closed, send_custody_decide=_reply_closed)
        assert status_c == "dropped"
        assert worker_2.task_manager.get_task_info("task_closed_refuse") is None
        assert env["js"].published == []

        # 3. stale_custody triggers one retry with updated token from lookup_custody_row!
        async def _reply_stale(_tid: str, _token: int) -> dict[str, Any]:
            return {"outcome": "stale_custody", "current_custody_token": 3, "message": "Token moved."}

        tk_stale = PendingCustodyTakeover(
            task_id="task_stale_retry", from_holder_agent_id="worker_1", seen_custody_token=1
        )
        status_s, _, tk_refreshed = await coord.run_custody_takeover_once(
            tk_stale,
            send_custody_decide=_reply_stale,
            lookup_custody_row=lambda _tid: SimpleNamespace(
                state=STATE_CLAIMED, holder_agent_id="worker_1", custody_token=3
            ),
        )
        assert status_s == "retry_stale"
        assert tk_refreshed.seen_custody_token == 3

        assert w2_bridge._custody_coordinator is not None
        await w2_bridge._custody_coordinator.close()

    asyncio.run(_run())


def test_a4_locally_started_scheduled_run_under_takeover_stays_runnable_without_custody_decide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A4 + C21: A locally-started scheduled worker run has NO team_services_task_custody row.
    When worker_2 takes over worker_1's saved work, commit_task_runtime_recovery transfers the
    ScheduleStore occurrence receipt to worker_2, and prepare_protocol1_takeover_tasks keeps the
    run directly runnable (awaiting_custody=False) WITHOUT calling custody.decide or dropping it."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "a4_local_sched", clock)
    storage_settings = env["custody_repo"].settings
    store = env["schedule_store"]

    sched_id = "sched_a4_local"
    task_id = "task_sched_a4_local"
    store.add(
        ScheduledMessage(
            schedule_id=sched_id,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Local scheduled work"),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(canonical_user_id="usr_alice", scheduled_job_id=sched_id),
                to_named_agent_type="Researcher",
            ),
            interval_ms=3_600_000,
            repeat_count=None,
            next_fire_at=(datetime.now(timezone.utc) + timedelta(hours=6)).isoformat(),
            claim_team_id=TEAM,
            claim_named_agent_type="Researcher",
        )
    )
    occ = ScheduleOccurrenceV1(
        occurrence_id="occ_a4_local",
        schedule_id=sched_id,
        team_id=TEAM,
        named_agent_type="Researcher",
        agent_id="worker_1",
        task_id=task_id,
        owner_canonical_user_id="usr_alice",
        execution_digest="f" * 64,
        claim_token="clm_a4_local",
        state="admitted",
        due_at=(NOW - timedelta(minutes=5)).isoformat(),
        admitted_at_utc=NOW - timedelta(minutes=5),
    )
    with store.worker_records._connect() as conn:
        s_col, d_col, a_col, f_col = occurrence_index_columns(occ)
        conn.execute(
            "INSERT INTO schedule_occurrences("
            "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
            "state,due_at,admitted_at,finished_at,payload_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                occ.occurrence_id, occ.schedule_id, occ.task_id, occ.team_id,
                occ.owner_canonical_user_id, occ.agent_id, s_col, d_col, a_col, f_col,
                occ.model_dump_json(),
            ),
        )
        conn.commit()

    # worker_1 saved the locally-started scheduled run (protocol1_custody=False, no team_services row).
    worker_1 = _real_agent(storage_settings, agent_id="worker_1")
    worker_1.task_manager.add_task(
        Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Local scheduled work"),
        MessageHeader(from_agent_id="scheduler", to_routing_path="worker_1", agent_signature=""),
        MessageMeta(
            from_agent_name="scheduler",
            to_named_agent_type="Researcher",
            gateway_context=GatewayContext(canonical_user_id="usr_alice", scheduled_job_id=sched_id),
        ),
        owner_person_id="usr_alice",
        protocol1_custody=False,
        awaiting_custody=False,
    )
    assert env["custody_repo"].get(TEAM, task_id) is None

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        worker_2._schedule_store = store

        decide_calls: list[dict[str, Any]] = []

        async def _forbid_custody_decide(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            decide_calls.append(body)
            raise AssertionError("Locally-started scheduled run must NOT call custody.decide")

        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2,
            w2_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        w2_bridge._custody_decide_sender = _forbid_custody_decide
        w2_bridge._session_ready = True
        worker_2._protocol1_work_bridge = w2_bridge

        monkeypatch.setattr(
            runtime_recovery,
            "gone_owner_ids",
            AsyncMock(side_effect=lambda _agent, ids, **_kw: [o for o in ids if o == "worker_1"]),
        )
        await runtime_recovery.recover_runtime_after_restart(worker_2)
        await w2_bridge.rearm_awaiting_tasks_if_ready()

        # Receipt moved to worker_2, task is directly runnable without awaiting_custody, zero custody.decide calls!
        transferred_occ = store.worker_records.for_task(task_id, TEAM)
        assert transferred_occ is not None and transferred_occ.agent_id == "worker_2"
        adopted = worker_2.task_manager.get_task_info(task_id)
        assert adopted is not None
        assert adopted.awaiting_custody is False
        assert worker_2.task_manager.get_next_task_to_process() == task_id
        assert decide_calls == []

        assert w2_bridge._custody_coordinator is not None
        await w2_bridge._custody_coordinator.close()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "backend",
    ["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])],
)
def test_a4_runtime_task_custody_migrates_and_drops_idempotently(backend: str, tmp_path: Path) -> None:
    """A4: Legacy runtime_task_custody rows migrate into team_services_task_custody and the
    retired table + index are dropped idempotently on both SQLite and PostgreSQL."""

    run = uuid4().hex[:8]
    team_id = f"team_a4_{run}"
    task_id = f"task_legacy_{run}"
    if backend == "postgres":
        dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL retirement test")
        storage = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": dsn}})
    else:
        storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "retire.db")))

    from storage.sql_dialect import POSTGRES

    runtime_repo = create_runtime_state_repository(storage)
    p = runtime_repo._dialect.bind  # type: ignore[attr-defined]
    is_pg = runtime_repo._dialect == POSTGRES  # type: ignore[attr-defined]

    def _legacy_table_exists(conn: Any) -> bool:
        if is_pg:
            return conn.execute("SELECT to_regclass(%s)", (LEGACY_CUSTODY_TABLE,)).fetchone()[0] is not None
        return (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
                (LEGACY_CUSTODY_TABLE,),
            ).fetchone()
            is not None
        )

    # Seed legacy runtime_task_custody table + row.
    with runtime_repo._connect() as conn:  # type: ignore[attr-defined]
        conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {LEGACY_CUSTODY_TABLE} (
                team_id TEXT NOT NULL,
                task_id TEXT NOT NULL,
                holder_agent_id TEXT NOT NULL,
                holder_named_agent_type TEXT,
                claimed_at TEXT NOT NULL,
                PRIMARY KEY (team_id, task_id)
            )"""
        )
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS idx_{LEGACY_CUSTODY_TABLE}_holder ON {LEGACY_CUSTODY_TABLE}(holder_agent_id)"
        )
        conn.execute(
            f"INSERT INTO {LEGACY_CUSTODY_TABLE} (team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) "
            f"VALUES ({p}, {p}, {p}, {p}, {p})",
            (team_id, task_id, "worker_legacy_a4", "Researcher", NOW.isoformat()),
        )
        conn.commit()
        assert _legacy_table_exists(conn) is True

    # Re-initializing RuntimeStateRepository detects legacy table, migrates row, and drops table!
    runtime_repo_2 = create_runtime_state_repository(storage)
    with runtime_repo_2._connect() as conn:  # type: ignore[attr-defined]
        assert _legacy_table_exists(conn) is False

    custody_repo = TeamCustodyRepository(storage)
    migrated = custody_repo.get(team_id, task_id)
    assert migrated is not None
    assert migrated.state == STATE_CLAIMED
    assert migrated.holder_agent_id == "worker_legacy_a4"
    assert migrated.holder_agent_type == "Researcher"

    # Second pass on both repositories is strictly idempotent after the drop.
    create_runtime_state_repository(storage)
    custody_repo_2 = TeamCustodyRepository(storage)
    assert custody_repo_2.get(team_id, task_id) is not None
    with runtime_repo_2._connect() as conn:  # type: ignore[attr-defined]
        assert _legacy_table_exists(conn) is False


def test_a4_09_sqlite_fixture_retires_runtime_task_custody_cleanly(tmp_path: Path) -> None:
    """A4: Loading the real 0.9-sqlite.sql fixture (which defines runtime_task_custody) and
    initializing TeamCustodyRepository migrates any rows and drops runtime_task_custody."""

    from tests.upgrade_schemas import read_schema_statements

    fixture_path = Path(__file__).parent / "fixtures" / "upgrade" / "0.9-sqlite.sql"
    db_path = tmp_path / "from_09.db"
    with sqlite3.connect(str(db_path)) as conn:
        for stmt in read_schema_statements(fixture_path):
            if "USING vec0" in stmt:
                continue
            conn.execute(stmt)
        conn.execute(
            "INSERT INTO runtime_task_custody(team_id, task_id, holder_agent_id, holder_named_agent_type, claimed_at) "
            "VALUES (?, ?, ?, ?, ?)",
            ("team_09", "task_09_1", "lead_09", "TeamArchitect", NOW.isoformat()),
        )
        conn.commit()

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    custody = TeamCustodyRepository(storage)
    row = custody.get("team_09", "task_09_1")
    assert row is not None and row.holder_agent_id == "lead_09"

    with sqlite3.connect(str(db_path)) as conn:
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='runtime_task_custody'"
            ).fetchone()
            is None
        )
        assert (
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='index' AND name='idx_runtime_task_custody_holder'"
            ).fetchone()
            is None
        )


def _attach_authority_verifier(agent: SimpleNamespace, env: dict[str, Any], clock: _FakeClock) -> None:
    from access_control.authority_verifier import AuthorityTokenVerifier

    agent.task_manager.runtime_state_store._repository._authority_verifier = AuthorityTokenVerifier(  # type: ignore[attr-defined]
        trust=env["store"],
        people=env["people"].store,
        clock=lambda: clock.now,
    )


def _seed_claimed_task(
    env: dict[str, Any],
    *,
    task_id: str,
    holder_agent_id: str,
    holder_host_id: Any,
    holder_session_id: str,
    claimed_at: datetime,
    authority_token: dict[str, Any] | None = None,
    window_seconds: int = 300,
) -> None:
    env["custody_repo"].record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="delegation",
            requester_id="lead_1",
            requester_target="agent",
            target_kind="pool",
            target_id="Researcher",
            dispatch_message_id=f"msg_{task_id}",
            authority_token=authority_token,
            person_ref=env["alice_ref"],
            schedule_id=None,
            objective_id=None,
            copy_expires_at=claimed_at + timedelta(hours=2),
            now=claimed_at,
            sender_roles=frozenset({"lead_host"}),
            sender_agent_id="lead_1",
            sender_session_role="lead",
        )
    )
    env["custody_repo"].process_claim(
        team_id=TEAM,
        task_id=task_id,
        claimant_agent_id=holder_agent_id,
        claimant_runtime_id=holder_host_id.runtime,
        claimant_agent_type="Researcher",
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"Researcher"}),
        claimant_session_role="worker",
        claimant_session_id=holder_session_id,
        custody_window={"renewed_by": "host_record", "seconds": window_seconds},
        now=claimed_at,
    )


def test_c26_takeover_loop_survives_unreachable_over_six_tries_then_confirms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C26 (Lead Ruling #22, loop test a): team_services unreachable for >6 tries (8 failures)
    must NEVER delete adopted saved work; loop retries at capped backoff with fresh request_ids,
    emits a delayed-takeover warning, and confirms takeover once team_services recovers."""

    from custom_agents import protocol1_custody_runtime as pcr

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c26_unreach", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        # worker_1's host record was written at startup; advance past team_services startup grace +
        # worker_1's custody window while worker_2 stays live.
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        clock.advance(600)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        tid = "task_c26_unreach"
        auth = root_task_token(
            env["gw_id"], team=TEAM, person_ref=env["alice_ref"], root_task_id=tid,
            request_id="req_unreach", issued=clock.now - timedelta(minutes=15), lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env, task_id=tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now - timedelta(minutes=15), authority_token=auth,
        )

        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        _attach_authority_verifier(worker_2, env, clock)
        worker_2.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="adopted work"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid,
            protocol1_origin="delegation",
            awaiting_custody=True,
            awaiting_custody_since=clock.now.isoformat(),
            custody_token=1,
        )

        request_ids: list[str] = []

        async def _send(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            request_ids.append(body["request_id"])
            if len(request_ids) <= 8:
                raise TimeoutError("svc.team unreachable")
            await env["write_host_record"](env["w2_id"], issued_at=clock.now)
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        bridge._custody_decide_sender = _send
        coord = bridge.custody_coordinator
        assert coord is not None

        slept: list[float] = []
        real_sleep = asyncio.sleep

        async def _fast_sleep(delay: float, *_a: Any, **_k: Any) -> None:
            slept.append(float(delay))
            clock.advance(float(delay))
            await real_sleep(0)

        monkeypatch.setattr(pcr.asyncio, "sleep", _fast_sleep)

        async def _decide(t: str, tok: int) -> dict[str, Any]:
            return await bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        env["js"].published.clear()
        with caplog.at_level(logging.WARNING):
            await coord._run_takeover_loop(
                PendingCustodyTakeover(task_id=tid, from_holder_agent_id="worker_1", seen_custody_token=1),
                send_custody_decide=_decide,
                lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            )
        monkeypatch.setattr(pcr.asyncio, "sleep", real_sleep)

        assert len(request_ids) == 9
        assert len(set(request_ids)) == 9
        assert all(d <= pcr.DEFAULT_TAKEOVER_RETRY_MAX_SECONDS for d in slept)
        assert "event=protocol1_takeover_delayed" in caplog.text
        assert worker_2.task_manager.get_task_info(tid) is not None

        # Deliver custody.confirmed to worker_2 -> confirms and unlocks execution!
        w2_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_2", env["w2_id"].runtime, agent_role="worker")
        confirmed_msgs = [
            (s, raw)
            for s, raw, _h in env["js"].published
            if ".work.control.worker_2" in s and json.loads(raw.decode("utf-8"))["kind"] == "custody.confirmed"
        ]
        assert len(confirmed_msgs) == 1
        assert (
            await bridge.handle_control_delivery(
                _delivery_from_raw(env, confirmed_msgs[0][0], confirmed_msgs[0][1], receiver=w2_receiver, scope=f"agent:{TEAM}:worker_2", now=clock.now)
            )
            is ReplayStatus.NEW
        )
        info = worker_2.task_manager.get_task_info(tid)
        assert info is not None and info.awaiting_custody is False and info.custody_token == 2
        await coord.close()

    asyncio.run(_run())


def test_c26_takeover_loop_survives_window_open_over_six_tries_and_session_not_ready_then_confirms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C26 (Lead Ruling #22, loop test b): custody_window_open for >6 tries (7 tries) PLUS
    not_allowed (replacement session not visible yet) must NEVER delete adopted saved work;
    once the window closes and the session is visible, takeover confirms cleanly."""

    from custom_agents import protocol1_custody_runtime as pcr

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c26_win_open", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        tid = "task_c26_win_loop"
        auth = root_task_token(
            env["gw_id"], team=TEAM, person_ref=env["alice_ref"], root_task_id=tid,
            request_id="req_win_loop", issued=clock.now, lifetime_seconds=36_000,
        )
        _seed_claimed_task(
            env, task_id=tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now, authority_token=auth,
        )

        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        worker_2.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="window loop work"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid,
            protocol1_origin="delegation",
            awaiting_custody=True,
            awaiting_custody_since=clock.now.isoformat(),
            custody_token=1,
        )

        request_ids: list[str] = []
        outcomes: list[str] = []

        async def _send(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            request_ids.append(body["request_id"])
            attempt = len(request_ids)
            if attempt <= 7:
                # Keep worker_1's host alive across 7 attempts (>6) -> real custody_window_open!
                await env["write_host_record"](env["w1_id"], issued_at=clock.now)
                verified = env["verify_svc_team_frame"](
                    env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
                )
                reply = await env["custody_ops"].handle(verified)
                outcomes.append(str(reply.get("outcome")))
                return reply
            if attempt == 8:
                # Replacement session not yet visible on team_services -> retryable not_allowed!
                outcomes.append("not_allowed_session")
                return {"outcome": "not_allowed", "message": "Target agent worker_2 has no open session."}
            # Attempt 9+: advance past worker_1's window without renewing w1 -> real ok!
            clock.advance(400)
            await env["write_host_record"](env["w2_id"], issued_at=clock.now)
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            reply = await env["custody_ops"].handle(verified)
            outcomes.append(str(reply.get("outcome")))
            return reply

        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        bridge._custody_decide_sender = _send
        coord = bridge.custody_coordinator
        assert coord is not None

        real_sleep = asyncio.sleep

        async def _fast_sleep(delay: float, *_a: Any, **_k: Any) -> None:
            clock.advance(float(delay))
            await real_sleep(0)

        monkeypatch.setattr(pcr.asyncio, "sleep", _fast_sleep)

        async def _decide(t: str, tok: int) -> dict[str, Any]:
            return await bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        env["js"].published.clear()
        with caplog.at_level(logging.WARNING):
            await coord._run_takeover_loop(
                PendingCustodyTakeover(task_id=tid, from_holder_agent_id="worker_1", seen_custody_token=1),
                send_custody_decide=_decide,
                lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            )
        monkeypatch.setattr(pcr.asyncio, "sleep", real_sleep)

        assert outcomes[:7] == ["custody_window_open"] * 7
        assert outcomes[7] == "not_allowed_session"
        assert outcomes[8] == "ok"
        assert len(set(request_ids)) == 9
        assert "event=protocol1_takeover_delayed" in caplog.text
        assert worker_2.task_manager.get_task_info(tid) is not None
        row = env["custody_repo"].get(TEAM, tid)
        assert row is not None and row.holder_agent_id == "worker_2" and row.custody_token == 2
        await coord.close()

    asyncio.run(_run())


def test_c26_replacement_restart_while_takeover_pending_survives_and_confirms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C26 (Lead Ruling #22, test c): Replacement adopts a gone holder's task, then restarts
    while takeover is still pending (custody still claimed by worker_1 in team_services).
    After restart, recovery preserves the task, re-arms the takeover loop, and confirms custody."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c26_restart", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        clock.advance(600)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        tid = "task_c26_restart"
        auth = root_task_token(
            env["gw_id"], team=TEAM, person_ref=env["alice_ref"], root_task_id=tid,
            request_id="req_restart", issued=clock.now - timedelta(minutes=15), lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env, task_id=tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now - timedelta(minutes=15), authority_token=auth,
        )

        # Save worker_1's snapshot.
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="Survive restart"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid,
            protocol1_origin="delegation",
            awaiting_custody=False,
            custody_token=1,
            custody_sequence=1,
        )

        # First start of worker_2: adopts worker_1's snapshot; takeover is pending (team_services not called yet).
        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_1"]))
        worker_2_first = _real_agent(storage_settings, agent_id="worker_2")
        w2_host_1 = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge_1 = build_agent_protocol1_work_bridge(
            worker_2_first, w2_host_1, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        worker_2_first._protocol1_work_bridge = w2_bridge_1
        await runtime_recovery.recover_runtime_after_restart(worker_2_first)

        info_before_restart = worker_2_first.task_manager.get_task_info(tid)
        assert info_before_restart is not None
        assert info_before_restart.awaiting_custody is True
        assert info_before_restart.takeover_from_agent_id == "worker_1"
        assert env["custody_repo"].get(TEAM, tid).holder_agent_id == "worker_1"
        assert w2_bridge_1.custody_coordinator is not None
        await w2_bridge_1.custody_coordinator.close()

        # Second start of worker_2 (restart while takeover is STILL pending!):
        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=[]))
        worker_2_restarted = _real_agent(storage_settings, agent_id="worker_2")
        _attach_authority_verifier(worker_2_restarted, env, clock)
        w2_host_2 = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge_2 = build_agent_protocol1_work_bridge(
            worker_2_restarted, w2_host_2, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        async def _send_decide(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        w2_bridge_2._custody_decide_sender = _send_decide
        w2_bridge_2._session_ready = True
        worker_2_restarted._protocol1_work_bridge = w2_bridge_2

        await runtime_recovery.recover_runtime_after_restart(worker_2_restarted)
        restored_info = worker_2_restarted.task_manager.get_task_info(tid)
        assert restored_info is not None
        assert restored_info.awaiting_custody is True
        assert restored_info.takeover_from_agent_id == "worker_1"

        env["js"].published.clear()
        rearmed = await w2_bridge_2.rearm_awaiting_tasks_if_ready()
        assert rearmed == 1
        coord_2 = w2_bridge_2.custody_coordinator
        assert coord_2 is not None
        takeover_task = coord_2._takeover_tasks.get(tid)
        if takeover_task is not None:
            await takeover_task

        assert env["custody_repo"].get(TEAM, tid).holder_agent_id == "worker_2"
        w2_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_2", env["w2_id"].runtime, agent_role="worker")
        confirmed = [
            (s, raw)
            for s, raw, _h in env["js"].published
            if ".work.control.worker_2" in s and json.loads(raw.decode("utf-8"))["kind"] == "custody.confirmed"
        ]
        assert len(confirmed) == 1
        await w2_bridge_2.handle_control_delivery(
            _delivery_from_raw(env, confirmed[0][0], confirmed[0][1], receiver=w2_receiver, scope=f"agent:{TEAM}:worker_2", now=clock.now)
        )
        final_info = worker_2_restarted.task_manager.get_task_info(tid)
        assert final_info is not None and final_info.awaiting_custody is False and final_info.takeover_from_agent_id is None
        assert final_info.custody_token == 2
        await coord_2.close()

    asyncio.run(_run())


def test_c26_c03_gate_live_holder_with_open_custody_window_keeps_active_runtime_without_custody_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C26 (Lead Ruling #22, C03 gate test d): When a live holder's custody window is still open,
    a false positive in gone_owner_ids must NOT overwrite or delete the live holder's
    active_task_runtime row; the live holder keeps saving with zero RuntimeCustodyLost.
    Once the holder's window actually closes, takeover proceeds cleanly."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c26_c03_gate", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        # worker_1's host record is FRESH -> custody window is OPEN!
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        tid = "task_c26_live_holder"
        auth = root_task_token(
            env["gw_id"], team=TEAM, person_ref=env["alice_ref"], root_task_id=tid,
            request_id="req_c03", issued=clock.now, lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env, task_id=tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now, authority_token=auth,
        )

        # worker_1 is ALIVE and has saved work in active_task_runtime.
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="Live holder work"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid,
            protocol1_origin="delegation",
            awaiting_custody=False,
            custody_token=1,
            custody_sequence=1,
        )

        # False positive: gone_owner_ids wrongly judges worker_1 gone while its custody window is OPEN!
        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_1"]))
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(
                identity=w2_identity,
                nc=SimpleNamespace(jetstream=lambda: env["js"]),
                js=env["js"],
                records=env["records"],
                trust=env["persistent"],
            ),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        worker_2._protocol1_work_bridge = w2_bridge
        worker_2._protocol1_host = w2_host

        with caplog.at_level(logging.WARNING):
            await runtime_recovery.recover_runtime_after_restart(worker_2)

        assert "event=takeover_deferred_custody_window_open" in caplog.text
        # worker_2 did NOT touch worker_1's active_task_runtime row!
        assert worker_2.task_manager.get_task_info(tid) is None
        assert len(worker_1.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1

        # Live holder worker_1 continues saving mutations with ZERO RuntimeCustodyLost!
        entry = worker_1.task_manager.append_history_entry(tid, "Live holder checkpoint saved cleanly")
        assert entry is not None
        assert worker_1.task_manager.get_task_info(tid) is not None

        assert w2_bridge.custody_coordinator is not None
        await w2_bridge.custody_coordinator.close()

        # Now worker_1 actually goes silent past custody window + clock tolerance -> takeover proceeds!
        clock.advance(400)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        worker_2_after = _real_agent(storage_settings, agent_id="worker_2")
        w2_bridge_after = build_agent_protocol1_work_bridge(
            worker_2_after, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        worker_2_after._protocol1_work_bridge = w2_bridge_after
        worker_2_after._protocol1_host = w2_host
        await runtime_recovery.recover_runtime_after_restart(worker_2_after)

        adopted = worker_2_after.task_manager.get_task_info(tid)
        assert adopted is not None and adopted.awaiting_custody is True and adopted.takeover_from_agent_id == "worker_1"
        assert w2_bridge_after.custody_coordinator is not None
        await w2_bridge_after.custody_coordinator.close()

    asyncio.run(_run())


def test_c28_custody_moved_release_callbacks_per_reason_and_unconfirmed_skips_release_tasks(
    tmp_path: Path,
) -> None:
    """C28(1) + C29(5) (Probe C):
    - Confirmed task dropped by custody.moved runs TaskManager.notify_task_released callbacks for
      reassigned, withdrawn, and cancelled, and does NOT run them for adopted_elsewhere (where
      the replacement took over the delegation records with the saved work).
    - Confirmed task dropped by custody.moved calls custody_loss.release_tasks (recording
      released_task_ids); unconfirmed tasks (awaiting_custody=True) do NOT call release_tasks
      or notify_task_released."""

    from custom_agents.protocol1_custody_runtime import (
        CUSTODY_MOVED_ADOPTED_ELSEWHERE,
        CUSTODY_MOVED_CANCELLED,
        CUSTODY_MOVED_CLAIMED_ELSEWHERE,
        CUSTODY_MOVED_REASSIGNED,
        CUSTODY_MOVED_WITHDRAWN,
    )
    from custom_agents.protocol1_delegation import DecodedCustodyMoved

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c28_release_cb", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1._running_turns = {}

        released_callbacks: list[str] = []
        worker_1.task_manager.add_task_release_callback(released_callbacks.append)
        interrupted: list[str] = []

        async def _interrupt(_a: Any, *, root_task_id: str, **_kw: Any) -> Any:
            interrupted.append(root_task_id)
            return SimpleNamespace(task_id=root_task_id)

        install_custody_listeners(worker_1, interrupt_turn=_interrupt)
        w1_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker_1, w1_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        coord = bridge.custody_coordinator
        assert coord is not None

        for reason in (
            CUSTODY_MOVED_REASSIGNED,
            CUSTODY_MOVED_WITHDRAWN,
            CUSTODY_MOVED_CANCELLED,
            CUSTODY_MOVED_ADOPTED_ELSEWHERE,
        ):
            tid = f"task_confirmed_{reason}"
            worker_1.task_manager.add_task(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=reason),
                MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
                MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
                owner_person_id="usr_alice",
                protocol1_custody=True,
                protocol1_root_task_id=tid,
                protocol1_origin="delegation",
                awaiting_custody=False,
                custody_token=1,
                custody_sequence=1,
            )
            outcome = await coord.handle_custody_moved(
                DecodedCustodyMoved(task_id=tid, custody_token=1, sequence=5, reason=reason)
            )
            assert outcome == "dropped"
            assert worker_1.task_manager.get_task_info(tid) is None
            assert tid in worker_1._custody_release.released_task_ids

        # Delegated-stop callbacks ran ONLY for reassigned, withdrawn, cancelled — NOT adopted_elsewhere!
        assert set(released_callbacks) == {
            f"task_confirmed_{CUSTODY_MOVED_REASSIGNED}",
            f"task_confirmed_{CUSTODY_MOVED_WITHDRAWN}",
            f"task_confirmed_{CUSTODY_MOVED_CANCELLED}",
        }

        # Unconfirmed tasks (awaiting_custody=True) must NOT run notify_task_released OR custody_loss.release_tasks.
        released_callbacks.clear()
        for reason in (CUSTODY_MOVED_CLAIMED_ELSEWHERE, CUSTODY_MOVED_WITHDRAWN, CUSTODY_MOVED_CANCELLED):
            tid = f"task_unconfirmed_{reason}"
            worker_1.task_manager.add_task(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=reason),
                MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
                MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
                owner_person_id="usr_alice",
                protocol1_custody=True,
                protocol1_root_task_id=tid,
                protocol1_origin="delegation",
                awaiting_custody=True,
                awaiting_custody_since=clock.now.isoformat(),
                custody_token=None,
                custody_sequence=0,
            )
            outcome = await coord.handle_custody_moved(
                DecodedCustodyMoved(task_id=tid, custody_token=1, sequence=5, reason=reason)
            )
            assert outcome == "dropped"
            assert tid not in worker_1._custody_release.released_task_ids
        assert released_callbacks == []
        await coord.close()

    asyncio.run(_run())


def test_c28_stale_executing_taken_over_task_fails_after_custody_confirmed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C28(2): With restart_executing_task_grace_seconds set, a stale executing taken-over task
    does NOT fail while awaiting_custody (and is not enqueued to re-run); once custody.confirmed
    arrives, recovery fails the task and sends the error response while holding confirmed custody."""

    from custom_messages.enums import ProgressState

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c28_stale", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        clock.advance(600)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        tid = "task_c28_stale_exec"
        auth = root_task_token(
            env["gw_id"], team=TEAM, person_ref=env["alice_ref"], root_task_id=tid,
            request_id="req_stale_exec", issued=clock.now - timedelta(minutes=15), lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env, task_id=tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now - timedelta(minutes=15), authority_token=auth,
        )

        # worker_1 saved the task in IN_PROGRESS 10 minutes ago (stale beyond 60s grace).
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="In-flight tool call"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid,
            protocol1_origin="delegation",
            awaiting_custody=False,
            custody_token=1,
            custody_sequence=1,
        )
        stale_ts = (clock.now - timedelta(minutes=10)).isoformat()
        worker_1.task_manager.update_main_task_state(tid, ProgressState.IN_PROGRESS, stale_ts)
        with sqlite3.connect(str(storage_settings.sqlite_path)) as conn:
            conn.execute(
                "UPDATE active_task_runtime SET updated_at = ? WHERE owner_agent_id = 'worker_1'",
                (stale_ts,),
            )
            conn.commit()

        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_1"]))
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        _attach_authority_verifier(worker_2, env, clock)
        worker_2._recovery_retry_deadline_seconds = lambda: 60.0
        worker_2._parse_iso_timestamp = lambda raw: datetime.fromisoformat(raw) if raw else None
        worker_2._finalize_conversation_turn = AsyncMock()
        error_responses: list[tuple[str, int | None, str]] = []

        async def _record_error_response(
            task: Task, _hdr: Any, _meta: Any, reason: str, *, custody_token: int | None = None
        ) -> None:
            error_responses.append((task.task_id, custody_token, reason))

        worker_2._send_task_error_response = _record_error_response
        admitted_wakes: list[bool] = []
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: admitted_wakes.append(True), clock=lambda: clock.now
        )

        async def _send_decide(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        w2_bridge._custody_decide_sender = _send_decide
        w2_bridge._session_ready = True
        worker_2._protocol1_work_bridge = w2_bridge

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        info_gated = worker_2.task_manager.get_task_info(tid)
        assert info_gated is not None
        assert info_gated.awaiting_custody is True
        assert info_gated.fail_stale_on_custody_confirmed is True
        # Not failed yet before custody.confirmed, and no premature error response!
        assert error_responses == []
        assert info_gated.state != ProgressState.FAILED

        # Run custody.decide -> deliver custody.confirmed(token=2) -> fails stale task with confirmed custody!
        env["js"].published.clear()
        await w2_bridge.rearm_awaiting_tasks_if_ready()
        coord = w2_bridge.custody_coordinator
        assert coord is not None
        tk_task = coord._takeover_tasks.get(tid)
        if tk_task is not None:
            await tk_task

        w2_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_2", env["w2_id"].runtime, agent_role="worker")
        confirmed = [
            (s, raw)
            for s, raw, _h in env["js"].published
            if ".work.control.worker_2" in s and json.loads(raw.decode("utf-8"))["kind"] == "custody.confirmed"
        ]
        assert len(confirmed) == 1
        await w2_bridge.handle_control_delivery(
            _delivery_from_raw(env, confirmed[0][0], confirmed[0][1], receiver=w2_receiver, scope=f"agent:{TEAM}:worker_2", now=clock.now)
        )

        assert len(error_responses) == 1
        assert error_responses[0][0] == tid
        assert error_responses[0][1] == 2  # sent AFTER custody.confirmed!
        assert "stale" in error_responses[0][2].lower()
        assert admitted_wakes == []  # did NOT wake execution for the stale failed task!
        await coord.close()

    asyncio.run(_run())


def test_c28_retire_runtime_snapshots_closes_custody_and_upkeep_closes_ended_legacy_migrated(
    tmp_path: Path,
) -> None:
    """C28(3):
    1. retire_runtime_snapshots closes open team_services_task_custody rows for retired owners
       (atomically offline in SQL, or via stop_task_fn online).
    2. TeamCustodyService.maintain() closes migrated LEGACY_MIGRATION_REQUESTER rows whose tasks
       ended without sending a protocol 1 task.result (archived in completed_tasks or cleared from
       active_task_runtime_records)."""

    from storage.runtime_snapshot_maintenance import retire_runtime_snapshots
    from storage.task_archive_repository import create_task_archive_repository
    from storage.team_custody_repository import STATE_CANCELLED, STATE_COMPLETED

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c28_retire", clock)
    storage = env["custody_repo"].settings
    create_runtime_state_repository(storage)

    # 1a. Offline retirement closes claimed custody row atomically and marks team_view_dirty.
    _seed_claimed_task(
        env,
        task_id="task_retire_offline",
        holder_agent_id="owner_broken_1",
        holder_host_id=env["w1_id"],
        holder_session_id="s-broken-1",
        claimed_at=clock.now,
    )
    with sqlite3.connect(str(storage.sqlite_path)) as conn:
        conn.execute(
            "INSERT INTO active_task_runtime(owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("owner_broken_1", "Broken-1", TEAM, "Researcher", '{"schema_version": 999}', clock.now.isoformat()),
        )
        conn.commit()

    archived_ids = retire_runtime_snapshots(
        storage, team_id=TEAM, owner_agent_ids=["owner_broken_1"], reason="unsupported_schema"
    )
    assert len(archived_ids) == 1
    retired_row = env["custody_repo"].get(TEAM, "task_retire_offline")
    assert retired_row is not None
    assert retired_row.state == STATE_CANCELLED
    assert retired_row.is_terminal is True
    assert retired_row.team_view_dirty is True

    # 1b. Online retirement with stop_task_fn forwards each retired claimed task to task.stop.
    _seed_claimed_task(
        env,
        task_id="task_retire_online",
        holder_agent_id="owner_broken_2",
        holder_host_id=env["w2_id"],
        holder_session_id="s-broken-2",
        claimed_at=clock.now,
    )
    with sqlite3.connect(str(storage.sqlite_path)) as conn:
        conn.execute(
            "INSERT INTO active_task_runtime(owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, runtime_state_json, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            ("owner_broken_2", "Broken-2", TEAM, "Researcher", '{"schema_version": 999}', clock.now.isoformat()),
        )
        conn.commit()
    stop_calls: list[tuple[str, str]] = []
    retire_runtime_snapshots(
        storage,
        team_id=TEAM,
        owner_agent_ids=["owner_broken_2"],
        reason="online_retire",
        stop_task_fn=lambda tid, rsn: stop_calls.append((tid, rsn)),
    )
    assert stop_calls == [("task_retire_online", "runtime_snapshot_retired:online_retire")]

    # 2. Migrated LEGACY_MIGRATION_REQUESTER rows whose tasks ended without protocol 1 task.result
    #    close cleanly during TeamCustodyService.maintain().
    with sqlite3.connect(str(storage.sqlite_path)) as conn:
        conn.execute(
            "CREATE TABLE runtime_task_custody ("
            "team_id TEXT NOT NULL, task_id TEXT NOT NULL, holder_agent_id TEXT NOT NULL, "
            "holder_named_agent_type TEXT, claimed_at TEXT NOT NULL, PRIMARY KEY (team_id, task_id))"
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            (TEAM, "task_legacy_archived", "worker_old_1", "Researcher", clock.now.isoformat()),
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            (TEAM, "task_legacy_cleared", "worker_old_2", "Researcher", clock.now.isoformat()),
        )
        conn.commit()
    TeamCustodyRepository(storage)  # migrates & drops runtime_task_custody

    create_task_archive_repository(storage).save_completed_task(
        archive_id="arch_legacy_1",
        task_id="task_legacy_archived",
        owner_agent_id="worker_old_1",
        owner_agent_name="worker_old_1",
        team_id=TEAM,
        task_json=Task(task_id="task_legacy_archived", task_type=MessageMetaType.REQUEST, problem_statement="done").model_dump_json(),
        status="completed",
    )
    # task_legacy_cleared has no row in active_task_runtime_records (owner cleared saved work without result).
    assert env["custody_repo"].get(TEAM, "task_legacy_archived").state == STATE_CLAIMED
    assert env["custody_repo"].get(TEAM, "task_legacy_cleared").state == STATE_CLAIMED

    async def _maintain() -> None:
        await env["custody_svc"].maintain()

    asyncio.run(_maintain())
    row_archived = env["custody_repo"].get(TEAM, "task_legacy_archived")
    row_cleared = env["custody_repo"].get(TEAM, "task_legacy_cleared")
    assert row_archived is not None and row_archived.state == STATE_COMPLETED
    assert row_cleared is not None and row_cleared.state == STATE_COMPLETED
