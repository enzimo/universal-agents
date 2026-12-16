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
from typing import Any, Sequence
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from access_control.authority_verifier import AuthorityTokenVerifier, set_process_verifier
from access_control.ownership import request_context_id
from custom_agents import runtime_recovery
from custom_agents.control_runtime import register_protocol1_stop_executor_hook
from custom_agents.custody_loss import install_custody_listeners
from custom_agents.protocol1_custody_runtime import PendingCustodyTakeover
from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
from custom_agents.task_manager import TaskManager
from custom_agents.task_message_runtime import register_pool_root_finalizer_hook
from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
from custom_agents.worker_handback_runtime import register_confirmation_timeout_handback_hook
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from protocol1_durable.durable_receiver import DurableDelivery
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

register_protocol1_stop_executor_hook()
register_protocol1_steering_hooks()
runtime_recovery.register_protocol1_recovery_hooks()
register_confirmation_timeout_handback_hook()
register_pool_root_finalizer_hook()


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
        _conversation_store=None,
        _schedule_store=None,
        _active_turn_task_id=None,
        _active_turn_handle=None,
        _should_exit=asyncio.Event(),
        _owned_tasks=set(),
        _request_subtask_stop=AsyncMock(return_value=True),
        _send_task_error_response=AsyncMock(),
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
        req_id = request_context_id(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Investigate metrics")
        )
        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=task_id,
            request_id=req_id,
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
                request_id=req_id,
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
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        _attach_authority_verifier(worker_2, env, clock)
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

        # 1. Replacement worker_2 runs startup recovery: task is queued for pre-adoption custody.decide
        #    and worker_1's active_task_runtime row stays untouched until team_services approves (C30)!
        monkeypatch.setattr(
            runtime_recovery,
            "gone_owner_ids",
            AsyncMock(side_effect=lambda _agent, ids, **_kw: [o for o in ids if o == "worker_1"]),
        )
        await runtime_recovery.recover_runtime_after_restart(worker_2)

        assert worker_2.task_manager.get_task_info(task_id) is None
        assert worker_2.task_manager.get_next_task_to_process() is None
        assert w2_bridge._custody_coordinator is not None
        assert task_id in w2_bridge._custody_coordinator._pending_takeovers
        assert len(worker_1.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1

        # 2. Rearm triggers custody.decide -> team_services approves takeover -> incremental adoption!
        env["js"].published.clear()
        rearmed = await w2_bridge.rearm_awaiting_tasks_if_ready()
        assert rearmed == 1
        await asyncio.wait_for(decide_done.wait(), timeout=5.0)
        tk_task = w2_bridge._custody_coordinator._takeover_tasks.get(task_id)
        if tk_task is not None:
            await tk_task
        assert len(decide_requests) == 1
        assert decide_replies == [{"outcome": "ok", "custody_token": 2, "holder": "worker_2"}], decide_replies
        assert decide_requests[0]["task_id"] == task_id
        assert decide_requests[0]["seen_custody_token"] == 1
        assert decide_requests[0]["decision"] == {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}}

        # After custody.decide(ok) and before custody.confirmed, worker_2 holds the adopted task
        # gated behind awaiting_custody=True!
        adopted_info = worker_2.task_manager.get_task_info(task_id)
        assert adopted_info is not None
        assert adopted_info.protocol1_custody is True
        assert adopted_info.awaiting_custody is True
        assert worker_2.task_manager.get_next_task_to_process() is None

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


def _run_a4_runtime_task_custody_migration(storage: StorageSettings) -> None:
    """A4: Legacy runtime_task_custody rows migrate into team_services_task_custody and the
    retired table + index are dropped idempotently on both SQLite and PostgreSQL."""

    run = uuid4().hex[:8]
    team_id = f"team_a4_{run}"
    task_id = f"task_legacy_{run}"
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


def test_a4_runtime_task_custody_migrates_and_drops_idempotently_sqlite(tmp_path: Path) -> None:
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "retire.db")))
    _run_a4_runtime_task_custody_migration(storage)


@pytest.mark.live
@pytest.mark.postgres
def test_a4_runtime_task_custody_migrates_and_drops_idempotently_postgres() -> None:
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL retirement test")
    storage = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": dsn}})
    _run_a4_runtime_task_custody_migration(storage)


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


@pytest.fixture(autouse=True)
def _reset_step7b_process_verifier():
    yield
    set_process_verifier(None)


def _attach_authority_verifier(agent: SimpleNamespace, env: dict[str, Any], clock: _FakeClock) -> None:
    verifier = AuthorityTokenVerifier(
        trust=env["store"],
        people=env["people"].store,
        clock=lambda: clock.now,
    )
    agent.task_manager.runtime_state_store._repository._authority_verifier = verifier  # type: ignore[attr-defined]
    set_process_verifier(verifier)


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
    parent_task_id: str | None = None,
    root_task_id: str | None = None,
    requester_id: str = "lead_1",
) -> None:
    env["custody_repo"].record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=task_id,
            root_task_id=root_task_id or task_id,
            parent_task_id=parent_task_id,
            request_id=f"req_{task_id}",
            task_number=1,
            origin="delegation",
            requester_id=requester_id,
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
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=tid,
            request_id=request_context_id(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="adopted work")
            ),
            issued=clock.now - timedelta(minutes=15),
            lifetime_seconds=7200,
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
    """C26 + C30 (Lead Ruling #22, restart tests):
    1. Replacement restarts BEFORE custody.decide succeeds -> worker_1's snapshot stayed untouched;
       the restarted replacement queues takeover cleanly.
    2. Replacement gets custody.decide(ok) (moving custody to worker_2, token=2) and restarts
       BEFORE committing the snapshot move -> a new replacement worker_3 sees worker_1's untouched
       snapshot + team_services claimed by departed worker_2, transfers custody from worker_2 to
       worker_3 (token=3), adopts incrementally, and confirms custody!
    3. Replacement restarts AFTER committing the snapshot move while awaiting custody.confirmed ->
       preserves awaiting_custody=True and confirms custody cleanly."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c26_restart", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2",
            host_identity=env["w2_id"],
            agent_type="Researcher",
            agent_role="worker",
            sess_id="s-w2",
            ends_at=clock.now + timedelta(seconds=700),
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        clock.advance(600)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        tid = "task_c26_restart"
        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=tid,
            request_id=request_context_id(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="Survive restart")
            ),
            issued=clock.now - timedelta(minutes=15),
            lifetime_seconds=7200,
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

        # Phase 1: First start of worker_2 crashes BEFORE custody.decide runs -> worker_1's snapshot is untouched.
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

        assert worker_2_first.task_manager.get_task_info(tid) is None
        assert w2_bridge_1.custody_coordinator is not None
        assert tid in w2_bridge_1.custody_coordinator._pending_takeovers
        assert env["custody_repo"].get(TEAM, tid).holder_agent_id == "worker_1"
        assert len(worker_1.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1
        await w2_bridge_1.custody_coordinator.close()

        # Phase 2: worker_2 succeeds on custody.decide (custody moves to worker_2, token=2)
        #          and crashes BEFORE committing the snapshot move!
        decide_body = {
            "request_id": "custody_decide_w2_crash_before_commit",
            "task_id": tid,
            "seen_custody_token": 1,
            "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
        }
        verified_w2 = env["verify_svc_team_frame"](
            env["w2_id"], kind="custody.decide", body=decide_body, agent="worker_2", session="s-w2"
        )
        reply_w2 = await env["custody_ops"].handle(verified_w2)
        assert reply_w2["outcome"] == "ok" and reply_w2["custody_token"] == 2
        assert env["custody_repo"].get(TEAM, tid).holder_agent_id == "worker_2"
        # Snapshot STILL sits untouched under worker_1!
        assert len(worker_1.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1

        # Phase 3: New replacement worker_3 starts on the same runtime after worker_2's session ends!
        clock.advance(200)
        await env["place_and_open_session"](
            "worker_3", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w3"
        )
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w3_identity = env["w2_id"].with_session("worker_3", "s-w3")
        monkeypatch.setattr(
            runtime_recovery,
            "gone_owner_ids",
            AsyncMock(side_effect=lambda _a, ids, **_kw: [o for o in ids if o in {"worker_1", "worker_2"}]),
        )
        worker_3 = _real_agent(storage_settings, agent_id="worker_3")
        worker_3._find_original_task_query = lambda parent_id, qid: next(
            (q for q in worker_3.task_manager.get_task_queries(parent_id) if q.task_query_id == qid),
            None,
        )
        worker_3._record_user_clarification_in_conversation_store = AsyncMock()
        worker_3._schedule_task_execution = lambda *_a, **_k: None
        worker_3.process_llm_interaction = AsyncMock(return_value=None)
        worker_3._handle_llm_result = AsyncMock(return_value=None)
        worker_3._build_turn_prompt = lambda *_a, **_k: "prompt"
        worker_3._prepare_turn_input = AsyncMock(return_value=("prompt", None))
        _attach_authority_verifier(worker_3, env, clock)
        w3_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w3_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w3_bridge = build_agent_protocol1_work_bridge(
            worker_3, w3_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        async def _send_decide_w3(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_3", session="s-w3"
            )
            return await env["custody_ops"].handle(verified)

        w3_bridge._custody_decide_sender = _send_decide_w3
        w3_bridge._session_ready = True
        worker_3._protocol1_work_bridge = w3_bridge

        await runtime_recovery.recover_runtime_after_restart(worker_3)
        coord_3 = w3_bridge.custody_coordinator
        assert coord_3 is not None
        assert tid in coord_3._pending_takeovers
        assert coord_3._pending_takeovers[tid].from_holder_agent_id == "worker_2"
        assert coord_3._pending_takeovers[tid].seen_custody_token == 2
        assert coord_3._pending_takeovers[tid].source_owner_agent_id == "worker_1"

        env["js"].published.clear()
        rearmed = await w3_bridge.rearm_awaiting_tasks_if_ready()
        assert rearmed == 1
        tk_task = coord_3._takeover_tasks.get(tid)
        if tk_task is not None:
            await tk_task

        # Custody moved to worker_3 (token=3) AND snapshot committed under worker_3 awaiting custody.confirmed!
        assert env["custody_repo"].get(TEAM, tid).holder_agent_id == "worker_3"
        assert env["custody_repo"].get(TEAM, tid).custody_token == 3
        adopted_w3 = worker_3.task_manager.get_task_info(tid)
        assert adopted_w3 is not None and adopted_w3.awaiting_custody is True
        await coord_3.close()

        # Phase 4: worker_3 restarts AFTER snapshot commit while waiting for custody.confirmed -> still confirms!
        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=[]))
        worker_3_restarted = _real_agent(storage_settings, agent_id="worker_3")
        _attach_authority_verifier(worker_3_restarted, env, clock)
        w3_bridge_2 = build_agent_protocol1_work_bridge(
            worker_3_restarted, w3_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        w3_bridge_2._custody_decide_sender = _send_decide_w3
        w3_bridge_2._session_ready = True
        worker_3_restarted._protocol1_work_bridge = w3_bridge_2

        await runtime_recovery.recover_runtime_after_restart(worker_3_restarted)
        restored_info = worker_3_restarted.task_manager.get_task_info(tid)
        assert restored_info is not None and restored_info.awaiting_custody is True

        await env["outbox"].drain_once()
        w3_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_3", env["w2_id"].runtime, agent_role="worker")
        confirmed = [
            (s, raw)
            for s, raw, _h in env["js"].published
            if ".work.control.worker_3" in s and json.loads(raw.decode("utf-8"))["kind"] == "custody.confirmed"
        ]
        assert len(confirmed) == 1
        await w3_bridge_2.handle_control_delivery(
            _delivery_from_raw(env, confirmed[0][0], confirmed[0][1], receiver=w3_receiver, scope=f"agent:{TEAM}:worker_3", now=clock.now)
        )
        final_info = worker_3_restarted.task_manager.get_task_info(tid)
        assert final_info is not None and final_info.awaiting_custody is False and final_info.takeover_from_agent_id is None
        assert final_info.custody_token == 3
        assert w3_bridge_2.custody_coordinator is not None
        await w3_bridge_2.custody_coordinator.close()

    asyncio.run(_run())


def test_c26_c03_gate_live_holder_with_open_custody_window_keeps_active_runtime_without_custody_lost(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C26 + C30 (C03 gate via single source of truth in team_services):
    When a live holder's custody window is still open, a false positive in gone_owner_ids
    leaves the live holder's active_task_runtime row untouched while custody.decide answers
    custody_window_open; the live holder keeps saving with ZERO RuntimeCustodyLost.
    Uses real MessageHost attribute shapes (records, _trust, trust_state(); no fake .trust).
    Once the holder's window actually closes, custody.decide answers ok and adopts incrementally."""

    from custom_transport.protocol1.host_runtime import MessageHost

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
        real_msg_host = MessageHost(layout=None, profile=SimpleNamespace(runtime=env["w2_id"].runtime), nc=None)  # type: ignore[arg-type]
        real_msg_host.records = env["records"]
        real_msg_host._trust = env["persistent"]
        real_msg_host.live = SimpleNamespace(identity=w2_identity)  # type: ignore[assignment]
        assert real_msg_host.identity is w2_identity
        assert not hasattr(real_msg_host, "trust")
        w2_host = SimpleNamespace(
            team=TEAM,
            host=real_msg_host,
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        w2_bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        async def _send_decide(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        w2_bridge._custody_decide_sender = _send_decide
        w2_bridge._session_ready = True
        worker_2._protocol1_work_bridge = w2_bridge
        worker_2._protocol1_host = w2_host

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = w2_bridge.custody_coordinator
        assert coord is not None
        tk = coord._pending_takeovers.get(tid)
        assert tk is not None and tk.source_owner_agent_id == "worker_1"

        async def _decide_once(t: str, tok: int) -> dict[str, Any]:
            return await w2_bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        async def _adopt_once(
            takeover: PendingCustodyTakeover,
            new_tok: int,
            already_ours: bool,
            *,
            allow_while_draining: bool = False,
        ) -> str:
            return await runtime_recovery.adopt_approved_protocol1_task(
                worker_2,
                source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
                task_id=takeover.task_id,
                from_holder_agent_id=takeover.from_holder_agent_id,
                custody_token=new_tok,
                already_ours=already_ours,
                allow_while_draining=allow_while_draining,
            )

        # First attempt while window is open -> team_services answers custody_window_open!
        status1, delay1, tk = await coord.run_custody_takeover_once(
            tk,
            send_custody_decide=_decide_once,
            lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            adopt_on_approved=_adopt_once,
        )
        assert status1 == "retry_window" and delay1 is not None and delay1 > 0
        # worker_2 did NOT touch worker_1's active_task_runtime row!
        assert worker_2.task_manager.get_task_info(tid) is None
        assert len(worker_1.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1

        # Live holder worker_1 continues saving mutations with ZERO RuntimeCustodyLost!
        entry = worker_1.task_manager.append_history_entry(tid, "Live holder checkpoint saved cleanly")
        assert entry is not None
        assert worker_1.task_manager.get_task_info(tid) is not None

        # Now worker_1 actually goes silent past custody window + clock tolerance -> takeover approves & adopts!
        clock.advance(400)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        status2, delay2, _ = await coord.run_custody_takeover_once(
            tk,
            send_custody_decide=_decide_once,
            lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            adopt_on_approved=_adopt_once,
            window_retry_attempt=1,
        )
        assert status2 == "ok" and delay2 is None
        adopted = worker_2.task_manager.get_task_info(tid)
        assert adopted is not None and adopted.awaiting_custody is True and adopted.takeover_from_agent_id == "worker_1"
        assert len(worker_1.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 0
        await coord.close()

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

        released_callbacks: list[tuple[str, str | None]] = []
        worker_1.task_manager.add_task_release_callback(
            lambda task_id, reason=None: released_callbacks.append((task_id, reason))
        )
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
            (f"task_confirmed_{CUSTODY_MOVED_REASSIGNED}", CUSTODY_MOVED_REASSIGNED),
            (f"task_confirmed_{CUSTODY_MOVED_WITHDRAWN}", CUSTODY_MOVED_WITHDRAWN),
            (f"task_confirmed_{CUSTODY_MOVED_CANCELLED}", CUSTODY_MOVED_CANCELLED),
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
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=tid,
            request_id=request_context_id(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="In-flight tool call")
            ),
            issued=clock.now - timedelta(minutes=15),
            lifetime_seconds=7200,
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
        # Pre-adoption: not adopted yet until custody.decide approves (C30).
        assert worker_2.task_manager.get_task_info(tid) is None
        assert error_responses == []

        # Run custody.decide -> approves -> incremental adoption marks fail_stale_on_custody_confirmed=True
        # without failing yet before custody.confirmed!
        env["js"].published.clear()
        await w2_bridge.rearm_awaiting_tasks_if_ready()
        coord = w2_bridge.custody_coordinator
        assert coord is not None
        tk_task = coord._takeover_tasks.get(tid)
        if tk_task is not None:
            await tk_task

        info_gated = worker_2.task_manager.get_task_info(tid)
        assert info_gated is not None
        assert info_gated.awaiting_custody is True
        assert info_gated.fail_stale_on_custody_confirmed is True
        # Not failed yet before custody.confirmed, and no premature error response!
        assert error_responses == []
        assert info_gated.state != ProgressState.FAILED

        # Deliver custody.confirmed(token=2) -> fails stale task with confirmed custody!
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
    """C28(3) + C32 + C34:
    1. retire_runtime_snapshots closes open team_services_task_custody rows for retired owners
       atomically in SQL.
    2. TeamCustodyService.maintain() closes migrated LEGACY_MIGRATION_REQUESTER rows ONLY on
       positive terminal evidence (completed_tasks or runtime_task_cancellations), never from
       missing active_task_runtime_records under the old holder id."""

    from storage.runtime_snapshot_maintenance import retire_runtime_snapshots
    from storage.task_archive_repository import create_task_archive_repository
    from storage.team_custody_repository import STATE_CANCELLED, STATE_COMPLETED

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c28_retire", clock)
    storage = env["custody_repo"].settings
    runtime_repo = create_runtime_state_repository(storage)

    # 1. Offline retirement closes claimed custody row atomically and marks team_view_dirty.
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

    # 2. Migrated LEGACY_MIGRATION_REQUESTER rows close ONLY on positive terminal evidence.
    with sqlite3.connect(str(storage.sqlite_path)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS runtime_task_custody ("
            "team_id TEXT NOT NULL, task_id TEXT NOT NULL, holder_agent_id TEXT NOT NULL, "
            "holder_named_agent_type TEXT, claimed_at TEXT NOT NULL, PRIMARY KEY (team_id, task_id))"
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            (TEAM, "task_legacy_archived", "worker_old_1", "Researcher", clock.now.isoformat()),
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            (TEAM, "task_legacy_cancelled", "worker_old_2", "Researcher", clock.now.isoformat()),
        )
        conn.execute(
            "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
            (TEAM, "task_legacy_still_open", "worker_old_3", "Researcher", clock.now.isoformat()),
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
    runtime_repo.record_task_cancellations(
        team_id=TEAM,
        root_task_id="task_legacy_cancelled",
        task_ids=["task_legacy_cancelled"],
        canonical_user_id="usr_alice",
        command_id="cmd_legacy_cancel",
        reason="operator_stop",
        cancelled_at=clock.now.isoformat(),
    )
    assert env["custody_repo"].get(TEAM, "task_legacy_archived").state == STATE_CLAIMED
    assert env["custody_repo"].get(TEAM, "task_legacy_cancelled").state == STATE_CLAIMED
    assert env["custody_repo"].get(TEAM, "task_legacy_still_open").state == STATE_CLAIMED

    async def _maintain() -> None:
        await env["custody_svc"].maintain()

    asyncio.run(_maintain())
    row_archived = env["custody_repo"].get(TEAM, "task_legacy_archived")
    row_cancelled = env["custody_repo"].get(TEAM, "task_legacy_cancelled")
    row_open = env["custody_repo"].get(TEAM, "task_legacy_still_open")
    assert row_archived is not None and row_archived.state == STATE_COMPLETED
    assert row_cancelled is not None and row_cancelled.state == STATE_CANCELLED
    # C32: Missing active_task_runtime_records alone MUST NOT close a migrated row!
    assert row_open is not None and row_open.state == STATE_CLAIMED


def test_c30_probe_f_same_runtime_restart_with_real_message_host_takes_over_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C30 (Probe F):
    1. custom_agents.runtime_recovery has zero agent-side custody-window copy and zero team_services imports.
    2. Real MessageHost attribute shapes (records, _trust, trust_state(); no fake .trust):
       On an ordinary same-runtime restart where worker_1's session ended and worker_2 keeps writing
       host records on the SAME runtime, custody.decide in team_services immediately answers ok and
       takes over on the first try without deferral."""

    import ast
    import inspect
    from custom_transport.protocol1.host_runtime import MessageHost

    assert not hasattr(runtime_recovery, "_protocol1_state_handles")
    assert not hasattr(runtime_recovery, "_custody_window_open_until")
    assert not hasattr(runtime_recovery, "_partition_owners_by_custody_window")
    tree = ast.parse(inspect.getsource(runtime_recovery))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(not alias.name.startswith("team_services") for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module or "").startswith("team_services")

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c30_probe_f", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1",
            host_identity=env["w1_id"],
            agent_type="Researcher",
            agent_role="worker",
            sess_id="s-w1",
            ends_at=clock.now + timedelta(seconds=60),
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        tid = "task_c30_same_runtime"
        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=tid,
            request_id=request_context_id(
                Task(
                    task_id=tid,
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="work before same-runtime restart",
                )
            ),
            issued=clock.now,
            lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env, task_id=tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now, authority_token=auth,
        )
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="work before same-runtime restart"),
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

        # Process restarts on the SAME runtime (w1_id) with a new agent_id & session;
        # s-w1 has ended while the same runtime keeps writing fresh host records!
        clock.advance(120)
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        w2_identity = env["w1_id"].with_session("worker_2", "s-w2")

        real_msg_host = MessageHost(layout=None, profile=SimpleNamespace(runtime=env["w1_id"].runtime), nc=None)  # type: ignore[arg-type]
        real_msg_host.records = env["records"]
        real_msg_host._trust = env["persistent"]
        real_msg_host.live = SimpleNamespace(identity=w2_identity)  # type: ignore[assignment]
        assert real_msg_host.identity is w2_identity
        assert not hasattr(real_msg_host, "trust")

        w2_host = SimpleNamespace(
            team=TEAM,
            host=real_msg_host,
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_1"]))
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        _attach_authority_verifier(worker_2, env, clock)
        bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        decide_calls: list[dict[str, Any]] = []

        async def _send(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            decide_calls.append(dict(body))
            verified = env["verify_svc_team_frame"](
                env["w1_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        bridge._custody_decide_sender = _send
        bridge._session_ready = True
        worker_2._protocol1_work_bridge = bridge
        worker_2._protocol1_host = w2_host

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        env["js"].published.clear()
        rearmed = await bridge.rearm_awaiting_tasks_if_ready()
        assert rearmed == 1
        coord = bridge.custody_coordinator
        assert coord is not None
        tk_task = coord._takeover_tasks.get(tid)
        if tk_task is not None:
            await tk_task

        # Immediate approval on first custody.decide (no 300s deferral on same runtime!).
        assert len(decide_calls) == 1
        assert env["custody_repo"].get(TEAM, tid).holder_agent_id == "worker_2"
        assert env["custody_repo"].get(TEAM, tid).custody_token == 2
        adopted = worker_2.task_manager.get_task_info(tid)
        assert adopted is not None and adopted.awaiting_custody is True

        await env["outbox"].drain_once()
        w2_receiver = Receiver(INSTALLATION, TEAM, "agent", "worker_2", env["w1_id"].runtime, agent_role="worker")
        confirmed = [
            (s, raw)
            for s, raw, _h in env["js"].published
            if ".work.control.worker_2" in s and json.loads(raw.decode("utf-8"))["kind"] == "custody.confirmed"
        ]
        assert len(confirmed) == 1
        await bridge.handle_control_delivery(
            _delivery_from_raw(env, confirmed[0][0], confirmed[0][1], receiver=w2_receiver, scope=f"agent:{TEAM}:worker_2", now=clock.now)
        )
        final_info = worker_2.task_manager.get_task_info(tid)
        assert final_info is not None and final_info.awaiting_custody is False and final_info.custody_token == 2
        await coord.close()

    asyncio.run(_run())


def test_c31_probe_e_delayed_takeover_on_running_agent_never_clobbers_executing_task_and_retries_transient_db_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C31 (Probe E):
    1. worker_2 defers worker_1's task while worker_1's custody window is open.
    2. worker_2 starts executing a live task of its own (IN_PROGRESS, queue empty).
    3. worker_1's custody window closes; a transient DB error on the first adoption commit is retried
       without dropping the takeover; the second attempt succeeds incrementally.
    4. Assert the live executing task keeps its exact TaskInfo object identity (is), stays IN_PROGRESS,
       stays current_in_progress_task_id, is NOT added to task_queue, and has zero restart history entries!"""

    from custom_messages.enums import ProgressState

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c31_probe_e", clock)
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

        gone_tid = "task_c31_gone_holder"
        auth = root_task_token(
            env["gw_id"], team=TEAM, person_ref=env["alice_ref"], root_task_id=gone_tid,
            request_id="req_probe_e", issued=clock.now, lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env, task_id=gone_tid, holder_agent_id="worker_1", holder_host_id=env["w1_id"],
            holder_session_id="s-w1", claimed_at=clock.now, authority_token=auth,
        )
        worker_1 = _real_agent(storage_settings, agent_id="worker_1")
        worker_1.task_manager.add_task(
            Task(task_id=gone_tid, task_type=MessageMetaType.REQUEST, problem_statement="work of gone holder"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=gone_tid,
            protocol1_origin="delegation",
            awaiting_custody=False,
            custody_token=1,
            custody_sequence=1,
        )

        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_1"]))
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        _attach_authority_verifier(worker_2, env, clock)
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        async def _send(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        bridge._custody_decide_sender = _send
        bridge._session_ready = True
        worker_2._protocol1_work_bridge = bridge
        worker_2._protocol1_host = w2_host

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator
        assert coord is not None
        tk = coord._pending_takeovers.get(gone_tid)
        assert tk is not None and tk.source_owner_agent_id == "worker_1"

        async def _decide_once(t: str, tok: int) -> dict[str, Any]:
            return await bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        adopt_attempts = 0

        async def _adopt_with_one_transient_failure(
            takeover: PendingCustodyTakeover,
            new_tok: int,
            already_ours: bool,
            *,
            allow_while_draining: bool = False,
        ) -> str:
            nonlocal adopt_attempts
            adopt_attempts += 1
            if adopt_attempts == 1:
                raise RuntimeError("transient sqlite busy")
            return await runtime_recovery.adopt_approved_protocol1_task(
                worker_2,
                source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
                task_id=takeover.task_id,
                from_holder_agent_id=takeover.from_holder_agent_id,
                custody_token=new_tok,
                already_ours=already_ours,
                allow_while_draining=allow_while_draining,
            )

        # Window still open -> deferred, worker_1 snapshot untouched.
        st1, d1, tk = await coord.run_custody_takeover_once(
            tk,
            send_custody_decide=_decide_once,
            lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            adopt_on_approved=_adopt_with_one_transient_failure,
        )
        assert st1 == "retry_window" and d1 is not None and d1 > 0

        # worker_2 is now RUNNING a live task of its own (IN_PROGRESS, queue empty)!
        live_tid = "task_c31_live_on_worker_2"
        worker_2.task_manager.add_task(
            Task(task_id=live_tid, task_type=MessageMetaType.REQUEST, problem_statement="live running work"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=live_tid,
            protocol1_origin="delegation",
            awaiting_custody=False,
            custody_token=1,
            custody_sequence=1,
        )
        tm = worker_2.task_manager
        started = tm.get_next_task_to_process()
        assert started == live_tid
        tm.update_main_task_state(started, ProgressState.IN_PROGRESS, clock.now.isoformat())
        before = tm.get_task_info(live_tid)
        assert before is not None
        assert tm.task_state.current_in_progress_task_id == live_tid
        assert list(tm.task_state.task_queue) == []

        # Window closes -> custody.decide answers ok, first adopt hits transient DB error -> retry_transient!
        clock.advance(400)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        st2, d2, tk = await coord.run_custody_takeover_once(
            tk,
            send_custody_decide=_decide_once,
            lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            adopt_on_approved=_adopt_with_one_transient_failure,
        )
        assert st2 == "retry_transient" and d2 is not None and d2 > 0
        # Live task completely untouched even on failed DB commit!
        assert tm.get_task_info(live_tid) is before

        # Next retry sees already_ours in team_services_task_custody and completes incremental adoption!
        st3, d3, _ = await coord.run_custody_takeover_once(
            tk,
            send_custody_decide=_decide_once,
            lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            adopt_on_approved=_adopt_with_one_transient_failure,
            transient_retry_attempt=1,
        )
        assert st3 == "ok" and d3 is None
        assert adopt_attempts == 2

        # CRITICAL PROBE E ASSERTIONS:
        after = tm.get_task_info(live_tid)
        assert after is before  # Exact same TaskInfo identity!
        assert after.state == ProgressState.IN_PROGRESS
        assert tm.task_state.current_in_progress_task_id == live_tid
        assert live_tid not in tm.task_state.task_queue
        assert all("restarted" not in h.summary.lower() for h in (after.task.execution_history or []))

        # Adopted task is present, gated behind awaiting_custody, and NOT returned by get_next_task_to_process!
        adopted = tm.get_task_info(gone_tid)
        assert adopted is not None and adopted.awaiting_custody is True
        assert tm.get_next_task_to_process() is None
        await coord.close()

    asyncio.run(_run())


def test_c32_probe_g_upkeep_during_legacy_migrated_takeover_keeps_row_claimed_and_confirms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C32 (Probe G upkeep_first): A migrated pre-0.10 row claimed by worker_old stays CLAIMED
    even when TeamCustodyService.maintain() runs during takeover (including when worker_old no
    longer has saved records), and worker_2's takeover confirms cleanly."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c32_probe_g", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")
        tid = "task_c32_legacy_takeover"

        worker_old = _real_agent(storage_settings, agent_id="worker_old")
        worker_old.task_manager.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="in progress before upgrade"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_old", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
        )
        with sqlite3.connect(str(storage_settings.sqlite_path)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS runtime_task_custody ("
                "team_id TEXT NOT NULL, task_id TEXT NOT NULL, holder_agent_id TEXT NOT NULL, "
                "holder_named_agent_type TEXT, claimed_at TEXT NOT NULL, PRIMARY KEY (team_id, task_id))"
            )
            conn.execute(
                "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
                (TEAM, tid, "worker_old", "Researcher", clock.now.isoformat()),
            )
            conn.commit()
        TeamCustodyRepository(storage_settings)

        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_old"]))
        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        async def _send(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        bridge._custody_decide_sender = _send
        bridge._session_ready = True
        worker_2._protocol1_work_bridge = bridge

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        # Upkeep runs BEFORE custody.decide -> row MUST stay CLAIMED!
        await env["custody_svc"].maintain()
        row_mid = env["custody_repo"].get(TEAM, tid)
        assert row_mid is not None and row_mid.state == STATE_CLAIMED and row_mid.holder_agent_id == "worker_old"

        # Takeover completes and moves custody to worker_2; upkeep AFTER snapshot move STILL keeps row CLAIMED!
        env["js"].published.clear()
        rearmed = await bridge.rearm_awaiting_tasks_if_ready()
        assert rearmed == 1
        coord = bridge.custody_coordinator
        assert coord is not None
        tk_task = coord._takeover_tasks.get(tid)
        if tk_task is not None:
            await tk_task
        await env["custody_svc"].maintain()

        row_after = env["custody_repo"].get(TEAM, tid)
        assert row_after is not None and row_after.state == STATE_CLAIMED
        assert row_after.holder_agent_id == "worker_2" and row_after.custody_token == 2
        assert worker_2.task_manager.get_task_info(tid) is not None
        await coord.close()

    asyncio.run(_run())


def test_c33_probe_g_null_agent_type_backfill_and_non_settling_refusal_never_deletes_with_throttling_and_stale_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C30 + C33 (Probe G no_agent_type + refusal throttling + stale_custody attempt counting):
    1. migrate_legacy_runtime_custody backfills NULL holder_named_agent_type from active_task_runtime.
    2. When a row STILL has NULL holder_agent_type and custody.decide returns not_allowed while
       the former holder still holds the custody row, the replacement NEVER deletes the work,
       uses zero English substring matching, throttles repeated identical WARNING logs, and
       emits event=protocol1_takeover_delayed.
    3. Repeated stale_custody answers count as attempts, back off after attempt 1, and trigger
       event=protocol1_takeover_delayed."""

    from custom_agents import protocol1_custody_runtime as pcr

    assert not hasattr(pcr, "_RETRYABLE_NOT_ALLOWED_MARKERS")
    assert not hasattr(pcr, "_is_retryable_not_allowed_message")

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c33_probe_g", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")

        # 1. Backfill test: NULL holder_named_agent_type in 0.9 table is backfilled from active_task_runtime!
        tid_backfill = "task_c33_backfill"
        worker_old = _real_agent(storage_settings, agent_id="worker_old")
        worker_old.task_manager.add_task(
            Task(task_id=tid_backfill, task_type=MessageMetaType.REQUEST, problem_statement="backfill test"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_old", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
        )
        with sqlite3.connect(str(storage_settings.sqlite_path)) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS runtime_task_custody ("
                "team_id TEXT NOT NULL, task_id TEXT NOT NULL, holder_agent_id TEXT NOT NULL, "
                "holder_named_agent_type TEXT, claimed_at TEXT NOT NULL, PRIMARY KEY (team_id, task_id))"
            )
            conn.execute(
                "INSERT INTO runtime_task_custody VALUES (?, ?, ?, ?, ?)",
                (TEAM, tid_backfill, "worker_old", None, clock.now.isoformat()),
            )
            conn.commit()
        TeamCustodyRepository(storage_settings)
        migrated_row = env["custody_repo"].get(TEAM, tid_backfill)
        assert migrated_row is not None and migrated_row.holder_agent_type == "Researcher"

        # 2. Explicitly clear holder_agent_type to NULL -> real CustodyOperations returns not_allowed
        #    ("Worker self-takeover requires a matching agent type.") while worker_old still holds the row!
        with sqlite3.connect(str(storage_settings.sqlite_path)) as conn:
            conn.execute(
                "UPDATE team_services_task_custody SET holder_agent_type = NULL WHERE team_id = ? AND task_id = ?",
                (TEAM, tid_backfill),
            )
            conn.commit()

        worker_2 = _real_agent(storage_settings, agent_id="worker_2")
        worker_2.task_manager.add_task(
            Task(task_id=tid_backfill, task_type=MessageMetaType.REQUEST, problem_statement="must not delete"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid_backfill,
            protocol1_origin="delegation",
            awaiting_custody=True,
            awaiting_custody_since=clock.now.isoformat(),
            custody_token=1,
        )
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )
        coord = bridge.custody_coordinator
        assert coord is not None

        refusal_calls = 0

        async def _send_not_allowed(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            nonlocal refusal_calls
            refusal_calls += 1
            if refusal_calls <= 6:
                verified = env["verify_svc_team_frame"](
                    env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
                )
                return await env["custody_ops"].handle(verified)
            # After 6 refusals, fix holder_agent_type (e.g. admin intervention) -> takeover succeeds!
            with sqlite3.connect(str(storage_settings.sqlite_path)) as conn:
                conn.execute(
                    "UPDATE team_services_task_custody SET holder_agent_type = 'Researcher' WHERE team_id = ? AND task_id = ?",
                    (TEAM, tid_backfill),
                )
                conn.commit()
            verified = env["verify_svc_team_frame"](
                env["w2_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
            )
            return await env["custody_ops"].handle(verified)

        bridge._custody_decide_sender = _send_not_allowed
        real_sleep = asyncio.sleep
        slept_not_allowed: list[float] = []

        async def _fast_sleep(delay: float, *_a: Any, **_k: Any) -> None:
            slept_not_allowed.append(float(delay))
            clock.advance(float(delay))
            await real_sleep(0)

        monkeypatch.setattr(pcr.asyncio, "sleep", _fast_sleep)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            await coord._run_takeover_loop(
                PendingCustodyTakeover(task_id=tid_backfill, from_holder_agent_id="worker_old", seen_custody_token=1),
                send_custody_decide=lambda t, tok: bridge.request_custody_decide(task_id=t, seen_custody_token=tok),
                lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            )
        assert refusal_calls == 7
        assert worker_2.task_manager.get_task_info(tid_backfill) is not None
        assert env["custody_repo"].get(TEAM, tid_backfill).holder_agent_id == "worker_2"
        # Repeated identical not_allowed WARNINGs were throttled (far fewer than 6 warnings)!
        refused_warns = [
            rec for rec in caplog.records
            if rec.levelno == logging.WARNING and "event=protocol1_takeover_retry_refused" in rec.getMessage()
        ]
        assert len(refused_warns) == 1
        assert "event=protocol1_takeover_delayed" in caplog.text
        coord._cancel_timer(tid_backfill)

        # 3. Repeated stale_custody answers MUST be counted as attempts and back off after attempt 1!
        tid_stale = "task_c33_stale_count"
        worker_2.task_manager.add_task(
            Task(task_id=tid_stale, task_type=MessageMetaType.REQUEST, problem_statement="stale count"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=tid_stale,
            protocol1_origin="delegation",
            awaiting_custody=True,
            awaiting_custody_since=clock.now.isoformat(),
            custody_token=1,
        )
        stale_calls = 0
        slept_stale: list[float] = []

        async def _fast_sleep_stale(delay: float, *_a: Any, **_k: Any) -> None:
            slept_stale.append(float(delay))
            clock.advance(float(delay))
            await real_sleep(0)

        monkeypatch.setattr(pcr.asyncio, "sleep", _fast_sleep_stale)

        async def _send_stale(_tid: str, _tok: int) -> dict[str, Any]:
            nonlocal stale_calls
            stale_calls += 1
            if stale_calls <= 6:
                return {"outcome": "stale_custody", "current_custody_token": stale_calls + 1, "message": "stale"}
            return {"outcome": "ok", "custody_token": 7}

        caplog.clear()
        with caplog.at_level(logging.WARNING):
            await coord._run_takeover_loop(
                PendingCustodyTakeover(task_id=tid_stale, from_holder_agent_id="worker_1", seen_custody_token=1),
                send_custody_decide=_send_stale,
                lookup_custody_row=lambda _t: SimpleNamespace(
                    state=STATE_CLAIMED, holder_agent_id="worker_1", custody_token=stale_calls + 1
                ),
            )
        monkeypatch.setattr(pcr.asyncio, "sleep", real_sleep)
        assert stale_calls == 7
        # First stale retry had delay 0 (not slept); subsequent stale retries backed off exponentially (2.0, 4.0, 8.0, 16.0, 30.0)!
        assert len(slept_stale) == 5
        assert slept_stale[0] < slept_stale[-1]
        assert "event=protocol1_takeover_delayed" in caplog.text
        await coord.close()

    asyncio.run(_run())


def test_c34_discard_team_change_logs_warning_when_worker_cannot_send_team_stop(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C34: discard_runtime_state_for_team_change uses public can_send_team_stop and logs a warning
    when an unauthorized worker cannot send task.stop."""

    from custom_agents.worker_handback_runtime import can_send_team_stop

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c34.db")))
    worker = _real_agent(storage, agent_id="worker_c34", is_team_lead=False)
    worker._finalize_conversation_turn = AsyncMock()
    worker._send_task_error_response = AsyncMock()
    worker.task_manager.add_task(
        Task(task_id="task_c34_team_change", task_type=MessageMetaType.REQUEST, problem_statement="old team work"),
        MessageHeader(from_agent_id="lead_old", to_routing_path="worker_c34", agent_signature=""),
        MessageMeta(from_agent_name="lead_old", to_named_agent_type="Researcher"),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        protocol1_root_task_id="task_c34_team_change",
        protocol1_origin="delegation",
    )
    assert can_send_team_stop(worker) is False

    with caplog.at_level(logging.WARNING):
        asyncio.run(runtime_recovery.discard_runtime_state_for_team_change(worker, "team_old"))
    assert "event=team_change_custody_stop_not_authorized" in caplog.text


def _run_c31_incremental_task_adoption(storage: StorageSettings) -> None:
    """C31 + C30: Atomic incremental adoption moves ONLY the approved task from source_owner to
    replacement while leaving remaining tasks intact on source_owner and keeping live executing
    tasks untouched on replacement, across both SQLite and live PostgreSQL."""

    from custom_agents.task_manager import adopt_tasks_from_owner
    from custom_messages.enums import ProgressState

    suffix = uuid4().hex[:8]
    src_id = f"worker_src_{suffix}"
    dst_id = f"worker_dst_{suffix}"
    tid_move = f"task_move_{suffix}"
    tid_stay = f"task_stay_{suffix}"
    tid_live = f"task_live_{suffix}"
    team_id = f"team_inc_{suffix}"

    src_tm = TaskManager(storage_settings=storage)
    src_tm.set_owner_identity(src_id, src_id, team_id, "Researcher")
    for tid in (tid_move, tid_stay):
        src_tm.add_task(
            Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=tid),
            MessageHeader(from_agent_id="lead_1", to_routing_path=src_id, agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
        )

    dst_tm = TaskManager(storage_settings=storage)
    dst_tm.set_owner_identity(dst_id, dst_id, team_id, "Researcher")
    dst_tm.add_task(
        Task(task_id=tid_live, task_type=MessageMetaType.REQUEST, problem_statement="live"),
        MessageHeader(from_agent_id="lead_1", to_routing_path=dst_id, agent_signature=""),
        MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
        owner_person_id="usr_alice",
    )
    assert dst_tm.get_next_task_to_process() == tid_live
    dst_tm.update_main_task_state(tid_live, ProgressState.IN_PROGRESS, NOW.isoformat())
    before_live = dst_tm.get_task_info(tid_live)
    assert before_live is not None

    adopted = adopt_tasks_from_owner(
        dst_tm,
        src_id,
        [tid_move],
        protocol1_awaiting_custody=True,
        awaiting_custody_since=NOW.isoformat(),
        custody_token=2,
        takeover_from_agent_id=src_id,
    )
    assert adopted is not None
    assert adopted["adopted_task_ids"] == [tid_move]
    assert adopted["remaining_source_present"] is True

    # Live task on dst_tm kept exact TaskInfo identity, IN_PROGRESS state, and stayed out of queue!
    assert dst_tm.get_task_info(tid_live) is before_live
    assert dst_tm.task_state.current_in_progress_task_id == tid_live
    assert tid_live not in dst_tm.task_state.task_queue
    moved_info = dst_tm.get_task_info(tid_move)
    assert moved_info is not None and moved_info.awaiting_custody is True and moved_info.custody_token == 2
    assert dst_tm.get_task_info(tid_stay) is None

    # Source owner still has tid_stay intact and no longer has tid_move!
    src_rows = src_tm.runtime_state_store.load_task_runtime_by_owner(src_id)
    assert len(src_rows) == 1
    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot

    src_remaining = decode_runtime_snapshot(src_rows[0].runtime_state_json)
    assert [t.task_id for t in src_remaining.tasks] == [tid_stay]

    # Clean up rows for PostgreSQL hygiene.
    src_tm.runtime_state_store.clear_task_runtime(src_id)
    dst_tm.runtime_state_store.clear_task_runtime(dst_id)


def test_c31_incremental_task_adoption_partial_source_and_live_target_sqlite(tmp_path: Path) -> None:
    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "inc_adopt.db")),
    )
    _run_c31_incremental_task_adoption(storage)


@pytest.mark.live
@pytest.mark.postgres
def test_c31_incremental_task_adoption_partial_source_and_live_target_postgres() -> None:
    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to run live PostgreSQL incremental adoption test")
    storage = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": dsn}})
    _run_c31_incremental_task_adoption(storage)


def _add_confirmed_task(agent: Any, tid: str, text: str) -> None:
    from custom_messages.contracts.routing_v1 import GatewayContext

    is_lead = bool(getattr(agent, "is_team_lead", False))
    agent.task_manager.add_task(
        Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=text),
        MessageHeader(
            from_agent_id="gateway" if is_lead else "lead_1",
            to_routing_path=agent.id,
            response_routing_key="edge:web" if is_lead else "lead_1",
            agent_signature="",
        ),
        MessageMeta(
            from_agent_name="gateway" if is_lead else "lead_1",
            to_named_agent_type=None if is_lead else "Researcher",
            gateway_context=GatewayContext(delivery_ref=f"dr_{tid}") if is_lead else None,
        ),
        owner_person_id="usr_alice",
        protocol1_custody=True,
        protocol1_root_task_id=tid,
        protocol1_origin="person_request" if is_lead else "delegation",
        awaiting_custody=False,
        custody_token=1,
        custody_sequence=1,
    )


async def _prepare_same_runtime_takeover_pair(
    env: dict[str, Any],
    clock: _FakeClock,
    monkeypatch: pytest.MonkeyPatch,
    *,
    task_ids: Sequence[str],
    is_team_lead: bool = False,
) -> tuple[Any, Any, Any, list[dict[str, Any]]]:
    storage_settings = env["custody_repo"].settings
    await env["place_and_open_session"](
        "worker_1",
        host_identity=env["w1_id"],
        agent_type="Researcher",
        agent_role="worker",
        sess_id="s-w1",
        ends_at=clock.now + timedelta(seconds=60),
    )
    await env["write_host_record"](env["w1_id"], issued_at=clock.now)
    for tid in task_ids:
        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            person_ref=env["alice_ref"],
            root_task_id=tid,
            request_id=f"req_{tid}",
            issued=clock.now,
            lifetime_seconds=7200,
        )
        _seed_claimed_task(
            env,
            task_id=tid,
            holder_agent_id="worker_1",
            holder_host_id=env["w1_id"],
            holder_session_id="s-w1",
            claimed_at=clock.now,
            authority_token=auth,
        )
    worker_1 = _real_agent(storage_settings, agent_id="worker_1", is_team_lead=is_team_lead)
    clock.advance(120)
    await env["place_and_open_session"](
        "worker_2",
        host_identity=env["w1_id"],
        agent_type="Researcher",
        agent_role="worker",
        sess_id="s-w2",
    )
    await env["write_host_record"](env["w1_id"], issued_at=clock.now)
    w2_identity = env["w1_id"].with_session("worker_2", "s-w2")
    w2_host = SimpleNamespace(
        team=TEAM,
        host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
        profile=SimpleNamespace(runtime=env["w1_id"].runtime),
        js=env["js"],
    )
    monkeypatch.setattr(runtime_recovery, "gone_owner_ids", AsyncMock(return_value=["worker_1"]))
    worker_2 = _real_agent(storage_settings, agent_id="worker_2", is_team_lead=is_team_lead)
    _attach_authority_verifier(worker_2, env, clock)
    bridge = build_agent_protocol1_work_bridge(
        worker_2,
        w2_host,
        inbox_ready=lambda: True,
        on_admitted=lambda: None,
        clock=lambda: clock.now,
    )
    decide_calls: list[dict[str, Any]] = []

    async def _send(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
        decide_calls.append(dict(body))
        verified = env["verify_svc_team_frame"](
            env["w1_id"], kind="custody.decide", body=body, agent="worker_2", session="s-w2"
        )
        return await env["custody_ops"].handle(verified)

    bridge._custody_decide_sender = _send
    bridge._team_lead_id_provider = lambda: "lead_1"
    bridge._session_ready = True
    worker_2._protocol1_work_bridge = bridge
    worker_2._protocol1_host = w2_host
    return worker_1, worker_2, bridge, decide_calls


def test_c35_probe_h_pre_adoption_defers_drains_and_replays_subtask_result_answer_and_steer(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C35 (Probe H): While pre-adoption takeover is pending, deferred messages and gone-lead inbox
    drains wait until the owner settles, and early subtask results, person answers, and steering
    frames are buffered and applied automatically after adoption (plus post-adoption hooks run)."""

    from custom_agents.task_message_runtime import _handle_task_query_message, _handle_task_response
    from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
    from custom_messages.contracts.task_v1 import TaskAnswer, TaskQuery
    from custom_messages.enums import ProgressState, RequesterType

    register_protocol1_steering_hooks()

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c35_probe_h", clock)
    parent = "task_c35_parent"
    child = "task_c35_child"
    q_parent = "task_c35_q_parent"
    q_id = "tq_c35_1"

    async def _run() -> None:
        worker_1, worker_2, bridge, decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[parent, q_parent], is_team_lead=True
        )
        _add_confirmed_task(worker_1, parent, "parent waiting on delegated child")
        tm1 = worker_1.task_manager
        assert tm1.get_next_task_to_process() == parent
        tm1.update_main_task_state(parent, ProgressState.IN_PROGRESS, clock.now.isoformat())
        assert tm1.add_subtask(
            parent,
            Task(task_id=child, parent_task_id=parent, task_type=MessageMetaType.REQUEST, problem_statement="part"),
            MessageHeader(from_agent_id="worker_1", to_routing_path="helper_1", agent_signature=""),
            MessageMeta(from_agent_name="worker_1", to_named_agent_type="Researcher"),
        ) is not None
        tm1.update_main_task_state(parent, ProgressState.WAITING, clock.now.isoformat())
        # Seed authoritative custody for helper_1 holding child so task_response_matches_holder verifies it.
        _seed_claimed_task(
            env,
            task_id=child,
            holder_agent_id="helper_1",
            holder_host_id=env["w1_id"],
            holder_session_id="s-helper1",
            claimed_at=clock.now,
            parent_task_id=parent,
            root_task_id=parent,
            requester_id="worker_1",
        )

        # Second task waiting on a person's answer (TaskQuery) + steering.
        _add_confirmed_task(worker_1, q_parent, "task waiting on person's answer")
        tm1.update_main_task_state(q_parent, ProgressState.WAITING, clock.now.isoformat())
        tm1.add_task_query(
            q_parent,
            TaskQuery(task_query_id=q_id, parent_task_id=q_parent, query_type=MessageMetaType.REQUEST, message="Confirm?"),
        )

        worker_2._agent_state_store = SimpleNamespace(query=lambda _q: [SimpleNamespace(self_id="worker_1")])
        worker_2._conversation_store = None
        worker_2._resume_parent_task_if_ready = AsyncMock()
        worker_2._runtime_coordinator = lambda: SimpleNamespace(
            defer_envelope_if_blocked=lambda **_kw: False,
            replay_event_id=None,
        )
        worker_2.paused = True
        worker_2.mid_turn_steering = {"enabled": True}
        worker_2._pending_proactive_task_steering = {}
        worker_2._processed_task_steering_ids = set()
        worker_2.team_comms = SimpleNamespace(send_message=AsyncMock())
        worker_2._find_original_task_query = lambda parent_id, qid: next(
            (q for q in worker_2.task_manager.get_task_queries(parent_id) if q.task_query_id == qid),
            None,
        )
        worker_2._record_user_clarification_in_conversation_store = AsyncMock()
        worker_2._schedule_task_execution = lambda *_a, **_k: None
        worker_2.process_llm_interaction = AsyncMock(return_value=None)
        worker_2._handle_llm_result = AsyncMock(return_value=None)
        worker_2._build_turn_prompt = lambda *_a, **_k: "prompt"
        worker_2._prepare_turn_input = AsyncMock(return_value=("prompt", None))

        taken_deferred_from: list[str] = []

        async def _restore_role(*, stale_owner_filter: Any) -> bool:
            eligible = await stale_owner_filter(["worker_1"])
            taken_deferred_from.extend(eligible)
            return bool(eligible)

        admitted_c35: list[Any] = []
        worker_2.deferred_inbox.admit_with_replay = AsyncMock(
            side_effect=lambda env_msg, **_kw: (admitted_c35.append(env_msg), ReplayStatus.NEW)[1]
        )
        worker_2.deferred_inbox.restore_role = _restore_role
        drains: list[tuple[str, ...]] = []
        original_request = bridge.request_gone_agent_drains

        def _spy_drains(ids: Any) -> Any:
            drains.append(tuple(ids))
            return original_request(ids)

        bridge.request_gone_agent_drains = _spy_drains

        restored_work_calls: list[str] = []
        monkeypatch.setattr(
            runtime_recovery,
            "_REPORT_RESTORED_WORK_HOOK",
            lambda ag: restored_work_calls.append(ag.id),
        )

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        assert worker_2.task_manager.get_task_info(parent) is None
        assert worker_2.task_manager.get_task_info(q_parent) is None
        # Deferred messages and gone-lead inbox drains must NOT run while worker_1 has pending takeovers!
        assert taken_deferred_from == []
        assert drains == []
        assert decide_calls == []

        # C43: Protocol 1 deliveries (task.result, gateway task.answer, task.steer) raise DeferDelivery
        # in the bridge so they remain durable in JetStream while takeover is pending.
        from protocol1_durable.durable_receiver import DeferDelivery
        from tests.test_step7b_protocol1_stops_and_steering import _make_delivery

        answer_delivery = _make_delivery(
            env=env,
            sender_id=env["gw_id"],
            sender_agent=None,
            sender_session=None,
            receiver_agent="worker_2",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.answer",
            body={
                "task_id": q_parent,
                "question_id": q_id,
                "text": "Yes, proceed.",
            },
            clock=clock,
            authority=root_task_token(
                env["gw_id"],
                team=TEAM,
                person_ref=env["alice_ref"],
                root_task_id=q_parent,
                request_id=f"req_{q_parent}",
                issued=clock.now,
                lifetime_seconds=7200,
            ),
            subject_kind="agent",
        )
        with pytest.raises(DeferDelivery):
            await bridge.handle_inbox_delivery(answer_delivery)

        # Protocol 1 task.result also raises DeferDelivery while parent has pending takeover!
        await env["place_and_open_session"](
            "helper_1",
            host_identity=env["w1_id"],
            agent_type="Researcher",
            agent_role="worker",
            sess_id="s-helper1",
        )
        result_delivery = _make_delivery(
            env=env,
            sender_id=env["w1_id"],
            sender_agent="helper_1",
            sender_session="s-helper1",
            receiver_agent="worker_2",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.result",
            body={
                "task_id": child,
                "sequence": 1,
                "outcome": {
                    "state": "completed",
                    "answer": {"form": "text", "text": "delegated part completed"},
                    "custody_token": 1,
                },
            },
            clock=clock,
            subject_kind="agent",
        )
        with pytest.raises(DeferDelivery):
            await bridge.handle_inbox_delivery(result_delivery)

        # Protocol 1 task.steer also raises DeferDelivery while q_parent has pending takeover!
        steer_delivery = _make_delivery(
            env=env,
            sender_id=env["ts_id"],
            sender_agent=None,
            sender_session=None,
            receiver_agent="worker_2",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body={
                "task_id": q_parent,
                "steer_id": "steer_c35_early",
                "action": {
                    "type": "guidance",
                    "source": "person_as_is",
                    "text": "Keep it concise.",
                },
            },
            clock=clock,
            subject_kind="control",
        )
        with caplog.at_level(logging.ERROR):
            with pytest.raises(DeferDelivery):
                await bridge.handle_control_delivery(steer_delivery)
        assert not [r for r in caplog.records if "not found" in r.getMessage()]

        # Now run the takeovers; owner settlement triggers drains + deferred takeover.
        await bridge.rearm_awaiting_tasks_if_ready()
        coord = bridge.custody_coordinator
        for tid in (parent, q_parent):
            tk = coord._takeover_tasks.get(tid)
            if tk is not None:
                await tk

        # Once adopted, redelivered protocol 1 task.answer, task.result, and task.steer succeed and apply cleanly!
        await bridge.handle_inbox_delivery(answer_delivery)
        await bridge.handle_inbox_delivery(result_delivery)
        await bridge.handle_control_delivery(steer_delivery)
        assert len(admitted_c35) == 2
        await _handle_task_response(
            worker_2,
            Task(
                task_id=child,
                parent_task_id=parent,
                task_type=MessageMetaType.RESPONSE,
                answer=TaskAnswer(answer="delegated part completed"),
                task_state=[(ProgressState.COMPLETED, clock.now.isoformat())],
            ),
            MessageHeader(from_agent_id="helper_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="helper_1", to_named_agent_type="Researcher"),
        )
        await _handle_task_query_message(
            worker_2,
            TaskQuery(
                task_query_id=q_id,
                parent_task_id=q_parent,
                query_type=MessageMetaType.RESPONSE,
                message="Yes, proceed.",
            ),
            MessageHeader(from_agent_id="gateway", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        )

        # Subtask result applied cleanly!
        child_info = worker_2.task_manager.get_task_info(child)
        assert child_info is not None and child_info.state == ProgressState.COMPLETED
        assert worker_2.task_manager.has_pending_subtasks(parent) is False
        worker_2._resume_parent_task_if_ready.assert_awaited_with(parent)

        # Person's answer AND operational steering applied cleanly!
        q_info = worker_2.task_manager.get_task_info(q_parent)
        assert q_info is not None
        assert any("Yes, proceed." in h.summary for h in (q_info.task.execution_history or []))
        assert any(
            s.guidance_text == "Keep it concise."
            for s in worker_2._pending_proactive_task_steering.get(q_parent, [])
        )

        # Post-adoption departed-target hook ran AND deferred messages + gone-lead inbox drain ran after owner settled!
        assert len(restored_work_calls) >= 2
        assert taken_deferred_from == ["worker_1"]
        assert drains == [("worker_1",)]
        await coord.close()

    asyncio.run(_run())


def test_c37_probe_i_draining_refuses_takeover_idle_sees_pending_and_stuck_tasks_notices_delayed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C37 (Probe I): Pending takeovers keep worker_holds_work True, contract drain stops/refuses
    pending takeovers without calling custody.decide or adopting, and delayed pending takeovers
    surface as TASK_OWNER_GONE in StuckTasks."""

    from custom_agents.contract_drain_state import ContractDrain, is_contract_draining
    from custom_agents.strands_team import worker_holds_work
    from custom_agents.stuck_tasks import TASK_OWNER_GONE, StuckTasks
    from runtime_settings.stuck_tasks import StuckTaskSettings

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c37_probe_i", clock)
    tid = "task_c37_gone"

    async def _run() -> None:
        worker_1, worker_2, bridge, decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid], is_team_lead=False
        )
        _add_confirmed_task(worker_1, tid, "work of gone holder")
        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator
        assert tid in coord._pending_takeovers

        # 1. Idle check counts pending takeovers so worker does not exit early.
        worker_2.deferred_inbox = []
        assert await worker_holds_work(worker_2) is True

        # 2. Delayed pending takeover is already reported as TASK_OWNER_GONE by StuckTasks._owners_gone
        # because the task remains in the gone owner's saved work until adoption (C45(5)).
        stuck_settings = StuckTaskSettings(owner_gone_after_seconds=600, no_progress_after_seconds=600)
        checker = StuckTasks(worker_2, stuck_settings)
        monkeypatch.setattr(checker, "owner_gone_since", lambda _o, _now: clock.now)
        monkeypatch.setattr(checker, "_handbacks", lambda *_a, **_k: None)
        monkeypatch.setattr(checker, "_waiting_for_access", lambda *_a, **_k: None)
        monkeypatch.setattr(checker, "_files_sent_before_upgrade", lambda *_a, **_k: None)
        monkeypatch.setattr(checker, "_outside_records", lambda *_a, **_k: None)
        monkeypatch.setattr(checker, "_waiting_on_nothing", lambda *_a, **_k: None)
        monkeypatch.setattr(checker, "_live_owner_waits", lambda *_a, **_k: None)
        from storage.access_repository import AccessRepository

        monkeypatch.setattr(AccessRepository, "list_requests", lambda *_a, **_k: [])
        findings = checker.findings(clock.now + timedelta(seconds=700))
        assert any(f.subject_id == tid and f.reason == TASK_OWNER_GONE for f in findings)

        # 3. Contract drain stops/refuses pending takeovers: no custody.decide, no adoption.
        worker_2._contract_drain = ContractDrain(reason="other_contract", started_at=clock.now)
        assert is_contract_draining(worker_2) is True
        assert await worker_holds_work(worker_2) is False
        await bridge.rearm_awaiting_tasks_if_ready()
        assert decide_calls == []
        assert worker_2.task_manager.get_task_info(tid) is None
        row = env["custody_repo"].get(TEAM, tid)
        assert row is not None and row.holder_agent_id == "worker_1" and row.custody_token == 1

        # Direct adopt_approved_protocol1_task call also refuses while draining.
        status = await runtime_recovery.adopt_approved_protocol1_task(
            worker_2,
            source_owner_agent_id="worker_1",
            task_id=tid,
            from_holder_agent_id="worker_1",
            custody_token=2,
        )
        assert status == "draining"
        assert worker_2.task_manager.get_task_info(tid) is None
        await coord.close()

    asyncio.run(_run())


def test_c38_probe_k_and_l_gone_saved_task_hands_back_custody_and_post_commit_retry_runs_transitions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C38 (Probes K and L):
    - Probe K: When custody.decide returns ok but the saved task disappeared, log a WARNING
      and send protocol 1 task.handback so team_services releases custody instead of stranding requester.
    - Probe L: When restart transitions raise after DB adoption commits, retry still runs restart
      rules and queues the executing task cleanly."""

    from custom_messages.enums import ProgressState

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c38_kl", clock)
    tid_k = "task_c38_k_gone"
    tid_l = "task_c38_l_exec"

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid_k, tid_l]
        )
        _add_confirmed_task(worker_1, tid_k, "gone before adoption")
        _add_confirmed_task(worker_1, tid_l, "executing when holder died")
        tm1 = worker_1.task_manager
        assert tm1.get_next_task_to_process() == tid_k
        tm1.update_main_task_state(tid_l, ProgressState.IN_PROGRESS, clock.now.isoformat())

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator

        # Probe L: Fail _transition_recovered_tasks once AFTER DB adoption commits.
        real_transition = runtime_recovery._transition_recovered_tasks
        calls = {"n": 0}

        async def _fail_once(agent: Any, *, task_ids: Any = None) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("transient post-commit failure")
            await real_transition(agent, task_ids=task_ids)

        monkeypatch.setattr(runtime_recovery, "_transition_recovered_tasks", _fail_once)

        async def _decide(t: str, tok: int) -> dict[str, Any]:
            return await bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        async def _adopt(
            takeover: Any,
            new_tok: int,
            already_ours: bool,
            *,
            allow_while_draining: bool = False,
        ) -> str:
            return await runtime_recovery.adopt_approved_protocol1_task(
                worker_2,
                source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
                task_id=takeover.task_id,
                from_holder_agent_id=takeover.from_holder_agent_id,
                custody_token=new_tok,
                already_ours=already_ours,
                allow_while_draining=allow_while_draining,
            )

        lookup = lambda t: env["custody_repo"].get(TEAM, t)  # noqa: E731
        tk_l = coord._pending_takeovers[tid_l]
        st1, _d1, tk_l = await coord.run_custody_takeover_once(
            tk_l, send_custody_decide=_decide, lookup_custody_row=lookup, adopt_on_approved=_adopt
        )
        assert st1 == "retry_transient"
        st2, _d2, tk_l = await coord.run_custody_takeover_once(
            tk_l,
            send_custody_decide=_decide,
            lookup_custody_row=lookup,
            adopt_on_approved=_adopt,
            transient_retry_attempt=1,
        )
        assert st2 == "ok"
        assert calls["n"] == 2
        info_l = worker_2.task_manager.get_task_info(tid_l)
        assert info_l is not None
        assert info_l.needs_takeover_transition is False
        assert tid_l in worker_2.task_manager.task_state.task_queue
        assert worker_2.task_manager.task_state.current_in_progress_task_id is None
        assert any("re-queued" in h.summary.lower() for h in (info_l.task.execution_history or []))

        # Probe K: Remove tid_k's saved row before takeover runs.
        worker_1.task_manager.runtime_state_store.clear_task_runtime("worker_1")
        caplog.clear()
        tk_k = coord._pending_takeovers[tid_k]
        with caplog.at_level(logging.WARNING):
            st_k, _dk, _tk_k = await coord.run_custody_takeover_once(
                tk_k, send_custody_decide=_decide, lookup_custody_row=lookup, adopt_on_approved=_adopt
            )
        assert st_k == "dropped"
        assert "event=protocol1_takeover_saved_task_gone" in caplog.text
        assert tid_k in caplog.text
        assert "worker_1" in caplog.text
        # Verify task.handback was published to work.team (and work.control.lead_1) to release custody!
        handbacks = [
            (subj, json.loads(raw.decode("utf-8")))
            for subj, raw, _hdrs in env["js"].published
            if json.loads(raw.decode("utf-8")).get("kind") == "task.handback"
            and json.loads(raw.decode("utf-8")).get("body", {}).get("task_id") == tid_k
        ]
        assert any(".work.team" in subj for subj, _f in handbacks)
        assert handbacks[0][1]["body"]["custody_token"] == 2
        await coord.close()

    asyncio.run(_run())


def test_c39_probe_m_partial_move_rejects_former_holder_save_and_drops_only_moved_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C39 (Probe M) + C40: After one of two tasks moves via incremental adoption, the former holder's
    next save raises RuntimeCustodyLost for the moved task only, releases it from memory while keeping
    the unmoved task intact, and incremental adoption emits zero warnings for the task left behind."""

    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
    from storage.runtime_custody import RuntimeCustodyLost

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c39_probe_m", clock)
    moved, kept = "task_c39_moved", "task_c39_kept"

    def _row_task_ids(agent: Any, owner: str) -> list[str]:
        rows = agent.task_manager.runtime_state_store.load_task_runtime_by_owner(owner)
        if not rows:
            return []
        return sorted(item.task_id for item in decode_runtime_snapshot(rows[0].runtime_state_json).tasks)

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[moved, kept]
        )
        _add_confirmed_task(worker_1, moved, "moved task")
        _add_confirmed_task(worker_1, kept, "kept task")

        released_notifications: list[tuple[str, ...]] = []
        worker_1.task_manager.runtime_snapshot_coordinator.set_custody_lost_listener(lambda tids: released_notifications.append(tids))

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator
        tk = coord._pending_takeovers[moved]

        async def _decide(t: str, tok: int) -> dict[str, Any]:
            return await bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        async def _adopt(
            takeover: Any,
            new_tok: int,
            already_ours: bool,
            *,
            allow_while_draining: bool = False,
        ) -> str:
            return await runtime_recovery.adopt_approved_protocol1_task(
                worker_2,
                source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
                task_id=takeover.task_id,
                from_holder_agent_id=takeover.from_holder_agent_id,
                custody_token=new_tok,
                already_ours=already_ours,
                allow_while_draining=allow_while_draining,
            )

        with caplog.at_level(logging.WARNING):
            st, _d, _tk = await coord.run_custody_takeover_once(
                tk,
                send_custody_decide=_decide,
                lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
                adopt_on_approved=_adopt,
            )
        assert st == "ok"
        # C40(1): Zero WARNINGs for the task intentionally left in source row for later adoption!
        assert [
            r.getMessage()
            for r in caplog.records
            if r.levelno >= logging.WARNING
            and ("excluded by recovery policy" in r.getMessage() or "orphans_dropped" in r.getMessage())
        ] == []
        assert _row_task_ids(worker_2, "worker_1") == [kept]
        assert _row_task_ids(worker_2, "worker_2") == [moved]

        # Former holder attempts a full save while still holding both tasks in memory.
        with pytest.raises(RuntimeCustodyLost) as exc_info:
            worker_1.task_manager.runtime_snapshot_coordinator._persist_runtime_state()
        assert exc_info.value.lost_task_ids == (moved,)
        assert released_notifications == [(moved,)]
        assert _row_task_ids(worker_2, "worker_1") == [kept]
        assert sorted(worker_1.task_manager.task_state.tasks) == [kept]
        # Subsequent save by former holder for the remaining unmoved task succeeds cleanly!
        worker_1.task_manager.runtime_snapshot_coordinator._persist_runtime_state()
        assert _row_task_ids(worker_2, "worker_1") == [kept]
        await coord.close()

    asyncio.run(_run())


def test_c40_closed_leftover_retired_on_dropped_takeover_and_live_holder_skip_logged(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C40(2) + C40(3): When the last pending takeover for a gone owner finishes (even if dropped),
    leftover closed/handed-back tasks in that owner's row are retired cleanly; and skipping an owner
    because another live agent holds custody logs an explicit info line."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c40_cleanup", clock)
    tid_pending = "task_c40_pending"
    tid_closed = "task_c40_closed"

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid_pending, tid_closed]
        )
        _add_confirmed_task(worker_1, tid_pending, "pending takeover")
        _add_confirmed_task(worker_1, tid_closed, "already closed task")
        # Close tid_closed in team_services_task_custody.
        env["custody_repo"].record_task_result_copy(
            team_id=TEAM,
            task_id=tid_closed,
            sender_agent_id="worker_1",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=clock.now,
        )

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator
        assert tid_pending in coord._pending_takeovers
        assert tid_closed not in coord._pending_takeovers
        assert len(worker_2.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1")) == 1

        # Now close tid_pending as well so custody.decide drops the pending takeover.
        env["custody_repo"].record_task_result_copy(
            team_id=TEAM,
            task_id=tid_pending,
            sender_agent_id="worker_1",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=clock.now,
        )
        await bridge.rearm_awaiting_tasks_if_ready()
        tk = coord._takeover_tasks.get(tid_pending)
        if tk is not None:
            await tk
        # Source row for worker_1 is now completely retired even though the takeover ended as 'dropped'!
        assert worker_2.task_manager.runtime_state_store.load_task_runtime_by_owner("worker_1") == []

        # C40(3): Live holder conflict logs event=protocol1_takeover_skipped_live_holder.
        # Save worker_3's snapshot first while worker_3 holds it, then move custody to worker_live_other
        # (simulating worker_live_other having taken custody before saving its own snapshot).
        tid_live = "task_c40_live_other"
        worker_3 = _real_agent(env["custody_repo"].settings, agent_id="worker_3")
        _add_confirmed_task(worker_3, tid_live, "stale copy while worker_live_other holds custody")
        _seed_claimed_task(
            env,
            task_id=tid_live,
            holder_agent_id="worker_live_other",
            holder_host_id=env["w1_id"],
            holder_session_id="s-live",
            claimed_at=clock.now,
        )

        async def _gone_only_w3(_agent: Any, owner_ids: Sequence[str], **_kw: Any) -> list[str]:
            return [oid for oid in owner_ids if oid == "worker_3"]

        monkeypatch.setattr(runtime_recovery, "gone_owner_ids", _gone_only_w3)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            await runtime_recovery.recover_runtime_after_restart(worker_2)
        assert "event=protocol1_takeover_skipped_live_holder" in caplog.text
        assert "worker_live_other" in caplog.text
        await coord.close()

    asyncio.run(_run())


def test_c41_probe_u_post_adoption_retry_still_triggers_former_lead_inbox_drain_and_deferred(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C41 (Probe U): When register_adopted_awaiting_task_locked fails once after DB adoption and
    restart transitions commit, retrying the takeover preserves source_owner_agent_id and still
    fires single-place settlement so the former lead's inbox drain and deferred messages start."""

    from custom_agents import protocol1_custody_runtime as pcr

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c41_probe_u", clock)
    tid = "task_c41_u_gone"

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid], is_team_lead=True
        )
        _add_confirmed_task(worker_1, tid, "work of gone lead")
        worker_2._agent_state_store = SimpleNamespace(query=lambda _q: [SimpleNamespace(self_id="worker_1")])
        taken_deferred_from: list[str] = []

        async def _restore_role(*, stale_owner_filter: Any) -> bool:
            eligible = await stale_owner_filter(["worker_1"])
            taken_deferred_from.extend(eligible)
            return False

        admitted_c35: list[Any] = []
        worker_2.deferred_inbox.admit_with_replay = AsyncMock(
            side_effect=lambda env_msg, **_kw: (admitted_c35.append(env_msg), ReplayStatus.NEW)[1]
        )
        worker_2.deferred_inbox.restore_role = _restore_role
        drains: list[tuple[str, ...]] = []
        original_request = bridge.request_gone_agent_drains

        def _spy_drains(ids: Any) -> Any:
            drains.append(tuple(ids))
            return original_request(ids)

        bridge.request_gone_agent_drains = _spy_drains
        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator
        real_register = coord.register_adopted_awaiting_task_locked
        failures = {"left": 1}

        async def _register_fails_once(*args: Any, **kwargs: Any) -> Any:
            if failures["left"] > 0:
                failures["left"] -= 1
                raise RuntimeError("transient register_adopted_awaiting_task_locked failure")
            return await real_register(*args, **kwargs)

        coord.register_adopted_awaiting_task_locked = _register_fails_once
        real_sleep = asyncio.sleep
        monkeypatch.setattr(pcr.asyncio, "sleep", lambda _delay: real_sleep(0))

        await bridge.rearm_awaiting_tasks_if_ready()
        for task in list(coord._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)
        monkeypatch.setattr(pcr.asyncio, "sleep", real_sleep)

        info = worker_2.task_manager.get_task_info(tid)
        assert info is not None
        assert list(coord._pending_takeovers) == []
        row = env["custody_repo"].get(TEAM, tid)
        assert row is not None and row.holder_agent_id == "worker_2" and row.custody_token == 2
        assert drains == [("worker_1",)]
        assert taken_deferred_from == ["worker_1"]
        await coord.close()

    asyncio.run(_run())


def test_c42_probe_t_leftover_queued_admitted_task_is_adopted_not_deleted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C42 (Probe T): When a gone owner holds one claimed task and one admitted task whose
    claim was never recorded (custody STATE_QUEUED), settling the claimed task's takeover adopts
    the queued task via the unified rule set and keeps it awaiting custody instead of deleting it."""

    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
    from storage.team_custody_repository import STATE_QUEUED

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c42_probe_t", clock)
    claimed, admitted = "task_c42_claimed", "task_c42_admitted"

    def _row_ids(agent: Any, owner: str) -> list[str]:
        rows = agent.task_manager.runtime_state_store.load_task_runtime_by_owner(owner)
        if not rows:
            return []
        return sorted(item.task_id for item in decode_runtime_snapshot(rows[0].runtime_state_json).tasks)

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[claimed]
        )
        _add_confirmed_task(worker_1, claimed, "claimed work of gone holder")
        env["custody_repo"].record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=admitted,
                root_task_id=admitted,
                parent_task_id=None,
                request_id=f"req_{admitted}",
                task_number=2,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id=f"msg_{admitted}",
                authority_token=None,
                person_ref=env["alice_ref"],
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=2),
                now=clock.now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )
        worker_1.task_manager.add_task(
            Task(task_id=admitted, task_type=MessageMetaType.REQUEST, problem_statement="admitted unclaimed"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=admitted,
            protocol1_origin="delegation",
            awaiting_custody=True,
            awaiting_custody_since=clock.now.isoformat(),
        )

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        await bridge.rearm_awaiting_tasks_if_ready()
        coord = bridge.custody_coordinator
        for task in list(coord._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)

        # Claimed task moved to worker_2 AND queued admitted task was adopted (NOT deleted)!
        assert sorted(worker_2.task_manager.task_state.tasks) == sorted([claimed, admitted])
        assert _row_ids(worker_2, "worker_1") == []
        assert _row_ids(worker_2, "worker_2") == sorted([claimed, admitted])
        admitted_info = worker_2.task_manager.get_task_info(admitted)
        assert admitted_info is not None and admitted_info.awaiting_custody is True
        admitted_row = env["custody_repo"].get(TEAM, admitted)
        assert admitted_row is not None and admitted_row.state == STATE_QUEUED
        await coord.close()

    asyncio.run(_run())


def test_c43_probe_q_gateway_answer_defers_durably_across_second_restart_and_task_steer_defers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C43 (Probe Q): A gateway task.answer arriving while takeover is pending raises DeferDelivery
    in the protocol 1 bridge (staying durable in JetStream rather than acking into memory). If the
    first replacement stops before adoption, the next replacement adopts the task and applies the
    redelivered answer cleanly. Protocol 1 task.steer also raises DeferDelivery while pending."""

    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import ProgressState
    from protocol1_durable.durable_receiver import DeferDelivery
    from tests.test_step7b_protocol1_stops_and_steering import _make_delivery

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c43_probe_q", clock)
    q_parent, q_id = "task_c43_q_parent", "tq_c43_1"

    async def _run() -> None:
        worker_1, worker_2, bridge_2, _decide_2 = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[q_parent], is_team_lead=True
        )
        _add_confirmed_task(worker_1, q_parent, "task waiting on a person's answer")
        worker_1.task_manager.update_main_task_state(q_parent, ProgressState.WAITING, clock.now.isoformat())
        worker_1.task_manager.add_task_query(
            q_parent,
            TaskQuery(task_query_id=q_id, parent_task_id=q_parent, query_type=MessageMetaType.REQUEST, message="Confirm?"),
        )

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord_2 = bridge_2.custody_coordinator
        assert coord_2.has_pending_pre_adoption_takeover(q_parent) is True

        # 1. Gateway task.answer reaches worker_2 while takeover is still pending -> MUST raise DeferDelivery!
        delivery_2 = _make_delivery(
            env=env,
            sender_id=env["gw_id"],
            sender_agent=None,
            sender_session=None,
            receiver_agent="worker_2",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.answer",
            body={
                "task_id": q_parent,
                "question_id": q_id,
                "text": "Yes, proceed.",
            },
            clock=clock,
            authority=root_task_token(
                env["gw_id"],
                team=TEAM,
                person_ref=env["alice_ref"],
                root_task_id=q_parent,
                request_id=f"req_{q_parent}",
                issued=clock.now,
                lifetime_seconds=7200,
            ),
            subject_kind="agent",
        )
        with pytest.raises(DeferDelivery):
            await bridge_2.handle_inbox_delivery(delivery_2)

        # Protocol 1 task.steer also raises DeferDelivery while takeover is pending!
        await env["place_and_open_session"](
            "lead_other",
            host_identity=env["lead_id"],
            agent_type="TeamArchitect",
            agent_role="lead",
            sess_id="s-lead-other",
        )
        steer_delivery = _make_delivery(
            env=env,
            sender_id=env["lead_id"],
            sender_agent="lead_other",
            sender_session="s-lead-other",
            receiver_agent="worker_2",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.steer",
            body={
                "task_id": q_parent,
                "steer_id": "steer_c43_1",
                "action": {"type": "guidance", "source": "lead", "text": "Stay focused."},
            },
            clock=clock,
            subject_kind="control",
        )
        with pytest.raises(DeferDelivery):
            await bridge_2.handle_control_delivery(steer_delivery)

        # 2. worker_2 stops BEFORE adoption!
        await coord_2.close()

        # 3. worker_3 starts, adopts q_parent, and receives the redelivered gateway task.answer!
        storage_settings = env["custody_repo"].settings
        await env["place_and_open_session"](
            "worker_3", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w3"
        )
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        identity_3 = env["w1_id"].with_session("worker_3", "s-w3")
        host_3 = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=identity_3, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        monkeypatch.setattr(
            runtime_recovery,
            "gone_owner_ids",
            AsyncMock(side_effect=lambda _a, ids, **_k: [i for i in ids if i in {"worker_1", "worker_2"}]),
        )
        worker_3 = _real_agent(storage_settings, agent_id="worker_3", is_team_lead=True)
        admitted_3: list[Any] = []
        worker_3.deferred_inbox.admit_with_replay = AsyncMock(
            side_effect=lambda env_msg, **_kw: (admitted_3.append(env_msg), ReplayStatus.NEW)[1]
        )
        worker_3._conversation_store = None
        worker_3._resume_parent_task_if_ready = AsyncMock()
        worker_3._runtime_coordinator = lambda: SimpleNamespace(
            defer_envelope_if_blocked=lambda **_kw: False,
            replay_event_id=None,
        )
        worker_3.team_comms = SimpleNamespace(send_message=AsyncMock())
        worker_3._find_original_task_query = lambda parent_id, qid: next(
            (q for q in worker_3.task_manager.get_task_queries(parent_id) if q.task_query_id == qid),
            None,
        )
        worker_3._record_user_clarification_in_conversation_store = AsyncMock()
        worker_3._schedule_task_execution = lambda *_a, **_k: None
        worker_3.process_llm_interaction = AsyncMock(return_value=None)
        worker_3._handle_llm_result = AsyncMock(return_value=None)
        worker_3._build_turn_prompt = lambda *_a, **_k: "prompt"
        worker_3._prepare_turn_input = AsyncMock(return_value=("prompt", None))
        _attach_authority_verifier(worker_3, env, clock)
        bridge_3 = build_agent_protocol1_work_bridge(
            worker_3, host_3, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        async def _send_3(body: dict[str, Any], _timeout: float) -> dict[str, Any]:
            verified = env["verify_svc_team_frame"](
                env["w1_id"], kind="custody.decide", body=body, agent="worker_3", session="s-w3"
            )
            return await env["custody_ops"].handle(verified)

        bridge_3._custody_decide_sender = _send_3
        bridge_3._session_ready = True
        worker_3._protocol1_work_bridge = bridge_3
        worker_3._protocol1_host = host_3

        await runtime_recovery.recover_runtime_after_restart(worker_3)
        await bridge_3.rearm_awaiting_tasks_if_ready()
        for task in list(bridge_3.custody_coordinator._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)

        assert worker_3.task_manager.get_task_info(q_parent) is not None
        # Redelivered answer now succeeds on worker_3!
        delivery_3 = _make_delivery(
            env=env,
            sender_id=env["gw_id"],
            sender_agent=None,
            sender_session=None,
            receiver_agent="worker_3",
            receiver_runtime=env["w1_id"].runtime,
            kind="task.answer",
            body={
                "task_id": q_parent,
                "question_id": q_id,
                "text": "Yes, proceed.",
            },
            clock=clock,
            authority=root_task_token(
                env["gw_id"],
                team=TEAM,
                person_ref=env["alice_ref"],
                root_task_id=q_parent,
                request_id=f"req_{q_parent}",
                issued=clock.now,
                lifetime_seconds=7200,
            ),
            subject_kind="agent",
        )
        status_3 = await bridge_3.handle_inbox_delivery(delivery_3)
        assert status_3 is ReplayStatus.NEW
        assert len(admitted_3) == 1
        # Apply the admitted answer on worker_3 and verify the task history recorded it!
        from custom_agents.task_message_runtime import _handle_task_query_message

        ans_env = admitted_3[0]
        await _handle_task_query_message(
            worker_3,
            ans_env.msg_content,
            ans_env.msg_header,
            ans_env.msg_meta,
        )
        info_3 = worker_3.task_manager.get_task_info(q_parent)
        assert info_3 is not None
        assert any("Yes, proceed." in h.summary for h in (info_3.task.execution_history or []))
        await bridge_3.custody_coordinator.close()

    asyncio.run(_run())


def test_c44_probe_n_drain_starts_while_custody_decide_answered_ok_hands_back_custody(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C44 (Probe N): When contract drain begins while an in-flight custody.decide RPC is answered
    'ok', the leaving agent treats custody as held, does NOT cancel the in-flight RPC, and sends
    protocol 1 task.handback with the new custody_token so zero custody rows are stranded."""

    from custom_agents.contract_drain_state import ContractDrain

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c44_probe_n", clock)
    tid = "task_c44_n_gone"

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid]
        )
        _add_confirmed_task(worker_1, tid, "work of gone holder")
        await runtime_recovery.recover_runtime_after_restart(worker_2)
        handbacks: list[dict[str, Any]] = []
        bridge.send_task_handback = AsyncMock(side_effect=lambda **kw: handbacks.append(kw))
        inner = bridge._custody_decide_sender

        async def _send_then_drain(body: dict[str, Any], timeout: float) -> dict[str, Any]:
            answer = await inner(body, timeout)
            # Contract drain begins AND cancel_pending_takeovers runs while the answer travels back!
            worker_2._contract_drain = ContractDrain(reason="other_contract", started_at=clock.now)
            bridge.custody_coordinator.cancel_pending_takeovers(reason="contract_drain")
            return answer

        bridge._custody_decide_sender = _send_then_drain
        await bridge.rearm_awaiting_tasks_if_ready()
        coord = bridge.custody_coordinator
        for task in list(coord._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)

        # Leaving agent sent task.handback with the NEW custody_token (2) so requester can redispatch!
        assert len(handbacks) == 1
        assert handbacks[0]["task_id"] == tid
        assert handbacks[0]["custody_token"] == 2
        assert handbacks[0]["disposition"] == "interrupted"
        assert "other_message_contract" in str(handbacks[0]["reason"])
        assert list(coord._pending_takeovers) == []
        assert worker_2.task_manager.get_task_info(tid) is None
        await coord.close()

    asyncio.run(_run())


@pytest.mark.parametrize("operation", ["complete", "fail"])
def test_c45_probe_v_refused_save_drops_moved_task_and_retries_kept_task_completion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    """C45 (Probe V): After one of two tasks moves via incremental adoption, completing or failing
    the OTHER (kept) task on the former holder drops only the moved task, retries the save once for
    the kept task, archives the kept task cleanly, and custody_moved returns False for kept."""

    from custom_agents.custody_loss import custody_moved
    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
    from custom_messages.enums import ProgressState
    from storage.runtime_custody import CustodyStore, RuntimeCustodyLost

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / f"c45_probe_v_{operation}", clock)
    moved, kept = "task_c45_v_moved", "task_c45_v_kept"

    def _row_ids(agent: Any, owner: str) -> list[str]:
        rows = agent.task_manager.runtime_state_store.load_task_runtime_by_owner(owner)
        if not rows:
            return []
        return sorted(item.task_id for item in decode_runtime_snapshot(rows[0].runtime_state_json).tasks)

    async def _run() -> None:
        worker_1, worker_2, bridge, _decide_calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[moved, kept]
        )
        _add_confirmed_task(worker_1, kept, "the task worker_1 keeps and is running")
        _add_confirmed_task(worker_1, moved, "the task that moves")
        tm1 = worker_1.task_manager
        assert tm1.get_next_task_to_process() == kept
        tm1.update_main_task_state(kept, ProgressState.IN_PROGRESS, clock.now.isoformat())

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        coord = bridge.custody_coordinator
        tk = coord._pending_takeovers[moved]

        async def _decide(t: str, tok: int) -> dict[str, Any]:
            return await bridge.request_custody_decide(task_id=t, seen_custody_token=tok)

        async def _adopt(
            takeover: Any,
            new_tok: int,
            already_ours: bool,
            *,
            allow_while_draining: bool = False,
        ) -> str:
            return await runtime_recovery.adopt_approved_protocol1_task(
                worker_2,
                source_owner_agent_id=str(takeover.source_owner_agent_id or ""),
                task_id=takeover.task_id,
                from_holder_agent_id=takeover.from_holder_agent_id,
                custody_token=new_tok,
                already_ours=already_ours,
                allow_while_draining=allow_while_draining,
            )

        st, _d, _tk = await coord.run_custody_takeover_once(
            tk,
            send_custody_decide=_decide,
            lookup_custody_row=lambda t: env["custody_repo"].get(TEAM, t),
            adopt_on_approved=_adopt,
        )
        assert st == "ok"

        ts = clock.now.isoformat()
        if operation == "complete":
            tm1.complete_task(kept, ts)
        else:
            assert tm1.fail_task(kept, "The model failed.", ts) is True

        # Kept task completed/failed and archived cleanly; moved task dropped; row cleared!
        assert tm1.get_task_info(kept) is None
        assert tm1.get_task_from_db(kept) is not None
        assert _row_ids(worker_2, "worker_1") == []
        assert sorted(tm1.task_state.tasks) == []
        # custody_moved returns False for kept when lost_task_ids only names moved!
        assert (
            custody_moved(
                worker_1,
                kept,
                RuntimeCustodyLost("worker_1", CustodyStore.TASK_RUNTIME, lost_task_ids=(moved,)),
            )
            is False
        )
        assert (
            custody_moved(
                worker_1,
                moved,
                RuntimeCustodyLost("worker_1", CustodyStore.TASK_RUNTIME, lost_task_ids=(moved,)),
            )
            is True
        )
        await coord.close()

    asyncio.run(_run())


def test_c46_probes_n2a_and_n2b_drain_cancel_after_answer_and_during_adoption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C46 (Probes N2a & N2b):
    - N2a: Drain mark is set when custody.decide answers ok, and cancel_pending_takeovers runs one
      loop step later while hand-back is in flight -> cancel returns 0, task.handback(token=2) is
      sent cleanly, zero stranded custody.
    - N2b: Drain starts inside adopt_approved_protocol1_task (at _task_lock) after custody.decide
      answered ok -> cancel returns 0, adoption refuses draining without touching worker_1's row,
      and the loop immediately hands back custody with token=2."""

    import inspect
    from custom_agents.contract_drain_state import ContractDrain

    clock_a = _FakeClock(NOW)
    env_a = _make_full_trust_env(tmp_path / "c46_n2a", clock_a)
    clock_b = _FakeClock(NOW)
    env_b = _make_full_trust_env(tmp_path / "c46_n2b", clock_b)

    async def _run_n2a() -> None:
        clock, env = clock_a, env_a
        tid = "task_c46_n2a"
        worker_1, worker_2, bridge, _calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid]
        )
        _add_confirmed_task(worker_1, tid, "work of gone holder n2a")
        await runtime_recovery.recover_runtime_after_restart(worker_2)
        handbacks: list[dict[str, Any]] = []
        bridge.send_task_handback = AsyncMock(side_effect=lambda **kw: handbacks.append(kw))
        inner = bridge._custody_decide_sender
        cancelled: dict[str, Any] = {"n": None}
        loop = asyncio.get_running_loop()

        async def _send_then_drain(body: dict[str, Any], timeout: float) -> dict[str, Any]:
            answer = await inner(body, timeout)
            worker_2._contract_drain = ContractDrain(reason="other_contract", started_at=clock.now)
            loop.call_soon(
                lambda: cancelled.__setitem__(
                    "n", bridge.custody_coordinator.cancel_pending_takeovers(reason="contract_drain")
                )
            )
            return answer

        bridge._custody_decide_sender = _send_then_drain
        await bridge.rearm_awaiting_tasks_if_ready()
        coord = bridge.custody_coordinator
        for task in list(coord._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)
        assert cancelled["n"] == 0
        assert len(handbacks) == 1
        assert handbacks[0]["task_id"] == tid
        assert handbacks[0]["custody_token"] == 2
        assert worker_2.task_manager.get_task_info(tid) is None
        assert coord.has_pending_takeovers() is False
        assert coord.has_in_flight_takeovers() is False
        await coord.close()

    async def _run_n2b() -> None:
        clock, env = clock_b, env_b
        tid = "task_c46_n2b"
        worker_1, worker_2, bridge, _calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[tid]
        )
        _add_confirmed_task(worker_1, tid, "work of gone holder n2b")
        await runtime_recovery.recover_runtime_after_restart(worker_2)
        handbacks: list[dict[str, Any]] = []
        bridge.send_task_handback = AsyncMock(side_effect=lambda **kw: handbacks.append(kw))
        cancelled: dict[str, Any] = {"n": None}
        coord = bridge.custody_coordinator
        real_lock = coord._task_lock

        def _lock_then_drain(task_id: str) -> Any:
            if worker_2.__dict__.get("_contract_drain") is None and task_id == tid and cancelled["n"] is None:
                if any(f.function == "adopt_approved_protocol1_task" for f in inspect.stack()):
                    worker_2._contract_drain = ContractDrain(reason="other_contract", started_at=clock.now)
                    asyncio.get_running_loop().call_soon(
                        lambda: cancelled.__setitem__(
                            "n", coord.cancel_pending_takeovers(reason="contract_drain")
                        )
                    )
            return real_lock(task_id)

        coord._task_lock = _lock_then_drain
        await bridge.rearm_awaiting_tasks_if_ready()
        for task in list(coord._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)
        assert cancelled["n"] == 0
        assert len(handbacks) == 1
        assert handbacks[0]["task_id"] == tid
        assert handbacks[0]["custody_token"] == 2
        assert worker_2.task_manager.get_task_info(tid) is None
        assert coord.has_pending_takeovers() is False
        assert coord.has_in_flight_takeovers() is False
        await coord.close()

    asyncio.run(_run_n2a())
    asyncio.run(_run_n2b())


def test_c47_probe_w_leftover_queued_without_waiting_mark_is_prepared_rearmed_and_isolated(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C47 (Probe W + settlement isolation):
    1. A leftover queued task saved WITHOUT awaiting_custody=True is adopted after the last pending
       takeover settles, passed through prepare_protocol1_takeover_tasks BEFORE transitions, and
       rearmed so send_task_claimed is called and its confirmation timer runs.
    2. An error in _adopt_remaining_untracked_owner_tasks in handle_takeover_settled never skips
       gone-lead inbox drains or deferred-message takeover."""

    from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
    from storage.team_custody_repository import STATE_QUEUED

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c47_probe_w", clock)
    claimed, closed, queued_no_mark = "task_c47_claimed", "task_c47_closed", "task_c47_queued_nomark"

    def _row_ids(agent: Any, owner: str) -> list[str]:
        rows = agent.task_manager.runtime_state_store.load_task_runtime_by_owner(owner)
        if not rows:
            return []
        return sorted(item.task_id for item in decode_runtime_snapshot(rows[0].runtime_state_json).tasks)

    async def _run() -> None:
        worker_1, worker_2, bridge, _calls = await _prepare_same_runtime_takeover_pair(
            env, clock, monkeypatch, task_ids=[claimed, closed]
        )
        _add_confirmed_task(worker_1, claimed, "claimed work")
        _add_confirmed_task(worker_1, closed, "closed work")
        env["custody_repo"].record_task_result_copy(
            team_id=TEAM,
            task_id=closed,
            sender_agent_id="worker_1",
            sender_is_team_services=False,
            outcome_state="completed",
            outcome_custody_token=1,
            now=clock.now,
        )
        # Saved WITHOUT awaiting_custody=True BEFORE team_services queued row (simulates legacy/corrupt pre-crash snapshot):
        worker_1.task_manager.add_task(
            Task(task_id=queued_no_mark, task_type=MessageMetaType.REQUEST, problem_statement="queued without waiting mark"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature=""),
            MessageMeta(from_agent_name="lead_1", to_named_agent_type="Researcher"),
            owner_person_id="usr_alice",
            protocol1_custody=True,
            protocol1_root_task_id=queued_no_mark,
            protocol1_origin="delegation",
            awaiting_custody=False,
        )
        env["custody_repo"].record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=queued_no_mark,
                root_task_id=queued_no_mark,
                parent_task_id=None,
                request_id=f"req_{queued_no_mark}",
                task_number=3,
                origin="delegation",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Researcher",
                dispatch_message_id=f"msg_{queued_no_mark}",
                authority_token=None,
                person_ref=env["alice_ref"],
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=2),
                now=clock.now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id="lead_1",
                sender_session_role="lead",
            )
        )

        order: list[str] = []
        real_prepare = runtime_recovery.prepare_protocol1_takeover_tasks
        real_transition = runtime_recovery._transition_recovered_tasks

        async def _spy_prepare(agent: Any, mapping: Any) -> None:
            order.append(f"prepare:{sorted(mapping)}")
            await real_prepare(agent, mapping)

        async def _spy_transition(agent: Any, *, task_ids: Any = None) -> None:
            order.append(f"transition:{sorted(task_ids or ())}")
            await real_transition(agent, task_ids=task_ids)

        monkeypatch.setattr(runtime_recovery, "prepare_protocol1_takeover_tasks", _spy_prepare)
        monkeypatch.setattr(runtime_recovery, "_transition_recovered_tasks", _spy_transition)

        claims_sent: list[str] = []
        real_claim = bridge.send_task_claimed

        async def _spy_claim(**kw: Any) -> Any:
            claims_sent.append(str(kw.get("task_id")))
            return await real_claim(**kw)

        bridge.send_task_claimed = _spy_claim

        await runtime_recovery.recover_runtime_after_restart(worker_2)
        await bridge.rearm_awaiting_tasks_if_ready()
        coord = bridge.custody_coordinator
        for task in list(coord._takeover_tasks.values()):
            await asyncio.wait_for(task, timeout=10)
        await asyncio.sleep(0.05)

        assert worker_2.task_manager.get_task_info(closed) is None
        q_info = worker_2.task_manager.get_task_info(queued_no_mark)
        assert q_info is not None and q_info.awaiting_custody is True
        assert queued_no_mark in claims_sent
        assert queued_no_mark in coord._awaiting_meta
        assert _row_ids(worker_2, "worker_1") == []
        assert _row_ids(worker_2, "worker_2") == sorted([claimed, queued_no_mark])
        assert env["custody_repo"].get(TEAM, queued_no_mark).state == STATE_QUEUED
        prep_idx = next(i for i, e in enumerate(order) if e == f"prepare:['{queued_no_mark}']")
        trans_idx = next(i for i, e in enumerate(order) if e == f"transition:['{queued_no_mark}']")
        assert prep_idx < trans_idx

        # Settlement isolation: failure in leftover adoption MUST NOT skip gone-lead drain or deferred takeover!
        drains_triggered: list[tuple[str, ...]] = []
        deferred_called = {"n": 0}
        worker_2.is_team_lead = True
        worker_2.deferred_inbox = SimpleNamespace(messages=[])
        bridge.request_gone_agent_drains = lambda ids: drains_triggered.append(tuple(ids))

        async def _boom(*_a: Any, **_kw: Any) -> None:
            raise RuntimeError("leftover store transient error")

        async def _fake_deferred(_agent: Any) -> int:
            deferred_called["n"] += 1
            return 0

        monkeypatch.setattr(runtime_recovery, "_adopt_remaining_untracked_owner_tasks", _boom)
        monkeypatch.setattr(runtime_recovery, "_take_over_deferred_messages", _fake_deferred)
        fake_tk = SimpleNamespace(task_id="t_iso", source_owner_agent_id="lead_old_1")
        await runtime_recovery.handle_takeover_settled(worker_2, fake_tk, "adopted")
        assert drains_triggered == [("lead_old_1",)]
        assert deferred_called["n"] == 1
        await coord.close()

    asyncio.run(_run())
