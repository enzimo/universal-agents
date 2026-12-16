"""Unit and integration tests for Step 7b Checkpoint 3 (A3 / Decision 105):

- Exclusive protocol 1 ``task.handback`` in ``lease_loss_wind_down.py`` and ``worker_handback_runtime.py``
  (copy-first to ``work.team`` + primary to ``work.control.<requester|lead>``)
- Removal of ``WorkerTaskHandbackV1`` wire wrapper and ``MessageEnvelope`` refusal
- Redispatch with ``body.reassignment`` and ``team_services`` prior-holder / handback_id enforcement
- Contract-drain ``WIND_DOWN_OTHER_CONTRACT`` cause round-tripping and escalation exemption
- Scheduled worker run handback reconstruction, C02 seed deferral, and skip-window suppression
- Decision 105: loading and idempotent migration of settled handbacks with ``worker_agent_id`` > 32 chars
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from custom_agents.control_runtime import register_protocol1_stop_executor_hook
from custom_agents.lease_loss_wind_down import (
    LeaseLossWindDown,
    _handed_back,
    _publish_handback,
)
from custom_agents.protocol1_delegation import decode_task_handback
from custom_agents.protocol1_work import (
    build_agent_protocol1_work_bridge,
    decode_task_request_envelope,
)
from custom_agents.runtime_recovery import register_protocol1_recovery_hooks
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_steering_runtime import register_protocol1_steering_hooks
from custom_agents.worker_handback_runtime import register_confirmation_timeout_handback_hook
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HANDBACK_INTERRUPTED,
    HANDBACK_NOT_STARTED,
    WIND_DOWN_CONFIRMATION_TIMEOUT,
    WIND_DOWN_LEASE_LOST,
    WIND_DOWN_OTHER_CONTRACT,
    WIND_DOWN_UNKNOWN,
    WorkerHandbackRecord,
    WorkerLeaseLossEvidenceV1,
    encode_handback_wire_reason,
    handback_identity,
    parse_handback_wire_reason,
)
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import Receiver, verify_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from protocol1_durable.durable_receiver import DeferDelivery, DeliveryRefused, DurableDelivery
from instance_upgrades.gateway_work import _UpgradeContext, _convert_worker_task_handbacks
from storage.delegated_task_repository import DelegatedTaskRepository
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.schedule_occurrences import ensure_occurrence_schema, occurrence_index_columns
from storage.sql_dialect import SQLITE
from storage.team_custody_repository import STATE_CLAIMED, STATE_HANDED_BACK, STATE_QUEUED
from storage.worker_handback_repository import (
    HANDBACK_STATUS_REDISPATCHED,
    HANDBACK_STATUS_SUPERSEDED,
    WorkerHandbackRepository,
)
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_step7b_protocol1_stops_and_steering import NOW, _make_agent
from tests.test_step7b_team_services_withdrawal_and_custody_decide import _make_full_trust_env

register_protocol1_stop_executor_hook()
register_protocol1_steering_hooks()
register_protocol1_recovery_hooks()
register_confirmation_timeout_handback_hook()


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


def test_worker_task_handback_v1_removed_from_contracts_and_envelope() -> None:
    """A3: WorkerTaskHandbackV1 wire wrapper class is deleted and rejected by MessageEnvelope."""

    import custom_messages.contracts.worker_handback_v1 as mod

    assert not hasattr(mod, "WorkerTaskHandbackV1")
    with pytest.raises(ValidationError):
        MessageEnvelope.model_validate(
            {
                "msg_content": {
                    "message_class": "WorkerTaskHandbackV1",
                    "handback_id": "hb_1",
                    "team_id": TEAM,
                    "worker_agent_id": "worker_1",
                    "worker_named_agent_type": "Researcher",
                },
                "msg_header": {"from_agent_id": "worker_1"},
            }
        )


def test_handback_wire_reason_round_trips_other_contract_and_lease_lost() -> None:
    """WIND_DOWN_OTHER_CONTRACT vs WIND_DOWN_LEASE_LOST round-trip through body.reason."""

    wire_other = encode_handback_wire_reason(
        WIND_DOWN_OTHER_CONTRACT,
        "Its process runs another message contract than its installation.",
    )
    cause_other, detail_other = parse_handback_wire_reason(wire_other)
    assert cause_other == WIND_DOWN_OTHER_CONTRACT
    assert "another message contract" in detail_other

    wire_lease = encode_handback_wire_reason(WIND_DOWN_LEASE_LOST, "stale_launch_lease")
    cause_lease, detail_lease = parse_handback_wire_reason(wire_lease)
    assert cause_lease == WIND_DOWN_LEASE_LOST
    assert detail_lease == "stale_launch_lease"


def test_e2e_lease_loss_handback_to_redispatch_with_body_reassignment_and_prior_holder_enforcement(
    tmp_path: Path,
) -> None:
    """A3: lease_loss_wind_down -> signed task.handback -> team_services -> TeamLead redispatch with body.reassignment."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    delegated_repo = DelegatedTaskRepository(storage_settings)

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

        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")

        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead._delegated_task_repository = delegated_repo
        lead.named_agent_type_queue_map = {"Researcher": f"{TEAM}_Researcher"}
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead,
            lead_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            emit_claim_on_admit=False,
            clock=lambda: clock.now,
        )
        lead._protocol1_work_bridge = lead_bridge

        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker.named_agent_type = "Researcher"
        worker.known_agents = SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        )
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker._protocol1_work_bridge = worker_bridge

        # 1. Seed original delegated subtask in team_services, lead's TaskManager, delegated_repo, and worker_1.
        auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="root_hb1",
            request_id="req_hb1",
            person_ref=env["alice_ref"],
            issued=clock.now,
        )
        gw_ctx = GatewayContext(task_context=AuthorityTokenRecord.model_validate(auth))
        lead.task_manager.add_task("root_hb1", gateway_context=gw_ctx)
        sub_info = lead.task_manager.add_task(
            "sub_hb1",
            parent_task_id="root_hb1",
            root_task_id="root_hb1",
            gateway_context=gw_ctx,
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )
        sub_info.meta = sub_info.meta.model_copy(update={"to_named_agent_type": "Researcher"})
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_hb1",
            parent_task_id="root_hb1",
            root_task_id="root_hb1",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=None,
        )
        delegated_repo.record_claim(
            team_id=TEAM,
            task_id="sub_hb1",
            worker_agent_id="worker_1",
            worker_agent_name="Researcher-1",
            claimed_at=NOW,
        )

        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_hb1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_hb1",
                        "parent_task_id": "root_hb1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Collect Q4 benchmarks",
                },
                agent="lead_1",
                session="s-lead",
                authority=auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_hb1", "task_id": "sub_hb1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        row_claimed = env["custody_repo"].get(TEAM, "sub_hb1")
        assert row_claimed is not None and row_claimed.state == STATE_CLAIMED and row_claimed.custody_token == 1

        worker.task_manager.add_task(
            "sub_hb1",
            parent_task_id="root_hb1",
            root_task_id="root_hb1",
            custody_token=1,
            awaiting_custody=False,
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )

        # 2. Worker loses lease and calls _publish_handback -> emits ONLY signed protocol 1 task.handback
        #    (copy-first to work.team + primary to work.control.lead_1; zero legacy team_comms sends).
        action_note = DispatchedActionNoteV1(
            action_id="act_hb1",
            action_type="notify_user",
            status="dispatched",
            summary="Sent partial progress",
        )
        w_info = worker.task_manager.get_task_info("sub_hb1")
        handed = _handed_back(
            w_info.task,
            w_info.header,
            w_info.meta,
            disposition=HANDBACK_INTERRUPTED,
            prior_state=ProgressState.IN_PROGRESS.value,
            dispatched_actions=(action_note,),
        )
        state = LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id="launch_hb1",
                cause=WIND_DOWN_LEASE_LOST,
                reason="stale_launch_lease",
                lease_lost_at_utc=clock.now,
                recent_scheduler_errors=("sqlite busy",),
            ),
            deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
        env["js"].published.clear()
        assert await _publish_handback(worker, state, handed) is True
        worker.team_comms.send_message.assert_not_awaited()

        published_hb = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(published_hb) == 2
        assert published_hb[0][0].endswith(".work.team")
        assert published_hb[0][1]["kind"] == "task.handback"
        assert published_hb[0][1]["body"]["custody_token"] == 1
        assert published_hb[0][1]["body"]["disposition"] == "interrupted"
        assert published_hb[0][1]["body"]["scheduler_errors"] == ["sqlite busy"]
        assert published_hb[0][1]["body"]["actions"][0]["action_id"] == "act_hb1"
        assert ".work.control.lead_1." in published_hb[1][0] or published_hb[1][0].endswith(".work.control.lead_1")

        # 3. If primary reaches lead BEFORE copy-first work.team commits -> DeferDelivery!
        lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime, agent_role="lead")
        lead_hb_delivery = _delivery_from_raw(
            env,
            published_hb[1][0],
            published_hb[1][2],
            receiver=lead_receiver,
            scope=f"agent:{TEAM}:lead_1",
            now=clock.now,
        )
        with pytest.raises(DeferDelivery):
            await lead_bridge.handle_control_delivery(lead_hb_delivery)

        # 4. Deliver copy-first work.team frame to team_services -> STATE_HANDED_BACK!
        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        ts_hb_delivery = _delivery_from_raw(
            env,
            published_hb[0][0],
            published_hb[0][2],
            receiver=ts_receiver,
            scope=f"team_services:{TEAM}",
            now=clock.now,
        )
        await env["work_inbox"].handle_delivery(ts_hb_delivery)
        row_hb = env["custody_repo"].get(TEAM, "sub_hb1")
        assert row_hb is not None and row_hb.state == STATE_HANDED_BACK
        assert row_hb.prior_holder_agent_id == "worker_1"
        expected_hb_id = handback_identity(worker_agent_id="worker_1", launch_id="launch_hb1", task_id="sub_hb1")
        assert row_hb.last_handback_id == expected_hb_id

        # 5. team_services enforces prior-holder redispatch rule: wrong prior_holder is refused!
        with pytest.raises(DeliveryRefused) as bad_req_exc:
            await env["work_inbox"].handle_delivery(
                env["verify_to_team_work"](
                    env["lead_id"],
                    kind="task.request",
                    body={
                        "task_id": "sub_hb1",
                        "target": {"kind": "pool", "id": "Researcher"},
                        "work": {
                            "origin": "delegation",
                            "root_task_id": "root_hb1",
                            "parent_task_id": "root_hb1",
                            "reply_to": {"target": "agent", "id": "lead_1"},
                            "topology": "hub_and_spoke",
                        },
                        "instructions": "Bad redispatch",
                        "reassignment": {
                            "handback_id": expected_hb_id,
                            "prior_holder": "worker_2",  # wrong prior holder!
                            "prior_disposition": "interrupted",
                            "interruption_count": 1,
                            "actions": [],
                        },
                    },
                    agent="lead_1",
                    session="s-lead",
                    authority=auth,
                )
            )
        assert bad_req_exc.value.reason == "not_holder"

        # 6. Now TeamLead handles the primary task.handback -> records WorkerHandbackRecord and
        #    redispatches task.request with body.reassignment to UA1_POOL_WORK!
        env["js"].published.clear()
        status = await lead_bridge.handle_control_delivery(lead_hb_delivery)
        assert status is ReplayStatus.NEW

        hb_repo = WorkerHandbackRepository(storage_settings)
        assert hb_repo.status(expected_hb_id, TEAM) == HANDBACK_STATUS_REDISPATCHED
        stored = hb_repo.list_for_task(TEAM, "sub_hb1")
        assert len(stored) == 1
        assert isinstance(stored[0], WorkerHandbackRecord)
        assert stored[0].worker_agent_id == "worker_1"
        assert stored[0].evidence.cause == WIND_DOWN_LEASE_LOST

        redispatched = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(redispatched) == 2
        assert redispatched[0][0].endswith(".work.team")
        assert redispatched[0][1]["kind"] == "task.request"
        reassignment = redispatched[0][1]["body"]["reassignment"]
        assert reassignment["handback_id"] == expected_hb_id
        assert reassignment["prior_holder"] == "worker_1"
        assert reassignment["prior_disposition"] == "interrupted"
        assert reassignment["interruption_count"] == 1
        assert reassignment["actions"][0]["action_id"] == "act_hb1"

        # 7. Deliver redispatched task.request copy to team_services -> STATE_QUEUED;
        #    decode pool primary on worker_2 -> carries TaskRedispatchNoticeV1!
        ts_req_delivery = _delivery_from_raw(
            env,
            redispatched[0][0],
            redispatched[0][2],
            receiver=ts_receiver,
            scope=f"team_services:{TEAM}",
            now=clock.now,
        )
        await env["work_inbox"].handle_delivery(ts_req_delivery)
        row_requeued = env["custody_repo"].get(TEAM, "sub_hb1")
        assert row_requeued is not None and row_requeued.state == STATE_QUEUED

        pool_receiver = Receiver(INSTALLATION, TEAM, "pool", "Researcher", env["w2_id"].runtime, agent_role="worker")
        verified_pool = verify_frame(
            redispatched[1][2],
            arrived_on=redispatched[1][0],
            receiver=pool_receiver,
            trust=env["store"],
            now=clock.now,
            replay=lambda _k: None,
            stored_at=clock.now,
        )
        decoded_pool = decode_task_request_envelope(verified_pool, receiver_agent_id="worker_2", from_pool=True)
        assert decoded_pool.reassignment_notice is not None
        assert decoded_pool.reassignment_notice.handback_id == expected_hb_id
        assert decoded_pool.reassignment_notice.prior_worker_agent_id == "worker_1"
        assert decoded_pool.reassignment_notice.interruption_count == 1

    asyncio.run(_run())


def test_contract_drain_other_contract_handback_never_escalates_and_scheduled_skip_window(
    tmp_path: Path,
) -> None:
    """A3: WIND_DOWN_OTHER_CONTRACT round-trips via task.handback without incrementing lost-lease streak;
    scheduled runs defer before C02 seed commits and honor skip-window/superseded rules."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    store = ScheduleStore(storage_settings=storage_settings)
    with store.worker_records._connect() as conn:
        ensure_occurrence_schema(conn)
        conn.commit()

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")

        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead.schedule_workers = {}
        lead._schedule_store = store
        lead.named_agent_type_queue_map = {"Researcher": f"{TEAM}_Researcher"}
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead,
            lead_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            emit_claim_on_admit=False,
            clock=lambda: clock.now,
        )
        lead._protocol1_work_bridge = lead_bridge

        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker.named_agent_type = "Researcher"
        worker.known_agents = SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        )
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_bridge = build_agent_protocol1_work_bridge(
            worker,
            worker_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker._protocol1_work_bridge = worker_bridge

        # Seed the schedule row + scheduled occurrence for task_sched_1, plus a newer occurrence so ran_again_since() is True!
        from custom_messages.contracts.schedule_v1 import ScheduledMessage

        store.add(
            ScheduledMessage(
                schedule_id="sched_daily",
                payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Run daily digest"),
                payload_meta=MessageMeta(
                    gateway_context=GatewayContext(
                        canonical_user_id="person_alice",
                        scheduled_job_id="sched_daily",
                    ),
                    to_named_agent_type="Researcher",
                ),
                interval_ms=3_600_000,
                repeat_count=None,
                next_fire_at=(NOW + timedelta(hours=1)).isoformat(),
                claim_team_id=TEAM,
                claim_named_agent_type="Researcher",
            )
        )
        with store.worker_records._connect() as conn:
            for occ in (
                ScheduleOccurrenceV1(
                    occurrence_id="occ_1",
                    schedule_id="sched_daily",
                    team_id=TEAM,
                    named_agent_type="Researcher",
                    agent_id="worker_1",
                    task_id="task_sched_1",
                    owner_canonical_user_id="person_alice",
                    execution_digest="a" * 64,
                    claim_token="clm_occ_1",
                    state="admitted",
                    due_at=(NOW - timedelta(hours=1)).isoformat(),
                    admitted_at_utc=NOW - timedelta(hours=1),
                ),
                ScheduleOccurrenceV1(
                    occurrence_id="occ_2",
                    schedule_id="sched_daily",
                    team_id=TEAM,
                    named_agent_type="Researcher",
                    agent_id="worker_2",
                    task_id="task_sched_2",
                    owner_canonical_user_id="person_alice",
                    execution_digest="a" * 64,
                    claim_token="clm_occ_2",
                    state="admitted",
                    due_at=NOW.isoformat(),
                    admitted_at_utc=NOW,
                ),
            ):
                state_col, due_col, admitted_col, finished_col = occurrence_index_columns(occ)
                conn.execute(
                    "INSERT INTO schedule_occurrences("
                    "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
                    "state,due_at,admitted_at,finished_at,payload_json"
                    ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        occ.occurrence_id,
                        occ.schedule_id,
                        occ.task_id,
                        occ.team_id,
                        occ.owner_canonical_user_id,
                        occ.agent_id,
                        state_col,
                        due_col,
                        admitted_col,
                        finished_col,
                        occ.model_dump_json(),
                    ),
                )
            conn.commit()

        # Worker sends contract-drain handback for scheduled run (no prior team_services row -> C02 seed!).
        sched_task = Task(
            task_id="task_sched_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Run daily digest",
        )
        sched_hdr = MessageHeader(from_agent_id="lead_1", response_routing_key="lead_1")
        sched_meta = MessageMeta(
            gateway_context=GatewayContext(scheduled_job_id="sched_daily"),
            to_named_agent_type="Researcher",
        )
        worker.task_manager.add_task(
            "task_sched_1",
            custody_token=None,
            awaiting_custody=False,
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )
        handed = _handed_back(
            sched_task,
            sched_hdr,
            sched_meta,
            disposition=HANDBACK_INTERRUPTED,
            prior_state=ProgressState.IN_PROGRESS.value,
        )
        drain_state = LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id="launch_drain_1",
                cause=WIND_DOWN_OTHER_CONTRACT,
                reason="Process runs another message contract.",
                lease_lost_at_utc=clock.now,
            ),
            deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
        env["js"].published.clear()
        assert await _publish_handback(worker, drain_state, handed) is True
        frames = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(frames) == 2
        assert frames[0][0].endswith(".work.team")
        assert ".work.control.lead_1." in frames[1][0] or frames[1][0].endswith(".work.control.lead_1")

        # Before team_services commits C02 seed, TeamLead defers (never dead-letters task_unknown!).
        lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime, agent_role="lead")
        lead_deliv = _delivery_from_raw(
            env, frames[1][0], frames[1][2], receiver=lead_receiver, scope=f"agent:{TEAM}:lead_1", now=clock.now
        )
        decoded_hb = decode_task_handback(lead_deliv.verified)
        assert decoded_hb.sender_agent_type == "Researcher"
        with pytest.raises(DeferDelivery):
            await lead_bridge.handle_control_delivery(lead_deliv)

        # Wire schedule_store into team_services so C02 seeds STATE_HANDED_BACK on work.team!
        env["custody_svc"]._schedule_store = store
        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        ts_deliv = _delivery_from_raw(
            env, frames[0][0], frames[0][2], receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now
        )
        await env["work_inbox"].handle_delivery(ts_deliv)
        seeded = env["custody_repo"].get(TEAM, "task_sched_1")
        assert seeded is not None and seeded.state == STATE_HANDED_BACK

        # Now TeamLead processes it -> records WIND_DOWN_OTHER_CONTRACT cause, settles as SUPERSEDED
        # (because occ_2 already ran!) without escalating or redispatching, and closes custody via task.stop (C22).
        env["js"].published.clear()
        assert await lead_bridge.handle_control_delivery(lead_deliv) is ReplayStatus.NEW
        hb_repo = WorkerHandbackRepository(storage_settings)
        hb_id = handback_identity(worker_agent_id="worker_1", launch_id="launch_drain_1", task_id="task_sched_1")
        assert hb_repo.status(hb_id, TEAM) == HANDBACK_STATUS_SUPERSEDED
        stored = hb_repo.list_for_task(TEAM, "task_sched_1")
        assert len(stored) == 1
        assert stored[0].evidence.cause == WIND_DOWN_OTHER_CONTRACT
        assert len(env["js"].published) == 1
        stop_subj, stop_raw, _ = env["js"].published[0]
        assert stop_subj.endswith(".work.team")
        stop_frame = json.loads(stop_raw.decode("utf-8"))
        assert stop_frame["kind"] == "task.stop"
        assert stop_frame["body"]["task_id"] == "task_sched_1"
        stop_deliv = _delivery_from_raw(
            env, stop_subj, stop_raw, receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now
        )
        await env["work_inbox"].handle_delivery(stop_deliv)
        closed = env["custody_repo"].get(TEAM, "task_sched_1")
        assert closed is not None and closed.state == "withdrawn"

    asyncio.run(_run())


def test_decision_105_settled_handback_over_32_char_agent_id_loads_and_migrates_idempotently(
    tmp_path: Path,
) -> None:
    """Decision 105: settled 0.9 handback rows with worker_agent_id > 32 chars load and migrate cleanly."""

    db_path = tmp_path / "handbacks_d105.db"
    from storage.config import resolve_storage_settings

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = WorkerHandbackRepository(settings)

    long_agent_id = "agent_legacy_worker_with_pre_protocol1_identifier_exceeding_32_chars_001"
    assert len(long_agent_id) > 32
    legacy_payload = {
        "schema_version": 1,
        "message_class": "WorkerTaskHandbackV1",
        "handback_id": "hb_legacy_d105",
        "team_id": TEAM,
        "worker_agent_id": long_agent_id,
        "worker_named_agent_type": "Researcher",
        "evidence": {
            "launch_id": "launch_legacy_1",
            "lease_lost_at_utc": NOW.isoformat(),
            "reason": "stale_launch_lease",
            "recent_scheduler_errors": [],
            "cause": WIND_DOWN_LEASE_LOST,
        },
        "handed_back": {
            "task_id": "task_legacy_d105",
            "disposition": HANDBACK_NOT_STARTED,
            "prior_state": "accepted",
            "task": {
                "message_class": "Task",
                "task_id": "task_legacy_d105",
                "task_type": "request",
                "problem_statement": "Legacy task",
            },
            "header": {"from_agent_id": "lead_1"},
            "meta": {},
            "schedule_id": None,
            "dispatched_actions": [],
        },
    }
    now_iso = NOW.isoformat()
    with sqlite3.connect(str(db_path)) as conn:
        conn.execute(
            "INSERT INTO worker_task_handbacks(handback_id,team_id,task_id,worker_agent_id,"
            "disposition,status,received_at,updated_at,payload_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                "hb_legacy_d105",
                TEAM,
                "task_legacy_d105",
                long_agent_id,
                HANDBACK_NOT_STARTED,
                HANDBACK_STATUS_REDISPATCHED,
                now_iso,
                now_iso,
                json.dumps(legacy_payload),
            ),
        )
        conn.commit()

    # 1. Pre-migration legacy row with message_class='WorkerTaskHandbackV1' is rejected by
    # decode_worker_handback_record before Stage-4 upgrade (C23), while repo readers skip
    # unreadable historical rows defensively with a warning rather than poisoning maintenance (F6/DI-4).
    from pydantic import ValidationError
    from storage.worker_handback_repository import decode_worker_handback_record

    with pytest.raises(ValidationError):
        decode_worker_handback_record(json.dumps(legacy_payload))
    assert repo.list_for_task(TEAM, "task_legacy_d105") == ()

    # 2. gateway_work Stage-4 upgrade converts legacy WorkerTaskHandbackV1 JSON -> WorkerHandbackRecord JSON idempotently.
    ctx_first = _UpgradeContext(
        team_id=TEAM,
        now=NOW,
        delivery_refs=DeliveryRefs(team=TEAM, key=b"k" * 32),
    )
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        _convert_worker_task_handbacks(conn, SQLITE, ctx_first)
        conn.commit()
        migrated_raw = conn.execute(
            "SELECT payload_json FROM worker_task_handbacks WHERE handback_id = 'hb_legacy_d105'"
        ).fetchone()[0]
    assert ctx_first.counts.worker_handbacks_converted == 1
    migrated_doc = json.loads(migrated_raw)
    assert "message_class" not in migrated_doc
    assert migrated_doc["worker_agent_id"] == long_agent_id

    # 3. Second upgrade pass is an idempotent no-op.
    ctx_second = _UpgradeContext(
        team_id=TEAM,
        now=NOW,
        delivery_refs=DeliveryRefs(team=TEAM, key=b"k" * 32),
    )
    with sqlite3.connect(str(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        _convert_worker_task_handbacks(conn, SQLITE, ctx_second)
        conn.commit()
    assert ctx_second.counts.worker_handbacks_converted == 0

    # 4. Repository still loads the migrated >32-char settled record cleanly.
    loaded_after = repo.list_for_task(TEAM, "task_legacy_d105")
    assert len(loaded_after) == 1
    assert loaded_after[0].worker_agent_id == long_agent_id


@pytest.mark.parametrize(
    ("disposition", "prior_state"),
    [
        (HANDBACK_INTERRUPTED, ProgressState.IN_PROGRESS.value),
        (HANDBACK_NOT_STARTED, ProgressState.ACCEPTED.value),
    ],
)
def test_c21_locally_started_scheduled_worker_run_handback_signs_and_confirms_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    disposition: str,
    prior_state: str,
) -> None:
    """C21 (Choice A): Realistic locally-started scheduled worker run (NO custody_token on TaskInfo,
    NO prior team_services row) hands back -> C02 seeds STATE_HANDED_BACK -> TeamLead asks
    svc.scheduler run_context.sign(claim_purpose='lead_handback_redispatch') -> publishes signed
    task.request -> team_services requeues -> worker_2 claims -> custody.confirmed carries the
    person's signed authority token."""

    import logging
    from access_control.authority_verifier import AuthorityTokenVerifier
    from access_control.people_directory import PersonNow, PersonStanding
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from team_services.scheduler import SchedulerOperations

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / f"c21_{disposition}", clock)
    storage_settings = env["custody_repo"].settings
    store = env["schedule_store"]
    people = env["people"]
    person_ref = env["alice_ref"]

    verifier = AuthorityTokenVerifier(
        trust=env["store"],
        people=people.store,
        clock=lambda: clock.now,
    )

    # Seed a real user schedule row + unfinished occurrence admitted locally by worker_1.
    sched_id_str = "sched_c21_daily"
    task_id = f"task_sched_c21_{disposition}"
    store.add(
        ScheduledMessage(
            schedule_id=sched_id_str,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Run Alice digest"),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id="usr_alice",
                    scheduled_job_id=sched_id_str,
                ),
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
        occurrence_id=f"occ_{disposition}",
        schedule_id=sched_id_str,
        team_id=TEAM,
        named_agent_type="Researcher",
        agent_id="worker_1",
        task_id=task_id,
        owner_canonical_user_id="usr_alice",
        execution_digest="b" * 64,
        claim_token="clm_c21_1",
        state="admitted",
        due_at=(NOW - timedelta(minutes=10)).isoformat(),
        admitted_at_utc=NOW - timedelta(minutes=10),
    )
    with store.worker_records._connect() as conn:
        state_col, due_col, admitted_col, finished_col = occurrence_index_columns(occ)
        conn.execute(
            "INSERT INTO schedule_occurrences("
            "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
            "state,due_at,admitted_at,finished_at,payload_json"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                occ.occurrence_id,
                occ.schedule_id,
                occ.task_id,
                occ.team_id,
                occ.owner_canonical_user_id,
                occ.agent_id,
                state_col,
                due_col,
                admitted_col,
                finished_col,
                occ.model_dump_json(),
            ),
        )
        conn.commit()

    scheduler_ops = SchedulerOperations(
        store,
        people,
        TEAM,
        identity_fn=lambda: env["ts_id"],
        verifier_fn=lambda: verifier,
        heartbeat_store_fn=lambda: None,  # type: ignore[arg-type,return-value]
        clock=lambda: clock.now,
        logger=logging.getLogger("test.c21.scheduler"),
        custody_repository=env["custody_repo"],
    )

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead-1"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )

        lead_identity = env["lead_id"].with_session("lead_1", "s-lead-1")
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")

        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead.schedule_workers = {}
        lead._schedule_store = store
        lead.named_agent_type_queue_map = {"Researcher": f"{TEAM}_Researcher"}
        lead._context_verifier = verifier
        lead._people_directory = SimpleNamespace(
            person=lambda pid: (
                PersonNow(
                    person_id="usr_alice",
                    standing=PersonStanding.ACTIVE,
                    roles=frozenset(),
                    display_name="Alice",
                )
                if pid == "usr_alice"
                else None
            )
        )
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead,
            lead_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            emit_claim_on_admit=False,
            clock=lambda: clock.now,
        )
        lead._protocol1_work_bridge = lead_bridge

        sign_calls: list[dict[str, Any]] = []

        async def _real_ask_scheduler(
            _agent: Any, kind: str, body: dict[str, Any], *, timeout: float = 20.0
        ) -> dict[str, Any]:
            assert kind == "run_context.sign"
            sign_calls.append(dict(body))
            from tests.team_services_support import make_test_verified_frame

            verified_req = make_test_verified_frame(
                kind,
                body,
                frame=SimpleNamespace(kind=kind, issuer=SimpleNamespace(agent="lead_1")),
                certificate=SimpleNamespace(roles=frozenset({"lead_host"})),
                session=SimpleNamespace(agent_role="lead"),
                strict=False,
            )
            return scheduler_ops.answer(verified_req)

        monkeypatch.setattr("custom_agents.scheduled_run_contexts.ask_scheduler", _real_ask_scheduler)
        monkeypatch.setattr("custom_agents.scheduled_run_contexts.context_verifier", lambda _a: verifier)
        monkeypatch.setattr(
            "custom_agents.task_context_runtime.people_directory",
            lambda _a: lead._people_directory,
        )

        worker_1 = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_1.named_agent_type = "Researcher"
        worker_1.known_agents = SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        )
        worker_1_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_1_bridge = build_agent_protocol1_work_bridge(
            worker_1,
            worker_1_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: None,
            clock=lambda: clock.now,
        )
        worker_1._protocol1_work_bridge = worker_1_bridge

        # Realistic scheduler-admitted task on worker_1: custody_token=None, NO team_services row!
        sched_task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Run Alice digest",
        )
        sched_hdr = MessageHeader(from_agent_id="scheduler", response_routing_key="lead_1")
        sched_meta = MessageMeta(
            gateway_context=GatewayContext(
                canonical_user_id="usr_alice",
                scheduled_job_id=sched_id_str,
            ),
            to_named_agent_type="Researcher",
        )
        worker_1.task_manager.add_task(
            task_id,
            custody_token=None,
            awaiting_custody=False,
            from_agent_id="scheduler",
            response_routing_key="lead_1",
        )
        assert env["custody_repo"].get(TEAM, task_id) is None

        handed = _handed_back(
            sched_task,
            sched_hdr,
            sched_meta,
            disposition=disposition,
            prior_state=prior_state,
        )
        wind_down = LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id=f"launch_c21_{disposition}",
                cause=WIND_DOWN_LEASE_LOST,
                reason="stale_launch_lease",
                lease_lost_at_utc=clock.now,
            ),
            deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
        )

        # 1. Worker publishes task.handback (custody_token=1 for interrupted, omitted for not_started).
        env["js"].published.clear()
        assert await _publish_handback(worker_1, wind_down, handed) is True
        hb_frames = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(hb_frames) == 2
        assert hb_frames[0][0].endswith(".work.team")
        if disposition == HANDBACK_INTERRUPTED:
            assert hb_frames[0][1]["body"]["custody_token"] == 1
            assert hb_frames[1][1]["body"]["custody_token"] == 1
        else:
            assert "custody_token" not in hb_frames[0][1]["body"]
            assert "custody_token" not in hb_frames[1][1]["body"]

        # 2. team_services processes work.team copy -> C02 seeds STATE_HANDED_BACK.
        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        ts_hb_deliv = _delivery_from_raw(
            env, hb_frames[0][0], hb_frames[0][2], receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now
        )
        await env["work_inbox"].handle_delivery(ts_hb_deliv)
        seeded = env["custody_repo"].get(TEAM, task_id)
        assert seeded is not None and seeded.state == STATE_HANDED_BACK
        assert seeded.prior_holder_agent_id == "worker_1"
        assert seeded.schedule_id == sched_id_str

        # 3. TeamLead processes control handback -> signs via svc.scheduler -> publishes task.request!
        lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime, agent_role="lead")
        lead_hb_deliv = _delivery_from_raw(
            env, hb_frames[1][0], hb_frames[1][2], receiver=lead_receiver, scope=f"agent:{TEAM}:lead_1", now=clock.now
        )
        env["js"].published.clear()
        assert await lead_bridge.handle_control_delivery(lead_hb_deliv) is ReplayStatus.NEW
        assert len(sign_calls) == 1
        assert sign_calls[0]["claim_purpose"] == "lead_handback_redispatch"
        assert sign_calls[0]["root_task_id"] == task_id
        assert sign_calls[0]["schedule_id"] == sched_id_str
        assert "claim_token" not in sign_calls[0]

        redispatch_frames = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(redispatch_frames) == 2
        team_req_subj, team_req_doc, team_req_raw = redispatch_frames[0]
        pool_req_subj, pool_req_doc, _ = redispatch_frames[1]
        assert team_req_subj.endswith(".work.team")
        assert ".work.pool.Researcher" in pool_req_subj
        assert team_req_doc["kind"] == "task.request"
        assert team_req_doc["authority"]["bound_to"]["id"] == task_id
        assert team_req_doc["authority"]["person"] == person_ref
        assert team_req_doc["body"]["reassignment"]["prior_holder"] == "worker_1"
        assert "authority" not in pool_req_doc

        # 4. team_services validates work.team redispatch copy -> transitions STATE_HANDED_BACK -> STATE_QUEUED.
        ts_req_deliv = _delivery_from_raw(
            env, team_req_subj, team_req_raw, receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now
        )
        await env["work_inbox"].handle_delivery(ts_req_deliv)
        queued = env["custody_repo"].get(TEAM, task_id)
        assert queued is not None and queued.state == STATE_QUEUED
        assert queued.authority_token_json is not None

        # 5. worker_2 claims task -> team_services emits custody.confirmed carrying Alice's signed token!
        claim_deliv = env["verify_to_team_work"](
            env["w2_id"],
            kind="task.claimed",
            body={
                "task_id": task_id,
                "claim_id": f"clm_w2_{disposition}",
                "recovered": False,
            },
            agent="worker_2",
            session="s-w2",
        )
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(claim_deliv)
        await env["outbox"].drain_once()

        confirmed_frames = [
            json.loads(d.decode("utf-8"))
            for s, d, _h in env["js"].published
            if ".work.control.worker_2" in s
        ]
        assert len(confirmed_frames) == 1
        conf = confirmed_frames[0]
        assert conf["kind"] == "custody.confirmed"
        assert conf["body"]["task_id"] == task_id
        assert conf["body"]["custody_token"] == 2
        assert conf["authority"]["bound_to"]["id"] == task_id
        assert conf["authority"]["person"] == person_ref
        verified_tok = verifier.verify_root_task(
            AuthorityTokenRecord.model_validate(conf["authority"]),
            team_id=TEAM,
            require_issuer="scheduler",
        )
        assert verified_tok.person_id == "usr_alice"
        assert verified_tok.schedule_id == sched_id_str

    asyncio.run(_run())


def test_c21_lead_handback_redispatch_refusals_and_unsigned_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C21 negative paths:
    1. SchedulerOperations refuses lead_handback_redispatch for non-lead, non-handed-back,
       mismatched schedule/prior_holder, or finished occurrence.
    2. Lead signing failure leaves handback 'received', logs a WARNING naming the cause, and NEVER
       publishes an unsigned task.request.
    3. Missing schedule row refuses reconstruction (no placeholder!), saves closed_unreconstructable,
       and closes custody via task.stop on work.team."""

    import logging
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from storage.worker_handback_repository import (
        HANDBACK_STATUS_CLOSED_UNRECONSTRUCTABLE,
        HANDBACK_STATUS_RECEIVED,
    )
    from team_services.scheduler import SchedulerOperations

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c21_neg", clock)
    storage_settings = env["custody_repo"].settings
    store = env["schedule_store"]
    people = env["people"]
    store.add(
        ScheduledMessage(
            schedule_id="sched_neg",
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Run digest"),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(canonical_user_id="usr_alice", scheduled_job_id="sched_neg"),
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
        occurrence_id="occ_neg_1",
        schedule_id="sched_neg",
        team_id=TEAM,
        named_agent_type="Researcher",
        agent_id="worker_1",
        task_id="task_neg_1",
        owner_canonical_user_id="usr_alice",
        execution_digest="c" * 64,
        claim_token="clm_neg",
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

    scheduler_ops = SchedulerOperations(
        store, people, TEAM,
        identity_fn=lambda: env["ts_id"], verifier_fn=lambda: None,
        heartbeat_store_fn=lambda: None,  # type: ignore[arg-type,return-value]
        clock=lambda: clock.now, logger=logging.getLogger("test.c21.neg"),
        custody_repository=env["custody_repo"],
    )

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead-1"
        )

        def _req(body: dict[str, Any], *, roles: frozenset[str] = frozenset({"lead_host"}), role: str = "lead") -> Any:
            from tests.team_services_support import make_test_verified_frame

            return make_test_verified_frame(
                "run_context.sign",
                body,
                frame=SimpleNamespace(kind="run_context.sign", issuer=SimpleNamespace(agent="lead_1")),
                certificate=SimpleNamespace(roles=roles),
                session=SimpleNamespace(agent_role=role),
                strict=False,
            )

        base_body = {
            "request_id": "rc_neg_1",
            "schedule_id": "sched_neg",
            "scheduled_job_id": "sched_neg",
            "conversation_id": "conv_neg",
            "claim_purpose": "lead_handback_redispatch",
            "root_task_id": "task_neg_1",
        }
        assert scheduler_ops.answer(_req(base_body, roles=frozenset({"worker_host"}), role="worker"))["outcome"] == "claim_not_held"
        assert scheduler_ops.answer(_req(base_body))["outcome"] == "claim_not_held"

        from storage.team_custody_repository import ScheduleOccurrenceHandbackSeed

        def _seed_hb(task_id: str, schedule_id: str, sender: str, hb_id: str) -> None:
            env["custody_repo"].record_task_handback_copy(
                team_id=TEAM,
                task_id=task_id,
                sender_agent_id=sender,
                sender_agent_type="Researcher",
                sender_roles=frozenset({"worker_host"}),
                sender_agent_types=frozenset({"Researcher"}),
                sender_session_role="worker",
                disposition="interrupted",
                handback_custody_token=1,
                handback_id=hb_id,
                now=clock.now,
                schedule_occurrence_seed=ScheduleOccurrenceHandbackSeed(
                    schedule_id=schedule_id,
                    origin="schedule_run",
                    target_id="Researcher",
                    person_ref=env["alice_ref"],
                    created_at=clock.now - timedelta(minutes=5),
                ),
            )

        _seed_hb("task_neg_1", "sched_neg", "worker_other", "hb_neg_wrong")
        assert scheduler_ops.answer(_req(base_body))["outcome"] == "claim_not_held"

        with env["custody_repo"]._connect() as conn:
            conn.execute(
                "UPDATE team_services_task_custody SET prior_holder_agent_id = 'worker_1' WHERE task_id = 'task_neg_1'"
            )
            conn.commit()
        store.worker_records.supersede_run("task_neg_1", TEAM, reason="done")
        assert scheduler_ops.answer(_req(base_body))["outcome"] == "claim_not_held"

        # 2. Lead signing failure raises, logs WARNING, leaves handback 'received', publishes nothing.
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead-1")
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead.schedule_workers = {}
        lead._schedule_store = store
        lead.named_agent_type_queue_map = {"Researcher": f"{TEAM}_Researcher"}
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead, lead_host, inbox_ready=lambda: True, on_admitted=lambda: None, emit_claim_on_admit=False, clock=lambda: clock.now,
        )
        lead._protocol1_work_bridge = lead_bridge

        occ2 = ScheduleOccurrenceV1(
            occurrence_id="occ_neg_2",
            schedule_id="sched_neg",
            team_id=TEAM,
            named_agent_type="Researcher",
            agent_id="worker_1",
            task_id="task_neg_sign_fail",
            owner_canonical_user_id="usr_alice",
            execution_digest="d" * 64,
            claim_token="clm_neg_2",
            state="admitted",
            due_at=(NOW - timedelta(minutes=5)).isoformat(),
            admitted_at_utc=NOW - timedelta(minutes=5),
        )
        with store.worker_records._connect() as conn:
            s_col, d_col, a_col, f_col = occurrence_index_columns(occ2)
            conn.execute(
                "INSERT INTO schedule_occurrences("
                "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
                "state,due_at,admitted_at,finished_at,payload_json"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    occ2.occurrence_id, occ2.schedule_id, occ2.task_id, occ2.team_id,
                    occ2.owner_canonical_user_id, occ2.agent_id, s_col, d_col, a_col, f_col,
                    occ2.model_dump_json(),
                ),
            )
            conn.commit()
        _seed_hb("task_neg_sign_fail", "sched_neg", "worker_1", "hb_neg_sign_fail")

        async def _fail_sign(*_a: Any, **_kw: Any) -> tuple[bool, str]:
            return False, "no_answer"

        monkeypatch.setattr(
            "custom_agents.scheduled_run_contexts.sign_handback_redispatch_for_protocol1",
            _fail_sign,
        )
        monkeypatch.setattr("custom_agents.task_context_runtime.run_owner", lambda *_a, **_kw: None)

        from custom_agents.protocol1_delegation import DecodedTaskHandback
        from custom_agents.worker_handback_runtime import handle_protocol1_task_handback

        env["js"].published.clear()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            saved_fail = await handle_protocol1_task_handback(
                lead,
                decoded=DecodedTaskHandback(
                    handback_id="hb_neg_sign_fail",
                    task_id="task_neg_sign_fail",
                    custody_token=1,
                    disposition="interrupted",
                    reason=encode_handback_wire_reason(WIND_DOWN_LEASE_LOST, "stale_launch_lease"),
                    launch_id="launch_neg_1",
                    interrupted_at=clock.now,
                    scheduler_errors=(),
                    actions=(),
                    sender_agent_id="worker_1",
                    sender_runtime_id=env["w1_id"].runtime,
                    sender_agent_type="Researcher",
                ),
            )
        assert saved_fail is True
        assert not env["js"].published
        assert "worker_handback_scheduled_authority_failed" in caplog.text
        assert "reason=no_answer" in caplog.text
        hb_repo = WorkerHandbackRepository(storage_settings)
        assert hb_repo.status("hb_neg_sign_fail", TEAM) == HANDBACK_STATUS_RECEIVED

        # 3. Missing schedule row refuses reconstruction (no placeholder), closes handback + sends task.stop.
        occ3 = ScheduleOccurrenceV1(
            occurrence_id="occ_missing_sched",
            schedule_id="sched_deleted_row",
            team_id=TEAM,
            named_agent_type="Researcher",
            agent_id="worker_1",
            task_id="task_missing_sched",
            owner_canonical_user_id="usr_alice",
            execution_digest="e" * 64,
            claim_token="clm_neg_3",
            state="admitted",
            due_at=(NOW - timedelta(minutes=5)).isoformat(),
            admitted_at_utc=NOW - timedelta(minutes=5),
        )
        with store.worker_records._connect() as conn:
            s_col, d_col, a_col, f_col = occurrence_index_columns(occ3)
            conn.execute(
                "INSERT INTO schedule_occurrences("
                "occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
                "state,due_at,admitted_at,finished_at,payload_json"
                ") VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    occ3.occurrence_id, occ3.schedule_id, occ3.task_id, occ3.team_id,
                    occ3.owner_canonical_user_id, occ3.agent_id, s_col, d_col, a_col, f_col,
                    occ3.model_dump_json(),
                ),
            )
            conn.commit()
        _seed_hb("task_missing_sched", "sched_deleted_row", "worker_1", "hb_missing_sched")
        env["js"].published.clear()
        saved = await handle_protocol1_task_handback(
            lead,
            decoded=DecodedTaskHandback(
                handback_id="hb_missing_sched",
                task_id="task_missing_sched",
                custody_token=1,
                disposition="interrupted",
                reason=encode_handback_wire_reason(WIND_DOWN_LEASE_LOST, "stale_launch_lease"),
                launch_id="launch_neg_2",
                interrupted_at=clock.now,
                scheduler_errors=(),
                actions=(),
                sender_agent_id="worker_1",
                sender_runtime_id=env["w1_id"].runtime,
                sender_agent_type="Researcher",
            ),
        )
        assert saved is False
        assert hb_repo.status("hb_missing_sched", TEAM) == HANDBACK_STATUS_CLOSED_UNRECONSTRUCTABLE
        assert len(env["js"].published) == 1
        stop_subj, stop_raw, _ = env["js"].published[0]
        assert stop_subj.endswith(".work.team")
        stop_frame = json.loads(stop_raw.decode("utf-8"))
        assert stop_frame["kind"] == "task.stop"
        assert stop_frame["body"]["task_id"] == "task_missing_sched"

    asyncio.run(_run())


def test_c22_and_c24_missing_target_retries_and_wire_reasons_distinguished(tmp_path: Path) -> None:
    """C22(2) + C24(4):
    - Missing requester AND missing lead keeps retrying until deadline and publishes nothing.
    - parse_handback_wire_reason distinguishes lease_lost, other_contract, confirmation_timeout, and unknown."""

    assert parse_handback_wire_reason(encode_handback_wire_reason(WIND_DOWN_LEASE_LOST, "stale")) == (
        WIND_DOWN_LEASE_LOST,
        "stale",
    )
    assert parse_handback_wire_reason(encode_handback_wire_reason(WIND_DOWN_OTHER_CONTRACT, "drain")) == (
        WIND_DOWN_OTHER_CONTRACT,
        "drain",
    )
    assert parse_handback_wire_reason(
        encode_handback_wire_reason(WIND_DOWN_CONFIRMATION_TIMEOUT, "timed_out")
    ) == (WIND_DOWN_CONFIRMATION_TIMEOUT, "timed_out")
    assert parse_handback_wire_reason("custody_confirmation_timeout:exceeded") == (
        WIND_DOWN_CONFIRMATION_TIMEOUT,
        "exceeded",
    )
    assert parse_handback_wire_reason("unexpected_custom_reason") == (
        WIND_DOWN_UNKNOWN,
        "unexpected_custom_reason",
    )

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c22_no_target", clock)

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")
        worker = _make_agent(
            agent_id="worker_1", is_lead=False, storage_settings=env["custody_repo"].settings
        )
        worker.named_agent_type = "Researcher"
        worker.known_agents = SimpleNamespace(agent_map={})
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker._protocol1_work_bridge = build_agent_protocol1_work_bridge(
            worker, worker_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now,
        )
        worker.task_manager.add_task(
            "task_orphan_target",
            custody_token=1,
            awaiting_custody=False,
            from_agent_id=None,
            response_routing_key=None,
        )
        task = Task(
            task_id="task_orphan_target",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Orphaned work",
        )
        handed = _handed_back(
            task,
            MessageHeader(from_agent_id=None, response_routing_key=None),
            MessageMeta(to_named_agent_type="Researcher"),
            disposition=HANDBACK_NOT_STARTED,
            prior_state=ProgressState.ACCEPTED.value,
        )
        wind_down = LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id="launch_no_target",
                cause=WIND_DOWN_LEASE_LOST,
                reason="stale_launch_lease",
                lease_lost_at_utc=clock.now,
            ),
            deadline=datetime.now(timezone.utc) - timedelta(seconds=1),
        )
        env["js"].published.clear()
        assert await _publish_handback(worker, wind_down, handed) is False
        assert env["js"].published == []

    asyncio.run(_run())


def test_c25_subtask_delegated_inside_scheduled_run_hands_back_and_confirms_on_second_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C25 (Probe A end-to-end): A subtask delegated inside a scheduled run carries its parent's
    schedule_id and root-bound authority token. When worker_1 hands it back, TeamLead must NOT ask
    svc.scheduler to re-sign it with root_task_id=subtask_id; it keeps the root-bound token,
    redispatches to the pool, and worker_2's claim receives custody.confirmed from team_services."""

    import logging
    from access_control.authority_verifier import AuthorityTokenVerifier
    from access_control.people_directory import PersonNow, PersonStanding
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from custom_messages.wire.authority_bindings import AuthorityTokenRecord
    from custom_transport.protocol1.authority_tokens import root_task_token
    from storage.team_custody_repository import STATE_QUEUED
    from team_services.scheduler import SchedulerOperations

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c25_subtask", clock)
    storage_settings = env["custody_repo"].settings
    delegated_repo = DelegatedTaskRepository(storage_settings)
    store = env["schedule_store"]
    people = env["people"]
    verifier = AuthorityTokenVerifier(trust=env["store"], people=people.store, clock=lambda: clock.now)
    sched_id = "sched_lead_daily_c25"
    store.add(
        ScheduledMessage(
            schedule_id=sched_id,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Lead daily review"),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(canonical_user_id="usr_alice", scheduled_job_id=sched_id),
            ),
            interval_ms=3_600_000,
            repeat_count=None,
            next_fire_at=(datetime.now(timezone.utc) + timedelta(hours=6)).isoformat(),
        )
    )
    scheduler_ops = SchedulerOperations(
        store,
        people,
        TEAM,
        identity_fn=lambda: env["ts_id"],
        verifier_fn=lambda: verifier,
        heartbeat_store_fn=lambda: None,  # type: ignore[arg-type,return-value]
        clock=lambda: clock.now,
        logger=logging.getLogger("test.c25.scheduler"),
        custody_repository=env["custody_repo"],
    )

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
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")

        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead._delegated_task_repository = delegated_repo
        lead._schedule_store = store
        lead.schedule_workers = {}
        lead._context_verifier = verifier
        lead._people_directory = SimpleNamespace(
            person=lambda pid: (
                PersonNow(person_id="usr_alice", standing=PersonStanding.ACTIVE, roles=frozenset(), display_name="Alice")
                if pid == "usr_alice"
                else None
            )
        )
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead, lead_host, inbox_ready=lambda: True, on_admitted=lambda: None, emit_claim_on_admit=False, clock=lambda: clock.now
        )
        lead._protocol1_work_bridge = lead_bridge

        sign_calls: list[dict[str, Any]] = []

        async def _spy_ask_scheduler(_agent: Any, kind: str, body: dict[str, Any], *, timeout: float = 20.0) -> dict[str, Any]:
            from tests.team_services_support import make_test_verified_frame

            sign_calls.append(dict(body))
            verified_req = make_test_verified_frame(
                kind,
                body,
                frame=SimpleNamespace(kind=kind, issuer=SimpleNamespace(agent="lead_1")),
                certificate=SimpleNamespace(roles=frozenset({"lead_host"})),
                session=SimpleNamespace(agent_role="lead"),
                strict=False,
            )
            return scheduler_ops.answer(verified_req)

        monkeypatch.setattr("custom_agents.scheduled_run_contexts.ask_scheduler", _spy_ask_scheduler)
        monkeypatch.setattr("custom_agents.scheduled_run_contexts.context_verifier", lambda _a: verifier)
        monkeypatch.setattr("custom_agents.task_context_runtime.people_directory", lambda _a: lead._people_directory)

        worker_1 = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker_1.named_agent_type = "Researcher"
        worker_1.known_agents = SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        )
        w1_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker_1._protocol1_work_bridge = build_agent_protocol1_work_bridge(
            worker_1, w1_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        auth = root_task_token(
            env["ts_id"],
            team=TEAM,
            root_task_id="root_c25",
            request_id="schedule_run_c25",
            person_ref=env["alice_ref"],
            schedule_id=sched_id,
            issued=clock.now,
        )
        gw_ctx = GatewayContext(
            task_context=AuthorityTokenRecord.model_validate(auth),
            canonical_user_id="usr_alice",
            scheduled_job_id=sched_id,
        )
        lead.task_manager.add_task("root_c25", gateway_context=gw_ctx)
        sub_info = lead.task_manager.add_task(
            "sub_c25",
            parent_task_id="root_c25",
            root_task_id="root_c25",
            gateway_context=gw_ctx.model_copy(deep=True),
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )
        sub_info.meta = sub_info.meta.model_copy(update={"to_named_agent_type": "Researcher"})
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_c25",
            parent_task_id="root_c25",
            root_task_id="root_c25",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=None,
        )
        delegated_repo.record_claim(
            team_id=TEAM, task_id="sub_c25", worker_agent_id="worker_1", worker_agent_name="Researcher-1", claimed_at=NOW
        )

        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c25",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c25",
                        "parent_task_id": "root_c25",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Collect numbers for daily review",
                },
                agent="lead_1",
                session="s-lead",
                authority=auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c25_1", "task_id": "sub_c25", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )

        worker_1.task_manager.add_task(
            "sub_c25",
            parent_task_id="root_c25",
            root_task_id="root_c25",
            custody_token=1,
            awaiting_custody=False,
            gateway_context=gw_ctx.model_copy(deep=True),
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )
        w_info = worker_1.task_manager.get_task_info("sub_c25")
        handed = _handed_back(
            w_info.task, w_info.header, w_info.meta, disposition=HANDBACK_INTERRUPTED, prior_state=ProgressState.IN_PROGRESS.value
        )
        state = LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id="launch_c25", cause=WIND_DOWN_LEASE_LOST, reason="stale_launch_lease", lease_lost_at_utc=clock.now
            ),
            deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
        env["js"].published.clear()
        assert await _publish_handback(worker_1, state, handed) is True
        hb_frames = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(hb_frames) == 2

        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        await env["work_inbox"].handle_delivery(
            _delivery_from_raw(env, hb_frames[0][0], hb_frames[0][2], receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now)
        )
        assert env["custody_repo"].get(TEAM, "sub_c25").state == STATE_HANDED_BACK

        lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime, agent_role="lead")
        env["js"].published.clear()
        await lead_bridge.handle_control_delivery(
            _delivery_from_raw(env, hb_frames[1][0], hb_frames[1][2], receiver=lead_receiver, scope=f"agent:{TEAM}:lead_1", now=clock.now)
        )
        hb_id = handback_identity(worker_agent_id="worker_1", launch_id="launch_c25", task_id="sub_c25")
        assert WorkerHandbackRepository(storage_settings).status(hb_id, TEAM) == HANDBACK_STATUS_REDISPATCHED
        assert sign_calls == []

        redispatched = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        assert len(redispatched) == 2
        assert redispatched[0][0].endswith(".work.team") and redispatched[0][1]["kind"] == "task.request"
        assert redispatched[0][1]["authority"]["bound_to"]["id"] == "root_c25"
        assert redispatched[1][1]["kind"] == "task.request"

        # Feed redispatched task.request copy to team_services -> re-queues subtask cleanly!
        await env["work_inbox"].handle_delivery(
            _delivery_from_raw(env, redispatched[0][0], redispatched[0][2], receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now)
        )
        requeued_row = env["custody_repo"].get(TEAM, "sub_c25")
        assert requeued_row is not None and requeued_row.state == STATE_QUEUED

        # worker_2 claims sub_c25 -> team_services confirms custody (token=2) with the root-bound authority token!
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c25_2", "task_id": "sub_c25", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        claimed_row = env["custody_repo"].get(TEAM, "sub_c25")
        assert claimed_row is not None and claimed_row.state == STATE_CLAIMED and claimed_row.holder_agent_id == "worker_2"
        assert claimed_row.custody_token == 2
        confirmed_frames = [
            json.loads(d.decode("utf-8"))
            for s, d, _h in env["js"].published
            if ".work.control.worker_2" in s
        ]
        assert len(confirmed_frames) == 1
        assert confirmed_frames[0]["kind"] == "custody.confirmed"
        assert confirmed_frames[0]["body"]["custody_token"] == 2
        assert confirmed_frames[0]["authority"]["bound_to"]["id"] == "root_c25"

    asyncio.run(_run())


@pytest.mark.parametrize(
    ("outcome", "is_permanent"),
    [
        ("owner_inactive", True),
        ("not_found", True),
        ("scheduled_job_mismatch", True),
        ("claim_not_held", True),
        ("no_answer", False),
        ("signer_missing", False),
        ("check_failed", False),
    ],
)
def test_c25_permanent_vs_transient_scheduler_refusals_on_top_level_scheduled_handback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    is_permanent: bool,
) -> None:
    """C25: Permanent scheduler refusals settle the handback closed and send task.stop to close custody;
    transient failures leave the handback 'received' for retry and publish nothing."""

    from custom_agents.protocol1_delegation import DecodedTaskHandback
    from custom_agents.worker_handback_runtime import handle_protocol1_task_handback
    from custom_messages.contracts.schedule_v1 import ScheduledMessage
    from storage.team_custody_repository import ScheduleOccurrenceHandbackSeed
    from storage.worker_handback_repository import (
        HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE,
        HANDBACK_STATUS_RECEIVED,
    )

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / f"c25_refusal_{outcome}", clock)
    storage_settings = env["custody_repo"].settings
    store = env["schedule_store"]
    sched_id = f"sched_c25_{outcome}"
    task_id = f"task_c25_{outcome}"
    hb_id = f"hb_c25_{outcome}"

    store.add(
        ScheduledMessage(
            schedule_id=sched_id,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Scheduled work"),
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
        occurrence_id=f"occ_{outcome}",
        schedule_id=sched_id,
        team_id=TEAM,
        named_agent_type="Researcher",
        agent_id="worker_1",
        task_id=task_id,
        owner_canonical_user_id="usr_alice",
        execution_digest="a" * 64,
        claim_token=f"clm_{outcome}",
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

    # Seed team_services custody in STATE_HANDED_BACK (needed for claim_not_held permanent check + task.stop close).
    env["custody_repo"].record_task_handback_copy(
        team_id=TEAM,
        task_id=task_id,
        sender_agent_id="worker_1",
        sender_agent_type="Researcher",
        sender_roles=frozenset({"worker_host"}),
        sender_agent_types=frozenset({"Researcher"}),
        sender_session_role="worker",
        disposition="interrupted",
        handback_custody_token=1,
        handback_id=hb_id,
        now=clock.now,
        schedule_occurrence_seed=ScheduleOccurrenceHandbackSeed(
            schedule_id=sched_id,
            origin="schedule_run",
            target_id="Researcher",
            person_ref=env["alice_ref"],
            created_at=clock.now - timedelta(minutes=5),
        ),
    )

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead.schedule_workers = {}
        lead._schedule_store = store
        lead.named_agent_type_queue_map = {"Researcher": f"{TEAM}_Researcher"}
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead._protocol1_work_bridge = build_agent_protocol1_work_bridge(
            lead, lead_host, inbox_ready=lambda: True, on_admitted=lambda: None, emit_claim_on_admit=False, clock=lambda: clock.now
        )

        async def _refuse(*_a: Any, **_kw: Any) -> tuple[bool, str]:
            return False, outcome

        monkeypatch.setattr("custom_agents.scheduled_run_contexts.sign_handback_redispatch_for_protocol1", _refuse)
        monkeypatch.setattr("custom_agents.task_context_runtime.run_owner", lambda *_a, **_kw: None)

        env["js"].published.clear()
        await handle_protocol1_task_handback(
            lead,
            decoded=DecodedTaskHandback(
                handback_id=hb_id,
                task_id=task_id,
                custody_token=1,
                disposition="interrupted",
                reason=encode_handback_wire_reason(WIND_DOWN_LEASE_LOST, "stale_launch_lease"),
                launch_id=f"launch_{outcome}",
                interrupted_at=clock.now,
                scheduler_errors=(),
                actions=(),
                sender_agent_id="worker_1",
                sender_runtime_id=env["w1_id"].runtime,
                sender_agent_type="Researcher",
            ),
        )
        hb_repo = WorkerHandbackRepository(storage_settings)
        if is_permanent:
            assert hb_repo.status(hb_id, TEAM) == HANDBACK_STATUS_CLOSED_SCHEDULE_INACTIVE
            assert len(env["js"].published) == 1
            stop_subj, stop_raw, _ = env["js"].published[0]
            stop_doc = json.loads(stop_raw.decode("utf-8"))
            assert stop_subj.endswith(".work.team") and stop_doc["kind"] == "task.stop"
            ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
            await env["work_inbox"].handle_delivery(
                _delivery_from_raw(env, stop_subj, stop_raw, receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now)
            )
            closed_row = env["custody_repo"].get(TEAM, task_id)
            assert closed_row is not None and closed_row.is_terminal
        else:
            assert hb_repo.status(hb_id, TEAM) == HANDBACK_STATUS_RECEIVED
            assert env["js"].published == []

    asyncio.run(_run())


def test_c27_closing_handback_never_redispatched_after_failed_custody_close_and_closes_on_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C27(1) (Probe D): An unreconstructable handback is written under 'closing_unreconstructable'
    (NEVER 'received'). If custody-close fails once, the lead's retry pass publishes ZERO task.request
    frames, retries task.stop to close custody, and settles to 'closed_unreconstructable'."""

    from custom_agents import worker_handback_runtime as whr
    from custom_transport.protocol1.authority_tokens import root_task_token
    from storage.worker_handback_repository import (
        HANDBACK_STATUS_CLOSED_UNRECONSTRUCTABLE,
        HANDBACK_STATUS_CLOSING_UNRECONSTRUCTABLE,
    )

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c27_probe_d", clock)
    storage_settings = env["custody_repo"].settings
    delegated_repo = DelegatedTaskRepository(storage_settings)

    async def _run() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        lead_identity = env["lead_id"].with_session("lead_1", "s-lead")
        w1_identity = env["w1_id"].with_session("worker_1", "s-w1")

        lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage_settings)
        lead._delegated_task_repository = delegated_repo
        lead.schedule_workers = {}
        lead._schedule_store = None
        lead_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=lead_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["lead_id"].runtime),
            js=env["js"],
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead, lead_host, inbox_ready=lambda: True, on_admitted=lambda: None, emit_claim_on_admit=False, clock=lambda: clock.now
        )
        lead._protocol1_work_bridge = lead_bridge

        worker = _make_agent(agent_id="worker_1", is_lead=False, storage_settings=storage_settings)
        worker.named_agent_type = "Researcher"
        worker.known_agents = SimpleNamespace(
            agent_map={"lead_1": SimpleNamespace(is_team_lead=True, named_agent_type="TeamArchitect")}
        )
        worker_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w1_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w1_id"].runtime),
            js=env["js"],
        )
        worker._protocol1_work_bridge = build_agent_protocol1_work_bridge(
            worker, worker_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        auth = root_task_token(
            env["gw_id"], team=TEAM, root_task_id="root_d1", request_id="req_d1", person_ref=env["alice_ref"], issued=clock.now
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_d1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_d1",
                        "parent_task_id": "root_d1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Collect numbers",
                },
                agent="lead_1",
                session="s-lead",
                authority=auth,
            )
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_d1", "task_id": "sub_d1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        worker.task_manager.add_task(
            "sub_d1",
            parent_task_id="root_d1",
            root_task_id="root_d1",
            custody_token=1,
            awaiting_custody=False,
            from_agent_id="lead_1",
            response_routing_key="lead_1",
        )
        w_info = worker.task_manager.get_task_info("sub_d1")
        handed = _handed_back(
            w_info.task, w_info.header, w_info.meta, disposition=HANDBACK_INTERRUPTED, prior_state=ProgressState.IN_PROGRESS.value
        )
        state = LeaseLossWindDown(
            evidence=WorkerLeaseLossEvidenceV1(
                launch_id="launch_d1", cause=WIND_DOWN_LEASE_LOST, reason="stale_launch_lease", lease_lost_at_utc=clock.now
            ),
            deadline=datetime.now(timezone.utc) + timedelta(minutes=5),
        )
        env["js"].published.clear()
        assert await _publish_handback(worker, state, handed) is True
        frames = [(s, json.loads(d.decode("utf-8")), d) for s, d, _h in env["js"].published]
        ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        await env["work_inbox"].handle_delivery(
            _delivery_from_raw(env, frames[0][0], frames[0][2], receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now)
        )

        # Fail custody-close once on first delivery.
        real_close = whr._close_handback_custody
        calls = {"n": 0}

        async def _flaky_close(agent: Any, **kw: Any) -> None:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("publish failed")
            await real_close(agent, **kw)

        monkeypatch.setattr(whr, "_close_handback_custody", _flaky_close)
        lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead_1", env["lead_id"].runtime, agent_role="lead")
        env["js"].published.clear()
        with pytest.raises(RuntimeError, match="publish failed"):
            await lead_bridge.handle_control_delivery(
                _delivery_from_raw(env, frames[1][0], frames[1][2], receiver=lead_receiver, scope=f"agent:{TEAM}:lead_1", now=clock.now)
            )

        repo = WorkerHandbackRepository(storage_settings)
        hb_id = handback_identity(worker_agent_id="worker_1", launch_id="launch_d1", task_id="sub_d1")
        assert repo.status(hb_id, TEAM) == HANDBACK_STATUS_CLOSING_UNRECONSTRUCTABLE
        # NEVER appears in list_pending (cannot be redispatched as a task!).
        assert repo.list_pending(TEAM, updated_before=datetime.now(timezone.utc) + timedelta(minutes=1)) == ()
        # Appears in list_pending_close; backdate updated_at so process_pending_handbacks picks it up.
        with repo._connect() as conn:
            conn.execute(
                "UPDATE worker_task_handbacks SET updated_at = ? WHERE handback_id = ?",
                ((datetime.now(timezone.utc) - timedelta(minutes=5)).isoformat(), hb_id),
            )
            conn.commit()

        env["js"].published.clear()
        await whr.process_pending_handbacks(lead)
        published_kinds = [json.loads(d.decode("utf-8"))["kind"] for _s, d, _h in env["js"].published]
        assert published_kinds == ["task.stop"]
        assert repo.status(hb_id, TEAM) == HANDBACK_STATUS_CLOSED_UNRECONSTRUCTABLE

        # Feed task.stop to team_services -> custody closes!
        stop_subj, stop_raw, _ = env["js"].published[0]
        await env["work_inbox"].handle_delivery(
            _delivery_from_raw(env, stop_subj, stop_raw, receiver=ts_receiver, scope=f"team_services:{TEAM}", now=clock.now)
        )
        closed = env["custody_repo"].get(TEAM, "sub_d1")
        assert closed is not None and closed.is_terminal

    asyncio.run(_run())


def test_c27_misrouted_handback_on_worker_refuses_delivery_and_unauthorized_close_logs_warning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C27(2): A misrouted handback delivered to a worker that cannot send task.stop refuses the
    delivery (DeliveryRefused) instead of marking it closed_misrouted, and _close_handback_custody
    logs a WARNING naming task_id and handback_id when the agent may not send task.stop."""

    import logging
    from custom_agents.protocol1_delegation import DecodedTaskHandback
    from custom_agents.worker_handback_runtime import _close_handback_custody, handle_protocol1_task_handback
    from protocol1_durable.durable_receiver import DeliveryRefused

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path / "c27_misrouted", clock)
    storage_settings = env["custody_repo"].settings

    async def _run() -> None:
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        w2_identity = env["w2_id"].with_session("worker_2", "s-w2")
        worker_2 = _make_agent(agent_id="worker_2", is_lead=False, storage_settings=storage_settings)
        worker_2.named_agent_type = "Researcher"
        w2_host = SimpleNamespace(
            team=TEAM,
            host=SimpleNamespace(identity=w2_identity, nc=SimpleNamespace(jetstream=lambda: env["js"]), js=env["js"]),
            profile=SimpleNamespace(runtime=env["w2_id"].runtime),
            js=env["js"],
        )
        worker_2._protocol1_work_bridge = build_agent_protocol1_work_bridge(
            worker_2, w2_host, inbox_ready=lambda: True, on_admitted=lambda: None, clock=lambda: clock.now
        )

        caplog.clear()
        with caplog.at_level(logging.WARNING), pytest.raises(DeliveryRefused):
            await handle_protocol1_task_handback(
                worker_2,
                decoded=DecodedTaskHandback(
                    handback_id="hb_misrouted_w2",
                    task_id="task_misrouted_w2",
                    custody_token=1,
                    disposition="interrupted",
                    reason=encode_handback_wire_reason(WIND_DOWN_LEASE_LOST, "stale_launch_lease"),
                    launch_id="launch_misrouted",
                    interrupted_at=clock.now,
                    scheduler_errors=(),
                    actions=(),
                    sender_agent_id="worker_1",
                    sender_runtime_id=env["w1_id"].runtime,
                    sender_agent_type="Researcher",
                ),
            )
        assert "worker_handback_misrouted_refused" in caplog.text
        assert WorkerHandbackRepository(storage_settings).status("hb_misrouted_w2", TEAM) is None

        # Direct _close_handback_custody on an unauthorized worker logs a WARNING naming task_id + handback_id.
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            await _close_handback_custody(
                worker_2,
                task_id="task_unauth_close",
                handback_id="hb_unauth_close",
                status="closed_cancelled",
            )
        assert "worker_handback_custody_close_not_authorized" in caplog.text
        assert "task_unauth_close" in caplog.text
        assert "hb_unauth_close" in caplog.text

    asyncio.run(_run())
