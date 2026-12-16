"""Unit and storage tests for Step 7b Checkpoint 1:
- Minimal 1.0 contract updates (``task.stop`` copy_to work.team, ``custody.decide`` worker_host + optional authority)
- ``StreamWithdrawalService`` narrowed ``next_by_subj`` scanning & deletion (A1, C07)
- ``TeamCustodyService.handle_task_stop_copy`` (withdrawal + C01 claimed stop_requested + cancelled result)
- Prior-holder ``body.reassignment`` enforcement (A3) & C02 schedule-occurrence handback seeding
- ``CustodyOperations`` (``custody.decide``: windows, host/session liveness, override, target verification,
  expired authority omission, worker_host self-takeover, pool move, and CommandOnce idempotency) (A4, C04).
"""

from __future__ import annotations

from tests.protocol1_custody_support import (
    make_task_request_body,
    call_custody_decide,
)

from tests.protocol1_custody_support import (
    claim_delegated_task,
    make_root_token,
    open_standard_sessions,
    send_team_work,
)

import asyncio
import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import ScheduleOccurrenceV1
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_messages.wire.kinds import KINDS, PROTOCOL
from custom_messages.wire.partitions import agent_partition
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import AuthorityKey, TrustStore, sign_state
from custom_transport.protocol1.authority_tokens import command_token, root_task_token
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from custom_transport.protocol1.live import build_frame
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import (
    EDGE_TERMINAL_VIEW_TTL_SECONDS,
    SCHEDULE_OCCURRENCE_REQUESTER,
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    STATE_QUEUED,
    STATE_WITHDRAWN,
)
from team_services.custody import CLOCK_SKEW_SECONDS, forwarded_stop_id
from team_services.custody_operations import CustodyOperations
from team_services.sessions import session_key
from team_services.stream_withdrawal import StreamWithdrawalService, targets_for_withdrawal
from team_services.team_view import team_view_task_key
from tests.protocol1_custody_support import (
    NOW,
    PARTITIONS,
    FakeStreamNats as _FakeStreamNats,
    WatchableStateRecords as _WatchableStateRecords,
    make_full_trust_env as _make_full_trust_env,
    make_session_doc as _make_session_doc,
)
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock


# ---------------------------------------------------------------------------
# 1. Minimal 1.0 contract updates
# ---------------------------------------------------------------------------


def test_contract_updates_task_stop_copy_and_custody_decide_worker_host(tmp_path: Path) -> None:
    """task.stop carries copy_to=[work.team]; custody.decide accepts worker_host & optional authority."""

    assert KINDS["task.stop"].copies == ("team_services",)
    assert KINDS["task.stop"].addresses["team_services"] == "work.team"
    assert KINDS["custody.decide"].senders == ("lead_host", "worker_host", "gateway")
    assert KINDS["custody.decide"].authority == "optional"

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _setup() -> None:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead-1"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1-1"
        )

    asyncio.run(_setup())

    # lead_host can send task.stop directly to work.team without authority.
    stop_delivery = env["verify_to_team_work"](
        env["lead_id"],
        kind="task.stop",
        body={"task_id": "t_1", "stop_id": "s_1", "reason": "cancelled", "cascade_to_subtasks": True},
        agent="lead_1",
        session="s-lead-1",
    )
    assert stop_delivery.verified.frame.kind == "task.stop"

    # worker_host can send custody.decide without authority.
    decide_frame = env["verify_svc_team_frame"](
        env["w1_id"],
        kind="custody.decide",
        body={
            "request_id": "dec_1",
            "task_id": "t_1",
            "seen_custody_token": 1,
            "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
        },
        agent="worker_1",
        session="s-w1-1",
    )
    assert decide_frame.frame.kind == "custody.decide"

    # Non-gateway presenting a gateway command token on custody.decide is refused by verify_frame.
    cmd_tok = command_token(
        env["gw_id"],
        team=TEAM,
        command_id="dec_cmd_spoof",
        person_ref=env["alice_ref"],
        issued=clock.now,
    )
    with pytest.raises(FrameRefused) as exc:
        env["verify_svc_team_frame"](
            env["w1_id"],
            kind="custody.decide",
            body={
                "request_id": "dec_cmd_spoof",
                "task_id": "t_1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
            },
            agent="worker_1",
            session="s-w1-1",
            authority=cmd_tok,
        )
    assert exc.value.code == "bad_authority"


# ---------------------------------------------------------------------------
# 2. StreamWithdrawalService (A1, C07)
# ---------------------------------------------------------------------------


def test_stream_withdrawal_narrowed_filters_and_deduplicated_deletion() -> None:
    """C07: Narrow next_by_subj filters per target kind; delete all matching task.request seqs."""

    p_worker = agent_partition(TEAM, "worker_1", PARTITIONS)
    assert [(t.stream, t.filter_subject) for t in targets_for_withdrawal(
        TEAM, partition_count=PARTITIONS, target_kind="agent", target_id="worker_1"
    )] == [(f"UA1_PART_{TEAM}~{p_worker}", f"ua.v1.{TEAM}.*.work.agent.worker_1.{p_worker}")]

    assert [(t.stream, t.filter_subject) for t in targets_for_withdrawal(
        TEAM, partition_count=PARTITIONS, target_kind="pool", target_id="Researcher"
    )] == [(f"UA1_POOL_WORK_{TEAM}", f"ua.v1.{TEAM}.*.work.pool.Researcher")]

    assert [(t.stream, t.filter_subject) for t in targets_for_withdrawal(
        TEAM, partition_count=PARTITIONS, target_kind="edge", target_id="gw_edge"
    )] == [(f"UA1_EDGE_WORK_{TEAM}", f"ua.v1.{TEAM}.*.work.edge.gw_edge")]

    nc = _FakeStreamNats()
    pool_stream = f"UA1_POOL_WORK_{TEAM}"
    nc.add_message(
        pool_stream,
        seq=1,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
        frame={"kind": "task.request", "body": {"task_id": "task_other"}},
    )
    nc.add_message(
        pool_stream,
        seq=2,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
        frame={"kind": "task.request", "body": {"task_id": "task_target"}},
    )
    nc.add_message(
        pool_stream,
        seq=3,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Coder",
        frame={"kind": "task.request", "body": {"task_id": "task_target"}},
    )
    nc.add_message(
        pool_stream,
        seq=4,
        subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
        frame={"kind": "task.request", "body": {"task_id": "task_target"}},
    )

    svc = StreamWithdrawalService(team_id=TEAM, nc_fn=lambda: nc, partition_count_fn=lambda: PARTITIONS)
    res = asyncio.run(svc.withdraw_task("task_target", target_kind="pool", target_id="Researcher"))
    assert res.deleted_count == 2
    assert res.deleted_sequences == ((pool_stream, 2), (pool_stream, 4))
    assert res.scanned_count == 3  # seq 3 on pool.Coder was skipped by next_by_subj!
    assert [seq for seq, *_ in nc.streams[pool_stream]] == [1, 3]
    assert all(req["next_by_subj"] == f"ua.v1.{TEAM}.*.work.pool.Researcher" for _, req in nc.get_requests)


# ---------------------------------------------------------------------------
# 3. task.stop copy handling (A1, C01)
# ---------------------------------------------------------------------------


def test_task_stop_withdraws_queued_pool_task_and_rejects_late_claimant(tmp_path: Path) -> None:
    """Stopping a queued pool task transitions to STATE_WITHDRAWN, withdraws from stream, and answers late claim withdrawn."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env, w2=False)
        pool_stream = f"UA1_POOL_WORK_{TEAM}"
        env["fake_nc"].add_message(
            pool_stream,
            seq=10,
            subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
            frame={"kind": "task.request", "body": {"task_id": "sub_q1"}},
        )
        auth = make_root_token(env, "root_1", clock=clock, request_id="req_1")
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "sub_q1", target_id="Researcher", target_kind="pool", root_task_id="root_1", instructions="research"
            ),
            agent="lead_1",
            session="s-lead",
            authority=auth,
        )
        assert await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_q1"), now=clock.now) is not None

        # Lead stops the unclaimed pool task.
        status = await send_team_work(
            env,
            "lead_id",
            kind="task.stop",
            body={"task_id": "sub_q1", "stop_id": "stop_q1", "reason": "user cancelled", "cascade_to_subtasks": True},
            agent="lead_1",
            session="s-lead",
        )
        assert status is ReplayStatus.NEW
        row = env["custody_repo"].get(TEAM, "sub_q1")
        assert row is not None and row.state == STATE_WITHDRAWN and row.authority_token_json is None
        assert env["fake_nc"].streams[pool_stream] == []
        assert await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_q1"), now=clock.now) is None

        # Late claimant that already pulled sub_q1 sends task.claimed -> gets custody.moved(reason='withdrawn').
        await claim_delegated_task(env, "sub_q1", claim_id="clm_late_1")
        published_frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved = [f for f in published_frames if f["kind"] == "custody.moved" and f["body"]["task_id"] == "sub_q1"]
        assert len(moved) == 1
        assert moved[0]["body"]["reason"] == "withdrawn"
        assert moved[0]["audience"]["id"] == "worker_1"

    asyncio.run(_run())


def test_c01_task_stop_on_claimed_task_keeps_holder_until_cancelled_result(tmp_path: Path) -> None:
    """C01: Stopping a claimed task sets stop_requested_at without clearing holder, forwards task.stop,
    refuses racing claims, and lets the holder's cancelled task.result transition cleanly to STATE_CANCELLED."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)
        auth = make_root_token(env, "root_c01", clock=clock, request_id="req_c01")
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body("sub_c01", target_id="Researcher", target_kind="pool", root_task_id="root_c01"),
            agent="lead_1",
            session="s-lead",
            authority=auth,
        )
        await claim_delegated_task(env, "sub_c01", claim_id="clm_c01")
        # Unauthorized non-lead worker cannot stop another task.
        await env["place_and_open_session"](
            "non_lead_on_lh", host_identity=env["lead_id"], agent_type="Researcher", agent_role="worker", sess_id="s-nl"
        )
        with pytest.raises(DeliveryRefused) as exc_unauth:
            await send_team_work(
                env,
                "lead_id",
                kind="task.stop",
                body={"task_id": "sub_c01", "stop_id": "stop_bad", "cascade_to_subtasks": True},
                agent="non_lead_on_lh",
                session="s-nl",
            )
        assert exc_unauth.value.reason == "not_holder"

        # Lead sends task.stop -> row stays STATE_CLAIMED with stop_requested_at set, task.stop forwarded to worker_1.
        await send_team_work(
            env,
            "lead_id",
            kind="task.stop",
            body={"task_id": "sub_c01", "stop_id": "stop_c01", "reason": "stop now", "cascade_to_subtasks": True},
            agent="lead_1",
            session="s-lead",
        )
        row_stopping = env["custody_repo"].get(TEAM, "sub_c01")
        assert row_stopping is not None
        assert row_stopping.state == STATE_CLAIMED
        assert row_stopping.stop_requested is True
        assert row_stopping.holder_agent_id == "worker_1"
        assert row_stopping.custody_token == 1

        published_frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        forwarded = [
            f
            for f in published_frames
            if f["kind"] == "task.stop" and f["audience"]["target"] == "agent" and f["audience"]["id"] == "worker_1"
        ]
        assert len(forwarded) == 1
        assert forwarded[0]["body"]["stop_id"] == forwarded_stop_id("stop_c01", "worker_1")

        # Racing claim while stop_requested is refused with custody.moved(reason='cancelled').
        await claim_delegated_task(
            env, "sub_c01", claim_id="clm_c01_race", agent="worker_2", host_key="w2_id", session="s-w2"
        )
        published_frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved_cancel = [
            f for f in published_frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "worker_2"
        ]
        assert len(moved_cancel) == 1 and moved_cancel[0]["body"]["reason"] == "cancelled"

        # Holder sends cancelled task.result -> accepted cleanly, transitions to STATE_CANCELLED!
        await send_team_work(
            env,
            "w1_id",
            kind="task.result",
            body={
                "task_id": "sub_c01",
                "sequence": 1,
                "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
            },
            agent="worker_1",
            session="s-w1",
        )
        row_done = env["custody_repo"].get(TEAM, "sub_c01")
        assert row_done is not None and row_done.state == STATE_CANCELLED and row_done.authority_token_json is None

        # A second idempotent cancelled task.result from the same holder with matching token is NOT dead-lettered!
        status_dup = await send_team_work(
            env,
            "w1_id",
            kind="task.result",
            body={
                "task_id": "sub_c01",
                "sequence": 2,
                "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
            },
            agent="worker_1",
            session="s-w1",
        )
        assert status_dup is ReplayStatus.NEW

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Prior-holder reassignment rule (A3) & C02 schedule-occurrence handback
# ---------------------------------------------------------------------------


def test_c02_schedule_occurrence_handback_seeds_row_and_enforces_reassignment(tmp_path: Path) -> None:
    """C02 + A3: Locally-claimed scheduled run handback seeds STATE_HANDED_BACK and enforces body.reassignment."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)

        # Register schedule + locally-claimed worker occurrence (no task.request copy on work.team!).
        from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta

        sched = ScheduledMessage(
            schedule_id="sched_c02",
            team_id=TEAM,
            payload=Task(task_id="tpl", task_type=MessageMetaType.REQUEST, problem_statement="scheduled job"),
            payload_meta=MessageMeta(
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
                to_named_agent_type="Researcher",
            ),
            cron_expression="0 * * * *",
            to_routing_path=f"{TEAM}_Researcher",
            response_routing_key="gateway-1",
            source_id="src_c02",
            created_by_agent_id="lead_1",
        )
        env["schedule_store"].add(sched)
        occ = ScheduleOccurrenceV1(
            occurrence_id="occ_c02",
            schedule_id="sched_c02",
            due_at=format_timestamp(clock.now),
            task_id="task_sched_c02",
            team_id=TEAM,
            owner_canonical_user_id="usr_alice",
            named_agent_type="Researcher",
            execution_digest="digest_1",
            agent_id="worker_1",
            claim_token="ct_1",
            state="admitted",
            created_at_utc=clock.now,
            admitted_at_utc=clock.now,
        )
        with env["schedule_store"].worker_records._connect() as conn:
            conn.execute(
                """INSERT INTO schedule_occurrences
                   (occurrence_id, schedule_id, task_id, team_id, owner_id, agent_id,
                    state, due_at, admitted_at, finished_at, payload_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    occ.occurrence_id,
                    occ.schedule_id,
                    occ.task_id,
                    occ.team_id,
                    occ.owner_canonical_user_id,
                    occ.agent_id,
                    occ.state,
                    format_timestamp(clock.now),
                    format_timestamp(clock.now),
                    None,
                    occ.model_dump_json(),
                ),
            )
            conn.commit()

        # Spoofed handback from worker_2 (not occurrence.agent_id) is refused as task_unknown.
        with pytest.raises(DeliveryRefused) as exc_spoof:
            await send_team_work(
                env,
                "w2_id",
                kind="task.handback",
                body={
                    "handback_id": "hb_spoof",
                    "task_id": "task_sched_c02",
                    "disposition": "interrupted",
                    "custody_token": 1,
                    "launch_id": "launch-w2",
                    "reason": "lease_lost",
                    "actions": [],
                },
                agent="worker_2",
                session="s-w2",
            )
        assert exc_spoof.value.reason == "task_unknown"

        # Real worker_1 handback seeds STATE_HANDED_BACK row!
        await send_team_work(
            env,
            "w1_id",
            kind="task.handback",
            body={
                "handback_id": "hb_sched_1",
                "task_id": "task_sched_c02",
                "disposition": "interrupted",
                "custody_token": 1,
                "launch_id": "launch-w1",
                "reason": "lease_lost",
                "actions": [],
            },
            agent="worker_1",
            session="s-w1",
        )
        seeded = env["custody_repo"].get(TEAM, "task_sched_c02")
        assert seeded is not None
        assert seeded.state == STATE_HANDED_BACK
        assert seeded.requester_id == SCHEDULE_OCCURRENCE_REQUESTER
        assert seeded.requester_target == "edge"
        assert seeded.origin == "schedule_run"
        assert seeded.prior_holder_agent_id == "worker_1"
        assert seeded.last_handback_id == "hb_sched_1"
        assert seeded.person_ref == env["alice_ref"]

        sched_auth = root_task_token(
            env["ts_id"],
            team=TEAM,
            root_task_id="task_sched_c02",
            request_id="schedule_run_c02",
            person_ref=env["alice_ref"],
            schedule_id="sched_c02",
            issued=clock.now,
        )

        # Redispatch with wrong prior_holder is refused.
        with pytest.raises(DeliveryRefused) as exc_bad_prior:
            await send_team_work(
                env,
                "lead_id",
                kind="task.request",
                body=make_task_request_body(
                    "task_sched_c02",
                    target_id="Researcher",
                    target_kind="pool",
                    origin="schedule_run",
                    reply_to_target="edge",
                    reply_to_id="gateway-1",
                    instructions="redispatch",
                    extra={
                        "reassignment": {
                            "handback_id": "hb_sched_1",
                            "prior_holder": "worker_2",
                            "prior_disposition": "interrupted",
                            "interruption_count": 1,
                            "actions": [],
                        }
                    },
                ),
                agent="lead_1",
                session="s-lead",
                authority=sched_auth,
            )
        assert exc_bad_prior.value.reason == "not_holder"

        # Valid lead pool redispatch with matching body.reassignment transitions to STATE_QUEUED!
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "task_sched_c02",
                target_id="Researcher",
                target_kind="pool",
                origin="schedule_run",
                reply_to_target="edge",
                reply_to_id="gateway-1",
                instructions="redispatch",
                extra={
                    "reassignment": {
                        "handback_id": "hb_sched_1",
                        "prior_holder": "worker_1",
                        "prior_disposition": "interrupted",
                        "interruption_count": 1,
                        "actions": [],
                    }
                },
            ),
            agent="lead_1",
            session="s-lead",
            authority=sched_auth,
        )
        requeued = env["custody_repo"].get(TEAM, "task_sched_c02")
        assert requeued is not None and requeued.state == STATE_QUEUED and requeued.requester_id == "gateway-1"

        # Sending body.reassignment on a brand-new or non-handed_back task is refused.
        with pytest.raises(DeliveryRefused) as exc_brand_new:
            await send_team_work(
                env,
                "lead_id",
                kind="task.request",
                body=make_task_request_body(
                    "task_brand_new_reass",
                    target_id="Researcher",
                    target_kind="pool",
                    root_task_id="root_new",
                    instructions="invalid",
                    extra={
                        "reassignment": {
                            "prior_holder": "worker_1",
                            "prior_disposition": "not_started",
                            "interruption_count": 1,
                            "actions": [],
                        }
                    },
                ),
                agent="lead_1",
                session="s-lead",
            )
        assert exc_brand_new.value.reason == "not_holder"

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. custody.decide (A4, C04)
# ---------------------------------------------------------------------------


def test_custody_decide_windows_liveness_worker_takeover_and_c04_guards(tmp_path: Path) -> None:
    """A4 + C04: custody_window_open final storage, fresh request_id after window, expired authority
    omission, target placement/session/connection_class verification, session-end & revocation bypass,
    gateway override, pool move, and worker_host restrictions."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env, w_int=True)
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)

        # Short-lived authority token (expires in 120s < 330s custody window!) to test C04 expired authority omission.
        short_auth = make_root_token(env, "root_dec1", clock=clock, request_id="req_dec1", lifetime_seconds=120)
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "sub_dec1", target_id="Researcher", target_kind="pool", root_task_id="root_dec1"
            ),
            agent="lead_1",
            session="s-lead",
            authority=short_auth,
        )
        await claim_delegated_task(env, "sub_dec1", claim_id="clm_dec1")
        row1 = env["custody_repo"].get(TEAM, "sub_dec1")
        assert row1 is not None and row1.holder_session_id == "s-w1" and row1.custody_token == 1

        # (a) While worker_1's host_record window is open, worker_2 self-takeover gets custody_window_open.
        reply_open = await call_custody_decide(
            env,
            "w2_id",
            body={
                "request_id": "dec_open_1",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply_open["outcome"] == "custody_window_open"
        expected_end = format_timestamp(NOW + timedelta(seconds=300 + CLOCK_SKEW_SECONDS))
        assert reply_open["window_ends_at"] == expected_end

        # (b) worker_2 trying to reassign to someone else or to a pool is refused not_allowed.
        reply_other_target = await call_custody_decide(
            env,
            "w2_id",
            body={
                "request_id": "dec_w2_other",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply_other_target["outcome"] == "not_allowed"

        # (c) Non-gateway override is refused not_allowed.
        reply_bad_ovr = await call_custody_decide(
            env,
            "lead_id",
            body={
                "request_id": "dec_bad_ovr",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                "override": {"warning_shown": "both_holders_may_act"},
            },
            agent="lead_1",
            session="s-lead",
        )
        assert reply_bad_ovr["outcome"] == "not_allowed"

        # (d) Advance clock past custody window (335s > 330s) AND past short_auth expiry (120s)!
        clock.advance(335.0)
        # Re-sending the SAME request_id ('dec_open_1') returns the stored custody_window_open final outcome!
        reply_open_retry = await call_custody_decide(
            env,
            "w2_id",
            body={
                "request_id": "dec_open_1",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply_open_retry == reply_open

        # (e) C04: Fresh request_id after window_ends_at succeeds even though stored authority expired!
        env["js"].published.clear()
        reply_takeover = await call_custody_decide(
            env,
            "w2_id",
            body={
                "request_id": "dec_takeover_2",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply_takeover == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}
        row2 = env["custody_repo"].get(TEAM, "sub_dec1")
        assert row2 is not None and row2.holder_agent_id == "worker_2" and row2.custody_token == 2
        assert row2.holder_session_id == "s-w2" and row2.prior_holder_agent_id == "worker_1"

        # Verify UA1_TEAM_VIEW_<team> updated to worker_2, token 2!
        tv = await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_dec1"), now=clock.now)
        assert tv is not None and tv.record.body.holder == "worker_2" and tv.record.body.custody_token == 2

        # Verify custody.moved(adopted_elsewhere) to worker_1 and custody.confirmed(reassigned) to worker_2 WITHOUT expired authority!
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved = [f for f in frames if f["kind"] == "custody.moved"]
        confirmed = [f for f in frames if f["kind"] == "custody.confirmed"]
        assert len(moved) == 1
        assert moved[0]["audience"]["id"] == "worker_1"
        assert moved[0]["body"]["reason"] == "adopted_elsewhere"
        assert moved[0]["body"]["custody_token"] == 1
        assert len(confirmed) == 1
        assert confirmed[0]["audience"]["id"] == "worker_2"
        assert confirmed[0]["body"]["reason"] == "reassigned"
        assert confirmed[0]["body"]["custody_token"] == 2
        assert confirmed[0]["body"]["custody_window"]["renewed_by"] == "host_record"
        assert "authority" not in confirmed[0]  # C04: expired authority omitted!

        # (f) Retry of dec_takeover_2 returns exact stored ok reply without mutating token!
        reply_takeover_retry = await call_custody_decide(
            env,
            "w2_id",
            body={
                "request_id": "dec_takeover_2",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply_takeover_retry == reply_takeover
        assert env["custody_repo"].get(TEAM, "sub_dec1").custody_token == 2

        # (g) C04: Lead reassigning to unplaced target agent is refused not_allowed.
        # First close worker_2's session so window check passes immediately.
        closed_s2 = _make_session_doc(
            env["ts_id"],
            sess_id="s-w2",
            agent_id="worker_2",
            agent_type="Researcher",
            agent_role="worker",
            runtime=env["w2_id"].runtime,
            placement_revision=1,
            started_at=NOW,
            ends_at=clock.now - timedelta(seconds=1),
            issued_at=clock.now,
            sequence=int(clock.now.timestamp() * 1000) + 50,
        )
        closed_bytes = json.dumps(closed_s2).encode("utf-8")
        await (await env["js"].key_value("UA1_CERTS")).put(session_key(INSTALLATION, TEAM, "s-w2"), closed_bytes)

        reply_unplaced = await call_custody_decide(
            env,
            "lead_id",
            body={
                "request_id": "dec_unplaced",
                "task_id": "sub_dec1",
                "seen_custody_token": 2,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "ghost_worker"}},
            },
            agent="lead_1",
            session="s-lead",
        )
        assert reply_unplaced["outcome"] == "not_allowed"

        # (h) C04: Lead reassigning to intermittent target host assigns reconnection custody_window!
        env["js"].published.clear()
        reply_int = await call_custody_decide(
            env,
            "lead_id",
            body={
                "request_id": "dec_to_int",
                "task_id": "sub_dec1",
                "seen_custody_token": 2,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_int"}},
            },
            agent="lead_1",
            session="s-lead",
        )
        assert reply_int == {"outcome": "ok", "custody_token": 3, "holder": "worker_int"}
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        confirmed_int = [f for f in frames if f["kind"] == "custody.confirmed"]
        assert len(confirmed_int) == 1
        assert confirmed_int[0]["body"]["custody_window"]["renewed_by"] == "reconnection"

        # (i) Gateway override by non-owner/non-admin Bob is refused not_allowed; owner Alice succeeds!
        bob_cmd = command_token(
            env["gw_id"], team=TEAM, command_id="dec_bob_ovr", person_ref=env["bob_ref"], issued=clock.now
        )
        reply_bob = await call_custody_decide(
            env,
            "gw_id",
            body={
                "request_id": "dec_bob_ovr",
                "task_id": "sub_dec1",
                "seen_custody_token": 3,
                "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
                "override": {"warning_shown": "both_holders_may_act"},
            },
            authority=bob_cmd,
        )
        assert reply_bob["outcome"] == "not_allowed"

        alice_cmd = command_token(
            env["gw_id"], team=TEAM, command_id="dec_alice_ovr", person_ref=env["alice_ref"], issued=clock.now
        )
        env["js"].published.clear()
        reply_alice = await call_custody_decide(
            env,
            "gw_id",
            body={
                "request_id": "dec_alice_ovr",
                "task_id": "sub_dec1",
                "seen_custody_token": 3,
                "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
                "override": {"warning_shown": "both_holders_may_act"},
            },
            authority=alice_cmd,
        )
        assert reply_alice == {"outcome": "ok", "custody_token": 4}
        row_pool = env["custody_repo"].get(TEAM, "sub_dec1")
        assert row_pool is not None and row_pool.state == STATE_HANDED_BACK and row_pool.target_kind == "pool"

        # (j) stale_custody and adopt_late_work -> late_work_not_found.
        reply_stale = await call_custody_decide(
            env,
            "lead_id",
            body={
                "request_id": "dec_stale",
                "task_id": "sub_dec1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
            },
            agent="lead_1",
            session="s-lead",
        )
        assert reply_stale["outcome"] == "stale_custody" and reply_stale["current_custody_token"] == 4

        reply_late = await call_custody_decide(
            env,
            "lead_id",
            body={
                "request_id": "dec_late",
                "task_id": "sub_dec1",
                "seen_custody_token": 4,
                "decision": {
                    "type": "adopt_late_work",
                    "late_message_id": "01960000-0000-7000-8000-000000000001",
                    "stop_current": False,
                },
            },
            agent="lead_1",
            session="s-lead",
        )
        assert reply_late["outcome"] == "late_work_not_found"

    asyncio.run(_run())


def test_custody_decide_host_revocation_bypasses_window_and_carries_live_authority(tmp_path: Path) -> None:
    """Revoking the holder host certificate allows immediate custody takeover and preserves live authority."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)

        live_auth = make_root_token(env, "root_rev1", clock=clock, request_id="req_rev1", lifetime_seconds=3600)
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "sub_rev1", target_id="Researcher", target_kind="pool", root_task_id="root_rev1"
            ),
            agent="lead_1",
            session="s-lead",
            authority=live_auth,
        )
        await claim_delegated_task(env, "sub_rev1", claim_id="clm_rev1")

        # Revoke worker-host-1 certificate -> immediate takeover succeeds despite fresh host_record!
        env["revoke_host"](env["w1_id"])
        env["js"].published.clear()
        reply = await call_custody_decide(
            env,
            "w2_id",
            body={
                "request_id": "dec_rev_takeover",
                "task_id": "sub_rev1",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        confirmed = [f for f in frames if f["kind"] == "custody.confirmed"]
        assert len(confirmed) == 1
        assert confirmed[0]["authority"]["token_id"] == live_auth["token_id"]

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. C10-C13 Checkpoint 1 critique fixes
# ---------------------------------------------------------------------------


def test_c10_host_watch_survives_30s_ttl_restart_and_prevents_window_revival(tmp_path: Path) -> None:
    """C10: UA1_HOSTS watcher preserves host_record windows past 30s KV TTL, restarts keep a
    conservative lower bound, and a gap > seconds is never revived by a later heartbeat."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)
        # Start the background UA1_HOSTS watcher wired into CustodyOperations.family(run=...).
        family = env["custody_ops"].family()
        assert family.prepare is not None and family.run is not None
        await family.prepare()
        stop_watch = asyncio.Event()
        watch_task = asyncio.create_task(family.run(stop_watch))
        await asyncio.sleep(0)

        try:
            # Claim task_long at T=0 and heartbeat every 30s up to T=600s (> 330s!).
            await send_team_work(
                env,
                "lead_id",
                kind="task.request",
                body=make_task_request_body(
                    "task_long",
                    target_id="Researcher",
                    target_kind="pool",
                    root_task_id="root_c10",
                    instructions="long work",
                ),
                agent="lead_1",
                session="s-lead",
            )
            await claim_delegated_task(env, "task_long", claim_id="clm_long")
            for step in range(0, 601, 30):
                clock.now = NOW + timedelta(seconds=step)
                await env["write_host_record"](env["w1_id"], issued_at=clock.now)
                await asyncio.sleep(0)

            # Host loses connectivity after T=600s; 30s UA1_HOSTS entry expires at T=630s.
            hosts_bucket = await env["js"].key_value("UA1_HOSTS")
            await hosts_bucket.delete(env["w1_id"].runtime)
            await asyncio.sleep(0)
            clock.now = NOW + timedelta(seconds=635)
            assert await env["records"].read_report("host", env["w1_id"].runtime, now=clock.now) is None

            # At T=635s, 295s remain on worker_1's window (ends at T=600+330=930s) -> MUST refuse!
            reply_still_open = await call_custody_decide(
                env,
                "w2_id",
                body={
                    "request_id": "dec_c10_open",
                    "task_id": "task_long",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
            assert reply_still_open["outcome"] == "custody_window_open"
            assert reply_still_open["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=930))

            # (2) Cold restart of team_services at T=635s (before T=930s): conservative startup lower bound
            # prevents collapsing an active task's custody window back to claimed_at (T=0)!
            restarted_ops = CustodyOperations(
                team_id=TEAM,
                custody_service=env["custody_svc"],
                people=env["people"],
                records_fn=lambda: env["records"],
                trust_fn=lambda: env["persistent"],
                clock=lambda: clock.now,
            )
            await restarted_ops.prepare()
            reply_after_restart = await call_custody_decide(
                env,
                "w2_id",
                body={
                    "request_id": "dec_c10_restart",
                    "task_id": "task_long",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
                ops=restarted_ops,
            )
            assert reply_after_restart["outcome"] == "custody_window_open"
            assert reply_after_restart["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=635 + 330))

            # (3a) Decide between T=930 and T=950 while host has NO record (T=935 > 600+330) -> approved (C14).
            clock.now = NOW + timedelta(seconds=935)
            reply_during_gap = await call_custody_decide(
                env,
                "w2_id",
                body={
                    "request_id": "dec_c14_during_gap",
                    "task_id": "task_long",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
            assert reply_during_gap == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}

            # (3b) Separate task claimed at T=0, heartbeating until T=600, gap until T=950, then host record
            # returns at T=950: decide at T=955 MUST be refused with window_ends_at=T=1280 (C14 lead ruling).
            clock.now = NOW
            await send_team_work(
                env,
                "lead_id",
                kind="task.request",
                body=make_task_request_body(
                    "task_long_resumed",
                    target_id="Researcher",
                    target_kind="pool",
                    root_task_id="root_c14",
                    instructions="long work resumed after pause",
                ),
                agent="lead_1",
                session="s-lead",
            )
            await claim_delegated_task(env, "task_long_resumed", claim_id="clm_long_resumed")
            clock.now = NOW + timedelta(seconds=950)
            await env["write_host_record"](env["w1_id"], issued_at=clock.now)
            await asyncio.sleep(0)
            clock.now = NOW + timedelta(seconds=955)
            reply_after_return = await call_custody_decide(
                env,
                "w2_id",
                body={
                    "request_id": "dec_c14_after_return",
                    "task_id": "task_long_resumed",
                    "seen_custody_token": 1,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                },
                agent="worker_2",
                session="s-w2",
            )
            assert reply_after_return["outcome"] == "custody_window_open"
            assert reply_after_return["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=1280))
        finally:
            stop_watch.set()
            watch_task.cancel()
            await asyncio.gather(watch_task, return_exceptions=True)

    asyncio.run(_run())


def test_c11_forwarded_task_stop_distinct_idempotency_keys_and_loopback(tmp_path: Path) -> None:
    """C11: team_services-forwarded task.stop derives a deterministic distinct stop_id so primary
    and work.team loopback copies never collide with the requester's Nats-Msg-Id or replay ledger."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)
        assert forwarded_stop_id("stop_1", "worker_1") == forwarded_stop_id("stop_1", "worker_1")
        assert forwarded_stop_id("stop_1", "worker_1") != forwarded_stop_id("stop_1", "worker_2")
        assert forwarded_stop_id("stop_1", "worker_1") != "stop_1"

        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body("sub_c11", target_id="Researcher", target_kind="pool", root_task_id="root_c11"),
            agent="lead_1",
            session="s-lead",
        )
        await claim_delegated_task(
            env, "sub_c11", claim_id="clm_c11", agent="worker_2", host_key="w2_id", session="s-w2"
        )

        # Lead sends primary task.stop to former holder worker_1 + work.team copy with stop_id='stop_c11'.
        lead_primary_frame = sign_frame(
            build_frame(
                "task.stop",
                {"task_id": "sub_c11", "stop_id": "stop_c11", "reason": "cancel", "cascade_to_subtasks": True},
                {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_1"},
                issuer={**env["lead_id"].issuer(TEAM), "agent": "lead_1", "session": "s-lead"},
                issued=clock.now,
                subject=f"ua.v1.{TEAM}.{env['lead_id'].runtime}.work.control.worker_1.{agent_partition(TEAM, 'worker_1', PARTITIONS)}",
            ),
            env["lead_id"].keys.application_key,
        )
        lead_copy_delivery = env["verify_to_team_work"](
            env["lead_id"],
            kind="task.stop",
            body={"task_id": "sub_c11", "stop_id": "stop_c11", "reason": "cancel", "cascade_to_subtasks": True},
            agent="lead_1",
            session="s-lead",
        )
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(lead_copy_delivery)

        published = [(subj, json.loads(data.decode("utf-8")), hdrs) for subj, data, hdrs in env["js"].published]
        fwd_primaries = [
            (subj, frame, hdrs)
            for subj, frame, hdrs in published
            if frame["kind"] == "task.stop" and frame["audience"]["target"] == "agent"
        ]
        fwd_copies = [
            (subj, frame, hdrs)
            for subj, frame, hdrs in published
            if frame["kind"] == "task.stop" and frame["audience"]["target"] == "team_services"
        ]
        assert len(fwd_primaries) == 1 and len(fwd_copies) == 1
        _p_subj, fwd_primary, fwd_primary_hdrs = fwd_primaries[0]
        _c_subj, fwd_copy, fwd_copy_hdrs = fwd_copies[0]

        # Primary idempotency_key (Nats-Msg-Id) is distinct from lead_host's primary!
        assert fwd_primary["body"]["stop_id"] == forwarded_stop_id("stop_c11", "worker_2")
        assert fwd_primary["idempotency_key"] != lead_primary_frame["idempotency_key"]
        assert fwd_primary_hdrs.get("Nats-Msg-Id") == fwd_primary["idempotency_key"]

        # work.team loopback copy idempotency_key is distinct from lead_host's work.team copy!
        assert fwd_copy["idempotency_key"] != lead_copy_delivery.verified.raw["idempotency_key"]
        assert fwd_copy_hdrs.get("Nats-Msg-Id") == fwd_copy["idempotency_key"]

        # Delivering team_services's loopback work.team copy into work_inbox succeeds as ReplayStatus.NEW
        # (no ReplayStatus.CONFLICT dead-lettering!).
        loopback_raw = json.dumps(fwd_copy, separators=(",", ":")).encode("utf-8")
        loopback_subj = f"ua.v1.{TEAM}.{env['ts_id'].runtime}.work.team"
        receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
        loopback_verified = verify_frame(
            loopback_raw,
            arrived_on=loopback_subj,
            receiver=receiver,
            trust=env["store"],
            now=clock.now,
            replay=lambda _k: None,
            stored_at=clock.now,
        )
        loopback_delivery = DurableDelivery(
            verified=loopback_verified,
            admission=ReplayAdmission.from_verified(f"team~{TEAM}", loopback_verified, now=clock.now),
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=loopback_subj,
        )
        status = await env["work_inbox"].handle_delivery(loopback_delivery)
        assert status is ReplayStatus.NEW

    asyncio.run(_run())


def test_c12_handback_after_stop_and_claim_retry_on_stop_requested(tmp_path: Path) -> None:
    """C12: Handback after stop transitions to STATE_WITHDRAWN + withdraws stream + refuses late
    claims; holder claim retry on stop_requested atomically transitions to STATE_CANCELLED."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)

        # --- Path 1: Handback after stop -> STATE_WITHDRAWN, stream withdrawal, no later confirmation ---
        pool_stream = f"UA1_POOL_WORK_{TEAM}"
        env["fake_nc"].add_message(
            pool_stream,
            seq=20,
            subject=f"ua.v1.{TEAM}.lead-host-1.work.pool.Researcher",
            frame={"kind": "task.request", "body": {"task_id": "sub_c12_hb"}},
        )
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "sub_c12_hb", target_id="Researcher", target_kind="pool", root_task_id="root_c12"
            ),
            agent="lead_1",
            session="s-lead",
        )
        await claim_delegated_task(env, "sub_c12_hb", claim_id="clm_c12_1")
        await send_team_work(
            env,
            "lead_id",
            kind="task.stop",
            body={"task_id": "sub_c12_hb", "stop_id": "stop_c12_hb", "reason": "stop", "cascade_to_subtasks": True},
            agent="lead_1",
            session="s-lead",
        )
        # worker_1 hands the task back (e.g. lease loss) before receiving task.stop.
        await send_team_work(
            env,
            "w1_id",
            kind="task.handback",
            body={
                "handback_id": "hb_c12_after_stop",
                "task_id": "sub_c12_hb",
                "disposition": "interrupted",
                "custody_token": 1,
                "launch_id": "launch-w1",
                "reason": "lease_lost",
                "actions": [],
            },
            agent="worker_1",
            session="s-w1",
        )
        row_hb = env["custody_repo"].get(TEAM, "sub_c12_hb")
        assert row_hb is not None
        assert row_hb.state == STATE_WITHDRAWN
        assert row_hb.holder_agent_id is None
        assert row_hb.authority_token_json is None
        assert env["fake_nc"].streams[pool_stream] == []
        assert await env["records"].read_report("team_view", team_view_task_key(TEAM, "sub_c12_hb"), now=clock.now) is None

        # A redelivered claim by worker_2 MUST get custody.moved(reason='withdrawn'), never custody.confirmed!
        env["js"].published.clear()
        await claim_delegated_task(
            env, "sub_c12_hb", claim_id="clm_c12_late", agent="worker_2", host_key="w2_id", session="s-w2"
        )
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        assert not any(f["kind"] == "custody.confirmed" for f in frames)
        moved = [f for f in frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "worker_2"]
        assert len(moved) == 1 and moved[0]["body"]["reason"] == "withdrawn"

        # --- Path 2: Current holder retries task.claimed while stop_requested (edge-bound) ---
        auth_edge = make_root_token(env, "root_c12_edge", clock=clock, request_id="req_c12_edge")
        await send_team_work(
            env,
            "gw_id",
            kind="task.request",
            body=make_task_request_body(
                "root_c12_edge",
                target_id="lead_1",
                origin="person_request",
                reply_to_id="gateway-1",
                instructions="edge task",
            ),
            authority=auth_edge,
        )
        await claim_delegated_task(
            env, "root_c12_edge", claim_id="clm_edge_1", agent="lead_1", host_key="lead_id", session="s-lead"
        )
        await send_team_work(
            env,
            "lead_id",
            kind="task.stop",
            body={"task_id": "root_c12_edge", "stop_id": "stop_edge", "reason": "stop", "cascade_to_subtasks": True},
            agent="lead_1",
            session="s-lead",
        )
        # Holder retries task.claimed -> atomically transitions to STATE_CANCELLED with EDGE_TERMINAL_VIEW_TTL_SECONDS!
        env["js"].published.clear()
        await claim_delegated_task(
            env, "root_c12_edge", claim_id="clm_edge_retry", agent="lead_1", host_key="lead_id", session="s-lead"
        )
        row_edge = env["custody_repo"].get(TEAM, "root_c12_edge")
        assert row_edge is not None
        assert row_edge.state == STATE_CANCELLED
        assert row_edge.holder_agent_id is None
        assert row_edge.prior_holder_agent_id == "lead_1"
        assert row_edge.authority_token_json is None
        assert row_edge.team_view_delete_after is not None
        assert row_edge.team_view_delete_after == clock.now + timedelta(seconds=EDGE_TERMINAL_VIEW_TTL_SECONDS)
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved_holder = [f for f in frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "lead_1"]
        assert len(moved_holder) == 1 and moved_holder[0]["body"]["reason"] == "cancelled"

        # If lead_1 still sends a racing cancelled task.result with matching custody_token, it is accepted idempotently!
        status_res = await send_team_work(
            env,
            "lead_id",
            kind="task.result",
            body={
                "task_id": "root_c12_edge",
                "sequence": 1,
                "outcome": {"state": "cancelled", "custody_token": 1, "reason": "stopped"},
            },
            agent="lead_1",
            session="s-lead",
        )
        assert status_res is ReplayStatus.NEW

        # --- Path 3: Defensive guard: STATE_HANDED_BACK row with stop_requested_at set can never be confirmed ---
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "sub_c12_def", target_id="Researcher", target_kind="pool", root_task_id="root_c12"
            ),
            agent="lead_1",
            session="s-lead",
        )
        with env["custody_repo"]._connect() as conn:
            conn.execute(
                "UPDATE team_services_task_custody SET state = ?, stop_requested_at = ? "
                "WHERE team_id = ? AND task_id = ?",
                (STATE_HANDED_BACK, format_timestamp(clock.now), TEAM, "sub_c12_def"),
            )
            conn.commit()
        env["js"].published.clear()
        await claim_delegated_task(
            env, "sub_c12_def", claim_id="clm_c12_def", agent="worker_2", host_key="w2_id", session="s-w2"
        )
        row_def = env["custody_repo"].get(TEAM, "sub_c12_def")
        assert row_def is not None and row_def.state == STATE_WITHDRAWN
        frames = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        assert not any(f["kind"] == "custody.confirmed" for f in frames)
        moved_def = [f for f in frames if f["kind"] == "custody.moved" and f["audience"]["id"] == "worker_2"]
        assert len(moved_def) == 1 and moved_def[0]["body"]["reason"] == "withdrawn"

    asyncio.run(_run())


def test_c13_fresh_revocations_renewed_target_cert_and_public_session_lookup(tmp_path: Path) -> None:
    """C13: CustodyOperations refreshes revocations.<installation> and missing holder certs from
    UA1_CERTS, resolves renewed target host certs at epoch >= host_epoch, and uses public TrustStore API."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)

        # Public TrustStore.agent_sessions_of_agent helper check.
        w2_sessions = env["store"].agent_sessions_of_agent(INSTALLATION, TEAM, "worker_2")
        assert [s.session for s in w2_sessions] == ["s-w2"]

        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body("sub_c13", target_id="Researcher", target_kind="pool", root_task_id="root_c13"),
            agent="lead_1",
            session="s-lead",
        )
        await claim_delegated_task(env, "sub_c13", claim_id="clm_c13")

        # (1) Write a fresh revocations.<installation> listing worker-host-1 ONLY to UA1_CERTS (NOT in memory!),
        # and build a cold TrustStore missing worker-host-1's cert (simulating a fresh team_services restart).
        certs_bucket = await env["js"].key_value("UA1_CERTS")
        rev_fresh = sign_state(
            {
                "record": "revocations",
                "protocol": PROTOCOL,
                "key": f"revocations.{INSTALLATION}",
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "auth-key-1"},
                "sequence": int(clock.now.timestamp() * 1000) + 200,
                "issued_at": format_timestamp(clock.now),
                "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                "body": {
                    "installation": INSTALLATION,
                    "revocation_epoch": 2,
                    "expires_at": format_timestamp(clock.now + timedelta(hours=23)),
                    "entries": [
                        {
                            "certificate_id": env["w1_id"].certificate.certificate_id,
                            "runtime": env["w1_id"].runtime,
                            "key_id": env["w1_id"].keys.key_id,
                            "membership_epoch": env["w1_id"].certificate.membership_epoch,
                            "revoked_at": format_timestamp(clock.now),
                            "key_expires_at": format_timestamp(env["w1_id"].certificate.expires_at),
                            "reason": "decommissioned",
                        }
                    ],
                },
            },
            env["auth_priv"],
        )
        await certs_bucket.put(f"revocations.{INSTALLATION}", json.dumps(rev_fresh).encode("utf-8"))

        # (2) Renew worker-host-2 from epoch 1 to epoch 2 (replacing epoch 1) and advance past epoch-1 overlap
        # while keeping epoch-2 ONLY in UA1_CERTS (not yet loaded in cold_trust)!
        w2_e2_id, w2_e2_doc = env["issue_host"](
            env["w2_id"].runtime,
            roles=["worker_host"],
            agent_types=["Researcher"],
            epoch=2,
            issued_at=clock.now,
            expires_at=clock.now + timedelta(days=30),
            replaces=env["w2_id"].certificate.certificate_id,
            add_to_store=False,
        )
        await certs_bucket.put(w2_e2_doc["key"], json.dumps(w2_e2_doc).encode("utf-8"))

        # Construct a cold TrustStore holding only team_services + worker-host-2 epoch 1 + old revocations
        # (neither worker-host-1 cert nor fresh revocations nor worker-host-2 epoch 2!).
        cold_store = TrustStore(
            INSTALLATION,
            [AuthorityKey(INSTALLATION, "auth-key-1", env["auth_pub"])],
            partition_count=PARTITIONS,
        )
        for key_name in (
            f"host.{INSTALLATION}.{env['ts_id'].runtime}.1",
            f"host.{INSTALLATION}.{env['w2_id'].runtime}.1",
        ):
            entry = await certs_bucket.get(key_name)
            cold_store.add(entry.value, now=clock.now)
        # Also simulate epoch-1 cert already expired in cold_store by loading a short-lived epoch-1 cert?
        # Even better: advance clock 31 days? No, session ends in 7 days; instead load epoch-2 replacement
        # into cold_store OR advance clock 31 minutes past OVERLAP (30 min) after adding epoch-2 in UA1_CERTS!
        # Wait: let's test BOTH:
        # (a) cold_store has epoch-1 (valid), fresh revocations only in UA1_CERTS, worker-host-1 cert only in UA1_CERTS ->
        #     first advance clock by 40 minutes after adding epoch-2 replacement to env['store'] so epoch-1 is
        #     retained in env['store'] with replaced_at set and cert.valid_at(now) == False!
        env["store"].add(json.dumps(w2_e2_doc).encode("utf-8"), now=clock.now)
        # Advance 40 minutes (> 30m OVERLAP + 30s SKEW): worker-host-2 epoch 1 is retained in store, NOT revoked,
        # and valid_at(now) is False; epoch 2 is valid!
        clock.advance(40 * 60.0)
        w2_e1_in_store = env["store"].host_certificate(INSTALLATION, env["w2_id"].runtime, 1)
        assert w2_e1_in_store is not None and not w2_e1_in_store.valid_at(clock.now)

        # Verify worker-host-1 is NOT yet marked revoked in env['store'] before custody.decide runs!
        assert not env["store"].revoked(env["w1_id"].certificate)

        # Call custody.decide signed with worker-host-2's renewed epoch-2 identity -> MUST:
        # 1. Refresh revocations.<installation> from UA1_CERTS and recognize worker-host-1 is retired!
        # 2. Fall back from expired/replaced worker-host-2 epoch-1 cert (from placement) to valid epoch-2 cert!
        reply_ok = await call_custody_decide(
            env,
            w2_e2_id,
            body={
                "request_id": "dec_c13_renewed_and_revoked",
                "task_id": "sub_c13",
                "seen_custody_token": 1,
                "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
            },
            agent="worker_2",
            session="s-w2",
        )
        assert reply_ok == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}

        # (3) Also verify cold_store missing holder cert fetches host.<inst>.<runtime>.* from UA1_CERTS!
        cold_persistent = PersistentTrustStore(cold_store, tmp_path / "cold-trust.json")
        cold_records = _WatchableStateRecords(env["js"], lambda: env["ts_id"], cold_persistent)
        cold_ops = CustodyOperations(
            team_id=TEAM,
            custody_service=env["custody_svc"],
            people=env["people"],
            records_fn=lambda: cold_records,
            trust_fn=lambda: cold_persistent,
            clock=lambda: clock.now,
        )
        row_for_w1 = env["custody_repo"].get(TEAM, "sub_c13")
        assert row_for_w1 is not None
        fake_w1_row = SimpleNamespace(holder_runtime_id=env["w1_id"].runtime)
        assert await cold_ops._holder_host_retired(
            fake_w1_row,  # type: ignore[arg-type]
            installation=INSTALLATION,
            records=cold_records,
            trust=cold_persistent,
            now=clock.now,
        )
        # (4) Cold store resolving target host certificate with placement host_epoch=1 when epoch-1 is
        # expired in memory and epoch-2 exists ONLY in UA1_CERTS fetches epoch-2 from UA1_CERTS;
        # revoked epoch-1 returns None.
        w_short_e1, w_short_e1_doc = env["issue_host"](
            "worker-host-short",
            roles=["worker_host"],
            agent_types=["Researcher"],
            epoch=1,
            issued_at=NOW - timedelta(hours=1),
            expires_at=NOW + timedelta(minutes=10),
            add_to_store=False,
        )
        _w_short_e2, w_short_e2_doc = env["issue_host"](
            "worker-host-short",
            roles=["worker_host"],
            agent_types=["Researcher"],
            epoch=2,
            issued_at=NOW,
            expires_at=NOW + timedelta(days=30),
            replaces=w_short_e1.certificate.certificate_id,
            add_to_store=False,
        )
        await certs_bucket.put(w_short_e1_doc["key"], json.dumps(w_short_e1_doc).encode("utf-8"))
        await certs_bucket.put(w_short_e2_doc["key"], json.dumps(w_short_e2_doc).encode("utf-8"))
        cold_store.add(json.dumps(w_short_e1_doc).encode("utf-8"), now=NOW)
        assert cold_store.host_certificate(INSTALLATION, "worker-host-short", 2) is None
        resolved_short = await cold_ops._resolve_host_certificate(
            installation=INSTALLATION,
            runtime="worker-host-short",
            host_epoch=1,
            records=cold_records,
            trust=cold_persistent,
            now=clock.now,
        )
        assert resolved_short is not None and resolved_short.membership_epoch == 2
        resolved_revoked_w1 = await cold_ops._resolve_host_certificate(
            installation=INSTALLATION,
            runtime=env["w1_id"].runtime,
            host_epoch=1,
            records=cold_records,
            trust=cold_persistent,
            now=clock.now,
        )
        assert resolved_revoked_w1 is None

    asyncio.run(_run())


def test_c15_host_watch_reopen_silence_and_refused_record_logging(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C15: Reopening a closed or silent UA1_HOSTS watch raises _started_at so missed records never
    cut a holder's window short, and refused host records are logged with runtime and code."""

    import logging

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await open_standard_sessions(env)
        await send_team_work(
            env,
            "lead_id",
            kind="task.request",
            body=make_task_request_body(
                "task_c15", target_id="Researcher", target_kind="pool", root_task_id="root_c15", instructions="c15 work"
            ),
            agent="lead_1",
            session="s-lead",
        )
        await claim_delegated_task(env, "task_c15", claim_id="clm_c15")
        await env["write_host_record"](env["w1_id"], issued_at=NOW)

        ops = CustodyOperations(
            team_id=TEAM,
            custody_service=env["custody_svc"],
            people=env["people"],
            records_fn=lambda: env["records"],
            trust_fn=lambda: env["persistent"],
            clock=lambda: clock.now,
            watch_retry_seconds=0.02,
            watch_silence_seconds=0.08,
        )
        await ops.prepare()

        # (1) Close the watch right after initial replay; advance clock during blind interval
        #     while KV entry expires -> reopened watch raises _started_at to T=400, protecting window!
        env["records"].close_next_watch_after_init = True
        stop_watch = asyncio.Event()
        with caplog.at_level(logging.WARNING, logger="team_services.custody_operations"):
            watch_task = asyncio.create_task(ops.run(stop_watch))
            try:
                await asyncio.sleep(0.01)
                hosts_bucket = await env["js"].key_value("UA1_HOSTS")
                await hosts_bucket.delete(env["w1_id"].runtime)
                clock.now = NOW + timedelta(seconds=400)
                await asyncio.sleep(0.05)

                # Even though last observed host record was at T=0 and KV is empty at T=405,
                # reopening the watch raised _started_at to T=400 -> window ends at T=730!
                clock.now = NOW + timedelta(seconds=405)
                reply = await call_custody_decide(
                    env,
                    "w2_id",
                    body={
                        "request_id": "dec_c15_after_close",
                        "task_id": "task_c15",
                        "seen_custody_token": 1,
                        "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}},
                    },
                    agent="worker_2",
                    session="s-w2",
                    ops=ops,
                )
                assert reply["outcome"] == "custody_window_open"
                assert reply["window_ends_at"] == format_timestamp(NOW + timedelta(seconds=400 + 330))

                # (2) Silent watch (no deliveries for watch_silence_seconds=0.08s) logs and raises _started_at.
                clock.now = NOW + timedelta(seconds=500)
                await asyncio.sleep(0.12)
                assert ops._started_at >= NOW + timedelta(seconds=500)
                assert any("event=custody_host_watch_silent" in rec.message for rec in caplog.records)

                # (3) Refused host record (bad signature / malformed) logs runtime and refusal code.
                await ops._observe_raw_host_record(
                    env["w1_id"].runtime,
                    b"{not-valid-json",
                    records=env["records"],
                    trust=env["persistent"],
                )
                assert any(
                    "event=custody_host_record_refused" in rec.message
                    and env["w1_id"].runtime in rec.message
                    and "code=malformed" in rec.message
                    for rec in caplog.records
                )
            finally:
                stop_watch.set()
                watch_task.cancel()
                await asyncio.gather(watch_task, return_exceptions=True)

    asyncio.run(_run())
