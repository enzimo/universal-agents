"""Phase 4 Step 6 (A3, C05, A5): Late-work SQL store, custody.decide, requester late-work, and fn:custody tools."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

import pytest

from access_catalog.catalog import load_catalog
from custom_agents.protocol1_late_work import (
    decide_late_work_control,
    handle_requester_late_work_arrival,
)
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    STANDIN_STATE_ABANDONED,
    STANDIN_STATE_RESOLVED,
    WorkLedger,
)
from custom_agents.work_ledger_effects import build_ledger_effect_changes
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_tools.providers.custody import decide_late_work, reassign_subtask_custody
from custom_tools.runtime_context import set_agent_ref
from custom_transport.protocol1.authority_tokens import command_token, root_task_token
from custom_transport.protocol1.durable_receiver import DeliveryRefused, DurableDelivery
from custom_transport.protocol1.live import build_frame
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import ReplayAdmission
from storage.runtime_state_repository import create_runtime_state_repository
from storage.sql_dialect import POSTGRES
from storage.team_custody_repository import (
    LATE_WORK_STATUS_ADOPTED,
    LATE_WORK_STATUS_PENDING,
    STATE_CLAIMED,
    STATE_COMPLETED,
    TeamCustodyRepository,
)
from storage.team_late_work_sql import (
    is_former_holder_in_tx,
    purge_expired_late_work_in_tx,
    select_late_work_in_tx,
)
from tests.test_step7b_team_services_withdrawal_and_custody_decide import (
    INSTALLATION,
    NOW,
    TEAM,
    _FakeClock,
    _make_full_trust_env,
)


def new_message_id() -> str:
    return str(uuid.uuid7())


def _sign_team_work_copy(
    env: Mapping[str, Any],
    clock: _FakeClock,
    sender_identity: Any,
    *,
    kind: str,
    body: Mapping[str, Any],
    agent: str,
    session: str,
    causation_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
) -> DurableDelivery:
    """Sign and verify a ``work.team`` copy frame carrying an explicit primary ``causation_id`` (C05)."""

    subject = f"ua.v1.{TEAM}.{sender_identity.runtime}.work.team"
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
    issuer = sender_identity.issuer(TEAM)
    issuer["agent"] = agent
    issuer["session"] = session
    frame = sign_frame(
        build_frame(
            kind,
            dict(body),
            audience,
            issuer=issuer,
            issued=clock.now,
            subject=subject,
            authority=authority,
            causation_id=causation_id,
        ),
        sender_identity.keys.application_key,
    )
    raw = json.dumps(frame, separators=(",", ":")).encode("utf-8")
    receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, env["ts_id"].runtime)
    verified = verify_frame(
        raw,
        arrived_on=subject,
        receiver=receiver,
        trust=env["store"],
        now=clock.now,
        replay=lambda _k: None,
        stored_at=clock.now,
    )
    admission = ReplayAdmission.from_verified(f"team~{TEAM}", verified, now=clock.now)
    return DurableDelivery(
        verified=verified,
        admission=admission,
        message=SimpleNamespace(is_acked=False),
        stored_at=clock.now,
        arrived_on=subject,
    )


def _sign_agent_primary(
    env: Mapping[str, Any],
    clock: _FakeClock,
    sender_identity: Any,
    *,
    kind: str,
    body: Mapping[str, Any],
    sender_agent: str,
    sender_session: str,
    recipient_agent: str,
    recipient_runtime: str,
    message_id: Optional[str] = None,
) -> Any:
    """Sign and verify a primary agent-addressed frame (``task.result`` or ``task.report``)."""

    channel = "control" if kind == "task.report" else "agent"
    subject = f"ua.v1.{TEAM}.{sender_identity.runtime}.work.{channel}.{recipient_agent}"
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": recipient_agent}
    issuer = sender_identity.issuer(TEAM)
    issuer["agent"] = sender_agent
    issuer["session"] = sender_session
    frame = build_frame(
        kind,
        dict(body),
        audience,
        issuer=issuer,
        issued=clock.now,
        subject=subject,
    )
    if message_id is not None:
        frame["message_id"] = message_id
    signed = sign_frame(frame, sender_identity.keys.application_key)
    raw = json.dumps(signed, separators=(",", ":")).encode("utf-8")
    receiver = Receiver(INSTALLATION, TEAM, "agent", recipient_agent, recipient_runtime)
    return verify_frame(
        raw,
        arrived_on=subject,
        receiver=receiver,
        trust=env["store"],
        now=clock.now,
        replay=lambda _k: None,
        stored_at=clock.now,
    )


async def _setup_reassigned_subtask(
    env: Mapping[str, Any],
    clock: _FakeClock,
    *,
    root_task_id: str = "root_lw1",
    task_id: str = "sub_lw1",
    from_checkpoint: Optional[dict[str, Any]] = None,
    place_sessions: bool = True,
) -> dict[str, Any]:
    """Place agents, claim ``task_id`` on ``worker_1`` (token 1), then reassign to ``worker_2`` (token 2)."""

    if place_sessions:
        await env["place_and_open_session"](
            "lead_1", host_identity=env["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env["place_and_open_session"](
            "worker_1", host_identity=env["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env["place_and_open_session"](
            "worker_2", host_identity=env["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env["place_and_open_session"](
            "worker_int", host_identity=env["w_int_id"], agent_type="Researcher", agent_role="worker", sess_id="s-wint"
        )
    await env["write_host_record"](env["w1_id"], issued_at=clock.now)
    await env["write_host_record"](env["w2_id"], issued_at=clock.now)

    lead_auth = root_task_token(
        env["gw_id"],
        team=TEAM,
        root_task_id=root_task_id,
        request_id=f"req_{root_task_id}",
        person_ref=env["alice_ref"],
        issued=clock.now,
        lifetime_seconds=3600,
    )
    await env["work_inbox"].handle_delivery(
        env["verify_to_team_work"](
            env["lead_id"],
            kind="task.request",
            body={
                "task_id": task_id,
                "target": {"kind": "pool", "id": "Researcher"},
                "work": {
                    "origin": "delegation",
                    "root_task_id": root_task_id,
                    "parent_task_id": root_task_id,
                    "reply_to": {"target": "agent", "id": "lead_1"},
                    "topology": "hub_and_spoke",
                },
                "instructions": "collect data",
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
            body={"claim_id": f"clm_{task_id}_1", "task_id": task_id, "recovered": False},
            agent="worker_1",
            session="s-w1",
        )
    )
    # Advance past worker_1's 300s + 30s connected custody window so lead can reassign.
    clock.advance(335)
    await env["write_host_record"](env["w2_id"], issued_at=clock.now)

    decision: dict[str, Any] = {"type": "reassign", "to": {"target": "agent", "agent": "worker_2"}}
    if from_checkpoint is not None:
        decision["from_checkpoint"] = dict(from_checkpoint)
    reassign_reply = await env["custody_ops"].handle(
        env["verify_svc_team_frame"](
            env["lead_id"],
            kind="custody.decide",
            body={
                "request_id": f"dec_reassign_{task_id}",
                "task_id": task_id,
                "seen_custody_token": 1,
                "decision": decision,
            },
            agent="lead_1",
            session="s-lead",
            authority=lead_auth,
        )
    )
    assert reassign_reply == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}
    return {"lead_auth": lead_auth, "task_id": task_id, "root_task_id": root_task_id}


def _make_work_ledger(tmp_path: Path, *, agent_id: str = "lead_1") -> WorkLedger:
    repo = create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=tmp_path / "ledger.sqlite3"))
    )
    return WorkLedger(repository=repo, team_id=TEAM, owner_agent_id=agent_id)


def test_former_holder_late_result_storage_non_holder_refusal_and_adopt_late_work(tmp_path: Path) -> None:
    """A3 + C05 + A5: former-holder result stored by primary message_id, emits custody.moved + ledger.fact(late_work),
    unrelated non-holder strictly refused with not_holder, and custody.decide(adopt_late_work) adopts + stops W2."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        checkpoint_ref = {
            "sha256": "a" * 43,
            "size": 128,
            "media_type": "application/json",
            "name": "cp1.json",
        }
        setup = await _setup_reassigned_subtask(env, clock, from_checkpoint=checkpoint_ref)
        lead_auth = setup["lead_auth"]

        # Verify from_checkpoint and former_holder persisted cleanly on custody row.
        row_after_reassign = env["custody_repo"].get(TEAM, "sub_lw1")
        assert row_after_reassign is not None
        assert row_after_reassign.from_checkpoint == checkpoint_ref
        former = env["custody_repo"].list_former_holders(TEAM, "sub_lw1")
        assert len(former) == 1
        assert former[0].holder_agent_id == "worker_1" and former[0].custody_token == 1

        # A5: Unrelated non-holder worker_int is STRICTLY refused with DeliveryRefused("not_holder").
        unrelated_mid = new_message_id()
        with pytest.raises(DeliveryRefused) as exc_unrelated:
            await env["work_inbox"].handle_delivery(
                _sign_team_work_copy(
                    env,
                    clock,
                    env["w_int_id"],
                    kind="task.result",
                    body={
                        "task_id": "sub_lw1",
                        "sequence": 1,
                        "outcome": {
                            "state": "completed",
                            "custody_token": 1,
                            "answer": {"form": "text", "text": "spoofed answer"},
                        },
                    },
                    agent="worker_int",
                    session="s-wint",
                    causation_id=unrelated_mid,
                )
            )
        assert exc_unrelated.value.reason == "not_holder"
        assert env["custody_repo"].list_late_work(TEAM, "sub_lw1") == []

        # A5: Former holder worker_1 attempting to spoof W2's current custody_token=2 is also refused.
        with pytest.raises(DeliveryRefused) as exc_spoof_tok:
            await env["work_inbox"].handle_delivery(
                _sign_team_work_copy(
                    env,
                    clock,
                    env["w1_id"],
                    kind="task.result",
                    body={
                        "task_id": "sub_lw1",
                        "sequence": 1,
                        "outcome": {
                            "state": "completed",
                            "custody_token": 2,
                            "answer": {"form": "text", "text": "wrong token"},
                        },
                    },
                    agent="worker_1",
                    session="s-w1",
                    causation_id=new_message_id(),
                )
            )
        assert exc_spoof_tok.value.reason == "not_holder"
        assert env["custody_repo"].list_late_work(TEAM, "sub_lw1") == []

        # Genuine former holder worker_1 delivers late task.result (custody_token=1) with primary message_id.
        primary_mid = new_message_id()
        env["js"].published.clear()
        late_delivery = _sign_team_work_copy(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_lw1",
                "sequence": 2,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Complete verified answer from worker_1"},
                },
            },
            agent="worker_1",
            session="s-w1",
            causation_id=primary_mid,
        )
        assert late_delivery.verified.frame.message_id != primary_mid
        await env["work_inbox"].handle_delivery(late_delivery)

        # Stored in team_services_late_work keyed by PRIMARY message_id (C05); never auto-adopted!
        reopened = TeamCustodyRepository(env["custody_repo"].settings)
        late_rec = reopened.get_late_work(TEAM, "sub_lw1", primary_mid)
        assert late_rec is not None
        assert late_rec.status == LATE_WORK_STATUS_PENDING
        assert late_rec.former_holder_agent_id == "worker_1"
        assert late_rec.former_custody_token == 1
        assert late_rec.copy_message_id == late_delivery.verified.frame.message_id
        assert late_rec.body["outcome"]["answer"]["text"] == "Complete verified answer from worker_1"

        row_still_open = reopened.get(TEAM, "sub_lw1")
        assert row_still_open is not None
        assert row_still_open.state == STATE_CLAIMED
        assert row_still_open.holder_agent_id == "worker_2"
        assert row_still_open.custody_token == 2

        # Emitted BOTH custody.moved to worker_1 AND ledger.fact(late_work) to lead_1 with primary_mid!
        published_frames = [json.loads(payload.decode("utf-8")) for _subj, payload, _hdrs in env["js"].published]
        moved_frames = [f for f in published_frames if f["kind"] == "custody.moved"]
        fact_frames = [f for f in published_frames if f["kind"] == "ledger.fact"]
        assert len(moved_frames) == 1
        assert moved_frames[0]["audience"]["id"] == "worker_1"
        assert moved_frames[0]["body"]["task_id"] == "sub_lw1"
        assert len(fact_frames) == 1
        assert fact_frames[0]["audience"]["id"] == "lead_1"
        assert fact_frames[0]["body"]["fact"] == {
            "type": "late_work",
            "former_holder": "worker_1",
            "message_id": primary_mid,
        }

        # Duplicate copy with same primary_mid does not duplicate late_work or ledger.fact.
        env["js"].published.clear()
        dup_copy = _sign_team_work_copy(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_lw1",
                "sequence": 2,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Complete verified answer from worker_1"},
                },
            },
            agent="worker_1",
            session="s-w1",
            causation_id=primary_mid,
        )
        await env["work_inbox"].handle_delivery(dup_copy)
        dup_frames = [json.loads(payload.decode("utf-8")) for _subj, payload, _hdrs in env["js"].published]
        assert not any(f["kind"] == "ledger.fact" for f in dup_frames)

        # Auth & validation guards on custody.decide(adopt_late_work):
        # 1) Worker cannot adopt late work -> not_allowed.
        worker_adopt = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["w2_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_adopt_worker",
                    "task_id": "sub_lw1",
                    "seen_custody_token": 2,
                    "decision": {"type": "adopt_late_work", "late_message_id": primary_mid, "stop_current": True},
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        assert worker_adopt["outcome"] == "not_allowed"

        # 2) Wrong root_task authority -> not_own_request.
        wrong_auth = root_task_token(
            env["gw_id"],
            team=TEAM,
            root_task_id="other_root",
            request_id="req_other",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        wrong_root_reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_adopt_wrong_root",
                    "task_id": "sub_lw1",
                    "seen_custody_token": 2,
                    "decision": {"type": "adopt_late_work", "late_message_id": primary_mid, "stop_current": True},
                },
                agent="lead_1",
                session="s-lead",
                authority=wrong_auth,
            )
        )
        assert wrong_root_reply["outcome"] == "not_own_request"

        # 3) Stale custody_token -> stale_custody.
        stale_reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_adopt_stale",
                    "task_id": "sub_lw1",
                    "seen_custody_token": 1,
                    "decision": {"type": "adopt_late_work", "late_message_id": primary_mid, "stop_current": True},
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert stale_reply["outcome"] == "stale_custody"
        assert stale_reply["current_custody_token"] == 2

        # 4) Unknown late_message_id -> late_work_not_found.
        missing_reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_adopt_missing",
                    "task_id": "sub_lw1",
                    "seen_custody_token": 2,
                    "decision": {
                        "type": "adopt_late_work",
                        "late_message_id": new_message_id(),
                        "stop_current": True,
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert missing_reply["outcome"] == "late_work_not_found"

        # 5) Valid adopt_late_work(stop_current=True) adopts W1's result and stops current holder W2!
        env["js"].published.clear()
        adopt_frame = env["verify_svc_team_frame"](
            env["lead_id"],
            kind="custody.decide",
            body={
                "request_id": "dec_adopt_ok",
                "task_id": "sub_lw1",
                "seen_custody_token": 2,
                "decision": {
                    "type": "adopt_late_work",
                    "late_message_id": primary_mid,
                    "stop_current": True,
                },
            },
            agent="lead_1",
            session="s-lead",
            authority=lead_auth,
        )
        adopt_reply = await env["custody_ops"].handle(adopt_frame)
        assert adopt_reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}

        # Retry with the same request_id returns stored CommandOutcome idempotently without re-emitting frames.
        adopt_frames = [json.loads(payload.decode("utf-8")) for _subj, payload, _hdrs in env["js"].published]
        stop_frames = [
            f for f in adopt_frames if f["kind"] == "task.stop" and f["audience"]["target"] == "agent"
        ]
        moved_w2_frames = [f for f in adopt_frames if f["kind"] == "custody.moved"]
        assert len(stop_frames) == 1
        assert stop_frames[0]["audience"]["id"] == "worker_2"
        assert stop_frames[0]["body"]["task_id"] == "sub_lw1"
        assert len(moved_w2_frames) == 1
        assert moved_w2_frames[0]["audience"]["id"] == "worker_2"
        assert moved_w2_frames[0]["body"]["reason"] == "adopted_elsewhere"

        env["js"].published.clear()
        retry_reply = await env["custody_ops"].handle(adopt_frame)
        assert retry_reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}
        assert env["js"].published == []

        # Final durable state checks:
        final_row = env["custody_repo"].get(TEAM, "sub_lw1")
        assert final_row is not None
        assert final_row.state == STATE_COMPLETED
        assert final_row.holder_agent_id == "worker_1"
        assert final_row.custody_token == 3
        assert final_row.authority_token_json is None
        adopted_late = env["custody_repo"].get_late_work(TEAM, "sub_lw1", primary_mid)
        assert adopted_late is not None
        assert adopted_late.status == LATE_WORK_STATUS_ADOPTED
        assert adopted_late.decided_by == "lead_1"

    asyncio.run(_run())


def test_reassign_custody_window_open_and_gateway_override_with_checkpoint(tmp_path: Path) -> None:
    """A3: reassign enforces custody_window_open until gateway override with warning_shown='both_holders_may_act'."""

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
            root_task_id="root_ov1",
            request_id="req_ov1",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_ov1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_ov1",
                        "parent_task_id": "root_ov1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "work",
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
                body={"claim_id": "clm_ov1", "task_id": "sub_ov1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )

        cp = {
            "sha256": "b" * 43,
            "size": 256,
            "media_type": "application/json",
            "name": "v1.json",
        }
        # Lead reassign while window open is refused with custody_window_open.
        reply_open = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_ov_open",
                    "task_id": "sub_ov1",
                    "seen_custody_token": 1,
                    "decision": {
                        "type": "reassign",
                        "to": {"target": "agent", "agent": "worker_2"},
                        "from_checkpoint": cp,
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert reply_open["outcome"] == "custody_window_open"
        assert "window_ends_at" in reply_open

        # Gateway override with Alice's command token + warning_shown='both_holders_may_act' succeeds immediately!
        alice_cmd = command_token(
            env["gw_id"],
            team=TEAM,
            command_id="dec_ov_gw",
            person_ref=env["alice_ref"],
            issued=clock.now,
        )
        reply_gw = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["gw_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_ov_gw",
                    "task_id": "sub_ov1",
                    "seen_custody_token": 1,
                    "decision": {
                        "type": "reassign",
                        "to": {"target": "agent", "agent": "worker_2"},
                        "from_checkpoint": cp,
                    },
                    "override": {"warning_shown": "both_holders_may_act"},
                },
                authority=alice_cmd,
            )
        )
        assert reply_gw == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}
        updated = env["custody_repo"].get(TEAM, "sub_ov1")
        assert updated is not None and updated.from_checkpoint == cp
        assert env["custody_repo"].is_former_holder(TEAM, "sub_ov1", "worker_1", outcome_custody_token=1)

    asyncio.run(_run())


def test_requester_late_work_dedupe_report_non_adoptable_local_block_and_7d_abandonment(tmp_path: Path) -> None:
    """C05 + A5: primary task.result dedupes with ledger.fact(late_work), former-holder task.report is
    non-adoptable (stand-in only), local merge/drop blocks later adopt, and >7d abandonment sets aside."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    ledger = _make_work_ledger(tmp_path, agent_id="lead_1")

    async def _run() -> None:
        setup = await _setup_reassigned_subtask(env, clock, root_task_id="root_req1", task_id="sub_req1")
        lead_auth = setup["lead_auth"]

        # Create root task + subtask stand-in S1 in lead's WorkLedger.
        ledger.register_task(
            task_id="root_req1",
            root_task_id="root_req1",
            intent_text="Investigate vendor pricing",
            durable=True,
        )
        sub_lbl = ledger.allocate_label(
            task_id="root_req1",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_req1",
            summary="Gather pricing sheet",
            metadata={
                "holder": "worker_2",
                "custody_token": 2,
                "last_heard_at": clock.now.isoformat(),
            },
            durable=True,
        )
        assert sub_lbl.label == "S1"

        # 1) Unrelated non-holder worker_int sending primary task.result or task.report is REFUSED (A5).
        unrelated_result = _sign_agent_primary(
            env,
            clock,
            env["w_int_id"],
            kind="task.result",
            body={
                "task_id": "sub_req1",
                "sequence": 1,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "spoof"}},
            },
            sender_agent="worker_int",
            sender_session="s-wint",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
        )
        dec_unrelated = handle_requester_late_work_arrival(
            work_ledger=ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_req1",
            sender_agent_id="worker_int",
            kind="task.result",
            verified=unrelated_result,
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert dec_unrelated.action == "refuse_not_holder"

        # 2) Former holder worker_1 sends primary task.result (M1) AND ledger.fact(late_work, M1) arrives ->
        #    both dedupe onto ONE adoptable=True entry keyed by M1!
        primary_mid = new_message_id()
        fact_changes = build_ledger_effect_changes(
            "ledger.fact",
            {
                "fact_id": f"late_work:sub_req1:{primary_mid}",
                "task_id": "sub_req1",
                "fact": {"type": "late_work", "former_holder": "worker_1", "message_id": primary_mid},
            },
            event_id=f"fact:{primary_mid}",
            task_id="root_req1",
            now=clock.now.isoformat(),
        )
        ledger.apply_changes(fact_changes)

        primary_result = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_req1",
                "sequence": 2,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Pricing table from former holder worker_1"},
                },
            },
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=primary_mid,
        )
        dec_res = handle_requester_late_work_arrival(
            work_ledger=ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_req1",
            sender_agent_id="worker_1",
            kind="task.result",
            verified=primary_result,
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert dec_res.action == "recorded_late_work"
        assert dec_res.message_id == primary_mid

        # 3) Former holder worker_1 also sends a late task.report (R1) -> recorded on stand-in ONLY with adoptable=False!
        report_mid = new_message_id()
        late_report = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.report",
            body={
                "report_id": "rep_late_1",
                "task_id": "sub_req1",
                "sequence": 1,
                "for_person": False,
                "summary": "Extra vendor notes from worker_1",
                "kind": {"type": "notice", "urgency": "normal", "text": "Notes"},
            },
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=report_mid,
        )
        dec_rep = handle_requester_late_work_arrival(
            work_ledger=ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_req1",
            sender_agent_id="worker_1",
            kind="task.report",
            verified=late_report,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert dec_rep.action == "recorded_late_work"
        assert env["custody_repo"].list_late_work(TEAM, "sub_req1") == []

        lbl_now = ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK, record_id="sub_req1", task_id="root_req1"
        )
        assert lbl_now is not None
        late_items = {item["message_id"]: item for item in (lbl_now.metadata or {}).get("late_work", [])}
        assert set(late_items.keys()) == {primary_mid, report_mid}
        assert late_items[primary_mid]["adoptable"] is True
        assert late_items[primary_mid]["answer_preview"] == "Pricing table from former holder worker_1"
        assert late_items[report_mid]["adoptable"] is False
        assert late_items[report_mid]["kind"] == "task.report"

        # Build a lightweight lead agent backed by our real WorkLedger + CustodyOperations.
        calls: list[dict[str, Any]] = []

        async def _fake_ask_team_dispatch(kind: str, body: dict[str, Any], *, authority: Any = None, timeout: Any = None) -> dict[str, Any]:
            calls.append({"kind": kind, "body": body})
            return await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["lead_id"],
                    kind=kind,
                    body=body,
                    agent="lead_1",
                    session="s-lead",
                    authority=authority,
                )
            )

        lead_agent = SimpleNamespace(
            id="lead_1",
            agent_id="lead_1",
            team_id=TEAM,
            is_team_lead=True,
            _work_ledger=ledger,
            _active_task_id="root_req1",
            _active_root_task_id="root_req1",
            _protocol1_authority_by_root={"root_req1": lead_auth},
            _ask_team_fn=_fake_ask_team_dispatch,
            task_manager=SimpleNamespace(
                runtime_state_store=ledger._repository,
                get_current_task_id=lambda: "root_req1",
                get_task_info=lambda tid: SimpleNamespace(
                    task_id=tid,
                    root_task_id="root_req1",
                    metadata={"protocol1_authority": lead_auth},
                ),
            ),
        )

        # C05: Adopting the non-adoptable task.report is refused locally without calling svc.team.
        rep_adopt = await decide_late_work_control(
            lead_agent,
            subtask_ref="S1",
            late_message_id=report_mid,
            action="adopt",
            root_task_id="root_req1",
            authority=lead_auth,
        )
        assert rep_adopt["outcome"] == "not_adoptable"
        assert calls == []

        # Merging the task.report locally succeeds.
        rep_merge = await decide_late_work_control(
            lead_agent,
            subtask_ref="S1",
            late_message_id=report_mid,
            action="merge",
            note="Merged extra vendor notes",
            root_task_id="root_req1",
            authority=lead_auth,
        )
        assert rep_merge["outcome"] == "ok" and rep_merge["status"] == "merged"

        # C05: Dropping primary_mid locally blocks any later local adopt without calling svc.team!
        drop_res = await decide_late_work_control(
            lead_agent,
            subtask_ref="S1",
            late_message_id=primary_mid,
            action="drop",
            note="Current worker is further along",
            root_task_id="root_req1",
            authority=lead_auth,
        )
        assert drop_res["outcome"] == "ok" and drop_res["status"] == "dropped"

        adopt_after_drop = await decide_late_work_control(
            lead_agent,
            subtask_ref="S1",
            late_message_id=primary_mid,
            action="adopt",
            root_task_id="root_req1",
            authority=lead_auth,
        )
        assert adopt_after_drop["outcome"] == "already_resolved"
        assert calls == []

        # 4) >7-day abandonment: arrival after 8 days sets aside with factual notice and does not auto-adopt!
        abandoned_mid = new_message_id()
        very_late_result = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_req1",
                "sequence": 3,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Arrived 8 days late"},
                },
            },
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=abandoned_mid,
        )
        clock.advance(8 * 86400)
        dec_abandoned = handle_requester_late_work_arrival(
            work_ledger=ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_req1",
            sender_agent_id="worker_1",
            kind="task.result",
            verified=very_late_result,
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert dec_abandoned.action == "abandoned_set_aside"
        lbl_abandoned = ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK, record_id="sub_req1", task_id="root_req1"
        )
        assert lbl_abandoned is not None
        assert lbl_abandoned.state == STANDIN_STATE_ABANDONED
        ab_items = {item["message_id"]: item for item in (lbl_abandoned.metadata or {}).get("late_work", [])}
        assert ab_items[abandoned_mid]["status"] == "set_aside"
        assert ab_items[abandoned_mid]["adoptable"] is False
        ab_event = ledger.get_event_by_id(f"late_work_abandoned:sub_req1:{abandoned_mid}")
        assert ab_event is not None
        assert "7-day abandonment" in ab_event.summary

    asyncio.run(_run())


def test_fn_custody_catalog_and_tools_with_short_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A3: fn:custody is classified in team_lead_runtime and tools resolve S1, attach checkpoint, and adopt."""

    catalog = load_catalog()
    assert "fn:custody" in catalog.tools
    tool_entry = catalog.tools["fn:custody"]
    assert "team_lead_runtime" in tool_entry.tool_sets
    assert catalog.functions["reassign_subtask_custody"].tool_id == "fn:custody"
    assert catalog.functions["reassign_subtask_custody"].level.value == "write"
    assert catalog.functions["decide_late_work"].tool_id == "fn:custody"
    assert catalog.functions["decide_late_work"].level.value == "write"

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    ledger = _make_work_ledger(tmp_path, agent_id="lead_1")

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
            root_task_id="root_tool1",
            request_id="req_tool1",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_tool1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_tool1",
                        "parent_task_id": "root_tool1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "analyze logs",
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
                body={"claim_id": "clm_tool1", "task_id": "sub_tool1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        clock.advance(335)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)

        # Populate WorkLedger with root task + S1 carrying checkpoint_ref + custody_token=1.
        cp = {
            "sha256": "c" * 43,
            "size": 512,
            "media_type": "application/json",
            "name": "latest.json",
        }
        ledger.register_task(
            task_id="root_tool1",
            root_task_id="root_tool1",
            intent_text="Analyze logs",
            durable=True,
        )
        ledger.allocate_label(
            task_id="root_tool1",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_tool1",
            summary="Parse error logs",
            metadata={
                "holder": "worker_1",
                "custody_token": 1,
                "last_heard_at": clock.now.isoformat(),
            },
            durable=True,
        )
        ledger.apply_changes(
            build_ledger_effect_changes(
                "task.progress",
                {
                    "task_id": "sub_tool1",
                    "sequence": 1,
                    "custody_token": 1,
                    "state": "working",
                    "summary": "Halfway through logs",
                    "checkpoint": cp,
                },
                event_id="prog:sub_tool1:1",
                task_id="root_tool1",
                now=clock.now.isoformat(),
            )
        )

        # Patch ask_team inside protocol1_late_work to route directly to real CustodyOperations.
        async def _routed_ask_team(
            _agent: Any,
            kind: str,
            body: Mapping[str, Any],
            *,
            authority: Optional[Mapping[str, Any]] = None,
            timeout: Optional[float] = None,
        ) -> dict[str, Any]:
            _ = timeout
            return await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["lead_id"],
                    kind=kind,
                    body=body,
                    agent="lead_1",
                    session="s-lead",
                    authority=authority,
                )
            )

        monkeypatch.setattr("custom_agents.protocol1_late_work.ask_team", _routed_ask_team)

        lead_agent = SimpleNamespace(
            id="lead_1",
            agent_id="lead_1",
            team_id=TEAM,
            is_team_lead=True,
            _work_ledger=ledger,
            _active_task_id="root_tool1",
            _active_root_task_id="root_tool1",
            _protocol1_authority_by_root={"root_tool1": lead_auth},
            task_manager=SimpleNamespace(
                runtime_state_store=ledger._repository,
                get_current_task_id=lambda: "root_tool1",
                get_task_info=lambda tid: SimpleNamespace(
                    task_id=tid,
                    root_task_id="root_tool1",
                    metadata={"protocol1_authority": lead_auth},
                ),
            ),
        )
        # Ensure lead_request_controls helpers recognize our test lead_agent.
        monkeypatch.setattr("custom_agents.protocol1_late_work._require_lead_agent", lambda _a, _k: None)
        monkeypatch.setattr("custom_agents.protocol1_late_work._active_bound_root_task_id", lambda _a: "root_tool1")
        monkeypatch.setattr("custom_agents.protocol1_late_work._require_matches_active_turn_root", lambda _a, **_kw: None)
        monkeypatch.setattr("custom_agents.protocol1_late_work._resolve_root_task_authority", lambda _a, **_kw: lead_auth)

        set_agent_ref(lead_agent)  # type: ignore[arg-type]
        try:
            # 1) Call Strands tool reassign_subtask_custody using short label "S1"!
            raw_reassign = await reassign_subtask_custody(subtask_id="S1", to_agent="worker_2")
            res_reassign = json.loads(raw_reassign)
            assert res_reassign == {"outcome": "ok", "custody_token": 2, "holder": "worker_2"}

            # Verify from_checkpoint was pulled automatically from S1's stand-in and persisted on custody row!
            cust_row = env["custody_repo"].get(TEAM, "sub_tool1")
            assert cust_row is not None and cust_row.from_checkpoint == cp

            # 2) Now former holder worker_1 sends late task.result -> stored in team_services_late_work.
            late_mid = new_message_id()
            await env["work_inbox"].handle_delivery(
                _sign_team_work_copy(
                    env,
                    clock,
                    env["w1_id"],
                    kind="task.result",
                    body={
                        "task_id": "sub_tool1",
                        "sequence": 2,
                        "outcome": {
                            "state": "completed",
                            "custody_token": 1,
                            "answer": {"form": "text", "text": "Finished log analysis"},
                        },
                    },
                    agent="worker_1",
                    session="s-w1",
                    causation_id=late_mid,
                )
            )
            ledger.record_standin_late_work(
                parent_task_id="root_tool1",
                subtask_id="sub_tool1",
                message_id=late_mid,
                former_holder="worker_1",
                kind="task.result",
                adoptable=True,
                now=clock.now,
            )

            # 3) Call Strands tool decide_late_work(subtask_id="S1", action="adopt")!
            raw_adopt = await decide_late_work(
                subtask_id="S1",
                late_message_id=late_mid,
                action="adopt",
                stop_current=True,
            )
            res_adopt = json.loads(raw_adopt)
            assert res_adopt == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}

            # Stand-in resolved and late work marked adopted!
            lbl_final = ledger.get_label_by_record_id(
                label_kind=LABEL_KIND_SUBTASK, record_id="sub_tool1", task_id="root_tool1"
            )
            assert lbl_final is not None
            assert lbl_final.state == STANDIN_STATE_RESOLVED
            assert (lbl_final.metadata or {}).get("adopted_late_message_id") == late_mid
        finally:
            set_agent_ref(None)

    asyncio.run(_run())


def test_late_work_retention_pruning_sqlite_and_postgres_sql(tmp_path: Path) -> None:
    """C05: purge_expired_late_work prunes expired rows on SQLite via maintain() and emits valid PG FOR UPDATE SQL."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        await _setup_reassigned_subtask(env, clock, root_task_id="root_pr1", task_id="sub_pr1")
        mid_old = new_message_id()
        await env["work_inbox"].handle_delivery(
            _sign_team_work_copy(
                env,
                clock,
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_pr1",
                    "sequence": 1,
                    "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "old"}},
                },
                agent="worker_1",
                session="s-w1",
                causation_id=mid_old,
            )
        )
        assert env["custody_repo"].get_late_work(TEAM, "sub_pr1", mid_old) is not None
        assert len(env["custody_repo"].list_former_holders(TEAM, "sub_pr1")) == 1

        # Advance 15 days -> late_work (14d retention) pruned, former_holders (30d retention) kept.
        clock.advance(15 * 86400)
        late_pruned, former_pruned = await env["custody_svc"].purge_expired_late_work(now=clock.now)
        assert late_pruned == 1
        assert former_pruned == 0
        assert env["custody_repo"].get_late_work(TEAM, "sub_pr1", mid_old) is None
        assert len(env["custody_repo"].list_former_holders(TEAM, "sub_pr1")) == 1

        # Advance another 20 days (total 35d) -> former_holders pruned during maintain().
        clock.advance(20 * 86400)
        await env["custody_svc"].maintain()
        assert env["custody_repo"].list_former_holders(TEAM, "sub_pr1") == []

    asyncio.run(_run())

    # Verify PostgreSQL dialect generates %s placeholders and FOR UPDATE locks cleanly.
    executed: list[tuple[str, tuple[Any, ...]]] = []

    class _FakeCursor:
        rowcount = 0

        def fetchone(self) -> Any:
            return None

    class _FakePgConn:
        def execute(self, sql: str, params: tuple[Any, ...] = ()) -> _FakeCursor:
            executed.append((sql, params))
            return _FakeCursor()

    pg_conn = _FakePgConn()
    is_former_holder_in_tx(
        pg_conn, POSTGRES, team_id=TEAM, task_id="t1", agent_id="w1", outcome_custody_token=1, for_update=True
    )
    select_late_work_in_tx(pg_conn, POSTGRES, team_id=TEAM, task_id="t1", message_id="m1", for_update=True)
    purge_expired_late_work_in_tx(pg_conn, POSTGRES, team_id=TEAM, now=NOW)
    assert any("FOR UPDATE" in sql and "%s" in sql for sql, _ in executed[:2])
    assert all("?" not in sql for sql, _ in executed)
    # R1 #4: retention delete order is #2 (team_services_task_former_holders) before #3 (team_services_late_work).
    delete_sqls = [sql for sql, _ in executed if "DELETE FROM" in sql]
    assert len(delete_sqls) == 2
    assert "team_services_task_former_holders" in delete_sqls[0]
    assert "team_services_late_work" in delete_sqls[1]
    # Verify idx_team_services_late_work_retention indexes (team_id, received_at).
    with env["custody_repo"]._connect() as conn:
        idx_cols = [
            row[2]
            for row in conn.execute("PRAGMA index_info(idx_team_services_late_work_retention)").fetchall()
        ]
    assert idx_cols == ["team_id", "received_at"]


def test_c34_c37_adopt_delivers_single_team_services_frame_through_real_bridge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C34 + C37: adopting late work uses team_services' durable signed task.result as the SINGLE
    delivery path through the real build_agent_protocol1_work_bridge pipeline, preserving full
    answer + assumptions + intent_version + steering_seen, firing on_admitted once, deduplicating
    redelivery, closing relays, and ignoring W2's later cancelled task.result."""

    from custom_agents.deferred_message_runtime import DeferredInboxOwner, DeferredMessageInbox
    from custom_agents.protocol1_work import build_agent_protocol1_work_bridge
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import ProgressState
    from storage.delegated_task_repository import DelegatedTaskRepository
    from storage.protocol1_replay_ledger import ReplayStatus

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    storage_settings = env["custody_repo"].settings
    rt_repo = create_runtime_state_repository(storage_settings)
    ledger = WorkLedger(repository=rt_repo, team_id=TEAM, owner_agent_id="lead_1")
    delegated_repo = DelegatedTaskRepository(storage_settings)
    deferred_inbox = DeferredMessageInbox(
        repository=rt_repo,
        owner=DeferredInboxOwner(
            agent_id="lead_1",
            agent_name="TeamLead",
            team_id=TEAM,
            named_agent_type="TeamArchitect",
        ),
        is_execution_cancelled=lambda _tid: False,
        logger=logging.getLogger(__name__),
    )

    async def _run() -> None:
        setup = await _setup_reassigned_subtask(env, clock, root_task_id="root_c34", task_id="sub_c34")
        lead_auth = setup["lead_auth"]

        # Seed open delegated record + WorkLedger root & S1.
        delegated_repo.record_published(
            team_id=TEAM,
            task_id="sub_c34",
            parent_task_id="root_c34",
            root_task_id="root_c34",
            requester_agent_id="lead_1",
            named_agent_type="Researcher",
            target_agent_name=None,
            publish_sequence=1,
        )
        ledger.register_task(
            task_id="root_c34",
            root_task_id="root_c34",
            intent_text="Produce full audit report",
            durable=True,
        )
        ledger.allocate_label(
            task_id="root_c34",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_c34",
            summary="Collect full vendor audit",
            metadata={
                "holder": "worker_2",
                "custody_token": 2,
                "former_holders": ["worker_1"],
                "last_heard_at": clock.now.isoformat(),
            },
            durable=True,
        )

        # W1 submits a 1,200-char late task.result with assumptions, intent_version, steering_seen.
        full_answer = "FULL_AUDIT_RESULT::" + ("X" * 1180) + "::END"
        assert len(full_answer) > 1000
        late_mid = new_message_id()
        w1_assumptions = [
            {
                "assumption_id": "asmp_c37_1",
                "text": "Used Q4 tax rate table",
                "affects": ["Final tax column"],
            }
        ]
        w1_body = {
            "task_id": "sub_c34",
            "sequence": 2,
            "summary": "Completed full audit",
            "intent_version": 2,
            "steering_seen": "steer_prev_1",
            "assumptions": w1_assumptions,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": full_answer},
            },
        }
        await env["work_inbox"].handle_delivery(
            _sign_team_work_copy(
                env,
                clock,
                env["w1_id"],
                kind="task.result",
                body=w1_body,
                agent="worker_1",
                session="s-w1",
                causation_id=late_mid,
            )
        )

        # Build a REAL production AgentProtocol1WorkBridge via build_agent_protocol1_work_bridge
        # with ZERO nonexistent production attributes stubbed on the agent.
        wakes: list[int] = []
        closed_relays: list[tuple[str, str]] = []

        async def _spy_close_relays(*, bridge: Any, subtask_id: str, reason: str) -> int:
            _ = bridge
            closed_relays.append((subtask_id, reason))
            return 1

        async def _spy_deliver_waits(**_kw: Any) -> int:
            return 0

        monkeypatch.setattr("custom_agents.worker_mediation.close_open_relays_for_subtask", _spy_close_relays)
        monkeypatch.setattr(
            "custom_agents.worker_mediation.deliver_coordination_waits_for_subtask", _spy_deliver_waits
        )

        async def _routed_ask_team(
            _agent: Any,
            kind: str,
            body: Mapping[str, Any],
            *,
            authority: Optional[Mapping[str, Any]] = None,
            timeout: Optional[float] = None,
        ) -> dict[str, Any]:
            _ = timeout
            return await env["custody_ops"].handle(
                env["verify_svc_team_frame"](
                    env["lead_id"],
                    kind=kind,
                    body=body,
                    agent="lead_1",
                    session="s-lead",
                    authority=authority,
                )
            )

        monkeypatch.setattr("custom_agents.protocol1_late_work.ask_team", _routed_ask_team)
        monkeypatch.setattr("custom_agents.protocol1_late_work._require_lead_agent", lambda _a, _k: None)
        monkeypatch.setattr("custom_agents.protocol1_late_work._active_bound_root_task_id", lambda _a: "root_c34")
        monkeypatch.setattr(
            "custom_agents.protocol1_late_work._require_matches_active_turn_root", lambda _a, **_kw: None
        )
        monkeypatch.setattr(
            "custom_agents.protocol1_late_work._resolve_root_task_authority", lambda _a, **_kw: lead_auth
        )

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
            _work_ledger=ledger,
            deferred_inbox=deferred_inbox,
            _logger=logging.getLogger("test.lead_1"),
            _running_turns={},
            _stop_reasons_by_task_id={},
            _stop_reply_owner_counts={},
            _processed_task_steering_ids=set(),
            _pending_proactive_task_steering={},
            _consumed_task_steering_ids={},
            _guidance_pass_on_failures={},
            _interrupted_turn_sessions={},
            _pending_interrupt_responses={},
            paused=False,
            _should_exit=asyncio.Event(),
            main_lane_busy=False,
            task_manager=SimpleNamespace(
                runtime_state_store=rt_repo,
                storage_settings=storage_settings,
                get_current_task_id=lambda: "root_c34",
                get_task_info=lambda tid: SimpleNamespace(
                    task_id=tid,
                    root_task_id="root_c34",
                    state=ProgressState.IN_PROGRESS,
                    metadata={"protocol1_authority": lead_auth},
                ),
                get_parent_task_id=lambda tid: "root_c34" if tid == "sub_c34" else None,
                is_execution_cancelled=lambda _tid: False,
                is_terminal_state=lambda st: st
                in {ProgressState.COMPLETED, ProgressState.FAILED, ProgressState.CANCELLED, ProgressState.PARTIAL},
                is_locally_executable_task=lambda tid: tid in {"root_c34", "sub_c34"},
            ),
        )
        lead_bridge = build_agent_protocol1_work_bridge(
            lead_agent,
            lead_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: wakes.append(1),
            emit_claim_on_admit=False,
            clock=lambda: clock.now,
        )
        lead_agent._protocol1_work_bridge = lead_bridge

        # First, W1's primary late result arrives on lead's real inbox bridge -> recorded as late work (not admitted).
        primary_w1 = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body=w1_body,
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=late_mid,
        )
        primary_w1_delivery = DurableDelivery(
            verified=primary_w1,
            admission=ReplayAdmission.from_verified(f"agent:{TEAM}:lead_1", primary_w1, now=clock.now),
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=f"ua.v1.work.{TEAM}.p0.agent.lead_1.inbox",
        )
        await lead_bridge.handle_inbox_delivery(primary_w1_delivery)
        assert len(deferred_inbox) == 0
        assert wakes == []

        # Lead adopts W1's late result via custody.decide(adopt_late_work).
        # decide_late_work_control resolves the stand-in ONLY; team_services' signed task.result is the sole delivery.
        env["js"].published.clear()
        adopt_reply = await decide_late_work_control(
            lead_agent,
            subtask_ref="S1",
            late_message_id=late_mid,
            action="adopt",
            stop_current=True,
            root_task_id="root_c34",
            authority=lead_auth,
        )
        assert adopt_reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}
        assert len(deferred_inbox) == 0
        assert wakes == []

        # 1) Verify team_services emitted signed adopted task.result preserving full answer,
        #    assumptions, intent_version, steering_seen, and updated custody_token=3.
        ts_published = [
            (subj, data, json.loads(data.decode("utf-8")))
            for subj, data, _ in env["js"].published
            if json.loads(data.decode("utf-8")).get("kind") == "task.result"
            and json.loads(data.decode("utf-8")).get("audience", {}).get("id") == "lead_1"
        ]
        assert len(ts_published) == 1
        ts_subj, ts_bytes, ts_dict = ts_published[0]
        assert ts_dict["body"]["outcome"]["answer"]["text"] == full_answer
        assert ts_dict["body"]["outcome"]["custody_token"] == 3
        assert ts_dict["body"]["assumptions"] == w1_assumptions
        assert ts_dict["body"]["intent_version"] == 2
        assert ts_dict["body"]["steering_seen"] == "steer_prev_1"

        # 2) Feed the REAL team_services signed adopted task.result frame through lead_bridge.handle_inbox_delivery!
        ts_verified = verify_frame(
            ts_bytes,
            arrived_on=ts_subj,
            receiver=Receiver(
                installation=INSTALLATION,
                team=TEAM,
                target="agent",
                id="lead_1",
                runtime=env["lead_id"].runtime,
            ),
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
        first_status = await lead_bridge.handle_inbox_delivery(ts_delivery)
        assert first_status is ReplayStatus.NEW

        # Lead's deferred_inbox received the FULL 1,200-char answer ONCE with parent_task_id="root_c34"
        # and adopted former holder identity, on_admitted fired ONCE, and open relays were closed!
        assert len(deferred_inbox) == 1
        admitted_env = deferred_inbox.messages[0]
        assert isinstance(admitted_env.msg_content, Task)
        assert admitted_env.msg_content.task_id == "sub_c34"
        assert admitted_env.msg_content.parent_task_id == "root_c34"
        assert admitted_env.msg_header.from_agent_id == "worker_1"
        assert admitted_env.msg_content.answer is not None
        assert admitted_env.msg_content.answer.answer == full_answer
        assert wakes == [1]
        assert closed_relays == [("sub_c34", "request_ended")]

        # 3) Redelivering the exact same team_services adopted task.result frame returns DUPLICATE!
        dup_status = await lead_bridge.handle_inbox_delivery(ts_delivery)
        assert dup_status is ReplayStatus.DUPLICATE
        assert len(deferred_inbox) == 1
        assert wakes == [1]

        # 4) W2 (displaced by adoption + task.stop) now sends a cancelled task.result:
        #    neither team_services_late_work nor the stand-in adds a second late item,
        #    and feeding W2's cancelled primary through lead_bridge admits nothing!
        w2_cancel_mid = new_message_id()
        await env["work_inbox"].handle_delivery(
            _sign_team_work_copy(
                env,
                clock,
                env["w2_id"],
                kind="task.result",
                body={
                    "task_id": "sub_c34",
                    "sequence": 1,
                    "outcome": {"state": "cancelled", "custody_token": 2, "reason": "stopped"},
                },
                agent="worker_2",
                session="s-w2",
                causation_id=w2_cancel_mid,
            )
        )
        assert len(env["custody_repo"].list_late_work(TEAM, "sub_c34")) == 1

        w2_cancel_primary = _sign_agent_primary(
            env,
            clock,
            env["w2_id"],
            kind="task.result",
            body={
                "task_id": "sub_c34",
                "sequence": 1,
                "outcome": {"state": "cancelled", "custody_token": 2, "reason": "stopped"},
            },
            sender_agent="worker_2",
            sender_session="s-w2",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=w2_cancel_mid,
        )
        w2_cancel_delivery = DurableDelivery(
            verified=w2_cancel_primary,
            admission=ReplayAdmission.from_verified(f"agent:{TEAM}:lead_1", w2_cancel_primary, now=clock.now),
            message=SimpleNamespace(is_acked=False),
            stored_at=clock.now,
            arrived_on=f"ua.v1.work.{TEAM}.p0.agent.lead_1.inbox",
        )
        await lead_bridge.handle_inbox_delivery(w2_cancel_delivery)
        assert len(deferred_inbox) == 1
        assert wakes == [1]
        lbl_after = ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK, record_id="sub_c34", task_id="root_c34"
        )
        assert lbl_after is not None
        assert len((lbl_after.metadata or {}).get("late_work", [])) == 1

    asyncio.run(_run())


def test_c35_adopt_late_work_stop_current_false_still_sends_custody_moved(tmp_path: Path) -> None:
    """C35: with stop_current=False, team_services STILL queues custody.moved(adopted_elsewhere) to W2
    (closing its Decision 51 outward-action window) while omitting task.stop."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        setup = await _setup_reassigned_subtask(env, clock, root_task_id="root_c35", task_id="sub_c35")
        lead_auth = setup["lead_auth"]
        late_mid = new_message_id()
        await env["work_inbox"].handle_delivery(
            _sign_team_work_copy(
                env,
                clock,
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_c35",
                    "sequence": 2,
                    "outcome": {
                        "state": "completed",
                        "custody_token": 1,
                        "answer": {"form": "text", "text": "Adopted with stop_current=False"},
                    },
                },
                agent="worker_1",
                session="s-w1",
                causation_id=late_mid,
            )
        )

        env["js"].published.clear()
        reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_adopt_no_stop",
                    "task_id": "sub_c35",
                    "seen_custody_token": 2,
                    "decision": {
                        "type": "adopt_late_work",
                        "late_message_id": late_mid,
                        "stop_current": False,
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert reply == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}
        published = [json.loads(data.decode("utf-8")) for _, data, _ in env["js"].published]
        moved_w2 = [
            f
            for f in published
            if f["kind"] == "custody.moved" and f["audience"].get("id") == "worker_2"
        ]
        stop_w2 = [
            f
            for f in published
            if f["kind"] == "task.stop" and f["audience"].get("id") == "worker_2"
        ]
        assert len(moved_w2) == 1
        assert moved_w2[0]["body"]["reason"] == "adopted_elsewhere"
        assert stop_w2 == []

    asyncio.run(_run())


def test_c36_abandonment_uses_shared_evaluate_standin_state_rule(tmp_path: Path) -> None:
    """C36: late-work abandonment matches evaluate_standin_state (uses last_heard_at -> delegated_at -> created_at,
    not stale unreachable_since when holder was heard from recently)."""

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    ledger = _make_work_ledger(tmp_path, agent_id="lead_1")

    async def _run() -> None:
        await _setup_reassigned_subtask(env, clock, root_task_id="root_c36", task_id="sub_c36")
        ledger.register_task(task_id="root_c36", root_task_id="root_c36", durable=True)
        # Case A: unreachable_since is 8 days old, BUT last_heard_at is 1 hour ago -> NOT abandoned!
        stale_unreach = clock.now - timedelta(days=8)
        recent_heard = clock.now - timedelta(hours=1)
        ledger.allocate_label(
            task_id="root_c36",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_c36",
            summary="Active after recovery",
            metadata={
                "holder": "worker_2",
                "custody_token": 2,
                "former_holders": ["worker_1"],
                "unreachable_since": stale_unreach.isoformat(),
                "last_heard_at": recent_heard.isoformat(),
            },
            durable=True,
        )
        mid_a = new_message_id()
        res_a = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_c36",
                "sequence": 2,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Late A"}},
            },
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=mid_a,
        )
        dec_a = handle_requester_late_work_arrival(
            work_ledger=ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_c36",
            sender_agent_id="worker_1",
            kind="task.result",
            verified=res_a,
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert dec_a.action == "recorded_late_work"

        # Case B: no last_heard_at, delegated_at is 8 days ago -> abandoned by shared evaluate_standin_state!
        await _setup_reassigned_subtask(
            env, clock, root_task_id="root_c36", task_id="sub_c36_b", place_sessions=False
        )
        ledger.allocate_label(
            task_id="root_c36",
            label_kind=LABEL_KIND_SUBTASK,
            record_id="sub_c36_b",
            summary="Delegated 8d ago",
            metadata={
                "holder": "worker_2",
                "custody_token": 2,
                "former_holders": ["worker_1"],
                "delegated_at": stale_unreach.isoformat(),
            },
            durable=True,
        )
        mid_b = new_message_id()
        res_b = _sign_agent_primary(
            env,
            clock,
            env["w1_id"],
            kind="task.result",
            body={
                "task_id": "sub_c36_b",
                "sequence": 2,
                "outcome": {"state": "completed", "custody_token": 1, "answer": {"form": "text", "text": "Late B"}},
            },
            sender_agent="worker_1",
            sender_session="s-w1",
            recipient_agent="lead_1",
            recipient_runtime=env["lead_id"].runtime,
            message_id=mid_b,
        )
        dec_b = handle_requester_late_work_arrival(
            work_ledger=ledger,
            team_custody_repo=env["custody_repo"],
            team_id=TEAM,
            task_id="sub_c36_b",
            sender_agent_id="worker_1",
            kind="task.result",
            verified=res_b,
            custody_token=1,
            receiver_agent_id="lead_1",
            receiver_is_lead=True,
            now=clock.now,
        )
        assert dec_b.action == "abandoned_set_aside"

    asyncio.run(_run())


def test_r1_1_reassigned_back_former_holder_late_work_emits_old_custody_token(tmp_path: Path) -> None:
    """R1 #1: W1(token 1) -> W2(token 2) -> W1(token 3) followed by W1's delayed token-1 task.result
    must emit custody.moved with custody_token=1 (NOT current token 3), so W1's active token-3 task is preserved."""

    from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
    from custom_agents.protocol1_delegation import decode_custody_moved
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    async def _run() -> None:
        # Step 1: W1(token 1) -> W2(token 2)
        setup = await _setup_reassigned_subtask(env, clock, root_task_id="root_r11", task_id="sub_r11")
        row2 = env["custody_repo"].get(TEAM, "sub_r11")
        assert row2 is not None and row2.holder_agent_id == "worker_2" and row2.custody_token == 2

        # Step 2: Advance past W2's custody window and reassign back to W1(token 3).
        clock.advance(400)
        await env["write_host_record"](env["w1_id"], issued_at=clock.now)
        reply_back = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "req_back_to_w1",
                    "task_id": "sub_r11",
                    "seen_custody_token": 2,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
                },
                agent="lead_1",
                session="s-lead",
                authority=setup["lead_auth"],
            )
        )
        assert reply_back["outcome"] == "ok"
        assert reply_back["custody_token"] == 3
        assert reply_back["holder"] == "worker_1"

        # Step 3: Delayed token-1 task.result from W1 arrives at team_services.
        env["js"].published.clear()
        late_mid = new_message_id()
        await env["work_inbox"].handle_delivery(
            _sign_team_work_copy(
                env,
                clock,
                env["w1_id"],
                kind="task.result",
                body={
                    "task_id": "sub_r11",
                    "sequence": 1,
                    "outcome": {
                        "state": "completed",
                        "custody_token": 1,
                        "answer": {"form": "text", "text": "Delayed token-1 result"},
                    },
                },
                agent="worker_1",
                session="s-w1",
                causation_id=late_mid,
            )
        )
        moved_pubs = [
            (subj, payload, headers)
            for subj, payload, headers in env["js"].published
            if ".work.control.worker_1" in subj
            and json.loads(payload.decode("utf-8")).get("kind") == "custody.moved"
        ]
        assert len(moved_pubs) == 1
        moved_subj, moved_payload, moved_headers = moved_pubs[0]
        moved_body = json.loads(moved_payload.decode("utf-8"))["body"]
        assert moved_body["task_id"] == "sub_r11"
        assert moved_body["custody_token"] == 1  # MUST be the displaced token 1, NOT active token 3!

        # Step 4: Verify signature and feed that custody.moved frame into W1's live Protocol1CustodyCoordinator holding token 3.
        from custom_messages.wire.frame import Receiver, verify_frame

        verified_moved = verify_frame(
            moved_payload,
            trust=env["store"],
            receiver=Receiver(
                env["w1_id"].installation, TEAM, "agent", "worker_1", env["w1_id"].runtime, agent_role="worker"
            ),
            arrived_on=moved_subj,
            now=clock.now,
            replay=lambda _k: None,
            headers=moved_headers,
        )
        w1_tm = TaskManager(db_path=str(tmp_path / "w1_r11.db"))
        w1_tm.set_owner_identity("worker_1", "worker_1", TEAM, "Researcher")
        w1_tm.add_task(
            Task(task_id="sub_r11", parent_task_id="root_r11", task_type=MessageMetaType.REQUEST, problem_statement="work"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", response_routing_key="lead_1"),
            MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
            owner_person_id="usr_alice",
        )
        info = w1_tm.get_task_info("sub_r11")
        assert info is not None
        info.protocol1_custody = True
        info.awaiting_custody = False
        info.custody_token = 3
        info.state = ProgressState.IN_PROGRESS

        dropped: list[tuple[str, str]] = []

        async def _noop_hb(*_a: Any, **_k: Any) -> None:
            return None

        coord = Protocol1CustodyCoordinator(
            agent_id="worker_1",
            task_manager=w1_tm,
            on_timeout_handback=_noop_hb,
            on_dropped=lambda tid, reason: dropped.append((tid, reason)),
        )
        decoded_moved = decode_custody_moved(verified_moved)
        assert await coord.handle_custody_moved(decoded_moved) == "stale"
        assert dropped == []
        still_active = w1_tm.get_task_info("sub_r11")
        assert still_active is not None and still_active.custody_token == 3

    asyncio.run(_run())


def test_r2_6_reassign_from_checkpoint_delivered_and_loaded_by_taking_over_worker(tmp_path: Path) -> None:
    """R2 #6: custody.decide(reassign, from_checkpoint=blob_ref) delivers a contract-valid signed
    task.steer(guidance) carrying the checkpoint blob_ref to the taking-over worker, which verifies
    it against UA1_BLOBS, persists WorkLedger.checkpoint_ref, and renders it in Your Work."""

    from custom_agents.task_steering_runtime import register_protocol1_steering_hooks

    register_protocol1_steering_hooks()
    from custom_agents.pending_report_runtime import PendingReportRuntime
    from custom_agents.protocol1_control_work import apply_protocol1_task_steer, decode_task_steer
    from custom_agents.task_manager import TaskManager
    from custom_agents.work_ledger import LedgerVisibilityScope
    from custom_agents.work_ledger_digest import build_work_ledger_digest
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType
    from custom_messages.wire.frame import Receiver, verify_frame
    from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
    from custom_transport.protocol1.knowledge_blobs import BlobStore

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)

    class _MemBlobStore(BlobStore):
        def __init__(self) -> None:
            self._data: dict[str, bytes] = {}

        async def put(self, data: bytes, *, owner: BlobOwner, media_type: str = "application/octet-stream", name: Optional[str] = None) -> Any:
            _ = (owner, media_type, name)
            digest = sha256_unpadded(data)
            self._data[digest] = bytes(data)
            return SimpleNamespace(sha256=digest, size=len(data))

        async def get(self, ref: Any, *, max_bytes: Optional[int] = None) -> bytes:
            _ = max_bytes
            sha = ref if isinstance(ref, str) else getattr(ref, "sha256", ref["sha256"])
            return self._data[sha]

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
            root_task_id="root_cp1",
            request_id="req_cp1",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_cp1",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_cp1",
                        "parent_task_id": "root_cp1",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Collect quarterly metrics",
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
                body={"claim_id": "clm_cp1", "task_id": "sub_cp1", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )

        # Store real checkpoint JSON in UA1_BLOBS and reassign to worker_2 with from_checkpoint.
        blobs = _MemBlobStore()
        cp_payload = json.dumps({"step": "2/5", "collected": ["Q1", "Q2"]}).encode("utf-8")
        cp_digest = sha256_unpadded(cp_payload)
        await blobs.put(cp_payload, owner=BlobOwner(request_id="req_cp1", person_ref=env["alice_ref"]))
        cp_ref = {
            "sha256": cp_digest,
            "size": len(cp_payload),
            "media_type": "application/json",
            "name": "checkpoint_step2.json",
        }

        clock.advance(400)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        env["js"].published.clear()
        reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "req_reassign_cp1",
                    "task_id": "sub_cp1",
                    "seen_custody_token": 1,
                    "decision": {
                        "type": "reassign",
                        "to": {"target": "agent", "agent": "worker_2"},
                        "from_checkpoint": cp_ref,
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert reply["outcome"] == "ok"

        # team_services published a contract-valid signed task.steer(guidance) to worker_2's control subject!
        steer_pubs = [
            (subj, payload, headers)
            for subj, payload, headers in env["js"].published
            if ".work.control.worker_2" in subj
            and json.loads(payload.decode("utf-8")).get("kind") == "task.steer"
        ]
        assert len(steer_pubs) == 1
        steer_subj, steer_payload, steer_headers = steer_pubs[0]
        verified_steer = verify_frame(
            steer_payload,
            trust=env["store"],
            receiver=Receiver(
                env["w2_id"].installation, TEAM, "agent", "worker_2", env["w2_id"].runtime, agent_role="worker"
            ),
            arrived_on=steer_subj,
            now=clock.now,
            replay=lambda _k: None,
            headers=steer_headers,
        )
        decoded_steer = decode_task_steer(verified_steer)
        assert decoded_steer.action_type == "guidance"
        assert decoded_steer.steer_id == "reassign_cp_sub_cp1_2"
        assert len(decoded_steer.attachments) == 1
        assert decoded_steer.attachments[0]["blob"]["sha256"] == cp_digest

        # Feed into worker_2's real apply_protocol1_task_steer -> WorkLedger + Your Work + blob fetch!
        w2_ledger = _make_work_ledger(tmp_path / "w2_cp", agent_id="worker_2")
        w2_tm = TaskManager(db_path=str(tmp_path / "w2_tm.db"))
        w2_tm.set_owner_identity("worker_2", "worker_2", TEAM, "Researcher")
        w2_tm.add_task(
            Task(task_id="sub_cp1", parent_task_id="root_cp1", task_type=MessageMetaType.REQUEST, problem_statement="Collect quarterly metrics"),
            MessageHeader(from_agent_id="lead_1", to_routing_path="worker_2", response_routing_key="lead_1"),
            MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
            owner_person_id="usr_alice",
        )
        w2_agent = SimpleNamespace(
            id="worker_2",
            team_id=TEAM,
            task_manager=w2_tm,
            _work_ledger=w2_ledger,
            _pending_report_runtime=PendingReportRuntime(w2_ledger, clock=lambda: clock.now),
            _clock=lambda: clock.now,
            mid_turn_task_steering_enabled=False,  # Even with mid-turn steering off, reassignment checkpoint still applies!
            paused=True,
        )

        outcome = await apply_protocol1_task_steer(
            w2_agent,
            task_info=w2_tm.get_task_info("sub_cp1"),
            decoded=decoded_steer,
            blob_store=blobs,
        )
        assert outcome == "guidance_applied"
        w2_task = w2_ledger.get_task("sub_cp1")
        assert w2_task is not None and w2_task.checkpoint_ref is not None
        assert w2_task.checkpoint_ref["sha256"] == cp_digest
        assert w2_task.checkpoint_ref["name"] == "checkpoint_step2.json"
        digest = build_work_ledger_digest(
            w2_ledger,
            scope=LedgerVisibilityScope(verified_person_ref=None, current_task_id="sub_cp1"),
            execution_task_id="sub_cp1",
        ).text
        assert "checkpoint_step2.json" in digest
        fetched = json.loads((await blobs.get(w2_task.checkpoint_ref["sha256"])).decode("utf-8"))
        assert fetched == {"step": "2/5", "collected": ["Q1", "Q2"]}

    asyncio.run(_run())


def test_c41_reassignment_checkpoint_is_cleared_across_reassignments_pool_claims_and_handbacks(
    tmp_path: Path,
) -> None:
    """C41: Each reassign decision decides from_checkpoint on its own (no COALESCE carry-over),
    handback clears from_checkpoint_json, and a pool claim consumes a pending pool-reassignment
    checkpoint once so later claims never replay an old checkpoint."""

    from custom_transport.protocol1.blobs import sha256_unpadded

    cp1_bytes = json.dumps({"step": "2/5"}).encode("utf-8")
    cp1 = {
        "sha256": sha256_unpadded(cp1_bytes),
        "size": len(cp1_bytes),
        "media_type": "application/json",
        "name": "cp1.json",
    }

    def _reassign_cp_steers(env: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for _subj, payload, _headers in env["js"].published:
            frame = json.loads(payload.decode("utf-8"))
            if frame.get("kind") == "task.steer" and str(frame.get("body", {}).get("steer_id") or "").startswith(
                "reassign_cp_"
            ):
                out.append(frame)
        return out

    clock_a = _FakeClock(NOW)
    env_a = _make_full_trust_env(tmp_path / "var_a", clock_a)
    clock_b = _FakeClock(NOW)
    env_b = _make_full_trust_env(tmp_path / "var_b", clock_b)
    clock_c = _FakeClock(NOW)
    env_c = _make_full_trust_env(tmp_path / "var_c", clock_c)
    clock_d = _FakeClock(NOW)
    env_d = _make_full_trust_env(tmp_path / "var_d", clock_d)

    async def _run() -> None:
        # Variant A: Reassign W1 -> W2 with CP1, then reassign W2 -> W1 WITHOUT from_checkpoint.
        setup_a = await _setup_reassigned_subtask(
            env_a, clock_a, root_task_id="root_c41a", task_id="sub_c41a", from_checkpoint=cp1
        )
        assert len(_reassign_cp_steers(env_a)) == 1
        row_a1 = env_a["custody_repo"].get(TEAM, "sub_c41a")
        assert row_a1 is not None and row_a1.from_checkpoint == cp1

        clock_a.advance(400)
        await env_a["write_host_record"](env_a["w1_id"], issued_at=clock_a.now)
        env_a["js"].published.clear()
        reply_a2 = await env_a["custody_ops"].handle(
            env_a["verify_svc_team_frame"](
                env_a["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_c41a_no_cp",
                    "task_id": "sub_c41a",
                    "seen_custody_token": 2,
                    "decision": {"type": "reassign", "to": {"target": "agent", "agent": "worker_1"}},
                },
                agent="lead_1",
                session="s-lead",
                authority=setup_a["lead_auth"],
            )
        )
        assert reply_a2 == {"outcome": "ok", "custody_token": 3, "holder": "worker_1"}
        assert _reassign_cp_steers(env_a) == []
        row_a2 = env_a["custody_repo"].get(TEAM, "sub_c41a")
        assert row_a2 is not None and row_a2.from_checkpoint is None
        w1_ledger = _make_work_ledger(tmp_path / "w1_c41a", agent_id="worker_1")
        w1_ledger.register_task(task_id="sub_c41a", root_task_id="root_c41a", durable=True)
        w1_row = w1_ledger.get_task("sub_c41a")
        assert w1_row is not None and w1_row.checkpoint_ref is None

        # Variant B: Reassign W1 -> W2 with CP1, then reassign W2 -> pool("Researcher") WITHOUT checkpoint,
        # then W1 claims from the pool -> NO reassign_cp_ steer is published!
        setup_b = await _setup_reassigned_subtask(
            env_b, clock_b, root_task_id="root_c41b", task_id="sub_c41b", from_checkpoint=cp1
        )
        clock_b.advance(400)
        await env_b["write_host_record"](env_b["w1_id"], issued_at=clock_b.now)
        env_b["js"].published.clear()
        reply_b_pool = await env_b["custody_ops"].handle(
            env_b["verify_svc_team_frame"](
                env_b["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_c41b_pool_no_cp",
                    "task_id": "sub_c41b",
                    "seen_custody_token": 2,
                    "decision": {"type": "reassign", "to": {"target": "pool", "pool": "Researcher"}},
                },
                agent="lead_1",
                session="s-lead",
                authority=setup_b["lead_auth"],
            )
        )
        assert reply_b_pool == {"outcome": "ok", "custody_token": 3}
        row_b_pool = env_b["custody_repo"].get(TEAM, "sub_c41b")
        assert row_b_pool is not None and row_b_pool.from_checkpoint is None
        await env_b["work_inbox"].handle_delivery(
            env_b["verify_to_team_work"](
                env_b["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c41b_w1", "task_id": "sub_c41b", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        assert _reassign_cp_steers(env_b) == []

        # Variant C: Reassign W1 -> W2 with CP1, W2 hands back (B3) -> handback clears from_checkpoint!
        await _setup_reassigned_subtask(
            env_c, clock_c, root_task_id="root_c41c", task_id="sub_c41c", from_checkpoint=cp1
        )
        env_c["js"].published.clear()
        await env_c["work_inbox"].handle_delivery(
            env_c["verify_to_team_work"](
                env_c["w2_id"],
                kind="task.handback",
                body={
                    "handback_id": "hb_c41c",
                    "task_id": "sub_c41c",
                    "custody_token": 2,
                    "disposition": "interrupted",
                    "launch_id": "launch_c41c",
                    "reason": "host_draining",
                    "actions": [],
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        row_c_hb = env_c["custody_repo"].get(TEAM, "sub_c41c")
        assert row_c_hb is not None and row_c_hb.from_checkpoint is None

        # Variant D: Reassign W1 -> pool("Researcher") WITH CP1 -> W2 claims -> W2 gets CP1 ONCE
        # and from_checkpoint is cleared to NULL so a later handback + W1 claim gets NO reassign_cp_ steer!
        await env_d["place_and_open_session"](
            "lead_1", host_identity=env_d["lead_id"], agent_type="TeamArchitect", agent_role="lead", sess_id="s-lead"
        )
        await env_d["place_and_open_session"](
            "worker_1", host_identity=env_d["w1_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w1"
        )
        await env_d["place_and_open_session"](
            "worker_2", host_identity=env_d["w2_id"], agent_type="Researcher", agent_role="worker", sess_id="s-w2"
        )
        await env_d["write_host_record"](env_d["w1_id"], issued_at=clock_d.now)
        await env_d["write_host_record"](env_d["w2_id"], issued_at=clock_d.now)
        lead_auth_d = root_task_token(
            env_d["gw_id"],
            team=TEAM,
            root_task_id="root_c41d",
            request_id="req_c41d",
            person_ref=env_d["alice_ref"],
            issued=clock_d.now,
            lifetime_seconds=3600,
        )
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c41d",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c41d",
                        "parent_task_id": "root_c41d",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Pool reassign checkpoint once",
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth_d,
            )
        )
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c41d_w1", "task_id": "sub_c41d", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        clock_d.advance(400)
        await env_d["write_host_record"](env_d["w2_id"], issued_at=clock_d.now)
        env_d["js"].published.clear()
        reply_d_pool = await env_d["custody_ops"].handle(
            env_d["verify_svc_team_frame"](
                env_d["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_c41d_pool_cp1",
                    "task_id": "sub_c41d",
                    "seen_custody_token": 1,
                    "decision": {
                        "type": "reassign",
                        "to": {"target": "pool", "pool": "Researcher"},
                        "from_checkpoint": cp1,
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth_d,
            )
        )
        assert reply_d_pool == {"outcome": "ok", "custody_token": 2}
        assert _reassign_cp_steers(env_d) == []  # Pool reassign waits until a pool worker claims!

        # W2 claims from pool -> receives CP1 steer; checkpoint stays preserved until work starts!
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c41d_w2", "task_id": "sub_c41d", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        steers_d1 = _reassign_cp_steers(env_d)
        assert len(steers_d1) == 1
        assert steers_d1[0]["audience"]["id"] == "worker_2"

        # C42 Scenario 2: W2 hands back not_started (host_draining before turn runs) -> CP1 is preserved
        # and W1 re-claiming receives CP1!
        env_d["js"].published.clear()
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["w2_id"],
                kind="task.handback",
                body={
                    "handback_id": "hb_c41d_not_started",
                    "task_id": "sub_c41d",
                    "custody_token": 3,
                    "disposition": "not_started",
                    "launch_id": "launch_c41d_ns",
                    "reason": "host_draining",
                    "actions": [],
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        row_d_ns = env_d["custody_repo"].get(TEAM, "sub_c41d")
        assert row_d_ns is not None and row_d_ns.from_checkpoint == cp1
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c41d_w1_after_ns", "task_id": "sub_c41d", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        steers_d2 = _reassign_cp_steers(env_d)
        assert len(steers_d2) == 1
        assert steers_d2[0]["audience"]["id"] == "worker_1"

        # W1 now starts work and hands back interrupted -> CP1 IS cleared so W2 re-claiming gets NO steer!
        env_d["js"].published.clear()
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["w1_id"],
                kind="task.handback",
                body={
                    "handback_id": "hb_c41d_interrupted",
                    "task_id": "sub_c41d",
                    "custody_token": 4,
                    "disposition": "interrupted",
                    "launch_id": "launch_c41d_int",
                    "reason": "host_draining",
                    "actions": [],
                },
                agent="worker_1",
                session="s-w1",
            )
        )
        row_d_int = env_d["custody_repo"].get(TEAM, "sub_c41d")
        assert row_d_int is not None and row_d_int.from_checkpoint is None
        await env_d["work_inbox"].handle_delivery(
            env_d["verify_to_team_work"](
                env_d["w2_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c41d_w2_after_int", "task_id": "sub_c41d", "recovered": False},
                agent="worker_2",
                session="s-w2",
            )
        )
        assert _reassign_cp_steers(env_d) == []

    asyncio.run(_run())


def test_c42_early_queued_not_started_handback_preserves_pool_reassignment_checkpoint(
    tmp_path: Path,
) -> None:
    """C42 Scenario 1: Pool reassign with CP1 -> redispatch to STATE_QUEUED -> F12 early-queued
    not_started handback from W2 (no custody_token) preserves CP1 -> next claimant W1 receives
    exactly one reassign_cp_ steer carrying CP1."""

    from custom_transport.protocol1.blobs import sha256_unpadded

    clock = _FakeClock(NOW)
    env = _make_full_trust_env(tmp_path, clock)
    cp1_bytes = json.dumps({"step": "2/5"}).encode("utf-8")
    cp1 = {
        "sha256": sha256_unpadded(cp1_bytes),
        "size": len(cp1_bytes),
        "media_type": "application/json",
        "name": "cp1.json",
    }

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
            root_task_id="root_c42",
            request_id="req_c42",
            person_ref=env["alice_ref"],
            issued=clock.now,
            lifetime_seconds=3600,
        )
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c42",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c42",
                        "parent_task_id": "root_c42",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Collect metrics",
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
                body={"claim_id": "clm_c42_w1", "task_id": "sub_c42", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        # Reassign to pool("Researcher") with from_checkpoint=CP1 (after custody window expires).
        clock.advance(400)
        await env["write_host_record"](env["w2_id"], issued_at=clock.now)
        reply = await env["custody_ops"].handle(
            env["verify_svc_team_frame"](
                env["lead_id"],
                kind="custody.decide",
                body={
                    "request_id": "dec_c42_pool_cp1",
                    "task_id": "sub_c42",
                    "seen_custody_token": 1,
                    "decision": {
                        "type": "reassign",
                        "to": {"target": "pool", "pool": "Researcher"},
                        "from_checkpoint": cp1,
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        assert reply == {"outcome": "ok", "custody_token": 2}
        # Redispatch task.request to pool so row transitions STATE_HANDED_BACK -> STATE_QUEUED while keeping CP1.
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["lead_id"],
                kind="task.request",
                body={
                    "task_id": "sub_c42",
                    "target": {"kind": "pool", "id": "Researcher"},
                    "work": {
                        "origin": "delegation",
                        "root_task_id": "root_c42",
                        "parent_task_id": "root_c42",
                        "reply_to": {"target": "agent", "id": "lead_1"},
                        "topology": "hub_and_spoke",
                    },
                    "instructions": "Collect metrics",
                    "reassignment": {
                        "prior_holder": "worker_1",
                        "prior_disposition": "interrupted",
                        "interruption_count": 1,
                        "actions": [],
                    },
                },
                agent="lead_1",
                session="s-lead",
                authority=lead_auth,
            )
        )
        # F12: W2 sends early-queued not_started confirmation-timeout handback (no custody_token)!
        env["js"].published.clear()
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w2_id"],
                kind="task.handback",
                body={
                    "handback_id": "hb_c42_f12_early",
                    "task_id": "sub_c42",
                    "disposition": "not_started",
                    "launch_id": "launch_c42_w2",
                    "reason": "custody_confirmation_timeout",
                    "actions": [],
                },
                agent="worker_2",
                session="s-w2",
            )
        )
        row_after_f12 = env["custody_repo"].get(TEAM, "sub_c42")
        assert row_after_f12 is not None and row_after_f12.from_checkpoint == cp1

        # Next pool claimant (worker_1) claims -> receives EXACTLY ONE reassign_cp_ steer carrying CP1!
        await env["work_inbox"].handle_delivery(
            env["verify_to_team_work"](
                env["w1_id"],
                kind="task.claimed",
                body={"claim_id": "clm_c42_w1_final", "task_id": "sub_c42", "recovered": False},
                agent="worker_1",
                session="s-w1",
            )
        )
        cp_steers = [
            json.loads(payload.decode("utf-8"))
            for _subj, payload, _headers in env["js"].published
            if json.loads(payload.decode("utf-8")).get("kind") == "task.steer"
            and str(json.loads(payload.decode("utf-8")).get("body", {}).get("steer_id") or "").startswith(
                "reassign_cp_"
            )
        ]
        assert len(cp_steers) == 1
        assert cp_steers[0]["audience"]["id"] == "worker_1"
        assert cp_steers[0]["body"]["action"]["attachments"][0]["blob"] == cp1

    asyncio.run(_run())



