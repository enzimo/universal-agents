"""Phase 4 Step 5 (A2, CG-1): ``svc.team`` ``steering.decide``, ``intent.set``, ``tasks.progress.reply.steering``, and gateway wording.

Covers:
- ``steering.decide`` authorization (``wrong_sender``, ``bad_authority``, ``not_own_request``),
  idempotency by ``request_id``, error codes (``not_found``, ``tasks_not_covered``,
  ``hold_expired``, ``extension_used``);
- ``steering.decide(decided)`` dispatching all 4 action types (``guidance(source='lead')``,
  verbatim ``person_as_is`` copying original attachments & ``replied_message``, ``release``,
  and ``stop`` for both claimed and queued tasks), reporting ``unreachable`` while still
  enqueuing durable frames, attachment ownership checks, and TeamView sync;
- CG-1 ``steering.decide(extend_hold)`` clamping strictly to ``<= now + steering_hold_seconds``
  with fresh ``task.steer(hold)`` frames carrying new ``steer_id``, same ``person_steering_id``,
  ``issued_at == now``, and ``expires_at == hold_until`` (C03/C04/C13), single-extension
  enforcement, and pre-extension late ``task.account`` matching;
- ``intent.set`` implicit v0 -> v1 -> conflict (``changed_since_read``) -> v2 -> ``request_closed``
  (including ``stop_requested``), ``not_found``, ``not_own_request``, idempotency,
  ``ledger.fact(intent_changed)`` broadcast to lead + active subtask holders, and TeamView
  ``intent_version`` sync (C06);
- ``tasks.progress.reply.steering`` explicit state mapping (C07: ``collecting``/``with_lead`` ->
  ``with_lead``, ``decided``/``passed_on`` -> ``passed_on``, ``timed_out`` -> ``timed_out``,
  0-hold lifecycle, ``decisions_ahead`` direct forward, stopped+terminal counted in ``reached``)
  and plain-language rendering in ``GatewayTaskProgressService.render``.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional, cast

import pytest

from assistant_gateway.application.task_progress import GatewayTaskProgressService
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import KINDS
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.values import parse_timestamp
from storage.team_custody_fsm import STATE_WITHDRAWN
from storage.team_custody_repository import TeamCustodyRepository
from storage.team_steering_sql import STEERING_STATE_DECIDED, STEERING_STATE_PASSED_ON
from team_services.decisions_ahead import serialize_decisions_ahead
from team_services.steering_decisions import SteeringDecisionService
from team_services.tasks import TASK_KINDS, TaskOperations
from tests.test_phase4_steering_hold_service import (
    _build_service_stack,
    _signed_worker_delivery,
)
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_step8_tasks_inventory_cancel import _seed_task, _setup_env
from tests.test_step8_tasks_progress_probe_steer import _verify


def _uuid7_like() -> str:
    raw = uuid.uuid4().hex
    return f"{raw[0:8]}-{raw[8:12]}-7{raw[13:16]}-a{raw[17:20]}-{raw[20:32]}"


def _validate_request_and_reply(kind: str, req_body: Mapping[str, Any], reply: Mapping[str, Any]) -> None:
    spec = KINDS[kind]
    if spec.body_model is not None:
        spec.body_model.validate_python(req_body)
    assert spec.reply_model is not None
    spec.reply_model.validate_python(reply)


def _lead_frame(
    *,
    kind: str,
    body: dict[str, Any],
    token_root_task_id: Optional[str] = "root_1",
    person_ref: str = "pref_alice",
    roles: tuple[str, ...] = ("lead_host",),
    issuer_agent: Optional[str] = "lead_1",
    session_role: Optional[str] = "lead",
    include_authority: bool = True,
) -> Any:
    body_json = json.dumps(body, sort_keys=True, separators=(",", ":"))
    body_digest = "sha256:" + hashlib.sha256(body_json.encode("utf-8")).hexdigest()
    authority = (
        SimpleNamespace(
            token=SimpleNamespace(
                bound_to=SimpleNamespace(type="root_task", id=token_root_task_id),
                person=person_ref,
                schedule_id=None,
            ),
            certificate=SimpleNamespace(
                roles=("gateway",),
                installation=INSTALLATION,
                runtime="gw-1",
            ),
        )
        if include_authority and token_root_task_id is not None
        else None
    )
    from custom_messages.wire.frame import ReplayKey, VerifiedFrame, body_model

    session = SimpleNamespace(agent_role=session_role, agent_type="TeamArchitect") if session_role else None
    msg_id = _uuid7_like()
    idem = f"{kind}:{body['request_id']}"
    typed_body = body_model(kind)[0].validate_python(body)
    return VerifiedFrame(
        raw={
            "body": body,
            "idempotency_key": idem,
            "body_digest": body_digest,
        },
        body=typed_body,
        frame=SimpleNamespace(  # type: ignore[arg-type]
            kind=kind,
            message_id=msg_id,
            idempotency_key=idem,
            body_digest=body_digest,
            issuer=SimpleNamespace(agent=issuer_agent, runtime="lead-host-1"),
        ),
        certificate=SimpleNamespace(roles=roles, installation=INSTALLATION, runtime="lead-host-1"),  # type: ignore[arg-type]
        session=session,  # type: ignore[arg-type]
        authority=authority,  # type: ignore[arg-type]
        replay_key=ReplayKey(installation=INSTALLATION, runtime="lead-host-1", membership_epoch=1, message_id=msg_id),
        frame_digest="0" * 64,
    )


def _sample_attachment(att_id: str, sha_char: str) -> dict[str, Any]:
    return {
        "attachment_id": att_id,
        "kind": "document",
        "blob": {
            "sha256": sha_char * 43,
            "size": 128,
            "media_type": "text/plain",
            "name": f"{att_id}.txt",
        },
    }


def _seed_request_with_subtasks(
    repo: TeamCustodyRepository,
    *,
    person_ref: str,
    now: datetime,
    root_id: str = "root_1",
    conversation_id: str = "conv_1",
    subtasks: tuple[tuple[str, Optional[str], str], ...] = (
        ("sub_1", "worker_1", "Worker"),
        ("sub_2", "worker_2", "Worker"),
    ),
) -> None:
    _seed_task(
        repo,
        task_id=root_id,
        root_task_id=root_id,
        parent_task_id=None,
        person_ref=person_ref,
        now=now,
        conversation_id=conversation_id,
        target_id="lead_1",
        claim_by=("lead_1", "TeamArchitect", "lead"),
    )
    for tid, holder, agent_type in subtasks:
        _seed_task(
            repo,
            task_id=tid,
            root_task_id=root_id,
            parent_task_id=root_id,
            person_ref=person_ref,
            now=now,
            conversation_id=conversation_id,
            target_kind="agent" if holder else "pool",
            target_id=holder or agent_type,
            claim_by=(holder, agent_type, "worker") if holder else None,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", BACKENDS)
async def test_steering_decide_auth_errors_coverage_and_all_four_actions(
    backend: str,
    tmp_path: Path,
) -> None:
    """A2: steering.decide enforces auth, coverage, idempotency, all 4 actions, person_as_is verbatim copy, and unreachable."""

    assert {"steering.decide", "intent.set"} <= set(TASK_KINDS)

    with backend_storage(backend, tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_request_with_subtasks(
            repo,
            person_ref=env["alice_ref"],
            now=now,
            subtasks=(
                ("sub_1", "worker_1", "Worker"),
                ("sub_2", "worker_2", "Worker"),
                ("sub_3", "worker_3", "Worker"),
                ("sub_4", "worker_4", "Worker"),
                ("sub_5", "worker_offline", "Worker"),
                ("sub_queued", None, "Worker"),
            ),
        )
        # Sibling request that lead_1's token for root_1 must not touch.
        _seed_request_with_subtasks(
            repo,
            person_ref=env["alice_ref"],
            now=now,
            root_id="root_other",
            conversation_id="conv_other",
            subtasks=(("sub_other", "worker_9", "Worker"),),
        )

        orig_att = _sample_attachment("att_person", "A")
        lead_att = _sample_attachment("att_lead", "B")
        foreign_att = _sample_attachment("att_foreign", "C")
        orig_replied = {"author": "assistant", "text": "Previous status update", "shortened": False}

        async def _attachment_owned(blob: Mapping[str, Any], *, person_ref: str) -> bool:
            return person_ref == env["alice_ref"] and blob.get("sha256") in {
                orig_att["blob"]["sha256"],
                lead_att["blob"]["sha256"],
            }

        stack = _build_service_stack(env, offline_agents={"worker_offline"})
        steering_decisions = SteeringDecisionService(
            team_id=TEAM,
            repository=repo,
            custody_service=stack["custody"],
            person_steering=stack["steering"],
            team_view=stack["view"],
            attachment_owned_by=_attachment_owned,
            clock=lambda: env["clock"].now,
        )
        ops = TaskOperations(
            team_id=TEAM,
            custody_repository=repo,
            custody_service=stack["custody"],
            stopper=env["stopper"],
            people=env["people"],
            steering=stack["steering"],
            steering_decisions=steering_decisions,
            team_view=cast(Any, stack["view"]),
            attachment_owned_by=_attachment_owned,
            clock=lambda: env["clock"].now,
        )

        steer_reply = await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {
                    "steer_id": "ps_decide_1",
                    "task_id": "root_1",
                    "text": "Switch to Q4 data and drop EU.",
                    "attachments": [orig_att],
                    "replied_message": orig_replied,
                },
                person_ref=env["alice_ref"],
                command_id="ps_decide_1",
            )
        )
        assert steer_reply["outcome"] == "ok"
        assert steer_reply["holds_sent"] == 4  # sub_1..sub_4 (sub_5 offline, sub_queued unclaimed)
        stack["js"].published.clear()
        stack["view"].synced_requests.clear()

        # 1. Sender/authority refusals.
        sample_body = {
            "request_id": "req_auth_1",
            "person_steering_id": "ps_decide_1",
            "root_task_id": "root_1",
            "decision": {"type": "decided", "actions": [{"task_id": "sub_1", "action": {"type": "release"}}]},
        }
        with pytest.raises(FrameRefused) as wrong_sender:
            await ops.handle(_lead_frame(kind="steering.decide", body=sample_body, roles=("worker_host",), session_role="worker"))
        assert wrong_sender.value.code == "wrong_sender"

        with pytest.raises(FrameRefused) as bad_auth:
            await ops.handle(_lead_frame(kind="steering.decide", body=sample_body, include_authority=False))
        assert bad_auth.value.code == "bad_authority"

        not_own_req = {**sample_body, "request_id": "req_not_own", "root_task_id": "root_other"}
        not_own_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=not_own_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", not_own_req, not_own_reply)
        assert not_own_reply["outcome"] == "not_own_request"

        # 2. Unknown session -> not_found.
        not_found_req = {**sample_body, "request_id": "req_nf", "person_steering_id": "ps_missing"}
        not_found_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=not_found_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", not_found_req, not_found_reply)
        assert not_found_reply["outcome"] == "not_found"

        # 3. Missing held direct subtasks -> tasks_not_covered naming all uncovered held tasks.
        partial_req = {
            "request_id": "req_partial",
            "person_steering_id": "ps_decide_1",
            "root_task_id": "root_1",
            "decision": {
                "type": "decided",
                "actions": [{"task_id": "sub_1", "action": {"type": "release"}}],
            },
        }
        partial_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=partial_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", partial_req, partial_reply)
        assert partial_reply["outcome"] == "tasks_not_covered"
        assert partial_reply["task_ids"] == ["sub_2", "sub_3", "sub_4"]

        # 4. Lead attachment not owned by person -> not_own_request.
        bad_att_req = {
            "request_id": "req_bad_att",
            "person_steering_id": "ps_decide_1",
            "root_task_id": "root_1",
            "decision": {
                "type": "decided",
                "actions": [
                    {"task_id": "sub_1", "action": {"type": "guidance", "source": "lead", "text": "Use file", "attachments": [foreign_att]}},
                    {"task_id": "sub_2", "action": {"type": "release"}},
                    {"task_id": "sub_3", "action": {"type": "release"}},
                    {"task_id": "sub_4", "action": {"type": "release"}},
                ],
            },
        }
        bad_att_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=bad_att_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", bad_att_req, bad_att_reply)
        assert bad_att_reply["outcome"] == "not_own_request"

        # 4b. C21: Without an attachment ownership checker configured, guidance with attachments fails closed!
        unchecked_decisions = SteeringDecisionService(
            team_id=TEAM,
            repository=repo,
            custody_service=stack["custody"],
            person_steering=stack["steering"],
            team_view=stack["view"],
            attachment_owned_by=None,
            clock=lambda: env["clock"].now,
        )
        unchecked_req = {
            "request_id": "req_unchecked_att",
            "person_steering_id": "ps_decide_1",
            "root_task_id": "root_1",
            "decision": {
                "type": "decided",
                "actions": [
                    {"task_id": "sub_1", "action": {"type": "guidance", "source": "lead", "text": "Use file", "attachments": [lead_att]}},
                    {"task_id": "sub_2", "action": {"type": "release"}},
                    {"task_id": "sub_3", "action": {"type": "release"}},
                    {"task_id": "sub_4", "action": {"type": "release"}},
                ],
            },
        }
        unchecked_reply = await unchecked_decisions.handle_steering_decide(
            _lead_frame(kind="steering.decide", body=unchecked_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", unchecked_req, unchecked_reply)
        assert unchecked_reply["outcome"] == "not_own_request"
        assert len(stack["js"].published) == 0

        # 5. Naming another request's subtask -> not_own_request (session remains open).
        cross_req = {
            "request_id": "req_cross",
            "person_steering_id": "ps_decide_1",
            "root_task_id": "root_1",
            "decision": {
                "type": "decided",
                "actions": [
                    {"task_id": "sub_1", "action": {"type": "release"}},
                    {"task_id": "sub_2", "action": {"type": "release"}},
                    {"task_id": "sub_3", "action": {"type": "release"}},
                    {"task_id": "sub_4", "action": {"type": "release"}},
                    {"task_id": "sub_other", "action": {"type": "release"}},
                ],
            },
        }
        cross_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=cross_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", cross_req, cross_reply)
        assert cross_reply["outcome"] == "not_own_request"

        # 6. Full valid decision covering all 4 held subtasks + offline worker + queued subtask!
        full_req = {
            "request_id": "req_full_decide",
            "person_steering_id": "ps_decide_1",
            "root_task_id": "root_1",
            "decision": {
                "type": "decided",
                "note": "Shifted US to Q4, passed verbatim to sub_2, released sub_3, stopped EU.",
                "actions": [
                    {
                        "task_id": "sub_1",
                        "action": {
                            "type": "guidance",
                            "source": "lead",
                            "text": "Switch US charts to Q4.",
                            "attachments": [lead_att],
                        },
                    },
                    {"task_id": "sub_2", "action": {"type": "person_as_is"}},
                    {"task_id": "sub_3", "action": {"type": "release"}},
                    {"task_id": "sub_4", "action": {"type": "stop", "reason": "EU part dropped."}},
                    {"task_id": "sub_5", "action": {"type": "guidance", "source": "lead", "text": "When back online, use Q4."}},
                    {"task_id": "sub_queued", "action": {"type": "stop", "reason": "No longer needed."}},
                ],
            },
        }
        reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=full_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", full_req, reply)
        assert reply["outcome"] == "ok"
        assert reply["state"] == "decided"
        sent_tasks = {item["task_id"]: item["steer_id"] for item in reply["sent"]}
        assert set(sent_tasks) == {"sub_1", "sub_2", "sub_3", "sub_5"}
        assert reply["unreachable"] == ["sub_5"]

        # Verify emitted frames!
        by_task = {msg["body"]["task_id"]: msg for _subj, msg in stack["js"].published}
        assert set(by_task) == {"sub_1", "sub_2", "sub_3", "sub_4", "sub_5"}
        assert by_task["sub_1"]["kind"] == "task.steer"
        assert by_task["sub_1"]["body"]["action"] == {
            "type": "guidance",
            "source": "lead",
            "text": "Switch US charts to Q4.",
            "attachments": [lead_att],
        }
        # person_as_is copied verbatim text, attachments, and replied_message from the session!
        assert by_task["sub_2"]["kind"] == "task.steer"
        assert by_task["sub_2"]["body"]["action"] == {
            "type": "guidance",
            "source": "person_as_is",
            "text": "Switch to Q4 data and drop EU.",
            "attachments": [orig_att],
            "replied_message": orig_replied,
        }
        assert by_task["sub_3"]["kind"] == "task.steer"
        assert by_task["sub_3"]["body"]["action"] == {"type": "release"}
        assert by_task["sub_4"]["kind"] == "task.stop"
        assert by_task["sub_4"]["body"]["reason"] == "EU part dropped."
        assert by_task["sub_5"]["kind"] == "task.steer"
        assert by_task["sub_5"]["body"]["action"]["source"] == "lead"

        # Queued subtask was withdrawn immediately; claimed sub_4 has stop_requested set.
        sub4_row = repo.get(TEAM, "sub_4")
        assert sub4_row is not None and sub4_row.stop_requested is True
        queued_row = repo.get(TEAM, "sub_queued")
        assert queued_row is not None and queued_row.state == STATE_WITHDRAWN

        sess = repo.get_steering_session(TEAM, "ps_decide_1")
        assert sess is not None and sess.state == STEERING_STATE_DECIDED
        assert len(stack["view"].synced_requests) == 1

        # 7. Idempotent retry with same request_id returns identical cached reply and sends zero extra frames.
        published_before = len(stack["js"].published)
        replay_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=full_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        assert replay_reply == reply
        assert len(stack["js"].published) == published_before

        # 8. Another request_id after already decided -> hold_expired.
        late_req = {**full_req, "request_id": "req_after_decided"}
        late_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=late_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", late_req, late_reply)
        assert late_reply["outcome"] == "hold_expired"


@pytest.mark.asyncio
async def test_cg1_extend_hold_clamps_sends_fresh_hold_frame_once_and_accepts_late_old_account(
    tmp_path: Path,
) -> None:
    """A2 + CG-1 + C03 + C04 + C13: extend_hold clamps to <= now + H, sets expires_at == hold_until, once only, and accepts late pre-extension accounts."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_request_with_subtasks(
            repo,
            person_ref=env["alice_ref"],
            now=now,
            subtasks=(("sub_1", "worker_1", "Worker"), ("sub_2", "worker_2", "Worker")),
        )
        stack = _build_service_stack(env, account_wait_seconds=15, hold_seconds=300)
        ops: TaskOperations = stack["ops"]

        steer_reply = await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_ext", "task_id": "root_1", "text": "Need clarification before choosing"},
                person_ref=env["alice_ref"],
                command_id="ps_ext",
            )
        )
        assert steer_reply["holds_sent"] == 2
        initial_hold_ids = {msg["body"]["task_id"]: msg["body"]["steer_id"] for _s, msg in stack["js"].published}
        stack["js"].published.clear()

        # C20: extend_hold with a deadline earlier than current hold_until (T0+30s < T0+300s) MUST be refused
        # without shortening the hold or consuming the single extension!
        t_early = now + timedelta(seconds=10)
        env["clock"].now = t_early
        shorten_req = {
            "request_id": "req_ext_shorten",
            "person_steering_id": "ps_ext",
            "root_task_id": "root_1",
            "decision": {
                "type": "extend_hold",
                "until": format_timestamp(now + timedelta(seconds=30)),
            },
        }
        shorten_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=shorten_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", shorten_req, shorten_reply)
        assert shorten_reply["outcome"] == "not_own_request"
        sess_after_shorten = repo.get_steering_session(TEAM, "ps_ext")
        assert sess_after_shorten is not None
        assert sess_after_shorten.hold_until == now + timedelta(seconds=300)
        assert sess_after_shorten.extension_used is False
        assert len(stack["js"].published) == 0

        # Advance 100s and ask for an oversized extension (+900s from now -> must clamp to now + 300s!).
        t_ext = now + timedelta(seconds=100)
        env["clock"].now = t_ext
        ext_req = {
            "request_id": "req_ext_1",
            "person_steering_id": "ps_ext",
            "root_task_id": "root_1",
            "decision": {
                "type": "extend_hold",
                "until": format_timestamp(t_ext + timedelta(seconds=900)),
            },
        }
        ext_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=ext_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", ext_req, ext_reply)
        assert ext_reply["outcome"] == "ok"
        assert ext_reply["state"] == "hold_extended"
        expected_hold_until = t_ext + timedelta(seconds=300)
        assert parse_timestamp(ext_reply["hold_until"]) == expected_hold_until
        assert len(ext_reply["sent"]) == 2
        assert ext_reply["unreachable"] == []

        # Fresh CG-1 hold frames: new steer_id, same person_steering_id, issued_at == t_ext, expires_at == hold_until!
        assert len(stack["js"].published) == 2
        for _subj, msg in stack["js"].published:
            assert msg["kind"] == "task.steer"
            assert msg["body"]["action"] == {"type": "hold"}
            assert msg["body"]["person_steering_id"] == "ps_ext"
            tid = msg["body"]["task_id"]
            assert msg["body"]["steer_id"] != initial_hold_ids[tid]
            assert parse_timestamp(msg["issued_at"]) == t_ext
            assert parse_timestamp(msg["expires_at"]) == expected_hold_until

        # Second extend_hold attempt -> extension_used!
        ext_req_2 = {
            "request_id": "req_ext_2",
            "person_steering_id": "ps_ext",
            "root_task_id": "root_1",
            "decision": {
                "type": "extend_hold",
                "until": format_timestamp(t_ext + timedelta(seconds=350)),
            },
        }
        ext_reply_2 = await ops.handle(
            _lead_frame(kind="steering.decide", body=ext_req_2, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", ext_req_2, ext_reply_2)
        assert ext_reply_2["outcome"] == "extension_used"

        # C04: Late task.account carrying the PRE-EXTENSION hold steer_id still matches target!
        await stack["custody"].handle_task_account_copy(
            _signed_worker_delivery(
                env,
                kind="task.account",
                body={
                    "task_id": "sub_1",
                    "steer_id": initial_hold_ids["sub_1"],
                    "sequence": 1,
                    "stage": {"type": "safe_point", "note": "Late account with initial hold id"},
                },
                worker_agent_id="worker_1",
                replay_key="acct_late_pre_ext",
            )
        )
        targets = {t.task_id: t for t in repo.list_steering_targets(TEAM, "ps_ext")}
        assert targets["sub_1"].safe_point_account_at is not None
        assert len(targets["sub_1"].hold_steer_ids) == 2

        # Hold survives past original 300s deadline because extension pushed it to t_ext + 300s (now + 400s)!
        env["clock"].now = now + timedelta(seconds=350)
        assert await stack["steering"].scan_due_sessions() == (1, 0)  # account_wait wakes lead, hold NOT expired!

        # Past extended deadline (now + 401s) -> steering.decide returns hold_expired!
        env["clock"].now = expected_hold_until + timedelta(seconds=1)
        expired_req = {
            "request_id": "req_too_late",
            "person_steering_id": "ps_ext",
            "root_task_id": "root_1",
            "decision": {
                "type": "decided",
                "actions": [
                    {"task_id": "sub_1", "action": {"type": "release"}},
                    {"task_id": "sub_2", "action": {"type": "release"}},
                ],
            },
        }
        expired_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=expired_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", expired_req, expired_reply)
        assert expired_reply["outcome"] == "hold_expired"


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", BACKENDS)
async def test_intent_set_v0_optimistic_concurrency_broadcast_team_view_and_closed(
    backend: str,
    tmp_path: Path,
) -> None:
    """A2 + C06: intent.set supports implicit v0 -> v1 -> conflict -> v2 -> closed, broadcasts intent_changed, and syncs TeamView."""

    with backend_storage(backend, tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_request_with_subtasks(
            repo,
            person_ref=env["alice_ref"],
            now=now,
            subtasks=(("sub_1", "worker_1", "Worker"), ("sub_2", "worker_2", "Worker")),
        )
        stack = _build_service_stack(env)
        ops: TaskOperations = stack["ops"]

        # 1. Wrong sender / bad authority / wrong root.
        req_v1 = {
            "request_id": "intent_req_1",
            "root_task_id": "root_1",
            "seen_version": 0,
            "text": "Produce Q4 US report only; skip EU.",
        }
        with pytest.raises(FrameRefused) as wrong_sender:
            await ops.handle(_lead_frame(kind="intent.set", body=req_v1, roles=("worker_host",), session_role="worker"))
        assert wrong_sender.value.code == "wrong_sender"

        wrong_root_req = {**req_v1, "request_id": "intent_wrong_root", "root_task_id": "root_other"}
        wrong_root_reply = await ops.handle(
            _lead_frame(kind="intent.set", body=wrong_root_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("intent.set", wrong_root_req, wrong_root_reply)
        assert wrong_root_reply["outcome"] == "not_own_request"

        # 2. Missing root task -> not_found.
        missing_req = {**req_v1, "request_id": "intent_missing", "root_task_id": "root_nonexistent"}
        missing_reply = await ops.handle(
            _lead_frame(kind="intent.set", body=missing_req, token_root_task_id="root_nonexistent", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("intent.set", missing_req, missing_reply)
        assert missing_reply["outcome"] == "not_found"

        # 3. First write with implicit seen_version=0 -> version=1 + ledger.fact(intent_changed) to lead + both workers!
        reply_v1 = await ops.handle(
            _lead_frame(kind="intent.set", body=req_v1, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("intent.set", req_v1, reply_v1)
        assert reply_v1 == {"outcome": "ok", "version": 1}

        assert len(stack["js"].published) == 3
        facts_by_recipient = {
            msg["audience"]["id"]: msg["body"]
            for _s, msg in stack["js"].published
            if msg["kind"] == "ledger.fact"
        }
        assert set(facts_by_recipient) == {"lead_1", "worker_1", "worker_2"}
        assert facts_by_recipient["lead_1"]["task_id"] == "root_1"
        assert facts_by_recipient["worker_1"]["task_id"] == "sub_1"
        assert facts_by_recipient["worker_2"]["task_id"] == "sub_2"
        for fact_body in facts_by_recipient.values():
            assert fact_body["fact"] == {
                "type": "intent_changed",
                "root_task_id": "root_1",
                "version": 1,
                "text": "Produce Q4 US report only; skip EU.",
            }
        assert len(stack["view"].synced_requests) == 1

        # 4. Idempotent retry with same request_id returns cached v1 without extra broadcasts.
        replay_v1 = await ops.handle(
            _lead_frame(kind="intent.set", body=req_v1, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        assert replay_v1 == reply_v1
        assert len(stack["js"].published) == 3

        # 5. Stale seen_version=0 with new request_id -> changed_since_read(current_version=1).
        stale_req = {
            "request_id": "intent_req_stale",
            "root_task_id": "root_1",
            "seen_version": 0,
            "text": "Stale overwrite",
        }
        stale_reply = await ops.handle(
            _lead_frame(kind="intent.set", body=stale_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("intent.set", stale_req, stale_reply)
        assert stale_reply["outcome"] == "changed_since_read"
        assert stale_reply["current_version"] == 1

        # 6. Valid bump seen_version=1 -> version=2.
        req_v2 = {
            "request_id": "intent_req_2",
            "root_task_id": "root_1",
            "seen_version": 1,
            "text": "Produce Q4 US report with executive summary.",
        }
        reply_v2 = await ops.handle(
            _lead_frame(kind="intent.set", body=req_v2, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("intent.set", req_v2, reply_v2)
        assert reply_v2 == {"outcome": "ok", "version": 2}
        stored_intent = repo.get_request_intent(TEAM, "root_1")
        assert stored_intent is not None and stored_intent.version == 2

        # 7. Stopping root request refuses intent.set with request_closed!
        repo.record_service_task_stop(team_id=TEAM, task_id="root_1", stop_id="stop_root_1", now=now + timedelta(seconds=5))
        closed_req = {
            "request_id": "intent_req_closed",
            "root_task_id": "root_1",
            "seen_version": 2,
            "text": "Too late",
        }
        closed_reply = await ops.handle(
            _lead_frame(kind="intent.set", body=closed_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("intent.set", closed_req, closed_reply)
        assert closed_reply["outcome"] == "request_closed"


@pytest.mark.asyncio
async def test_tasks_progress_steering_mapping_c07_and_gateway_render(tmp_path: Path) -> None:
    """A2 + C07: tasks.progress.reply.steering maps every session state accurately and gateway renders plain language."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_request_with_subtasks(
            repo,
            person_ref=env["alice_ref"],
            now=now,
            subtasks=(
                ("sub_1", "worker_1", "Worker"),
                ("sub_2", "worker_2", "Worker"),
                ("sub_off", "worker_off", "Worker"),
            ),
        )
        stack = _build_service_stack(env, offline_agents={"worker_off"})
        ops: TaskOperations = stack["ops"]

        async def _progress() -> dict[str, Any]:
            req_id = f"prog_{uuid.uuid4().hex[:8]}"
            req = {"request_id": req_id, "conversation_id": "conv_1"}
            res = await ops.handle(
                _verify(env, "tasks.progress", req, person_ref=env["alice_ref"], command_id=req_id)
            )
            _validate_request_and_reply("tasks.progress", req, res)
            return res

        # 1. Before any steering: no steering block.
        p0 = await _progress()
        assert "steering" not in p0

        # 2. Steer -> collecting (2 held, 1 unreachable -> total 3) => wire state "with_lead", held=2, reached=0, total=3.
        await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_prog_1", "task_id": "root_1", "text": "Switch focus"},
                person_ref=env["alice_ref"],
                command_id="ps_prog_1",
            )
        )
        p1 = await _progress()
        assert p1["steering"] == {"state": "with_lead", "held": 2, "reached": 0, "total": 3}
        rendered_p1 = GatewayTaskProgressService.render(p1)
        assert "being reviewed by the team lead (2 of 3 workers paused)." in rendered_p1

        # 3. Lead decides: sub_1 guidance, sub_2 stop, sub_off guidance -> passed_on, held=0, reached=0, total=3.
        dec_reply = await ops.handle(
            _lead_frame(
                kind="steering.decide",
                body={
                    "request_id": "req_prog_dec",
                    "person_steering_id": "ps_prog_1",
                    "root_task_id": "root_1",
                    "decision": {
                        "type": "decided",
                        "actions": [
                            {"task_id": "sub_1", "action": {"type": "guidance", "source": "lead", "text": "Focus on US"}},
                            {"task_id": "sub_2", "action": {"type": "stop", "reason": "Dropped"}},
                            {"task_id": "sub_off", "action": {"type": "guidance", "source": "lead", "text": "Focus on US"}},
                        ],
                    },
                },
                token_root_task_id="root_1",
                person_ref=env["alice_ref"],
            )
        )
        assert dec_reply["outcome"] == "ok"
        sub1_steer_id = next(item["steer_id"] for item in dec_reply["sent"] if item["task_id"] == "sub_1")

        p2 = await _progress()
        assert p2["steering"] == {"state": "passed_on", "held": 0, "reached": 0, "total": 3}

        # 4. sub_1 sends task.progress(steering_seen=...) -> reached=1; sub_2 finishes cancelled -> reached=2!
        await stack["custody"].handle_task_progress_copy(
            _signed_worker_delivery(
                env,
                kind="task.progress",
                body={
                    "task_id": "sub_1",
                    "sequence": 1,
                    "custody_token": 1,
                    "status": "Applying new focus",
                    "state": "working",
                    "steering_seen": sub1_steer_id,
                },
                worker_agent_id="worker_1",
                replay_key="prog_seen_sub1",
            )
        )
        p3 = await _progress()
        assert p3["steering"] == {"state": "passed_on", "held": 0, "reached": 1, "total": 3}

        repo.record_task_result_copy(
            team_id=TEAM,
            task_id="sub_2",
            sender_agent_id="worker_2",
            sender_is_team_services=False,
            outcome_state="cancelled",
            outcome_custody_token=1,
            now=now + timedelta(seconds=2),
        )
        p4 = await _progress()
        assert p4["steering"] == {"state": "passed_on", "held": 0, "reached": 2, "total": 3}
        rendered_p4 = GatewayTaskProgressService.render(p4)
        assert "passed on to workers (2 of 3 workers confirmed)." in rendered_p4

        # 5. Second steering session times out -> timed_out + explicit timeout warning in gateway render!
        env["clock"].now = now + timedelta(seconds=10)
        await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_prog_timeout", "task_id": "root_1", "text": "Urgent change"},
                person_ref=env["alice_ref"],
                command_id="ps_prog_timeout",
            )
        )
        env["clock"].now = now + timedelta(seconds=311)
        await stack["steering"].scan_due_sessions()
        p5 = await _progress()
        assert p5["steering"]["state"] == "timed_out"
        assert p5["steering"]["held"] == 0
        assert p5["steering"]["total"] == 2  # sub_1 (held) + sub_off (unreachable)
        rendered_p5 = GatewayTaskProgressService.render(p5)
        assert "did not respond before the hold timed out" in rendered_p5
        assert "sent directly to workers as written" in rendered_p5


@pytest.mark.asyncio
async def test_tasks_progress_zero_hold_and_decisions_ahead_lifecycle_c07(tmp_path: Path) -> None:
    """A2 + C07: 0-hold session moves with_lead -> passed_on on lead steering_seen; decisions_ahead tracks reached."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_task(
            repo,
            task_id="root_solo",
            root_task_id="root_solo",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_solo",
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        stack = _build_service_stack(env)
        ops: TaskOperations = stack["ops"]

        # 0-hold steer (no subtasks) starts as with_lead (held=0, reached=0, total=0).
        await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_solo", "task_id": "root_solo", "text": "Keep it brief"},
                person_ref=env["alice_ref"],
                command_id="ps_solo",
            )
        )
        p_before = await ops.handle(
            _verify(env, "tasks.progress", {"request_id": "p_solo_1", "conversation_id": "conv_solo"}, person_ref=env["alice_ref"], command_id="p_solo_1")
        )
        assert p_before["steering"] == {"state": "with_lead", "held": 0, "reached": 0, "total": 0}
        assert "Latest message: with the team lead." in GatewayTaskProgressService.render(p_before)

        # Lead sends task.progress(steering_seen="ps_solo") -> transitions to passed_on!
        await stack["custody"].handle_task_progress_copy(
            _signed_worker_delivery(
                env,
                kind="task.progress",
                body={
                    "task_id": "root_solo",
                    "sequence": 1,
                    "custody_token": 1,
                    "status": "Keeping it brief",
                    "state": "working",
                    "steering_seen": "ps_solo",
                },
                worker_agent_id="lead_1",
                replay_key="prog_lead_seen_solo",
            )
        )
        p_after = await ops.handle(
            _verify(env, "tasks.progress", {"request_id": "p_solo_2", "conversation_id": "conv_solo"}, person_ref=env["alice_ref"], command_id="p_solo_2")
        )
        assert p_after["steering"] == {"state": "passed_on", "held": 0, "reached": 0, "total": 0}
        assert "Latest message: received by the team lead." in GatewayTaskProgressService.render(p_after)

        # decisions_ahead direct-forward session: passed_on with total=1, reached 0 -> 1 on worker steering_seen!
        _seed_task(
            repo,
            task_id="root_da",
            root_task_id="root_da",
            parent_task_id=None,
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_da",
            target_id="lead_1",
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        da_json = serialize_decisions_ahead([{"decision_id": "d_fwd", "kind": "forward_steering_to_holders"}])
        _seed_task(
            repo,
            task_id="sub_da",
            root_task_id="root_da",
            parent_task_id="root_da",
            person_ref=env["alice_ref"],
            now=now,
            conversation_id="conv_da",
            target_id="worker_da",
            claim_by=("worker_da", "Worker", "worker"),
        )
        with repo._connect() as conn:
            conn.begin_write()
            p = repo.dialect.bind
            conn.execute(
                f"UPDATE team_services_task_custody SET decisions_ahead_json = {p} WHERE team_id = {p} AND task_id = {p}",
                (da_json, TEAM, "sub_da"),
            )
            conn.commit()
        stack["js"].published.clear()
        await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_da_prog", "task_id": "root_da", "text": "Direct to worker"},
                person_ref=env["alice_ref"],
                command_id="ps_da_prog",
            )
        )
        direct_msg = next(
            msg for _s, msg in stack["js"].published
            if msg["kind"] == "task.steer" and msg["body"]["task_id"] == "sub_da"
        )
        p_da_0 = await ops.handle(
            _verify(env, "tasks.progress", {"request_id": "p_da_1", "conversation_id": "conv_da"}, person_ref=env["alice_ref"], command_id="p_da_1")
        )
        assert p_da_0["steering"] == {"state": "passed_on", "held": 0, "reached": 0, "total": 1}

        await stack["custody"].handle_task_progress_copy(
            _signed_worker_delivery(
                env,
                kind="task.progress",
                body={
                    "task_id": "sub_da",
                    "sequence": 1,
                    "custody_token": 1,
                    "status": "Saw direct steering",
                    "state": "working",
                    "steering_seen": direct_msg["body"]["steer_id"],
                },
                worker_agent_id="worker_da",
                replay_key="prog_seen_da",
            )
        )
        p_da_1 = await ops.handle(
            _verify(env, "tasks.progress", {"request_id": "p_da_2", "conversation_id": "conv_da"}, person_ref=env["alice_ref"], command_id="p_da_2")
        )
        assert p_da_1["steering"] == {"state": "passed_on", "held": 0, "reached": 1, "total": 1}
        sess_da = repo.get_steering_session(TEAM, "ps_da_prog")
        assert sess_da is not None and sess_da.state == STEERING_STATE_PASSED_ON


@pytest.mark.asyncio
async def test_f10_extend_hold_refuses_without_consuming_extension_when_clamped_not_later(
    tmp_path: Path,
) -> None:
    """F10: extend_hold refuses without spending extension_used when clamped_upper <= session.hold_until."""

    with backend_storage("sqlite", tmp_path) as settings:
        env = _setup_env(settings, tmp_path)
        now = env["clock"].now
        repo: TeamCustodyRepository = env["custody_repo"]
        _seed_request_with_subtasks(
            repo,
            person_ref=env["alice_ref"],
            now=now,
            subtasks=(("sub_1", "worker_1", "Worker"),),
        )
        stack = _build_service_stack(env, hold_seconds=300)
        ops: TaskOperations = stack["ops"]

        await ops.handle(
            _verify(
                env,
                "tasks.steer",
                {"steer_id": "ps_f10", "task_id": "root_1", "text": "Wait"},
                person_ref=env["alice_ref"],
                command_id="ps_f10",
            )
        )
        # Immediately at t=0, session.hold_until == now + 300s == max_hold_until.
        # Asking for +600s clamps to max_hold_until == session.hold_until -> must refuse WITHOUT spending extension_used!
        noop_req = {
            "request_id": "req_ext_noop",
            "person_steering_id": "ps_f10",
            "root_task_id": "root_1",
            "decision": {
                "type": "extend_hold",
                "until": format_timestamp(now + timedelta(seconds=600)),
            },
        }
        noop_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=noop_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", noop_req, noop_reply)
        assert noop_reply["outcome"] == "not_own_request"
        sess_mid = repo.get_steering_session(TEAM, "ps_f10")
        assert sess_mid is not None and sess_mid.extension_used is False

        # Once time advances by 60s, max_hold_until = now + 360s > session.hold_until -> the single extension succeeds!
        env["clock"].now = now + timedelta(seconds=60)
        ok_req = {
            "request_id": "req_ext_ok",
            "person_steering_id": "ps_f10",
            "root_task_id": "root_1",
            "decision": {
                "type": "extend_hold",
                "until": format_timestamp(now + timedelta(seconds=360)),
            },
        }
        ok_reply = await ops.handle(
            _lead_frame(kind="steering.decide", body=ok_req, token_root_task_id="root_1", person_ref=env["alice_ref"])
        )
        _validate_request_and_reply("steering.decide", ok_req, ok_reply)
        assert ok_reply["outcome"] == "ok"
        assert ok_reply["state"] == "hold_extended"
        sess_after = repo.get_steering_session(TEAM, "ps_f10")
        assert sess_after is not None and sess_after.extension_used is True
