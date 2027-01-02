"""Step 8 Checkpoint 2: ``tasks.progress``, ``tasks.probe`` and ``tasks.steer`` on the team services,
and the holder's handling of a person's ``task.steer`` (A2, A3, C02, C03, C09).

Team services (SQLite and PostgreSQL):

- ``tasks.progress``: where the person's request in one conversation stands, with the shared
  blocker and activity read (a waiting root with a pending access request), the child
  breakdown with queue status, the plan's phase, the chat (``delivery_ref``) rule and
  cross-person refusal.
- ``tasks.probe``: the gateway's clarifying-question parent check; known only for the
  person's own open task.
- ``tasks.steer``: accepted guidance is stored with its signed ``task.steer`` to the holder's
  control queue before the reply; ``not_started`` is retried and later accepted;
  ``request_finished``, ``feature_off`` (the holder type's real ``mid_turn_steering`` setting,
  bypassed while the task waits for the person's answer), ``not_allowed`` (another person's
  task, a file that is not theirs, a reused id) are stored final answers.
- C03: a holder's ``delivery.refused`` for accepted guidance becomes one person notice with
  the excerpt, through the work inbox; the record goes with the person's departure.

Holder (the lead):

- C02: a person's guidance for a task waiting on its question resumes the live paused turn,
  or becomes recovery guidance after a restart, with mid-turn steering off too; refused as
  stale when the restart fallback is off. A local wait (access request) is not answered by it.
- Proactive guidance: files verified in ``UA1_BLOBS`` are recorded on the request's
  conversation turn and the task's history; duplicates are idempotent with zero direct
  auto-forwarding to delegated subtasks (Phase 4 Step 5 A6); mid-turn steering off
  refuses it (``DeliveryRefused``, which the team services turn into the person notice).
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.protocol1_control_work import (
    DecodedTaskSteer,
    apply_protocol1_task_steer,
)
from runtime_settings.requester_waits import (
    INTERRUPT_REQUEST_EVENT,
    INTERRUPT_WAITS_ON_REQUESTER_KEY,
)
from custom_agents.task_steering_runtime import (
    ANSWER_TAKEN_LIVE,
    ANSWER_TAKEN_RECOVERY,
)
from runtime_settings.requester_waits import INTERRUPT_RESPONSE_RECOVERY_EVENT
from custom_messages.contracts.attachments_v1 import (
    AttachmentStorageRef,
    UserTaskAttachment,
)
from custom_messages.contracts.task_v1 import (
    TaskHistoryEntry,
    TaskSteeringInterruptRecord,
)
from custom_messages.enums import PlanStatus, ProgressState, TaskSteeringType
from custom_messages.records.plans import PlanRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, sign_frame, verify_frame
from custom_transport.protocol1.authority_tokens import command_token
from custom_transport.protocol1.blobs import BlobOwner
from custom_transport.protocol1.live import build_frame
from custom_transport.protocol1.work_blobs import encode_protocol1_attachment
from storage.protocol1_durable_types import DeliveryRefused
from runtime_settings.instance_config import GatewayInstanceConfig
from storage.access_repository import AccessRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.team_custody_fsm import STATE_CLAIMED
from storage.team_custody_repository import PersonSteerRefused, TeamCustodyRepository
from team_services.person_steering import PersonSteeringService, refusal_notice_id
from team_services.process import mid_turn_steering_settings, team_operations
from runtime_settings.task_blocker_rules import ACCESS_REQUESTS_BLOCKER
from team_services.tasks import (
    STEER_FEATURE_OFF,
    STEER_FILE_REFUSED,
    STEER_NOT_STARTED,
    STEER_NOT_YOURS,
    STEER_REQUEST_FINISHED,
    STEER_ROOT_ONLY,
    STEER_STOPPING,
    TASK_KINDS,
    TaskOperations,
)
from team_services.work_inbox import TeamWorkInbox
from tests.protocol1_custody_support import InMemoryBlobStore as _InMemoryBlobStore
from tests.protocol1_custody_support import MiniTaskManager as _MiniTaskManager
from tests.protocol1_custody_support import make_agent as _make_agent
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM, _FakeClock
from tests.test_step8_tasks_inventory_cancel import (
    _access_request,
    _save_held_records,
    _saved_task,
    _seed_task,
    _setup_env,
)
from ua_kernel.durable_owner_scope import manager_durable_scope_id

NOW = datetime.fromisoformat("2026-03-01T12:00:00+00:00")
OWNER_SCOPE = f"team_services:{TEAM}"


# -- team services helpers -------------------------------------------------------------


def _verify(env: dict[str, Any], kind: str, body: Mapping[str, Any], *, person_ref: str, command_id: str) -> Any:
    """A gateway command frame whose command token binds ``command_id`` (``steer_id`` for tasks.steer)."""

    clock: _FakeClock = env["clock"]
    sender = env["gw_id"]
    token = command_token(sender, team=TEAM, command_id=command_id, person_ref=person_ref, issued=clock.now)
    subject = f"ua.v1.{TEAM}.{sender.certificate.runtime}.svc.team"
    unsigned = build_frame(
        kind,
        dict(body),
        {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        issuer=sender.issuer(TEAM),
        issued=clock.now,
        subject=subject,
        authority=token,
    )
    signed = sign_frame(unsigned, sender.keys.application_key)
    return verify_frame(
        json.dumps(signed, separators=(",", ":")).encode("utf-8"),
        trust=env["trust"].store,
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services"),
        arrived_on=subject,
        now=clock.now,
        replay=lambda _key: None,
    )


class _OwnedBlobs:
    """Blobs each person registered, as ``BlobService.attachment_owned_by`` checks them."""

    def __init__(self) -> None:
        self.owned: set[tuple[str, str]] = set()

    async def attachment_owned_by(self, ref: Mapping[str, Any], *, person_ref: str) -> bool:
        return (str(ref.get("sha256")), person_ref) in self.owned


def _steer_env(env: dict[str, Any], *, steering_settings: Optional[dict[str, dict[str, Any]]] = None) -> dict[str, Any]:
    clock: _FakeClock = env["clock"]
    steering = PersonSteeringService(
        team_id=TEAM,
        repository=env["custody_repo"],
        outbox_fn=lambda: env["outbox"],
        installation_fn=lambda: INSTALLATION,
        clock=lambda: clock.now,
    )
    settings = steering_settings or {}
    blobs = _OwnedBlobs()
    ops = TaskOperations(
        team_id=TEAM,
        custody_repository=env["custody_repo"],
        custody_service=env["custody_service"],
        stopper=env["stopper"],
        people=env["people"],
        schedule_store=env["schedule_store"],
        plan_repository=env["plan_repo"],
        activity=env["activity"],
        steering=steering,
        mid_turn_steering_for=lambda agent_type: settings.get(agent_type or "", {"enabled": True}),
        attachment_owned_by=blobs.attachment_owned_by,
        lead_agent_type="TeamArchitect",
        clock=lambda: clock.now,
    )
    return {"ops": ops, "steering": steering, "blobs": blobs}


def _outbox_entries(outbox_repo: Protocol1DurableOutboxRepository, kind: str) -> list[dict[str, Any]]:
    p = outbox_repo.dialect.bind
    with outbox_repo._connect() as conn:  # type: ignore[attr-defined]
        rows = conn.execute(
            f"SELECT message_id, primary_subject, correlation_json, primary_frame_text FROM protocol1_durable_outbox "
            f"WHERE owner_scope = {p} AND kind = {p} ORDER BY created_at_utc ASC, message_id ASC",
            (OWNER_SCOPE, kind),
        ).fetchall()
    return [
        {
            "message_id": str(row["message_id"]),
            "subject": str(row["primary_subject"]),
            "correlation": json.loads(str(row["correlation_json"] or "{}")),
            "frame": json.loads(str(row["primary_frame_text"])),
        }
        for row in rows
    ]


def _steer_body(steer_id: str, task_id: str, text: str = "Use metric units.", **extra: Any) -> dict[str, Any]:
    return {"steer_id": steer_id, "task_id": task_id, "text": text, **extra}


# -- tasks.progress -----------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_progress_active_request_blocker_children_and_refusals(backend: str, tmp_path: Path) -> None:
    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        clock: _FakeClock = env["clock"]
        access_repo: AccessRepository = env["access_repo"]

        _seed_task(
            repo, task_id="root_p", person_ref=env["alice_ref"], now=clock.now, conversation_id="conv_p",
            delivery_ref="dr_alice_0000000000000001", claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo, task_id="child_run", root_task_id="root_p", parent_task_id="root_p", person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1), target_kind="pool", target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            repo, task_id="child_queued", root_task_id="root_p", parent_task_id="root_p",
            person_ref=env["alice_ref"], now=clock.now + timedelta(seconds=2), target_kind="pool", target_id="Writer",
        )
        _seed_task(
            repo, task_id="child_done", root_task_id="root_p", parent_task_id="root_p", person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=3), target_kind="pool", target_id="Analyst",
            claim_by=("worker_2", "Analyst", "worker"), complete=True,
        )
        _save_held_records(
            env["runtime_state_repo"], owner_agent_id="lead_1", task_id="root_p",
            task=_saved_task(
                "root_p", state="waiting",
                history=[{"timestamp": (clock.now - timedelta(seconds=30)).isoformat(), "summary": "Waiting on research."}],
            ),
        )
        access_repo.create_request(_access_request("areq_p", task_id="child_run", person_id="usr_alice", now=clock.now))
        scope = manager_durable_scope_id(team_id=TEAM, named_agent_type="TeamArchitect")
        env["plan_repo"].save_plan(
            PlanRecord(plan_id="plan_p", root_task_id="root_p", owner_agent_id=scope, team_id=TEAM,
                       plan_summary="Research then write", status=PlanStatus.ACTIVE)
        )

        async def _run() -> None:
            body = {"request_id": "prog_1", "conversation_id": "conv_p", "delivery_ref": "dr_alice_0000000000000001"}
            reply = await ops.handle(_verify(env, "tasks.progress", body, person_ref=env["alice_ref"], command_id="prog_1"))
            assert reply["outcome"] == "ok" and reply["state"] == "active"
            assert reply["root_task_id"] == "root_p"
            assert reply["root_state"] == "waiting"
            assert reply["blocker"] == ACCESS_REQUESTS_BLOCKER.format(ids="areq_p")
            assert reply["last_activity"] == "Waiting on research."
            assert reply["plan_phase"] == "Research then write"
            assert reply["plan_status"] == "active"
            children = {child["task_id"]: child for child in reply["children"]}
            assert children["child_run"] == {
                "task_id": "child_run", "state": "accepted", "queue_status": "running",
                "agent_type": "Researcher", "holder": "worker_1",
                "last_updated_at": children["child_run"]["last_updated_at"],
            }
            assert children["child_queued"]["queue_status"] == "queued"
            assert children["child_queued"]["agent_type"] == "Writer"
            assert children["child_done"]["queue_status"] == "finished"
            assert children["child_done"]["state"] == "completed"

            # Another chat of the same conversation does not match (the lead's former delivery_ref rule).
            other_chat = {"request_id": "prog_2", "conversation_id": "conv_p", "delivery_ref": "dr_alice_0000000000000009"}
            idle = await ops.handle(_verify(env, "tasks.progress", other_chat, person_ref=env["alice_ref"], command_id="prog_2"))
            assert idle == {"outcome": "ok", "state": "idle", "children": []}

            # Another person asking about Alice's conversation gets idle, never Alice's request.
            bob = await ops.handle(
                _verify(env, "tasks.progress", {"request_id": "prog_3", "conversation_id": "conv_p"},
                        person_ref=env["bob_ref"], command_id="prog_3")
            )
            assert bob == {"outcome": "ok", "state": "idle", "children": []}

            disabled = await ops.handle(
                _verify(env, "tasks.progress", {"request_id": "prog_4", "conversation_id": "conv_p"},
                        person_ref=env["disabled_ref"], command_id="prog_4")
            )
            assert disabled["outcome"] == "not_allowed"

        asyncio.run(_run())


# -- tasks.probe ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_probe_knows_only_the_persons_open_task(backend: str, tmp_path: Path) -> None:
    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = env["ops"]
        clock: _FakeClock = env["clock"]
        _seed_task(repo, task_id="root_q", person_ref=env["alice_ref"], now=clock.now,
                   claim_by=("lead_1", "TeamArchitect", "lead"))
        _save_held_records(
            env["runtime_state_repo"], owner_agent_id="lead_1", task_id="root_q",
            task=_saved_task("root_q", state="waiting", task_state=[("waiting", (clock.now - timedelta(minutes=2)).isoformat())]),
        )
        _seed_task(repo, task_id="root_done", person_ref=env["alice_ref"], now=clock.now,
                   claim_by=("lead_1", "TeamArchitect", "lead"), complete=True)

        async def _probe(task_id: str, person_ref: str, request_id: str) -> dict[str, Any]:
            body = {"request_id": request_id, "task_id": task_id}
            return await ops.handle(_verify(env, "tasks.probe", body, person_ref=person_ref, command_id=request_id))

        async def _run() -> None:
            known = await _probe("root_q", env["alice_ref"], "probe_1")
            assert known == {
                "outcome": "ok",
                "known": True,
                "state": "waiting",
                "last_update_at": format_timestamp(clock.now - timedelta(minutes=2)),
            }
            # A finished parent ends the gateway's waiting question.
            assert await _probe("root_done", env["alice_ref"], "probe_2") == {"outcome": "ok", "known": False}
            # Another person's task, an unknown task and a disabled person leak nothing.
            assert await _probe("root_q", env["bob_ref"], "probe_3") == {"outcome": "ok", "known": False}
            assert await _probe("root_missing", env["alice_ref"], "probe_4") == {"outcome": "ok", "known": False}
            assert await _probe("root_q", env["disabled_ref"], "probe_5") == {"outcome": "ok", "known": False}

        asyncio.run(_run())


# -- tasks.steer ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_steer_stores_signed_task_steer_before_accepting(backend: str, tmp_path: Path) -> None:
    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        steer = _steer_env(env)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = steer["ops"]
        clock: _FakeClock = env["clock"]
        _seed_task(repo, task_id="root_s", person_ref=env["alice_ref"], now=clock.now, conversation_id="conv_s",
                   delivery_ref="dr_alice_0000000000000001", claim_by=("lead_1", "TeamArchitect", "lead"))
        sha = "A" * 43
        steer["blobs"].owned.add((sha, env["alice_ref"]))
        attachment = {
            "attachment_id": "att_1",
            "kind": "document",
            "blob": {"sha256": sha, "size": 12, "media_type": "text/plain", "name": "notes.txt"},
        }
        replied = {"author": "assistant", "text": "Should I use imperial units?", "shortened": False}
        body = _steer_body("steer_ok", "root_s", attachments=[attachment], replied_message=replied)

        async def _run() -> None:
            reply = await ops.handle(_verify(env, "tasks.steer", body, person_ref=env["alice_ref"], command_id="steer_ok"))
            assert reply == {"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": False}
            entries = _outbox_entries(env["outbox_repo"], "task.steer")
            assert len(entries) == 1
            frame = entries[0]["frame"]
            assert frame["audience"]["target"] == "agent" and frame["audience"]["id"] == "lead_1"
            assert ".work.control.lead_1" in entries[0]["subject"]
            assert frame["body"] == {
                "task_id": "root_s",
                "steer_id": "steer_ok",
                "person_steering_id": "steer_ok",
                "action": {
                    "type": "guidance",
                    "source": "person_as_is",
                    "text": "Use metric units.",
                    "attachments": [attachment],
                    "replied_message": replied,
                },
            }
            record = repo.person_steer_for_message(TEAM, entries[0]["message_id"])
            assert record is not None and record.steer_id == "steer_ok" and record.text_excerpt == "Use metric units."
            assert record.holder_agent_id == "lead_1" and record.person_ref == env["alice_ref"]

            # A repeat answers from the stored outcome and sends nothing more.
            repeat = await ops.handle(_verify(env, "tasks.steer", body, person_ref=env["alice_ref"], command_id="steer_ok"))
            assert repeat == {"outcome": "ok", "state": "accepted", "holds_sent": 0, "duplicate": True}
            assert len(_outbox_entries(env["outbox_repo"], "task.steer")) == 1

            # Another person reusing the id is refused and never sees Alice's answer.
            bob = await ops.handle(
                _verify(env, "tasks.steer", _steer_body("steer_ok", "root_s"), person_ref=env["bob_ref"], command_id="steer_ok")
            )
            assert bob["outcome"] == "not_allowed"

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_tasks_steer_refusals_retries_and_feature_off(backend: str, tmp_path: Path) -> None:
    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        steer = _steer_env(env, steering_settings={"Researcher": {"enabled": False}})
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = steer["ops"]
        clock: _FakeClock = env["clock"]
        _seed_task(repo, task_id="root_queued", person_ref=env["alice_ref"], now=clock.now)
        _seed_task(repo, task_id="root_done", person_ref=env["alice_ref"], now=clock.now,
                   claim_by=("lead_1", "TeamArchitect", "lead"), complete=True)
        _seed_task(repo, task_id="root_bob", person_ref=env["bob_ref"], now=clock.now,
                   claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="child_part", root_task_id="root_bob_free", parent_task_id="root_bob_free",
                   person_ref=env["alice_ref"], now=clock.now, target_kind="pool", target_id="Researcher",
                   claim_by=("worker_2", "Researcher", "worker"))
        _seed_task(repo, task_id="root_stopping", person_ref=env["alice_ref"], now=clock.now,
                   claim_by=("lead_1", "TeamArchitect", "lead"))
        _seed_task(repo, task_id="root_files", person_ref=env["alice_ref"], now=clock.now,
                   claim_by=("lead_1", "TeamArchitect", "lead"))
        # Worker-held tasks whose agent type has mid-turn steering off.
        for task_id in ("task_off", "task_waits"):
            _seed_task(repo, task_id=task_id, person_ref=env["alice_ref"], now=clock.now, target_kind="pool",
                       target_id="Researcher", claim_by=("worker_1", "Researcher", "worker"))
        started = (clock.now - timedelta(minutes=3)).isoformat()
        asked = (clock.now - timedelta(minutes=1)).isoformat()
        _save_held_records(
            env["runtime_state_repo"], owner_agent_id="worker_1", task_id="task_waits",
            task=_saved_task(
                "task_waits", state="waiting", task_state=[("in_progress", started), ("waiting", asked)],
                history=[{"timestamp": asked, "summary": "Asked the person.",
                          "details": {"event": INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY: True}}],
            ),
        )

        async def _steer(steer_id: str, task_id: str, person_ref: Optional[str] = None, **extra: Any) -> dict[str, Any]:
            body = _steer_body(steer_id, task_id, **extra)
            return await ops.handle(
                _verify(env, "tasks.steer", body, person_ref=person_ref or env["alice_ref"], command_id=steer_id)
            )

        async def _run() -> None:
            # Not started: the gateway retries, and nothing is stored, so the retry is accepted once claimed.
            assert await _steer("s_queued", "root_queued") == {"outcome": "not_started", "message": STEER_NOT_STARTED}
            assert (await _steer("s_unknown", "root_never"))["outcome"] == "not_started"
            claim = repo.process_claim(
                team_id=TEAM, task_id="root_queued", claimant_agent_id="lead_1", claimant_runtime_id="rt_lead_1",
                claimant_agent_type="TeamArchitect", claimant_roles=frozenset({"lead_host"}),
                claimant_agent_types=frozenset({"TeamArchitect"}), claimant_session_role="lead",
                custody_window={"renewed_by": "host_record", "seconds": 300}, now=clock.now,
            )
            assert claim.decision == "confirmed"
            assert (await _steer("s_queued", "root_queued"))["outcome"] == "ok"

            # Final answers are stored: a repeat gets the same answer even after things change.
            finished = await _steer("s_done", "root_done")
            assert finished == {"outcome": "request_finished", "message": STEER_REQUEST_FINISHED}
            assert await _steer("s_done", "root_done") == finished
            assert await _steer("s_bob", "root_bob") == {"outcome": "not_allowed", "message": STEER_NOT_YOURS}
            # Guidance goes to the request, never to one of its delegated parts.
            assert await _steer("s_child", "child_part") == {"outcome": "not_allowed", "message": STEER_ROOT_ONLY}

            await env["custody_service"].stop_task_from_service("root_stopping", stop_id="stop_1", reason="stop")
            assert await _steer("s_stopping", "root_stopping") == {"outcome": "request_finished", "message": STEER_STOPPING}

            # C03: the holder type's real mid_turn_steering setting decides feature_off ...
            assert await _steer("s_off", "task_off") == {"outcome": "feature_off", "message": STEER_FEATURE_OFF}
            # ... except for the answer to the task's own question, taken with the setting off as before.
            assert (await _steer("s_waits", "task_waits"))["outcome"] == "ok"

            # A file that is not the person's (or is gone) is refused before anything is sent.
            foreign = {"attachment_id": "att_x", "kind": "document",
                       "blob": {"sha256": "B" * 43, "size": 3, "media_type": "text/plain"}}
            assert await _steer("s_files", "root_files", attachments=[foreign]) == {
                "outcome": "not_allowed", "message": STEER_FILE_REFUSED,
            }
            assert len(_outbox_entries(env["outbox_repo"], "task.steer")) == 2

            # The holder changed between the check and the store: not_started, nothing stored.
            from storage.command_outcomes import CommandOnce

            row = repo.get(TEAM, "root_files")
            assert row is not None and row.state == STATE_CLAIMED
            stale = row.__class__(**{**row.__dict__, "holder_agent_id": "lead_old"})
            once = CommandOnce.for_frame(
                repo,
                _verify(env, "tasks.steer", _steer_body("s_race", "root_files"), person_ref=env["alice_ref"],
                        command_id="s_race"),
                team_id=TEAM,
                person_id="usr_alice",
                clock=lambda: clock.now,
                key_taken=lambda _e: {},
                not_stored={},
                logger=ops._logger,
            )
            from custom_messages.wire.models import TasksSteerBody

            with pytest.raises(PersonSteerRefused) as refused:
                steer["steering"].accept_guidance(row=stale, body=TasksSteerBody.model_validate(_steer_body("s_race", "root_files")),
                                                  command_outcome=once.outcome)
            assert refused.value.code == "not_started"
            assert len(_outbox_entries(env["outbox_repo"], "task.steer")) == 2

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_holder_refusal_of_accepted_guidance_tells_the_person_once(backend: str, tmp_path: Path) -> None:
    """C03: delivery.refused for accepted guidance becomes one person notice with the excerpt."""

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        steer = _steer_env(env)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = steer["ops"]
        clock: _FakeClock = env["clock"]
        _seed_task(repo, task_id="root_r", person_ref=env["alice_ref"], now=clock.now, conversation_id="conv_r",
                   delivery_ref="dr_alice_0000000000000001", claim_by=("lead_1", "TeamArchitect", "lead"))
        recorded: list[Any] = []
        inbox = TeamWorkInbox(
            team_id=TEAM,
            live_fn=lambda: None,
            conversations=SimpleNamespace(),  # type: ignore[arg-type]
            outbox_repository=env["outbox_repo"],
            replay_ledger=SimpleNamespace(record_standalone=lambda admission: recorded.append(admission) or "new"),  # type: ignore[arg-type]
            person_steering=steer["steering"],
        )

        async def _run() -> None:
            body = _steer_body("steer_late", "root_r", text="Please also   include the appendix.")
            accepted = await ops.handle(_verify(env, "tasks.steer", body, person_ref=env["alice_ref"], command_id="steer_late"))
            assert accepted["outcome"] == "ok"
            message_id = _outbox_entries(env["outbox_repo"], "task.steer")[0]["message_id"]
            from tests.team_services_support import make_test_verified_frame

            refusal_body = {
                "refused_message_id": message_id, "refused_kind": "task.steer",
                "reason": "task_closed", "task_id": "root_r",
            }
            refusal = SimpleNamespace(
                verified=make_test_verified_frame(
                    "delivery.refused",
                    refusal_body,
                    frame=SimpleNamespace(kind="delivery.refused", issuer=SimpleNamespace(agent="lead_1")),
                ),
                admission="admission_1",
            )
            # SEC-4: forged refusal from a non-holder agent must be ignored and leave the record unclaimed!
            forged_refusal = SimpleNamespace(
                verified=make_test_verified_frame(
                    "delivery.refused",
                    refusal_body,
                    frame=SimpleNamespace(kind="delivery.refused", issuer=SimpleNamespace(agent="rogue_worker")),
                ),
                admission="admission_forged",
            )
            await inbox._handle_delivery_refused(forged_refusal)  # noqa: SLF001
            assert _outbox_entries(env["outbox_repo"], "person.notify") == []

            await inbox._handle_delivery_refused(refusal)  # noqa: SLF001 - the work inbox's own handler
            notices = _outbox_entries(env["outbox_repo"], "person.notify")
            assert len(notices) == 1
            notice = notices[0]["frame"]
            assert notice["audience"] == {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}
            assert notice["body"]["recipient"] == {"type": "person", "delivery_ref": "dr_alice_0000000000000001"}
            assert notice["body"]["notice_id"] == refusal_notice_id("steer_late")
            assert notice["body"]["task_id"] == "root_r" and notice["body"]["conversation_id"] == "conv_r"
            assert "finished, or stopped accepting new messages" in notice["body"]["text"]
            assert "Please also include the appendix." in notice["body"]["text"]
            assert recorded == ["admission_forged", "admission_1"]

            # A repeated refusal tells nobody again; an unrelated refusal is only logged.
            await inbox._handle_delivery_refused(refusal)  # noqa: SLF001
            assert len(_outbox_entries(env["outbox_repo"], "person.notify")) == 1
            assert (
                await steer["steering"].notify_refused(
                    refused_message_id="msg_other", reason="task_closed", sender_agent_id="lead_1"
                )
                is False
            )

            # The record quotes the person, so it goes with their tasks when they leave.
            await env["custody_service"].depart_person(env["alice_ref"], now=clock.now + timedelta(seconds=5))
            assert repo.person_steer_for_message(TEAM, message_id) is None

        asyncio.run(_run())


def test_team_operations_registers_progress_probe_and_steer_and_reads_type_settings(tmp_path: Path) -> None:
    cfg = GatewayInstanceConfig(instance_name="test-instance", instance_root=str(tmp_path))
    fake_host = SimpleNamespace(live=None, records=None, nc=None, refresh_trust=None)
    families = team_operations(cfg, lambda: NOW, host=fake_host)  # type: ignore[arg-type]
    registered = {kind for family in families for kind in family.handlers}
    assert {"tasks.progress", "tasks.probe", "tasks.steer"} <= set(TASK_KINDS) <= registered

    data = cfg.model_dump(mode="json")
    data["agent_types"] = {"Researcher": {"agent": {"mid_turn_steering": {"enabled": False}}}}
    typed = GatewayInstanceConfig.model_validate({**data, "instance_root": str(tmp_path)})
    settings_for = mid_turn_steering_settings(typed)
    assert settings_for("Researcher")["enabled"] is False
    assert settings_for("Researcher").get("allow_restart_fallback") == settings_for("TeamArchitect").get(
        "allow_restart_fallback"
    )
    assert settings_for("TeamArchitect")["enabled"] is True


# -- holder side: a person's task.steer -----------------------------------------------------


class _RecoveryTaskManager(_MiniTaskManager):
    """The mini task manager with the writes a recovered interrupt answer makes."""

    def __init__(self, storage_settings: StorageSettings) -> None:
        super().__init__(storage_settings)
        self.resume_directives: dict[str, list[str]] = {}
        self.enqueued: list[str] = []

    def append_runtime_resume_directive(self, task_id: str, directive: str) -> None:
        self.resume_directives.setdefault(task_id, []).append(directive)

    def update_main_task_state(self, task_id: str, state: ProgressState, timestamp: str) -> None:
        info = self.task_state.tasks[task_id]
        info.state = state
        info.task.task_state.append((state, timestamp))

    def enqueue_task(self, task_id: str, front: bool = False) -> None:
        _ = front
        self.enqueued.append(task_id)


class _TurnStore:
    def __init__(self) -> None:
        self.merged: list[tuple[str, str, list[str]]] = []

    def merge_turn_attachments(self, *, conversation_id: str, task_id: str, attachments: list[Any]) -> int:
        self.merged.append((conversation_id, task_id, [item.attachment_id for item in attachments]))
        return len(attachments)


def _lead(tmp_path: Path, **steering: Any) -> Any:
    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead.db")))
    agent = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage)
    agent.task_manager = _RecoveryTaskManager(storage)
    agent.mid_turn_steering = {"enabled": True, "apply_proactive_guidance_before_tools": True, **steering}
    agent.stores.conversation_store = _TurnStore()
    return agent


def _person_steer(task_id: str, steer_id: str, text: str, attachments: tuple[dict[str, Any], ...] = ()) -> DecodedTaskSteer:
    return DecodedTaskSteer(
        task_id=task_id,
        steer_id=steer_id,
        person_steering_id=steer_id,
        action_type="guidance",
        guidance_source="person_as_is",
        guidance_text=text,
        attachments=attachments,
        replied_message=None,
        sender_agent_id=None,
        sender_runtime="team-services",
        sender_is_team_services=True,
        sender_is_lead=False,
        expires_at=NOW + timedelta(days=7),
    )


def _ask_requester(info: Any, *, started: datetime, asked: datetime) -> None:
    info.task.task_state = [(ProgressState.IN_PROGRESS, started.isoformat()), (ProgressState.WAITING, asked.isoformat())]
    info.state = ProgressState.WAITING
    info.task.execution_history.append(
        TaskHistoryEntry(summary="Asked the person.", timestamp=asked.isoformat(),
                         details={"event": INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY: True})
    )


def test_person_answer_resumes_live_paused_turn_even_with_steering_off(tmp_path: Path) -> None:
    """C02: a person's guidance for a task paused on its question resumes the live turn."""

    lead = _lead(tmp_path, enabled=False)
    info = lead.task_manager.add_task("root_c02", to_named_agent_type=None)
    lead.turn_execution.interrupted_turn_sessions["root_c02"] = SimpleNamespace(
        interrupts=[TaskSteeringInterruptRecord(interrupt_id="int_q", reason={"kind": "clarify"})],
        steering_id="steer_up",
    )

    async def _run() -> None:
        outcome = await apply_protocol1_task_steer(
            lead, task_info=info, decoded=_person_steer("root_c02", "steer_ans", "Cover Q4."), blob_store=None
        )
        assert outcome == ANSWER_TAKEN_LIVE
        pending = lead.turn_execution.pending_interrupt_responses["root_c02"]
        assert pending.steering_type == TaskSteeringType.INTERRUPT_RESPONSE
        assert pending.guidance_text == "Cover Q4."
        assert "steer_ans" in lead.turn_execution.processed_task_steering_ids
        # The same steer again is a duplicate, never a second answer.
        again = await apply_protocol1_task_steer(
            lead, task_info=info, decoded=_person_steer("root_c02", "steer_ans", "Cover Q4."), blob_store=None
        )
        assert again == "duplicate_answer"

    asyncio.run(_run())


def test_person_answer_after_restart_becomes_recovery_guidance_or_stale(tmp_path: Path) -> None:
    """C02: with no live session, the saved question takes the answer as recovery guidance (restart fallback)."""

    lead = _lead(tmp_path)
    info = lead.task_manager.add_task("root_rec", to_named_agent_type=None)
    _ask_requester(info, started=NOW - timedelta(minutes=5), asked=NOW - timedelta(minutes=1))

    async def _run() -> None:
        outcome = await apply_protocol1_task_steer(
            lead, task_info=info, decoded=_person_steer("root_rec", "steer_rec", "Use the 2025 data."), blob_store=None
        )
        assert outcome == ANSWER_TAKEN_RECOVERY
        assert "Use the 2025 data." in lead.task_manager.resume_directives["root_rec"][0]
        assert lead.task_manager.enqueued == ["root_rec"]
        events = [(entry.details or {}).get("event") for entry in info.task.execution_history]
        assert INTERRUPT_RESPONSE_RECOVERY_EVENT in events

        stale_lead = _lead(tmp_path / "stale", allow_restart_fallback=False)
        stale_info = stale_lead.task_manager.add_task("root_stale", to_named_agent_type=None)
        _ask_requester(stale_info, started=NOW - timedelta(minutes=5), asked=NOW - timedelta(minutes=1))
        with pytest.raises(DeliveryRefused) as refused:
            await apply_protocol1_task_steer(
                stale_lead, task_info=stale_info, decoded=_person_steer("root_stale", "steer_stale", "Too late."),
                blob_store=None,
            )
        assert refused.value.reason == "task_closed"
        assert not stale_lead.task_manager.resume_directives

    (tmp_path / "stale").mkdir()
    asyncio.run(_run())


def test_person_guidance_with_files_records_turn_and_is_not_an_answer_to_a_local_wait(tmp_path: Path) -> None:
    """A local access-request pause is never answered by the person's text; guidance files reach the turn."""

    lead = _lead(tmp_path)
    info = lead.task_manager.add_task("root_g", to_named_agent_type=None)
    lead.turn_execution.interrupted_turn_sessions["root_g"] = SimpleNamespace(
        interrupts=[TaskSteeringInterruptRecord(interrupt_id="int_a", reason={"kind": "access_request"})],
        steering_id=None,
    )
    blobs = _InMemoryBlobStore()

    async def _run() -> None:
        data = b"quarterly figures"
        ref = await blobs.put(data, media_type="text/plain", owner=BlobOwner(request_id="steer_g", person_ref="p-a"),
                              name="q4.txt")
        attachment = UserTaskAttachment(
            attachment_id="att_g", filename="q4.txt", content_type="text/plain", kind="document",
            size_bytes=len(data), sha256="a" * 64,
            storage_refs=[AttachmentStorageRef(storage_type="blob", sha256=ref["sha256"], size=ref["size"],
                                               media_type="text/plain", name="q4.txt")],
        )
        raw = encode_protocol1_attachment(attachment, ref)
        outcome = await apply_protocol1_task_steer(
            lead, task_info=info, decoded=_person_steer("root_g", "steer_g", "See the file.", (raw,)), blob_store=blobs
        )
        assert outcome == "guidance_applied"
        assert "root_g" not in lead.turn_execution.pending_interrupt_responses
        assert [item.steering_id for item in lead.turn_execution.pending_proactive_task_steering["root_g"]] == ["steer_g"]
        assert lead.stores.conversation_store.merged == [("conv_1", "root_g", ["att_g"])]
        assert any((entry.details or {}).get("event") == "task_files_accepted" for entry in info.task.execution_history)

        # Mid-turn steering off refuses ordinary guidance, so the team services tell the person.
        lead.mid_turn_steering = {"enabled": False}
        with pytest.raises(DeliveryRefused) as refused:
            await apply_protocol1_task_steer(
                lead, task_info=info, decoded=_person_steer("root_g", "steer_off", "More."), blob_store=blobs
            )
        assert refused.value.reason == "task_closed"

    asyncio.run(_run())


def test_person_guidance_saves_on_lead_without_blind_subtask_forwarding_and_dedupes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 4 Step 5 (A6): person guidance is recorded on the lead's root task with its files,
    deduplicates idempotently, and never blindly auto-forwards to delegated subtasks."""

    import custom_agents.task_steering_runtime as task_steering_runtime

    lead = _lead(tmp_path)
    info = lead.task_manager.add_task("root_f", to_named_agent_type=None)
    lead.task_manager.add_task("sub_f", parent_task_id="root_f", to_named_agent_type="Researcher")
    sent: list[dict[str, Any]] = []

    async def _send(_agent: Any, **kwargs: Any) -> None:
        sent.append(kwargs)

    monkeypatch.setattr(task_steering_runtime, "send_task_steer", _send)
    files = (
        {"attachment_id": "att_1", "kind": "document",
         "blob": {"sha256": "C" * 43, "size": 1, "media_type": "text/plain"}},
    )

    async def _keep(_agent: Any, task_info: Any, raw: Any, *, steer_id: str) -> list[UserTaskAttachment]:
        _ = task_info, steer_id
        return [UserTaskAttachment(attachment_id=item["attachment_id"], filename="f.txt", content_type="text/plain",
                                   kind="document", size_bytes=1, sha256="b" * 64) for item in raw]

    async def _run() -> None:
        outcome = await task_steering_runtime.apply_person_task_steer(
            lead, task_info=info, decoded=_person_steer("root_f", "steer_f", "Switch to metric.", files), keep_files=_keep
        )
        assert outcome == "guidance_applied"
        assert sent == []
        assert [item.guidance_text for item in lead.turn_execution.pending_proactive_task_steering["root_f"]] == [
            "Switch to metric."
        ]

        # The guidance is saved in the task's history now: a duplicate is idempotent and sends nothing to workers.
        again = await task_steering_runtime.apply_person_task_steer(
            lead, task_info=info, decoded=_person_steer("root_f", "steer_f", "Switch to metric.", files), keep_files=_keep
        )
        assert again == "duplicate_guidance"
        assert sent == []

    asyncio.run(_run())


def test_c13_interrupt_answer_routing_and_deduplication_all_four_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C13: follow-up guidance during queued/resumed/recovery answer is never misrouted, and redeliveries dedupe."""

    import custom_agents.delegated_work_runtime as delegated_work_runtime
    import custom_agents.task_steering_runtime as task_steering_runtime
    from runtime_settings.requester_waits import (
        INTERRUPT_RESUMED_EVENT,
        saved_task_waits_on_requester,
        waits_on_requester,
    )

    forwarded: list[dict[str, Any]] = []

    async def _send(_agent: Any, **kwargs: Any) -> None:
        forwarded.append(kwargs)

    monkeypatch.setattr(task_steering_runtime, "send_task_steer", _send)
    monkeypatch.setattr(delegated_work_runtime, "current_holders", lambda _agent, _root, ids: {i: "worker_1" for i in ids})

    async def _run() -> None:
        # Sequence 1: Follow-up guidance during a running resumed turn (session still in turn_execution.interrupted_turn_sessions).
        lead1 = _lead(tmp_path / "s1")
        info1 = lead1.task_manager.add_task("root_s1", to_named_agent_type=None)
        lead1.task_manager.add_task("sub_s1", parent_task_id="root_s1", to_named_agent_type="Researcher")
        _ask_requester(info1, started=NOW - timedelta(minutes=5), asked=NOW - timedelta(minutes=1))
        lead1.turn_execution.interrupted_turn_sessions["root_s1"] = SimpleNamespace(
            interrupts=[TaskSteeringInterruptRecord(interrupt_id="int_1", reason={"kind": "clarify"})],
            steering_id="steer_up",
            resuming=True,
        )
        # Even before update_main_task_state sets IN_PROGRESS, session.resuming=True routes follow-up to guidance.
        assert task_steering_runtime.answers_waiting_question(lead1, info1) is False
        info1.state = ProgressState.IN_PROGRESS
        assert task_steering_runtime.answers_waiting_question(lead1, info1) is False
        out1 = await apply_protocol1_task_steer(
            lead1, task_info=info1, decoded=_person_steer("root_s1", "steer_s2", "Also check EU."), blob_store=None
        )
        assert out1 == "guidance_applied"
        assert "root_s1" not in lead1.turn_execution.pending_interrupt_responses
        assert [item.steering_id for item in lead1.turn_execution.pending_proactive_task_steering["root_s1"]] == ["steer_s2"]
        assert forwarded == []

        # Sequence 2: Second message while an answer s1 is queued in turn_execution.pending_interrupt_responses.
        lead2 = _lead(tmp_path / "s2")
        info2 = lead2.task_manager.add_task("root_s2", to_named_agent_type=None)
        _ask_requester(info2, started=NOW - timedelta(minutes=5), asked=NOW - timedelta(minutes=1))
        lead2.turn_execution.interrupted_turn_sessions["root_s2"] = SimpleNamespace(
            interrupts=[TaskSteeringInterruptRecord(interrupt_id="int_2", reason={"kind": "clarify"})],
            steering_id="steer_up",
            resuming=False,
        )
        ans = await apply_protocol1_task_steer(
            lead2, task_info=info2, decoded=_person_steer("root_s2", "steer_ans1", "Use Q4."), blob_store=None
        )
        assert ans == ANSWER_TAKEN_LIVE
        assert lead2.turn_execution.pending_interrupt_responses["root_s2"].steering_id == "steer_ans1"
        assert task_steering_runtime.answers_waiting_question(lead2, info2) is False
        # Redelivery of steer_ans1 while queued is still deduplicated as duplicate_answer.
        assert (
            await apply_protocol1_task_steer(
                lead2, task_info=info2, decoded=_person_steer("root_s2", "steer_ans1", "Use Q4."), blob_store=None
            )
            == "duplicate_answer"
        )
        # Follow-up steer_follow2 goes to proactive guidance and does NOT overwrite steer_ans1!
        follow2 = await apply_protocol1_task_steer(
            lead2, task_info=info2, decoded=_person_steer("root_s2", "steer_follow2", "Keep it short."), blob_store=None
        )
        assert follow2 == "guidance_applied"
        assert lead2.turn_execution.pending_interrupt_responses["root_s2"].steering_id == "steer_ans1"
        assert [item.steering_id for item in lead2.turn_execution.pending_proactive_task_steering["root_s2"]] == ["steer_follow2"]

        # Sequence 3: Follow-up after restart-recovery ACCEPTED stops waiting on requester immediately.
        lead3 = _lead(tmp_path / "s3", enabled=False)
        info3 = lead3.task_manager.add_task("root_s3", to_named_agent_type=None)
        _ask_requester(info3, started=NOW - timedelta(minutes=5), asked=NOW - timedelta(minutes=1))
        rec = await apply_protocol1_task_steer(
            lead3, task_info=info3, decoded=_person_steer("root_s3", "steer_rec1", "Use 2025."), blob_store=None
        )
        assert rec == ANSWER_TAKEN_RECOVERY
        assert info3.state == ProgressState.ACCEPTED
        assert waits_on_requester(info3.task) is False
        assert saved_task_waits_on_requester(info3.task.model_dump(mode="json")) is False
        assert task_steering_runtime.answers_waiting_question(lead3, info3) is False
        # Because steering is off, a second message is refused rather than treated as another interrupt answer.
        with pytest.raises(DeliveryRefused) as refused:
            await apply_protocol1_task_steer(
                lead3, task_info=info3, decoded=_person_steer("root_s3", "steer_rec2", "Extra note."), blob_store=None
            )
        assert refused.value.reason == "task_closed"

        # Sequence 4: Redelivery of an already-taken answer after restart (empty in-memory seen set).
        lead3.turn_execution.processed_task_steering_ids.clear()
        # Works with mid-turn steering OFF (no false DeliveryRefused):
        assert (
            await apply_protocol1_task_steer(
                lead3, task_info=info3, decoded=_person_steer("root_s3", "steer_rec1", "Use 2025."), blob_store=None
            )
            == "duplicate_answer"
        )
        # Works with mid-turn steering ON (no re-apply as proactive guidance or worker forwarding):
        lead3.mid_turn_steering = {"enabled": True}
        before_fwd = len(forwarded)
        assert (
            await apply_protocol1_task_steer(
                lead3, task_info=info3, decoded=_person_steer("root_s3", "steer_rec1", "Use 2025."), blob_store=None
            )
            == "duplicate_answer"
        )
        assert "root_s3" not in lead3.turn_execution.pending_proactive_task_steering
        assert len(forwarded) == before_fwd

        # Also prove INTERRUPT_RESUMED_EVENT ends the requester wait and deduplicates after restart.
        lead4 = _lead(tmp_path / "s4", enabled=False)
        info4 = lead4.task_manager.add_task("root_s4", to_named_agent_type=None)
        _ask_requester(info4, started=NOW - timedelta(minutes=5), asked=NOW - timedelta(minutes=2))
        info4.task.execution_history.append(
            TaskHistoryEntry(
                summary="Resumed.",
                timestamp=(NOW - timedelta(minutes=1)).isoformat(),
                details={"event": INTERRUPT_RESUMED_EVENT, "steering_id": "steer_resumed1"},
            )
        )
        assert waits_on_requester(info4.task) is False
        assert saved_task_waits_on_requester(info4.task.model_dump(mode="json")) is False
        assert (
            await apply_protocol1_task_steer(
                lead4, task_info=info4, decoded=_person_steer("root_s4", "steer_resumed1", "Answer."), blob_store=None
            )
            == "duplicate_answer"
        )

    for sub in ("s1", "s2", "s3", "s4"):
        (tmp_path / sub).mkdir()
    asyncio.run(_run())


def test_c14_probe_and_progress_propagate_storage_errors(tmp_path: Path) -> None:
    """C14: storage errors in tasks.probe and tasks.progress raise so LiveHost replies handler_failed."""

    with backend_storage("sqlite", tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        steer = _steer_env(env)
        ops: TaskOperations = steer["ops"]
        repo: TeamCustodyRepository = env["custody_repo"]

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("transient database outage")

        original_get = repo.get
        original_list = repo.list_open_for_person
        repo.get = _boom  # type: ignore[method-assign]
        repo.list_open_for_person = _boom  # type: ignore[method-assign]

        async def _run() -> None:
            probe_frame = _verify(
                env,
                "tasks.probe",
                {"request_id": "prb_err", "task_id": "root_x"},
                person_ref=env["alice_ref"],
                command_id="prb_err",
            )
            with pytest.raises(RuntimeError, match="transient database outage"):
                await ops.handle(probe_frame)

            prog_frame = _verify(
                env,
                "tasks.progress",
                {"request_id": "prg_err", "conversation_id": "conv_x"},
                person_ref=env["alice_ref"],
                command_id="prg_err",
            )
            with pytest.raises(RuntimeError, match="transient database outage"):
                await ops.handle(prog_frame)

        try:
            asyncio.run(_run())
        finally:
            repo.get = original_get  # type: ignore[method-assign]
            repo.list_open_for_person = original_list  # type: ignore[method-assign]


def test_c15_deferred_pass_on_redelivery_after_root_completes_acks_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C15: a deferred pass-on redelivery arriving after root completion/archival returns duplicate_guidance."""

    import custom_agents.delegated_work_runtime as delegated_work_runtime
    import custom_agents.task_steering_runtime as task_steering_runtime
    from custom_agents.protocol1_control_work import Protocol1ControlCoordinator
    from custom_transport.protocol1.host_runtime import TEAM_SERVICES_ROLE

    with backend_storage("sqlite", tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        lead = _lead(tmp_path / "lead")
        info = lead.task_manager.add_task("root_c15", to_named_agent_type=None)
        lead.task_manager.add_task("sub_c15", parent_task_id="root_c15", to_named_agent_type="Researcher")
        _seed_task(
            repo,
            task_id="root_c15",
            person_ref=env["alice_ref"],
            now=NOW,
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )

        async def _fail_send(_agent: Any, **_kwargs: Any) -> None:
            raise RuntimeError("transient worker forwarding error")

        monkeypatch.setattr(task_steering_runtime, "send_task_steer", _fail_send)
        monkeypatch.setattr(
            delegated_work_runtime, "current_holders", lambda _agent, _root, ids: {i: "worker_1" for i in ids}
        )

        verified = SimpleNamespace(
            frame=SimpleNamespace(
                issuer=SimpleNamespace(runtime="team-services", agent=None),
            ),
            authority=None,
            session=None,
            certificate=SimpleNamespace(roles=(TEAM_SERVICES_ROLE,)),
        )
        coord = Protocol1ControlCoordinator(agent_id="lead_1", logger=lead.logger)
        decoded = _person_steer("root_c15", "steer_c15", "Prioritize Europe.")

        async def _run() -> None:
            # First delivery records guidance on root_c15 cleanly.
            first_outcome = await coord.handle_task_steer(
                decoded,
                verified,  # type: ignore[arg-type]
                agent=lead,
                team_custody_repo=repo,
                team_id=TEAM,
                blob_store=None,
            )
            assert first_outcome == "guidance_applied"

            # Later, root_c15 finishes in custody AND transitions to COMPLETED.
            info.state = ProgressState.COMPLETED
            done = repo.record_task_result_copy(
                team_id=TEAM,
                task_id="root_c15",
                sender_agent_id="lead_1",
                sender_is_team_services=False,
                outcome_state="completed",
                outcome_custody_token=1,
                now=NOW + timedelta(seconds=5),
            )
            assert done.applied and done.record is not None and done.record.is_terminal

            # Case 1: redelivery while row.is_terminal is True (and in-memory seen has steer_c15).
            assert (
                await coord.handle_task_steer(
                    decoded,
                    verified,  # type: ignore[arg-type]
                    agent=lead,
                    team_custody_repo=repo,
                    team_id=TEAM,
                    blob_store=None,
                )
                == "duplicate_guidance"
            )

            # Case 2: restart + archival (in-memory seen cleared, task removed from active map and archived).
            lead.turn_execution.processed_task_steering_ids.clear()
            archived_task = info.task
            lead.task_manager.task_state.tasks.pop("root_c15")
            lead.task_manager.get_task_from_db = lambda tid: (  # type: ignore[method-assign]
                {"main_task": archived_task} if tid == "root_c15" else None
            )
            assert (
                await coord.handle_task_steer(
                    decoded,
                    verified,  # type: ignore[arg-type]
                    agent=lead,
                    team_custody_repo=repo,
                    team_id=TEAM,
                    blob_store=None,
                )
                == "duplicate_guidance"
            )

            # Case 3: a brand-new, unseen steer_id on the closed/archived task STILL raises DeliveryRefused(task_closed).
            unseen = _person_steer("root_c15", "steer_c15_brand_new", "Too late!")
            with pytest.raises(DeliveryRefused) as refused:
                await coord.handle_task_steer(
                    unseen,
                    verified,  # type: ignore[arg-type]
                    agent=lead,
                    team_custody_repo=repo,
                    team_id=TEAM,
                    blob_store=None,
                )
            assert refused.value.reason == "task_closed"

        (tmp_path / "lead").mkdir()
        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_f14_accept_person_steer_rejects_stopping_task_and_concurrent_duplicate_returns_true(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F14 / COR-6 / CON-6 / COR-7 / DOC-8: stop_requested rejected under lock; concurrent duplicate returns duplicate=True."""

    from storage.command_outcomes import CommandOnce

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        steer = _steer_env(env)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = steer["ops"]
        clock: _FakeClock = env["clock"]

        _seed_task(
            repo,
            task_id="root_f14",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        # Transition claimed row to stop_requested=True.
        repo.record_service_task_stop(team_id=TEAM, task_id="root_f14", stop_id="stop_root_f14", now=clock.now + timedelta(seconds=1))
        stopping_row = repo.get(TEAM, "root_f14")
        assert stopping_row is not None and stopping_row.stop_requested

        # Even if _check_steer passed before stop_requested was set, accept_person_steering_session rejects under lock!
        once = CommandOnce.for_frame(
            repo,
            _verify(env, "tasks.steer", _steer_body("steer_stopping", "root_f14"), person_ref=env["alice_ref"], command_id="steer_stopping"),
            team_id=TEAM,
            person_id="usr_alice",
            clock=lambda: clock.now,
            key_taken=lambda _e: {},
            not_stored={},
            logger=ops._logger,
        )
        from custom_messages.wire.models import TasksSteerBody

        with pytest.raises(PersonSteerRefused) as refused:
            steer["steering"].accept_guidance(
                row=stopping_row,
                body=TasksSteerBody.model_validate(_steer_body("steer_stopping", "root_f14")),
                command_outcome=once.outcome,
            )
        assert refused.value.code == "request_finished"
        assert refused.value.row is not None and refused.value.row.stop_requested

        # Concurrent duplicate race: both pass stored_reply() -> second loses to OutcomeAlreadyStored -> duplicate=True!
        _seed_task(
            repo,
            task_id="root_f14_dup",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )

        async def _run() -> None:
            frame = _verify(
                env,
                "tasks.steer",
                _steer_body("steer_race_dup", "root_f14_dup", text="Second concurrent call"),
                person_ref=env["alice_ref"],
                command_id="steer_race_dup",
            )
            first = await ops.handle(frame)
            assert first["outcome"] == "ok" and first["duplicate"] is False

            # Bypass stored_reply fast-path to simulate concurrent race entering once.run -> OutcomeAlreadyStored.
            monkeypatch.setattr(CommandOnce, "stored_reply", lambda _self: None)
            second = await ops.handle(frame)
            assert second["outcome"] == "ok" and second["duplicate"] is True

        asyncio.run(_run())


def test_f6_interrupt_response_transient_db_error_and_crash_before_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """F6 / CON-3: transient DB failure does not poison turn_execution.processed_task_steering_ids, and live resume persists recovery directive."""

    from custom_agents.protocol1_control_work import DecodedTaskSteer
    from runtime_settings.requester_waits import (
        INTERRUPT_REQUEST_EVENT,
        INTERRUPT_WAITS_ON_REQUESTER_KEY,
    )
    from custom_agents.runtime_recovery import _transition_recovered_tasks
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_steering_runtime import (
        ANSWER_TAKEN_LIVE,
        ANSWER_TAKEN_RECOVERY,
        StrandsInterruptedTurnSession,
        apply_person_task_steer,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task, TaskSteeringInterruptRecord
    from custom_messages.enums import (
        MessageMetaType,
        ProgressState,
        TaskHistoryImportance,
        TaskHistoryType,
    )

    # Case A: transient DB error during recovery branch leaves turn_execution.processed_task_steering_ids clean so redelivery succeeds!
    manager = TaskManager(db_path=str(tmp_path / "f6_a.db"))
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    task = Task(task_id="task_f6_a", task_type=MessageMetaType.REQUEST)
    header = MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", response_routing_key="gateway")
    meta = MessageMeta(conversation_id="conv_f6", msg_correlation_id="corr_f6")
    manager.add_task(task, header, meta, owner_person_id="usr_alice")
    manager.append_history_entry(
        "task_f6_a",
        "Waiting for requester answer.",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={"event": INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY: True, "steering_id": "ask_1"},
    )
    manager.update_main_task_state("task_f6_a", ProgressState.WAITING, NOW.isoformat())

    agent = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        task_manager=manager,
        logger=logging.getLogger("test.f6"),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
            processed_task_steering_ids=set(),
        ),
        mid_turn_steering={"enabled": True},
        paused=True,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    decoded = DecodedTaskSteer(
        task_id="task_f6_a",
        steer_id="steer_f6_retry",
        action_type="guidance",
        guidance_text="Use option B",
        guidance_source="person_as_is",
        sender_agent_id="team_services",
        sender_runtime="team_services",
        sender_is_team_services=True,
        sender_is_lead=False,
        replied_message=None,
        attachments=(),
        person_steering_id="psteer_f6_retry",
        expires_at=None,
    )

    orig_enqueue = manager.enqueue_task
    fail_once = {"flag": True}

    def _flaky_enqueue(task_id: str, **kwargs: Any) -> Any:
        if fail_once["flag"]:
            fail_once["flag"] = False
            raise RuntimeError("transient sqlite busy")
        return orig_enqueue(task_id, **kwargs)

    monkeypatch.setattr(manager, "enqueue_task", _flaky_enqueue)

    async def _no_files(*_args: Any, **_kwargs: Any) -> list[Any]:
        return []

    async def _run_a() -> None:
        info = manager.get_task_info("task_f6_a")
        assert info is not None
        with pytest.raises(RuntimeError, match="transient sqlite busy"):
            await apply_person_task_steer(agent, task_info=info, decoded=decoded, keep_files=_no_files)
        assert "steer_f6_retry" not in agent.turn_execution.processed_task_steering_ids
        # Redelivery succeeds instead of returning duplicate_answer!
        res = await apply_person_task_steer(agent, task_info=info, decoded=decoded, keep_files=_no_files)
        assert res == ANSWER_TAKEN_RECOVERY
        assert "steer_f6_retry" in agent.turn_execution.processed_task_steering_ids

    asyncio.run(_run_a())

    # Case B: live branch persists recovery directive BEFORE returning ANSWER_TAKEN_LIVE; crash before resume recovers on restart!
    manager_b = TaskManager(db_path=str(tmp_path / "f6_b.db"))
    manager_b.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    task_b = Task(task_id="task_f6_b", task_type=MessageMetaType.REQUEST)
    manager_b.add_task(task_b, header, meta, owner_person_id="usr_alice")
    manager_b.append_history_entry(
        "task_f6_b",
        "Waiting for requester answer.",
        entry_type=TaskHistoryType.QUERY_EVENT,
        importance=TaskHistoryImportance.HIGH,
        details={"event": INTERRUPT_REQUEST_EVENT, INTERRUPT_WAITS_ON_REQUESTER_KEY: True, "steering_id": "ask_b"},
    )
    manager_b.update_main_task_state("task_f6_b", ProgressState.WAITING, NOW.isoformat())
    agent_b = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        task_manager=manager_b,
        logger=logging.getLogger("test.f6b"),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={
            "task_f6_b": StrandsInterruptedTurnSession(
                task_id="task_f6_b",
                strands=SimpleNamespace(agent=object()),
                invoke_kwargs={},
                callback_handler=lambda **_: None,
                full_prompt="",
                msg_content=task_b,
                msg_header=header,
                msg_meta=meta,
                created_at=NOW.isoformat(),
                interrupts=[TaskSteeringInterruptRecord(interrupt_id="int_b", name="ask", reason={"q": "?"})],
                steering_id="ask_b",
            )
        },
            pending_interrupt_responses={},
            processed_task_steering_ids=set(),
        ),
        mid_turn_steering={"enabled": True},
        paused=True,
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    decoded_b = DecodedTaskSteer(
        task_id="task_f6_b",
        steer_id="steer_f6_live",
        action_type="guidance",
        guidance_text="Ship the report now",
        guidance_source="person_as_is",
        sender_agent_id="team_services",
        sender_runtime="team_services",
        sender_is_team_services=True,
        sender_is_lead=False,
        replied_message=None,
        attachments=(),
        person_steering_id="psteer_f6_live",
        expires_at=None,
    )

    async def _run_b() -> None:
        info_b = manager_b.get_task_info("task_f6_b")
        assert info_b is not None
        res = await apply_person_task_steer(agent_b, task_info=info_b, decoded=decoded_b, keep_files=_no_files)
        assert res == ANSWER_TAKEN_LIVE
        # Durable recovery directive was persisted BEFORE returning ANSWER_TAKEN_LIVE!
        assert "Ship the report now" in (manager_b.read_runtime_resume_directive("task_f6_b") or "")

        # Simulate crash before resume_interrupted_task_turn runs: fresh TaskManager + recover_task_states.
        manager_restarted = TaskManager(db_path=str(tmp_path / "f6_b.db"))
        manager_restarted.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
        manager_restarted.runtime_snapshot_coordinator.restore_runtime_state()
        restarted_agent = SimpleNamespace(
            id="lead_1",
            name="TeamArchitect",
            team_id=TEAM,
            named_agent_type="TeamArchitect",
            task_manager=manager_restarted,
            turn_execution=AgentTurnExecutionState(),
            logger=logging.getLogger("test.f6b.restart"),
            protocol1=AgentProtocol1Collaborators(work_bridge=None),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        )
        await _transition_recovered_tasks(restarted_agent)
        recovered_info = manager_restarted.get_task_info("task_f6_b")
        assert recovered_info is not None
        assert recovered_info.state == ProgressState.ACCEPTED
        assert "Ship the report now" in (manager_restarted.read_runtime_resume_directive("task_f6_b") or "")

    asyncio.run(_run_b())


def test_f9_upstream_interrupt_on_protocol1_fails_cleanly_before_mutating_state(tmp_path: Path) -> None:
    """F9 / COR-2: send_interrupt_request_for_result refuses upstream interrupt on protocol 1 BEFORE WAITING."""

    from custom_agents.task_manager import TaskManager
    from custom_agents.task_steering_runtime import (
        UnroutableTaskInterruptError,
        send_interrupt_request_for_result,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState
    from tests.task_work_support import bind_turn

    manager = TaskManager(db_path=str(tmp_path / "f9.db"))
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    task = Task(task_id="task_f9", task_type=MessageMetaType.REQUEST)
    header = MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", response_routing_key="gateway")
    meta = MessageMeta(conversation_id="conv_f9", msg_correlation_id="corr_f9")
    manager.add_task(task, header, meta, owner_person_id="usr_alice")
    manager.update_main_task_state("task_f9", ProgressState.IN_PROGRESS, NOW.isoformat())

    agent = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        task_manager=manager,
        protocol1=AgentProtocol1Collaborators(work_bridge=object()),
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        named_agent_type_queue_map={},
        logger=logging.getLogger("test.f9"),
        turn_execution=AgentTurnExecutionState(
            interrupted_turn_sessions={},
            pending_interrupt_responses={},
        ),
        worker_pool_state=AgentWorkerPoolState(),
    )
    bind_turn("task_f9")
    with pytest.raises(UnroutableTaskInterruptError):
        asyncio.run(
            send_interrupt_request_for_result(
                agent,
                result=SimpleNamespace(interrupts=[SimpleNamespace(id="int_1", name="ask", reason={"kind": "question"})]),
                task=task,
                msg_header=header,
                msg_meta=meta,
                invoke_kwargs={},
                callback_handler=lambda **_: None,
                full_prompt="",
            )
        )
    assert not agent.turn_execution.interrupted_turn_sessions
    info = manager.get_task_info("task_f9")
    assert info is not None and info.state == ProgressState.IN_PROGRESS
    assert not any(
        entry.details.get("event") == "task_steering_interrupt_request"
        for entry in info.task.execution_history
    )
    agent.team_comms.send_message.assert_not_awaited()


def test_f15_early_person_as_is_task_steer_defers_instead_of_buffering(tmp_path: Path) -> None:
    """F15 / CON-7: unknown person_as_is task.steer from team_services raises DeferDelivery instead of buffering/ACKing."""

    from custom_agents.protocol1_control_work import (
        DecodedTaskSteer,
        Protocol1ControlCoordinator,
    )
    from custom_agents.task_manager import TaskManager
    from storage.protocol1_durable_types import DeferDelivery

    manager = TaskManager(db_path=str(tmp_path / "f15.db"))
    manager.set_owner_identity("lead_1", "TeamArchitect", TEAM, "TeamArchitect")
    agent = SimpleNamespace(
        id="lead_1",
        task_manager=manager,
        logger=logging.getLogger("test.f15"),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
    )
    coord = Protocol1ControlCoordinator(agent_id="lead_1", logger=logging.getLogger("test.f15"))
    decoded = DecodedTaskSteer(
        task_id="task_not_yet_admitted",
        steer_id="steer_early_person",
        action_type="guidance",
        guidance_text="Wait for me",
        guidance_source="person_as_is",
        sender_agent_id="team_services",
        sender_runtime="team_services",
        sender_is_team_services=True,
        sender_is_lead=False,
        replied_message=None,
        attachments=(),
        person_steering_id="psteer_early_person",
        expires_at=None,
    )
    verified = SimpleNamespace(
        certificate=SimpleNamespace(roles=("team_services",)),
        session=None,
        authority=None,
        frame=SimpleNamespace(issuer=SimpleNamespace(agent=None, runtime="team_services")),
    )
    with pytest.raises(DeferDelivery):
        asyncio.run(
            coord.handle_task_steer(
                decoded,
                verified=verified,  # type: ignore[arg-type]
                agent=agent,
                team_custody_repo=None,
                team_id=TEAM,
                blob_store=None,
            )
        )
    assert coord.consume_early_steers("task_not_yet_admitted") == []


def test_item1_admit_request_buffered_steer_replay_handles_defer_delivery_and_propagates_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Item 1 / C06: _admit_request catches DeferDelivery (continuing later steers and on_admitted)
    and propagates non-DeliveryRefused/non-DeferDelivery exceptions without UnboundLocalError."""

    from datetime import timezone

    from custom_agents.protocol1_work import (
        DecodedProtocol1TaskRequest,
        build_agent_protocol1_work_bridge,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from storage.protocol1_durable_types import DeferDelivery
    from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
    from tests.test_turn_action_outbox import _make_agent as _make_outbox_agent

    def _decoded_req(task_id: str) -> tuple[DecodedProtocol1TaskRequest, ReplayAdmission]:
        now_utc = datetime.now(timezone.utc)
        task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Hello")
        decoded = DecodedProtocol1TaskRequest(
            envelope=MessageEnvelope(
                msg_content=task,
                msg_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead"),
                msg_meta=MessageMeta(gateway_context=GatewayContext(delivery_ref=f"dr_{task_id}")),
            ),
            task_id=task_id,
            root_task_id=task_id,
            origin="person",
            reply_target="edge",
            reply_id="web",
            delivery_ref=f"dr_{task_id}",
            delivery_mode="interactive",
            conversation_id=f"conv_{task_id}",
            parallel_thread=False,
            person_ref="p_alice",
            canonical_user_id="alice",
            stored_at=now_utc,
        )
        admission = ReplayAdmission(
            receiver_scope=f"agent:{TEAM}:lead",
            installation=INSTALLATION,
            runtime="gw-1",
            membership_epoch=1,
            message_id=f"msg_{task_id}",
            kind="task.request",
            frame_digest="a" * 64,
            idempotency_key=f"{task_id}:lead",
            admitted_at_utc=now_utc,
            keep_until_utc=now_utc + timedelta(hours=1),
        )
        return decoded, admission

    def _buffered_steer(task_id: str, steer_id: str) -> DecodedTaskSteer:
        return DecodedTaskSteer(
            task_id=task_id,
            steer_id=steer_id,
            action_type="guidance",
            guidance_text=f"Guidance {steer_id}",
            guidance_source="lead_directive",
            sender_agent_id="lead",
            sender_runtime="lead-host",
            sender_is_team_services=False,
            sender_is_lead=True,
            replied_message=None,
            attachments=(),
            person_steering_id=None,
            expires_at=datetime.now(timezone.utc) + timedelta(hours=1),
        )

    def _setup_bridge(subdir: Path, task_id: str) -> tuple[Any, Any, list[str]]:
        subdir.mkdir(parents=True, exist_ok=True)
        agent = _make_outbox_agent(subdir)
        agent.id = "lead"
        agent.team_id = TEAM
        admitted_calls: list[str] = []

        async def _fake_handle_task_request(**kwargs: Any) -> ReplayStatus:
            req: Task = kwargs["task_request"]
            agent.task_manager.add_task(req, kwargs["msg_header"], kwargs["msg_meta"], owner_person_id="alice")
            return ReplayStatus.NEW

        object.__setattr__(agent, "handle_task_request", _fake_handle_task_request)
        fake_host = SimpleNamespace(
            team=TEAM,
            profile=SimpleNamespace(runtime="lead-host-item1"),
            host=None,
        )
        bridge = build_agent_protocol1_work_bridge(
            agent,
            fake_host,
            inbox_ready=lambda: True,
            on_admitted=lambda: admitted_calls.append(task_id),
            emit_claim_on_admit=False,
        )
        return agent, bridge, admitted_calls

    async def _run() -> None:
        # Case A: DeferDelivery on steer #1 is caught and logged; steer #2 replays and on_admitted() runs.
        agent_a, bridge_a, admitted_a = _setup_bridge(tmp_path / "case_a", "task_item1_defer")
        coord_a = agent_a.protocol1.control_coordinator
        coord_a._early_steers["task_item1_defer"] = [
            _buffered_steer("task_item1_defer", "steer_defer_1"),
            _buffered_steer("task_item1_defer", "steer_ok_2"),
        ]
        applied_a: list[str] = []

        async def _apply_a(_agent: Any, *, task_info: Any, decoded: Any, **_kwargs: Any) -> None:
            del task_info
            if decoded.steer_id == "steer_defer_1":
                raise DeferDelivery(delay_seconds=1.0, reason="warming_up")
            applied_a.append(decoded.steer_id)

        import custom_agents.protocol1_work_bridge.inbound as protocol1_work_inbound

        monkeypatch.setattr(protocol1_work_inbound, "apply_protocol1_task_steer", _apply_a)
        decoded_a, admission_a = _decoded_req("task_item1_defer")
        with caplog.at_level(logging.WARNING):
            status_a = await bridge_a._on_task_request(decoded_a, admission_a)
        assert status_a is ReplayStatus.NEW
        assert applied_a == ["steer_ok_2"]
        assert admitted_a == ["task_item1_defer"]
        assert "protocol1_admit_early_steer_deferred" in caplog.text

        # Case B: RuntimeError on steer #1 propagates directly (no UnboundLocalError);
        # steer #2 does not replay and on_admitted() does not run (A1 / C06).
        agent_b, bridge_b, admitted_b = _setup_bridge(tmp_path / "case_b", "task_item1_err")
        coord_b = agent_b.protocol1.control_coordinator
        coord_b._early_steers["task_item1_err"] = [
            _buffered_steer("task_item1_err", "steer_boom_1"),
            _buffered_steer("task_item1_err", "steer_skipped_2"),
        ]
        applied_b: list[str] = []

        async def _apply_b(_agent: Any, *, task_info: Any, decoded: Any, **_kwargs: Any) -> None:
            del task_info
            if decoded.steer_id == "steer_boom_1":
                raise RuntimeError("boom_from_steer_replay")
            applied_b.append(decoded.steer_id)

        monkeypatch.setattr(protocol1_work_inbound, "apply_protocol1_task_steer", _apply_b)
        decoded_b, admission_b = _decoded_req("task_item1_err")
        with pytest.raises(RuntimeError, match="boom_from_steer_replay"):
            await bridge_b._on_task_request(decoded_b, admission_b)
        assert applied_b == []
        assert admitted_b == []

    asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_item2_stop_root_tree_counts_only_own_stopped_by_stop_id(
    backend: str, tmp_path: Path
) -> None:
    """Item 2 / C04 / C07: stop_root_tree and barrier rebuilds count only rows stopped by this command_id."""

    from storage.team_custody_fsm import STATE_QUEUED
    from storage.team_custody_repository import NewTaskCustodyRequest
    from team_services.tasks import TeamTaskStopper

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        custody_service = env["custody_service"]
        stopper: TeamTaskStopper = env["stopper"]
        clock: _FakeClock = env["clock"]

        # C04: blank stop_id is rejected fast rather than silently storing NULL.
        with pytest.raises(ValueError, match="stop_id"):
            repo.record_service_task_stop(team_id=TEAM, task_id="any_missing", stop_id="   ", now=clock.now)

        # 1. Cross-command stop (negative probe): rows withdrawn under someone_elses_cmd must NOT be
        #    counted by stop_root_tree(command_id="req_mine") or its barrier rebuild.
        _seed_task(repo, task_id="root_other", person_ref=env["alice_ref"], now=clock.now)
        _seed_task(
            repo,
            task_id="child_other",
            root_task_id="root_other",
            parent_task_id="root_other",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
        )
        stale_root = repo.get(TEAM, "root_other")
        stale_child = repo.get(TEAM, "child_other")
        assert stale_root is not None and stale_child is not None

        async def _run() -> None:
            await custody_service.stop_task_from_service(
                "root_other", stop_id="someone_elses_cmd", reason="other stop", cascade_to_subtasks=True, now=clock.now
            )
            await custody_service.stop_task_from_service(
                "child_other",
                stop_id="someone_elses_cmd:child_other",
                reason="other stop",
                cascade_to_subtasks=True,
                now=clock.now,
            )
            receipt = await stopper.stop_root_tree(
                root_task_id="root_other",
                open_rows=[stale_root, stale_child],
                canonical_user_id="usr_alice",
                command_id="req_mine",
                reason="my stop",
            )
            assert receipt["state"] == "confirmed"
            assert receipt["cancelled_task_count"] == 0
            assert receipt["stop_signals_sent"] == 0
            rebuilt = stopper.rebuild_receipts(command_id="req_mine", person_id="usr_alice")
            assert len(rebuilt) == 1 and rebuilt[0]["cancelled_task_count"] == 0

            # 2. Lead work.team stop of a child (C07 lower bound): claimed root is signalled, child
            #    withdrawn by lead's own stop_id is NOT counted by req_cmd_2.
            _seed_task(
                repo,
                task_id="root_lead_tree",
                person_ref=env["alice_ref"],
                now=clock.now,
                claim_by=("lead_1", "TeamArchitect", "lead"),
            )
            _seed_task(
                repo,
                task_id="child_lead_stopped",
                root_task_id="root_lead_tree",
                parent_task_id="root_lead_tree",
                person_ref=env["alice_ref"],
                now=clock.now + timedelta(seconds=1),
            )
            stale_lt_root = repo.get(TEAM, "root_lead_tree")
            stale_lt_child = repo.get(TEAM, "child_lead_stopped")
            assert stale_lt_root is not None and stale_lt_child is not None
            repo.record_task_stop_copy(
                team_id=TEAM,
                task_id="child_lead_stopped",
                stop_id="lead_own_stop_1",
                sender_agent_id="lead_1",
                sender_is_team_services=False,
                sender_is_lead=True,
                now=clock.now + timedelta(seconds=2),
            )
            lead_receipt = await stopper.stop_root_tree(
                root_task_id="root_lead_tree",
                open_rows=[stale_lt_root, stale_lt_child],
                canonical_user_id="usr_alice",
                command_id="req_cmd_2",
                reason="stop tree",
            )
            assert lead_receipt["state"] == "confirmed"
            assert lead_receipt["cancelled_task_count"] == 0
            assert lead_receipt["stop_signals_sent"] == 1

            # 3. Positive same-command concurrent retry: rows withdrawn by req_mine_2 ARE counted.
            _seed_task(repo, task_id="root_mine", person_ref=env["alice_ref"], now=clock.now)
            _seed_task(
                repo,
                task_id="child_mine",
                root_task_id="root_mine",
                parent_task_id="root_mine",
                person_ref=env["alice_ref"],
                now=clock.now + timedelta(seconds=1),
            )
            stale_m_root = repo.get(TEAM, "root_mine")
            stale_m_child = repo.get(TEAM, "child_mine")
            assert stale_m_root is not None and stale_m_child is not None
            await custody_service.stop_task_from_service(
                "root_mine", stop_id="req_mine_2", reason="stop", cascade_to_subtasks=True, now=clock.now
            )
            await custody_service.stop_task_from_service(
                "child_mine",
                stop_id="req_mine_2:child_mine",
                reason="stop",
                cascade_to_subtasks=True,
                now=clock.now,
            )
            mine_receipt = await stopper.stop_root_tree(
                root_task_id="root_mine",
                open_rows=[stale_m_root, stale_m_child],
                canonical_user_id="usr_alice",
                command_id="req_mine_2",
                reason="stop",
            )
            assert mine_receipt["state"] == "confirmed"
            assert mine_receipt["cancelled_task_count"] == 2

            # 3b. C08: _merge_prior_barriers unseen_ids branch must NOT count a child stopped by another command.
            from team_services.people import CommandPerson

            _seed_task(
                repo,
                task_id="root_merge_x",
                person_ref=env["alice_ref"],
                now=clock.now,
                claim_by=("lead_1", "TeamArchitect", "lead"),
            )
            _seed_task(
                repo,
                task_id="child_merge_r",
                root_task_id="root_merge_x",
                parent_task_id="root_merge_x",
                person_ref=env["alice_ref"],
                now=clock.now + timedelta(seconds=1),
            )
            # Attempt 1 of req_merge_x wrote its barrier for root + child_merge_r, then crashed before stopping R.
            assert stopper._record_restart_barrier(
                root_task_id="root_merge_x",
                task_ids=["root_merge_x", "child_merge_r"],
                canonical_user_id="usr_alice",
                command_id="req_merge_x",
                reason="first attempt",
                now=clock.now + timedelta(seconds=2),
            )
            # Another command withdrew child_merge_r before req_merge_x retried.
            await custody_service.stop_task_from_service(
                "child_merge_r",
                stop_id="other_cmd:child_merge_r",
                reason="other stop",
                cascade_to_subtasks=True,
                now=clock.now + timedelta(seconds=3),
            )
            alice = CommandPerson(person_id="usr_alice", team_id=TEAM, roles=("member",))
            merged_receipts = await stopper.stop_matching(
                person=alice,
                selector={"by": "task", "task_id": "root_merge_x"},
                command_id="req_merge_x",
                reason="retry stop",
            )
            assert len(merged_receipts) == 1
            assert merged_receipts[0]["root_task_id"] == "root_merge_x"
            assert merged_receipts[0]["cancelled_task_count"] == 0
            assert merged_receipts[0]["stop_signals_sent"] == 1

        asyncio.run(_run())

        # 4. C04: re-queueing a handed-back row clears stopped_by_stop_id alongside stop_requested_at.
        _seed_task(
            repo,
            task_id="root_requeue",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )
        _seed_task(
            repo,
            task_id="child_requeue",
            root_task_id="root_requeue",
            parent_task_id="root_requeue",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            target_kind="pool",
            target_id="Writer",
            claim_by=("worker_1", "Writer", "worker"),
        )
        hb = repo.record_task_handback_copy(
            team_id=TEAM,
            task_id="child_requeue",
            sender_agent_id="worker_1",
            handback_custody_token=1,
            handback_id="hb_requeue_1",
            disposition="not_started",
            reason="drain",
            now=clock.now + timedelta(seconds=2),
        )
        assert hb.applied is True
        # Simulate a stale stop_requested_at/stopped_by_stop_id on the handed-back row and re-queue it.
        p = repo.dialect.bind
        with repo._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"UPDATE team_services_task_custody SET stop_requested_at = {p}, stopped_by_stop_id = {p} "
                f"WHERE team_id = {p} AND task_id = {p}",
                (clock.now.isoformat(), "stale_stop_id", TEAM, "child_requeue"),
            )
            conn.commit()
        status, requeued, created = repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id="child_requeue",
                root_task_id="root_requeue",
                parent_task_id="root_requeue",
                request_id="req_requeue",
                task_number=2,
                origin="agent",
                requester_id="lead_1",
                requester_target="agent",
                target_kind="pool",
                target_id="Writer",
                dispatch_message_id="msg_requeue_2",
                authority_token={"token_id": "tok_child_requeue"},
                person_ref=env["alice_ref"],
                schedule_id=None,
                objective_id=None,
                copy_expires_at=clock.now + timedelta(hours=1),
                now=clock.now + timedelta(seconds=3),
                sender_agent_id="lead_1",
                sender_session_role="lead",
                has_reassignment=True,
                reassignment_prior_holder="worker_1",
                reassignment_handback_id="hb_requeue_1",
            ),
        )
        assert created is True and requeued is not None
        assert requeued.state == STATE_QUEUED
        assert requeued.stop_requested_at is None
        assert requeued.stopped_by_stop_id is None


@pytest.mark.parametrize("backend", BACKENDS)
def test_item2_custody_schema_upgrades_stopped_by_stop_id_in_place(
    backend: str, tmp_path: Path
) -> None:
    """Item 2 / A2: existing SQLite and PostgreSQL team_services_task_custody tables without
    stopped_by_stop_id upgrade in place cleanly on store open."""

    from team_services.tasks import TeamTaskStopper

    with backend_storage(backend, tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        repo: TeamCustodyRepository = env["custody_repo"]
        clock: _FakeClock = env["clock"]

        _seed_task(repo, task_id="root_pre_upgrade", person_ref=env["alice_ref"], now=clock.now)
        repo.record_service_task_stop(
            team_id=TEAM,
            task_id="root_pre_upgrade",
            stop_id="old_cmd",
            now=clock.now + timedelta(seconds=1),
        )
        # Simulate a pre-upgrade database that lacked the stopped_by_stop_id column.
        with repo._connect() as conn:
            conn.begin_write()
            conn.execute("ALTER TABLE team_services_task_custody DROP COLUMN stopped_by_stop_id")
            conn.commit()

        # Opening a fresh TeamCustodyRepository runs ensure_team_custody_schema in place.
        upgraded_repo = TeamCustodyRepository(storage)
        pre_row = upgraded_repo.get(TEAM, "root_pre_upgrade")
        assert pre_row is not None
        assert pre_row.stopped_by_stop_id is None

        # Pre-upgrade row (NULL stopped_by_stop_id) is never miscounted by a new stop_root_tree.
        stopper: TeamTaskStopper = env["stopper"]
        receipt = asyncio.run(
            stopper.stop_root_tree(
                root_task_id="root_pre_upgrade",
                open_rows=[pre_row],
                canonical_user_id="usr_alice",
                command_id="req_post_upgrade",
                reason="post-upgrade stop",
            )
        )
        assert receipt["state"] == "confirmed"
        assert receipt["cancelled_task_count"] == 0

        # New stops after upgrade populate stopped_by_stop_id cleanly.
        _seed_task(upgraded_repo, task_id="root_post_upgrade", person_ref=env["alice_ref"], now=clock.now)
        stopped = upgraded_repo.record_service_task_stop(
            team_id=TEAM,
            task_id="root_post_upgrade",
            stop_id="cmd_post_upgrade",
            now=clock.now + timedelta(seconds=2),
        )
        assert stopped.action == "withdrawn"
        assert stopped.record is not None and stopped.record.stopped_by_stop_id == "cmd_post_upgrade"


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_f14_concurrent_same_steer_id_two_threads_postgres(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Item 9 / C02 / C09 on real PostgreSQL: two threads running ops.handle(frame) with the
    same steer_id synchronize right before the custody row lock; one wins (duplicate=False),
    one loses cleanly via OutcomeAlreadyStored (duplicate=True from _handle_steer, zero
    refusal/UniqueViolation fallback), and one outbox row and one person_steer row exist."""

    import threading

    from storage.team_custody_repository import TEAM_PERSON_STEERS_TABLE

    with backend_storage("postgres", tmp_path) as storage:
        env = _setup_env(storage, tmp_path)
        steer = _steer_env(env)
        repo: TeamCustodyRepository = env["custody_repo"]
        ops: TaskOperations = steer["ops"]
        clock: _FakeClock = env["clock"]

        _seed_task(
            repo,
            task_id="root_f14_pg_race",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", "TeamArchitect", "lead"),
        )

        steer_id = "steer_pg_concurrent_race"
        body = _steer_body(steer_id, "root_f14_pg_race", text="Concurrent PostgreSQL guidance")

        # C02 / C09: Place the barrier immediately before the SELECT ... FOR UPDATE row lock inside
        # accept_person_steering_session so both threads pass every unlocked check in _handle_steer
        # before either acquires the row lock.
        barrier = threading.Barrier(2)
        orig_lock = repo._lock_root_and_open_claimed_direct_subtasks_on_conn

        def _barrier_lock(*args: Any, **kwargs: Any) -> Any:
            barrier.wait(timeout=15)
            return orig_lock(*args, **kwargs)

        monkeypatch.setattr(repo, "_lock_root_and_open_claimed_direct_subtasks_on_conn", _barrier_lock)

        refusal_errors: list[Exception] = []
        results_lock = threading.Lock()
        orig_refusal = ops._steer_refusal

        def _recording_refusal(err: Exception, req_body: Mapping[str, Any]) -> dict[str, Any]:
            with results_lock:
                refusal_errors.append(err)
            return orig_refusal(err, req_body)

        monkeypatch.setattr(ops, "_steer_refusal", _recording_refusal)

        replies: list[dict[str, Any]] = []
        errors: list[BaseException] = []

        def _worker() -> None:
            try:
                frame = _verify(
                    env,
                    "tasks.steer",
                    body,
                    person_ref=env["alice_ref"],
                    command_id=steer_id,
                )
                reply = asyncio.run(ops.handle(frame))
                with results_lock:
                    replies.append(reply)
            except BaseException as exc:  # noqa: BLE001 - captured for assertion
                with results_lock:
                    errors.append(exc)

        with caplog.at_level(logging.WARNING):
            t1 = threading.Thread(target=_worker)
            t2 = threading.Thread(target=_worker)
            t1.start()
            t2.start()
            t1.join(timeout=30)
            t2.join(timeout=30)

        assert errors == []
        # Losing thread MUST serialize on FOR UPDATE and exit via OutcomeAlreadyStored,
        # never hitting a UniqueViolation / _steer_refusal / operation_outcome_found_after_failure fallback.
        assert refusal_errors == []
        assert "operation_outcome_found_after_failure" not in caplog.text
        assert len(replies) == 2
        assert all(r["outcome"] == "ok" and r["state"] == "accepted" for r in replies)
        assert sorted(bool(r["duplicate"]) for r in replies) == [False, True]

        with repo._connect() as conn:
            outbox_count = conn.execute(
                "SELECT COUNT(*) FROM protocol1_durable_outbox WHERE kind = %s",
                ("task.steer",),
            ).fetchone()[0]
            steer_count = conn.execute(
                f"SELECT COUNT(*) FROM {TEAM_PERSON_STEERS_TABLE} WHERE team_id = %s AND steer_id = %s",
                (TEAM, steer_id),
            ).fetchone()[0]
        assert outbox_count == 1
        assert steer_count == 1


def test_c02_lead_asked_task_query_takes_person_steer_guidance_and_later_task_answer(
    tmp_path: Path,
) -> None:
    """C02 + F1: a lead root task waiting on a TaskQuery it asked treats person task.steer as
    proactive guidance (never an interrupt answer), promotes WAITING -> ACCEPTED at queue[0],
    and when the later task.answer arrives before the queue is drained, the lane drain claims
    IN_PROGRESS and pops the queue entry so the turn runs once with the guidance delivered once."""

    from custom_agents.deferred_message_runtime import (
        DeferredInboxOwner,
        DeferredMessageInbox,
    )
    from custom_agents.execution_lanes_runtime import continue_main_lane
    from custom_agents.lead_steering_runtime import build_turn_steering_instruction
    from custom_agents.protocol1_work_bridge.context import AgentBridgeHostContext
    from custom_agents.protocol1_work_bridge.setup_escalation import (
        AgentBridgeSetupAndEscalationHandler,
    )
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_message_runtime import (
        _handle_task_query_message,
        check_and_process_next_task,
    )
    from custom_agents.task_steering_runtime import (
        consume_pending_proactive_guidance_message,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType, RequesterType
    from runtime_hosting.agent_execution import MAIN_LANE
    from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus

    storage = StorageSettings(
        backend="sqlite",
        sqlite=SqliteStorageSettings(path=str(tmp_path / "lead_c02.db")),
    )
    lead = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage)
    tm = TaskManager(
        logger=lead.logger,
        storage_settings=storage,
    )
    tm.set_owner_identity("lead_1", "TeamLead", TEAM, "TeamArchitect")
    lead.task_manager = tm
    lead.mid_turn_steering = {"enabled": True, "apply_proactive_guidance_before_tools": True}
    lead.stores.conversation_store = None

    root_id = "root_lead_query_1"
    query_id = "task_query_id_lead_c02"
    now_iso = NOW.isoformat()
    root_task = Task(
        task_id=root_id,
        task_type=MessageMetaType.REQUEST,
        problem_statement="Prepare rollout plan",
    )
    root_header = MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1")
    root_meta = MessageMeta(
        msg_correlation_id="corr_lead_q_c02",
        conversation_id="conv_lead_q_c02",
        requester_type=RequesterType.USER_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id="usr_alice"),
    )
    assert tm.add_task(
        root_task,
        root_header,
        root_meta,
        owner_person_id="usr_alice",
        handled_at=now_iso,
    )
    tm.add_task_query(
        root_id,
        TaskQuery(
            task_query_id=query_id,
            parent_task_id=root_id,
            query_type=MessageMetaType.REQUEST,
            message="Which region should receive traffic first?",
        ),
        timestamp=now_iso,
        direction="outbound",
    )
    tm.update_main_task_state(root_id, ProgressState.WAITING, now_iso)
    info = tm.get_task_info(root_id)
    assert info is not None
    assert info.state == ProgressState.WAITING
    assert tm.is_waiting_on_task_query(root_id) is True

    # Wire real DeferredMessageInbox + real continue_main_lane + real check_and_process_next_task.
    lead.deferred_inbox = DeferredMessageInbox(
        owner=DeferredInboxOwner(
            agent_id="lead_1",
            agent_name="TeamLead",
            team_id=TEAM,
            named_agent_type="TeamArchitect",
        ),
        repository=tm.runtime_state_store,
        is_execution_cancelled=lambda task_id: tm.operations_runtime.run(
            tm.is_execution_cancelled, task_id
        ),
        logger=lead.logger,
    )
    llm_calls: list[Task] = []
    observed_during_turn: list[tuple[ProgressState, list[str], Optional[str], str]] = []

    async def _fake_process_llm_interaction(
        *,
        msg_content: Any,
        msg_header: Any,
        msg_meta: Any,
    ) -> Task:
        _ = msg_header, msg_meta
        llm_calls.append(msg_content)
        live = tm.get_task_info(root_id)
        assert live is not None
        guidance_text = await consume_pending_proactive_guidance_message(lead, root_id)
        await build_turn_steering_instruction(lead, root_id)
        observed_during_turn.append(
            (
                live.state,
                list(tm.task_state.task_queue),
                tm.task_state.current_in_progress_task_id,
                guidance_text,
            )
        )
        # Simulate a non-terminal turn that delegates or asks a follow-up question and
        # settles the root back to WAITING (so any stale queue entry or unconsumed
        # priority wake would immediately trigger a duplicate turn in continue_main_lane).
        await tm.operations_runtime.run(
            tm.update_main_task_state,
            root_id,
            ProgressState.WAITING,
            NOW.isoformat(),
        )
        return Task(
            task_id=root_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement="Continuing with answer",
        )

    async def _dispatch_deferred(envelope: MessageEnvelope) -> None:
        assert isinstance(envelope.msg_content, TaskQuery)
        await _handle_task_query_message(
            lead,
            envelope.msg_content,
            envelope.msg_header,
            envelope.msg_meta,
        )

    lead.process_llm_interaction = _fake_process_llm_interaction
    lead.dispatch_deferred_envelope = _dispatch_deferred
    lead.can_continue_pending_work = lambda: not (
        lead.paused or lead.main_lane_busy or lead.should_exit.is_set()
    )
    lead.drain_due_turn_action_outbox = AsyncMock(return_value=False)
    lead.refresh_self_agent_state = AsyncMock()
    lead.check_and_process_next_task = lambda lane=MAIN_LANE: check_and_process_next_task(
        lead, lane
    )
    lead.get_runtime_coordinator = lambda: SimpleNamespace(
        enabled=lambda: False,
        available=lambda: False,
        defer_envelope_if_blocked=lambda **_kw: False,
    )
    lead._find_original_task_query = lambda parent_id, qid: next(
        (
            q
            for q in tm.get_task_queries(parent_id)
            if q.task_query_id == qid and q.query_type == MessageMetaType.REQUEST
        ),
        None,
    )

    admitted_callback_count = 0

    def _on_admitted() -> None:
        nonlocal admitted_callback_count
        admitted_callback_count += 1

    setup_handler = AgentBridgeSetupAndEscalationHandler(
        AgentBridgeHostContext(
            agent=lead,
            host=SimpleNamespace(team=TEAM, profile=SimpleNamespace(runtime="lead_1")),
            clock=lambda: NOW,
            logger=lead.logger,
        ),
        custody_coordinator=SimpleNamespace(
            has_pending_pre_adoption_takeover=lambda _tid: False
        ),
        on_admitted=_on_admitted,
    )

    async def _run() -> None:
        # Step 1: Person's message with recipient='lead' arrives as task.steer -> guidance_applied,
        # NOT an interrupt answer; TaskQuery stays open; root moves WAITING -> ACCEPTED at queue front.
        outcome = await apply_protocol1_task_steer(
            lead,
            task_info=info,
            decoded=_person_steer(
                root_id,
                "steer_proposal_choice_1",
                'For proposal p1 ("Rollout"), I choose: "Canary" (opt_canary)',
            ),
            blob_store=None,
        )
        assert outcome == "guidance_applied"
        assert root_id not in lead.turn_execution.pending_interrupt_responses
        assert [
            item.steering_id
            for item in lead.turn_execution.pending_proactive_task_steering[root_id]
        ] == ["steer_proposal_choice_1"]
        assert tm.is_waiting_on_task_query(root_id) is True
        assert info.state == ProgressState.ACCEPTED
        assert list(tm.task_state.task_queue)[0] == root_id

        # Step 2: Before the queue is drained, the person answers the waiting TaskQuery without
        # recipient -> gateway sends task.answer; lead validates and admits it into deferred_inbox.
        answer_query = TaskQuery(
            task_query_id=query_id,
            parent_task_id=root_id,
            query_type=MessageMetaType.RESPONSE,
            message="Use us-west first.",
        )
        answer_meta = MessageMeta(
            msg_correlation_id="corr_lead_q_c02",
            conversation_id="conv_lead_q_c02",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(canonical_user_id="usr_alice"),
        )
        answer_envelope = MessageEnvelope(
            msg_content=answer_query,
            msg_header=MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            msg_meta=answer_meta,
        )
        verified_gw = SimpleNamespace(
            frame=SimpleNamespace(
                message_id="msg_task_answer_c02",
                issuer=SimpleNamespace(runtime="gateway-1", agent=None),
            ),
            certificate=SimpleNamespace(roles=("gateway",)),
            session=None,
            authority=SimpleNamespace(
                token=SimpleNamespace(
                    bound_to=SimpleNamespace(type="root_task", id=root_id),
                ),
            ),
        )
        decoded_answer = SimpleNamespace(
            task_id=root_id,
            question_id=query_id,
            canonical_user_id="usr_alice",
            text="Use us-west first.",
            envelope=answer_envelope,
            peer_edge=None,
        )
        setup_handler.validate_task_answer(verified_gw, decoded_answer)  # type: ignore[arg-type]
        replay = ReplayAdmission(
            receiver_scope=f"lead:{TEAM}",
            installation=INSTALLATION,
            runtime="gateway-1",
            membership_epoch=1,
            message_id="msg_task_answer_c02",
            kind="task.answer",
            frame_digest="d" * 64,
            idempotency_key="idem_task_answer_c02",
            admitted_at_utc=NOW,
            keep_until_utc=NOW + timedelta(days=1),
        )
        admit_status = await setup_handler.admit_answer(decoded_answer, replay)
        assert admit_status is ReplayStatus.NEW
        assert admitted_callback_count == 1
        assert len(lead.deferred_inbox.messages) == 1

        # Step 3: Run the real main-lane drain (drains deferred_inbox before check_and_process_next_task).
        assert await continue_main_lane(lead) is True

        # State and queue DURING the turn: IN_PROGRESS, removed from task_queue, main slot claimed,
        # and the proactive guidance delivered once.
        assert len(observed_during_turn) == 1
        turn_state, turn_queue, turn_slot, turn_guidance = observed_during_turn[0]
        assert turn_state == ProgressState.IN_PROGRESS
        assert root_id not in turn_queue
        assert turn_slot == root_id
        assert 'For proposal p1 ("Rollout"), I choose: "Canary" (opt_canary)' in turn_guidance

        # State and queue AFTER the turn and full drain: settled cleanly to WAITING, not queued,
        # main slot released, guidance not re-delivered, and NO second turn ran.
        assert tm.is_waiting_on_task_query(root_id) is False
        assert any(
            q.task_query_id == query_id
            and q.query_type == MessageMetaType.RESPONSE
            and q.message == "Use us-west first."
            for q in tm.get_task_queries(root_id)
        )
        after_info = tm.get_task_info(root_id)
        assert after_info is not None
        assert after_info.state == ProgressState.WAITING
        assert root_id not in tm.task_state.task_queue
        assert tm.task_state.current_in_progress_task_id is None
        assert await consume_pending_proactive_guidance_message(lead, root_id) == ""
        assert len(llm_calls) == 1
        assert llm_calls[0].task_id == root_id

    asyncio.run(_run())


def test_f1_accepted_task_query_claim_handles_queued_main_parallel_lane_and_user_stop(
    tmp_path: Path,
) -> None:
    """F1 edge cases: claiming ACCEPTED in _handle_task_query_for_parent works cleanly when
    queued behind another main-lane task, in a parallel lane beside an executing main task,
    and refuses to run after a user stop (durable cancellation barrier or terminal state)."""

    from custom_agents.deferred_message_runtime import (
        DeferredInboxOwner,
        DeferredMessageInbox,
    )
    from custom_agents.execution_lanes_runtime import (
        ParallelLanes,
        continue_main_lane,
        run_lane_step,
    )
    from custom_agents.lead_steering_runtime import build_turn_steering_instruction
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_message_runtime import (
        _handle_task_query_message,
        check_and_process_next_task,
    )
    from custom_agents.task_steering_runtime import (
        consume_pending_proactive_guidance_message,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        DELIVERY_MODE_INTERACTIVE,
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType, RequesterType
    from runtime_hosting.agent_execution import MAIN_LANE
    from runtime_hosting.execution_lanes import parallel_lane
    from storage.protocol1_replay_ledger import ReplayAdmission

    def _wire_lead(db_name: str, *, parallel_lanes: bool = False) -> tuple[Any, TaskManager]:
        storage = StorageSettings(
            backend="sqlite",
            sqlite=SqliteStorageSettings(path=str(tmp_path / db_name)),
        )
        agent = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage)
        tm = TaskManager(logger=agent.logger, storage_settings=storage)
        tm.set_owner_identity("lead_1", "TeamLead", TEAM, "TeamArchitect")
        tm.parallel_lanes_enabled = parallel_lanes
        if parallel_lanes:
            agent.turn_execution.parallel_lanes = ParallelLanes()
            agent.start_parallel_lanes = AsyncMock()
        agent.task_manager = tm
        agent.mid_turn_steering = {"enabled": True, "apply_proactive_guidance_before_tools": True}
        agent.stores.conversation_store = None
        agent.deferred_inbox = DeferredMessageInbox(
            owner=DeferredInboxOwner(
                agent_id="lead_1",
                agent_name="TeamLead",
                team_id=TEAM,
                named_agent_type="TeamArchitect",
            ),
            repository=tm.runtime_state_store,
            is_execution_cancelled=lambda task_id: tm.operations_runtime.run(
                tm.is_execution_cancelled, task_id
            ),
            logger=agent.logger,
        )

        async def _dispatch_deferred(envelope: MessageEnvelope) -> None:
            assert isinstance(envelope.msg_content, TaskQuery)
            await _handle_task_query_message(
                agent,
                envelope.msg_content,
                envelope.msg_header,
                envelope.msg_meta,
            )

        agent.dispatch_deferred_envelope = _dispatch_deferred
        agent.can_continue_pending_work = lambda: not (
            agent.paused or agent.main_lane_busy or agent.should_exit.is_set()
        )
        agent.drain_due_turn_action_outbox = AsyncMock(return_value=False)
        agent.refresh_self_agent_state = AsyncMock()
        agent.check_and_process_next_task = (
            lambda lane=MAIN_LANE: check_and_process_next_task(agent, lane)
        )
        agent.get_runtime_coordinator = lambda: SimpleNamespace(
            enabled=lambda: False,
            available=lambda: False,
            defer_envelope_if_blocked=lambda **_kw: False,
        )
        agent._find_original_task_query = lambda parent_id, qid: next(
            (
                q
                for q in tm.get_task_queries(parent_id)
                if q.task_query_id == qid and q.query_type == MessageMetaType.REQUEST
            ),
            None,
        )
        return agent, tm

    async def _run() -> None:
        now_iso = NOW.isoformat()

        # Case 1: Queued behind another main-lane task (task_queue == [other_main, root_queued]).
        lead1, tm1 = _wire_lead("f1_queued_main.db")
        other_id = "root_other_main"
        root_id = "root_queued_behind"
        for tid, conv in ((other_id, "conv_other"), (root_id, "conv_behind")):
            assert tm1.add_task(
                Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement=f"Work {tid}"),
                MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
                MessageMeta(
                    msg_correlation_id=f"corr_{tid}",
                    conversation_id=conv,
                    requester_type=RequesterType.USER_REQUESTER,
                    gateway_context=GatewayContext(canonical_user_id="usr_alice"),
                ),
                owner_person_id="usr_alice",
                handled_at=now_iso,
            )
        tm1.add_task_query(
            root_id,
            TaskQuery(
                task_query_id="q_behind",
                parent_task_id=root_id,
                query_type=MessageMetaType.REQUEST,
                message="Proceed?",
            ),
            timestamp=now_iso,
            direction="outbound",
        )
        assert list(tm1.task_state.task_queue) == [other_id, root_id]

        calls1: list[tuple[str, ProgressState, list[str], Optional[str]]] = []

        async def _llm1(*, msg_content: Any, msg_header: Any, msg_meta: Any) -> Task:
            _ = msg_header, msg_meta
            tid = msg_content.task_id
            live = tm1.get_task_info(tid)
            assert live is not None
            calls1.append(
                (
                    tid,
                    live.state,
                    list(tm1.task_state.task_queue),
                    tm1.task_state.current_in_progress_task_id,
                )
            )
            await tm1.operations_runtime.run(
                tm1.update_main_task_state, tid, ProgressState.WAITING, now_iso
            )
            return Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="Settled")

        lead1.process_llm_interaction = _llm1
        ans1 = MessageEnvelope(
            msg_content=TaskQuery(
                task_query_id="q_behind",
                parent_task_id=root_id,
                query_type=MessageMetaType.RESPONSE,
                message="Yes, proceed.",
            ),
            msg_header=MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            msg_meta=MessageMeta(
                msg_correlation_id=f"corr_{root_id}",
                conversation_id="conv_behind",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
        )
        await lead1.deferred_inbox.admit_with_replay(
            ans1,
            replay_admission=ReplayAdmission(
                receiver_scope=f"lead:{TEAM}",
                installation=INSTALLATION,
                runtime="gateway-1",
                membership_epoch=1,
                message_id="msg_q_behind",
                kind="task.answer",
                frame_digest="a" * 64,
                idempotency_key="idem_q_behind",
                admitted_at_utc=NOW,
                keep_until_utc=NOW + timedelta(days=1),
            ),
        )
        assert await continue_main_lane(lead1) is True
        # root_id ran first (from deferred_inbox) while IN_PROGRESS and removed from task_queue
        # without disturbing other_id; then other_id ran once from task_queue; root_id never re-ran.
        assert calls1 == [
            (root_id, ProgressState.IN_PROGRESS, [other_id], root_id),
            (other_id, ProgressState.IN_PROGRESS, [], other_id),
        ]
        assert list(tm1.task_state.task_queue) == []

        # Case 2: Parallel lane beside an executing main-lane task.
        lead2, tm2 = _wire_lead("f1_parallel_lane.db", parallel_lanes=True)
        main_id = "root_main_busy"
        par_id = "root_parallel_1"
        assert tm2.add_task(
            Task(task_id=main_id, task_type=MessageMetaType.REQUEST, problem_statement="Main work"),
            MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            MessageMeta(
                msg_correlation_id="corr_main_busy",
                conversation_id="conv_main_busy",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(
                    canonical_user_id="usr_alice",
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    parallel_thread=False,
                ),
            ),
            owner_person_id="usr_alice",
            handled_at=now_iso,
        )
        tm2.update_main_task_state(main_id, ProgressState.IN_PROGRESS, now_iso)
        assert tm2.task_state.current_in_progress_task_id == main_id

        assert tm2.add_task(
            Task(task_id=par_id, task_type=MessageMetaType.REQUEST, problem_statement="Parallel work"),
            MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            MessageMeta(
                msg_correlation_id="corr_par_1",
                conversation_id="conv_par_1",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(
                    canonical_user_id="usr_alice",
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    parallel_thread=True,
                ),
            ),
            owner_person_id="usr_alice",
            handled_at=now_iso,
        )
        tm2.add_task_query(
            par_id,
            TaskQuery(
                task_query_id="q_par_1",
                parent_task_id=par_id,
                query_type=MessageMetaType.REQUEST,
                message="Which option?",
            ),
            timestamp=now_iso,
            direction="outbound",
        )
        tm2.update_main_task_state(par_id, ProgressState.WAITING, now_iso)
        par_info = tm2.get_task_info(par_id)
        assert par_info is not None
        assert (
            await apply_protocol1_task_steer(
                lead2,
                task_info=par_info,
                decoded=_person_steer(par_id, "steer_par_1", "Pick option B"),
                blob_store=None,
            )
            == "guidance_applied"
        )
        assert par_info.state == ProgressState.ACCEPTED
        assert list(tm2.task_state.task_queue) == [par_id]

        par_observations: list[tuple[ProgressState, list[str], Optional[str], str]] = []

        async def _llm2(*, msg_content: Any, msg_header: Any, msg_meta: Any) -> Task:
            _ = msg_header, msg_meta
            tid = msg_content.task_id
            live = tm2.get_task_info(tid)
            assert live is not None
            guidance = await consume_pending_proactive_guidance_message(lead2, tid)
            await build_turn_steering_instruction(lead2, tid)
            par_observations.append(
                (
                    live.state,
                    list(tm2.task_state.task_queue),
                    tm2.task_state.current_in_progress_task_id,
                    guidance,
                )
            )
            await tm2.operations_runtime.run(
                tm2.update_main_task_state, tid, ProgressState.WAITING, now_iso
            )
            return Task(task_id=tid, task_type=MessageMetaType.REQUEST, problem_statement="Settled")

        lead2.process_llm_interaction = _llm2
        ans2 = MessageEnvelope(
            msg_content=TaskQuery(
                task_query_id="q_par_1",
                parent_task_id=par_id,
                query_type=MessageMetaType.RESPONSE,
                message="Option A for the question.",
            ),
            msg_header=MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            msg_meta=MessageMeta(
                msg_correlation_id="corr_par_1",
                conversation_id="conv_par_1",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(
                    canonical_user_id="usr_alice",
                    delivery_mode=DELIVERY_MODE_INTERACTIVE,
                    parallel_thread=True,
                ),
            ),
        )
        await lead2.deferred_inbox.admit_with_replay(
            ans2,
            replay_admission=ReplayAdmission(
                receiver_scope=f"lead:{TEAM}",
                installation=INSTALLATION,
                runtime="gateway-1",
                membership_epoch=1,
                message_id="msg_q_par_1",
                kind="task.answer",
                frame_digest="b" * 64,
                idempotency_key="idem_q_par_1",
                admitted_at_utc=NOW,
                keep_until_utc=NOW + timedelta(days=1),
            ),
        )
        lane = parallel_lane(par_id)
        assert await run_lane_step(lead2, lane) is True
        # Second step finds no remaining work (no duplicate turn).
        assert await run_lane_step(lead2, lane) is False
        assert len(par_observations) == 1
        p_state, p_queue, main_slot, p_guidance = par_observations[0]
        assert p_state == ProgressState.IN_PROGRESS
        assert par_id not in p_queue
        assert main_slot == main_id  # Main lane's running task was NOT preempted.
        assert "Pick option B" in p_guidance
        assert tm2.get_task_info(main_id).state == ProgressState.IN_PROGRESS
        assert tm2.get_task_info(par_id).state == ProgressState.WAITING
        assert await consume_pending_proactive_guidance_message(lead2, par_id) == ""

        # Case 3: User stop before claim (both durable cancellation barrier while ACCEPTED
        # and already-CANCELLED terminal state) must never start process_llm_interaction.
        lead3, tm3 = _wire_lead("f1_user_stop.db")
        stopped_id = "root_stopped_accepted"
        assert tm3.add_task(
            Task(task_id=stopped_id, task_type=MessageMetaType.REQUEST, problem_statement="Stop me"),
            MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            MessageMeta(
                msg_correlation_id="corr_stop",
                conversation_id="conv_stop",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
            owner_person_id="usr_alice",
            handled_at=now_iso,
        )
        tm3.add_task_query(
            stopped_id,
            TaskQuery(
                task_query_id="q_stop",
                parent_task_id=stopped_id,
                query_type=MessageMetaType.REQUEST,
                message="Confirm?",
            ),
            timestamp=now_iso,
            direction="outbound",
        )
        tm3.update_main_task_state(stopped_id, ProgressState.WAITING, now_iso)
        stopped_info = tm3.get_task_info(stopped_id)
        assert stopped_info is not None
        assert (
            await apply_protocol1_task_steer(
                lead3,
                task_info=stopped_info,
                decoded=_person_steer(stopped_id, "steer_before_stop", "Update"),
                blob_store=None,
            )
            == "guidance_applied"
        )
        assert stopped_info.state == ProgressState.ACCEPTED

        # User stop persists durable cancellation barrier before _handle_task_query_message claims turn.
        tm3.record_execution_graph_cancelled(
            root_task_id=stopped_id,
            task_ids=[stopped_id],
            canonical_user_id="usr_alice",
            command_id="stop_cmd_1",
            reason="Stopped by user.",
            cancelled_at=now_iso,
        )
        llm3_calls: list[Any] = []
        lead3.process_llm_interaction = AsyncMock(side_effect=lambda **kw: llm3_calls.append(kw))
        await _handle_task_query_message(
            lead3,
            TaskQuery(
                task_query_id="q_stop",
                parent_task_id=stopped_id,
                query_type=MessageMetaType.RESPONSE,
                message="Late answer after stop.",
            ),
            MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            MessageMeta(
                msg_correlation_id="corr_stop",
                conversation_id="conv_stop",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
        )
        assert llm3_calls == []
        assert tm3.get_task_info(stopped_id).state == ProgressState.ACCEPTED
        assert tm3.task_state.current_in_progress_task_id is None

        # Also verify an already-CANCELLED task (even without durable barrier, e.g. local cancel)
        # is never transitioned back to IN_PROGRESS or executed.
        tm3.identity.team_id = None
        tm3.update_main_task_state(stopped_id, ProgressState.CANCELLED, now_iso)
        await _handle_task_query_message(
            lead3,
            TaskQuery(
                task_query_id="q_stop",
                parent_task_id=stopped_id,
                query_type=MessageMetaType.RESPONSE,
                message="Another late answer.",
            ),
            MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            MessageMeta(
                msg_correlation_id="corr_stop",
                conversation_id="conv_stop",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
        )
        assert llm3_calls == []
        assert tm3.get_task_info(stopped_id).state == ProgressState.CANCELLED
        assert tm3.task_state.current_in_progress_task_id is None

    asyncio.run(_run())


def test_c07_transient_cancellation_lookup_failure_requeues_waiting_parent_without_stranding(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C07: Transient cancellation-store lookup failures must not strand a WAITING parent's answer."""
    import sqlite3

    from custom_agents.deferred_message_runtime import (
        DeferredInboxOwner,
        DeferredMessageInbox,
    )
    from custom_agents.execution_lanes_runtime import continue_main_lane
    from custom_agents.task_manager import TaskManager
    from custom_agents.task_message_runtime import (
        _handle_task_query_message,
        check_and_process_next_task,
    )
    from custom_messages.contracts.envelope_v1 import MessageEnvelope
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task, TaskQuery
    from custom_messages.enums import MessageMetaType, RequesterType
    from runtime_hosting.agent_execution import MAIN_LANE
    from storage.protocol1_replay_ledger import ReplayAdmission

    def _wire_waiting_parent(
        db_name: str, root_id: str, query_id: str
    ) -> tuple[Any, TaskManager, list[tuple[ProgressState, list[str]]]]:
        now_iso = NOW.isoformat()
        storage = StorageSettings(
            backend="sqlite",
            sqlite=SqliteStorageSettings(path=str(tmp_path / db_name)),
        )
        agent = _make_agent(agent_id="lead_1", is_lead=True, storage_settings=storage)
        tm = TaskManager(logger=agent.logger, storage_settings=storage)
        tm.set_owner_identity("lead_1", "TeamLead", TEAM, "TeamArchitect")
        agent.task_manager = tm
        agent.stores.conversation_store = None
        agent.deferred_inbox = DeferredMessageInbox(
            owner=DeferredInboxOwner(
                agent_id="lead_1",
                agent_name="TeamLead",
                team_id=TEAM,
                named_agent_type="TeamArchitect",
            ),
            repository=tm.runtime_state_store,
            is_execution_cancelled=lambda task_id: tm.operations_runtime.run(
                tm.is_execution_cancelled, task_id
            ),
            logger=agent.logger,
        )

        turns: list[tuple[ProgressState, list[str]]] = []

        async def _llm(*, msg_content: Any, msg_header: Any, msg_meta: Any) -> Task:
            _ = msg_header, msg_meta
            tid = msg_content.task_id
            live = tm.get_task_info(tid)
            assert live is not None
            turns.append((live.state, list(tm.task_state.task_queue)))
            await tm.operations_runtime.run(
                tm.update_main_task_state, tid, ProgressState.WAITING, now_iso
            )
            return Task(
                task_id=tid,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Settled",
            )

        async def _dispatch_deferred(envelope: MessageEnvelope) -> None:
            assert isinstance(envelope.msg_content, TaskQuery)
            await _handle_task_query_message(
                agent,
                envelope.msg_content,
                envelope.msg_header,
                envelope.msg_meta,
            )

        agent.process_llm_interaction = _llm
        agent.dispatch_deferred_envelope = _dispatch_deferred
        agent.can_continue_pending_work = lambda: not (
            agent.paused or agent.main_lane_busy or agent.should_exit.is_set()
        )
        agent.drain_due_turn_action_outbox = AsyncMock(return_value=False)
        agent.refresh_self_agent_state = AsyncMock()
        agent.check_and_process_next_task = (
            lambda lane=MAIN_LANE: check_and_process_next_task(agent, lane)
        )
        agent.get_runtime_coordinator = lambda: SimpleNamespace(
            enabled=lambda: False,
            available=lambda: False,
            defer_envelope_if_blocked=lambda **_kw: False,
        )
        agent._find_original_task_query = lambda parent_id, qid: next(
            (
                q
                for q in tm.get_task_queries(parent_id)
                if q.task_query_id == qid and q.query_type == MessageMetaType.REQUEST
            ),
            None,
        )

        assert tm.add_task(
            Task(
                task_id=root_id,
                task_type=MessageMetaType.REQUEST,
                problem_statement="Handle question",
            ),
            MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            MessageMeta(
                msg_correlation_id=f"corr_{root_id}",
                conversation_id=f"conv_{root_id}",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
            owner_person_id="usr_alice",
            handled_at=now_iso,
        )
        tm.add_task_query(
            root_id,
            TaskQuery(
                task_query_id=query_id,
                parent_task_id=root_id,
                query_type=MessageMetaType.REQUEST,
                message="Which option?",
            ),
            timestamp=now_iso,
            direction="outbound",
        )
        tm.update_main_task_state(root_id, ProgressState.WAITING, now_iso)
        assert list(tm.task_state.task_queue) == []
        return agent, tm, turns

    async def _admit_answer(agent: Any, root_id: str, query_id: str, msg_id: str) -> None:
        envelope = MessageEnvelope(
            msg_content=TaskQuery(
                task_query_id=query_id,
                parent_task_id=root_id,
                query_type=MessageMetaType.RESPONSE,
                message="Go with option A.",
            ),
            msg_header=MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_1"),
            msg_meta=MessageMeta(
                msg_correlation_id=f"corr_{root_id}",
                conversation_id=f"conv_{root_id}",
                requester_type=RequesterType.USER_REQUESTER,
                gateway_context=GatewayContext(canonical_user_id="usr_alice"),
            ),
        )
        await agent.deferred_inbox.admit_with_replay(
            envelope,
            replay_admission=ReplayAdmission(
                receiver_scope=f"lead:{TEAM}",
                installation=INSTALLATION,
                runtime="gateway-1",
                membership_epoch=1,
                message_id=msg_id,
                kind="task.answer",
                frame_digest="c" * 64,
                idempotency_key=f"idem_{msg_id}",
                admitted_at_utc=NOW,
                keep_until_utc=NOW + timedelta(days=1),
            ),
        )

    def _fail_first_n_lookups(tm: TaskManager, failures: int) -> None:
        real_lookup = tm.runtime_state_store.get_task_cancellation
        remaining = {"count": failures}

        def _flaky_lookup(*args: Any, **kwargs: Any) -> Any:
            if remaining["count"] > 0:
                remaining["count"] -= 1
                raise sqlite3.OperationalError("database is locked")
            return real_lookup(*args, **kwargs)

        tm.runtime_state_store.get_task_cancellation = _flaky_lookup  # type: ignore[method-assign]

    async def _run() -> None:
        caplog.set_level("WARNING")

        # Case 1: Single transient cancellation lookup failure on a WAITING parent.
        agent1, tm1, turns1 = _wire_waiting_parent(
            "c07_once.db", "root_c07_once", "q_c07_once"
        )
        _fail_first_n_lookups(tm1, 1)
        await _admit_answer(agent1, "root_c07_once", "q_c07_once", "msg_c07_1")
        assert await continue_main_lane(agent1) is True
        assert await continue_main_lane(agent1) is True
        assert len(turns1) == 1
        assert turns1[0] == (ProgressState.IN_PROGRESS, [])
        assert tm1.is_waiting_on_task_query("root_c07_once") is False
        assert list(tm1.task_state.task_queue) == []
        assert list(agent1.deferred_inbox.messages) == []
        assert any(
            "task_query_turn_claim_refused" in rec.getMessage()
            and "task_id=root_c07_once" in rec.getMessage()
            and "task_query_id=q_c07_once" in rec.getMessage()
            and "reason=cancellation_check_failed_requeued" in rec.getMessage()
            for rec in caplog.records
        )

        # Case 2: Both initial fail-closed check AND confirming fail_closed=False lookup fail;
        # the task is still queued and runs once when the queue's own claim succeeds.
        agent2, tm2, turns2 = _wire_waiting_parent(
            "c07_twice.db", "root_c07_twice", "q_c07_twice"
        )
        _fail_first_n_lookups(tm2, 2)
        await _admit_answer(agent2, "root_c07_twice", "q_c07_twice", "msg_c07_2")
        assert await continue_main_lane(agent2) is True
        assert await continue_main_lane(agent2) is True
        assert len(turns2) == 1
        assert turns2[0] == (ProgressState.IN_PROGRESS, [])
        assert tm2.is_waiting_on_task_query("root_c07_twice") is False
        assert list(tm2.task_state.task_queue) == []

        # Case 3: Confirming lookup fails for a REALLY stopped WAITING parent; it is queued
        # as unconfirmed, and the queue's own claim still checks for the stop and blocks it.
        agent3, tm3, turns3 = _wire_waiting_parent(
            "c07_stopped_twice.db", "root_c07_stopped", "q_c07_stopped"
        )
        tm3.record_execution_graph_cancelled(
            root_task_id="root_c07_stopped",
            task_ids=["root_c07_stopped"],
            canonical_user_id="usr_alice",
            command_id="stop_c07_1",
            reason="Stopped by user.",
            cancelled_at=NOW.isoformat(),
        )
        _fail_first_n_lookups(tm3, 2)
        await _admit_answer(agent3, "root_c07_stopped", "q_c07_stopped", "msg_c07_3")
        assert await continue_main_lane(agent3) is True
        assert await continue_main_lane(agent3) is True
        assert turns3 == []
        assert tm3.task_state.current_in_progress_task_id is None

        # Case 4: Confirmed cancellation (healthy store) refuses without requeueing and logs.
        caplog.clear()
        agent4, tm4, turns4 = _wire_waiting_parent(
            "c07_confirmed_stop.db", "root_c07_confirmed", "q_c07_confirmed"
        )
        tm4.record_execution_graph_cancelled(
            root_task_id="root_c07_confirmed",
            task_ids=["root_c07_confirmed"],
            canonical_user_id="usr_alice",
            command_id="stop_c07_2",
            reason="Stopped by user.",
            cancelled_at=NOW.isoformat(),
        )
        await _admit_answer(
            agent4, "root_c07_confirmed", "q_c07_confirmed", "msg_c07_4"
        )
        assert await continue_main_lane(agent4) is True
        assert turns4 == []
        assert tm4.get_task_info("root_c07_confirmed").state == ProgressState.WAITING
        assert list(tm4.task_state.task_queue) == []
        assert any(
            "task_query_turn_claim_refused" in rec.getMessage()
            and "task_id=root_c07_confirmed" in rec.getMessage()
            and "task_query_id=q_c07_confirmed" in rec.getMessage()
            and "reason=execution_cancelled" in rec.getMessage()
            for rec in caplog.records
        )

        # Case 5: Terminal parent refuses without requeueing and logs task_id, task_query_id and reason.
        caplog.clear()
        agent5, tm5, turns5 = _wire_waiting_parent(
            "c07_terminal.db", "root_c07_terminal", "q_c07_terminal"
        )
        tm5.update_main_task_state("root_c07_terminal", ProgressState.CANCELLED, NOW.isoformat())
        await _admit_answer(
            agent5, "root_c07_terminal", "q_c07_terminal", "msg_c07_5"
        )
        assert await continue_main_lane(agent5) is True
        assert turns5 == []
        assert tm5.get_task_info("root_c07_terminal").state == ProgressState.CANCELLED
        assert list(tm5.task_state.task_queue) == []
        assert any(
            "task_query_turn_claim_refused" in rec.getMessage()
            and "task_id=root_c07_terminal" in rec.getMessage()
            and "task_query_id=q_c07_terminal" in rec.getMessage()
            and "reason=task_terminal:cancelled" in rec.getMessage()
            for rec in caplog.records
        )

    asyncio.run(_run())
