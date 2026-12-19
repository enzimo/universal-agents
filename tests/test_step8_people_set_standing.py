"""Unit and SQLite/PostgreSQL tests for Step 8 Checkpoint 4: ``people.set_standing`` and single-owner sweeps (A5, C01, C05).

Covers:
- Gateway-signed administrator authorization via ``access_control.people.is_administrator``
  (non-admin and inactive admin refusal with ``administrator_required``, wrong-signer
  ``FrameRefused("bad_authority")``, ``CommandOnce`` idempotency, standing mismatch logging).
- Disable flow: stops claimed root + worker and queued tasks via ``TeamTaskStopper``,
  pauses personal Objectives under ``ObjectiveRepository.objective_lifecycle_lock``,
  deletes personal and per-person system schedules, transfers team schedules (including
  heartbeat launchers with fresh item conversations) to an active administrator with a
  deduplicated Inbox notice, and preserves personal memory and conversations.
- Real gateway order (C01): ``team.delete_person_data`` BEFORE ``people.set_standing``
  preserves claimed holders and delivers signed ``task.stop`` to both claimed root holder
  and claimed worker (even with ``person_ref=None`` on the child row).
- Remove & restore flow: deletes task records, objectives (locked), memory-review jobs,
  moves workspace folder atomically out of ``workspaces/`` without copying or following
  planted symlinks, holds memory/conversations, and restores them cleanly on restore.
- Single-owner departure sweep & per-person DB lease (C05): startup/upkeep sweep settles
  departed people, purges expired holds, records ``person_departure_sweeps`` for read-only
  lead inspection, and serializes concurrent commands/sweeps via ``person_departure_lock``.
- OpenShell mode (C05): loud error + ``settled_with_problems`` when OpenShell env or CLI
  is missing in ``openshell`` mode, successful sandbox deletion when configured, and
  ``docker.launch_headless.build_team_services_env`` wiring OpenShell env while stripping secrets.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from access_control.held_person_folders import held_folder_path
from runtime_settings.instance_config import GatewayInstanceConfig
from custom_agents.conversation_store import ConversationStore
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.person_departure_runtime import read_latest_departure_sweep_summary
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.access_v2 import AccessNoticeKind, PersonStanding, TeamPersonV1, new_person_ref
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveStatus,
    ObjectiveWorkPolicyStatus,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.records.objectives import ObjectiveScheduleLink
from custom_messages.wire.refusals import FrameRefused
from docker.launch_headless import build_team_services_env
from ua_kernel.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.config import StorageSettings
from storage.durable_owner_scope_repository import create_durable_owner_scope_repository
from storage.objective_repository import create_objective_repository
from storage.objective_work_repository import create_objective_work_repository
from storage.person_departure_repository import (
    PersonDepartureLockTimeout,
    PersonDepartureRepository,
)
from storage.pinned_memory_repository import create_pinned_memory_repository
from storage.task_archive_repository import create_task_archive_repository
from storage.team_custody_fsm import STATE_CLAIMED, STATE_WITHDRAWN
from storage.team_custody_repository import TeamCustodyRepository
from team_services.dead_letters import PersonDataDeleteReply, TeamPersonDepartureService
from team_services.objectives import ObjectiveOperations
from team_services.person_standing import PEOPLE_SET_STANDING_KIND, PersonStandingOperations
from team_services.process import team_operations
from tests.memory_support import SYSTEM_MEMORY_WRITER
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import TEAM, _FakeClock
from tests.test_step8_objectives_operations import (
    LEAD_TYPE,
    _durable_scope,
    _seed_objective,
    _seed_objective_schedule,
    _seed_policy,
)
from tests.test_step8_tasks_inventory_cancel import (
    _list_outbox_stops,
    _seed_task,
    _setup_env,
)
from tests.test_step8_tasks_progress_probe_steer import _InMemoryBlobStore

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)


def _set_person_standing(
    access_repo: AccessRepository,
    *,
    person_id: str,
    standing: PersonStanding,
    roles: tuple[str, ...] = (),
    now: datetime = NOW,
) -> str:
    existing = access_repo.team_person(TEAM, person_id)
    person_ref = existing.person_ref if existing is not None else new_person_ref()
    all_people = [
        rec for rec in access_repo.team_people(TEAM) if rec.person_id != person_id
    ]
    all_people.append(
        TeamPersonV1(
            person_ref=person_ref,
            team_id=TEAM,
            person_id=person_id,
            standing=standing,
            roles=roles,
            changed_at_utc=now,
        )
    )
    access_repo.replace_people(TEAM, all_people, at=now)
    return person_ref


def _standing_env(
    storage: StorageSettings,
    tmp_path: Path,
    *,
    security_layer_mode: str = "broker",
    env_override: Optional[dict[str, str]] = None,
    use_real_departure_service: bool = True,
) -> dict[str, Any]:
    base = _setup_env(storage, tmp_path)
    layout = InstanceLayout(tmp_path / "instance")
    layout.root.mkdir(parents=True, exist_ok=True)
    obj_repo = create_objective_repository(storage_settings=storage)
    work_repo = create_objective_work_repository(storage)
    scope_repo = create_durable_owner_scope_repository(storage_settings=storage)
    dep_repo = PersonDepartureRepository(storage)
    hb_store = HeartbeatStore(db_path=storage.sqlite_path or "", storage_settings=storage)
    conv_store = ConversationStore(
        db_path=storage.sqlite_path or "",
        storage_settings=storage,
        artifacts_dir=layout.conversation_artifacts_dir,
    )
    mem_repo = create_pinned_memory_repository(storage)
    review_store = MemoryReviewStore(storage_settings=storage)
    archive_repo = create_task_archive_repository(storage_settings=storage)
    blobs = _InMemoryBlobStore()

    obj_ops = ObjectiveOperations(
        team_id=TEAM,
        lead_agent_type=LEAD_TYPE,
        objective_repository=obj_repo,
        durable_owner_scope_repository=scope_repo,
        plan_repository=base["plan_repo"],
        objective_work_repository=work_repo,
        custody_repository=base["custody_repo"],
        stopper=base["stopper"],
        people=base["people"],
        schedule_store=base["schedule_store"],
        heartbeat_store=hb_store,
        blobs=blobs,
        clock=base["clock"],
        logger=logging.getLogger("test.step8.people.objectives"),
    )

    class _FakeDlqNc:
        async def request(self, subject: str, payload: bytes = b"", timeout: float = 5.0) -> Any:
            _ = (subject, payload, timeout)
            return SimpleNamespace(
                data=json.dumps({"state": {"messages": 0, "first_seq": 1, "last_seq": 0}}).encode("utf-8")
            )

    fake_live = SimpleNamespace(nc=_FakeDlqNc())

    departure_service: Optional[TeamPersonDepartureService] = None
    if use_real_departure_service:
        departure_service = TeamPersonDepartureService(
            team_id=TEAM,
            live_fn=lambda: fake_live,  # type: ignore[arg-type]
            people=base["people"],
            blobs=None,
            custody=base["custody_service"],
            access_repository=base["access_repo"],
            clock=base["clock"],
            logger=logging.getLogger("test.step8.people.departure_svc"),
        )

    ops = PersonStandingOperations(
        team_id=TEAM,
        people=base["people"],
        custody_repository=base["custody_repo"],
        stopper=base["stopper"],
        objectives=obj_ops,
        objective_repository=obj_repo,
        departure_repository=dep_repo,
        schedule_store=base["schedule_store"],
        heartbeat_store=hb_store,
        departure_service=departure_service,
        access_repository=base["access_repo"],
        layout=layout,
        security_layer_mode=security_layer_mode,
        env=env_override,
        clock=base["clock"],
        logger=logging.getLogger("test.step8.people"),
    )
    return {
        **base,
        "layout": layout,
        "obj_repo": obj_repo,
        "work_repo": work_repo,
        "dep_repo": dep_repo,
        "hb_store": hb_store,
        "conv_store": conv_store,
        "mem_repo": mem_repo,
        "review_store": review_store,
        "archive_repo": archive_repo,
        "obj_ops": obj_ops,
        "departure_service": departure_service,
        "ops": ops,
    }


def _seed_schedule(
    store: ScheduleStore,
    *,
    schedule_id: str,
    owner_id: str,
    schedule_name: Optional[str] = None,
    management_class: ScheduleManagementClass = ScheduleManagementClass.USER,
    system_kind: Optional[SystemScheduleKind] = None,
    conversation_id: Optional[str] = None,
    heartbeat_source_id: Optional[str] = None,
) -> ScheduledMessage:
    sched = ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=schedule_name or f"Schedule {schedule_id}",
        management_class=management_class,
        system_schedule_kind=system_kind,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Run scheduled work."),
        payload_header=MessageHeader(from_agent_id="gateway", to_routing_path="lead_1"),
        payload_meta=MessageMeta(
            conversation_id=conversation_id or f"conv_{schedule_id}",
            gateway_context=GatewayContext(
                canonical_user_id=owner_id,
                heartbeat_source_id=heartbeat_source_id,
            ),
        ),
        interval_ms=86_400_000,
    )
    store.add(sched)
    return sched


@pytest.mark.parametrize("backend", BACKENDS)
def test_people_set_standing_auth_idempotency_and_mismatch(
    backend: str, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Admin-only authorization via access_control.people, CommandOnce idempotency, and standing mismatch logging."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        ops: PersonStandingOperations = env["ops"]
        access_repo: AccessRepository = env["access_repo"]

        # Disable Alice in the people copy.
        _set_person_standing(access_repo, person_id="usr_alice", standing=PersonStanding.DISABLED, roles=())

        async def _run() -> None:
            # 1. Active non-admin member (Bob) is refused with administrator_required.
            f_member = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "pstand_member", "person": env["alice_ref"], "expected_standing": "disabled"},
                person_ref=env["bob_ref"],
            )
            r_member = await ops.handle(f_member)
            assert r_member["outcome"] == "administrator_required"
            # Cached refusal returned on repeat.
            assert await ops.handle(f_member) == r_member

            # 2. Disabled caller is refused with administrator_required.
            f_dis = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "pstand_dis", "person": env["alice_ref"], "expected_standing": "disabled"},
                person_ref=env["disabled_ref"],
            )
            assert (await ops.handle(f_dis))["outcome"] == "administrator_required"

            # 3. Wrong token signer raises FrameRefused("bad_authority").
            f_spoof = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "pstand_spoof", "person": env["alice_ref"], "expected_standing": "disabled"},
                person_ref=env["admin_ref"],
                sender=env["gw_id"],
                token_signer=env["other_gw_id"],
            )
            with pytest.raises(FrameRefused) as exc_bad:
                await ops.handle(f_spoof)
            assert exc_bad.value.code == "bad_authority"

            # 4. Unknown target person_ref returns retryable runtime_error.
            f_unknown = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "pstand_unknown", "person": new_person_ref(), "expected_standing": "disabled"},
                person_ref=env["admin_ref"],
            )
            assert (await ops.handle(f_unknown))["outcome"] == "runtime_error"

            # 5. Active admin succeeds; standing mismatch acts on people copy ("disabled") and logs event.
            f_ok = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "pstand_ok_1", "person": env["alice_ref"], "expected_standing": "removed"},
                person_ref=env["admin_ref"],
            )
            with caplog.at_level(logging.WARNING, logger="test.step8.people"):
                r_ok = await ops.handle(f_ok)
            assert r_ok["outcome"] == "ok"
            assert r_ok["state"] == "settled"
            assert r_ok["standing"] == "disabled"
            assert "event=person_standing_mismatch" in caplog.text

            # 6. CommandOnce idempotency: exact repeat returns stored reply without re-running.
            assert await ops.handle(f_ok) == r_ok

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_people_set_standing_disable_stops_work_objectives_and_transfers_team_schedules(
    backend: str, tmp_path: Path
) -> None:
    """Disable stops running/queued tasks, pauses personal Objectives, deletes personal schedules, and transfers team schedules."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        ops: PersonStandingOperations = env["ops"]
        access_repo: AccessRepository = env["access_repo"]
        custody_repo: TeamCustodyRepository = env["custody_repo"]
        outbox_repo = env["outbox_repo"]
        obj_repo = env["obj_repo"]
        work_repo = env["work_repo"]
        schedule_store: ScheduleStore = env["schedule_store"]
        hb_store: HeartbeatStore = env["hb_store"]
        mem_repo = env["mem_repo"]
        conv_store: ConversationStore = env["conv_store"]
        clock: _FakeClock = env["clock"]
        scope = _durable_scope()

        # Seed Alice's active task tree: claimed root, claimed worker child, queued child.
        _seed_task(
            custody_repo,
            task_id="root_dis_1",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", LEAD_TYPE, "lead"),
        )
        _seed_task(
            custody_repo,
            task_id="child_dis_claimed",
            root_task_id="root_dis_1",
            parent_task_id="root_dis_1",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            target_kind="pool",
            target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            custody_repo,
            task_id="child_dis_queued",
            root_task_id="root_dis_1",
            parent_task_id="root_dis_1",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            target_kind="pool",
            target_id="Writer",
        )

        # Seed Alice's active Objective + managed schedule + work policy.
        _seed_objective_schedule(schedule_store, schedule_id="sched_obj_a", owner_id="usr_alice", objective_id="obj_dis_a")
        _seed_objective(
            obj_repo,
            objective_id="obj_dis_a",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
            schedule_links=[ObjectiveScheduleLink(schedule_id="sched_obj_a", managed_by_objective=True)],
        )
        _seed_policy(work_repo, objective_id="obj_dis_a", owner_canonical_user_id="usr_alice", schedule_id="sched_obj_a")

        # Seed Alice's personal schedule, per-person system schedule, and a team heartbeat launcher.
        _seed_schedule(schedule_store, schedule_id="sched_personal_a", owner_id="usr_alice")
        _seed_schedule(
            schedule_store,
            schedule_id="sched_usermem_a",
            owner_id="usr_alice",
            management_class=ScheduleManagementClass.SYSTEM,
            system_kind=SystemScheduleKind.MEMORY_REVIEW_USERMEM,
        )
        hb_store.ensure_source(source_id="hb_src_team")
        hb_item = hb_store.add_item(
            source_id="hb_src_team",
            title="Monitor team",
            instruction="Check health",
            conversation_id="conv_hb_old",
            heartbeat_item_id="hb_item_1",
        )
        _seed_schedule(
            schedule_store,
            schedule_id="sched_team_hb",
            owner_id="usr_alice",
            schedule_name="heartbeat:team_health",
            management_class=ScheduleManagementClass.SYSTEM,
            system_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER,
            conversation_id="conv_launcher_old",
            heartbeat_source_id="hb_src_team",
        )

        # Seed Alice's memory and conversation (must remain intact on disable).
        mem_repo.create_usermem(
            canonical_user_id="usr_alice",
            fact_text="Alice prefers dark mode.",
            capacity=100,
            tags=["prefs"],
            writer=SYSTEM_MEMORY_WRITER,
        )
        conv_store.ensure_thread(
            conversation_id="conv_alice_1",
            team_id=TEAM,
            owner_agent_id=scope,
            owner_agent_name=LEAD_TYPE,
            requester_name="Alice",
            requester_id="usr_alice",
            root_task_id="root_conv_a1",
            owner_canonical_user_id="usr_alice",
        )

        # Mark Alice disabled in the people copy.
        _set_person_standing(access_repo, person_id="usr_alice", standing=PersonStanding.DISABLED, roles=())

        async def _run() -> None:
            frame = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "req_disable_alice", "person": env["alice_ref"], "expected_standing": "disabled"},
                person_ref=env["admin_ref"],
            )
            reply = await ops.handle(frame)
            assert reply["outcome"] == "ok"
            assert reply["state"] == "settled"
            assert reply["standing"] == "disabled"
            assert reply["tasks_stopped"] == 1
            assert reply["objectives_stopped"] == 1
            assert reply["schedules_deleted"] == 3  # sched_obj_a, sched_personal_a, sched_usermem_a
            assert reply["objectives_deleted"] == 0
            assert reply["held_record_count"] == 0
            assert reply["problems"] == []
            assert reply["team_schedules_moved"] == [
                {
                    "schedule_id": "sched_team_hb",
                    "schedule_name": "heartbeat:team_health",
                    "new_owner": env["admin_ref"],
                }
            ]

        asyncio.run(_run())

        # Verify task stops + withdrawal + restart barriers.
        assert custody_repo.get(TEAM, "child_dis_queued").state == STATE_WITHDRAWN  # type: ignore[union-attr]
        assert custody_repo.get(TEAM, "root_dis_1").stop_requested is True  # type: ignore[union-attr]
        assert custody_repo.get(TEAM, "child_dis_claimed").stop_requested is True  # type: ignore[union-attr]
        stops = _list_outbox_stops(outbox_repo, f"team_services:{TEAM}")
        assert {s["body"]["task_id"] for s in stops} == {"root_dis_1", "child_dis_claimed"}

        # Verify Objective paused + work policy disabled.
        paused_obj = obj_repo.get_objective("obj_dis_a", owner_agent_id=scope)
        assert paused_obj is not None and paused_obj.status == ObjectiveStatus.PAUSED
        pol = work_repo.get_policy("obj_dis_a", owner_agent_id=scope)
        assert pol is not None and pol.status == ObjectiveWorkPolicyStatus.DISABLED

        # Verify personal schedules deleted and team schedule transferred to admin with new conversation IDs.
        assert schedule_store.get_scheduled_message("sched_personal_a") is None
        assert schedule_store.get_scheduled_message("sched_usermem_a") is None
        assert schedule_store.get_scheduled_message("sched_obj_a") is None
        moved = schedule_store.get_scheduled_message("sched_team_hb")
        assert moved is not None
        assert moved.payload_meta.gateway_context.canonical_user_id == "usr_admin"
        assert moved.payload_meta.conversation_id != "conv_launcher_old"
        updated_hb = hb_store.get_item(hb_item.heartbeat_item_id)
        assert updated_hb is not None and updated_hb.conversation_id != "conv_hb_old"
        notices = [
            n
            for n, _ in access_repo.notices_for(TEAM, person_id="usr_admin", roles=("admin",))
            if n.kind is AccessNoticeKind.SCHEDULES_TO_REVIEW
        ]
        assert len(notices) == 1 and "sched_team_hb" in notices[0].summary

        # Verify personal memory and conversations are kept on disable.
        assert len(mem_repo.list_usermem(canonical_user_id="usr_alice")) == 1
        assert conv_store.get_thread("conv_alice_1") is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_people_set_standing_real_gateway_order_delivers_task_stop_to_root_and_worker(
    backend: str, tmp_path: Path
) -> None:
    """C01: Real gateway order (team.delete_person_data FIRST, then people.set_standing) delivers task.stop to claimed root + worker."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        ops: PersonStandingOperations = env["ops"]
        dep_svc: TeamPersonDepartureService = env["departure_service"]
        access_repo: AccessRepository = env["access_repo"]
        custody_repo: TeamCustodyRepository = env["custody_repo"]
        outbox_repo = env["outbox_repo"]
        clock: _FakeClock = env["clock"]

        # Seed claimed root (lead_1), claimed worker child (with person_ref=None!), and queued child.
        _seed_task(
            custody_repo,
            task_id="root_c01",
            person_ref=env["alice_ref"],
            now=clock.now,
            claim_by=("lead_1", LEAD_TYPE, "lead"),
        )
        _seed_task(
            custody_repo,
            task_id="worker_c01",
            root_task_id="root_c01",
            parent_task_id="root_c01",
            person_ref=None,
            now=clock.now + timedelta(seconds=1),
            target_kind="pool",
            target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            custody_repo,
            task_id="queued_c01",
            root_task_id="root_c01",
            parent_task_id="root_c01",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            target_kind="pool",
            target_id="Writer",
        )

        _set_person_standing(access_repo, person_id="usr_alice", standing=PersonStanding.DISABLED, roles=())

        async def _run() -> None:
            # Step 1 (Gateway order): team.delete_person_data runs FIRST!
            del_reply: PersonDataDeleteReply = await dep_svc.delete_person_data(env["alice_ref"])
            assert del_reply.outcome in ("ok", "retry_later")

            # Claimed root + worker stay CLAIMED with holder intact and stop_requested=True!
            root_mid = custody_repo.get(TEAM, "root_c01")
            worker_mid = custody_repo.get(TEAM, "worker_c01")
            queued_mid = custody_repo.get(TEAM, "queued_c01")
            assert root_mid is not None and root_mid.state == STATE_CLAIMED and root_mid.holder_agent_id == "lead_1"
            assert root_mid.stop_requested is True
            assert worker_mid is not None and worker_mid.state == STATE_CLAIMED and worker_mid.holder_agent_id == "worker_1"
            assert worker_mid.stop_requested is True
            assert queued_mid is not None and queued_mid.state == STATE_WITHDRAWN

            # Step 2: people.set_standing runs SECOND!
            frame = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "req_c01_second", "person": env["alice_ref"], "expected_standing": "disabled"},
                person_ref=env["admin_ref"],
            )
            reply = await ops.handle(frame)
            assert reply["outcome"] == "ok" and reply["state"] == "settled"
            assert reply["tasks_stopped"] == 1

            # Signed task.stop frames reached BOTH claimed root holder (lead_1) AND claimed worker (worker_1)!
            stops = _list_outbox_stops(outbox_repo, f"team_services:{TEAM}")
            targets = {(s["body"]["task_id"], s["correlation"]["holder"]) for s in stops}
            assert ("root_c01", "lead_1") in targets
            assert ("worker_c01", "worker_1") in targets

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_people_set_standing_remove_moves_folder_without_copying_and_restore_brings_back(
    backend: str, tmp_path: Path
) -> None:
    """Remove deletes task/objective/review records, moves folder atomically out of workspaces/, holds memory/convs; restore returns all."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        ops: PersonStandingOperations = env["ops"]
        access_repo: AccessRepository = env["access_repo"]
        dep_repo: PersonDepartureRepository = env["dep_repo"]
        obj_repo = env["obj_repo"]
        mem_repo = env["mem_repo"]
        conv_store: ConversationStore = env["conv_store"]
        review_store: MemoryReviewStore = env["review_store"]
        archive_repo = env["archive_repo"]
        layout: InstanceLayout = env["layout"]
        scope = _durable_scope()

        # Seed Alice's workspace folder with a regular file + planted symlink to outside file.
        alice_dir = layout.person_dir("usr_alice")
        alice_dir.mkdir(parents=True, exist_ok=True)
        note_file = alice_dir / "notes.md"
        note_file.write_text("private notes", encoding="utf-8")
        orig_inode = note_file.stat().st_ino
        outside_file = tmp_path / "outside_secret.txt"
        outside_file.write_text("do not touch", encoding="utf-8")
        os.symlink(outside_file, alice_dir / "planted_link")

        # Seed records: objective, completed task, memory review job, personal memory, conversation.
        _seed_objective(
            obj_repo,
            objective_id="obj_rem_a",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
        )
        archive_repo.save_completed_task(
            archive_id="arch_done_a",
            task_id="done_task_a",
            owner_agent_id=scope,
            owner_agent_name=LEAD_TYPE,
            team_id=TEAM,
            owner_canonical_user_id="usr_alice",
            status="completed",
            task_json=json.dumps({"problem": "old task"}),
        )
        review_store.enqueue_review_job(
            owner_team_id=TEAM,
            owner_named_agent_type=LEAD_TYPE,
            task_id="done_task_a",
            conversation_id="conv_rem_a",
            turn_index=1,
            source_payload={"canonical_user_id": "usr_alice", "conversation_id": "conv_rem_a"},
        )
        mem_repo.create_usermem(
            canonical_user_id="usr_alice",
            fact_text="Alice loves green tea.",
            capacity=100,
            tags=["tea"],
            writer=SYSTEM_MEMORY_WRITER,
        )
        conv_store.ensure_thread(
            conversation_id="conv_rem_a",
            team_id=TEAM,
            owner_agent_id=scope,
            owner_agent_name=LEAD_TYPE,
            requester_name="Alice",
            requester_id="usr_alice",
            root_task_id="root_conv_rem_a",
            owner_canonical_user_id="usr_alice",
        )

        # Gateway records hold + marks Alice REMOVED in people copy.
        dep_repo.record_hold(TEAM, "usr_alice", at=NOW, hold_until=NOW + timedelta(days=7))
        _set_person_standing(access_repo, person_id="usr_alice", standing=PersonStanding.REMOVED, roles=())

        async def _run() -> None:
            # 1. Remove via people.set_standing.
            f_rem = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "req_rem_alice", "person": env["alice_ref"], "expected_standing": "removed"},
                person_ref=env["admin_ref"],
            )
            r_rem = await ops.handle(f_rem)
            assert r_rem["outcome"] == "ok" and r_rem["state"] == "settled"
            assert r_rem["standing"] == "removed"
            assert r_rem["objectives_stopped"] == 1
            assert r_rem["objectives_deleted"] == 1
            assert r_rem["task_records_deleted"] == 1
            assert r_rem["memory_review_jobs_deleted"] == 1
            assert r_rem["held_record_count"] >= 2
            assert r_rem["problems"] == []

            # Folder moved atomically out of workspaces/ without copying (same inode, symlink preserved).
            held_dir = held_folder_path(layout, "usr_alice")
            assert not alice_dir.exists()
            assert (held_dir / "notes.md").is_file()
            assert (held_dir / "notes.md").stat().st_ino == orig_inode
            assert (held_dir / "planted_link").is_symlink()
            assert outside_file.read_text(encoding="utf-8") == "do not touch"

            # Deleted at once: objective & completed task gone; memory & conversation moved to held rows.
            assert obj_repo.get_objective("obj_rem_a", owner_agent_id=scope) is None
            assert mem_repo.list_usermem(canonical_user_id="usr_alice") == []
            assert conv_store.get_thread("conv_rem_a") is None
            assert dep_repo.held_row_count(TEAM, "usr_alice") >= 2

            # 2. Restore: gateway marks hold restored + sets standing back to ACTIVE, then calls people.set_standing.
            dep_repo.mark_restored(TEAM, "usr_alice", at=NOW + timedelta(days=2))
            _set_person_standing(
                access_repo,
                person_id="usr_alice",
                standing=PersonStanding.ACTIVE,
                roles=("member",),
                now=NOW + timedelta(days=2),
            )
            f_res = env["verify_cmd"](
                PEOPLE_SET_STANDING_KIND,
                {"request_id": "req_restore_alice", "person": env["alice_ref"], "expected_standing": "active"},
                person_ref=env["admin_ref"],
            )
            r_res = await ops.handle(f_res)
            assert r_res["outcome"] == "ok" and r_res["state"] == "settled"
            assert r_res["standing"] == "active"
            assert r_res["restored_record_count"] >= 2
            assert r_res["problems"] == []

            # Folder and DB rows are back!
            assert not held_dir.exists()
            assert (alice_dir / "notes.md").stat().st_ino == orig_inode
            assert (alice_dir / "planted_link").is_symlink()
            assert dep_repo.held_row_count(TEAM, "usr_alice") == 0
            assert len(mem_repo.list_usermem(canonical_user_id="usr_alice")) == 1
            assert conv_store.get_thread("conv_rem_a") is not None

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_single_owner_departure_sweep_per_person_lease_and_expired_purge(
    backend: str, tmp_path: Path
) -> None:
    """C05: team_services owns startup/upkeep sweeps, records read-only summary, purges expired holds, and enforces per-person DB lease."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        ops: PersonStandingOperations = env["ops"]
        access_repo: AccessRepository = env["access_repo"]
        dep_repo: PersonDepartureRepository = env["dep_repo"]
        mem_repo = env["mem_repo"]
        layout: InstanceLayout = env["layout"]

        family = ops.family()
        assert callable(family.prepare)
        assert callable(family.upkeep)

        # Seed Alice as removed with an expired hold and held workspace folder + memory.
        alice_dir = layout.person_dir("usr_alice")
        alice_dir.mkdir(parents=True, exist_ok=True)
        (alice_dir / "old.txt").write_text("expired", encoding="utf-8")
        mem_repo.create_usermem(
            canonical_user_id="usr_alice",
            fact_text="Expired fact",
            capacity=100,
            tags=["old"],
            writer=SYSTEM_MEMORY_WRITER,
        )
        dep_repo.record_hold(TEAM, "usr_alice", at=NOW - timedelta(days=10), hold_until=NOW - timedelta(days=1))
        _set_person_standing(access_repo, person_id="usr_alice", standing=PersonStanding.REMOVED, roles=())

        # Per-person DB lease serialization check: while lease is held, a second acquirer blocks/times out!
        lease = dep_repo.acquire_person_departure_lease(TEAM, "usr_alice", timeout_seconds=1.0, lease_seconds=30.0)
        try:
            with pytest.raises(PersonDepartureLockTimeout):
                dep_repo.acquire_person_departure_lease(TEAM, "usr_alice", timeout_seconds=0.06, lease_seconds=30.0)
        finally:
            dep_repo.release_person_departure_lease(lease)

        # Now run team_services single-owner sweep!
        sweep = asyncio.run(ops.run_departure_sweep(now=NOW))
        assert sweep.people == 2  # usr_alice (removed) + usr_disabled (disabled from _setup_env)
        assert sweep.purged == 1
        assert sweep.problems == []
        assert not alice_dir.exists()
        assert not held_folder_path(layout, "usr_alice").exists()
        assert dep_repo.held_row_count(TEAM, "usr_alice") == 0
        hold_after = dep_repo.hold_of(TEAM, "usr_alice")
        assert hold_after is not None and hold_after.purged_at is not None

        # Read-only lead helper reads the stored sweep summary without mutating anything!
        fake_lead = SimpleNamespace(
            team_id=TEAM,
            task_manager=SimpleNamespace(storage_settings=storage),
        )
        summary = asyncio.run(read_latest_departure_sweep_summary(fake_lead, when="maintenance"))
        assert "ended the work of 2 disabled or removed person(s)" in summary
        assert "deleted the held data of 1 person(s)" in summary


def test_openshell_mode_reports_missing_env_or_cli_loudly_and_launcher_wires_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C05: openshell mode reports missing env/CLI loudly instead of silently skipping, and launcher wires PROCESS_TEAM_SERVICES env."""

    with backend_storage("sqlite", tmp_path) as storage:
        # Case A: security_layer_mode="openshell" with missing SECURITY_LAYER_MODE & OPENSHELL_SANDBOX_NAME.
        env_a = _standing_env(
            storage,
            tmp_path / "case_a",
            security_layer_mode="openshell",
            env_override={},
            use_real_departure_service=False,
        )
        env_a["dep_repo"].record_hold(TEAM, "usr_alice", at=NOW, hold_until=NOW + timedelta(days=7))
        _set_person_standing(env_a["access_repo"], person_id="usr_alice", standing=PersonStanding.REMOVED, roles=())

        with caplog.at_level(logging.ERROR, logger="custom_agents.person_departure_runtime"):
            reply_a = asyncio.run(
                env_a["ops"].handle(
                    env_a["verify_cmd"](
                        PEOPLE_SET_STANDING_KIND,
                        {"request_id": "req_os_env_missing", "person": env_a["alice_ref"], "expected_standing": "removed"},
                        person_ref=env_a["admin_ref"],
                    )
                )
            )
        assert reply_a["outcome"] == "ok"
        assert reply_a["state"] == "settled_with_problems"
        assert reply_a["sandbox_deleted"] is False
        assert any("SECURITY_LAYER_MODE" in p and "OPENSHELL_SANDBOX_NAME" in p for p in reply_a["problems"])
        assert "event=person_departure_sandbox_env_missing" in caplog.text

        # Case B: OpenShell env present, but openshell CLI is missing from PATH.
        caplog.clear()
        monkeypatch.setattr("custom_agents.person_departure_runtime.shutil.which", lambda _cmd: None)
        env_b = _standing_env(
            storage,
            tmp_path / "case_b",
            security_layer_mode="openshell",
            env_override={"SECURITY_LAYER_MODE": "openshell", "OPENSHELL_SANDBOX_NAME": "ua-test"},
            use_real_departure_service=False,
        )
        env_b["dep_repo"].record_hold(TEAM, "usr_alice", at=NOW, hold_until=NOW + timedelta(days=7))
        _set_person_standing(env_b["access_repo"], person_id="usr_alice", standing=PersonStanding.REMOVED, roles=())
        with caplog.at_level(logging.ERROR, logger="custom_agents.person_departure_runtime"):
            reply_b = asyncio.run(
                env_b["ops"].handle(
                    env_b["verify_cmd"](
                        PEOPLE_SET_STANDING_KIND,
                        {"request_id": "req_os_cli_missing", "person": env_b["alice_ref"], "expected_standing": "removed"},
                        person_ref=env_b["admin_ref"],
                    )
                )
            )
        assert reply_b["outcome"] == "ok"
        assert reply_b["state"] == "settled_with_problems"
        assert reply_b["sandbox_deleted"] is False
        assert any("openshell command is not available" in p for p in reply_b["problems"])
        assert "event=person_departure_sandbox_cli_missing" in caplog.text

        # Case C: OpenShell env + CLI present -> calls delete_person_sandbox and succeeds!
        deleted_calls: list[tuple[str, str, str]] = []

        def _fake_delete_sandbox(cli: str, person_id: str, proc_env: Any) -> bool:
            deleted_calls.append((cli, person_id, str(proc_env.get("OPENSHELL_SANDBOX_NAME") or "")))
            return True

        monkeypatch.setattr("custom_agents.person_departure_runtime.shutil.which", lambda _cmd: "/usr/local/bin/openshell")
        monkeypatch.setattr("custom_tools.openshell_sandboxes.delete_person_sandbox", _fake_delete_sandbox)
        reply_c = asyncio.run(
            env_b["ops"].handle(
                env_b["verify_cmd"](
                    PEOPLE_SET_STANDING_KIND,
                    {"request_id": "req_os_ok", "person": env_b["alice_ref"], "expected_standing": "removed"},
                    person_ref=env_b["admin_ref"],
                )
            )
        )
        assert reply_c["outcome"] == "ok"
        assert reply_c["state"] == "settled"
        assert reply_c["sandbox_deleted"] is True
        assert deleted_calls == [("/usr/local/bin/openshell", "usr_alice", "ua-test")]

    # Case D: Launcher build_team_services_env wires SECURITY_LAYER_MODE + OpenShell env while stripping secrets!
    cfg = GatewayInstanceConfig(
        instance_name="os-team",
        instance_root=str(tmp_path / "launcher_inst"),
        security_layer={
            "mode": "openshell",
            "openshell": {
                "sandbox_name": "ua-os-team",
                "gateway_name": "gw-os-team",
                "gateway_endpoint": "https://127.0.0.1:8080",
            },
        },
    )
    ts_env = build_team_services_env(
        cfg,
        {
            "NATS_USER": "u",
            "NATS_PASSWORD": "p",
            "OPENAI_API_KEY": "sk-secret",
            "OPENSHELL_SSH_HANDSHAKE_SECRET": "ssh-secret",
            "OPENSHELL_BIN": "/opt/openshell/bin/openshell",
        },
    )
    assert ts_env["SECURITY_LAYER_MODE"] == "openshell"
    assert ts_env["OPENSHELL_SANDBOX_NAME"] == "ua-os-team"
    assert ts_env["OPENSHELL_GATEWAY"] == "gw-os-team"
    assert ts_env["OPENSHELL_GATEWAY_ENDPOINT"] == "https://127.0.0.1:8080"
    assert ts_env["OPENSHELL_BIN"] == "/opt/openshell/bin/openshell"
    assert "XDG_CONFIG_HOME" in ts_env
    assert "OPENAI_API_KEY" not in ts_env
    assert "OPENSHELL_SSH_HANDSHAKE_SECRET" not in ts_env


def test_team_operations_registers_people_set_standing_and_sweep_hooks(tmp_path: Path) -> None:
    """team_operations wires PersonStandingOperations with people.set_standing handler + prepare/upkeep sweeps."""

    cfg = GatewayInstanceConfig(instance_name="test-instance", instance_root=str(tmp_path))
    fake_host = SimpleNamespace(live=None, records=None, nc=None, refresh_trust=None)
    families = team_operations(cfg, lambda: NOW, host=fake_host)  # type: ignore[arg-type]
    registered = {kind for family in families for kind in family.handlers}
    assert PEOPLE_SET_STANDING_KIND in registered
    people_families = [f for f in families if PEOPLE_SET_STANDING_KIND in f.handlers]
    assert len(people_families) == 1
    assert callable(people_families[0].prepare)
    assert callable(people_families[0].upkeep)


@pytest.mark.parametrize("backend", BACKENDS)
def test_c23_forget_records_locks_one_objective_at_a_time_o1_connections(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C23: removing a person with many historical Objectives holds at most 1 objective_lifecycle_lock at a time (O(1) connections)."""

    import contextlib

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        obj_repo = env["obj_repo"]
        dep_repo = env["dep_repo"]
        ops: PersonStandingOperations = env["ops"]

        for idx in range(5):
            status = ObjectiveStatus.DELETED if idx < 3 else ObjectiveStatus.ACTIVE
            _seed_objective(
                obj_repo,
                objective_id=f"obj_c23_{idx}",
                owner_canonical_user_id="usr_alice",
                status=status,
            )

        dep_repo.record_hold(TEAM, "usr_alice", at=NOW, hold_until=NOW + timedelta(days=30))
        _set_person_standing(env["access_repo"], person_id="usr_alice", standing=PersonStanding.REMOVED)

        active_objectives: list[str] = []
        max_concurrent_distinct_objectives = 0
        locked_ids: list[str] = []
        orig_lock = obj_repo.objective_lifecycle_lock

        @contextlib.contextmanager
        def _counting_lock(team_id: str, objective_id: str):
            nonlocal max_concurrent_distinct_objectives
            active_objectives.append(objective_id)
            max_concurrent_distinct_objectives = max(
                max_concurrent_distinct_objectives,
                len(set(active_objectives)),
            )
            locked_ids.append(objective_id)
            try:
                with orig_lock(team_id, objective_id):
                    yield
            finally:
                active_objectives.remove(objective_id)

        monkeypatch.setattr(obj_repo, "objective_lifecycle_lock", _counting_lock)

        reply = asyncio.run(
            ops.handle(
                env["verify_cmd"](
                    PEOPLE_SET_STANDING_KIND,
                    {"request_id": "req_c23_o1", "person": env["alice_ref"], "expected_standing": "removed"},
                    person_ref=env["admin_ref"],
                )
            )
        )
        assert reply["outcome"] == "ok"
        assert reply["objectives_deleted"] == 5
        assert max_concurrent_distinct_objectives == 1
        assert len(locked_ids) >= 5
        assert dep_repo.list_objective_ids_for_person("usr_alice") == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_c24_lock_timeout_returns_unstored_retryable_runtime_error(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C24: PersonDepartureLockTimeout returns unstored runtime_error so retry succeeds once the lease clears."""

    from storage.person_departure_repository import PersonDepartureLockTimeout

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        dep_repo = env["dep_repo"]
        ops: PersonStandingOperations = env["ops"]
        _seed_objective(
            env["obj_repo"],
            objective_id="obj_c24",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
        )
        _set_person_standing(env["access_repo"], person_id="usr_alice", standing=PersonStanding.DISABLED)

        orig_acquire = dep_repo.acquire_person_departure_lease
        fail_once = {"first": True}

        def _timeout_first(*args: Any, **kwargs: Any) -> Any:
            if fail_once["first"]:
                fail_once["first"] = False
                raise PersonDepartureLockTimeout("simulated contention")
            return orig_acquire(*args, **kwargs)

        monkeypatch.setattr(dep_repo, "acquire_person_departure_lease", _timeout_first)

        req_body = {"request_id": "req_c24_retry", "person": env["alice_ref"], "expected_standing": "disabled"}
        reply_1 = asyncio.run(
            ops.handle(env["verify_cmd"](PEOPLE_SET_STANDING_KIND, req_body, person_ref=env["admin_ref"]))
        )
        assert reply_1["outcome"] == "runtime_error"

        # Retry with the IDENTICAL request_id after the lease clears: must actually run and settle (not replay cached no-op)!
        reply_2 = asyncio.run(
            ops.handle(env["verify_cmd"](PEOPLE_SET_STANDING_KIND, req_body, person_ref=env["admin_ref"]))
        )
        assert reply_2["outcome"] == "ok"
        assert reply_2["state"] == "settled"
        assert reply_2["objectives_stopped"] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_c25_sweep_isolates_per_person_exception_and_continues(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C25: an uncaught exception for one departed person does not abort remaining people, expired purges, or record_sweep."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        access_repo = env["access_repo"]
        dep_repo = env["dep_repo"]
        ops: PersonStandingOperations = env["ops"]

        # Seed two departed people: usr_alice (fails) and usr_zoe (succeeds), plus an expired hold to purge.
        _set_person_standing(access_repo, person_id="usr_alice", standing=PersonStanding.DISABLED)
        _set_person_standing(access_repo, person_id="usr_zoe", standing=PersonStanding.DISABLED)
        _seed_objective(
            env["obj_repo"],
            objective_id="obj_zoe_c25",
            owner_canonical_user_id="usr_zoe",
            status=ObjectiveStatus.ACTIVE,
        )

        dep_repo.record_hold(TEAM, "usr_expired_c25", at=NOW - timedelta(days=40), hold_until=NOW - timedelta(days=1))

        from custom_agents import person_departure_runtime as pdr

        orig_settle = pdr.settle_person_with_deps

        async def _boom_alice(deps: Any, person_id: str, **kwargs: Any) -> Any:
            if person_id == "usr_alice":
                raise RuntimeError("simulated DB lock failure for alice")
            return await orig_settle(deps, person_id, **kwargs)

        monkeypatch.setattr(pdr, "settle_person_with_deps", _boom_alice)

        sweep = asyncio.run(ops.run_departure_sweep(now=NOW))
        assert sweep.people >= 2
        assert sweep.purged == 1
        assert any("usr_alice" in p and "simulated DB lock failure" in p for p in sweep.problems)
        # usr_zoe was STILL settled and record_sweep recorded the run!
        zoe_obj = env["obj_repo"].get_objective("obj_zoe_c25", owner_agent_id=f"manager_scope:{TEAM}:{LEAD_TYPE}")
        assert zoe_obj is not None and zoe_obj.status == ObjectiveStatus.PAUSED
        latest = dep_repo.latest_sweep(TEAM)
        assert latest is not None and latest.people_count == sweep.people and latest.purged_count == 1


def test_c28_prepare_skips_immediate_iteration_0_upkeep_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """C28: running _prepare_departure_sweep skips the immediate back-to-back iteration-0 upkeep sweep, then runs on iteration 1."""

    with backend_storage("sqlite", tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        ops: PersonStandingOperations = env["ops"]
        calls: list[int] = []
        orig_run = ops.run_departure_sweep

        async def _counting_sweep(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return await orig_run(*args, **kwargs)

        monkeypatch.setattr(ops, "run_departure_sweep", _counting_sweep)

        async def _exercise() -> None:
            await ops._prepare_departure_sweep()
            await ops._upkeep_departure_sweep()  # iteration 0 -> skipped
            await ops._upkeep_departure_sweep()  # iteration 1 -> runs

        asyncio.run(_exercise())
        assert len(calls) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_f3_delete_objective_records_checks_owner_before_touching_dependents(backend: str, tmp_path: Path) -> None:
    """F3 / SEC-2: delete_objective_records checks owner_canonical_user_id on objectives FIRST and preserves other owner's plans/policies."""

    from ua_kernel.durable_owner_scope import manager_durable_scope_id
    from custom_messages.enums import ObjectiveWorkPolicyStatus, PlanStatus
    from custom_messages.records.objectives import ObjectiveWorkBudget, ObjectiveWorkPolicy
    from custom_messages.records.plans import PlanRecord

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        dep_repo: PersonDepartureRepository = env["dep_repo"]
        obj_repo = env["obj_repo"]
        plan_repo = env["plan_repo"]
        work_repo = env["work_repo"]
        scope = manager_durable_scope_id(team_id=TEAM, named_agent_type="TeamArchitect")
        assert scope is not None

        _seed_objective(obj_repo, objective_id="obj_bob_owned", owner_canonical_user_id="usr_bob")
        plan_repo.save_plan(
            PlanRecord(
                plan_id="plan_bob_1",
                objective_id="obj_bob_owned",
                owner_agent_id=scope,
                team_id=TEAM,
                plan_summary="Bob's plan",
                status=PlanStatus.ACTIVE,
            )
        )
        work_repo.save_policy(
            ObjectiveWorkPolicy(
                objective_id="obj_bob_owned",
                owner_agent_id=scope,
                owner_canonical_user_id="usr_bob",
                status=ObjectiveWorkPolicyStatus.ACTIVE,
                profile_name="standard",
                cadence_cron="0 9 * * *",
                budget=ObjectiveWorkBudget(
                    active_seconds=300,
                    checkpoint_reserve_seconds=30,
                    turns=5,
                    total_tokens=10000,
                    tool_calls=20,
                ),
                accepted_by_task_id="task_bob_accept",
                acceptance_summary="Accepted by Bob",
            )
        )

        # Calling delete_objective_records with departing usr_alice MUST return {} and preserve Bob's Objective, plan, and policy!
        deleted = dep_repo.delete_objective_records("obj_bob_owned", owner_canonical_user_id="usr_alice")
        assert deleted == {}
        assert obj_repo.get_objective("obj_bob_owned", owner_agent_id=scope) is not None
        assert plan_repo.get_plan("plan_bob_1", owner_agent_id=scope) is not None
        assert work_repo.get_policy("obj_bob_owned", owner_agent_id=scope) is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_f4_stale_purged_hold_row_never_destroys_new_data_on_second_removal(backend: str, tmp_path: Path) -> None:
    """F4 / CON-1: stale purged_at row predating a second removal is cleared on re-add and guarded in _hold_records_with_deps."""

    with backend_storage(backend, tmp_path) as storage:
        env = _standing_env(storage, tmp_path)
        dep_repo: PersonDepartureRepository = env["dep_repo"]
        mem_repo = env["mem_repo"]
        ops: PersonStandingOperations = env["ops"]

        # Simulate prior removal + expired purge at NOW - 10 days.
        dep_repo.record_hold(TEAM, "usr_alice", at=NOW - timedelta(days=40), hold_until=NOW - timedelta(days=10))
        dep_repo.mark_purged(TEAM, "usr_alice", at=NOW - timedelta(days=10))

        # Alice is re-added, accumulates fresh memory, and is removed AGAIN (standing changed_at_utc = NOW > purged_at),
        # BEFORE gateway writes a fresh hold row (racing sweep!).
        mem_repo.create_usermem(
            canonical_user_id="usr_alice",
            fact_text="Fresh memory after re-add",
            capacity=100,
            tags=["new"],
            writer=SYSTEM_MEMORY_WRITER,
        )
        _set_person_standing(env["access_repo"], person_id="usr_alice", standing=PersonStanding.REMOVED, roles=())

        reply = asyncio.run(
            ops.handle(
                env["verify_cmd"](
                    PEOPLE_SET_STANDING_KIND,
                    {"request_id": "req_f4_stale", "person": env["alice_ref"], "expected_standing": "removed"},
                    person_ref=env["admin_ref"],
                )
            )
        )
        assert reply["outcome"] == "ok"
        assert reply["state"] == "settled_with_problems"
        # Fresh memory MUST NOT be destroyed by the stale purged_at row!
        facts = mem_repo.list_usermem(canonical_user_id="usr_alice")
        assert any(f.fact_text == "Fresh memory after re-add" for f in facts)
        assert dep_repo.held_row_count(TEAM, "usr_alice") == 0

        # Also verify clear_purged_hold clears the stale row cleanly.
        assert dep_repo.clear_purged_hold(TEAM, "usr_alice") is True
        assert dep_repo.hold_of(TEAM, "usr_alice") is None


def test_f7_person_departure_lock_expired_takeover_and_reentrancy(tmp_path: Path) -> None:
    """F7 / CON-4 / ARC-5 / TST-7: expired SQLite lease takeover, re-entrant person_departure_lock, and lease renewal."""

    import time

    with backend_storage("sqlite", tmp_path) as storage:
        dep_repo = PersonDepartureRepository(storage)
        lock_key = f"{TEAM}::usr_expired"
        with dep_repo._connect() as conn:
            conn.begin_write()
            conn.execute(
                "INSERT INTO person_departure_locks (lock_key, owner_token, acquired_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (lock_key, "crashed_owner", time.time() - 120.0, time.time() - 10.0),
            )
            conn.commit()

        # Expired lease is immediately taken over; nested person_departure_lock on same thread does not deadlock!
        with dep_repo.person_departure_lock(TEAM, "usr_expired", timeout_seconds=0.5, lease_seconds=5.0) as outer:
            assert dep_repo.is_person_departure_lease_held(outer) is True
            assert dep_repo.renew_person_departure_lease(outer, lease_seconds=30.0) is True
            with dep_repo.person_departure_lock(TEAM, "usr_expired", timeout_seconds=0.1, lease_seconds=5.0) as inner:
                assert inner.owner_token == outer.owner_token
        assert dep_repo.is_person_departure_lease_held(outer) is False


def test_f11_openshell_sandbox_deletion_strips_team_services_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F11 / SEC-3: _delete_sandbox_with_deps strips NATS_USER, NATS_PASSWORD, POSTGRES_DSN, and *_FILE before openshell CLI."""

    captured_env: list[dict[str, str]] = []

    def _capture_delete(cli: str, person_id: str, proc_env: Any) -> bool:
        captured_env.append(dict(proc_env))
        return True

    monkeypatch.setattr("custom_agents.person_departure_runtime.shutil.which", lambda _cmd: "/usr/local/bin/openshell")
    monkeypatch.setattr("custom_tools.openshell_sandboxes.delete_person_sandbox", _capture_delete)

    with backend_storage("sqlite", tmp_path) as storage:
        env = _standing_env(
            storage,
            tmp_path / "f11_inst",
            security_layer_mode="openshell",
            env_override={
                "SECURITY_LAYER_MODE": "openshell",
                "OPENSHELL_SANDBOX_NAME": "ua-f11",
                "NATS_USER": "team_services",
                "NATS_PASSWORD": "super-secret-nats-password",
                "NATS_PASSWORD_FILE": "/run/secrets/nats_pw",
                "POSTGRES_DSN": "postgresql://postgres:secret@127.0.0.1/ua",
                "POSTGRES_DSN_FILE": "/run/secrets/pg_dsn",
            },
            use_real_departure_service=False,
        )
        env["dep_repo"].record_hold(TEAM, "usr_alice", at=NOW, hold_until=NOW + timedelta(days=7))
        _set_person_standing(env["access_repo"], person_id="usr_alice", standing=PersonStanding.REMOVED, roles=())

        reply = asyncio.run(
            env["ops"].handle(
                env["verify_cmd"](
                    PEOPLE_SET_STANDING_KIND,
                    {"request_id": "req_f11_sec3", "person": env["alice_ref"], "expected_standing": "removed"},
                    person_ref=env["admin_ref"],
                )
            )
        )
        assert reply["outcome"] == "ok" and reply["sandbox_deleted"] is True
        assert len(captured_env) == 1
        passed = captured_env[0]
        assert passed.get("OPENSHELL_SANDBOX_NAME") == "ua-f11"
        for secret_key in ("NATS_USER", "NATS_PASSWORD", "NATS_PASSWORD_FILE", "POSTGRES_DSN", "POSTGRES_DSN_FILE"):
            assert secret_key not in passed, f"{secret_key} leaked into openshell CLI env!"


def test_c38_lease_renewal_transient_sqlite_error_retries_and_does_not_fail_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C38: a transient SQLite error during lease renewal logs a warning, retries on the next tick,
    and does not crash settle_person_with_deps or escape its finally cleanup."""

    import sqlite3

    from access_control.people_directory import PeopleDirectory
    from custom_agents import person_departure_runtime as pdr

    with backend_storage("sqlite", tmp_path) as storage:
        access = AccessRepository(storage)
        _set_person_standing(access, person_id="usr_c38", standing=PersonStanding.DISABLED, roles=())
        people_dir = PeopleDirectory(access, TEAM)
        dep_repo = PersonDepartureRepository(storage)
        schedules = ScheduleStore(storage_settings=storage)
        heartbeats = HeartbeatStore(db_path=str(storage.sqlite_path), storage_settings=storage)

        real_sleep = asyncio.sleep

        async def _fast_sleep(_seconds: float) -> None:
            await real_sleep(0)

        monkeypatch.setattr("custom_agents.person_departure_runtime.asyncio.sleep", _fast_sleep)

        real_renew = dep_repo.renew_person_departure_lease
        renew_attempts = 0
        retried_event = asyncio.Event()

        def _flaky_renew(lease: Any, *, lease_seconds: float = 60.0) -> bool:
            nonlocal renew_attempts
            renew_attempts += 1
            if renew_attempts == 1:
                raise sqlite3.OperationalError("database is locked")
            ok = real_renew(lease, lease_seconds=lease_seconds)
            retried_event.set()
            return ok

        monkeypatch.setattr(dep_repo, "renew_person_departure_lease", _flaky_renew)

        async def _stop_tasks(_person_id: str, _reason: str, _command_id: str) -> tuple[int, list[str]]:
            await asyncio.wait_for(retried_event.wait(), timeout=2.0)
            return (0, [])

        async def _stop_objectives(_person_id: str, _reason: str, _command_id: str) -> tuple[int, list[str]]:
            return (0, [])

        async def _delete_team_data(_person_id: str, _command_id: Optional[str]) -> list[str]:
            return []

        deps = pdr.DepartureDependencies(
            team_id=TEAM,
            actor_principal_id="team_services",
            people=people_dir,
            departures=dep_repo,
            schedule_store=schedules,
            heartbeat_store=heartbeats,
            layout=None,
            security_layer_mode="broker",
            stop_person_tasks=_stop_tasks,
            stop_person_objectives=_stop_objectives,
            delete_person_team_data=_delete_team_data,
            send_notice_once=lambda *_args, **_kwargs: None,
        )

        with caplog.at_level(logging.WARNING, logger="custom_agents.person_departure_runtime"):
            outcome = asyncio.run(pdr.settle_person_with_deps(deps, "usr_c38", command_id="cmd_c38"))

        assert outcome.standing is PersonStanding.DISABLED
        assert outcome.problems == []
        assert renew_attempts >= 2
        assert any("event=person_departure_lease_renew_error" in rec.message for rec in caplog.records)
        # Lease was released cleanly in finally.
        with dep_repo.person_departure_lock(TEAM, "usr_c38", timeout_seconds=0.1, lease_seconds=5.0) as fresh:
            assert dep_repo.is_person_departure_lease_held(fresh) is True


def test_people_set_standing_saved_ask_pages_disable_remove_retry_and_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Lead intervention 0017: disable keeps saved Ask pages; removal permanently deletes them (revisions + notes), keeps other personal pages held, retry is a no-op, restore does not bring saved Ask pages back, and transient failure never holds saved Ask pages."""

    import sqlite3

    from assistant_gateway.application.person_lifecycle import _work_lines
    from custom_messages.contracts.control_v1 import PersonWorkOutcomeV1
    from custom_messages.records.knowledge import KnowledgeActor
    from knowledge_base.service import DraftInput, KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from storage.knowledge_repository import create_knowledge_repository
    from ua_kernel.knowledge.vocabulary import ActorKind
    from visual_language.ask_conversation import (
        ASK_CONVERSATION_TAG,
        AskConversationMeta,
        render_ask_conversation_front_matter,
    )

    with backend_storage("sqlite", tmp_path) as storage:
        env = _standing_env(storage, tmp_path / "inst_saved_ask")
        ops: PersonStandingOperations = env["ops"]
        dep_repo: PersonDepartureRepository = env["dep_repo"]
        access_repo: AccessRepository = env["access_repo"]
        now: datetime = env["clock"]()
        alice_id = "usr_alice"
        bob_id = "usr_bob"

        repo = create_knowledge_repository(storage)
        svc = KnowledgeService(repo, settings=KnowledgeSettings(enabled=True))

        def _actor(pid: str) -> KnowledgeActor:
            return KnowledgeActor(
                team_id=TEAM,
                kind=ActorKind.PERSON,
                actor_id=pid,
                display_name=pid,
                work_person_id=pid,
            )

        def _seed_ask(pid: str, slug: str, thread_id: str, title: str, token: str, *, archive: bool = False) -> Any:
            meta = AskConversationMeta(
                thread_id=thread_id,
                conversation_id=f"conv_{thread_id}",
                started_at="2026-12-17T21:00:00Z",
                ended_at="2026-12-17T21:05:00Z",
                message_count=2,
                thread_name="Ask · Knowledge",
            )
            body = render_ask_conversation_front_matter(meta) + f"## You · 2026-12-17 21:00 UTC\n\n{token}\n"
            saved = svc.save_ask_conversation(
                _actor(pid),
                slug,
                DraftInput(title=title, tags=[ASK_CONVERSATION_TAG], body=body),
            ).page
            assert saved is not None
            if archive:
                svc.archive(_actor(pid), saved.reference(), base_revision=saved.revision, reason="test archive")
            return saved

        # Seed ordinary personal page + active & archived saved Ask pages for Alice, plus saved Ask for Bob.
        ordinary = svc.write(
            _actor(alice_id),
            "personal/my-handbook",
            DraftInput(title="My handbook", body="Personal notes about alpineorchard."),
        ).page
        assert ordinary is not None
        ask_active = _seed_ask(
            alice_id,
            "ask-20261217-2100-active-a1b2c3",
            "a1b2c3d4e5f6",
            "Alice active Ask",
            "memberaskactive",
        )
        ask_archived = _seed_ask(
            alice_id,
            "ask-20261217-2105-archived-b2c3d4",
            "b2c3d4e5f607",
            "Alice archived Ask",
            "memberaskarchived",
            archive=True,
        )
        other_ask = _seed_ask(
            bob_id,
            "ask-20261217-2110-other-c3d4e5",
            "c3d4e5f60708",
            "Bob Ask",
            "otherasktoken",
        )

        # Seed a note row on ask_active to verify notes are permanently deleted.
        with sqlite3.connect(storage.sqlite_path) as conn:
            conn.execute(
                """
                INSERT INTO knowledge_notes (
                    note_id, page_id, team_id, space, owner_person_id, body, status,
                    actor_kind, actor_id, actor_agent_type, actor_display_name,
                    work_person_id, task_id, work_id, contribution_id, created_at_utc
                ) VALUES (?, ?, ?, 'personal', ?, 'saved ask note', 'open',
                          'person', ?, '', 'Alice', ?, '', '', '', '2026-12-17T21:05:00Z')
                """,
                ("note_member_ask_1", ask_active.page_id, TEAM, alice_id, alice_id, alice_id),
            )
            conn.commit()

        alice_ref = env["alice_ref"]
        admin_ref = env["admin_ref"]

        # 1. Disable keeps saved Ask pages untouched (matching chat transcripts).
        _set_person_standing(access_repo, person_id=alice_id, standing=PersonStanding.DISABLED, now=now + timedelta(seconds=1))
        disable_frame = env["verify_cmd"](
            PEOPLE_SET_STANDING_KIND,
            {"request_id": "req_disable_saved_ask", "person": alice_ref, "expected_standing": "disabled"},
            person_ref=admin_ref,
        )
        disable_reply = asyncio.run(ops.handle(disable_frame))
        assert disable_reply["outcome"] == "ok"
        assert disable_reply["saved_ask_pages_deleted"] == 0
        assert repo.get_page_by_id(ask_active.page_id) is not None
        assert repo.get_page_by_id(ask_archived.page_id) is not None

        # 2. Transient failure during removal must NOT move saved Ask pages into person_held_rows.
        _set_person_standing(access_repo, person_id=alice_id, standing=PersonStanding.REMOVED, now=now + timedelta(seconds=2))
        dep_repo.record_hold(TEAM, alice_id, at=now + timedelta(seconds=2), hold_until=now + timedelta(days=7))

        orig_delete = KnowledgeService.permanently_delete_saved_ask_pages
        fail_once = {"fail": True}

        def _flaky_delete(self: KnowledgeService, **kwargs: Any) -> Any:
            if fail_once["fail"]:
                fail_once["fail"] = False
                raise RuntimeError("transient knowledge db error")
            return orig_delete(self, **kwargs)

        monkeypatch.setattr(KnowledgeService, "permanently_delete_saved_ask_pages", _flaky_delete)

        flaky_frame = env["verify_cmd"](
            PEOPLE_SET_STANDING_KIND,
            {"request_id": "req_remove_saved_ask_flaky", "person": alice_ref, "expected_standing": "removed"},
            person_ref=admin_ref,
        )
        flaky_reply = asyncio.run(ops.handle(flaky_frame))
        assert flaky_reply["outcome"] == "ok"
        assert flaky_reply["state"] == "settled_with_problems"
        assert any("saved Ask conversation pages" in p for p in flaky_reply["problems"])
        with sqlite3.connect(storage.sqlite_path) as conn:
            held_ask = conn.execute(
                "SELECT COUNT(*) FROM person_held_rows WHERE team_id=? AND person_id=? AND row_json LIKE ?",
                (TEAM, alice_id, "%memberask%"),
            ).fetchone()[0]
        assert held_ask == 0

        # 3. Retry removal succeeds: permanently deletes both saved Ask pages, revisions & notes,
        # holds ordinary personal page, leaves Bob's saved Ask page untouched.
        remove_frame = env["verify_cmd"](
            PEOPLE_SET_STANDING_KIND,
            {"request_id": "req_remove_saved_ask_ok", "person": alice_ref, "expected_standing": "removed"},
            person_ref=admin_ref,
        )
        remove_reply = asyncio.run(ops.handle(remove_frame))
        assert remove_reply["outcome"] == "ok"
        assert remove_reply["state"] == "settled"
        assert remove_reply["saved_ask_pages_deleted"] == 2

        work_text = "\n".join(
            _work_lines(
                PersonWorkOutcomeV1(
                    standing=PersonStanding.REMOVED,
                    saved_ask_pages_deleted=remove_reply["saved_ask_pages_deleted"],
                    held_record_count=remove_reply["held_record_count"],
                ),
                removed=True,
                withdrawn=0,
            )
        )
        assert "2 saved Ask conversation page(s)" in work_text

        with sqlite3.connect(storage.sqlite_path) as conn:
            for deleted_page in (ask_active, ask_archived):
                assert conn.execute("SELECT COUNT(*) FROM knowledge_pages WHERE page_id=?", (deleted_page.page_id,)).fetchone()[0] == 0
                assert conn.execute("SELECT COUNT(*) FROM knowledge_revisions WHERE page_id=?", (deleted_page.page_id,)).fetchone()[0] == 0
                assert conn.execute("SELECT COUNT(*) FROM knowledge_notes WHERE page_id=?", (deleted_page.page_id,)).fetchone()[0] == 0
            assert conn.execute(
                "SELECT COUNT(*) FROM person_held_rows WHERE team_id=? AND person_id=? AND row_json LIKE ?",
                (TEAM, alice_id, "%memberask%"),
            ).fetchone()[0] == 0
        # Bob's saved Ask page stays intact.
        assert repo.get_page_by_id(other_ask.page_id) is not None

        # 4. Repeating removal sweep is a no-op.
        retry_frame = env["verify_cmd"](
            PEOPLE_SET_STANDING_KIND,
            {"request_id": "req_remove_saved_ask_repeat", "person": alice_ref, "expected_standing": "removed"},
            person_ref=admin_ref,
        )
        retry_reply = asyncio.run(ops.handle(retry_frame))
        assert retry_reply["outcome"] == "ok"
        assert retry_reply["saved_ask_pages_deleted"] == 0
        assert retry_reply["problems"] == []

        # 5. Restoring the person brings back their ordinary personal page, NEVER their saved Ask pages.
        dep_repo.mark_restored(TEAM, alice_id, at=now + timedelta(seconds=10))
        _set_person_standing(access_repo, person_id=alice_id, standing=PersonStanding.ACTIVE, now=now + timedelta(seconds=10))
        restore_frame = env["verify_cmd"](
            PEOPLE_SET_STANDING_KIND,
            {"request_id": "req_restore_saved_ask", "person": alice_ref, "expected_standing": "active"},
            person_ref=admin_ref,
        )
        restore_reply = asyncio.run(ops.handle(restore_frame))
        assert restore_reply["outcome"] == "ok"
        assert restore_reply["restored_record_count"] > 0
        assert [h.page.reference() for h in svc.search(_actor(alice_id), query="alpineorchard")] == ["personal/my-handbook"]
        assert svc.search(_actor(alice_id), query="memberaskactive") == []
        assert svc.search(_actor(alice_id), query="memberaskarchived") == []
        assert svc.list_person_saved_ask_pages(team_id=TEAM, owner_person_id=alice_id) == []
