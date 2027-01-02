"""Unit and SQLite/PostgreSQL tests for Step 8 Checkpoint 3: ``objectives.*`` on ``team_services`` (A4, C04).

Covers:
- ``objectives.list`` scoping, filtering, pagination, ``seen_version`` vs ``objective_version``,
  ``lead_host`` ``root_task`` token support, and ``details_file`` blob overflow via ``UA1_BLOBS``.
- ``objectives.pause``, ``.resume``, ``.stop``, ``.abandon``, ``.delete``: whole-record
  ``seen_version`` enforcement (``changed_since_read``), cross-person refusal, ``action_unavailable``,
  ``AUTHENTICATED_GATEWAY_USER`` schedule permits, heartbeat & work-policy toggling, ``TeamTaskStopper``
  active task withdrawal + signed ``task.stop`` delivery, incomplete deletion tracking & retry, and
  ``CommandOnce`` idempotency.
- Older-lead-scope adoption (``adopt_live_custody=True`` into ``manager_durable_scope_id``).
- Cross-process serialization (C04): concurrent lead writes vs ``team_services`` pause serialize
  via ``ObjectiveRepository.objective_lifecycle_lock`` without split status/policy/link state, and
  the lead scheduler reads Objective status/policy directly from the shared database.
- ``team_services.process.team_operations`` registration of all 6 ``objectives.*`` operations.
"""

from __future__ import annotations

import asyncio
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from ua_kernel.durable_owner_scope import manager_durable_scope_id
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.objective_lifecycle import (
    LinkSwitchResult,
    ObjectiveStatusChange,
    apply_objective_lifecycle,
)
from custom_agents.scheduled_runtime import _objective_work_schedule_is_inactive
from custom_agents.schedule_store import ScheduleStore
from custom_messages.contracts.common_v1 import contract_sha256
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    MessageMetaType,
    ObjectiveCriterionStatus,
    ObjectiveHorizon,
    ObjectivePriority,
    ObjectiveStatus,
    ObjectiveWorkPolicyStatus,
    PlanStatus,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.records.objectives import (
    ObjectiveHeartbeatLink,
    ObjectiveRecord,
    ObjectiveScheduleLink,
    ObjectiveSuccessCriterion,
    ObjectiveWorkBudget,
    ObjectiveWorkPolicy,
    objective_version as compute_objective_version,
)
from custom_messages.records.plans import PlanRecord, PlanStepRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
from storage.config import StorageSettings
from storage.durable_owner_scope_repository import create_durable_owner_scope_repository
from storage.objective_repository import create_objective_repository
from storage.objective_work_repository import create_objective_work_repository
from storage.plan_repository import create_plan_repository
from storage.team_custody_fsm import STATE_WITHDRAWN
from storage.team_custody_repository import TeamCustodyRepository
from team_services.objectives import OBJECTIVE_KINDS, ObjectiveOperations, _TeamObjectiveManager
from team_services.process import team_operations
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage
from tests.test_protocol1_durable_receiver import TEAM, _FakeClock
from tests.test_step8_tasks_inventory_cancel import (
    _list_outbox_stops,
    _seed_task,
    _setup_env,
)
from tests.test_step8_tasks_progress_probe_steer import _InMemoryBlobStore

NOW = datetime(2026, 12, 3, 12, 0, tzinfo=timezone.utc)
LEAD_TYPE = "TeamArchitect"


def _durable_scope() -> str:
    scope = manager_durable_scope_id(team_id=TEAM, named_agent_type=LEAD_TYPE, fallback_agent_id=None)
    assert scope is not None
    return scope


def _objective_env(storage: StorageSettings, tmp_path: Path) -> dict[str, Any]:
    base = _setup_env(storage, tmp_path)
    obj_repo = create_objective_repository(storage_settings=storage)
    work_repo = create_objective_work_repository(storage)
    scope_repo = create_durable_owner_scope_repository(storage_settings=storage)
    plan_repo = base["plan_repo"]
    heartbeat_store = HeartbeatStore(db_path=storage.sqlite_path or "", storage_settings=storage)
    blobs = _InMemoryBlobStore()
    ops = ObjectiveOperations(
        team_id=TEAM,
        lead_agent_type=LEAD_TYPE,
        objective_repository=obj_repo,
        durable_owner_scope_repository=scope_repo,
        plan_repository=plan_repo,
        objective_work_repository=work_repo,
        custody_repository=base["custody_repo"],
        stopper=base["stopper"],
        people=base["people"],
        schedule_store=base["schedule_store"],
        heartbeat_store=heartbeat_store,
        blobs=blobs,
        clock=lambda: base["clock"].now,
    )
    return {
        **base,
        "obj_repo": obj_repo,
        "work_repo": work_repo,
        "scope_repo": scope_repo,
        "heartbeat_store": heartbeat_store,
        "blobs": blobs,
        "obj_ops": ops,
    }


def _seed_objective(
    obj_repo: Any,
    *,
    objective_id: str,
    owner_canonical_user_id: Optional[str],
    title: str = "Ship Q4 release",
    status: ObjectiveStatus = ObjectiveStatus.ACTIVE,
    horizon: ObjectiveHorizon = ObjectiveHorizon.LONG_HORIZON,
    priority: ObjectivePriority = ObjectivePriority.HIGH,
    owner_agent_id: Optional[str] = None,
    desired_outcome: str = "Complete all launch gates.",
    current_plan_id: Optional[str] = None,
    schedule_links: Optional[list[ObjectiveScheduleLink]] = None,
    heartbeat_links: Optional[list[ObjectiveHeartbeatLink]] = None,
    success_criteria: Optional[list[ObjectiveSuccessCriterion]] = None,
    promoted_from_task_id: Optional[str] = None,
    related_task_ids: Optional[list[str]] = None,
    recovery_task_ids: Optional[list[str]] = None,
    updated_at: Optional[datetime] = None,
) -> ObjectiveRecord:
    ts = (updated_at or NOW).isoformat()
    record = ObjectiveRecord(
        objective_id=objective_id,
        owner_agent_id=owner_agent_id or _durable_scope(),
        owner_agent_name=LEAD_TYPE,
        team_id=TEAM,
        owner_named_agent_type=LEAD_TYPE,
        owner_canonical_user_id=owner_canonical_user_id,
        title=title,
        why="Deliver requested outcome reliably.",
        desired_outcome=desired_outcome,
        status=status,
        horizon=horizon,
        priority=priority,
        current_plan_id=current_plan_id,
        promoted_from_task_id=promoted_from_task_id,
        related_task_ids=list(related_task_ids or ()),
        recovery_task_ids=list(recovery_task_ids or ()),
        schedule_links=list(schedule_links or ()),
        heartbeat_links=list(heartbeat_links or ()),
        success_criteria=list(success_criteria or ()),
        created_at=ts,
        updated_at=ts,
    )
    obj_repo.insert_objective(record)
    return record


def _seed_policy(
    work_repo: Any,
    *,
    objective_id: str,
    owner_canonical_user_id: str,
    owner_agent_id: Optional[str] = None,
    status: ObjectiveWorkPolicyStatus = ObjectiveWorkPolicyStatus.ACTIVE,
    schedule_id: Optional[str] = None,
) -> ObjectiveWorkPolicy:
    policy = ObjectiveWorkPolicy(
        policy_id=f"pol_{objective_id}",
        objective_id=objective_id,
        owner_agent_id=owner_agent_id or _durable_scope(),
        profile_name="standard",
        owner_canonical_user_id=owner_canonical_user_id,
        status=status,
        cadence_cron="0 9 * * *",
        budget=ObjectiveWorkBudget(
            active_seconds=300,
            checkpoint_reserve_seconds=30,
            turns=10,
            checkpoint_reserve_turns=1,
            total_tokens=100000,
            checkpoint_reserve_tokens=5000,
            tool_calls=50,
            checkpoint_reserve_tool_calls=5,
        ),
        accepted_by_task_id="task_accept_1",
        acceptance_summary="User accepted bounded execution.",
        schedule_id=schedule_id,
    )
    work_repo.save_policy(policy)
    return policy


def _seed_objective_schedule(
    store: ScheduleStore,
    *,
    schedule_id: str,
    owner_id: str,
    objective_id: str,
    enabled: bool = True,
    system_kind: Optional[SystemScheduleKind] = None,
) -> ScheduledMessage:
    task = Task(
        task_id=f"tpl_{schedule_id}",
        task_type=MessageMetaType.REQUEST,
        problem_statement=f"Run objective schedule {schedule_id}",
    )
    meta = MessageMeta(
        conversation_id=f"conv_{schedule_id}",
        objective_id=objective_id,
        gateway_context=GatewayContext(
            channel="web",
            canonical_user_id=owner_id,
            session_key=f"web:{owner_id}",
            team_id=TEAM,
        ),
    )
    sched = ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=f"Schedule {schedule_id}",
        owner_canonical_user_id=owner_id,
        claim_team_id=TEAM,
        target_routing_key=LEAD_TYPE,
        payload=task,
        payload_meta=meta,
        schedule_type="interval",
        interval_seconds=3600,
        next_fire_at=format_timestamp(NOW + timedelta(hours=1)),
        enabled=enabled,
        objective_id=objective_id,
        management_class=(
            ScheduleManagementClass.SYSTEM if system_kind is not None else ScheduleManagementClass.USER
        ),
        system_schedule_kind=system_kind,
    )
    store.add(sched)
    return sched


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_list_scoping_filtering_pagination_and_details_file_overflow(
    backend: str, tmp_path: Path
) -> None:
    """A4: objectives.list scopes by person, paginates, supports lead_host root_task, and overflows to UA1_BLOBS."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        plan_repo = env["plan_repo"]
        work_repo = env["work_repo"]
        blobs: _InMemoryBlobStore = env["blobs"]
        scope = _durable_scope()

        # Alice objective 1: active with plan subgoals, criteria, links, and active policy.
        plan_repo.save_plan(
            PlanRecord(
                plan_id="plan_obj_1",
                root_task_id="root_obj_1",
                owner_agent_id=scope,
                team_id=TEAM,
                plan_summary="Execute launch checklist",
                status=PlanStatus.ACTIVE,
                plan_steps=[
                    PlanStepRecord(
                        step_id="step_1",
                        title="Verify staging",
                        objective="Verify staging deployment passes smoke tests.",
                        status=ExecutionPlanItemStatus.IN_PROGRESS,
                        status_detail="Running smoke checks",
                    )
                ],
            )
        )
        obj_1 = _seed_objective(
            obj_repo,
            objective_id="obj_a1",
            owner_canonical_user_id="usr_alice",
            title="Launch v1",
            status=ObjectiveStatus.ACTIVE,
            horizon=ObjectiveHorizon.LONG_HORIZON,
            current_plan_id="plan_obj_1",
            schedule_links=[ObjectiveScheduleLink(schedule_id="sched_o1", managed_by_objective=True)],
            heartbeat_links=[ObjectiveHeartbeatLink(heartbeat_item_id="hb_o1", managed_by_objective=True)],
            success_criteria=[
                ObjectiveSuccessCriterion(
                    criterion_id="crit_1",
                    description="Zero P0 defects",
                    status=ObjectiveCriterionStatus.OPEN,
                    updated_at=NOW.isoformat(),
                )
            ],
            updated_at=NOW + timedelta(seconds=10),
        )
        _seed_policy(work_repo, objective_id="obj_a1", owner_canonical_user_id="usr_alice")

        # Alice objective 2: oversized desired_outcome -> overflows to details_file in UA1_BLOBS.
        huge_outcome = "Detailed launch specification. " + ("X" * (INLINE_TEXT_MAX_CHARS + 500))
        _seed_objective(
            obj_repo,
            objective_id="obj_a2_big",
            owner_canonical_user_id="usr_alice",
            title="Huge objective",
            status=ObjectiveStatus.PAUSED,
            horizon=ObjectiveHorizon.RECURRING,
            desired_outcome=huge_outcome,
            schedule_links=[ObjectiveScheduleLink(schedule_id="sched_big", managed_by_objective=True)],
            updated_at=NOW + timedelta(seconds=20),
        )

        # Alice objective 3: closed (abandoned).
        _seed_objective(
            obj_repo,
            objective_id="obj_a3_closed",
            owner_canonical_user_id="usr_alice",
            title="Old abandoned objective",
            status=ObjectiveStatus.ABANDONED,
            horizon=ObjectiveHorizon.FINITE,
            updated_at=NOW + timedelta(seconds=5),
        )

        # Bob's objective and unowned team objective must never appear in Alice's or Admin's list.
        _seed_objective(
            obj_repo,
            objective_id="obj_bob",
            owner_canonical_user_id="usr_bob",
            title="Bob private goal",
            updated_at=NOW + timedelta(seconds=30),
        )
        _seed_objective(
            obj_repo,
            objective_id="obj_team",
            owner_canonical_user_id=None,
            title="Team system goal",
            updated_at=NOW + timedelta(seconds=31),
        )

        async def _run() -> None:
            # 1. C18: Gateway omitting include_closed defaults to True (sees open + closed: 3 total),
            #    while explicit include_closed=False excludes obj_a3_closed (2 total).
            f_default = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_default", "offset": 0, "limit": 10},
                person_ref=env["alice_ref"],
            )
            r_default = await ops.handle(f_default)
            assert r_default["outcome"] == "ok"
            assert r_default["total"] == 3
            assert [o["objective_id"] for o in r_default["objectives"]] == [
                "obj_a2_big",
                "obj_a1",
                "obj_a3_closed",
            ]

            # 2. Alice lists open objectives explicitly (include_closed=False, limit=1) -> page 1 has obj_a2_big with details_file!
            f1 = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_1", "offset": 0, "limit": 1, "include_closed": False},
                person_ref=env["alice_ref"],
            )
            r1 = await ops.handle(f1)
            assert r1["outcome"] == "ok"
            assert r1["total"] == 2
            assert r1["next_offset"] == 1
            assert len(r1["objectives"]) == 1
            big_row = r1["objectives"][0]
            assert big_row["objective_id"] == "obj_a2_big"
            assert "details_file" in big_row
            assert "desired_outcome" not in big_row
            blob_bytes = await blobs.get(big_row["details_file"])
            blob_doc = json.loads(blob_bytes.decode("utf-8"))
            assert blob_doc["objective_id"] == "obj_a2_big"
            assert blob_doc["desired_outcome"] == huge_outcome
            assert blob_doc["schedule_ids"] == ["sched_big"]

            # 3. Page 2 has obj_a1 with full inline subgoals, criteria, links, policy status, and digests.
            f2 = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_2", "offset": 1, "limit": 1, "include_closed": False},
                person_ref=env["alice_ref"],
            )
            r2 = await ops.handle(f2)
            assert r2["outcome"] == "ok"
            assert "next_offset" not in r2
            row1 = r2["objectives"][0]
            assert row1["objective_id"] == "obj_a1"
            assert row1["seen_version"] == contract_sha256(obj_1.model_dump(mode="json"))
            assert row1["objective_version"] == compute_objective_version(obj_1)
            assert row1["available_actions"] == ["pause", "stop", "abandon", "delete"]
            assert row1["work_policy_status"] == "active"
            assert row1["schedule_ids"] == ["sched_o1"]
            assert row1["heartbeat_item_ids"] == ["hb_o1"]
            assert row1["subgoals"][0]["step_id"] == "step_1"
            assert row1["success_criteria"][0]["criterion_id"] == "crit_1"
            assert "details_file" not in row1

            # 4. Filtering by statuses=["abandoned"] includes closed objectives.
            f_closed = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_3", "offset": 0, "limit": 10, "statuses": ["abandoned"]},
                person_ref=env["alice_ref"],
            )
            r_closed = await ops.handle(f_closed)
            assert [o["objective_id"] for o in r_closed["objectives"]] == ["obj_a3_closed"]
            assert r_closed["objectives"][0]["available_actions"] == ["delete"]

            # 5. Admin never sees Alice's, Bob's, or unowned team objectives via gateway.
            f_admin = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_admin", "offset": 0, "limit": 10, "include_closed": True},
                person_ref=env["admin_ref"],
            )
            r_admin = await ops.handle(f_admin)
            assert r_admin["outcome"] == "ok" and r_admin["objectives"] == [] and r_admin["total"] == 0

            # 6. Disabled person refused with runtime_error; wrong signer raises FrameRefused(bad_authority).
            f_dis = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_dis", "offset": 0, "limit": 10},
                person_ref=env["disabled_ref"],
            )
            assert (await ops.handle(f_dis))["outcome"] == "runtime_error"

            f_spoof = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_spoof", "offset": 0, "limit": 10},
                person_ref=env["alice_ref"],
                sender=env["gw_id"],
                token_signer=env["other_gw_id"],
            )
            with pytest.raises(FrameRefused) as exc_bad:
                await ops.handle(f_spoof)
            assert exc_bad.value.code == "bad_authority"

            # 7. C18 / SEC-1 / SEC-5: lead_host root_task token requires lead session, defaults include_closed
            # to False, sees team + person's open objectives, and handles pydantic.MISSING for system tasks.
            from pydantic import MISSING as PYDANTIC_MISSING

            def _lead_list_frame(
                body: dict[str, Any],
                *,
                person_ref: Any,
                schedule_id: Any = PYDANTIC_MISSING,
                agent_role: Optional[str] = "lead",
            ) -> Any:
                from tests.team_services_support import make_test_verified_frame

                return make_test_verified_frame(
                    "objectives.list",
                    body,
                    frame=SimpleNamespace(
                        kind="objectives.list",
                        issuer=SimpleNamespace(runtime="lead-host-1", agent="lead_1"),
                    ),
                    raw={"body": body},
                    certificate=SimpleNamespace(runtime="lead-host-1", roles=("lead_host",)),
                    session=SimpleNamespace(agent_role=agent_role) if agent_role is not None else None,
                    authority=SimpleNamespace(
                        token=SimpleNamespace(
                            bound_to=SimpleNamespace(type="root_task", id="root_obj_1"),
                            person=person_ref,
                            schedule_id=schedule_id,
                        ),
                        certificate=SimpleNamespace(runtime="gateway-1", roles=("gateway",)),
                    ),
                )

            # SEC-1: worker session or no session on lead_host MUST be refused.
            r_worker_refused = await ops.handle(
                _lead_list_frame(
                    {"request_id": "olist_lead_worker", "offset": 0, "limit": 10},
                    person_ref=env["alice_ref"],
                    agent_role="worker",
                )
            )
            assert r_worker_refused["outcome"] == "runtime_error"
            assert "team lead" in r_worker_refused["message"].lower()

            r_nosess_refused = await ops.handle(
                _lead_list_frame(
                    {"request_id": "olist_lead_nosess", "offset": 0, "limit": 10},
                    person_ref=env["alice_ref"],
                    agent_role=None,
                )
            )
            assert r_nosess_refused["outcome"] == "runtime_error"

            r_lead_default = await ops.handle(
                _lead_list_frame(
                    {"request_id": "olist_lead_def", "offset": 0, "limit": 10},
                    person_ref=env["alice_ref"],
                )
            )
            assert r_lead_default["outcome"] == "ok"
            assert [o["objective_id"] for o in r_lead_default["objectives"]] == [
                "obj_team",
                "obj_a2_big",
                "obj_a1",
            ]

            r_lead_closed = await ops.handle(
                _lead_list_frame(
                    {"request_id": "olist_lead_closed", "offset": 0, "limit": 10, "include_closed": True},
                    person_ref=env["alice_ref"],
                )
            )
            assert [o["objective_id"] for o in r_lead_closed["objectives"]] == [
                "obj_team",
                "obj_a2_big",
                "obj_a1",
                "obj_a3_closed",
            ]

            r_lead_filtered = await ops.handle(
                _lead_list_frame(
                    {
                        "request_id": "olist_lead_h",
                        "offset": 0,
                        "limit": 10,
                        "horizons": ["long_horizon"],
                    },
                    person_ref=env["alice_ref"],
                )
            )
            assert [o["objective_id"] for o in r_lead_filtered["objectives"]] == ["obj_team", "obj_a1"]

            # 8. C18 / SEC-5: lead_host system root task (person=MISSING + schedule_id) sees team Objectives only;
            # missing schedule_id is refused.
            r_lead_system = await ops.handle(
                _lead_list_frame(
                    {"request_id": "olist_lead_sys", "offset": 0, "limit": 10},
                    person_ref=PYDANTIC_MISSING,
                    schedule_id="sched_sys_maint",
                )
            )
            assert r_lead_system["outcome"] == "ok"
            assert [o["objective_id"] for o in r_lead_system["objectives"]] == ["obj_team"]

            r_lead_sys_nosched = await ops.handle(
                _lead_list_frame(
                    {"request_id": "olist_lead_sys_bad", "offset": 0, "limit": 10},
                    person_ref=PYDANTIC_MISSING,
                    schedule_id=PYDANTIC_MISSING,
                )
            )
            assert r_lead_sys_nosched["outcome"] == "runtime_error"

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_pause_resume_stop_abandon_delete_lifecycle_and_task_stopping(
    backend: str, tmp_path: Path
) -> None:
    """A4: pause/resume/stop/abandon/delete enforce digests, toggle policy/links, stop active tasks, and handle delete retries."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        work_repo = env["work_repo"]
        plan_repo = env["plan_repo"]
        custody_repo: TeamCustodyRepository = env["custody_repo"]
        outbox_repo = env["outbox_repo"]
        schedule_store: ScheduleStore = env["schedule_store"]
        hb_store: HeartbeatStore = env["heartbeat_store"]
        clock: _FakeClock = env["clock"]
        scope = _durable_scope()

        # Seed managed schedule, unmanaged schedule, managed heartbeat, plan, policy, and active objective tasks.
        _seed_objective_schedule(schedule_store, schedule_id="sched_managed", owner_id="usr_alice", objective_id="obj_life")
        _seed_objective_schedule(schedule_store, schedule_id="sched_unmanaged", owner_id="usr_alice", objective_id="obj_life")
        hb_store.ensure_source(source_id="hb_src")
        hb_store.add_item(
            source_id="hb_src",
            title="Check launch",
            instruction="Check status",
            conversation_id="conv_hb",
            objective_id="obj_life",
            heartbeat_item_id="hb_managed",
            enabled=True,
        )
        plan_repo.save_plan(
            PlanRecord(
                plan_id="plan_life",
                root_task_id="root_life",
                owner_agent_id=scope,
                team_id=TEAM,
                plan_summary="Lifecycle plan",
                status=PlanStatus.ACTIVE,
            )
        )
        obj = _seed_objective(
            obj_repo,
            objective_id="obj_life",
            owner_canonical_user_id="usr_alice",
            current_plan_id="plan_life",
            schedule_links=[
                ObjectiveScheduleLink(schedule_id="sched_managed", managed_by_objective=True),
                ObjectiveScheduleLink(schedule_id="sched_unmanaged", managed_by_objective=False),
            ],
            heartbeat_links=[ObjectiveHeartbeatLink(heartbeat_item_id="hb_managed", managed_by_objective=True)],
        )
        _seed_policy(work_repo, objective_id="obj_life", owner_canonical_user_id="usr_alice", schedule_id="sched_managed")

        # Active tasks for obj_life: claimed root, claimed worker child, and queued pool child.
        _seed_task(
            custody_repo,
            task_id="root_life",
            person_ref=env["alice_ref"],
            now=clock.now,
            objective_id="obj_life",
            claim_by=("lead_1", LEAD_TYPE, "lead"),
        )
        _seed_task(
            custody_repo,
            task_id="child_life_claimed",
            root_task_id="root_life",
            parent_task_id="root_life",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            objective_id="obj_life",
            target_kind="pool",
            target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            custody_repo,
            task_id="child_life_queued",
            root_task_id="root_life",
            parent_task_id="root_life",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            objective_id="obj_life",
            target_kind="pool",
            target_id="Writer",
        )

        async def _run() -> None:
            v0 = contract_sha256(obj.model_dump(mode="json"))

            # 1. PAUSE: disables policy + managed schedule + managed heartbeat, leaves unmanaged schedule and active tasks alone.
            f_pause = env["verify_cmd"](
                "objectives.pause",
                {"request_id": "req_pause_1", "objective_id": "obj_life", "seen_version": v0},
                person_ref=env["alice_ref"],
            )
            r_pause = await ops.handle(f_pause)
            assert r_pause["outcome"] == "ok"
            assert r_pause["status"] == "paused"
            assert r_pause["incomplete"] == []
            assert r_pause["receipts"] == []
            assert schedule_store.get_scheduled_message("sched_managed").enabled is False  # type: ignore[union-attr]
            assert schedule_store.get_scheduled_message("sched_unmanaged").enabled is True  # type: ignore[union-attr]
            assert hb_store.get_item("hb_managed").enabled is False  # type: ignore[union-attr]
            pol = work_repo.get_policy("obj_life", owner_agent_id=scope)
            assert pol is not None and pol.status == ObjectiveWorkPolicyStatus.DISABLED
            assert pol.disabled_by_objective_control is True
            # Pause did NOT stop running tasks.
            assert custody_repo.get(TEAM, "child_life_queued").state != STATE_WITHDRAWN  # type: ignore[union-attr]
            assert _list_outbox_stops(outbox_repo, f"team_services:{TEAM}") == []

            # CommandOnce idempotency: re-sending exact pause returns stored ok reply without changed_since_read!
            assert await ops.handle(f_pause) == r_pause

            # 2. RESUME: re-enables policy, managed schedule, and managed heartbeat.
            v_paused = r_pause["seen_version"]
            f_resume = env["verify_cmd"](
                "objectives.resume",
                {"request_id": "req_resume_1", "objective_id": "obj_life", "seen_version": v_paused},
                person_ref=env["alice_ref"],
            )
            r_resume = await ops.handle(f_resume)
            assert r_resume["outcome"] == "ok" and r_resume["status"] == "active"
            assert schedule_store.get_scheduled_message("sched_managed").enabled is True  # type: ignore[union-attr]
            assert hb_store.get_item("hb_managed").enabled is True  # type: ignore[union-attr]
            pol = work_repo.get_policy("obj_life", owner_agent_id=scope)
            assert pol is not None and pol.status == ObjectiveWorkPolicyStatus.ACTIVE

            # 3. STOP: pauses future work AND stops active objective tasks via TeamTaskStopper!
            v_resumed = r_resume["seen_version"]
            f_stop = env["verify_cmd"](
                "objectives.stop",
                {
                    "request_id": "req_stop_1",
                    "objective_id": "obj_life",
                    "seen_version": v_resumed,
                    "reason": "Stop active work now",
                },
                person_ref=env["alice_ref"],
            )
            r_stop = await ops.handle(f_stop)
            assert r_stop["outcome"] == "ok" and r_stop["status"] == "paused"
            assert r_stop["incomplete"] == []
            assert r_stop["receipts"] == [
                {
                    "root_task_id": "root_life",
                    "cancelled_task_count": 1,
                    "stop_signals_sent": 2,
                    "unconfirmed_worker_count": 2,
                    "state": "confirmed",
                }
            ]
            assert custody_repo.get(TEAM, "child_life_queued").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert custody_repo.get(TEAM, "root_life").stop_requested is True  # type: ignore[union-attr]
            assert custody_repo.get(TEAM, "child_life_claimed").stop_requested is True  # type: ignore[union-attr]
            stops = _list_outbox_stops(outbox_repo, f"team_services:{TEAM}")
            assert {s["body"]["task_id"] for s in stops} == {"root_life", "child_life_claimed"}

            # 4. ABANDON: marks abandoned and closes active Plan to ABANDONED.
            v_stopped = r_stop["seen_version"]
            f_abandon = env["verify_cmd"](
                "objectives.abandon",
                {"request_id": "req_abandon_1", "objective_id": "obj_life", "seen_version": v_stopped},
                person_ref=env["alice_ref"],
            )
            r_abandon = await ops.handle(f_abandon)
            assert r_abandon["outcome"] == "ok" and r_abandon["status"] == "abandoned"
            plan_after = plan_repo.get_plan("plan_life", owner_agent_id=scope)
            assert plan_after is not None and plan_after.status == PlanStatus.ABANDONED

            # 5. DELETE: simulate transient heartbeat failure -> stays deleting with incomplete, then retry succeeds!
            obj_del = _seed_objective(
                obj_repo,
                objective_id="obj_del",
                owner_canonical_user_id="usr_alice",
                heartbeat_links=[ObjectiveHeartbeatLink(heartbeat_item_id="hb_del", managed_by_objective=True)],
            )
            hb_store.add_item(
                source_id="hb_src",
                title="Del hb",
                instruction="Check",
                conversation_id="conv_hb_del",
                objective_id="obj_del",
                heartbeat_item_id="hb_del",
                enabled=True,
            )
            orig_set_hb = hb_store.set_item_enabled

            def _hb_fail(*_a: Any, **_kw: Any) -> Any:
                raise RuntimeError("transient heartbeat failure")

            hb_store.set_item_enabled = _hb_fail  # type: ignore[method-assign]
            try:
                f_del_1 = env["verify_cmd"](
                    "objectives.delete",
                    {
                        "request_id": "req_del_1",
                        "objective_id": "obj_del",
                        "seen_version": contract_sha256(obj_del.model_dump(mode="json")),
                    },
                    person_ref=env["alice_ref"],
                )
                r_del_1 = await ops.handle(f_del_1)
            finally:
                hb_store.set_item_enabled = orig_set_hb  # type: ignore[method-assign]

            assert r_del_1["outcome"] == "ok"
            assert r_del_1["status"] == "deleting"
            assert r_del_1["incomplete"] == [{"part": "heartbeat", "id": "hb_del"}]
            stored_deleting = obj_repo.get_objective("obj_del", owner_agent_id=scope)
            assert stored_deleting is not None and "heartbeat:hb_del" in (stored_deleting.deletion_summary or "")

            # Retry delete with new seen_version now that heartbeat store is healthy -> transitions to deleted!
            f_del_2 = env["verify_cmd"](
                "objectives.delete",
                {
                    "request_id": "req_del_2",
                    "objective_id": "obj_del",
                    "seen_version": r_del_1["seen_version"],
                },
                person_ref=env["alice_ref"],
            )
            r_del_2 = await ops.handle(f_del_2)
            assert r_del_2["outcome"] == "ok"
            assert r_del_2["status"] == "deleted"
            assert r_del_2["incomplete"] == []

            # A fresh delete on an already-deleted Objective with current seen_version is idempotent ok.
            f_del_3 = env["verify_cmd"](
                "objectives.delete",
                {
                    "request_id": "req_del_3",
                    "objective_id": "obj_del",
                    "seen_version": r_del_2["seen_version"],
                },
                person_ref=env["alice_ref"],
            )
            r_del_3 = await ops.handle(f_del_3)
            assert r_del_3["outcome"] == "ok" and r_del_3["status"] == "deleted"

            # Pause on a deleted Objective is refused with action_unavailable.
            f_pause_del = env["verify_cmd"](
                "objectives.pause",
                {
                    "request_id": "req_pause_del",
                    "objective_id": "obj_del",
                    "seen_version": r_del_2["seen_version"],
                },
                person_ref=env["alice_ref"],
            )
            r_pause_del = await ops.handle(f_pause_del)
            assert r_pause_del["outcome"] == "action_unavailable"
            assert r_pause_del["current_status"] == "deleted"

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_digest_mismatch_cross_person_refusal_and_action_unavailable(
    backend: str, tmp_path: Path
) -> None:
    """A4: stale seen_version returns changed_since_read, cross-person returns not_found, invalid actions refused."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        scope = _durable_scope()

        obj_active = _seed_objective(
            obj_repo, objective_id="obj_guard", owner_canonical_user_id="usr_alice", status=ObjectiveStatus.ACTIVE
        )
        obj_satisfied = _seed_objective(
            obj_repo, objective_id="obj_done", owner_canonical_user_id="usr_alice", status=ObjectiveStatus.SATISFIED
        )

        async def _run() -> None:
            real_digest = contract_sha256(obj_active.model_dump(mode="json"))

            # 1. Wrong seen_version -> changed_since_read with current_version, objective unchanged.
            f_stale = env["verify_cmd"](
                "objectives.pause",
                {"request_id": "req_stale", "objective_id": "obj_guard", "seen_version": "0" * 64},
                person_ref=env["alice_ref"],
            )
            r_stale = await ops.handle(f_stale)
            assert r_stale["outcome"] == "changed_since_read"
            assert r_stale["current_version"] == real_digest
            assert obj_repo.get_objective("obj_guard", owner_agent_id=scope).status == ObjectiveStatus.ACTIVE  # type: ignore[union-attr]

            # 2. Cross-person refusal (Bob and Admin cannot mutate Alice's Objective).
            for ref, req_id in ((env["bob_ref"], "req_bob_p"), (env["admin_ref"], "req_adm_p")):
                f_cross = env["verify_cmd"](
                    "objectives.pause",
                    {"request_id": req_id, "objective_id": "obj_guard", "seen_version": real_digest},
                    person_ref=ref,
                )
                r_cross = await ops.handle(f_cross)
                assert r_cross["outcome"] == "not_found"
            assert obj_repo.get_objective("obj_guard", owner_agent_id=scope).status == ObjectiveStatus.ACTIVE  # type: ignore[union-attr]

            # 3. Disabled caller gets not_allowed.
            f_dis = env["verify_cmd"](
                "objectives.pause",
                {"request_id": "req_dis_p", "objective_id": "obj_guard", "seen_version": real_digest},
                person_ref=env["disabled_ref"],
            )
            assert (await ops.handle(f_dis))["outcome"] == "not_allowed"

            # 4. Resume on a satisfied Objective -> action_unavailable with current_status="satisfied".
            f_unavail = env["verify_cmd"](
                "objectives.resume",
                {
                    "request_id": "req_unavail",
                    "objective_id": "obj_done",
                    "seen_version": contract_sha256(obj_satisfied.model_dump(mode="json")),
                },
                person_ref=env["alice_ref"],
            )
            r_unavail = await ops.handle(f_unavail)
            assert r_unavail["outcome"] == "action_unavailable"
            assert r_unavail["current_status"] == "satisfied"

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_older_lead_scope_adoption(backend: str, tmp_path: Path) -> None:
    """C04: Objectives held under an older lead agent scope are adopted into durable manager scope cleanly."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        work_repo = env["work_repo"]
        scope = _durable_scope()
        legacy_scope = "lead_legacy_old_001"

        _seed_objective(
            obj_repo,
            objective_id="obj_legacy",
            owner_canonical_user_id="usr_alice",
            owner_agent_id=legacy_scope,
            title="Legacy scope objective",
        )
        _seed_policy(
            work_repo,
            objective_id="obj_legacy",
            owner_canonical_user_id="usr_alice",
            owner_agent_id=legacy_scope,
        )

        async def _run() -> None:
            # objectives.list adopts obj_legacy + its policy into manager_scope:<team>:TeamArchitect.
            f_list = env["verify_cmd"](
                "objectives.list",
                {"request_id": "olist_leg", "offset": 0, "limit": 10},
                person_ref=env["alice_ref"],
            )
            r_list = await ops.handle(f_list)
            assert r_list["outcome"] == "ok" and len(r_list["objectives"]) == 1
            item = r_list["objectives"][0]
            assert item["objective_id"] == "obj_legacy"
            assert item["owner_agent_id"] == scope
            assert item["work_policy_status"] == "active"

            # Pause using the post-adoption seen_version succeeds and disables the adopted policy.
            f_pause = env["verify_cmd"](
                "objectives.pause",
                {
                    "request_id": "op_leg_pause",
                    "objective_id": "obj_legacy",
                    "seen_version": item["seen_version"],
                },
                person_ref=env["alice_ref"],
            )
            r_pause = await ops.handle(f_pause)
            assert r_pause["outcome"] == "ok" and r_pause["status"] == "paused"
            pol = work_repo.get_policy("obj_legacy", owner_agent_id=scope)
            assert pol is not None and pol.status == ObjectiveWorkPolicyStatus.DISABLED

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_cross_process_serialization_lead_vs_team_services_and_scheduler_visibility(
    backend: str, tmp_path: Path
) -> None:
    """C04: concurrent lead writes and team_services pause serialize via DB lock; lead scheduler sees DB status."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        work_repo = env["work_repo"]
        schedule_store: ScheduleStore = env["schedule_store"]
        scope = _durable_scope()

        # Build a separate "lead process" manager backed by independent repository instances on the same DB.
        lead_obj_repo = create_objective_repository(storage_settings=storage)
        lead_work_repo = create_objective_work_repository(storage)
        lead_scope_repo = create_durable_owner_scope_repository(storage_settings=storage)
        lead_plan_repo = create_plan_repository(storage_settings=storage)
        lead_manager = _TeamObjectiveManager(
            team_id=TEAM,
            lead_agent_type=LEAD_TYPE,
            objective_repository=lead_obj_repo,
            durable_owner_scope_repository=lead_scope_repo,
            plan_repository=lead_plan_repo,
            objective_work_repository=lead_work_repo,
            logger=ops._logger,
        )

        # Case A: team_services holds the lifecycle lock while pausing; lead concurrently tries enable_policy.
        sched_a = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_race_a",
            owner_id="usr_alice",
            objective_id="obj_race_a",
            system_kind=SystemScheduleKind.OBJECTIVE_WORK_SESSION,
        )
        obj_a = _seed_objective(
            obj_repo,
            objective_id="obj_race_a",
            owner_canonical_user_id="usr_alice",
            schedule_links=[ObjectiveScheduleLink(schedule_id="sched_race_a", managed_by_objective=True)],
        )
        _seed_policy(
            work_repo,
            objective_id="obj_race_a",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveWorkPolicyStatus.DISABLED,
            schedule_id="sched_race_a",
        )

        in_pause_lock = threading.Event()
        release_pause = threading.Event()
        lead_error: list[BaseException] = []
        lead_finished = threading.Event()
        orig_set_enabled = schedule_store.set_enabled

        def _gated_set_enabled(*args: Any, **kwargs: Any) -> bool:
            if args and args[0] == "sched_race_a":
                in_pause_lock.set()
                release_pause.wait(timeout=5.0)
            return orig_set_enabled(*args, **kwargs)

        schedule_store.set_enabled = _gated_set_enabled  # type: ignore[method-assign]

        def _lead_enable_worker() -> None:
            try:
                assert lead_manager.objective_work_coordinator is not None
                lead_manager.objective_work_coordinator.enable_policy(
                    "obj_race_a",
                    profile_name="standard",
                    acceptance_summary="Lead tried to re-enable during pause",
                    owner_canonical_user_id="usr_alice",
                    accepted_by_task_id="task_lead_race",
                )
            except BaseException as exc:
                lead_error.append(exc)
            finally:
                lead_finished.set()

        async def _run_case_a() -> dict[str, Any]:
            f_pause = env["verify_cmd"](
                "objectives.pause",
                {
                    "request_id": "req_race_a",
                    "objective_id": "obj_race_a",
                    "seen_version": contract_sha256(obj_a.model_dump(mode="json")),
                },
                person_ref=env["alice_ref"],
            )
            pause_task = asyncio.create_task(ops.handle(f_pause))
            assert await asyncio.to_thread(in_pause_lock.wait, 5.0)
            lead_thread = threading.Thread(target=_lead_enable_worker)
            lead_thread.start()
            # Give the lead thread time to block on the DB lifecycle lock; it must NOT finish while pause holds it.
            assert not await asyncio.to_thread(lead_finished.wait, 0.15)
            release_pause.set()
            result = await pause_task
            await asyncio.to_thread(lead_thread.join, 5.0)
            return result

        try:
            r_pause = asyncio.run(_run_case_a())
        finally:
            schedule_store.set_enabled = orig_set_enabled  # type: ignore[method-assign]

        assert r_pause["outcome"] == "ok" and r_pause["status"] == "paused"
        assert len(lead_error) == 1 and isinstance(lead_error[0], ValueError)
        assert "paused" in str(lead_error[0])
        # Zero split state: Objective is paused AND work policy stayed disabled!
        assert obj_repo.get_objective("obj_race_a", owner_agent_id=scope).status == ObjectiveStatus.PAUSED  # type: ignore[union-attr]
        assert work_repo.get_policy("obj_race_a", owner_agent_id=scope).status == ObjectiveWorkPolicyStatus.DISABLED  # type: ignore[union-attr]

        # Lead scheduler visibility check (C04): reads DB status/policy directly with zero stale cache.
        class _OpsRuntime:
            async def run(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
                return fn(*args, **kwargs)

        lead_manager.operations_runtime = _OpsRuntime()  # type: ignore[attr-defined]
        fake_lead_agent = SimpleNamespace(id="lead_1", task_manager=lead_manager, logger=ops._logger)
        assert asyncio.run(_objective_work_schedule_is_inactive(fake_lead_agent, "sched_race_a", sched_a)) is True

        # Case B: Lead changes Objective via apply_objective_lifecycle while team_services tries to pause with old digest.
        obj_b = _seed_objective(
            obj_repo,
            objective_id="obj_race_b",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
        )
        old_digest_b = contract_sha256(obj_b.model_dump(mode="json"))

        lead_in_lock = threading.Event()
        release_lead = threading.Event()

        class _SlowLeadLinks:
            def switch_schedule(self, _oid: str, _link: Any, _enabled: bool) -> LinkSwitchResult:
                return LinkSwitchResult.SWITCHED

            def switch_heartbeat(self, _oid: str, _link: Any, _enabled: bool) -> LinkSwitchResult:
                return LinkSwitchResult.SWITCHED

        def _lead_lifecycle_worker() -> None:
            with lead_obj_repo.objective_lifecycle_lock(TEAM, "obj_race_b"):
                lead_in_lock.set()
                release_lead.wait(timeout=5.0)
                apply_objective_lifecycle(
                    lead_manager,
                    "obj_race_b",
                    ObjectiveStatusChange(
                        status=ObjectiveStatus.BLOCKED,
                        summary="Lead marked blocked while waiting for credentials.",
                        expected_version=compute_objective_version(obj_b),
                    ),
                    _SlowLeadLinks(),
                )

        async def _run_case_b() -> dict[str, Any]:
            t = threading.Thread(target=_lead_lifecycle_worker)
            t.start()
            assert await asyncio.to_thread(lead_in_lock.wait, 5.0)
            f_pause_b = env["verify_cmd"](
                "objectives.pause",
                {
                    "request_id": "req_race_b",
                    "objective_id": "obj_race_b",
                    "seen_version": old_digest_b,
                },
                person_ref=env["alice_ref"],
            )
            pause_task = asyncio.create_task(ops.handle(f_pause_b))
            await asyncio.sleep(0.15)
            assert not pause_task.done()
            release_lead.set()
            res = await pause_task
            await asyncio.to_thread(t.join, 5.0)
            return res

        r_race_b = asyncio.run(_run_case_b())
        assert r_race_b["outcome"] == "changed_since_read"
        current_b = obj_repo.get_objective("obj_race_b", owner_agent_id=scope)
        assert current_b is not None and current_b.status == ObjectiveStatus.BLOCKED
        assert r_race_b["current_version"] == contract_sha256(current_b.model_dump(mode="json"))


def test_team_operations_registers_all_step8_objective_kinds(tmp_path: Path) -> None:
    """team_operations registers all 6 Step 8 objectives.* kinds on svc.team."""

    cfg = GatewayInstanceConfig(instance_name="test-instance", instance_root=str(tmp_path))
    fake_host = SimpleNamespace(live=None, records=None, nc=None, refresh_trust=None)
    families = team_operations(cfg, lambda: NOW, host=fake_host)  # type: ignore[arg-type]
    registered = {kind for family in families for kind in family.handlers}
    assert set(OBJECTIVE_KINDS) <= registered


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_stop_and_delete_stop_promoted_tasks_with_null_custody_objective_id(
    backend: str, tmp_path: Path
) -> None:
    """C17: stop and delete discover and stop promoted tasks whose custody rows have objective_id=None."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        custody_repo: TeamCustodyRepository = env["custody_repo"]
        outbox_repo = env["outbox_repo"]
        clock: _FakeClock = env["clock"]

        # Promoted Objective: root task and its delegated subtasks have objective_id=None in custody.
        obj = _seed_objective(
            obj_repo,
            objective_id="obj_promoted",
            owner_canonical_user_id="usr_alice",
            promoted_from_task_id="root_promoted",
            related_task_ids=["root_promoted"],
            recovery_task_ids=["root_recovery"],
        )
        _seed_task(
            custody_repo,
            task_id="root_promoted",
            person_ref=env["alice_ref"],
            now=clock.now,
            objective_id=None,
            claim_by=("lead_1", LEAD_TYPE, "lead"),
        )
        _seed_task(
            custody_repo,
            task_id="child_promoted_claimed",
            root_task_id="root_promoted",
            parent_task_id="root_promoted",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            objective_id=None,
            target_kind="pool",
            target_id="Researcher",
            claim_by=("worker_1", "Researcher", "worker"),
        )
        _seed_task(
            custody_repo,
            task_id="child_promoted_queued",
            root_task_id="root_promoted",
            parent_task_id="root_promoted",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=2),
            objective_id=None,
            target_kind="pool",
            target_id="Writer",
        )
        # Bob's task linked somehow must NEVER be stopped by Alice's control.
        _seed_task(
            custody_repo,
            task_id="root_recovery",
            person_ref=env["bob_ref"],
            now=clock.now + timedelta(seconds=3),
            objective_id=None,
            claim_by=("lead_1", LEAD_TYPE, "lead"),
        )

        async def _run() -> None:
            v0 = contract_sha256(obj.model_dump(mode="json"))
            f_stop = env["verify_cmd"](
                "objectives.stop",
                {
                    "request_id": "req_stop_promoted",
                    "objective_id": "obj_promoted",
                    "seen_version": v0,
                },
                person_ref=env["alice_ref"],
            )
            r_stop = await ops.handle(f_stop)
            assert r_stop["outcome"] == "ok" and r_stop["status"] == "paused"
            assert r_stop["receipts"] == [
                {
                    "root_task_id": "root_promoted",
                    "cancelled_task_count": 1,
                    "stop_signals_sent": 2,
                    "unconfirmed_worker_count": 2,
                    "state": "confirmed",
                }
            ]
            assert custody_repo.get(TEAM, "child_promoted_queued").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert custody_repo.get(TEAM, "root_promoted").stop_requested is True  # type: ignore[union-attr]
            assert custody_repo.get(TEAM, "child_promoted_claimed").stop_requested is True  # type: ignore[union-attr]
            # Bob's task untouched.
            assert custody_repo.get(TEAM, "root_recovery").stop_requested is False  # type: ignore[union-attr]
            stops = _list_outbox_stops(outbox_repo, f"team_services:{TEAM}")
            assert {s["body"]["task_id"] for s in stops} == {"root_promoted", "child_promoted_claimed"}

            # Delete also discovers a newly queued promoted child with objective_id=None.
            _seed_task(
                custody_repo,
                task_id="child_promoted_del_queued",
                root_task_id="root_promoted",
                parent_task_id="root_promoted",
                person_ref=env["alice_ref"],
                now=clock.now + timedelta(seconds=4),
                objective_id=None,
                target_kind="pool",
                target_id="Writer",
            )
            f_del = env["verify_cmd"](
                "objectives.delete",
                {
                    "request_id": "req_del_promoted",
                    "objective_id": "obj_promoted",
                    "seen_version": r_stop["seen_version"],
                },
                person_ref=env["alice_ref"],
            )
            r_del = await ops.handle(f_del)
            assert r_del["outcome"] == "ok" and r_del["status"] == "deleted"
            assert custody_repo.get(TEAM, "child_promoted_del_queued").state == STATE_WITHDRAWN  # type: ignore[union-attr]
            assert any(
                rec["root_task_id"] == "root_promoted" and rec["cancelled_task_count"] == 1
                for rec in r_del["receipts"]
            )

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_objectives_delete_same_operation_retry_after_save_failure(
    backend: str, tmp_path: Path
) -> None:
    """C19: retrying identical objectives.delete after ObjectiveSaveFailed resumes from DELETING and merges prior barriers."""

    from custom_agents.task_manager_objectives import ObjectiveSaveFailed

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        custody_repo: TeamCustodyRepository = env["custody_repo"]
        clock: _FakeClock = env["clock"]
        scope = _durable_scope()

        obj = _seed_objective(
            obj_repo,
            objective_id="obj_del_retry",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
        )
        _seed_task(
            custody_repo,
            task_id="root_del_retry",
            person_ref=env["alice_ref"],
            now=clock.now,
            objective_id="obj_del_retry",
            claim_by=("lead_1", LEAD_TYPE, "lead"),
        )
        _seed_task(
            custody_repo,
            task_id="child_del_retry_queued",
            root_task_id="root_del_retry",
            parent_task_id="root_del_retry",
            person_ref=env["alice_ref"],
            now=clock.now + timedelta(seconds=1),
            objective_id="obj_del_retry",
            target_kind="pool",
            target_id="Researcher",
        )

        orig_finish = ops._finish_deletion_locked
        attempts = {"count": 0}

        def _flaky_finish(*args: Any, **kwargs: Any) -> ObjectiveRecord:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise ObjectiveSaveFailed("obj_del_retry")
            return orig_finish(*args, **kwargs)

        ops._finish_deletion_locked = _flaky_finish  # type: ignore[method-assign]

        async def _run() -> None:
            v0 = contract_sha256(obj.model_dump(mode="json"))
            f_del = env["verify_cmd"](
                "objectives.delete",
                {
                    "request_id": "req_del_retry_1",
                    "objective_id": "obj_del_retry",
                    "seen_version": v0,
                },
                person_ref=env["alice_ref"],
            )
            # Attempt 1: transitions to DELETING, withdraws child, fails _finish_deletion_locked -> retryable runtime_error.
            r1 = await ops.handle(f_del)
            assert r1["outcome"] == "runtime_error"
            mid = obj_repo.get_objective("obj_del_retry", owner_agent_id=scope)
            assert mid is not None
            assert mid.status == ObjectiveStatus.DELETING
            assert mid.deletion_operation_id == "req_del_retry_1"
            assert custody_repo.get(TEAM, "child_del_retry_queued").state == STATE_WITHDRAWN  # type: ignore[union-attr]

            # A different delete request with the stale digest MUST still get changed_since_read!
            f_other = env["verify_cmd"](
                "objectives.delete",
                {
                    "request_id": "req_del_other",
                    "objective_id": "obj_del_retry",
                    "seen_version": v0,
                },
                person_ref=env["alice_ref"],
            )
            r_other = await ops.handle(f_other)
            assert r_other["outcome"] == "changed_since_read"

            # Attempt 2 (identical frame, same request_id + original seen_version): resumes and finishes DELETED
            # while preserving the already-withdrawn child count via prior-barrier merge (C16/C19)!
            r2 = await ops.handle(f_del)
            assert r2["outcome"] == "ok"
            assert r2["status"] == "deleted"
            assert r2["receipts"] == [
                {
                    "root_task_id": "root_del_retry",
                    "cancelled_task_count": 1,
                    "stop_signals_sent": 1,
                    "unconfirmed_worker_count": 1,
                    "state": "confirmed",
                }
            ]
            done = obj_repo.get_objective("obj_del_retry", owner_agent_id=scope)
            assert done is not None and done.status == ObjectiveStatus.DELETED

            # Attempt 3: cached ok reply served directly from CommandOnce.
            assert await ops.handle(f_del) == r2

        asyncio.run(_run())


@pytest.mark.parametrize("backend", BACKENDS)
def test_objective_work_session_set_schedule_and_start_session_serialize_with_pause(
    backend: str,
    tmp_path: Path,
) -> None:
    """C20 / TST-7: set_schedule and start_session acquire objective_lifecycle_lock and never clobber a concurrent pause."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        work_repo = env["work_repo"]
        plan_repo = env["plan_repo"]
        scope_repo = env["scope_repo"]
        schedule_store: ScheduleStore = env["schedule_store"]
        scope = _durable_scope()

        _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_c20",
            owner_id="usr_alice",
            objective_id="obj_c20",
        )
        obj = _seed_objective(
            obj_repo,
            objective_id="obj_c20",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
            schedule_links=[ObjectiveScheduleLink(schedule_id="sched_c20", managed_by_objective=True)],
        )
        _seed_policy(work_repo, objective_id="obj_c20", owner_canonical_user_id="usr_alice", schedule_id="sched_c20")

        lead_manager = _TeamObjectiveManager(
            team_id=TEAM,
            lead_agent_type=LEAD_TYPE,
            objective_repository=obj_repo,
            durable_owner_scope_repository=scope_repo,
            plan_repository=plan_repo,
            objective_work_repository=work_repo,
            logger=ops._logger,
        )
        import dataclasses

        fake_task_info = SimpleNamespace(meta=SimpleNamespace(objective_id=None, objective_work_session_id=None))
        work_coord = lead_manager.objective_work_coordinator
        work_coord.operations = dataclasses.replace(
            work_coord.operations,
            get_task_info=lambda tid: fake_task_info if tid == "task_ws_1" else None,
        )

        # Hold the lifecycle lock while team_services pauses, and fire set_schedule + start_session concurrently.
        pause_entered = threading.Event()
        release_pause = threading.Event()
        orig_set_enabled = schedule_store.set_enabled

        def _slow_set_enabled(*args: Any, **kwargs: Any) -> bool:
            pause_entered.set()
            release_pause.wait(timeout=5.0)
            return orig_set_enabled(*args, **kwargs)

        schedule_store.set_enabled = _slow_set_enabled  # type: ignore[method-assign]
        set_sched_done = threading.Event()
        start_sess_err: list[Exception] = []

        def _run_set_schedule() -> None:
            work_coord.set_schedule("obj_c20", schedule_id="sched_c20", next_run_at="2026-12-04T00:00:00+00:00")
            set_sched_done.set()

        def _run_start_session() -> None:
            try:
                work_coord.start_session("obj_c20", task_id="task_ws_1", owner_canonical_user_id="usr_alice")
            except Exception as exc:  # noqa: BLE001
                start_sess_err.append(exc)

        async def _run() -> dict[str, Any]:
            f_pause = env["verify_cmd"](
                "objectives.pause",
                {
                    "request_id": "req_pause_c20",
                    "objective_id": "obj_c20",
                    "seen_version": contract_sha256(obj.model_dump(mode="json")),
                },
                person_ref=env["alice_ref"],
            )
            pause_task = asyncio.create_task(ops.handle(f_pause))
            assert await asyncio.to_thread(pause_entered.wait, 5.0)
            t1 = threading.Thread(target=_run_set_schedule)
            t2 = threading.Thread(target=_run_start_session)
            t1.start()
            t2.start()
            await asyncio.sleep(0.15)
            # Both must wait for the lifecycle lock held by objectives.pause!
            assert not set_sched_done.is_set()
            assert start_sess_err == []
            release_pause.set()
            res = await pause_task
            await asyncio.to_thread(t1.join, 5.0)
            await asyncio.to_thread(t2.join, 5.0)
            return res

        try:
            r_pause = asyncio.run(_run())
        finally:
            schedule_store.set_enabled = orig_set_enabled  # type: ignore[method-assign]

        assert r_pause["outcome"] == "ok" and r_pause["status"] == "paused"
        # set_schedule ran AFTER pause and preserved status=DISABLED + disabled_by_objective_control=True!
        pol = work_repo.get_policy("obj_c20", owner_agent_id=scope)
        assert pol is not None
        assert pol.status == ObjectiveWorkPolicyStatus.DISABLED
        assert pol.disabled_by_objective_control is True
        assert pol.next_run_at == "2026-12-04T00:00:00+00:00"
        # start_session ran AFTER pause and refused to start a session!
        assert len(start_sess_err) == 1 and isinstance(start_sess_err[0], ValueError)
        assert work_repo.get_session_by_task("task_ws_1", owner_agent_id=scope) is None


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_objective_lifecycle_lock_commits_and_never_stays_idle_in_transaction(tmp_path: Path) -> None:
    """C21: PostgresObjectiveRepository.objective_lifecycle_lock commits after acquire/unlock so no connection stays idle in transaction."""

    from storage.postgres_connection import connect_postgres

    with backend_storage("postgres", tmp_path) as storage:
        obj_repo = create_objective_repository(storage_settings=storage)
        assert storage.postgres_dsn is not None
        with obj_repo.objective_lifecycle_lock(TEAM, "obj_c21_tx"):
            with connect_postgres(storage.postgres_dsn) as observer:
                rows = observer.execute(
                    "SELECT state, query FROM pg_stat_activity "
                    "WHERE pid <> pg_backend_pid() AND datname = current_database() "
                    "AND state = 'idle in transaction' "
                    "AND query LIKE '%pg_try_advisory_lock%'"
                ).fetchall()
                assert rows == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_c22_delete_retry_after_deleted_commit_before_command_once_save(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C22: crashing after _finish_deletion_locked commits DELETED but before CommandOnce saves must replay ok with rebuilt receipts."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        custody_repo = env["custody_repo"]

        obj = _seed_objective(
            obj_repo,
            objective_id="obj_c22_crash",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveStatus.ACTIVE,
        )
        seen_before = contract_sha256(obj.model_dump(mode="json"))

        # Seed a queued task owned by this Objective so attempt 1 records a restart barrier and withdraws it.
        _seed_task(
            custody_repo,
            task_id="task_c22_root",
            root_task_id="task_c22_root",
            person_ref=env["alice_ref"],
            now=env["clock"].now,
            objective_id="obj_c22_crash",
        )

        # Simulate crash right after _finish_deletion_locked commits DELETED, before CommandOnce persists the reply.
        from storage.command_outcomes import CommandOnce

        orig_store = CommandOnce.store_applied
        crashed = {"done": False}

        def _fail_first_store(self_once: CommandOnce, reply: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            if not crashed["done"] and reply.get("outcome") == "ok":
                crashed["done"] = True
                raise RuntimeError("simulated process crash before CommandOnce commit")
            return orig_store(self_once, reply, **kwargs)

        monkeypatch.setattr(CommandOnce, "store_applied", _fail_first_store)

        req_body = {
            "request_id": "req_delete_c22",
            "objective_id": "obj_c22_crash",
            "seen_version": seen_before,
        }
        frame_1 = env["verify_cmd"]("objectives.delete", req_body, person_ref=env["alice_ref"])
        with pytest.raises(RuntimeError, match="simulated process crash"):
            asyncio.run(ops.handle(frame_1))

        # Objective is ALREADY DELETED in DB with deletion_operation_id == req_delete_c22, and CommandOnce has no row!
        saved = obj_repo.get_objective("obj_c22_crash", owner_agent_id=_durable_scope())
        assert saved is not None
        assert saved.status == ObjectiveStatus.DELETED
        assert saved.deletion_operation_id == "req_delete_c22"

        # Retry identical delete frame with original seen_version: must return ok/deleted with rebuilt prior-barrier receipts, NOT changed_since_read!
        frame_2 = env["verify_cmd"]("objectives.delete", req_body, person_ref=env["alice_ref"])
        reply_2 = asyncio.run(ops.handle(frame_2))
        assert reply_2["outcome"] == "ok"
        assert reply_2["status"] == "deleted"
        assert reply_2["incomplete"] == []
        assert len(reply_2["receipts"]) == 1
        assert reply_2["receipts"][0]["root_task_id"] == "task_c22_root"
        assert reply_2["receipts"][0]["cancelled_task_count"] == 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_c27_lead_host_objectives_list_propagates_db_errors_as_runtime_error(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C27: lead_host objectives.list queries ObjectiveRepository directly so DB failures return runtime_error, never empty ok."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]

        def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("simulated database outage")

        monkeypatch.setattr(obj_repo, "list_objectives_page", _boom)

        from tests.team_services_support import make_test_verified_frame

        frame = make_test_verified_frame(
            "objectives.list",
            {"request_id": "req_lead_c27", "offset": 0, "limit": 20},
            frame=SimpleNamespace(
                kind="objectives.list",
                issuer=SimpleNamespace(runtime="lead-host-1", agent="lead_1"),
            ),
            certificate=SimpleNamespace(runtime="lead-host-1", roles=("lead_host",)),
            session=SimpleNamespace(agent_role="lead"),
            authority=SimpleNamespace(
                token=SimpleNamespace(
                    bound_to=SimpleNamespace(type="root_task", id="root_obj_1"),
                    person=env["alice_ref"],
                ),
                certificate=SimpleNamespace(runtime="gateway-1", roles=("gateway",)),
            ),
        )
        reply = asyncio.run(ops.handle(frame))
        assert reply["outcome"] == "runtime_error"
        assert "could not be loaded" in reply["message"]


@pytest.mark.parametrize("backend", BACKENDS)
def test_f5_objective_control_retries_all_five_actions_and_guards_deleted_summary(
    backend: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5 / COR-1 / CON-2: all 5 control actions converge on retry before CommandOnce, second-pass delete overwrites deletion_operation_id, stop_by_objective error is retryable, and DELETED summary is protected."""

    from storage.command_outcomes import CommandOnce

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        custody_repo = env["custody_repo"]
        scope = _durable_scope()

        # 1. Crash before CommandOnce commit on pause, resume, stop, abandon -> retry with SAME (request_id, seen_version) succeeds!
        _seed_objective(obj_repo, objective_id="obj_f5_all", owner_canonical_user_id="usr_alice")
        orig_store = CommandOnce.store_applied

        for action in ("pause", "resume", "stop", "abandon"):
            current = obj_repo.get_objective("obj_f5_all", owner_agent_id=scope)
            assert current is not None
            seen_v = contract_sha256(current.model_dump(mode="json"))
            req_id = f"req_f5_{action}"
            body = {"request_id": req_id, "objective_id": "obj_f5_all", "seen_version": seen_v}
            if action == "stop":
                _seed_task(
                    custody_repo,
                    task_id="task_f5_stop",
                    root_task_id="task_f5_stop",
                    person_ref=env["alice_ref"],
                    now=env["clock"].now,
                    objective_id="obj_f5_all",
                )
            fail_once = {"flag": True}

            def _crash_once(self_once: CommandOnce, reply: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
                if fail_once["flag"] and reply.get("outcome") == "ok":
                    fail_once["flag"] = False
                    raise RuntimeError("crash before CommandOnce")
                return orig_store(self_once, reply, **kwargs)

            monkeypatch.setattr(CommandOnce, "store_applied", _crash_once)
            frame = env["verify_cmd"](f"objectives.{action}", body, person_ref=env["alice_ref"])
            with pytest.raises(RuntimeError, match="crash before CommandOnce"):
                asyncio.run(ops.handle(frame))

            # Retry with identical request_id and original seen_version: MUST NOT return changed_since_read!
            retry_reply = asyncio.run(ops.handle(frame))
            assert retry_reply["outcome"] == "ok", f"{action} retry failed: {retry_reply}"
            if action == "stop":
                assert len(retry_reply["receipts"]) == 1
                assert retry_reply["receipts"][0]["cancelled_task_count"] == 1

        # 2. stop_by_objective raising returns retryable runtime_error (NOT cached) and retry succeeds and stops tasks!
        obj_stop = _seed_objective(obj_repo, objective_id="obj_f5_stop_err", owner_canonical_user_id="usr_alice")
        _seed_task(
            custody_repo,
            task_id="task_f5_err_root",
            root_task_id="task_f5_err_root",
            person_ref=env["alice_ref"],
            now=env["clock"].now,
            objective_id="obj_f5_stop_err",
        )
        seen_stop = contract_sha256(obj_stop.model_dump(mode="json"))
        orig_stop_by_obj = ops._stopper.stop_by_objective
        fail_stop = {"flag": True}

        async def _flaky_stop_by_obj(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            if fail_stop["flag"]:
                fail_stop["flag"] = False
                raise RuntimeError("simulated stop_by_objective failure")
            return await orig_stop_by_obj(*args, **kwargs)

        monkeypatch.setattr(ops._stopper, "stop_by_objective", _flaky_stop_by_obj)
        f_stop = env["verify_cmd"](
            "objectives.abandon",
            {"request_id": "req_f5_abandon_err", "objective_id": "obj_f5_stop_err", "seen_version": seen_stop},
            person_ref=env["alice_ref"],
        )
        r_err = asyncio.run(ops.handle(f_stop))
        assert r_err["outcome"] == "runtime_error"
        r_ok = asyncio.run(ops.handle(f_stop))
        assert r_ok["outcome"] == "ok" and r_ok["status"] == "abandoned"
        assert len(r_ok["receipts"]) == 1 and r_ok["receipts"][0]["cancelled_task_count"] == 1

        # 3. Second-pass delete overwrites deletion_operation_id and _finish_deletion_locked never overwrites DELETED summary.
        _seed_objective(obj_repo, objective_id="obj_f5_del2", owner_canonical_user_id="usr_alice")
        ops._manager.objective_coordinator.update_objective_status(
            "obj_f5_del2", ObjectiveStatus.DELETING, deletion_operation_id="req_del_first"
        )
        mid = obj_repo.get_objective("obj_f5_del2", owner_agent_id=scope)
        assert mid is not None and mid.deletion_operation_id == "req_del_first"
        seen_mid = contract_sha256(mid.model_dump(mode="json"))
        f_del2 = env["verify_cmd"](
            "objectives.delete",
            {"request_id": "req_del_second", "objective_id": "obj_f5_del2", "seen_version": seen_mid},
            person_ref=env["alice_ref"],
        )
        r_del2 = asyncio.run(ops.handle(f_del2))
        assert r_del2["outcome"] == "ok" and r_del2["status"] == "deleted"
        final_del = obj_repo.get_objective("obj_f5_del2", owner_agent_id=scope)
        assert final_del is not None
        assert final_del.deletion_operation_id == "req_del_second"
        original_summary = final_del.deletion_summary

        # Racing _finish_deletion_locked with incomplete items MUST NOT clobber DELETED summary!
        ops._finish_deletion_locked(
            "obj_f5_del2",
            incomplete=[{"part": "task", "id": "late_task"}],
            fallback=final_del,
        )
        after_race = obj_repo.get_objective("obj_f5_del2", owner_agent_id=scope)
        assert after_race is not None
        assert after_race.status == ObjectiveStatus.DELETED
        assert after_race.deletion_summary == original_summary


def test_f7_sqlite_objective_lifecycle_lock_expired_lease_takeover(tmp_path: Path) -> None:
    """F7 / TST-7: crashed holder's expired row in objective_lifecycle_locks is taken over immediately."""

    import time

    with backend_storage("sqlite", tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        obj_repo = env["obj_repo"]
        lock_key = f"{TEAM}::obj_expired_lock"
        with obj_repo._connect() as conn:
            conn.begin_write()
            conn.execute(
                "INSERT INTO objective_lifecycle_locks (lock_key, owner_token, acquired_at, expires_at) "
                "VALUES (?, ?, ?, ?)",
                (lock_key, "crashed_owner", time.time() - 60.0, time.time() - 10.0),
            )
            conn.commit()
        with obj_repo.objective_lifecycle_lock(TEAM, "obj_expired_lock", timeout_seconds=0.5, lease_seconds=5.0):
            with obj_repo._connect() as conn:
                row = conn.execute(
                    "SELECT owner_token FROM objective_lifecycle_locks WHERE lock_key = ?",
                    (lock_key,),
                ).fetchone()
            assert row is not None and row[0] != "crashed_owner"


@pytest.mark.parametrize("backend", BACKENDS)
def test_f18_objectives_list_sql_filtering_and_paging_past_100_rows(backend: str, tmp_path: Path) -> None:
    """F18 / COR-5: SQL-pushed statuses/horizons/offset/limit/COUNT(*) works past 100 rows without dropping active Objectives."""

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]

        # Seed 110 objectives for Alice: 5 older ACTIVE + 105 newer SATISFIED.
        for idx in range(5):
            _seed_objective(
                obj_repo,
                objective_id=f"obj_act_{idx:03d}",
                owner_canonical_user_id="usr_alice",
                status=ObjectiveStatus.ACTIVE,
                updated_at=NOW - timedelta(days=10) + timedelta(seconds=idx),
            )
        for idx in range(105):
            _seed_objective(
                obj_repo,
                objective_id=f"obj_done_{idx:03d}",
                owner_canonical_user_id="usr_alice",
                status=ObjectiveStatus.SATISFIED,
                updated_at=NOW + timedelta(seconds=idx),
            )

        async def _run() -> None:
            # Gateway filtered for statuses=["active"] MUST find all 5 older ACTIVE rows even with 105 newer closed rows!
            r_active = await ops.handle(
                env["verify_cmd"](
                    "objectives.list",
                    {"request_id": "f18_gw_active", "offset": 0, "limit": 20, "statuses": ["active"]},
                    person_ref=env["alice_ref"],
                )
            )
            assert r_active["outcome"] == "ok"
            assert r_active["total"] == 5
            assert len(r_active["objectives"]) == 5

            # Gateway paging past 100 rows sees total == 110 and reaches offset=100!
            r_p2 = await ops.handle(
                env["verify_cmd"](
                    "objectives.list",
                    {"request_id": "f18_gw_p2", "offset": 100, "limit": 20, "include_closed": True},
                    person_ref=env["alice_ref"],
                )
            )
            assert r_p2["outcome"] == "ok"
            assert r_p2["total"] == 110
            assert len(r_p2["objectives"]) == 10
            assert "next_offset" not in r_p2

            # lead_host paging past 100 rows also sees total == 110 and reaches offset=100!
            from tests.team_services_support import make_test_verified_frame

            lead_frame = make_test_verified_frame(
                "objectives.list",
                {"request_id": "f18_lead_p2", "offset": 100, "limit": 20, "include_closed": True},
                frame=SimpleNamespace(kind="objectives.list", issuer=SimpleNamespace(runtime="lead-host-1", agent="lead_1")),
                certificate=SimpleNamespace(runtime="lead-host-1", roles=("lead_host",)),
                session=SimpleNamespace(agent_role="lead"),
                authority=SimpleNamespace(
                    token=SimpleNamespace(bound_to=SimpleNamespace(type="root_task", id="rt_1"), person=env["alice_ref"]),
                    certificate=SimpleNamespace(runtime="gateway-1", roles=("gateway",)),
                ),
            )
            r_lead_p2 = await ops.handle(lead_frame)
            assert r_lead_p2["outcome"] == "ok"
            assert r_lead_p2["total"] == 110
            assert len(r_lead_p2["objectives"]) == 10

        asyncio.run(_run())


def test_f22_link_switch_enforces_schedule_ownership_and_system_schedule_check(tmp_path: Path) -> None:
    """F22 / SEC-6: _TeamPersonLinkSwitch refuses another person's schedule and skips non-Objective system schedules for non-admins."""

    from custom_agents.objective_lifecycle import LinkSwitchResult
    from team_services.objectives import _TeamPersonLinkSwitch
    from team_services.people import CommandPerson

    with backend_storage("sqlite", tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        schedule_store: ScheduleStore = env["schedule_store"]

        # Bob's schedule linked mistakenly to Alice's Objective -> FAILED, remains enabled!
        _seed_objective_schedule(
            schedule_store, schedule_id="sched_bob_stolen", owner_id="usr_bob", objective_id="obj_alice"
        )
        # Alice's MEMORY_REVIEW system schedule -> SKIPPED for non-admin!
        _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_alice_mem",
            owner_id="usr_alice",
            objective_id="obj_alice",
            system_kind=SystemScheduleKind.MEMORY_REVIEW_USERMEM,
        )
        alice = CommandPerson("usr_alice", TEAM, ("member",))
        switch = _TeamPersonLinkSwitch(
            person=alice,
            schedule_store=schedule_store,
            heartbeat_store=env["heartbeat_store"],
            logger=env["obj_ops"]._logger,
            may_change_system_schedule=lambda _person: False,
        )
        assert (
            switch.switch_schedule("obj_alice", ObjectiveScheduleLink(schedule_id="sched_bob_stolen"), False)
            == LinkSwitchResult.FAILED
        )
        bob_sched = schedule_store.get_scheduled_message("sched_bob_stolen")
        assert bob_sched is not None and bob_sched.enabled is True

        assert (
            switch.switch_schedule("obj_alice", ObjectiveScheduleLink(schedule_id="sched_alice_mem"), False)
            == LinkSwitchResult.SKIPPED
        )
        mem_sched = schedule_store.get_scheduled_message("sched_alice_mem")
        assert mem_sched is not None and mem_sched.enabled is True


@pytest.mark.parametrize("backend", BACKENDS)
def test_protocol_1_9_objectives_list_tracking_subgoals_next_run_deleted_need_and_blob_overflow(
    backend: str, tmp_path: Path
) -> None:
    """Unit 3 / C07 / C08: objectives.list encodes all Protocol 1.9 Objective & subgoal fields, next_scheduled_run, deleted need target_missing, and details_file overflow."""

    from datetime import date
    from custom_messages.contracts.task_v1 import ExecutionPlanItem
    from custom_messages.enums import (
        ObjectiveMeasurementDirection,
        ObjectiveNeedState,
        ObjectiveProposalState,
    )
    from custom_messages.records.objectives import (
        MAX_OBJECTIVE_MEASUREMENT_POINTS,
        MAX_OBJECTIVE_MEASUREMENTS,
        MAX_OBJECTIVE_NEEDS,
        MAX_OBJECTIVE_PROPOSALS,
        ObjectiveMeasurementPoint,
        ObjectiveMeasurementRecord,
        ObjectiveNeedRecord,
        ObjectiveProposalOption,
        ObjectiveProposalRecord,
    )

    with backend_storage(backend, tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        plan_repo = env["plan_repo"]
        work_repo = env["work_repo"]
        schedule_store: ScheduleStore = env["schedule_store"]
        blobs: _InMemoryBlobStore = env["blobs"]
        scope = _durable_scope()

        # Target objectives for needs: one live, one deleted.
        _seed_objective(
            obj_repo,
            objective_id="obj_dep_live",
            owner_canonical_user_id="usr_alice",
            title="Live Dependency",
        )
        _seed_objective(
            obj_repo,
            objective_id="obj_dep_deleted",
            owner_canonical_user_id="usr_alice",
            title="Deleted Dependency",
            status=ObjectiveStatus.DELETED,
        )

        # Schedules for next_scheduled_run derivation:
        # - sched_disabled: earlier time, disabled -> MUST be ignored.
        # - sched_bob: earlier time, another owner -> MUST be ignored.
        # - sched_paused_past: fire at +30m, paused_until at +5h -> effective +5h.
        # - sched_finishing: earlier time, remaining_count=0 (final run in progress) -> MUST be ignored.
        # - sched_active_early: fire at +2h, enabled -> EARLIEST valid run (+2h)!
        # - sched_active_late: fire at +4h, enabled -> later than +2h.
        # - sched_expired: fire at +15m, expires_at_utc at +10m -> expired, MUST be ignored.
        sched_disabled = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_disabled",
            owner_id="usr_alice",
            objective_id="obj_full_19",
            enabled=False,
        )
        sched_disabled.next_fire_at = format_timestamp(NOW + timedelta(minutes=5))
        schedule_store.add(sched_disabled)

        sched_bob = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_bob_other",
            owner_id="usr_bob",
            objective_id="obj_full_19",
            enabled=True,
        )
        sched_bob.next_fire_at = format_timestamp(NOW + timedelta(minutes=6))
        schedule_store.add(sched_bob)

        sched_expired = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_expired",
            owner_id="usr_alice",
            objective_id="obj_full_19",
            enabled=True,
        )
        sched_expired.next_fire_at = format_timestamp(NOW + timedelta(minutes=15))
        sched_expired.expires_at_utc = format_timestamp(NOW + timedelta(minutes=10))
        schedule_store.add(sched_expired)

        sched_finishing = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_finishing",
            owner_id="usr_alice",
            objective_id="obj_full_19",
            enabled=True,
        )
        sched_finishing.next_fire_at = format_timestamp(NOW + timedelta(minutes=20))
        schedule_store.add(sched_finishing, remaining_count_override=0)

        sched_paused = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_paused_past",
            owner_id="usr_alice",
            objective_id="obj_full_19",
            enabled=True,
        )
        sched_paused.next_fire_at = format_timestamp(NOW + timedelta(minutes=30))
        sched_paused.paused_until = format_timestamp(NOW + timedelta(hours=5))
        schedule_store.add(sched_paused)

        expected_next_run = format_timestamp(NOW + timedelta(hours=2))
        sched_early = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_active_early",
            owner_id="usr_alice",
            objective_id="obj_full_19",
            enabled=True,
        )
        sched_early.next_fire_at = expected_next_run
        schedule_store.add(sched_early)

        sched_late = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_active_late",
            owner_id="usr_alice",
            objective_id="obj_full_19",
            enabled=True,
        )
        sched_late.next_fire_at = format_timestamp(NOW + timedelta(hours=4))
        schedule_store.add(sched_late)

        # Plan with PlanStepRecord carrying order_index, depends_on_step_ids, expected/actual dates.
        step0_created = format_timestamp(NOW - timedelta(hours=3))
        step0_started = format_timestamp(NOW - timedelta(hours=2))
        step0_ended = format_timestamp(NOW - timedelta(hours=1))
        step1_created = format_timestamp(NOW - timedelta(hours=3))
        plan_repo.save_plan(
            PlanRecord(
                plan_id="plan_full_19",
                root_task_id="root_full_19",
                owner_agent_id=scope,
                team_id=TEAM,
                plan_summary="Ship Protocol 1.9 tracking",
                status=PlanStatus.ACTIVE,
                plan_steps=[
                    PlanStepRecord(
                        step_id="step_a",
                        title="Measure baseline",
                        objective="Collect latency numbers.",
                        status=ExecutionPlanItemStatus.COMPLETED,
                        order_index=0,
                        expected_start="2027-01-10",
                        expected_end="2027-01-12",
                        started_at=step0_started,
                        ended_at=step0_ended,
                        created_at=step0_created,
                        updated_at=step0_ended,
                    ),
                    PlanStepRecord(
                        step_id="step_b",
                        title="Roll out fix",
                        objective="Deploy optimization.",
                        status=ExecutionPlanItemStatus.PLANNED,
                        order_index=1,
                        depends_on_step_ids=["step_a"],
                        expected_start="2027-01-13",
                        # expected_end, started_at, ended_at intentionally omitted -> never guessed!
                        created_at=step1_created,
                        updated_at=step1_created,
                    ),
                ],
            )
        )

        # Objective 1: full 1.9 inline fields.
        full_obj = ObjectiveRecord(
            objective_id="obj_full_19",
            owner_agent_id=scope,
            owner_agent_name=LEAD_TYPE,
            team_id=TEAM,
            owner_named_agent_type=LEAD_TYPE,
            owner_canonical_user_id="usr_alice",
            title="Protocol 1.9 Tracked Objective",
            why="Verify all tracking fields travel over objectives.list.",
            desired_outcome="Every tracking field reaches the gateway.",
            status=ObjectiveStatus.ACTIVE,
            horizon=ObjectiveHorizon.LONG_HORIZON,
            priority=ObjectivePriority.HIGH,
            current_plan_id="plan_full_19",
            target_date="2027-03-31",
            needs=[
                ObjectiveNeedRecord(
                    need_id="need_live",
                    from_objective_id="obj_dep_live",
                    what="API schema finalized",
                    needed_by="2027-02-15",
                    state=ObjectiveNeedState.OPEN,
                    updated_at=NOW.isoformat(),
                ),
                ObjectiveNeedRecord(
                    need_id="need_gone",
                    from_objective_id="obj_dep_deleted",
                    what="Old migration artifact",
                    state=ObjectiveNeedState.OPEN,
                    updated_at=NOW.isoformat(),
                ),
            ],
            measurements=[
                ObjectiveMeasurementRecord(
                    measurement_id="meas_p95",
                    name="Checkout p95",
                    unit="ms",
                    target=100.0,
                    better_direction=ObjectiveMeasurementDirection.LOWER,
                    points=[
                        ObjectiveMeasurementPoint(
                            date="2027-01-10", value=120.5, note="Baseline"
                        ),
                        ObjectiveMeasurementPoint(date="2027-01-15", value=98.25),
                    ],
                    updated_at=NOW.isoformat(),
                )
            ],
            proposals=[
                ObjectiveProposalRecord(
                    proposal_id="prop_cache",
                    question="Which cache backend should we roll out?",
                    options=[
                        ObjectiveProposalOption(
                            option_id="opt_a",
                            label="Local LRU",
                            cost="Zero ops",
                            consequence="Per-node warm-up",
                        ),
                        ObjectiveProposalOption(
                            option_id="opt_b",
                            label="Shared Redis",
                            cost="New cluster",
                            consequence="Shared hit rate",
                        ),
                    ],
                    recommended_option_id="opt_a",
                    state=ObjectiveProposalState.OPEN,
                    created_at=NOW.isoformat(),
                    updated_at=NOW.isoformat(),
                )
            ],
            schedule_links=[
                ObjectiveScheduleLink(schedule_id="sched_disabled"),
                ObjectiveScheduleLink(schedule_id="sched_bob_other"),
                ObjectiveScheduleLink(schedule_id="sched_expired"),
                ObjectiveScheduleLink(schedule_id="sched_finishing"),
                ObjectiveScheduleLink(schedule_id="sched_paused_past"),
                ObjectiveScheduleLink(schedule_id="sched_active_early"),
                ObjectiveScheduleLink(schedule_id="sched_active_late"),
            ],
            created_at=format_timestamp(NOW - timedelta(days=5)),
            updated_at=format_timestamp(NOW),
        )
        obj_repo.insert_objective(full_obj)

        # Objective 2: ExecutionPlanItem fallback + satisfied_at + active policy fallback omitted because terminal.
        sat_ts = format_timestamp(NOW - timedelta(minutes=10))
        plan_repo.save_plan(
            PlanRecord(
                plan_id="plan_items_only",
                root_task_id="root_items_only",
                owner_agent_id=scope,
                team_id=TEAM,
                plan_summary="Digest-only plan",
                status=PlanStatus.COMPLETED,
                plan_items=[
                    ExecutionPlanItem(
                        step_id="item_0",
                        title="Draft spec",
                        rationale="Establish baseline",
                        status=ExecutionPlanItemStatus.COMPLETED,
                        expected_start="2027-01-01",
                        expected_end="2027-01-05",
                        started_at=step0_started,
                        ended_at=step0_ended,
                        created_at=step0_created,
                        updated_at=step0_ended,
                    )
                ],
            )
        )
        sat_obj = ObjectiveRecord(
            objective_id="obj_sat_19",
            owner_agent_id=scope,
            owner_agent_name=LEAD_TYPE,
            team_id=TEAM,
            owner_named_agent_type=LEAD_TYPE,
            owner_canonical_user_id="usr_alice",
            title="Satisfied Objective",
            why="Verify satisfied_at and ExecutionPlanItem subgoals.",
            desired_outcome="Done.",
            status=ObjectiveStatus.SATISFIED,
            horizon=ObjectiveHorizon.FINITE,
            current_plan_id="plan_items_only",
            satisfied_at=sat_ts,
            created_at=format_timestamp(NOW - timedelta(days=2)),
            updated_at=format_timestamp(NOW - timedelta(minutes=5)),
        )
        obj_repo.insert_objective(sat_obj)
        pol_sat = _seed_policy(
            work_repo,
            objective_id="obj_sat_19",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveWorkPolicyStatus.ACTIVE,
        )
        pol_sat.next_run_at = format_timestamp(NOW + timedelta(minutes=30))
        work_repo.save_policy(pol_sat)

        # Objective 3: active Objective with policy.next_run_at (no schedule_id) -> uses policy.next_run_at.
        policy_run_ts = format_timestamp(NOW + timedelta(hours=3))
        _seed_objective(
            obj_repo,
            objective_id="obj_policy_only",
            owner_canonical_user_id="usr_alice",
            title="Policy Next Run Only",
            updated_at=NOW - timedelta(minutes=1),
        )
        pol_only = _seed_policy(
            work_repo,
            objective_id="obj_policy_only",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveWorkPolicyStatus.ACTIVE,
        )
        pol_only.next_run_at = policy_run_ts
        work_repo.save_policy(pol_only)

        # Objective 4: full limits -> triggers details_file blob overflow!
        base_day = date(2027, 1, 1)
        max_measurements = [
            ObjectiveMeasurementRecord(
                measurement_id=f"m_max_{m_idx:02d}",
                name=f"Metric {m_idx}",
                unit="ms",
                target=50.0,
                better_direction=ObjectiveMeasurementDirection.LOWER,
                points=[
                    ObjectiveMeasurementPoint(
                        date=(base_day + timedelta(days=d_idx)).isoformat(),
                        value=float(10 + d_idx),
                        note=f"obs {d_idx} " + ("n" * 60),
                    )
                    for d_idx in range(MAX_OBJECTIVE_MEASUREMENT_POINTS)
                ],
                updated_at=NOW.isoformat(),
            )
            for m_idx in range(MAX_OBJECTIVE_MEASUREMENTS)
        ]
        max_needs = [
            ObjectiveNeedRecord(
                need_id=f"n_max_{n_idx:02d}",
                from_objective_id="obj_dep_live",
                what=f"Deliverable {n_idx} " + ("w" * 120),
                needed_by="2027-06-01",
                updated_at=NOW.isoformat(),
            )
            for n_idx in range(MAX_OBJECTIVE_NEEDS)
        ]
        max_proposals = [
            ObjectiveProposalRecord(
                proposal_id=f"p_max_{p_idx:02d}",
                question=f"Choice {p_idx}? " + ("q" * 120),
                options=[
                    ObjectiveProposalOption(
                        option_id=f"o_{o_idx}",
                        label=f"Option {o_idx}",
                        cost="c" * 120,
                        consequence="k" * 120,
                    )
                    for o_idx in range(4)
                ],
                recommended_option_id="o_0",
                created_at=NOW.isoformat(),
                updated_at=NOW.isoformat(),
            )
            for p_idx in range(MAX_OBJECTIVE_PROPOSALS)
        ]
        overflow_obj = ObjectiveRecord(
            objective_id="obj_max_blob",
            owner_agent_id=scope,
            owner_agent_name=LEAD_TYPE,
            team_id=TEAM,
            owner_named_agent_type=LEAD_TYPE,
            owner_canonical_user_id="usr_alice",
            title="Maxed Objective Overflow",
            why="Verify blob overflow keeps scalars inline and full tracking in details_file.",
            desired_outcome="Preserve all bounded fields.",
            progress_summary="x" * (INLINE_TEXT_MAX_CHARS + 50),
            status=ObjectiveStatus.ACTIVE,
            horizon=ObjectiveHorizon.LONG_HORIZON,
            target_date="2027-12-31",
            needs=max_needs,
            measurements=max_measurements,
            proposals=max_proposals,
            schedule_links=[ObjectiveScheduleLink(schedule_id="sched_active_early")],
            created_at=format_timestamp(NOW - timedelta(days=1)),
            updated_at=format_timestamp(NOW + timedelta(seconds=5)),
        )
        obj_repo.insert_objective(overflow_obj)

        async def _run() -> None:
            reply = await ops.handle(
                env["verify_cmd"](
                    "objectives.list",
                    {"request_id": "req_19_list", "offset": 0, "limit": 20, "include_closed": True},
                    person_ref=env["alice_ref"],
                )
            )
            assert reply["outcome"] == "ok"
            by_id = {item["objective_id"]: item for item in reply["objectives"]}

            # 1. Full inline 1.9 Objective.
            w1 = by_id["obj_full_19"]
            assert "details_file" not in w1
            assert w1["target_date"] == "2027-03-31"
            assert w1["next_scheduled_run"] == expected_next_run
            assert "satisfied_at" not in w1
            needs_by_id = {n["need_id"]: n for n in w1["needs"]}
            assert needs_by_id["need_live"]["from_objective_id"] == "obj_dep_live"
            assert needs_by_id["need_live"]["needed_by"] == "2027-02-15"
            assert "target_missing" not in needs_by_id["need_live"]
            assert needs_by_id["need_gone"]["from_objective_id"] == "obj_dep_deleted"
            assert needs_by_id["need_gone"]["target_missing"] is True

            assert len(w1["measurements"]) == 1
            m0 = w1["measurements"][0]
            assert m0["target"] == "100"
            assert m0["points"] == [
                {"date": "2027-01-10", "value": "120.5", "note": "Baseline"},
                {"date": "2027-01-15", "value": "98.25"},
            ]

            assert len(w1["proposals"]) == 1
            assert w1["proposals"][0]["recommended_option_id"] == "opt_a"

            assert len(w1["subgoals"]) == 2
            sg0, sg1 = w1["subgoals"]
            assert sg0["order_index"] == 0
            assert "depends_on_step_ids" not in sg0
            assert sg0["expected_start"] == "2027-01-10"
            assert sg0["expected_end"] == "2027-01-12"
            assert sg0["started_at"] == step0_started
            assert sg0["ended_at"] == step0_ended
            assert sg0["created_at"] == step0_created
            assert sg1["order_index"] == 1
            assert sg1["depends_on_step_ids"] == ["step_a"]
            assert sg1["expected_start"] == "2027-01-13"
            assert "expected_end" not in sg1
            assert "started_at" not in sg1
            assert "ended_at" not in sg1

            # 2. Satisfied Objective with ExecutionPlanItem fallback: satisfied_at set, next_scheduled_run omitted, no empty tracking lists.
            w2 = by_id["obj_sat_19"]
            assert w2["satisfied_at"] == sat_ts
            assert "next_scheduled_run" not in w2
            assert "target_date" not in w2
            assert "needs" not in w2
            assert "measurements" not in w2
            assert "proposals" not in w2
            assert w2["subgoals"][0]["order_index"] == 0
            assert w2["subgoals"][0]["expected_start"] == "2027-01-01"
            assert w2["subgoals"][0]["expected_end"] == "2027-01-05"
            assert w2["subgoals"][0]["started_at"] == step0_started
            assert w2["subgoals"][0]["ended_at"] == step0_ended

            # 3. Active policy-only next_run_at fallback.
            w3 = by_id["obj_policy_only"]
            assert w3["next_scheduled_run"] == policy_run_ts

            # 4. Maxed Objective overflows cleanly to details_file with scalar fields inline and complete collections in blob.
            w4 = by_id["obj_max_blob"]
            assert "details_file" in w4
            assert w4["target_date"] == "2027-12-31"
            assert w4["next_scheduled_run"] == expected_next_run
            assert "measurements" not in w4
            assert "needs" not in w4
            assert "proposals" not in w4
            blob_bytes = await blobs.get(w4["details_file"])
            blob_payload = json.loads(blob_bytes.decode("utf-8"))
            assert blob_payload["target_date"] == "2027-12-31"
            assert blob_payload["next_scheduled_run"] == expected_next_run
            assert len(blob_payload["needs"]) == MAX_OBJECTIVE_NEEDS
            assert len(blob_payload["measurements"]) == MAX_OBJECTIVE_MEASUREMENTS
            assert len(blob_payload["measurements"][0]["points"]) == MAX_OBJECTIVE_MEASUREMENT_POINTS
            assert len(blob_payload["proposals"]) == MAX_OBJECTIVE_PROPOSALS

        asyncio.run(_run())


def test_c01_activate_plan_set_step_dates_flows_to_objectives_list(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01 end-to-end: activate_plan_execution -> objective_tracking(set_step_dates) while running -> objectives.list returns updated step dates and order."""

    import logging
    from custom_agents.agent_runtime_state import (
        AgentPendingWorkState,
        AgentStoreRegistry,
        AgentTurnExecutionState,
    )
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.enums import RequesterType
    from custom_tools.providers.objectives import (
        activate_plan_execution,
        create_objective,
        objective_tracking,
    )
    from tests.broker_access_support import signed_task_token
    from tests.change_approval_support import use_signed_contexts
    from tests.task_work_support import bind_task, set_agent_ref
    from tests.tool_result_support import tool_json

    use_signed_contexts(monkeypatch)
    with backend_storage("sqlite", tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]

        manager = TaskManager(
            db_path=storage.sqlite_path,
            logger=logging.getLogger("test_c01_e2e"),
            storage_settings=storage,
        )
        manager.set_owner_identity(
            agent_id="lead_live_1",
            agent_name=LEAD_TYPE,
            team_id=TEAM,
            named_agent_type=LEAD_TYPE,
        )
        root_task = Task(
            task_id="task_c01_root",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Track plan step dates end to end.",
        )
        root_header = MessageHeader(
            from_agent_id="user",
            response_routing_key="user_queue",
            agent_signature="",
        )
        root_meta = MessageMeta(
            from_agent_name="user",
            conversation_id="conv_c01",
            requester_type=RequesterType.USER_REQUESTER,
            gateway_context=GatewayContext(
                channel="web",
                canonical_user_id="usr_alice",
                session_key="web:usr_alice",
                team_id=TEAM,
                task_context=signed_task_token(
                    "usr_alice", team_id=TEAM, roles=("owner",), root_task_id="task_c01_root"
                ),
            ),
        )
        assert manager.add_task(
            root_task, root_header, root_meta, owner_person_id="usr_alice"
        )
        manager.task_state.current_in_progress_task_id = "task_c01_root"
        bind_task("task_c01_root")
        fake_agent = SimpleNamespace(
            task_manager=manager,
            name=LEAD_TYPE,
            id="lead_live_1",
            named_agent_type=LEAD_TYPE,
            team_id=TEAM,
            authorization_config={"enabled": False},
            logger=logging.getLogger("test_c01_e2e"),
            stores=AgentStoreRegistry(),
            pending_work=AgentPendingWorkState(
                scheduler_wake=type("FakeWake", (), {"set": lambda self: None})(),
            ),
            turn_execution=AgentTurnExecutionState(),
        )
        set_agent_ref(fake_agent)
        try:
            created = tool_json(
                create_objective(
                    title="End-to-end Step Dates",
                    desired_outcome="Show updated step dates in objectives.list",
                    why="Verify C01 end to end.",
                    task_id="task_c01_root",
                    creation_mode="promote_task",
                    target_date="2027-04-30",
                )
            )
            obj_id = created["objective_id"]
            activated = tool_json(
                activate_plan_execution(
                    steps_json=json.dumps(
                        [
                            {
                                "title": "Step One",
                                "objective": "First phase.",
                                "expected_start": "2027-04-01",
                                "expected_end": "2027-04-10",
                            },
                            {
                                "title": "Step Two",
                                "objective": "Second phase.",
                                "depends_on_step_indices": [0],
                            },
                        ]
                    ),
                    final_review=False,
                )
            )
            assert activated["plan_execution_started"] is True

            ver = compute_objective_version(
                manager.objective_coordinator.get_objective(obj_id)
            )
            updated = tool_json(
                objective_tracking(
                    action="set_step_dates",
                    expected_version=ver,
                    objective_id=obj_id,
                    data_json=json.dumps(
                        {"step_order": 0, "expected_end": "2027-04-15"}
                    ),
                )
            )
            assert updated["step"]["expected_end"] == "2027-04-15"
            step0_id = updated["step"]["step_id"]
        finally:
            bind_task(None)
            set_agent_ref(None)

        async def _run() -> None:
            reply = await ops.handle(
                env["verify_cmd"](
                    "objectives.list",
                    {"request_id": "req_c01_e2e", "offset": 0, "limit": 20, "include_closed": True},
                    person_ref=env["alice_ref"],
                )
            )
            assert reply["outcome"] == "ok"
            listed = next(o for o in reply["objectives"] if o["objective_id"] == obj_id)
            assert listed["target_date"] == "2027-04-30"
            assert len(listed["subgoals"]) == 2
            sg0, sg1 = listed["subgoals"]
            assert sg0["step_id"] == step0_id
            assert sg0["order_index"] == 0
            assert sg0["expected_start"] == "2027-04-01"
            assert sg0["expected_end"] == "2027-04-15"
            assert "started_at" not in sg0
            assert sg1["order_index"] == 1
            assert sg1["depends_on_step_ids"] == [step0_id]
            assert "expected_start" not in sg1
            assert "expected_end" not in sg1

        asyncio.run(_run())


def test_c34_next_scheduled_run_skips_inactive_work_sessions_and_keeps_ordinary_unmanaged(
    tmp_path: Path,
) -> None:
    """C34: Paused Objectives or disabled work policies never announce skipped work-session runs; ordinary unmanaged schedules still report."""

    from custom_messages.enums import ScheduleManagementClass, SystemScheduleKind
    from custom_messages.records.objectives import ObjectiveScheduleLink

    with backend_storage("sqlite", tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]
        work_repo = env["work_repo"]
        schedule_store = env["schedule_store"]

        work_fire_ts = format_timestamp(NOW + timedelta(hours=1))
        ordinary_fire_ts = format_timestamp(NOW + timedelta(hours=3))

        # 1. Active Objective with a real OBJECTIVE_WORK_SESSION schedule linked with managed_by_objective=False.
        ws_sched = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_work_pause",
            owner_id="usr_alice",
            objective_id="obj_pause_work",
            enabled=True,
        )
        ws_sched.management_class = ScheduleManagementClass.SYSTEM
        ws_sched.system_schedule_kind = SystemScheduleKind.OBJECTIVE_WORK_SESSION
        ws_sched.next_fire_at = work_fire_ts
        schedule_store.add(ws_sched)

        _seed_objective(
            obj_repo,
            objective_id="obj_pause_work",
            owner_canonical_user_id="usr_alice",
            title="Paused Work Session Objective",
            schedule_links=[
                ObjectiveScheduleLink(
                    schedule_id="sched_work_pause", managed_by_objective=False
                )
            ],
            updated_at=NOW,
        )
        ws_policy = _seed_policy(
            work_repo,
            objective_id="obj_pause_work",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveWorkPolicyStatus.ACTIVE,
        )
        ws_policy.schedule_id = "sched_work_pause"
        ws_policy.next_run_at = work_fire_ts
        work_repo.save_policy(ws_policy)

        # 2. Active Objective whose work policy was turned off (disabled), while its work-session schedule stays enabled.
        ws_sched_off = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_work_policy_off",
            owner_id="usr_alice",
            objective_id="obj_policy_disabled",
            enabled=True,
        )
        ws_sched_off.management_class = ScheduleManagementClass.SYSTEM
        ws_sched_off.system_schedule_kind = SystemScheduleKind.OBJECTIVE_WORK_SESSION
        ws_sched_off.next_fire_at = work_fire_ts
        schedule_store.add(ws_sched_off)

        _seed_objective(
            obj_repo,
            objective_id="obj_policy_disabled",
            owner_canonical_user_id="usr_alice",
            title="Active Objective With Disabled Policy",
            schedule_links=[
                ObjectiveScheduleLink(
                    schedule_id="sched_work_policy_off", managed_by_objective=False
                )
            ],
            updated_at=NOW - timedelta(seconds=1),
        )
        off_policy = _seed_policy(
            work_repo,
            objective_id="obj_policy_disabled",
            owner_canonical_user_id="usr_alice",
            status=ObjectiveWorkPolicyStatus.DISABLED,
        )
        off_policy.schedule_id = "sched_work_policy_off"
        off_policy.next_run_at = work_fire_ts
        work_repo.save_policy(off_policy)

        # 3. Paused Objective with an ordinary unmanaged schedule -> still fires, so next_scheduled_run stays present.
        ord_sched = _seed_objective_schedule(
            schedule_store,
            schedule_id="sched_ordinary_unmanaged",
            owner_id="usr_alice",
            objective_id="obj_paused_ordinary",
            enabled=True,
        )
        ord_sched.next_fire_at = ordinary_fire_ts
        schedule_store.add(ord_sched)

        _seed_objective(
            obj_repo,
            objective_id="obj_paused_ordinary",
            owner_canonical_user_id="usr_alice",
            title="Paused Objective With Ordinary Unmanaged Schedule",
            status=ObjectiveStatus.PAUSED,
            schedule_links=[
                ObjectiveScheduleLink(
                    schedule_id="sched_ordinary_unmanaged", managed_by_objective=False
                )
            ],
            updated_at=NOW - timedelta(seconds=2),
        )

        async def _run() -> None:
            # Before pausing: active Objective + active policy reports work_fire_ts;
            # active Objective + disabled policy omits next_scheduled_run;
            # paused Objective + ordinary unmanaged schedule reports ordinary_fire_ts.
            before = await ops.handle(
                env["verify_cmd"](
                    "objectives.list",
                    {"request_id": "req_c34_before", "offset": 0, "limit": 20, "include_closed": True},
                    person_ref=env["alice_ref"],
                )
            )
            assert before["outcome"] == "ok"
            by_id = {o["objective_id"]: o for o in before["objectives"]}
            assert by_id["obj_pause_work"]["next_scheduled_run"] == work_fire_ts
            assert "next_scheduled_run" not in by_id["obj_policy_disabled"]
            assert by_id["obj_paused_ordinary"]["next_scheduled_run"] == ordinary_fire_ts

            # Send the real objectives.pause command against obj_pause_work.
            seen_ver = by_id["obj_pause_work"]["seen_version"]
            pause_reply = await ops.handle(
                env["verify_cmd"](
                    "objectives.pause",
                    {
                        "request_id": "req_c34_pause",
                        "objective_id": "obj_pause_work",
                        "seen_version": seen_ver,
                    },
                    person_ref=env["alice_ref"],
                )
            )
            assert pause_reply["outcome"] == "ok"
            assert pause_reply.get("incomplete", []) == []

            # The work-session schedule itself remains enabled (managed_by_objective=False),
            # while the policy is disabled and the Objective is paused.
            stored_sched = schedule_store.get_scheduled_message("sched_work_pause")
            assert stored_sched is not None and stored_sched.enabled is True

            after = await ops.handle(
                env["verify_cmd"](
                    "objectives.list",
                    {"request_id": "req_c34_after", "offset": 0, "limit": 20, "include_closed": True},
                    person_ref=env["alice_ref"],
                )
            )
            assert after["outcome"] == "ok"
            after_by_id = {o["objective_id"]: o for o in after["objectives"]}
            paused_row = after_by_id["obj_pause_work"]
            assert paused_row["status"] == "paused"
            assert paused_row["work_policy_status"] == "disabled"
            assert "next_scheduled_run" not in paused_row

        asyncio.run(_run())


def test_c35_need_target_read_failure_omits_target_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """C35: A transient need-target read error logs an error and omits target_missing instead of claiming deletion."""

    import logging
    import sqlite3
    from custom_messages.records.objectives import ObjectiveNeedRecord

    with backend_storage("sqlite", tmp_path) as storage:
        env = _objective_env(storage, tmp_path)
        ops: ObjectiveOperations = env["obj_ops"]
        obj_repo = env["obj_repo"]

        _seed_objective(
            obj_repo,
            objective_id="obj_dep_locked",
            owner_canonical_user_id="usr_alice",
            title="Live Dependency",
            updated_at=NOW - timedelta(hours=2),
        )
        scope = manager_durable_scope_id(
            team_id=TEAM,
            named_agent_type=LEAD_TYPE,
            fallback_agent_id=None,
        )
        # Two Objectives on the same page both depend on obj_dep_locked (and obj_a also depends on obj_dep_truly_gone).
        for oid, needs in (
            (
                "obj_need_a",
                [
                    ObjectiveNeedRecord(
                        need_id="need_locked_a",
                        from_objective_id="obj_dep_locked",
                        what="Wait on locked read",
                        updated_at=NOW.isoformat(),
                    ),
                    ObjectiveNeedRecord(
                        need_id="need_gone_a",
                        from_objective_id="obj_dep_truly_gone",
                        what="Wait on missing objective",
                        updated_at=NOW.isoformat(),
                    ),
                ],
            ),
            (
                "obj_need_b",
                [
                    ObjectiveNeedRecord(
                        need_id="need_locked_b",
                        from_objective_id="obj_dep_locked",
                        what="Also wait on locked read",
                        updated_at=NOW.isoformat(),
                    ),
                ],
            ),
        ):
            obj_repo.insert_objective(
                ObjectiveRecord(
                    objective_id=oid,
                    owner_agent_id=scope,
                    owner_agent_name=LEAD_TYPE,
                    team_id=TEAM,
                    owner_named_agent_type=LEAD_TYPE,
                    owner_canonical_user_id="usr_alice",
                    title=f"Consumer {oid}",
                    why="Verify read failure handling.",
                    desired_outcome="Done.",
                    status=ObjectiveStatus.ACTIVE,
                    horizon=ObjectiveHorizon.FINITE,
                    needs=needs,
                    created_at=format_timestamp(NOW - timedelta(minutes=5)),
                    updated_at=format_timestamp(NOW),
                )
            )

        real_get_for_user = obj_repo.get_objective_for_user
        # Evict obj_dep_locked from the initial page by limiting to the two newest Objectives (limit=2)
        # so _resolve_missing_need_targets must look up obj_dep_locked through get_objective_for_user.
        def _flaky_get_for_user(objective_id: str, **kwargs: Any) -> Any:
            if objective_id == "obj_dep_locked":
                raise sqlite3.OperationalError("database is locked")
            return real_get_for_user(objective_id, **kwargs)

        monkeypatch.setattr(obj_repo, "get_objective_for_user", _flaky_get_for_user)

        async def _run() -> None:
            with caplog.at_level(logging.ERROR):
                reply = await ops.handle(
                    env["verify_cmd"](
                        "objectives.list",
                        {"request_id": "req_c35_locked", "offset": 0, "limit": 2, "include_closed": True},
                        person_ref=env["alice_ref"],
                    )
                )
            assert reply["outcome"] == "ok"
            by_id = {o["objective_id"]: o for o in reply["objectives"]}
            assert set(by_id.keys()) == {"obj_need_a", "obj_need_b"}

            needs_a = {n["need_id"]: n for n in by_id["obj_need_a"]["needs"]}
            assert "target_missing" not in needs_a["need_locked_a"]
            assert needs_a["need_gone_a"]["target_missing"] is True

            needs_b = {n["need_id"]: n for n in by_id["obj_need_b"]["needs"]}
            assert "target_missing" not in needs_b["need_locked_b"]
            assert any("team_objective_need_target_read_failed" in r.message for r in caplog.records)

        asyncio.run(_run())
