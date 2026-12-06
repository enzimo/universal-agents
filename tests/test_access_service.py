"""The access decision service against the real Cedar evaluator and SQLite.

Ported from the access-model lab (ua-architecture research 2026-09-23): the
gog and Portainer examples, the agent-plus-person check, hand-down rules,
cascading revocation, one-time and task grants, blocks, the platform
guardrail, tool sets, and failures that deny.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import (
    UNCONFINED_EXECUTION_OPERATION,
    UNCONFINED_EXECUTION_TOOL_ID,
    AccessService,
    FolderCheck,
    HandDownRefused,
    OperationCheck,
)
from access_control.entities import AGENT_ROLE_SYSTEM, AgentPrincipal, PersonPrincipal, schedule_subject
from custom_messages.contracts.access_v2 import (
    OperationResolutionV1,
    AccessLevel,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import AccessRepository, AccessStoreConflict, GrantUseScope, HeldUseMatch
from storage.config import resolve_storage_settings

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team_ua"
READ, WRITE, FULL = AccessLevel.READ, AccessLevel.WRITE, AccessLevel.FULL

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

ALICE = PersonPrincipal("alice", TEAM, ("owner",))
BOB = PersonPrincipal("bob", TEAM, ("member",))
LEAD = AgentPrincipal("agent_lead", "TeamArchitect", "team_lead", TEAM)
BOA = AgentPrincipal("agent_boa", "BackgroundOperationsAgent", "worker", TEAM)
BOA_TYPE = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/BackgroundOperationsAgent")
LEAD_TYPE = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect")
GOOGLE = TargetRefV1(kind=TargetKind.TOOL, id="cli:google")
PORTAINER = TargetRefV1(kind=TargetKind.TOOL, id="http:portainer")


class Clock:
    def __init__(self) -> None:
        self.now = datetime(2026, 9, 24, 12, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.now


@pytest.fixture
def world(tmp_path):
    tools = tmp_path / "instance" / "control" / "access" / "tools"
    tools.mkdir(parents=True)
    (tools / "portainer.yaml").write_text(
        "tools:\n"
        "  - tool_id: http:portainer\n"
        "    display_name: Portainer\n"
        "    account: linked_credential\n"
        "    hosts: [portainer.example.test]\n"
        "    routes:\n"
        "      - {name: stacks.restart, method: POST, path: '/api/stacks/{id}/restart', level: write}\n",
        encoding="utf-8",
    )
    catalog = load_catalog(tmp_path / "instance")
    store = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    cedar = CedarAccessClient(binary=str(BINARY))
    clock = Clock()
    service = AccessService(store=store, catalog=catalog, cedar=cedar, team_id=TEAM, clock=clock)
    yield service, clock
    cedar.close()


def spec(subject, target, level, *, grant_id: str = "new", **fields) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=TEAM,
        subject=subject,
        target=target,
        level=level,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id="placeholder"),
        created_at_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
        **fields,
    )


def gog(service, argv):
    return service.catalog.resolve_broker_action("google", "gog.exec", {"argv": argv})


def portainer(service, method, path):
    return service.catalog.resolve_http(method, f"https://portainer.example.test{path}")


def allowed(service, agent, person, resolution, task="task-1"):
    return service.decide(agent=agent, person=person, resolution=resolution, task_id=task).allowed


def test_gog_example_hand_down_and_cascading_revocation(world):
    service, _clock = world
    lead_grant = service.grant_by_person(
        ALICE, spec(LEAD_TYPE, GOOGLE, FULL, delegation_depth=1, delegation_mode=DelegationMode.AUTOMATIC)
    )
    boa_grant = service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, WRITE), task_id="task-1")

    assert boa_grant.status is GrantStatus.ACTIVE
    assert boa_grant.parent_grant_id == lead_grant.grant_id
    assert allowed(service, BOA, ALICE, gog(service, ["gmail", "messages", "search", "x"]))
    assert allowed(service, BOA, ALICE, gog(service, ["gmail", "send", "--to", "a@b.c"]))
    denied = service.decide(agent=BOA, person=ALICE, resolution=gog(service, ["drive", "delete", "id"]), task_id="t")
    assert not denied.allowed
    assert "full access to Google Workspace" in denied.reason

    service.revoke(lead_grant.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id="alice"))
    assert not allowed(service, BOA, ALICE, gog(service, ["gmail", "search", "x"]))
    assert service.store.get(boa_grant.grant_id).status is GrantStatus.REVOKED

    # Granting TeamLead again does not revive the old child.
    service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, FULL, delegation_depth=1))
    assert not allowed(service, BOA, ALICE, gog(service, ["gmail", "search", "x"]))


def test_agents_never_exceed_their_person(world):
    service, _clock = world
    service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, WRITE))
    service.grant_by_person(ALICE, spec(BOA_TYPE, GOOGLE, WRITE))
    restart = portainer(service, "POST", "/api/stacks/3/restart")

    assert allowed(service, BOA, ALICE, restart)
    # Bob is a member without Portainer access: his tasks cannot use it.
    assert not allowed(service, BOA, BOB, restart)
    # A personal login is Bob's own on the person side.
    assert allowed(service, BOA, BOB, gog(service, ["gmail", "search", "x"]))
    # Giving the member role read access lets Bob's tasks read, not change.
    service.grant_by_person(ALICE, spec(SubjectRefV1(kind=SubjectKind.ROLE, id=f"{TEAM}/member"), PORTAINER, READ))
    assert allowed(service, BOA, BOB, portainer(service, "GET", "/api/stacks"))
    assert not allowed(service, BOA, BOB, restart)


def test_members_cannot_give_team_tools_and_nobody_exceeds_their_authority(world):
    service, _clock = world

    # Members authorize agents only for their own work, and only with what they hold.
    with pytest.raises(HandDownRefused, match="Only an administrator"):
        service.grant_by_person(BOB, spec(BOA_TYPE, PORTAINER, READ))
    with pytest.raises(HandDownRefused, match="beyond your own authority"):
        service.grant_by_person(BOB, spec(LEAD_TYPE, PORTAINER, READ, for_person_id="bob"))
    # Workers keep no lasting access for a person's work ("access follows the work").
    with pytest.raises(HandDownRefused, match="Workers keep no lasting access"):
        service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, READ, for_person_id="alice"))
    # With no delegable grant, TeamLead cannot hand anything down.
    with pytest.raises(HandDownRefused, match="holds no"):
        service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, READ), task_id="t")


@pytest.mark.parametrize(
    ("child_fields", "problem"),
    [
        # Rule 1 already refuses it: TeamLead holds no full access to hand on.
        ({"level": FULL}, "level|holds no full"),
        ({"delegation_depth": 1}, "delegation_depth"),
        ({"lifetime": GrantLifetime.UNTIL_REVOKED}, "lifetime|expiry"),
    ],
)
def test_hand_downs_only_narrow(world, child_fields, problem):
    service, clock = world
    service.grant_by_person(
        ALICE,
        spec(
            LEAD_TYPE,
            GOOGLE,
            WRITE,
            delegation_depth=1,
            lifetime=GrantLifetime.UNTIL,
            expires_at_utc=clock.now + timedelta(days=1),
        ),
    )
    fields = {"lifetime": GrantLifetime.UNTIL, "expires_at_utc": clock.now + timedelta(hours=1), **child_fields}
    level = fields.pop("level", READ)

    with pytest.raises(HandDownRefused, match=problem):
        service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, level, **fields), task_id="t")


def test_self_one_time_and_recipient_rules(world):
    service, _clock = world
    service.grant_by_person(
        ALICE,
        spec(LEAD_TYPE, GOOGLE, FULL, delegation_depth=1, delegate_to=(SubjectRefV1(kind=SubjectKind.ROLE, id=f"{TEAM}/worker"),)),
    )

    with pytest.raises(HandDownRefused, match="themselves"):
        service.hand_down(LEAD, spec(LEAD_TYPE, GOOGLE, READ), task_id="t")
    other_lead = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect2")
    service.agent_role_of = lambda agent_type: "team_lead" if agent_type.startswith("TeamArchitect") else "worker"
    with pytest.raises(HandDownRefused, match="recipient"):
        service.hand_down(LEAD, spec(other_lead, GOOGLE, READ), task_id="t")
    assert service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, READ), task_id="t").status is GrantStatus.ACTIVE


def test_ask_owner_hand_downs_wait_for_the_approver(world):
    service, _clock = world
    service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, WRITE, delegation_depth=1, delegation_mode=DelegationMode.ASK_OWNER))
    child = service.hand_down(LEAD, spec(BOA_TYPE, PORTAINER, WRITE), task_id="t")

    assert child.status is GrantStatus.PENDING
    assert not allowed(service, BOA, ALICE, portainer(service, "POST", "/api/stacks/1/restart"))
    with pytest.raises(HandDownRefused, match="approver"):
        service.approve_pending(BOB, child.grant_id)
    service.approve_pending(ALICE, child.grant_id)
    assert allowed(service, BOA, ALICE, portainer(service, "POST", "/api/stacks/1/restart"))


def test_one_time_task_and_expiring_grants(world):
    service, clock = world
    once = service.grant_by_person(
        ALICE, spec(BOA_TYPE, PORTAINER, WRITE, lifetime=GrantLifetime.ONE_TIME, task_id="task-1", uses_remaining=1)
    )
    restart = portainer(service, "POST", "/api/stacks/1/restart")

    first = service.decide(agent=BOA, person=ALICE, resolution=restart, task_id="task-1")
    assert first.allowed and first.consumed_grant_ids == (once.grant_id,)
    assert not allowed(service, BOA, ALICE, restart, task="task-1")

    service.grant_by_person(ALICE, spec(BOA_TYPE, GOOGLE, READ, lifetime=GrantLifetime.TASK, task_id="task-2"))
    assert allowed(service, BOA, ALICE, gog(service, ["gmail", "search", "x"]), task="task-2")
    assert not allowed(service, BOA, ALICE, gog(service, ["gmail", "search", "x"]), task="task-3")

    service.grant_by_person(
        ALICE, spec(BOA_TYPE, PORTAINER, READ, lifetime=GrantLifetime.UNTIL, expires_at_utc=clock.now + timedelta(minutes=5))
    )
    assert allowed(service, BOA, ALICE, portainer(service, "GET", "/api/stacks"))
    clock.now += timedelta(minutes=6)
    assert not allowed(service, BOA, ALICE, portainer(service, "GET", "/api/stacks"))


def test_ending_a_task_ends_its_grants_and_their_hand_downs_only(world):
    service, _clock = world
    lead_task = service.grant_by_person(
        ALICE, spec(LEAD_TYPE, GOOGLE, WRITE, lifetime=GrantLifetime.TASK, task_id="task-1", delegation_depth=1)
    )
    handed = service.hand_down(
        LEAD, spec(BOA_TYPE, GOOGLE, READ, lifetime=GrantLifetime.TASK, task_id="task-1"), task_id="task-1"
    )
    other_task = service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, READ, lifetime=GrantLifetime.TASK, task_id="task-2"))
    lasting = service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, WRITE))

    assert sorted(service.end_task_grants(["task-1"])) == sorted([lead_task.grant_id, handed.grant_id])

    assert service.store.get(lead_task.grant_id).status is GrantStatus.REVOKED
    assert service.store.get(handed.grant_id).status is GrantStatus.REVOKED
    assert service.store.get(other_task.grant_id).status is GrantStatus.ACTIVE
    assert service.store.get(lasting.grant_id).status is GrantStatus.ACTIVE
    events = {event.grant_id: event for event in service.store.events(TEAM) if event.kind == "grant_revoked"}
    assert events[lead_task.grant_id].detail == {"ended_with_task": "task-1"}
    assert events[handed.grant_id].detail in ({"ended_with_task": "task-1"}, {"cascade_from": lead_task.grant_id})
    assert service.end_task_grants(["task-1"]) == [], "ending again changes nothing"


def test_broader_access_replaces_narrower_and_keeps_what_was_handed_on(world):
    service, _clock = world
    narrow = service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, WRITE, delegation_depth=1))
    handed = service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, READ), task_id="task-1")
    assert handed.parent_grant_id == narrow.grant_id

    broad = service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, FULL, delegation_depth=1))

    assert service.store.get(narrow.grant_id).status is GrantStatus.REVOKED
    moved = service.store.get(handed.grant_id)
    assert moved.status is GrantStatus.ACTIVE and moved.parent_grant_id == broad.grant_id
    assert allowed(service, BOA, ALICE, gog(service, ["gmail", "search", "x"]))
    kinds = {(event.kind, event.grant_id): event.detail for event in service.store.events(TEAM)}
    assert kinds[("grant_revoked", narrow.grant_id)] == {"replaced_by": broad.grant_id}
    assert kinds[("grant_moved", handed.grant_id)] == {"from_parent": narrow.grant_id, "to_parent": broad.grant_id}
    # Removing the broader grant still ends what was handed on from it.
    service.revoke_by_person(ALICE, broad.grant_id)
    assert service.store.get(handed.grant_id).status is GrantStatus.REVOKED


def test_access_already_covered_adds_nothing(world):
    service, _clock = world
    full = service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, FULL))

    again = service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, READ, lifetime=GrantLifetime.TASK, task_id="task-1"))

    assert again.grant_id == full.grant_id
    assert [grant.grant_id for grant in service.store.for_subjects(TEAM, [LEAD_TYPE])] == [full.grant_id]


def test_remove_takes_the_whole_entry_including_a_step_up_for_one_task(world):
    service, _clock = world
    lasting = service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, WRITE, for_person_id="alice"))
    step_up = service.grant_by_person(
        ALICE, spec(LEAD_TYPE, GOOGLE, FULL, lifetime=GrantLifetime.TASK, task_id="task-1", for_person_id="alice")
    )
    other_tool = service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, READ, for_person_id="alice"))
    assert {grant.grant_id for grant in service.entry_grants(lasting)} == {lasting.grant_id, step_up.grant_id}
    drive_delete = gog(service, ["drive", "delete", "id"])
    assert allowed(service, LEAD, ALICE, drive_delete, task="task-1"), "the step-up works in its task"
    assert not allowed(service, LEAD, ALICE, drive_delete, task="task-2")

    revoked = service.revoke_by_person(ALICE, lasting.grant_id)

    assert set(revoked) == {lasting.grant_id, step_up.grant_id}
    assert not allowed(service, LEAD, ALICE, gog(service, ["gmail", "search", "x"]), task="task-1")
    assert service.store.get(other_tool.grant_id).status is GrantStatus.ACTIVE, "other tools stay"


def test_a_person_removes_every_part_serving_their_work_whoever_gave_it(world):
    service, _clock = world
    # Bob's own-work grant, and an administrator's grant for Bob's work on the same tool.
    service.grant_by_person(ALICE, spec(SubjectRefV1(kind=SubjectKind.USER, id="bob"), PORTAINER, READ))
    bobs = service.grant_by_person(BOB, spec(LEAD_TYPE, PORTAINER, READ, for_person_id="bob"))
    admins = service.grant_by_person(
        ALICE, spec(LEAD_TYPE, PORTAINER, WRITE, lifetime=GrantLifetime.TASK, task_id="task-1", for_person_id="bob")
    )
    assert admins.grant_id != bobs.grant_id

    # Bob may always remove what serves his own work, so the whole entry goes.
    assert set(service.revoke_by_person(BOB, bobs.grant_id)) == {bobs.grant_id, admins.grant_id}


def test_an_approved_hand_down_joins_the_entry(world):
    service, _clock = world
    service.grant_by_person(
        ALICE, spec(LEAD_TYPE, GOOGLE, FULL, delegation_depth=1, delegation_mode=DelegationMode.ASK_OWNER)
    )
    narrow = service.grant_by_person(ALICE, spec(BOA_TYPE, GOOGLE, READ))
    waiting = service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, WRITE), task_id="task-1")
    assert waiting.status is GrantStatus.PENDING
    assert service.store.get(narrow.grant_id).status is GrantStatus.ACTIVE, "a waiting hand-down replaces nothing"

    approved = service.approve_pending(ALICE, waiting.grant_id)

    assert approved.status is GrantStatus.ACTIVE
    assert service.store.get(narrow.grant_id).status is GrantStatus.REVOKED
    # A second waiting hand-down that the approved one already covers is not needed.
    covered = service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, READ), task_id="task-1")
    assert service.approve_pending(ALICE, covered.grant_id).grant_id == waiting.grant_id
    assert service.store.get(covered.grant_id).status is GrantStatus.DENIED


def test_lowering_access_in_one_change_removes_the_old_grant_and_keeps_the_new(world):
    # An approved proposal that removes full access and gives read in the same change.
    service, clock = world
    full = service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, FULL))
    lower = spec(BOA_TYPE, PORTAINER, READ).model_copy(update={"grant_id": "grant_lower", "created_at_utc": clock()})

    without_ending = service.plan_grants([lower])
    assert without_ending.covered["grant_lower"].grant_id == full.grant_id, "full would hide the lower grant"
    plan = service.plan_grants([lower], ending=[full.grant_id])

    assert [grant.grant_id for grant in plan.new] == ["grant_lower"] and plan.replaced == {}
    service.store.apply_together(
        TEAM, plan=lambda: service.plan_grants([lower], ending=[full.grant_id]), revoke_ids=[full.grant_id],
        actor=SubjectRefV1(kind=SubjectKind.USER, id="alice"), at=clock(),
    )
    assert service.store.get(full.grant_id).status is GrantStatus.REVOKED
    assert service.store.get("grant_lower").status is GrantStatus.ACTIVE
    assert allowed(service, BOA, ALICE, portainer(service, "GET", "/api/stacks"))
    assert not allowed(service, BOA, ALICE, portainer(service, "POST", "/api/stacks/1/restart"))


def test_a_schedules_access_works_only_in_that_schedules_runs(world):
    service, _clock = world
    digest = service.grant_by_person(ALICE, spec(schedule_subject(TEAM, "digest"), GOOGLE, WRITE, for_person_id="alice"))
    service.grant_by_person(ALICE, spec(schedule_subject(TEAM, "triage"), GOOGLE, READ, for_person_id="alice"))
    send = gog(service, ["gmail", "send", "--to", "a@b.c"])
    search = gog(service, ["gmail", "search", "x"])

    def run_of(schedule_id, agent=BOA):
        return replace(agent, schedule_id=schedule_id)

    assert allowed(service, run_of("digest"), ALICE, send)
    assert allowed(service, run_of("triage"), ALICE, search)
    assert not allowed(service, run_of("triage"), ALICE, send), "another schedule of the same worker type cannot send"
    assert not allowed(service, BOA, ALICE, search), "outside scheduled runs neither applies"
    assert allowed(service, run_of("digest", LEAD), ALICE, send), "any agent in the run uses the schedule's access"
    assert [grant.grant_id for grant in service.entry_grants(digest)] == [digest.grant_id]

    # The team lead's lasting access for Alice counts in all its work for her, scheduled runs too;
    # the job's worker still uses only the job's access.
    service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, FULL, delegation_depth=1, for_person_id="alice"))
    assert allowed(service, LEAD, ALICE, send)
    assert allowed(service, run_of("triage", LEAD), ALICE, send), "the team lead keeps its access in a job's run"
    assert not allowed(service, run_of("triage"), ALICE, send), "the job's worker works for the schedule"
    assert service.hand_on_sources(run_of("triage"), "alice") == []
    assert service.hand_on_sources(BOA, "alice"), "a delegated task can draw on the team lead's access"


def test_workers_use_their_tasks_access_and_old_lasting_grants_stop_counting(world):
    service, _clock = world
    service.grant_by_person(ALICE, spec(LEAD_TYPE, GOOGLE, WRITE, delegation_depth=1, for_person_id="alice"))
    search = gog(service, ["gmail", "search", "x"])

    # The team lead hands a worker access for its task only; lasting access for Alice's work is refused.
    with pytest.raises(HandDownRefused, match="Workers keep no lasting access"):
        service.hand_down(LEAD, spec(BOA_TYPE, GOOGLE, READ), task_id="task-1", person_id="alice")
    service.hand_down(
        LEAD, spec(BOA_TYPE, GOOGLE, READ, lifetime=GrantLifetime.TASK, task_id="boa-task"), task_id="task-1", person_id="alice"
    )
    assert allowed(service, BOA, ALICE, search, task="boa-task")
    assert not allowed(service, BOA, ALICE, search, task="boa-other-task")

    # A worker grant from before this rule is kept in the store but never counts (no migration).
    old = spec(BOA_TYPE, PORTAINER, READ, for_person_id="alice").model_copy(
        update={"grant_id": "grant_old_worker", "granted_by": SubjectRefV1(kind=SubjectKind.USER, id="alice")}
    )
    service.store.create(old)
    assert not allowed(service, BOA, ALICE, portainer(service, "GET", "/api/stacks"))


@pytest.mark.parametrize("condition", ["eligible", "ask_owner", "no_depth", "other_person", "expired", "scheduled", "no_task", "worker_block", "person_block", "lead_block", "person_lacks_access"])
def test_hand_on_eligibility_uses_real_policy_without_writing_grants(world, condition):
    service, clock = world
    person = BOB if condition == "person_lacks_access" else ALICE
    fields = {
        "for_person_id": "bob" if condition in {"other_person", "person_lacks_access"} else "alice",
        "delegation_depth": 0 if condition == "no_depth" else 1,
        "delegation_mode": DelegationMode.ASK_OWNER if condition == "ask_owner" else DelegationMode.AUTOMATIC,
    }
    if condition == "expired":
        fields.update(lifetime=GrantLifetime.UNTIL, expires_at_utc=clock() + timedelta(seconds=1))
    parent = service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, WRITE, **fields))
    if condition == "expired":
        clock.now += timedelta(seconds=2)
    blocked = {"worker_block": BOA_TYPE, "person_block": ALICE.subjects()[0], "lead_block": LEAD_TYPE}
    if condition in blocked:
        service.grant_by_person(ALICE, spec(blocked[condition], PORTAINER, FULL, kind=GrantKind.BLOCK))
    worker = replace(BOA, schedule_id="digest") if condition == "scheduled" else BOA
    task_id = None if condition == "no_task" else "task-1"
    before, events = service.store.version(TEAM), service.store.events(TEAM)
    worker_grants = service.store.for_subjects(TEAM, [BOA_TYPE])

    assert service.may_hand_on_for_task(worker, person, PORTAINER, READ, task_id) is (condition == "eligible")
    assert not service.may_hand_on_for_task(worker, person, PORTAINER, FULL, task_id), "cannot exceed the parent's level"
    assert service.store.version(TEAM) == before and service.store.events(TEAM) == events
    assert service.store.for_subjects(TEAM, [BOA_TYPE]) == worker_grants
    if condition == "eligible":
        grant = service.hand_on_for_task(worker, person, PORTAINER, READ, task_id)
        assert grant.parent_grant_id == parent.grant_id and grant.for_person_id == "alice"
        assert allowed(service, worker, person, portainer(service, "GET", "/api/stacks"))


def test_blocks_win_over_grants(world):
    service, _clock = world
    service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, FULL))
    service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, FULL, kind=GrantKind.BLOCK))

    decision = service.decide(agent=BOA, person=ALICE, resolution=portainer(service, "GET", "/api/x"), task_id="t")

    assert not decision.allowed
    assert any(item.startswith("block:") for item in decision.blocking_policy_ids)


def test_agents_never_hold_full_on_platform_tools(world):
    service, _clock = world
    service.grant_by_person(ALICE, spec(LEAD_TYPE, TargetRefV1(kind=TargetKind.TOOL, id="fn:runtime_settings"), FULL))

    stage = service.catalog.resolve_function("plan_runtime_setting_change")
    apply = OperationResolutionV1(
        tool_id="fn:runtime_settings", operation="change:runtime_settings", level=FULL, source="trusted"
    )

    assert allowed(service, LEAD, ALICE, stage)
    decision = service.decide(agent=LEAD, person=ALICE, resolution=apply, task_id="t")
    assert not decision.allowed
    assert "guard:agents-no-platform-full" in decision.blocking_policy_ids


def test_tool_set_grants_cover_their_tools(world):
    service, _clock = world
    service.grant_by_person(ALICE, spec(BOA_TYPE, TargetRefV1(kind=TargetKind.TOOL_SET, id="standard"), WRITE))

    assert allowed(service, BOA, ALICE, service.catalog.resolve_function("file_write"))
    assert not allowed(service, BOA, ALICE, service.catalog.resolve_function("remove_scheduled_job"))
    assert not allowed(service, BOA, ALICE, service.catalog.resolve_function("shell"))


def test_unknown_tools_missing_people_and_evaluation_failures_deny(world, monkeypatch):
    service, _clock = world
    service.grant_by_person(ALICE, spec(BOA_TYPE, GOOGLE, FULL))

    unlisted = service.catalog.resolve_http("GET", "https://elsewhere.example/x")
    assert not allowed(service, BOA, ALICE, unlisted)
    assert not service.decide(agent=BOA, person=None, resolution=gog(service, ["gmail", "search", "x"]), task_id="t").allowed

    def broken(**_kwargs):
        from access_control.cedar import AccessEvaluationError

        raise AccessEvaluationError("worker crashed")

    monkeypatch.setattr(service.cedar, "decide", broken)
    assert not allowed(service, BOA, ALICE, gog(service, ["gmail", "search", "x"]))


def test_every_change_bumps_the_version_and_is_logged(world):
    service, _clock = world
    grant = service.grant_by_person(ALICE, spec(BOA_TYPE, GOOGLE, READ))
    before = service.store.version(TEAM)
    service.revoke(grant.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id="alice"))

    assert service.store.version(TEAM) == before + 1
    kinds = [event.kind for event in service.store.events(TEAM, grant_id=grant.grant_id)]
    assert kinds == ["grant_created", "grant_revoked"]


def test_standard_grants_cover_each_roles_own_tools(world):
    from access_control.entities import agent_role_resolver

    service, _clock = world
    service.agent_role_of = agent_role_resolver("TeamArchitect")
    memory = AgentPrincipal("agent_mem", "MemReviewAgent", "system", TEAM)
    send = service.catalog.resolve_function("notify_user")
    instantiate = service.catalog.resolve_function("instantiate_agent")
    review = service.catalog.resolve_function("list_pending_memory_review_jobs")

    # Every agent does its own work without grants, for any team member.
    assert allowed(service, BOA, BOB, send)
    # Managing workers is the team lead's, and a worker cannot.
    assert allowed(service, LEAD, BOB, instantiate)
    assert not allowed(service, BOA, ALICE, instantiate)
    # System agents do their duties, even for work with no person.
    assert service.decide(agent=memory, person=None, resolution=review, task_id="t").allowed
    assert not service.decide(agent=BOA, person=None, resolution=send, task_id="t").allowed
    # Standard grants are never delegable.
    with pytest.raises(HandDownRefused):
        service.hand_down(LEAD, spec(BOA_TYPE, TargetRefV1(kind=TargetKind.TOOL_SET, id="team_lead_runtime"), FULL), task_id="t")


@pytest.mark.parametrize("function", ["publish_contribution", "reject_contribution", "revert_knowledge_page"])
def test_curation_standard_access_belongs_only_to_the_curator_and_people(world, function):
    from access_control.entities import agent_role_resolver
    from custom_messages.contracts.runtime_v1 import KNOWLEDGE_CURATOR_AGENT_TYPE

    service, _clock = world
    service.agent_role_of = agent_role_resolver("TeamArchitect")
    operation = service.catalog.resolve_function(function)
    curator = AgentPrincipal("curator", KNOWLEDGE_CURATOR_AGENT_TYPE, "system", TEAM)
    assert allowed(service, curator, BOB, operation)
    assert allowed(service, None, BOB, operation)
    assert allowed(service, curator, None, operation)
    for agent_type in ("MemReviewAgent", "InternalImprovementAgent"):
        other = AgentPrincipal("other", agent_type, "system", TEAM)
        assert not allowed(service, other, BOB, operation)
        assert not allowed(service, other, None, operation)
    assert not allowed(service, LEAD, BOB, operation)
    assert not allowed(service, BOA, BOB, operation)


def test_decide_all_refused_secondary_leaves_primary_one_time_unspent(world):
    service, _clock = world
    shell_target = TargetRefV1(kind=TargetKind.TOOL, id="code:shell")
    unconf_target = TargetRefV1(kind=TargetKind.TOOL, id=UNCONFINED_EXECUTION_TOOL_ID)
    shell_res = service.catalog.resolve_function("shell", {"command": "echo hi"})
    unconf_res = OperationResolutionV1(
        tool_id=UNCONFINED_EXECUTION_TOOL_ID,
        operation=UNCONFINED_EXECUTION_OPERATION,
        level=FULL,
        source="trusted",
    )
    g_shell = service.grant_by_person(
        ALICE,
        spec(
            LEAD_TYPE,
            shell_target,
            FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
        ),
    )

    # Secondary check (code:unconfined) refused -> primary one-time grant (code:shell) stays unspent.
    refused = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(shell_res), OperationCheck(unconf_res)),
        task_id="task-1",
        operation_id="tool_call:op1",
    )
    assert len(refused) == 1
    assert not refused[0].allowed
    assert refused[0].tool_id == UNCONFINED_EXECUTION_TOOL_ID
    assert service.store.get(g_shell.grant_id).uses_remaining == 1

    # Grant one-time code:unconfined -> both checks succeed atomically under op1, each spent once.
    g_unconf = service.grant_by_person(
        ALICE,
        spec(
            LEAD_TYPE,
            unconf_target,
            FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
        ),
    )
    decisions = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(shell_res), OperationCheck(unconf_res)),
        task_id="task-1",
        operation_id="tool_call:op1",
    )
    assert len(decisions) == 2
    assert all(d.allowed for d in decisions)
    assert decisions[0].consumed_grant_ids == (g_shell.grant_id,)
    assert decisions[1].consumed_grant_ids == (g_unconf.grant_id,)
    assert service.store.get(g_shell.grant_id).uses_remaining == 0
    assert service.store.get(g_unconf.grant_id).uses_remaining == 0

    # In-tool re-check with the same operation_id succeeds without spending again; a different op fails.
    again = service.decide(
        agent=LEAD, person=ALICE, resolution=unconf_res, task_id="task-1", operation_id="tool_call:op1"
    )
    assert again.allowed and again.consumed_grant_ids == (g_unconf.grant_id,)
    assert not service.decide(
        agent=LEAD, person=ALICE, resolution=unconf_res, task_id="task-1", operation_id="tool_call:op2"
    ).allowed


def test_decide_all_lost_race_names_conflicting_check_and_preserves_other_grant(world, monkeypatch):
    service, clock = world
    shell_res = service.catalog.resolve_function("shell", {"command": "echo hi"})
    unconf_res = OperationResolutionV1(
        tool_id=UNCONFINED_EXECUTION_TOOL_ID,
        operation=UNCONFINED_EXECUTION_OPERATION,
        level=FULL,
        source="trusted",
    )
    g_shell = service.grant_by_person(
        ALICE,
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id="code:shell"),
            FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
        ),
    )
    g_unconf = service.grant_by_person(
        ALICE,
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id=UNCONFINED_EXECUTION_TOOL_ID),
            FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
        ),
    )

    real_consume_all = service.store.consume_all

    def steal_unconfined_before_consume(grant_ids, *, at, operation_id=None, **kwargs):
        # Simulate another call stealing g_unconf after Cedar evaluation but before consume_all.
        real_consume_all((g_unconf.grant_id,), at=clock(), operation_id="tool_call:competitor")
        return real_consume_all(grant_ids, at=at, operation_id=operation_id, **kwargs)

    monkeypatch.setattr(service.store, "consume_all", steal_unconfined_before_consume)
    result = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(shell_res), OperationCheck(unconf_res)),
        task_id="task-1",
        operation_id="tool_call:loser",
    )
    assert len(result) == 1
    assert not result[0].allowed
    assert result[0].tool_id == UNCONFINED_EXECUTION_TOOL_ID
    assert result[0].operation == UNCONFINED_EXECUTION_OPERATION
    assert result[0].level is FULL
    assert g_unconf.grant_id in result[0].reason
    assert service.store.get(g_shell.grant_id).uses_remaining == 1
    assert service.store.get(g_unconf.grant_id).uses_remaining == 0


def test_lasting_standard_and_builtin_grants_dominate_one_time_grant_on_agent_side(world):
    service, _clock = world

    # 1. Unlimited lasting grant + one-time grant on the agent side -> one-time grant stays unspent.
    service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, FULL))
    one_time = service.store.create(
        spec(
            LEAD_TYPE,
            PORTAINER,
            READ,
            grant_id="grant-one-time-portainer",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    decision = service.decide(
        agent=LEAD,
        person=ALICE,
        resolution=portainer(service, "GET", "/api/x"),
        task_id="task-1",
        operation_id="tool_call:dom1",
    )
    assert decision.allowed
    assert decision.consumed_grant_ids == ()
    assert service.store.get(one_time.grant_id).uses_remaining == 1

    # 2. Standard role grant (notify_user) + one-time grant -> one-time grant stays unspent.
    send_res = service.catalog.resolve_function("notify_user")
    one_time_msg = service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id=send_res.tool_id),
            WRITE,
            grant_id="grant-one-time-msg",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    msg_decision = service.decide(
        agent=BOA, person=ALICE, resolution=send_res, task_id="task-1", operation_id="tool_call:dom2"
    )
    assert msg_decision.allowed
    assert msg_decision.consumed_grant_ids == ()
    assert service.store.get(one_time_msg.grant_id).uses_remaining == 1

    # 3. Built-in std:task-person-folder + one-time folder grant -> one-time grant stays unspent.
    one_time_folder = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.FOLDER, id="users/alice"),
            READ,
            grant_id="grant-one-time-folder",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    folder_decision = service.decide_folder(
        agent=LEAD,
        person=ALICE,
        target_id="users/alice/notes.txt",
        is_file=True,
        level=READ,
        task_id="task-1",
        operation_id="tool_call:dom3",
    )
    assert folder_decision.allowed
    assert folder_decision.consumed_grant_ids == ()
    assert service.store.get(one_time_folder.grant_id).uses_remaining == 1


def test_person_side_one_time_grant_is_spent_once_and_kept_by_operation_id(world):
    service, _clock = world
    # 1. Agent holds lasting grant for BOB; BOB holds a one-time USER grant -> spent once,
    #    kept on same operation_id, refused on a second call.
    service.grant_by_person(
        ALICE,
        spec(LEAD_TYPE, PORTAINER, READ, for_person_id="bob"),
    )
    person_one_time = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            PORTAINER,
            READ,
            grant_id="grant-person-one-time",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
        )
    )
    res = portainer(service, "GET", "/api/x")
    first = service.decide(agent=LEAD, person=BOB, resolution=res, task_id="task-1", operation_id="tool_call:p1")
    recheck = service.decide(agent=LEAD, person=BOB, resolution=res, task_id="task-1", operation_id="tool_call:p1")
    second = service.decide(agent=LEAD, person=BOB, resolution=res, task_id="task-1", operation_id="tool_call:p2")
    assert first.allowed and first.consumed_grant_ids == (person_one_time.grant_id,)
    assert recheck.allowed and recheck.consumed_grant_ids == (person_one_time.grant_id,)
    assert not second.allowed
    assert service.store.get(person_one_time.grant_id).uses_remaining == 0

    # 2. Both sides hold one-time grants: allowed call spends both atomically, kept on same op, refused on next.
    agent_once = service.store.create(
        spec(
            BOA_TYPE,
            PORTAINER,
            READ,
            grant_id="grant-boa-once",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-2",
            uses_remaining=1,
            for_person_id="bob",
        )
    )
    person_once = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            PORTAINER,
            READ,
            grant_id="grant-bob-once",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-2",
            uses_remaining=1,
        )
    )
    both_first = service.decide(agent=BOA, person=BOB, resolution=res, task_id="task-2", operation_id="tool_call:both1")
    both_recheck = service.decide(agent=BOA, person=BOB, resolution=res, task_id="task-2", operation_id="tool_call:both1")
    both_second = service.decide(agent=BOA, person=BOB, resolution=res, task_id="task-2", operation_id="tool_call:both2")
    assert both_first.allowed and set(both_first.consumed_grant_ids) == {agent_once.grant_id, person_once.grant_id}
    assert both_recheck.allowed and set(both_recheck.consumed_grant_ids) == {agent_once.grant_id, person_once.grant_id}
    assert not both_second.allowed
    assert service.store.get(agent_once.grant_id).uses_remaining == 0
    assert service.store.get(person_once.grant_id).uses_remaining == 0

    # 3. Refused call on either side (or secondary check in decide_all) spends nothing on both sides.
    agent_unspent = service.store.create(
        spec(
            BOA_TYPE,
            PORTAINER,
            READ,
            grant_id="grant-boa-refuse",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-3",
            uses_remaining=1,
            for_person_id="bob",
        )
    )
    denied_person = service.decide(agent=BOA, person=BOB, resolution=res, task_id="task-3", operation_id="tool_call:r1")
    assert not denied_person.allowed
    assert service.store.get(agent_unspent.grant_id).uses_remaining == 1

    person_unspent = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            PORTAINER,
            READ,
            grant_id="grant-bob-refuse",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-3",
            uses_remaining=1,
        )
    )
    # Secondary check denies -> neither agent_unspent nor person_unspent is spent.
    write_res = portainer(service, "POST", "/api/stacks/1/restart")
    denied_batch = service.decide_all(
        agent=BOA,
        person=BOB,
        checks=(OperationCheck(res), OperationCheck(write_res)),
        task_id="task-3",
        operation_id="tool_call:r2",
    )
    assert len(denied_batch) == 1 and not denied_batch[0].allowed
    assert service.store.get(agent_unspent.grant_id).uses_remaining == 1
    assert service.store.get(person_unspent.grant_id).uses_remaining == 1

    # 4. Lasting or built-in person grant dominates and leaves person one-time grant unspent.
    service.grant_by_person(
        ALICE,
        spec(SubjectRefV1(kind=SubjectKind.USER, id="bob"), PORTAINER, READ),
    )
    dominated = service.decide(agent=LEAD, person=BOB, resolution=res, task_id="task-3", operation_id="tool_call:dom")
    assert dominated.allowed and dominated.consumed_grant_ids == ()
    assert service.store.get(person_unspent.grant_id).uses_remaining == 1

    # Built-in admin (ALICE) also leaves a person one-time grant unspent.
    alice_once = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="alice"),
            PORTAINER,
            READ,
            grant_id="grant-alice-once",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-4",
            uses_remaining=1,
        )
    )
    service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, READ, for_person_id="alice"))
    admin_dom = service.decide(agent=LEAD, person=ALICE, resolution=res, task_id="task-4", operation_id="tool_call:adm")
    assert admin_dom.allowed and admin_dom.consumed_grant_ids == ()
    assert service.store.get(alice_once.grant_id).uses_remaining == 1


def test_team_one_time_grant_matching_both_sides_spends_minimal_cover(world):
    """C03a: a TEAM one-time grant matching both sides spends 1 use; agent {A, T} + person {T} spends only T."""

    service, _clock = world
    res = portainer(service, "GET", "/api/x")
    team_subject = SubjectRefV1(kind=SubjectKind.TEAM, id=TEAM)

    # Case 1: Only TEAM one-time grant T matches both sides -> 1 use spent.
    team_only = service.store.create(
        spec(
            team_subject,
            PORTAINER,
            READ,
            grant_id="grant-team-only",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-t1",
            uses_remaining=1,
        )
    )
    d1 = service.decide(agent=BOA, person=BOB, resolution=res, task_id="task-t1", operation_id="tool_call:t1")
    assert d1.allowed and d1.consumed_grant_ids == (team_only.grant_id,)
    assert service.store.get(team_only.grant_id).uses_remaining == 0

    # Case 2: Agent matches {A, T} (A older/higher priority on agent side) and person matches {T} -> spends only T.
    agent_grant = service.store.create(
        spec(
            BOA_TYPE,
            PORTAINER,
            READ,
            grant_id="grant-a-cover",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-t2",
            uses_remaining=1,
            for_person_id="bob",
        ).model_copy(update={"created_at_utc": datetime(2026, 1, 1, 0, 0, tzinfo=timezone.utc)})
    )
    team_grant = service.store.create(
        spec(
            team_subject,
            PORTAINER,
            READ,
            grant_id="grant-t-cover",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-t2",
            uses_remaining=1,
        ).model_copy(update={"created_at_utc": datetime(2026, 1, 2, 0, 0, tzinfo=timezone.utc)})
    )
    d2 = service.decide(agent=BOA, person=BOB, resolution=res, task_id="task-t2", operation_id="tool_call:t2")
    assert d2.allowed and d2.consumed_grant_ids == (team_grant.grant_id,)
    assert service.store.get(team_grant.grant_id).uses_remaining == 0
    assert service.store.get(agent_grant.grant_id).uses_remaining == 1


def test_d15_one_time_person_share_kept_on_same_operation_and_spent_once(world):
    """C03b: D15 one-time share on users/<other>/... stays valid for shared copy on same op, spent once."""

    service, _clock = world
    share = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            TargetRefV1(kind=TargetKind.FILE, id="users/alice/secret.txt"),
            READ,
            grant_id="grant-d15-once",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-d15",
            uses_remaining=1,
        )
    )
    first = service.decide_folder(
        agent=LEAD,
        person=BOB,
        target_id="users/alice/secret.txt",
        is_file=True,
        level=READ,
        task_id="task-d15",
        operation_id="tool_call:d15-1",
    )
    assert first.allowed
    assert first.consumed_grant_ids == (share.grant_id,)
    assert service.store.get(share.grant_id).uses_remaining == 0

    # Same operation_id re-check/resume keeps both the person share and its synthetic agent copy valid.
    recheck = service.decide_folder(
        agent=LEAD,
        person=BOB,
        target_id="users/alice/secret.txt",
        is_file=True,
        level=READ,
        task_id="task-d15",
        operation_id="tool_call:d15-1",
    )
    assert recheck.allowed
    assert recheck.consumed_grant_ids == (share.grant_id,)

    # Next call under a new operation_id is refused.
    next_call = service.decide_folder(
        agent=LEAD,
        person=BOB,
        target_id="users/alice/secret.txt",
        is_file=True,
        level=READ,
        task_id="task-d15",
        operation_id="tool_call:d15-2",
    )
    assert not next_call.allowed


def test_person_only_decide_folder_spends_one_time_grant_once(world):
    """C03c: person-only decide_folder (agent=None, e.g. file_sharing._send_to_team) spends a one-time grant once."""

    service, _clock = world
    person_folder = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            TargetRefV1(kind=TargetKind.FOLDER, id="data/drop"),
            WRITE,
            grant_id="grant-bob-drop",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-drop",
            uses_remaining=1,
        )
    )
    first = service.decide_folder(
        agent=None,
        person=BOB,
        target_id="data/drop/report.txt",
        is_file=True,
        level=WRITE,
        task_id="task-drop",
    )
    second = service.decide_folder(
        agent=None,
        person=BOB,
        target_id="data/drop/report.txt",
        is_file=True,
        level=WRITE,
        task_id="task-drop",
    )
    assert first.allowed and first.consumed_grant_ids == (person_folder.grant_id,)
    assert not second.allowed
    assert service.store.get(person_folder.grant_id).uses_remaining == 0


def test_system_work_without_person_decides_cleanly(world):
    """C03d: person=None system work decides cleanly with no person-side selection."""

    service, _clock = world
    system_agent = AgentPrincipal("agent_sys", "SystemAgent", AGENT_ROLE_SYSTEM, TEAM)
    sys_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/SystemAgent")
    op_grant = service.store.create(
        spec(
            sys_subject,
            PORTAINER,
            READ,
            grant_id="grant-sys-op",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="sys-task",
            uses_remaining=1,
        )
    )
    folder_grant = service.store.create(
        spec(
            sys_subject,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/sys"),
            READ,
            grant_id="grant-sys-folder",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="sys-task",
            uses_remaining=1,
        )
    )
    op_decision = service.decide(
        agent=system_agent,
        person=None,
        resolution=portainer(service, "GET", "/api/x"),
        task_id="sys-task",
        operation_id="tool_call:sys1",
    )
    folder_decision = service.decide_folder(
        agent=system_agent,
        person=None,
        target_id="data/sys/file.txt",
        is_file=True,
        level=READ,
        task_id="sys-task",
        operation_id="tool_call:sys2",
    )
    assert op_decision.allowed and op_decision.consumed_grant_ids == (op_grant.grant_id,)
    assert op_decision.person_grant_ids == ()
    assert folder_decision.allowed and folder_decision.consumed_grant_ids == (folder_grant.grant_id,)
    assert folder_decision.person_grant_ids == ()


def test_person_only_use_scope_cannot_be_reused_across_agent_task_or_person(world):
    """C03e: person-only recorded uses bind strictly to agent_id=None, task_id, and person_id."""

    service, clock = world
    person_grant = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            PORTAINER,
            READ,
            grant_id="grant-scope-person-only",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-p",
            uses_remaining=1,
        )
    )
    exact_scope = GrantUseScope(team_id=TEAM, agent_id=None, task_id="task-p", person_id="bob")
    newly, kept = service.store.consume_all(
        (person_grant.grant_id,),
        at=clock(),
        operation_id="op-person-only",
        use_scopes={person_grant.grant_id: exact_scope},
    )
    assert newly == (person_grant.grant_id,) and kept == ()

    # Exact person-only scope matches.
    assert service.store.use_held(person_grant.grant_id, "op-person-only", held_match=HeldUseMatch.for_scope(exact_scope))
    assert service.store.held_grant_ids("op-person-only", held_match=HeldUseMatch.for_scope(exact_scope)) == frozenset(
        {person_grant.grant_id}
    )

    # Different agent, task, or person scope must NOT match.
    for wrong_scope in (
        GrantUseScope(team_id=TEAM, agent_id="agent_lead", task_id="task-p", person_id="bob"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id="task-other", person_id="bob"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id="task-p", person_id="alice"),
        GrantUseScope(team_id="other_team", agent_id=None, task_id="task-p", person_id="bob"),
    ):
        assert not service.store.use_held(
            person_grant.grant_id, "op-person-only", held_match=HeldUseMatch.for_scope(wrong_scope)
        )
        assert service.store.held_grant_ids("op-person-only", held_match=HeldUseMatch.for_scope(wrong_scope)) == frozenset()
        with pytest.raises(AccessStoreConflict):
            service.store.consume_all(
                (person_grant.grant_id,),
                at=clock(),
                operation_id="op-person-only",
                use_scopes={person_grant.grant_id: wrong_scope},
            )

    # Legacy all-None scope row (recorded without use_scopes) still matches non-broker checks.
    legacy_grant = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            PORTAINER,
            READ,
            grant_id="grant-scope-legacy",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-p",
            uses_remaining=1,
        )
    )
    service.store.consume_all((legacy_grant.grant_id,), at=clock(), operation_id="op-legacy")
    assert service.store.use_held(legacy_grant.grant_id, "op-legacy", held_match=HeldUseMatch.for_scope(exact_scope))


def test_valid_skips_use_held_query_for_spent_one_time_grants_of_other_tasks(world, monkeypatch):
    """C04: _valid filters other tasks' spent one-time grants before querying store.use_held."""

    service, clock = world
    other_grant = service.store.create(
        spec(
            SubjectRefV1(kind=SubjectKind.USER, id="bob"),
            PORTAINER,
            READ,
            grant_id="grant-other-task-spent",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-other",
            uses_remaining=1,
        )
    )
    service.store.consume_all((other_grant.grant_id,), at=clock(), operation_id="op-other")
    service.grant_by_person(ALICE, spec(LEAD_TYPE, PORTAINER, READ, for_person_id="bob"))
    service.grant_by_person(ALICE, spec(SubjectRefV1(kind=SubjectKind.USER, id="bob"), PORTAINER, READ))

    use_held_calls: list[str] = []
    real_use_held = service.store.use_held

    def spy_use_held(grant_id: str, *args, **kwargs) -> bool:
        use_held_calls.append(grant_id)
        return real_use_held(grant_id, *args, **kwargs)

    monkeypatch.setattr(service.store, "use_held", spy_use_held)
    decision = service.decide(
        agent=LEAD,
        person=BOB,
        resolution=portainer(service, "GET", "/api/x"),
        task_id="task-current",
        operation_id="tool_call:current",
    )
    assert decision.allowed
    assert use_held_calls == []


def test_decide_all_minimal_cover_and_held_grant_preference(world):
    service, _clock = world

    # (a) Shared parent folder one-time grant covers two subfolder checks alongside narrow grants -> spends 1 grant.
    g_parent = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/project"),
            READ,
            grant_id="grant-parent",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    g_sub_a = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/project/a"),
            READ,
            grant_id="grant-sub-a",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    g_sub_b = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/project/b"),
            READ,
            grant_id="grant-sub-b",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    decisions = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(
            FolderCheck("data/project/a/1.txt", is_file=True, level=READ),
            FolderCheck("data/project/b/2.txt", is_file=True, level=READ),
        ),
        task_id="task-1",
        operation_id="tool_call:cover1",
    )
    assert len(decisions) == 2 and all(d.allowed for d in decisions)
    assert decisions[0].consumed_grant_ids == (g_parent.grant_id,)
    assert decisions[1].consumed_grant_ids == (g_parent.grant_id,)
    assert service.store.get(g_parent.grant_id).uses_remaining == 0
    assert service.store.get(g_sub_a.grant_id).uses_remaining == 1
    assert service.store.get(g_sub_b.grant_id).uses_remaining == 1

    # (b) Already-held grants are preferred over unspent broader grants (zero new uses spent).
    # First consume g_sub_a and g_sub_b under op_held, then add a fresh broader g_broad covering both.
    service.store.consume_all((g_sub_a.grant_id, g_sub_b.grant_id), at=_clock(), operation_id="tool_call:held")
    g_broad = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/project"),
            READ,
            grant_id="grant-broad",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    rechecked = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(
            FolderCheck("data/project/a/1.txt", is_file=True, level=READ),
            FolderCheck("data/project/b/2.txt", is_file=True, level=READ),
        ),
        task_id="task-1",
        operation_id="tool_call:held",
    )
    assert len(rechecked) == 2 and all(d.allowed for d in rechecked)
    assert rechecked[0].consumed_grant_ids == (g_sub_a.grant_id,)
    assert rechecked[1].consumed_grant_ids == (g_sub_b.grant_id,)
    assert service.store.get(g_broad.grant_id).uses_remaining == 1


def test_decide_all_extra_checks_if_consuming_triggers_and_skips(world):
    service, _clock = world
    file_read_res = service.catalog.resolve_function("file_read")

    # (a) Lasting primary grant + no one-time folder grants -> callback is NOT invoked.
    lasting_files = service.grant_by_person(
        ALICE, spec(LEAD_TYPE, TargetRefV1(kind=TargetKind.TOOL, id="fn:files"), WRITE)
    )
    called = []
    ok = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(file_read_res),),
        task_id="task-1",
        operation_id="tool_call:skip1",
        extra_checks_if_consuming=lambda: (called.append(True), (FolderCheck("data/denied/a.txt", True, READ),))[1],
    )
    assert len(ok) == 1 and ok[0].allowed and called == []

    # (b) Lasting primary grant + active one-time folder grant on data/a -> callback runs,
    #     data/denied refusal leaves data/a's one-time grant unspent.
    g_folder_a = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.FOLDER, id="data/a"),
            READ,
            grant_id="grant-folder-a",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    refused_folder = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(file_read_res),),
        task_id="task-1",
        operation_id="tool_call:folder_refuse",
        extra_checks_if_consuming=lambda: (
            FolderCheck("data/a/x.txt", is_file=True, level=READ),
            FolderCheck("data/denied/y.txt", is_file=True, level=READ),
        ),
    )
    assert len(refused_folder) == 1 and not refused_folder[0].allowed
    assert refused_folder[0].folder_id == "data/denied/y.txt"
    assert service.store.get(g_folder_a.grant_id).uses_remaining == 1

    # (c) One-time primary grant + denied extra folder check -> primary one-time grant stays unspent.
    service.revoke(lasting_files.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id="alice"))
    g_files_one_time = service.store.create(
        spec(
            LEAD_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id="fn:files"),
            READ,
            grant_id="grant-files-one-time",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-1",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    refused_primary = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(file_read_res),),
        task_id="task-1",
        operation_id="tool_call:primary_refuse",
        extra_checks_if_consuming=lambda: (FolderCheck("data/denied/z.txt", is_file=True, level=READ),),
    )
    assert len(refused_primary) == 1 and not refused_primary[0].allowed
    assert refused_primary[0].folder_id == "data/denied/z.txt"
    assert service.store.get(g_files_one_time.grant_id).uses_remaining == 1


def test_decide_all_skips_held_lookup_and_reuses_loaded_grants_for_lasting_calls(world, monkeypatch):
    service, _clock = world
    file_read_res = service.catalog.resolve_function("file_read")
    service.grant_by_person(
        ALICE, spec(LEAD_TYPE, TargetRefV1(kind=TargetKind.TOOL, id="fn:files"), READ)
    )

    with service.store._connect() as conn:
        assert service.store._index_exists(conn, "access_grant_uses_operation")

    held_calls = 0
    real_held = service.store.held_grant_ids

    def spy_held(operation_id: str) -> frozenset[str]:
        nonlocal held_calls
        held_calls += 1
        return real_held(operation_id)

    principal_calls = 0
    real_principal_grants = service._principal_grants

    def spy_principal_grants(*args, **kwargs):
        nonlocal principal_calls
        principal_calls += 1
        return real_principal_grants(*args, **kwargs)

    monkeypatch.setattr(service.store, "held_grant_ids", spy_held)
    monkeypatch.setattr(service, "_principal_grants", spy_principal_grants)

    decisions = service.decide_all(
        agent=LEAD,
        person=ALICE,
        checks=(OperationCheck(file_read_res),),
        task_id="task-1",
        operation_id="tool_call:lasting_fast_path",
        extra_checks_if_consuming=lambda: (FolderCheck("data/denied/x.txt", True, READ),),
    )
    assert len(decisions) == 1 and decisions[0].allowed
    assert held_calls == 0
    assert principal_calls == 1

    # Single decide() with an operation_id also skips held_grant_ids when a lasting grant matches.
    single = service.decide(
        agent=LEAD,
        person=ALICE,
        resolution=file_read_res,
        task_id="task-1",
        operation_id="tool_call:lasting_single",
    )
    assert single.allowed
    assert held_calls == 0


def test_f4_concurrent_calls_retry_remaining_person_one_time_grant_on_conflict(world):
    """F4: two concurrent calls that pick the same oldest person one-time grant both succeed when two grants exist."""

    import threading

    service, clock = world
    lead = AgentPrincipal("agent_lead", "TeamArchitect", "team_lead", TEAM, work_id="task-f4")
    worker = AgentPrincipal("agent_boa", "BackgroundOperationsAgent", "worker", TEAM, work_id="task-f4")
    # Both agents hold reusable access; BOB holds two concurrent unbound one-time grants on http:portainer.
    service.grant_by_person(
        ALICE,
        spec(LEAD_TYPE, PORTAINER, WRITE, lifetime=GrantLifetime.UNTIL_REVOKED, for_person_id=BOB.person_id),
    )
    service.grant_by_person(
        ALICE,
        spec(BOA_TYPE, PORTAINER, WRITE, lifetime=GrantLifetime.TASK, task_id="task-f4", for_person_id=BOB.person_id),
    )
    user_bob = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)
    p1 = service.grant_by_person(
        ALICE,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=user_bob,
            target=PORTAINER,
            level=WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f4",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
        ),
    )
    clock.now += timedelta(seconds=1)
    p2 = service.grant_by_person(
        ALICE,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=user_bob,
            target=PORTAINER,
            level=WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f4",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
        ),
    )
    res = OperationResolutionV1(tool_id="http:portainer", operation="stacks.restart", level=WRITE, source="trusted")

    # Synchronize both calls right before consume_all so both evaluate before either commits and both pick p1 first.
    barrier = threading.Barrier(2, timeout=10)
    orig_consume_all = service.store.consume_all
    first_wave_done = threading.Event()

    def gated_consume_all(*args, **kwargs):
        if not first_wave_done.is_set():
            if barrier.wait() == 0:
                first_wave_done.set()
        return orig_consume_all(*args, **kwargs)

    service.store.consume_all = gated_consume_all  # type: ignore[method-assign]
    results = {}

    def run(name: str, agent: AgentPrincipal, op_id: str) -> None:
        results[name] = service.decide(agent=agent, person=BOB, resolution=res, task_id="task-f4", operation_id=op_id)

    try:
        t1 = threading.Thread(target=run, args=("lead", lead, "op-f4-lead"))
        t2 = threading.Thread(target=run, args=("worker", worker, "op-f4-worker"))
        t1.start()
        t2.start()
        t1.join(15)
        t2.join(15)
    finally:
        service.store.consume_all = orig_consume_all  # type: ignore[method-assign]

    assert results["lead"].allowed and results["worker"].allowed
    assert {results["lead"].consumed_grant_ids, results["worker"].consumed_grant_ids} == {
        (p1.grant_id,),
        (p2.grant_id,),
    }
    assert service.store.get(p1.grant_id).uses_remaining == 0
    assert service.store.get(p2.grant_id).uses_remaining == 0

    # A third call now has no remaining person one-time grants and is refused.
    third = service.decide(agent=lead, person=BOB, resolution=res, task_id="task-f4", operation_id="op-f4-third")
    assert not third.allowed


def test_f7_for_agent_type_validation_enforcement_and_priority_preference(world):
    """F7: GrantV1.for_agent_type validates scope, blocks other agents, and is preferred over unbound grants."""

    service, clock = world
    user_bob = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)

    # Validation: only a person's one-time access grant may set a non-blank for_agent_type.
    with pytest.raises(ValueError, match="for_agent_type cannot be blank"):
        GrantV1(
            grant_id="bad-blank",
            team_id=TEAM,
            subject=user_bob,
            target=GOOGLE,
            level=READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f7",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
            for_agent_type="   ",
        )
    with pytest.raises(ValueError, match="Only a person's one-time access grant"):
        GrantV1(
            grant_id="bad-task",
            team_id=TEAM,
            subject=user_bob,
            target=GOOGLE,
            level=READ,
            lifetime=GrantLifetime.TASK,
            task_id="task-f7",
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
            for_agent_type="BackgroundOperationsAgent",
        )
    with pytest.raises(ValueError, match="Only a person's one-time access grant"):
        GrantV1(
            grant_id="bad-agent-subject",
            team_id=TEAM,
            subject=BOA_TYPE,
            target=GOOGLE,
            level=READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f7",
            uses_remaining=1,
            for_person_id=BOB.person_id,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
            for_agent_type="BackgroundOperationsAgent",
        )

    lead = AgentPrincipal("agent_lead", "TeamArchitect", "team_lead", TEAM, work_id="task-f7")
    worker = AgentPrincipal("agent_boa", "BackgroundOperationsAgent", "worker", TEAM, work_id="task-f7")
    service.grant_by_person(
        ALICE,
        spec(LEAD_TYPE, PORTAINER, WRITE, lifetime=GrantLifetime.UNTIL_REVOKED, for_person_id=BOB.person_id),
    )
    service.grant_by_person(
        ALICE,
        spec(BOA_TYPE, PORTAINER, WRITE, lifetime=GrantLifetime.TASK, task_id="task-f7", for_person_id=BOB.person_id),
    )

    # Create an OLDER general unbound person one-time grant, then a NEWER worker-bound person one-time grant.
    unbound = service.grant_by_person(
        ALICE,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=user_bob,
            target=PORTAINER,
            level=WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f7",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
        ),
    )
    clock.now += timedelta(seconds=10)
    bound_worker = service.grant_by_person(
        ALICE,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=user_bob,
            target=PORTAINER,
            level=WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-f7",
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
            for_agent_type=worker.agent_type,
        ),
    )
    res = OperationResolutionV1(tool_id="http:portainer", operation="stacks.restart", level=WRITE, source="trusted")

    # Worker prefers its own bound grant even though the unbound grant is older, leaving unbound intact for lead.
    w_dec = service.decide(agent=worker, person=BOB, resolution=res, task_id="task-f7", operation_id="op-f7-w")
    assert w_dec.allowed and w_dec.consumed_grant_ids == (bound_worker.grant_id,)
    assert service.store.get(bound_worker.grant_id).uses_remaining == 0
    assert service.store.get(unbound.grant_id).uses_remaining == 1

    # Lead spends the remaining unbound grant (it could never have spent bound_worker).
    l_dec = service.decide(agent=lead, person=BOB, resolution=res, task_id="task-f7", operation_id="op-f7-l")
    assert l_dec.allowed and l_dec.consumed_grant_ids == (unbound.grant_id,)
    assert service.store.get(unbound.grant_id).uses_remaining == 0


def test_held_use_match_criteria_and_repository_roundtrip(world):
    service, clock = world
    grant = service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id="http:exa"),
            READ,
            grant_id="grant-held-match",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-match",
            uses_remaining=2,
            for_person_id="alice",
        )
    )
    scope = GrantUseScope(
        team_id=TEAM,
        agent_id=BOA.agent_id,
        task_id="task-match",
        person_id="alice",
        tool_id="http:exa",
        operation="route:search",
    )
    op_id = "tool_call:held-match-1"
    assert service.store.consume(
        grant.grant_id,
        at=clock(),
        operation_id=op_id,
        held_match=HeldUseMatch.for_scope(scope),
    )
    assert service.store.get(grant.grant_id).uses_remaining == 1

    exact_broker = HeldUseMatch.for_scope(scope, broker_claim=True, allowed_operations=("route:search",))
    assert service.store.held_grant_ids(op_id, held_match=exact_broker) == frozenset({grant.grant_id})
    assert service.store.use_held(grant.grant_id, op_id, held_match=exact_broker)

    # Wrong tool, operation, task, person, agent, or team never matches a broker claim.
    mismatches = (
        replace(scope, team_id="team_other"),
        replace(scope, agent_id="agent_other"),
        replace(scope, task_id="task-other"),
        replace(scope, person_id="bob"),
        replace(scope, tool_id="http:brave-search"),
        replace(scope, operation="route:contents"),
    )
    for bad in mismatches:
        bad_match = HeldUseMatch.for_scope(bad, broker_claim=True, allowed_operations=(bad.operation,))
        assert not service.store.use_held(grant.grant_id, op_id, held_match=bad_match)

    # First broker claim keeps the use without decrementing and stamps broker_claimed_at.
    assert not service.store.consume(grant.grant_id, at=clock(), operation_id=op_id, held_match=exact_broker)
    assert service.store.get(grant.grant_id).uses_remaining == 1
    assert not service.store.use_held(grant.grant_id, op_id, held_match=exact_broker)

    # In-process reuse (broker_claim=False) still recognizes the held row even after broker claim.
    in_process_match = HeldUseMatch.for_scope(
        GrantUseScope(team_id=TEAM, agent_id=BOA.agent_id, task_id="task-match", person_id="alice")
    )
    assert service.store.use_held(grant.grant_id, op_id, held_match=in_process_match)
    assert not service.store.consume(grant.grant_id, at=clock(), operation_id=op_id, held_match=in_process_match)
    assert service.store.get(grant.grant_id).uses_remaining == 1

    # A second broker claim with the same op_id spends fresh and does not overwrite the claimed row.
    with service.store._connect() as conn:
        claimed_before = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (grant.grant_id, op_id),
        ).fetchone()["broker_claimed_at"]
    assert claimed_before is not None
    clock.now = clock.now + timedelta(seconds=5)
    assert service.store.consume(grant.grant_id, at=clock(), operation_id=op_id, held_match=exact_broker)
    assert service.store.get(grant.grant_id).uses_remaining == 0
    with service.store._connect() as conn:
        claimed_after = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (grant.grant_id, op_id),
        ).fetchone()["broker_claimed_at"]
    assert claimed_after == claimed_before


def test_decide_all_broker_claimable_prefers_backing_scope_for_tool_set_and_mixed_grants(world, monkeypatch):
    from access_catalog.http_routes import classify_http_request
    from access_control.standard_grants import INTERNET_SET, standard_grants as real_standard_grants

    service, clock = world
    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id == INTERNET_SET)
        ],
    )
    fn_res = service.catalog.resolve_function("exa_search")
    exa_res = classify_http_request(service.catalog.tools["http:exa"], "POST", "/search")

    # (a) Single 2-use tool_set:internet grant covering both fn:web_research and broker_claimable http:exa.
    g_internet = service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL_SET, id=INTERNET_SET),
            READ,
            grant_id="grant-internet-2x",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-exa-1",
            uses_remaining=2,
            for_person_id="alice",
        )
    )
    op_id = "tool_call:exa-set-1"
    hook_decisions = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(
            OperationCheck(fn_res, hand_on_for_task=True),
            OperationCheck(exa_res, hand_on_for_task=True, broker_claimable=True),
        ),
        task_id="task-exa-1",
        operation_id=op_id,
    )
    assert len(hook_decisions) == 2 and all(d.allowed for d in hook_decisions)
    assert service.store.get(g_internet.grant_id).uses_remaining == 1

    with service.store._connect() as conn:
        row = conn.execute(
            "SELECT tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (g_internet.grant_id, op_id),
        ).fetchone()
    assert row is not None
    assert (row["tool_id"], row["operation"], row["broker_claimed_at"]) == ("http:exa", "route:search", None)

    # Broker claims the held use once without decrementing a second time.
    broker_first = service.decide(
        agent=BOA,
        person=ALICE,
        resolution=exa_res,
        task_id="task-exa-1",
        operation_id=op_id,
        claim_broker_use=True,
    )
    assert broker_first.allowed
    assert service.store.get(g_internet.grant_id).uses_remaining == 1
    with service.store._connect() as conn:
        claimed_ts = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (g_internet.grant_id, op_id),
        ).fetchone()["broker_claimed_at"]
    assert claimed_ts is not None

    # A second broker call reusing the already-claimed op_id spends fresh instead of reusing it.
    clock.now = clock.now + timedelta(seconds=10)
    broker_replay = service.decide(
        agent=BOA,
        person=ALICE,
        resolution=exa_res,
        task_id="task-exa-1",
        operation_id=op_id,
        claim_broker_use=True,
    )
    assert broker_replay.allowed
    assert service.store.get(g_internet.grant_id).uses_remaining == 0
    with service.store._connect() as conn:
        claimed_ts_after = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (g_internet.grant_id, op_id),
        ).fetchone()["broker_claimed_at"]
    assert claimed_ts_after == claimed_ts

    # In-process replay (e.g. Strands resume) still sees the held row after broker claim.
    resumed = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(
            OperationCheck(fn_res, hand_on_for_task=True),
            OperationCheck(exa_res, hand_on_for_task=True, broker_claimable=True),
        ),
        task_id="task-exa-1",
        operation_id=op_id,
    )
    assert len(resumed) == 2 and all(d.allowed for d in resumed)
    assert service.store.get(g_internet.grant_id).uses_remaining == 0

    # (b) Mixed grants (narrower fn:web_research 1-use + broader tool_set:internet 2-use):
    #     minimization picks tool_set:internet alone and preserves broker_claimable through _assign_item_cover.
    g_fn_only = service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id="fn:web_research"),
            READ,
            grant_id="grant-fn-only",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-exa-2",
            uses_remaining=1,
            for_person_id="alice",
        )
    )
    g_set_mixed = service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL_SET, id=INTERNET_SET),
            READ,
            grant_id="grant-internet-mixed",
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-exa-2",
            uses_remaining=2,
            for_person_id="alice",
        )
    )
    op_mixed = "tool_call:exa-mixed"
    mixed_decisions = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(
            OperationCheck(fn_res, hand_on_for_task=True),
            OperationCheck(exa_res, hand_on_for_task=True, broker_claimable=True),
        ),
        task_id="task-exa-2",
        operation_id=op_mixed,
    )
    assert len(mixed_decisions) == 2 and all(d.allowed for d in mixed_decisions)
    assert service.store.get(g_fn_only.grant_id).uses_remaining == 1
    assert service.store.get(g_set_mixed.grant_id).uses_remaining == 1
    with service.store._connect() as conn:
        mixed_row = conn.execute(
            "SELECT tool_id, operation FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (g_set_mixed.grant_id, op_mixed),
        ).fetchone()
    assert (mixed_row["tool_id"], mixed_row["operation"]) == ("http:exa", "route:search")

    # (c) Backing check refused (block on http:exa) leaves fn:web_research one-time grant unspent.
    service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id="http:exa"),
            READ,
            grant_id="block-exa",
            kind=GrantKind.BLOCK,
        )
    )
    refused = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(
            OperationCheck(fn_res, hand_on_for_task=True),
            OperationCheck(exa_res, hand_on_for_task=True, broker_claimable=True),
        ),
        task_id="task-exa-2",
        operation_id="tool_call:exa-blocked",
    )
    assert len(refused) == 1 and not refused[0].allowed
    assert refused[0].tool_id == "http:exa"
    assert service.store.get(g_fn_only.grant_id).uses_remaining == 1
    assert service.store.get(g_set_mixed.grant_id).uses_remaining == 1


def test_concurrent_person_one_time_conflict_retry_preserves_broker_claimable(world, monkeypatch):
    """Concurrent-spend retry through _drop_grant_candidate preserves broker_claimable backing scope."""

    import threading

    from access_catalog.http_routes import classify_http_request
    from access_control.standard_grants import INTERNET_SET, standard_grants as real_standard_grants

    service, clock = world
    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id == INTERNET_SET)
        ],
    )
    task_id = "task-exa-race"
    internet_target = TargetRefV1(kind=TargetKind.TOOL_SET, id=INTERNET_SET)
    lead = AgentPrincipal("agent_lead", "TeamArchitect", "team_lead", TEAM, work_id=task_id)
    worker = AgentPrincipal("agent_boa", "BackgroundOperationsAgent", "worker", TEAM, work_id=task_id)
    # Agents hold reusable access; BOB holds two unbound one-time grants on tool_set:internet.
    service.grant_by_person(
        ALICE,
        spec(LEAD_TYPE, internet_target, READ, lifetime=GrantLifetime.UNTIL_REVOKED, for_person_id=BOB.person_id),
    )
    service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            internet_target,
            READ,
            lifetime=GrantLifetime.TASK,
            task_id=task_id,
            for_person_id=BOB.person_id,
        ),
    )
    user_bob = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)
    p1 = service.store.create(
        GrantV1(
            grant_id="grant-bob-internet-1",
            team_id=TEAM,
            subject=user_bob,
            target=internet_target,
            level=READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=task_id,
            uses_remaining=1,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
        )
    )
    clock.now += timedelta(seconds=1)
    # Two uses on the fallback grant make any accidental second decrement by the broker observable.
    p2 = service.store.create(
        GrantV1(
            grant_id="grant-bob-internet-2",
            team_id=TEAM,
            subject=user_bob,
            target=internet_target,
            level=READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id=task_id,
            uses_remaining=2,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id),
            created_at_utc=clock(),
        )
    )
    fn_res = service.catalog.resolve_function("exa_search")
    exa_res = classify_http_request(service.catalog.tools["http:exa"], "POST", "/search")
    checks = (
        OperationCheck(fn_res, hand_on_for_task=True),
        OperationCheck(exa_res, hand_on_for_task=True, broker_claimable=True),
    )

    # Synchronize both calls right before consume_all so both pick p1 first; one loses and retries onto p2.
    barrier = threading.Barrier(2, timeout=10)
    first_wave_done = threading.Event()
    orig_consume_all = service.store.consume_all
    conflicts = 0
    conflict_lock = threading.Lock()

    def gated_consume_all(*args, **kwargs):
        nonlocal conflicts
        if not first_wave_done.is_set():
            if barrier.wait() == 0:
                first_wave_done.set()
        try:
            return orig_consume_all(*args, **kwargs)
        except AccessStoreConflict:
            with conflict_lock:
                conflicts += 1
            raise

    service.store.consume_all = gated_consume_all  # type: ignore[method-assign]
    results: dict[str, tuple] = {}
    calls = (
        ("lead", lead, "tool_call:exa-race-lead"),
        ("worker", worker, "tool_call:exa-race-worker"),
    )

    def run(name: str, agent: AgentPrincipal, op_id: str) -> None:
        results[name] = service.decide_all(
            agent=agent,
            person=BOB,
            checks=checks,
            task_id=task_id,
            operation_id=op_id,
        )

    try:
        threads = [threading.Thread(target=run, args=call) for call in calls]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(15)
    finally:
        service.store.consume_all = orig_consume_all  # type: ignore[method-assign]

    assert conflicts == 1
    assert len(results["lead"]) == 2 and all(d.allowed for d in results["lead"])
    assert len(results["worker"]) == 2 and all(d.allowed for d in results["worker"])

    by_grant = {
        results[name][0].consumed_grant_ids: (agent, op_id) for name, agent, op_id in calls
    }
    assert set(by_grant) == {(p1.grant_id,), (p2.grant_id,)}
    winner_agent, winner_op_id = by_grant[(p1.grant_id,)]
    retried_agent, retried_op_id = by_grant[(p2.grant_id,)]
    assert service.store.get(p1.grant_id).uses_remaining == 0
    assert service.store.get(p2.grant_id).uses_remaining == 1

    # Both the first winner and the _drop_grant_candidate retry recorded the backing broker scope.
    with service.store._connect() as conn:
        winner_row = conn.execute(
            "SELECT tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (p1.grant_id, winner_op_id),
        ).fetchone()
        retried_row = conn.execute(
            "SELECT tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (p2.grant_id, retried_op_id),
        ).fetchone()
    assert winner_row is not None
    assert (winner_row["tool_id"], winner_row["operation"], winner_row["broker_claimed_at"]) == (
        "http:exa",
        "route:search",
        None,
    )
    assert retried_row is not None
    assert (retried_row["tool_id"], retried_row["operation"], retried_row["broker_claimed_at"]) == (
        "http:exa",
        "route:search",
        None,
    )

    # Broker claims the retried call's hook-held use once without decrementing p2 a second time.
    broker_retried = service.decide(
        agent=retried_agent,
        person=BOB,
        resolution=exa_res,
        task_id=task_id,
        operation_id=retried_op_id,
        claim_broker_use=True,
    )
    assert broker_retried.allowed
    assert broker_retried.consumed_grant_ids == (p2.grant_id,)
    assert service.store.get(p2.grant_id).uses_remaining == 1
    with service.store._connect() as conn:
        retried_claimed_ts = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (p2.grant_id, retried_op_id),
        ).fetchone()["broker_claimed_at"]
    assert retried_claimed_ts is not None

    # Broker claims the winning call's hook-held use on p1 once without touching p2's remaining use.
    broker_winner = service.decide(
        agent=winner_agent,
        person=BOB,
        resolution=exa_res,
        task_id=task_id,
        operation_id=winner_op_id,
        claim_broker_use=True,
    )
    assert broker_winner.allowed
    assert broker_winner.consumed_grant_ids == (p1.grant_id,)
    assert service.store.get(p1.grant_id).uses_remaining == 0
    assert service.store.get(p2.grant_id).uses_remaining == 1
    with service.store._connect() as conn:
        winner_claimed_ts = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (p1.grant_id, winner_op_id),
        ).fetchone()["broker_claimed_at"]
    assert winner_claimed_ts is not None

    # Replaying the retried call's op_id cannot claim a second time: it spends p2's remaining use, then refuses.
    clock.now += timedelta(seconds=10)
    broker_retried_replay = service.decide(
        agent=retried_agent,
        person=BOB,
        resolution=exa_res,
        task_id=task_id,
        operation_id=retried_op_id,
        claim_broker_use=True,
    )
    assert broker_retried_replay.allowed
    assert service.store.get(p2.grant_id).uses_remaining == 0
    with service.store._connect() as conn:
        retried_claimed_ts_after = conn.execute(
            "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id = ? AND operation_id = ?",
            (p2.grant_id, retried_op_id),
        ).fetchone()["broker_claimed_at"]
    assert retried_claimed_ts_after == retried_claimed_ts

    assert not service.decide(
        agent=retried_agent,
        person=BOB,
        resolution=exa_res,
        task_id=task_id,
        operation_id=retried_op_id,
        claim_broker_use=True,
    ).allowed
    assert not service.decide(
        agent=winner_agent,
        person=BOB,
        resolution=exa_res,
        task_id=task_id,
        operation_id=winner_op_id,
        claim_broker_use=True,
    ).allowed
