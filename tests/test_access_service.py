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
from access_control.changes import ChangeProposalV1
from access_control.decisions import (
    AccessService,
    FolderCheck,
    HandDownRefused,
    MissingEvaluatedGrantsError,
    OperationCheck,
    _SideResult,
    _select_side_grant,
)
from access_control.entities import AgentPrincipal, PersonPrincipal, schedule_subject
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestKind,
    AccessRequestStatus,
    AccessRequestV1,
    ClassificationSource,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    OperationResolutionV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import AccessRepository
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


def spec(subject, target, level, **fields) -> GrantV1:
    return GrantV1(
        grant_id="new",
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
    send = service.catalog.resolve_function("send_message")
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


def test_person_side_one_time_grant_is_consumed_once_including_agent_none(world):
    """F14: person-side one-time grants are consumed on the first allowed call, with or without an agent."""

    service, _clock = world
    bob_subject = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)
    # Agent holds a lasting team-wide grant; Bob holds only a one-time grant for this task.
    service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, WRITE))
    person_grant = service.grant_by_person(
        ALICE,
        spec(bob_subject, PORTAINER, WRITE, lifetime=GrantLifetime.ONE_TIME, task_id="task-1", uses_remaining=1),
    )
    restart = portainer(service, "POST", "/api/stacks/1/restart")

    first = service.decide(agent=BOA, person=BOB, resolution=restart, task_id="task-1")
    assert first.allowed
    assert first.consumed_grant_ids == (person_grant.grant_id,)
    assert service.store.get(person_grant.grant_id).uses_remaining == 0

    second = service.decide(agent=BOA, person=BOB, resolution=restart, task_id="task-1")
    assert not second.allowed

    # Person-only decision (agent=None) also consumes a person-side one-time grant once.
    solo_grant = service.grant_by_person(
        ALICE,
        spec(bob_subject, PORTAINER, WRITE, lifetime=GrantLifetime.ONE_TIME, task_id="task-2", uses_remaining=1),
    )
    first_solo = service.decide(agent=None, person=BOB, resolution=restart, task_id="task-2")
    assert first_solo.allowed
    assert first_solo.consumed_grant_ids == (solo_grant.grant_id,)
    assert service.store.get(solo_grant.grant_id).uses_remaining == 0
    assert not service.decide(agent=None, person=BOB, resolution=restart, task_id="task-2").allowed


def test_cross_side_one_time_consumption_is_all_or_nothing_on_race(world, monkeypatch):
    """If the person-side one-time grant is spent in a race, the agent-side one-time grant keeps its use."""

    service, _clock = world
    bob_subject = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)
    agent_grant = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            PORTAINER,
            WRITE,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-race",
            uses_remaining=1,
        ),
    )
    person_grant = service.grant_by_person(
        ALICE,
        spec(bob_subject, PORTAINER, WRITE, lifetime=GrantLifetime.ONE_TIME, task_id="task-race", uses_remaining=1),
    )
    restart = portainer(service, "POST", "/api/stacks/1/restart")

    real_consume_all = service.store.consume_all

    def spend_person_before_consume(grant_ids, *, at):
        ids = tuple(grant_ids)
        assert set(ids) == {agent_grant.grant_id, person_grant.grant_id}
        real_consume_all((person_grant.grant_id,), at=at)
        return real_consume_all(ids, at=at)

    monkeypatch.setattr(service.store, "consume_all", spend_person_before_consume)
    denied = service.decide(agent=BOA, person=BOB, resolution=restart, task_id="task-race")
    assert not denied.allowed
    assert denied.consumed_grant_ids == ()
    assert service.store.get(agent_grant.grant_id).uses_remaining == 1


def test_unlimited_and_builtin_permits_preserve_one_time_grants_on_both_sides(world):
    """A side with an unlimited or built-in permit consumes nothing, keeping its one-time grant intact."""

    service, _clock = world
    worker_role = SubjectRefV1(kind=SubjectKind.ROLE, id=f"{TEAM}/worker")
    alice_subject = SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id)

    # Agent holds a lasting READ grant (via role) plus a one-time WRITE step-up grant (via agent type).
    service.grant_by_person(ALICE, spec(worker_role, GOOGLE, READ))
    step_up = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            GOOGLE,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-step",
            uses_remaining=1,
        ),
    )
    # Admin (ALICE) also holds a one-time person grant; std:admin already permits her side.
    admin_one_time = service.store.create(
        spec(
            alice_subject,
            PORTAINER,
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-step",
            uses_remaining=1,
        ).model_copy(update={"grant_id": "grant_admin_once"})
    )
    service.grant_by_person(ALICE, spec(BOA_TYPE, PORTAINER, WRITE))

    read_decision = service.decide(agent=BOA, person=ALICE, resolution=gog(service, ["gmail", "search", "x"]), task_id="task-step")
    assert read_decision.allowed
    assert read_decision.consumed_grant_ids == ()
    assert service.store.get(step_up.grant_id).uses_remaining == 1

    write_decision = service.decide(
        agent=BOA, person=ALICE, resolution=gog(service, ["gmail", "send", "--to", "a@b.c"]), task_id="task-step"
    )
    assert write_decision.allowed
    assert write_decision.consumed_grant_ids == (step_up.grant_id,)
    assert service.store.get(step_up.grant_id).uses_remaining == 0

    admin_decision = service.decide(
        agent=BOA, person=ALICE, resolution=portainer(service, "POST", "/api/stacks/1/restart"), task_id="task-step"
    )
    assert admin_decision.allowed
    assert admin_decision.consumed_grant_ids == ()
    assert service.store.get(admin_one_time.grant_id).uses_remaining == 1


def test_multiple_one_time_grants_on_one_side_consume_only_one_deterministically(world):
    """When two one-time grants both allow a side, only the lower-level/narrower/older one is spent."""

    service, clock = world
    worker_role = SubjectRefV1(kind=SubjectKind.ROLE, id=f"{TEAM}/worker")
    # 1. Level preference: READ is consumed before WRITE on a READ call.
    g_write = service.store.create(
        spec(
            worker_role,
            GOOGLE,
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-multi",
            uses_remaining=1,
        ).model_copy(update={"grant_id": "grant_a_write", "created_at_utc": clock.now - timedelta(minutes=5)})
    )
    g_read = service.store.create(
        spec(
            BOA_TYPE,
            GOOGLE,
            READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-multi",
            uses_remaining=1,
        ).model_copy(update={"grant_id": "grant_z_read", "created_at_utc": clock.now})
    )
    first = service.decide(agent=BOA, person=ALICE, resolution=gog(service, ["gmail", "search", "x"]), task_id="task-multi")
    assert first.allowed
    assert first.consumed_grant_ids == (g_read.grant_id,)
    assert service.store.get(g_read.grant_id).uses_remaining == 0
    assert service.store.get(g_write.grant_id).uses_remaining == 1

    # Second call (WRITE) now uses the preserved WRITE one-time grant.
    second = service.decide(
        agent=BOA, person=ALICE, resolution=gog(service, ["gmail", "send", "--to", "a@b.c"]), task_id="task-multi"
    )
    assert second.allowed
    assert second.consumed_grant_ids == (g_write.grant_id,)
    assert service.store.get(g_write.grant_id).uses_remaining == 0

    # 2. Narrowness preference: TOOL is consumed before TOOL_SET at the same level.
    g_set = service.store.create(
        spec(
            worker_role,
            TargetRefV1(kind=TargetKind.TOOL_SET, id="standard"),
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-narrow",
            uses_remaining=1,
        ).model_copy(update={"grant_id": "grant_set_write", "created_at_utc": clock.now - timedelta(minutes=5)})
    )
    g_tool = service.store.create(
        spec(
            BOA_TYPE,
            TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-narrow",
            uses_remaining=1,
        ).model_copy(update={"grant_id": "grant_tool_write", "created_at_utc": clock.now})
    )
    publish = service.catalog.resolve_function("publish_single_page_site")
    d_narrow = service.decide(agent=BOA, person=ALICE, resolution=publish, task_id="task-narrow")
    assert d_narrow.allowed
    assert d_narrow.consumed_grant_ids == (g_tool.grant_id,)
    assert service.store.get(g_tool.grant_id).uses_remaining == 0
    assert service.store.get(g_set.grant_id).uses_remaining == 1


def test_select_side_grant_fails_closed_when_grant_id_is_missing(world, caplog, monkeypatch):
    """C10: a matched grant id absent from the grant list logs an error and denies fail-closed."""

    service, _clock = world
    # 1. Direct unit test: missing grant id raises MissingEvaluatedGrantsError and logs the id.
    missing_result = _SideResult(
        allowed=True,
        grant_ids=("grant_ghost_1",),
        blocking=(),
        policy_ids=("grant:grant_ghost_1",),
    )
    with caplog.at_level("ERROR", logger="access_control.decisions"):
        with pytest.raises(MissingEvaluatedGrantsError) as exc_info:
            _select_side_grant(missing_result, [])
    assert exc_info.value.missing_ids == ("grant_ghost_1",)
    assert any("missing_evaluated_grants" in rec.message and "grant_ghost_1" in rec.message for rec in caplog.records)

    # Also fails closed when a built-in policy is present alongside an unknown grant id,
    # and when an allow has neither a built-in policy nor any grant id.
    mixed_missing = _SideResult(
        allowed=True,
        grant_ids=("grant_ghost_2",),
        blocking=(),
        policy_ids=("std:admin", "grant:grant_ghost_2"),
    )
    with pytest.raises(MissingEvaluatedGrantsError):
        _select_side_grant(mixed_missing, [])
    with pytest.raises(MissingEvaluatedGrantsError):
        _select_side_grant(_SideResult(allowed=True, grant_ids=(), blocking=(), policy_ids=()), [])

    # 2. Service-level fail-closed test: decide() turns MissingEvaluatedGrantsError into allowed=False.
    real_grant = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            PORTAINER,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-missing",
            uses_remaining=1,
        ),
    )
    restart = portainer(service, "POST", "/api/stacks/1/restart")
    monkeypatch.setattr(service, "_agent_side", lambda *_args, **_kwargs: (missing_result, []))
    denied = service.decide(agent=BOA, person=ALICE, resolution=restart, task_id="task-missing")
    assert not denied.allowed
    assert denied.consumed_grant_ids == ()
    assert service.store.get(real_grant.grant_id).uses_remaining == 1


def test_team_wide_one_time_grant_used_by_both_sides_is_consumed_once(world):
    """C11: one team-wide one-time grant matched on both sides (without shared- prefix) is spent once."""

    service, _clock = world
    team_subject = SubjectRefV1(kind=SubjectKind.TEAM, id=TEAM)
    team_grant = service.grant_by_person(
        ALICE,
        spec(
            team_subject,
            PORTAINER,
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-team-once",
            uses_remaining=1,
        ),
    )
    restart = portainer(service, "POST", "/api/stacks/1/restart")

    first = service.decide(agent=BOA, person=BOB, resolution=restart, task_id="task-team-once")
    assert first.allowed
    assert first.agent_grant_ids == (team_grant.grant_id,)
    assert first.person_grant_ids == (team_grant.grant_id,)
    assert first.consumed_grant_ids == (team_grant.grant_id,)
    assert service.store.get(team_grant.grant_id).uses_remaining == 0

    second = service.decide(agent=BOA, person=BOB, resolution=restart, task_id="task-team-once")
    assert not second.allowed


def test_decide_all_is_atomic_across_multiple_operations_and_sides(world, monkeypatch):
    """Checkpoint 2b: decide_all evaluates every check before consuming, deduplicates shared grants,
    consumes nothing when any check is denied, and rolls back every grant on a lost race."""

    service, _clock = world
    bob_subject = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)
    changes_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:changes")
    skills_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills")
    apply_res = service.catalog.resolve_function("apply_change")
    skill_res = OperationResolutionV1(
        tool_id="fn:team_skills",
        operation="change.team_skill_install",
        level=WRITE,
        source=ClassificationSource.TRUSTED,
    )

    # 1. Second check denied -> first check's one-time grant stays untouched.
    g_changes = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            changes_target,
            WRITE,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-1",
            uses_remaining=1,
        ),
    )
    service.grant_by_person(ALICE, spec(bob_subject, changes_target, WRITE))
    denied_pair = service.decide_all(
        agent=BOA,
        person=BOB,
        checks=(OperationCheck(apply_res), OperationCheck(skill_res)),
        task_id="task-all-1",
    )
    assert len(denied_pair) == 1 and not denied_pair[0].allowed
    assert denied_pair[0].tool_id == "fn:team_skills"
    assert service.store.get(g_changes.grant_id).uses_remaining == 1

    # 2. Grant one-time fn:team_skills on both sides, then simulate a race spending the person's grant
    #    before consume_all: every other grant keeps its use and the call is refused.
    g_skill_agent = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            skills_target,
            WRITE,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-1",
            uses_remaining=1,
        ),
    )
    g_skill_person = service.grant_by_person(
        ALICE,
        spec(
            bob_subject,
            skills_target,
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-1",
            uses_remaining=1,
        ),
    )
    real_consume_all = service.store.consume_all

    def spend_person_skill_first(grant_ids, *, at):
        ids = tuple(grant_ids)
        assert set(ids) == {g_changes.grant_id, g_skill_agent.grant_id, g_skill_person.grant_id}
        real_consume_all((g_skill_person.grant_id,), at=at)
        return real_consume_all(ids, at=at)

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "consume_all", spend_person_skill_first)
        raced = service.decide_all(
            agent=BOA,
            person=BOB,
            checks=(OperationCheck(apply_res), OperationCheck(skill_res)),
            task_id="task-all-1",
        )
    assert len(raced) == 1 and not raced[0].allowed
    assert service.store.get(g_changes.grant_id).uses_remaining == 1
    assert service.store.get(g_skill_agent.grant_id).uses_remaining == 1
    assert service.store.get(g_skill_person.grant_id).uses_remaining == 0

    # 3. Give the person a fresh one-time grant; decide_all now allows both checks and spends all three together.
    g_skill_person_2 = service.grant_by_person(
        ALICE,
        spec(
            bob_subject,
            skills_target,
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-1",
            uses_remaining=1,
        ),
    )
    allowed = service.decide_all(
        agent=BOA,
        person=BOB,
        checks=(OperationCheck(apply_res), OperationCheck(skill_res)),
        task_id="task-all-1",
    )
    assert len(allowed) == 2 and all(d.allowed for d in allowed)
    assert allowed[0].consumed_grant_ids == (g_changes.grant_id,)
    assert set(allowed[1].consumed_grant_ids) == {g_skill_agent.grant_id, g_skill_person_2.grant_id}
    for grant in (g_changes, g_skill_agent, g_skill_person_2):
        assert service.store.get(grant.grant_id).uses_remaining == 0

    # C14(2): decide_all with consume=False checks every operation and consumes nothing.
    g_dry_changes = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            changes_target,
            WRITE,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-dry",
            uses_remaining=1,
        ),
    )
    g_dry_skill_agent = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            skills_target,
            WRITE,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-dry",
            uses_remaining=1,
        ),
    )
    g_dry_skill_person = service.grant_by_person(
        ALICE,
        spec(
            bob_subject,
            skills_target,
            WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-all-dry",
            uses_remaining=1,
        ),
    )
    dry = service.decide_all(
        agent=BOA,
        person=BOB,
        checks=(OperationCheck(apply_res), OperationCheck(skill_res)),
        task_id="task-all-dry",
        consume=False,
    )
    assert len(dry) == 2 and all(d.allowed and d.consumed_grant_ids == () for d in dry)
    for grant in (g_dry_changes, g_dry_skill_agent, g_dry_skill_person):
        assert service.store.get(grant.grant_id).uses_remaining == 1

    # C14(3): two checks relying on the same one-time grant both succeed and consume it once.
    shared_pair = service.decide_all(
        agent=BOA,
        person=BOB,
        checks=(OperationCheck(skill_res), OperationCheck(skill_res)),
        task_id="task-all-dry",
    )
    assert len(shared_pair) == 2 and all(d.allowed for d in shared_pair)
    assert service.store.get(g_dry_skill_agent.grant_id).uses_remaining == 0
    assert service.store.get(g_dry_skill_person.grant_id).uses_remaining == 0
    assert service.store.get(g_dry_changes.grant_id).uses_remaining == 1


def test_decide_and_claim_change_atomic_paths(world, monkeypatch):
    """Checkpoint 2b: decide_and_claim_change handles denial, grant-race rollback, claim conflict, and success."""

    service, clock = world
    changes_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:changes")
    apply_res = service.catalog.resolve_function("apply_change")

    def make_approved_change(request_id: str) -> AccessRequestV1:
        req = AccessRequestV1(
            request_id=request_id,
            team_id=TEAM,
            kind=AccessRequestKind.CHANGE,
            change=ChangeProposalV1(
                change_id=f"chg_{request_id}",
                kind="team_skill_install",
                title="Install team skill",
                summary="Install a skill",
                plan_digest="digest-123",
                effect=("Installs skill",),
            ),
            requester_agent_id=BOA.agent_id,
            requester_agent_type=BOA.agent_type,
            person_id=ALICE.person_id,
            subject=BOA_TYPE,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:team_skills"),
            level=WRITE,
            reason="approved change",
            status=AccessRequestStatus.GRANTED,
            created_at_utc=clock.now,
        )
        service.store.create_request(req)
        return req

    # 1. Denied decision leaves the approved change unclaimed.
    req1 = make_approved_change("req_claim_1")
    denied, claimed = service.decide_and_claim_change(
        agent=BOA, person=ALICE, resolution=apply_res, task_id="task-claim", request_id=req1.request_id
    )
    assert not denied.allowed and claimed is None
    assert service.store.get_request(req1.request_id).applied_at_utc is None

    # 2. Grant-race (plain AccessStoreConflict) returns refusal and leaves the approval unclaimed.
    g_race = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            changes_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-claim",
            uses_remaining=1,
        ),
    )
    real_consume_and_claim = service.store.consume_and_claim_change

    def spend_before_claim(grant_ids, request_id, *, at):
        service.store.consume_all(grant_ids, at=at)
        return real_consume_and_claim(grant_ids, request_id, at=at)

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "consume_and_claim_change", spend_before_claim)
        raced, raced_claimed = service.decide_and_claim_change(
            agent=BOA, person=ALICE, resolution=apply_res, task_id="task-claim", request_id=req1.request_id
        )
    assert not raced.allowed and raced_claimed is None
    assert service.store.get(g_race.grant_id).uses_remaining == 0
    assert service.store.get_request(req1.request_id).applied_at_utc is None

    # 3. Retry with a fresh one-time grant claims the approval and consumes the grant in one transaction.
    g_ok = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            changes_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-claim",
            uses_remaining=1,
        ),
    )
    allowed, claimed_ok = service.decide_and_claim_change(
        agent=BOA, person=ALICE, resolution=apply_res, task_id="task-claim", request_id=req1.request_id
    )
    assert allowed.allowed and allowed.consumed_grant_ids == (g_ok.grant_id,)
    assert claimed_ok is not None and claimed_ok.applied_at_utc == clock.now
    assert service.store.get(g_ok.grant_id).uses_remaining == 0

    # 4. Already-claimed approval records a refused decision (F8), raises HandDownRefused,
    #    and leaves a fresh one-time grant intact.
    g_extra = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            changes_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-claim",
            uses_remaining=1,
        ),
    )
    events_before = len(service.store.events(TEAM))
    with pytest.raises(HandDownRefused):
        service.decide_and_claim_change(
            agent=BOA, person=ALICE, resolution=apply_res, task_id="task-claim", request_id=req1.request_id
        )
    assert service.store.get(g_extra.grant_id).uses_remaining == 1
    new_decisions = [
        event for event in service.store.events(TEAM)[events_before:] if event.kind == "decision"
    ]
    assert len(new_decisions) == 1
    assert new_decisions[0].detail["allowed"] is False
    assert new_decisions[0].detail["consumed_grant_ids"] == []
    assert "already applied" in new_decisions[0].detail["reason"].lower()

    # 5. C14(1): lasting access (no one-time grant to consume) still claims the approval atomically.
    service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            changes_target,
            WRITE,
            for_person_id=None,
            lifetime=GrantLifetime.UNTIL_REVOKED,
        ),
    )
    req2 = make_approved_change("req_claim_lasting")
    lasting_decision, lasting_claimed = service.decide_and_claim_change(
        agent=BOA, person=ALICE, resolution=apply_res, task_id="task-claim-lasting", request_id=req2.request_id
    )
    assert lasting_decision.allowed and lasting_decision.consumed_grant_ids == ()
    assert lasting_claimed is not None and lasting_claimed.request_id == req2.request_id
    assert service.store.get_request(req2.request_id).applied_at_utc is not None
    assert service.store.get(g_extra.grant_id).uses_remaining == 1
    with pytest.raises(HandDownRefused):
        service.decide_and_claim_change(
            agent=BOA, person=ALICE, resolution=apply_res, task_id="task-claim-lasting", request_id=req2.request_id
        )


def test_decide_operation_reusable_grant_ids_rechecks_cedar_and_constraints(world):
    """reusable_grant_ids lets one tool call re-check Cedar on spent operation grants without re-consuming."""

    service, clock = world
    unconfined_target = TargetRefV1(kind=TargetKind.TOOL, id="code:unconfined")
    unconfined_res = OperationResolutionV1(
        tool_id="code:unconfined", operation="run", level=FULL, source=ClassificationSource.TRUSTED
    )
    bob_subject = SubjectRefV1(kind=SubjectKind.USER, id=BOB.person_id)
    other_worker = AgentPrincipal("agent_other", "CodeAgent", "worker", TEAM)
    other_worker_type = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/CodeAgent")

    expires = clock.now + timedelta(minutes=10)
    g_agent = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            unconfined_target,
            FULL,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-reuse-op",
            uses_remaining=1,
            expires_at_utc=expires,
        ),
    )
    g_person = service.grant_by_person(
        ALICE,
        spec(
            bob_subject,
            unconfined_target,
            FULL,
            for_agent_type=BOA.agent_type,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-reuse-op",
            uses_remaining=1,
            expires_at_utc=expires,
        ),
    )
    first = service.decide(agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op")
    assert first.allowed
    reusable = frozenset(first.consumed_grant_ids)
    assert reusable == {g_agent.grant_id, g_person.grant_id}
    assert service.store.get(g_agent.grant_id).uses_remaining == 0
    assert service.store.get(g_person.grant_id).uses_remaining == 0

    # A second call without reusable_grant_ids is refused now that both grants are spent.
    assert not service.decide(agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op").allowed

    # Spare one-time grants added after consumption should stay untouched when reusable_grant_ids covers each side.
    g_agent_spare = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            unconfined_target,
            FULL,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-reuse-op",
            uses_remaining=1,
            expires_at_utc=expires,
        ),
    )
    g_person_spare = service.grant_by_person(
        ALICE,
        spec(
            bob_subject,
            unconfined_target,
            FULL,
            for_agent_type=BOA.agent_type,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-reuse-op",
            uses_remaining=1,
            expires_at_utc=expires,
        ),
    )
    assert g_agent_spare.grant_id != g_agent.grant_id
    assert g_person_spare.grant_id != g_person.grant_id

    # Re-evaluating with reusable_grant_ids allows and does not burn the spare grants.
    events_before = len(service.store.events(TEAM))
    reused = service.decide(
        agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op", reusable_grant_ids=reusable
    )
    assert reused.allowed and reused.consumed_grant_ids == ()
    assert service.store.get(g_agent_spare.grant_id).uses_remaining == 1
    assert service.store.get(g_person_spare.grant_id).uses_remaining == 1
    assert not [e for e in service.store.events(TEAM)[events_before:] if e.kind == "grant_consumed"]

    # Wrong task refuses even when reusable_grant_ids is passed.
    wrong_task = service.decide(
        agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-other", reusable_grant_ids=reusable
    )
    assert not wrong_task.allowed

    # Another agent type cannot reuse an agent-type-bound person grant.
    service.grant_by_person(
        ALICE,
        spec(
            other_worker_type,
            unconfined_target,
            FULL,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.TASK,
            task_id="task-reuse-op",
        ),
    )
    wrong_agent = service.decide(
        agent=other_worker,
        person=BOB,
        resolution=unconfined_res,
        task_id="task-reuse-op",
        reusable_grant_ids=reusable,
    )
    assert not wrong_agent.allowed

    # A block added mid-call still denies even with reusable_grant_ids.
    block = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            unconfined_target,
            FULL,
            kind=GrantKind.BLOCK,
            for_person_id=BOB.person_id,
            lifetime=GrantLifetime.TASK,
            task_id="task-reuse-op",
        ),
    )
    blocked = service.decide(
        agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op", reusable_grant_ids=reusable
    )
    assert not blocked.allowed and blocked.blocking_policy_ids

    # Remove the block, then verify expiry and revocation still deny reuse.
    service.revoke(block.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id))
    assert service.decide(
        agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op", reusable_grant_ids=reusable
    ).allowed

    clock.now = expires + timedelta(seconds=1)
    assert not service.decide(
        agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op", reusable_grant_ids=reusable
    ).allowed

    clock.now = expires - timedelta(seconds=1)
    service.revoke(g_agent.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id))
    service.revoke(g_agent_spare.grant_id, actor=SubjectRefV1(kind=SubjectKind.USER, id=ALICE.person_id))
    assert not service.decide(
        agent=BOA, person=BOB, resolution=unconfined_res, task_id="task-reuse-op", reusable_grant_ids=reusable
    ).allowed


def test_decide_all_mixed_operation_and_folder_checks_atomic(world, monkeypatch):
    """decide_all evaluates mixed OperationCheck and FolderCheck atomically in one consume_all transaction."""

    service, _clock = world
    shell_target = TargetRefV1(kind=TargetKind.TOOL, id="code:shell")
    shell_res = service.catalog.resolve_function("shell")
    folder_target = TargetRefV1(kind=TargetKind.FOLDER, id="data/reports")
    folder_check = FolderCheck(target_id="data/reports/q1.txt", is_file=True, level=WRITE)

    # 1. Operation allowed (one-time) + folder denied -> consumes nothing.
    g_shell = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            shell_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-mixed",
            uses_remaining=1,
        ),
    )
    denied = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(shell_res), folder_check),
        task_id="task-mixed",
    )
    assert len(denied) == 1 and not denied[0].allowed and denied[0].folder_id == "data/reports/q1.txt"
    assert service.store.get(g_shell.grant_id).uses_remaining == 1

    # 2. Race conflict on folder grant during consume_all rolls back the operation grant too.
    g_folder = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            folder_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-mixed",
            uses_remaining=1,
        ),
    )
    real_consume_all = service.store.consume_all

    def spend_folder_first(grant_ids, *, at):
        ids = tuple(grant_ids)
        assert set(ids) == {g_shell.grant_id, g_folder.grant_id}
        real_consume_all((g_folder.grant_id,), at=at)
        return real_consume_all(ids, at=at)

    with monkeypatch.context() as patch:
        patch.setattr(service.store, "consume_all", spend_folder_first)
        raced = service.decide_all(
            agent=BOA,
            person=ALICE,
            checks=(OperationCheck(shell_res), folder_check),
            task_id="task-mixed",
        )
    assert len(raced) == 1 and not raced[0].allowed
    assert service.store.get(g_shell.grant_id).uses_remaining == 1
    assert service.store.get(g_folder.grant_id).uses_remaining == 0

    # 3. With both unspent, decide_all consumes both together and returns both allowed decisions.
    g_folder_2 = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            folder_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-mixed",
            uses_remaining=1,
        ),
    )
    allowed_pair = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(shell_res), folder_check),
        task_id="task-mixed",
    )
    assert len(allowed_pair) == 2 and all(d.allowed for d in allowed_pair)
    assert allowed_pair[0].consumed_grant_ids == (g_shell.grant_id,)
    assert allowed_pair[1].consumed_grant_ids == (g_folder_2.grant_id,)
    assert service.store.get(g_shell.grant_id).uses_remaining == 0
    assert service.store.get(g_folder_2.grant_id).uses_remaining == 0


def test_decide_all_extra_checks_if_consuming(world):
    """extra_checks_if_consuming runs only when consume=True and primary checks would spend a one-time grant."""

    service, _clock = world
    publish_target = TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing")
    publish_res = service.catalog.resolve_function("publish_single_page_site")
    folder_target = TargetRefV1(kind=TargetKind.FOLDER, id="data/specs")
    folder_check = FolderCheck(target_id="data/specs/report.json", is_file=True, level=READ)

    calls = 0

    def extra_folder():
        nonlocal calls
        calls += 1
        return (folder_check,)

    # 0. Primary check denied -> callback not invoked, returns primary refusal.
    primary_denied = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(publish_res),),
        task_id="task-extra",
        extra_checks_if_consuming=extra_folder,
    )
    assert len(primary_denied) == 1 and not primary_denied[0].allowed
    assert primary_denied[0].tool_id == "fn:publishing" and calls == 0

    # 1. Primary one-time grant with consume=False -> callback not invoked, nothing consumed.
    g_pub = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            publish_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-extra",
            uses_remaining=1,
        ),
    )
    dry = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(publish_res),),
        task_id="task-extra",
        consume=False,
        extra_checks_if_consuming=extra_folder,
    )
    assert len(dry) == 1 and dry[0].allowed and calls == 0
    assert service.store.get(g_pub.grant_id).uses_remaining == 1

    # 2. Primary one-time grant with consume=True and extra folder denied -> callback invoked, grant unspent.
    denied = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(publish_res),),
        task_id="task-extra",
        extra_checks_if_consuming=extra_folder,
    )
    assert len(denied) == 1 and not denied[0].allowed and denied[0].folder_id == "data/specs/report.json"
    assert calls == 1
    assert service.store.get(g_pub.grant_id).uses_remaining == 1

    # 3. Grant one-time folder access -> both consumed atomically and reusable in the same call.
    g_folder = service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            folder_target,
            READ,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-extra",
            uses_remaining=1,
        ),
    )
    allowed = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(publish_res),),
        task_id="task-extra",
        extra_checks_if_consuming=extra_folder,
    )
    assert len(allowed) == 2 and all(d.allowed for d in allowed) and calls == 2
    consumed = frozenset(gid for d in allowed for gid in d.consumed_grant_ids)
    assert consumed == {g_pub.grant_id, g_folder.grant_id}
    assert service.store.get(g_pub.grant_id).uses_remaining == 0
    assert service.store.get(g_folder.grant_id).uses_remaining == 0

    # Follow-up primary check inside the same call only reuses already-spent grants -> callback not invoked.
    calls_before_reuse = calls
    reused_primary = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(publish_res),),
        task_id="task-extra",
        reusable_grant_ids=consumed,
        extra_checks_if_consuming=extra_folder,
    )
    assert len(reused_primary) == 1 and reused_primary[0].allowed
    assert reused_primary[0].consumed_grant_ids == () and calls == calls_before_reuse

    # Follow-up folder check inside the same call reuses the already-spent folder grant.
    rechecked = service.decide_folders(
        agent=BOA,
        person=ALICE,
        checks=(folder_check,),
        task_id="task-extra",
        reusable_grant_ids=consumed,
    )
    assert len(rechecked) == 1 and rechecked[0].allowed and rechecked[0].consumed_grant_ids == ()

    # 4. Primary covered by a lasting/task grant -> callback is skipped so normal caching stays intact.
    service.grant_by_person(
        ALICE,
        spec(
            BOA_TYPE,
            publish_target,
            WRITE,
            for_person_id=ALICE.person_id,
            lifetime=GrantLifetime.TASK,
            task_id="task-lasting",
        ),
    )
    calls_before = calls
    lasting = service.decide_all(
        agent=BOA,
        person=ALICE,
        checks=(OperationCheck(publish_res),),
        task_id="task-lasting",
        extra_checks_if_consuming=extra_folder,
    )
    assert len(lasting) == 1 and lasting[0].allowed and lasting[0].consumed_grant_ids == ()
    assert calls == calls_before
