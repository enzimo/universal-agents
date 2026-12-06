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
    OperationCheck,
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
