"""Deciding an access request once, and keeping grant records consistent, with real Cedar and SQLite.

Each test reproduces a concurrency defect found in the 2026-10-17 audit, or
in its review, on the real code: two processes (the gateway and the manager,
or two gateway threads) share one access store file. A person's decision now
stores its grants and its outcome in one transaction, so:

- a decision that fails, or cannot write at all, stores nothing, and a later
  Deny leaves no access (a failed approval used to leave its grants);
- a second decision, a withdrawal or another writer waits for the decision
  and never sees or builds on a grant before its outcome is stored (the loser
  of two approvals used to revoke the winner's grants, and a person's own
  grant or a worker's hand-down made in between was lost with the decision);
- access in force before the decision is replaced only together with the
  outcome, and a closed request denies its waiting hand-downs.

Also: "one entry per tool" is planned inside the write transaction (two
grants stored at once both landed, or a tool grant beside its tool set), two
account links stored at once leave one active, a grant carrying the approval
id of a request that was not granted (only an older version left such
grants) is ended, and a change applied at the decision renews its claim.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from access_catalog.catalog import load_catalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService, HandDownRefused
from access_control.entities import agent_role_resolver
from access_control.requests import AccessRequests
from access_control.starter_profiles import apply_starter_profile
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessReviewChoice,
    AccountLinkV1,
    DelegationMode,
    GrantKind,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    LinkOwnerKind,
    LinkPurpose,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import (
    AccessRepository,
    DecisionClaim,
    DecisionClaimLost,
    DecisionInProgress,
)
from storage.config import resolve_storage_settings
from tests.test_access_requests import (
    BINARY,
    LEAD,
    OWNER,
    SCHEDULES,
    TEAM,
    WORKER,
    X_POSTS,
    RecordingInbox,
    ask,
    uses,
)

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")

LEAD_SUBJECT = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{LEAD}")
STANDARD_SET = TargetRefV1(kind=TargetKind.TOOL_SET, id="standard")
CREATE_JOB = "fn:schedules#create_scheduled_job"
READ_JOBS = "fn:schedules#prepare_scheduled_job_access"


class Clock:
    """A clock the test moves forward (claims run out after ``DECISION_CLAIM_SECONDS``)."""

    def __init__(self) -> None:
        self.now = datetime.now(timezone.utc)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


@dataclass
class World:
    gateway: AccessRequests
    manager: AccessRequests
    clock: Clock
    db: Path
    request_id: str = ""

    @property
    def store(self) -> AccessRepository:
        return self.gateway.service.store

    def approval_grants(self, request_id: str) -> list[GrantV1]:
        """Grants in force or waiting that carry the request's approval id."""

        return [
            grant
            for grant in self.store.for_status(TEAM, (GrantStatus.ACTIVE, GrantStatus.PENDING))
            if grant.approval_id == request_id
        ]


@pytest.fixture
def world(tmp_path: Path):
    db = tmp_path / "manager.db"
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db)}})
    clock = Clock()

    def side() -> AccessRequests:
        service = AccessService(
            store=AccessRepository(storage),
            catalog=load_catalog(None),
            cedar=CedarAccessClient(binary=str(BINARY)),
            team_id=TEAM,
            agent_role_of=agent_role_resolver(LEAD),
            clock=clock,
        )
        return AccessRequests(service=service, inbox=RecordingInbox(), lead_agent_type=LEAD)

    gateway, manager = side(), side()
    yield World(gateway, manager, clock, db)
    gateway.service.cedar.close()
    manager.service.cedar.close()


def careful_request(world: World) -> str:
    apply_starter_profile(world.gateway.service, OWNER, "careful", lead_agent_type=LEAD)
    outcome = ask(world.gateway)
    assert outcome.waiting
    return outcome.request.request_id


# -- deciding once ------------------------------------------------------------------------


def test_a_failure_while_storing_the_outcome_stores_none_of_the_decisions_grants(world, monkeypatch) -> None:
    request_id = careful_request(world)
    [standard] = [grant for grant in world.store.for_subjects(TEAM, [LEAD_SUBJECT]) if grant.target == STANDARD_SET]

    def locked(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")

    def no_undo(*_args, **_kwargs):
        raise AssertionError("nothing needs taking back: the decision's grants were never stored")

    monkeypatch.setattr(world.store, "finish_request", locked)
    monkeypatch.setattr(world.gateway.service, "revoke", no_undo)
    with pytest.raises(HandDownRefused, match="couldn't be saved because the access store was busy"):
        world.gateway.decide(request_id, OWNER, AccessReviewChoice.APPROVE_READ)
    monkeypatch.undo()

    assert world.approval_grants(request_id) == []
    assert world.store.get(standard.grant_id).status is GrantStatus.ACTIVE, "access in force before stays"
    assert world.store.get_request(request_id).status is AccessRequestStatus.WAITING
    assert not uses(world.gateway, WORKER, OWNER, CREATE_JOB)


def _while_deciding(world: World, monkeypatch, other, *, fail: bool = False) -> tuple[object, object]:
    """Decide (approve) with ``other`` running in a second thread while the decision's transaction is open.

    The decision pauses after storing its grants and before its outcome and
    gives the other thread up to a second to finish: it reads, then waits for
    the write lock the decision holds (code that stored grants before the
    outcome let it finish against the undecided grants). With ``fail`` the
    decision then fails, so it stores nothing. Returns (the decision's result
    or error, the other thread's result or error).
    """

    uses(world.manager, WORKER, OWNER, CREATE_JOB)  # start the manager's evaluator before the window
    store = world.store
    original = store.finish_request
    outcomes: dict[str, object] = {}
    started = threading.Event()

    def run_other() -> None:
        started.set()
        try:
            outcomes["other"] = other()
        except BaseException as exc:  # noqa: BLE001 - returned to the test
            outcomes["other"] = exc

    thread = threading.Thread(target=run_other)

    def finish_after_other_started(updated, **kwargs):
        thread.start()
        assert started.wait(5)
        thread.join(1.0)  # well under the other side's 2.5 s busy timeout
        if fail:
            raise sqlite3.OperationalError("database is locked")
        return original(updated, **kwargs)

    monkeypatch.setattr(store, "finish_request", finish_after_other_started)
    try:
        outcomes["decision"] = world.gateway.decide(world.request_id, OWNER, AccessReviewChoice.APPROVE)
    except BaseException as exc:  # noqa: BLE001 - returned to the test
        outcomes["decision"] = exc
    thread.join(10)
    monkeypatch.undo()
    return outcomes["decision"], outcomes["other"]


def careful_withdrawn_request_with_grant(world: World) -> GrantV1:
    """A withdrawn request that an older version still stored a grant for."""

    outcome = ask(world.gateway, target=X_POSTS)
    request = world.store.get_request(outcome.request.request_id)
    world.manager.withdraw(request.request_id, why="The task ended first.")
    [lead_spec, *_rest] = world.gateway.approval_specs(
        request,
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.UNTIL_REVOKED,
        expires_at=None,
        granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
    )
    return world.gateway.service.grant_by_person(OWNER, lead_spec.model_copy(update={"approval_id": request.request_id}))


# -- one entry per tool, planned inside the write transaction -------------------------


def _store_after_both_planned(world: World, monkeypatch, *calls) -> list[object]:
    """Run ``calls`` at once in two threads, both past their checks before either writes."""

    barrier = threading.Barrier(len(calls))
    for side in (world.gateway, world.manager):
        original = side.service.store.store_planned

        def store_planned(grant, plan, _original=original, **kwargs):
            barrier.wait(10)
            return _original(grant, plan, **kwargs)

        monkeypatch.setattr(side.service.store, "store_planned", store_planned)
    results: list[object] = [None] * len(calls)
    errors: list[BaseException] = []

    def run(index: int, call) -> None:
        try:
            results[index] = call()
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=(index, call)) for index, call in enumerate(calls)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    return results


def test_two_first_calls_at_once_store_one_task_grant(world, monkeypatch) -> None:
    apply_starter_profile(world.gateway.service, OWNER, "trusted", lead_agent_type=LEAD)

    def first_call(side: AccessRequests):
        return lambda: side.service.hand_on_for_task(WORKER, OWNER, SCHEDULES, AccessLevel.WRITE, "task-1")

    first, second = _store_after_both_planned(world, monkeypatch, first_call(world.gateway), first_call(world.manager))

    held = [
        grant
        for grant in world.store.for_subjects(TEAM, [WORKER.type_subject()])
        if grant.target == SCHEDULES and grant.kind is GrantKind.ACCESS
    ]
    assert len(held) == 1, held
    assert first.grant_id == second.grant_id == held[0].grant_id, "the second call got the first one's grant"


# -- account links ---------------------------------------------------------------------


def _link(link_id: str, key: str, at: datetime) -> AccountLinkV1:
    return AccountLinkV1(
        link_id=link_id,
        team_id=TEAM,
        tool_id="cli:x",
        owner_kind=LinkOwnerKind.PERSON,
        owner_id=OWNER.person_id,
        credential_key=key,
        created_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
        created_at_utc=at,
    )


def _active_x_links(store: AccessRepository) -> list[str]:
    return [link.link_id for link in store.list_links(TEAM, purpose=LinkPurpose.ACCOUNT) if link.tool_id == "cli:x"]


def test_the_store_refuses_a_second_active_link_for_one_tool_and_owner(world) -> None:
    world.store.create_link(_link("link_a", "x_account_a", world.clock()))
    row = sqlite3.connect(str(world.db)).execute("SELECT * FROM access_account_links").fetchone()
    with sqlite3.connect(str(world.db)) as conn, pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO access_account_links VALUES (?,?,?,?,?,?,?,?,?,?,?)", ("link_b", *row[1:])
        )


# -- waiting hand-downs end with their request -------------------------------------------


def _lead_asks_each_time(world: World) -> None:
    """The team lead holds read-and-change on schedules that it may hand on only after asking the owner."""

    world.gateway.service.grant_by_person(
        OWNER,
        GrantV1(
            grant_id="new",
            team_id=TEAM,
            subject=LEAD_SUBJECT,
            target=SCHEDULES,
            level=AccessLevel.WRITE,
            delegation_depth=1,
            delegation_mode=DelegationMode.ASK_OWNER,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            created_at_utc=world.clock(),
        ),
    )


def _close(world: World, request_id: str, how: str) -> None:
    if how == "deny":
        assert world.gateway.decide(request_id, OWNER, AccessReviewChoice.DENY).status is AccessRequestStatus.DENIED
    else:
        assert world.manager.withdraw(request_id, why="The task ended first.").status is AccessRequestStatus.WITHDRAWN


@pytest.mark.parametrize("how", ["deny", "withdraw"])
def test_a_closed_request_denies_its_waiting_hand_down(world, how) -> None:
    _lead_asks_each_time(world)
    outcome = ask(world.gateway)
    [pending_id] = outcome.request.grant_ids
    assert world.store.get(pending_id).status is GrantStatus.PENDING

    _close(world, outcome.request.request_id, how)

    assert world.store.get(pending_id).status is GrantStatus.DENIED, "a closed request leaves nothing waiting"


# -- access in force before a decision ends only with its outcome -----------------------


def _lead_reads_x_and_worker_holds_it(world: World) -> GrantV1:
    """An earlier approval: the team lead keeps read on X and hands it to the worker's task."""

    apply_starter_profile(world.gateway.service, OWNER, "careful", lead_agent_type=LEAD)
    first = ask(world.gateway, target=X_POSTS)
    world.gateway.decide(first.request.request_id, OWNER, AccessReviewChoice.APPROVE_READ)
    [read_grant] = [g for g in world.store.for_subjects(TEAM, [LEAD_SUBJECT]) if g.target == X_POSTS]
    assert read_grant.level is AccessLevel.READ and uses(world.gateway, WORKER, OWNER, "cli:x#auth.status")
    return read_grant


# -- claims: changes applied at the decision ---------------------------------------------


def test_a_change_whose_claim_was_taken_over_stores_no_outcome(world) -> None:
    request_id = careful_request(world)
    now = world.clock()
    first = DecisionClaim(request_id, "decision_first")
    world.store.claim_decision(request_id, claim_id=first.claim_id, at=now, until=now + timedelta(seconds=1))
    world.clock.advance(2)
    world.store.claim_decision(
        request_id, claim_id="decision_second", at=world.clock(), until=world.clock() + timedelta(minutes=10)
    )
    request = world.store.get_request(request_id)

    with pytest.raises(DecisionClaimLost, match="another decision took it"):
        world.store.apply_together(
            TEAM,
            finish=lambda _plan: request.model_copy(update={"status": AccessRequestStatus.GRANTED}),
            claim_id=first.claim_id,
            actor=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
            at=world.clock(),
        )
    assert world.store.get_request(request_id).status is AccessRequestStatus.WAITING
    with pytest.raises(DecisionInProgress):
        world.store.claim_decision(request_id, claim_id="decision_third", at=world.clock(), until=world.clock())


# -- reading inside the write transaction, and the approval id column -----------------
