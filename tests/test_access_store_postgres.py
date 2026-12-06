"""The access store and the person departure store on a real PostgreSQL server, under concurrent writers.

PostgreSQL's default READ COMMITTED isolation lets two transactions read the
same rows before either writes, so the access store's read-then-write steps
(claiming an approved change, a person's settings, the data folder name check,
claims, the event sequence, the previous account link, the one-entry plan)
need its transaction-level write lock (``ACCESS_STORE_WRITE_LOCK_KEY``). Each
test pauses the first writer right after its read, so without the lock the
second writer would read the same state (the defect found in the 2026-10-17
audit). Holding a removed person's rows must never delete a row it did not
hold. Needs ``LIVE_TEST_POSTGRES_DSN``; each test gets its own schema.
"""

from __future__ import annotations

import os
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterator
from uuid import uuid4

import pytest

from access_control.grant_entries import plan_grants
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessRequestStatus,
    AccessRequestV1,
    GrantLifetime,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import (
    AccessRepository,
    AccessStoreConflict,
    ChangeClaimConflict,
    DecisionInProgress,
)
from storage.config import StorageSettings, resolve_storage_settings

pytestmark = [pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]

TEAM = "team_pg"
PERSON = "person_pg"
NOW = datetime(2026, 10, 17, 12, 0, tzinfo=timezone.utc)
# How long the first writer waits after its read; the second writer starts during it.
PAUSE_SECONDS = 0.5
OWNER = SubjectRefV1(kind=SubjectKind.USER, id="owner_pg")


@contextmanager
def postgres_storage() -> Iterator[StorageSettings]:
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is required for real PostgreSQL access store tests")
    schema = "access_test_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture
def settings() -> Iterator[StorageSettings]:
    with postgres_storage() as created:
        yield created


class _PausedAfterRead:
    """A connection that, after a statement matching ``marker``, signals ``read`` and waits."""

    def __init__(self, conn: Any, marker: str, read: threading.Event) -> None:
        self._conn = conn
        self._marker = marker
        self._read = read

    def __enter__(self) -> "_PausedAfterRead":
        self._conn.__enter__()
        return self

    def __exit__(self, *exc: object) -> object:
        return self._conn.__exit__(*exc)

    def execute(self, sql: str, params: object = None) -> Any:
        cursor = self._conn.execute(sql, params)
        if self._marker in sql and not self._read.is_set():
            self._read.set()
            time.sleep(PAUSE_SECONDS)
        return cursor

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def _race(first: AccessRepository, marker: str, first_call: Callable[[], Any], second_call: Callable[[], Any]) -> list[Any]:
    """Run ``first_call`` paused after its ``marker`` read, and ``second_call`` during the pause.

    Returns both outcomes (a result or the exception raised).
    """

    read = threading.Event()
    connect = first._connect
    first._connect = lambda: _PausedAfterRead(connect(), marker, read)  # type: ignore[method-assign]
    outcomes: list[Any] = [None, None]

    def run(index: int, call: Callable[[], Any]) -> None:
        try:
            outcomes[index] = call()
        except Exception as exc:  # noqa: BLE001 - returned to the test
            outcomes[index] = exc

    thread = threading.Thread(target=run, args=(0, first_call))
    thread.start()
    assert read.wait(10), "the first writer never reached its read"
    run(1, second_call)
    thread.join()
    return outcomes


def _request(request_id: str = "access_req_pg", status: AccessRequestStatus = AccessRequestStatus.WAITING) -> AccessRequestV1:
    return AccessRequestV1(
        request_id=request_id,
        team_id=TEAM,
        requester_agent_id="agent-pg",
        requester_agent_type="WebResearchAgent",
        person_id=PERSON,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE,
        reason="Track the report",
        status=status,
        created_at_utc=NOW,
    )


def test_claiming_an_approved_change_twice_at_once_applies_it_once(settings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    first.create_request(_request())
    first.finish_request(_request().model_copy(update={"status": AccessRequestStatus.GRANTED}))

    outcomes = _race(
        first,
        "applied=0",
        lambda: first.claim_change("access_req_pg", at=NOW),
        lambda: second.claim_change("access_req_pg", at=NOW),
    )

    claimed = [outcome for outcome in outcomes if isinstance(outcome, AccessRequestV1)]
    refused = [outcome for outcome in outcomes if isinstance(outcome, AccessStoreConflict)]
    assert len(claimed) == 1 and len(refused) == 1, outcomes


def test_two_decisions_claiming_one_request_at_once_let_one_proceed(settings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    first.create_request(_request())
    until = NOW + timedelta(minutes=10)

    outcomes = _race(
        first,
        "FROM access_request_claims",
        lambda: first.claim_decision("access_req_pg", claim_id="decision_a", at=NOW, until=until),
        lambda: second.claim_decision("access_req_pg", claim_id="decision_b", at=NOW, until=until),
    )

    assert sum(isinstance(outcome, AccessRequestV1) for outcome in outcomes) == 1, outcomes
    assert sum(isinstance(outcome, DecisionInProgress) for outcome in outcomes) == 1, outcomes


def test_two_grants_for_one_entry_stored_at_once_store_one(settings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect")

    def grant(grant_id: str) -> GrantV1:
        return GrantV1(
            grant_id=grant_id,
            team_id=TEAM,
            subject=subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            granted_by=OWNER,
            created_at_utc=NOW,
            for_person_id=PERSON,
        )

    def store(repository: AccessRepository, new: GrantV1) -> GrantV1:
        def plan():
            return plan_grants([new], repository.for_subjects(TEAM, [subject]), lambda _set: frozenset())

        return repository.store_planned(new, plan)[0]

    # The plan's read of the holder's grants runs inside the write transaction.
    stored = _race(
        first,
        "FROM access_grants WHERE team_id",
        lambda: store(first, grant("grant_a")),
        lambda: store(second, grant("grant_b")),
    )

    assert [held.grant_id for held in first.for_subjects(TEAM, [subject])] == ["grant_a"]
    assert [item.grant_id for item in stored] == ["grant_a", "grant_a"], "the second call got the first one's grant"


def _one_time_grant(grant_id: str, tool_id: str) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=TEAM,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
        level=AccessLevel.WRITE,
        lifetime=GrantLifetime.ONE_TIME,
        task_id="task-pg-1",
        uses_remaining=1,
        granted_by=OWNER,
        created_at_utc=NOW,
    )


def test_two_consume_all_calls_sharing_a_grant_at_once_allow_one(settings: StorageSettings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    first.create(_one_time_grant("g_pg_shared", "fn:changes"))
    first.create(_one_time_grant("g_pg_other", "fn:team_skills"))

    outcomes = _race(
        first,
        "FROM access_grants WHERE grant_id=",
        lambda: first.consume_all(("g_pg_other", "g_pg_shared"), at=NOW),
        lambda: second.consume_all(("g_pg_shared",), at=NOW),
    )

    succeeded = [o for o in outcomes if isinstance(o, tuple)]
    refused = [o for o in outcomes if isinstance(o, AccessStoreConflict)]
    assert len(succeeded) == 1 and len(refused) == 1, outcomes
    shared = first.get("g_pg_shared")
    other = first.get("g_pg_other")
    assert shared is not None and shared.uses_remaining == 0
    # Because first acquired the advisory write lock first, it consumed both;
    # if second had won, g_pg_other would still have 1 use remaining.
    expected_other = 0 if outcomes[0] == ("g_pg_other", "g_pg_shared") else 1
    assert other is not None and other.uses_remaining == expected_other


def test_consume_and_claim_change_at_once_claims_and_consumes_once(settings: StorageSettings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    first.create(_one_time_grant("g_pg_claim", "fn:changes"))
    first.create_request(_request("access_req_pg_atomic"))
    first.finish_request(_request("access_req_pg_atomic").model_copy(update={"status": AccessRequestStatus.GRANTED}))

    outcomes = _race(
        first,
        "applied=0",
        lambda: first.consume_and_claim_change(("g_pg_claim",), "access_req_pg_atomic", at=NOW),
        lambda: second.consume_and_claim_change(("g_pg_claim",), "access_req_pg_atomic", at=NOW),
    )

    claimed = [o for o in outcomes if isinstance(o, AccessRequestV1)]
    refused = [o for o in outcomes if isinstance(o, ChangeClaimConflict)]
    assert len(claimed) == 1 and len(refused) == 1, outcomes
    claim_grant = first.get("g_pg_claim")
    assert claim_grant is not None and claim_grant.uses_remaining == 0
    consumed_events = [e for e in first.events(TEAM, grant_id="g_pg_claim") if e.kind == "grant_consumed"]
    assert len(consumed_events) == 1
