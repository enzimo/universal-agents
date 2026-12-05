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
    AccountLinkStatus,
    AccountLinkV1,
    DataFolderRecordV1,
    GrantLifetime,
    GrantV1,
    LinkOwnerKind,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1, PersonSettingsV1
from custom_messages.endpoints import EndpointKind
from storage.access_repository import (
    AccessRepository,
    AccessStoreConflict,
    ChangeClaimConflict,
    DecisionInProgress,
)
from storage.config import StorageSettings, resolve_storage_settings
from storage.person_departure_repository import PersonDepartureRepository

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


def test_two_changes_to_one_persons_settings_at_once_keep_both(settings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    own = PersonModelProfileV1(
        kind=EndpointKind.OPENAI_COMPATIBLE, base_url="https://models.example.test/v1", model_id="own-model", tested_at_utc=NOW
    )

    def team_keys_off(current: PersonSettingsV1 | None) -> PersonSettingsV1:
        base = current or PersonSettingsV1(team_id=TEAM, person_id=PERSON, changed_at_utc=NOW)
        return base.model_copy(update={"uses_team_keys": False})

    def own_model(current: PersonSettingsV1 | None) -> PersonSettingsV1:
        base = current or PersonSettingsV1(team_id=TEAM, person_id=PERSON, changed_at_utc=NOW)
        return base.model_copy(update={"own_model": own})

    # The gateway turns team keys off while the broker saves the person's own model.
    _race(
        first,
        "FROM access_person_settings",
        lambda: first.change_person_settings(TEAM, PERSON, team_keys_off),
        lambda: second.change_person_settings(TEAM, PERSON, own_model),
    )

    stored = first.person_settings(TEAM, PERSON)
    assert stored is not None and stored.uses_team_keys is False and stored.own_model == own


def test_two_data_folders_with_one_name_at_once_register_one(settings, tmp_path) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)

    def folder(record_id: str) -> DataFolderRecordV1:
        return DataFolderRecordV1(
            record_id=record_id,
            team_id=TEAM,
            name="research",
            path=str(tmp_path),
            registered_by=OWNER,
            reason="Shared research data",
            created_at_utc=NOW,
        )

    outcomes = _race(
        first,
        "SELECT 1 FROM access_data_folders",
        lambda: first.register_data_folder(folder("data_folder_a")),
        lambda: second.register_data_folder(folder("data_folder_b")),
    )

    assert sum(isinstance(outcome, AccessStoreConflict) for outcome in outcomes) == 1, outcomes
    assert [record.name for record in first.data_folders(TEAM)] == ["research"]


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


def test_events_written_at_once_get_distinct_sequence_numbers(settings) -> None:
    stores = [AccessRepository(settings) for _ in range(6)]
    barrier = threading.Barrier(len(stores))

    def record(store: AccessRepository, index: int) -> None:
        barrier.wait(10)
        store.record_decision(TEAM, {"call": index}, at=NOW)

    threads = [threading.Thread(target=record, args=(store, index)) for index, store in enumerate(stores)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    with stores[0]._connect() as conn:
        sequences = [row[0] for row in conn.execute("SELECT sequence FROM access_events").fetchall()]
    assert sorted(sequences) == list(range(1, len(stores) + 1))


def test_two_links_stored_at_once_leave_one_active_link(settings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)

    def link(link_id: str) -> AccountLinkV1:
        return AccountLinkV1(
            link_id=link_id,
            team_id=TEAM,
            tool_id="cli:x",
            owner_kind=LinkOwnerKind.PERSON,
            owner_id=PERSON,
            credential_key=f"x_{link_id}",
            created_by=SubjectRefV1(kind=SubjectKind.USER, id=PERSON),
            created_at_utc=NOW,
        )

    _race(
        first,
        "FROM access_account_links WHERE team_id",
        lambda: first.create_link(link("link_a")),
        lambda: second.create_link(link("link_b")),
    )

    links = first.list_links(TEAM, purpose=None, include_revoked=True)
    assert sorted(item.status for item in links) == [AccountLinkStatus.ACTIVE, AccountLinkStatus.REVOKED]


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


def test_holding_a_person_never_deletes_a_row_it_did_not_hold(settings) -> None:
    departures = PersonDepartureRepository(settings)
    from storage.postgres_connection import connect_postgres

    with connect_postgres(settings.postgres_dsn) as conn:
        conn.execute(
            "CREATE TABLE pinned_memory_facts_active (fact_id TEXT PRIMARY KEY, canonical_user_id TEXT NOT NULL, "
            "bank TEXT NOT NULL, text TEXT NOT NULL)"
        )
        for fact_id in ("fact_1", "fact_2"):
            conn.execute(
                "INSERT INTO pinned_memory_facts_active VALUES (%s, %s, 'usermem', 'remembered')", (fact_id, PERSON)
            )
    connect = departures._connect
    written: list[str] = []

    class MemoryWrittenMeanwhile:
        """The hold's connection: just before it removes the memory rows, an agent saves one more."""

        def __init__(self) -> None:
            self._conn = connect()

        def __enter__(self) -> "MemoryWrittenMeanwhile":
            self._conn.__enter__()
            return self

        def __exit__(self, *exc: object) -> object:
            return self._conn.__exit__(*exc)

        def execute(self, sql: str, params: object = None) -> Any:
            if sql.startswith("DELETE FROM pinned_memory_facts_active") and not written:
                with connect_postgres(settings.postgres_dsn) as other:
                    other.execute(
                        "INSERT INTO pinned_memory_facts_active VALUES ('fact_3', %s, 'usermem', 'saved meanwhile')",
                        (PERSON,),
                    )
                written.append("fact_3")
            return self._conn.execute(sql, params)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._conn, name)

    departures._connect = MemoryWrittenMeanwhile  # type: ignore[method-assign]

    moved = departures.hold_person_records(TEAM, PERSON, at=NOW)

    assert written == ["fact_3"]
    with connect_postgres(settings.postgres_dsn) as conn:
        left = conn.execute("SELECT count(*) FROM pinned_memory_facts_active").fetchone()[0]
    assert left == 0 and moved == 3, "every row that left the table is held"
    assert departures.held_row_count(TEAM, PERSON) == 3
    departures._connect = connect  # type: ignore[method-assign]
    assert departures.restore_person_records(TEAM, PERSON) == 3


def test_an_older_store_with_two_active_links_keeps_the_newest_on_postgres(settings, caplog) -> None:
    import logging

    from storage.access_repository import ONE_ACTIVE_LINK_INDEX
    from storage.postgres_connection import connect_postgres

    store = AccessRepository(settings)

    def link(link_id: str, at: datetime, kind: LinkOwnerKind = LinkOwnerKind.PERSON, owner: str = PERSON) -> AccountLinkV1:
        return AccountLinkV1(
            link_id=link_id, team_id=TEAM, tool_id="cli:x", owner_kind=kind, owner_id=owner,
            credential_key=f"k_{link_id}", created_by=SubjectRefV1(kind=SubjectKind.USER, id=PERSON), created_at_utc=at,
        )

    store.create_link(link("link_new", NOW))
    store.create_link(link("link_team", NOW, LinkOwnerKind.TEAM, TEAM))
    older = link("link_old", NOW - timedelta(minutes=5))
    with connect_postgres(settings.postgres_dsn) as conn:  # a store from before the index
        conn.execute(f"DROP INDEX {ONE_ACTIVE_LINK_INDEX}")
        conn.execute(
            "INSERT INTO access_account_links (link_id, team_id, tool_id, owner_kind, owner_id, status, payload_json, "
            "created_at) VALUES (%s,%s,%s,%s,%s,'active',%s,%s)",
            ("link_old", TEAM, "cli:x", "person", PERSON, older.model_dump_json(), older.created_at_utc.isoformat()),
        )

    with caplog.at_level(logging.WARNING, logger="storage.access_repository"):
        reopened = AccessRepository(settings)

    assert sorted(item.link_id for item in reopened.list_links(TEAM, purpose=None)) == ["link_new", "link_team"]
    revoked = [(e.grant_id, e.detail.get("reason"), e.detail.get("replaced_by")) for e in reopened.events(TEAM)
               if e.kind == "account_link_revoked"]
    assert revoked == [("link_old", "duplicate_active_link", "link_new")]
    assert "revoked_link_id=link_old" in caplog.text
    caplog.clear()
    AccessRepository(settings)
    assert "account_link_duplicate_revoked" not in caplog.text


def test_an_older_store_gets_the_approval_id_column_on_postgres(settings) -> None:
    from storage.postgres_connection import connect_postgres

    store = AccessRepository(settings)
    store.create(
        GrantV1(
            grant_id="grant_old", team_id=TEAM, subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"), level=AccessLevel.READ, granted_by=OWNER,
            approval_id="access_req_old", created_at_utc=NOW, for_person_id=PERSON,
        )
    )
    with connect_postgres(settings.postgres_dsn) as conn:  # a store from before 2026-10-17
        conn.execute("ALTER TABLE access_grants DROP COLUMN approval_id")

    AccessRepository(settings)

    with connect_postgres(settings.postgres_dsn) as conn:
        assert [row[0] for row in conn.execute("SELECT approval_id FROM access_grants").fetchall()] == ["access_req_old"]
        assert conn.execute(
            "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() AND indexname = 'access_grants_approval'"
        ).fetchone()


def test_an_older_store_gets_the_purpose_column_and_index_on_postgres(settings) -> None:
    """In-place upgrade for ``access_account_links.purpose`` and the purpose-scoped active-link index on PostgreSQL."""

    import json

    from custom_messages.contracts.access_v2 import CredentialInjectionV1, InjectionPlacement, LinkPurpose
    from storage.access_repository import ONE_ACTIVE_LINK_INDEX, _LEGACY_ONE_ACTIVE_LINK_INDEX
    from storage.postgres_connection import connect_postgres

    store = AccessRepository(settings)
    original = store.create_link(
        AccountLinkV1(
            link_id="link_pre_purpose",
            team_id=TEAM,
            tool_id="http:gitea",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            credential_key="gitea_team",
            injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="Authorization", field="token"),),
            created_by=OWNER,
            created_at_utc=NOW,
        )
    )
    with connect_postgres(settings.postgres_dsn) as conn:
        for row in conn.execute("SELECT link_id, payload_json FROM access_account_links").fetchall():
            payload = json.loads(row[1])
            payload.pop("purpose", None)
            conn.execute("UPDATE access_account_links SET payload_json=%s WHERE link_id=%s", (json.dumps(payload), row[0]))
        conn.execute(f"DROP INDEX {ONE_ACTIVE_LINK_INDEX}")
        conn.execute("ALTER TABLE access_account_links DROP COLUMN purpose")
        conn.execute(
            f"CREATE UNIQUE INDEX {_LEGACY_ONE_ACTIVE_LINK_INDEX} "
            "ON access_account_links(team_id, tool_id, owner_kind, owner_id) WHERE status = 'active'"
        )
        conn.commit()

    upgraded = AccessRepository(settings)

    active = upgraded.active_link(TEAM, "http:gitea", LinkOwnerKind.TEAM, TEAM, purpose=LinkPurpose.ACCOUNT)
    assert active is not None and active.link_id == original.link_id and active.purpose is LinkPurpose.ACCOUNT
    gate = upgraded.create_link(
        AccountLinkV1(
            link_id="link_gate_pg",
            team_id=TEAM,
            tool_id="http:gitea",
            owner_kind=LinkOwnerKind.TEAM,
            owner_id=TEAM,
            purpose=LinkPurpose.GATE,
            credential_key="gitea_gate",
            injections=(CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate", field="secret"),),
            created_by=OWNER,
            created_at_utc=NOW,
        )
    )
    assert upgraded.active_link(TEAM, "http:gitea", LinkOwnerKind.TEAM, TEAM, purpose=LinkPurpose.GATE) == gate
    assert upgraded.active_link(TEAM, "http:gitea", LinkOwnerKind.TEAM, TEAM, purpose=LinkPurpose.ACCOUNT) == active
    with connect_postgres(settings.postgres_dsn) as conn:
        assert conn.execute(
            "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() AND indexname = %s",
            (ONE_ACTIVE_LINK_INDEX,),
        ).fetchone()
        assert (
            conn.execute(
                "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() AND indexname = %s",
                (_LEGACY_ONE_ACTIVE_LINK_INDEX,),
            ).fetchone()
            is None
        )


def test_a_grant_plan_reads_through_the_transactions_own_connection_on_postgres(settings, monkeypatch) -> None:
    import storage.access_repository as access_repository

    store = AccessRepository(settings)
    subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect")
    grant = GrantV1(
        grant_id="grant_new", team_id=TEAM, subject=subject, target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.READ, granted_by=OWNER, created_at_utc=NOW, for_person_id=PERSON,
    )
    connect = access_repository.connect_postgres
    opened: list[str] = []

    def counting(*args: Any, **kwargs: Any) -> Any:
        opened.append("connection")
        return connect(*args, **kwargs)

    def plan():
        held = store.for_subjects(TEAM, [subject])  # reads inside the write transaction
        store.get("grant_missing")
        return plan_grants([grant], held, lambda _set: frozenset())

    monkeypatch.setattr(access_repository, "connect_postgres", counting)
    stored, _plan = store.store_planned(grant, plan)

    assert stored.grant_id == "grant_new"
    assert opened == ["connection"], "one connection: the plan borrowed the write transaction's"


def test_two_decisions_on_postgres_take_turns_and_the_second_finds_the_request_decided(settings) -> None:
    first, second = AccessRepository(settings), AccessRepository(settings)
    first.create_request(_request())
    inside = threading.Event()
    outcomes: dict[str, Any] = {}

    def decide_first() -> None:
        with first.decision_transaction("access_req_pg", at=NOW) as request:
            inside.set()
            time.sleep(PAUSE_SECONDS)  # the second decision waits for the write lock meanwhile
            first.finish_request(request.model_copy(update={"status": AccessRequestStatus.GRANTED}))
        outcomes["first"] = "granted"

    thread = threading.Thread(target=decide_first)
    thread.start()
    assert inside.wait(10)
    try:
        with second.decision_transaction("access_req_pg", at=NOW):
            outcomes["second"] = "decided too"
    except AccessStoreConflict as exc:
        outcomes["second"] = str(exc)
    thread.join()

    assert outcomes["first"] == "granted"
    assert "already granted" in outcomes["second"]


def test_a_decisions_grant_writes_join_its_transaction_on_postgres(settings) -> None:
    # Without joining, a grant write inside the decision would open a second
    # connection and wait forever for the advisory lock the decision holds.
    store = AccessRepository(settings)
    store.create_request(_request())
    subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect")
    grant = GrantV1(
        grant_id="grant_decided", team_id=TEAM, subject=subject, target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.READ, granted_by=OWNER, approval_id="access_req_pg", created_at_utc=NOW, for_person_id=PERSON,
    )
    done = threading.Event()

    def decide() -> None:
        with store.decision_transaction("access_req_pg", at=NOW) as request:
            store.store_planned(grant, lambda: plan_grants([grant], store.for_subjects(TEAM, [subject]), lambda _s: frozenset()))
            store.finish_request(
                request.model_copy(update={"status": AccessRequestStatus.GRANTED, "grant_ids": ("grant_decided",)})
            )
        done.set()

    thread = threading.Thread(target=decide, daemon=True)
    thread.start()
    assert done.wait(10), "the decision's writes waited for its own lock"
    assert store.get("grant_decided").status.value == "active"
    assert store.get_request("access_req_pg").status is AccessRequestStatus.GRANTED
    assert store.grants_without_granted_outcome(TEAM) == []


def test_work_handed_to_another_thread_does_not_join_a_decision_on_postgres(settings) -> None:
    # asyncio.to_thread copies the context; before 2026-10-17 (third review)
    # the other thread joined the decision's connection and read its
    # uncommitted grant.
    import asyncio

    store = AccessRepository(settings)
    store.create_request(_request())
    subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect")
    grant = GrantV1(
        grant_id="grant_undecided", team_id=TEAM, subject=subject, target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.READ, granted_by=OWNER, approval_id="access_req_pg", created_at_utc=NOW, for_person_id=PERSON,
    )

    async def read_elsewhere() -> Any:
        return await asyncio.to_thread(store.get, "grant_undecided")

    with store.decision_transaction("access_req_pg", at=NOW) as request:
        store.store_planned(grant, lambda: plan_grants([grant], store.for_subjects(TEAM, [subject]), lambda _s: frozenset()))
        assert store.get("grant_undecided") is not None, "the deciding thread sees its own grant"
        assert asyncio.run(read_elsewhere()) is None, "another thread sees only what was committed"
        store.finish_request(request.model_copy(update={"status": AccessRequestStatus.GRANTED, "grant_ids": ("grant_undecided",)}))

    assert asyncio.run(read_elsewhere()).status.value == "active"


def test_tool_removal_apply_together_and_revoke_links_for_tools_on_postgres(settings) -> None:
    """F4: exercise apply_together(revoke_tool_ids=...) and revoke_links_for_tools on real PostgreSQL."""

    from custom_messages.contracts.access_v2 import (
        AccountSharing,
        AccountSharingV1,
        CredentialInjectionV1,
        GrantKind,
        GrantStatus,
        InjectionPlacement,
        LinkPurpose,
        ToolSetupState,
        ToolSetupStateV1,
    )

    store = AccessRepository(settings)
    later = NOW + timedelta(minutes=5)
    agent = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect")
    worker = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/Worker")

    def grant(
        grant_id: str,
        *,
        tool_id: str,
        kind: GrantKind = GrantKind.ACCESS,
        target_kind: TargetKind = TargetKind.TOOL,
        status: GrantStatus = GrantStatus.ACTIVE,
        subject: SubjectRefV1 = agent,
    ) -> GrantV1:
        return GrantV1(
            grant_id=grant_id,
            team_id=TEAM,
            kind=kind,
            subject=subject,
            target=TargetRefV1(kind=target_kind, id=tool_id),
            level=AccessLevel.FULL if kind is GrantKind.BLOCK else AccessLevel.READ,
            lifetime=GrantLifetime.UNTIL_REVOKED,
            status=status,
            granted_by=OWNER,
            created_at_utc=NOW,
            for_person_id=PERSON if kind is GrantKind.ACCESS else None,
        )

    def link(
        link_id: str,
        *,
        tool_id: str,
        owner_kind: LinkOwnerKind,
        owner_id: str,
        purpose: LinkPurpose = LinkPurpose.ACCOUNT,
    ) -> AccountLinkV1:
        injections = (
            (CredentialInjectionV1(placement=InjectionPlacement.HEADER, name="X-Gate", field="secret"),)
            if purpose is LinkPurpose.GATE
            else ()
        )
        return AccountLinkV1(
            link_id=link_id,
            team_id=TEAM,
            tool_id=tool_id,
            owner_kind=owner_kind,
            owner_id=owner_id,
            purpose=purpose,
            credential_key=f"cred_{link_id}",
            injections=injections,
            status=AccountLinkStatus.ACTIVE,
            created_by=OWNER,
            created_at_utc=NOW,
        )

    def setup_state(person_id: str, tool_id: str) -> ToolSetupStateV1:
        return ToolSetupStateV1(
            team_id=TEAM,
            person_id=person_id,
            tool_id=tool_id,
            state=ToolSetupState.READY,
            how="team_link",
            source="gateway",
            checked_at_utc=NOW,
            changed_at_utc=NOW,
        )

    # 1. apply_together(revoke_tool_ids=...) — grants, pending grants, blocks, links, setup states, account_sharing.
    store.create(grant("g_pg_active", tool_id="http:api"))
    store.create(grant("g_pg_pending", tool_id="http:api", status=GrantStatus.PENDING))
    store.create(grant("b_pg_tool", tool_id="http:api", kind=GrantKind.BLOCK, subject=worker))
    store.create(
        grant("b_pg_op", tool_id="http:api#route:delete", kind=GrantKind.BLOCK, target_kind=TargetKind.OPERATION, subject=worker)
    )
    store.create(grant("g_pg_sibling", tool_id="http:api.v2"))
    store.create(
        grant(
            "b_pg_sibling_op",
            tool_id="http:api.v2#route:delete",
            kind=GrantKind.BLOCK,
            target_kind=TargetKind.OPERATION,
            subject=worker,
        )
    )
    store.create_link(link("l_pg_team", tool_id="http:api", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM))
    store.create_link(link("l_pg_person", tool_id="http:api", owner_kind=LinkOwnerKind.PERSON, owner_id=PERSON))
    store.create_link(
        link("l_pg_gate", tool_id="http:api", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.GATE)
    )
    store.create_link(link("l_pg_sibling", tool_id="http:api.v2", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM))
    store.put_tool_setup_state(setup_state(PERSON, "http:api"))
    store.put_tool_setup_state(setup_state(PERSON, "http:api.v2"))
    for tool_id in ("http:api", "http:api.v2"):
        store.set_account_sharing(
            AccountSharingV1(
                team_id=TEAM,
                subject=tool_id,
                sharing=AccountSharing.PRIVATE,
                changed_by_person_id=OWNER.id,
                changed_at_utc=NOW,
            )
        )

    version_before = store.version(TEAM)
    checked_grants: list[str] = []

    def refuse_grants(live_grants: list[GrantV1]) -> None:
        checked_grants.extend(item.grant_id for item in live_grants)
        raise PermissionError("refused grants check")

    with pytest.raises(PermissionError, match="refused grants check"):
        store.apply_together(
            TEAM,
            revoke_tool_ids=("http:api",),
            check_tool_removal_grants=refuse_grants,
            actor=OWNER,
            at=later,
        )
    assert set(checked_grants) == {"g_pg_active", "g_pg_pending", "b_pg_tool", "b_pg_op"}
    assert store.version(TEAM) == version_before
    assert store.get("g_pg_active").status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get_link("l_pg_team").status is AccountLinkStatus.ACTIVE  # type: ignore[union-attr]
    assert store.account_sharing(TEAM, "http:api") is not None

    checked_links: list[str] = []

    def refuse_links(live_links: list[AccountLinkV1]) -> None:
        checked_links.extend(item.link_id for item in live_links)
        raise PermissionError("refused links check")

    with pytest.raises(PermissionError, match="refused links check"):
        store.apply_together(
            TEAM,
            revoke_tool_ids=("http:api",),
            check_tool_removal_grants=lambda _grants: None,
            check_tool_removal_links=refuse_links,
            actor=OWNER,
            at=later,
        )
    assert set(checked_links) == {"l_pg_team", "l_pg_person", "l_pg_gate"}
    assert store.version(TEAM) == version_before
    assert store.get("g_pg_active").status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get_link("l_pg_gate").status is AccountLinkStatus.ACTIVE  # type: ignore[union-attr]

    store.apply_together(
        TEAM,
        revoke_tool_ids=("http:api",),
        check_tool_removal_grants=lambda _grants: None,
        check_tool_removal_links=lambda _links: None,
        actor=OWNER,
        at=later,
    )
    assert store.version(TEAM) == version_before + 1
    for gid in ("g_pg_active", "g_pg_pending", "b_pg_tool", "b_pg_op"):
        assert store.get(gid).status is GrantStatus.REVOKED  # type: ignore[union-attr]
    assert store.get("g_pg_sibling").status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    assert store.get("b_pg_sibling_op").status is GrantStatus.ACTIVE  # type: ignore[union-attr]
    for lid in ("l_pg_team", "l_pg_person", "l_pg_gate"):
        assert store.get_link(lid).status is AccountLinkStatus.REVOKED  # type: ignore[union-attr]
    assert store.get_link("l_pg_sibling").status is AccountLinkStatus.ACTIVE  # type: ignore[union-attr]
    assert [(s.person_id, s.tool_id) for s in store.tool_setup_states(TEAM)] == [(PERSON, "http:api.v2")]
    assert store.account_sharing(TEAM, "http:api") is None
    assert store.account_sharing(TEAM, "http:api.v2") is not None

    # 2. revoke_links_for_tools — revokes grants, blocks, and links, clears setup states and account_sharing.
    store.create(grant("g_pg_direct_active", tool_id="http:gitea"))
    store.create(grant("g_pg_direct_pending", tool_id="http:gitea", status=GrantStatus.PENDING))
    store.create(
        grant(
            "b_pg_direct_op",
            tool_id="http:gitea#route:delete",
            kind=GrantKind.BLOCK,
            target_kind=TargetKind.OPERATION,
            subject=worker,
        )
    )
    store.create_link(link("l_pg_direct_acct", tool_id="http:gitea", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM))
    store.create_link(
        link("l_pg_direct_gate", tool_id="http:gitea", owner_kind=LinkOwnerKind.TEAM, owner_id=TEAM, purpose=LinkPurpose.GATE)
    )
    store.put_tool_setup_state(setup_state(PERSON, "http:gitea"))
    store.set_account_sharing(
        AccountSharingV1(
            team_id=TEAM,
            subject="http:gitea",
            sharing=AccountSharing.PRIVATE,
            changed_by_person_id=OWNER.id,
            changed_at_utc=NOW,
        )
    )

    version_before_direct = store.version(TEAM)
    revoked_links = store.revoke_links_for_tools(TEAM, ("http:gitea",), actor=OWNER, at=later)
    assert set(revoked_links) == {"l_pg_direct_acct", "l_pg_direct_gate"}
    assert store.version(TEAM) == version_before_direct + 1
    for gid in ("g_pg_direct_active", "g_pg_direct_pending", "b_pg_direct_op"):
        assert store.get(gid).status is GrantStatus.REVOKED  # type: ignore[union-attr]
    for lid in ("l_pg_direct_acct", "l_pg_direct_gate"):
        assert store.get_link(lid).status is AccountLinkStatus.REVOKED  # type: ignore[union-attr]
    assert [(s.person_id, s.tool_id) for s in store.tool_setup_states(TEAM)] == [(PERSON, "http:api.v2")]
    assert store.account_sharing(TEAM, "http:gitea") is None
    assert store.account_sharing(TEAM, "http:api.v2") is not None
    # Idempotent second call does not bump version again.
    assert store.revoke_links_for_tools(TEAM, ("http:gitea",), actor=OWNER, at=later) == []
    assert store.version(TEAM) == version_before_direct + 1


def test_waiting_for_task_filters_and_orders_on_postgres(settings) -> None:
    """C05: waiting_for_task filters optionally by agent_id/agent_type and orders by (created_at, request_id) on Postgres."""

    store = AccessRepository(settings)

    def _req(
        request_id: str,
        *,
        agent_id: str,
        agent_type: str,
        task_id: str = "task_pg_wait",
        created_at: datetime = NOW,
        status: AccessRequestStatus = AccessRequestStatus.WAITING,
    ) -> AccessRequestV1:
        return AccessRequestV1(
            request_id=request_id,
            team_id=TEAM,
            requester_agent_id=agent_id,
            requester_agent_type=agent_type,
            person_id=PERSON,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{agent_type}"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
            level=AccessLevel.READ,
            reason="postgres waiting_for_task test",
            task_id=task_id,
            work_id=task_id,
            status=status,
            created_at_utc=created_at,
        )

    store.create_request(_req("req_pg_b", agent_id="agent_w2", agent_type="WebResearchAgent", created_at=NOW))
    store.create_request(_req("req_pg_a", agent_id="agent_w1", agent_type="WebResearchAgent", created_at=NOW))
    store.create_request(
        _req("req_pg_c", agent_id="agent_lead", agent_type="TeamArchitect", created_at=NOW + timedelta(seconds=5))
    )
    store.create_request(
        _req(
            "req_pg_denied",
            agent_id="agent_w1",
            agent_type="WebResearchAgent",
            status=AccessRequestStatus.DENIED,
            created_at=NOW - timedelta(seconds=5),
        )
    )
    store.create_request(_req("req_pg_other", agent_id="agent_w1", agent_type="WebResearchAgent", task_id="task_other"))

    assert [r.request_id for r in store.waiting_for_task(TEAM, "task_pg_wait")] == [
        "req_pg_a",
        "req_pg_b",
        "req_pg_c",
    ]
    assert [r.request_id for r in store.waiting_for_task(TEAM, "task_pg_wait", agent_id="agent_w1")] == ["req_pg_a"]
    assert [r.request_id for r in store.waiting_for_task(TEAM, "task_pg_wait", agent_type="WebResearchAgent")] == [
        "req_pg_a",
        "req_pg_b",
    ]
    assert [
        r.request_id
        for r in store.waiting_for_task(TEAM, "task_pg_wait", agent_id="agent_w2", agent_type="WebResearchAgent")
    ] == ["req_pg_b"]

    store.create_request(
        _req(
            "req_pg_withdrawn_b",
            agent_id="agent_w2",
            agent_type="WebResearchAgent",
            status=AccessRequestStatus.WITHDRAWN,
            created_at=NOW + timedelta(seconds=10),
        )
    )
    store.create_request(
        _req(
            "req_pg_withdrawn_a",
            agent_id="agent_w1",
            agent_type="WebResearchAgent",
            status=AccessRequestStatus.WITHDRAWN,
            created_at=NOW + timedelta(seconds=10),
        )
    )
    assert [r.request_id for r in store.withdrawn_for_task(TEAM, "task_pg_wait", agent_type="WebResearchAgent")] == [
        "req_pg_withdrawn_a",
        "req_pg_withdrawn_b",
    ]
    assert [r.request_id for r in store.withdrawn_for_task(TEAM, "task_pg_wait", agent_id="agent_w1")] == [
        "req_pg_withdrawn_a"
    ]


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


def test_conditional_finish_request_guards_against_rebind_on_postgres(settings: StorageSettings) -> None:
    """C02 & C07: conditional finish_request refuses on PostgreSQL after rebind, and wins when it runs first."""

    from access_control.requests import CUSTODY_MOVE_WITHDRAWAL_REASON

    first, second = AccessRepository(settings), AccessRepository(settings)
    req = _request("access_req_pg_rebind").model_copy(
        update={"requester_agent_id": "agent_old", "requester_agent_type": "WebResearchAgent"}
    )
    first.create_request(req)
    withdrawn = req.model_copy(
        update={
            "status": AccessRequestStatus.WITHDRAWN,
            "decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON,
            "decided_at_utc": NOW,
        }
    )

    # 1. Rebind acquires the write lock first and commits agent_new -> finish_request must refuse.
    outcomes = _race(
        first,
        "FROM access_requests WHERE request_id=",
        lambda: first.rebind_requests(
            TEAM, ["access_req_pg_rebind"], agent_type="WebResearchAgent", to_agent_id="agent_new"
        ),
        lambda: second.finish_request(withdrawn, expected_requester_agent_id="agent_old"),
    )
    assert outcomes[0] == ["access_req_pg_rebind"], outcomes
    assert isinstance(outcomes[1], AccessStoreConflict), outcomes
    stored = first.get_request("access_req_pg_rebind")
    assert stored is not None
    assert stored.status is AccessRequestStatus.WAITING
    assert stored.requester_agent_id == "agent_new"

    # 2. Reverse order: finish_request acquires the write lock first -> commits WITHDRAWN; rebind never revives it.
    rev_first, rev_second = AccessRepository(settings), AccessRepository(settings)
    rev_req = _request("access_req_pg_rebind_rev").model_copy(
        update={"requester_agent_id": "agent_old", "requester_agent_type": "WebResearchAgent"}
    )
    rev_first.create_request(rev_req)
    rev_withdrawn = rev_req.model_copy(
        update={
            "status": AccessRequestStatus.WITHDRAWN,
            "decision_note": CUSTODY_MOVE_WITHDRAWAL_REASON,
            "decided_at_utc": NOW,
        }
    )
    rev_outcomes = _race(
        rev_first,
        "SELECT status, payload_json FROM access_requests WHERE request_id=",
        lambda: rev_first.finish_request(rev_withdrawn, expected_requester_agent_id="agent_old"),
        lambda: rev_second.rebind_requests(
            TEAM, ["access_req_pg_rebind_rev"], agent_type="WebResearchAgent", to_agent_id="agent_new"
        ),
    )
    assert isinstance(rev_outcomes[0], AccessRequestV1), rev_outcomes
    assert rev_outcomes[0].status is AccessRequestStatus.WITHDRAWN
    assert rev_outcomes[1] == [], rev_outcomes
    rev_stored = rev_first.get_request("access_req_pg_rebind_rev")
    assert rev_stored is not None
    assert rev_stored.status is AccessRequestStatus.WITHDRAWN
    assert rev_stored.requester_agent_id == "agent_old"
    assert rev_stored.decision_note == CUSTODY_MOVE_WITHDRAWAL_REASON
