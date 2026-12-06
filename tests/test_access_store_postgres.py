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
from access_control.people import PERSON_ROLE_ADMIN
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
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
    PersonStanding,
    TeamPersonV1,
    new_person_ref,
)
from custom_messages.contracts.person_settings_v1 import PersonModelProfileV1, PersonSettingsV1
from custom_transport.protocol1.dead_letters import dlq_stream_name
from model_providers.endpoints import EndpointKind
from storage.access_repository import AccessRepository, AccessStoreConflict, DecisionInProgress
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


def test_an_older_store_gives_its_people_references_on_postgres(settings) -> None:
    """The in-place upgrade step (plan decision 64) on PostgreSQL, whose rows are mappings, not tuples."""

    import json

    from storage.postgres_connection import connect_postgres

    store = AccessRepository(settings)
    store.replace_people(TEAM, [
        TeamPersonV1(person_ref=new_person_ref(), team_id=TEAM, person_id=person_id, standing=PersonStanding.ACTIVE,
                     roles=roles, changed_at_utc=NOW)
        for person_id, roles in (("owner_pg", ("owner", "admin")), (PERSON, ("member",)))
    ], at=NOW)
    with connect_postgres(settings.postgres_dsn) as conn:  # a store from before 0.10: no references anywhere
        for row in conn.execute("SELECT person_id, payload_json FROM access_people").fetchall():
            payload = json.loads(row[1])
            del payload["person_ref"]
            conn.execute("UPDATE access_people SET payload_json=%s WHERE person_id=%s", (json.dumps(payload), row[0]))
        conn.execute("DROP INDEX access_people_person_ref")
        conn.execute("ALTER TABLE access_people DROP COLUMN person_ref")
        conn.commit()

    upgraded = AccessRepository(settings)

    references = {person.person_id: person.person_ref for person in upgraded.team_people(TEAM)}
    assert set(references) == {"owner_pg", PERSON} and len(set(references.values())) == 2
    assert all(upgraded.team_person_by_ref(TEAM, reference).person_id == person_id
               for person_id, reference in references.items())
    assert {person.person_id: person.person_ref for person in AccessRepository(settings).team_people(TEAM)} == references
    with connect_postgres(settings.postgres_dsn) as conn:
        assert conn.execute(
            "SELECT 1 FROM pg_indexes WHERE schemaname = current_schema() AND indexname = 'access_people_person_ref'"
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


def test_a_copy_written_from_an_earlier_read_keeps_the_stored_reference_on_postgres(settings) -> None:
    store = AccessRepository(settings)
    first = store.record_person(TeamPersonV1(person_ref=new_person_ref(), team_id=TEAM, person_id=PERSON,
                                             standing=PersonStanding.ACTIVE, roles=("member",), changed_at_utc=NOW))
    stale = first.model_copy(update={"person_ref": new_person_ref()})
    assert store.replace_people(TEAM, [stale], at=NOW)[0].person_ref == first.person_ref
    assert store.record_person(stale).person_ref == first.person_ref
    assert store.team_person(TEAM, PERSON).person_ref == first.person_ref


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


def test_postgres_dlq_reported_notices_and_scan_cursors(settings: StorageSettings) -> None:
    """AccessRepository protocol 1 DLQ receipts and scan cursors work cleanly on real PostgreSQL (C02, C10, C20, C25)."""

    repo = AccessRepository(settings)
    now = datetime(2026, 11, 25, 12, 0, tzinfo=timezone.utc)
    other_team = "team_other"
    notice1 = AccessNoticeV1(
        notice_id="dlq-pg-notice-1",
        team_id=TEAM,
        recipient_roles=(PERSON_ROLE_ADMIN,),
        kind=AccessNoticeKind.MESSAGES_SET_ASIDE,
        title="Messages set aside",
        summary="2 messages set aside",
        created_at_utc=now,
    )
    receipts1 = [("worker-host-1", "a" * 64), ("worker-host-1", "b" * 64)]
    orig_key_a = ("UA1_PART_team_pg~0", 11, "A" * 43)
    orig_key_b = ("UA1_PART_team_pg~0", 12, "B" * 43)
    orig_map1 = {receipts1[0]: orig_key_a, receipts1[1]: orig_key_b}

    # Atomic insert of AccessNoticeV1 + per-copy receipts + per-original receipts (F2).
    created, inserted = repo.record_dlq_notice_report(
        TEAM, notice1, receipts1, original_keys=orig_map1, reported_at_utc=now
    )
    assert created is True and inserted == 2
    assert repo.dlq_reported_copy_keys(TEAM, receipts1) == set(receipts1)
    assert repo.dlq_reported_copy_keys(other_team, receipts1) == set()
    assert repo.dlq_reported_original_keys(TEAM, [orig_key_a, orig_key_b]) == {
        orig_key_a: notice1.notice_id,
        orig_key_b: notice1.notice_id,
    }
    assert repo.dlq_reported_original_keys(other_team, [orig_key_a]) == {}

    # Replaying the same receipts is a no-op even under a different notice_id (C02).
    notice_dup = notice1.model_copy(update={"notice_id": "dlq-pg-notice-dup"})
    created_dup, inserted_dup = repo.record_dlq_notice_report(
        TEAM, notice_dup, receipts1, original_keys=orig_map1, reported_at_utc=now + timedelta(minutes=1)
    )
    assert created_dup is False and inserted_dup == 0
    assert len(repo.notices_for(TEAM, person_id=OWNER.id, roles=(PERSON_ROLE_ADMIN,))) == 1

    # F2: Cross-runtime duplicate copy_id for an already-reported original writes NO second Inbox notice,
    # and records the duplicate copy_id as an alias pointing to the original notice_id.
    cross_runtime_copy = ("team-services", "c" * 64)
    notice_cross = notice1.model_copy(update={"notice_id": "dlq-pg-notice-cross"})
    created_cross, inserted_cross = repo.record_dlq_notice_report(
        TEAM,
        notice_cross,
        [cross_runtime_copy],
        original_keys={cross_runtime_copy: orig_key_a},
        reported_at_utc=now + timedelta(minutes=2),
    )
    assert created_cross is False and inserted_cross == 0
    assert repo.dlq_reported_copy_keys(TEAM, [cross_runtime_copy]) == {cross_runtime_copy}
    assert len(repo.notices_for(TEAM, person_id=OWNER.id, roles=(PERSON_ROLE_ADMIN,))) == 1

    # Batched lookup over >200 keys exercises chunking and distinguishes (runtime, copy_id) pairs (C20).
    many_keys = [("worker-host-2", f"{i:064x}") for i in range(250)]
    notice_many = notice1.model_copy(
        update={"notice_id": "dlq-pg-notice-many", "created_at_utc": now + timedelta(days=5)}
    )
    created_many, inserted_many = repo.record_dlq_notice_report(
        TEAM, notice_many, [receipts1[0], *many_keys], reported_at_utc=now + timedelta(days=5)
    )
    assert created_many is True and inserted_many == 250
    found = repo.dlq_reported_copy_keys(
        TEAM,
        [("other-runtime", receipts1[0][1]), receipts1[0], many_keys[0], many_keys[-1]],
    )
    assert found == {receipts1[0], many_keys[0], many_keys[-1]}

    # Pruning deletes only receipts (both copy and original tables) older than before_utc for the target team.
    notice_other = notice1.model_copy(update={"notice_id": "dlq-pg-notice-other", "team_id": other_team})
    repo.record_dlq_notice_report(
        other_team, notice_other, [receipts1[0]], original_keys={receipts1[0]: orig_key_a}, reported_at_utc=now
    )
    pruned = repo.prune_dlq_reported_notices(TEAM, before_utc=now + timedelta(days=1))
    assert pruned == 3  # receipts1[0], receipts1[1], cross_runtime_copy alias
    assert repo.dlq_reported_copy_keys(TEAM, receipts1) == set()
    assert repo.dlq_reported_original_keys(TEAM, [orig_key_a, orig_key_b]) == {}
    assert repo.dlq_reported_copy_keys(other_team, [receipts1[0]]) == {receipts1[0]}
    assert repo.dlq_reported_original_keys(other_team, [orig_key_a]) == {orig_key_a: notice_other.notice_id}
    assert len(repo.dlq_reported_copy_keys(TEAM, many_keys)) == 250

    # Scan cursor defaults to (0, "") and upserts BIGINT sequences cleanly via ON CONFLICT.
    dlq_stream = dlq_stream_name(TEAM)
    assert repo.get_dlq_scan_cursor(TEAM, dlq_stream) == (0, "")
    big_seq = 5_000_000_000
    repo.set_dlq_scan_cursor(
        TEAM,
        dlq_stream,
        big_seq,
        stream_created="2026-11-25T10:00:00Z",
        updated_at_utc=now,
    )
    assert repo.get_dlq_scan_cursor(TEAM, dlq_stream) == (big_seq, "2026-11-25T10:00:00Z")
    repo.set_dlq_scan_cursor(
        TEAM,
        dlq_stream,
        big_seq + 42,
        stream_created="2026-11-25T11:00:00Z",
        updated_at_utc=now + timedelta(hours=1),
    )
    assert repo.get_dlq_scan_cursor(TEAM, dlq_stream) == (big_seq + 42, "2026-11-25T11:00:00Z")


def test_consume_all_race_is_atomic_under_postgres_write_lock(settings: StorageSettings) -> None:
    """Two writers racing on a shared one-time grant serialize cleanly and never half-consume."""

    first, second = AccessRepository(settings), AccessRepository(settings)
    subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")

    def one_time(grant_id: str, tool_id: str) -> GrantV1:
        return GrantV1(
            grant_id=grant_id,
            team_id=TEAM,
            subject=subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id=tool_id),
            level=AccessLevel.FULL,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="task-pg-1",
            uses_remaining=1,
            for_person_id=PERSON,
            granted_by=OWNER,
            created_at_utc=NOW,
        )

    g_primary = first.create(one_time("grant_pg_primary", "code:shell"))
    g_shared = first.create(one_time("grant_pg_shared", "code:unconfined"))

    # First writer pauses right after reading g_shared under the write lock while second writer
    # attempts consume_all((g_primary, g_shared)): first wins g_shared, second fails naming
    # g_shared and leaves g_primary untouched at uses_remaining == 1.
    outcomes = _race(
        first,
        "FROM access_grants",
        lambda: first.consume_all((g_shared.grant_id,), at=NOW, operation_id="op_pg_single"),
        lambda: second.consume_all((g_primary.grant_id, g_shared.grant_id), at=NOW, operation_id="op_pg_pair"),
    )

    assert outcomes[0] == ((g_shared.grant_id,), ())
    assert isinstance(outcomes[1], AccessStoreConflict)
    assert outcomes[1].grant_id == g_shared.grant_id
    assert first.get(g_primary.grant_id).uses_remaining == 1
    assert first.get(g_shared.grant_id).uses_remaining == 0
    assert first.held_grant_ids("op_pg_single") == frozenset({g_shared.grant_id})
    assert first.held_grant_ids("op_pg_pair") == frozenset()


def test_rebind_requests_and_finish_request_guards_on_postgres(
    settings: StorageSettings,
) -> None:
    """PostgreSQL store guards: rebind_requests task_id/status/applied CAS, finish_request requester guard, and waiting_for_task_id."""
    repo = AccessRepository(settings)
    second = AccessRepository(settings)

    def _make_req(req_id: str, *, task_id: str, tool_use_id: str) -> AccessRequestV1:
        return AccessRequestV1(
            request_id=req_id,
            team_id=TEAM,
            requester_agent_id="worker-old",
            requester_agent_type="WebResearchAgent",
            person_id=PERSON,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:publishing"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.TASK,
            reason="postgres guard check",
            task_id=task_id,
            work_id=task_id,
            tool_use_id=tool_use_id,
            created_at_utc=NOW,
        )

    r_wait = repo.create_request(_make_req("req_pg_wait", task_id="task_pg_wait", tool_use_id="tu_wait"))
    r_granted = repo.create_request(_make_req("req_pg_granted", task_id="task_pg_wait", tool_use_id="tu_granted"))
    r_applied = repo.create_request(_make_req("req_pg_applied", task_id="task_pg_wait", tool_use_id="tu_applied"))
    r_withdrawn = repo.create_request(
        _make_req("req_pg_withdrawn", task_id="task_pg_wait", tool_use_id="tu_withdrawn")
    )
    r_other_task = repo.create_request(
        _make_req("req_pg_other_task", task_id="task_pg_other", tool_use_id="tu_other_task")
    )
    repo.finish_request(
        r_granted.model_copy(update={"status": AccessRequestStatus.GRANTED, "decided_at_utc": NOW})
    )
    repo.finish_request(
        r_applied.model_copy(update={"status": AccessRequestStatus.GRANTED, "decided_at_utc": NOW})
    )
    repo.claim_change(r_applied.request_id, at=NOW)
    repo.finish_request(
        r_withdrawn.model_copy(
            update={
                "status": AccessRequestStatus.WITHDRAWN,
                "decision_note": "The task ended (cancelled) first.",
                "decided_at_utc": NOW,
            }
        )
    )

    # 1. rebind_requests moves WAITING and unapplied GRANTED rows for task_id, skips WITHDRAWN, applied, and other-task rows.
    moved = repo.rebind_requests(
        TEAM,
        [
            r_wait.request_id,
            r_granted.request_id,
            r_applied.request_id,
            r_withdrawn.request_id,
            r_other_task.request_id,
        ],
        agent_type="WebResearchAgent",
        to_agent_id="worker-new",
        task_id="task_pg_wait",
    )
    assert moved == [r_wait.request_id, r_granted.request_id]
    loaded_wait = repo.get_request(r_wait.request_id)
    loaded_granted = repo.get_request(r_granted.request_id)
    loaded_applied = repo.get_request(r_applied.request_id)
    loaded_withdrawn = repo.get_request(r_withdrawn.request_id)
    loaded_other_task = repo.get_request(r_other_task.request_id)
    assert loaded_wait is not None and loaded_wait.requester_agent_id == "worker-new"
    assert loaded_granted is not None and loaded_granted.requester_agent_id == "worker-new"
    assert loaded_applied is not None and loaded_applied.requester_agent_id == "worker-old"
    assert loaded_withdrawn is not None and loaded_withdrawn.requester_agent_id == "worker-old"
    assert loaded_other_task is not None and loaded_other_task.requester_agent_id == "worker-old"
    assert (
        repo.request_for_tool_use(
            team_id=TEAM, agent_id="worker-new", task_id="task_pg_wait", tool_use_id="tu_wait"
        )
        is not None
    )
    assert (
        repo.request_for_tool_use(
            team_id=TEAM, agent_id="worker-new", task_id="task_pg_wait", tool_use_id="tu_granted"
        )
        is not None
    )

    # 2. finish_request rejects withdrawal when expected_requester_agent_id no longer matches.
    with pytest.raises(AccessStoreConflict, match="another agent"):
        repo.finish_request(
            r_wait.model_copy(
                update={
                    "status": AccessRequestStatus.WITHDRAWN,
                    "decision_note": "stale",
                    "decided_at_utc": NOW,
                }
            ),
            expected_requester_agent_id="worker-old",
        )

    # 3. Concurrent race: rebind_requests paused after SELECT vs finish_request with expected_requester_agent_id.
    r_race = repo.create_request(_make_req("req_pg_race", task_id="task_pg_race", tool_use_id="tu_race"))
    results = _race(
        repo,
        "SELECT status, applied, task_id, payload_json FROM access_requests",
        lambda: repo.rebind_requests(
            TEAM,
            [r_race.request_id],
            agent_type="WebResearchAgent",
            to_agent_id="worker-new",
            task_id="task_pg_race",
        ),
        lambda: second.finish_request(
            r_race.model_copy(
                update={
                    "status": AccessRequestStatus.WITHDRAWN,
                    "decision_note": "late withdraw",
                    "decided_at_utc": NOW,
                }
            ),
            expected_requester_agent_id="worker-old",
        ),
    )
    # Because rebind_requests holds the write lock first, it commits the rebind to worker-new,
    # and the racing finish_request with expected_requester_agent_id='worker-old' fails with AccessStoreConflict.
    assert results[0] == [r_race.request_id]
    assert isinstance(results[1], AccessStoreConflict)
    final_race = repo.get_request(r_race.request_id)
    assert final_race is not None
    assert final_race.status is AccessRequestStatus.WAITING
    assert final_race.requester_agent_id == "worker-new"

    # 4. waiting_for_task_id returns all WAITING requests for the task across agent types.
    r_other_type = repo.create_request(
        _make_req("req_pg_other_type", task_id="task_pg_race", tool_use_id="tu_other").model_copy(
            update={"requester_agent_id": "coder-1", "requester_agent_type": "CoderAgent"}
        )
    )
    all_waiting = repo.waiting_for_task_id(TEAM, "task_pg_race")
    assert {item.request_id for item in all_waiting} == {r_race.request_id, r_other_type.request_id}


def test_broker_claim_one_time_use_race_and_scope_isolation_under_postgres(settings: StorageSettings) -> None:
    """F2: Under PostgreSQL write lock, a hook-held one-time use can be broker-claimed once and only for its scope."""

    from storage.access_repository import GrantUseScope, HeldUseMatch

    first, second = AccessRepository(settings), AccessRepository(settings)
    subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")
    g_once = first.create(
        GrantV1(
            grant_id="grant_pg_broker_claim_once",
            team_id=TEAM,
            subject=subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="work_pg_ssh",
            uses_remaining=1,
            for_person_id=PERSON,
            granted_by=OWNER,
            created_at_utc=NOW,
        )
    )
    hook_scope = GrantUseScope(
        team_id=TEAM,
        agent_id="agent-worker-1",
        task_id="work_pg_ssh",
        person_id=PERSON,
        tool_id="fn:execution_control",
        operation="open_execution_ssh_session",
    )
    assert first.consume_all(
        (g_once.grant_id,),
        at=NOW,
        operation_id="tool_call:pg-ssh-1",
        use_scopes={g_once.grant_id: hook_scope},
    ) == ((g_once.grant_id,), ())
    broker_match = HeldUseMatch.for_scope(
        hook_scope,
        broker_claim=True,
        allowed_operations=("open_execution_ssh_session",),
    )
    assert first.held_grant_ids(
        "tool_call:pg-ssh-1",
        held_match=broker_match,
    ) == frozenset({g_once.grant_id})

    # Mismatched agent, task, person, tool, or operation must not match broker claim.
    for bad_scope in (
        GrantUseScope(team_id=TEAM, agent_id="agent-worker-2", task_id="work_pg_ssh", person_id=PERSON, tool_id="fn:execution_control", operation="open_execution_ssh_session"),
        GrantUseScope(team_id=TEAM, agent_id="agent-worker-1", task_id="work_pg_other", person_id=PERSON, tool_id="fn:execution_control", operation="open_execution_ssh_session"),
        GrantUseScope(team_id=TEAM, agent_id="agent-worker-1", task_id="work_pg_ssh", person_id="other_user", tool_id="fn:execution_control", operation="open_execution_ssh_session"),
        GrantUseScope(team_id=TEAM, agent_id="agent-worker-1", task_id="work_pg_ssh", person_id=PERSON, tool_id="fn:files", operation="open_execution_ssh_session"),
        GrantUseScope(team_id=TEAM, agent_id="agent-worker-1", task_id="work_pg_ssh", person_id=PERSON, tool_id="fn:execution_control", operation="run_execution_ssh_command"),
    ):
        assert not first.use_held(
            g_once.grant_id,
            "tool_call:pg-ssh-1",
            held_match=HeldUseMatch.for_scope(
                bad_scope,
                broker_claim=True,
                allowed_operations=(bad_scope.operation,),
            ),
        )

    # Concurrent race of two broker claims for the same hook-held use: exactly one wins, the other conflicts.
    outcomes = _race(
        first,
        "FROM access_grants WHERE grant_id",
        lambda: first.consume_all(
            (g_once.grant_id,),
            at=NOW,
            operation_id="tool_call:pg-ssh-1",
            use_scopes={g_once.grant_id: hook_scope},
            held_match=broker_match,
        ),
        lambda: second.consume_all(
            (g_once.grant_id,),
            at=NOW,
            operation_id="tool_call:pg-ssh-1",
            use_scopes={g_once.grant_id: hook_scope},
            held_match=broker_match,
        ),
    )
    assert outcomes.count(((), (g_once.grant_id,))) == 1, outcomes
    assert sum(isinstance(item, AccessStoreConflict) for item in outcomes) == 1, outcomes
    assert first.get(g_once.grant_id).uses_remaining == 0

    # Forged operation_id on a fresh grant decrements without recording a reusable access_grant_uses row.
    g_forged = first.create(
        GrantV1(
            grant_id="grant_pg_broker_forged",
            team_id=TEAM,
            subject=subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="work_pg_ssh",
            uses_remaining=1,
            for_person_id=PERSON,
            granted_by=OWNER,
            created_at_utc=NOW,
        )
    )
    assert first.consume_all(
        (g_forged.grant_id,),
        at=NOW,
        operation_id="tool_call:forged-pg",
        use_scopes={g_forged.grant_id: hook_scope},
        held_match=broker_match,
    ) == ((g_forged.grant_id,), ())
    assert not first.use_held(g_forged.grant_id, "tool_call:forged-pg")
    with pytest.raises(AccessStoreConflict):
        first.consume_all(
            (g_forged.grant_id,),
            at=NOW,
            operation_id="tool_call:forged-pg",
            use_scopes={g_forged.grant_id: hook_scope},
            held_match=broker_match,
        )


def test_person_only_recorded_use_scope_isolation_and_both_sides_race_under_postgres(settings: StorageSettings) -> None:
    """C03e/A2: Under PostgreSQL, person-only recorded uses bind strictly to scope, and both-sides consume_all is atomic under race."""

    from storage.access_repository import GrantUseScope, HeldUseMatch

    first, second = AccessRepository(settings), AccessRepository(settings)
    person_subject = SubjectRefV1(kind=SubjectKind.USER, id=PERSON)
    agent_subject = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/WebResearchAgent")

    # 1. Person-only recorded use with agent_id=None and task_id + person_id set:
    #    must only match exact (team_id, agent_id=None, task_id, person_id) scope.
    g_person_task = first.create(
        GrantV1(
            grant_id="grant_pg_person_only_task",
            team_id=TEAM,
            subject=person_subject,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/inbox"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="work_pg_person",
            uses_remaining=1,
            granted_by=OWNER,
            created_at_utc=NOW,
        )
    )
    person_scope = GrantUseScope(
        team_id=TEAM,
        agent_id=None,
        task_id="work_pg_person",
        person_id=PERSON,
        tool_id="folder:data/inbox",
        operation="read",
    )
    assert first.consume_all(
        (g_person_task.grant_id,),
        at=NOW,
        operation_id="op-person-pg-1",
        use_scopes={g_person_task.grant_id: person_scope},
    ) == ((g_person_task.grant_id,), ())

    assert first.use_held(g_person_task.grant_id, "op-person-pg-1", held_match=HeldUseMatch.for_scope(person_scope))
    assert first.held_grant_ids("op-person-pg-1", held_match=HeldUseMatch.for_scope(person_scope)) == frozenset(
        {g_person_task.grant_id}
    )
    assert first.consume_all(
        (g_person_task.grant_id,),
        at=NOW,
        operation_id="op-person-pg-1",
        use_scopes={g_person_task.grant_id: person_scope},
    ) == ((), (g_person_task.grant_id,))

    for bad_scope in (
        GrantUseScope(team_id=TEAM, agent_id="agent-1", task_id="work_pg_person", person_id=PERSON, tool_id="folder:data/inbox", operation="read"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id="work_pg_other", person_id=PERSON, tool_id="folder:data/inbox", operation="read"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id=None, person_id=PERSON, tool_id="folder:data/inbox", operation="read"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id="work_pg_person", person_id="other_person", tool_id="folder:data/inbox", operation="read"),
        GrantUseScope(team_id="team_other", agent_id=None, task_id="work_pg_person", person_id=PERSON, tool_id="folder:data/inbox", operation="read"),
    ):
        assert not first.use_held(g_person_task.grant_id, "op-person-pg-1", held_match=HeldUseMatch.for_scope(bad_scope))
        assert first.held_grant_ids("op-person-pg-1", held_match=HeldUseMatch.for_scope(bad_scope)) == frozenset()
        with pytest.raises(AccessStoreConflict):
            first.consume_all(
                (g_person_task.grant_id,),
                at=NOW,
                operation_id="op-person-pg-1",
                use_scopes={g_person_task.grant_id: bad_scope},
            )

    # 2. Person-only recorded use with agent_id=None, task_id=None, person_id=PERSON:
    #    must still bind strictly to person_id and reject non-None agent_id or task_id.
    g_person_only = first.create(
        GrantV1(
            grant_id="grant_pg_person_only_notask",
            team_id=TEAM,
            subject=person_subject,
            target=TargetRefV1(kind=TargetKind.FOLDER, id="data/inbox"),
            level=AccessLevel.READ,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="work_pg_person",
            uses_remaining=1,
            granted_by=OWNER,
            created_at_utc=NOW,
        )
    )
    notask_scope = GrantUseScope(
        team_id=TEAM,
        agent_id=None,
        task_id=None,
        person_id=PERSON,
        tool_id="folder:data/inbox",
        operation="read",
    )
    assert first.consume_all(
        (g_person_only.grant_id,),
        at=NOW,
        operation_id="op-person-pg-2",
        use_scopes={g_person_only.grant_id: notask_scope},
    ) == ((g_person_only.grant_id,), ())
    assert first.use_held(g_person_only.grant_id, "op-person-pg-2", held_match=HeldUseMatch.for_scope(notask_scope))
    for bad_scope in (
        GrantUseScope(team_id=TEAM, agent_id="agent-1", task_id=None, person_id=PERSON, tool_id="folder:data/inbox", operation="read"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id="work_pg_person", person_id=PERSON, tool_id="folder:data/inbox", operation="read"),
        GrantUseScope(team_id=TEAM, agent_id=None, task_id=None, person_id="other_person", tool_id="folder:data/inbox", operation="read"),
    ):
        assert not first.use_held(g_person_only.grant_id, "op-person-pg-2", held_match=HeldUseMatch.for_scope(bad_scope))

    # 3. Concurrent race on an agent + person one-time pair: one writer wins both, the other conflicts and leaves nothing half-spent.
    g_agent = first.create(
        GrantV1(
            grant_id="grant_pg_race_agent",
            team_id=TEAM,
            subject=agent_subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="work_pg_race",
            uses_remaining=1,
            for_person_id=PERSON,
            granted_by=OWNER,
            created_at_utc=NOW,
        )
    )
    g_person = first.create(
        GrantV1(
            grant_id="grant_pg_race_person",
            team_id=TEAM,
            subject=person_subject,
            target=TargetRefV1(kind=TargetKind.TOOL, id="fn:execution_control"),
            level=AccessLevel.WRITE,
            lifetime=GrantLifetime.ONE_TIME,
            task_id="work_pg_race",
            uses_remaining=1,
            granted_by=OWNER,
            created_at_utc=NOW,
        )
    )
    pair_scope = GrantUseScope(
        team_id=TEAM,
        agent_id="agent-worker-1",
        task_id="work_pg_race",
        person_id=PERSON,
        tool_id="fn:execution_control",
        operation="open_execution_ssh_session",
    )
    outcomes = _race(
        first,
        "FROM access_grants WHERE grant_id",
        lambda: first.consume_all(
            (g_agent.grant_id, g_person.grant_id),
            at=NOW,
            operation_id="op-race-pair-1",
            use_scopes={g_agent.grant_id: pair_scope, g_person.grant_id: pair_scope},
        ),
        lambda: second.consume_all(
            (g_person.grant_id,),
            at=NOW,
            operation_id="op-race-pair-2",
            use_scopes={g_person.grant_id: pair_scope},
        ),
    )
    if isinstance(outcomes[1], AccessStoreConflict):
        assert outcomes[0] == ((g_agent.grant_id, g_person.grant_id), ())
        assert first.get(g_agent.grant_id).uses_remaining == 0
        assert first.get(g_person.grant_id).uses_remaining == 0
        assert first.held_grant_ids("op-race-pair-1", held_match=HeldUseMatch.for_scope(pair_scope)) == frozenset(
            {g_agent.grant_id, g_person.grant_id}
        )
        assert first.held_grant_ids("op-race-pair-2", held_match=HeldUseMatch.for_scope(pair_scope)) == frozenset()
    else:
        assert outcomes[1] == ((g_person.grant_id,), ())
        assert isinstance(outcomes[0], AccessStoreConflict)
        assert first.get(g_agent.grant_id).uses_remaining == 1
        assert first.get(g_person.grant_id).uses_remaining == 0
        assert first.held_grant_ids("op-race-pair-1", held_match=HeldUseMatch.for_scope(pair_scope)) == frozenset()
        assert first.held_grant_ids("op-race-pair-2", held_match=HeldUseMatch.for_scope(pair_scope)) == frozenset(
            {g_person.grant_id}
        )


def test_decide_all_backing_check_row_selection_and_broker_claim_under_postgres(
    settings: StorageSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F5: Under PostgreSQL, decide_all records backing-check rows for http:* and procedure:tool_setup and broker claims once."""

    from pathlib import Path

    from access_catalog.catalog import load_catalog
    from access_control.cedar import CedarAccessClient
    from access_control.decisions import AccessService, OperationCheck
    from access_control.entities import AgentPrincipal, PersonPrincipal
    from access_control.standard_grants import (
        INTERNET_SET,
        TEAM_LEAD_RUNTIME_SET,
        standard_grants as real_standard_grants,
    )
    from custom_tools.call_arg_rules import (
        EXA_SEARCH_URL,
        TOOL_SETUP_BROKER_ACTION,
        TOOL_SETUP_BROKER_PROVIDER,
    )

    binary = Path(__file__).resolve().parents[1] / "target" / "debug" / "ua-cedar-authorizer"
    if not binary.exists():
        pytest.skip("ua-cedar-authorizer binary is required for AccessService PostgreSQL test")

    monkeypatch.setattr(
        "access_control.decisions.standard_grants",
        lambda team_id: [
            g
            for g in real_standard_grants(team_id)
            if not (g.target.kind is TargetKind.TOOL_SET and g.target.id in {INTERNET_SET, TEAM_LEAD_RUNTIME_SET})
        ],
    )

    repo = AccessRepository(settings)
    catalog = load_catalog(None)
    cedar = CedarAccessClient(binary=str(binary))
    try:
        service = AccessService(store=repo, catalog=catalog, cedar=cedar, team_id=TEAM, clock=lambda: NOW)
        person = PersonPrincipal(person_id=PERSON, team_id=TEAM, roles=("owner",))
        worker = AgentPrincipal(
            agent_id="agent-pg-worker-1",
            agent_type="WebResearchAgent",
            team_id=TEAM,
            role="worker",
            work_id="work_pg_web",
        )
        lead = AgentPrincipal(
            agent_id="agent-pg-lead-1",
            agent_type="TeamArchitect",
            team_id=TEAM,
            role="team_lead",
            work_id="work_pg_setup",
        )

        # 1. 2-use tool_set:internet grant: decide_all bundles fn:web_research#exa_search + http:exa#route:search
        #    (broker_claimable=True) -> stores (http:exa, route:search), broker claims once, replay spends 2nd use.
        g_internet = service.grant_by_person(
            person,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{worker.agent_type}"),
                target=TargetRefV1(kind=TargetKind.TOOL_SET, id=INTERNET_SET),
                level=AccessLevel.READ,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=worker.work_id,
                uses_remaining=2,
                for_person_id=person.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
                created_at_utc=NOW,
            ),
        )
        fn_web_res = catalog.resolve_function("exa_search", {"query": "postgres"})
        exa_res = catalog.resolve_http("POST", EXA_SEARCH_URL)
        op_web = "tool_call:pg-exa-1"
        hook_web = service.decide_all(
            agent=worker,
            person=person,
            checks=(
                OperationCheck(resolution=fn_web_res, hand_on_for_task=True),
                OperationCheck(resolution=exa_res, hand_on_for_task=True, broker_claimable=True),
            ),
            task_id=worker.work_id,
            consume=True,
            operation_id=op_web,
        )
        assert all(d.allowed for d in hook_web)
        assert repo.get(g_internet.grant_id).uses_remaining == 1
        with repo._connect() as conn:
            web_rows = [
                dict(row)
                for row in conn.execute(
                    "SELECT tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id=%s",
                    (g_internet.grant_id,),
                ).fetchall()
            ]
        assert len(web_rows) == 1
        assert (web_rows[0]["tool_id"], web_rows[0]["operation"]) == ("http:exa", "route:search")
        assert web_rows[0]["broker_claimed_at"] is None

        broker_web = service.decide(
            agent=worker,
            person=person,
            resolution=exa_res,
            task_id=worker.work_id,
            consume=True,
            operation_id=op_web,
            claim_broker_use=True,
            allowed_source_operations=(exa_res.operation,),
        )
        assert broker_web.allowed
        assert repo.get(g_internet.grant_id).uses_remaining == 1
        with repo._connect() as conn:
            claimed_row = dict(
                conn.execute(
                    "SELECT tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id=%s",
                    (g_internet.grant_id,),
                ).fetchone()
            )
        assert claimed_row["broker_claimed_at"] is not None

        # A second broker call with the same operation_id cannot re-claim; it spends the 2nd use.
        broker_web_replay = service.decide(
            agent=worker,
            person=person,
            resolution=exa_res,
            task_id=worker.work_id,
            consume=True,
            operation_id=op_web,
            claim_broker_use=True,
            allowed_source_operations=(exa_res.operation,),
        )
        assert broker_web_replay.allowed
        assert repo.get(g_internet.grant_id).uses_remaining == 0

        # 2. 2-use tool_set:team_lead_runtime grant: decide_all bundles fn:tool_setup + procedure:tool_setup#status
        #    (broker_claimable=True) -> stores (procedure:tool_setup, status), broker claims once, hook resume keeps it.
        g_lead = service.grant_by_person(
            person,
            GrantV1(
                grant_id="new",
                team_id=TEAM,
                subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/{lead.agent_type}"),
                target=TargetRefV1(kind=TargetKind.TOOL_SET, id=TEAM_LEAD_RUNTIME_SET),
                level=AccessLevel.WRITE,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=lead.work_id,
                uses_remaining=2,
                for_person_id=person.person_id,
                granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person.person_id),
                created_at_utc=NOW,
            ),
        )
        fn_setup_res = catalog.resolve_function("set_up_tools", {"tool_ids": ["http:exa"]})
        proc_setup_res = catalog.resolve_broker_action(
            TOOL_SETUP_BROKER_PROVIDER, TOOL_SETUP_BROKER_ACTION, {}
        )
        op_setup = "tool_call:pg-setup-1"
        hook_setup = service.decide_all(
            agent=lead,
            person=person,
            checks=(
                OperationCheck(resolution=fn_setup_res, hand_on_for_task=True),
                OperationCheck(resolution=proc_setup_res, hand_on_for_task=True, broker_claimable=True),
            ),
            task_id=lead.work_id,
            consume=True,
            operation_id=op_setup,
        )
        assert all(d.allowed for d in hook_setup)
        assert repo.get(g_lead.grant_id).uses_remaining == 1
        with repo._connect() as conn:
            setup_rows = [
                dict(row)
                for row in conn.execute(
                    "SELECT tool_id, operation, broker_claimed_at FROM access_grant_uses WHERE grant_id=%s",
                    (g_lead.grant_id,),
                ).fetchall()
            ]
        assert len(setup_rows) == 1
        assert (setup_rows[0]["tool_id"], setup_rows[0]["operation"]) == ("procedure:tool_setup", "status")
        assert setup_rows[0]["broker_claimed_at"] is None

        broker_setup = service.decide(
            agent=lead,
            person=person,
            resolution=proc_setup_res,
            task_id=lead.work_id,
            consume=True,
            operation_id=op_setup,
            claim_broker_use=True,
            allowed_source_operations=(proc_setup_res.operation,),
        )
        assert broker_setup.allowed
        assert repo.get(g_lead.grant_id).uses_remaining == 1
        with repo._connect() as conn:
            claimed_setup = dict(
                conn.execute(
                    "SELECT broker_claimed_at FROM access_grant_uses WHERE grant_id=%s",
                    (g_lead.grant_id,),
                ).fetchone()
            )
        assert claimed_setup["broker_claimed_at"] is not None

        # In-process hook resume (only fn:tool_setup, no broker_claim) still recognizes the held use.
        resumed_setup = service.decide_all(
            agent=lead,
            person=person,
            checks=(OperationCheck(resolution=fn_setup_res, hand_on_for_task=True),),
            task_id=lead.work_id,
            consume=True,
            operation_id=op_setup,
        )
        assert all(d.allowed for d in resumed_setup)
        assert repo.get(g_lead.grant_id).uses_remaining == 1
    finally:
        cedar.close()
