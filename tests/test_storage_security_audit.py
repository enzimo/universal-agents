"""Regression tests for the storage audit of 2026-12-29: team isolation, all-or-nothing writes, backend parity.

Each test names the defect it guards. The access store tests run on SQLite
and, with ``LIVE_TEST_POSTGRES_DSN``, on a real PostgreSQL server, because
every fix here changes a statement both backends run.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pytest

from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestStatus,
    AccessRequestV1,
    DataFolderRecordV1,
    GrantLifetime,
    GrantStatus,
    GrantV1,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from storage.access_repository import AccessRepository, AccessStoreConflict, DecisionClaim, DecisionRecovery
from storage.config import StorageSettings, resolve_storage_settings
from tests.test_access_store_postgres import postgres_storage

NOW = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
TEAM_A = "team_audit_a"
TEAM_B = "team_audit_b"
# One person id in both teams: a person id is unique only within a team.
PERSON = "person_audit"
ADMIN = SubjectRefV1(kind=SubjectKind.USER, id="admin_audit")

BOTH_BACKENDS = [
    "sqlite",
    pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
]


@pytest.fixture(params=BOTH_BACKENDS)
def storage_settings(request: pytest.FixtureRequest, tmp_path) -> Iterator[StorageSettings]:
    if request.param == "postgres":
        with postgres_storage() as settings:
            yield settings
    else:
        yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "audit.db")}})


@pytest.fixture
def access(storage_settings: StorageSettings) -> AccessRepository:
    return AccessRepository(storage_settings)


# -- storage.access_repository -------------------------------------------------


def _grant(grant_id: str, team_id: str, *, approval_id: str | None = None) -> GrantV1:
    return GrantV1(
        grant_id=grant_id,
        team_id=team_id,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team_id}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.READ,
        lifetime=GrantLifetime.UNTIL_REVOKED,
        granted_by=ADMIN,
        created_at_utc=NOW,
        for_person_id=PERSON,
        approval_id=approval_id,
    )


def _request(request_id: str, team_id: str) -> AccessRequestV1:
    return AccessRequestV1(
        request_id=request_id,
        team_id=team_id,
        requester_agent_id="agent-audit",
        requester_agent_type="WebResearchAgent",
        person_id=PERSON,
        subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{team_id}/WebResearchAgent"),
        target=TargetRefV1(kind=TargetKind.TOOL, id="fn:schedules"),
        level=AccessLevel.WRITE,
        reason="Track the report",
        status=AccessRequestStatus.WAITING,
        created_at_utc=NOW,
    )


def _folder(name: str, team_id: str) -> DataFolderRecordV1:
    return DataFolderRecordV1(
        record_id=f"folder_{team_id}_{name}",
        team_id=team_id,
        name=name,
        path=f"/srv/{name}",
        registered_by=ADMIN,
        created_at_utc=NOW,
    )


def _notice(notice_id: str, team_id: str, *, roles: tuple[str, ...] = ("admin",)) -> AccessNoticeV1:
    return AccessNoticeV1(
        notice_id=notice_id,
        team_id=team_id,
        kind=AccessNoticeKind.TEAM_SKILL_CHANGED,
        recipient_roles=roles,
        title="A team skill changed",
        summary="Someone changed a team skill.",
        created_at_utc=NOW,
    )


@dataclass
class _Plan:
    """The part of ``access_control.grant_entries.GrantPlan`` the store reads."""

    new: list[GrantV1]
    replaced: dict[str, str] = field(default_factory=dict)
    covered: dict[str, GrantV1] = field(default_factory=dict)


def _claimed_request(store: AccessRepository, request_id: str, team_id: str) -> tuple[AccessRequestV1, DecisionClaim]:
    request = store.create_request(_request(request_id, team_id))
    claim = DecisionClaim(request.request_id, f"claim_{request_id}")
    store.claim_decision(request.request_id, claim_id=claim.claim_id, at=NOW, until=NOW + timedelta(minutes=10))
    return request, claim


def _granted(request: AccessRequestV1) -> AccessRequestV1:
    return request.model_copy(
        update={"status": AccessRequestStatus.GRANTED, "decided_by": ADMIN, "decided_at_utc": NOW}
    )


def test_revoke_all_refuses_another_teams_grant_and_revokes_nothing(access: AccessRepository) -> None:
    """``revoke_all`` ended a grant of another team and raised only the calling team's version."""

    access.create(_grant("grant_a", TEAM_A))
    access.create(_grant("grant_b", TEAM_B))
    versions = access.version(TEAM_A), access.version(TEAM_B)

    with pytest.raises(AccessStoreConflict) as refused:
        access.revoke_all(TEAM_A, ["grant_a", "grant_b"], actor=ADMIN, at=NOW)

    assert refused.value.grant_id == "grant_b"
    assert access.get("grant_b").status is GrantStatus.ACTIVE
    # The team's own grant named first stays too: the call changes nothing.
    assert access.get("grant_a").status is GrantStatus.ACTIVE
    assert (access.version(TEAM_A), access.version(TEAM_B)) == versions
    assert [event.kind for event in access.events(TEAM_B)] == ["grant_created"]
    assert access.revoke_all(TEAM_A, ["grant_a"], actor=ADMIN, at=NOW) == ["grant_a"]


def test_apply_together_refuses_another_teams_grant_in_revoke_ids(access: AccessRepository) -> None:
    """``apply_together`` ended a grant of another team named in ``revoke_ids``."""

    access.create(_grant("grant_b", TEAM_B))
    version_b = access.version(TEAM_B)

    with pytest.raises(AccessStoreConflict):
        access.apply_together(
            TEAM_A, data_folders=[_folder("reports", TEAM_A)], revoke_ids=["grant_b"], actor=ADMIN, at=NOW
        )

    assert access.get("grant_b").status is GrantStatus.ACTIVE
    assert access.version(TEAM_B) == version_b
    assert access.data_folders(TEAM_A) == [], "the refused call stored its data folder"


def test_apply_together_refuses_records_of_another_team(access: AccessRepository) -> None:
    """``apply_together`` stored another team's data folder, grant and outcome while raising only its own version."""

    version_b = access.version(TEAM_B)

    with pytest.raises(ValueError, match="another team"):
        access.apply_together(TEAM_A, data_folders=[_folder("reports", TEAM_B)], actor=ADMIN, at=NOW)
    with pytest.raises(ValueError, match="another team"):
        access.apply_together(TEAM_A, plan=lambda: _Plan(new=[_grant("grant_b", TEAM_B)]), actor=ADMIN, at=NOW)
    waiting = access.create_request(_request("request_b", TEAM_B))
    with pytest.raises(ValueError, match="another team"):
        access.apply_together(TEAM_A, finish=lambda _plan: _granted(waiting), actor=ADMIN, at=NOW)

    assert access.data_folders(TEAM_B) == []
    assert access.get("grant_b") is None
    assert access.get_request("request_b").status is AccessRequestStatus.WAITING
    assert access.version(TEAM_B) == version_b

    planned, _outcome = access.apply_together(
        TEAM_A,
        plan=lambda: _Plan(new=[_grant("grant_a", TEAM_A)]),
        data_folders=[_folder("reports", TEAM_A)],
        actor=ADMIN,
        at=NOW,
    )
    assert [grant.grant_id for grant in planned.new] == ["grant_a"]
    assert [folder.name for folder in access.data_folders(TEAM_A)] == ["reports"]


def test_forgetting_a_person_keeps_another_teams_request_claim_and_journal(access: AccessRepository) -> None:
    """``forget_person_records`` deleted requests, claims and recovery journals by request id alone."""

    access.create_request(_request("request_a", TEAM_A))
    other, claim = _claimed_request(access, "request_b", TEAM_B)
    recovery = DecisionRecovery(claim, _granted(other), {"files": []}, NOW + timedelta(minutes=10))
    access.save_decision_recovery(recovery)

    requests, _notices, _choice = access.forget_person_records(
        TEAM_A, PERSON, request_ids=["request_a", "request_b"]
    )

    assert requests == 1
    assert access.get_request("request_a") is None
    assert access.get_request("request_b").status is AccessRequestStatus.WAITING
    assert access.decision_recoveries(TEAM_B) == [recovery]
    # The other team's decision still holds its claim.
    access.renew_decision(claim, until=NOW + timedelta(minutes=20))


def test_forgetting_a_person_keeps_their_read_marks_on_another_teams_notices(access: AccessRepository) -> None:
    """``forget_person_records`` deleted the person's read marks in every team sharing the store."""

    access.create_notice(_notice("notice_a", TEAM_A))
    access.create_notice(_notice("notice_b", TEAM_B))
    for team_id in (TEAM_A, TEAM_B):
        assert access.mark_notices_read(team_id, person_id=PERSON, roles=("admin",), notice_ids=None, at=NOW) == 1

    access.forget_person_records(TEAM_A, PERSON, request_ids=[])

    assert access.notices_for(TEAM_B, person_id=PERSON, roles=("admin",))[0][1] is True, "read again as unread"
    assert access.notices_for(TEAM_A, person_id=PERSON, roles=("admin",))[0][1] is False


def test_a_recovery_journal_naming_another_team_is_refused(access: AccessRepository) -> None:
    """``save_decision_recovery`` filed the journal under whatever team the outcome named."""

    request, claim = _claimed_request(access, "request_a", TEAM_A)
    misfiled = DecisionRecovery(
        claim, _granted(request).model_copy(update={"team_id": TEAM_B}), {"files": []}, NOW + timedelta(minutes=10)
    )

    with pytest.raises(ValueError, match="another team"):
        access.save_decision_recovery(misfiled)

    assert access.decision_recoveries(TEAM_B) == []
    assert access.decision_recoveries(TEAM_A) == []
    # Nothing blocks the request: its own decision still stores its outcome.
    assert access.finish_request(_granted(request), claim_id=claim.claim_id).status is AccessRequestStatus.GRANTED


def test_a_recovery_journal_for_another_request_is_refused(access: AccessRepository) -> None:
    """The journal row carries the claim's request id but stored the outcome of a different request."""

    _request_a, claim = _claimed_request(access, "request_a", TEAM_A)
    other = access.create_request(_request("request_other", TEAM_A))

    with pytest.raises(ValueError, match="request it claimed"):
        access.save_decision_recovery(DecisionRecovery(claim, _granted(other), {}, NOW + timedelta(minutes=10)))

    assert access.decision_recoveries(TEAM_A) == []


def test_an_outcome_naming_another_team_is_refused(access: AccessRepository) -> None:
    """``finish_request`` replaced the stored record with one naming another team; the row kept its own."""

    request = access.create_request(_request("request_a", TEAM_A))

    with pytest.raises(ValueError, match="another team"):
        access.finish_request(_granted(request).model_copy(update={"team_id": TEAM_B}))

    stored = access.get_request("request_a")
    assert stored.status is AccessRequestStatus.WAITING and stored.team_id == TEAM_A
    assert [found.team_id for found in access.list_requests(TEAM_A)] == [TEAM_A]


def test_a_decision_leaves_another_teams_grant_that_names_its_request(access: AccessRepository) -> None:
    """A decision ended every grant carrying its request id as approval id, whatever the grant's team."""

    access.create_request(_request("request_a", TEAM_A))
    access.create(_grant("leftover_a", TEAM_A, approval_id="request_a"))
    access.create(_grant("grant_b", TEAM_B, approval_id="request_a"))
    version_b = access.version(TEAM_B)

    with access.decision_transaction("request_a", at=NOW):
        pass

    assert access.get("leftover_a").status is GrantStatus.REVOKED
    assert access.get("grant_b").status is GrantStatus.ACTIVE
    assert access.version(TEAM_B) == version_b


# -- storage.schedule_repository -------------------------------------------------

# Every 30 days, in milliseconds: past PostgreSQL's 32-bit INTEGER (about 24.8 days).
THIRTY_DAYS_MS = 30 * 24 * 60 * 60 * 1000


def _add_interval_schedule(settings: StorageSettings, schedule_id: str) -> int:
    from storage.schedule_repository import create_schedule_repository

    repository = create_schedule_repository(settings)
    added = repository.add_schedule_row_if_absent(
        schedule_id=schedule_id,
        payload_json="{}",
        schedule_json=None,
        schedule_name="Monthly report",
        objective_id=None,
        interval_ms=THIRTY_DAYS_MS,
        cron_expression=None,
        repeat_count=None,
        remaining_count=None,
        next_fire_at=NOW.isoformat(),
        paused_until=None,
        created_at=NOW.isoformat(),
        enabled=True,
    )
    assert added is True
    stored = {row["schedule_id"]: row for row in repository.get_all()}
    return int(stored[schedule_id]["interval_ms"])


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_stores_a_schedule_that_repeats_every_thirty_days() -> None:
    """PostgreSQL refused an interval past 2,147,483,647 ms ("integer out of range"); SQLite stored it."""

    with postgres_storage() as settings:
        assert _add_interval_schedule(settings, "schedule_monthly") == THIRTY_DAYS_MS


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_widens_the_interval_column_of_the_previous_releases_table() -> None:
    """A table the previous release created keeps its 32-bit column unless the store widens it when it opens."""

    from storage.postgres_connection import connect_postgres
    from tests.upgrade_schemas import previous_minor_postgres_fixture, read_schema_statements

    [older_table] = [
        statement
        for statement in read_schema_statements(previous_minor_postgres_fixture())
        if statement.startswith("CREATE TABLE IF NOT EXISTS scheduled_messages ")
    ]
    assert "interval_ms INTEGER" in older_table
    with postgres_storage() as settings:
        with connect_postgres(settings.postgres_dsn) as conn:
            conn.execute(older_table)
            conn.execute(
                "INSERT INTO scheduled_messages (schedule_id, payload_json, interval_ms, next_fire_at, created_at) "
                "VALUES ('schedule_older', '{}', 60000, %s, %s)",
                (NOW.isoformat(), NOW.isoformat()),
            )

        assert _add_interval_schedule(settings, "schedule_monthly") == THIRTY_DAYS_MS

        with connect_postgres(settings.postgres_dsn) as conn:
            rows = conn.execute(
                "SELECT schedule_id, interval_ms FROM scheduled_messages ORDER BY schedule_id"
            ).fetchall()
            column_type = conn.execute(
                "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
                "WHERE attrelid = to_regclass('scheduled_messages') AND attname = 'interval_ms'"
            ).fetchone()[0]
        assert [(row[0], int(row[1])) for row in rows] == [
            ("schedule_monthly", THIRTY_DAYS_MS),
            ("schedule_older", 60000),
        ]
        assert column_type == "bigint"


# -- storage.task_archive_repository ----------------------------------------------


def _archive(repository, task_id: str, *, parent_task_id: str | None = None, task_json: str | None = None) -> None:
    import json

    document = {"task_id": task_id, "parent_task_id": parent_task_id, "problem_statement": f"Work on {task_id}"}
    repository.save_completed_task(
        archive_id=f"archive_{task_id}",
        task_id=task_id,
        owner_agent_id="agent-audit",
        owner_agent_name="Agent",
        team_id=TEAM_A,
        # Written as the manager writes it (``json.dumps`` of the task).
        task_json=json.dumps(document) if task_json is None else task_json,
        status="completed",
        owner_canonical_user_id=PERSON,
    )


def _parents_of(task_jsons: list[str]) -> list[str]:
    import json

    return sorted(json.loads(task_json)["task_id"] for task_json in task_jsons)


@pytest.mark.live
@pytest.mark.postgres
@pytest.mark.integration
def test_postgres_finds_subtasks_when_an_archived_task_holds_a_nul_character() -> None:
    """One archived task with an escaped NUL made PostgreSQL refuse the subtask lookup of every task."""

    import json

    from storage.task_archive_repository import create_task_archive_repository

    with postgres_storage() as settings:
        repository = create_task_archive_repository(settings)
        _archive(repository, "task_parent")
        _archive(repository, "task_child_1", parent_task_id="task_parent")
        # Tool output read from a binary file: in one of the subtasks, and in an unrelated task.
        _archive(
            repository,
            "task_child_2",
            task_json=json.dumps({"task_id": "task_child_2", "parent_task_id": "task_parent", "result": "a\x00b"}),
        )
        _archive(
            repository,
            "task_other",
            task_json=json.dumps({"task_id": "task_other", "parent_task_id": None, "result": "PK\x00\x03 binary"}),
        )
        # A task that only mentions the parent is not one of its subtasks.
        _archive(
            repository,
            "task_mentions",
            task_json=json.dumps({"task_id": "task_mentions", "parent_task_id": "task_else", "notes": ["task_parent"]}),
        )

        assert _parents_of(repository.get_subtask_task_jsons("task_parent")) == ["task_child_1", "task_child_2"]
        assert repository.get_subtask_task_jsons("task_other") == []


def test_an_unreadable_archived_task_does_not_hide_the_subtasks_of_others(
    storage_settings: StorageSettings, caplog: pytest.LogCaptureFixture
) -> None:
    """One stored record that is not JSON made the subtask lookup fail for every task, on both backends."""

    from storage.task_archive_repository import create_task_archive_repository

    repository = create_task_archive_repository(storage_settings)
    _archive(repository, "task_parent")
    _archive(repository, "task_child", parent_task_id="task_parent")
    _archive(repository, "task_damaged", task_json='{"task_id": "task_damaged", "parent_task_id": "task_parent"')

    with caplog.at_level("WARNING"):
        found = repository.get_subtask_task_jsons("task_parent")

    assert _parents_of(found) == ["task_child"]
    assert "event=archived_task_record_unreadable task_id=task_damaged" in caplog.text
