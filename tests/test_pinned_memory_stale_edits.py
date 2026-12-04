"""Memory edits act only on the fact version they were based on (real SQLite and PostgreSQL).

Several requests can change the same team or personal memory, and a request's
change can arrive long after it read the fact (a model step, a slow tool call, a
restarted request). These tests check, against the real repository and service:

- an agent's replace or delete needs the record digest of the fact version it
  read, and a digest from an older version is refused (``changed_since_read``);
- the digest names the fact itself, so a delayed change never reaches another
  fact that was later given the same number;
- undo reverses an event only while the fact is still as that event left it;
- simultaneous creates each get their own number.

PostgreSQL runs need ``LIVE_TEST_POSTGRES_DSN``; each test gets its own schema.
"""

from __future__ import annotations

from tests.memory_support import SYSTEM_CHANGE_WRITER, SYSTEM_MEMORY_WRITER
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import pytest

from custom_agents.pinned_memory_runtime import (
    PinnedMemoryActor,
    PinnedMemoryCommand,
    PinnedMemoryRequestContext,
    PinnedMemoryService,
    PinnedMemorySource,
)
from storage.change_ledger import ChangeWriter, ChangeWriterKind
from storage.config import StorageSettings, resolve_storage_settings
from storage.pinned_memory_repository import (
    COREMEM_BANK,
    PinnedMemoryConflictError,
    PinnedMemoryInputError,
    create_pinned_memory_repository,
    fact_text_sha256,
    pinned_memory_record_digest_values,
)

BACKENDS = [
    "sqlite",
    pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
]
BANKS = ["coremem", "usermem"]
TEAM = "team_memory"
PERSON = "person_a"
AGENT_TOOL = "agent_tool"


@contextmanager
def _storage(backend: str, tmp_path: Path) -> Iterator[StorageSettings]:
    if backend == "sqlite":
        yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "memory.db")}})
        return
    from psycopg.conninfo import make_conninfo

    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to a disposable database to run the PostgreSQL memory tests.")
    schema = "pinned_memory_test_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


@pytest.fixture(params=BACKENDS)
def storage(request, tmp_path) -> Iterator[StorageSettings]:
    with _storage(request.param, tmp_path) as settings:
        yield settings


def _service(storage: StorageSettings, *, origin: str = AGENT_TOOL) -> PinnedMemoryService:
    """A fresh service and repository, as a new process (or a restarted request) opens them."""

    return PinnedMemoryService(create_pinned_memory_repository(storage), command_origin=origin)


def _context() -> PinnedMemoryRequestContext:
    return PinnedMemoryRequestContext(
        writer=SYSTEM_CHANGE_WRITER,
        team_id=TEAM, canonical_user_id=PERSON, actor=PinnedMemoryActor(kind="agent", id="agent_lead")
    )


def _run(service: PinnedMemoryService, bank: str, action: str, **fields: Any) -> dict[str, Any]:
    return service.execute(PinnedMemoryCommand(bank=bank, action=action, **fields), context=_context())


def _texts(service: PinnedMemoryService, bank: str) -> dict[int, str]:
    return {fact["memory_id"]: fact["fact_text"] for fact in _run(service, bank, "list")["facts"]}


def _change(service: PinnedMemoryService, bank: str, action: str, fact: dict[str, Any], **fields: Any) -> dict[str, Any]:
    """Replace or delete ``fact`` with the digest of the version given (what the request read)."""

    if action == "replace":
        fields.setdefault("fact_text", "A delayed replacement.")
    return _run(
        service, bank, action, memory_id=fact["memory_id"], expected_record_digest=fact["record_digest"], **fields
    )


# -- a replace or delete needs the version the agent read ------------------------------


@pytest.mark.parametrize("bank", BANKS)
@pytest.mark.parametrize("action", ["replace", "delete"])
def test_an_agents_change_without_the_version_it_read_is_refused(storage, bank, action) -> None:
    service = _service(storage)
    _run(service, bank, "create", fact_text="Prefers trains.")

    fields = {"fact_text": "Prefers planes."} if action == "replace" else {}
    with pytest.raises(ValueError, match="record_digest"):
        _run(service, bank, action, memory_id=1, **fields)

    assert _texts(service, bank) == {1: "Prefers trains."}


@pytest.mark.parametrize("bank", BANKS)
@pytest.mark.parametrize("action", ["replace", "delete"])
def test_a_change_based_on_an_older_version_is_refused_after_a_restart(storage, bank, action) -> None:
    first_request = _service(storage)
    read = _run(first_request, bank, "create", fact_text="Prefers trains.")["fact"]
    other_request = _service(storage)
    _change(other_request, bank, "replace", read, fact_text="Prefers night trains.")

    restarted = _service(storage)
    with pytest.raises(PinnedMemoryConflictError, match="changed after it was loaded"):
        _change(restarted, bank, action, read)

    assert _texts(restarted, bank) == {1: "Prefers night trains."}


# -- a reused number never redirects a delayed change -----------------------------------


@pytest.mark.parametrize("bank", BANKS)
@pytest.mark.parametrize("action", ["replace", "delete", "undo_create"])
def test_a_delayed_change_never_reaches_the_fact_that_took_over_its_number(storage, bank, action) -> None:
    first_request = _service(storage)
    created = _run(first_request, bank, "create", fact_text="Prefers trains.")
    read = created["fact"]
    # Another request deletes the fact and saves an unrelated one, which gets number 1 again.
    other_request = _service(storage)
    _change(other_request, bank, "delete", read)
    unrelated = _run(other_request, bank, "create", fact_text="Lives in Lisbon.")["fact"]
    assert unrelated["memory_id"] == read["memory_id"] == 1

    restarted = _service(storage)
    with pytest.raises(PinnedMemoryConflictError):
        if action == "undo_create":
            _run(restarted, bank, "undo", event_id=created["event_id"])
        else:
            _change(restarted, bank, action, read)

    assert _texts(restarted, bank) == {1: "Lives in Lisbon."}


@pytest.mark.parametrize("bank", BANKS)
def test_undoing_a_delete_is_refused_while_its_number_holds_another_fact(storage, bank) -> None:
    service = _service(storage)
    read = _run(service, bank, "create", fact_text="Prefers trains.")["fact"]
    deleted = _change(service, bank, "delete", read)
    _run(service, bank, "create", fact_text="Lives in Lisbon.")

    with pytest.raises(PinnedMemoryConflictError, match="already in use"):
        _run(_service(storage), bank, "undo", event_id=deleted["event_id"])

    assert _texts(service, bank) == {1: "Lives in Lisbon."}


# -- undo reverses only the current state ---------------------------------------------------


@pytest.mark.parametrize("bank", BANKS)
def test_undoing_an_older_replace_is_refused_after_a_later_replace(storage, bank) -> None:
    service = _service(storage)
    fact_a = _run(service, bank, "create", fact_text="A")["fact"]
    a_to_b = _change(service, bank, "replace", fact_a, fact_text="B")
    b_to_c = _change(service, bank, "replace", a_to_b["fact"], fact_text="C")

    with pytest.raises(PinnedMemoryConflictError, match="changed after"):
        _run(_service(storage), bank, "undo", event_id=a_to_b["event_id"])
    assert _texts(service, bank) == {1: "C"}

    # The latest change can still be undone.
    _run(service, bank, "undo", event_id=b_to_c["event_id"])
    assert _texts(service, bank) == {1: "B"}


@pytest.mark.parametrize("bank", BANKS)
def test_changes_can_be_undone_one_after_another_latest_first(storage, bank) -> None:
    service = _service(storage)
    created = _run(service, bank, "create", fact_text="A")
    a_to_b = _change(service, bank, "replace", created["fact"], fact_text="B")
    b_to_c = _change(service, bank, "replace", a_to_b["fact"], fact_text="C")
    deleted = _change(service, bank, "delete", b_to_c["fact"])

    for event, after in ((deleted, {1: "C"}), (b_to_c, {1: "B"}), (a_to_b, {1: "A"}), (created, {})):
        _run(service, bank, "undo", event_id=event["event_id"])
        assert _texts(service, bank) == after


@pytest.mark.parametrize("bank", BANKS)
def test_undoing_a_create_is_refused_after_a_later_edit(storage, bank) -> None:
    service = _service(storage)
    created = _run(service, bank, "create", fact_text="A")
    _change(service, bank, "replace", created["fact"], fact_text="B")

    with pytest.raises(PinnedMemoryConflictError, match="changed after"):
        _run(_service(storage), bank, "undo", event_id=created["event_id"])

    assert _texts(service, bank) == {1: "B"}


@pytest.mark.parametrize("bank", BANKS)
def test_undoing_a_delete_is_refused_after_the_fact_came_back_and_changed(storage, bank) -> None:
    service = _service(storage)
    fact_b = _change(service, bank, "replace", _run(service, bank, "create", fact_text="A")["fact"], fact_text="B")
    first_delete = _change(service, bank, "delete", fact_b["fact"])
    restored = _run(service, bank, "undo", event_id=first_delete["event_id"])
    fact_c = _change(service, bank, "replace", restored["fact"], fact_text="C")
    second_delete = _change(service, bank, "delete", fact_c["fact"])

    # Undoing the first delete would bring back B and lose C.
    with pytest.raises(PinnedMemoryConflictError, match="changed after"):
        _run(_service(storage), bank, "undo", event_id=first_delete["event_id"])
    assert _texts(service, bank) == {}

    _run(service, bank, "undo", event_id=second_delete["event_id"])
    assert _texts(service, bank) == {1: "C"}


@pytest.mark.parametrize("bank", BANKS)
def test_an_event_is_undone_only_once(storage, bank) -> None:
    service = _service(storage)
    created = _run(service, bank, "create", fact_text="A")
    replaced = _change(service, bank, "replace", created["fact"], fact_text="B")
    _run(service, bank, "undo", event_id=replaced["event_id"])

    with pytest.raises(PinnedMemoryConflictError):
        _run(service, bank, "undo", event_id=replaced["event_id"])
    assert _texts(service, bank) == {1: "A"}


# -- a change reports its own event ---------------------------------------------------------------


def _right_after_the_write_commits(monkeypatch, repository: Any, action: str, then: Any) -> None:
    """Run ``then`` (another request's change) as soon as the transaction that recorded ``action`` commits."""

    insert_event = repository._insert_event
    state = {"done": False}

    def insert_event_and_wait_for_its_commit(conn: Any, **fields: Any) -> str:
        event_id = insert_event(conn, **fields)
        if fields["event_type"] == action and not state["done"]:
            commit = conn.commit

            def commit_then_other_request() -> None:
                commit()
                if not state["done"]:
                    state["done"] = True
                    then()

            conn.commit = commit_then_other_request
        return event_id

    monkeypatch.setattr(repository, "_insert_event", insert_event_and_wait_for_its_commit)


@pytest.mark.parametrize("bank", BANKS)
@pytest.mark.parametrize("action", ["create", "replace", "delete"])
def test_a_change_returns_its_own_event_and_fact_when_another_change_follows_at_once(
    storage, monkeypatch, bank, action
) -> None:
    writer = _service(storage)
    # Another request changes the same number the moment the writer's change is saved.
    other = _service(storage, origin="gateway")
    read = None if action == "create" else _run(writer, bank, "create", fact_text="A")["fact"]

    def other_request() -> None:
        if action == "create":
            _run(other, bank, "delete", memory_id=1)
            _run(other, bank, "create", fact_text="Unrelated")
        elif action == "replace":
            _run(other, bank, "replace", memory_id=1, fact_text="C")
        else:
            _run(other, bank, "create", fact_text="Unrelated")
            _run(other, bank, "delete", memory_id=1)

    _right_after_the_write_commits(monkeypatch, writer.repository, action, other_request)
    if action == "create":
        result = _run(writer, bank, "create", fact_text="B")
    else:
        result = _change(writer, bank, action, read, **({"fact_text": "B"} if action == "replace" else {}))

    event = create_pinned_memory_repository(storage).get_event(result["event_id"])
    assert event is not None and event.event_type == action
    if action == "delete":
        assert json.loads(event.before_json)["fact_text"] == "A"
    else:
        # The event and the fact (with its record digest) are the writer's own.
        assert json.loads(event.after_json)["fact_text"] == "B"
        assert result["fact"]["fact_text"] == "B"
        assert result["fact"]["record_digest"] == pinned_memory_record_digest_values(json.loads(event.after_json))

    # So an undo of the reported event reverses the writer's change, never the other request's.
    restarted = _service(storage)
    if action == "delete":
        _run(restarted, bank, "undo", event_id=result["event_id"])
        assert _texts(restarted, bank) == {1: "A"}
    else:
        with pytest.raises(PinnedMemoryConflictError):
            _run(restarted, bank, "undo", event_id=result["event_id"])
        assert _texts(restarted, bank) == {1: "Unrelated" if action == "create" else "C"}


# -- simultaneous creates ---------------------------------------------------------------------


def test_two_creates_at_the_same_moment_both_succeed_with_distinct_numbers(storage, monkeypatch) -> None:
    # Each create pauses just before it saves its row, for up to a second, so
    # the other create can reach the same point. Without a write lock both
    # have read the free numbers by then and pick the same one; with it, the
    # second create waits for the first and its pause ends at once.
    meeting = threading.Barrier(2, timeout=1.0)
    repositories = [create_pinned_memory_repository(storage) for _ in range(2)]
    for repository in repositories:
        insert = repository._insert_active

        def insert_after_meeting(conn: Any, row: dict[str, Any], _insert: Any = insert) -> None:
            try:
                meeting.wait()
            except threading.BrokenBarrierError:
                pass
            _insert(conn, row)

        monkeypatch.setattr(repository, "_insert_active", insert_after_meeting)

    def create(index: int) -> int:
        row = repositories[index].create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id=TEAM, fact_text=f"Fact {index}", capacity=10)
        return row.fact.memory_id

    with ThreadPoolExecutor(max_workers=2) as pool:
        numbers = list(pool.map(create, range(2)))

    assert sorted(numbers) == [1, 2]
    assert [row.memory_id for row in create_pinned_memory_repository(storage).list_coremem(team_id=TEAM)] == [1, 2]


def test_a_person_s_own_command_still_changes_the_fact_by_number(storage) -> None:
    # People's slash commands name the fact by its number as they see it now;
    # only agent changes must carry the version they read.
    person = _service(storage, origin="gateway")
    _run(person, COREMEM_BANK, "create", fact_text="Ships on Fridays.")

    _run(person, COREMEM_BANK, "replace", memory_id=1, fact_text="Ships on Thursdays.")
    assert _texts(person, COREMEM_BANK) == {1: "Ships on Thursdays."}
    _run(person, COREMEM_BANK, "delete", memory_id=1)
    assert _texts(person, COREMEM_BANK) == {}


# -- fact summaries: version-bound, ledger-free, and cleared on text change / undo ------------


LONG_FACT = (
    "Quarterly release readiness checklist for the platform operations group: freeze schema changes "
    "two business days before cutover, run the automated backup verification drill against staging, "
    "confirm alert routing for primary and secondary on-call rotations, verify rollback scripts "
    "against a clean snapshot, notify partner teams forty-eight hours in advance, and archive the "
    "post-release summary notes in the shared runbook folder before Monday noon UTC."
)
SHORT_SUMMARY = "Release checklist: freeze schema 2 days early, verify staging backup and rollback, notify partners 48h ahead."


def _request_context(
    *,
    request_id: str = "",
    person_id: str = PERSON,
    actor_id: str = "agent_mem_review",
    task_id: str = "task_summary_1",
    kind: ChangeWriterKind = ChangeWriterKind.REQUEST,
) -> PinnedMemoryRequestContext:
    writer = ChangeWriter(kind, person_id=person_id, request_id=request_id if kind is ChangeWriterKind.REQUEST else "")
    return PinnedMemoryRequestContext(
        writer=writer,
        team_id=TEAM,
        canonical_user_id=person_id,
        source=PinnedMemorySource(task_id=task_id),
        actor=PinnedMemoryActor(kind="agent", id=actor_id),
    )


@pytest.mark.parametrize("bank", BANKS)
def test_summarize_stores_version_bound_summary_without_changing_digest_undo_or_ledger(
    storage, bank: str, caplog
) -> None:
    import logging
    from datetime import datetime, timezone

    from storage.change_ledger import ChangeRequestStore

    requests = ChangeRequestStore(storage)
    now = datetime.now(timezone.utc)
    requests.open(team_id=TEAM, request_id="req_lead_1", person_id=PERSON, now=now)
    requests.open(team_id=TEAM, request_id="req_review_1", person_id=PERSON, now=now)

    lead_ctx = _request_context(request_id="req_lead_1", actor_id="agent_lead", task_id="task_lead_1")
    review_ctx = _request_context(request_id="req_review_1", actor_id="agent_mem_review", task_id="task_rev_1")
    person_ctx = _request_context(
        actor_id=PERSON, task_id="task_person_1", kind=ChangeWriterKind.PERSON
    )

    service = _service(storage)
    created = service.create(bank=bank, context=lead_ctx, fact_text=LONG_FACT)
    digest_before = created["fact"]["record_digest"]
    updated_before = created["fact"]["updated_at_utc"]
    create_event_id = created["event_id"]

    with caplog.at_level(logging.INFO):
        summarized = service.summarize(
            bank=bank,
            context=review_ctx,
            memory_id=1,
            summary_text=f"  {SHORT_SUMMARY}\n",
            expected_record_digest=digest_before,
            allowed_fact_text_hashes=(fact_text_sha256(LONG_FACT),),
        )

    assert summarized["ok"] is True
    assert summarized["summary_text"] == SHORT_SUMMARY
    assert summarized["record_digest"] == digest_before
    assert "fact" not in summarized

    # Audit log names structured metadata and never prints fact or summary text.
    saved_logs = [record.getMessage() for record in caplog.records if "event=pinned_memory_summary_saved" in record.getMessage()]
    assert len(saved_logs) == 1
    assert "agent_id=agent_mem_review" in saved_logs[0]
    assert f"verified_person_id={PERSON}" in saved_logs[0]
    assert "task_id=task_rev_1" in saved_logs[0]
    assert f"bank={bank}" in saved_logs[0]
    assert "memory_id=1" in saved_logs[0]
    assert f"fact_text_sha256={fact_text_sha256(LONG_FACT)}" in saved_logs[0]
    assert f"summary_length={len(SHORT_SUMMARY)}" in saved_logs[0]
    assert SHORT_SUMMARY not in saved_logs[0]
    assert "Quarterly release readiness" not in saved_logs[0]

    # No new event was added to pinned_memory_fact_events.
    latest_event = service.repository.get_latest_event(
        bank=bank,
        team_id=TEAM if bank == COREMEM_BANK else "",
        canonical_user_id="" if bank == COREMEM_BANK else PERSON,
        memory_id=1,
    )
    assert latest_event is not None and latest_event.event_id == create_event_id

    # read_facts returns full text + current summary_text and per-id not_found.
    read_result = service.read_facts(bank=bank, context=lead_ctx, memory_ids=[1, 99, 1])
    assert [fact["memory_id"] for fact in read_result["facts"]] == [1]
    assert read_result["facts"][0]["fact_text"] == LONG_FACT
    assert read_result["facts"][0]["summary_text"] == SHORT_SUMMARY
    assert read_result["facts"][0]["record_digest"] == digest_before
    assert read_result["facts"][0]["updated_at_utc"] == updated_before
    assert read_result["not_found"] == [
        {"memory_id": 99, "error_code": "not_found", "message": f"{bank} #99 was not found."}
    ]

    # A lead replace using the digest read BEFORE summarize still succeeds without conflict.
    replaced = service.replace(
        bank=bank,
        context=lead_ctx,
        memory_id=1,
        tags=["release"],
        expected_record_digest=digest_before,
    )
    assert replaced["fact"]["tags"] == ["release"]

    # Re-summarize under the new digest, then verify a person's edit has no change-ledger conflict.
    service.summarize(
        bank=bank,
        context=review_ctx,
        memory_id=1,
        summary_text=SHORT_SUMMARY,
        expected_record_digest=replaced["fact"]["record_digest"],
        allowed_fact_text_hashes=(fact_text_sha256(LONG_FACT),),
    )
    person_service = _service(storage, origin="gateway")
    person_edit = person_service.replace(bank=bank, context=person_ctx, memory_id=1, fact_text="Updated by person.")
    assert person_edit["fact"]["fact_text"] == "Updated by person."
    # Text changed -> summary was cleared.
    after_read = service.read_facts(bank=bank, context=lead_ctx, memory_ids=[1])
    assert after_read["facts"][0]["summary_text"] is None

    # Undo of a fact that was summarized still succeeds and clears the summary.
    second = service.create(bank=bank, context=lead_ctx, fact_text=LONG_FACT)
    service.summarize(
        bank=bank,
        context=review_ctx,
        memory_id=second["memory_id"],
        summary_text=SHORT_SUMMARY,
        expected_record_digest=second["fact"]["record_digest"],
        allowed_fact_text_hashes=(fact_text_sha256(LONG_FACT),),
    )
    undone = service.undo(bank=bank, context=lead_ctx, event_id=second["event_id"])
    assert undone["deleted"] is True


@pytest.mark.parametrize("bank", BANKS)
def test_summarize_refuses_stale_digest_invalid_text_and_disabled_agent_writes(
    storage, bank: str, caplog
) -> None:
    import logging

    service = _service(storage)
    created = _run(service, bank, "create", fact_text=LONG_FACT)["fact"]
    digest = created["record_digest"]
    long_hashes = (fact_text_sha256(LONG_FACT),)

    # Missing allowed_fact_text_hashes is refused at the service boundary (C25).
    with pytest.raises(PinnedMemoryInputError, match="allowed_fact_text_hashes"):
        _run(service, bank, "summarize", memory_id=1, summary_text=SHORT_SUMMARY, expected_record_digest=digest)

    # Missing record_digest.
    with pytest.raises(PinnedMemoryInputError, match="record_digest"):
        _run(
            service,
            bank,
            "summarize",
            memory_id=1,
            summary_text=SHORT_SUMMARY,
            allowed_summary_fact_text_hashes=long_hashes,
        )

    # Empty / whitespace summary.
    with caplog.at_level(logging.INFO):
        with pytest.raises(PinnedMemoryInputError, match="non-empty"):
            _run(
                service,
                bank,
                "summarize",
                memory_id=1,
                summary_text="   \n  ",
                expected_record_digest=digest,
                allowed_summary_fact_text_hashes=long_hashes,
            )
    assert any("event=pinned_memory_summary_refused reason=empty_summary" in r.getMessage() for r in caplog.records)

    # Longer than configured fact_summary_max_chars (refusal states the configured limit).
    narrow_service = PinnedMemoryService(
        create_pinned_memory_repository(storage),
        config={"review": {"fact_summary_min_chars": 400, "fact_summary_max_chars": 40}},
        command_origin=AGENT_TOOL,
    )
    too_long = "x" * 41
    with pytest.raises(PinnedMemoryInputError, match="maximum length of 40 characters"):
        _run(
            narrow_service,
            bank,
            "summarize",
            memory_id=1,
            summary_text=too_long,
            expected_record_digest=digest,
            allowed_summary_fact_text_hashes=long_hashes,
        )
    assert all(too_long not in r.getMessage() for r in caplog.records)

    # Summary not shorter than the fact text.
    short_fact = _run(service, bank, "create", fact_text="Prefers morning standups.")["fact"]
    with pytest.raises(PinnedMemoryInputError, match="must be shorter than the fact text"):
        _run(
            service,
            bank,
            "summarize",
            memory_id=short_fact["memory_id"],
            summary_text="Prefers morning standups.",
            expected_record_digest=short_fact["record_digest"],
            allowed_summary_fact_text_hashes=(fact_text_sha256("Prefers morning standups."),),
        )

    # Agent writes disabled for bank refuses summarize and names the setting.
    disabled_service = PinnedMemoryService(
        create_pinned_memory_repository(storage),
        config={bank: {"agent_write_tools_enabled": False}},
        command_origin=AGENT_TOOL,
    )
    with pytest.raises(PinnedMemoryInputError, match=f"agent\\.memory\\.{bank}\\.agent_write_tools_enabled=false"):
        _run(
            disabled_service,
            bank,
            "summarize",
            memory_id=1,
            summary_text=SHORT_SUMMARY,
            expected_record_digest=digest,
            allowed_summary_fact_text_hashes=long_hashes,
        )

    # Stale record_digest after text change raises PinnedMemoryConflictError.
    _change(service, bank, "replace", created, fact_text=LONG_FACT + " Extra detail.")
    with pytest.raises(PinnedMemoryConflictError, match="changed after it was loaded"):
        _run(
            service,
            bank,
            "summarize",
            memory_id=1,
            summary_text=SHORT_SUMMARY,
            expected_record_digest=digest,
            allowed_summary_fact_text_hashes=long_hashes,
        )


@pytest.mark.parametrize("bank", BANKS)
def test_replace_undo_and_attempt_decline_tracking_on_summaries(storage, bank: str) -> None:
    service = _service(storage)
    repo = service.repository
    team_id = TEAM if bank == COREMEM_BANK else ""
    person_id = "" if bank == COREMEM_BANK else PERSON

    created = _run(service, bank, "create", fact_text=LONG_FACT)["fact"]
    text_hash = fact_text_sha256(LONG_FACT)

    # Queuing binds summary_attempt_job_id without counting queued work as failed attempts (F4).
    assert repo.record_summary_attempts(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_1"
    ) == 1
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert (row.summary_attempt_sha256, row.summary_attempt_count, row.summary_attempt_job_id) == (text_hash, 0, "job_1")

    # Ending job_1 as failed increments summary_attempt_count once and clears summary_attempt_job_id.
    assert repo.record_summary_attempt_failure(
        bank=bank,
        team_id=team_id,
        canonical_user_id=person_id,
        expected_hashes={1: text_hash},
        review_job_id="job_1",
        max_attempts=3,
    ) == ([1], [])
    assert repo.record_summary_attempts(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_2"
    ) == 1
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert (row.summary_attempt_sha256, row.summary_attempt_count, row.summary_attempt_job_id) == (text_hash, 1, "job_2")

    # Declining requires the resolving job id to match summary_attempt_job_id (F8).
    assert repo.mark_summary_declined(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_wrong"
    ) == []
    declined = repo.mark_summary_declined(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_2"
    )
    assert declined == [1]
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.summary_declined_sha256 == text_hash
    assert row.summary_attempt_job_id is None

    # Tag-only edit followed by undo keeps summary_declined_sha256 intact (F7).
    tag_while_declined = _change(service, bank, "replace", created, fact_text=LONG_FACT, tags=["declined_tag"])
    _run(service, bank, "undo", event_id=tag_while_declined["event_id"])
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.summary_declined_sha256 == text_hash

    # Saving a summary clears summary_declined_sha256 and summary_attempt_job_id; if summary is later
    # cleared before resolve, the old job cannot falsely decline the fact it summarized (F8).
    assert repo.record_summary_attempts(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_3"
    ) == 1
    current_digest = _run(service, bank, "show", memory_id=1)["fact"]["record_digest"]
    _run(
        service,
        bank,
        "summarize",
        memory_id=1,
        summary_text=SHORT_SUMMARY,
        expected_record_digest=current_digest,
        allowed_summary_fact_text_hashes=(text_hash,),
    )
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.summary_attempt_job_id is None
    assert repo.mark_summary_declined(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_3"
    ) == []

    # Tag-only replace keeps the summary intact, and undoing that tag-only replace also keeps it intact (F7).
    current_fact = _run(service, bank, "show", memory_id=1)["fact"]
    tag_replaced = _change(service, bank, "replace", current_fact, fact_text=LONG_FACT, tags=["ops"])
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.has_current_summary() and row.current_summary_text == SHORT_SUMMARY
    _run(service, bank, "undo", event_id=tag_replaced["event_id"])
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.has_current_summary() and row.current_summary_text == SHORT_SUMMARY

    # Re-apply tag-only replace so the subsequent replace-event and text-replace assertions still run cleanly.
    current_fact = _run(service, bank, "show", memory_id=1)["fact"]
    tag_replaced = _change(service, bank, "replace", current_fact, fact_text=LONG_FACT, tags=["ops"])
    replace_event = repo.get_event(tag_replaced["event_id"])
    assert replace_event is not None
    import json
    for snapshot_json in (replace_event.before_json, replace_event.after_json):
        snapshot = json.loads(snapshot_json)
        for derived_column in (
            "summary_text",
            "summary_source_sha256",
            "summary_attempt_sha256",
            "summary_attempt_count",
            "summary_attempt_job_id",
            "summary_declined_sha256",
        ):
            assert derived_column not in snapshot

    # Undo of a text-changing replace resets all summary columns to empty (while tag-only undo above kept them).
    current_fact = _run(service, bank, "show", memory_id=1)["fact"]
    text_replaced = _change(service, bank, "replace", current_fact, fact_text=LONG_FACT + " Updated.")
    updated_fact = _run(service, bank, "show", memory_id=1)["fact"]
    _run(
        service,
        bank,
        "summarize",
        memory_id=1,
        summary_text="Summary of updated fact.",
        expected_record_digest=updated_fact["record_digest"],
        allowed_summary_fact_text_hashes=(fact_text_sha256(LONG_FACT + " Updated."),),
    )
    _run(service, bank, "undo", event_id=text_replaced["event_id"])
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.summary_text is None and row.summary_source_sha256 is None and row.summary_attempt_count == 0

    # Re-summarize, delete, and undo delete -> restored fact has no summary.
    refreshed = _run(service, bank, "show", memory_id=1)["fact"]
    _run(
        service,
        bank,
        "summarize",
        memory_id=1,
        summary_text=SHORT_SUMMARY,
        expected_record_digest=refreshed["record_digest"],
        allowed_summary_fact_text_hashes=(text_hash,),
    )
    deleted = _change(service, bank, "delete", refreshed)
    _run(service, bank, "undo", event_id=deleted["event_id"])
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.summary_text is None and row.summary_source_sha256 is None

    # Text-changing replace clears summary and attempt counters.
    refreshed = _run(service, bank, "show", memory_id=1)["fact"]
    repo.record_summary_attempts(
        bank=bank, team_id=team_id, canonical_user_id=person_id, expected_hashes={1: text_hash}, review_job_id="job_3"
    )
    _run(
        service,
        bank,
        "summarize",
        memory_id=1,
        summary_text=SHORT_SUMMARY,
        expected_record_digest=refreshed["record_digest"],
        allowed_summary_fact_text_hashes=(text_hash,),
    )
    _change(service, bank, "replace", refreshed, fact_text=LONG_FACT + " Revised.")
    row = (repo.list_coremem(team_id=TEAM) if bank == COREMEM_BANK else repo.list_usermem(canonical_user_id=PERSON))[0]
    assert row.summary_text is None
    assert row.summary_source_sha256 is None
    assert row.summary_attempt_sha256 is None
    assert row.summary_attempt_count == 0
    assert row.summary_attempt_job_id is None
    assert row.summary_declined_sha256 is None


@pytest.mark.own_database
def test_ensure_column_upgrades_existing_table_without_summary_columns(storage) -> None:
    """Opening the repository on an older 23-column table adds the 6 summary columns cleanly."""
    from storage.backends import STORAGE_BACKEND_SQLITE
    from storage.postgres_connection import connect_postgres
    from storage.sqlite_connection import connect_sqlite

    create_old_table_sql = """
        CREATE TABLE pinned_memory_facts_active (
            bank TEXT NOT NULL,
            team_id TEXT NOT NULL DEFAULT '',
            canonical_user_id TEXT NOT NULL DEFAULT '',
            memory_id INTEGER NOT NULL,
            fact_uuid TEXT NOT NULL UNIQUE,
            fact_text TEXT NOT NULL,
            valid_from_utc TEXT NOT NULL,
            invalid_after_utc TEXT,
            tags_json TEXT NOT NULL DEFAULT '[]',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            source_conversation_id TEXT,
            source_task_id TEXT,
            source_turn_index INTEGER,
            source_gateway_session_key TEXT,
            source_channel_name TEXT,
            source_chat_id TEXT,
            source_thread_id TEXT,
            created_by_kind TEXT NOT NULL,
            created_by_id TEXT,
            created_by_display_name TEXT,
            created_at_utc TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL,
            source_key TEXT,
            PRIMARY KEY (bank, team_id, canonical_user_id, memory_id)
        )
    """
    now = "2026-01-01T00:00:00+00:00"
    if storage.backend == STORAGE_BACKEND_SQLITE:
        with connect_sqlite(str(storage.sqlite_path)) as conn:
            conn.execute(create_old_table_sql)
            conn.execute(
                "INSERT INTO pinned_memory_facts_active VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (COREMEM_BANK, TEAM, "", 1, "fact_legacy_1", LONG_FACT, now, None, "[]", "{}", None, None, None, None, None, None, None, "user", None, None, now, now, None),
            )
            conn.commit()
    else:
        with connect_postgres(str(storage.postgres_dsn)) as conn:
            conn.execute(create_old_table_sql)
            conn.execute(
                "INSERT INTO pinned_memory_facts_active VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (COREMEM_BANK, TEAM, "", 1, "fact_legacy_1", LONG_FACT, now, None, "[]", "{}", None, None, None, None, None, None, None, "user", None, None, now, now, None),
            )
            conn.commit()

    service = _service(storage)
    rows = service.repository.list_coremem(team_id=TEAM)
    assert len(rows) == 1
    assert rows[0].summary_text is None
    assert rows[0].summary_attempt_count == 0
    assert rows[0].has_current_summary() is False

    shown = _run(service, COREMEM_BANK, "show", memory_id=1)["fact"]
    summarized = _run(
        service,
        COREMEM_BANK,
        "summarize",
        memory_id=1,
        summary_text=SHORT_SUMMARY,
        expected_record_digest=shown["record_digest"],
        allowed_summary_fact_text_hashes=(fact_text_sha256(LONG_FACT),),
    )
    assert summarized["summary_text"] == SHORT_SUMMARY


def test_record_summary_attempt_failure_counts_ended_jobs_and_caps_once(storage) -> None:
    service = _service(storage)
    created = _run(service, COREMEM_BANK, "create", fact_text=LONG_FACT)["fact"]
    mid = created["memory_id"]
    digest = fact_text_sha256(LONG_FACT)

    # First two ended failures increment count without hitting cap.
    for idx in (1, 2):
        service.repository.record_summary_attempts(
            bank=COREMEM_BANK,
            team_id=TEAM,
            expected_hashes={mid: digest},
            review_job_id=f"job_{idx}",
        )
        assert service.repository.record_summary_attempt_failure(
            bank=COREMEM_BANK,
            team_id=TEAM,
            expected_hashes={mid: digest},
            review_job_id=f"job_{idx}",
            max_attempts=3,
        ) == ([mid], [])
    row = next(item for item in service.repository.list_coremem(team_id=TEAM) if item.memory_id == mid)
    assert row.summary_attempt_count == 2
    assert row.summary_attempt_job_id is None

    # Third attempt fails: wrong job id is ignored; matching job id caps once and clears summary_attempt_job_id.
    service.repository.record_summary_attempts(
        bank=COREMEM_BANK,
        team_id=TEAM,
        expected_hashes={mid: digest},
        review_job_id="job_3",
    )
    assert service.repository.record_summary_attempt_failure(
        bank=COREMEM_BANK,
        team_id=TEAM,
        expected_hashes={mid: digest},
        review_job_id="job_wrong",
        max_attempts=3,
    ) == ([], [])
    assert service.repository.record_summary_attempt_failure(
        bank=COREMEM_BANK,
        team_id=TEAM,
        expected_hashes={mid: digest},
        review_job_id="job_3",
        max_attempts=3,
    ) == ([mid], [mid])
    # Second recording is idempotent and returns empty lists.
    assert service.repository.record_summary_attempt_failure(
        bank=COREMEM_BANK,
        team_id=TEAM,
        expected_hashes={mid: digest},
        review_job_id="job_3",
        max_attempts=3,
    ) == ([], [])
    capped = next(item for item in service.repository.list_coremem(team_id=TEAM) if item.memory_id == mid)
    assert capped.summary_attempt_count == 3
    assert capped.summary_attempt_sha256 == digest
    assert capped.summary_attempt_job_id is None
