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

import os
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
)
from storage.config import StorageSettings, resolve_storage_settings
from storage.pinned_memory_repository import (
    PinnedMemoryConflictError,
    create_pinned_memory_repository,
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
def test_changes_can_be_undone_one_after_another_latest_first(storage, bank) -> None:
    service = _service(storage)
    created = _run(service, bank, "create", fact_text="A")
    a_to_b = _change(service, bank, "replace", created["fact"], fact_text="B")
    b_to_c = _change(service, bank, "replace", a_to_b["fact"], fact_text="C")
    deleted = _change(service, bank, "delete", b_to_c["fact"])

    for event, after in ((deleted, {1: "C"}), (b_to_c, {1: "B"}), (a_to_b, {1: "A"}), (created, {})):
        _run(service, bank, "undo", event_id=event["event_id"])
        assert _texts(service, bank) == after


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


# -- simultaneous creates ---------------------------------------------------------------------
