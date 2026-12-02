from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import pytest

from custom_agents.memory_review_store import MemoryReviewStore
from storage import postgres_connection
from storage.config import StorageSettings, resolve_storage_settings
from storage.memory_review_repository import PostgresMemoryReviewRepository

BACKENDS = [
    "sqlite",
    pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres, pytest.mark.integration]),
]
_PAUSE_SECONDS = 0.4


@contextmanager
def _store_settings(backend: str, tmp_path: Path) -> Iterator[StorageSettings]:
    if backend == "sqlite":
        yield resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "review.db")}})
        return
    from psycopg.conninfo import make_conninfo

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to run PostgreSQL memory review store tests.")
    schema = "mem_review_test_" + uuid4().hex
    with postgres_connection.connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        yield resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
    finally:
        with postgres_connection.connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


class _PausedAfterRead:
    """Wraps a connection to pause once right after the pending-check SELECT."""

    def __init__(self, conn: Any, marker: str, read_event: threading.Event) -> None:
        self._conn = conn
        self._marker = marker
        self._read_event = read_event

    def __enter__(self) -> "_PausedAfterRead":
        self._conn.__enter__()
        return self

    def __exit__(self, *exc: object) -> object:
        return self._conn.__exit__(*exc)

    def execute(self, sql: str, params: object = None) -> Any:
        cursor = self._conn.execute(sql) if params is None else self._conn.execute(sql, params)
        if self._marker in sql and not self._read_event.is_set():
            self._read_event.set()
            time.sleep(_PAUSE_SECONDS)
        return cursor

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)


def test_memory_review_store_jobs_claim_and_complete(tmp_path: Path) -> None:
    store = MemoryReviewStore(str(tmp_path / "review.db"), logger=logging.getLogger("test"))
    job = store.enqueue_review_job(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        task_id="task_review",
        conversation_id="conversation_review",
        turn_index=3,
        source_payload={"review_kind": "conversation_window"},
    )

    fetched = store.get_review_job(job.review_job_id)
    assert fetched is not None
    assert fetched.source_payload["review_kind"] == "conversation_window"

    claimed = store.claim_review_jobs_for_role(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_1",
        limit=1,
    )
    assert [item.review_job_id for item in claimed] == [job.review_job_id]

    store.mark_review_job_completed(job.review_job_id, claimer_agent_id="agent_1")
    completed = store.get_review_job(job.review_job_id)
    assert completed is not None
    assert completed.status == "completed"


def test_memory_review_store_does_not_replay_expired_claim(tmp_path: Path) -> None:
    db_path = tmp_path / "review.db"
    store = MemoryReviewStore(str(db_path), logger=logging.getLogger("test"))
    job = store.enqueue_review_job(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        task_id="task_review",
        conversation_id="conversation_review",
        turn_index=1,
        source_payload={"review_kind": "usermem_audit"},
    )
    first_claim = store.claim_review_jobs_for_role(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_1",
        limit=1,
        claim_ttl_seconds=1,
    )
    assert first_claim[0].review_job_id == job.review_job_id

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at = ? WHERE review_job_id = ?",
            ("2000-01-01T00:00:00+00:00", job.review_job_id),
        )
        conn.commit()

    second_claim = store.claim_review_jobs_for_role(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_2",
        limit=1,
    )
    assert second_claim == []
    assert store.get_review_job(job.review_job_id).claim_owner_agent_id == "agent_1"


def test_memory_review_store_claims_exact_job_without_touching_role_backlog(tmp_path: Path) -> None:
    store = MemoryReviewStore(str(tmp_path / "review.db"), logger=logging.getLogger("test"))
    older_jobs = [
        store.enqueue_review_job(
            owner_team_id="team_test",
            owner_named_agent_type="MemReviewAgent",
            task_id=f"task_backlog_{index}",
            conversation_id="conversation_review",
            turn_index=index,
            source_payload={"review_kind": "conversation_window"},
        )
        for index in range(51)
    ]
    target = store.enqueue_review_job(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        task_id="task_target",
        conversation_id="conversation_review",
        turn_index=52,
        source_payload={"review_kind": "conversation_window"},
    )

    claimed = store.claim_review_job(
        target.review_job_id,
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_target",
    )

    assert claimed is not None
    assert claimed.review_job_id == target.review_job_id
    assert claimed.claim_owner_agent_id == "agent_target"
    assert all(store.get_review_job(job.review_job_id).status == "queued" for job in older_jobs)


def test_memory_review_store_exact_claim_enforces_role_and_preserves_expired_job(tmp_path: Path) -> None:
    db_path = tmp_path / "review.db"
    store = MemoryReviewStore(str(db_path), logger=logging.getLogger("test"))
    job = store.enqueue_review_job(
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        task_id="task_review",
        conversation_id="conversation_review",
        turn_index=1,
        source_payload={"review_kind": "usermem_audit"},
    )

    assert store.claim_review_job(
        job.review_job_id,
        owner_team_id="other_team",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_wrong_team",
    ) is None
    assert store.get_review_job(job.review_job_id).status == "queued"

    first_claim = store.claim_review_job(
        job.review_job_id,
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_1",
    )
    assert first_claim is not None
    assert store.claim_review_job(
        job.review_job_id,
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_2",
    ) is None

    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE memory_review_jobs SET claim_expires_at = ? WHERE review_job_id = ?",
            ("2000-01-01T00:00:00+00:00", job.review_job_id),
        )
        conn.commit()

    reclaimed = store.claim_review_job(
        job.review_job_id,
        owner_team_id="team_test",
        owner_named_agent_type="MemReviewAgent",
        claimer_agent_id="agent_2",
    )
    assert reclaimed is None
    assert store.get_review_job(job.review_job_id).claim_owner_agent_id == "agent_1"


def test_pending_query_filters_history_and_other_teams_before_limit(tmp_path: Path) -> None:
    store = MemoryReviewStore(str(tmp_path / "pending.db"))
    def enqueue(team, name):
        return store.enqueue_review_job(owner_team_id=team, owner_named_agent_type="MemReviewAgent", task_id=name, conversation_id=name, turn_index=1, source_payload={})
    completed = enqueue("team", "completed")
    store.claim_review_job(completed.review_job_id, owner_team_id="team", owner_named_agent_type="MemReviewAgent", claimer_agent_id="worker")
    store.mark_review_job_completed(completed.review_job_id, claimer_agent_id="worker")
    enqueue("other", "other-owner")
    pending = enqueue("team", "pending")
    rows = store.list_review_jobs(limit=1, owner_team_id="team", owner_named_agent_type="MemReviewAgent", pending_only=True)
    assert [row.review_job_id for row in rows] == [pending.review_job_id]


@pytest.mark.parametrize("backend", BACKENDS)
def test_enqueue_review_job_if_no_pending_dedupes_by_role_and_conversation(backend: str, tmp_path: Path) -> None:
    with _store_settings(backend, tmp_path) as settings:
        store = MemoryReviewStore(storage_settings=settings, logger=logging.getLogger("test"))
        conv_a = "fact_summary:team_a:coremem:person_a"
        conv_b = "fact_summary:team_a:coremem:person_b"

        first = store.enqueue_review_job_if_no_pending(
            owner_team_id="team_a",
            owner_named_agent_type="MemReviewAgent",
            task_id="task_1",
            conversation_id=conv_a,
            turn_index=0,
            source_payload={"review_kind": "fact_summary", "bank": "coremem"},
        )
        assert first is not None
        assert first.status == "queued"

        # Same (team, role, conversation_id) while queued is deduplicated.
        assert (
            store.enqueue_review_job_if_no_pending(
                owner_team_id="team_a",
                owner_named_agent_type="MemReviewAgent",
                task_id="task_2",
                conversation_id=conv_a,
                turn_index=0,
                source_payload={"review_kind": "fact_summary", "bank": "coremem"},
            )
            is None
        )

        # Another person's synthetic conversation_id or another team is allowed.
        other_person = store.enqueue_review_job_if_no_pending(
            owner_team_id="team_a",
            owner_named_agent_type="MemReviewAgent",
            task_id="task_b",
            conversation_id=conv_b,
            turn_index=0,
            source_payload={"review_kind": "fact_summary", "bank": "coremem"},
        )
        assert other_person is not None
        other_team = store.enqueue_review_job_if_no_pending(
            owner_team_id="team_b",
            owner_named_agent_type="MemReviewAgent",
            task_id="task_other_team",
            conversation_id=conv_a,
            turn_index=0,
            source_payload={"review_kind": "fact_summary", "bank": "coremem"},
        )
        assert other_team is not None

        # Exact-column lookup works even when >200 other pending jobs exist.
        for idx in range(205):
            store.enqueue_review_job(
                owner_team_id="team_a",
                owner_named_agent_type="MemReviewAgent",
                task_id=f"noise_{idx}",
                conversation_id=f"conv_noise_{idx}",
                turn_index=1,
                source_payload={"review_kind": "conversation_window"},
            )
        assert (
            store.enqueue_review_job_if_no_pending(
                owner_team_id="team_a",
                owner_named_agent_type="MemReviewAgent",
                task_id="task_still_blocked",
                conversation_id=conv_a,
                turn_index=0,
                source_payload={"review_kind": "fact_summary"},
            )
            is None
        )

        # Claimed job still blocks a duplicate.
        claimed = store.claim_review_job(
            first.review_job_id,
            owner_team_id="team_a",
            owner_named_agent_type="MemReviewAgent",
            claimer_agent_id="reviewer_1",
        )
        assert claimed is not None
        assert (
            store.enqueue_review_job_if_no_pending(
                owner_team_id="team_a",
                owner_named_agent_type="MemReviewAgent",
                task_id="task_while_claimed",
                conversation_id=conv_a,
                turn_index=0,
                source_payload={"review_kind": "fact_summary"},
            )
            is None
        )

        # Once terminal (completed / skipped / failed), a fresh enqueue succeeds.
        for transition in ("completed", "skipped", "failed"):
            if transition == "completed":
                store.mark_review_job_completed(claimed.review_job_id, claimer_agent_id="reviewer_1")
            elif transition == "skipped":
                store.mark_review_job_skipped(claimed.review_job_id, claimer_agent_id="reviewer_1")
            else:
                store.mark_review_job_failed(claimed.review_job_id, claimer_agent_id="reviewer_1", error_text="err")
            replacement = store.enqueue_review_job_if_no_pending(
                owner_team_id="team_a",
                owner_named_agent_type="MemReviewAgent",
                task_id=f"after_{transition}",
                conversation_id=conv_a,
                turn_index=0,
                source_payload={"review_kind": "fact_summary"},
            )
            assert replacement is not None and replacement.review_job_id != claimed.review_job_id
            claimed = store.claim_review_job(
                replacement.review_job_id,
                owner_team_id="team_a",
                owner_named_agent_type="MemReviewAgent",
                claimer_agent_id="reviewer_1",
            )
            assert claimed is not None


@pytest.mark.parametrize("backend", BACKENDS)
def test_enqueue_review_job_if_no_pending_paused_first_writer_serializes_concurrent_calls(
    backend: str, tmp_path: Path
) -> None:
    with _store_settings(backend, tmp_path) as settings:
        first_store = MemoryReviewStore(storage_settings=settings, logger=logging.getLogger("test"))
        second_store = MemoryReviewStore(storage_settings=settings, logger=logging.getLogger("test"))
        conv_id = "fact_summary:team_race:coremem:person_a"

        read_event = threading.Event()
        real_connect = first_store._repository._connect
        first_store._repository._connect = lambda: _PausedAfterRead(  # type: ignore[method-assign]
            real_connect(), "FROM memory_review_jobs", read_event
        )

        results: dict[str, Any] = {}
        errors: list[BaseException] = []
        second_finished_at: list[float] = []
        first_finished_at: list[float] = []

        def run_first() -> None:
            try:
                results["first"] = first_store.enqueue_review_job_if_no_pending(
                    owner_team_id="team_race",
                    owner_named_agent_type="MemReviewAgent",
                    task_id="race_1",
                    conversation_id=conv_id,
                    turn_index=0,
                    source_payload={"review_kind": "fact_summary"},
                )
                first_finished_at.append(time.monotonic())
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        def run_second() -> None:
            try:
                assert read_event.wait(timeout=5.0), "first writer did not reach pending check"
                results["second"] = second_store.enqueue_review_job_if_no_pending(
                    owner_team_id="team_race",
                    owner_named_agent_type="MemReviewAgent",
                    task_id="race_2",
                    conversation_id=conv_id,
                    turn_index=0,
                    source_payload={"review_kind": "fact_summary"},
                )
                second_finished_at.append(time.monotonic())
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        t1 = threading.Thread(target=run_first)
        t2 = threading.Thread(target=run_second)
        t1.start()
        t2.start()
        t1.join(timeout=15.0)
        t2.join(timeout=15.0)

        assert not errors, errors
        assert results["first"] is not None
        assert results["second"] is None
        assert first_finished_at and second_finished_at
        assert second_finished_at[0] >= first_finished_at[0] - 0.02
        pending = second_store.list_review_jobs(
            limit=50,
            owner_team_id="team_race",
            owner_named_agent_type="MemReviewAgent",
            pending_only=True,
        )
        matching = [row for row in pending if row.conversation_id == conv_id]
        assert len(matching) == 1
        assert matching[0].review_job_id == results["first"].review_job_id


def test_postgres_memory_review_repository_uses_write_lock_key_and_begin_write(monkeypatch: pytest.MonkeyPatch) -> None:
    lock_keys = [
        value
        for name, value in vars(postgres_connection).items()
        if name.endswith("_WRITE_LOCK_KEY") and isinstance(value, int)
    ]
    assert postgres_connection.MEMORY_REVIEW_WRITE_LOCK_KEY in lock_keys
    assert len(lock_keys) == len(set(lock_keys))

    events: list[str] = []
    seen_lock_keys: list[int | None] = []

    class _FakeCursor:
        def __init__(self, row: Any = None) -> None:
            self._row = row

        def fetchone(self) -> Any:
            return self._row

    class _FakeConn:
        dialect = postgres_connection.POSTGRES

        def __enter__(self) -> "_FakeConn":
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

        def begin_write(self) -> None:
            events.append("begin_write")

        def execute(self, sql: str, _params: object = None) -> _FakeCursor:
            normalized = " ".join(sql.split())
            if normalized.startswith("SELECT review_job_id FROM memory_review_jobs WHERE owner_team_id"):
                events.append("select_pending")
                return _FakeCursor({"review_job_id": "existing_job"})
            return _FakeCursor(None)

        def commit(self) -> None:
            events.append("commit")

    def _fake_connect(_dsn: str, *, write_lock_key: int | None = None) -> _FakeConn:
        seen_lock_keys.append(write_lock_key)
        return _FakeConn()

    monkeypatch.setattr("storage.memory_review_repository.validate_postgres_connection", lambda _dsn: None)
    monkeypatch.setattr("storage.memory_review_repository.connect_postgres", _fake_connect)
    monkeypatch.setattr("storage.memory_review_repository.begin_schema_setup", lambda *_args, **_kwargs: None)
    monkeypatch.setattr("storage.memory_review_repository.ensure_column", lambda *_args, **_kwargs: None)

    repo = PostgresMemoryReviewRepository("postgresql://postgres@127.0.0.1/test")
    events.clear()
    seen_lock_keys.clear()

    result = repo.enqueue_review_job_if_no_pending(
        owner_team_id="team_pg",
        owner_named_agent_type="MemReviewAgent",
        task_id="task_pg",
        conversation_id="fact_summary:team_pg:coremem:person_a",
        turn_index=0,
        source_payload={"review_kind": "fact_summary"},
    )
    assert result is None
    assert seen_lock_keys == [postgres_connection.MEMORY_REVIEW_WRITE_LOCK_KEY]
    assert events == ["begin_write", "select_pending", "commit"]
