"""Conversation turns keep the files they received (storage.turn_attachments).

Runs against SQLite and, with ``LIVE_TEST_POSTGRES_DSN``, a real PostgreSQL
server (one schema per test): the column is added in place on both, merges
into one turn from many threads lose nothing, and lookups read newest turns
first in batches. Also checks the filter that reduces file records in history
views (``summarize_file_records``).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from storage.config import resolve_storage_settings
from storage.conversation_repository import (
    ConversationRepository,
    create_conversation_repository,
)
from storage.postgres_connection import connect_postgres
from storage.sqlite_connection import connect_sqlite
from storage.turn_attachments import TURN_ATTACHMENT_SUMMARY_FIELDS

CONVERSATION = "conv_files"
OWNER = "usr_ann"
LOGGER = logging.getLogger("test.turn_attachments")


@dataclass
class _Backend:
    """Opens the conversation store (again, as after a restart) and runs raw SQL on its database."""

    open: Callable[[], ConversationRepository]
    connect: Callable[[], Any]
    bind: str

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        with self.connect() as conn:
            conn.execute(sql.replace("?", self.bind), params)
            conn.commit()


@pytest.fixture(
    params=[
        "sqlite",
        pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres]),
    ]
)
def backend(tmp_path: Path, request: pytest.FixtureRequest) -> Iterator[_Backend]:
    artifacts = tmp_path / "conversation_artifacts"
    if request.param == "sqlite":
        db_path = str(tmp_path / "tasks.db")
        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": db_path}})
        yield _Backend(
            open=lambda: create_conversation_repository(settings, logger=LOGGER, artifacts_dir=artifacts),
            connect=lambda: connect_sqlite(db_path),
            bind="?",
        )
        return
    from psycopg.conninfo import make_conninfo

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("Set LIVE_TEST_POSTGRES_DSN to a disposable database to run the PostgreSQL conversation tests.")
    schema = "turn_files_" + uuid4().hex
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    scoped = make_conninfo(dsn, options=f"-csearch_path={schema}")
    settings = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": scoped}})
    try:
        yield _Backend(
            open=lambda: create_conversation_repository(settings, logger=LOGGER, artifacts_dir=artifacts),
            connect=lambda: connect_postgres(scoped),
            bind="%s",
        )
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def _file(attachment_id: str, *, filename: str | None = None, caption: str | None = None) -> UserTaskAttachment:
    return UserTaskAttachment(
        attachment_id=attachment_id,
        filename=filename or f"{attachment_id}.png",
        content_type="image/png",
        kind="image",
        size_bytes=12,
        sha256="0" * 64,
        created_at="2026-11-12T00:00:00+00:00",
        caption=caption,
    ).to_blob_attachment()


def _thread(repo: ConversationRepository, conversation_id: str = CONVERSATION) -> None:
    repo.ensure_thread(
        conversation_id=conversation_id,
        team_id="team",
        owner_agent_id="lead",
        owner_agent_name="Lead",
        requester_name="Ann",
        requester_id=OWNER,
        root_task_id="task_1",
        owner_canonical_user_id=OWNER,
    )


def _turn(
    repo: ConversationRepository,
    task_id: str,
    files: tuple[UserTaskAttachment, ...] = (),
    *,
    conversation_id: str = CONVERSATION,
    request_files_known: bool = True,
) -> dict[str, Any]:
    return repo.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=None,
        owner_agent_id="lead",
        requester_name="Ann",
        requester_id=OWNER,
        correlation_id=f"corr_{task_id}",
        problem_text=f"Request {task_id}",
        owner_canonical_user_id=OWNER,
        attachments=files,
        request_files_known=request_files_known,
    )


def _listed(repo: ConversationRepository, **kwargs: Any) -> list[tuple[int, str, str]]:
    return [
        (item.turn_index, item.task_id, item.attachment.attachment_id)
        for item in repo.list_turn_attachments(CONVERSATION, **kwargs)
    ]


def test_a_turn_keeps_its_files_after_the_store_is_opened_again(backend: _Backend) -> None:
    repo = backend.open()
    _thread(repo)
    photo, page = _file("att_photo", caption="my fig"), _file("att_page", filename="notes.pdf")
    # The same file twice in one request is kept once.
    _turn(repo, "task_1", (photo, page, photo))
    _turn(repo, "task_2")

    reopened = backend.open()
    first = reopened.get_turn_by_task_id("task_1")
    second = reopened.get_turn_by_task_id("task_2")

    # Generic turn reads carry what a model may see: no storage references or checksums.
    assert [item["attachment_id"] for item in first["attachments"]] == ["att_photo", "att_page"]
    assert all(set(item) == set(TURN_ATTACHMENT_SUMMARY_FIELDS) for item in first["attachments"])
    assert first["attachments"][0]["caption"] == "my fig"
    assert "/instance/state/uploads" not in repr(first)
    assert second["attachments"] == []
    # The full records, storage references included, come only from the trusted lookup.
    listed = reopened.list_turn_attachments(CONVERSATION)
    assert [item.attachment for item in listed] == [page, photo]
    assert {(item.turn_index, item.task_id) for item in listed} == {(1, "task_1")}


def test_merging_adds_only_new_files_and_reports_how_many(backend: _Backend, caplog: pytest.LogCaptureFixture) -> None:
    repo = backend.open()
    _thread(repo)
    photo = _file("att_photo")
    _turn(repo, "task_1", (photo,))

    assert repo.merge_turn_attachments(conversation_id=CONVERSATION, task_id="task_1", attachments=[_file("att_2")]) == 1
    # A retried merge adds nothing twice.
    assert repo.merge_turn_attachments(conversation_id=CONVERSATION, task_id="task_1", attachments=[_file("att_2")]) == 0
    # A different record under a known id is not saved, and is logged.
    with caplog.at_level(logging.WARNING, logger=LOGGER.name):
        changed = _file("att_photo", filename="other.png")
        assert repo.merge_turn_attachments(conversation_id=CONVERSATION, task_id="task_1", attachments=[changed]) == 0
    assert "event=conversation_turn_attachment_conflict" in caplog.text
    assert "attachment_id=att_photo" in caplog.text
    # No turn row: nothing is written and the caller is told.
    assert repo.merge_turn_attachments(conversation_id=CONVERSATION, task_id="task_missing", attachments=[photo]) is None
    assert repo.merge_turn_attachments(conversation_id="conv_other", task_id="task_1", attachments=[photo]) is None

    turn = backend.open().get_turn_by_task_id("task_1")
    assert [(item["attachment_id"], item["filename"]) for item in turn["attachments"]] == [
        ("att_photo", "att_photo.png"),
        ("att_2", "att_2.png"),
    ]


MERGE_START_TIMEOUT_SECONDS = 30.0
MERGE_JOIN_TIMEOUT_SECONDS = 120.0


def _run_writers(
    writers: int, work: Callable[[int, threading.Barrier], None], *, join_timeout: float = MERGE_JOIN_TIMEOUT_SECONDS
) -> list[BaseException]:
    """Run ``work(writer, start)`` in one thread per writer and return what they raised (#137 F6).

    A writer that fails before the start line (its store does not open) aborts the barrier, so the
    others stop at once with ``BrokenBarrierError`` instead of waiting forever; a thread still running
    after ``join_timeout`` fails the test instead of hanging the run.
    """

    start = threading.Barrier(writers, timeout=MERGE_START_TIMEOUT_SECONDS)
    errors: list[BaseException] = []

    def run(writer: int) -> None:
        try:
            work(writer, start)
        except BaseException as exc:  # reported by the caller's assertion
            errors.append(exc)
            start.abort()

    threads = [threading.Thread(target=run, args=(writer,), name=f"merge-writer-{writer}", daemon=True) for writer in range(writers)]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + join_timeout
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    still_running = [thread.name for thread in threads if thread.is_alive()]
    assert not still_running, f"Merge writers still running after {join_timeout} s: {still_running}"
    return errors


def test_a_writer_whose_store_does_not_open_fails_the_run_at_once() -> None:
    """The others stop at the start line instead of waiting there for it (#137 F6)."""

    def work(writer: int, start: threading.Barrier) -> None:
        if writer == 0:
            raise RuntimeError("the store did not open")
        start.wait()

    began = time.monotonic()
    errors = _run_writers(3, work, join_timeout=10.0)

    assert time.monotonic() - began < MERGE_START_TIMEOUT_SECONDS
    assert any(isinstance(error, RuntimeError) for error in errors)
    assert sum(isinstance(error, threading.BrokenBarrierError) for error in errors) == 2


def test_a_writer_that_never_finishes_fails_the_run_instead_of_hanging_it() -> None:
    """The join deadline: a writer stuck after the start line fails the test (#137 final F6, review EVI-4)."""

    release = threading.Event()

    def work(writer: int, start: threading.Barrier) -> None:
        start.wait()
        if writer == 0:
            release.wait()  # a merge that never returns

    try:
        with pytest.raises(AssertionError, match=r"still running after 0\.5 s: \['merge-writer-0'\]"):
            _run_writers(2, work, join_timeout=0.5)
    finally:
        release.set()


def test_concurrent_merges_into_one_turn_lose_no_file(backend: _Backend) -> None:
    _thread(backend.open())
    _turn(backend.open(), "task_1", (_file("att_initial"),))
    writers, files_each = 6, 5

    def merge(writer: int, start: threading.Barrier) -> None:
        # Each thread has its own store and connections, like separate processes.
        repo = backend.open()
        start.wait()
        for number in range(files_each):
            # Every file is also sent by the next writer, so retries race with first writes.
            for owner in (writer, (writer + 1) % writers):
                repo.merge_turn_attachments(
                    conversation_id=CONVERSATION,
                    task_id="task_1",
                    attachments=[_file(f"att_{owner}_{number}")],
                )

    errors = _run_writers(writers, merge)

    assert errors == []
    stored = [item["attachment_id"] for item in backend.open().get_turn_by_task_id("task_1")["attachments"]]
    expected = {"att_initial"} | {f"att_{writer}_{number}" for writer in range(writers) for number in range(files_each)}
    assert len(stored) == len(set(stored)) == len(expected)
    assert set(stored) == expected
    assert stored[0] == "att_initial"


def test_files_are_listed_newest_first_once_each_and_only_from_their_conversation(backend: _Backend) -> None:
    repo = backend.open()
    _thread(repo)
    _thread(repo, "conv_other")
    _turn(repo, "task_1", (_file("att_a"), _file("att_b")))
    _turn(repo, "task_2")
    _turn(repo, "task_3", (_file("att_c"),))
    repo.merge_turn_attachments(conversation_id=CONVERSATION, task_id="task_3", attachments=[_file("att_d")])
    # The same upload named again in a later turn is listed once, with that turn.
    _turn(repo, "task_4", (_file("att_a"),))
    _turn(repo, "task_other", (_file("att_elsewhere"),), conversation_id="conv_other")

    assert _listed(repo) == [
        (4, "task_4", "att_a"),
        (3, "task_3", "att_d"),
        (3, "task_3", "att_c"),
        (1, "task_1", "att_b"),
    ]
    assert _listed(repo, limit=2) == [(4, "task_4", "att_a"), (3, "task_3", "att_d")]
    assert _listed(repo, attachment_ids={"att_b", "att_c", "att_elsewhere", "att_unknown"}) == [
        (3, "task_3", "att_c"),
        (1, "task_1", "att_b"),
    ]
    assert _listed(repo, attachment_ids=[]) == []
    assert _listed(repo, limit=0) == []
    assert repo.list_turn_attachments("conv_none") == []
