"""The store saves a thread's Run concurrently setting only while no request is open.

``set_session_parallel`` is one conditional update, and the Web Chat thread
list reads the setting and the open-request lock in the same query; both run
here on SQLite and, with ``LIVE_TEST_POSTGRES_DSN``, on real PostgreSQL.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest

from assistant_gateway.domain.request_state import RUN_STATE_RUNNING
from assistant_gateway.domain.sessions import ParallelSettingOutcome
from storage.config import StorageSettings, resolve_storage_settings
from storage.gateway_state_repository import create_gateway_state_repository
from tests.test_gateway_question_store import _postgres_settings

SESSION = "session_alpha"
CONVERSATION = "conv_alpha"


@pytest.fixture(
    params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])]
)
def settings(request, tmp_path: Path) -> Iterator[StorageSettings]:
    if request.param == "postgres":
        with _postgres_settings() as postgres:
            yield postgres
        return
    yield resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "gateway_state.db")}}
    )


def _repository(settings: StorageSettings):
    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test"))
    repo.create_session(
        session_key=SESSION,
        conversation_id=CONVERSATION,
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        owner_canonical_user_id="alice",
    )
    return repo


def _open_request(repo, correlation_id: str, conversation_id: str) -> None:
    repo.record_request(
        correlation_id=correlation_id,
        session_key=SESSION,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=conversation_id,
        followup_to_task_id=None,
        active_task_id=f"task_{correlation_id}",
        run_state=RUN_STATE_RUNNING,
    )


def _listed(repo):
    (thread,) = repo.list_web_chat_threads(
        owner_canonical_user_id="alice", channel_name="website", chat_id="web-chat", limit=10
    )
    return thread


def _set(repo, value: bool, *, conversation_id: str = CONVERSATION) -> ParallelSettingOutcome:
    return repo.set_session_parallel(SESSION, conversation_id=conversation_id, parallel_thread=value)


def test_the_setting_changes_only_while_no_request_is_open_in_the_conversation(settings) -> None:
    repo = _repository(settings)
    assert repo.get_session(SESSION).parallel_thread is True, "new sessions default to Run concurrently on"
    before = repo.get_session(SESSION).updated_at
    assert _set(repo, False) is ParallelSettingOutcome.SAVED
    listed = _listed(repo)
    assert (listed.parallel_thread, listed.has_open_request) == (False, False)
    assert repo.get_session(SESSION).updated_at == before, "a setting change is not activity"

    _open_request(repo, "corr_older", "conv_older")
    assert _set(repo, True) is ParallelSettingOutcome.SAVED, "another conversation's request does not lock it"

    _open_request(repo, "corr_open", CONVERSATION)
    assert _set(repo, False) is ParallelSettingOutcome.REQUEST_OPEN
    listed = _listed(repo)
    assert (listed.parallel_thread, listed.has_open_request) == (True, True)

    repo.finish_request("corr_open")
    assert _set(repo, False) is ParallelSettingOutcome.SAVED
    assert repo.get_session(SESSION).parallel_thread is False


def test_stale_missing_and_archived_threads_are_refused_and_new_ones_start_on(settings) -> None:
    repo = _repository(settings)
    assert repo.get_session(SESSION).parallel_thread is True
    assert _set(repo, False, conversation_id="conv_shown_earlier") is ParallelSettingOutcome.CONVERSATION_CHANGED
    assert repo.set_session_parallel(
        "no_such_session", conversation_id=CONVERSATION, parallel_thread=False
    ) is ParallelSettingOutcome.NOT_FOUND
    assert _set(repo, False) is ParallelSettingOutcome.SAVED
    assert repo.get_session(SESSION).parallel_thread is False

    repo.create_session(
        session_key=SESSION, conversation_id="conv_again", manager_agent_id="manager_1",
        channel_name="website", user_id="alice", chat_id="web-chat", owner_canonical_user_id="alice",
    )
    assert repo.get_session(SESSION).parallel_thread is True, "a re-created session starts with it on"

    repo.set_session_status(SESSION, "archived")
    assert _set(repo, False, conversation_id="conv_again") is ParallelSettingOutcome.NOT_FOUND


def test_upsert_session_preserves_concurrent_set_session_parallel_write(settings, monkeypatch) -> None:
    """C05: upsert_session(parallel_thread=None) must never overwrite a concurrent switch change."""

    repo = _repository(settings)
    assert repo.get_session(SESSION).parallel_thread is True

    real_get = repo.get_session
    raced = False

    def _racy_get(session_key: str):
        nonlocal raced
        record = real_get(session_key)
        if session_key == SESSION and not raced:
            raced = True
            # Commit a switch change AFTER _upsert_session read existing=True, BEFORE its SQL write.
            assert repo.set_session_parallel(
                SESSION, conversation_id=CONVERSATION, parallel_thread=False
            ) is ParallelSettingOutcome.SAVED
        return record

    monkeypatch.setattr(repo, "get_session", _racy_get)
    repo.upsert_session(
        session_key=SESSION,
        conversation_id=CONVERSATION,
        last_task_id="task_after_race",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        owner_canonical_user_id="alice",
        parallel_thread=None,
    )
    assert raced is True
    after = real_get(SESSION)
    assert after is not None
    assert after.last_task_id == "task_after_race"
    assert after.parallel_thread is False, "concurrent switch change to False must survive upsert"


def test_existing_persisted_false_rows_and_pre_010_upgrade_rows_stay_false(tmp_path: Path) -> None:
    """C10: in-place upgrade from 0.9 preserves existing rows as False while new sessions default to True."""

    import sqlite3

    db_path = tmp_path / "upgrade_09.db"
    # Seed a pre-0.10 gateway_sessions table lacking parallel_thread (matching 0.9-sqlite.sql).
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE gateway_sessions (
                session_key TEXT PRIMARY KEY,
                session_alias TEXT UNIQUE,
                conversation_id TEXT,
                last_task_id TEXT,
                manager_agent_id TEXT,
                channel_name TEXT,
                user_id TEXT,
                chat_id TEXT,
                thread_id TEXT,
                owner_canonical_user_id TEXT,
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO gateway_sessions (
                session_key, conversation_id, manager_agent_id, channel_name, user_id, chat_id,
                owner_canonical_user_id, status, created_at, updated_at
            ) VALUES (
                'legacy_session', 'conv_legacy', 'manager_1', 'website', 'alice', 'web-chat',
                'alice', 'active', '2026-09-01T00:00:00Z', '2026-09-01T00:00:00Z'
            )
            """
        )
        conn.commit()

    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test"))
    assert repo.get_session("legacy_session").parallel_thread is False

    # Updating the legacy session without an explicit parallel_thread keeps it False.
    repo.upsert_session(
        session_key="legacy_session",
        conversation_id="conv_legacy",
        last_task_id="task_legacy_1",
        manager_agent_id="manager_1",
        owner_canonical_user_id="alice",
    )
    assert repo.get_session("legacy_session").parallel_thread is False

    # Brand-new sessions created after upgrade default to True via both create_session and upsert_session.
    fresh = repo.create_session(
        session_key="fresh_session",
        conversation_id="conv_fresh",
        manager_agent_id="manager_1",
        channel_name="website",
        user_id="alice",
        chat_id="web-chat",
        owner_canonical_user_id="alice",
    )
    assert fresh.parallel_thread is True
    repo.upsert_session(
        session_key="upserted_new_session",
        conversation_id="conv_upserted",
        last_task_id=None,
        manager_agent_id="manager_1",
        owner_canonical_user_id="alice",
    )
    assert repo.get_session("upserted_new_session").parallel_thread is True

    # Re-opening the repository keeps an explicit False row intact too.
    assert repo.set_session_parallel(
        "fresh_session", conversation_id="conv_fresh", parallel_thread=False
    ) is ParallelSettingOutcome.SAVED
    reopened = create_gateway_state_repository(settings, logger=logging.getLogger("test"))
    assert reopened.get_session("fresh_session").parallel_thread is False
    assert reopened.get_session("upserted_new_session").parallel_thread is True
