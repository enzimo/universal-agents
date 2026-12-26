"""Store, upgrade, and service tests for saved Ask conversation thread locking and transcript view summaries.

Covers:
- Previous-release schema upgrades for ``gateway_sessions.saved_knowledge_page`` and
  ``gateway_transcript_messages.knowledge_view_summary_json`` (A5);
- Display-only ``knowledge_view_summary`` persistence, redaction (never stores selection text),
  corrupt-JSON resilience, and projection onto ``WebTranscriptMessageV1`` (A5, issue #360);
- Transactional ``lock_saved_ask_session`` (refuses while a request runs, idempotent on retry,
  clears placement and active channel-session pointer) and locked-thread guards across store
  and ``WebsiteSessionApplication`` (A4);
- Fresh Ask thread creation after locking, archived saved Ask listing, and non-regression of
  ordinary Web Chat threads.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from assistant_gateway.application.ports import GatewayClock, GatewayIdGenerator, GatewayPrivateResourceAuthorizer
from assistant_gateway.application.request_context import GatewayRequestRoute
from assistant_gateway.application.runtime_application import gateway_session_view
from assistant_gateway.application.session_service import GatewaySessionService
from assistant_gateway.application.transcript_service import (
    GatewayTranscriptService,
    summarize_knowledge_view,
)
from assistant_gateway.application.website_application import (
    KNOWLEDGE_ASK_THREAD_PREFIX,
    WEB_CHAT_CHAT_ID,
    WebChatThreadAction,
    WebSavedAskSessionLockOutcome,
)
from assistant_gateway.application.website_services import (
    WebsiteSessionApplication,
    WebsiteTranscriptApplication,
)
from custom_messages.contracts.knowledge_view_v1 import (
    KnowledgeView,
    KnowledgeViewBlock,
    KnowledgeViewSelection,
)
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from storage.config import StorageSettings, resolve_storage_settings
from storage.gateway_state_repository import create_gateway_state_repository
from tests.test_gateway_question_store import _postgres_settings
from ua_kernel.gateway_domain.request_state import RUN_STATE_RUNNING
from ua_kernel.gateway_domain.sessions import (
    LockSavedAskSessionOutcome,
    ParallelSettingOutcome,
    SavedAskSessionLockedError,
    ThreadHiddenAs,
)
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_CHANNEL_WEBSITE,
    TRANSCRIPT_CHAT_WEB,
    TRANSCRIPT_ROLE_USER,
    TRANSCRIPT_SOURCE_CLIENT_REQUEST,
    TranscriptAppendRequest,
    TranscriptKnowledgeViewSummary,
)


class _SeqIdGenerator:
    def __init__(self) -> None:
        self._n = 0

    def _next(self, prefix: str) -> str:
        self._n += 1
        return f"{prefix}_{self._n}"

    def new_session_key(self) -> str:
        return self._next("sess")

    def new_conversation_id(self) -> str:
        return self._next("conv")

    def new_correlation_id(self) -> str:
        return self._next("corr")

    def new_transcript_message_id(self) -> str:
        return self._next("msg")


class _FixedClock:
    def now_utc(self) -> datetime:
        return datetime(2026, 12, 17, 21, 30, 0, tzinfo=timezone.utc)


class _OwnerOnlyAuthorizer:
    def can_access(
        self,
        *,
        actor_canonical_user_id: str | None,
        owner_canonical_user_id: str | None,
        resource_type: str,
        resource_id: str,
        action: str,
        team_id: str,
    ) -> bool:
        del resource_type, resource_id, action, team_id
        return bool(actor_canonical_user_id) and actor_canonical_user_id == owner_canonical_user_id


class _NoOpEventOutput:
    async def emit(self, event: Any) -> None:
        del event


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


def _build_services(repo: Any) -> tuple[WebsiteSessionApplication, WebsiteTranscriptApplication, GatewayTranscriptService]:
    ids: GatewayIdGenerator = _SeqIdGenerator()  # type: ignore[assignment]
    authorizer: GatewayPrivateResourceAuthorizer = _OwnerOnlyAuthorizer()  # type: ignore[assignment]
    clock: GatewayClock = _FixedClock()  # type: ignore[assignment]
    session_service = GatewaySessionService(
        repository=repo,
        id_generator=ids,
        authorizer=authorizer,
        team_id="team_alpha",
    )
    transcript_service = GatewayTranscriptService(
        repository=repo,
        unit_of_work_factory=repo,
        session_repository=repo,
        id_generator=ids,
    )
    web_sessions = WebsiteSessionApplication(
        sessions=session_service,
        session_repository=repo,
        delivery_repository=repo,
        request_context=None,  # type: ignore[arg-type]
        private_authorizer=authorizer,
        team_id="team_alpha",
        manager_agent_id="lead_1",
        awaiting_reply_session_keys=lambda: frozenset(),
        proactive_session_key="heartbeat_default",
        clock=clock,
    )
    web_transcripts = WebsiteTranscriptApplication(
        transcript=transcript_service,
        credential_actions=lambda _owner: (),
        session_repository=repo,
        private_authorizer=authorizer,
        team_id="team_alpha",
    )
    return web_sessions, web_transcripts, transcript_service


def test_previous_release_upgrade_adds_saved_knowledge_page_and_view_summary_columns(
    tmp_path: Path,
) -> None:
    """A5: opening the store upgrades pre-existing tables lacking both new columns without data loss."""

    db_path = tmp_path / "previous_release.db"
    with sqlite3.connect(db_path) as conn:
        # Tables matching the previous release (without saved_knowledge_page or knowledge_view_summary_json).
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
                updated_at TEXT NOT NULL,
                parallel_thread INTEGER NOT NULL DEFAULT 1,
                pinned INTEGER NOT NULL DEFAULT 0,
                hidden_as TEXT,
                hidden_until TEXT,
                hidden_at_sequence INTEGER,
                agent_trail_json TEXT
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE gateway_transcript_messages (
                schema_version INTEGER NOT NULL CHECK (schema_version = 1),
                message_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                conversation_id TEXT,
                owner_canonical_user_id TEXT NOT NULL,
                channel_name TEXT NOT NULL,
                chat_id TEXT NOT NULL,
                session_sequence INTEGER NOT NULL CHECK (session_sequence > 0),
                event_sequence INTEGER NOT NULL UNIQUE CHECK (event_sequence > 0),
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                content TEXT NOT NULL,
                message_type TEXT NOT NULL,
                message_level TEXT NOT NULL,
                correlation_id TEXT,
                source_kind TEXT NOT NULL,
                source_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL UNIQUE,
                attachment_references_json TEXT NOT NULL DEFAULT '[]',
                delivery_status TEXT NOT NULL,
                reply_to_message_id TEXT,
                created_at_utc TEXT NOT NULL,
                UNIQUE(session_key, session_sequence)
            )
            """
        )
        conn.execute(
            """
            INSERT INTO gateway_sessions (
                session_key, session_alias, conversation_id, manager_agent_id,
                channel_name, user_id, chat_id, owner_canonical_user_id,
                status, created_at, updated_at, parallel_thread
            ) VALUES (
                'legacy_ask', 'Ask · Knowledge · Alice', 'conv_legacy', 'lead_1',
                'website', 'alice', 'web-chat', 'alice',
                'active', '2026-10-01T10:00:00Z', '2026-10-01T10:00:00Z', 1
            )
            """
        )
        conn.execute(
            """
            INSERT INTO gateway_transcript_messages (
                schema_version, message_id, session_key, conversation_id,
                owner_canonical_user_id, channel_name, chat_id,
                session_sequence, event_sequence, role, content,
                message_type, message_level, correlation_id, source_kind,
                source_id, idempotency_key, attachment_references_json,
                delivery_status, reply_to_message_id, created_at_utc
            ) VALUES (
                1, 'msg_legacy_1', 'legacy_ask', 'conv_legacy',
                'alice', 'website', 'web-chat',
                1, 1, 'user', 'Earlier question before upgrade',
                'user_message', 'normal', NULL, 'client_request',
                'req_legacy_1', 'alice:legacy_ask:client_request:req_legacy_1', '[]',
                'accepted', NULL, '2026-10-01T10:01:00Z'
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE gateway_transcript_streams (
                stream_key TEXT PRIMARY KEY,
                stream_id TEXT NOT NULL UNIQUE,
                last_event_sequence INTEGER NOT NULL,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO gateway_transcript_streams (
                stream_key, stream_id, last_event_sequence, created_at_utc, updated_at_utc
            ) VALUES ('gateway', 'stream_legacy', 1, '2026-10-01T10:00:00Z', '2026-10-01T10:01:00Z')
            """
        )
        conn.execute(
            """
            CREATE TABLE gateway_transcript_session_sequences (
                session_key TEXT PRIMARY KEY,
                last_session_sequence INTEGER NOT NULL DEFAULT 0,
                updated_at_utc TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO gateway_transcript_session_sequences (
                session_key, last_session_sequence, updated_at_utc
            ) VALUES ('legacy_ask', 1, '2026-10-01T10:01:00Z')
            """
        )
        conn.execute(
            """
            CREATE TABLE gateway_scheduled_targets (
                scheduled_job_id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                conversation_id TEXT,
                owner_canonical_user_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO gateway_scheduled_targets (
                scheduled_job_id, session_key, conversation_id, owner_canonical_user_id,
                created_at, updated_at
            ) VALUES (
                'sched_legacy', 'legacy_ask', 'conv_legacy', 'alice',
                '2026-10-01T10:02:00Z', '2026-10-01T10:02:00Z'
            )
            """
        )
        conn.commit()

    repo = create_gateway_state_repository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}}),
        logger=logging.getLogger("test.upgrade"),
    )

    with sqlite3.connect(db_path) as conn:
        session_cols = {row[1] for row in conn.execute("PRAGMA table_info(gateway_sessions)")}
        msg_cols = {row[1] for row in conn.execute("PRAGMA table_info(gateway_transcript_messages)")}
        target_cols = {row[1] for row in conn.execute("PRAGMA table_info(gateway_scheduled_targets)")}
    assert "saved_knowledge_page" in session_cols
    assert "knowledge_view_summary_json" in msg_cols
    assert "origin_session_key" in target_cols
    legacy_target = repo.get_scheduled_target("sched_legacy")
    assert legacy_target is not None
    assert legacy_target.session_key == "legacy_ask"
    assert legacy_target.origin_session_key is None

    # Existing rows remain readable with None for both upgraded columns.
    legacy = repo.get_session("legacy_ask")
    assert legacy is not None
    assert legacy.saved_knowledge_page is None
    assert gateway_session_view(legacy).saved_knowledge_page is None

    messages = repo.list_transcript_messages(
        owner_canonical_user_id="alice",
        session_key="legacy_ask",
        before_session_sequence=None,
        limit=10,
    )
    assert len(messages) == 1
    assert messages[0].message_id == "msg_legacy_1"
    assert messages[0].knowledge_view_summary is None

    # New messages with view summaries and locking both work cleanly on the upgraded store.
    summary = TranscriptKnowledgeViewSummary(
        page="team/release-process",
        revision=5,
        title="Release Process",
        section_heading="Rollback",
        section_slug="rollback",
        section_pinned=True,
        block_count=2,
        selection_char_count=34,
    )
    appended = repo.append_transcript_message(
        TranscriptAppendRequest(
            message_id="msg_after_1",
            session_key="legacy_ask",
            conversation_id="conv_legacy",
            owner_canonical_user_id="alice",
            channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
            chat_id=TRANSCRIPT_CHAT_WEB,
            role=TRANSCRIPT_ROLE_USER,
            content="After upgrade question",
            message_type="user_message",
            message_level="normal",
            correlation_id="corr_1",
            source_kind=TRANSCRIPT_SOURCE_CLIENT_REQUEST,
            source_id="req_after_1",
            idempotency_key="alice:legacy_ask:client_request:req_after_1",
            knowledge_view_summary=summary,
        )
    )
    assert appended.knowledge_view_summary == summary

    locked = repo.lock_saved_ask_session(
        "legacy_ask",
        saved_knowledge_page="personal/ask-20261217-2100-legacy",
        expected_last_session_sequence=appended.session_sequence,
    )
    assert locked.outcome is LockSavedAskSessionOutcome.LOCKED
    assert locked.saved_knowledge_page == "personal/ask-20261217-2100-legacy"


def test_knowledge_view_summary_redacts_selection_text_and_survives_corrupt_json(
    settings: StorageSettings,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A5 / #360: summary omits selection text and block snippets, returns via transcript API, and tolerates bad JSON."""

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.kv"))
    web_sessions, web_transcripts, transcript_service = _build_services(repo)
    ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    session = repo.get_session(ask.session.session_key)
    assert session is not None

    secret_selection = "SENSITIVE_HIGHLIGHTED_PASSAGE_NEVER_STORED"
    block_snippet = "BLOCK_PREVIEW_SNIPPET_NEVER_STORED"
    view = KnowledgeView(
        page="team/release-process",
        revision=9,
        title="Release Process",
        section_heading="Rollback steps",
        section_slug="rollback-steps",
        section_pinned=True,
        blocks_in_view=[KnowledgeViewBlock(id="blk_1", label=block_snippet)],
        selection=KnowledgeViewSelection(
            text=secret_selection,
            block_id="blk_1",
            char_count=len(secret_selection),
        ),
    )
    summary = summarize_knowledge_view(view)
    assert summary == TranscriptKnowledgeViewSummary(
        page="team/release-process",
        revision=9,
        title="Release Process",
        section_heading="Rollback steps",
        section_slug="rollback-steps",
        section_pinned=True,
        block_count=1,
        selection_char_count=len(secret_selection),
    )
    assert summarize_knowledge_view(None) is None

    saved_msg = transcript_service.accept_user_message(
        session=session,
        route=GatewayRequestRoute(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id="alice",
            chat_id=WEB_CHAT_CHAT_ID,
            original_message_id="client_kv_1",
            canonical_user_id="alice",
        ),
        conversation_id=session.conversation_id,
        text="Can we skip step 2?",
        attachments=(),
        knowledge_view_summary=summary,
    )
    assert saved_msg is not None
    assert saved_msg.knowledge_view_summary == summary

    # Also test record_local_user_message + record_knowledge_view_summary (pending-question answer path):
    # view summary stays empty at acceptance and is persisted only once confirmed sent (C07/C25).
    local_result = web_transcripts.record_local_user_message(
        owner_canonical_user_id="alice",
        session_key=session.session_key,
        conversation_id=session.conversation_id,
        client_request_id="client_kv_2",
        user_text="Yes, step 2 specifically",
    )
    assert local_result is not None
    local_msg, created = local_result
    assert created is True
    assert local_msg.knowledge_view_summary is None
    updated_local = web_transcripts.record_knowledge_view_summary(
        owner_canonical_user_id="alice",
        session_key=session.session_key,
        message_id=local_msg.message_id,
        knowledge_view=view,
    )
    assert updated_local is not None
    local_msg = updated_local
    assert local_msg.knowledge_view_summary is not None
    assert local_msg.knowledge_view_summary.page == "team/release-process"
    assert local_msg.knowledge_view_summary.selection_char_count == len(secret_selection)

    # Confirm history & events routes expose the summary and NEVER leak selection text or block labels.
    history = web_transcripts.list_messages(
        owner_canonical_user_id="alice",
        session_key=session.session_key,
        before_cursor=None,
        limit=20,
    )
    assert history is not None
    dumped = history.model_dump_json()
    assert secret_selection not in dumped
    assert block_snippet not in dumped
    assert len(history.messages) == 2
    assert all(msg.knowledge_view_summary is not None for msg in history.messages)
    assert history.messages[0].knowledge_view_summary.title == "Release Process"  # type: ignore[union-attr]
    assert history.messages[0].knowledge_view_summary.section_heading == "Rollback steps"  # type: ignore[union-attr]

    events = web_transcripts.list_events(
        owner_canonical_user_id="alice",
        after_cursor=None,
        limit=20,
    )
    assert len(events.messages) == 2
    assert events.messages[0].knowledge_view_summary is not None

    # Corrupt JSON in storage must not break transcript reads (SQLite check).
    if settings.backend == "sqlite":
        with sqlite3.connect(settings.sqlite.path) as conn:
            raw_json = conn.execute(
                "SELECT knowledge_view_summary_json FROM gateway_transcript_messages WHERE message_id = ?",
                (saved_msg.message_id,),
            ).fetchone()[0]
            assert secret_selection not in raw_json
            assert block_snippet not in raw_json
            conn.execute(
                "UPDATE gateway_transcript_messages SET knowledge_view_summary_json = ? WHERE message_id = ?",
                ("{broken json", saved_msg.message_id),
            )
            conn.commit()
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            reloaded = web_transcripts.list_messages(
                owner_canonical_user_id="alice",
                session_key=session.session_key,
                before_cursor=None,
                limit=20,
            )
        assert reloaded is not None
        assert len(reloaded.messages) == 2
        by_id = {m.message_id: m for m in reloaded.messages}
        assert by_id[saved_msg.message_id].knowledge_view_summary is None
        assert by_id[local_msg.message_id].knowledge_view_summary is not None
        assert any("gateway_transcript_invalid_view_summary" in r.message for r in caplog.records)


def test_lock_saved_ask_session_guards_and_fresh_thread_lifecycle(
    settings: StorageSettings,
) -> None:
    """A4: lock refuses while running, locks atomically, blocks all mutations, and never reopens."""

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.lock"))
    web_sessions, web_transcripts, _ = _build_services(repo)

    # Create Alice's Ask thread and an ordinary thread beside it.
    ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    ask_key = ask.session.session_key
    ask_conv = ask.session.conversation_id
    assert ask_conv is not None

    ordinary = repo.create_session(
        session_key="ordinary_thread",
        session_alias="Weekly planning",
        conversation_id="conv_ordinary",
        manager_agent_id="lead_1",
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=WEB_CHAT_CHAT_ID,
        owner_canonical_user_id="alice",
    )

    # Pin the Ask thread and simulate a running request.
    assert repo.set_session_pinned(ask_key, pinned=True) is True
    repo.record_request(
        correlation_id="corr_run_1",
        session_key=ask_key,
        request_kind="interactive",
        request_text="Running question",
        conversation_id=ask_conv,
        followup_to_task_id=None,
        active_task_id="task_run_1",
        run_state=RUN_STATE_RUNNING,
    )

    # Refused while a request is running; thread remains active and unlocked.
    while_running = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2100-topic-a1b2c3",
        expected_last_session_sequence=0,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert while_running.outcome is WebSavedAskSessionLockOutcome.REQUEST_OPEN
    assert while_running.fresh_session is None
    still_active = repo.get_session(ask_key)
    assert still_active is not None
    assert still_active.status == "active"
    assert still_active.saved_knowledge_page is None

    # Another person cannot lock Alice's thread.
    wrong_owner = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2100-topic-a1b2c3",
        expected_last_session_sequence=0,
        owner_canonical_user_id="bob",
    )
    assert wrong_owner.outcome is WebSavedAskSessionLockOutcome.NOT_FOUND

    # Finish the request and lock.
    repo.finish_request("corr_run_1")
    repo.set_active_session_for_channel(
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=WEB_CHAT_CHAT_ID,
        session_key=ask_key,
    )
    locked = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2100-topic-a1b2c3",
        expected_last_session_sequence=0,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert locked.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert locked.saved_knowledge_page == "personal/ask-20261217-2100-topic-a1b2c3"
    assert locked.fresh_session is not None
    assert locked.fresh_session.session_key != ask_key
    assert locked.fresh_session.saved_knowledge_page is None
    assert (locked.fresh_session.session_alias or "").startswith(KNOWLEDGE_ASK_THREAD_PREFIX)

    # Active channel pointer no longer points at the locked thread (it points at the fresh Ask thread).
    active_channel_session = repo.get_active_session_for_channel(
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=WEB_CHAT_CHAT_ID,
    )
    assert active_channel_session is not None
    assert active_channel_session.session_key == locked.fresh_session.session_key

    # Idempotent retry preserves the original saved page link and reuses the SAME fresh Ask thread (C27).
    retried = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-different-slug",
        expected_last_session_sequence=0,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert retried.outcome is WebSavedAskSessionLockOutcome.ALREADY_LOCKED
    assert retried.saved_knowledge_page == "personal/ask-20261217-2100-topic-a1b2c3"
    assert retried.fresh_session is not None
    assert retried.fresh_session.session_key == locked.fresh_session.session_key

    # Store-level guards refuse rename, status change, placement, parallel, create, and chat upsert.
    with pytest.raises(SavedAskSessionLockedError):
        repo.set_session_alias(ask_key, "Renamed")
    with pytest.raises(SavedAskSessionLockedError):
        repo.set_session_status(ask_key, "active")
    with pytest.raises(SavedAskSessionLockedError):
        repo.set_session_status(ask_key, "archived")
    assert (
        repo.set_session_parallel(ask_key, conversation_id=ask_conv, parallel_thread=False)
        is ParallelSettingOutcome.NOT_FOUND
    )
    assert repo.set_session_pinned(ask_key, pinned=True) is False
    assert (
        repo.set_session_hidden(
            ask_key,
            hidden_as=ThreadHiddenAs.DISMISSED,
            hidden_until=None,
            seen_sequence=0,
        )
        is False
    )
    assert repo.clear_session_hidden(ask_key) is False
    with pytest.raises(SavedAskSessionLockedError):
        repo.upsert_session(
            session_key=ask_key,
            conversation_id=ask_conv,
            last_task_id="task_2",
            manager_agent_id="lead_1",
            status="active",
        )
    with pytest.raises(SavedAskSessionLockedError):
        repo.create_session(
            session_key=ask_key,
            conversation_id="conv_new",
            manager_agent_id="lead_1",
        )
    # Non-chat upsert preserves archived status and original alias.
    original_alias = ask.session.session_alias
    repo.upsert_session_without_switching_chat(
        session_key=ask_key,
        session_alias="Should not apply",
        conversation_id=ask_conv,
        last_task_id="task_late",
        manager_agent_id="lead_1",
        status="active",
    )
    reloaded_locked = repo.get_session(ask_key)
    assert reloaded_locked is not None
    assert reloaded_locked.status == "archived"
    assert reloaded_locked.session_alias == original_alias
    assert reloaded_locked.saved_knowledge_page == "personal/ask-20261217-2100-topic-a1b2c3"

    # Service-level guards refuse rename, archive, parallel, placement, and local message writes.
    with pytest.raises(SavedAskSessionLockedError):
        web_sessions.rename_web_chat_session(
            session_key=ask_key,
            session_alias="New name",
            owner_canonical_user_id="alice",
        )
    with pytest.raises(SavedAskSessionLockedError):
        web_sessions.archive_web_chat_session(
            session_key=ask_key,
            owner_canonical_user_id="alice",
        )
    with pytest.raises(SavedAskSessionLockedError):
        web_sessions.set_web_chat_session_parallel(
            session_key=ask_key,
            conversation_id=ask_conv,
            parallel_thread=False,
            owner_canonical_user_id="alice",
        )
    with pytest.raises(SavedAskSessionLockedError):
        web_sessions.set_web_chat_thread_placement(
            session_key=ask_key,
            action=WebChatThreadAction.PIN,
            owner_canonical_user_id="alice",
        )
    with pytest.raises(SavedAskSessionLockedError):
        web_transcripts.record_local_user_message(
            owner_canonical_user_id="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            client_request_id="client_blocked_1",
            user_text="Cannot post here",
        )
    with pytest.raises(SavedAskSessionLockedError):
        web_transcripts.record_local_exchange(
            owner_canonical_user_id="alice",
            session_key=ask_key,
            conversation_id=ask_conv,
            client_request_id="client_blocked_2",
            user_text="/help",
            response_text="Help",
            response_message_type="command_reply",
        )

    # Finding or creating an Ask thread never reopens the locked one and never duplicates the fresh thread (C27).
    assert not hasattr(web_sessions, "create_fresh_knowledge_ask_session")
    found_active = web_sessions.find_knowledge_ask_session(owner_canonical_user_id="alice")
    assert found_active is not None
    assert found_active.session_key == locked.fresh_session.session_key
    fresh = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    assert fresh.created is False
    assert fresh.reopened is False
    assert fresh.session.session_key == locked.fresh_session.session_key
    assert fresh.session.saved_knowledge_page is None
    assert (fresh.session.session_alias or "").startswith(KNOWLEDGE_ASK_THREAD_PREFIX)

    # A second find_or_create_knowledge_ask_session call returns the exact same thread (no duplicate Ask threads).
    second_call = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    assert second_call.created is False
    assert second_call.session.session_key == fresh.session.session_key

    # Archived saved Ask listing returns only Alice's locked Ask thread, never active or ordinary archived threads.
    assert repo.set_session_status(ordinary.session_key, "archived") is True
    archived_ask = repo.list_archived_saved_ask_threads(
        owner_canonical_user_id="alice",
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        chat_id=WEB_CHAT_CHAT_ID,
        limit=25,
    )
    assert [row.session_key for row in archived_ask] == [ask_key]
    assert archived_ask[0].saved_knowledge_page == "personal/ask-20261217-2100-topic-a1b2c3"
    assert (
        repo.list_archived_saved_ask_threads(
            owner_canonical_user_id="bob",
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            chat_id=WEB_CHAT_CHAT_ID,
            limit=25,
        )
        == []
    )

    # Ordinary Web Chat threads remain completely unaffected: unarchive and rename still work.
    assert repo.set_session_status(ordinary.session_key, "active") is True
    renamed = web_sessions.rename_web_chat_session(
        session_key=ordinary.session_key,
        session_alias="Updated planning",
        owner_canonical_user_id="alice",
    )
    assert renamed is not None
    assert renamed.session_alias == "Updated planning"


@pytest.mark.asyncio
async def test_lock_saved_ask_sequence_delivery_acceptance_and_schedule_migration(
    settings: StorageSettings,
) -> None:
    """C04 / C26: sequence check, pending-delivery check, transactional acceptance guard, and schedule migration."""

    from assistant_gateway.application.automated_submission import (
        GatewayAutomatedSubmissionApplication,
        GatewayAutomatedSubmissionSettings,
        GatewayAutonomousTaskRequest,
    )
    from assistant_gateway.application.delivery_presentation import (
        GatewayDeliveryPresentation,
    )
    from assistant_gateway.application.delivery_projection import (
        GatewayDeliveryProjection,
        GatewayDeliveryProjectionSettings,
    )
    from assistant_gateway.application.delivery_service import GatewayDeliveryService
    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.session_service import GatewaySessionService
    from assistant_gateway.application.transcript_service import TranscriptRequestRecord
    from custom_messages.contracts.envelope_v1 import MessageEnvelope, MessageHeader
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.c26"))
    web_sessions, _web_transcripts, transcript_service = _build_services(repo)
    ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    ask_key = ask.session.session_key
    ask_session = repo.get_session(ask_key)
    assert ask_session is not None
    route = GatewayRequestRoute(
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=WEB_CHAT_CHAT_ID,
        original_message_id="msg_1",
        canonical_user_id="alice",
    )
    first = transcript_service.accept_user_message(
        session=ask_session,
        route=route,
        conversation_id=ask_session.conversation_id,
        text="Question 1",
        attachments=(),
    )
    assert first is not None and first.session_sequence == 1

    # (1a) A second message arrives after saving through sequence 1 -> SEQUENCE_ADVANCED, thread stays unlocked.
    second = transcript_service.accept_user_message(
        session=ask_session,
        route=GatewayRequestRoute(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id="alice",
            chat_id=WEB_CHAT_CHAT_ID,
            original_message_id="msg_2",
            canonical_user_id="alice",
        ),
        conversation_id=ask_session.conversation_id,
        text="Question 2",
        attachments=(),
    )
    assert second is not None and second.session_sequence == 2
    stale = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2200-seq",
        expected_last_session_sequence=1,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert stale.outcome is WebSavedAskSessionLockOutcome.SEQUENCE_ADVANCED
    assert stale.latest_session_sequence == 2
    assert stale.fresh_session is None
    assert repo.get_session(ask_key).saved_knowledge_page is None  # type: ignore[union-attr]

    # (1b) A pending delivery blocks locking until delivered -> DELIVERY_PENDING, thread stays unlocked.
    delivery_id = repo.add_deferred_delivery(
        session_key=ask_key,
        origin_kind="scheduled",
        payload={"message": "Pending update"},
        rendered_text="Pending update",
        available_after="2026-12-17T22:05:00+00:00",
        correlation_id="corr_deliv_1",
        owner_canonical_user_id="alice",
    )
    while_pending = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2200-seq",
        expected_last_session_sequence=2,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert while_pending.outcome is WebSavedAskSessionLockOutcome.DELIVERY_PENDING
    assert while_pending.delivery_available_after == "2026-12-17T22:05:00+00:00"
    assert while_pending.fresh_session is None
    assert repo.get_session(ask_key).saved_knowledge_page is None  # type: ignore[union-attr]
    repo.mark_delivery_delivered(delivery_id)

    # (3) Schedule pointing at the Ask thread moves atomically to the fresh unlocked Ask thread on lock.
    repo.upsert_scheduled_target(
        scheduled_job_id="sched_ask_1",
        session_key=ask_key,
        conversation_id="conv_sched_ask_1",
        owner_canonical_user_id="alice",
    )
    locked = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2200-seq",
        expected_last_session_sequence=2,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert locked.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert locked.fresh_session is not None
    fresh_key = locked.fresh_session.session_key
    moved_target = repo.get_scheduled_target("sched_ask_1")
    assert moved_target is not None
    assert moved_target.session_key == fresh_key
    assert moved_target.conversation_id == "conv_sched_ask_1"

    # (2) Acceptance inside transcript_unit_of_work checks saved_knowledge_page and rolls back on locked thread.
    with pytest.raises(SavedAskSessionLockedError):
        transcript_service.accept_user_message_with_status(
            session=ask_session,
            route=GatewayRequestRoute(
                channel_name=DELIVERY_CHANNEL_WEBSITE,
                user_id="alice",
                chat_id=WEB_CHAT_CHAT_ID,
                original_message_id="msg_raced_3",
                canonical_user_id="alice",
            ),
            conversation_id=ask_session.conversation_id,
            text="Raced message after lock",
            attachments=(),
            request_record=TranscriptRequestRecord(
                correlation_id="corr_raced_3",
                request_kind="interactive",
                request_text="Raced message after lock",
                followup_to_task_id=None,
                active_task_id="task_raced_3",
                run_state=RUN_STATE_RUNNING,
                original_message_id="msg_raced_3",
            ),
        )
    # Neither the message nor the running request was persisted in the locked thread.
    msgs_after_race = repo.list_transcript_messages(
        owner_canonical_user_id="alice",
        session_key=ask_key,
        before_session_sequence=None,
        limit=20,
    )
    assert len(msgs_after_race) == 2
    assert repo.get_request("corr_raced_3") is None
    assert repo.get_running_request(session_key=ask_key, conversation_id=ask_session.conversation_id) is None

    # (4a) Autonomous/scheduled submission targeting the locked Ask session_key with a chat route redirects cleanly.
    dispatched: list[Any] = []

    class _FakeClock:
        def now_utc(self) -> datetime:
            return datetime(2026, 12, 17, 22, 0, tzinfo=timezone.utc)

        def monotonic(self) -> float:
            return 0.0

    class _FakeManager:
        manager_id = "lead_1"

    class _FakeReqContext:
        users_enabled = True

        def canonical_user_id(self, r: GatewayRequestRoute) -> str | None:
            return r.canonical_user_id

        async def ensure_signer_ready(self) -> None:
            return None

        def build_gateway_context(self, **kwargs: Any) -> Any:
            return type(
                "_Ctx",
                (),
                {
                    "delivery_ref": f"dref_{kwargs['session_key']}",
                    "task_context": type(
                        "_Tok",
                        (),
                        {
                            "person": "person_tok_alice",
                            "bound_to": type("_Bound", (), {"request_id": kwargs["context_id"]})(),
                        },
                    )(),
                },
            )()

    class _FakeP1:
        async def send_task_request(self, dispatch: Any) -> None:
            dispatched.append(dispatch)

    id_gen = _SeqIdGenerator()
    session_service = GatewaySessionService(
        repository=repo,
        id_generator=id_gen,  # type: ignore[arg-type]
        authorizer=_OwnerOnlyAuthorizer(),  # type: ignore[arg-type]
        team_id="team_alpha",
    )
    auto_app = GatewayAutomatedSubmissionApplication(
        settings=GatewayAutomatedSubmissionSettings(
            instance_name="gw_test",
            response_route="gw",
            default_timezone="UTC",
            default_session_key="web_chat:default",
            default_owner_canonical_user_id="alice",
        ),
        sessions=session_service,
        request_context=_FakeReqContext(),  # type: ignore[arg-type]
        requests=GatewayRequestService(repository=repo, unit_of_work_factory=repo),
        manager=_FakeManager(),  # type: ignore[arg-type]
        clock=_FakeClock(),
        id_generator=id_gen,
        refresh_delivery_preferences=lambda: None,
        protocol1_work=_FakeP1(),  # type: ignore[arg-type]
    )
    corr_id = await auto_app.submit_autonomous_task(
        GatewayAutonomousTaskRequest(
            instruction="Run scheduled check",
            session_key=ask_key,
            origin_kind="scheduled",
            route=GatewayRequestRoute(
                channel_name=DELIVERY_CHANNEL_WEBSITE,
                user_id="alice",
                chat_id=WEB_CHAT_CHAT_ID,
                canonical_user_id="alice",
            ),
        )
    )
    assert len(dispatched) == 1
    req_row = repo.get_request(corr_id)
    assert req_row is not None
    assert req_row.session_key == fresh_key
    assert dispatched[0].delivery_ref == f"dref_{fresh_key}"

    # (4b) Delivery projection whose delivery_ref still names the locked Ask thread redirects to fresh Ask thread.
    delivery_refs = DeliveryRefs(team="team_alpha", key=b"0" * 32)
    old_ref = delivery_refs.ref(ask_key)
    class _NoOpAttachments:
        def resolve(self, *_args: Any, **_kwargs: Any) -> tuple[Any, ...]:
            return ()

    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key="web_chat:default",
            default_owner_canonical_user_id="alice",
        ),
        sessions=repo,
        delivery=GatewayDeliveryService(repository=repo, unit_of_work_factory=repo),
        presentation=GatewayDeliveryPresentation(),
        attachments=_NoOpAttachments(),  # type: ignore[arg-type]
        delivery_refs=delivery_refs,
    )
    envelope = MessageEnvelope(
        msg_content=Task(
            task_type=MessageMetaType.RESPONSE,
            answers="Scheduled report ready",
        ),
        msg_header=MessageHeader(from_agent_id="lead_1", to_routing_path="gateway"),
        msg_meta=MessageMeta(
            correlation_id="corr_sched_reply_1",
            conversation_id="conv_sched_ref_1",
            gateway_context=GatewayContext(
                gateway_instance_name="gw_test",
                canonical_user_id="alice",
                delivery_ref=old_ref,
                delivery_mode="scheduled",
                scheduled_job_id="sched_from_ref",
            ),
        ),
    )
    projected = projection.project(
        envelope=envelope,
        rendered_text="Scheduled report ready",
        request_record=None,
    )
    assert projected.session_key == fresh_key
    recorded_target = repo.get_scheduled_target("sched_from_ref")
    assert recorded_target is not None
    assert recorded_target.session_key == fresh_key


def test_record_knowledge_view_summary_cannot_modify_other_thread_or_assistant_message(
    settings: StorageSettings,
) -> None:
    """C29: knowledge view summary update checks session_key and role='user' inside SQL BEFORE mutating."""

    from assistant_gateway.application.gateway_application import GatewayApplicationResponse

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.c29"))
    web_sessions, web_transcripts, _transcript_service = _build_services(repo)

    alice_ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice",
        display_name="Alice",
    ).session
    bob_ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="bob",
        display_name="Bob",
    ).session

    alice_msg_tuple = web_transcripts.record_local_user_message(
        owner_canonical_user_id="alice",
        session_key=alice_ask.session_key,
        conversation_id=alice_ask.conversation_id,
        client_request_id="cid-alice-c29",
        user_text="Alice question",
        attachments=(),
    )
    assert alice_msg_tuple is not None
    alice_msg, _ = alice_msg_tuple

    bob_msg_tuple = web_transcripts.record_local_user_message(
        owner_canonical_user_id="bob",
        session_key=bob_ask.session_key,
        conversation_id=bob_ask.conversation_id,
        client_request_id="cid-bob-c29",
        user_text="Bob question",
        attachments=(),
    )
    assert bob_msg_tuple is not None
    bob_reply = web_transcripts.record_local_response(
        owner_canonical_user_id="bob",
        session_key=bob_ask.session_key,
        client_request_id="cid-bob-c29",
        response=GatewayApplicationResponse(
            text="Bob reply",
            correlation_id="cid-bob-c29",
            conversation_id=bob_ask.conversation_id,
            message_type="response",
        ),
    )
    assert bob_reply is not None

    bob_view = KnowledgeView(
        page="team/x",
        revision=2,
        title="Bob View",
        section_heading=None,
        section_slug=None,
        section_pinned=False,
        blocks_in_view=[],
        selection=None,
    )

    # Bob passes his own session_key with Alice's message_id: refused AND Alice's row stays unchanged.
    cross_thread = web_transcripts.record_knowledge_view_summary(
        owner_canonical_user_id="bob",
        session_key=bob_ask.session_key,
        message_id=alice_msg.message_id,
        knowledge_view=bob_view,
    )
    assert cross_thread is None
    alice_stored = repo.get_transcript_message(alice_msg.message_id)
    assert alice_stored is not None
    assert alice_stored.knowledge_view_summary is None

    # Passing an assistant message_id in Bob's own thread is also refused (role = 'user' only).
    assistant_attempt = web_transcripts.record_knowledge_view_summary(
        owner_canonical_user_id="bob",
        session_key=bob_ask.session_key,
        message_id=bob_reply.message_id,
        knowledge_view=bob_view,
    )
    assert assistant_attempt is None
    bob_reply_stored = repo.get_transcript_message(bob_reply.message_id)
    assert bob_reply_stored is not None
    assert bob_reply_stored.knowledge_view_summary is None


def test_f1_scheduled_delivery_ref_survives_lock_reassignment_chaining_and_history_cleanup(
    settings: StorageSettings,
) -> None:
    """F1: schedules created in an Ask thread keep resolving via Protocol 1 after lock, chaining, and clean-up."""

    from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
    from assistant_gateway.application.delivery_projection import (
        GatewayDeliveryProjection,
        GatewayDeliveryProjectionSettings,
    )
    from assistant_gateway.application.delivery_service import GatewayDeliveryService
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.f1"))
    web_sessions, _web_transcripts, _transcript_service = _build_services(repo)

    s1 = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice",
        display_name="Alice",
    ).session
    assert s1.conversation_id is not None

    repo.upsert_scheduled_target(
        scheduled_job_id="sched-ask-1",
        session_key=s1.session_key,
        conversation_id=s1.conversation_id,
        owner_canonical_user_id="alice",
    )

    delivery_refs = DeliveryRefs(team="team_alpha", key=b"1" * 32)
    ref_s1 = delivery_refs.ref(s1.session_key)

    class _NoOpAttachments:
        def resolve(self, *_args: Any, **_kwargs: Any) -> tuple[Any, ...]:
            return ()

    projection = GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key="web_chat:default",
            default_owner_canonical_user_id="alice",
        ),
        sessions=repo,
        delivery=GatewayDeliveryService(repository=repo, unit_of_work_factory=repo),
        presentation=GatewayDeliveryPresentation(),
        attachments=_NoOpAttachments(),  # type: ignore[arg-type]
        delivery_refs=delivery_refs,
    )

    # Before lock: registered and resolves to S1 with scheduled_job_id.
    assert projection.is_registered_scheduled_target(delivery_ref=ref_s1) is True
    before = projection.resolve_protocol1_delivery(
        delivery_ref=ref_s1,
        task_id="task-before",
        conversation_id=s1.conversation_id,
        scheduled_job_id="sched-ask-1",
        person_id="alice",
        scheduled_targets_only=True,
    )
    assert before.session_key == s1.session_key
    assert before.scheduled_job_id == "sched-ask-1"

    # Lock S1 -> moves target to fresh S2 while preserving origin_session_key=S1.
    lock1 = web_sessions.lock_saved_ask_session(
        session_key=s1.session_key,
        saved_knowledge_page="personal/ask-20261218-1000-sched-111111",
        expected_last_session_sequence=0,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert lock1.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert lock1.fresh_session is not None
    s2_key = lock1.fresh_session.session_key
    moved = repo.get_scheduled_target("sched-ask-1")
    assert moved is not None
    assert moved.session_key == s2_key
    assert moved.origin_session_key == s1.session_key

    # (1) Worker path (scheduled_targets_only=True) resolves old ref_s1 to fresh S2 with job binding.
    assert projection.is_registered_scheduled_target(delivery_ref=ref_s1) is True
    worker_resolved = projection.resolve_protocol1_delivery(
        delivery_ref=ref_s1,
        task_id="task-worker-1",
        conversation_id=s1.conversation_id,
        scheduled_job_id="sched-ask-1",
        person_id="alice",
        scheduled_targets_only=True,
    )
    assert worker_resolved.session_key == s2_key
    assert worker_resolved.scheduled_job_id == "sched-ask-1"

    # Re-recording the scheduled target on delivery must NOT lose origin_session_key=S1.
    after_record = repo.get_scheduled_target("sched-ask-1")
    assert after_record is not None
    assert after_record.origin_session_key == s1.session_key

    # (2) TeamLead / fixed_reminder path (scheduled_targets_only=False) resolves to S2 with job binding.
    lead_resolved = projection.resolve_protocol1_delivery(
        delivery_ref=ref_s1,
        task_id="task-lead-1",
        conversation_id=s1.conversation_id,
        scheduled_job_id="sched-ask-1",
        person_id="alice",
        scheduled_targets_only=False,
    )
    assert lead_resolved.session_key == s2_key
    assert lead_resolved.scheduled_job_id == "sched-ask-1"

    # (2b) Fixed reminder without explicit scheduled_job_id resolves via conversation/target scan to S2.
    reminder_resolved = projection.resolve_protocol1_delivery(
        delivery_ref=ref_s1,
        task_id="task-reminder-1",
        conversation_id=s1.conversation_id,
        scheduled_job_id=None,
        person_id="alice",
        scheduled_targets_only=False,
    )
    assert reminder_resolved.session_key == s2_key
    assert reminder_resolved.scheduled_job_id == "sched-ask-1"

    # (3) Chained lock S2 -> S3 preserves original origin_session_key=S1.
    lock2 = web_sessions.lock_saved_ask_session(
        session_key=s2_key,
        saved_knowledge_page="personal/ask-20261218-1005-sched-222222",
        expected_last_session_sequence=0,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert lock2.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert lock2.fresh_session is not None
    s3_key = lock2.fresh_session.session_key
    chained = repo.get_scheduled_target("sched-ask-1")
    assert chained is not None
    assert chained.session_key == s3_key
    assert chained.origin_session_key == s1.session_key

    # (4) After history clean-up removes emptied locked S1 from gateway_sessions, worker + lead + reminder still resolve to S3!
    from ua_kernel.gateway_domain.history import ConversationCut, GatewayHistoryScope

    cleanup_res = repo.delete_history_records(
        GatewayHistoryScope(
            person_id="alice",
            selected_at="2099-01-01T00:00:00Z",
            conversations=(
                ConversationCut(
                    conversation_id=s1.conversation_id,
                    until="2099-01-01T00:00:00Z",
                    whole=True,
                ),
            ),
            older_than="2099-01-01T00:00:00Z",
        ),
        removable_thread=lambda _sess: True,
    )
    assert cleanup_res.sessions_removed >= 1
    assert repo.get_session(s1.session_key) is None

    assert projection.is_registered_scheduled_target(delivery_ref=ref_s1) is True
    worker_after_cleanup = projection.resolve_protocol1_delivery(
        delivery_ref=ref_s1,
        task_id="task-worker-after-cleanup",
        conversation_id=s1.conversation_id,
        scheduled_job_id="sched-ask-1",
        person_id="alice",
        scheduled_targets_only=True,
    )
    assert worker_after_cleanup.session_key == s3_key
    assert worker_after_cleanup.scheduled_job_id == "sched-ask-1"

    lead_after_cleanup = projection.resolve_protocol1_delivery(
        delivery_ref=ref_s1,
        task_id="task-lead-after-cleanup",
        conversation_id=s1.conversation_id,
        scheduled_job_id="sched-ask-1",
        person_id="alice",
        scheduled_targets_only=False,
    )
    assert lead_after_cleanup.session_key == s3_key
    assert lead_after_cleanup.scheduled_job_id == "sched-ask-1"

    peeked = projection.peek_session_for_delivery_ref(delivery_ref=ref_s1)
    assert peeked is not None
    assert peeked.session_key == s3_key


def test_f2_locked_thread_blocks_all_roles_and_redirects_replies_and_deliveries(
    settings: StorageSettings,
) -> None:
    """F2: locked Ask thread rejects every transcript role at storage and redirects late replies/deliveries to fresh thread."""

    from assistant_gateway.application.gateway_application import (
        GatewayApplicationResponse,
        GatewayDeliveryEvent,
    )
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from ua_kernel.gateway_domain.transcript import (
        TRANSCRIPT_ROLE_ASSISTANT,
        TRANSCRIPT_ROLE_SYSTEM,
        TRANSCRIPT_SOURCE_DELIVERY_EVENT,
        TRANSCRIPT_SOURCE_GATEWAY_COMMAND,
    )

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.f2"))
    web_sessions, web_transcripts, transcript_service = _build_services(repo)

    s1_view = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice",
        display_name="Alice",
    ).session
    s1 = repo.get_session(s1_view.session_key)
    assert s1 is not None

    # Append a user message (simulating interactive turn or awaiting slash command before reply).
    accepted_tuple = web_transcripts.record_local_user_message(
        owner_canonical_user_id="alice",
        session_key=s1.session_key,
        conversation_id=s1.conversation_id,
        client_request_id="cid-race-1",
        user_text="Question before concurrent lock",
        attachments=(),
    )
    assert accepted_tuple is not None
    accepted_msg, _ = accepted_tuple

    # Lock S1 concurrently (creates fresh S2).
    locked = web_sessions.lock_saved_ask_session(
        session_key=s1.session_key,
        saved_knowledge_page="personal/ask-20261218-1100-race-aaaaaa",
        expected_last_session_sequence=accepted_msg.session_sequence,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert locked.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert locked.fresh_session is not None
    s2_key = locked.fresh_session.session_key

    # (1) Direct repository append is refused for ALL roles (user, assistant, system).
    for idx, role in enumerate((TRANSCRIPT_ROLE_USER, TRANSCRIPT_ROLE_ASSISTANT, TRANSCRIPT_ROLE_SYSTEM)):
        with pytest.raises(SavedAskSessionLockedError):
            repo.append_transcript_message(
                TranscriptAppendRequest(
                    message_id=f"msg-direct-{idx}",
                    session_key=s1.session_key,
                    conversation_id=s1.conversation_id,
                    owner_canonical_user_id="alice",
                    channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
                    chat_id=TRANSCRIPT_CHAT_WEB,
                    role=role,
                    content=f"Late {role} message",
                    message_type="assistant_message" if role == TRANSCRIPT_ROLE_ASSISTANT else "system_notification",
                    message_level="normal",
                    correlation_id=None,
                    source_kind=TRANSCRIPT_SOURCE_DELIVERY_EVENT,
                    source_id=f"direct-{idx}",
                    idempotency_key=f"alice:{s1.session_key}:direct:{idx}",
                )
            )

    # (2) Reply-before-append race (DATA-1): append_gateway_response redirects reply to fresh S2; S1 untouched.
    route = GatewayRequestRoute(
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id="alice",
    )
    redirected_reply = transcript_service.append_gateway_response(
        session=s1,
        route=route,
        response=GatewayApplicationResponse(
            text="Final answer arrived right after lock",
            conversation_id=s1.conversation_id,
            correlation_id="corr-race-1",
            message_type="task",
        ),
        reply_to=accepted_msg,
    )
    assert redirected_reply is not None
    assert redirected_reply.session_key == s2_key
    assert redirected_reply.content == "Final answer arrived right after lock"

    # (3) Slash-command reply race (FO-2): record_local_response redirects command reply to fresh S3; S2 untouched.
    cmd_user_tuple = web_transcripts.record_local_user_message(
        owner_canonical_user_id="alice",
        session_key=s2_key,
        conversation_id=locked.fresh_session.conversation_id,
        client_request_id="cid-cmd-1",
        user_text="/status",
        attachments=(),
    )
    assert cmd_user_tuple is not None
    cmd_user_msg, _ = cmd_user_tuple
    # Lock S2 too (creating S3), then deliver the awaiting slash command reply originally targeting S2.
    lock2 = web_sessions.lock_saved_ask_session(
        session_key=s2_key,
        saved_knowledge_page="personal/ask-20261218-1101-cmd-bbbbbb",
        expected_last_session_sequence=cmd_user_msg.session_sequence,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert lock2.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert lock2.fresh_session is not None
    s3_key = lock2.fresh_session.session_key

    cmd_reply = web_transcripts.record_local_response(
        owner_canonical_user_id="alice",
        session_key=s2_key,
        client_request_id="cid-cmd-1",
        response=GatewayApplicationResponse(
            text="All systems operational",
            conversation_id=locked.fresh_session.conversation_id,
            correlation_id="cid-cmd-1",
            message_type="system_notification",
        ),
    )
    assert cmd_reply is not None
    assert cmd_reply.session_key == s3_key
    assert cmd_reply.content == "All systems operational"

    # (4) Concurrent proactive / fixed_reminder delivery event (FN-4) targeting locked S1 redirects to S3.
    event = GatewayDeliveryEvent(
        text="Proactive reminder arrived during lock",
        session_key=s1.session_key,
        channel_name=TRANSCRIPT_CHANNEL_WEBSITE,
        user_id="alice",
        chat_id=WEB_CHAT_CHAT_ID,
        thread_id=None,
        conversation_id=s1.conversation_id,
        scheduled_job_id=None,
        correlation_id="corr-notify-1",
        original_message_id=None,
        message_type="assistant_message",
        event_id="evt-notify-1",
    )
    delivered = transcript_service.append_delivery_event(event)
    assert delivered is not None
    assert delivered.session_key == s3_key
    assert event.session_key == s3_key

    # (5) System message targeting locked S1 redirects to S3.
    sys_msg = transcript_service.append_system_message(
        session=s1,
        owner_canonical_user_id="alice",
        conversation_id=s1.conversation_id,
        source_kind=TRANSCRIPT_SOURCE_GATEWAY_COMMAND,
        source_id="sys-late-1",
        content="Tool setup complete",
        message_type="system_notification",
    )
    assert sys_msg.session_key == s3_key

    # Verify locked S1 still has ONLY its original 1 message (never mutated!).
    s1_messages = repo.list_transcript_messages(
        owner_canonical_user_id="alice",
        session_key=s1.session_key,
        before_session_sequence=None,
        limit=20,
    )
    assert [m.message_id for m in s1_messages] == [accepted_msg.message_id]


def test_f22_awaiting_reply_session_keys_marks_ask_session_busy(
    settings: StorageSettings,
) -> None:
    """F22: in-memory awaiting_reply_session_keys marks an Ask session busy (request_open)."""

    from typing import cast
    from assistant_gateway.application.ports import GatewayPrivateResourceAuthorizer
    from assistant_gateway.application.website_services import WebsiteSessionApplication

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.f22"))
    web_sessions_base, _, _ = _build_services(repo)
    ask = web_sessions_base.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice",
        display_name="Alice",
    ).session

    awaiting: set[str] = {ask.session_key}
    id_gen = _SeqIdGenerator()
    session_service = GatewaySessionService(
        repository=repo,
        id_generator=id_gen,  # type: ignore[arg-type]
        authorizer=_OwnerOnlyAuthorizer(),  # type: ignore[arg-type]
        team_id="team_alpha",
    )
    web_sessions = WebsiteSessionApplication(
        sessions=session_service,
        session_repository=repo,
        delivery_repository=repo,
        request_context=object(),  # type: ignore[arg-type]
        private_authorizer=cast(GatewayPrivateResourceAuthorizer, _OwnerOnlyAuthorizer()),
        manager_agent_id="lead_1",
        team_id="team_alpha",
        awaiting_reply_session_keys=lambda: frozenset(awaiting),
        proactive_session_key=None,
        clock=_FixedClock(),
    )

    busy_target = web_sessions.get_ask_session_for_save(
        owner_canonical_user_id="alice",
        session_key=ask.session_key,
    )
    assert busy_target.status == "ok"
    assert busy_target.busy_reason == "request_open"

    awaiting.clear()
    idle_target = web_sessions.get_ask_session_for_save(
        owner_canonical_user_id="alice",
        session_key=ask.session_key,
    )
    assert idle_target.status == "ok"
    assert idle_target.busy_reason is None


@pytest.mark.asyncio
async def test_f23_interactive_submission_refuses_locked_saved_ask_session(
    settings: StorageSettings,
) -> None:
    """F23: GatewayInteractiveSubmission directly refuses submissions targeting a locked saved Ask session."""

    from assistant_gateway.application.interactive_submission import (
        GatewayInteractiveSubmissionRequest,
        GatewayInteractiveSubmissionService,
        GatewayInteractiveSubmissionSettings,
    )
    from assistant_gateway.application.request_context import GatewayRequestRoute

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.f23"))
    web_sessions, _, transcript_service = _build_services(repo)
    ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice",
        display_name="Alice",
    ).session
    lock = web_sessions.lock_saved_ask_session(
        session_key=ask.session_key,
        saved_knowledge_page="personal/ask-20261218-1200-locked-cccccc",
        expected_last_session_sequence=0,
        owner_canonical_user_id="alice",
        display_name="Alice",
    )
    assert lock.outcome is WebSavedAskSessionLockOutcome.LOCKED

    id_gen = _SeqIdGenerator()
    session_service = GatewaySessionService(
        repository=repo,
        id_generator=id_gen,  # type: ignore[arg-type]
        authorizer=_OwnerOnlyAuthorizer(),  # type: ignore[arg-type]
        team_id="team_alpha",
    )

    class _FakeReqContext:
        users_enabled = True

        def admit_interactive_route(self, *_args: Any, **_kwargs: Any) -> Any:
            return type("_Adm", (), {"allowed": True, "message": ""})()

        def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
            return route.canonical_user_id

    submission = GatewayInteractiveSubmissionService(
        settings=GatewayInteractiveSubmissionSettings(
            response_route="gw",
            default_session_key="web_chat:default",
            default_owner_canonical_user_id="alice",
        ),
        sessions=session_service,
        session_repository=repo,
        request_context=_FakeReqContext(),  # type: ignore[arg-type]
        requests=object(),  # type: ignore[arg-type]
        manager=type("_Mgr", (), {"manager_id": "lead_1"})(),  # type: ignore[arg-type]
        responses=object(),  # type: ignore[arg-type]
        guidance=object(),  # type: ignore[arg-type]
        progress=object(),  # type: ignore[arg-type]
        local_responses=object(),  # type: ignore[arg-type]
        id_generator=id_gen,  # type: ignore[arg-type]
        refresh_delivery_preferences=lambda: None,
        transcript=transcript_service,
        personal_setup=object(),  # type: ignore[arg-type]
    )

    with pytest.raises(SavedAskSessionLockedError) as exc_info:
        await submission.submit(
            GatewayInteractiveSubmissionRequest(
                text="Should be refused",
                session_key=ask.session_key,
                route=GatewayRequestRoute(
                    channel_name=DELIVERY_CHANNEL_WEBSITE,
                    user_id="alice",
                    chat_id=WEB_CHAT_CHAT_ID,
                    canonical_user_id="alice",
                ),
            )
        )
    assert exc_info.value.saved_knowledge_page == "personal/ask-20261218-1200-locked-cccccc"


def test_c45_redirect_fallback_uses_id_generator_and_display_name_alias(
    settings: StorageSettings,
) -> None:
    """C45: redirect fallback allocates session keys via ids.new_session_key() and display-name aliases, not raw person ids."""

    from assistant_gateway.application.saved_ask_redirect import (
        knowledge_ask_thread_code,
        resolve_unlocked_saved_ask_redirect,
    )

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.c45"))
    id_gen = _SeqIdGenerator()
    locked = repo.create_session(
        session_key="sess_locked_alice",
        conversation_id="conv_locked_alice",
        manager_agent_id="lead_1",
        session_alias="Ask · Knowledge · Alice",
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id="usr_alice_canonical_999",
        chat_id=WEB_CHAT_CHAT_ID,
        status="active",
        owner_canonical_user_id="usr_alice_canonical_999",
    )
    lock_outcome = repo.lock_saved_ask_session(
        locked.session_key,
        saved_knowledge_page="personal/ask-20261218-1310-c45-123456",
        expected_last_session_sequence=0,
    )
    assert lock_outcome.outcome is LockSavedAskSessionOutcome.LOCKED
    locked_refreshed = repo.get_session(locked.session_key)
    assert locked_refreshed is not None

    # No other unlocked session exists -> redirect allocates a fresh unlocked Ask thread.
    created = resolve_unlocked_saved_ask_redirect(
        repo,
        locked_refreshed,
        ids=id_gen,  # type: ignore[arg-type]
        resolve_display_name=lambda pid: "Alice" if pid == "usr_alice_canonical_999" else None,
        create_if_missing=True,
    )
    assert created is not None
    assert created.session_key == "sess_1"
    assert created.conversation_id == "conv_2"
    assert created.session_alias == (
        f"Ask · Knowledge · Alice · {knowledge_ask_thread_code('usr_alice_canonical_999', attempt=1)}"
    )
    assert "usr_alice_canonical_999" not in (created.session_alias or "")

    # Even without resolve_display_name, fallback derives "Alice" from locked.session_alias rather than raw owner id.
    lock2 = repo.lock_saved_ask_session(
        created.session_key,
        saved_knowledge_page="personal/ask-20261218-1311-c45-654321",
        expected_last_session_sequence=0,
    )
    assert lock2.outcome is LockSavedAskSessionOutcome.LOCKED
    created_refreshed = repo.get_session(created.session_key)
    assert created_refreshed is not None
    created2 = resolve_unlocked_saved_ask_redirect(
        repo,
        created_refreshed,
        ids=id_gen,  # type: ignore[arg-type]
        create_if_missing=True,
    )
    assert created2 is not None
    assert created2.session_key == "sess_3"
    assert created2.conversation_id == "conv_4"
    assert created2.session_alias == (
        f"Ask · Knowledge · Alice · {knowledge_ask_thread_code('usr_alice_canonical_999', attempt=2)}"
    )
    assert "usr_alice_canonical_999" not in (created2.session_alias or "")


def test_atomic_reply_completion_serializes_with_lock_saved_ask_session_and_agent_trail(
    settings: StorageSettings,
) -> None:
    """#373 + C02: atomic reply+finish serializes cleanly with lock_saved_ask_session and record_request_agent."""

    import threading
    from assistant_gateway.application.gateway_application import GatewayApplicationResponse
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from assistant_gateway.application.request_service import GatewayRequestService
    from assistant_gateway.application.transcript_service import TranscriptRequestRecord

    repo = create_gateway_state_repository(settings, logger=logging.getLogger("test.373_c02"))
    web_sessions, _, transcript_service = _build_services(repo)
    requests_svc = GatewayRequestService(repository=repo, unit_of_work_factory=repo)

    # 1. ISS-9: Deterministic forced ordering calling lock_saved_ask_session while
    # append_gateway_response is inside finalize_request (after transition_with_session_lineage
    # ran, before transcript_unit_of_work commits). With an atomic transaction,
    # lock_saved_ask_session blocks until commit and deterministically sees SEQUENCE_ADVANCED
    # (never LOCKED). If finish-before-reply were split into separate transactions,
    # lock_saved_ask_session would immediately see run_state='finished' with the stale
    # sequence and deterministically return LOCKED.
    import time

    owner_atomic = "alice_atomic_forced"
    ask_atomic = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id=owner_atomic,
        display_name="Alice",
    ).session
    route_atomic = GatewayRequestRoute(
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id=owner_atomic,
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id=owner_atomic,
        original_message_id="cid-atomic-forced",
    )
    corr_atomic = "corr_atomic_forced"
    task_atomic = "task_atomic_forced"
    accepted_atomic = transcript_service.accept_user_message(
        session=ask_atomic,
        route=route_atomic,
        conversation_id=ask_atomic.conversation_id,
        text="Question forced",
        attachments=(),
        request_record=TranscriptRequestRecord(
            correlation_id=corr_atomic,
            request_kind="interactive",
            request_text="Question forced",
            followup_to_task_id=None,
            active_task_id=task_atomic,
            run_state=RUN_STATE_RUNNING,
            original_message_id="cid-atomic-forced",
        ),
    )
    assert accepted_atomic is not None

    after_transition = threading.Event()
    forced_errors: list[BaseException] = []
    forced_lock_outcomes: list[LockSavedAskSessionOutcome] = []

    def _finalize_atomic_with_forced_lock_race() -> None:
        requests_svc.transition_with_session_lineage(
            correlation_id=corr_atomic,
            status="completed",
            session_key=ask_atomic.session_key,
            conversation_id=ask_atomic.conversation_id,
            last_task_id=task_atomic,
            manager_agent_id="lead_1",
            finished_task_id=task_atomic,
        )
        # Signal Thread 2 while still inside the uncommitted transaction, then pause so
        # Thread 2 enters lock_saved_ask_session before commit.
        after_transition.set()
        time.sleep(0.3)

    def _run_atomic_reply() -> None:
        try:
            transcript_service.append_gateway_response(
                session=ask_atomic,
                route=route_atomic,
                response=GatewayApplicationResponse(
                    text="Answer forced",
                    conversation_id=ask_atomic.conversation_id,
                    correlation_id=corr_atomic,
                    message_type="task",
                ),
                reply_to=accepted_atomic,
                finalize_request=_finalize_atomic_with_forced_lock_race,
                lock_request_correlation_id=corr_atomic,
            )
        except BaseException as exc:
            forced_errors.append(exc)

    def _run_forced_lock() -> None:
        try:
            assert after_transition.wait(timeout=5.0)
            res = repo.lock_saved_ask_session(
                ask_atomic.session_key,
                saved_knowledge_page="personal/ask-20261225-0000-forced",
                expected_last_session_sequence=accepted_atomic.session_sequence,
            )
            forced_lock_outcomes.append(res.outcome)
        except BaseException as exc:
            forced_errors.append(exc)

    tf1 = threading.Thread(target=_run_atomic_reply)
    tf2 = threading.Thread(target=_run_forced_lock)
    tf1.start()
    tf2.start()
    tf1.join(timeout=10.0)
    tf2.join(timeout=10.0)
    assert not forced_errors, forced_errors
    assert forced_lock_outcomes == [LockSavedAskSessionOutcome.SEQUENCE_ADVANCED], (
        f"Expected SEQUENCE_ADVANCED from atomic commit, got {forced_lock_outcomes}"
    )
    msgs_atomic = repo.list_transcript_messages(
        owner_canonical_user_id=owner_atomic,
        session_key=ask_atomic.session_key,
        before_session_sequence=None,
        limit=20,
    )
    assert [m.content for m in msgs_atomic] == ["Question forced", "Answer forced"]

    # 1b. Concurrent barrier races between append_gateway_response and lock_saved_ask_session
    # (covering both REQUEST_OPEN before reply acquires the lock and SEQUENCE_ADVANCED after).
    for iteration in range(3):
        ask = web_sessions.find_or_create_knowledge_ask_session(
            owner_canonical_user_id=f"alice_race_{iteration}",
            display_name="Alice",
        ).session
        owner = f"alice_race_{iteration}"
        route = GatewayRequestRoute(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=owner,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=owner,
            original_message_id=f"cid-race-{iteration}",
        )
        corr_id = f"corr_atomic_race_{iteration}"
        task_id = f"task_atomic_race_{iteration}"
        accepted = transcript_service.accept_user_message(
            session=ask,
            route=route,
            conversation_id=ask.conversation_id,
            text=f"Question {iteration}",
            attachments=(),
            request_record=TranscriptRequestRecord(
                correlation_id=corr_id,
                request_kind="interactive",
                request_text=f"Question {iteration}",
                followup_to_task_id=None,
                active_task_id=task_id,
                run_state=RUN_STATE_RUNNING,
                original_message_id=f"cid-race-{iteration}",
            ),
        )
        assert accepted is not None

        barrier = threading.Barrier(2)
        errors: list[BaseException] = []
        lock_outcomes: list[LockSavedAskSessionOutcome] = []

        def _finish_reply() -> None:
            try:
                barrier.wait(timeout=5.0)
                transcript_service.append_gateway_response(
                    session=ask,
                    route=route,
                    response=GatewayApplicationResponse(
                        text=f"Answer {iteration}",
                        conversation_id=ask.conversation_id,
                        correlation_id=corr_id,
                        message_type="task",
                    ),
                    reply_to=accepted,
                    finalize_request=lambda: requests_svc.transition_with_session_lineage(
                        correlation_id=corr_id,
                        status="completed",
                        session_key=ask.session_key,
                        conversation_id=ask.conversation_id,
                        last_task_id=task_id,
                        manager_agent_id="lead_1",
                        finished_task_id=task_id,
                    ),
                    lock_request_correlation_id=corr_id,
                )
            except BaseException as exc:
                errors.append(exc)

        def _lock_stale_seq() -> None:
            try:
                barrier.wait(timeout=5.0)
                res = repo.lock_saved_ask_session(
                    ask.session_key,
                    saved_knowledge_page=f"personal/ask-20261225-000{iteration}-race{iteration}",
                    expected_last_session_sequence=accepted.session_sequence,
                )
                lock_outcomes.append(res.outcome)
            except BaseException as exc:
                errors.append(exc)

        t1 = threading.Thread(target=_finish_reply)
        t2 = threading.Thread(target=_lock_stale_seq)
        t1.start()
        t2.start()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)
        assert not errors, errors
        assert lock_outcomes in (
            [LockSavedAskSessionOutcome.REQUEST_OPEN],
            [LockSavedAskSessionOutcome.SEQUENCE_ADVANCED],
        ), f"Unexpected lock outcome: {lock_outcomes}"
        msgs = repo.list_transcript_messages(
            owner_canonical_user_id=owner,
            session_key=ask.session_key,
            before_session_sequence=None,
            limit=20,
        )
        assert [m.content for m in msgs] == [f"Question {iteration}", f"Answer {iteration}"]

    # 2. C02 + C15: Deterministic forced interleaving between atomic reply+finish
    # and record_request_agent for the SAME request. Pausing after append_transcript_message
    # (which holds gateway_sessions) and before transition_with_session_lineage (which
    # updates gateway_requests) reliably triggers DeadlockDetected on PostgreSQL if
    # lock_request_for_update is removed, and succeeds cleanly when it is held.

    owner = "alice_trail_forced"
    ask = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id=owner,
        display_name="Alice",
    ).session
    route = GatewayRequestRoute(
        channel_name=DELIVERY_CHANNEL_WEBSITE,
        user_id=owner,
        chat_id=WEB_CHAT_CHAT_ID,
        canonical_user_id=owner,
        original_message_id="cid-trail-forced",
    )
    corr_id = "corr_trail_race_forced"
    task_id = "task_trail_race_forced"
    accepted = transcript_service.accept_user_message(
        session=ask,
        route=route,
        conversation_id=ask.conversation_id,
        text="Trail question forced",
        attachments=(),
        request_record=TranscriptRequestRecord(
            correlation_id=corr_id,
            request_kind="interactive",
            request_text="Trail question forced",
            followup_to_task_id=None,
            active_task_id=task_id,
            run_state=RUN_STATE_RUNNING,
            original_message_id="cid-trail-forced",
        ),
    )
    assert accepted is not None

    after_append = threading.Event()
    errors_trail: list[BaseException] = []
    recorded_sessions: list[str | None] = []

    def _finalize_with_pause() -> None:
        after_append.set()
        time.sleep(0.5)
        requests_svc.transition_with_session_lineage(
            correlation_id=corr_id,
            status="completed",
            session_key=ask.session_key,
            conversation_id=ask.conversation_id,
            last_task_id=task_id,
            manager_agent_id="lead_1",
            finished_task_id=task_id,
        )

    def _finish_reply_trail() -> None:
        try:
            transcript_service.append_gateway_response(
                session=ask,
                route=route,
                response=GatewayApplicationResponse(
                    text="Trail answer forced",
                    conversation_id=ask.conversation_id,
                    correlation_id=corr_id,
                    message_type="task",
                ),
                reply_to=accepted,
                finalize_request=_finalize_with_pause,
                lock_request_correlation_id=corr_id,
            )
        except BaseException as exc:
            errors_trail.append(exc)

    def _record_trail() -> None:
        try:
            assert after_append.wait(timeout=5.0)
            recorded_sessions.append(
                repo.record_request_agent(
                    active_task_id=task_id,
                    agent_type="ResearchAgent",
                    lead=False,
                )
            )
        except BaseException as exc:
            errors_trail.append(exc)

    t1 = threading.Thread(target=_finish_reply_trail)
    t2 = threading.Thread(target=_record_trail)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)
    assert not errors_trail, errors_trail
    req_after = repo.get_request(corr_id)
    assert req_after is not None and req_after.run_state == "finished"
    assert recorded_sessions == [ask.session_key]
