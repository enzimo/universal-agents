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
        conn.commit()

    repo = create_gateway_state_repository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}}),
        logger=logging.getLogger("test.upgrade"),
    )

    with sqlite3.connect(db_path) as conn:
        session_cols = {row[1] for row in conn.execute("PRAGMA table_info(gateway_sessions)")}
        msg_cols = {row[1] for row in conn.execute("PRAGMA table_info(gateway_transcript_messages)")}
    assert "saved_knowledge_page" in session_cols
    assert "knowledge_view_summary_json" in msg_cols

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
        "legacy_ask", saved_knowledge_page="personal/ask-20261217-2100-legacy"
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

    # Also test record_local_user_message (pending-question answer path).
    local_result = web_transcripts.record_local_user_message(
        owner_canonical_user_id="alice",
        session_key=session.session_key,
        conversation_id=session.conversation_id,
        client_request_id="client_kv_2",
        user_text="Yes, step 2 specifically",
        knowledge_view=view,
    )
    assert local_result is not None
    local_msg, created = local_result
    assert created is True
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
        owner_canonical_user_id="alice",
    )
    assert while_running.outcome is WebSavedAskSessionLockOutcome.REQUEST_OPEN
    still_active = repo.get_session(ask_key)
    assert still_active is not None
    assert still_active.status == "active"
    assert still_active.saved_knowledge_page is None

    # Another person cannot lock Alice's thread.
    wrong_owner = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-20261217-2100-topic-a1b2c3",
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
        owner_canonical_user_id="alice",
    )
    assert locked.outcome is WebSavedAskSessionLockOutcome.LOCKED
    assert locked.saved_knowledge_page == "personal/ask-20261217-2100-topic-a1b2c3"

    # Active channel pointer cleared so channel lookup never routes back to locked thread.
    assert (
        repo.get_active_session_for_channel(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id="alice",
            chat_id=WEB_CHAT_CHAT_ID,
        )
        is None
    )

    # Idempotent retry preserves the original saved page link.
    retried = web_sessions.lock_saved_ask_session(
        session_key=ask_key,
        saved_knowledge_page="personal/ask-different-slug",
        owner_canonical_user_id="alice",
    )
    assert retried.outcome is WebSavedAskSessionLockOutcome.ALREADY_LOCKED
    assert retried.saved_knowledge_page == "personal/ask-20261217-2100-topic-a1b2c3"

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

    # Finding or creating an Ask thread never reopens the locked one; it creates a fresh Ask thread.
    assert web_sessions.find_knowledge_ask_session(owner_canonical_user_id="alice") is None
    fresh = web_sessions.find_or_create_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    assert fresh.created is True
    assert fresh.reopened is False
    assert fresh.session.session_key != ask_key
    assert fresh.session.saved_knowledge_page is None
    assert (fresh.session.session_alias or "").startswith(KNOWLEDGE_ASK_THREAD_PREFIX)

    # create_fresh_knowledge_ask_session allocates another distinct Ask thread without touching the active one.
    second_fresh = web_sessions.create_fresh_knowledge_ask_session(
        owner_canonical_user_id="alice", display_name="Alice"
    )
    assert second_fresh.session_key not in {ask_key, fresh.session.session_key}
    assert (second_fresh.session_alias or "").startswith(KNOWLEDGE_ASK_THREAD_PREFIX)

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
