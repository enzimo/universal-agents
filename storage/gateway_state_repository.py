"""Backend-neutral repository boundary for gateway session and delivery state."""

from __future__ import annotations

from storage.read_only import repositories_are_read_only

from storage.sql_dialect import POSTGRES, SqlDialect, is_integrity_error

import json
import logging
import sqlite3
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar, Token
from dataclasses import asdict
from typing import Any, Callable, Iterator, Optional, Protocol, Sequence, cast

from ua_kernel.gateway_domain.delivery import (
    AttachmentRecord,
    DeliveryRecord,
    ScheduledTargetRecord,
)
from ua_kernel.gateway_domain.agent_trail import (
    TRAIL_REQUESTS_READ,
    AgentTrailUnreadable,
    TrailAgent,
    decode_request_agents,
    encode_request_agents,
    encode_thread_trail,
    thread_trail,
    trail_agent,
    with_agent,
)
from ua_kernel.gateway_domain.history import ConversationCut, GatewayHistoryDeleted, GatewayHistoryScope
from ua_kernel.gateway_domain.identity import (
    GatewayPersonRecordsDeleted,
    GatewayTeamPersonRecord,
    GatewayUserAppearanceRecord,
    GatewayUserChannelBindingRecord,
    GatewayUserLinkCodeRecord,
    GatewayUserRecord,
    GatewayUserSignInRevocation,
    GatewayUserTeamMembershipRecord,
    GatewayUserWebInviteRecord,
    GatewayUserWebTokenRecord,
    PendingDepartureRefsRecord,
    TeamRoleHolderRequired,
)
from ua_kernel.gateway_domain.request_state import (
    RUN_STATE_FINISHED,
    RUN_STATE_RUNNING,
    TOOL_SETUP_STATUS_WAITING,
    CredentialCollectionRecord,
    CredentialCollectionWaiterRecord,
    HeldGuidanceRecord,
    PendingQueryAdded,
    PendingQueryRecord,
    PendingQueryStatus,
    RequestRecord,
    TOOL_SETUP_RESULT_UNSENT,
    ThreadRequestRunning,
    ToolSetupRecord,
)
from ua_kernel.gateway_domain.sessions import (
    LockSavedAskSessionOutcome,
    LockSavedAskSessionResult,
    ParallelSettingOutcome,
    SavedAskSessionLockedError,
    SessionAliasAlreadyExistsError,
    SessionBusyStatus,
    SessionConversationListRecord,
    SessionConversationRecord,
    SessionListRecord,
    WebChatThreadRecord,
    SessionRecord,
    SNOOZE_SILENT_MESSAGE_TYPES,
    SNOOZE_SILENT_SOURCE_KINDS,
    SessionSearchRecord,
    ThreadHiddenAs,
    ThreadPlacementRecord,
)
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_ROLE_USER,
    TRANSCRIPT_SCHEMA_VERSION,
    TRANSCRIPT_SOURCE_ACCESS_REVIEW,
    GatewayTranscriptMessage,
    TranscriptAppendRequest,
    TranscriptAttachmentReference,
    TranscriptKnowledgeViewSummary,
    TranscriptStreamState,
)
from ua_kernel.gateway_domain.repositories import (
    CredentialCollectionRepository,
    DeliveryRepository,
    DeliveryUnitOfWork,
    IdentityRepository,
    IdentityUnitOfWork,
    RequestRepository,
    RequestUnitOfWork,
    SessionRepository,
    ToolSetupRepository,
    TranscriptRepository,
    TranscriptUnitOfWork,
)
from id_generation import new_id

from .config import StorageSettings
from .postgres_connection import (
    PostgresConnection,
    ensure_storage_parent_dir,
)
from .repository_base import (
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from .row_codecs import json_dumps_compact, json_dumps_sorted, utc_now_iso
from .schema_setup import begin_schema_setup
from .table_columns import ensure_column

# Web Chat agent-trail persistence invariants:
# 1. Request membership: every request admitted as a thread's request carries a
#    non-null ``run_state`` (running, then finished), and nothing else does.
#    ``GatewayRequestService.record`` rewrites ``request_kind`` and ``created_at``
#    on the request's row for answers, setup pages, and credential forms, so
#    matching by ``active_task_id`` and ``run_state IS NOT NULL`` keeps all
#    person requests included regardless of kind, including late agent records
#    arriving after the request finished. ``first_agent_at`` is written once
#    when the first agent is recorded and never overwritten.
# 2. Lock ordering and deadlock freedom: SQLite callers hold ``BEGIN IMMEDIATE``;
#    on PostgreSQL, ``record_request_agent``, history cleanup, and atomic
#    terminal reply completion (``append_gateway_response`` with
#    ``finalize_request`` via ``lock_request_for_update``) take locks in
#    ``gateway_requests -> gateway_sessions`` order, so they cannot deadlock
#    with each other (a request deleted first by cleanup is simply not found).
#    Two other multi-table paths are session-first (locking ``gateway_sessions``
#    before touching ``gateway_requests``) and still cannot deadlock with the
#    request-first writers:
#    - ``lock_saved_ask_session`` locks ``gateway_sessions FOR UPDATE`` and only
#      executes a non-locking ``NOT EXISTS (SELECT ... FROM gateway_requests)``
#      read, so it never waits on ``gateway_requests`` row locks.
#    - ``accept_user_message`` locks ``gateway_sessions`` during transcript
#      append and then ``INSERT``s a new ``gateway_requests`` row; it never
#      locks an existing request row. The non-blocking guarantee against
#      ``accept_user_message`` is specific to ``lock_request_for_update`` using
#      ``SELECT ... FOR UPDATE`` (``HEAP_XMAX_LOCK_ONLY`` on PostgreSQL, which
#      locks the existing tuple without creating a new index tuple or mutating
#      ``run_state`` until after ``gateway_sessions`` is held) and
#      ``record_request_agent`` (which never changes ``run_state``), so neither
#      can conflict with ``accept_user_message``'s insert on the
#      ``run_state = 'running'`` partial unique index before holding
#      ``gateway_sessions``.
# 3. Rebuild cost: ``rebuild_thread_trail`` reads every recorded request of the
#    thread via the session index, running only when a new agent type is added
#    or after cleanup, never on thread-list page reads.


def _trail_row_lock(dialect: SqlDialect) -> str:
    # SQLite has no row locks; the caller's BEGIN IMMEDIATE already serializes writers.
    return " FOR UPDATE" if dialect is POSTGRES else ""


def _decode_trail_agents(
    raw: str | None,
    correlation_id: str,
    logger: logging.Logger,
) -> tuple[TrailAgent, ...] | None:
    try:
        return decode_request_agents(raw)
    except AgentTrailUnreadable as error:
        logger.warning(
            "A request's recorded agents are unreadable; the thread's trail leaves them out. "
            "event=gateway_request_agents_unreadable correlation_id=%s error=%s",
            correlation_id,
            error,
        )
        return None


def _trail_request_row(conn: Any, dialect: SqlDialect, active_task_id: str, *, lock: bool) -> Any:
    """The person's request whose task is ``active_task_id``, or None."""

    bind = dialect.bind
    return conn.execute(
        f"""
        SELECT correlation_id, session_key, agent_types_json FROM gateway_requests
        WHERE active_task_id = {bind} AND run_state IS NOT NULL
        LIMIT 1{_trail_row_lock(dialect) if lock else ""}
        """,
        (active_task_id,),
    ).fetchone()


def would_record(conn: Any, dialect: SqlDialect, *, active_task_id: str, agent: TrailAgent) -> bool:
    """Whether recording ``agent`` could change anything, read without locks; ``record_request_agent`` decides."""

    row = _trail_request_row(conn, dialect, active_task_id, lock=False)
    if row is None:
        return False
    try:
        return with_agent(decode_request_agents(row["agent_types_json"]), agent) is not None
    except AgentTrailUnreadable:
        return True  # the locked path logs it


def record_request_agent(
    conn: Any,
    dialect: SqlDialect,
    *,
    active_task_id: str,
    agent: TrailAgent,
    logger: logging.Logger,
    now: str,
) -> str | None:
    """Add ``agent`` to the person's request whose task is ``active_task_id``; return its session key when added.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL locks the ``gateway_requests`` row with ``FOR UPDATE`` first,
    then locks the ``gateway_sessions`` row with ``FOR UPDATE`` inside
    ``rebuild_thread_trail``, matching history cleanup's lock order with no
    extra advisory lock.
    """

    bind = dialect.bind
    row = _trail_request_row(conn, dialect, active_task_id, lock=True)
    if row is None:
        return None
    agents = _decode_trail_agents(row["agent_types_json"], str(row["correlation_id"]), logger)
    added = with_agent(agents, agent) if agents is not None else None
    if added is None:
        return None
    conn.execute(
        f"""
        UPDATE gateway_requests SET agent_types_json = {bind}, first_agent_at = COALESCE(first_agent_at, {bind})
        WHERE correlation_id = {bind}
        """,
        (encode_request_agents(added), now, row["correlation_id"]),
    )
    session_key = str(row["session_key"])
    rebuild_thread_trail(conn, dialect, session_key, logger=logger)
    return session_key


def rebuild_thread_trail(conn: Any, dialect: SqlDialect, session_key: str, *, logger: logging.Logger) -> None:
    """Recompute one thread's stored trail from its recorded requests inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL locks the ``gateway_sessions`` row with ``FOR UPDATE`` before
    reading its requests, acquiring no extra advisory lock.
    """

    bind = dialect.bind
    session = conn.execute(
        f"SELECT session_key FROM gateway_sessions WHERE session_key = {bind}{_trail_row_lock(dialect)}",
        (session_key,),
    ).fetchone()
    if session is None:
        return
    rows = conn.execute(
        f"""
        SELECT correlation_id, agent_types_json FROM gateway_requests
        WHERE session_key = {bind} AND run_state IS NOT NULL AND agent_types_json IS NOT NULL
        ORDER BY first_agent_at, correlation_id
        """,
        (session_key,),
    ).fetchall()
    # An unreadable list still counts as the person's turn; its agents are left out (logged).
    recorded = [_decode_trail_agents(row["agent_types_json"], str(row["correlation_id"]), logger) or () for row in rows]
    trail = thread_trail(list(reversed(recorded[-TRAIL_REQUESTS_READ:])), recorded)
    conn.execute(
        f"UPDATE gateway_sessions SET agent_trail_json = {bind} WHERE session_key = {bind}",
        (encode_thread_trail(trail) if trail.entries else None, session_key),
    )


GATEWAY_OWNER_TABLES: tuple[str, ...] = (
    "gateway_sessions",
    "gateway_session_conversations",
    "gateway_requests",
    "gateway_deliveries",
    "gateway_attachments",
    "gateway_questions",
    "gateway_scheduled_targets",
)

# Literal per-table SQL templates so static single-writer checks inspect every
# target directly while keeping dispatch concise.
_GATEWAY_OWNER_UPDATE_SQL_BY_TABLE: dict[str, str] = {
    "gateway_sessions": (
        "UPDATE gateway_sessions SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
    "gateway_session_conversations": (
        "UPDATE gateway_session_conversations SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
    "gateway_requests": (
        "UPDATE gateway_requests SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
    "gateway_deliveries": (
        "UPDATE gateway_deliveries SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
    "gateway_attachments": (
        "UPDATE gateway_attachments SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
    "gateway_questions": (
        "UPDATE gateway_questions SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
    "gateway_scheduled_targets": (
        "UPDATE gateway_scheduled_targets SET owner_canonical_user_id = {bind} WHERE owner_canonical_user_id IS NULL"
    ),
}


def assign_unowned_gateway_rows_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    table: str,
    owner_canonical_user_id: str,
) -> int:
    """Assign rows with a NULL ``owner_canonical_user_id`` in one gateway-owned table inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here
    and acquire no extra advisory lock.
    """

    template = _GATEWAY_OWNER_UPDATE_SQL_BY_TABLE.get(table)
    if template is None:
        raise ValueError(f"Unsupported gateway owner migration table: {table!r}")
    cursor = conn.execute(template.format(bind=dialect.bind), (owner_canonical_user_id,))
    return max(0, int(cursor.rowcount))


# The columns of a SessionRecord. Readers name them instead of SELECT *, so
# list-only columns such as the thread placement never reach SessionRecord.
_SESSION_COLUMNS = (
    "session_key, session_alias, conversation_id, last_task_id, manager_agent_id, "
    "channel_name, user_id, chat_id, thread_id, status, created_at, updated_at, "
    "owner_canonical_user_id, parallel_thread, saved_knowledge_page"
)

def _ordinary_message_sql(alias: str, bind: str) -> str:
    """The SQL condition for an ordinary transcript row: what the thread list counts as a turn.

    Not a system row (cards, command replies, status lines), not a slash
    command the person typed, and with text or an attachment. The thread
    list's latest message, the hover preview's turn count and (with an
    extra ``role = 'user'``) the thread's naming message share it, so one
    rule decides what a turn is; the page applies the same rule
    (``chat_thread_list.mjs`` ``isOrdinaryMessage``). Its three binds are
    ``_ORDINARY_MESSAGE_PARAMS``: the characters trimmed (the page's, not
    only spaces as plain LTRIM would) and the command prefix (bound because
    PostgreSQL drivers read a literal percent sign as a placeholder).
    """

    return f"""{alias}.role <> 'system'
              AND NOT ({alias}.role = 'user' AND LTRIM({alias}.content, {bind}) LIKE {bind})
              AND (LTRIM({alias}.content, {bind}) <> '' OR {alias}.attachment_references_json <> '[]')"""


# What _ordinary_message_sql trims, as the page does: space, tab, newline, return.
_MESSAGE_WHITESPACE = " \t\n\r"
# The bound values of one _ordinary_message_sql condition, in order.
_ORDINARY_MESSAGE_PARAMS = (_MESSAGE_WHITESPACE, "/%", _MESSAGE_WHITESPACE)

def _team_posted_after_hiding_sql(bind: str) -> str:
    """Whether the team posted in session ``s`` after its ``hidden_at_sequence``.

    One rule for the thread list and for clearing a Woke mark: a row that is
    not the person's own and not one of the gateway's answers to them
    (``SNOOZE_SILENT_SOURCE_KINDS``, ``SNOOZE_SILENT_MESSAGE_TYPES``). Its
    binds are ``_TEAM_POSTED_PARAMS``. The scan reads the thread's rows after
    the baseline through the ``(session_key, session_sequence)`` key.
    """

    sources = ", ".join([bind] * len(SNOOZE_SILENT_SOURCE_KINDS))
    types = ", ".join([bind] * len(SNOOZE_SILENT_MESSAGE_TYPES))
    return f"""EXISTS (
                    SELECT 1 FROM gateway_transcript_messages tp
                    WHERE tp.session_key = s.session_key
                      AND tp.session_sequence > COALESCE(s.hidden_at_sequence, 0)
                      AND tp.role <> 'user'
                      AND tp.source_kind NOT IN ({sources})
                      AND tp.message_type NOT IN ({types})
                )"""


_TEAM_POSTED_PARAMS = (*SNOOZE_SILENT_SOURCE_KINDS, *SNOOZE_SILENT_MESSAGE_TYPES)

# How much of a thread's latest message the thread list reads: transcript
# content can be a megabyte, and the page shows one shortened line of it.
LAST_MESSAGE_SQL_CHARACTERS = 400


# Ids per IN (...) list when deleting a person's history (delete_history_records).
_HISTORY_BATCH = 400


def _history_batches(values: Sequence[str]) -> list[list[str]]:
    items = list(values)
    return [items[start : start + _HISTORY_BATCH] for start in range(0, len(items), _HISTORY_BATCH)]


def _holder_required(
    held_role: str, groups: tuple[tuple[str, ...], ...]
) -> TeamRoleHolderRequired:
    """The refusal for a membership change the last-holder guard stopped: the first group the person holds."""

    held = str(held_role).strip().lower()
    return TeamRoleHolderRequired(next((group for group in groups if held in group), (held,)))


def _json_dumps(value: Optional[dict[str, Any]]) -> str:
    return json_dumps_sorted(value or {})


def _parse_pending_delivery_refs(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    try:
        parsed = json.loads(str(value))
    except (TypeError, ValueError):
        return ()
    if not isinstance(parsed, list):
        return ()
    return tuple(sorted({str(item) for item in parsed if isinstance(item, str) and item}))


def _transcript_attachment_json(
    references: tuple[TranscriptAttachmentReference, ...],
) -> str:
    return json_dumps_compact([asdict(reference) for reference in references])


def _transcript_knowledge_view_summary_json(
    summary: Optional[TranscriptKnowledgeViewSummary],
) -> Optional[str]:
    if summary is None:
        return None
    payload: dict[str, Any] = {
        "page": str(summary.page),
        "revision": int(summary.revision),
        "title": str(summary.title),
        "section_pinned": bool(summary.section_pinned),
        "block_count": max(0, int(summary.block_count)),
        "selection_char_count": max(0, int(summary.selection_char_count)),
    }
    if summary.section_heading:
        payload["section_heading"] = str(summary.section_heading)
    if summary.section_slug:
        payload["section_slug"] = str(summary.section_slug)
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _optional_nonempty_str(value: Any) -> Optional[str]:
    return value if isinstance(value, str) and value else None


def _non_negative_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, value)


def _parse_transcript_knowledge_view_summary(
    raw: Any,
    *,
    message_id: str = "",
) -> Optional[TranscriptKnowledgeViewSummary]:
    if not raw:
        return None
    try:
        parsed = json.loads(str(raw))
    except (TypeError, ValueError):
        logging.getLogger(__name__).warning(
            "Ignoring unreadable knowledge_view_summary_json on transcript message. "
            "event=gateway_transcript_invalid_view_summary message_id=%s",
            message_id or "-",
        )
        return None
    if not isinstance(parsed, dict):
        return None
    page = str(parsed.get("page") or "").strip()
    title = str(parsed.get("title") or "").strip()
    revision = parsed.get("revision")
    if not page or not title or isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
        return None
    return TranscriptKnowledgeViewSummary(
        page=page,
        revision=revision,
        title=title,
        section_heading=_optional_nonempty_str(parsed.get("section_heading")),
        section_slug=_optional_nonempty_str(parsed.get("section_slug")),
        section_pinned=bool(parsed.get("section_pinned", False)),
        block_count=_non_negative_int(parsed.get("block_count", 0)),
        selection_char_count=_non_negative_int(parsed.get("selection_char_count", 0)),
    )


def _transcript_message_from_row(row: Any) -> GatewayTranscriptMessage:
    raw_references = json.loads(str(row["attachment_references_json"] or "[]"))
    references = tuple(
        TranscriptAttachmentReference(**dict(reference)) for reference in raw_references
    )
    message_id = str(row["message_id"])
    return GatewayTranscriptMessage(
        schema_version=int(row["schema_version"]),
        message_id=message_id,
        session_key=str(row["session_key"]),
        conversation_id=row["conversation_id"],
        owner_canonical_user_id=str(row["owner_canonical_user_id"]),
        channel_name=str(row["channel_name"]),
        chat_id=str(row["chat_id"]),
        session_sequence=int(row["session_sequence"]),
        event_sequence=int(row["event_sequence"]),
        role=str(row["role"]),
        content=str(row["content"]),
        message_type=str(row["message_type"]),
        message_level=str(row["message_level"]),
        correlation_id=row["correlation_id"],
        source_kind=str(row["source_kind"]),
        source_id=str(row["source_id"]),
        idempotency_key=str(row["idempotency_key"]),
        attachment_references=references,
        delivery_status=str(row["delivery_status"]),
        reply_to_message_id=row["reply_to_message_id"],
        created_at_utc=str(row["created_at_utc"]),
        knowledge_view_summary=_parse_transcript_knowledge_view_summary(
            row["knowledge_view_summary_json"],
            message_id=message_id,
        ),
    )


_TRANSCRIPT_MESSAGE_COLUMN_NAMES = (
    "schema_version",
    "message_id",
    "session_key",
    "conversation_id",
    "owner_canonical_user_id",
    "channel_name",
    "chat_id",
    "session_sequence",
    "event_sequence",
    "role",
    "content",
    "message_type",
    "message_level",
    "correlation_id",
    "source_kind",
    "source_id",
    "idempotency_key",
    "attachment_references_json",
    "delivery_status",
    "reply_to_message_id",
    "created_at_utc",
    "knowledge_view_summary_json",
)
_TRANSCRIPT_MESSAGE_COLUMNS = ", ".join(_TRANSCRIPT_MESSAGE_COLUMN_NAMES)
_QUALIFIED_TRANSCRIPT_MESSAGE_COLUMNS = ", ".join(
    f"m.{col}" for col in _TRANSCRIPT_MESSAGE_COLUMN_NAMES
)

# Every gateway_tool_setups column; each is a ToolSetupRecord field of the same name.
_TOOL_SETUP_COLUMN_NAMES = (
    "setup_request_id", "parent_task_id", "person_id", "tool_id", "kind", "owner_kind",
    "session_key", "correlation_id", "conversation_id", "status", "created_at", "finished_at",
    "result_json", "result_state", "step_id",
)
_TOOL_SETUP_COLUMNS = ", ".join(_TOOL_SETUP_COLUMN_NAMES)


class GatewayStateRepository(
    SessionRepository,
    RequestRepository,
    ToolSetupRepository,
    CredentialCollectionRepository,
    DeliveryRepository,
    IdentityRepository,
    TranscriptRepository,
    Protocol,
):
    """Infrastructure-only compatibility aggregate over domain repository ports."""

    def identity_unit_of_work(self) -> IdentityUnitOfWork: ...

    def request_unit_of_work(self) -> RequestUnitOfWork: ...

    def delivery_unit_of_work(self) -> DeliveryUnitOfWork: ...

    def transcript_unit_of_work(self) -> TranscriptUnitOfWork: ...

    def chat_text_bytes_by_owner(self) -> dict[str, int]: ...

    def upload_bytes_by_owner(self, *, uploads_dir: str) -> dict[str, int]: ...

    def get_session(self, session_key: str) -> Optional[SessionRecord]: ...

    def get_session_by_conversation_id(
        self, conversation_id: str
    ) -> Optional[SessionRecord]: ...

    def get_session_conversation(
        self, conversation_id: str
    ) -> Optional[SessionConversationRecord]: ...

    def register_conversation_session(
        self,
        *,
        session_key: str,
        conversation_id: str,
        last_task_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None: ...

    def list_session_conversations(
        self,
        session_key: str,
        *,
        limit: int = 20,
    ) -> list[SessionConversationListRecord]: ...

    def list_sessions(
        self,
        *,
        limit: int = 50,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[SessionRecord]: ...

    def list_unowned_sessions(
        self,
        *,
        limit: int = 50,
    ) -> list[SessionRecord]: ...

    def count_sessions(
        self,
        *,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> int: ...

    def list_sessions_with_preview(
        self,
        *,
        limit: int = 7,
        offset: int = 0,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[SessionListRecord]: ...

    def list_web_chat_threads(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int,
        include_last_message: bool = False,
    ) -> list[WebChatThreadRecord]: ...

    def list_archived_saved_ask_threads(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int,
    ) -> list[WebChatThreadRecord]: ...

    def list_archived_web_chat_threads(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int,
        before_updated_at: Optional[str] = None,
        before_session_key: Optional[str] = None,
        include_last_message: bool = True,
    ) -> list[WebChatThreadRecord]: ...

    def list_saved_ask_session_refs(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int = 50,
    ) -> list[tuple[str, str]]: ...

    def get_session_busy_status(self, session_key: str) -> SessionBusyStatus | None: ...

    def get_session_first_ordinary_user_message(
        self, session_key: str
    ) -> tuple[str | None, str | None]: ...

    def find_announced_access_review_sessions(
        self,
        *,
        owner_canonical_user_id: str,
        session_keys: Sequence[str],
        request_ids: Sequence[str],
    ) -> list[tuple[str, str]]: ...

    def search_sessions(
        self,
        query_text: str,
        *,
        limit: int = 20,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[SessionSearchRecord]: ...

    def get_session_by_alias(self, session_alias: str) -> Optional[SessionRecord]: ...

    def find_web_chat_session_by_alias_prefix(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        alias_prefix: str,
        include_archived: bool = True,
        exclude_saved_ask: bool = False,
    ) -> Optional[SessionRecord]: ...

    def resolve_session_reference(
        self,
        reference: str,
        *,
        owner_canonical_user_id: Optional[str] = None,
    ) -> Optional[SessionRecord]: ...

    def create_session(
        self,
        *,
        session_key: str,
        session_alias: Optional[str] = None,
        conversation_id: str,
        manager_agent_id: Optional[str],
        channel_name: Optional[str] = None,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        status: str = "active",
        owner_canonical_user_id: Optional[str] = None,
    ) -> SessionRecord: ...

    def upsert_session(
        self,
        *,
        session_key: str,
        session_alias: Optional[str] = None,
        conversation_id: Optional[str],
        last_task_id: Optional[str],
        manager_agent_id: Optional[str],
        channel_name: Optional[str] = None,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None: ...

    def upsert_session_without_switching_chat(
        self,
        *,
        session_key: str,
        session_alias: Optional[str] = None,
        conversation_id: Optional[str],
        last_task_id: Optional[str],
        manager_agent_id: Optional[str],
        channel_name: Optional[str] = None,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None: ...

    def set_session_alias(
        self, session_key: str, session_alias: Optional[str]
    ) -> None: ...

    def set_session_status(self, session_key: str, status: str) -> bool: ...

    def restore_archived_session(self, session_key: str) -> bool: ...

    def lock_saved_ask_session(
        self,
        session_key: str,
        *,
        saved_knowledge_page: str,
        expected_last_session_sequence: int,
    ) -> LockSavedAskSessionResult: ...

    def reassign_scheduled_targets(
        self,
        from_session_key: str,
        to_session_key: str,
    ) -> int: ...

    def session_transaction(self) -> AbstractContextManager[None]: ...

    def set_session_parallel(
        self, session_key: str, *, conversation_id: str, parallel_thread: bool
    ) -> ParallelSettingOutcome: ...

    def set_session_pinned(self, session_key: str, *, pinned: bool) -> bool: ...

    def set_session_hidden(
        self,
        session_key: str,
        *,
        hidden_as: ThreadHiddenAs,
        hidden_until: Optional[str],
        seen_sequence: int,
    ) -> bool: ...

    def get_session_placement(self, session_key: str) -> Optional[ThreadPlacementRecord]: ...

    def clear_session_hidden(
        self, session_key: str, *, only_if: Optional[ThreadPlacementRecord] = None
    ) -> bool: ...

    def set_active_session_for_channel(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        session_key: str,
    ) -> None: ...

    def set_active_session_for_channel_if_unset(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        session_key: str,
    ) -> str: ...

    def get_active_session_for_channel(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: Optional[str] = None,
    ) -> Optional[SessionRecord]: ...

    def record_request(
        self,
        *,
        correlation_id: str,
        session_key: str,
        request_kind: str,
        request_text: str,
        conversation_id: Optional[str],
        followup_to_task_id: Optional[str],
        status: str = "pending",
        owner_canonical_user_id: Optional[str] = None,
        active_task_id: Optional[str] = None,
        run_state: Optional[str] = None,
        original_message_id: Optional[str] = None,
    ) -> None: ...

    def get_request(self, correlation_id: str) -> Optional[RequestRecord]: ...

    def get_request_by_task_id(self, active_task_id: str) -> Optional[RequestRecord]: ...

    def get_request_terminal_result_message_id(
        self,
        *,
        active_task_id: str,
    ) -> Optional[str]: ...

    def claim_request_terminal_result(
        self,
        *,
        active_task_id: str,
        message_id: str,
        answered_at: str,
    ) -> tuple[bool, Optional[str]]: ...

    def update_request_status(self, correlation_id: str, status: str) -> None: ...

    def lock_request_for_update(self, correlation_id: str) -> None: ...

    def list_requests_for_session(
        self, session_key: str, *, limit: int = 5
    ) -> list[RequestRecord]: ...

    def add_deferred_delivery(
        self,
        *,
        session_key: str,
        origin_kind: str,
        payload: dict[str, Any],
        rendered_text: str,
        available_after: str,
        correlation_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> str: ...

    def get_due_deliveries(
        self, now_iso: Optional[str] = None
    ) -> list[DeliveryRecord]: ...

    def mark_delivery_delivered(self, delivery_id: str) -> None: ...

    def list_pending_deliveries(
        self, session_key: Optional[str] = None
    ) -> list[DeliveryRecord]: ...

    def upsert_attachment(
        self,
        *,
        attachment_id: str,
        session_key: str,
        conversation_id: Optional[str],
        correlation_id: Optional[str],
        filename: str,
        content_type: str,
        kind: str,
        size_bytes: int,
        sha256: str,
        local_path: str,
        nats_bucket: Optional[str] = None,
        nats_object_name: Optional[str] = None,
        expires_at: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None: ...

    def get_attachment(self, attachment_id: str) -> Optional[AttachmentRecord]: ...

    def delete_uploads_created_before(self, cutoff: str, *, uploads_dir: str, limit: int) -> tuple[str, ...]: ...

    def delete_attachment(self, attachment_id: str) -> bool: ...

    def update_attachment_nats_ref(
        self,
        *,
        attachment_id: str,
        nats_bucket: str,
        nats_object_name: str,
    ) -> Optional[AttachmentRecord]: ...

    def add_pending_query(
        self,
        *,
        session_key: str,
        correlation_id: str,
        task_query_id: str,
        parent_task_id: Optional[str],
        conversation_id: Optional[str],
        query_text: str,
        query_payload_json: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        asking_agent_id: Optional[str] = None,
        asking_agent_role: Optional[str] = None,
    ) -> PendingQueryAdded: ...

    def get_pending_query(self, task_query_id: str) -> Optional[PendingQueryRecord]: ...

    def list_open_pending_queries(self, session_key: str) -> list[PendingQueryRecord]: ...

    def mark_pending_query_shown(self, task_query_id: str) -> bool: ...

    def clear_pending_query_shown(self, task_query_id: str) -> None: ...

    def close_pending_query(self, task_query_id: str, *, status: str) -> bool: ...

    def reopen_answered_pending_query(self, task_query_id: str) -> bool: ...

    def close_open_pending_queries_for_task(
        self, *, correlation_id: str, parent_task_id: str, status: str
    ) -> list[PendingQueryRecord]: ...

    def expire_pending_queries(self, *, cutoff_iso: str) -> int: ...

    def upsert_scheduled_target(
        self,
        *,
        scheduled_job_id: str,
        session_key: str,
        conversation_id: Optional[str],
        owner_canonical_user_id: Optional[str] = None,
    ) -> None: ...

    def get_scheduled_target(
        self, scheduled_job_id: str
    ) -> Optional[ScheduledTargetRecord]: ...

    def get_scheduled_target_by_conversation_id(
        self, conversation_id: str
    ) -> Optional[ScheduledTargetRecord]: ...

    def list_scheduled_targets(
        self, *, limit: int = 10_000
    ) -> list[ScheduledTargetRecord]: ...

    def remove_scheduled_target(self, scheduled_job_id: str) -> bool: ...

    def create_gateway_user(
        self,
        *,
        canonical_user_id: Optional[str] = None,
        display_name: str,
        timezone: str,
        metadata: Optional[dict[str, Any]] = None,
        status: str = "active",
    ) -> GatewayUserRecord: ...

    def get_gateway_user(
        self, canonical_user_id: str
    ) -> Optional[GatewayUserRecord]: ...

    def list_gateway_users(
        self,
        *,
        limit: int = 100,
    ) -> list[GatewayUserRecord]: ...

    def set_gateway_user_status(
        self, canonical_user_id: str, status: str
    ) -> Optional[GatewayUserRecord]: ...

    def update_gateway_user_last_seen(
        self, canonical_user_id: str, *, seen_at_utc: Optional[str] = None
    ) -> None: ...

    def set_gateway_user_default_channel(
        self,
        *,
        canonical_user_id: str,
        channel_name: Optional[str],
        chat_id: Optional[str],
        thread_id: Optional[str],
    ) -> Optional[GatewayUserRecord]: ...

    def get_active_channel_binding(
        self,
        *,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
    ) -> Optional[GatewayUserChannelBindingRecord]: ...

    def list_channel_bindings_for_user(
        self,
        canonical_user_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[GatewayUserChannelBindingRecord]: ...

    def list_active_channel_bindings(self) -> list[GatewayUserChannelBindingRecord]: ...

    def create_channel_binding(
        self,
        *,
        canonical_user_id: str,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserChannelBindingRecord: ...

    def replace_channel_binding(
        self,
        *,
        canonical_user_id: str,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserChannelBindingRecord: ...

    def create_web_user_token(
        self,
        *,
        token_hash: str,
        canonical_user_id: str,
        label: str = "",
        status: str = "active",
        expires_at_utc: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserWebTokenRecord: ...

    def resolve_web_user_token(
        self,
        *,
        token_hash: str,
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserWebTokenRecord]: ...

    def activate_web_user_token(
        self,
        *,
        token_id: str,
        canonical_user_id: str,
        expires_at_utc: Optional[str],
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserWebTokenRecord]: ...

    def revoke_web_user_token(
        self,
        token_id: str,
        *,
        canonical_user_id: Optional[str] = None,
        required_status: Optional[str] = None,
    ) -> bool: ...

    def create_web_user_invite(
        self,
        *,
        invite_hash: str,
        canonical_user_id: str,
        label: str,
        expires_at_utc: str,
        created_by_canonical_user_id: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserWebInviteRecord: ...

    def create_gateway_user_with_web_invite(
        self,
        *,
        display_name: str,
        timezone: str,
        user_metadata: Optional[dict[str, Any]],
        team_id: str,
        invite_hash: str,
        invite_label: str,
        invite_expires_at_utc: str,
        created_by_canonical_user_id: str,
        invite_metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[
        GatewayUserRecord,
        GatewayUserTeamMembershipRecord,
        GatewayUserWebInviteRecord,
    ]: ...

    def consume_web_user_invite(
        self,
        *,
        invite_hash: str,
        team_id: str,
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserWebInviteRecord]: ...

    def create_team_membership(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        role: str = "member",
        status: str = "active",
    ) -> GatewayUserTeamMembershipRecord: ...

    def list_team_memberships(
        self,
        canonical_user_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[GatewayUserTeamMembershipRecord]: ...

    def change_team_membership_role(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        role: str,
        keep_holders_of: tuple[tuple[str, ...], ...] = (),
    ) -> Optional[GatewayUserTeamMembershipRecord]: ...

    def remove_team_membership(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        keep_holders_of: tuple[tuple[str, ...], ...] = (),
    ) -> Optional[GatewayUserTeamMembershipRecord]: ...

    def revoke_gateway_user_sign_ins(
        self,
        canonical_user_id: str,
        *,
        now_utc: str,
    ) -> GatewayUserSignInRevocation: ...

    def list_person_session_keys(self, canonical_user_id: str) -> tuple[str, ...]: ...

    def record_pending_departure_refs(
        self,
        team_id: str,
        person_id: str,
        delivery_refs: Sequence[str],
        *,
        actor_person_id: str,
    ) -> tuple[str, ...]: ...

    def get_pending_departure_refs(self, team_id: str, person_id: str) -> tuple[str, ...]: ...

    def list_pending_departure_refs(self, team_id: str) -> list[PendingDepartureRefsRecord]: ...

    def clear_pending_departure_refs(
        self,
        team_id: str,
        person_id: str,
        *,
        deleted_refs: Optional[Sequence[str]] = None,
    ) -> tuple[str, ...]: ...

    def forget_person_records(self, canonical_user_id: str) -> GatewayPersonRecordsDeleted: ...

    def delete_history_records(
        self, scope: GatewayHistoryScope, *, removable_thread: Callable[[SessionRecord], bool]
    ) -> GatewayHistoryDeleted: ...

    def history_cleanup_order_ids(self) -> tuple[str, ...]: ...

    def forget_history_cleanup_order(self, order_id: str) -> None: ...

    def list_team_members(
        self,
        team_id: str,
    ) -> list[GatewayUserTeamMembershipRecord]: ...

    def list_team_people(
        self,
        team_id: str,
    ) -> list[GatewayTeamPersonRecord]: ...

    def list_web_user_tokens(
        self,
        canonical_user_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[GatewayUserWebTokenRecord]: ...

    def create_link_code(
        self,
        *,
        link_code_hash: str,
        canonical_user_id: str,
        expires_at_utc: str,
        created_by_channel: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserLinkCodeRecord: ...

    def consume_link_code(
        self,
        *,
        link_code_hash: str,
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserLinkCodeRecord]: ...

    def record_gateway_user_event(
        self,
        *,
        event_type: str,
        canonical_user_id: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> str: ...


class _BorrowedConnection:
    """Prevent nested repository calls from committing an outer transaction."""

    def __init__(self, connection: Any):
        self._connection = connection

    def __enter__(self) -> _BorrowedConnection:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        return None

    def execute(self, query: str, params: object | None = None) -> Any:
        if params is None:
            return self._connection.execute(query)
        return self._connection.execute(query, params)

    def commit(self) -> None:
        """The owning unit of work commits the shared connection."""

    def rollback(self) -> None:
        """The owning unit of work rolls back the shared connection."""

    def __getattr__(self, name: str) -> Any:
        return getattr(self._connection, name)


class _ActiveRepositoryTransaction:
    def __init__(self, connection: Any):
        self.connection = connection
        self.rollback_only = False


class _ScopedRepositoryView:
    """Restrict a unit of work to one declared repository port."""

    def __init__(
        self,
        repository: object,
        protocol: type[object],
        *,
        scope_name: str,
    ):
        self._repository = repository
        self._scope_name = scope_name
        self._allowed_methods = frozenset(
            name
            for name, value in vars(protocol).items()
            if callable(value) and not name.startswith("_")
        )
        for name in self._allowed_methods:
            setattr(self, name, getattr(repository, name))

    def __getattr__(self, name: str) -> object:
        if name not in self._allowed_methods:
            raise AttributeError(
                f"{self._scope_name} unit of work does not expose repository "
                f"method {name!r}."
            )
        return getattr(self._repository, name)


class _RepositoryTransaction:
    """Context-local transaction shared by nested repository method calls."""

    def __init__(self, repository: SqliteGatewayStateRepository):
        self._repository = repository
        self._active: _ActiveRepositoryTransaction | None = None
        self._token: Token[_ActiveRepositoryTransaction | None] | None = None
        self._owns_connection = False
        self._commit_requested = False

    def __enter__(self) -> _RepositoryTransaction:
        current = self._repository._active_transaction.get()
        if current is not None:
            self._active = current
            return self
        self._active = _ActiveRepositoryTransaction(self._repository._open_connection())
        self._token = self._repository._active_transaction.set(self._active)
        self._owns_connection = True
        return self

    def commit(self) -> None:
        self._commit_requested = True

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        if self._active is None:
            raise RuntimeError("Gateway repository transaction was not entered.")
        if exc_type is not None:
            self._active.rollback_only = True
        if not self._owns_connection:
            return None

        connection = self._active.connection
        try:
            if self._active.rollback_only or not self._commit_requested:
                connection.rollback()
            else:
                connection.commit()
        except Exception:
            try:
                connection.rollback()
            except Exception as rollback_exc:
                logging.getLogger(__name__).debug("Ignoring rollback error during gateway transaction unwind: %s", rollback_exc)
            raise
        finally:
            if self._token is not None:
                self._repository._active_transaction.reset(self._token)
            close = getattr(connection, "close", None)
            if callable(close):
                close()
        return None


class _RepositoryUnitOfWork:
    """Shared rollback-unless-committed unit-of-work behavior."""

    def __init__(self, repository: SqliteGatewayStateRepository) -> None:
        self._transaction = _RepositoryTransaction(repository)

    def __enter__(self) -> _RepositoryUnitOfWork:
        self._transaction.__enter__()
        return self

    def commit(self) -> None:
        self._transaction.commit()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: object | None,
    ) -> None:
        self._transaction.__exit__(exc_type, exc, traceback)


class _IdentityRepositoryUnitOfWork(_RepositoryUnitOfWork):
    """Storage adapter for the identity-scoped application transaction."""

    def __init__(self, repository: SqliteGatewayStateRepository):
        super().__init__(repository)
        self.identity = cast(
            IdentityRepository,
            _ScopedRepositoryView(
                repository,
                IdentityRepository,
                scope_name="Identity",
            ),
        )

    def __enter__(self) -> _IdentityRepositoryUnitOfWork:
        super().__enter__()
        return self


class _RequestRepositoryUnitOfWork(_RepositoryUnitOfWork):
    """Storage adapter for request lifecycle and session-lineage changes."""

    def __init__(self, repository: SqliteGatewayStateRepository):
        super().__init__(repository)
        self.request = cast(
            RequestRepository,
            _ScopedRepositoryView(
                repository,
                RequestRepository,
                scope_name="Request",
            ),
        )
        self.session = cast(
            SessionRepository,
            _ScopedRepositoryView(
                repository,
                SessionRepository,
                scope_name="Request",
            ),
        )

    def __enter__(self) -> _RequestRepositoryUnitOfWork:
        super().__enter__()
        return self


class _DeliveryRepositoryUnitOfWork(_RepositoryUnitOfWork):
    """Storage adapter for delivery, request, and session coordination."""

    def __init__(self, repository: SqliteGatewayStateRepository):
        super().__init__(repository)
        self.delivery = cast(
            DeliveryRepository,
            _ScopedRepositoryView(
                repository,
                DeliveryRepository,
                scope_name="Delivery",
            ),
        )
        self.request = cast(
            RequestRepository,
            _ScopedRepositoryView(
                repository,
                RequestRepository,
                scope_name="Delivery",
            ),
        )
        self.session = cast(
            SessionRepository,
            _ScopedRepositoryView(
                repository,
                SessionRepository,
                scope_name="Delivery",
            ),
        )

    def __enter__(self) -> _DeliveryRepositoryUnitOfWork:
        super().__enter__()
        return self


class _TranscriptRepositoryUnitOfWork(_RepositoryUnitOfWork):
    """Storage adapter for transcript, request, and attachment changes."""

    def __init__(self, repository: SqliteGatewayStateRepository):
        super().__init__(repository)
        self.transcript = cast(
            TranscriptRepository,
            _ScopedRepositoryView(
                repository,
                TranscriptRepository,
                scope_name="Transcript",
            ),
        )
        self.request = cast(
            RequestRepository,
            _ScopedRepositoryView(
                repository,
                RequestRepository,
                scope_name="Transcript",
            ),
        )
        self.delivery = cast(
            DeliveryRepository,
            _ScopedRepositoryView(
                repository,
                DeliveryRepository,
                scope_name="Transcript",
            ),
        )

    def __enter__(self) -> _TranscriptRepositoryUnitOfWork:
        super().__enter__()
        return self


class _RelationalGatewayStateRepository:
    """Shared record operations for gateway session and delivery state."""

    _dialect: SqlDialect
    # Set by each database's constructor; the shared schema setup passes it to the logged column step.
    _logger: logging.Logger

    @staticmethod
    def _is_integrity_error(exc: Exception) -> bool:
        """Whether a write was refused by a constraint (each database names it differently)."""

        return is_integrity_error(exc)


    def _connect(self) -> sqlite3.Connection | _BorrowedConnection:
        active = self._active_transaction.get()
        if active is not None:
            return _BorrowedConnection(active.connection)
        return self._open_connection()

    def identity_unit_of_work(self) -> IdentityUnitOfWork:
        return _IdentityRepositoryUnitOfWork(self)

    def request_unit_of_work(self) -> RequestUnitOfWork:
        return _RequestRepositoryUnitOfWork(self)

    def delivery_unit_of_work(self) -> DeliveryUnitOfWork:
        return _DeliveryRepositoryUnitOfWork(self)

    def transcript_unit_of_work(self) -> TranscriptUnitOfWork:
        return _TranscriptRepositoryUnitOfWork(self)

    @contextmanager
    def session_transaction(self) -> Iterator[None]:
        """Run a multi-step session operation atomically inside one repository transaction."""

        with _RepositoryTransaction(self) as transaction:
            yield
            transaction.commit()


    def _init_schema(self) -> None:
        if repositories_are_read_only():
            return
        ensure_storage_parent_dir(self._db_path)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_sessions (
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
                    agent_trail_json TEXT,
                    saved_knowledge_page TEXT
                )
                """
            )
            ensure_column(
                conn, "gateway_sessions", "owner_canonical_user_id", "TEXT",
                logger=self._logger,
            )
            # Web Chat's Run concurrently setting (SessionRecord.parallel_thread).
            # Fresh tables default to 1 (on); ensure_column keeps DEFAULT 0 so
            # pre-0.10 upgraded rows stay sequential until a person turns the
            # switch on or starts a new chat.
            ensure_column(
                conn, "gateway_sessions", "parallel_thread", "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            # Web Chat's thread placement (WebChatThreadRecord): pinned, and
            # snoozed or dismissed (ThreadHiddenAs) with the snooze's wake time
            # and the last message the person had seen. Not carried by the
            # team transfer, like parallel_thread.
            ensure_column(
                conn, "gateway_sessions", "pinned", "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            ensure_column(conn, "gateway_sessions", "hidden_as", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_sessions", "hidden_until", "TEXT", logger=self._logger)
            # Web Chat's agent trail: a copy rebuilt from the thread's requests whenever their agents change
            # Web Chat's thread agent trail. Not carried by the team transfer, like the requests themselves.
            ensure_column(conn, "gateway_sessions", "agent_trail_json", "TEXT", logger=self._logger)
            ensure_column(
                conn, "gateway_sessions", "hidden_at_sequence", "INTEGER", logger=self._logger
            )
            # Saved Ask conversation thread lock: set to ``personal/<slug>`` once the
            # thread is saved as a read-only personal knowledge page and permanently archived.
            # ``team_transfer.schedules`` carries routing sessions for carried schedules and
            # current chats, and never exports locked saved Ask threads: locking moves any
            # ``gateway_scheduled_targets`` rows off the locked thread onto the person's fresh
            # Ask thread in the same transaction, and export skips/redirects locked threads.
            ensure_column(
                conn, "gateway_sessions", "saved_knowledge_page", "TEXT", logger=self._logger
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_session_conversations (
                    conversation_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    last_task_id TEXT,
                    owner_canonical_user_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            ensure_column(
                conn, "gateway_session_conversations", "owner_canonical_user_id", "TEXT",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_requests (
                    correlation_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    request_kind TEXT NOT NULL,
                    request_text TEXT NOT NULL,
                    conversation_id TEXT,
                    followup_to_task_id TEXT,
                    active_task_id TEXT,
                    owner_canonical_user_id TEXT,
                    created_at TEXT NOT NULL,
                    status TEXT NOT NULL,
                    run_state TEXT,
                    agent_types_json TEXT,
                    first_agent_at TEXT,
                    original_message_id TEXT,
                    answered_message_id TEXT,
                    answered_at TEXT
                )
                """
            )
            ensure_column(
                conn, "gateway_requests", "owner_canonical_user_id", "TEXT",
                logger=self._logger,
            )
            ensure_column(conn, "gateway_requests", "active_task_id", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_requests", "run_state", "TEXT", logger=self._logger)
            # The agent types that worked on the request, first recorded first (ua_kernel.gateway_domain.agent_trail).
            ensure_column(conn, "gateway_requests", "agent_types_json", "TEXT", logger=self._logger)
            # When its first agent was recorded: orders the trail, never rewritten (continuations rewrite created_at).
            ensure_column(conn, "gateway_requests", "first_agent_at", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_requests", "original_message_id", "TEXT", logger=self._logger)
            # Dedicated durable marker proving at most one terminal task.result is delivered for one root task (C01).
            ensure_column(conn, "gateway_requests", "answered_message_id", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_requests", "answered_at", "TEXT", logger=self._logger)
            # Agents name a request by its task (record_request_agent). Created after
            # the column's ensure_column, so a store from before active_task_id opens too.
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_gateway_requests_active_task ON gateway_requests(active_task_id)"
            )
            # Pending upload removals and original counts survive the same
            # commit that removes their attachment/transcript records.
            conn.execute("""CREATE TABLE IF NOT EXISTS gateway_history_cleanups (
                order_id TEXT PRIMARY KEY, person_id TEXT NOT NULL, result_json TEXT NOT NULL
            )""")
            # One running request per thread (session conversation). The
            # store enforces it so two messages arriving together, or two
            # gateway processes, cannot both start a request in one thread.
            conn.execute(
                f"""
                CREATE UNIQUE INDEX IF NOT EXISTS idx_gateway_requests_running_thread
                ON gateway_requests(session_key, (COALESCE(conversation_id, '')))
                WHERE run_state = '{RUN_STATE_RUNNING}'
                """
            )
            # Guidance its running request has not confirmed yet
            # (assistant_gateway.application.thread_guidance).
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_held_guidance (
                    correlation_id TEXT PRIMARY KEY,
                    target_correlation_id TEXT NOT NULL,
                    session_key TEXT NOT NULL,
                    conversation_id TEXT,
                    steering_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            # Setup pages tasks wait on (assistant_gateway.application.tool_setup).
            conn.execute("""CREATE TABLE IF NOT EXISTS gateway_credential_collections (
                credential_request_id TEXT PRIMARY KEY, broker_session_id TEXT NOT NULL,
                person_id TEXT NOT NULL, session_key TEXT NOT NULL, correlation_id TEXT NOT NULL,
                conversation_id TEXT, parent_task_id TEXT, service_name TEXT NOT NULL,
                credential_key TEXT NOT NULL, display_name TEXT, flow TEXT NOT NULL,
                source TEXT, source_item_id TEXT, source_item_name TEXT,
                continue_task INTEGER NOT NULL, expires_at_utc TEXT NOT NULL,
                dedupe_key TEXT
            )""")
            ensure_column(
                conn,
                "gateway_credential_collections",
                "dedupe_key",
                "TEXT",
                logger=self._logger,
            )
            # Waiting requests attached to an already-open credential form (11A.12, B11).
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_credential_waiters (
                    waiter_credential_request_id TEXT PRIMARY KEY,
                    primary_credential_request_id TEXT NOT NULL,
                    dedupe_key TEXT NOT NULL,
                    person_id TEXT NOT NULL,
                    session_key TEXT NOT NULL,
                    correlation_id TEXT NOT NULL,
                    conversation_id TEXT,
                    parent_task_id TEXT,
                    service_name TEXT NOT NULL,
                    credential_key TEXT NOT NULL,
                    display_name TEXT,
                    flow TEXT NOT NULL,
                    source TEXT,
                    source_item_id TEXT,
                    source_item_name TEXT,
                    continue_task INTEGER NOT NULL,
                    deadline_at_utc TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_credential_waiters_primary
                ON gateway_credential_waiters(primary_credential_request_id, created_at_utc)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_credential_waiters_dedupe
                ON gateway_credential_waiters(dedupe_key, deadline_at_utc)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_tool_setups (
                    setup_request_id TEXT PRIMARY KEY,
                    parent_task_id TEXT NOT NULL,
                    person_id TEXT NOT NULL,
                    tool_id TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    owner_kind TEXT NOT NULL,
                    session_key TEXT NOT NULL,
                    correlation_id TEXT NOT NULL,
                    conversation_id TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    finished_at TEXT,
                    result_json TEXT,
                    result_state TEXT,
                    step_id TEXT
                )
                """
            )
            # A finished page keeps its result until it is sent
            # (ToolSetupRecord); tables from before this have neither column.
            # External-step records also keep step_id so protocol 1 results carry it.
            # Added before the indexes below, one of which reads result_state.
            ensure_column(conn, "gateway_tool_setups", "result_json", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_tool_setups", "result_state", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_tool_setups", "step_id", "TEXT", logger=self._logger)
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_tool_setups_status
                ON gateway_tool_setups(status, person_id, tool_id)
                """
            )
            # Only the results still waiting to be sent, which every resend reads.
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_gateway_tool_setups_unsent
                ON gateway_tool_setups(finished_at)
                WHERE result_state = '{TOOL_SETUP_RESULT_UNSENT}'
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_deliveries (
                    delivery_id TEXT PRIMARY KEY,
                    correlation_id TEXT,
                    session_key TEXT NOT NULL,
                    origin_kind TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    rendered_text TEXT NOT NULL,
                    available_after TEXT NOT NULL,
                    owner_canonical_user_id TEXT,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    delivered_at TEXT
                )
                """
            )
            ensure_column(
                conn, "gateway_deliveries", "owner_canonical_user_id", "TEXT",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_attachments (
                    attachment_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    conversation_id TEXT,
                    correlation_id TEXT,
                    owner_canonical_user_id TEXT,
                    filename TEXT NOT NULL,
                    content_type TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    sha256 TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    nats_bucket TEXT,
                    nats_object_name TEXT,
                    created_at TEXT NOT NULL,
                    expires_at TEXT
                )
                """
            )
            ensure_column(
                conn, "gateway_attachments", "owner_canonical_user_id", "TEXT",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_attachments_session
                ON gateway_attachments(session_key, created_at DESC)
                """
            )
            # The upload cleanup finds old records by age (upload_retention).
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_attachments_created
                ON gateway_attachments(created_at)
                """
            )
            # Agent questions to people, one row per question id. The earlier
            # table kept one row per chat session, so a second question erased
            # the first; its rows are dropped (questions open during the
            # upgrade end, and their tasks stop waiting at their own limit).
            conn.execute("DROP TABLE IF EXISTS gateway_pending_queries")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_questions (
                    task_query_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    correlation_id TEXT NOT NULL,
                    parent_task_id TEXT,
                    conversation_id TEXT,
                    owner_canonical_user_id TEXT,
                    query_text TEXT NOT NULL,
                    query_payload_json TEXT,
                    created_at TEXT NOT NULL,
                    queued_at TEXT NOT NULL,
                    shown_at TEXT,
                    status TEXT NOT NULL,
                    closed_at TEXT,
                    asking_agent_id TEXT,
                    asking_agent_role TEXT
                )
                """
            )
            ensure_column(conn, "gateway_questions", "asking_agent_id", "TEXT", logger=self._logger)
            ensure_column(conn, "gateway_questions", "asking_agent_role", "TEXT", logger=self._logger)
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_questions_session
                ON gateway_questions(session_key, status, queued_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_questions_request
                ON gateway_questions(correlation_id, status)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_transcript_streams (
                    stream_key TEXT PRIMARY KEY,
                    stream_id TEXT NOT NULL UNIQUE,
                    last_event_sequence INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            transcript_stream_now = utc_now_iso()
            conn.execute(
                f"""
                INSERT INTO gateway_transcript_streams (
                    stream_key, stream_id, last_event_sequence,
                    created_at_utc, updated_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, 0, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(stream_key) DO NOTHING
                """,
                (
                    "gateway",
                    new_id("web_stream"),
                    transcript_stream_now,
                    transcript_stream_now,
                ),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_transcript_session_sequences (
                    session_key TEXT PRIMARY KEY,
                    last_session_sequence INTEGER NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_transcript_messages (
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
                    knowledge_view_summary_json TEXT,
                    UNIQUE(session_key, session_sequence)
                )
                """
            )
            # Display-only summary of the knowledge page view sent with a Web Chat message
            # (never selection text). Not carried by team transfer (transcripts do not travel).
            ensure_column(
                conn,
                "gateway_transcript_messages",
                "knowledge_view_summary_json",
                "TEXT",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_transcript_owner_events
                ON gateway_transcript_messages(
                    owner_canonical_user_id, event_sequence ASC
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_transcript_session_messages
                ON gateway_transcript_messages(
                    owner_canonical_user_id, session_key, session_sequence DESC
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_transcript_conversation
                ON gateway_transcript_messages(conversation_id, session_sequence ASC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_transcript_reply
                ON gateway_transcript_messages(reply_to_message_id, session_sequence ASC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_transcript_owner_source
                ON gateway_transcript_messages(owner_canonical_user_id, source_kind, source_id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_channel_sessions (
                    channel_name TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    chat_id TEXT NOT NULL,
                    thread_id TEXT NOT NULL DEFAULT '',
                    session_key TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (channel_name, user_id, chat_id, thread_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_scheduled_targets (
                    scheduled_job_id TEXT PRIMARY KEY,
                    session_key TEXT NOT NULL,
                    conversation_id TEXT,
                    owner_canonical_user_id TEXT,
                    origin_session_key TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            ensure_column(
                conn, "gateway_scheduled_targets", "owner_canonical_user_id", "TEXT",
                logger=self._logger,
            )
            ensure_column(
                conn, "gateway_scheduled_targets", "origin_session_key", "TEXT",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_pending_departure_refs (
                    team_id TEXT NOT NULL,
                    person_id TEXT NOT NULL,
                    actor_person_id TEXT NOT NULL,
                    delivery_refs_json TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (team_id, person_id)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_users (
                    canonical_user_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    timezone TEXT NOT NULL,
                    default_channel_name TEXT,
                    default_chat_id TEXT,
                    default_thread_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    last_seen_at_utc TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_appearance_preferences (
                    canonical_user_id TEXT PRIMARY KEY,
                    appearance_json TEXT NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_channel_bindings (
                    binding_id TEXT PRIMARY KEY,
                    canonical_user_id TEXT NOT NULL,
                    channel_name TEXT NOT NULL,
                    external_user_id TEXT NOT NULL,
                    chat_scope TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    last_seen_at_utc TEXT,
                    replaced_at_utc TEXT,
                    replaced_by_binding_id TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_gateway_user_channel_bindings_active
                ON gateway_user_channel_bindings(channel_name, external_user_id, chat_scope)
                WHERE status = 'active'
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_channel_bindings_user
                ON gateway_user_channel_bindings(canonical_user_id, status, updated_at_utc DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_web_tokens (
                    token_id TEXT PRIMARY KEY,
                    token_hash TEXT NOT NULL UNIQUE,
                    canonical_user_id TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at_utc TEXT NOT NULL,
                    last_used_at_utc TEXT,
                    expires_at_utc TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_web_tokens_user
                ON gateway_user_web_tokens(canonical_user_id, status, created_at_utc DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_web_invites (
                    invite_id TEXT PRIMARY KEY,
                    invite_hash TEXT NOT NULL UNIQUE,
                    canonical_user_id TEXT NOT NULL,
                    label TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    consumed_at_utc TEXT,
                    created_by_canonical_user_id TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_web_invites_user
                ON gateway_user_web_invites(canonical_user_id, created_at_utc DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_team_memberships (
                    canonical_user_id TEXT NOT NULL,
                    team_id TEXT NOT NULL,
                    role TEXT NOT NULL DEFAULT 'member',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL,
                    PRIMARY KEY (canonical_user_id, team_id)
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_team_memberships_team
                ON gateway_user_team_memberships(team_id, status, canonical_user_id)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_link_codes (
                    link_code_hash TEXT PRIMARY KEY,
                    canonical_user_id TEXT NOT NULL,
                    expires_at_utc TEXT NOT NULL,
                    consumed_at_utc TEXT,
                    created_at_utc TEXT NOT NULL,
                    created_by_channel TEXT,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_link_codes_user
                ON gateway_user_link_codes(canonical_user_id, created_at_utc DESC)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gateway_user_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    canonical_user_id TEXT,
                    payload_json TEXT NOT NULL DEFAULT '{}',
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_events_user
                ON gateway_user_events(canonical_user_id, created_at_utc DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_events_created
                ON gateway_user_events(created_at_utc)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_deliveries_status_delivered
                ON gateway_deliveries(status, delivered_at, created_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_questions_status_closed
                ON gateway_questions(status, closed_at, created_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_questions_closed_retention
                ON gateway_questions(closed_at, created_at)
                WHERE status != 'open'
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_web_tokens_status_exp
                ON gateway_user_web_tokens(status, expires_at_utc)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_web_tokens_expires
                ON gateway_user_web_tokens(expires_at_utc)
                WHERE expires_at_utc IS NOT NULL
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_user_web_tokens_inactive
                ON gateway_user_web_tokens(expires_at_utc, last_used_at_utc, created_at_utc)
                WHERE status != 'active'
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_session_conversations_session
                ON gateway_session_conversations(session_key, updated_at DESC, conversation_id ASC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_requests_session
                ON gateway_requests(session_key, created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_requests_conversation
                ON gateway_requests(conversation_id, created_at DESC)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_deliveries_due
                ON gateway_deliveries(status, available_after ASC, created_at ASC)
                """
            )
            # A session's deliveries, for deleting a person's history
            # (delete_history_records, forget_person_records).
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_deliveries_session
                ON gateway_deliveries(session_key, created_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_gateway_scheduled_targets_conversation
                ON gateway_scheduled_targets(conversation_id, updated_at DESC)
                """
            )
            conn.commit()

    def get_session(self, session_key: str) -> Optional[SessionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM gateway_sessions
                WHERE session_key = {self._dialect.bind}
                """,
                (session_key,),
            ).fetchone()
        if not row:
            return None
        return SessionRecord(**dict(row))

    def get_session_by_conversation_id(
        self, conversation_id: str
    ) -> Optional[SessionRecord]:
        with self._connect() as conn:
            mapped = conn.execute(
                f"""
                SELECT session_key
                FROM gateway_session_conversations
                WHERE conversation_id = {self._dialect.bind}
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
            if mapped:
                row = conn.execute(
                    f"""
                    SELECT {_SESSION_COLUMNS}
                    FROM gateway_sessions
                    WHERE session_key = {self._dialect.bind}
                    LIMIT 1
                    """,
                    (mapped["session_key"],),
                ).fetchone()
                if row:
                    return SessionRecord(**dict(row))
            row = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM gateway_sessions
                WHERE conversation_id = {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        return SessionRecord(**dict(row))

    def get_session_conversation(
        self, conversation_id: str
    ) -> Optional[SessionConversationRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT session_key, conversation_id, last_task_id, created_at, updated_at, owner_canonical_user_id
                FROM gateway_session_conversations
                WHERE conversation_id = {self._dialect.bind}
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        return SessionConversationRecord(**dict(row))

    def register_conversation_session(
        self,
        *,
        session_key: str,
        conversation_id: str,
        last_task_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        owner = owner_canonical_user_id
        if owner is None:
            session = self.get_session(session_key)
            owner = session.owner_canonical_user_id if session else None
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_session_conversations (
                    session_key, conversation_id, last_task_id, owner_canonical_user_id, created_at, updated_at
                )
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(conversation_id) DO UPDATE SET
                    session_key = excluded.session_key,
                    last_task_id = COALESCE(excluded.last_task_id, gateway_session_conversations.last_task_id),
                    owner_canonical_user_id = COALESCE(
                        excluded.owner_canonical_user_id,
                        gateway_session_conversations.owner_canonical_user_id
                    ),
                    updated_at = excluded.updated_at
                """,
                (session_key, conversation_id, last_task_id, owner, now, now),
            )
            conn.commit()

    def list_session_conversations(
        self,
        session_key: str,
        *,
        limit: int = 20,
    ) -> list[SessionConversationListRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    c.session_key,
                    c.conversation_id,
                    c.last_task_id,
                    c.created_at,
                    c.updated_at,
                    c.owner_canonical_user_id,
                    (
                        SELECT r.request_text
                        FROM gateway_requests r
                        WHERE r.conversation_id = c.conversation_id
                        ORDER BY r.created_at DESC
                        LIMIT 1
                    ) AS latest_request_text
                FROM gateway_session_conversations c
                WHERE c.session_key = {self._dialect.bind}
                ORDER BY c.updated_at DESC, c.conversation_id ASC
                LIMIT {self._dialect.bind}
                """,
                (session_key, limit),
            ).fetchall()
        return [SessionConversationListRecord(**dict(row)) for row in rows]

    def list_sessions(
        self,
        *,
        limit: int = 50,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[SessionRecord]:
        query = f"""
            SELECT {_SESSION_COLUMNS}
            FROM gateway_sessions
        """
        params: list[Any] = []
        where_clauses: list[str] = []
        if status is not None:
            where_clauses.append(f"status = {self._dialect.bind}")
            params.append(status)
        if owner_canonical_user_id is not None:
            where_clauses.append(f"owner_canonical_user_id = {self._dialect.bind}")
            params.append(owner_canonical_user_id)
        if where_clauses:
            query += " WHERE " + " AND ".join(where_clauses)
        query += f" ORDER BY updated_at DESC LIMIT {self._dialect.bind}"
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [SessionRecord(**dict(row)) for row in rows]

    def list_unowned_sessions(
        self,
        *,
        limit: int = 50,
    ) -> list[SessionRecord]:
        query = f"""
            SELECT {_SESSION_COLUMNS}
            FROM gateway_sessions
            WHERE owner_canonical_user_id IS NULL
            ORDER BY updated_at DESC LIMIT {self._dialect.bind}
        """
        with self._connect() as conn:
            rows = conn.execute(query, (limit,)).fetchall()
        return [SessionRecord(**dict(row)) for row in rows]

    def count_sessions(
        self,
        *,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> int:
        query = "SELECT COUNT(*) FROM gateway_sessions"
        params: list[Any] = []
        where_clauses: list[str] = []
        if status is not None:
            where_clauses.append(f"status = {self._dialect.bind}")
            params.append(status)
        if owner_canonical_user_id is not None:
            where_clauses.append(f"owner_canonical_user_id = {self._dialect.bind}")
            params.append(owner_canonical_user_id)
        if where_clauses:
            query += " WHERE " + " AND ".join(where_clauses)
        with self._connect() as conn:
            row = conn.execute(query, tuple(params)).fetchone()
        return int(row[0]) if row else 0

    def list_sessions_with_preview(
        self,
        *,
        limit: int = 7,
        offset: int = 0,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[SessionListRecord]:
        query = """
            SELECT
                s.session_key,
                s.session_alias,
                s.conversation_id,
                s.last_task_id,
                s.manager_agent_id,
                s.channel_name,
                s.user_id,
                s.chat_id,
                s.thread_id,
                s.status,
                s.created_at,
                s.updated_at,
                s.owner_canonical_user_id,
                (
                    SELECT r.request_text
                    FROM gateway_requests r
                    WHERE r.session_key = s.session_key
                    ORDER BY r.created_at DESC
                    LIMIT 1
                ) AS latest_request_text
            FROM gateway_sessions s
        """
        params: list[Any] = []
        where_clauses: list[str] = []
        if status is not None:
            where_clauses.append(f"s.status = {self._dialect.bind}")
            params.append(status)
        if owner_canonical_user_id is not None:
            where_clauses.append(f"s.owner_canonical_user_id = {self._dialect.bind}")
            params.append(owner_canonical_user_id)
        if where_clauses:
            query += " WHERE " + " AND ".join(where_clauses)
        query += f" ORDER BY s.updated_at DESC LIMIT {self._dialect.bind} OFFSET {self._dialect.bind}"
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [SessionListRecord(**dict(row)) for row in rows]

    def list_web_chat_threads(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int,
        include_last_message: bool = False,
    ) -> list[WebChatThreadRecord]:
        """A person's active threads on one chat, pinned first, then by last activity.

        Filters by channel and chat in SQL, so threads on other channels
        never crowd Web Chat threads out of the limit. A thread is named by
        its first ordinary message (``WebChatThreadRecord``): the person's
        earliest message that is not a slash command, so later messages
        never rename it. The command prefix is bound, not written into the
        SQL, because PostgreSQL drivers read a literal percent sign as a
        placeholder. Each row also carries the thread's Run concurrently
        setting and the status of the request running in its current
        conversation (the unique running-request index makes that lookup
        cheap); open pages read both on every event page to show and lock
        the switch.

        Pinned threads come first so they never fall past the limit; the
        rest follow the later of the session's own update time and its last
        transcript row (both ``utc_now_iso`` text, so they compare as text),
        then the session key, so the sessions route and the live read (two
        differently shaped queries) always cut at the same threads and give
        the same revision.
        Every lookup added for the thread list is a primary-key or index
        read, because live pages run this query every two seconds per open
        tab (``web_chat_thread_states``). The latest ordinary message is the
        exception: it can walk back past cards and commands, so only the
        sessions route asks for it (``include_last_message``). Setup pages
        and credential forms are read once per query for the person, not
        once per thread.
        """

        bind = self._dialect.bind
        first_ordinary = f"""
            FROM gateway_transcript_messages t
            WHERE t.session_key = s.session_key
              AND t.role = 'user'
              AND {_ordinary_message_sql("t", bind)}
            ORDER BY t.session_sequence
            LIMIT 1
        """
        if include_last_message:
            last_message_columns = f"""
                lm.role AS last_message_role,
                SUBSTR(lm.content, 1, {LAST_MESSAGE_SQL_CHARACTERS}) AS last_message_text,
                lm.attachment_references_json AS last_message_attachments_json,
                lm.created_at_utc AS last_message_at,"""
            # System rows are cards; a slash command's reply is one, so the
            # command alone is left out too.
            last_message_join = f"""
            LEFT JOIN gateway_transcript_messages lm ON lm.message_id = (
                SELECT t.message_id FROM gateway_transcript_messages t
                WHERE t.session_key = s.session_key
                  AND {_ordinary_message_sql("t", bind)}
                ORDER BY t.session_sequence DESC
                LIMIT 1
            )"""
        else:
            last_message_columns = """
                NULL AS last_message_role,
                NULL AS last_message_text,
                NULL AS last_message_attachments_json,
                NULL AS last_message_at,"""
            last_message_join = ""
        query = f"""
            SELECT
                s.session_key,
                s.session_alias,
                s.conversation_id,
                s.owner_canonical_user_id,
                s.updated_at,
                (SELECT t.content {first_ordinary}) AS first_message_text,
                (SELECT t.attachment_references_json {first_ordinary}) AS first_message_attachments_json,
                EXISTS (
                    SELECT 1 FROM gateway_transcript_messages m WHERE m.session_key = s.session_key
                ) AS has_messages,
                s.parallel_thread,
                (
                    SELECT r.status FROM gateway_requests r
                    WHERE r.session_key = s.session_key
                      AND COALESCE(r.conversation_id, '') = COALESCE(s.conversation_id, '')
                      AND r.run_state = {bind}
                    LIMIT 1
                ) AS running_request_status,
                (
                    SELECT r.active_task_id FROM gateway_requests r
                    WHERE r.session_key = s.session_key
                      AND COALESCE(r.conversation_id, '') = COALESCE(s.conversation_id, '')
                      AND r.run_state = {bind}
                    LIMIT 1
                ) AS running_task_id,
                s.agent_trail_json,{last_message_columns}
                q.updated_at_utc AS last_activity_at,
                COALESCE(q.last_session_sequence, 0) AS last_sequence,
                EXISTS (
                    SELECT 1 FROM gateway_questions qn
                    WHERE qn.session_key = s.session_key AND qn.status = {bind}
                ) AS has_open_question,
                s.session_key IN (
                    SELECT ts.session_key FROM gateway_tool_setups ts
                    WHERE ts.status = {bind} AND ts.person_id = {bind}
                ) AS has_waiting_setup,
                s.pinned,
                s.hidden_as,
                s.hidden_until,
                s.hidden_at_sequence,
                s.saved_knowledge_page,
                CASE WHEN s.hidden_as = {bind} THEN {_team_posted_after_hiding_sql(bind)}
                ELSE FALSE END AS team_posted_after_hiding
            FROM gateway_sessions s
            LEFT JOIN gateway_transcript_session_sequences q ON q.session_key = s.session_key{last_message_join}
            WHERE s.status = 'active'
              AND s.channel_name = {bind}
              AND s.chat_id = {bind}
              AND s.owner_canonical_user_id = {bind}
            ORDER BY
                s.pinned DESC,
                CASE WHEN q.updated_at_utc > s.updated_at THEN q.updated_at_utc ELSE s.updated_at END DESC,
                s.session_key
            LIMIT {bind}
        """
        ordinary = _ORDINARY_MESSAGE_PARAMS
        owner = owner_canonical_user_id
        # The naming message's condition is read twice (its text and files).
        params: list[Any] = [*ordinary, *ordinary, RUN_STATE_RUNNING, RUN_STATE_RUNNING, PendingQueryStatus.OPEN.value]
        # The setup pages' person, bound so that subquery runs once per query
        # (credential forms are read separately below).
        params.extend([TOOL_SETUP_STATUS_WAITING, owner, ThreadHiddenAs.SNOOZED.value, *_TEAM_POSTED_PARAMS])
        if include_last_message:
            params.extend(ordinary)
        params.extend([channel_name, chat_id, owner, limit])
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            # The person's credential forms, once per query (a few at most):
            # a form counts only until it expires, which the application
            # decides from the parsed time (``needs_you_reason``).
            form_rows = conn.execute(
                f"SELECT session_key, expires_at_utc FROM gateway_credential_collections WHERE person_id = {bind}",
                (owner,),
            ).fetchall()
        form_expiries: dict[str, list[str]] = {}
        for form in form_rows:
            form_expiries.setdefault(str(form["session_key"]), []).append(str(form["expires_at_utc"]))
        records = []
        for row in rows:
            values = dict(row)
            values["credential_form_expiries"] = tuple(form_expiries.get(str(values["session_key"]), ()))
            for flag in (
                "has_messages",
                "parallel_thread",
                "has_open_question",
                "has_waiting_setup",
                "pinned",
                "team_posted_after_hiding",
            ):
                values[flag] = bool(values[flag])
            values["last_sequence"] = int(values["last_sequence"] or 0)
            values["has_open_request"] = values["running_request_status"] is not None
            records.append(WebChatThreadRecord(**values))
        return records

    def list_archived_saved_ask_threads(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int,
    ) -> list[WebChatThreadRecord]:
        """List a person's archived saved Ask conversation threads, newest first."""

        bind = self._dialect.bind
        first_ordinary = f"""
            FROM gateway_transcript_messages t
            WHERE t.session_key = s.session_key
              AND t.role = 'user'
              AND {_ordinary_message_sql("t", bind)}
            ORDER BY t.session_sequence
            LIMIT 1
        """
        query = f"""
            SELECT
                s.session_key,
                s.session_alias,
                s.conversation_id,
                s.owner_canonical_user_id,
                s.updated_at,
                (SELECT t.content {first_ordinary}) AS first_message_text,
                (SELECT t.attachment_references_json {first_ordinary}) AS first_message_attachments_json,
                EXISTS (
                    SELECT 1 FROM gateway_transcript_messages m WHERE m.session_key = s.session_key
                ) AS has_messages,
                s.parallel_thread,
                q.updated_at_utc AS last_activity_at,
                COALESCE(q.last_session_sequence, 0) AS last_sequence,
                s.saved_knowledge_page
            FROM gateway_sessions s
            LEFT JOIN gateway_transcript_session_sequences q ON q.session_key = s.session_key
            WHERE s.status = 'archived'
              AND s.saved_knowledge_page IS NOT NULL
              AND s.channel_name = {bind}
              AND s.chat_id = {bind}
              AND s.owner_canonical_user_id = {bind}
            ORDER BY s.updated_at DESC, s.session_key ASC
            LIMIT {bind}
        """
        ordinary = _ORDINARY_MESSAGE_PARAMS
        params: list[Any] = [*ordinary, *ordinary, channel_name, chat_id, owner_canonical_user_id, limit]
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        records: list[WebChatThreadRecord] = []
        for row in rows:
            values = dict(row)
            records.append(
                WebChatThreadRecord(
                    session_key=str(values["session_key"]),
                    session_alias=values["session_alias"],
                    conversation_id=values["conversation_id"],
                    owner_canonical_user_id=values["owner_canonical_user_id"],
                    updated_at=str(values["updated_at"]),
                    first_message_text=values["first_message_text"],
                    first_message_attachments_json=values["first_message_attachments_json"],
                    has_messages=bool(values["has_messages"]),
                    parallel_thread=bool(values["parallel_thread"]),
                    last_activity_at=values["last_activity_at"],
                    last_sequence=int(values["last_sequence"] or 0),
                    saved_knowledge_page=values["saved_knowledge_page"],
                )
            )
        return records

    def list_archived_web_chat_threads(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int,
        before_updated_at: Optional[str] = None,
        before_session_key: Optional[str] = None,
        include_last_message: bool = True,
    ) -> list[WebChatThreadRecord]:
        """List a person's ordinary archived Web Chat threads newest first (excluding saved Ask locks)."""

        bind = self._dialect.bind
        first_ordinary = f"""
            FROM gateway_transcript_messages t
            WHERE t.session_key = s.session_key
              AND t.role = 'user'
              AND {_ordinary_message_sql("t", bind)}
            ORDER BY t.session_sequence
            LIMIT 1
        """
        if include_last_message:
            last_message_columns = f"""
                lm.role AS last_message_role,
                SUBSTR(lm.content, 1, {LAST_MESSAGE_SQL_CHARACTERS}) AS last_message_text,
                lm.attachment_references_json AS last_message_attachments_json,
                lm.created_at_utc AS last_message_at,"""
            last_message_join = f"""
            LEFT JOIN gateway_transcript_messages lm ON lm.message_id = (
                SELECT t.message_id FROM gateway_transcript_messages t
                WHERE t.session_key = s.session_key
                  AND {_ordinary_message_sql("t", bind)}
                ORDER BY t.session_sequence DESC
                LIMIT 1
            )"""
        else:
            last_message_columns = """
                NULL AS last_message_role,
                NULL AS last_message_text,
                NULL AS last_message_attachments_json,
                NULL AS last_message_at,"""
            last_message_join = ""
        cursor_clause = ""
        cursor_params: list[Any] = []
        if before_updated_at is not None and before_session_key is not None:
            cursor_clause = (
                f"\n              AND (s.updated_at < {bind} "
                f"OR (s.updated_at = {bind} AND s.session_key > {bind}))"
            )
            cursor_params = [before_updated_at, before_updated_at, before_session_key]
        query = f"""
            SELECT
                s.session_key,
                s.session_alias,
                s.conversation_id,
                s.owner_canonical_user_id,
                s.updated_at,
                (SELECT t.content {first_ordinary}) AS first_message_text,
                (SELECT t.attachment_references_json {first_ordinary}) AS first_message_attachments_json,
                EXISTS (
                    SELECT 1 FROM gateway_transcript_messages m WHERE m.session_key = s.session_key
                ) AS has_messages,
                s.parallel_thread,
                s.agent_trail_json,{last_message_columns}
                q.updated_at_utc AS last_activity_at,
                COALESCE(q.last_session_sequence, 0) AS last_sequence,
                s.pinned,
                s.hidden_as,
                s.hidden_until,
                s.hidden_at_sequence,
                s.saved_knowledge_page
            FROM gateway_sessions s
            LEFT JOIN gateway_transcript_session_sequences q ON q.session_key = s.session_key{last_message_join}
            WHERE s.status = 'archived'
              AND s.saved_knowledge_page IS NULL
              AND s.channel_name = {bind}
              AND s.chat_id = {bind}
              AND s.owner_canonical_user_id = {bind}{cursor_clause}
            ORDER BY s.updated_at DESC, s.session_key ASC
            LIMIT {bind}
        """
        ordinary = _ORDINARY_MESSAGE_PARAMS
        params: list[Any] = [*ordinary, *ordinary]
        if include_last_message:
            params.extend(ordinary)
        params.extend(
            [
                channel_name,
                chat_id,
                owner_canonical_user_id,
                *cursor_params,
                max(1, int(limit)),
            ]
        )
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        records: list[WebChatThreadRecord] = []
        for row in rows:
            values = dict(row)
            records.append(
                WebChatThreadRecord(
                    session_key=str(values["session_key"]),
                    session_alias=values["session_alias"],
                    conversation_id=values["conversation_id"],
                    owner_canonical_user_id=values["owner_canonical_user_id"],
                    updated_at=str(values["updated_at"]),
                    first_message_text=values["first_message_text"],
                    first_message_attachments_json=values["first_message_attachments_json"],
                    has_messages=bool(values["has_messages"]),
                    parallel_thread=bool(values["parallel_thread"]),
                    agent_trail_json=values["agent_trail_json"],
                    last_message_role=values["last_message_role"],
                    last_message_text=values["last_message_text"],
                    last_message_attachments_json=values["last_message_attachments_json"],
                    last_message_at=values["last_message_at"],
                    last_activity_at=values["last_activity_at"],
                    last_sequence=int(values["last_sequence"] or 0),
                    pinned=bool(values["pinned"]),
                    hidden_as=values["hidden_as"],
                    hidden_until=values["hidden_until"],
                    hidden_at_sequence=values["hidden_at_sequence"],
                    saved_knowledge_page=values["saved_knowledge_page"],
                )
            )
        return records

    def list_saved_ask_session_refs(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        limit: int = 50,
    ) -> list[tuple[str, str]]:
        """Lightweight single-table query of archived saved Ask session keys and page refs for live event polling."""

        bind = self._dialect.bind
        query = f"""
            SELECT session_key, saved_knowledge_page
            FROM gateway_sessions
            WHERE status = 'archived'
              AND saved_knowledge_page IS NOT NULL
              AND channel_name = {bind}
              AND chat_id = {bind}
              AND owner_canonical_user_id = {bind}
            ORDER BY updated_at DESC, session_key ASC
            LIMIT {bind}
        """
        with self._connect() as conn:
            rows = conn.execute(
                query,
                (channel_name, chat_id, owner_canonical_user_id, max(1, int(limit))),
            ).fetchall()
        return [
            (str(row["session_key"]), str(row["saved_knowledge_page"]))
            for row in rows
            if row["saved_knowledge_page"]
        ]

    def find_announced_access_review_sessions(
        self,
        *,
        owner_canonical_user_id: str,
        session_keys: Sequence[str],
        request_ids: Sequence[str],
    ) -> list[tuple[str, str]]:
        """Return ``(session_key, request_id)`` pairs for announced ``access_review`` cards in listed threads.

        Ordered most recently announced first (``session_sequence DESC, event_sequence DESC``)
        and backed by ``idx_gateway_transcript_owner_source`` so the 2-second poll runs one
        indexed query only when waiting approvals exist.
        """

        keys = sorted({str(key) for key in session_keys if key})
        ids = sorted({str(req_id) for req_id in request_ids if req_id})
        if not owner_canonical_user_id or not keys or not ids:
            return []
        bind = self._dialect.bind
        key_placeholders = ", ".join(bind for _ in keys)
        id_placeholders = ", ".join(bind for _ in ids)
        query = f"""
            SELECT session_key, source_id
            FROM gateway_transcript_messages
            WHERE owner_canonical_user_id = {bind}
              AND source_kind = {bind}
              AND source_id IN ({id_placeholders})
              AND session_key IN ({key_placeholders})
            ORDER BY session_sequence DESC, event_sequence DESC
        """
        params: list[Any] = [owner_canonical_user_id, TRANSCRIPT_SOURCE_ACCESS_REVIEW, *ids, *keys]
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [(str(row["session_key"]), str(row["source_id"])) for row in rows]

    def search_sessions(
        self,
        query_text: str,
        *,
        limit: int = 20,
        owner_canonical_user_id: Optional[str] = None,
    ) -> list[SessionSearchRecord]:
        like_query = f"%{query_text.lower()}%"
        owner_filter = ""
        params: list[Any] = [
            like_query,
            like_query,
            like_query,
            like_query,
            like_query,
            like_query,
            like_query,
            like_query,
        ]
        if owner_canonical_user_id is not None:
            owner_filter = f"AND s.owner_canonical_user_id = {self._dialect.bind}"
            params.append(owner_canonical_user_id)
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT
                    s.session_key,
                    s.session_alias,
                    s.conversation_id,
                    s.last_task_id,
                    s.manager_agent_id,
                    s.channel_name,
                    s.user_id,
                    s.chat_id,
                    s.thread_id,
                    s.status,
                    s.created_at,
                    s.updated_at,
                    s.owner_canonical_user_id,
                    (
                        SELECT r.request_text
                        FROM gateway_requests r
                        WHERE r.session_key = s.session_key
                          AND lower(r.request_text) LIKE {self._dialect.bind}
                        ORDER BY r.created_at DESC
                        LIMIT 1
                    ) AS matched_request_text
                FROM gateway_sessions s
                WHERE (
                    lower(s.session_key) LIKE {self._dialect.bind}
                    OR lower(COALESCE(s.session_alias, '')) LIKE {self._dialect.bind}
                    OR lower(COALESCE(s.conversation_id, '')) LIKE {self._dialect.bind}
                    OR lower(COALESCE(s.channel_name, '')) LIKE {self._dialect.bind}
                    OR lower(COALESCE(s.user_id, '')) LIKE {self._dialect.bind}
                    OR lower(COALESCE(s.chat_id, '')) LIKE {self._dialect.bind}
                    OR EXISTS (
                        SELECT 1
                        FROM gateway_requests r
                        WHERE r.session_key = s.session_key
                          AND lower(r.request_text) LIKE {self._dialect.bind}
                    )
                )
                    {owner_filter}
                ORDER BY s.updated_at DESC
                LIMIT {self._dialect.bind}
                """,
                tuple(params),
            ).fetchall()
        return [SessionSearchRecord(**dict(row)) for row in rows]

    def get_session_by_alias(self, session_alias: str) -> Optional[SessionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM gateway_sessions
                WHERE lower(session_alias) = lower({self._dialect.bind})
                LIMIT 1
                """,
                (session_alias,),
            ).fetchone()
        if not row:
            return None
        return SessionRecord(**dict(row))

    def find_web_chat_session_by_alias_prefix(
        self,
        *,
        owner_canonical_user_id: str,
        channel_name: str,
        chat_id: str,
        alias_prefix: str,
        include_archived: bool = True,
        exclude_saved_ask: bool = False,
    ) -> Optional[SessionRecord]:
        """Find one owner's Web Chat session whose alias equals or starts with ``alias_prefix``.

        Searches all of that person's sessions on the given channel/chat without
        the 100-thread list cap, optionally including archived sessions and
        optionally excluding locked saved Ask threads. Active sessions take
        precedence over archived ones, then most recently updated.
        """

        bind = self._dialect.bind
        status_filter = "" if include_archived else "AND status = 'active'"
        saved_ask_filter = "AND saved_knowledge_page IS NULL" if exclude_saved_ask else ""
        escaped = (
            alias_prefix.replace("\\", "\\\\")
            .replace("%", "\\%")
            .replace("_", "\\_")
        )
        prefix_with_sep = f"{escaped} · %"
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {_SESSION_COLUMNS}
                FROM gateway_sessions
                WHERE owner_canonical_user_id = {bind}
                  AND channel_name = {bind}
                  AND chat_id = {bind}
                  AND (
                      lower(session_alias) = lower({bind})
                      OR lower(session_alias) LIKE lower({bind}) ESCAPE '\\'
                  )
                  {status_filter}
                  {saved_ask_filter}
                ORDER BY
                    CASE WHEN status = 'active' THEN 0 ELSE 1 END ASC,
                    updated_at DESC,
                    session_key ASC
                LIMIT 1
                """,
                (
                    owner_canonical_user_id,
                    channel_name,
                    chat_id,
                    alias_prefix,
                    prefix_with_sep,
                ),
            ).fetchone()
        if not row:
            return None
        return SessionRecord(**dict(row))

    def resolve_session_reference(
        self,
        reference: str,
        *,
        owner_canonical_user_id: Optional[str] = None,
    ) -> Optional[SessionRecord]:
        session = self.get_session(reference) or self.get_session_by_alias(reference)
        if session is None:
            return None
        if (
            owner_canonical_user_id is not None
            and session.owner_canonical_user_id != owner_canonical_user_id
        ):
            return None
        return session

    def create_session(
        self,
        *,
        session_key: str,
        session_alias: Optional[str] = None,
        conversation_id: str,
        manager_agent_id: Optional[str],
        channel_name: Optional[str] = None,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        status: str = "active",
        owner_canonical_user_id: Optional[str] = None,
    ) -> SessionRecord:
        if self._active_transaction.get() is not None:
            return self._create_session(
                session_key=session_key,
                session_alias=session_alias,
                conversation_id=conversation_id,
                manager_agent_id=manager_agent_id,
                channel_name=channel_name,
                user_id=user_id,
                chat_id=chat_id,
                thread_id=thread_id,
                status=status,
                owner_canonical_user_id=owner_canonical_user_id,
            )
        with _RepositoryTransaction(self) as transaction:
            session = self._create_session(
                session_key=session_key,
                session_alias=session_alias,
                conversation_id=conversation_id,
                manager_agent_id=manager_agent_id,
                channel_name=channel_name,
                user_id=user_id,
                chat_id=chat_id,
                thread_id=thread_id,
                status=status,
                owner_canonical_user_id=owner_canonical_user_id,
            )
            transaction.commit()
            return session

    def _create_session(
        self,
        *,
        session_key: str,
        session_alias: Optional[str],
        conversation_id: str,
        manager_agent_id: Optional[str],
        channel_name: Optional[str],
        user_id: Optional[str],
        chat_id: Optional[str],
        thread_id: Optional[str],
        status: str,
        owner_canonical_user_id: Optional[str],
    ) -> SessionRecord:
        existing = self.get_session(session_key)
        if existing is not None and existing.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and can no longer be changed.",
                saved_knowledge_page=existing.saved_knowledge_page,
            )
        # A new or re-created session starts with Run concurrently on; the
        # person can turn it off in Web Chat with ``set_session_parallel``.
        now = utc_now_iso()
        use_savepoint = (
            self._dialect is POSTGRES and self._active_transaction.get() is not None
        )
        with self._connect() as conn:
            if use_savepoint:
                conn.execute("SAVEPOINT create_session_insert")
            try:
                conn.execute(
                    f"""
                    INSERT INTO gateway_sessions
                    (
                        session_key, session_alias, conversation_id, last_task_id, manager_agent_id,
                        channel_name, user_id, chat_id, thread_id, owner_canonical_user_id,
                        status, created_at, updated_at, parallel_thread
                    )
                    VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, 1)
                    ON CONFLICT(session_key) DO UPDATE SET
                        session_alias = excluded.session_alias,
                        conversation_id = excluded.conversation_id,
                        last_task_id = NULL,
                        manager_agent_id = excluded.manager_agent_id,
                        channel_name = excluded.channel_name,
                        user_id = excluded.user_id,
                        chat_id = excluded.chat_id,
                        thread_id = excluded.thread_id,
                        owner_canonical_user_id = excluded.owner_canonical_user_id,
                        status = excluded.status,
                        created_at = excluded.created_at,
                        updated_at = excluded.updated_at,
                        parallel_thread = 1
                    """,
                    (
                        session_key,
                        session_alias,
                        conversation_id,
                        manager_agent_id,
                        channel_name,
                        user_id,
                        chat_id,
                        thread_id,
                        owner_canonical_user_id,
                        status,
                        now,
                        now,
                    ),
                )
                if use_savepoint:
                    conn.execute("RELEASE SAVEPOINT create_session_insert")
                conn.commit()
            except Exception as exc:
                if use_savepoint:
                    conn.execute("ROLLBACK TO SAVEPOINT create_session_insert")
                    conn.execute("RELEASE SAVEPOINT create_session_insert")
                if session_alias is not None and self._is_integrity_error(exc):
                    raise SessionAliasAlreadyExistsError(session_alias) from exc
                raise
        if channel_name and user_id and chat_id:
            self.set_active_session_for_channel(
                channel_name=channel_name,
                user_id=user_id,
                chat_id=chat_id,
                thread_id=thread_id,
                session_key=session_key,
            )
        self.register_conversation_session(
            session_key=session_key,
            conversation_id=conversation_id,
            last_task_id=None,
            owner_canonical_user_id=owner_canonical_user_id,
        )
        return self.get_session(session_key)  # type: ignore[return-value]

    def upsert_session(
        self,
        *,
        session_key: str,
        session_alias: Optional[str] = None,
        conversation_id: Optional[str],
        last_task_id: Optional[str],
        manager_agent_id: Optional[str],
        channel_name: Optional[str] = None,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None:
        """Save a session and make it its chat's current one: for the person's own chat traffic.

        When the saved session has a full chat route (channel, user and chat),
        the person's next message in that chat goes to it
        (``gateway_channel_sessions``). Fields left ``None`` keep their saved
        values. ``parallel_thread`` is never modified on update (changed only
        through ``set_session_parallel``); brand-new rows default to 1. Writes
        that are not the person's own chat traffic use
        ``upsert_session_without_switching_chat``.
        """

        with _RepositoryTransaction(self) as transaction:
            self._upsert_session(
                session_key=session_key,
                session_alias=session_alias,
                conversation_id=conversation_id,
                last_task_id=last_task_id,
                manager_agent_id=manager_agent_id,
                channel_name=channel_name,
                user_id=user_id,
                chat_id=chat_id,
                thread_id=thread_id,
                status=status,
                owner_canonical_user_id=owner_canonical_user_id,
                switch_chat=True,
            )
            transaction.commit()

    def upsert_session_without_switching_chat(
        self,
        *,
        session_key: str,
        session_alias: Optional[str] = None,
        conversation_id: Optional[str],
        last_task_id: Optional[str],
        manager_agent_id: Optional[str],
        channel_name: Optional[str] = None,
        user_id: Optional[str] = None,
        chat_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        status: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None:
        """Save a session like ``upsert_session`` without changing which session is its chat's current one.

        For writes that are not the person's own chat traffic: a team import
        writing the sessions it carries, and a reply recording its task on the
        session it was asked in after the person may have moved to another
        session. Neither may decide where the person's next message goes.
        """

        with _RepositoryTransaction(self) as transaction:
            self._upsert_session(
                session_key=session_key,
                session_alias=session_alias,
                conversation_id=conversation_id,
                last_task_id=last_task_id,
                manager_agent_id=manager_agent_id,
                channel_name=channel_name,
                user_id=user_id,
                chat_id=chat_id,
                thread_id=thread_id,
                status=status,
                owner_canonical_user_id=owner_canonical_user_id,
                switch_chat=False,
            )
            transaction.commit()

    def _upsert_session(
        self,
        *,
        session_key: str,
        session_alias: Optional[str],
        conversation_id: Optional[str],
        last_task_id: Optional[str],
        manager_agent_id: Optional[str],
        channel_name: Optional[str],
        user_id: Optional[str],
        chat_id: Optional[str],
        thread_id: Optional[str],
        status: Optional[str],
        owner_canonical_user_id: Optional[str],
        switch_chat: bool,
    ) -> None:
        existing = self.get_session(session_key)
        if existing is not None and existing.saved_knowledge_page is not None:
            if switch_chat:
                raise SavedAskSessionLockedError(
                    "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                    saved_knowledge_page=existing.saved_knowledge_page,
                )
            # Non-chat updates (late reply lineage or transfer) must never unarchive or rename a locked Ask thread.
            status = existing.status
            session_alias = existing.session_alias
        updated_at = utc_now_iso()
        created_at = existing.created_at if existing else updated_at
        resolved_owner = (
            owner_canonical_user_id
            if owner_canonical_user_id is not None
            else (existing.owner_canonical_user_id if existing else None)
        )
        # Never touch parallel_thread in DO UPDATE SET so a concurrent
        # set_session_parallel commit between get_session and this write can
        # never be overwritten (C05/C13); brand-new rows insert 1 (default on).
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_sessions
                (
                    session_key, session_alias, conversation_id, last_task_id, manager_agent_id,
                    channel_name, user_id, chat_id, thread_id, owner_canonical_user_id,
                    status, created_at, updated_at, parallel_thread
                )
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, 1)
                ON CONFLICT(session_key) DO UPDATE SET
                    session_alias = excluded.session_alias,
                    conversation_id = excluded.conversation_id,
                    last_task_id = excluded.last_task_id,
                    manager_agent_id = excluded.manager_agent_id,
                    channel_name = excluded.channel_name,
                    user_id = excluded.user_id,
                    chat_id = excluded.chat_id,
                    thread_id = excluded.thread_id,
                    owner_canonical_user_id = excluded.owner_canonical_user_id,
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (
                    session_key,
                    session_alias
                    if session_alias is not None
                    else (existing.session_alias if existing else None),
                    conversation_id
                    if conversation_id is not None
                    else (existing.conversation_id if existing else None),
                    last_task_id
                    if last_task_id is not None
                    else (existing.last_task_id if existing else None),
                    manager_agent_id
                    if manager_agent_id is not None
                    else (existing.manager_agent_id if existing else None),
                    channel_name
                    if channel_name is not None
                    else (existing.channel_name if existing else None),
                    user_id
                    if user_id is not None
                    else (existing.user_id if existing else None),
                    chat_id
                    if chat_id is not None
                    else (existing.chat_id if existing else None),
                    thread_id
                    if thread_id is not None
                    else (existing.thread_id if existing else None),
                    resolved_owner,
                    status
                    if status is not None
                    else (existing.status if existing else "active"),
                    created_at,
                    updated_at,
                ),
            )
            conn.commit()
        resolved_channel_name = (
            channel_name
            if channel_name is not None
            else (existing.channel_name if existing else None)
        )
        resolved_user_id = (
            user_id if user_id is not None else (existing.user_id if existing else None)
        )
        resolved_chat_id = (
            chat_id if chat_id is not None else (existing.chat_id if existing else None)
        )
        resolved_thread_id = (
            thread_id
            if thread_id is not None
            else (existing.thread_id if existing else None)
        )
        if switch_chat and resolved_channel_name and resolved_user_id and resolved_chat_id:
            self.set_active_session_for_channel(
                channel_name=resolved_channel_name,
                user_id=resolved_user_id,
                chat_id=resolved_chat_id,
                thread_id=resolved_thread_id,
                session_key=session_key,
            )
        resolved_conversation_id = (
            conversation_id
            if conversation_id is not None
            else (existing.conversation_id if existing else None)
        )
        if resolved_conversation_id:
            self.register_conversation_session(
                session_key=session_key,
                conversation_id=resolved_conversation_id,
                last_task_id=last_task_id
                if last_task_id is not None
                else (existing.last_task_id if existing else None),
                owner_canonical_user_id=resolved_owner,
            )

    def set_session_alias(self, session_key: str, session_alias: Optional[str]) -> None:
        bind = self._dialect.bind
        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    f"""
                    UPDATE gateway_sessions
                    SET session_alias = {bind}, updated_at = {bind}
                    WHERE session_key = {bind}
                      AND saved_knowledge_page IS NULL
                    """,
                    (session_alias, utc_now_iso(), session_key),
                )
                conn.commit()
                if cursor.rowcount == 0:
                    locked = conn.execute(
                        f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind}",
                        (session_key,),
                    ).fetchone()
                    if locked is not None and locked["saved_knowledge_page"] is not None:
                        raise SavedAskSessionLockedError(
                            "This Ask conversation was saved to a knowledge page and can no longer be renamed.",
                            saved_knowledge_page=str(locked["saved_knowledge_page"]),
                        )
        except Exception as exc:
            if session_alias is not None and self._is_integrity_error(exc):
                raise SessionAliasAlreadyExistsError(session_alias) from exc
            raise

    def set_session_status(self, session_key: str, status: str) -> bool:
        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_sessions
                SET status = {bind}, updated_at = {bind}
                WHERE session_key = {bind}
                  AND saved_knowledge_page IS NULL
                """,
                (status, utc_now_iso(), session_key),
            )
            conn.commit()
            if cursor.rowcount > 0:
                return True
            locked = conn.execute(
                f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind}",
                (session_key,),
            ).fetchone()
            if locked is not None and locked["saved_knowledge_page"] is not None:
                raise SavedAskSessionLockedError(
                    "This Ask conversation was saved to a knowledge page and stays archived.",
                    saved_knowledge_page=str(locked["saved_knowledge_page"]),
                )
            return False

    def restore_archived_session(self, session_key: str) -> bool:
        """Restore an archived thread to active and clear hidden placement in one atomic UPDATE (F12)."""
        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_sessions
                SET status = 'active',
                    updated_at = {bind},
                    hidden_as = NULL,
                    hidden_until = NULL,
                    hidden_at_sequence = NULL
                WHERE session_key = {bind}
                  AND status = 'archived'
                  AND saved_knowledge_page IS NULL
                """,
                (utc_now_iso(), session_key),
            )
            conn.commit()
            if cursor.rowcount > 0:
                return True
            row = conn.execute(
                f"SELECT status, saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind}",
                (session_key,),
            ).fetchone()
            if row is None:
                return False
            if row["saved_knowledge_page"] is not None:
                raise SavedAskSessionLockedError(
                    "This Ask conversation was saved to a knowledge page and stays archived.",
                    saved_knowledge_page=str(row["saved_knowledge_page"]),
                )
            return str(row["status"] or "") == "active"

    def lock_saved_ask_session(
        self,
        session_key: str,
        *,
        saved_knowledge_page: str,
        expected_last_session_sequence: int,
    ) -> LockSavedAskSessionResult:
        """Archive and permanently lock a saved Ask thread when its saved transcript is still current.

        Requires no newer transcript message beyond ``expected_last_session_sequence``,
        no running request, and no pending delivery. On PostgreSQL, locks the
        ``gateway_sessions`` row ``FOR UPDATE`` first (the same lock order used by
        transcript acceptance) so lock and acceptance serialize cleanly. Idempotent:
        if the thread is already locked, preserves the existing ``saved_knowledge_page``
        link and returns ``ALREADY_LOCKED``. Clears placement flags and any active
        channel-session pointer. Callers moving ``gateway_scheduled_targets`` onto a
        fresh unlocked Ask thread call ``reassign_scheduled_targets`` inside
        ``session_transaction()``.
        """

        page_ref = str(saved_knowledge_page or "").strip()
        if not page_ref or not page_ref.startswith("personal/"):
            raise ValueError(
                "saved_knowledge_page must be a personal knowledge page reference (personal/<slug>)."
            )
        if expected_last_session_sequence < 0:
            raise ValueError("expected_last_session_sequence must be non-negative.")
        bind = self._dialect.bind
        now = utc_now_iso()
        with _RepositoryTransaction(self) as transaction:
            with self._connect() as conn:
                if self._dialect is POSTGRES:
                    # Acquire the session row lock before reading child tables so
                    # acceptance (which also locks gateway_sessions first) serializes cleanly.
                    conn.execute(
                        f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind} FOR UPDATE",
                        (session_key,),
                    ).fetchone()
                cursor = conn.execute(
                    f"""
                    UPDATE gateway_sessions
                    SET status = 'archived',
                        saved_knowledge_page = {bind},
                        pinned = 0,
                        hidden_as = NULL,
                        hidden_until = NULL,
                        hidden_at_sequence = NULL,
                        updated_at = {bind}
                    WHERE session_key = {bind}
                      AND saved_knowledge_page IS NULL
                      AND NOT EXISTS (
                          SELECT 1 FROM gateway_requests r
                          WHERE r.session_key = gateway_sessions.session_key
                            AND r.run_state = {bind}
                      )
                      AND NOT EXISTS (
                          SELECT 1 FROM gateway_deliveries d
                          WHERE d.session_key = gateway_sessions.session_key
                            AND d.status = 'pending'
                      )
                      AND COALESCE(
                          (SELECT MAX(m.session_sequence)
                           FROM gateway_transcript_messages m
                           WHERE m.session_key = gateway_sessions.session_key),
                          0
                      ) <= {bind}
                    """,
                    (
                        page_ref,
                        now,
                        session_key,
                        RUN_STATE_RUNNING,
                        int(expected_last_session_sequence),
                    ),
                )
                if cursor.rowcount > 0:
                    conn.execute(
                        f"DELETE FROM gateway_channel_sessions WHERE session_key = {bind}",
                        (session_key,),
                    )
                    transaction.commit()
                    return LockSavedAskSessionResult(
                        outcome=LockSavedAskSessionOutcome.LOCKED,
                        saved_knowledge_page=page_ref,
                        latest_session_sequence=int(expected_last_session_sequence),
                    )
                outcome = self._diagnose_lock_saved_ask_refusal(
                    conn,
                    session_key=session_key,
                    expected_last_session_sequence=int(expected_last_session_sequence),
                )
            transaction.commit()
        return outcome

    def _session_busy_status_in_conn(
        self, conn: Any, session_key: str
    ) -> SessionBusyStatus | None:
        bind = self._dialect.bind
        running_row = conn.execute(
            f"""
            SELECT 1 FROM gateway_requests
            WHERE session_key = {bind} AND run_state = {bind}
            LIMIT 1
            """,
            (session_key, RUN_STATE_RUNNING),
        ).fetchone()
        if running_row is not None:
            return SessionBusyStatus(reason=LockSavedAskSessionOutcome.REQUEST_OPEN.value)
        pending_delivery = conn.execute(
            f"""
            SELECT COUNT(1) AS pending_count, MIN(available_after) AS next_available_after
            FROM gateway_deliveries
            WHERE session_key = {bind} AND status = 'pending'
            """,
            (session_key,),
        ).fetchone()
        if pending_delivery is not None and int(pending_delivery["pending_count"] or 0) > 0:
            raw_after = pending_delivery["next_available_after"]
            available_after = str(raw_after).strip() if raw_after else None
            return SessionBusyStatus(
                reason=LockSavedAskSessionOutcome.DELIVERY_PENDING.value,
                delivery_available_after=available_after or None,
            )
        return None

    def get_session_busy_status(self, session_key: str) -> SessionBusyStatus | None:
        """Return why a session has in-flight work, including earliest pending delivery time."""

        with self._connect() as conn:
            return self._session_busy_status_in_conn(conn, session_key)

    def _diagnose_lock_saved_ask_refusal(
        self,
        conn: Any,
        *,
        session_key: str,
        expected_last_session_sequence: int,
    ) -> LockSavedAskSessionResult:
        bind = self._dialect.bind
        row = conn.execute(
            f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind}",
            (session_key,),
        ).fetchone()
        if row is None:
            return LockSavedAskSessionResult(outcome=LockSavedAskSessionOutcome.NOT_FOUND)
        existing_page = row["saved_knowledge_page"]
        if existing_page is not None:
            return LockSavedAskSessionResult(
                outcome=LockSavedAskSessionOutcome.ALREADY_LOCKED,
                saved_knowledge_page=str(existing_page),
            )
        busy_status = self._session_busy_status_in_conn(conn, session_key)
        if busy_status is not None:
            return LockSavedAskSessionResult(
                outcome=LockSavedAskSessionOutcome(busy_status.reason),
                delivery_available_after=busy_status.delivery_available_after,
            )
        seq_row = conn.execute(
            f"""
            SELECT COALESCE(MAX(session_sequence), 0) AS max_seq
            FROM gateway_transcript_messages
            WHERE session_key = {bind}
            """,
            (session_key,),
        ).fetchone()
        max_seq = int(seq_row["max_seq"]) if seq_row is not None else 0
        if max_seq > expected_last_session_sequence:
            return LockSavedAskSessionResult(
                outcome=LockSavedAskSessionOutcome.SEQUENCE_ADVANCED,
                latest_session_sequence=max_seq,
            )
        self._logger.warning(
            "Conditional lock_saved_ask_session update matched no row and no refusal cause "
            "remained; treating as SEQUENCE_ADVANCED so the caller can rebuild and retry. "
            "event=gateway_lock_saved_ask_refusal_inconclusive session_key=%s "
            "expected_last_session_sequence=%s max_seq=%s",
            session_key,
            expected_last_session_sequence,
            max_seq,
        )
        return LockSavedAskSessionResult(
            outcome=LockSavedAskSessionOutcome.SEQUENCE_ADVANCED,
            latest_session_sequence=max_seq,
        )

    def reassign_scheduled_targets(
        self,
        from_session_key: str,
        to_session_key: str,
    ) -> int:
        """Move any ``gateway_scheduled_targets`` rows off one session onto an unlocked session."""

        if from_session_key == to_session_key:
            return 0
        bind = self._dialect.bind
        now = utc_now_iso()
        with _RepositoryTransaction(self) as transaction:
            with self._connect() as conn:
                target = conn.execute(
                    f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind}",
                    (to_session_key,),
                ).fetchone()
                if target is None:
                    raise ValueError(f"Replacement session {to_session_key!r} does not exist.")
                if target["saved_knowledge_page"] is not None:
                    raise SavedAskSessionLockedError(
                        "Scheduled targets cannot be moved onto a locked saved Ask thread.",
                        saved_knowledge_page=str(target["saved_knowledge_page"]),
                    )
                cursor = conn.execute(
                    f"""
                    UPDATE gateway_scheduled_targets
                    SET session_key = {bind},
                        origin_session_key = COALESCE(origin_session_key, session_key),
                        updated_at = {bind}
                    WHERE session_key = {bind}
                    """,
                    (to_session_key, now, from_session_key),
                )
                moved = int(cursor.rowcount or 0)
            transaction.commit()
        return moved

    def set_session_parallel(
        self, session_key: str, *, conversation_id: str, parallel_thread: bool
    ) -> ParallelSettingOutcome:
        """Save a thread's Run concurrently setting unless a request is open in it.

        One conditional UPDATE checks the expected conversation and the open
        request and writes only the setting, so it never overwrites a
        conversation switch or another write's ``last_task_id``, and a request
        admitted at the same time either sees the new value or makes this
        change wait for its reply (``ParallelSettingOutcome``). ``updated_at``
        stays: the sidebar orders threads by activity, and changing a setting
        is not activity. A second read only explains a refusal.
        """

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_sessions
                SET parallel_thread = {bind}
                WHERE session_key = {bind}
                  AND conversation_id = {bind}
                  AND status = 'active'
                  AND saved_knowledge_page IS NULL
                  AND NOT EXISTS (
                      SELECT 1 FROM gateway_requests r
                      WHERE r.session_key = gateway_sessions.session_key
                        AND COALESCE(r.conversation_id, '') = gateway_sessions.conversation_id
                        AND r.run_state = {bind}
                  )
                """,
                (1 if parallel_thread else 0, session_key, conversation_id, RUN_STATE_RUNNING),
            )
            conn.commit()
            if cursor.rowcount > 0:
                return ParallelSettingOutcome.SAVED
            row = conn.execute(
                f"SELECT conversation_id, status FROM gateway_sessions WHERE session_key = {bind}",
                (session_key,),
            ).fetchone()
        current = dict(row) if row else None
        if current is None or current["status"] != "active":
            return ParallelSettingOutcome.NOT_FOUND
        if current["conversation_id"] != conversation_id:
            return ParallelSettingOutcome.CONVERSATION_CHANGED
        return ParallelSettingOutcome.REQUEST_OPEN

    # Thread placement (Web Chat's Pin, Snooze, Dismiss and Restore). Each is
    # one UPDATE of an active thread that leaves ``updated_at`` alone: the
    # list orders threads by activity, and placing one is not activity.
    # Pin and the snooze/dismiss columns are separate, so a pinned thread that
    # is snoozed goes back to Pinned when it wakes, and two devices changing
    # different things do not overwrite each other.

    def set_session_pinned(self, session_key: str, *, pinned: bool) -> bool:
        """Pin or unpin an active thread; pinning also brings it back from snooze or dismiss."""

        bind = self._dialect.bind
        clear_hidden = ", hidden_as = NULL, hidden_until = NULL, hidden_at_sequence = NULL" if pinned else ""
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_sessions SET pinned = {bind}{clear_hidden}
                WHERE session_key = {bind} AND status = 'active' AND saved_knowledge_page IS NULL
                """,
                (1 if pinned else 0, session_key),
            )
            conn.commit()
            return cursor.rowcount > 0

    def set_session_hidden(
        self,
        session_key: str,
        *,
        hidden_as: ThreadHiddenAs,
        hidden_until: Optional[str],
        seen_sequence: int,
    ) -> bool:
        """Snooze or dismiss an active thread as of the last message the person saw.

        ``seen_sequence`` is the thread's last session sequence the person's
        page showed. The store keeps the smaller of it and the thread's
        current last sequence, in the same statement, so a message that
        arrived while the person was choosing brings the thread straight
        back instead of being hidden with it.
        """

        hidden_as = ThreadHiddenAs(hidden_as)
        if hidden_as is ThreadHiddenAs.SNOOZED and not hidden_until:
            raise ValueError("A snoozed thread needs the time it wakes.")
        if hidden_as is ThreadHiddenAs.DISMISSED:
            # A dismissed thread comes back on a new message, never at a time.
            hidden_until = None
        bind = self._dialect.bind
        current = """COALESCE((
            SELECT q.last_session_sequence FROM gateway_transcript_session_sequences q
            WHERE q.session_key = gateway_sessions.session_key
        ), 0)"""
        seen = max(0, int(seen_sequence))
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_sessions
                SET hidden_as = {bind},
                    hidden_until = {bind},
                    hidden_at_sequence = CASE WHEN {bind} < {current} THEN {bind} ELSE {current} END
                WHERE session_key = {bind} AND status = 'active' AND saved_knowledge_page IS NULL
                """,
                (hidden_as.value, hidden_until, seen, seen, session_key),
            )
            conn.commit()
            return cursor.rowcount > 0

    def get_session_placement(self, session_key: str) -> Optional[ThreadPlacementRecord]:
        """Where an active thread sits now, with the values the woke rule needs; ``None`` when not active."""

        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT
                    s.session_key,
                    s.hidden_as,
                    s.hidden_until,
                    s.hidden_at_sequence,
                    COALESCE(q.last_session_sequence, 0) AS last_sequence,
                    CASE WHEN s.hidden_as = {bind} THEN {_team_posted_after_hiding_sql(bind)}
                    ELSE FALSE END AS team_posted_after_hiding
                FROM gateway_sessions s
                LEFT JOIN gateway_transcript_session_sequences q ON q.session_key = s.session_key
                WHERE s.session_key = {bind} AND s.status = 'active'
                """,
                (ThreadHiddenAs.SNOOZED.value, *_TEAM_POSTED_PARAMS, session_key),
            ).fetchone()
        if row is None:
            return None
        values = dict(row)
        return ThreadPlacementRecord(
            session_key=str(values["session_key"]),
            hidden_as=values["hidden_as"],
            hidden_until=values["hidden_until"],
            hidden_at_sequence=values["hidden_at_sequence"],
            last_sequence=int(values["last_sequence"] or 0),
            team_posted_after_hiding=bool(values["team_posted_after_hiding"]),
        )

    def clear_session_hidden(self, session_key: str, *, only_if: Optional[ThreadPlacementRecord] = None) -> bool:
        """Bring an active thread back from snooze or dismiss, which also clears its Woke mark.

        With ``only_if`` it clears only while the thread's stored placement
        still equals that read (a compare-and-set): a snooze or dismiss saved
        since, from another device, is kept. A missing value is compared as
        ``IS NULL`` rather than bound, so the statement is the same on SQLite
        and PostgreSQL and a row with an empty value can still be cleared.
        """

        bind = self._dialect.bind
        conditions = ""
        params: list[Any] = [session_key]
        if only_if is not None:
            for column, value in (
                ("hidden_as", only_if.hidden_as),
                ("hidden_until", only_if.hidden_until),
                ("hidden_at_sequence", only_if.hidden_at_sequence),
            ):
                if value is None:
                    conditions += f" AND {column} IS NULL"
                else:
                    conditions += f" AND {column} = {bind}"
                    params.append(value)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_sessions
                SET hidden_as = NULL, hidden_until = NULL, hidden_at_sequence = NULL
                WHERE session_key = {bind} AND status = 'active' AND saved_knowledge_page IS NULL{conditions}
                """,
                tuple(params),
            )
            conn.commit()
            return cursor.rowcount > 0

    def set_active_session_for_channel(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        session_key: str,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_channel_sessions (channel_name, user_id, chat_id, thread_id, session_key, updated_at)
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(channel_name, user_id, chat_id, thread_id) DO UPDATE SET
                    session_key = excluded.session_key,
                    updated_at = excluded.updated_at
                """,
                (
                    channel_name,
                    user_id,
                    chat_id,
                    thread_id or "",
                    session_key,
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def set_active_session_for_channel_if_unset(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: Optional[str] = None,
        session_key: str,
    ) -> str:
        """Make the session its chat's current one only when the chat has none; return the chat's current session key.

        A team import restores the session that was current when the team was
        exported. A chat that already has a current session in this instance
        keeps it: the person may have used the instance since an earlier batch.
        """

        bind = self._dialect.bind
        route = (channel_name, user_id, chat_id, thread_id or "")
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_channel_sessions (channel_name, user_id, chat_id, thread_id, session_key, updated_at)
                VALUES ({bind}, {bind}, {bind}, {bind}, {bind}, {bind})
                ON CONFLICT(channel_name, user_id, chat_id, thread_id) DO NOTHING
                """,
                (*route, session_key, utc_now_iso()),
            )
            row = conn.execute(
                f"""
                SELECT session_key
                FROM gateway_channel_sessions
                WHERE channel_name = {bind} AND user_id = {bind} AND chat_id = {bind} AND thread_id = {bind}
                """,
                route,
            ).fetchone()
            conn.commit()
        return str(row["session_key"])

    def get_active_session_for_channel(
        self,
        *,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: Optional[str] = None,
    ) -> Optional[SessionRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT session_key
                FROM gateway_channel_sessions
                WHERE channel_name = {self._dialect.bind} AND user_id = {self._dialect.bind} AND chat_id = {self._dialect.bind} AND thread_id = {self._dialect.bind}
                """,
                (channel_name, user_id, chat_id, thread_id or ""),
            ).fetchone()
        if not row:
            return None
        return self.get_session(row["session_key"])

    def record_request(
        self,
        *,
        correlation_id: str,
        session_key: str,
        request_kind: str,
        request_text: str,
        conversation_id: Optional[str],
        followup_to_task_id: Optional[str],
        status: str = "pending",
        owner_canonical_user_id: Optional[str] = None,
        active_task_id: Optional[str] = None,
        run_state: Optional[str] = None,
        original_message_id: Optional[str] = None,
    ) -> None:
        created_at = utc_now_iso()
        owner = owner_canonical_user_id
        if owner is None:
            session = self.get_session(session_key)
            owner = session.owner_canonical_user_id if session else None
        bind = self._dialect.bind
        try:
            with self._connect() as conn:
                conn.execute(
                    f"""
                    INSERT INTO gateway_requests
                    (
                        correlation_id, session_key, request_kind, request_text, conversation_id,
                        followup_to_task_id, owner_canonical_user_id, created_at, status,
                        active_task_id, run_state, original_message_id
                    )
                    VALUES ({", ".join([bind] * 12)})
                    ON CONFLICT(correlation_id) DO UPDATE SET
                        session_key = excluded.session_key,
                        request_kind = excluded.request_kind,
                        request_text = excluded.request_text,
                        conversation_id = excluded.conversation_id,
                        followup_to_task_id = excluded.followup_to_task_id,
                        owner_canonical_user_id = excluded.owner_canonical_user_id,
                        created_at = excluded.created_at,
                        status = excluded.status,
                        active_task_id = COALESCE(excluded.active_task_id, gateway_requests.active_task_id),
                        run_state = COALESCE(excluded.run_state, gateway_requests.run_state),
                        original_message_id = COALESCE(excluded.original_message_id, gateway_requests.original_message_id)
                    """,
                    (
                        correlation_id,
                        session_key,
                        request_kind,
                        request_text,
                        conversation_id,
                        followup_to_task_id,
                        owner,
                        created_at,
                        status,
                        active_task_id,
                        run_state,
                        original_message_id,
                    ),
                )
                conn.commit()
        except Exception as exc:
            # Only the running-thread index can refuse this write (the
            # correlation id conflict is an update), so a refused running
            # admission means the thread already has its request.
            if run_state == RUN_STATE_RUNNING and self._is_integrity_error(exc):
                raise ThreadRequestRunning(session_key, conversation_id) from exc
            raise

    def get_request(self, correlation_id: str) -> Optional[RequestRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT correlation_id, session_key, request_kind, request_text, conversation_id,
                       followup_to_task_id, created_at, status, owner_canonical_user_id,
                       active_task_id, run_state, original_message_id
                FROM gateway_requests
                WHERE correlation_id = {self._dialect.bind}
                """,
                (correlation_id,),
            ).fetchone()
        if not row:
            return None
        return RequestRecord(**dict(row))

    def get_request_by_task_id(self, active_task_id: str) -> Optional[RequestRecord]:
        if not active_task_id:
            return None
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT correlation_id, session_key, request_kind, request_text, conversation_id,
                       followup_to_task_id, created_at, status, owner_canonical_user_id,
                       active_task_id, run_state, original_message_id
                FROM gateway_requests
                WHERE active_task_id = {self._dialect.bind}
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (active_task_id,),
            ).fetchone()
        if not row:
            return None
        return RequestRecord(**dict(row))

    def get_request_terminal_result_message_id(
        self,
        *,
        active_task_id: str,
    ) -> Optional[str]:
        """Read-only lookup of the winning terminal ``task.result`` message_id for ``active_task_id`` (C13)."""

        if not active_task_id:
            return None
        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT answered_message_id
                FROM gateway_requests
                WHERE active_task_id = {bind}
                  AND answered_message_id IS NOT NULL
                LIMIT 1
                """,
                (active_task_id,),
            ).fetchone()
        if row is None or row["answered_message_id"] is None:
            return None
        return str(row["answered_message_id"])

    def claim_request_terminal_result(
        self,
        *,
        active_task_id: str,
        message_id: str,
        answered_at: str,
    ) -> tuple[bool, Optional[str]]:
        """Atomically record the first terminal ``task.result`` delivered for ``active_task_id`` (C01/C13/C16).

        Returns ``(True, message_id)`` when this call claimed the root task's terminal answer
        OR when ``message_id`` already holds the claim (idempotent for JetStream redelivery of
        the same frame after a handler error or crash before replay recording; C13).
        Returns ``(False, existing_message_id)`` when a *different* terminal ``message_id`` already
        claimed any row for ``active_task_id`` (C16).
        """

        if not active_task_id:
            return True, message_id
        bind = self._dialect.bind
        with self._connect() as conn:
            if not isinstance(conn, _BorrowedConnection):
                conn.begin_write()  # type: ignore[attr-defined]
            if self._dialect is POSTGRES:
                conn.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"gateway_request_terminal_result:{active_task_id}",),
                )
            existing = conn.execute(
                f"""
                SELECT answered_message_id
                FROM gateway_requests
                WHERE active_task_id = {bind}
                  AND answered_message_id IS NOT NULL
                LIMIT 1
                """,
                (active_task_id,),
            ).fetchone()
            if existing is not None and existing["answered_message_id"] is not None:
                existing_id = str(existing["answered_message_id"])
                conn.commit()
                if existing_id == message_id:
                    return True, message_id
                return False, existing_id
            cursor = conn.execute(
                f"""
                UPDATE gateway_requests
                SET answered_message_id = {bind},
                    answered_at = {bind}
                WHERE active_task_id = {bind}
                  AND answered_message_id IS NULL
                  AND NOT EXISTS (
                      SELECT 1
                      FROM gateway_requests
                      WHERE active_task_id = {bind}
                        AND answered_message_id IS NOT NULL
                        AND answered_message_id != {bind}
                  )
                """,
                (message_id, answered_at, active_task_id, active_task_id, message_id),
            )
            if cursor.rowcount > 0:
                conn.commit()
                return True, message_id
            existing_after = conn.execute(
                f"""
                SELECT answered_message_id
                FROM gateway_requests
                WHERE active_task_id = {bind}
                  AND answered_message_id IS NOT NULL
                LIMIT 1
                """,
                (active_task_id,),
            ).fetchone()
            conn.commit()
            if existing_after is None or existing_after["answered_message_id"] is None:
                # No request row exists for active_task_id; allow delivery normally.
                return True, message_id
            existing_id = str(existing_after["answered_message_id"])
            if existing_id == message_id:
                return True, message_id
            return False, existing_id

    def get_running_request(
        self,
        *,
        session_key: str,
        conversation_id: Optional[str],
    ) -> Optional[RequestRecord]:
        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT correlation_id, session_key, request_kind, request_text, conversation_id,
                       followup_to_task_id, created_at, status, owner_canonical_user_id,
                       active_task_id, run_state, original_message_id
                FROM gateway_requests
                WHERE session_key = {bind}
                  AND COALESCE(conversation_id, '') = {bind}
                  AND run_state = {bind}
                """,
                (session_key, conversation_id or "", RUN_STATE_RUNNING),
            ).fetchone()
        return RequestRecord(**dict(row)) if row else None

    def finish_request(self, correlation_id: str) -> bool:
        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_requests SET run_state = {bind}
                WHERE correlation_id = {bind} AND run_state = {bind}
                """,
                (RUN_STATE_FINISHED, correlation_id, RUN_STATE_RUNNING),
            )
            conn.commit()
            return cursor.rowcount > 0

    def lock_request_for_update(self, correlation_id: str) -> None:
        """Lock ``gateway_requests`` first inside an active multi-table transaction.

        PostgreSQL executes ``SELECT 1 FROM gateway_requests WHERE correlation_id = %s FOR UPDATE``
        (without modifying ``run_state``) before ``append_transcript_message`` locks
        ``gateway_sessions FOR UPDATE``, preserving the ``gateway_requests -> gateway_sessions``
        lock order shared with ``record_request_agent`` and history clean-up. SQLite takes
        ``BEGIN IMMEDIATE`` up front when the connection is not yet in a transaction.
        """

        if not correlation_id:
            return
        with self._connect() as conn:
            if self._dialect is POSTGRES:
                conn.execute(
                    f"SELECT 1 FROM gateway_requests WHERE correlation_id = {self._dialect.bind} FOR UPDATE",
                    (correlation_id,),
                ).fetchone()
            elif not getattr(conn, "in_transaction", False):
                conn.begin_write()

    def record_request_agent(self, *, active_task_id: str, agent_type: str, lead: bool) -> Optional[str]:
        """Record that ``agent_type`` worked on the person's request of ``active_task_id`` (Web Chat's agent trail).

        The session key of the thread whose trail changed, or None when nothing changed: the type was already
        recorded, or the id names no request of this gateway. Raises
        ``ValueError`` for an agent type the stored list could not be read back with, before writing. A plain read
        decides first, so an id that changes nothing never takes the write lock.
        """

        agent = trail_agent(agent_type, lead)
        with self._connect() as conn:
            if not would_record(conn, self._dialect, active_task_id=active_task_id, agent=agent):
                return None
        with self._connect() as conn:
            if not isinstance(conn, _BorrowedConnection):
                conn.begin_write()  # reads then writes: take the write lock first
            session_key = record_request_agent(
                conn, self._dialect, active_task_id=active_task_id, agent=agent,
                logger=self._logger, now=utc_now_iso(),
            )
            conn.commit()
        return session_key

    def hold_guidance(self, record: HeldGuidanceRecord) -> None:
        values = asdict(record)
        bind = self._dialect.bind
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO gateway_held_guidance ({', '.join(values)}) VALUES ({', '.join([bind] * len(values))})",
                tuple(values.values()),
            )
            conn.commit()

    def list_held_guidance(self) -> list[HeldGuidanceRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM gateway_held_guidance ORDER BY created_at ASC, correlation_id ASC"
            ).fetchall()
        return [HeldGuidanceRecord(**dict(row)) for row in rows]

    def get_held_guidance(self, correlation_id: str) -> Optional[HeldGuidanceRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM gateway_held_guidance WHERE correlation_id = {self._dialect.bind}",
                (correlation_id,),
            ).fetchone()
        return HeldGuidanceRecord(**dict(row)) if row else None

    def release_held_guidance(self, correlation_id: str, *, status: str) -> bool:
        """Delete the held copy and record the outcome together; only one caller wins."""

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"DELETE FROM gateway_held_guidance WHERE correlation_id = {bind}",
                (correlation_id,),
            )
            released = cursor.rowcount > 0
            if released:
                conn.execute(
                    f"UPDATE gateway_requests SET status = {bind} WHERE correlation_id = {bind}",
                    (status, correlation_id),
                )
            conn.commit()
        return released

    def update_request_status(self, correlation_id: str, status: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"UPDATE gateway_requests SET status = {self._dialect.bind} WHERE correlation_id = {self._dialect.bind}",
                (status, correlation_id),
            )
            conn.commit()

    def update_request_coordination(
        self,
        correlation_id: str,
        *,
        status: str,
        active_task_id: str,
    ) -> None:
        """Atomically bind a gateway request to its current runtime task and state.

        A request with a run state (running or finished) changes only for the
        task it already names, so a delegated task's setup page or steering
        reply never moves it: the person's guidance, its signed context and its
        files stay on the request's own task
        (tests/test_guidance_files_after_setup_page.py). Rows without a run
        state (controls, guidance rows) follow the task given.
        """

        normalized_task_id = str(active_task_id or "").strip()
        if not normalized_task_id:
            raise ValueError("active_task_id must not be empty")
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE gateway_requests
                   SET status = {self._dialect.bind}, active_task_id = {self._dialect.bind}
                 WHERE correlation_id = {self._dialect.bind}
                   AND (run_state IS NULL OR active_task_id = {self._dialect.bind})
                """,
                (status, normalized_task_id, correlation_id, normalized_task_id),
            )
            conn.commit()

    def record_credential_collection(self, record: CredentialCollectionRecord) -> None:
        values = asdict(record)
        values["continue_task"] = int(record.continue_task)
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO gateway_credential_collections ({','.join(values)}) VALUES ({','.join([self._dialect.bind] * len(values))})",
                tuple(values.values()),
            )
            conn.commit()

    def list_credential_collections(self) -> list[CredentialCollectionRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM gateway_credential_collections ORDER BY credential_request_id").fetchall()
        return [CredentialCollectionRecord(**{**dict(row), "continue_task": bool(row["continue_task"])}) for row in rows]

    def remove_credential_collection(self, credential_request_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM gateway_credential_collections WHERE credential_request_id={self._dialect.bind}",
                (credential_request_id,),
            )
            conn.commit()

    def record_credential_waiter(self, record: CredentialCollectionWaiterRecord) -> None:
        values = asdict(record)
        values["continue_task"] = int(record.continue_task)
        cols = ",".join(values)
        binds = ",".join([self._dialect.bind] * len(values))
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO gateway_credential_waiters ({cols}) VALUES ({binds}) "
                "ON CONFLICT (waiter_credential_request_id) DO UPDATE SET "
                f"primary_credential_request_id = EXCLUDED.primary_credential_request_id, "
                f"dedupe_key = EXCLUDED.dedupe_key, "
                f"deadline_at_utc = EXCLUDED.deadline_at_utc",
                tuple(values.values()),
            )
            conn.commit()

    def get_credential_waiter(
        self, waiter_credential_request_id: str
    ) -> CredentialCollectionWaiterRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM gateway_credential_waiters "
                f"WHERE waiter_credential_request_id = {self._dialect.bind}",
                (waiter_credential_request_id,),
            ).fetchone()
        if row is None:
            return None
        return CredentialCollectionWaiterRecord(
            **{**dict(row), "continue_task": bool(row["continue_task"])}
        )

    def list_credential_waiters(
        self, primary_credential_request_id: str | None = None
    ) -> list[CredentialCollectionWaiterRecord]:
        with self._connect() as conn:
            if primary_credential_request_id is not None:
                rows = conn.execute(
                    f"SELECT * FROM gateway_credential_waiters "
                    f"WHERE primary_credential_request_id = {self._dialect.bind} "
                    "ORDER BY created_at_utc, waiter_credential_request_id",
                    (primary_credential_request_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM gateway_credential_waiters "
                    "ORDER BY created_at_utc, waiter_credential_request_id"
                ).fetchall()
        return [
            CredentialCollectionWaiterRecord(
                **{**dict(row), "continue_task": bool(row["continue_task"])}
            )
            for row in rows
        ]

    def remove_credential_waiter(self, waiter_credential_request_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM gateway_credential_waiters "
                f"WHERE waiter_credential_request_id = {self._dialect.bind}",
                (waiter_credential_request_id,),
            )
            conn.commit()

    def remove_credential_waiters_for_primary(self, primary_credential_request_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"DELETE FROM gateway_credential_waiters "
                f"WHERE primary_credential_request_id = {self._dialect.bind}",
                (primary_credential_request_id,),
            )
            conn.commit()

    def record_tool_setup(self, record: ToolSetupRecord) -> None:
        # Values by column name, so the record's field order never matters.
        values = tuple(getattr(record, column) for column in _TOOL_SETUP_COLUMN_NAMES)
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO gateway_tool_setups ({_TOOL_SETUP_COLUMNS}) "
                f"VALUES ({', '.join([self._dialect.bind] * len(values))})",
                values,
            )
            conn.commit()

    def get_tool_setup(self, setup_request_id: str) -> Optional[ToolSetupRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_TOOL_SETUP_COLUMNS} FROM gateway_tool_setups WHERE setup_request_id = {self._dialect.bind}",
                (setup_request_id,),
            ).fetchone()
        return ToolSetupRecord(**dict(row)) if row is not None else None

    def finish_tool_setup(self, setup_request_id: str, *, status: str, result_json: str) -> bool:
        """End a waiting page and keep its unsent result in the same conditional update (one result per page)."""

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_tool_setups
                   SET status = {bind}, finished_at = {bind}, result_json = {bind}, result_state = {bind}
                 WHERE setup_request_id = {bind} AND status = {bind}
                """,
                (status, utc_now_iso(), result_json, TOOL_SETUP_RESULT_UNSENT, setup_request_id, TOOL_SETUP_STATUS_WAITING),
            )
            conn.commit()
            return cursor.rowcount > 0

    def list_tool_setups(
        self,
        *,
        status: Optional[str] = None,
        person_id: Optional[str] = None,
        tool_id: Optional[str] = None,
        parent_task_id: Optional[str] = None,
    ) -> list[ToolSetupRecord]:
        filters = {
            "status": status,
            "person_id": person_id,
            "tool_id": tool_id,
            "parent_task_id": parent_task_id,
        }
        chosen = [(column, value) for column, value in filters.items() if value is not None]
        where = " AND ".join(f"{column} = {self._dialect.bind}" for column, _value in chosen)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_TOOL_SETUP_COLUMNS}
                FROM gateway_tool_setups
                {"WHERE " + where if where else ""}
                ORDER BY created_at ASC
                """,
                tuple(value for _column, value in chosen),
            ).fetchall()
        return [ToolSetupRecord(**dict(row)) for row in rows]

    def list_unsent_tool_setup_results(self) -> list[ToolSetupRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_TOOL_SETUP_COLUMNS}
                FROM gateway_tool_setups
                WHERE result_state = {self._dialect.bind}
                ORDER BY finished_at ASC, setup_request_id ASC
                """,
                (TOOL_SETUP_RESULT_UNSENT,),
            ).fetchall()
        return [ToolSetupRecord(**dict(row)) for row in rows]

    def mark_tool_setup_result(self, setup_request_id: str, *, state: str) -> bool:
        """Move an unsent result to ``state`` and drop its kept copy; only the first caller gets True.

        The copy (with the person's account name) is needed only until it is
        sent; a crash before this update leaves the row unsent with its copy,
        so it can still be sent again.
        """

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE gateway_tool_setups SET result_state = {bind}, result_json = NULL "
                f"WHERE setup_request_id = {bind} AND result_state = {bind}",
                (state, setup_request_id, TOOL_SETUP_RESULT_UNSENT),
            )
            conn.commit()
            return cursor.rowcount > 0

    def list_requests_for_session(
        self, session_key: str, *, limit: int = 5
    ) -> list[RequestRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT correlation_id, session_key, request_kind, request_text, conversation_id,
                       followup_to_task_id, created_at, status, owner_canonical_user_id,
                       active_task_id, run_state, original_message_id
                FROM gateway_requests
                WHERE session_key = {self._dialect.bind}
                ORDER BY created_at DESC
                LIMIT {self._dialect.bind}
                """,
                (session_key, limit),
            ).fetchall()
        return [RequestRecord(**dict(row)) for row in rows]

    def add_deferred_delivery(
        self,
        *,
        session_key: str,
        origin_kind: str,
        payload: dict[str, Any],
        rendered_text: str,
        available_after: str,
        correlation_id: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> str:
        delivery_id = new_id("delivery")
        owner = owner_canonical_user_id
        if owner is None:
            session = self.get_session(session_key)
            owner = session.owner_canonical_user_id if session else None
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_deliveries
                (delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text,
                 available_after, status, owner_canonical_user_id, created_at, delivered_at)
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, 'pending', {self._dialect.bind}, {self._dialect.bind}, NULL)
                """,
                (
                    delivery_id,
                    correlation_id,
                    session_key,
                    origin_kind,
                    json.dumps(payload),
                    rendered_text,
                    available_after,
                    owner,
                    utc_now_iso(),
                ),
            )
            conn.commit()
        return delivery_id

    def get_due_deliveries(self, now_iso: Optional[str] = None) -> list[DeliveryRecord]:
        threshold = now_iso or utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text,
                       available_after, status, created_at, delivered_at, owner_canonical_user_id
                FROM gateway_deliveries
                WHERE status = 'pending' AND available_after <= {self._dialect.bind}
                ORDER BY available_after ASC, created_at ASC
                """,
                (threshold,),
            ).fetchall()
        return [DeliveryRecord(**dict(row)) for row in rows]

    def mark_delivery_delivered(self, delivery_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE gateway_deliveries
                SET status = 'delivered', delivered_at = {self._dialect.bind}
                WHERE delivery_id = {self._dialect.bind}
                """,
                (utc_now_iso(), delivery_id),
            )
            conn.commit()

    def list_pending_deliveries(
        self, session_key: Optional[str] = None
    ) -> list[DeliveryRecord]:
        query = """
            SELECT delivery_id, correlation_id, session_key, origin_kind, payload_json, rendered_text,
                   available_after, status, created_at, delivered_at, owner_canonical_user_id
            FROM gateway_deliveries
            WHERE status = 'pending'
        """
        params: list[Any] = []
        if session_key:
            query += f" AND session_key = {self._dialect.bind}"
            params.append(session_key)
        query += " ORDER BY available_after ASC, created_at ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [DeliveryRecord(**dict(row)) for row in rows]

    def upsert_attachment(
        self,
        *,
        attachment_id: str,
        session_key: str,
        conversation_id: Optional[str],
        correlation_id: Optional[str],
        filename: str,
        content_type: str,
        kind: str,
        size_bytes: int,
        sha256: str,
        local_path: str,
        nats_bucket: Optional[str] = None,
        nats_object_name: Optional[str] = None,
        expires_at: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
    ) -> None:
        created_at = utc_now_iso()
        owner = owner_canonical_user_id
        if owner is None:
            session = self.get_session(session_key)
            owner = session.owner_canonical_user_id if session else None
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_attachments
                (attachment_id, session_key, conversation_id, correlation_id, filename, content_type, kind,
                 size_bytes, sha256, local_path, nats_bucket, nats_object_name, owner_canonical_user_id, created_at, expires_at)
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(attachment_id) DO UPDATE SET
                    session_key = excluded.session_key,
                    conversation_id = excluded.conversation_id,
                    correlation_id = excluded.correlation_id,
                    filename = excluded.filename,
                    content_type = excluded.content_type,
                    kind = excluded.kind,
                    size_bytes = excluded.size_bytes,
                    sha256 = excluded.sha256,
                    local_path = excluded.local_path,
                    nats_bucket = excluded.nats_bucket,
                    nats_object_name = excluded.nats_object_name,
                    owner_canonical_user_id = excluded.owner_canonical_user_id,
                    expires_at = excluded.expires_at
                """,
                (
                    attachment_id,
                    session_key,
                    conversation_id,
                    correlation_id,
                    filename,
                    content_type,
                    kind,
                    int(size_bytes),
                    sha256,
                    local_path,
                    nats_bucket,
                    nats_object_name,
                    owner,
                    created_at,
                    expires_at,
                ),
            )
            conn.commit()

    def get_attachment(self, attachment_id: str) -> Optional[AttachmentRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT attachment_id, session_key, conversation_id, correlation_id, filename, content_type, kind,
                       size_bytes, sha256, local_path, nats_bucket, nats_object_name, created_at, expires_at,
                       owner_canonical_user_id
                FROM gateway_attachments
                WHERE attachment_id = {self._dialect.bind}
                """,
                (attachment_id,),
            ).fetchone()
        if not row:
            return None
        return AttachmentRecord(**dict(row))

    def delete_uploads_created_before(self, cutoff: str, *, uploads_dir: str, limit: int) -> tuple[str, ...]:
        """Delete up to ``limit`` upload records created before ``cutoff``, oldest first.

        The same table holds outgoing files in people's scratch folders.
        Match the uploads folder before deletion, with a trailing slash to
        exclude sibling folders. A literal substring comparison treats SQL
        wildcard characters in folder names as ordinary characters.

        Returns their files' paths for the caller to remove (the upload
        cleanup, ``assistant_gateway.upload_retention``): the record goes first,
        so a file that cannot be removed is left without a record, never a
        record without its file.
        """

        bind = self._dialect.bind
        prefix = uploads_dir.rstrip("/") + "/"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                DELETE FROM gateway_attachments
                WHERE attachment_id IN (
                    SELECT attachment_id FROM gateway_attachments
                    WHERE created_at < {bind}
                      AND substr(local_path, 1, {bind}) = {bind}
                    ORDER BY created_at
                    LIMIT {bind}
                )
                RETURNING local_path
                """,
                (cutoff, len(prefix), prefix, int(limit)),
            ).fetchall()
            conn.commit()
        return tuple(str(row[0] or "") for row in rows)

    def delete_attachment(self, attachment_id: str) -> bool:
        """Delete one attachment record (its file is left alone); False when there is none."""

        bind = self._dialect.bind
        with self._connect() as conn:
            deleted = conn.execute(
                f"DELETE FROM gateway_attachments WHERE attachment_id = {bind}", (attachment_id,)
            ).rowcount
            conn.commit()
        return bool(deleted)

    def chat_text_bytes_by_owner(self) -> dict[str, int]:
        """Bytes of each person's chat text kept here, by owner: transcripts, requests and deliveries.

        For people's storage notices (``assistant_gateway.storage_usage``).
        One aggregate per table, so no row is loaded; the byte size comes from
        the database (``SqlDialect.text_bytes``), which on SQLite reads each
        value once. Requests and deliveries without an owner are left out.
        """

        def text_bytes(*columns: str) -> str:
            return " + ".join(self._dialect.text_bytes(column) for column in columns)

        owned = "owner_canonical_user_id IS NOT NULL AND owner_canonical_user_id <> ''"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT owner, SUM(stored) FROM (
                    SELECT owner_canonical_user_id AS owner, SUM({text_bytes("content")}) AS stored
                    FROM gateway_transcript_messages GROUP BY owner_canonical_user_id
                    UNION ALL
                    SELECT owner_canonical_user_id, SUM({text_bytes("request_text")})
                    FROM gateway_requests WHERE {owned} GROUP BY owner_canonical_user_id
                    UNION ALL
                    SELECT owner_canonical_user_id, SUM({text_bytes("rendered_text", "payload_json")})
                    FROM gateway_deliveries WHERE {owned} GROUP BY owner_canonical_user_id
                ) AS chat_text GROUP BY owner
                """
            ).fetchall()
        return {str(row[0]): int(row[1] or 0) for row in rows if row[0]}

    def upload_bytes_by_owner(self, *, uploads_dir: str) -> dict[str, int]:
        """Bytes of the chat uploads each person sent that are still kept in ``uploads_dir``.

        Read from the recorded sizes. The same table records copies of files
        sent to people in their own scratch folders; those are in the person's
        folder, which is counted on its own, so only paths under the uploads
        folder count (matched as in ``delete_uploads_created_before``).
        """

        bind = self._dialect.bind
        prefix = uploads_dir.rstrip("/") + "/"
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT owner_canonical_user_id, SUM(size_bytes) FROM gateway_attachments
                WHERE owner_canonical_user_id IS NOT NULL AND substr(local_path, 1, {bind}) = {bind}
                GROUP BY owner_canonical_user_id
                """,
                (len(prefix), prefix),
            ).fetchall()
        return {str(row[0]): int(row[1] or 0) for row in rows if row[0]}

    def update_attachment_nats_ref(
        self,
        *,
        attachment_id: str,
        nats_bucket: str,
        nats_object_name: str,
    ) -> Optional[AttachmentRecord]:
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE gateway_attachments
                SET nats_bucket = {self._dialect.bind}, nats_object_name = {self._dialect.bind}
                WHERE attachment_id = {self._dialect.bind}
                """,
                (nats_bucket, nats_object_name, attachment_id),
            )
            conn.commit()
        return self.get_attachment(attachment_id)

    # Agent questions to people (``gateway_questions``). Every change of a
    # question's status is conditional on it still being open, so exactly one
    # outcome takes each question: an answer, its expiry, its request ending,
    # or a newer question of its own task.
    _QUESTION_COLUMNS = (
        "task_query_id, session_key, correlation_id, parent_task_id, conversation_id, "
        "owner_canonical_user_id, query_text, query_payload_json, created_at, queued_at, "
        "shown_at, status, closed_at, asking_agent_id, asking_agent_role"
    )

    def _question_rows(
        self, conn: Any, where: str, params: Sequence[Any]
    ) -> list[PendingQueryRecord]:
        rows = conn.execute(
            f"SELECT {self._QUESTION_COLUMNS} FROM gateway_questions WHERE {where} "
            "ORDER BY queued_at, task_query_id",
            tuple(params),
        ).fetchall()
        return [PendingQueryRecord(**dict(row)) for row in rows]

    def add_pending_query(
        self,
        *,
        session_key: str,
        correlation_id: str,
        task_query_id: str,
        parent_task_id: Optional[str],
        conversation_id: Optional[str],
        query_text: str,
        query_payload_json: Optional[str] = None,
        owner_canonical_user_id: Optional[str] = None,
        asking_agent_id: Optional[str] = None,
        asking_agent_role: Optional[str] = None,
    ) -> PendingQueryAdded:
        """Keep one arriving question behind the session's earlier open ones.

        The same question arriving again (a redelivered message) changes
        nothing, so an answered question is never reopened by a repeat. A newer
        question of the same request and task takes the place in line of that
        task's open one: the lead waits only for a task's latest question.
        """

        bind = self._dialect.bind
        now = utc_now_iso()
        owner = owner_canonical_user_id
        if owner is None:
            session = self.get_session(session_key)
            owner = session.owner_canonical_user_id if session else None
        with self._connect() as conn:
            existing = self._question_rows(conn, f"task_query_id = {bind}", (task_query_id,))
            if existing:
                return PendingQueryAdded(stored=existing[0], created=False)
            replaced = self._question_rows(
                conn,
                f"session_key = {bind} AND correlation_id = {bind} "
                f"AND parent_task_id = {bind} AND status = {bind}",
                (session_key, correlation_id, parent_task_id, PendingQueryStatus.OPEN.value),
            )
            record = PendingQueryRecord(
                session_key=session_key,
                correlation_id=correlation_id,
                task_query_id=task_query_id,
                parent_task_id=parent_task_id,
                conversation_id=conversation_id,
                query_text=query_text,
                created_at=now,
                queued_at=replaced[0].queued_at if replaced else now,
                status=PendingQueryStatus.OPEN.value,
                query_payload_json=query_payload_json,
                owner_canonical_user_id=owner,
                asking_agent_id=asking_agent_id,
                asking_agent_role=asking_agent_role,
            )
            cursor = conn.execute(
                f"""
                INSERT INTO gateway_questions ({self._QUESTION_COLUMNS})
                VALUES ({", ".join([bind] * 15)})
                ON CONFLICT(task_query_id) DO NOTHING
                """,
                (
                    record.task_query_id,
                    record.session_key,
                    record.correlation_id,
                    record.parent_task_id,
                    record.conversation_id,
                    record.owner_canonical_user_id,
                    record.query_text,
                    record.query_payload_json,
                    record.created_at,
                    record.queued_at,
                    record.shown_at,
                    record.status,
                    record.closed_at,
                    record.asking_agent_id,
                    record.asking_agent_role,
                ),
            )
            if cursor.rowcount <= 0:
                # Another delivery of the same question was stored first.
                conn.commit()
                stored = self._question_rows(conn, f"task_query_id = {bind}", (task_query_id,))
                return PendingQueryAdded(stored=stored[0], created=False)
            for earlier in replaced:
                conn.execute(
                    f"""
                    UPDATE gateway_questions SET status = {bind}, closed_at = {bind}
                     WHERE task_query_id = {bind} AND status = {bind}
                    """,
                    (
                        PendingQueryStatus.REPLACED.value,
                        now,
                        earlier.task_query_id,
                        PendingQueryStatus.OPEN.value,
                    ),
                )
            conn.commit()
        return PendingQueryAdded(stored=record, created=True, replaced=tuple(replaced))

    def get_pending_query(self, task_query_id: str) -> Optional[PendingQueryRecord]:
        with self._connect() as conn:
            rows = self._question_rows(
                conn, f"task_query_id = {self._dialect.bind}", (task_query_id,)
            )
        return rows[0] if rows else None

    def list_open_pending_queries(self, session_key: str) -> list[PendingQueryRecord]:
        """The session's open questions, oldest place in line first."""

        bind = self._dialect.bind
        with self._connect() as conn:
            return self._question_rows(
                conn,
                f"session_key = {bind} AND status = {bind}",
                (session_key, PendingQueryStatus.OPEN.value),
            )

    def mark_pending_query_shown(self, task_query_id: str) -> bool:
        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_questions SET shown_at = {bind}
                 WHERE task_query_id = {bind} AND status = {bind} AND shown_at IS NULL
                """,
                (utc_now_iso(), task_query_id, PendingQueryStatus.OPEN.value),
            )
            conn.commit()
            return cursor.rowcount > 0

    def clear_pending_query_shown(self, task_query_id: str) -> None:
        bind = self._dialect.bind
        with self._connect() as conn:
            conn.execute(
                f"UPDATE gateway_questions SET shown_at = NULL "
                f"WHERE task_query_id = {bind} AND status = {bind}",
                (task_query_id, PendingQueryStatus.OPEN.value),
            )
            conn.commit()

    def close_pending_query(self, task_query_id: str, *, status: str) -> bool:
        """End one open question; False when something else ended it first."""

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_questions SET status = {bind}, closed_at = {bind}
                 WHERE task_query_id = {bind} AND status = {bind}
                """,
                (status, utc_now_iso(), task_query_id, PendingQueryStatus.OPEN.value),
            )
            conn.commit()
            return cursor.rowcount > 0

    def reopen_answered_pending_query(self, task_query_id: str) -> bool:
        """Open an answered question again: its answer could not be sent."""

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_questions SET status = {bind}, closed_at = NULL
                 WHERE task_query_id = {bind} AND status = {bind}
                """,
                (
                    PendingQueryStatus.OPEN.value,
                    task_query_id,
                    PendingQueryStatus.ANSWERED.value,
                ),
            )
            conn.commit()
            return cursor.rowcount > 0

    def close_open_pending_queries_for_task(
        self, *, correlation_id: str, parent_task_id: str, status: str
    ) -> list[PendingQueryRecord]:
        """End the open questions of one finished task; returns the ones this ended.

        The task is named with its request because every run of a recurring
        schedule shares the schedule's request id: one run finishing must not
        end another run's question.
        """

        bind = self._dialect.bind
        closed: list[PendingQueryRecord] = []
        with self._connect() as conn:
            for record in self._question_rows(
                conn,
                f"correlation_id = {bind} AND parent_task_id = {bind} AND status = {bind}",
                (correlation_id, parent_task_id, PendingQueryStatus.OPEN.value),
            ):
                cursor = conn.execute(
                    f"""
                    UPDATE gateway_questions SET status = {bind}, closed_at = {bind}
                     WHERE task_query_id = {bind} AND status = {bind}
                    """,
                    (status, utc_now_iso(), record.task_query_id, PendingQueryStatus.OPEN.value),
                )
                if cursor.rowcount > 0:
                    closed.append(record)
            conn.commit()
        return closed

    def expire_pending_queries(self, *, cutoff_iso: str) -> int:
        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_questions SET status = {bind}, closed_at = {bind}
                 WHERE status = {bind} AND created_at < {bind}
                """,
                (
                    PendingQueryStatus.EXPIRED.value,
                    utc_now_iso(),
                    PendingQueryStatus.OPEN.value,
                    cutoff_iso,
                ),
            )
            conn.commit()
            return int(cursor.rowcount)

    def upsert_scheduled_target(
        self,
        *,
        scheduled_job_id: str,
        session_key: str,
        conversation_id: Optional[str],
        owner_canonical_user_id: Optional[str] = None,
    ) -> None:
        now = utc_now_iso()
        owner = owner_canonical_user_id
        if owner is None:
            session = self.get_session(session_key)
            owner = session.owner_canonical_user_id if session else None
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_scheduled_targets
                (scheduled_job_id, session_key, conversation_id, owner_canonical_user_id, created_at, updated_at)
                VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(scheduled_job_id) DO UPDATE SET
                    session_key = excluded.session_key,
                    conversation_id = excluded.conversation_id,
                    owner_canonical_user_id = excluded.owner_canonical_user_id,
                    updated_at = excluded.updated_at
                """,
                (
                    scheduled_job_id,
                    session_key,
                    conversation_id,
                    owner,
                    now,
                    now,
                ),
            )
            conn.commit()

    def get_scheduled_target(
        self, scheduled_job_id: str
    ) -> Optional[ScheduledTargetRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT scheduled_job_id, session_key, conversation_id, created_at, updated_at, owner_canonical_user_id, origin_session_key
                FROM gateway_scheduled_targets
                WHERE scheduled_job_id = {self._dialect.bind}
                """,
                (scheduled_job_id,),
            ).fetchone()
        if not row:
            return None
        return ScheduledTargetRecord(**dict(row))

    def get_scheduled_target_by_conversation_id(
        self, conversation_id: str
    ) -> Optional[ScheduledTargetRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT scheduled_job_id, session_key, conversation_id, created_at, updated_at, owner_canonical_user_id, origin_session_key
                FROM gateway_scheduled_targets
                WHERE conversation_id = {self._dialect.bind}
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (conversation_id,),
            ).fetchone()
        if not row:
            return None
        return ScheduledTargetRecord(**dict(row))

    def list_scheduled_targets(
        self, *, limit: int = 10_000
    ) -> list[ScheduledTargetRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT scheduled_job_id, session_key, conversation_id, created_at, updated_at, owner_canonical_user_id, origin_session_key
                FROM gateway_scheduled_targets
                ORDER BY updated_at DESC
                LIMIT {self._dialect.bind}
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [ScheduledTargetRecord(**dict(row)) for row in rows]

    def remove_scheduled_target(self, scheduled_job_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                f"DELETE FROM gateway_scheduled_targets WHERE scheduled_job_id = {self._dialect.bind}",
                (scheduled_job_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def append_transcript_message(
        self,
        request: TranscriptAppendRequest,
    ) -> GatewayTranscriptMessage:
        """Append one message with backend-serialized session and event order."""

        existing = self.get_transcript_message_by_idempotency_key(
            request.idempotency_key
        )
        if existing is not None:
            self._logger.info(
                "event=gateway_transcript_duplicate_suppressed message_id=%s "
                "session_key=%s source_kind=%s",
                existing.message_id,
                existing.session_key,
                existing.source_kind,
            )
            return existing

        created_at = request.created_at_utc or utc_now_iso()
        with _RepositoryTransaction(self) as transaction:
            existing = self.get_transcript_message_by_idempotency_key(
                request.idempotency_key
            )
            if existing is not None:
                self._logger.info(
                    "event=gateway_transcript_duplicate_suppressed message_id=%s "
                    "session_key=%s source_kind=%s",
                    existing.message_id,
                    existing.session_key,
                    existing.source_kind,
                )
                transaction.commit()
                return existing
            with self._connect() as conn:
                bind = self._dialect.bind
                if self._dialect is POSTGRES:
                    # Lock the session row FIRST (matching lock_saved_ask_session's lock order)
                    # so concurrent locking and any transcript append serialize without deadlock.
                    locked_row = conn.execute(
                        f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind} FOR UPDATE",
                        (request.session_key,),
                    ).fetchone()
                    if locked_row is not None and locked_row["saved_knowledge_page"] is not None:
                        raise SavedAskSessionLockedError(
                            "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                            saved_knowledge_page=str(locked_row["saved_knowledge_page"]),
                        )
                stream_row = conn.execute(
                    f"""
                    UPDATE gateway_transcript_streams
                    SET last_event_sequence = last_event_sequence + 1,
                        updated_at_utc = {bind}
                    WHERE stream_key = 'gateway'
                    RETURNING stream_id, last_event_sequence
                    """,
                    (created_at,),
                ).fetchone()
                if stream_row is None:
                    raise RuntimeError("Gateway transcript stream metadata is missing.")
                if self._dialect is not POSTGRES:
                    # SQLite now holds the write lock; check saved_knowledge_page against committed state.
                    # Raising here rolls back the entire transaction (including the stream bump).
                    locked_row = conn.execute(
                        f"SELECT saved_knowledge_page FROM gateway_sessions WHERE session_key = {bind}",
                        (request.session_key,),
                    ).fetchone()
                    if locked_row is not None and locked_row["saved_knowledge_page"] is not None:
                        raise SavedAskSessionLockedError(
                            "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                            saved_knowledge_page=str(locked_row["saved_knowledge_page"]),
                        )
                sequence_row = conn.execute(
                    f"""
                    INSERT INTO gateway_transcript_session_sequences (
                        session_key, last_session_sequence, updated_at_utc
                    ) VALUES ({self._dialect.bind}, 1, {self._dialect.bind})
                    ON CONFLICT(session_key) DO UPDATE SET
                        last_session_sequence =
                            gateway_transcript_session_sequences.last_session_sequence + 1,
                        updated_at_utc = excluded.updated_at_utc
                    RETURNING last_session_sequence
                    """,
                    (request.session_key, created_at),
                ).fetchone()
                if sequence_row is None:
                    raise RuntimeError(
                        "Gateway transcript session sequence allocation failed."
                    )
                inserted = conn.execute(
                    f"""
                    INSERT INTO gateway_transcript_messages (
                        schema_version, message_id, session_key, conversation_id,
                        owner_canonical_user_id, channel_name, chat_id,
                        session_sequence, event_sequence, role, content,
                        message_type, message_level, correlation_id, source_kind,
                        source_id, idempotency_key, attachment_references_json,
                        delivery_status, reply_to_message_id, created_at_utc,
                        knowledge_view_summary_json
                    ) VALUES (
                        {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}
                    )
                    ON CONFLICT(idempotency_key) DO NOTHING
                    RETURNING {_TRANSCRIPT_MESSAGE_COLUMNS}
                    """,
                    (
                        TRANSCRIPT_SCHEMA_VERSION,
                        request.message_id,
                        request.session_key,
                        request.conversation_id,
                        request.owner_canonical_user_id,
                        request.channel_name,
                        request.chat_id,
                        int(sequence_row["last_session_sequence"]),
                        int(stream_row["last_event_sequence"]),
                        request.role,
                        request.content,
                        request.message_type,
                        request.message_level,
                        request.correlation_id,
                        request.source_kind,
                        request.source_id,
                        request.idempotency_key,
                        _transcript_attachment_json(request.attachment_references),
                        request.delivery_status,
                        request.reply_to_message_id,
                        created_at,
                        _transcript_knowledge_view_summary_json(
                            request.knowledge_view_summary
                        ),
                    ),
                ).fetchone()
            if inserted is None:
                existing = self.get_transcript_message_by_idempotency_key(
                    request.idempotency_key
                )
                if existing is None:
                    raise RuntimeError(
                        "Gateway transcript idempotency conflict could not be resolved."
                    )
                self._logger.info(
                    "event=gateway_transcript_duplicate_suppressed message_id=%s "
                    "session_key=%s source_kind=%s",
                    existing.message_id,
                    existing.session_key,
                    existing.source_kind,
                )
                transaction.commit()
                return existing
            transaction.commit()
        message = _transcript_message_from_row(inserted)
        self._logger.info(
            "event=gateway_transcript_message_appended message_id=%s "
            "session_key=%s conversation_id=%s correlation_id=%s source_kind=%s "
            "role=%s message_type=%s session_sequence=%s event_sequence=%s",
            message.message_id,
            message.session_key,
            message.conversation_id or "-",
            message.correlation_id or "-",
            message.source_kind,
            message.role,
            message.message_type,
            message.session_sequence,
            message.event_sequence,
        )
        return message

    def set_transcript_message_knowledge_view_summary(
        self,
        message_id: str,
        knowledge_view_summary: Optional[TranscriptKnowledgeViewSummary],
        *,
        session_key: str,
    ) -> Optional[GatewayTranscriptMessage]:
        """Set or clear the display-only knowledge view summary on an existing user message in ``session_key``."""

        bind = self._dialect.bind
        encoded = _transcript_knowledge_view_summary_json(knowledge_view_summary)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                UPDATE gateway_transcript_messages
                SET knowledge_view_summary_json = {bind}
                WHERE message_id = {bind}
                  AND session_key = {bind}
                  AND role = 'user'
                RETURNING {_TRANSCRIPT_MESSAGE_COLUMNS}
                """,
                (encoded, message_id, session_key),
            ).fetchone()
            conn.commit()
        if row is None:
            return None
        return _transcript_message_from_row(row)

    def clear_transcript_message_knowledge_view_summary_by_correlation(
        self,
        *,
        session_key: str,
        correlation_id: str,
    ) -> int:
        """Clear any stored knowledge view summary on user messages matching a correlation id."""

        bind = self._dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_transcript_messages
                SET knowledge_view_summary_json = NULL
                WHERE session_key = {bind}
                  AND correlation_id = {bind}
                  AND role = {bind}
                  AND knowledge_view_summary_json IS NOT NULL
                """,
                (session_key, correlation_id, TRANSCRIPT_ROLE_USER),
            )
            conn.commit()
            return int(cursor.rowcount or 0)

    def get_transcript_message(
        self,
        message_id: str,
    ) -> GatewayTranscriptMessage | None:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {_TRANSCRIPT_MESSAGE_COLUMNS}
                FROM gateway_transcript_messages
                WHERE message_id = {self._dialect.bind}
                """,
                (message_id,),
            ).fetchone()
        return _transcript_message_from_row(row) if row is not None else None

    def get_transcript_message_by_idempotency_key(
        self,
        idempotency_key: str,
    ) -> GatewayTranscriptMessage | None:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {_TRANSCRIPT_MESSAGE_COLUMNS}
                FROM gateway_transcript_messages
                WHERE idempotency_key = {self._dialect.bind}
                """,
                (idempotency_key,),
            ).fetchone()
        return _transcript_message_from_row(row) if row is not None else None

    def get_transcript_reply(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        reply_to_message_id: str,
    ) -> GatewayTranscriptMessage | None:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT {_TRANSCRIPT_MESSAGE_COLUMNS}
                FROM gateway_transcript_messages
                WHERE owner_canonical_user_id = {self._dialect.bind}
                  AND session_key = {self._dialect.bind}
                  AND reply_to_message_id = {self._dialect.bind}
                ORDER BY session_sequence ASC
                LIMIT 1
                """,
                (
                    owner_canonical_user_id,
                    session_key,
                    reply_to_message_id,
                ),
            ).fetchone()
        return _transcript_message_from_row(row) if row is not None else None

    def list_transcript_messages(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        before_session_sequence: int | None,
        limit: int,
    ) -> list[GatewayTranscriptMessage]:
        bounded_limit = max(1, min(int(limit), 200))
        query = f"""
            SELECT {_TRANSCRIPT_MESSAGE_COLUMNS}
            FROM gateway_transcript_messages
            WHERE owner_canonical_user_id = {self._dialect.bind} AND session_key = {self._dialect.bind}
        """
        params: list[Any] = [owner_canonical_user_id, session_key]
        if before_session_sequence is not None:
            query += f" AND session_sequence < {self._dialect.bind}"
            params.append(before_session_sequence)
        query += f" ORDER BY session_sequence DESC LIMIT {self._dialect.bind}"
        params.append(bounded_limit)
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [_transcript_message_from_row(row) for row in reversed(rows)]

    def count_transcript_turns(self, *, owner_canonical_user_id: str, session_key: str) -> int:
        """How many ordinary messages one person's thread holds (Web Chat's hover preview).

        Ordinary is ``_ordinary_message_sql``, the rule the thread list's
        snippet uses. Counted only when a page asks for it, since it reads
        every row of the thread.
        """

        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) FROM gateway_transcript_messages t
                WHERE t.owner_canonical_user_id = {bind} AND t.session_key = {bind}
                  AND {_ordinary_message_sql("t", bind)}
                """,
                (owner_canonical_user_id, session_key, *_ORDINARY_MESSAGE_PARAMS),
            ).fetchone()
        return int(row[0]) if row else 0

    def get_session_first_ordinary_user_message(
        self,
        session_key: str,
    ) -> tuple[str | None, str | None]:
        """Return ``(content, attachment_references_json)`` of a session's first ordinary user message."""

        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT t.content, t.attachment_references_json
                FROM gateway_transcript_messages t
                WHERE t.session_key = {bind}
                  AND t.role = 'user'
                  AND {_ordinary_message_sql("t", bind)}
                ORDER BY t.session_sequence ASC
                LIMIT 1
                """,
                (session_key, *_ORDINARY_MESSAGE_PARAMS),
            ).fetchone()
        if row is None:
            return None, None
        return (
            str(row["content"]) if row["content"] is not None else None,
            str(row["attachment_references_json"])
            if row["attachment_references_json"] is not None
            else None,
        )

    def list_transcript_events(
        self,
        *,
        owner_canonical_user_id: str,
        after_event_sequence: int,
        limit: int,
        channel_name: str = "website",
        chat_id: str = "web-chat",
    ) -> list[GatewayTranscriptMessage]:
        """Return live Web Chat transcript events for active sessions only.

        Joins ``gateway_sessions`` with the same visibility filter as
        ``list_web_chat_threads`` (``status = 'active'``, Web Chat channel/chat)
        so messages belonging to archived or non-Web-Chat sessions never leak
        into the live stream and cause temporary placeholder rows in the sidebar.
        """

        bounded_limit = max(1, min(int(limit), 500))
        bind = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_QUALIFIED_TRANSCRIPT_MESSAGE_COLUMNS}
                FROM gateway_transcript_messages m
                JOIN gateway_sessions s ON s.session_key = m.session_key
                WHERE m.owner_canonical_user_id = {bind}
                  AND m.event_sequence > {bind}
                  AND s.status = 'active'
                  AND s.channel_name = {bind}
                  AND s.chat_id = {bind}
                ORDER BY m.event_sequence ASC
                LIMIT {bind}
                """,
                (
                    owner_canonical_user_id,
                    max(0, int(after_event_sequence)),
                    channel_name,
                    chat_id,
                    bounded_limit,
                ),
            ).fetchall()
        return [_transcript_message_from_row(row) for row in rows]

    def get_transcript_stream_state(self) -> TranscriptStreamState:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT stream_id, last_event_sequence
                FROM gateway_transcript_streams
                WHERE stream_key = 'gateway'
                """
            ).fetchone()
        if row is None:
            raise RuntimeError("Gateway transcript stream metadata is missing.")
        return TranscriptStreamState(
            stream_id=str(row["stream_id"]),
            latest_event_sequence=int(row["last_event_sequence"]),
        )

    def create_gateway_user(
        self,
        *,
        canonical_user_id: Optional[str] = None,
        display_name: str,
        timezone: str,
        metadata: Optional[dict[str, Any]] = None,
        status: str = "active",
    ) -> GatewayUserRecord:
        now = utc_now_iso()
        user_id = str(canonical_user_id or new_id("usr")).strip()
        if not user_id:
            raise ValueError("canonical_user_id must be non-empty.")
        rendered_name = str(display_name or user_id).strip() or user_id
        timezone_name = str(timezone or "UTC").strip() or "UTC"
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_users (
                    canonical_user_id, display_name, timezone, default_channel_name,
                    default_chat_id, default_thread_id, metadata_json, status,
                    created_at_utc, updated_at_utc, last_seen_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, NULL, NULL, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(canonical_user_id) DO UPDATE SET
                    display_name = excluded.display_name,
                    timezone = excluded.timezone,
                    metadata_json = excluded.metadata_json,
                    status = excluded.status,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    user_id,
                    rendered_name,
                    timezone_name,
                    _json_dumps(metadata),
                    status,
                    now,
                    now,
                    now,
                ),
            )
            conn.commit()
        return self.get_gateway_user(user_id)  # type: ignore[return-value]

    def get_gateway_user(self, canonical_user_id: str) -> Optional[GatewayUserRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT canonical_user_id, display_name, timezone, default_channel_name,
                       default_chat_id, default_thread_id, metadata_json, status,
                       created_at_utc, updated_at_utc, last_seen_at_utc
                FROM gateway_users
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (canonical_user_id,),
            ).fetchone()
        if not row:
            return None
        return GatewayUserRecord(**dict(row))

    def list_gateway_users(
        self,
        *,
        limit: int = 100,
    ) -> list[GatewayUserRecord]:
        """People in the order they were added, at most ``limit`` (500 at most)."""

        bounded_limit = max(1, min(int(limit or 100), 500))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT canonical_user_id, display_name, timezone, default_channel_name,
                       default_chat_id, default_thread_id, metadata_json, status,
                       created_at_utc, updated_at_utc, last_seen_at_utc
                FROM gateway_users
                ORDER BY created_at_utc ASC, canonical_user_id ASC LIMIT {self._dialect.bind}
                """,
                (bounded_limit,),
            ).fetchall()
        return [GatewayUserRecord(**dict(row)) for row in rows]

    def set_gateway_user_status(
        self, canonical_user_id: str, status: str
    ) -> Optional[GatewayUserRecord]:
        normalized_status = str(status or "").strip().lower()
        if normalized_status not in {"active", "disabled"}:
            raise ValueError("Gateway user status must be 'active' or 'disabled'.")
        now = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_users
                SET status = {self._dialect.bind}, updated_at_utc = {self._dialect.bind}
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (normalized_status, now, canonical_user_id),
            )
            conn.commit()
        if cursor.rowcount <= 0:
            return None
        return self.get_gateway_user(canonical_user_id)

    def update_gateway_user_last_seen(
        self, canonical_user_id: str, *, seen_at_utc: Optional[str] = None
    ) -> None:
        seen_at = seen_at_utc or utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE gateway_users
                SET last_seen_at_utc = {self._dialect.bind}, updated_at_utc = {self._dialect.bind}
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (seen_at, seen_at, canonical_user_id),
            )
            conn.commit()

    def set_gateway_user_default_channel(
        self,
        *,
        canonical_user_id: str,
        channel_name: Optional[str],
        chat_id: Optional[str],
        thread_id: Optional[str],
    ) -> Optional[GatewayUserRecord]:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                f"""
                UPDATE gateway_users
                SET default_channel_name = {self._dialect.bind}, default_chat_id = {self._dialect.bind}, default_thread_id = {self._dialect.bind}, updated_at_utc = {self._dialect.bind}
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (channel_name, chat_id, thread_id, now, canonical_user_id),
            )
            conn.commit()
        return self.get_gateway_user(canonical_user_id)

    def get_gateway_user_appearance(
        self,
        canonical_user_id: str,
    ) -> Optional[GatewayUserAppearanceRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT canonical_user_id, appearance_json, created_at_utc, updated_at_utc
                FROM gateway_user_appearance_preferences
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (canonical_user_id,),
            ).fetchone()
        if row is None:
            return None
        return GatewayUserAppearanceRecord(**dict(row))

    def upsert_gateway_user_appearance(
        self,
        *,
        canonical_user_id: str,
        appearance: dict[str, Any],
    ) -> GatewayUserAppearanceRecord:
        now = utc_now_iso()
        with self._connect() as conn:
            user = conn.execute(
                f"""
                SELECT canonical_user_id
                FROM gateway_users
                WHERE canonical_user_id = {self._dialect.bind} AND status = 'active'
                """,
                (canonical_user_id,),
            ).fetchone()
            if user is None:
                raise ValueError("Appearance preferences require an active gateway user.")
            conn.execute(
                f"""
                INSERT INTO gateway_user_appearance_preferences (
                    canonical_user_id, appearance_json, created_at_utc, updated_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(canonical_user_id) DO UPDATE SET
                    appearance_json = excluded.appearance_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (canonical_user_id, _json_dumps(appearance), now, now),
            )
            conn.commit()
        record = self.get_gateway_user_appearance(canonical_user_id)
        if record is None:
            raise RuntimeError("Gateway appearance preference was not persisted.")
        return record

    def delete_gateway_user_appearance(self, canonical_user_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                DELETE FROM gateway_user_appearance_preferences
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (canonical_user_id,),
            )
            conn.commit()
        return cursor.rowcount > 0

    def get_active_channel_binding(
        self,
        *,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
    ) -> Optional[GatewayUserChannelBindingRecord]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                       status, created_at_utc, updated_at_utc, last_seen_at_utc,
                       replaced_at_utc, replaced_by_binding_id, metadata_json
                FROM gateway_user_channel_bindings
                WHERE channel_name = {self._dialect.bind}
                  AND external_user_id = {self._dialect.bind}
                  AND chat_scope = {self._dialect.bind}
                  AND status = 'active'
                LIMIT 1
                """,
                (channel_name, external_user_id, chat_scope or ""),
            ).fetchone()
            if not row:
                return None
            now = utc_now_iso()
            conn.execute(
                f"""
                UPDATE gateway_user_channel_bindings
                SET last_seen_at_utc = {self._dialect.bind}, updated_at_utc = {self._dialect.bind}
                WHERE binding_id = {self._dialect.bind}
                """,
                (now, now, row["binding_id"]),
            )
            conn.commit()
        return GatewayUserChannelBindingRecord(**dict(row))

    def list_channel_bindings_for_user(
        self,
        canonical_user_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[GatewayUserChannelBindingRecord]:
        query = f"""
            SELECT binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                   status, created_at_utc, updated_at_utc, last_seen_at_utc,
                   replaced_at_utc, replaced_by_binding_id, metadata_json
            FROM gateway_user_channel_bindings
            WHERE canonical_user_id = {self._dialect.bind}
        """
        params: list[Any] = [canonical_user_id]
        normalized_status = str(status or "").strip().lower()
        if normalized_status:
            query += f" AND status = {self._dialect.bind}"
            params.append(normalized_status)
        query += " ORDER BY channel_name ASC, chat_scope ASC, external_user_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [GatewayUserChannelBindingRecord(**dict(row)) for row in rows]

    def list_active_channel_bindings(self) -> list[GatewayUserChannelBindingRecord]:
        """All accounts occupying the active unique index, including removed people's.

        Team transfer must detect collisions without updating last-seen times
        or assuming that a binding's person still has a current membership.
        """
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                       status, created_at_utc, updated_at_utc, last_seen_at_utc,
                       replaced_at_utc, replaced_by_binding_id, metadata_json
                FROM gateway_user_channel_bindings
                WHERE status = 'active'
                ORDER BY channel_name ASC, chat_scope ASC, external_user_id ASC
                """
            ).fetchall()
        return [GatewayUserChannelBindingRecord(**dict(row)) for row in rows]

    def create_channel_binding(
        self,
        *,
        canonical_user_id: str,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserChannelBindingRecord:
        now = utc_now_iso()
        binding_id = new_id("gateway_binding")
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_user_channel_bindings (
                    binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                    status, created_at_utc, updated_at_utc, last_seen_at_utc,
                    replaced_at_utc, replaced_by_binding_id, metadata_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, 'active', {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, NULL, {self._dialect.bind})
                """,
                (
                    binding_id,
                    canonical_user_id,
                    channel_name,
                    external_user_id,
                    chat_scope or "",
                    now,
                    now,
                    now,
                    _json_dumps(metadata),
                ),
            )
            conn.commit()
            row = conn.execute(
                f"""
                SELECT binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                       status, created_at_utc, updated_at_utc, last_seen_at_utc,
                       replaced_at_utc, replaced_by_binding_id, metadata_json
                FROM gateway_user_channel_bindings
                WHERE binding_id = {self._dialect.bind}
                """,
                (binding_id,),
            ).fetchone()
        return GatewayUserChannelBindingRecord(**dict(row))

    def replace_channel_binding(
        self,
        *,
        canonical_user_id: str,
        channel_name: str,
        external_user_id: str,
        chat_scope: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserChannelBindingRecord:
        now = utc_now_iso()
        new_binding_id = new_id("gateway_binding")
        scope = chat_scope or ""
        with self._connect() as conn:
            existing_rows = conn.execute(
                f"""
                SELECT binding_id
                FROM gateway_user_channel_bindings
                WHERE channel_name = {self._dialect.bind}
                  AND external_user_id = {self._dialect.bind}
                  AND chat_scope = {self._dialect.bind}
                  AND status = 'active'
                """,
                (channel_name, external_user_id, scope),
            ).fetchall()
            conn.execute(
                f"""
                UPDATE gateway_user_channel_bindings
                SET status = 'replaced',
                    updated_at_utc = {self._dialect.bind},
                    replaced_at_utc = {self._dialect.bind},
                    replaced_by_binding_id = {self._dialect.bind}
                WHERE channel_name = {self._dialect.bind}
                  AND external_user_id = {self._dialect.bind}
                  AND chat_scope = {self._dialect.bind}
                  AND status = 'active'
                """,
                (now, now, new_binding_id, channel_name, external_user_id, scope),
            )
            conn.execute(
                f"""
                INSERT INTO gateway_user_channel_bindings (
                    binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                    status, created_at_utc, updated_at_utc, last_seen_at_utc,
                    replaced_at_utc, replaced_by_binding_id, metadata_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, 'active', {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, NULL, {self._dialect.bind})
                """,
                (
                    new_binding_id,
                    canonical_user_id,
                    channel_name,
                    external_user_id,
                    scope,
                    now,
                    now,
                    now,
                    _json_dumps(
                        {
                            **(metadata or {}),
                            "replaced_binding_ids": [
                                str(row["binding_id"]) for row in existing_rows
                            ],
                        }
                    ),
                ),
            )
            conn.commit()
            row = conn.execute(
                f"""
                SELECT binding_id, canonical_user_id, channel_name, external_user_id, chat_scope,
                       status, created_at_utc, updated_at_utc, last_seen_at_utc,
                       replaced_at_utc, replaced_by_binding_id, metadata_json
                FROM gateway_user_channel_bindings
                WHERE binding_id = {self._dialect.bind}
                """,
                (new_binding_id,),
            ).fetchone()
        return GatewayUserChannelBindingRecord(**dict(row))

    def create_web_user_token(
        self,
        *,
        token_hash: str,
        canonical_user_id: str,
        label: str = "",
        status: str = "active",
        expires_at_utc: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserWebTokenRecord:
        now = utc_now_iso()
        token_id = new_id("gw_web_tok")
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_user_web_tokens (
                    token_id, token_hash, canonical_user_id, label, status,
                    created_at_utc, last_used_at_utc, expires_at_utc, metadata_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, {self._dialect.bind}, {self._dialect.bind})
                """,
                (
                    token_id,
                    token_hash,
                    canonical_user_id,
                    str(label or "").strip(),
                    str(status or "active").strip().lower(),
                    now,
                    expires_at_utc,
                    _json_dumps(metadata),
                ),
            )
            conn.commit()
            row = conn.execute(
                f"""
                SELECT token_id, token_hash, canonical_user_id, label, status,
                       created_at_utc, last_used_at_utc, expires_at_utc, metadata_json
                FROM gateway_user_web_tokens
                WHERE token_id = {self._dialect.bind}
                """,
                (token_id,),
            ).fetchone()
        return GatewayUserWebTokenRecord(**dict(row))

    def list_web_user_tokens(
        self,
        canonical_user_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[GatewayUserWebTokenRecord]:
        """A person's Web Chat sign-in tokens (hashes only), oldest first; the team transfer carries active ones."""

        bind = self._dialect.bind
        query = f"""
            SELECT token_id, token_hash, canonical_user_id, label, status,
                   created_at_utc, last_used_at_utc, expires_at_utc, metadata_json
            FROM gateway_user_web_tokens
            WHERE canonical_user_id = {bind}
        """
        params: list[Any] = [canonical_user_id]
        if status:
            query += f" AND status = {bind}"
            params.append(str(status).strip().lower())
        query += " ORDER BY created_at_utc ASC, token_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [GatewayUserWebTokenRecord(**dict(row)) for row in rows]

    def resolve_web_user_token(
        self,
        *,
        token_hash: str,
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserWebTokenRecord]:
        now = now_utc or utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT token_id, token_hash, canonical_user_id, label, status,
                       created_at_utc, last_used_at_utc, expires_at_utc, metadata_json
                FROM gateway_user_web_tokens
                WHERE token_hash = {self._dialect.bind}
                  AND status = 'active'
                  AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
                LIMIT 1
                """,
                (token_hash, now),
            ).fetchone()
            if not row:
                return None
            conn.execute(
                f"""
                UPDATE gateway_user_web_tokens
                SET last_used_at_utc = {self._dialect.bind}
                WHERE token_id = {self._dialect.bind}
                """,
                (now, row["token_id"]),
            )
            conn.commit()
        return GatewayUserWebTokenRecord(**dict(row))

    def activate_web_user_token(
        self,
        *,
        token_id: str,
        canonical_user_id: str,
        expires_at_utc: Optional[str],
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserWebTokenRecord]:
        now = now_utc or utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_user_web_tokens
                SET status = 'active',
                    expires_at_utc = {self._dialect.bind}
                WHERE token_id = {self._dialect.bind}
                  AND canonical_user_id = {self._dialect.bind}
                  AND status = 'pending'
                  AND (expires_at_utc IS NULL OR expires_at_utc > {self._dialect.bind})
                """,
                (expires_at_utc, token_id, canonical_user_id, now),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            row = conn.execute(
                f"""
                SELECT token_id, token_hash, canonical_user_id, label, status,
                       created_at_utc, last_used_at_utc, expires_at_utc, metadata_json
                FROM gateway_user_web_tokens
                WHERE token_id = {self._dialect.bind}
                """,
                (token_id,),
            ).fetchone()
            conn.commit()
        return GatewayUserWebTokenRecord(**dict(row))

    def revoke_web_user_token(
        self,
        token_id: str,
        *,
        canonical_user_id: Optional[str] = None,
        required_status: Optional[str] = None,
    ) -> bool:
        conditions = [f"token_id = {self._dialect.bind}", "status != 'revoked'"]
        parameters: list[Any] = [token_id]
        if canonical_user_id is not None:
            conditions.append(f"canonical_user_id = {self._dialect.bind}")
            parameters.append(canonical_user_id)
        if required_status is not None:
            conditions.append(f"status = {self._dialect.bind}")
            parameters.append(required_status)
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_user_web_tokens
                SET status = 'revoked'
                WHERE {" AND ".join(conditions)}
                """,
                tuple(parameters),
            )
            conn.commit()
        return cursor.rowcount > 0

    def create_web_user_invite(
        self,
        *,
        invite_hash: str,
        canonical_user_id: str,
        label: str,
        expires_at_utc: str,
        created_by_canonical_user_id: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserWebInviteRecord:
        now = utc_now_iso()
        invite_id = new_id("gw_web_inv")
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_user_web_invites (
                    invite_id, invite_hash, canonical_user_id, label, created_at_utc,
                    expires_at_utc, consumed_at_utc, created_by_canonical_user_id,
                    metadata_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, {self._dialect.bind}, {self._dialect.bind})
                """,
                (
                    invite_id,
                    invite_hash,
                    canonical_user_id,
                    str(label or "").strip(),
                    now,
                    expires_at_utc,
                    created_by_canonical_user_id,
                    _json_dumps(metadata),
                ),
            )
            row = conn.execute(
                f"""
                SELECT invite_id, invite_hash, canonical_user_id, label, created_at_utc,
                       expires_at_utc, consumed_at_utc, created_by_canonical_user_id,
                       metadata_json
                FROM gateway_user_web_invites
                WHERE invite_id = {self._dialect.bind}
                """,
                (invite_id,),
            ).fetchone()
            conn.commit()
        return GatewayUserWebInviteRecord(**dict(row))

    def create_gateway_user_with_web_invite(
        self,
        *,
        display_name: str,
        timezone: str,
        user_metadata: Optional[dict[str, Any]],
        team_id: str,
        invite_hash: str,
        invite_label: str,
        invite_expires_at_utc: str,
        created_by_canonical_user_id: str,
        invite_metadata: Optional[dict[str, Any]] = None,
    ) -> tuple[
        GatewayUserRecord,
        GatewayUserTeamMembershipRecord,
        GatewayUserWebInviteRecord,
    ]:
        now = utc_now_iso()
        canonical_user_id = new_id("usr")
        invite_id = new_id("gw_web_inv")
        rendered_name = (
            str(display_name or canonical_user_id).strip() or canonical_user_id
        )
        timezone_name = str(timezone or "UTC").strip() or "UTC"
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_users (
                    canonical_user_id, display_name, timezone, default_channel_name,
                    default_chat_id, default_thread_id, metadata_json, status,
                    created_at_utc, updated_at_utc, last_seen_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, NULL, NULL, {self._dialect.bind}, 'active', {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                """,
                (
                    canonical_user_id,
                    rendered_name,
                    timezone_name,
                    _json_dumps(user_metadata),
                    now,
                    now,
                    now,
                ),
            )
            conn.execute(
                f"""
                INSERT INTO gateway_user_team_memberships (
                    canonical_user_id, team_id, role, status, created_at_utc, updated_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, 'member', 'active', {self._dialect.bind}, {self._dialect.bind})
                """,
                (canonical_user_id, team_id, now, now),
            )
            conn.execute(
                f"""
                INSERT INTO gateway_user_web_invites (
                    invite_id, invite_hash, canonical_user_id, label, created_at_utc,
                    expires_at_utc, consumed_at_utc, created_by_canonical_user_id,
                    metadata_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, {self._dialect.bind}, {self._dialect.bind})
                """,
                (
                    invite_id,
                    invite_hash,
                    canonical_user_id,
                    str(invite_label or "").strip(),
                    now,
                    invite_expires_at_utc,
                    created_by_canonical_user_id,
                    _json_dumps(invite_metadata),
                ),
            )
            user_row = conn.execute(
                f"""
                SELECT canonical_user_id, display_name, timezone, default_channel_name,
                       default_chat_id, default_thread_id, metadata_json, status,
                       created_at_utc, updated_at_utc, last_seen_at_utc
                FROM gateway_users
                WHERE canonical_user_id = {self._dialect.bind}
                """,
                (canonical_user_id,),
            ).fetchone()
            membership_row = conn.execute(
                f"""
                SELECT canonical_user_id, team_id, role, status, created_at_utc, updated_at_utc
                FROM gateway_user_team_memberships
                WHERE canonical_user_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (canonical_user_id, team_id),
            ).fetchone()
            invite_row = conn.execute(
                f"""
                SELECT invite_id, invite_hash, canonical_user_id, label, created_at_utc,
                       expires_at_utc, consumed_at_utc, created_by_canonical_user_id,
                       metadata_json
                FROM gateway_user_web_invites
                WHERE invite_id = {self._dialect.bind}
                """,
                (invite_id,),
            ).fetchone()
            conn.commit()
        return (
            GatewayUserRecord(**dict(user_row)),
            GatewayUserTeamMembershipRecord(**dict(membership_row)),
            GatewayUserWebInviteRecord(**dict(invite_row)),
        )

    def consume_web_user_invite(
        self,
        *,
        invite_hash: str,
        team_id: str,
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserWebInviteRecord]:
        now = now_utc or utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT invite.invite_id
                FROM gateway_user_web_invites AS invite
                INNER JOIN gateway_users AS gateway_user
                    ON gateway_user.canonical_user_id = invite.canonical_user_id
                   AND gateway_user.status = 'active'
                INNER JOIN gateway_user_team_memberships AS membership
                    ON membership.canonical_user_id = invite.canonical_user_id
                   AND membership.team_id = {self._dialect.bind}
                   AND membership.status = 'active'
                WHERE invite.invite_hash = {self._dialect.bind}
                  AND invite.consumed_at_utc IS NULL
                  AND invite.expires_at_utc > {self._dialect.bind}
                LIMIT 1
                """,
                (team_id, invite_hash, now),
            ).fetchone()
            if not row:
                return None
            cursor = conn.execute(
                f"""
                UPDATE gateway_user_web_invites
                SET consumed_at_utc = {self._dialect.bind}
                WHERE invite_id = {self._dialect.bind}
                  AND consumed_at_utc IS NULL
                  AND expires_at_utc > {self._dialect.bind}
                """,
                (now, row["invite_id"], now),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            consumed = conn.execute(
                f"""
                SELECT invite_id, invite_hash, canonical_user_id, label, created_at_utc,
                       expires_at_utc, consumed_at_utc, created_by_canonical_user_id,
                       metadata_json
                FROM gateway_user_web_invites
                WHERE invite_id = {self._dialect.bind}
                """,
                (row["invite_id"],),
            ).fetchone()
            conn.commit()
        return GatewayUserWebInviteRecord(**dict(consumed))

    def create_team_membership(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        role: str = "member",
        status: str = "active",
    ) -> GatewayUserTeamMembershipRecord:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_user_team_memberships (
                    canonical_user_id, team_id, role, status, created_at_utc, updated_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                ON CONFLICT(canonical_user_id, team_id) DO UPDATE SET
                    role = excluded.role,
                    status = excluded.status,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (canonical_user_id, team_id, role, status, now, now),
            )
            conn.commit()
            row = conn.execute(
                f"""
                SELECT canonical_user_id, team_id, role, status, created_at_utc, updated_at_utc
                FROM gateway_user_team_memberships
                WHERE canonical_user_id = {self._dialect.bind} AND team_id = {self._dialect.bind}
                """,
                (canonical_user_id, team_id),
            ).fetchone()
        return GatewayUserTeamMembershipRecord(**dict(row))

    def list_team_memberships(
        self,
        canonical_user_id: str,
        *,
        status: Optional[str] = None,
    ) -> list[GatewayUserTeamMembershipRecord]:
        query = f"""
            SELECT canonical_user_id, team_id, role, status, created_at_utc, updated_at_utc
            FROM gateway_user_team_memberships
            WHERE canonical_user_id = {self._dialect.bind}
        """
        params: list[Any] = [canonical_user_id]
        if status:
            query += f" AND status = {self._dialect.bind}"
            params.append(status)
        query += " ORDER BY team_id ASC"
        with self._connect() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
        return [GatewayUserTeamMembershipRecord(**dict(row)) for row in rows]

    def change_team_membership_role(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        role: str,
        keep_holders_of: tuple[tuple[str, ...], ...] = (),
    ) -> Optional[GatewayUserTeamMembershipRecord]:
        """Change an active member's role; None when there is no active membership.

        Each group in ``keep_holders_of`` must keep an active holder (an active
        membership of an active user): the update only applies when the person
        does not hold a role of the group, the new role is in the group, or
        someone else still holds one. Checking and changing in one statement
        keeps two changes at the same moment from removing the last owner.
        Raises ``TeamRoleHolderRequired`` when a group would lose its last holder.
        """

        bind = self._dialect.bind
        new_role = str(role or "").strip().lower()
        guarded = tuple(group for group in keep_holders_of if new_role not in group)
        changed, row = self._update_active_membership(
            canonical_user_id=canonical_user_id,
            team_id=team_id,
            assignment=f"role = {bind}",
            assignment_params=[new_role],
            guarded_groups=guarded,
        )
        if row is None or row["status"] != "active":
            return None
        if not changed:
            raise _holder_required(row["role"], guarded)
        return GatewayUserTeamMembershipRecord(**dict(row))

    def remove_team_membership(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        keep_holders_of: tuple[tuple[str, ...], ...] = (),
    ) -> Optional[GatewayUserTeamMembershipRecord]:
        """Mark an active membership removed and return it; None when there is no active membership.

        The row stays (status ``removed``) so the person's history keeps its
        team. Every group in ``keep_holders_of`` must keep an active holder,
        checked in the same statement as for role changes. Raises
        ``TeamRoleHolderRequired`` when a group would lose its last holder.
        """

        guarded = tuple(keep_holders_of)
        changed, row = self._update_active_membership(
            canonical_user_id=canonical_user_id,
            team_id=team_id,
            assignment="status = 'removed'",
            assignment_params=[],
            guarded_groups=guarded,
        )
        if changed and row is not None:
            return GatewayUserTeamMembershipRecord(**dict(row))
        if row is None or row["status"] != "active":
            return None
        raise _holder_required(row["role"], guarded)

    def _update_active_membership(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        assignment: str,
        assignment_params: list[Any],
        guarded_groups: tuple[tuple[str, ...], ...],
    ) -> tuple[bool, Any]:
        """Apply one change to an active membership unless a guarded group would lose its last holder.

        Returns whether the row changed and the membership row as it is after
        the statement (None when there is none). Checking and changing in one
        statement keeps two changes at the same moment from removing the last
        holder.
        """

        bind = self._dialect.bind
        guard_sql, guard_params = self._last_holder_guards(
            canonical_user_id=canonical_user_id, team_id=team_id, groups=guarded_groups
        )
        with self._connect() as conn:
            cursor = conn.execute(
                f"""
                UPDATE gateway_user_team_memberships
                SET {assignment}, updated_at_utc = {bind}
                WHERE canonical_user_id = {bind} AND team_id = {bind} AND status = 'active'
                {guard_sql}
                """,
                (*assignment_params, utc_now_iso(), canonical_user_id, team_id, *guard_params),
            )
            conn.commit()
            changed = cursor.rowcount > 0
            row = self._membership_row(conn, canonical_user_id, team_id)
        return changed, row

    def _membership_row(self, conn: Any, canonical_user_id: str, team_id: str) -> Any:
        bind = self._dialect.bind
        return conn.execute(
            f"""
            SELECT canonical_user_id, team_id, role, status, created_at_utc, updated_at_utc
            FROM gateway_user_team_memberships
            WHERE canonical_user_id = {bind} AND team_id = {bind}
            """,
            (canonical_user_id, team_id),
        ).fetchone()

    def _last_holder_guards(
        self,
        *,
        canonical_user_id: str,
        team_id: str,
        groups: tuple[tuple[str, ...], ...],
    ) -> tuple[str, list[Any]]:
        """SQL conditions keeping an active holder of each group besides this person.

        A condition passes when the person holds no role of the group or
        someone else (an active membership of an active user) still does.
        """

        bind = self._dialect.bind
        clauses: list[str] = []
        params: list[Any] = []
        for group in groups:
            in_group = ", ".join(bind for _ in group)
            clauses.append(
                f"""
                AND (
                    LOWER(role) NOT IN ({in_group})
                    OR EXISTS (
                        SELECT 1
                        FROM gateway_user_team_memberships AS other
                        INNER JOIN gateway_users AS other_user
                            ON other_user.canonical_user_id = other.canonical_user_id
                           AND other_user.status = 'active'
                        WHERE other.team_id = {bind}
                          AND other.status = 'active'
                          AND other.canonical_user_id <> {bind}
                          AND LOWER(other.role) IN ({in_group})
                    )
                )
                """
            )
            params.extend([*group, team_id, canonical_user_id, *group])
        return "".join(clauses), params

    def revoke_gateway_user_sign_ins(
        self,
        canonical_user_id: str,
        *,
        now_utc: str,
    ) -> GatewayUserSignInRevocation:
        """End every way the person signs in or links an identity: Web Chat tokens, unused invites and link codes.

        Tokens (active and pending) are revoked; unused invites and link codes
        expire now. Nothing is deleted, so the records stay for history.
        """

        bind = self._dialect.bind
        with self._connect() as conn:
            tokens = conn.execute(
                f"""
                UPDATE gateway_user_web_tokens SET status = 'revoked'
                WHERE canonical_user_id = {bind} AND status != 'revoked'
                """,
                (canonical_user_id,),
            ).rowcount
            counts = [
                conn.execute(
                    f"""
                    UPDATE {table} SET expires_at_utc = {bind}
                    WHERE canonical_user_id = {bind} AND consumed_at_utc IS NULL
                      AND expires_at_utc > {bind}
                    """,
                    (now_utc, canonical_user_id, now_utc),
                ).rowcount
                for table in ("gateway_user_web_invites", "gateway_user_link_codes")
            ]
            conn.commit()
        return GatewayUserSignInRevocation(
            web_tokens=max(tokens, 0),
            web_invites=max(counts[0], 0),
            link_codes=max(counts[1], 0),
        )

    # Rows of a removed person's chat sessions: deleted with the person
    # (forget_person_records). Keyed by the session.
    _PERSON_SESSION_TABLES = (
        "gateway_session_conversations",
        "gateway_requests",
        "gateway_held_guidance",
        "gateway_credential_collections",
        "gateway_credential_waiters",
        # Their setup pages: a kept result could never be sent without the chat.
        "gateway_tool_setups",
        "gateway_deliveries",
        "gateway_attachments",
        "gateway_questions",
        "gateway_transcript_messages",
        "gateway_transcript_session_sequences",
        "gateway_channel_sessions",
        "gateway_scheduled_targets",
    )
    # A removed person's own rows: sign-ins and preferences. Their person row,
    # channel bindings, membership and events stay (adding them back finds them,
    # and the events are the audit record).
    _PERSON_TABLES = (
        "gateway_user_web_tokens",
        "gateway_user_web_invites",
        "gateway_user_link_codes",
        "gateway_user_appearance_preferences",
    )

    _PERSON_SESSION_KEY_TABLES = (
        "gateway_sessions",
        "gateway_requests",
        "gateway_questions",
        "gateway_transcript_messages",
        "gateway_attachments",
        "gateway_scheduled_targets",
    )

    def _person_session_keys_in(self, conn: Any, canonical_user_id: str) -> tuple[str, ...]:
        bind = self._dialect.bind
        return tuple(
            sorted(
                {
                    str(row[0])
                    for table in self._PERSON_SESSION_KEY_TABLES
                    for row in conn.execute(
                        f"SELECT session_key FROM {table} WHERE owner_canonical_user_id = {bind}",
                        (canonical_user_id,),
                    ).fetchall()
                    if row[0]
                }
            )
        )

    def list_person_session_keys(self, canonical_user_id: str) -> tuple[str, ...]:
        """Return all distinct gateway session keys owned by ``canonical_user_id`` (sessions + scheduled targets, F9)."""

        with self._connect() as conn:
            return self._person_session_keys_in(conn, canonical_user_id)

    def _lock_pending_departure_refs(self, conn: Any, team_id: str, person_id: str) -> None:
        """Acquire an exclusive write lock for ``(team_id, person_id)`` pending departure refs (F18 / CON-4)."""

        conn.begin_write()
        if self._dialect is POSTGRES:
            conn.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"gateway_pending_departure_refs:{team_id}:{person_id}",),
            )

    def record_pending_departure_refs(
        self,
        team_id: str,
        person_id: str,
        delivery_refs: Sequence[str],
        *,
        actor_person_id: str,
    ) -> tuple[str, ...]:
        """Merge and persist unconfirmed departure ``delivery_refs`` owned by the gateway (F9, C08, F18)."""

        cleaned = {str(ref) for ref in delivery_refs if isinstance(ref, str) and ref}
        bind = self._dialect.bind
        now = utc_now_iso()
        with self._connect() as conn:
            self._lock_pending_departure_refs(conn, team_id, person_id)
            row = conn.execute(
                f"SELECT delivery_refs_json FROM gateway_pending_departure_refs "
                f"WHERE team_id = {bind} AND person_id = {bind}",
                (team_id, person_id),
            ).fetchone()
            existing = _parse_pending_delivery_refs(row[0] if row is not None else None)
            merged = tuple(sorted(set(existing) | cleaned))
            if not merged:
                conn.commit()
                return ()
            conn.execute(
                f"""
                INSERT INTO gateway_pending_departure_refs (
                    team_id, person_id, actor_person_id, delivery_refs_json, updated_at_utc
                ) VALUES ({bind}, {bind}, {bind}, {bind}, {bind})
                ON CONFLICT(team_id, person_id) DO UPDATE SET
                    actor_person_id = excluded.actor_person_id,
                    delivery_refs_json = excluded.delivery_refs_json,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (team_id, person_id, actor_person_id, json.dumps(list(merged)), now),
            )
            conn.commit()
        return merged

    def get_pending_departure_refs(self, team_id: str, person_id: str) -> tuple[str, ...]:
        """Return unconfirmed departure ``delivery_refs`` stored by the gateway for ``(team_id, person_id)``."""

        bind = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT delivery_refs_json FROM gateway_pending_departure_refs "
                f"WHERE team_id = {bind} AND person_id = {bind}",
                (team_id, person_id),
            ).fetchone()
        return _parse_pending_delivery_refs(row[0] if row is not None else None)

    def list_pending_departure_refs(self, team_id: str) -> list[PendingDepartureRefsRecord]:
        """Return all unconfirmed departure delivery-ref rows for ``team_id`` (for startup/upkeep retry, C08)."""

        bind = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT team_id, person_id, actor_person_id, delivery_refs_json, updated_at_utc "
                f"FROM gateway_pending_departure_refs WHERE team_id = {bind} ORDER BY updated_at_utc ASC",
                (team_id,),
            ).fetchall()
        records: list[PendingDepartureRefsRecord] = []
        for row in rows:
            refs = _parse_pending_delivery_refs(row["delivery_refs_json"])
            if not refs:
                continue
            records.append(
                PendingDepartureRefsRecord(
                    team_id=str(row["team_id"]),
                    person_id=str(row["person_id"]),
                    actor_person_id=str(row["actor_person_id"]),
                    delivery_refs=refs,
                    updated_at_utc=str(row["updated_at_utc"]),
                )
            )
        return records

    def clear_pending_departure_refs(
        self,
        team_id: str,
        person_id: str,
        *,
        deleted_refs: Optional[Sequence[str]] = None,
    ) -> tuple[str, ...]:
        """Remove confirmed departure ``delivery_refs`` (or the whole row when ``deleted_refs is None``, F9/C08/F18)."""

        bind = self._dialect.bind
        with self._connect() as conn:
            self._lock_pending_departure_refs(conn, team_id, person_id)
            if deleted_refs is None:
                conn.execute(
                    f"DELETE FROM gateway_pending_departure_refs WHERE team_id = {bind} AND person_id = {bind}",
                    (team_id, person_id),
                )
                conn.commit()
                return ()
            row = conn.execute(
                f"SELECT delivery_refs_json FROM gateway_pending_departure_refs "
                f"WHERE team_id = {bind} AND person_id = {bind}",
                (team_id, person_id),
            ).fetchone()
            existing = _parse_pending_delivery_refs(row[0] if row is not None else None)
            confirmed = {str(ref) for ref in deleted_refs if isinstance(ref, str) and ref}
            remaining = tuple(sorted(set(existing) - confirmed))
            if not remaining:
                conn.execute(
                    f"DELETE FROM gateway_pending_departure_refs WHERE team_id = {bind} AND person_id = {bind}",
                    (team_id, person_id),
                )
            else:
                conn.execute(
                    f"UPDATE gateway_pending_departure_refs "
                    f"SET delivery_refs_json = {bind}, updated_at_utc = {bind} "
                    f"WHERE team_id = {bind} AND person_id = {bind}",
                    (json.dumps(list(remaining)), utc_now_iso(), team_id, person_id),
                )
            conn.commit()
        return remaining

    def forget_person_records(self, canonical_user_id: str) -> GatewayPersonRecordsDeleted:
        """Delete a removed person's chat sessions, transcripts, sign-ins and preferences in one transaction."""

        bind = self._dialect.bind
        with self._connect() as conn:
            session_keys = self._person_session_keys_in(conn, canonical_user_id)
            paths = tuple(
                str(row[0])
                for row in conn.execute(
                    f"SELECT local_path FROM gateway_attachments WHERE owner_canonical_user_id = {bind}",
                    (canonical_user_id,),
                ).fetchall()
                if row[0]
            )
            paths += tuple(
                path
                for row in conn.execute(
                    f"SELECT result_json FROM gateway_history_cleanups WHERE person_id = {bind}", (canonical_user_id,)
                ).fetchall()
                for path in json.loads(row[0]).get("attachment_paths", [])
            )
            conn.execute(f"DELETE FROM gateway_history_cleanups WHERE person_id = {bind}", (canonical_user_id,))
            transcript = conn.execute(
                f"DELETE FROM gateway_transcript_messages WHERE owner_canonical_user_id = {bind}",
                (canonical_user_id,),
            ).rowcount
            for table in self._PERSON_SESSION_TABLES:
                for session_key in session_keys:
                    conn.execute(f"DELETE FROM {table} WHERE session_key = {bind}", (session_key,))
            sessions = conn.execute(
                f"DELETE FROM gateway_sessions WHERE owner_canonical_user_id = {bind}", (canonical_user_id,)
            ).rowcount
            sign_ins = sum(
                max(conn.execute(f"DELETE FROM {table} WHERE canonical_user_id = {bind}", (canonical_user_id,)).rowcount, 0)
                for table in self._PERSON_TABLES
            )
            conn.commit()
        return GatewayPersonRecordsDeleted(
            sessions=max(sessions, 0),
            transcript_messages=max(transcript, 0),
            sign_ins=sign_ins,
            attachment_paths=paths,
            session_keys=session_keys,
        )

    # -- a person's history clean-up (assistant_gateway.history_cleanup) ----------------

    def delete_history_records(
        self, scope: GatewayHistoryScope, *, removable_thread: Callable[[SessionRecord], bool]
    ) -> GatewayHistoryDeleted:
        """Delete the chat records of one person a clean-up covers, in one transaction.

        Transcript messages, finished requests (never one still running),
        closed questions, attachments, and delivered messages of those
        requests; with ``scope.older_than`` also every other record of the
        person from before it, except in ``scope.kept_conversation_ids``.
        Nothing from after ``scope.selected_at`` is touched. With an order id,
        deletion counts and upload paths are journaled in this transaction;
        retries return that same result without deleting again. A session pointing at the last task of a
        whole deleted conversation stops pointing at it (its next message
        starts the conversation afresh), and a Web Chat thread left empty
        is removed when ``removable_thread`` allows it. Rows are found by
        their owner or their session's owner, as ``forget_person_records`` does.
        """

        deleted = GatewayHistoryDeleted()
        with self._connect() as conn:
            if not isinstance(conn, _BorrowedConnection):
                conn.begin_write()  # reads then writes: take the write lock first
            if scope.order_id:
                bind = self._dialect.bind
                # The insert also serializes concurrent PostgreSQL callers
                # when this order has no journal row yet.
                conn.execute(
                    f"INSERT INTO gateway_history_cleanups (order_id, person_id, result_json) VALUES ({bind}, {bind}, '{{}}') "
                    "ON CONFLICT(order_id) DO NOTHING", (scope.order_id, scope.person_id),
                )
                lock = " FOR UPDATE" if self._dialect is POSTGRES else ""
                saved = conn.execute(
                    f"SELECT person_id, result_json FROM gateway_history_cleanups WHERE order_id={bind}{lock}",
                    (scope.order_id,),
                ).fetchone()
                if saved["person_id"] != scope.person_id:
                    raise PermissionError("The clean-up journal belongs to another person.")
                result = json.loads(saved["result_json"])
                if result:
                    result["attachment_paths"] = tuple(result.get("attachment_paths", ()))
                    return GatewayHistoryDeleted(**result)
            request_ids: set[str] = set()
            paths: list[str] = []
            for cut in scope.conversations:
                where, params = self._history_cut_where(scope, cut, self._history_cut_end(conn, scope, cut))
                request_ids |= self._delete_history_rows(conn, scope, where, params, deleted, paths)
            if scope.older_than:
                where, params = self._history_age_where(scope)
                request_ids |= self._delete_history_rows(conn, scope, where, params, deleted, paths)
            self._delete_history_deliveries(conn, scope, request_ids, deleted)
            self._restart_history_sessions(conn, scope, deleted)
            self._remove_emptied_threads(conn, scope, removable_thread, deleted, paths)
            self._rebuild_agent_trails(conn, scope)
            deleted.attachment_paths = tuple(path for path in paths if path)
            if scope.order_id:
                conn.execute(
                    f"UPDATE gateway_history_cleanups SET result_json={self._dialect.bind} "
                    f"WHERE order_id={self._dialect.bind}", (json.dumps(asdict(deleted)), scope.order_id),
                )
            conn.commit()
        return deleted

    def history_cleanup_order_ids(self) -> tuple[str, ...]:
        """Journal entries whose completed manager orders can be forgotten."""

        with self._connect() as conn:
            return tuple(str(row[0]) for row in conn.execute("SELECT order_id FROM gateway_history_cleanups").fetchall())

    def forget_history_cleanup_order(self, order_id: str) -> None:
        with self._connect() as conn:
            conn.execute(f"DELETE FROM gateway_history_cleanups WHERE order_id={self._dialect.bind}", (order_id,))
            conn.commit()

    def _history_person_clause(self) -> str:
        bind = self._dialect.bind
        return (
            f"(owner_canonical_user_id = {bind} OR session_key IN "
            f"(SELECT session_key FROM gateway_sessions WHERE owner_canonical_user_id = {bind}))"
        )

    def _history_cut_end(self, conn: Any, scope: GatewayHistoryScope, cut: ConversationCut) -> str:
        """Where a conversation's cut ends: before the first kept turn's earliest record, if any.

        The gateway writes a person's message (and its request) a moment
        before the manager starts the turn, so ``cut.until`` alone would
        take the first kept question with it.
        """

        if not cut.keep_correlation_id:
            return cut.until
        bind = self._dialect.bind
        message = conn.execute(
            f"SELECT MIN(created_at_utc) FROM gateway_transcript_messages "
            f"WHERE owner_canonical_user_id = {bind} AND correlation_id = {bind}",
            (scope.person_id, cut.keep_correlation_id),
        ).fetchone()
        request = conn.execute(
            f"SELECT MIN(created_at) FROM gateway_requests WHERE {self._history_person_clause()} "
            f"AND correlation_id = {bind}",
            (scope.person_id, scope.person_id, cut.keep_correlation_id),
        ).fetchone()
        found = [str(row[0]) for row in (message, request) if row is not None and row[0]]
        return min([cut.until, *found])

    def _history_cut_where(
        self, scope: GatewayHistoryScope, cut: ConversationCut, until: str
    ) -> tuple[str, tuple[Any, ...]]:
        bind = self._dialect.bind
        return (
            f"conversation_id = {bind} AND {{time}} < {bind} AND {{time}} < {bind}",
            (cut.conversation_id, until, scope.selected_at),
        )

    def _history_age_where(self, scope: GatewayHistoryScope) -> tuple[str, tuple[Any, ...]]:
        bind = self._dialect.bind
        # Each explicit cut already applied its first-kept-turn boundary.
        # The age sweep covers only other conversations.
        kept = tuple(sorted(set(scope.kept_conversation_ids) | {cut.conversation_id for cut in scope.conversations}))
        keep = (
            f" AND (conversation_id IS NULL OR conversation_id NOT IN ({', '.join(bind for _ in kept)}))" if kept else ""
        )
        return f"{{time}} < {bind} AND {{time}} < {bind}{keep}", (scope.older_than, scope.selected_at, *kept)

    def _delete_history_rows(
        self,
        conn: Any,
        scope: GatewayHistoryScope,
        where: str,
        params: tuple[Any, ...],
        deleted: GatewayHistoryDeleted,
        paths: list[str],
    ) -> set[str]:
        """Delete the person's rows of each chat table matching ``where``; the deleted requests' ids."""

        person = self._history_person_clause()
        owner = (scope.person_id, scope.person_id)
        transcript = f"owner_canonical_user_id = {self._dialect.bind} AND " + where.format(time="created_at_utc")
        chars = conn.execute(
            f"SELECT COALESCE(SUM(LENGTH(content)), 0) FROM gateway_transcript_messages WHERE {transcript}",
            (scope.person_id, *params),
        ).fetchone()
        deleted.transcript_chars += int(chars[0] or 0)
        deleted.transcript_messages += max(
            conn.execute(
                f"DELETE FROM gateway_transcript_messages WHERE {transcript}", (scope.person_id, *params)
            ).rowcount,
            0,
        )
        requests = f"{person} AND COALESCE(run_state, '') <> '{RUN_STATE_RUNNING}' AND " + where.format(time="created_at")
        request_ids = {
            str(row[0])
            for row in conn.execute(
                f"SELECT correlation_id FROM gateway_requests WHERE {requests}", (*owner, *params)
            ).fetchall()
        }
        for batch in _history_batches(sorted(request_ids)):
            marks = ", ".join(self._dialect.bind for _ in batch)
            deleted.requests += max(
                conn.execute(f"DELETE FROM gateway_requests WHERE correlation_id IN ({marks})", tuple(batch)).rowcount,
                0,
            )
            conn.execute(f"DELETE FROM gateway_held_guidance WHERE target_correlation_id IN ({marks})", tuple(batch))
        questions = f"{person} AND status <> {self._dialect.bind} AND " + where.format(time="created_at")
        deleted.questions += max(
            conn.execute(
                f"DELETE FROM gateway_questions WHERE {questions}", (*owner, PendingQueryStatus.OPEN.value, *params)
            ).rowcount,
            0,
        )
        attachments = f"{person} AND " + where.format(time="created_at")
        paths += [
            str(row[0])
            for row in conn.execute(
                f"SELECT local_path FROM gateway_attachments WHERE {attachments}", (*owner, *params)
            ).fetchall()
        ]
        deleted.attachments += max(
            conn.execute(f"DELETE FROM gateway_attachments WHERE {attachments}", (*owner, *params)).rowcount, 0
        )
        return request_ids

    def _delete_history_deliveries(
        self, conn: Any, scope: GatewayHistoryScope, request_ids: set[str], deleted: GatewayHistoryDeleted
    ) -> None:
        """Delivered messages of the deleted requests, and with an age, the person's other delivered ones."""

        bind = self._dialect.bind
        for batch in _history_batches(sorted(request_ids)):
            marks = ", ".join(bind for _ in batch)
            deleted.deliveries += max(
                conn.execute(
                    f"DELETE FROM gateway_deliveries WHERE status <> 'pending' AND correlation_id IN ({marks})",
                    tuple(batch),
                ).rowcount,
                0,
            )
        if not scope.older_than:
            return
        kept = tuple(sorted(set(scope.kept_conversation_ids) | {cut.conversation_id for cut in scope.conversations}))
        keep = (
            " AND (correlation_id IS NULL OR correlation_id NOT IN (SELECT correlation_id FROM gateway_requests "
            f"WHERE conversation_id IN ({', '.join(bind for _ in kept)})))"
            if kept
            else ""
        )
        deleted.deliveries += max(
            conn.execute(
                f"DELETE FROM gateway_deliveries WHERE {self._history_person_clause()} AND status <> 'pending' "
                f"AND created_at < {bind} AND created_at < {bind}{keep}",
                (scope.person_id, scope.person_id, scope.older_than, scope.selected_at, *kept),
            ).rowcount,
            0,
        )

    def _restart_history_sessions(self, conn: Any, scope: GatewayHistoryScope, deleted: GatewayHistoryDeleted) -> None:
        """Sessions stop following up the last task of a deleted conversation; their next message starts afresh."""

        bind = self._dialect.bind
        now = utc_now_iso()
        for cut in scope.conversations:
            if not cut.whole or not cut.latest_task_id:
                continue
            deleted.sessions_restarted += max(
                conn.execute(
                    f"UPDATE gateway_sessions SET last_task_id = NULL, updated_at = {bind} "
                    f"WHERE owner_canonical_user_id = {bind} AND conversation_id = {bind} AND last_task_id = {bind}",
                    (now, scope.person_id, cut.conversation_id, cut.latest_task_id),
                ).rowcount,
                0,
            )
            conn.execute(
                f"UPDATE gateway_session_conversations SET last_task_id = NULL, updated_at = {bind} "
                f"WHERE conversation_id = {bind} AND last_task_id = {bind}",
                (now, cut.conversation_id, cut.latest_task_id),
            )

    def _rebuild_agent_trails(self, conn: Any, scope: GatewayHistoryScope) -> None:
        """Rebuild the agent trail of each of the person's threads that has one, so deleted requests leave no
        triangles."""

        bind = self._dialect.bind
        rows = conn.execute(
            f"SELECT session_key FROM gateway_sessions WHERE owner_canonical_user_id = {bind} "
            "AND agent_trail_json IS NOT NULL ORDER BY session_key",
            (scope.person_id,),
        ).fetchall()
        for row in rows:
            rebuild_thread_trail(conn, self._dialect, str(row["session_key"]), logger=self._logger)

    def _remove_emptied_threads(
        self,
        conn: Any,
        scope: GatewayHistoryScope,
        removable_thread: Callable[[SessionRecord], bool],
        deleted: GatewayHistoryDeleted,
        paths: list[str],
    ) -> None:
        """Remove the person's threads a whole deleted conversation left empty, when the caller allows it.

        Kept: a thread with any message left, a request still running, or a
        schedule that delivers into it.
        """

        bind = self._dialect.bind
        whole = [cut.conversation_id for cut in scope.conversations if cut.whole]
        for batch in _history_batches(whole):
            marks = ", ".join(bind for _ in batch)
            rows = conn.execute(
                f"SELECT {_SESSION_COLUMNS} FROM gateway_sessions "
                f"WHERE owner_canonical_user_id = {bind} AND conversation_id IN ({marks})",
                (scope.person_id, *batch),
            ).fetchall()
            for row in rows:
                session = SessionRecord(**dict(row))
                if removable_thread(session) and not self._thread_in_use(conn, session.session_key):
                    paths += self._remove_thread(conn, session.session_key)
                    deleted.sessions_removed += 1

    def _remove_thread(self, conn: Any, session_key: str) -> list[str]:
        """Delete one emptied thread's session rows (as ``forget_person_records`` does); its upload paths."""

        bind = self._dialect.bind
        key = (session_key,)
        paths = [
            str(item[0])
            for item in conn.execute(f"SELECT local_path FROM gateway_attachments WHERE session_key = {bind}", key).fetchall()
        ]
        for table in self._PERSON_SESSION_TABLES:
            conn.execute(f"DELETE FROM {table} WHERE session_key = {bind}", key)
        conn.execute(f"DELETE FROM gateway_sessions WHERE session_key = {bind}", key)
        return paths

    def _thread_in_use(self, conn: Any, session_key: str) -> bool:
        bind = self._dialect.bind
        checks = (
            f"SELECT 1 FROM gateway_transcript_messages WHERE session_key = {bind} LIMIT 1",
            f"SELECT 1 FROM gateway_requests WHERE session_key = {bind} AND run_state = '{RUN_STATE_RUNNING}' LIMIT 1",
            f"SELECT 1 FROM gateway_scheduled_targets WHERE session_key = {bind} LIMIT 1",
            f"SELECT 1 FROM gateway_deliveries WHERE session_key = {bind} AND status = 'pending' LIMIT 1",
        )
        return any(conn.execute(sql, (session_key,)).fetchone() is not None for sql in checks)

    def list_team_members(
        self,
        team_id: str,
    ) -> list[GatewayUserTeamMembershipRecord]:
        """Active memberships of active users in the team."""

        bind = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT membership.canonical_user_id, membership.team_id, membership.role,
                       membership.status, membership.created_at_utc, membership.updated_at_utc
                FROM gateway_user_team_memberships AS membership
                INNER JOIN gateway_users AS gateway_user
                    ON gateway_user.canonical_user_id = membership.canonical_user_id
                   AND gateway_user.status = 'active'
                WHERE membership.team_id = {bind} AND membership.status = 'active'
                ORDER BY membership.canonical_user_id ASC
                """,
                (team_id,),
            ).fetchall()
        return [GatewayUserTeamMembershipRecord(**dict(row)) for row in rows]

    def list_team_people(
        self,
        team_id: str,
    ) -> list[GatewayTeamPersonRecord]:
        """Everyone with a membership in the team, whatever its status, with their own status."""

        bind = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT membership.canonical_user_id, membership.team_id, membership.role,
                       membership.status AS membership_status,
                       gateway_user.status AS person_status,
                       gateway_user.display_name AS display_name
                FROM gateway_user_team_memberships AS membership
                INNER JOIN gateway_users AS gateway_user
                    ON gateway_user.canonical_user_id = membership.canonical_user_id
                WHERE membership.team_id = {bind}
                ORDER BY membership.canonical_user_id ASC
                """,
                (team_id,),
            ).fetchall()
        return [GatewayTeamPersonRecord(**dict(row)) for row in rows]

    def create_link_code(
        self,
        *,
        link_code_hash: str,
        canonical_user_id: str,
        expires_at_utc: str,
        created_by_channel: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> GatewayUserLinkCodeRecord:
        now = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_user_link_codes (
                    link_code_hash, canonical_user_id, expires_at_utc, consumed_at_utc,
                    created_at_utc, created_by_channel, metadata_json
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, NULL, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                """,
                (
                    link_code_hash,
                    canonical_user_id,
                    expires_at_utc,
                    now,
                    created_by_channel,
                    _json_dumps(metadata),
                ),
            )
            conn.commit()
            row = conn.execute(
                f"""
                SELECT link_code_hash, canonical_user_id, expires_at_utc, consumed_at_utc,
                       created_at_utc, created_by_channel, metadata_json
                FROM gateway_user_link_codes
                WHERE link_code_hash = {self._dialect.bind}
                """,
                (link_code_hash,),
            ).fetchone()
        return GatewayUserLinkCodeRecord(**dict(row))

    def consume_link_code(
        self,
        *,
        link_code_hash: str,
        now_utc: Optional[str] = None,
    ) -> Optional[GatewayUserLinkCodeRecord]:
        now = now_utc or utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT link_code_hash, canonical_user_id, expires_at_utc, consumed_at_utc,
                       created_at_utc, created_by_channel, metadata_json
                FROM gateway_user_link_codes
                WHERE link_code_hash = {self._dialect.bind}
                  AND consumed_at_utc IS NULL
                  AND expires_at_utc > {self._dialect.bind}
                LIMIT 1
                """,
                (link_code_hash, now),
            ).fetchone()
            if not row:
                return None
            # Guarded like consume_web_user_invite: only the use that marks the
            # code used gets it, even if another use read it unused first.
            cursor = conn.execute(
                f"""
                UPDATE gateway_user_link_codes
                SET consumed_at_utc = {self._dialect.bind}
                WHERE link_code_hash = {self._dialect.bind}
                  AND consumed_at_utc IS NULL
                  AND expires_at_utc > {self._dialect.bind}
                """,
                (now, link_code_hash, now),
            )
            if cursor.rowcount <= 0:
                conn.rollback()
                return None
            conn.commit()
        return GatewayUserLinkCodeRecord(**dict(row))

    def record_gateway_user_event(
        self,
        *,
        event_type: str,
        canonical_user_id: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> str:
        event_id = new_id("gw_user_evt")
        with self._connect() as conn:
            conn.execute(
                f"""
                INSERT INTO gateway_user_events (
                    event_id, event_type, canonical_user_id, payload_json, created_at_utc
                ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
                """,
                (
                    event_id,
                    event_type,
                    canonical_user_id,
                    _json_dumps(payload),
                    utc_now_iso(),
                ),
            )
            conn.commit()
        return event_id

    def gateway_user_event_types(self, *, canonical_user_id: str, event_types: Sequence[str]) -> set[str]:
        """Which of ``event_types`` were ever recorded for the person (for example a first-time setup shown)."""

        wanted = tuple(dict.fromkeys(str(item) for item in event_types))
        if not wanted:
            return set()
        binds = ", ".join(self._dialect.bind for _ in wanted)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT event_type FROM gateway_user_events "
                f"WHERE canonical_user_id = {self._dialect.bind} AND event_type IN ({binds})",
                (canonical_user_id, *wanted),
            ).fetchall()
        return {str(row[0]) for row in rows}


class SqliteGatewayStateRepository(_RelationalGatewayStateRepository, SqliteRepositoryMixin):
    """SQLite lifecycle and database-specific operations.

    ``_RelationalGatewayStateRepository`` must precede ``SqliteRepositoryMixin`` so its
    borrowed-transaction ``_connect()`` wins over the mixin's raw ``_connect()``.
    """

    _sqlite_row_factory = sqlite3.Row

    def __init__(self, db_path: str, logger: Optional[logging.Logger] = None):
        self._active_transaction: ContextVar[_ActiveRepositoryTransaction | None] = ContextVar(
            f"gateway_state_transaction_{id(self)}",
            default=None,
        )
        SqliteRepositoryMixin.__init__(self, db_path, logger=logger)

    def _open_connection(self) -> sqlite3.Connection:
        return SqliteRepositoryMixin._connect(self)


class PostgresGatewayStateRepository(_RelationalGatewayStateRepository, PostgresRepositoryMixin):
    """Postgres implementation for gateway session and delivery state.

    ``_RelationalGatewayStateRepository`` must precede ``PostgresRepositoryMixin`` so its
    borrowed-transaction ``_connect()`` wins over the mixin's raw ``_connect()``.
    """

    def __init__(self, dsn: str, logger: Optional[logging.Logger] = None):
        self._active_transaction: ContextVar[_ActiveRepositoryTransaction | None] = ContextVar(
            f"gateway_state_transaction_{id(self)}",
            default=None,
        )
        PostgresRepositoryMixin.__init__(self, dsn, logger=logger)

    def _open_connection(self) -> PostgresConnection:
        return PostgresRepositoryMixin._connect(self)


def create_gateway_state_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> GatewayStateRepository:
    return create_backend_repository(
        storage_settings,
        repository_name="GatewayStateRepository",
        sqlite_cls=SqliteGatewayStateRepository,
        postgres_cls=PostgresGatewayStateRepository,
        logger=logger,
    )
