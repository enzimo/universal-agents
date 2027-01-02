"""Backend-neutral repository for team/user pinned memory facts.

Tables (in the manager database):

- ``pinned_memory_facts_active``: the active facts, keyed by bank, owner (the
  team for coremem, the person for usermem) and a small number
  (``memory_id``) people and agents use to name a fact. A deleted fact's
  number is given to the next new fact, so the number is a display label;
  each fact also has an internal id (``fact_uuid``) that is never reused.
- ``pinned_memory_fact_events``: every create, replace, delete, expiry and
  undo, with the fact before and after it.

Rules, all checked inside one write transaction:

- **Writers take turns.** Every change first takes the store's write lock
  (``BEGIN IMMEDIATE`` in SQLite, a transaction advisory lock in PostgreSQL,
  ``PINNED_MEMORY_WRITE_LOCK_KEY``), then reads what it changes. A create
  therefore picks a free number no other create can take at the same moment,
  and a check and the change it guards cannot be separated by another writer.
  Memory writes are rare and short, so one lock for the store is enough.
- **A change names the version it is based on.** A fact's version is its
  record digest (``pinned_memory_record_digest``): bank, owner, number,
  internal id and last change time. A replace or delete given a digest acts
  only while the fact still has it, so a change based on an older read, or
  aimed at a number that now holds another fact, is refused
  (``PinnedMemoryConflictError``) and changes nothing. Agent tools must pass
  it (``custom_agents.pinned_memory_runtime``); people's own commands name
  the fact by the number they see.
- **Undo reverses only the current state.** An event is undone only while
  the fact is still as that event left it: after a create or replace, the
  fact still holds what that event saved (so changes can be undone one after
  another, latest first); after a delete or expiry, the fact is still gone,
  its number is free and nothing happened to it since. Otherwise undo is
  refused, so it never restores an older copy over a later change.
- **Separate requests are checked too.** Every create, replace, delete and
  undo names its writer (``MemoryWriter``) and is checked and recorded in the
  change ledger in the same transaction (``storage.change_ledger``, fields in
  ``storage.pinned_memory_changes``). A person's request is refused once for
  another writer's change it has not seen, with a brief; after that it may
  change only the fields that change did not set. A refused change rolls back,
  then what the request was shown is saved in a transaction of its own. The
  version check runs first: a change based on an older read is
  ``changed_since_read`` whoever made the newer change.
- **Fact summaries are derived data bound to exact text.** Writing a summary
  takes the store's write lock and checks ``expected_record_digest`` inside the
  same transaction, but never changes ``updated_at_utc``, ``record_digest``,
  ``pinned_memory_fact_events``, undo eligibility, or ``change_ledger``.
  Summaries are cleared whenever a replace or undo changes ``fact_text`` (or
  deletes the fact), and preserved when a tag, metadata, or validity-only edit
  or undo leaves ``fact_text`` unchanged.
- **A personal fact can be marked sensitive** (``ua_kernel.memory_sensitivity``).
  The mark is one of the fact's fields: changing it is a replace, with an event
  and a new version. An agent never replaces a mark the person set, in a replace
  or an undo, and never turns sensitive into ordinary. New fact text needs a new
  review unless the fact is sensitive or the person wrote it and chose the mark.
  The columns stay empty until somebody reviews the fact, which is also how
  facts from releases before the mark read.
"""

from __future__ import annotations

from storage.read_only import repositories_are_read_only

from storage.sql_dialect import SqlDialect

import hashlib
import hmac
import json
import logging
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Any, Collection, Iterator, Mapping, Optional, Protocol, Sequence

from id_generation import new_id
from ua_kernel.memory_sensitivity import (
    SENSITIVE,
    SET_BY_AGENT,
    SET_BY_PERSON,
    UNREVIEWED,
    PersonChoseMarkError,
    SensitivityMark,
    checked_mark,
    checked_setter,
    mark_refusal,
    next_mark,
    only_the_person_may,
    shown_as_sensitive,
    stored_mark,
)
from custom_messages.contracts.control_v1 import PINNED_MEMORY_SORT_NEWEST
from custom_messages.enums import ChangeRefusal

from .artifact_repository import (
    REF_KIND_MEMORY,
    extract_artifact_paths_from_payload,
    release_artifact_references_for_targets_in_tx,
    sync_artifact_references_for_target_in_tx,
)
from .change_ledger import ChangeRefused, ChangeWriterKind, PlannedChange, check_change, ensure_ledger_tables, record_change, save_review
from .config import StorageSettings
from .operation_outcomes import (
    CommandOutcome,
    StoredOutcome,
    ensure_outcome_table,
    purge_expired,
    save_refusal,
    stored_outcome,
)
from .coordination_repository import on_record_removed, parse_utc
from .conversation_repository import (
    clear_stored_layer2_snapshots_in_tx,
    ensure_conversation_epoch_columns,
    lock_conversation_threads_for_snapshot_clear_in_tx,
)
from .pinned_memory_changes import (
    MemoryWriter,
    fact_coordination_key,
    pinned_memory_record_digest_values,
    planned_creation,
    planned_removal,
    planned_update,
)
from .postgres_connection import (
    PINNED_MEMORY_WRITE_LOCK_KEY,
    DatabaseRow,
    ensure_storage_parent_dir,
)
from .repository_base import (
    PostgresRepositoryMixin,
    SqliteRepositoryMixin,
    create_backend_repository,
)
from .row_codecs import json_dumps_sorted, utc_now_iso
from .schema_setup import begin_schema_setup
from .table_columns import ensure_column

COREMEM_BANK = "coremem"
USERMEM_BANK = "usermem"
PinnedMemoryDatabaseRow = sqlite3.Row | DatabaseRow


class PinnedMemoryConflictError(ValueError):
    """The fact is no longer the version a change or an undo was based on; nothing was changed.

    Agent tools report it with the shared reason ``changed_since_read``
    (``custom_messages.enums.ChangeRefusal``); the gateway reports it as a
    conflict. A ``ValueError`` like the repository's other refusals.
    """


class PinnedMemoryNotFoundError(ValueError):
    """The fact or event a change names does not exist (in this bank and scope); nothing was changed.

    A ``ValueError`` like the repository's other refusals; the team services answer
    it as ``not_found`` rather than ``invalid_request``.
    """


class PinnedMemoryInputError(ValueError):
    """The command itself is wrong (a missing field, bad tags, a time that cannot be read,
    an event that cannot be undone); nothing was changed.

    A ``ValueError`` like the repository's other refusals. The team services answer it as
    ``invalid_request`` and store that answer; any other ``ValueError`` from the store is a
    fault in stored data or in the code, answered ``runtime_error`` and logged
    (``team_services.memory``).
    """


class PinnedMemoryCapacityError(ValueError):
    """The bank already holds its maximum number of facts for this team or person.

    A ``ValueError`` like the repository's other input errors, so existing
    callers keep working; callers that must report "no room" separately from
    bad input (the memory import) catch this type.
    """


# What a fact holds, which undo compares with what an event saved (the fact
# itself, its text, validity, tags, metadata and import key; not when or from
# where it was last changed).
_FACT_CONTENT_COLUMNS = (
    "fact_uuid",
    "fact_text",
    "valid_from_utc",
    "invalid_after_utc",
    "tags_json",
    "metadata_json",
    "source_key",
)
# Derived fact-summary columns added to pinned_memory_facts_active.
# Stored beside the full fact text; cleared when fact_text changes or on undo.
_SUMMARY_COLUMNS_DDL: tuple[tuple[str, str], ...] = (
    ("summary_text", "TEXT"),
    ("summary_source_sha256", "TEXT"),
    ("summary_attempt_sha256", "TEXT"),
    ("summary_attempt_count", "INTEGER NOT NULL DEFAULT 0"),
    ("summary_attempt_job_id", "TEXT"),
    ("summary_declined_sha256", "TEXT"),
)
_SUMMARY_COLUMN_NAMES: frozenset[str] = frozenset(name for name, _ in _SUMMARY_COLUMNS_DDL)


# The fact's mark, who set it, and when the person was told an agent marked it
# sensitive. Empty until somebody reviews the fact.
_SENSITIVITY_COLUMNS: tuple[str, ...] = ("sensitivity", "sensitivity_set_by", "sensitivity_told_at_utc")


def _stored_mark(row: Mapping[str, Any]) -> SensitivityMark:
    data = dict(row)  # events saved before the mark existed have no such keys
    mark, _anomalous = stored_mark(data.get("sensitivity"), data.get("sensitivity_set_by"))
    return mark


def _became_sensitive(bank: str, before_row: Mapping[str, Any], after_sensitivity: Optional[str]) -> bool:
    """Whether a usermem mutation transitioned a fact from ordinary to sensitive/unreviewed."""

    return (
        bank == USERMEM_BANK
        and not shown_as_sensitive(_stored_mark(before_row).value)
        and shown_as_sensitive(after_sensitivity)
    )


def _mark_columns(mark: SensitivityMark, *, previous: Mapping[str, Any]) -> dict[str, Any]:
    """The columns that store ``mark``; the person is told once per newly marked fact."""

    before = dict(previous)
    newly_sensitive = mark.value == SENSITIVE and before.get("sensitivity") != SENSITIVE
    return {
        "sensitivity": mark.value,
        "sensitivity_set_by": mark.set_by,
        "sensitivity_told_at_utc": None if newly_sensitive else before.get("sensitivity_told_at_utc"),
    }


def _strip_summary_columns(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    """Omit derived summary and tracking columns from event archive snapshots."""
    return {key: value for key, value in snapshot.items() if key not in _SUMMARY_COLUMN_NAMES}
# Who removes expired facts, in their expiry events.
_PRUNER_ACTOR = {"kind": "system", "id": "pinned_memory_pruner", "display_name": "Pinned Memory Pruner"}


def fact_text_sha256(fact_text: str) -> str:
    """Exact UTF-8 SHA-256 hex digest of a fact's stored text."""
    return hashlib.sha256(str(fact_text).encode("utf-8")).hexdigest()


def _json_dumps(value: Any, *, default: Any) -> str:
    return json_dumps_sorted(value if value is not None else default)


@dataclass(frozen=True)
class PinnedMemoryFactRow:
    bank: str
    team_id: str
    canonical_user_id: str
    memory_id: int
    fact_uuid: str
    fact_text: str
    valid_from_utc: str
    invalid_after_utc: Optional[str]
    tags_json: str
    metadata_json: str
    source_conversation_id: Optional[str]
    source_task_id: Optional[str]
    source_turn_index: Optional[int]
    source_gateway_session_key: Optional[str]
    source_channel_name: Optional[str]
    source_chat_id: Optional[str]
    source_thread_id: Optional[str]
    created_by_kind: str
    created_by_id: Optional[str]
    created_by_display_name: Optional[str]
    created_at_utc: str
    updated_at_utc: str
    source_key: Optional[str] = None
    summary_text: Optional[str] = None
    summary_source_sha256: Optional[str] = None
    summary_attempt_sha256: Optional[str] = None
    summary_attempt_count: int = 0
    summary_attempt_job_id: Optional[str] = None
    summary_declined_sha256: Optional[str] = None
    sensitivity: Optional[str] = None
    sensitivity_set_by: Optional[str] = None
    sensitivity_told_at_utc: Optional[str] = None

    @property
    def tags(self) -> list[str]:
        return list(json.loads(self.tags_json or "[]"))

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(json.loads(self.metadata_json or "{}"))

    def has_current_summary(self) -> bool:
        """Whether ``summary_text`` summarizes this fact's exact current ``fact_text``."""
        if not self.summary_text or not self.summary_text.strip():
            return False
        if not self.summary_source_sha256:
            return False
        return hmac.compare_digest(self.summary_source_sha256, fact_text_sha256(self.fact_text))

    @property
    def current_summary_text(self) -> Optional[str]:
        """The stored summary when it matches the current ``fact_text``, else ``None``."""
        return self.summary_text if self.has_current_summary() else None


@dataclass(frozen=True)
class PinnedMemoryEventRow:
    event_id: str
    event_type: str
    bank: str
    team_id: str
    canonical_user_id: str
    memory_id: int
    fact_uuid: Optional[str]
    before_json: str
    after_json: str
    source_conversation_id: Optional[str]
    source_task_id: Optional[str]
    source_gateway_session_key: Optional[str]
    source_channel_name: Optional[str]
    source_chat_id: Optional[str]
    source_thread_id: Optional[str]
    actor_kind: str
    actor_id: Optional[str]
    actor_display_name: Optional[str]
    created_at_utc: str


@dataclass(frozen=True)
class PinnedMemoryWriteResult:
    """The fact and event captured by one write, before its transaction releases the lock.

    A delete returns the removed fact. An idempotent create with an existing
    source key returns that fact with no event because it made no change.
    """

    fact: PinnedMemoryFactRow
    event_id: Optional[str]


def pinned_memory_record_digest(row: PinnedMemoryFactRow) -> str:
    """The version of one stored fact, which a change names to act only on that version.

    Readers show it as ``record_digest`` (the Settings page, agent memory
    tools and memory reviews). It covers the fact's identity (bank, owner,
    number and internal id) and its last change time, so it changes with every
    change, and a fact that later takes the same number has another one. The
    internal id itself is never shown.
    """

    return pinned_memory_record_digest_values(asdict(row))


class PinnedMemoryRepository(Protocol):
    def list_coremem(self, *, team_id: str, now_utc: Optional[str] = None, sort: str = "memory_id") -> list[PinnedMemoryFactRow]: ...

    def list_usermem(self, *, canonical_user_id: str, now_utc: Optional[str] = None, sort: str = "memory_id") -> list[PinnedMemoryFactRow]: ...

    def list_unexpired_facts(self, *, now_utc: Optional[str] = None) -> list[PinnedMemoryFactRow]: ...

    def create_coremem(self, *, team_id: str, fact_text: str, capacity: int, **kwargs: Any) -> PinnedMemoryWriteResult: ...

    def create_usermem(self, *, canonical_user_id: str, fact_text: str, capacity: int, **kwargs: Any) -> PinnedMemoryWriteResult: ...

    def replace_coremem(self, *, team_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]: ...

    def replace_usermem(self, *, canonical_user_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]: ...

    def delete_coremem(self, *, team_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]: ...

    def delete_usermem(self, *, canonical_user_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]: ...

    def summarize_coremem(
        self,
        *,
        team_id: str,
        memory_id: int,
        summary_text: str,
        expected_record_digest: str,
        max_summary_chars: int,
        allowed_fact_text_hashes: Optional[Collection[str]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]: ...

    def summarize_usermem(
        self,
        *,
        canonical_user_id: str,
        memory_id: int,
        summary_text: str,
        expected_record_digest: str,
        max_summary_chars: int,
        allowed_fact_text_hashes: Optional[Collection[str]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]: ...

    def clear_summary_coremem(
        self,
        *,
        team_id: str,
        memory_id: int,
        expected_record_digest: str,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]: ...

    def clear_summary_usermem(
        self,
        *,
        canonical_user_id: str,
        memory_id: int,
        expected_record_digest: str,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]: ...

    def record_summary_attempts(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        expected_hashes: Mapping[int, str],
        review_job_id: str,
    ) -> int: ...

    def mark_summary_declined(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        expected_hashes: Mapping[int, str],
        review_job_id: str,
    ) -> list[int]: ...

    def record_summary_attempt_failure(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        expected_hashes: Mapping[int, str],
        review_job_id: str,
        max_attempts: int,
        count_as_failure: bool = True,
    ) -> tuple[list[int], list[int]]: ...

    def mark_sensitivity_told(self, *, canonical_user_id: str, fact_uuids: Collection[str]) -> int: ...

    def prune_expired(self, *, now_utc: Optional[str] = None) -> int: ...

    def get_event(self, event_id: str) -> Optional[PinnedMemoryEventRow]: ...

    def get_latest_event(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        memory_id: int,
        event_type: Optional[str] = None,
    ) -> Optional[PinnedMemoryEventRow]: ...

    def undo_memory_event(
        self,
        event_id: str,
        *,
        writer: MemoryWriter,
        source: Optional[dict[str, Any]] = None,
        actor: Optional[dict[str, Any]] = None,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]: ...

    def save_command_refusal(self, command_outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]: ...

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]: ...

    def purge_command_outcomes(self, now: datetime) -> int: ...


@dataclass(frozen=True)
class _Undo:
    """One undo in progress: its write transaction, the event, and the fact now at the event's number."""

    conn: Any
    event: PinnedMemoryEventRow
    current: Optional[PinnedMemoryDatabaseRow]
    now: str
    source: dict[str, Any]
    actor: dict[str, Any]
    writer: MemoryWriter
    threads_already_locked: bool = False
    deferred_artifact_releases: Optional[list[str]] = None
    deferred_coordination_removals: Optional[list[tuple[str, str, str, Any]]] = None


class _RelationalPinnedMemoryRepository:
    _dialect: SqlDialect
    _logger: logging.Logger

    def _connect(self) -> Any:
        raise NotImplementedError

    @contextmanager
    def _write(self) -> Iterator[Any]:
        """One write transaction that holds the store's write lock from its first statement (module docstring)."""

        with self._connect() as conn:
            conn.begin_write()
            yield conn
            conn.commit()

    @contextmanager
    def _checked_write(self, command_outcome: Optional[CommandOutcome] = None) -> Iterator[Any]:
        """A write whose change is checked in the change ledger (module docstring).

        A refused change raises ``ChangeRefused`` inside the transaction, which
        then rolls back; what the request was shown is saved afterwards, and
        the refusal goes on to the caller. With ``command_outcome`` (a person's
        command from the team services), a command already answered raises
        ``OutcomeAlreadyStored`` under the lock before anything changes
        (``storage.operation_outcomes``).
        """

        try:
            with self._write() as conn:
                if command_outcome is not None:
                    command_outcome.raise_if_stored(conn, self._dialect)
                yield conn
        except ChangeRefused as refused:
            self._save_review(refused)
            raise

    def save_command_refusal(self, command_outcome: CommandOutcome, reply: dict[str, Any]) -> Optional[StoredOutcome]:
        """Store a refused command's reply in a transaction of its own (``storage.operation_outcomes``).

        Returns what is stored under the command's key now (``save_refusal``); a failed write raises.
        """

        with self._write() as conn:
            return save_refusal(conn, self._dialect, command_outcome, reply)

    def stored_command_outcome(self, command_outcome: CommandOutcome) -> Optional[StoredOutcome]:
        """The reply already stored for this command's retry key, read without the write lock."""

        with self._connect() as conn:
            return stored_outcome(conn, self._dialect, command_outcome.team_id, command_outcome.retry_key)

    def purge_command_outcomes(self, now: datetime) -> int:
        """Delete stored replies past their retention (``storage.operation_outcomes``); how many were deleted."""

        with self._write() as conn:
            return purge_expired(conn, self._dialect, now)

    def _save_review(self, refused: ChangeRefused) -> None:
        if refused.review is None or repositories_are_read_only():
            return
        try:
            with self._write() as conn:
                save_review(conn, self._dialect, refused.review)
        except Exception:
            # The refusal still stands; without the saved review the request is shown the same change again.
            self._logger.exception(
                "Could not save what a refused request was shown. event=pinned_memory_ledger_review_failed "
                "request_id=%s case_id=%s",
                refused.review.request_id,
                refused.review.case_id,
            )

    def _check_ledger(self, conn: Any, writer: MemoryWriter, planned: PlannedChange, *, now: str) -> None:
        check_change(
            conn, self._dialect, team_id=writer.team_id, writer=writer.writer, change=planned,
            now=datetime.fromisoformat(now),
        )

    def _record_ledger(
        self, conn: Any, writer: MemoryWriter, planned: PlannedChange, *, version: str, now: str
    ) -> None:
        record_change(
            conn, self._dialect, team_id=writer.team_id, writer=writer.writer, change=planned, version=version,
            now=datetime.fromisoformat(now),
        )

    def _init_schema(self) -> None:
        if repositories_are_read_only():
            return
        ensure_storage_parent_dir(self._db_path)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pinned_memory_facts_active (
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
                    summary_text TEXT,
                    summary_source_sha256 TEXT,
                    summary_attempt_sha256 TEXT,
                    summary_attempt_count INTEGER NOT NULL DEFAULT 0,
                    summary_attempt_job_id TEXT,
                    summary_declined_sha256 TEXT,
                    sensitivity TEXT,
                    sensitivity_set_by TEXT,
                    sensitivity_told_at_utc TEXT,
                    PRIMARY KEY (bank, team_id, canonical_user_id, memory_id)
                )
                """
            )
            ensure_column(conn, "pinned_memory_facts_active", "source_key", "TEXT", logger=self._logger)
            for column_name, column_type in _SUMMARY_COLUMNS_DDL:
                ensure_column(conn, "pinned_memory_facts_active", column_name, column_type, logger=self._logger)
            for column_name in _SENSITIVITY_COLUMNS:
                ensure_column(conn, "pinned_memory_facts_active", column_name, "TEXT", logger=self._logger)
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pinned_memory_active_scope
                ON pinned_memory_facts_active(bank, team_id, canonical_user_id, valid_from_utc, memory_id)
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_pinned_memory_active_source_key
                ON pinned_memory_facts_active(bank, team_id, canonical_user_id, source_key)
                WHERE source_key IS NOT NULL AND source_key != ''
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pinned_memory_fact_events (
                    event_id TEXT PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    bank TEXT NOT NULL,
                    team_id TEXT NOT NULL DEFAULT '',
                    canonical_user_id TEXT NOT NULL DEFAULT '',
                    memory_id INTEGER NOT NULL,
                    fact_uuid TEXT,
                    before_json TEXT NOT NULL DEFAULT '{}',
                    after_json TEXT NOT NULL DEFAULT '{}',
                    source_conversation_id TEXT,
                    source_task_id TEXT,
                    source_gateway_session_key TEXT,
                    source_channel_name TEXT,
                    source_chat_id TEXT,
                    source_thread_id TEXT,
                    actor_kind TEXT NOT NULL,
                    actor_id TEXT,
                    actor_display_name TEXT,
                    created_at_utc TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_pinned_memory_events_scope
                ON pinned_memory_fact_events(bank, team_id, canonical_user_id, created_at_utc DESC)
                """
            )
            # Fact changes are checked and recorded in the change ledger, in the same transaction.
            ensure_ledger_tables(conn, self._dialect)
            # People's commands from the team services store their replies in the same transaction too.
            ensure_outcome_table(conn)
            ensure_conversation_epoch_columns(conn, self._dialect, logger=self._logger)
            conn.commit()


    def list_coremem(self, *, team_id: str, now_utc: Optional[str] = None, sort: str = "memory_id") -> list[PinnedMemoryFactRow]:
        return self._list(bank=COREMEM_BANK, team_id=team_id, canonical_user_id="", now_utc=now_utc, sort=sort)

    def list_usermem(self, *, canonical_user_id: str, now_utc: Optional[str] = None, sort: str = "memory_id") -> list[PinnedMemoryFactRow]:
        return self._list(bank=USERMEM_BANK, team_id="", canonical_user_id=canonical_user_id, now_utc=now_utc, sort=sort)

    def list_unexpired_facts(self, *, now_utc: Optional[str] = None) -> list[PinnedMemoryFactRow]:
        """Every team and personal fact that has not expired, without changing anything.

        Unlike the ``list_*`` methods this does not prune expired facts (a
        write) and it includes facts that only take effect later, because the
        memory export must read a running instance without changing it and
        must carry scheduled facts too. Expired rows that the pruner has not
        removed yet are left out, as the next prune would remove them.
        """

        now = now_utc or utc_now_iso()
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM pinned_memory_facts_active
                WHERE invalid_after_utc IS NULL OR invalid_after_utc > {self._dialect.bind}
                ORDER BY bank ASC, team_id ASC, canonical_user_id ASC, memory_id ASC
                """,
                (now,),
            ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def create_coremem(self, *, team_id: str, fact_text: str, capacity: int, **kwargs: Any) -> PinnedMemoryWriteResult:
        return self._create(bank=COREMEM_BANK, team_id=team_id, canonical_user_id="", fact_text=fact_text, capacity=capacity, **kwargs)

    def create_usermem(self, *, canonical_user_id: str, fact_text: str, capacity: int, **kwargs: Any) -> PinnedMemoryWriteResult:
        return self._create(bank=USERMEM_BANK, team_id="", canonical_user_id=canonical_user_id, fact_text=fact_text, capacity=capacity, **kwargs)

    def replace_coremem(self, *, team_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]:
        return self._replace(bank=COREMEM_BANK, team_id=team_id, canonical_user_id="", memory_id=memory_id, **kwargs)

    def replace_usermem(self, *, canonical_user_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]:
        return self._replace(bank=USERMEM_BANK, team_id="", canonical_user_id=canonical_user_id, memory_id=memory_id, **kwargs)

    def delete_coremem(self, *, team_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]:
        return self._delete(bank=COREMEM_BANK, team_id=team_id, canonical_user_id="", memory_id=memory_id, **kwargs)

    def delete_usermem(self, *, canonical_user_id: str, memory_id: int, **kwargs: Any) -> Optional[PinnedMemoryWriteResult]:
        return self._delete(bank=USERMEM_BANK, team_id="", canonical_user_id=canonical_user_id, memory_id=memory_id, **kwargs)

    def summarize_coremem(
        self,
        *,
        team_id: str,
        memory_id: int,
        summary_text: str,
        expected_record_digest: str,
        max_summary_chars: int,
        allowed_fact_text_hashes: Optional[Collection[str]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]:
        return self._summarize(
            bank=COREMEM_BANK,
            team_id=team_id,
            canonical_user_id="",
            memory_id=memory_id,
            summary_text=summary_text,
            expected_record_digest=expected_record_digest,
            max_summary_chars=max_summary_chars,
            allowed_fact_text_hashes=allowed_fact_text_hashes,
            audit_context=audit_context,
        )

    def summarize_usermem(
        self,
        *,
        canonical_user_id: str,
        memory_id: int,
        summary_text: str,
        expected_record_digest: str,
        max_summary_chars: int,
        allowed_fact_text_hashes: Optional[Collection[str]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]:
        return self._summarize(
            bank=USERMEM_BANK,
            team_id="",
            canonical_user_id=canonical_user_id,
            memory_id=memory_id,
            summary_text=summary_text,
            expected_record_digest=expected_record_digest,
            max_summary_chars=max_summary_chars,
            allowed_fact_text_hashes=allowed_fact_text_hashes,
            audit_context=audit_context,
        )

    def clear_summary_coremem(
        self,
        *,
        team_id: str,
        memory_id: int,
        expected_record_digest: str,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]:
        return self._clear_summary(
            bank=COREMEM_BANK,
            team_id=team_id,
            canonical_user_id="",
            memory_id=memory_id,
            expected_record_digest=expected_record_digest,
            audit_context=audit_context,
        )

    def clear_summary_usermem(
        self,
        *,
        canonical_user_id: str,
        memory_id: int,
        expected_record_digest: str,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]:
        return self._clear_summary(
            bank=USERMEM_BANK,
            team_id="",
            canonical_user_id=canonical_user_id,
            memory_id=memory_id,
            expected_record_digest=expected_record_digest,
            audit_context=audit_context,
        )

    def record_summary_attempts(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        expected_hashes: Mapping[int, str],
        review_job_id: str,
    ) -> int:
        """Bind each active unchanged fact to a queued summary job without counting it as a failed attempt.

        ``summary_attempt_count`` tracks ended unsuccessful attempts only
        (incremented by ``record_summary_attempt_failure``), so queued work
        never exhausts the retry cap on its own.
        """
        if not expected_hashes:
            return 0
        b = self._dialect.bind
        updated = 0
        with self._write() as conn:
            for memory_id, expected_hash in expected_hashes.items():
                row = self._get_row(
                    conn,
                    bank=bank,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                    memory_id=int(memory_id),
                )
                if row is None or not hmac.compare_digest(fact_text_sha256(str(row["fact_text"])), expected_hash):
                    continue
                prior_hash = row["summary_attempt_sha256"]
                prior_count = int(row["summary_attempt_count"] or 0)
                kept_count = prior_count if prior_hash and hmac.compare_digest(str(prior_hash), expected_hash) else 0
                conn.execute(
                    f"""
                    UPDATE pinned_memory_facts_active
                    SET summary_attempt_sha256 = {b},
                        summary_attempt_count = {b},
                        summary_attempt_job_id = {b}
                    WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b} AND memory_id = {b}
                    """,
                    (expected_hash, kept_count, review_job_id, bank, team_id, canonical_user_id, int(memory_id)),
                )
                updated += 1
        return updated

    def mark_summary_declined(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        expected_hashes: Mapping[int, str],
        review_job_id: str,
    ) -> list[int]:
        """Mark unchanged, unsummarized facts bound to ``review_job_id`` as declined; return their ids.

        Checking ``summary_attempt_job_id == review_job_id`` ensures a job that
        already summarized a fact (or was superseded by a newer job) cannot mark
        that fact declined if its summary was cleared before resolution.
        """
        if not expected_hashes or not review_job_id:
            return []
        b = self._dialect.bind
        declined_ids: list[int] = []
        with self._write() as conn:
            for memory_id, expected_hash in expected_hashes.items():
                row = self._get_row(
                    conn,
                    bank=bank,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                    memory_id=int(memory_id),
                )
                if row is None or not hmac.compare_digest(fact_text_sha256(str(row["fact_text"])), expected_hash):
                    continue
                if str(row["summary_attempt_job_id"] or "") != review_job_id:
                    continue
                if self._row_to_fact(row).has_current_summary():
                    continue
                conn.execute(
                    f"""
                    UPDATE pinned_memory_facts_active
                    SET summary_declined_sha256 = {b},
                        summary_attempt_job_id = NULL
                    WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b} AND memory_id = {b}
                    """,
                    (expected_hash, bank, team_id, canonical_user_id, int(memory_id)),
                )
                declined_ids.append(int(memory_id))
        return declined_ids

    def record_summary_attempt_failure(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        expected_hashes: Mapping[int, str],
        review_job_id: str,
        max_attempts: int,
        count_as_failure: bool = True,
    ) -> tuple[list[int], list[int]]:
        """Record an ended unsuccessful summary job once per fact, returning ``(recorded_ids, capped_ids)``.

        Checking ``summary_attempt_job_id == review_job_id`` under the write lock
        ensures each ended job is counted at most once even under concurrent
        callers, and clears ``summary_attempt_job_id`` so eligible facts can be
        re-queued (or capped facts emit one cap-reached warning).
        """
        if not expected_hashes or not review_job_id:
            return [], []
        b = self._dialect.bind
        recorded_ids: list[int] = []
        capped_ids: list[int] = []
        cap = max(1, int(max_attempts))
        with self._write() as conn:
            for memory_id, expected_hash in expected_hashes.items():
                row = self._get_row(
                    conn,
                    bank=bank,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                    memory_id=int(memory_id),
                )
                if row is None or not hmac.compare_digest(fact_text_sha256(str(row["fact_text"])), expected_hash):
                    continue
                if self._row_to_fact(row).has_current_summary():
                    continue
                attempt_hash = row["summary_attempt_sha256"]
                if (
                    not attempt_hash
                    or not hmac.compare_digest(str(attempt_hash), expected_hash)
                    or str(row["summary_attempt_job_id"] or "") != review_job_id
                ):
                    continue
                prior_count = int(row["summary_attempt_count"] or 0)
                next_count = prior_count + 1 if count_as_failure else prior_count
                conn.execute(
                    f"""
                    UPDATE pinned_memory_facts_active
                    SET summary_attempt_count = {b},
                        summary_attempt_job_id = NULL
                    WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b} AND memory_id = {b}
                    """,
                    (next_count, bank, team_id, canonical_user_id, int(memory_id)),
                )
                recorded_ids.append(int(memory_id))
                if count_as_failure and next_count >= cap:
                    capped_ids.append(int(memory_id))
        return recorded_ids, capped_ids

    def prune_expired(self, *, now_utc: Optional[str] = None) -> int:
        """Remove every fact that expired by ``now_utc``, recording an expiry event for each.

        Every list calls this, so it looks for expired facts without the write
        lock first and takes it only when there are some. It then reads them
        again: a change made meanwhile may have moved a fact's expiry.
        """

        now = now_utc or utc_now_iso()
        with self._connect() as conn:
            if not self._expired_rows(conn, now_utc=now):
                return 0
        with self._write() as conn:
            rows = self._expired_rows(conn, now_utc=now)
            changed_at = now_utc or utc_now_iso()
            if rows:
                expired_teams = sorted(
                    {str(r["team_id"] or "").strip() for r in rows if r["bank"] == COREMEM_BANK and r["team_id"]}
                )
                expired_owners = sorted(
                    {
                        str(r["canonical_user_id"] or "").strip()
                        for r in rows
                        if r["bank"] == USERMEM_BANK and r["canonical_user_id"]
                    }
                )
                lock_conversation_threads_for_snapshot_clear_in_tx(
                    conn,
                    self._dialect,
                    team_ids=expired_teams,
                    owner_canonical_user_ids=expired_owners,
                    match_any_scope=True,
                )
            deferred_artifacts: list[str] = []
            deferred_removals: list[tuple[str, str, str, Any]] = []
            for row in rows:
                self._expire(
                    conn,
                    row,
                    changed_at=changed_at,
                    threads_already_locked=True,
                    defer_artifact_release=deferred_artifacts,
                    defer_coordination_removal=deferred_removals,
                )
            self._flush_deferred_artifact_releases(conn, deferred_artifacts)
            self._flush_deferred_coordination_removals(conn, deferred_removals)
        return len(rows)

    def _lock_threads_for_scope_in_tx(
        self,
        conn: Any,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
    ) -> bool:
        """Lock conversation_threads for one memory scope before any artifact or coordination lock."""
        scope_team = str(team_id or "").strip() if bank == COREMEM_BANK else ""
        scope_owner = str(canonical_user_id or "").strip() if bank == USERMEM_BANK else ""
        if not (scope_team or scope_owner):
            return False
        lock_conversation_threads_for_snapshot_clear_in_tx(
            conn,
            self._dialect,
            team_id=scope_team or None,
            owner_canonical_user_id=scope_owner or None,
            match_any_scope=False,
        )
        return True

    def _flush_deferred_artifact_releases(
        self,
        conn: Any,
        fact_uuids: Sequence[str],
    ) -> None:
        """Release artifact references strictly after every pinned_memory and conversation_context_epochs write."""
        clean_ids = [str(fid).strip() for fid in fact_uuids if str(fid or "").strip()]
        if not clean_ids:
            return
        release_artifact_references_for_targets_in_tx(
            conn,
            self._dialect,
            ref_kind=REF_KIND_MEMORY,
            ref_ids=clean_ids,
        )

    def _flush_deferred_coordination_removals(
        self,
        conn: Any,
        removals: Sequence[tuple[str, str, str, Any]],
    ) -> None:
        """Run coordination_team_locks removals last, strictly after artifact reference mutations."""
        for rem_team, res_key, person_scope, rem_now in removals:
            on_record_removed(
                conn,
                self._dialect,
                team_id=rem_team,
                resource_key=res_key,
                person_scope=person_scope,
                now=rem_now,
            )

    def _expired_rows(
        self, conn: Any, *, now_utc: str, scope: Optional[tuple[str, str, str]] = None
    ) -> list[PinnedMemoryDatabaseRow]:
        """Active facts whose expiry has passed: every bank's, or one scope's (bank, team, person)."""

        scope_clause = ""
        params: list[Any] = [now_utc]
        if scope is not None:
            b = self._dialect.bind
            scope_clause = f" AND bank = {b} AND team_id = {b} AND canonical_user_id = {b}"
            params.extend(scope)
        rows: list[PinnedMemoryDatabaseRow] = conn.execute(
            f"""
            SELECT *
            FROM pinned_memory_facts_active
            WHERE invalid_after_utc IS NOT NULL AND invalid_after_utc <= {self._dialect.bind}
            """
            + scope_clause,
            tuple(params),
        ).fetchall()
        return rows

    def _expire(
        self,
        conn: Any,
        row: PinnedMemoryDatabaseRow,
        *,
        changed_at: str,
        threads_already_locked: bool = False,
        defer_artifact_release: Optional[list[str]] = None,
        defer_coordination_removal: Optional[list[tuple[str, str, str, Any]]] = None,
    ) -> None:
        snapshot = dict(row)
        self._insert_event(
            conn,
            event_type="expire",
            row=snapshot,
            before=snapshot,
            after={},
            source={},
            actor=dict(_PRUNER_ACTOR),
            created_at=changed_at,
        )
        self._delete_active(
            conn,
            snapshot,
            changed_at=changed_at,
            threads_already_locked=threads_already_locked,
            defer_artifact_release=defer_artifact_release,
            defer_coordination_removal=defer_coordination_removal,
        )

    def _delete_active(
        self,
        conn: Any,
        row: Mapping[str, Any],
        *,
        changed_at: str,
        team_id: str = "",
        threads_already_locked: bool = False,
        defer_artifact_release: Optional[list[str]] = None,
        defer_coordination_removal: Optional[list[tuple[str, str, str, Any]]] = None,
    ) -> None:
        # Canonical lock order: store advisory -> conversation_threads -> table rows
        # (including conversation_context_epochs) -> ARTIFACT_REPOSITORY_WRITE_LOCK_KEY -> coordination_team_locks.
        if not threads_already_locked:
            threads_already_locked = self._lock_threads_for_scope_in_tx(
                conn,
                bank=str(row.get("bank") or ""),
                team_id=str(row.get("team_id") or ""),
                canonical_user_id=str(row.get("canonical_user_id") or ""),
            )
        b = self._dialect.bind
        conn.execute(
            f"""
            DELETE FROM pinned_memory_facts_active
            WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b} AND memory_id = {b}
            """,
            (row["bank"], row["team_id"], row["canonical_user_id"], row["memory_id"]),
        )
        self._invalidate_layer2_snapshots_for_row(
            conn,
            row,
            reason="memory_deleted",
            threads_already_locked=threads_already_locked,
        )
        fact_uuid = str(row.get("fact_uuid") or "").strip()
        if fact_uuid:
            if defer_artifact_release is not None:
                defer_artifact_release.append(fact_uuid)
            else:
                release_artifact_references_for_targets_in_tx(
                    conn,
                    self._dialect,
                    ref_kind=REF_KIND_MEMORY,
                    ref_ids=[fact_uuid],
                )
        res_key, person_scope = fact_coordination_key(row)
        rem_entry = (str(row["team_id"] or team_id or ""), res_key, person_scope, parse_utc(changed_at))
        if defer_coordination_removal is not None:
            defer_coordination_removal.append(rem_entry)
        else:
            on_record_removed(
                conn,
                self._dialect,
                team_id=rem_entry[0],
                resource_key=rem_entry[1],
                person_scope=rem_entry[2],
                now=rem_entry[3],
            )

    def _invalidate_layer2_snapshots_for_row(
        self,
        conn: Any,
        row: Mapping[str, Any],
        *,
        reason: str,
        threads_already_locked: bool = False,
    ) -> None:
        bank = str(row.get("bank") or "")
        if bank == COREMEM_BANK:
            scope_team = str(row.get("team_id") or "").strip()
            if scope_team:
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self._dialect,
                    team_id=scope_team,
                    reason=reason,
                    threads_already_locked=threads_already_locked,
                )
        elif bank == USERMEM_BANK:
            scope_owner = str(row.get("canonical_user_id") or "").strip()
            if scope_owner:
                clear_stored_layer2_snapshots_in_tx(
                    conn,
                    self._dialect,
                    owner_canonical_user_id=scope_owner,
                    reason=reason,
                    threads_already_locked=threads_already_locked,
                )

    def get_event(self, event_id: str) -> Optional[PinnedMemoryEventRow]:
        with self._connect() as conn:
            return self._event(conn, event_id)

    def _event(self, conn: Any, event_id: str) -> Optional[PinnedMemoryEventRow]:
        row = conn.execute(
            f"""
            SELECT *
            FROM pinned_memory_fact_events
            WHERE event_id = {self._dialect.bind}
            """,
            (event_id,),
        ).fetchone()
        return PinnedMemoryEventRow(**dict(row)) if row is not None else None

    def get_latest_event(
        self,
        *,
        bank: str,
        team_id: str = "",
        canonical_user_id: str = "",
        memory_id: int,
        event_type: Optional[str] = None,
    ) -> Optional[PinnedMemoryEventRow]:
        query = f"""
            SELECT *
            FROM pinned_memory_fact_events
            WHERE bank = {self._dialect.bind}
              AND team_id = {self._dialect.bind}
              AND canonical_user_id = {self._dialect.bind}
              AND memory_id = {self._dialect.bind}
        """
        params: list[Any] = [bank, team_id, canonical_user_id, memory_id]
        if event_type:
            query += f" AND event_type = {self._dialect.bind}"
            params.append(event_type)
        query += " ORDER BY created_at_utc DESC, event_id DESC LIMIT 1"
        with self._connect() as conn:
            row = conn.execute(query, tuple(params)).fetchone()
        return PinnedMemoryEventRow(**dict(row)) if row is not None else None

    def undo_memory_event(
        self,
        event_id: str,
        *,
        writer: MemoryWriter,
        source: Optional[dict[str, Any]] = None,
        actor: Optional[dict[str, Any]] = None,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> dict[str, Any]:
        """Reverse one event, only while the fact is still as that event left it (module docstring).

        Raises ``PinnedMemoryConflictError`` when the fact changed after the
        event, ``ChangeRefused`` when the change ledger refuses the writer's
        change, ``PinnedMemoryNotFoundError`` for an unknown event and
        ``ValueError`` for an undo event.
        """

        with self._checked_write(command_outcome) as conn:
            event = self._event(conn, event_id)
            if event is None:
                raise PinnedMemoryNotFoundError(f"Memory event {event_id!r} was not found.")
            if event.event_type == "undo":
                raise PinnedMemoryInputError("Cannot undo an undo event.")
            handler = _UNDO_HANDLERS.get(event.event_type)
            if handler is None:
                raise ValueError(f"Unsupported memory event type for undo: {event.event_type}")
            now = utc_now_iso()
            threads_locked = self._lock_threads_for_scope_in_tx(
                conn,
                bank=event.bank,
                team_id=event.team_id,
                canonical_user_id=event.canonical_user_id,
            )
            deferred_artifacts: list[str] = []
            deferred_removals: list[tuple[str, str, str, Any]] = []
            self._prune_scope(
                conn,
                bank=event.bank,
                team_id=event.team_id,
                canonical_user_id=event.canonical_user_id,
                now_utc=now,
                threads_already_locked=threads_locked,
                defer_artifact_release=deferred_artifacts,
                defer_coordination_removal=deferred_removals,
            )
            undo = _Undo(
                conn=conn,
                event=event,
                current=self._get_row(
                    conn,
                    bank=event.bank,
                    team_id=event.team_id,
                    canonical_user_id=event.canonical_user_id,
                    memory_id=event.memory_id,
                ),
                now=now,
                source=source or {},
                actor=actor or {},
                writer=writer,
                threads_already_locked=threads_locked,
                deferred_artifact_releases=deferred_artifacts,
                deferred_coordination_removals=deferred_removals,
            )
            result = {
                "undone_event_id": event_id,
                "event_type": event.event_type,
                "bank": event.bank,
                "memory_id": event.memory_id,
                **handler(self, undo),
            }
            self._flush_deferred_artifact_releases(conn, deferred_artifacts)
            self._flush_deferred_coordination_removals(conn, deferred_removals)
            if command_outcome is not None:
                command_outcome.save(conn, self._dialect, result)
        return result

    def _undo_create(self, undo: "_Undo") -> dict[str, Any]:
        snapshot = dict(self._require_event_result_current(undo))
        planned = planned_removal(snapshot)
        self._check_ledger(undo.conn, undo.writer, planned, now=undo.now)
        undo_event_id = self._insert_event(
            undo.conn,
            event_type="undo",
            row=snapshot,
            before=snapshot,
            after={},
            source=undo.source,
            actor=undo.actor,
            created_at=undo.now,
        )
        self._delete_active(
            undo.conn,
            snapshot,
            changed_at=undo.now,
            team_id=undo.writer.team_id,
            threads_already_locked=undo.threads_already_locked,
            defer_artifact_release=undo.deferred_artifact_releases,
            defer_coordination_removal=undo.deferred_coordination_removals,
        )
        self._record_ledger(undo.conn, undo.writer, planned, version="", now=undo.now)
        return {"event_id": undo_event_id, "deleted": True}

    def _undo_replace(self, undo: "_Undo") -> dict[str, Any]:
        current = self._require_event_result_current(undo)
        restored = dict(json.loads(undo.event.before_json or "{}"))
        restored["updated_at_utc"] = undo.now
        text_changed = str(current["fact_text"]) != str(restored.get("fact_text") or "")
        restored.update(self._mark_after_undo(undo, dict(current), text_changed=text_changed))
        became_sensitive = _became_sensitive(
            str(restored.get("bank") or ""), current, _stored_mark(restored).value
        )
        planned = planned_update(dict(current), restored)
        self._check_ledger(undo.conn, undo.writer, planned, now=undo.now)
        # Canonical lock order: conversation_threads locked before _prune_scope,
        # invalidate Layer-2 snapshots before any artifact reference lock.
        self._update_active(undo.conn, restored, clear_summary=text_changed, sync_artifacts=False)
        if text_changed or became_sensitive:
            self._invalidate_layer2_snapshots_for_row(
                undo.conn,
                restored,
                reason="memory_retracted" if text_changed else "memory_marked_sensitive",
                threads_already_locked=undo.threads_already_locked,
            )
        if undo.deferred_artifact_releases:
            self._flush_deferred_artifact_releases(undo.conn, undo.deferred_artifact_releases)
            undo.deferred_artifact_releases.clear()
        self._sync_memory_artifact_refs_in_tx(undo.conn, restored)
        outcome = self._record_undo(undo, operation="undo_replace", before=dict(current))
        self._record_ledger(
            undo.conn, undo.writer, planned, version=pinned_memory_record_digest_values(outcome["fact"]), now=undo.now
        )
        return outcome

    def _mark_after_undo(self, undo: "_Undo", current: dict[str, Any], *, text_changed: bool) -> dict[str, Any]:
        """The mark columns an undone replace leaves.

        The mark goes back only when this event changed it, it is still what the
        event left, and the undo may change it: an agent's undo never touches a
        mark the person set and never reverts a ``sensitive`` mark to ordinary
        or unreviewed. Otherwise the fact keeps its mark.
        """

        before, after = (dict(json.loads(saved or "{}")) for saved in (undo.event.before_json, undo.event.after_json))
        now_mark, saved_mark = _stored_mark(current), _stored_mark(after)
        changed_here = _stored_mark(before) != saved_mark
        by_person = undo.writer.writer.kind is ChangeWriterKind.PERSON
        agent_may_revert = now_mark.set_by != SET_BY_PERSON and now_mark.value != SENSITIVE
        if changed_here and now_mark == saved_mark and (by_person or agent_may_revert):
            return {column: before.get(column) for column in _SENSITIVITY_COLUMNS}
        kept = next_mark(
            now_mark, None, set_by=SET_BY_PERSON if by_person else SET_BY_AGENT, content_changed=text_changed
        )
        return _mark_columns(kept, previous=current)

    def _undo_removal(self, undo: "_Undo") -> dict[str, Any]:
        restored = self._require_removal_current(undo)
        restored["updated_at_utc"] = undo.now
        planned = planned_creation(restored)
        self._check_ledger(undo.conn, undo.writer, planned, now=undo.now)
        self._insert_active(undo.conn, restored)
        outcome = self._record_undo(undo, operation="undo_removal", before={})
        self._record_ledger(
            undo.conn, undo.writer, planned, version=pinned_memory_record_digest_values(outcome["fact"]), now=undo.now
        )
        return outcome

    def _record_undo(self, undo: "_Undo", *, operation: str, before: dict[str, Any]) -> dict[str, Any]:
        event = undo.event
        after_row = self._require_row_after_mutation(
            self._get_row(
                undo.conn,
                bank=event.bank,
                team_id=event.team_id,
                canonical_user_id=event.canonical_user_id,
                memory_id=event.memory_id,
            ),
            operation=operation,
            bank=event.bank,
            team_id=event.team_id,
            canonical_user_id=event.canonical_user_id,
            memory_id=event.memory_id,
        )
        undo_event_id = self._insert_event(
            undo.conn,
            event_type="undo",
            row=dict(after_row),
            before=before,
            after=dict(after_row),
            source=undo.source,
            actor=undo.actor,
            created_at=undo.now,
        )
        return {"event_id": undo_event_id, "fact": dict(after_row)}

    def _require_event_result_current(self, undo: "_Undo") -> PinnedMemoryDatabaseRow:
        """The fact a create or replace event made, while it still holds what that event saved.

        The fact's content is compared, not its version: undoing the later
        change restores what this event saved (with a new change time), and
        undoing this event next must then work, as a person undoing twice
        expects.
        """

        event, current = undo.event, undo.current
        label = f"{event.bank} #{event.memory_id}"
        if current is None:
            raise self._stale_undo(event, f"{label} was deleted or expired after it.")
        if event.fact_uuid and current["fact_uuid"] != event.fact_uuid:
            raise self._stale_undo(event, f"{label} now holds a different fact.")
        saved = dict(json.loads(event.after_json or "{}"))
        if any(current[column] != saved.get(column) for column in _FACT_CONTENT_COLUMNS):
            raise self._stale_undo(event, f"{label} changed after it. Undo the later change first, or change the fact itself.")
        return current

    def _require_removal_current(self, undo: "_Undo") -> dict[str, Any]:
        """The fact a delete or expiry removed, while it is still gone, its number free and nothing happened since."""

        event, current = undo.event, undo.current
        label = f"{event.bank} #{event.memory_id}"
        if current is not None:
            if current["fact_uuid"] == event.fact_uuid:
                raise self._stale_undo(event, f"{label} was restored after it.")
            raise self._stale_undo(event, f"{label} is already in use by another fact.")
        if self._has_later_event(undo.conn, event):
            raise self._stale_undo(event, f"{label} was restored and changed after it. Undo its latest change instead.")
        before = dict(json.loads(event.before_json or "{}"))
        if not before:
            raise PinnedMemoryInputError("Cannot undo removal because the event has no prior fact snapshot.")
        return before

    def _has_later_event(self, conn: Any, event: PinnedMemoryEventRow) -> bool:
        """Whether another event changed the same fact at or after ``event`` (a restore and what followed it).

        Every change takes the write lock before it reads the time it records,
        so event times follow the order of the changes.
        """

        b = self._dialect.bind
        row = conn.execute(
            f"""
            SELECT event_id
            FROM pinned_memory_fact_events
            WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b}
              AND fact_uuid = {b} AND event_id <> {b} AND created_at_utc >= {b}
            LIMIT 1
            """,
            (event.bank, event.team_id, event.canonical_user_id, event.fact_uuid, event.event_id, event.created_at_utc),
        ).fetchone()
        return row is not None

    def _stale_undo(self, event: PinnedMemoryEventRow, reason: str) -> PinnedMemoryConflictError:
        self._log_refused(
            operation=f"undo_{event.event_type}",
            bank=event.bank,
            team_id=event.team_id,
            canonical_user_id=event.canonical_user_id,
            memory_id=event.memory_id,
            event_id=event.event_id,
        )
        return PinnedMemoryConflictError(f"Cannot undo this {event.event_type}: {reason}")

    def _require_version(
        self,
        row: PinnedMemoryDatabaseRow,
        expected_record_digest: Optional[str],
        *,
        operation: str,
    ) -> None:
        """Refuse a change based on another version of the fact than ``row`` (when one is named)."""

        if expected_record_digest is None:
            return
        if hmac.compare_digest(pinned_memory_record_digest_values(dict(row)), expected_record_digest):
            return
        self._log_refused(
            operation=operation,
            bank=row["bank"],
            team_id=row["team_id"],
            canonical_user_id=row["canonical_user_id"],
            memory_id=row["memory_id"],
        )
        raise PinnedMemoryConflictError(
            f"{row['bank']} #{row['memory_id']} changed after it was loaded. Refresh and try again."
        )

    def _log_refused(
        self,
        *,
        operation: str,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        memory_id: int,
        event_id: str = "",
    ) -> None:
        self._logger.info(
            "Refused a memory change based on an older version of the fact. "
            "event=pinned_memory_change_refused reason=%s operation=%s bank=%s team_id=%s "
            "canonical_user_id=%s memory_id=%s undone_event_id=%s",
            ChangeRefusal.CHANGED_SINCE_READ.value,
            operation,
            bank,
            team_id,
            canonical_user_id,
            memory_id,
            event_id,
        )

    def _list(
        self,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        now_utc: Optional[str],
        sort: str,
    ) -> list[PinnedMemoryFactRow]:
        now = now_utc or utc_now_iso()
        self.prune_expired(now_utc=now)
        order_by = {
            "memory_id": "memory_id ASC",
            PINNED_MEMORY_SORT_NEWEST: "updated_at_utc DESC, memory_id DESC",
            "valid_from_utc": "valid_from_utc ASC, memory_id ASC",
            "invalid_after_utc": "invalid_after_utc IS NULL ASC, invalid_after_utc ASC, memory_id ASC",
        }.get(sort, "memory_id ASC")
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT *
                FROM pinned_memory_facts_active
                WHERE bank = {self._dialect.bind}
                  AND team_id = {self._dialect.bind}
                  AND canonical_user_id = {self._dialect.bind}
                  AND valid_from_utc <= {self._dialect.bind}
                  AND (invalid_after_utc IS NULL OR invalid_after_utc > {self._dialect.bind})
                ORDER BY {order_by}
                """,
                (bank, team_id, canonical_user_id, now, now),
            ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def _create(
        self,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        fact_text: str,
        capacity: int,
        valid_from_utc: Optional[str] = None,
        invalid_after_utc: Optional[str] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        source_key: Optional[str] = None,
        source: Optional[dict[str, Any]] = None,
        actor: Optional[dict[str, Any]] = None,
        writer: MemoryWriter,
        sensitivity: Optional[str] = None,
        sensitivity_set_by: str = SET_BY_AGENT,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> PinnedMemoryWriteResult:
        fact = str(fact_text or "").strip()
        if not fact:
            raise PinnedMemoryInputError("fact_text must be non-empty.")
        setter = self._requested_setter(sensitivity_set_by)
        mark = next_mark(
            UNREVIEWED, self._requested_mark(bank, sensitivity), set_by=setter
        )
        normalized_source_key = str(source_key or "").strip() or None
        if normalized_source_key is not None and len(normalized_source_key) > 240:
            raise PinnedMemoryInputError("source_key must contain at most 240 characters.")
        # The free number is read under the write lock, so a create at the
        # same moment waits and then sees this one's number as taken.
        with self._checked_write(command_outcome) as conn:
            now = utc_now_iso()
            deferred_artifacts: list[str] = []
            deferred_removals: list[tuple[str, str, str, Any]] = []
            self._prune_scope(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                now_utc=now,
                defer_artifact_release=deferred_artifacts,
                defer_coordination_removal=deferred_removals,
            )
            if normalized_source_key is not None:
                existing = conn.execute(
                    f"""
                    SELECT *
                    FROM pinned_memory_facts_active
                    WHERE bank = {self._dialect.bind} AND team_id = {self._dialect.bind} AND canonical_user_id = {self._dialect.bind} AND source_key = {self._dialect.bind}
                    """,
                    (bank, team_id, canonical_user_id, normalized_source_key),
                ).fetchone()
                if existing is not None:
                    self._flush_deferred_artifact_releases(conn, deferred_artifacts)
                    self._flush_deferred_coordination_removals(conn, deferred_removals)
                    found = PinnedMemoryWriteResult(self._row_to_fact(existing), event_id=None)
                    if command_outcome is not None:
                        command_outcome.save(conn, self._dialect, found)
                    return found
            rows = conn.execute(
                f"""
                SELECT memory_id
                FROM pinned_memory_facts_active
                WHERE bank = {self._dialect.bind} AND team_id = {self._dialect.bind} AND canonical_user_id = {self._dialect.bind}
                ORDER BY memory_id ASC
                """,
                (bank, team_id, canonical_user_id),
            ).fetchall()
            used = {int(row["memory_id"]) for row in rows}
            if len(used) >= int(capacity):
                raise PinnedMemoryCapacityError(f"{bank} capacity is full for this scope.")
            memory_id = next(idx for idx in range(1, int(capacity) + 1) if idx not in used)
            fact_uuid = new_id("pinned_memory")
            source_payload = source or {}
            actor_payload = actor or {}
            row_payload = {
                "bank": bank,
                "team_id": team_id,
                "canonical_user_id": canonical_user_id,
                "memory_id": memory_id,
                "fact_uuid": fact_uuid,
                "fact_text": fact,
                "valid_from_utc": valid_from_utc or now,
                "invalid_after_utc": invalid_after_utc,
                "tags_json": _json_dumps(tags or [], default=[]),
                "metadata_json": _json_dumps(metadata or {}, default={}),
                "source_conversation_id": source_payload.get("conversation_id"),
                "source_task_id": source_payload.get("task_id"),
                "source_turn_index": source_payload.get("turn_index"),
                "source_gateway_session_key": source_payload.get("gateway_session_key"),
                "source_channel_name": source_payload.get("channel_name"),
                "source_chat_id": source_payload.get("chat_id"),
                "source_thread_id": source_payload.get("thread_id"),
                "created_by_kind": actor_payload.get("kind", "user"),
                "created_by_id": actor_payload.get("id"),
                "created_by_display_name": actor_payload.get("display_name"),
                "created_at_utc": now,
                "updated_at_utc": now,
                "source_key": normalized_source_key,
                **_mark_columns(mark, previous={}),
            }
            planned = planned_creation(row_payload)
            self._check_ledger(conn, writer, planned, now=now)
            self._insert_active(conn, row_payload, sync_artifacts=False)
            self._flush_deferred_artifact_releases(conn, deferred_artifacts)
            self._sync_memory_artifact_refs_in_tx(conn, row_payload)
            self._flush_deferred_coordination_removals(conn, deferred_removals)
            event_id = self._insert_event(
                conn,
                event_type="create",
                row=row_payload,
                before={},
                after=row_payload,
                source=source_payload,
                actor=actor_payload,
                created_at=now,
            )
            self._record_ledger(conn, writer, planned, version=pinned_memory_record_digest_values(row_payload), now=now)
            created = PinnedMemoryWriteResult(PinnedMemoryFactRow(**row_payload), event_id)
            if command_outcome is not None:
                command_outcome.save(conn, self._dialect, created)
        return created

    def _replace(
        self,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        memory_id: int,
        fact_text: Optional[str] = None,
        valid_from_utc: Optional[str] = None,
        invalid_after_utc: Optional[str] = None,
        clear_invalid_after_utc: bool = False,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        source: Optional[dict[str, Any]] = None,
        actor: Optional[dict[str, Any]] = None,
        expected_record_digest: Optional[str] = None,
        writer: MemoryWriter,
        sensitivity: Optional[str] = None,
        sensitivity_set_by: str = SET_BY_AGENT,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> Optional[PinnedMemoryWriteResult]:
        """Change fact ``memory_id``; with ``expected_record_digest``, only while it is that version."""

        requested_mark = self._requested_mark(bank, sensitivity)
        setter = self._requested_setter(sensitivity_set_by)
        only_marks = requested_mark is not None and not clear_invalid_after_utc and all(
            value is None for value in (fact_text, valid_from_utc, invalid_after_utc, tags, metadata)
        )
        may_escalate_sensitivity = bank == USERMEM_BANK and (
            requested_mark == SENSITIVE or fact_text is not None
        )
        with self._checked_write(command_outcome) as conn:
            now = utc_now_iso()
            threads_locked = (
                self._lock_threads_for_scope_in_tx(
                    conn,
                    bank=bank,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                )
                if may_escalate_sensitivity
                else False
            )
            deferred_artifacts: list[str] = []
            deferred_removals: list[tuple[str, str, str, Any]] = []
            self._prune_scope(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                now_utc=now,
                threads_already_locked=threads_locked,
                defer_artifact_release=deferred_artifacts,
                defer_coordination_removal=deferred_removals,
            )
            row = self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id)
            if row is None:
                self._flush_deferred_artifact_releases(conn, deferred_artifacts)
                self._flush_deferred_coordination_removals(conn, deferred_removals)
                return None
            self._require_version(row, expected_record_digest, operation="replace")
            before = dict(row)
            next_fact = str(fact_text if fact_text is not None else row["fact_text"]).strip()
            if not next_fact:
                raise PinnedMemoryInputError("fact_text must be non-empty.")
            next_tags = _json_dumps(tags if tags is not None else json.loads(row["tags_json"] or "[]"), default=[])
            next_metadata = _json_dumps(metadata if metadata is not None else json.loads(row["metadata_json"] or "{}"), default={})
            next_invalid_after_utc = (
                None
                if clear_invalid_after_utc
                else invalid_after_utc if invalid_after_utc is not None else row["invalid_after_utc"]
            )
            if only_marks and only_the_person_may(_stored_mark(before), requested_mark, set_by=setter):
                raise PersonChoseMarkError(f"{bank} #{memory_id}: {mark_refusal(_stored_mark(before))}")
            mark_columns = _mark_columns(
                next_mark(
                    _stored_mark(before),
                    requested_mark,
                    set_by=setter,
                    content_changed=next_fact != row["fact_text"],
                ),
                previous=before,
            )
            became_sensitive = _became_sensitive(bank, before, mark_columns["sensitivity"])
            planned = planned_update(
                before,
                {
                    **mark_columns,
                    "fact_text": next_fact,
                    "valid_from_utc": valid_from_utc or row["valid_from_utc"],
                    "invalid_after_utc": next_invalid_after_utc,
                    "tags_json": next_tags,
                    "metadata_json": next_metadata,
                },
            )
            self._check_ledger(conn, writer, planned, now=now)
            clear_summary_sql = (
                ",\n"
                "                    summary_text = NULL,\n"
                "                    summary_source_sha256 = NULL,\n"
                "                    summary_attempt_sha256 = NULL,\n"
                "                    summary_attempt_count = 0,\n"
                "                    summary_attempt_job_id = NULL,\n"
                "                    summary_declined_sha256 = NULL"
                if next_fact != row["fact_text"]
                else ""
            )
            conn.execute(
                f"""
                UPDATE pinned_memory_facts_active
                SET fact_text = {self._dialect.bind},
                    valid_from_utc = {self._dialect.bind},
                    invalid_after_utc = {self._dialect.bind},
                    tags_json = {self._dialect.bind},
                    metadata_json = {self._dialect.bind},
                    sensitivity = {self._dialect.bind},
                    sensitivity_set_by = {self._dialect.bind},
                    sensitivity_told_at_utc = {self._dialect.bind},
                    updated_at_utc = {self._dialect.bind}{clear_summary_sql}
                WHERE bank = {self._dialect.bind} AND team_id = {self._dialect.bind} AND canonical_user_id = {self._dialect.bind} AND memory_id = {self._dialect.bind}
                """,
                (
                    next_fact,
                    valid_from_utc or row["valid_from_utc"],
                    next_invalid_after_utc,
                    next_tags,
                    next_metadata,
                    *(mark_columns[column] for column in _SENSITIVITY_COLUMNS),
                    now,
                    bank,
                    team_id,
                    canonical_user_id,
                    memory_id,
                ),
            )
            after_row = self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id)
            after_row = self._require_row_after_mutation(
                after_row,
                operation="replace",
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                memory_id=memory_id,
            )
            if became_sensitive:
                # Canonical lock order: invalidate Layer-2 snapshots before any artifact/coordination locks.
                self._invalidate_layer2_snapshots_for_row(
                    conn,
                    dict(after_row),
                    reason="memory_marked_sensitive",
                    threads_already_locked=threads_locked,
                )
            self._flush_deferred_artifact_releases(conn, deferred_artifacts)
            self._sync_memory_artifact_refs_in_tx(conn, dict(after_row))
            self._flush_deferred_coordination_removals(conn, deferred_removals)
            event_id = self._insert_event(
                conn,
                event_type="replace",
                row=dict(after_row),
                before=before,
                after=dict(after_row),
                source=source or {},
                actor=actor or {},
                created_at=now,
            )
            self._record_ledger(
                conn, writer, planned, version=pinned_memory_record_digest_values(dict(after_row)), now=now
            )
            replaced = PinnedMemoryWriteResult(self._row_to_fact(after_row), event_id)
            if command_outcome is not None:
                command_outcome.save(conn, self._dialect, replaced)
        return replaced

    @staticmethod
    def _requested_mark(bank: str, sensitivity: Optional[str]) -> Optional[str]:
        try:
            mark = checked_mark(sensitivity)
        except ValueError as exc:
            raise PinnedMemoryInputError(str(exc)) from exc
        if mark is not None and bank != USERMEM_BANK:
            raise PinnedMemoryInputError("Only a person's own facts (usermem) can be marked sensitive or ordinary.")
        return mark

    @staticmethod
    def _requested_setter(sensitivity_set_by: str) -> str:
        try:
            return checked_setter(sensitivity_set_by)
        except ValueError as exc:
            raise PinnedMemoryInputError(str(exc)) from exc

    def mark_sensitivity_told(self, *, canonical_user_id: str, fact_uuids: Collection[str]) -> int:
        """Record that the person was told an agent marked these facts sensitive; not a change to the facts."""

        wanted = sorted({str(fact_uuid) for fact_uuid in fact_uuids if fact_uuid})
        if not wanted:
            return 0
        b = self._dialect.bind
        with self._write() as conn:
            cursor = conn.execute(
                f"""
                UPDATE pinned_memory_facts_active
                SET sensitivity_told_at_utc = {b}
                WHERE bank = {b} AND canonical_user_id = {b} AND sensitivity_told_at_utc IS NULL
                  AND fact_uuid IN ({', '.join(b for _ in wanted)})
                """,
                (utc_now_iso(), USERMEM_BANK, canonical_user_id, *wanted),
            )
            return int(cursor.rowcount or 0)

    def _delete(
        self,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        memory_id: int,
        source: Optional[dict[str, Any]] = None,
        actor: Optional[dict[str, Any]] = None,
        expected_record_digest: Optional[str] = None,
        writer: MemoryWriter,
        command_outcome: Optional[CommandOutcome] = None,
    ) -> Optional[PinnedMemoryWriteResult]:
        """Delete fact ``memory_id``; with ``expected_record_digest``, only while it is that version."""

        with self._checked_write(command_outcome) as conn:
            now = utc_now_iso()
            threads_locked = self._lock_threads_for_scope_in_tx(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
            deferred_artifacts: list[str] = []
            deferred_removals: list[tuple[str, str, str, Any]] = []
            self._prune_scope(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                now_utc=now,
                threads_already_locked=threads_locked,
                defer_artifact_release=deferred_artifacts,
                defer_coordination_removal=deferred_removals,
            )
            row = self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id)
            if row is None:
                self._flush_deferred_artifact_releases(conn, deferred_artifacts)
                self._flush_deferred_coordination_removals(conn, deferred_removals)
                return None
            self._require_version(row, expected_record_digest, operation="delete")
            snapshot = dict(row)
            planned = planned_removal(snapshot)
            self._check_ledger(conn, writer, planned, now=now)
            self._delete_active(
                conn,
                snapshot,
                changed_at=now,
                team_id=writer.team_id,
                threads_already_locked=threads_locked,
                defer_artifact_release=deferred_artifacts,
                defer_coordination_removal=deferred_removals,
            )
            self._flush_deferred_artifact_releases(conn, deferred_artifacts)
            self._flush_deferred_coordination_removals(conn, deferred_removals)
            event_id = self._insert_event(
                conn,
                event_type="delete",
                row=snapshot,
                before=snapshot,
                after={},
                source=source or {},
                actor=actor or {},
                created_at=now,
            )
            self._record_ledger(conn, writer, planned, version="", now=now)
            deleted = PinnedMemoryWriteResult(self._row_to_fact(row), event_id)
            if command_outcome is not None:
                command_outcome.save(conn, self._dialect, deleted)
        return deleted

    def _refuse_summary(
        self,
        *,
        reason: str,
        message: str,
        bank: str,
        memory_id: int,
        summary_length: int,
        audit: Mapping[str, Any],
        team_id: str = "",
        canonical_user_id: str = "",
    ) -> PinnedMemoryInputError:
        self._logger.info(
            "Refused fact summary write. event=pinned_memory_summary_refused reason=%s "
            "team_id=%s canonical_user_id=%s agent_id=%s verified_person_id=%s task_id=%s "
            "review_job_id=%s bank=%s memory_id=%s summary_length=%s",
            reason,
            team_id or audit.get("team_id", ""),
            canonical_user_id or audit.get("verified_person_id", ""),
            audit.get("agent_id", ""),
            audit.get("verified_person_id", ""),
            audit.get("task_id", ""),
            audit.get("review_job_id", ""),
            bank,
            memory_id,
            summary_length,
        )
        return PinnedMemoryInputError(message)

    def _summarize(
        self,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        memory_id: int,
        summary_text: str,
        expected_record_digest: str,
        max_summary_chars: int,
        allowed_fact_text_hashes: Optional[Collection[str]] = None,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]:
        """Store a summary bound to the fact version read, without altering fact content, digest, undo, or ledger."""
        audit = dict(audit_context or {})
        cleaned = " ".join(str(summary_text or "").split())
        expected = str(expected_record_digest or "").strip()
        if not expected:
            raise self._refuse_summary(
                reason="missing_record_digest",
                message=f"{bank} summarize requires record_digest.",
                bank=bank,
                memory_id=memory_id,
                summary_length=len(cleaned),
                audit=audit,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
        if not cleaned:
            raise self._refuse_summary(
                reason="empty_summary",
                message="summary_text must be non-empty.",
                bank=bank,
                memory_id=memory_id,
                summary_length=0,
                audit=audit,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
        limit = int(max_summary_chars)
        if len(cleaned) > limit:
            raise self._refuse_summary(
                reason="summary_too_long",
                message=f"summary_text exceeds the configured maximum length of {limit} characters (got {len(cleaned)}).",
                bank=bank,
                memory_id=memory_id,
                summary_length=len(cleaned),
                audit=audit,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
        b = self._dialect.bind
        with self._write() as conn:
            now = utc_now_iso()
            self._prune_scope(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, now_utc=now)
            row = self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id)
            if row is None:
                return None
            self._require_version(row, expected, operation="summarize")
            fact_text = str(row["fact_text"])
            text_hash = fact_text_sha256(fact_text)
            if allowed_fact_text_hashes is not None and not any(
                hmac.compare_digest(text_hash, str(candidate)) for candidate in allowed_fact_text_hashes
            ):
                raise self._refuse_summary(
                    reason="fact_summary_job_text_mismatch",
                    message=(
                        f"{bank} #{memory_id} text does not match any active fact_summary review job "
                        "for this task."
                    ),
                    bank=bank,
                    memory_id=memory_id,
                    summary_length=len(cleaned),
                    audit=audit,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                )
            if len(cleaned) >= len(fact_text):
                raise self._refuse_summary(
                    reason="summary_not_shorter",
                    message=(
                        f"summary_text ({len(cleaned)} chars) must be shorter than "
                        f"the fact text ({len(fact_text)} chars)."
                    ),
                    bank=bank,
                    memory_id=memory_id,
                    summary_length=len(cleaned),
                    audit=audit,
                    team_id=team_id,
                    canonical_user_id=canonical_user_id,
                )
            conn.execute(
                f"""
                UPDATE pinned_memory_facts_active
                SET summary_text = {b},
                    summary_source_sha256 = {b},
                    summary_declined_sha256 = NULL,
                    summary_attempt_job_id = NULL
                WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b} AND memory_id = {b}
                """,
                (cleaned, text_hash, bank, team_id, canonical_user_id, memory_id),
            )
            after_row = self._require_row_after_mutation(
                self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id),
                operation="summarize",
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                memory_id=memory_id,
            )
        result_fact = self._row_to_fact(after_row)
        self._logger.info(
            "Saved fact summary. event=pinned_memory_summary_saved team_id=%s "
            "canonical_user_id=%s verified_person_id=%s agent_id=%s task_id=%s "
            "review_job_id=%s bank=%s memory_id=%s fact_uuid=%s record_digest=%s "
            "fact_text_sha256=%s summary_length=%s",
            team_id or audit.get("team_id", ""),
            canonical_user_id or audit.get("verified_person_id", ""),
            audit.get("verified_person_id", ""),
            audit.get("agent_id", ""),
            audit.get("task_id", ""),
            audit.get("review_job_id", ""),
            bank,
            memory_id,
            result_fact.fact_uuid,
            pinned_memory_record_digest(result_fact),
            text_hash,
            len(cleaned),
        )
        return result_fact

    def _clear_summary(
        self,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        memory_id: int,
        expected_record_digest: str,
        audit_context: Optional[Mapping[str, Any]] = None,
    ) -> Optional[PinnedMemoryFactRow]:
        """Remove a fact's summary and mark this fact text declined without changing fact content, updated_at_utc, digest, undo, or ledger."""
        audit = dict(audit_context or {})
        expected = str(expected_record_digest or "").strip()
        if not expected:
            raise self._refuse_summary(
                reason="missing_record_digest",
                message=f"{bank} clear_summary requires record_digest.",
                bank=bank,
                memory_id=memory_id,
                summary_length=0,
                audit=audit,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
        b = self._dialect.bind
        with self._write() as conn:
            now = utc_now_iso()
            # Lock conversation threads BEFORE _prune_scope so canonical lock order holds
            # even when _prune_scope expires facts and acquires artifact/coordination locks.
            threads_already_locked = self._lock_threads_for_scope_in_tx(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
            deferred_artifacts: list[str] = []
            deferred_removals: list[tuple[str, str, str, Any]] = []
            self._prune_scope(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                now_utc=now,
                threads_already_locked=threads_already_locked,
                defer_artifact_release=deferred_artifacts,
                defer_coordination_removal=deferred_removals,
            )
            row = self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id)
            if row is None:
                self._flush_deferred_artifact_releases(conn, deferred_artifacts)
                self._flush_deferred_coordination_removals(conn, deferred_removals)
                return None
            self._require_version(row, expected, operation="clear_summary")
            fact_text = str(row["fact_text"])
            text_hash = fact_text_sha256(fact_text)
            conn.execute(
                f"""
                UPDATE pinned_memory_facts_active
                SET summary_text = NULL,
                    summary_source_sha256 = NULL,
                    summary_attempt_job_id = NULL,
                    summary_declined_sha256 = {b}
                WHERE bank = {b} AND team_id = {b} AND canonical_user_id = {b} AND memory_id = {b}
                """,
                (text_hash, bank, team_id, canonical_user_id, memory_id),
            )
            after_row = self._require_row_after_mutation(
                self._get_row(conn, bank=bank, team_id=team_id, canonical_user_id=canonical_user_id, memory_id=memory_id),
                operation="clear_summary",
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
                memory_id=memory_id,
            )
            self._invalidate_layer2_snapshots_for_row(
                conn,
                dict(after_row),
                reason="memory_summary_cleared",
                threads_already_locked=threads_already_locked,
            )
            self._flush_deferred_artifact_releases(conn, deferred_artifacts)
            self._flush_deferred_coordination_removals(conn, deferred_removals)
        result_fact = self._row_to_fact(after_row)
        self._logger.info(
            "Cleared fact summary. event=pinned_memory_summary_cleared team_id=%s "
            "canonical_user_id=%s verified_person_id=%s agent_id=%s task_id=%s "
            "review_job_id=%s bank=%s memory_id=%s fact_uuid=%s record_digest=%s "
            "fact_text_sha256=%s",
            team_id or audit.get("team_id", ""),
            canonical_user_id or audit.get("verified_person_id", ""),
            audit.get("verified_person_id", ""),
            audit.get("agent_id", ""),
            audit.get("task_id", ""),
            audit.get("review_job_id", ""),
            bank,
            memory_id,
            result_fact.fact_uuid,
            pinned_memory_record_digest(result_fact),
            text_hash,
        )
        return result_fact

    def _prune_scope(
        self,
        conn: Any,
        *,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        now_utc: str,
        threads_already_locked: bool = False,
        defer_artifact_release: Optional[list[str]] = None,
        defer_coordination_removal: Optional[list[tuple[str, str, str, Any]]] = None,
    ) -> None:
        """Expire one scope's expired facts inside a write that already holds the lock."""

        rows = self._expired_rows(conn, now_utc=now_utc, scope=(bank, team_id, canonical_user_id))
        if not rows:
            return
        if not threads_already_locked:
            threads_already_locked = self._lock_threads_for_scope_in_tx(
                conn,
                bank=bank,
                team_id=team_id,
                canonical_user_id=canonical_user_id,
            )
        for row in rows:
            self._expire(
                conn,
                row,
                changed_at=now_utc,
                threads_already_locked=threads_already_locked,
                defer_artifact_release=defer_artifact_release,
                defer_coordination_removal=defer_coordination_removal,
            )

    def _insert_active(self, conn: sqlite3.Connection, row: dict[str, Any], *, sync_artifacts: bool = True) -> None:
        keys = [
            "bank",
            "team_id",
            "canonical_user_id",
            "memory_id",
            "fact_uuid",
            "fact_text",
            "valid_from_utc",
            "invalid_after_utc",
            "tags_json",
            "metadata_json",
            "source_conversation_id",
            "source_task_id",
            "source_turn_index",
            "source_gateway_session_key",
            "source_channel_name",
            "source_chat_id",
            "source_thread_id",
            "created_by_kind",
            "created_by_id",
            "created_by_display_name",
            "created_at_utc",
            "updated_at_utc",
            "source_key",
            *_SENSITIVITY_COLUMNS,
        ]
        placeholders = ", ".join(f"{self._dialect.bind}" for _ in keys)
        conn.execute(
            f"INSERT INTO pinned_memory_facts_active ({', '.join(keys)}) VALUES ({placeholders})",
            tuple(row.get(key) for key in keys),
        )
        if sync_artifacts:
            self._sync_memory_artifact_refs_in_tx(conn, row)

    def _sync_memory_artifact_refs_in_tx(self, conn: Any, row: Mapping[str, Any]) -> None:
        fact_uuid = str(row.get("fact_uuid") or "").strip()
        if not fact_uuid:
            return
        raw_meta = row.get("metadata_json")
        parsed_meta: Any = None
        if isinstance(raw_meta, str) and raw_meta.strip():
            try:
                parsed_meta = json.loads(raw_meta)
            except (json.JSONDecodeError, TypeError, ValueError):
                parsed_meta = raw_meta
        elif isinstance(raw_meta, Mapping):
            parsed_meta = raw_meta
        paths = extract_artifact_paths_from_payload(
            {"fact_text": str(row.get("fact_text") or ""), "metadata": parsed_meta}
        )
        bank = str(row.get("bank") or "").strip().lower()
        row_team = str(row.get("team_id") or "").strip()
        row_owner = str(row.get("canonical_user_id") or "").strip()
        is_coremem = bank == COREMEM_BANK
        sync_artifact_references_for_target_in_tx(
            conn,
            self._dialect,
            storage_paths=paths,
            ref_kind=REF_KIND_MEMORY,
            ref_id=fact_uuid,
            team_id=row_team,
            owner_canonical_user_id="" if is_coremem else row_owner,
            team_shared_only=is_coremem,
        )

    def _update_active(
        self,
        conn: sqlite3.Connection,
        row: dict[str, Any],
        *,
        clear_summary: bool = True,
        sync_artifacts: bool = True,
    ) -> None:
        summary_reset = (
            """,
                summary_text = NULL,
                summary_source_sha256 = NULL,
                summary_attempt_sha256 = NULL,
                summary_attempt_count = 0,
                summary_attempt_job_id = NULL,
                summary_declined_sha256 = NULL"""
            if clear_summary
            else ""
        )
        conn.execute(
            f"""
            UPDATE pinned_memory_facts_active
            SET fact_uuid = {self._dialect.bind},
                fact_text = {self._dialect.bind},
                valid_from_utc = {self._dialect.bind},
                invalid_after_utc = {self._dialect.bind},
                tags_json = {self._dialect.bind},
                metadata_json = {self._dialect.bind},
                source_conversation_id = {self._dialect.bind},
                source_task_id = {self._dialect.bind},
                source_turn_index = {self._dialect.bind},
                source_gateway_session_key = {self._dialect.bind},
                source_channel_name = {self._dialect.bind},
                source_chat_id = {self._dialect.bind},
                source_thread_id = {self._dialect.bind},
                created_by_kind = {self._dialect.bind},
                created_by_id = {self._dialect.bind},
                created_by_display_name = {self._dialect.bind},
                created_at_utc = {self._dialect.bind},
                updated_at_utc = {self._dialect.bind},
                source_key = {self._dialect.bind},
                sensitivity = {self._dialect.bind},
                sensitivity_set_by = {self._dialect.bind},
                sensitivity_told_at_utc = {self._dialect.bind}{summary_reset}
            WHERE bank = {self._dialect.bind} AND team_id = {self._dialect.bind} AND canonical_user_id = {self._dialect.bind} AND memory_id = {self._dialect.bind}
            """,
            (
                row.get("fact_uuid"),
                row.get("fact_text"),
                row.get("valid_from_utc"),
                row.get("invalid_after_utc"),
                row.get("tags_json"),
                row.get("metadata_json"),
                row.get("source_conversation_id"),
                row.get("source_task_id"),
                row.get("source_turn_index"),
                row.get("source_gateway_session_key"),
                row.get("source_channel_name"),
                row.get("source_chat_id"),
                row.get("source_thread_id"),
                row.get("created_by_kind"),
                row.get("created_by_id"),
                row.get("created_by_display_name"),
                row.get("created_at_utc"),
                row.get("updated_at_utc"),
                row.get("source_key"),
                *(row.get(column) for column in _SENSITIVITY_COLUMNS),
                row.get("bank"),
                row.get("team_id", ""),
                row.get("canonical_user_id", ""),
                row.get("memory_id"),
            ),
        )
        if sync_artifacts:
            self._sync_memory_artifact_refs_in_tx(conn, row)

    def _insert_event(
        self,
        conn: sqlite3.Connection,
        *,
        event_type: str,
        row: dict[str, Any],
        before: dict[str, Any],
        after: dict[str, Any],
        source: dict[str, Any],
        actor: dict[str, Any],
        created_at: str,
    ) -> str:
        event_id = new_id("pin_mem_evt")
        conn.execute(
            f"""
            INSERT INTO pinned_memory_fact_events (
                event_id, event_type, bank, team_id, canonical_user_id, memory_id, fact_uuid,
                before_json, after_json, source_conversation_id, source_task_id,
                source_gateway_session_key, source_channel_name, source_chat_id, source_thread_id,
                actor_kind, actor_id, actor_display_name, created_at_utc
            ) VALUES ({self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind}, {self._dialect.bind})
            """,
            (
                event_id,
                event_type,
                row.get("bank", ""),
                row.get("team_id", ""),
                row.get("canonical_user_id", ""),
                row.get("memory_id", 0),
                row.get("fact_uuid"),
                _json_dumps(_strip_summary_columns(before), default={}),
                _json_dumps(_strip_summary_columns(after), default={}),
                source.get("conversation_id"),
                source.get("task_id"),
                source.get("gateway_session_key"),
                source.get("channel_name"),
                source.get("chat_id"),
                source.get("thread_id"),
                actor.get("kind", "user"),
                actor.get("id"),
                actor.get("display_name"),
                created_at,
            ),
        )
        return event_id

    def _get_row(self, conn: sqlite3.Connection, *, bank: str, team_id: str, canonical_user_id: str, memory_id: int) -> PinnedMemoryDatabaseRow | None:
        row: PinnedMemoryDatabaseRow | None = conn.execute(
            f"""
            SELECT *
            FROM pinned_memory_facts_active
            WHERE bank = {self._dialect.bind} AND team_id = {self._dialect.bind} AND canonical_user_id = {self._dialect.bind} AND memory_id = {self._dialect.bind}
            """,
            (bank, team_id, canonical_user_id, memory_id),
        ).fetchone()
        return row

    def _require_row_after_mutation(
        self,
        row: PinnedMemoryDatabaseRow | None,
        *,
        operation: str,
        bank: str,
        team_id: str,
        canonical_user_id: str,
        memory_id: int,
    ) -> PinnedMemoryDatabaseRow:
        if row is not None:
            return row
        self._logger.error(
            "Pinned-memory mutation completed without a readable active row. "
            "event=pinned_memory_post_mutation_row_missing operation=%s bank=%s "
            "team_id=%s canonical_user_id=%s memory_id=%s",
            operation,
            bank,
            team_id,
            canonical_user_id,
            memory_id,
        )
        raise RuntimeError(
            f"Pinned-memory {operation} did not produce an active row for "
            f"{bank} memory_id={memory_id}."
        )

    def _row_to_fact(self, row: PinnedMemoryDatabaseRow) -> PinnedMemoryFactRow:
        data = dict(row)
        if "summary_attempt_count" in data:
            data["summary_attempt_count"] = int(data["summary_attempt_count"] or 0)
        mark, anomalous = stored_mark(data.get("sensitivity"), data.get("sensitivity_set_by"))
        if anomalous:
            self._logger.warning(
                "Normalized malformed stored sensitivity mark fail-closed. "
                "event=pinned_memory_malformed_sensitivity bank=%s memory_id=%s",
                data.get("bank"),
                data.get("memory_id"),
            )
        data["sensitivity"] = mark.value
        data["sensitivity_set_by"] = mark.set_by
        return PinnedMemoryFactRow(**data)


# How each kind of event is undone (``undo_memory_event``).
_UNDO_HANDLERS = {
    "create": _RelationalPinnedMemoryRepository._undo_create,
    "replace": _RelationalPinnedMemoryRepository._undo_replace,
    "delete": _RelationalPinnedMemoryRepository._undo_removal,
    "expire": _RelationalPinnedMemoryRepository._undo_removal,
}


class SqlitePinnedMemoryRepository(SqliteRepositoryMixin, _RelationalPinnedMemoryRepository):
    """SQLite lifecycle and database-specific operations."""

    _sqlite_row_factory = sqlite3.Row


class PostgresPinnedMemoryRepository(PostgresRepositoryMixin, _RelationalPinnedMemoryRepository):
    """Postgres implementation for pinned memory facts."""

    # ``begin_write`` takes this store's advisory lock; reads take none.
    _postgres_write_lock_key = PINNED_MEMORY_WRITE_LOCK_KEY


def create_pinned_memory_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> PinnedMemoryRepository:
    return create_backend_repository(
        storage_settings,
        repository_name="PinnedMemoryRepository",
        sqlite_cls=SqlitePinnedMemoryRepository,
        postgres_cls=PostgresPinnedMemoryRepository,
        logger=logger,
    )
