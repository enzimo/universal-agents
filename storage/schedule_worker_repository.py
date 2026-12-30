"""Schedule-owned worker policy and occurrence evidence.

Policy/target changes share the schedule transaction. Occurrence admission uses
an explicit connection participant called by the runtime snapshot unit of work;
only that commit can establish executable custody.
"""

from __future__ import annotations

from storage.read_only import repositories_are_read_only
from storage.schedule_execution_records import (
    ensure_execution_record_schema,
    prune_orphaned_execution_records_in_tx,
    write_execution_record_in_tx,
)
from storage.schedule_occurrences import (
    canonical_utc_iso,
    ensure_occurrence_schema,
    occurrence_index_columns,
)
from storage.schedule_repository import apply_schedule_worker_target_in_tx

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ua_kernel.identity_defaults import DEFAULT_CONTEXT_LIFETIME
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    SCHEDULE_WORKER_BINDING_SCHEMA_VERSION,
    ScheduleExecutionRecordV1,
    ScheduleOccurrenceV1,
    ScheduleWorkerBindingV1,
    WorkerDefinitionRecordV1,
    occurrence_identity,
)
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres
from storage.repository_base import DualBackendStore
from storage.row_codecs import as_utc as _as_utc, parse_utc as _occurrence_time
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.sqlite_connection import connect_sqlite
from storage.database_clock import database_now


logger = logging.getLogger(__name__)

OLD_SCHEDULE_WORKER_BINDINGS_PRESENT = "old_schedule_worker_bindings_present"
# Fields of the removed permission system (binding schema version 1).
_REMOVED_BINDING_FIELDS = ("observed_policy_ids", "access_review_request_ids")
_OLD_AUTHORITY_MODES = {"authorized": "held_access"}
# Fields of saved definition records from before default tools (access plan
# Phase 7); such a record is reported and not used (get_definition_record).
_REMOVED_DEFINITION_RECORD_FIELDS = frozenset({"tool_groups", "registry_ids"})
DEFAULT_BACKFILL_BATCH_SIZE = 500
DEFAULT_BACKFILL_MAX_BATCHES = 20
DEFAULT_PRUNE_BATCH_SIZE = 500
DEFAULT_PRUNE_MAX_BATCHES = 20
_SQL_IN_CHUNK_SIZE = 500
_UNREADABLE_OCCURRENCE_STATE = "unreadable"
EXPIRED_OCCURRENCE_STATE = "expired"
EXPIRED_OCCURRENCE_REASON = "identity_expired"


@dataclass(frozen=True, slots=True)
class ScheduleOccurrencePruneResult:
    """Counts and backlog status returned by ``ScheduleWorkerRepository.prune``."""

    backfilled: int = 0
    expired: int = 0
    deleted: int = 0
    has_more: bool = False


class ScheduleWorkerConflict(RuntimeError):
    """A guarded policy or occurrence transition lost its expected version."""


class OldScheduleWorkerBinding(RuntimeError):
    """Saved scheduled-worker settings are in the old access format.

    The runtime does not rewrite them (no automatic migration): an
    administrator runs ``assistant_cli access approve-existing``, which
    rewrites them in place (``rewrite_old_bindings``).
    """

    def __init__(self, schedule_id: str | None) -> None:
        super().__init__(
            f"Saved scheduled-worker settings for schedule {schedule_id or 'unknown'} are in the old access format "
            f"(reason_code={OLD_SCHEDULE_WORKER_BINDINGS_PRESENT}). Stop Universal Agents and run: "
            "assistant_cli.py access approve-existing --config <instance_config.yaml> --by <your user id>"
        )
        self.schedule_id = schedule_id


def _is_old_binding(payload: Any) -> bool:
    return isinstance(payload, dict) and payload.get("schema_version") != SCHEDULE_WORKER_BINDING_SCHEMA_VERSION


def binding_from_json(text: str) -> ScheduleWorkerBindingV1:
    """A saved binding; ``OldScheduleWorkerBinding`` for the old access format."""

    payload = json.loads(text)
    if _is_old_binding(payload):
        raise OldScheduleWorkerBinding(payload.get("schedule_id") if isinstance(payload, dict) else None)
    return ScheduleWorkerBindingV1.model_validate_json(text)


def rewritten_binding_json(text: str) -> str:
    """An old-format binding in the current format (drops removed fields, maps the authority mode)."""

    payload = {key: value for key, value in json.loads(text).items() if key not in _REMOVED_BINDING_FIELDS}
    payload["schema_version"] = SCHEDULE_WORKER_BINDING_SCHEMA_VERSION
    mode = str(payload.get("authority_mode") or "")
    payload["authority_mode"] = _OLD_AUTHORITY_MODES.get(mode, mode)
    return ScheduleWorkerBindingV1.model_validate(payload).model_dump_json()


def old_schedule_worker_bindings(settings: StorageSettings) -> tuple[str, ...]:
    """Schedule ids whose saved worker settings are in the old format, without creating anything.

    A SQLite database that does not exist yet has none. For Postgres a
    connection failure is logged and reported as none: the repository still
    refuses each old row when it is read.
    """

    if not settings.postgres_dsn and not (settings.sqlite_path and Path(settings.sqlite_path).is_file()):
        return ()
    try:
        connection = (
            connect_postgres(settings.postgres_dsn)
            if settings.postgres_dsn
            else connect_sqlite(str(settings.sqlite_path), row_factory=sqlite3.Row)
        )
        with connection as conn:
            rows = conn.execute(
                "SELECT schedule_id,payload_json,previous_binding_json FROM schedule_worker_bindings"
            ).fetchall()
    except Exception as exc:  # noqa: BLE001 - a missing table means no bindings; see docstring
        if "schedule_worker_bindings" in str(exc):
            return ()
        logger.warning(
            "Could not check saved scheduled-worker settings for the old format; each old row is refused "
            "when read. event=schedule_worker_binding_check_failed error=%s",
            exc,
        )
        return ()
    return tuple(
        str(row[0])
        for row in rows
        if any(text and _is_old_binding(json.loads(text)) for text in (row[1], row[2]))
    )


def schedule_from_row(row: Any) -> ScheduledMessage:
    schedule = ScheduledMessage.model_validate_json(row["schedule_json"])
    overrides = {
        name: row[name]
        for name in (
            "next_fire_at",
            "paused_until",
            "expires_at_utc",
            "claim_team_id",
            "claim_named_agent_type",
            "claim_agent_id",
        )
    }
    return schedule.model_copy(update={**overrides, "enabled": bool(row["enabled"])})


class ScheduleWorkerRepository(DualBackendStore):
    def __init__(self, settings: StorageSettings) -> None:
        if repositories_are_read_only():
            self._init_storage(settings, missing_storage_message=None, ensure_parent_dir=False)
            return
        self._init_storage(settings, missing_storage_message=None)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute("""CREATE TABLE IF NOT EXISTS schedule_worker_bindings (
                schedule_id TEXT PRIMARY KEY, team_id TEXT NOT NULL,
                owner_id TEXT NOT NULL, revision INTEGER NOT NULL,
                payload_json TEXT NOT NULL, pending_schedule_json TEXT,
                previous_binding_json TEXT
            )""")
            # Review evidence for a binding's target definition. Kept apart from
            # the binding so the binding's strict stored shape never changes for it.
            conn.execute("""CREATE TABLE IF NOT EXISTS schedule_worker_definition_records (
                schedule_id TEXT PRIMARY KEY, team_id TEXT NOT NULL,
                payload_json TEXT NOT NULL
            )""")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS schedule_worker_team ON schedule_worker_bindings(team_id,owner_id)"
            )
            # Keep the exact schema-setup advisory lock order used by ScheduleRepository
            # (schedule_occurrences -> schedule_execution_records) to avoid AB-BA deadlocks
            # when both stores initialize concurrently on PostgreSQL.
            ensure_occurrence_schema(conn)
            ensure_execution_record_schema(conn)
            conn.execute("""CREATE TABLE IF NOT EXISTS schedule_worker_attempts (
                occurrence_id TEXT PRIMARY KEY, schedule_id TEXT NOT NULL,
                team_id TEXT NOT NULL, attempts INTEGER NOT NULL DEFAULT 0,
                launch_id TEXT, next_attempt_at TEXT, reason TEXT,
                review_generation INTEGER NOT NULL DEFAULT 0, review_at TEXT
            )""")
            conn.commit()

    def get_definition_record(
        self, schedule_id: str, team_id: str
    ) -> WorkerDefinitionRecordV1 | None:
        """The saved definition record, or None when there is none usable.

        A record saved before default tools replaced tool groups (access plan
        Phase 7) is review evidence in a removed shape. It is reported and
        treated as missing, never rewritten: the reconciliation pass records
        the current definition of a shipped type, and a changed team
        definition is reviewed without the earlier copy (the same path as any
        schedule saved without a record).
        """
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT payload_json FROM schedule_worker_definition_records WHERE schedule_id={p} AND team_id={p}",
                (schedule_id, team_id),
            ).fetchone()
        if not row:
            return None
        payload = json.loads(row[0])
        if isinstance(payload, dict) and _REMOVED_DEFINITION_RECORD_FIELDS & set(payload):
            logger.warning(
                "A scheduled worker's saved definition record names removed tool groups; it is not used. "
                "event=schedule_worker_definition_record_outdated schedule_id=%s team_id=%s",
                schedule_id,
                team_id,
            )
            return None
        return WorkerDefinitionRecordV1.model_validate(payload)

    def save_definition_record(self, record: WorkerDefinitionRecordV1) -> bool:
        """Save review evidence only for the binding revision it describes."""
        p = self.dialect.bind
        suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"SELECT revision FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}{suffix}",
                (record.schedule_id, record.team_id),
            ).fetchone()
            if row is None or int(row[0]) != record.policy_revision:
                conn.commit()
                return False
            self._write_definition_record(conn, record)
            conn.commit()
            return True

    def _write_definition_record(
        self, conn: Any, record: WorkerDefinitionRecordV1
    ) -> None:
        p = self.dialect.bind
        conn.execute(
            f"INSERT INTO schedule_worker_definition_records(schedule_id,team_id,payload_json) VALUES ({p},{p},{p}) ON CONFLICT(schedule_id) DO UPDATE SET team_id=excluded.team_id,payload_json=excluded.payload_json",
            (record.schedule_id, record.team_id, record.model_dump_json()),
        )

    def get_execution_record(
        self, schedule_id: str, team_id: str
    ) -> ScheduleExecutionRecordV1 | None:
        """Return the saved execution-identity snapshot, or None when absent or unreadable."""
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT payload_json FROM schedule_worker_execution_records WHERE schedule_id={p} AND team_id={p}",
                (schedule_id, team_id),
            ).fetchone()
        if not row:
            return None
        try:
            return ScheduleExecutionRecordV1.model_validate_json(row[0])
        except (ValidationError, ValueError):
            logger.warning(
                "A scheduled worker's saved execution record could not be read; treating it as missing. "
                "event=schedule_worker_execution_record_unreadable schedule_id=%s team_id=%s",
                schedule_id,
                team_id,
            )
            return None

    def save_execution_record(self, record: ScheduleExecutionRecordV1) -> bool:
        """Save execution review evidence only for a live schedule and matching binding revision."""
        p = self.dialect.bind
        suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
        with self._connect() as conn:
            conn.begin_write()
            # Lock scheduled_messages before schedule_worker_bindings (matching configure)
            # so deleted schedules cannot have their task text resurrected by a concurrent backfill.
            sched_row = conn.execute(
                f"SELECT 1 FROM scheduled_messages WHERE schedule_id={p}{suffix}",
                (record.schedule_id,),
            ).fetchone()
            if sched_row is None:
                conn.commit()
                return False
            row = conn.execute(
                f"SELECT revision, payload_json, pending_schedule_json "
                f"FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}{suffix}",
                (record.schedule_id, record.team_id),
            ).fetchone()
            if row is None or int(row[0]) != record.policy_revision or row[2]:
                conn.commit()
                return False
            current_binding = binding_from_json(row[1])
            if current_binding.execution_digest != record.execution_digest:
                conn.commit()
                return False
            self._write_execution_record(conn, record)
            conn.commit()
            return True

    def prune_orphaned_execution_records(self, team_id: str) -> None:
        """Delete execution snapshots whose schedule or binding no longer exists."""
        with self._connect() as conn:
            conn.begin_write()
            prune_orphaned_execution_records_in_tx(conn, self.dialect, team_id)
            conn.commit()

    def _write_execution_record(
        self, conn: Any, record: ScheduleExecutionRecordV1
    ) -> None:
        write_execution_record_in_tx(conn, self.dialect, record)

    def get_pending_schedule(
        self, schedule_id: str, team_id: str
    ) -> ScheduledMessage | None:
        """Return the queued target candidate when a retarget waits behind a live claim."""
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT pending_schedule_json FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}",
                (schedule_id, team_id),
            ).fetchone()
        if not row or not row[0]:
            return None
        return ScheduledMessage.model_validate_json(row[0])

    @staticmethod
    def transfer_custody(
        conn: Any,
        dialect: SqlDialect,
        *,
        sources: tuple[str, ...],
        replacement_agent_id: str,
        team_id: str | None,
        task_ids: tuple[str, ...],
    ) -> None:
        """Move occurrence evidence with the runtime recovery commit."""
        if not task_ids or not team_id or not sources:
            return
        p = dialect.bind
        rows = conn.execute(
            f"SELECT payload_json FROM schedule_occurrences "
            f"WHERE agent_id IN ({','.join([p] * len(sources))}) "
            f"AND team_id={p} AND finished_at IS NULL",
            (*sources, team_id),
        ).fetchall()
        for row in rows:
            record = ScheduleOccurrenceV1.model_validate_json(row[0])
            if (
                record.finished_at_utc is not None
                or (record.coalesced_into_task_id or record.task_id) not in task_ids
            ):
                continue
            record = record.model_copy(update={"agent_id": replacement_agent_id})
            state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
            conn.execute(
                f"UPDATE schedule_occurrences "
                f"SET agent_id={p},state={p},due_at={p},admitted_at={p},finished_at={p},payload_json={p} "
                f"WHERE occurrence_id={p} AND finished_at IS NULL",
                (
                    replacement_agent_id,
                    state,
                    due_at,
                    admitted_at,
                    finished_at,
                    record.model_dump_json(),
                    record.occurrence_id,
                ),
            )

    def get_binding(
        self,
        schedule_id: str,
        *,
        team_id: str,
        owner_id: str | None = None,
        active: bool = False,
    ) -> ScheduleWorkerBindingV1 | None:
        p = self.dialect.bind
        with self._connect() as conn:
            column = (
                "CASE WHEN pending_schedule_json IS NULL THEN payload_json ELSE previous_binding_json END"
                if active
                else "payload_json"
            )
            row = conn.execute(
                f"SELECT {column} FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}",
                (schedule_id, team_id),
            ).fetchone()
        binding = binding_from_json(row[0]) if row and row[0] else None
        return (
            binding
            if binding is None
            or owner_id is None
            or binding.owner_canonical_user_id == owner_id
            else None
        )

    def list_bindings(self, team_id: str) -> tuple[ScheduleWorkerBindingV1, ...]:
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM schedule_worker_bindings WHERE team_id={self.dialect.bind} ORDER BY schedule_id",
                (team_id,),
            ).fetchall()
        return tuple(binding_from_json(row[0]) for row in rows)

    def configure(
        self,
        binding: ScheduleWorkerBindingV1,
        candidate: ScheduledMessage,
        *,
        expected_revision: int,
        expected_control_digest: str,
        system_mutation_permit: Any = None,
        require_unclaimed: bool = False,
        system_request_binding: dict[str, Any] | None = None,
        definition_record: WorkerDefinitionRecordV1 | None = None,
        execution_record: ScheduleExecutionRecordV1 | None = None,
    ) -> bool:
        from storage.schedule_permits import schedule_control_state_digest

        p = self.dialect.bind
        suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
        if binding.revision != expected_revision + 1:
            raise ScheduleWorkerConflict("policy_revision_must_advance")
        _require_record_for(binding, definition_record)
        _require_execution_record_for(binding, execution_record)
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"SELECT * FROM scheduled_messages WHERE schedule_id={p}{suffix}",
                (binding.schedule_id,),
            ).fetchone()
            if (
                row is None
                or row["claim_team_id"] != binding.team_id
                or row["owner_canonical_user_id"] != binding.owner_canonical_user_id
            ):
                raise ScheduleWorkerConflict("schedule_not_found_in_scope")
            if (
                schedule_control_state_digest(schedule_from_row(row))
                != expected_control_digest
            ):
                raise ScheduleWorkerConflict("schedule_revision_conflict")
            from storage.schedule_permits import require_schedule_mutation_permit

            require_schedule_mutation_permit(
                schedule_from_row(row), operation="update",
                permit=system_mutation_permit, candidate=candidate,
                request_binding=system_request_binding,
            )
            stored = conn.execute(
                f"SELECT revision,CASE WHEN pending_schedule_json IS NOT NULL THEN previous_binding_json ELSE payload_json END FROM schedule_worker_bindings WHERE schedule_id={p}",
                (binding.schedule_id,),
            ).fetchone()
            if (int(stored[0]) if stored else 0) != expected_revision:
                raise ScheduleWorkerConflict("policy_revision_conflict")
            now = database_now(conn).isoformat()
            pending = bool(
                row["claim_token"]
                and row["claim_expires_at"]
                and row["claim_expires_at"] > now
            )
            if pending and require_unclaimed:
                raise ScheduleWorkerConflict("schedule_upgrade_requires_no_active_claim")
            conn.execute(
                f"INSERT INTO schedule_worker_bindings(schedule_id,team_id,owner_id,revision,payload_json,pending_schedule_json) VALUES ({','.join([p] * 6)}) ON CONFLICT(schedule_id) DO UPDATE SET owner_id=excluded.owner_id,revision=excluded.revision,payload_json=excluded.payload_json,pending_schedule_json=excluded.pending_schedule_json",
                (
                    binding.schedule_id,
                    binding.team_id,
                    binding.owner_canonical_user_id,
                    binding.revision,
                    binding.model_dump_json(),
                    candidate.model_dump_json() if pending else None,
                ),
            )
            conn.execute(
                f"UPDATE schedule_worker_bindings SET previous_binding_json={p} WHERE schedule_id={p}",
                (stored[1] if pending and stored else None, binding.schedule_id),
            )
            if definition_record is not None:
                self._write_definition_record(conn, definition_record)
            if execution_record is not None:
                self._write_execution_record(conn, execution_record)
            if not pending:
                # Run notes are not control state: keep the ones runs wrote
                # since the candidate was read, rather than the candidate's copy.
                self._apply_target(
                    conn, candidate.model_copy(update={"schedule_memory": schedule_from_row(row).schedule_memory})
                )
            conn.commit()
            return pending

    def _apply_target(self, conn: Any, schedule: ScheduledMessage) -> None:
        # Preserve due time, claims, counts and memory. Only the guarded control
        # candidate is replaced; firing bookkeeping owns the other columns.
        apply_schedule_worker_target_in_tx(conn, self.dialect, schedule)

    def apply_pending(self, schedule_id: str, team_id: str) -> bool:
        p = self.dialect.bind
        suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"SELECT * FROM scheduled_messages WHERE schedule_id={p} AND claim_team_id={p}{suffix}",
                (schedule_id, team_id),
            ).fetchone()
            pending = conn.execute(
                f"SELECT pending_schedule_json FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}",
                (schedule_id, team_id),
            ).fetchone()
            if row is None or pending is None or not pending[0]:
                return False
            now = database_now(conn).isoformat()
            if (
                row["claim_token"]
                and row["claim_expires_at"]
                and row["claim_expires_at"] > now
            ):
                return False
            candidate = ScheduledMessage.model_validate_json(pending[0])
            current = schedule_from_row(row)
            candidate = current.model_copy(
                update={
                    "claim_named_agent_type": candidate.claim_named_agent_type,
                    "claim_agent_id": candidate.claim_agent_id,
                    "payload_header": candidate.payload_header,
                    "payload_meta": candidate.payload_meta,
                }
            )
            self._apply_target(conn, candidate)
            conn.execute(
                f"UPDATE schedule_worker_bindings SET pending_schedule_json=NULL,previous_binding_json=NULL WHERE schedule_id={p}",
                (schedule_id,),
            )
            conn.commit()
            return True

    def get_occurrence(
        self, occurrence_id: str, team_id: str
    ) -> ScheduleOccurrenceV1 | None:
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences WHERE occurrence_id={p} AND team_id={p}",
                (occurrence_id, team_id),
            ).fetchone()
        return ScheduleOccurrenceV1.model_validate_json(row[0]) if row else None

    def for_task(self, task_id: str, team_id: str) -> ScheduleOccurrenceV1 | None:
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences WHERE task_id={p} AND team_id={p}",
                (task_id, team_id),
            ).fetchone()
        return ScheduleOccurrenceV1.model_validate_json(row[0]) if row else None

    def latest_occurrence(
        self, schedule_id: str, team_id: str
    ) -> ScheduleOccurrenceV1 | None:
        p = self.dialect.bind
        with self._connect() as conn:
            indexed = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND schedule_id={p} AND admitted_at IS NOT NULL "
                f"ORDER BY admitted_at DESC LIMIT 1",
                (team_id, schedule_id),
            ).fetchone()
            legacy = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND schedule_id={p} AND admitted_at IS NULL AND state IS NULL",
                (team_id, schedule_id),
            ).fetchall()
        records = [
            *(
                [ScheduleOccurrenceV1.model_validate_json(indexed[0])]
                if indexed is not None
                else []
            ),
            *(ScheduleOccurrenceV1.model_validate_json(row[0]) for row in legacy),
        ]
        return (
            max(
                records,
                key=lambda record: record.admitted_at_utc or record.created_at_utc,
            )
            if records
            else None
        )

    @staticmethod
    def commit_admission(
        conn: Any, dialect: SqlDialect, occurrence: ScheduleOccurrenceV1
    ) -> None:
        """Participate in the runtime-snapshot transaction; never commit here."""
        p = dialect.bind
        suffix = " FOR UPDATE" if dialect == POSTGRES else ""
        columns = (
            "claim_token",
            "claimed_by_agent_id",
            "next_fire_at",
            "enabled",
            "claim_expires_at",
            "paused_until",
            "expires_at_utc",
            "claim_team_id",
            "owner_canonical_user_id",
            "claim_named_agent_type",
            "claim_agent_id",
        )
        result = conn.execute(
            f"SELECT {','.join(columns)} FROM scheduled_messages WHERE schedule_id={p}{suffix}",
            (occurrence.schedule_id,),
        ).fetchone()
        row = (
            {key: result[index] for index, key in enumerate(columns)}
            if result
            else None
        )
        now = database_now(conn).isoformat()
        if (
            row is None
            or row["claim_token"] != occurrence.claim_token
            or row["claimed_by_agent_id"] != occurrence.agent_id
            or row["next_fire_at"] != occurrence.due_at
            or row["next_fire_at"] > now
            or not row["enabled"]
            or not row["claim_expires_at"]
            or row["claim_expires_at"] <= now
            or (row["paused_until"] and row["paused_until"] > now)
            or (row["expires_at_utc"] and row["expires_at_utc"] <= now)
        ):
            raise ScheduleWorkerConflict("stale_schedule_admission_claim")
        if (row["claim_team_id"] or "") != occurrence.team_id or (
            row["owner_canonical_user_id"] or ""
        ) != occurrence.owner_canonical_user_id:
            raise ScheduleWorkerConflict("schedule_admission_scope_mismatch")
        if (
            row["claim_named_agent_type"]
            and row["claim_named_agent_type"] != occurrence.named_agent_type
        ) or (
            row["claim_agent_id"] and row["claim_agent_id"] != occurrence.agent_id
        ) or not (
            row["claim_named_agent_type"] or row["claim_agent_id"]
        ):
            raise ScheduleWorkerConflict("schedule_admission_target_mismatch")
        if occurrence.policy_revision is not None:
            policy = conn.execute(
                f"SELECT COALESCE(previous_binding_json,payload_json) FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}{suffix}",
                (occurrence.schedule_id, occurrence.team_id),
            ).fetchone()
            binding = binding_from_json(policy[0]) if policy else None
            if (
                binding is None
                or binding.revision != occurrence.policy_revision
                or binding.execution_digest != occurrence.execution_digest
            ):
                raise ScheduleWorkerConflict("schedule_policy_changed_before_admission")
        if occurrence.launch_id is not None:
            from custom_messages.contracts.schedule_worker_v1 import (
                AgentLaunchV1,
                AgentLaunchState,
            )

            row = conn.execute(
                f"SELECT payload_json FROM agent_launches WHERE launch_id={p}{suffix}",
                (occurrence.launch_id,),
            ).fetchone()
            launch = AgentLaunchV1.model_validate_json(row[0]) if row else None
            if (
                launch is None
                or launch.agent_id != occurrence.agent_id
                or launch.state != AgentLaunchState.READY
                or launch.lease_expires_at_utc.isoformat() <= now
            ):
                raise ScheduleWorkerConflict("worker_launch_custody_lost")
        record = occurrence.model_copy(
            update={
                "state": "coalesced"
                if occurrence.coalesced_into_task_id
                else "admitted",
                "admitted_at_utc": database_now(conn),
            }
        )
        state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
        inserted = conn.execute(
            f"INSERT INTO schedule_occurrences("
            f"occurrence_id,schedule_id,task_id,team_id,owner_id,agent_id,"
            f"state,due_at,admitted_at,finished_at,payload_json"
            f") VALUES ({','.join([p] * 11)}) ON CONFLICT(occurrence_id) DO NOTHING",
            (
                record.occurrence_id,
                record.schedule_id,
                record.task_id,
                record.team_id,
                record.owner_canonical_user_id,
                record.agent_id,
                state,
                due_at,
                admitted_at,
                finished_at,
                record.model_dump_json(),
            ),
        )
        if inserted.rowcount != 1:
            raise ScheduleWorkerConflict("schedule_occurrence_already_admitted")

    def attempt(self, occurrence_id: str, team_id: str) -> dict[str, Any] | None:
        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT * FROM schedule_worker_attempts WHERE occurrence_id={p} AND team_id={p}",
                (occurrence_id, team_id),
            ).fetchone()
        return dict(row) if row else None

    def record_attempt(
        self,
        *,
        occurrence_id: str,
        schedule_id: str,
        team_id: str,
        launch_id: str | None,
        next_attempt_at: datetime,
        reason: str | None,
        increment: bool,
    ) -> None:
        p = self.dialect.bind
        with self._connect() as conn:
            conn.execute(
                f"INSERT INTO schedule_worker_attempts(occurrence_id,schedule_id,team_id,attempts,launch_id,next_attempt_at,reason) VALUES ({','.join([p] * 7)}) ON CONFLICT(occurrence_id) DO UPDATE SET attempts=schedule_worker_attempts.attempts+CASE WHEN schedule_worker_attempts.launch_id=excluded.launch_id THEN 0 ELSE excluded.attempts END,launch_id=excluded.launch_id,next_attempt_at=excluded.next_attempt_at,reason=excluded.reason",
                (
                    occurrence_id,
                    schedule_id,
                    team_id,
                    int(increment),
                    launch_id,
                    next_attempt_at.isoformat(),
                    reason,
                ),
            )
            conn.commit()

    def mark_blocked(
        self,
        schedule_id: str,
        team_id: str,
        reason: str | None,
    ) -> None:
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
            row = conn.execute(
                f"SELECT payload_json FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}{suffix}",
                (schedule_id, team_id),
            ).fetchone()
            if row:
                current = binding_from_json(row[0])
                binding = current.model_copy(
                    update={
                        "blocked_reason": reason,
                        "blocked_since_utc": (
                            current.blocked_since_utc or database_now(conn)
                        )
                        if reason
                        else None,
                    }
                )
                conn.execute(
                    f"UPDATE schedule_worker_bindings SET payload_json={p} WHERE schedule_id={p} AND revision={p}",
                    (binding.model_dump_json(), schedule_id, binding.revision),
                )
            conn.commit()

    def rebind_execution(
        self,
        schedule_id: str,
        team_id: str,
        *,
        expected_digest: str,
        new_digest: str,
        owner_id: str,
        clear_reasons: frozenset[str] = frozenset(),
        execution_record: ScheduleExecutionRecordV1 | None = None,
    ) -> bool:
        """Point the saved policy at a schedule changed by an authorized path; True if done.

        Callers change a schedule under the authority a re-save needs (the
        owner's own request, a person's approval, or trusted runtime code) and
        then move the binding's execution identity along, compare-and-set on
        ``expected_digest`` so a binding that was already stale (or changed
        meanwhile) is left for review. The revision is kept: the policy did not
        change, and in-flight starts stay valid. A block listed in
        ``clear_reasons`` is lifted because its cause is gone. A binding with a
        retarget waiting behind a claim is left alone.
        """
        if execution_record is not None and (
            execution_record.schedule_id,
            execution_record.team_id,
            execution_record.execution_digest,
        ) != (schedule_id, team_id, new_digest):
            raise ScheduleWorkerConflict("execution_record_does_not_match_policy")

        p = self.dialect.bind
        suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
        with self._connect() as conn:
            conn.begin_write()
            # Lock scheduled_messages before schedule_worker_bindings (matching configure)
            # so a concurrent schedule deletion cannot have its execution record resurrected.
            sched_row = conn.execute(
                f"SELECT 1 FROM scheduled_messages WHERE schedule_id={p}{suffix}",
                (schedule_id,),
            ).fetchone()
            if sched_row is None:
                conn.commit()
                return False
            row = conn.execute(
                f"SELECT payload_json,pending_schedule_json FROM schedule_worker_bindings WHERE schedule_id={p} AND team_id={p}{suffix}",
                (schedule_id, team_id),
            ).fetchone()
            if row is None or row[1]:
                return False
            current = binding_from_json(row[0])
            if (
                current.execution_digest != expected_digest
                or current.owner_canonical_user_id != owner_id
            ):
                return False
            update: dict[str, Any] = {"execution_digest": new_digest}
            if current.blocked_reason in clear_reasons:
                update.update(blocked_reason=None, blocked_since_utc=None)
            binding = current.model_copy(update=update)
            cursor = conn.execute(
                f"UPDATE schedule_worker_bindings SET payload_json={p} WHERE schedule_id={p} AND revision={p}",
                (binding.model_dump_json(), schedule_id, binding.revision),
            )
            moved = int(cursor.rowcount) == 1
            if moved and execution_record is not None:
                self._write_execution_record(
                    conn,
                    execution_record.model_copy(update={"policy_revision": current.revision}),
                )
            conn.commit()
            return moved

    def rewrite_old_bindings(self) -> tuple[str, ...]:
        """Rewrite every old-format binding in place; returns the schedule ids changed.

        Only ``assistant_cli access approve-existing`` calls this (an
        administrator's explicit step). Each rewritten row validates against
        the current model before it is written.
        """

        p = self.dialect.bind
        suffix = " FOR UPDATE" if self.dialect == POSTGRES else ""
        changed: list[str] = []
        with self._connect() as conn:
            conn.begin_write()
            rows = conn.execute(
                f"SELECT schedule_id,payload_json,previous_binding_json FROM schedule_worker_bindings{suffix}"
            ).fetchall()
            for row in rows:
                # By position: a PostgreSQL row is a mapping, and unpacking it gives its column names.
                schedule_id, payload, previous = row[0], row[1], row[2]
                old_payload = bool(payload) and _is_old_binding(json.loads(payload))
                old_previous = bool(previous) and _is_old_binding(json.loads(previous))
                if not (old_payload or old_previous):
                    continue
                conn.execute(
                    f"UPDATE schedule_worker_bindings SET payload_json={p},previous_binding_json={p} WHERE schedule_id={p}",
                    (
                        rewritten_binding_json(payload) if old_payload else payload,
                        rewritten_binding_json(previous) if old_previous else previous,
                        schedule_id,
                    ),
                )
                changed.append(str(schedule_id))
            conn.commit()
        return tuple(changed)

    @staticmethod
    def record_terminal_task(
        conn: Any, dialect: SqlDialect, *, agent_id: str, task_id: str, outcome: str,
        reason: str | None = None,
    ) -> None:
        """Close a run's receipts in its terminal snapshot or supersession transaction."""
        p = dialect.bind
        rows = conn.execute(
            f"SELECT payload_json FROM schedule_occurrences "
            f"WHERE agent_id={p} AND finished_at IS NULL",
            (agent_id,),
        ).fetchall()
        terminal_state = "superseded" if outcome == "superseded" else "finished"
        update = {"finished_at_utc": database_now(conn), "outcome": outcome}
        if reason is not None:
            update["reason"] = reason
        for row in rows:
            record = ScheduleOccurrenceV1.model_validate_json(row[0])
            if (
                record.coalesced_into_task_id or record.task_id
            ) != task_id or record.finished_at_utc is not None:
                continue
            # A coalesced occurrence never ran itself; keep that fact and
            # only close it with the run it was merged into.
            record = record.model_copy(update={
                **update, "state": "coalesced" if record.coalesced_into_task_id else terminal_state,
            })
            state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
            conn.execute(
                f"UPDATE schedule_occurrences "
                f"SET state={p},due_at={p},admitted_at={p},finished_at={p},payload_json={p} "
                f"WHERE occurrence_id={p} AND finished_at IS NULL",
                (
                    state,
                    due_at,
                    admitted_at,
                    finished_at,
                    record.model_dump_json(),
                    record.occurrence_id,
                ),
            )

    def unfinished_occurrences(
        self, schedule_id: str, team_id: str
    ) -> tuple[ScheduleOccurrenceV1, ...]:
        """Admitted runs of this schedule that have not finished yet."""
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE schedule_id={p} AND finished_at IS NULL AND team_id={p}",
                (schedule_id, team_id),
            ).fetchall()
        records = (ScheduleOccurrenceV1.model_validate_json(row[0]) for row in rows)
        return tuple(
            record
            for record in records
            if record.state == "admitted" and record.finished_at_utc is None
        )

    def recent_occurrences(
        self, team_id: str, *, finished_after: datetime
    ) -> tuple[ScheduleOccurrenceV1, ...]:
        """Unfinished occurrences plus recently finished ones still within team-view retention."""
        p = self.dialect.bind
        cutoff = canonical_utc_iso(finished_after)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND (finished_at IS NULL OR finished_at > {p})",
                (team_id, cutoff),
            ).fetchall()
        return tuple(ScheduleOccurrenceV1.model_validate_json(row[0]) for row in rows)

    def occurrences_for_schedule(
        self, schedule_id: str, team_id: str
    ) -> tuple[ScheduleOccurrenceV1, ...]:
        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND schedule_id={p} "
                f"AND (state IS NULL OR state != {p})",
                (team_id, schedule_id, _UNREADABLE_OCCURRENCE_STATE),
            ).fetchall()
        return tuple(ScheduleOccurrenceV1.model_validate_json(row[0]) for row in rows)

    def ran_again_since(self, schedule_id: str, team_id: str, due_at: str) -> bool:
        """Whether a later occurrence of this schedule ran as its own task.

        Occurrences coalesced into an earlier run did not run themselves, so
        they do not count: they rely on that earlier run.
        """
        cutoff = _occurrence_time(due_at)
        cutoff_iso = canonical_utc_iso(cutoff)
        p = self.dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND schedule_id={p} AND due_at > {p} "
                f"AND state IN ('admitted', 'finished') "
                f"ORDER BY due_at DESC",
                (team_id, schedule_id, cutoff_iso),
            )
            while (row := cursor.fetchone()) is not None:
                if _is_later_own_run(row[0], cutoff):
                    return True
            legacy = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND schedule_id={p} AND due_at IS NULL AND state IS NULL",
                (team_id, schedule_id),
            )
            while (row := legacy.fetchone()) is not None:
                if _is_later_own_run(row[0], cutoff):
                    return True
        return False

    def reassign_run(
        self,
        task_id: str,
        team_id: str,
        *,
        from_agent_id: str,
        to_agent_id: str,
        launch_id: str | None,
    ) -> int:
        """Move an unfinished run to the worker that accepted it again.

        Fenced on the previous owner so a run that another worker already took
        over, or that finished, is never moved. Occurrences coalesced into the
        run move with it so they close when it finishes.
        """
        p = self.dialect.bind
        moved = 0
        with self._connect() as conn:
            conn.begin_write()
            rows = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences "
                f"WHERE agent_id={p} AND team_id={p} AND finished_at IS NULL",
                (from_agent_id, team_id),
            ).fetchall()
            for row in rows:
                record = ScheduleOccurrenceV1.model_validate_json(row[0])
                if (
                    record.coalesced_into_task_id or record.task_id
                ) != task_id or record.finished_at_utc is not None:
                    continue
                record = record.model_copy(
                    update={"agent_id": to_agent_id, "launch_id": launch_id}
                )
                state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
                cursor = conn.execute(
                    f"UPDATE schedule_occurrences "
                    f"SET agent_id={p},state={p},due_at={p},admitted_at={p},finished_at={p},payload_json={p} "
                    f"WHERE occurrence_id={p} AND agent_id={p} AND finished_at IS NULL",
                    (
                        to_agent_id,
                        state,
                        due_at,
                        admitted_at,
                        finished_at,
                        record.model_dump_json(),
                        record.occurrence_id,
                        from_agent_id,
                    ),
                )
                moved += int(cursor.rowcount == 1)
            conn.commit()
        return moved

    def backfill_occurrences(
        self,
        *,
        batch_size: int = DEFAULT_BACKFILL_BATCH_SIZE,
        max_batches: int = DEFAULT_BACKFILL_MAX_BATCHES,
    ) -> tuple[int, bool]:
        """Populate indexed columns on legacy rows created before this schema upgrade.

        Runs in short bounded write transactions so large pre-upgrade databases
        drain incrementally without holding the SQLite write lock for long.
        Returns ``(rows_updated, has_more)``.
        """
        if batch_size < 1 or max_batches < 1:
            raise ValueError("batch_size and max_batches must be at least 1.")
        total = 0
        for _ in range(max_batches):
            fetched, updated = self._backfill_batch(batch_size)
            total += updated
            if fetched < batch_size:
                return total, False
        with self._connect() as conn:
            remaining = conn.execute(
                "SELECT 1 FROM schedule_occurrences WHERE state IS NULL LIMIT 1"
            ).fetchone()
        return total, remaining is not None

    def _backfill_batch(self, batch_size: int) -> tuple[int, int]:
        p = self.dialect.bind
        lock_suffix = " FOR UPDATE SKIP LOCKED" if self.dialect == POSTGRES else ""
        updated = 0
        with self._connect() as conn:
            conn.begin_write()
            rows = conn.execute(
                f"SELECT occurrence_id, payload_json FROM schedule_occurrences "
                f"WHERE state IS NULL ORDER BY occurrence_id LIMIT {p}{lock_suffix}",
                (batch_size,),
            ).fetchall()
            for row in rows:
                occurrence_id, payload_json = row[0], row[1]
                try:
                    record = ScheduleOccurrenceV1.model_validate_json(payload_json)
                    state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
                except (ValidationError, ValueError):
                    logger.warning(
                        "A legacy run receipt cannot be read during column backfill; "
                        "marking it unreadable so cleanup can proceed. "
                        "event=schedule_occurrence_backfill_unreadable occurrence_id=%s",
                        occurrence_id,
                    )
                    now_iso = canonical_utc_iso(database_now(conn))
                    cursor = conn.execute(
                        f"UPDATE schedule_occurrences SET state={p},finished_at={p} "
                        f"WHERE occurrence_id={p} AND state IS NULL",
                        (_UNREADABLE_OCCURRENCE_STATE, now_iso, occurrence_id),
                    )
                    updated += int(cursor.rowcount == 1)
                    continue
                cursor = conn.execute(
                    f"UPDATE schedule_occurrences "
                    f"SET state={p},due_at={p},admitted_at={p},finished_at={p} "
                    f"WHERE occurrence_id={p} AND state IS NULL",
                    (state, due_at, admitted_at, finished_at, occurrence_id),
                )
                updated += int(cursor.rowcount == 1)
            conn.commit()
        return len(rows), updated

    def supersede_run(self, task_id: str, team_id: str, *, reason: str) -> bool:
        """Close an interrupted run and the occurrences merged into it together."""
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"SELECT payload_json FROM schedule_occurrences WHERE task_id={p} AND team_id={p}",
                (task_id, team_id),
            ).fetchone()
            if row is None:
                return False
            record = ScheduleOccurrenceV1.model_validate_json(row[0])
            if record.finished_at_utc is not None:
                return False
            # A coalesced fire depends on this run even though it never ran
            # itself. Use the terminal-snapshot path so neither receipt can
            # keep an exhausted schedule after supersession.
            self.record_terminal_task(
                conn, self.dialect, agent_id=record.agent_id, task_id=task_id,
                outcome="superseded", reason=reason,
            )
            conn.commit()
        return True

    def prune(
        self,
        team_id: str,
        *,
        before: datetime,
        now: datetime | None = None,
        batch_size: int = DEFAULT_PRUNE_BATCH_SIZE,
        max_batches: int = DEFAULT_PRUNE_MAX_BATCHES,
    ) -> ScheduleOccurrencePruneResult:
        """Backfill legacy rows, expire >7d stuck receipts, and batch-prune old finished receipts.

        Deletes finished receipts older than ``before`` for both live and deleted
        schedules in bounded write transactions while strictly preserving:
        (i) any unfinished receipt, (ii) the receipt for a live schedule's current
        ``next_fire_at`` (replay protection), and (iii) the newest closed and newest
        ``state='finished'`` receipt of each live schedule (inspection and
        interruption-streak reset).
        """
        if batch_size < 1 or max_batches < 1:
            raise ValueError("batch_size and max_batches must be at least 1.")
        before_utc = _as_utc(before)
        before_iso = canonical_utc_iso(before_utc)
        assert before_iso is not None
        effective_now = self._resolve_now(now)
        backfilled, backfill_has_more = self.backfill_occurrences(
            batch_size=batch_size, max_batches=max_batches
        )
        expired, expire_has_more = self._expire_unfinished_occurrences(
            team_id,
            effective_now=effective_now,
            batch_size=batch_size,
            max_batches=max_batches,
        )
        deleted, delete_has_more = self._delete_old_finished_occurrences(
            team_id,
            before_iso=before_iso,
            batch_size=batch_size,
            max_batches=max_batches,
        )
        self._prune_deleted_schedule_records(
            team_id, attempts_before_iso=before_utc.isoformat()
        )
        has_more = backfill_has_more or expire_has_more or delete_has_more
        logger.info(
            "Pruned schedule occurrence receipts. event=schedule_occurrences_pruned "
            "team_id=%s deleted=%d expired=%d backfilled=%d has_more=%s retention_cutoff=%s",
            team_id,
            deleted,
            expired,
            backfilled,
            has_more,
            before_iso,
        )
        return ScheduleOccurrencePruneResult(
            backfilled=backfilled,
            expired=expired,
            deleted=deleted,
            has_more=has_more,
        )

    def _resolve_now(self, now: datetime | None) -> datetime:
        if now is not None:
            return _as_utc(now)
        with self._connect() as conn:
            return _as_utc(database_now(conn))

    def _expire_unfinished_occurrences(
        self,
        team_id: str,
        *,
        effective_now: datetime,
        batch_size: int,
        max_batches: int,
    ) -> tuple[int, bool]:
        expiry_cutoff = effective_now - DEFAULT_CONTEXT_LIFETIME
        expiry_cutoff_iso = canonical_utc_iso(expiry_cutoff)
        now_iso = canonical_utc_iso(effective_now)
        assert expiry_cutoff_iso is not None and now_iso is not None
        total = 0
        for _ in range(max_batches):
            fetched, updated = self._expire_unfinished_batch(
                team_id,
                effective_now=effective_now,
                now_iso=now_iso,
                expiry_cutoff=expiry_cutoff,
                expiry_cutoff_iso=expiry_cutoff_iso,
                batch_size=batch_size,
            )
            total += updated
            if fetched < batch_size:
                return total, False
        p = self.dialect.bind
        with self._connect() as conn:
            remaining = conn.execute(
                f"SELECT 1 FROM schedule_occurrences "
                f"WHERE team_id={p} AND finished_at IS NULL AND admitted_at < {p} LIMIT 1",
                (team_id, expiry_cutoff_iso),
            ).fetchone()
        return total, remaining is not None

    def _expire_unfinished_batch(
        self,
        team_id: str,
        *,
        effective_now: datetime,
        now_iso: str,
        expiry_cutoff: datetime,
        expiry_cutoff_iso: str,
        batch_size: int,
    ) -> tuple[int, int]:
        p = self.dialect.bind
        lock_suffix = " FOR UPDATE SKIP LOCKED" if self.dialect == POSTGRES else ""
        updated = 0
        with self._connect() as conn:
            conn.begin_write()
            rows = conn.execute(
                f"SELECT occurrence_id, payload_json FROM schedule_occurrences "
                f"WHERE team_id={p} AND finished_at IS NULL AND admitted_at < {p} "
                f"ORDER BY admitted_at ASC LIMIT {p}{lock_suffix}",
                (team_id, expiry_cutoff_iso, batch_size),
            ).fetchall()
            for row in rows:
                updated += self._expire_one_occurrence(
                    conn,
                    occurrence_id=str(row[0]),
                    payload_json=str(row[1]),
                    effective_now=effective_now,
                    now_iso=now_iso,
                    expiry_cutoff=expiry_cutoff,
                )
            conn.commit()
        return len(rows), updated

    def _expire_one_occurrence(
        self,
        conn: Any,
        *,
        occurrence_id: str,
        payload_json: str,
        effective_now: datetime,
        now_iso: str,
        expiry_cutoff: datetime,
    ) -> int:
        p = self.dialect.bind
        try:
            record = ScheduleOccurrenceV1.model_validate_json(payload_json)
            admitted = _as_utc(record.admitted_at_utc or record.created_at_utc)
            if record.finished_at_utc is not None or admitted >= expiry_cutoff:
                state, due_at, admitted_at, finished_at = occurrence_index_columns(record)
                logger.warning(
                    "Reconciled out-of-sync indexed columns on an occurrence receipt "
                    "during expiry scan. event=schedule_occurrence_index_reconciled "
                    "occurrence_id=%s state=%s finished=%s",
                    occurrence_id,
                    state,
                    finished_at is not None,
                )
                conn.execute(
                    f"UPDATE schedule_occurrences "
                    f"SET state={p},due_at={p},admitted_at={p},finished_at={p} "
                    f"WHERE occurrence_id={p} AND finished_at IS NULL",
                    (state, due_at, admitted_at, finished_at, occurrence_id),
                )
                return 0
            expired_record = record.model_copy(
                update={
                    "state": EXPIRED_OCCURRENCE_STATE,
                    "finished_at_utc": effective_now,
                    "outcome": EXPIRED_OCCURRENCE_STATE,
                    "reason": EXPIRED_OCCURRENCE_REASON,
                }
            )
            state, due_at, admitted_at, finished_at = occurrence_index_columns(
                expired_record
            )
        except (ValidationError, ValueError):
            logger.warning(
                "A stuck run receipt cannot be read while expiring it; closing its "
                "indexed columns as expired. event=schedule_receipt_unreadable "
                "occurrence_id=%s",
                occurrence_id,
            )
            cursor = conn.execute(
                f"UPDATE schedule_occurrences SET state={p},finished_at={p} "
                f"WHERE occurrence_id={p} AND finished_at IS NULL",
                (EXPIRED_OCCURRENCE_STATE, now_iso, occurrence_id),
            )
            return int(cursor.rowcount == 1)
        cursor = conn.execute(
            f"UPDATE schedule_occurrences "
            f"SET state={p},due_at={p},admitted_at={p},finished_at={p},payload_json={p} "
            f"WHERE occurrence_id={p} AND finished_at IS NULL",
            (
                state,
                due_at,
                admitted_at,
                finished_at,
                expired_record.model_dump_json(),
                occurrence_id,
            ),
        )
        return int(cursor.rowcount == 1)

    def _delete_old_finished_occurrences(
        self,
        team_id: str,
        *,
        before_iso: str,
        batch_size: int,
        max_batches: int,
    ) -> tuple[int, bool]:
        total_deleted = 0
        cursor_pos: tuple[str, str] | None = None
        for _ in range(max_batches):
            fetched, deleted, cursor_pos = self._delete_finished_batch(
                team_id,
                before_iso=before_iso,
                batch_size=batch_size,
                cursor_pos=cursor_pos,
            )
            total_deleted += deleted
            if fetched < batch_size:
                return total_deleted, False
        assert cursor_pos is not None
        p = self.dialect.bind
        with self._connect() as conn:
            remaining = conn.execute(
                f"SELECT 1 FROM schedule_occurrences "
                f"WHERE team_id={p} AND finished_at IS NOT NULL AND finished_at < {p} "
                f"AND (finished_at, occurrence_id) > ({p}, {p}) LIMIT 1",
                (team_id, before_iso, cursor_pos[0], cursor_pos[1]),
            ).fetchone()
        return total_deleted, remaining is not None

    def _delete_finished_batch(
        self,
        team_id: str,
        *,
        before_iso: str,
        batch_size: int,
        cursor_pos: tuple[str, str] | None,
    ) -> tuple[int, int, tuple[str, str] | None]:
        p = self.dialect.bind
        deleted = 0
        with self._connect() as conn:
            conn.begin_write()
            if cursor_pos is None:
                rows = conn.execute(
                    f"SELECT occurrence_id, finished_at, schedule_id "
                    f"FROM schedule_occurrences "
                    f"WHERE team_id={p} AND finished_at IS NOT NULL AND finished_at < {p} "
                    f"ORDER BY finished_at ASC, occurrence_id ASC LIMIT {p}",
                    (team_id, before_iso, batch_size),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"SELECT occurrence_id, finished_at, schedule_id "
                    f"FROM schedule_occurrences "
                    f"WHERE team_id={p} AND finished_at IS NOT NULL AND finished_at < {p} "
                    f"AND (finished_at, occurrence_id) > ({p}, {p}) "
                    f"ORDER BY finished_at ASC, occurrence_id ASC LIMIT {p}",
                    (team_id, before_iso, cursor_pos[0], cursor_pos[1], batch_size),
                ).fetchall()
            if not rows:
                conn.commit()
                return 0, 0, cursor_pos
            next_cursor = (str(rows[-1][1]), str(rows[-1][0]))
            protected = self._protected_occurrence_ids(
                conn, team_id=team_id, batch_rows=rows
            )
            deletable = [str(row[0]) for row in rows if str(row[0]) not in protected]
            for start in range(0, len(deletable), _SQL_IN_CHUNK_SIZE):
                chunk = deletable[start : start + _SQL_IN_CHUNK_SIZE]
                placeholders = ",".join([p] * len(chunk))
                conn.execute(
                    f"DELETE FROM schedule_worker_attempts "
                    f"WHERE team_id={p} AND occurrence_id IN ({placeholders})",
                    (team_id, *chunk),
                )
                cursor = conn.execute(
                    f"DELETE FROM schedule_occurrences "
                    f"WHERE occurrence_id IN ({placeholders}) AND finished_at IS NOT NULL",
                    tuple(chunk),
                )
                deleted += int(cursor.rowcount)
            conn.commit()
        return len(rows), deleted, next_cursor

    def _protected_occurrence_ids(
        self,
        conn: Any,
        *,
        team_id: str,
        batch_rows: list[Any],
    ) -> set[str]:
        """IDs in ``batch_rows`` that Keep-Rules (ii) and (iii) require keeping."""
        p = self.dialect.bind
        schedule_ids = sorted({str(row[2]) for row in batch_rows})
        live_schedules: list[tuple[str, str | None]] = []
        for start in range(0, len(schedule_ids), _SQL_IN_CHUNK_SIZE):
            chunk = schedule_ids[start : start + _SQL_IN_CHUNK_SIZE]
            placeholders = ",".join([p] * len(chunk))
            live_rows = conn.execute(
                f"SELECT schedule_id, next_fire_at FROM scheduled_messages "
                f"WHERE schedule_id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            live_schedules.extend((str(r[0]), r[1]) for r in live_rows)
        protected: set[str] = set()
        for schedule_id, next_fire_at in live_schedules:
            self._protect_live_schedule(
                conn,
                team_id=team_id,
                schedule_id=schedule_id,
                next_fire_at=next_fire_at,
                batch_rows=batch_rows,
                protected=protected,
            )
        return protected

    def _protect_live_schedule(
        self,
        conn: Any,
        *,
        team_id: str,
        schedule_id: str,
        next_fire_at: str | None,
        batch_rows: list[Any],
        protected: set[str],
    ) -> None:
        p = self.dialect.bind
        # Keep-Rule (ii): protect the replay receipt for the schedule's current next_fire_at.
        if next_fire_at:
            try:
                protected.add(occurrence_identity(schedule_id, next_fire_at))
                due_iso = canonical_utc_iso(next_fire_at)
            except ValueError:
                logger.warning(
                    "Live schedule has an invalid next_fire_at timestamp; keeping all "
                    "candidate receipts for that schedule in this prune batch. "
                    "event=schedule_occurrence_prune_invalid_next_fire_at "
                    "team_id=%s schedule_id=%s next_fire_at=%r",
                    team_id,
                    schedule_id,
                    next_fire_at,
                )
                protected.update(
                    str(row[0]) for row in batch_rows if str(row[2]) == schedule_id
                )
                return
            for match in conn.execute(
                f"SELECT occurrence_id FROM schedule_occurrences "
                f"WHERE team_id={p} AND schedule_id={p} AND due_at={p}",
                (team_id, schedule_id, due_iso),
            ).fetchall():
                protected.add(str(match[0]))
        # Keep-Rule (iii): protect both the newest closed receipt (for inspection)
        # and the newest state='finished' receipt (for interruption-streak reset).
        newest_closed = conn.execute(
            f"SELECT occurrence_id FROM schedule_occurrences "
            f"WHERE team_id={p} AND schedule_id={p} "
            f"AND admitted_at IS NOT NULL AND finished_at IS NOT NULL "
            f"ORDER BY admitted_at DESC LIMIT 1",
            (team_id, schedule_id),
        ).fetchone()
        if newest_closed is not None:
            protected.add(str(newest_closed[0]))
        newest_finished = conn.execute(
            f"SELECT occurrence_id FROM schedule_occurrences "
            f"WHERE team_id={p} AND schedule_id={p} "
            f"AND due_at IS NOT NULL AND state='finished' AND finished_at IS NOT NULL "
            f"ORDER BY due_at DESC LIMIT 1",
            (team_id, schedule_id),
        ).fetchone()
        if newest_finished is not None:
            protected.add(str(newest_finished[0]))

    def _prune_deleted_schedule_records(
        self, team_id: str, *, attempts_before_iso: str
    ) -> None:
        """Keep existing deleted-schedule cleanup without scanning schedule_occurrences."""
        p = self.dialect.bind
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"DELETE FROM schedule_worker_attempts "
                f"WHERE team_id={p} AND next_attempt_at < {p} "
                f"AND ("
                f"  NOT EXISTS (SELECT 1 FROM scheduled_messages s WHERE s.schedule_id = schedule_worker_attempts.schedule_id) "
                f"  OR EXISTS (SELECT 1 FROM schedule_occurrences o WHERE o.occurrence_id = schedule_worker_attempts.occurrence_id AND o.team_id={p})"
                f")",
                (team_id, attempts_before_iso, team_id),
            )
            conn.execute(
                f"DELETE FROM schedule_worker_bindings "
                f"WHERE team_id={p} "
                f"AND NOT EXISTS (SELECT 1 FROM scheduled_messages s WHERE s.schedule_id = schedule_worker_bindings.schedule_id) "
                f"AND NOT EXISTS (SELECT 1 FROM schedule_occurrences o WHERE o.schedule_id = schedule_worker_bindings.schedule_id)",
                (team_id,),
            )
            conn.execute(
                f"DELETE FROM schedule_worker_definition_records "
                f"WHERE team_id={p} "
                f"AND NOT EXISTS (SELECT 1 FROM schedule_worker_bindings b WHERE b.schedule_id = schedule_worker_definition_records.schedule_id)",
                (team_id,),
            )
            prune_orphaned_execution_records_in_tx(conn, self.dialect, team_id)
            conn.commit()


def _require_record_for(
    binding: ScheduleWorkerBindingV1, record: WorkerDefinitionRecordV1 | None
) -> None:
    if record is not None and (
        record.schedule_id,
        record.team_id,
        record.policy_revision,
    ) != (binding.schedule_id, binding.team_id, binding.revision):
        raise ScheduleWorkerConflict("definition_record_does_not_match_policy")


def _require_execution_record_for(
    binding: ScheduleWorkerBindingV1, record: ScheduleExecutionRecordV1 | None
) -> None:
    if record is not None and (
        record.schedule_id,
        record.team_id,
        record.policy_revision,
        record.execution_digest,
    ) != (
        binding.schedule_id,
        binding.team_id,
        binding.revision,
        binding.execution_digest,
    ):
        raise ScheduleWorkerConflict("execution_record_does_not_match_policy")


def _is_later_own_run(payload_json: str, cutoff: datetime) -> bool:
    record = ScheduleOccurrenceV1.model_validate_json(payload_json)
    return (
        record.coalesced_into_task_id is None
        and record.state in {"admitted", "finished"}
        and _occurrence_time(record.due_at) > cutoff
    )
