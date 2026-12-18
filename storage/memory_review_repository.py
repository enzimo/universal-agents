"""Backend-neutral repository for pinned-memory review jobs."""

from __future__ import annotations

from storage.sql_dialect import SQLITE, POSTGRES, SqlDialect

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence

from id_generation import new_id

from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from .config import StorageSettings
from .postgres_connection import (
    MEMORY_REVIEW_WRITE_LOCK_KEY,
    PostgresConnection,
    connect_postgres,
    ensure_storage_parent_dir,
    validate_postgres_connection,
)
from .runtime import describe_storage_capabilities, require_repository_backend
from .schema_setup import begin_schema_setup
from .sqlite_connection import connect_sqlite
from .table_columns import ensure_column


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_utc_iso(value: Optional[str]) -> Optional[datetime]:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


REVIEW_JOB_PICKUP_CAP_ERROR = "exceeded_max_pickup_attempts"
REVIEW_JOB_SUPERSEDED_STALE_QUEUED = "superseded_stale_queued"
REVIEW_JOB_SUPERSEDED_EXPIRED_CLAIM = "superseded_expired_claim"
STALE_QUEUED_PICKUP_WARNING_STREAK = 3
STALE_QUEUED_STREAK_PAYLOAD_KEY = "stale_queued_replacement_streak"


@dataclass(frozen=True)
class MemoryReviewJobRow:
    review_job_id: str
    owner_team_id: str
    owner_named_agent_type: str
    task_id: str
    conversation_id: str
    turn_index: int
    agent_subject_id: Optional[str]
    user_subject_id: Optional[str]
    team_subject_id: Optional[str]
    source_payload_json: str
    status: str
    claim_owner_agent_id: Optional[str]
    claim_expires_at: Optional[str]
    error_text: Optional[str]
    created_at: str
    updated_at: str
    pickup_count: int = 0

    @property
    def source_payload(self) -> dict[str, Any]:
        return json.loads(self.source_payload_json or "{}")


class MemoryReviewRepository(Protocol):
    def enqueue_review_job(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        task_id: str,
        conversation_id: str,
        turn_index: int,
        source_payload: dict[str, Any],
    ) -> MemoryReviewJobRow: ...

    def enqueue_review_job_if_no_pending(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        task_id: str,
        conversation_id: str,
        turn_index: int,
        source_payload: dict[str, Any],
        stale_queued_before_utc: Optional[str] = None,
        now_utc: Optional[str] = None,
        superseded_out: Optional[list[tuple[MemoryReviewJobRow, str]]] = None,
    ) -> Optional[MemoryReviewJobRow]: ...

    def record_review_job_pickup(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        max_pickups: int,
        now_utc: Optional[str] = None,
    ) -> tuple[str, Optional[MemoryReviewJobRow]]: ...

    def fail_stale_review_job(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        stale_queued_before_utc: Optional[str] = None,
        now_utc: Optional[str] = None,
    ) -> tuple[Optional[MemoryReviewJobRow], Optional[str]]: ...

    def get_review_job(self, review_job_id: str) -> Optional[MemoryReviewJobRow]: ...

    def list_review_jobs(
        self,
        *,
        limit: int = 100,
        owner_team_id: str | None = None,
        owner_named_agent_type: str | None = None,
        conversation_id: str | None = None,
        pending_only: bool = False,
        offset: int = 0,
    ) -> list[MemoryReviewJobRow]: ...

    def claim_review_jobs_for_role(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        claimer_agent_id: str,
        limit: int = 10,
        claim_ttl_seconds: int = 300,
    ) -> list[MemoryReviewJobRow]: ...

    def claim_review_job(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        claimer_agent_id: str,
        claim_ttl_seconds: int = 300,
    ) -> Optional[MemoryReviewJobRow]: ...

    def mark_review_job_completed(self, review_job_id: str, *, claimer_agent_id: str) -> None: ...

    def mark_review_job_failed(self, review_job_id: str, *, claimer_agent_id: str, error_text: str) -> None: ...

    def mark_review_job_skipped(
        self,
        review_job_id: str,
        *,
        claimer_agent_id: str,
        error_text: Optional[str] = None,
    ) -> None: ...


class _RelationalMemoryReviewRepository:
    """Shared record operations for durable pinned-memory review jobs."""

    _dialect: SqlDialect


    def _init_schema(self) -> None:
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_review_jobs (
                    review_job_id TEXT PRIMARY KEY,
                    owner_team_id TEXT NOT NULL,
                    owner_named_agent_type TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL,
                    turn_index INTEGER NOT NULL,
                    agent_subject_id TEXT,
                    user_subject_id TEXT,
                    team_subject_id TEXT,
                    source_payload_json TEXT NOT NULL DEFAULT '{}',
                    status TEXT NOT NULL,
                    claim_owner_agent_id TEXT,
                    claim_expires_at TEXT,
                    error_text TEXT,
                    pickup_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            ensure_column(conn, "memory_review_jobs", "owner_team_id", "TEXT", logger=self._logger)
            ensure_column(conn, "memory_review_jobs", "team_subject_id", "TEXT", logger=self._logger)
            ensure_column(
                conn,
                "memory_review_jobs",
                "pickup_count",
                "INTEGER NOT NULL DEFAULT 0",
                logger=self._logger,
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_review_jobs_role_status
                ON memory_review_jobs(owner_team_id, owner_named_agent_type, status, created_at)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_memory_review_jobs_role_conversation_status
                ON memory_review_jobs(owner_team_id, owner_named_agent_type, conversation_id, status, created_at)
                """
            )
            conn.commit()

    def _insert_review_job(
        self,
        conn: Any,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        task_id: str,
        conversation_id: str,
        turn_index: int,
        source_payload: dict[str, Any],
        created_at_utc: Optional[str] = None,
    ) -> str:
        now = created_at_utc or utc_now_iso()
        review_job_id = new_id("memory_review")
        b = self._dialect.bind
        conn.execute(
            f"""
            INSERT INTO memory_review_jobs (
                review_job_id, owner_team_id, owner_named_agent_type, task_id,
                conversation_id, turn_index, agent_subject_id, user_subject_id,
                team_subject_id, source_payload_json, status,
                claim_owner_agent_id, claim_expires_at, error_text, pickup_count,
                created_at, updated_at
            ) VALUES ({b}, {b}, {b}, {b}, {b}, {b}, NULL, NULL, NULL, {b}, 'queued', NULL, NULL, NULL, 0, {b}, {b})
            """,
            (
                review_job_id,
                owner_team_id,
                owner_named_agent_type,
                task_id,
                conversation_id,
                turn_index,
                json.dumps(source_payload or {}, sort_keys=True),
                now,
                now,
            ),
        )
        return review_job_id

    def enqueue_review_job(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        task_id: str,
        conversation_id: str,
        turn_index: int,
        source_payload: dict[str, Any],
    ) -> MemoryReviewJobRow:
        with self._connect() as conn:
            review_job_id = self._insert_review_job(
                conn,
                owner_team_id=owner_team_id,
                owner_named_agent_type=owner_named_agent_type,
                task_id=task_id,
                conversation_id=conversation_id,
                turn_index=turn_index,
                source_payload=source_payload,
            )
            conn.commit()
        row = self.get_review_job(review_job_id)
        if row is None:
            raise RuntimeError(f"Review job {review_job_id} was not readable after insert.")
        return row

    def enqueue_review_job_if_no_pending(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        task_id: str,
        conversation_id: str,
        turn_index: int,
        source_payload: dict[str, Any],
        stale_queued_before_utc: Optional[str] = None,
        now_utc: Optional[str] = None,
        superseded_out: Optional[list[tuple[MemoryReviewJobRow, str]]] = None,
    ) -> Optional[MemoryReviewJobRow]:
        """Insert a queued job when no active pending job exists for the same role and conversation_id.

        Runs under ``conn.begin_write()`` (``BEGIN IMMEDIATE`` on SQLite,
        ``MEMORY_REVIEW_WRITE_LOCK_KEY`` advisory lock on PostgreSQL) so two
        concurrent callers cannot both observe no pending job and both insert.
        When ``stale_queued_before_utc`` or ``now_utc`` is provided, existing
        pending rows that are stale-queued (``created_at <= stale_queued_before_utc``)
        or have an expired claim (``claim_expires_at <= now_utc``) are atomically
        transitioned to ``failed`` inside the same write transaction before
        inserting the replacement job.
        """
        b = self._dialect.bind
        now_iso = now_utc or utc_now_iso()
        now_dt = _parse_utc_iso(now_iso) or datetime.now(timezone.utc)
        stale_before_dt = _parse_utc_iso(stale_queued_before_utc) if stale_queued_before_utc else None
        superseded: list[tuple[MemoryReviewJobRow, str]] = []
        with self._connect() as conn:
            conn.begin_write()
            existing_rows = conn.execute(
                f"""
                SELECT review_job_id, owner_team_id, owner_named_agent_type, task_id,
                       conversation_id, turn_index, agent_subject_id, user_subject_id,
                       team_subject_id, source_payload_json, status,
                       claim_owner_agent_id, claim_expires_at, error_text, pickup_count,
                       created_at, updated_at
                FROM memory_review_jobs
                WHERE owner_team_id = {b}
                  AND owner_named_agent_type = {b}
                  AND conversation_id = {b}
                  AND status IN ('queued', 'claimed')
                ORDER BY created_at ASC, review_job_id ASC
                """,
                (owner_team_id, owner_named_agent_type, conversation_id),
            ).fetchall()
            for existing in existing_rows:
                row_obj = self._row_to_review_job(existing)
                if row_obj is None:
                    continue
                reason = self._stale_pending_reason(row_obj, now_dt=now_dt, stale_before_dt=stale_before_dt)
                if reason is None:
                    conn.commit()
                    return None
                superseded.append((row_obj, reason))
            for stale_row, reason in superseded:
                conn.execute(
                    f"""
                    UPDATE memory_review_jobs
                    SET status = 'failed',
                        claim_expires_at = NULL,
                        error_text = {b},
                        updated_at = {b}
                    WHERE review_job_id = {b}
                    """,
                    (reason, now_iso, stale_row.review_job_id),
                )
            stale_queued_rows = [
                stale_row for stale_row, reason in superseded if reason == REVIEW_JOB_SUPERSEDED_STALE_QUEUED
            ]
            stale_streak = (
                max(
                    (
                        int((stale_row.source_payload or {}).get(STALE_QUEUED_STREAK_PAYLOAD_KEY) or 0)
                        for stale_row in stale_queued_rows
                    ),
                    default=0,
                )
                + 1
                if stale_queued_rows
                else 0
            )
            payload_to_store = dict(source_payload or {})
            if stale_streak > 0:
                payload_to_store[STALE_QUEUED_STREAK_PAYLOAD_KEY] = stale_streak
            review_job_id = self._insert_review_job(
                conn,
                owner_team_id=owner_team_id,
                owner_named_agent_type=owner_named_agent_type,
                task_id=task_id,
                conversation_id=conversation_id,
                turn_index=turn_index,
                source_payload=payload_to_store,
                created_at_utc=now_iso,
            )
            conn.commit()
        for stale_row, reason in superseded:
            self._logger.warning(
                "Superseded stale pending memory review job before enqueuing replacement. "
                "event=memory_review_job_superseded review_job_id=%s replacement_job_id=%s "
                "conversation_id=%s reason=%s prior_status=%s pickup_count=%s",
                stale_row.review_job_id,
                review_job_id,
                conversation_id,
                reason,
                stale_row.status,
                stale_row.pickup_count,
            )
        if stale_streak >= STALE_QUEUED_PICKUP_WARNING_STREAK:
            self._logger.warning(
                "Memory review queue has been replaced repeatedly without pickup. "
                "event=memory_review_pickup_stalled conversation_id=%s bank=%s person_id=%s "
                "replacement_job_id=%s consecutive_unpicked_replacements=%s",
                conversation_id,
                payload_to_store.get("bank") or "-",
                payload_to_store.get("canonical_user_id") or "-",
                review_job_id,
                stale_streak,
            )
        if superseded_out is not None and superseded:
            superseded_out.extend(superseded)
        row = self.get_review_job(review_job_id)
        if row is None:
            raise RuntimeError(f"Review job {review_job_id} was not readable after insert.")
        return row

    @staticmethod
    def _stale_pending_reason(
        row: MemoryReviewJobRow,
        *,
        now_dt: datetime,
        stale_before_dt: Optional[datetime],
        allow_expired_claim: bool = False,
    ) -> Optional[str]:
        if row.status == "queued" and stale_before_dt is not None:
            created_dt = _parse_utc_iso(row.created_at)
            if created_dt is not None and created_dt <= stale_before_dt:
                return REVIEW_JOB_SUPERSEDED_STALE_QUEUED
            return None
        if row.status == "claimed" and (allow_expired_claim or stale_before_dt is not None):
            expires_dt = _parse_utc_iso(row.claim_expires_at)
            if expires_dt is not None and expires_dt <= now_dt:
                return REVIEW_JOB_SUPERSEDED_EXPIRED_CLAIM
            return None
        return None

    def fail_stale_review_job(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        stale_queued_before_utc: Optional[str] = None,
        now_utc: Optional[str] = None,
    ) -> tuple[Optional[MemoryReviewJobRow], Optional[str]]:
        """Atomically fail one stale-queued or expired-claimed pending job.

        Re-checks status and expiry under ``conn.begin_write()`` so a job that
        completed or still has an active claim is never overwritten.
        """
        b = self._dialect.bind
        now_iso = now_utc or utc_now_iso()
        now_dt = _parse_utc_iso(now_iso) or datetime.now(timezone.utc)
        stale_before_dt = _parse_utc_iso(stale_queued_before_utc) if stale_queued_before_utc else None
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"""
                SELECT review_job_id, owner_team_id, owner_named_agent_type, task_id,
                       conversation_id, turn_index, agent_subject_id, user_subject_id,
                       team_subject_id, source_payload_json, status,
                       claim_owner_agent_id, claim_expires_at, error_text, pickup_count,
                       created_at, updated_at
                FROM memory_review_jobs
                WHERE review_job_id = {b}
                  AND owner_team_id = {b}
                  AND owner_named_agent_type = {b}
                  AND status IN ('queued', 'claimed')
                """,
                (review_job_id, owner_team_id, owner_named_agent_type),
            ).fetchone()
            row_obj = self._row_to_review_job(row)
            if row_obj is None:
                conn.commit()
                return (None, None)
            reason = self._stale_pending_reason(
                row_obj,
                now_dt=now_dt,
                stale_before_dt=stale_before_dt,
                allow_expired_claim=True,
            )
            if reason is None:
                conn.commit()
                return (None, None)
            conn.execute(
                f"""
                UPDATE memory_review_jobs
                SET status = 'failed',
                    claim_expires_at = NULL,
                    error_text = {b},
                    updated_at = {b}
                WHERE review_job_id = {b}
                """,
                (reason, now_iso, review_job_id),
            )
            conn.commit()
        return (self.get_review_job(review_job_id), reason)

    def record_review_job_pickup(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        max_pickups: int,
        now_utc: Optional[str] = None,
    ) -> tuple[str, Optional[MemoryReviewJobRow]]:
        """Record one scheduled pickup of a queued or expired-claimed review job, or fail it at ``max_pickups``.

        Actively claimed jobs (``claim_expires_at`` still in the future or
        unparseable) are preserved without incrementing ``pickup_count`` and
        return ``("claimed_active", row)``. Expired claimed jobs count toward
        ``max_pickups`` and transition to ``failed`` once the cap is reached.
        Atomically serializes under ``conn.begin_write()`` so concurrent scheduled
        runs cannot bypass the pickup cap or double-fail the same job.
        """
        b = self._dialect.bind
        now_iso = now_utc or utc_now_iso()
        now_dt = _parse_utc_iso(now_iso) or datetime.now(timezone.utc)
        limit = max(1, int(max_pickups))
        outcome = "unchanged"
        with self._connect() as conn:
            conn.begin_write()
            row = conn.execute(
                f"""
                SELECT status, pickup_count, claim_expires_at
                FROM memory_review_jobs
                WHERE review_job_id = {b}
                  AND owner_team_id = {b}
                  AND owner_named_agent_type = {b}
                """,
                (review_job_id, owner_team_id, owner_named_agent_type),
            ).fetchone()
            if row is None:
                conn.commit()
                return ("unchanged", self.get_review_job(review_job_id))
            status = str(row["status"])
            if status == "claimed":
                expires_dt = _parse_utc_iso(row["claim_expires_at"])
                if expires_dt is None or expires_dt > now_dt:
                    conn.commit()
                    return ("claimed_active", self.get_review_job(review_job_id))
            elif status != "queued":
                conn.commit()
                return ("unchanged", self.get_review_job(review_job_id))
            current_pickups = int(row["pickup_count"] or 0)
            if current_pickups >= limit:
                conn.execute(
                    f"""
                    UPDATE memory_review_jobs
                    SET status = 'failed',
                        claim_expires_at = NULL,
                        error_text = {b},
                        updated_at = {b}
                    WHERE review_job_id = {b}
                    """,
                    (REVIEW_JOB_PICKUP_CAP_ERROR, now_iso, review_job_id),
                )
                outcome = "failed_at_cap"
            else:
                conn.execute(
                    f"""
                    UPDATE memory_review_jobs
                    SET pickup_count = {b},
                        updated_at = {b}
                    WHERE review_job_id = {b}
                    """,
                    (current_pickups + 1, now_iso, review_job_id),
                )
                outcome = "picked"
            conn.commit()
        return (outcome, self.get_review_job(review_job_id))

    def get_review_job(self, review_job_id: str) -> Optional[MemoryReviewJobRow]:
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT review_job_id, owner_team_id, owner_named_agent_type, task_id,
                       conversation_id, turn_index, agent_subject_id, user_subject_id,
                       team_subject_id, source_payload_json, status,
                       claim_owner_agent_id, claim_expires_at, error_text, pickup_count,
                       created_at, updated_at
                FROM memory_review_jobs
                WHERE review_job_id = {self._dialect.bind}
                """,
                (review_job_id,),
            ).fetchone()
        return self._row_to_review_job(row)

    def list_review_jobs(
        self,
        *,
        limit: int = 100,
        owner_team_id: str | None = None,
        owner_named_agent_type: str | None = None,
        conversation_id: str | None = None,
        pending_only: bool = False,
        offset: int = 0,
    ) -> list[MemoryReviewJobRow]:
        conditions = []
        params: list[Any] = []
        for column, value in (
            ("owner_team_id", owner_team_id),
            ("owner_named_agent_type", owner_named_agent_type),
            ("conversation_id", conversation_id),
        ):
            if value is not None:
                conditions.append(f"{column} = {self._dialect.bind}")
                params.append(value)
        if pending_only:
            conditions.append("status IN ('queued', 'claimed')")
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT review_job_id, owner_team_id, owner_named_agent_type, task_id,
                       conversation_id, turn_index, agent_subject_id, user_subject_id,
                       team_subject_id, source_payload_json, status,
                       claim_owner_agent_id, claim_expires_at, error_text, pickup_count,
                       created_at, updated_at
                FROM memory_review_jobs
                {where}
                ORDER BY created_at ASC, review_job_id ASC
                LIMIT {self._dialect.bind} OFFSET {self._dialect.bind}
                """,
                (*params, limit, offset),
            ).fetchall()
        return [row for row in (self._row_to_review_job(item) for item in rows) if row is not None]


    def mark_review_job_completed(self, review_job_id: str, *, claimer_agent_id: str) -> None:
        self._transition_claimed_review_job(
            review_job_id,
            claimer_agent_id=claimer_agent_id,
            new_status="completed",
            error_text=None,
        )

    def mark_review_job_failed(self, review_job_id: str, *, claimer_agent_id: str, error_text: str) -> None:
        self._transition_claimed_review_job(
            review_job_id,
            claimer_agent_id=claimer_agent_id,
            new_status="failed",
            error_text=error_text,
        )

    def mark_review_job_skipped(
        self,
        review_job_id: str,
        *,
        claimer_agent_id: str,
        error_text: Optional[str] = None,
    ) -> None:
        self._transition_claimed_review_job(
            review_job_id,
            claimer_agent_id=claimer_agent_id,
            new_status="skipped",
            error_text=error_text,
        )

    def _transition_claimed_review_job(
        self,
        review_job_id: str,
        *,
        claimer_agent_id: str,
        new_status: str,
        error_text: Optional[str],
    ) -> None:
        now = utc_now_iso()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT claim_owner_agent_id, status
                FROM memory_review_jobs
                WHERE review_job_id = {self._dialect.bind}
                """,
                (review_job_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown review job: {review_job_id}")
            if row["status"] != "claimed" or row["claim_owner_agent_id"] != claimer_agent_id:
                raise ValueError(f"Review job {review_job_id} is not claimed by {claimer_agent_id}")
            conn.execute(
                f"""
                UPDATE memory_review_jobs
                SET status = {self._dialect.bind}, claim_expires_at = NULL, error_text = {self._dialect.bind}, updated_at = {self._dialect.bind}
                WHERE review_job_id = {self._dialect.bind}
                """,
                (new_status, error_text, now, review_job_id),
            )
            conn.commit()

    @staticmethod
    def _row_to_review_job(row: sqlite3.Row | None) -> Optional[MemoryReviewJobRow]:
        if row is None:
            return None
        return MemoryReviewJobRow(
            review_job_id=row["review_job_id"],
            owner_team_id=row["owner_team_id"],
            owner_named_agent_type=row["owner_named_agent_type"],
            task_id=row["task_id"],
            conversation_id=row["conversation_id"],
            turn_index=int(row["turn_index"]),
            agent_subject_id=row["agent_subject_id"],
            user_subject_id=row["user_subject_id"],
            team_subject_id=row["team_subject_id"],
            source_payload_json=row["source_payload_json"],
            status=row["status"],
            claim_owner_agent_id=row["claim_owner_agent_id"],
            claim_expires_at=row["claim_expires_at"],
            error_text=row["error_text"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            pickup_count=int(row["pickup_count"] or 0),
        )


class SqliteMemoryReviewRepository(_RelationalMemoryReviewRepository):
    """SQLite lifecycle and database-specific operations."""

    _dialect = SQLITE

    def __init__(self, db_path: str, logger: Optional[logging.Logger] = None):
        self._db_path = db_path
        self._logger = logger or logging.getLogger(__name__)
        ensure_storage_parent_dir(self._db_path)
        self._init_schema()


    def _connect(self) -> sqlite3.Connection:
        return connect_sqlite(self._db_path, logger=self._logger, row_factory=sqlite3.Row)


    def claim_review_jobs_for_role(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        claimer_agent_id: str,
        limit: int = 10,
        claim_ttl_seconds: int = 300,
    ) -> list[MemoryReviewJobRow]:
        now = utc_now_iso()
        claim_seconds = datetime.now(timezone.utc).timestamp() + max(1, claim_ttl_seconds)
        claim_expires_at = datetime.fromtimestamp(claim_seconds, tz=timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            rows = conn.execute(
                f"""
                SELECT review_job_id
                FROM memory_review_jobs
                WHERE owner_team_id = {self._dialect.bind}
                  AND owner_named_agent_type = {self._dialect.bind}
                  AND status = 'queued'
                ORDER BY created_at ASC
                LIMIT {self._dialect.bind}
                """,
                (owner_team_id, owner_named_agent_type, limit),
            ).fetchall()
            claimed_ids = [str(row["review_job_id"]) for row in rows]
            for review_job_id in claimed_ids:
                conn.execute(
                    f"""
                    UPDATE memory_review_jobs
                    SET status = 'claimed',
                        claim_owner_agent_id = {self._dialect.bind},
                        claim_expires_at = {self._dialect.bind},
                        error_text = NULL,
                        updated_at = {self._dialect.bind}
                    WHERE review_job_id = {self._dialect.bind}
                    """,
                    (claimer_agent_id, claim_expires_at, now, review_job_id),
                )
            conn.commit()
        return [row for row in (self.get_review_job(job_id) for job_id in claimed_ids) if row is not None]


    def claim_review_job(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        claimer_agent_id: str,
        claim_ttl_seconds: int = 300,
    ) -> Optional[MemoryReviewJobRow]:
        """Claim queued work. Expired ownership requires cleanup review, not replay."""
        now = utc_now_iso()
        claim_seconds = datetime.now(timezone.utc).timestamp() + max(1, claim_ttl_seconds)
        claim_expires_at = datetime.fromtimestamp(claim_seconds, tz=timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                f"""
                SELECT review_job_id
                FROM memory_review_jobs
                WHERE review_job_id = {self._dialect.bind}
                  AND owner_team_id = {self._dialect.bind}
                  AND owner_named_agent_type = {self._dialect.bind}
                  AND status = 'queued'
                """,
                (review_job_id, owner_team_id, owner_named_agent_type),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            conn.execute(
                f"""
                UPDATE memory_review_jobs
                SET status = 'claimed',
                    claim_owner_agent_id = {self._dialect.bind},
                    claim_expires_at = {self._dialect.bind},
                    error_text = NULL,
                    updated_at = {self._dialect.bind}
                WHERE review_job_id = {self._dialect.bind}
                """,
                (claimer_agent_id, claim_expires_at, now, review_job_id),
            )
            conn.commit()
        return self.get_review_job(review_job_id)


class PostgresMemoryReviewRepository(_RelationalMemoryReviewRepository):
    """Postgres implementation for durable pinned-memory review jobs."""

    _dialect = POSTGRES

    def __init__(self, dsn: str, logger: Optional[logging.Logger] = None):
        self._dsn = dsn
        self._db_path = ""
        self._logger = logger or logging.getLogger(__name__)
        validate_postgres_connection(self._dsn)
        self._init_schema()

    def _connect(self) -> PostgresConnection:
        return connect_postgres(self._dsn, write_lock_key=MEMORY_REVIEW_WRITE_LOCK_KEY)

    def claim_review_jobs_for_role(
        self,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        claimer_agent_id: str,
        limit: int = 10,
        claim_ttl_seconds: int = 300,
    ) -> list[MemoryReviewJobRow]:
        now = utc_now_iso()
        claim_seconds = datetime.now(timezone.utc).timestamp() + max(1, claim_ttl_seconds)
        claim_expires_at = datetime.fromtimestamp(claim_seconds, tz=timezone.utc).isoformat()
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT review_job_id
                FROM memory_review_jobs
                WHERE owner_team_id = {self._dialect.bind}
                  AND owner_named_agent_type = {self._dialect.bind}
                  AND status = 'queued'
                ORDER BY created_at ASC
                LIMIT {self._dialect.bind}
                FOR UPDATE SKIP LOCKED
                """,
                (owner_team_id, owner_named_agent_type, limit),
            ).fetchall()
            claimed_ids = [str(row["review_job_id"]) for row in rows]
            for review_job_id in claimed_ids:
                conn.execute(
                    f"""
                    UPDATE memory_review_jobs
                    SET status = 'claimed',
                        claim_owner_agent_id = {self._dialect.bind},
                        claim_expires_at = {self._dialect.bind},
                        error_text = NULL,
                        updated_at = {self._dialect.bind}
                    WHERE review_job_id = {self._dialect.bind}
                    """,
                    (claimer_agent_id, claim_expires_at, now, review_job_id),
                )
            conn.commit()
        return [row for row in (self.get_review_job(job_id) for job_id in claimed_ids) if row is not None]

    def claim_review_job(
        self,
        review_job_id: str,
        *,
        owner_team_id: str,
        owner_named_agent_type: str,
        claimer_agent_id: str,
        claim_ttl_seconds: int = 300,
    ) -> Optional[MemoryReviewJobRow]:
        """Atomically claim one specific job without claiming unrelated role backlog."""
        now = utc_now_iso()
        claim_seconds = datetime.now(timezone.utc).timestamp() + max(1, claim_ttl_seconds)
        claim_expires_at = datetime.fromtimestamp(claim_seconds, tz=timezone.utc).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT review_job_id
                FROM memory_review_jobs
                WHERE review_job_id = {self._dialect.bind}
                  AND owner_team_id = {self._dialect.bind}
                  AND owner_named_agent_type = {self._dialect.bind}
                  AND status = 'queued'
                FOR UPDATE SKIP LOCKED
                """,
                (review_job_id, owner_team_id, owner_named_agent_type),
            ).fetchone()
            if row is None:
                conn.commit()
                return None
            conn.execute(
                f"""
                UPDATE memory_review_jobs
                SET status = 'claimed',
                    claim_owner_agent_id = {self._dialect.bind},
                    claim_expires_at = {self._dialect.bind},
                    error_text = NULL,
                    updated_at = {self._dialect.bind}
                WHERE review_job_id = {self._dialect.bind}
                """,
                (claimer_agent_id, claim_expires_at, now, review_job_id),
            )
            conn.commit()
        return self.get_review_job(review_job_id)


def create_memory_review_repository(
    storage_settings: StorageSettings,
    *,
    logger: Optional[logging.Logger] = None,
) -> MemoryReviewRepository:
    capabilities = describe_storage_capabilities(storage_settings)
    require_repository_backend(
        storage_settings,
        repository_name="MemoryReviewRepository",
        capability_supported=capabilities.supports_runtime_repositories,
    )
    if storage_settings.backend == STORAGE_BACKEND_SQLITE and storage_settings.sqlite_path:
        return SqliteMemoryReviewRepository(storage_settings.sqlite_path, logger=logger)
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES and storage_settings.postgres_dsn:
        return PostgresMemoryReviewRepository(storage_settings.postgres_dsn, logger=logger)
    raise NotImplementedError(
        f"MemoryReviewRepository has no implementation for backend {storage_settings.backend!r}."
    )


def delete_memory_review_jobs_for_conversation_turns_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    conversation_id: str,
    through_turn_index: int,
) -> int:
    """Delete ``memory_review_jobs`` rows for cleaned-up conversation turns inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: ``MemoryReviewRepository`` serializes job creation via
    ``MEMORY_REVIEW_WRITE_LOCK_KEY``; history cleanup runs without that
    advisory lock, and no advisory lock is added here to preserve lock order.
    """

    p = dialect.bind
    cur = conn.execute(
        f"DELETE FROM memory_review_jobs WHERE conversation_id = {p} AND turn_index <= {p}",
        (conversation_id, through_turn_index),
    )
    return max(0, int(cur.rowcount or 0))


def update_memory_review_job_status_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    review_job_id: str,
    status: str,
    error_text: str,
    updated_at: str,
) -> int:
    """Update a ``memory_review_jobs`` row's status during review cleanup inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers (``MemoryReviewCleanupRepository.transaction``) hold
    ``LOCK TABLE memory_review_jobs, memory_review_cleanup_events IN SHARE ROW
    EXCLUSIVE MODE`` rather than ``MEMORY_REVIEW_WRITE_LOCK_KEY``, and no extra
    advisory lock is acquired here.
    """

    p = dialect.bind
    cur = conn.execute(
        f"UPDATE memory_review_jobs SET status={p}, error_text={p}, updated_at={p} "
        f"WHERE review_job_id={p} AND owner_team_id={p}",
        (status, error_text, updated_at, review_job_id, team_id),
    )
    return max(0, int(cur.rowcount or 0))


def delete_memory_review_job_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    review_job_id: str,
) -> int:
    """Delete one purged ``memory_review_jobs`` row inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers (``MemoryReviewCleanupRepository.transaction``) hold
    ``LOCK TABLE memory_review_jobs, memory_review_cleanup_events IN SHARE ROW
    EXCLUSIVE MODE`` rather than ``MEMORY_REVIEW_WRITE_LOCK_KEY``, and no extra
    advisory lock is acquired here.
    """

    p = dialect.bind
    cur = conn.execute(
        f"DELETE FROM memory_review_jobs WHERE owner_team_id={p} AND review_job_id={p}",
        (team_id, review_job_id),
    )
    return max(0, int(cur.rowcount or 0))


def delete_memory_review_jobs_by_ids_in_tx(
    conn: Any,
    dialect: SqlDialect,
    review_job_ids: Sequence[str],
) -> int:
    """Delete ``memory_review_jobs`` rows matching ``review_job_ids`` inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    Note: ``PersonDepartureRepository.delete_memory_review_jobs`` runs without
    ``MEMORY_REVIEW_WRITE_LOCK_KEY``; no extra advisory lock is acquired here.
    """

    p = dialect.bind
    total = 0
    for job_id in review_job_ids:
        cur = conn.execute(f"DELETE FROM memory_review_jobs WHERE review_job_id={p}", (job_id,))
        total += max(0, int(cur.rowcount or 0))
    return total
