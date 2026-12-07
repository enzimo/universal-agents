"""SQLite (synchronous=FULL) and PostgreSQL storage for Phase 4 Step 6 former holders and late work.

Keeps ``storage/team_custody_repository.py`` focused by isolating the SQL schema,
row mappers, transactional operations, and retention pruning for:

- ``team_services_task_former_holders``: durable record of every agent that held a
  confirmed ``custody_token`` on a task before custody moved away (reassignment,
  handback, stop, or adoption of late work). Distinguishes genuine former holders
  from unrelated non-holders so unrelated non-holders remain strictly refused with
  ``delivery.refused(not_holder)`` (A5).
- ``team_services_late_work``: late ``task.result`` submissions from genuine former
  holders, keyed by the primary ``message_id`` (the copy frame's verified
  ``causation_id``, falling back to ``frame.message_id`` per C05). Never auto-adopted;
  explicitly adopted via ``custody.decide(type="adopt_late_work")``.

Canonical PostgreSQL row-lock acquisition order across custody / late-work / steering
transactions (C05, C14):
  1. ``team_services_task_custody`` (``ORDER BY task_id ASC``)
  2. ``team_services_task_former_holders``
  3. ``team_services_late_work``
  4. ``team_services_steering_sessions`` (``ORDER BY person_steering_id ASC``)
  5. ``team_services_steering_targets`` (``ORDER BY task_id ASC``)
  6. ``protocol1_durable_outbox`` / ``protocol1_replay_ledger`` / ``command_outcomes``
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Mapping, Optional

from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SqlDialect

TEAM_FORMER_HOLDERS_TABLE = "team_services_task_former_holders"
TEAM_LATE_WORK_TABLE = "team_services_late_work"

LATE_WORK_STATUS_PENDING = "pending"
LATE_WORK_STATUS_ADOPTED = "adopted"
LATE_WORK_STATUS_REJECTED = "rejected"
LATE_WORK_STATUS_EXPIRED = "expired"

DEFAULT_LATE_WORK_RETENTION_DAYS = 14
DEFAULT_FORMER_HOLDER_RETENTION_DAYS = 30

_FORMER_HOLDER_COLUMNS = (
    "team_id, task_id, holder_agent_id, custody_token, lost_reason, lost_at"
)
_LATE_WORK_COLUMNS = (
    "team_id, task_id, message_id, copy_message_id, former_holder_agent_id, "
    "former_custody_token, outcome_state, body_json, status, received_at, "
    "decided_at, decided_by"
)


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _iso_utc(moment: datetime) -> str:
    return _utc(moment).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _parse_utc(raw: str) -> datetime:
    return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).astimezone(timezone.utc)


def _opt_parse_utc(raw: Any) -> Optional[datetime]:
    return None if raw is None else _parse_utc(str(raw))


@dataclass(frozen=True)
class FormerHolderRecord:
    """One former confirmed custody holder recorded for a task."""

    team_id: str
    task_id: str
    holder_agent_id: str
    custody_token: int
    lost_reason: str
    lost_at: datetime


@dataclass(frozen=True)
class LateWorkRecord:
    """One late ``task.result`` submitted by a former holder, keyed by primary ``message_id``."""

    team_id: str
    task_id: str
    message_id: str
    copy_message_id: Optional[str]
    former_holder_agent_id: str
    former_custody_token: Optional[int]
    outcome_state: str
    body_json: str
    status: str
    received_at: datetime
    decided_at: Optional[datetime] = None
    decided_by: Optional[str] = None

    @property
    def body(self) -> dict[str, Any]:
        loaded = json.loads(self.body_json)
        return dict(loaded) if isinstance(loaded, Mapping) else {}


def _row_to_former_holder(row: Any) -> FormerHolderRecord:
    return FormerHolderRecord(
        team_id=str(row["team_id"]),
        task_id=str(row["task_id"]),
        holder_agent_id=str(row["holder_agent_id"]),
        custody_token=int(row["custody_token"]),
        lost_reason=str(row["lost_reason"]),
        lost_at=_parse_utc(row["lost_at"]),
    )


def _row_to_late_work(row: Any) -> LateWorkRecord:
    return LateWorkRecord(
        team_id=str(row["team_id"]),
        task_id=str(row["task_id"]),
        message_id=str(row["message_id"]),
        copy_message_id=None if row["copy_message_id"] is None else str(row["copy_message_id"]),
        former_holder_agent_id=str(row["former_holder_agent_id"]),
        former_custody_token=(
            None if row["former_custody_token"] is None else int(row["former_custody_token"])
        ),
        outcome_state=str(row["outcome_state"]),
        body_json=str(row["body_json"]),
        status=str(row["status"]),
        received_at=_parse_utc(row["received_at"]),
        decided_at=_opt_parse_utc(row["decided_at"]),
        decided_by=None if row["decided_by"] is None else str(row["decided_by"]),
    )


def ensure_team_late_work_schema(conn: Any, dialect: SqlDialect) -> None:
    """Create ``team_services_task_former_holders`` and ``team_services_late_work`` tables and indexes."""

    _ = dialect
    begin_schema_setup(conn, __name__)
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_FORMER_HOLDERS_TABLE} (
            team_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            holder_agent_id TEXT NOT NULL,
            custody_token INTEGER NOT NULL,
            lost_reason TEXT NOT NULL,
            lost_at TEXT NOT NULL,
            PRIMARY KEY (team_id, task_id, holder_agent_id, custody_token)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_FORMER_HOLDERS_TABLE}_lost_at "
        f"ON {TEAM_FORMER_HOLDERS_TABLE}(team_id, lost_at)"
    )
    conn.execute(
        f"""CREATE TABLE IF NOT EXISTS {TEAM_LATE_WORK_TABLE} (
            team_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            message_id TEXT NOT NULL,
            copy_message_id TEXT,
            former_holder_agent_id TEXT NOT NULL,
            former_custody_token INTEGER,
            outcome_state TEXT NOT NULL,
            body_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT '{LATE_WORK_STATUS_PENDING}',
            received_at TEXT NOT NULL,
            decided_at TEXT,
            decided_by TEXT,
            PRIMARY KEY (team_id, task_id, message_id)
        )"""
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_LATE_WORK_TABLE}_task_status "
        f"ON {TEAM_LATE_WORK_TABLE}(team_id, task_id, status, received_at)"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{TEAM_LATE_WORK_TABLE}_retention "
        f"ON {TEAM_LATE_WORK_TABLE}(team_id, received_at)"
    )


def record_former_holder_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    holder_agent_id: str,
    custody_token: int,
    lost_reason: str,
    lost_at: datetime,
) -> bool:
    """Idempotently record a former confirmed holder of ``task_id`` inside the active transaction."""

    cleaned_holder = str(holder_agent_id or "").strip()
    if not cleaned_holder or int(custody_token) < 1:
        return False
    p = dialect.bind
    cursor = conn.execute(
        f"""INSERT INTO {TEAM_FORMER_HOLDERS_TABLE} (
                team_id, task_id, holder_agent_id, custody_token, lost_reason, lost_at
            ) VALUES ({p}, {p}, {p}, {p}, {p}, {p})
            ON CONFLICT (team_id, task_id, holder_agent_id, custody_token) DO NOTHING""",
        (
            team_id,
            task_id,
            cleaned_holder,
            int(custody_token),
            str(lost_reason or "reassigned").strip() or "reassigned",
            _iso_utc(lost_at),
        ),
    )
    return int(cursor.rowcount or 0) == 1


def former_holder_match_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    agent_id: str,
    outcome_custody_token: Optional[int] = None,
    for_update: bool = False,
) -> Optional[tuple[str, int]]:
    """Return ``(lost_reason, custody_token)`` iff ``agent_id`` previously held confirmed custody, else None."""

    cleaned_agent = str(agent_id or "").strip()
    if not cleaned_agent:
        return None
    p = dialect.bind
    suffix = " FOR UPDATE" if for_update and dialect == POSTGRES else ""
    if outcome_custody_token is not None:
        row = conn.execute(
            f"""SELECT lost_reason, custody_token FROM {TEAM_FORMER_HOLDERS_TABLE}
                WHERE team_id = {p}
                  AND task_id = {p}
                  AND holder_agent_id = {p}
                  AND custody_token = {p}
                LIMIT 1{suffix}""",
            (team_id, task_id, cleaned_agent, int(outcome_custody_token)),
        ).fetchone()
        return None if row is None else (str(row[0]), int(row[1]))
    row = conn.execute(
        f"""SELECT lost_reason, custody_token FROM {TEAM_FORMER_HOLDERS_TABLE}
            WHERE team_id = {p}
              AND task_id = {p}
              AND holder_agent_id = {p}
            ORDER BY custody_token DESC
            LIMIT 1{suffix}""",
        (team_id, task_id, cleaned_agent),
    ).fetchone()
    return None if row is None else (str(row[0]), int(row[1]))


def former_holder_lost_reason_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    agent_id: str,
    outcome_custody_token: Optional[int] = None,
    for_update: bool = False,
) -> Optional[str]:
    """Return the recorded ``lost_reason`` iff ``agent_id`` previously held confirmed custody, else None."""

    matched = former_holder_match_in_tx(
        conn,
        dialect,
        team_id=team_id,
        task_id=task_id,
        agent_id=agent_id,
        outcome_custody_token=outcome_custody_token,
        for_update=for_update,
    )
    return None if matched is None else matched[0]


def is_former_holder_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    agent_id: str,
    outcome_custody_token: Optional[int] = None,
    for_update: bool = False,
) -> bool:
    """Return True iff ``agent_id`` previously held confirmed custody (matching ``outcome_custody_token`` when given)."""

    return (
        former_holder_lost_reason_in_tx(
            conn,
            dialect,
            team_id=team_id,
            task_id=task_id,
            agent_id=agent_id,
            outcome_custody_token=outcome_custody_token,
            for_update=for_update,
        )
        is not None
    )


def list_former_holders_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
) -> list[FormerHolderRecord]:
    """Return all recorded former holders for ``(team_id, task_id)`` ordered by custody_token ASC."""

    p = dialect.bind
    rows = conn.execute(
        f"""SELECT {_FORMER_HOLDER_COLUMNS}
            FROM {TEAM_FORMER_HOLDERS_TABLE}
            WHERE team_id = {p} AND task_id = {p}
            ORDER BY custody_token ASC, holder_agent_id ASC""",
        (team_id, task_id),
    ).fetchall()
    return [_row_to_former_holder(row) for row in rows]


def select_late_work_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    message_id: str,
    for_update: bool = False,
) -> Optional[LateWorkRecord]:
    """Read one late-work record keyed by primary ``message_id``."""

    p = dialect.bind
    suffix = " FOR UPDATE" if for_update and dialect == POSTGRES else ""
    row = conn.execute(
        f"""SELECT {_LATE_WORK_COLUMNS}
            FROM {TEAM_LATE_WORK_TABLE}
            WHERE team_id = {p} AND task_id = {p} AND message_id = {p}{suffix}""",
        (team_id, task_id, str(message_id).strip()),
    ).fetchone()
    return None if row is None else _row_to_late_work(row)


def insert_late_work_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    message_id: str,
    copy_message_id: Optional[str],
    former_holder_agent_id: str,
    former_custody_token: Optional[int],
    outcome_state: str,
    body: Mapping[str, Any],
    received_at: datetime,
) -> tuple[LateWorkRecord, bool]:
    """Idempotently store a former-holder ``task.result`` keyed by primary ``message_id`` (C05)."""

    cleaned_mid = str(message_id).strip()
    cleaned_copy_mid = str(copy_message_id).strip() if copy_message_id else None
    body_json = json.dumps(dict(body), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    p = dialect.bind
    cursor = conn.execute(
        f"""INSERT INTO {TEAM_LATE_WORK_TABLE} (
                team_id,
                task_id,
                message_id,
                copy_message_id,
                former_holder_agent_id,
                former_custody_token,
                outcome_state,
                body_json,
                status,
                received_at,
                decided_at,
                decided_by
            ) VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, {p}, NULL, NULL)
            ON CONFLICT (team_id, task_id, message_id) DO NOTHING""",
        (
            team_id,
            task_id,
            cleaned_mid,
            cleaned_copy_mid,
            str(former_holder_agent_id).strip(),
            None if former_custody_token is None else int(former_custody_token),
            str(outcome_state or "").strip() or "completed",
            body_json,
            LATE_WORK_STATUS_PENDING,
            _iso_utc(received_at),
        ),
    )
    inserted = int(cursor.rowcount or 0) == 1
    stored = select_late_work_in_tx(conn, dialect, team_id=team_id, task_id=task_id, message_id=cleaned_mid)
    assert stored is not None
    return stored, inserted


def list_late_work_for_task_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    status: Optional[str] = None,
) -> list[LateWorkRecord]:
    """List late-work records for ``(team_id, task_id)``, optionally filtered by ``status``."""

    p = dialect.bind
    if status is not None:
        rows = conn.execute(
            f"""SELECT {_LATE_WORK_COLUMNS}
                FROM {TEAM_LATE_WORK_TABLE}
                WHERE team_id = {p} AND task_id = {p} AND status = {p}
                ORDER BY received_at ASC, message_id ASC""",
            (team_id, task_id, str(status).strip()),
        ).fetchall()
    else:
        rows = conn.execute(
            f"""SELECT {_LATE_WORK_COLUMNS}
                FROM {TEAM_LATE_WORK_TABLE}
                WHERE team_id = {p} AND task_id = {p}
                ORDER BY received_at ASC, message_id ASC""",
            (team_id, task_id),
        ).fetchall()
    return [_row_to_late_work(row) for row in rows]


def mark_late_work_status_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    task_id: str,
    message_id: str,
    status: str,
    decided_at: datetime,
    decided_by: str,
) -> Optional[LateWorkRecord]:
    """Update a late-work row's status (e.g. ``adopted`` / ``rejected`` / ``expired``) inside the active transaction."""

    p = dialect.bind
    cleaned_mid = str(message_id).strip()
    conn.execute(
        f"""UPDATE {TEAM_LATE_WORK_TABLE}
            SET status = {p},
                decided_at = {p},
                decided_by = {p}
            WHERE team_id = {p} AND task_id = {p} AND message_id = {p}""",
        (
            str(status).strip(),
            _iso_utc(decided_at),
            str(decided_by or "").strip() or "unknown",
            team_id,
            task_id,
            cleaned_mid,
        ),
    )
    return select_late_work_in_tx(conn, dialect, team_id=team_id, task_id=task_id, message_id=cleaned_mid)


def purge_expired_former_holders_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    now: datetime,
    former_holder_retention_days: int = DEFAULT_FORMER_HOLDER_RETENTION_DAYS,
) -> int:
    """Delete expired former-holder rows past retention (C05)."""

    p = dialect.bind
    now_utc = _utc(now)
    former_cutoff = _iso_utc(now_utc - timedelta(days=max(1, int(former_holder_retention_days))))
    former_cursor = conn.execute(
        f"""DELETE FROM {TEAM_FORMER_HOLDERS_TABLE}
            WHERE team_id = {p}
              AND lost_at < {p}""",
        (team_id, former_cutoff),
    )
    return int(former_cursor.rowcount or 0)


def purge_expired_late_work_rows_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    now: datetime,
    late_work_retention_days: int = DEFAULT_LATE_WORK_RETENTION_DAYS,
) -> int:
    """Delete expired late-work rows past retention (C05)."""

    p = dialect.bind
    now_utc = _utc(now)
    late_cutoff = _iso_utc(now_utc - timedelta(days=max(1, int(late_work_retention_days))))
    late_cursor = conn.execute(
        f"""DELETE FROM {TEAM_LATE_WORK_TABLE}
            WHERE team_id = {p}
              AND received_at < {p}""",
        (team_id, late_cutoff),
    )
    return int(late_cursor.rowcount or 0)


def purge_expired_late_work_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    team_id: str,
    now: datetime,
    late_work_retention_days: int = DEFAULT_LATE_WORK_RETENTION_DAYS,
    former_holder_retention_days: int = DEFAULT_FORMER_HOLDER_RETENTION_DAYS,
) -> tuple[int, int]:
    """Delete expired former-holder and late-work rows past retention in canonical #2 -> #3 order (C05)."""

    former_deleted = purge_expired_former_holders_in_tx(
        conn,
        dialect,
        team_id=team_id,
        now=now,
        former_holder_retention_days=former_holder_retention_days,
    )
    late_deleted = purge_expired_late_work_rows_in_tx(
        conn,
        dialect,
        team_id=team_id,
        now=now,
        late_work_retention_days=late_work_retention_days,
    )
    return late_deleted, former_deleted


__all__ = [
    "DEFAULT_FORMER_HOLDER_RETENTION_DAYS",
    "DEFAULT_LATE_WORK_RETENTION_DAYS",
    "FormerHolderRecord",
    "LATE_WORK_STATUS_ADOPTED",
    "LATE_WORK_STATUS_EXPIRED",
    "LATE_WORK_STATUS_PENDING",
    "LATE_WORK_STATUS_REJECTED",
    "LateWorkRecord",
    "TEAM_FORMER_HOLDERS_TABLE",
    "TEAM_LATE_WORK_TABLE",
    "ensure_team_late_work_schema",
    "former_holder_lost_reason_in_tx",
    "former_holder_match_in_tx",
    "insert_late_work_in_tx",
    "is_former_holder_in_tx",
    "list_former_holders_in_tx",
    "list_late_work_for_task_in_tx",
    "mark_late_work_status_in_tx",
    "purge_expired_former_holders_in_tx",
    "purge_expired_late_work_in_tx",
    "purge_expired_late_work_rows_in_tx",
    "record_former_holder_in_tx",
    "select_late_work_in_tx",
]
