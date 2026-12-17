"""Persistent store for R2/R3 change-review cases (``change_cases`` in the manager DB).

``team_services`` is the sole authoritative writer of case review state transitions
(``open -> asked -> kept | used | stopped | withdrawn | expired``). The gateway reads
open cases for Inbox display and writes only the atomic announcement mark
(``announced_at_utc``) via ``claim_unannounced_review`` (C08).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Sequence

from custom_messages.enums import ChangeRecordKind
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.change_ledger import CaseState, _set_lock_timeout
from storage.change_ledger_schema import ensure_ledger_tables
from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.read_only import repositories_are_read_only
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

_CASE_SELECT_COLUMNS = (
    "team_id, request_id, record_kind, record_key, case_id, shown_position, "
    "person_id, state, opened_at_utc, updated_at_utc, version_shown, planned_fields, "
    "planned_digest, decision, decided_by, decided_at_utc, record_label, brief_json, "
    "review_request_id, question, decision_note, expires_at_utc, task_id, "
    "requester_agent_id, requester_agent_type, schedule_id, conversation_id, "
    "delivery_ref, announced_at_utc, used_at_utc, opened_by, decision_id, notified_at_utc"
)

_DECISION_TO_STATE: dict[str, CaseState] = {
    "keep_current": CaseState.KEPT,
    "use_change": CaseState.USED,
    "stop_request": CaseState.STOPPED,
    "withdrawn_by_message": CaseState.WITHDRAWN,
    "withdrawn": CaseState.WITHDRAWN,
    "expired": CaseState.EXPIRED,
}


@dataclass(frozen=True)
class ChangeCaseRecord:
    """One persisted conflict case and its optional Inbox review lifecycle."""

    team_id: str
    request_id: str
    record_kind: ChangeRecordKind
    record_key: str
    case_id: str
    shown_position: int
    person_id: str
    state: CaseState
    opened_at_utc: str
    updated_at_utc: str
    version_shown: str = ""
    planned_fields: tuple[str, ...] = ()
    planned_digest: str = ""
    decision: str = ""
    decided_by: str = ""
    decided_at_utc: str = ""
    record_label: str = ""
    brief_json: str = ""
    review_request_id: str = ""
    question: str = ""
    decision_note: str = ""
    expires_at_utc: str = ""
    task_id: str = ""
    requester_agent_id: str = ""
    requester_agent_type: str = ""
    schedule_id: str = ""
    conversation_id: str = ""
    delivery_ref: str = ""
    announced_at_utc: str = ""
    used_at_utc: str = ""
    opened_by: str = "conflict"
    decision_id: str = ""
    notified_at_utc: str = ""

    def brief_dict(self) -> dict[str, Any]:
        """Parsed redacted brief dictionary (empty dict when absent or invalid)."""

        if not self.brief_json:
            return {}
        try:
            parsed = json.loads(self.brief_json)
        except ValueError:
            return {}
        return dict(parsed) if isinstance(parsed, dict) else {}


def _row_to_case(row: Any) -> ChangeCaseRecord:
    raw_fields = str(row[11] or "[]")
    try:
        parsed_fields = tuple(str(item) for item in json.loads(raw_fields))
    except ValueError:
        parsed_fields = ()
    return ChangeCaseRecord(
        team_id=str(row[0]),
        request_id=str(row[1]),
        record_kind=ChangeRecordKind(str(row[2])),
        record_key=str(row[3]),
        case_id=str(row[4]),
        shown_position=int(row[5]),
        person_id=str(row[6] or ""),
        state=CaseState(str(row[7])),
        opened_at_utc=str(row[8] or ""),
        updated_at_utc=str(row[9] or ""),
        version_shown=str(row[10] or ""),
        planned_fields=parsed_fields,
        planned_digest=str(row[12] or ""),
        decision=str(row[13] or ""),
        decided_by=str(row[14] or ""),
        decided_at_utc=str(row[15] or ""),
        record_label=str(row[16] or ""),
        brief_json=str(row[17] or ""),
        review_request_id=str(row[18] or ""),
        question=str(row[19] or ""),
        decision_note=str(row[20] or ""),
        expires_at_utc=str(row[21] or ""),
        task_id=str(row[22] or ""),
        requester_agent_id=str(row[23] or ""),
        requester_agent_type=str(row[24] or ""),
        schedule_id=str(row[25] or ""),
        conversation_id=str(row[26] or ""),
        delivery_ref=str(row[27] or ""),
        announced_at_utc=str(row[28] or ""),
        used_at_utc=str(row[29] or ""),
        opened_by=str(row[30] or "conflict"),
        decision_id=str(row[31] or ""),
        notified_at_utc=str(row[32] or ""),
    )


class ChangeCaseStore:
    """Backend-neutral SQLite + PostgreSQL store for ``change_cases`` review lifecycle."""

    def __init__(self, settings: StorageSettings) -> None:
        if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
            self._dialect: SqlDialect = SQLITE
            self._target = settings.sqlite_path
        elif settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
            self._dialect = POSTGRES
            self._target = settings.postgres_dsn
        else:
            raise NotImplementedError(f"ChangeCaseStore has no storage for backend {settings.backend!r}.")
        if repositories_are_read_only():
            return
        if self._dialect is SQLITE:
            ensure_storage_parent_dir(self._target)
        with self._connect() as conn:
            self._begin_write(conn)
            ensure_ledger_tables(conn, self._dialect)
            conn.commit()

    def _connect(self) -> Any:
        return connect_sqlite(self._target) if self._dialect is SQLITE else connect_postgres(self._target)

    def get_case(self, team_id: str, case_id: str) -> ChangeCaseRecord | None:
        p = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND case_id={p}",
                (team_id, case_id),
            ).fetchone()
        return _row_to_case(row) if row is not None else None

    def get_by_review_request_id(self, team_id: str, review_request_id: str) -> ChangeCaseRecord | None:
        if not review_request_id:
            return None
        p = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND review_request_id={p}",
                (team_id, review_request_id),
            ).fetchone()
        return _row_to_case(row) if row is not None else None

    def find_request_id_for_root_task(self, team_id: str, root_task_id: str, person_id: str) -> str | None:
        """Resolve the admitted ``change_requests.request_id`` bound to ``(team_id, root_task_id, person_id)`` (C01)."""

        if not team_id or not root_task_id or not person_id:
            return None
        p = self._dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT request_id FROM change_requests
                WHERE team_id={p} AND root_task_id={p} AND person_id={p}
                ORDER BY opened_at_utc DESC LIMIT 1
                """,
                (team_id, root_task_id, person_id),
            ).fetchone()
        return str(row[0]) if row is not None else None

    def open_review(
        self,
        *,
        team_id: str,
        case_id: str,
        review_request_id: str,
        question: str,
        expires_at: datetime,
        task_id: str,
        requester_agent_id: str,
        requester_agent_type: str,
        schedule_id: str = "",
        conversation_id: str = "",
        delivery_ref: str = "",
        now: datetime,
    ) -> tuple[ChangeCaseRecord | None, bool]:
        """Transition ``open -> asked`` idempotently; returns ``(case, transitioned)``."""

        p = self._dialect.bind
        lock = " FOR UPDATE" if self._dialect is POSTGRES else ""
        at = now.isoformat()
        exp = expires_at.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND case_id={p}{lock}",
                (team_id, case_id),
            ).fetchone()
            if row is None:
                conn.commit()
                return None, False
            current = _row_to_case(row)
            if current.review_request_id == review_request_id:
                conn.commit()
                return current, False
            if current.state is not CaseState.OPEN:
                conn.commit()
                return current, False
            cursor = conn.execute(
                f"""
                UPDATE change_cases
                SET state={p}, review_request_id={p}, question={p}, expires_at_utc={p},
                    task_id={p}, requester_agent_id={p}, requester_agent_type={p},
                    schedule_id={p}, conversation_id={p}, delivery_ref={p}, updated_at_utc={p}
                WHERE team_id={p} AND case_id={p} AND state={p}
                """,
                (
                    CaseState.ASKED.value,
                    review_request_id,
                    question,
                    exp,
                    task_id,
                    requester_agent_id,
                    requester_agent_type,
                    schedule_id,
                    conversation_id,
                    delivery_ref,
                    at,
                    team_id,
                    case_id,
                    CaseState.OPEN.value,
                ),
            )
            updated_row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND case_id={p}",
                (team_id, case_id),
            ).fetchone()
            conn.commit()
        return (_row_to_case(updated_row) if updated_row is not None else None), int(getattr(cursor, "rowcount", 0) or 0) > 0

    def supersede_review(
        self,
        *,
        team_id: str,
        case_id: str,
        old_review_request_id: str,
        new_review_request_id: str,
        task_id: str,
        question: str,
        expires_at: datetime,
        requester_agent_id: str,
        requester_agent_type: str,
        schedule_id: str = "",
        conversation_id: str = "",
        delivery_ref: str = "",
        now: datetime,
    ) -> ChangeCaseRecord | None:
        """Atomically supersede an open ``asked`` review for the same task with a new request id (C34)."""

        if not team_id or not case_id or not old_review_request_id or not new_review_request_id or not task_id:
            return None
        p = self._dialect.bind
        at = now.isoformat()
        exp = expires_at.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            updated_row = conn.execute(
                f"""
                UPDATE change_cases
                SET review_request_id={p}, question={p}, expires_at_utc={p},
                    requester_agent_id={p}, requester_agent_type={p},
                    schedule_id=CASE WHEN {p} <> '' THEN {p} ELSE schedule_id END,
                    conversation_id=CASE WHEN {p} <> '' THEN {p} ELSE conversation_id END,
                    delivery_ref=CASE WHEN {p} <> '' THEN {p} ELSE delivery_ref END,
                    updated_at_utc={p}
                WHERE team_id={p} AND case_id={p} AND state={p}
                  AND review_request_id={p} AND task_id={p}
                RETURNING {_CASE_SELECT_COLUMNS}
                """,
                (
                    new_review_request_id,
                    question,
                    exp,
                    requester_agent_id,
                    requester_agent_type,
                    schedule_id,
                    schedule_id,
                    conversation_id,
                    conversation_id,
                    delivery_ref,
                    delivery_ref,
                    at,
                    team_id,
                    case_id,
                    CaseState.ASKED.value,
                    old_review_request_id,
                    task_id,
                ),
            ).fetchone()
            conn.commit()
        return _row_to_case(updated_row) if updated_row is not None else None

    def record_decision(
        self,
        *,
        team_id: str,
        review_request_id: str,
        choice: str,
        decided_by: str,
        note: str,
        now: datetime,
        decision_id: str = "",
    ) -> tuple[ChangeCaseRecord | None, bool]:
        """Atomically transition ``asked -> kept|used|stopped|withdrawn|expired``; single-winner."""

        target_state = _DECISION_TO_STATE.get(choice)
        if target_state is None:
            raise ValueError(f"Unsupported change-review choice: {choice!r}")
        stored_decision = "withdrawn" if choice == "withdrawn_by_message" else choice
        p = self._dialect.bind
        lock = " FOR UPDATE" if self._dialect is POSTGRES else ""
        at = now.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND review_request_id={p}{lock}",
                (team_id, review_request_id),
            ).fetchone()
            if row is None:
                conn.commit()
                return None, False
            current = _row_to_case(row)
            if current.state is not CaseState.ASKED:
                conn.commit()
                return current, False
            cursor = conn.execute(
                f"""
                UPDATE change_cases
                SET state={p}, decision={p}, decided_by={p}, decided_at_utc={p},
                    decision_note={p}, decision_id={p}, notified_at_utc='', updated_at_utc={p}
                WHERE team_id={p} AND case_id={p} AND state={p}
                """,
                (
                    target_state.value,
                    stored_decision,
                    decided_by,
                    at,
                    note,
                    str(decision_id or "").strip(),
                    at,
                    team_id,
                    current.case_id,
                    CaseState.ASKED.value,
                ),
            )
            updated_row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND case_id={p}",
                (team_id, current.case_id),
            ).fetchone()
            conn.commit()
        return (_row_to_case(updated_row) if updated_row is not None else None), int(getattr(cursor, "rowcount", 0) or 0) > 0

    def mark_review_notified(self, team_id: str, review_request_id: str, *, now: datetime) -> bool:
        """Record that closed/decided notifications for ``review_request_id`` have been durably enqueued (C25)."""

        if not team_id or not review_request_id:
            return False
        p = self._dialect.bind
        at = now.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            cursor = conn.execute(
                f"""
                UPDATE change_cases
                SET notified_at_utc={p}
                WHERE team_id={p} AND review_request_id={p} AND notified_at_utc = ''
                """,
                (at, team_id, review_request_id),
            )
            conn.commit()
        return int(getattr(cursor, "rowcount", 0) or 0) > 0

    def list_unnotified_closed_reviews(self, team_id: str) -> list[ChangeCaseRecord]:
        """Return closed/decided reviews whose ``access.review``/``access.decision`` were not yet marked sent (C25)."""

        if not team_id:
            return []
        p = self._dialect.bind
        closed_states = (
            CaseState.KEPT.value,
            CaseState.USED.value,
            CaseState.STOPPED.value,
            CaseState.WITHDRAWN.value,
            CaseState.EXPIRED.value,
        )
        placeholders = ", ".join(p for _ in closed_states)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND review_request_id <> ''
                  AND state IN ({placeholders}) AND notified_at_utc = ''
                ORDER BY updated_at_utc ASC
                """,
                (team_id, *closed_states),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def list_open_reviews_for_tasks(
        self,
        team_id: str,
        task_ids: Sequence[str],
        *,
        person_id: str | None = None,
    ) -> list[ChangeCaseRecord]:
        """Return open ``asked`` reviews whose ``task_id`` is in ``task_ids`` (C26)."""

        clean_ids = tuple(dict.fromkeys(str(tid).strip() for tid in task_ids if str(tid).strip()))
        if not team_id or not clean_ids:
            return []
        p = self._dialect.bind
        placeholders = ", ".join(p for _ in clean_ids)
        where = f"team_id={p} AND state={p} AND task_id IN ({placeholders})"
        params: list[Any] = [team_id, CaseState.ASKED.value, *clean_ids]
        if person_id is not None:
            where += f" AND person_id={p}"
            params.append(person_id)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE {where} ORDER BY updated_at_utc ASC",
                tuple(params),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def list_open_reviews(self, team_id: str) -> list[ChangeCaseRecord]:
        """Return all open ``asked`` change reviews for ``team_id``."""

        if not team_id:
            return []
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND state={p}
                ORDER BY updated_at_utc ASC
                """,
                (team_id, CaseState.ASKED.value),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def list_open_reviews_for_person(self, team_id: str, person_id: str) -> list[ChangeCaseRecord]:
        if not team_id or not person_id:
            return []
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND person_id={p} AND state={p}
                ORDER BY updated_at_utc DESC
                """,
                (team_id, person_id, CaseState.ASKED.value),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def list_open_reviews_for_conversation(
        self, team_id: str, conversation_id: str, person_id: str
    ) -> list[ChangeCaseRecord]:
        if not team_id or not conversation_id or not person_id:
            return []
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND person_id={p} AND conversation_id={p} AND state={p}
                ORDER BY updated_at_utc DESC
                """,
                (team_id, person_id, conversation_id, CaseState.ASKED.value),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def list_open_reviews_for_request(self, team_id: str, request_id: str) -> list[ChangeCaseRecord]:
        if not team_id or not request_id:
            return []
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND request_id={p} AND state={p}
                ORDER BY updated_at_utc DESC
                """,
                (team_id, request_id, CaseState.ASKED.value),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def list_open_reviews_for_task(self, team_id: str, task_id: str) -> list[ChangeCaseRecord]:
        if not team_id or not task_id:
            return []
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND task_id={p} AND state={p}
                ORDER BY updated_at_utc DESC
                """,
                (team_id, task_id, CaseState.ASKED.value),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def claim_unannounced_review(
        self, team_id: str, review_request_id: str, *, now: datetime
    ) -> ChangeCaseRecord | None:
        """Atomically mark ``announced_at_utc`` so wire ``access.review`` and poll never double-announce."""

        if not team_id or not review_request_id:
            return None
        p = self._dialect.bind
        at = now.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            cursor = conn.execute(
                f"""
                UPDATE change_cases
                SET announced_at_utc={p}
                WHERE team_id={p} AND review_request_id={p} AND state={p} AND announced_at_utc = ''
                """,
                (at, team_id, review_request_id, CaseState.ASKED.value),
            )
            if int(getattr(cursor, "rowcount", 0) or 0) <= 0:
                conn.commit()
                return None
            row = conn.execute(
                f"SELECT {_CASE_SELECT_COLUMNS} FROM change_cases WHERE team_id={p} AND review_request_id={p}",
                (team_id, review_request_id),
            ).fetchone()
            conn.commit()
        return _row_to_case(row) if row is not None else None

    def claim_unannounced_reviews(self, team_id: str, *, now: datetime) -> list[ChangeCaseRecord]:
        """Atomically claim all unannounced ``asked`` change reviews for ``team_id``."""

        if not team_id:
            return []
        p = self._dialect.bind
        lock = " FOR UPDATE" if self._dialect is POSTGRES else ""
        at = now.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND state={p} AND announced_at_utc = ''
                ORDER BY updated_at_utc ASC{lock}
                """,
                (team_id, CaseState.ASKED.value),
            ).fetchall()
            if not rows:
                conn.commit()
                return []
            cases = [_row_to_case(row) for row in rows]
            for case in cases:
                conn.execute(
                    f"""
                    UPDATE change_cases
                    SET announced_at_utc={p}
                    WHERE team_id={p} AND case_id={p} AND state={p} AND announced_at_utc = ''
                    """,
                    (at, team_id, case.case_id, CaseState.ASKED.value),
                )
            conn.commit()
        return [replace(c, announced_at_utc=at) for c in cases]

    def list_expired_reviews(self, team_id: str, *, now: datetime) -> list[ChangeCaseRecord]:
        p = self._dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT {_CASE_SELECT_COLUMNS} FROM change_cases
                WHERE team_id={p} AND state={p} AND expires_at_utc <> '' AND expires_at_utc <= {p}
                ORDER BY expires_at_utc ASC
                """,
                (team_id, CaseState.ASKED.value, now.isoformat()),
            ).fetchall()
        return [_row_to_case(row) for row in rows]

    def _begin_write(self, conn: Any) -> None:
        conn.begin_write()
        _set_lock_timeout(conn, self._dialect)

    def rebind_reviews_for_task(self, team_id: str, task_id: str, new_agent_id: str, *, now: datetime) -> list[str]:
        """Point open ``asked`` reviews for ``task_id`` at ``new_agent_id`` after restart/takeover."""

        if not team_id or not task_id or not new_agent_id:
            return []
        p = self._dialect.bind
        at = now.isoformat()
        with self._connect() as conn:
            self._begin_write(conn)
            rows = conn.execute(
                f"""
                UPDATE change_cases
                SET requester_agent_id={p}, updated_at_utc={p}
                WHERE team_id={p} AND task_id={p} AND state={p} AND requester_agent_id <> {p}
                RETURNING review_request_id
                """,
                (new_agent_id, at, team_id, task_id, CaseState.ASKED.value, new_agent_id),
            ).fetchall()
            conn.commit()
        return [str(r[0]) for r in rows if r[0]]

    def withdraw_reviews_for_task(
        self,
        team_id: str,
        task_id: str,
        *,
        now: datetime,
        expected_requester_agent_id: str | None = None,
        by: str = "task_ended",
    ) -> list[ChangeCaseRecord]:
        """Withdraw open ``asked`` reviews owned by a terminal task (optionally guarded by holder agent id)."""

        if not team_id or not task_id:
            return []
        p = self._dialect.bind
        at = now.isoformat()
        where = f"team_id={p} AND task_id={p} AND state={p}"
        params: list[Any] = [team_id, task_id, CaseState.ASKED.value]
        if expected_requester_agent_id is not None:
            where += f" AND requester_agent_id={p}"
            params.append(expected_requester_agent_id)
        with self._connect() as conn:
            self._begin_write(conn)
            rows = conn.execute(
                f"""
                UPDATE change_cases
                SET state={p}, decision='withdrawn', decided_by={p}, decided_at_utc={p}, updated_at_utc={p}
                WHERE {where}
                RETURNING {_CASE_SELECT_COLUMNS}
                """,
                (CaseState.WITHDRAWN.value, by, at, at, *params),
            ).fetchall()
            conn.commit()
        return [_row_to_case(row) for row in rows]


__all__ = [
    "ChangeCaseRecord",
    "ChangeCaseStore",
]
