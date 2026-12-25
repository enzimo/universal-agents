"""Shared schema definitions, table names, and upgrade DDL for the change ledger.

Split out of ``storage.change_ledger`` so ``storage.coordination_repository``
and other stores can create and inspect ledger tables without forming an import
cycle with the runtime ledger logic.
"""

from __future__ import annotations

import json
import logging
from enum import StrEnum
from typing import Any

from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.table_columns import ensure_column

# Keep the exact schema-setup advisory lock key and logger name used before this split.
_LEDGER_SCHEMA_LOCK_NAME = "storage.change_ledger"
logger = logging.getLogger(_LEDGER_SCHEMA_LOCK_NAME)

# Table and column names other stores use (person departure deletes a removed
# person's rows with their task records).
CHANGE_LEDGER_TABLE = "change_ledger"
CHANGE_REQUESTS_TABLE = "change_requests"
CHANGE_REVIEWS_TABLE = "change_reviews"
CHANGE_CASES_TABLE = "change_cases"
CHANGE_PERSON_COLUMN = "person_id"
# The field name for "every field": creating or removing a record.
ALL_FIELDS = "*"
# The ledger column naming the fields a change set, as a JSON list. Ledger
# tables from 0.9 lack it; it is added when a store opens them, and their
# entries count as having set every field (``_add_changed_fields``).
CHANGED_FIELDS_COLUMN = "changed_fields"
OLDER_ENTRY_FIELDS = json.dumps([ALL_FIELDS])
RECORD_LABEL_COLUMN = "record_label"
TOKEN_DIGEST_COLUMN = "token_digest"
ROOT_TASK_ID_COLUMN = "root_task_id"
NOTICED_POSITION_COLUMN = "noticed_position"
OPENED_BY_CONFLICT = "conflict"
CHANGE_REQUESTS_KIND_COLUMN = "kind"
CHANGE_REQUESTS_TITLE_COLUMN = "title"
CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN = "last_activity"
CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN = "last_activity_at"
REQUEST_TITLE_MAX_CHARS = 200
LAST_ACTIVITY_MAX_CHARS = 500


class RequestState(StrEnum):
    OPEN = "open"
    STOPPED = "stopped"  # cancelled, by a person or a stop
    ENDED = "ended"  # completed, failed or abandoned


_CHANGE_CASES_EXTRA_COLUMNS: tuple[tuple[str, str], ...] = (
    ("version_shown", "TEXT NOT NULL DEFAULT ''"),
    ("planned_fields", "TEXT NOT NULL DEFAULT '[]'"),
    ("planned_digest", "TEXT NOT NULL DEFAULT ''"),
    ("decision", "TEXT NOT NULL DEFAULT ''"),
    ("decided_by", "TEXT NOT NULL DEFAULT ''"),
    ("decided_at_utc", "TEXT NOT NULL DEFAULT ''"),
    ("record_label", "TEXT NOT NULL DEFAULT ''"),
    ("brief_json", "TEXT NOT NULL DEFAULT ''"),
    ("review_request_id", "TEXT NOT NULL DEFAULT ''"),
    ("question", "TEXT NOT NULL DEFAULT ''"),
    ("decision_note", "TEXT NOT NULL DEFAULT ''"),
    ("expires_at_utc", "TEXT NOT NULL DEFAULT ''"),
    ("task_id", "TEXT NOT NULL DEFAULT ''"),
    ("requester_agent_id", "TEXT NOT NULL DEFAULT ''"),
    ("requester_agent_type", "TEXT NOT NULL DEFAULT ''"),
    ("schedule_id", "TEXT NOT NULL DEFAULT ''"),
    ("conversation_id", "TEXT NOT NULL DEFAULT ''"),
    ("delivery_ref", "TEXT NOT NULL DEFAULT ''"),
    ("announced_at_utc", "TEXT NOT NULL DEFAULT ''"),
    ("used_at_utc", "TEXT NOT NULL DEFAULT ''"),
    ("opened_by", f"TEXT NOT NULL DEFAULT '{OPENED_BY_CONFLICT}'"),
    ("decision_id", "TEXT NOT NULL DEFAULT ''"),
    ("notified_at_utc", "TEXT NOT NULL DEFAULT ''"),
)

_CHANGE_CASES_COLUMN_NAMES: tuple[str, ...] = (
    "team_id",
    "request_id",
    "record_kind",
    "record_key",
    "case_id",
    "shown_position",
    "person_id",
    "state",
    "opened_at_utc",
    "updated_at_utc",
    *(name for name, _col_type in _CHANGE_CASES_EXTRA_COLUMNS),
)


def _change_cases_table_sql(dialect: SqlDialect, *, table_name: str = CHANGE_CASES_TABLE) -> str:
    integer = "BIGINT" if dialect is POSTGRES else "INTEGER"
    extra_defs = ",\n            ".join(f"{name} {col_type}" for name, col_type in _CHANGE_CASES_EXTRA_COLUMNS)
    return f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            team_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            record_kind TEXT NOT NULL,
            record_key TEXT NOT NULL,
            case_id TEXT NOT NULL,
            shown_position {integer} NOT NULL,
            person_id TEXT NOT NULL DEFAULT '',
            state TEXT NOT NULL,
            opened_at_utc TEXT NOT NULL,
            updated_at_utc TEXT NOT NULL,
            {extra_defs},
            PRIMARY KEY (team_id, case_id)
        )
        """


def ledger_table_statements(dialect: SqlDialect) -> list[str]:
    """``CREATE ... IF NOT EXISTS`` for the ledger tables; run by ``ensure_ledger_tables``, which takes their setup lock."""

    integer = "BIGINT" if dialect is POSTGRES else "INTEGER"
    return [
        f"""
        CREATE TABLE IF NOT EXISTS change_ledger_positions (
            team_id TEXT PRIMARY KEY,
            position {integer} NOT NULL
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS change_ledger (
            team_id TEXT NOT NULL,
            position {integer} NOT NULL,
            record_kind TEXT NOT NULL,
            record_key TEXT NOT NULL,
            change_type TEXT NOT NULL,
            writer_kind TEXT NOT NULL,
            request_id TEXT NOT NULL DEFAULT '',
            person_id TEXT NOT NULL DEFAULT '',
            version TEXT NOT NULL DEFAULT '',
            checked INTEGER NOT NULL DEFAULT 1,
            changed_at_utc TEXT NOT NULL,
            changed_fields TEXT NOT NULL,
            record_label TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (team_id, position)
        )
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_change_ledger_record
        ON change_ledger(team_id, record_kind, record_key, position)
        """,
        f"""
        CREATE TABLE IF NOT EXISTS change_requests (
            team_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            person_id TEXT NOT NULL DEFAULT '',
            start_position {integer} NOT NULL,
            state TEXT NOT NULL,
            opened_at_utc TEXT NOT NULL,
            closed_at_utc TEXT NOT NULL DEFAULT '',
            token_digest TEXT NOT NULL DEFAULT '',
            root_task_id TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (team_id, request_id)
        )
        """,
        f"""
        CREATE TABLE IF NOT EXISTS change_reviews (
            team_id TEXT NOT NULL,
            request_id TEXT NOT NULL,
            record_kind TEXT NOT NULL,
            record_key TEXT NOT NULL,
            person_id TEXT NOT NULL DEFAULT '',
            reviewed_position {integer} NOT NULL,
            noticed_position {integer} NOT NULL DEFAULT 0,
            updated_at_utc TEXT NOT NULL,
            PRIMARY KEY (team_id, request_id, record_kind, record_key)
        )
        """,
        _change_cases_table_sql(dialect),
        """
        CREATE INDEX IF NOT EXISTS idx_change_cases_record
        ON change_cases(team_id, record_kind, record_key, opened_at_utc)
        """,
    ]


def _ledger_post_upgrade_index_statements() -> list[str]:
    """Indexes referencing columns added during in-place upgrade; run after ``ensure_column``."""

    return [
        """
        CREATE INDEX IF NOT EXISTS idx_change_ledger_request
        ON change_ledger(team_id, request_id, record_kind, record_key)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_change_requests_root_task
        ON change_requests(team_id, root_task_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_change_cases_review_request
        ON change_cases(team_id, review_request_id)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_change_cases_person_state
        ON change_cases(team_id, person_id, state)
        """,
        """
        CREATE INDEX IF NOT EXISTS idx_change_cases_request_record
        ON change_cases(team_id, request_id, record_kind, record_key)
        """,
    ]


_LEGACY_CASES_UNIQUE_COLUMNS = frozenset({"team_id", "request_id", "record_kind", "record_key", "shown_position"})


def _drop_legacy_cases_position_unique(conn: Any, dialect: SqlDialect) -> None:
    """Drop the legacy 5-column UNIQUE(team_id, request_id, record_kind, record_key, shown_position) constraint.

    R2 allows opening a new follow-up case at the same ``shown_position`` after a
    prior case was decided (for example after ``keep_current``). Existing R1a/R1b
    databases carry that UNIQUE constraint and are upgraded in place here.
    PostgreSQL filters strictly to ``to_regclass('change_cases')`` in the active
    search_path and verifies the exact 5-column set before dropping.
    """

    if dialect is POSTGRES:
        rows = conn.execute(
            """
            SELECT c.conname, array_agg(a.attname::text ORDER BY a.attnum)
            FROM pg_constraint c
            JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)
            WHERE c.conrelid = to_regclass('change_cases') AND c.contype = 'u'
            GROUP BY c.conname
            """
        ).fetchall()
        for row in rows:
            conname = str(row[0])
            cols = {str(col) for col in (row[1] or ())}
            if cols == _LEGACY_CASES_UNIQUE_COLUMNS and (
                conname.isidentifier() or all(ch.isalnum() or ch == "_" for ch in conname)
            ):
                conn.execute(f'ALTER TABLE change_cases DROP CONSTRAINT IF EXISTS "{conname}"')
        return

    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type='table' AND name='change_cases'"
    ).fetchone()
    if row is None:
        return
    ddl = str(row[0] or "")
    if "UNIQUE" not in ddl.upper() or "shown_position" not in ddl:
        return
    col_list = ", ".join(_CHANGE_CASES_COLUMN_NAMES)
    conn.execute("DROP TABLE IF EXISTS change_cases__r2_upgrade")
    conn.execute(_change_cases_table_sql(dialect, table_name="change_cases__r2_upgrade"))
    conn.execute(f"INSERT INTO change_cases__r2_upgrade ({col_list}) SELECT {col_list} FROM change_cases")
    conn.execute("DROP TABLE change_cases")
    conn.execute("ALTER TABLE change_cases__r2_upgrade RENAME TO change_cases")
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_change_cases_record
        ON change_cases(team_id, record_kind, record_key, opened_at_utc)
        """
    )


def ensure_ledger_tables(conn: Any, dialect: SqlDialect) -> None:
    """Create the ledger tables on an open connection (the caller commits).

    Several stores create them inside their own setup, so they take their own
    setup lock (``storage.schema_setup``) after the store's.
    """

    integer = "BIGINT" if dialect is POSTGRES else "INTEGER"
    begin_schema_setup(conn, _LEDGER_SCHEMA_LOCK_NAME)
    for statement in ledger_table_statements(dialect):
        conn.execute(statement)
    _add_changed_fields(conn)
    ensure_column(conn, CHANGE_LEDGER_TABLE, RECORD_LABEL_COLUMN, "TEXT NOT NULL DEFAULT ''", logger=logger)
    ensure_column(conn, CHANGE_REQUESTS_TABLE, TOKEN_DIGEST_COLUMN, "TEXT NOT NULL DEFAULT ''", logger=logger)
    ensure_column(conn, CHANGE_REQUESTS_TABLE, ROOT_TASK_ID_COLUMN, "TEXT NOT NULL DEFAULT ''", logger=logger)
    ensure_column(
        conn, CHANGE_REVIEWS_TABLE, NOTICED_POSITION_COLUMN, f"{integer} NOT NULL DEFAULT 0", logger=logger
    )
    for col_name, col_type in _CHANGE_CASES_EXTRA_COLUMNS:
        ensure_column(conn, CHANGE_CASES_TABLE, col_name, col_type, logger=logger)
    _drop_legacy_cases_position_unique(conn, dialect)
    for statement in _ledger_post_upgrade_index_statements():
        conn.execute(statement)


def _add_changed_fields(conn: Any) -> None:
    """Give a 0.9 ledger table the ``changed_fields`` column, so 0.10 starts on an older instance's database.

    ``CREATE TABLE IF NOT EXISTS`` leaves an existing table as it was, and
    without the column every knowledge page save would fail. Entries from 0.9
    did not record which fields they set, so they count as setting all of
    them (``OLDER_ENTRY_FIELDS``): a request that saw one leaves an
    overlapping change to the person rather than overwrite it. Older 0.9 note
    (``append``) entries also receive that default value and remain ignored by
    ``_counted_changes`` and ``unnoticed_changes``. Later opens find the column with a read.
    """

    column_type = f"TEXT NOT NULL DEFAULT '{OLDER_ENTRY_FIELDS}'"
    ensure_column(conn, CHANGE_LEDGER_TABLE, CHANGED_FIELDS_COLUMN, column_type, logger=logger)


__all__ = [
    "ALL_FIELDS",
    "CHANGED_FIELDS_COLUMN",
    "CHANGE_CASES_TABLE",
    "CHANGE_LEDGER_TABLE",
    "CHANGE_PERSON_COLUMN",
    "CHANGE_REQUESTS_KIND_COLUMN",
    "CHANGE_REQUESTS_LAST_ACTIVITY_AT_COLUMN",
    "CHANGE_REQUESTS_LAST_ACTIVITY_COLUMN",
    "CHANGE_REQUESTS_TABLE",
    "CHANGE_REQUESTS_TITLE_COLUMN",
    "CHANGE_REVIEWS_TABLE",
    "LAST_ACTIVITY_MAX_CHARS",
    "NOTICED_POSITION_COLUMN",
    "OLDER_ENTRY_FIELDS",
    "OPENED_BY_CONFLICT",
    "RECORD_LABEL_COLUMN",
    "REQUEST_TITLE_MAX_CHARS",
    "ROOT_TASK_ID_COLUMN",
    "RequestState",
    "TOKEN_DIGEST_COLUMN",
    "ensure_ledger_tables",
    "ledger_table_statements",
]
