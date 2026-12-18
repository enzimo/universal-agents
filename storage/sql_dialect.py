"""Native statement syntax and dialect helpers selected when a repository constructs its query.

Connections execute SQL verbatim. Binding markers and backend clauses are
deliberately part of query construction, never a search-and-replace pass over
executable SQL.
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from typing import Any

_SQL_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True, slots=True)
class SqlDialect:
    bind: str
    name: str
    # The size of a text value in bytes (UTF-8), with ``{}`` for the column.
    # SQLite's LENGTH counts characters for text, so the value is read as a
    # blob; PostgreSQL's octet_length reads a stored value's size without
    # decompressing it.
    text_bytes_template: str
    # Where a bound text first occurs in a column's text (1-based, 0 when it
    # does not), with ``{0}`` for the column and ``{1}`` for the bind marker.
    # Both functions match the text literally and with case, unlike LIKE,
    # which needs its wildcards escaped and ignores ASCII case in SQLite only.
    position_template: str
    for_update: str = ""
    for_share: str = ""
    for_update_skip_locked: str = ""

    @property
    def is_sqlite(self) -> bool:
        return self.name == "SQLite"

    @property
    def is_postgres(self) -> bool:
        return self.name == "Postgres"

    def placeholders(self, count: int) -> str:
        """Return ``count`` comma-separated bind markers (e.g. ``?, ?`` or ``%s, %s``)."""

        if count < 1:
            raise ValueError("Placeholder count must be at least 1.")
        return ", ".join(self.bind for _ in range(count))

    def text_bytes(self, column: str) -> str:
        """The byte size of ``column``'s text, 0 when it is NULL."""

        return f"COALESCE({self.text_bytes_template.format(column)}, 0)"

    def contains(self, column: str) -> str:
        """A condition true when ``column``'s text holds the bound text, matched literally; false when NULL."""

        return f"{self.position_template.format(column, self.bind)} > 0"

    def json_text_field(self, column: str, field: str) -> str:
        """Extract one top-level JSON text field on SQLite or PostgreSQL."""

        if not _SQL_IDENTIFIER_RE.fullmatch(column):
            raise ValueError(f"Invalid SQL column identifier: {column!r}")
        if not _SQL_IDENTIFIER_RE.fullmatch(field):
            raise ValueError(f"Invalid JSON field identifier: {field!r}")
        if self.is_postgres:
            return f"CAST({column} AS JSONB) ->> '{field}'"
        return f"json_extract({column}, '$.{field}')"


SQLITE = SqlDialect(
    bind="?",
    name="SQLite",
    text_bytes_template="LENGTH(CAST({} AS BLOB))",
    position_template="instr({0}, {1})",
    for_update="",
    for_share="",
    for_update_skip_locked="",
)
POSTGRES = SqlDialect(
    bind="%s",
    name="Postgres",
    text_bytes_template="octet_length({})",
    position_template="strpos({0}, {1})",
    for_update=" FOR UPDATE",
    for_share=" FOR SHARE",
    for_update_skip_locked=" FOR UPDATE SKIP LOCKED",
)


def table_exists(conn: Any, dialect: SqlDialect, table_name: str) -> bool:
    """Return whether ``table_name`` exists as a table (or partitioned table on PostgreSQL).

    On PostgreSQL, resolves ``table_name`` through ``to_regclass(%s)`` on the
    connection's active ``search_path`` and restricts ``pg_class.relkind`` to
    ordinary (``'r'``) and partitioned (``'p'``) tables, avoiding false matches
    on views, indexes, or sequences and avoiding hardcoded ``public.`` lookups.
    On SQLite, checks ``sqlite_master`` for ``type = 'table'``.
    """

    if dialect.is_postgres:
        row = conn.execute(
            "SELECT 1 FROM pg_catalog.pg_class WHERE oid = to_regclass(%s) AND relkind IN ('r', 'p')",
            (table_name,),
        ).fetchone()
        return row is not None
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def begin_row_claim(conn: Any, dialect: SqlDialect) -> None:
    """Start a worker claim transaction without taking a table-wide advisory lock on PostgreSQL.

    On SQLite, calls ``conn.begin_write()`` (``BEGIN IMMEDIATE``) to serialize
    writers before reading. On PostgreSQL, performs no statement because
    ``SELECT ... FOR UPDATE SKIP LOCKED`` starts the transaction and claims rows
    without blocking concurrent workers behind a store-wide advisory lock.
    """

    if dialect.is_sqlite:
        conn.begin_write()


def is_integrity_error(exc: Exception) -> bool:
    """Return whether ``exc`` is a SQLite or PostgreSQL uniqueness/integrity constraint error."""

    if isinstance(exc, sqlite3.IntegrityError):
        return True
    return exc.__class__.__name__ in {"IntegrityError", "UniqueViolation"}


def pg_advisory_xact_lock(conn: Any, dialect: SqlDialect, key: str | int) -> None:
    """Acquire a transaction-level PostgreSQL advisory lock; no-op on SQLite."""

    if not dialect.is_postgres:
        return
    if isinstance(key, int):
        conn.execute("SELECT pg_advisory_xact_lock(%s)", (key,))
    else:
        conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))


__all__ = [
    "POSTGRES",
    "SQLITE",
    "SqlDialect",
    "begin_row_claim",
    "is_integrity_error",
    "pg_advisory_xact_lock",
    "table_exists",
]
