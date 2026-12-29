"""Add the columns an earlier release's tables lack, so an instance upgraded in place keeps working.

``CREATE TABLE IF NOT EXISTS`` never changes a table that already exists, so a
release that adds a column to a table an earlier release created adds it when
the store opens (AGENTS.md, "Change-specific requirements"). Stores call
``ensure_column`` from their schema setup on either backend; the connection's
``dialect`` picks the implementation. The column type carries the default that
keeps older rows correct. Each addition is logged (``event=storage_column_added``),
so an upgrade leaves a record of what it changed. The store's setup lock
(``storage.schema_setup``) makes processes opening one store at once add each
column in turn, so the log names only columns this process added. The line is
written when the statement runs, inside the setup transaction: if that
transaction then fails, the store's start fails with the error, and the next
start adds the column again.

A column whose values can pass PostgreSQL's 32-bit ``INTEGER`` is widened the
same way (``ensure_bigint_column``); SQLite integers are already 64-bit.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .sql_dialect import POSTGRES
from .sqlite_connection import ensure_sqlite_column, log_added_column, sqlite_column_names

__all__ = [
    "ensure_bigint_column",
    "ensure_column",
    "ensure_postgres_column",
    "postgres_column_names",
    "table_column_names",
]


_LOGGER = logging.getLogger(__name__)
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def table_column_names(conn: Any, table_name: str) -> set[str]:
    """Return the column names of a repository-owned table on either backend."""

    if _is_postgres(conn):
        return postgres_column_names(conn, table_name)
    return sqlite_column_names(conn, table_name)


def ensure_column(
    conn: Any,
    table_name: str,
    column_name: str,
    column_type: str,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Add ``column_name`` to ``table_name`` when an earlier release created the table without it."""

    if _is_postgres(conn):
        ensure_postgres_column(conn, table_name, column_name, column_type, logger=logger)
    else:
        ensure_sqlite_column(conn, table_name, column_name, column_type, logger=logger)


def postgres_column_names(conn: Any, table_name: str) -> set[str]:
    """Return a PostgreSQL table's columns, finding the table the way the store's statements do.

    ``to_regclass`` resolves the unqualified name through the connection's
    search path, as ``ALTER TABLE`` does, so an instance kept in its own schema
    (and a temporary table) is read correctly. A lookup in
    ``information_schema`` for ``'public'`` found no columns for such an
    instance and then failed to add one its table already had.
    """

    rows = conn.execute(
        "SELECT attname FROM pg_attribute WHERE attrelid = to_regclass(%s) AND attnum > 0 AND NOT attisdropped",
        (table_name,),
    ).fetchall()
    return {str(row[0]) for row in rows}


def ensure_postgres_column(
    conn: Any,
    table_name: str,
    column_name: str,
    column_type: str,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Add a PostgreSQL column an earlier release's table lacks.

    The read first keeps later opens from taking the table's exclusive lock,
    which ``ALTER TABLE`` takes even when the column exists. Under the store's
    setup lock the read is exact. ``ADD COLUMN IF NOT EXISTS`` keeps a caller
    without that lock from failing when another process adds the column after
    the read: an error would abort the transaction and discard the schema
    statements before it.
    """

    if column_name in postgres_column_names(conn, table_name):
        return
    conn.execute(f"ALTER TABLE {table_name} ADD COLUMN IF NOT EXISTS {column_name} {column_type}")
    log_added_column(logger, "Postgres", table_name, column_name)


def ensure_bigint_column(
    conn: Any,
    table_name: str,
    column_name: str,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Widen a PostgreSQL ``INTEGER`` column an earlier release created to ``BIGINT``.

    PostgreSQL's ``INTEGER`` holds 32 bits and refuses a larger value
    ("integer out of range"), while every SQLite integer holds 64, so a value
    past 2,147,483,647 is stored by one backend and refused by the other. A
    column that can hold such values is created as ``BIGINT``; this step
    changes the tables an earlier release created, once, and is logged
    (``event=storage_column_widened``). Nothing changes on SQLite.

    The type is read first so later opens do not take the table's exclusive
    lock, which ``ALTER TABLE`` takes even when the type already matches.
    """

    if not _is_postgres(conn):
        return
    for identifier in (table_name, column_name):
        if not _IDENTIFIER_RE.fullmatch(identifier):
            raise ValueError(f"Invalid SQL identifier: {identifier!r}")
    row = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute "
        "WHERE attrelid = to_regclass(%s) AND attname = %s AND attnum > 0 AND NOT attisdropped",
        (table_name, column_name),
    ).fetchone()
    if row is None or str(row[0]) != "integer":
        return
    conn.execute(f"ALTER TABLE {table_name} ALTER COLUMN {column_name} TYPE BIGINT")
    (logger or _LOGGER).info(
        "Widened a 32-bit column of a table from an earlier version to 64 bits. "
        "event=storage_column_widened backend=Postgres table=%s column=%s",
        table_name,
        column_name,
    )


def _is_postgres(conn: Any) -> bool:
    return getattr(conn, "dialect", None) is POSTGRES
