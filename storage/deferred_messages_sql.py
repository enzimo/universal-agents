"""Single-writer SQL operations for the ``agent_deferred_messages`` table.

Every schema setup statement and every INSERT, UPDATE, and DELETE on
``agent_deferred_messages`` lives in this module so that both
``storage.runtime_state_repository`` and ``storage.schedule_repository`` can
consume and persist deferred-message rows inside their own write transactions
without creating an import cycle or splitting table ownership.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Mapping, Sequence

from storage.runtime_custody import (
    CustodyStore,
    DeferredMessageClaim,
    RuntimeCustodyLost,
    RuntimeRecoveryConflict,
    deferred_message_id,
)
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SqlDialect
from storage.table_columns import ensure_column


def _row_lock_clause(dialect: SqlDialect) -> str:
    return " FOR UPDATE" if dialect == POSTGRES else ""


def ensure_deferred_messages_schema(
    conn: Any,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Create ``agent_deferred_messages`` and its indexes if missing.

    Locking precondition: called only inside ``RuntimeStateRepository``'s schema
    setup transaction after that store has already acquired its own setup lock
    (``storage.schema_setup``), taking this module's setup lock strictly after
    the parent store's lock. ``ensure_column`` runs before index creation so
    upgraded databases always have ``team_id`` before indexing it.
    """

    begin_schema_setup(conn, __name__)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS agent_deferred_messages (
            owner_agent_id TEXT PRIMARY KEY,
            owner_agent_name TEXT,
            team_id TEXT,
            owner_named_agent_type TEXT,
            messages_json TEXT NOT NULL,
            updated_at TEXT
        )
        """
    )
    ensure_column(conn, "agent_deferred_messages", "team_id", "TEXT", logger=logger)
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_deferred_messages_team
        ON agent_deferred_messages(team_id, updated_at DESC)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_agent_deferred_messages_team_type
        ON agent_deferred_messages(team_id, owner_named_agent_type, updated_at DESC)
        """
    )


def locked_deferred_messages_in_tx(
    conn: Any,
    dialect: SqlDialect,
    owner_agent_id: str,
) -> list[Any] | None:
    """Read and lock one owner's deferred message list inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL locks the ``agent_deferred_messages`` row with ``FOR UPDATE`` and
    takes no extra advisory lock.
    """

    row = conn.execute(
        f"SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = {dialect.bind}{_row_lock_clause(dialect)}",
        (owner_agent_id,),
    ).fetchone()
    if row is None:
        return None
    messages = json.loads(row[0])
    if not isinstance(messages, list):
        raise ValueError("Deferred snapshot must contain a message list.")
    return messages


def insert_deferred_messages_row_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    owner_agent_id: str,
    owner_agent_name: str | None,
    team_id: str | None,
    owner_named_agent_type: str | None,
    messages: Sequence[Any],
    updated_at: str | None = None,
) -> None:
    """Insert a new ``agent_deferred_messages`` row inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers run inside an open transaction without committing here.
    """

    binds = ", ".join([dialect.bind] * 6)
    conn.execute(
        f"""INSERT INTO agent_deferred_messages
            (owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at)
        VALUES ({binds})""",
        (
            owner_agent_id,
            owner_agent_name,
            team_id,
            owner_named_agent_type,
            json.dumps(list(messages)),
            updated_at if updated_at is not None else datetime.now(timezone.utc).isoformat(),
        ),
    )


def update_deferred_messages_row_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    owner_agent_id: str,
    messages: Sequence[Any],
    updated_at: str | None = None,
) -> None:
    """Replace one owner's stored deferred message list inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers must already hold the row lock from
    ``locked_deferred_messages_in_tx`` or ``check_deferred_message``.
    """

    conn.execute(
        f"UPDATE agent_deferred_messages SET messages_json = {dialect.bind}, updated_at = {dialect.bind} WHERE owner_agent_id = {dialect.bind}",
        (
            json.dumps(list(messages)),
            updated_at if updated_at is not None else datetime.now(timezone.utc).isoformat(),
            owner_agent_id,
        ),
    )


def delete_deferred_messages_row_in_tx(
    conn: Any,
    dialect: SqlDialect,
    owner_agent_id: str,
) -> None:
    """Delete one owner's empty ``agent_deferred_messages`` row inside the caller's transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL callers must already hold the row lock from
    ``locked_deferred_messages_in_tx``.
    """

    conn.execute(
        f"DELETE FROM agent_deferred_messages WHERE owner_agent_id = {dialect.bind}",
        (owner_agent_id,),
    )


def check_deferred_message(
    conn: Any,
    dialect: SqlDialect,
    claim: DeferredMessageClaim,
    *,
    consume: bool,
    logger: logging.Logger,
) -> None:
    """Verify deferred-message custody inside the caller's transaction, optionally consuming the message.

    The row stays after its last message leaves: an incoming admission may
    still expect it. The inbox deletes an empty row with its checked removal.
    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL locks the ``agent_deferred_messages`` row with ``FOR UPDATE`` and
    acquires no extra advisory lock. Callers that also touch ``scheduled_messages``
    must call this before locking the schedule row to keep lock order uniform.
    """

    row = conn.execute(
        f"SELECT messages_json FROM agent_deferred_messages WHERE owner_agent_id = {dialect.bind}{_row_lock_clause(dialect)}",
        (claim.owner_agent_id,),
    ).fetchone()
    messages = None if row is None else json.loads(row[0])
    if messages is not None and not isinstance(messages, list):
        raise ValueError("Deferred snapshot must contain a message list.")
    remaining = (
        []
        if messages is None
        else [item for item in messages if deferred_message_id(item) != claim.message_id]
    )
    if messages is None or len(remaining) == len(messages):
        logger.warning(
            "The dispatched message is no longer in this agent's deferred row. "
            "event=deferred_message_custody_refused owner_agent_id=%s message_id=%s row_exists=%s",
            claim.owner_agent_id,
            claim.message_id,
            messages is not None,
        )
        raise RuntimeCustodyLost(claim.owner_agent_id, CustodyStore.DEFERRED_MESSAGES)
    if consume:
        update_deferred_messages_row_in_tx(
            conn,
            dialect,
            owner_agent_id=claim.owner_agent_id,
            messages=remaining,
        )


def replace_deferred_messages_recovery_in_tx(
    conn: Any,
    dialect: SqlDialect,
    *,
    expected: Mapping[str, tuple[Any, ...]],
    replacement_values: tuple[Any, ...],
    updated_at: str | None = None,
) -> None:
    """Compare read snapshots and replace ``agent_deferred_messages`` ownership in one transaction.

    Locking precondition: SQLite callers must already hold ``BEGIN IMMEDIATE``;
    PostgreSQL locks all source and destination owner rows in ascending
    ``owner_agent_id`` order with ``FOR UPDATE`` and acquires no extra advisory
    lock. Uses ``INSERT`` (not upsert) so a concurrently created destination row
    aborts the transfer rather than overwriting newly accepted work.
    """

    replacement_owner = str(replacement_values[0])
    owners = sorted(set(expected) | {replacement_owner})
    placeholders = ",".join(dialect.bind for _ in owners)
    columns = "owner_agent_id, owner_agent_name, team_id, owner_named_agent_type, messages_json, updated_at"
    rows = conn.execute(
        f"SELECT {columns} FROM agent_deferred_messages WHERE owner_agent_id IN ({placeholders}) "
        f"ORDER BY owner_agent_id{_row_lock_clause(dialect)}",
        owners,
    ).fetchall()
    current = {row[0]: tuple(row[index] for index in range(6)) for row in rows}
    if current != dict(expected):
        raise RuntimeRecoveryConflict("Runtime recovery source or destination changed.")
    source_owners = list(expected)
    source_placeholders = ",".join(dialect.bind for _ in source_owners)
    conn.execute(
        f"DELETE FROM agent_deferred_messages WHERE owner_agent_id IN ({source_placeholders})",
        source_owners,
    )
    values = (
        *replacement_values[:5],
        updated_at if updated_at is not None else datetime.now(timezone.utc).isoformat(),
    )
    binds = ", ".join([dialect.bind] * 6)
    conn.execute(
        f"INSERT INTO agent_deferred_messages ({columns}) VALUES ({binds})",
        values,
    )


__all__ = [
    "check_deferred_message",
    "delete_deferred_messages_row_in_tx",
    "ensure_deferred_messages_schema",
    "insert_deferred_messages_row_in_tx",
    "locked_deferred_messages_in_tx",
    "replace_deferred_messages_recovery_in_tx",
    "update_deferred_messages_row_in_tx",
]
