"""Each person's stored-data totals, measured by the gateway and the manager, and the steps announced.

Chat transcripts and completed tasks are kept indefinitely, so each person
hears as their stored data grows (``assistant_gateway.storage_usage``). That
data is split between two processes that do not read each other's records:
the gateway keeps chat transcripts, requests, replies and uploads in its own
database, and the manager keeps conversation records, completed tasks and the
files saved beside conversations in its database, and walks people's folders.
So each side measures only its own data and writes one row per person here:

- ``side`` is ``gateway`` or ``manager``; ``bytes_json`` holds the bytes by
  kind (``SIDE_KINDS``) and ``total_bytes`` their sum; ``measured_at`` says
  when, so the gateway can refuse to add a total that is out of date;
- the gateway's row also keeps the highest step announced to the person and
  how many announcements there were (``announced_step_bytes``,
  ``announcements``), so a step is announced once per crossing, also across
  restarts.

A side replaces its measurements at each scan (``record_side``). The gateway
retains disabled people's rows unchanged because their notices remain and
their announcement numbers must not be reused after enabling them. Removed
people lose their rows. The bound is two rows per active person, plus one
gateway row per disabled person.

The table is in the manager's database, beside the access store and the
departure records, which both processes already open. This module reads and
writes only this table and imports no other store.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Iterable, Mapping

from storage.config import StorageSettings
from storage.postgres_connection import connect_postgres, ensure_storage_parent_dir
from storage.read_only import repositories_are_read_only
from storage.schema_setup import begin_schema_setup
from storage.sql_dialect import POSTGRES, SQLITE
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

PERSON_STORAGE_USAGE_TABLE = "person_storage_usage"
PERSON_STORAGE_USAGE_SCHEMA_VERSION = 1
TEAM_STORAGE_USAGE_TABLE = "team_storage_usage"
TEAM_STORAGE_USAGE_SCHEMA_VERSION = 1


class StorageSide(StrEnum):
    """Which process measured a row."""

    GATEWAY = "gateway"
    MANAGER = "manager"


# What each side measures, in bytes, by kind.
CHATS = "chats"  # chat transcripts, requests and replies (gateway database)
UPLOADS = "uploads"  # files the person sent in chat that are still kept (state/uploads)
TASKS = "tasks"  # conversation turns and summaries, and completed tasks (manager database)
CONVERSATION_FILES = "conversation_files"  # long texts saved beside their conversations
FOLDER = "folder"  # the person's own folder (workspaces/users/<folder>)
SIDE_KINDS: dict[StorageSide, tuple[str, ...]] = {
    StorageSide.GATEWAY: (CHATS, UPLOADS),
    StorageSide.MANAGER: (TASKS, CONVERSATION_FILES, FOLDER),
}

# Team-owned stored data categories, measured daily by the manager.
TEAM_KNOWLEDGE = "team_knowledge"  # team knowledge pages and all their revisions
MEMORY_GRAPH = "memory_graph"  # memory_* tables in the manager database
TEAM_WORKSPACE = "team_workspace"  # workspaces/team
AGENTS_WORKSPACE = "agents_workspace"  # workspaces/agents
TEAM_KINDS: tuple[str, ...] = (TEAM_KNOWLEDGE, MEMORY_GRAPH, TEAM_WORKSPACE, AGENTS_WORKSPACE)


@dataclass(frozen=True)
class SideUsage:
    """One side's measurement of one person's stored data."""

    person_id: str
    side: StorageSide
    bytes_by_kind: Mapping[str, int]
    measured_at: datetime

    @property
    def total(self) -> int:
        return sum(self.bytes_by_kind.values())


@dataclass(frozen=True)
class Announcement:
    """The highest step announced to a person (bytes; 0 for none) and how many announcements there were."""

    step_bytes: int = 0
    count: int = 0


@dataclass(frozen=True)
class TeamUsage:
    """The manager's latest measurement of team-owned stored data, with the team's announcement watermark."""

    team_id: str
    bytes_by_kind: Mapping[str, int]
    measured_at: datetime
    announcement: Announcement = Announcement()

    @property
    def total(self) -> int:
        return sum(self.bytes_by_kind.values())


def _utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat()


def _checked(side: StorageSide, bytes_by_kind: Mapping[str, int]) -> dict[str, int]:
    unknown = set(bytes_by_kind) - set(SIDE_KINDS[side])
    if unknown:
        raise ValueError(f"The {side.value} side does not measure {sorted(unknown)}.")
    if any(int(size) < 0 for size in bytes_by_kind.values()):
        raise ValueError("A stored size cannot be negative.")
    return {kind: int(bytes_by_kind.get(kind, 0)) for kind in SIDE_KINDS[side]}


def _checked_team(bytes_by_kind: Mapping[str, int]) -> dict[str, int]:
    unknown = set(bytes_by_kind) - set(TEAM_KINDS)
    if unknown:
        raise ValueError(f"Team storage usage does not measure {sorted(unknown)}.")
    if any(int(size) < 0 for size in bytes_by_kind.values()):
        raise ValueError("A stored size cannot be negative.")
    return {kind: int(bytes_by_kind.get(kind, 0)) for kind in TEAM_KINDS}


class PersonStorageUsageRepository:
    """Per-person stored-data totals by side, and the steps announced (module docstring)."""

    def __init__(self, settings: StorageSettings) -> None:
        self.settings = settings
        self.dialect = POSTGRES if settings.postgres_dsn else SQLITE
        if repositories_are_read_only():
            return
        ensure_storage_parent_dir(settings.sqlite_path)
        with self._connect() as conn:
            begin_schema_setup(conn, __name__)
            # BIGINT: sizes pass 2 GB, the limit of PostgreSQL's INTEGER.
            conn.execute(f"""CREATE TABLE IF NOT EXISTS {PERSON_STORAGE_USAGE_TABLE} (
                schema_version INTEGER NOT NULL CHECK (schema_version = {PERSON_STORAGE_USAGE_SCHEMA_VERSION}),
                team_id TEXT NOT NULL, person_id TEXT NOT NULL,
                side TEXT NOT NULL CHECK (side IN ('gateway', 'manager')),
                bytes_json TEXT NOT NULL, total_bytes BIGINT NOT NULL, measured_at TEXT NOT NULL,
                announced_step_bytes BIGINT NOT NULL DEFAULT 0, announcements INTEGER NOT NULL DEFAULT 0,
                PRIMARY KEY (team_id, person_id, side)
            )""")
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{PERSON_STORAGE_USAGE_TABLE}_side "
                f"ON {PERSON_STORAGE_USAGE_TABLE}(team_id, side, measured_at)"
            )
            conn.execute(f"""CREATE TABLE IF NOT EXISTS {TEAM_STORAGE_USAGE_TABLE} (
                schema_version INTEGER NOT NULL CHECK (schema_version = {TEAM_STORAGE_USAGE_SCHEMA_VERSION}),
                team_id TEXT NOT NULL PRIMARY KEY,
                bytes_json TEXT NOT NULL, total_bytes BIGINT NOT NULL, measured_at TEXT NOT NULL,
                announced_step_bytes BIGINT NOT NULL DEFAULT 0, announcements INTEGER NOT NULL DEFAULT 0
            )""")
            conn.commit()

    def _connect(self) -> Any:
        if self.settings.postgres_dsn:
            return connect_postgres(self.settings.postgres_dsn)
        # A usage counter written with each task; in an agent process it is
        # flushed before the agent's next send (storage.sqlite_connection,
        # "Flushing before sending").
        return connect_sqlite(str(self.settings.sqlite_path), row_factory=sqlite3.Row, defer_flush=True)

    def record_side(
        self, team_id: str, side: StorageSide, usage: Mapping[str, Mapping[str, int]], *, measured_at: datetime,
        retain_people: Iterable[str] = (),
    ) -> None:
        """Replace this side's rows with ``usage`` (person id -> bytes by kind), in one transaction.

        Rows outside ``usage`` and ``retain_people`` are deleted. Retained
        rows are not refreshed: their bytes, measurement time and announcement
        progress stay exactly as recorded. No row is created for an unmeasured
        person just because they are retained.
        """

        p = self.dialect.bind
        rows = [(person, _checked(side, sizes)) for person, sizes in usage.items()]
        with self._connect() as conn:
            conn.begin_write()
            for person, sizes in rows:
                conn.execute(
                    f"""INSERT INTO {PERSON_STORAGE_USAGE_TABLE}
                        (schema_version, team_id, person_id, side, bytes_json, total_bytes, measured_at)
                        VALUES ({p}, {p}, {p}, {p}, {p}, {p}, {p})
                        ON CONFLICT (team_id, person_id, side) DO UPDATE SET
                        bytes_json = excluded.bytes_json, total_bytes = excluded.total_bytes,
                        measured_at = excluded.measured_at""",
                    (
                        PERSON_STORAGE_USAGE_SCHEMA_VERSION,
                        team_id,
                        person,
                        side.value,
                        json.dumps(sizes, sort_keys=True),
                        sum(sizes.values()),
                        _utc(measured_at),
                    ),
                )
            kept = sorted(set(usage) | set(retain_people))
            others = f" AND person_id NOT IN ({', '.join(p for _ in kept)})" if kept else ""
            conn.execute(
                f"DELETE FROM {PERSON_STORAGE_USAGE_TABLE} WHERE team_id={p} AND side={p}{others}",
                (team_id, side.value, *kept),
            )
            conn.commit()

    def side_usage(self, team_id: str, side: StorageSide) -> dict[str, SideUsage]:
        """This side's latest measurement of each person, by person id."""

        p = self.dialect.bind
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT person_id, bytes_json, measured_at FROM {PERSON_STORAGE_USAGE_TABLE} "
                f"WHERE team_id={p} AND side={p}",
                (team_id, side.value),
            ).fetchall()
        return {
            str(row[0]): SideUsage(
                person_id=str(row[0]),
                side=side,
                bytes_by_kind={str(kind): int(size) for kind, size in json.loads(row[1]).items()},
                measured_at=datetime.fromisoformat(str(row[2])),
            )
            for row in rows
        }

    def announcement(self, team_id: str, person_id: str) -> Announcement:
        """The highest step announced to the person and how many announcements there were; none without a row."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT announced_step_bytes, announcements FROM {PERSON_STORAGE_USAGE_TABLE} "
                f"WHERE team_id={p} AND person_id={p} AND side={p}",
                (team_id, person_id, StorageSide.GATEWAY.value),
            ).fetchone()
        return Announcement(int(row[0]), int(row[1])) if row else Announcement()

    def record_announcement(self, team_id: str, person_id: str, announcement: Announcement) -> bool:
        """Keep the person's announced step on their gateway row; False when the gateway has no row for them."""

        p = self.dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE {PERSON_STORAGE_USAGE_TABLE} SET announced_step_bytes={p}, announcements={p} "
                f"WHERE team_id={p} AND person_id={p} AND side={p}",
                (announcement.step_bytes, announcement.count, team_id, person_id, StorageSide.GATEWAY.value),
            )
            changed = int(getattr(cursor, "rowcount", 0) or 0)
            conn.commit()
        return changed > 0

    def record_team_usage(
        self, team_id: str, bytes_by_kind: Mapping[str, int], *, measured_at: datetime
    ) -> None:
        """Record the manager's latest team-owned data measurement, preserving announcement progress."""

        p = self.dialect.bind
        sizes = _checked_team(bytes_by_kind)
        with self._connect() as conn:
            conn.begin_write()
            conn.execute(
                f"""INSERT INTO {TEAM_STORAGE_USAGE_TABLE}
                    (schema_version, team_id, bytes_json, total_bytes, measured_at)
                    VALUES ({p}, {p}, {p}, {p}, {p})
                    ON CONFLICT (team_id) DO UPDATE SET
                    bytes_json = excluded.bytes_json, total_bytes = excluded.total_bytes,
                    measured_at = excluded.measured_at""",
                (
                    TEAM_STORAGE_USAGE_SCHEMA_VERSION,
                    team_id,
                    json.dumps(sizes, sort_keys=True),
                    sum(sizes.values()),
                    _utc(measured_at),
                ),
            )
            conn.commit()

    def team_usage(self, team_id: str) -> TeamUsage | None:
        """The latest team-owned stored-data measurement and announcement watermark, or None."""

        p = self.dialect.bind
        with self._connect() as conn:
            row = conn.execute(
                f"SELECT bytes_json, measured_at, announced_step_bytes, announcements "
                f"FROM {TEAM_STORAGE_USAGE_TABLE} WHERE team_id={p}",
                (team_id,),
            ).fetchone()
        if not row:
            return None
        return TeamUsage(
            team_id=team_id,
            bytes_by_kind={str(kind): int(size) for kind, size in json.loads(row[0]).items()},
            measured_at=datetime.fromisoformat(str(row[1])),
            announcement=Announcement(int(row[2]), int(row[3])),
        )

    def record_team_announcement(self, team_id: str, announcement: Announcement) -> bool:
        """Update the team-owned announced step watermark; False when no team row exists."""

        p = self.dialect.bind
        with self._connect() as conn:
            cursor = conn.execute(
                f"UPDATE {TEAM_STORAGE_USAGE_TABLE} SET announced_step_bytes={p}, announcements={p} "
                f"WHERE team_id={p}",
                (announcement.step_bytes, announcement.count, team_id),
            )
            changed = int(getattr(cursor, "rowcount", 0) or 0)
            conn.commit()
        return changed > 0


__all__ = [
    "AGENTS_WORKSPACE",
    "CHATS",
    "CONVERSATION_FILES",
    "FOLDER",
    "MEMORY_GRAPH",
    "PERSON_STORAGE_USAGE_SCHEMA_VERSION",
    "PERSON_STORAGE_USAGE_TABLE",
    "SIDE_KINDS",
    "TASKS",
    "TEAM_KINDS",
    "TEAM_KNOWLEDGE",
    "TEAM_STORAGE_USAGE_SCHEMA_VERSION",
    "TEAM_STORAGE_USAGE_TABLE",
    "TEAM_WORKSPACE",
    "UPLOADS",
    "Announcement",
    "PersonStorageUsageRepository",
    "SideUsage",
    "StorageSide",
    "TeamUsage",
]
