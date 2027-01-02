"""Shared SQLite connection configuration for repository-owned stores.

Repositories ask for one short-lived connection per call, from several processes
(gateway, manager, workers, broker) against the same database file. Some SQLite
behaviors make that pattern slow or block callers:

- A new connection reads and parses the file's whole schema before its first
  statement. The manager database has over 500 tables and indexes, so an open
  cost about 1.3 ms of CPU, against 4 microseconds for a query on a connection
  already open, and one chat message made the team lead open over 200. So,
  like the PostgreSQL connections, a caller gets a ``SqliteConnection`` of its
  own, and closing it keeps the connection underneath for the process's next
  open of the same file (``_keep_idle``, at most ``IDLE_CONNECTIONS`` in all).
  The closed object never works again, whoever uses the connection next. Open
  cursors are closed first, so an idle connection holds no read snapshot or
  lock. The connection is really closed instead when its block failed, a
  transaction was left open, a statement changed a connection setting, or the
  file at that path is no longer the one it opened.

- When the last open connection to a file closes, SQLite by default
  checkpoints the whole write-ahead log (WAL) into the database and deletes it
  while holding an exclusive lock. With per-call connections almost every
  close can be "the last", so any process opening a connection at that moment
  waits for the whole checkpoint. File connections therefore turn that off
  (``SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE``): the WAL stays on disk, commits keep
  checkpointing it as usual (automatic checkpoints, which never stop readers),
  and ``journal_size_limit`` shrinks the file after a checkpoint resets it.
- WAL mode is stored in the database file header, so it only has to be switched
  on once per file. Every connection only asks for the current mode (a read
  that waits for locks at most ``busy_timeout``); only a file that is not in WAL
  yet runs the switch and its bounded retry for the first-open race.

- Each process keeps one idle connection open to every database file it uses
  (``_hold_open``, at most ``HELD_OPEN_DATABASES`` files). When a process opens
  a file in WAL mode while it has no other connection to it, SQLite first
  rebuilds its index of the WAL by reading the whole WAL. With per-call
  connections that happened on nearly every open. On an NFS-mounted instance
  (owner's measurement, 2026-10-02) the client also drops its cached copy of
  a file another write changed, so each of those opens read the WAL over the
  network again: with a writer active, opens took a median 6.5 ms, and one
  waited 30 seconds; with one connection held open the slowest of 30 took
  2.3 ms. A held connection runs no transaction, so it holds no lock and does
  not stop checkpoints.

- Startup preparation (``prepare_sqlite_database``) runs alone on each launch,
  before several processes open the file. The first connection to a new file
  switches it to WAL, and the first write then creates the WAL. Both hold
  SQLite's locks across several disk flushes, and the other processes' first
  statement waits only one ``busy_timeout``. On a slow disk (one flush taking
  about 0.6 s or more) several services opening the new manager database at
  the same moment failed with "database is locked", and the launcher stopped
  every service. The headless launcher therefore prepares the shared manager
  database before it starts any service (``docker.launch_headless``). It also
  commits a harmless header write on later starts, since an interrupted
  transaction can leave WAL mode and uncommitted WAL frames without preparing
  the next write. Each connection also sets ``synchronous=NORMAL`` before the
  switch, which saves
  one of its flushes.
- Every connection then commits with ``synchronous=FULL`` (``SQLITE_SYNCHRONOUS``):
  a commit reaches the disk before it returns. Stores record a message before
  it is published and admit work before its delivery is acknowledged, so a
  commit that a power loss could undo would lose work that NATS already
  treated as stored or delivered. ``NORMAL`` in WAL mode can lose the last
  commits on power loss (a crashed process loses none). The setting is per
  connection, and the task history path is a setting, so it applies to every
  database this module opens rather than to one file name; the broker's
  credential catalog opens its file itself and applies the same setup
  (``configure_sqlite_connection``). On macOS a plain
  flush can stay in the drive's cache, so connections there also set
  ``fullfsync`` and ``checkpoint_fullfsync``.
- Flushing before sending (decision 82, refining 75). A trivial agent task made
  31 commits between receiving its task and publishing its reply (task
  snapshots and history, the outbox's steps, conversation, agent status), and
  a per-call connection's first flush also flushes the folder: about 62 disk
  flushes, 0.3 s per task on a local container disk, and "database is locked"
  for other writers on a disk that takes 0.6 s per flush. Only the moment
  something leaves the process needs those records on the disk. So an agent
  process (``defer_flushes_until_sent``, called by ``strands_main``) lets the
  stores that opt in (``connect_sqlite(defer_flush=True)``: the agent's task
  runtime, conversation, agent status and storage usage records) commit with
  ``NORMAL`` and note their file; its transport calls
  ``flush_unflushed_commits`` before every NATS publish and every
  acknowledgement or ending of a message (``custom_transport.send_barrier``),
  and the agent flushes once more when it exits. A pause whose every interrupt
  waits locally (an access request, a staged tool setup run or a timed wait)
  sends no requester message, so it is the one non-sending state that also
  flushes: ``task_steering_runtime.send_interrupt_request_for_result`` flushes
  once through the send barrier after ``WAITING`` is saved
  (``custom_agents.commit_flushes.flush_local_pause_commits``), so the saved
  wait records and ``WAITING`` state survive an immediate power loss (such a
  pause can last hours). Flushing a database's WAL file
  makes every commit written to it so far durable, whichever connection or
  process wrote it, so a power loss leaves the state the agent had when it last
  sent something: the state a crash at that moment leaves, which recovery
  already handles. Every other process, and every other store, keeps ``FULL``.
  Work outside NATS (a tool's web call during a turn) is not ordered after the
  flush; a crash re-runs an interrupted turn in either mode.
- Schema setup (``CREATE ... IF NOT EXISTS``, ``ALTER TABLE ... ADD COLUMN``)
  run outside a transaction commits without a flush, in every process. Each
  such statement is its own commit, stores run several when they first open,
  and they re-run at every start: with ``FULL`` an agent's first task flushed
  the disk about ten times for tables other stores created on first use, and
  services starting together on a slow disk waited on each other's flushes.
  A later flushed commit to the file makes them durable as well.
- A commit or flush slower than ``SLOW_SQLITE_OPERATION_SECONDS`` is logged
  (``sqlite_commit_slow``, ``sqlite_flush_slow``): with ``FULL`` the disk
  flush happens inside the commit while the file's write lock is held, so a
  slow disk shows here before writers start failing with "database is locked".
- While several processes create their tables at once, a statement can fail
  with "database schema has changed": SQLite retries only once when the schema
  changes while a statement is prepared. Such a statement has not run, so it
  runs again, a bounded number of times (``_execute_with_schema_retry``).

An open, statement, commit or flush that takes longer than
``SLOW_SQLITE_OPERATION_SECONDS`` is logged as a warning (``sqlite_open_slow``,
``sqlite_statement_slow``, ``sqlite_commit_slow``, ``sqlite_flush_slow``) with
the database, the thread, the process and the statement's first words, never
its values. A gateway froze for over 20 seconds inside a connection open with
no lock timeout and no NFS timeout to explain it; these lines name the slow
database and caller the next time instead of leaving only a stack sample. Lock
failures while opening are logged the same way even when the caller passes no
logger, so a failed start names the database and the process that gave up.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import weakref
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal
from pathlib import Path

from .sql_dialect import SQLITE
from .read_only import repositories_are_read_only


# Wait long enough for multi-process synchronous=FULL writer bursts on slower
# disks (e.g. 8 concurrent agent processes committing across ~0.5-0.7 s disk
# flushes) instead of failing prematurely under SQLite's non-FIFO busy polling.
# Uncontended calls pay no wait, and waits >= SLOW_SQLITE_OPERATION_SECONDS
# still log warnings.
DEFAULT_SQLITE_BUSY_TIMEOUT_MS = 30_000
# How every connection commits once the file is in WAL mode (module docstring):
# a commit is on the disk before it returns.
SQLITE_SYNCHRONOUS = "FULL"
# How a connection that defers its flush commits ("Flushing before sending" in
# the module docstring): written to the WAL file, flushed before the process
# next sends to NATS.
DEFERRED_FLUSH_SYNCHRONOUS = "NORMAL"
# Set once by an agent process (defer_flushes_until_sent); never in the gateway,
# the broker or any other process, whose stores keep SQLITE_SYNCHRONOUS.
_FLUSHES_DEFERRED = False
# Database files (real paths) with commits not yet flushed, each with a count
# that grows with every noted commit, and the files whose folder this process
# already flushed (a new WAL file's entry in its folder). One flush runs at a
# time (_FLUSH_LOCK), so a sender arriving during another sender's flush waits
# for it rather than finding nothing noted and sending first.
_UNFLUSHED: dict[str, int] = {}
_UNFLUSHED_LOCK = threading.Lock()
_FLUSH_LOCK = threading.Lock()
_FOLDER_FLUSHED: set[str] = set()
# A statement's first word that writes nothing (module helper _writes).
_NON_WRITING_STATEMENTS = frozenset(
    {"SELECT", "EXPLAIN", "BEGIN", "COMMIT", "END", "ROLLBACK", "SAVEPOINT", "RELEASE"}
)
DEFAULT_SQLITE_WAL_INIT_MAX_ATTEMPTS = 5
DEFAULT_SQLITE_WAL_INIT_RETRY_DELAY_SECONDS = 0.05
# Size the WAL file is cut back to after a checkpoint lets SQLite reuse it from
# the start. Without it a WAL that once grew (a large transaction, or a reader
# that held back checkpoints) would keep its largest size for good now that
# closing connections no longer delete it.
DEFAULT_SQLITE_WAL_SIZE_LIMIT_BYTES = 64 * 1024 * 1024
# How many database files a process keeps one idle connection open to (module
# docstring); the least recently used one is closed beyond that. Each held
# connection keeps three files open (the database, its WAL and its index).
HELD_OPEN_DATABASES = 32
_HELD_OPEN: "OrderedDict[str, sqlite3.Connection]" = OrderedDict()
_HELD_OPEN_LOCK = threading.Lock()
# Connections kept for the next open (module docstring), newest last, each with
# what an open must ask for to get it.
IDLE_CONNECTIONS = 16
_IDLE: "list[tuple[_IdleKey, sqlite3.Connection]]" = []
_IDLE_LOCK = threading.Lock()
_FORKED_AWAY: "list[tuple[_IdleKey, sqlite3.Connection]]" = []
# How many cursors a connection remembers before it forgets the ones already gone.
_REMEMBERED_CURSORS = 256
# An open or statement slower than this is logged (module docstring).
SLOW_SQLITE_OPERATION_SECONDS = 1.0
# How often a statement runs at most when SQLite reports that the schema
# changed under it, and the pause before the first rerun, doubled for each
# further one up to the cap (``_execute_with_schema_retry``). All pauses
# together stay under a quarter of a second.
SCHEMA_CHANGED_ATTEMPTS = 10
SCHEMA_CHANGED_FIRST_PAUSE_SECONDS = 0.001
SCHEMA_CHANGED_MAX_PAUSE_SECONDS = 0.05
# How much of a slow statement is logged: its first words, never its values.
_SLOW_STATEMENT_PREVIEW_CHARS = 80
_LOGGER = logging.getLogger(__name__)
# File paths already warned about a SQLite module that cannot turn off the
# checkpoint on close (one warning per file and process, not per connection).
_CHECKPOINT_ON_CLOSE_WARNED: set[str] = set()
# Bounded pages reclaimed per post-prune incremental vacuum call.
DEFAULT_INCREMENTAL_VACUUM_PAGES = 500
# Minimum free disk headroom required before running a full SQLite VACUUM:
# 2 * (db_bytes + wal_bytes) + 50 MiB, so compaction never exhausts the volume.
VACUUM_HEADROOM_SIZE_MULTIPLIER = 2
VACUUM_HEADROOM_MIN_BUFFER_BYTES = 50 * 1024 * 1024
_ALLOWED_CHECKPOINT_MODES = frozenset({"PASSIVE", "FULL", "RESTART", "TRUNCATE"})


@dataclass(frozen=True)
class SqliteCompactionResult:
    """Outcome of compacting or migrating one SQLite database file."""

    db_path: str
    mode: str
    auto_vacuum_before: int
    auto_vacuum_after: int
    before_bytes: int
    after_bytes: int
    reclaimed_bytes: int
    pages_reclaimed: int = 0
    skipped_reason: str | None = None
    duration_seconds: float = 0.0


@dataclass(frozen=True)
class _IdleKey:
    """What an open must have in common with an earlier one to reuse its connection."""

    db_path: str
    file_identity: tuple[int, int]
    synchronous_level: str
    busy_timeout_ms: int
    # A forked child must not use the connections its parent opened.
    pid: int


class SqliteConnection:
    """One caller's use of a SQLite connection: a transaction scope that also ends the use.

    Leaving ``with`` commits (or rolls back) and closes. Only the thread that
    opened it may use it, and nothing may after it is closed.
    """

    dialect = SQLITE
    OperationalError = sqlite3.OperationalError
    ProgrammingError = sqlite3.ProgrammingError
    IntegrityError = sqlite3.IntegrityError

    def __init__(
        self,
        raw: sqlite3.Connection,
        *,
        db_path: str = "",
        idle_key: _IdleKey | None = None,
        synchronous_level: str = "",
        unflushed_path: str = "",
    ) -> None:
        self._raw: sqlite3.Connection | None = raw
        self._thread = threading.get_ident()
        self._db_path = db_path
        self._idle_key = idle_key
        self.synchronous_level = synchronous_level
        self.unflushed_path = unflushed_path
        self._wrote = False
        self._changes_before = raw.total_changes
        self._cursors: list[weakref.ref[sqlite3.Cursor]] = []

    def _use(self) -> sqlite3.Connection:
        raw = self._raw
        if raw is None:
            raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
        if threading.get_ident() != self._thread:
            raise sqlite3.ProgrammingError("A SQLite connection can only be used in the thread that opened it.")
        return raw

    def _remember(self, cursor: sqlite3.Cursor) -> sqlite3.Cursor:
        if self._idle_key is not None:
            if len(self._cursors) >= _REMEMBERED_CURSORS:
                self._cursors = [reference for reference in self._cursors if reference() is not None]
            self._cursors.append(weakref.ref(cursor))
        return cursor

    @property
    def row_factory(self) -> Any:
        return self._use().row_factory

    @row_factory.setter
    def row_factory(self, factory: Any) -> None:
        self._use().row_factory = factory

    @property
    def in_transaction(self) -> bool:
        return self._use().in_transaction

    @property
    def total_changes(self) -> int:
        return self._use().total_changes - self._changes_before

    def cursor(self) -> sqlite3.Cursor:
        # What a bare cursor runs is not seen here, so assume it writes and
        # changes the connection.
        self._wrote = True
        self._idle_key = None
        return self._use().cursor()

    def begin_write(self) -> None:
        self.execute("BEGIN IMMEDIATE")

    def execute(self, sql: str, parameters: Any = (), /) -> sqlite3.Cursor:
        raw = self._use()
        started = time.perf_counter()
        if _writes(sql):
            # Noted before running: a statement that fails part way is
            # flushed for nothing, never left out (_note_unflushed).
            self._wrote = True
            if _changes_connection(sql):
                self._idle_key = None
        level = self.synchronous_level
        unflushed_setup = bool(level) and not raw.in_transaction and _is_schema_setup(sql)
        try:
            if unflushed_setup:
                # Schema setup re-runs at every start, so it needs no flush
                # (module docstring); the next flushed commit covers it.
                raw.execute(f"PRAGMA synchronous={DEFERRED_FLUSH_SYNCHRONOUS}")
            return self._remember(_execute_with_schema_retry(raw.execute, sql, parameters, db_path=self._db_path))
        finally:
            if unflushed_setup:
                raw.execute(f"PRAGMA synchronous={level}")
            _log_if_slow(self._db_path, "statement", time.perf_counter() - started, statement=str(sql))

    def executemany(self, sql: str, parameters: Any, /) -> sqlite3.Cursor:
        raw = self._use()
        self._wrote = True
        return self._remember(raw.executemany(sql, parameters))

    def executescript(self, script: str, /) -> sqlite3.Cursor:
        raw = self._use()
        self._wrote = True
        # A script can hold any statement, also ones that change the connection.
        self._idle_key = None
        return raw.executescript(script)

    def commit(self) -> None:
        raw = self._use()
        started = time.perf_counter()
        try:
            raw.commit()
        finally:
            _log_if_slow(self._db_path, "commit", time.perf_counter() - started)
        self._note_unflushed()

    def rollback(self) -> None:
        self._use().rollback()

    def close(self) -> None:
        """End this use; closing again does nothing."""

        if self._raw is None:
            return
        raw = self._use()
        # Autocommitted statements (a CREATE TABLE outside a transaction)
        # never pass through commit(), so closing notes them too.
        self._note_unflushed()
        self._raw = None
        for reference in self._cursors:
            cursor = reference()
            if cursor is not None:
                # A half-read query holds a snapshot, which keeps the WAL from being reused.
                cursor.close()
        self._cursors = []
        if self._idle_key is None or raw.in_transaction or not _keep_idle(self._idle_key, raw):
            raw.close()

    def _note_unflushed(self) -> None:
        if self.unflushed_path and (self._wrote or self.total_changes):
            _note_unflushed_commit(self.unflushed_path)

    def __enter__(self) -> SqliteConnection:
        self._use()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> Literal[False]:
        started = time.perf_counter()
        if exc_type is not None:
            self._idle_key = None  # Its state after a failure is unknown.
        try:
            # Commits (or rolls back) the transaction the block left open.
            self._use().__exit__(exc_type, exc, traceback)
            return False
        finally:
            _log_if_slow(
                self._db_path,
                "commit" if exc_type is None else "rollback",
                time.perf_counter() - started,
            )
            self.close()

    def iterate(self, query: str, params: Any = (), *, batch_size: int = 256) -> Iterator[Any]:
        """Read a query without materializing all candidate rows in Python."""

        cursor = self.execute(query, params)
        try:
            while rows := cursor.fetchmany(batch_size):
                yield from rows
        finally:
            cursor.close()


def connect_sqlite(
    db_path: str,
    *,
    logger: logging.Logger | None = None,
    row_factory: Any | None = None,
    busy_timeout_ms: int = DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
    defer_flush: bool = False,
) -> SqliteConnection:
    """Open a connection closed by its transaction context or explicit owner.

    Reusing a connection after leaving ``with`` is intentionally unsupported.
    Borrowed connections inside a larger unit of work must not enter this scope.

    ``defer_flush`` asks for "Flushing before sending" (module docstring): in
    an agent process its commits are flushed before the process next sends to
    NATS rather than inside each commit. Elsewhere it changes nothing. Only a
    store whose writes nothing outside the process relies on until the agent
    sends a message may ask for it.
    """

    normalized_timeout_ms = _normalize_busy_timeout_ms(busy_timeout_ms)
    started = time.perf_counter()
    if repositories_are_read_only():
        # Do not create a file, switch journal mode, or open a held writer.
        raw = sqlite3.connect(
            Path(db_path).resolve().as_uri() + "?mode=ro",
            uri=True,
            timeout=normalized_timeout_ms / 1000.0,
        )
        try:
            raw.row_factory = row_factory
            raw.execute("PRAGMA query_only=ON")
        except BaseException:
            raw.close()
            raise
        return SqliteConnection(raw)
    is_wal_file = _should_enable_wal(db_path)
    deferred = defer_flush and _FLUSHES_DEFERRED and is_wal_file
    level = DEFERRED_FLUSH_SYNCHRONOUS if deferred else SQLITE_SYNCHRONOUS
    unflushed_path = os.path.realpath(db_path) if deferred else ""
    idle_key = _idle_key(db_path, level, normalized_timeout_ms) if is_wal_file else None
    kept = _take_idle(idle_key) if idle_key is not None else None
    if kept is not None:
        kept.row_factory = row_factory
        return SqliteConnection(
            kept, db_path=db_path, idle_key=idle_key, synchronous_level=level, unflushed_path=unflushed_path
        )
    raw = sqlite3.connect(
        db_path,
        timeout=normalized_timeout_ms / 1000.0,
        # SqliteConnection checks the thread: a kept connection moves to the
        # thread that opens the file next.
        check_same_thread=False,
    )
    try:
        if row_factory is not None:
            raw.row_factory = row_factory
        configure_sqlite_connection(
            raw,
            db_path=db_path,
            logger=logger,
            busy_timeout_ms=normalized_timeout_ms,
            operational_error_type=sqlite3.OperationalError,
        )
        if deferred:
            raw.execute(f"PRAGMA synchronous={DEFERRED_FLUSH_SYNCHRONOUS}")
    except BaseException:
        raw.close()
        raise
    finally:
        _log_if_slow(db_path, "open", time.perf_counter() - started, logger=logger)
    if is_wal_file:
        _hold_open(db_path, logger=logger, busy_timeout_ms=normalized_timeout_ms)
        # Asked again: this open may have just created the file.
        idle_key = _idle_key(db_path, level, normalized_timeout_ms)
    return SqliteConnection(
        raw, db_path=db_path, idle_key=idle_key, synchronous_level=level, unflushed_path=unflushed_path
    )


def _idle_key(db_path: str, synchronous_level: str, busy_timeout_ms: int) -> _IdleKey | None:
    """The key for the file at this path now; None when there is none."""

    try:
        found = os.stat(db_path)
    except OSError:
        return None
    return _IdleKey(str(db_path), (found.st_dev, found.st_ino), synchronous_level, busy_timeout_ms, os.getpid())


def _take_idle(key: _IdleKey) -> sqlite3.Connection | None:
    """The newest kept connection for this file and these settings, if there is one."""

    with _IDLE_LOCK:
        for index in range(len(_IDLE) - 1, -1, -1):
            if _IDLE[index][0] == key:
                return _IDLE.pop(index)[1]
    return None


def _keep_idle(key: _IdleKey, raw: sqlite3.Connection) -> bool:
    """Keep a connection for the next open; False when its file was replaced or this is a forked child."""

    if _idle_key(key.db_path, key.synchronous_level, key.busy_timeout_ms) != key:
        return False
    with _IDLE_LOCK:
        _IDLE.append((key, raw))
        oldest = _IDLE.pop(0)[1] if len(_IDLE) > IDLE_CONNECTIONS else None
    if oldest is not None:
        oldest.close()
    return True


def _forget_idle_after_fork() -> None:
    """In a forked child, drop the parent's connections without closing them.

    SQLite connections must not cross a fork, and closing one in the child can
    release the parent's file locks.
    """

    global _IDLE_LOCK
    _IDLE_LOCK = threading.Lock()
    _FORKED_AWAY.extend(_IDLE)
    _IDLE.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_idle_after_fork)


def close_idle_connections() -> None:
    """Really close every kept connection."""

    with _IDLE_LOCK:
        kept = [raw for _key, raw in _IDLE]
        _IDLE.clear()
    for raw in kept:
        raw.close()


def _hold_open(db_path: str, *, logger: logging.Logger | None, busy_timeout_ms: int) -> None:
    """Keep one idle connection to this file open for the process's life (module docstring)."""

    key = os.path.realpath(db_path)
    with _HELD_OPEN_LOCK:
        if key in _HELD_OPEN:
            _HELD_OPEN.move_to_end(key)
            return
    # Opened outside the lock: on a stalled file system the open can wait a
    # long time, and every other open in the process takes this lock.
    # Never used for statements; any thread may close it when it is evicted.
    held = sqlite3.connect(db_path, timeout=busy_timeout_ms / 1000.0, check_same_thread=False)
    try:
        held.execute(f"PRAGMA busy_timeout = {busy_timeout_ms}")
        _keep_wal_on_close(held, db_path=db_path, logger=logger)
        # Reading the schema makes this connection map the WAL index, which
        # is what keeps later opens from rebuilding it.
        _execute_with_schema_retry(
            held.execute, "SELECT count(*) FROM sqlite_master", (), db_path=db_path, logger=logger
        ).fetchone()
    except BaseException:
        held.close()
        raise
    with _HELD_OPEN_LOCK:
        if key in _HELD_OPEN:
            # Another thread held this file meanwhile; keep theirs.
            extra, evicted = held, None
        else:
            _HELD_OPEN[key] = held
            extra = None
            evicted = _HELD_OPEN.popitem(last=False)[1] if len(_HELD_OPEN) > HELD_OPEN_DATABASES else None
    for connection in (extra, evicted):
        if connection is not None:
            connection.close()


def _execute_with_schema_retry(
    execute: Any,
    sql: str,
    parameters: Any,
    *,
    db_path: str,
    logger: logging.Logger | None = None,
) -> Any:
    """Run a statement again when SQLite reports that the schema changed under it.

    SQLite prepares a statement again when the schema changed after it was
    prepared, but it retries only once when the schema changes while the
    statement is being prepared. On a first start several processes create
    their tables at the same moment (one commit about every 2 ms was
    measured), and a process preparing its first statement, which reads the
    whole schema, failed with "database schema has changed" and stopped. A
    statement that fails this way has not run, so running it again is safe; it
    is tried at most ``SCHEMA_CHANGED_ATTEMPTS`` times with a short growing
    pause, so a burst of table creation can pass, and each retry is logged.
    """

    for attempt in range(1, SCHEMA_CHANGED_ATTEMPTS + 1):
        try:
            return execute(sql, parameters)
        except Exception as exc:  # SQLite OperationalError on schema change
            if attempt >= SCHEMA_CHANGED_ATTEMPTS or "database schema has changed" not in str(exc).lower():
                raise
            (logger or _LOGGER).warning(
                "The SQLite schema changed while a statement was prepared; running it again. "
                "event=sqlite_schema_changed_retry database=%s attempt=%s/%s pid=%s program=%s statement=%s",
                db_path or "-",
                attempt,
                SCHEMA_CHANGED_ATTEMPTS,
                os.getpid(),
                _process_label(),
                " ".join(str(sql).split())[:_SLOW_STATEMENT_PREVIEW_CHARS],
                extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "statement"},
            )
            time.sleep(min(SCHEMA_CHANGED_FIRST_PAUSE_SECONDS * 2 ** (attempt - 1), SCHEMA_CHANGED_MAX_PAUSE_SECONDS))
    raise AssertionError("The schema-change retry loop exited unexpectedly.")


def held_open_databases() -> list[str]:
    """The database files this process keeps one idle connection open to, least recently used first."""

    with _HELD_OPEN_LOCK:
        return list(_HELD_OPEN)


def close_held_open_databases() -> None:
    """Close every held and kept connection (tests, and a caller about to replace database files)."""

    close_idle_connections()
    with _HELD_OPEN_LOCK:
        held = list(_HELD_OPEN.values())
        _HELD_OPEN.clear()
    for connection in held:
        connection.close()


def _on_event_loop() -> bool:
    """Whether this thread is running an asyncio event loop (a slow call here stalls everything on it)."""

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _log_if_slow(
    db_path: str,
    operation: str,
    seconds: float,
    *,
    statement: str = "",
    logger: logging.Logger | None = None,
) -> None:
    """Log an open or statement that took longer than ``SLOW_SQLITE_OPERATION_SECONDS``."""

    if seconds < SLOW_SQLITE_OPERATION_SECONDS or not db_path:
        return
    preview = " ".join(statement.split())[:_SLOW_STATEMENT_PREVIEW_CHARS]
    (logger or _LOGGER).warning(
        "A SQLite %s was slow. event=sqlite_%s_slow database=%s seconds=%.2f thread=%s on_event_loop=%s "
        "pid=%s program=%s statement=%s",
        operation,
        operation,
        db_path,
        seconds,
        threading.current_thread().name,
        str(_on_event_loop()).lower(),
        os.getpid(),
        _process_label(),
        preview or "-",
        extra={"component": "sqlite_connection", "storage_target": db_path, "operation": operation},
    )


def _writes(sql: Any) -> bool:
    """Whether a statement may change the database; anything unrecognized counts as a write."""

    text = str(sql).lstrip()
    if not text:
        return False
    first = text.split(None, 1)[0].upper().rstrip(";")
    if first == "PRAGMA":
        return "=" in text
    return first not in _NON_WRITING_STATEMENTS


def _changes_connection(sql: Any) -> bool:
    """Whether a writing statement leaves something behind on its connection rather than in the file."""

    words = str(sql).upper().split(None, 2)[:2]
    return words[0] in {"PRAGMA", "ATTACH", "DETACH"} or (words[0] == "CREATE" and words[-1] in {"TEMP", "TEMPORARY"})


def _is_schema_setup(sql: Any) -> bool:
    """A repeatable schema statement: ``CREATE ... IF NOT EXISTS`` or ``ALTER TABLE ... ADD COLUMN``."""

    words = str(sql).upper().split(None, 8)
    if words[:1] == ["CREATE"]:
        return "IF NOT EXISTS" in " ".join(words)
    return words[:2] == ["ALTER", "TABLE"] and "ADD" in words[3:5]


def defer_flushes_until_sent() -> None:
    """Let this process's opted-in stores flush before it sends, not in each commit.

    Only an agent process calls this (``strands_main``), after its transport
    can call ``flush_unflushed_commits`` before every send and acknowledgement
    (``custom_agents.commit_flushes.flush_commits_before_sending`` does both).
    """

    global _FLUSHES_DEFERRED
    _FLUSHES_DEFERRED = True
    _LOGGER.info(
        "Agent records' SQLite commits are flushed to disk before each NATS send or acknowledgement. "
        "event=sqlite_flush_before_send pid=%s",
        os.getpid(),
    )


def flushes_deferred() -> bool:
    """Whether this process defers opted-in stores' flushes (``defer_flushes_until_sent``)."""

    return _FLUSHES_DEFERRED


def _note_unflushed_commit(path: str) -> None:
    with _UNFLUSHED_LOCK:
        _UNFLUSHED[path] = _UNFLUSHED.get(path, 0) + 1


def has_unflushed_commits() -> bool:
    """Whether any commit of this process waits for ``flush_unflushed_commits``."""

    return bool(_UNFLUSHED)


def flush_unflushed_commits(*, logger: logging.Logger | None = None) -> None:
    """Put every deferred commit of this process on the disk before the caller sends.

    Flushes each noted database's WAL file, and its folder the first time, so
    a new WAL file's entry survives too. A file stays noted until its flush
    succeeds and no commit was noted for it while that flush ran; one flush
    runs at a time, so a caller that arrives during another flush waits for
    it and then flushes what it did not cover. A failed flush raises: the
    caller must not send, so its message stays unacknowledged or its outbox
    retries (``custom_agents.commit_flushes`` then stops all sending).
    """

    with _FLUSH_LOCK:
        with _UNFLUSHED_LOCK:
            pending = dict(_UNFLUSHED)
        if not pending:
            return
        started = time.perf_counter()
        path = ""
        try:
            for path, generation in sorted(pending.items()):
                _flush_file(f"{path}-wal")
                if path not in _FOLDER_FLUSHED:
                    _flush_folder(os.path.dirname(path), logger=logger)
                    _FOLDER_FLUSHED.add(path)
                with _UNFLUSHED_LOCK:
                    if _UNFLUSHED.get(path) == generation:
                        del _UNFLUSHED[path]
        except BaseException as error:
            (logger or _LOGGER).error(
                "Could not flush SQLite commits to disk; nothing is sent until they are. "
                "event=sqlite_flush_failed database=%s error_type=%s error=%s",
                path,
                type(error).__name__,
                error,
                extra={"component": "sqlite_connection", "storage_target": path},
            )
            raise
        finally:
            _log_if_slow(
                min(pending), "flush", time.perf_counter() - started, statement=" ".join(sorted(pending)), logger=logger
            )


def _on_macos() -> bool:
    # macOS's fsync can leave data in the drive's cache; F_FULLFSYNC (and
    # SQLite's fullfsync) flushes it.
    return sys.platform == "darwin"


def _flush_descriptor(fd: int) -> None:
    if _on_macos():
        import fcntl

        try:
            # Named only on macOS, so looked up there rather than spelled out.
            fcntl.fcntl(fd, getattr(fcntl, "F_FULLFSYNC"))
            return
        except OSError:
            # Some volumes (network shares, some external disks) refuse it;
            # SQLite then falls back to fsync as well.
            pass
    os.fsync(fd)


def _flush_file(path: str) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        # No WAL file: a checkpoint already moved the commits into the
        # database file and flushed it.
        return
    try:
        _flush_descriptor(fd)
    finally:
        os.close(fd)


def _flush_folder(path: str, *, logger: logging.Logger | None = None) -> None:
    """Flush a folder's entries once; like SQLite, a folder that cannot be flushed is only reported."""

    if os.name == "nt":
        return  # Windows cannot open a folder to flush it; its file flush covers the entry.
    try:
        fd = os.open(path or ".", os.O_RDONLY)
        try:
            _flush_descriptor(fd)
        finally:
            os.close(fd)
    except OSError as error:
        (logger or _LOGGER).warning(
            "Could not flush a database folder; the database's own flush still ran. "
            "event=sqlite_folder_flush_failed folder=%s error=%s",
            path,
            error,
            extra={"component": "sqlite_connection", "storage_target": path},
        )


# A subcommand such as ``run-secure-tool-broker``. Other arguments are left
# out of log lines, because they can carry values.
_SUBCOMMAND_PATTERN = re.compile(r"[a-z][a-z0-9-]*")


def _process_label() -> str:
    """This process for log lines: its program and subcommand, e.g. ``assistant_cli.py:run-gateway``.

    Every service runs in its own process from the same few programs, so the
    subcommand is what tells the gateway from the broker in a shared log.
    """

    argv = sys.argv or [""]
    parts = [Path(argv[0]).name or "python"]
    if len(argv) > 1 and _SUBCOMMAND_PATTERN.fullmatch(argv[1]):
        parts.append(argv[1])
    return ":".join(parts)


def log_added_column(logger: logging.Logger | None, backend: str, table_name: str, column_name: str) -> None:
    """Record that an upgrade added a column a table from an earlier release lacked."""

    (logger or _LOGGER).info(
        "Added a column that a table from an earlier version lacked. "
        "event=storage_column_added backend=%s table=%s column=%s",
        backend,
        table_name,
        column_name,
    )


def sqlite_column_names(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Return SQLite column names for a repository-owned table."""

    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row[1]) for row in rows}


def ensure_sqlite_column(
    conn: sqlite3.Connection,
    table_name: str,
    column_name: str,
    column_type: str,
    *,
    logger: logging.Logger | None = None,
) -> None:
    """Add a SQLite column an earlier release's table lacks, tolerating a concurrent process that added it first.

    Stores on either backend call ``storage.table_columns.ensure_column``,
    which uses this for SQLite. Catch the connection's own ``OperationalError``
    class so custom or test SQLite drivers are handled uniformly.
    """

    if column_name in sqlite_column_names(conn, table_name):
        return
    try:
        conn.execute(f"ALTER TABLE {table_name} ADD COLUMN {column_name} {column_type}")
        log_added_column(logger, "SQLite", table_name, column_name)
    except conn.OperationalError as exc:
        message = str(exc).lower()
        if ("duplicate column" in message or "already exists" in message) and column_name in sqlite_column_names(
            conn,
            table_name,
        ):
            if logger is not None:
                logger.info(
                    "SQLite column was added concurrently during schema initialization: table=%s column=%s.",
                    table_name,
                    column_name,
                )
            return
        raise


def configure_sqlite_connection(
    conn: sqlite3.Connection,
    *,
    db_path: str = "",
    logger: logging.Logger | None = None,
    busy_timeout_ms: int = DEFAULT_SQLITE_BUSY_TIMEOUT_MS,
    operational_error_type: Any = sqlite3.OperationalError,
) -> None:
    """Apply deterministic SQLite connection PRAGMAs."""

    normalized_timeout_ms = _normalize_busy_timeout_ms(busy_timeout_ms)
    conn.execute(f"PRAGMA busy_timeout = {normalized_timeout_ms}")
    if _should_enable_wal(db_path):
        _keep_wal_on_close(conn, db_path=db_path, logger=logger)
        conn.execute(f"PRAGMA journal_size_limit = {DEFAULT_SQLITE_WAL_SIZE_LIMIT_BYTES}")
        journal_mode = _ensure_wal_mode(
            conn,
            db_path=db_path,
            logger=logger,
            busy_timeout_ms=normalized_timeout_ms,
            operational_error_type=operational_error_type,
        )
        if journal_mode.lower() != "wal":
            message = (
                f"SQLite database at {db_path!r} did not enter WAL journal mode; "
                f"SQLite reported {journal_mode!r}."
            )
            (logger or _LOGGER).error(
                message,
                extra={
                    "component": "sqlite_connection",
                    "storage_target": db_path,
                    "reported_journal_mode": journal_mode,
                },
            )
            raise RuntimeError(message)
    conn.execute(f"PRAGMA synchronous={SQLITE_SYNCHRONOUS}")
    if _on_macos():
        # macOS's fsync can leave a commit in the drive's cache (module docstring).
        conn.execute("PRAGMA fullfsync=ON")
        conn.execute("PRAGMA checkpoint_fullfsync=ON")


def prepare_sqlite_database(db_path: str, *, logger: logging.Logger | None = None) -> bool:
    """Prime a database's next write before several processes open it.

    Switches a file that is not in WAL mode yet (including a new one) to WAL,
    migrates an existing non-empty ``auto_vacuum=0`` (NONE) database to
    ``auto_vacuum=INCREMENTAL`` via a one-time headroom-checked ``VACUUM`` +
    ``wal_checkpoint(TRUNCATE)``, and makes its first write so the WAL exists
    before any service opens the file (module docstring). The write sets
    ``user_version`` to the value it already has: it writes one WAL frame and
    changes nothing the stores read. This harmless write runs on every launch:
    WAL mode and even a large WAL can survive an interrupted, uncommitted
    transaction without priming the next write. SQLite decides which
    transactions committed; file size is not evidence of that. Returns whether
    the file was prepared. Nothing is created in read-only mode or for an
    in-memory path.

    Call it only while no other process uses the file, as the headless
    launcher does before it starts the services.
    """

    if repositories_are_read_only() or not _should_enable_wal(db_path):
        return False
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=DEFAULT_SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    try:
        # First, also for a file that is already prepared: closing the only
        # connection would otherwise checkpoint and delete the WAL, and the
        # services' first write would have to create it again.
        _keep_wal_on_close(conn, db_path=db_path, logger=logger)
        conn.execute(f"PRAGMA busy_timeout = {DEFAULT_SQLITE_BUSY_TIMEOUT_MS}")
        configure_sqlite_connection(conn, db_path=db_path, logger=logger)
        _migrate_auto_vacuum_if_needed(conn, db_path=db_path, logger=logger)
        version = int(_first_cell(conn.execute("PRAGMA user_version").fetchone()) or 0)
        conn.execute(f"PRAGMA user_version = {version}")
        conn.commit()
    finally:
        conn.close()
    (logger or _LOGGER).info(
        "Prepared a SQLite database before its processes start. event=sqlite_database_prepared database=%s",
        db_path,
        extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "prepare"},
    )
    return True


def _sqlite_file_bytes(db_path: str) -> tuple[int, int]:
    """Return ``(db_bytes, wal_bytes)`` on disk (0 when absent)."""

    db_bytes = os.path.getsize(db_path) if os.path.exists(db_path) else 0
    wal_path = f"{db_path}-wal"
    wal_bytes = os.path.getsize(wal_path) if os.path.exists(wal_path) else 0
    return db_bytes, wal_bytes


@dataclass(frozen=True)
class _VacuumHeadroom:
    db_bytes: int
    wal_bytes: int
    required_bytes: int
    free_bytes: int
    sufficient: bool
    tight_path: str | None = None
    tight_free_bytes: int | None = None
    tight_required_bytes: int | None = None


def _effective_sqlite_temp_dir() -> Path:
    """Return the temporary directory SQLite uses for VACUUM rebuilds."""

    configured = os.environ.get("SQLITE_TMPDIR") or os.environ.get("TMPDIR")
    return Path(configured) if configured else Path(tempfile.gettempdir())


def _vacuum_headroom(db_path: str) -> _VacuumHeadroom:
    """Check free space on both the DB filesystem and any separate SQLite temp filesystem (F3)."""

    db_bytes, wal_bytes = _sqlite_file_bytes(db_path)
    total_bytes = db_bytes + wal_bytes
    required_bytes = VACUUM_HEADROOM_SIZE_MULTIPLIER * total_bytes + VACUUM_HEADROOM_MIN_BUFFER_BYTES
    parent = Path(db_path).parent
    target_dir = parent if parent.exists() else Path(".")
    free_bytes = int(shutil.disk_usage(target_dir).free)
    if free_bytes < required_bytes:
        return _VacuumHeadroom(
            db_bytes=db_bytes,
            wal_bytes=wal_bytes,
            required_bytes=required_bytes,
            free_bytes=free_bytes,
            sufficient=False,
            tight_path=str(target_dir),
            tight_free_bytes=free_bytes,
            tight_required_bytes=required_bytes,
        )

    tmp_dir = _effective_sqlite_temp_dir()
    db_dev: int | None = None
    tmp_dev: int | None = None
    try:
        db_dev = os.stat(target_dir).st_dev
        tmp_dev = os.stat(tmp_dir).st_dev
    except OSError:
        db_dev = None
        tmp_dev = None
    if db_dev is not None and tmp_dev is not None and tmp_dev != db_dev:
        tmp_required = total_bytes + VACUUM_HEADROOM_MIN_BUFFER_BYTES
        try:
            tmp_free = int(shutil.disk_usage(tmp_dir).free)
        except OSError:
            tmp_free = 0
        if tmp_free < tmp_required:
            return _VacuumHeadroom(
                db_bytes=db_bytes,
                wal_bytes=wal_bytes,
                required_bytes=required_bytes,
                free_bytes=free_bytes,
                sufficient=False,
                tight_path=str(tmp_dir),
                tight_free_bytes=tmp_free,
                tight_required_bytes=tmp_required,
            )

    return _VacuumHeadroom(
        db_bytes=db_bytes,
        wal_bytes=wal_bytes,
        required_bytes=required_bytes,
        free_bytes=free_bytes,
        sufficient=True,
    )


def _ensure_auto_vacuum_incremental_for_new_db(conn: sqlite3.Connection) -> None:
    """Set ``auto_vacuum=INCREMENTAL`` on a fresh 0-page file before WAL writes page 1."""

    if _first_int(conn.execute("PRAGMA auto_vacuum").fetchone()) != 0:
        return
    if _first_int(conn.execute("PRAGMA page_count").fetchone()) != 0:
        return
    conn.execute("PRAGMA auto_vacuum = INCREMENTAL")


def _run_vacuum_and_truncate(conn: sqlite3.Connection, *, db_path: str) -> tuple[int, int]:
    """Switch to ``auto_vacuum=INCREMENTAL``, ``VACUUM``, and truncate WAL so disk size shrinks."""

    conn.commit()
    conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
    conn.execute("VACUUM")
    # In WAL mode with SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, VACUUM writes the
    # compacted database into the WAL; TRUNCATE folds it back and shrinks .db.
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    return _sqlite_file_bytes(db_path)


def _migrate_auto_vacuum_if_needed(
    conn: sqlite3.Connection,
    *,
    db_path: str,
    logger: logging.Logger | None = None,
) -> bool:
    """Convert an existing non-empty ``auto_vacuum=0`` SQLite DB to INCREMENTAL once if disk headroom is safe."""

    if _first_int(conn.execute("PRAGMA auto_vacuum").fetchone()) != 0:
        return False
    if _first_int(conn.execute("PRAGMA page_count").fetchone()) <= 0:
        return False
    log = logger or _LOGGER
    headroom = _vacuum_headroom(db_path)
    db_bytes = headroom.db_bytes
    wal_bytes = headroom.wal_bytes
    if not headroom.sufficient:
        log.warning(
            "Skipped one-time SQLite auto_vacuum=INCREMENTAL migration because free disk headroom is too tight; "
            "the database will continue working normally. Free disk space and run `assistant_cli.py storage compact` "
            "when ready. event=sqlite_auto_vacuum_migration_skipped reason=insufficient_disk_headroom "
            "database=%s tight_path=%s db_bytes=%s wal_bytes=%s free_bytes=%s required_bytes=%s",
            db_path,
            headroom.tight_path,
            db_bytes,
            wal_bytes,
            headroom.tight_free_bytes,
            headroom.tight_required_bytes,
            extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "auto_vacuum_migrate"},
        )
        return False
    before_bytes = db_bytes + wal_bytes
    started = time.perf_counter()
    log.info(
        "Starting one-time SQLite auto_vacuum=INCREMENTAL migration via VACUUM. "
        "event=sqlite_auto_vacuum_migration_started database=%s before_bytes=%s db_bytes=%s wal_bytes=%s free_bytes=%s",
        db_path,
        before_bytes,
        db_bytes,
        wal_bytes,
        headroom.free_bytes,
        extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "auto_vacuum_migrate"},
    )
    try:
        after_db_bytes, after_wal_bytes = _run_vacuum_and_truncate(conn, db_path=db_path)
    except (sqlite3.OperationalError, OSError) as exc:
        if conn.in_transaction:
            try:
                conn.rollback()
            except sqlite3.Error:
                pass
        log.warning(
            "One-time SQLite auto_vacuum=INCREMENTAL migration failed; continuing startup on current auto_vacuum mode. "
            "Free disk space and run `assistant_cli.py storage compact` when ready. "
            "event=sqlite_auto_vacuum_migration_failed database=%s error=%s",
            db_path,
            exc,
            extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "auto_vacuum_migrate"},
        )
        return False
    after_bytes = after_db_bytes + after_wal_bytes
    reclaimed_bytes = max(0, before_bytes - after_bytes)
    duration = time.perf_counter() - started
    log.info(
        "Completed one-time SQLite auto_vacuum=INCREMENTAL migration. "
        "event=sqlite_auto_vacuum_migration_completed database=%s duration_seconds=%.3f "
        "before_bytes=%s after_bytes=%s reclaimed_bytes=%s auto_vacuum=%s",
        db_path,
        duration,
        before_bytes,
        after_bytes,
        reclaimed_bytes,
        _first_int(conn.execute("PRAGMA auto_vacuum").fetchone()),
        extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "auto_vacuum_migrate"},
    )
    return True


def incremental_vacuum_sqlite(
    db_path: str,
    *,
    max_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    logger: logging.Logger | None = None,
) -> int:
    """Reclaim up to ``max_pages`` freed pages on an incremental-vacuum SQLite DB without blocking readers."""

    if repositories_are_read_only() or not _should_enable_wal(db_path) or not Path(db_path).is_file():
        return 0
    pages = max(1, int(max_pages))
    log = logger or _LOGGER
    with connect_sqlite(db_path, logger=log) as conn:
        if _first_int(conn.execute("PRAGMA auto_vacuum").fetchone()) != 2:
            return 0
        freelist_before = _first_int(conn.execute("PRAGMA freelist_count").fetchone())
        if freelist_before <= 0:
            return 0
        conn.commit()
        # Consuming the cursor is required: SQLite steps one page per row fetched.
        conn.execute(f"PRAGMA incremental_vacuum({pages})").fetchall()
        conn.commit()
        # Non-blocking passive checkpoint folds truncated pages into .db when no reader pins them.
        conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchall()
        freelist_after = _first_int(conn.execute("PRAGMA freelist_count").fetchone())
    reclaimed = max(0, freelist_before - freelist_after)
    log.info(
        "Reclaimed freed SQLite pages incrementally. event=sqlite_incremental_vacuum "
        "database=%s pages_reclaimed=%s freelist_before=%s freelist_after=%s max_pages=%s",
        db_path,
        reclaimed,
        freelist_before,
        freelist_after,
        pages,
        extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "incremental_vacuum"},
    )
    return reclaimed


def compact_sqlite_database(
    db_path: str,
    *,
    full: bool = False,
    allow_full: bool = True,
    max_pages: int = DEFAULT_INCREMENTAL_VACUUM_PAGES,
    checkpoint_mode: str = "TRUNCATE",
    logger: logging.Logger | None = None,
) -> SqliteCompactionResult:
    """Compact one SQLite database file (full VACUUM + INCREMENTAL migration, or bounded incremental_vacuum)."""

    if not _should_enable_wal(db_path):
        raise ValueError(f"SQLite compaction requires a file database path, got {db_path!r}.")
    if not Path(db_path).is_file():
        raise FileNotFoundError(f"SQLite database does not exist: {db_path}")
    normalized_checkpoint = str(checkpoint_mode or "TRUNCATE").strip().upper()
    if normalized_checkpoint not in _ALLOWED_CHECKPOINT_MODES:
        raise ValueError(f"Unsupported SQLite WAL checkpoint mode: {checkpoint_mode!r}")
    pages = max(1, int(max_pages))
    log = logger or _LOGGER
    started = time.perf_counter()
    headroom = _vacuum_headroom(db_path)
    db_bytes = headroom.db_bytes
    wal_bytes = headroom.wal_bytes
    before_bytes = db_bytes + wal_bytes
    if full:
        close_held_open_databases()
    conn = sqlite3.connect(db_path, timeout=DEFAULT_SQLITE_BUSY_TIMEOUT_MS / 1000.0)
    try:
        _keep_wal_on_close(conn, db_path=db_path, logger=log)
        conn.execute(f"PRAGMA busy_timeout = {DEFAULT_SQLITE_BUSY_TIMEOUT_MS}")
        configure_sqlite_connection(conn, db_path=db_path, logger=log)
        auto_vacuum_before = _first_int(conn.execute("PRAGMA auto_vacuum").fetchone())
        page_count = _first_int(conn.execute("PRAGMA page_count").fetchone())
        needs_full = full or (auto_vacuum_before == 0 and page_count > 0)
        if needs_full:
            if not allow_full:
                return SqliteCompactionResult(
                    db_path=db_path,
                    mode="skipped",
                    auto_vacuum_before=auto_vacuum_before,
                    auto_vacuum_after=auto_vacuum_before,
                    before_bytes=before_bytes,
                    after_bytes=before_bytes,
                    reclaimed_bytes=0,
                    skipped_reason="services_running",
                    duration_seconds=time.perf_counter() - started,
                )
            if not headroom.sufficient:
                log.warning(
                    "Skipped SQLite compaction because free disk headroom is too tight. "
                    "event=sqlite_compact_skipped reason=insufficient_disk_headroom "
                    "database=%s tight_path=%s db_bytes=%s wal_bytes=%s free_bytes=%s required_bytes=%s",
                    db_path,
                    headroom.tight_path,
                    db_bytes,
                    wal_bytes,
                    headroom.tight_free_bytes,
                    headroom.tight_required_bytes,
                    extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "compact"},
                )
                return SqliteCompactionResult(
                    db_path=db_path,
                    mode="skipped",
                    auto_vacuum_before=auto_vacuum_before,
                    auto_vacuum_after=auto_vacuum_before,
                    before_bytes=before_bytes,
                    after_bytes=before_bytes,
                    reclaimed_bytes=0,
                    skipped_reason="insufficient_disk_headroom",
                    duration_seconds=time.perf_counter() - started,
                )
            close_held_open_databases()
            after_db_bytes, after_wal_bytes = _run_vacuum_and_truncate(conn, db_path=db_path)
            after_bytes = after_db_bytes + after_wal_bytes
            auto_vacuum_after = _first_int(conn.execute("PRAGMA auto_vacuum").fetchone())
            duration = time.perf_counter() - started
            reclaimed = max(0, before_bytes - after_bytes)
            log.info(
                "Compacted SQLite database with VACUUM. event=sqlite_compact_completed mode=vacuum "
                "database=%s duration_seconds=%.3f before_bytes=%s after_bytes=%s reclaimed_bytes=%s auto_vacuum=%s",
                db_path,
                duration,
                before_bytes,
                after_bytes,
                reclaimed,
                auto_vacuum_after,
                extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "compact"},
            )
            return SqliteCompactionResult(
                db_path=db_path,
                mode="vacuum",
                auto_vacuum_before=auto_vacuum_before,
                auto_vacuum_after=auto_vacuum_after,
                before_bytes=before_bytes,
                after_bytes=after_bytes,
                reclaimed_bytes=reclaimed,
                duration_seconds=duration,
            )
        freelist_before = _first_int(conn.execute("PRAGMA freelist_count").fetchone())
        if auto_vacuum_before == 2 and freelist_before > 0:
            conn.commit()
            conn.execute(f"PRAGMA incremental_vacuum({pages})").fetchall()
            conn.commit()
            conn.execute(f"PRAGMA wal_checkpoint({normalized_checkpoint})").fetchall()
            freelist_after = _first_int(conn.execute("PRAGMA freelist_count").fetchone())
            after_db_bytes, after_wal_bytes = _sqlite_file_bytes(db_path)
            after_bytes = after_db_bytes + after_wal_bytes
            duration = time.perf_counter() - started
            reclaimed = max(0, before_bytes - after_bytes)
            pages_reclaimed = max(0, freelist_before - freelist_after)
            log.info(
                "Compacted SQLite database incrementally. event=sqlite_compact_completed mode=incremental "
                "database=%s duration_seconds=%.3f pages_reclaimed=%s before_bytes=%s after_bytes=%s reclaimed_bytes=%s",
                db_path,
                duration,
                pages_reclaimed,
                before_bytes,
                after_bytes,
                reclaimed,
                extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "compact"},
            )
            return SqliteCompactionResult(
                db_path=db_path,
                mode="incremental",
                auto_vacuum_before=auto_vacuum_before,
                auto_vacuum_after=auto_vacuum_before,
                before_bytes=before_bytes,
                after_bytes=after_bytes,
                reclaimed_bytes=reclaimed,
                pages_reclaimed=pages_reclaimed,
                duration_seconds=duration,
            )
        after_db_bytes, after_wal_bytes = _sqlite_file_bytes(db_path)
        after_bytes = after_db_bytes + after_wal_bytes
        return SqliteCompactionResult(
            db_path=db_path,
            mode="noop",
            auto_vacuum_before=auto_vacuum_before,
            auto_vacuum_after=_first_int(conn.execute("PRAGMA auto_vacuum").fetchone()),
            before_bytes=before_bytes,
            after_bytes=after_bytes,
            reclaimed_bytes=max(0, before_bytes - after_bytes),
            duration_seconds=time.perf_counter() - started,
        )
    finally:
        conn.close()


def _keep_wal_on_close(
    conn: sqlite3.Connection,
    *,
    db_path: str,
    logger: logging.Logger | None,
) -> None:
    """Stop this connection's close from checkpointing and deleting the WAL.

    Closing the last connection to a file otherwise takes an exclusive lock for
    a full checkpoint, and every other process opening the file waits for it.
    """

    setconfig = getattr(conn, "setconfig", None)
    if setconfig is not None:
        setconfig(sqlite3.SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, True)
        return
    # Only a SQLite module without Connection.setconfig (Python 3.12+ has it)
    # lands here; the connection still works, it just keeps the old close.
    if logger is None or db_path in _CHECKPOINT_ON_CLOSE_WARNED:
        return
    _CHECKPOINT_ON_CLOSE_WARNED.add(db_path)
    logger.warning(
        "This SQLite module cannot keep the write-ahead log on close, so closing the last "
        "connection may briefly block other connections. event=sqlite_checkpoint_on_close_kept "
        "database=%s connection_type=%s",
        db_path,
        type(conn).__name__,
        extra={"component": "sqlite_connection", "storage_target": db_path},
    )


def _ensure_wal_mode(
    conn: sqlite3.Connection,
    *,
    db_path: str,
    logger: logging.Logger | None,
    busy_timeout_ms: int,
    operational_error_type: Any = sqlite3.OperationalError,
) -> str:
    """Return the journal mode, switching the file to WAL only when it is not yet.

    Asking for the mode needs only a read lock and waits at most one
    ``busy_timeout``; it is not retried, because a lock held that long is not
    the first-open race the switch retry exists for, and repeating the wait
    only multiplies how long the caller is blocked.
    """

    try:
        journal_mode = _first_cell(conn.execute("PRAGMA journal_mode").fetchone())
    except operational_error_type as exc:
        if _is_sqlite_lock_error(exc):
            (logger or _LOGGER).error(
                "SQLite database stayed locked while opening a connection. "
                "event=sqlite_journal_mode_check_locked database=%s busy_timeout_ms=%s pid=%s program=%s",
                db_path,
                busy_timeout_ms,
                os.getpid(),
                _process_label(),
                extra={"component": "sqlite_connection", "storage_target": db_path, "operation": "check_wal"},
            )
        raise
    if journal_mode.lower() == "wal":
        return journal_mode
    # Set auto_vacuum=INCREMENTAL on brand-new 0-page files before switching to
    # WAL, because PRAGMA journal_mode=WAL writes page 1 and freezes auto_vacuum.
    _ensure_auto_vacuum_incremental_for_new_db(conn)
    # Before the switch, so a new file's switch needs one disk flush fewer
    # while it holds the file's locks (module docstring). Not earlier: the
    # journal-mode read above is the open's first statement that waits for a
    # lock, and the one that logs it.
    conn.execute("PRAGMA synchronous=NORMAL")
    return _enable_wal_with_retry(
        conn,
        db_path=db_path,
        logger=logger,
        operational_error_type=operational_error_type,
    )


def _enable_wal_with_retry(
    conn: sqlite3.Connection,
    *,
    db_path: str,
    logger: logging.Logger | None,
    operational_error_type: Any = sqlite3.OperationalError,
    max_attempts: int = DEFAULT_SQLITE_WAL_INIT_MAX_ATTEMPTS,
    retry_delay_seconds: float = DEFAULT_SQLITE_WAL_INIT_RETRY_DELAY_SECONDS,
) -> str:
    """Enable WAL while tolerating the bounded first-open initialization race."""

    attempts = max(1, int(max_attempts))
    base_delay = max(0.0, float(retry_delay_seconds))
    for attempt in range(1, attempts + 1):
        try:
            return _first_cell(conn.execute("PRAGMA journal_mode=WAL").fetchone())
        except operational_error_type as exc:
            if not _is_sqlite_lock_error(exc):
                raise
            if attempt >= attempts:
                _log_wal_init_locked(logger, db_path=db_path, attempt=attempt, attempts=attempts)
                raise
            delay = base_delay * (2 ** (attempt - 1))
            _log_wal_init_retry(logger, db_path=db_path, attempt=attempt, attempts=attempts, delay=delay)
            if delay:
                time.sleep(delay)
    raise AssertionError("SQLite WAL initialization retry loop exited unexpectedly.")


def _log_wal_init_locked(logger: logging.Logger | None, *, db_path: str, attempt: int, attempts: int) -> None:
    (logger or _LOGGER).error(
        "SQLite WAL initialization remained locked after bounded retries. "
        "event=sqlite_wal_init_locked database=%s attempts=%s pid=%s program=%s",
        db_path,
        attempt,
        os.getpid(),
        _process_label(),
        extra={
            "component": "sqlite_connection",
            "storage_target": db_path,
            "operation": "enable_wal",
            "attempt": attempt,
            "max_attempts": attempts,
        },
    )


def _log_wal_init_retry(
    logger: logging.Logger | None,
    *,
    db_path: str,
    attempt: int,
    attempts: int,
    delay: float,
) -> None:
    (logger or _LOGGER).warning(
        "SQLite WAL initialization raced another connection; retrying. "
        "event=sqlite_wal_init_retry database=%s attempt=%s/%s delay_seconds=%.3f pid=%s program=%s",
        db_path,
        attempt,
        attempts,
        delay,
        os.getpid(),
        _process_label(),
        extra={
            "component": "sqlite_connection",
            "storage_target": db_path,
            "operation": "enable_wal",
            "attempt": attempt,
            "max_attempts": attempts,
            "retry_delay_seconds": delay,
        },
    )


def _is_sqlite_lock_error(exc: BaseException) -> bool:
    message = str(exc).strip().lower()
    return any(
        marker in message
        for marker in (
            "database is locked",
            "database table is locked",
            "database schema is locked",
        )
    )


def _normalize_busy_timeout_ms(value: int) -> int:
    try:
        timeout_ms = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"SQLite busy_timeout must be an integer millisecond value, got {value!r}.") from exc
    if timeout_ms <= 0:
        raise ValueError(f"SQLite busy_timeout must be positive, got {timeout_ms}.")
    return timeout_ms


def _should_enable_wal(db_path: str) -> bool:
    raw_path = str(db_path or "").strip()
    lowered = raw_path.lower()
    if not raw_path:
        return False
    if lowered == ":memory:":
        return False
    if lowered.startswith("file::memory:") or "mode=memory" in lowered:
        return False
    return True


def _first_cell(row: Any) -> str:
    if row is None:
        return ""
    return str(row[0])


def _first_int(row: Any) -> int:
    if row is None or row[0] is None:
        return 0
    return int(row[0])
