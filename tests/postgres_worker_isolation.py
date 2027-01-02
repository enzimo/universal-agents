"""Give each pytest-xdist worker its own PostgreSQL database when running live PG tests.

Many live PostgreSQL tests isolate themselves with per-test schemas, while a
handful reset ``public`` or run DDL against the default database. Creating one
dedicated database per xdist worker (``<base_db>_<worker>``) before test modules
are imported isolates every worker completely—including advisory locks, ``public``
schema resets, and module-level DSN reads—without altering single-process runs.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, MutableMapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

LOG = logging.getLogger(__name__)

_TEST_POSTGRES_DSN_ENV_VARS = (
    "LIVE_TEST_POSTGRES_DSN",
    "UA_TEST_POSTGRES_DSN",
    "POSTGRES_TEST_DSN",
    "TEST_POSTGRES_DSN",
)
POSTGRES_DSN_ENV_VARS = (
    *_TEST_POSTGRES_DSN_ENV_VARS,
    "POSTGRES_DSN",
)
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9_]+$")
# Fixed advisory lock key to serialize CREATE/DROP DATABASE across xdist workers
# starting at the same time (avoids concurrent template1 / pg_database conflicts).
_WORKER_DB_ADMIN_LOCK_KEY = 728391042


@dataclass(frozen=True)
class WorkerDatabaseHandle:
    admin_dsn: str
    database_name: str
    original_env: dict[str, str]


_ACTIVE_HANDLE: WorkerDatabaseHandle | None = None


def replace_database_in_dsn(dsn: str, new_database: str) -> str:
    """Return ``dsn`` targeting ``new_database`` while preserving auth, host, port, and query."""

    parts = urlsplit(dsn)
    return urlunsplit((parts.scheme, parts.netloc, f"/{new_database}", parts.query, parts.fragment))


def database_name_from_dsn(dsn: str) -> str | None:
    parts = urlsplit(dsn)
    if parts.scheme not in {"postgres", "postgresql"}:
        return None
    name = parts.path.lstrip("/")
    if not name or "/" in name:
        return None
    return name


def worker_database_name(base_database: str, worker_id: str) -> str:
    safe_worker = re.sub(r"[^A-Za-z0-9_]", "_", worker_id).lower()
    suffix = f"_{safe_worker}"
    max_base = 63 - len(suffix)
    if max_base < 1:
        raise ValueError(f"Worker id too long for PostgreSQL database identifier: {worker_id!r}")
    candidate = f"{base_database[:max_base]}{suffix}"
    if not _SAFE_IDENTIFIER.fullmatch(candidate):
        raise ValueError(f"Refusing unsafe PostgreSQL worker database identifier: {candidate!r}")
    return candidate


def should_isolate_postgres_worker(config: Any | None, environ: MutableMapping[str, str]) -> bool:
    """Only create a worker DB for actual Postgres-eligible runs, never collection or hermetic profiles."""

    if config is not None:
        option = getattr(config, "option", None)
        if getattr(option, "collectonly", False):
            return False
        markexpr = str(getattr(option, "markexpr", "") or "").lower()
        if "not postgres" in markexpr or "not live" in markexpr:
            return False
        if "nats" in markexpr and "postgres" not in markexpr:
            return False
        if markexpr and "postgres" not in markexpr and "live" not in markexpr:
            return False
        # Require either an explicit test Postgres DSN env var or an explicit postgres marker selection,
        # so an unrelated runtime POSTGRES_DSN in a developer's shell never triggers DB creation.
        has_test_dsn = any(environ.get(k, "").strip() for k in _TEST_POSTGRES_DSN_ENV_VARS)
        if not has_test_dsn and "postgres" not in markexpr:
            return False
    return True


def _default_admin_exec(admin_dsn: str, statement_kind: str, database_name: str) -> None:
    import psycopg
    from psycopg import sql

    with psycopg.connect(admin_dsn, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (_WORKER_DB_ADMIN_LOCK_KEY,))
        try:
            if statement_kind == "recreate":
                conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(database_name)))
                conn.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database_name)))
            elif statement_kind == "drop":
                conn.execute(sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(database_name)))
            else:
                raise ValueError(f"Unknown statement kind: {statement_kind}")
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", (_WORKER_DB_ADMIN_LOCK_KEY,))


def setup_worker_database(
    environ: MutableMapping[str, str] = os.environ,
    *,
    config: Any | None = None,
    admin_exec: Callable[[str, str, str], Any] = _default_admin_exec,
) -> WorkerDatabaseHandle | None:
    """Create and activate a per-worker database when running under pytest-xdist with a PG DSN."""

    global _ACTIVE_HANDLE
    worker_id = (environ.get("PYTEST_XDIST_WORKER") or "").strip()
    if not worker_id or worker_id == "master":
        return None
    if not should_isolate_postgres_worker(config, environ):
        return None

    present = {
        key: environ[key].strip()
        for key in POSTGRES_DSN_ENV_VARS
        if environ.get(key, "").strip()
    }
    if not present:
        return None

    primary_dsn = next(iter(present.values()))
    base_db = database_name_from_dsn(primary_dsn)
    if base_db is None:
        return None

    target_db = worker_database_name(base_db, worker_id)
    admin_exec(primary_dsn, "recreate", target_db)

    for key, value in present.items():
        if database_name_from_dsn(value) == base_db:
            environ[key] = replace_database_in_dsn(value, target_db)

    handle = WorkerDatabaseHandle(admin_dsn=primary_dsn, database_name=target_db, original_env=present)
    if environ is os.environ:
        _ACTIVE_HANDLE = handle
    return handle


def teardown_worker_database(
    handle: WorkerDatabaseHandle | None = None,
    *,
    environ: MutableMapping[str, str] = os.environ,
    admin_exec: Callable[[str, str, str], Any] = _default_admin_exec,
) -> None:
    """Drop the worker's temporary database and restore the original environment."""

    global _ACTIVE_HANDLE
    active = handle if handle is not None else _ACTIVE_HANDLE
    if active is None:
        return
    if active is _ACTIVE_HANDLE:
        _ACTIVE_HANDLE = None
    try:
        import sys

        mod = sys.modules.get("storage.postgres_connection")
        if mod is not None:
            mod.close_postgres_pools()
    except Exception:
        LOG.debug("Failed closing postgres pools before dropping worker database", exc_info=True)
    for key, value in active.original_env.items():
        environ[key] = value
    try:
        admin_exec(active.admin_dsn, "drop", active.database_name)
    except Exception:
        LOG.warning("Failed dropping temporary worker database %s", active.database_name, exc_info=True)
