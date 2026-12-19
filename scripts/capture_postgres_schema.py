#!/usr/bin/env python3
"""Capture and replay PostgreSQL schema initializers for in-place upgrade checks.

Usage:
    python scripts/capture_postgres_schema.py capture \\
        --tags v0.9.4 v0.9.15 \\
        --out tests/fixtures/upgrade/0.9-postgres.sql

Exports ``open_all_postgres_stores`` so both the fixture capture tool and
``tests/test_upgrade_schemas.py::test_live_postgres_upgrade_from_previous_minor_fixture``
exercise the exact same set of PostgreSQL repository and table initializers.
"""

from __future__ import annotations

import argparse
from collections import namedtuple
from contextlib import contextmanager
import importlib
import inspect
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Iterator

_REPO_ROOT = Path(__file__).resolve().parents[1]

_Col = namedtuple("Column", ["name"])

_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?\s*\((.*)\)",
    re.IGNORECASE | re.DOTALL,
)
_CREATE_TABLE_NAME = re.compile(
    r"^CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?",
    re.IGNORECASE,
)
_ALTER_ADD_COL_RE = re.compile(
    r"^ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?\s+"
    r"ADD\s+(?:COLUMN\s+)?(?:IF\s+NOT\s+EXISTS\s+)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?",
    re.IGNORECASE,
)
_CREATE_INDEX_RE = re.compile(
    r"^CREATE\s+(?:UNIQUE\s+)?INDEX\s+(?:IF\s+NOT\s+EXISTS\s+)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?\s+"
    r"ON\s+(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?",
    re.IGNORECASE,
)
_CREATE_TRIGGER_TABLE_RE = re.compile(
    r"^CREATE\s+(?:OR\s+REPLACE\s+)?TRIGGER\s+\"?[a-zA-Z_][a-zA-Z0-9_]*\"?.*?\bON\s+(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?",
    re.IGNORECASE,
)
_REFERENCES_RE = re.compile(
    r"\bREFERENCES\s+(?:public\.)?\"?([a-zA-Z_][a-zA-Z0-9_]*)\"?",
    re.IGNORECASE,
)
_DDL_PREFIXES = (
    "CREATE TABLE",
    "CREATE UNIQUE INDEX",
    "CREATE INDEX",
    "CREATE TRIGGER",
    "CREATE OR REPLACE TRIGGER",
    "CREATE VIEW",
    "CREATE OR REPLACE VIEW",
    "CREATE OR REPLACE FUNCTION",
    "CREATE FUNCTION",
    "ALTER TABLE",
)

# Storage modules that contain SQLite-only helpers, non-table utilities, or base abstractions
# rather than standalone PostgreSQL store initializers.
_SKIP_STORAGE_MODULES = frozenset(
    {
        "backends",
        "config",
        "migrations",
        "postgres_connection",
        "read_only",
        "repository_base",
        "row_codecs",
        "schema_setup",
        "sql_dialect",
        "sqlite_connection",
        "sqlite_vec_support",
        "table_columns",
    }
)


def _split_top_level(body: str) -> list[str]:
    parts: list[str] = []
    cur: list[str] = []
    depth = 0
    in_quote = False
    for ch in body:
        if ch == "'":
            in_quote = not in_quote
        elif not in_quote:
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth = max(0, depth - 1)
            elif ch == "," and depth == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def _parse_table_columns(sql: str) -> tuple[str | None, set[str]]:
    match = _CREATE_TABLE_RE.search(sql)
    if not match:
        return None, set()
    table = match.group(1).lower()
    cols: set[str] = set()
    for part in _split_top_level(match.group(2)):
        head = part.lstrip().upper()
        if not head or head.startswith(("PRIMARY ", "UNIQUE", "FOREIGN ", "CHECK", "CONSTRAINT ")):
            continue
        col_match = re.match(r'^"?([a-zA-Z_][a-zA-Z0-9_]*)"?', part.lstrip())
        if col_match:
            cols.add(col_match.group(1).lower())
    return table, cols


def _normalize_sql(sql: str) -> str:
    lines = [re.sub(r"--[^\n]*", "", ln) for ln in sql.splitlines()]
    text = " ".join(" ".join(lines).split()).strip()
    return text.rstrip(";").strip()


def _split_statements(sql: str) -> list[str]:
    stmts: list[str] = []
    buf: list[str] = []
    in_dollar = False
    in_quote = False
    i = 0
    while i < len(sql):
        if not in_quote and sql[i : i + 2] == "$$":
            in_dollar = not in_dollar
            buf.append("$$")
            i += 2
            continue
        ch = sql[i]
        if not in_dollar and ch == "'":
            in_quote = not in_quote
        if not in_dollar and not in_quote and ch == ";":
            stmt = _normalize_sql("".join(buf))
            if stmt:
                stmts.append(stmt)
            buf = []
        else:
            buf.append(ch)
        i += 1
    stmt = _normalize_sql("".join(buf))
    if stmt:
        stmts.append(stmt)
    return stmts


class _RecordingState:
    def __init__(self) -> None:
        self.recorded: list[str] = []
        self.tables_cols: dict[str, set[str]] = {}
        self.indexes_seen: set[str] = set()


class _RecordingCursor:
    def __init__(
        self,
        conn: "_RecordingConnection",
        *,
        row_factory: Any = None,
    ) -> None:
        self._conn = conn
        self._state = conn._state
        self._row_factory = row_factory or conn.row_factory
        self._rows: list[Any] = []
        self._idx = 0
        self.rowcount = 0
        self.description: Any = None

    def __enter__(self) -> "_RecordingCursor":
        return self

    def __exit__(self, *args: Any) -> None:
        pass

    def _wrap_row(self, col_names: tuple[str, ...], values: tuple[Any, ...]) -> Any:
        self.description = [_Col(c) for c in col_names]
        if self._row_factory is not None:
            return dict(zip(col_names, values))
        return values

    def execute(self, query: Any, params: Any = None) -> "_RecordingCursor":
        sql = str(query)
        self._rows = []
        self._idx = 0
        self.rowcount = 0
        for stmt in _split_statements(sql):
            upper = stmt.upper()
            if upper.startswith(_DDL_PREFIXES):
                if stmt not in self._state.recorded:
                    self._state.recorded.append(stmt)
                if upper.startswith("CREATE TABLE"):
                    tbl, cols = _parse_table_columns(stmt)
                    if tbl and tbl not in self._state.tables_cols:
                        self._state.tables_cols[tbl] = cols
                elif upper.startswith("ALTER TABLE"):
                    am = _ALTER_ADD_COL_RE.match(stmt)
                    if am:
                        self._state.tables_cols.setdefault(am.group(1).lower(), set()).add(
                            am.group(2).lower()
                        )
                elif upper.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX")):
                    im = _CREATE_INDEX_RE.match(stmt)
                    if im:
                        self._state.indexes_seen.add(im.group(1).lower())
            elif "INFORMATION_SCHEMA.COLUMNS" in upper:
                tbl = None
                if isinstance(params, (list, tuple)) and params:
                    tbl = str(params[0]).lower()
                elif isinstance(params, dict):
                    for key, value in params.items():
                        if "table" in key.lower():
                            tbl = str(value).lower()
                            break
                if tbl is None:
                    tm = re.search(r"table_name\s*=\s*'([^']+)'", stmt, re.IGNORECASE)
                    if tm:
                        tbl = tm.group(1).lower()
                cols = sorted(self._state.tables_cols.get(tbl or "", set()))
                self._rows = [self._wrap_row(("column_name",), (col,)) for col in cols]
            elif "INFORMATION_SCHEMA.TABLES" in upper or "PG_TABLES" in upper:
                if "COUNT" in upper:
                    self._rows = [self._wrap_row(("count",), (len(self._state.tables_cols),))]
                else:
                    self._rows = [
                        self._wrap_row(("table_name",), (table,))
                        for table in sorted(self._state.tables_cols)
                    ]
            elif upper.startswith("SELECT TO_REGCLASS"):
                name = None
                if isinstance(params, (list, tuple)) and params:
                    name = str(params[0]).lower().split(".")[-1]
                val = (
                    name
                    if name in self._state.tables_cols or name in self._state.indexes_seen
                    else None
                )
                self._rows = [self._wrap_row(("to_regclass",), (val,))]
            elif "PG_EXTENSION" in upper:
                self._rows = [self._wrap_row(("extname",), ("vector",))]
            elif upper.startswith("SELECT COUNT"):
                self._rows = [self._wrap_row(("count",), (0,))]
            elif upper.startswith("SELECT 1"):
                self._rows = [self._wrap_row(("?column?",), (1,))]
        return self

    def executemany(self, query: Any, params_seq: Any) -> "_RecordingCursor":
        del params_seq
        return self.execute(query)

    def fetchone(self) -> Any:
        if self._idx < len(self._rows):
            row = self._rows[self._idx]
            self._idx += 1
            return row
        return None

    def fetchall(self) -> list[Any]:
        rows = self._rows[self._idx :]
        self._idx = len(self._rows)
        return rows

    def close(self) -> None:
        pass


class _RecordingConnection:
    def __init__(self, state: _RecordingState, *args: Any, **kwargs: Any) -> None:
        del args
        self._state = state
        self.autocommit = bool(kwargs.get("autocommit", False))
        self.row_factory = kwargs.get("row_factory")
        self.closed = False

    def cursor(self, *args: Any, **kwargs: Any) -> _RecordingCursor:
        del args
        return _RecordingCursor(self, row_factory=kwargs.get("row_factory"))

    def execute(self, query: Any, params: Any = None) -> _RecordingCursor:
        return _RecordingCursor(self).execute(query, params)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    def __enter__(self) -> "_RecordingConnection":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@contextmanager
def recording_psycopg_driver() -> Iterator[_RecordingState]:
    """Temporarily replace ``psycopg.connect`` with an in-memory DDL recorder."""
    import psycopg

    state = _RecordingState()
    original_connect = psycopg.connect
    psycopg.connect = lambda *args, **kwargs: _RecordingConnection(state, *args, **kwargs)  # type: ignore[assignment]
    try:
        yield state
    finally:
        psycopg.connect = original_connect  # type: ignore[assignment]


def _kwargs_for_callable(
    fn: Any,
    *,
    pg_settings: Any,
    dsn: str,
    artifacts_dir: str,
    logger: logging.Logger,
    skip_self: bool = False,
) -> dict[str, Any]:
    sig = inspect.signature(fn)
    params = list(sig.parameters.items())
    if skip_self and params:
        params = params[1:]
    kwargs: dict[str, Any] = {}
    for pname, param in params:
        if pname in {"storage_settings", "settings", "storage"}:
            kwargs[pname] = pg_settings
        elif pname in {"dsn", "postgres_dsn"}:
            kwargs[pname] = dsn
        elif pname == "logger":
            kwargs[pname] = logger
        elif pname == "artifacts_dir":
            kwargs[pname] = artifacts_dir
        elif pname in {"embedding_dimensions", "embedding_dim"}:
            kwargs[pname] = 1536
        elif param.default is inspect.Parameter.empty:
            if "dsn" in pname:
                kwargs[pname] = dsn
            elif "storage" in pname:
                kwargs[pname] = pg_settings
            elif "path" in pname or "dir" in pname:
                kwargs[pname] = artifacts_dir
            elif "team" in pname:
                kwargs[pname] = "team_upgrade"
            elif "owner" in pname:
                kwargs[pname] = "owner_upgrade"
    return kwargs


def open_all_postgres_stores(
    dsn: str,
    *,
    artifacts_dir: str,
    logger: logging.Logger | None = None,
    strict: bool = True,
    storage_dir: Path | None = None,
    include_capture_only_helpers: bool = False,
) -> tuple[list[str], list[str]]:
    """Open every PostgreSQL store initializer in ``storage/`` against ``dsn``.

    Returns ``(opened_names, errors)``. When ``strict=True`` (used by the live
    PostgreSQL upgrade test and hermetic initializer test), raises ``RuntimeError``
    if any store initializer fails.
    """
    from storage.config import resolve_storage_settings
    from storage.postgres_connection import connect_postgres
    from storage.sql_dialect import POSTGRES

    active_logger = logger or logging.getLogger("capture_postgres_schema")
    pg_settings = resolve_storage_settings({"backend": "postgres", "postgres": {"dsn": dsn}})
    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    resolved_storage_dir = storage_dir or (_REPO_ROOT / "storage")

    opened: list[str] = []
    errors: list[str] = []
    explicit_modules = {
        "storage.access_repository",
        "storage.access_workflow_repository",
        "storage.adapter_host_repository",
        "storage.change_ledger",
        "storage.knowledge_repository",
        "storage.memory_review_cleanup_repository",
        "storage.person_storage_usage_repository",
        "storage.pinned_memory_repository",
        "storage.schedule_occurrences",
        "storage.scheduled_run_problems",
        "storage.team_custody_repository",
    }

    # 1. Auto-discover every storage/*.py factory or Postgres/Store/Repository class
    # not covered by the explicit list below.
    for py_file in sorted(resolved_storage_dir.glob("*.py")):
        if py_file.name.startswith("__") or py_file.stem in _SKIP_STORAGE_MODULES:
            continue
        mod_name = f"storage.{py_file.stem}"
        if mod_name in explicit_modules:
            continue
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            errors.append(f"import {mod_name}: {exc}")
            continue

        called_factory = False
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if not (name.startswith("create_") and name.endswith("_repository")):
                continue
            if obj.__module__ != mod_name:
                continue
            try:
                kwargs = _kwargs_for_callable(
                    obj,
                    pg_settings=pg_settings,
                    dsn=dsn,
                    artifacts_dir=artifacts_dir,
                    logger=active_logger,
                )
                obj(**kwargs)
                opened.append(f"{mod_name}.{name}")
                called_factory = True
            except Exception as exc:
                errors.append(f"{mod_name}.{name}: {exc}")

        if called_factory:
            continue

        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ != mod_name or inspect.isabstract(cls):
                continue
            if name.startswith("Sqlite"):
                continue
            if not (name.startswith("Postgres") or name.endswith(("Repository", "Store"))):
                continue
            sig = inspect.signature(cls.__init__)
            param_names = set(sig.parameters) - {"self"}
            if not (param_names & {"storage_settings", "settings", "storage", "dsn", "postgres_dsn"}):
                continue
            try:
                kwargs = _kwargs_for_callable(
                    cls.__init__,
                    pg_settings=pg_settings,
                    dsn=dsn,
                    artifacts_dir=artifacts_dir,
                    logger=active_logger,
                    skip_self=True,
                )
                cls(**kwargs)
                opened.append(f"{mod_name}.{name}")
            except Exception as exc:
                errors.append(f"{mod_name}.{name}: {exc}")

    # 2. Explicit PostgreSQL repositories without a create_*_repository factory
    # (plus adapter_host_repository, which has a historical v0.9 import-order dependency).
    explicit_calls: list[tuple[str, str]] = [
        ("storage.access_repository", "AccessRepository"),
        ("storage.access_workflow_repository", "AccessWorkflowRepository"),
        ("storage.adapter_host_repository", "create_adapter_host_repository"),
        ("storage.knowledge_repository", "PostgresKnowledgeRepository"),
        ("storage.pinned_memory_repository", "PostgresPinnedMemoryRepository"),
        ("storage.team_custody_repository", "TeamCustodyRepository"),
        ("storage.scheduled_run_problems", "ScheduledRunProblems"),
        ("storage.person_storage_usage_repository", "PersonStorageUsageRepository"),
        ("storage.memory_review_cleanup_repository", "MemoryReviewCleanupRepository"),
    ]

    for mod_name, attr in explicit_calls:
        if mod_name == "storage.adapter_host_repository":
            try:
                importlib.import_module("ua_kernel.adapter_host.domain")
            except ModuleNotFoundError:
                pass
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            if strict:
                errors.append(f"missing module {mod_name}")
            continue
        except Exception as exc:
            errors.append(f"import {mod_name}: {exc}")
            continue
        fn = getattr(mod, attr, None)
        if fn is None:
            if strict:
                errors.append(f"missing {mod_name}.{attr}")
            continue
        try:
            is_fn = inspect.isfunction(fn)
            kwargs = _kwargs_for_callable(
                fn if is_fn else fn.__init__,
                pg_settings=pg_settings,
                dsn=dsn,
                artifacts_dir=artifacts_dir,
                logger=active_logger,
                skip_self=not is_fn,
            )
            inst = fn(**kwargs)
            if attr == "MemoryReviewCleanupRepository" and hasattr(inst, "transaction"):
                with inst.transaction():
                    pass
            opened.append(f"{mod_name}.{attr}")
        except Exception as exc:
            errors.append(f"explicit {mod_name}.{attr}: {exc}")

    # 3. Standalone table initializers (not backed by a repository class).
    try:
        from storage.change_ledger_schema import ensure_ledger_tables

        with connect_postgres(dsn) as conn:
            ensure_ledger_tables(conn, POSTGRES)
            conn.commit()
        opened.append("storage.change_ledger_schema.ensure_ledger_tables")
    except ModuleNotFoundError:
        if strict:
            errors.append("missing module storage.change_ledger_schema")
    except Exception as exc:
        errors.append(f"storage.change_ledger_schema.ensure_ledger_tables: {exc}")

    try:
        from storage.operation_outcomes import ensure_outcome_table

        with connect_postgres(dsn) as conn:
            ensure_outcome_table(conn)
            conn.commit()
        opened.append("storage.operation_outcomes.ensure_outcome_table")
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        errors.append(f"storage.operation_outcomes.ensure_outcome_table: {exc}")

    try:
        from storage.protocol1_replay_ledger import ensure_replay_ledger_table

        with connect_postgres(dsn) as conn:
            ensure_replay_ledger_table(conn, POSTGRES)
            conn.commit()
        opened.append("storage.protocol1_replay_ledger.ensure_replay_ledger_table")
    except ModuleNotFoundError:
        pass
    except Exception as exc:
        errors.append(f"storage.protocol1_replay_ledger.ensure_replay_ledger_table: {exc}")

    # 4. Lazy archive table in durable_owner_scope_repository (idempotent DDL).
    try:
        from storage import durable_owner_scope_repository

        for _name, cls in inspect.getmembers(durable_owner_scope_repository, inspect.isclass):
            if hasattr(cls, "_ensure_archive_schema"):
                with connect_postgres(dsn) as conn:
                    cls._ensure_archive_schema(conn)
                    conn.commit()
                opened.append("storage.durable_owner_scope_repository._ensure_archive_schema")
                break
    except Exception as exc:
        errors.append(f"durable_owner_scope_archive: {exc}")

    # 5. Capture-only helper for retired_task_runtime (created lazily during offline repair).
    if include_capture_only_helpers:
        try:
            from storage import runtime_snapshot_maintenance

            if hasattr(runtime_snapshot_maintenance, "retire_runtime_snapshots"):
                orig_unsupported = runtime_snapshot_maintenance._unsupported_rows
                runtime_snapshot_maintenance._unsupported_rows = lambda _c, _t, **_k: [
                    {
                        "owner_agent_id": "cap",
                        "owner_agent_name": "cap",
                        "team_id": "team_cap",
                        "owner_named_agent_type": "TeamLead",
                        "runtime_state_json": "{}",
                        "updated_at": "2026-01-01T00:00:00Z",
                    }
                ]
                try:
                    runtime_snapshot_maintenance.retire_runtime_snapshots(
                        pg_settings,
                        team_id="team_cap",
                        owner_agent_ids=["cap"],
                        reason="capture",
                    )
                except Exception:
                    # Verification SELECT on empty fake cursor may raise after CREATE TABLE is recorded.
                    pass
                finally:
                    runtime_snapshot_maintenance._unsupported_rows = orig_unsupported
                opened.append("storage.runtime_snapshot_maintenance.retired_task_runtime")
        except Exception as exc:
            errors.append(f"retired_task_runtime: {exc}")

    if strict and errors:
        raise RuntimeError(
            "PostgreSQL store initialization failed:\n" + "\n".join(f"  - {err}" for err in errors)
        )
    return opened, errors


def _toposort_tables(tables: dict[str, str]) -> list[str]:
    """Order CREATE TABLE statements so every REFERENCES target appears before its referrer."""
    deps: dict[str, set[str]] = {}
    for tname, sql in tables.items():
        refs = {
            ref.lower()
            for ref in _REFERENCES_RE.findall(sql)
            if ref.lower() != tname and ref.lower() in tables
        }
        deps[tname] = refs

    ordered: list[str] = []
    remaining = dict(deps)
    while remaining:
        ready = sorted(t for t, reqs in remaining.items() if not reqs)
        if not ready:
            # Break any cycle deterministically by alphabetical name.
            ready = [sorted(remaining)[0]]
        for t in ready:
            ordered.append(t)
            del remaining[t]
        for reqs in remaining.values():
            reqs.difference_update(ready)
    return ordered


def merge_oldest_first(captures: list[tuple[str, list[str]]]) -> list[str]:
    """Keep the oldest CREATE TABLE for each table together with that same release's
    ALTER TABLE ADD COLUMN, CREATE INDEX, and CREATE TRIGGER statements, ordered so
    foreign-key targets precede referencing tables."""
    tables: dict[str, str] = {}
    table_source: dict[str, str] = {}
    table_alters: dict[str, list[str]] = {}
    indexes: dict[str, str] = {}
    other: list[str] = []

    for release, stmts in captures:
        # First pass for this release: record any newly introduced tables.
        for stmt in stmts:
            if stmt.upper().startswith("CREATE TABLE"):
                match = _CREATE_TABLE_NAME.match(stmt)
                if not match:
                    continue
                tname = match.group(1).lower()
                if tname not in tables:
                    tables[tname] = stmt
                    table_source[tname] = release

        # Second pass: keep alters, indexes, and triggers only from the oldest release
        # that owns each table (mirroring scripts/upgrade_schema_fixture.py merge).
        for stmt in stmts:
            upper = stmt.upper()
            if upper.startswith("ALTER TABLE"):
                match = _ALTER_ADD_COL_RE.match(stmt)
                if not match:
                    continue
                tname = match.group(1).lower()
                if table_source.get(tname) == release:
                    existing = table_alters.setdefault(tname, [])
                    if stmt not in existing:
                        existing.append(stmt)
            elif upper.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX")):
                match = _CREATE_INDEX_RE.match(stmt)
                if not match:
                    continue
                iname = match.group(1).lower()
                tname = match.group(2).lower()
                if table_source.get(tname) == release and iname not in indexes:
                    indexes[iname] = stmt
            elif upper.startswith(("CREATE TRIGGER", "CREATE OR REPLACE TRIGGER")):
                match = _CREATE_TRIGGER_TABLE_RE.match(stmt)
                tname = match.group(1).lower() if match else None
                if (tname is None or table_source.get(tname) == release) and stmt not in other:
                    other.append(stmt)
            elif upper.startswith(
                (
                    "CREATE VIEW",
                    "CREATE OR REPLACE VIEW",
                    "CREATE OR REPLACE FUNCTION",
                    "CREATE FUNCTION",
                )
            ):
                if stmt not in other:
                    other.append(stmt)

    merged: list[str] = []
    for tname in _toposort_tables(tables):
        merged.append(tables[tname] + ";")
        for alt in table_alters.get(tname, []):
            merged.append(alt + ";")
    for iname in sorted(indexes):
        merged.append(indexes[iname] + ";")
    for stmt in other:
        merged.append(stmt + ";")
    return merged


def _capture_checkout_in_subprocess(tag_dir: Path, out_json: Path) -> dict[str, Any]:
    """Run ``open_all_postgres_stores`` inside an isolated subprocess against ``tag_dir``."""
    this_file = str(Path(__file__).resolve())
    helper_code = f"""
import importlib.util, json, logging, sys
from pathlib import Path

tag_dir = Path(sys.argv[1])
out_path = Path(sys.argv[2])
sys.path.insert(0, str(tag_dir))

spec = importlib.util.spec_from_file_location("_ua_capture_pg", {this_file!r})
assert spec is not None and spec.loader is not None
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

dsn = "postgresql://postgres:postgres@127.0.0.1:5432/ua_capture"
with mod.recording_psycopg_driver() as state:
    opened, errors = mod.open_all_postgres_stores(
        dsn,
        artifacts_dir=str(tag_dir / "_tmp_artifacts"),
        logger=logging.getLogger("capture"),
        strict=False,
        storage_dir=tag_dir / "storage",
        include_capture_only_helpers=True,
    )
out_path.write_text(
    json.dumps(
        {{
            "recorded": state.recorded,
            "tables": sorted(state.tables_cols.keys()),
            "opened": opened,
            "errors": errors,
        }},
        indent=2,
    ),
    encoding="utf-8",
)
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(helper_code)
        driver_path = Path(tmp.name)
    try:
        env = dict(os.environ, LITELLM_LOCAL_MODEL_COST_MAP="true")
        res = subprocess.run(
            [sys.executable, str(driver_path), str(tag_dir), str(out_json)],
            env=env,
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"Capture subprocess failed for {tag_dir.name}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))
    finally:
        driver_path.unlink(missing_ok=True)


def capture_tags(
    tags: list[str],
    out_fixture: Path,
    *,
    repo: Path = _REPO_ROOT,
    allow_errors: bool = False,
) -> list[str]:
    """Archive each git tag oldest-first, record its PostgreSQL DDL, and write ``out_fixture``."""
    captures: list[tuple[str, list[str]]] = []
    all_errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="ua-pg-capture-") as td:
        work = Path(td)
        for tag in tags:
            tag_dir = work / tag
            tag_dir.mkdir(parents=True, exist_ok=True)
            archive = subprocess.run(
                ["git", "-C", str(repo), "archive", tag],
                capture_output=True,
                check=True,
            )
            subprocess.run(["tar", "-x", "-C", str(tag_dir)], input=archive.stdout, check=True)
            out_json = work / f"capture_{tag}.json"
            data = _capture_checkout_in_subprocess(tag_dir, out_json)
            tag_errors = list(data.get("errors") or [])
            print(
                f"{tag}: {len(data['tables'])} tables, {len(data['recorded'])} DDL statements, {len(tag_errors)} errors",
                file=sys.stderr,
            )
            for err in tag_errors:
                print(f"  [{tag}] ERROR: {err}", file=sys.stderr)
                all_errors.append(f"[{tag}] {err}")
            captures.append((tag, data["recorded"]))

    if all_errors and not allow_errors:
        raise RuntimeError(
            f"Capture encountered {len(all_errors)} store error(s) (pass --allow-errors to ignore):\n"
            + "\n".join(f"  - {err}" for err in all_errors)
        )

    merged = merge_oldest_first(captures)
    tag_list = " and ".join(tags)
    header = (
        "-- Oldest form of every PostgreSQL table, index, and trigger the previous minor\n"
        "-- releases created, with the columns each release added when its stores opened,\n"
        "-- for in-place PostgreSQL upgrade verification (scripts/run_tests.sh upgrade-postgres,\n"
        "-- tests/test_upgrade_schemas.py, and CI postgres-live).\n"
        f"-- Captured from real git tags {tag_list} by scripts/capture_postgres_schema.py\n"
        "-- executing every PostgreSQL repository initializer and merged oldest-first.\n"
    )
    out_fixture.write_text(header + "\n".join(merged) + "\n", encoding="utf-8")
    return merged


def _prepare_operator_script_process() -> None:
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    from runtime_wiring import wire_operator_script_ports

    wire_operator_script_ports()


def main(argv: list[str] | None = None) -> int:
    _prepare_operator_script_process()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture", help="capture PostgreSQL DDL from git tags oldest-first")
    cap.add_argument("--tags", nargs="+", required=True, help="git tags ordered oldest-first (e.g. v0.9.4 v0.9.15)")
    cap.add_argument("--out", type=Path, required=True, help="output SQL fixture path")
    cap.add_argument(
        "--allow-errors",
        action="store_true",
        help="write fixture even if some store initializers failed during capture",
    )
    args = parser.parse_args(argv)
    if args.command == "capture":
        try:
            merged = capture_tags(list(args.tags), args.out, allow_errors=bool(args.allow_errors))
        except RuntimeError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        print(f"Wrote {len(merged)} statements to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
