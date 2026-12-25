"""Find PostgreSQL test cases that the PostgreSQL CI job would miss or hermetic profiles would run.

Two checks run at pytest collection time through ``tests/conftest.py``:
1. A case parametrized with a plain ``"postgres"``/``"postgresql"`` backend value
   must carry the ``postgres`` marker so ``-m postgres`` selects it.
2. A test function that reads ``LIVE_TEST_POSTGRES_DSN`` from the environment
   directly or through a same-file helper/fixture (``os.environ.get``,
   ``os.environ[...]``, or ``os.getenv``) must carry both ``live`` and
   ``postgres`` markers so hermetic profiles never execute it when
   ``LIVE_TEST_POSTGRES_DSN`` is set and ``postgres-live`` always selects it.
   Tests that only set or clear the variable via ``monkeypatch`` are exempt,
   and SQLite-parametrized cases of dual-backend tests are exempt.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import Any

POSTGRES_BACKEND_VALUES = frozenset({"postgres", "postgresql"})
SQLITE_BACKEND_VALUES = frozenset({"sqlite", "sqlite3"})
LIVE_POSTGRES_DSN_ENV = "LIVE_TEST_POSTGRES_DSN"

# Shrink-only exemption for existing single-marker files where every test
# reading LIVE_TEST_POSTGRES_DSN must still carry at least one of live/postgres
# so hermetic fast/upgrade never run it:
# - test_conversation_repository.py & test_terminalization_postgres.py: off-limits
#   memory/compaction files outside this cleanup's scope.
# - test_live_phase4_agents.py: live acceptance suite marked @pytest.mark.live;
#   its _acceptance_storage helper defaults to SQLite when DSN is unset and
#   test_live_phase4_7day_cutoff requires nats-server (not installed in postgres-live).
_SINGLE_MARKER_EXEMPT_FILES = frozenset(
    {
        "test_conversation_repository.py",
        "test_live_phase4_agents.py",
        "test_terminalization_postgres.py",
    }
)

_DSN_READER_CACHE: dict[Path, frozenset[str]] = {}


def runs_postgres_case(item: Any) -> bool:
    """True when one of the item's parameters selects the PostgreSQL backend."""

    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return False
    return any(
        isinstance(value, str) and value.lower() in POSTGRES_BACKEND_VALUES
        for value in callspec.params.values()
    )


def runs_sqlite_case(item: Any) -> bool:
    """True when one of the item's parameters selects SQLite rather than PostgreSQL."""

    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return False
    values = [value.lower() for value in callspec.params.values() if isinstance(value, str)]
    return any(v in SQLITE_BACKEND_VALUES for v in values) and not any(
        v in POSTGRES_BACKEND_VALUES for v in values
    )


def _is_dsn_expr(node: ast.AST, dsn_const_names: frozenset[str]) -> bool:
    if isinstance(node, ast.Constant) and node.value == LIVE_POSTGRES_DSN_ENV:
        return True
    return isinstance(node, ast.Name) and node.id in dsn_const_names


def _is_environ_ref(node: ast.AST) -> bool:
    if isinstance(node, ast.Name) and node.id == "environ":
        return True
    return (
        isinstance(node, ast.Attribute)
        and node.attr == "environ"
        and isinstance(node.value, ast.Name)
        and node.value.id == "os"
    )


def _node_reads_live_postgres_dsn(node: ast.AST, dsn_const_names: frozenset[str]) -> bool:
    """Return True when ``node`` reads ``LIVE_TEST_POSTGRES_DSN`` from ``os.environ``/``os.getenv``."""

    if isinstance(node, ast.Subscript):
        return (
            isinstance(node.ctx, ast.Load)
            and _is_environ_ref(node.value)
            and _is_dsn_expr(node.slice, dsn_const_names)
        )
    if not isinstance(node, ast.Call) or not node.args or not _is_dsn_expr(node.args[0], dsn_const_names):
        return False
    func = node.func
    if isinstance(func, ast.Attribute):
        if func.attr == "get" and _is_environ_ref(func.value):
            return True
        if func.attr == "getenv" and isinstance(func.value, ast.Name) and func.value.id == "os":
            return True
    if isinstance(func, ast.Name) and func.id == "getenv":
        return True
    return False


def _is_pytest_fixture(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if isinstance(target, ast.Name) and target.id == "fixture":
            return True
        if isinstance(target, ast.Attribute) and target.attr == "fixture":
            return True
    return False


def _module_dsn_constant_names(tree: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
            if stmt.value.value == LIVE_POSTGRES_DSN_ENV:
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        names.add(target.id)
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and isinstance(stmt.value, ast.Constant)
            and stmt.value.value == LIVE_POSTGRES_DSN_ENV
        ):
            names.add(stmt.target.id)
    return frozenset(names)


def _function_param_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = node.args
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _function_called_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    called: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call) and isinstance(child.func, ast.Name):
            called.add(child.func.id)
    return called


def functions_reading_live_postgres_dsn(source: str) -> frozenset[str]:
    """Return names of test functions reading ``LIVE_TEST_POSTGRES_DSN`` directly or via same-file helpers/fixtures."""

    if LIVE_POSTGRES_DSN_ENV not in source:
        return frozenset()
    tree = ast.parse(source)
    dsn_consts = _module_dsn_constant_names(tree)

    func_nodes: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
        node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    fixture_names = {node.name for node in func_nodes if _is_pytest_fixture(node)}
    readers: set[str] = {
        node.name
        for node in func_nodes
        if any(_node_reads_live_postgres_dsn(child, dsn_consts) for child in ast.walk(node))
    }

    if not readers:
        return frozenset()

    called_by_func = {node.name: _function_called_names(node) for node in func_nodes}
    params_by_func = {node.name: _function_param_names(node) for node in func_nodes}
    changed = True
    while changed:
        changed = False
        dsn_fixtures = readers & fixture_names
        for node in func_nodes:
            if node.name in readers:
                continue
            uses_dsn_fixture = (
                (node.name.startswith("test_") or node.name in fixture_names)
                and bool(params_by_func[node.name] & dsn_fixtures)
            )
            if (called_by_func[node.name] & readers) or uses_dsn_fixture:
                readers.add(node.name)
                changed = True

    return frozenset(name for name in readers if name.startswith("test_"))


def _cached_dsn_readers(path: Path) -> frozenset[str]:
    resolved = path.resolve()
    cached = _DSN_READER_CACHE.get(resolved)
    if cached is not None:
        return cached
    try:
        source = resolved.read_text(encoding="utf-8")
    except OSError:
        readers: frozenset[str] = frozenset()
    else:
        readers = functions_reading_live_postgres_dsn(source)
    _DSN_READER_CACHE[resolved] = readers
    return readers


def _item_path(item: Any) -> Path | None:
    path = getattr(item, "path", None)
    if path is not None:
        return Path(path)
    fspath = getattr(item, "fspath", None)
    if fspath is not None:
        return Path(str(fspath))
    return None


def _item_function_name(item: Any) -> str:
    originalname = getattr(item, "originalname", None)
    if isinstance(originalname, str) and originalname:
        return originalname
    name = str(getattr(item, "name", "") or "")
    return name.split("[", 1)[0]


def unmarked_live_postgres_env_cases(items: Iterable[Any]) -> list[str]:
    """Node ids of tests that read ``LIVE_TEST_POSTGRES_DSN`` without required ``live``/``postgres`` markers."""

    missing: list[str] = []
    for item in items:
        if runs_sqlite_case(item):
            continue
        path = _item_path(item)
        if path is None:
            continue
        func_name = _item_function_name(item)
        if func_name not in _cached_dsn_readers(path):
            continue
        has_live = item.get_closest_marker("live") is not None
        has_postgres = item.get_closest_marker("postgres") is not None
        if path.name in _SINGLE_MARKER_EXEMPT_FILES:
            if not (has_live or has_postgres):
                missing.append(item.nodeid)
        elif not (has_live and has_postgres):
            missing.append(item.nodeid)
    return missing


def unmarked_postgres_cases(items: Iterable[Any]) -> list[str]:
    """Node ids of PostgreSQL cases that lack their required ``postgres``/``live`` markers."""

    item_list = list(items)
    seen: set[str] = set()
    missing: list[str] = []
    for item in item_list:
        if runs_postgres_case(item) and item.get_closest_marker("postgres") is None:
            seen.add(item.nodeid)
            missing.append(item.nodeid)
    for nodeid in unmarked_live_postgres_env_cases(item_list):
        if nodeid not in seen:
            seen.add(nodeid)
            missing.append(nodeid)
    return missing
