"""Find PostgreSQL test cases that the PostgreSQL CI job would miss or hermetic profiles would run.

Two checks run at pytest collection time through ``tests/conftest.py``:
1. A case parametrized with a plain ``"postgres"``/``"postgresql"`` backend value
   must carry the ``postgres`` marker so ``-m postgres`` selects it.
2. A test function or class method that reads a PostgreSQL test DSN environment
   variable (``LIVE_TEST_POSTGRES_DSN``, ``UA_TEST_POSTGRES_DSN``,
   ``POSTGRES_TEST_DSN``, or ``TEST_POSTGRES_DSN``) directly, via a module-level
   variable, or via same-file helpers (including helpers inside module-level
   ``if``/``try`` blocks), ``self``/``cls`` methods (including same-file base
   classes), or pytest fixtures (including ``fixture(name=...)`` and
   ``usefixtures``) must carry both ``live`` and ``postgres`` markers so
   hermetic profiles never execute it when a DSN is set and ``postgres-live``
   always selects it. Tests that only set or clear the variable via
   ``monkeypatch`` and SQLite-parametrized cases of dual-backend tests are
   exempt. Cross-file shared support modules and ``autouse=True`` fixtures are
   outside this same-file static guard.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import Any

POSTGRES_BACKEND_VALUES = frozenset({"postgres", "postgresql"})
SQLITE_BACKEND_VALUES = frozenset({"sqlite", "sqlite3"})
LIVE_POSTGRES_DSN_ENV = "LIVE_TEST_POSTGRES_DSN"
LIVE_POSTGRES_DSN_ENV_VARS = frozenset(
    {
        "LIVE_TEST_POSTGRES_DSN",
        "UA_TEST_POSTGRES_DSN",
        "POSTGRES_TEST_DSN",
        "TEST_POSTGRES_DSN",
    }
)

# Shrink-only exemption for existing single-marker files where every test
# reading a PostgreSQL DSN env var must still carry at least one of
# live/postgres so hermetic fast/upgrade never run it:
# - test_conversation_repository.py: off-limits memory/compaction file outside
#   this cleanup's scope; its two @pytest.mark.live PostgreSQL tests are not yet
#   selected by postgres-live (-m postgres).
# - test_terminalization_postgres.py: off-limits file outside this cleanup's
#   scope (marked @pytest.mark.postgres without @pytest.mark.live).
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

SymbolKey = tuple[str | None, str]
_DSN_READER_CACHE: dict[Path, frozenset[SymbolKey]] = {}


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
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in LIVE_POSTGRES_DSN_ENV_VARS:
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
    """Return True when ``node`` reads a PostgreSQL test DSN from ``os.environ``/``os.getenv``."""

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


def _fixture_exposed_name(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    """Return the fixture's pytest name (respecting ``fixture(name=...)``) or ``None`` if not a fixture."""

    for dec in node.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        is_fixture = (isinstance(target, ast.Name) and target.id == "fixture") or (
            isinstance(target, ast.Attribute) and target.attr == "fixture"
        )
        if not is_fixture:
            continue
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    return kw.value.value
        return node.name
    return None


def _extract_usefixtures_from_expr(expr: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(expr, (ast.List, ast.Tuple)):
        for elt in expr.elts:
            names.update(_extract_usefixtures_from_expr(elt))
        return names
    if not isinstance(expr, ast.Call):
        return names
    func = expr.func
    is_usefixtures = (isinstance(func, ast.Name) and func.id == "usefixtures") or (
        isinstance(func, ast.Attribute) and func.attr == "usefixtures"
    )
    if not is_usefixtures:
        return names
    for arg in expr.args:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            names.add(arg.value)
    return names


def _usefixtures_on_decorators(decorators: list[ast.expr]) -> set[str]:
    names: set[str] = set()
    for dec in decorators:
        names.update(_extract_usefixtures_from_expr(dec))
    return names


def _iter_module_statements(stmts: list[ast.stmt]) -> Iterable[ast.stmt]:
    """Yield module-level statements, descending into ``if``/``try``/``with`` blocks (never into defs/classes)."""

    for stmt in stmts:
        yield stmt
        if isinstance(stmt, ast.If):
            yield from _iter_module_statements(stmt.body)
            yield from _iter_module_statements(stmt.orelse)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            yield from _iter_module_statements(stmt.body)
            for handler in stmt.handlers:
                yield from _iter_module_statements(handler.body)
            yield from _iter_module_statements(stmt.orelse)
            yield from _iter_module_statements(stmt.finalbody)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _iter_module_statements(stmt.body)


def _module_usefixtures(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for stmt in _iter_module_statements(tree.body):
        if isinstance(stmt, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets):
                names.update(_extract_usefixtures_from_expr(stmt.value))
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "pytestmark"
            and stmt.value is not None
        ):
            names.update(_extract_usefixtures_from_expr(stmt.value))
    return names


def _module_dsn_bindings(tree: ast.Module) -> tuple[frozenset[str], frozenset[str]]:
    """Return ``(dsn_const_names, dsn_value_names)`` defined at module scope."""

    const_names: set[str] = set()
    value_names: set[str] = set()
    for stmt in _iter_module_statements(tree.body):
        targets: list[str] = []
        value: ast.expr | None = None
        if isinstance(stmt, ast.Assign):
            targets = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            value = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            targets = [stmt.target.id]
            value = stmt.value
        if not targets or value is None:
            continue
        if isinstance(value, ast.Constant) and isinstance(value.value, str) and value.value in LIVE_POSTGRES_DSN_ENV_VARS:
            const_names.update(targets)
            continue
        frozen_consts = frozenset(const_names)
        if any(_node_reads_live_postgres_dsn(child, frozen_consts) for child in ast.walk(value)):
            value_names.update(targets)
        elif isinstance(value, ast.Name) and value.id in value_names:
            value_names.update(targets)
    return frozenset(const_names), frozenset(value_names)


def _function_param_names(node: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    args = node.args
    return {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)}


def _node_reads_module_dsn_value(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    dsn_value_names: frozenset[str],
) -> bool:
    if not dsn_value_names:
        return False
    params = _function_param_names(node)
    local_assigned: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
            local_assigned.add(child.id)
    unshadowed = dsn_value_names - params - local_assigned
    if not unshadowed:
        return False
    return any(
        isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load) and child.id in unshadowed
        for child in ast.walk(node)
    )


def _ancestor_classes(
    class_name: str | None,
    class_bases: dict[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """Return ``class_name`` followed by all same-file transitive base class names."""

    if class_name is None:
        return ()
    ordered: list[str] = []
    seen: set[str] = set()
    stack = [class_name]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        ordered.append(current)
        for base in reversed(class_bases.get(current, ())):
            if base in class_bases and base not in seen:
                stack.append(base)
    return tuple(ordered)


def _called_symbol_keys(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    class_name: str | None,
    class_bases: dict[str, tuple[str, ...]],
) -> set[SymbolKey]:
    called: set[SymbolKey] = set()
    ancestors = _ancestor_classes(class_name, class_bases)
    for child in ast.walk(node):
        if not isinstance(child, ast.Call):
            continue
        func = child.func
        if isinstance(func, ast.Name):
            called.add((None, func.id))
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if class_name is not None and func.value.id in {"self", "cls", class_name}:
                for anc in ancestors:
                    called.add((anc, func.attr))
            else:
                called.add((func.value.id, func.attr))
    return called


def _collect_scoped_symbols(
    tree: ast.Module,
) -> tuple[
    dict[SymbolKey, ast.FunctionDef | ast.AsyncFunctionDef],
    dict[SymbolKey, str],
    dict[SymbolKey, set[str]],
    dict[str, tuple[str, ...]],
]:
    """Collect module-level functions (including inside if/try/with) and class methods."""

    symbols: dict[SymbolKey, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    fixtures: dict[SymbolKey, str] = {}
    usefixtures: dict[SymbolKey, set[str]] = {}
    class_bases: dict[str, tuple[str, ...]] = {}
    mod_usefixtures = _module_usefixtures(tree)

    for stmt in _iter_module_statements(tree.body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            key: SymbolKey = (None, stmt.name)
            symbols[key] = stmt
            exposed = _fixture_exposed_name(stmt)
            if exposed is not None:
                fixtures[key] = exposed
            usefixtures[key] = mod_usefixtures | _usefixtures_on_decorators(stmt.decorator_list)
        elif isinstance(stmt, ast.ClassDef):
            class_bases[stmt.name] = tuple(
                base.id for base in stmt.bases if isinstance(base, ast.Name)
            )
            cls_usefixtures = mod_usefixtures | _usefixtures_on_decorators(stmt.decorator_list)
            for member in stmt.body:
                if not isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                key = (stmt.name, member.name)
                symbols[key] = member
                exposed = _fixture_exposed_name(member)
                if exposed is not None:
                    fixtures[key] = exposed
                usefixtures[key] = cls_usefixtures | _usefixtures_on_decorators(member.decorator_list)

    return symbols, fixtures, usefixtures, class_bases


def test_keys_reading_live_postgres_dsn(source: str) -> frozenset[SymbolKey]:
    """Return ``(class_name, test_name)`` keys reading a PostgreSQL test DSN directly or via same-file helpers/fixtures."""

    if not any(env_var in source for env_var in LIVE_POSTGRES_DSN_ENV_VARS):
        return frozenset()
    tree = ast.parse(source)
    dsn_consts, dsn_values = _module_dsn_bindings(tree)
    symbols, fixtures, usefixtures, class_bases = _collect_scoped_symbols(tree)

    readers: set[SymbolKey] = set()
    for key, node in symbols.items():
        direct_read = any(_node_reads_live_postgres_dsn(child, dsn_consts) for child in ast.walk(node))
        if direct_read or _node_reads_module_dsn_value(node, dsn_values):
            readers.add(key)

    if not readers:
        return frozenset()

    called_by_key = {key: _called_symbol_keys(node, key[0], class_bases) for key, node in symbols.items()}
    params_by_key = {key: _function_param_names(node) for key, node in symbols.items()}
    changed = True
    while changed:
        changed = False
        module_dsn_fixtures = {fixtures[k] for k in readers if k in fixtures and k[0] is None}
        class_dsn_fixtures: dict[str, set[str]] = {}
        for k in readers:
            if k in fixtures and k[0] is not None:
                class_dsn_fixtures.setdefault(k[0], set()).add(fixtures[k])
        for key in symbols:
            if key in readers:
                continue
            cls_name, func_name = key
            is_test_or_fixture = func_name.startswith("test_") or key in fixtures
            visible_dsn_fixtures = set(module_dsn_fixtures)
            for anc in _ancestor_classes(cls_name, class_bases):
                visible_dsn_fixtures.update(class_dsn_fixtures.get(anc, ()))
            uses_dsn_fixture = is_test_or_fixture and bool(
                (params_by_key[key] | usefixtures[key]) & visible_dsn_fixtures
            )
            if (called_by_key[key] & readers) or uses_dsn_fixture:
                readers.add(key)
                changed = True

    return frozenset(key for key in readers if key[1].startswith("test_"))


def functions_reading_live_postgres_dsn(source: str) -> frozenset[str]:
    """Return test names (``test_fn`` or ``TestCls::test_fn``) reading a PostgreSQL test DSN."""

    return frozenset(
        f"{cls_name}::{func_name}" if cls_name is not None else func_name
        for cls_name, func_name in test_keys_reading_live_postgres_dsn(source)
    )


def _cached_dsn_readers(path: Path) -> frozenset[SymbolKey]:
    resolved = path.resolve()
    cached = _DSN_READER_CACHE.get(resolved)
    if cached is not None:
        return cached
    try:
        source = resolved.read_text(encoding="utf-8")
    except OSError:
        readers: frozenset[SymbolKey] = frozenset()
    else:
        readers = test_keys_reading_live_postgres_dsn(source)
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


def _item_symbol_key(item: Any) -> SymbolKey:
    cls = getattr(item, "cls", None)
    cls_name = cls.__name__ if cls is not None else None
    if cls_name is None:
        nodeid = str(getattr(item, "nodeid", "") or "")
        parts = nodeid.split("::")
        if len(parts) >= 3:
            cls_name = parts[-2]
    originalname = getattr(item, "originalname", None)
    if isinstance(originalname, str) and originalname:
        func_name = originalname
    else:
        name = str(getattr(item, "name", "") or "")
        func_name = name.split("[", 1)[0]
    return (cls_name, func_name)


def unmarked_live_postgres_env_cases(items: Iterable[Any]) -> list[str]:
    """Node ids of tests that read a PostgreSQL test DSN without required ``live``/``postgres`` markers."""

    missing: list[str] = []
    for item in items:
        if runs_sqlite_case(item):
            continue
        path = _item_path(item)
        if path is None:
            continue
        symbol_key = _item_symbol_key(item)
        if symbol_key not in _cached_dsn_readers(path):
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
