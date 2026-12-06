from __future__ import annotations

import os
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_provider_safety import sanitize_provider_failure  # noqa: E402
from tests.postgres_marker_guard import unmarked_postgres_cases  # noqa: E402


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Refuse PostgreSQL cases that no profile would ever run (see postgres_marker_guard)."""

    missing = unmarked_postgres_cases(items)
    if missing:
        listed = "\n  ".join(missing[:20])
        raise pytest.UsageError(
            f"{len(missing)} PostgreSQL test case(s) lack the postgres marker, so the PostgreSQL CI "
            "job never selects them. Parametrize the backend with "
            "pytest.param(\"postgres\", marks=[pytest.mark.live, pytest.mark.postgres]) or reuse "
            f"tests.knowledge_support.BACKENDS:\n  {listed}"
        )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(
    item: pytest.Item,
    call: pytest.CallInfo[Any],
) -> Generator[None, None, None]:
    """Replace external-test failure reports before pytest renders credentials."""

    outcome = yield
    report = outcome.get_result()
    if (
        report.failed
        and call.excinfo is not None
        and item.get_closest_marker("external") is not None
    ):
        exc = call.excinfo.value
        detail = sanitize_provider_failure(exc, environ=os.environ)
        path, line, _domain = item.location
        report.longrepr = (
            f"{path}:{line + 1}: external test failed "
            f"({type(exc).__name__}): {detail}"
        )
        report.sections = []


@pytest.fixture(autouse=True)
def isolate_rtk_tracking_between_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep real RTK commands independent of usage-history disk writes.

    RTK records statistics after a command exits. SQLite commits on a busy
    build disk can exceed shell cancellation and execution deadlines even for
    ``printf``. Tests need the real commands and sandbox, but no usage history.
    Each RTK process gets its own in-memory database instead.
    """

    monkeypatch.setenv("RTK_DB_PATH", ":memory:")


@pytest.fixture(autouse=True)
def isolate_agent_context_between_tests():
    """Prevent one test's runtime agent from changing later tool boundaries."""

    from custom_tools.runtime_context import set_agent_ref

    set_agent_ref(None)
    try:
        yield
    finally:
        set_agent_ref(None)


@pytest.fixture(autouse=True)
def isolate_task_work_between_tests():
    """Start every test outside any task's handling (tests.task_work_support.bind_task)."""

    from custom_tools.runtime_context import _task_work

    token = _task_work.set(None)
    try:
        yield
    finally:
        _task_work.reset(token)


@pytest.fixture(autouse=True)
def isolate_task_context_keys_between_tests():
    """Keep cached identity keys aligned with each test's own environment."""
    from tests.broker_access_support import forget_task_context_keys

    forget_task_context_keys()
    try:
        yield
    finally:
        forget_task_context_keys()


@pytest.fixture(autouse=True)
def restore_process_environment_between_tests():
    """Undo process environment changes a test made outside ``monkeypatch``.

    Creating an agent writes process-wide settings such as
    ``TEAM_INSTANCE_ROOT`` into ``os.environ`` (``custom_agents.strands_team``;
    one instance per process in production). A test that creates real agents
    would otherwise make every later test resolve that instance.
    """

    saved = dict(os.environ)
    try:
        yield
    finally:
        if os.environ != saved:
            os.environ.clear()
            os.environ.update(saved)


@pytest.fixture(scope="session", autouse=True)
def share_cedar_evaluator_across_tests() -> Generator[None, None, None]:
    """Reuse one real ``ua-cedar-authorizer`` process per (binary, schema, policy).

    ``serve-access`` is stateless across requests (every call sends its own
    entities, links, principal, action, resource, context, and optional
    ``extra_policies``). Without sharing, pytest spawns and leaks hundreds of
    Rust subprocesses + reader threads via ``atexit.register(self.close)``,
    causing heavy cold-start overhead and sporadic 2s startup timeouts under
    CI CPU load. Missing binaries and custom timeouts bypass the pool so error
    paths behave identically.
    """
    import atexit
    from access_control import cedar as cedar_mod
    from access_control.cedar import CedarAccessClient

    orig_post_init = CedarAccessClient.__post_init__
    orig_decide = CedarAccessClient.decide
    orig_close = CedarAccessClient.close
    shared_pool: dict[tuple[str, Path, Path], CedarAccessClient] = {}
    pool_lock = __import__("threading").Lock()

    def _pool_key(client: CedarAccessClient) -> tuple[str, Path, Path] | None:
        if client.timeout_seconds != 2.0:
            return None
        try:
            binary = cedar_mod._resolve_binary(client.binary)
        except cedar_mod.AccessEvaluationError:
            return None
        return (
            str(Path(binary).resolve()),
            Path(client.schema_path).resolve(),
            Path(client.policy_path).resolve(),
        )

    def _get_shared(key: tuple[str, Path, Path]) -> CedarAccessClient:
        with pool_lock:
            existing = shared_pool.get(key)
            if existing is None:
                existing = object.__new__(CedarAccessClient)
                CedarAccessClient.__init__(
                    existing,
                    binary=key[0],
                    schema_path=key[1],
                    policy_path=key[2],
                    timeout_seconds=20.0,
                )
                shared_pool[key] = existing
            return existing

    def _pooled_post_init(self: CedarAccessClient) -> None:
        if _pool_key(self) is None:
            orig_post_init(self)

    def _pooled_decide(self: CedarAccessClient, **kwargs: Any):
        key = _pool_key(self)
        if key is None:
            return orig_decide(self, **kwargs)
        shared = _get_shared(key)
        decision = orig_decide(shared, **kwargs)
        self.policy_digest = shared.policy_digest
        return decision

    def _pooled_close(self: CedarAccessClient) -> None:
        if _pool_key(self) is None:
            orig_close(self)

    CedarAccessClient.__post_init__ = _pooled_post_init  # type: ignore[method-assign]
    CedarAccessClient.decide = _pooled_decide  # type: ignore[method-assign]
    CedarAccessClient.close = _pooled_close  # type: ignore[method-assign]
    try:
        yield
    finally:
        CedarAccessClient.__post_init__ = orig_post_init  # type: ignore[method-assign]
        CedarAccessClient.decide = orig_decide  # type: ignore[method-assign]
        CedarAccessClient.close = orig_close  # type: ignore[method-assign]
        for client in shared_pool.values():
            try:
                atexit.unregister(client.close)
            except Exception:
                pass
            orig_close(client)
        shared_pool.clear()


@pytest.fixture
def commands_without_agent():
    """Let the shell and Python tools run commands with no agent behind them.

    The runtime refuses such commands (custom_agents.code_access); tests that
    call the tools directly opt in explicitly through this fixture.
    """

    from custom_agents.code_access import embedded_commands

    with embedded_commands():
        yield
