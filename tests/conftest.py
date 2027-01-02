from __future__ import annotations

import os
import itertools
import sys
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    # Imported where the fixture runs: it loads nats-py, which unmarked tests do not need.
    from tests.live_nats_support import OwnedStreams

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from live_provider_safety import sanitize_provider_failure  # noqa: E402
from tests.checkout_leak_guard import leaked_entries, top_level_entries  # noqa: E402
from tests.postgres_marker_guard import unmarked_postgres_cases  # noqa: E402
from tests.postgres_worker_isolation import (  # noqa: E402
    setup_worker_database as _setup_postgres_worker_database,
    teardown_worker_database as _teardown_postgres_worker_database,
)
from tests.upgrade_schemas import (  # noqa: E402,F401 - pytest hooks: --upgrade-from, --capture-schema
    pytest_addoption,
    pytest_configure as _upgrade_pytest_configure,
    pytest_runtest_setup,
    pytest_unconfigure as _upgrade_pytest_unconfigure,
)


def pytest_configure(config: pytest.Config) -> None:
    _setup_postgres_worker_database(config=config)
    _upgrade_pytest_configure(config)


def pytest_unconfigure(config: pytest.Config) -> None:
    try:
        _upgrade_pytest_unconfigure(config)
    finally:
        _teardown_postgres_worker_database()
import storage.sqlite_connection as _sqlite_connection  # noqa: E402

# The product commits with synchronous=FULL, so a commit survives a power loss
# (storage.sqlite_connection). No test cuts the power, and the extra disk flushes
# made the store tests about six times slower, so tests in this process commit with
# NORMAL. tests/test_sqlite_connection.py checks the product's setting in a fresh
# process; child processes the tests start keep the product's setting.
_sqlite_connection.SQLITE_SYNCHRONOUS = "NORMAL"

# Cross-check every single-task runtime snapshot write against a full snapshot
# capture during pytest runs so any overlooked header/non-task mutation fails
# immediately instead of drifting silently (Phase 1.5 / C02).
os.environ.setdefault("UA_VERIFY_SINGLE_TASK_SAVES", "1")

# Never block pytest indefinitely on the port-18090 upgrade-required login splash
# screen if a test fixture ever drifts below the supported schema floor; tests
# that explicitly exercise the splash server pass env={} or invoke it directly.
os.environ.setdefault("TEAM_FAIL_FAST_ON_UNSUPPORTED_UPGRADE", "1")


_CHECKOUT_ENTRIES_AT_START: set[str] = set()


class _CedarTestPlugin:
    """Enforce ``@pytest.mark.needs_cedar`` and warn loudly whenever Cedar tests skip."""

    def __init__(self) -> None:
        self.skipped_cedar_tests: set[str] = set()

    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        if item.get_closest_marker("needs_cedar") is None:
            return
        from tests.cedar_test_support import require_cedar_binary

        require_cedar_binary()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if not report.skipped or getattr(report, "wasxfail", False):
            return
        reason = ""
        if isinstance(report.longrepr, tuple) and len(report.longrepr) >= 3:
            reason = str(report.longrepr[2])
        elif report.longrepr is not None:
            reason = str(report.longrepr)
        if "ua-cedar-authorizer" in reason:
            self.skipped_cedar_tests.add(report.nodeid)

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        if not self.skipped_cedar_tests:
            return
        terminalreporter.write_line("")
        terminalreporter.write_line(
            f"WARNING: {len(self.skipped_cedar_tests)} Cedar-backed test(s) were skipped because "
            "ua-cedar-authorizer was not found. Build it with `cargo build -p ua-cedar-authorizer`, "
            "set UA_CEDAR_AUTHORIZER_BIN, or set UA_REQUIRE_CEDAR=1 to fail instead of skipping.",
            yellow=True,
        )


class _FailuresAtOncePlugin:
    """In CI, print each failure when it happens.

    Pytest prints failures only after the last test, so a job stopped by its time limit
    would lose them. CI lets ten tests fail before it stops, and a hung test alone takes
    15 minutes to fail (``timeout`` in pytest.ini).
    """

    def __init__(self, reporter: Any) -> None:
        self._reporter = reporter

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if not report.failed:
            return
        self._reporter.ensure_newline()
        self._reporter.write_line(f"FAILED NOW ({report.when}) {report.nodeid}", red=True)
        self._reporter.write_line(report.longreprtext)


def pytest_sessionstart(session: pytest.Session) -> None:
    global _CHECKOUT_ENTRIES_AT_START
    _CHECKOUT_ENTRIES_AT_START = top_level_entries(PROJECT_ROOT)
    # Propagate resolved test Cedar binary (including compatible worktree fallback)
    # so tests calling CedarAccessClient() without an explicit binary path find it too.
    from tests.cedar_test_support import find_cedar_binary

    resolved_cedar = find_cedar_binary()
    if resolved_cedar is not None and not os.environ.get("UA_CEDAR_AUTHORIZER_BINARY"):
        os.environ["UA_CEDAR_AUTHORIZER_BINARY"] = str(resolved_cedar)
    if not session.config.pluginmanager.has_plugin("ua_cedar_test_support"):
        session.config.pluginmanager.register(_CedarTestPlugin(), name="ua_cedar_test_support")
    # Only the process that prints the results: pytest-xdist's workers report to it.
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if os.environ.get("GITHUB_ACTIONS") == "true" and reporter is not None and not hasattr(session.config, "workerinput"):
        session.config.pluginmanager.register(_FailuresAtOncePlugin(reporter), name="ua_failures_at_once")
    # Wire runtime ports before test collection so module-level skipif probes
    # (e.g. sandbox_refusal() in tests/test_tool_scripts.py) see the real wiring.
    from runtime_wiring import wire_all_runtime_ports

    wire_all_runtime_ports()


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    """Fail the run when tests left new files in the checkout (tests/checkout_leak_guard.py)."""

    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    leaked = leaked_entries(PROJECT_ROOT, _CHECKOUT_ENTRIES_AT_START)
    if leaked is None:
        if reporter is not None:
            reporter.write_line("checkout leak check skipped: git could not list ignored files", yellow=True)
        return
    if not leaked:
        return
    if reporter is not None:
        reporter.write_line("")
        reporter.write_sep("=", "tests left new files in the checkout", red=True)
        reporter.write_line(", ".join(leaked) + " (tests write under tmp_path)", red=True)
    if session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Refuse PostgreSQL cases missing required ``live`` or ``postgres`` markers (see postgres_marker_guard)."""

    missing = unmarked_postgres_cases(items)
    if missing:
        listed = "\n  ".join(missing[:20])
        raise pytest.UsageError(
            f"{len(missing)} PostgreSQL test case(s) lack required live/postgres markers. "
            "Mark standalone PostgreSQL tests with both @pytest.mark.live and @pytest.mark.postgres "
            "so hermetic profiles never run them and postgres-live always selects them. "
            "For parametrized backends, use "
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


_RTK_HISTORY_NUMBERS = itertools.count(1)


@pytest.fixture(scope="session")
def rtk_history_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("rtk-history")


@pytest.fixture(autouse=True)
def isolate_rtk_tracking_between_tests(monkeypatch: pytest.MonkeyPatch, rtk_history_dir: Path) -> None:
    """Keep real RTK commands independent of the person's usage history.

    RTK records statistics after a command exits. SQLite commits on a busy
    build disk can exceed shell cancellation and execution deadlines even for
    ``printf``. Tests need the real commands and sandbox, but no shared usage
    history: each test gets its own history file in the session's temporary
    folder (created only when the test runs RTK). RTK takes ``RTK_DB_PATH`` as a
    file path, so ``:memory:`` would leave a file of that name in the current folder.
    """

    monkeypatch.setenv("RTK_DB_PATH", str(rtk_history_dir / f"{next(_RTK_HISTORY_NUMBERS)}.db"))


@pytest.fixture(autouse=True)
def assert_no_single_task_save_verification_failures() -> Generator[None, None, None]:
    """Fail the test if any single-task save verification failed, even if swallowed by a caller (C51)."""
    mod = sys.modules.get("custom_agents.task_manager_runtime_snapshots")
    if mod is not None:
        mod.consume_single_task_verify_failures()
    try:
        yield
    finally:
        mod = sys.modules.get("custom_agents.task_manager_runtime_snapshots")
        if mod is not None:
            failures = mod.consume_single_task_verify_failures()
            if failures:
                pytest.fail(
                    "Single-task save verification recorded mismatch(es):\n" + "\n".join(failures)
                )


@pytest.fixture(autouse=True)
def close_postgres_pools_between_tests() -> Generator[None, None, None]:
    """Close any idle pooled PostgreSQL connections after each test (Phase 1.6b / C09)."""
    try:
        yield
    finally:
        mod = sys.modules.get("storage.postgres_connection")
        if mod is not None:
            mod.close_postgres_pools()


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


@pytest.fixture(autouse=True)
def delete_streams_a_live_nats_test_created(
    request: pytest.FixtureRequest,
) -> Generator[OwnedStreams | None, None, None]:
    """Remove the streams a test marked ``nats`` created on the shared server, passed or failed.

    Yields the recorder (``None`` for other tests). See
    ``tests.live_nats_support.deleting_created_streams``.
    """

    if request.node.get_closest_marker("nats") is None:
        yield None
        return
    from tests.live_nats_support import deleting_created_streams

    with deleting_created_streams() as ownership:
        yield ownership


@pytest.fixture(autouse=True)
def require_partition_mappings_on_the_shared_server(request: pytest.FixtureRequest) -> None:
    """Fail a test marked ``nats`` at once when the shared live server does not map agents' addresses.

    See ``tests.live_nats_support.shared_server_mapping_problem``; checked once per server.
    """

    if request.node.get_closest_marker("nats") is None:
        return
    from tests.live_nats_client import nats_transport_config_from_env
    from tests.live_nats_support import shared_server_mapping_problem

    problem = shared_server_mapping_problem(nats_transport_config_from_env())
    if problem is not None:
        pytest.fail(problem, pytrace=False)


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


@pytest.fixture
def prerelease_protocol(monkeypatch: pytest.MonkeyPatch) -> str:
    """Enable the pre-release contract-digest gate (``TrustStore.other_contract``) for one test.

    Under released Protocol 1.0, peers treat ``contract_sha256`` as informational
    (``contracts/messages/v1/README.md``, "Versions"). Tests exercising pre-release
    digest-mismatch detection, draining, or give-up opt in explicitly through this fixture.
    """

    import custom_messages.wire.trust as wire_trust

    label = "1.0-pre"
    monkeypatch.setattr(wire_trust, "PROTOCOL", label)
    return label


@pytest.fixture(autouse=True)
def _wire_test_agent_blob_stores(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Route ``agent_requests.agent_blob_store`` to per-agent test stores without faking ``work_bridge``."""

    from custom_agents import agent_requests

    original = agent_requests.agent_blob_store

    def _patched_agent_blob_store(agent: Any, *, host: Any = None, timeout: float = 30.0) -> Any:
        support = sys.modules.get("tests.conversation_attachment_support")
        if support is not None:
            registered = support.get_test_blob_store(agent)
            if registered is not None:
                return registered
        return original(agent, host=host, timeout=timeout)

    monkeypatch.setattr(agent_requests, "agent_blob_store", _patched_agent_blob_store)
    try:
        yield
    finally:
        support = sys.modules.get("tests.conversation_attachment_support")
        if support is not None:
            support.clear_test_blob_stores()


@pytest.fixture(scope="session", autouse=True)
def _wire_runtime_ports_for_test_session() -> Generator[None, None, None]:
    """Wire DPc runtime ports once per pytest session without eager heavy-module imports."""
    from runtime_wiring import wire_all_runtime_ports

    wire_all_runtime_ports()
    yield


@pytest.fixture
def clear_all_port_slots() -> Generator[None, None, None]:
    """Explicitly clear all registered PortSlots for fail-closed tests and restore afterward."""
    from runtime_wiring import clear_all_ports, wire_all_runtime_ports

    clear_all_ports()
    try:
        yield
    finally:
        wire_all_runtime_ports()
