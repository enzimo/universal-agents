"""Unit tests for per-worker PostgreSQL database isolation under pytest-xdist."""

from __future__ import annotations

from types import SimpleNamespace

from tests.postgres_worker_isolation import (
    database_name_from_dsn,
    replace_database_in_dsn,
    setup_worker_database,
    teardown_worker_database,
    worker_database_name,
)


def test_dsn_helpers_preserve_query_and_credentials() -> None:
    dsn = "postgresql://postgres:secret@127.0.0.1:54321/ua_live_tests?sslmode=require"
    assert database_name_from_dsn(dsn) == "ua_live_tests"
    assert replace_database_in_dsn(dsn, "ua_live_tests_gw2") == (
        "postgresql://postgres:secret@127.0.0.1:54321/ua_live_tests_gw2?sslmode=require"
    )
    assert worker_database_name("ua_live_tests", "gw2") == "ua_live_tests_gw2"
    long_base = "a" * 62
    assert worker_database_name(long_base, "gw0") != worker_database_name(long_base, "gw1")
    assert len(worker_database_name(long_base, "gw0")) == 63


def test_setup_skips_collectonly_hermetic_and_unrelated_runtime_dsn() -> None:
    calls: list[tuple[str, str, str]] = []
    dsn = "postgresql://postgres:postgres@127.0.0.1:5432/ua_live_tests"

    def cfg(*, collectonly: bool = False, markexpr: str = "") -> SimpleNamespace:
        return SimpleNamespace(option=SimpleNamespace(collectonly=collectonly, markexpr=markexpr))

    # --collect-only must never touch Postgres.
    env = {"PYTEST_XDIST_WORKER": "gw0", "LIVE_TEST_POSTGRES_DSN": dsn}
    assert setup_worker_database(env, config=cfg(collectonly=True, markexpr="postgres"), admin_exec=lambda *a: calls.append(a)) is None

    # Hermetic fast/upgrade/live-nats profiles must never touch Postgres even if DSN is set.
    for expr in ("not live and not external and not postgres and not nats", "live and nats and not external"):
        assert setup_worker_database(env, config=cfg(markexpr=expr), admin_exec=lambda *a: calls.append(a)) is None

    # Plain runtime POSTGRES_DSN alone without -m postgres must not mutate a developer DB.
    runtime_only = {"PYTEST_XDIST_WORKER": "gw0", "POSTGRES_DSN": dsn}
    assert setup_worker_database(runtime_only, config=cfg(markexpr=""), admin_exec=lambda *a: calls.append(a)) is None
    assert calls == []

    # Explicit -m postgres with LIVE_TEST_POSTGRES_DSN does isolate.
    handle = setup_worker_database(dict(env), config=cfg(markexpr="postgres"), admin_exec=lambda *a: calls.append(a))
    assert handle is not None and handle.database_name == "ua_live_tests_gw0"


def test_setup_is_noop_outside_xdist_or_without_postgres_dsn() -> None:
    calls: list[tuple[str, str, str]] = []
    env_no_xdist = {"LIVE_TEST_POSTGRES_DSN": "postgresql://postgres:postgres@127.0.0.1:5432/ua_live_tests"}
    assert setup_worker_database(env_no_xdist, admin_exec=lambda *a: calls.append(a)) is None
    assert calls == []

    env_no_dsn = {"PYTEST_XDIST_WORKER": "gw0"}
    assert setup_worker_database(env_no_dsn, admin_exec=lambda *a: calls.append(a)) is None
    assert calls == []


def test_setup_and_teardown_isolate_all_matching_dsn_vars_for_worker() -> None:
    calls: list[tuple[str, str, str]] = []
    base = "postgresql://postgres:postgres@127.0.0.1:54320/ua_live_tests"
    env = {
        "PYTEST_XDIST_WORKER": "gw1",
        "POSTGRES_DSN": base,
        "LIVE_TEST_POSTGRES_DSN": f"{base}?sslmode=prefer",
    }

    handle = setup_worker_database(env, admin_exec=lambda *a: calls.append(a))
    assert handle is not None
    assert handle.database_name == "ua_live_tests_gw1"
    assert calls == [(f"{base}?sslmode=prefer", "recreate", "ua_live_tests_gw1")]
    assert env["POSTGRES_DSN"] == "postgresql://postgres:postgres@127.0.0.1:54320/ua_live_tests_gw1"
    assert env["LIVE_TEST_POSTGRES_DSN"] == (
        "postgresql://postgres:postgres@127.0.0.1:54320/ua_live_tests_gw1?sslmode=prefer"
    )

    teardown_worker_database(handle, environ=env, admin_exec=lambda *a: calls.append(a))
    assert calls[-1] == (f"{base}?sslmode=prefer", "drop", "ua_live_tests_gw1")
    assert env["POSTGRES_DSN"] == base
    assert env["LIVE_TEST_POSTGRES_DSN"] == f"{base}?sslmode=prefer"
