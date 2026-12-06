"""Exercise upgrade retirement against real SQLite and PostgreSQL storage."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import pytest

from storage import runtime_snapshot_maintenance as maintenance
from storage.config import resolve_storage_settings
from storage.postgres_connection import connect_postgres
from storage.runtime_state_repository import create_runtime_state_repository
from storage.runtime_snapshot_layout import payload_digest
from tests.runtime_snapshot_fixtures import snapshot_json


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])])
def seeded_store(request, tmp_path):
    schema = "snapshot_retirement_" + uuid4().hex
    if request.param == "postgres":
        dsn = os.getenv("LIVE_TEST_POSTGRES_DSN")
        if not dsn:
            pytest.skip("LIVE_TEST_POSTGRES_DSN required")
        from psycopg.conninfo import make_conninfo

        with connect_postgres(dsn) as conn:
            conn.execute(f"CREATE SCHEMA {schema}")
        settings = resolve_storage_settings(
            {
                "backend": "postgres",
                "postgres": {
                    "dsn": make_conninfo(dsn, options=f"-c search_path={schema}"),
                },
            }
        )
    else:
        settings = resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "runtime.db")}}
        )
    repo = create_runtime_state_repository(settings)
    # The previous writer stored the entire wire-v3 document in this column.
    # Bootstrapping the new repository adds the record table but leaves it intact.
    with maintenance._connection(settings) as conn:
        bind = conn.dialect.bind
        for owner, team in (
            ("old_a", "nova"),
            ("old_b", "nova"),
            ("other_team", "other"),
        ):
            conn.execute(
                f"INSERT INTO active_task_runtime VALUES ({', '.join([bind] * 6)})",
                (
                    owner,
                    "Manager",
                    team,
                    "TeamArchitect",
                    snapshot_json(owner),
                    "2026-09-08T00:00:00Z",
                ),
            )
        # Also retain opaque child records even when their parent is unsupported.
        conn.execute(
            f"INSERT INTO active_task_runtime_records VALUES ({', '.join([bind] * 5)})",
            ("old_a", "tasks", "opaque", '{"private":"payload"}', "original_digest"),
        )
    repo.save_task_runtime(
        expect_existing=False,
        owner_agent_id="current",
        owner_agent_name="Manager",
        team_id="nova",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=snapshot_json("current_work"),
    )
    # An owner's emptied deferred row, as a hand-off can leave it.
    with maintenance._connection(settings) as conn:
        bind = conn.dialect.bind
        conn.execute(
            f"INSERT INTO agent_deferred_messages VALUES ({', '.join([bind] * 6)})",
            ("old_a", "Manager", "nova", "TeamArchitect", "[]", "2026-09-08T00:00:00Z"),
        )
        conn.commit()
    repo.record_task_cancellations(
        team_id="nova",
        root_task_id="cancelled",
        task_ids=["cancelled"],
        canonical_user_id=None,
        command_id="stop",
        reason="stopped",
        cancelled_at="2026-09-08T00:00:00Z",
    )
    yield settings, repo
    if request.param == "postgres":
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA {schema} CASCADE")


def raw_rows(settings, table):
    with maintenance._connection(settings) as conn:
        return [
            dict(row)
            for row in conn.execute(f"SELECT * FROM {table} ORDER BY 1, 2").fetchall()
        ]


def archive_rows(settings):
    """The archive table's rows, or None when it does not exist.

    A new database has none until something is archived; one an earlier release
    created already has the table (scripts/run_tests.sh upgrade).
    """

    with maintenance._connection(settings) as conn:
        if not maintenance._has_table(conn, maintenance.ARCHIVE_TABLE, postgres=settings.backend == "postgres"):
            return None
    return raw_rows(settings, maintenance.ARCHIVE_TABLE)


def seed_old_creation_result(settings, repo):
    """Reproduce a record the current contract rejects inside a supported storage layout.

    Until 2026-10-04 this used the delegation assurance section's old string
    result; that section was removed with delegation assurance, so a pause
    record carrying a field the contract no longer has stands in for it.
    """
    document = json.loads(snapshot_json("delegating_work"))
    document["recoverable_pause_records"] = {
        "pause": {
            "task_id": "delegating_work",
            "pause_id": "pause",
            "trigger": "tool_call_limit",
        }
    }
    repo.save_task_runtime(
        expect_existing=False,
        owner_agent_id="old_result",
        owner_agent_name="Lead",
        team_id="nova",
        owner_named_agent_type="TeamArchitect",
        runtime_state_json=json.dumps(document),
    )
    record = document["recoverable_pause_records"]["pause"]
    record["last_creation_result"] = "SUCCESS: private-creation-result"
    payload = json.dumps(record)
    with maintenance._connection(settings) as conn:
        bind = conn.dialect.bind
        conn.execute(
            f"UPDATE active_task_runtime_records SET payload_json={bind}, payload_digest={bind} "
            f"WHERE owner_agent_id={bind} AND section={bind}",
            (
                payload,
                payload_digest(payload),
                "old_result",
                "recoverable_pause_records",
            ),
        )


@pytest.mark.parametrize(
    "owners", [["old_a", "current"], ["old_a", "other_team"], ["missing"], []]
)
def test_invalid_selection_cannot_retire_any_owner(seeded_store, owners):
    settings, _ = seeded_store
    before = raw_rows(settings, "active_task_runtime")
    with pytest.raises(ValueError):
        maintenance.retire_runtime_snapshots(
            settings, team_id="nova", owner_agent_ids=owners, reason="Upgrade"
        )
    assert raw_rows(settings, "active_task_runtime") == before


def test_failure_after_first_removal_rolls_back_whole_retirement(
    seeded_store, monkeypatch
):
    settings, _ = seeded_store
    before = raw_rows(settings, "active_task_runtime")
    records = raw_rows(settings, "active_task_runtime_records")
    archived = archive_rows(settings)
    archive = maintenance._archive_row

    def fail_second(conn, row, **kwargs):
        if row["owner_agent_id"] == "old_b":
            raise RuntimeError("Injected archive failure")
        return archive(conn, row, **kwargs)

    monkeypatch.setattr(maintenance, "_archive_row", fail_second)
    with pytest.raises(RuntimeError, match="Injected archive failure"):
        maintenance.retire_runtime_snapshots(
            settings,
            team_id="nova",
            owner_agent_ids=["old_a", "old_b"],
            reason="Upgrade",
        )
    assert raw_rows(settings, "active_task_runtime") == before
    assert raw_rows(settings, "active_task_runtime_records") == records
    assert archive_rows(settings) == archived


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "scripts/retire_runtime_snapshots.py", *args],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
    )
