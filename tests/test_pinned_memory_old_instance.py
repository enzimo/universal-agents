"""``memory export`` reads an old instance that this version refuses to load.

The owner runs the export from the new image against an instance that runs an
earlier version: its configuration holds removed settings, its database sits
in the old ``workspace/dbs/`` folder, and in
Docker its files are mounted read-only somewhere other than the ``/data`` its
configuration records. These tests build such instances and check that the
export reads them without changing a byte, and that the file imports into a new
instance.
"""

from __future__ import annotations

from tests.memory_support import SYSTEM_MEMORY_WRITER
import hashlib
import json
import logging
import os
import shutil
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator
from uuid import uuid4

import pytest
import yaml

from custom_agents.pinned_memory_source import SourceOptions, resolve_export_source
from custom_agents.pinned_memory_transfer import PinnedMemoryExportV1
from custom_messages.contracts.access_v2 import PersonStanding
from storage.pinned_memory_repository import COREMEM_BANK, SqlitePinnedMemoryRepository
from storage.sqlite_connection import close_held_open_databases
from tests.pinned_memory_support import new_instance, record_people, repository, run_cli

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# instance_config.yaml as main's onboarding wrote it for /data (see its header).
MAIN_ERA_CONFIG = PROJECT_ROOT / "tests" / "fixtures" / "pinned_memory" / "main_instance_config.yaml"
OLD_TEAM = "team_old"
NEW_TEAM = "team_new"
AUTHOR = {"kind": "user", "id": "usr_ana", "display_name": "Ana"}


def _write_old_memories(database: Path) -> None:
    """Pinned memories as an earlier version wrote them; the table is unchanged since 0.1.0."""

    database.parent.mkdir(parents=True, exist_ok=True)
    repo = SqlitePinnedMemoryRepository(str(database))
    repo.create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id=OLD_TEAM, fact_text="The team ships on Fridays.", capacity=10, tags=["process"], actor=AUTHOR)
    repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id="usr_ana",
        fact_text="Ana prefers short answers.",
        capacity=10,
        source_key="onboarding:user_context:v1",
        actor=AUTHOR,
    )
    repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="usr_ben", fact_text="Ben is on call on Mondays.", capacity=10)


def _fingerprint(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


@contextmanager
def _read_only(root: Path) -> Iterator[None]:
    """Take away write access, as a ``:ro`` Docker mount does."""

    modes = {path: stat.S_IMODE(path.stat().st_mode) for path in [root, *root.rglob("*")]}
    for path, mode in modes.items():
        path.chmod(mode & ~0o222)
    try:
        yield
    finally:
        for path, mode in modes.items():
            path.chmod(mode)


def _export_read_only(old_root: Path, out: Path, caplog, *extra: str) -> PinnedMemoryExportV1:
    before = _fingerprint(old_root)
    with _read_only(old_root), caplog.at_level(logging.INFO):
        run_cli("export", "--config", str(old_root / "instance_config.yaml"), "--out", str(out), *extra)
    assert _fingerprint(old_root) == before  # not a byte changed, no file added
    return PinnedMemoryExportV1.model_validate_json(out.read_text(encoding="utf-8"))


def _import_and_check(tmp_path: Path, out: Path, capsys) -> Any:
    """Import into a new instance, check the three facts arrived, and return its store."""

    new_path, new_config = new_instance(tmp_path, "new", NEW_TEAM)
    record_people(new_config, NEW_TEAM, {"usr_new_ana": PersonStanding.ACTIVE, "usr_ben": PersonStanding.ACTIVE})
    capsys.readouterr()
    run_cli("import", "--config", str(new_path), "--in", str(out), "--map-person", "usr_ana=usr_new_ana")
    assert "Imported 3 of 3" in capsys.readouterr().out
    repo = repository(new_config)
    team = [row for row in repo.list_unexpired_facts() if row.bank == COREMEM_BANK]
    assert [(row.team_id, row.fact_text, row.tags) for row in team] == [(NEW_TEAM, "The team ships on Fridays.", ["process"])]
    ana = repo.list_usermem(canonical_user_id="usr_new_ana")
    assert [(row.fact_text, row.source_key) for row in ana] == [("Ana prefers short answers.", "onboarding:user_context:v1")]
    assert [row.fact_text for row in repo.list_usermem(canonical_user_id="usr_ben")] == ["Ben is on call on Mondays."]
    return repo


@pytest.mark.own_database  # An instance from before people records existed.
def test_export_reads_a_main_era_instance_mounted_read_only_elsewhere(tmp_path: Path, capsys, caplog) -> None:
    """Docker: the old /data volume is mounted read-only at /old next to the new instance's /data."""

    old_root = tmp_path / "old"  # recorded in its configuration as /data
    old_root.mkdir()
    shutil.copy(MAIN_ERA_CONFIG, old_root / "instance_config.yaml")
    database = old_root / "workspace" / "dbs" / "task_history.db"
    _write_old_memories(database)
    out = tmp_path / "new_data" / "memories.json"
    out.parent.mkdir()

    # This case models a stopped instance mounted read-only. Close its held
    # WAL writer before changing permissions, as process shutdown would. A
    # live in-process writer can retain a writable -shm mapping after chmod;
    # SQLite readers may update that mapping's runtime read marks.
    close_held_open_databases()
    document = _export_read_only(old_root, out, caplog)

    printed = capsys.readouterr().out
    assert f"Read the SQLite database {database}." in printed
    assert "Wrote 3 pinned memories from instance 'old-team'" in printed
    assert (document.source_instance, document.source_team_id) == ("old-team", OLD_TEAM)
    assert "event=pinned_memory_export_root_moved recorded_root=/data" in caplog.text
    assert "event=pinned_memory_export_no_people_records" in caplog.text
    if not os.access(database.parent, os.W_OK):  # root ignores the read-only modes
        assert "mode=immutable" in caplog.text
    _import_and_check(tmp_path, out, capsys)


def test_export_of_a_running_source_preserves_its_database_and_wal(tmp_path: Path, caplog) -> None:
    old_root = tmp_path / "old"
    old_root.mkdir()
    shutil.copy(MAIN_ERA_CONFIG, old_root / "instance_config.yaml")
    _write_old_memories(old_root / "workspace" / "dbs" / "task_history.db")
    before = {name: digest for name, digest in _fingerprint(old_root).items() if not name.endswith("-shm")}

    with caplog.at_level(logging.INFO):
        run_cli("export", "--config", str(old_root / "instance_config.yaml"), "--out", str(tmp_path / "memories.json"))

    # A reader can update SQLite's shared-memory read marks while a writer
    # remains open. Persisted facts and WAL contents must stay unchanged.
    after = {name: digest for name, digest in _fingerprint(old_root).items() if not name.endswith("-shm")}
    assert after == before
    exported = PinnedMemoryExportV1.model_validate_json((tmp_path / "memories.json").read_text())
    assert len(exported.facts) == 3
    assert "mode=read_only" in caplog.text


def _write_yaml(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def test_a_config_yaml_era_file_uses_its_workspace_and_the_old_environment_overrides(tmp_path: Path) -> None:
    root = tmp_path / "dev"
    config = _write_yaml(
        root / "config.yaml",
        {
            "schema_version": 7,
            "agent": {"workspace_dir": "."},
            "workspace": {"skills_dir": "skills", "llm_override_path": "LLM_OVERRIDES.yaml"},
            "tool_policy": {"allow_shell_commands": True},
            "storage": {"backend": "sqlite"},
        },
    )
    (root / "dbs").mkdir()
    (root / "dbs" / "task_history.db").touch()

    source = resolve_export_source(SourceOptions(config_path=str(config)), env={})
    assert (source.sqlite_path, source.instance_name) == (root / "dbs" / "task_history.db", "dev")

    with pytest.raises(SystemExit, match=str(root / "other.db")):
        resolve_export_source(SourceOptions(config_path=str(config)), env={"SQLITE_DB_PATH": "other.db"})

    dsn = "postgresql://ua:hunter2@db/ua"
    source = resolve_export_source(
        SourceOptions(config_path=str(config)), env={"STORAGE_BACKEND": "postgresql", "POSTGRES_DSN": dsn}
    )
    assert (source.backend, source.postgres_dsn) == ("postgres", dsn)
    assert "hunter2" not in repr(source) and "hunter2" not in source.describe()


def test_the_postgres_connection_comes_from_the_environment_only_for_postgres(tmp_path: Path) -> None:
    sqlite_root, pg_root = tmp_path / "lite", tmp_path / "pg"
    sqlite_config = _write_yaml(
        sqlite_root / "instance_config.yaml",
        {"schema_version": 9, "instance_name": "lite", "instance_root": str(sqlite_root), "state": {"storage": {}}},
    )
    (sqlite_root / "workspace" / "dbs").mkdir(parents=True)
    (sqlite_root / "workspace" / "dbs" / "task_history.db").touch()
    stray = {"POSTGRES_DSN_FILE": str(tmp_path / "missing")}
    assert resolve_export_source(SourceOptions(config_path=str(sqlite_config)), env=stray).backend == "sqlite"

    pg_config = _write_yaml(
        pg_root / "instance_config.yaml",
        {
            "schema_version": 9,
            "instance_name": "pg",
            "instance_root": str(pg_root),
            "state": {"storage": {"backend": "postgresql", "postgres": {"schema_name": "ua"}}},
        },
    )
    dsn_file = tmp_path / "postgres_dsn"
    dsn_file.write_text("postgresql://ua:pw@db/ua\n", encoding="utf-8")
    source = resolve_export_source(SourceOptions(config_path=str(pg_config)), env={"POSTGRES_DSN_FILE": str(dsn_file)})
    assert (source.backend, source.postgres_dsn, source.instance_name) == ("postgres", "postgresql://ua:pw@db/ua", "pg")
    with pytest.raises(SystemExit, match="no connection string was found"):
        resolve_export_source(SourceOptions(config_path=str(pg_config)), env={})


def test_the_database_is_looked_for_in_the_old_and_the_current_layout_and_never_guessed(tmp_path: Path) -> None:
    root = tmp_path / "inst"
    config = _write_yaml(
        root / "instance_config.yaml",
        {
            "schema_version": 9,
            "instance_name": "inst",
            "instance_root": str(root),
            "state": {"storage": {"backend": "sqlite", "sqlite": {"path": "dbs/task_history.db"}}},
            "authorization": {"engine": "cedar", "emergency_deny": {}},
        },
    )
    old_place = root / "workspace" / "dbs" / "task_history.db"
    new_place = root / "dbs" / "task_history.db"
    for path in (old_place, new_place):
        path.parent.mkdir(parents=True)
        path.touch()
    options = SourceOptions(config_path=str(config))

    with pytest.raises(SystemExit, match="more than one place"):
        resolve_export_source(options, env={})
    old_place.unlink()
    assert resolve_export_source(options, env={}).sqlite_path == new_place
    new_place.unlink()
    with pytest.raises(SystemExit) as refused:
        resolve_export_source(options, env={})
    message = str(refused.value)
    assert str(old_place) in message and str(new_place) in message and "--sqlite" in message


def test_export_with_only_the_database_takes_the_team_from_the_stored_rows(tmp_path: Path, capsys) -> None:
    """No configuration at all: the team id comes from the team memory, the unknown name is null."""

    database = tmp_path / "copy" / "task_history.db"
    _write_old_memories(database)
    out = tmp_path / "memories.json"

    run_cli("export", "--sqlite", str(database), "--out", str(out))

    printed = capsys.readouterr().out
    assert f"Team id: {OLD_TEAM} (found in the stored team memory)." in printed
    assert "from an instance with no recorded name" in printed
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert raw["source_instance"] is None and raw["source_team_id"] == OLD_TEAM
    imported = _import_and_check(tmp_path, out, capsys).list_unexpired_facts()
    assert all("instance" not in row.metadata["imported_from"] for row in imported)


def test_several_teams_need_team_id_and_no_team_memory_records_null(tmp_path: Path, capsys) -> None:
    database = tmp_path / "task_history.db"
    _write_old_memories(database)
    SqlitePinnedMemoryRepository(str(database)).create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id="team_other", fact_text="Other team.", capacity=10)
    out = tmp_path / "memories.json"

    with pytest.raises(SystemExit, match="several teams: team_old, team_other. Pass --team-id"):
        run_cli("export", "--sqlite", str(database), "--out", str(out))
    with pytest.raises(SystemExit, match="no team memory for --team-id team_typo"):
        run_cli("export", "--sqlite", str(database), "--team-id", "team_typo", "--out", str(out))
    with pytest.raises(SystemExit, match="Name the old database with --sqlite or --postgres-dsn-file"):
        run_cli("export", "--team-id", OLD_TEAM, "--out", str(out))
    assert not out.exists()

    run_cli("export", "--sqlite", str(database), "--team-id", "team_other", "--instance-name", "old", "--out", str(out))
    document = PinnedMemoryExportV1.model_validate_json(out.read_text(encoding="utf-8"))
    assert [fact.fact_text for fact in document.facts if fact.bank == COREMEM_BANK] == ["Other team."]
    assert (document.source_instance, document.source_team_id) == ("old", "team_other")
    assert "Team id: team_other (given with --team-id)." in capsys.readouterr().out

    people_only = tmp_path / "people_only.db"
    SqlitePinnedMemoryRepository(str(people_only)).create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="usr_ana", fact_text="Only mine.", capacity=10)
    run_cli("export", "--sqlite", str(people_only), "--out", str(tmp_path / "people.json"))
    assert json.loads((tmp_path / "people.json").read_text(encoding="utf-8"))["source_team_id"] is None
    assert "Team id: none (unknown: the database holds no team memory)." in capsys.readouterr().out


def test_a_database_without_pinned_memories_is_refused(tmp_path: Path) -> None:
    other = tmp_path / "gateway_state.db"
    import sqlite3

    with sqlite3.connect(other) as conn:
        conn.execute("CREATE TABLE gateway_users (id TEXT)")

    with pytest.raises(SystemExit, match="has no pinned memories table"):
        run_cli(
            "export", "--sqlite", str(other), "--team-id", OLD_TEAM, "--instance-name", "old",
            "--out", str(tmp_path / "m.json"),
        )


@pytest.mark.own_database
def test_export_reads_older_database_without_summary_columns(tmp_path: Path) -> None:
    """An older 23-column database lacking summary columns exports read-only without error."""
    import sqlite3

    old_dir = tmp_path / "legacy_db"
    old_dir.mkdir()
    database = old_dir / "task_history.db"
    now = "2026-01-01T00:00:00+00:00"
    with sqlite3.connect(database) as conn:
        conn.execute(
            """
            CREATE TABLE pinned_memory_facts_active (
                bank TEXT NOT NULL,
                team_id TEXT NOT NULL DEFAULT '',
                canonical_user_id TEXT NOT NULL DEFAULT '',
                memory_id INTEGER NOT NULL,
                fact_uuid TEXT NOT NULL UNIQUE,
                fact_text TEXT NOT NULL,
                valid_from_utc TEXT NOT NULL,
                invalid_after_utc TEXT,
                tags_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                source_conversation_id TEXT,
                source_task_id TEXT,
                source_turn_index INTEGER,
                source_gateway_session_key TEXT,
                source_channel_name TEXT,
                source_chat_id TEXT,
                source_thread_id TEXT,
                created_by_kind TEXT NOT NULL,
                created_by_id TEXT,
                created_by_display_name TEXT,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL,
                source_key TEXT,
                PRIMARY KEY (bank, team_id, canonical_user_id, memory_id)
            )
            """
        )
        conn.execute(
            "INSERT INTO pinned_memory_facts_active VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (COREMEM_BANK, OLD_TEAM, "", 1, "fact_old_1", "Legacy team fact.", now, None, '["ops"]', "{}", None, None, None, None, None, None, None, "user", "usr_ana", "Ana", now, now, None),
        )
        conn.commit()

    out = tmp_path / "legacy_export.json"
    before = _fingerprint(old_dir)
    with _read_only(old_dir):
        run_cli("export", "--sqlite", str(database), "--out", str(out))
    assert _fingerprint(old_dir) == before
    document = PinnedMemoryExportV1.model_validate_json(out.read_text(encoding="utf-8"))
    assert [fact.fact_text for fact in document.facts] == ["Legacy team fact."]


@pytest.mark.live
@pytest.mark.postgres
def test_export_reads_postgres_through_a_connection_file(tmp_path: Path) -> None:
    from storage.postgres_connection import connect_postgres
    from storage.pinned_memory_repository import PostgresPinnedMemoryRepository

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN required")
    team, person = f"team_export_{uuid4().hex[:8]}", f"usr_export_{uuid4().hex[:8]}"
    repo = PostgresPinnedMemoryRepository(dsn)
    repo.create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id=team, fact_text="Postgres team fact.", capacity=10)
    repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id=person, fact_text="Postgres person fact.", capacity=10)
    dsn_file = tmp_path / "postgres_dsn"
    dsn_file.write_text(dsn + "\n", encoding="utf-8")
    out = tmp_path / "memories.json"
    try:
        run_cli(
            "export", "--postgres-dsn-file", str(dsn_file), "--team-id", team, "--instance-name", "old",
            "--team", "--person", person, "--out", str(out),
        )
    finally:
        with connect_postgres(dsn) as conn:
            for table in ("pinned_memory_facts_active", "pinned_memory_fact_events"):
                conn.execute(f"DELETE FROM {table} WHERE team_id = %s OR canonical_user_id = %s", (team, person))

    document = PinnedMemoryExportV1.model_validate_json(out.read_text(encoding="utf-8"))
    assert sorted(fact.fact_text for fact in document.facts) == ["Postgres person fact.", "Postgres team fact."]
