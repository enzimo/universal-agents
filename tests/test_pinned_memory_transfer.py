"""``assistant_cli memory export|import`` moves pinned memories between two real instances.

Each test builds two instances from saved ``instance_config.yaml`` files with
real SQLite stores, runs the command line the way an operator does, and reads
the stores back through the pinned memory repository.
"""

from __future__ import annotations

from tests.memory_support import SYSTEM_MEMORY_WRITER
import json
import stat
from pathlib import Path
from typing import Any

import pytest

from custom_agents.pinned_memory_transfer import (
    IMPORT_ACTOR,
    IMPORTED_FROM_KEY,
    PersonTargets,
    PinnedMemoryExportV1,
    apply_import,
    plan_import,
)
from custom_messages.contracts.access_v2 import PersonStanding
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK
from tests.pinned_memory_support import new_instance as _instance
from tests.pinned_memory_support import record_people as _people
from tests.pinned_memory_support import repository as _repo
from tests.pinned_memory_support import row_count as _count
from tests.pinned_memory_support import run_cli as _cli

OLD_TEAM = "team_old"
NEW_TEAM = "team_new"
PAST = "2020-01-01T00:00:00+00:00"
FUTURE = "2099-01-01T00:00:00+00:00"
AUTHOR = {"kind": "user", "id": "usr_old_a", "display_name": "Ana"}
SOURCE = {"conversation_id": "conv_secret_ref", "task_id": "task_1", "chat_id": "chat_42", "channel_name": "telegram"}


@pytest.fixture
def old(tmp_path: Path) -> tuple[Path, Any]:
    path, config = _instance(tmp_path, "old", OLD_TEAM)
    repo = _repo(config)
    repo.create_coremem(
        writer=SYSTEM_MEMORY_WRITER,
        team_id=OLD_TEAM,
        fact_text="The team ships on Fridays.",
        capacity=10,
        tags=["process"],
        metadata={"topic": "release"},
        source=SOURCE,
        actor=AUTHOR,
    )
    repo.create_coremem(writer=SYSTEM_MEMORY_WRITER, team_id=OLD_TEAM, fact_text="New policy starts later.", capacity=10, valid_from_utc=FUTURE)
    repo.create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id="usr_old_a",
        fact_text="Ana prefers short answers.",
        capacity=10,
        source_key="onboarding:user_context:v1",
        actor=AUTHOR,
    )
    repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="usr_old_a", fact_text="Ana lives in Lisbon.", capacity=10)
    repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="usr_b", fact_text="Ben is on call on Mondays.", capacity=10)
    repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="usr_gone", fact_text="Held until deletion.", capacity=10)
    # Expired but not pruned yet: the export must neither include nor prune it.
    repo.create_usermem(writer=SYSTEM_MEMORY_WRITER, canonical_user_id="usr_b", fact_text="Old expired note.", capacity=10, invalid_after_utc=PAST)
    _people(
        config,
        OLD_TEAM,
        {"usr_old_a": PersonStanding.ACTIVE, "usr_b": PersonStanding.ACTIVE, "usr_gone": PersonStanding.REMOVED},
    )
    return path, config


def _export(old_path: Path, tmp_path: Path, *extra: str) -> Path:
    out = tmp_path / "memories.json"
    _cli("export", "--config", str(old_path), "--out", str(out), *extra)
    return out


def _texts(rows: list[Any]) -> list[str]:
    return sorted(row.fact_text for row in rows)


def test_export_from_an_instance_whose_people_records_predate_references_leaves_out_removed_people(
    old, tmp_path: Path, capsys
) -> None:
    """A 0.9 instance's people records carry no ``person_ref`` (plan decision 64); the export reads their standing."""

    import sqlite3

    old_path, old_config = old
    with sqlite3.connect(old_config.manager_storage_settings.sqlite_path) as conn:
        for person_id, payload_json in conn.execute("SELECT person_id, payload_json FROM access_people").fetchall():
            payload = json.loads(payload_json)
            del payload["person_ref"]
            conn.execute("UPDATE access_people SET payload_json=? WHERE person_id=?", (json.dumps(payload), person_id))
        conn.execute("DROP INDEX access_people_person_ref")
        conn.execute("ALTER TABLE access_people DROP COLUMN person_ref")

    raw = _export(old_path, tmp_path).read_text(encoding="utf-8")

    assert "Held until deletion." not in raw and "Ana prefers short answers." in raw
    assert "usr_gone" in capsys.readouterr().out


def test_export_import_round_trip_maps_people_and_keeps_history(old, tmp_path: Path, capsys) -> None:
    old_path, old_config = old
    facts_before, events_before = _count(old_config, "pinned_memory_facts_active"), _count(old_config, "pinned_memory_fact_events")

    out = _export(old_path, tmp_path)

    # The export only reads: nothing pruned, no history written.
    assert _count(old_config, "pinned_memory_facts_active") == facts_before
    assert _count(old_config, "pinned_memory_fact_events") == events_before
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    raw = out.read_text(encoding="utf-8")
    document = PinnedMemoryExportV1.model_validate_json(raw)
    assert document.schema_version == 1 and document.source_instance == "old" and document.source_team_id == OLD_TEAM
    assert "Held until deletion." not in raw and "Old expired note." not in raw
    assert "conv_secret_ref" not in raw and "chat_42" not in raw
    printed = capsys.readouterr().out
    assert "Wrote 5 pinned memories" in printed and "usr_gone" in printed

    new_path, new_config = _instance(tmp_path, "new", NEW_TEAM)
    _people(new_config, NEW_TEAM, {"usr_new_a": PersonStanding.ACTIVE, "usr_b": PersonStanding.ACTIVE})
    _cli("import", "--config", str(new_path), "--in", str(out), "--map-person", "usr_old_a=usr_new_a")

    printed = capsys.readouterr().out
    assert "Imported 5 of 5" in printed and "Person usr_new_a (was usr_old_a)" in printed
    _assert_arrived_with_history(_repo(new_config))


def _assert_arrived_with_history(new_repo: Any) -> None:
    """Facts sit under the new owners, keep their content, and carry the import's history."""

    team = new_repo.list_unexpired_facts()
    assert _texts([row for row in team if row.bank == COREMEM_BANK and row.team_id == NEW_TEAM]) == [
        "New policy starts later.",
        "The team ships on Fridays.",
    ]
    ana = new_repo.list_usermem(canonical_user_id="usr_new_a")
    assert _texts(ana) == ["Ana lives in Lisbon.", "Ana prefers short answers."]
    assert _texts(new_repo.list_usermem(canonical_user_id="usr_b")) == ["Ben is on call on Mondays."]
    assert new_repo.list_usermem(canonical_user_id="usr_old_a") == []

    shipped = next(row for row in team if row.fact_text == "The team ships on Fridays.")
    assert shipped.tags == ["process"] and shipped.metadata["topic"] == "release"
    assert (shipped.created_by_kind, shipped.created_by_id) == (IMPORT_ACTOR["kind"], IMPORT_ACTOR["id"])
    origin = shipped.metadata[IMPORTED_FROM_KEY]
    assert origin["instance"] == "old" and origin["created_by_id"] == "usr_old_a" and origin["created_at_utc"]
    later = next(row for row in team if row.fact_text == "New policy starts later.")
    assert later.valid_from_utc == FUTURE
    preference = next(row for row in ana if row.fact_text == "Ana prefers short answers.")
    assert preference.source_key == "onboarding:user_context:v1"
    event = new_repo.get_latest_event(bank=USERMEM_BANK, canonical_user_id="usr_new_a", memory_id=preference.memory_id)
    assert event is not None and event.event_type == "create" and event.actor_id == IMPORT_ACTOR["id"]


def test_running_the_import_again_skips_facts_already_there(old, tmp_path: Path, capsys) -> None:
    out = _export(old[0], tmp_path)
    new_path, new_config = _instance(tmp_path, "new", NEW_TEAM)
    _people(new_config, NEW_TEAM, {"usr_old_a": PersonStanding.ACTIVE, "usr_b": PersonStanding.ACTIVE})
    _cli("import", "--config", str(new_path), "--in", str(out))
    facts, events = _count(new_config, "pinned_memory_facts_active"), _count(new_config, "pinned_memory_fact_events")
    capsys.readouterr()

    _cli("import", "--config", str(new_path), "--in", str(out))

    printed = capsys.readouterr().out
    assert "Imported 0 of 5" in printed and "already there" in printed
    assert _count(new_config, "pinned_memory_facts_active") == facts
    assert _count(new_config, "pinned_memory_fact_events") == events


def test_people_with_no_known_target_are_refused_and_listed(old, tmp_path: Path, capsys) -> None:
    out = _export(old[0], tmp_path)
    new_path, new_config = _instance(tmp_path, "new", NEW_TEAM)
    _people(new_config, NEW_TEAM, {"usr_b": PersonStanding.ACTIVE, "usr_x": PersonStanding.REMOVED})
    capsys.readouterr()

    with pytest.raises(SystemExit) as exit_info:
        _cli("import", "--config", str(new_path), "--in", str(out), "--map-person", "usr_b=usr_x")

    assert exit_info.value.code == 1
    printed = capsys.readouterr().out
    assert "Not imported (3):" in printed
    assert "usr_old_a is not a person in the new instance's team" in printed
    assert "usr_x was removed from the new instance's team" in printed
    repo = _repo(new_config)
    assert repo.list_usermem(canonical_user_id="usr_old_a") == [] and repo.list_usermem(canonical_user_id="usr_x") == []
    # The team's memory still arrived.
    assert len([row for row in repo.list_unexpired_facts() if row.bank == COREMEM_BANK]) == 2


def test_the_import_stores_times_with_their_zone_when_the_export_names_none(tmp_path: Path) -> None:
    """Older exports wrote times without a zone; the store writes UTC with its zone, and so does the import."""

    _, config = _instance(tmp_path, "new", NEW_TEAM)
    fact = {
        "bank": USERMEM_BANK,
        "person_id": "usr_a",
        "memory_id": 1,
        "fact_text": "Office moves in January.",
        "valid_from_utc": "2026-01-01T09:00:00",
        "invalid_after_utc": "2099-01-01T00:00:00",
        "created_by_kind": "user",
        "created_at_utc": PAST,
        "updated_at_utc": PAST,
    }
    document = PinnedMemoryExportV1.model_validate(
        {"exported_at_utc": PAST, "source_instance": "old", "source_team_id": OLD_TEAM, "facts": [fact]}
    )
    repo = _repo(config)
    plan = plan_import(
        document,
        existing_rows=[],
        team_id=NEW_TEAM,
        targets=PersonTargets(explicit={}, known={"usr_a": PersonStanding.ACTIVE}),
        memory_config={},
    )

    apply_import(repo, plan, memory_config={}, team_id=NEW_TEAM)

    (row,) = repo.list_usermem(canonical_user_id="usr_a")
    assert (row.valid_from_utc, row.invalid_after_utc) == ("2026-01-01T09:00:00+00:00", "2099-01-01T00:00:00+00:00")


@pytest.mark.parametrize("has_marks", [True, False])
def test_the_export_file_carries_marks_when_the_instance_has_them(old, tmp_path: Path, capsys, has_marks: bool) -> None:
    import sqlite3

    path, config = old
    _repo(config).replace_usermem(
        canonical_user_id="usr_old_a", memory_id=2, writer=SYSTEM_MEMORY_WRITER, sensitivity="sensitive", sensitivity_set_by="person"
    )
    if not has_marks:  # an instance of an earlier release
        with sqlite3.connect(config.manager_storage_settings.sqlite_path) as conn:
            for column in ("sensitivity", "sensitivity_set_by", "sensitivity_told_at_utc"):
                conn.execute(f"ALTER TABLE pinned_memory_facts_active DROP COLUMN {column}")
    facts = json.loads(_export(path, tmp_path).read_text())["facts"]
    marked = [(fact["fact_text"], fact["sensitivity"], fact["marked_by"]) for fact in facts if "sensitivity" in fact]
    assert marked == ([("Ana lives in Lisbon.", "sensitive", "person")] if has_marks else [])
