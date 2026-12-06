from __future__ import annotations

import logging
from pathlib import Path

from custom_messages.enums import ObjectiveHorizon
from custom_messages.records.objectives import ObjectiveRecord
from storage.config import resolve_storage_settings
from storage.objective_repository import ObjectiveView, create_objective_repository


def _settings(tmp_path: Path):
    return resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": "runtime/task_history.db"}},
        base_dir=str(tmp_path),
    )


def test_objective_repository_scopes_same_objective_id_by_owner(tmp_path: Path) -> None:
    repo = create_objective_repository(_settings(tmp_path), logger=logging.getLogger("test"))
    for owner_id, title in [
        ("manager_agent", "First manager objective"),
        ("manager_agent_b", "Second manager objective"),
    ]:
        repo.insert_objective(
            ObjectiveRecord(
                objective_id="objective_id_shared",
                title=title,
                desired_outcome=title,
                why="Owner scoping test.",
                horizon=ObjectiveHorizon.FINITE,
                owner_agent_id=owner_id,
            )
        )

    first = repo.get_objective("objective_id_shared", owner_agent_id="manager_agent")
    second = repo.get_objective("objective_id_shared", owner_agent_id="manager_agent_b")

    assert first is not None
    assert second is not None
    assert first.title == "First manager objective"
    assert second.title == "Second manager objective"


def test_objective_listing_view_shows_the_teams_and_one_persons_objectives(tmp_path: Path) -> None:
    """The view filter in the query, so the limit counts only Objectives in view."""

    repo = create_objective_repository(_settings(tmp_path), logger=logging.getLogger("test"))
    # Oldest first: another person's Objective is the newest.
    owners = {"objective_a": "usr_a", "objective_team": None, "objective_blank": "", "objective_b": "usr_b"}
    for minute, (objective_id, owner) in enumerate(owners.items()):
        repo.insert_objective(
            ObjectiveRecord(
                objective_id=objective_id,
                title=objective_id,
                desired_outcome="Listing view test.",
                why="Each task sees the team's Objectives and its person's.",
                horizon=ObjectiveHorizon.FINITE,
                owner_agent_id="manager_agent",
                owner_canonical_user_id=owner,
                team_id="team_1",
                updated_at=f"2026-10-16T10:0{minute}:00+00:00",
            )
        )

    def listed(view: ObjectiveView | None, limit: int = 20) -> set[str]:
        rows = repo.list_objectives(limit=limit, owner_agent_id="manager_agent", view=view)
        return {row.objective_id for row in rows}

    assert listed(ObjectiveView(person_id="usr_a")) == {"objective_a", "objective_team", "objective_blank"}
    assert listed(ObjectiveView(person_id=None)) == {"objective_team", "objective_blank"}
    assert listed(None) == set(owners)  # trusted runtime code only
    # Another person's newer Objective does not take a place within the limit.
    assert listed(ObjectiveView(person_id="usr_a"), limit=2) == {"objective_blank", "objective_team"}
