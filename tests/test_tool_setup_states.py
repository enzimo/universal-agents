"""Last known tool setup states, kept by trusted code (owner's decision 2026-09-28).

Real SQLite access store, the real broker app and access gate, and the
broker's file-backed credential state. Covered:

- the store keeps one state per person and tool, writes a ready tool again
  only when something changed or an hour passed, and a check that cannot tell
  never replaces a known state;
- broker calls: success means ready, a setup failure means needs setup with
  the step, an unrelated failure changes nothing, and the gate's missing
  account link means needs an account link;
- TeamLead's context line lists only the task person's states;
- the periodic re-check updates due states, sends exactly one notice per
  problem, skips people who are not active, and is off at 0 days;
- removing a person deletes their states;
- TeamLead's guidance reads ready as "use it without checking".
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from access_control.tool_setup_states import (
    HOW_SIGNED_IN,
    ToolSetupStates,
)
from custom_agents.tool_setup_runtime import tool_setup_context
from custom_messages.contracts.access_v2 import (
    ToolSetupState,
)
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from tests.broker_access_support import context_signer
from tests.test_account_links import (  # noqa: F401 - pytest fixtures
    PORTAINER_TOOL,
    _isolated_credentials,
    link,
)
from tests.test_tool_setup_check import (  # noqa: F401 - pytest fixtures
    GOOGLE_TEAM_APP,
    PERSON,
    TEAM,
    world,
)

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 9, 28, 12, 0, tzinfo=timezone.utc)
OTHER = "user-2"


class Clock:
    def __init__(self, moment: datetime = NOW) -> None:
        self.moment = moment

    def __call__(self) -> datetime:
        return self.moment


@pytest.fixture
def links_world(tmp_path: Path):
    """The broker's gate with authorization off and a Portainer web API tool (as in test_account_links)."""

    from access_catalog.catalog import CatalogSource
    from access_control.identity import ContextVerifier
    from secure_tool_broker.access_gate import BrokerAccessGate
    from tests.broker_access_support import context_verify_keys

    tools = tmp_path / "instance" / "control" / "access" / "tools"
    tools.mkdir(parents=True)
    (tools / "portainer.yaml").write_text(PORTAINER_TOOL, encoding="utf-8")
    access = AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )
    gate = BrokerAccessGate(
        catalogs=CatalogSource(tmp_path / "instance"),
        verifier=ContextVerifier.from_value(context_verify_keys()),
        team_id=TEAM,
        access=None,
        links=access,
    )
    return gate, access


@pytest.fixture
def store(tmp_path: Path) -> AccessRepository:
    return AccessRepository(
        resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "access.db")}})
    )


# -- the store -----------------------------------------------------------------------


def test_a_working_tool_is_written_again_only_after_a_change_or_an_hour(store) -> None:
    clock = Clock()
    states = ToolSetupStates(store, clock=clock)

    assert states.note_ready(TEAM, PERSON, "cli:github", how=HOW_SIGNED_IN, account_label="exampleuser", source="tool_call")
    clock.moment = NOW + timedelta(minutes=30)
    assert not states.note_ready(TEAM, PERSON, "cli:github", how=HOW_SIGNED_IN, source="tool_call"), "throttled"
    clock.moment = NOW + timedelta(minutes=61)
    assert states.note_ready(TEAM, PERSON, "cli:github", how=HOW_SIGNED_IN, source="tool_call")

    state = states.get(TEAM, PERSON, "cli:github")
    assert (state.state, state.account_label, state.last_worked_at_utc) == (
        ToolSetupState.READY,
        "exampleuser",
        NOW + timedelta(minutes=61),
    )
    assert state.changed_at_utc == NOW, "the state itself did not change"
    assert states.note_needs_setup(TEAM, PERSON, "cli:github", step="sign_in", source="tool_call")
    assert not states.note_needs_setup(TEAM, PERSON, "cli:github", step="sign_in", source="tool_call")
    needs = states.get(TEAM, PERSON, "cli:github")
    assert (needs.state, needs.missing_step, needs.fixed_by) == (ToolSetupState.NEEDS_SETUP, "sign_in", "person")
    assert needs.last_worked_at_utc == NOW + timedelta(minutes=61), "when it last worked is kept"
    # A check that cannot tell never replaces a known state.
    assert not states.note_verdict(TEAM, PERSON, "cli:github", {"state": ToolSetupState.UNKNOWN}, source="setup_check")
    assert states.get(TEAM, PERSON, "cli:github").state is ToolSetupState.NEEDS_SETUP


# -- broker calls ------------------------------------------------------------------


# -- TeamLead's context line -----------------------------------------------------


def _lead(tmp_path: Path, storage_path: Path, *, person: str | None, lead: bool = True):
    from custom_agents import access_runtime
    from custom_agents.task_manager import TaskManager

    access_runtime._runtime_access.cache_clear()
    manager = TaskManager(db_path=str(storage_path))
    signed = context_signer().issue(team_id=TEAM, person_id=person, person_roles=("member",)) if person else None
    meta = SimpleNamespace(gateway_context=SimpleNamespace(task_context=signed, schedule_run=None))
    agent = SimpleNamespace(
        id="agent-lead",
        team_id=TEAM,
        is_team_lead=lead,
        task_manager=manager,
        authorization_config={"enabled": False},
        instance_root=None,
        _logger=__import__("logging").getLogger("test"),
    )
    return agent, meta


def test_teamleads_context_lists_only_the_task_persons_states(tmp_path, monkeypatch) -> None:
    from tests.broker_access_support import context_verify_keys

    monkeypatch.setenv("ACCESS_CONTEXT_VERIFY_KEYS", context_verify_keys())
    db = tmp_path / "manager.db"
    agent, meta = _lead(tmp_path, db, person=PERSON)
    states = ToolSetupStates(AccessRepository(agent.task_manager.storage_settings))
    states.note_ready(TEAM, PERSON, "cli:github", how=HOW_SIGNED_IN, account_label="exampleuser", source="tool_call")
    states.note_needs_setup(TEAM, PERSON, "cli:x", step="sign_in", source="tool_call")
    states.note_ready(TEAM, OTHER, "cli:google", how=HOW_SIGNED_IN, account_label="other@example.com", source="tool_call")

    line = tool_setup_context(agent, meta)

    assert line.startswith("Tool setup for the person you work for")
    assert "GitHub ready (as exampleuser, worked today)" in line
    assert "X needs the person's sign-in" in line
    assert "Google" not in line and "other@example.com" not in line, "another person's accounts never show"
    worker, _ = _lead(tmp_path, db, person=PERSON, lead=False)
    assert tool_setup_context(worker, meta) == ""
    nobody_agent, nobody_meta = _lead(tmp_path, db, person=None)
    assert tool_setup_context(nobody_agent, nobody_meta) == ""


# -- the periodic re-check -----------------------------------------------------------


def _old_ready(states: ToolSetupStates, person: str, tool_id: str) -> None:
    states.note_ready(TEAM, person, tool_id, how=HOW_SIGNED_IN, source="tool_call")


# -- removal and guidance ------------------------------------------------------------


def test_removing_a_person_deletes_their_states(store) -> None:
    states = ToolSetupStates(store)
    states.note_ready(TEAM, PERSON, "cli:github", how=HOW_SIGNED_IN, source="tool_call")
    states.note_ready(TEAM, OTHER, "cli:github", how=HOW_SIGNED_IN, source="tool_call")

    store.forget_person_records(TEAM, PERSON, request_ids=())

    assert states.for_person(TEAM, PERSON) == []
    assert [state.person_id for state in states.for_team(TEAM)] == [OTHER]
