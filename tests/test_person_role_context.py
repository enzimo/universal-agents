"""TeamLead's role line for the person it works for (``custom_agents.person_role_context``).

The line comes only from the task's verified identity, appears only in
TeamLead's prompt, and is empty for work for nobody, so a role claimed in a
message never shapes guidance such as the onboarding tour's administrator
steps.
"""

from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents.person_role_context import person_role_context
from tests.broker_access_support import (
    forget_task_context_keys,
    signed_task_token,
    use_broker_authority_verifier,
)

TEAM = "team-1"
PERSON = "usr_alice"


def _agent_and_meta(tmp_path: Path, *, roles: tuple[str, ...] | None, lead: bool = True, claimed: str | None = None):
    from custom_agents import access_runtime
    from custom_agents.task_manager import TaskManager

    access_runtime._runtime_access.cache_clear()
    signed = signed_task_token(PERSON, team_id=TEAM, roles=roles) if roles is not None else None
    meta = SimpleNamespace(
        gateway_context=SimpleNamespace(task_context=signed, schedule_run=None, canonical_user_id=claimed)
    )
    agent = SimpleNamespace(
        id="agent-lead",
        team_id=TEAM,
        is_team_lead=lead,
        task_manager=TaskManager(db_path=str(tmp_path / "manager.db")),
        authorization_config={"enabled": False},
        instance_root=None,
        _logger=logging.getLogger("test"),
    )
    return agent, meta


@pytest.fixture(autouse=True)
def _verify_keys(monkeypatch) -> None:
    forget_task_context_keys()
    use_broker_authority_verifier()
    yield
    forget_task_context_keys()


def test_the_line_is_empty_for_workers_and_unverified_claims(tmp_path) -> None:
    worker, meta = _agent_and_meta(tmp_path, roles=("owner",), lead=False)
    assert person_role_context(worker, meta) == "", "only TeamLead gets the line"

    lead, unsigned = _agent_and_meta(tmp_path, roles=None, claimed=PERSON)
    assert person_role_context(lead, unsigned) == "", "a person named only in message fields shapes nothing"
