"""The knowledge tools act for the person in the task's signed context, never a claimed one."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from custom_messages.contracts.routing_v1 import GatewayContext
from custom_tools.providers.knowledge import (
    knowledge_actor,
    knowledge_add_note,
    knowledge_archive,
    knowledge_history,
    knowledge_read,
    knowledge_search,
    knowledge_write,
)
from tests.task_work_support import bind_task, set_agent_ref
from custom_tools.tool_results import result_text
from storage.config import resolve_storage_settings
from storage.change_ledger import ChangeRequestStore
from storage.knowledge_repository import create_knowledge_repository
from storage.pinned_memory_repository import SqlitePinnedMemoryRepository
from tests.broker_access_support import signed_task_token
from tests.change_approval_support import use_signed_contexts

TEAM = "team_test"


@pytest.fixture(autouse=True)
def _signed_task_contexts(monkeypatch: pytest.MonkeyPatch) -> None:
    use_signed_contexts(monkeypatch)
    # The agent's calls work for its current task (tests.task_work_support).
    bind_task(_TaskManager.current_task_id)


class _TaskManager:
    current_task_id = "task_current"

    def __init__(self, *, signed_for: str | None, claimed: str) -> None:
        self._signed_for = signed_for
        self._claimed = claimed
        self.signed = (
            signed_task_token(self._signed_for, team_id=TEAM, roles=("member",))
            if self._signed_for
            else None
        )

    def get_task_info(self, task_id: str):
        return SimpleNamespace(
            meta=SimpleNamespace(
                gateway_context=GatewayContext(
                    source="test", user_id=self._claimed, canonical_user_id=self._claimed, task_context=self.signed
                )
            )
        )


class _Agent:
    team_id = TEAM
    id = "agent_worker"
    name = "Worker"
    named_agent_type = "Researcher"
    authorization_config = {"enabled": False}
    knowledge_config: dict = {}

    def __init__(self, db_path, *, signed_for: str | None, claimed: str = "") -> None:
        from custom_agents.agent_runtime_state import AgentStoreRegistry
        import logging

        settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
        self.logger = logging.getLogger("test.knowledge_tools")
        self.stores = AgentStoreRegistry(
            knowledge_repository=create_knowledge_repository(settings),
            pinned_memory_repository=SqlitePinnedMemoryRepository(str(db_path)),
        )
        self.task_manager = _TaskManager(signed_for=signed_for, claimed=claimed or (signed_for or ""))
        self.task_manager.storage_settings = settings
        self.task_manager._db_path = str(db_path)
        if self.task_manager.signed is not None and signed_for is not None:
            ChangeRequestStore(settings).open(
                team_id=TEAM,
                request_id=self.task_manager.signed.bound_to.request_id,
                person_id=signed_for,
                now=datetime.now(timezone.utc),
            )


def _call(agent, tool, **kwargs) -> dict:
    set_agent_ref(agent)
    try:
        return json.loads(result_text(tool(**kwargs)))
    finally:
        set_agent_ref(None)


def test_the_signed_person_wins_over_a_claimed_one(tmp_path):
    agent = _Agent(tmp_path / "kb.db", signed_for="alice", claimed="bob")
    actor = knowledge_actor(agent)
    assert actor.work_person_id == "alice" and actor.work_id


def test_without_a_signed_context_the_work_is_for_nobody(tmp_path):
    agent = _Agent(tmp_path / "kb.db", signed_for=None, claimed="bob")
    assert knowledge_actor(agent).work_person_id == ""
    refused = _call(agent, knowledge_write, page="personal/notes", title="Notes", body="Mine.")
    assert refused["ok"] is False and refused["error_code"] == "personal_space_unavailable"


def test_tools_write_read_search_and_never_name_people(tmp_path):
    db = tmp_path / "kb.db"
    system = _Agent(db, signed_for=None)
    alice = _Agent(db, signed_for="alice")
    saved = _call(system, knowledge_write, page="team/ci", title="CI", body="CI runs on push.", tags=["ci"])
    assert saved == {"ok": True, "status": "saved", "page": "team/ci", "revision": 1, "page_status": "active", "review_flags": []}
    proposed = _call(alice, knowledge_write, page="team/ci", body="CI runs nightly too.", base_revision=1)
    assert proposed["status"] == "pending_review" and proposed["contribution_id"].startswith("kb_contrib_")
    noted = _call(alice, knowledge_add_note, page="team/ci", note="Flaky on Sundays.")
    assert noted["status"] == "pending_review" and noted["change"] == "note"
    personal = _call(alice, knowledge_write, page="personal/ci-notes", title="My CI notes", body="I rerun flaky jobs.")
    assert personal["status"] == "saved"

    found = _call(alice, knowledge_search, query="ci")
    assert {result["page"] for result in found["results"]} == {"team/ci", "personal/ci-notes"}
    read = _call(alice, knowledge_read, page="team/ci")
    assert read["body"] == "CI runs on push." and len(read["pending_changes_from_this_work"]) == 2
    history = _call(system, knowledge_history, page="team/ci")
    assert history["revisions"][0]["by"] == "Researcher"
    outputs = json.dumps([saved, proposed, noted, found, read, history])
    assert "alice" not in outputs

    archived = _call(system, knowledge_archive, page="team/ci", base_revision=1, reason="Moved to team/build")
    assert archived["page_status"] == "archived"
    assert _call(system, knowledge_search, query="ci")["results"] == []


def test_agents_read_and_write_whole_pages_longer_than_inline_text_limit(tmp_path):
    """Agents' tools carry whole pages up to agent.knowledge.limits.max_body_chars (up to 500,000)."""

    from custom_messages.wire.sizes import INLINE_TEXT_MAX_CHARS
    from custom_tools.providers.knowledge_curation import publish_contribution, read_contribution

    db = tmp_path / "kb.db"
    longest = {"limits": {"max_body_chars": 500_000}}
    system, alice = _Agent(db, signed_for=None), _Agent(db, signed_for="alice")
    system.knowledge_config = alice.knowledge_config = longest
    first = ("Ünïcode line — ✓ 🚀 " * 30_000)[:499_999] + "."
    second = first[:-1] + "!"
    proposal = ("Proposed text. " * 3_000).strip()

    saved = _call(system, knowledge_write, page="team/big", title="Big", body=first)
    edited = _call(system, knowledge_write, page="team/big", body=second, base_revision=1)
    current = _call(alice, knowledge_read, page="team/big")
    earlier = _call(alice, knowledge_read, page="team/big", revision=1)
    proposed = _call(alice, knowledge_write, page="team/big", body=proposal, base_revision=2)
    # The knowledge curator's tools, working for alice, read and publish the whole proposal.
    reviewed = _call(alice, read_contribution, contribution_id=proposed["contribution_id"])
    published = _call(alice, publish_contribution, contribution_id=proposed["contribution_id"], base_revision=2)

    assert len(first) == 500_000 and len(proposal) > INLINE_TEXT_MAX_CHARS
    assert (saved["status"], edited["revision"]) == ("saved", 2)
    assert current["body"] == second and earlier["body"] == first
    assert reviewed["text"] == proposal and reviewed["current_page"]["body"] == second
    assert published["revision"] == 3
    assert _call(alice, knowledge_read, page="team/big")["body"] == proposal
