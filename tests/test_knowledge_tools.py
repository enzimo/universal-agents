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
        self.task_manager.db_path = str(db_path)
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


def test_agent_tools_search_read_and_refuse_changes_on_saved_ask_pages(tmp_path):
    """A7: agents search/read saved Ask pages for their person, cannot modify them, and may archive."""

    from pathlib import Path

    from custom_messages.records.knowledge import KnowledgeActor
    from custom_tools.providers.knowledge_curation import (
        freeze_knowledge_page,
        merge_knowledge_pages,
        revert_knowledge_page,
    )
    from knowledge_base.service import DraftInput, KnowledgeService
    from runtime_settings.knowledge import KnowledgeSettings
    from ua_kernel.knowledge.vocabulary import ActorKind
    from visual_language.ask_conversation import (
        ASK_CONVERSATION_TAG,
        AskConversationMeta,
        render_ask_conversation_front_matter,
    )

    from storage.config import resolve_storage_settings

    db = tmp_path / "kb.db"
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db)}})
    meta = AskConversationMeta(
        started_at="2026-12-17T09:00:00Z",
        ended_at="2026-12-17T09:05:00Z",
        message_count=2,
        thread_id="deadbeef1234",
        conversation_id="conv_ask_a7",
        thread_name="Ask · Knowledge · Alice",
    )
    saved_body = (
        render_ask_conversation_front_matter(meta)
        + "## You · 2026-12-17 09:00 UTC\n\nHow does rollback work?\n\n"
        + "## Team lead · 2026-12-17 09:05 UTC\n\nFollow the release checklist.\n"
    )
    person_actor = KnowledgeActor(
        kind=ActorKind.PERSON,
        actor_id="alice",
        team_id=TEAM,
        display_name="Alice",
        work_person_id="alice",
    )
    svc = KnowledgeService(create_knowledge_repository(settings), settings=KnowledgeSettings(enabled=True))
    saved = svc.save_ask_conversation(
        person_actor,
        "ask-20261217-0900-rollback-deadbe",
        DraftInput(
            title="How does rollback work?",
            tags=[ASK_CONVERSATION_TAG],
            body=saved_body,
        ),
    ).page
    assert saved is not None
    page_ref = saved.reference()

    # Open agents' tasks after the page was saved (realistic order; avoids concurrent-edit conflict).
    alice = _Agent(db, signed_for="alice")
    bob = _Agent(db, signed_for="bob")
    system = _Agent(db, signed_for=None)

    # Create an ordinary personal page for alice so merge tests can target/source it.
    other = _call(alice, knowledge_write, page="personal/release-notes", title="Release notes", body="Ordinary note.")
    assert other["ok"] is True

    # Alice's agent finds and reads the saved Ask conversation page across space='all', 'personal', and tag.
    found_all = _call(alice, knowledge_search, query="rollback", space="all")
    assert any(hit["page"] == page_ref for hit in found_all["results"])
    found_tag = _call(alice, knowledge_search, space="personal", tag=ASK_CONVERSATION_TAG)
    assert [hit["page"] for hit in found_tag["results"]] == [page_ref]
    read = _call(alice, knowledge_read, page=page_ref)
    assert read["ok"] is True
    assert "How does rollback work?" in read["body"]

    # Another person's agent and system work cannot see Alice's saved Ask page.
    assert _call(bob, knowledge_search, query="rollback", space="all")["results"] == []
    assert _call(bob, knowledge_read, page=page_ref)["ok"] is False
    assert _call(system, knowledge_search, query="rollback", space="all")["results"] == []

    # Every change tool refuses the saved Ask page with not_allowed and a plain message.
    edit_refused = _call(alice, knowledge_write, page=page_ref, body="Edited.", base_revision=saved.revision)
    assert edit_refused["ok"] is False and edit_refused["error_code"] == "not_allowed"
    assert "read-only" in edit_refused["message"].lower()

    forge_refused = _call(
        alice,
        knowledge_write,
        page="personal/forged-ask",
        title="Forged",
        body=saved_body,
    )
    assert forge_refused["ok"] is False and forge_refused["error_code"] == "not_allowed"

    note_refused = _call(alice, knowledge_add_note, page=page_ref, note="Extra note.")
    assert note_refused["ok"] is False and note_refused["error_code"] == "not_allowed"

    revert_refused = _call(
        alice, revert_knowledge_page, page=page_ref, to_revision=1, base_revision=saved.revision, reason="revert"
    )
    assert revert_refused["ok"] is False and revert_refused["error_code"] == "not_allowed"

    merge_from_refused = _call(
        alice,
        merge_knowledge_pages,
        source=page_ref,
        target="personal/release-notes",
        body="Merged.",
        base_revision=other["revision"],
        source_revision=saved.revision,
    )
    assert merge_from_refused["ok"] is False and merge_from_refused["error_code"] == "not_allowed"

    merge_into_refused = _call(
        alice,
        merge_knowledge_pages,
        source="personal/release-notes",
        target=page_ref,
        body="Merged.",
        base_revision=saved.revision,
        source_revision=other["revision"],
    )
    assert merge_into_refused["ok"] is False and merge_into_refused["error_code"] == "not_allowed"

    freeze_refused = _call(alice, freeze_knowledge_page, page=page_ref, minutes=60)
    assert freeze_refused["ok"] is False and freeze_refused["error_code"] == "not_allowed"

    # Archiving remains allowed and removes the page from active search results.
    archived = _call(alice, knowledge_archive, page=page_ref, base_revision=saved.revision, reason="No longer needed")
    assert archived["ok"] is True and archived["page_status"] == "archived"
    assert _call(alice, knowledge_search, query="rollback", space="all")["results"] == []

    # Prompt instructions and tool docs tell TeamLead and KnowledgeCurator that saved Ask conversations
    # are read-only and must not be archived unless the person asks (C05/C40).
    root = Path(__file__).resolve().parents[1]
    lead_prompt = (root / "ua_definitions" / "agent_definitions" / "prompts" / "team_architect.md").read_text("utf-8")
    curator_prompt = (root / "ua_definitions" / "agent_definitions" / "prompts" / "knowledge_curator.md").read_text("utf-8")
    assert "ask-conversation" in lead_prompt and "read-only" in lead_prompt and "cite" in lead_prompt
    assert "only archiving is allowed" not in lead_prompt
    assert "do not archive one unless the person asks you to" in lead_prompt
    assert "ask-conversation" in curator_prompt and "ask-conversation-part" in curator_prompt
    assert "read-only" in curator_prompt
    assert "archive" in curator_prompt and "leave them to" in curator_prompt
    assert "unless the person asks you to" in curator_prompt
    archive_doc = knowledge_archive.__doc__ or ""
    assert "ask-conversation" in archive_doc and "ask-conversation-part" in archive_doc
    assert "unless the person asks you to" in archive_doc


def test_knowledge_tools_support_topic_path_write_topic_only_edit_and_scoped_search(tmp_path):
    db = str(tmp_path / "kb.db")
    alice = _Agent(db, signed_for="alice")
    system = _Agent(db, signed_for=None)

    created = _call(
        system,
        knowledge_write,
        page="team/deploy-checklist",
        title="Deploy Checklist",
        body="Verify canary rollout before full traffic.",
    )
    assert created["ok"] is True

    # Topic-only edit via knowledge_write succeeds with agent limits active.
    categorized = _call(
        system,
        knowledge_write,
        page="team/deploy-checklist",
        topic_path="team/engineering/deployments",
        base_revision=created["revision"],
        change_summary="Assign hierarchical topic",
    )
    assert categorized["ok"] is True

    read_back = _call(system, knowledge_read, page="team/deploy-checklist")
    assert read_back["ok"] is True
    assert read_back["topic_path"] == "team/engineering/deployments"

    _call(
        alice,
        knowledge_write,
        page="personal/flight-prefs",
        title="Flight Prefs",
        body="Prefer window seats for canary trips.",
        topic_path="personal/travel",
    )

    team_hits = _call(alice, knowledge_search, query="canary", topic_path="team/engineering")
    assert [hit["page"] for hit in team_hits["results"]] == ["team/deploy-checklist"]
    assert team_hits["results"][0]["topic_path"] == "team/engineering/deployments"

    personal_hits = _call(alice, knowledge_search, query="canary", topic_path="personal/travel")
    assert [hit["page"] for hit in personal_hits["results"]] == ["personal/flight-prefs"]
    assert personal_hits["results"][0]["topic_path"] == "personal/travel"
