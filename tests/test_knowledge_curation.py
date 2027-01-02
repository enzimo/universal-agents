"""The curator's tools and the knowledge recall step."""

from __future__ import annotations

import asyncio
import json

import pytest

from custom_agents.memory_plugins.base import MemoryPluginContext
from custom_agents.memory_plugins.hydration import KnowledgeRecallPlugin
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.providers.knowledge import knowledge_history, knowledge_write
from custom_tools.providers.knowledge import knowledge_read
from tests.task_work_support import set_agent_ref
from custom_tools.providers.knowledge_curation import (
    knowledge_activity_report,
    knowledge_problems,
    list_pending_contributions,
    publish_contribution,
    read_contribution,
    revert_knowledge_page,
)
from custom_messages.records.knowledge import (
    CODE_CONFLICT,
    CODE_FROZEN,
    CODE_INVALID,
    CODE_NOT_FOUND,
    CODE_SCOPE,
    KnowledgeError,
)
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ContributionStatus, PageStatus
from runtime_settings.knowledge import KnowledgeSettings
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import BACKENDS, NOW, TEAM, agent, knowledge_storage, person
from tests.test_knowledge_tools import _Agent, _call
from tests.test_knowledge_tools import _signed_task_contexts  # noqa: F401 - autouse fixture
from tests.tool_result_support import sdk_tool_result, tool_json


def _sdk_result(agent, tool, **inputs):
    set_agent_ref(agent)
    try:
        return asyncio.run(sdk_tool_result(tool, inputs))
    finally:
        set_agent_ref(None)


def test_curator_publication_refusal_fails_the_call_and_preserves_the_current_page(tmp_path):
    db = tmp_path / "knowledge.db"
    team_run = _Agent(db, signed_for=None)
    curator = _Agent(db, signed_for="alice")
    curator.named_agent_type = "KnowledgeCuratorAgent"
    _call(team_run, knowledge_write, page="team/guide", title="Guide", body="Initial guide.")
    pending = _call(curator, knowledge_write, page="team/guide", body="Proposed guide.", base_revision=1)
    _call(team_run, knowledge_write, page="team/guide", body="Newer guide.", base_revision=1)

    refused = _sdk_result(curator, publish_contribution, contribution_id=pending["contribution_id"])

    assert refused["status"] == "error", refused
    assert tool_json(refused)["error_code"] == CODE_CONFLICT
    page = _call(team_run, knowledge_read, page="team/guide")
    assert (page["body"], page["revision"]) == ("Newer guide.", 2)
    applied = _sdk_result(curator, publish_contribution, contribution_id=pending["contribution_id"],
                          body="Merged guide.", base_revision=2)
    assert applied["status"] == "success", applied
    assert tool_json(applied)["status"] == "published"
    page = _call(team_run, knowledge_read, page="team/guide")
    assert (page["body"], page["revision"]) == ("Merged guide.", 3)


class Clock:
    def __init__(self) -> None:
        self.now = NOW

    def __call__(self):
        return self.now


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    with knowledge_storage(request.param, tmp_path) as settings:
        yield create_knowledge_repository(settings)


def service(store, clock=None) -> KnowledgeService:
    return KnowledgeService(store, settings=KnowledgeSettings(), clock=clock or Clock())


def draft(body: str, title: str = "Page") -> DraftInput:
    return DraftInput(title=title, body=body)


def test_publishing_an_archive_keeps_every_field_of_the_current_page(store):
    svc = service(store)
    svc.write(person("bob"), "team/old-link", draft("Old reference."))
    svc.write(person("bob"), "team/current-link", draft("Current reference."))
    page = svc.write(
        person("bob"), "team/guide",
        DraftInput(title="Old guide", body="See [[old-link]].", summary="Old overview", page_type="how-to", tags=["old"]),
    ).page
    pending = svc.archive(agent("writer", person="alice"), "team/guide", base_revision=page.revision, reason="Replaced").contribution
    current = svc.write(
        person("bob"), "team/guide",
        DraftInput(title="Current guide", body="See [[current-link]].", summary="Current overview", page_type="decision", tags=["current"]),
        base_revision=page.revision,
    ).page

    with pytest.raises(KnowledgeError) as stale:
        svc.publish_contribution(person("alice"), pending.contribution_id)
    assert stale.value.code == CODE_CONFLICT
    with pytest.raises(KnowledgeError) as edited:
        svc.publish_contribution(person("alice"), pending.contribution_id, draft=DraftInput(body="An archive edit."), base_revision=current.revision)
    assert edited.value.code == CODE_INVALID

    archived = svc.publish_contribution(person("alice"), pending.contribution_id, base_revision=current.revision).page

    assert archived.status is PageStatus.ARCHIVED and archived.revision == current.revision + 1
    assert (archived.title, archived.body, archived.summary, archived.page_type, archived.tags) == (
        current.title, current.body, current.summary, current.page_type, current.tags
    )
    assert [link.slug for link in svc.page_links(archived, archived.body)] == ["current-link"]
    assert svc.get_contribution(person("alice"), pending.contribution_id).status is ContributionStatus.PUBLISHED


def test_notes_are_resolved_or_dismissed_only_where_the_curator_may_see_them(store):
    svc = service(store)
    system = agent("sys")
    svc.write(system, "team/release", draft("Steps."))
    svc.add_note(system, "team/release", "Step 3 changed.")
    alice = agent("w", person="alice")
    svc.write(alice, "personal/notes", draft("Mine."))
    svc.add_note(alice, "personal/notes", "Private observation.")
    team_note = svc.open_notes(agent("curator"), space="team")[0]
    private_note = svc.open_notes(alice, space="personal")[0]
    with pytest.raises(KnowledgeError) as other_person:
        svc.resolve_note(agent("curator", person="bob"), private_note.note_id, merged=True)
    assert other_person.value.code == CODE_NOT_FOUND
    svc.resolve_note(agent("curator"), team_note.note_id, merged=True)
    assert svc.open_notes(agent("curator"), space="team") == []
    svc.resolve_note(agent("curator", person="alice"), private_note.note_id, merged=False)


def test_freeze_stops_agents_and_revert_restores_an_earlier_revision(store):
    svc = service(store)
    system = agent("sys")
    page = svc.write(system, "team/policy", draft("Squash merges.")).page
    page = svc.write(agent("other"), "team/policy", draft("Merge commits, always, forever."), base_revision=page.revision).page
    curator = agent("curator")
    svc.freeze(curator, "team/policy", minutes=60)
    with pytest.raises(KnowledgeError) as frozen:
        svc.write(system, "team/policy", draft("Rebase."), base_revision=page.revision)
    assert frozen.value.code == CODE_FROZEN
    reverted = svc.revert(curator, "team/policy", to_revision=1, base_revision=page.revision, reason="Undo the looping edit").page
    assert reverted.revision == 3 and reverted.body == "Squash merges."
    with pytest.raises(KnowledgeError) as invalid:
        svc.revert(curator, "team/policy", to_revision=3, base_revision=3, reason="x")
    assert invalid.value.code == CODE_INVALID
    # One way to lift a freeze: unfreeze. A freeze of zero minutes is refused, not a lift.
    with pytest.raises(KnowledgeError) as zero:
        svc.freeze(curator, "team/policy", minutes=0)
    assert zero.value.code == CODE_INVALID and store.get_page_by_id(page.page_id).frozen_until_utc
    assert svc.unfreeze(curator, "team/policy").frozen_until_utc is None
    with pytest.raises(KnowledgeError) as not_frozen:
        svc.unfreeze(curator, "team/policy")
    assert not_frozen.value.code == CODE_INVALID
    assert svc.write(system, "team/policy", draft("Rebase."), base_revision=3).page.revision == 4


def test_curator_tools_show_only_the_runs_own_person(tmp_path):
    db = tmp_path / "kb.db"
    system = _Agent(db, signed_for=None)
    alice = _Agent(db, signed_for="alice")
    bob = _Agent(db, signed_for="bob")
    _call(system, knowledge_write, page="team/ci", title="CI", body="CI runs on push.")
    proposed = _call(alice, knowledge_write, page="team/ci", body="CI runs on push. Alice's laptop is slow.", base_revision=1)
    alice_curator = _Agent(db, signed_for="alice")
    alice_curator.named_agent_type = "KnowledgeCuratorAgent"
    listed = _call(alice_curator, list_pending_contributions)
    assert [c["contribution_id"] for c in listed["contributions"]] == [proposed["contribution_id"]]
    assert _call(bob, list_pending_contributions)["contributions"] == []
    detail = _call(alice_curator, read_contribution, contribution_id=proposed["contribution_id"])
    assert detail["current_page"]["body"] == "CI runs on push." and "laptop" in detail["text"]
    published = _call(alice_curator, publish_contribution, contribution_id=proposed["contribution_id"], body="CI runs on push.  Faster runners help.")
    assert published["status"] == "published" and published["revision"] == 2
    report = _call(alice_curator, knowledge_activity_report, hours=1)
    assert "alice" not in json.dumps(report)
    _call(system, knowledge_write, page="team/ci-copy", title="CI", body="CI runs on push. Faster runners help.")
    problems = _call(alice_curator, knowledge_problems)
    assert problems["duplicate_pages"] == [{"page": "team/ci", "duplicate": "team/ci-copy"}]


def test_a_persons_curator_cannot_revert_a_team_page_or_publish_a_private_reason(tmp_path):
    db = tmp_path / "kb.db"
    system = _Agent(db, signed_for=None)
    alice = _Agent(db, signed_for="alice")
    alice.named_agent_type = "KnowledgeCuratorAgent"
    bob = _Agent(db, signed_for="bob")
    _call(system, knowledge_write, page="team/policy", title="Policy", body="Squash merges.")
    _call(system, knowledge_write, page="team/policy", body="Merge commits.", base_revision=1)
    private_reason = "Alice suffers depression; contact alice@example.org for details."

    refused = _call(
        alice, revert_knowledge_page, page="team/policy", to_revision=1, base_revision=2, reason=private_reason
    )
    assert refused["error_code"] == CODE_SCOPE
    history = _call(bob, knowledge_history, page="team/policy")
    assert history["current_revision"] == 2
    assert private_reason not in json.dumps([refused, history])


def _context(store, person: str | None, text: str) -> MemoryPluginContext:
    return MemoryPluginContext(
        agent_id="lead",
        team_id=TEAM,
        named_agent_type="TeamArchitect",
        task=Task(task_type=MessageMetaType.REQUEST, problem_statement=text),
        msg_meta=MessageMeta(),
        canonical_user_id=person,
        request_timezone=None,
        current_utc=NOW.isoformat(),
        conversation_id=None,
        gateway_context=None,
        knowledge_repository=store,
        config={},
    )


def test_recall_lists_matching_pages_the_verified_person_may_see(store):
    svc = service(store)
    svc.write(agent("sys"), "team/deploy", DraftInput(title="Deploying", body="Deploy with docker compose.", summary="How we deploy."))
    svc.write(agent("w", person="alice"), "personal/deploy-notes", draft("My deploy checklist.", title="My deploy notes"))
    plugin = KnowledgeRecallPlugin()
    for_alice = plugin.hydrate(_context(store, "alice", "How do I deploy the gateway?"))[0].text
    assert "team/deploy: Deploying (How we deploy.)" in for_alice and "personal/deploy-notes" in for_alice
    for_bob = plugin.hydrate(_context(store, "bob", "How do I deploy the gateway?"))[0].text
    assert "personal/deploy-notes" not in for_bob
    for_nobody = plugin.hydrate(_context(store, None, "deploy"))[0].text
    assert "personal/" not in for_nobody
    assert plugin.hydrate(_context(store, "alice", "unrelated words entirely")) == []
    assert not plugin.enabled({}, _context(None, "alice", "deploy"))


def test_resolve_note_handles_beyond_100_open_notes_cross_team_disabled_and_concurrent_resolution(store):
    from dataclasses import replace
    from custom_messages.records.knowledge import CODE_DISABLED
    from runtime_settings.knowledge import KnowledgeSettings

    svc = service(store)
    alice = person("alice")
    page = svc.write(alice, "team/busy-page", draft("Body.")).page
    assert page is not None

    notes = [svc.add_note(alice, "team/busy-page", f"Note #{idx}").note for idx in range(105)]
    last_note = notes[-1]
    assert last_note is not None

    # Another team's actor cannot resolve this team's note.
    other_team_curator = replace(agent("curator"), team_id="team_other")
    with pytest.raises(KnowledgeError) as wrong_team:
        svc.resolve_note(other_team_curator, last_note.note_id, merged=True)
    assert wrong_team.value.code == CODE_NOT_FOUND

    # Resolving note #105 succeeds even when more than 100 open notes exist.
    svc.resolve_note(agent("curator"), last_note.note_id, merged=True)

    # A second / concurrent resolution of the same note raises CODE_NOT_FOUND rather than silently succeeding.
    with pytest.raises(KnowledgeError) as already_resolved:
        svc.resolve_note(agent("curator"), last_note.note_id, merged=True)
    assert already_resolved.value.code == CODE_NOT_FOUND

    # Disabled knowledge service refuses open_notes and resolve_note.
    disabled_svc = KnowledgeService(store, settings=KnowledgeSettings(enabled=False))
    with pytest.raises(KnowledgeError) as disabled_open:
        disabled_svc.open_notes(agent("curator"), space="team")
    assert disabled_open.value.code == CODE_DISABLED
    with pytest.raises(KnowledgeError) as disabled_resolve:
        disabled_svc.resolve_note(agent("curator"), notes[0].note_id, merged=False)
    assert disabled_resolve.value.code == CODE_DISABLED
