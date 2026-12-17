"""Advance approval in the knowledge service: where an agent's team change goes (``may_publish`` port).

The access decision itself is ``access_control.knowledge_publish`` (real Cedar
in ``tests/test_knowledge_advance_approval.py``); here a stand-in port answers,
so these tests cover the service's rules: with approval a change without
review flags is applied at once with a fixed history entry, flagged changes
still wait, and the port is asked only for agents' team changes in work for a
person.
"""

from __future__ import annotations

import pytest

from custom_messages.records.knowledge import KnowledgeActor
from knowledge_base.service import PUBLISHED_WITH_ADVANCE_APPROVAL, DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ChangeKind, ContributionKind, PageStatus
from runtime_settings.knowledge import KnowledgeSettings
from storage.knowledge_repository import create_knowledge_repository
from tests.knowledge_support import agent, knowledge_storage, person


class Approval:
    """A stand-in ``may_publish`` port that records who it was asked about."""

    def __init__(self, answer: bool) -> None:
        self.answer = answer
        self.asked: list[KnowledgeActor] = []

    def __call__(self, actor: KnowledgeActor) -> bool:
        self.asked.append(actor)
        return self.answer


@pytest.fixture
def storage(tmp_path):
    with knowledge_storage("sqlite", tmp_path) as settings:
        yield settings


def service(storage, approval: Approval) -> KnowledgeService:
    return KnowledgeService(create_knowledge_repository(storage), settings=KnowledgeSettings(), may_publish=approval)


def test_with_advance_approval_team_writes_notes_and_archives_apply_at_once_with_fixed_history(storage):
    svc = service(storage, Approval(True))
    alice = agent("w1", person="alice")
    created = svc.write(alice, "team/tool-dnd-kit", DraftInput(title="dnd-kit", body="Drag and drop."),
                        change_summary="Alice asked for this while planning her move")
    assert not created.pending and created.page.reference() == "team/tool-dnd-kit"
    edited = svc.write(alice, "team/tool-dnd-kit", DraftInput(body="Drag and drop for React."),
                       base_revision=created.page.revision)
    assert not edited.pending and edited.page.revision == 2
    noted = svc.add_note(alice, "team/tool-dnd-kit", "Check the accessibility guide.")
    assert noted.note is not None and noted.contribution is None
    archived = svc.archive(alice, "team/tool-dnd-kit", base_revision=2, reason="Alice no longer needs this")
    assert archived.page.status is PageStatus.ARCHIVED

    # The agent's own words about work for one person never reach team history.
    history = [revision.change_summary for revision in svc.history(agent("sys"), "team/tool-dnd-kit")[1]]
    assert history == [
        PUBLISHED_WITH_ADVANCE_APPROVAL[ChangeKind.ARCHIVE],
        PUBLISHED_WITH_ADVANCE_APPROVAL[ChangeKind.EDIT],
        PUBLISHED_WITH_ADVANCE_APPROVAL[ChangeKind.CREATE],
    ]
    assert svc.count_pending_contributions(person("alice")) == 0


def test_flagged_details_wait_for_review_even_with_advance_approval(storage):
    approval = Approval(True)
    svc = service(storage, approval)
    alice = agent("w1", person="alice")
    flagged = svc.write(alice, "team/maintainers", DraftInput(title="Maintainers", body="Ask maintainer@example.com."))
    assert flagged.pending and flagged.contribution.kind is ContributionKind.CREATE
    assert flagged.review_kinds == ("email_address",)
    assert approval.asked == [], "a flagged change is proposed without an access check"
    assert svc.search(agent("sys"), query="maintainers") == []


def test_without_advance_approval_agents_still_propose(storage):
    svc = service(storage, Approval(False))
    alice = agent("w1", person="alice")
    page = svc.write(agent("sys"), "team/ci", DraftInput(title="CI", body="CI runs on push.")).page
    assert svc.write(alice, "team/new", DraftInput(title="New", body="Text.")).pending
    assert svc.add_note(alice, "team/ci", "Nightly too.").pending
    assert svc.archive(alice, "team/ci", base_revision=page.revision, reason="Replaced").pending
    assert svc.count_pending_contributions(person("alice")) == 3


def test_the_port_is_asked_only_for_agents_team_changes_in_work_for_a_person(storage):
    approval = Approval(True)
    svc = service(storage, approval)
    svc.write(agent("sys"), "team/system-page", DraftInput(title="System", body="Work for nobody."))
    svc.write(agent("w1", person="alice"), "personal/notes", DraftInput(title="Notes", body="Mine."))
    svc.write(person("alice"), "team/by-a-person", DraftInput(title="Person", body="Edited in the gateway."))
    assert approval.asked == []
    svc.write(agent("w1", person="alice"), "team/by-an-agent", DraftInput(title="Agent", body="For Alice."))
    assert [actor.work_person_id for actor in approval.asked] == ["alice"]


def test_advance_approval_does_not_lift_write_limits(storage):
    settings = KnowledgeSettings(limits={"new_pages_per_work": 1})
    svc = KnowledgeService(create_knowledge_repository(storage), settings=settings, may_publish=Approval(True))
    alice = agent("w1", person="alice", work_id="request-1")
    svc.write(alice, "team/first", DraftInput(title="First", body="One."))
    with pytest.raises(Exception) as limited:
        svc.write(alice, "team/second", DraftInput(title="Second", body="Two."))
    assert "limit" in str(limited.value).lower()
