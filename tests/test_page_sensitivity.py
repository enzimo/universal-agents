"""Which personal knowledge pages are sensitive (ua_kernel.memory_sensitivity).

Covered: the store's rules for a page's mark (SQLite, and PostgreSQL when configured), an
instance upgraded from a release without marks, what prompts and knowledge tools show, the
agents' ``memory_marks`` tool with the notice to the person, the person's own choice from the
Knowledge page through the gateway and the team services, and the team transfer.
"""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from custom_agents import memory_marks as marks_runtime
from custom_agents.context_engine.kb_catalog import load_knowledge_catalog_snapshot
from custom_agents.context_engine.layer2_snapshot import (
    _diff_against_effective,
    build_layer2_snapshot_document,
    render_layer2_snapshot,
)
from custom_agents.context_engine.dream_context import build_dream_topic_map_snapshot
from custom_messages.contracts.control_v1 import KnowledgeCommandAction as A
from custom_messages.records.knowledge import CODE_CONFLICT, CODE_INVALID, KnowledgeError, PageKey
from custom_tools.providers import knowledge as knowledge_tools
from custom_tools.providers._memory_marks import memory_marks
from knowledge_base.service import DraftInput, KnowledgeService
from runtime_settings.knowledge import KnowledgeSettings
from storage.dream_topic_repository import create_dream_topic_repository
from storage.knowledge_repository import MARK_EXCERPT_CHARS, create_knowledge_repository
from tests.knowledge_support import BACKENDS, NOW, TEAM, knowledge_storage, person
from tests.knowledge_support import agent as agent_actor
from tests.test_memory_sensitivity import _notices
from tests.test_dream_topic_repository import _seed_topic_for_test
from tests.test_memory_tools import agent, call  # noqa: F401 - the shared agent fixture
from tests.test_strands_user_scope_tools import _signed_task_contexts  # noqa: F401 - signing keys
from tests.test_team_knowledge import team  # noqa: F401 - the gateway and team services on one store
from ua_kernel.knowledge.vocabulary import KnowledgeSpace
from ua_kernel.memory_sensitivity import SENSITIVE_MEMORY_RULE, PersonChoseMarkError

ANN = person("ann")
HELPER = agent_actor("agent_1", person="ann")


@pytest.fixture(params=BACKENDS)
def store(request, tmp_path):
    with knowledge_storage(request.param, tmp_path) as settings:
        yield create_knowledge_repository(settings)


@pytest.fixture
def service(store):
    return KnowledgeService(store, settings=KnowledgeSettings(), clock=lambda: NOW)


def _write(service, actor, name="house-sale", body="Asking price 400k.", *, base=0, space="personal", **fields):
    draft = DraftInput(title=fields.pop("title", "" if base else "House sale"), body=body, **fields)
    return service.write(actor, f"{space}/{name}", draft, base_revision=base).page


def _key(name="house-sale", space=KnowledgeSpace.PERSONAL) -> PageKey:
    return PageKey(TEAM, space, "ann" if space is KnowledgeSpace.PERSONAL else "", name)


def _set(store, value, by="agent", name="house-sale", **seen):
    return store.set_page_sensitivity(_key(name), value, set_by=by, now=NOW, **seen)


def _mark(store, name="house-sale"):
    page = store.get_page(_key(name))
    return page.sensitivity, page.sensitivity_set_by


# -- the store's rules ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "marked_by", "editor", "after"),
    [
        ("ordinary", "agent", HELPER, (None, None)),
        ("ordinary", "agent", ANN, (None, None)),
        ("ordinary", "person", HELPER, (None, None)),
        ("ordinary", "person", ANN, ("ordinary", "person")),
        ("sensitive", "agent", HELPER, ("sensitive", "agent")),
        ("sensitive", "person", HELPER, ("sensitive", "person")),
    ],
)
def test_new_text_or_a_new_note_sends_an_ordinary_page_back_to_review(store, service, value, marked_by, editor, after) -> None:
    for name, change in (
        ("edited", lambda: _write(service, editor, "edited", "Sold for 390k.", base=1)),
        ("noted", lambda: service.add_note(editor, "personal/noted", "The buyer is a colleague.")),
    ):
        _write(service, ANN, name)
        assert store.get_page(_key(name)).sensitive
        _set(store, value, marked_by, name)
        change()
        assert _mark(store, name) == after, name


def test_archiving_and_restoring_keep_the_mark_and_marking_makes_no_revision(store, service) -> None:
    page = _write(service, ANN)
    marked = _set(store, "ordinary")
    assert (marked.revision, marked.updated_at_utc) == (page.revision, page.updated_at_utc)
    service.archive(ANN, "personal/house-sale", base_revision=1, reason="Sold")
    with pytest.raises(KnowledgeError, match="no active page"):
        _set(store, "sensitive")
    service.write(ANN, "personal/house-sale", DraftInput(), base_revision=2)
    assert _mark(store) == ("ordinary", "agent")


def test_an_agent_never_changes_the_persons_mark_or_calls_a_sensitive_page_ordinary(store, service) -> None:
    _write(service, ANN)
    _set(store, "sensitive")
    with pytest.raises(PersonChoseMarkError):
        _set(store, "ordinary")
    assert service.mark(ANN, "personal/house-sale", "ordinary", base_revision=1).sensitivity_set_by == "person"
    with pytest.raises(PersonChoseMarkError, match="The person marked it ordinary"):
        _set(store, "sensitive")
    with pytest.raises(KnowledgeError):
        service.mark(HELPER, "personal/house-sale", "sensitive", base_revision=1)
    assert _mark(store) == ("ordinary", "person")


def test_nobody_marks_text_they_have_not_seen(store, service) -> None:
    _write(service, ANN)
    [listed] = store.list_personal_page_marks(team_id=TEAM, owner_person_id="ann")
    service.add_note(HELPER, "personal/house-sale", "The buyer is a colleague.")
    with pytest.raises(KnowledgeError) as noted:
        _set(store, "ordinary", record_digest=listed.record_digest)
    _write(service, HELPER, body="Sold.", base=1)
    with pytest.raises(KnowledgeError) as edited:
        service.mark(ANN, "personal/house-sale", "ordinary", base_revision=1)
    assert noted.value.code == edited.value.code == CODE_CONFLICT and _mark(store) == (None, None)


def test_team_pages_have_no_mark(store, service) -> None:
    page = _write(service, ANN, "deploys", space="team")
    assert page.sensitive is False
    with pytest.raises(KnowledgeError) as refused:
        service.mark(ANN, "team/deploys", "sensitive", base_revision=1)
    assert refused.value.code == CODE_INVALID


@pytest.mark.parametrize(
    ("target", "source", "after"),
    [("ordinary", "ordinary", "ordinary"), ("ordinary", "sensitive", "sensitive"), ("sensitive", "ordinary", "sensitive"),
     ("ordinary", None, None)],
)
def test_a_merged_page_keeps_the_more_careful_mark(store, service, target, source, after) -> None:
    for name, mark in (("target", target), ("source", source)):
        _write(service, ANN, name, f"About the {name}.")
        if mark:
            _set(store, mark, "person", name)
    service.merge(ANN, "personal/source", "personal/target", DraftInput(body="Both."), base_revision=1, source_revision=1)
    assert _mark(store, "target")[0] == after


def test_a_person_sees_only_their_own_pages_in_the_review_list(store, service) -> None:
    _write(service, ANN, body="x" * (MARK_EXCERPT_CHARS + 1))
    _write(service, person("bob"), "bobs")
    _write(service, ANN, "deploys", space="team")
    [listed] = store.list_personal_page_marks(team_id=TEAM, owner_person_id="ann")
    assert listed.reference() == "personal/house-sale" and listed.shortened and len(listed.excerpt) == MARK_EXCERPT_CHARS
    assert store.list_personal_page_marks(team_id="another_team", owner_person_id="ann") == []


def test_pages_to_review_come_before_all_others(store, service) -> None:
    _write(service, ANN, "older")
    _write(service, ANN, "newer")
    _set(store, "ordinary", name="newer")
    [first] = store.list_personal_page_marks(team_id=TEAM, owner_person_id="ann", limit=1)
    assert first.reference() == "personal/older"


def test_a_store_from_an_earlier_release_gains_the_mark_and_keeps_its_pages(tmp_path) -> None:
    with knowledge_storage("sqlite", tmp_path) as settings:
        service = KnowledgeService(create_knowledge_repository(settings), settings=KnowledgeSettings())
        _write(service, ANN)
        with sqlite3.connect(tmp_path / "knowledge.db") as conn:
            for column in ("sensitivity", "sensitivity_set_by", "sensitivity_told_at_utc"):
                conn.execute(f"ALTER TABLE knowledge_pages DROP COLUMN {column}")
        upgraded = create_knowledge_repository(settings)
        page = upgraded.get_page(_key())
        assert page.body == "Asking price 400k." and page.sensitive and _set(upgraded, "ordinary").sensitive is False


# -- what prompts and tools show ------------------------------------------------------


def _prompt(store, *, topics=()):
    return build_layer2_snapshot_document(
        agent_type="TeamArchitect", owner_canonical_user_id="ann", display_timezone="UTC", sections={},
        kb_catalog=load_knowledge_catalog_snapshot(knowledge_repository=store, team_id=TEAM, verified_person="ann"),
        dream_topic_map=build_dream_topic_map_snapshot(topics=topics, active_decisions_by_topic={}),
    )


def _diff(old, new):
    return _diff_against_effective(
        base_snapshot=old, deltas=[], live_snapshot=new, bank_status={}, kb_catalog_status="loaded",
        dream_topic_map_status="loaded",
    )


def test_the_prompt_marks_pages_and_explains_the_mark_without_any_facts(store, service) -> None:
    _write(service, ANN, "deploys", space="team")
    plain = _prompt(store)
    assert SENSITIVE_MEMORY_RULE not in render_layer2_snapshot(plain)

    _write(service, ANN)
    unreviewed = _prompt(store)
    text = render_layer2_snapshot(unreviewed)
    assert text.count(SENSITIVE_MEMORY_RULE) == 1 and "personal/house-sale — [sensitive] House sale" in text
    assert "team/deploys — House sale" in text
    # A prompt frozen without the rule, or with the page unmarked, must not stay in use.
    assert _diff(plain, unreviewed)[0] == "kb_page_marked_sensitive"

    _set(store, "ordinary")
    ordinary = _prompt(store)
    assert "[sensitive]" not in render_layer2_snapshot(ordinary)
    reason, changes = _diff(unreviewed, ordinary)
    assert reason is None and [change["kind"] for change in changes] == ["kb_page"]
    assert _diff(ordinary, unreviewed)[0] == "kb_page_marked_sensitive"


def test_a_topic_brings_the_rule_too_when_the_person_has_no_facts(tmp_path) -> None:
    with knowledge_storage("sqlite", tmp_path) as settings:
        topics = create_dream_topic_repository(settings)
        topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner="ann", title="House sale")
        store = create_knowledge_repository(settings)
        bare, with_topic = _prompt(store), _prompt(store, topics=[topic])
    assert render_layer2_snapshot(with_topic).count(SENSITIVE_MEMORY_RULE) == 1
    assert _diff(bare, with_topic)[0] == "dream_topic_marked_sensitive"


def test_knowledge_tools_say_which_personal_pages_are_sensitive(store, service, monkeypatch) -> None:
    _write(service, ANN, "deploys", space="team")
    _write(service, ANN, body="See [[team/deploys]].")
    monkeypatch.setattr(knowledge_tools, "get_agent_ref", lambda: SimpleNamespace())
    monkeypatch.setattr(knowledge_tools, "knowledge_service", lambda _agent: service)
    monkeypatch.setattr(knowledge_tools, "knowledge_actor", lambda _agent: HELPER)
    found = {row["page"]: row.get("sensitive") for row in json.loads(knowledge_tools.knowledge_search())["results"]}
    assert found == {"personal/house-sale": True, "team/deploys": None}
    assert json.loads(knowledge_tools.knowledge_read("personal/house-sale"))["sensitive"] is True
    assert json.loads(knowledge_tools.knowledge_history("personal/house-sale"))["sensitive"] is True
    assert json.loads(knowledge_tools.knowledge_read("team/deploys"))["linked_from"] == ["personal/house-sale [sensitive]"]


# -- marking by agents, and telling the person ----------------------------------------


@pytest.fixture
def lead(agent):  # noqa: F811
    """The shared agent working for usr_a, with the knowledge base on."""

    agent.stores.knowledge_repository = create_knowledge_repository(agent.task_manager.storage_settings)
    agent.knowledge_config = {"enabled": True}
    return agent


def _page_for(lead, slug: str, body: str = "Text.", *, by=None, base: int = 0):
    from dataclasses import replace

    service = KnowledgeService(lead.stores.knowledge_repository, settings=KnowledgeSettings())
    actor = replace(by or person("usr_a"), team_id=lead.team_id)
    return service.write(actor, f"personal/{slug}", DraftInput(title=slug, body=body), base_revision=base).page


def test_the_review_lists_marks_and_tells_pages_once(lead) -> None:
    _page_for(lead, "house-sale", "Asking price 400k.")
    _page_for(lead, "recipes")
    assert "Memories without a sensitivity mark: 2" in marks_runtime.review_marks_instruction(lead, "usr_a")
    pages = {page["page"]: page for page in call(memory_marks, action="list")["pages"]}
    assert pages["personal/house-sale"]["text"] == "Asking price 400k."

    result = call(memory_marks, action="mark", marks=[
        {"page": name, "record_digest": pages[name]["record_digest"], "sensitivity": value}
        for name, value in (("personal/house-sale", "sensitive"), ("personal/recipes", "ordinary"))
    ])
    assert result["marked"] == 2
    [notice] = _notices(lead)
    assert "- Page: house-sale" in notice.summary and "recipes" not in notice.summary
    assert marks_runtime.tell_person_about_marks(lead, "usr_a") == 0
    assert marks_runtime.review_marks_instruction(lead, "usr_a") == ""

    changed = _page_for(lead, "recipes", "Diet after the operation.", by=agent_actor("w", person="usr_a"), base=1)
    assert changed.sensitive
    stale = call(memory_marks, action="mark", marks=[
        {"page": "personal/recipes", "record_digest": pages["personal/recipes"]["record_digest"], "sensitivity": "sensitive"}])
    assert stale["results"][0]["error_code"] == "changed_since_read" and "1" in marks_runtime.review_marks_instruction(lead, "usr_a")


def test_bad_page_marks_are_explained_and_others_still_apply(lead) -> None:
    for mark in ({"page": "team/deploys", "record_digest": "x"}, {"page": "personal/a"}, {"page": "personal/a", "memory_id": 1}):
        assert memory_marks(action="mark", marks=[{**mark, "sensitivity": "sensitive"}])["status"] == "error"
    _page_for(lead, "recipes")
    [page] = call(memory_marks, action="list")["pages"]
    result = call(memory_marks, action="mark", marks=[
        {"page": "personal/missing", "record_digest": "x", "sensitivity": "sensitive"},
        {"page": "personal/recipes", "record_digest": page["record_digest"], "sensitivity": "ordinary"}])
    assert [row["ok"] for row in result["results"]] == [False, True]


@pytest.mark.parametrize("blocked", ["person", "agent"])
def test_a_block_on_the_knowledge_base_covers_page_marks(lead, monkeypatch, blocked) -> None:
    _page_for(lead, "recipes")
    [page] = call(memory_marks, action="list")["pages"]
    asked = []

    def holds(who, target, level, **fields):
        asked.append((who, target.id, level.value, fields["include_one_time"]))
        return who != blocked

    principal = SimpleNamespace(work_id="ctx", agent_type="TeamArchitect")
    people = {"person": SimpleNamespace(person_id="usr_a"), "agent": principal}
    service = SimpleNamespace(holds=lambda who, *args, **kw: holds(next(k for k, v in people.items() if v is who), *args, **kw))
    monkeypatch.setattr(marks_runtime, "runtime_access", lambda _agent: SimpleNamespace(service=service))
    monkeypatch.setattr(marks_runtime, "task_access", lambda _agent, _access: (principal, people["person"], "task_1"))
    assert call(memory_marks, action="list")["pages"] == []
    result = call(memory_marks, action="mark", marks=[
        {"page": "personal/recipes", "record_digest": page["record_digest"], "sensitivity": "ordinary"}])
    assert result["marked"] == 0 and "no access" in result["results"][0]["reason"]
    assert {row[1:] for row in asked} == {("fn:knowledge", "read", False), ("fn:knowledge", "write", False)}


def test_pages_are_left_alone_while_the_knowledge_base_is_off(lead) -> None:
    _page_for(lead, "recipes")
    lead.knowledge_config = {"enabled": False}
    assert marks_runtime.review_marks_instruction(lead, "usr_a") == ""
    assert call(memory_marks, action="list")["pages"] == []


# -- the person's own choice, from the Knowledge page ---------------------------------


@pytest.mark.asyncio
async def test_a_person_marks_their_own_page_from_the_knowledge_page(team) -> None:  # noqa: F811
    saved = (await team.write("alice", "personal", title="Travel", body="Window seats.")).result.page
    assert (saved.sensitivity, saved.marked_by) == ("", "")
    marked = await team.send("alice", action=A.MARK, space="personal", page="travel", sensitivity="ordinary", base_revision=1)
    assert marked.success and (marked.result.page.sensitivity, marked.result.page.marked_by) == ("ordinary", "person")
    assert marked.result.page.revision == 1
    listed = await team.send("alice", action=A.LIST, space="personal")
    assert listed.result.pages[0].sensitivity == "ordinary"

    await team.write("alice", "personal", page="travel", base_revision=1, body="Aisle seats.")
    stale = await team.send("alice", action=A.MARK, space="personal", page="travel", sensitivity="sensitive", base_revision=1)
    other = await team.send("bob", action=A.MARK, space="personal", page="travel", sensitivity="sensitive", base_revision=2)
    shared = await team.send("alice", action=A.MARK, space="team", page="travel", sensitivity="sensitive", base_revision=1)
    assert (stale.error_code, other.error_code, shared.error_code) == ("conflict", "not_found", "invalid_request")
    assert (await team.send("alice", action=A.READ, space="personal", page="travel")).result.page.sensitivity == "ordinary"


# -- the team transfer ----------------------------------------------------------------


def test_marks_travel_and_older_exports_arrive_unmarked(store, service) -> None:
    from team_transfer.knowledge import KnowledgeSection, KnowledgeTable, _row_problem
    from team_transfer.sections import upgrade_records
    from ua_kernel.transfer.format import SectionDocumentV1

    _write(service, ANN)
    service.mark(ANN, "personal/house-sale", "ordinary", base_revision=1)
    [row] = store.export_rows("knowledge_pages")
    assert (row["sensitivity"], row["sensitivity_set_by"]) == ("ordinary", "person")
    assert _row_problem(KnowledgeTable.PAGE, row) == ""
    old = {key: value for key, value in row.items() if not key.startswith("sensitivity")}
    document = SectionDocumentV1(section="knowledge", schema_version=3, records=[{"table": "page", "row": old}])
    [upgraded] = upgrade_records(document, KnowledgeSection.schema_version)
    assert upgraded["row"]["sensitivity"] is None and _row_problem(KnowledgeTable.PAGE, upgraded["row"]) == ""
    assert "refuses" in _row_problem(KnowledgeTable.PAGE, {**row, "sensitivity": "secret"})
