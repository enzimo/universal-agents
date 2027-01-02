"""Sensitive memories: the mark, who may change it, what the prompt shows, and telling the person.

Real stores throughout (SQLite, and PostgreSQL in the live tests): personal facts
(``storage.pinned_memory_repository``), Dream topics (``storage.dream_topic_repository``), the
``memory_marks`` tool and the Inbox notice. What a model does with the marks was measured
separately (ua-architecture, ``research/2027-01-01-memory-use``).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest

from assistant_gateway.application.interactive_submission import GatewayInteractiveSubmissionService
from assistant_gateway.application.request_context import GatewayRequestRoute
from assistant_gateway.channel_bridge import ChannelBridge
from assistant_gateway.translation import ChannelInboundMessage
from custom_agents import memory_marks as marks_runtime
from custom_agents.context_engine.dream_context import build_dream_topic_map_snapshot
from custom_agents.context_engine.layer2_snapshot import (
    _diff_against_effective,
    build_fact_entries,
    build_layer2_snapshot_document,
    render_layer2_snapshot,
)
from custom_agents.pinned_memory_runtime import parse_pinned_memory_command
from custom_agents.prompt_context_sanitization import render_current_request_context
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from custom_tools.providers import _memory_marks
from custom_tools.providers._memory_marks import memory_marks
from custom_tools.providers.memory import memory
from custom_tools.tool_results import result_text
from storage.access_repository import AccessRepository
from storage.change_ledger import ChangeWriter, ChangeWriterKind
from storage.dream_topic_repository import DreamDecisionMutation, create_dream_topic_repository
from storage.person_departure_repository import PersonDepartureRepository
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import PinnedMemoryInputError, create_pinned_memory_repository
from tests.test_dream_topic_repository import (
    ALICE,
    TEAM as DREAM_TEAM,
    _postgres_storage,
    _seed_conversation_with_turns,
    _seed_topic_for_test,
)
from storage.config import resolve_storage_settings
from tests.test_access_request_tools import storage as access_storage
from tests.test_memory_tools import agent, call  # noqa: F401 - the shared agent fixture
from tests.test_strands_user_scope_tools import _signed_task_contexts  # noqa: F401 - signing keys
from ua_kernel.memory_sensitivity import (
    GROUP_CHAT_LINE,
    PRIVATE_CHAT_LINE,
    SENSITIVE_MEMORY_RULE,
    UNKNOWN_SCHEDULE_CHAT_LINE,
    PersonChoseMarkError,
    SensitivityMark,
    merged_mark,
    next_mark,
)

storage = access_storage
REPO = Path(__file__).resolve().parents[1]
PERSON = MemoryWriter("team_a", ChangeWriter(ChangeWriterKind.PERSON, person_id="ann"))
AGENT = MemoryWriter.system("team_a")


def _sqlite(tmp_path: Path):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "task_history.db")}})


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=[pytest.mark.live, pytest.mark.postgres])])
def settings(request, tmp_path: Path):
    if request.param == "sqlite":
        yield _sqlite(tmp_path)
    else:
        with _postgres_storage() as postgres:
            yield postgres


@pytest.fixture
def facts(settings):
    return create_pinned_memory_repository(settings)


def _fact(facts, text: str = "Has diabetes.", **fields):
    return facts.create_usermem(canonical_user_id="ann", fact_text=text, capacity=10, writer=AGENT, **fields)


def _change(facts, memory_id: int = 1, *, writer=AGENT, by: str = "agent", **fields):
    return facts.replace_usermem(
        canonical_user_id="ann", memory_id=memory_id, writer=writer, sensitivity_set_by=by, **fields
    )


def _mark_of(facts, memory_id: int = 1) -> tuple[str | None, str | None]:
    row = next(row for row in facts.list_usermem(canonical_user_id="ann") if row.memory_id == memory_id)
    return row.sensitivity, row.sensitivity_set_by


# -- the rules ------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["ordinary", "sensitive"])
@pytest.mark.parametrize("marked_by", ["person", "agent"])
@pytest.mark.parametrize("editor", ["person", "agent"])
def test_new_words_need_a_new_review_unless_sensitive_or_the_persons_own(value, marked_by, editor) -> None:
    kept = value == "sensitive" or marked_by == editor == "person"
    after = next_mark(SensitivityMark(value, marked_by), None, set_by=editor, content_changed=True)
    assert after.value == (value if kept else None)


def test_two_memories_joined_keep_the_more_careful_mark() -> None:
    sensitive, ordinary, none = SensitivityMark("sensitive", "agent"), SensitivityMark("ordinary", "person"), SensitivityMark()
    assert merged_mark(ordinary, sensitive) == merged_mark(sensitive, none) == sensitive
    assert merged_mark(ordinary, none) == merged_mark(none, ordinary) == none
    assert merged_mark(ordinary, SensitivityMark("ordinary", "agent")) == ordinary


# -- facts ----------------------------------------------------------------------------


def test_an_agent_never_changes_the_persons_mark(facts) -> None:
    _fact(facts, sensitivity="sensitive")
    _change(facts, writer=PERSON, by="person", sensitivity="ordinary")
    assert _mark_of(facts) == ("ordinary", "person")

    with pytest.raises(PersonChoseMarkError):
        _change(facts, sensitivity="sensitive")
    # An edit that also names a mark saves the edit and leaves the person's mark.
    _change(facts, sensitivity="sensitive", tags=["health"])
    assert _mark_of(facts) == ("ordinary", "person")
    with pytest.raises(PersonChoseMarkError):
        _fact(facts, "Has a debt.", sensitivity="sensitive")
        _change(facts, 2, sensitivity="ordinary")  # Only the person says that something private may be mentioned.
    # The same mark from an agent does not take the person's choice over either.
    _change(facts, sensitivity="ordinary")
    assert _mark_of(facts) == ("ordinary", "person")


def test_undo_restores_a_mark_only_where_it_may(facts) -> None:
    _fact(facts, sensitivity="ordinary")
    edit = _change(facts, tags=["a"])
    _change(facts, writer=PERSON, by="person", sensitivity="sensitive")

    # Undoing an older edit that did not touch the mark keeps it.
    facts.undo_memory_event(edit.event_id, writer=AGENT)
    assert _mark_of(facts) == ("sensitive", "person")
    # An agent cannot undo the person's mark; the person can.
    again = _change(facts, writer=PERSON, by="person", sensitivity="ordinary")
    facts.undo_memory_event(again.event_id, writer=AGENT)
    assert _mark_of(facts) == ("ordinary", "person")
    last = _change(facts, writer=PERSON, by="person", sensitivity="sensitive")
    facts.undo_memory_event(last.event_id, writer=PERSON)
    assert _mark_of(facts) == ("ordinary", "person")


def test_a_deleted_fact_comes_back_with_its_mark(facts) -> None:
    _fact(facts, sensitivity="sensitive")
    deleted = facts.delete_usermem(canonical_user_id="ann", memory_id=1, writer=AGENT)
    facts.undo_memory_event(deleted.event_id, writer=AGENT)
    assert _mark_of(facts) == ("sensitive", "agent")


def test_team_facts_have_no_mark(facts) -> None:
    with pytest.raises(PinnedMemoryInputError):
        facts.create_coremem(team_id="team_a", fact_text="X", capacity=5, writer=AGENT, sensitivity="sensitive")


def test_stores_from_an_earlier_release_gain_the_mark_and_keep_everything(tmp_path) -> None:
    settings = _sqlite(tmp_path)  # PostgreSQL: scripts/run_tests.sh upgrade-postgres
    facts = create_pinned_memory_repository(settings)
    topics = create_dream_topic_repository(settings)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="Garden plans")
    _fact(facts, "Likes jazz.")
    before = _change(facts, tags=["music"])
    columns = ("sensitivity", "sensitivity_set_by", "sensitivity_told_at_utc")
    with sqlite3.connect(settings.sqlite.path) as conn:
        for table in ("pinned_memory_facts_active", "dream_topic_threads"):
            for column in columns:
                conn.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
        # Events saved then have no such keys.
        for event_id, *saved in conn.execute("SELECT event_id, before_json, after_json FROM pinned_memory_fact_events").fetchall():
            stripped = [json.dumps({k: v for k, v in json.loads(item).items() if k not in columns}) for item in saved]
            conn.execute("UPDATE pinned_memory_fact_events SET before_json = ?, after_json = ? WHERE event_id = ?", (*stripped, event_id))

    facts, topics = create_pinned_memory_repository(settings), create_dream_topic_repository(settings)
    assert _mark_of(facts) == (None, None)
    assert topics.get_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=topic.topic_id).sensitivity is None
    facts.undo_memory_event(before.event_id, writer=AGENT)  # a change made before the upgrade can still be undone
    _change(facts, sensitivity="ordinary")
    assert _mark_of(facts) == ("ordinary", "agent")


def test_the_command_marks_a_fact_and_refuses_anything_else() -> None:
    for text in ("/usermem mark 3 sensitive", "/usermem 3 mark sensitive"):
        command = parse_pinned_memory_command(text, bank="usermem")
        assert (command.action, command.memory_id, command.sensitivity, command.fact_text) == ("replace", 3, "sensitive", None)
    for bank, text in (("usermem", "/usermem mark 3 secret"), ("usermem", "/usermem mark 3"), ("coremem", "/coremem mark 3 sensitive")):
        with pytest.raises(PinnedMemoryInputError):
            parse_pinned_memory_command(text, bank=bank)


# -- Dream topics ---------------------------------------------------------------------


def _set(topics, topic_id: str, value: str, by: str = "agent"):
    return topics.set_topic_sensitivity(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=topic_id, sensitivity=value, set_by=by
    )


def test_topic_marks_follow_the_same_rules(settings, tmp_path) -> None:
    topics = create_dream_topic_repository(settings)
    art = tmp_path / "art"
    sale = _seed_topic_for_test(settings, art, topics, owner=ALICE, title="House sale")
    garden = _seed_topic_for_test(settings, art, topics, owner=ALICE, title="Garden plans")
    assert sale.sensitivity is None
    assert _set(topics, sale.topic_id, "sensitive", "person").sensitivity_set_by == "person"
    with pytest.raises(PersonChoseMarkError):
        _set(topics, sale.topic_id, "ordinary")
    assert _set(topics, "dtopic_unknown", "ordinary") is None

    _set(topics, garden.topic_id, "ordinary")
    topics.merge_topics(team_id=DREAM_TEAM, owner_scope_key=ALICE, source_topic_id=sale.topic_id, target_topic_id=garden.topic_id)
    merged = topics.get_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=garden.topic_id)
    assert (merged.sensitivity, merged.sensitivity_set_by) == ("sensitive", "person")


@pytest.mark.parametrize("decided", [True, False])
@pytest.mark.parametrize(("by", "after"), [("agent", None), ("person", "ordinary")])
def test_a_new_episode_sends_an_agents_ordinary_topic_back_to_review(settings, tmp_path, by, after, decided) -> None:
    topics = create_dream_topic_repository(settings)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="Weekend plans")
    _set(topics, topic.topic_id, "ordinary", by)
    _seed_conversation_with_turns(settings, tmp_path / "art", person=ALICE, conversation_id="conv_new", turns=[("more", "ok")])
    topics.commit_episode_with_turn_guards(
        team_id=DREAM_TEAM, owner_scope_key=ALICE, conversation_id="conv_new", turn_indices=[1], topic_id=topic.topic_id,
        episode_title="Weekend plans", episode_summary="More.",
        decisions=[DreamDecisionMutation(decision_key="trip", decision_text="See the clinic on Saturday",
                                         source_conversation_id="conv_new", source_turn_index=1,
                                         valid_from_utc="2026-12-20T00:00:00+00:00")] if decided else [],
    )
    assert topics.get_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=topic.topic_id).sensitivity == after


def test_only_the_person_calls_a_topic_with_outside_content_ordinary(settings, tmp_path) -> None:
    topics = create_dream_topic_repository(settings)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="Newsletter")
    topics.update_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=topic.topic_id, external_content_tainted=True)
    with pytest.raises(PersonChoseMarkError):
        _set(topics, topic.topic_id, "ordinary")
    assert _set(topics, topic.topic_id, "sensitive").sensitivity == "sensitive"
    assert _set(topics, topic.topic_id, "ordinary", "person").sensitivity == "ordinary"


def test_topic_marks_return_with_a_person_who_comes_back(settings, tmp_path) -> None:
    topics = create_dream_topic_repository(settings)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="House sale")
    _set(topics, topic.topic_id, "sensitive", "person")
    from storage.dream_topic_repository import hold_person_dream_topics_in_tx, restore_held_person_dream_topics_in_tx

    PersonDepartureRepository(settings)
    with topics._connect() as conn:
        conn.begin_write()
        hold_person_dream_topics_in_tx(conn, topics.dialect, team_id=DREAM_TEAM, person_id=ALICE)
        conn.commit()
    with topics._connect() as conn:
        conn.begin_write()
        restore_held_person_dream_topics_in_tx(conn, topics.dialect, team_id=DREAM_TEAM, person_id=ALICE)
        conn.commit()
    back = topics.get_topic(team_id=DREAM_TEAM, owner_scope_key=ALICE, topic_id=topic.topic_id)
    assert (back.sensitivity, back.sensitivity_set_by) == ("sensitive", "person")


# -- what the prompt shows ------------------------------------------------------------


def _snapshot(facts, topics=()):
    return build_layer2_snapshot_document(
        agent_type="TeamArchitect", owner_canonical_user_id="ann", display_timezone="UTC", sections={},
        usermem_facts=build_fact_entries(facts.list_usermem(canonical_user_id="ann"), bank="usermem", display_timezone_name="UTC"),
        dream_topic_map=build_dream_topic_map_snapshot(topics=topics, active_decisions_by_topic={}),
    )


def _diff(old, new):
    return _diff_against_effective(
        base_snapshot=old, deltas=[], live_snapshot=new, bank_status={"usermem": "loaded"}, dream_topic_map_status="loaded"
    )


def test_a_newly_sensitive_memory_replaces_the_frozen_prompt(facts, settings, tmp_path) -> None:
    _fact(facts, sensitivity="ordinary")
    topics = create_dream_topic_repository(settings)
    topic = _seed_topic_for_test(settings, tmp_path / "art", topics, owner=ALICE, title="House sale")
    topic = _set(topics, topic.topic_id, "ordinary")
    frozen = _snapshot(facts, [topic])
    text = render_layer2_snapshot(frozen)
    assert SENSITIVE_MEMORY_RULE in text and "[1] Has diabetes." in text and f"[{topic.topic_id}] House sale" in text

    _change(facts, sensitivity="sensitive")
    assert _diff(frozen, _snapshot(facts, [topic]))[0] == "memory_marked_sensitive:usermem"
    _change(facts, writer=PERSON, by="person", sensitivity="ordinary")
    marked = _set(topics, topic.topic_id, "sensitive")
    assert _diff(frozen, _snapshot(facts, [marked]))[0] == "dream_topic_marked_sensitive"
    assert f"[{topic.topic_id}] [sensitive] House sale" in render_layer2_snapshot(_snapshot(facts, [marked]))

    # The other way round nothing private is at stake, so the prompt keeps its cache and gets a delta.
    _change(facts, writer=PERSON, by="person", sensitivity="sensitive")
    sensitive = _snapshot(facts, [marked])
    _change(facts, writer=PERSON, by="person", sensitivity="ordinary")
    reason, changes = _diff(sensitive, _snapshot(facts, [topic]))
    assert reason is None and [change["line"][:16] for change in changes if change["kind"] == "fact"] == ["[1] Has diabetes"]


@pytest.mark.parametrize(
    ("mode", "private", "parent", "line"),
    [
        ("interactive", True, None, PRIVATE_CHAT_LINE),
        ("interactive", None, None, GROUP_CHAT_LINE),
        ("cron", None, None, UNKNOWN_SCHEDULE_CHAT_LINE),
        ("memory_review", None, None, None),
        ("interactive", True, "task_lead", None),
    ],
)
def test_the_request_says_who_reads_the_reply(mode, private, parent, line) -> None:
    task = Task(task_type=MessageMetaType.REQUEST, problem_statement="Hi", parent_task_id=parent)
    meta = MessageMeta(gateway_context=GatewayContext(delivery_mode=mode, private_chat=private))
    shown = [row for row in render_current_request_context(task, meta).splitlines() if row.startswith("- Chat:")]
    assert shown == ([line] if line else [])


def test_the_flag_survives_a_restart_and_is_stored_only_when_set() -> None:
    private = GatewayContext(delivery_mode="interactive", private_chat=True)
    assert GatewayContext.model_validate_json(private.model_dump_json()).private_chat is True
    assert "private_chat" not in GatewayContext(delivery_mode="cron").model_dump()
    assert "private_chat" not in json.dumps(GatewayContext.model_json_schema())


# -- from the chat to the request -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(("text", "files"), [("hello", []), ("", ["file"])])
async def test_the_bridge_passes_the_flag_on(text, files) -> None:
    sent: list[dict] = []

    async def send_user_message(_text, **fields):
        sent.append(fields)
        return SimpleNamespace(text="ok", conversation_id="c", correlation_id="r", message_type=None)

    async def none(*_args, **_kwargs):
        return None

    bridge = ChannelBridge(SimpleNamespace(send_user_message=send_user_message, waiting_question_id=none))
    for private in (True, False):
        inbound = ChannelInboundMessage("telegram", "1", "2", text, session_key="s", private_chat=private)
        await bridge._submit_inbound(inbound, "s", text or "file")
    assert [fields["private_chat"] for fields in sent] == [True, False]


def test_every_place_that_builds_an_inbound_message_says_who_reads_the_chat() -> None:
    missing = []
    for path in (REPO / "assistant_gateway").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "ChannelInboundMessage":
                if "private_chat" not in {keyword.arg for keyword in node.keywords}:
                    missing.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert missing == []


@pytest.mark.parametrize(
    ("channel", "chat", "private"), [("website", "web-chat", True), ("telegram", "-100", False), (None, None, True)]
)
def test_a_private_page_on_another_chats_session_is_not_private(channel, chat, private) -> None:
    route = GatewayRequestRoute(channel_name="website", chat_id="web-chat", private_chat=True)
    session = SimpleNamespace(channel_name=channel, chat_id=chat, user_id="ann", thread_id=None)
    resolved = GatewayInteractiveSubmissionService._resolved_route(route, session, canonical_user_id="ann")
    assert resolved.private_chat is private


# -- marking, and telling the person --------------------------------------------------


def _notices(agent) -> list:  # noqa: F811
    notices = AccessRepository(agent.task_manager.storage_settings).notices_for(agent.team_id, person_id="usr_a", roles=())
    return [notice for notice, _read in notices if notice.kind is AccessNoticeKind.MEMORIES_MARKED_SENSITIVE]


@pytest.fixture
def lead(agent, tmp_path):  # noqa: F811
    """The shared agent answering a person's own message, with a Dream topic of theirs."""

    agent.stores.dream_topic_repository = create_dream_topic_repository(agent.task_manager.storage_settings)
    return agent


def _topic(agent, tmp_path, title: str):  # noqa: F811
    import tests.test_dream_topic_repository as helpers

    original, helpers.TEAM = helpers.TEAM, agent.team_id
    try:
        return _seed_topic_for_test(
            agent.task_manager.storage_settings, tmp_path / "art", agent.stores.dream_topic_repository, owner="usr_a", title=title
        )
    finally:
        helpers.TEAM = original


def _as_person_request(monkeypatch, agent, *, mode: str = "interactive", tainted: bool = False) -> None:  # noqa: F811
    meta = SimpleNamespace(gateway_context=SimpleNamespace(delivery_mode=mode))
    monkeypatch.setattr(_memory_marks, "active_task_context", lambda _agent: ("task_1", meta))
    monkeypatch.setattr(_memory_marks, "is_running_task_tainted", lambda *_args: tainted)


def test_an_agents_marks_are_listed_applied_and_told_once(lead, tmp_path) -> None:
    topic = _topic(lead, tmp_path, "House sale")
    call(memory, action="create", bank="usermem", fact_text="Has diabetes.")
    call(memory, action="create", bank="usermem", fact_text="Likes jazz.", sensitivity="ordinary")
    listed = call(memory_marks, action="list")
    assert listed["to_review"] == 2 and listed["facts"][0]["text"] == "Has diabetes."
    assert "Memories without a sensitivity mark: 2" in marks_runtime.review_marks_instruction(lead, "usr_a")

    result = call(memory_marks, action="mark", marks=[
        {"memory_id": 1, "record_digest": listed["facts"][0]["record_digest"], "sensitivity": "sensitive"},
        {"topic_id": topic.topic_id, "sensitivity": "sensitive"},
    ])
    assert result["ok"] and result["marked"] == 2
    [notice] = _notices(lead)
    assert "Has diabetes." in notice.summary and "House sale" in notice.summary and "Likes jazz." not in notice.summary
    assert marks_runtime.tell_person_about_marks(lead, "usr_a") == 0 and len(_notices(lead)) == 1
    assert marks_runtime.review_marks_instruction(lead, "usr_a") == ""


def test_a_notice_that_could_not_be_stored_is_sent_by_a_later_run(lead, monkeypatch) -> None:
    from storage import access_repository

    def fail(*_args):
        raise RuntimeError("database is busy")

    call(memory, action="create", bank="usermem", fact_text="Has diabetes.", sensitivity="sensitive")
    with monkeypatch.context() as broken:
        broken.setattr(access_repository.AccessRepository, "create_notice_if_absent", fail)
        assert marks_runtime.tell_person_about_marks(lead, "usr_a") == 0
    assert marks_runtime.tell_person_about_marks(lead, "usr_a") == 1 and len(_notices(lead)) == 1


def test_a_long_list_is_told_in_several_notices(lead) -> None:
    lead.memory_config = {"usermem": {"max_facts_per_user": 60}}
    for number in range(40):
        call(memory, action="create", bank="usermem", fact_text=f"Private matter {number}: " + "x" * 200, sensitivity="sensitive")
    told = 0
    while count := marks_runtime.tell_person_about_marks(lead, "usr_a"):
        told += count
    assert told == 40 and len(_notices(lead)) > 1 and all(len(notice.summary) < 4000 for notice in _notices(lead))


def test_what_the_person_says_stands_against_agents(lead, tmp_path, monkeypatch) -> None:
    topic = _topic(lead, tmp_path, "Garden plans")
    digest = call(memory, action="create", bank="usermem", fact_text="Likes jazz.", sensitivity="sensitive")["fact"]["record_digest"]
    _as_person_request(monkeypatch, lead)
    said = call(memory_marks, action="mark", person_said=True, marks=[
        {"memory_id": 1, "record_digest": digest, "sensitivity": "ordinary"}, {"topic_id": topic.topic_id, "sensitivity": "ordinary"},
    ])
    assert said["ok"], said
    lead.named_agent_type = MEM_REVIEW_AGENT_TYPE
    refused = call(memory_marks, action="mark", marks=[
        {"memory_id": 1, "record_digest": said["results"][0]["record_digest"], "sensitivity": "sensitive"},
        {"topic_id": topic.topic_id, "sensitivity": "sensitive"},
    ])
    assert refused["marked"] == 0 and all("The person marked it" in result["reason"] for result in refused["results"])


def test_outside_content_makes_nothing_ordinary(lead, monkeypatch) -> None:
    from custom_tools.providers import memory as memory_provider

    digest = call(memory, action="create", bank="usermem", fact_text="Has diabetes.")["fact"]["record_digest"]
    _as_person_request(monkeypatch, lead, tainted=True)
    monkeypatch.setattr(memory_provider, "is_running_task_tainted", lambda *_args: True)
    for said in (True, False):
        raw = memory_marks(action="mark", person_said=said, marks=[{"memory_id": 1, "record_digest": digest, "sensitivity": "ordinary"}])
        assert json.loads(result_text(raw))["error_code"] == "outside_content"
    created = call(memory, action="create", bank="usermem", fact_text="A page said this is harmless.", sensitivity="ordinary")
    assert created["fact"]["sensitivity"] is None and created["fact"]["sensitive"] is True
    assert call(memory_marks, action="mark", marks=[{"memory_id": 1, "record_digest": digest, "sensitivity": "sensitive"}])["ok"]


def test_the_hourly_review_is_not_asked_for_what_it_cannot_mark(lead, tmp_path, monkeypatch) -> None:
    clean = _topic(lead, tmp_path, "Garden plans")
    outside = _topic(lead, tmp_path, "Newsletter")
    topics = lead.stores.dream_topic_repository
    topics.update_topic(team_id=lead.team_id, owner_scope_key="usr_a", topic_id=outside.topic_id, external_content_tainted=True)
    call(memory, action="create", bank="usermem", fact_text="Likes jazz.")
    monkeypatch.setattr(marks_runtime, "MAX_MARKS", 1)
    listed = call(memory_marks, action="list")
    assert listed["to_review"] == 2 and [topic["topic_id"] for topic in listed["topics"]] == [clean.topic_id]

    lead.memory_config = {"usermem": {"agent_write_tools_enabled": False}}
    assert marks_runtime.load_memories(lead, "usr_a").unreviewed == 1
    topics.set_topic_sensitivity(team_id=lead.team_id, owner_scope_key="usr_a", topic_id=clean.topic_id, sensitivity="ordinary", set_by="agent")
    assert marks_runtime.review_marks_instruction(lead, "usr_a") == ""


@pytest.mark.parametrize("case", ["reviewer", "schedule"])
def test_person_said_is_refused_where_the_person_did_not_speak(lead, monkeypatch, case) -> None:
    digest = call(memory, action="create", bank="usermem", fact_text="Has diabetes.", sensitivity="sensitive")["fact"]["record_digest"]
    _as_person_request(monkeypatch, lead, mode="cron" if case == "schedule" else "interactive")
    if case == "reviewer":
        lead.named_agent_type = MEM_REVIEW_AGENT_TYPE
    raw = memory_marks(action="mark", person_said=True, marks=[{"memory_id": 1, "record_digest": digest, "sensitivity": "ordinary"}])
    assert raw["status"] == "error" and json.loads(result_text(raw))["error_code"] == "person_said_not_allowed"
    [row] = lead.stores.pinned_memory_repository.list_usermem(canonical_user_id="usr_a")
    assert row.sensitivity == "sensitive"


def test_bad_marks_are_explained(lead) -> None:
    for marks in ([], [{}], [{"memory_id": 1, "topic_id": "t", "sensitivity": "sensitive"}], [{"memory_id": 1, "sensitivity": "sensitive"}],
                  [{"topic_id": "t", "sensitivity": "secret"}]):
        assert memory_marks(action="mark", marks=marks)["status"] == "error"
