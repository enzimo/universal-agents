"""The merged memory tools (custom_tools.providers.memory): memory and topic_tags.

Each replaces several functions, one action per call. These tests use the real
pinned memory service and conversation store (SQLite) and, for access, real
Cedar with the access hook's own decision: every action does what the function
it replaced did, the inputs each action takes are checked, and access is
decided per action, so a block can still stop exactly one of them.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from custom_agents.conversation_store import ConversationStore
from custom_tools.providers.memory import memory, topic_tags
from tests.task_work_support import set_agent_ref
from custom_tools.tool_results import result_text
from tests.test_access_request_tools import storage as access_storage
from tests.test_strands_user_scope_tools import _FakeAgent, _signed_task_contexts  # noqa: F401 - signing keys

storage = access_storage  # the shared fixture: a manager database and verify keys


MEMORY_CONFIG = {"coremem": {"max_facts_per_team": 10}, "usermem": {"max_facts_per_user": 10}}


def _memory_agent(db_path: Path) -> _FakeAgent:
    agent = _FakeAgent(db_path, "usr_a")
    agent.memory_config = MEMORY_CONFIG
    return agent


@pytest.fixture
def agent(tmp_path: Path):
    agent = _memory_agent(tmp_path / "memory.db")
    store = ConversationStore(str(tmp_path / "conversation.db"), artifacts_dir=tmp_path / "artifacts")
    for conversation_id, owner in (("conv_mine", "usr_a"), ("conv_theirs", "usr_b")):
        store.ensure_thread(
            conversation_id=conversation_id, team_id=agent.team_id, owner_canonical_user_id=owner,
            owner_agent_id="agent_manager", owner_agent_name="TeamArchitect", requester_name=owner,
            requester_id=owner, root_task_id=f"task_{conversation_id}", subject_preview="Trip planning",
        )
    agent._conversation_store = store
    set_agent_ref(agent)
    yield agent
    set_agent_ref(None)


def call(tool, **inputs) -> dict:
    return json.loads(result_text(tool(**inputs)))


# -- memory --------------------------------------------------------------------------


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_every_memory_action_works_on_both_banks(agent, bank) -> None:
    created = call(memory, action="create", bank=bank, fact_text="Prefers trains.", tags=["travel"])
    assert created["ok"] is True, created
    memory_id = created["fact"]["memory_id"]
    if bank == "usermem":
        # The person the task works for, from its signed context.
        [row] = agent._pinned_memory_repository.list_usermem(canonical_user_id="usr_a")
        assert row.fact_text == "Prefers trains."

    # A change names the version it is based on: the record_digest of the fact as read.
    replaced = call(
        memory, action="replace", bank=bank, memory_id=memory_id, fact_text="Prefers night trains.",
        record_digest=created["fact"]["record_digest"],
    )
    listed = call(memory, action="list", bank=bank, sort="newest", start=1, end=5)
    assert replaced["ok"] and [fact["fact_text"] for fact in listed["facts"]] == ["Prefers night trains."]
    assert listed["facts"][0]["record_digest"] == replaced["fact"]["record_digest"]

    undone = call(memory, action="undo", bank=bank, event_id=replaced["event_id"])
    assert undone["ok"], undone
    [restored] = call(memory, action="list", bank=bank)["facts"]
    assert restored["fact_text"] == "Prefers trains." and restored["record_digest"] == undone["fact"]["record_digest"]

    deleted = call(memory, action="delete", bank=bank, memory_id=memory_id, record_digest=restored["record_digest"])
    assert deleted["ok"] and call(memory, action="list", bank=bank)["facts"] == []


# -- changes act only on the version the model read --------------------------------------


def _refused(raw) -> dict:
    """A refused change: a failed result (so the model step stops) with the shared reason."""

    assert raw["status"] == "error", raw
    payload = json.loads(result_text(raw))
    assert payload["ok"] is False and payload["error_code"] == "changed_since_read", payload
    return payload


def _facts(bank: str) -> dict[int, str]:
    return {fact["memory_id"]: fact["fact_text"] for fact in call(memory, action="list", bank=bank)["facts"]}


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
@pytest.mark.parametrize("action", ["replace", "delete"])
def test_a_change_based_on_an_older_read_is_refused(agent, bank, action) -> None:
    read = call(memory, action="create", bank=bank, fact_text="Prefers trains.")["fact"]
    # Another request changes the fact after this one read it.
    call(
        memory, action="replace", bank=bank, memory_id=1, fact_text="Prefers night trains.",
        record_digest=read["record_digest"],
    )

    fields = {"fact_text": "Prefers planes."} if action == "replace" else {}
    payload = _refused(memory(action=action, bank=bank, memory_id=1, record_digest=read["record_digest"], **fields))

    assert f"List {bank} again" in payload["message"]
    assert _facts(bank) == {1: "Prefers night trains."}


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_undo_after_a_later_edit_is_refused(agent, bank) -> None:
    created = call(memory, action="create", bank=bank, fact_text="A")
    a_to_b = call(
        memory, action="replace", bank=bank, memory_id=1, fact_text="B", record_digest=created["fact"]["record_digest"]
    )
    call(memory, action="replace", bank=bank, memory_id=1, fact_text="C", record_digest=a_to_b["fact"]["record_digest"])

    for event_id in (a_to_b["event_id"], created["event_id"]):
        payload = _refused(memory(action="undo", bank=bank, event_id=event_id))
        assert "Nothing was undone." in payload["message"]
    assert _facts(bank) == {1: "C"}


# -- topic tags ----------------------------------------------------------------------


def test_every_topic_tags_action_works_for_the_tasks_person(agent) -> None:
    thread = call(topic_tags, action="tag_thread", conversation_id="conv_mine", tags=["Travel", "trains"])
    turn = call(topic_tags, action="tag_turn", conversation_id="conv_mine", turn_index=2, tags=["tickets"])
    assert [row["tag"] for row in thread["tags"]] == ["travel", "trains"] and turn["turn_index"] == 2

    assert {"travel", "trains"} <= {row["tag"] for row in call(topic_tags, action="list")["tags"]}
    found = call(topic_tags, action="find", tags=["trains", "boats"], limit=5)
    assert [thread["conversation_id"] for thread in found["threads"]] == ["conv_mine"]

    removed = call(topic_tags, action="untag", conversation_id="conv_mine", tags=["trains"])
    assert removed["removed"] == [{"tag": "trains", "deleted": True}]
    assert call(topic_tags, action="find", tags=["trains"])["threads"] == []


def test_topic_tags_refuses_another_persons_conversation_and_checks_inputs(agent) -> None:
    refused = call(topic_tags, action="tag_thread", conversation_id="conv_theirs", tags=["travel"])
    missing = call(topic_tags, action="tag_turn", conversation_id="conv_mine", tags=["x"])
    unused = call(topic_tags, action="list", conversation_id="conv_mine")

    assert "error" in refused and call(topic_tags, action="find", tags=["travel"])["threads"] == []
    assert missing["error"] == "topic_tags(action='tag_turn') needs turn_index."
    assert unused["error"] == "topic_tags(action='list') does not take conversation_id."


# -- access is decided per action ------------------------------------------------------
