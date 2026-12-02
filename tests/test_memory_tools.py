"""The merged memory tools (custom_tools.providers.memory): memory and topic_tags.

Each replaces several functions, one action per call. These tests use the real
pinned memory service and conversation store (SQLite) and, for access, real
Cedar with the access hook's own decision: every action does what the function
it replaced did, the inputs each action takes are checked, and access is
decided per action, so a block can still stop exactly one of them.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from custom_agents import access_runtime
from custom_agents.conversation_store import ConversationStore
from custom_agents.pinned_memory_runtime import PinnedMemoryRequestContext, PinnedMemoryService
from custom_messages.contracts.access_v2 import SubjectKind, SubjectRefV1, TargetKind, TargetRefV1
from custom_tools.providers.memory import memory, topic_tags
from custom_tools.providers.memory_read import read_memory_facts
from tests.task_work_support import set_agent_ref
from custom_tools.tool_results import result_text
from storage.change_ledger import ChangeRequestStore, ChangeWriter, ChangeWriterKind
from storage.pinned_memory_changes import MemoryWriter
from storage.pinned_memory_repository import fact_text_sha256
from tests.test_access_request_tools import BINARY, OWNER, TEAM, decide, make_agent, owner_service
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


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"action": "create", "bank": "coremem"}, "memory(action='create') needs fact_text."),
        ({"action": "delete", "bank": "usermem"}, "memory(action='delete') needs memory_id, record_digest."),
        (
            {"action": "replace", "bank": "coremem", "memory_id": 1, "fact_text": "x"},
            "memory(action='replace') needs record_digest.",
        ),
        ({"action": "delete", "bank": "usermem", "memory_id": 1}, "memory(action='delete') needs record_digest."),
        (
            {"action": "create", "bank": "coremem", "fact_text": "x", "record_digest": "0" * 64},
            "memory(action='create') does not take record_digest.",
        ),
        ({"action": "undo", "bank": "coremem"}, "memory(action='undo') needs event_id."),
        (
            {"action": "delete", "bank": "coremem", "memory_id": 1, "record_digest": "0" * 64, "fact_text": "x"},
            "memory(action='delete') does not take fact_text.",
        ),
        ({"action": "list", "bank": "coremem", "event_id": "e1"}, "memory(action='list') does not take event_id."),
        (
            {"action": "summarize", "bank": "coremem"},
            "memory(action='summarize') needs memory_id, record_digest, summary_text.",
        ),
        (
            {"action": "summarize", "bank": "usermem", "memory_id": 1, "record_digest": "0" * 64, "summary_text": ""},
            "memory(action='summarize') needs summary_text.",
        ),
        (
            {
                "action": "summarize",
                "bank": "coremem",
                "memory_id": 1,
                "record_digest": "0" * 64,
                "summary_text": "Short.",
                "fact_text": "Extra.",
            },
            "memory(action='summarize') does not take fact_text.",
        ),
        (
            {"action": "summarize", "bank": "coremem", "memory_id": True, "record_digest": "0" * 64, "summary_text": "Short."},
            "memory_id must be a positive integer, not True.",
        ),
        (
            {"action": "summarize", "bank": "coremem", "memory_id": 0, "record_digest": "0" * 64, "summary_text": "Short."},
            "memory_id must be a positive integer, not 0.",
        ),
        (
            {"action": "purge", "bank": "coremem"},
            "memory has no action 'purge'; use one of: list, create, replace, delete, undo, summarize.",
        ),
        ({"action": "list", "bank": "teammem"}, "memory takes bank coremem or usermem, not 'teammem'."),
    ],
)
def test_memory_says_which_inputs_an_action_takes_and_changes_nothing(agent, inputs, message) -> None:
    raw = memory(**inputs)
    result = json.loads(result_text(raw))

    # A failed call is a failed result, so a model step stops at it (custom_tools.tool_results).
    assert raw["status"] == "error"
    assert (result["ok"], result["error_code"], result["message"]) == (False, "invalid_input", message)
    assert call(memory, action="list", bank="coremem")["facts"] == []


def test_empty_inputs_count_as_left_out(agent) -> None:
    # Models often send "" or [] for an input they do not mean to use.
    created = call(memory, action="create", bank="coremem", fact_text="Ships on Fridays.", event_id="", tags=[])

    assert created["ok"] is True, created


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
def test_another_requests_change_is_shown_once_then_only_other_fields_are_saved(agent, bank) -> None:
    created = call(memory, action="create", bank=bank, fact_text="Prefers trains.")["fact"]
    # Another of the person's requests, admitted after this one, changes the fact's text.
    settings = agent.task_manager.storage_settings
    ChangeRequestStore(settings).open(team_id=agent.team_id, request_id="req_other", person_id="usr_a", now=datetime.now(timezone.utc))
    other = MemoryWriter(agent.team_id, ChangeWriter(ChangeWriterKind.REQUEST, request_id="req_other", person_id="usr_a"))
    scope = {"team_id": agent.team_id} if bank == "coremem" else {"canonical_user_id": "usr_a"}
    replace = getattr(agent._pinned_memory_repository, f"replace_{bank}")
    replace(**scope, memory_id=1, fact_text="Prefers night trains.", writer=other, expected_record_digest=created["record_digest"])
    current = call(memory, action="list", bank=bank)["facts"][0]["record_digest"]

    raw = memory(action="replace", bank=bank, memory_id=1, tags=["travel"], record_digest=current)
    assert raw["status"] == "error", raw  # A failed result, so the model step stops.
    payload = json.loads(result_text(raw))
    assert payload["error_code"] == "change_conflict" and payload["bank"] == bank and payload["memory_id"] == 1
    assert payload["case_id"] == payload["brief"]["case_id"]
    assert payload["brief"]["changes"][0] == {
        "by": "another of your requests", "at": payload["brief"]["changes"][0]["at"], "fields": ["fact_text"],
    }

    # Shown once: tags go through, and the text it changed is the person's to decide.
    assert call(memory, action="replace", bank=bank, memory_id=1, tags=["travel"], record_digest=current)["ok"] is True
    current = call(memory, action="list", bank=bank)["facts"][0]["record_digest"]
    payload = json.loads(result_text(memory(action="replace", bank=bank, memory_id=1, fact_text="Prefers planes.", record_digest=current)))
    assert payload["error_code"] == "needs_person_decision"
    assert _facts(bank) == {1: "Prefers night trains."}


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
@pytest.mark.parametrize("action", ["replace", "delete"])
def test_a_delayed_change_after_a_restart_never_reaches_a_fact_that_reused_the_number(
    agent, tmp_path, bank, action
) -> None:
    read = call(memory, action="create", bank=bank, fact_text="Prefers trains.")["fact"]
    # Another request deletes it and saves an unrelated fact, which gets number 1 again.
    call(memory, action="delete", bank=bank, memory_id=1, record_digest=read["record_digest"])
    assert call(memory, action="create", bank=bank, fact_text="Lives in Lisbon.")["fact"]["memory_id"] == 1

    # The first request resumes in a new process and sends its delayed change.
    restarted = _memory_agent(tmp_path / "memory.db")
    restarted._conversation_store = agent._conversation_store
    set_agent_ref(restarted)
    fields = {"fact_text": "Prefers planes."} if action == "replace" else {}
    _refused(memory(action=action, bank=bank, memory_id=1, record_digest=read["record_digest"], **fields))

    assert _facts(bank) == {1: "Lives in Lisbon."}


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


# -- fact summaries (memory(action="summarize")) -----------------------------------------


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_saves_with_audit_log_and_leaves_digest_undo_and_ledger_unchanged(
    agent, caplog, bank: str
) -> None:
    long_fact = (
        "Synthetic team release policy for quarterly deployment windows: keep staging frozen on Fridays, "
        "require two independent approvals before shipping database schema changes, run backup drills on "
        "Monday mornings at 09:00 UTC, and keep rollback notes attached to every release ticket. "
        + ("Extra policy context. " * 12).strip()
    )
    summary_text = "Quarterly release policy: Friday staging freeze, two schema approvals, Monday 09:00 UTC backup drills."

    created_first = call(memory, action="create", bank=bank, fact_text=long_fact, tags=["policy"])
    created_second = call(memory, action="create", bank=bank, fact_text=long_fact + " (second)", tags=["policy"])
    created_third = call(memory, action="create", bank=bank, fact_text=long_fact + " (third)", tags=["policy"])
    assert created_first["ok"] and created_second["ok"] and created_third["ok"]

    digest_1 = created_first["fact"]["record_digest"]
    digest_2 = created_second["fact"]["record_digest"]
    digest_3 = created_third["fact"]["record_digest"]

    with caplog.at_level(logging.INFO):
        summarized = call(
            memory,
            action="summarize",
            bank=bank,
            memory_id=1,
            record_digest=digest_1,
            summary_text=f"  {summary_text}\n",
        )
    assert summarized["ok"] is True, summarized
    assert summarized["action"] == "summarize"
    assert summarized["bank"] == bank
    assert summarized["memory_id"] == 1
    assert summarized["summary_text"] == summary_text
    assert summarized["record_digest"] == digest_1
    assert "fact" not in summarized

    saved_records = [rec.message for rec in caplog.records if "event=pinned_memory_summary_saved" in rec.message]
    assert len(saved_records) == 1
    audit_line = saved_records[0]
    assert f"agent_id={agent.id}" in audit_line
    assert "verified_person_id=usr_a" in audit_line
    assert f"bank={bank}" in audit_line
    assert "memory_id=1" in audit_line
    assert f"fact_text_sha256={fact_text_sha256(long_fact)}" in audit_line
    assert f"summary_length={len(summary_text)}" in audit_line
    assert "Friday staging freeze" not in audit_line
    assert "quarterly deployment windows" not in audit_line

    # read_memory_facts sees both full text and current summary with unchanged digest.
    looked_up = call(read_memory_facts, bank=bank, memory_ids=[1])
    assert looked_up["facts"][0]["fact_text"] == long_fact
    assert looked_up["facts"][0]["summary_text"] == summary_text
    assert looked_up["facts"][0]["record_digest"] == digest_1

    # 1. Lead replace using the digest read BEFORE summarize still succeeds without conflict.
    replaced = call(
        memory,
        action="replace",
        bank=bank,
        memory_id=1,
        fact_text="Updated release policy after review.",
        record_digest=digest_1,
    )
    assert replaced["ok"] is True, replaced

    # 2. Person's later /usermem (or /coremem) edit succeeds without change-ledger conflict after summarize.
    assert call(
        memory, action="summarize", bank=bank, memory_id=2, record_digest=digest_2, summary_text=summary_text
    )["ok"] is True
    person_service = PinnedMemoryService(agent._pinned_memory_repository, config=MEMORY_CONFIG, command_origin="manual")
    person_ctx = PinnedMemoryRequestContext(
        team_id=agent.team_id,
        canonical_user_id="usr_a",
        writer=ChangeWriter(ChangeWriterKind.PERSON, person_id="usr_a"),
    )
    person_edit = person_service.replace(bank=bank, context=person_ctx, memory_id=2, fact_text="Edited directly by person.")
    assert person_edit["ok"] is True

    # 3. Undo of the pre-summary create event still succeeds cleanly after summarize.
    assert call(
        memory, action="summarize", bank=bank, memory_id=3, record_digest=digest_3, summary_text=summary_text
    )["ok"] is True
    undone = call(memory, action="undo", bank=bank, event_id=created_third["event_id"])
    assert undone["ok"] is True and undone["deleted"] is True


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_refuses_changed_fact_and_reused_number(agent, bank: str) -> None:
    original = call(memory, action="create", bank=bank, fact_text="Long original fact " + ("A" * 420))["fact"]
    # Another edit changes the fact before summarize runs.
    edited = call(
        memory,
        action="replace",
        bank=bank,
        memory_id=1,
        fact_text="Long edited fact " + ("B" * 420),
        record_digest=original["record_digest"],
    )["fact"]
    payload = _refused(
        memory(
            action="summarize",
            bank=bank,
            memory_id=1,
            record_digest=original["record_digest"],
            summary_text="Summary of original fact.",
        )
    )
    assert "read_memory_facts" in payload["message"]
    assert call(read_memory_facts, bank=bank, memory_ids=[1])["facts"][0]["summary_text"] is None

    # Deleting and creating a new fact that reuses #1 also refuses the old digest.
    call(memory, action="delete", bank=bank, memory_id=1, record_digest=edited["record_digest"])
    call(memory, action="create", bank=bank, fact_text="Replacement long fact " + ("C" * 420))
    reused_payload = _refused(
        memory(
            action="summarize",
            bank=bank,
            memory_id=1,
            record_digest=edited["record_digest"],
            summary_text="Summary of deleted fact.",
        )
    )
    assert "read_memory_facts" in reused_payload["message"]
    assert call(read_memory_facts, bank=bank, memory_ids=[1])["facts"][0]["summary_text"] is None


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_refuses_invalid_summaries_disabled_writes_and_missing_fact(
    agent, caplog, bank: str
) -> None:
    agent.memory_config = {
        "coremem": {"max_facts_per_team": 10},
        "usermem": {"max_facts_per_user": 10},
        "review": {"fact_summary_min_chars": 120, "fact_summary_max_chars": 80},
    }
    long_fact = call(memory, action="create", bank=bank, fact_text="Detailed project constraint " + ("Z" * 400))["fact"]
    short_fact = call(memory, action="create", bank=bank, fact_text="Prefers trains.")["fact"]

    secret_summary = "Sensitive summary payload that must not appear in logs " + ("X" * 40)
    with caplog.at_level(logging.INFO):
        # 1. Whitespace-only summary.
        blank_raw = memory(
            action="summarize", bank=bank, memory_id=long_fact["memory_id"],
            record_digest=long_fact["record_digest"], summary_text="   \n\t  ",
        )
        # 2. Longer than configured review.fact_summary_max_chars (80).
        too_long_raw = memory(
            action="summarize", bank=bank, memory_id=long_fact["memory_id"],
            record_digest=long_fact["record_digest"], summary_text=secret_summary,
        )
        # 3. Not shorter than the fact text.
        not_shorter_raw = memory(
            action="summarize", bank=bank, memory_id=short_fact["memory_id"],
            record_digest=short_fact["record_digest"], summary_text="Prefers trains.",
        )
        # 4. Unknown memory_id.
        missing_raw = memory(
            action="summarize", bank=bank, memory_id=99,
            record_digest=long_fact["record_digest"], summary_text="Short summary.",
        )

    for raw in (blank_raw, too_long_raw, not_shorter_raw):
        assert raw["status"] == "error"
        payload = json.loads(result_text(raw))
        assert payload["ok"] is False and payload["error_code"] == "invalid_input"

    too_long_payload = json.loads(result_text(too_long_raw))
    assert "80" in too_long_payload["message"]

    assert missing_raw["status"] == "error"
    missing_payload = json.loads(result_text(missing_raw))
    assert missing_payload["ok"] is False and missing_payload["error_code"] == "not_found"

    assert "event=pinned_memory_summary_refused" in caplog.text
    assert "event=pinned_memory_request_refused" in caplog.text
    assert "Sensitive summary payload" not in caplog.text

    # 5. Disabled agent write tools on the bank refuses summarize with the setting name.
    agent.memory_config = {
        bank: {"agent_write_tools_enabled": False},
        "review": {"fact_summary_min_chars": 120, "fact_summary_max_chars": 80},
    }
    disabled_raw = memory(
        action="summarize",
        bank=bank,
        memory_id=long_fact["memory_id"],
        record_digest=long_fact["record_digest"],
        summary_text="Short valid summary.",
    )
    assert disabled_raw["status"] == "error"
    disabled_payload = json.loads(result_text(disabled_raw))
    assert disabled_payload["error_code"] == "invalid_input"
    assert f"agent.memory.{bank}.agent_write_tools_enabled" in disabled_payload["message"]


def test_memory_summarize_refuses_usermem_without_verified_person(tmp_path: Path, caplog) -> None:
    unverified_agent = _FakeAgent(tmp_path / "memory.db", "")
    unverified_agent.memory_config = MEMORY_CONFIG
    set_agent_ref(unverified_agent)
    try:
        with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory"):
            raw = memory(
                action="summarize",
                bank="usermem",
                memory_id=1,
                record_digest="a" * 64,
                summary_text="Short summary.",
            )
        assert raw["status"] == "error"
        payload = json.loads(result_text(raw))
        assert payload["ok"] is False
        assert payload["error_code"] == "canonical_user_required"
        assert "event=pinned_memory_request_refused" in caplog.text
        assert "reason=canonical_user_required" in caplog.text
    finally:
        set_agent_ref(None)


def test_memory_logs_unexpected_store_fault_at_error_level_with_exc_info(agent, caplog) -> None:
    class _BrokenRepo:
        def summarize_coremem(self, **_kwargs):
            raise RuntimeError("sqlite busy during summarize")

    agent._pinned_memory_repository = _BrokenRepo()
    with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory"):
        raw = memory(
            action="summarize",
            bank="coremem",
            memory_id=1,
            record_digest="a" * 64,
            summary_text="Short summary.",
        )
    assert raw["status"] == "error"
    payload = json.loads(result_text(raw))
    assert payload["error_code"] == "pinned_memory_error"
    error_records = [rec for rec in caplog.records if rec.levelno == logging.ERROR]
    assert len(error_records) == 1
    assert "event=pinned_memory_request_failed" in error_records[0].message
    assert "error_type=RuntimeError" in error_records[0].message
    assert error_records[0].exc_info is not None and error_records[0].exc_info[0] is RuntimeError
    assert "event=pinned_memory_request_refused" not in caplog.text


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_create_capacity_reached_logs_refusal_not_error(agent, bank: str, caplog) -> None:
    limit_key = "max_facts_per_team" if bank == "coremem" else "max_facts_per_user"
    agent.memory_config = {bank: {limit_key: 1}}
    first = call(memory, action="create", bank=bank, fact_text="First fact fills the single slot.")
    assert first["ok"] is True

    with caplog.at_level(logging.WARNING, logger="custom_tools.providers.memory"):
        raw = memory(action="create", bank=bank, fact_text="Second fact exceeds the limit.")
    assert raw["status"] == "error"
    payload = json.loads(result_text(raw))
    assert payload["ok"] is False
    assert payload["error_code"] == "capacity_reached"
    assert "capacity is full" in payload["message"]
    warning_records = [rec for rec in caplog.records if rec.levelno == logging.WARNING]
    error_records = [rec for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert len(warning_records) == 1
    assert "event=pinned_memory_request_refused" in warning_records[0].message
    assert "reason=capacity_reached" in warning_records[0].message
    assert error_records == []


def test_memory_tool_description_stays_within_base_size_budget() -> None:
    spec = memory.tool_spec
    assert len(spec["description"]) <= 2124
    assert len(json.dumps(spec)) <= 3852
    assert "summarize" in spec["description"]
    assert "the fact itself is unchanged" in spec["description"]
    assert "Your next change to that fact is refused once" in spec["description"]
    assert "while the fact is still as that change left it" in spec["description"]
    prompt_text = Path("ua_definitions/agent_definitions/prompts/memory_review.md").read_text(encoding="utf-8")
    assert "## Fact Summaries" in prompt_text
    assert 'memory(action="summarize"' in prompt_text
    assert "read_memory_facts" in prompt_text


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


def test_topic_tag_limits_apply_to_agent_tools_before_any_write(agent) -> None:
    for action, fields in (("tag_thread", {}), ("tag_turn", {"turn_index": 2})):
        for tags, message in ((["first", "x" * 65], "64 characters or fewer"),
                              ([f"tag-{i}" for i in range(21)], "between 1 and 20")):
            refused = call(topic_tags, action=action, conversation_id="conv_mine", tags=tags, **fields)
            assert message in refused["error"]
    store = agent._conversation_store
    assert store.list_thread_tags("conv_mine") == []
    assert store.list_turn_tags(conversation_id="conv_mine", turn_index=2) == []


# -- access is decided per action ------------------------------------------------------


@pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")
def test_access_is_decided_per_action_so_a_block_stops_exactly_one(storage, tmp_path) -> None:
    lead = make_agent(storage, tmp_path, agent_type="TeamArchitect", lead=True)
    worker = make_agent(storage, tmp_path / "worker", agent_type="WebResearchAgent")
    reviewer = make_agent(storage, tmp_path, agent_type="MemReviewAgent")
    reviewer.access_role = "system"
    service = owner_service(storage)
    try:
        for action in ("list", "create", "replace", "delete", "undo", "summarize"):
            decision = decide(lead, "memory", {"action": action, "bank": "coremem"})
            assert decision.allowed, (action, decision.reason)
            assert decision.operation == f"memory.{action}"
        reviewer_decision = decide(reviewer, "memory", {"action": "summarize", "bank": "usermem"})
        assert reviewer_decision.allowed, reviewer_decision.reason
        assert reviewer_decision.operation == "memory.summarize"
        assert not decide(worker, "memory", {"action": "list", "bank": "coremem"}).allowed
        assert not decide(worker, "memory", {"action": "summarize", "bank": "coremem"}).allowed

        from access_control.requests import AccessRequests

        requests = AccessRequests(service=service, inbox=SimpleNamespace(), lead_agent_type="TeamArchitect")
        requests.block(
            OWNER,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/TeamArchitect"),
            target=TargetRefV1(kind=TargetKind.OPERATION, id="fn:memory#memory.delete"),
            reason="No deleting facts this week",
        )
        requests.block(
            OWNER,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/MemReviewAgent"),
            target=TargetRefV1(kind=TargetKind.OPERATION, id="fn:memory#memory.summarize"),
            reason="Pause summarizing during audit",
        )

        assert not decide(lead, "memory", {"action": "delete", "bank": "usermem"}).allowed
        assert decide(lead, "memory", {"action": "create", "bank": "usermem"}).allowed
        assert decide(lead, "memory", {"action": "summarize", "bank": "usermem"}).allowed
        assert not decide(reviewer, "memory", {"action": "summarize", "bank": "usermem"}).allowed
        assert decide(reviewer, "memory", {"action": "list", "bank": "usermem"}).allowed
        assert decide(lead, "topic_tags", {"action": "tag_thread"}).allowed
    finally:
        service.cedar.close()
        access_runtime._runtime_access.cache_clear()
