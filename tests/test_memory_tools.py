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
from custom_agents.memory_review_runtime import (
    FACT_SUMMARY_REVIEW_KIND,
    enqueue_pinned_memory_audit_job,
    fact_summary_conversation_id,
)
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.pinned_memory_runtime import (
    PinnedMemoryRequestContext,
    PinnedMemoryService,
    render_pinned_memory_result,
)
from custom_messages.contracts.access_v2 import SubjectKind, SubjectRefV1, TargetKind, TargetRefV1
from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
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


def _make_summary_reviewer(
    agent: _FakeAgent,
    *,
    db_path: Path,
    bank: str,
    facts: list[dict],
    person_id: str = "usr_a",
):
    """Build a MemReviewAgent sharing ``agent``'s pinned-memory repo with an active fact_summary job."""
    review_store = MemoryReviewStore(str(db_path))
    reviewer = _FakeAgent(db_path, person_id)
    reviewer.id = "agent_mem_reviewer"
    reviewer.name = MEM_REVIEW_AGENT_TYPE
    reviewer.named_agent_type = MEM_REVIEW_AGENT_TYPE
    reviewer.team_id = agent.team_id
    reviewer.memory_config = dict(agent.memory_config)
    reviewer._pinned_memory_repository = agent._pinned_memory_repository
    reviewer._memory_review_store = review_store
    job = review_store.enqueue_review_job(
        owner_team_id=agent.team_id,
        owner_named_agent_type=MEM_REVIEW_AGENT_TYPE,
        task_id="task_fact_summary",
        conversation_id=fact_summary_conversation_id(
            team_id=agent.team_id,
            bank=bank,
            canonical_user_id=person_id,
        ),
        turn_index=0,
        source_payload={
            "review_kind": FACT_SUMMARY_REVIEW_KIND,
            "bank": bank,
            "canonical_user_id": person_id,
            "facts": [
                {
                    "memory_id": int(f["memory_id"]),
                    "record_digest": f["record_digest"],
                    "fact_text": f["fact_text"],
                }
                for f in facts
            ],
        },
    )
    return reviewer, review_store, job


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_saves_with_audit_log_and_leaves_digest_undo_and_ledger_unchanged(
    agent, tmp_path: Path, caplog, bank: str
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

    reviewer, review_store, job = _make_summary_reviewer(
        agent,
        db_path=tmp_path / "review.db",
        bank=bank,
        facts=[created_first["fact"], created_second["fact"], created_third["fact"]],
    )
    # TeamArchitect (even holding fn:memory write and sharing the review store where
    # MemReviewAgent owns the active job) is refused from calling summarize directly (F5, C25).
    agent._memory_review_store = review_store
    lead_refused = memory(
        action="summarize",
        bank=bank,
        memory_id=1,
        record_digest=digest_1,
        summary_text=summary_text,
    )
    assert lead_refused["status"] == "error"
    assert json.loads(result_text(lead_refused))["error_code"] == "fact_summary_job_required"

    set_agent_ref(reviewer)
    try:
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
        assert f"team_id={agent.team_id}" in audit_line
        assert "canonical_user_id=usr_a" in audit_line
        assert f"agent_id={reviewer.id}" in audit_line
        assert "verified_person_id=usr_a" in audit_line
        assert f"review_job_id={job.review_job_id}" in audit_line
        assert f"bank={bank}" in audit_line
        assert "memory_id=1" in audit_line
        assert "fact_uuid=" in audit_line and "fact_uuid= " not in audit_line
        assert f"record_digest={digest_1}" in audit_line
        assert f"fact_text_sha256={fact_text_sha256(long_fact)}" in audit_line
        assert f"summary_length={len(summary_text)}" in audit_line
        assert "Friday staging freeze" not in audit_line
        assert "quarterly deployment windows" not in audit_line

        # read_memory_facts sees both full text and current summary with unchanged digest.
        looked_up = call(read_memory_facts, bank=bank, memory_ids=[1])
        assert looked_up["facts"][0]["fact_text"] == long_fact
        assert looked_up["facts"][0]["summary_text"] == summary_text
        assert looked_up["facts"][0]["record_digest"] == digest_1

        # People's /coremem and /usermem show/list views and audit jobs expose the summary read-only (F5).
        person_service = PinnedMemoryService(agent._pinned_memory_repository, config=MEMORY_CONFIG, command_origin="manual")
        person_ctx = PinnedMemoryRequestContext(
            team_id=agent.team_id,
            canonical_user_id="usr_a",
            writer=ChangeWriter(ChangeWriterKind.PERSON, person_id="usr_a"),
        )
        shown_res = person_service.show(bank=bank, context=person_ctx, memory_id=1)
        assert shown_res["fact"]["summary_text"] == summary_text
        rendered_show = render_pinned_memory_result(shown_res, timezone_name="UTC")
        assert f"summary={summary_text}" in rendered_show
        listed_res = person_service.list(bank=bank, context=person_ctx)
        assert listed_res["facts"][0]["summary_text"] == summary_text
        rendered_list = render_pinned_memory_result(listed_res, timezone_name="UTC")
        assert f"summary={summary_text}" in rendered_list

        audit_job = enqueue_pinned_memory_audit_job(
            memory_review_store=review_store,
            pinned_memory_repository=agent._pinned_memory_repository,
            team_id=agent.team_id,
            named_agent_type=MEM_REVIEW_AGENT_TYPE,
            agent_id=reviewer.id,
            memory_config=MEMORY_CONFIG,
            bank=bank,
            canonical_user_id="usr_a",
        )
        assert audit_job is not None
        audit_facts = (
            audit_job.payload["facts"]
            if bank == "coremem"
            else audit_job.payload["facts"][0]["facts"]
        )
        fact_1_audit = next(item for item in audit_facts if item["memory_id"] == 1)
        assert fact_1_audit["summary_text"] == summary_text

        # Summarize facts 2 and 3 while still MemReviewAgent.
        assert call(
            memory, action="summarize", bank=bank, memory_id=2, record_digest=digest_2, summary_text=summary_text
        )["ok"] is True
        assert call(
            memory, action="summarize", bank=bank, memory_id=3, record_digest=digest_3, summary_text=summary_text
        )["ok"] is True
    finally:
        set_agent_ref(agent)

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
    person_edit = person_service.replace(bank=bank, context=person_ctx, memory_id=2, fact_text="Edited directly by person.")
    assert person_edit["ok"] is True

    # 3. Undo of the pre-summary create event still succeeds cleanly after summarize.
    undone = call(memory, action="undo", bank=bank, event_id=created_third["event_id"])
    assert undone["ok"] is True and undone["deleted"] is True


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_refuses_without_matching_fact_summary_job_or_edited_text(
    agent, tmp_path: Path, bank: str
) -> None:
    created = call(memory, action="create", bank=bank, fact_text="Long original fact " + ("A" * 420))["fact"]
    other = call(memory, action="create", bank=bank, fact_text="Long unlisted fact " + ("B" * 420))["fact"]

    # MemReviewAgent with a fact_summary job listing only fact #1 refuses fact #2.
    reviewer, _store, _job = _make_summary_reviewer(
        agent,
        db_path=tmp_path / "review_guard.db",
        bank=bank,
        facts=[created],
    )
    set_agent_ref(reviewer)
    try:
        unlisted = memory(
            action="summarize",
            bank=bank,
            memory_id=other["memory_id"],
            record_digest=other["record_digest"],
            summary_text="Unlisted summary.",
        )
        assert unlisted["status"] == "error"
        assert json.loads(result_text(unlisted))["error_code"] == "fact_summary_job_required"

        # If fact #1's text is edited after queueing, even reading the new record_digest is refused
        # because the active fact_summary job listed the old text hash only (F5).
        set_agent_ref(agent)
        edited = call(
            memory,
            action="replace",
            bank=bank,
            memory_id=created["memory_id"],
            fact_text="Completely rewritten long fact " + ("C" * 420),
            record_digest=created["record_digest"],
        )["fact"]
        set_agent_ref(reviewer)
        mismatched = memory(
            action="summarize",
            bank=bank,
            memory_id=edited["memory_id"],
            record_digest=edited["record_digest"],
            summary_text="Summary of rewritten fact.",
        )
        assert mismatched["status"] == "error"
        assert json.loads(result_text(mismatched))["error_code"] == "invalid_input"
        assert "does not match any active fact_summary review job" in json.loads(result_text(mismatched))["message"]

        # Another person's MemReviewAgent task cannot use usr_a's fact_summary job.
        other_person_reviewer = _FakeAgent(tmp_path / "review_guard.db", "usr_b")
        other_person_reviewer.id = "agent_mem_reviewer_b"
        other_person_reviewer.name = MEM_REVIEW_AGENT_TYPE
        other_person_reviewer.named_agent_type = MEM_REVIEW_AGENT_TYPE
        other_person_reviewer.team_id = agent.team_id
        other_person_reviewer.memory_config = dict(agent.memory_config)
        other_person_reviewer._pinned_memory_repository = agent._pinned_memory_repository
        other_person_reviewer._memory_review_store = reviewer._memory_review_store
        set_agent_ref(other_person_reviewer)
        cross_person = memory(
            action="summarize",
            bank=bank,
            memory_id=created["memory_id"],
            record_digest=edited["record_digest"],
            summary_text="Cross person summary.",
        )
        assert cross_person["status"] == "error"
        assert json.loads(result_text(cross_person))["error_code"] == "fact_summary_job_required"
    finally:
        set_agent_ref(agent)


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_refuses_changed_fact_and_reused_number(agent, tmp_path: Path, bank: str) -> None:
    original = call(memory, action="create", bank=bank, fact_text="Long original fact " + ("A" * 420))["fact"]
    reviewer, _store, _job = _make_summary_reviewer(
        agent,
        db_path=tmp_path / "review_changed.db",
        bank=bank,
        facts=[original],
    )
    # Another edit changes the fact before summarize runs.
    edited = call(
        memory,
        action="replace",
        bank=bank,
        memory_id=1,
        fact_text="Long edited fact " + ("B" * 420),
        record_digest=original["record_digest"],
    )["fact"]
    set_agent_ref(reviewer)
    try:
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
        set_agent_ref(agent)
        call(memory, action="delete", bank=bank, memory_id=1, record_digest=edited["record_digest"])
        call(memory, action="create", bank=bank, fact_text="Replacement long fact " + ("C" * 420))
        set_agent_ref(reviewer)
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
    finally:
        set_agent_ref(agent)


@pytest.mark.parametrize("bank", ["coremem", "usermem"])
def test_memory_summarize_refuses_invalid_summaries_disabled_writes_and_missing_fact(
    agent, tmp_path: Path, caplog, bank: str
) -> None:
    agent.memory_config = {
        "coremem": {"max_facts_per_team": 10},
        "usermem": {"max_facts_per_user": 10},
        "review": {"fact_summary_min_chars": 120, "fact_summary_max_chars": 80},
    }
    long_fact = call(memory, action="create", bank=bank, fact_text="Detailed project constraint " + ("Z" * 400))["fact"]
    short_fact = call(memory, action="create", bank=bank, fact_text="Prefers trains.")["fact"]
    reviewer, _store, _job = _make_summary_reviewer(
        agent,
        db_path=tmp_path / "review_invalid.db",
        bank=bank,
        facts=[
            long_fact,
            short_fact,
            {"memory_id": 99, "record_digest": long_fact["record_digest"], "fact_text": long_fact["fact_text"]},
        ],
    )
    set_agent_ref(reviewer)
    try:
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
        reviewer.memory_config = {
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
    finally:
        set_agent_ref(agent)


def test_memory_summarize_refuses_usermem_without_verified_person(tmp_path: Path, caplog) -> None:
    unverified_agent = _FakeAgent(tmp_path / "memory.db", "")
    unverified_agent.named_agent_type = MEM_REVIEW_AGENT_TYPE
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


def test_memory_logs_unexpected_store_fault_at_error_level_with_exc_info(agent, tmp_path: Path, caplog) -> None:
    class _BrokenRepo:
        def summarize_coremem(self, **_kwargs):
            raise RuntimeError("sqlite busy during summarize")

    reviewer, _store, _job = _make_summary_reviewer(
        agent,
        db_path=tmp_path / "review_fault.db",
        bank="coremem",
        facts=[{"memory_id": 1, "record_digest": "a" * 64, "fact_text": "Long fact " + ("Q" * 420)}],
    )
    reviewer._pinned_memory_repository = _BrokenRepo()
    set_agent_ref(reviewer)
    try:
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
    finally:
        set_agent_ref(agent)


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
