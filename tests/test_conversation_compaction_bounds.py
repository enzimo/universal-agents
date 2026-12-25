from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from typing import Any

from strands.models import Model

from custom_agents.context_engine.native_history import (
    NativeHistoryConfig,
    NativeHistoryProjector,
)
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import (
    HeuristicSlidingWindowCompactor,
)
from custom_agents.conversation_compaction.llm_compactor import (
    LLMSummarizingConversationCompactor,
)
from custom_agents.agent_runtime_state import (
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
)
from custom_agents.conversation_store import (
    MAX_CONTEXT_EPOCHS_PER_CONVERSATION,
    ConversationStore,
)


def _store(tmp_path: Path) -> tuple[ConversationStore, Path]:
    db_path = tmp_path / "conversations.db"
    return (
        ConversationStore(
            db_path=str(db_path),
            artifacts_dir=tmp_path / "conversation_artifacts",
        ),
        db_path,
    )


def _seed_thread(store: ConversationStore, conversation_id: str) -> None:
    store.ensure_thread(
        conversation_id=conversation_id,
        team_id="team_1",
        owner_canonical_user_id="person_1",
        owner_agent_id="lead",
        owner_agent_name="Lead",
        requester_name="exampleuser",
        requester_id="person_1",
        root_task_id=f"{conversation_id}_task_1",
        subject_preview="Long thread",
    )


def _append_completed_turn(
    store: ConversationStore,
    conversation_id: str,
    index: int,
    *,
    goal_text: str | None = None,
    fact_text: str | None = None,
    requester_type: str = "user_req",
    delivery_state: str = "not_applicable",
) -> str:
    task_id = f"{conversation_id}_task_{index}"
    request_text = goal_text or f"Goal turn {index:03d}: must preserve milestone {index:03d}"
    answer_text = fact_text or f"Fact turn {index:03d}: completed decision {index:03d}"
    store.append_turn(
        conversation_id=conversation_id,
        task_id=task_id,
        followup_to_task_id=f"{conversation_id}_task_{index - 1}" if index > 1 else None,
        owner_agent_id="lead",
        requester_name="exampleuser",
        requester_id="person_1",
        correlation_id=f"corr_{task_id}",
        problem_text=request_text,
        requester_type=requester_type,
        delivery_state=delivery_state,
        task_status="completed",
    )
    store.update_turn_completion(
        task_id=task_id,
        task_status="completed",
        final_answer_text=answer_text,
        turn_summary_text=f"Decided milestone {index:03d}",
        user_request_summary=request_text,
        assistant_response_summary=answer_text,
        context_summary_text=(
            f"Decision for turn {index:03d}: selected option {index:03d}.\n"
            f"Decision rationale:\n- Rationale {index:03d}\n"
            f"Active assumptions:\n- Assumption {index:03d}\n"
            f"Rejected approaches:\n- Rejected {index:03d}\n"
            f"Open risks:\n- Risk {index:03d}\n"
            f"Next-step intent:\n- Next step {index:03d}"
        ),
        tool_artifact_manifest=[
            {
                "artifact_type": "report",
                "summary_text": f"Tool result {index:03d}",
                "storage_path": f"/artifacts/turn_{index:03d}.txt",
            }
        ],
        summary_generator="test",
    )
    return task_id


class _ScriptedSummaryModel(Model):
    def __init__(self, handler) -> None:
        self.handler = handler
        self.prompts: list[str] = []

    def update_config(self, **config: Any) -> None:
        pass

    def get_config(self) -> dict[str, Any]:
        return {"model_id": "scripted-summary"}

    async def structured_output(self, *args: Any, **kwargs: Any):
        raise AssertionError("SDK must use structured-output tool")
        yield

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        prompt_text = messages[0]["content"][0]["text"]
        self.prompts.append(deepcopy(prompt_text))
        tool_name = next(
            spec["name"]
            for spec in (tool_specs or [])
            if spec["name"] == "StructuredConversationSynopsis"
        )
        output = self.handler(prompt_text)
        yield {"messageStart": {"role": "assistant"}}
        yield {
            "contentBlockStart": {
                "start": {
                    "toolUse": {
                        "name": tool_name,
                        "toolUseId": f"call-{len(self.prompts)}",
                    }
                }
            }
        }
        yield {"contentBlockDelta": {"delta": {"toolUse": {"input": json.dumps(output)}}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "tool_use"}}


def test_300_turn_compaction_keeps_bounded_current_synopsis_and_20_delta_epochs(
    tmp_path: Path,
) -> None:
    from custom_agents.conversation_compaction.synopsis import (
        MAX_SYNOPSIS_LIST_ENTRIES,
        SYNOPSIS_LIST_FIELDS,
    )

    assert MAX_SYNOPSIS_LIST_ENTRIES == 40
    store, db_path = _store(tmp_path)
    conv_id = "conv_300"
    _seed_thread(store, conv_id)
    compactor = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_ratio=0.8,
            target_ratio=0.5,
            min_recent_turns=4,
            max_recent_turns=8,
        )
    )

    size_at_80: int | None = None
    size_at_300: int | None = None
    trimmed_results = 0
    for index in range(1, 301):
        _append_completed_turn(store, conv_id, index)
        result = compactor.compact_if_needed(store=store, conversation_id=conv_id)
        if result.summary_trimmed:
            trimmed_results += 1
        if index == 80:
            thread_80 = store.get_thread(conv_id)
            size_at_80 = len(json.dumps(thread_80["synopsis_json"]))
        if index == 300:
            thread_300 = store.get_thread(conv_id)
            size_at_300 = len(json.dumps(thread_300["synopsis_json"]))

    assert trimmed_results > 0
    thread = store.get_thread(conv_id)
    assert thread is not None
    synopsis = thread["synopsis_json"]

    # (a) Every synopsis list stays <= 40 entries and constant byte size.
    for field in SYNOPSIS_LIST_FIELDS:
        assert len(synopsis[field]) <= MAX_SYNOPSIS_LIST_ENTRIES, field
    assert len(synopsis["goals"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert len(synopsis["important_facts"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert size_at_80 is not None and size_at_300 is not None
    assert abs(size_at_300 - size_at_80) < 2_000

    # (b) summary_markdown contains newest compacted turns (around 285-292), not turns 1-8.
    md = thread["synopsis_markdown"]
    assert "Goal turn 292" in md
    assert "Goal turn 285" in md
    assert "Goal turn 001" not in md
    assert "Goal turn 008" not in md
    assert "Fact turn 292" in md
    assert "Fact turn 001" not in md

    # (c) conversation_context_epochs stays <= 20 rows and stores compact deltas, not full synopsis copies.
    with sqlite3.connect(db_path) as conn:
        epoch_count = conn.execute(
            "SELECT COUNT(*) FROM conversation_context_epochs WHERE conversation_id = ?",
            (conv_id,),
        ).fetchone()[0]
    assert epoch_count == MAX_CONTEXT_EPOCHS_PER_CONVERSATION
    epochs = store.list_context_epochs(conv_id, limit=50)
    assert len(epochs) == MAX_CONTEXT_EPOCHS_PER_CONVERSATION
    latest_epoch = epochs[0]
    assert latest_epoch["summary_json"]["delta_version"] == 1
    assert "summary_markdown" not in latest_epoch["summary_json"]
    assert "goals" not in latest_epoch["summary_json"]
    added = latest_epoch["summary_json"]["added"]
    assert len(added.get("goals", [])) >= 2
    assert any("Goal turn 292" in item for item in added["goals"])
    assert "Goal turn 292" in latest_epoch["summary_markdown"]

    # NativeHistoryProjector still projects the latest epoch cleanly.
    projected = NativeHistoryProjector().project(
        store=store,
        conversation_id=conv_id,
        available_tokens=20_000,
    )
    preview = projected.render_transcript_preview()
    assert "Goal turn 292" in preview
    assert "Goal turn 001" not in preview


def test_newest_wins_dedup_dict_entries_and_nonpositive_cap_guard() -> None:
    from custom_agents.conversation_compaction.synopsis import (
        cap_synopsis_list,
        dedupe_newest_wins,
        render_synopsis_markdown,
    )

    # Repeated item moves to its latest position (newest-wins) in chronological order.
    deduped = dedupe_newest_wins(["Goal A", "Goal B", "  goal   a ", "Goal C"])
    assert deduped == ["Goal B", "goal   a", "Goal C"]

    # Non-positive cap returns empty list and reports trimmed when input had entries.
    assert cap_synopsis_list(["a", "b"], max_entries=0) == ([], True)
    assert cap_synopsis_list([], max_entries=0) == ([], False)

    # Dict entries (as stored by create_focused_conversation) do not raise AttributeError.
    dict_entry = {
        "source_conversation_id": "conv_src",
        "turn_index": 2,
        "task_id": "task_2",
        "user_request_summary": "Repair motor",
        "assistant_summary": "Check bearings",
    }
    coerced = dedupe_newest_wins([dict_entry, None, "  ", dict(dict_entry), "Plain fact"])
    assert len(coerced) == 2
    assert coerced[-1] == "Plain fact"
    assert "Repair motor" in coerced[0]

    # Rendered markdown shows newest 8 goals and newest 12 important_facts chronologically.
    synopsis = {
        "goals": [f"G{i}" for i in range(1, 20)],
        "important_facts": [f"F{i}" for i in range(1, 25)],
    }
    rendered = render_synopsis_markdown(synopsis)
    goals_block = rendered.split("### Goals\n", 1)[1].split("\n\n### Important Facts", 1)[0]
    facts_block = rendered.split("### Important Facts\n", 1)[1]
    assert goals_block.splitlines() == [f"- G{i}" for i in range(12, 20)]
    assert facts_block.splitlines() == [f"- F{i}" for i in range(13, 25)]


def test_compaction_and_prompt_assembly_read_only_uncompacted_turns(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    conv_id = "conv_o1_reads"
    _seed_thread(store, conv_id)
    compactor = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            min_recent_turns=2,
            max_recent_turns=4,
        )
    )

    for index in range(1, 51):
        _append_completed_turn(store, conv_id, index)
        compactor.compact_if_needed(store=store, conversation_id=conv_id)

    # Append one pending-delivery timer turn and one in-flight excluded turn.
    _append_completed_turn(
        store,
        conv_id,
        51,
        requester_type="timer_req",
        delivery_state="pending_gateway",
    )
    current_task_id = _append_completed_turn(store, conv_id, 52)

    recorded_calls: list[dict[str, Any]] = []
    original_get_recent = store.get_recent_turns

    def spy_get_recent(conversation_id: str, limit=None, *, include_pending_delivery=True, after_turn_index=None):
        rows = original_get_recent(
            conversation_id,
            limit=limit,
            include_pending_delivery=include_pending_delivery,
            after_turn_index=after_turn_index,
        )
        recorded_calls.append(
            {
                "after_turn_index": after_turn_index,
                "include_pending_delivery": include_pending_delivery,
                "returned_count": len(rows),
                "min_turn_index": min((r["turn_index"] for r in rows), default=None),
            }
        )
        return rows

    store.get_recent_turns = spy_get_recent  # type: ignore[method-assign]

    prompt_context = compactor.build_prompt_context(
        store=store,
        conversation_id=conv_id,
        latest_request_text="Next user question",
        exclude_task_id=current_task_id,
    )
    assert recorded_calls
    for call in recorded_calls:
        assert call["include_pending_delivery"] is False
        assert call["after_turn_index"] == 46
        assert call["returned_count"] <= 6
        assert call["min_turn_index"] > 46
    assert "Turn 51" not in prompt_context
    assert current_task_id not in prompt_context

    # NativeHistoryProjector also passes after_turn_index.
    recorded_calls.clear()
    projected = NativeHistoryProjector().project(
        store=store,
        conversation_id=conv_id,
        exclude_task_id=current_task_id,
        available_tokens=20_000,
    )
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["after_turn_index"] == 46
    assert recorded_calls[0]["returned_count"] <= 6
    preview = projected.render_transcript_preview()
    assert "Goal turn 050" in preview
    assert "Goal turn 001" not in preview

    # Fallback store exposing only get_conversation_turns advances start_turn past epoch_through_turn (C04).
    fallback_calls: list[dict[str, Any]] = []

    class _FallbackStore:
        def get_latest_context_epoch(self, conversation_id: str):
            return {"context_epoch_id": "ep_46", "through_turn_index": 46, "preserved_suffix_start_turn": 47, "summary_markdown": "Epoch summary"}

        def get_conversation_turns(self, *, conversation_id: str, start_turn: int = 1, limit: int = 10):
            fallback_calls.append({"start_turn": start_turn, "limit": limit})
            return [
                {
                    "conversation_id": conversation_id,
                    "task_id": "task_47",
                    "turn_index": 47,
                    "task_status": "completed",
                    "problem_text": "Turn 47 request",
                    "final_answer_text": "Turn 47 answer",
                    "requester_type": "user_req",
                    "delivery_state": "not_applicable",
                }
            ]

    fallback_projected = NativeHistoryProjector(
        config=NativeHistoryConfig(max_turns_to_load=10)
    ).project(store=_FallbackStore(), conversation_id=conv_id, available_tokens=20_000)
    assert fallback_calls == [{"start_turn": 47, "limit": 10}]
    assert "Turn 47 request" in fallback_projected.render_transcript_preview()


def test_legacy_oversized_synopsis_shrinks_in_heuristic_and_llm_compactors(
    tmp_path: Path,
) -> None:
    from custom_agents.conversation_compaction.synopsis import MAX_SYNOPSIS_LIST_ENTRIES

    store, _ = _store(tmp_path)

    # 1. Heuristic compactor shrinks oversized legacy row (>40 entries).
    _seed_thread(store, "conv_legacy_heur")
    oversized = store.default_synopsis()
    oversized["goals"] = [f"Legacy goal {i:03d}" for i in range(1, 76)]
    oversized["important_facts"] = [f"Legacy fact {i:03d}" for i in range(1, 91)]
    store.update_thread_compaction(
        "conv_legacy_heur",
        synopsis_json=oversized,
        synopsis_markdown="Old legacy markdown",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, "conv_legacy_heur", 1)
    _append_completed_turn(store, "conv_legacy_heur", 2)

    heur = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        )
    )
    heur_result = heur.compact_if_needed(store=store, conversation_id="conv_legacy_heur")
    assert heur_result.compacted is True
    assert heur_result.summary_trimmed is True
    heur_thread = store.get_thread("conv_legacy_heur")
    assert len(heur_thread["synopsis_json"]["goals"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert len(heur_thread["synopsis_json"]["important_facts"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert "Legacy goal 001" not in heur_thread["synopsis_json"]["goals"]
    assert "Goal turn 001" in heur_thread["synopsis_markdown"]

    # 2. LLM compactor bounds oversized legacy synopsis BEFORE prompting and on output.
    _seed_thread(store, "conv_legacy_llm")
    store.update_thread_compaction(
        "conv_legacy_llm",
        synopsis_json=deepcopy(oversized),
        synopsis_markdown="Old legacy markdown",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, "conv_legacy_llm", 1)
    _append_completed_turn(store, "conv_legacy_llm", 2)

    noncompliant_model = _ScriptedSummaryModel(
        lambda prompt: {
            "goals": [f"LLM goal {i:03d}" for i in range(1, 51)],
            "important_facts": [f"LLM fact {i:03d}" for i in range(1, 51)],
            "summary_markdown": "Stale unbounded markdown from noncompliant LLM",
        }
    )
    llm_compactor = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        ),
        summarization_model=noncompliant_model,
    )
    llm_result = llm_compactor.compact_if_needed(store=store, conversation_id="conv_legacy_llm")
    assert llm_result.compacted is True
    assert llm_result.summary_trimmed is True
    # Prompt input was already capped to newest 40 legacy entries.
    prompt_existing = json.loads(
        noncompliant_model.prompts[0]
        .split("Existing synopsis JSON:\n", 1)[1]
        .split("\n\nNew turn block JSON:\n", 1)[0]
    )
    assert len(prompt_existing["goals"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert "Legacy goal 001" not in prompt_existing["goals"]
    assert "Legacy goal 075" in prompt_existing["goals"]
    # Output was capped to newest 40 and stale summary_markdown was rebuilt (C04).
    llm_thread = store.get_thread("conv_legacy_llm")
    assert len(llm_thread["synopsis_json"]["goals"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert "LLM goal 050" in llm_thread["synopsis_markdown"]
    assert "Stale unbounded markdown" not in llm_thread["synopsis_markdown"]


def test_compliant_llm_compactor_detects_rolling_trim_at_40_capacity(tmp_path: Path) -> None:
    """C02: a compliant LLM that drops turn 1 and returns 40 shifted items still triggers summary_trimmed."""
    from custom_agents.conversation_compaction.synopsis import MAX_SYNOPSIS_LIST_ENTRIES

    store, _ = _store(tmp_path)
    _seed_thread(store, "conv_compliant_llm")
    full_40 = store.default_synopsis()
    full_40["goals"] = [f"Goal {i:03d}" for i in range(1, MAX_SYNOPSIS_LIST_ENTRIES + 1)]
    store.update_thread_compaction(
        "conv_compliant_llm",
        synopsis_json=deepcopy(full_40),
        synopsis_markdown="### Goals\n- Goal 040",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, "conv_compliant_llm", 1)
    _append_completed_turn(store, "conv_compliant_llm", 2)

    # First: compliant LLM returns the exact same 40 goals (no eviction) -> summary_trimmed is False.
    unchanged_model = _ScriptedSummaryModel(
        lambda prompt: {
            "goals": [f"Goal {i:03d}" for i in range(1, MAX_SYNOPSIS_LIST_ENTRIES + 1)],
            "summary_markdown": "### Goals\n- Goal 040",
        }
    )
    compactor_same = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        ),
        summarization_model=unchanged_model,
    )
    res_same = compactor_same.compact_if_needed(store=store, conversation_id="conv_compliant_llm")
    assert res_same.compacted is True
    assert res_same.summary_trimmed is False

    # Next turn: compliant LLM shifts window to Goals 2..41 (40 items, dropping Goal 001) -> summary_trimmed is True!
    _append_completed_turn(store, "conv_compliant_llm", 3)
    shifted_model = _ScriptedSummaryModel(
        lambda prompt: {
            "goals": [f"Goal {i:03d}" for i in range(2, MAX_SYNOPSIS_LIST_ENTRIES + 2)],
            "summary_markdown": "### Goals\n- Goal 041",
        }
    )
    compactor_shifted = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        ),
        summarization_model=shifted_model,
    )
    res_shifted = compactor_shifted.compact_if_needed(store=store, conversation_id="conv_compliant_llm")
    assert res_shifted.compacted is True
    assert res_shifted.summary_trimmed is True
    latest_epoch = store.get_latest_context_epoch("conv_compliant_llm")
    assert latest_epoch is not None
    assert latest_epoch["summary_json"]["added"]["goals"] == ["Goal 041"]
    assert "goals" in latest_epoch["summary_json"]["trimmed_fields"]


def test_focused_conversation_with_dict_important_facts_compacts_cleanly(tmp_path: Path) -> None:
    """C03: focused conversations seeded with dict important_facts compact without AttributeError."""
    store, _ = _store(tmp_path)
    conv_id = "conv_focused_dict"
    _seed_thread(store, conv_id)
    seeded = store.default_synopsis()
    seeded["goals"] = ["Repair electric motor"]
    seeded["important_facts"] = [
        {
            "source_conversation_id": "conv_source",
            "turn_index": 2,
            "task_id": "task_2",
            "user_request_summary": "Repair motor",
            "assistant_summary": "Check bearings",
        }
    ]
    store.update_thread_compaction(
        conv_id,
        synopsis_json=seeded,
        synopsis_markdown="### Goals\n- Repair electric motor",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, conv_id, 1)
    _append_completed_turn(store, conv_id, 2)

    compactor = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        )
    )
    result = compactor.compact_if_needed(store=store, conversation_id=conv_id)
    assert result.compacted is True
    thread = store.get_thread(conv_id)
    assert all(isinstance(item, str) for item in thread["synopsis_json"]["important_facts"])
    assert any("Repair motor" in item for item in thread["synopsis_json"]["important_facts"])


def test_manual_compact_conversation_context_uses_after_turn_index_and_compact_metadata(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from custom_agents.task_operation_runtime import TaskOperationRuntime
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_tools.providers.context_memory import compact_conversation_context
    from storage.config import resolve_storage_settings
    from tests.broker_access_support import signed_task_token
    from tests.change_approval_support import use_signed_contexts
    from tests.task_work_support import set_agent_ref

    use_signed_contexts(monkeypatch)
    store, _ = _store(tmp_path)
    conv_id = "conv_manual_compact"
    _seed_thread(store, conv_id)
    synopsis = store.default_synopsis()
    synopsis["goals"] = [f"Goal {i}" for i in range(1, 35)]
    store.update_thread_compaction(
        conv_id,
        synopsis_json=synopsis,
        synopsis_markdown="### Goals\n- Goal 34",
        summarized_through_turn_index=10,
    )
    for idx in range(1, 13):
        _append_completed_turn(store, conv_id, idx)

    after_args: list[int | None] = []
    orig_get_recent = store.get_recent_turns

    def spy_get_recent(cid, limit=None, *, include_pending_delivery=True, after_turn_index=None):
        after_args.append(after_turn_index)
        return orig_get_recent(
            cid,
            limit=limit,
            include_pending_delivery=include_pending_delivery,
            after_turn_index=after_turn_index,
        )

    store.get_recent_turns = spy_get_recent  # type: ignore[method-assign]
    compactor = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            min_recent_turns=4,
            max_recent_turns=8,
        )
    )
    current_task_info = SimpleNamespace(
        meta=SimpleNamespace(
            conversation_id=conv_id,
            gateway_context=GatewayContext(
                canonical_user_id="person_1",
                task_context=signed_task_token("person_1", team_id="team_1", roles=("member",)),
            ),
        )
    )
    fake_agent = SimpleNamespace(
        id="lead",
        team_id="team_1",
        authorization_config={"enabled": False},
        test_task_id="task_manual_current",
        stores=AgentStoreRegistry(
            conversation_store=store,
            conversation_compactor=compactor,
        ),
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            get_task_info=lambda tid: current_task_info if tid == "task_manual_current" else None,
            storage_settings=resolve_storage_settings(
                {"backend": "sqlite", "sqlite": {"path": str(store._db_path)}}
            ),
        ),
    )

    set_agent_ref(fake_agent)
    try:
        raw = compact_conversation_context(
            conversation_id=conv_id,
            reason="manual",
        )
    finally:
        set_agent_ref(None)

    payload = json.loads(raw)
    assert "manual_epoch" in payload
    manual_epoch = payload["manual_epoch"]
    assert manual_epoch["summary_json"]["mode"] == "manual"
    # Manual compaction rolls up the 2 uncompacted turns (11..12) on top of the 34 prior goals -> 36.
    assert manual_epoch["summary_json"]["summary_list_counts"]["goals"] == 36
    assert "goals" not in manual_epoch["summary_json"]
    assert after_args and all(arg == 10 for arg in after_args)


def test_summary_trimmed_notification_routes_as_system_notice_and_protocol1_code() -> None:
    from assistant_gateway.application.delivery_presentation import GatewayDeliveryPresentation
    from assistant_gateway.application.transcript_service import GatewayTranscriptService
    from ua_kernel.gateway_domain.message_types import SYSTEM_NOTIFICATION_MESSAGE_TYPE
    from ua_kernel.gateway_domain.transcript import TRANSCRIPT_ROLE_SYSTEM
    from custom_agents.protocol1_work import (
        PROTOCOL1_NOTIFY_REASON_CODES,
        build_person_notify_body,
    )
    from custom_messages.contracts.delivery_v1 import UserNotification
    from custom_messages.contracts.notification_v1 import (
        CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
    )

    assert CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON in PROTOCOL1_NOTIFY_REASON_CODES
    notification = UserNotification(
        notification_id="conversation_summary_trimmed_1234",
        text="Summary trimmed notice.",
        reason=CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
    )
    message_type = GatewayDeliveryPresentation.message_type(notification)
    assert message_type == SYSTEM_NOTIFICATION_MESSAGE_TYPE
    assert GatewayTranscriptService._role_for_message_type(message_type) == TRANSCRIPT_ROLE_SYSTEM

    body = build_person_notify_body(
        notification=notification,
        delivery_ref="dr_person_1",
        conversation_id="conv_1",
    )
    assert body["reason"] == {
        "source": "code",
        "code": CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
    }


def _interactive_task_info(
    conversation_id: str,
    task_id: str,
    *,
    delivery_ref: str | None = "dr_person_1",
    delivery_mode: str = "interactive",
    requester_type: Any = None,
    parent_task_id: str | None = None,
    include_gateway_context: bool = True,
) -> Any:
    from types import SimpleNamespace

    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, RequesterType

    gw_ctx = (
        GatewayContext(
            canonical_user_id="person_1",
            delivery_ref=delivery_ref,
            delivery_mode=delivery_mode,
        )
        if include_gateway_context
        else None
    )
    return SimpleNamespace(
        task=Task(
            task_id=task_id,
            parent_task_id=parent_task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=f"Request for {task_id}",
            answer=f"Answer for {task_id}",
        ),
        meta=MessageMeta(
            from_agent_name="exampleuser",
            msg_correlation_id=f"corr_{task_id}",
            conversation_id=conversation_id,
            requester_type=requester_type or RequesterType.USER_REQUESTER,
            gateway_context=gw_ctx,
        ),
        header=MessageHeader(
            from_agent_id="gateway",
            response_routing_key="gateway.reply",
            agent_signature="",
        ),
    )


def _dummy_task_manager() -> Any:
    from types import SimpleNamespace

    from custom_agents.task_operation_runtime import TaskOperationRuntime

    return SimpleNamespace(
        operations_runtime=TaskOperationRuntime(),
        summarize_task_history_markdown=lambda **kwargs: "",
    )


def test_finalize_conversation_turn_emits_one_time_inline_notice_for_heuristic_and_llm_across_restarts(
    tmp_path: Path,
) -> None:
    import asyncio
    import logging

    from custom_agents.conversation_compaction.synopsis import MAX_SYNOPSIS_LIST_ENTRIES
    from custom_agents.conversation_runtime import finalize_conversation_turn
    from custom_messages.contracts.delivery_v1 import UserNotification
    from custom_messages.contracts.notification_v1 import (
        CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
    )

    store, _ = _store(tmp_path)
    sent: list[dict[str, Any]] = []

    async def fake_publish(*, message: Any, routing_key: str) -> None:
        sent.append({"envelope": message, "routing_key": routing_key})

    # --- 1. Heuristic compactor path ---
    conv_heur = "conv_warn_heur"
    _seed_thread(store, conv_heur)
    oversized = store.default_synopsis()
    oversized["goals"] = [f"Old goal {i:03d}" for i in range(1, 55)]
    store.update_thread_compaction(
        conv_heur,
        synopsis_json=oversized,
        synopsis_markdown="Old",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, conv_heur, 1)
    t2 = _append_completed_turn(store, conv_heur, 2)
    heur = HeuristicSlidingWindowCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        )
    )
    asyncio.run(
        finalize_conversation_turn(
            conversation_store=store,
            conversation_compactor=heur,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=_dummy_task_manager(),
            task_info=_interactive_task_info(conv_heur, t2),
            task_status="completed",
            logger=logging.getLogger("test"),
            agent_id="lead",
            team_id="team_1",
            named_agent_type="TeamLead",
            agent=None,
            publish=fake_publish,
            agent_name="Nova",
        )
    )
    assert len(sent) == 1
    envelope = sent[0]["envelope"]
    assert isinstance(envelope.msg_content, UserNotification)
    assert envelope.msg_content.reason == CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON
    assert "40 entries" in envelope.msg_content.text
    assert "/new" in envelope.msg_content.text
    assert "New Chat" in envelope.msg_content.text
    assert "knowledge page" in envelope.msg_content.text
    assert envelope.msg_meta.msg_correlation_id == envelope.msg_content.notification_id
    assert envelope.msg_header.idempotency_key == envelope.msg_content.notification_id
    assert envelope.msg_meta.msg_correlation_id != f"corr_{t2}"
    assert sent[0]["routing_key"] == "gateway.reply"
    assert store.get_thread(conv_heur)["summary_trim_warned_at"] is not None

    # Turn 3 on same store does NOT repeat.
    t3 = _append_completed_turn(store, conv_heur, 3)
    asyncio.run(
        finalize_conversation_turn(
            conversation_store=store,
            conversation_compactor=heur,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=_dummy_task_manager(),
            task_info=_interactive_task_info(conv_heur, t3),
            task_status="completed",
            logger=logging.getLogger("test"),
            agent_id="lead",
            team_id="team_1",
            named_agent_type="TeamLead",
            agent=None,
            publish=fake_publish,
            agent_name="Nova",
        )
    )
    assert len(sent) == 1

    # Simulated restart: fresh ConversationStore pointing at same DB does NOT repeat.
    reopened_store, _ = _store(tmp_path)
    t4 = _append_completed_turn(reopened_store, conv_heur, 4)
    asyncio.run(
        finalize_conversation_turn(
            conversation_store=reopened_store,
            conversation_compactor=heur,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=_dummy_task_manager(),
            task_info=_interactive_task_info(conv_heur, t4),
            task_status="completed",
            logger=logging.getLogger("test"),
            agent_id="lead",
            team_id="team_1",
            named_agent_type="TeamLead",
            agent=None,
            publish=fake_publish,
            agent_name="Nova",
        )
    )
    assert len(sent) == 1

    # --- 2. Compliant LLM compactor path (shifted 40 items at capacity, C02) ---
    sent.clear()
    conv_llm = "conv_warn_llm"
    _seed_thread(reopened_store, conv_llm)
    full_40 = reopened_store.default_synopsis()
    full_40["goals"] = [f"Goal {i:03d}" for i in range(1, MAX_SYNOPSIS_LIST_ENTRIES + 1)]
    reopened_store.update_thread_compaction(
        conv_llm,
        synopsis_json=full_40,
        synopsis_markdown="### Goals\n- Goal 040",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(reopened_store, conv_llm, 1)
    lt2 = _append_completed_turn(reopened_store, conv_llm, 2)
    shift_counter = {"n": 0}

    def _shifted_handler(_prompt: str) -> dict[str, Any]:
        shift_counter["n"] += 1
        start = 1 + shift_counter["n"]
        return {
            "goals": [f"Goal {i:03d}" for i in range(start, start + MAX_SYNOPSIS_LIST_ENTRIES)],
            "summary_markdown": f"### Goals\n- Goal {start + MAX_SYNOPSIS_LIST_ENTRIES - 1:03d}",
        }

    llm_compactor = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        ),
        summarization_model=_ScriptedSummaryModel(_shifted_handler),
    )
    asyncio.run(
        finalize_conversation_turn(
            conversation_store=reopened_store,
            conversation_compactor=llm_compactor,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=_dummy_task_manager(),
            task_info=_interactive_task_info(conv_llm, lt2),
            task_status="completed",
            logger=logging.getLogger("test"),
            agent_id="lead",
            team_id="team_1",
            named_agent_type="TeamLead",
            agent=None,
            publish=fake_publish,
            agent_name="Nova",
        )
    )
    assert len(sent) == 1
    assert sent[0]["envelope"].msg_content.reason == CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON

    # Next turn + restart does NOT repeat for LLM compactor either.
    reopened_again, _ = _store(tmp_path)
    lt3 = _append_completed_turn(reopened_again, conv_llm, 3)
    asyncio.run(
        finalize_conversation_turn(
            conversation_store=reopened_again,
            conversation_compactor=llm_compactor,
            conversation_artifact_offloader=None,
            strands_messages=[],
            task_manager=_dummy_task_manager(),
            task_info=_interactive_task_info(conv_llm, lt3),
            task_status="completed",
            logger=logging.getLogger("test"),
            agent_id="lead",
            team_id="team_1",
            named_agent_type="TeamLead",
            agent=None,
            publish=fake_publish,
            agent_name="Nova",
        )
    )
    assert len(sent) == 1


def test_summary_trimmed_notice_suppressed_for_silent_system_scheduled_and_missing_delivery_ref(
    tmp_path: Path,
) -> None:
    import asyncio
    import logging

    from ua_kernel.ports.conversation import CompactionResult
    from custom_agents.conversation_runtime import maybe_notify_conversation_summary_trimmed
    from custom_messages.enums import RequesterType

    store, _ = _store(tmp_path)
    conv_id = "conv_silent_cases"
    _seed_thread(store, conv_id)
    sent: list[Any] = []

    async def fake_publish(*, message: Any, routing_key: str) -> None:
        sent.append((message, routing_key))

    trimmed_result = CompactionResult(
        compacted=True,
        token_estimate=100,
        prompt_context="",
        summary_trimmed=True,
        summary_trim_already_warned=False,
    )

    suppressed_cases = [
        _interactive_task_info(conv_id, "t_no_ctx", include_gateway_context=False),
        _interactive_task_info(conv_id, "t_agent", requester_type=RequesterType.AGENT_REQUESTER),
        _interactive_task_info(
            conv_id,
            "t_cron",
            requester_type=RequesterType.TIMER_REQUESTER,
            delivery_mode="cron",
        ),
        # C01: interactive GatewayContext without delivery_ref must not raise AttributeError or emit.
        _interactive_task_info(conv_id, "t_no_ref", delivery_ref=None),
        _interactive_task_info(conv_id, "t_subtask", parent_task_id="parent_task_1"),
    ]
    for info in suppressed_cases:
        emitted = asyncio.run(
            maybe_notify_conversation_summary_trimmed(
                conversation_store=store,
                conversation_id=conv_id,
                compaction_result=trimmed_result,
                task_id=info.task.task_id,
                parent_task_id=info.task.parent_task_id,
                msg_meta=info.meta,
                msg_header=info.header,
                agent_id="lead",
                agent_name="Nova",
                publish=fake_publish,
                logger=logging.getLogger("test"),
            )
        )
        assert emitted is False

    assert sent == []
    assert store.get_thread(conv_id)["summary_trim_warned_at"] is None

    # Now a real interactive user turn with delivery_ref still emits once.
    interactive_info = _interactive_task_info(conv_id, "t_real_user", delivery_ref="dr_real_1")
    emitted = asyncio.run(
        maybe_notify_conversation_summary_trimmed(
            conversation_store=store,
            conversation_id=conv_id,
            compaction_result=trimmed_result,
            task_id=interactive_info.task.task_id,
            parent_task_id=None,
            msg_meta=interactive_info.meta,
            msg_header=interactive_info.header,
            agent_id="lead",
            agent_name="Nova",
            publish=fake_publish,
            logger=logging.getLogger("test"),
        )
    )
    assert emitted is True
    assert len(sent) == 1
    assert store.get_thread(conv_id)["summary_trim_warned_at"] is not None


def test_summary_trimmed_notice_concurrent_dedup_operations_runtime_and_failure_rollback(
    tmp_path: Path,
) -> None:
    import asyncio
    import logging

    from ua_kernel.ports.conversation import CompactionResult
    from custom_agents.conversation_runtime import maybe_notify_conversation_summary_trimmed

    store, _ = _store(tmp_path)
    conv_id = "conv_concurrency_rollback"
    _seed_thread(store, conv_id)

    trimmed_result = CompactionResult(
        compacted=True,
        token_estimate=100,
        prompt_context="",
        summary_trimmed=True,
        summary_trim_already_warned=False,
    )
    info = _interactive_task_info(conv_id, "t_1")
    runtime_calls: list[str] = []

    class _TrackingOpsRuntime:
        async def run(self, fn, *args, **kwargs):
            runtime_calls.append(getattr(getattr(fn, "func", fn), "__name__", "op"))
            return fn(*args, **kwargs)

    # 1. Transient publish failure rolls back via operations_runtime.run without raising (C05).
    async def failing_publish(*, message: Any, routing_key: str) -> None:
        raise RuntimeError("transport down")

    emitted_failed = asyncio.run(
        maybe_notify_conversation_summary_trimmed(
            conversation_store=store,
            conversation_id=conv_id,
            compaction_result=trimmed_result,
            task_id=info.task.task_id,
            parent_task_id=None,
            msg_meta=info.meta,
            msg_header=info.header,
            agent_id="lead",
            agent_name="Nova",
            publish=failing_publish,
            operations_runtime=_TrackingOpsRuntime(),
            logger=logging.getLogger("test"),
        )
    )
    assert emitted_failed is False
    assert runtime_calls == ["mark_summary_trim_warned", "clear_summary_trim_warned"]
    assert store.get_thread(conv_id)["summary_trim_warned_at"] is None

    # 2. If clear_summary_trim_warned ALSO fails during rollback, it logs and returns False without raising (C05).
    orig_clear = store.clear_summary_trim_warned

    def broken_clear(*args: Any, **kwargs: Any) -> bool:
        raise RuntimeError("db busy during rollback")

    store.clear_summary_trim_warned = broken_clear  # type: ignore[method-assign]
    try:
        emitted_double_fail = asyncio.run(
            maybe_notify_conversation_summary_trimmed(
                conversation_store=store,
                conversation_id=conv_id,
                compaction_result=trimmed_result,
                task_id=info.task.task_id,
                parent_task_id=None,
                msg_meta=info.meta,
                msg_header=info.header,
                agent_id="lead",
                agent_name="Nova",
                publish=failing_publish,
                operations_runtime=_TrackingOpsRuntime(),
                logger=logging.getLogger("test"),
            )
        )
        assert emitted_double_fail is False
    finally:
        store.clear_summary_trim_warned = orig_clear  # type: ignore[method-assign]
    # Reset claim for concurrency test.
    saved = store.get_thread(conv_id)["summary_trim_warned_at"]
    assert saved is not None
    assert store.clear_summary_trim_warned(conv_id, expected_warned_at=saved) is True

    # 3. Concurrent callers emit exactly one notice.
    sent: list[Any] = []

    async def ok_publish(*, message: Any, routing_key: str) -> None:
        await asyncio.sleep(0.01)
        sent.append(message)

    async def _run_concurrent() -> list[bool]:
        return await asyncio.gather(
            *[
                maybe_notify_conversation_summary_trimmed(
                    conversation_store=store,
                    conversation_id=conv_id,
                    compaction_result=trimmed_result,
                    task_id=f"t_conc_{i}",
                    parent_task_id=None,
                    msg_meta=info.meta,
                    msg_header=info.header,
                    agent_id="lead",
                    agent_name="Nova",
                    publish=ok_publish,
                    operations_runtime=_TrackingOpsRuntime(),
                    logger=logging.getLogger("test"),
                )
                for i in range(4)
            ]
        )

    outcomes = asyncio.run(_run_concurrent())
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 3
    assert len(sent) == 1


def test_turn_overflow_compaction_helper_notifies_once_via_turn_executor(tmp_path: Path) -> None:
    """C05: Strands turn executor's shared overflow compaction notifier emits once off the event loop."""
    import asyncio
    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from ua_kernel.ports.conversation import CompactionResult
    from custom_agents.task_operation_runtime import TaskOperationRuntime
    from custom_messages.contracts.notification_v1 import (
        CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON,
    )
    from tests.llm_turn_fixtures import turn_executor_for

    store, _ = _store(tmp_path)
    conv_id = "conv_turn_overflow"
    _seed_thread(store, conv_id)
    publish = AsyncMock()
    agent = SimpleNamespace(
        id="lead",
        name="Nova",
        logger=logging.getLogger("test"),
        task_manager=SimpleNamespace(operations_runtime=TaskOperationRuntime()),
        strands_runtime=AgentStrandsRuntimeState(context_engine=SimpleNamespace(conversation_store=store)),
        publish=publish,
        team_comms=SimpleNamespace(send_message=publish),
    )
    info = _interactive_task_info(conv_id, "t_overflow_1")
    request = SimpleNamespace(
        incoming_content=info.task,
        incoming_meta=info.meta,
        incoming_header=info.header,
    )
    trimmed = CompactionResult(
        compacted=True,
        token_estimate=500,
        prompt_context="",
        summary_trimmed=True,
        summary_trim_already_warned=False,
    )

    executor = turn_executor_for(agent)
    first = asyncio.run(
        executor._notify_if_conversation_summary_trimmed(
            compaction_result=trimmed,
            request=request,
        )
    )
    second = asyncio.run(
        executor._notify_if_conversation_summary_trimmed(
            compaction_result=trimmed,
            request=request,
        )
    )
    assert first is True
    assert second is False
    assert publish.await_count == 1
    envelope = publish.await_args.kwargs["message"]
    assert envelope.msg_content.reason == CONVERSATION_SUMMARY_TRIMMED_NOTIFICATION_REASON


def test_compliant_llm_shrinking_legacy_oversized_row_refreshes_stale_summary_markdown(
    tmp_path: Path,
) -> None:
    """F1: compliant LLM (<=40 output items) shrinking an oversized legacy row refreshes stale markdown."""
    from custom_agents.conversation_compaction.synopsis import MAX_SYNOPSIS_LIST_ENTRIES

    store, _ = _store(tmp_path)
    conv_id = "conv_legacy_compliant_llm"
    _seed_thread(store, conv_id)
    oversized = store.default_synopsis()
    oversized["goals"] = [f"Legacy goal {i:03d}" for i in range(1, 76)]
    oversized["important_facts"] = [f"Legacy fact {i:03d}" for i in range(1, 91)]
    oversized["summary_markdown"] = "### Goals\n- Legacy goal 001\n\n### Important Facts\n- Legacy fact 001"
    store.update_thread_compaction(
        conv_id,
        synopsis_json=oversized,
        synopsis_markdown=oversized["summary_markdown"],
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, conv_id, 1)
    _append_completed_turn(store, conv_id, 2)

    compliant_model = _ScriptedSummaryModel(
        lambda prompt: {
            "goals": [f"Legacy goal {i:03d}" for i in range(46, 76)] + ["New goal 001"],
            "important_facts": [f"Legacy fact {i:03d}" for i in range(61, 91)] + ["New fact 001"],
            "summary_markdown": "### Goals\n- Legacy goal 001 (stale echoed markdown)",
        }
    )
    compactor = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        ),
        summarization_model=compliant_model,
    )

    result = compactor.compact_if_needed(store=store, conversation_id=conv_id)
    assert result.compacted is True
    assert result.summary_trimmed is True

    # Prompt sent to the LLM had its stale summary_markdown refreshed to the newest legacy entries.
    prompt_existing = json.loads(
        compliant_model.prompts[0]
        .split("Existing synopsis JSON:\n", 1)[1]
        .split("\n\nNew turn block JSON:\n", 1)[0]
    )
    assert len(prompt_existing["goals"]) == MAX_SYNOPSIS_LIST_ENTRIES
    assert "Legacy goal 075" in prompt_existing["summary_markdown"]
    assert "Legacy goal 001" not in prompt_existing["summary_markdown"]

    # Saved summary_markdown was rebuilt from the newest entries (not stale echoed markdown).
    thread = store.get_thread(conv_id)
    assert thread is not None
    assert "New goal 001" in thread["synopsis_markdown"]
    assert "New fact 001" in thread["synopsis_markdown"]
    assert "Legacy goal 001" not in thread["synopsis_markdown"]
    assert "stale echoed markdown" not in thread["synopsis_markdown"]


def test_compliant_llm_pruning_from_40_to_fewer_with_new_item_triggers_trim_while_subcapacity_and_pure_filler_do_not(
    tmp_path: Path,
) -> None:
    """F2: capacity-driven pruning (40 -> <40 with new items) triggers summary_trimmed; sub-capacity or pure filler does not."""
    from custom_agents.conversation_compaction.synopsis import (
        MAX_SYNOPSIS_LIST_ENTRIES,
        detect_rolling_trimmed_fields,
    )

    # 1. Sub-capacity paraphrasing (20 -> 20 new strings) must NOT trigger trimming.
    sub_prev = {"goals": [f"Sub goal {i}" for i in range(1, 21)]}
    sub_next = {"goals": [f"Paraphrased goal {i}" for i in range(1, 21)]}
    assert detect_rolling_trimmed_fields(sub_prev, sub_next) == set()

    # 2. Pure filler removal at capacity with NO new items (40 -> 35 existing subset) must NOT trigger trimming.
    full_prev = {"goals": [f"Goal {i:03d}" for i in range(1, MAX_SYNOPSIS_LIST_ENTRIES + 1)]}
    filler_pruned = {"goals": [f"Goal {i:03d}" for i in range(6, MAX_SYNOPSIS_LIST_ENTRIES + 1)]}
    assert detect_rolling_trimmed_fields(full_prev, filler_pruned) == set()

    # 3. Capacity-driven pruning with a new item (40 -> 37 items, dropping 4 oldest + adding Goal 041) MUST trigger.
    pruned_with_new = {
        "goals": [f"Goal {i:03d}" for i in range(5, MAX_SYNOPSIS_LIST_ENTRIES + 1)] + ["Goal 041"]
    }
    assert detect_rolling_trimmed_fields(full_prev, pruned_with_new) == {"goals"}

    # End-to-end via LLMSummarizingConversationCompactor.
    store, _ = _store(tmp_path)
    conv_id = "conv_llm_compress_below_40"
    _seed_thread(store, conv_id)
    seeded = store.default_synopsis()
    seeded["goals"] = list(full_prev["goals"])
    store.update_thread_compaction(
        conv_id,
        synopsis_json=seeded,
        synopsis_markdown="### Goals\n- Goal 040",
        summarized_through_turn_index=0,
    )
    _append_completed_turn(store, conv_id, 1)
    _append_completed_turn(store, conv_id, 2)

    compressing_model = _ScriptedSummaryModel(
        lambda prompt: {
            "goals": list(pruned_with_new["goals"]),
            "summary_markdown": "### Goals\n- Goal 041",
        }
    )
    compactor = LLMSummarizingConversationCompactor(
        ConversationCompactionConfig(
            context_window_tokens=100_000,
            trigger_turn_count=1,
            min_recent_turns=1,
            max_recent_turns=1,
        ),
        summarization_model=compressing_model,
    )
    result = compactor.compact_if_needed(store=store, conversation_id=conv_id)
    assert result.compacted is True
    assert result.summary_trimmed is True
    latest_epoch = store.get_latest_context_epoch(conv_id)
    assert latest_epoch is not None
    assert "goals" in latest_epoch["summary_json"]["trimmed_fields"]
