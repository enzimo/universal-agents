from __future__ import annotations

import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from typing import Any

from strands.models import Model

from custom_agents.context_engine.thread_renderer import (
    BudgetedThreadContextRenderer,
    BudgetedThreadContextRendererConfig,
)
from custom_agents.conversation_compaction.base import ConversationCompactionConfig
from custom_agents.conversation_compaction.heuristic_compactor import (
    HeuristicSlidingWindowCompactor,
)
from custom_agents.conversation_compaction.llm_compactor import (
    LLMSummarizingConversationCompactor,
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
    assert len(added.get("goals", [])) == 1
    assert "Goal turn 292" in added["goals"][0]
    assert "Goal turn 292" in latest_epoch["summary_markdown"]

    # BudgetedThreadContextRenderer still renders the latest epoch cleanly.
    rendered = BudgetedThreadContextRenderer().render(
        store=store,
        conversation_id=conv_id,
        available_tokens=20_000,
    )
    assert "Goal turn 292" in rendered.text
    assert "Goal turn 001" not in rendered.text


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

    # BudgetedThreadContextRenderer also passes after_turn_index.
    recorded_calls.clear()
    rendered = BudgetedThreadContextRenderer().render(
        store=store,
        conversation_id=conv_id,
        exclude_task_id=current_task_id,
        available_tokens=20_000,
    )
    assert len(recorded_calls) == 1
    assert recorded_calls[0]["after_turn_index"] == 46
    assert recorded_calls[0]["returned_count"] <= 6
    assert "Goal turn 050" in rendered.text
    assert "Goal turn 001" not in rendered.text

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
                    "problem_text": "Turn 47 request",
                    "final_answer_text": "Turn 47 answer",
                    "requester_type": "user_req",
                    "delivery_state": "not_applicable",
                }
            ]

    fallback_rendered = BudgetedThreadContextRenderer(
        config=BudgetedThreadContextRendererConfig(max_turns_to_load=10)
    ).render(store=_FallbackStore(), conversation_id=conv_id, available_tokens=20_000)
    assert fallback_calls == [{"start_turn": 47, "limit": 10}]
    assert "Turn 47 request" in fallback_rendered.text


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
        _conversation_store=store,
        _conversation_compactor=compactor,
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
    assert manual_epoch["summary_json"]["summary_list_counts"]["goals"] == 34
    assert "goals" not in manual_epoch["summary_json"]
    assert after_args and all(arg == 10 for arg in after_args)
