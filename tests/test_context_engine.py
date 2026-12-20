from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from storage.task_records import TaskInfo
from custom_agents.context_engine import (
    ContextAssemblyRequest,
    ContextBudgetExceededError,
    ContextEngineAdapters,
    DefaultContextEngine,
    TurnFinalizationRequest,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from ua_kernel.instance_layout import InstanceLayout


def _request(**kwargs) -> ContextAssemblyRequest:
    """Ordinary test turns use the same metadata for identity and rendering."""

    execution_task_id = kwargs.pop("execution_task_id", getattr(kwargs["incoming_content"], "task_id", None))
    return ContextAssemblyRequest(identity_meta=kwargs["incoming_meta"], execution_task_id=execution_task_id, **kwargs)


class _TaskManager:
    def __init__(self, runtime_timing: str = "") -> None:
        from custom_agents.task_operation_runtime import TaskOperationRuntime

        self.operations_runtime = TaskOperationRuntime()
        self.runtime_timing = runtime_timing

    def render_execution_digest_markdown(self, *, task_id: str) -> str:
        assert task_id == "task_context_1"
        return "## Execution Digest\n- **Goal:** Keep context bounded."

    def summarize_task_history_markdown(
        self, *, task_id: str, include_execution_digest: bool = True
    ) -> str:
        assert task_id == "task_context_1"
        assert include_execution_digest is False
        return (
            "# Task Execution Summary: `task_context_1`\n\n## Rolling History\n- queued"
        )

    def render_task_runtime_timing_markdown(self, task_id: str, **kwargs) -> str:
        assert task_id == "task_context_1"
        return self.runtime_timing

    def render_task_query_history_markdown(self, task_id: str, *, latest_only=False) -> str:
        return ""

    def render_earlier_turn_work_markdown(self, task_id) -> str:
        return ""

    def get_task_info(self, task_id: str) -> TaskInfo:
        """The task as admitted, which the engine reads earlier files from: none here, and no conversation."""

        task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="")
        return TaskInfo(task, MessageHeader(), MessageMeta(), owner_person_id=None)

    @property
    def runtime_operations_coordinator(self):
        return SimpleNamespace(resolve_root_task_id=lambda task_id: task_id)


class _ConversationCompactor:
    def compact_if_needed(self, **kwargs):
        raise AssertionError(
            "compact_if_needed should not be called during phase-one assembly"
        )


class _ConversationStore:
    def __init__(self, turns=None):
        self.turns = turns or [
            {
                "conversation_id": "conversation_context_1",
                "task_id": "prior_task_1",
                "turn_index": 1,
                "task_status": "completed",
                "problem_text": "Earlier ask",
                "final_answer_text": "Earlier answer",
                "turn_summary_text": "Earlier ask was answered.",
                "tool_artifact_manifest": [],
                "requester_type": "user_req",
                "delivery_state": "not_applicable",
            }
        ]

    def get_recent_turns(
        self,
        conversation_id,
        limit=None,
        *,
        include_pending_delivery=True,
        after_turn_index=None,
    ):
        assert conversation_id == "conversation_context_1"
        assert include_pending_delivery is False
        turns = list(self.turns)
        if after_turn_index is not None:
            turns = [t for t in turns if int(t.get("turn_index") or 0) > int(after_turn_index)]
        return turns[:limit]


class _CountingModel:
    def __init__(self) -> None:
        self.calls = []

    async def count_tokens(
        self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
    ):
        self.calls.append(
            {
                "messages": messages,
                "tool_specs": tool_specs,
                "system_prompt": system_prompt,
                "system_prompt_content": system_prompt_content,
            }
        )
        rendered = json.dumps(messages, ensure_ascii=False, default=str)
        return max(1, len(rendered) // 4)


class _MemoryPluginManager:
    def hydrate(self, request):
        from custom_agents.context_engine.base import ContextSection

        return [
            ContextSection(
                name="coremem",
                text="Core Memory:\n[1] Team prefers explicit smoke tests.",
                priority=34,
                pinned=True,
                source="PinnedMemoryRepository.list_coremem",
                char_count=len("Core Memory:\n[1] Team prefers explicit smoke tests."),
                estimated_tokens=12,
                plugin_id="coremem",
                scope_kind="team_id",
                degradable=False,
                volatility="stable",
            )
        ]


def _engine(
    *, context_window_tokens: int = 10000, task_manager=None, **kwargs
) -> DefaultContextEngine:
    kwargs.setdefault("model", _CountingModel())
    return DefaultContextEngine(
        agent_id="agent_1",
        logger=None,
        task_manager=task_manager or _TaskManager(),
        conversation_store=_ConversationStore(),
        conversation_compactor=_ConversationCompactor(),
        system_prompt="System prompt text",
        context_window_tokens=context_window_tokens,
        reserved_output_tokens=kwargs.pop("reserved_output_tokens", 0),
        **kwargs,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda meta: "Request Time Context:\n- now",
            build_request_conversation_context=lambda meta, request_text: (
                "Request Conversation Context:\n- thread"
            ),
            build_team_routing_prompt_context=lambda: "route to specialists",
            verified_person_of=lambda meta: None,
        ),
    )


def test_default_context_engine_assembles_prompt_sections_with_budgeted_thread_accounting():
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use the prior turn.",
    )
    message_json = json.dumps(
        {"message_class": "CommsMessage", "msg_content": {"task_id": task.task_id}}
    )
    assembly = _engine(context_window_tokens=10000).assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="user",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json=message_json,
        )
    )

    prompt = assembly.prompt
    assert prompt.index("Workspace Turn Context:") < prompt.index("Team Routing Context:")
    assert prompt.index("Team Routing Context:") < prompt.index("[Turn task_id=prior_task_1]")
    assert prompt.index("[Turn task_id=prior_task_1]") < prompt.index("## Execution Digest")
    assert prompt.index("## Execution Digest") < prompt.index("Task History:")
    assert prompt.index("Task History:") < prompt.index("Request Time Context:")
    assert prompt.index("Request Time Context:") < prompt.index(
        "Request Conversation Context:"
    )
    assert prompt.index("Request Conversation Context:") < prompt.index(
        "Incoming Message Envelope:"
    )
    assert prompt.index("Incoming Message Envelope:") < prompt.index("Current Request:")
    assert assembly.stable_prompt
    assert assembly.dynamic_prompt
    assert assembly.current_user_block
    assert "Conversation Thread Context:" not in prompt
    assert [msg["role"] for msg in assembly.history_messages] == ["user", "assistant"]
    assert "Earlier ask" in assembly.history_messages[0]["content"][0]["text"]
    assert "Earlier answer" in assembly.history_messages[1]["content"][0]["text"]
    assert "Team Routing Context:" in assembly.stable_prompt
    assert "Request Time Context:" not in assembly.stable_prompt
    assert "Request Time Context:" in assembly.dynamic_prompt
    assert prompt.count("## Execution Digest") == 1
    assert "Earlier ask" in prompt
    assert "Earlier answer" in prompt
    assert "Earlier ask was answered." not in prompt
    assert "Turn summary:" not in prompt
    assert "Incoming Message Envelope:" in prompt
    assert not prompt.endswith(message_json)
    assert "> Use the prior turn." in assembly.current_user_block
    # Current request body is carried in canonical Block 0 (current_user_block), not duplicated in dynamic_prompt.
    assert "> Use the prior turn." not in assembly.dynamic_prompt

    sources = {item["name"]: item for item in assembly.source_lengths}
    assert sources["system_prompt"]["chars"] == len("System prompt text")
    assert (
        sources["current_request"]["source"]
        == "prompt_context_sanitization.render_current_request_context"
    )
    assert (
        sources["incoming_message"]["source"]
        == "prompt_context_sanitization.render_incoming_message_summary"
    )
    assert sources["incoming_message"]["chars"] == len(
        next(
            section.text
            for section in assembly.sections
            if section.name == "incoming_message"
        )
    )
    assert sources["conversation_history"]["pinned"] is False
    assert (
        sources["conversation_history"]["source"]
        == "NativeHistoryProjector.project"
    )
    assert sources["execution_digest"]["pinned"] is True
    assert assembly.max_context_tokens == 10000
    assert assembly.soft_limit_tokens == 8500
    assert assembly.estimated_tokens > 0
    assert assembly.context_fill_ratio is not None


def test_default_context_engine_preserves_sanitized_inner_request_for_recovery_prompt():
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Recover compactly.",
    )
    message_json = json.dumps(
        {"msg_meta": {"conversation_id": "current_recovery_conversation"}}
    )
    assembly = _engine().assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="user",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json=message_json,
            isolated_recovery_task=True,
        )
    )

    assert "Request Time Context:" in assembly.prompt
    assert "Team Routing Context:" in assembly.prompt
    assert "Current Request:" in assembly.prompt
    assert "Request Conversation Context:" not in assembly.prompt
    assert "User Preferences Memory:" not in assembly.prompt
    assert "Team Memory:" not in assembly.prompt
    assert "Long-Term Memory:" not in assembly.prompt
    assert assembly.history_messages == []
    assert "Conversation Thread Context:" not in assembly.prompt
    assert "current_recovery_conversation" not in assembly.prompt
    assert "Incoming Message Envelope:" in assembly.prompt


def test_default_context_engine_omits_old_thread_turns_when_thread_budget_is_exhausted():
    turns = []
    for index in range(1, 9):
        turns.append(
            {
                "conversation_id": "conversation_context_1",
                "task_id": f"prior_task_{index}",
                "turn_index": index,
                "task_status": "completed",
                "problem_text": f"Earlier request {index} " + ("x" * 500),
                "final_answer_text": f"Earlier answer {index} " + ("y" * 500),
                "turn_summary_text": f"Summary for turn {index}.",
                "tool_artifact_manifest": [],
                "requester_type": "user_req",
                "delivery_state": "not_applicable",
            }
        )
    engine = _engine(context_window_tokens=1200)
    engine.conversation_store = _ConversationStore(turns)
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use the prior turn.",
    )
    message_json = json.dumps(
        {"message_class": "CommsMessage", "msg_content": {"task_id": task.task_id}}
    )

    assembly = engine.assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="user",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json=message_json,
        )
    )

    assert assembly.history_messages
    assert "Conversation Thread Context:" not in assembly.prompt
    assert "[History trimmed:" in assembly.dynamic_prompt
    assert (
        'get_conversation_context_slice(conversation_id="conversation_context_1"'
        in assembly.dynamic_prompt
    )
    history_text = "\n".join(msg["content"][0]["text"] for msg in assembly.history_messages)
    assert "prior_task_8" in history_text
    assert "prior_task_1" not in history_text


def test_default_context_engine_adds_model_visible_soft_budget_warning():
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use the prior turn.",
    )
    message_json = json.dumps({"message_class": "CommsMessage", "payload": "x" * 200})

    assembly = _engine(
        context_window_tokens=700,
        soft_context_ratio=0.2,
        reserved_output_tokens=100,
    ).assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="user",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json=message_json,
        )
    )

    assert "Context Budget Warning:" in assembly.prompt
    assert any(
        warning["warning"] == "context_soft_limit_reached"
        for warning in assembly.warnings
    )
    assert assembly.hard_limit_tokens == 600
    assert assembly.reserved_output_tokens == 100


def test_default_context_engine_raises_when_hard_budget_is_exceeded():
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use the prior turn. " + ("x" * 5000),
    )
    message_json = json.dumps(
        {"message_class": "CommsMessage", "payload": "raw json should be compacted"}
    )

    with pytest.raises(ContextBudgetExceededError) as exc_info:
        _engine(context_window_tokens=300, reserved_output_tokens=100).assemble(
            _request(
                incoming_content=task,
                incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
                incoming_meta=MessageMeta(
                    from_agent_name="user",
                    conversation_id="conversation_context_1",
                    msg_correlation_id="corr_context_1",
                ),
                incoming_message_json=message_json,
            )
        )

    assert exc_info.value.hard_limit_tokens == 200
    assert exc_info.value.source_lengths


def test_default_context_engine_compacts_gateway_request_payload():
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement=(
            "[Gateway Context]\n"
            "- Origin: interactive\n"
            "- Session Key: session_test\n\n"
            "[User Profile]\n"
            "Name: Taylor\n\n"
            "[Delivery Preferences]\n"
            "Default delivery channel: telegram\n\n"
            "[Request]\n"
            "hello"
        ),
    )
    message_json = json.dumps(
        {
            "message_class": "CommsMessage",
            "msg_content": {
                "task_id": task.task_id,
                "problem_statement": task.problem_statement,
                "execution_history": [{"summary": task.problem_statement}],
            },
        }
    )
    assembly = _engine().assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(
                from_agent_id="user",
                agent_signature="",
                response_routing_key="user_queue",
            ),
            incoming_meta=MessageMeta(
                from_agent_name="Taylor",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
                request_timezone="America/Chicago",
                gateway_context=GatewayContext(
                    gateway_instance_name="nova",
                    session_key="session_test",
                    delivery_mode="interactive",
                    channel_name="telegram",
                ),
            ),
            incoming_message_json=message_json,
        )
    )

    # Untrusted problem_statement is strictly fenced in canonical Block 0 (current_user_block) and never
    # promoted into top-level Current User Context sections; unverified meta.from_agent_name is never shown.
    assert "<<<BEGIN USER MESSAGE>>>" in assembly.current_user_block
    assert "> [User Profile]" in assembly.current_user_block
    assert "> hello" in assembly.current_user_block
    assert "<<<END USER MESSAGE>>>" in assembly.current_user_block
    assert "Current User Context:" not in assembly.prompt
    assert "- From: Taylor" not in assembly.prompt
    assert "Name: Taylor" in assembly.current_user_block
    assert "Default delivery channel: telegram" in assembly.current_user_block
    assert "--- Incoming Message ---" not in assembly.prompt
    assert '"problem_statement"' not in assembly.prompt
    assert all(line.strip() != "[Request]" for line in assembly.prompt.splitlines())
    assert assembly.prompt.index("Gateway Delivery Context:") < assembly.prompt.index(
        "Current Request:"
    )
    assert "Current Request:" in assembly.dynamic_prompt


def _soul_layout(tmp_path) -> InstanceLayout:
    """An instance whose TeamLead SOUL.md sits in control/."""
    layout = InstanceLayout.at(tmp_path)
    layout.ensure_directories()
    layout.soul_path.write_text(
        "# Assistant Identity\n\nName: Nova\n", encoding="utf-8"
    )
    return layout


def test_default_context_engine_hydrates_team_lead_soul_each_turn(tmp_path):
    layout = _soul_layout(tmp_path)
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="hello",
    )
    message_json = json.dumps(
        {"message_class": "CommsMessage", "msg_content": {"task_id": task.task_id}}
    )
    engine = _engine(
        workspace_dir=str(layout.workspaces_dir),
        instance_root=str(layout.root),
        is_team_lead=True,
    )

    first = engine.assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="Taylor",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json=message_json,
        )
    )
    assert "Workspace Turn Context:" in first.prompt
    assert "Name: Nova" in first.prompt

    layout.soul_path.write_text(
        "# Assistant Identity\n\nName: Nova\nStyle: direct\n", encoding="utf-8"
    )
    second = engine.assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="Taylor",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json=message_json,
        )
    )

    assert "Style: direct" in second.prompt
    sources = {item["name"]: item for item in second.source_lengths}
    assert (
        sources["workspace_user_context"]["source"]
        == "workspace_prompt_context.build_workspace_turn_context"
    )


def test_default_context_engine_does_not_hydrate_soul_for_specialist(tmp_path):
    layout = _soul_layout(tmp_path)
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="hello",
    )
    engine = _engine(
        workspace_dir=str(layout.workspaces_dir),
        instance_root=str(layout.root),
        is_team_lead=False,
    )

    assembly = engine.assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="manager", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="Manager",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_specialist",
            ),
            incoming_message_json=json.dumps(
                {
                    "message_class": "CommsMessage",
                    "msg_content": {"task_id": task.task_id},
                }
            ),
        )
    )

    assert "Name: Nova" not in assembly.prompt


def test_default_context_engine_runs_plugin_lifecycle_hooks():
    class _Plugin:
        def __init__(self):
            self.events = []

        def ingest(self, request):
            self.events.append(("ingest", request.incoming_message_json))

        def assemble(self, request, assembly):
            self.events.append(("assemble", assembly.estimated_tokens))
            assembly.warnings.append({"warning": "plugin_seen"})
            return assembly

        def after_turn(self, request):
            self.events.append(("after_turn", request.task_status))

        def post_invocation(self, request, assembly, **kwargs):
            self.events.append(("post_invocation", kwargs.get("result")))

    plugin = _Plugin()
    task = Task(
        task_id="task_context_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Use the prior turn.",
    )
    engine = _engine(plugins=[plugin])
    assembly = engine.assemble(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="user",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json="{}",
        )
    )
    engine.after_turn(
        TurnFinalizationRequest(
            task_info=object(), task_status="completed", strands_messages=[]
        )
    )
    engine.post_invocation(
        _request(
            incoming_content=task,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(
                from_agent_name="user",
                conversation_id="conversation_context_1",
                msg_correlation_id="corr_context_1",
            ),
            incoming_message_json="{}",
        ),
        assembly,
        result="ok",
    )

    assert ("ingest", "{}") in plugin.events
    assert any(event[0] == "assemble" for event in plugin.events)
    assert ("after_turn", "completed") in plugin.events
    assert ("post_invocation", "ok") in plugin.events
    assert {"warning": "plugin_seen"} in assembly.warnings


def test_context_lifecycle_recorder_rotates_and_refuses_symlinks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from custom_agents.context_engine.plugins import (
        ContextLifecycleRecorderPlugin,
        DEFAULT_LIFECYCLE_LOG_BACKUP_COUNT,
        DEFAULT_LIFECYCLE_LOG_MAX_BYTES,
    )

    assert DEFAULT_LIFECYCLE_LOG_MAX_BYTES == 50 * 1024 * 1024
    assert DEFAULT_LIFECYCLE_LOG_BACKUP_COUNT == 3

    diag_dir = tmp_path / "state" / "diagnostics"
    plugin = ContextLifecycleRecorderPlugin(
        output_path="context_lifecycle.jsonl",
        diagnostics_dir=diag_dir,
        max_bytes=220,
        backup_count=3,
    )
    for index in range(15):
        plugin._append("assemble", {"task_id": f"task_{index:02d}", "warning_count": index})

    active = diag_dir / "context_lifecycle.jsonl"
    backups = [diag_dir / f"context_lifecycle.jsonl.{i}" for i in range(1, 4)]
    assert active.is_file()
    assert all(path.is_file() for path in backups)
    assert not (diag_dir / "context_lifecycle.jsonl.4").exists()
    for path in [active, *backups]:
        assert path.stat().st_size <= 220
        assert path.stat().st_mode & 0o077 == 0
    assert "task_14" in active.read_text(encoding="utf-8")

    # Symlink at context_lifecycle.jsonl is refused without modifying its target.
    outside = tmp_path / "outside.txt"
    outside.write_text("keep-me", encoding="utf-8")
    symlink_diag = tmp_path / "case_file" / "diagnostics"
    symlink_diag.mkdir(parents=True)
    (symlink_diag / "context_lifecycle.jsonl").symlink_to(outside)
    symlink_plugin = ContextLifecycleRecorderPlugin(
        output_path="context_lifecycle.jsonl",
        diagnostics_dir=symlink_diag,
        max_bytes=220,
        backup_count=3,
    )
    with caplog.at_level(logging.WARNING):
        symlink_plugin._append("ingest", {"task_id": "task_blocked"})
    assert outside.read_text(encoding="utf-8") == "keep-me"
    assert "Failed to record context lifecycle event" in caplog.text

    # Symlink at diagnostics/ directory itself is also refused.
    outside_dir = tmp_path / "outside_dir"
    outside_dir.mkdir()
    case_dir = tmp_path / "case_dir"
    case_dir.mkdir()
    (case_dir / "diagnostics").symlink_to(outside_dir)
    dir_plugin = ContextLifecycleRecorderPlugin(
        output_path="context_lifecycle.jsonl",
        diagnostics_dir=case_dir / "diagnostics",
        max_bytes=220,
        backup_count=3,
    )
    dir_plugin._append("ingest", {"task_id": "task_blocked_dir"})
    assert not list(outside_dir.iterdir())


def test_default_context_engine_orders_by_volatility_and_splits_stable_dynamic_blocks(
    tmp_path: Path,
) -> None:
    """Stable team/person context and memory precede history; live digests and timing trail ahead of current_request."""

    from custom_agents.memory_plugins.base import MemoryHydrationSection
    from custom_agents.memory_plugins.hydration import (
        BaseHydrationPlugin,
        CorememHydrationPlugin,
        UsermemHydrationPlugin,
    )
    from custom_agents.memory_plugins.manager import MemoryPluginManager
    from storage.pinned_memory_repository import PinnedMemoryFactRow

    def _fact(*, bank: str, memory_id: int, text: str, tag: str) -> PinnedMemoryFactRow:
        return PinnedMemoryFactRow(
            bank=bank,
            team_id="team_alpha" if bank == "coremem" else "",
            canonical_user_id="" if bank == "coremem" else "usr_alice",
            memory_id=memory_id,
            fact_uuid=f"fact_{bank}_{memory_id}",
            fact_text=text,
            valid_from_utc="2026-06-01T00:00:00+00:00",
            invalid_after_utc=None,
            tags_json=json.dumps([tag]),
            metadata_json="{}",
            source_conversation_id=None,
            source_task_id=None,
            source_turn_index=None,
            source_gateway_session_key=None,
            source_channel_name=None,
            source_chat_id=None,
            source_thread_id=None,
            created_by_kind="user",
            created_by_id="usr_alice",
            created_by_display_name="Alice",
            created_at_utc="2026-06-01T00:00:00+00:00",
            updated_at_utc="2026-06-01T00:00:00+00:00",
        )

    class _PinnedRepo:
        def list_coremem(self, *, team_id: str, now_utc: str | None = None, sort: str = "memory_id"):
            return [
                _fact(bank="coremem", memory_id=1, text="Team core fact.", tag="ops"),
            ]

        def list_usermem(self, *, canonical_user_id: str, now_utc: str | None = None, sort: str = "memory_id"):
            assert canonical_user_id == "usr_alice"
            return [
                _fact(bank="usermem", memory_id=1, text="Alice personal fact.", tag="prefs"),
            ]

    class _TurnRecallStub(BaseHydrationPlugin):
        plugin_id = "domain_topic_recall"
        default_priority = 44
        default_pinned = False
        default_degradable = True
        scope_kind = "team_and_user"
        volatility = "turn"

        def enabled(self, config, context):
            return bool(context.canonical_user_id)

        def hydrate(self, context):
            return [
                MemoryHydrationSection(
                    name="domain_topic_recall",
                    text="## Related Topic Thread Hints\n- conv_prev",
                    priority=44,
                    pinned=False,
                    source="stub",
                    plugin_id=self.plugin_id,
                    scope_kind=self.scope_kind,
                    degradable=True,
                    volatility=self.volatility,
                )
            ]

    class _KnowledgeRecallStub(BaseHydrationPlugin):
        plugin_id = "knowledge_recall"
        default_priority = 45
        default_pinned = False
        default_degradable = True
        scope_kind = "team_and_user"
        volatility = "turn"

        def enabled(self, config, context):
            return True

        def hydrate(self, context):
            return [
                MemoryHydrationSection(
                    name="knowledge_recall",
                    text="## Knowledge pages that may help\n- team/runbook",
                    priority=45,
                    pinned=False,
                    source="stub",
                    plugin_id=self.plugin_id,
                    scope_kind=self.scope_kind,
                    degradable=True,
                    volatility=self.volatility,
                )
            ]

    state = {
        "time": "Request Time Context:\n- 2026-12-19T10:00:00Z",
        "tool_setup": "Tool setup for the person you work for: GitHub ready (worked 2 days ago).",
        "changed": 'Changed since your last step: schedule "daily" (Alice).',
        "shared": "Shared work: 1 active claim.",
        "ledger": "Your Work:\n- 1 open task",
        "team_view": "Team View:\n- worker_1 busy",
    }

    class _RichTaskManager(_TaskManager):
        def render_earlier_turn_work_markdown(self, task_id) -> str:
            return "## Earlier Turn Work\n- Checked staging logs."

    def _build_engine(verified_person: str | None) -> DefaultContextEngine:
        mem_mgr = MemoryPluginManager(
            agent_id="agent_1",
            team_id="team_alpha",
            named_agent_type="TeamArchitect",
            verified_person_of=lambda _m: verified_person,
            pinned_memory_repository=_PinnedRepo(),
            hydration_plugins=[
                CorememHydrationPlugin(),
                UsermemHydrationPlugin(),
                _TurnRecallStub(),
                _KnowledgeRecallStub(),
            ],
        )
        layout = _soul_layout(tmp_path)
        return DefaultContextEngine(
            agent_id="agent_1",
            logger=logging.getLogger("test.volatility"),
            task_manager=_RichTaskManager(runtime_timing="Task Runtime Timing:\n- started 10:00"),
            conversation_store=_ConversationStore(),
            conversation_compactor=_ConversationCompactor(),
            system_prompt="System prompt text",
            context_window_tokens=16000,
            reserved_output_tokens=1000,
            model=_CountingModel(),
            workspace_dir=str(layout.workspaces_dir),
            instance_root=str(layout.root),
            is_team_lead=True,
            memory_plugin_manager=mem_mgr,
            adapters=ContextEngineAdapters(
                build_request_time_context=lambda _m: state["time"],
                build_request_conversation_context=lambda _m, _t: "Request Conversation Context:\n- conv_1",
                build_team_routing_prompt_context=lambda: "route to specialists",
                verified_person_of=lambda _m: verified_person,
                build_person_role_context=lambda _m: "Person you work for: owner (a team administrator).",
                build_tool_setup_context=lambda _m: state["tool_setup"],
                build_changed_records_context=lambda _m: state["changed"],
                build_shared_work_context=lambda _m, _tid: state["shared"],
                build_work_ledger_digest=lambda _req: state["ledger"],
                build_team_view_context=lambda _m: state["team_view"],
                build_verified_sender_line=lambda *_a: "Verified sender: Alice (person, owner).",
            ),
        )

    meta = MessageMeta(
        from_agent_name="SpoofedSender",
        conversation_id="conversation_context_1",
        msg_correlation_id="corr_1",
        gateway_context=GatewayContext(canonical_user_id="usr_alice"),
    )
    engine = _build_engine("usr_alice")
    turn1 = engine.assemble(
        _request(
            incoming_content=Task(
                task_id="task_context_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="First ask.",
            ),
            incoming_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
            incoming_meta=meta,
            incoming_message_json="{}",
            provider_prompt_suffix="Provider suffix line.",
        )
    )

    ordered_markers = [
        "Workspace Turn Context:",
        "Team Routing Context:",
        "Person you work for:",
        "## Core Memory",
        "## User Memory",
        "[Turn task_id=prior_task_1]",
        "[Turn task_id=task_context_1]",
        "## Execution Digest",
        "Task History:",
        "## Earlier Turn Work",
        "## Related Topic Thread Hints",
        "## Knowledge pages that may help",
        "Request Time Context:",
        "Request Conversation Context:",
        "Tool setup for the person you work for:",
        "Changed since your last step:",
        "Shared work: 1 active claim.",
        "Your Work:",
        "Team View:",
        "Task Runtime Timing:",
        "Incoming Message Envelope:",
        "Current Request",
        "Provider suffix line.",
    ]
    positions = [turn1.prompt.index(marker) for marker in ordered_markers]
    assert positions == sorted(positions), f"Out-of-order sections: {list(zip(ordered_markers, positions))}"

    # Stable prompt holds only Layer 2; history_messages holds Layer 3; dynamic prompt holds Layer 4 + Layer 5.
    for stable_marker in (
        "Workspace Turn Context:",
        "Team Routing Context:",
        "Person you work for:",
        "## Core Memory",
        "## User Memory",
    ):
        assert stable_marker in turn1.stable_prompt
        assert stable_marker not in turn1.dynamic_prompt
    assert turn1.history_messages
    assert "Conversation Thread Context:" not in turn1.prompt
    for dynamic_marker in (
        "## Related Topic Thread Hints",
        "## Knowledge pages that may help",
        "Request Time Context:",
        "Tool setup for the person you work for:",
        "Changed since your last step:",
        "Shared work: 1 active claim.",
        "Your Work:",
        "Team View:",
        "Task Runtime Timing:",
        "Current Request",
    ):
        assert dynamic_marker not in turn1.stable_prompt
        assert dynamic_marker in turn1.dynamic_prompt

    # Verified-sender and untrusted-content fencing invariants remain intact.
    assert "Verified sender: Alice (person, owner)." in turn1.dynamic_prompt
    assert "SpoofedSender" not in turn1.prompt
    assert "> First ask." in turn1.current_user_block

    # Turn 2 changes every dynamic field: stable_prompt remains byte-identical.
    state["time"] = "Request Time Context:\n- 2026-12-19T10:05:00Z"
    state["tool_setup"] = "Tool setup for the person you work for: GitHub ready (worked today)."
    state["changed"] = ""
    state["shared"] = "Shared work: 2 active claims."
    state["ledger"] = "Your Work:\n- 2 open tasks"
    state["team_view"] = "Team View:\n- worker_1 idle"
    turn2 = engine.assemble(
        _request(
            incoming_content=Task(
                task_id="task_context_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Second ask.",
            ),
            incoming_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
            incoming_meta=meta,
            incoming_message_json="{}",
        )
    )
    assert turn2.stable_prompt == turn1.stable_prompt
    assert turn2.dynamic_prompt != turn1.dynamic_prompt

    # Owner isolation: when verified_person_of returns None, personal memory and hints stay excluded.
    unverified_engine = _build_engine(None)
    unverified_turn = unverified_engine.assemble(
        _request(
            incoming_content=Task(
                task_id="task_context_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="System ask.",
            ),
            incoming_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
            incoming_meta=meta,
            incoming_message_json="{}",
        )
    )
    assert "Team core fact." in unverified_turn.stable_prompt
    assert "Alice personal fact." not in unverified_turn.prompt
    assert "Related Topic Thread Hints" not in unverified_turn.prompt


def test_default_context_engine_places_conversation_attachments_in_trailing_dynamic_slot(
    tmp_path: Path,
) -> None:
    """conversation_attachments lands after team_view_context and before task_runtime_timing in dynamic_prompt only."""
    from custom_agents._ports import CONVERSATION_ATTACHMENTS_PORT
    from custom_agents.context_engine.default import DefaultContextEngine

    attachment_text = {"value": "Files from earlier in this conversation:\n- att_1 quarterly_report.pdf"}

    class _AttachmentsTaskManager(_TaskManager):
        def get_task_info(self, task_id):
            return SimpleNamespace(task_id=task_id, conversation_id="conversation_context_1")

    class _StubAttachmentsPort:
        def task_attachments_inventory(
            self,
            _task_manager,
            _task_info,
            _conversation_store,
            *,
            is_team_lead: bool,
            exclude_ids: list[str],
        ) -> str:
            assert is_team_lead is True
            assert exclude_ids == []
            return attachment_text["value"]

    layout = _soul_layout(tmp_path)
    engine = DefaultContextEngine(
        agent_id="agent_1",
        logger=logging.getLogger("test.attachments_slot"),
        task_manager=_AttachmentsTaskManager(runtime_timing="Task Runtime Timing:\n- started 10:00"),
        conversation_store=_ConversationStore(),
        conversation_compactor=_ConversationCompactor(),
        system_prompt="System prompt text",
        context_window_tokens=16000,
        reserved_output_tokens=1000,
        model=_CountingModel(),
        workspace_dir=str(layout.workspaces_dir),
        instance_root=str(layout.root),
        is_team_lead=True,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "route to specialists",
            verified_person_of=lambda _m: None,
            build_team_view_context=lambda _m: "Team View:\n- worker_1 busy",
        ),
    )
    meta = MessageMeta(
        from_agent_name="Alice",
        conversation_id="conversation_context_1",
        msg_correlation_id="corr_att_1",
    )
    with CONVERSATION_ATTACHMENTS_PORT.override(_StubAttachmentsPort()):
        turn1 = engine.assemble(
            _request(
                incoming_content=Task(
                    task_id="task_context_1",
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Summarize the report.",
                ),
                incoming_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
                incoming_meta=meta,
                incoming_message_json="{}",
            )
        )
        ordered = [
            "Team Routing Context:",
            "Team View:",
            "Files from earlier in this conversation:",
            "Task Runtime Timing:",
            "Current Request",
        ]
        positions = [turn1.prompt.index(marker) for marker in ordered]
        assert positions == sorted(positions)
        assert "Files from earlier in this conversation:" not in turn1.stable_prompt
        assert "Files from earlier in this conversation:" in turn1.dynamic_prompt

        attachment_text["value"] = "Files from earlier in this conversation:\n- att_1 quarterly_report.pdf\n- att_2 notes.txt"
        turn2 = engine.assemble(
            _request(
                incoming_content=Task(
                    task_id="task_context_1",
                    task_type=MessageMetaType.REQUEST,
                    problem_statement="Check notes too.",
                ),
                incoming_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
                incoming_meta=meta,
                incoming_message_json="{}",
            )
        )
        assert turn2.stable_prompt == turn1.stable_prompt
        assert "att_2 notes.txt" in turn2.dynamic_prompt


def test_default_context_engine_places_memory_plugins_by_declared_volatility_not_priority() -> None:
    """Custom plugins land in their declared tier regardless of numeric priority; undeclared defaults to 'turn'."""

    from custom_agents.memory_plugins.base import MemoryHydrationSection
    from custom_agents.memory_plugins.hydration import BaseHydrationPlugin
    from custom_agents.memory_plugins.manager import MemoryPluginManager

    class _HighPriorityTurnPlugin(BaseHydrationPlugin):
        plugin_id = "custom_turn_high_prio"
        default_priority = 1
        default_pinned = False
        scope_kind = "team_id"
        volatility = "turn"

        def enabled(self, config, context):
            return True

        def hydrate(self, context):
            return [self._section(context, name="custom_turn_high_prio", text="TURN HIGH PRIO", source="custom")]

    class _UndeclaredPlugin:
        plugin_id = "custom_undeclared"
        default_priority = 2
        default_pinned = False
        scope_kind = "team_id"

        def enabled(self, config, context):
            return True

        def hydrate(self, context):
            return [
                MemoryHydrationSection(
                    name="custom_undeclared",
                    text="UNDECLARED DEFAULT TURN",
                    priority=2,
                    pinned=False,
                    source="custom",
                    plugin_id=self.plugin_id,
                    scope_kind=self.scope_kind,
                )
            ]

    class _LowPriorityStablePlugin(BaseHydrationPlugin):
        plugin_id = "custom_stable_low_prio"
        default_priority = 99
        default_pinned = True
        scope_kind = "team_id"
        volatility = "stable"

        def enabled(self, config, context):
            return True

        def hydrate(self, context):
            return [self._section(context, name="custom_stable_low_prio", text="STABLE LOW PRIO", source="custom")]

    mem_mgr = MemoryPluginManager(
        agent_id="agent_1",
        team_id="team_alpha",
        named_agent_type="TeamArchitect",
        verified_person_of=lambda _m: None,
        hydration_plugins=[
            _HighPriorityTurnPlugin(),
            _UndeclaredPlugin(),
            _LowPriorityStablePlugin(),
        ],
    )
    assembly = _engine(memory_plugin_manager=mem_mgr).assemble(
        _request(
            incoming_content=Task(
                task_id="task_context_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Check tiers.",
            ),
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(conversation_id="conversation_context_1"),
            incoming_message_json="{}",
        )
    )

    assert "STABLE LOW PRIO" in assembly.stable_prompt
    assert "TURN HIGH PRIO" not in assembly.stable_prompt
    assert "UNDECLARED DEFAULT TURN" not in assembly.stable_prompt
    assert assembly.history_messages
    assert assembly.prompt.index("STABLE LOW PRIO") < assembly.prompt.index("[Turn task_id=prior_task_1]")
    assert assembly.prompt.index("[Turn task_id=prior_task_1]") < assembly.prompt.index("TURN HIGH PRIO")
    assert assembly.prompt.index("[Turn task_id=prior_task_1]") < assembly.prompt.index("UNDECLARED DEFAULT TURN")
    assert assembly.prompt.index("TURN HIGH PRIO") < assembly.prompt.index("UNDECLARED DEFAULT TURN")
    assert assembly.prompt.index("UNDECLARED DEFAULT TURN") < assembly.prompt.index("Request Time Context:")


def test_two_block_user_message_places_cache_point_after_stable_block_across_turns() -> None:
    """Anthropic, Bedrock, and LiteLLM Claude routes keep an identical cached stable block across turns."""

    from strands.models.anthropic import AnthropicModel
    from strands.models.bedrock import BedrockModel
    from strands.models.litellm import LiteLLMModel
    from strands.models.model import CacheConfig

    from custom_agents.sdk.strands.turn import LLMTurnExecutor

    executor = LLMTurnExecutor.__new__(LLMTurnExecutor)
    executor.read_settings = lambda: SimpleNamespace(
        id="agent_1",
        supports_image_input=True,
        model_provider="anthropic",
        model_id="claude-sonnet-4-6",
    )
    executor.logger = logging.getLogger("test.two_block")
    executor.context = lambda: SimpleNamespace(estimate_tokens=lambda text: max(1, len(text) // 4))

    now_label = {"value": "Request Time Context:\n- 2026-12-19T10:00:00Z"}
    engine = DefaultContextEngine(
        agent_id="agent_1",
        logger=logging.getLogger("test.two_block"),
        task_manager=_TaskManager(),
        conversation_store=_ConversationStore(),
        conversation_compactor=_ConversationCompactor(),
        system_prompt="System prompt text",
        context_window_tokens=10000,
        reserved_output_tokens=0,
        model=_CountingModel(),
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: now_label["value"],
            build_request_conversation_context=lambda _m, _t: "Request Conversation Context:\n- thread",
            build_team_routing_prompt_context=lambda: "route to specialists",
            verified_person_of=lambda _m: None,
        ),
    )

    task1 = Task(task_id="task_context_1", task_type=MessageMetaType.REQUEST, problem_statement="Turn one.")
    assembly1 = engine.assemble(
        _request(
            incoming_content=task1,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(conversation_id="conversation_context_1"),
            incoming_message_json="{}",
        )
    )
    # Appending a runtime suffix preserves stable_prompt byte-for-byte.
    assembly1_suffixed = executor._append_provider_prompt_suffix(
        assembly1,
        text="Runtime note.",
        name="runtime_turn_instructions",
        source="test",
    )
    assert assembly1_suffixed.stable_prompt == assembly1.stable_prompt
    assert "Runtime note." in assembly1_suffixed.dynamic_prompt

    blocks1 = executor._build_strands_prompt_input(
        assembly1_suffixed.prompt,
        task1,
        direct_images=([], []),
        assembly=assembly1_suffixed,
        layer2_in_system=True,
    )
    trailing1 = executor._dynamic_trailing_blocks_for_prompt_input(
        blocks1, assembly1_suffixed, layer2_in_system=True
    )
    assert isinstance(blocks1, list) and len(blocks1) == 3
    assert [m["role"] for m in blocks1] == ["user", "assistant", "user"]
    assert trailing1 == 1
    assert blocks1[-1]["content"][0] == {"text": assembly1_suffixed.current_user_block}

    # Turn 2 changes timestamp and request AND carries an image attachment.
    now_label["value"] = "Request Time Context:\n- 2026-12-19T10:05:00Z"
    task2 = Task(task_id="task_context_1", task_type=MessageMetaType.REQUEST, problem_statement="Turn two.")
    assembly2 = engine.assemble(
        _request(
            incoming_content=task2,
            incoming_header=MessageHeader(from_agent_id="user", agent_signature=""),
            incoming_meta=MessageMeta(conversation_id="conversation_context_1"),
            incoming_message_json="{}",
        )
    )
    img_block = {"image": {"format": "png", "source": {"bytes": b"\x89PNG"}}}
    blocks2 = executor._build_strands_prompt_input(
        assembly2.prompt,
        task2,
        direct_images=([img_block], [{"status": "included"}]),
        assembly=assembly2,
        layer2_in_system=True,
    )
    trailing2 = executor._dynamic_trailing_blocks_for_prompt_input(
        blocks2, assembly2, layer2_in_system=True
    )
    assert isinstance(blocks2, list) and len(blocks2) == 3
    assert [m["role"] for m in blocks2] == ["user", "assistant", "user"]
    assert trailing2 == 2
    assert blocks1[:2] == blocks2[:2]
    assert assembly1.stable_prompt == assembly2.stable_prompt

    msg1 = blocks1
    msg2 = blocks2
    system_blocks = [{"text": "SYS"}, {"text": assembly1.stable_prompt}]
    cache_cfg = CacheConfig(strategy="auto", ttl="1h")
    tool_specs = [
        {
            "name": "ping",
            "description": "Ping.",
            "inputSchema": {"json": {"type": "object", "properties": {}}},
        }
    ]

    # Anthropic format_request: Turn 1 and Turn 2 keep identical system + history prefix and <= 4 cache points.
    am = AnthropicModel(model_id="claude-sonnet-4-6", max_tokens=1024, cache_config=cache_cfg)
    ar1 = am.format_request(msg1, tool_specs=tool_specs, system_prompt_content=system_blocks, dynamic_trailing_blocks=trailing1)
    ar2 = am.format_request(msg2, tool_specs=tool_specs, system_prompt_content=system_blocks, dynamic_trailing_blocks=trailing2)
    assert ar1["system"] == ar2["system"]
    assert ar1["messages"][:2] == ar2["messages"][:2]
    assert ar1["messages"][-1]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in ar1["messages"][-1]["content"][1]
    assert "cache_control" not in ar2["messages"][-1]["content"][1]
    ar1_points = (
        sum(1 for t in ar1["tools"] if "cache_control" in t)
        + sum(1 for b in ar1["system"] if "cache_control" in b)
        + sum(1 for m in ar1["messages"] for b in m["content"] if "cache_control" in b)
    )
    assert ar1_points <= 4

    # Bedrock format_request: Turn 1 and Turn 2 keep identical system + history prefix + cachePoint before dynamic blocks.
    bm = BedrockModel(model_id="us.anthropic.claude-sonnet-4-6", cache_config=cache_cfg)
    br1 = bm.format_request(
        msg1,
        tool_specs=tool_specs,
        system_prompt_content=system_blocks,
        dynamic_trailing_blocks=trailing1,
    )
    br2 = bm.format_request(
        msg2,
        tool_specs=tool_specs,
        system_prompt_content=system_blocks,
        dynamic_trailing_blocks=trailing2,
    )
    assert br1["system"] == br2["system"]
    assert br1["messages"][:2] == br2["messages"][:2]
    assert br1["messages"][-1]["content"][1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    assert br2["messages"][-1]["content"][1] == {"cachePoint": {"type": "default", "ttl": "1h"}}
    br1_points = (
        sum(1 for t in br1.get("toolConfig", {}).get("tools", []) if "cachePoint" in t)
        + sum(1 for b in br1.get("system", []) if "cachePoint" in b)
        + sum(1 for m in br1["messages"] for b in m["content"] if "cachePoint" in b)
    )
    assert br1_points <= 4

    # LiteLLM Claude route: Turn 1 and Turn 2 keep identical system + history prefix and cached Block 0.
    lm = LiteLLMModel(model_id="anthropic/claude-sonnet-4-6", cache_config=cache_cfg)
    lr1 = lm.format_request(msg1, tool_specs=tool_specs, system_prompt_content=system_blocks, dynamic_trailing_blocks=trailing1)
    lr2 = lm.format_request(msg2, tool_specs=tool_specs, system_prompt_content=system_blocks, dynamic_trailing_blocks=trailing2)
    users1 = [m for m in lr1["messages"] if m["role"] == "user"]
    users2 = [m for m in lr2["messages"] if m["role"] == "user"]
    assert users1[0] == users2[0]
    assert users1[-1]["content"][0]["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert "cache_control" not in users1[-1]["content"][1]
    assert "cache_control" not in users2[-1]["content"][1]


def test_native_history_projector_excludes_unfinished_turns_and_quantizes_omission(tmp_path: Path) -> None:
    """Unfinished earlier turns stay out of Layer 3 and budget trimming drops in quantized steps."""
    from custom_agents.context_engine.native_history import NativeHistoryConfig, NativeHistoryProjector
    from custom_agents.conversation_store import ConversationStore

    store = ConversationStore(
        db_path=str(tmp_path / "conv.db"),
        artifacts_dir=tmp_path / "artifacts",
    )
    conv_id = "conv_native_rules"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_1",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        owner_named_agent_type="TeamArchitect",
        requester_name="User",
        requester_id="user_1",
        root_task_id="t1",
    )
    for idx in range(1, 7):
        tid = f"t{idx}"
        store.append_turn(
            conversation_id=conv_id,
            task_id=tid,
            followup_to_task_id=f"t{idx - 1}" if idx > 1 else None,
            owner_agent_id="lead_1",
            requester_name="User",
            requester_id="user_1",
            correlation_id=f"c{idx}",
            problem_text=f"User prompt {idx} " + ("a" * 300),
            task_status="completed" if idx != 4 else "running",
        )
        if idx != 4:
            store.update_turn_completion(
                task_id=tid,
                task_status="completed",
                final_answer_text=f"Assistant answer {idx} " + ("b" * 300),
                turn_summary_text=f"Summary {idx}",
            )

    projector = NativeHistoryProjector(config=NativeHistoryConfig(trim_step_turns=4))
    full = projector.project(store=store, conversation_id=conv_id, available_tokens=50_000)
    # Turn 4 is still running so it must NOT appear in Layer 3 history_messages.
    assert [m["role"] for m in full.messages] == ["user", "assistant"] * 5
    joined_full = "\n".join(m["content"][0]["text"] for m in full.messages)
    assert "User prompt 4" not in joined_full
    assert len(full.unfinished_turns) == 1
    assert "Turn 4" in full.unfinished_notice
    assert "running" in full.unfinished_notice

    # Tight budget drops turns in quantized step size (4 turns dropped, leaving the final 1 terminal turn).
    trimmed = projector.project(store=store, conversation_id=conv_id, available_tokens=300)
    assert trimmed.omitted_turn_count == 4
    assert trimmed.visible_turn_count == 1
    assert "[History trimmed: 4 older completed turn(s)" in trimmed.omitted_notice
    assert "User prompt 6" in trimmed.messages[0]["content"][0]["text"]


def test_default_context_engine_freezes_layer2_snapshot_and_emits_context_deltas(tmp_path: Path) -> None:
    """DefaultContextEngine freezes Layer 2 on Turn 1 and emits bounded <context_delta> on Turn 2 additions."""
    from storage.config import resolve_storage_settings
    from storage.pinned_memory_changes import MemoryWriter
    from storage.pinned_memory_repository import create_pinned_memory_repository
    from custom_agents.conversation_store import ConversationStore

    db_path = tmp_path / "layer2_live.db"
    settings = resolve_storage_settings(
        {"backend": "sqlite", "sqlite": {"path": str(db_path)}},
        base_dir=str(tmp_path),
    )
    store = ConversationStore(
        db_path=str(db_path),
        artifacts_dir=tmp_path / "artifacts",
        storage_settings=settings,
    )
    mem_repo = create_pinned_memory_repository(settings)
    writer = MemoryWriter.system("team_1")
    mem_repo.create_coremem(team_id="team_1", fact_text="Base team rule.", capacity=50, writer=writer)

    conv_id = "conv_live_l2"
    store.ensure_thread(
        conversation_id=conv_id,
        team_id="team_1",
        owner_canonical_user_id="usr_1",
        owner_agent_id="lead_1",
        owner_agent_name="Lead",
        owner_named_agent_type="TeamArchitect",
        requester_name="Alice",
        requester_id="usr_1",
        root_task_id="task_context_1",
    )

    class _BankMemMgr:
        def __init__(self) -> None:
            self.pinned_memory_repository = mem_repo

        def hydrate(self, _request):
            return []

        def list_active_memory_banks(self, *, team_id=None, canonical_user_id=None):
            return (
                mem_repo.list_coremem(team_id=team_id or "team_1"),
                mem_repo.list_usermem(canonical_user_id=canonical_user_id) if canonical_user_id else [],
                {"coremem": "loaded", "usermem": "loaded"},
            )

    engine = DefaultContextEngine(
        agent_id="lead_1",
        named_agent_type="TeamArchitect",
        team_id="team_1",
        logger=logging.getLogger("test.live_l2"),
        task_manager=_TaskManager(),
        conversation_store=store,
        conversation_compactor=_ConversationCompactor(),
        memory_plugin_manager=_BankMemMgr(),
        system_prompt="System prompt text",
        context_window_tokens=16_000,
        reserved_output_tokens=1_000,
        model=_CountingModel(),
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "Request Time Context:\n- 2026-12-19T10:00:00Z",
            build_request_conversation_context=lambda _m, _t: "",
            build_team_routing_prompt_context=lambda: "Team Routing Context:\n- engineer",
            verified_person_of=lambda _m: "usr_1",
        ),
    )
    meta = MessageMeta(from_agent_name="Alice", conversation_id=conv_id, msg_correlation_id="c1")
    req1 = _request(
        incoming_content=Task(task_id="task_context_1", task_type=MessageMetaType.REQUEST, problem_statement="Turn one."),
        incoming_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
        incoming_meta=meta,
        incoming_message_json="{}",
    )
    a1 = engine.assemble(req1)
    assert "Base team rule." in a1.stable_prompt
    assert a1.layer2_snapshot_sha256
    assert a1.layer2_delta_rev == 0
    assert a1.layer2_deltas_text == ""

    # Add a new coremem fact after Turn 1: Turn 2 keeps frozen Layer 2 byte-identical and emits <context_delta rev="1">.
    mem_repo.create_coremem(team_id="team_1", fact_text="Added rule after turn 1.", capacity=50, writer=writer)
    a2 = engine.assemble(req1)
    assert a2.stable_prompt == a1.stable_prompt
    assert a2.layer2_snapshot_sha256 == a1.layer2_snapshot_sha256
    assert a2.layer2_delta_rev == 1
    assert '<context_delta rev="1">' in a2.layer2_deltas_text
    assert "Added rule after turn 1." in a2.dynamic_prompt
    assert "Added rule after turn 1." not in a2.stable_prompt
