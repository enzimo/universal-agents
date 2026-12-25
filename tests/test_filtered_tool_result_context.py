from __future__ import annotations

from custom_agents.task_operation_runtime import TaskOperationRuntime
import json
import math
from types import SimpleNamespace

import pytest
from strands import Agent, tool
from strands.hooks import AfterModelCallEvent, BeforeModelCallEvent
from strands.models.model import Model
from strands.types.exceptions import ContextWindowOverflowException, ModelThrottledException

from custom_agents.filtered_tool_result_context import (
    FilteredToolResultConversationManager,
)
from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage
from ua_kernel.instance_layout import InstanceLayout


def _storage(tmp_path, **identity):
    """Offloaded tool results live in the instance's state/tool_results.

    The runtime hands the manager the per-call offloader's storage, which
    knows the agent, team and task (identity) even when a hook only sees the
    Strands Agent.
    """
    return TaskAwareWorkspaceStorage(artifact_root=InstanceLayout.at(tmp_path).tool_results_dir, **identity)


def _agent(tmp_path, messages, *, model=None):
    return SimpleNamespace(
        messages=messages,
        model=model,
        workspace_dir=str(tmp_path),
        task_manager=SimpleNamespace(
            operations_runtime=TaskOperationRuntime(),
            current_task_id="task_filter_test",
        ),
    )


def _tool_messages(text: str):
    return [
        {
            "role": "assistant",
            "content": [{"toolUse": {"toolUseId": "tool_1", "name": "web_fetch"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "tool_1",
                        "status": "success",
                        "content": [{"text": text}],
                    }
                }
            ],
        },
    ]


class _CountingModel:
    def __init__(self) -> None:
        self.calls = []

    async def count_tokens(
        self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None
    ):
        self.calls.append(messages)
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)


def _model() -> _CountingModel:
    return _CountingModel()


def _event(agent, *, projected_input_tokens=None, invocation_state=None):
    return SimpleNamespace(
        agent=agent,
        projected_input_tokens=projected_input_tokens,
        invocation_state=invocation_state
        if invocation_state is not None
        else {"request_state": {}},
    )


def _successful_model_call(manager, agent, *, invocation_state=None):
    """Run the hooks around a model response that accepted these results."""
    state = invocation_state if invocation_state is not None else {"request_state": {}}
    manager._on_before_model_call(BeforeModelCallEvent(agent=agent, invocation_state=state))
    manager._on_after_model_call(
        AfterModelCallEvent(
            agent=agent,
            invocation_state=state,
            stop_response=AfterModelCallEvent.ModelStopResponse(
                message={"role": "assistant", "content": [{"text": "Read the results."}]},
                stop_reason="end_turn",
            ),
        )
    )


class _PressureModel(_CountingModel):
    def __init__(self, *, context_window_limit=None, utilization=None) -> None:
        super().__init__()
        self.context_window_limit = context_window_limit
        self.utilization = utilization
        self.utilization_calls = []

    def estimate_utilization(self, input_tokens: int) -> float:
        self.utilization_calls.append(input_tokens)
        if self.utilization is not None:
            return float(self.utilization)
        return input_tokens / self.context_window_limit


class _AlwaysOverflowModel(Model):
    def __init__(self) -> None:
        self.calls = 0
        self._config = {"model_id": "test-overflow", "context_window_limit": 1000}

    def update_config(self, **model_config):
        self._config.update(model_config)

    def get_config(self):
        return dict(self._config)

    async def structured_output(
        self, output_model, prompt, system_prompt=None, **kwargs
    ):
        del output_model, prompt, system_prompt, kwargs
        if False:
            yield {}

    async def stream(
        self,
        messages,
        tool_specs=None,
        system_prompt=None,
        *,
        tool_choice=None,
        system_prompt_content=None,
        invocation_state=None,
        **kwargs,
    ):
        del (
            messages,
            tool_specs,
            system_prompt,
            tool_choice,
            system_prompt_content,
            invocation_state,
            kwargs,
        )
        self.calls += 1
        raise ContextWindowOverflowException("synthetic provider overflow")
        if False:
            yield {}


class _ProgressiveTestConversationManager(FilteredToolResultConversationManager):
    """Test-only reducer that proves repeated progress still obeys the cap."""

    def _manage_messages(self, agent, **kwargs):
        if kwargs.get("emit_pressure_warnings", True):
            return 0
        text = agent.messages[0]["content"][0]["text"]
        agent.messages[0]["content"][0]["text"] = text[: max(1, len(text) // 2)]
        return 1


def test_reactive_overflow_reduces_current_tool_result_without_warning_messages(
    tmp_path,
):
    text = "large current tool result " * 1200
    messages = _tool_messages(text)
    agent = _agent(tmp_path, messages)
    model = _model()
    manager = FilteredToolResultConversationManager(
        storage=_storage(tmp_path),
        config={
            "max_total_tokens": 500,
            "warning_ratio": 0.75,
            "aggressive_ratio": 0.90,
        },
        model=model,
    )
    invocation_state = {"request_state": {}}
    manager._on_before_invocation(SimpleNamespace(invocation_state=invocation_state))
    tokens_before = manager._message_token_count(messages)

    manager.reduce_context(
        agent,
        e=ContextWindowOverflowException("provider rejected input"),
    )

    tokens_after = manager._message_token_count(messages)
    replacement = json.loads(
        messages[1]["content"][0]["toolResult"]["content"][0]["text"]
    )
    assert replacement["artifact_only"] is True
    assert tokens_after < tokens_before
    assert not any(
        message["role"] == "user"
        and "inner_loop_context_warning" in message["content"][0].get("text", "")
        for message in messages
    )


def test_real_strands_overflow_path_stops_after_no_progress(tmp_path):
    model = _AlwaysOverflowModel()
    manager = FilteredToolResultConversationManager(
        storage=_storage(tmp_path),
        config={"max_total_tokens": 1000},
        model=model,
    )
    agent = Agent(
        model=model,
        conversation_manager=manager,
        callback_handler=None,
        retry_strategy=None,
    )

    with pytest.raises(ContextWindowOverflowException):
        agent("x" * 10_000)

    assert model.calls == 1


def test_real_strands_overflow_path_caps_retries_despite_repeated_progress(tmp_path):
    model = _AlwaysOverflowModel()
    manager = _ProgressiveTestConversationManager(
        storage=_storage(tmp_path),
        config={"reactive_overflow": {"max_total_recovery_attempts": 2}},
        model=model,
    )
    agent = Agent(
        model=model,
        conversation_manager=manager,
        callback_handler=None,
        retry_strategy=None,
    )

    with pytest.raises(ContextWindowOverflowException):
        agent("x" * 10_000)

    assert model.calls == 3


def test_filtered_context_keeps_seen_results_stable_below_overflow_and_never_touches_system(tmp_path):
    system_text = "<html><body>" + ("system contract " * 1000) + "</body></html>"
    normal_text = "<html><body>" + ("normal tool " * 300) + "</body></html>"
    messages = [
        {
            "role": "system",
            "content": [
                {
                    "toolResult": {
                        "toolUseId": "system_tool",
                        "status": "success",
                        "content": [{"text": system_text}],
                    }
                }
            ],
        },
        *_tool_messages(normal_text),
    ]
    agent = _agent(tmp_path, messages)
    manager = FilteredToolResultConversationManager(
        storage=_storage(tmp_path),
        config={
            "max_total_tokens": 25000,
            "filters": {"html_document": {"trigger_tokens": 25}},
        },
        model=_model(),
    )

    # Below overflow thresholds, already-seen tool results stay byte-identical
    # so prompt-cache prefixes are not mutated mid-turn.
    _successful_model_call(manager, agent)
    manager.apply_management(agent, invocation_state={"request_state": {}})

    assert messages[0]["content"][0]["toolResult"]["content"][0]["text"] == system_text
    assert messages[2]["content"][0]["toolResult"]["content"][0]["text"] == normal_text

    # Under reactive overflow, non-system tool results collapse to artifact_only
    # while system message content is still never touched.
    manager.config["max_total_tokens"] = 500
    manager.reduce_context(
        agent,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )
    assert messages[0]["content"][0]["toolResult"]["content"][0]["text"] == system_text
    normal_replacement = json.loads(
        messages[2]["content"][0]["toolResult"]["content"][0]["text"]
    )
    assert normal_replacement["filtered_tool_result"] is True
    assert normal_replacement["artifact_only"] is True


def _tool_exchange(tool_use_id: str, name: str, text: str) -> list[dict]:
    return [
        {"role": "assistant", "content": [{"toolUse": {"toolUseId": tool_use_id, "name": name, "input": {}}}]},
        {
            "role": "user",
            "content": [{"toolResult": {"toolUseId": tool_use_id, "status": "success", "content": [{"text": text}]}}],
        },
    ]


def _result_text(messages: list[dict], tool_use_id: str) -> str:
    for message in messages:
        for block in message.get("content", []):
            result = block.get("toolResult") if isinstance(block, dict) else None
            if result and result["toolUseId"] == tool_use_id:
                return result["content"][0]["text"]
    raise AssertionError(f"no result for {tool_use_id}")


_STAGED_PLAN = json.dumps(
    {
        "change_id": "settings_change_01KSTAGED",
        "changes": [{"path": "current_agent.llm.model_id", "value": "anthropic/claude-haiku-5-5"}],
        "instructions": "Tell the person it works and ask them to confirm. " * 40,
    }
)
_HTML_DOCUMENT = "<html><body>" + "<p>Important content for the next step</p>" * 400 + "</body></html>"


class _ScriptedLeadUnderPressure(Model):
    """Calls the staging tool, then records what the next model call receives."""

    def __init__(self) -> None:
        self._config = {"model_id": "scripted", "context_window_limit": 5_500}
        self.second_call_results: list[str] = []

    def update_config(self, **model_config):
        self._config.update(model_config)

    def get_config(self):
        return dict(self._config)

    async def count_tokens(self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None):
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        results = [
            block["toolResult"]["content"][0]["text"]
            for message in messages
            for block in message.get("content", [])
            if "toolResult" in block
        ]
        yield {"messageStart": {"role": "assistant"}}
        if not results:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "stage_model_switch", "toolUseId": "stage_1"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            # As in the reported log: the provider counts ~90% of the window
            # before the conversation (system prompt, tool specs, reply schema).
            usage = {"inputTokens": 4_950, "outputTokens": 20, "totalTokens": 4_970}
            yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}
            return
        self.second_call_results = results
        yield {"contentBlockDelta": {"delta": {"text": "It works. Confirm?"}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def test_real_strands_turn_shows_the_staged_change_id_under_projected_pressure(tmp_path):
    @tool
    def stage_model_switch() -> str:
        """Stage the model switch."""
        return _STAGED_PLAN

    model = _ScriptedLeadUnderPressure()
    manager = FilteredToolResultConversationManager(storage=_storage(tmp_path), model=model)
    # A brand-new conversation: only the fixed overhead fills the window.
    agent = Agent(model=model, tools=[stage_model_switch], conversation_manager=manager, callback_handler=None)

    agent("Switch your model to anthropic/claude-haiku-5-5 with high effort.")

    pressure_warnings = [
        message
        for message in agent.messages
        if message["role"] == "user" and "projected_pressure" in message["content"][0].get("text", "")
    ]
    assert pressure_warnings, "the scenario must run under projected pressure"
    assert model.second_call_results == [_STAGED_PLAN]


class _RetryingLead(_ScriptedLeadUnderPressure):
    """Read old research, call a tool, then reject or retry its next response."""

    def __init__(self, *, failure: str) -> None:
        super().__init__()
        self._config["context_window_limit"] = 10_000
        self.failure = failure
        self.calls = 0
        self.result_attempts: list[dict[str, str]] = []
        self.manager = None
        self.accepted_message_tokens = None

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        self.calls += 1
        self.result_attempts.append(
            {
                block["toolResult"]["toolUseId"]: block["toolResult"]["content"][0]["text"]
                for message in messages
                for block in message.get("content", [])
                if "toolResult" in block
            }
        )
        if self.failure == "overflow" and self.calls >= 2:
            message_tokens = await self.count_tokens(messages)
            if self.accepted_message_tokens is None:
                # The provider needs a small reduction. Old research is enough,
                # so the fresh staging result must remain available on retry.
                self.accepted_message_tokens = message_tokens - 100
                self.manager.config["max_total_tokens"] = math.ceil(
                    self.accepted_message_tokens / self.manager.config["warning_ratio"]
                )
            if message_tokens > self.accepted_message_tokens:
                raise ContextWindowOverflowException("provider input limit exceeded")
        if self.failure == "throttle" and self.calls == 2:
            raise ModelThrottledException("provider rate limit")

        yield {"messageStart": {"role": "assistant"}}
        if self.calls == 1:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "fresh_result", "toolUseId": "stage_1"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            # Fixed provider input makes the fresh result encounter pressure.
            input_tokens = 8_850 if self.failure == "overflow" else 9_500
            usage = {"inputTokens": input_tokens, "outputTokens": 20, "totalTokens": input_tokens + 20}
            yield {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}
            return
        yield {"contentBlockDelta": {"delta": {"text": "Read the fresh result."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def test_real_strands_overflow_keeps_unread_staging_result_when_old_research_is_enough(tmp_path):
    @tool
    def fresh_result() -> str:
        """Return a staged settings change."""
        return _STAGED_PLAN

    old_text = "old research text " * 100
    model = _RetryingLead(failure="overflow")
    manager = FilteredToolResultConversationManager(
        storage=_storage(tmp_path),
        config={"projected_token_pressure": {"enabled": False}},
        model=model,
    )
    model.manager = manager
    agent = Agent(
        model=model,
        tools=[fresh_result],
        messages=_tool_exchange("old_read", "web_fetch", old_text),
        conversation_manager=manager,
        callback_handler=None,
        retry_strategy=None,
    )

    agent("Stage the model switch.")

    assert model.calls == 3
    rejected = model.result_attempts[1]
    retried = model.result_attempts[2]
    assert rejected == {"old_read": old_text, "stage_1": _STAGED_PLAN}
    assert json.loads(retried["old_read"])["artifact_only"] is True
    assert retried["stage_1"] == _STAGED_PLAN


def test_cancelled_model_call_does_not_mark_fresh_html_read(tmp_path):
    html = _HTML_DOCUMENT

    @tool
    def fresh_result() -> str:
        """Return the HTML document needed for the next step."""
        return html

    model = _RetryingLead(failure="cancel")
    manager = FilteredToolResultConversationManager(storage=_storage(tmp_path), model=model)
    agent = Agent(model=model, tools=[fresh_result], conversation_manager=manager, callback_handler=None)

    def cancel_after_tool(event: BeforeModelCallEvent) -> None:
        if any(block.get("toolResult") for message in event.agent.messages for block in message.get("content", [])):
            event.cancel = "Stopped before reading the result."

    agent.add_hook(cancel_after_tool, BeforeModelCallEvent)

    agent("Read the document.")

    assert model.calls == 1
    assert _result_text(agent.messages, "stage_1") == html
    assert "stage_1" not in manager._seen_tool_result_ids


class _MultiToolPrefixModel(Model):
    """Calls two tools in sequence and snapshots every message prefix it receives."""

    def __init__(self) -> None:
        self._config = {"model_id": "multi-tool-prefix", "context_window_limit": 200_000}
        self.snapshots: list[list[dict]] = []

    def update_config(self, **model_config):
        self._config.update(model_config)

    def get_config(self):
        return dict(self._config)

    async def count_tokens(self, messages, tool_specs=None, system_prompt=None, system_prompt_content=None):
        del tool_specs, system_prompt, system_prompt_content
        return max(1, len(json.dumps(messages, ensure_ascii=False, default=str)) // 4)

    async def structured_output(self, output_model, prompt, system_prompt=None, **kwargs):  # pragma: no cover
        raise NotImplementedError
        yield {}

    async def stream(self, messages, tool_specs=None, system_prompt=None, **kwargs):
        del tool_specs, system_prompt, kwargs
        self.snapshots.append(json.loads(json.dumps(messages, default=str)))
        call_num = len(self.snapshots)
        yield {"messageStart": {"role": "assistant"}}
        if call_num == 1:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "fetch_bundle", "toolUseId": "t_bundle"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        if call_num == 2:
            yield {"contentBlockStart": {"start": {"toolUse": {"name": "check_status", "toolUseId": "t_status"}}}}
            yield {"contentBlockDelta": {"delta": {"toolUse": {"input": "{}"}}}}
            yield {"contentBlockStop": {}}
            yield {"messageStop": {"stopReason": "tool_use"}}
            return
        yield {"contentBlockDelta": {"delta": {"text": "Done."}}}
        yield {"contentBlockStop": {}}
        yield {"messageStop": {"stopReason": "end_turn"}}


def test_real_strands_multi_tool_turn_offloads_once_at_ingestion_and_keeps_prefix_byte_stable(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
    from tests.task_work_support import bind_task

    raw_bundle = "self.__webpack_chunk = [" + ("function(a,b){return a+b;}," * 200) + "];"

    @tool
    def fetch_bundle() -> str:
        """Fetch a noisy JS bundle."""
        return raw_bundle

    @tool
    def check_status() -> str:
        """Return a short status line."""
        return "status=ok"

    model = _MultiToolPrefixModel()
    artifact_root = InstanceLayout.at(tmp_path).tool_results_dir
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=model,
        artifact_root=artifact_root,
        team_id="team-1",
        agent_id="agent-1",
        named_agent_type="TeamLead",
    )
    manager = FilteredToolResultConversationManager(
        storage=offloader.storage,
        model=model,
    )
    agent = Agent(
        model=model,
        tools=[fetch_bundle, check_status],
        hooks=[offloader],
        conversation_manager=manager,
        callback_handler=None,
    )

    bind_task("task_multi_tool_stable")
    agent("Inspect the bundle and then check status.")

    assert len(model.snapshots) == 3
    call2_messages = model.snapshots[1]
    call3_messages = model.snapshots[2]

    # Call 2 already sees the ingestion-offloaded bundle (never the raw JS payload)
    bundle_seen_on_call2 = _result_text(call2_messages, "t_bundle")
    payload = json.loads(bundle_seen_on_call2)
    assert payload["offloaded_tool_result"] is True
    assert payload["filtered_tool_result"] is True
    assert payload["filter"] == "javascript_or_bundle"
    assert payload["artifact_only"] is False

    # Call 3 sees the exact byte-identical prefix from call 2 (no mid-turn rewrite)
    assert call3_messages[: len(call2_messages)] == call2_messages
    assert _result_text(call3_messages, "t_bundle") == bundle_seen_on_call2

    # Exactly one artifact manifest was persisted for the offloaded bundle
    manifests = list(artifact_root.rglob("manifest.json"))
    assert len(manifests) == 1
    assert manifests[0] == artifact_root.parent.parent / "state" / "tool_results" / manifests[0].relative_to(artifact_root)


def test_overflow_reduction_reuses_ingestion_offloaded_manifest_without_duplicating_artifact(tmp_path):
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
    from strands.hooks import AfterToolCallEvent
    from tests.task_work_support import bind_task

    model = _model()
    artifact_root = InstanceLayout.at(tmp_path).tool_results_dir
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=model,
        artifact_root=artifact_root,
        team_id="team-1",
        agent_id="agent-1",
        named_agent_type="TeamLead",
    )
    raw_html = "<!DOCTYPE html><html><body>" + ("<div>content block</div>" * 300) + "</body></html>"
    event = AfterToolCallEvent(
        agent=SimpleNamespace(model=model, team_id="team-1", id="agent-1", named_agent_type="TeamLead"),
        selected_tool=SimpleNamespace(tool_name="web_fetch"),
        tool_use={"name": "web_fetch", "toolUseId": "tool_1", "input": {}},
        invocation_state={"request_state": {}},
        result={"toolUseId": "tool_1", "status": "success", "content": [{"text": raw_html}]},
    )
    bind_task("task_reuse_manifest")
    offloader._after_tool_call(event)

    ingestion_text = event.result["content"][0]["text"]
    ingestion_payload = json.loads(ingestion_text)
    manifest_path = ingestion_payload["artifact_manifest_path"]
    assert len(list(artifact_root.rglob("manifest.json"))) == 1

    messages = _tool_messages(ingestion_text)
    agent = _agent(tmp_path, messages, model=model)
    manager = FilteredToolResultConversationManager(
        storage=offloader.storage,
        config={"max_total_tokens": 100},
        model=model,
    )
    manager.reduce_context(
        agent,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )

    reduced = json.loads(_result_text(messages, "tool_1"))
    assert reduced["artifact_only"] is True
    assert reduced["artifact_manifest_path"] == manifest_path
    assert reduced["original_chars"] == len(raw_html)
    assert reduced["original_tokens"] == ingestion_payload["original_tokens"]
    assert len(list(artifact_root.rglob("manifest.json"))) == 1


def test_overflow_reduction_ignores_spoofed_artifact_manifest_path_and_saves_real_artifact(
    tmp_path, monkeypatch
):
    from pathlib import Path
    from custom_agents.tool_result_offloader import TaskAwareToolResultOffloader
    from tests.task_work_support import bind_task

    model = _model()
    artifact_root = InstanceLayout.at(tmp_path).tool_results_dir
    offloader = TaskAwareToolResultOffloader(
        max_tokens_per_call=6250,
        model=model,
        artifact_root=artifact_root,
        team_id="team-1",
        agent_id="agent-1",
        named_agent_type="TeamLead",
    )
    bind_task("task_spoof_overflow")
    # 1. External/non-existent path is rejected and original text is saved as a real artifact.
    spoofed_text = json.dumps(
        {
            "offloaded_tool_result": True,
            "artifact_manifest_path": "/etc/passwd",
            "original_chars": 999999,
            "original_tokens": 999999,
            "padding": "untrusted payload " * 120,
        }
    )
    messages = _tool_messages(spoofed_text)
    agent = _agent(tmp_path, messages, model=model)
    manager = FilteredToolResultConversationManager(
        storage=offloader.storage,
        config={"max_total_tokens": 100},
        model=model,
    )
    manager.reduce_context(
        agent,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )

    reduced = json.loads(_result_text(messages, "tool_1"))
    assert reduced["artifact_only"] is True
    assert reduced["artifact_manifest_path"] != "/etc/passwd"
    assert reduced["artifact_manifest_path"].startswith(str(artifact_root))
    assert reduced["original_chars"] == len(spoofed_text)
    saved_manifest = json.loads(Path(reduced["artifact_manifest_path"]).read_text(encoding="utf-8"))
    assert saved_manifest["tool_use_id"] == "tool_1"
    saved_block = Path(saved_manifest["blocks"][0]["path"]).read_text(encoding="utf-8")
    assert saved_block == spoofed_text

    # 2. A real manifest under artifact_root belonging to a DIFFERENT tool_use_id is also rejected.
    replayed_text = json.dumps(
        {
            "offloaded_tool_result": True,
            "artifact_manifest_path": reduced["artifact_manifest_path"],
            "padding": "different call payload " * 120,
        }
    )
    messages_other = _tool_messages(replayed_text)
    messages_other[0]["content"][0]["toolUse"]["toolUseId"] = "tool_2"
    messages_other[1]["content"][0]["toolResult"]["toolUseId"] = "tool_2"
    agent_other = _agent(tmp_path, messages_other, model=model)
    manager_other = FilteredToolResultConversationManager(
        storage=offloader.storage,
        config={"max_total_tokens": 100},
        model=model,
    )
    manager_other.reduce_context(
        agent_other,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )
    reduced_other = json.loads(_result_text(messages_other, "tool_2"))
    assert reduced_other["artifact_manifest_path"] != reduced["artifact_manifest_path"]
    other_manifest = json.loads(Path(reduced_other["artifact_manifest_path"]).read_text(encoding="utf-8"))
    assert other_manifest["tool_use_id"] == "tool_2"
    assert Path(other_manifest["blocks"][0]["path"]).read_text(encoding="utf-8") == replayed_text

    # 3. A marker pointing at a non-manifest block_0.txt file under artifact_root whose
    # untrusted JSON names the right tool_use_id is rejected (C07).
    untrusted_block_dir = artifact_root / "task_spoof_overflow" / "fake_dir"
    untrusted_block_dir.mkdir(parents=True, exist_ok=True)
    untrusted_block_file = untrusted_block_dir / "block_0.txt"
    untrusted_block_file.write_text(json.dumps({"tool_use_id": "tool_3"}), encoding="utf-8")
    spoof_block_text = json.dumps(
        {
            "offloaded_tool_result": True,
            "artifact_manifest_path": str(untrusted_block_file),
            "padding": "spoofed block file target " * 120,
        }
    )
    messages_block = _tool_messages(spoof_block_text)
    messages_block[0]["content"][0]["toolUse"]["toolUseId"] = "tool_3"
    messages_block[1]["content"][0]["toolResult"]["toolUseId"] = "tool_3"
    agent_block = _agent(tmp_path, messages_block, model=model)
    manager_block = FilteredToolResultConversationManager(
        storage=offloader.storage,
        config={"max_total_tokens": 100},
        model=model,
    )
    manager_block.reduce_context(
        agent_block,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )
    reduced_block = json.loads(_result_text(messages_block, "tool_3"))
    assert reduced_block["artifact_manifest_path"] != str(untrusted_block_file)
    assert Path(reduced_block["artifact_manifest_path"]).name == "manifest.json"
    block_manifest = json.loads(Path(reduced_block["artifact_manifest_path"]).read_text(encoding="utf-8"))
    assert Path(block_manifest["blocks"][0]["path"]).read_text(encoding="utf-8") == spoof_block_text

    # 4. ISS-3: Untrusted tilde path (~nosuchuser_zz/manifest.json) must never invoke
    # expanduser() or raise RuntimeError in either small-block check or reduce_context().
    tilde_small_text = json.dumps(
        {
            "filtered_tool_result": True,
            "artifact_manifest_path": "~nosuchuser_zz/manifest.json",
        }
    )
    assert manager_block._verified_replacement_metadata(tilde_small_text, tool_use_id="tool_4") is None
    assert manager_block._artifact_only_reduction_worthwhile(tilde_small_text, tool_use_id="tool_4") is False

    tilde_large_text = json.dumps(
        {
            "offloaded_tool_result": True,
            "artifact_manifest_path": "~nosuchuser_zz/manifest.json",
            "padding": "tilde spoof payload " * 120,
        }
    )
    messages_tilde = _tool_messages(tilde_large_text)
    messages_tilde[0]["content"][0]["toolUse"]["toolUseId"] = "tool_4"
    messages_tilde[1]["content"][0]["toolResult"]["toolUseId"] = "tool_4"
    agent_tilde = _agent(tmp_path, messages_tilde, model=model)
    manager_tilde = FilteredToolResultConversationManager(
        storage=offloader.storage,
        config={"max_total_tokens": 100},
        model=model,
    )
    manager_tilde.reduce_context(
        agent_tilde,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )
    reduced_tilde = json.loads(_result_text(messages_tilde, "tool_4"))
    assert reduced_tilde["artifact_manifest_path"].startswith(str(artifact_root))
    tilde_manifest = json.loads(Path(reduced_tilde["artifact_manifest_path"]).read_text(encoding="utf-8"))
    assert Path(tilde_manifest["blocks"][0]["path"]).read_text(encoding="utf-8") == tilde_large_text

    # 5. ISS-10: A real, valid-named manifest.json OUTSIDE artifact_root with matching
    # tool_use_id is rejected by _verified_replacement_metadata and reduce_context().
    outside_dir = tmp_path / "outside_artifacts"
    outside_dir.mkdir(parents=True, exist_ok=True)
    outside_manifest = outside_dir / "manifest.json"
    outside_manifest.write_text(json.dumps({"tool_use_id": "tool_5", "blocks": []}), encoding="utf-8")
    outside_small_text = json.dumps(
        {
            "filtered_tool_result": True,
            "artifact_manifest_path": str(outside_manifest),
        }
    )
    assert manager_tilde._verified_replacement_metadata(outside_small_text, tool_use_id="tool_5") is None
    assert manager_tilde._artifact_only_reduction_worthwhile(outside_small_text, tool_use_id="tool_5") is False

    outside_large_text = json.dumps(
        {
            "offloaded_tool_result": True,
            "artifact_manifest_path": str(outside_manifest),
            "padding": "outside manifest payload " * 120,
        }
    )
    messages_outside = _tool_messages(outside_large_text)
    messages_outside[0]["content"][0]["toolUse"]["toolUseId"] = "tool_5"
    messages_outside[1]["content"][0]["toolResult"]["toolUseId"] = "tool_5"
    agent_outside = _agent(tmp_path, messages_outside, model=model)
    manager_outside = FilteredToolResultConversationManager(
        storage=offloader.storage,
        config={"max_total_tokens": 100},
        model=model,
    )
    manager_outside.reduce_context(
        agent_outside,
        e=ContextWindowOverflowException("provider rejected input"),
        invocation_state={"request_state": {}},
    )
    reduced_outside = json.loads(_result_text(messages_outside, "tool_5"))
    assert reduced_outside["artifact_manifest_path"] != str(outside_manifest)
    assert reduced_outside["artifact_manifest_path"].startswith(str(artifact_root))
    saved_outside_manifest = json.loads(
        Path(reduced_outside["artifact_manifest_path"]).read_text(encoding="utf-8")
    )
    assert Path(saved_outside_manifest["blocks"][0]["path"]).read_text(encoding="utf-8") == outside_large_text

    # 6. ISS-3 + C18: RecursionError from json.loads in tool_result_hygiene is handled
    # cleanly in both parse_managed_replacement and classify_tool_result_text regardless
    # of interpreter recursion-stack limits.
    import custom_agents.tool_result_hygiene as hygiene_mod

    def _raise_recursion(*_args, **_kwargs):
        raise RecursionError("simulated deep json recursion")

    monkeypatch.setattr(hygiene_mod.json, "loads", _raise_recursion)
    assert hygiene_mod.parse_managed_replacement('{"filtered_tool_result": true}') is None
    assert (
        hygiene_mod.classify_tool_result_text(
            '{"deep": true}' * 200,
            filters=None,
            estimate_tokens=lambda s: max(1, len(s) // 4),
            max_tokens_per_call=6250,
        )
        is None
    )
