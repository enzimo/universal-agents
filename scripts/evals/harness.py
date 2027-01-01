"""Real-agent turn harness, stream-level metering, scripted model, and live config isolation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
import functools
import json
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import urlparse

from dotenv import dotenv_values
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookProvider, HookRegistry
from strands.models.model import Model

from access_catalog.tool_use_unwrap import resolve_tool_use
from custom_agents.structured_llm_messages import (
    ModelAgentTurnDecision,
    ModelTaskResponseAction,
    ModelTaskResponsePayload,
    ModelWorkerTaskResponseAction,
    ModelWorkerTurnDecision,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.code_sandbox import code_sandbox_status
from runtime_settings.code_sandbox_contract import CODE_SANDBOX_OFF
from scripts.evals.schema import (
    OUTCOME_BUDGET_EXCEEDED,
    OUTCOME_ERROR,
    OUTCOME_FAILED,
    OUTCOME_PASSED,
    SettingsSnapshot,
    format_exception_failure_reason,
)
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.tool_presentation_names import CALL_TOOL_NAME

_WATCH_BEFORE_TOOL_ORDER = -1000.0
_STRUCTURED_OUTPUT_TOOL_NAMES = frozenset(
    {
        ModelWorkerTurnDecision.__name__,
        ModelAgentTurnDecision.__name__,
        "turn_decision",
    }
)
_ISOLATED_CLEAR_ENV_VARS: tuple[str, ...] = (
    "NATS_URL",
    "NATS_SERVERS",
    "STORAGE_BACKEND",
    "STORAGE_SQLITE_PATH",
    "STORAGE_POSTGRES_DSN",
    "SECURE_TOOL_BROKER_INTERNAL_BASE_URL",
    "SECURE_TOOL_BROKER_TOKEN",
    "ACTIVITY_COLLECTOR_BASE_URL",
    "OTEL_EXPORTER_OTLP_ENDPOINT",
    "TEAM_TELEMETRY_ENDPOINT",
)


class EvalBudgetExceededError(RuntimeError):
    """Raised before a model call when the configured model-call limit is reached."""


@dataclass
class CallBudget:
    """Hard model-call budget enforced at the model stream boundary."""

    max_model_calls: int | None = None
    model_calls: int = 0
    exceeded: bool = False

    def consume_one(self) -> None:
        if self.max_model_calls is not None and self.model_calls >= self.max_model_calls:
            self.exceeded = True
            raise EvalBudgetExceededError(
                f"Evaluation model-call limit reached ({self.max_model_calls})."
            )
        self.model_calls += 1


def normalize_usage_counts(
    usage: Mapping[str, Any],
    *,
    is_anthropic: bool = False,
) -> tuple[int, int, int]:
    """Normalize provider usage into ``(input_tokens, cached_tokens, output_tokens)``.

    ``input_tokens`` always includes cached reads and cache writes so Anthropic
    (exclusive ``inputTokens``) and OpenAI/LiteLLM (inclusive ``inputTokens``)
    report on the exact same basis.
    """

    raw_input = max(0, int(usage.get("inputTokens") or 0))
    output = max(0, int(usage.get("outputTokens") or 0))
    cache_read = max(0, int(usage.get("cacheReadInputTokens") or 0))
    cache_write = max(0, int(usage.get("cacheWriteInputTokens") or 0))
    raw_total = max(0, int(usage.get("totalTokens") or 0))

    if is_anthropic:
        total_input = raw_input + cache_read + cache_write
    elif (cache_read or cache_write) and raw_total >= raw_input + output + cache_read + cache_write:
        total_input = max(raw_total - output, cache_read)
    else:
        total_input = max(raw_input, cache_read)
    return total_input, min(cache_read, total_input), output


@dataclass
class UsageAccumulator:
    """Cumulative normalized token totals across every model call in one attempt."""

    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    last_error: BaseException | None = None

    def add_usage(self, usage: Mapping[str, Any], *, is_anthropic: bool = False) -> None:
        inp, cached, out = normalize_usage_counts(usage, is_anthropic=is_anthropic)
        self.input_tokens += inp
        self.cached_tokens += cached
        self.output_tokens += out


def _is_anthropic_model(model: Any) -> bool:
    return "anthropic" in type(model).__name__.lower()


def meter_model_stream(
    model: Any,
    *,
    budget: CallBudget,
    usage: UsageAccumulator,
    is_anthropic: bool | None = None,
) -> Any:
    """Wrap ``model.stream`` in place to enforce ``budget`` and accumulate normalized usage.

    Wrapping the instance keeps ``isinstance`` checks intact and survives
    ``clone_model_with_cache_config`` shallow copies used by compaction.
    """

    original_stream = model.stream
    anthropic_style = _is_anthropic_model(model) if is_anthropic is None else is_anthropic

    @functools.wraps(original_stream)
    async def metered_stream(*args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        budget.consume_one()
        try:
            async for event in original_stream(*args, **kwargs):
                if isinstance(event, Mapping):
                    metadata = event.get("metadata")
                    if isinstance(metadata, Mapping) and isinstance(metadata.get("usage"), Mapping):
                        usage.add_usage(metadata["usage"], is_anthropic=anthropic_style)
                yield event
        except Exception as exc:
            usage.last_error = exc
            raise

    model.stream = metered_stream
    return model


@dataclass(frozen=True)
class RecordedToolCall:
    """One executed tool call after unwrapping ``call_tool``."""

    tool_name: str
    inputs: dict[str, Any]
    canonical_input: str
    ok: bool
    via_call_tool: bool


def _tool_result_ok(result: Mapping[str, Any]) -> bool:
    if result.get("status") != "success":
        return False
    for block in result.get("content") or ():
        text = block.get("text") if isinstance(block, Mapping) else None
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except ValueError:
            continue
        if isinstance(parsed, Mapping) and (
            parsed.get("error") or parsed.get("status") in {"error", "refused"}
        ):
            return False
    return True


class EvalToolMetricsHook(HookProvider):
    """Records tool calls (unwrapping ``call_tool``) and repeated identical calls."""

    def __init__(self) -> None:
        self.calls: list[RecordedToolCall] = []
        self._via_call_tool: set[str] = set()
        self._seen_keys: set[tuple[str, str]] = set()
        self.repeated_identical_calls: int = 0

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        registry.add_callback(BeforeToolCallEvent, self._before_tool, order=_WATCH_BEFORE_TOOL_ORDER)
        registry.add_callback(AfterToolCallEvent, self._after_tool)

    def _before_tool(self, event: BeforeToolCallEvent) -> None:
        if event.tool_use.get("name") == CALL_TOOL_NAME:
            self._via_call_tool.add(str(event.tool_use.get("toolUseId") or ""))

    def _after_tool(self, event: AfterToolCallEvent) -> None:
        tool_use = event.tool_use
        call_id = str(tool_use.get("toolUseId") or "")
        via_call_tool = call_id in self._via_call_tool
        self._via_call_tool.discard(call_id)

        resolved = resolve_tool_use(tool_use)
        name = resolved.name or str(tool_use.get("name") or "")
        if not name or name in _STRUCTURED_OUTPUT_TOOL_NAMES:
            return
        inputs = dict(resolved.inputs) if isinstance(resolved.inputs, Mapping) else {}
        canonical = json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str)
        key = (name, canonical)
        if key in self._seen_keys:
            self.repeated_identical_calls += 1
        else:
            self._seen_keys.add(key)
        self.calls.append(
            RecordedToolCall(
                tool_name=name,
                inputs=inputs,
                canonical_input=canonical,
                ok=_tool_result_ok(event.result or {}),
                via_call_tool=via_call_tool,
            )
        )


@dataclass(frozen=True)
class ScriptedToolCall:
    name: str
    inputs: dict[str, Any] = field(default_factory=dict)
    tool_use_id: str | None = None


@dataclass(frozen=True)
class ScriptedReply:
    """One model response in replay mode: either tool calls or a final answer."""

    tool_calls: tuple[ScriptedToolCall, ...] = ()
    answer: str | None = None
    summary: str = "Completed evaluation turn."
    usage: dict[str, int] = field(
        default_factory=lambda: {"inputTokens": 400, "outputTokens": 60, "totalTokens": 460}
    )
    error: BaseException | None = None


@dataclass(frozen=True)
class ScriptedStepContext:
    step_index: int
    messages: list[dict[str, Any]]
    system_prompt: str
    tool_names: list[str]


StepSpec = ScriptedReply | Callable[[ScriptedStepContext], ScriptedReply]


def extract_tool_results(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return every ``toolResult`` block present in Strands ``messages`` in order."""

    results: list[dict[str, Any]] = []
    for msg in messages:
        for block in msg.get("content") or ():
            if isinstance(block, Mapping) and isinstance(block.get("toolResult"), Mapping):
                results.append(dict(block["toolResult"]))
    return results


def tool_result_text(tool_result: Mapping[str, Any]) -> str:
    """Join text blocks from one Strands ``toolResult`` dictionary."""

    parts: list[str] = []
    for block in tool_result.get("content") or ():
        if isinstance(block, Mapping) and isinstance(block.get("text"), str):
            parts.append(block["text"])
    return "\n".join(parts)


class ScriptedEvalModel(Model):
    """Offline Strands Model replaying message-dependent tool calls and structured answers."""

    def __init__(
        self,
        steps: Sequence[StepSpec],
        *,
        model_id: str = "scripted-eval",
        is_anthropic_usage: bool = False,
    ) -> None:
        self._steps = list(steps)
        self._index = 0
        self.config: dict[str, Any] = {"model_id": model_id}
        self.is_anthropic_usage = is_anthropic_usage
        self.captured_system_prompts: list[str] = []
        self.captured_tool_names: list[list[str]] = []
        self.captured_messages: list[list[dict[str, Any]]] = []

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover - stream path used
        raise RuntimeError("ScriptedEvalModel expects turn execution via stream().")
        yield

    async def stream(
        self,
        messages: Any = None,
        tool_specs: Any = None,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> AsyncGenerator[dict[str, Any], None]:
        del kwargs
        msg_list = list(messages or [])
        names = [
            str(spec.get("name") or "")
            for spec in (tool_specs or [])
            if isinstance(spec, Mapping) and spec.get("name")
        ]
        prompt_text = system_prompt or ""
        self.captured_system_prompts.append(prompt_text)
        self.captured_tool_names.append(names)
        self.captured_messages.append(msg_list)

        step_idx = self._index
        self._index += 1
        if step_idx >= len(self._steps):
            raise RuntimeError(f"ScriptedEvalModel exhausted after {step_idx} calls.")
        spec = self._steps[step_idx]
        reply = (
            spec(ScriptedStepContext(step_idx, msg_list, prompt_text, names))
            if callable(spec)
            else spec
        )
        if reply.error is not None:
            raise reply.error

        for event in self._build_reply_events(step_idx, reply, names):
            yield event

    def _build_reply_events(
        self,
        step_idx: int,
        reply: ScriptedReply,
        tool_names: Sequence[str],
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [{"messageStart": {"role": "assistant"}}]
        if reply.tool_calls:
            for block_idx, call in enumerate(reply.tool_calls):
                call_id = call.tool_use_id or f"eval_tu_{step_idx}_{block_idx}"
                events.extend(self._tool_use_events(block_idx, call_id, call.name, json.dumps(call.inputs)))
            stop_reason = "tool_use"
        else:
            decision_tool = next((n for n in tool_names if n in _STRUCTURED_OUTPUT_TOOL_NAMES), None)
            payload_json = self._build_decision_json(decision_tool, reply)
            if decision_tool is not None:
                events.extend(self._tool_use_events(0, f"eval_dec_{step_idx}", decision_tool, payload_json))
                stop_reason = "tool_use"
            else:
                events.extend(
                    [
                        {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
                        {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": payload_json}}},
                        {"contentBlockStop": {"contentBlockIndex": 0}},
                    ]
                )
                stop_reason = "end_turn"
        events.append({"messageStop": {"stopReason": stop_reason}})
        events.append({"metadata": {"usage": dict(reply.usage), "metrics": {"latencyMs": 1}}})
        return events

    @staticmethod
    def _tool_use_events(block_idx: int, tool_use_id: str, name: str, input_json: str) -> list[dict[str, Any]]:
        return [
            {
                "contentBlockStart": {
                    "contentBlockIndex": block_idx,
                    "start": {"toolUse": {"toolUseId": tool_use_id, "name": name}},
                }
            },
            {
                "contentBlockDelta": {
                    "contentBlockIndex": block_idx,
                    "delta": {"toolUse": {"input": input_json}},
                }
            },
            {"contentBlockStop": {"contentBlockIndex": block_idx}},
        ]

    @staticmethod
    def _build_decision_json(decision_tool: str | None, reply: ScriptedReply) -> str:
        payload = ModelTaskResponsePayload(answer=reply.answer or "")
        if decision_tool == ModelAgentTurnDecision.__name__:
            decision: Any = ModelAgentTurnDecision(
                selected_message_type="AgentTurnDecision",
                actions=[ModelTaskResponseAction(task=payload)],
                summary_for_history=reply.summary,
            )
        else:
            decision = ModelWorkerTurnDecision(
                selected_message_type="AgentTurnDecision",
                actions=[ModelWorkerTaskResponseAction(task=payload)],
                summary_for_history=reply.summary,
            )
        return decision.model_dump_json()


@dataclass(frozen=True)
class LiveModelSpec:
    """Allowlisted model settings copied from a live ``--config`` file (and nothing else)."""

    provider: str
    model_id: str
    litellm_api_base: str | None = None
    litellm_api_mode: str = "chat_completions"
    reasoning_effort: str | None = None
    disable_reasoning: bool = False
    supports_image_input: bool = True
    max_output_tokens: int | None = None
    request_timeout_seconds: float | None = 120.0
    stream_idle_timeout_seconds: float = 90.0
    model_call_timeout_seconds: float = 180.0
    tool_presentation: str = "full_definitions"
    extra_secrets: tuple[str, ...] = ()

    def to_settings_snapshot(
        self,
        *,
        default_agent_type: str = "CodeWritingAgent",
        max_tool_calls: int | None = None,
        max_model_calls: int | None = None,
    ) -> SettingsSnapshot:
        return SettingsSnapshot(
            model_provider=self.provider,
            model_id=self.model_id,
            litellm_api_mode=self.litellm_api_mode or "",
            reasoning_effort=self.reasoning_effort or "",
            disable_reasoning=self.disable_reasoning,
            supports_image_input=self.supports_image_input,
            max_output_tokens=self.max_output_tokens,
            default_agent_type=default_agent_type,
            tool_presentation=self.tool_presentation,
            authorization_enabled=False,
            max_tool_calls=max_tool_calls,
            max_model_calls=max_model_calls,
        )


def _extract_secrets(env_values: Mapping[str, str], api_base: str | None) -> tuple[str, ...]:
    secrets: list[str] = []
    for key, val in env_values.items():
        cleaned = str(val or "").strip()
        if cleaned and any(mark in key.upper() for mark in ("KEY", "TOKEN", "SECRET", "PASS")):
            secrets.append(cleaned)
    if api_base:
        base_clean = api_base.strip()
        if base_clean:
            secrets.append(base_clean)
            host = urlparse(base_clean).hostname
            if host:
                secrets.append(host)
    return tuple(dict.fromkeys(secrets))


def _require_existing_file(raw_path: str | Path, flag_name: str) -> Path:
    text = str(raw_path or "").strip()
    if not text:
        raise ValueError(f"Live mode requires a non-empty {flag_name} path.")
    resolved = Path(text).expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"{flag_name} file not found: {resolved}")
    return resolved


def load_live_model_spec(
    config_path: str | Path,
    *,
    env_file: str | Path | None = None,
) -> tuple[LiveModelSpec, dict[str, str]]:
    """Load ONLY allowlisted model fields from ``config_path`` and optional ``env_file``."""

    resolved_cfg = _require_existing_file(config_path, "--config")
    env_values: dict[str, str] = {}
    if env_file is not None:
        resolved_env = _require_existing_file(env_file, "--env-file")
        env_values = {k: str(v or "") for k, v in dotenv_values(resolved_env).items()}

    from config_loader import load_runtime_config_file

    cfg = load_runtime_config_file(resolved_cfg)
    llm = cfg.llm
    agent_cfg = getattr(cfg, "agent", None)
    presentation = str(getattr(agent_cfg, "tool_presentation", None) or "full_definitions")
    api_base = str(getattr(llm, "litellm_api_base", None) or "").strip() or None
    supports_img = getattr(llm, "supports_image_input", None)
    spec = LiveModelSpec(
        provider=str(llm.provider),
        model_id=str(llm.model_id),
        litellm_api_base=api_base,
        litellm_api_mode=str(getattr(llm, "litellm_api_mode", None) or "chat_completions"),
        reasoning_effort=getattr(llm, "reasoning_effort", None),
        disable_reasoning=bool(getattr(llm, "disable_reasoning", False)),
        supports_image_input=True if supports_img is None else bool(supports_img),
        max_output_tokens=getattr(llm, "max_output_tokens", None),
        request_timeout_seconds=getattr(llm, "request_timeout_seconds", None) or 120.0,
        stream_idle_timeout_seconds=float(getattr(llm, "stream_idle_timeout_seconds", None) or 90.0),
        model_call_timeout_seconds=float(getattr(llm, "model_call_timeout_seconds", None) or 180.0),
        tool_presentation=presentation,
        extra_secrets=_extract_secrets(env_values, api_base),
    )
    return spec, env_values


def require_code_sandbox(env: Mapping[str, str] | None = None) -> None:
    """Refuse live evaluation runs when the host code sandbox is off or unavailable."""

    status = code_sandbox_status(env)
    if status.mode == CODE_SANDBOX_OFF or not status.available:
        raise RuntimeError(
            f"Live evaluations require an active code sandbox (mode={status.mode}, "
            f"available={status.available}): {status.detail}"
        )


def build_live_model(spec: LiveModelSpec, env_values: Mapping[str, str]) -> Any:
    """Build a Strands provider model using an isolated ``ModelKeys`` lookup and zero retries."""

    from custom_agents.model_keys import ModelKeys
    from custom_agents.strands_model_factory import (
        StrandsModelFactoryConfig,
        build_strands_model,
    )

    lookup = env_values.get if env_values else os.environ.get
    model = build_strands_model(
        StrandsModelFactoryConfig(
            provider=spec.provider,
            model_id=spec.model_id,
            litellm_api_base=spec.litellm_api_base,
            litellm_api_mode=spec.litellm_api_mode,
            reasoning_effort=spec.reasoning_effort,
            disable_reasoning=spec.disable_reasoning,
            max_output_tokens=spec.max_output_tokens,
            request_timeout_seconds=spec.request_timeout_seconds,
            stream_idle_timeout_seconds=spec.stream_idle_timeout_seconds,
            model_call_timeout_seconds=spec.model_call_timeout_seconds,
            model_keys=ModelKeys(None, env_lookup=lookup),
        )
    )
    # Disable provider SDK HTTP retries so one metered call is one request where supported.
    client_args = getattr(model, "client_args", None)
    if isinstance(client_args, dict):
        client_args["max_retries"] = 0
    client = getattr(model, "client", None)
    if client is not None and hasattr(client, "max_retries"):
        client.max_retries = 0
    return model


@contextmanager
def isolated_eval_environment(layout: InstanceLayout) -> Iterator[None]:
    """Point instance/workspace env vars at ``layout`` and clear host broker/NATS/storage vars."""

    saved = dict(os.environ)
    try:
        for key in _ISOLATED_CLEAR_ENV_VARS:
            os.environ.pop(key, None)
        os.environ["TEAM_INSTANCE_ROOT"] = str(layout.root)
        os.environ["AGENT_WORKSPACE_DIR"] = str(layout.workspaces_dir)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


@dataclass
class TurnExecutionOutcome:
    """Raw outcome and collected metrics from running one real agent turn."""

    outcome: str
    answer_text: str
    failure_reasons: list[str]
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    model_calls: int
    tool_calls: list[RecordedToolCall]
    repeated_identical_calls: int
    seconds: float
    sent_messages: list[Any]
    agent: Any | None = None


def _build_outcome(
    outcome: str,
    answer_text: str,
    failure_reasons: list[str],
    usage: UsageAccumulator,
    model_calls: int,
    hook: EvalToolMetricsHook,
    seconds: float,
    sent_messages: list[Any],
    agent: Any | None,
) -> TurnExecutionOutcome:
    return TurnExecutionOutcome(
        outcome=outcome,
        answer_text=answer_text,
        failure_reasons=failure_reasons,
        input_tokens=usage.input_tokens,
        cached_tokens=usage.cached_tokens,
        output_tokens=usage.output_tokens,
        model_calls=model_calls,
        tool_calls=list(hook.calls),
        repeated_identical_calls=hook.repeated_identical_calls,
        seconds=seconds,
        sent_messages=sent_messages,
        agent=agent,
    )


def _text_from_item(item: Any) -> str:
    if item is None:
        return ""
    if isinstance(item, str):
        return item.strip()
    answer = getattr(item, "answer", None)
    if isinstance(answer, str) and answer.strip():
        return answer
    if answer is not None:
        nested = getattr(answer, "answer", None) or getattr(answer, "text", None)
        if isinstance(nested, str) and nested.strip():
            return nested
    for attr in ("result", "text", "summary", "error_message"):
        val = getattr(item, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_answer_text(response_content: Any, sent_messages: Sequence[Any]) -> str:
    for item in (response_content, *reversed(sent_messages)):
        found = _text_from_item(item)
        if found:
            return found
    return ""


def _build_eval_agent_config(
    *,
    base_config: Mapping[str, Any],
    layout: InstanceLayout,
    agent_type: str,
    model: Any,
    tool_presentation: str,
    max_tool_calls: int | None,
    supports_image_input: bool,
) -> dict[str, Any]:
    db_path = layout.root / "eval_tasks.db"
    config = dict(base_config)
    config.update(
        {
            "team_id": "team_eval",
            "named_agent_type": agent_type,
            "is_team_lead": agent_type == "TeamArchitect",
            "authorization_config": {"enabled": False},
            "task_history_db_path": str(db_path),
            "storage_sqlite_path": str(db_path),
            "instance_root": str(layout.root),
            "workspace_dir": str(layout.workspaces_dir),
            "activity_collector_base_url": None,
            "tool_presentation": tool_presentation,
            "supports_image_input": supports_image_input,
            "model_provider": "openai",
            "model_id": str(getattr(model, "config", {}).get("model_id", "eval-model")),
        }
    )
    if max_tool_calls is not None:
        config["max_tool_calls_per_turn"] = max_tool_calls
    return config


async def _run_turn_async(
    *,
    layout: InstanceLayout,
    agent_type: str,
    model: Any,
    budget: CallBudget,
    prompt: str,
    task_id: str,
    tool_presentation: str,
    max_tool_calls: int | None,
    supports_image_input: bool,
    seed_agent: Callable[[Any, InstanceLayout, str], None] | None,
    attachments: Sequence[Any],
    is_anthropic_usage: bool | None,
) -> TurnExecutionOutcome:
    from custom_agents.strands_team import AGENT_TYPE_MAP, create_strands_agent
    from custom_tools.runtime_context import set_agent_ref, task_work

    usage = UsageAccumulator()
    calls_before = budget.model_calls
    meter_model_stream(model, budget=budget, usage=usage, is_anthropic=is_anthropic_usage)

    config = _build_eval_agent_config(
        base_config=AGENT_TYPE_MAP[agent_type],
        layout=layout,
        agent_type=agent_type,
        model=model,
        tool_presentation=tool_presentation,
        max_tool_calls=max_tool_calls,
        supports_image_input=supports_image_input,
    )

    sent_messages: list[Any] = []

    async def _capture_send(*args: Any, **kwargs: Any) -> None:
        sent_messages.append(kwargs.get("content") if "content" in kwargs else (args[0] if args else None))

    hook = EvalToolMetricsHook()
    started = time.perf_counter()
    agent: Any | None = None
    try:
        with patch("custom_agents.strands_agent.UniversalAgent.configure_model", return_value=model):
            agent = create_strands_agent(config)
        agent.team_comms = SimpleNamespace(send_message=_capture_send)
        agent.strands_runtime.strands_agent.hooks.add_hook(hook)

        task = Task(
            task_id=task_id,
            task_type=MessageMetaType.REQUEST,
            problem_statement=prompt,
            attachments=list(attachments),
        )
        header = MessageHeader(from_agent_id="eval_harness", response_routing_key="eval_reply")
        meta = MessageMeta(conversation_id=f"conv-{task_id}", msg_correlation_id=f"corr-{task_id}")
        agent.task_manager.add_task(task, header, meta, owner_person_id=None)
        agent.task_manager.update_main_task_state(
            task_id,
            ProgressState.IN_PROGRESS,
            datetime.now(timezone.utc).isoformat(),
        )
        if seed_agent is not None:
            seed_agent(agent, layout, task_id)

        set_agent_ref(agent)
        try:
            with task_work(task_id) as work:
                work.strands = agent.strands_runtime.strands_parts
                response = await agent.process_llm_interaction(task, header, meta)
        finally:
            set_agent_ref(None)

        elapsed = time.perf_counter() - started
        if budget.exceeded:
            return _build_outcome(
                OUTCOME_BUDGET_EXCEEDED, "", ["model_call_budget_exceeded"],
                usage, budget.model_calls - calls_before, hook, elapsed, sent_messages, agent,
            )
        if usage.last_error is not None:
            return _build_outcome(
                OUTCOME_ERROR, "", [format_exception_failure_reason(usage.last_error, label="model_error")],
                usage, budget.model_calls - calls_before, hook, elapsed, sent_messages, agent,
            )
        answer_text = _extract_answer_text(response, sent_messages)
        return _build_outcome(
            OUTCOME_PASSED if answer_text else OUTCOME_FAILED,
            answer_text,
            [] if answer_text else ["empty_answer"],
            usage, budget.model_calls - calls_before, hook, elapsed, sent_messages, agent,
        )
    except Exception as exc:  # noqa: BLE001 - harness records exception class only (C11)
        elapsed = time.perf_counter() - started
        if budget.exceeded or isinstance(exc, EvalBudgetExceededError):
            return _build_outcome(
                OUTCOME_BUDGET_EXCEEDED, "", ["model_call_budget_exceeded"],
                usage, budget.model_calls - calls_before, hook, elapsed, sent_messages, agent,
            )
        root_exc = usage.last_error or exc
        return _build_outcome(
            OUTCOME_ERROR, "", [format_exception_failure_reason(root_exc, label="model_error")],
            usage, budget.model_calls - calls_before, hook, elapsed, sent_messages, agent,
        )


def run_agent_turn(
    *,
    layout: InstanceLayout,
    agent_type: str,
    model: Any,
    budget: CallBudget,
    prompt: str,
    task_id: str = "eval-task-1",
    tool_presentation: str = "full_definitions",
    max_tool_calls: int | None = None,
    supports_image_input: bool = True,
    seed_agent: Callable[[Any, InstanceLayout, str], None] | None = None,
    attachments: Sequence[Any] = (),
    is_anthropic_usage: bool | None = None,
) -> TurnExecutionOutcome:
    """Run one real UA turn inside ``isolated_eval_environment``."""

    layout.ensure_directories()
    with isolated_eval_environment(layout):
        return asyncio.run(
            _run_turn_async(
                layout=layout,
                agent_type=agent_type,
                model=model,
                budget=budget,
                prompt=prompt,
                task_id=task_id,
                tool_presentation=tool_presentation,
                max_tool_calls=max_tool_calls,
                supports_image_input=supports_image_input,
                seed_agent=seed_agent,
                attachments=attachments,
                is_anthropic_usage=is_anthropic_usage,
            )
        )
