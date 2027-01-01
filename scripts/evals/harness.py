"""Real-agent turn harness, attempt-wide model metering, scripted model, and live isolation."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
import copy
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import inspect
import json
import os
from pathlib import Path
import re
import tempfile
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import urlparse

from dotenv import dotenv_values
from strands.hooks import AfterToolCallEvent, BeforeToolCallEvent, HookProvider, HookRegistry
from strands.models.model import Model
from strands.plugins import Plugin

from access_catalog.tool_use_unwrap import resolve_tool_use
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision, CompatibleWorkerTurnDecision, FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision, ModelWorkerTurnDecision,
)
from custom_agents.token_estimation import estimate_tokens
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.endpoints import EndpointKind
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.code_sandbox import NETWORK_LANDLOCK_ABI, code_sandbox_status, socket_block_available
from custom_tools.tool_script_context import in_tool_script
from default_values import LLM_DEFAULTS
from env_secrets import get_env_with_file_fallback
from model_providers.endpoints import (
    MODEL_KEY_ENV_VARS, PROVIDER_ENDPOINT_KINDS, openai_compatible_endpoint, well_known_endpoint,
)
from runtime_settings.code_sandbox_contract import CODE_SANDBOX_OFF, ENV_CODE_SANDBOX_MODE
from runtime_settings.tool_presentation_contract import DEFAULT_TOOL_PRESENTATION
from scripts.evals.schema import (
    OUTCOME_BUDGET_EXCEEDED, OUTCOME_ERROR, OUTCOME_FAILED, OUTCOME_PASSED,
    SettingsSnapshot, format_exception_failure_reason,
)
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.model_request_options import (
    OPENAI_CODEX_PROVIDER, XAI_OAUTH_PROVIDER, normalize_litellm_api_mode, normalize_model_provider,
)
from ua_kernel.provider_errors import (
    ModelKeyError, ModelStreamTimeoutError, ProviderConnectivityError, ProviderTimeoutError, iter_exception_chain,
)

HOST_RISK_SUMMARY = (
    "Prefer a throwaway container or virtual machine first. Even with the sandbox active, a command can still: "
    "(1) stop other programs of the same user, by signals below Landlock ABI 6 and by lowering their CPU limit on every kernel; "
    "(2) read and change System V shared memory, message queues, and semaphores of the same user; "
    "(3) lower other programs' resource limits and priority; "
    "(4) change permissions and dates of the user's other files, but not read or change their contents."
)
_EVAL_SANDBOX_DEVICE_PATHS = ("/dev/null", "/dev/zero", "/dev/full", "/dev/random", "/dev/urandom")
_SUPPORTED_LIVE_PROVIDERS = frozenset({"anthropic", "litellm", "openai", "xai"})
_PERSONAL_SIGNIN_PROVIDERS = frozenset({OPENAI_CODEX_PROVIDER, XAI_OAUTH_PROVIDER})
_UNBOUNDED_RETRY_PROVIDERS = frozenset({"bedrock", "gemini"})
_ALLOWED_LLM_CONFIG_KEYS = frozenset(k for k in vars(LLM_DEFAULTS) if not k.startswith("_")) | {"disable_reasoning"}
_SECRET_ENV_KEY_RE = re.compile(
    r"(?:^|_)(?:API_KEY|ACCESS_KEY|SECRET_KEY|PRIVATE_KEY|CLIENT_SECRET|AUTH_TOKEN|ACCESS_TOKEN|REFRESH_TOKEN|PASSWORD|PASSWD|SECRET|TOKEN)$",
    re.IGNORECASE,
)

_STRUCTURED_OUTPUT_TOOL_NAMES = frozenset({
    ModelWorkerTurnDecision.__name__, ModelAgentTurnDecision.__name__,
    CompatibleWorkerTurnDecision.__name__, CompatibleModelAgentTurnDecision.__name__,
    FireworksModelAgentTurnDecision.__name__, "turn_decision",
})
_EVAL_ALLOWED_CALL_TOOLS = _STRUCTURED_OUTPUT_TOOL_NAMES | frozenset({
    "file_read", "file_write", "file_move", "workspace_file_link", "shell", "python_env", "calculator",
    "inspect_user_attachment", "load_local_media_for_model_context", "inspect_tool_result_artifact",
    "inspect_with_subagent", "find_tools", "describe_tools", "use_tools", "call_tool", "run_tool_script",
    "get_recovery_context", "log_task_history_entry", "get_execution_digest", "get_task_history_window",
    "set_execution_plan", "update_execution_plan_status", "update_execution_plan_step", "update_execution_unknown",
    "record_plan_action", "inspect_work_ledger", "record_task_assumption", "list_task_queue", "list_archived_tasks",
    "get_self_status", "get_context_status", "list_context_epochs", "get_context_epoch", "read_memory_facts",
    "knowledge_search", "knowledge_read", "knowledge_history", "knowledge_write", "knowledge_add_note",
    "knowledge_archive", "skills",
})
_PASS_THROUGH_ENV_VARS = frozenset({
    "PATH", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "TEMP", "TMP", "TZ", "LANG", "LANGUAGE",
    "VIRTUAL_ENV", "PYTHONPATH", "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    ENV_CODE_SANDBOX_MODE, "UA_TELEMETRY_BIN", "UA_CEDAR_AUTHORIZER_BINARY",
})
_PROXY_ENV_VARS = frozenset({"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"})
_SANDBOX_COMMAND_ALLOWED_ENV_VARS = frozenset({
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "SKILLS_DIR", "CI", "DEBIAN_FRONTEND",
    "GIT_TERMINAL_PROMPT", "PIP_NO_INPUT", "POETRY_NO_INTERACTION", "TERM", "PAGER",
    "MANPAGER", "GIT_PAGER", "NO_COLOR", "CLICOLOR", "FORCE_COLOR",
})
_ESTIMATE_NORMALIZERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/tmp/ua-eval-[A-Za-z0-9_-]+"), "/eval-instance"),
    (re.compile(r'Display Name:[^\r\n"]+?(?=\r|\n|\\n|\\"|\"|$)'), "Display Name: eval-agent-0000"),
    (re.compile(r"\bagent_id_[0-9a-f]{12}\b"), "agent_id_000000000000"),
    (re.compile(r"\b\d{8}T\d{6}Z_eval_tu_\d+_\d+_[a-z0-9_]+_[0-9a-f]{16}\b"), "20260101T000000Z_eval_tu_0_0_tool_0000000000000000"),
    (re.compile(r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})\b"), "2026-01-01T00:00:00.000000+00:00"),
    (re.compile(r"\b(eval_[a-z0-9_]+)_r\d+\b"), r"\1_r0"),
)
_DIRECT_LITELLM_PROVIDER_ENV_VARS: Mapping[str, str] = {
    "openai": "OPENAI_API_KEY", "anthropic": "ANTHROPIC_API_KEY", "openrouter": "OPENROUTER_API_KEY",
    "xai": "XAI_API_KEY", "fireworks_ai": "FIREWORKS_API_KEY", "groq": "GROQ_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY", "mistral": "MISTRAL_API_KEY", "together_ai": "TOGETHERAI_API_KEY",
    "cohere": "COHERE_API_KEY", "cohere_chat": "COHERE_API_KEY", "perplexity": "PERPLEXITYAI_API_KEY",
    "cerebras": "CEREBRAS_API_KEY", "nvidia_nim": "NVIDIA_NIM_API_KEY",
}
_SHELL_MODEL_KEY_VARS = tuple(dict.fromkeys((*MODEL_KEY_ENV_VARS, *_DIRECT_LITELLM_PROVIDER_ENV_VARS.values())))


class EvalBudgetExceededError(RuntimeError):
    """Raised before a model call when the configured model-call limit is reached."""


class _UploadDirBlobStore:
    """Local UA1_BLOBS-compatible reader serving throwaway uploads by SHA-256."""

    def __init__(self, uploads_dir: Path) -> None:
        self._uploads_dir = uploads_dir

    async def get(self, ref: Any, *, max_bytes: int | None = None) -> bytes:
        from custom_transport.protocol1.blobs import BlobNotFound, BlobTooLarge, sha256_unpadded

        wanted = ref.get("sha256") if isinstance(ref, Mapping) else getattr(ref, "sha256", None)
        if not wanted or not self._uploads_dir.exists():
            raise BlobNotFound(f"blob not found: {wanted}")
        for path in self._uploads_dir.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            data = path.read_bytes()
            if sha256_unpadded(data) == wanted:
                if max_bytes is not None and len(data) > max_bytes:
                    raise BlobTooLarge(f"blob {wanted} exceeds {max_bytes}")
                return data
        raise BlobNotFound(f"blob not found: {wanted}")


@dataclass
class CallBudget:
    """Hard model-call budget enforced on every model built during an attempt."""
    max_model_calls: int | None = None
    model_calls: int = 0
    exceeded: bool = False

    def consume_one(self) -> None:
        if self.max_model_calls is not None and self.model_calls >= self.max_model_calls:
            self.exceeded = True
            raise EvalBudgetExceededError(f"Evaluation model-call limit reached ({self.max_model_calls}).")
        self.model_calls += 1


def normalize_usage_counts(usage: Mapping[str, Any], *, is_anthropic: bool = False) -> tuple[int, int, int]:
    """Normalize provider usage into ``(input_tokens, cached_tokens, output_tokens)``."""
    raw_input, output = max(0, int(usage.get("inputTokens") or 0)), max(0, int(usage.get("outputTokens") or 0))
    cache_read, cache_write = max(0, int(usage.get("cacheReadInputTokens") or 0)), max(0, int(usage.get("cacheWriteInputTokens") or 0))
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
    """Cumulative normalized token totals, failed calls, and media delivery across one attempt."""
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    failed_calls: int = 0
    failed_call_tokens: int = 0
    last_call_failed: bool = False
    last_error: BaseException | None = None
    errors_by_model: dict[int, BaseException] = field(default_factory=dict)
    image_delivered_to_model: bool = False

    def add_usage(self, usage: Mapping[str, Any], *, is_anthropic: bool = False) -> int:
        inp, cached, out = normalize_usage_counts(usage, is_anthropic=is_anthropic)
        self.input_tokens += inp
        self.cached_tokens += cached
        self.output_tokens += out
        return inp + out

    def record_failed_call(self, *, tokens: int = 0) -> None:
        self.failed_calls += 1
        self.failed_call_tokens += max(0, tokens)
        self.last_call_failed = True
        self.last_error = None

    def record_error(self, model_tag: int, exc: BaseException, *, tokens: int = 0) -> None:
        self.record_failed_call(tokens=tokens)
        self.last_error = exc
        self.errors_by_model[model_tag] = exc

    def record_success(self, model_tag: int) -> None:
        self.last_call_failed = False
        self.last_error = None
        self.errors_by_model.pop(model_tag, None)

    def main_model_error(self, agent: Any) -> BaseException | None:
        cur = getattr(getattr(agent, "strands_runtime", None), "strands_model", None)
        for _ in range(8):
            if cur is None:
                return None
            if (tag := getattr(cur, "_eval_model_id", None)) is not None:
                return self.errors_by_model.get(tag)
            cur = getattr(cur, "model", None)
        return None


def _exception_chain_contains(exc: BaseException, target: BaseException | None) -> bool:
    return target is not None and any(cur is target for cur in iter_exception_chain(exc))


def _is_provider_error(exc: BaseException) -> bool:
    return any(isinstance(c, (ProviderTimeoutError, ModelStreamTimeoutError, ProviderConnectivityError, ModelKeyError)) for c in iter_exception_chain(exc))


def _stream_event_has_content(event: Mapping[str, Any]) -> bool:
    if event.get("output") is not None:
        return True
    if isinstance(start := event.get("contentBlockStart"), Mapping) and isinstance(inner := start.get("start"), Mapping) and isinstance(inner.get("toolUse"), Mapping):
        return True
    if isinstance(delta := event.get("contentBlockDelta"), Mapping) and isinstance(inner := delta.get("delta"), Mapping):
        return isinstance(inner.get("toolUse"), Mapping) or (isinstance(text := inner.get("text"), str) and bool(text.strip()))
    return False


def iter_image_blocks(messages: Any) -> Iterator[Mapping[str, Any]]:
    """Yield every direct or tool-result ``image`` block in ``messages``."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        return
    for msg in messages:
        for block in (msg.get("content") or () if isinstance(msg, Mapping) else ()):
            if not isinstance(block, Mapping):
                continue
            nested = block["toolResult"].get("content") or () if isinstance(block.get("toolResult"), Mapping) else ()
            for cand in (block, *nested):
                if isinstance(cand, Mapping) and isinstance(cand.get("image"), Mapping):
                    yield cand["image"]


def find_image_bytes(messages: Sequence[Mapping[str, Any]]) -> bytes | None:
    """Return the first raw image byte payload found in ``messages``."""
    for image in iter_image_blocks(messages):
        if isinstance(src := image.get("source"), Mapping) and isinstance(src.get("bytes"), (bytes, bytearray)):
            return bytes(src["bytes"])
    return None


def _is_anthropic_model(model: Any) -> bool:
    flag = getattr(model, "is_anthropic_usage", None)
    return bool(flag) if isinstance(flag, bool) else "anthropic" in type(model).__name__.lower()


def _structured_output_delegates_to_stream(model_cls: type) -> bool:
    if not callable(method := getattr(model_cls, "structured_output", None)):
        return False
    try:
        return "self.stream(" in inspect.getsource(method)
    except (OSError, TypeError):
        return False


def _meter_model(model: Any, *, budget: CallBudget, usage: UsageAccumulator, is_anthropic: bool | None = None) -> Any:
    """Install attempt-wide metering underneath UA's key-binding and stream-watchdog wrappers."""

    from custom_agents.prompt_caching import clone_model_with_cache_config

    anthropic_style = _is_anthropic_model(model) if is_anthropic is None else is_anthropic
    base_cls = getattr(type(model), "_eval_metered_base", type(model))
    model_tag = id(model)
    model._eval_model_id = model_tag

    async def _run_metered(call: Callable[..., AsyncGenerator[Any, None]], *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
        budget.consume_one()
        call_tokens, has_content = 0, False
        try:
            async for event in call(*args, **kwargs):
                if isinstance(event, Mapping):
                    if _stream_event_has_content(event):
                        has_content = True
                    meta = event.get("metadata")
                    if isinstance(meta, Mapping) and isinstance(meta.get("usage"), Mapping):
                        call_tokens += usage.add_usage(meta["usage"], is_anthropic=anthropic_style)
                yield event
        except Exception as exc:
            usage.record_error(model_tag, exc, tokens=call_tokens)
            raise
        except BaseException:
            usage.record_failed_call(tokens=call_tokens)
            raise
        if not has_content:
            usage.record_failed_call(tokens=call_tokens)
        else:
            usage.record_success(model_tag)

    class _MeteredModel(base_cls):  # type: ignore[valid-type, misc]
        __slots__ = ()
        _eval_metered_base = base_cls

        async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
            if next(iter_image_blocks(args[0] if args else kwargs.get("messages")), None) is not None:
                usage.image_delivered_to_model = True
            async for event in _run_metered(super().stream, *args, **kwargs):
                yield event

    if callable(getattr(base_cls, "structured_output", None)) and not _structured_output_delegates_to_stream(base_cls):

        async def _metered_structured_output(self: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
            async for event in _run_metered(super(_MeteredModel, self).structured_output, *args, **kwargs):
                yield event

        _MeteredModel.structured_output = _metered_structured_output  # type: ignore[attr-defined]

    _MeteredModel.__name__ = _MeteredModel.__qualname__ = f"Metered{base_cls.__name__}"
    model.__class__ = _MeteredModel
    config = getattr(model, "config", None)
    return clone_model_with_cache_config(model, config.get("cache_config") if isinstance(config, Mapping) else None)


@dataclass(frozen=True)
class RecordedToolCall:
    tool_name: str
    inputs: dict[str, Any]
    ok: bool
    from_script: bool = False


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
        if isinstance(parsed, Mapping) and (parsed.get("error") or parsed.get("status") in {"error", "refused"}):
            return False
    return True


class EvalToolIsolationPlugin(Plugin):
    """Refuse host-process network and external tools on call while keeping them visible to the model."""
    name = "eval-tool-isolation"

    def init_agent(self, agent: Any) -> None:
        agent.hooks.add_callback(BeforeToolCallEvent, self._before_tool, order=-150.0)

    def _before_tool(self, event: BeforeToolCallEvent) -> None:
        if getattr(event, "cancel_tool", False):
            return
        name = resolve_tool_use(event.tool_use).name or str((event.tool_use or {}).get("name") or "")
        if name and name not in _EVAL_ALLOWED_CALL_TOOLS:
            event.cancel_tool = json.dumps({"status": "refused", "error": f"Tool {name!r} is disabled during isolated evaluation runs."})


class EvalToolMetricsHook(Plugin, HookProvider):
    """Records tool calls (unwrapping ``call_tool``) and repeated identical calls across rebuilds."""
    name = "eval-tool-metrics"

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[RecordedToolCall] = []
        self._seen_keys: set[tuple[str, str]] = set()
        self.repeated_identical_calls: int = 0

    def init_agent(self, agent: Any) -> None:
        agent.hooks.add_callback(AfterToolCallEvent, self._after_tool)

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        registry.add_callback(AfterToolCallEvent, self._after_tool)

    def _after_tool(self, event: AfterToolCallEvent) -> None:
        resolved = resolve_tool_use(event.tool_use)
        name = resolved.name or str(event.tool_use.get("name") or "")
        if not name or name in _STRUCTURED_OUTPUT_TOOL_NAMES:
            return
        inputs = dict(resolved.inputs) if isinstance(resolved.inputs, Mapping) else {}
        key = (name, json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str))
        if key in self._seen_keys:
            self.repeated_identical_calls += 1
        else:
            self._seen_keys.add(key)
        self.calls.append(RecordedToolCall(name, inputs, _tool_result_ok(event.result or {}), from_script=in_tool_script()))


@dataclass(frozen=True)
class ScriptedToolCall:
    name: str
    inputs: dict[str, Any] = field(default_factory=dict)
    tool_use_id: str | None = None


@dataclass(frozen=True)
class ScriptedReply:
    tool_calls: tuple[ScriptedToolCall, ...] = ()
    answer: str | None = None
    summary: str = "Completed evaluation turn."
    usage: dict[str, int] | None = None
    error: BaseException | None = None


def _normalize_estimate_text(text: str, *, instance_root: str | None = None) -> str:
    normalized = text
    if instance_root:
        for variant in dict.fromkeys((instance_root, str(Path(instance_root).resolve()))):
            normalized = normalized.replace(variant, "/eval-instance")
    for pattern, repl in _ESTIMATE_NORMALIZERS:
        normalized = pattern.sub(repl, normalized)
    return normalized


def _prompt_text_for_estimate(system_prompt: str, system_prompt_content: Any) -> str:
    if not system_prompt_content:
        return system_prompt or ""
    if isinstance(system_prompt_content, str):
        return system_prompt_content
    if isinstance(system_prompt_content, Sequence):
        texts = [b["text"] for b in system_prompt_content if isinstance(b, Mapping) and isinstance(b.get("text"), str)]
        if texts:
            return "\n".join(texts)
    return json.dumps(system_prompt_content, default=str, sort_keys=True)


def _estimate_scripted_usage(
    messages: Sequence[Any], tool_specs: Any, system_prompt: str, system_prompt_content: Any,
    reply_payloads: Sequence[str], *, instance_root: str | None = None,
) -> dict[str, int]:
    parts = [_prompt_text_for_estimate(system_prompt, system_prompt_content)] + [
        json.dumps(x, default=lambda obj: f"<bytes:{len(obj)}>" if isinstance(obj, (bytes, bytearray)) else str(obj), sort_keys=True)
        for x in (tool_specs, list(messages) if messages else None) if x
    ]
    inp = max(1, sum(estimate_tokens(_normalize_estimate_text(p, instance_root=instance_root)) for p in parts if p))
    out = max(1, sum(estimate_tokens(_normalize_estimate_text(t, instance_root=instance_root)) for t in reply_payloads if t))
    return {"inputTokens": inp, "outputTokens": out, "totalTokens": inp + out}


@dataclass(frozen=True)
class ScriptedStepContext:
    step_index: int
    messages: list[dict[str, Any]]
    system_prompt: str
    tool_names: list[str]


StepSpec = ScriptedReply | Callable[[ScriptedStepContext], ScriptedReply]


def extract_tool_results(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        dict(block["toolResult"])
        for msg in messages
        for block in (msg.get("content") or ())
        if isinstance(block, Mapping) and isinstance(block.get("toolResult"), Mapping)
    ]


def tool_result_text(tool_result: Mapping[str, Any]) -> str:
    return "\n".join(
        block["text"] for block in (tool_result.get("content") or ())
        if isinstance(block, Mapping) and isinstance(block.get("text"), str)
    )


class ScriptedEvalModel(Model):
    """Offline Strands Model replaying message-dependent tool calls and structured answers."""

    def __init__(self, steps: Sequence[StepSpec], *, model_id: str = "scripted-eval", is_anthropic_usage: bool = False) -> None:
        self._steps = list(steps)
        self._cursor = [0]
        self.config: dict[str, Any] = {"model_id": model_id}
        self.is_anthropic_usage = is_anthropic_usage
        self.captured_system_prompts: list[str] = []
        self.captured_tool_names: list[list[str]] = []
        self.captured_messages: list[list[dict[str, Any]]] = []

    def update_config(self, **model_config: Any) -> None:
        self.config.update(model_config)

    def get_config(self) -> dict[str, Any]:
        return dict(self.config)

    async def structured_output(self, *args: Any, **kwargs: Any):  # pragma: no cover
        raise RuntimeError("ScriptedEvalModel expects turn execution via stream().")
        yield

    async def stream(
        self, messages: Any = None, tool_specs: Any = None, system_prompt: str | None = None, **kwargs: Any
    ) -> AsyncGenerator[dict[str, Any], None]:
        msg_list = list(messages or [])
        names = [str(s.get("name") or "") for s in (tool_specs or []) if isinstance(s, Mapping) and s.get("name")]
        prompt_text = system_prompt or ""
        self.captured_system_prompts.append(prompt_text)
        self.captured_tool_names.append(names)
        self.captured_messages.append(msg_list)

        step_idx = self._cursor[0]
        self._cursor[0] += 1
        if step_idx >= len(self._steps):
            raise RuntimeError(f"ScriptedEvalModel exhausted after {step_idx} calls.")
        spec = self._steps[step_idx]
        reply = spec(ScriptedStepContext(step_idx, msg_list, prompt_text, names)) if callable(spec) else spec
        if reply.error is not None:
            raise reply.error
        for event in self._build_reply_events(
            step_idx, reply, names, msg_list, tool_specs, prompt_text, kwargs.get("system_prompt_content"),
        ):
            yield event

    def _build_reply_events(
        self, step_idx: int, reply: ScriptedReply, tool_names: Sequence[str],
        messages: Sequence[Any], tool_specs: Any, system_prompt: str, system_prompt_content: Any,
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [{"messageStart": {"role": "assistant"}}]
        payloads: list[str] = []
        if reply.tool_calls:
            offered = set(tool_names)
            for idx, call in enumerate(reply.tool_calls):
                name, inputs = ("call_tool", {"name": call.name, "inputs": call.inputs}) if call.name not in offered and "call_tool" in offered else (call.name, call.inputs)
                encoded = json.dumps(inputs)
                payloads.extend((name, encoded))
                events.extend(self._tool_use_events(idx, call.tool_use_id or f"eval_tu_{step_idx}_{idx}", name, encoded))
            stop_reason = "tool_use"
        elif (decision_tool := next((n for n in tool_names if n in _STRUCTURED_OUTPUT_TOOL_NAMES), None)) is not None:
            payload = json.dumps({
                "selected_message_type": "AgentTurnDecision",
                "actions": [{"action_type": "task_response", "task": {"answer": reply.answer or ""}}],
                "summary_for_history": reply.summary,
            })
            payloads.extend((decision_tool, payload))
            events.extend(self._tool_use_events(0, f"eval_dec_{step_idx}", decision_tool, payload))
            stop_reason = "tool_use"
        else:
            answer_text = reply.answer or ""
            payloads.append(answer_text)
            events.extend([
                {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
                {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": answer_text}}},
                {"contentBlockStop": {"contentBlockIndex": 0}},
            ])
            stop_reason = "end_turn"
        usage = dict(reply.usage) if reply.usage is not None else _estimate_scripted_usage(
            messages, tool_specs, system_prompt, system_prompt_content, payloads, instance_root=getattr(self, "_eval_instance_root", None),
        )
        events.extend([{"messageStop": {"stopReason": stop_reason}}, {"metadata": {"usage": usage, "metrics": {"latencyMs": 1}}}])
        return events

    @staticmethod
    def _tool_use_events(block_idx: int, tool_use_id: str, name: str, input_json: str) -> list[dict[str, Any]]:
        return [
            {"contentBlockStart": {"contentBlockIndex": block_idx, "start": {"toolUse": {"toolUseId": tool_use_id, "name": name}}}},
            {"contentBlockDelta": {"contentBlockIndex": block_idx, "delta": {"toolUse": {"input": input_json}}}},
            {"contentBlockStop": {"contentBlockIndex": block_idx}},
        ]


@dataclass(frozen=True)
class LiveModelSpec:
    """Allowlisted model settings copied from a live ``--config`` file (and nothing else)."""

    provider: str
    model_id: str
    litellm_api_base: str | None = None
    litellm_api_mode: str = "chat_completions"
    reasoning_effort: str | None = None
    reasoning_summary: str | None = None
    disable_reasoning: bool = False
    context_window_tokens: int | None = None
    supports_image_input: bool = True
    max_output_tokens: int | None = None
    request_timeout_seconds: float | None = 120.0
    stream_idle_timeout_seconds: float = 90.0
    model_call_timeout_seconds: float = 180.0
    tool_presentation: str = DEFAULT_TOOL_PRESENTATION
    extra_secrets: tuple[str, ...] = ()

    def llm_config_fields(self) -> dict[str, Any]:
        fields = (
            "model_id", "litellm_api_base", "litellm_api_mode", "reasoning_effort", "reasoning_summary",
            "context_window_tokens", "max_output_tokens", "request_timeout_seconds",
            "stream_idle_timeout_seconds", "model_call_timeout_seconds",
        )
        return {name: getattr(self, name) for name in fields}

    def to_settings_snapshot(
        self, *, default_agent_type: str = "CodeWritingAgent", max_tool_calls: int | None = None, max_model_calls: int | None = None
    ) -> SettingsSnapshot:
        return SettingsSnapshot(
            model_provider=self.provider, model_id=self.model_id, litellm_api_mode=self.litellm_api_mode or "",
            reasoning_effort=self.reasoning_effort or "", disable_reasoning=self.disable_reasoning,
            supports_image_input=self.supports_image_input, max_output_tokens=self.max_output_tokens,
            context_window_tokens=self.context_window_tokens, default_agent_type=default_agent_type,
            tool_presentation=self.tool_presentation, authorization_enabled=False,
            max_tool_calls=max_tool_calls, max_model_calls=max_model_calls,
        )


@contextmanager
def isolated_eval_environment(layout: InstanceLayout | None, *, allow_proxy: bool = False) -> Iterator[None]:
    """Run inside a short pass-through allowlist with isolated HOME/XDG and config_loader."""
    import config_loader

    saved_env, saved_config, saved_paths = dict(os.environ), config_loader._config, list(config_loader.CONFIG_PATHS)
    allowed = _PASS_THROUGH_ENV_VARS | (_PROXY_ENV_VARS if allow_proxy else frozenset())
    clean = {k: v for k, v in saved_env.items() if k in allowed or k.startswith("LC_")}
    with ExitStack() as stack:
        if layout is not None:
            home_dir = layout.root / "eval_home"
            clean.update({"TEAM_INSTANCE_ROOT": str(layout.root), "AGENT_WORKSPACE_DIR": str(layout.workspaces_dir)})
        else:
            home_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="ua-eval-home-")))
        for key, rel in (
            ("HOME", ""), ("XDG_CONFIG_HOME", ".config"), ("XDG_STATE_HOME", ".local/state"),
            ("XDG_CACHE_HOME", ".cache"), ("XDG_DATA_HOME", ".local/share"),
        ):
            target = home_dir / rel if rel else home_dir
            target.mkdir(parents=True, exist_ok=True)
            clean[key] = str(target)
        try:
            os.environ.clear()
            os.environ.update(clean)
            config_loader.CONFIG_PATHS[:] = []
            config_loader.set_config(config_loader.Config({}))
            yield
        finally:
            config_loader.CONFIG_PATHS[:] = saved_paths
            config_loader._config = saved_config
            os.environ.clear()
            os.environ.update(saved_env)


def _direct_litellm_key_vars(model_id: str) -> tuple[str, ...]:
    import litellm

    try:
        custom_provider = litellm.get_llm_provider(model_id)[1]
    except Exception:
        custom_provider = model_id.split("/", 1)[0] if "/" in model_id else ""
    key = str(custom_provider or "").strip().lower()
    candidates = [v for v in (_DIRECT_LITELLM_PROVIDER_ENV_VARS.get(key), f"{key.upper()}_API_KEY" if key else None, "LITELLM_API_KEY") if v]
    return tuple(dict.fromkeys(candidates))


def _resolve_direct_litellm_api_key(model_id: str, env_values: Mapping[str, str]) -> tuple[str, str]:
    key_vars = _direct_litellm_key_vars(model_id)
    for var in key_vars:
        if (resolved := get_env_with_file_fallback(var, env=env_values)) and resolved.strip():
            return var, resolved.strip()
    raise ValueError(
        f"Missing API key for direct litellm model {model_id!r}: set {' or '.join(key_vars)} (or *_FILE) in --env-file or env."
    )


def _extract_secrets(env_values: Mapping[str, str], api_base: str | None) -> tuple[str, ...]:
    secrets = [str(v or "").strip() for k, v in env_values.items() if str(v or "").strip() and _SECRET_ENV_KEY_RE.search(k)]
    file_vars = [k[:-5] for k in env_values if k.endswith("_FILE") and _SECRET_ENV_KEY_RE.search(k[:-5])]
    for var in dict.fromkeys((*_SHELL_MODEL_KEY_VARS, *file_vars)):
        if (resolved := get_env_with_file_fallback(var, env=env_values)) and resolved.strip():
            secrets.append(resolved.strip())
    if api_base and (base_clean := api_base.strip()):
        secrets.append(base_clean)
        if (host := urlparse(base_clean).hostname) and "." in host:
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


def require_live_provider(provider: str) -> str:
    """Validate ``provider`` for live mode (no personal sign-in, no unbounded retries)."""
    normalized = normalize_model_provider(provider)
    if normalized in _PERSONAL_SIGNIN_PROVIDERS:
        raise ValueError(f"Live evaluation refuses provider {provider!r}: providers that use a personal sign-in are not allowed.")
    if normalized in _UNBOUNDED_RETRY_PROVIDERS:
        raise ValueError(f"Live evaluation does not support provider {provider!r}: HTTP retries cannot be disabled on its client.")
    if normalized not in _SUPPORTED_LIVE_PROVIDERS:
        raise ValueError(f"Unsupported live evaluation provider {provider!r}; expected one of: {', '.join(sorted(_SUPPORTED_LIVE_PROVIDERS))}.")
    return normalized


def require_live_retry_control(provider: str) -> None:
    """Refuse live providers whose retries cannot be disabled or that use personal sign-in."""
    require_live_provider(provider)


def load_live_model_spec(config_path: str | Path, *, env_file: str | Path | None = None) -> tuple[LiveModelSpec, dict[str, str]]:
    """Load ONLY allowlisted model fields from ``config_path`` (refusing missing/unknown LLM settings)."""
    import yaml
    from config_loader import load_runtime_config_file
    from ua_kernel.yaml_loading import load_yaml

    resolved_cfg = _require_existing_file(config_path, "--config")
    try:
        raw_doc = load_yaml(resolved_cfg.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in --config {resolved_cfg}: {exc}") from exc
    if not isinstance(raw_doc, Mapping) or not isinstance(raw_llm := raw_doc.get("llm"), Mapping):
        raise ValueError(f"--config {resolved_cfg} must contain a YAML mapping with an 'llm' section.")
    if unknown_llm := sorted(str(k) for k in raw_llm if str(k) not in _ALLOWED_LLM_CONFIG_KEYS):
        raise ValueError(f"Unknown setting(s) under 'llm' in {resolved_cfg}: {', '.join(unknown_llm)}.")
    raw_provider, raw_model_id = str(raw_llm.get("provider") or "").strip(), str(raw_llm.get("model_id") or "").strip()
    if not raw_provider or not raw_model_id:
        raise ValueError(f"--config {resolved_cfg} must set non-empty llm.provider and llm.model_id.")
    provider = require_live_provider(raw_provider)

    if env_file is not None:
        env_values = {k: str(v or "") for k, v in dotenv_values(_require_existing_file(env_file, "--env-file")).items()}
    else:
        wanted = [*_SHELL_MODEL_KEY_VARS, *(_direct_litellm_key_vars(raw_model_id) if provider == "litellm" and not str(raw_llm.get("litellm_api_base") or "").strip() else ())]
        env_values = {v: r.strip() for v in dict.fromkeys(wanted) if (r := get_env_with_file_fallback(v)) and r.strip()}

    with isolated_eval_environment(None, allow_proxy=False):
        try:
            cfg = load_runtime_config_file(resolved_cfg)
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in --config {resolved_cfg}: {exc}") from exc

    llm, agent_cfg = cfg.llm, getattr(cfg, "agent", None)
    api_base = str(getattr(llm, "litellm_api_base", None) or "").strip() or None
    supports_img = getattr(llm, "supports_image_input", None)
    spec = LiveModelSpec(
        provider=provider, model_id=raw_model_id, litellm_api_base=api_base,
        litellm_api_mode=normalize_litellm_api_mode(getattr(llm, "litellm_api_mode", None) or "chat_completions"),
        reasoning_effort=getattr(llm, "reasoning_effort", None),
        reasoning_summary=getattr(llm, "reasoning_summary", None),
        disable_reasoning=bool(getattr(llm, "disable_reasoning", False)),
        context_window_tokens=getattr(llm, "context_window_tokens", None),
        supports_image_input=True if supports_img is None else bool(supports_img),
        max_output_tokens=getattr(llm, "max_output_tokens", None),
        request_timeout_seconds=getattr(llm, "request_timeout_seconds", None) or 120.0,
        stream_idle_timeout_seconds=float(getattr(llm, "stream_idle_timeout_seconds", None) or 90.0),
        model_call_timeout_seconds=float(getattr(llm, "model_call_timeout_seconds", None) or 180.0),
        tool_presentation=str(getattr(agent_cfg, "tool_presentation", None) or DEFAULT_TOOL_PRESENTATION),
        extra_secrets=_extract_secrets(env_values, api_base),
    )
    return spec, env_values


def require_code_sandbox(env: Mapping[str, str] | None = None, *, accept_host_risk: bool = False) -> None:
    """Refuse live runs unless Landlock (ABI >= 4), seccomp socket filter, and ``accept_host_risk`` are active."""
    status = code_sandbox_status(env)
    if status.mode == CODE_SANDBOX_OFF or not status.available or status.landlock_abi < NETWORK_LANDLOCK_ABI:
        raise RuntimeError(f"Live evaluations require an active code sandbox (Landlock ABI >= {NETWORK_LANDLOCK_ABI}, got mode={status.mode}, available={status.available}, abi={status.landlock_abi}): {status.detail}")
    if not socket_block_available():
        raise RuntimeError("Live evaluations require the seccomp socket filter (block_sockets) to block UDP and Unix sockets, but it is unavailable on this host.")
    if not accept_host_risk:
        raise RuntimeError(
            f"Live evaluations require --accept-host-risk on every kernel (detected Landlock ABI {status.landlock_abi}). "
            f"{HOST_RISK_SUMMARY} Pass --accept-host-risk to accept this risk."
        )


def _disable_model_retries(model: Any) -> None:
    # OpenAIResponsesModel.stream() keeps one inline BadRequestError schema fallback when an endpoint rejects reasoning.encrypted_content.
    from strands.models.litellm import LiteLLMModel

    disabled = False
    if isinstance(model, LiteLLMModel):
        params = dict((model.get_config() or {}).get("params") or {})
        params["num_retries"] = 0
        model.update_config(params=params)
        disabled = True
    if isinstance(client_args := getattr(model, "client_args", None), dict):
        client_args["max_retries"] = 0
        disabled = True
    if (client := getattr(model, "client", None)) is not None and hasattr(client, "max_retries"):
        client.max_retries = 0
        disabled = True
    if not disabled:
        raise ValueError(f"Live evaluation cannot disable HTTP retries on {type(model).__name__}.")


def _live_model_keys(env_values: Mapping[str, str]) -> Any:
    from custom_agents.model_keys import ModelKeys

    return ModelKeys(None, env_lookup=lambda name: get_env_with_file_fallback(name, env=env_values))


def _build_raw_live_model(factory_cfg: Any, *, env_values: Mapping[str, str], raw_builder: Callable[[Any], Any]) -> Any:
    provider = require_live_provider(factory_cfg.provider)
    model = raw_builder(replace(factory_cfg, model_keys=_live_model_keys(env_values)))
    if provider == "litellm" and not factory_cfg.litellm_api_base:
        _, direct_key = _resolve_direct_litellm_api_key(factory_cfg.model_id, env_values)
        if not isinstance(getattr(model, "client_args", None), dict):
            model.client_args = {}
        model.client_args["api_key"] = direct_key
    _disable_model_retries(model)
    return model


def build_live_model(spec: LiveModelSpec, env_values: Mapping[str, str]) -> Any:
    """Build a Strands provider model using an isolated ``ModelKeys`` lookup and zero retries."""
    from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model

    return _build_raw_live_model(
        StrandsModelFactoryConfig(provider=spec.provider, disable_reasoning=spec.disable_reasoning, **spec.llm_config_fields()),
        env_values=env_values, raw_builder=build_strands_model,
    )


def validate_live_model_ready(spec: LiveModelSpec, env_values: Mapping[str, str]) -> None:
    """Resolve the model key and build the provider model once up front before spending calls."""
    provider = require_live_provider(spec.provider)
    if not str(spec.model_id or "").strip():
        raise ValueError("Live evaluation requires a non-empty model_id.")
    if provider == "litellm" and not spec.litellm_api_base:
        _resolve_direct_litellm_api_key(spec.model_id, env_values)
    else:
        kind = PROVIDER_ENDPOINT_KINDS[provider]
        endpoint = openai_compatible_endpoint(spec.litellm_api_base) if kind == EndpointKind.OPENAI_COMPATIBLE else well_known_endpoint(kind)
        _live_model_keys(env_values).resolve(endpoint, no_wait=True)
    build_live_model(spec, env_values)


@contextmanager
def _patch_attempt_models(
    *, model: Any | None, live_spec: LiveModelSpec | None, live_env: Mapping[str, str] | None,
    budget: CallBudget, usage: UsageAccumulator, is_anthropic_usage: bool | None, instance_root: str | None = None,
) -> Iterator[None]:
    import custom_agents.strands_agent as strands_agent_mod
    import custom_agents.strands_model_factory as factory_mod
    import custom_agents.system1_client as system1_mod

    raw_builder = factory_mod.build_strands_model

    def _build_metered(factory_cfg: Any) -> Any:
        if model is not None:
            built = copy.copy(model)
            if isinstance(getattr(model, "config", None), Mapping):
                built.config = dict(model.config)
            if instance_root is not None:
                built._eval_instance_root = instance_root
        elif live_spec is not None:
            cfg = replace(
                factory_cfg,
                disable_reasoning=bool(factory_cfg.disable_reasoning or live_spec.disable_reasoning),
                request_timeout_seconds=factory_cfg.request_timeout_seconds or live_spec.request_timeout_seconds,
                stream_idle_timeout_seconds=live_spec.stream_idle_timeout_seconds,
                model_call_timeout_seconds=live_spec.model_call_timeout_seconds,
            )
            built = _build_raw_live_model(cfg, env_values=live_env or {}, raw_builder=raw_builder)
        else:
            raise ValueError("Either model or live_spec must be provided.")
        return _meter_model(built, budget=budget, usage=usage, is_anthropic=is_anthropic_usage)

    with ExitStack() as stack:
        for mod in (factory_mod, strands_agent_mod, system1_mod):
            stack.enter_context(patch.object(mod, "build_strands_model", _build_metered))
        yield


def _safe_sandbox_path(raw_path: str | None) -> str:
    entries = [
        r for raw in str(raw_path or "").split(os.pathsep)
        if raw and os.path.isabs(raw) and ".." not in Path(raw).parts
        and ((r := os.path.realpath(raw)) in {"/bin", "/sbin"} or r.startswith("/usr/"))
    ]
    return os.pathsep.join(dict.fromkeys(entries)) if entries else "/usr/local/bin:/usr/bin:/bin"


def _filter_sandbox_command_env(env: Mapping[str, Any] | None) -> dict[str, str]:
    filtered = {k: str(v) for k, v in (env or {}).items() if k in _SANDBOX_COMMAND_ALLOWED_ENV_VARS}
    filtered["PATH"] = _safe_sandbox_path(filtered.get("PATH"))
    return filtered


@contextmanager
def _patch_code_sandbox_no_network(*, require_socket_block: bool = False, fix_shell_duration: bool = False) -> Iterator[None]:
    """Force allowlisted command env, narrowed /proc|/sys|/dev, network=False, unconfined=False, and seccomp socket blocking."""
    import custom_tools.code_sandbox as code_sandbox_mod
    import custom_tools.non_interactive_shell as shell_mod

    raw_prepare, raw_build_env = code_sandbox_mod.prepare_sandboxed_command, shell_mod._build_env
    use_socket_block = require_socket_block or socket_block_available()
    narrow_system_read = tuple(p for p in code_sandbox_mod.SYSTEM_READ_PATHS if p not in {"/proc", "/sys"})

    def _isolated_build_env() -> dict[str, str]:
        return _filter_sandbox_command_env(raw_build_env())

    def _isolated_prepare(*args: Any, **kwargs: Any) -> Any:
        src = os.environ if kwargs.get("settings_env") is None else kwargs["settings_env"]
        safe_settings = {k: src[k] for k in (ENV_CODE_SANDBOX_MODE, "TEAM_INSTANCE_ROOT", "SECURE_TOOL_BROKER_CREDENTIALS_DIR") if k in src}
        kwargs.update({
            "env": _filter_sandbox_command_env(kwargs.get("env")),
            "settings_env": safe_settings,
            "network": False,
            "unconfined": False,
            **({"block_sockets": True} if use_socket_block else {}),
        })
        return raw_prepare(*args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(code_sandbox_mod, "SYSTEM_READ_PATHS", narrow_system_read))
        stack.enter_context(patch.object(code_sandbox_mod, "DEVICE_PATHS", _EVAL_SANDBOX_DEVICE_PATHS))
        stack.enter_context(patch.object(shell_mod, "_build_env", _isolated_build_env))
        stack.enter_context(patch.object(code_sandbox_mod, "prepare_sandboxed_command", _isolated_prepare))
        stack.enter_context(patch.object(shell_mod, "prepare_sandboxed_command", _isolated_prepare))
        if fix_shell_duration:
            raw_run_in_sandbox = shell_mod._run_in_sandbox

            def _replay_run_in_sandbox(*args: Any, **kwargs: Any) -> dict[str, Any]:
                result = raw_run_in_sandbox(*args, **kwargs)
                return {**result, "duration_seconds": 0.0} if isinstance(result, dict) and "duration_seconds" in result else result

            stack.enter_context(patch.object(shell_mod, "_run_in_sandbox", _replay_run_in_sandbox))
        yield


@dataclass
class TurnExecutionOutcome:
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
    image_delivered_to_model: bool = False
    failed_model_calls: int = 0
    failed_model_call_tokens: int = 0


def _extract_answer_text(response_content: Any, sent_messages: Sequence[Any]) -> str:
    for item in (response_content, *reversed(sent_messages)):
        if isinstance(item, str) and item.strip():
            return item.strip()
        if item is None:
            continue
        answer = getattr(item, "answer", None)
        if isinstance(answer, str) and answer.strip():
            return answer
        for val in (
            getattr(answer, "answer", None) if answer is not None else None,
            getattr(answer, "text", None) if answer is not None else None,
            *(getattr(item, attr, None) for attr in ("result", "text", "summary", "error_message")),
        ):
            if isinstance(val, str) and val.strip():
                return val
    return ""


def _build_eval_agent_config(
    *, base_config: Mapping[str, Any], layout: InstanceLayout, agent_type: str, model: Any | None,
    live_spec: LiveModelSpec | None, tool_presentation: str, max_tool_calls: int | None, supports_image_input: bool,
) -> dict[str, Any]:
    db_path = str(layout.root / "eval_tasks.db")
    config = dict(base_config)
    config.update({
        "team_id": "team_eval", "named_agent_type": agent_type, "is_team_lead": agent_type == "TeamArchitect",
        "authorization_config": {"enabled": False}, "task_history_db_path": db_path, "storage_sqlite_path": db_path,
        "instance_root": str(layout.root), "workspace_dir": str(layout.workspaces_dir), "activity_collector_base_url": None,
        "tool_presentation": live_spec.tool_presentation if live_spec is not None else tool_presentation,
        "supports_image_input": live_spec.supports_image_input if live_spec is not None else supports_image_input,
    })
    if live_spec is not None:
        config.update({"model_provider": live_spec.provider, **live_spec.llm_config_fields()})
    else:
        config.update({"model_provider": "openai", "model_id": str(getattr(model, "config", {}).get("model_id", "eval-model"))})
    if max_tool_calls is not None:
        config["max_tool_calls_per_task"] = max_tool_calls
    return config


def run_agent_turn(
    *, layout: InstanceLayout, agent_type: str, budget: CallBudget, prompt: str, model: Any | None = None,
    live_spec: LiveModelSpec | None = None, live_env: Mapping[str, str] | None = None, task_id: str = "eval-task-1",
    tool_presentation: str = DEFAULT_TOOL_PRESENTATION, max_tool_calls: int | None = None,
    supports_image_input: bool = True, seed_agent: Callable[[Any, InstanceLayout, str], Any] | None = None,
    recover_agent: Callable[[Any, InstanceLayout, str], Any] | None = None, attachments: Sequence[Any] = (),
    is_anthropic_usage: bool | None = None, accept_host_risk: bool = False,
) -> TurnExecutionOutcome:
    """Run one real UA turn inside ``isolated_eval_environment``."""

    if model is None and live_spec is None:
        raise ValueError("Either model or live_spec must be provided.")
    layout.ensure_directories()

    async def _run() -> TurnExecutionOutcome:
        from runtime_wiring import wire_agent_ports

        wire_agent_ports()
        from custom_agents.strands_team import AGENT_TYPE_MAP, create_strands_agent
        from custom_tools.runtime_context import set_agent_ref, task_work
        from storage.sqlite_connection import close_held_open_databases

        is_live, usage, calls_before = (model is None and live_spec is not None), UsageAccumulator(), budget.model_calls
        config = _build_eval_agent_config(
            base_config=AGENT_TYPE_MAP[agent_type], layout=layout, agent_type=agent_type, model=model,
            live_spec=live_spec, tool_presentation=tool_presentation, max_tool_calls=max_tool_calls,
            supports_image_input=supports_image_input,
        )
        sent_messages: list[Any] = []

        async def _capture_send(*args: Any, **kwargs: Any) -> None:
            sent_messages.append(kwargs.get("content") if "content" in kwargs else (args[0] if args else None))

        hook, isolation_plugin = EvalToolMetricsHook(), EvalToolIsolationPlugin()
        config["plugins"] = [*list(config.get("plugins") or ()), hook, isolation_plugin]
        started, agent, response, turn_exc = time.perf_counter(), None, None, None
        try:
            with _patch_code_sandbox_no_network(require_socket_block=is_live, fix_shell_duration=not is_live), _patch_attempt_models(
                model=model, live_spec=live_spec, live_env=live_env,
                budget=budget, usage=usage, is_anthropic_usage=is_anthropic_usage, instance_root=str(layout.root),
            ):
                agent = create_strands_agent(config)
                agent.team_comms = SimpleNamespace(send_message=_capture_send)

                blob_store = _UploadDirBlobStore(layout.uploads_dir)
                object.__setattr__(agent, "blob_store", blob_store)
                orig_read_settings = agent.turn_executor.read_settings
                agent.turn_executor.read_settings = lambda: (
                    s if (s := orig_read_settings()).blob_store is not None else replace(s, blob_store=blob_store)
                )

                if recover_agent is not None:
                    if inspect.isawaitable(rec := recover_agent(agent, layout, task_id)):
                        await rec
                    recovered = agent.task_manager.get_task_info(task_id)
                    if recovered is None:
                        raise RuntimeError(f"Recovered task {task_id!r} not found after restart recovery.")
                    task, header, meta = recovered.task, recovered.header, recovered.meta
                else:
                    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=prompt, attachments=list(attachments))
                    header = MessageHeader(from_agent_id="eval_harness", response_routing_key="eval_reply")
                    meta = MessageMeta(conversation_id=f"conv-{task_id}", msg_correlation_id=f"corr-{task_id}")
                    agent.task_manager.add_task(task, header, meta, owner_person_id=None)
                agent.task_manager.update_main_task_state(task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat())
                if seed_agent is not None and inspect.isawaitable(res := seed_agent(agent, layout, task_id)):
                    await res

                set_agent_ref(agent)
                started = time.perf_counter()
                try:
                    with task_work(task_id) as work:
                        work.strands = agent.strands_runtime.strands_parts
                        response = await agent.process_llm_interaction(task, header, meta)
                finally:
                    set_agent_ref(None)
        except Exception as exc:  # noqa: BLE001 - harness records exception class only
            turn_exc = exc
        finally:
            close_held_open_databases()

        model_calls = budget.model_calls - calls_before
        if budget.exceeded or isinstance(turn_exc, EvalBudgetExceededError):
            outcome, answer_text, failure_reasons = OUTCOME_BUDGET_EXCEEDED, "", ["model_call_budget_exceeded"]
        elif turn_exc is not None:
            from_metered = _exception_chain_contains(turn_exc, usage.last_error)
            is_model = from_metered or usage.last_call_failed or _is_provider_error(turn_exc)
            err_obj = usage.last_error if from_metered and usage.last_error is not None else turn_exc
            label = "model_error" if is_model else "runtime_error"
            outcome, answer_text, failure_reasons = OUTCOME_ERROR, "", [format_exception_failure_reason(err_obj, label=label)]
        elif (main_err := usage.main_model_error(agent)) is not None:
            outcome, answer_text, failure_reasons = OUTCOME_ERROR, "", [format_exception_failure_reason(main_err, label="model_error")]
        else:
            answer_text = _extract_answer_text(response, sent_messages)
            if is_live and answer_text and model_calls == 0:
                outcome, answer_text, failure_reasons = OUTCOME_ERROR, "", ["live_turn_zero_model_calls"]
            else:
                outcome, failure_reasons = (OUTCOME_PASSED, []) if answer_text else (OUTCOME_FAILED, ["empty_answer"])

        return TurnExecutionOutcome(
            outcome=outcome, answer_text=answer_text, failure_reasons=failure_reasons,
            input_tokens=usage.input_tokens, cached_tokens=usage.cached_tokens, output_tokens=usage.output_tokens,
            model_calls=budget.model_calls - calls_before, tool_calls=list(hook.calls),
            repeated_identical_calls=hook.repeated_identical_calls, seconds=time.perf_counter() - started,
            sent_messages=sent_messages, agent=agent, image_delivered_to_model=usage.image_delivered_to_model,
            failed_model_calls=usage.failed_calls, failed_model_call_tokens=usage.failed_call_tokens,
        )

    is_live = model is None and live_spec is not None
    with isolated_eval_environment(layout, allow_proxy=is_live):
        if is_live:
            require_code_sandbox(accept_host_risk=accept_host_risk)
        return asyncio.run(_run())
