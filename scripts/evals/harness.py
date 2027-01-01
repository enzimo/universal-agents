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
import logging
import os
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch
from urllib.parse import urlparse

from dotenv import dotenv_values
from strands.hooks import AfterToolCallEvent, HookProvider, HookRegistry
from strands.models.model import Model

from access_catalog.tool_use_unwrap import resolve_tool_use
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from custom_tools.code_sandbox import code_sandbox_status
from env_secrets import get_env_with_file_fallback
from model_providers.endpoints import MODEL_KEY_ENV_VARS
from runtime_settings.code_sandbox_contract import (
    CODE_SANDBOX_OFF,
    ENV_CODE_SANDBOX_EXTRA_READ_PATHS,
    ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    ENV_CODE_SANDBOX_MODE,
)
from scripts.evals.schema import (
    OUTCOME_BUDGET_EXCEEDED,
    OUTCOME_ERROR,
    OUTCOME_FAILED,
    OUTCOME_PASSED,
    SettingsSnapshot,
    format_exception_failure_reason,
)
from ua_kernel.instance_layout import InstanceLayout

logger = logging.getLogger(__name__)

_STRUCTURED_OUTPUT_TOOL_NAMES = frozenset({
    ModelWorkerTurnDecision.__name__,
    ModelAgentTurnDecision.__name__,
    CompatibleWorkerTurnDecision.__name__,
    CompatibleModelAgentTurnDecision.__name__,
    FireworksModelAgentTurnDecision.__name__,
    "turn_decision",
})
_PASS_THROUGH_ENV_VARS = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "TERM", "TMPDIR", "TEMP", "TMP",
    "TZ", "LANG", "LANGUAGE", "VIRTUAL_ENV", "PYTHONPATH",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE",
    ENV_CODE_SANDBOX_MODE, ENV_CODE_SANDBOX_EXTRA_READ_PATHS, ENV_CODE_SANDBOX_EXTRA_WRITE_PATHS,
    "UA_TELEMETRY_BIN", "UA_CEDAR_AUTHORIZER_BINARY",
})
_PROXY_ENV_VARS = frozenset({"HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy"})
_SHELL_MODEL_KEY_VARS = (*MODEL_KEY_ENV_VARS, "OPENROUTER_API_KEY")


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
    """Normalize provider usage into ``(input_tokens, cached_tokens, output_tokens)``.

    ``input_tokens`` always includes cached reads and cache writes so Anthropic
    and OpenAI/LiteLLM report on the exact same basis.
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
    failed_calls: int = 0
    last_error: BaseException | None = None

    def add_usage(self, usage: Mapping[str, Any], *, is_anthropic: bool = False) -> None:
        inp, cached, out = normalize_usage_counts(usage, is_anthropic=is_anthropic)
        self.input_tokens += inp
        self.cached_tokens += cached
        self.output_tokens += out


def _is_anthropic_model(model: Any) -> bool:
    if isinstance(getattr(model, "is_anthropic_usage", None), bool):
        return bool(model.is_anthropic_usage)
    return "anthropic" in type(model).__name__.lower()


def _structured_output_delegates_to_stream(model_cls: type) -> bool:
    """Return True when ``model_cls.structured_output`` calls ``self.stream`` internally (e.g. Anthropic, Bedrock)."""

    method = getattr(model_cls, "structured_output", None)
    if not callable(method):
        return False
    try:
        return "self.stream(" in inspect.getsource(method)
    except (OSError, TypeError):
        return False


def _meter_model(
    model: Any,
    *,
    budget: CallBudget,
    usage: UsageAccumulator,
    is_anthropic: bool | None = None,
) -> Any:
    """Install attempt-wide metering underneath UA's key-binding and stream-watchdog wrappers.

    Attaches a per-instance subclass of the model's class so every later
    ``clone_model_with_cache_config`` copy keeps the meter, runs against the
    cloned instance's own ``config`` (including updated ``cache_config``), and
    reinstalls UA's key and watchdog wrappers above the meter.
    """

    from custom_agents.prompt_caching import clone_model_with_cache_config

    anthropic_style = _is_anthropic_model(model) if is_anthropic is None else is_anthropic
    base_cls = getattr(type(model), "_eval_metered_base", type(model))

    async def _run_metered(
        call: Callable[..., AsyncGenerator[Any, None]],
        *args: Any,
        **kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        budget.consume_one()
        try:
            async for event in call(*args, **kwargs):
                if isinstance(event, Mapping):
                    meta = event.get("metadata")
                    if isinstance(meta, Mapping) and isinstance(meta.get("usage"), Mapping):
                        usage.add_usage(meta["usage"], is_anthropic=anthropic_style)
                yield event
        except Exception as exc:
            usage.failed_calls += 1
            usage.last_error = exc
            raise
        else:
            usage.last_error = None  # Clear once a later call succeeds (agent recovered).

    class _MeteredModel(base_cls):  # type: ignore[valid-type, misc]
        __slots__ = ()
        _eval_metered_base = base_cls

        async def stream(self, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
            async for event in _run_metered(super().stream, *args, **kwargs):
                yield event

    if callable(getattr(base_cls, "structured_output", None)) and not _structured_output_delegates_to_stream(base_cls):

        async def _metered_structured_output(self: Any, *args: Any, **kwargs: Any) -> AsyncGenerator[Any, None]:
            async for event in _run_metered(super(_MeteredModel, self).structured_output, *args, **kwargs):
                yield event

        _MeteredModel.structured_output = _metered_structured_output  # type: ignore[attr-defined]

    _MeteredModel.__name__ = f"Metered{base_cls.__name__}"
    _MeteredModel.__qualname__ = _MeteredModel.__name__

    model.__class__ = _MeteredModel
    config = getattr(model, "config", None)
    cache_config = config.get("cache_config") if isinstance(config, Mapping) else None
    return clone_model_with_cache_config(model, cache_config)


@dataclass(frozen=True)
class RecordedToolCall:
    tool_name: str
    inputs: dict[str, Any]
    ok: bool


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


class EvalToolMetricsHook(HookProvider):
    """Records tool calls (unwrapping ``call_tool``) and repeated identical calls."""

    def __init__(self) -> None:
        self.calls: list[RecordedToolCall] = []
        self._seen_keys: set[tuple[str, str]] = set()
        self.repeated_identical_calls: int = 0

    def register_hooks(self, registry: HookRegistry, **_kwargs: Any) -> None:
        registry.add_callback(AfterToolCallEvent, self._after_tool)

    def _after_tool(self, event: AfterToolCallEvent) -> None:
        tool_use = event.tool_use
        resolved = resolve_tool_use(tool_use)
        name = resolved.name or str(tool_use.get("name") or "")
        if not name or name in _STRUCTURED_OUTPUT_TOOL_NAMES:
            return
        inputs = dict(resolved.inputs) if isinstance(resolved.inputs, Mapping) else {}
        key = (name, json.dumps(inputs, sort_keys=True, separators=(",", ":"), default=str))
        if key in self._seen_keys:
            self.repeated_identical_calls += 1
        else:
            self._seen_keys.add(key)
        self.calls.append(RecordedToolCall(tool_name=name, inputs=inputs, ok=_tool_result_ok(event.result or {})))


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
    usage: dict[str, int] = field(default_factory=lambda: {"inputTokens": 400, "outputTokens": 60, "totalTokens": 460})
    error: BaseException | None = None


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
        block["text"]
        for block in (tool_result.get("content") or ())
        if isinstance(block, Mapping) and isinstance(block.get("text"), str)
    )


class ScriptedEvalModel(Model):
    """Offline Strands Model replaying message-dependent tool calls and structured answers.

    Mutable cursor and capture lists are shared across shallow copies so main,
    compaction, and inspection models share one deterministic step queue while
    each attempt gets a fresh metered copy without mutating this instance.
    """

    def __init__(
        self,
        steps: Sequence[StepSpec],
        *,
        model_id: str = "scripted-eval",
        is_anthropic_usage: bool = False,
    ) -> None:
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

        for event in self._build_reply_events(step_idx, reply, names):
            yield event

    def _build_reply_events(
        self, step_idx: int, reply: ScriptedReply, tool_names: Sequence[str]
    ) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = [{"messageStart": {"role": "assistant"}}]
        if reply.tool_calls:
            for block_idx, call in enumerate(reply.tool_calls):
                call_id = call.tool_use_id or f"eval_tu_{step_idx}_{block_idx}"
                events.extend(self._tool_use_events(block_idx, call_id, call.name, json.dumps(call.inputs)))
            stop_reason = "tool_use"
        else:
            decision_tool = next((n for n in tool_names if n in _STRUCTURED_OUTPUT_TOOL_NAMES), None)
            if decision_tool is not None:
                payload = json.dumps({
                    "selected_message_type": "AgentTurnDecision",
                    "actions": [{"action_type": "task_response", "task": {"answer": reply.answer or ""}}],
                    "summary_for_history": reply.summary,
                })
                events.extend(self._tool_use_events(0, f"eval_dec_{step_idx}", decision_tool, payload))
                stop_reason = "tool_use"
            else:
                events.extend([
                    {"contentBlockStart": {"contentBlockIndex": 0, "start": {}}},
                    {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": reply.answer or ""}}},
                    {"contentBlockStop": {"contentBlockIndex": 0}},
                ])
                stop_reason = "end_turn"
        events.append({"messageStop": {"stopReason": stop_reason}})
        events.append({"metadata": {"usage": dict(reply.usage), "metrics": {"latencyMs": 1}}})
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
            context_window_tokens=self.context_window_tokens,
            default_agent_type=default_agent_type,
            tool_presentation=self.tool_presentation,
            authorization_enabled=False,
            max_tool_calls=max_tool_calls,
            max_model_calls=max_model_calls,
        )


@contextmanager
def isolated_eval_environment(layout: InstanceLayout | None, *, allow_proxy: bool = False) -> Iterator[None]:
    """Run inside a short pass-through allowlist of environment variables."""

    saved = dict(os.environ)
    allowed = _PASS_THROUGH_ENV_VARS | (_PROXY_ENV_VARS if allow_proxy else frozenset())
    clean = {k: v for k, v in saved.items() if k in allowed or k.startswith("LC_")}
    if layout is not None:
        clean["TEAM_INSTANCE_ROOT"] = str(layout.root)
        clean["AGENT_WORKSPACE_DIR"] = str(layout.workspaces_dir)
    try:
        os.environ.clear()
        os.environ.update(clean)
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)


def _extract_secrets(env_values: Mapping[str, str], api_base: str | None) -> tuple[str, ...]:
    secrets = [
        str(val or "").strip()
        for key, val in env_values.items()
        if str(val or "").strip() and any(m in key.upper() for m in ("KEY", "TOKEN", "SECRET", "PASS"))
    ]
    for var in _SHELL_MODEL_KEY_VARS:
        resolved = get_env_with_file_fallback(var, env=env_values)
        if resolved and resolved.strip():
            secrets.append(resolved.strip())
    if api_base and api_base.strip():
        base_clean = api_base.strip()
        secrets.append(base_clean)
        if host := urlparse(base_clean).hostname:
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
    config_path: str | Path, *, env_file: str | Path | None = None
) -> tuple[LiveModelSpec, dict[str, str]]:
    """Load ONLY allowlisted model fields from ``config_path`` (ignoring shell overrides)."""

    resolved_cfg = _require_existing_file(config_path, "--config")
    env_values: dict[str, str] = {}
    if env_file is not None:
        env_values = {k: str(v or "") for k, v in dotenv_values(_require_existing_file(env_file, "--env-file")).items()}
    else:
        for var in _SHELL_MODEL_KEY_VARS:
            if resolved_key := get_env_with_file_fallback(var):
                if resolved_key.strip():
                    env_values[var] = resolved_key.strip()

    from config_loader import load_runtime_config_file

    with isolated_eval_environment(None, allow_proxy=False):
        cfg = load_runtime_config_file(resolved_cfg)

    llm, agent_cfg = cfg.llm, getattr(cfg, "agent", None)
    api_base = str(getattr(llm, "litellm_api_base", None) or "").strip() or None
    supports_img = getattr(llm, "supports_image_input", None)
    spec = LiveModelSpec(
        provider=str(llm.provider),
        model_id=str(llm.model_id),
        litellm_api_base=api_base,
        litellm_api_mode=str(getattr(llm, "litellm_api_mode", None) or "chat_completions"),
        reasoning_effort=getattr(llm, "reasoning_effort", None),
        reasoning_summary=getattr(llm, "reasoning_summary", None),
        disable_reasoning=bool(getattr(llm, "disable_reasoning", False)),
        context_window_tokens=getattr(llm, "context_window_tokens", None),
        supports_image_input=True if supports_img is None else bool(supports_img),
        max_output_tokens=getattr(llm, "max_output_tokens", None),
        request_timeout_seconds=getattr(llm, "request_timeout_seconds", None) or 120.0,
        stream_idle_timeout_seconds=float(getattr(llm, "stream_idle_timeout_seconds", None) or 90.0),
        model_call_timeout_seconds=float(getattr(llm, "model_call_timeout_seconds", None) or 180.0),
        tool_presentation=str(getattr(agent_cfg, "tool_presentation", None) or "full_definitions"),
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


def _disable_model_retries(model: Any) -> None:
    """Disable provider SDK HTTP retries so one metered call maps to one request."""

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
        logger.warning("Could not disable HTTP retries on live evaluation model %s.", type(model).__name__)


def _build_raw_live_model(factory_cfg: Any, *, env_values: Mapping[str, str], raw_builder: Callable[[Any], Any]) -> Any:
    from custom_agents.model_keys import ModelKeys

    lookup = env_values.get if env_values else os.environ.get
    model = raw_builder(replace(factory_cfg, model_keys=ModelKeys(None, env_lookup=lookup)))
    _disable_model_retries(model)
    return model


def build_live_model(spec: LiveModelSpec, env_values: Mapping[str, str]) -> Any:
    """Build a Strands provider model using an isolated ``ModelKeys`` lookup and zero retries."""

    from custom_agents.strands_model_factory import StrandsModelFactoryConfig, build_strands_model

    cfg = StrandsModelFactoryConfig(
        provider=spec.provider, model_id=spec.model_id, litellm_api_base=spec.litellm_api_base,
        litellm_api_mode=spec.litellm_api_mode, reasoning_effort=spec.reasoning_effort,
        reasoning_summary=spec.reasoning_summary, disable_reasoning=spec.disable_reasoning,
        context_window_tokens=spec.context_window_tokens, max_output_tokens=spec.max_output_tokens,
        request_timeout_seconds=spec.request_timeout_seconds,
        stream_idle_timeout_seconds=spec.stream_idle_timeout_seconds,
        model_call_timeout_seconds=spec.model_call_timeout_seconds,
    )
    return _build_raw_live_model(cfg, env_values=env_values, raw_builder=build_strands_model)


@contextmanager
def _patch_attempt_models(
    *,
    model: Any | None,
    live_spec: LiveModelSpec | None,
    live_env: Mapping[str, str] | None,
    budget: CallBudget,
    usage: UsageAccumulator,
    is_anthropic_usage: bool | None,
) -> Iterator[None]:
    """Intercept every ``build_strands_model`` call for the whole attempt."""

    import custom_agents.strands_agent as strands_agent_mod
    import custom_agents.strands_model_factory as factory_mod
    import custom_agents.system1_client as system1_mod

    raw_builder = factory_mod.build_strands_model

    def _build_metered(factory_cfg: Any) -> Any:
        if model is not None:
            built = copy.copy(model)
            if isinstance(getattr(model, "config", None), Mapping):
                built.config = dict(model.config)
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


def _extract_answer_text(response_content: Any, sent_messages: Sequence[Any]) -> str:
    for item in (response_content, *reversed(sent_messages)):
        if item is None:
            continue
        if isinstance(item, str) and item.strip():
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


def _build_eval_agent_config(
    *,
    base_config: Mapping[str, Any],
    layout: InstanceLayout,
    agent_type: str,
    model: Any | None,
    live_spec: LiveModelSpec | None,
    tool_presentation: str,
    max_tool_calls: int | None,
    supports_image_input: bool,
) -> dict[str, Any]:
    db_path = str(layout.root / "eval_tasks.db")
    config = dict(base_config)
    config.update({
        "team_id": "team_eval",
        "named_agent_type": agent_type,
        "is_team_lead": agent_type == "TeamArchitect",
        "authorization_config": {"enabled": False},
        "task_history_db_path": db_path,
        "storage_sqlite_path": db_path,
        "instance_root": str(layout.root),
        "workspace_dir": str(layout.workspaces_dir),
        "activity_collector_base_url": None,
        "tool_presentation": live_spec.tool_presentation if live_spec is not None else tool_presentation,
        "supports_image_input": live_spec.supports_image_input if live_spec is not None else supports_image_input,
    })
    if live_spec is not None:
        config.update({
            "model_provider": live_spec.provider,
            "model_id": live_spec.model_id,
            "litellm_api_base": live_spec.litellm_api_base,
            "litellm_api_mode": live_spec.litellm_api_mode,
            "reasoning_effort": live_spec.reasoning_effort,
            "reasoning_summary": live_spec.reasoning_summary,
            "max_output_tokens": live_spec.max_output_tokens,
            "context_window_tokens": live_spec.context_window_tokens,
            "request_timeout_seconds": live_spec.request_timeout_seconds,
            "stream_idle_timeout_seconds": live_spec.stream_idle_timeout_seconds,
            "model_call_timeout_seconds": live_spec.model_call_timeout_seconds,
        })
    else:
        config.update({
            "model_provider": "openai",
            "model_id": str(getattr(model, "config", {}).get("model_id", "eval-model")),
        })
    if max_tool_calls is not None:
        config["max_tool_calls_per_turn"] = max_tool_calls
    return config


def run_agent_turn(
    *,
    layout: InstanceLayout,
    agent_type: str,
    budget: CallBudget,
    prompt: str,
    model: Any | None = None,
    live_spec: LiveModelSpec | None = None,
    live_env: Mapping[str, str] | None = None,
    task_id: str = "eval-task-1",
    tool_presentation: str = "full_definitions",
    max_tool_calls: int | None = None,
    supports_image_input: bool = True,
    seed_agent: Callable[[Any, InstanceLayout, str], Any] | None = None,
    recover_agent: Callable[[Any, InstanceLayout, str], Any] | None = None,
    attachments: Sequence[Any] = (),
    is_anthropic_usage: bool | None = None,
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

        is_live = model is None and live_spec is not None
        usage, calls_before = UsageAccumulator(), budget.model_calls
        config = _build_eval_agent_config(
            base_config=AGENT_TYPE_MAP[agent_type], layout=layout, agent_type=agent_type,
            model=model, live_spec=live_spec, tool_presentation=tool_presentation,
            max_tool_calls=max_tool_calls, supports_image_input=supports_image_input,
        )
        sent_messages: list[Any] = []

        async def _capture_send(*args: Any, **kwargs: Any) -> None:
            sent_messages.append(kwargs.get("content") if "content" in kwargs else (args[0] if args else None))

        hook, started, agent = EvalToolMetricsHook(), time.perf_counter(), None
        outcome, answer_text, failure_reasons = OUTCOME_FAILED, "", ["empty_answer"]
        try:
            with _patch_attempt_models(
                model=model, live_spec=live_spec, live_env=live_env,
                budget=budget, usage=usage, is_anthropic_usage=is_anthropic_usage,
            ):
                agent = create_strands_agent(config)
                agent.team_comms = SimpleNamespace(send_message=_capture_send)
                agent.strands_runtime.strands_agent.hooks.add_hook(hook)

                blob_store = _UploadDirBlobStore(layout.uploads_dir)
                object.__setattr__(agent, "blob_store", blob_store)
                orig_read_settings = agent.turn_executor.read_settings

                def _eval_turn_settings() -> Any:
                    settings = orig_read_settings()
                    return settings if settings.blob_store is not None else replace(settings, blob_store=blob_store)

                agent.turn_executor.read_settings = _eval_turn_settings

                if recover_agent is not None:
                    rec_result = recover_agent(agent, layout, task_id)
                    if inspect.isawaitable(rec_result):
                        await rec_result
                    recovered = agent.task_manager.get_task_info(task_id)
                    if recovered is None:
                        raise RuntimeError(f"Recovered task {task_id!r} not found after restart recovery.")
                    task, header, meta = recovered.task, recovered.header, recovered.meta
                    agent.task_manager.update_main_task_state(
                        task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat()
                    )
                else:
                    task = Task(
                        task_id=task_id, task_type=MessageMetaType.REQUEST,
                        problem_statement=prompt, attachments=list(attachments),
                    )
                    header = MessageHeader(from_agent_id="eval_harness", response_routing_key="eval_reply")
                    meta = MessageMeta(conversation_id=f"conv-{task_id}", msg_correlation_id=f"corr-{task_id}")
                    agent.task_manager.add_task(task, header, meta, owner_person_id=None)
                    agent.task_manager.update_main_task_state(
                        task_id, ProgressState.IN_PROGRESS, datetime.now(timezone.utc).isoformat()
                    )
                if seed_agent is not None:
                    seed_result = seed_agent(agent, layout, task_id)
                    if inspect.isawaitable(seed_result):
                        await seed_result

                set_agent_ref(agent)
                try:
                    with task_work(task_id) as work:
                        work.strands = agent.strands_runtime.strands_parts
                        response = await agent.process_llm_interaction(task, header, meta)
                finally:
                    set_agent_ref(None)

            model_calls = budget.model_calls - calls_before
            if budget.exceeded:
                outcome, answer_text, failure_reasons = OUTCOME_BUDGET_EXCEEDED, "", ["model_call_budget_exceeded"]
            elif usage.last_error is not None:
                outcome, answer_text = OUTCOME_ERROR, ""
                failure_reasons = [format_exception_failure_reason(usage.last_error, label="model_error")]
            else:
                answer_text = _extract_answer_text(response, sent_messages)
                if is_live and answer_text and model_calls == 0:
                    outcome, answer_text, failure_reasons = OUTCOME_ERROR, "", ["live_turn_zero_model_calls"]
                else:
                    outcome = OUTCOME_PASSED if answer_text else OUTCOME_FAILED
                    failure_reasons = [] if answer_text else ["empty_answer"]
        except Exception as exc:  # noqa: BLE001 - harness records exception class only
            if budget.exceeded or isinstance(exc, EvalBudgetExceededError):
                outcome, answer_text, failure_reasons = OUTCOME_BUDGET_EXCEEDED, "", ["model_call_budget_exceeded"]
            else:
                outcome, answer_text = OUTCOME_ERROR, ""
                failure_reasons = [format_exception_failure_reason(usage.last_error or exc, label="model_error")]
        finally:
            close_held_open_databases()

        return TurnExecutionOutcome(
            outcome=outcome, answer_text=answer_text, failure_reasons=failure_reasons,
            input_tokens=usage.input_tokens, cached_tokens=usage.cached_tokens, output_tokens=usage.output_tokens,
            model_calls=budget.model_calls - calls_before, tool_calls=list(hook.calls),
            repeated_identical_calls=hook.repeated_identical_calls, seconds=time.perf_counter() - started,
            sent_messages=sent_messages, agent=agent,
        )

    with isolated_eval_environment(layout, allow_proxy=(model is None and live_spec is not None)):
        return asyncio.run(_run())
