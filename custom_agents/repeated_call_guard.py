"""Repeated identical tool-call guard for Strands agent turns.

Why: an agent can sometimes call the same tool with the exact same arguments and
receive the same result over and over, burning through its tool-call budget
without making progress. This plugin tracks consecutive identical calls inside
one invocation (cleared when the invocation ends unless it paused for an
interrupt such as an approval):

- Calls 1 and 2 run untouched.
- Call 3 runs and, in ``enforce`` mode, gets a plain-language warning appended
  to its result; in ``observe`` mode it logs ``repeated_call_guard_would_warn``
  once for the streak without altering what the model sees.
- Call 4 and later identical calls in the same streak are refused before the
  tool or ``AccessDecisionHook`` runs in ``enforce`` mode (spending zero
  one-time grants and doing zero broker/access work, while Strands still
  records the cancelled tool call), or logged as
  ``repeated_call_guard_would_refuse`` in ``observe`` mode.

Reset rules:
- Any changed arguments, changed normalized result, or different executed
  non-exempt call (including a successful state-changing call) replaces the
  active streak and resets the earlier call's count.
- Wait tools (``wait``, ``long_wait``, ``shared_work(action="wait")``) are
  never refused and clear the active streak when they finish without error
  because time intentionally elapsed.
- Read-only status checks on running work and structured turn-decision tools
  are exempt: never warned or refused, and they do not disturb an active streak.
- Calls cancelled by a hook (including this guard or an access refusal) do not
  reset the active streak.

Result comparison:
- Results are compared verbatim except for:
  - the call's own Strands ``toolUseId`` and Universal Agents' own warning
    blocks (this guard's notice and budget warnings), which are always ignored;
  - exact values written by a named piece of Universal Agents code at a fixed
    position in that tool's own result (``IGNORED_TEXT_RESULT_PATTERNS`` and
    ``IGNORED_JSON_RESULT_FIELDS``).
- In plain text, only the ``shell`` tool's own ``Duration Seconds:`` header line
  (between ``Termination Reason:`` and ``Warning:``, replaced at most once per
  command text block) is ignored. Command output and all other plain-text tool
  results are compared as they are.
- In JSON, only exact fixed top-level (or ``files.*``) fields written by named
  Universal Agents tools in ``IGNORED_JSON_RESULT_FIELDS`` are ignored. Field
  names alone never decide: values nested inside a tool's data and all results
  from MCP, external web API, and broker tools are compared verbatim.
- A repeat may therefore be missed when an external tool or unformatted plain
  text prints a changing timing value, generated ID, or path; that trade-off is
  intentional because refusing a genuinely changing result is worse than
  missing a repeat.

Hook ordering:
- ``BeforeToolCallEvent`` at ``REPEATED_CALL_GUARD_BEFORE_TOOL_ORDER = 50.0``:
  runs after ``CallToolHook`` (``-200.0``), ``WorkerSteeringHoldPlugin``
  (``-100.0``), ``OnRequestToolHook`` (``-10.0``), ``ToolInputCoercionHook``
  (``-5.0``), and ``RuntimeSteeringPlugin`` (``0.0``), and strictly before
  ``AccessDecisionHook`` (``+inf``).
- ``AfterToolCallEvent`` record callback at
  ``REPEATED_CALL_GUARD_AFTER_RECORD_ORDER = -10.0``: runs after
  ``AccessDecisionHook.after_tool_call`` (``-inf``) and before
  ``TaskAwareToolResultOffloader`` / ``RuntimeGuardrailsPlugin`` (``0.0``) so
  the raw tool result is hashed before offloading or budget-warning mutations.
- ``AfterToolCallEvent`` warning callback at
  ``REPEATED_CALL_GUARD_AFTER_WARN_ORDER = 50.0``: runs after
  ``TaskAwareToolResultOffloader`` (``0.0``) so the 3rd-call warning is never
  overwritten by result offloading.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    BeforeToolCallEvent,
    HookRegistry,
)
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from access_catalog.tool_use_unwrap import resolve_tool_use
from custom_agents._ports import TOOL_CALL_SCOPE_PORT, TURN_CONTEXT_PORT
from custom_agents.runtime_guardrails import STRUCTURED_OUTPUT_TOOL_NAMES
from custom_agents.sdk.strands.paused_tool_calls import PausedToolCalls, call_paused
from custom_agents.telemetry_capture import compute_input_fingerprint
from runtime_settings.repeated_call_guard_contract import (
    DEFAULT_REPEATED_CALL_GUARD,
    REPEATED_CALL_GUARD_ENFORCE,
    REPEATED_CALL_GUARD_MODES,
    REPEATED_CALL_GUARD_OBSERVE,
    REPEATED_CALL_GUARD_OFF,
)
from runtime_settings.timed_wait_rules import LONG_WAIT_TOOL_NAME, WAIT_TOOL_NAME
from ua_kernel.tool_presentation_names import CALL_TOOL_NAME

logger = logging.getLogger(__name__)

# Hook orders (see module docstring).
REPEATED_CALL_GUARD_BEFORE_TOOL_ORDER = 50.0
REPEATED_CALL_GUARD_AFTER_RECORD_ORDER = -10.0
REPEATED_CALL_GUARD_AFTER_WARN_ORDER = 50.0

REPEAT_WARNING_THRESHOLD = 3
_MAX_PENDING_TRACKED = 128
_WARNING_PREFIX = "Repeated call notice:"

# Wait tools that pause a task so time elapses: never refused, and clear the streak on completion.
WAIT_EXEMPT_TOOLS: frozenset[str] = frozenset({WAIT_TOOL_NAME, LONG_WAIT_TOOL_NAME})
ACTION_SCOPED_WAIT_EXEMPT_TOOLS: Mapping[str, tuple[str, frozenset[str]]] = {
    "shared_work": ("action", frozenset({"wait"})),
}

# Read-only status checks on running work: never warned or refused, and do not disturb streaks.
STATUS_CHECK_EXEMPT_TOOLS: frozenset[str] = frozenset(
    {
        "list_task_queue",
        "inspect_work_ledger",
        "inspect_delegated_work",
        "inspect_worker_pools",
        "query_agent_state",
        "get_current_task_status",
        "get_runtime_pressure",
        "get_self_status",
        "get_context_status",
        "get_execution_digest",
        "get_task_history_window",
        "list_execution_runs",
        "list_execution_jobs",
        "list_managed_execution_services",
        "get_execution_ssh_command",
        "read_execution_ssh_session",
        "list_execution_ssh_sessions",
        "get_access_workflow",
        "get_proposal_status",
        "get_runtime_restart_status",
        "get_skill_installation_status",
        "get_skill_uninstallation_status",
        "get_memory_review_job",
        "list_pending_memory_review_jobs",
        "inspect_scheduled_worker",
        "get_schedule_telemetry",
    }
)
ACTION_SCOPED_STATUS_CHECK_EXEMPT_TOOLS: Mapping[str, tuple[str, frozenset[str]]] = {
    "shared_work": ("action", frozenset({"list", "check"})),
    "objective_work_sessions": ("action", frozenset({"status"})),
    "specialist_definitions": ("action", frozenset({"status"})),
}

@dataclass(frozen=True)
class ToolTextPatternException:
    """Exact plain-text pattern written by a named piece of Universal Agents code."""

    tool_name: str
    pattern: re.Pattern[str]
    replacement: str
    producer: str
    count: int = 1


@dataclass(frozen=True)
class ToolJsonFieldException:
    """Exact fixed JSON key paths written by a named piece of Universal Agents code."""

    tool_name: str
    paths: tuple[tuple[str, ...], ...]
    producer: str


# In plain text, only the ``shell`` tool's own Duration Seconds header line is
# ignored, tied to its neighbouring header lines and applied at most once per
# command text block so command output can never match.
_SHELL_DURATION_RE = re.compile(
    r"(?m)^(Termination Reason: [^\n]*\nDuration Seconds: )[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?(?=\nWarning: )"
)

IGNORED_TEXT_RESULT_PATTERNS: tuple[ToolTextPatternException, ...] = (
    ToolTextPatternException(
        tool_name="shell",
        pattern=_SHELL_DURATION_RE,
        replacement=r"\1<DURATION>",
        producer="custom_tools/non_interactive_shell.py:_format_tool_content",
        count=1,
    ),
)

_BRAVE_ARTIFACT_PATHS: tuple[tuple[str, ...], ...] = (
    ("artifact_id",),
    ("artifact_dir",),
    ("files", "manifest"),
    ("files", "normalized_json"),
    ("files", "raw_json"),
    ("files", "markdown"),
)

# Exact fixed JSON paths written by Universal Agents' own tool wrappers for
# per-call generated IDs and saved-output paths. Field names alone never decide:
# nested data inside these tools and all results from MCP, external web API, and
# broker tools get no exceptions.
IGNORED_JSON_RESULT_FIELDS: tuple[ToolJsonFieldException, ...] = (
    ToolJsonFieldException(
        tool_name="brave_web_search_artifact",
        paths=_BRAVE_ARTIFACT_PATHS,
        producer="custom_tools/web_research_artifact_tools.py:brave_web_search_artifact,_failure_payload",
    ),
    ToolJsonFieldException(
        tool_name="brave_llm_context_artifact",
        paths=_BRAVE_ARTIFACT_PATHS,
        producer="custom_tools/web_research_artifact_tools.py:brave_llm_context_artifact,_failure_payload",
    ),
    ToolJsonFieldException(
        tool_name="capture_web_screenshot",
        paths=(("artifact_id",), ("artifact_dir",), ("manifest",), ("path",)),
        producer="custom_tools/web_service_tools.py:capture_web_screenshot,_failure",
    ),
    ToolJsonFieldException(
        tool_name="searxng",
        paths=(("artifact_id",), ("artifact_dir",), ("manifest",), ("raw_file",), ("normalized_file",), ("path",)),
        producer="custom_tools/web_service_tools.py:searxng,_failure",
    ),
    ToolJsonFieldException(
        tool_name="request_access",
        paths=(("request_id",),),
        producer="custom_tools/providers/access.py:_format_wire_access_status,_request_result",
    ),
    ToolJsonFieldException(
        tool_name="propose_access_change",
        paths=(("request_id",),),
        producer="custom_tools/providers/access_proposals.py:_result",
    ),
    ToolJsonFieldException(
        tool_name="apply_change",
        paths=(("request_id",),),
        producer="custom_tools/providers/changes.py:_decided",
    ),
    ToolJsonFieldException(
        tool_name="ask_about_change",
        paths=(("request_id",),),
        producer="custom_tools/providers/change_review.py:_refused,_interrupt_for_change_review",
    ),
    ToolJsonFieldException(
        tool_name="notify_user",
        paths=(("notification_id",), ("correlation_id",)),
        producer="custom_tools/providers/communication.py:notify_user",
    ),
)


def _index_text_patterns(
    entries: Iterable[ToolTextPatternException],
) -> dict[str, tuple[ToolTextPatternException, ...]]:
    grouped: dict[str, list[ToolTextPatternException]] = {}
    for entry in entries:
        grouped.setdefault(entry.tool_name, []).append(entry)
    return {name: tuple(items) for name, items in grouped.items()}


def _index_json_paths(
    entries: Iterable[ToolJsonFieldException],
) -> dict[str, frozenset[tuple[str, ...]]]:
    grouped: dict[str, set[tuple[str, ...]]] = {}
    for entry in entries:
        grouped.setdefault(entry.tool_name, set()).update(entry.paths)
    return {name: frozenset(paths) for name, paths in grouped.items()}


_IGNORED_TEXT_PATTERNS_BY_TOOL = _index_text_patterns(IGNORED_TEXT_RESULT_PATTERNS)
_IGNORED_JSON_PATHS_BY_TOOL = _index_json_paths(IGNORED_JSON_RESULT_FIELDS)


def find_unknown_exception_tools(
    catalog_functions: Mapping[str, Any],
    *,
    json_fields: Iterable[ToolJsonFieldException] = IGNORED_JSON_RESULT_FIELDS,
    text_patterns: Iterable[ToolTextPatternException] = IGNORED_TEXT_RESULT_PATTERNS,
) -> tuple[str, ...]:
    """Return sorted tool names in result-exception tables that are absent from ``catalog_functions``."""

    referenced = {entry.tool_name for entry in json_fields} | {entry.tool_name for entry in text_patterns}
    return tuple(sorted(name for name in referenced if name not in catalog_functions))


def _normalize_plain_text(text: str, tool_name: str) -> str:
    """Apply only registered plain-text normalizers for ``tool_name``."""

    patterns = _IGNORED_TEXT_PATTERNS_BY_TOOL.get(tool_name)
    if not patterns:
        return text
    normalized = text
    for entry in patterns:
        normalized = entry.pattern.sub(entry.replacement, normalized, count=entry.count)
    return normalized


def _is_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float, bool))


def _hash_scalar(hasher: "hashlib._Hash", value: Any) -> None:
    if value is None:
        hasher.update(b"N;")
    elif isinstance(value, bool):
        hasher.update(b"B1;" if value else b"B0;")
    elif isinstance(value, int):
        hasher.update(f"I{value};".encode("ascii"))
    elif isinstance(value, float):
        token = repr(value) if math.isfinite(value) else str(value)
        hasher.update(f"F{token};".encode("ascii"))
    elif isinstance(value, str):
        encoded = value.encode("utf-8", errors="replace")
        hasher.update(f"S{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
        hasher.update(b";")
    elif isinstance(value, (bytes, bytearray, memoryview)):
        raw_mv = memoryview(value)
        hasher.update(f"Y{len(raw_mv)}:".encode("ascii"))
        hasher.update(raw_mv)
        hasher.update(b";")
    else:
        encoded = str(value).encode("utf-8", errors="replace")
        hasher.update(f"O{len(encoded)}:".encode("ascii"))
        hasher.update(encoded)
        hasher.update(b";")


def _hash_value(
    hasher: "hashlib._Hash",
    root: Any,
    *,
    ignored_paths: frozenset[tuple[str, ...]] = frozenset(),
) -> None:
    """Iteratively hash a structured value, ignoring only exact string fields in ``ignored_paths``."""

    max_ignored_depth = max((len(path) for path in ignored_paths), default=0)
    root_path: tuple[str, ...] | None = () if max_ignored_depth > 0 else None
    active_ids: set[int] = set()
    stack: list[tuple[str, Any, tuple[str, ...] | None]] = [("val", root, root_path)]
    while stack:
        op, item, path = stack.pop()
        if op == "tok":
            hasher.update(item)
            continue
        if op == "pop_id":
            active_ids.discard(item)
            continue
        if _is_scalar(item) or isinstance(item, (bytes, bytearray, memoryview)):
            _hash_scalar(hasher, item)
            continue
        obj_id = id(item)
        if obj_id in active_ids:
            hasher.update(b"CYCLE;")
            continue
        if isinstance(item, Mapping):
            active_ids.add(obj_id)
            hasher.update(b"M{")
            stack.append(("pop_id", obj_id, None))
            stack.append(("tok", b"};", None))
            for raw_key, val in reversed(sorted(item.items(), key=lambda kv: str(kv[0]))):
                key_str = str(raw_key)
                if path is not None:
                    child_path = (*path, key_str)
                    if child_path in ignored_paths and isinstance(val, str):
                        stack.append(("tok", b"<IGNORED>;", None))
                    else:
                        next_path = child_path if len(child_path) < max_ignored_depth else None
                        stack.append(("val", val, next_path))
                else:
                    stack.append(("val", val, None))
                stack.append(("tok", b"=", None))
                stack.append(("val", key_str, None))
        elif isinstance(item, (list, tuple)):
            active_ids.add(obj_id)
            hasher.update(b"L[")
            stack.append(("pop_id", obj_id, None))
            stack.append(("tok", b"];", None))
            for elem in reversed(item):
                stack.append(("val", elem, None))
        else:
            _hash_scalar(hasher, item)


def _try_parse_json_container(text: str) -> tuple[bool, Any]:
    stripped = text.strip()
    if not stripped or stripped[0] not in ("{", "["):
        return False, None
    try:
        parsed = json.loads(stripped)
    except (TypeError, ValueError, RecursionError):
        return False, None
    if isinstance(parsed, (dict, list)):
        return True, parsed
    return False, None


def compute_result_hash(result: Any, *, tool_name: str = "") -> str:
    """Return a deterministic SHA-256 hex digest of a Strands ``ToolResult``.

    Always ignores ``toolUseId`` and Universal Agents' own warning blocks. Any
    other normalization applies only to exact positions registered for
    ``tool_name`` in ``IGNORED_TEXT_RESULT_PATTERNS`` /
    ``IGNORED_JSON_RESULT_FIELDS``.
    """

    ignored_paths = _IGNORED_JSON_PATHS_BY_TOOL.get(tool_name, frozenset())
    hasher = hashlib.sha256()
    if not isinstance(result, Mapping):
        if isinstance(result, str):
            ok, parsed = _try_parse_json_container(result)
            if ok:
                _hash_value(hasher, parsed, ignored_paths=ignored_paths)
            else:
                _hash_scalar(hasher, _normalize_plain_text(result, tool_name))
        else:
            _hash_value(hasher, result, ignored_paths=ignored_paths)
        return hasher.hexdigest()

    hasher.update(b"R{status=")
    _hash_scalar(hasher, result.get("status"))
    hasher.update(b";content=[")
    content = result.get("content")
    if isinstance(content, (list, tuple)):
        for block in content:
            if not isinstance(block, Mapping):
                _hash_value(hasher, block)
                continue
            if "json" in block and len(block) == 1:
                hasher.update(b"J:")
                _hash_value(hasher, block["json"], ignored_paths=ignored_paths)
            elif "text" in block and len(block) == 1 and isinstance(block["text"], str):
                text = block["text"]
                if text.lstrip().startswith(_WARNING_PREFIX):
                    continue
                ok, parsed = _try_parse_json_container(text)
                if ok:
                    if isinstance(parsed, dict) and parsed.get("status") == "warning" and "warning_stage" in parsed:
                        continue
                    hasher.update(b"TJ:")
                    _hash_value(hasher, parsed, ignored_paths=ignored_paths)
                else:
                    hasher.update(b"T:")
                    _hash_scalar(hasher, _normalize_plain_text(text, tool_name))
            else:
                hasher.update(b"B:")
                _hash_value(hasher, block)
    else:
        _hash_value(hasher, content)
    hasher.update(b"]};")
    return hasher.hexdigest()


def _normalize_mode(raw: Any) -> str:
    if raw is False:
        return REPEATED_CALL_GUARD_OFF
    if isinstance(raw, str):
        cleaned = raw.strip().lower()
        if cleaned in REPEATED_CALL_GUARD_MODES:
            return cleaned
    return DEFAULT_REPEATED_CALL_GUARD


def _resolve_effective_tool(tool_use: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """Return ``(tool_name, args_dict)``, unwrapping ``call_tool`` if not already rewritten."""

    raw_name = str(tool_use.get("name") or "").strip()
    raw_input = tool_use.get("input")
    if raw_name == CALL_TOOL_NAME:
        resolved = resolve_tool_use(tool_use)
        if resolved.name:
            inputs = dict(resolved.inputs) if isinstance(resolved.inputs, Mapping) else {}
            return resolved.name, inputs
    inputs = dict(raw_input) if isinstance(raw_input, Mapping) else {}
    return raw_name, inputs


def _matches_action_scoped(
    table: Mapping[str, tuple[str, frozenset[str]]],
    tool_name: str,
    args: Mapping[str, Any],
) -> bool:
    entry = table.get(tool_name)
    if entry is None:
        return False
    arg_name, allowed_values = entry
    value = str(args.get(arg_name) or "").strip().lower()
    return value in allowed_values


def is_wait_exempt_tool(tool_name: str, args: Mapping[str, Any]) -> bool:
    return tool_name in WAIT_EXEMPT_TOOLS or _matches_action_scoped(
        ACTION_SCOPED_WAIT_EXEMPT_TOOLS, tool_name, args
    )


def is_status_check_exempt_tool(tool_name: str, args: Mapping[str, Any]) -> bool:
    return tool_name in STATUS_CHECK_EXEMPT_TOOLS or _matches_action_scoped(
        ACTION_SCOPED_STATUS_CHECK_EXEMPT_TOOLS, tool_name, args
    )


def _is_structured_output_call(event: Any, tool_name: str) -> bool:
    if isinstance(getattr(event, "selected_tool", None), StructuredOutputTool):
        return True
    return tool_name in STRUCTURED_OUTPUT_TOOL_NAMES


def _script_parent_tool_use_id() -> str:
    if not TOOL_CALL_SCOPE_PORT.is_bound():
        return ""
    return str(TOOL_CALL_SCOPE_PORT.require().script_parent_tool_use_id() or "")


def _resolve_task_id(event: Any) -> str:
    if TURN_CONTEXT_PORT.is_bound():
        bound = TURN_CONTEXT_PORT.require().bound_task_id()
        if bound:
            return str(bound)
    invocation_state = getattr(event, "invocation_state", None)
    if isinstance(invocation_state, Mapping):
        turn_ctx = invocation_state.get("turn_decision_structured_output_context")
        if isinstance(turn_ctx, Mapping) and turn_ctx.get("task_id"):
            return str(turn_ctx["task_id"])
    return "unknown"


def _safe_event_labels(event: Any) -> tuple[str, str]:
    """Extract ``(tool_name, task_id)`` defensively for error logs without reading arguments or results."""

    tool_name = "unknown"
    try:
        tool_use = getattr(event, "tool_use", None)
        if isinstance(tool_use, Mapping):
            raw_name = str(tool_use.get("name") or "").strip()
            if raw_name == CALL_TOOL_NAME:
                resolved = resolve_tool_use(tool_use)
                tool_name = resolved.name or raw_name or "unknown"
            elif raw_name:
                tool_name = raw_name
    except Exception:
        tool_name = "unknown"
    try:
        task_id = _resolve_task_id(event)
    except Exception:
        task_id = "unknown"
    return tool_name, task_id


def _append_warning_block(result: Any, text: str) -> Any:
    if not isinstance(result, Mapping):
        return result
    content = list(result.get("content") or []) if isinstance(result.get("content"), list) else []
    content.append({"text": text})
    updated = dict(result)
    updated["content"] = content
    return updated


def _build_warning_message(tool_name: str, repeat_count: int) -> str:
    return (
        f"{_WARNING_PREFIX} you have called {tool_name} with the exact same arguments "
        f"{repeat_count} times in a row and received the same result each time. "
        "Another identical call will be refused without running. "
        "Change the arguments, try a different tool, or report what you already found."
    )


def _build_refusal_message(tool_name: str, identical_count: int) -> str:
    return (
        f"Refused repeated call to {tool_name}: it already returned the same result "
        f"{identical_count} times in a row with these exact arguments. "
        "Do not repeat the same call again. Change the arguments, try a different tool, "
        "or answer with what you already have."
    )


@dataclass
class _CallStreak:
    tool_name: str
    call_fp: str
    result_hash: str
    count: int = 1
    warned: bool = False
    refusal_count: int = 0


class RepeatedCallGuardPlugin:
    """Strands hook plugin that warns on and refuses consecutive identical tool-call loops."""

    name = "repeated_call_guard"

    def __init__(
        self,
        agent: Any = None,
        *,
        mode: Optional[str] = None,
        logger_: Optional[logging.Logger] = None,
    ) -> None:
        self._agent = agent
        self._explicit_mode = _normalize_mode(mode) if mode is not None else None
        self.logger = logger_ or logger
        self._lock = threading.Lock()
        self._streak: Optional[_CallStreak] = None
        self._paused = PausedToolCalls()
        # Bounded per-invocation tracking for warnings awaiting post-offloader append and
        # outer run_tool_script calls that executed inner calls.
        self._pending_warnings: dict[str, str] = {}
        self._script_parents_with_inner: set[str] = set()

    @property
    def mode(self) -> str:
        if self._explicit_mode is not None:
            return self._explicit_mode
        return _normalize_mode(getattr(self._agent, "repeated_call_guard", DEFAULT_REPEATED_CALL_GUARD))

    @property
    def _agent_id(self) -> str:
        return str(getattr(self._agent, "id", None) or "unknown")

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(
            BeforeToolCallEvent,
            self.before_tool_call,
            order=REPEATED_CALL_GUARD_BEFORE_TOOL_ORDER,
        )
        registry.add_callback(
            AfterToolCallEvent,
            self._after_tool_call_record,
            order=REPEATED_CALL_GUARD_AFTER_RECORD_ORDER,
        )
        registry.add_callback(
            AfterToolCallEvent,
            self._after_tool_call_warn,
            order=REPEATED_CALL_GUARD_AFTER_WARN_ORDER,
        )
        registry.add_callback(AfterInvocationEvent, self._after_invocation)

    def _handle_callback_error(self, callback_name: str, event: Any, exc: Exception) -> None:
        """Fail open on any guard error: clear streak, log safe metadata only, leave the call alone."""

        with self._lock:
            self._streak = None
            tool_use = getattr(event, "tool_use", None)
            if isinstance(tool_use, Mapping):
                tool_use_id = tool_use.get("toolUseId")
                if isinstance(tool_use_id, str) and tool_use_id:
                    self._pending_warnings.pop(tool_use_id, None)
        tool_name, task_id = _safe_event_labels(event)
        self.logger.warning(
            "[%s] event=repeated_call_guard_error callback=%s task_id=%s tool_name=%s error_type=%s",
            self._agent_id,
            callback_name,
            task_id,
            tool_name,
            type(exc).__name__,
        )

    def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        try:
            self._before_tool_call_inner(event)
        except Exception as exc:
            self._handle_callback_error("before_tool_call", event, exc)

    def _before_tool_call_inner(self, event: BeforeToolCallEvent) -> None:
        active_mode = self.mode
        if active_mode == REPEATED_CALL_GUARD_OFF:
            return
        tool_use = event.tool_use if isinstance(event.tool_use, Mapping) else {}
        tool_name, args = _resolve_effective_tool(tool_use)
        if not tool_name or _is_structured_output_call(event, tool_name):
            return

        parent_script_id = _script_parent_tool_use_id()
        if parent_script_id:
            with self._lock:
                self._record_script_parent_locked(parent_script_id)

        if event.cancel_tool:
            return

        resumed = False
        tool_use_id = tool_use.get("toolUseId")
        if isinstance(tool_use_id, str) and tool_use_id:
            with self._lock:
                resumed = self._paused.start(event)

        if is_wait_exempt_tool(tool_name, args) or is_status_check_exempt_tool(tool_name, args):
            return
        if resumed:
            return

        call_fp = compute_input_fingerprint(tool_name, args)
        should_refuse = False
        refusal_identical_count = 0
        logged_repeat_count = 0
        with self._lock:
            streak = self._streak
            if streak is not None and streak.call_fp == call_fp and streak.count >= REPEAT_WARNING_THRESHOLD:
                should_refuse = True
                refusal_identical_count = streak.count
                if active_mode == REPEATED_CALL_GUARD_ENFORCE:
                    streak.refusal_count += 1
                    logged_repeat_count = streak.count + streak.refusal_count
                else:
                    logged_repeat_count = streak.count + 1

        if not should_refuse:
            return

        task_id = _resolve_task_id(event)
        if active_mode == REPEATED_CALL_GUARD_ENFORCE:
            self.logger.warning(
                "[%s] event=repeated_call_guard_refused mode=%s task_id=%s tool_name=%s repeat_count=%s",
                self._agent_id,
                active_mode,
                task_id,
                tool_name,
                logged_repeat_count,
            )
            event.cancel_tool = _build_refusal_message(tool_name, refusal_identical_count)
        elif active_mode == REPEATED_CALL_GUARD_OBSERVE:
            self.logger.info(
                "[%s] event=repeated_call_guard_would_refuse mode=%s task_id=%s tool_name=%s repeat_count=%s",
                self._agent_id,
                active_mode,
                task_id,
                tool_name,
                logged_repeat_count,
            )

    def _after_tool_call_record(self, event: AfterToolCallEvent) -> None:
        try:
            self._after_tool_call_record_inner(event)
        except Exception as exc:
            self._handle_callback_error("after_tool_call_record", event, exc)

    def _after_tool_call_record_inner(self, event: AfterToolCallEvent) -> None:
        tool_use = event.tool_use if isinstance(event.tool_use, Mapping) else {}
        raw_tool_use_id = tool_use.get("toolUseId")
        tool_use_id = raw_tool_use_id if isinstance(raw_tool_use_id, str) else ""
        if tool_use_id:
            with self._lock:
                self._paused._finished(event)

        active_mode = self.mode
        if active_mode == REPEATED_CALL_GUARD_OFF:
            return
        tool_name, args = _resolve_effective_tool(tool_use)
        if not tool_name or _is_structured_output_call(event, tool_name):
            return

        parent_script_id = _script_parent_tool_use_id()
        with self._lock:
            if parent_script_id:
                self._record_script_parent_locked(parent_script_id)
            if tool_use_id and tool_use_id in self._script_parents_with_inner:
                # Outer run_tool_script already had its inner calls tracked directly.
                self._script_parents_with_inner.discard(tool_use_id)
                return

        # A call cancelled by a hook (this guard, access refusal, steering hold) did not execute
        # and must not reset an active streak.
        if getattr(event, "cancel_message", None):
            return

        if is_status_check_exempt_tool(tool_name, args):
            return

        if is_wait_exempt_tool(tool_name, args):
            result_status = event.result.get("status") if isinstance(event.result, Mapping) else None
            if getattr(event, "exception", None) is None and result_status != "error":
                with self._lock:
                    self._streak = None
            return

        call_fp = compute_input_fingerprint(tool_name, args)
        result_hash = compute_result_hash(event.result, tool_name=tool_name)

        emit_warn_log = False
        warn_count = 0
        with self._lock:
            streak = self._streak
            if streak is not None and streak.call_fp == call_fp and streak.result_hash == result_hash:
                streak.count += 1
                if streak.count >= REPEAT_WARNING_THRESHOLD:
                    warn_count = streak.count
                    if not streak.warned:
                        streak.warned = True
                        emit_warn_log = True
                    if active_mode == REPEATED_CALL_GUARD_ENFORCE and tool_use_id:
                        self._record_pending_warning_locked(
                            tool_use_id, _build_warning_message(tool_name, streak.count)
                        )
            else:
                self._streak = _CallStreak(
                    tool_name=tool_name,
                    call_fp=call_fp,
                    result_hash=result_hash,
                    count=1,
                )

        if emit_warn_log:
            task_id = _resolve_task_id(event)
            if active_mode == REPEATED_CALL_GUARD_ENFORCE:
                self.logger.warning(
                    "[%s] event=repeated_call_guard_warning mode=%s task_id=%s tool_name=%s repeat_count=%s",
                    self._agent_id,
                    active_mode,
                    task_id,
                    tool_name,
                    warn_count,
                )
            elif active_mode == REPEATED_CALL_GUARD_OBSERVE:
                self.logger.info(
                    "[%s] event=repeated_call_guard_would_warn mode=%s task_id=%s tool_name=%s repeat_count=%s",
                    self._agent_id,
                    active_mode,
                    task_id,
                    tool_name,
                    warn_count,
                )

    def _after_tool_call_warn(self, event: AfterToolCallEvent) -> None:
        try:
            self._after_tool_call_warn_inner(event)
        except Exception as exc:
            self._handle_callback_error("after_tool_call_warn", event, exc)

    def _after_tool_call_warn_inner(self, event: AfterToolCallEvent) -> None:
        if self.mode != REPEATED_CALL_GUARD_ENFORCE:
            return
        tool_use = event.tool_use if isinstance(event.tool_use, Mapping) else {}
        tool_use_id = str(tool_use.get("toolUseId") or "")
        if not tool_use_id:
            return
        with self._lock:
            warning_text = self._pending_warnings.pop(tool_use_id, None)
        if warning_text:
            event.result = _append_warning_block(event.result, warning_text)

    def _after_invocation(self, event: AfterInvocationEvent) -> None:
        try:
            self._after_invocation_inner(event)
        except Exception as exc:
            self._handle_callback_error("after_invocation", event, exc)

    def _after_invocation_inner(self, event: AfterInvocationEvent) -> None:
        with self._lock:
            self._paused._invocation_ended(event)
            if call_paused(event.result):
                return
            self._streak = None
            self._pending_warnings.clear()
            self._script_parents_with_inner.clear()

    def _record_pending_warning_locked(self, tool_use_id: str, message: str) -> None:
        if len(self._pending_warnings) >= _MAX_PENDING_TRACKED:
            self._pending_warnings.pop(next(iter(self._pending_warnings)))
        self._pending_warnings[tool_use_id] = message

    def _record_script_parent_locked(self, parent_id: str) -> None:
        if len(self._script_parents_with_inner) >= _MAX_PENDING_TRACKED:
            self._script_parents_with_inner.pop()
        self._script_parents_with_inner.add(parent_id)


__all__ = [
    "ACTION_SCOPED_STATUS_CHECK_EXEMPT_TOOLS",
    "ACTION_SCOPED_WAIT_EXEMPT_TOOLS",
    "IGNORED_JSON_RESULT_FIELDS",
    "IGNORED_TEXT_RESULT_PATTERNS",
    "REPEATED_CALL_GUARD_AFTER_RECORD_ORDER",
    "REPEATED_CALL_GUARD_AFTER_WARN_ORDER",
    "REPEATED_CALL_GUARD_BEFORE_TOOL_ORDER",
    "REPEAT_WARNING_THRESHOLD",
    "RepeatedCallGuardPlugin",
    "STATUS_CHECK_EXEMPT_TOOLS",
    "ToolJsonFieldException",
    "ToolTextPatternException",
    "WAIT_EXEMPT_TOOLS",
    "compute_result_hash",
    "find_unknown_exception_tools",
    "is_status_check_exempt_tool",
    "is_wait_exempt_tool",
]
