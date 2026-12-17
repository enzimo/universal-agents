"""Worker-side steering hold registry, outward-action classifier, and Strands hook plugin (Phase 4 Step 5).

Implements the worker side of ``11A.4`` intent-driven steering:

- **Per-session hold tracking (C04):** Holds on a worker task are keyed by
  ``(task_id, person_steering_id)`` (falling back to ``steer_id`` when no
  ``person_steering_id`` is present). A CG-1 ``extend_hold`` refresh frame carrying
  the same ``person_steering_id`` and a new ``steer_id`` extends ``local_deadline``
  without marking the hold as new, so the worker does **not** re-emit duplicate
  ``immediate`` or ``safe_point`` ``task.account`` frames.
- **Local deadline math (C13):** ``compute_local_hold_deadline`` honors the team's
  ``frame.expires_at`` plus ``steering_hold_margin_seconds`` whenever
  ``0 < (frame.expires_at - frame.issued_at) <= MAX_STEERING_HOLD_SECONDS + 60``,
  falling back to ``frame.issued_at + steering_hold_seconds + steering_hold_margin_seconds``.
- **Restart recovery (C05):** ``WorkerHoldRegistry.rebuild_holds_from_history``
  reconstructs open hold sessions from persisted ``task_steering_hold_applied`` /
  ``task_steering_release_applied`` / guidance / local-timeout history entries.
- **Cross-loop / cross-thread wakeups (C09):** Waiters register their
  ``(loop, asyncio.Event)`` or ``threading.Event`` under ``self._lock`` before
  releasing the lock and awaiting, and are woken via ``loop.call_soon_threadsafe``
  on release, guidance, ``task.stop``, or turn exit so no wake is ever lost.
- **Pre-access outward-action hold (zero spent one-time grants):**
  ``WorkerSteeringHoldPlugin`` runs ``BeforeToolCallEvent`` at order ``-100.0``
  (after ``CallToolHook`` at ``-200.0`` and strictly before ``AccessDecisionHook``
  at ``+inf``). Any outward or non-local tool call (classified through the real
  ``ToolCatalog``) is cancelled before access decisions run — both while actively
  held and during local-only timeout continuation — while local read-only tools
  and ``StructuredOutputTool`` remain allowed and any in-flight tool finishes
  untouched.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import logging
import threading
import weakref
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence, cast

from strands.hooks import (
    AfterToolCallEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    HookRegistry,
)
from strands.tools.structured_output.structured_output_tool import StructuredOutputTool

from access_catalog.catalog import (
    FUNCTION_BACKING_BROKER_TOOLS,
    ToolCatalog,
    load_catalog,
)
from custom_messages.contracts.access_v2 import AccessLevel
from custom_agents.pending_report_runtime import (
    CUSTODY_WINDOW_EXPIRED_HOLD_NOTE,
    get_pending_report_runtime,
    is_task_custody_window_expired,
)
from custom_agents.protocol1_delegation import (
    SHORT_TEXT_MAX,
    sanitize_action_type,
    sanitize_wire_tool_id,
)
from custom_agents.requester_waits import (
    GUIDANCE_ACCEPTED_EVENT,
    GUIDANCE_APPLIED_EVENT,
    GUIDANCE_TAKEN_EVENTS,
    STEERING_HOLD_APPLIED_EVENT,
    STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT,
    STEERING_RELEASE_APPLIED_EVENT,
    SYNTHETIC_REFUSAL_CLEAR_REASON,
)
from custom_messages.enums import TaskHistoryImportance, TaskHistoryType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.values import parse_timestamp
from custom_tools.runtime_context import bound_task_id
from custom_transport.protocol1.live import utc_now
from default_values import AGENT_DEFAULTS, MAX_STEERING_HOLD_SECONDS

DEFAULT_STEERING_HOLD_SECONDS: int = AGENT_DEFAULTS.steering_hold_seconds.value
DEFAULT_STEERING_HOLD_MARGIN_SECONDS: int = AGENT_DEFAULTS.steering_hold_margin_seconds.value

_LOGGER = logging.getLogger(__name__)

# Hook ordering:
# - CallToolHook rewrites call_tool at -200.0
# - WorkerSteeringHoldPlugin checks holds at -100.0 (before ON_REQUEST=-10, RuntimeSteering=0, AccessDecision=+inf)
# - AfterToolCallEvent clears in-flight tool tracking at +100.0
# - BeforeModelCallEvent emits safe_point account and awaits hold release at -150.0
WORKER_HOLD_BEFORE_TOOL_ORDER = -100.0
WORKER_HOLD_AFTER_TOOL_ORDER = 100.0
WORKER_HOLD_BEFORE_MODEL_ORDER = -150.0

def _is_synthetic_refusal_clear(details: Mapping[str, Any], steer_id: str) -> bool:
    return (
        str(details.get("reason") or "").strip() == SYNTHETIC_REFUSAL_CLEAR_REASON
        or steer_id.startswith("clear:")
    )


def extract_last_steering_seen_from_history(history: Sequence[Any]) -> Optional[str]:
    """Return the latest accepted/applied guidance or real release steer id from task history (F6)."""

    for entry in reversed(list(history or ())):
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        ev_name = str(details.get("event") or "")
        if ev_name in GUIDANCE_TAKEN_EVENTS:
            steering_payload = details.get("steering")
            candidate_sid = str(
                details.get("steering_id")
                or details.get("steer_id")
                or (
                    steering_payload.get("steering_id")
                    if isinstance(steering_payload, Mapping)
                    else ""
                )
                or ""
            ).strip()
            if candidate_sid:
                return candidate_sid
        elif ev_name == STEERING_RELEASE_APPLIED_EVENT:
            candidate_sid = str(details.get("steer_id") or details.get("steering_id") or "").strip()
            if candidate_sid and not _is_synthetic_refusal_clear(details, candidate_sid):
                return candidate_sid
    return None

HOLD_ENDED_WITHOUT_WORD_NOTE = (
    "Hold ended without word from the team lead; continuing local read-only work only "
    "while holding outward and state-changing actions until steering or release arrives."
)

# Function tool families that reach outside local read-only state even when their
# catalog entry is marked READ.
_OUTWARD_FN_TOOL_IDS = frozenset(
    {
        "fn:internet",
        "fn:execution_control",
        "fn:unregistered",
        "fn:delegation",
        "fn:messaging",
        "fn:tool_setup",
        "fn:agent_messaging",
        "fn:tool_scripts",
        "fn:wait",
        "fn:web_research",
    }
)

# The one fn:web_research function that only inspects an already-saved local artifact.
_LOCAL_ONLY_WEB_RESEARCH_FUNCTIONS = frozenset({"web_artifact_inspect"})

_MAX_HELD_ACTIONS_RECORDED = 32
_FALLBACK_REGISTRIES: weakref.WeakKeyDictionary[Any, WorkerHoldRegistry] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_REGISTRY_LOCK = threading.Lock()


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _parse_iso_opt(raw: Any) -> Optional[datetime]:
    if isinstance(raw, datetime):
        return _utc(raw)
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    try:
        return _utc(parse_timestamp(text))
    except Exception:  # noqa: BLE001
        pass
    try:
        return _utc(datetime.fromisoformat(text.replace("Z", "+00:00")))
    except Exception:  # noqa: BLE001
        return None


def compute_local_hold_deadline(
    *,
    issued_at: datetime,
    expires_at: Optional[datetime],
    steering_hold_seconds: int = DEFAULT_STEERING_HOLD_SECONDS,
    steering_hold_margin_seconds: int = DEFAULT_STEERING_HOLD_MARGIN_SECONDS,
) -> datetime:
    """Compute a worker's local hold expiry timestamp (C13).

    Uses ``frame.expires_at + steering_hold_margin_seconds`` when the frame carries a
    positive lifetime within ``MAX_STEERING_HOLD_SECONDS + 60`` seconds so the worker
    tracks the team's configured ``steering_hold_seconds`` automatically. Falls back to
    ``issued_at + steering_hold_seconds + steering_hold_margin_seconds`` otherwise.
    """

    issued_utc = _utc(issued_at)
    margin = max(1, int(steering_hold_margin_seconds))
    if expires_at is not None:
        expires_utc = _utc(expires_at)
        span_seconds = (expires_utc - issued_utc).total_seconds()
        if 0 < span_seconds <= MAX_STEERING_HOLD_SECONDS + 60:
            return expires_utc + timedelta(seconds=margin)
    hold_seconds = max(1, int(steering_hold_seconds))
    return issued_utc + timedelta(seconds=hold_seconds + margin)


def resolve_worker_hold_timing(agent: Any) -> tuple[int, int]:
    """Read ``(steering_hold_seconds, steering_hold_margin_seconds)`` from ``agent`` if configured."""

    hold_seconds: Optional[int] = None
    margin_seconds: Optional[int] = None
    candidates = [
        agent,
        getattr(agent, "team_settings", None),
        getattr(agent, "team_config", None),
        getattr(agent, "runtime_settings", None),
    ]
    for source in candidates:
        if source is None:
            continue
        if isinstance(source, Mapping):
            raw_hold = source.get("steering_hold_seconds")
            raw_margin = source.get("steering_hold_margin_seconds")
        else:
            raw_hold = getattr(source, "steering_hold_seconds", None)
            raw_margin = getattr(source, "steering_hold_margin_seconds", None)
        if hold_seconds is None and isinstance(raw_hold, int) and not isinstance(raw_hold, bool) and raw_hold >= 1:
            hold_seconds = raw_hold
        if margin_seconds is None and isinstance(raw_margin, int) and not isinstance(raw_margin, bool) and raw_margin >= 1:
            margin_seconds = raw_margin
    return (
        hold_seconds if hold_seconds is not None else DEFAULT_STEERING_HOLD_SECONDS,
        margin_seconds if margin_seconds is not None else DEFAULT_STEERING_HOLD_MARGIN_SECONDS,
    )


@functools.lru_cache(maxsize=1)
def _default_tool_catalog() -> ToolCatalog:
    return load_catalog()


def _agent_tool_catalog(agent: Any) -> ToolCatalog:
    for attr in ("tool_catalog", "_tool_catalog", "access_catalog"):
        candidate = getattr(agent, attr, None)
        if isinstance(candidate, ToolCatalog):
            return candidate
    access_service = getattr(agent, "access_service", None) or getattr(agent, "_access_service", None)
    if access_service is not None:
        cat = getattr(access_service, "catalog", None)
        if isinstance(cat, ToolCatalog):
            return cat
    return _default_tool_catalog()


def is_outward_or_non_local_tool(
    agent: Any,
    tool_name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    *,
    selected_tool: Any = None,
    _depth: int = 0,
) -> bool:
    """Return ``True`` when ``tool_name`` is outward, state-changing, or non-local.

    Local read-only function tools (such as ``file_read``, ``knowledge_search``,
    ``calculator``) and Strands' internal ``StructuredOutputTool`` return ``False``.
    Everything else (writes, code execution, web research, HTTP/CLI/MCP/broker tools,
    ``run_tool_script``, waits, and unregistered tools) fails closed to ``True``.
    """

    if isinstance(selected_tool, StructuredOutputTool):
        return False
    cleaned_name = str(tool_name or "").strip()
    if not cleaned_name:
        return True
    if cleaned_name == "run_tool_script":
        return True
    if cleaned_name == "call_tool":
        if _depth >= 1 or not isinstance(arguments, Mapping):
            return True
        inner_name = str(arguments.get("name") or "").strip()
        if not inner_name or inner_name == "call_tool":
            return True
        inner_inputs = arguments.get("inputs")
        return is_outward_or_non_local_tool(
            agent,
            inner_name,
            inner_inputs if isinstance(inner_inputs, Mapping) else None,
            _depth=_depth + 1,
        )
    if cleaned_name in FUNCTION_BACKING_BROKER_TOOLS:
        return True
    catalog = _agent_tool_catalog(agent)
    try:
        resolution = catalog.resolve_function(
            cleaned_name,
            dict(arguments) if isinstance(arguments, Mapping) else {},
        )
    except Exception:  # noqa: BLE001 - fail closed if catalog resolution fails
        return True
    if resolution.level is not AccessLevel.READ:
        return True
    if not resolution.tool_id.startswith("fn:"):
        return True
    if resolution.tool_id in _OUTWARD_FN_TOOL_IDS:
        if (
            resolution.tool_id == "fn:web_research"
            and cleaned_name in _LOCAL_ONLY_WEB_RESEARCH_FUNCTIONS
        ):
            return False
        return True
    return False


_CUSTODY_WINDOW_ALLOWED_LOCAL_TOOL_IDS = frozenset(
    {
        "fn:files",
        "fn:local_context",
        "fn:calculator",
        "fn:wait",
        "fn:long_wait",
        "fn:work_ledger",
        "fn:own_context",
        "fn:execution_plan",
        "fn:solution_variations",
        "fn:skills",
        "fn:tool_loading",
    }
)
_CUSTODY_WINDOW_SANDBOXED_CODE_TOOL_IDS = frozenset({"code:shell", "code:python"})
_CUSTODY_WINDOW_HELD_PYTHON_ACTIONS = frozenset({"install", "delete"})
_CUSTODY_WINDOW_ALLOWED_TASK_QUEUE_ACTIONS = frozenset({"pause", "resume"})


def is_custody_window_held_tool(
    agent: Any,
    tool_name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    *,
    selected_tool: Any = None,
    _depth: int = 0,
) -> bool:
    """Return ``True`` when ``tool_name`` must be held after custody-window expiry (Decision 51, C26, C30).

    Per 11A.10, after the custody window passes the holder keeps working locally (workspace
    reads/writes, sandboxed offline code with network access stripped by ``code_access``,
    local waits, assumption/ledger notes, and local pause/resume) while holding actions that
    reach outside the team or cannot be undone (broker/HTTP/CLI/MCP calls, publishing,
    external messaging, web research, unconfined code, package installs, tool-level deletes,
    ``control_task_queue(action='stop')``, and delegation).
    """

    if isinstance(selected_tool, StructuredOutputTool):
        return False
    cleaned_name = str(tool_name or "").strip()
    if not cleaned_name:
        return True
    if cleaned_name == "run_tool_script":
        return True
    if cleaned_name == "call_tool":
        if _depth >= 1 or not isinstance(arguments, Mapping):
            return True
        inner_name = str(arguments.get("name") or "").strip()
        if not inner_name or inner_name == "call_tool":
            return True
        inner_inputs = arguments.get("inputs")
        return is_custody_window_held_tool(
            agent,
            inner_name,
            inner_inputs if isinstance(inner_inputs, Mapping) else None,
            _depth=_depth + 1,
        )
    if cleaned_name in FUNCTION_BACKING_BROKER_TOOLS:
        return True
    catalog = _agent_tool_catalog(agent)
    args_dict = dict(arguments) if isinstance(arguments, Mapping) else {}
    try:
        resolution = catalog.resolve_function(cleaned_name, args_dict)
    except Exception:  # noqa: BLE001 - fail closed if catalog resolution fails
        return True
    if resolution.level is AccessLevel.FULL:
        return True
    if resolution.tool_id == "fn:task_queue":
        if cleaned_name == "list_task_queue":
            return False
        if cleaned_name == "control_task_queue":
            action = str(args_dict.get("action") or "").strip().lower()
            return action not in _CUSTODY_WINDOW_ALLOWED_TASK_QUEUE_ACTIONS
        return True
    if resolution.tool_id in _CUSTODY_WINDOW_SANDBOXED_CODE_TOOL_IDS:
        from custom_tools.call_arg_rules import parse_bool_arg
        from runtime_settings.security import security_layer_mode as _security_layer_mode
        from runtime_settings.security import SECURITY_LAYER_MODE_OPENSHELL

        if parse_bool_arg(args_dict.get("unconfined"), default=False):
            return True
        # OpenShell sandboxes do not take per-call grants.network=False, so hold sandboxed code
        # tools in OpenShell mode while the custody window is expired to prevent outward network access.
        if _security_layer_mode() == SECURITY_LAYER_MODE_OPENSHELL:
            return True
        if resolution.tool_id == "code:python":
            action = str(args_dict.get("action") or "").strip().lower()
            if action in _CUSTODY_WINDOW_HELD_PYTHON_ACTIONS:
                return True
        return False
    if resolution.tool_id in _CUSTODY_WINDOW_ALLOWED_LOCAL_TOOL_IDS:
        if "delete" in cleaned_name.lower() or "remove" in cleaned_name.lower():
            return True
        return False
    if not is_outward_or_non_local_tool(
        agent,
        cleaned_name,
        arguments,
        selected_tool=selected_tool,
        _depth=_depth,
    ):
        return False
    return True


def _wire_tool_id_for_name(agent: Any, tool_name: str) -> str:
    cleaned = str(tool_name or "").strip()
    if not cleaned:
        return "fn:tool"
    try:
        catalog = _agent_tool_catalog(agent)
        resolution = catalog.resolve_function(cleaned, {})
        if resolution.tool_id != "fn:unregistered":
            return sanitize_wire_tool_id(resolution.tool_id)
    except Exception:  # noqa: BLE001
        pass
    return sanitize_wire_tool_id(cleaned)


@dataclass
class ActiveHoldSession:
    """In-memory state for one active or locally-timed-out steering hold session on a task."""

    task_id: str
    session_key: str
    person_steering_id: Optional[str]
    initial_steer_id: str
    frame_issued_at: datetime
    frame_expires_at: Optional[datetime]
    local_deadline: datetime
    hold_steer_ids: list[str] = field(default_factory=list)
    timed_out_locally: bool = False
    timeout_notified: bool = False
    immediate_account_sent: bool = False
    safe_point_account_sent: bool = False


class WorkerHoldRegistry:
    """Thread-safe, cross-event-loop registry of worker steering holds (C04, C05, C09, C13)."""

    def __init__(self, *, clock: Callable[[], datetime] = utc_now) -> None:
        self._clock = clock
        self._lock = threading.RLock()
        self._sessions: dict[str, dict[str, ActiveHoldSession]] = {}
        self._closed_sessions: dict[str, set[str]] = {}
        self._stopped_tasks: set[str] = set()
        self._active_turns: set[str] = set()
        self._tools_in_progress: dict[str, dict[str, tuple[str, bool]]] = {}
        self._held_actions: dict[str, list[dict[str, Any]]] = {}
        self._account_sequences: dict[str, int] = {}
        self._progress_sequences: dict[str, int] = {}
        self._last_steering_seen: dict[str, str] = {}
        self._deadline_handles: dict[str, list[asyncio.TimerHandle]] = {}
        self._background_tasks: set[asyncio.Task[Any]] = set()
        self._sync_waiters: dict[str, set[threading.Event]] = {}
        self._async_waiters: dict[str, set[tuple[asyncio.AbstractEventLoop, asyncio.Event]]] = {}

    def track_background_task(self, task: asyncio.Task[Any]) -> None:
        """Hold a strong reference to a fire-and-forget hold task until it completes (C37)."""

        with self._lock:
            self._background_tasks.add(task)

        def _discard(done_task: asyncio.Task[Any]) -> None:
            with self._lock:
                self._background_tasks.discard(done_task)

        task.add_done_callback(_discard)

    def _cancel_deadline_handles_locked(self, task_id: str) -> None:
        handles = self._deadline_handles.pop(task_id, None)
        if not handles:
            return
        for handle in handles:
            with contextlib.suppress(Exception):
                handle.cancel()

    def register_deadline_handle(self, task_id: str, handle: asyncio.TimerHandle) -> None:
        with self._lock:
            self._deadline_handles.setdefault(task_id, []).append(handle)

    def is_session_closed(self, task_id: str, person_steering_id: Optional[str]) -> bool:
        """Whether ``person_steering_id`` was already released or guided on ``task_id`` (C27)."""

        cleaned = str(person_steering_id or "").strip()
        if not cleaned:
            return False
        with self._lock:
            return cleaned in self._closed_sessions.get(task_id, ())

    def mark_session_closed(self, task_id: str, person_steering_id: Optional[str]) -> None:
        """Remember ``person_steering_id`` as closed on ``task_id`` so late refresh holds are ignored (C27)."""

        cleaned = str(person_steering_id or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._closed_sessions.setdefault(task_id, set()).add(cleaned)

    @staticmethod
    def _session_key(person_steering_id: Optional[str], steer_id: str) -> str:
        cleaned = str(person_steering_id or "").strip()
        return cleaned if cleaned else str(steer_id).strip()

    def _wake_waiters_locked(self, task_id: str) -> None:
        for sync_ev in list(self._sync_waiters.get(task_id, ())):
            sync_ev.set()
        for loop, async_ev in list(self._async_waiters.get(task_id, ())):
            with contextlib.suppress(RuntimeError):
                if not loop.is_closed():
                    loop.call_soon_threadsafe(async_ev.set)

    def _refresh_deadlines_locked(self, task_id: str) -> list[ActiveHoldSession]:
        sessions = self._sessions.get(task_id)
        if not sessions:
            return []
        now = _utc(self._clock())
        newly_timed_out: list[ActiveHoldSession] = []
        for session in sessions.values():
            if not session.timed_out_locally and now >= session.local_deadline:
                session.timed_out_locally = True
                newly_timed_out.append(session)
        if newly_timed_out:
            self._wake_waiters_locked(task_id)
        return newly_timed_out

    def apply_hold(
        self,
        *,
        task_id: str,
        steer_id: str,
        issued_at: datetime,
        expires_at: Optional[datetime] = None,
        person_steering_id: Optional[str] = None,
        steering_hold_seconds: int = DEFAULT_STEERING_HOLD_SECONDS,
        steering_hold_margin_seconds: int = DEFAULT_STEERING_HOLD_MARGIN_SECONDS,
        explicit_deadline: Optional[datetime] = None,
    ) -> tuple[Optional[ActiveHoldSession], bool]:
        """Record a new hold or extend an existing session's deadline (C04, C13, C27).

        Returns ``(session, is_new_hold)``. A CG-1 extension refresh carrying the same
        ``person_steering_id`` returns ``is_new_hold=False`` so callers never emit
        duplicate ``immediate`` or ``safe_point`` ``task.account`` frames. If
        ``person_steering_id`` was already closed by an earlier release or guidance
        (C27), returns ``(None, False)`` without re-holding the task.
        """

        cleaned_ps = str(person_steering_id or "").strip() or None
        cleaned_steer = str(steer_id).strip()
        session_key = self._session_key(cleaned_ps, cleaned_steer)
        issued_utc = _utc(issued_at)
        expires_utc = _utc(expires_at) if expires_at is not None else None
        deadline = (
            _utc(explicit_deadline)
            if explicit_deadline is not None
            else compute_local_hold_deadline(
                issued_at=issued_utc,
                expires_at=expires_utc,
                steering_hold_seconds=steering_hold_seconds,
                steering_hold_margin_seconds=steering_hold_margin_seconds,
            )
        )
        with self._lock:
            if cleaned_ps is not None and cleaned_ps in self._closed_sessions.get(task_id, ()):
                return None, False
            task_sessions = self._sessions.setdefault(task_id, {})
            existing = task_sessions.get(session_key)
            if existing is not None:
                if cleaned_steer not in existing.hold_steer_ids:
                    existing.hold_steer_ids.append(cleaned_steer)
                if deadline > existing.local_deadline:
                    existing.local_deadline = deadline
                    if expires_utc is not None:
                        existing.frame_expires_at = expires_utc
                    if existing.local_deadline > _utc(self._clock()):
                        existing.timed_out_locally = False
                        existing.timeout_notified = False
                return existing, False
            session = ActiveHoldSession(
                task_id=task_id,
                session_key=session_key,
                person_steering_id=cleaned_ps,
                initial_steer_id=cleaned_steer,
                frame_issued_at=issued_utc,
                frame_expires_at=expires_utc,
                local_deadline=deadline,
                hold_steer_ids=[cleaned_steer],
            )
            if _utc(self._clock()) >= session.local_deadline:
                session.timed_out_locally = True
            task_sessions[session_key] = session
            return session, True

    def has_matching_hold(
        self,
        task_id: str,
        *,
        person_steering_id: Optional[str] = None,
        steer_id: Optional[str] = None,
        match_all_if_unspecified: bool = False,
    ) -> bool:
        """Return whether ``task_id`` currently holds a session matching the selector without clearing it (F1)."""

        cleaned_ps = str(person_steering_id or "").strip() or None
        cleaned_steer = str(steer_id or "").strip() or None
        with self._lock:
            task_sessions = self._sessions.get(task_id)
            if not task_sessions:
                return False
            if cleaned_ps is not None:
                return any(
                    key == cleaned_ps or sess.person_steering_id == cleaned_ps
                    for key, sess in task_sessions.items()
                )
            if match_all_if_unspecified:
                return bool(task_sessions)
            if cleaned_steer is not None:
                return any(
                    key == cleaned_steer or cleaned_steer in sess.hold_steer_ids
                    for key, sess in task_sessions.items()
                )
            return False

    def clear_hold(
        self,
        task_id: str,
        *,
        person_steering_id: Optional[str] = None,
        steer_id: Optional[str] = None,
        clear_all_if_unspecified: bool = False,
        mark_closed: bool = True,
    ) -> list[ActiveHoldSession]:
        """Clear matching hold session(s) on ``task_id``, remember closed sessions (C27), and wake waiters (C04, C09)."""

        cleaned_ps = str(person_steering_id or "").strip() or None
        cleaned_steer = str(steer_id or "").strip() or None
        with self._lock:
            if mark_closed and cleaned_ps is not None:
                self._closed_sessions.setdefault(task_id, set()).add(cleaned_ps)
            task_sessions = self._sessions.get(task_id)
            if not task_sessions:
                return []
            removed: list[ActiveHoldSession] = []
            if cleaned_ps is not None:
                keys = [
                    key
                    for key, sess in task_sessions.items()
                    if key == cleaned_ps or sess.person_steering_id == cleaned_ps
                ]
                for key in keys:
                    removed.append(task_sessions.pop(key))
            elif clear_all_if_unspecified:
                removed = list(task_sessions.values())
                task_sessions.clear()
            elif cleaned_steer is not None:
                keys = [
                    key
                    for key, sess in task_sessions.items()
                    if key == cleaned_steer or cleaned_steer in sess.hold_steer_ids
                ]
                for key in keys:
                    removed.append(task_sessions.pop(key))
            if mark_closed:
                for sess in removed:
                    if sess.person_steering_id:
                        self._closed_sessions.setdefault(task_id, set()).add(
                            sess.person_steering_id
                        )
            if not task_sessions:
                self._sessions.pop(task_id, None)
                self._held_actions.pop(task_id, None)
                self._cancel_deadline_handles_locked(task_id)
            if removed:
                self._wake_waiters_locked(task_id)
            return removed

    def clear_all_for_task(self, task_id: str) -> None:
        """Drop all per-task state on terminalization/archive and wake any waiters (C28)."""

        with self._lock:
            self._sessions.pop(task_id, None)
            self._closed_sessions.pop(task_id, None)
            self._tools_in_progress.pop(task_id, None)
            self._held_actions.pop(task_id, None)
            self._active_turns.discard(task_id)
            self._stopped_tasks.discard(task_id)
            self._account_sequences.pop(task_id, None)
            self._progress_sequences.pop(task_id, None)
            self._last_steering_seen.pop(task_id, None)
            self._cancel_deadline_handles_locked(task_id)
            self._wake_waiters_locked(task_id)

    def mark_stopped(self, task_id: str) -> None:
        """Mark ``task_id`` stopped, clear holds, and wake any safe-point wait immediately (C09)."""

        with self._lock:
            self._stopped_tasks.add(task_id)
            self._sessions.pop(task_id, None)
            self._held_actions.pop(task_id, None)
            self._wake_waiters_locked(task_id)

    def is_stopped(self, task_id: str) -> bool:
        with self._lock:
            return task_id in self._stopped_tasks

    def mark_turn_active(self, task_id: str) -> None:
        with self._lock:
            self._active_turns.add(task_id)

    def mark_turn_inactive(self, task_id: str) -> None:
        with self._lock:
            self._active_turns.discard(task_id)

    def mark_turn_ended(self, task_id: str) -> None:
        """Mark a turn ended, drop any interrupted in-flight tool entries, and wake waiters (C09, F8)."""

        with self._lock:
            self._active_turns.discard(task_id)
            self._tools_in_progress.pop(task_id, None)
            self._wake_waiters_locked(task_id)

    def is_turn_active(self, task_id: str) -> bool:
        with self._lock:
            return task_id in self._active_turns

    def active_sessions(self, task_id: str) -> list[ActiveHoldSession]:
        with self._lock:
            if task_id in self._stopped_tasks:
                return []
            self._refresh_deadlines_locked(task_id)
            sessions = self._sessions.get(task_id)
            if not sessions:
                return []
            return [s for s in sessions.values() if not s.timed_out_locally]

    def all_sessions(self, task_id: str) -> list[ActiveHoldSession]:
        with self._lock:
            if task_id in self._stopped_tasks:
                return []
            self._refresh_deadlines_locked(task_id)
            sessions = self._sessions.get(task_id)
            if not sessions:
                return []
            return list(sessions.values())

    def is_actively_held(self, task_id: str) -> bool:
        return bool(self.active_sessions(task_id))

    def is_timed_out_locally(self, task_id: str) -> bool:
        with self._lock:
            if task_id in self._stopped_tasks:
                return False
            self._refresh_deadlines_locked(task_id)
            sessions = self._sessions.get(task_id)
            if not sessions:
                return False
            return any(s.timed_out_locally for s in sessions.values()) and not any(
                not s.timed_out_locally for s in sessions.values()
            )

    def should_hold_outward_actions(self, task_id: str) -> bool:
        """True both while actively held AND after local timeout until release/guidance/stop."""

        return bool(self.all_sessions(task_id))

    def consume_unnotified_local_timeouts(self, task_id: str) -> list[ActiveHoldSession]:
        with self._lock:
            if task_id in self._stopped_tasks:
                return []
            self._refresh_deadlines_locked(task_id)
            sessions = self._sessions.get(task_id)
            if not sessions:
                return []
            unnotified = [
                s for s in sessions.values() if s.timed_out_locally and not s.timeout_notified
            ]
            for s in unnotified:
                s.timeout_notified = True
            return unnotified

    def begin_tool(
        self,
        task_id: str,
        call_key: str,
        tool_name: str,
        *,
        outward: bool = False,
    ) -> None:
        with self._lock:
            self._tools_in_progress.setdefault(task_id, {})[call_key] = (
                str(tool_name),
                bool(outward),
            )

    def end_tool(self, task_id: str, call_key: str) -> None:
        with self._lock:
            bucket = self._tools_in_progress.get(task_id)
            if bucket is None:
                return
            bucket.pop(call_key, None)
            if not bucket:
                self._tools_in_progress.pop(task_id, None)

    def tools_in_progress(self, task_id: str) -> list[str]:
        with self._lock:
            bucket = self._tools_in_progress.get(task_id)
            if not bucket:
                return []
            return [name for name, _outward in bucket.values()]

    def in_flight_outward_actions(self, task_id: str) -> list[dict[str, Any]]:
        """Return in-flight outward tool calls formatted as ``held_actions`` with ``state='outcome_unknown'`` (F9)."""

        with self._lock:
            bucket = self._tools_in_progress.get(task_id)
            if not bucket:
                return []
            actions: list[dict[str, Any]] = []
            for call_key, (tool_name, is_outward) in bucket.items():
                if not is_outward:
                    continue
                actions.append(
                    {
                        "action_id": call_key,
                        "action_type": sanitize_action_type(tool_name),
                        "state": "outcome_unknown",
                        "summary": f"In-flight outward tool call '{tool_name}' when steering hold arrived."[
                            :SHORT_TEXT_MAX
                        ],
                    }
                )
            return actions

    def record_held_action(
        self,
        task_id: str,
        *,
        action_id: str,
        action_type: str,
        summary: str,
    ) -> dict[str, Any]:
        entry = {
            "action_id": action_id,
            "action_type": sanitize_action_type(action_type),
            "state": "held",
            "summary": summary[:SHORT_TEXT_MAX],
        }
        with self._lock:
            bucket = self._held_actions.setdefault(task_id, [])
            if not any(existing.get("action_id") == action_id for existing in bucket):
                bucket.append(entry)
                if len(bucket) > _MAX_HELD_ACTIONS_RECORDED:
                    del bucket[:-_MAX_HELD_ACTIONS_RECORDED]
            return entry

    def held_actions(self, task_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._held_actions.get(task_id, ())]

    def next_account_sequence(self, task_id: str) -> int:
        with self._lock:
            seq = self._account_sequences.get(task_id, 0) + 1
            self._account_sequences[task_id] = seq
            return seq

    def next_progress_sequence(self, task_id: str) -> int:
        with self._lock:
            seq = self._progress_sequences.get(task_id, 0) + 1
            self._progress_sequences[task_id] = seq
            return seq

    def record_steering_seen(self, task_id: str, steer_id: str) -> None:
        cleaned = str(steer_id or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._last_steering_seen[task_id] = cleaned

    def last_steering_seen(self, task_id: str) -> Optional[str]:
        with self._lock:
            return self._last_steering_seen.get(task_id)

    def sessions_needing_immediate_account(self, task_id: str) -> list[ActiveHoldSession]:
        with self._lock:
            if task_id in self._stopped_tasks:
                return []
            return [
                s
                for s in self._sessions.get(task_id, {}).values()
                if not s.immediate_account_sent
            ]

    def mark_immediate_account_sent(self, task_id: str, session_key: str) -> None:
        with self._lock:
            sess = self._sessions.get(task_id, {}).get(session_key)
            if sess is not None:
                sess.immediate_account_sent = True

    def sessions_needing_safe_point_account(self, task_id: str) -> list[ActiveHoldSession]:
        with self._lock:
            if task_id in self._stopped_tasks:
                return []
            return [
                s
                for s in self._sessions.get(task_id, {}).values()
                if not s.safe_point_account_sent
            ]

    def mark_safe_point_account_sent(self, task_id: str, session_key: str) -> None:
        with self._lock:
            sess = self._sessions.get(task_id, {}).get(session_key)
            if sess is not None:
                sess.safe_point_account_sent = True

    async def wait_while_held(
        self,
        task_id: str,
        *,
        poll_stop: Optional[Callable[[], bool]] = None,
        max_poll_interval: float = 0.5,
    ) -> str:
        """Await release, guidance, stop, or local hold timeout without losing wakeups (C09).

        Returns one of ``"released"``, ``"timed_out"``, or ``"stopped"``.
        """

        loop = asyncio.get_running_loop()
        while True:
            event = asyncio.Event()
            with self._lock:
                self._refresh_deadlines_locked(task_id)
                if task_id in self._stopped_tasks or (poll_stop is not None and poll_stop()):
                    return "stopped"
                sessions = list(self._sessions.get(task_id, {}).values())
                if not sessions:
                    return "released"
                active = [s for s in sessions if not s.timed_out_locally]
                if not active:
                    return "timed_out"
                earliest_deadline = min(s.local_deadline for s in active)
                remaining = (earliest_deadline - _utc(self._clock())).total_seconds()
                if remaining <= 0:
                    self._refresh_deadlines_locked(task_id)
                    continue
                # Register under lock BEFORE releasing lock so a concurrent release/stop
                # from another thread or event loop cannot fire in the gap (C09).
                waiter = (loop, event)
                self._async_waiters.setdefault(task_id, set()).add(waiter)
            try:
                timeout = remaining
                if poll_stop is not None or self._clock is not utc_now:
                    timeout = min(remaining, max(0.01, float(max_poll_interval)))
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(event.wait(), timeout=timeout)
            finally:
                with self._lock:
                    waiters = self._async_waiters.get(task_id)
                    if waiters is not None:
                        waiters.discard(waiter)
                        if not waiters:
                            self._async_waiters.pop(task_id, None)

    def wait_while_held_sync(
        self,
        task_id: str,
        *,
        poll_stop: Optional[Callable[[], bool]] = None,
        max_poll_interval: float = 0.5,
    ) -> str:
        """Synchronous twin of ``wait_while_held`` for non-async callers / worker threads (C09)."""

        while True:
            event = threading.Event()
            with self._lock:
                self._refresh_deadlines_locked(task_id)
                if task_id in self._stopped_tasks or (poll_stop is not None and poll_stop()):
                    return "stopped"
                sessions = list(self._sessions.get(task_id, {}).values())
                if not sessions:
                    return "released"
                active = [s for s in sessions if not s.timed_out_locally]
                if not active:
                    return "timed_out"
                earliest_deadline = min(s.local_deadline for s in active)
                remaining = (earliest_deadline - _utc(self._clock())).total_seconds()
                if remaining <= 0:
                    self._refresh_deadlines_locked(task_id)
                    continue
                self._sync_waiters.setdefault(task_id, set()).add(event)
            try:
                timeout = remaining
                if poll_stop is not None or self._clock is not utc_now:
                    timeout = min(remaining, max(0.01, float(max_poll_interval)))
                event.wait(timeout=timeout)
            finally:
                with self._lock:
                    waiters = self._sync_waiters.get(task_id)
                    if waiters is not None:
                        waiters.discard(event)
                        if not waiters:
                            self._sync_waiters.pop(task_id, None)

    def rebuild_holds_from_history(
        self,
        *,
        task_id: str,
        history: Sequence[Any],
        steering_hold_seconds: int = DEFAULT_STEERING_HOLD_SECONDS,
        steering_hold_margin_seconds: int = DEFAULT_STEERING_HOLD_MARGIN_SECONDS,
    ) -> list[ActiveHoldSession]:
        """Reconstruct open hold sessions from persisted task execution history on restart (C05)."""

        with self._lock:
            self._sessions.pop(task_id, None)
            self._closed_sessions.pop(task_id, None)
            self._held_actions.pop(task_id, None)
            for entry in history or ():
                details = getattr(entry, "details", None)
                if not isinstance(details, Mapping):
                    continue
                event_name = details.get("event")
                if event_name == STEERING_HOLD_APPLIED_EVENT:
                    steer_id = str(details.get("steer_id") or "").strip()
                    if not steer_id:
                        continue
                    person_steering_id = str(details.get("person_steering_id") or "").strip() or None
                    issued_at = (
                        _parse_iso_opt(details.get("frame_issued_at"))
                        or _parse_iso_opt(getattr(entry, "timestamp", None))
                        or _utc(self._clock())
                    )
                    expires_at = _parse_iso_opt(details.get("frame_expires_at"))
                    explicit_deadline = _parse_iso_opt(details.get("deadline_utc"))
                    session, _ = self.apply_hold(
                        task_id=task_id,
                        steer_id=steer_id,
                        issued_at=issued_at,
                        expires_at=expires_at,
                        person_steering_id=person_steering_id,
                        steering_hold_seconds=steering_hold_seconds,
                        steering_hold_margin_seconds=steering_hold_margin_seconds,
                        explicit_deadline=explicit_deadline,
                    )
                    if session is not None:
                        # Immediate account was already sent before restart (or is idempotent in outbox).
                        session.immediate_account_sent = True
                elif event_name == STEERING_RELEASE_APPLIED_EVENT:
                    ps_id = str(details.get("person_steering_id") or "").strip() or None
                    rel_steer_id = str(details.get("steer_id") or "").strip() or None
                    self.clear_hold(
                        task_id,
                        person_steering_id=ps_id,
                        steer_id=rel_steer_id,
                        clear_all_if_unspecified=ps_id is None,
                    )
                elif event_name in GUIDANCE_TAKEN_EVENTS:
                    steering_payload = details.get("steering")
                    ps_id = str(
                        details.get("person_steering_id")
                        or (
                            steering_payload.get("person_steering_id")
                            if isinstance(steering_payload, Mapping)
                            else ""
                        )
                        or ""
                    ).strip() or None
                    if ps_id is not None:
                        self.clear_hold(task_id, person_steering_id=ps_id)
                elif event_name == STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT:
                    ps_id = str(details.get("person_steering_id") or "").strip() or None
                    to_steer_id = str(details.get("steer_id") or "").strip() or None
                    key = self._session_key(ps_id, to_steer_id or "")
                    sess = self._sessions.get(task_id, {}).get(key)
                    if sess is not None:
                        sess.timed_out_locally = True
                        sess.timeout_notified = True
            restored_seen = extract_last_steering_seen_from_history(history)
            if restored_seen:
                self._last_steering_seen[task_id] = restored_seen
            self._refresh_deadlines_locked(task_id)
            return self.all_sessions(task_id)


def _clock_for_agent(agent: Any) -> Callable[[], datetime]:
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    bridge_clock = getattr(bridge, "_clock", None) if bridge is not None else None
    if callable(bridge_clock):
        return cast(Callable[[], datetime], bridge_clock)
    return utc_now


def get_worker_hold_registry(agent: Any) -> WorkerHoldRegistry:
    """Return the per-agent ``WorkerHoldRegistry``, creating it on first use."""

    existing = getattr(agent, "_worker_hold_registry", None)
    if isinstance(existing, WorkerHoldRegistry):
        if existing._clock is utc_now:
            agent_clock = _clock_for_agent(agent)
            if agent_clock is not utc_now:
                existing._clock = agent_clock
        return existing
    with _FALLBACK_REGISTRY_LOCK:
        existing = getattr(agent, "_worker_hold_registry", None)
        if isinstance(existing, WorkerHoldRegistry):
            return existing
        try:
            cached = _FALLBACK_REGISTRIES.get(agent)
        except TypeError:
            cached = None
        if cached is not None:
            if cached._clock is utc_now:
                agent_clock = _clock_for_agent(agent)
                if agent_clock is not utc_now:
                    cached._clock = agent_clock
            return cached
        registry = WorkerHoldRegistry(clock=_clock_for_agent(agent))
        try:
            setattr(agent, "_worker_hold_registry", registry)
            return registry
        except Exception:  # noqa: BLE001 - Pydantic BaseModel without PrivateAttr declared yet
            try:
                _FALLBACK_REGISTRIES[agent] = registry
            except TypeError:
                pass
            return registry


async def _run_tm_op(task_manager: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    ops_runtime = getattr(task_manager, "operations_runtime", None)
    run_op = getattr(ops_runtime, "run", None)
    if callable(run_op):
        inside = getattr(ops_runtime, "inside_operation", None)
        if not (callable(inside) and inside()):
            return await run_op(fn, *args, **kwargs)
    return fn(*args, **kwargs)


def _reply_target_for_task(task_info: Any) -> tuple[str, str]:
    from custom_agents.protocol1_custody_runtime import _reply_target_from_task_info

    return _reply_target_from_task_info(task_info)


def _current_step_summary(task_info: Any) -> Optional[str]:
    task = getattr(task_info, "task", None)
    history = getattr(task, "execution_history", None) or ()
    for entry in reversed(history):
        summary = str(getattr(entry, "summary", "") or "").strip()
        if summary:
            return summary[:SHORT_TEXT_MAX]
    problem = str(getattr(task, "problem_statement", "") or "").strip()
    if problem:
        return problem[:SHORT_TEXT_MAX]
    return None


async def send_worker_task_account_best_effort(
    agent: Any,
    *,
    task_info: Any,
    session: ActiveHoldSession,
    stage_type: str,
    note: Optional[str] = None,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Emit a Protocol 1 ``task.account`` (``immediate`` or ``safe_point``) best-effort for a held subtask.

    Only sends when the task has an agent requester (C25: ``reply_target == "agent"``).
    Failures are logged and never interrupt hold handling.
    """

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None or not callable(getattr(bridge, "send_task_account", None)):
        return False
    reply_target, reply_id = _reply_target_for_task(task_info)
    if reply_target != "agent" or not reply_id.strip():
        return False
    registry = get_worker_hold_registry(agent)
    task_id = task_info.task.task_id
    sequence = registry.next_account_sequence(task_id)
    try:
        if stage_type == "immediate":
            tools = [
                _wire_tool_id_for_name(agent, name)
                for name in registry.tools_in_progress(task_id)
            ]
            combined_actions = list(registry.held_actions(task_id))
            seen_action_ids = {str(a.get("action_id") or "") for a in combined_actions}
            for inflight in registry.in_flight_outward_actions(task_id):
                aid = str(inflight.get("action_id") or "")
                if aid and aid not in seen_action_ids:
                    seen_action_ids.add(aid)
                    combined_actions.append(inflight)
            await bridge.send_task_account(
                task_id=task_id,
                steer_id=session.initial_steer_id,
                sequence=sequence,
                stage_type="immediate",
                reply_target="agent",
                reply_id=reply_id,
                current_step=_current_step_summary(task_info),
                tools_in_progress=tools,
                held_actions=combined_actions,
            )
            registry.mark_immediate_account_sent(task_id, session.session_key)
        else:
            resolved_note = (note or "").strip() or (
                "Paused at safe point before next model step; outward actions held."
            )
            await bridge.send_task_account(
                task_id=task_id,
                steer_id=session.initial_steer_id,
                sequence=sequence,
                stage_type="safe_point",
                reply_target="agent",
                reply_id=reply_id,
                note=resolved_note,
            )
            registry.mark_safe_point_account_sent(task_id, session.session_key)
        return True
    except Exception:  # noqa: BLE001 - best-effort control-plane accounting
        logger.warning(
            "Failed to send worker task.account frame; continuing hold enforcement. "
            "event=worker_task_account_send_failed agent_id=%s task_id=%s steer_id=%s stage=%s",
            getattr(agent, "id", "-"),
            task_id,
            session.initial_steer_id,
            stage_type,
            exc_info=True,
        )
        return False


async def send_steering_seen_progress_best_effort(
    agent: Any,
    *,
    task_info: Any,
    steer_id: str,
    state: str = "working",
    summary: Optional[str] = None,
    logger: logging.Logger = _LOGGER,
) -> bool:
    """Emit a Protocol 1 ``task.progress`` carrying ``steering_seen`` best-effort (C02, C07)."""

    cleaned_steer = str(steer_id or "").strip()
    if not cleaned_steer:
        return False
    task_id = task_info.task.task_id
    registry = get_worker_hold_registry(agent)
    registry.record_steering_seen(task_id, cleaned_steer)
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None or not callable(getattr(bridge, "send_task_progress", None)):
        return False
    custody_token = int(getattr(task_info, "custody_token", 0) or 0)
    reply_target, reply_id = _reply_target_for_task(task_info)
    row = None
    from custom_agents.protocol1_control_work import get_team_custody_repository

    team_id = str(getattr(agent, "team_id", "") or "").strip()
    repo = get_team_custody_repository(agent)
    if repo is not None and team_id:
        try:
            row = await asyncio.to_thread(repo.get, team_id, task_id)
        except Exception:  # noqa: BLE001
            row = None
    if custody_token < 1 and row is not None and isinstance(row.custody_token, int) and row.custody_token >= 1:
        custody_token = row.custody_token
    if row is not None:
        row_rt = str(getattr(row, "requester_target", "") or "").strip()
        row_rid = str(getattr(row, "requester_id", "") or "").strip()
        if row_rt in {"agent", "edge"} and row_rid:
            reply_target, reply_id = row_rt, row_rid
    if custody_token < 1:
        return False
    # C25: Allocate from the single durable per-task WorkLedger progress sequence when available
    # so periodic checkpoints and steering_seen receipts never collide or regress across restarts.
    sequence: Optional[int] = None
    from custom_agents.work_ledger import work_ledger_for_agent

    ledger = work_ledger_for_agent(agent)
    if ledger is not None and ledger.get_task(task_id) is not None:
        try:
            sequence = ledger.allocate_progress_sequence(
                task_id,
                custody_token=custody_token,
            )
        except Exception:  # noqa: BLE001 - fall back to in-memory counter if task disappeared
            sequence = None
    if sequence is None:
        sequence = registry.next_progress_sequence(task_id)
    try:
        await bridge.send_task_progress(
            task_id=task_id,
            custody_token=custody_token,
            sequence=sequence,
            state=state,
            reply_target=reply_target,
            reply_id=reply_id,
            summary=summary or "Steering received",
            steering_seen=cleaned_steer,
        )
        return True
    except Exception:  # noqa: BLE001 - best-effort receipt
        logger.warning(
            "Failed to send steering_seen task.progress receipt. "
            "event=worker_steering_seen_progress_failed agent_id=%s task_id=%s steer_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            cleaned_steer,
            exc_info=True,
        )
        return False


async def record_local_hold_timeout_history(
    agent: Any,
    *,
    task_id: str,
    sessions: Sequence[ActiveHoldSession],
    logger: logging.Logger = _LOGGER,
) -> None:
    """Persist ``task_steering_hold_timed_out_locally`` history entries best-effort (C05)."""

    manager = getattr(agent, "task_manager", None)
    if manager is None or not callable(getattr(manager, "append_history_entry", None)):
        return
    for session in sessions:
        try:
            await _run_tm_op(
                manager,
                manager.append_history_entry,
                task_id,
                HOLD_ENDED_WITHOUT_WORD_NOTE,
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                details={
                    "event": STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT,
                    "steer_id": session.initial_steer_id,
                    "person_steering_id": session.person_steering_id,
                    "deadline_utc": format_timestamp(session.local_deadline),
                },
            )
        except Exception:  # noqa: BLE001
            logger.warning(
                "Failed to record local steering hold timeout in task history. "
                "event=worker_hold_timeout_history_failed agent_id=%s task_id=%s steer_id=%s",
                getattr(agent, "id", "-"),
                task_id,
                session.initial_steer_id,
                exc_info=True,
            )


def history_closed_person_steering_session(
    history: Sequence[Any], person_steering_id: Optional[str]
) -> bool:
    """Return ``True`` when persisted task history already released or guided ``person_steering_id`` (C27)."""

    cleaned = str(person_steering_id or "").strip()
    if not cleaned:
        return False
    for entry in history or ():
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        event_name = details.get("event")
        if event_name == STEERING_RELEASE_APPLIED_EVENT:
            if str(details.get("person_steering_id") or "").strip() == cleaned:
                return True
        elif event_name in GUIDANCE_TAKEN_EVENTS:
            steering_payload = details.get("steering")
            ps_id = str(
                details.get("person_steering_id")
                or (
                    steering_payload.get("person_steering_id")
                    if isinstance(steering_payload, Mapping)
                    else ""
                )
                or ""
            ).strip()
            if ps_id == cleaned:
                return True
    return False


def attach_hold_registry_to_task_manager(agent: Any) -> WorkerHoldRegistry:
    """Connect ``agent``'s ``WorkerHoldRegistry`` to ``task_manager`` queue checks and terminal cleanup (C28)."""

    registry = get_worker_hold_registry(agent)
    manager = getattr(agent, "task_manager", None)
    if manager is None:
        return registry
    with contextlib.suppress(Exception):
        setattr(manager, "_is_task_actively_steering_held", registry.is_actively_held)
    add_terminal_cb = getattr(manager, "add_task_terminal_callback", None)
    if callable(add_terminal_cb):
        existing_cb = getattr(manager, "_worker_hold_terminal_callback", None)
        if existing_cb is None:

            def _on_task_terminal(task_id: str, _state: Any, _timestamp: str) -> None:
                registry.clear_all_for_task(task_id)
                lead_coord = getattr(agent, "_lead_steering_coordinator", None)
                if lead_coord is not None and callable(getattr(lead_coord, "clear_for_root", None)):
                    lead_coord.clear_for_root(task_id)

            with contextlib.suppress(Exception):
                setattr(manager, "_worker_hold_terminal_callback", _on_task_terminal)
            add_terminal_cb(_on_task_terminal)
    return registry


def schedule_hold_deadline_wakeup(
    agent: Any,
    *,
    task_id: str,
    deadline: datetime,
) -> None:
    """Schedule a one-shot loop timer to wake pending queue work when a queued hold expires locally."""

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if loop.is_closed():
        return
    registry = get_worker_hold_registry(agent)
    delay = max(0.01, (_utc(deadline) - _utc(registry._clock())).total_seconds())

    def _on_deadline() -> None:
        if registry.is_actively_held(task_id):
            return
        with contextlib.suppress(Exception):
            from custom_agents.pending_work_runtime import schedule_pending_work

            schedule_pending_work(agent)

    handle = loop.call_later(delay, _on_deadline)
    registry.register_deadline_handle(task_id, handle)


async def wait_for_steering_hold_before_commit(
    agent: Any,
    task_id: Optional[str],
    *,
    poll_stop: Optional[Callable[[], bool]] = None,
    logger: logging.Logger = _LOGGER,
) -> str:
    """Emit ``safe_point`` account and pause before committing a turn decision while ``task_id`` is held (C09, C28).

    Returns ``"clear"``, ``"released"``, ``"timed_out"``, or ``"stopped"``.
    """

    if not task_id:
        return "clear"
    registry = get_worker_hold_registry(agent)
    if registry.is_stopped(task_id):
        return "stopped"
    if registry.is_actively_held(task_id):
        manager = getattr(agent, "task_manager", None)
        task_info = (
            await _run_tm_op(manager, manager.get_task_info, task_id)
            if manager is not None and callable(getattr(manager, "get_task_info", None))
            else None
        )
        while True:
            sessions = registry.sessions_needing_safe_point_account(task_id)
            if sessions and task_info is not None:
                for session in sessions:
                    await send_worker_task_account_best_effort(
                        agent,
                        task_info=task_info,
                        session=session,
                        stage_type="safe_point",
                        note="Paused at safe point after model step before committing decision; outward actions held.",
                        logger=logger,
                    )
            if not registry.is_actively_held(task_id):
                break
            outcome = await registry.wait_while_held(task_id, poll_stop=poll_stop)
            if outcome == "stopped":
                return "stopped"
            if outcome == "timed_out":
                unnotified = registry.consume_unnotified_local_timeouts(task_id)
                if unnotified:
                    await record_local_hold_timeout_history(
                        agent, task_id=task_id, sessions=unnotified, logger=logger
                    )
                return "timed_out"
            if outcome == "released":
                return "released"
    if registry.is_timed_out_locally(task_id):
        unnotified = registry.consume_unnotified_local_timeouts(task_id)
        if unnotified:
            await record_local_hold_timeout_history(
                agent, task_id=task_id, sessions=unnotified, logger=logger
            )
        return "timed_out"
    return "clear"


def mark_turn_ended_and_flush_safe_point(
    agent: Any,
    task_id: Optional[str],
    *,
    logger: logging.Logger = _LOGGER,
) -> None:
    """Mark a turn ended and, if a hold arrived during commit, schedule its trailing ``safe_point`` account (C30)."""

    if not task_id:
        return
    registry = get_worker_hold_registry(agent)
    registry.mark_turn_ended(task_id)
    if not registry.is_actively_held(task_id):
        return
    pending = registry.sessions_needing_safe_point_account(task_id)
    if not pending:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if loop.is_closed():
        return

    async def _flush() -> None:
        try:
            manager = getattr(agent, "task_manager", None)
            task_info = (
                await _run_tm_op(manager, manager.get_task_info, task_id)
                if manager is not None and callable(getattr(manager, "get_task_info", None))
                else None
            )
            if task_info is None:
                return
            for session in registry.sessions_needing_safe_point_account(task_id):
                await send_worker_task_account_best_effort(
                    agent,
                    task_info=task_info,
                    session=session,
                    stage_type="safe_point",
                    note="Turn finished committing; paused at safe point until steering or release arrives.",
                    logger=logger,
                )
        except Exception:  # noqa: BLE001 - best-effort trailing safe-point account
            logger.warning(
                "Could not flush trailing safe_point task.account after turn ended (C37). "
                "event=steering_safe_point_flush_failed agent_id=%s task_id=%s",
                getattr(agent, "id", "-"),
                task_id,
                exc_info=True,
            )

    flush_task = loop.create_task(_flush())
    registry.track_background_task(flush_task)


def tool_call_action_key(event: Any) -> str:
    """Return a stable action identifier shared between ``BeforeToolCallEvent`` and ``AfterToolCallEvent``."""

    tool_use = getattr(event, "tool_use", None)
    if isinstance(tool_use, Mapping):
        tool_use_id = str(tool_use.get("toolUseId") or "").strip()
        if tool_use_id:
            return tool_use_id
    return f"call:{id(tool_use)}"


def record_post_access_tool_begin(
    agent: Any,
    *,
    task_id: Optional[str],
    call_key: str,
    tool_name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    selected_tool: Any = None,
) -> bool:
    """Record a post-access outward tool call in ``WorkerHoldRegistry`` and durable ``PendingReportRuntime`` (C06).

    Called strictly **after** ``AccessDecisionHook`` permits a tool call so access-refused calls
    never write phantom ``outcome_unknown`` markers. Returns ``True`` when the call is outward.
    """

    if agent is None or not task_id or not tool_name:
        return False
    outward = is_outward_or_non_local_tool(
        agent,
        tool_name,
        arguments,
        selected_tool=selected_tool,
    )
    if not outward:
        return False
    registry = get_worker_hold_registry(agent)
    registry.begin_tool(task_id, call_key, tool_name, outward=True)
    runtime = get_pending_report_runtime(agent)
    if runtime is not None and runtime.ledger.get_task(task_id) is not None:
        try:
            runtime.begin_in_flight_outward_action(
                task_id,
                action_id=call_key,
                action_type=tool_name,
                summary=f"In-flight outward tool call '{tool_name}'.",
            )
        except Exception:  # noqa: BLE001 - never block tool execution on ledger write failure
            _LOGGER.warning(
                "Could not persist post-access in-flight outward action marker. "
                "event=pending_report_begin_outward_failed task_id=%s tool=%s call_key=%s",
                task_id,
                tool_name,
                call_key,
                exc_info=True,
            )
    return True


def record_post_access_tool_end(
    agent: Any,
    *,
    task_id: Optional[str],
    call_key: str,
    succeeded: bool = True,
    cancelled: bool = False,
) -> None:
    """Clear/finalize a post-access outward tool marker in ``WorkerHoldRegistry`` and ``PendingReportRuntime`` (C06)."""

    if agent is None or not task_id or not call_key:
        return
    registry = get_worker_hold_registry(agent)
    registry.end_tool(task_id, call_key)
    runtime = get_pending_report_runtime(agent)
    if runtime is not None:
        outcome = "cancelled" if cancelled else ("completed" if succeeded else "outcome_unknown")
        try:
            runtime.finish_in_flight_outward_action(
                task_id,
                action_id=call_key,
                outcome=outcome,  # type: ignore[arg-type]
            )
        except Exception:  # noqa: BLE001 - best-effort cleanup
            _LOGGER.warning(
                "Could not finalize post-access outward action marker. "
                "event=pending_report_end_outward_failed task_id=%s call_key=%s outcome=%s",
                task_id,
                call_key,
                outcome,
                exc_info=True,
            )


class WorkerSteeringHoldPlugin:
    """Strands hook provider enforcing bounded worker steering holds before access decisions.

    - ``BeforeToolCallEvent`` (order ``-100.0``): cancels outward/non-local tool calls
      before ``AccessDecisionHook`` (order ``+inf``) so zero one-time grants are spent
      while held or during local-only timeout continuation. Local read-only tools and
      ``StructuredOutputTool`` remain allowed; in-flight tools finish untouched.
    - ``AfterToolCallEvent`` (order ``+100.0``): clears in-flight tool tracking.
    - ``BeforeModelCallEvent`` (order ``-150.0``): emits ``task.account(safe_point)``
      and awaits ``wait_while_held`` while actively held.
    """

    name = "worker_steering_hold"

    def __init__(
        self,
        agent: Any,
        *,
        on_safe_point: Optional[Callable[[str, list[ActiveHoldSession]], Awaitable[None]]] = None,
        on_local_timeout: Optional[Callable[[str, list[ActiveHoldSession]], Awaitable[None]]] = None,
        poll_stop: Optional[Callable[[], bool]] = None,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self.runtime_agent = agent
        self._registry = attach_hold_registry_to_task_manager(agent)
        self._on_safe_point = on_safe_point
        self._on_local_timeout = on_local_timeout
        self._poll_stop = poll_stop
        self._logger = logger

    def register_hooks(self, registry: HookRegistry, **_: Any) -> None:
        registry.add_callback(
            BeforeToolCallEvent, self.before_tool_call, order=WORKER_HOLD_BEFORE_TOOL_ORDER
        )
        registry.add_callback(
            AfterToolCallEvent, self.after_tool_call, order=WORKER_HOLD_AFTER_TOOL_ORDER
        )
        registry.add_callback(
            BeforeModelCallEvent, self.before_model_call, order=WORKER_HOLD_BEFORE_MODEL_ORDER
        )

    async def _emit_safe_point_accounts(
        self, task_id: str, sessions: list[ActiveHoldSession]
    ) -> None:
        if not sessions:
            return
        if self._on_safe_point is not None:
            await self._on_safe_point(task_id, sessions)
            for session in sessions:
                self._registry.mark_safe_point_account_sent(task_id, session.session_key)
            return
        manager = getattr(self.runtime_agent, "task_manager", None)
        task_info = (
            await _run_tm_op(manager, manager.get_task_info, task_id)
            if manager is not None and callable(getattr(manager, "get_task_info", None))
            else None
        )
        if task_info is None:
            return
        for session in sessions:
            await send_worker_task_account_best_effort(
                self.runtime_agent,
                task_info=task_info,
                session=session,
                stage_type="safe_point",
                logger=self._logger,
            )

    async def _emit_local_timeout_notices(self, task_id: str) -> None:
        timed_out = self._registry.consume_unnotified_local_timeouts(task_id)
        if not timed_out:
            return
        if self._on_local_timeout is not None:
            await self._on_local_timeout(task_id, timed_out)
            return
        await record_local_hold_timeout_history(
            self.runtime_agent,
            task_id=task_id,
            sessions=timed_out,
            logger=self._logger,
        )

    async def before_tool_call(self, event: BeforeToolCallEvent) -> None:
        if event.cancel_tool:
            return
        selected_tool = getattr(event, "selected_tool", None)
        if isinstance(selected_tool, StructuredOutputTool):
            return
        task_id = bound_task_id()
        if not task_id:
            return
        tool_name = str(event.tool_use.get("name") or "").strip()
        call_key = tool_call_action_key(event)
        raw_input = event.tool_use.get("input")
        arguments = raw_input if isinstance(raw_input, Mapping) else None
        outward = is_outward_or_non_local_tool(
            self.runtime_agent,
            tool_name,
            arguments,
            selected_tool=selected_tool,
        )
        steering_held = self._registry.should_hold_outward_actions(task_id)
        window_expired = is_task_custody_window_expired(
            self.runtime_agent,
            task_id,
            now=self._registry._clock(),
        )
        hold_for_steering = outward and steering_held
        hold_for_window = (
            not hold_for_steering
            and window_expired
            and is_custody_window_held_tool(
                self.runtime_agent,
                tool_name,
                arguments,
                selected_tool=selected_tool,
            )
        )
        if hold_for_steering or hold_for_window:
            if hold_for_steering:
                await self._emit_local_timeout_notices(task_id)
            action_id = (
                str(event.tool_use.get("toolUseId") or "").strip()
                or f"held:{task_id}:{len(self._registry.held_actions(task_id)) + 1}"
            )
            hold_summary = (
                f"Held outward tool call '{tool_name}' during steering hold."
                if hold_for_steering
                else f"Held outward tool call '{tool_name}' after custody window expiry."
            )
            self._registry.record_held_action(
                task_id,
                action_id=action_id,
                action_type=tool_name or "tool",
                summary=hold_summary,
            )
            pending_runtime = get_pending_report_runtime(self.runtime_agent)
            if pending_runtime is not None and pending_runtime.ledger.get_task(task_id) is not None:
                with contextlib.suppress(Exception):
                    pending_runtime.record_held_action(
                        task_id,
                        action_id=action_id,
                        action_type=tool_name or "tool",
                        summary=hold_summary,
                        state="held",
                    )
            if hold_for_steering and self._registry.is_actively_held(task_id):
                event.cancel_tool = json.dumps(
                    {
                        "status": "held_for_steering",
                        "reason": (
                            "This task is on a steering hold while the team lead reviews "
                            "new guidance from the requester. Outward and state-changing "
                            "actions are held until steering or release arrives."
                        ),
                    }
                )
            elif hold_for_steering:
                event.cancel_tool = json.dumps(
                    {
                        "status": "held_after_steering_timeout",
                        "reason": HOLD_ENDED_WITHOUT_WORD_NOTE,
                    }
                )
            else:
                event.cancel_tool = json.dumps(
                    {
                        "status": "held_after_custody_window_expired",
                        "reason": CUSTODY_WINDOW_EXPIRED_HOLD_NOTE,
                    }
                )
            return
        # C06: Track local read-only tools here; outward tools are recorded durably only AFTER
        # AccessDecisionHook permits the call so refused calls never produce phantom outcome_unknown entries.
        if not outward:
            self._registry.begin_tool(task_id, call_key, tool_name, outward=False)

    async def after_tool_call(self, event: AfterToolCallEvent) -> None:
        task_id = bound_task_id()
        if not task_id:
            return
        call_key = tool_call_action_key(event)
        record_post_access_tool_end(
            self.runtime_agent,
            task_id=task_id,
            call_key=call_key,
            succeeded=(getattr(event, "exception", None) is None),
            cancelled=bool(getattr(event, "cancel_tool", False)),
        )

    async def before_model_call(self, event: BeforeModelCallEvent) -> None:
        _ = event
        task_id = bound_task_id()
        if not task_id:
            return
        while True:
            sessions = self._registry.sessions_needing_safe_point_account(task_id)
            if sessions:
                await self._emit_safe_point_accounts(task_id, sessions)
            if not self._registry.is_actively_held(task_id):
                await self._emit_local_timeout_notices(task_id)
                return
            outcome = await self._registry.wait_while_held(
                task_id,
                poll_stop=self._poll_stop,
            )
            if outcome == "timed_out":
                await self._emit_local_timeout_notices(task_id)
                return
            if outcome in {"released", "stopped"}:
                return


__all__ = [
    "ActiveHoldSession",
    "GUIDANCE_ACCEPTED_EVENT",
    "GUIDANCE_APPLIED_EVENT",
    "HOLD_ENDED_WITHOUT_WORD_NOTE",
    "STEERING_HOLD_APPLIED_EVENT",
    "STEERING_HOLD_TIMED_OUT_LOCALLY_EVENT",
    "STEERING_RELEASE_APPLIED_EVENT",
    "SYNTHETIC_REFUSAL_CLEAR_REASON",
    "WORKER_HOLD_AFTER_TOOL_ORDER",
    "WORKER_HOLD_BEFORE_MODEL_ORDER",
    "WORKER_HOLD_BEFORE_TOOL_ORDER",
    "WorkerHoldRegistry",
    "WorkerSteeringHoldPlugin",
    "attach_hold_registry_to_task_manager",
    "compute_local_hold_deadline",
    "extract_last_steering_seen_from_history",
    "get_worker_hold_registry",
    "history_closed_person_steering_session",
    "is_custody_window_held_tool",
    "is_outward_or_non_local_tool",
    "mark_turn_ended_and_flush_safe_point",
    "record_local_hold_timeout_history",
    "record_post_access_tool_begin",
    "record_post_access_tool_end",
    "resolve_worker_hold_timing",
    "schedule_hold_deadline_wakeup",
    "send_steering_seen_progress_best_effort",
    "send_worker_task_account_best_effort",
    "tool_call_action_key",
    "wait_for_steering_hold_before_commit",
]
