"""Layer-4 Ambient Live-Efforts Index for verified human-to-TeamLead turns.

Assembles a compact (~250-450 tokens), structurally fenced read-only index of a
verified person's ongoing efforts across four person-scoped sources:
1. Delegated Tasks (active + completed/failed within last 24h)
2. Other Recent Threads (top 5-8 threads with open tasks or activity in last 14d)
3. Active Objectives & Plans (person-owned or ownerless team work)
4. Schedules & Anomalies (strictly person-owned schedules, including crashed/overdue anomalies)

Invariants:
- Emitted strictly on verified-person human-to-TeamLead top-level turns.
- Omitted completely on worker turns, scheduled/system/agent turns, unverified
  turns, focused/recovery turns, memory-review turns, or when all four sources
  are empty.
- Never mutates Layers 1-3; attached after Layer-3 history projection within
  remaining Layer-4 budget headroom.
- Never embeds raw worker outputs or raw failure text (IDs, states, tags, and
  sanitized person-written titles/previews only).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import logging
import sqlite3
from typing import Any, Callable, Mapping, Optional, Sequence

from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from custom_agents.context_engine.base import ContextAssemblyRequest
from custom_agents.turn_provenance import neutralize_fence_tags
from custom_agents.verified_sender import (
    resolve_verified_sender,
    sanitize_single_line_metadata,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, RequesterType, ScheduleManagementClass
from storage.objective_repository import ObjectiveView
from storage.work_ledger_sql import subtask_target_agent_type
from storage.work_ledger_types import LedgerVisibilityScope
from ua_kernel.redaction import redact_text

try:
    import psycopg

    _STORAGE_ERRORS: tuple[type[BaseException], ...] = (
        sqlite3.Error,
        psycopg.Error,
        OSError,
        RuntimeError,
    )
except ImportError:
    _STORAGE_ERRORS = (sqlite3.Error, OSError, RuntimeError)

_LOGGER = logging.getLogger(__name__)

DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS = 420
MIN_AMBIENT_LIVE_EFFORTS_HEADROOM_TOKENS = 60
RECENT_TASKS_WINDOW_HOURS = 24
RECENT_THREADS_WINDOW_DAYS = 14

_NON_HUMAN_DELIVERY_MODES = frozenset(
    {
        "cron",
        "heartbeat",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
        "proactive",
    }
)
_ATTENTION_STANDIN_STATES = frozenset(
    {"overdue", "unreachable", "offline_as_expected", "abandoned"}
)
_HEADER_NOTE = (
    "Awareness index only; call search_past_threads or get_conversation_turns for full details."
)


@dataclass(frozen=True)
class EffortLine:
    """One rendered line in a Layer-4 index section, with optional attention priority."""

    text: str
    priority: bool = False


def _utc_now(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _relative_age(raw_iso: Optional[str], now: datetime) -> str:
    dt = _parse_utc(raw_iso)
    if dt is None:
        return ""
    delta_seconds = max(0, int((now - dt).total_seconds()))
    if delta_seconds < 60:
        return "now"
    if delta_seconds < 3600:
        return f"{delta_seconds // 60}m ago"
    if delta_seconds < 86400:
        return f"{delta_seconds // 3600}h ago"
    return f"{delta_seconds // 86400}d ago"


def _clean_text(value: Any, *, max_chars: int = 80) -> str:
    raw = str(value or "")
    if not raw.strip():
        return ""
    redacted = redact_text(raw)
    neutralized = neutralize_fence_tags(redacted)
    return sanitize_single_line_metadata(neutralized, fallback="", max_chars=max_chars)


def _approx_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4) if text else 0


def is_verified_human_to_lead_turn(
    *,
    is_team_lead: bool,
    verified_person: Optional[str],
    request: ContextAssemblyRequest,
    agent_id: str,
) -> bool:
    """Return True strictly for top-level verified-person human-to-TeamLead turns."""
    if not is_team_lead:
        return False
    clean_person = str(verified_person or "").strip()
    if not clean_person:
        return False
    if request.isolated_recovery_task or request.plan_step_task:
        return False
    incoming = request.incoming_content
    if not isinstance(incoming, Task) or incoming.task_type != MessageMetaType.REQUEST:
        return False
    if incoming.parent_task_id is not None:
        return False

    meta = request.incoming_meta
    if meta is None:
        return False
    if getattr(meta, "requester_type", None) != RequesterType.USER_REQUESTER:
        return False
    gw = getattr(meta, "gateway_context", None)
    if gw is not None:
        if str(getattr(gw, "scheduled_job_id", None) or "").strip():
            return False
        delivery_mode = str(getattr(gw, "delivery_mode", None) or "").strip().lower()
        if delivery_mode in _NON_HUMAN_DELIVERY_MODES:
            return False

    sender = resolve_verified_sender(
        content=request.incoming_content,
        header=request.incoming_header,
        meta=request.incoming_meta,
        receiver_agent_id=agent_id,
        receiver_is_lead=True,
        verified_person_id=clean_person,
        task_id=request.execution_task_id or incoming.task_id,
    )
    return sender.sender_kind == "person"


def _collect_delegated_task_lines(
    work_ledger: Any,
    *,
    scope: LedgerVisibilityScope,
    current_task_id: Optional[str],
    now: datetime,
    max_items: int = 6,
    logger: logging.Logger,
) -> list[EffortLine]:
    """Collect active and last-24h delegated subtasks / root tasks (IDs, states, worker types only)."""
    if work_ledger is None:
        return []
    since_24h = (now - timedelta(hours=RECENT_TASKS_WINDOW_HOURS)).isoformat()
    lines: list[EffortLine] = []
    seen_task_ids: set[str] = set()
    try:
        subtasks = work_ledger.list_subtask_labels_for_person(
            scope=scope,
            completed_since_utc=since_24h,
            limit=max_items,
        )
    except _STORAGE_ERRORS as exc:
        logger.warning(
            "Failed to read person-scoped delegated subtasks for ambient live-efforts index. "
            "event=ambient_live_efforts_subtasks_failed error=%s",
            exc,
        )
        subtasks = []

    for item in subtasks:
        lbl = item.label
        meta = lbl.metadata if isinstance(lbl.metadata, Mapping) else {}
        agent_type = _clean_text(subtask_target_agent_type(meta), max_chars=36)
        state = _clean_text(lbl.state, max_chars=24) or "unknown"
        standin_state = _clean_text(meta.get("standin_state"), max_chars=24)
        age = _relative_age(lbl.updated_at, now)
        parts = [f"state={state}"]
        is_attention = False
        if standin_state and standin_state in _ATTENTION_STANDIN_STATES and standin_state != state:
            parts.append(f"standin={standin_state}")
            is_attention = True
        if agent_type:
            parts.append(f"type={agent_type}")
        if age:
            parts.append(age)
        sub_id = _clean_text(lbl.record_id, max_chars=48)
        lines.append(EffortLine(text=f"- {item.qualified_label} ({sub_id}): {', '.join(parts)}", priority=is_attention))
        seen_task_ids.add(item.task_id)
        if len(lines) >= max_items:
            return lines

    remaining = max_items - len(lines)
    if remaining <= 0:
        return lines
    try:
        tasks = work_ledger.list_tasks_for_person(
            scope=scope,
            completed_since_utc=since_24h,
            limit=max_items,
        )
    except _STORAGE_ERRORS as exc:
        logger.warning(
            "Failed to read person-scoped tasks for ambient live-efforts index. "
            "event=ambient_live_efforts_tasks_failed error=%s",
            exc,
        )
        tasks = []

    for task in tasks:
        if task.task_id == current_task_id or task.task_id in seen_task_ids:
            continue
        state = _clean_text(task.state, max_chars=24) or "unknown"
        age = _relative_age(task.updated_at, now)
        tid = _clean_text(task.task_id, max_chars=48)
        parts = [f"state={state}"]
        if age:
            parts.append(age)
        lines.append(EffortLine(text=f"- {task.label} ({tid}): {', '.join(parts)}"))
        if len(lines) >= max_items:
            break
    return lines


def _collect_recent_thread_lines(
    conversation_store: Any,
    *,
    verified_person: str,
    team_id: Optional[str],
    current_conversation_id: Optional[str],
    now: datetime,
    max_items: int = 8,
    logger: logging.Logger,
) -> list[EffortLine]:
    """Collect top 5-8 other recent/open threads owned by this verified person."""
    if conversation_store is None or not hasattr(conversation_store, "list_recent_threads_for_person"):
        return []
    since_14d = (now - timedelta(days=RECENT_THREADS_WINDOW_DAYS)).isoformat()
    try:
        rows = conversation_store.list_recent_threads_for_person(
            owner_canonical_user_id=verified_person,
            team_id=team_id,
            exclude_conversation_id=current_conversation_id,
            recent_since_utc=since_14d,
            limit=max_items,
        )
    except _STORAGE_ERRORS as exc:
        logger.warning(
            "Failed to read recent threads for ambient live-efforts index. "
            "event=ambient_live_efforts_threads_failed error=%s",
            exc,
        )
        return []

    lines: list[EffortLine] = []
    for row in rows[:max_items]:
        cid = _clean_text(row.get("conversation_id"), max_chars=64)
        if not cid:
            continue
        title = _clean_text(row.get("subject_preview"), max_chars=64) or "(untitled)"
        status = _clean_text(row.get("status"), max_chars=24) or "active"
        open_count = int(row.get("open_task_count") or 0)
        raw_tags = row.get("top_tags") or ()
        tags = [_clean_text(t, max_chars=24) for t in raw_tags[:3]]
        tags = [t for t in tags if t]
        age = _relative_age(row.get("updated_at") or row.get("created_at"), now)
        meta_bits = [status]
        if open_count > 0:
            meta_bits.append(f"open={open_count}")
        if tags:
            meta_bits.append(f"tags={','.join(tags)}")
        if age:
            meta_bits.append(age)
        lines.append(EffortLine(text=f'- {cid} "{title}" ({"; ".join(meta_bits)})'))
    return lines


def _collect_objective_and_plan_lines(
    objective_repository: Any,
    plan_repository: Any,
    *,
    owner_agent_id: str,
    verified_person: str,
    max_objectives: int = 5,
    max_plans: int = 5,
    logger: logging.Logger,
) -> list[EffortLine]:
    """Collect active Objectives and Plans visible to this verified person via bounded SQL queries."""
    lines: list[EffortLine] = []
    if objective_repository is not None and hasattr(objective_repository, "list_objectives"):
        try:
            objectives = objective_repository.list_objectives(
                limit=max_objectives,
                owner_agent_id=owner_agent_id,
                include_closed=False,
                view=ObjectiveView(person_id=verified_person),
            )
        except _STORAGE_ERRORS as exc:
            logger.warning(
                "Failed to read active objectives for ambient live-efforts index. "
                "event=ambient_live_efforts_objectives_failed error=%s",
                exc,
            )
            objectives = []
        for obj in objectives[:max_objectives]:
            oid = _clean_text(obj.objective_id, max_chars=48)
            title = _clean_text(obj.title, max_chars=60) or "(untitled)"
            status = _clean_text(obj.status, max_chars=24) or "active"
            priority = _clean_text(obj.priority, max_chars=16)
            bits = [status]
            if priority:
                bits.append(f"priority={priority}")
            if not str(obj.owner_canonical_user_id or "").strip():
                bits.append("team")
            lines.append(EffortLine(text=f'- obj {oid} "{title}" ({", ".join(bits)})'))

    if plan_repository is not None and hasattr(plan_repository, "list_active_plans_for_person"):
        try:
            plans = plan_repository.list_active_plans_for_person(
                limit=max_plans,
                owner_agent_id=owner_agent_id,
                person_id=verified_person,
            )
        except _STORAGE_ERRORS as exc:
            logger.warning(
                "Failed to read active plans for ambient live-efforts index. "
                "event=ambient_live_efforts_plans_failed error=%s",
                exc,
            )
            plans = []
        for plan in plans[:max_plans]:
            pid = _clean_text(plan.plan_id, max_chars=48)
            status = _clean_text(plan.status, max_chars=24) or "active"
            bits = [status]
            if plan.objective_id:
                bits.append(f"obj={_clean_text(plan.objective_id, max_chars=40)}")
            if plan.root_conversation_id:
                bits.append(f"thread={_clean_text(plan.root_conversation_id, max_chars=48)}")
            title = _clean_text(plan.objective_title, max_chars=48)
            title_part = f' "{title}"' if title else ""
            lines.append(EffortLine(text=f"- plan {pid}{title_part} ({', '.join(bits)})"))
    return lines


class _CachedRowScheduleStore:
    """Thin proxy caching a single ``all_rows()`` read so overdue checks avoid N+1 scans."""

    def __init__(self, inner: Any, rows_by_id: Mapping[str, dict[str, Any]]) -> None:
        self._inner = inner
        self._rows_by_id = rows_by_id
        self.worker_records = getattr(inner, "worker_records", None)

    def get_row(self, schedule_id: str) -> Optional[dict[str, Any]]:
        return self._rows_by_id.get(schedule_id)


def _query_failed_schedule_ids(
    scheduled_run_problems: Any,
    *,
    team_id: str,
    schedule_ids: Sequence[str],
    logger: logging.Logger,
) -> frozenset[str]:
    if scheduled_run_problems is None or not schedule_ids:
        return frozenset()
    try:
        return frozenset(
            scheduled_run_problems.open_scheduled_run_problem_ids(
                team_id=team_id,
                schedule_ids=schedule_ids,
            )
        )
    except _STORAGE_ERRORS as exc:
        logger.warning(
            "Failed to read scheduled_run_problems for ambient live-efforts index. "
            "event=ambient_live_efforts_schedule_problems_failed error=%s",
            exc,
        )
    return frozenset()


def _schedule_status_and_anomaly(
    schedule_store: Any,
    msg: Any,
    *,
    now: datetime,
    has_open_problem: bool,
    schedule_not_running: Optional[Callable[..., Any]] = None,
    logger: Optional[logging.Logger] = None,
) -> tuple[str, list[str], bool]:
    """Return ``(status_label, anomaly_flags, is_anomalous)`` without exposing raw error text."""
    ledger = getattr(getattr(msg, "schedule_memory", None), "ledger", None)
    failures = max(0, int(getattr(ledger, "consecutive_failures", 0) or 0))
    paused_until = _parse_utc(getattr(msg, "paused_until", None))
    is_paused = paused_until is not None and paused_until > now
    enabled = bool(getattr(msg, "enabled", True))
    anomalies: list[str] = []
    if has_open_problem:
        anomalies.append("last run failed")
    if failures > 0:
        anomalies.append(f"failures={failures}")
    overdue_info = None
    if enabled and not is_paused and callable(schedule_not_running) and hasattr(schedule_store, "get_row"):
        try:
            overdue_info = schedule_not_running(schedule_store, msg, now=now)
        except _STORAGE_ERRORS as exc:
            (logger or _LOGGER).warning(
                "Failed to check overdue status for schedule in ambient live-efforts index; continuing without overdue flag. "
                "event=ambient_live_efforts_schedule_overdue_check_failed schedule_id=%s error=%s",
                str(getattr(msg, "schedule_id", "") or "-"),
                exc,
            )
            overdue_info = None
    if overdue_info is not None:
        anomalies.append("overdue")
    if is_paused:
        return "paused", anomalies, True
    if not enabled:
        return "disabled", anomalies, bool(anomalies)
    return "active", anomalies, bool(anomalies)


def _collect_schedule_lines(
    schedule_store: Any,
    *,
    team_id: Optional[str],
    verified_person: str,
    now: datetime,
    scheduled_run_problems: Any = None,
    schedule_not_running: Optional[Callable[..., Any]] = None,
    max_items: int = 5,
    logger: logging.Logger,
) -> list[EffortLine]:
    """Collect active/anomalous schedules strictly owned by ``verified_person``."""
    if schedule_store is None or not team_id:
        return []
    list_valid = getattr(schedule_store, "list_valid_scheduled_messages", None)
    list_all = getattr(schedule_store, "list_scheduled_messages", None)
    if not callable(list_valid) and not callable(list_all):
        return []
    from pydantic import ValidationError

    try:
        messages = list_valid(team_id=team_id) if callable(list_valid) else list_all(team_id=team_id)
    except (*_STORAGE_ERRORS, ValidationError, ValueError, KeyError) as exc:
        logger.warning(
            "Failed to read schedules for ambient live-efforts index. "
            "event=ambient_live_efforts_schedules_failed error=%s",
            exc,
        )
        return []

    person_messages: list[Any] = []
    for msg in messages:
        if getattr(msg, "management_class", None) == ScheduleManagementClass.SYSTEM:
            continue
        owner = owner_canonical_user_id_for_schedule(msg)
        if owner is None or owner != verified_person:
            continue
        person_messages.append(msg)

    if not person_messages:
        return []

    person_sids = [
        str(getattr(msg, "schedule_id", "") or "").strip()
        for msg in person_messages
        if str(getattr(msg, "schedule_id", "") or "").strip()
    ]
    failed_ids = _query_failed_schedule_ids(
        scheduled_run_problems,
        team_id=team_id,
        schedule_ids=person_sids,
        logger=logger,
    )

    row_store: Any = schedule_store
    if callable(schedule_not_running) and callable(getattr(schedule_store, "all_rows", None)):
        try:
            rows_by_id = {
                str(r.get("schedule_id")): r
                for r in schedule_store.all_rows()
                if isinstance(r, Mapping) and r.get("schedule_id")
            }
            row_store = _CachedRowScheduleStore(schedule_store, rows_by_id)
        except _STORAGE_ERRORS as exc:
            logger.warning(
                "Failed to batch-read schedule rows for ambient live-efforts overdue checks; falling back without overdue flags. "
                "event=ambient_live_efforts_schedule_rows_failed error=%s",
                exc,
            )
            schedule_not_running = None

    candidates: list[tuple[int, str, EffortLine]] = []
    for msg in person_messages:
        raw_sid = str(getattr(msg, "schedule_id", "") or "").strip()
        sid = _clean_text(raw_sid, max_chars=48)
        if not sid:
            continue
        status, anomalies, is_anomalous = _schedule_status_and_anomaly(
            row_store,
            msg,
            now=now,
            has_open_problem=(raw_sid in failed_ids),
            schedule_not_running=schedule_not_running,
            logger=logger,
        )
        if status == "disabled" and not is_anomalous:
            continue
        name = _clean_text(getattr(msg, "schedule_name", ""), max_chars=52) or sid
        bits = [status, *anomalies]
        next_fire = _clean_text(getattr(msg, "next_fire_at", ""), max_chars=24)
        if status == "active" and next_fire:
            bits.append(f"next={next_fire}")
        sort_rank = 0 if is_anomalous else 1
        sort_key = str(getattr(msg, "next_fire_at", "") or "9999") + ":" + sid
        candidates.append(
            (sort_rank, sort_key, EffortLine(text=f'- {sid} "{name}" ({", ".join(bits)})', priority=is_anomalous))
        )

    candidates.sort(key=lambda item: (item[0], item[1]))
    return [line for _, _, line in candidates[:max_items]]


def _render_sections(
    sections: Sequence[tuple[str, Sequence[EffortLine], int]],
) -> str:
    body_blocks: list[str] = []
    for heading, items, dropped in sections:
        if not items:
            continue
        suffix = f" (+{dropped} more)" if dropped > 0 else ""
        body_blocks.append(f"{heading}{suffix}:\n" + "\n".join(item.text for item in items))
    if not body_blocks:
        return ""
    inner = _HEADER_NOTE + "\n" + "\n".join(body_blocks)
    return f'<ambient_live_efforts read_only="true">\n{inner}\n</ambient_live_efforts>'


def _pick_trim_candidate(
    mutable: list[list[Any]],
) -> Optional[tuple[int, int]]:
    """Choose ``(section_idx, item_idx)`` to trim next, preserving section coverage and priority lines."""
    # Phase 1: Among sections with >1 item, trim the last non-priority item from the longest section
    # (tie-breaking toward later sections).
    best_idx: Optional[tuple[int, int]] = None
    best_len = 1
    for sec_idx, (_title, items, _dropped) in enumerate(mutable):
        if len(items) <= 1:
            continue
        non_prio = [i for i, item in enumerate(items) if not item.priority]
        if not non_prio:
            continue
        if len(items) > best_len or (len(items) == best_len and best_idx is not None):
            best_len = len(items)
            best_idx = (sec_idx, non_prio[-1])
    if best_idx is not None:
        return best_idx

    # Phase 2: Every section with >1 item holds only priority items (or has 1 item).
    # Drop remaining non-priority singletons from the bottom first so anomalous
    # schedules (priority=True) are preserved until last.
    for sec_idx in range(len(mutable) - 1, -1, -1):
        items = mutable[sec_idx][1]
        non_prio = [i for i, item in enumerate(items) if not item.priority]
        if non_prio:
            return (sec_idx, non_prio[-1])

    # Phase 3: Only priority items remain. Among sections with >1 item, trim the last
    # item from the longest section before dropping the final priority item.
    best_len = 1
    for sec_idx, (_title, items, _dropped) in enumerate(mutable):
        if len(items) > best_len or (len(items) == best_len and best_len > 1):
            best_len = len(items)
            best_idx = (sec_idx, len(items) - 1)
    if best_idx is not None:
        return best_idx

    # Phase 4: Only single priority items remain; drop from the bottom.
    for sec_idx in range(len(mutable) - 1, -1, -1):
        if mutable[sec_idx][1]:
            return (sec_idx, len(mutable[sec_idx][1]) - 1)
    return None


def render_ambient_live_efforts_within_budget(
    sections: Sequence[tuple[str, Sequence[EffortLine | str]]],
    *,
    max_tokens: int = DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = _approx_tokens,
) -> str:
    """Render non-empty sections inside ``<ambient_live_efforts>`` bounded to ``max_tokens``."""
    if max_tokens < MIN_AMBIENT_LIVE_EFFORTS_HEADROOM_TOKENS:
        return ""
    mutable: list[list[Any]] = []
    for title, items in sections:
        normalized = [
            item if isinstance(item, EffortLine) else EffortLine(text=str(item))
            for item in items
            if (item.text if isinstance(item, EffortLine) else str(item))
        ]
        if normalized:
            mutable.append([title, normalized, 0])
    if not mutable:
        return ""

    rendered = _render_sections([(t, it, dr) for t, it, dr in mutable])
    while rendered and estimate_tokens_fn(rendered) > max_tokens:
        choice = _pick_trim_candidate(mutable)
        if choice is None:
            return ""
        sec_idx, item_idx = choice
        mutable[sec_idx][1].pop(item_idx)
        mutable[sec_idx][2] += 1
        if not mutable[sec_idx][1]:
            mutable.pop(sec_idx)
        if not mutable:
            return ""
        rendered = _render_sections([(t, it, dr) for t, it, dr in mutable])
    return rendered


def build_ambient_live_efforts(
    *,
    is_team_lead: bool,
    agent_id: str,
    team_id: Optional[str],
    verified_person: Optional[str],
    request: ContextAssemblyRequest,
    work_ledger: Any = None,
    conversation_store: Any = None,
    objective_repository: Any = None,
    plan_repository: Any = None,
    schedule_store: Any = None,
    scheduled_run_problems: Any = None,
    schedule_not_running: Optional[Callable[..., Any]] = None,
    now: Optional[datetime] = None,
    max_tokens: int = DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS,
    estimate_tokens_fn: Callable[[str], int] = _approx_tokens,
    logger: Optional[logging.Logger] = None,
) -> str:
    """Build the bounded Layer-4 Ambient Live-Efforts Index or return ``""`` when inapplicable/empty."""
    if not is_verified_human_to_lead_turn(
        is_team_lead=is_team_lead,
        verified_person=verified_person,
        request=request,
        agent_id=agent_id,
    ):
        return ""
    assert verified_person is not None
    clean_person = verified_person.strip()
    now_dt = _utc_now(now)
    log = logger or _LOGGER

    incoming_task = request.incoming_content if isinstance(request.incoming_content, Task) else None
    current_task_id = request.execution_task_id or (incoming_task.task_id if incoming_task else None)
    current_conversation_id = getattr(request.incoming_meta, "conversation_id", None)
    scope = LedgerVisibilityScope(
        verified_person_ref=clean_person,
        is_team_lead=True,
        current_task_id=current_task_id,
        current_root_task_id=current_task_id,
    )

    sections = [
        (
            "Delegated Tasks",
            _collect_delegated_task_lines(
                work_ledger,
                scope=scope,
                current_task_id=current_task_id,
                now=now_dt,
                logger=log,
            ),
        ),
        (
            "Other Recent Threads",
            _collect_recent_thread_lines(
                conversation_store,
                verified_person=clean_person,
                team_id=team_id,
                current_conversation_id=current_conversation_id,
                now=now_dt,
                logger=log,
            ),
        ),
        (
            "Active Objectives & Plans",
            _collect_objective_and_plan_lines(
                objective_repository,
                plan_repository,
                owner_agent_id=agent_id,
                verified_person=clean_person,
                logger=log,
            ),
        ),
        (
            "Schedules & Anomalies",
            _collect_schedule_lines(
                schedule_store,
                team_id=team_id,
                verified_person=clean_person,
                now=now_dt,
                scheduled_run_problems=scheduled_run_problems,
                schedule_not_running=schedule_not_running,
                logger=log,
            ),
        ),
    ]
    return render_ambient_live_efforts_within_budget(
        sections,
        max_tokens=max_tokens,
        estimate_tokens_fn=estimate_tokens_fn,
    )


def build_ambient_live_efforts_for_agent(
    agent: Any,
    request: ContextAssemblyRequest,
    *,
    max_tokens: int = DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS,
    now: Optional[datetime] = None,
    schedule_not_running: Optional[Callable[..., Any]] = None,
) -> str:
    """Adapter for ``ContextEngineAdapters.build_ambient_live_efforts``."""
    if not bool(getattr(agent, "is_team_lead", False)):
        return ""
    from custom_agents.access_runtime import verified_meta_person_id
    from custom_agents.label_intent import work_ledger_for_agent
    from ua_kernel.ports.identity import IdentityRejected

    try:
        verified_person = verified_meta_person_id(agent, request.identity_meta)
    except IdentityRejected:
        return ""
    if not verified_person:
        return ""

    stores = getattr(agent, "stores", None)
    task_manager = getattr(agent, "task_manager", None)
    engine = getattr(getattr(agent, "strands_runtime", None), "context_engine", None)
    estimate_fn = getattr(engine, "estimate_tokens", _approx_tokens)

    return build_ambient_live_efforts(
        is_team_lead=True,
        agent_id=str(getattr(agent, "id", "") or ""),
        team_id=getattr(agent, "team_id", None),
        verified_person=verified_person,
        request=request,
        work_ledger=work_ledger_for_agent(agent),
        conversation_store=getattr(stores, "conversation_store", None),
        objective_repository=getattr(task_manager, "objective_repository", None),
        plan_repository=getattr(task_manager, "plan_repository", None),
        schedule_store=getattr(stores, "schedule_store", None),
        scheduled_run_problems=getattr(task_manager, "runtime_state_store", None),
        schedule_not_running=schedule_not_running,
        now=now,
        max_tokens=max_tokens,
        estimate_tokens_fn=estimate_fn,
        logger=getattr(agent, "logger", _LOGGER),
    )


__all__ = [
    "DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS",
    "EffortLine",
    "MIN_AMBIENT_LIVE_EFFORTS_HEADROOM_TOKENS",
    "RECENT_TASKS_WINDOW_HOURS",
    "RECENT_THREADS_WINDOW_DAYS",
    "build_ambient_live_efforts",
    "build_ambient_live_efforts_for_agent",
    "is_verified_human_to_lead_turn",
    "render_ambient_live_efforts_within_budget",
]
