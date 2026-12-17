"""Holder-side durable pending report, checkpoints, Decision 51 custody-window guard, and cut-off deadline handler.

Implements Phase 4 Section 11A.10 holder-side invariants on top of ``WorkLedger``:

- **Durable pending report:** Persists declared assumptions (with ``affects`` lists and
  dependent rework markers when steering corrects an assumption), held/unknown-outcome
  outward actions, running ``UA1_BLOBS`` checkpoint refs, and owed outputs + live outbox
  queue counts for each held task.
- **Decision 51 custody-window guard (C26):** Once an intermittent host's
  ``custody_window.ends_at`` passes, or a connected host's newest ``UA1_HOSTS`` liveness
  record ages past ``custody_window.seconds``, actions that reach outside the team or cannot
  be undone are held pre-access (order ``-100.0``, zero spent one-time grants) while local
  workspace writes, sandboxed no-network code, local waits, and read-only work continue.
- **Post-access durable outward-action tracking (C06, C24):** In-flight outward tool markers
  are persisted to ``WorkLedger.held_actions`` only **after** ``AccessDecisionHook`` permits
  the call (never before), removed cleanly on completion or cancellation (never evicting
  ``held`` or ``outcome_unknown`` records), and reconciled to ``outcome_unknown`` on restart
  recovery after a crash mid-action.
- **Single durable per-task progress sequence (C25):** Periodic ``task.progress`` checkpoints
  and steering-hold ``steering_seen`` receipts allocate from one atomic durable counter on
  ``agent_work_ledger_tasks`` (resetting when ``custody_token`` advances) so neither stream
  can collide or drop updates across restarts.
- **Production cut-off pass & deadline handler (C23):** Invoked from
  ``scheduled_runtime.py`` on each agent pass to emit periodic ``task.progress`` checkpoints
  (``<= checkpoint_interval_seconds``) and execute cut-off deadline actions
  (``partial_result`` | ``continue`` | ``stop``) when cut off.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import threading
import uuid
import weakref
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional, Sequence

from custom_agents.protocol1_delegation import (
    MAX_HELD_ACTIONS,
    MAX_LIST_ITEMS,
    SHORT_TEXT_MAX,
    encode_wire_assumptions,
    encode_wire_held_actions,
    sanitize_action_type,
)
from custom_agents.work_ledger import (
    WorkLedger,
    parse_utc_opt,
    work_ledger_for_agent,
)
from custom_messages.enums import ProgressState
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.models import TaskResultBody
from custom_transport.protocol1.blobs import BlobError, BlobOwner, sha256_unpadded
from custom_transport.protocol1.knowledge_blobs import BlobStore
from custom_transport.protocol1.live import utc_now
from custom_transport.protocol1.work_blobs import store_checkpoint_blob
from default_values import (
    AGENT_DEFAULTS,
    MAX_CHECKPOINT_INTERVAL_SECONDS,
    MAX_UNREACHABLE_OVERDUE_SECONDS,
    MIN_CHECKPOINT_INTERVAL_SECONDS,
    MIN_UNREACHABLE_OVERDUE_SECONDS,
    VALID_CUTOFF_DEADLINE_ACTIONS,
)
from storage.work_ledger_sql import (
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerTaskRow,
    WorkLedgerTaskUpsert,
)

_LOGGER = logging.getLogger(__name__)

_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_VALID_HELD_STATES = frozenset({"held", "outcome_unknown", "sent", "completed"})
_PROTECTED_HELD_STATES = frozenset({"held", "outcome_unknown"})
_NOTE_TEXT_MAX = 4000
CUTOFF_DISCONNECT_GRACE_SECONDS = 30  # 3 host-record intervals (10s) so short NATS reconnect blips never fire cut-off deadlines (C32)

CUSTODY_WINDOW_EXPIRED_HOLD_NOTE = (
    "This host's custody window has expired while cut off. Outward and irreversible "
    "actions are held until reconnection confirms custody; local workspace work may continue."
)

EVENT_ASSUMPTION_RECORDED = "assumption_recorded"
EVENT_ASSUMPTION_REWORK_MARKED = "assumption_rework_marked"
EVENT_ASSUMPTION_REWORK_COMPLETED = "assumption_rework_completed"
EVENT_CHECKPOINT_RECORDED = "checkpoint_recorded"
EVENT_PROGRESS_CHECKPOINT_EMITTED = "progress_checkpoint_emitted"
EVENT_CUTOFF_DEADLINE_TRIGGERED = "cutoff_deadline_triggered"
EVENT_IN_FLIGHT_RECONCILED = "in_flight_outward_reconciled"

_FALLBACK_RUNTIMES: weakref.WeakKeyDictionary[Any, PendingReportRuntime] = (
    weakref.WeakKeyDictionary()
)
_FALLBACK_LOCK = threading.Lock()


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def _sanitize_record_id(raw: Optional[str], *, prefix: str) -> str:
    cleaned = str(raw or "").strip()
    if cleaned and _RECORD_ID_RE.fullmatch(cleaned):
        return cleaned
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def normalize_action_id(raw: Optional[str]) -> str:
    """Deterministically normalize a tool-call or action id to a valid ``action_id`` (C24).

    Valid ids matching ``_RECORD_ID_RE`` are returned unchanged; any non-empty id containing
    provider-specific characters or exceeding 128 chars hashes deterministically to
    ``act_<sha256[:16]>`` so ``begin_in_flight_outward_action`` and
    ``finish_in_flight_outward_action`` always match the same entry.
    """

    cleaned = str(raw or "").strip()
    if not cleaned:
        return f"act_{uuid.uuid4().hex[:12]}"
    if _RECORD_ID_RE.fullmatch(cleaned):
        return cleaned
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
    return f"act_{digest}"


def _sanitize_affects(raw: Sequence[str]) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for item in raw:
        cleaned = str(item or "").strip()[:200]
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        result.append(cleaned)
        if len(result) >= MAX_LIST_ITEMS:
            break
    return result


def _is_protected_held_item(item: Mapping[str, Any]) -> bool:
    return bool(item.get("_in_flight")) or str(item.get("state") or "") in _PROTECTED_HELD_STATES


def _upsert_held_action_preserving_protected(
    items: list[dict[str, Any]],
    entry: dict[str, Any],
    *,
    task_id: str,
    logger: logging.Logger,
) -> list[dict[str, Any]]:
    """Insert or update ``entry`` in ``items`` without ever evicting ``held`` or ``outcome_unknown`` records (C24)."""

    aid = str(entry.get("action_id") or "")
    for idx, existing in enumerate(items):
        if str(existing.get("action_id") or "") == aid:
            items[idx] = entry
            return items
    if len(items) < MAX_HELD_ACTIONS:
        items.append(entry)
        return items
    # Try dropping the oldest non-protected entry first.
    for idx, existing in enumerate(items):
        if not _is_protected_held_item(existing):
            del items[idx]
            items.append(entry)
            return items
    # All MAX_HELD_ACTIONS slots are protected held/outcome_unknown records: never evict them!
    logger.warning(
        "Held actions list is full of protected held/outcome_unknown entries; keeping existing records intact. "
        "event=pending_report_held_actions_full task_id=%s max_entries=%d dropped_action_id=%s",
        task_id,
        MAX_HELD_ACTIONS,
        aid,
    )
    return items


def resolve_cutoff_waiting_settings(agent: Any) -> tuple[int, int, str]:
    """Resolve ``(unreachable_overdue_seconds, checkpoint_interval_seconds, cutoff_deadline_action)`` from ``agent``.

    Single canonical resolver used by both ``subtask_watchdog_runtime`` and
    ``pending_report_runtime`` so ``UniversalAgent`` fields and config/settings dicts agree.
    """

    overdue: Optional[int] = None
    checkpoint: Optional[int] = None
    action: Optional[str] = None
    if agent is not None:
        sources = (
            agent,
            getattr(agent, "config", None),
            getattr(agent, "agent_settings", None),
            getattr(agent, "team_settings", None),
            getattr(agent, "team_config", None),
            getattr(agent, "runtime_settings", None),
        )
        for source in sources:
            if source is None:
                continue
            if isinstance(source, Mapping):
                raw_o = source.get("unreachable_overdue_seconds")
                raw_c = source.get("checkpoint_interval_seconds")
                raw_a = source.get("cutoff_deadline_action")
            else:
                raw_o = getattr(source, "unreachable_overdue_seconds", None)
                raw_c = getattr(source, "checkpoint_interval_seconds", None)
                raw_a = getattr(source, "cutoff_deadline_action", None)
            if overdue is None and isinstance(raw_o, int) and not isinstance(raw_o, bool) and raw_o > 0:
                overdue = max(MIN_UNREACHABLE_OVERDUE_SECONDS, min(int(raw_o), MAX_UNREACHABLE_OVERDUE_SECONDS))
            if checkpoint is None and isinstance(raw_c, int) and not isinstance(raw_c, bool) and raw_c > 0:
                checkpoint = max(MIN_CHECKPOINT_INTERVAL_SECONDS, min(int(raw_c), MAX_CHECKPOINT_INTERVAL_SECONDS))
            if action is None and isinstance(raw_a, str) and raw_a.strip() in VALID_CUTOFF_DEADLINE_ACTIONS:
                action = raw_a.strip()
            if overdue is not None and checkpoint is not None and action is not None:
                break
    return (
        overdue if overdue is not None else int(AGENT_DEFAULTS.unreachable_overdue_seconds.value),
        checkpoint if checkpoint is not None else int(AGENT_DEFAULTS.checkpoint_interval_seconds.value),
        action if action is not None else str(AGENT_DEFAULTS.cutoff_deadline_action.value),
    )


def resolve_checkpoint_interval_seconds(agent: Any, override: Optional[int] = None) -> int:
    """Resolve ``checkpoint_interval_seconds`` clamped to ``[MIN, MAX_CHECKPOINT_INTERVAL_SECONDS]`` (<= 5m)."""

    if isinstance(override, int) and not isinstance(override, bool):
        return max(MIN_CHECKPOINT_INTERVAL_SECONDS, min(MAX_CHECKPOINT_INTERVAL_SECONDS, int(override)))
    return resolve_cutoff_waiting_settings(agent)[1]


def resolve_cutoff_deadline_action(agent: Any, override: Optional[str] = None) -> str:
    """Resolve the team default ``cutoff_deadline_action`` (``partial_result`` | ``continue`` | ``stop``)."""

    if isinstance(override, str) and override.strip() in VALID_CUTOFF_DEADLINE_ACTIONS:
        return override.strip()
    return resolve_cutoff_waiting_settings(agent)[2]


def is_custody_window_expired(
    custody_window: Optional[Mapping[str, Any]],
    *,
    now: datetime,
    last_host_record_at: Optional[datetime] = None,
    disconnected_since: Optional[datetime] = None,
) -> bool:
    """Return ``True`` once this holder's custody window has elapsed (Decision 51, C26).

    - Intermittent hosts (``renewed_by == "reconnection"``): expired when ``now >= ends_at``.
    - Connected hosts (``renewed_by == "host_record"``): expired when the newest verified
      ``UA1_HOSTS`` liveness record (or explicit disconnect timestamp) is at least ``seconds`` old.
    """

    if not isinstance(custody_window, Mapping) or not custody_window:
        return False
    now_utc = _utc(now)
    renewed_by = str(custody_window.get("renewed_by") or "").strip()
    if renewed_by == "reconnection":
        ends_at = parse_utc_opt(custody_window.get("ends_at"))
        if ends_at is None:
            return False
        return now_utc >= ends_at
    if renewed_by == "host_record":
        seconds = custody_window.get("seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, int) or seconds <= 0:
            return False
        ref_moment = last_host_record_at if last_host_record_at is not None else disconnected_since
        if ref_moment is None:
            return False
        return now_utc >= (_utc(ref_moment) + timedelta(seconds=seconds))
    return False


def _resolve_task_custody_window_and_host_timing(
    agent: Any,
    task_id: str,
) -> tuple[Optional[Mapping[str, Any]], Optional[datetime]]:
    """Read ``custody_window`` from ``TaskManager`` and ``last_host_record_at`` from ``AgentProcessHost`` (C28)."""

    custody_window: Optional[Mapping[str, Any]] = None
    manager = getattr(agent, "task_manager", None)
    getter = getattr(manager, "get_task_info", None) if manager is not None else None
    if callable(getter):
        try:
            info = getter(task_id)
        except Exception:  # noqa: BLE001 - best-effort lookup on hook path
            info = None
        raw_window = getattr(info, "custody_window", None) if info is not None else None
        if isinstance(raw_window, Mapping):
            custody_window = raw_window

    agent_host = getattr(agent, "_agent_host", None)
    last_host_record_at: Optional[datetime] = (
        parse_utc_opt(getattr(agent_host, "last_host_record_at", None))
        if agent_host is not None
        else None
    )
    return custody_window, last_host_record_at


def is_task_custody_window_expired(
    agent: Any,
    task_id: str,
    *,
    now: Optional[datetime] = None,
) -> bool:
    """Return ``True`` when ``task_id`` on ``agent`` has passed its custody window (Decision 51, C26, C28)."""

    if agent is None or not task_id:
        return False
    custody_window, last_host_record_at = _resolve_task_custody_window_and_host_timing(agent, task_id)
    if custody_window is None:
        return False
    clock_fn = getattr(agent, "_clock", None)
    moment = now if now is not None else (clock_fn() if callable(clock_fn) else utc_now())
    return is_custody_window_expired(
        custody_window,
        now=moment,
        last_host_record_at=last_host_record_at,
    )


def is_agent_host_cut_off(
    agent: Any,
    *,
    task_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> bool:
    """Return ``True`` when ``agent`` has been genuinely cut off (C23, C28, C32).

    Decides strictly from ``AgentProcessHost.is_connected`` (requiring ``last_host_record_at``
    to be at least ``CUTOFF_DISCONNECT_GRACE_SECONDS`` old when present so brief NATS reconnect
    blips never fire cut-off deadlines prematurely) and the task's custody window.
    Connected hosts with unrelated queued/pending_sign outbox rows are NOT treated as cut off.
    """

    if agent is None:
        return False
    clock_fn = getattr(agent, "_clock", None)
    moment = _utc(now) if now is not None else _utc(clock_fn() if callable(clock_fn) else utc_now())
    agent_host = getattr(agent, "_agent_host", None)
    if agent_host is not None and hasattr(agent_host, "is_connected"):
        if not bool(agent_host.is_connected):
            last_record = parse_utc_opt(getattr(agent_host, "last_host_record_at", None))
            if last_record is None:
                return True
            if (moment - last_record).total_seconds() >= CUTOFF_DISCONNECT_GRACE_SECONDS:
                return True
    if task_id and is_task_custody_window_expired(agent, task_id, now=moment):
        return True
    return False


@dataclass(frozen=True)
class ReworkMarker:
    """Dependent parts of a task marked for rework when an assumption is corrected (11A.10)."""

    assumption_id: str
    affects: tuple[str, ...]
    correction_text: str
    marked_at: str
    steer_id: Optional[str] = None
    resolved: bool = False


@dataclass(frozen=True)
class OwedOutput:
    """One output the holder still owes its requester (final result or queued outbox frame)."""

    kind: str
    target: str
    status: str  # "owed" | "queued_pending" | "queued_pending_sign"
    message_id: Optional[str] = None


@dataclass(frozen=True)
class PendingReportSnapshot:
    """Durable snapshot of a holder's pending report for one task (11A.10)."""

    task_id: str
    owed_outputs: tuple[OwedOutput, ...]
    outbox_queued_count: int
    assumptions: tuple[dict[str, Any], ...]
    rework_markers: tuple[ReworkMarker, ...]
    held_actions: tuple[dict[str, Any], ...]
    in_flight_outward_actions: tuple[dict[str, Any], ...]
    checkpoint_ref: Optional[dict[str, Any]]
    history_summary: Optional[str]
    last_progress_sequence: int
    last_progress_at: Optional[datetime]
    deadline_at: Optional[str]
    deadline_rule: Optional[str]
    custody_window_expired: bool


@dataclass(frozen=True)
class DeadlineEvaluationResult:
    """Result of checking a cut-off task's deadline rule (``partial_result`` | ``continue`` | ``stop``)."""

    action: Literal["none", "partial_result", "continue", "stop"]
    deadline_at: Optional[datetime]
    should_stop_work: bool
    reason: str
    task_result_body: Optional[dict[str, Any]] = None


class PendingReportRuntime:
    """Durable holder pending-report, checkpoint, and deadline manager backed by ``WorkLedger``."""

    def __init__(
        self,
        ledger: WorkLedger,
        *,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._ledger = ledger
        self._clock = clock
        self._logger = logger
        self._lock = threading.RLock()
        self._deadline_continue_noted: set[tuple[str, str]] = set()

    @property
    def ledger(self) -> WorkLedger:
        return self._ledger

    def _require_task(self, task_id: str) -> WorkLedgerTaskRow:
        row = self._ledger.get_task(task_id)
        if row is None:
            raise KeyError(f"Task {task_id!r} is not registered in WorkLedger.")
        return row

    def _persist_task_fields(
        self,
        task: WorkLedgerTaskRow,
        *,
        assumptions: Optional[Sequence[Mapping[str, Any]]] = None,
        held_actions: Optional[Sequence[Mapping[str, Any]]] = None,
        checkpoint_ref: Optional[Mapping[str, Any]] = None,
        history_summary: Optional[str] = None,
        event: Optional[WorkLedgerEventAppend] = None,
        durable: bool = True,
    ) -> WorkLedgerTaskRow:
        now_iso = format_timestamp(_utc(self._clock()))
        upsert = WorkLedgerTaskUpsert(
            task_id=task.task_id,
            root_task_id=task.root_task_id,
            assumptions=assumptions,
            held_actions=held_actions,
            checkpoint_ref=checkpoint_ref,
            history_summary=history_summary,
            now=now_iso,
        )
        events = (event,) if event is not None else ()
        self._ledger.apply_changes(
            WorkLedgerChanges(task_upserts=(upsert,), events=events),
            durable=durable,
        )
        updated = self._ledger.get_task(task.task_id)
        assert updated is not None
        return updated

    # -- Assumptions and dependent rework markers ---------------------------------

    def record_assumption(
        self,
        task_id: str,
        *,
        text: str,
        affects: Sequence[str] = (),
        assumption_id: Optional[str] = None,
        durable: bool = True,
    ) -> dict[str, Any]:
        """Persist a declared assumption (with optional ``affects`` parts for later rework)."""

        cleaned_text = str(text or "").strip()[:1000]
        if not cleaned_text:
            raise ValueError("Assumption text must be non-empty.")
        aid = _sanitize_record_id(assumption_id, prefix="asm")
        cleaned_affects = _sanitize_affects(affects)
        now_iso = format_timestamp(_utc(self._clock()))
        entry: dict[str, Any] = {
            "assumption_id": aid,
            "text": cleaned_text,
            "recorded_at": now_iso,
        }
        if cleaned_affects:
            entry["affects"] = cleaned_affects

        with self._lock:
            task = self._require_task(task_id)
            items = [dict(item) for item in task.assumptions if isinstance(item, Mapping)]
            replaced = False
            for idx, existing in enumerate(items):
                if str(existing.get("assumption_id") or "") == aid:
                    items[idx] = entry
                    replaced = True
                    break
            if not replaced:
                items.append(entry)
                if len(items) > MAX_LIST_ITEMS:
                    items = items[-MAX_LIST_ITEMS:]
            event = WorkLedgerEventAppend(
                event_id=f"asm:{task_id}:{aid}:{uuid.uuid4().hex[:8]}",
                kind=EVENT_ASSUMPTION_RECORDED,
                effect="assumption_recorded",
                summary=f"Recorded assumption {aid}: {cleaned_text[:120]}",
                task_id=task.task_id,
                root_task_id=task.root_task_id,
                person_ref=task.person_ref,
                details={"assumption_id": aid, "affects": cleaned_affects},
                now=now_iso,
            )
            self._persist_task_fields(task, assumptions=items, event=event, durable=durable)
        return dict(entry)

    def mark_assumption_rework(
        self,
        task_id: str,
        *,
        assumption_id: str,
        correction_text: str,
        steer_id: Optional[str] = None,
        durable: bool = True,
    ) -> ReworkMarker:
        """Mark dependent parts of ``assumption_id`` for rework when steering corrects it."""

        cleaned_correction = str(correction_text or "").strip()[:1000]
        if not cleaned_correction:
            raise ValueError("Correction text must be non-empty.")
        now_iso = format_timestamp(_utc(self._clock()))
        with self._lock:
            task = self._require_task(task_id)
            items = [dict(item) for item in task.assumptions if isinstance(item, Mapping)]
            target: Optional[dict[str, Any]] = None
            for item in items:
                if str(item.get("assumption_id") or "") == assumption_id:
                    target = item
                    break
            if target is None:
                raise KeyError(f"Assumption {assumption_id!r} not found on task {task_id!r}.")
            raw_affects = target.get("affects")
            affects = (
                tuple(_sanitize_affects(raw_affects))
                if isinstance(raw_affects, Sequence) and not isinstance(raw_affects, (str, bytes))
                else ()
            )
            target["_rework_required"] = True
            target["_correction_text"] = cleaned_correction
            target["_rework_marked_at"] = now_iso
            if steer_id and steer_id.strip():
                target["_rework_steer_id"] = steer_id.strip()
            event = WorkLedgerEventAppend(
                event_id=f"rework:{task_id}:{assumption_id}:{uuid.uuid4().hex[:8]}",
                kind=EVENT_ASSUMPTION_REWORK_MARKED,
                effect="rework_marked",
                summary=(
                    f"Marked assumption {assumption_id} for rework "
                    f"(affects: {', '.join(affects) if affects else 'entire task'})."
                ),
                task_id=task.task_id,
                root_task_id=task.root_task_id,
                person_ref=task.person_ref,
                details={
                    "assumption_id": assumption_id,
                    "affects": list(affects),
                    "correction_text": cleaned_correction,
                    "steer_id": steer_id.strip() if isinstance(steer_id, str) and steer_id.strip() else None,
                },
                now=now_iso,
            )
            self._persist_task_fields(task, assumptions=items, event=event, durable=durable)
        return ReworkMarker(
            assumption_id=assumption_id,
            affects=affects,
            correction_text=cleaned_correction,
            marked_at=now_iso,
            steer_id=steer_id.strip() if isinstance(steer_id, str) and steer_id.strip() else None,
            resolved=False,
        )

    def complete_assumption_rework(
        self,
        task_id: str,
        *,
        assumption_id: str,
        replacement_text: Optional[str] = None,
        durable: bool = True,
    ) -> bool:
        """Clear rework marker on ``assumption_id`` and optionally update or drop the superseded text."""

        now_iso = format_timestamp(_utc(self._clock()))
        with self._lock:
            task = self._require_task(task_id)
            items = [dict(item) for item in task.assumptions if isinstance(item, Mapping)]
            found = False
            new_items: list[dict[str, Any]] = []
            for item in items:
                if str(item.get("assumption_id") or "") != assumption_id:
                    new_items.append(item)
                    continue
                found = True
                if replacement_text is not None and replacement_text.strip():
                    updated: dict[str, Any] = {
                        "assumption_id": assumption_id,
                        "text": replacement_text.strip()[:1000],
                        "recorded_at": now_iso,
                    }
                    if item.get("affects"):
                        updated["affects"] = list(item["affects"])
                    new_items.append(updated)
            if not found:
                return False
            event = WorkLedgerEventAppend(
                event_id=f"rework_done:{task_id}:{assumption_id}:{uuid.uuid4().hex[:8]}",
                kind=EVENT_ASSUMPTION_REWORK_COMPLETED,
                effect="rework_completed",
                summary=f"Completed rework for assumption {assumption_id}.",
                task_id=task.task_id,
                root_task_id=task.root_task_id,
                person_ref=task.person_ref,
                details={"assumption_id": assumption_id},
                now=now_iso,
            )
            self._persist_task_fields(task, assumptions=new_items, event=event, durable=durable)
            return True

    def list_rework_markers(self, task_id: str) -> list[ReworkMarker]:
        """Return currently open dependent rework markers on ``task_id``."""

        task = self._ledger.get_task(task_id)
        if task is None:
            return []
        markers: list[ReworkMarker] = []
        for item in task.assumptions:
            if not isinstance(item, Mapping) or not item.get("_rework_required"):
                continue
            raw_affects = item.get("affects")
            affects = (
                tuple(_sanitize_affects(raw_affects))
                if isinstance(raw_affects, Sequence) and not isinstance(raw_affects, (str, bytes))
                else ()
            )
            markers.append(
                ReworkMarker(
                    assumption_id=str(item.get("assumption_id") or ""),
                    affects=affects,
                    correction_text=str(item.get("_correction_text") or ""),
                    marked_at=str(item.get("_rework_marked_at") or task.updated_at),
                    steer_id=(
                        str(item.get("_rework_steer_id"))
                        if item.get("_rework_steer_id")
                        else None
                    ),
                    resolved=False,
                )
            )
        return markers

    # -- Held & post-access in-flight outward actions (Decision 51, C06, C24) -----

    def record_held_action(
        self,
        task_id: str,
        *,
        action_id: Optional[str],
        action_type: str,
        summary: str,
        state: str = "held",
        durable: bool = True,
    ) -> dict[str, Any]:
        """Durably record or update a held outward action in ``WorkLedger.held_actions`` without evicting protected entries (C24)."""

        resolved_state = state if state in _VALID_HELD_STATES else "held"
        aid = _sanitize_record_id(action_id, prefix="act")
        entry: dict[str, Any] = {
            "action_id": aid,
            "action_type": sanitize_action_type(action_type),
            "summary": (str(summary or "").strip() or action_type)[:SHORT_TEXT_MAX],
            "state": resolved_state,
        }
        with self._lock:
            task = self._require_task(task_id)
            items = [dict(item) for item in task.held_actions if isinstance(item, Mapping)]
            items = _upsert_held_action_preserving_protected(
                items, entry, task_id=task_id, logger=self._logger
            )
            self._persist_task_fields(task, held_actions=items, durable=durable)
        return dict(entry)

    def begin_in_flight_outward_action(
        self,
        task_id: str,
        *,
        action_id: str,
        action_type: str,
        summary: str,
        durable: bool = True,
    ) -> dict[str, Any]:
        """Write the single durable post-access in-flight outward action marker (C06, C24)."""

        aid = normalize_action_id(action_id)
        now_iso = format_timestamp(_utc(self._clock()))
        entry: dict[str, Any] = {
            "action_id": aid,
            "action_type": sanitize_action_type(action_type),
            "summary": (str(summary or "").strip() or action_type)[:SHORT_TEXT_MAX],
            "state": "outcome_unknown",
            "_in_flight": True,
            "_started_at": now_iso,
        }
        with self._lock:
            task = self._require_task(task_id)
            items = [dict(item) for item in task.held_actions if isinstance(item, Mapping)]
            items = _upsert_held_action_preserving_protected(
                items, entry, task_id=task_id, logger=self._logger
            )
            self._persist_task_fields(task, held_actions=items, durable=durable)
        return dict(entry)

    def finish_in_flight_outward_action(
        self,
        task_id: str,
        *,
        action_id: str,
        outcome: Literal["completed", "sent", "outcome_unknown", "cancelled"] = "completed",
        durable: bool = True,
    ) -> bool:
        """Clear a post-access in-flight outward marker on completion/cancellation or finalize ``outcome_unknown`` (C06, C24)."""

        if not str(action_id or "").strip():
            return False
        aid = normalize_action_id(action_id)
        with self._lock:
            task = self._ledger.get_task(task_id)
            if task is None:
                return False
            items = [dict(item) for item in task.held_actions if isinstance(item, Mapping)]
            changed = False
            new_items: list[dict[str, Any]] = []
            for item in items:
                if str(item.get("action_id") or "") != aid:
                    new_items.append(item)
                    continue
                if not item.get("_in_flight"):
                    new_items.append(item)
                    continue
                changed = True
                # C24: Remove routine completed/sent/cancelled calls so held_actions never fills up
                # or evicts real held and outcome_unknown records. Keep only outcome_unknown.
                if outcome != "outcome_unknown":
                    continue
                finalized = {
                    "action_id": aid,
                    "action_type": sanitize_action_type(str(item.get("action_type") or "tool")),
                    "summary": str(item.get("summary") or "")[:SHORT_TEXT_MAX] or "outward_action",
                    "state": "outcome_unknown",
                }
                new_items.append(finalized)
            if not changed:
                return False
            self._persist_task_fields(task, held_actions=new_items, durable=durable)
            return True

    def reconcile_in_flight_on_recovery(
        self,
        task_id: str,
        *,
        durable: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert any lingering ``_in_flight`` markers after a crash/restart to ``outcome_unknown`` (C06, Scenario 10)."""

        now_iso = format_timestamp(_utc(self._clock()))
        reconciled: list[dict[str, Any]] = []
        with self._lock:
            task = self._ledger.get_task(task_id)
            if task is None:
                return []
            items = [dict(item) for item in task.held_actions if isinstance(item, Mapping)]
            new_items: list[dict[str, Any]] = []
            for item in items:
                if item.get("_in_flight"):
                    finalized = {
                        "action_id": str(item.get("action_id") or ""),
                        "action_type": sanitize_action_type(str(item.get("action_type") or "tool")),
                        "summary": str(item.get("summary") or "")[:SHORT_TEXT_MAX] or "outward_action",
                        "state": "outcome_unknown",
                    }
                    reconciled.append(finalized)
                    new_items.append(finalized)
                else:
                    new_items.append(item)
            if not reconciled:
                return []
            event = WorkLedgerEventAppend(
                event_id=f"reconcile_inflight:{task_id}:{uuid.uuid4().hex[:8]}",
                kind=EVENT_IN_FLIGHT_RECONCILED,
                effect="in_flight_outcome_unknown",
                summary=(
                    f"Reconciled {len(reconciled)} in-flight outward action(s) after restart "
                    "to outcome_unknown."
                ),
                task_id=task.task_id,
                root_task_id=task.root_task_id,
                person_ref=task.person_ref,
                details={"action_ids": [r["action_id"] for r in reconciled]},
                now=now_iso,
            )
            self._persist_task_fields(task, held_actions=new_items, event=event, durable=durable)
        self._logger.warning(
            "Reconciled in-flight outward action(s) on recovery to outcome_unknown. "
            "event=pending_report_in_flight_reconciled_outcome_unknown task_id=%s count=%d action_ids=%s",
            task_id,
            len(reconciled),
            ",".join(r["action_id"] for r in reconciled),
        )
        return reconciled

    def drop_held_actions_on_custody_loss(
        self,
        task_id: str,
        *,
        reason: str = "custody_moved",
        close_task: bool = True,
        durable: bool = True,
    ) -> list[dict[str, Any]]:
        """Drop never-sent ``held`` outward actions when ``custody.moved`` ends this holder's custody (Decision 51, C39).

        Preserves ``sent``, ``completed``, and ``outcome_unknown`` entries so audit and crash-recovery
        evidence is never lost, while removing every ``held`` outward action so it can never fire after
        custody moved to another holder.
        """

        now_iso = format_timestamp(_utc(self._clock()))
        dropped: list[dict[str, Any]] = []
        with self._lock:
            task = self._ledger.get_task(task_id)
            if task is None:
                return []
            kept: list[dict[str, Any]] = []
            for raw_item in task.held_actions:
                if not isinstance(raw_item, Mapping):
                    continue
                item = dict(raw_item)
                state = str(item.get("state") or "").strip().lower()
                if state in {"held", "held_back", "blocked"} and not item.get("_in_flight"):
                    dropped.append(item)
                else:
                    kept.append(item)
            if dropped:
                event = WorkLedgerEventAppend(
                    event_id=f"custody_loss_drop_held:{task_id}:{uuid.uuid4().hex[:8]}",
                    kind="held_actions_dropped_on_custody_loss",
                    effect="held_actions_dropped",
                    summary=f"Dropped {len(dropped)} held outward action(s) after custody loss ({reason}).",
                    task_id=task.task_id,
                    root_task_id=task.root_task_id,
                    person_ref=task.person_ref,
                    details={
                        "reason": str(reason or "custody_moved"),
                        "dropped_action_ids": [str(d.get("action_id") or "") for d in dropped],
                    },
                    now=now_iso,
                )
                self._persist_task_fields(task, held_actions=kept, event=event, durable=durable)
            if close_task and task.state not in {"completed", "partial", "failed", "cancelled", "closed"}:
                self._ledger.close_task(
                    task_id=task.task_id,
                    terminal_state="cancelled",
                    durable=durable,
                )
        if dropped:
            self._logger.info(
                "Dropped held outward action(s) after custody loss so at most one outward effect occurs. "
                "event=pending_report_held_actions_dropped_custody_loss task_id=%s reason=%s count=%d action_ids=%s",
                task_id,
                reason,
                len(dropped),
                ",".join(str(d.get("action_id") or "") for d in dropped),
            )
        return dropped

    def wire_assumptions(self, task_id: str) -> list[dict[str, Any]]:
        """Return contract-valid wire ``Assumption`` dicts for ``task_id``."""

        task = self._ledger.get_task(task_id)
        if task is None:
            return []
        return encode_wire_assumptions(task.assumptions)

    def wire_held_actions(self, task_id: str) -> list[dict[str, Any]]:
        """Return contract-valid wire ``HeldAction`` dicts for ``task_id``."""

        task = self._ledger.get_task(task_id)
        if task is None:
            return []
        return encode_wire_held_actions(task.held_actions)

    # -- Running UA1_BLOBS checkpoints & periodic task.progress (C23, C25) --------

    async def write_checkpoint(
        self,
        task_id: str,
        *,
        status: str,
        state: str = "working",
        summary: Optional[str] = None,
        extra_state: Optional[Mapping[str, Any]] = None,
        blobs: Optional[BlobStore] = None,
        owner: Optional[BlobOwner] = None,
        now: Optional[datetime] = None,
        durable: bool = True,
    ) -> Optional[dict[str, Any]]:
        """Persist a running checkpoint blob to ``UA1_BLOBS`` and update ``WorkLedger.checkpoint_ref``."""

        moment = _utc(now) if now is not None else _utc(self._clock())
        now_iso = format_timestamp(moment)
        task = self._require_task(task_id)
        wire_assumptions = encode_wire_assumptions(task.assumptions)
        wire_held = encode_wire_held_actions(task.held_actions)
        rework = [
            {
                "assumption_id": m.assumption_id,
                "affects": list(m.affects),
                "correction_text": m.correction_text,
                "marked_at": m.marked_at,
            }
            for m in self.list_rework_markers(task_id)
        ]
        resolved_summary = (summary or status or task.history_summary or state).strip()[:SHORT_TEXT_MAX]
        # C29: Deterministic content-addressed payload without volatile recorded_at so unchanged
        # checkpoints reuse the existing checkpoint_ref with zero blob uploads or ledger churn.
        payload: dict[str, Any] = {
            "schema_version": 1,
            "task_id": task.task_id,
            "root_task_id": task.root_task_id,
            "status": (status or state).strip()[:SHORT_TEXT_MAX],
            "state": state,
            "intent_version": task.intent_version,
            "history_summary": resolved_summary,
            "assumptions": wire_assumptions,
            "held_actions": wire_held,
            "rework_markers": rework,
        }
        if extra_state:
            payload["extra_state"] = dict(extra_state)

        canonical_bytes = json.dumps(
            payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        content_sha256 = sha256_unpadded(canonical_bytes)
        if (
            isinstance(task.checkpoint_ref, Mapping)
            and str(task.checkpoint_ref.get("sha256") or "") == content_sha256
        ):
            return dict(task.checkpoint_ref)

        new_ref: Optional[dict[str, Any]] = None
        if blobs is not None and owner is not None:
            try:
                new_ref = await store_checkpoint_blob(
                    blobs,
                    owner=owner,
                    payload=payload,
                    name=f"checkpoint_{task.task_id}.json",
                )
            except (BlobError, RuntimeError, OSError) as exc:
                self._logger.warning(
                    "Could not upload running checkpoint to UA1_BLOBS; retaining local state. "
                    "event=checkpoint_blob_store_deferred task_id=%s error=%s",
                    task_id,
                    exc,
                )
                new_ref = None

        with self._lock:
            fresh_task = self._require_task(task_id)
            if (
                new_ref is None
                and (fresh_task.history_summary or "") == resolved_summary
            ):
                return dict(fresh_task.checkpoint_ref) if isinstance(fresh_task.checkpoint_ref, Mapping) else None
            effective_ref = new_ref if new_ref is not None else fresh_task.checkpoint_ref
            event = WorkLedgerEventAppend(
                event_id=f"ckpt:{task_id}:{content_sha256[:12]}:{uuid.uuid4().hex[:6]}",
                kind=EVENT_CHECKPOINT_RECORDED,
                effect="checkpoint_recorded",
                summary=f"Checkpoint saved: {resolved_summary[:120]}",
                task_id=fresh_task.task_id,
                root_task_id=fresh_task.root_task_id,
                person_ref=fresh_task.person_ref,
                details={
                    "uploaded": new_ref is not None,
                    "sha256": new_ref.get("sha256") if isinstance(new_ref, Mapping) else None,
                    "state": state,
                },
                now=now_iso,
            )
            self._persist_task_fields(
                fresh_task,
                checkpoint_ref=new_ref,
                history_summary=resolved_summary,
                event=event,
                durable=durable,
            )
            return dict(effective_ref) if isinstance(effective_ref, Mapping) else None

    def record_checkpoint_ref(
        self,
        task_id: str,
        *,
        checkpoint_ref: Mapping[str, Any],
        summary: Optional[str] = None,
        durable: bool = True,
    ) -> dict[str, Any]:
        """Persist a verified external ``UA1_BLOBS`` checkpoint ref (e.g. reassignment ``from_checkpoint``)."""

        ref_dict = dict(checkpoint_ref)
        sha = str(ref_dict.get("sha256") or "").strip()
        now_iso = format_timestamp(_utc(self._clock()))
        with self._lock:
            task = self._require_task(task_id)
            resolved_summary = (
                str(summary or "").strip()
                or task.history_summary
                or f"Resuming from checkpoint {ref_dict.get('name') or sha[:12]}"
            )[:_NOTE_TEXT_MAX]
            event = WorkLedgerEventAppend(
                event_id=f"ckpt_ref:{task_id}:{sha[:12] or uuid.uuid4().hex[:8]}",
                kind=EVENT_CHECKPOINT_RECORDED,
                effect="checkpoint_recorded",
                summary=f"Checkpoint received: {resolved_summary[:120]}",
                task_id=task.task_id,
                root_task_id=task.root_task_id,
                person_ref=task.person_ref,
                details={
                    "uploaded": True,
                    "sha256": sha or None,
                    "source": "reassignment",
                },
                now=now_iso,
            )
            self._persist_task_fields(
                task,
                checkpoint_ref=ref_dict,
                history_summary=resolved_summary,
                event=event,
                durable=durable,
            )
        return ref_dict

    async def maybe_emit_periodic_progress(
        self,
        task_id: str,
        *,
        send_progress: Callable[..., Awaitable[Any]],
        custody_token: int,
        reply_target: str,
        reply_id: str,
        status: str,
        state: str = "working",
        agent: Any = None,
        expected_finish: Optional[datetime | str] = None,
        steering_seen: Optional[str] = None,
        checkpoint_interval_seconds: Optional[int] = None,
        blobs: Optional[BlobStore] = None,
        owner: Optional[BlobOwner] = None,
        outbox_repository: Any = None,
        owner_scope: Optional[str] = None,
        extra_state: Optional[Mapping[str, Any]] = None,
        now: Optional[datetime] = None,
        force: bool = False,
        durable: bool = True,
    ) -> Optional[int]:
        """Emit a monotonic ``task.progress`` checkpoint when ``checkpoint_interval_seconds`` has elapsed (C23, C25, C29)."""

        moment = _utc(now) if now is not None else _utc(self._clock())
        now_iso = format_timestamp(moment)
        interval = resolve_checkpoint_interval_seconds(agent, override=checkpoint_interval_seconds)
        task = self._require_task(task_id)
        last_at = parse_utc_opt(task.last_progress_at)
        if not force and last_at is not None:
            if (moment - last_at).total_seconds() < interval:
                return None

        token = max(1, int(custody_token))
        # C29: Coalesce periodic progress while an unsent task.progress row for this task is
        # already queued in the outbox (e.g., while cut off) so outbox rows do not accumulate.
        resolved_outbox_repo = outbox_repository
        resolved_owner_scope = owner_scope
        if resolved_outbox_repo is None and agent is not None:
            bridge = getattr(agent, "_protocol1_work_bridge", None)
            outbox = getattr(bridge, "_outbox", None) if bridge is not None else None
            if outbox is not None:
                resolved_outbox_repo = getattr(outbox, "repository", None)
                resolved_owner_scope = getattr(outbox, "owner_scope", None)
        if not force and resolved_outbox_repo is not None and resolved_owner_scope:
            lister = getattr(resolved_outbox_repo, "list_active_for_task", None)
            if callable(lister):
                active_rows = lister(resolved_owner_scope, task_id)
                if any(getattr(row, "kind", None) == "task.progress" for row in active_rows):
                    # C33: Still keep the local checkpoint fresh (content-hashed, no-op when unchanged)
                    # and leave last_progress_at untouched so the very first pass after the queued row
                    # drains on reconnect immediately emits fresh progress without waiting a full interval.
                    await self.write_checkpoint(
                        task_id,
                        status=status,
                        state=state,
                        extra_state=extra_state,
                        blobs=blobs,
                        owner=owner,
                        now=moment,
                        durable=durable,
                    )
                    return None

        checkpoint_ref = await self.write_checkpoint(
            task_id,
            status=status,
            state=state,
            extra_state=extra_state,
            blobs=blobs,
            owner=owner,
            now=moment,
            durable=durable,
        )
        next_seq = self._ledger.allocate_progress_sequence(
            task_id,
            custody_token=token,
            emitted_at=now_iso,
            durable=durable,
        )
        assumptions = self.wire_assumptions(task_id)
        held_actions = self.wire_held_actions(task_id)
        await send_progress(
            task_id=task_id,
            custody_token=token,
            sequence=next_seq,
            state=state,
            reply_target=reply_target,
            reply_id=reply_id,
            summary=status,
            checkpoint=checkpoint_ref,
            assumptions=assumptions,
            held_actions=held_actions,
            expected_finish=expected_finish,
            steering_seen=steering_seen,
        )
        fresh = self._require_task(task_id)
        event = WorkLedgerEventAppend(
            event_id=f"progress:{task_id}:{token}:{next_seq}:{uuid.uuid4().hex[:8]}",
            kind=EVENT_PROGRESS_CHECKPOINT_EMITTED,
            effect="progress_checkpoint_emitted",
            summary=f"Emitted task.progress checkpoint seq={next_seq}: {status[:100]}",
            task_id=fresh.task_id,
            root_task_id=fresh.root_task_id,
            person_ref=fresh.person_ref,
            details={
                "sequence": next_seq,
                "custody_token": token,
                "state": state,
                "emitted_at": now_iso,
                "has_checkpoint_ref": checkpoint_ref is not None,
            },
            now=now_iso,
        )
        self._ledger.apply_changes(WorkLedgerChanges(events=(event,)), durable=durable)
        return next_seq

    # -- Cut-off deadline evaluation & partial-result builder (C23) ---------------

    def evaluate_cutoff_deadline(
        self,
        task_id: str,
        *,
        now: Optional[datetime] = None,
        is_cut_off: bool = True,
        agent: Any = None,
        custody_token: int = 1,
        sequence: int = 1,
        default_action: Optional[str] = None,
        delivery_ref: Optional[str] = None,
        conversation_id: Optional[str] = None,
        require_delivery_ref: bool = False,
        answer_text: Optional[str] = None,
        missing_summary: Optional[str] = None,
        artifacts: Sequence[Mapping[str, Any]] = (),
        steering_seen: Optional[str] = None,
        durable: bool = True,
    ) -> DeadlineEvaluationResult:
        """Evaluate ``task.deadline_at`` while cut off and build typed ``partial_result`` / ``stop`` / ``continue``."""

        moment = _utc(now) if now is not None else _utc(self._clock())
        task = self._require_task(task_id)
        deadline_dt = parse_utc_opt(task.deadline_at)
        if not is_cut_off or deadline_dt is None or moment < deadline_dt:
            return DeadlineEvaluationResult(
                action="none",
                deadline_at=deadline_dt,
                should_stop_work=False,
                reason="Holder is connected or deadline not yet reached.",
            )
        resolved_default = resolve_cutoff_deadline_action(agent, override=default_action)
        raw_rule = (task.deadline_rule or resolved_default).strip()
        rule = raw_rule if raw_rule in VALID_CUTOFF_DEADLINE_ACTIONS else resolved_default
        now_iso = format_timestamp(moment)
        wire_assumptions = encode_wire_assumptions(task.assumptions)
        wire_held = encode_wire_held_actions(task.held_actions)
        rework_markers = self.list_rework_markers(task_id)

        if rule == "continue":
            continue_key = (task.task_id, str(task.deadline_at or ""))
            if continue_key not in self._deadline_continue_noted:
                self._deadline_continue_noted.add(continue_key)
                event = WorkLedgerEventAppend(
                    event_id=f"deadline_continue:{task_id}:{task.deadline_at}",
                    kind=EVENT_CUTOFF_DEADLINE_TRIGGERED,
                    effect="deadline_continue",
                    summary=f"Cut-off deadline {task.deadline_at} passed; continuing work per rule='continue'.",
                    task_id=task.task_id,
                    root_task_id=task.root_task_id,
                    person_ref=task.person_ref,
                    details={"rule": "continue", "deadline_at": task.deadline_at},
                    now=now_iso,
                )
                self._ledger.apply_changes(WorkLedgerChanges(events=(event,)), durable=durable)
            return DeadlineEvaluationResult(
                action="continue",
                deadline_at=deadline_dt,
                should_stop_work=False,
                reason="Deadline passed while cut off; continuing work per deadline rule 'continue'.",
            )

        if require_delivery_ref and not (delivery_ref and delivery_ref.strip()):
            raise ValueError("Cut-off deadline task.result to a gateway edge requires a non-empty delivery_ref.")

        token = max(1, int(custody_token))
        seq = max(1, int(sequence))
        body: dict[str, Any] = {
            "task_id": task.task_id,
            "sequence": seq,
        }
        if delivery_ref and delivery_ref.strip():
            body["delivery_ref"] = delivery_ref.strip()
        if conversation_id and conversation_id.strip():
            body["conversation_id"] = conversation_id.strip()
        if task.intent_version >= 0:
            body["intent_version"] = int(task.intent_version)
        if steering_seen and steering_seen.strip():
            body["steering_seen"] = steering_seen.strip()
        if wire_assumptions:
            body["assumptions"] = wire_assumptions

        if rule == "stop":
            body["summary"] = "Stopped at cut-off deadline per task rule."
            body["outcome"] = {
                "state": "cancelled",
                "custody_token": token,
                "reason": "stopped",
            }
            validated = TaskResultBody.model_validate(body).model_dump(mode="json", exclude_none=True)
            event = WorkLedgerEventAppend(
                event_id=f"deadline_stop:{task_id}:{task.deadline_at}",
                kind=EVENT_CUTOFF_DEADLINE_TRIGGERED,
                effect="deadline_stop",
                summary=f"Stopped task at cut-off deadline {task.deadline_at} per rule='stop'.",
                task_id=task.task_id,
                root_task_id=task.root_task_id,
                person_ref=task.person_ref,
                details={
                    "rule": "stop",
                    "deadline_at": task.deadline_at,
                    "sequence": seq,
                    "custody_token": token,
                },
                now=now_iso,
            )
            self._ledger.apply_changes(WorkLedgerChanges(events=(event,)), durable=durable)
            return DeadlineEvaluationResult(
                action="stop",
                deadline_at=deadline_dt,
                should_stop_work=True,
                reason="Cut-off deadline reached; stopped cleanly per deadline rule 'stop'.",
                task_result_body=validated,
            )

        # rule == "partial_result"
        resolved_answer = (
            str(answer_text or "").strip()
            or (task.history_summary or "").strip()
            or "Partial work prepared at the cut-off deadline."
        )
        missing_parts: list[str] = []
        if missing_summary and missing_summary.strip():
            missing_parts.append(missing_summary.strip())
        if wire_held:
            held_names = ", ".join(h["action_type"] for h in wire_held[:5])
            missing_parts.append(f"Held/unfinished outward actions ({len(wire_held)}): {held_names}.")
        if rework_markers:
            rework_parts = ", ".join(
                f"{m.assumption_id}({','.join(m.affects) or 'task'})" for m in rework_markers[:5]
            )
            missing_parts.append(f"Pending assumption rework: {rework_parts}.")
        resolved_missing = (
            " ".join(missing_parts).strip()
            or "Remaining work could not be completed before the cut-off deadline."
        )[:_NOTE_TEXT_MAX]

        outcome: dict[str, Any] = {
            "state": "partial",
            "custody_token": token,
            "answer": {"form": "text", "text": resolved_answer},
            "missing": resolved_missing,
        }
        if artifacts:
            outcome["artifacts"] = [dict(art) for art in artifacts[:MAX_LIST_ITEMS]]
        body["summary"] = "Partial result prepared at cut-off deadline."
        body["outcome"] = outcome
        validated_partial = TaskResultBody.model_validate(body).model_dump(mode="json", exclude_none=True)
        event = WorkLedgerEventAppend(
            event_id=f"deadline_partial:{task_id}:{task.deadline_at}",
            kind=EVENT_CUTOFF_DEADLINE_TRIGGERED,
            effect="deadline_partial_result",
            summary=f"Prepared partial task.result at cut-off deadline {task.deadline_at}.",
            task_id=task.task_id,
            root_task_id=task.root_task_id,
            person_ref=task.person_ref,
            details={
                "rule": "partial_result",
                "deadline_at": task.deadline_at,
                "sequence": seq,
                "custody_token": token,
            },
            now=now_iso,
        )
        self._ledger.apply_changes(WorkLedgerChanges(events=(event,)), durable=durable)
        return DeadlineEvaluationResult(
            action="partial_result",
            deadline_at=deadline_dt,
            should_stop_work=True,
            reason="Cut-off deadline reached; prepared typed partial task.result.",
            task_result_body=validated_partial,
        )

    # -- Pending report view ------------------------------------------------------

    def get_pending_report(
        self,
        task_id: str,
        *,
        outbox_repository: Any = None,
        owner_scope: Optional[str] = None,
        custody_window: Optional[Mapping[str, Any]] = None,
        last_host_record_at: Optional[datetime] = None,
        disconnected_since: Optional[datetime] = None,
        now: Optional[datetime] = None,
    ) -> PendingReportSnapshot:
        """Assemble the holder's durable pending report for ``task_id`` (11A.10)."""

        moment = _utc(now) if now is not None else _utc(self._clock())
        task = self._require_task(task_id)
        owed: list[OwedOutput] = []
        target_desc = (
            f"{task.requester_target}:{task.requester_id}"
            if task.requester_target and task.requester_id
            else (task.requester_id or "requester")
        )
        if task.is_open:
            owed.append(OwedOutput(kind="task.result", target=target_desc, status="owed"))

        outbox_count = 0
        if outbox_repository is not None and owner_scope:
            lister = getattr(outbox_repository, "list_active_for_task", None)
            if callable(lister):
                queued_entries = lister(owner_scope, task_id)
                outbox_count = len(queued_entries)
                for entry in queued_entries:
                    owed.append(
                        OwedOutput(
                            kind=str(entry.kind),
                            target=str(entry.primary_subject),
                            status=(
                                "queued_pending_sign"
                                if getattr(entry, "is_pending_sign", False)
                                else "queued_pending"
                            ),
                            message_id=str(entry.message_id),
                        )
                    )

        in_flight = tuple(
            dict(item)
            for item in task.held_actions
            if isinstance(item, Mapping) and item.get("_in_flight")
        )
        return PendingReportSnapshot(
            task_id=task.task_id,
            owed_outputs=tuple(owed),
            outbox_queued_count=outbox_count,
            assumptions=tuple(encode_wire_assumptions(task.assumptions)),
            rework_markers=tuple(self.list_rework_markers(task_id)),
            held_actions=tuple(encode_wire_held_actions(task.held_actions)),
            in_flight_outward_actions=in_flight,
            checkpoint_ref=dict(task.checkpoint_ref) if isinstance(task.checkpoint_ref, Mapping) else None,
            history_summary=task.history_summary,
            last_progress_sequence=task.progress_sequence,
            last_progress_at=parse_utc_opt(task.last_progress_at),
            deadline_at=task.deadline_at,
            deadline_rule=task.deadline_rule,
            custody_window_expired=is_custody_window_expired(
                custody_window,
                now=moment,
                last_host_record_at=last_host_record_at,
                disconnected_since=disconnected_since,
            ),
        )


def get_pending_report_runtime(
    agent: Any,
    *,
    clock: Optional[Callable[[], datetime]] = None,
) -> Optional[PendingReportRuntime]:
    """Return the cached ``PendingReportRuntime`` for ``agent`` when ``agent`` has a ``WorkLedger``."""

    if agent is None:
        return None
    existing = getattr(agent, "_pending_report_runtime", None)
    if isinstance(existing, PendingReportRuntime):
        return existing
    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        return None
    resolved_clock = clock or getattr(agent, "_clock", None) or utc_now
    with _FALLBACK_LOCK:
        runtime: Optional[PendingReportRuntime] = None
        try:
            runtime = _FALLBACK_RUNTIMES.get(agent)
        except TypeError:
            runtime = None
        if runtime is None:
            runtime = PendingReportRuntime(ledger, clock=resolved_clock)
            try:
                _FALLBACK_RUNTIMES[agent] = runtime
            except TypeError:
                pass
            try:
                setattr(agent, "_pending_report_runtime", runtime)
            except Exception:  # noqa: BLE001 - frozen/slotted agent shim
                pass
        return runtime


def reconcile_task_in_flight_on_recovery(agent: Any, task_id: str) -> list[dict[str, Any]]:
    """Production startup-recovery hook reconciling crashed ``_in_flight`` outward markers to ``outcome_unknown`` (C23)."""

    runtime = get_pending_report_runtime(agent)
    if runtime is None or not task_id:
        return []
    return runtime.reconcile_in_flight_on_recovery(task_id)


def drop_held_actions_for_custody_loss(
    agent: Any,
    task_id: str,
    *,
    reason: str = "custody_moved",
) -> list[dict[str, Any]]:
    """Drop never-sent Decision 51 held outward actions for ``task_id`` on ``custody.moved`` (C39)."""

    runtime = get_pending_report_runtime(agent)
    if runtime is None or not task_id:
        return []
    return runtime.drop_held_actions_on_custody_loss(task_id, reason=reason, close_task=True)


def mark_steering_corrected_assumptions(
    agent: Any,
    *,
    task_id: str,
    guidance_text: str,
    steer_id: Optional[str] = None,
) -> list[ReworkMarker]:
    """Production steering hook marking open assumptions referenced by ``guidance_text`` for rework (C23)."""

    runtime = get_pending_report_runtime(agent)
    if runtime is None or not task_id or not guidance_text.strip():
        return []
    task = runtime.ledger.get_task(task_id)
    if task is None or not task.assumptions:
        return []
    markers: list[ReworkMarker] = []
    for item in task.assumptions:
        if not isinstance(item, Mapping):
            continue
        aid = str(item.get("assumption_id") or "").strip()
        if not aid:
            continue
        pattern = re.compile(rf"(?<![A-Za-z0-9_.-]){re.escape(aid)}(?![A-Za-z0-9_.-])")
        if pattern.search(guidance_text):
            markers.append(
                runtime.mark_assumption_rework(
                    task_id,
                    assumption_id=aid,
                    correction_text=guidance_text,
                    steer_id=steer_id,
                )
            )
    return markers


def _opaque_person_ref_for_checkpoint(
    agent: Any,
    task: WorkLedgerTaskRow,
    *,
    authority: Optional[Mapping[str, Any]] = None,
    schedule_run: Any = None,
) -> Optional[str]:
    """Resolve the verified opaque Protocol 1 ``person_ref`` for a running checkpoint blob.

    ``WorkLedgerTaskRow.person_ref`` stores canonical ``owner_person_id`` (C15), whereas
    ``team_services.blobs`` validates an opaque Protocol 1 ``person_ref`` via
    ``PeopleDirectory.person_by_ref``. Prefer the active turn's signed token/permit person
    reference, then map canonical ``person_id`` through the agent's ``PeopleDirectory``.
    """

    if isinstance(authority, Mapping):
        token_person = authority.get("person")
        if isinstance(token_person, str) and token_person.strip():
            return token_person.strip()
    if schedule_run is not None:
        permit = getattr(schedule_run, "permit", None)
        permit_person = getattr(permit, "person", None) if permit is not None else None
        if isinstance(permit_person, str) and permit_person.strip():
            return permit_person.strip()

    candidate = str(task.person_ref or "").strip()
    if not candidate:
        return None
    try:
        from custom_agents.access_runtime import runtime_access

        access = runtime_access(agent)
        service = access.service
        store = service.store if service is not None else None
        team_id = access.team_id
    except Exception:  # noqa: BLE001
        store = None
        team_id = ""
    if store is not None and team_id:
        record = store.team_person(team_id, candidate)
        if record is not None:
            resolved = str(getattr(record, "person_ref", "") or "").strip()
            if resolved:
                return resolved
        if store.team_person_by_ref(team_id, candidate) is not None:
            return candidate
        return None
    return candidate


async def _blob_owner_for_task(
    agent: Any,
    task: WorkLedgerTaskRow,
    *,
    authority: Optional[Mapping[str, Any]] = None,
    schedule_run: Any = None,
) -> BlobOwner:
    if task.root_task_id:
        opaque_person_ref = await asyncio.to_thread(
            _opaque_person_ref_for_checkpoint,
            agent,
            task,
            authority=authority,
            schedule_run=schedule_run,
        )
        if opaque_person_ref:
            return BlobOwner(request_id=task.root_task_id, person_ref=opaque_person_ref)
    agent_id = str(getattr(agent, "id", "") or task.owner_agent_id or "agent")
    return BlobOwner(agent_id=agent_id)


async def _task_info_best_effort(agent: Any, task_id: str) -> Any:
    manager = getattr(agent, "task_manager", None)
    getter = getattr(manager, "get_task_info", None) if manager is not None else None
    if not callable(getter):
        return None
    ops = getattr(manager, "operations_runtime", None)
    run_async = getattr(ops, "run", None) if ops is not None else None
    try:
        if callable(run_async):
            return await run_async(getter, task_id)
        return getter(task_id)
    except Exception:  # noqa: BLE001
        return None


def _progress_state_name_for_task(task_info: Any) -> str:
    raw_state = getattr(task_info, "state", None)
    if raw_state in {ProgressState.WAITING, ProgressState.PAUSED}:
        return "waiting"
    return "working"


async def run_holder_cutoff_pass(
    agent: Any,
    *,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Production periodic pass for held tasks: emit checkpoints (<=5m) and execute cut-off deadlines (C23)."""

    summary: dict[str, Any] = {"checkpoints_emitted": 0, "deadline_actions": []}
    runtime = get_pending_report_runtime(agent)
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if runtime is None or bridge is None:
        return summary

    clock_fn = getattr(agent, "_clock", None)
    moment = _utc(now) if now is not None else _utc(clock_fn() if callable(clock_fn) else utc_now())
    interval = resolve_checkpoint_interval_seconds(agent)
    blobs = getattr(bridge, "_blob_store", None)
    open_tasks = runtime.ledger.list_tasks(open_only=True)

    for task in open_tasks:
        try:
            req_target = str(task.requester_target or "").strip()
            req_id = str(task.requester_id or "").strip()
            if req_target not in {"agent", "edge"} or not req_id:
                continue
            task_info = await _task_info_best_effort(agent, task.task_id)
            if task_info is not None and bool(getattr(task_info, "awaiting_custody", False)):
                continue
            if (
                task_info is not None
                and getattr(getattr(task_info, "meta", None), "manager_escalation", None) is not None
            ):
                # Synthetic lead turns admitted from protocol 1 task.report / task.question have no
                # team_services task.request custody row and must never emit task.progress or cut-off results.
                continue
            custody_token = int(getattr(task_info, "custody_token", 0) or 0)
            if custody_token < 1:
                custody_token = max(1, int(task.progress_custody_token or 1))
            gw = getattr(getattr(task_info, "meta", None), "gateway_context", None) if task_info is not None else None
            delivery_ref = getattr(gw, "delivery_ref", None) if gw is not None else None
            conversation_id = getattr(getattr(task_info, "meta", None), "conversation_id", None) if task_info is not None else None
            raw_token = getattr(gw, "task_context", None) if gw is not None else None
            authority = (
                raw_token.model_dump(mode="json", exclude_none=True)
                if isinstance(raw_token, AuthorityTokenRecord)
                else None
            )
            schedule_run = getattr(gw, "schedule_run", None) if gw is not None else None
            steering_seen: Optional[str] = None
            if task_info is not None and getattr(getattr(task_info, "task", None), "execution_history", None):
                for entry in reversed(task_info.task.execution_history):
                    details = getattr(entry, "details", None)
                    if isinstance(details, Mapping):
                        sid = str(details.get("steering_id") or details.get("steer_id") or "").strip()
                        if sid:
                            steering_seen = sid
                            break

            cut_off = is_agent_host_cut_off(agent, task_id=task.task_id, now=moment)
            # 1. Check cut-off deadline first (only triggers when actually cut off).
            if task.deadline_at and cut_off:
                deadline_dt = parse_utc_opt(task.deadline_at)
                if deadline_dt is not None and moment >= deadline_dt:
                    resolved_rule = (task.deadline_rule or resolve_cutoff_deadline_action(agent)).strip()
                    if resolved_rule not in VALID_CUTOFF_DEADLINE_ACTIONS:
                        resolved_rule = resolve_cutoff_deadline_action(agent)
                    if (
                        resolved_rule in {"partial_result", "stop"}
                        and req_target == "edge"
                        and not (isinstance(delivery_ref, str) and delivery_ref.strip())
                    ):
                        _LOGGER.warning(
                            "Skipping cut-off deadline %s for edge task without delivery_ref before "
                            "allocating progress_sequence. event=holder_cutoff_deadline_missing_delivery_ref "
                            "task_id=%s rule=%s",
                            resolved_rule,
                            task.task_id,
                            resolved_rule,
                        )
                    else:
                        # C31: Indexed O(1) lookup by deterministic event_id so crash-retry dedupe
                        # never misses even after >50 unrelated ledger events.
                        prior_seq: Optional[int] = None
                        if resolved_rule in {"partial_result", "stop"}:
                            trigger_event_id = (
                                f"deadline_partial:{task.task_id}:{task.deadline_at}"
                                if resolved_rule == "partial_result"
                                else f"deadline_stop:{task.task_id}:{task.deadline_at}"
                            )
                            prior_ev = runtime.ledger.get_event_by_id(trigger_event_id)
                            if prior_ev is not None and isinstance(prior_ev.details.get("sequence"), int):
                                prior_seq = int(prior_ev.details["sequence"])
                        if prior_seq is not None:
                            next_result_seq = prior_seq
                        elif resolved_rule in {"partial_result", "stop"}:
                            next_result_seq = runtime.ledger.allocate_progress_sequence(
                                task.task_id,
                                custody_token=custody_token,
                                emitted_at=format_timestamp(moment),
                                durable=True,
                            )
                        else:
                            next_result_seq = max(1, task.progress_sequence)
                        dl_res = runtime.evaluate_cutoff_deadline(
                            task.task_id,
                            now=moment,
                            is_cut_off=True,
                            agent=agent,
                            custody_token=custody_token,
                            sequence=next_result_seq,
                            delivery_ref=delivery_ref,
                            conversation_id=conversation_id,
                            require_delivery_ref=(req_target == "edge"),
                            steering_seen=steering_seen,
                        )
                        if dl_res.action != "none":
                            summary["deadline_actions"].append({"task_id": task.task_id, "action": dl_res.action})
                        if dl_res.should_stop_work and dl_res.task_result_body is not None:
                            await _finalize_cutoff_deadline_stop(
                                agent,
                                bridge=bridge,
                                runtime=runtime,
                                task=task,
                                task_info=task_info,
                                dl_res=dl_res,
                                reply_target=req_target,
                                reply_id=req_id,
                                authority=authority,
                                schedule_run=schedule_run,
                            )
                            continue

            # 2. Emit periodic task.progress checkpoint when interval has elapsed.
            if callable(getattr(bridge, "send_task_progress", None)):
                emitted_seq = await runtime.maybe_emit_periodic_progress(
                    task.task_id,
                    send_progress=bridge.send_task_progress,
                    custody_token=custody_token,
                    reply_target=req_target,
                    reply_id=req_id,
                    status=task.history_summary or "Working on task",
                    state=_progress_state_name_for_task(task_info),
                    agent=agent,
                    steering_seen=steering_seen,
                    checkpoint_interval_seconds=interval,
                    blobs=blobs,
                    owner=await _blob_owner_for_task(
                        agent,
                        task,
                        authority=authority,
                        schedule_run=schedule_run,
                    ),
                    now=moment,
                )
                if emitted_seq is not None:
                    summary["checkpoints_emitted"] += 1
        except Exception:  # noqa: BLE001
            _LOGGER.warning(
                "Holder cut-off pass failed for task; isolating failure and continuing remaining tasks. "
                "event=holder_cutoff_pass_task_failed task_id=%s",
                task.task_id,
                exc_info=True,
            )

    return summary


async def _finalize_cutoff_deadline_stop(
    agent: Any,
    *,
    bridge: Any,
    runtime: PendingReportRuntime,
    task: WorkLedgerTaskRow,
    task_info: Any,
    dl_res: DeadlineEvaluationResult,
    reply_target: str,
    reply_id: str,
    authority: Optional[Mapping[str, Any]],
    schedule_run: Any,
) -> None:
    """Publish the prepared cut-off deadline result idempotently, cancel any live turn via
    ``stop_task_execution(send_response=False)``, and close the ledger row (C27, C31, C33).

    Both ``partial_result`` and ``stop`` send their pre-validated ``TaskResultBody`` (carrying
    the allocated monotonic ``sequence``) through ``send_prepared_task_result`` first so crash
    retries always hit the exact wire idempotency key, then invoke ``stop_task_execution`` with
    ``send_response=False`` to cancel any live turn, cascade to subtasks, and write the
    ``TaskTerminalizationRecord`` for archiving. Note: for ``partial_result``, the local
    ``TaskManager`` stop records ``CANCELLED`` while the wire ``task.result`` and ``WorkLedger``
    record ``partial``.
    """

    from custom_agents.control_runtime import stop_task_execution
    from custom_agents.turn_registry import running_turn_works

    command_id = f"cutoff_deadline:{task.task_id}:{task.deadline_at}"
    stop_reasons = getattr(agent, "_stop_reasons_by_task_id", None)
    if isinstance(stop_reasons, dict):
        stop_reasons[task.task_id] = dl_res.reason
    hold_registry = getattr(agent, "_worker_hold_registry", None)
    if hold_registry is not None and callable(getattr(hold_registry, "mark_stopped", None)):
        hold_registry.mark_stopped(task.task_id)

    has_stop_runtime = (
        task_info is not None
        and getattr(getattr(agent, "task_manager", None), "operations_runtime", None) is not None
    )
    terminal_ledger_state = "partial" if dl_res.action == "partial_result" else "cancelled"
    try:
        send_prepared = getattr(bridge, "send_prepared_task_result", None)
        if callable(send_prepared) and dl_res.task_result_body is not None:
            await send_prepared(
                body=dl_res.task_result_body,
                reply_target=reply_target,
                reply_id=reply_id,
                authority=authority,
                schedule_run=schedule_run,
            )
        if has_stop_runtime:
            await stop_task_execution(
                agent,
                task_info=task_info,
                reason=dl_res.reason,
                cascade_to_subtasks=True,
                command_id=command_id,
                send_response=False,
            )
        runtime.ledger.close_task(
            task_id=task.task_id,
            terminal_state=terminal_ledger_state,
            durable=True,
        )
    finally:
        if isinstance(stop_reasons, dict):
            still_running = any(
                work.task_id == task.task_id
                and work.turn_owner is not None
                and not work.turn_owner.done()
                for work in running_turn_works(agent)
            )
            if not still_running:
                stop_reasons.pop(task.task_id, None)


__all__ = [
    "CUSTODY_WINDOW_EXPIRED_HOLD_NOTE",
    "CUTOFF_DISCONNECT_GRACE_SECONDS",
    "DeadlineEvaluationResult",
    "EVENT_ASSUMPTION_RECORDED",
    "EVENT_ASSUMPTION_REWORK_COMPLETED",
    "EVENT_ASSUMPTION_REWORK_MARKED",
    "EVENT_CHECKPOINT_RECORDED",
    "EVENT_CUTOFF_DEADLINE_TRIGGERED",
    "EVENT_IN_FLIGHT_RECONCILED",
    "EVENT_PROGRESS_CHECKPOINT_EMITTED",
    "OwedOutput",
    "PendingReportRuntime",
    "PendingReportSnapshot",
    "ReworkMarker",
    "get_pending_report_runtime",
    "is_agent_host_cut_off",
    "is_custody_window_expired",
    "is_task_custody_window_expired",
    "mark_steering_corrected_assumptions",
    "reconcile_task_in_flight_on_recovery",
    "normalize_action_id",
    "resolve_checkpoint_interval_seconds",
    "resolve_cutoff_deadline_action",
    "resolve_cutoff_waiting_settings",
    "run_holder_cutoff_pass",
]
