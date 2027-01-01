"""Subtask watchdog and reconciliation helpers for UniversalAgent."""

from __future__ import annotations

from custom_agents.agent_runtime_state import parse_iso_timestamp
from custom_agents._ports import EXECUTION_LANES_RUNTIME_PORT
from custom_agents.strands_parts import task_strands_messages
from custom_agents._ports import TURN_CONTEXT_PORT
from custom_messages.records.task_results import TaskResultUpdate

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, List, Mapping, Optional, Sequence

from default_values import MAX_UNREACHABLE_OVERDUE_SECONDS

from custom_agents.control_runtime import handle_interrupted_turn
from runtime_settings.cutoff_waiting_rules import resolve_cutoff_waiting_settings
from custom_agents.turn_failure_runtime import settle_failed_turn
from custom_agents.conversation_runtime import (
    background_compaction_scheduler_for_agent,
    finalize_conversation_turn,
)
from custom_agents.pending_work_runtime import schedule_pending_work
from custom_agents.task_terminalization_runtime import failure_reply_in_flight, mark_requester_notified_best_effort, mark_turn_finalized_best_effort, run_fail_task
from storage.team_custody_rules import valid_custody_token
from storage.task_records import TaskInfo
from storage.task_runtime_state import is_task_finished_for_manager
from storage.delegated_task_repository import DELEGATED_QUEUED, DELEGATED_RUNNING
from custom_messages.contracts.task_v1 import Task, TaskQuery, TaskStatus
from id_generation import new_id
from custom_messages.enums import (
    ExecutionPlanItemStatus,
    ExecutionUnknownStatus,
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    RuntimeBudgetPolicyMode,
    TaskHistoryImportance,
    TaskHistoryType,
)


SUBTASK_TIMEOUT_PROBE_THRESHOLDS: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 0.95)
SUBTASK_TIMEOUT_PROBE_ACTION = "delegated_subtask_timeout_probe"


@dataclass(frozen=True)
class StandInWatchdogResult:
    """Factual stand-in evaluation summary for one watchdog pass (11A.10, C04)."""

    evaluated_subtask_ids: frozenset[str] = frozenset()
    woken_parent_task_ids: tuple[str, ...] = ()
    overdue_subtask_ids: tuple[str, ...] = ()
    abandoned_subtask_ids: tuple[str, ...] = ()


_MISSING_ROSTER_REFRESH_INTERVAL_SECONDS = 60.0


def _resolve_team_agents(agent: Any, team_view_reader: Any, explicit: Any = None) -> Any:
    if explicit is not None:
        return explicit
    for candidate in (
        getattr(agent, "_team_agents", None),
        getattr(agent.protocol1.agent_host, "team_agents", None),
        getattr(getattr(team_view_reader, "_host", None), "team_agents", None),
    ):
        if candidate is not None:
            return candidate
    return None


async def _resolve_holder_reachability(
    agent: Any,
    team_view_reader: Any,
    holder_agent_id: Optional[str],
    *,
    now: datetime,
    team_agents: Any = None,
) -> tuple[Optional[bool], Optional[datetime]]:
    """Infer ``(holder_reachable, departed_at_utc)`` from ``TeamViewReader``, ``TeamAgents``, and heartbeats (C14, C15, C16).

    - Never treats an uncaught-up ``TeamViewReader`` (``cache_age_seconds() is None``) or a truly
      never-seen remote-installation holder as unreachable.
    - Rate-limits direct KV refresh lookups for missing holders to at most once per
      ``_MISSING_ROSTER_REFRESH_INTERVAL_SECONDS`` per holder (C15).
    - Distinguishes holders deleted from the roster because they left for good
      (``TeamAgents.left_for_good``) or have stale/exiting local heartbeats (``stores.agent_state_store``)
      from remote holders never seen on this team (C16).
    """

    from custom_agents.work_ledger import parse_utc_opt
    from custom_messages.team_view_keys import UNREACHABLE_ROSTER_AVAILABILITIES

    cleaned = str(holder_agent_id or "").strip()
    if not cleaned:
        return None, None
    if team_view_reader is not None:
        cache_age_fn = getattr(team_view_reader, "cache_age_seconds", None)
        if callable(cache_age_fn):
            try:
                if cache_age_fn(now=now) is None:
                    return None, None
            except TypeError:
                if cache_age_fn() is None:
                    return None, None
        entry: Any = None
        roster_fn = getattr(team_view_reader, "roster_agent", None)
        if callable(roster_fn):
            entry = roster_fn(cleaned)
        if entry is None:
            lookup_fn = getattr(team_view_reader, "lookup_roster_agent", None)
            if callable(lookup_fn):
                refresh_cache: Optional[dict[str, datetime]] = getattr(
                    agent, "_standin_missing_roster_refresh_at", None
                )
                if not isinstance(refresh_cache, dict):
                    refresh_cache = {}
                    try:
                        setattr(agent, "_standin_missing_roster_refresh_at", refresh_cache)
                    except Exception:  # noqa: BLE001
                        refresh_cache = None
                last_refresh = refresh_cache.get(cleaned) if refresh_cache is not None else None
                due_refresh = (
                    last_refresh is None
                    or (now - last_refresh).total_seconds() >= _MISSING_ROSTER_REFRESH_INTERVAL_SECONDS
                )
                if due_refresh:
                    if refresh_cache is not None:
                        refresh_cache[cleaned] = now
                    try:
                        entry = await lookup_fn(cleaned, refresh=True)
                    except Exception as exc:  # noqa: BLE001
                        agent_logger = agent.logger
                        if agent_logger is not None:
                            agent_logger.warning(
                                "Failed to refresh TeamViewReader roster entry for stand-in reachability check. "
                                "event=standin_roster_refresh_failed agent_id=%s holder=%s error=%s",
                                getattr(agent, "id", "-"),
                                cleaned,
                                exc,
                            )
                        entry = None
        if entry is not None:
            avail = str(getattr(entry, "availability", "") or "").strip().lower()
            if not avail:
                return None, None
            return (avail not in UNREACHABLE_ROSTER_AVAILABILITIES), None

    # C16: Entry missing from roster (or no TeamViewReader). Distinguish a holder that left for good
    # (roster entry deleted by sync_roster_changes) from a remote holder never seen on this team.
    resolved_agents = _resolve_team_agents(agent, team_view_reader, team_agents)
    if resolved_agents is not None:
        left_fn = getattr(resolved_agents, "left_for_good", None)
        if callable(left_fn) and left_fn(cleaned):
            departed_at: Optional[datetime] = None
            departed_fn = getattr(resolved_agents, "departed_agent", None)
            if callable(departed_fn):
                dep = departed_fn(cleaned)
                if dep is not None:
                    departed_at = parse_utc_opt(
                        getattr(dep, "departed_at", None) or getattr(dep, "at", None)
                    )
            return False, departed_at

    # Secondary factual signal even when TeamViewReader is present but missed the entry:
    # local AgentStateStore heartbeats (C16).
    state_store = agent.stores.agent_state_store
    get_by_id = getattr(state_store, "get_by_id", None)
    if callable(get_by_id):
        try:
            status = await asyncio.to_thread(get_by_id, cleaned)
        except Exception as exc:  # noqa: BLE001
            agent_logger = agent.logger
            if agent_logger is not None:
                agent_logger.warning(
                    "Failed to read local agent heartbeat for stand-in reachability check. "
                    "event=standin_heartbeat_lookup_failed agent_id=%s holder=%s error=%s",
                    getattr(agent, "id", "-"),
                    cleaned,
                    exc,
                )
            return None, None
        if status is None:
            return None, None
        last_seen = parse_utc_opt(getattr(status, "last_seen_at", None))
        if bool(getattr(status, "is_exiting", False)):
            return False, last_seen
        if last_seen is None:
            return None, None
        from custom_agents.agent_liveness import owner_gone_after

        if (now - last_seen) >= owner_gone_after(agent):
            return False, last_seen
        return True, None

    return None, None


def _unnotified_pending_late_work_ids(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    raw_late = metadata.get("late_work")
    if not isinstance(raw_late, list):
        return ()
    notified = {
        str(mid).strip()
        for mid in (metadata.get("late_work_notified_ids") or ())
        if str(mid or "").strip()
    }
    pending_new: list[str] = []
    for item in raw_late:
        if not isinstance(item, Mapping):
            continue
        if str(item.get("status") or "pending").strip().lower() != "pending":
            continue
        mid = str(item.get("message_id") or "").strip()
        if mid and mid not in notified:
            pending_new.append(mid)
    return tuple(pending_new)


def _split_wake_reasons(raw: Any) -> list[str]:
    if not isinstance(raw, str) or not raw.strip():
        return []
    return [part.strip() for part in raw.split(",") if part.strip()]


def _standin_wake_directive(items: Sequence[tuple[str, str, Optional[str], str, tuple[str, ...]]]) -> str:
    """Build a clear plain-language runtime instruction for waking a WAITING parent lead (C10)."""

    lines = [
        "Runtime instruction: One or more delegated subtasks need your decision based on factual stand-in status:",
    ]
    for label, subtask_id, holder, state, reasons in items:
        who = f" (holder {holder})" if holder else ""
        reason_text = ", ".join(reasons)
        lines.append(f"- {label} [{subtask_id}]{who}: state={state}, reason={reason_text}.")
    lines.append(
        "Check Your Work in your context and decide how to proceed: keep waiting (end this turn without "
        "a final answer), reassign or stop overdue work, adopt/merge/drop any pending late work, or answer "
        "the requester with partial results."
    )
    return "\n".join(lines)


async def evaluate_subtask_standins(
    agent: Any,
    *,
    now: Optional[datetime] = None,
    team_view_reader: Optional[Any] = None,
    team_agents: Optional[Any] = None,
    person_asked_subtasks: frozenset[str] = frozenset(),
    blocking_dependency_subtasks: frozenset[str] = frozenset(),
    unreachable_overdue_seconds: Optional[int] = None,
) -> StandInWatchdogResult:
    """Evaluate WorkLedger subtask stand-ins factually and wake WAITING leads only when needed (11A.10, C04, C10, C14).

    Never auto-fails unreachable or expected-offline subtasks; transitions open stand-ins across
    ``active`` / ``quiet`` / ``offline_as_expected`` / ``unreachable`` / ``overdue`` / ``abandoned``
    (past 7 days) strictly from liveness facts, progress timestamps, deadlines, and waiting rules.
    Records owed wakes durably on each ``S<n>`` label and clears them only after
    ``wake_parent_for_decision`` succeeds (keeping them when the parent's lane is busy or the
    parent is not yet ``WAITING``).
    """

    from custom_agents.delegation_wake import wake_parent_for_decision
    from custom_agents.work_ledger import (
        STANDIN_STATE_ABANDONED,
        STANDIN_STATE_OVERDUE,
        derive_standin_state,
        work_ledger_for_agent,
    )
    from storage.work_ledger_sql import (
        LABEL_KIND_SUBTASK,
        WorkLedgerChanges,
        WorkLedgerLabelStateUpdate,
    )

    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        return StandInWatchdogResult()

    now_utc = now if now is not None else datetime.now(timezone.utc)
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    else:
        now_utc = now_utc.astimezone(timezone.utc)

    resolved_overdue_secs, _, _ = resolve_cutoff_waiting_settings(agent)
    if unreachable_overdue_seconds is not None:
        resolved_overdue_secs = min(int(unreachable_overdue_seconds), MAX_UNREACHABLE_OVERDUE_SECONDS)

    reader = team_view_reader
    if reader is None:
        bridge = agent.protocol1.work_bridge
        sources_fn = getattr(bridge, "digest_sources", None)
        if callable(sources_fn):
            try:
                sources = sources_fn()
                if isinstance(sources, Mapping):
                    reader = sources.get("team_view_reader")
            except Exception as exc:  # noqa: BLE001
                agent_logger = agent.logger
                if agent_logger is not None:
                    agent_logger.warning(
                        "Failed to read digest_sources for TeamViewReader lookup during stand-in evaluation. "
                        "event=standin_digest_sources_failed agent_id=%s error=%s",
                        getattr(agent, "id", "-"),
                        exc,
                    )
                reader = None

    # C15: Bound SQL scan to open stand-ins plus only closed stand-ins that still owe a wake
    # or carry pending late work (never rescan full closed history on every 15s tick).
    all_standins = await asyncio.to_thread(
        ledger.list_subtask_standins,
        open_only=True,
        include_closed_with_pending_wakes=True,
    )
    if not all_standins:
        return StandInWatchdogResult()

    evaluated_ids: set[str] = set()
    evaluated_holders: set[str] = set()
    woken_parents: list[str] = []
    overdue_ids: list[str] = []
    abandoned_ids: list[str] = []
    # parent_task_id -> list of (label, subtask_id, holder, state, reasons, unnotified_late_ids)
    owed_by_parent: dict[str, list[tuple[str, str, Optional[str], str, tuple[str, ...], tuple[str, ...]]]] = {}

    for row in all_standins:
        subtask_id = row.record_id
        parent_task_id = row.task_id
        meta = dict(row.metadata or {})
        prior_owed_reasons = _split_wake_reasons(meta.get("wake_owed_reason"))
        unnotified_late_ids = _unnotified_pending_late_work_ids(meta)
        if not row.is_open:
            # Closed stand-ins (e.g. abandoned while parent lane was busy, or late work after supersession)
            # do not re-evaluate state, but still deliver any owed wake or unnotified late work.
            if not prior_owed_reasons and not unnotified_late_ids:
                continue
            reasons = list(prior_owed_reasons)
            if unnotified_late_ids and "late_work" not in reasons:
                reasons.append("late_work")
            if reasons != prior_owed_reasons:
                await asyncio.to_thread(
                    ledger.apply_changes,
                    WorkLedgerChanges(
                        label_updates=(
                            WorkLedgerLabelStateUpdate(
                                task_id=parent_task_id,
                                label_kind=LABEL_KIND_SUBTASK,
                                record_id=subtask_id,
                                state=None,
                                metadata_patch={"wake_owed_reason": ", ".join(reasons)},
                            ),
                        )
                    ),
                    durable=True,
                )
            holder = str(meta.get("holder") or "").strip() or None
            state_str = str(meta.get("standin_state") or row.state)
            owed_by_parent.setdefault(parent_task_id, []).append(
                (row.label, subtask_id, holder, state_str, tuple(reasons), unnotified_late_ids)
            )
            continue

        evaluated_ids.add(subtask_id)
        holder = str(meta.get("holder") or "").strip() or None
        if holder:
            evaluated_holders.add(holder)
        reachable, departed_at = await _resolve_holder_reachability(
            agent,
            reader,
            holder,
            now=now_utc,
            team_agents=team_agents,
        )
        if reachable is False and departed_at is not None and not meta.get("unreachable_since"):
            from custom_messages.wire.encoding import format_timestamp

            meta["unreachable_since"] = format_timestamp(departed_at)
        effective_overdue_secs = resolved_overdue_secs
        raw_agreement_secs = meta.get("agreement_overdue_seconds")
        if isinstance(raw_agreement_secs, int) and not isinstance(raw_agreement_secs, bool) and raw_agreement_secs > 0:
            effective_overdue_secs = min(int(raw_agreement_secs), MAX_UNREACHABLE_OVERDUE_SECONDS)

        evaluation = derive_standin_state(
            label_state=row.state,
            metadata=meta,
            now=now_utc,
            holder_reachable=reachable,
            unreachable_overdue_seconds=effective_overdue_secs,
            created_at=row.created_at,
            has_blocking_dependency=(subtask_id in blocking_dependency_subtasks),
            person_asked=(subtask_id in person_asked_subtasks),
        )

        parent_row = await asyncio.to_thread(ledger.get_task, parent_task_id)
        person_ref = parent_row.person_ref if parent_row is not None else None
        root_task_id = parent_row.root_task_id if parent_row is not None else parent_task_id

        await asyncio.to_thread(
            ledger.update_subtask_standin,
            parent_task_id=parent_task_id,
            subtask_id=subtask_id,
            evaluation=evaluation,
            now=now_utc,
            person_ref=person_ref,
            root_task_id=root_task_id,
        )

        if evaluation.state == STANDIN_STATE_OVERDUE:
            overdue_ids.append(subtask_id)
        elif evaluation.state == STANDIN_STATE_ABANDONED:
            abandoned_ids.append(subtask_id)

        reasons = list(prior_owed_reasons)
        if evaluation.should_wake_lead:
            wake_tag = evaluation.reason or evaluation.state
            if subtask_id in person_asked_subtasks and "person_asked" not in reasons:
                reasons.append("person_asked")
            elif subtask_id in blocking_dependency_subtasks and evaluation.state not in {
                STANDIN_STATE_OVERDUE,
                STANDIN_STATE_ABANDONED,
            }:
                if "blocking_dependency" not in reasons:
                    reasons.append("blocking_dependency")
            elif wake_tag and wake_tag not in reasons:
                reasons.append(wake_tag)
        if unnotified_late_ids and "late_work" not in reasons:
            reasons.append("late_work")

        if reasons:
            owed_reason_str = ", ".join(reasons)
            if owed_reason_str != str(meta.get("wake_owed_reason") or ""):
                await asyncio.to_thread(
                    ledger.apply_changes,
                    WorkLedgerChanges(
                        label_updates=(
                            WorkLedgerLabelStateUpdate(
                                task_id=parent_task_id,
                                label_kind=LABEL_KIND_SUBTASK,
                                record_id=subtask_id,
                                state=None,
                                metadata_patch={"wake_owed_reason": owed_reason_str},
                            ),
                        )
                    ),
                    durable=True,
                )
            owed_by_parent.setdefault(parent_task_id, []).append(
                (row.label, subtask_id, holder, evaluation.state, tuple(reasons), unnotified_late_ids)
            )

    # C10: Deliver owed wakes through wake_parent_for_decision (WAITING -> IN_PROGRESS CAS).
    # Clear wake_owed_reason and mark late_work_notified_ids ONLY after wake succeeds (or parent is terminal).
    manager = getattr(agent, "task_manager", None)
    lanes = agent.turn_execution.execution_lanes
    can_wake = (
        manager is not None
        and lanes is not None
        and getattr(manager, "runtime_operations_coordinator", None) is not None
        and callable(getattr(agent, "execution_scope", None))
    )
    for parent_task_id, items in owed_by_parent.items():
        if not can_wake:
            agent_logger = agent.logger
            if agent_logger is not None:
                agent_logger.warning(
                    "Cannot wake parent task for stand-in update because execution lanes or TaskManager is unavailable. "
                    "event=standin_wake_runtime_unavailable agent_id=%s parent_task_id=%s",
                    getattr(agent, "id", "-"),
                    parent_task_id,
                )
            continue
        if lanes.lane_busy(await EXECUTION_LANES_RUNTIME_PORT.require().lane_of(agent, parent_task_id)):
            continue
        directive_items = [(lbl, sid, h, st, rs) for lbl, sid, h, st, rs, _ in items]
        all_reasons = list(dict.fromkeys(r for _, _, _, _, rs, _ in items for r in rs))
        reason_text = f"stand-in update ({', '.join(all_reasons)})"
        directive = _standin_wake_directive(directive_items)
        woke = await wake_parent_for_decision(
            agent,
            parent_task_id=parent_task_id,
            directive=directive,
            reason=reason_text,
        )
        clear_owed = woke
        if not woke:
            ops_runtime = getattr(manager, "operations_runtime", None)
            if ops_runtime is not None and callable(getattr(ops_runtime, "run", None)):
                parent_info = await ops_runtime.run(manager.get_task_info, parent_task_id)
            else:
                parent_info = await asyncio.to_thread(manager.get_task_info, parent_task_id)
            if parent_info is None or (
                callable(getattr(manager, "is_terminal_state", None))
                and manager.is_terminal_state(parent_info.state)
            ):
                clear_owed = True
        if clear_owed:
            from custom_messages.wire.encoding import format_timestamp

            now_iso = format_timestamp(now_utc)
            updates: list[WorkLedgerLabelStateUpdate] = []
            for _, subtask_id, _, _, _, late_ids in items:
                list_patches: dict[str, tuple[Optional[str], Sequence[Any]]] = {}
                if late_ids:
                    # C15: Always mark late_work_notified_ids when clearing owed wakes; when the
                    # parent is already finished/gone (not woke), also set aside pending late work
                    # so future 15s watchdog passes neither scan nor rewrite this row.
                    list_patches["late_work_notified_ids"] = (None, late_ids)
                    if not woke:
                        list_patches["late_work"] = (
                            "message_id",
                            tuple(
                                {
                                    "message_id": mid,
                                    "status": "set_aside",
                                    "resolved_at": now_iso,
                                    "resolution_note": "parent task already finished",
                                }
                                for mid in late_ids
                            ),
                        )
                updates.append(
                    WorkLedgerLabelStateUpdate(
                        task_id=parent_task_id,
                        label_kind=LABEL_KIND_SUBTASK,
                        record_id=subtask_id,
                        state=None,
                        metadata_patch={"wake_owed_reason": None},
                        list_merge_patches=list_patches or None,
                    )
                )
            await asyncio.to_thread(
                ledger.apply_changes,
                WorkLedgerChanges(label_updates=tuple(updates)),
                durable=True,
            )
            if woke:
                woken_parents.append(parent_task_id)

    # C15: Prune per-holder missing-roster refresh timestamps to live evaluated holders.
    refresh_cache_obj = getattr(agent, "_standin_missing_roster_refresh_at", None)
    if isinstance(refresh_cache_obj, dict):
        for stale_holder in [h for h in refresh_cache_obj if h not in evaluated_holders]:
            refresh_cache_obj.pop(stale_holder, None)

    return StandInWatchdogResult(
        evaluated_subtask_ids=frozenset(evaluated_ids),
        woken_parent_task_ids=tuple(woken_parents),
        overdue_subtask_ids=tuple(overdue_ids),
        abandoned_subtask_ids=tuple(abandoned_ids),
    )


def _task_response_is_partial(task: Task) -> bool:
    """Whether ``task`` carries ``ProgressState.PARTIAL`` as its latest state."""
    return bool(task.task_state and task.task_state[-1][0] == ProgressState.PARTIAL)


async def resume_parent_task_if_ready(self: Any, parent_task_id: str) -> None:
    """Resume the parent once its subtasks finished, as that task's handling (``runtime_context.task_work``)."""

    with TURN_CONTEXT_PORT.require().task_work(parent_task_id):
        await _resume_parent_task_when_ready(self, parent_task_id)


async def _resume_parent_task_when_ready(self: Any, parent_task_id: str) -> None:
    parent_task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    )
    if not parent_task_info:
        self.logger.warning(
            f"[{self.id}] Parent task {parent_task_id} missing during subtask recovery."
        )
        return
    root_task_id = (
        await self.task_manager.operations_runtime.run(
            self.task_manager.runtime_operations_coordinator.resolve_root_task_id, parent_task_id
        )
        or parent_task_id
    )
    active_lease = await self.task_manager.operations_runtime.run(
        self.task_manager.runtime_operations_coordinator.get_active_runtime_lease, root_task_id
    )
    if active_lease is not None:
        self.logger.info(
            "[%s] Parent task %s has active runtime lease %s; deferring resume.",
            self.id,
            parent_task_id,
            active_lease.lease_id,
        )
        return

    now_ts = datetime.now(timezone.utc).isoformat()
    if await self.task_manager.operations_runtime.run(
        self.task_manager.has_pending_subtasks, parent_task_id
    ):
        self.logger.info(
            f"[{self.id}] Parent task {parent_task_id} still has pending subtasks. Waiting."
        )
        if parent_task_info.state != ProgressState.WAITING:
            await self.task_manager.operations_runtime.run(
                self.task_manager.update_main_task_state,
                parent_task_id,
                ProgressState.WAITING,
                now_ts,
            )
        return

    self.logger.info(
        f"[{self.id}] All subtasks for parent task {parent_task_id} are complete. Resuming processing."
    )
    if not await self.task_manager.operations_runtime.run(
        self.task_manager.update_main_task_state,
        parent_task_id,
        ProgressState.IN_PROGRESS,
        now_ts,
    ):
        self.logger.error(
            f"[{self.id}] Failed to set parent task {parent_task_id} back to IN_PROGRESS."
        )

    shutdown_cancelled = False
    try:
        await self.refresh_self_agent_state()
        result = await self.process_llm_interaction(
            msg_content=parent_task_info.task,
            msg_header=parent_task_info.header,
            msg_meta=parent_task_info.meta,
        )
        if (
            isinstance(result, Task)
            and result.answer
            and not await self.task_manager.operations_runtime.run(
                self.task_manager.has_pending_subtasks, parent_task_id
            )
            and not await self.task_manager.operations_runtime.run(
                self.task_manager.plan_coordinator.is_final_review_pending, parent_task_id
            )
        ):
            if (
                await self.task_manager.operations_runtime.run(
                    self.task_manager.get_task_info, parent_task_id
                )
                is not None
            ):
                parent_task_info = await self.task_manager.operations_runtime.run(
                    self.task_manager.update_task_result,
                    parent_task_info.task.task_id,
                    TaskResultUpdate(answer=result.answer),
                )
                if parent_task_info is None:
                    return
                merged_errors = list(parent_task_info.task.errors or [])
                for error in list(result.errors or []):
                    if error not in merged_errors:
                        merged_errors.append(error)
                parent_task_info = await self.task_manager.operations_runtime.run(
                    self.task_manager.update_task_result,
                    parent_task_info.task.task_id,
                    TaskResultUpdate(errors=merged_errors or None),
                )
                if parent_task_info is None:
                    return
                if result.task_plan:
                    await self.task_manager.operations_runtime.run(
                        self.task_manager.set_task_plan,
                        parent_task_id,
                        result.task_plan,
                        agent_name=self.name,
                        agent_id=self.id,
                        rationale="Updated from resumed parent-task execution result.",
                    )
                now_ts = datetime.now(timezone.utc).isoformat()
                is_partial = _task_response_is_partial(result)
                final_status = (
                    ProgressState.PARTIAL.value
                    if is_partial
                    else ProgressState.COMPLETED.value
                )
                await finalize_conversation_turn(
                    conversation_store=self.stores.conversation_store,
                    conversation_compactor=self.stores.conversation_compactor,
                    conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
                    strands_messages=task_strands_messages(parent_task_info.task.task_id),
                    task_manager=self.task_manager,
                    task_info=parent_task_info,
                    task_status=final_status,
                    logger=self.logger,
                    agent_id=self.id,
                    team_id=self.team_id,
                    named_agent_type=self.named_agent_type,
                    summary_generator=self.stores.conversation_summary_generator,
                    publish=getattr(self, "_publish_turn_outbound", None),
                    agent_name=getattr(self, "name", None),
                    schedule_background=background_compaction_scheduler_for_agent(self),
                    agent=self,
                )
                await self.notify_context_after_turn(
                    task_info=parent_task_info,
                    task_status=final_status,
                )
                if is_partial:
                    await self._complete_task_and_schedule_aar_review(
                        parent_task_id, now_ts, partial=True
                    )
                else:
                    await self._complete_task_and_schedule_aar_review(
                        parent_task_id, now_ts
                    )
    except asyncio.CancelledError:
        # Runtime shutdown cancels this owner; a user stop cancels its child turn.
        if (owner := asyncio.current_task()) is not None and owner.cancelling():
            shutdown_cancelled = True
            raise
        await handle_interrupted_turn(
            self, task_id=parent_task_id, task_info=parent_task_info
        )
    except Exception as e:
        # The one failed-turn handling (turn_failure_runtime): a hand-off is
        # logged, anything else fails the task and tells its requester, and a
        # wait-limit stop also tells the person. Before 2026-10-19 this path
        # failed the task itself, so a failover hand-off was failed too.
        await settle_failed_turn(self, parent_task_id, parent_task_info, e)
    finally:
        if not shutdown_cancelled:
            from custom_agents.lead_steering_runtime import maybe_run_post_steering_turn_check

            await maybe_run_post_steering_turn_check(self, parent_task_id)
        await self.refresh_self_agent_state()


async def fail_subtask_and_reconcile_parent(
    agent: Any,
    *,
    parent_task_id: str,
    subtask_info: TaskInfo,
    error_message: str,
    resume_parent: bool = False,
    synthetic_context: Optional[str] = None,
    from_runtime_mailbox: bool = False,
    runtime_event_id: Optional[str] = None,
) -> None:
    """Public wrapper around ``_fail_subtask_and_reconcile_parent`` for port wiring (C46)."""

    await _fail_subtask_and_reconcile_parent(
        agent,
        parent_task_id=parent_task_id,
        subtask_info=subtask_info,
        error_message=error_message,
        resume_parent=resume_parent,
        synthetic_context=synthetic_context,
        from_runtime_mailbox=from_runtime_mailbox,
        runtime_event_id=runtime_event_id,
    )


async def _fail_subtask_and_reconcile_parent(
    self,
    *,
    parent_task_id: str,
    subtask_info: TaskInfo,
    error_message: str,
    resume_parent: bool = False,
    synthetic_context: Optional[str] = None,
    from_runtime_mailbox: bool = False,
    runtime_event_id: Optional[str] = None,
) -> None:
    from custom_messages.enums import is_subtask_terminal_state

    now_ts = datetime.now(timezone.utc).isoformat()
    if is_subtask_terminal_state(subtask_info.state):
        return

    if not from_runtime_mailbox and await self.task_manager.operations_runtime.run(
        self.get_runtime_coordinator().defer_subtask_failure_if_blocked,
        parent_task_id=parent_task_id,
        subtask_id=subtask_info.task.task_id,
        error_message=error_message,
        resume_parent=resume_parent,
        synthetic_context=synthetic_context,
    ):
        return

    transitioned = await self.task_manager.operations_runtime.run(
        self.task_manager.runtime_operations_coordinator.try_transition_task_state,
        subtask_info.task.task_id,
        allowed_from={
            ProgressState.ACCEPTED,
            ProgressState.IN_PROGRESS,
            ProgressState.WAITING,
            ProgressState.PAUSED,
            ProgressState.RETRYING,
            ProgressState.UNDEFINED,
        },
        to_state=ProgressState.FAILED,
        timestamp=now_ts,
        reason=error_message,
        event_id=runtime_event_id,
        source="subtask_recovery",
    )
    if not transitioned:
        self.logger.info(
            "[%s] event=subtask_failure_reconciliation_skipped subtask_id=%s parent_task_id=%s "
            "state=%s runtime_event_id=%s",
            self.id,
            subtask_info.task.task_id,
            parent_task_id,
            subtask_info.state.value,
            runtime_event_id,
        )
        return

    subtask_info = (
        await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_info, subtask_info.task.task_id
        )
        or subtask_info
    )
    subtask_info = await self.task_manager.operations_runtime.run(
        self.task_manager.update_task_result,
        subtask_info.task.task_id,
        TaskResultUpdate(
            errors=list(
                dict.fromkeys([*(subtask_info.task.errors or []), error_message])
            )
        ),
    )
    if subtask_info is None:
        return
    await self.task_manager.operations_runtime.run(
        self.task_manager.append_history_entry,
        subtask_info.task.task_id,
        error_message,
        entry_type=TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.CRITICAL,
        timestamp=now_ts,
        agent_name=getattr(subtask_info.meta, "to_agent_name", None),
        related_task_id=parent_task_id,
        details={
            "event": "subtask_failure_reconciled",
            "runtime_event_id": runtime_event_id,
            "resume_parent": resume_parent,
        },
    )
    await self.task_manager.operations_runtime.run(
        self.task_manager.bubble_subtask_result,
        parent_task_id,
        subtask_info.task.task_id,
    )
    parent_task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, parent_task_id
    )
    if not parent_task_info:
        return

    if resume_parent:
        synthetic_summary = synthetic_context or (
            f"Delegated subtask {subtask_info.task.task_id} was marked failed; resume parent task."
        )
        await self.task_manager.operations_runtime.run(
            self.task_manager.append_history_entry,
            parent_task_id,
            synthetic_summary,
            entry_type=TaskHistoryType.SUBTASK_EVENT,
            importance=TaskHistoryImportance.CRITICAL,
            timestamp=now_ts,
            agent_name=self.name,
            agent_id=self.id,
            related_task_id=subtask_info.task.task_id,
            details={
                "action": "resume_parent_after_delegated_subtask_timeout",
                "subtask_id": subtask_info.task.task_id,
                "error_message": error_message,
            },
        )
        if getattr(subtask_info.task, "failure", None) is not None:
            from custom_agents.delegation_wake import wake_for_failed_delegation

            if await wake_for_failed_delegation(
                self, parent_task_id=parent_task_id, subtask_info=subtask_info
            ):
                return
        await self.resume_parent_task_if_ready(parent_task_id)
        return

    self.logger.warning(
        f"[{self.id}] {error_message} Failing parent task {parent_task_id}."
    )
    await finalize_conversation_turn(
        conversation_store=self.stores.conversation_store,
        conversation_compactor=self.stores.conversation_compactor,
        conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
        strands_messages=task_strands_messages(parent_task_info.task.task_id),
        task_manager=self.task_manager,
        task_info=parent_task_info,
        task_status=ProgressState.FAILED.value,
        logger=self.logger,
        agent_id=self.id,
        team_id=self.team_id,
        named_agent_type=self.named_agent_type,
        summary_generator=self.stores.conversation_summary_generator,
        schedule_background=background_compaction_scheduler_for_agent(self),
        agent=self,
    )
    await self.notify_context_after_turn(
        task_info=parent_task_info,
        task_status=ProgressState.FAILED.value,
    )
    resolved_token = valid_custody_token(parent_task_info)
    with failure_reply_in_flight(self, parent_task_id):
        outcome = await run_fail_task(
            self,
            parent_task_id,
            error_message,
            now_ts,
            post_write_event="subtask_failure_parent_fail_post_write_error",
            custody_moved_event="subtask_failure_parent_custody_moved",
            turn_finalized=True,
        )
        if outcome.custody_lost or not outcome.terminalized:
            return
        await self.send_task_error_response(
            parent_task_info.task,
            parent_task_info.header,
            parent_task_info.meta,
            error_message,
            custody_token=resolved_token,
        )
        await mark_requester_notified_best_effort(
            self,
            self.task_manager,
            parent_task_id,
            post_write_event="subtask_failure_parent_fail_post_write_error",
            custody_moved_event="subtask_failure_parent_custody_moved",
        )


async def prepare_local_task_finalization_before_dispatch(
    agent: Any,
    *,
    incoming_task: Task,
    outgoing_task: Task,
) -> bool:
    """Public wrapper around ``_prepare_local_task_finalization_before_dispatch`` for port wiring (C46)."""

    return await _prepare_local_task_finalization_before_dispatch(
        agent,
        incoming_task=incoming_task,
        outgoing_task=outgoing_task,
    )


async def _prepare_local_task_finalization_before_dispatch(
    self,
    *,
    incoming_task: Task,
    outgoing_task: Task,
) -> bool:
    """
    Record a terminal answer and enter FINALIZING_PLAN before it is emitted.

    Completion and archival happen only after the terminal Task response has
    been sent and any optional non-blocking follow-up context has been
    handled.
    """
    task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, incoming_task.task_id
    )
    if task_info is None:
        return False

    now_ts = datetime.now(timezone.utc).isoformat()
    task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.update_task_result,
        task_info.task.task_id,
        TaskResultUpdate(answer=outgoing_task.answer, errors=outgoing_task.errors),
    )
    if task_info is None:
        return False
    if outgoing_task.task_plan:
        await self.task_manager.operations_runtime.run(
            self.task_manager.set_task_plan,
            incoming_task.task_id,
            outgoing_task.task_plan,
            agent_name=self.name,
            agent_id=self.id,
            rationale="Updated from terminal task response before plan finalization.",
        )

    is_partial = _task_response_is_partial(outgoing_task)
    final_status = (
        ProgressState.PARTIAL.value if is_partial else ProgressState.COMPLETED.value
    )
    await finalize_conversation_turn(
        conversation_store=self.stores.conversation_store,
        conversation_compactor=self.stores.conversation_compactor,
        conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
        strands_messages=task_strands_messages(task_info.task.task_id),
        task_manager=self.task_manager,
        task_info=task_info,
        task_status=final_status,
        logger=self.logger,
        agent_id=self.id,
        team_id=self.team_id,
        named_agent_type=self.named_agent_type,
        summary_generator=self.stores.conversation_summary_generator,
        publish=getattr(self, "_publish_turn_outbound", None),
        agent_name=getattr(self, "name", None),
        schedule_background=background_compaction_scheduler_for_agent(self),
        agent=self,
    )
    await self.notify_context_after_turn(
        task_info=task_info,
        task_status=final_status,
    )
    await self.task_manager.operations_runtime.run(
        self.task_manager.update_main_task_state,
        incoming_task.task_id,
        ProgressState.FINALIZING_PLAN,
        now_ts,
    )
    await self.task_manager.operations_runtime.run(
        self.task_manager.append_history_entry,
        incoming_task.task_id,
        "Terminal task response generated; entering plan finalization before completion.",
        entry_type=TaskHistoryType.PLAN_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=now_ts,
        agent_name=self.name,
        agent_id=self.id,
        tracks_to_plan=True,
        details={"action": "enter_finalizing_plan"},
    )
    return True


async def complete_local_task_finalization_after_dispatch(
    agent: Any,
    *,
    task_id: str,
    after_action_report_sent: bool = False,
    partial: bool = False,
) -> bool:
    """Public wrapper around ``_complete_local_task_finalization_after_dispatch`` for port wiring (C46)."""

    return await _complete_local_task_finalization_after_dispatch(
        agent,
        task_id=task_id,
        after_action_report_sent=after_action_report_sent,
        partial=partial,
    )


async def _complete_local_task_finalization_after_dispatch(
    self,
    *,
    task_id: str,
    after_action_report_sent: bool = False,
    partial: bool = False,
) -> bool:
    task_info = await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_info, task_id
    )
    if task_info is None:
        return False

    now_ts = datetime.now(timezone.utc).isoformat()
    digest = await self.task_manager.operations_runtime.run(
        self.task_manager.get_execution_digest, task_id
    )
    open_plan_items: List[str] = []
    completed_plan_items: List[str] = []
    dropped_plan_items: List[str] = []
    open_unknowns: List[str] = []
    if digest is not None:
        for item in digest.plan_items:
            if item.status == ExecutionPlanItemStatus.COMPLETED:
                completed_plan_items.append(item.step_id)
            elif item.status == ExecutionPlanItemStatus.DROPPED:
                dropped_plan_items.append(item.step_id)
            else:
                open_plan_items.append(item.step_id)
        open_unknowns = [
            item.unknown_id
            for item in digest.unknowns
            if item.status == ExecutionUnknownStatus.OPEN
        ]
    await self.task_manager.operations_runtime.run(
        self.task_manager.append_history_entry,
        task_id,
        "Completed local plan finalization after terminal response dispatch.",
        entry_type=TaskHistoryType.PLAN_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        timestamp=now_ts,
        agent_name=self.name,
        agent_id=self.id,
        tracks_to_plan=True,
        details={
            "action": "complete_finalizing_plan",
            "after_action_report_sent": after_action_report_sent,
            "open_plan_item_ids": open_plan_items,
            "completed_plan_item_ids": completed_plan_items,
            "dropped_plan_item_ids": dropped_plan_items,
            "open_unknown_ids": open_unknowns,
        },
    )
    if partial:
        await self._complete_task_and_schedule_aar_review(task_id, now_ts, partial=True)
    else:
        await self._complete_task_and_schedule_aar_review(task_id, now_ts)
    return True


class TaskProbeNotPossible(Exception):
    """This process cannot ask about a delegated task yet (``custom_agents.agent_requests.cannot_ask``).

    ``clears`` says whether the reason passes by itself (the join, the asking agent's
    session, the team's view); the watchdog waits for those, within a limit
    (``_recover_stalled_subtasks``), and counts the others as nobody answering.
    """

    def __init__(self, reason: str, *, clears: bool) -> None:
        super().__init__(reason)
        self.reason, self.clears = reason, clears


async def _probe_subtask_task_status(
    self, *, subtask_info: TaskInfo, holder_agent_id: Optional[str] = None
) -> Optional[TaskStatus]:
    """Ask about one delegated task (``task.probe``); only the worker holding it should answer.

    With ``holder_agent_id`` (from the task's claim) only that worker is asked. Without it
    every live worker of the task's type (or the named worker) is asked, from the team's
    agent records (``custom_agents.agent_requests.team_view``), and only an answer from one
    that knows the task counts: before 2026-10-04 the first reply won, so an idle worker's
    "unknown" could fail a task another worker was running. The answer keeps today's
    ``TaskStatus`` form for the watchdog's decision and its history entry.

    All targets are asked at once under one deadline (``agent_requests.ask_each``). A target
    that does not answer, refuses, or whose answer fails in any other way counts as no
    answer from that target, logged with the task and target ids; the others' answers are
    kept, and nothing is raised for a target. When this process cannot ask at all yet,
    ``TaskProbeNotPossible`` says why instead of "no answer".
    """

    from custom_agents.agent_requests import ask_each, cannot_ask, team_view

    if not self.team_id:
        return None
    task_id = subtask_info.task.task_id
    blocked = cannot_ask(self, need_view=holder_agent_id is None)
    if blocked is not None:
        raise TaskProbeNotPossible(blocked.reason, clears=blocked.clears)
    names = _probe_targets(self, team_view(), subtask_info, holder_agent_id)
    if not names:
        return None
    timeout = max(0.1, float(self.subtask_status_probe_timeout_seconds or 5.0))
    probe_id = new_id("task_status")
    answers = await ask_each(self, "task.probe", {"task_id": task_id}, sorted(names), timeout=timeout)
    statuses: list[Optional[TaskStatus]] = []
    for target, reply in answers.items():
        if _probe_reply_failed(self, task_id, target, reply):
            statuses.append(None)
            continue
        name, agent_type = names[target]
        statuses.append(_probe_answer(subtask_info, holder_agent_id, probe_id, target, name, agent_type, reply))
    if holder_agent_id is not None:
        return statuses[0]
    # A worker that does not hold the task says so; wait for the one that does.
    return next((status for status in statuses if status is not None and status.is_known_task), None)


def _probe_targets(agent: Any, view: Any, subtask_info: TaskInfo,
                   holder_agent_id: Optional[str]) -> dict[str, tuple[Optional[str], Optional[str]]]:
    """Whom to ask, with each one's name and type: the holder, or else the named worker or every worker of the type."""

    if holder_agent_id is not None:
        known = view.agent(holder_agent_id) if view is not None else None
        return {holder_agent_id: (known.display_name if known else None, known.agent_type if known else None)}
    if view is None:
        return {}
    target_name = getattr(subtask_info.meta, "to_agent_name", None)
    target_type = getattr(subtask_info.meta, "to_named_agent_type", None)
    named = view.named(target_name) if target_name else None
    candidates = [named] if named is not None else view.of_type(str(target_type or ""))
    return {item.agent: (item.display_name, item.agent_type) for item in candidates if item.agent != str(agent.id)}


def _probe_reply_failed(agent: Any, task_id: str, target: str, reply: Any) -> bool:
    """Whether a target's reply is an error, logged with the ids; ``TaskProbeNotPossible`` when this side cannot ask."""

    from ua_kernel.agent_request_errors import AgentUnreachable
    from custom_transport.protocol1.live import RequestRefused, ServiceUnavailable

    if isinstance(reply, AgentUnreachable):
        raise TaskProbeNotPossible(str(reply), clears=reply.clears)
    if isinstance(reply, (ServiceUnavailable, RequestRefused)):
        agent.logger.info("[%s] A task probe got no answer. event=subtask_task_probe_unanswered task_id=%s "
                           "target_agent_id=%s reason=%s", agent.id, task_id, target, reply)
        return True
    if isinstance(reply, Exception):
        agent.logger.warning("[%s] Asking an agent about a delegated task failed; it counts as no answer from "
                              "that agent. event=subtask_task_probe_failed task_id=%s target_agent_id=%s "
                              "error_type=%s error=%s", agent.id, task_id, target, type(reply).__name__, reply)
        return True
    return False


def _probe_answer(subtask_info: TaskInfo, holder_agent_id: Optional[str], probe_id: str, target: str,
                  name: Optional[str], agent_type: Optional[str], reply: dict[str, Any]) -> TaskStatus:
    """One ``task.probe`` reply in the watchdog's ``TaskStatus`` form."""

    state = reply.get("state")
    return TaskStatus(
        task_status_id=probe_id,
        status_type=MessageMetaType.RESPONSE,
        task_id=subtask_info.task.task_id,
        parent_task_id=subtask_info.task.parent_task_id,
        target_agent_id=holder_agent_id,
        responder_agent_id=target,
        responder_agent_name=name,
        responder_named_agent_type=agent_type,
        is_known_task=bool(reply.get("known")),
        is_current_task=bool(reply.get("current")),
        task_state=ProgressState(state) if state else None,
        last_task_update_at=reply.get("last_update_at"),
        is_executing=bool(reply.get("executing")),
        is_exiting=bool(reply.get("exiting")),
    )


def _task_status_extends_subtask_wait(self, status: Optional[TaskStatus]) -> bool:
    if status is None:
        return False
    if not status.is_known_task or status.is_exiting:
        return False
    if status.task_state in {
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
        ProgressState.ABANDONED,
    }:
        return False
    return True


@staticmethod
def _format_subtask_timeout_threshold(threshold: float) -> str:
    return f"{int(round(threshold * 100))}%"


async def _record_subtask_timeout_probe(
    self,
    *,
    parent_task_id: str,
    subtask_info: TaskInfo,
    threshold: float,
    timeout_seconds: float,
    age_seconds: float,
    cycle_started_at: Optional[str],
    status: Optional[TaskStatus],
    timestamp: str,
    final_probe: bool = False,
) -> None:
    threshold_label = _format_subtask_timeout_threshold(threshold)
    extends_wait = _task_status_extends_subtask_wait(self, status)
    target_label = (
        getattr(subtask_info.meta, "to_agent_name", None)
        or getattr(subtask_info.meta, "to_named_agent_type", None)
        or subtask_info.header.to_routing_path
        or "worker"
    )
    if extends_wait:
        summary = (
            f"Refreshed delegated subtask {subtask_info.task.task_id} at "
            f"{threshold_label} of timeout; "
            f"{status.responder_agent_name or status.responder_agent_id or target_label} "
            f"reported task state {status.task_state}."
        )
    elif status is None:
        summary = (
            f"Tried to refresh delegated subtask {subtask_info.task.task_id} at "
            f"{threshold_label} of timeout but received no TaskStatus response."
        )
    else:
        summary = (
            f"Tried to refresh delegated subtask {subtask_info.task.task_id} at "
            f"{threshold_label} of timeout; response did not extend the wait "
            f"(known={status.is_known_task}, exiting={status.is_exiting}, state={status.task_state})."
        )
    await self.task_manager.operations_runtime.run(
        self.task_manager.append_history_entry,
        parent_task_id,
        summary,
        entry_type=TaskHistoryType.SUBTASK_EVENT
        if extends_wait
        else TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=timestamp,
        agent_name=(
            status.responder_agent_name
            if status is not None
            else getattr(subtask_info.meta, "to_agent_name", None)
        ),
        agent_id=(status.responder_agent_id if status is not None else None),
        related_task_id=subtask_info.task.task_id,
        details={
            "action": SUBTASK_TIMEOUT_PROBE_ACTION,
            "threshold": threshold,
            "threshold_percent": int(round(threshold * 100)),
            "timeout_seconds": timeout_seconds,
            "age_seconds": age_seconds,
            "cycle_started_at": cycle_started_at,
            "response_received": status is not None,
            "probe_timeout_seconds": self.subtask_status_probe_timeout_seconds,
            "target_agent_name": subtask_info.meta.to_agent_name,
            "target_named_agent_type": subtask_info.meta.to_named_agent_type,
            "extends_wait": extends_wait,
            "task_status_id": getattr(status, "task_status_id", None),
            "task_state": str(getattr(status, "task_state", ""))
            if status is not None
            else None,
            "responder_agent_id": getattr(status, "responder_agent_id", None),
            "responder_agent_name": getattr(status, "responder_agent_name", None),
            "responder_named_agent_type": getattr(
                status, "responder_named_agent_type", None
            ),
            "final_probe": final_probe,
        },
    )


async def _attempted_subtask_timeout_thresholds(
    self,
    *,
    parent_task_id: str,
    subtask_id: str,
    cycle_started_at: Optional[str],
) -> set[float]:
    attempted: set[float] = set()
    for entry in await self.task_manager.operations_runtime.run(
        self.task_manager.get_task_history_entries, parent_task_id, limit=None
    ):
        details = entry.details or {}
        if details.get("action") != SUBTASK_TIMEOUT_PROBE_ACTION:
            continue
        if entry.related_task_id != subtask_id:
            continue
        if details.get("cycle_started_at") != cycle_started_at:
            continue
        try:
            attempted.add(round(float(details.get("threshold")), 2))
        except (TypeError, ValueError):
            continue
    return attempted


async def _next_due_subtask_timeout_threshold(
    self,
    *,
    parent_task_id: str,
    subtask_info: TaskInfo,
    cycle_started_at: Optional[str],
    age_seconds: float,
    timeout_seconds: float,
) -> Optional[float]:
    attempted = await _attempted_subtask_timeout_thresholds(
        self,
        parent_task_id=parent_task_id,
        subtask_id=subtask_info.task.task_id,
        cycle_started_at=cycle_started_at,
    )
    for threshold in SUBTASK_TIMEOUT_PROBE_THRESHOLDS:
        normalized = round(threshold, 2)
        if normalized in attempted:
            continue
        if age_seconds >= timeout_seconds * threshold:
            return threshold
    return None


async def _subtask_timeout_probe_summary(
    self,
    *,
    parent_task_id: str,
    subtask_id: str,
    cycle_started_at: Optional[str],
) -> str:
    entries = [
        entry
        for entry in await self.task_manager.operations_runtime.run(
            self.task_manager.get_task_history_entries, parent_task_id, limit=None
        )
        if (entry.details or {}).get("action") == SUBTASK_TIMEOUT_PROBE_ACTION
        and entry.related_task_id == subtask_id
        and (entry.details or {}).get("cycle_started_at") == cycle_started_at
    ]
    if not entries:
        return (
            "No pre-timeout TaskStatus refresh probes were recorded before the timeout."
        )
    fragments: list[str] = []
    for entry in entries:
        details = entry.details or {}
        threshold_percent = details.get("threshold_percent")
        prefix = (
            f"{threshold_percent}%"
            if threshold_percent is not None
            else "unknown threshold"
        )
        if details.get("extends_wait"):
            fragments.append(f"{prefix}: worker responded and the wait was refreshed")
        elif details.get("response_received"):
            fragments.append(f"{prefix}: worker response did not extend the wait")
        else:
            fragments.append(f"{prefix}: no TaskStatus response")
    return "Refresh probe history: " + "; ".join(fragments) + "."


async def _subtask_probe_cycle_start(
    agent, parent_task_id: str, subtask: TaskInfo, claimed_at: Optional[str] = None
) -> Optional[str]:
    """Keep liveness timing separate from progress, including across restart.

    A cycle starts at the newest of the subtask's last state change, the time a
    worker took it (its claim) and the last probe its worker answered.
    """
    latest = subtask.task.task_state[-1][1] if subtask.task.task_state else None
    latest_at = parse_iso_timestamp(latest)
    claimed = parse_iso_timestamp(claimed_at)
    if claimed is not None and (latest_at is None or claimed > latest_at):
        latest, latest_at = claimed_at, claimed
    entries = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_task_history_entries, parent_task_id, limit=None
    )
    for entry in entries:
        if (
            entry.related_task_id != subtask.task.task_id
            or entry.details.get("action") != SUBTASK_TIMEOUT_PROBE_ACTION
            or not entry.details.get("extends_wait")
        ):
            continue
        probed_at = parse_iso_timestamp(entry.timestamp)
        if probed_at is not None and (latest_at is None or probed_at > latest_at):
            latest, latest_at = entry.timestamp, probed_at
    return latest


async def _delegated_holders(agent: Any) -> dict[str, Any]:
    """Open delegated records of this runtime's parents, including those recovered under a new agent id."""

    from custom_agents.delegated_work_runtime import open_delegations_for_owned_parents

    def read() -> dict[str, Any]:
        records = open_delegations_for_owned_parents(agent)
        custody = agent.task_manager.runtime_state_store.get_task_custody(
            str(agent.team_id), [record.task_id for record in records])
        result: dict[str, Any] = {}
        for record in records:
            held = custody.get(record.task_id)
            # Custody can precede a worker's claim reply. It proves admission,
            # including its time: do not leave taken work looking queued or use
            # an earlier worker's claim time after a takeover.
            result[record.task_id] = record if held is None else record.model_copy(update={
                "holder_agent_id": held.holder_agent_id, "status": DELEGATED_RUNNING,
                "claimed_at_utc": datetime.fromisoformat(held.claimed_at),
            })
        return result

    try:
        holders: dict[str, Any] = await agent.task_manager.operations_runtime.run(read)
    except Exception:
        agent.logger.exception(
            "Could not read delegated-task records; probing delegated tasks by type. "
            "event=delegated_task_records_unreadable agent_id=%s",
            agent.id,
        )
        return {}
    return holders


def _holder(holders: dict[str, Any], subtask_info: TaskInfo) -> Optional[str]:
    record = holders.get(subtask_info.task.task_id)
    return getattr(record, "holder_agent_id", None)


async def _queue_tracking(
    agent: Any, holders: dict[str, Any], subtask_info: TaskInfo
) -> tuple[bool, Optional[str]]:
    """Whether a delegated task still waits in a shared queue, and when a worker took it.

    A task waiting in its worker type's shared queue is held by the queue:
    any worker of the type can take it, so there is nothing to probe and no
    timeout; the worker pool controller starts workers and reviews long waits.
    A task sent to one named worker's own mailbox is different: only that
    worker can take it, so it is probed and timed out like running work, and a
    worker that died with it in its inbox is noticed (fixed 2026-10-05).
    """

    record = holders.get(subtask_info.task.task_id)
    if record is None:
        await _warn_untracked_subtask(agent, subtask_info.task.task_id)
        return False, None
    if record.status == DELEGATED_QUEUED and not record.target_agent_name:
        if await _never_published(agent, record):
            _warn_never_published(agent, record)
            return False, None
        return True, None
    claimed = record.claimed_at_utc
    return False, claimed.isoformat() if claimed is not None else None


async def _never_published(agent: Any, record: Any) -> bool:
    """A queued record without a stream sequence that no outbox action still publishes.

    The requester records a delegated task before publishing it and adds the
    sequence afterwards. When the outbox gives up publishing it ends the
    subtask (``delegated_work_runtime.end_unpublished_delegation``); this is
    the safeguard for a record that outlived that, so it is checked and timed
    out like untracked work instead of waiting for ever. It acts only when
    the outbox gave up or holds no action for the task; the record's age
    alone misjudged a requester that was busy or had restarted.
    """
    if record.publish_sequence is not None:
        return False
    from custom_agents.turn_action_outbox_runtime import delegation_publish_given_up

    return await agent.task_manager.operations_runtime.run(
        partial(delegation_publish_given_up, agent.task_manager, record.task_id)
    )


def _warn_never_published(agent: Any, record: Any) -> None:
    key = f"never_published:{record.task_id}"
    warned = agent.runtime_housekeeping.untracked_subtask_warnings
    if key in warned:
        return
    warned.add(key)
    agent.logger.warning(
        "A delegated task was recorded but never sent to a worker; it is now checked and "
        "timed out like untracked work. event=delegated_record_never_published agent_id=%s "
        "task_id=%s subtask_id=%s record_team_id=%s record_task_id=%s recorded_at=%s",
        agent.id,
        record.parent_task_id,
        record.task_id,
        record.team_id,
        record.task_id,
        record.updated_at_utc.isoformat(),
    )


async def _warn_untracked_subtask(agent: Any, task_id: str) -> None:
    warned = agent.runtime_housekeeping.untracked_subtask_warnings
    if task_id in warned:
        return
    warned.add(task_id)
    agent.logger.warning(
        "A delegated task has no delegated-task record; it is probed by worker type, "
        "and only a worker that knows it can answer. event=delegated_task_untracked "
        "agent_id=%s task_id=%s",
        agent.id,
        task_id,
    )


async def _watchdog_probe(
    agent: Any,
    subtask_info: TaskInfo,
    holder_agent_id: Optional[str],
    *,
    parent_task_id: str,
    overdue_seconds: Optional[float],
    timeout_seconds: float = 0.0,
) -> tuple[bool, Optional[TaskStatus]]:
    """Probe a delegated task for the watchdog: whether to decide on it now, and the answer.

    When this process cannot ask yet for a reason that clears by itself (its join, its
    session or the team's view is not there yet), the watchdog waits rather than read it
    as no answer: a lead that has just restarted must not fail work that still runs. The
    wait is bounded: once the subtask is overdue by one more timeout, the watchdog decides
    as if nobody answered. A reason that never clears counts as no answer at once, as
    before. Each case is logged with the ids, as a warning once per subtask and reason.
    """

    try:
        return True, await _probe_subtask_task_status(agent, subtask_info=subtask_info, holder_agent_id=holder_agent_id)
    except TaskProbeNotPossible as blocked:
        waits = blocked.clears and (overdue_seconds is None or overdue_seconds <= timeout_seconds)
        _log_probe_not_possible(agent, parent_task_id, subtask_info.task.task_id, blocked.reason, waits=waits,
                                overdue_seconds=overdue_seconds)
        return (False, None) if waits else (True, None)


def _log_probe_not_possible(agent: Any, parent_task_id: str, task_id: str, reason: str, *, waits: bool,
                            overdue_seconds: Optional[float]) -> None:
    """Log that the watchdog could not ask: a warning once per subtask and reason, then at debug."""

    then = ("the watchdog asks again at its next pass" if waits
            else "it counts as no answer, so the watchdog decides on the subtask now")
    event = "subtask_task_probe_deferred" if waits else "subtask_task_probe_not_possible"
    key = f"probe_not_possible:{task_id}:{event}:{reason}"
    # The agent's memory of warnings already given about its subtasks.
    warned = agent.runtime_housekeeping.untracked_subtask_warnings
    log = agent.logger.debug if warned is not None and key in warned else agent.logger.warning
    if warned is not None:
        warned.add(key)
    log("[%s] This process cannot ask about a delegated task yet; %s. event=%s agent_id=%s task_id=%s subtask_id=%s "
        "reason=%s overdue_seconds=%s", agent.id, then, event, agent.id, parent_task_id, task_id, reason,
        None if overdue_seconds is None else int(overdue_seconds))


async def _recover_stalled_subtasks(self) -> None:
    if self.paused:
        return

    now = datetime.now(timezone.utc)
    standin_result = await evaluate_subtask_standins(self, now=now)
    timeout_seconds = self.subtask_timeout_seconds
    if timeout_seconds is None or timeout_seconds <= 0:
        if standin_result.woken_parent_task_ids:
            schedule_pending_work(self)
        return
    pre_timeout_probe_due: List[tuple[str, TaskInfo, float, float, Optional[str]]] = []
    overdue: List[tuple[str, TaskInfo, float, Optional[str]]] = []
    holders = await _delegated_holders(self)
    for subtask_info in await self.task_manager.operations_runtime.run(
        self.task_manager.get_pending_subtasks,
    ):
        # Phase 4 Step 6 (11A.10): Delegated subtasks tracked by WorkLedger stand-ins are
        # governed factually by stand-in state + waiting rules, never ad-hoc timeout failures.
        if subtask_info.task.task_id in standin_result.evaluated_subtask_ids:
            continue
        parent_task_id = await self.task_manager.operations_runtime.run(
            self.task_manager.get_parent_task_id, subtask_info.task.task_id
        )
        if not parent_task_id:
            continue
        # The parent's execution lane runs a turn now; a later pass looks
        # again. Other requests' lanes are not held back by it
        # (runtime_hosting.execution_lanes).
        if self.turn_execution.execution_lanes.lane_busy(
            await EXECUTION_LANES_RUNTIME_PORT.require().lane_of(self, parent_task_id)
        ):
            continue
        waiting_in_queue, claimed_at = await _queue_tracking(self, holders, subtask_info)
        if waiting_in_queue:
            continue
        if (
            await self.task_manager.operations_runtime.run(
                self.task_manager.get_pending_recoverable_pause, parent_task_id
            )
            is not None
        ):
            self.logger.debug(
                "[%s] Skipping watchdog probes while parent task %s is paused for operator guidance.",
                self.id,
                parent_task_id,
            )
            continue
        last_timestamp = await _subtask_probe_cycle_start(
            self,
            parent_task_id,
            subtask_info,
            claimed_at=claimed_at,
        )
        last_update_at = parse_iso_timestamp(last_timestamp)
        if last_update_at is None:
            continue
        age_seconds = (now - last_update_at).total_seconds()
        threshold = await _next_due_subtask_timeout_threshold(
            self,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            cycle_started_at=last_timestamp,
            age_seconds=age_seconds,
            timeout_seconds=float(timeout_seconds),
        )
        if age_seconds <= timeout_seconds and threshold is not None:
            pre_timeout_probe_due.append(
                (parent_task_id, subtask_info, age_seconds, threshold, last_timestamp)
            )
            continue
        if age_seconds > timeout_seconds:
            overdue.append((parent_task_id, subtask_info, age_seconds, last_timestamp))

    for (
        parent_task_id,
        subtask_info,
        age_seconds,
        threshold,
        cycle_started_at,
    ) in pre_timeout_probe_due:
        asked, status = await _watchdog_probe(
            self, subtask_info, _holder(holders, subtask_info), parent_task_id=parent_task_id,
            overdue_seconds=None,
        )
        if not asked:
            continue
        now_ts = datetime.now(timezone.utc).isoformat()
        await _record_subtask_timeout_probe(
            self,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            threshold=threshold,
            timeout_seconds=float(timeout_seconds),
            age_seconds=age_seconds,
            cycle_started_at=cycle_started_at,
            status=status,
            timestamp=now_ts,
        )

    recovered_any = False
    for parent_task_id, subtask_info, age_seconds, cycle_started_at in overdue:
        target_label = (
            getattr(subtask_info.meta, "to_agent_name", None)
            or getattr(subtask_info.meta, "to_named_agent_type", None)
            or subtask_info.header.to_routing_path
        )
        asked, status = await _watchdog_probe(
            self, subtask_info, _holder(holders, subtask_info), parent_task_id=parent_task_id,
            overdue_seconds=age_seconds - float(timeout_seconds), timeout_seconds=float(timeout_seconds),
        )
        if not asked:
            continue
        timeout_probe_ts = datetime.now(timezone.utc).isoformat()
        await _record_subtask_timeout_probe(
            self,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            threshold=1.0,
            timeout_seconds=float(timeout_seconds),
            age_seconds=age_seconds,
            cycle_started_at=cycle_started_at,
            status=status,
            timestamp=timeout_probe_ts,
            final_probe=True,
        )
        if _task_status_extends_subtask_wait(self, status):
            continue
        probe_summary = await _subtask_timeout_probe_summary(
            self,
            parent_task_id=parent_task_id,
            subtask_id=subtask_info.task.task_id,
            cycle_started_at=cycle_started_at,
        )
        if (
            self._runtime_budget_policy_mode()
            == RuntimeBudgetPolicyMode.USER_GUIDED.value
            and self._runtime_budget_trigger_enabled(
                RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT
            )
        ):
            parent_task_info = await self.task_manager.operations_runtime.run(
                self.task_manager.get_task_info, parent_task_id
            )
            if parent_task_info is not None:
                pending_pause = await self.task_manager.operations_runtime.run(
                    self.task_manager.get_pending_recoverable_pause, parent_task_id
                )
                if pending_pause is not None:
                    recovered_any = True
                    continue
                if (
                    await self.task_manager.operations_runtime.run(
                        self.task_manager.count_recoverable_pauses, parent_task_id
                    )
                    < self._max_user_guided_pauses_per_task()
                ):
                    friendly_reason = self._friendly_budget_reason(
                        trigger=RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT,
                        msg_content=parent_task_info.task,
                        detail=(
                            f"a delegated worker has not returned a result within the configured wait window. "
                            f"{probe_summary}"
                        ),
                    )
                    await self._send_runtime_pause_query(
                        task_info=parent_task_info,
                        trigger=RecoverablePauseTrigger.DELEGATED_SUBTASK_TIMEOUT,
                        friendly_reason=friendly_reason,
                        base_tool_call_limit=self.resolved_max_tool_calls_per_task(),
                        affected_subtask_id=subtask_info.task.task_id,
                        affected_agent_id=getattr(
                            subtask_info.header, "to_routing_path", None
                        ),
                        affected_named_agent_type=getattr(
                            subtask_info.meta, "to_named_agent_type", None
                        ),
                    )
                    recovered_any = True
                    continue
        await _fail_subtask_and_reconcile_parent(
            self,
            parent_task_id=parent_task_id,
            subtask_info=subtask_info,
            error_message=(
                f"Delegated subtask timed out after {int(age_seconds)}s waiting for "
                f"{target_label or 'worker response'}."
            ),
            resume_parent=True,
            synthetic_context=(
                f"Tried to refresh delegated subtask {subtask_info.task.task_id} status before timeout. "
                f"{probe_summary} Subtask marked as failed; continue the parent task by deciding whether "
                "to summarize partial findings, retry with a narrower task, delegate to another worker, "
                "or ask the user how to proceed."
            ),
        )
        recovered_any = True

    overdue_query_waits: List[tuple[TaskInfo, TaskQuery, float]] = []
    for task_info in await self.task_manager.operations_runtime.run(
        self.task_manager.list_task_infos
    ):
        if await self.task_manager.operations_runtime.run(
            partial(is_task_finished_for_manager, self.task_manager),
            task_info.task.task_id,
            task_info.state,
        ):
            continue
        if (
            await self.task_manager.operations_runtime.run(
                self.task_manager.get_pending_recoverable_pause, task_info.task.task_id
            )
            is not None
        ):
            continue
        pending_query = await self.task_manager.operations_runtime.run(
            self.task_manager.get_latest_pending_task_query, task_info.task.task_id
        )
        if pending_query is None:
            continue

        request_timestamp = None
        for query_event in reversed(
            await self.task_manager.operations_runtime.run(
                self.task_manager.get_task_history_entries,
                task_info.task.task_id,
                limit=None,
            )
        ):
            if (
                query_event.entry_type == TaskHistoryType.QUERY_EVENT
                and query_event.related_task_id == pending_query.task_query_id
                and (query_event.details or {}).get("query_type")
                == MessageMetaType.REQUEST.value
            ):
                request_timestamp = query_event.timestamp
                break

        last_update_at = parse_iso_timestamp(request_timestamp)
        if last_update_at is None:
            continue
        age_seconds = (now - last_update_at).total_seconds()
        if age_seconds <= timeout_seconds:
            continue
        overdue_query_waits.append((task_info, pending_query, age_seconds))

    for task_info, pending_query, age_seconds in overdue_query_waits:
        task_id = task_info.task.task_id
        error_message = (
            f"TaskQuery {pending_query.task_query_id} timed out after {int(age_seconds)}s "
            f"waiting for a response."
        )
        self.logger.warning(f"[{self.id}] {error_message} Failing task {task_id}.")
        now_ts = datetime.now(timezone.utc).isoformat()
        resolved_token = valid_custody_token(task_info)
        with failure_reply_in_flight(self, task_id):
            outcome = await run_fail_task(
                self,
                task_id,
                error_message,
                now_ts,
                post_write_event="task_query_timeout_fail_post_write_error",
                custody_moved_event="task_query_timeout_custody_moved",
            )
            if outcome.custody_lost or not outcome.terminalized:
                continue
            await finalize_conversation_turn(
                conversation_store=self.stores.conversation_store,
                conversation_compactor=self.stores.conversation_compactor,
                conversation_artifact_offloader=self.stores.conversation_artifact_offloader,
                strands_messages=task_strands_messages(task_info.task.task_id),
                task_manager=self.task_manager,
                task_info=task_info,
                task_status=ProgressState.FAILED.value,
                logger=self.logger,
                agent_id=self.id,
                team_id=self.team_id,
                named_agent_type=self.named_agent_type,
                summary_generator=self.stores.conversation_summary_generator,
                schedule_background=background_compaction_scheduler_for_agent(self),
                agent=self,
            )
            await self.notify_context_after_turn(
                task_info=task_info,
                task_status=ProgressState.FAILED.value,
            )
            await mark_turn_finalized_best_effort(
                self,
                self.task_manager,
                task_id,
                custody_moved_event="task_query_timeout_custody_moved",
            )
            await self.send_task_error_response(
                task_info.task,
                task_info.header,
                task_info.meta,
                error_message,
                custody_token=resolved_token,
            )
            await mark_requester_notified_best_effort(
                self,
                self.task_manager,
                task_id,
                post_write_event="task_query_timeout_fail_post_write_error",
                custody_moved_event="task_query_timeout_custody_moved",
            )
        recovered_any = True

    from custom_agents.delegation_wake import wake_due_check_backs

    # Check-back times the requester's model set on its delegations.
    recovered_any = bool(await wake_due_check_backs(self)) or recovered_any
    if standin_result.woken_parent_task_ids:
        recovered_any = True
    if recovered_any:
        # The retained drain runs the recovered work, never this scheduler pass.
        schedule_pending_work(self)
