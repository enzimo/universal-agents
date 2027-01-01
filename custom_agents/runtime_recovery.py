"""Restart and role-takeover recovery helpers for UniversalAgent.

With stable agent IDs (11A.6, ``custom_agents.stable_agent_identity``), a restarting
configured agent keeps its persisted ``agent_id`` and restores its own saved work first
(``_restore_saved_tasks``, C08 Option a). Same-role takeover, gone-lead discovery, and
gone-lead inbox drains remain strictly for:
- one-time upgrade from legacy pre-Phase-4 random per-launch IDs;
- partition-loss reassignment when another live host owns the persisted ID's partition;
- ephemeral pool/scheduled workers and permanently retired/gone agents (C10).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from functools import partial
from typing import Any, Collection, Dict, List, Mapping, Optional, Sequence

from custom_agents.agent_liveness import LivenessPurpose, gone_owner_ids
from runtime_settings.timed_wait_rules import parse_utc
from custom_agents.agent_runtime_state import parse_iso_timestamp
from custom_agents.orphaned_subtasks import stop_left_out_delegations
from custom_agents.stable_agent_identity import is_restarting_active_stable_agent
from custom_agents.task_human_interaction_blockers import (
    clear_answer_marks,
    has_pending_human_interaction,
)
from storage.task_records import TaskInfo
from custom_agents.task_terminalization_runtime import custody_coordinator_for_agent as _custody_coordinator, failure_reply_in_flight, finish_terminal_task_without_reply, finish_unarchived_terminal_tasks, has_terminalization_record, is_terminal_requester_notified, lookup_durable_cancellation, mark_requester_notified_best_effort, run_fail_task
from storage.team_custody_rules import valid_custody_token
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType, TaskQueryDecision
from storage.runtime_custody import CustodyStore, RuntimeRecoveryConflict
from storage.team_custody_fsm import STATE_CLAIMED, STATE_HANDED_BACK, STATE_QUEUED

_TERMINAL_PROGRESS_STATES = frozenset(
    {
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
        ProgressState.ABANDONED,
    }
)


def should_fail_stale_executing_recovery(
    agent: Any,
    task_info: TaskInfo,
    now_ts: str,
) -> tuple[bool, Optional[float]]:
    grace_seconds = agent.recovery_retry_deadline_seconds()
    if grace_seconds is None:
        return False, None
    snapshot_ts = parse_iso_timestamp(task_info.restored_runtime_updated_at)
    now_dt = parse_iso_timestamp(now_ts)
    if snapshot_ts is None or now_dt is None:
        return False, None
    age_seconds = max(0.0, (now_dt - snapshot_ts).total_seconds())
    return age_seconds > grace_seconds, age_seconds


async def fail_recovered_executing_task(
    agent: Any,
    task_info: TaskInfo,
    *,
    now_ts: str,
    reason: str,
    snapshot_age_seconds: Optional[float],
) -> None:
    task_id = task_info.task.task_id
    details = {
        "reason": reason,
        "restart_executing_task_grace_seconds": agent.recovery_retry_deadline_seconds(),
        "runtime_snapshot_updated_at": task_info.restored_runtime_updated_at,
    }
    if snapshot_age_seconds is not None:
        details["snapshot_age_seconds"] = round(snapshot_age_seconds, 3)
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task_id,
        reason,
        entry_type=TaskHistoryType.ERROR_EVENT,
        importance=TaskHistoryImportance.CRITICAL,
        timestamp=now_ts,
        details=details,
    )
    await agent.finalize_conversation_turn(
        task_info, task_status=ProgressState.FAILED.value
    )
    resolved_token = valid_custody_token(task_info)
    with failure_reply_in_flight(agent, task_id):
        outcome = await run_fail_task(
            agent,
            task_id,
            reason,
            now_ts,
            post_write_event="stale_recovery_fail_post_write_error",
            custody_moved_event="stale_recovery_custody_moved",
            turn_finalized=True,
        )
        if outcome.custody_lost or not outcome.terminalized:
            return
        try:
            error_kwargs: dict[str, Any] = {}
            if resolved_token is not None:
                error_kwargs["custody_token"] = resolved_token
            await agent.send_task_error_response(
                task_info.task,
                task_info.header,
                task_info.meta,
                reason,
                **error_kwargs,
            )
        except Exception as exc:
            agent.logger.warning(
                f"[{agent.id}] Failed to send stale-recovery error response for task {task_id}: {exc}"
            )
        else:
            await mark_requester_notified_best_effort(
                agent,
                agent.task_manager,
                task_id,
                post_write_event="stale_recovery_fail_post_write_error",
                custody_moved_event="stale_recovery_custody_moved",
            )


async def fail_stale_task_after_custody_confirmed(agent: Any, task_id: str) -> bool:
    """Fail a recovered executing task whose snapshot was stale once ``custody.confirmed`` arrives (C28)."""

    from custom_agents.protocol1_custody_runtime import run_tm_op
    from custom_agents.task_manager import mark_protocol1_stale_on_confirm

    task_info = await run_tm_op(agent.task_manager, agent.task_manager.get_task_info, task_id)
    if task_info is None or not getattr(task_info, "fail_stale_on_custody_confirmed", False):
        return False
    if await run_tm_op(agent.task_manager, agent.task_manager.is_terminal_state, task_info.state):
        await run_tm_op(
            agent.task_manager,
            partial(mark_protocol1_stale_on_confirm, agent.task_manager, task_id, enabled=False),
        )
        return False

    await run_tm_op(
        agent.task_manager,
        partial(mark_protocol1_stale_on_confirm, agent.task_manager, task_id, enabled=False),
    )
    now_ts = _recovery_now(agent).isoformat()
    _, snapshot_age_seconds = should_fail_stale_executing_recovery(agent, task_info, now_ts)
    age_note = (
        f"for {snapshot_age_seconds:.1f}s"
        if snapshot_age_seconds is not None
        else "beyond restart_executing_task_grace_seconds"
    )
    error_message = (
        "Agent restarted while this task was executing, and the persisted execution snapshot "
        f"was stale {age_note}. Recovery failed the task after custody confirmation instead of "
        "retrying the same in-flight tool call."
    )
    await fail_recovered_executing_task(
        agent,
        task_info,
        now_ts=now_ts,
        reason=error_message,
        snapshot_age_seconds=snapshot_age_seconds,
    )
    return True


async def tell_task_about_its_restarts(agent: Any, task_id: str, now_ts: str) -> None:
    """Tell an interrupted task about manager restarts it asked for.

    A restart TeamArchitect asked for can end its own task before the agent
    reads the result, and the task's conversation is not kept across the
    restart. Without this, the resumed task sees only the person's message
    (for example "approve the restart") and asks for the same restart again,
    in a loop. Receipts name the task (``runtime_restart_service``); the
    directive is read at the task's next turn.
    """

    if getattr(agent, "named_agent_type", None) != TEAM_ARCHITECT_AGENT_TYPE:
        return
    from custom_agents.runtime_restart_service import (
        restart_resume_directive,
        restarts_dispatched_for_task,
    )

    try:
        restarts = await asyncio.to_thread(restarts_dispatched_for_task, agent, task_id)
    except Exception:
        agent.logger.exception(
            "Could not check which restarts an interrupted task asked for. "
            "event=restart_outcome_lookup_failed task_id=%s",
            task_id,
        )
        return
    if not restarts:
        return
    change_ids = ", ".join(item.change_id for item in restarts)
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_runtime_resume_directive,
        task_id,
        restart_resume_directive(restarts),
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task_id,
        f"The manager restarted for the restart this task asked for ({change_ids}). "
        "The task resumes knowing the restart is done.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=now_ts,
    )
    agent.logger.info(
        "Told an interrupted task about the restarts it asked for. event=restart_outcome_recorded "
        "task_id=%s change_ids=%s restart_count=%s",
        task_id,
        change_ids,
        len(restarts),
    )


async def discard_runtime_state_for_team_change(
    agent: Any, previous_team_id: str
) -> None:
    restored_task_infos = [
        task_info
        for task_info in await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_top_level_task_infos,
        )
        if task_info.task.parent_task_id is None
    ]
    if not restored_task_infos:
        return

    error_message = (
        f"Discarded after restart because agent team_id changed from "
        f"{previous_team_id or 'unknown'} to {agent.team_id or 'unknown'}."
    )

    for task_info in restored_task_infos:
        if await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_terminal_state, task_info.state
        ):
            # Already-terminal tasks waiting to be archived belong to
            # _finish_unarchived_terminal_tasks, never to team-change discard.
            continue
        now_ts = datetime.now(timezone.utc).isoformat()
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            task_info.task.task_id,
            error_message,
            entry_type=TaskHistoryType.ERROR_EVENT,
            importance=TaskHistoryImportance.CRITICAL,
            timestamp=now_ts,
            details={
                "previous_team_id": previous_team_id,
                "current_team_id": agent.team_id,
            },
        )
        await agent.finalize_conversation_turn(
            task_info, task_status=ProgressState.FAILED.value
        )
        resolved_token = valid_custody_token(task_info)
        with failure_reply_in_flight(agent, task_info.task.task_id):
            outcome = await run_fail_task(
                agent,
                task_info.task.task_id,
                error_message,
                now_ts,
                post_write_event="team_change_discard_fail_post_write_error",
                custody_moved_event="team_change_discard_custody_moved",
                turn_finalized=True,
            )
            if outcome.custody_lost or not outcome.terminalized:
                continue
            try:
                await agent.send_task_error_response(
                    task_info.task,
                    task_info.header,
                    task_info.meta,
                    error_message,
                    custody_token=resolved_token,
                )
            except Exception as exc:
                agent.logger.warning(
                    f"[{agent.id}] Failed to send team-change discard response for task "
                    f"{task_info.task.task_id}: {exc}"
                )
            else:
                await mark_requester_notified_best_effort(
                    agent,
                    agent.task_manager,
                    task_info.task.task_id,
                    post_write_event="team_change_discard_fail_post_write_error",
                    custody_moved_event="team_change_discard_custody_moved",
                )
        if getattr(task_info, "protocol1_custody", False):
            from custom_agents.protocol1_control_work import (
                can_send_team_stop,
                deterministic_stop_id,
                send_protocol1_task_stop,
            )

            if can_send_team_stop(agent):

                try:
                    await send_protocol1_task_stop(
                        agent,
                        task_id=task_info.task.task_id,
                        reason="discarded_team_change",
                        holder_agent_id=None,
                        stop_id=deterministic_stop_id(
                            task_info.task.task_id,
                            command_id=f"team_change:{task_info.task.task_id}",
                        ),
                        cascade_to_subtasks=True,
                    )
                except Exception as exc:
                    agent.logger.warning(
                        "Failed to close team_services custody for task discarded after team change. "
                        "event=team_change_custody_stop_failed agent_id=%s task_id=%s error=%s",
                        agent.id,
                        task_info.task.task_id,
                        exc,
                    )
            else:
                agent.logger.warning(
                    "Agent is not authorized to send task.stop while discarding a task after team change; "
                    "leaving custody closure to the TeamLead or team_services. "
                    "event=team_change_custody_stop_not_authorized agent_id=%s task_id=%s previous_team_id=%s current_team_id=%s",
                    agent.id,
                    task_info.task.task_id,
                    previous_team_id or "-",
                    agent.team_id or "-",
                )


def _has_delayed_retry_decision(manager: Any, task_id: str) -> bool:
    """A resolved retry choice still holds its pause until its timer requeues it.

    The deferred reply may still be installing that timer after a crash, or
    may already have committed it. Neither case makes the task an orphaned
    pause. Only the latest pause's decision counts for a later pause.
    """
    records = [record for record in manager.task_state.recoverable_pause_records.values() if record.task_id == task_id]
    if not records:
        return False
    latest = max(records, key=lambda record: record.created_at)
    return latest.user_decision in {
        TaskQueryDecision.RETRY_IN_5_MINUTES.value, TaskQueryDecision.RETRY_IN_10_MINUTES.value,
    }


async def _preserve_or_requeue_recovered_pause(
    agent: Any,
    *,
    task_id: str,
    now_ts: str,
) -> None:
    from functools import partial
    from custom_agents.runtime_task_controls import has_explicit_queue_pause

    if await agent.task_manager.operations_runtime.run(
        partial(has_explicit_queue_pause, agent.task_manager), task_id,
    ):
        return
    if await agent.task_manager.operations_runtime.run(partial(_has_delayed_retry_decision, agent.task_manager), task_id):
        agent.logger.info(
            "Recovery kept the task paused until its chosen retry timer. "
            "event=recovery_preserved_delayed_retry agent_id=%s task_id=%s", agent.id, task_id,
        )
        return
    pending_guidance = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_pending_recoverable_pause, task_id
    ) or await agent.task_manager.operations_runtime.run(
        agent.task_manager.is_waiting_on_task_query, task_id
    )
    if pending_guidance:
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.append_history_entry,
            task_id,
            "Recovery preserved the operator-guided pause; the task will not "
            "run until its exact query is resolved.",
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.NORMAL,
            timestamp=now_ts,
        )
        return
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.append_history_entry,
        task_id,
        "Recovery found a paused task without a pending query and re-queued "
        "it as an anomalous orphaned pause.",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.HIGH,
        timestamp=now_ts,
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.update_main_task_state,
        task_id,
        ProgressState.ACCEPTED,
        now_ts,
    )
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.enqueue_task, task_id
    )


def _log_lost_takeover_race(agent: Any, store: CustodyStore, owner_agent_ids: List[str]) -> None:
    agent.logger.warning(
        "Could not take over this saved work: another agent took it over first, or its "
        "owner saved it again meanwhile (so it was not gone). Starting without it. "
        "event=role_takeover_lost_race agent_id=%s store=%s owner_agent_ids=%s",
        agent.id,
        store.value,
        owner_agent_ids,
    )


def _record_recovered_previous_agent_ids(agent: Any, owner_ids: Sequence[str]) -> tuple[str, ...]:
    """Record previous agent IDs taken over during recovery so protocol 1 drains their inboxes (C42)."""

    own_id = str(getattr(agent, "id", "") or "")
    existing = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    merged = tuple(
        aid
        for aid in dict.fromkeys((*existing, *(str(item) for item in owner_ids if item)))
        if aid and aid != own_id
    )
    if merged:
        agent._recovered_previous_agent_ids = merged
    return merged


async def _discover_gone_prior_lead_ids(agent: Any) -> tuple[str, ...]:
    """Find dead prior team-lead agent records even when they held no active DB snapshot (C42)."""

    if not getattr(agent, "is_team_lead", False):
        return ()
    team_id = getattr(agent, "team_id", None)
    named_type = getattr(agent, "named_agent_type", None)
    state_store = agent.stores.agent_state_store
    if not team_id or not named_type or state_store is None:
        return tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    try:
        rows = state_store.query({"team_id": team_id, "named_agent_type": named_type})
    except Exception:  # noqa: BLE001 - best-effort lookup beside task/deferred recovery
        return tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    candidate_ids = [
        str(row.self_id)
        for row in rows
        if getattr(row, "self_id", None) and str(row.self_id) != str(getattr(agent, "id", ""))
    ]
    if not candidate_ids:
        return tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    dead_ids = await gone_owner_ids(
        agent, candidate_ids, purpose=LivenessPurpose.STARTUP_TAKEOVER
    )
    return _record_recovered_previous_agent_ids(agent, dead_ids)


def pending_takeover_source_owners(agent: Any) -> frozenset[str]:
    """Return gone owner ids that still have pending pre-adoption takeovers on ``agent`` (C35)."""

    coordinator = _custody_coordinator(agent)
    getter = getattr(coordinator, "pending_takeover_source_owners", None)
    if callable(getter):
        return frozenset(getter())
    return frozenset()


def _trigger_gone_lead_protocol1_drains(
    agent: Any,
    *,
    only_owner_ids: Optional[Collection[str]] = None,
) -> None:
    """Ask the attached protocol 1 bridge to drain recovered gone-lead consumers (C35, C42).

    Skips any owner that still has a pending pre-adoption takeover so its inbox messages
    are not handled against empty memory before its tasks are adopted.
    """

    if not getattr(agent, "is_team_lead", False):
        return
    if only_owner_ids is not None:
        candidates = tuple(str(oid) for oid in only_owner_ids if oid)
    else:
        candidates = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    if not candidates:
        return
    blocked = pending_takeover_source_owners(agent)
    gone_ids = tuple(oid for oid in candidates if oid not in blocked)
    if not gone_ids:
        return
    bridge = agent.protocol1.work_bridge
    request_drains = getattr(bridge, "request_gone_agent_drains", None)
    if callable(request_drains):
        request_drains(gone_ids)


def _recovery_now(agent: Any) -> datetime:
    bridge = agent.protocol1.work_bridge
    clock = getattr(bridge, "clock", None)
    if not callable(clock):
        coordinator = getattr(bridge, "custody_coordinator", None) or agent.protocol1.custody_coordinator
        clock = getattr(coordinator, "_clock", None)
    now = clock() if callable(clock) else datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


async def _owner_snapshot_has_task(agent: Any, owner_id: str, task_id: str, by_owner: Mapping[str, Any]) -> bool:
    """Return True when ``owner_id`` already holds ``task_id`` in ``active_task_runtime`` (C40: off event loop)."""

    row = by_owner.get(owner_id)
    if row is None:
        rows = await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_state_store.load_task_runtime_by_owner,
            owner_id,
        )
        row = rows[0] if rows else None
    if row is None:
        return False
    try:
        snap = decode_runtime_snapshot(row.runtime_state_json)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).debug("Ignoring unreadable runtime snapshot during task check: %s", exc)
        return False
    return any(
        item.task_id == task_id and item.task_id not in snap.subtask_to_parent_map
        for item in snap.tasks
    )


def _needs_protocol1_terminal_notification(item: Any, snap: Any) -> bool:
    """Whether a snapshot ``FAILED`` task still needs Protocol 1 custody to notify its requester."""
    if item.state != ProgressState.FAILED:
        return False
    record = getattr(snap, "terminalization_records", {}).get(item.task_id)
    return bool(
        record is not None
        and record.terminal_state == ProgressState.FAILED
        and not record.requester_notified
        and getattr(getattr(item, "meta", None), "is_response_requested", False)
    )


async def _queue_protocol1_pre_adoption_takeovers(
    agent: Any,
    candidates: Sequence[Any],
    owner_ids: Sequence[str],
) -> list[str]:
    """Keep gone-holder snapshots untouched until ``team_services`` ``custody.decide`` approves takeover (C03, C30).

    Returns only the ``owner_ids`` that have no task requiring ``custody.decide`` approval (for
    example locally-started scheduled runs, tasks already claimed by ``agent.id``, or non-protocol-1
    snapshots). For every task still ``claimed`` by a gone holder in ``team_services_task_custody``,
    registers a pre-adoption ``PendingCustodyTakeover`` on ``Protocol1CustodyCoordinator`` so
    ``team_services`` (the single source of truth for custody windows and session/host liveness)
    decides before any ``active_task_runtime`` row is touched.
    """

    if not owner_ids:
        return []
    bridge = agent.protocol1.work_bridge
    team_id = str(getattr(agent, "team_id", "") or "")
    if bridge is None or not team_id:
        return list(owner_ids)
    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    if custody_repo is None:
        return list(owner_ids)

    coordinator = getattr(bridge, "custody_coordinator", None) or agent.protocol1.custody_coordinator
    by_owner = {row.owner_agent_id: row for row in candidates}
    own_id = str(getattr(agent, "id", "") or "")
    immediate_owner_ids: list[str] = []

    for owner_id in owner_ids:
        snap_row = by_owner.get(owner_id)
        if snap_row is None:
            immediate_owner_ids.append(owner_id)
            continue
        try:
            snap = decode_runtime_snapshot(snap_row.runtime_state_json)
        except Exception:  # noqa: BLE001 - let normal recovery handle unreadable snapshots
            immediate_owner_ids.append(owner_id)
            continue

        executed_ids = [
            item.task_id
            for item in snap.tasks
            if item.task_id not in snap.subtask_to_parent_map
            and (
                item.state not in _TERMINAL_PROGRESS_STATES
                or _needs_protocol1_terminal_notification(item, snap)
            )
        ]
        pending_for_owner: list[tuple[str, str, int]] = []
        live_holder_conflict = False
        for task_id in executed_ids:
            custody_row = await asyncio.to_thread(custody_repo.get, team_id, task_id)
            if custody_row is None:
                continue
            if (
                custody_row.is_terminal
                or custody_row.stop_requested
                or custody_row.state in {STATE_HANDED_BACK, STATE_QUEUED}
            ):
                continue
            if custody_row.state != STATE_CLAIMED or not custody_row.holder_agent_id:
                continue
            holder = str(custody_row.holder_agent_id)
            if holder == own_id:
                continue
            if holder == owner_id:
                pending_for_owner.append((task_id, holder, max(1, int(custody_row.custody_token or 1))))
                continue
            # Custody names another holder H != owner_id. If H already has the task in its own
            # snapshot, it is taken_elsewhere. Otherwise H may have crashed between custody.decide(ok)
            # and committing the snapshot move; check whether H is also gone before touching anything.
            if await _owner_snapshot_has_task(agent, holder, task_id, by_owner):
                continue
            gone_holders = await gone_owner_ids(
                agent, [holder], purpose=LivenessPurpose.STARTUP_TAKEOVER
            )
            if holder in gone_holders:
                pending_for_owner.append((task_id, holder, max(1, int(custody_row.custody_token or 1))))
            else:
                live_holder_conflict = True
                agent.logger.info(
                    "Skipped gone-owner snapshot because another live agent holds custody of one of its tasks (C40). "
                    "event=protocol1_takeover_skipped_live_holder agent_id=%s source_owner=%s task_id=%s live_holder=%s",
                    agent.id,
                    owner_id,
                    task_id,
                    holder,
                )

        if pending_for_owner or live_holder_conflict:
            for task_id, holder, seen_token in pending_for_owner:
                if coordinator is not None:
                    coordinator.register_pending_takeover(
                        task_id,
                        from_holder_agent_id=holder,
                        seen_custody_token=seen_token,
                        source_owner_agent_id=owner_id,
                    )
                    agent.logger.info(
                        "Queued pre-adoption gone-holder takeover behind team_services custody.decide; "
                        "leaving former owner's active_task_runtime intact until approved (C03, C30). "
                        "event=protocol1_takeover_queued agent_id=%s task_id=%s source_owner=%s "
                        "from_holder=%s seen_custody_token=%d",
                        agent.id,
                        task_id,
                        owner_id,
                        holder,
                        seen_token,
                    )
                else:
                    agent.logger.warning(
                        "Cannot schedule protocol 1 gone-holder takeover because no custody coordinator is attached; "
                        "leaving former owner's active_task_runtime intact. "
                        "event=protocol1_takeover_no_coordinator agent_id=%s task_id=%s source_owner=%s from_holder=%s",
                        agent.id,
                        task_id,
                        owner_id,
                        holder,
                    )
            continue

        immediate_owner_ids.append(owner_id)

    return immediate_owner_ids


def _clear_needs_takeover_transition(task_manager: Any, task_id: str) -> None:
    info = task_manager.task_state.tasks.get(task_id)
    if info is not None:
        info.needs_takeover_transition = False


async def _adopt_remaining_untracked_owner_tasks(
    agent: Any,
    *,
    source_owner_agent_id: str,
) -> None:
    """After the last pending takeover for ``source_owner_agent_id`` settles, adopt remaining tasks via one rule set (C40, C42).

    Uses ``adopt_tasks_from_owner(..., retire_excluded_from_source=True)`` and
    ``prepare_protocol1_takeover_tasks`` so closed/stopping/handed-back tasks are removed
    while ``queued``/unclaimed tasks and untracked local runs are adopted and kept waiting
    for custody instead of deleted.
    """

    from custom_agents.contract_drain_state import is_contract_draining

    if is_contract_draining(agent):
        return
    if source_owner_agent_id in pending_takeover_source_owners(agent):
        return
    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return
    rows = await agent.task_manager.operations_runtime.run(
        agent.task_manager.runtime_state_store.load_task_runtime_by_owner,
        source_owner_agent_id,
    )
    if not rows:
        return
    source_row = rows[0]
    try:
        snap = decode_runtime_snapshot(source_row.runtime_state_json)
    except Exception as exc:  # noqa: BLE001
        logging.getLogger(__name__).debug("Ignoring unreadable runtime snapshot during recovery scan: %s", exc)
        return
    all_top_level_ids = [
        item.task_id
        for item in snap.tasks
        if item.task_id not in snap.subtask_to_parent_map
    ]
    if not all_top_level_ids:
        return

    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    own_id = str(getattr(agent, "id", "") or "")
    candidate_ids: list[str] = []
    for tid in all_top_level_ids:
        row = await asyncio.to_thread(custody_repo.get, team_id, tid) if custody_repo is not None else None
        if (
            row is not None
            and row.state == STATE_CLAIMED
            and not row.stop_requested
            and row.holder_agent_id
            and row.holder_agent_id != own_id
        ):
            # Another holder still holds active custody of this task; leave it in source_owner_agent_id's row.
            continue
        candidate_ids.append(tid)

    if not candidate_ids:
        return

    from custom_agents.task_manager import adopt_tasks_from_owner

    try:
        adopted = await agent.task_manager.operations_runtime.run(
            partial(
                adopt_tasks_from_owner,
                agent.task_manager,
                source_owner_agent_id,
                candidate_ids,
                protocol1_awaiting_custody=False,
                retire_excluded_from_source=True,
            )
        )
    except RuntimeRecoveryConflict:
        return
    if not adopted:
        return
    adopted_ids = list(adopted.get("adopted_task_ids") or ())
    retired_ids = list(adopted.get("retired_task_ids") or ())
    if retired_ids and not adopted_ids:
        agent.logger.info(
            "Retired leftover closed/settled tasks from gone owner snapshot after last pending takeover ended (C40, C42). "
            "event=protocol1_takeover_source_row_retired agent_id=%s source_owner=%s retired_task_ids=%s remaining=%s",
            agent.id,
            source_owner_agent_id,
            retired_ids,
            bool(adopted.get("remaining_source_present", False)),
        )
        return
    if adopted_ids:
        await stop_left_out_delegations(agent, adopted.get("left_out_delegations") or [])
        # C47 (Probe W): Match startup order — gate/drop adopted tasks against team_services
        # custody BEFORE running restart transitions, then re-arm awaiting tasks so queued/ours
        # leftovers immediately send task.claimed and arm their confirmation timers!
        await prepare_protocol1_takeover_tasks(
            agent,
            {tid: source_owner_agent_id for tid in adopted_ids},
        )
        surviving_ids: list[str] = []
        for tid in adopted_ids:
            info = await agent.task_manager.operations_runtime.run(
                agent.task_manager.get_task_info, tid
            )
            if info is not None:
                surviving_ids.append(tid)
        if surviving_ids:
            await _transition_recovered_tasks(agent, task_ids=surviving_ids)
            for tid in surviving_ids:
                await agent.task_manager.operations_runtime.run(
                    partial(_clear_needs_takeover_transition, agent.task_manager), tid
                )
            await _finish_unarchived_terminal_tasks(agent, _recovery_now(agent).isoformat())
        bridge = agent.protocol1.work_bridge
        rearm = getattr(bridge, "rearm_awaiting_tasks_if_ready", None)
        if callable(rearm):
            try:
                await rearm()
            except Exception as exc:  # noqa: BLE001
                agent.logger.warning(
                    "Failed rearming remaining adopted tasks after owner settlement. "
                    "event=protocol1_takeover_remaining_rearm_failed agent_id=%s source_owner=%s error=%s",
                    agent.id,
                    source_owner_agent_id,
                    exc,
                )


async def _replay_deferred_takeover_messages(agent: Any, task_id: str) -> None:
    """Replay any early protocol 1 ``task.steer`` frames buffered before ``task_id`` was adopted (C41, C43)."""

    bridge = agent.protocol1.work_bridge
    control_coord = getattr(bridge, "control_coordinator", None)
    if control_coord is not None and callable(getattr(control_coord, "consume_early_steers", None)):
        early_steers = control_coord.consume_early_steers(task_id)
        if early_steers:
            info = await agent.task_manager.operations_runtime.run(agent.task_manager.get_task_info, task_id)
            if info is not None:
                from custom_agents.protocol1_control_work import apply_protocol1_task_steer
                from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused

                blob_store = getattr(agent, "_protocol1_blob_store", None) or getattr(bridge, "blob_store", None)
                for buffered_steer in early_steers:
                    try:
                        await apply_protocol1_task_steer(
                            agent,
                            task_info=info,
                            decoded=buffered_steer,
                            blob_store=blob_store,
                            logger=agent.logger,
                        )
                    except DeliveryRefused as exc:
                        agent.logger.warning(
                            "Early buffered task.steer was refused during task adoption. "
                            "event=protocol1_takeover_early_steer_refused agent_id=%s task_id=%s steer_id=%s reason=%s",
                            agent.id,
                            task_id,
                            getattr(buffered_steer, "steer_id", "-"),
                            exc,
                        )
                    except DeferDelivery as exc:
                        agent.logger.warning(
                            "Early buffered task.steer deferred during task adoption. "
                            "event=protocol1_takeover_early_steer_deferred agent_id=%s task_id=%s steer_id=%s reason=%s",
                            agent.id,
                            task_id,
                            getattr(buffered_steer, "steer_id", "-"),
                            exc,
                        )
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - one bad steer replay must not abort adoption/settlement (C41)
                        agent.logger.warning(
                            "Failed replaying early task.steer buffered before adoption. "
                            "event=protocol1_takeover_early_steer_replay_failed agent_id=%s task_id=%s steer_id=%s error=%s",
                            agent.id,
                            task_id,
                            getattr(buffered_steer, "steer_id", "-"),
                            exc,
                        )


async def handle_takeover_settled(agent: Any, takeover: Any, outcome: str) -> None:
    """Run post-settlement replay, leftover cleanup, deferred-message takeover, and gone-lead drain (C35, C40)."""

    task_id = str(getattr(takeover, "task_id", "") or "")
    source_owner = str(getattr(takeover, "source_owner_agent_id", "") or "")
    if outcome in ("adopted", "already_confirmed") and task_id:
        await _replay_deferred_takeover_messages(agent, task_id)
    if not source_owner or source_owner in pending_takeover_source_owners(agent):
        return

    # Last pending takeover for source_owner has settled: run each follow-up step independently
    # so a failure in leftover adoption can never skip the former lead's inbox drain or deferred
    # messages (C47).
    try:
        await _adopt_remaining_untracked_owner_tasks(agent, source_owner_agent_id=source_owner)
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - isolate leftover adoption from inbox/deferred follow-ups
        agent.logger.warning(
            "Leftover untracked task adoption failed after owner settlement; continuing with inbox drain and deferred messages (C47). "
            "event=protocol1_takeover_leftover_adoption_failed agent_id=%s source_owner=%s error=%s",
            agent.id,
            source_owner,
            exc,
        )
    same_role = bool(getattr(agent, "same_role_runtime_takeover_enabled", True))
    if same_role and getattr(agent, "is_team_lead", False):
        try:
            _record_recovered_previous_agent_ids(agent, [source_owner])
            _trigger_gone_lead_protocol1_drains(agent, only_owner_ids=[source_owner])
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate gone-lead inbox drain from deferred messages
            agent.logger.warning(
                "Gone-lead protocol 1 inbox drain trigger failed after owner settlement (C47). "
                "event=protocol1_takeover_gone_lead_drain_failed agent_id=%s source_owner=%s error=%s",
                agent.id,
                source_owner,
                exc,
            )
    if same_role and getattr(agent, "deferred_inbox", None) is not None:
        try:
            restored_deferred = await _take_over_deferred_messages(agent)
            if restored_deferred and hasattr(agent, "paused") and hasattr(agent, "should_exit"):
                from custom_agents.pending_work_runtime import schedule_pending_work

                schedule_pending_work(agent)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate deferred message takeover
            agent.logger.warning(
                "Deferred-message takeover failed after owner settlement (C47). "
                "event=protocol1_takeover_deferred_takeover_failed agent_id=%s source_owner=%s error=%s",
                agent.id,
                source_owner,
                exc,
            )


async def handle_adopted_task_gone(agent: Any, takeover: Any, new_custody_token: int) -> None:
    """Hand back or close custody when ``custody.decide`` answered ``ok`` but the saved task was gone (C38 Probe K)."""

    task_id = str(getattr(takeover, "task_id", "") or "")
    team_id = str(getattr(agent, "team_id", "") or "")
    bridge = agent.protocol1.work_bridge
    if not task_id or not team_id or bridge is None or not callable(getattr(bridge, "send_task_handback", None)):
        return
    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    row = await asyncio.to_thread(custody_repo.get, team_id, task_id) if custody_repo is not None else None
    own_id = str(getattr(agent, "id", "") or "")
    if row is not None and (
        row.is_terminal
        or row.state != STATE_CLAIMED
        or (row.holder_agent_id and row.holder_agent_id != own_id)
    ):
        return
    reply_target, reply_id = await _resolve_adopted_handback_target(agent, row, task_id)
    # GEN-3: For a TeamLead whose edge-bound root task snapshot disappeared, sending task.handback
    # to work.team alone leaves custody stranded in STATE_HANDED_BACK forever (gateway never receives
    # handbacks). Emit a failed task.result to the edge (or withdraw custody) instead.
    if row is not None and row.requester_target == "edge" and getattr(agent, "is_team_lead", False):
        reason_text = "Saved task was missing from the former holder's runtime state after takeover approval."
        send_result = getattr(bridge, "send_task_result", None)
        if callable(send_result) and row.requester_id and row.delivery_ref:
            from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
            from custom_messages.enums import MessageMetaType, ProgressState

            now_iso = _recovery_now(agent).isoformat()
            failed_task = Task(
                task_id=task_id,
                task_type=MessageMetaType.RESPONSE,
                problem_statement="",
                errors=[reason_text],
                task_state=[(ProgressState.FAILED, now_iso)],
                execution_history=[
                    TaskHistoryEntry(
                        agent_id=own_id or str(getattr(agent, "id", "")),
                        summary=reason_text,
                        timestamp=now_iso,
                    )
                ],
            )
            await send_result(
                task=failed_task,
                reply_edge=str(row.requester_id),
                delivery_ref=str(row.delivery_ref),
                conversation_id=row.conversation_id,
                custody_version=max(1, int(new_custody_token)),
                summary=reason_text,
            )
            agent.logger.info(
                "Sent failed protocol 1 task.result to edge for a TeamLead root task whose saved snapshot disappeared. "
                "event=protocol1_takeover_gone_edge_task_failed agent_id=%s task_id=%s custody_token=%d edge=%s",
                agent.id,
                task_id,
                int(new_custody_token),
                row.requester_id,
            )
            return
        await bridge.send_task_handback(
            task_id=task_id,
            disposition="interrupted",
            reason=reason_text,
            reply_target="team_services",
            reply_id="",
            custody_token=max(1, int(new_custody_token)),
            interrupted_at=_recovery_now(agent),
            deduplicate_unsent=True,
        )
        from custom_agents.protocol1_control_work import (
            can_send_team_stop,
            deterministic_stop_id,
            send_protocol1_task_stop,
        )

        if can_send_team_stop(agent):
            await send_protocol1_task_stop(
                agent,
                task_id=task_id,
                stop_id=deterministic_stop_id(f"gone_edge_task:{own_id}:{task_id}"),
                reason=reason_text,
                cascade_to_subtasks=False,
            )
        agent.logger.info(
            "Closed custody for a TeamLead edge task whose saved snapshot disappeared before adoption. "
            "event=protocol1_takeover_gone_edge_task_closed agent_id=%s task_id=%s custody_token=%d",
            agent.id,
            task_id,
            int(new_custody_token),
        )
        return

    await bridge.send_task_handback(
        task_id=task_id,
        disposition="interrupted",
        reason="Saved task was missing from the former holder's runtime state after takeover approval.",
        reply_target=reply_target,
        reply_id=reply_id,
        custody_token=max(1, int(new_custody_token)),
        interrupted_at=_recovery_now(agent),
        deduplicate_unsent=True,
    )
    agent.logger.info(
        "Sent protocol 1 task.handback to release custody for a task whose saved snapshot disappeared before adoption (C38). "
        "event=protocol1_takeover_gone_task_handed_back agent_id=%s task_id=%s custody_token=%d reply_target=%s reply_id=%s",
        agent.id,
        task_id,
        int(new_custody_token),
        reply_target,
        reply_id or "-",
    )


async def _resolve_adopted_handback_target(agent: Any, row: Any, task_id: str) -> tuple[str, str]:
    """Resolve ``(reply_target, reply_id)`` for releasing an adopted worker/delegated task."""

    reply_target = "team_services"
    reply_id = ""
    if row is not None and row.requester_target == "agent" and row.requester_id:
        return "agent", str(row.requester_id)
    if row is not None and row.requester_target == "edge" and not getattr(agent, "is_team_lead", False):
        from custom_agents.protocol1_work import _resolve_team_lead_agent_id

        fallback_info = None
        tm = getattr(agent, "task_manager", None)
        if tm is not None and task_id:
            ops = getattr(tm, "operations_runtime", None)
            if ops is not None and callable(getattr(ops, "run", None)):
                fallback_info = await ops.run(tm.get_task_info, task_id)
            else:
                fallback_info = tm.get_task_info(task_id)
        lead_id = _resolve_team_lead_agent_id(
            agent, routing_key=None, fallback_task_info=fallback_info
        )
        if lead_id:
            return "agent", lead_id
    return reply_target, reply_id


async def handle_adopted_task_draining(agent: Any, takeover: Any, new_custody_token: int) -> str:
    """Release custody cleanly when contract drain begins while ``custody.decide`` answered ``ok`` (C44 Probe N).

    For an edge-bound person request on a TeamLead, returns ``"adopt"`` so the lead completes the
    adoption and finishes the person request during drain (per C08, the gateway never receives
    ``task.handback``). For all other tasks (worker tasks, delegated subtasks, scheduled worker runs),
    sends protocol 1 ``task.handback`` with ``new_custody_token`` and returns ``"handed_back"`` so
    zero ``claimed`` custody rows are stranded on the leaving agent.
    """

    from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT

    task_id = str(getattr(takeover, "task_id", "") or "")
    team_id = str(getattr(agent, "team_id", "") or "")
    bridge = agent.protocol1.work_bridge
    if not task_id or not team_id or bridge is None or not callable(getattr(bridge, "send_task_handback", None)):
        return "handed_back"
    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    row = await asyncio.to_thread(custody_repo.get, team_id, task_id) if custody_repo is not None else None
    own_id = str(getattr(agent, "id", "") or "")
    if row is not None and (
        row.is_terminal
        or row.state != STATE_CLAIMED
        or (row.holder_agent_id and row.holder_agent_id != own_id)
    ):
        return "handed_back"
    if row is not None and row.requester_target == "edge" and getattr(agent, "is_team_lead", False):
        return "adopt"

    reply_target, reply_id = await _resolve_adopted_handback_target(agent, row, task_id)
    drain_state = getattr(agent, "_contract_drain", None)
    drain_cause = getattr(drain_state, "cause", None) or WIND_DOWN_OTHER_CONTRACT

    await bridge.send_task_handback(
        task_id=task_id,
        disposition="interrupted",
        reason=f"{drain_cause}: Agent began drain during custody takeover.",
        reply_target=reply_target,
        reply_id=reply_id,
        custody_token=max(1, int(new_custody_token)),
        interrupted_at=_recovery_now(agent),
        deduplicate_unsent=True,
    )
    agent.logger.info(
        "Sent protocol 1 task.handback to release custody acquired during contract drain (C44). "
        "event=protocol1_takeover_drain_handed_back agent_id=%s task_id=%s custody_token=%d "
        "reply_target=%s reply_id=%s",
        agent.id,
        task_id,
        int(new_custody_token),
        reply_target,
        reply_id or "-",
    )
    return "handed_back"


async def adopt_approved_protocol1_task(
    agent: Any,
    *,
    source_owner_agent_id: str,
    task_id: str,
    from_holder_agent_id: str,
    custody_token: int,
    already_ours: bool = False,
    send_recovered_claim: Optional[Any] = None,
    allow_while_draining: bool = False,
) -> str:
    """Incrementally adopt one ``team_services``-approved task onto a live agent (C30, C31, C35, C37, C38, C44).

    Holds ``coordinator._task_lock(task_id)`` across snapshot adoption, per-task restart
    transitions (including ``fail_stale_on_custody_confirmed``), and awaiting-task registration
    so an arriving ``custody.confirmed(reassigned)`` frame cannot interleave before transitions
    finish. Returns ``"adopted"``, ``"gone"``, or ``"draining"``.
    """

    from custom_agents.contract_drain_state import is_contract_draining

    if is_contract_draining(agent) and not allow_while_draining:
        agent.logger.warning(
            "Refused incremental protocol 1 task adoption because agent is draining for another contract (C37). "
            "event=protocol1_takeover_refused_draining agent_id=%s task_id=%s source_owner=%s",
            agent.id,
            task_id,
            source_owner_agent_id,
        )
        return "draining"

    coordinator = _custody_coordinator(agent)
    now_ts = _recovery_now(agent).isoformat()
    adopted_now = False

    async def _do_adopt_locked() -> str:
        nonlocal adopted_now
        if is_contract_draining(agent) and not allow_while_draining:
            agent.logger.warning(
                "Refused incremental protocol 1 task adoption inside task lock because agent began contract drain (C46). "
                "event=protocol1_takeover_refused_draining agent_id=%s task_id=%s source_owner=%s",
                agent.id,
                task_id,
                source_owner_agent_id,
            )
            return "draining"
        existing = await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, task_id
        )
        adopted: Optional[Dict[str, Any]] = None
        if existing is None:
            from custom_agents.task_manager import adopt_tasks_from_owner

            for attempt in range(3):
                try:
                    adopted = await agent.task_manager.operations_runtime.run(
                        partial(
                            adopt_tasks_from_owner,
                            agent.task_manager,
                            source_owner_agent_id,
                            [task_id],
                            protocol1_awaiting_custody=True,
                            awaiting_custody_since=now_ts,
                            custody_token=custody_token,
                            takeover_from_agent_id=from_holder_agent_id,
                        )
                    )
                    break
                except RuntimeRecoveryConflict:
                    if attempt == 2:
                        raise
            if not adopted or task_id not in (adopted.get("adopted_task_ids") or ()):
                current_info = await agent.task_manager.operations_runtime.run(
                    agent.task_manager.get_task_info, task_id
                )
                if current_info is None:
                    return "gone"
                existing = current_info
            else:
                adopted_now = True
                _record_recovered_previous_agent_ids(agent, [source_owner_agent_id])
                left_out_map = getattr(agent, "_pending_takeover_left_out", None)
                if not isinstance(left_out_map, dict):
                    left_out_map = {}
                    agent._pending_takeover_left_out = left_out_map
                if adopted.get("left_out_delegations"):
                    left_out_map[task_id] = list(adopted.get("left_out_delegations") or [])
                existing = await agent.task_manager.operations_runtime.run(
                    agent.task_manager.get_task_info, task_id
                )

        # C38 Probe L: Run post-commit transitions whenever freshly adopted OR a prior retry failed
        # after DB commit (tracked by ``needs_takeover_transition``).
        if existing is not None and (adopted_now or getattr(existing, "needs_takeover_transition", False)):
            left_out_map = getattr(agent, "_pending_takeover_left_out", None)
            if isinstance(left_out_map, dict):
                pending_left_out = left_out_map.get(task_id)
                if pending_left_out:
                    await stop_left_out_delegations(agent, pending_left_out)
                    left_out_map.pop(task_id, None)
            await _transition_recovered_tasks(agent, task_ids=(task_id,))
            await agent.task_manager.operations_runtime.run(
                partial(_clear_needs_takeover_transition, agent.task_manager), task_id
            )
            adopted_now = True

        if coordinator is not None:
            await coordinator.register_adopted_awaiting_task_locked(
                task_id,
                send_recovered_claim=send_recovered_claim,
                already_ours=already_ours,
            )
        return "adopted"

    if coordinator is not None:
        async with coordinator._task_lock(task_id):
            result = await _do_adopt_locked()
    else:
        result = await _do_adopt_locked()

    if result == "adopted":
        # C35b: Replay any non-durable guidance / early steers that arrived before adoption committed.
        await _replay_deferred_takeover_messages(agent, task_id)
        # C35c / C45(4): Run departed-targets check only for tasks adopted after start; log hook failures.
        if adopted_now:
            try:
                from custom_agents._ports import PROTOCOL1_WORK_HOOKS_PORT

                PROTOCOL1_WORK_HOOKS_PORT.require().report_restored_work(agent)
            except Exception as exc:  # noqa: BLE001 - best-effort departed-target check
                agent.logger.warning(
                    "Post-adoption departed-target check failed. "
                    "event=protocol1_post_adoption_restored_work_failed agent_id=%s task_id=%s error=%s",
                    agent.id,
                    task_id,
                    exc,
                )
    return result


async def _take_over_saved_tasks(agent: Any, *, last_attempt: bool = False) -> Optional[Dict[str, Any]]:
    """Adopt the saved tasks of gone agents of this type (``agent_liveness`` + ``team_services`` custody gate).

    Two agents of one type can start together, for example two startup agents
    or a startup agent and a pool worker, and decide the same owner is gone.
    The custody transfer lets only one of them commit; the other gets
    ``RuntimeRecoveryConflict``, and ``_restore_with_one_retry`` reads again:
    the work has its new holder, so the second read adopts only what is left.
    For protocol 1 tasks tracked as ``claimed`` in ``team_services_task_custody``,
    ``_queue_protocol1_pre_adoption_takeovers`` leaves the former owner's
    ``active_task_runtime`` row untouched until ``team_services`` approves
    ``custody.decide``, so a live holder whose custody window is open never
    suffers ``RuntimeCustodyLost`` and same-runtime restarts transfer at once (C03, C30).
    """
    from custom_agents.contract_drain_state import is_contract_draining

    if is_contract_draining(agent) or not agent.team_id or not agent.named_agent_type:
        return None
    candidates = agent.task_manager.runtime_state_store.peek_task_runtime_by_role(
        agent.team_id, agent.named_agent_type
    )
    owner_ids = await gone_owner_ids(
        agent, [row.owner_agent_id for row in candidates], purpose=LivenessPurpose.STARTUP_TAKEOVER
    )
    if owner_ids:
        updated_by_owner = {row.owner_agent_id: parse_utc(row.updated_at) for row in candidates}
        now_utc = _recovery_now(agent)
        kept_owner_ids: list[str] = []
        for oid in owner_ids:
            if is_restarting_active_stable_agent(
                agent, oid, updated_at=updated_by_owner.get(oid), now=now_utc, startup_recovery=True
            ):
                agent.logger.info(
                    "Deferred startup task takeover for an active configured stable agent within its restart grace. "
                    "event=startup_takeover_deferred_stable_agent agent_id=%s owner_agent_id=%s",
                    agent.id,
                    oid,
                )
                continue
            kept_owner_ids.append(oid)
        owner_ids = kept_owner_ids
    if is_contract_draining(agent):
        return None
    immediate_owner_ids = await _queue_protocol1_pre_adoption_takeovers(
        agent, candidates, owner_ids
    )
    if not immediate_owner_ids:
        return None
    try:
        restored: Optional[Dict[str, Any]] = await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_snapshot_coordinator.restore_runtime_state_for_owner_ids, immediate_owner_ids
        )
    except RuntimeRecoveryConflict as conflict:
        if not last_attempt:
            raise
        agent.logger.error(
            "Saved work of gone agents changed again while this agent took it over; starting without it. "
            "event=role_takeover_lost_race agent_id=%s team_id=%s owner_agent_ids=%s error=%s",
            agent.id,
            agent.team_id,
            immediate_owner_ids,
            conflict,
        )
        return None
    if immediate_owner_ids:
        _record_recovered_previous_agent_ids(agent, immediate_owner_ids)
    return restored


async def _take_over_deferred_messages(agent: Any) -> bool:
    """Adopt the deferred messages of gone agents of this type; a lost race is logged (see above)."""
    from custom_agents.contract_drain_state import is_contract_draining

    if is_contract_draining(agent):
        return False
    decided: List[str] = []

    async def gone(owner_ids: List[str]) -> List[str]:
        gone_ids = await gone_owner_ids(agent, owner_ids, purpose=LivenessPurpose.DEFERRED_TAKEOVER)
        blocked = pending_takeover_source_owners(agent)
        now_utc = _recovery_now(agent)
        deferred_updated: dict[str, Optional[datetime]] = {}
        peek_deferred = getattr(agent.task_manager.runtime_state_store, "peek_deferred_messages_by_role", None)
        if callable(peek_deferred) and getattr(agent, "team_id", None) and getattr(agent, "named_agent_type", None):
            for row in peek_deferred(agent.team_id, agent.named_agent_type):
                deferred_updated[row.owner_agent_id] = parse_utc(row.updated_at)
        ready: list[str] = []
        for oid in gone_ids:
            if oid in blocked:
                continue
            if is_restarting_active_stable_agent(
                agent, oid, updated_at=deferred_updated.get(oid), now=now_utc, startup_recovery=True
            ):
                agent.logger.info(
                    "Deferred startup deferred-message takeover for an active configured stable agent within its restart grace. "
                    "event=deferred_takeover_deferred_stable_agent agent_id=%s owner_agent_id=%s",
                    agent.id,
                    oid,
                )
                continue
            ready.append(oid)
        decided.extend(ready)
        return [] if is_contract_draining(agent) else ready

    try:
        restored: bool = await agent.deferred_inbox.restore_role(stale_owner_filter=gone)
    except RuntimeRecoveryConflict:
        _log_lost_takeover_race(agent, CustodyStore.DEFERRED_MESSAGES, decided)
        return False
    if decided:
        _record_recovered_previous_agent_ids(agent, decided)
    return restored


class RuntimeRecoveryStartFailed(RuntimeError):
    """Restoring this agent's own saved work conflicted twice at start; the agent does not start.

    ``commit_task_runtime_recovery`` refuses a recovery whose saved work
    changed after it was read, or one that would adopt a task another agent
    claimed meanwhile (``RuntimeRecoveryConflict``). The whole restore is read
    again once (``_restore_with_one_retry``). A second conflict while taking
    over gone agents' work starts without that work; a second conflict on the
    agent's own saved work stops the start: starting without it could leave
    it unrun, or let the agent's first save replace it.
    """

    def __init__(self, agent_id: str, team_id: Optional[str], named_agent_type: Optional[str]) -> None:
        super().__init__(
            f"Agent {agent_id} ({named_agent_type}, team {team_id}) could not restore its own saved work: "
            "it changed twice while it was being restored."
        )
        self.agent_id = agent_id
        self.team_id = team_id
        self.named_agent_type = named_agent_type


async def _restore_saved_tasks(
    agent: Any, same_role_takeover_enabled: bool, *, last_attempt: bool = False
) -> Optional[Dict[str, Any]]:
    """Restore this agent's own saved work first; if none, adopt gone agents' work (C08 Option a).

    With stable agent IDs, a restarted configured agent keeps its own ``agent_id`` and
    restores its own snapshot directly inside its custody transaction, leaving unrelated
    gone siblings' work to ``orphaned_work_takeover``'s replacement series. When this agent
    has no saved work of its own (e.g. a freshly spawned replacement, one-time upgrade, or
    partition-loss reassignment), ``_take_over_saved_tasks`` adopts gone owners' work.

    On the last attempt a conflict is final: a contested takeover is skipped
    (``event=role_takeover_lost_race``) and a conflict on the agent's own work
    stops the start (``RuntimeRecoveryStartFailed``).
    """
    try:
        restored_own: Optional[Dict[str, Any]] = await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_snapshot_coordinator.restore_runtime_state,
        )
    except RuntimeRecoveryConflict as conflict:
        if not last_attempt:
            raise
        agent.logger.error(
            "This agent's own saved work changed again while it was restored; the agent does not start. "
            "event=runtime_recovery_conflict_start_failed agent_id=%s team_id=%s named_agent_type=%s error=%s",
            agent.id,
            agent.team_id,
            agent.named_agent_type,
            conflict,
        )
        raise RuntimeRecoveryStartFailed(agent.id, agent.team_id, agent.named_agent_type) from conflict
    if restored_own:
        return restored_own
    if same_role_takeover_enabled:
        return await _take_over_saved_tasks(agent, last_attempt=last_attempt)
    return None


async def _restore_with_one_retry(agent: Any, same_role_takeover_enabled: bool) -> Optional[Dict[str, Any]]:
    """Restore saved work; after a custody conflict, read the whole restore again once.

    Startup did not handle ``RuntimeRecoveryConflict`` before 2026-10-17: a
    spawned worker's launch failed, and a startup agent's or the lead's process
    exited, every later start the same way. A failed restore leaves nothing
    adopted, and the second read sees the new holders and leaves their tasks
    out (``RuntimeSnapshotCoordinator._taken_by_other_agents``). A conflict on
    the second read is final (``_restore_saved_tasks``): a contested takeover
    is skipped, a contested restore of the agent's own work stops the start.
    """
    try:
        return await _restore_saved_tasks(agent, same_role_takeover_enabled)
    except RuntimeRecoveryConflict as first:
        agent.logger.warning(
            "Saved work changed while this agent adopted it; reading it again. "
            "event=runtime_recovery_conflict_retrying agent_id=%s team_id=%s named_agent_type=%s error=%s",
            agent.id,
            agent.team_id,
            agent.named_agent_type,
            first,
        )
    return await _restore_saved_tasks(agent, same_role_takeover_enabled, last_attempt=True)


async def prepare_protocol1_takeover_tasks(
    agent: Any,
    taken_over_from_owner: Mapping[str, str],
) -> None:
    """Gate adopted gone-holder tasks behind ``team_services`` ``custody.decide``, handling local scheduled runs explicitly (A4, C21).

    - Tasks tracked in ``team_services_task_custody`` (claimed by the gone holder, including
      pre-upgrade migrated rows) or marked ``protocol1_custody=True`` are marked
      ``awaiting_custody=True`` and queued on ``Protocol1CustodyCoordinator`` so ``custody.decide``
      transfers custody through ``team_services`` once the session is open.
    - Locally-started scheduled runs (no ``team_services_task_custody`` row and
      ``protocol1_custody=False`` with an active ``ScheduleOccurrenceV1`` or root
      ``scheduled_job_id``) already had their occurrence receipt moved atomically inside
      ``commit_task_runtime_recovery``; they stay directly runnable without sending
      ``custody.decide`` (which would return ``not_found``).
    - Tasks whose ``team_services_task_custody`` row is already closed, stopping, or handed back
      are dropped locally without sending any result.
    """

    if not taken_over_from_owner:
        return
    bridge = agent.protocol1.work_bridge
    if bridge is None:
        return
    coordinator = _custody_coordinator(agent)
    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return

    from custom_agents.protocol1_control_work import get_team_custody_repository
    from custom_agents.task_manager import (
        confirm_protocol1_custody_from_row,
        mark_protocol1_awaiting_custody,
    )

    custody_repo = get_team_custody_repository(agent)
    schedule_store = agent.stores.schedule_store
    worker_records = getattr(schedule_store, "worker_records", None)
    now_ts = _recovery_now(agent).isoformat()

    for task_id, source_owner_id in sorted(taken_over_from_owner.items()):
        info = await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, task_id
        )
        if info is None:
            continue
        has_terminal_record = await agent.task_manager.operations_runtime.run(
            partial(has_terminalization_record, agent.task_manager), task_id
        )
        if await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_terminal_state, info.state
        ):
            if not has_terminal_record:
                continue
            needs_notify = (
                info.state == ProgressState.FAILED
                and not await agent.task_manager.operations_runtime.run(
                    partial(is_terminal_requester_notified, agent.task_manager), task_id
                )
                and bool(getattr(getattr(info, "meta", None), "is_response_requested", False))
            )
            if not needs_notify:
                continue
        custody_row = (
            await asyncio.to_thread(custody_repo.get, team_id, task_id)
            if custody_repo is not None
            else None
        )
        if custody_row is None and not getattr(info, "protocol1_custody", False):
            occurrence = (
                await agent.task_manager.operations_runtime.run(
                    worker_records.for_task, task_id, team_id
                )
                if worker_records is not None
                else None
            )
            gw_ctx = getattr(getattr(info, "meta", None), "gateway_context", None)
            raw_sched = getattr(gw_ctx, "scheduled_job_id", None)
            sched_id = (
                str(occurrence.schedule_id)
                if occurrence is not None
                else (str(raw_sched).strip() if isinstance(raw_sched, str) and raw_sched.strip() else None)
            )
            if occurrence is not None or (sched_id is not None and getattr(info.task, "parent_task_id", None) is None):
                agent.logger.info(
                    "Adopted a locally-started scheduled run from a gone holder via ScheduleStore receipt transfer "
                    "(no team_services custody row exists for locally-started scheduled runs). "
                    "event=takeover_local_scheduled_run_adopted agent_id=%s task_id=%s schedule_id=%s "
                    "from_owner_agent_id=%s",
                    agent.id,
                    task_id,
                    sched_id or "-",
                    source_owner_id,
                )
                continue
            continue

        held_by_self = bool(
            custody_row is not None
            and custody_row.state == STATE_CLAIMED
            and custody_row.holder_agent_id == str(agent.id)
        )
        if custody_row is not None and (
            custody_row.is_terminal
            or custody_row.state == STATE_HANDED_BACK
            or (custody_row.stop_requested and not (held_by_self and has_terminal_record))
        ):
            if has_terminal_record:
                outcome = (
                    f"custody_{custody_row.state}"
                    if (custody_row.is_terminal or custody_row.state == STATE_HANDED_BACK)
                    else "custody_stop_requested"
                )
                await finish_terminal_task_without_reply(agent, task_id, outcome=outcome)
                continue
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.remove_task, task_id
            )
            agent.logger.info(
                "Dropped adopted gone-holder task because team_services custody is already closed or handed back. "
                "event=protocol1_takeover_skipped_closed agent_id=%s task_id=%s state=%s stop_requested=%s",
                agent.id,
                task_id,
                custody_row.state,
                custody_row.stop_requested,
            )
            continue

        # Per C13/C16, only skip the reply on a durable cancellation tombstone when
        # this agent does not hold a STATE_CLAIMED custody row awaiting its closing result,
        # and never fail closed on a transient tombstone lookup error.
        if has_terminal_record and not held_by_self:
            cancelled = await lookup_durable_cancellation(agent, agent.task_manager, task_id)
            if cancelled is True:
                await finish_terminal_task_without_reply(agent, task_id, outcome="execution_cancelled")
                continue

        if custody_row is not None and custody_row.state == STATE_QUEUED:
            # C42 (Probe T / T2): Unclaimed admitted task whose task.claimed was never recorded yet.
            # Keep it awaiting custody with takeover_from_agent_id=None so rearm sends task.claimed
            # and receives custody.confirmed from team_services instead of calling custody.decide.
            await agent.task_manager.operations_runtime.run(
                partial(
                    mark_protocol1_awaiting_custody,
                    agent.task_manager,
                    task_id,
                    awaiting_since=now_ts,
                    custody_token=None,
                    takeover_from_agent_id=None,
                )
            )
            agent.logger.info(
                "Adopted unclaimed queued task gated behind awaiting_custody for task.claimed confirmation (C42). "
                "event=protocol1_takeover_queued_unclaimed agent_id=%s task_id=%s from_owner=%s",
                agent.id,
                task_id,
                source_owner_id,
            )
            continue

        if held_by_self and custody_row is not None:
            if has_terminal_record and custody_row.stop_requested:
                # C13: A STATE_CLAIMED + stop_requested row already held by this agent still expects
                # the holder's task.result (and retrying task.claimed would cancel the row before
                # the failure reason is delivered). Confirm custody locally with the row's token so
                # the terminalization sweep sends the FAILED task.result and closes the row.
                row_token = await agent.task_manager.operations_runtime.run(
                    partial(
                        confirm_protocol1_custody_from_row,
                        agent.task_manager,
                        task_id,
                        custody_row,
                    )
                )
                if row_token is not None:
                    agent.logger.info(
                        "Confirmed held stop_requested custody locally for an unarchived terminal task so the failure reply closes the row (C13). "
                        "event=protocol1_takeover_held_stop_requested_terminal_ready agent_id=%s task_id=%s custody_token=%d",
                        agent.id,
                        task_id,
                        row_token,
                    )
                continue
            # Custody already moved to this agent id before a restart prior to snapshot commit;
            # gate behind awaiting_custody so rearm sends recovered task.claimed and gets custody.confirmed.
            await agent.task_manager.operations_runtime.run(
                partial(
                    mark_protocol1_awaiting_custody,
                    agent.task_manager,
                    task_id,
                    awaiting_since=now_ts,
                    custody_token=max(1, int(custody_row.custody_token or 1)),
                    takeover_from_agent_id=source_owner_id,
                )
            )
            continue

        seen_token = (
            int(custody_row.custody_token)
            if custody_row is not None and custody_row.custody_token >= 1
            else max(1, int(getattr(info, "custody_token", None) or 1))
        )
        from_holder = (
            str(custody_row.holder_agent_id)
            if custody_row is not None and custody_row.holder_agent_id
            else source_owner_id
        )
        await agent.task_manager.operations_runtime.run(
            partial(
                mark_protocol1_awaiting_custody,
                agent.task_manager,
                task_id,
                awaiting_since=now_ts,
                custody_token=seen_token,
                takeover_from_agent_id=from_holder,
            )
        )
        if coordinator is not None:
            coordinator.register_pending_takeover(
                task_id,
                from_holder_agent_id=from_holder,
                seen_custody_token=seen_token,
            )
        agent.logger.info(
            "Adopted gone-holder task gated behind team_services custody.decide reassignment. "
            "event=protocol1_takeover_queued agent_id=%s task_id=%s from_holder=%s seen_custody_token=%d",
            agent.id,
            task_id,
            from_holder,
            seen_token,
        )


async def recover_runtime_after_restart(agent: Any) -> None:
    stored_runtime_team_id = await agent.task_manager.operations_runtime.run(
        agent.task_manager.runtime_snapshot_coordinator.get_stored_runtime_team_id,
    )
    stored_deferred_team_id = await agent.deferred_inbox.stored_team_id()
    same_role_takeover_enabled = bool(
        getattr(agent, "same_role_runtime_takeover_enabled", True)
    )

    restored_deferred = False

    if stored_runtime_team_id and stored_runtime_team_id != agent.team_id:
        restored_runtime = await agent.task_manager.operations_runtime.run(
            agent.task_manager.runtime_snapshot_coordinator.restore_runtime_state,
        )
        if restored_runtime:
            await discard_runtime_state_for_team_change(agent, stored_runtime_team_id)
    else:
        restored_runtime = await _restore_with_one_retry(agent, same_role_takeover_enabled)
        if restored_runtime:
            dropped_terminal = restored_runtime.get("dropped_terminal_task_statuses") or {}
            conv_store = getattr(getattr(agent, "stores", None), "conversation_store", None)
            if (
                dropped_terminal
                and conv_store is not None
                and callable(getattr(conv_store, "reconcile_terminal_turns_for_tasks", None))
            ):
                try:
                    await agent.task_manager.operations_runtime.run(
                        conv_store.reconcile_terminal_turns_for_tasks,
                        dropped_terminal,
                    )
                except Exception as exc:
                    agent.logger.warning(
                        "Failed to finalize conversation turns for dropped terminal recovered tasks. "
                        "event=recovered_dropped_turns_reconcile_failed agent_id=%s error=%s",
                        agent.id,
                        exc,
                    )
            await stop_left_out_delegations(agent, restored_runtime.get("left_out_delegations") or [])
            await prepare_protocol1_takeover_tasks(
                agent, restored_runtime.get("taken_over_from_owner") or {}
            )

    if stored_deferred_team_id and stored_deferred_team_id != agent.team_id:
        agent.logger.warning(
            f"[{agent.id}] Discarding deferred messages from prior team "
            f"{stored_deferred_team_id} after restart into {agent.team_id}."
        )
        await agent.deferred_inbox.clear()
    else:
        if same_role_takeover_enabled:
            restored_deferred = await _take_over_deferred_messages(agent)
        if not restored_deferred:
            restored_deferred = await agent.deferred_inbox.restore()

    if same_role_takeover_enabled and getattr(agent, "is_team_lead", False):
        await _discover_gone_prior_lead_ids(agent)
        _trigger_gone_lead_protocol1_drains(agent)

    # C08 / C11: Reconcile any drifted open WorkLedger rows against restored/archived task state
    # before waiting roots are re-queued (and even when no active runtime snapshot remained).
    from custom_agents.work_ledger import work_ledger_for_agent

    work_ledger = work_ledger_for_agent(agent)
    if work_ledger is not None:
        try:
            # C10: Pass a zero-arg closure so TaskOperationRuntime.run does not deep-copy
            # live TaskManager state (event loop / contextvars / futures).
            await agent.task_manager.operations_runtime.run(
                lambda: work_ledger.reconcile_terminal_tasks(agent.task_manager),
            )
        except Exception as exc:
            agent.logger.warning(
                "Startup WorkLedger terminal reconciliation failed. "
                "event=work_ledger_terminal_reconcile_failed agent_id=%s error=%s",
                agent.id,
                exc,
            )

    if not restored_runtime and not restored_deferred:
        return

    await _transition_recovered_tasks(agent)


async def _transition_recovered_tasks(
    agent: Any,
    *,
    task_ids: Optional[Collection[str]] = None,
) -> None:
    """Apply post-restore state transitions to recovered tasks (all at startup, or only ``task_ids`` on live adoption)."""

    from custom_agents.task_manager import mark_protocol1_stale_on_confirm
    from custom_agents.worker_steering_hold import (
        attach_hold_registry_to_task_manager,
        record_local_hold_timeout_history,
        resolve_worker_hold_timing,
        schedule_hold_deadline_wakeup,
    )

    hold_registry = attach_hold_registry_to_task_manager(agent)
    hold_seconds, hold_margin_seconds = resolve_worker_hold_timing(agent)

    scope = set(task_ids) if task_ids is not None else None
    now_ts = _recovery_now(agent).isoformat()
    if scope is None:
        # Finish unarchived terminal tasks BEFORE inspecting WAITING roots so
        # pending plan-step and isolated-recovery merges observe the pre-recovery
        # WAITING root state rather than waking the root ahead of remaining steps.
        await _finish_unarchived_terminal_tasks(agent, now_ts)
    await _close_upgraded_partial_delegated_subtasks(agent, scope=scope, now_ts=now_ts)
    for task_info in await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_locally_executable_task_infos,
    ):
        task_id = task_info.task.task_id
        if scope is not None and task_id not in scope:
            continue
        if await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_terminal_state, task_info.state
        ):
            continue
        # C05 + C28: Rebuild any persisted steering holds and closed-session markers
        # before recovered tasks are re-queued so held workers stay paused until
        # released or their local hold deadline expires.
        hold_registry.rebuild_holds_from_history(
            task_id=task_id,
            history=task_info.task.execution_history or (),
            steering_hold_seconds=hold_seconds,
            steering_hold_margin_seconds=hold_margin_seconds,
        )
        # C23 + C06: Reconcile any lingering post-access in-flight outward markers from a crash
        # before the task resumes so ambiguous external side effects are reported as outcome_unknown.
        from custom_agents.pending_report_runtime import reconcile_task_in_flight_on_recovery

        reconcile_task_in_flight_on_recovery(agent, task_id)
        for active_hold in hold_registry.active_sessions(task_id):
            schedule_hold_deadline_wakeup(
                agent,
                task_id=task_id,
                deadline=active_hold.local_deadline,
            )
        if hold_registry.is_timed_out_locally(task_id):
            unnotified = hold_registry.consume_unnotified_local_timeouts(task_id)
            if unnotified:
                await record_local_hold_timeout_history(
                    agent,
                    task_id=task_id,
                    sessions=unnotified,
                )
        # The supervisor can stop us after another tool has moved this task
        # into a wait, or after recovery has re-queued it. Its saved state
        # does not tell us whether it asked for a restart.
        await tell_task_about_its_restarts(agent, task_id, now_ts)

        if getattr(task_info, "fail_stale_on_custody_confirmed", False) and getattr(
            task_info, "awaiting_custody", False
        ):
            # Already marked to fail stale once custody.confirmed arrives; keep out of the runnable queue.
            continue

        if await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_executing_state, task_info.state
        ):
            if has_pending_human_interaction(agent.task_manager, task_id):
                # A crash right after saving a wait blocker and before saving
                # ProgressState.WAITING: the pause is already durable, so move
                # the task into WAITING instead of failing or re-queueing it.
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.append_history_entry,
                    task_id,
                    "Recovery found a saved wait record for this task; returned it to WAITING.",
                    entry_type=TaskHistoryType.STATE_CHANGE,
                    importance=TaskHistoryImportance.NORMAL,
                    timestamp=now_ts,
                )
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.update_main_task_state,
                    task_id,
                    ProgressState.WAITING,
                    now_ts,
                )
                continue
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.append_history_entry,
                task_id,
                "Agent restarted while this task was executing. Attempting recovery from the last durable state.",
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.HIGH,
                timestamp=now_ts,
            )
            should_fail, snapshot_age_seconds = should_fail_stale_executing_recovery(
                agent,
                task_info,
                now_ts,
            )
            if should_fail:
                if getattr(task_info, "awaiting_custody", False):
                    # C28(2): Defer failing stale taken-over execution until custody.confirmed arrives
                    # so our failure task.result carries confirmed custody and is accepted.
                    await agent.task_manager.operations_runtime.run(
                        partial(
                            mark_protocol1_stale_on_confirm,
                            agent.task_manager,
                            task_id,
                            enabled=True,
                        )
                    )
                    await agent.task_manager.operations_runtime.run(
                        agent.task_manager.append_history_entry,
                        task_id,
                        "Persisted execution snapshot exceeded restart_executing_task_grace_seconds while "
                        "awaiting custody confirmation; recovery will fail the task once custody is confirmed.",
                        entry_type=TaskHistoryType.TASK_EVENT,
                        importance=TaskHistoryImportance.HIGH,
                        timestamp=now_ts,
                    )
                    continue
                error_message = (
                    "Agent restarted while this task was executing, and the persisted execution snapshot "
                    f"was stale for {snapshot_age_seconds:.1f}s. Recovery failed the task instead of "
                    "retrying the same in-flight tool call."
                )
                await fail_recovered_executing_task(
                    agent,
                    task_info,
                    now_ts=now_ts,
                    reason=error_message,
                    snapshot_age_seconds=snapshot_age_seconds,
                )
                continue
            if (
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.has_pending_subtasks, task_id
                )
                or await agent.task_manager.operations_runtime.run(
                    agent.task_manager.is_waiting_on_task_query, task_id
                )
                or await agent.task_manager.operations_runtime.run(
                    agent.task_manager.has_pending_plan_or_recovery_children, task_id
                )
            ):
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.append_history_entry,
                    task_id,
                    "Recovery detected external dependencies still pending; task returned to WAITING.",
                    entry_type=TaskHistoryType.STATE_CHANGE,
                    importance=TaskHistoryImportance.NORMAL,
                    timestamp=now_ts,
                )
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.update_main_task_state,
                    task_id,
                    ProgressState.WAITING,
                    now_ts,
                )
            else:
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.append_history_entry,
                    task_id,
                    "Recovery re-queued the interrupted task to retry from the latest durable checkpoint.",
                    entry_type=TaskHistoryType.TASK_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    timestamp=now_ts,
                )
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.update_main_task_state,
                    task_id,
                    ProgressState.ACCEPTED,
                    now_ts,
                )
                await agent.task_manager.operations_runtime.run(
                    agent.task_manager.enqueue_task, task_id, front=True
                )
            continue

        if task_info.state == ProgressState.PAUSED:
            await _preserve_or_requeue_recovered_pause(
                agent,
                task_id=task_id,
                now_ts=now_ts,
            )
            continue

        if await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_blocked_state, task_info.state
        ):
            if (
                has_pending_human_interaction(agent.task_manager, task_id)
                or await agent.task_manager.operations_runtime.run(
                    agent.task_manager.has_pending_subtasks, task_id
                )
                or await agent.task_manager.operations_runtime.run(
                    agent.task_manager.is_waiting_on_task_query, task_id
                )
                or await agent.task_manager.operations_runtime.run(
                    agent.task_manager.has_pending_plan_or_recovery_children, task_id
                )
            ):
                continue
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.append_history_entry,
                task_id,
                "Recovery found no remaining blockers for this waiting task; it was re-queued to resume.",
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.NORMAL,
                timestamp=now_ts,
            )
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.update_main_task_state,
                task_id,
                ProgressState.ACCEPTED,
                now_ts,
            )
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.enqueue_task, task_id, front=True
            )
            continue

        if await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_runnable_state, task_info.state
        ):
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.enqueue_task, task_id
            )

    # No paused turn survives a restart: clear held-answer marks (all at startup, or only the
    # newly adopted task_ids on a running agent so live paused turns stay untouched).
    await _clear_stale_wait_answer_marks(agent, task_ids=scope)
    if scope is None:
        await _resume_ended_setup_runs(agent)
        await _resume_due_timed_waits(agent)
    if bool(getattr(agent, "is_team_lead", False)):
        from custom_agents.lead_steering_runtime import recover_lead_steering_turns_after_restart

        await recover_lead_steering_turns_after_restart(agent)


async def _finish_unarchived_terminal_tasks(agent: Any, now_ts: str) -> None:
    """Finish pending terminalizations and notify unnotified FAILED requesters once on startup."""
    try:
        await finish_unarchived_terminal_tasks(
            agent,
            now_ts,
            spaced_pass=False,
            notify_failed_requesters=True,
            wake=False,
        )
    except Exception:
        agent.logger.exception(
            "Could not finish unarchived terminal tasks during recovery. "
            "event=terminal_task_recovery_failed agent_id=%s",
            agent.id,
        )


def _has_partial_subtask_history_entry(parent_info: Any, subtask_id: str) -> bool:
    history = getattr(getattr(parent_info, "task", None), "execution_history", None) or ()
    return any(
        getattr(entry, "entry_type", None) == TaskHistoryType.SUBTASK_EVENT
        and getattr(entry, "related_task_id", None) == subtask_id
        and isinstance(getattr(entry, "details", None), Mapping)
        and entry.details.get("outcome") == "partial"
        for entry in history
    )


def _close_open_delegated_row_for_upgrade(
    agent: Any,
    *,
    team_id: Optional[str],
    storage_settings: Any,
    subtask_id: str,
) -> bool:
    from custom_agents.delegated_work_runtime import delegated_tasks
    from storage.delegated_task_repository import (
        DELEGATED_CANCELLED,
        DELEGATED_FAILED,
        DELEGATED_FINISHED,
    )

    if not team_id or storage_settings is None:
        return False
    closed_statuses = frozenset({DELEGATED_FINISHED, DELEGATED_FAILED, DELEGATED_CANCELLED})
    repo = delegated_tasks(agent)
    existing_row = repo.get(str(team_id), subtask_id)
    if existing_row is None or existing_row.status in closed_statuses:
        return False
    repo.mark_closed(
        team_id=str(team_id),
        task_id=subtask_id,
        status=DELEGATED_FINISHED,
    )
    return True


def _close_open_thread_delegation_for_upgrade(
    manager: Any,
    *,
    team_id: Optional[str],
    owner_agent_id: Optional[str],
    parent_task_id: str,
    subtask_id: str,
    now_ts: str,
) -> bool:
    from storage.thread_record_sql import ThreadRecordChanges

    runtime_store = getattr(manager, "runtime_state_store", None)
    list_delegations = getattr(runtime_store, "list_task_thread_delegations", None)
    if not team_id or not owner_agent_id or not callable(list_delegations):
        return False
    rows = list_delegations(
        team_id=str(team_id),
        owner_agent_id=str(owner_agent_id),
        parent_task_id=parent_task_id,
    )
    if not any(row.child_task_id == subtask_id and row.status != "closed" for row in rows):
        return False
    manager.runtime_snapshot_coordinator._persist_runtime_state(
        task_id=subtask_id,
        thread_changes=ThreadRecordChanges(close_delegations=((subtask_id, now_ts),)),
    )
    return True


def _ensure_partial_subtask_parent_history_for_upgrade(
    manager: Any,
    *,
    parent_task_id: str,
    subtask_id: str,
    subtask_info: Any,
) -> bool:
    from custom_agents.task_state_transitions import bubble_partial_subtask_history
    from storage.task_runtime_state import is_task_finished_for_manager

    parent_info = manager.get_task_info(parent_task_id)
    if parent_info is None:
        return False
    if is_task_finished_for_manager(manager, parent_task_id, parent_info.state):
        return False
    if _has_partial_subtask_history_entry(parent_info, subtask_id):
        return False
    bubble_partial_subtask_history(manager, parent_task_id, subtask_info)
    return True


def _close_upgraded_partial_delegated_subtasks_on_lane(
    agent: Any,
    *,
    scope: Optional[set[str]],
    now_ts: str,
) -> None:
    """In-place upgrade step (0.10.x / earlier 0.11.x -> 0.11.x): close saved PARTIAL subtasks.

    Before this fix, a delegated subtask that ended in ``ProgressState.PARTIAL``
    left its ``delegated_tasks`` row ``running`` (or ``queued``), its
    ``agent_task_thread_delegations`` row ``open``, and no ``finished partially``
    entry in the parent's history. Closing them here before waiting parents are
    re-queued keeps ``inspect_delegated_work``, pruning, and parent history in
    sync across in-place upgrades.

    Upgrade step removal: remove once Universal Agents 0.13.0 ships (when
    0.11.x is before the previous minor version).
    """
    manager = agent.task_manager
    subtask_map = dict(
        getattr(getattr(manager, "task_state", None), "subtask_to_parent_map", {}) or {}
    )
    if not subtask_map:
        return
    identity = getattr(manager, "identity", None)
    team_id = getattr(agent, "team_id", None) or getattr(identity, "team_id", None)
    owner_agent_id = getattr(identity, "owner_agent_id", None) or getattr(agent, "id", None)
    storage_settings = getattr(manager, "storage_settings", None)

    for subtask_id, parent_task_id in sorted(subtask_map.items()):
        if scope is not None and subtask_id not in scope and parent_task_id not in scope:
            continue
        subtask_info = manager.get_task_info(subtask_id)
        if subtask_info is None or subtask_info.state != ProgressState.PARTIAL:
            continue
        try:
            closed_delegated_row = _close_open_delegated_row_for_upgrade(
                agent,
                team_id=team_id,
                storage_settings=storage_settings,
                subtask_id=subtask_id,
            )
            closed_thread_row = _close_open_thread_delegation_for_upgrade(
                manager,
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                parent_task_id=parent_task_id,
                subtask_id=subtask_id,
                now_ts=now_ts,
            )
            added_parent_history = _ensure_partial_subtask_parent_history_for_upgrade(
                manager,
                parent_task_id=parent_task_id,
                subtask_id=subtask_id,
                subtask_info=subtask_info,
            )
        except Exception:
            agent.logger.exception(
                "Upgrade step failed while closing pre-upgrade partial delegated subtask state. "
                "event=upgrade_close_partial_delegated_subtask_failed agent_id=%s "
                "parent_task_id=%s subtask_id=%s",
                getattr(agent, "id", "-"),
                parent_task_id,
                subtask_id,
            )
            continue
        if closed_delegated_row or closed_thread_row or added_parent_history:
            agent.logger.info(
                "Upgrade step closed pre-upgrade partial delegated subtask state during recovery. "
                "event=upgrade_closed_partial_delegated_subtask agent_id=%s parent_task_id=%s "
                "subtask_id=%s closed_delegated_row=%s closed_thread_row=%s added_parent_history=%s",
                getattr(agent, "id", "-"),
                parent_task_id,
                subtask_id,
                closed_delegated_row,
                closed_thread_row,
                added_parent_history,
            )


async def _close_upgraded_partial_delegated_subtasks(
    agent: Any,
    *,
    scope: Optional[set[str]],
    now_ts: str,
) -> None:
    """Run the 0.11.x in-place upgrade cleanup for saved PARTIAL delegated subtasks."""
    try:
        await agent.task_manager.operations_runtime.run(
            partial(
                _close_upgraded_partial_delegated_subtasks_on_lane,
                agent,
                scope=scope,
                now_ts=now_ts,
            )
        )
    except Exception:
        agent.logger.exception(
            "Upgrade step failed while closing pre-upgrade partial delegated subtask state. "
            "event=upgrade_close_partial_delegated_subtask_failed agent_id=%s",
            getattr(agent, "id", "-"),
        )


async def _clear_stale_wait_answer_marks(
    agent: Any,
    *,
    task_ids: Optional[Collection[str]] = None,
) -> None:
    """Clear held-answer marks left on setup-run or timed-wait blockers from before a restart.

    No paused turn survives a restart, so every held-answer mark is stale,
    including for an agent whose configured id stays the same across restarts.
    Clearing all marks once here logs a single neutral event rather than
    reporting timed-wait marks under a setup-run event name.
    """
    try:
        cleared = await agent.task_manager.operations_runtime.run(
            partial(clear_answer_marks, agent.task_manager, task_ids=task_ids)
        )
        if cleared:
            agent.logger.info(
                "Removed held-answer marks left from before the restart. "
                "event=wait_answer_marks_cleared task_ids=%s",
                ",".join(cleared),
            )
    except Exception:
        agent.logger.exception(
            "Could not clear stale held-answer marks during startup recovery. "
            "event=wait_answer_marks_clear_failed agent_id=%s",
            agent.id,
        )


async def _resume_ended_setup_runs(agent: Any) -> None:
    """Resume tasks whose ``set_up_tools`` run ended while the agent was down (``tool_setup_run_runtime``).

    A restart leaves no paused turn, so such a task resumes from a note with
    the run's result; without this it would wait for good, its record
    keeping it waiting above. Recovery only queues the task: startup wakes
    the drain once it is ready. A failure is logged; the task keeps its
    record (a failed resume puts it back), so the scheduler pass tries again.
    It reads only the tasks restored above, so an agent that drains for
    another message contract, which takes no gone agent's work over, resumes
    only its own.
    """
    from custom_agents._ports import TOOL_SETUP_RUN_PORT

    try:
        await TOOL_SETUP_RUN_PORT.require().resume_ended_setup_runs(agent, at_start=True)
    except Exception:
        agent.logger.exception(
            "Could not resume tasks whose setup run ended during the restart. "
            "event=setup_run_recovery_failed agent_id=%s",
            agent.id,
        )


async def _resume_due_timed_waits(agent: Any) -> None:
    """Resume tasks whose timed wait came due while the agent was down (``timed_wait_runtime``).

    Not-yet-due timed waits stay ``WAITING`` until the scheduler pass sees
    their resume time pass; due waits are queued from a durable note without
    waking the drain (startup wakes the drain once ready).
    """
    from custom_agents.shared_work_runtime import resume_due_shared_work_waits
    from custom_agents.timed_wait_runtime import resume_due_timed_waits

    try:
        await resume_due_timed_waits(agent, at_start=True)
    except Exception:
        agent.logger.exception(
            "Could not resume tasks whose timed wait ended during the restart. "
            "event=timed_wait_recovery_failed agent_id=%s",
            agent.id,
        )
    try:
        await resume_due_shared_work_waits(agent, wake=False)
    except Exception:
        agent.logger.exception(
            "Could not resume tasks whose shared-work wait ended during the restart. "
            "event=shared_work_wait_recovery_failed agent_id=%s",
            agent.id,
        )
