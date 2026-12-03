"""Restart and role-takeover recovery helpers for UniversalAgent."""

from __future__ import annotations

import asyncio
import contextlib
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Dict, List, Mapping, Optional, Sequence

from custom_agents.agent_liveness import LivenessPurpose, gone_owner_ids
from custom_agents.orphaned_subtasks import stop_left_out_delegations
from custom_agents.task_human_interaction_blockers import (
    clear_answer_marks,
    has_pending_human_interaction,
)
from custom_agents.task_records import TaskInfo
from custom_messages.contracts.runtime_snapshot_v3 import decode_runtime_snapshot
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.enums import ProgressState, TaskHistoryImportance, TaskHistoryType, TaskQueryDecision
from custom_messages.wire.frame import FrameRefused
from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS
from custom_messages.wire.values import parse_timestamp
from storage.runtime_custody import CustodyStore, RuntimeRecoveryConflict
from storage.team_custody_repository import (
    LEGACY_MIGRATION_REQUESTER,
    STATE_CLAIMED,
    STATE_HANDED_BACK,
    TeamTaskCustodyRecord,
)

_TERMINAL_PROGRESS_STATES = frozenset(
    {
        ProgressState.COMPLETED,
        ProgressState.FAILED,
        ProgressState.CANCELLED,
        ProgressState.ABANDONED,
    }
)
_CONNECTED_CUSTODY_WINDOW_SECONDS = 300


def should_fail_stale_executing_recovery(
    agent: Any,
    task_info: TaskInfo,
    now_ts: str,
) -> tuple[bool, Optional[float]]:
    grace_seconds = agent._recovery_retry_deadline_seconds()
    if grace_seconds is None:
        return False, None
    snapshot_ts = agent._parse_iso_timestamp(task_info.restored_runtime_updated_at)
    now_dt = agent._parse_iso_timestamp(now_ts)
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
        "restart_executing_task_grace_seconds": agent._recovery_retry_deadline_seconds(),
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
    await agent._finalize_conversation_turn(
        task_info, task_status=ProgressState.FAILED.value
    )
    custody_token = getattr(task_info, "custody_token", None)
    await agent.task_manager.operations_runtime.run(
        agent.task_manager.fail_task, task_id, reason, now_ts
    )
    try:
        error_kwargs: dict[str, Any] = {}
        if isinstance(custody_token, int) and not isinstance(custody_token, bool) and custody_token >= 1:
            error_kwargs["custody_token"] = custody_token
        await agent._send_task_error_response(
            task_info.task,
            task_info.header,
            task_info.meta,
            reason,
            **error_kwargs,
        )
    except Exception as exc:
        agent._logger.warning(
            f"[{agent.id}] Failed to send stale-recovery error response for task {task_id}: {exc}"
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
        agent._logger.exception(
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
    agent._logger.info(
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
        await agent._finalize_conversation_turn(
            task_info, task_status=ProgressState.FAILED.value
        )
        await agent.task_manager.operations_runtime.run(
            agent.task_manager.fail_task, task_info.task.task_id, error_message, now_ts
        )
        try:
            await agent._send_task_error_response(
                task_info.task,
                task_info.header,
                task_info.meta,
                error_message,
            )
        except Exception as exc:
            agent._logger.warning(
                f"[{agent.id}] Failed to send team-change discard response for task "
                f"{task_info.task.task_id}: {exc}"
            )
        if getattr(task_info, "protocol1_custody", False):
            from custom_agents.worker_handback_runtime import _can_send_team_stop

            if _can_send_team_stop(agent):
                from custom_agents.protocol1_control_work import (
                    deterministic_stop_id,
                    send_protocol1_task_stop,
                )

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
                    agent._logger.warning(
                        "Failed to close team_services custody for task discarded after team change. "
                        "event=team_change_custody_stop_failed agent_id=%s task_id=%s error=%s",
                        agent.id,
                        task_info.task.task_id,
                        exc,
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
        agent._logger.info(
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
    agent._logger.warning(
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
    state_store = getattr(agent, "_agent_state_store", None)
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


def _trigger_gone_lead_protocol1_drains(agent: Any) -> None:
    """Ask the attached protocol 1 bridge to drain recovered gone-lead consumers (C42)."""

    if not getattr(agent, "is_team_lead", False):
        return
    gone_ids = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    if not gone_ids:
        return
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    request_drains = getattr(bridge, "request_gone_agent_drains", None)
    if callable(request_drains):
        request_drains(gone_ids)


def _recovery_now(agent: Any) -> datetime:
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    clock = getattr(bridge, "clock", None)
    if not callable(clock):
        coordinator = getattr(bridge, "custody_coordinator", None) or getattr(
            agent, "_protocol1_custody_coordinator", None
        )
        clock = getattr(coordinator, "_clock", None)
    now = clock() if callable(clock) else datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _protocol1_state_handles(agent: Any) -> tuple[Optional[str], Any, Any]:
    """Return ``(installation, records, trust)`` from the agent's protocol 1 host when available."""

    bridge = getattr(agent, "_protocol1_work_bridge", None)
    host = getattr(agent, "_protocol1_host", None)
    msg_host = getattr(host, "host", None)
    records = getattr(msg_host, "records", None) or getattr(host, "records", None)
    trust = getattr(msg_host, "trust", None) or getattr(host, "trust", None)
    installation: Optional[str] = None
    identity_provider = getattr(bridge, "identity_provider", None)
    if callable(identity_provider):
        with contextlib.suppress(Exception):
            ident = identity_provider()
            installation = getattr(ident, "installation", None)
    if not installation and msg_host is not None:
        installation = getattr(getattr(msg_host, "identity", None), "installation", None)
    return installation, records, trust


async def _custody_window_open_until(
    agent: Any,
    row: TeamTaskCustodyRecord,
    *,
    now: datetime,
) -> Optional[datetime]:
    """Return when ``row``'s current holder custody window closes, or ``None`` if already closed (C03/C26).

    Mirrors ``team_services.custody_operations.CustodyOperations._check_custody_window_open``
    so startup recovery never overwrites or deletes a live holder's ``active_task_runtime`` row
    while ``team_services`` would still refuse ``custody.decide`` with ``custody_window_open``.
    """

    if row.state != STATE_CLAIMED or row.requester_id == LEGACY_MIGRATION_REQUESTER:
        return None

    installation, records, trust = _protocol1_state_handles(agent)
    if trust is not None and installation:
        # 1. Retired/revoked host -> window immediately closed.
        runtime = row.holder_runtime_id
        if runtime:
            if records is not None:
                with contextlib.suppress(FrameRefused, Exception):
                    await records.take_trust_record("revocations", f"revocations.{installation}", now=now)
            with trust.lock:
                certs = trust.store.certificates_of_runtime(installation, runtime)
                if certs and trust.store.revoked(certs[-1]):
                    return None
        # 2. Ended holder session -> window immediately closed.
        sess_id = row.holder_session_id
        if sess_id:
            if records is not None:
                from team_services.sessions import AGENT_SESSION, session_key

                with contextlib.suppress(FrameRefused, Exception):
                    await records.take_trust_record(
                        AGENT_SESSION,
                        session_key(installation, str(row.team_id), sess_id),
                        now=now,
                    )
            with trust.lock:
                sess = trust.store.agent_session(installation, str(row.team_id), sess_id)
            if sess is not None and sess.ends_at <= now:
                return None

    window = row.custody_window or {
        "renewed_by": "host_record",
        "seconds": _CONNECTED_CUSTODY_WINDOW_SECONDS,
    }
    if window.get("renewed_by") == "reconnection":
        try:
            ends_at = parse_timestamp(str(window["ends_at"]))
        except (KeyError, ValueError):
            return None
        window_end = ends_at + timedelta(seconds=CLOCK_SKEW_SECONDS)
        return window_end if now < window_end else None

    seconds = int(window.get("seconds") or _CONNECTED_CUSTODY_WINDOW_SECONDS)
    latest_issued = row.claimed_at or row.updated_at
    if latest_issued.tzinfo is None:
        latest_issued = latest_issued.replace(tzinfo=timezone.utc)
    holder_runtime = row.holder_runtime_id
    if holder_runtime and records is not None:
        try:
            stored_host = await records.read_report("host", holder_runtime, now=now)
        except FrameRefused as refused:
            if refused.code == "revoked":
                return None
            stored_host = None
        except Exception:  # noqa: BLE001 - best-effort host record read; keep floor from claimed_at
            stored_host = None
        if stored_host is not None:
            with contextlib.suppress(ValueError):
                host_issued = parse_timestamp(stored_host.record.document.issued_at)
                if host_issued > latest_issued:
                    latest_issued = host_issued

    window_end = latest_issued + timedelta(seconds=seconds + CLOCK_SKEW_SECONDS)
    return window_end if now < window_end else None


async def _partition_owners_by_custody_window(
    agent: Any,
    candidates: Sequence[Any],
    owner_ids: Sequence[str],
    *,
    now: datetime,
) -> tuple[list[str], dict[str, datetime]]:
    """C03 gate: split gone-owner candidates into immediately eligible vs custody-window-open deferred owners."""

    if not owner_ids:
        return [], {}
    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return list(owner_ids), {}
    from custom_agents.protocol1_control_work import get_team_custody_repository

    custody_repo = get_team_custody_repository(agent)
    if custody_repo is None:
        return list(owner_ids), {}

    by_owner = {row.owner_agent_id: row for row in candidates}
    eligible: list[str] = []
    deferred: dict[str, datetime] = {}

    for owner_id in owner_ids:
        snap_row = by_owner.get(owner_id)
        if snap_row is None:
            eligible.append(owner_id)
            continue
        try:
            snap = decode_runtime_snapshot(snap_row.runtime_state_json)
        except Exception:  # noqa: BLE001 - let normal recovery handle unreadable snapshots
            eligible.append(owner_id)
            continue
        executed_ids = [
            item.task_id
            for item in snap.tasks
            if item.task_id not in snap.subtask_to_parent_map
            and item.state not in _TERMINAL_PROGRESS_STATES
        ]
        open_until: Optional[datetime] = None
        open_task_ids: list[str] = []
        for task_id in executed_ids:
            custody_row = await asyncio.to_thread(custody_repo.get, team_id, task_id)
            if (
                custody_row is None
                or custody_row.state != STATE_CLAIMED
                or custody_row.holder_agent_id != owner_id
            ):
                continue
            window_end = await _custody_window_open_until(agent, custody_row, now=now)
            if window_end is not None:
                open_task_ids.append(task_id)
                if open_until is None or window_end > open_until:
                    open_until = window_end
        if open_until is not None:
            deferred[owner_id] = open_until
            agent._logger.warning(
                "Deferred startup takeover of saved work because the holder's protocol 1 custody window is "
                "still open; leaving holder's active_task_runtime intact (C03 gate). "
                "event=takeover_deferred_custody_window_open agent_id=%s owner_agent_id=%s "
                "task_ids=%s window_ends_at=%s",
                agent.id,
                owner_id,
                open_task_ids,
                open_until.isoformat(),
            )
        else:
            eligible.append(owner_id)

    return eligible, deferred


def _schedule_deferred_owner_takeovers(
    agent: Any,
    deferred: Mapping[str, datetime],
    *,
    now: datetime,
) -> None:
    """Schedule deferred C03 re-checks so a truly dead holder is adopted once its custody window closes."""

    if not deferred:
        return
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    coordinator = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    if coordinator is None or not hasattr(coordinator, "schedule_deferred_owner_takeover"):
        return

    async def _retry_owner(owner_id: str) -> Optional[float]:
        from custom_agents.contract_drain_state import is_contract_draining

        if is_contract_draining(agent) or not agent.team_id or not agent.named_agent_type:
            return None
        candidates = [
            row
            for row in agent.task_manager.runtime_state_store.peek_task_runtime_by_role(
                agent.team_id, agent.named_agent_type
            )
            if row.owner_agent_id == owner_id
        ]
        if not candidates:
            return None
        still_gone = await gone_owner_ids(
            agent, [owner_id], purpose=LivenessPurpose.STARTUP_TAKEOVER
        )
        if owner_id not in still_gone:
            return None
        check_now = _recovery_now(agent)
        eligible, still_deferred = await _partition_owners_by_custody_window(
            agent, candidates, [owner_id], now=check_now
        )
        if owner_id in still_deferred:
            next_end = still_deferred[owner_id]
            return max(0.05, (next_end - check_now).total_seconds() + 0.1)
        if not eligible:
            return None
        try:
            restored: Optional[Dict[str, Any]] = await agent.task_manager.operations_runtime.run(
                agent.task_manager.restore_runtime_state_for_owner_ids, eligible
            )
        except RuntimeRecoveryConflict:
            return None
        if not restored:
            return None
        _record_recovered_previous_agent_ids(agent, eligible)
        await stop_left_out_delegations(agent, restored.get("left_out_delegations") or [])
        await prepare_protocol1_takeover_tasks(agent, restored.get("taken_over_from_owner") or {})
        await _transition_recovered_tasks(agent)
        if bridge is not None and callable(getattr(bridge, "rearm_awaiting_tasks_if_ready", None)):
            await bridge.rearm_awaiting_tasks_if_ready()
        return None

    for owner_id, window_ends_at in sorted(deferred.items()):
        delay = max(0.05, (window_ends_at - now).total_seconds() + 0.1)
        coordinator.schedule_deferred_owner_takeover(
            owner_id,
            delay_seconds=delay,
            retry_callback=_retry_owner,
        )


async def _take_over_saved_tasks(agent: Any, *, last_attempt: bool = False) -> Optional[Dict[str, Any]]:
    """Adopt the saved tasks of gone agents of this type (``agent_liveness`` + C03 custody-window gate).

    Two agents of one type can start together, for example two startup agents
    or a startup agent and a pool worker, and decide the same owner is gone.
    The custody transfer lets only one of them commit; the other gets
    ``RuntimeRecoveryConflict``, and ``_restore_with_one_retry`` reads again:
    the work has its new holder, so the second read adopts only what is left.
    Before committing any snapshot transfer, the C03 gate checks whether a
    candidate owner's ``team_services`` custody window is still open and leaves
    that owner's ``active_task_runtime`` row untouched until the window closes,
    so a live holder wrongly judged gone never gets ``RuntimeCustodyLost``.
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
    if is_contract_draining(agent):
        return None
    now = _recovery_now(agent)
    eligible_owner_ids, deferred_owners = await _partition_owners_by_custody_window(
        agent, candidates, owner_ids, now=now
    )
    if deferred_owners:
        _schedule_deferred_owner_takeovers(agent, deferred_owners, now=now)
    if not eligible_owner_ids:
        return None
    try:
        restored: Optional[Dict[str, Any]] = await agent.task_manager.operations_runtime.run(
            agent.task_manager.restore_runtime_state_for_owner_ids, eligible_owner_ids
        )
    except RuntimeRecoveryConflict as conflict:
        if not last_attempt:
            raise
        agent._logger.error(
            "Saved work of gone agents changed again while this agent took it over; starting without it. "
            "event=role_takeover_lost_race agent_id=%s team_id=%s owner_agent_ids=%s error=%s",
            agent.id,
            agent.team_id,
            eligible_owner_ids,
            conflict,
        )
        return None
    if eligible_owner_ids:
        _record_recovered_previous_agent_ids(agent, eligible_owner_ids)
    return restored


async def _take_over_deferred_messages(agent: Any) -> bool:
    """Adopt the deferred messages of gone agents of this type; a lost race is logged (see above)."""
    from custom_agents.contract_drain_state import is_contract_draining

    if is_contract_draining(agent):
        return False
    decided: List[str] = []

    async def gone(owner_ids: List[str]) -> List[str]:
        decided.extend(await gone_owner_ids(agent, owner_ids, purpose=LivenessPurpose.DEFERRED_TAKEOVER))
        return [] if is_contract_draining(agent) else decided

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
    """Adopt the saved work of gone agents of this type, else restore this agent's own.

    On the last attempt a conflict is final: a contested takeover is skipped
    (``event=role_takeover_lost_race``) and a conflict on the agent's own work
    stops the start (``RuntimeRecoveryStartFailed``).
    """
    restored_runtime = None
    if same_role_takeover_enabled:
        restored_runtime = await _take_over_saved_tasks(agent, last_attempt=last_attempt)
    if not restored_runtime:
        try:
            restored_runtime = await agent.task_manager.operations_runtime.run(
                agent.task_manager.restore_runtime_state,
            )
        except RuntimeRecoveryConflict as conflict:
            if not last_attempt:
                raise
            agent._logger.error(
                "This agent's own saved work changed again while it was restored; the agent does not start. "
                "event=runtime_recovery_conflict_start_failed agent_id=%s team_id=%s named_agent_type=%s error=%s",
                agent.id,
                agent.team_id,
                agent.named_agent_type,
                conflict,
            )
            raise RuntimeRecoveryStartFailed(agent.id, agent.team_id, agent.named_agent_type) from conflict
    return restored_runtime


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
        agent._logger.warning(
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
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None:
        return
    coordinator = getattr(bridge, "custody_coordinator", None) or getattr(
        agent, "_protocol1_custody_coordinator", None
    )
    team_id = str(getattr(agent, "team_id", "") or "")
    if not team_id:
        return

    from custom_agents.protocol1_control_work import get_team_custody_repository
    from custom_agents.task_manager import mark_protocol1_awaiting_custody

    custody_repo = get_team_custody_repository(agent)
    schedule_store = getattr(agent, "_schedule_store", None)
    worker_records = getattr(schedule_store, "worker_records", None)
    now_ts = _recovery_now(agent).isoformat()

    for task_id, source_owner_id in sorted(taken_over_from_owner.items()):
        info = await agent.task_manager.operations_runtime.run(
            agent.task_manager.get_task_info, task_id
        )
        if info is None or await agent.task_manager.operations_runtime.run(
            agent.task_manager.is_terminal_state, info.state
        ):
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
                agent._logger.info(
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

        if custody_row is not None and (
            custody_row.is_terminal
            or custody_row.stop_requested
            or custody_row.state == STATE_HANDED_BACK
        ):
            await agent.task_manager.operations_runtime.run(
                agent.task_manager.remove_task, task_id
            )
            agent._logger.info(
                "Dropped adopted gone-holder task because team_services custody is already closed or handed back. "
                "event=protocol1_takeover_skipped_closed agent_id=%s task_id=%s state=%s stop_requested=%s",
                agent.id,
                task_id,
                custody_row.state,
                custody_row.stop_requested,
            )
            continue

        if custody_row is not None and custody_row.state == STATE_CLAIMED and custody_row.holder_agent_id == str(agent.id):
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
        agent._logger.info(
            "Adopted gone-holder task gated behind team_services custody.decide reassignment. "
            "event=protocol1_takeover_queued agent_id=%s task_id=%s from_holder=%s seen_custody_token=%d",
            agent.id,
            task_id,
            from_holder,
            seen_token,
        )


async def recover_runtime_after_restart(agent: Any) -> None:
    stored_runtime_team_id = await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_stored_runtime_team_id,
    )
    stored_deferred_team_id = await agent.deferred_inbox.stored_team_id()
    same_role_takeover_enabled = bool(
        getattr(agent, "same_role_runtime_takeover_enabled", True)
    )

    restored_deferred = False

    if stored_runtime_team_id and stored_runtime_team_id != agent.team_id:
        restored_runtime = await agent.task_manager.operations_runtime.run(
            agent.task_manager.restore_runtime_state,
        )
        if restored_runtime:
            await discard_runtime_state_for_team_change(agent, stored_runtime_team_id)
    else:
        restored_runtime = await _restore_with_one_retry(agent, same_role_takeover_enabled)
        if restored_runtime:
            await stop_left_out_delegations(agent, restored_runtime.get("left_out_delegations") or [])
            await prepare_protocol1_takeover_tasks(
                agent, restored_runtime.get("taken_over_from_owner") or {}
            )

    if stored_deferred_team_id and stored_deferred_team_id != agent.team_id:
        agent._logger.warning(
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

    if not restored_runtime and not restored_deferred:
        return

    await _transition_recovered_tasks(agent)


async def _transition_recovered_tasks(agent: Any) -> None:
    """Apply post-restore state transitions to locally executable tasks (shared by startup and deferred C03 recovery)."""

    from custom_agents.task_manager import mark_protocol1_stale_on_confirm

    now_ts = _recovery_now(agent).isoformat()
    for task_info in await agent.task_manager.operations_runtime.run(
        agent.task_manager.get_locally_executable_task_infos,
    ):
        task_id = task_info.task.task_id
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
            if await agent.task_manager.operations_runtime.run(
                agent.task_manager.has_pending_subtasks, task_id
            ) or await agent.task_manager.operations_runtime.run(
                agent.task_manager.is_waiting_on_task_query, task_id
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

    # No paused turn survives a restart: clear all held-answer marks once before
    # recovering setup runs and due timed waits.
    await _clear_stale_wait_answer_marks(agent)
    await _resume_ended_setup_runs(agent)
    await _resume_due_timed_waits(agent)


async def _clear_stale_wait_answer_marks(agent: Any) -> None:
    """Clear held-answer marks left on setup-run or timed-wait blockers from before a restart.

    No paused turn survives a restart, so every held-answer mark is stale,
    including for an agent whose configured id stays the same across restarts.
    Clearing all marks once here logs a single neutral event rather than
    reporting timed-wait marks under a setup-run event name.
    """
    try:
        cleared = await agent.task_manager.operations_runtime.run(
            partial(clear_answer_marks, agent.task_manager)
        )
        if cleared:
            agent._logger.info(
                "Removed held-answer marks left from before the restart. "
                "event=wait_answer_marks_cleared task_ids=%s",
                ",".join(cleared),
            )
    except Exception:
        agent._logger.exception(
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
    from custom_agents.tool_setup_run_runtime import resume_ended_setup_runs

    try:
        await resume_ended_setup_runs(agent, at_start=True)
    except Exception:
        agent._logger.exception(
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
    from custom_agents.timed_wait_runtime import resume_due_timed_waits

    try:
        await resume_due_timed_waits(agent, at_start=True)
    except Exception:
        agent._logger.exception(
            "Could not resume tasks whose timed wait ended during the restart. "
            "event=timed_wait_recovery_failed agent_id=%s",
            agent.id,
        )
