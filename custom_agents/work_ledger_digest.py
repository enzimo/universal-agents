"""Every-turn compact bounded ``Your Work:`` digest from ``WorkLedger`` (11A.4, A3, C01, C02).

Renders a bounded, strictly person-scoped summary of the agent's current task, open
``T/S/Q/A/R`` labels, open waits (with deadline and overdue markers), owed answers,
requester/lead availability from ``TeamViewReader.roster_agent``, pending outbox count
from ``Protocol1DurableOutboxRepository.count_pending``, and changes since the executing
task's ``digest_cursor_seq``.

Retry safety (C01): ``build_work_ledger_digest`` returns a ``commit`` callback that
advances ONLY the executing task's ``digest_cursor_seq``. ``DefaultContextEngine`` invokes
``commit`` exclusively in ``post_invocation`` when ``error is None``, so failed turns
(provider overflow, failover requeue, validation error, tool limit, crash) keep the cursor
unchanged and retries see the exact same changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import Any, Callable, Optional, Sequence

from custom_agents.work_ledger import (
    LABEL_KIND_ATTACHMENT,
    LABEL_KIND_QUESTION,
    LABEL_KIND_REPORT,
    LABEL_KIND_SUBTASK,
    STANDIN_STATE_ABANDONED,
    STANDIN_STATE_OFFLINE_AS_EXPECTED,
    STANDIN_STATE_OVERDUE,
    STANDIN_STATE_UNREACHABLE,
    WorkLedger,
    WorkLedgerEventRow,
    WorkLedgerTaskRow,
    WorkLedgerWaitRow,
    is_task_visible,
    subtask_target_agent_type,
)
from storage.work_ledger_sql import WorkLedgerLabelRow
from storage.work_ledger_types import LedgerVisibilityScope

_LOGGER = logging.getLogger(__name__)

MAX_DIGEST_CHARS = 3600
MAX_OPEN_TASKS = 8
MAX_OPEN_LABELS = 24
MAX_OPEN_WAITS = 12
MAX_RECENT_EVENTS = 10
MAX_CURSOR_EVENT_SCAN = 100

_OFFLINE_AVAILABILITIES = frozenset({"offline", "disconnected", "away", "unavailable", "gone"})


@dataclass(frozen=True)
class WorkLedgerDigestResult:
    """Rendered ``Your Work:`` digest plus retry-safe per-task cursor commit callback (C01)."""

    text: str
    commit: Optional[Callable[[], None]] = None
    max_event_seq: int = 0
    task_id: Optional[str] = None


def _utc_now(now: Optional[datetime] = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def _parse_iso_utc(raw: Optional[str]) -> Optional[datetime]:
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
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _sanitize_inline(text: Optional[str], *, max_len: int = 120) -> str:
    if not text:
        return ""
    one_line = " ".join(str(text).split())
    if len(one_line) > max_len:
        return one_line[: max_len - 1].rstrip() + "…"
    return one_line


def _format_task_line(task: WorkLedgerTaskRow, *, is_current: bool, now_dt: datetime) -> str:
    parts = [f"{task.label} [{task.state}]"]
    if task.intent_version > 0:
        parts.append(f"intent v{task.intent_version}")
    if task.deadline_at:
        dl = _parse_iso_utc(task.deadline_at)
        overdue = " OVERDUE" if dl is not None and dl <= now_dt else ""
        parts.append(f"deadline {task.deadline_at}{overdue}")
    if task.intent_text:
        parts.append(f'"{_sanitize_inline(task.intent_text, max_len=90)}"')
    prefix = "Current task: " if is_current else "- "
    return prefix + " | ".join(parts)


def _stale_intent_tag(
    label_row: WorkLedgerLabelRow,
    *,
    task_intent_map: Optional[dict[str, int]] = None,
) -> Optional[str]:
    """Return a compact stale-intent marker when a subtask result predates current request intent (A4)."""

    if label_row.label_kind != LABEL_KIND_SUBTASK:
        return None
    meta = label_row.metadata or {}
    raw_res_iv = meta.get("result_intent_version")
    res_iv = (
        int(raw_res_iv)
        if isinstance(raw_res_iv, int) and not isinstance(raw_res_iv, bool) and raw_res_iv >= 0
        else None
    )
    req_iv = (task_intent_map or {}).get(label_row.task_id)
    if req_iv is None:
        raw_req_iv = meta.get("request_intent_version")
        if isinstance(raw_req_iv, int) and not isinstance(raw_req_iv, bool) and raw_req_iv >= 0:
            req_iv = int(raw_req_iv)
    if res_iv is not None and req_iv is not None and res_iv < req_iv:
        return f"STALE INTENT v{res_iv} < current v{req_iv}"
    if bool(meta.get("stale_intent")):
        if res_iv is not None and req_iv is not None:
            return f"STALE INTENT v{res_iv} < current v{req_iv}"
        return "STALE INTENT"
    return None


def _standin_status_bits(label_row: WorkLedgerLabelRow) -> list[str]:
    """Build compact factual stand-in metadata tags for a delegated subtask label (11A.10)."""

    if label_row.label_kind != LABEL_KIND_SUBTASK:
        return []
    meta = label_row.metadata or {}
    bits: list[str] = []
    standin_state = str(meta.get("standin_state") or "").strip().lower()
    remote_team = str(meta.get("remote_team") or "").strip()
    remote_inst = str(meta.get("remote_installation") or "").strip()
    if standin_state == STANDIN_STATE_UNREACHABLE:
        since = str(meta.get("unreachable_since") or "").strip()
        if remote_team and remote_inst:
            bits.append(
                f"team {remote_team} in installation {remote_inst} is unreachable"
                + (f" since {since}" if since else "")
            )
        else:
            bits.append(f"unreachable since {since}" if since else "unreachable")
    elif standin_state == STANDIN_STATE_OFFLINE_AS_EXPECTED:
        until = str(meta.get("expected_offline_until") or "").strip()
        bits.append(f"offline as expected until {until}" if until else "offline as expected")
    elif standin_state == STANDIN_STATE_OVERDUE:
        bits.append("OVERDUE")
    elif standin_state == STANDIN_STATE_ABANDONED:
        bits.append("abandoned (past 7d)")
    elif standin_state and standin_state != label_row.state:
        bits.append(standin_state)

    last_prog = _sanitize_inline(meta.get("last_progress_status"), max_len=70)
    if last_prog:
        bits.append(f'progress="{last_prog}"')
    exp_finish = str(meta.get("expected_finish") or "").strip()
    if exp_finish:
        bits.append(f"expected={exp_finish}")
    raw_asm = meta.get("assumptions")
    if isinstance(raw_asm, list) and raw_asm:
        bits.append(f"assumptions={len(raw_asm)}")
    if meta.get("pending_steering_unreceived") or (
        meta.get("pending_steering_id") and meta.get("pending_steering_id") != meta.get("steering_seen")
    ):
        bits.append("steering not yet received")
    return bits


def _collect_pending_late_work_lines(
    subtask_labels: Sequence[WorkLedgerLabelRow],
    *,
    task_label_map: dict[str, str],
    current_task_id: Optional[str],
    limit: int = 6,
) -> list[str]:
    lines: list[str] = []
    for lbl in subtask_labels:
        raw_late = (lbl.metadata or {}).get("late_work")
        if not isinstance(raw_late, list):
            continue
        prefix = ""
        if current_task_id and lbl.task_id != current_task_id:
            t_lbl = task_label_map.get(lbl.task_id)
            if t_lbl:
                prefix = f"{t_lbl}."
        for entry in raw_late:
            if not isinstance(entry, dict):
                continue
            if str(entry.get("status") or "pending").strip().lower() != "pending":
                continue
            msg_id = str(entry.get("message_id") or "").strip()
            former = str(entry.get("former_holder") or "former holder").strip()
            kind = str(entry.get("kind") or "task.result").strip()
            adopt_hint = "adoptable" if entry.get("adoptable", True) else "report-only"
            preview = _sanitize_inline(entry.get("summary") or entry.get("answer_preview"), max_len=70)
            desc = f": {preview}" if preview else ""
            lines.append(
                f"- {prefix}{lbl.label} [{kind}, {adopt_hint}, former_holder={former}, late_message_id={msg_id}]{desc}"
            )
            if len(lines) >= limit:
                return lines
    return lines


def _format_holder_pending_report_lines(task: Optional[WorkLedgerTaskRow]) -> list[str]:
    """Render concise holder pending-report summary (assumptions/rework, held actions, checkpoint)."""

    if task is None:
        return []
    lines: list[str] = []
    if task.checkpoint_ref:
        cp_name = str(task.checkpoint_ref.get("name") or task.checkpoint_ref.get("sha256", "")[:12]).strip()
        if cp_name:
            lines.append(f"- Running checkpoint: {cp_name}")
    if task.assumptions:
        rework_count = sum(1 for a in task.assumptions if bool(a.get("_rework_required")))
        suffix = f" ({rework_count} marked for rework)" if rework_count else ""
        lines.append(f"- Recorded assumptions: {len(task.assumptions)}{suffix}")
        for asm in task.assumptions[:3]:
            text = _sanitize_inline(asm.get("text"), max_len=80)
            status_tag = " [rework]" if bool(asm.get("_rework_required")) else ""
            if text:
                lines.append(f"  - {asm.get('assumption_id', 'asm')}{status_tag}: {text}")
    if task.held_actions:
        held = [a for a in task.held_actions if str(a.get("state") or "") == "held"]
        unknown = [a for a in task.held_actions if str(a.get("state") or "") == "outcome_unknown"]
        if held:
            lines.append(f"- Held outward actions (awaiting custody confirmation): {len(held)}")
        if unknown:
            lines.append(f"- Uncertain outward actions (outcome_unknown, do not replay): {len(unknown)}")
    return lines


def _format_label_line(
    label_row: WorkLedgerLabelRow,
    *,
    task_label_map: dict[str, str],
    current_task_id: Optional[str],
    task_intent_map: Optional[dict[str, int]] = None,
) -> str:
    prefix = ""
    if current_task_id and label_row.task_id != current_task_id:
        t_lbl = task_label_map.get(label_row.task_id)
        if t_lbl:
            prefix = f"{t_lbl}."
    meta_bits: list[str] = [label_row.state]
    meta_bits.extend(_standin_status_bits(label_row))
    stale_tag = _stale_intent_tag(label_row, task_intent_map=task_intent_map)
    if stale_tag:
        meta_bits.append(stale_tag)
    holder = label_row.metadata.get("holder")
    if isinstance(holder, str) and holder.strip():
        meta_bits.append(f"holder={holder.strip()}")
    target = subtask_target_agent_type(label_row.metadata)
    if target:
        meta_bits.append(f"target={target}")
    if label_row.label_kind == LABEL_KIND_SUBTASK and label_row.state in {"resolved", "failed", "cancelled"}:
        from custom_agents.completion_checks_runtime import format_ledger_label_completion_checks

        checks_text = format_ledger_label_completion_checks(label_row)
        if checks_text:
            meta_bits.append(f"checks: {checks_text}")
    summary = _sanitize_inline(label_row.summary, max_len=100)
    desc = f": {summary}" if summary else ""
    return f"- {prefix}{label_row.label} [{', '.join(meta_bits)}]{desc}"


def _format_wait_line(
    wait: WorkLedgerWaitRow,
    *,
    now_dt: datetime,
    label: Optional[str] = None,
) -> str:
    parts = [f"{wait.wait_kind}"]
    if wait.deadline_at:
        dl = _parse_iso_utc(wait.deadline_at)
        overdue = " OVERDUE" if dl is not None and dl <= now_dt else ""
        parts.append(f"due {wait.deadline_at}{overdue}")
    summary = _sanitize_inline(wait.summary, max_len=110)
    desc = f": {summary}" if summary else ""
    label_prefix = f"{label} " if label else ""
    return f"- {label_prefix}[{', '.join(parts)}]{desc}"


def _format_event_line(ev: WorkLedgerEventRow, *, task_label_map: dict[str, str]) -> str:
    t_prefix = ""
    if ev.task_id and ev.task_id in task_label_map:
        t_prefix = f"({task_label_map[ev.task_id]}) "
    return f"- #{ev.event_seq} {t_prefix}{_sanitize_inline(ev.summary, max_len=120)}"


def _roster_availability_lines(
    team_view_reader: Any,
    *,
    requester_agent_id: Optional[str],
    team_lead_id: Optional[str],
) -> list[str]:
    if team_view_reader is None or not hasattr(team_view_reader, "roster_agent"):
        return []
    lines: list[str] = []
    seen_ids: set[str] = set()
    targets: list[tuple[str, Optional[str]]] = [
        ("Requester", requester_agent_id),
        ("Team lead", team_lead_id),
    ]
    for role_label, agent_id in targets:
        cleaned = str(agent_id or "").strip()
        if not cleaned or cleaned in seen_ids:
            continue
        seen_ids.add(cleaned)
        try:
            entry = team_view_reader.roster_agent(cleaned)
        except Exception as exc:
            _LOGGER.warning(
                "TeamViewReader.roster_agent failed while building Your Work digest. "
                "event=work_ledger_digest_roster_failed agent_id=%s error=%s",
                cleaned,
                exc,
            )
            continue
        if entry is None:
            continue
        avail = str(getattr(entry, "availability", "") or "").strip()
        if not avail:
            continue
        display = str(getattr(entry, "display_name", "") or cleaned).strip()
        note = ""
        if avail.lower() in _OFFLINE_AVAILABILITIES:
            note = " (offline — do not retry immediately; wait or escalate to team lead)"
        lines.append(f"- {role_label} ({display}): {avail}{note}")
    return lines


def _pending_outbox_count(outbox_repository: Any, owner_scope: Optional[str]) -> Optional[int]:
    if outbox_repository is None or not owner_scope or not hasattr(outbox_repository, "count_pending"):
        return None
    try:
        count = int(outbox_repository.count_pending(owner_scope))
        return count if count > 0 else 0
    except Exception as exc:
        _LOGGER.warning(
            "Outbox count_pending failed while building Your Work digest. "
            "event=work_ledger_digest_outbox_count_failed owner_scope=%s error=%s",
            owner_scope,
            exc,
        )
        return None


def _truncate_digest(text: str, max_chars: int = MAX_DIGEST_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    suffix = "\n…(truncated; call inspect_work_ledger for full details)"
    budget = max(80, max_chars - len(suffix))
    cut = text[:budget].rsplit("\n", 1)[0].rstrip()
    if not cut:
        cut = text[:budget].rstrip()
    return cut + suffix


def build_work_ledger_digest(
    ledger: WorkLedger,
    *,
    scope: LedgerVisibilityScope,
    execution_task_id: Optional[str] = None,
    team_view_reader: Optional[Any] = None,
    outbox_repository: Optional[Any] = None,
    outbox_owner_scope: Optional[str] = None,
    requester_agent_id: Optional[str] = None,
    team_lead_id: Optional[str] = None,
    now: Optional[datetime] = None,
    max_chars: int = MAX_DIGEST_CHARS,
) -> WorkLedgerDigestResult:
    """Build the compact bounded ``Your Work:`` digest and retry-safe cursor commit callback."""

    now_dt = _utc_now(now)
    open_tasks = ledger.list_tasks(scope=scope, open_only=True)
    current_task: Optional[WorkLedgerTaskRow] = None
    raw_effective_tid = execution_task_id or scope.current_task_id
    effective_tid = ledger.resolve_owner_task_id(raw_effective_tid) if raw_effective_tid else None
    if effective_tid:
        candidate = ledger.get_task(effective_tid)
        if candidate is not None and is_task_visible(candidate, scope):
            current_task = candidate

    visible_task_ids = {t.task_id for t in open_tasks}
    if current_task is not None:
        visible_task_ids.add(current_task.task_id)
    task_label_map: dict[str, str] = {t.task_id: t.label for t in open_tasks}
    task_intent_map: dict[str, int] = {t.task_id: int(t.intent_version or 0) for t in open_tasks}
    if current_task is not None:
        task_label_map[current_task.task_id] = current_task.label
        task_intent_map[current_task.task_id] = int(current_task.intent_version or 0)

    after_seq = current_task.digest_cursor_seq if current_task is not None else 0
    # C30: Query visible events directly in SQL (newest-first, reversed to chronological) so
    # another person's events can never starve this task and "showing latest N of M" is exact.
    events_page = ledger.query_events_since(
        after_seq=after_seq,
        scope=scope,
        limit=MAX_RECENT_EVENTS,
        newest_first=True,
    )
    scoped_events = list(events_page.events)
    total_unseen_events = events_page.total_count
    max_event_seq = max(after_seq, events_page.max_event_seq)

    open_labels = [
        lbl
        for lbl in ledger.list_labels(open_only=True)
        if lbl.task_id in visible_task_ids
    ][:MAX_OPEN_LABELS]
    stale_resolved_subtasks: list[WorkLedgerLabelRow] = []
    visible_all_subtasks: list[WorkLedgerLabelRow] = []
    if visible_task_ids:
        all_subtask_labels = ledger.list_labels(label_kind=LABEL_KIND_SUBTASK, open_only=False)
        for lbl in all_subtask_labels:
            if lbl.task_id not in visible_task_ids:
                continue
            visible_all_subtasks.append(lbl)
            if lbl.state == "open":
                continue
            if _stale_intent_tag(lbl, task_intent_map=task_intent_map) is not None:
                stale_resolved_subtasks.append(lbl)
        stale_resolved_subtasks = stale_resolved_subtasks[:4]
    late_work_lines = _collect_pending_late_work_lines(
        visible_all_subtasks,
        task_label_map=task_label_map,
        current_task_id=current_task.task_id if current_task else effective_tid,
    )
    pending_report_lines = _format_holder_pending_report_lines(current_task)
    open_waits = [
        w
        for w in ledger.list_waits(open_only=True)
        if w.task_id in visible_task_ids
    ][:MAX_OPEN_WAITS]
    availability_lines = _roster_availability_lines(
        team_view_reader,
        requester_agent_id=requester_agent_id,
        team_lead_id=team_lead_id,
    )
    pending_outbox = _pending_outbox_count(outbox_repository, outbox_owner_scope)

    if (
        current_task is None
        and not open_tasks
        and not open_labels
        and not stale_resolved_subtasks
        and not late_work_lines
        and not pending_report_lines
        and not open_waits
        and not scoped_events
        and not availability_lines
        and not pending_outbox
    ):
        return WorkLedgerDigestResult(text="", commit=None, max_event_seq=after_seq, task_id=effective_tid)

    lines: list[str] = ["Your Work:"]

    if current_task is not None:
        lines.append(_format_task_line(current_task, is_current=True, now_dt=now_dt))

    other_tasks = [
        t for t in open_tasks if current_task is None or t.task_id != current_task.task_id
    ]
    if other_tasks:
        shown_other = other_tasks[:MAX_OPEN_TASKS]
        extra_other = len(other_tasks) - len(shown_other)
        lines.append("Other open tasks in scope:")
        for t in shown_other:
            lines.append(_format_task_line(t, is_current=False, now_dt=now_dt))
        if extra_other > 0:
            lines.append(f"- (+{extra_other} more open tasks; use inspect_work_ledger)")

    if open_labels:
        order = {
            LABEL_KIND_SUBTASK: 0,
            LABEL_KIND_QUESTION: 1,
            LABEL_KIND_ATTACHMENT: 2,
            LABEL_KIND_REPORT: 3,
        }
        sorted_labels = sorted(
            open_labels,
            key=lambda row: (order.get(row.label_kind, 9), row.label_number),
        )
        lines.append("Open items (short labels):")
        for lbl in sorted_labels:
            lines.append(
                _format_label_line(
                    lbl,
                    task_label_map=task_label_map,
                    current_task_id=current_task.task_id if current_task else effective_tid,
                    task_intent_map=task_intent_map,
                )
            )

    if stale_resolved_subtasks:
        lines.append("Stale-intent subtask results (verify or re-run against current intent):")
        for lbl in stale_resolved_subtasks:
            lines.append(
                _format_label_line(
                    lbl,
                    task_label_map=task_label_map,
                    current_task_id=current_task.task_id if current_task else effective_tid,
                    task_intent_map=task_intent_map,
                )
            )

    if late_work_lines:
        lines.append("Late work awaiting decision (decide_late_work in fn:custody):")
        lines.extend(late_work_lines)

    if pending_report_lines:
        lines.append("Pending report:")
        lines.extend(pending_report_lines)

    waiting_on = [w for w in open_waits if w.wait_kind != "owed_question"]
    owed_answers = [w for w in open_waits if w.wait_kind == "owed_question"]
    question_label_by_record: dict[str, str] = {
        lbl.record_id: (
            f"{task_label_map[lbl.task_id]}.{lbl.label}"
            if lbl.task_id in task_label_map
            and current_task is not None
            and lbl.task_id != current_task.task_id
            else lbl.label
        )
        for lbl in open_labels
        if lbl.label_kind == LABEL_KIND_QUESTION
    }
    if waiting_on:
        lines.append("Waiting on:")
        for w in waiting_on:
            lines.append(
                _format_wait_line(
                    w,
                    now_dt=now_dt,
                    label=question_label_by_record.get(w.target_id or "") if w.wait_kind == "question" else None,
                )
            )
    if owed_answers:
        lines.append("Answers you owe:")
        for w in owed_answers:
            lines.append(
                _format_wait_line(
                    w,
                    now_dt=now_dt,
                    label=question_label_by_record.get(w.target_id or ""),
                )
            )

    if availability_lines:
        lines.append("Availability:")
        lines.extend(availability_lines)

    if pending_outbox:
        lines.append(f"Pending outbound messages in outbox: {pending_outbox}")

    if scoped_events:
        recent_slice: Sequence[WorkLedgerEventRow] = scoped_events
        header = "Changes since last turn:"
        if total_unseen_events > len(recent_slice):
            header = f"Changes since last turn (showing latest {len(recent_slice)} of {total_unseen_events}):"
        lines.append(header)
        for ev in recent_slice:
            lines.append(_format_event_line(ev, task_label_map=task_label_map))

    lines.append(
        "Refer to work items by short labels (T/S/Q/A/R) with inspect_work_ledger, "
        "control_task_queue (T), cancel_delegated_task (S), inspect_user_attachment / "
        "load_local_media_for_model_context / delegation attachment_ids (A), and question "
        "answers (Q); never use raw NATS subjects or chat IDs."
    )

    rendered = _truncate_digest("\n".join(lines), max_chars=max_chars)

    commit_fn: Optional[Callable[[], None]] = None
    if current_task is not None and max_event_seq > current_task.digest_cursor_seq:
        target_tid = current_task.task_id
        target_seq = max_event_seq

        def _commit_cursor() -> None:
            ledger.advance_digest_cursor(task_id=target_tid, cursor_seq=target_seq)

        commit_fn = _commit_cursor

    return WorkLedgerDigestResult(
        text=rendered,
        commit=commit_fn,
        max_event_seq=max_event_seq,
        task_id=current_task.task_id if current_task is not None else effective_tid,
    )


def _resolve_scope_for_agent_request(
    agent: Any,
    request: Any,
    *,
    ledger: Optional[WorkLedger] = None,
) -> Optional[LedgerVisibilityScope]:
    """Derive a fail-closed ``LedgerVisibilityScope`` from verified turn identity (F4, F9)."""

    from ua_kernel.ports.identity import IdentityRejected
    from custom_agents.access_runtime import verified_meta_person_id

    try:
        person_id = verified_meta_person_id(agent, getattr(request, "identity_meta", None))
    except IdentityRejected as exc:
        _LOGGER.warning(
            "Verified person identity rejected while building Your Work digest scope; failing closed. "
            "event=work_ledger_digest_identity_rejected agent_id=%s error=%s",
            getattr(agent, "id", None),
            exc,
        )
        person_id = None
    execution_task_id = getattr(request, "execution_task_id", None)
    cleaned_tid = (
        str(execution_task_id).strip()
        if isinstance(execution_task_id, str) and execution_task_id.strip()
        else None
    )
    if not person_id and not cleaned_tid:
        return None

    if cleaned_tid and ledger is not None:
        owner_tid = ledger.resolve_owner_task_id(cleaned_tid)
        if owner_tid:
            cleaned_tid = owner_tid

    root_tid = cleaned_tid
    tm = getattr(agent, "task_manager", None)
    if cleaned_tid and tm is not None:
        ops_coord = getattr(tm, "runtime_operations_coordinator", None)
        if ops_coord is None:
            _LOGGER.warning(
                "TaskManager is missing runtime_operations_coordinator while resolving Your Work digest scope; using task_id. "
                "event=work_ledger_digest_missing_runtime_operations_coordinator task_id=%s",
                cleaned_tid,
            )
        else:
            try:
                resolved = ops_coord.resolve_root_task_id(cleaned_tid)
                if isinstance(resolved, str) and resolved.strip():
                    root_tid = resolved.strip()
            except Exception as exc:
                _LOGGER.warning(
                    "Falling back to task_id as root_task_id while resolving Your Work digest scope. "
                    "event=work_ledger_root_task_resolve_failed task_id=%s error=%s",
                    cleaned_tid,
                    exc,
                )
    if cleaned_tid and ledger is not None:
        owner_row = ledger.get_task(cleaned_tid)
        if owner_row is not None and owner_row.root_task_id:
            root_tid = owner_row.root_task_id
    return LedgerVisibilityScope(
        verified_person_ref=person_id,
        is_team_lead=bool(getattr(agent, "is_team_lead", False)),
        current_task_id=cleaned_tid,
        current_root_task_id=root_tid,
    )


def build_work_ledger_digest_for_agent(agent: Any, request: Any) -> WorkLedgerDigestResult:
    """Adapter for ``ContextEngineAdapters.build_work_ledger_digest`` (F4, F9)."""

    from custom_agents.label_intent import work_ledger_for_agent

    ledger = work_ledger_for_agent(agent)
    if ledger is None:
        return WorkLedgerDigestResult(text="", commit=None)

    scope = _resolve_scope_for_agent_request(agent, request, ledger=ledger)
    if scope is None:
        return WorkLedgerDigestResult(text="", commit=None)

    agent_id = ledger.owner_agent_id
    execution_task_id = getattr(request, "execution_task_id", None)
    raw_tid = (
        str(execution_task_id).strip()
        if isinstance(execution_task_id, str) and execution_task_id.strip()
        else None
    )
    cleaned_tid = ledger.resolve_owner_task_id(raw_tid) if raw_tid else None

    bridge = agent.protocol1.work_bridge
    team_view_reader: Any = None
    outbox_repo: Any = None
    outbox_scope: Optional[str] = None
    team_lead_id: Optional[str] = None
    sources_fn = getattr(bridge, "digest_sources", None)
    if callable(sources_fn):
        try:
            sources = sources_fn()
            if isinstance(sources, dict):
                team_view_reader = sources.get("team_view_reader")
                outbox_repo = sources.get("outbox_repository")
                outbox_scope = sources.get("outbox_owner_scope")
                team_lead_id = sources.get("team_lead_id")
        except Exception as exc:
            _LOGGER.warning(
                "Bridge digest_sources() failed while building Your Work digest. "
                "event=work_ledger_digest_sources_failed agent_id=%s error=%s",
                agent_id,
                exc,
            )

    header = getattr(request, "incoming_header", None)
    requester_agent_id: Optional[str] = None
    if header is not None and getattr(header, "verified_issuer_kind", None) == "agent":
        raw_from = getattr(header, "from_agent_id", None)
        if isinstance(raw_from, str) and raw_from.strip() and raw_from.strip() != agent_id:
            requester_agent_id = raw_from.strip()
    # F9 + C41: On resumed worker turns (including after a process restart where transient
    # MessageHeader.verified_issuer_kind is cleared), prefer the durable requester identity
    # recorded in WorkLedgerTaskRow at verified admission, falling back to an in-memory
    # verified stored header only if the task row predates persistence.
    if requester_agent_id is None:
        for candidate_tid in (cleaned_tid, raw_tid):
            if not candidate_tid:
                continue
            task_row = ledger.get_task(candidate_tid)
            if (
                task_row is not None
                and task_row.requester_target == "agent"
                and isinstance(task_row.requester_id, str)
                and task_row.requester_id.strip()
                and task_row.requester_id.strip() != agent_id
            ):
                requester_agent_id = task_row.requester_id.strip()
                break
    if requester_agent_id is None and raw_tid:
        tm = getattr(agent, "task_manager", None)
        get_info = getattr(tm, "get_task_info", None)
        if callable(get_info):
            try:
                info = get_info(raw_tid)
                stored_hdr = getattr(info, "header", None) if info is not None else None
                if stored_hdr is not None and getattr(stored_hdr, "verified_issuer_kind", None) == "agent":
                    raw_from = getattr(stored_hdr, "from_agent_id", None)
                    if isinstance(raw_from, str) and raw_from.strip() and raw_from.strip() != agent_id:
                        requester_agent_id = raw_from.strip()
            except Exception as exc:
                _LOGGER.warning(
                    "Falling back without stored requester header while building Your Work digest. "
                    "event=work_ledger_digest_task_info_failed task_id=%s error=%s",
                    raw_tid,
                    exc,
                )

    return build_work_ledger_digest(
        ledger,
        scope=scope,
        execution_task_id=cleaned_tid,
        team_view_reader=team_view_reader,
        outbox_repository=outbox_repo,
        outbox_owner_scope=outbox_scope,
        requester_agent_id=requester_agent_id,
        team_lead_id=team_lead_id,
    )


__all__ = [
    "MAX_DIGEST_CHARS",
    "WorkLedgerDigestResult",
    "build_work_ledger_digest",
    "build_work_ledger_digest_for_agent",
]
