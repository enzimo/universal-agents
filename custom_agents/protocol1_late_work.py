"""Requester late-work handling, >7-day abandonment set-aside, and TeamLead ``fn:custody`` controls (A3, C05, C08, C34, C36).

Isolates Step 6 late-work arrival logic and ``custody.decide`` lead callers from
``custom_agents/protocol1_work.py``:

- ``handle_requester_late_work_arrival``: distinguishes genuine former holders from
  unrelated non-holders (A5), ignores benign ``cancelled`` acks from displaced former
  holders (C34), records late ``task.result`` (``adoptable=True``) and former-holder
  ``task.report`` (``adoptable=False``, C05) on the requester's subtask stand-in without
  auto-adopting, and delegates the 7-day abandonment boundary to ``evaluate_standin_state``
  so the arrival handler and digest share one rule (C36).
- ``deliver_adopted_late_result_to_requester``: delivers an adopted former holder's FULL
  durable ``LateWorkRecord.body`` (answer, ``text_file`` blob, artifacts, assumptions)
  through the same requester completion pipeline as a current-holder result — registry
  ledger effect, stand-in resolution, ``close_open_relays_for_subtask``,
  ``deliver_coordination_waits_for_subtask``, ``delegated_repo.mark_closed``, local
  ``TaskManager`` terminalization, and idempotent ``deferred_inbox.admit_with_replay``
  carrying ``parent_task_id`` so the parent resumes with the full answer exactly once (C34).
- ``reassign_subtask_custody_control``: TeamLead ``svc.team`` caller for
  ``custody.decide(type="reassign", ...)`` supporting short ``S<n>`` labels and
  optional ``from_checkpoint`` blob references.
- ``decide_late_work_control``: TeamLead controller for adopting (via
  ``custody.decide(type="adopt_late_work")`` + full local delivery), merging, or
  dropping late work on a subtask stand-in, enforcing C05 guards.
"""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Literal, Mapping, Optional

from custom_agents.agent_requests import ask_team
from custom_agents.label_intent import (
    LABEL_KIND_TASK,
    is_forbidden_raw_transport_id,
    resolve_target_reference,
)
from custom_agents.lead_request_controls import (
    _active_bound_root_task_id,
    _require_lead_agent,
    _require_matches_active_turn_root,
    _resolve_root_task_authority,
)
from custom_agents.protocol1_delegation import decode_task_result_body_to_envelope
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    STANDIN_STATE_ABANDONED,
    STANDIN_STATE_RESOLVED,
    WorkLedger,
    derive_standin_state,
    work_ledger_for_agent,
)
from custom_agents.work_ledger_effects import build_ledger_effect_changes
from custom_messages.contracts.task_v1 import Task
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame
from default_values import AGENT_DEFAULTS
from id_generation import new_id
from storage.delegated_task_repository import (
    DELEGATED_CANCELLED,
    DELEGATED_FAILED,
    DELEGATED_FINISHED,
    DelegatedTaskStatus,
)
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import TeamCustodyRepository
from storage.work_ledger_sql import (
    WorkLedgerChanges,
    WorkLedgerEventAppend,
    WorkLedgerLabelRow,
    WorkLedgerLabelStateUpdate,
)

_LOGGER = logging.getLogger(__name__)

CUSTODY_DECIDE_KIND = "custody.decide"
ABANDONMENT_THRESHOLD_DAYS = 7
VALID_LATE_WORK_ACTIONS = frozenset({"adopt", "merge", "drop"})
ADOPTED_LATE_WORK_REPLAY_RETENTION_DAYS = 14

_OUTCOME_TO_DELEGATED_STATUS: Mapping[str, DelegatedTaskStatus] = {
    "completed": DELEGATED_FINISHED,
    "partial": DELEGATED_FINISHED,
    "failed": DELEGATED_FAILED,
    "cancelled": DELEGATED_CANCELLED,
    "rejected": DELEGATED_FAILED,
}


@dataclass(frozen=True)
class LateWorkArrivalDecision:
    """Outcome of classifying a non-holder ``task.result`` or ``task.report`` arrival at the requester."""

    action: Literal[
        "recorded_late_work",
        "abandoned_set_aside",
        "ignored_cancelled_displaced",
        "refuse_not_holder",
    ]
    message_id: str
    subtask_id: str
    parent_task_id: Optional[str]
    reason: str


@dataclass(frozen=True)
class AdoptedLateWorkDeliveryResult:
    """Result of delivering an adopted former-holder ``task.result`` into the requester runtime (C34)."""

    delivered: bool
    replay_status: ReplayStatus
    subtask_id: str
    parent_task_id: str
    late_message_id: str
    answer_length: int = 0
    reason: str = ""


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


def adopted_late_work_event_id(subtask_id: str, late_message_id: str) -> str:
    """Deterministic WorkLedger event ID recording idempotent local delivery of an adopted late result."""

    return f"adopted_late_work_delivered:{subtask_id}:{late_message_id}"


def build_adopted_late_work_replay_admission(
    *,
    agent_id: str,
    subtask_id: str,
    late_message_id: str,
    body: Mapping[str, Any],
    now: datetime,
    installation: str = "local",
) -> ReplayAdmission:
    """Build deterministic ``ReplayAdmission`` for idempotent ``deferred_inbox.admit_with_replay`` (C34)."""

    now_utc = _utc(now)
    canonical = json.dumps(dict(body), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return ReplayAdmission(
        receiver_scope=f"adopted_late_work~{agent_id}",
        installation=installation or "local",
        runtime="adopted_late_work",
        membership_epoch=1,
        message_id=f"adopted:{subtask_id}:{late_message_id}",
        kind="task.result",
        frame_digest=digest,
        idempotency_key=f"adopted_late_work:{subtask_id}:{late_message_id}",
        admitted_at_utc=now_utc,
        keep_until_utc=now_utc + timedelta(days=ADOPTED_LATE_WORK_REPLAY_RETENTION_DAYS),
    )


def _extract_result_preview(body: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """Extract ``(outcome_state, answer_preview)`` from a ``task.result`` wire body."""

    outcome = body.get("outcome")
    if not isinstance(outcome, Mapping):
        return None, None
    state = str(outcome.get("state") or "").strip() or None
    preview: Optional[str] = None
    answer = outcome.get("answer")
    if isinstance(answer, Mapping):
        text = answer.get("text")
        if isinstance(text, str) and text.strip():
            preview = text.strip()[:500]
    if preview is None:
        failure = outcome.get("failure")
        if isinstance(failure, Mapping):
            msg = failure.get("message")
            if isinstance(msg, str) and msg.strip():
                preview = msg.strip()[:500]
    return state, preview


def _extract_report_summary(body: Mapping[str, Any]) -> Optional[str]:
    summary = body.get("summary")
    if isinstance(summary, str) and summary.strip():
        return summary.strip()[:300]
    kind_obj = body.get("kind")
    if isinstance(kind_obj, Mapping):
        text = kind_obj.get("text") or kind_obj.get("message")
        if isinstance(text, str) and text.strip():
            return text.strip()[:300]
    return None


def _find_subtask_standin(
    work_ledger: Optional[WorkLedger],
    *,
    subtask_id: str,
    parent_task_id: Optional[str] = None,
) -> Optional[WorkLedgerLabelRow]:
    if work_ledger is None or not subtask_id:
        return None
    if parent_task_id:
        row = work_ledger.get_label_by_record_id(
            label_kind=LABEL_KIND_SUBTASK,
            record_id=subtask_id,
            task_id=parent_task_id,
        )
        if row is not None:
            return row
    return work_ledger.get_label_by_record_id(
        label_kind=LABEL_KIND_SUBTASK,
        record_id=subtask_id,
    )


def _standin_is_abandoned(
    standin: Optional[WorkLedgerLabelRow],
    *,
    now: datetime,
    unreachable_overdue_seconds: Optional[int] = None,
) -> bool:
    """Single source of truth for 7-day abandonment: delegates to ``derive_standin_state`` (C36)."""

    if standin is None:
        return False
    evaluation = derive_standin_state(
        label_state=standin.state,
        metadata=standin.metadata or {},
        created_at=standin.created_at,
        now=now,
        holder_reachable=None,
        unreachable_overdue_seconds=(
            int(unreachable_overdue_seconds)
            if unreachable_overdue_seconds is not None and unreachable_overdue_seconds > 0
            else AGENT_DEFAULTS.unreachable_overdue_seconds.value
        ),
    )
    return evaluation.state == STANDIN_STATE_ABANDONED


def handle_requester_late_work_arrival(
    *,
    work_ledger: Optional[WorkLedger],
    team_custody_repo: Optional[TeamCustodyRepository],
    team_id: str,
    task_id: str,
    sender_agent_id: str,
    kind: Literal["task.result", "task.report"],
    verified: VerifiedFrame,
    custody_token: Optional[int] = None,
    receiver_agent_id: Optional[str] = None,
    receiver_is_lead: bool = False,
    parent_task_id: Optional[str] = None,
    root_task_id: Optional[str] = None,
    person_ref: Optional[str] = None,
    now: Optional[datetime] = None,
    unreachable_overdue_seconds: Optional[int] = None,
    logger: logging.Logger = _LOGGER,
) -> LateWorkArrivalDecision:
    """Classify and record a non-holder ``task.result`` or ``task.report`` at the requester (A3, A5, C05, C34, C36).

    Returns ``action="refuse_not_holder"`` whenever ``sender_agent_id`` is NOT a
    confirmed former holder, preserving strict ``DeliveryRefused("not_holder")`` for
    unrelated non-holders (A5). Benign ``cancelled`` results from a displaced former
    holder return ``action="ignored_cancelled_displaced"`` without creating a late item (C34).
    """

    moment = _utc(now or datetime.now(timezone.utc))
    cleaned_sender = str(sender_agent_id or "").strip()
    # Primary frames delivered to the requester carry the primary message_id directly;
    # only copy frames (audience.target == "team") reference it via causation_id (C05).
    raw_target = getattr(getattr(verified.frame, "audience", None), "target", None)
    raw_causation = getattr(verified.frame, "causation_id", None)
    if (
        raw_target == "team"
        and isinstance(raw_causation, str)
        and raw_causation.strip()
    ):
        primary_message_id = raw_causation.strip()
    else:
        primary_message_id = str(verified.frame.message_id)

    if not cleaned_sender or not task_id:
        return LateWorkArrivalDecision(
            action="refuse_not_holder",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=parent_task_id,
            reason="missing_sender_or_task_id",
        )

    custody_row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if (
        custody_row is not None
        and receiver_agent_id is not None
        and not receiver_is_lead
        and (custody_row.requester_target != "agent" or custody_row.requester_id != receiver_agent_id)
    ):
        return LateWorkArrivalDecision(
            action="refuse_not_holder",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=parent_task_id,
            reason="wrong_recipient",
        )
    resolved_parent = parent_task_id or (custody_row.parent_task_id if custody_row is not None else None)
    resolved_root = root_task_id or (custody_row.root_task_id if custody_row is not None else resolved_parent)
    resolved_person = person_ref or (custody_row.person_ref if custody_row is not None else None)

    standin = _find_subtask_standin(work_ledger, subtask_id=task_id, parent_task_id=resolved_parent)
    if resolved_parent is None and standin is not None:
        resolved_parent = standin.task_id

    # 1. Verify genuine former-holder status before accepting any late work (A5).
    is_former = False
    lost_reason: Optional[str] = None
    if team_custody_repo is not None:
        token_filter = custody_token if kind == "task.result" else None
        if hasattr(team_custody_repo, "former_holder_lost_reason"):
            lost_reason = team_custody_repo.former_holder_lost_reason(
                team_id,
                task_id,
                cleaned_sender,
                outcome_custody_token=token_filter,
            )
            is_former = lost_reason is not None
        else:
            is_former = team_custody_repo.is_former_holder(
                team_id,
                task_id,
                cleaned_sender,
                outcome_custody_token=token_filter,
            )
        if (
            not is_former
            and custody_row is not None
            and custody_row.prior_holder_agent_id == cleaned_sender
            and (
                kind == "task.report"
                or (
                    custody_token is not None
                    and int(custody_token) >= 1
                    and int(custody_token) < int(custody_row.custody_token)
                )
            )
        ):
            is_former = True
    if not is_former and standin is not None:
        raw_former = (standin.metadata or {}).get("former_holders")
        if isinstance(raw_former, list) and cleaned_sender in raw_former:
            if custody_row is None or custody_row.holder_agent_id != cleaned_sender:
                is_former = True

    if not is_former:
        return LateWorkArrivalDecision(
            action="refuse_not_holder",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=resolved_parent,
            reason="sender_is_not_former_holder",
        )

    body = verified.raw.get("body")
    body_map: Mapping[str, Any] = body if isinstance(body, Mapping) else {}
    outcome_state: Optional[str] = None
    answer_preview: Optional[str] = None
    summary: Optional[str] = None
    if kind == "task.result":
        outcome_state, answer_preview = _extract_result_preview(body_map)
        # C34: A cancelled task.result from a holder displaced by adoption or stop (or after
        # the task/stand-in is already resolved/terminal) is a closed stop ack, never new late work.
        standin_resolved = bool(
            standin is not None
            and (
                standin.state == STANDIN_STATE_RESOLVED
                or (standin.metadata or {}).get("standin_state") == STANDIN_STATE_RESOLVED
            )
        )
        if outcome_state == "cancelled" and (
            lost_reason in {"adopted_elsewhere", "cancelled"}
            or (custody_row is not None and custody_row.is_terminal)
            or standin_resolved
        ):
            logger.info(
                "Ignored cancelled task.result from displaced former holder on closed/adopted subtask. "
                "event=requester_displaced_holder_cancelled_ignored team_id=%s task_id=%s "
                "former_holder=%s lost_reason=%s message_id=%s",
                team_id,
                task_id,
                cleaned_sender,
                lost_reason or "-",
                primary_message_id,
            )
            return LateWorkArrivalDecision(
                action="ignored_cancelled_displaced",
                message_id=primary_message_id,
                subtask_id=task_id,
                parent_task_id=resolved_parent,
                reason="displaced_holder_cancelled",
            )
        summary = (
            f"Late {outcome_state or 'result'} from former holder {cleaned_sender}"
            + (f": {answer_preview[:160]}" if answer_preview else "")
        )
    else:
        summary = _extract_report_summary(body_map) or f"Late task.report from former holder {cleaned_sender}"

    # 2. Check >7-day abandonment boundary via shared evaluate_standin_state rule (C36).
    if _standin_is_abandoned(
        standin,
        now=moment,
        unreachable_overdue_seconds=unreachable_overdue_seconds,
    ):
        if work_ledger is not None:
            now_iso = format_timestamp(moment)
            set_aside_item: dict[str, Any] = {
                "message_id": primary_message_id,
                "former_holder": cleaned_sender,
                "kind": kind,
                "status": "set_aside",
                "adoptable": False,
                "received_at": now_iso,
                "summary": f"Set aside after 7-day abandonment: {summary}"[:300],
            }
            if outcome_state:
                set_aside_item["outcome_state"] = outcome_state
            if answer_preview:
                set_aside_item["answer_preview"] = answer_preview
            work_ledger.apply_changes(
                WorkLedgerChanges(
                    label_updates=(
                        WorkLedgerLabelStateUpdate(
                            task_id=resolved_parent,
                            label_kind=LABEL_KIND_SUBTASK,
                            record_id=task_id,
                            state=STANDIN_STATE_ABANDONED,
                            metadata_patch={
                                "standin_state": STANDIN_STATE_ABANDONED,
                                "abandoned_at": (standin.metadata or {}).get("abandoned_at")
                                if standin is not None
                                else now_iso,
                            },
                            list_merge_patches={
                                "late_work": ("message_id", (set_aside_item,)),
                                "former_holders": (None, (cleaned_sender,)),
                            },
                            list_merge_only_when_pending=frozenset({"late_work"}),
                            now=now_iso,
                        ),
                    ),
                    events=(
                        WorkLedgerEventAppend(
                            event_id=f"late_work_abandoned:{task_id}:{primary_message_id}",
                            task_id=resolved_parent,
                            root_task_id=resolved_root or resolved_parent,
                            person_ref=resolved_person,
                            kind="ledger.fact",
                            effect="fact_recorded",
                            summary=(
                                f"Late {kind} from former holder {cleaned_sender} arrived after "
                                f"7-day abandonment on {task_id}; set aside without adopting."
                            ),
                            details={
                                "fact_type": "late_work_abandoned",
                                "child_task_id": task_id,
                                "former_holder": cleaned_sender,
                                "message_id": primary_message_id,
                                "kind": kind,
                            },
                            now=now_iso,
                        ),
                    ),
                ),
                durable=True,
            )
        logger.info(
            "Set aside late arrival from former holder after 7-day abandonment. "
            "event=requester_late_work_abandoned_set_aside team_id=%s task_id=%s "
            "former_holder=%s kind=%s message_id=%s",
            team_id,
            task_id,
            cleaned_sender,
            kind,
            primary_message_id,
        )
        return LateWorkArrivalDecision(
            action="abandoned_set_aside",
            message_id=primary_message_id,
            subtask_id=task_id,
            parent_task_id=resolved_parent,
            reason="abandoned_after_7_days",
        )

    # 3. Record late work on the requester stand-in without auto-adopting.
    # C05: former-holder task.report lives only on the stand-in with adoptable=False.
    adoptable = kind == "task.result"
    if work_ledger is not None:
        work_ledger.record_standin_late_work(
            parent_task_id=resolved_parent,
            subtask_id=task_id,
            message_id=primary_message_id,
            former_holder=cleaned_sender,
            kind=kind,
            summary=summary,
            outcome_state=outcome_state,
            answer_preview=answer_preview,
            adoptable=adoptable,
            person_ref=resolved_person,
            root_task_id=resolved_root,
            now=moment,
            durable=True,
        )
    logger.info(
        "Recorded late %s from former holder on subtask stand-in without auto-adopting. "
        "event=requester_late_work_recorded team_id=%s task_id=%s former_holder=%s "
        "message_id=%s adoptable=%s",
        kind,
        team_id,
        task_id,
        cleaned_sender,
        primary_message_id,
        adoptable,
    )
    return LateWorkArrivalDecision(
        action="recorded_late_work",
        message_id=primary_message_id,
        subtask_id=task_id,
        parent_task_id=resolved_parent,
        reason="former_holder_recorded",
    )


# -- Full requester delivery after adoption (C34) --------------------------------


def _resolve_agent_bridge(agent: Any) -> Any:
    for attr in ("_protocol1_work_bridge", "protocol1_work_bridge", "_work_bridge"):
        val = getattr(agent, attr, None)
        if val is not None:
            return val
    return None


def _resolve_team_custody_repo(agent: Any, bridge: Any) -> Optional[TeamCustodyRepository]:
    for obj, attr in (
        (bridge, "team_custody_repo"),
        (bridge, "_team_custody_repo"),
        (agent, "_team_custody_repo"),
        (agent, "team_custody_repo"),
        (getattr(agent, "_agent_host", None), "team_custody_repo"),
    ):
        if obj is not None:
            repo = getattr(obj, attr, None)
            if repo is not None:
                return repo  # type: ignore[no-any-return]
    return None


def _resolve_delegated_repo(agent: Any, bridge: Any) -> Any:
    for obj, attr in (
        (bridge, "delegated_repo"),
        (bridge, "_delegated_repo"),
        (agent, "_delegated_task_repo"),
        (agent, "delegated_task_repo"),
        (getattr(agent, "task_manager", None), "delegated_task_repo"),
    ):
        if obj is not None:
            repo = getattr(obj, attr, None)
            if repo is not None:
                return repo
    return None


async def _run_maybe_async(fn: Any, *args: Any, **kwargs: Any) -> Any:
    res = fn(*args, **kwargs)
    if inspect.isawaitable(res):
        return await res
    return res


async def deliver_adopted_late_result_to_requester(
    agent: Any,
    *,
    team_id: str,
    parent_task_id: str,
    subtask_id: str,
    late_message_id: str,
    adopted_custody_token: Optional[int] = None,
    former_holder: Optional[str] = None,
    late_work_body: Optional[Mapping[str, Any]] = None,
    note: Optional[str] = None,
    now: Optional[datetime] = None,
    logger: logging.Logger = _LOGGER,
) -> AdoptedLateWorkDeliveryResult:
    """Deliver an adopted former holder's FULL ``task.result`` into the requester runtime idempotently (C34).

    Runs the same requester completion pipeline as a current-holder ``task.result``:
    1. Loads the full durable ``LateWorkRecord.body`` (decoding ``text_file`` from ``UA1_BLOBS`` if needed);
    2. Applies the registry ``task.result`` ``WorkLedger`` effect + resolves the stand-in;
    3. Closes open worker-mediation relays and delivers linked coordination waits;
    4. Marks ``delegated_repo`` closed and updates any open local ``TaskManager`` subtask state;
    5. Atomically admits the full ``MessageEnvelope(Task(RESPONSE, parent_task_id=...))`` to
       ``agent.deferred_inbox.admit_with_replay`` under a deterministic replay key so retries,
       restarts, or a concurrent ``team_services`` ``task.result`` delivery never admit twice.
    """

    moment = _utc(now or datetime.now(timezone.utc))
    now_iso = format_timestamp(moment)
    agent_id = str(getattr(agent, "id", None) or getattr(agent, "agent_id", None) or "").strip() or "lead"
    bridge = _resolve_agent_bridge(agent)
    custody_repo = _resolve_team_custody_repo(agent, bridge)
    delegated_repo = _resolve_delegated_repo(agent, bridge)
    ledger = work_ledger_for_agent(agent)

    # 1. Load full durable body from team_services_late_work when not explicitly provided.
    resolved_body: Optional[dict[str, Any]] = dict(late_work_body) if isinstance(late_work_body, Mapping) else None
    resolved_holder = str(former_holder or "").strip() or None
    if resolved_body is None and custody_repo is not None:
        late_rec = await asyncio.to_thread(custody_repo.get_late_work, team_id, subtask_id, late_message_id)
        if late_rec is not None:
            resolved_body = late_rec.body
            if not resolved_holder:
                resolved_holder = late_rec.former_holder_agent_id

    if resolved_body is None:
        # Still resolve the stand-in cleanly; team_services' adopted task.result will deliver over JetStream.
        if ledger is not None:
            ledger.resolve_standin_late_work(
                parent_task_id=parent_task_id,
                subtask_id=subtask_id,
                message_id=late_message_id,
                resolution="adopted",
                note=note,
                resolve_standin=True,
                now=moment,
            )
        return AdoptedLateWorkDeliveryResult(
            delivered=False,
            replay_status=ReplayStatus.NEW,
            subtask_id=subtask_id,
            parent_task_id=parent_task_id,
            late_message_id=late_message_id,
            reason="late_work_body_unavailable_awaiting_wire_delivery",
        )

    # Ensure adopted custody_token is reflected in the delivered body copy.
    body_for_delivery = dict(resolved_body)
    raw_outcome = body_for_delivery.get("outcome")
    if isinstance(raw_outcome, Mapping):
        outcome_copy = dict(raw_outcome)
        if adopted_custody_token is not None and int(adopted_custody_token) >= 1:
            outcome_copy["custody_token"] = int(adopted_custody_token)
        body_for_delivery["outcome"] = outcome_copy
    body_for_delivery.setdefault("task_id", subtask_id)

    # Decode long text_file blob from UA1_BLOBS when present.
    answer_text_override: Optional[str] = None
    outcome_map = body_for_delivery.get("outcome") if isinstance(body_for_delivery.get("outcome"), Mapping) else {}
    raw_answer = outcome_map.get("answer") if isinstance(outcome_map, Mapping) else None
    raw_text_file = (
        raw_answer.get("text_file")
        if isinstance(raw_answer, Mapping) and raw_answer.get("form") == "file"
        else None
    )
    if isinstance(raw_text_file, Mapping):
        blob_store = getattr(bridge, "_blob_store", None) if bridge is not None else getattr(agent, "_blob_store", None)
        if blob_store is not None:
            from custom_transport.protocol1.work_blobs import decode_long_text_blob

            answer_text_override = await decode_long_text_blob(blob_store, raw_text_file)

    sender_agent = resolved_holder or "former_holder"
    decoded = decode_task_result_body_to_envelope(
        body_for_delivery,
        message_id=late_message_id,
        idempotency_key=f"adopted_late_work:{subtask_id}:{late_message_id}",
        sender_agent_id=sender_agent,
        sender_runtime_id=sender_agent,
        receiver_agent_id=agent_id,
        issued_at=now_iso,
        answer_text_override=answer_text_override,
    )
    envelope = decoded.envelope
    if isinstance(envelope.msg_content, Task) and not envelope.msg_content.parent_task_id:
        envelope = envelope.model_copy(
            update={
                "msg_content": envelope.msg_content.model_copy(
                    update={"parent_task_id": parent_task_id}
                )
            }
        )

    def _envelope_answer_length() -> int:
        if not isinstance(envelope.msg_content, Task) or envelope.msg_content.answer is None:
            return 0
        ans_obj = envelope.msg_content.answer
        if isinstance(ans_obj, str):
            return len(ans_obj)
        return len(ans_obj.answer)

    # 2. Idempotency check via deterministic WorkLedger delivery marker + ReplayAdmission.
    delivered_marker_id = adopted_late_work_event_id(subtask_id, late_message_id)
    if ledger is not None and ledger.get_event_by_id(delivered_marker_id) is not None:
        return AdoptedLateWorkDeliveryResult(
            delivered=False,
            replay_status=ReplayStatus.DUPLICATE,
            subtask_id=subtask_id,
            parent_task_id=parent_task_id,
            late_message_id=late_message_id,
            answer_length=_envelope_answer_length(),
            reason="already_delivered",
        )

    # 3. Apply registry ledger effect + resolve stand-in + record delivery marker.
    if ledger is not None:
        effect_changes = build_ledger_effect_changes(
            "task.result",
            body_for_delivery,
            event_id=f"task.result:{subtask_id}:{late_message_id}",
            task_id=parent_task_id,
            direction="inbound",
            sender_agent_id=sender_agent,
            message_id=late_message_id,
            now=now_iso,
        )
        if not effect_changes.is_empty:
            await asyncio.to_thread(ledger.apply_changes, effect_changes)
        await asyncio.to_thread(
            ledger.resolve_standin_late_work,
            parent_task_id=parent_task_id,
            subtask_id=subtask_id,
            message_id=late_message_id,
            resolution="adopted",
            note=note,
            resolve_standin=True,
            now=moment,
        )

    # 4. Close open relays and deliver linked coordination waits (matching normal task.result path).
    if bridge is not None:
        from custom_agents.worker_mediation import (
            close_open_relays_for_subtask,
            deliver_coordination_waits_for_subtask,
        )

        await close_open_relays_for_subtask(
            bridge=bridge,
            subtask_id=subtask_id,
            reason="request_ended",
        )
        synthetic_verified = SimpleNamespace(
            raw={"body": body_for_delivery},
            frame=SimpleNamespace(message_id=late_message_id),
        )
        await deliver_coordination_waits_for_subtask(
            bridge=bridge,
            subtask_id=subtask_id,
            outcome_state=decoded.outcome_state,
            verified=synthetic_verified,
            custody_repo=custody_repo,
        )

    # 5. Mark delegated_repo closed and terminalize any open local TaskManager subtask row.
    if delegated_repo is not None and hasattr(delegated_repo, "mark_closed"):
        delegated_status = _OUTCOME_TO_DELEGATED_STATUS.get(decoded.outcome_state, DELEGATED_FINISHED)
        await asyncio.to_thread(
            delegated_repo.mark_closed,
            team_id=team_id,
            task_id=subtask_id,
            status=delegated_status,
        )

    task_manager = getattr(agent, "task_manager", None)
    if task_manager is not None and hasattr(task_manager, "get_task_info"):
        local_sub = await _run_maybe_async(task_manager.get_task_info, subtask_id)
        is_term_fn = getattr(task_manager, "is_terminal_state", None)
        already_term = bool(is_term_fn(local_sub.state)) if (local_sub is not None and callable(is_term_fn)) else False
        if local_sub is not None and not already_term:
            update_fn = getattr(task_manager, "update_task_state", None)
            if callable(update_fn):
                await _run_maybe_async(update_fn, subtask_id, decoded.progress_state)

    # 6. Admit the full Task(RESPONSE) envelope into deferred_inbox atomically with replay dedupe.
    replay_status = ReplayStatus.NEW
    deferred_inbox = getattr(agent, "deferred_inbox", None)
    if deferred_inbox is not None and hasattr(deferred_inbox, "admit_with_replay"):
        installation = str(getattr(agent, "installation_id", None) or "local").strip() or "local"
        admission = build_adopted_late_work_replay_admission(
            agent_id=agent_id,
            subtask_id=subtask_id,
            late_message_id=late_message_id,
            body=body_for_delivery,
            now=moment,
            installation=installation,
        )
        replay_status = await deferred_inbox.admit_with_replay(
            envelope,
            replay_admission=admission,
        )
        if replay_status is ReplayStatus.NEW:
            wake_cb = getattr(agent, "_on_deferred_inbox_admitted", None)
            if callable(wake_cb):
                await _run_maybe_async(wake_cb)
            else:
                schedule_fn = getattr(agent, "_schedule_pending_work", None)
                if callable(schedule_fn):
                    await _run_maybe_async(schedule_fn)

    # Record durable delivery marker AFTER admission succeeds so a crash before admission retries cleanly.
    if ledger is not None:
        await asyncio.to_thread(
            ledger.apply_changes,
            WorkLedgerChanges(
                events=(
                    WorkLedgerEventAppend(
                        event_id=delivered_marker_id,
                        task_id=parent_task_id,
                        root_task_id=parent_task_id,
                        kind="task.result",
                        effect="adopted_late_work_delivered",
                        summary=f"Delivered adopted late result {late_message_id} for {subtask_id} to parent {parent_task_id}.",
                        details={
                            "child_task_id": subtask_id,
                            "late_message_id": late_message_id,
                            "former_holder": sender_agent,
                            "outcome_state": decoded.outcome_state,
                        },
                        now=now_iso,
                    ),
                )
            ),
            durable=True,
        )

    ans_len = _envelope_answer_length()
    logger.info(
        "Delivered adopted late task.result to requester runtime. "
        "event=requester_adopted_late_work_delivered team_id=%s parent_task_id=%s "
        "subtask_id=%s late_message_id=%s replay_status=%s answer_length=%d",
        team_id,
        parent_task_id,
        subtask_id,
        late_message_id,
        replay_status.value,
        ans_len,
    )
    return AdoptedLateWorkDeliveryResult(
        delivered=(replay_status is ReplayStatus.NEW),
        replay_status=replay_status,
        subtask_id=subtask_id,
        parent_task_id=parent_task_id,
        late_message_id=late_message_id,
        answer_length=ans_len,
        reason="delivered" if replay_status is ReplayStatus.NEW else "duplicate_replay",
    )


# -- TeamLead fn:custody controls -------------------------------------------------


def _resolve_root_task_id(agent: Any, root_task_id: Optional[str], *, kind: str) -> str:
    cleaned = str(root_task_id or "").strip()
    if cleaned:
        resolved = resolve_target_reference(
            agent,
            cleaned,
            expected_kind=LABEL_KIND_TASK,
            require_open=True,
            require_own_request=True,
        )
    else:
        resolved = str(_active_bound_root_task_id(agent) or "").strip()
    if not resolved:
        raise ValueError(f"{kind} requires a root_task_id or an active bound task turn.")
    _require_matches_active_turn_root(agent, resolved_root=resolved, kind=kind)
    return resolved


def _resolve_subtask_id(agent: Any, subtask_ref: str, *, root_task_id: str) -> str:
    cleaned = str(subtask_ref or "").strip()
    if not cleaned:
        raise ValueError("A non-empty subtask label (e.g. 'S1') or task_id is required.")
    if is_forbidden_raw_transport_id(cleaned):
        raise ValueError("Subtask reference must be a short label or task ID, not a transport subject.")
    return resolve_target_reference(
        agent,
        cleaned,
        expected_kind=LABEL_KIND_SUBTASK,
        current_task_id=root_task_id,
        require_open=False,
        require_own_request=True,
        allow_raw_record_id=True,
    )


def _infer_seen_custody_token(
    standin: Optional[WorkLedgerLabelRow],
    explicit_token: Optional[int],
) -> int:
    if explicit_token is not None:
        if isinstance(explicit_token, bool) or int(explicit_token) < 1:
            raise ValueError("seen_custody_token must be an integer >= 1.")
        return int(explicit_token)
    if standin is not None:
        raw_tok = (standin.metadata or {}).get("custody_token")
        if isinstance(raw_tok, int) and not isinstance(raw_tok, bool) and raw_tok >= 1:
            return int(raw_tok)
    raise ValueError(
        "Could not determine seen_custody_token from the subtask stand-in; pass seen_custody_token explicitly."
    )


async def reassign_subtask_custody_control(
    agent: Any,
    *,
    subtask_ref: str,
    to_agent: Optional[str] = None,
    to_pool: Optional[str] = None,
    from_checkpoint: Optional[Mapping[str, Any]] = None,
    use_latest_checkpoint: bool = True,
    seen_custody_token: Optional[int] = None,
    root_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Send signed ``custody.decide(type="reassign")`` on ``svc.team`` for a lead's subtask."""

    _require_lead_agent(agent, CUSTODY_DECIDE_KIND)
    cleaned_agent = str(to_agent or "").strip() or None
    cleaned_pool = str(to_pool or "").strip() or None
    if bool(cleaned_agent) == bool(cleaned_pool):
        raise ValueError("Specify exactly one of to_agent or to_pool when reassigning subtask custody.")

    resolved_root = _resolve_root_task_id(agent, root_task_id, kind=CUSTODY_DECIDE_KIND)
    subtask_id = _resolve_subtask_id(agent, subtask_ref, root_task_id=resolved_root)
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    ledger = work_ledger_for_agent(agent)
    standin = _find_subtask_standin(ledger, subtask_id=subtask_id, parent_task_id=resolved_root)
    token = _infer_seen_custody_token(standin, seen_custody_token)

    checkpoint_ref: Optional[dict[str, Any]] = None
    if isinstance(from_checkpoint, Mapping):
        checkpoint_ref = dict(from_checkpoint)
    elif use_latest_checkpoint and standin is not None:
        raw_cp = (standin.metadata or {}).get("checkpoint_ref")
        if isinstance(raw_cp, Mapping):
            checkpoint_ref = dict(raw_cp)

    target_spec: dict[str, Any] = (
        {"target": "agent", "agent": cleaned_agent}
        if cleaned_agent is not None
        else {"target": "pool", "pool": cleaned_pool}
    )
    decision: dict[str, Any] = {"type": "reassign", "to": target_spec}
    if checkpoint_ref is not None:
        decision["from_checkpoint"] = checkpoint_ref

    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("cust_dec")).strip(),
        "task_id": subtask_id,
        "seen_custody_token": token,
        "decision": decision,
    }
    reply = await ask_team(
        agent,
        CUSTODY_DECIDE_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )
    reply_dict = dict(reply) if isinstance(reply, Mapping) else {"outcome": "error", "raw": reply}
    if reply_dict.get("outcome") == "ok" and ledger is not None:
        old_holder = str((standin.metadata or {}).get("holder") or "").strip() or None if standin is not None else None
        new_holder = str(reply_dict.get("holder") or "").strip() or None
        new_tok = reply_dict.get("custody_token")
        ledger.mark_standin_superseded(
            parent_task_id=resolved_root,
            subtask_id=subtask_id,
            old_holder=old_holder,
            new_holder=new_holder,
            new_custody_token=int(new_tok) if isinstance(new_tok, int) else None,
            close_standin=False,
        )
    return reply_dict


async def decide_late_work_control(
    agent: Any,
    *,
    subtask_ref: str,
    late_message_id: str,
    action: str,
    stop_current: bool = True,
    note: Optional[str] = None,
    seen_custody_token: Optional[int] = None,
    root_task_id: Optional[str] = None,
    request_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Adopt, merge, or drop a former holder's late work item on a subtask stand-in (A3, C05, C34)."""

    _require_lead_agent(agent, CUSTODY_DECIDE_KIND)
    normalized_action = str(action or "").strip().lower()
    if normalized_action not in VALID_LATE_WORK_ACTIONS:
        raise ValueError("action must be one of 'adopt', 'merge', or 'drop'.")
    cleaned_mid = str(late_message_id or "").strip()
    if not cleaned_mid:
        raise ValueError("late_message_id must be a non-empty message ID.")

    resolved_root = _resolve_root_task_id(agent, root_task_id, kind=CUSTODY_DECIDE_KIND)
    subtask_id = _resolve_subtask_id(agent, subtask_ref, root_task_id=resolved_root)
    ledger = work_ledger_for_agent(agent)
    standin = _find_subtask_standin(ledger, subtask_id=subtask_id, parent_task_id=resolved_root)

    # C05: Enforce local stand-in guards before sending adopt_late_work or resolving locally.
    existing_item: Optional[Mapping[str, Any]] = None
    if standin is not None:
        raw_items = (standin.metadata or {}).get("late_work")
        if isinstance(raw_items, list):
            for entry in raw_items:
                if isinstance(entry, Mapping) and str(entry.get("message_id") or "").strip() == cleaned_mid:
                    existing_item = entry
                    break

    if existing_item is not None:
        current_status = str(existing_item.get("status") or "pending").strip().lower()
        if normalized_action == "adopt" and existing_item.get("adoptable") is False:
            return {
                "outcome": "not_adoptable",
                "message": (
                    "This late arrival is a former-holder task.report (or set-aside item) and "
                    "cannot be adopted via custody.decide; use action='merge' or action='drop' instead."
                ),
            }
        if current_status in {"merged", "dropped", "adopted", "set_aside"}:
            target_status = {"adopt": "adopted", "merge": "merged", "drop": "dropped"}[normalized_action]
            if current_status == target_status:
                return {
                    "outcome": "ok",
                    "status": current_status,
                    "task_id": subtask_id,
                    "late_message_id": cleaned_mid,
                    "idempotent": True,
                }
            return {
                "outcome": "already_resolved",
                "message": (
                    f"Late work {cleaned_mid} on {subtask_id} was already marked {current_status!r} "
                    f"locally and cannot be changed to {target_status!r}."
                ),
            }

    if normalized_action in {"merge", "drop"}:
        resolution = "merged" if normalized_action == "merge" else "dropped"
        if ledger is not None:
            ledger.resolve_standin_late_work(
                parent_task_id=resolved_root,
                subtask_id=subtask_id,
                message_id=cleaned_mid,
                resolution=resolution,
                note=note,
                resolve_standin=False,
            )
        return {
            "outcome": "ok",
            "status": resolution,
            "task_id": subtask_id,
            "late_message_id": cleaned_mid,
        }

    # action == "adopt": call svc.team custody.decide(adopt_late_work) with signed root authority.
    resolved_authority = _resolve_root_task_authority(
        agent,
        root_task_id=resolved_root,
        explicit_authority=authority,
    )
    token = _infer_seen_custody_token(standin, seen_custody_token)
    body: dict[str, Any] = {
        "request_id": str(request_id or new_id("cust_adopt")).strip(),
        "task_id": subtask_id,
        "seen_custody_token": token,
        "decision": {
            "type": "adopt_late_work",
            "late_message_id": cleaned_mid,
            "stop_current": bool(stop_current),
        },
    }
    reply = await ask_team(
        agent,
        CUSTODY_DECIDE_KIND,
        body,
        authority=resolved_authority,
        timeout=timeout,
    )
    reply_dict = dict(reply) if isinstance(reply, Mapping) else {"outcome": "error", "raw": reply}
    if reply_dict.get("outcome") == "ok":
        team_id = str(getattr(agent, "team_id", None) or (ledger.team_id if ledger is not None else "")).strip()
        adopted_holder = str(reply_dict.get("holder") or "").strip() or None
        raw_new_tok = reply_dict.get("custody_token")
        adopted_tok = int(raw_new_tok) if isinstance(raw_new_tok, int) and not isinstance(raw_new_tok, bool) else None
        await deliver_adopted_late_result_to_requester(
            agent,
            team_id=team_id,
            parent_task_id=resolved_root,
            subtask_id=subtask_id,
            late_message_id=cleaned_mid,
            adopted_custody_token=adopted_tok,
            former_holder=adopted_holder,
            note=note,
        )
    return reply_dict


__all__ = [
    "ABANDONMENT_THRESHOLD_DAYS",
    "ADOPTED_LATE_WORK_REPLAY_RETENTION_DAYS",
    "CUSTODY_DECIDE_KIND",
    "AdoptedLateWorkDeliveryResult",
    "LateWorkArrivalDecision",
    "VALID_LATE_WORK_ACTIONS",
    "adopted_late_work_event_id",
    "build_adopted_late_work_replay_admission",
    "decide_late_work_control",
    "deliver_adopted_late_result_to_requester",
    "handle_requester_late_work_arrival",
    "reassign_subtask_custody_control",
]
