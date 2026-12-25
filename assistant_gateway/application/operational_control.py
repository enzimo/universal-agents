"""Gateway-owned operational controls sent to ``team_services`` (``svc.team``).

Routes task inventory/cancel (``tasks.inventory``, ``tasks.cancel``), Objective
controls (``objectives.list``, ``objectives.{pause,resume,stop,abandon,delete}``),
and lead context-dump settings (``debug.dump``) exclusively over signed protocol 1
requests via ``GatewayTeamCommandService``.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal, Protocol, runtime_checkable

from assistant_gateway.application.debug_controls import normalize_context_dump_mode
from assistant_gateway.application.local_responses import GatewayLocalResponseFactory
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.objective_control_text import (
    objective_control_text,
    objective_status_words,
)
from assistant_gateway.application.ports import (
    GatewayDeliveryRefLookup,
    GatewayIdGenerator,
    GatewayMessageServerReconnecting,
    GatewayPrivateResourceAuthorizer,
)
from assistant_gateway.application.private_resources import (
    PRIVATE_ACTION_READ,
    PRIVATE_ACTION_UPDATE,
    RESOURCE_OBJECTIVE,
    RESOURCE_TASK,
)
from assistant_gateway.application.request_context import (
    GatewayAuthorityTokenUnavailable,
    GatewayCommandPerson,
    GatewayRequestContextService,
    GatewayRequestRoute,
    SIGNER_UNAVAILABLE_USER_MESSAGE,
)
from assistant_gateway.application.request_service import GatewayRequestService
from assistant_gateway.application.response_coordinator import (
    MESSAGE_NOT_SENT_RECONNECTING_TEXT,
)
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.application.session_service import (
    GatewaySessionRoute,
    GatewaySessionService,
)
from assistant_gateway.application.team_commands import (
    GatewayTeamCommandService,
    TeamCommandRefused,
    TeamServicesNoAnswer,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from ua_kernel.gateway_domain.request_state import REQUEST_STATUS_NOT_SENT
from ua_kernel.gateway_domain.sessions import SessionRecord
from custom_messages.contracts.common_v1 import (
    validate_calendar_date,
    validate_finite_number,
)
from custom_messages.contracts.control_v1 import SystemStatusMessage
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.enums import ObjectiveStatus
from custom_messages.records.objectives import (
    MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS,
    MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS,
    MAX_OBJECTIVE_MEASUREMENT_POINTS,
    MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS,
    MAX_OBJECTIVE_MEASUREMENTS,
    MAX_OBJECTIVE_NEED_WHAT_CHARS,
    MAX_OBJECTIVE_NEEDS,
    MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS,
    MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS,
    MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS,
    MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS,
    MAX_OBJECTIVE_PROPOSAL_OPTIONS,
    MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS,
    MAX_OBJECTIVE_PROPOSALS,
    MIN_OBJECTIVE_PROPOSAL_OPTIONS,
)

_MAX_INVENTORY_LIST_PAGES = 200
_MAX_OBJECTIVES_LIST_PAGES = 100
_OBJECTIVES_DISCOVERY_LIMIT = 100
_TASKS_INVENTORY_LIMIT = 100
_TASKS_INVENTORY_CHILD_LIMIT = 200
_OBJECTIVES_LIST_LIMIT = 100

_OBJECTIVE_CONTROL_ACTIONS: dict[str, Literal["pause", "resume", "stop", "abandon", "delete"]] = {
    "pause_objective": "pause",
    "resume_objective": "resume",
    "stop_objective": "stop",
    "abandon_objective": "abandon",
    "delete_objective": "delete",
    "pause": "pause",
    "resume": "resume",
    "stop": "stop",
    "abandon": "abandon",
    "delete": "delete",
}


@dataclass(frozen=True)
class GatewayOperationalControlSettings:
    """Stable configuration required by operational controls."""

    response_route: str
    default_session_key: str
    default_owner_canonical_user_id: str


@dataclass(frozen=True)
class GatewayStopControlRequest:
    """One authenticated request to inspect or control running work."""

    session_key: str | None = None
    conversation_id: str | None = None
    action: str = "inventory"
    scope: str = "user"
    target_task_id: str | None = None
    target_objective_id: str | None = None
    expected_objective_digest: str | None = None
    command_text: str = "/stop"
    route: GatewayRequestRoute = GatewayRequestRoute()
    reason: str = "Stop requested by user."


@dataclass(frozen=True)
class GatewayContextDebugControlRequest:
    """One authenticated request to change manager context-dump behavior."""

    enabled: bool
    mode: str
    session_key: str | None = None
    conversation_id: str | None = None
    route: GatewayRequestRoute = GatewayRequestRoute()


@dataclass(frozen=True)
class GatewayObjectiveSubgoalView:
    """One decoded Objective plan step from ``objectives.list``."""

    step_id: str
    title: str
    status: str
    status_detail: str | None = None
    result_summary: str | None = None
    order_index: int | None = None
    depends_on_step_ids: tuple[str, ...] = ()
    expected_start: str | None = None
    expected_end: str | None = None
    started_at: str | None = None
    ended_at: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


@dataclass(frozen=True)
class GatewayObjectiveNeedView:
    """One decoded Objective cross-objective need from ``objectives.list``."""

    need_id: str
    from_objective_id: str
    what: str
    state: str
    updated_at: str
    needed_by: str | None = None
    target_missing: bool = False


@dataclass(frozen=True)
class GatewayObjectiveMeasurementPointView:
    """One decoded dated observation in an Objective measurement series."""

    date: str
    value: float
    note: str | None = None


@dataclass(frozen=True)
class GatewayObjectiveMeasurementView:
    """One decoded Objective measurement series from ``objectives.list``."""

    measurement_id: str
    name: str
    unit: str
    better_direction: str
    updated_at: str
    target: float | None = None
    points: tuple[GatewayObjectiveMeasurementPointView, ...] = ()


@dataclass(frozen=True)
class GatewayObjectiveProposalOptionView:
    """One decoded option on an Objective conversational proposal."""

    option_id: str
    label: str
    cost: str = ""
    consequence: str = ""


@dataclass(frozen=True)
class GatewayObjectiveProposalView:
    """One decoded Objective conversational proposal from ``objectives.list``."""

    proposal_id: str
    question: str
    options: tuple[GatewayObjectiveProposalOptionView, ...]
    state: str
    created_at: str
    updated_at: str
    recommended_option_id: str | None = None
    chosen_option_id: str | None = None
    answer_summary: str | None = None


@dataclass(frozen=True)
class GatewayObjectiveCriterionView:
    """One decoded Objective success criterion from ``objectives.list``."""

    criterion_id: str
    description: str
    status: str
    updated_at: str
    evidence_summary: str | None = None


@dataclass(frozen=True)
class GatewayObjectiveView:
    """Decoded Objective summary from ``objectives.list`` (with ``details_file`` hydrated)."""

    objective_id: str
    record_digest: str
    title: str
    desired_outcome: str
    status: str
    horizon: str
    priority: str
    updated_at: str
    progress_summary: str | None = None
    current_focus: str | None = None
    current_plan_id: str | None = None
    plan_summary: str | None = None
    subgoals: tuple[GatewayObjectiveSubgoalView, ...] = ()
    success_criteria: tuple[GatewayObjectiveCriterionView, ...] = ()
    schedule_ids: tuple[str, ...] = ()
    heartbeat_item_ids: tuple[str, ...] = ()
    work_policy_status: str | None = None
    created_at: str | None = None
    satisfied_at: str | None = None
    root_conversation_id: str | None = None
    created_by_task_id: str | None = None
    target_date: str | None = None
    next_scheduled_run: str | None = None
    needs: tuple[GatewayObjectiveNeedView, ...] = ()
    measurements: tuple[GatewayObjectiveMeasurementView, ...] = ()
    proposals: tuple[GatewayObjectiveProposalView, ...] = ()
    deletion_requested_at: str | None = None
    deleted_at: str | None = None
    deletion_summary: str | None = None
    available_actions: tuple[Literal["pause", "resume", "stop", "abandon", "delete"], ...] = ()


@dataclass(frozen=True)
class GatewayCancellationReceiptView:
    """One cancellation receipt from ``tasks.cancel`` or ``objectives.*``."""

    root_task_id: str
    confirmed: bool
    cancelled_task_count: int
    stop_signals_sent: int
    unconfirmed_worker_count: int
    state: str
    message: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "root_task_id": self.root_task_id,
            "confirmed": self.confirmed,
            "cancelled_task_count": self.cancelled_task_count,
            "stop_signals_sent": self.stop_signals_sent,
            "unconfirmed_worker_count": self.unconfirmed_worker_count,
            "message": self.message,
        }


@dataclass(frozen=True)
class GatewayObjectiveControlResult:
    """Structured result of one ``objectives.{pause,resume,stop,abandon,delete}`` call."""

    objective_id: str
    action: Literal["pause", "resume", "stop", "abandon", "delete"]
    status: str
    success: bool
    message: str
    cancellation_receipts: tuple[GatewayCancellationReceiptView, ...] = ()
    seen_version: str | None = None


@runtime_checkable
class GatewayStopControl(Protocol):
    """Narrow stop-control capability used by interactive commands."""

    async def stop(self, request: GatewayStopControlRequest) -> GatewayResponse:
        """Inspect or cancel active work selected by the authenticated gateway route."""

    async def list_objectives(
        self,
        *,
        session_key: str | None = None,
        conversation_id: str | None = None,
        route: GatewayRequestRoute = GatewayRequestRoute(),
        for_web: bool = False,
    ) -> list[GatewayObjectiveView]:
        """List Objectives owned by the authenticated caller."""


@dataclass(frozen=True)
class _ResolvedOperationalControl:
    """Trusted session, identity, and correlation state for one control."""

    correlation_id: str
    session_key: str
    conversation_id: str | None
    route: GatewayRequestRoute
    session: SessionRecord


def _receipt_from_wire(raw: Mapping[str, Any]) -> GatewayCancellationReceiptView:
    state = str(raw.get("state") or "failed")
    confirmed = state == "confirmed"
    message = (
        ""
        if confirmed
        else (
            "The restart cancellation barrier could not be saved; active stop signals were sent."
            if state == "barrier_not_saved"
            else "Stopping one or more tasks in this execution tree failed."
        )
    )
    return GatewayCancellationReceiptView(
        root_task_id=str(raw.get("root_task_id") or ""),
        confirmed=confirmed,
        cancelled_task_count=int(raw.get("cancelled_task_count") or 0),
        stop_signals_sent=int(raw.get("stop_signals_sent") or 0),
        unconfirmed_worker_count=int(raw.get("unconfirmed_worker_count") or 0),
        state=state,
        message=message,
    )


def _format_receipt_detail(receipt: GatewayCancellationReceiptView) -> str:
    """Format C11-aligned receipt counts (withdrawn vs claimed root/worker holders awaiting stop)."""

    return (
        f"{receipt.cancelled_task_count} task(s) withdrawn, "
        f"{receipt.unconfirmed_worker_count} active task(s) awaiting stop confirmation"
    )


def _append_cancellation_receipts(
    lines: list[str],
    receipts: Sequence[GatewayCancellationReceiptView],
) -> None:
    if not receipts:
        return
    lines.append("Cancellation results:")
    for receipt in receipts:
        state = "cancelled" if receipt.confirmed else "not confirmed"
        lines.append(f"- {receipt.root_task_id}: {state} ({_format_receipt_detail(receipt)})")
        if receipt.message:
            lines.append(f"  {receipt.message}")


def _unwrap_inline_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if value.get("type") == "inline":
            return str(value.get("text") or "")
        if "text" in value and isinstance(value["text"], str):
            return value["text"]
    return str(value)


async def _decode_text_field(value: Any, blobs: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        if value.get("type") == "inline":
            return str(value.get("text") or "")
        if value.get("type") == "blob" and isinstance(value.get("ref"), Mapping):
            if blobs is None:
                raise TeamServicesUnavailable("Blob storage is unavailable to read full Objective text.")
            try:
                data = await blobs.get(value["ref"])
                return bytes(data).decode("utf-8")
            except Exception as exc:
                raise TeamServicesUnavailable("Could not read full Objective text from blob storage.") from exc
        if "text" in value and isinstance(value["text"], str):
            return value["text"]
    return str(value)


_MAX_SUBGOAL_DEPENDENCIES = 50
_MAX_RECORD_ID_CHARS = 128


def _optional_bounded_str(value: Any, *, max_chars: int = _MAX_RECORD_ID_CHARS) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:max_chars]


def _optional_iso_timestamp(value: Any) -> str | None:
    text = _optional_bounded_str(value, max_chars=64)
    if text is None:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.year < 1970 or parsed.year > 9999:
        return None
    return text


def _optional_calendar_date(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return validate_calendar_date(str(value), field_name="date")
    except ValueError:
        return None


def _optional_finite_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return validate_finite_number(value, field_name="value", allow_none=True)
    except ValueError:
        return None


def _decode_objective_needs(
    raw_needs: Any, *, fallback_updated_at: str
) -> tuple[GatewayObjectiveNeedView, ...]:
    if not isinstance(raw_needs, Sequence) or isinstance(raw_needs, (str, bytes)):
        return ()
    needs: list[GatewayObjectiveNeedView] = []
    seen_ids: set[str] = set()
    for raw in raw_needs:
        if len(needs) >= MAX_OBJECTIVE_NEEDS:
            break
        if not isinstance(raw, Mapping):
            continue
        need_id = _optional_bounded_str(raw.get("need_id"))
        from_id = _optional_bounded_str(raw.get("from_objective_id"))
        what = _optional_bounded_str(raw.get("what"), max_chars=MAX_OBJECTIVE_NEED_WHAT_CHARS)
        state = str(raw.get("state") or "").strip()
        if not need_id or not from_id or not what or state not in {"open", "met"}:
            continue
        if need_id in seen_ids:
            continue
        seen_ids.add(need_id)
        needs.append(
            GatewayObjectiveNeedView(
                need_id=need_id,
                from_objective_id=from_id,
                what=what,
                state=state,
                updated_at=_optional_iso_timestamp(raw.get("updated_at"))
                or fallback_updated_at,
                needed_by=_optional_calendar_date(raw.get("needed_by")),
                target_missing=raw.get("target_missing") is True,
            )
        )
    return tuple(needs)


def _decode_objective_measurements(
    raw_measurements: Any, *, fallback_updated_at: str
) -> tuple[GatewayObjectiveMeasurementView, ...]:
    if not isinstance(raw_measurements, Sequence) or isinstance(raw_measurements, (str, bytes)):
        return ()
    measurements: list[GatewayObjectiveMeasurementView] = []
    seen_ids: set[str] = set()
    for raw in raw_measurements:
        if len(measurements) >= MAX_OBJECTIVE_MEASUREMENTS:
            break
        if not isinstance(raw, Mapping):
            continue
        mid = _optional_bounded_str(raw.get("measurement_id"))
        name = _optional_bounded_str(raw.get("name"), max_chars=MAX_OBJECTIVE_MEASUREMENT_NAME_CHARS)
        direction = str(raw.get("better_direction") or "higher").strip()
        if not mid or not name or direction not in {"higher", "lower"}:
            continue
        if mid in seen_ids:
            continue
        seen_ids.add(mid)
        unit = str(raw.get("unit") or "").strip()[:MAX_OBJECTIVE_MEASUREMENT_UNIT_CHARS]
        target = _optional_finite_float(raw.get("target"))
        raw_points = raw.get("points")
        points: list[GatewayObjectiveMeasurementPointView] = []
        if isinstance(raw_points, Sequence) and not isinstance(raw_points, (str, bytes)):
            for raw_pt in raw_points[-MAX_OBJECTIVE_MEASUREMENT_POINTS:]:
                if not isinstance(raw_pt, Mapping):
                    continue
                pt_date = _optional_calendar_date(raw_pt.get("date"))
                pt_val = _optional_finite_float(raw_pt.get("value"))
                if pt_date is None or pt_val is None:
                    continue
                points.append(
                    GatewayObjectiveMeasurementPointView(
                        date=pt_date,
                        value=pt_val,
                        note=_optional_bounded_str(
                            raw_pt.get("note"), max_chars=MAX_OBJECTIVE_MEASUREMENT_NOTE_CHARS
                        ),
                    )
                )
        measurements.append(
            GatewayObjectiveMeasurementView(
                measurement_id=mid,
                name=name,
                unit=unit,
                better_direction=direction,
                updated_at=_optional_iso_timestamp(raw.get("updated_at"))
                or fallback_updated_at,
                target=target,
                points=tuple(points),
            )
        )
    return tuple(measurements)


def _decode_objective_proposals(
    raw_proposals: Any,
    *,
    fallback_updated_at: str,
    objective_closed: bool = False,
) -> tuple[GatewayObjectiveProposalView, ...]:
    if not isinstance(raw_proposals, Sequence) or isinstance(raw_proposals, (str, bytes)):
        return ()
    proposals: list[GatewayObjectiveProposalView] = []
    seen_ids: set[str] = set()
    for raw in raw_proposals:
        if len(proposals) >= MAX_OBJECTIVE_PROPOSALS:
            break
        if not isinstance(raw, Mapping):
            continue
        pid = _optional_bounded_str(raw.get("proposal_id"))
        question = _optional_bounded_str(
            raw.get("question"), max_chars=MAX_OBJECTIVE_PROPOSAL_QUESTION_CHARS
        )
        state = str(raw.get("state") or "open").strip()
        if not pid or not question or state not in {"open", "answered", "withdrawn"}:
            continue
        if objective_closed and state == "open":
            state = "withdrawn"
        if pid in seen_ids:
            continue
        raw_opts = raw.get("options")
        if not isinstance(raw_opts, Sequence) or isinstance(raw_opts, (str, bytes)):
            continue
        options: list[GatewayObjectiveProposalOptionView] = []
        option_ids: set[str] = set()
        for raw_opt in raw_opts:
            if len(options) >= MAX_OBJECTIVE_PROPOSAL_OPTIONS:
                break
            if not isinstance(raw_opt, Mapping):
                continue
            oid = _optional_bounded_str(raw_opt.get("option_id"))
            label = _optional_bounded_str(
                raw_opt.get("label"), max_chars=MAX_OBJECTIVE_PROPOSAL_OPTION_LABEL_CHARS
            )
            if not oid or not label or oid in option_ids:
                continue
            option_ids.add(oid)
            options.append(
                GatewayObjectiveProposalOptionView(
                    option_id=oid,
                    label=label,
                    cost=str(raw_opt.get("cost") or "").strip()[
                        :MAX_OBJECTIVE_PROPOSAL_OPTION_COST_CHARS
                    ],
                    consequence=str(raw_opt.get("consequence") or "").strip()[
                        :MAX_OBJECTIVE_PROPOSAL_OPTION_CONSEQUENCE_CHARS
                    ],
                )
            )
        if len(options) < MIN_OBJECTIVE_PROPOSAL_OPTIONS:
            continue
        seen_ids.add(pid)
        rec_id = _optional_bounded_str(raw.get("recommended_option_id"))
        if rec_id not in option_ids:
            rec_id = None
        chosen_id = _optional_bounded_str(raw.get("chosen_option_id"))
        if chosen_id not in option_ids:
            chosen_id = None
        proposals.append(
            GatewayObjectiveProposalView(
                proposal_id=pid,
                question=question,
                options=tuple(options),
                state=state,
                created_at=_optional_iso_timestamp(raw.get("created_at"))
                or fallback_updated_at,
                updated_at=_optional_iso_timestamp(raw.get("updated_at"))
                or fallback_updated_at,
                recommended_option_id=rec_id,
                chosen_option_id=chosen_id,
                answer_summary=_optional_bounded_str(
                    raw.get("answer_summary"),
                    max_chars=MAX_OBJECTIVE_PROPOSAL_ANSWER_SUMMARY_CHARS,
                ),
            )
        )
    return tuple(proposals)


async def _hydrate_objective_item(
    item: Mapping[str, Any],
    blobs: Any,
) -> GatewayObjectiveView:
    """Decode one ``objectives.list`` wire item, reading ``details_file`` from ``UA1_BLOBS`` if present."""

    merged: dict[str, Any] = dict(item)
    details_file = item.get("details_file")
    if isinstance(details_file, Mapping):
        if blobs is None:
            raise TeamServicesUnavailable(
                f"Objective {item.get('objective_id')} requires blob storage (UA1_BLOBS) to read its details."
            )
        try:
            raw_bytes = await blobs.get(details_file)
            loaded = json.loads(bytes(raw_bytes).decode("utf-8"))
        except Exception as exc:
            raise TeamServicesUnavailable(
                f"Could not read Objective {item.get('objective_id')} details from blob storage."
            ) from exc
        if isinstance(loaded, Mapping):
            for field in (
                "desired_outcome",
                "progress_summary",
                "current_focus",
                "plan_summary",
                "deletion_summary",
                "subgoals",
                "success_criteria",
                "schedule_ids",
                "heartbeat_item_ids",
                "title",
                "created_at",
                "satisfied_at",
                "root_conversation_id",
                "created_by_task_id",
                "target_date",
                "next_scheduled_run",
                "needs",
                "measurements",
                "proposals",
            ):
                if field in loaded and loaded[field] is not None:
                    merged[field] = loaded[field]

    desired_outcome = (await _decode_text_field(merged.get("desired_outcome"), blobs)) or ""
    progress_summary = await _decode_text_field(merged.get("progress_summary"), blobs)
    current_focus = await _decode_text_field(merged.get("current_focus"), blobs)
    plan_summary = await _decode_text_field(merged.get("plan_summary"), blobs)
    deletion_summary = await _decode_text_field(merged.get("deletion_summary"), blobs)
    fallback_updated_at = str(merged.get("updated_at") or "")

    subgoals: list[GatewayObjectiveSubgoalView] = []
    for raw_sg in merged.get("subgoals") or ():
        if not isinstance(raw_sg, Mapping):
            continue
        raw_order = raw_sg.get("order_index")
        order_index = (
            raw_order
            if isinstance(raw_order, int) and not isinstance(raw_order, bool) and raw_order >= 0
            else None
        )
        raw_deps = raw_sg.get("depends_on_step_ids")
        deps: list[str] = []
        if isinstance(raw_deps, Sequence) and not isinstance(raw_deps, (str, bytes)):
            for raw_dep in raw_deps[:_MAX_SUBGOAL_DEPENDENCIES]:
                dep_id = _optional_bounded_str(raw_dep)
                if dep_id is not None:
                    deps.append(dep_id)
        subgoals.append(
            GatewayObjectiveSubgoalView(
                step_id=str(raw_sg.get("step_id") or ""),
                title=(await _decode_text_field(raw_sg.get("title"), blobs)) or "",
                status=str(raw_sg.get("status") or ""),
                status_detail=await _decode_text_field(raw_sg.get("status_detail"), blobs),
                result_summary=await _decode_text_field(raw_sg.get("result_summary"), blobs),
                order_index=order_index,
                depends_on_step_ids=tuple(deps),
                expected_start=_optional_calendar_date(raw_sg.get("expected_start")),
                expected_end=_optional_calendar_date(raw_sg.get("expected_end")),
                started_at=_optional_iso_timestamp(raw_sg.get("started_at")),
                ended_at=_optional_iso_timestamp(raw_sg.get("ended_at")),
                created_at=_optional_iso_timestamp(raw_sg.get("created_at")),
                updated_at=_optional_iso_timestamp(raw_sg.get("updated_at")),
            )
        )

    criteria: list[GatewayObjectiveCriterionView] = []
    for raw_crit in merged.get("success_criteria") or ():
        if not isinstance(raw_crit, Mapping):
            continue
        criteria.append(
            GatewayObjectiveCriterionView(
                criterion_id=str(raw_crit.get("criterion_id") or ""),
                description=(await _decode_text_field(raw_crit.get("description"), blobs)) or "",
                status=str(raw_crit.get("status") or ""),
                evidence_summary=await _decode_text_field(raw_crit.get("evidence_summary"), blobs),
                updated_at=str(raw_crit.get("updated_at") or fallback_updated_at),
            )
        )

    valid_actions = {"pause", "resume", "stop", "abandon", "delete"}
    actions: list[Literal["pause", "resume", "stop", "abandon", "delete"]] = [
        action
        for action in (merged.get("available_actions") or ())
        if action in valid_actions
    ]

    return GatewayObjectiveView(
        objective_id=str(merged["objective_id"]),
        record_digest=str(merged["seen_version"]),
        title=str(merged.get("title") or ""),
        desired_outcome=desired_outcome,
        status=str(merged.get("status") or ""),
        horizon=str(merged.get("horizon") or ""),
        priority=str(merged.get("priority") or ""),
        updated_at=fallback_updated_at,
        progress_summary=progress_summary,
        current_focus=current_focus,
        current_plan_id=merged.get("current_plan_id"),
        plan_summary=plan_summary,
        subgoals=tuple(subgoals),
        success_criteria=tuple(criteria),
        schedule_ids=tuple(str(sid) for sid in (merged.get("schedule_ids") or ())),
        heartbeat_item_ids=tuple(str(hid) for hid in (merged.get("heartbeat_item_ids") or ())),
        work_policy_status=merged.get("work_policy_status"),
        created_at=_optional_iso_timestamp(merged.get("created_at")),
        satisfied_at=_optional_iso_timestamp(merged.get("satisfied_at")),
        root_conversation_id=_optional_bounded_str(merged.get("root_conversation_id")),
        created_by_task_id=_optional_bounded_str(merged.get("created_by_task_id")),
        target_date=_optional_calendar_date(merged.get("target_date")),
        next_scheduled_run=_optional_iso_timestamp(merged.get("next_scheduled_run")),
        needs=_decode_objective_needs(
            merged.get("needs"), fallback_updated_at=fallback_updated_at
        ),
        measurements=_decode_objective_measurements(
            merged.get("measurements"), fallback_updated_at=fallback_updated_at
        ),
        proposals=_decode_objective_proposals(
            merged.get("proposals"),
            fallback_updated_at=fallback_updated_at,
            objective_closed=str(merged.get("status") or "").strip().lower()
            in {"satisfied", "failed", "cancelled", "abandoned", "deleting", "deleted"},
        ),
        deletion_requested_at=merged.get("deletion_requested_at"),
        deleted_at=merged.get("deleted_at"),
        deletion_summary=deletion_summary,
        available_actions=tuple(actions),
    )


def _render_inventory_text(
    roots: Sequence[Mapping[str, Any]],
    schedules: Sequence[Mapping[str, Any]],
    *,
    review_url: str | None = None,
) -> str:
    lines: list[str] = []
    if not roots:
        lines.append("No active work is currently owned by this user.")
    else:
        lines.append("Active work:")
        for root in roots:
            state = str(root.get("state") or "in_progress").replace("_", " ")
            scope = ", ".join(
                value
                for value in (
                    f"conversation {root['conversation_id']}" if root.get("conversation_id") else None,
                    f"Objective {root['objective_id']}" if root.get("objective_id") else None,
                )
                if value
            )
            lines.append(
                f"- {root['root_task_id']}: {state}" + (f" ({scope})" if scope else "")
            )
            blocker_text = _unwrap_inline_text(root.get("blocker"))
            if blocker_text:
                lines.append(f"  Waiting on: {blocker_text}")
            waiting_for = root.get("waiting_for")
            if isinstance(waiting_for, Mapping):
                raw_on = waiting_for.get("on")
                ends_by = str(waiting_for.get("ends_by") or "").strip()
                if isinstance(raw_on, Mapping):
                    target_label = (
                        str(raw_on.get("title") or "").strip()
                        if raw_on.get("type") == "request"
                        else str(raw_on.get("resource") or "").strip()
                    )
                    suffix = f" ({target_label})" if target_label else ""
                    ends_part = f" until {ends_by}" if ends_by else ""
                    lines.append(f"  Waiting for another request{suffix}{ends_part}")
            raw_claims = root.get("claims")
            if isinstance(raw_claims, list) and raw_claims:
                claim_labels = []
                for claim in raw_claims:
                    if not isinstance(claim, Mapping):
                        continue
                    res = ", ".join(str(r) for r in (claim.get("resources") or ()) if r)
                    ends_at = str(claim.get("ends_at") or "").strip()
                    if res:
                        claim_labels.append(f"{res} (until {ends_at})" if ends_at else res)
                if claim_labels:
                    total_claims = max(len(claim_labels), int(root.get("claims_total") or 0))
                    extra = f" (+{total_claims - len(claim_labels)} more)" if total_claims > len(claim_labels) else ""
                    lines.append("  Live claims: " + "; ".join(claim_labels) + extra)
            children = root.get("children") or ()
            if children:
                worker_labels = [
                    str(child.get("agent_type") or child.get("agent_id") or child.get("task_id") or "")
                    for child in children
                    if isinstance(child, Mapping)
                ]
                if worker_labels:
                    lines.append("  Attached work: " + ", ".join(worker_labels[:8]))

    if schedules:
        objective_count = len(
            {str(s["objective_id"]) for s in schedules if s.get("objective_id")}
        )
        item_count = sum(1 for s in schedules if not s.get("objective_id"))
        counts = []
        if item_count:
            counts.append(f"{item_count} scheduled item{'s' if item_count != 1 else ''}")
        if objective_count:
            counts.append(
                f"{objective_count} scheduled objective{'s' if objective_count != 1 else ''}"
            )
        lines.extend(["", "Scheduled work: " + " and ".join(counts) + "."])
        lines.append("Future scheduled work is separate and was not stopped.")
        if review_url:
            lines.append(f"[Review schedules and objectives]({review_url})")
        else:
            lines.append("Review schedules with /schedules and objectives with /objectives.")

    if roots:
        lines.extend(
            [
                "To cancel work, use one of:",
                "/stop task <task_id>",
                "/stop conversation",
                "/stop session",
                "/stop all",
            ]
        )
    return "\n".join(lines)


def _render_objectives_list_text(objectives: Sequence[GatewayObjectiveView]) -> str:
    if not objectives:
        return "No Objectives are owned by this user."
    lines = ["Objectives:"]
    for objective in objectives:
        lines.append(f"- {objective.objective_id}: {objective.status} | {objective.title}")
        if objective.current_focus:
            lines.append(f"  Current focus: {objective.current_focus}")
    return "\n".join(lines)


def _render_objective_control_chat_text(
    result: GatewayObjectiveControlResult,
    reply: Mapping[str, Any],
) -> str:
    lines: list[str] = []
    if reply.get("outcome") == "ok" and result.status and result.status != "unknown":
        if (
            result.action == "delete"
            and result.success
            and result.status == ObjectiveStatus.DELETED.value
        ):
            lines.append(f"Objective {result.objective_id} was deleted.")
        else:
            lines.append(
                f"Objective {result.objective_id} is now {objective_status_words(result.status)}."
            )
            if (
                result.action == "pause"
                and result.success
                and result.status == ObjectiveStatus.PAUSED.value
            ):
                lines.append(
                    "Future managed runs are paused; any currently executing task "
                    "must be cancelled separately with /stop."
                )
    _append_cancellation_receipts(lines, result.cancellation_receipts)
    if not result.success:
        plain = objective_control_text(result.action, result.objective_id, reply, for_web=False)
        lines.append(plain or f"Control incomplete: {result.message}")
    return "\n".join(lines) if lines else result.message


class GatewayOfflineOperationalStatusCache(Protocol):
    """Runtime-neutral read-only cache port for offline cached status (C09)."""

    def render_offline_inventory(self, person_ref: str | None) -> str | None: ...

    def render_offline_objectives(self, person_ref: str | None) -> str | None: ...


class GatewayOperationalControlApplication:
    """Own stop/objective/debug control targeting, persistence, exchange, and rendering."""

    def __init__(
        self,
        *,
        settings: GatewayOperationalControlSettings,
        sessions: GatewaySessionService,
        request_context: GatewayRequestContextService,
        requests: GatewayRequestService,
        manager: GatewayManagerClient,
        id_generator: GatewayIdGenerator,
        team_commands: GatewayTeamCommandService,
        local_responses: GatewayLocalResponseFactory,
        private_authorizer: GatewayPrivateResourceAuthorizer | None = None,
        delivery_refs: GatewayDeliveryRefLookup | None = None,
        blobs: Any | None = None,
        team_view_cache: GatewayOfflineOperationalStatusCache | None = None,
        person_ref_resolver: Callable[[str], str | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._request_context = request_context
        self._requests = requests
        self._manager = manager
        self._id_generator = id_generator
        self._team_commands = team_commands
        self._local_responses = local_responses
        self._private_authorizer = private_authorizer
        self._delivery_refs = delivery_refs
        self._blobs = blobs
        self._team_view_cache = team_view_cache
        self._person_ref_resolver = person_ref_resolver
        self._logger = logger or logging.getLogger(__name__)

    async def _offline_cached_read_text(
        self, action: str, canonical_user_id: str | None
    ) -> str | None:
        if self._team_view_cache is None or not canonical_user_id:
            return None
        if action not in {"inventory", "list_objectives"}:
            return None
        if self._person_ref_resolver is None:
            return None
        try:
            person_ref = await asyncio.to_thread(self._person_ref_resolver, canonical_user_id)
        except Exception:
            self._logger.warning(
                "Could not resolve active person_ref for offline cached status fallback. "
                "event=gateway_offline_status_person_ref_failed action=%s",
                action,
                exc_info=True,
            )
            return None
        if not person_ref:
            return None
        if action == "inventory":
            return self._team_view_cache.render_offline_inventory(person_ref)
        return self._team_view_cache.render_offline_objectives(person_ref)

    def _authorize_private(
        self,
        *,
        person: GatewayCommandPerson,
        owner_canonical_user_id: str | None,
        resource_type: str,
        resource_id: str,
        action: str,
    ) -> None:
        if self._private_authorizer is None:
            return
        if not self._private_authorizer.can_access(
            actor_canonical_user_id=person.canonical_user_id,
            owner_canonical_user_id=owner_canonical_user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action=action,
            team_id=person.team_id,
            roles=person.roles,
        ):
            raise PermissionError(
                f"Private resource {resource_type}:{resource_id} access denied."
            )

    async def list_objectives(
        self,
        *,
        session_key: str | None = None,
        conversation_id: str | None = None,
        route: GatewayRequestRoute = GatewayRequestRoute(),
        for_web: bool = False,
    ) -> list[GatewayObjectiveView]:
        """List Objectives owned by the authenticated caller through ``svc.team.objectives.list``."""

        resolved, person = await asyncio.to_thread(
            self._resolve_person,
            session_key=session_key,
            conversation_id=conversation_id,
            route=route,
            read_only=bool(for_web and session_key),
        )
        self._authorize_private(
            person=person,
            owner_canonical_user_id=resolved.session.owner_canonical_user_id or person.canonical_user_id,
            resource_type=RESOURCE_OBJECTIVE,
            resource_id="objectives",
            action=PRIVATE_ACTION_READ,
        )
        return await self._fetch_objectives(person.canonical_user_id)

    async def control_objective(
        self,
        *,
        action: Literal["pause", "resume", "stop", "abandon", "delete"],
        objective_id: str,
        expected_digest: str,
        session_key: str | None = None,
        conversation_id: str | None = None,
        route: GatewayRequestRoute = GatewayRequestRoute(),
        reason: str = "Objective control requested by user.",
        for_web: bool = False,
    ) -> GatewayObjectiveControlResult:
        """Apply one Objective lifecycle action through ``svc.team.objectives.<action>``."""

        resolved, person = await asyncio.to_thread(
            self._resolve_person,
            session_key=session_key,
            conversation_id=conversation_id,
            route=route,
            read_only=bool(for_web and session_key),
        )
        self._authorize_private(
            person=person,
            owner_canonical_user_id=resolved.session.owner_canonical_user_id or person.canonical_user_id,
            resource_type=RESOURCE_OBJECTIVE,
            resource_id=objective_id,
            action=PRIVATE_ACTION_UPDATE,
        )
        result, _reply = await self._execute_objective_control(
            action=action,
            objective_id=objective_id,
            expected_digest=expected_digest,
            person_id=person.canonical_user_id,
            reason=reason,
            for_web=for_web,
        )
        return result

    async def stop(self, request: GatewayStopControlRequest) -> GatewayResponse:
        """List or cancel work, or list/control Objectives, through ``svc.team``."""

        resolved, person = await asyncio.to_thread(self._prepare_stop, request)
        is_objective = request.scope == "objective" or request.action in {
            "list_objectives",
            "pause_objective",
            "resume_objective",
            "stop_objective",
            "abandon_objective",
            "delete_objective",
        }
        is_read = request.action in {"inventory", "list_objectives"}
        self._authorize_private(
            person=person,
            owner_canonical_user_id=resolved.session.owner_canonical_user_id or person.canonical_user_id,
            resource_type=RESOURCE_OBJECTIVE if is_objective else RESOURCE_TASK,
            resource_id=(
                request.target_objective_id
                or request.target_task_id
                or resolved.conversation_id
                or resolved.session_key
            ),
            action=PRIVATE_ACTION_READ if is_read else PRIVATE_ACTION_UPDATE,
        )
        return await self._dispatch_stop(request, resolved, person)

    def _resolve_person(
        self,
        *,
        session_key: str | None,
        conversation_id: str | None,
        route: GatewayRequestRoute,
        read_only: bool = False,
    ) -> tuple[_ResolvedOperationalControl, GatewayCommandPerson]:
        resolved = self._resolve(
            session_key=session_key,
            conversation_id=conversation_id,
            route=route,
            read_only=read_only,
        )
        person = self._request_context.manager_principal(resolved.route)
        return resolved, person

    def _prepare_stop(
        self, request: GatewayStopControlRequest
    ) -> tuple[_ResolvedOperationalControl, GatewayCommandPerson]:
        resolved = self._resolve(
            session_key=request.session_key,
            conversation_id=request.conversation_id,
            route=request.route,
        )
        self._requests.record(
            correlation_id=resolved.correlation_id,
            session_key=resolved.session_key,
            request_kind="interactive_control",
            request_text=request.command_text,
            conversation_id=resolved.conversation_id,
            followup_to_task_id=request.target_task_id,
        )
        person = self._request_context.manager_principal(resolved.route)
        return resolved, person

    async def _dispatch_stop(
        self,
        request: GatewayStopControlRequest,
        resolved: _ResolvedOperationalControl,
        person: GatewayCommandPerson,
    ) -> GatewayResponse:
        review_url = (
            "/webchat?view=objectives"
            if resolved.route.channel_name == "website"
            else None
        )
        try:
            if request.action == "inventory":
                text = await self._run_inventory(person.canonical_user_id, review_url=review_url)
            elif request.action == "cancel":
                text = await self._run_cancel(request, resolved, person.canonical_user_id)
            elif request.action == "list_objectives":
                objectives = await self._fetch_objectives(person.canonical_user_id)
                text = _render_objectives_list_text(objectives)
            elif request.action in _OBJECTIVE_CONTROL_ACTIONS:
                text = await self._run_objective_control_chat(
                    request, person.canonical_user_id
                )
            else:
                text = f"Control incomplete: unsupported action {request.action!r}."
        except TeamServicesNoAnswer:
            self._logger.warning(
                "Team services control response timed out; the outcome is unconfirmed. "
                "event=gateway_runtime_work_control_timeout correlation_id=%s action=%s",
                resolved.correlation_id,
                request.action,
            )
            cached_text = await self._offline_cached_read_text(request.action, person.canonical_user_id)
            if cached_text is not None:
                await asyncio.to_thread(
                    self._requests.update_status, resolved.correlation_id, "completed"
                )
                return self._local_responses.create(
                    text=cached_text,
                    message_type="runtime_work_control",
                    correlation_id=resolved.correlation_id,
                    conversation_id=resolved.conversation_id,
                    task_id=request.target_task_id,
                )
            await asyncio.to_thread(
                self._requests.update_status, resolved.correlation_id, "timed_out"
            )
            message = (
                "The team services did not reply in time. The result is not confirmed; "
                "the request may still be processing. Refresh Tasks or run /stop "
                "to check the current state before trying again."
            )
            return self._warning_response(resolved, request.target_task_id, message)
        except GatewayMessageServerReconnecting:
            self._logger.warning(
                "Gateway runtime-work control was not sent because the message server is reconnecting. "
                "event=gateway_runtime_work_control_reconnecting "
                "correlation_id=%s conversation_id=%s session_key=%s action=%s",
                resolved.correlation_id,
                resolved.conversation_id,
                resolved.session_key,
                request.action,
            )
            cached_text = await self._offline_cached_read_text(request.action, person.canonical_user_id)
            if cached_text is not None:
                await asyncio.to_thread(
                    self._requests.update_status, resolved.correlation_id, "completed"
                )
                return self._local_responses.create(
                    text=cached_text,
                    message_type="runtime_work_control",
                    correlation_id=resolved.correlation_id,
                    conversation_id=resolved.conversation_id,
                    task_id=request.target_task_id,
                )
            await asyncio.to_thread(
                self._requests.update_status,
                resolved.correlation_id,
                REQUEST_STATUS_NOT_SENT,
            )
            return self._local_responses.create(
                text=MESSAGE_NOT_SENT_RECONNECTING_TEXT,
                message_type="system_status",
                correlation_id=resolved.correlation_id,
                conversation_id=resolved.conversation_id,
                task_id=request.target_task_id,
            )
        except GatewayAuthorityTokenUnavailable:
            self._logger.warning(
                "Gateway runtime-work control could not sign a request token yet. "
                "event=gateway_runtime_work_control_signer_unavailable "
                "correlation_id=%s conversation_id=%s session_key=%s",
                resolved.correlation_id,
                resolved.conversation_id,
                resolved.session_key,
            )
            return self._local_responses.create(
                text=SIGNER_UNAVAILABLE_USER_MESSAGE,
                message_type="system_status",
                correlation_id=resolved.correlation_id,
                conversation_id=resolved.conversation_id,
            )
        except (TeamServicesUnavailable, TeamCommandRefused) as exc:
            self._logger.warning(
                "Gateway runtime-work control could not reach team services. "
                "event=gateway_runtime_work_control_team_services_unavailable "
                "correlation_id=%s conversation_id=%s session_key=%s action=%s error=%s",
                resolved.correlation_id,
                resolved.conversation_id,
                resolved.session_key,
                request.action,
                exc,
            )
            cached_text = (
                None
                if isinstance(exc, TeamCommandRefused)
                else await self._offline_cached_read_text(request.action, person.canonical_user_id)
            )
            if cached_text is not None:
                await asyncio.to_thread(
                    self._requests.update_status, resolved.correlation_id, "completed"
                )
                return self._local_responses.create(
                    text=cached_text,
                    message_type="runtime_work_control",
                    correlation_id=resolved.correlation_id,
                    conversation_id=resolved.conversation_id,
                    task_id=request.target_task_id,
                )
            await asyncio.to_thread(
                self._requests.update_status,
                resolved.correlation_id,
                "failed",
            )
            return self._warning_response(resolved, request.target_task_id, str(exc))

        await asyncio.to_thread(
            self._requests.update_status, resolved.correlation_id, "completed"
        )
        return self._local_responses.create(
            text=text,
            message_type="runtime_work_control",
            correlation_id=resolved.correlation_id,
            conversation_id=resolved.conversation_id,
            task_id=request.target_task_id,
        )

    def _warning_response(
        self,
        resolved: _ResolvedOperationalControl,
        task_id: str | None,
        message: str,
    ) -> GatewayResponse:
        return GatewayResponse(
            correlation_id=resolved.correlation_id,
            conversation_id=resolved.conversation_id,
            task_id=task_id,
            message_type="system_status",
            message_level="warning",
            text=message,
            raw_envelope=MessageEnvelope(
                msg_content=SystemStatusMessage(system_status=message),
                msg_header=MessageHeader(from_agent_id=self._settings.response_route),
                msg_meta=MessageMeta(msg_correlation_id=resolved.correlation_id),
            ),
        )

    async def _run_inventory(self, person_id: str, *, review_url: str | None) -> str:
        roots: list[Mapping[str, Any]] = []
        schedules: list[Mapping[str, Any]] = []
        offset = 0
        for _ in range(_MAX_INVENTORY_LIST_PAGES):
            reply = await self._team_commands.request(
                "tasks.inventory",
                {
                    "offset": offset,
                    "limit": _TASKS_INVENTORY_LIMIT,
                    "child_offset": 0,
                    "child_limit": _TASKS_INVENTORY_CHILD_LIMIT,
                },
                person_id=person_id,
            )
            if reply.get("outcome") != "ok":
                detail = " ".join(str(reply.get("message") or "inventory failed").split())
                return f"Control incomplete: {detail}"
            roots.extend(item for item in (reply.get("roots") or ()) if isinstance(item, Mapping))
            # DOC-1: combined-sequence pagination returns schedules after roots, potentially on later pages.
            schedules.extend(
                item for item in (reply.get("schedules") or ()) if isinstance(item, Mapping)
            )
            next_offset = reply.get("next_offset")
            if next_offset is None or int(next_offset) <= offset:
                break
            offset = int(next_offset)
        return _render_inventory_text(roots, schedules, review_url=review_url)

    def _cancel_selector(
        self,
        request: GatewayStopControlRequest,
        resolved: _ResolvedOperationalControl,
    ) -> dict[str, Any] | str:
        if request.scope == "task":
            task_id = str(request.target_task_id or "").strip()
            if not task_id:
                return "Control incomplete: no task id was provided to cancel."
            return {"by": "task", "task_id": task_id}
        if request.scope == "conversation":
            conv_id = str(resolved.conversation_id or "").strip()
            if not conv_id:
                return "No active work is currently owned by this user."
            return {"by": "conversation", "conversation_id": conv_id}
        if request.scope == "session":
            if self._delivery_refs is not None:
                return {"by": "delivery", "delivery_ref": self._delivery_refs.ref(resolved.session_key)}
            conv_id = str(resolved.conversation_id or "").strip()
            if conv_id:
                return {"by": "conversation", "conversation_id": conv_id}
            return "Control incomplete: this session cannot be matched without delivery references."
        if request.scope in {"user", "all"}:
            return {"by": "all"}
        return f"Control incomplete: unsupported cancel scope '{request.scope}'."

    async def _run_cancel(
        self,
        request: GatewayStopControlRequest,
        resolved: _ResolvedOperationalControl,
        person_id: str,
    ) -> str:
        selector = self._cancel_selector(request, resolved)
        if isinstance(selector, str):
            return selector
        body: dict[str, Any] = {"selector": selector}
        reason = str(request.reason or "").strip()
        if reason:
            body["reason"] = reason[:500]
        reply = await self._team_commands.request(
            "tasks.cancel",
            body,
            person_id=person_id,
        )
        outcome = str(reply.get("outcome") or "")
        if outcome == "no_matching_work":
            return "No active work is currently owned by this user."
        if outcome != "ok":
            detail = " ".join(str(reply.get("message") or "cancel failed").split())
            return f"Control incomplete: {detail}"
        receipts = [
            _receipt_from_wire(item)
            for item in (reply.get("receipts") or ())
            if isinstance(item, Mapping)
        ]
        lines: list[str] = []
        _append_cancellation_receipts(lines, receipts)
        if not reply.get("all_confirmed", True):
            lines.append("Control incomplete: one or more stop barriers could not be confirmed.")
        if not lines:
            lines.append("No active work is currently owned by this user.")
        return "\n".join(lines)

    async def _fetch_objectives(self, person_id: str) -> list[GatewayObjectiveView]:
        items: list[GatewayObjectiveView] = []
        offset = 0
        for _ in range(_MAX_OBJECTIVES_LIST_PAGES):
            remaining = _OBJECTIVES_DISCOVERY_LIMIT - len(items)
            if remaining <= 0:
                break
            reply = await self._team_commands.request(
                "objectives.list",
                {
                    "offset": offset,
                    "limit": min(_OBJECTIVES_LIST_LIMIT, remaining),
                    "include_closed": True,
                },
                person_id=person_id,
            )
            if reply.get("outcome") != "ok":
                raise TeamServicesUnavailable(
                    str(reply.get("message") or "Objective inventory failed.")
                )
            for raw in reply.get("objectives") or ():
                if isinstance(raw, Mapping):
                    items.append(await _hydrate_objective_item(raw, self._blobs))
                    if len(items) >= _OBJECTIVES_DISCOVERY_LIMIT:
                        break
            if len(items) >= _OBJECTIVES_DISCOVERY_LIMIT:
                break
            next_offset = reply.get("next_offset")
            if next_offset is None or int(next_offset) <= offset:
                break
            offset = int(next_offset)
        return items

    async def _find_objective_digest(self, person_id: str, objective_id: str) -> str | None:
        """Find one Objective's ``seen_version`` by paging ``objectives.list`` past ``_OBJECTIVES_DISCOVERY_LIMIT``."""

        offset = 0
        for _ in range(_MAX_OBJECTIVES_LIST_PAGES):
            reply = await self._team_commands.request(
                "objectives.list",
                {
                    "offset": offset,
                    "limit": _OBJECTIVES_LIST_LIMIT,
                    "include_closed": True,
                },
                person_id=person_id,
            )
            if reply.get("outcome") != "ok":
                raise TeamServicesUnavailable(
                    str(reply.get("message") or "Objective inventory failed.")
                )
            for raw in reply.get("objectives") or ():
                if isinstance(raw, Mapping) and str(raw.get("objective_id") or "") == objective_id:
                    seen_version = str(raw.get("seen_version") or "").strip()
                    if not seen_version:
                        raise TeamServicesUnavailable(
                            f"Objective {objective_id} did not include a version digest."
                        )
                    return seen_version
            next_offset = reply.get("next_offset")
            if next_offset is None:
                return None
            try:
                parsed_next = int(next_offset)
            except (TypeError, ValueError) as exc:
                self._logger.warning(
                    "Objective list lookup received an invalid next_offset cursor. "
                    "event=gateway_objective_lookup_invalid_cursor objective_id=%s offset=%s next_offset=%r",
                    objective_id,
                    offset,
                    next_offset,
                )
                raise TeamServicesUnavailable(
                    f"Could not finish searching for Objective {objective_id}; "
                    "team services returned an invalid page cursor."
                ) from exc
            if parsed_next <= offset:
                self._logger.warning(
                    "Objective list lookup stopped because next_offset did not advance. "
                    "event=gateway_objective_lookup_stalled_cursor objective_id=%s offset=%s next_offset=%s",
                    objective_id,
                    offset,
                    parsed_next,
                )
                raise TeamServicesUnavailable(
                    f"Could not finish searching for Objective {objective_id}; "
                    "team services returned a non-advancing page cursor."
                )
            offset = parsed_next
        self._logger.warning(
            "Objective list lookup reached the maximum page limit while more pages remained. "
            "event=gateway_objective_lookup_page_cap_reached objective_id=%s max_pages=%s next_offset=%s",
            objective_id,
            _MAX_OBJECTIVES_LIST_PAGES,
            offset,
        )
        raise TeamServicesUnavailable(
            f"Could not finish searching for Objective {objective_id}; "
            f"Objective listing exceeded {_MAX_OBJECTIVES_LIST_PAGES} pages."
        )

    async def _execute_objective_control(
        self,
        *,
        action: Literal["pause", "resume", "stop", "abandon", "delete"],
        objective_id: str,
        expected_digest: str,
        person_id: str,
        reason: str,
        for_web: bool,
    ) -> tuple[GatewayObjectiveControlResult, dict[str, Any]]:
        body: dict[str, Any] = {
            "objective_id": objective_id,
            "seen_version": expected_digest,
        }
        clean_reason = str(reason or "").strip()
        if clean_reason:
            body["reason"] = clean_reason[:500]
        reply = await self._team_commands.request(
            f"objectives.{action}",
            body,
            person_id=person_id,
        )
        outcome = str(reply.get("outcome") or "")
        receipts = tuple(
            _receipt_from_wire(item)
            for item in (reply.get("receipts") or ())
            if isinstance(item, Mapping)
        )
        incomplete = [
            item for item in (reply.get("incomplete") or ()) if isinstance(item, Mapping)
        ]
        if outcome == "ok":
            status = str(reply.get("status") or "unknown")
            success = not incomplete
            seen_version = reply.get("seen_version")
        elif outcome == "action_unavailable":
            status = str(reply.get("current_status") or "unknown")
            success = False
            seen_version = None
        else:
            status = "unknown"
            success = False
            seen_version = None

        plain_message = (
            objective_control_text(action, objective_id, reply, for_web=for_web)
            or str(reply.get("message") or outcome or "Objective control failed.")
        )
        result = GatewayObjectiveControlResult(
            objective_id=objective_id,
            action=action,
            status=status,
            success=success,
            message=plain_message,
            cancellation_receipts=receipts,
            seen_version=str(seen_version) if seen_version else None,
        )
        return result, reply

    async def _run_objective_control_chat(
        self,
        request: GatewayStopControlRequest,
        person_id: str,
    ) -> str:
        action = _OBJECTIVE_CONTROL_ACTIONS[request.action]
        objective_id = str(request.target_objective_id or "").strip()
        if not objective_id:
            return "Control incomplete: no Objective id was provided."
        expected_digest = str(request.expected_objective_digest or "").strip()
        if not expected_digest:
            matched_digest = await self._find_objective_digest(person_id, objective_id)
            if matched_digest is None:
                return f"No Objective {objective_id} was found for you, so nothing was done."
            expected_digest = matched_digest
        result, reply = await self._execute_objective_control(
            action=action,
            objective_id=objective_id,
            expected_digest=expected_digest,
            person_id=person_id,
            reason=request.reason,
            for_web=False,
        )
        return _render_objective_control_chat_text(result, reply)

    async def set_context_debug_dump(
        self,
        request: GatewayContextDebugControlRequest,
    ) -> GatewayResponse:
        """Change the team lead's context dump setting through the team services (``debug.dump``)."""

        normalized_mode = normalize_context_dump_mode(request.mode)
        resolved = self._resolve(
            session_key=request.session_key,
            conversation_id=request.conversation_id,
            route=request.route,
        )
        person = str(resolved.route.canonical_user_id or "").strip()
        live_applied = False
        try:
            reply = await self._team_commands.request(
                "debug.dump", {"enabled": bool(request.enabled), "mode": normalized_mode}, person_id=person
            )
        except Exception as error:  # noqa: BLE001 - told to the person; nothing changed
            self._logger.warning(
                "The context dump setting could not be changed. event=gateway_context_debug_control_failed "
                "session_key=%s enabled=%s mode=%s error=%s",
                resolved.session_key, bool(request.enabled), normalized_mode, error,
            )
            text = "Could not confirm the live context dump setting. Refresh its status before trying again."
        else:
            if reply.get("outcome") == "ok":
                live_applied = True
                state = "on" if reply["enabled"] else "off"
                text = f"Context debug dump is {state} (mode {reply['mode']})."
            elif reply.get("outcome") == "runtime_error":
                text = str(reply.get("message") or "Could not confirm the live context dump setting.")
            else:
                text = f"The context dump setting was not changed: {reply.get('message') or reply.get('outcome')}"
        response = self._local_responses.create(text=text, conversation_id=resolved.conversation_id)
        return replace(response, live_applied=live_applied)

    def _resolve(
        self,
        *,
        session_key: str | None,
        conversation_id: str | None,
        route: GatewayRequestRoute,
        read_only: bool = False,
    ) -> _ResolvedOperationalControl:
        if read_only and session_key:
            existing = self._sessions.resolve_existing_session_readonly(
                requested_session_key=session_key,
                owner_canonical_user_id=self._request_context.canonical_user_id(route),
                enforce_owner_scope=self._request_context.users_enabled,
            )
            if existing is None:
                raise PermissionError("Session not found.")
            session = existing
        else:
            session = self._sessions.resolve_session(
                requested_session_key=session_key,
                default_session_key=self._settings.default_session_key,
                manager_agent_id=self._manager.manager_id,
                owner_canonical_user_id=self._request_context.canonical_user_id(route),
                default_owner_canonical_user_id=(
                    self._settings.default_owner_canonical_user_id
                ),
                route=GatewaySessionRoute(
                    channel_name=route.channel_name,
                    user_id=route.user_id,
                    chat_id=route.chat_id,
                    thread_id=route.thread_id,
                ),
                enforce_owner_scope=self._request_context.users_enabled,
            )
        presentation = self._request_context.requester_presentation_for_session(
            session,
            route,
        )
        resolved_route = GatewayRequestRoute(
            channel_name=route.channel_name or session.channel_name,
            user_id=route.user_id or session.user_id,
            chat_id=route.chat_id or session.chat_id,
            chat_scope=route.chat_scope,
            thread_id=route.thread_id or session.thread_id,
            original_message_id=route.original_message_id,
            canonical_user_id=presentation.canonical_user_id,
        )
        return _ResolvedOperationalControl(
            correlation_id=self._id_generator.new_correlation_id(),
            session_key=session.session_key,
            conversation_id=conversation_id or session.conversation_id,
            route=resolved_route,
            session=session,
        )
