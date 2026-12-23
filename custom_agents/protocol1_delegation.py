"""Protocol 1 codecs and validators for agent-to-agent and pool delegation, custody, reports, and questions.

Covers the Step 7a wire surface between hosts and ``team_services``:
- Delegated ``task.request`` to named agents (``work.agent.<agent>``) and worker pools
  (``work.pool.<type>`` with ``body.target`` and Decision 43 token withholding on primaries),
  including Step 7b ``body.reassignment`` round-tripping.
- ``task.claimed``, ``custody.confirmed`` (with ``connection_class`` window validation),
  ``custody.moved``, and ``task.handback`` (including unconfirmed ``not_started`` timeout
  handbacks with omitted ``custody_token``).
- Delegated ``task.result`` decoding back to internal ``Task(RESPONSE)``.
- ``task.report`` (``lessons`` from ``AfterActionReport`` and ``worker_result`` escalations).
- Agent-to-agent ``task.question`` (``TaskQuery(REQUEST)``, blocking ``ManagerEscalationContext``
  escalations, and worker credential/signup setup requests) and ``task.answer`` builders.
- Active ``task.progress`` and ``task.account`` codecs.
"""

from __future__ import annotations

from ua_kernel.agent_constants import LONG_TEXT_MAX

from collections import OrderedDict
import logging
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Mapping, Optional, Sequence, cast

from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.credentials_v1 import (
    SecureCredentialCollectionRequest,
    SignupAutomationRequest,
)
from custom_messages.contracts.delegated_work_v1 import TaskFailureCategory, TaskFailureV1
from custom_messages.contracts.redispatch_v1 import (
    DispatchedActionNoteV1,
    TaskRedispatchNoticeV1,
)
from custom_messages.contracts.replied_message_v1 import (
    RepliedMessage,
    encode_replied_message,
)
from custom_messages.contracts.routing_v1 import (
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
    normalize_intent_text,
)
from custom_messages.contracts.worker_handoff_v1 import (
    WorkerHandoffPacketV1,
    encode_worker_handoff_packet,
)
from custom_messages.contracts.task_v1 import (
    AfterActionReport,
    Task,
    TaskAnswer,
    TaskHistoryEntry,
    TaskQuery,
    TaskQueryChoiceOption,
)
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    RecoverablePauseTrigger,
    RequesterType,
    TaskHistoryImportance,
    TaskHistoryType,
    TaskQueryDecision,
    TaskQueryReason,
)
from pydantic import MISSING

from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame, body_model, wire_dump, wire_optional
from custom_messages.wire.models import (
    AnswerFile,
    AnswerText,
    CustodyConfirmedBody,
    CustodyMovedBody,
    QuestionClosedBody,
    TaskAccountBody,
    TaskClaimedBody,
    TaskHandbackBody,
    TaskProgressBody,
    TaskQuestionBody,
    TaskReportBody,
    TaskRequestBody,
    TaskResultBody,
    WorkContextDeadline,
)
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.work_blobs import decode_protocol1_attachments
from default_values import AGENT_DEFAULTS

_LOGGER = logging.getLogger(__name__)

# Contract bounds (contracts/messages/v1/schemas/common.schema.json).
SHORT_TEXT_MAX = 500
NOTE_TEXT_MAX = 2000
EVIDENCE_ITEM_MAX = 500
PROPOSED_CHANGE_NAME_MAX = 200
PROPOSED_CHANGE_VALUE_MAX = 2000
MAX_LIST_ITEMS = 20
MAX_HELD_ACTIONS = 50
MAX_SCHEDULER_ERRORS = 10
MIN_CONNECTED_WINDOW_SECONDS = 60
MAX_CONNECTED_WINDOW_SECONDS = 3600

_ACTION_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]{0,119}$")
_CHOICE_ID_RE = re.compile(r"^[a-z0-9_-]{1,64}$")
_TOOL_ID_RE = re.compile(r"^(fn|cli|http|mcp|procedure|code):[a-z0-9][a-z0-9_.-]{0,95}$")
_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")

_VALID_ORIGINS = frozenset({"person_request", "delegation", "schedule_run", "system_work"})
_VALID_TOPOLOGIES = frozenset({"hub_and_spoke", "same_type_peers", "all_peers", "nested"})
_VALID_DELIVERY_MODES = frozenset(
    {
        "interactive",
        "cron",
        "deferred",
        "heartbeat",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
    }
)
_VALID_IMPORTANCE = frozenset({"low", "normal", "high", "critical"})
_VALID_PROGRESS_STATES = frozenset({"working", "waiting", "blocked", "holding"})
_VALID_OUTCOME_TO_PROGRESS: dict[str, ProgressState] = {
    "completed": ProgressState.COMPLETED,
    "partial": ProgressState.PARTIAL,
    "failed": ProgressState.FAILED,
    "cancelled": ProgressState.CANCELLED,
    "paused": ProgressState.PAUSED,
    "yielded": ProgressState.PAUSED,
    "rejected": ProgressState.FAILED,
}
_HELD_ACTION_STATE_MAP: dict[str, str] = {
    "held": "held",
    "held_back": "held",
    "blocked": "held",
    "dispatching": "outcome_unknown",
    "dispatched": "sent",
    "sent": "sent",
    "completed": "completed",
    "outcome_unknown": "outcome_unknown",
}


def _encode_held_action(
    item: DispatchedActionNoteV1 | Mapping[str, Any],
    *,
    default_state: str = "outcome_unknown",
) -> Optional[dict[str, Any]]:
    """Encode one held/dispatched action into a schema-valid Protocol 1 ``held_action`` (C24).

    Defaults unknown and ``dispatching`` statuses to ``outcome_unknown`` so an in-flight
    outward action is never misreported as ``held`` (not sent). Drops items with invalid
    ``action_id`` with a warning so one malformed entry never fails the whole frame.
    """

    if isinstance(item, DispatchedActionNoteV1):
        action_id = str(item.action_id or "").strip()
        raw_type = str(item.action_type or "action")
        raw_status = str(item.status or "").strip().lower()
        state = _HELD_ACTION_STATE_MAP.get(raw_status, default_state)
        summary = (item.summary or "").strip() or f"{raw_type} ({raw_status or state})"
    elif isinstance(item, Mapping):
        action_id = str(item.get("action_id") or "").strip()
        raw_type = str(item.get("action_type") or "action")
        raw_status = str(item.get("state") or item.get("status") or "").strip().lower()
        state = _HELD_ACTION_STATE_MAP.get(raw_status, default_state)
        summary = str(item.get("summary") or "").strip() or f"{raw_type} ({raw_status or state})"
    else:
        return None
    if not action_id or not _RECORD_ID_RE.fullmatch(action_id):
        _LOGGER.warning(
            "Dropped held_action entry with invalid Protocol 1 record_id action_id. "
            "event=protocol1_held_action_invalid_id action_type=%s action_id_len=%d",
            raw_type,
            len(action_id),
        )
        return None
    action_type = sanitize_action_type(raw_type)
    return {
        "action_id": action_id,
        "action_type": action_type,
        "summary": (summary or action_type)[:SHORT_TEXT_MAX],
        "state": state,
    }


def _optional_str(mapping: Mapping[str, Any], key: str) -> Optional[str]:
    raw = mapping.get(key)
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def sanitize_action_type(raw: str) -> str:
    """Normalize an action or tool name to a schema-valid Protocol 1 ``held_action.action_type``."""

    cleaned = re.sub(r"[^a-z0-9_]", "_", str(raw or "").strip().lower())
    if not cleaned or not cleaned[0].isalpha():
        cleaned = f"action_{cleaned}" if cleaned else "action_unknown"
    return cleaned[:120]


def _sanitize_choice_id(raw: str, index: int) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]", "_", str(raw or "").strip().lower())
    return cleaned[:64] if cleaned else f"choice_{index + 1}"


def sanitize_wire_tool_id(raw: str) -> str:
    """Normalize a tool name or catalog id into a schema-valid Protocol 1 ``tool_id``."""

    candidate = str(raw or "").strip().lower()
    if _TOOL_ID_RE.fullmatch(candidate):
        return candidate
    if ":" in candidate:
        prefix, rest = candidate.split(":", 1)
        if prefix not in {"fn", "cli", "http", "mcp", "procedure", "code"}:
            prefix = "fn"
            rest = candidate
    else:
        prefix = "fn"
        rest = candidate
    cleaned = re.sub(r"[^a-z0-9_.-]", "_", rest).lstrip("_.-")
    if not cleaned:
        cleaned = "tool"
    return f"{prefix}:{cleaned[:96]}"


def _require_team_services_sender(verified: VerifiedFrame, *, kind: str) -> None:
    if verified.certificate is None or "team_services" not in verified.certificate.roles:
        raise FrameRefused(
            "wrong_sender",
            f"{kind} requires a team_services host certificate",
            at="/issuer",
        )


def validate_custody_window_for_connection_class(
    custody_window: Any,
    connection_class: str,
) -> dict[str, Any]:
    """Validate that ``custody_window`` matches this host certificate's ``connection_class``.

    Connected hosts require ``{renewed_by: 'host_record', seconds: 60..3600}``.
    Intermittent hosts require ``{renewed_by: 'reconnection', ends_at: <timestamp>}``.
    """

    if not isinstance(custody_window, Mapping):
        raise FrameRefused(
            "invalid_body",
            "custody_window must be an object",
            at="/body/custody_window",
        )
    renewed_by = custody_window.get("renewed_by")
    if connection_class == "connected":
        seconds = custody_window.get("seconds")
        if (
            renewed_by != "host_record"
            or isinstance(seconds, bool)
            or not isinstance(seconds, int)
            or not (MIN_CONNECTED_WINDOW_SECONDS <= seconds <= MAX_CONNECTED_WINDOW_SECONDS)
        ):
            raise FrameRefused(
                "invalid_body",
                "connected host requires host_record custody_window with seconds in 60..3600",
                at="/body/custody_window",
            )
        return {"renewed_by": "host_record", "seconds": seconds}
    if connection_class == "intermittent":
        ends_at = custody_window.get("ends_at")
        if renewed_by != "reconnection" or not isinstance(ends_at, str) or not ends_at.strip():
            raise FrameRefused(
                "invalid_body",
                "intermittent host requires reconnection custody_window with ends_at",
                at="/body/custody_window",
            )
        try:
            parse_timestamp(ends_at)
        except ValueError as exc:
            raise FrameRefused(
                "invalid_body",
                f"invalid custody_window ends_at timestamp: {exc}",
                at="/body/custody_window/ends_at",
            ) from exc
        return {"renewed_by": "reconnection", "ends_at": ends_at}
    raise FrameRefused(
        "invalid_body",
        f"unsupported host connection_class {connection_class!r}",
        at="/body/custody_window",
    )


def verify_task_request_target(
    verified: VerifiedFrame,
    *,
    expected_kind: str,
    expected_id: str,
) -> None:
    """Verify ``body.target`` (when present) and ``frame.audience`` match the receiving agent or pool."""

    audience = verified.frame.audience
    if audience.target != expected_kind or audience.id != expected_id:
        raise FrameRefused(
            "wrong_audience",
            f"task.request audience {audience.target}:{audience.id} does not match {expected_kind}:{expected_id}",
            at="/audience",
        )
    if not isinstance(verified.body, TaskRequestBody):
        raise FrameRefused("invalid_body", "task.request body must be a TaskRequestBody", at="/body")
    target = wire_optional(verified.body.target)
    if target is None:
        return
    if target.kind != expected_kind or target.id != expected_id:
        raise FrameRefused(
            "invalid_body",
            f"task.request body.target {target.kind}:{target.id} "
            f"does not match receiver {expected_kind}:{expected_id}",
            at="/body/target",
        )


def build_reassignment_body(notice: TaskRedispatchNoticeV1) -> dict[str, Any]:
    """Encode ``TaskRedispatchNoticeV1`` into the protocol 1 ``task.request`` ``body.reassignment`` object."""

    actions: list[dict[str, Any]] = []
    for note in notice.dispatched_actions[:MAX_HELD_ACTIONS]:
        encoded = _encode_held_action(note)
        if encoded is not None:
            actions.append(encoded)
    body: dict[str, Any] = {
        "handback_id": notice.handback_id,
        "prior_holder": notice.prior_worker_agent_id,
        "prior_disposition": notice.prior_disposition,
        "interruption_count": max(0, int(notice.interruption_count)),
        "interrupted_at": format_timestamp(notice.interrupted_at_utc.astimezone(timezone.utc)),
        "actions": actions,
    }
    if isinstance(notice.ledger_snapshot, Mapping) and notice.ledger_snapshot:
        from custom_messages.wire.models import LedgerSnapshot

        validated = LedgerSnapshot.model_validate(dict(notice.ledger_snapshot))
        body["ledger"] = validated.model_dump(mode="json", exclude_none=True)
    return body


def decode_reassignment_notice(raw: Mapping[str, Any]) -> TaskRedispatchNoticeV1:
    """Decode protocol 1 ``task.request`` ``body.reassignment`` back into ``TaskRedispatchNoticeV1``."""

    prior_holder = str(raw.get("prior_holder") or "").strip()
    prior_disposition = str(raw.get("prior_disposition") or "not_started")
    if prior_disposition not in {"not_started", "interrupted"}:
        raise ValueError(f"Unsupported reassignment prior_disposition: {prior_disposition!r}")
    interrupted_raw = raw.get("interrupted_at")
    interrupted_at = (
        parse_timestamp(str(interrupted_raw))
        if isinstance(interrupted_raw, str) and interrupted_raw.strip()
        else datetime.now(timezone.utc)
    )
    handback_id = _optional_str(raw, "handback_id") or f"handback_{prior_holder}_{int(raw.get('interruption_count', 0))}"
    raw_actions = raw.get("actions")
    actions: list[DispatchedActionNoteV1] = []
    if isinstance(raw_actions, list):
        for item in raw_actions[:MAX_HELD_ACTIONS]:
            if not isinstance(item, Mapping):
                continue
            action_id = _optional_str(item, "action_id")
            action_type = _optional_str(item, "action_type")
            state = _optional_str(item, "state") or "outcome_unknown"
            summary = str(item.get("summary") or "").strip()[:SHORT_TEXT_MAX]
            if not action_id or not action_type:
                continue
            actions.append(
                DispatchedActionNoteV1(
                    action_id=action_id,
                    action_type=action_type,
                    status=state,
                    summary=summary,
                )
            )
    prior_disposition_lit: Literal["not_started", "interrupted"] = (
        "interrupted" if prior_disposition == "interrupted" else "not_started"
    )
    raw_ledger = raw.get("ledger")
    ledger_snapshot: Optional[dict[str, Any]] = None
    if isinstance(raw_ledger, Mapping):
        from custom_messages.wire.models import LedgerSnapshot

        ledger_snapshot = LedgerSnapshot.model_validate(dict(raw_ledger)).model_dump(
            mode="json", exclude_none=True
        )
    return TaskRedispatchNoticeV1(
        handback_id=handback_id,
        prior_disposition=prior_disposition_lit,
        prior_worker_agent_id=prior_holder,
        interruption_count=max(0, int(raw.get("interruption_count", 0))),
        interrupted_at_utc=interrupted_at,
        dispatched_actions=tuple(actions),
        ledger_snapshot=ledger_snapshot,
    )


def build_delegated_task_request_body(
    *,
    task_id: str,
    target_kind: str,
    target_id: str,
    instructions: str,
    root_task_id: str,
    reply_target: str,
    reply_id: str,
    origin: str = "delegation",
    parent_task_id: Optional[str] = None,
    conversation_id: Optional[str] = None,
    follows_task_id: Optional[str] = None,
    objective_id: Optional[str] = None,
    time_zone: Optional[str] = None,
    delivery_ref: Optional[str] = None,
    delivery_mode: Optional[str] = None,
    topology: str = "hub_and_spoke",
    root_request_blob_ref: Optional[Mapping[str, Any]] = None,
    replied_message: Optional[RepliedMessage | Mapping[str, Any]] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    reassignment: Optional[TaskRedispatchNoticeV1] = None,
    decisions_ahead: Sequence[Mapping[str, Any]] = (),
    intent_version: Optional[int] = None,
    intent_text: Optional[str] = None,
    deadline_at: Optional[datetime | str] = None,
    deadline_rule: Optional[str] = None,
    expected_offline_until: Optional[datetime | str] = None,
    worker_handoff_packet: Optional[WorkerHandoffPacketV1 | Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``task.request`` body for named-agent or pool dispatch."""

    if target_kind not in {"agent", "pool"}:
        raise ValueError(f"Delegated task.request target_kind must be 'agent' or 'pool', got {target_kind!r}")
    if not target_id or not target_id.strip():
        raise ValueError("Delegated task.request requires non-empty target_id")
    if origin not in _VALID_ORIGINS:
        raise ValueError(f"Unsupported task.request origin {origin!r}")
    if reply_target not in {"agent", "edge"}:
        raise ValueError(f"Unsupported task.request reply_to target {reply_target!r}")
    if topology not in _VALID_TOPOLOGIES:
        raise ValueError(f"Unsupported task.request topology {topology!r}")

    work: dict[str, Any] = {
        "origin": origin,
        "reply_to": {"target": reply_target, "id": reply_id.strip()},
        "root_task_id": root_task_id.strip(),
        "topology": topology,
    }
    if parent_task_id and parent_task_id.strip():
        work["parent_task_id"] = parent_task_id.strip()
    if conversation_id and conversation_id.strip():
        work["conversation_id"] = conversation_id.strip()
    if follows_task_id and follows_task_id.strip():
        work["follows_task_id"] = follows_task_id.strip()
    if objective_id and objective_id.strip():
        work["objective_id"] = objective_id.strip()
    if time_zone and time_zone.strip():
        work["time_zone"] = time_zone.strip()
    if delivery_ref and delivery_ref.strip():
        work["delivery_ref"] = delivery_ref.strip()
    if delivery_mode and delivery_mode in _VALID_DELIVERY_MODES:
        work["delivery_mode"] = delivery_mode
    if root_request_blob_ref is not None:
        work["root_request"] = dict(root_request_blob_ref)
    if intent_text is not None and str(intent_text).strip():
        normalized_intent = normalize_intent_text(str(intent_text), max_chars=NOTE_TEXT_MAX)
        if normalized_intent:
            ver = max(0, int(intent_version)) if intent_version is not None and not isinstance(intent_version, bool) else 0
            work["intent"] = {"version": ver, "text": normalized_intent}
    if decisions_ahead:
        from custom_messages.decisions_ahead import validate_decisions_ahead

        validated_decisions = validate_decisions_ahead(
            list(decisions_ahead),
            sender_authorized=True,
        )
        if validated_decisions:
            work["decisions_ahead"] = [entry.to_wire_dict() for entry in validated_decisions]
    if deadline_at is not None:
        deadline_dt = (
            deadline_at.astimezone(timezone.utc)
            if isinstance(deadline_at, datetime)
            else parse_timestamp(str(deadline_at).strip())
        )
        resolved_rule = str(deadline_rule or AGENT_DEFAULTS.cutoff_deadline_action.value).strip()
        validated_deadline = WorkContextDeadline.model_validate(
            {"at": format_timestamp(deadline_dt), "rule": resolved_rule}
        )
        work["deadline"] = validated_deadline.model_dump(mode="json")
    if expected_offline_until is not None:
        offline_dt = (
            expected_offline_until.astimezone(timezone.utc)
            if isinstance(expected_offline_until, datetime)
            else parse_timestamp(str(expected_offline_until).strip())
        )
        work["expected_offline_until"] = format_timestamp(offline_dt)

    inline_instructions = str(instructions or "")
    if len(inline_instructions) > LONG_TEXT_MAX:
        # C05: Never silently truncate or upload oversized lead delegation instructions as
        # work.root_request; refuse loudly so callers pass large content by reference.
        if origin == "delegation" or root_request_blob_ref is None:
            raise ValueError(
                f"task.request instructions ({len(inline_instructions)} chars) exceed {LONG_TEXT_MAX}; "
                "pass large content by reference via attachment_ids (A<n>) or blob refs instead of inline instructions."
            )
        inline_instructions = inline_instructions[: LONG_TEXT_MAX - 64] + "\n...[full instructions in work.root_request]"
    if not inline_instructions.strip():
        inline_instructions = "Execute delegated task."

    body: dict[str, Any] = {
        "task_id": task_id.strip(),
        "target": {"kind": target_kind, "id": target_id.strip()},
        "work": work,
        "instructions": inline_instructions,
    }
    encoded_replied = encode_replied_message(replied_message)
    if encoded_replied is not None:
        body["replied_message"] = encoded_replied
    if attachments:
        body["attachments"] = [dict(item) for item in attachments[:MAX_LIST_ITEMS]]
    if reassignment is not None:
        body["reassignment"] = build_reassignment_body(reassignment)
    if worker_handoff_packet is not None:
        if origin == "person_request":
            raise ValueError("worker_handoff_packet is forbidden on person_request task.request frames.")
        encoded_packet = encode_worker_handoff_packet(worker_handoff_packet)
        if encoded_packet is not None:
            expected_root = work["root_task_id"]
            expected_parent = work.get("parent_task_id")
            if encoded_packet["root_task_id"] != expected_root:
                raise ValueError(
                    f"worker_handoff_packet.root_task_id {encoded_packet['root_task_id']!r} "
                    f"does not match work.root_task_id {expected_root!r}."
                )
            if not expected_parent or encoded_packet["parent_task_id"] != expected_parent:
                raise ValueError(
                    f"worker_handoff_packet.parent_task_id {encoded_packet['parent_task_id']!r} "
                    f"does not match work.parent_task_id {expected_parent!r}."
                )
            body["worker_handoff_packet"] = encoded_packet
    return body


def build_task_claimed_body(
    *,
    claim_id: str,
    task_id: str,
    parent_task_id: Optional[str] = None,
    recovered: bool = False,
) -> dict[str, Any]:
    """Build a schema-valid ``task.claimed`` body."""

    body: dict[str, Any] = {
        "claim_id": claim_id.strip(),
        "task_id": task_id.strip(),
        "recovered": bool(recovered),
    }
    if parent_task_id and parent_task_id.strip():
        body["parent_task_id"] = parent_task_id.strip()
    return body


@dataclass(frozen=True)
class DecodedTaskClaimed:
    claim_id: str
    task_id: str
    parent_task_id: Optional[str]
    recovered: bool
    claimant_agent_id: str
    claimant_runtime_id: str
    claimant_agent_type: Optional[str]


def decode_task_claimed(verified: VerifiedFrame) -> DecodedTaskClaimed:
    if not isinstance(verified.body, TaskClaimedBody):
        raise FrameRefused("invalid_body", "task.claimed body must be a TaskClaimedBody", at="/body")
    body = verified.body
    issuer_agent = verified.frame.issuer.agent
    if not isinstance(issuer_agent, str) or not issuer_agent.strip():
        raise FrameRefused("wrong_sender", "task.claimed requires an agent issuer", at="/issuer/agent")
    claimant_agent_type = verified.session.agent_type if verified.session is not None else None
    raw_parent = wire_optional(body.parent_task_id)
    return DecodedTaskClaimed(
        claim_id=body.claim_id,
        task_id=body.task_id,
        parent_task_id=raw_parent.strip() if isinstance(raw_parent, str) and raw_parent.strip() else None,
        recovered=bool(body.recovered),
        claimant_agent_id=issuer_agent.strip(),
        claimant_runtime_id=verified.frame.issuer.runtime,
        claimant_agent_type=claimant_agent_type,
    )


@dataclass(frozen=True)
class DecodedCustodyConfirmed:
    task_id: str
    custody_token: int
    sequence: int
    reason: str
    custody_window: dict[str, Any]
    authority_token: Any  # Optional verified AuthorityToken (from verified.authority.token)
    authority_token_record: Optional[AuthorityTokenRecord]
    authority_person_ref: Optional[str]
    authority_root_task_id: Optional[str]
    access_list: Optional[dict[str, Any]]


def decode_custody_confirmed(
    verified: VerifiedFrame,
    *,
    connection_class: str,
) -> DecodedCustodyConfirmed:
    """Decode and validate a ``team_services`` ``custody.confirmed`` frame."""

    _require_team_services_sender(verified, kind="custody.confirmed")
    if not isinstance(verified.body, CustodyConfirmedBody):
        raise FrameRefused("invalid_body", "custody.confirmed body must be a CustodyConfirmedBody", at="/body")
    body = verified.body
    window = validate_custody_window_for_connection_class(wire_dump(body.custody_window), connection_class)
    auth_token = verified.authority.token if verified.authority is not None else None
    raw_authority = verified.raw.get("authority") if verified.authority is not None else None
    authority_token_record = (
        AuthorityTokenRecord.model_validate(raw_authority)
        if isinstance(raw_authority, Mapping)
        else None
    )
    person_ref: Optional[str] = None
    root_task_id: Optional[str] = None
    if auth_token is not None:
        raw_person = getattr(auth_token, "person", None)
        if isinstance(raw_person, str) and raw_person.strip():
            person_ref = raw_person.strip()
        bound_to = getattr(auth_token, "bound_to", None)
        if getattr(bound_to, "type", None) == "root_task":
            raw_root = getattr(bound_to, "id", None)
            if isinstance(raw_root, str) and raw_root.strip():
                root_task_id = raw_root.strip()
    raw_access_list = wire_optional(body.access_list)
    return DecodedCustodyConfirmed(
        task_id=body.task_id,
        custody_token=int(body.custody_token),
        sequence=int(body.sequence),
        reason=body.reason,
        custody_window=window,
        authority_token=auth_token,
        authority_token_record=authority_token_record,
        authority_person_ref=person_ref,
        authority_root_task_id=root_task_id,
        access_list=wire_dump(raw_access_list) if raw_access_list is not None else None,
    )


@dataclass(frozen=True)
class DecodedCustodyMoved:
    task_id: str
    custody_token: int
    sequence: int
    reason: str


def decode_custody_moved(verified: VerifiedFrame) -> DecodedCustodyMoved:
    """Decode and validate a ``team_services`` ``custody.moved`` frame."""

    _require_team_services_sender(verified, kind="custody.moved")
    if not isinstance(verified.body, CustodyMovedBody):
        raise FrameRefused("invalid_body", "custody.moved body must be a CustodyMovedBody", at="/body")
    body = verified.body
    return DecodedCustodyMoved(
        task_id=body.task_id,
        custody_token=int(body.custody_token),
        sequence=int(body.sequence),
        reason=body.reason,
    )


def build_task_handback_body(
    *,
    handback_id: str,
    task_id: str,
    disposition: str,
    launch_id: str,
    reason: str,
    custody_token: Optional[int] = None,
    interrupted_at: Optional[datetime] = None,
    scheduler_errors: Sequence[str] = (),
    actions: Sequence[DispatchedActionNoteV1 | Mapping[str, Any]] = (),
    ledger: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a schema-valid ``task.handback`` body (omitting ``custody_token`` only for unconfirmed ``not_started``)."""

    if disposition not in {"not_started", "interrupted"}:
        raise ValueError(f"Unsupported task.handback disposition: {disposition!r}")
    if disposition == "interrupted" and (custody_token is None or int(custody_token) < 1):
        raise ValueError("interrupted task.handback requires custody_token >= 1")
    encoded_actions: list[dict[str, Any]] = []
    for item in actions[:MAX_HELD_ACTIONS]:
        encoded = _encode_held_action(item)
        if encoded is not None:
            encoded_actions.append(encoded)
    body: dict[str, Any] = {
        "handback_id": handback_id.strip(),
        "task_id": task_id.strip(),
        "disposition": disposition,
        "launch_id": launch_id.strip(),
        "reason": (reason.strip() or "handback")[:SHORT_TEXT_MAX],
        "actions": encoded_actions,
    }
    if custody_token is not None:
        if int(custody_token) < 1:
            raise ValueError("task.handback custody_token must be >= 1 when present")
        body["custody_token"] = int(custody_token)
    if interrupted_at is not None:
        body["interrupted_at"] = format_timestamp(interrupted_at.astimezone(timezone.utc))
    cleaned_errors = [str(err).strip()[:SHORT_TEXT_MAX] for err in scheduler_errors if str(err).strip()]
    if cleaned_errors:
        body["scheduler_errors"] = cleaned_errors[:MAX_SCHEDULER_ERRORS]
    if isinstance(ledger, Mapping) and ledger:
        from custom_messages.wire.models import LedgerSnapshot

        validated_ledger = LedgerSnapshot.model_validate(dict(ledger))
        body["ledger"] = validated_ledger.model_dump(mode="json", exclude_none=True)
    return body


@dataclass(frozen=True)
class DecodedTaskHandback:
    handback_id: str
    task_id: str
    disposition: str
    custody_token: Optional[int]
    launch_id: str
    reason: str
    interrupted_at: Optional[datetime]
    scheduler_errors: tuple[str, ...]
    actions: tuple[DispatchedActionNoteV1, ...]
    sender_agent_id: str
    sender_runtime_id: str
    sender_agent_type: Optional[str] = None
    ledger: Optional[dict[str, Any]] = None


def decode_task_handback(verified: VerifiedFrame) -> DecodedTaskHandback:
    if not isinstance(verified.body, TaskHandbackBody):
        raise FrameRefused("invalid_body", "task.handback body must be a TaskHandbackBody", at="/body")
    body = verified.body
    issuer_agent = verified.frame.issuer.agent
    if not isinstance(issuer_agent, str) or not issuer_agent.strip():
        raise FrameRefused("wrong_sender", "task.handback requires an agent issuer", at="/issuer/agent")
    raw_token = wire_optional(body.custody_token)
    token = int(raw_token) if isinstance(raw_token, int) and not isinstance(raw_token, bool) else None
    raw_interrupted = wire_optional(body.interrupted_at)
    interrupted_at = (
        parse_timestamp(str(raw_interrupted))
        if isinstance(raw_interrupted, str) and raw_interrupted.strip()
        else None
    )
    raw_errors = wire_optional(body.scheduler_errors)
    errors = tuple(str(item) for item in raw_errors if isinstance(item, str) and item.strip()) if raw_errors else ()
    actions: list[DispatchedActionNoteV1] = []
    for item in body.actions[:MAX_HELD_ACTIONS]:
        action_id = item.action_id.strip()
        action_type = item.action_type.strip()
        if not action_id or not action_type:
            continue
        actions.append(
            DispatchedActionNoteV1(
                action_id=action_id,
                action_type=action_type,
                status=item.state.strip() or "outcome_unknown",
                summary=str(wire_optional(item.summary, "") or "").strip()[:SHORT_TEXT_MAX],
            )
        )
    sender_agent_type = verified.session.agent_type if verified.session is not None else None
    raw_ledger = wire_optional(body.ledger)
    decoded_ledger: Optional[dict[str, Any]] = wire_dump(raw_ledger) if raw_ledger is not None else None
    return DecodedTaskHandback(
        handback_id=body.handback_id,
        task_id=body.task_id,
        disposition=body.disposition,
        custody_token=token,
        launch_id=body.launch_id,
        reason=body.reason,
        interrupted_at=interrupted_at,
        scheduler_errors=errors,
        actions=tuple(actions),
        sender_agent_id=issuer_agent.strip(),
        sender_runtime_id=verified.frame.issuer.runtime,
        sender_agent_type=sender_agent_type,
        ledger=decoded_ledger,
    )


@dataclass(frozen=True)
class DecodedDelegatedTaskResult:
    envelope: MessageEnvelope
    task_id: str
    outcome_state: str
    progress_state: ProgressState
    custody_token: Optional[int]
    sender_agent_id: str
    sender_runtime_id: str
    answer_text_file: Optional[dict[str, Any]]
    artifact_refs: tuple[dict[str, Any], ...]
    intent_version: Optional[int] = None
    steering_seen: Optional[str] = None
    coordination: tuple[dict[str, Any], ...] = ()


def decode_task_result_body_to_envelope(
    body: TaskResultBody,
    *,
    message_id: str,
    idempotency_key: str,
    sender_agent_id: str,
    sender_runtime_id: str,
    receiver_agent_id: str,
    issued_at: Any,
    answer_text_override: Optional[str] = None,
    attachments: Sequence[UserTaskAttachment] = (),
) -> DecodedDelegatedTaskResult:
    """Decode a validated ``task.result`` wire body into an internal ``Task(RESPONSE)`` envelope (shared with C34)."""

    outcome = body.outcome
    outcome_state = str(outcome.state or "")
    progress_state = _VALID_OUTCOME_TO_PROGRESS.get(outcome_state)
    if progress_state is None:
        raise FrameRefused("invalid_body", f"unsupported task.result state {outcome_state!r}", at="/body/outcome/state")

    task_id = body.task_id
    raw_token = wire_optional(getattr(outcome, "custody_token", MISSING))
    custody_token = int(raw_token) if isinstance(raw_token, int) and not isinstance(raw_token, bool) else None
    raw_summary = wire_optional(body.summary)
    summary_str = raw_summary.strip() if isinstance(raw_summary, str) and raw_summary.strip() else None
    answer_text_file: Optional[dict[str, Any]] = None
    answer_text = ""
    errors: Optional[list[str]] = None
    task_failure: Optional[TaskFailureV1] = None

    if outcome_state in {"completed", "partial"}:
        ans = wire_optional(getattr(outcome, "answer", MISSING))
        if isinstance(ans, AnswerFile):
            answer_text_file = wire_dump(ans.text_file)
            answer_text = answer_text_override if answer_text_override is not None else (summary_str or "")
        elif isinstance(ans, AnswerText):
            answer_text = answer_text_override if answer_text_override is not None else str(ans.text or "")
        elif answer_text_override is not None:
            answer_text = answer_text_override
        if outcome_state == "partial":
            raw_missing = wire_optional(getattr(outcome, "missing", MISSING))
            missing_text = raw_missing.strip() if isinstance(raw_missing, str) and raw_missing.strip() else None
            if missing_text:
                errors = [missing_text]
    elif outcome_state == "failed":
        failure = wire_optional(getattr(outcome, "failure", MISSING))
        if failure is not None:
            raw_cat_v = wire_optional(getattr(failure, "category", MISSING))
            raw_cat = raw_cat_v.strip() if isinstance(raw_cat_v, str) and raw_cat_v.strip() else None
            if raw_cat in {cat.value for cat in TaskFailureCategory}:
                raw_status = wire_optional(getattr(failure, "status_code", MISSING))
                raw_attempts = wire_optional(getattr(failure, "attempts", MISSING))
                raw_provider = wire_optional(getattr(failure, "provider", MISSING))
                raw_model = wire_optional(getattr(failure, "model_id", MISSING))
                task_failure = TaskFailureV1(
                    category=TaskFailureCategory(raw_cat),
                    provider=raw_provider.strip() if isinstance(raw_provider, str) and raw_provider.strip() else None,
                    model_id=raw_model.strip() if isinstance(raw_model, str) and raw_model.strip() else None,
                    status_code=(
                        int(raw_status)
                        if isinstance(raw_status, int) and not isinstance(raw_status, bool)
                        else None
                    ),
                    attempts=(
                        int(raw_attempts)
                        if isinstance(raw_attempts, int) and not isinstance(raw_attempts, bool)
                        else None
                    ),
                )
            raw_msg = wire_optional(getattr(failure, "message", MISSING))
            failure_text = (
                (raw_msg.strip() if isinstance(raw_msg, str) and raw_msg.strip() else None)
                or raw_cat
                or "Task failed."
            )
        else:
            failure_text = "Task failed."
        answer_text = answer_text_override if answer_text_override is not None else failure_text
        errors = [failure_text]
    elif outcome_state == "cancelled":
        raw_reason = wire_optional(getattr(outcome, "reason", MISSING))
        cancel_text = (raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None) or "Task cancelled."
        answer_text = answer_text_override if answer_text_override is not None else cancel_text
        errors = [cancel_text]
    elif outcome_state == "paused":
        raw_detail = wire_optional(getattr(outcome, "detail", MISSING))
        raw_trigger = wire_optional(getattr(outcome, "trigger", MISSING))
        paused_text = (
            (raw_detail.strip() if isinstance(raw_detail, str) and raw_detail.strip() else None)
            or (raw_trigger.strip() if isinstance(raw_trigger, str) and raw_trigger.strip() else None)
            or "Task paused."
        )
        answer_text = answer_text_override if answer_text_override is not None else paused_text
    elif outcome_state == "yielded":
        raw_reason = wire_optional(getattr(outcome, "reason", MISSING))
        yielded_text = (
            (raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None)
            or summary_str
            or "Task yielded."
        )
        answer_text = answer_text_override if answer_text_override is not None else yielded_text
    elif outcome_state == "rejected":
        raw_detail = wire_optional(getattr(outcome, "detail", MISSING))
        raw_reason = wire_optional(getattr(outcome, "reason", MISSING))
        rejected_text = (
            (raw_detail.strip() if isinstance(raw_detail, str) and raw_detail.strip() else None)
            or (raw_reason.strip() if isinstance(raw_reason, str) and raw_reason.strip() else None)
            or "Task rejected."
        )
        answer_text = answer_text_override if answer_text_override is not None else rejected_text
        errors = [rejected_text]

    raw_artifacts = wire_optional(getattr(outcome, "artifacts", MISSING))
    artifact_refs = tuple(wire_dump(item) for item in raw_artifacts) if raw_artifacts is not None else ()
    decoded_attachments = list(attachments) if attachments else decode_protocol1_attachments(artifact_refs)

    raw_coordination = wire_optional(body.coordination)
    decoded_coordination = tuple(wire_dump(item) for item in raw_coordination) if raw_coordination is not None else ()
    sender_id = sender_agent_id or sender_runtime_id
    timestamp = issued_at if isinstance(issued_at, str) else format_timestamp(issued_at)

    decoded_history: list[TaskHistoryEntry] = []
    if decoded_coordination:
        from ua_kernel.shared_work_text import (
            SUBTASK_COORDINATION_SUMMARY_EVENT,
            render_coordination_events_line,
        )

        coord_line = render_coordination_events_line(decoded_coordination)
        if coord_line:
            decoded_history.append(
                TaskHistoryEntry(
                    timestamp=timestamp,
                    entry_type=TaskHistoryType.SUBTASK_EVENT,
                    importance=TaskHistoryImportance.HIGH,
                    summary=f"Coordination: {coord_line}",
                    details={
                        "event": SUBTASK_COORDINATION_SUMMARY_EVENT,
                        "coordination": list(decoded_coordination),
                    },
                )
            )

    raw_conv = wire_optional(body.conversation_id)
    conv_str = raw_conv.strip() if isinstance(raw_conv, str) and raw_conv.strip() else None
    task = Task(
        task_id=task_id,
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(progress_state, timestamp)],
        answer=TaskAnswer(answer=answer_text, summary=summary_str or ""),
        errors=errors,
        failure=task_failure,
        attachments=decoded_attachments,
        execution_history=decoded_history,
    )
    envelope = MessageEnvelope(
        msg_content=task,
        msg_header=MessageHeader(
            message_id=message_id,
            idempotency_key=idempotency_key,
            from_agent_id=sender_id,
            to_routing_path=receiver_agent_id,
            agent_signature="",
            verified_issuer_kind="agent",
        ),
        msg_meta=MessageMeta(
            from_agent_name=sender_id,
            conversation_id=conv_str,
            requester_type=RequesterType.AGENT_REQUESTER,
            is_response_requested=False,
        ),
    )
    raw_intent_ver = wire_optional(body.intent_version)
    decoded_intent_version = (
        int(raw_intent_ver)
        if isinstance(raw_intent_ver, int) and not isinstance(raw_intent_ver, bool) and raw_intent_ver >= 0
        else None
    )
    raw_steer_seen = wire_optional(body.steering_seen)
    return DecodedDelegatedTaskResult(
        envelope=envelope,
        task_id=task_id,
        outcome_state=outcome_state,
        progress_state=progress_state,
        custody_token=custody_token,
        sender_agent_id=sender_agent_id,
        sender_runtime_id=sender_runtime_id,
        answer_text_file=answer_text_file,
        artifact_refs=artifact_refs,
        intent_version=decoded_intent_version,
        steering_seen=raw_steer_seen.strip() if isinstance(raw_steer_seen, str) and raw_steer_seen.strip() else None,
        coordination=decoded_coordination,
    )


def decode_delegated_task_result(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    answer_text_override: Optional[str] = None,
    attachments: Sequence[UserTaskAttachment] = (),
) -> DecodedDelegatedTaskResult:
    """Decode a worker ``task.result`` frame into an internal ``Task(RESPONSE)`` envelope."""

    if not isinstance(verified.body, TaskResultBody):
        raise FrameRefused("invalid_body", "task.result body must be a TaskResultBody", at="/body")
    issuer_agent = verified.frame.issuer.agent
    sender_agent_id = issuer_agent.strip() if isinstance(issuer_agent, str) and issuer_agent.strip() else ""
    return decode_task_result_body_to_envelope(
        verified.body,
        message_id=verified.frame.message_id,
        idempotency_key=verified.frame.idempotency_key,
        sender_agent_id=sender_agent_id,
        sender_runtime_id=verified.frame.issuer.runtime,
        receiver_agent_id=receiver_agent_id,
        issued_at=verified.frame.issued_at,
        answer_text_override=answer_text_override,
        attachments=attachments,
    )


def build_lessons_report_body(
    report: AfterActionReport,
    *,
    task_id: Optional[str] = None,
    sequence: int = 1,
) -> dict[str, Any]:
    """Encode an internal ``AfterActionReport`` into a protocol 1 ``task.report`` (``lessons``) body."""

    resolved_task_id = (task_id or report.source_task_id or "").strip()
    if not resolved_task_id:
        raise ValueError("lessons task.report requires task_id or report.source_task_id")
    raw_imp = (
        report.recommended_importance.value
        if isinstance(report.recommended_importance, TaskHistoryImportance)
        else str(report.recommended_importance or "normal")
    ).lower()
    importance = raw_imp if raw_imp in _VALID_IMPORTANCE else "normal"
    durable = [str(item).strip()[:NOTE_TEXT_MAX] for item in report.durable_context_candidates if str(item).strip()]
    risks = [str(item).strip()[:NOTE_TEXT_MAX] for item in report.risks_or_followups if str(item).strip()]
    evidence = [str(item).strip()[:EVIDENCE_ITEM_MAX] for item in report.evidence_refs if str(item).strip()]
    summary = (report.summary or "").strip()[:LONG_TEXT_MAX] or "After-action report."
    return {
        "report_id": report.report_id.strip(),
        "task_id": resolved_task_id,
        "sequence": max(1, int(sequence)),
        "for_person": False,
        "summary": summary,
        "kind": {
            "type": "lessons",
            "durable_context": durable[:MAX_LIST_ITEMS],
            "risks_or_followups": risks[:MAX_LIST_ITEMS],
            "evidence": evidence[:MAX_LIST_ITEMS],
            "importance": importance,
        },
    }


def build_worker_result_report_body(
    *,
    report_id: str,
    task_id: str,
    summary: str,
    text: str,
    sequence: int = 1,
    attachments: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Encode a worker ``worker_result`` escalation into a protocol 1 ``task.report`` body."""

    kind_obj: dict[str, Any] = {
        "type": "worker_result",
        "text": (text or summary or "Worker result report.").strip()[:LONG_TEXT_MAX],
    }
    if attachments:
        kind_obj["attachments"] = [dict(item) for item in attachments[:MAX_LIST_ITEMS]]
    return {
        "report_id": report_id.strip(),
        "task_id": task_id.strip(),
        "sequence": max(1, int(sequence)),
        "for_person": True,
        "summary": (summary or text or "Worker result report.").strip()[:LONG_TEXT_MAX],
        "kind": kind_obj,
    }


@dataclass(frozen=True)
class DecodedTaskReport:
    report_id: str
    task_id: str
    sequence: int
    for_person: bool
    summary: str
    kind_type: str
    sender_agent_id: str
    sender_runtime_id: str
    sender_agent_type: Optional[str]
    lessons_envelope: Optional[MessageEnvelope] = None
    worker_result_text: Optional[str] = None
    attachment_refs: tuple[dict[str, Any], ...] = ()
    decoded_attachments: tuple[UserTaskAttachment, ...] = ()
    notice_urgency: Optional[str] = None


def decode_task_report(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
    attachments: Sequence[UserTaskAttachment] = (),
) -> DecodedTaskReport:
    """Decode a protocol 1 ``task.report`` (``lessons``, ``worker_result``, or ``notice``)."""

    if not isinstance(verified.body, TaskReportBody):
        raise FrameRefused("invalid_body", "task.report body must be a TaskReportBody", at="/body")
    body = verified.body
    kind = body.kind
    kind_type = str(kind.type or "")
    issuer_agent = verified.frame.issuer.agent
    sender_agent_id = issuer_agent.strip() if isinstance(issuer_agent, str) and issuer_agent.strip() else ""
    sender_agent_type = verified.session.agent_type if verified.session is not None else None

    report_id = body.report_id
    task_id = body.task_id
    sequence = int(body.sequence)
    for_person = bool(body.for_person)
    summary = body.summary

    if kind_type == "lessons":
        raw_imp = str(wire_optional(getattr(kind, "importance", MISSING), "normal") or "normal").lower()
        try:
            imp = TaskHistoryImportance(raw_imp)
        except ValueError:
            imp = TaskHistoryImportance.NORMAL
        aar = AfterActionReport(
            report_id=report_id,
            source_task_id=task_id,
            source_agent_id=sender_agent_id or verified.frame.issuer.runtime,
            source_agent_name=sender_agent_id or verified.frame.issuer.runtime,
            source_named_agent_type=sender_agent_type,
            summary=summary,
            durable_context_candidates=[str(x) for x in (wire_optional(getattr(kind, "durable_context", MISSING), ()) or ())],
            risks_or_followups=[str(x) for x in (wire_optional(getattr(kind, "risks_or_followups", MISSING), ()) or ())],
            evidence_refs=[str(x) for x in (wire_optional(getattr(kind, "evidence", MISSING), ()) or ())],
            recommended_importance=imp,
        )
        envelope = MessageEnvelope(
            msg_content=aar,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=sender_agent_id or verified.frame.issuer.runtime,
                to_routing_path=receiver_agent_id,
                timestamp=verified.frame.issued_at,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=MessageMeta(
                from_agent_name=sender_agent_id or verified.frame.issuer.runtime,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=False,
            ),
        )
        return DecodedTaskReport(
            report_id=report_id,
            task_id=task_id,
            sequence=sequence,
            for_person=for_person,
            summary=summary,
            kind_type="lessons",
            sender_agent_id=sender_agent_id,
            sender_runtime_id=verified.frame.issuer.runtime,
            sender_agent_type=sender_agent_type,
            lessons_envelope=envelope,
        )

    if kind_type in {"worker_result", "notice"}:
        raw_atts = wire_optional(getattr(kind, "attachments", MISSING))
        att_refs = tuple(wire_dump(item) for item in raw_atts) if raw_atts is not None else ()
        decoded_atts = tuple(attachments) if attachments else tuple(decode_protocol1_attachments(att_refs))
        raw_urgency = wire_optional(getattr(kind, "urgency", MISSING)) if kind_type == "notice" else None
        return DecodedTaskReport(
            report_id=report_id,
            task_id=task_id,
            sequence=sequence,
            for_person=for_person,
            summary=summary,
            kind_type=kind_type,
            sender_agent_id=sender_agent_id,
            sender_runtime_id=verified.frame.issuer.runtime,
            sender_agent_type=sender_agent_type,
            worker_result_text=str(wire_optional(getattr(kind, "text", MISSING), "") or ""),
            attachment_refs=att_refs,
            decoded_attachments=decoded_atts,
            notice_urgency=raw_urgency.strip() if isinstance(raw_urgency, str) and raw_urgency.strip() else None,
        )

    return DecodedTaskReport(
        report_id=report_id,
        task_id=task_id,
        sequence=sequence,
        for_person=for_person,
        summary=summary,
        kind_type=kind_type,
        sender_agent_id=sender_agent_id,
        sender_runtime_id=verified.frame.issuer.runtime,
        sender_agent_type=sender_agent_type,
    )


def _encode_escalation_choices(choices: Sequence[TaskQueryChoiceOption]) -> list[dict[str, Any]]:
    encoded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, opt in enumerate(choices[:MAX_LIST_ITEMS]):
        cid = _sanitize_choice_id(opt.option_id, idx)
        label = (opt.label or "").strip()[:200]
        if not label or cid in seen:
            continue
        seen.add(cid)
        item: dict[str, Any] = {
            "choice_id": cid,
            "label": label,
            "recommended": bool(opt.recommended),
        }
        if opt.description and opt.description.strip():
            item["description"] = opt.description.strip()[:1000]
        encoded.append(item)
    return encoded


MODEL_ALLOWED_ESCALATION_PURPOSE_TYPES = frozenset(
    {"input", "scope", "budget", "coordination", "help", "outside_help"}
)


def build_escalation_task_question_body(
    *,
    question_id: str,
    task_id: str,
    text: str,
    escalation: ManagerEscalationContext,
    sequence: int = 1,
) -> dict[str, Any]:
    """Encode a blocking worker ``ManagerEscalationContext`` into a protocol 1 ``task.question`` body (F7, C49)."""

    from custom_agents.worker_mediation import build_worker_need_question_body

    esc_type = escalation.escalation_type
    purpose: dict[str, Any]
    explicit_purpose_type = str(getattr(escalation, "question_purpose_type", None) or "").strip()
    purpose_details = (
        dict(getattr(escalation, "question_purpose_details", None) or {})
        if isinstance(getattr(escalation, "question_purpose_details", None), Mapping)
        else {}
    )
    target_specialist = (escalation.target_specialist_type or "").strip()
    allow_free_text = (
        bool(escalation.allow_free_text)
        if getattr(escalation, "allow_free_text", None) is not None
        else True
    )
    if explicit_purpose_type:
        if "type" in purpose_details:
            raise ValueError(
                "question_purpose_details must not contain a 'type' key; set question_purpose_type instead."
            )
        if explicit_purpose_type not in MODEL_ALLOWED_ESCALATION_PURPOSE_TYPES:
            raise ValueError(
                f"Unsupported escalation question_purpose_type {explicit_purpose_type!r}; "
                f"allowed worker need types: {sorted(MODEL_ALLOWED_ESCALATION_PURPOSE_TYPES)}."
            )
        purpose = {**purpose_details, "type": explicit_purpose_type}
        if explicit_purpose_type == "input":
            purpose.setdefault("allow_free_text", allow_free_text)
            encoded_choices = _encode_escalation_choices(escalation.choices)
            if encoded_choices and "choices" not in purpose:
                purpose["choices"] = encoded_choices
                if escalation.choice_mode in {"single", "multiple"} and "choice_mode" not in purpose:
                    purpose["choice_mode"] = escalation.choice_mode
    elif esc_type == "needs_specialist_support" and target_specialist:
        purpose = {
            "type": "help",
            "agent_type": target_specialist,
        }
    elif esc_type == "manager_review":
        proposal = (text or "Manager review requested.").strip()[:NOTE_TEXT_MAX]
        purpose = {"type": "scope", "proposal": proposal}
        changes: list[dict[str, str]] = []
        for entry in escalation.proposed_config_changes[:MAX_LIST_ITEMS]:
            if not isinstance(entry, Mapping):
                continue
            name = str(entry.get("name") or entry.get("key") or entry.get("setting") or "").strip()
            raw_val = entry.get("value")
            val = str(raw_val if raw_val is not None else entry).strip()
            if name and val:
                changes.append(
                    {
                        "name": name[:PROPOSED_CHANGE_NAME_MAX],
                        "value": val[:PROPOSED_CHANGE_VALUE_MAX],
                    }
                )
        if changes:
            purpose["proposed_changes"] = changes
    else:
        encoded_choices = _encode_escalation_choices(escalation.choices)
        purpose = {"type": "input", "allow_free_text": allow_free_text}
        if encoded_choices:
            purpose["choices"] = encoded_choices
            if escalation.choice_mode in {"single", "multiple"}:
                purpose["choice_mode"] = escalation.choice_mode

    explicit_can_answer = str(getattr(escalation, "can_answer", None) or "").strip()
    if explicit_can_answer in {"person", "lead"}:
        resolved_can_answer = explicit_can_answer
    elif esc_type == "needs_user_input":
        resolved_can_answer = "person"
    else:
        resolved_can_answer = "lead"

    final_purpose_type = str(purpose.get("type") or "").strip()
    if final_purpose_type not in MODEL_ALLOWED_ESCALATION_PURPOSE_TYPES:
        raise ValueError(
            f"Unsupported escalation purpose type {final_purpose_type!r}; "
            f"allowed worker need types: {sorted(MODEL_ALLOWED_ESCALATION_PURPOSE_TYPES)}."
        )

    return build_worker_need_question_body(
        question_id=question_id.strip(),
        task_id=task_id.strip(),
        sequence=max(1, int(sequence)),
        text=(text or "Worker requires manager guidance.").strip()[:LONG_TEXT_MAX],
        can_answer=resolved_can_answer,
        purpose=purpose,
    )


def build_setup_task_question_body(
    request: SecureCredentialCollectionRequest | SignupAutomationRequest,
    *,
    task_id: str,
    sequence: int = 1,
) -> dict[str, Any]:
    """Encode a worker credential or signup request routed to the lead as ``task.question`` (``purpose.type='setup'``)."""

    if isinstance(request, SecureCredentialCollectionRequest):
        question_id = request.credential_request_id
        service = (request.service_name or request.credential_key or "service").strip()[:200]
        need = (request.purpose or f"Credential {request.credential_key} required for {service}.").strip()[:NOTE_TEXT_MAX]
        text = (
            f"Worker requires credential setup for {service} (key: {request.credential_key}, flow: {request.flow}). "
            f"Purpose: {need}"
        ).strip()[:LONG_TEXT_MAX]
    else:
        question_id = request.signup_request_id
        service = (request.service_name or request.credential_key or "service").strip()[:200]
        need = f"Account signup at {request.signup_url} (key: {request.credential_key}).".strip()[:NOTE_TEXT_MAX]
        text = f"Worker requires signup setup for {service} at {request.signup_url} (key: {request.credential_key})."[:LONG_TEXT_MAX]
    return {
        "question_id": question_id.strip(),
        "task_id": task_id.strip(),
        "sequence": max(1, int(sequence)),
        "text": text,
        "can_answer": "lead",
        "purpose": {
            "type": "setup",
            "service": service,
            "need": need,
        },
    }


@dataclass(frozen=True)
class DecodedAgentTaskQuestion:
    question_id: str
    task_id: str
    sequence: int
    text: str
    can_answer: str
    purpose_type: str
    purpose: dict[str, Any]
    sender_agent_id: str
    sender_runtime_id: str
    sender_agent_type: Optional[str]
    relays_question_id: Optional[str]
    task_query_envelope: Optional[MessageEnvelope] = None
    escalation_context: Optional[ManagerEscalationContext] = None
    setup_service: Optional[str] = None
    setup_need: Optional[str] = None
    deadline: Optional[str] = None
    assumption: Optional[dict[str, Any]] = None
    peer_edge: Optional[dict[str, Any]] = None


def sanitize_wire_peer_edge(
    peer_edge: Mapping[str, Any],
    *,
    swap_endpoints: bool = False,
) -> dict[str, Any]:
    """Return a schema-valid Protocol 1.3 ``peer_edge`` dict, optionally swapping sender/target types for replies."""

    root_task_id = str(peer_edge.get("root_task_id") or "").strip()
    topology = str(peer_edge.get("topology") or "").strip()
    sender_type = str(peer_edge.get("sender_agent_type") or "").strip()
    target_type = str(peer_edge.get("target_agent_type") or "").strip()
    if swap_endpoints:
        sender_type, target_type = target_type, sender_type
    cleaned: dict[str, Any] = {
        "root_task_id": root_task_id,
        "topology": topology,
        "sender_agent_type": sender_type,
        "target_agent_type": target_type,
    }
    raw_refs = peer_edge.get("finding_refs")
    if isinstance(raw_refs, Sequence) and not isinstance(raw_refs, (str, bytes)):
        refs = [dict(item) for item in raw_refs if isinstance(item, Mapping)]
        if refs:
            cleaned["finding_refs"] = refs[:MAX_LIST_ITEMS]
    return cleaned


_TRUSTED_PEER_QUESTION_CACHE_LOCK = threading.Lock()
_TRUSTED_PEER_QUESTION_CACHE: OrderedDict[tuple[str, str, str], dict[str, Any]] = OrderedDict()
_MAX_TRUSTED_PEER_QUESTION_CACHE = 512
_PRESERVED_PEER_QUESTION_STATE_KEYS = (
    "state",
    "turn_retry_attempts",
    "last_turn_retry_error",
    "last_turn_retry_at",
    "next_turn_retry_at",
    "answer_text",
    "answered_at",
    "closed_reason",
    "closed_at",
)


def _trusted_peer_cache_key(agent: Any, question_id: str) -> tuple[str, str, str]:
    task_manager = getattr(agent, "task_manager", None)
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    return (team_id, agent_id, str(question_id or "").strip())


def clear_trusted_peer_question_cache_for_agent(agent: Any) -> None:
    """Clear in-memory cached peer-question metadata for ``agent`` (used in restart tests)."""

    task_manager = getattr(agent, "task_manager", None)
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
        for key in [k for k in _TRUSTED_PEER_QUESTION_CACHE if k[0] == team_id and k[1] == agent_id]:
            _TRUSTED_PEER_QUESTION_CACHE.pop(key, None)


def build_trusted_peer_question_metadata_and_ledger_changes(
    *,
    question_id: str,
    root_task_id: str,
    asking_task_id: str,
    sender_agent_id: str,
    peer_edge: Mapping[str, Any],
    purpose_type: str = "input",
    question_text: str = "",
    local_task_id: Optional[str] = None,
) -> tuple[dict[str, Any], Any]:
    """Build verified peer-question metadata and its atomic ``WorkLedgerChanges`` label allocation."""

    from storage.work_ledger_sql import (
        LABEL_KIND_QUESTION,
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
    )

    clean_qid = str(question_id or "").strip()
    clean_root = str(root_task_id or "").strip()
    clean_local = str(local_task_id or "").strip() or None
    label_task_id = clean_local or clean_root
    wire_edge = sanitize_wire_peer_edge(peer_edge, swap_endpoints=False)
    record: dict[str, Any] = {
        "trusted_peer_question": True,
        "question_id": clean_qid,
        "root_task_id": clean_root,
        "local_task_id": clean_local,
        "label_task_id": label_task_id,
        "asking_task_id": str(asking_task_id or "").strip(),
        "sender_agent_id": str(sender_agent_id or "").strip(),
        "purpose_type": str(purpose_type or "input").strip() or "input",
        "question_text": str(question_text or "").strip()[:300],
        "peer_edge": wire_edge,
    }
    changes: Any = None
    if clean_qid and label_task_id:
        changes = WorkLedgerChanges(
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id=label_task_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=clean_qid,
                    state="open",
                    summary=record["question_text"] or f"Peer question {clean_qid}",
                    metadata=record,
                ),
            )
        )
    return record, changes


def cache_trusted_peer_question_metadata(
    agent: Any,
    record: Mapping[str, Any],
) -> None:
    """Update the in-memory trusted peer-question cache while preserving retry/answer/closed state keys."""

    clean_qid = str(record.get("question_id") or "").strip()
    if not clean_qid:
        return
    cache_key = _trusted_peer_cache_key(agent, clean_qid)
    with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
        existing_cached = _TRUSTED_PEER_QUESTION_CACHE.get(cache_key)
        merged_cached = dict(record)
        if isinstance(existing_cached, Mapping):
            for key in _PRESERVED_PEER_QUESTION_STATE_KEYS:
                if key in existing_cached:
                    merged_cached[key] = existing_cached[key]
        _TRUSTED_PEER_QUESTION_CACHE[cache_key] = merged_cached
        _TRUSTED_PEER_QUESTION_CACHE.move_to_end(cache_key)
        while len(_TRUSTED_PEER_QUESTION_CACHE) > _MAX_TRUSTED_PEER_QUESTION_CACHE:
            _TRUSTED_PEER_QUESTION_CACHE.popitem(last=False)


def persist_trusted_peer_question_metadata(
    agent: Any,
    *,
    question_id: str,
    root_task_id: str,
    asking_task_id: str,
    sender_agent_id: str,
    peer_edge: Mapping[str, Any],
    purpose_type: str = "input",
    question_text: str = "",
    local_task_id: Optional[str] = None,
) -> dict[str, Any]:
    """Durably persist verified inbound peer-question metadata without writing fake root intent."""

    record, _changes = build_trusted_peer_question_metadata_and_ledger_changes(
        question_id=question_id,
        root_task_id=root_task_id,
        asking_task_id=asking_task_id,
        sender_agent_id=sender_agent_id,
        peer_edge=peer_edge,
        purpose_type=purpose_type,
        question_text=question_text,
        local_task_id=local_task_id,
    )
    clean_qid = str(record["question_id"])
    label_task_id = str(record["label_task_id"] or "")
    cache_trusted_peer_question_metadata(agent, record)

    task_manager = getattr(agent, "task_manager", None)
    runtime_store = getattr(task_manager, "runtime_state_store", None) if task_manager is not None else None
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    if (
        clean_qid
        and label_task_id
        and team_id
        and agent_id
        and runtime_store is not None
        and callable(getattr(runtime_store, "apply_work_ledger_changes", None))
    ):
        try:
            from custom_agents.work_ledger import WorkLedger
            from storage.work_ledger_sql import LABEL_KIND_QUESTION

            ledger = WorkLedger(repository=runtime_store, team_id=team_id, owner_agent_id=agent_id)
            existing = ledger.get_label_by_record_id(
                label_kind=LABEL_KIND_QUESTION,
                record_id=clean_qid,
                task_id=label_task_id,
            )
            if existing is None:
                ledger.allocate_label(
                    task_id=label_task_id,
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=clean_qid,
                    state="open",
                    summary=record["question_text"] or f"Peer question {clean_qid}",
                    metadata=record,
                    durable=True,
                )
            else:
                ledger.update_label_state(
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=clean_qid,
                    task_id=label_task_id,
                    state=existing.state,
                    metadata_patch=record,
                    durable=True,
                )
        except Exception as exc:  # noqa: BLE001 - best-effort durable backup alongside in-memory map
            _LOGGER.warning(
                "Failed to persist durable peer-question metadata to WorkLedger; retaining in-memory record. "
                "event=peer_question_metadata_persist_failed agent_id=%s question_id=%s error=%s",
                agent_id,
                clean_qid,
                exc,
            )
    return record


def mark_trusted_peer_question_answered(
    agent: Any,
    *,
    question_id: str,
    answer_text: str = "",
) -> bool:
    """Mark a durably stored inbound peer question label as answered once the reply is sent."""

    clean_qid = str(question_id or "").strip()
    if not clean_qid:
        return False
    stored = load_trusted_peer_question_metadata(agent, question_id=clean_qid)
    if stored is None:
        return False
    answered_at = datetime.now(timezone.utc).isoformat()
    safe_answer = str(answer_text or "").strip()[:300]
    patch = {
        "answer_text": safe_answer,
        "answered_at": answered_at,
    }
    cache_key = _trusted_peer_cache_key(agent, clean_qid)
    with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
        existing_cached = _TRUSTED_PEER_QUESTION_CACHE.get(cache_key)
        if isinstance(existing_cached, dict):
            existing_cached["state"] = "answered"
            existing_cached.update(patch)

    task_manager = getattr(agent, "task_manager", None)
    runtime_store = getattr(task_manager, "runtime_state_store", None) if task_manager is not None else None
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    label_task_id = str(
        stored.get("label_task_id") or stored.get("local_task_id") or stored.get("root_task_id") or ""
    ).strip() or None
    if (
        team_id
        and agent_id
        and runtime_store is not None
        and callable(getattr(runtime_store, "apply_work_ledger_changes", None))
    ):
        try:
            from custom_agents.work_ledger import WorkLedger
            from storage.work_ledger_sql import LABEL_KIND_QUESTION

            ledger = WorkLedger(repository=runtime_store, team_id=team_id, owner_agent_id=agent_id)
            row = ledger.get_label_by_record_id(
                label_kind=LABEL_KIND_QUESTION,
                record_id=clean_qid,
                task_id=label_task_id,
            )
            target_tid = label_task_id or (row.task_id if row is not None else None)
            if target_tid:
                ledger.update_label_state(
                    label_kind=LABEL_KIND_QUESTION,
                    record_id=clean_qid,
                    task_id=target_tid,
                    state="answered",
                    metadata_patch=patch,
                    durable=True,
                )
                return True
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "Failed to mark durable peer-question metadata as answered. "
                "event=peer_question_metadata_answer_update_failed agent_id=%s question_id=%s error=%s",
                agent_id,
                clean_qid,
                exc,
            )
    return True


def record_trusted_peer_question_retry_attempt(
    agent: Any,
    *,
    question_id: str,
    max_attempts: int = 4,
    retry_delay_seconds: float = 15.0,
    error: str = "",
    now: Optional[datetime] = None,
) -> tuple[int, bool, float]:
    """Increment durable retry attempts for a transient peer-question turn failure.

    Returns ``(attempt_count, should_retry, next_delay_seconds)``. If a wake arrives
    before ``next_turn_retry_at``, does not burn an attempt and returns the remaining
    delay so early queue wakes never exhaust retries prematurely.
    """

    clean_qid = str(question_id or "").strip()
    limit = max(1, int(max_attempts))
    delay_s = max(0.0, float(retry_delay_seconds))
    current_now = now or datetime.now(timezone.utc)
    if not clean_qid:
        return (1, 1 < limit, delay_s)
    stored = load_trusted_peer_question_metadata(agent, question_id=clean_qid)
    prior_attempts = 0
    if isinstance(stored, Mapping):
        try:
            prior_attempts = max(0, int(stored.get("turn_retry_attempts") or 0))
        except (TypeError, ValueError):
            prior_attempts = 0
        raw_next_retry = str(stored.get("next_turn_retry_at") or "").strip()
        if raw_next_retry and prior_attempts > 0:
            try:
                due_at = datetime.fromisoformat(raw_next_retry.replace("Z", "+00:00"))
                if due_at.tzinfo is None:
                    due_at = due_at.replace(tzinfo=timezone.utc)
                remaining = (due_at - current_now).total_seconds()
                if remaining > 0.0:
                    return (prior_attempts, True, remaining)
            except ValueError:
                pass
    attempts = prior_attempts + 1
    next_due = (current_now + timedelta(seconds=delay_s)).isoformat()
    patch = {
        "turn_retry_attempts": attempts,
        "last_turn_retry_error": str(error or "")[:200],
        "last_turn_retry_at": current_now.isoformat(),
        "next_turn_retry_at": next_due,
    }
    cache_key = _trusted_peer_cache_key(agent, clean_qid)
    with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
        existing_cached = _TRUSTED_PEER_QUESTION_CACHE.get(cache_key)
        if isinstance(existing_cached, dict):
            existing_cached.update(patch)

    task_manager = getattr(agent, "task_manager", None)
    runtime_store = getattr(task_manager, "runtime_state_store", None) if task_manager is not None else None
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    label_task_id = (
        str(
            (stored or {}).get("label_task_id")
            or (stored or {}).get("local_task_id")
            or (stored or {}).get("root_task_id")
            or ""
        ).strip()
        or None
    )
    if (
        team_id
        and agent_id
        and label_task_id
        and runtime_store is not None
        and callable(getattr(runtime_store, "apply_work_ledger_changes", None))
    ):
        try:
            from custom_agents.work_ledger import WorkLedger
            from storage.work_ledger_sql import LABEL_KIND_QUESTION

            ledger = WorkLedger(repository=runtime_store, team_id=team_id, owner_agent_id=agent_id)
            ledger.update_label_state(
                label_kind=LABEL_KIND_QUESTION,
                record_id=clean_qid,
                task_id=label_task_id,
                state="open",
                metadata_patch=patch,
                durable=True,
            )
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "Failed to persist peer-question retry attempt count. "
                "event=peer_question_retry_count_persist_failed agent_id=%s question_id=%s error=%s",
                agent_id,
                clean_qid,
                exc,
            )
    return (attempts, attempts < limit, delay_s)


def mark_trusted_peer_question_closed(
    agent: Any,
    *,
    question_id: str,
    reason: str = "reply_failed",
) -> bool:
    """Mark a durably stored inbound peer question label as closed when reply handling fails terminally."""

    clean_qid = str(question_id or "").strip()
    if not clean_qid:
        return False
    stored = load_trusted_peer_question_metadata(agent, question_id=clean_qid)
    if stored is None:
        return False
    closed_at = datetime.now(timezone.utc).isoformat()
    safe_reason = str(reason or "reply_failed").strip()[:200]
    patch = {
        "closed_reason": safe_reason,
        "closed_at": closed_at,
    }
    cache_key = _trusted_peer_cache_key(agent, clean_qid)
    with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
        existing_cached = _TRUSTED_PEER_QUESTION_CACHE.get(cache_key)
        if isinstance(existing_cached, dict):
            existing_cached["state"] = "closed"
            existing_cached.update(patch)

    task_manager = getattr(agent, "task_manager", None)
    runtime_store = getattr(task_manager, "runtime_state_store", None) if task_manager is not None else None
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    label_task_id = str(
        stored.get("label_task_id") or stored.get("local_task_id") or stored.get("root_task_id") or ""
    ).strip() or None
    if (
        team_id
        and agent_id
        and label_task_id
        and runtime_store is not None
        and callable(getattr(runtime_store, "apply_work_ledger_changes", None))
    ):
        try:
            from custom_agents.work_ledger import WorkLedger
            from storage.work_ledger_sql import LABEL_KIND_QUESTION

            ledger = WorkLedger(repository=runtime_store, team_id=team_id, owner_agent_id=agent_id)
            ledger.update_label_state(
                label_kind=LABEL_KIND_QUESTION,
                record_id=clean_qid,
                task_id=label_task_id,
                state="closed",
                metadata_patch=patch,
                durable=True,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            _LOGGER.warning(
                "Failed to mark durable peer-question metadata as closed. "
                "event=peer_question_metadata_close_update_failed agent_id=%s question_id=%s error=%s",
                agent_id,
                clean_qid,
                exc,
            )
    return True


def load_trusted_peer_question_metadata(
    agent: Any,
    *,
    question_id: str,
) -> Optional[dict[str, Any]]:
    """Load verified inbound peer-question metadata from memory or durable WorkLedger after restart."""

    clean_qid = str(question_id or "").strip()
    if not clean_qid:
        return None
    cache_key = _trusted_peer_cache_key(agent, clean_qid)
    with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
        cached = _TRUSTED_PEER_QUESTION_CACHE.get(cache_key)
        if isinstance(cached, Mapping) and cached.get("trusted_peer_question") is True:
            _TRUSTED_PEER_QUESTION_CACHE.move_to_end(cache_key)
            return dict(cached)

    task_manager = getattr(agent, "task_manager", None)
    runtime_store = getattr(task_manager, "runtime_state_store", None) if task_manager is not None else None
    team_id = str(getattr(agent, "team_id", "") or getattr(task_manager, "team_id", "") or "").strip()
    agent_id = str(getattr(agent, "id", "") or getattr(task_manager, "agent_id", "") or "").strip()
    if (
        team_id
        and agent_id
        and runtime_store is not None
        and callable(getattr(runtime_store, "apply_work_ledger_changes", None))
    ):
        try:
            from custom_agents.work_ledger import WorkLedger
            from storage.work_ledger_sql import LABEL_KIND_QUESTION

            ledger = WorkLedger(repository=runtime_store, team_id=team_id, owner_agent_id=agent_id)
            row = ledger.get_label_by_record_id(
                label_kind=LABEL_KIND_QUESTION,
                record_id=clean_qid,
            )
            meta = dict(row.metadata or {}) if row is not None else {}
            if meta.get("trusted_peer_question") is True and isinstance(meta.get("peer_edge"), Mapping):
                if row is not None and getattr(row, "state", None):
                    meta["state"] = str(row.state)
                with _TRUSTED_PEER_QUESTION_CACHE_LOCK:
                    _TRUSTED_PEER_QUESTION_CACHE[cache_key] = dict(meta)
                    _TRUSTED_PEER_QUESTION_CACHE.move_to_end(cache_key)
                    while len(_TRUSTED_PEER_QUESTION_CACHE) > _MAX_TRUSTED_PEER_QUESTION_CACHE:
                        _TRUSTED_PEER_QUESTION_CACHE.popitem(last=False)
                return meta
        except Exception as exc:  # noqa: BLE001 - fail closed when durable lookup errors
            _LOGGER.warning(
                "Failed to load durable peer-question metadata from WorkLedger. "
                "event=peer_question_metadata_load_failed agent_id=%s question_id=%s error=%s",
                agent_id,
                clean_qid,
                exc,
            )
    return None


def peer_question_retry_remaining_seconds(
    agent: Any,
    *,
    question_id: str,
    now: Optional[datetime] = None,
) -> float:
    """Return remaining seconds until a peer question's ``next_turn_retry_at`` deadline, or 0.0 if due."""

    clean_qid = str(question_id or "").strip()
    if not clean_qid:
        return 0.0
    stored = load_trusted_peer_question_metadata(agent, question_id=clean_qid)
    if not isinstance(stored, Mapping):
        return 0.0
    state = str(stored.get("state") or "open").strip().lower()
    if state in {"answered", "closed"}:
        return 0.0
    raw_next = str(stored.get("next_turn_retry_at") or "").strip()
    if not raw_next:
        return 0.0
    current_now = now or datetime.now(timezone.utc)
    try:
        due_at = datetime.fromisoformat(raw_next.replace("Z", "+00:00"))
        if due_at.tzinfo is None:
            due_at = due_at.replace(tzinfo=timezone.utc)
        return max(0.0, (due_at - current_now).total_seconds())
    except ValueError:
        return 0.0


def _decode_choices_from_purpose(purpose: Mapping[str, Any]) -> list[TaskQueryChoiceOption]:
    raw_choices = purpose.get("choices")
    if not isinstance(raw_choices, list):
        return []
    choices: list[TaskQueryChoiceOption] = []
    for item in raw_choices:
        if not isinstance(item, Mapping):
            continue
        cid = _optional_str(item, "choice_id")
        label = _optional_str(item, "label")
        if not cid or not label:
            continue
        choices.append(
            TaskQueryChoiceOption(
                option_id=cid,
                label=label,
                description=_optional_str(item, "description"),
                recommended=bool(item.get("recommended", False)),
            )
        )
    return choices


def decode_agent_task_question(
    verified: VerifiedFrame,
    *,
    receiver_agent_id: str,
) -> DecodedAgentTaskQuestion:
    """Decode an inbound agent-to-agent ``task.question`` into ``TaskQuery`` or escalation metadata."""

    if not isinstance(verified.body, TaskQuestionBody):
        raise FrameRefused("invalid_body", "task.question body must be a TaskQuestionBody", at="/body")
    body = verified.body
    purpose = wire_dump(body.purpose)

    question_id = body.question_id
    task_id = body.task_id
    sequence = int(body.sequence)
    text = body.text
    can_answer = body.can_answer
    can_answer_lit: Literal["lead", "person"] = "person" if can_answer == "person" else "lead"
    purpose_type = str(body.purpose.type or "")
    raw_relays = wire_optional(body.relays_question_id)
    relays_question_id = raw_relays.strip() if isinstance(raw_relays, str) and raw_relays.strip() else None
    raw_deadline = wire_optional(body.deadline)
    deadline = raw_deadline.strip() if isinstance(raw_deadline, str) and raw_deadline.strip() else None
    raw_assumption = wire_optional(body.assumption)
    assumption = wire_dump(raw_assumption) if raw_assumption is not None else None
    raw_conv = wire_optional(body.conversation_id)
    conversation_id = raw_conv.strip() if isinstance(raw_conv, str) and raw_conv.strip() else None
    raw_peer_edge = wire_optional(body.peer_edge)
    peer_edge = wire_dump(raw_peer_edge) if raw_peer_edge is not None else None
    is_peer_question = can_answer == "peer" and isinstance(peer_edge, Mapping)
    purpose_details: dict[str, Any] = {k: v for k, v in purpose.items() if k != "type"}
    if deadline:
        purpose_details["deadline"] = deadline
    if assumption is not None:
        purpose_details["assumption"] = assumption

    issuer_agent = verified.frame.issuer.agent
    sender_agent_id = issuer_agent.strip() if isinstance(issuer_agent, str) and issuer_agent.strip() else ""
    sender_id = sender_agent_id or verified.frame.issuer.runtime
    sender_agent_type = verified.session.agent_type if verified.session is not None else None

    task_query_envelope: Optional[MessageEnvelope] = None
    escalation_context: Optional[ManagerEscalationContext] = None
    setup_service: Optional[str] = None
    setup_need: Optional[str] = None

    if is_peer_question and purpose_type in {"input", "coordination"}:
        choices = _decode_choices_from_purpose(purpose) if purpose_type == "input" else []
        raw_mode = _optional_str(purpose, "choice_mode") if purpose_type == "input" else None
        choice_mode: Optional[Literal["single", "multiple"]] = (
            "single" if raw_mode == "single" else ("multiple" if raw_mode == "multiple" else None)
        )
        allow_free_text = bool(purpose.get("allow_free_text", True))
        query = TaskQuery(
            task_query_id=question_id,
            query_type=MessageMetaType.REQUEST,
            message=text,
            parent_task_id=task_id,
            query_reason=TaskQueryReason.CLARIFICATION,
            choice_mode=choice_mode,
            choices=choices,
            allow_free_text=allow_free_text,
        )
        runtime_peer_edge = {
            **sanitize_wire_peer_edge(peer_edge, swap_endpoints=False),
            "answering_peer_question": True,
            "sender_agent_id": sender_id,
            "asking_task_id": task_id,
            "purpose_type": purpose_type,
        }
        task_query_envelope = MessageEnvelope(
            msg_content=query,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=sender_id,
                to_routing_path=receiver_agent_id,
                response_routing_key=sender_id,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=MessageMeta(
                from_agent_name=sender_id,
                conversation_id=conversation_id,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=True,
                peer_edge=runtime_peer_edge,
            ),
        )
    elif purpose_type in {"input", "runtime_pause", "recovery_checkpoint"}:
        choices = _decode_choices_from_purpose(purpose)
        raw_mode = _optional_str(purpose, "choice_mode")
        choice_mode: Optional[Literal["single", "multiple"]] = (
            "single" if raw_mode == "single" else ("multiple" if raw_mode == "multiple" else None)
        )
        allow_free_text = bool(purpose.get("allow_free_text", True))
        query_reason = TaskQueryReason.CLARIFICATION
        allowed_decisions: list[TaskQueryDecision] = []
        pause_trigger: Optional[RecoverablePauseTrigger] = None
        if purpose_type == "runtime_pause":
            query_reason = TaskQueryReason.RECOVERABLE_RUNTIME_PAUSE
            try:
                pause_trigger = RecoverablePauseTrigger(str(purpose.get("trigger") or ""))
            except ValueError:
                pause_trigger = RecoverablePauseTrigger.PROVIDER_OVERLOADED
            for raw_dec in purpose.get("allowed_decisions") or []:
                try:
                    allowed_decisions.append(TaskQueryDecision(str(raw_dec)))
                except ValueError:
                    continue
        elif purpose_type == "recovery_checkpoint":
            query_reason = TaskQueryReason.RECOVERY_CHECKPOINT
        query = TaskQuery(
            task_query_id=question_id,
            query_type=MessageMetaType.REQUEST,
            message=text,
            parent_task_id=task_id,
            query_reason=query_reason,
            allowed_decisions=allowed_decisions,
            recoverable_pause_trigger=pause_trigger,
            choice_mode=choice_mode,
            choices=choices,
            allow_free_text=allow_free_text,
        )
        task_query_envelope = MessageEnvelope(
            msg_content=query,
            msg_header=MessageHeader(
                message_id=verified.frame.message_id,
                idempotency_key=verified.frame.idempotency_key,
                from_agent_id=sender_id,
                to_routing_path=receiver_agent_id,
                response_routing_key=sender_id,
                agent_signature="",
                verified_issuer_kind="agent",
            ),
            msg_meta=MessageMeta(
                from_agent_name=sender_id,
                conversation_id=conversation_id,
                requester_type=RequesterType.AGENT_REQUESTER,
                is_response_requested=True,
            ),
        )
        if purpose_type == "input":
            escalation_context = ManagerEscalationContext(
                escalation_id=question_id,
                escalation_type="needs_user_input",
                source_task_id=task_id,
                source_agent_id=sender_id,
                source_agent_name=sender_id,
                source_named_agent_type=sender_agent_type,
                choice_mode=choice_mode,
                choices=choices,
                can_answer=can_answer_lit,
                allow_free_text=allow_free_text,
                question_purpose_type=purpose_type,
                question_purpose_details=purpose_details,
            )
    elif purpose_type == "help":
        escalation_context = ManagerEscalationContext(
            escalation_id=question_id,
            escalation_type="needs_specialist_support",
            source_task_id=task_id,
            source_agent_id=sender_id,
            source_agent_name=sender_id,
            source_named_agent_type=sender_agent_type,
            target_specialist_type=_optional_str(purpose, "agent_type"),
            can_answer=can_answer_lit,
            question_purpose_type=purpose_type,
            question_purpose_details=purpose_details,
        )
    elif purpose_type == "scope":
        raw_changes = purpose.get("proposed_changes")
        proposed = (
            [dict(item) for item in raw_changes if isinstance(item, Mapping)]
            if isinstance(raw_changes, list)
            else []
        )
        escalation_context = ManagerEscalationContext(
            escalation_id=question_id,
            escalation_type="manager_review",
            source_task_id=task_id,
            source_agent_id=sender_id,
            source_agent_name=sender_id,
            source_named_agent_type=sender_agent_type,
            proposed_config_changes=proposed,
            can_answer=can_answer_lit,
            question_purpose_type=purpose_type,
            question_purpose_details=purpose_details,
        )
    elif purpose_type == "setup":
        setup_service = _optional_str(purpose, "service")
        setup_need = _optional_str(purpose, "need")
        escalation_context = ManagerEscalationContext(
            escalation_id=question_id,
            escalation_type="needs_user_input",
            source_task_id=task_id,
            source_agent_id=sender_id,
            source_agent_name=sender_id,
            source_named_agent_type=sender_agent_type,
            can_answer=can_answer_lit,
            question_purpose_type=purpose_type,
            question_purpose_details=purpose_details,
        )
    else:
        escalation_context = ManagerEscalationContext(
            escalation_id=question_id,
            escalation_type="manager_review",
            source_task_id=task_id,
            source_agent_id=sender_id,
            source_agent_name=sender_id,
            source_named_agent_type=sender_agent_type,
            can_answer=can_answer_lit,
            question_purpose_type=purpose_type,
            question_purpose_details=purpose_details,
        )

    return DecodedAgentTaskQuestion(
        question_id=question_id,
        task_id=task_id,
        sequence=sequence,
        text=text,
        can_answer=can_answer,
        purpose_type=purpose_type,
        purpose=dict(purpose),
        sender_agent_id=sender_agent_id,
        sender_runtime_id=verified.frame.issuer.runtime,
        sender_agent_type=sender_agent_type,
        relays_question_id=relays_question_id,
        task_query_envelope=task_query_envelope,
        escalation_context=escalation_context,
        setup_service=setup_service,
        setup_need=setup_need,
        deadline=deadline,
        assumption=assumption,
        peer_edge=dict(peer_edge) if isinstance(peer_edge, Mapping) else None,
    )


def build_task_answer_body(
    *,
    question_id: str,
    task_id: str,
    text: Optional[str] = None,
    text_file: Optional[Mapping[str, Any]] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    selected_choice_ids: Sequence[str] = (),
    decision: Optional[str] = None,
    passed_on_from: Optional[str] = None,
    passed_on_message_id: Optional[str] = None,
    peer_edge: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build a schema-valid ``task.answer`` body for lead -> worker or peer -> peer replies."""

    body: dict[str, Any] = {
        "question_id": question_id.strip(),
        "task_id": task_id.strip(),
    }
    if text_file is not None:
        body["text_file"] = dict(text_file)
    elif text is not None and text != "":
        if len(text) > LONG_TEXT_MAX:
            raise ValueError(f"task.answer text exceeds {LONG_TEXT_MAX} chars; supply text_file blob ref instead")
        body["text"] = text
    if attachments:
        body["attachments"] = [dict(item) for item in attachments[:MAX_LIST_ITEMS]]
    cleaned_choices = [
        cid.strip()
        for cid in selected_choice_ids
        if isinstance(cid, str) and _CHOICE_ID_RE.match(cid.strip())
    ]
    if cleaned_choices:
        body["selected_choice_ids"] = cleaned_choices[:MAX_LIST_ITEMS]
    if decision and decision.strip():
        body["decision"] = decision.strip()
    if passed_on_from in {"person", "lead"} and passed_on_message_id and passed_on_message_id.strip():
        body["passed_on"] = {
            "from": passed_on_from,
            "original_message_id": passed_on_message_id.strip(),
        }
    if isinstance(peer_edge, Mapping):
        body["peer_edge"] = sanitize_wire_peer_edge(peer_edge, swap_endpoints=False)
    if not any(field in body for field in ("text", "text_file", "selected_choice_ids", "decision", "attachments")):
        raise ValueError(
            "task.answer body requires at least one of text, text_file, selected_choice_ids, decision, or attachments"
        )
    return body


def encode_wire_assumptions(
    assumptions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Sanitize and bound a list of assumption dicts to ``common.$defs.assumption``."""

    encoded: list[dict[str, Any]] = []
    for idx, item in enumerate(assumptions[:MAX_LIST_ITEMS]):
        if not isinstance(item, Mapping):
            continue
        raw_aid = str(item.get("assumption_id") or f"asm_{idx + 1}").strip()
        aid = raw_aid if _RECORD_ID_RE.fullmatch(raw_aid) else f"asm_{idx + 1}"
        text = str(item.get("text") or "").strip()[:1000]
        if not text:
            continue
        entry: dict[str, Any] = {"assumption_id": aid, "text": text}
        raw_affects = item.get("affects")
        if isinstance(raw_affects, Sequence) and not isinstance(raw_affects, (str, bytes)):
            affects = [
                str(a).strip()[:200] for a in raw_affects if str(a or "").strip()
            ][:MAX_LIST_ITEMS]
            if affects:
                entry["affects"] = affects
        encoded.append(entry)
    return encoded


def encode_wire_held_actions(
    held_actions: Sequence[DispatchedActionNoteV1 | Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Sanitize and bound held actions to ``common.$defs.held_action``."""

    encoded: list[dict[str, Any]] = []
    for item in held_actions[:MAX_HELD_ACTIONS]:
        action = _encode_held_action(item)
        if action is not None:
            encoded.append(action)
    return encoded


def build_task_progress_body(
    *,
    task_id: str,
    sequence: int,
    custody_token: int,
    status: str,
    state: str = "working",
    checkpoint: Optional[Mapping[str, Any]] = None,
    assumptions: Sequence[Mapping[str, Any]] = (),
    held_actions: Sequence[DispatchedActionNoteV1 | Mapping[str, Any]] = (),
    expected_finish: Optional[datetime | str] = None,
    steering_seen: Optional[str] = None,
) -> dict[str, Any]:
    """Build a schema-valid ``task.progress`` body."""

    if state not in _VALID_PROGRESS_STATES:
        raise ValueError(f"Unsupported task.progress state {state!r}")
    if int(custody_token) < 1:
        raise ValueError("task.progress requires custody_token >= 1")
    body: dict[str, Any] = {
        "task_id": task_id.strip(),
        "sequence": max(1, int(sequence)),
        "custody_token": int(custody_token),
        "status": (status.strip() or state)[:SHORT_TEXT_MAX],
        "state": state,
    }
    if isinstance(checkpoint, Mapping) and checkpoint:
        body["checkpoint"] = dict(checkpoint)
    encoded_assumptions = encode_wire_assumptions(assumptions)
    if encoded_assumptions:
        body["assumptions"] = encoded_assumptions
    encoded_held = encode_wire_held_actions(held_actions)
    if encoded_held:
        body["held_actions"] = encoded_held
    if expected_finish is not None:
        ef_dt = (
            expected_finish.astimezone(timezone.utc)
            if isinstance(expected_finish, datetime)
            else parse_timestamp(str(expected_finish).strip())
        )
        body["expected_finish"] = format_timestamp(ef_dt)
    if steering_seen and steering_seen.strip():
        body["steering_seen"] = steering_seen.strip()
    adapter, _ = body_model("task.progress")
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


@dataclass(frozen=True)
class DecodedTaskProgress:
    task_id: str
    sequence: int
    custody_token: int
    status: str
    state: str
    sender_agent_id: str
    sender_runtime_id: str
    steering_seen: Optional[str] = None
    checkpoint: Optional[dict[str, Any]] = None
    assumptions: tuple[dict[str, Any], ...] = ()
    held_actions: tuple[dict[str, Any], ...] = ()
    expected_finish: Optional[str] = None


def decode_task_progress(verified: VerifiedFrame) -> DecodedTaskProgress:
    if not isinstance(verified.body, TaskProgressBody):
        raise FrameRefused("invalid_body", "task.progress body must be a TaskProgressBody", at="/body")
    body = verified.body
    issuer_agent = verified.frame.issuer.agent
    sender_agent_id = issuer_agent.strip() if isinstance(issuer_agent, str) and issuer_agent.strip() else ""
    raw_checkpoint = wire_optional(body.checkpoint)
    checkpoint = wire_dump(raw_checkpoint) if raw_checkpoint is not None else None
    raw_assumptions = wire_optional(body.assumptions)
    assumptions = tuple(wire_dump(item) for item in raw_assumptions) if raw_assumptions is not None else ()
    raw_held = wire_optional(body.held_actions)
    held_actions = tuple(wire_dump(item) for item in raw_held) if raw_held is not None else ()
    raw_steering_seen = wire_optional(body.steering_seen)
    raw_expected_finish = wire_optional(body.expected_finish)
    return DecodedTaskProgress(
        task_id=body.task_id,
        sequence=int(body.sequence),
        custody_token=int(body.custody_token),
        status=body.status,
        state=body.state,
        sender_agent_id=sender_agent_id,
        sender_runtime_id=verified.frame.issuer.runtime,
        steering_seen=raw_steering_seen.strip() if isinstance(raw_steering_seen, str) and raw_steering_seen.strip() else None,
        checkpoint=checkpoint,
        assumptions=assumptions,
        held_actions=held_actions,
        expected_finish=raw_expected_finish.strip() if isinstance(raw_expected_finish, str) and raw_expected_finish.strip() else None,
    )


def build_task_account_body(
    *,
    task_id: str,
    steer_id: str,
    sequence: int,
    stage_type: Literal["immediate", "safe_point"],
    current_step: Optional[str] = None,
    checkpoint: Optional[Mapping[str, Any]] = None,
    tools_in_progress: Sequence[str] = (),
    held_actions: Sequence[DispatchedActionNoteV1 | Mapping[str, Any]] = (),
    assumptions: Sequence[Mapping[str, Any]] = (),
    note: Optional[str] = None,
) -> dict[str, Any]:
    """Build and schema-validate a Protocol 1 ``task.account`` body (``immediate`` or ``safe_point``)."""

    if stage_type == "immediate":
        seen_tools: set[str] = set()
        encoded_tools: list[str] = []
        for raw_tool in tools_in_progress:
            if not str(raw_tool or "").strip():
                continue
            tool_id = sanitize_wire_tool_id(str(raw_tool))
            if tool_id not in seen_tools:
                seen_tools.add(tool_id)
                encoded_tools.append(tool_id)
            if len(encoded_tools) >= MAX_LIST_ITEMS:
                break

        encoded_held = encode_wire_held_actions(held_actions)
        encoded_assumptions = encode_wire_assumptions(assumptions)

        stage: dict[str, Any] = {
            "type": "immediate",
            "tools_in_progress": encoded_tools,
            "held_actions": encoded_held,
            "assumptions": encoded_assumptions,
        }
        if current_step and str(current_step).strip():
            stage["current_step"] = str(current_step).strip()[:SHORT_TEXT_MAX]
        if isinstance(checkpoint, Mapping) and checkpoint:
            stage["checkpoint"] = dict(checkpoint)
    elif stage_type == "safe_point":
        cleaned_note = str(note or "").strip()[:NOTE_TEXT_MAX]
        if not cleaned_note:
            cleaned_note = "Paused at safe point awaiting steering decision."
        stage = {"type": "safe_point", "note": cleaned_note}
    else:
        raise ValueError(f"Unsupported task.account stage_type {stage_type!r}")

    body: dict[str, Any] = {
        "task_id": task_id.strip(),
        "steer_id": steer_id.strip(),
        "sequence": max(1, int(sequence)),
        "stage": stage,
    }
    adapter, _ = body_model("task.account")
    validated = adapter.validate_python(body)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


@dataclass(frozen=True)
class DecodedTaskAccount:
    task_id: str
    steer_id: str
    sequence: int
    stage_type: str
    stage: dict[str, Any]
    sender_agent_id: str
    sender_runtime_id: str


def decode_task_account(verified: VerifiedFrame) -> DecodedTaskAccount:
    if not isinstance(verified.body, TaskAccountBody):
        raise FrameRefused("invalid_body", "task.account body must be a TaskAccountBody", at="/body")
    body = verified.body
    issuer_agent = verified.frame.issuer.agent
    sender_agent_id = issuer_agent.strip() if isinstance(issuer_agent, str) and issuer_agent.strip() else ""
    return DecodedTaskAccount(
        task_id=body.task_id,
        steer_id=body.steer_id,
        sequence=int(body.sequence),
        stage_type=str(body.stage.type or ""),
        stage=wire_dump(body.stage),
        sender_agent_id=sender_agent_id,
        sender_runtime_id=verified.frame.issuer.runtime,
    )


QUESTION_CLOSED_REASONS = frozenset(
    {
        "answered_elsewhere",
        "expired",
        "withdrawn_by_guidance",
        "request_ended",
        "replaced",
        "case_closed",
    }
)


@dataclass(frozen=True)
class DecodedQuestionClosed:
    """Decoded agent-side representation of a verified protocol 1 ``question.closed`` frame (A2)."""

    question_id: str
    task_id: str
    reason: str
    sender_kind: str  # "gateway" | "team_services" | "lead_host"
    sender_agent_id: Optional[str]
    sender_runtime_id: str


def build_question_closed_body(
    *,
    question_id: str,
    task_id: str,
    reason: str,
) -> dict[str, Any]:
    """Build and schema-validate a protocol 1 ``question.closed`` body across all 6 contract reasons."""

    cleaned_qid = str(question_id or "").strip()
    cleaned_tid = str(task_id or "").strip()
    cleaned_reason = str(reason or "").strip()
    if cleaned_reason not in QUESTION_CLOSED_REASONS:
        raise ValueError(
            f"Unsupported question.closed reason {reason!r}; expected one of {sorted(QUESTION_CLOSED_REASONS)}"
        )
    raw = {
        "question_id": cleaned_qid,
        "task_id": cleaned_tid,
        "reason": cleaned_reason,
    }
    adapter, _ = body_model("question.closed")
    validated = adapter.validate_python(raw)
    return cast(dict[str, Any], validated.model_dump(mode="json", exclude_none=True))


def decode_question_closed(verified: VerifiedFrame) -> DecodedQuestionClosed:
    """Decode and verify sender + schema for a protocol 1 ``question.closed`` frame (A2)."""

    cert = verified.certificate
    cert_roles = set(cert.roles) if cert is not None else set()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    sender_agent_id = raw_agent.strip() if isinstance(raw_agent, str) and raw_agent.strip() else None
    if "gateway" in cert_roles and sender_agent_id is None and session is None:
        sender_kind = "gateway"
    elif "team_services" in cert_roles and sender_agent_id is None and session is None:
        sender_kind = "team_services"
    elif "lead_host" in cert_roles and session is not None and getattr(session, "agent_role", None) == "lead":
        sender_kind = "lead_host"
    else:
        raise FrameRefused(
            "wrong_sender",
            "question.closed must be sent by gateway, team_services, or a verified lead_host lead session",
            at="/issuer",
        )
    if not isinstance(verified.body, QuestionClosedBody):
        raise FrameRefused("invalid_body", "question.closed body must be a QuestionClosedBody", at="/body")
    body = verified.body
    return DecodedQuestionClosed(
        question_id=body.question_id,
        task_id=body.task_id,
        reason=body.reason,
        sender_kind=sender_kind,
        sender_agent_id=sender_agent_id,
        sender_runtime_id=verified.frame.issuer.runtime,
    )


__all__ = [
    "DecodedAgentTaskQuestion",
    "DecodedCustodyConfirmed",
    "DecodedCustodyMoved",
    "DecodedDelegatedTaskResult",
    "DecodedQuestionClosed",
    "DecodedTaskAccount",
    "DecodedTaskClaimed",
    "DecodedTaskHandback",
    "DecodedTaskProgress",
    "DecodedTaskReport",
    "QUESTION_CLOSED_REASONS",
    "build_delegated_task_request_body",
    "build_escalation_task_question_body",
    "build_lessons_report_body",
    "build_question_closed_body",
    "build_reassignment_body",
    "build_setup_task_question_body",
    "build_task_account_body",
    "build_task_answer_body",
    "build_task_claimed_body",
    "build_task_handback_body",
    "build_task_progress_body",
    "build_worker_result_report_body",
    "clear_trusted_peer_question_cache_for_agent",
    "decode_agent_task_question",
    "decode_custody_confirmed",
    "decode_custody_moved",
    "decode_delegated_task_result",
    "decode_question_closed",
    "decode_reassignment_notice",
    "decode_task_account",
    "decode_task_claimed",
    "decode_task_handback",
    "decode_task_progress",
    "decode_task_report",
    "load_trusted_peer_question_metadata",
    "mark_trusted_peer_question_answered",
    "mark_trusted_peer_question_closed",
    "persist_trusted_peer_question_metadata",
    "record_trusted_peer_question_retry_attempt",
    "sanitize_wire_peer_edge",
    "sanitize_wire_tool_id",
    "validate_custody_window_for_connection_class",
    "verify_task_request_target",
]
