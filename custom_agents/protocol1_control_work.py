"""Agent-side protocol 1 control-plane work: ``task.stop`` and ``task.steer`` (Step 7b, A1/A2/C06/C16).

This module owns the codec, verification, hold-state coordination, and bounded early-delivery
buffering for durable control frames arriving on ``work.control.<agent>``:

- **Delegated stops (``task.stop``, A1 / decision 53 / C16):**
  - Requester sends signed ``task.stop`` via ``AgentProtocol1WorkBridge.send_task_stop``:
    to ``work.control.<holder>`` (with automatic copy-first to ``work.team`` via ``copy_to``)
    when a holder or target mailbox is known, or directly to ``team_services`` (``work.team``)
    to withdraw unclaimed pool/partition work.
  - Holder verifies sender (``team_services``, verified team lead session, or task requester)
    and optional ``root_task`` authority binding, then executes stop idempotently **per task**
    (C16(1): both requester primary ``stop_id`` and ``team_services`` forward ``fwd:<hash>``
    arrive with distinct idempotency keys and must produce at most one cancelled ``task.result``).
  - Early ``task.stop`` arriving before ``task.request`` is buffered (bounded, expiring at
    frame ``expires_at``) so late admission drops immediately without claiming or starting.
- **Lead-to-holder steering (``task.steer``, A2 / C06):**
  - Supports all three contract actions: ``hold`` (``wakes_model: never``), ``guidance``
    (``wakes_model: always``, with verified ``UA1_BLOBS`` attachments and ``replied_message``),
    and ``release`` (``wakes_model: never`` unless releasing a queued task).
  - Holder verifies sender and custody ownership, buffers early ``task.steer`` arriving before
    ``task.request``, and verifies ``UA1_BLOBS`` attachments via ``BlobStore`` (SHA-256 + size)
    before recording them on the worker task without hitting gateway-only ``parent_task_id``
    attachment refusal (C06).
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import re
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping, Optional, Sequence

from custom_agents.conversation_attachments import task_files_details
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.task_v1 import TaskSteering
from custom_messages.enums import (
    TaskHistoryImportance,
    TaskHistoryType,
    TaskSteeringStatus,
    TaskSteeringType,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import VerifiedFrame
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.blob_errors import MAX_TASK_ATTACHMENT_BYTES
from custom_transport.protocol1.blobs import (
    BlobCorrupted,
    BlobDeleted,
    BlobNotFound,
    BlobTooLarge,
)
from custom_transport.protocol1.durable_outbox import PublishAttemptResult
from custom_transport.protocol1.durable_receiver import DeliveryRefused
from custom_transport.protocol1.knowledge_blobs import BlobStore
from custom_transport.protocol1.live import utc_now
from custom_transport.protocol1.work_blobs import (
    decode_protocol1_attachment,
    fetch_verified_blob,
)
from storage.team_custody_repository import TeamCustodyRepository

_LOGGER = logging.getLogger(__name__)

_RECORD_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}$")
_SHORT_TEXT_MAX = 500
_LONG_TEXT_MAX = 32768
_MAX_STEER_ATTACHMENTS = 20

DEFAULT_MAX_EARLY_CONTROL_ENTRIES = 2048
DEFAULT_MAX_EARLY_STEERS_PER_TASK = 64
DEFAULT_MAX_STOPPED_TASK_ENTRIES = 4096

VALID_STEER_ACTIONS = frozenset({"hold", "guidance", "release"})
VALID_GUIDANCE_SOURCES = frozenset({"lead", "person_as_is", "person_after_timeout"})
VALID_REPLIED_AUTHORS = frozenset({"assistant", "requester", "other"})

STEERING_HOLD_APPLIED_EVENT = "task_steering_hold_applied"
STEERING_RELEASE_APPLIED_EVENT = "task_steering_release_applied"


def _utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


async def _run_tm_op(task_manager: Any, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    ops_runtime = getattr(task_manager, "operations_runtime", None)
    run_op = getattr(ops_runtime, "run", None)
    if callable(run_op):
        inside = getattr(ops_runtime, "inside_operation", None)
        if not (callable(inside) and inside()):
            return await run_op(fn, *args, **kwargs)
    return fn(*args, **kwargs)


def normalize_control_id(raw_id: Optional[str], *, prefix: str) -> str:
    """Return a contract-valid ``record_id`` (deterministic SHA-256 fallback if ``raw_id`` violates bounds)."""

    candidate = str(raw_id or "").strip()
    if candidate and _RECORD_ID_RE.fullmatch(candidate):
        return candidate
    seed = candidate or prefix
    digest = hashlib.sha256(f"{prefix}\0{seed}".encode("utf-8")).hexdigest()[:32]
    return f"{prefix}:{digest}"


def deterministic_stop_id(
    task_id: str,
    *,
    scope: str = "stop",
    command_id: Optional[str] = None,
) -> str:
    """Build a deterministic, ``record_id``-valid ``stop_id`` for requester stop retries."""

    if command_id and command_id.strip():
        raw = f"{command_id.strip()}:{task_id}"
    else:
        raw = f"{scope}:{task_id}"
    return normalize_control_id(raw, prefix="stop")


def deterministic_steer_id(steering_key: str, *, task_id: str) -> str:
    """Build a deterministic, ``record_id``-valid ``steer_id`` for lead->holder steering retries."""

    raw = f"{str(steering_key or '').strip()}:{task_id}"
    return normalize_control_id(raw, prefix="steer")


def extract_unexpired_authority(
    source: Any,
    *,
    now: Optional[datetime] = None,
) -> Optional[dict[str, Any]]:
    """Extract a serialized ``AuthorityTokenRecord`` dict only when it is still unexpired at ``now``."""

    if source is None:
        return None
    token: Any = source
    if not isinstance(token, (AuthorityTokenRecord, Mapping)):
        gw_ctx = getattr(token, "gateway_context", None)
        if gw_ctx is not None:
            token = getattr(gw_ctx, "task_context", None)
        else:
            token = getattr(token, "task_context", None)
    if token is None:
        return None

    record: Optional[AuthorityTokenRecord] = None
    if isinstance(token, AuthorityTokenRecord):
        record = token
    elif isinstance(token, Mapping):
        try:
            record = AuthorityTokenRecord.model_validate(token)
        except Exception:  # noqa: BLE001 - malformed or non-authority mapping
            return None
    else:
        return None

    check_now = _utc(now or utc_now())
    try:
        expires_at = parse_timestamp(str(record.expires_at))
    except Exception:  # noqa: BLE001
        return None
    if expires_at <= check_now:
        return None
    return record.model_dump(mode="json", exclude_none=True)


def _encode_replied_message(replied: RepliedMessage | Mapping[str, Any]) -> dict[str, Any]:
    """Encode ``RepliedMessage`` into ``common.schema.json#/$defs/replied_message``."""

    raw_author: str
    if isinstance(replied, RepliedMessage):
        raw_author = str(replied.author)
        author_name = replied.author_name
        text = replied.text
        quoted_text = replied.quoted_text
        sent_at = replied.sent_at
        shortened = bool(replied.shortened)
    else:
        raw_author = str(replied.get("author") or "other")
        author_name = replied.get("author_name")
        text = str(replied.get("text") or "")
        quoted_text = replied.get("quoted_text")
        sent_at = replied.get("sent_at")
        shortened = bool(replied.get("shortened", False))

    author = str(raw_author or "other").strip().lower()
    if author not in VALID_REPLIED_AUTHORS:
        author = "other"
    cleaned_text = str(text or "").strip()
    if not cleaned_text:
        raise ValueError("replied_message requires non-empty text")
    encoded: dict[str, Any] = {
        "author": author,
        "text": cleaned_text[:16000],
        "shortened": shortened or len(cleaned_text) > 16000,
    }
    if isinstance(author_name, str) and author_name.strip():
        encoded["author_name"] = author_name.strip()[:128]
    if isinstance(quoted_text, str) and quoted_text.strip():
        encoded["quoted_text"] = quoted_text.strip()[:16000]
    if isinstance(sent_at, str) and sent_at.strip():
        try:
            parsed = parse_timestamp(sent_at.strip())
            encoded["sent_at"] = format_timestamp(parsed)
        except ValueError:
            try:
                parsed_iso = datetime.fromisoformat(sent_at.strip().replace("Z", "+00:00"))
                encoded["sent_at"] = format_timestamp(_utc(parsed_iso))
            except ValueError:
                pass
    return encoded


def _decode_replied_message(raw: Any) -> Optional[RepliedMessage]:
    if not isinstance(raw, Mapping):
        return None
    author = str(raw.get("author") or "").strip()
    text = str(raw.get("text") or "")
    if not author or not text:
        return None
    return RepliedMessage(
        author=author,
        author_name=str(raw["author_name"]) if raw.get("author_name") else None,
        text=text,
        quoted_text=str(raw["quoted_text"]) if raw.get("quoted_text") else None,
        sent_at=str(raw["sent_at"]) if raw.get("sent_at") else None,
        shortened=bool(raw.get("shortened", False)),
    )


def _verified_sender_flags(verified: VerifiedFrame) -> tuple[Optional[str], str, bool, bool]:
    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    sender_agent_id = (
        str(raw_agent).strip() if isinstance(raw_agent, str) and raw_agent.strip() else None
    )
    sender_runtime = str(verified.frame.issuer.runtime)
    sender_is_team_services = "team_services" in cert_roles
    sender_is_lead = (
        "lead_host" in cert_roles
        and session is not None
        and getattr(session, "agent_role", None) == "lead"
    )
    return sender_agent_id, sender_runtime, sender_is_team_services, sender_is_lead


@dataclass(frozen=True)
class DecodedTaskStop:
    """Decoded agent-side representation of a verified protocol 1 ``task.stop`` frame."""

    task_id: str
    stop_id: str
    reason: Optional[str]
    cascade_to_subtasks: bool
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool
    sender_is_lead: bool
    expires_at: datetime


@dataclass(frozen=True)
class DecodedTaskSteer:
    """Decoded agent-side representation of a verified protocol 1 ``task.steer`` frame."""

    task_id: str
    steer_id: str
    person_steering_id: Optional[str]
    action_type: str
    guidance_source: Optional[str]
    guidance_text: Optional[str]
    attachments: tuple[dict[str, Any], ...]
    replied_message: Optional[RepliedMessage]
    sender_agent_id: Optional[str]
    sender_runtime: str
    sender_is_team_services: bool
    sender_is_lead: bool
    expires_at: datetime


@dataclass(frozen=True)
class EarlyStopEntry:
    """Bounded buffered ``task.stop`` that arrived before its matching ``task.request``."""

    task_id: str
    stop_id: str
    reason: Optional[str]
    cascade_to_subtasks: bool
    expires_at: datetime


def build_task_stop_body(
    *,
    task_id: str,
    stop_id: str,
    reason: Optional[str] = None,
    cascade_to_subtasks: bool = True,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``task.stop`` body."""

    cleaned_task_id = str(task_id or "").strip()
    if not cleaned_task_id:
        raise ValueError("task.stop requires a non-empty task_id")
    normalized_stop_id = normalize_control_id(stop_id, prefix="stop")
    body: dict[str, Any] = {
        "task_id": cleaned_task_id,
        "stop_id": normalized_stop_id,
        "cascade_to_subtasks": bool(cascade_to_subtasks),
    }
    cleaned_reason = str(reason or "").strip()
    if cleaned_reason:
        body["reason"] = cleaned_reason[:_SHORT_TEXT_MAX]
    return body


def decode_task_stop(verified: VerifiedFrame) -> DecodedTaskStop:
    """Decode a verified protocol 1 ``task.stop`` frame."""

    body = verified.raw.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("task.stop frame body must be a mapping")
    task_id = str(body["task_id"]).strip()
    stop_id = str(body["stop_id"]).strip()
    raw_reason = body.get("reason")
    reason = str(raw_reason).strip() if isinstance(raw_reason, str) and raw_reason.strip() else None
    cascade = bool(body.get("cascade_to_subtasks", True))
    sender_agent_id, sender_runtime, is_ts, is_lead = _verified_sender_flags(verified)
    expires_at = parse_timestamp(str(verified.frame.expires_at))
    return DecodedTaskStop(
        task_id=task_id,
        stop_id=stop_id,
        reason=reason,
        cascade_to_subtasks=cascade,
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=is_ts,
        sender_is_lead=is_lead,
        expires_at=expires_at,
    )


def build_task_steer_body(
    *,
    task_id: str,
    steer_id: str,
    action_type: str,
    guidance_source: Optional[str] = None,
    guidance_text: Optional[str] = None,
    attachments: Sequence[Mapping[str, Any]] = (),
    replied_message: Optional[RepliedMessage | Mapping[str, Any]] = None,
    person_steering_id: Optional[str] = None,
) -> dict[str, Any]:
    """Build a schema-valid protocol 1 ``task.steer`` body for ``hold``, ``guidance``, or ``release``."""

    cleaned_task_id = str(task_id or "").strip()
    if not cleaned_task_id:
        raise ValueError("task.steer requires a non-empty task_id")
    normalized_action = str(action_type or "").strip().lower()
    if normalized_action not in VALID_STEER_ACTIONS:
        raise ValueError(f"Unsupported task.steer action.type: {action_type!r}")
    normalized_steer_id = normalize_control_id(steer_id, prefix="steer")

    action_obj: dict[str, Any]
    if normalized_action in {"hold", "release"}:
        action_obj = {"type": normalized_action}
    else:
        source = str(guidance_source or "lead").strip()
        if source not in VALID_GUIDANCE_SOURCES:
            raise ValueError(f"Unsupported task.steer guidance source: {guidance_source!r}")
        text = str(guidance_text or "").strip()
        if not text:
            raise ValueError("task.steer guidance action requires non-empty text")
        if len(text) > _LONG_TEXT_MAX:
            text = text[:_LONG_TEXT_MAX]
        action_obj = {
            "type": "guidance",
            "source": source,
            "text": text,
        }
        if attachments:
            encoded_atts = [dict(item) for item in attachments[:_MAX_STEER_ATTACHMENTS]]
            if encoded_atts:
                action_obj["attachments"] = encoded_atts
        if replied_message is not None:
            action_obj["replied_message"] = _encode_replied_message(replied_message)

    body: dict[str, Any] = {
        "task_id": cleaned_task_id,
        "steer_id": normalized_steer_id,
        "action": action_obj,
    }
    if person_steering_id and str(person_steering_id).strip():
        body["person_steering_id"] = normalize_control_id(str(person_steering_id), prefix="psteer")
    return body


def decode_task_steer(verified: VerifiedFrame) -> DecodedTaskSteer:
    """Decode a verified protocol 1 ``task.steer`` frame."""

    body = verified.raw.get("body")
    if not isinstance(body, Mapping):
        raise ValueError("task.steer frame body must be a mapping")
    task_id = str(body["task_id"]).strip()
    steer_id = str(body["steer_id"]).strip()
    raw_person_steer = body.get("person_steering_id")
    person_steering_id = (
        str(raw_person_steer).strip()
        if isinstance(raw_person_steer, str) and raw_person_steer.strip()
        else None
    )
    action = body.get("action")
    if not isinstance(action, Mapping):
        raise ValueError("task.steer body must include action mapping")
    action_type = str(action.get("type") or "").strip()
    if action_type not in VALID_STEER_ACTIONS:
        raise ValueError(f"Unsupported task.steer action.type: {action_type!r}")
    guidance_source: Optional[str] = None
    guidance_text: Optional[str] = None
    attachments: tuple[dict[str, Any], ...] = ()
    replied_message: Optional[RepliedMessage] = None
    if action_type == "guidance":
        raw_source = action.get("source")
        guidance_source = str(raw_source).strip() if isinstance(raw_source, str) else None
        raw_text = action.get("text")
        guidance_text = str(raw_text) if isinstance(raw_text, str) else ""
        raw_atts = action.get("attachments")
        if isinstance(raw_atts, Sequence) and not isinstance(raw_atts, (str, bytes)):
            attachments = tuple(dict(item) for item in raw_atts if isinstance(item, Mapping))
        replied_message = _decode_replied_message(action.get("replied_message"))

    sender_agent_id, sender_runtime, is_ts, is_lead = _verified_sender_flags(verified)
    expires_at = parse_timestamp(str(verified.frame.expires_at))
    return DecodedTaskSteer(
        task_id=task_id,
        steer_id=steer_id,
        person_steering_id=person_steering_id,
        action_type=action_type,
        guidance_source=guidance_source,
        guidance_text=guidance_text,
        attachments=attachments,
        replied_message=replied_message,
        sender_agent_id=sender_agent_id,
        sender_runtime=sender_runtime,
        sender_is_team_services=is_ts,
        sender_is_lead=is_lead,
        expires_at=expires_at,
    )


def _expected_root_task_id(row: Any, task_info: Any) -> Optional[str]:
    if row is not None and getattr(row, "root_task_id", None):
        return str(row.root_task_id)
    if task_info is not None:
        persisted = str(getattr(task_info, "protocol1_root_task_id", "") or "").strip()
        if persisted:
            return persisted
        gw = getattr(getattr(task_info, "meta", None), "gateway_context", None)
        token = getattr(gw, "task_context", None)
        bound = getattr(token, "bound_to", None)
        bound_id = str(getattr(bound, "id", "") or "").strip()
        if bound_id:
            return bound_id
    return None


def _verify_optional_root_authority(
    verified: VerifiedFrame,
    *,
    task_id: str,
    expected_root_task_id: Optional[str],
    kind: str,
    logger: logging.Logger,
) -> None:
    if verified.authority is None:
        return
    bound_to = verified.authority.token.bound_to
    bound_type = getattr(bound_to, "type", None)
    bound_id = str(getattr(bound_to, "id", "") or "").strip()
    if bound_type != "root_task" or not bound_id:
        logger.warning(
            "Refused %s whose authority token is not a root_task token. "
            "event=protocol1_control_bad_authority kind=%s task_id=%s bound_type=%s",
            kind,
            kind,
            task_id,
            bound_type or "-",
        )
        raise DeliveryRefused("not_holder", task_id=task_id)
    if expected_root_task_id and bound_id != expected_root_task_id:
        logger.warning(
            "Refused %s whose authority root_task_id disagreed with task. "
            "event=protocol1_control_root_mismatch kind=%s task_id=%s expected_root=%s actual_root=%s",
            kind,
            kind,
            task_id,
            expected_root_task_id,
            bound_id,
        )
        raise DeliveryRefused("not_holder", task_id=task_id)


def _sender_is_authorized_for_task(
    verified: VerifiedFrame,
    *,
    row: Any,
    task_info: Any,
) -> bool:
    sender_agent_id, _runtime, is_ts, is_lead = _verified_sender_flags(verified)
    if is_ts or is_lead:
        return True
    if not sender_agent_id:
        return False
    if row is not None and row.requester_target == "agent" and row.requester_id == sender_agent_id:
        return True
    if task_info is not None:
        header = getattr(task_info, "header", None)
        from_agent = str(getattr(header, "from_agent_id", "") or "").strip()
        reply_key = str(getattr(header, "response_routing_key", "") or "").strip()
        if sender_agent_id in {from_agent, reply_key}:
            return True
    return False


def verify_task_stop_sender(
    verified: VerifiedFrame,
    *,
    team_custody_repo: Optional[TeamCustodyRepository],
    team_id: str,
    task_id: str,
    task_info: Any = None,
    logger: logging.Logger = _LOGGER,
) -> Any:
    """Verify ``task.stop`` sender and optional ``root_task`` authority binding; return custody row if present."""

    row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if not _sender_is_authorized_for_task(verified, row=row, task_info=task_info):
        logger.warning(
            "Holder refused unauthorized task.stop frame. "
            "event=holder_task_stop_unauthorized team_id=%s task_id=%s sender_agent=%s sender_runtime=%s",
            team_id,
            task_id,
            verified.frame.issuer.agent or "-",
            verified.frame.issuer.runtime,
        )
        raise DeliveryRefused("not_holder", task_id=task_id)
    _verify_optional_root_authority(
        verified,
        task_id=task_id,
        expected_root_task_id=_expected_root_task_id(row, task_info),
        kind="task.stop",
        logger=logger,
    )
    return row


def verify_task_steer_sender_and_holder(
    verified: VerifiedFrame,
    *,
    team_custody_repo: Optional[TeamCustodyRepository],
    team_id: str,
    task_id: str,
    receiver_agent_id: str,
    task_info: Any = None,
    logger: logging.Logger = _LOGGER,
) -> Any:
    """Verify ``task.steer`` sender, authority binding, and that ``receiver_agent_id`` holds ``task_id``."""

    row = team_custody_repo.get(team_id, task_id) if team_custody_repo is not None else None
    if not _sender_is_authorized_for_task(verified, row=row, task_info=task_info):
        logger.warning(
            "Holder refused unauthorized task.steer frame. "
            "event=holder_task_steer_unauthorized team_id=%s task_id=%s receiver=%s sender_agent=%s",
            team_id,
            task_id,
            receiver_agent_id,
            verified.frame.issuer.agent or "-",
        )
        raise DeliveryRefused("not_holder", task_id=task_id)
    _verify_optional_root_authority(
        verified,
        task_id=task_id,
        expected_root_task_id=_expected_root_task_id(row, task_info),
        kind="task.steer",
        logger=logger,
    )
    if row is not None:
        if row.is_terminal:
            raise DeliveryRefused("task_closed", task_id=task_id)
        if row.holder_agent_id is not None and row.holder_agent_id != receiver_agent_id:
            logger.warning(
                "Refused task.steer because another agent holds the task in team custody. "
                "event=holder_task_steer_not_holder team_id=%s task_id=%s receiver=%s holder=%s",
                team_id,
                task_id,
                receiver_agent_id,
                row.holder_agent_id,
            )
            raise DeliveryRefused(
                "not_holder",
                task_id=task_id,
                current_custody_token=row.custody_token if row.custody_token >= 1 else None,
            )
    return row


# -- per-task steering hold state ---------------------------------------------------


def _held_set(agent: Any) -> set[str]:
    held = getattr(agent, "_held_task_ids", None)
    if not isinstance(held, set):
        held = set()
        agent._held_task_ids = held
    return held


def _manager_held_set(agent: Any) -> Optional[set[str]]:
    manager = getattr(agent, "task_manager", None)
    if manager is None:
        return None
    held = getattr(manager, "_steering_held_task_ids", None)
    if not isinstance(held, set):
        held = set()
        try:
            manager._steering_held_task_ids = held
        except Exception:  # noqa: BLE001 - read-only stub
            return None
    return held


def _hold_events(agent: Any) -> dict[str, asyncio.Event]:
    events = getattr(agent, "_task_hold_release_events", None)
    if not isinstance(events, dict):
        events = {}
        agent._task_hold_release_events = events
    return events


def is_task_steering_held(agent_or_manager: Any, task_id: Optional[str]) -> bool:
    """Whether ``task_id`` is currently held by a protocol 1 ``task.steer(hold)``."""

    if not task_id:
        return False
    agent_held = getattr(agent_or_manager, "_held_task_ids", None)
    if isinstance(agent_held, set) and task_id in agent_held:
        return True
    mgr_held = getattr(agent_or_manager, "_steering_held_task_ids", None)
    if isinstance(mgr_held, set) and task_id in mgr_held:
        return True
    return False


def set_task_steering_hold(
    agent: Any,
    task_id: str,
    *,
    held: bool,
    steer_id: Optional[str] = None,
    person_steering_id: Optional[str] = None,
) -> bool:
    """Set or clear protocol 1 hold state on ``task_id``; return whether state changed."""

    agent_held = _held_set(agent)
    mgr_held = _manager_held_set(agent)
    events = _hold_events(agent)
    records = getattr(agent, "_task_hold_records", None)
    if not isinstance(records, dict):
        records = {}
        agent._task_hold_records = records

    if held:
        changed = task_id not in agent_held
        agent_held.add(task_id)
        if mgr_held is not None:
            mgr_held.add(task_id)
        ev = events.get(task_id)
        if ev is None:
            ev = asyncio.Event()
            events[task_id] = ev
        ev.clear()
        records[task_id] = {
            "steer_id": steer_id,
            "person_steering_id": person_steering_id,
            "held_at": format_timestamp(utc_now()),
        }
        return changed

    changed = task_id in agent_held
    agent_held.discard(task_id)
    if mgr_held is not None:
        mgr_held.discard(task_id)
    records.pop(task_id, None)
    ev = events.pop(task_id, None)
    if ev is not None:
        ev.set()
    return changed


def clear_task_steering_hold(agent: Any, task_id: str) -> bool:
    """Release and discard any active hold state when ``task_id`` ends or is cancelled."""

    return set_task_steering_hold(agent, task_id, held=False)


async def wait_while_task_held(agent: Any, task_id: Optional[str]) -> None:
    """Pause at a safe tool checkpoint while ``task_id`` is held (exits on release, guidance, or stop)."""

    if not task_id or not is_task_steering_held(agent, task_id):
        return
    events = _hold_events(agent)
    ev = events.get(task_id)
    if ev is None:
        ev = asyncio.Event()
        events[task_id] = ev
    await ev.wait()


# -- verified protocol 1 task.steer attachments (C06) -------------------------------


async def verify_and_keep_protocol1_steer_attachments(
    agent: Any,
    task_info: Any,
    raw_attachments: Sequence[Mapping[str, Any]],
    *,
    steer_id: str,
    blob_store: Optional[BlobStore],
    logger: logging.Logger = _LOGGER,
) -> list[UserTaskAttachment]:
    """Verify ``UA1_BLOBS`` attachments on a verified ``task.steer`` and record them on the worker task (C06).

    Unlike gateway->lead ``TaskSteering`` attachments (which run ``steering_files_check`` and
    refuse ``parent_task_id is not None``), protocol 1 ``task.steer`` frames are cryptographically
    signed by the verified requester/lead and carry ``UA1_BLOBS`` blob references whose SHA-256
    digest and byte size are verified directly against ``BlobStore``.
    """

    if not raw_attachments:
        return []
    task_id = task_info.task.task_id
    if blob_store is None:
        logger.warning(
            "Refused protocol 1 task.steer with attachments because UA1_BLOBS is unavailable. "
            "event=task_steer_blob_store_unavailable agent_id=%s task_id=%s steer_id=%s",
            getattr(agent, "id", "-"),
            task_id,
            steer_id,
        )
        raise DeliveryRefused("task_unknown", task_id=task_id)

    verified_attachments: list[UserTaskAttachment] = []
    for raw_item in raw_attachments:
        try:
            decoded_att = decode_protocol1_attachment(raw_item)
            blob_ref = raw_item.get("blob")
            if not isinstance(blob_ref, Mapping):
                raise BlobCorrupted("task.steer attachment missing blob reference")
            await fetch_verified_blob(
                blob_store,
                blob_ref,
                max_bytes=MAX_TASK_ATTACHMENT_BYTES,
            )
        except (ValueError, BlobCorrupted, BlobTooLarge, BlobDeleted, BlobNotFound) as exc:
            logger.warning(
                "Refused protocol 1 task.steer because an attachment blob failed verification. "
                "event=task_steer_blob_refused agent_id=%s task_id=%s steer_id=%s error=%s",
                getattr(agent, "id", "-"),
                task_id,
                steer_id,
                exc,
            )
            raise DeliveryRefused("task_unknown", task_id=task_id) from exc
        verified_attachments.append(decoded_att)

    names = ", ".join(att.filename for att in verified_attachments)
    details = task_files_details(
        verified_attachments,
        message_id=steer_id,
        message_type="task.steer",
    )
    entry = await _run_tm_op(
        agent.task_manager,
        agent.task_manager.append_history_entry,
        task_id,
        f"Files sent with protocol 1 steering accepted: {names}",
        entry_type=TaskHistoryType.TASK_EVENT,
        importance=TaskHistoryImportance.NORMAL,
        details=details,
    )
    if entry is None:
        raise DeliveryRefused("task_closed", task_id=task_id)
    return verified_attachments


async def apply_protocol1_task_steer(
    agent: Any,
    *,
    task_info: Any,
    decoded: DecodedTaskSteer,
    blob_store: Optional[BlobStore],
    logger: logging.Logger = _LOGGER,
) -> str:
    """Apply a verified ``task.steer`` (``hold``, ``guidance``, or ``release``) to an admitted task."""

    from custom_agents.pending_work_runtime import schedule_pending_work
    from custom_agents.task_steering_runtime import (
        _record_guidance_history,
        _saved_proactive_guidance,
    )

    task_id = task_info.task.task_id
    if decoded.action_type == "hold":
        set_task_steering_hold(
            agent,
            task_id,
            held=True,
            steer_id=decoded.steer_id,
            person_steering_id=decoded.person_steering_id,
        )
        entry = await _run_tm_op(
            agent.task_manager,
            agent.task_manager.append_history_entry,
            task_id,
            "Task held at next safe checkpoint by protocol 1 steering.",
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": STEERING_HOLD_APPLIED_EVENT,
                "steer_id": decoded.steer_id,
                "person_steering_id": decoded.person_steering_id,
                "sender": decoded.sender_agent_id or decoded.sender_runtime,
            },
        )
        if entry is None:
            clear_task_steering_hold(agent, task_id)
            raise DeliveryRefused("task_closed", task_id=task_id)
        return "held"

    if decoded.action_type == "release":
        was_held = set_task_steering_hold(agent, task_id, held=False)
        entry = await _run_tm_op(
            agent.task_manager,
            agent.task_manager.append_history_entry,
            task_id,
            "Task hold released by protocol 1 steering.",
            entry_type=TaskHistoryType.TASK_EVENT,
            importance=TaskHistoryImportance.HIGH,
            details={
                "event": STEERING_RELEASE_APPLIED_EVENT,
                "steer_id": decoded.steer_id,
                "person_steering_id": decoded.person_steering_id,
                "sender": decoded.sender_agent_id or decoded.sender_runtime,
            },
        )
        if entry is None:
            raise DeliveryRefused("task_closed", task_id=task_id)
        if was_held and task_id in list(getattr(agent.task_manager.task_state, "task_queue", ()) or ()):
            schedule_pending_work(agent)
        return "released"

    # action_type == "guidance"
    text = (decoded.guidance_text or "").strip()
    if not text:
        raise DeliveryRefused("task_unknown", task_id=task_id)
    seen = getattr(agent, "_processed_task_steering_ids", None)
    if not isinstance(seen, set):
        seen = set()
        agent._processed_task_steering_ids = seen
    _saved, saved_keys = _saved_proactive_guidance(task_info)
    if decoded.steer_id in seen or decoded.steer_id in saved_keys:
        set_task_steering_hold(agent, task_id, held=False)
        return "duplicate_guidance"

    verified_attachments = await verify_and_keep_protocol1_steer_attachments(
        agent,
        task_info,
        decoded.attachments,
        steer_id=decoded.steer_id,
        blob_store=blob_store,
        logger=logger,
    )
    steering = TaskSteering(
        steering_id=decoded.steer_id,
        steering_type=TaskSteeringType.PROACTIVE_GUIDANCE,
        target_task_id=task_id,
        conversation_id=getattr(getattr(task_info, "meta", None), "conversation_id", None),
        guidance_text=text,
        attachments=verified_attachments,
        replied_message=decoded.replied_message,
        status=TaskSteeringStatus.ACCEPTED,
        idempotency_key=decoded.steer_id,
    )
    recorded = await _record_guidance_history(agent, task_id, steering, applied=False)
    if not recorded:
        raise DeliveryRefused("task_closed", task_id=task_id)
    seen.add(decoded.steer_id)
    pending_map = getattr(agent, "_pending_proactive_task_steering", None)
    if not isinstance(pending_map, dict):
        pending_map = {}
        agent._pending_proactive_task_steering = pending_map
    pending_map.setdefault(task_id, []).append(steering)
    # Guidance clears any active hold and wakes queued/paused execution (wakes_model: always).
    set_task_steering_hold(agent, task_id, held=False)
    schedule_pending_work(agent)
    return "guidance_applied"


# -- control-plane coordinator ------------------------------------------------------


class Protocol1ControlCoordinator:
    """Coordinate inbound ``task.stop`` and ``task.steer`` with per-task locks and early-frame buffers."""

    def __init__(
        self,
        *,
        agent_id: str,
        max_early_entries: int = DEFAULT_MAX_EARLY_CONTROL_ENTRIES,
        max_stopped_entries: int = DEFAULT_MAX_STOPPED_TASK_ENTRIES,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._agent_id = agent_id
        self._max_early_entries = max(16, int(max_early_entries))
        self._max_stopped_entries = max(32, int(max_stopped_entries))
        self._clock = clock
        self._logger = logger
        self._early_stops: OrderedDict[str, EarlyStopEntry] = OrderedDict()
        self._early_steers: OrderedDict[str, list[DecodedTaskSteer]] = OrderedDict()
        self._stopped_tasks: OrderedDict[str, datetime] = OrderedDict()
        self._task_locks: dict[str, asyncio.Lock] = {}
        self._task_lock_refs: dict[str, int] = {}

    @contextlib.asynccontextmanager
    async def _task_lock(self, task_id: str) -> Any:
        lock = self._task_locks.get(task_id)
        if lock is None:
            lock = asyncio.Lock()
            self._task_locks[task_id] = lock
        self._task_lock_refs[task_id] = self._task_lock_refs.get(task_id, 0) + 1
        try:
            async with lock:
                yield
        finally:
            remaining = self._task_lock_refs.get(task_id, 1) - 1
            if remaining <= 0:
                self._task_lock_refs.pop(task_id, None)
                self._task_locks.pop(task_id, None)
            else:
                self._task_lock_refs[task_id] = remaining

    def _prune_expired(self) -> None:
        now = _utc(self._clock())
        expired_stops = [tid for tid, entry in self._early_stops.items() if entry.expires_at <= now]
        for tid in expired_stops:
            self._early_stops.pop(tid, None)
        expired_steer_tasks: list[str] = []
        for tid, items in self._early_steers.items():
            kept = [item for item in items if item.expires_at > now]
            if kept:
                self._early_steers[tid] = kept
            else:
                expired_steer_tasks.append(tid)
        for tid in expired_steer_tasks:
            self._early_steers.pop(tid, None)

    def record_task_stopped(self, task_id: str) -> None:
        self._early_stops.pop(task_id, None)
        self._early_steers.pop(task_id, None)
        self._stopped_tasks[task_id] = _utc(self._clock())
        self._stopped_tasks.move_to_end(task_id)
        while len(self._stopped_tasks) > self._max_stopped_entries:
            self._stopped_tasks.popitem(last=False)

    def is_task_stopped(self, task_id: str) -> bool:
        return task_id in self._stopped_tasks

    def consume_early_stop(self, task_id: str) -> Optional[EarlyStopEntry]:
        self._prune_expired()
        return self._early_stops.pop(task_id, None)

    def consume_early_steers(self, task_id: str) -> list[DecodedTaskSteer]:
        self._prune_expired()
        return self._early_steers.pop(task_id, [])

    def _buffer_early_stop(self, decoded: DecodedTaskStop) -> None:
        self._prune_expired()
        if decoded.expires_at <= _utc(self._clock()):
            return
        self._early_steers.pop(decoded.task_id, None)
        self._early_stops[decoded.task_id] = EarlyStopEntry(
            task_id=decoded.task_id,
            stop_id=decoded.stop_id,
            reason=decoded.reason,
            cascade_to_subtasks=decoded.cascade_to_subtasks,
            expires_at=decoded.expires_at,
        )
        self._early_stops.move_to_end(decoded.task_id)
        while len(self._early_stops) > self._max_early_entries:
            self._early_stops.popitem(last=False)

    def _buffer_early_steer(self, decoded: DecodedTaskSteer) -> None:
        self._prune_expired()
        if decoded.expires_at <= _utc(self._clock()):
            return
        bucket = self._early_steers.setdefault(decoded.task_id, [])
        if any(existing.steer_id == decoded.steer_id for existing in bucket):
            return
        bucket.append(decoded)
        if len(bucket) > DEFAULT_MAX_EARLY_STEERS_PER_TASK:
            del bucket[:-DEFAULT_MAX_EARLY_STEERS_PER_TASK]
        self._early_steers.move_to_end(decoded.task_id)
        while len(self._early_steers) > self._max_early_entries:
            self._early_steers.popitem(last=False)

    async def handle_task_stop(
        self,
        decoded: DecodedTaskStop,
        verified: VerifiedFrame,
        *,
        agent: Any,
        team_custody_repo: Optional[TeamCustodyRepository],
        team_id: str,
    ) -> str:
        """Handle one verified protocol 1 ``task.stop`` on ``work.control.<agent>`` (C16(1))."""

        from custom_agents.control_runtime import stop_task_execution

        async with self._task_lock(decoded.task_id):
            task_info = await _run_tm_op(agent.task_manager, agent.task_manager.get_task_info, decoded.task_id)
            verify_task_stop_sender(
                verified,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                task_info=task_info,
                logger=self._logger,
            )
            # C16(1): requester primary stop_id and team_services forward fwd:<hash> both pass
            # replay checks; key local stop idempotency on task_id so at most one stop & result runs.
            if decoded.task_id in self._stopped_tasks:
                self._logger.info(
                    "Ignored duplicate task.stop for task already stopped locally. "
                    "event=protocol1_task_stop_duplicate_task agent_id=%s task_id=%s stop_id=%s",
                    self._agent_id,
                    decoded.task_id,
                    decoded.stop_id,
                )
                return "already_stopped"

            if task_info is not None:
                is_terminal = await _run_tm_op(
                    agent.task_manager,
                    agent.task_manager.is_terminal_state,
                    task_info.state,
                )
                if is_terminal:
                    self.record_task_stopped(decoded.task_id)
                    return "already_terminal"
                clear_task_steering_hold(agent, decoded.task_id)
                reason = decoded.reason or "Task stopped by requester."
                awaiting_custody = bool(getattr(task_info, "awaiting_custody", False))
                coordinator = getattr(agent, "_protocol1_custody_coordinator", None)
                if coordinator is not None:
                    coordinator.record_task_closed(decoded.task_id)
                await stop_task_execution(
                    agent,
                    task_info=task_info,
                    reason=reason,
                    cascade_to_subtasks=decoded.cascade_to_subtasks,
                    command_id=decoded.stop_id,
                    # Do not emit task.result when custody was never confirmed yet.
                    send_response=not awaiting_custody,
                )
                self.record_task_stopped(decoded.task_id)
                return "stopped_unconfirmed" if awaiting_custody else "stopped"

            archived = await _run_tm_op(
                agent.task_manager,
                agent.task_manager.get_task_from_db,
                decoded.task_id,
            )
            if archived is not None:
                self.record_task_stopped(decoded.task_id)
                return "already_archived"

            self._buffer_early_stop(decoded)
            self._logger.info(
                "Buffered early task.stop arriving before task.request admission. "
                "event=protocol1_early_task_stop_buffered agent_id=%s task_id=%s stop_id=%s",
                self._agent_id,
                decoded.task_id,
                decoded.stop_id,
            )
            return "buffered_early_stop"

    async def handle_task_steer(
        self,
        decoded: DecodedTaskSteer,
        verified: VerifiedFrame,
        *,
        agent: Any,
        team_custody_repo: Optional[TeamCustodyRepository],
        team_id: str,
        blob_store: Optional[BlobStore],
    ) -> str:
        """Handle one verified protocol 1 ``task.steer`` on ``work.control.<agent>``."""

        async with self._task_lock(decoded.task_id):
            task_info = await _run_tm_op(agent.task_manager, agent.task_manager.get_task_info, decoded.task_id)
            verify_task_steer_sender_and_holder(
                verified,
                team_custody_repo=team_custody_repo,
                team_id=team_id,
                task_id=decoded.task_id,
                receiver_agent_id=self._agent_id,
                task_info=task_info,
                logger=self._logger,
            )
            if decoded.task_id in self._stopped_tasks or decoded.task_id in self._early_stops:
                raise DeliveryRefused("task_closed", task_id=decoded.task_id)

            if task_info is None:
                archived = await _run_tm_op(
                    agent.task_manager,
                    agent.task_manager.get_task_from_db,
                    decoded.task_id,
                )
                if archived is not None:
                    raise DeliveryRefused("task_closed", task_id=decoded.task_id)
                self._buffer_early_steer(decoded)
                self._logger.info(
                    "Buffered early task.steer arriving before task.request admission. "
                    "event=protocol1_early_task_steer_buffered agent_id=%s task_id=%s steer_id=%s action=%s",
                    self._agent_id,
                    decoded.task_id,
                    decoded.steer_id,
                    decoded.action_type,
                )
                return "buffered_early_steer"

            is_terminal = await _run_tm_op(
                agent.task_manager,
                agent.task_manager.is_terminal_state,
                task_info.state,
            )
            if is_terminal:
                raise DeliveryRefused("task_closed", task_id=decoded.task_id)

            return await apply_protocol1_task_steer(
                agent,
                task_info=task_info,
                decoded=decoded,
                blob_store=blob_store,
                logger=self._logger,
            )


# -- outbound agent helpers ---------------------------------------------------------


def _require_work_bridge(agent: Any, kind: str) -> Any:
    bridge = getattr(agent, "_protocol1_work_bridge", None)
    if bridge is None:
        raise RuntimeError(
            f"Cannot send protocol 1 {kind} for agent {getattr(agent, 'id', '-')} "
            "without an attached protocol 1 work bridge."
        )
    return bridge


async def send_protocol1_task_stop(
    agent: Any,
    *,
    task_id: str,
    reason: str,
    holder_agent_id: Optional[str] = None,
    stop_id: Optional[str] = None,
    cascade_to_subtasks: bool = True,
    authority: Optional[Any] = None,
) -> PublishAttemptResult:
    """Send a signed protocol 1 ``task.stop`` to ``holder_agent_id`` (with ``work.team`` copy) or directly to ``work.team``."""

    bridge = _require_work_bridge(agent, "task.stop")
    resolved_stop_id = stop_id or deterministic_stop_id(task_id)
    bridge_clock = getattr(bridge, "_clock", utc_now)
    live_authority = extract_unexpired_authority(
        authority,
        now=bridge_clock() if callable(bridge_clock) else utc_now(),
    )
    result: PublishAttemptResult = await bridge.send_task_stop(
        task_id=task_id,
        stop_id=resolved_stop_id,
        reason=reason,
        cascade_to_subtasks=cascade_to_subtasks,
        holder_agent_id=holder_agent_id,
        authority=live_authority,
    )
    return result


async def send_protocol1_task_steer(
    agent: Any,
    *,
    holder_agent_id: str,
    task_id: str,
    steer_id: str,
    action_type: str,
    guidance_source: Optional[str] = None,
    guidance_text: Optional[str] = None,
    attachments: Sequence[UserTaskAttachment | Mapping[str, Any]] = (),
    replied_message: Optional[RepliedMessage | Mapping[str, Any]] = None,
    person_steering_id: Optional[str] = None,
    authority: Optional[Any] = None,
) -> PublishAttemptResult:
    """Send a signed protocol 1 ``task.steer`` (``hold``, ``guidance``, or ``release``) to ``holder_agent_id``."""

    bridge = _require_work_bridge(agent, "task.steer")
    bridge_clock = getattr(bridge, "_clock", utc_now)
    live_authority = extract_unexpired_authority(
        authority,
        now=bridge_clock() if callable(bridge_clock) else utc_now(),
    )
    result: PublishAttemptResult = await bridge.send_task_steer(
        holder_agent_id=holder_agent_id,
        task_id=task_id,
        steer_id=steer_id,
        action_type=action_type,
        guidance_source=guidance_source,
        guidance_text=guidance_text,
        attachments=attachments,
        replied_message=replied_message,
        person_steering_id=person_steering_id,
        authority=live_authority,
    )
    return result


__all__ = [
    "DEFAULT_MAX_EARLY_CONTROL_ENTRIES",
    "DEFAULT_MAX_EARLY_STEERS_PER_TASK",
    "DEFAULT_MAX_STOPPED_TASK_ENTRIES",
    "DecodedTaskSteer",
    "DecodedTaskStop",
    "EarlyStopEntry",
    "Protocol1ControlCoordinator",
    "STEERING_HOLD_APPLIED_EVENT",
    "STEERING_RELEASE_APPLIED_EVENT",
    "VALID_GUIDANCE_SOURCES",
    "VALID_STEER_ACTIONS",
    "apply_protocol1_task_steer",
    "build_task_steer_body",
    "build_task_stop_body",
    "clear_task_steering_hold",
    "decode_task_steer",
    "decode_task_stop",
    "deterministic_steer_id",
    "deterministic_stop_id",
    "extract_unexpired_authority",
    "is_task_steering_held",
    "normalize_control_id",
    "send_protocol1_task_steer",
    "send_protocol1_task_stop",
    "set_task_steering_hold",
    "verify_and_keep_protocol1_steer_attachments",
    "verify_task_steer_sender_and_holder",
    "verify_task_stop_sender",
    "wait_while_task_held",
]
