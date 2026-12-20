"""Team-services custody state machine for protocol 1 tasks on ``work.team``.

Processes durable frames on ``UA1_TEAM_WORK_<team>``:
- ``task.request`` copy -> records queued custody row (preserving Decision 43 authority token),
  mirrors ``not_started`` entry in ``UA1_TEAM_VIEW_<team>``, and registers root-task blobs.
- ``task.claimed`` -> enforces Claims rule 2 and resolves racing claims atomically with outbox
  persistence: first valid claimant receives ``custody.confirmed`` (with ``custody_window`` and
  the stored ``AuthorityToken`` when present); later claimants receive ``custody.moved``
  (``reason='claimed_elsewhere'``); claims for expired copies receive ``custody.moved``
  (``reason='withdrawn'``). Claims arriving before the ``task.request`` copy raise
  ``DeferDelivery`` so JetStream retries cleanly without ERROR noise.
- ``task.result`` / ``task.handback`` / ``task.progress`` / ``task.account`` copies -> enforce
  sender-holder and ``custody_token`` invariants (raising ``DeliveryRefused`` on mismatch),
  scrub stored ``authority_token_json`` on terminal transitions while keeping immutable
  provenance columns (C03), emit signed failed ``task.result`` to ``work.edge.<edge>`` on
  edge-bound confirmation-timeout ``not_started`` handbacks (C01), and update/clean up
  ``UA1_TEAM_VIEW_<team>``.
- ``delivery.refused`` (``refused_kind="task.request"``, ``reason="edge_not_allowed"``) ->
  closes open (``queued`` or ``claimed``) custody rows to ``rejected`` when an eligible target
  or current holder refuses a top-level request (gateway submissions, gone-lead takeovers, or
  top-level agent-sent redispatches), emits a failed ``task.result`` with a plain retry message
  when ``requester_target == "edge"``, updates ``UA1_TEAM_VIEW_<team>``, and marks root blobs
  ended. Early refusals arriving before the ``task.request`` copy commits are stored and applied
  atomically when the matching copy arrives.
- Upkeep -> sweeps expired unsent copies (Step 1 open point), flushes dirty ``UA1_TEAM_VIEW_<team>``
  entries, and removes edge-terminal team-view entries whose 7-day fallback TTL elapsed.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Mapping, Optional, Sequence

from access_control.people_directory import PeopleDirectory
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import wire_dump, wire_optional
from custom_messages.wire.models import (
    TaskAccountBody,
    TaskClaimedBody,
    TaskHandbackBody,
    TaskProgressBody,
    TaskRequestBody,
    TaskResultBody,
    TaskStopBody,
)
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.values import parse_timestamp
from protocol1_durable.durable_outbox import Protocol1DurableOutbox
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused, DurableDelivery
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.blob_index_repository import AllowedRequestHolderRole
from storage.protocol1_durable_repository import DurableOutboxEntry, NewDurableOutboxEntry
from storage.protocol1_replay_ledger import ReplayStatus
from storage.team_custody_fsm import (
    STATE_CANCELLED,
    STATE_CLAIMED,
    STATE_REJECTED,
    STATE_WITHDRAWN,
)
from storage.team_custody_repository import (
    CustodyRequestRefused,
    CustodyStopResult,
    LateWorkRecord,
    NewTaskCustodyRequest,
    ScheduleOccurrenceHandbackSeed,
    TeamCustodyRepository,
    TeamTaskCustodyRecord,
    is_untransferred_legacy_migration,
)
from custom_messages.decisions_ahead import (
    DECISION_FORWARD_PROGRESS,
    DECISION_FORWARD_RESULT,
    DecisionAheadValidationError,
    validate_decisions_ahead,
)
from team_services.blobs import BlobService
from team_services.decisions_ahead import (
    build_forwarded_progress_notify_body,
    build_forwarded_root_task_result_body,
    find_decision_ahead,
    parse_decisions_ahead,
    serialize_decisions_ahead,
)
from storage.ledger_facts import (
    TeamLedgerFactPublisher,
    custody_confirmed_fact,
    decision_ahead_used_fact,
    late_work_fact,
    normalize_fact_id,
    steering_seen_fact,
)
from team_services.sessions import AGENT_SESSION, session_key
from team_services.stream_withdrawal import StreamWithdrawalService
from ua_kernel.ports.team_services import TeamViewTaskWriterHandle

_LOGGER = logging.getLogger(__name__)

CONNECTED_CUSTODY_WINDOW_SECONDS = 300
INTERMITTENT_CUSTODY_WINDOW_DAYS = 5
CLOCK_SKEW_SECONDS = 30
EARLY_CLAIM_DEFER_SECONDS = 0.1
_TERMINAL_OUTCOME_STATES = frozenset({"completed", "partial", "failed", "cancelled", "rejected"})


def custody_window_for_host(connection_class: str, now: datetime) -> dict[str, Any]:
    """Build a schema-valid ``custody_window`` matching the holder's certificate ``connection_class``."""

    if connection_class == "intermittent":
        ends_at = now.astimezone(timezone.utc) + timedelta(days=INTERMITTENT_CUSTODY_WINDOW_DAYS)
        return {"renewed_by": "reconnection", "ends_at": format_timestamp(ends_at)}
    return {"renewed_by": "host_record", "seconds": CONNECTED_CUSTODY_WINDOW_SECONDS}


def _utc_moment(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone.utc)


async def refresh_trust_revocations(
    *,
    installation: str,
    records: Optional[StateRecords],
    now: datetime,
) -> None:
    """Pull the latest ``revocations.<installation>`` from ``UA1_CERTS`` before revocation checks."""

    if records is None:
        return
    with contextlib.suppress(FrameRefused):
        await records.take_trust_record("revocations", f"revocations.{installation}", now=now)


async def holder_host_retired(
    row: TeamTaskCustodyRecord,
    *,
    installation: str,
    records: Optional[StateRecords],
    trust: PersistentTrustStore,
    now: datetime,
) -> bool:
    """Return True if the holder's runtime certificate is revoked."""

    runtime = row.holder_runtime_id
    if not runtime:
        return False
    await refresh_trust_revocations(installation=installation, records=records, now=now)
    with trust.lock:
        certs = trust.store.certificates_of_runtime(installation, runtime)
        if certs and trust.store.revoked(certs[-1]):
            return True
    if records is not None:
        prefix = f"host.{installation}.{runtime}."
        held_record = getattr(trust.store, "held_record", None)
        for key in await records.keys("certificate", prefix):
            if callable(held_record):
                with trust.lock:
                    if held_record("certificate", key) is not None:
                        continue
            with contextlib.suppress(FrameRefused):
                await records.take_trust_record("certificate", key, now=now)
    with trust.lock:
        certs = trust.store.certificates_of_runtime(installation, runtime)
        return bool(certs) and trust.store.revoked(certs[-1])


async def holder_session_ended(
    row: TeamTaskCustodyRecord,
    *,
    team_id: str,
    installation: str,
    records: Optional[StateRecords],
    trust: PersistentTrustStore,
    now: datetime,
) -> bool:
    """Return True if the holder's recorded ``agent_session`` has ended at ``now``."""

    sess_id = row.holder_session_id
    if not sess_id:
        return False
    if records is not None:
        with contextlib.suppress(FrameRefused):
            await records.take_trust_record(
                AGENT_SESSION,
                session_key(installation, team_id, sess_id),
                now=now,
            )
    with trust.lock:
        sess = trust.store.agent_session(installation, team_id, sess_id)
    return sess is not None and sess.ends_at <= now


async def custody_window_open_until(
    row: TeamTaskCustodyRecord,
    *,
    team_id: str,
    installation: Optional[str],
    records: Optional[StateRecords],
    trust: Optional[PersistentTrustStore],
    now: datetime,
    latest_host_issued_at: Callable[[Optional[str], datetime], datetime],
    observe_host_issued_at: Optional[Callable[[str, datetime], None]] = None,
    logger: logging.Logger = _LOGGER,
) -> Optional[datetime]:
    """Return the UTC end of ``row``'s open custody window, or ``None`` if expired or holder is gone.

    Shared single source of truth used by both ``CustodyOperations`` (``custody.decide``) and
    ``TeamCustodyService.maintain()`` (dead-holder ``stop_requested`` sweep).
    """

    now_utc = _utc_moment(now)
    # Pre-0.10 migrated rows lack protocol 1 holder runtime/session metadata only until first 0.10 takeover (F18 / C58).
    if row.state != STATE_CLAIMED or is_untransferred_legacy_migration(row):
        return None

    if trust is not None and installation:
        if await holder_host_retired(
            row,
            installation=installation,
            records=records,
            trust=trust,
            now=now_utc,
        ):
            return None
        if await holder_session_ended(
            row,
            team_id=team_id,
            installation=installation,
            records=records,
            trust=trust,
            now=now_utc,
        ):
            return None

    window = row.custody_window or {
        "renewed_by": "host_record",
        "seconds": CONNECTED_CUSTODY_WINDOW_SECONDS,
    }
    if window.get("renewed_by") == "reconnection" or (
        "ends_at" in window and "seconds" not in window and window.get("renewed_by") != "host_record"
    ):
        raw_ends_at = str(window["ends_at"]).strip()
        ends_at = datetime.fromisoformat(raw_ends_at.replace("Z", "+00:00"))
        if ends_at.tzinfo is None:
            ends_at = ends_at.replace(tzinfo=timezone.utc)
        else:
            ends_at = ends_at.astimezone(timezone.utc)
        window_end = ends_at + timedelta(seconds=CLOCK_SKEW_SECONDS)
        return window_end if now_utc < window_end else None

    seconds = int(window.get("seconds") or CONNECTED_CUSTODY_WINDOW_SECONDS)
    holder_runtime = row.holder_runtime_id
    if holder_runtime and records is not None:
        try:
            stored_host = await records.read_report("host", holder_runtime, now=now_utc)
        except FrameRefused as refused:
            if refused.code == "revoked":
                return None
            logger.warning(
                "Refused UA1_HOSTS record during custody window check. "
                "event=custody_host_record_refused team=%s runtime=%s code=%s",
                team_id,
                holder_runtime,
                refused.code,
            )
            stored_host = None
        if stored_host is not None and observe_host_issued_at is not None:
            observe_host_issued_at(
                holder_runtime,
                parse_timestamp(stored_host.record.document.issued_at),
            )

    latest_issued = latest_host_issued_at(
        holder_runtime,
        row.claimed_at or row.updated_at,
    )
    window_end = _utc_moment(latest_issued) + timedelta(seconds=seconds + CLOCK_SKEW_SECONDS)
    return window_end if now_utc < window_end else None


def forwarded_stop_id(stop_id: str, holder_agent_id: str) -> str:
    """Derive a deterministic, ``record_id``-valid ``stop_id`` for ``team_services``-forwarded ``task.stop`` (C11).

    Distinct from the requester's ``stop_id`` so:
    - JetStream's stream-wide ``Nats-Msg-Id`` dedup window on ``UA1_PART_<team>~<p>`` never drops a
      forwarded stop aimed at a different holder on the same partition;
    - a holder receiving both the requester's primary and ``team_services``'s forwarded stop never
      hits ``ReplayStatus.CONFLICT`` (different issuer/frame_digest under the same idempotency key);
    - ``team_services``'s own ``work.team`` loopback copy carries a distinct idempotency key from the
      requester's ``work.team`` copy, avoiding ``ReplayStatus.CONFLICT`` outside the 2-minute dedup window.
    """

    digest = hashlib.sha256(f"{stop_id}\0{holder_agent_id}".encode("utf-8")).hexdigest()[:32]
    return f"fwd:{digest}"


def live_authority_token(
    token: Optional[Mapping[str, Any]],
    now: datetime,
) -> Optional[Mapping[str, Any]]:
    """Return ``token`` only if its ``expires_at`` is strictly in the future at ``now`` (C04)."""

    if not isinstance(token, Mapping):
        return None
    raw_exp = token.get("expires_at")
    if not isinstance(raw_exp, str) or not raw_exp:
        return None
    try:
        expires_at = parse_timestamp(raw_exp)
    except (ValueError, TypeError):
        return None
    now_utc = now.replace(tzinfo=timezone.utc) if now.tzinfo is None else now.astimezone(timezone.utc)
    if expires_at <= now_utc:
        return None
    return token


def _copy_expiry(verified: Any) -> Optional[datetime]:
    candidates: list[datetime] = []
    frame_exp = getattr(verified.frame, "expires_at", None)
    if isinstance(frame_exp, datetime):
        candidates.append(frame_exp.astimezone(timezone.utc))
    else:
        raw_exp = verified.raw.get("expires_at")
        if isinstance(raw_exp, str) and raw_exp:
            candidates.append(parse_timestamp(raw_exp))
    auth = verified.raw.get("authority")
    if isinstance(auth, Mapping):
        raw_auth_exp = auth.get("expires_at")
        if isinstance(raw_auth_exp, str) and raw_auth_exp:
            candidates.append(parse_timestamp(raw_auth_exp))
    return min(candidates) if candidates else None


def _allowed_holder_role_for_request_copy(verified: Any) -> Optional[AllowedRequestHolderRole]:
    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    if "gateway" in cert_roles:
        return "lead"
    return None


def _task_result_sender_flags(verified: Any) -> tuple[bool, bool]:
    cert_roles = set(verified.certificate.roles) if verified.certificate is not None else set()
    session = verified.session
    raw_agent = verified.frame.issuer.agent
    has_agent = isinstance(raw_agent, str) and bool(raw_agent.strip())
    sender_is_team_services = "team_services" in cert_roles and not has_agent
    sender_is_lead = "lead_host" in cert_roles and session is not None and session.agent_role == "lead"
    return sender_is_lead, sender_is_team_services


def _extract_request_fields(
    team_id: str,
    delivery: DurableDelivery,
    now: datetime,
    *,
    allowed_topologies: Sequence[str] = ("hub_and_spoke",),
) -> NewTaskCustodyRequest:
    verified = delivery.verified
    if not isinstance(verified.body, TaskRequestBody):
        raise DeliveryRefused("task_unknown")
    body = verified.body
    work = body.work

    task_id = str(body.task_id or "")
    root_task_id = str(work.root_task_id or task_id)
    parent_raw = wire_optional(work.parent_task_id)
    parent_task_id = str(parent_raw) if isinstance(parent_raw, str) and parent_raw else None
    if parent_task_id is None and task_id and root_task_id and task_id != root_task_id:
        _LOGGER.warning(
            "Refused top-level task.request copy whose task_id does not match work.root_task_id. "
            "event=team_custody_request_root_mismatch team=%s task_id=%s root_task_id=%s runtime=%s",
            team_id,
            task_id,
            root_task_id,
            verified.frame.issuer.runtime,
        )
        raise DeliveryRefused("edge_not_allowed", task_id=task_id)
    origin = str(work.origin or "delegation")
    reply_to = work.reply_to
    requester_target = str(reply_to.target or "agent")
    requester_id = str(reply_to.id or "") or str(verified.frame.issuer.agent or verified.frame.issuer.runtime)

    target = wire_optional(body.target)
    if target is not None and target.kind and target.id:
        target_kind = str(target.kind)
        target_id = str(target.id)
    else:
        # Backward-safe fallback when an existing Step 6a test omits optional body.target.
        target_kind = "agent"
        target_id = ""

    # F2: Enforce strict sender-role vs origin/reply_to/requester/target invariants on work.team.
    cert_roles = frozenset(verified.certificate.roles) if verified.certificate is not None else frozenset()
    session = verified.session
    raw_issuer_agent = verified.frame.issuer.agent
    issuer_agent = str(raw_issuer_agent).strip() if isinstance(raw_issuer_agent, str) and raw_issuer_agent.strip() else None
    session_role = (
        str(session.agent_role)
        if session is not None and isinstance(getattr(session, "agent_role", None), str)
        else None
    )
    sender_is_gateway = "gateway" in cert_roles
    sender_is_lead_host = "lead_host" in cert_roles
    sender_is_team_services = "team_services" in cert_roles and issuer_agent is None
    sender_is_scheduler = "scheduler" in cert_roles and issuer_agent is None
    sender_is_edge_adapter = "edge_adapter" in cert_roles and not (
        sender_is_gateway or sender_is_lead_host or sender_is_team_services or sender_is_scheduler
    )

    auth_cert = getattr(verified.authority, "certificate", None) if verified.authority is not None else None
    auth_issuer_roles = (
        frozenset(getattr(auth_cert, "roles", ()) or ())
        if auth_cert is not None
        else frozenset()
    )
    auth_bound = (
        getattr(getattr(verified.authority, "token", None), "bound_to", None)
        if verified.authority is not None
        else None
    )
    raw_auth_bound_type = getattr(auth_bound, "type", None) if auth_bound is not None else None
    auth_bound_type = str(raw_auth_bound_type) if isinstance(raw_auth_bound_type, str) and raw_auth_bound_type else None
    lead_scheduled_edge_pool = (
        sender_is_lead_host
        and session_role == "lead"
        and origin in {"schedule_run", "system_work"}
        and target_kind == "pool"
        and "scheduler" in auth_issuer_roles
        and auth_bound_type == "root_task"
    )

    if origin == "person_request" and not sender_is_gateway:
        _LOGGER.warning(
            "Refused non-gateway task.request copy claiming origin='person_request'. "
            "event=team_custody_request_role_refused team=%s task_id=%s runtime=%s roles=%s",
            team_id,
            task_id or "-",
            verified.frame.issuer.runtime,
            sorted(cert_roles),
        )
        raise DeliveryRefused("edge_not_allowed", task_id=task_id or None)
    if requester_target == "edge" and not (sender_is_gateway or lead_scheduled_edge_pool):
        _LOGGER.warning(
            "Refused non-gateway task.request copy claiming reply_to.target='edge'. "
            "event=team_custody_request_role_refused team=%s task_id=%s runtime=%s roles=%s",
            team_id,
            task_id or "-",
            verified.frame.issuer.runtime,
            sorted(cert_roles),
        )
        raise DeliveryRefused("edge_not_allowed", task_id=task_id or None)
    if sender_is_edge_adapter:
        _LOGGER.warning(
            "Refused edge_adapter task.request copy on work.team (outside adapters cannot register team tasks). "
            "event=team_custody_request_role_refused team=%s task_id=%s runtime=%s target=%s:%s",
            team_id,
            task_id or "-",
            verified.frame.issuer.runtime,
            target_kind,
            target_id or "-",
        )
        raise DeliveryRefused("edge_not_allowed", task_id=task_id or None)
    if requester_target == "agent" and not (sender_is_team_services or sender_is_scheduler):
        is_lead_requester = (
            sender_is_lead_host
            and session_role == "lead"
            and issuer_agent is not None
            and requester_id == issuer_agent
        )
        is_valid_nested_worker = False
        work_topology = wire_optional(work.topology)
        if (
            not is_lead_requester
            and session_role == "worker"
            and issuer_agent is not None
            and requester_id == issuer_agent
            and "nested" in set(allowed_topologies)
            and str(work_topology or "").strip() == "nested"
            and parent_task_id is not None
        ):
            from custom_agents.nested_delegation import validate_nested_delegation

            nested_err = validate_nested_delegation(
                wire_dump(work),
                task_id=task_id,
                issuer_agent=issuer_agent,
                issuer_role="worker",
                target_kind=target_kind,
                target_id=target_id,
            )
            if nested_err is None:
                is_valid_nested_worker = True
        if not (is_lead_requester or is_valid_nested_worker):
            _LOGGER.warning(
                "Refused task.request copy with unauthorized or spoofed agent requester_id. "
                "event=team_custody_request_requester_refused team=%s task_id=%s runtime=%s "
                "issuer_agent=%s requester_id=%s session_role=%s roles=%s",
                team_id,
                task_id or "-",
                verified.frame.issuer.runtime,
                issuer_agent or "-",
                requester_id or "-",
                session_role or "-",
                sorted(cert_roles),
            )
            raise DeliveryRefused("edge_not_allowed", task_id=task_id or None)

    raw_auth = verified.raw.get("authority")
    auth_dict = dict(raw_auth) if isinstance(raw_auth, Mapping) else None
    request_id = task_id
    person_ref: Optional[str] = None
    schedule_id: Optional[str] = None
    if verified.authority is not None:
        token = verified.authority.token
        bound_req = getattr(token.bound_to, "request_id", None)
        if isinstance(bound_req, str) and bound_req:
            request_id = bound_req
        if isinstance(token.person, str) and token.person:
            person_ref = token.person
        if isinstance(token.schedule_id, str) and token.schedule_id:
            schedule_id = token.schedule_id

    objective_raw = wire_optional(work.objective_id)
    objective_id = str(objective_raw) if isinstance(objective_raw, str) and objective_raw else None
    delivery_ref_raw = wire_optional(work.delivery_ref)
    delivery_ref = str(delivery_ref_raw) if isinstance(delivery_ref_raw, str) and delivery_ref_raw else None
    conv_raw = wire_optional(work.conversation_id)
    conversation_id = str(conv_raw) if isinstance(conv_raw, str) and conv_raw else None
    reassignment = wire_optional(body.reassignment)
    has_reassignment = reassignment is not None
    raw_prior_holder = wire_optional(reassignment.prior_holder) if reassignment is not None else None
    reassignment_prior_holder = (
        str(raw_prior_holder).strip() or None
        if isinstance(raw_prior_holder, str)
        else None
    )
    raw_reassignment_hb = wire_optional(reassignment.handback_id) if reassignment is not None else None
    reassignment_handback_id = (
        str(raw_reassignment_hb).strip() or None
        if isinstance(raw_reassignment_hb, str)
        else None
    )

    decisions_authorized = bool(
        sender_is_team_services
        or sender_is_scheduler
        or (sender_is_lead_host and session_role == "lead")
    )
    raw_decisions_models = wire_optional(work.decisions_ahead)
    raw_decisions = (
        [wire_dump(item) for item in raw_decisions_models]
        if raw_decisions_models is not None
        else None
    )
    try:
        validated_decisions = validate_decisions_ahead(
            raw_decisions,
            sender_authorized=decisions_authorized,
        )
    except DecisionAheadValidationError as exc:
        _LOGGER.warning(
            "Refused task.request copy with invalid or unauthorized work.decisions_ahead. "
            "event=team_custody_decisions_ahead_refused team=%s task_id=%s runtime=%s roles=%s error=%s",
            team_id,
            task_id or "-",
            verified.frame.issuer.runtime,
            sorted(cert_roles),
            exc,
        )
        raise DeliveryRefused("edge_not_allowed", task_id=task_id or None) from exc
    decisions_ahead_json = serialize_decisions_ahead(validated_decisions)

    # Protocol1DurableOutbox signs the primary frame's message_id into the work.team
    # copy's causation_id so delivery.refused (which names the primary message_id) can
    # be bound strictly to the request team_services recorded (F1 / C17 / C20).
    raw_causation = getattr(verified.frame, "causation_id", None)
    if isinstance(raw_causation, str) and raw_causation.strip():
        dispatch_message_id = raw_causation.strip()
    else:
        dispatch_message_id = verified.frame.message_id
        audience = getattr(verified.frame, "audience", None)
        if getattr(audience, "target", None) == "team_services":
            _LOGGER.warning(
                "Received task.request durable copy without causation_id naming the primary frame; "
                "falling back to the copy message_id (delivery.refused naming the primary frame will not match). "
                "event=task_request_copy_missing_causation team=%s task_id=%s message_id=%s runtime=%s",
                team_id,
                task_id or "-",
                verified.frame.message_id,
                verified.frame.issuer.runtime,
            )

    return NewTaskCustodyRequest(
        team_id=team_id,
        task_id=task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        request_id=request_id,
        task_number=1,
        origin=origin,
        requester_id=requester_id,
        requester_target=requester_target,
        target_kind=target_kind,
        target_id=target_id,
        dispatch_message_id=dispatch_message_id,
        authority_token=auth_dict,
        person_ref=person_ref,
        schedule_id=schedule_id,
        objective_id=objective_id,
        copy_expires_at=_copy_expiry(verified),
        now=now,
        delivery_ref=delivery_ref,
        conversation_id=conversation_id,
        sender_roles=cert_roles,
        sender_agent_id=issuer_agent,
        sender_session_role=session_role,
        authority_issuer_roles=auth_issuer_roles,
        authority_bound_type=auth_bound_type,
        has_reassignment=has_reassignment,
        reassignment_prior_holder=reassignment_prior_holder,
        reassignment_handback_id=reassignment_handback_id,
        decisions_ahead_json=decisions_ahead_json,
    )


def build_reassignment_checkpoint_steer_outbox(
    outbox: Any,
    *,
    installation: str,
    team_id: str,
    rec: TeamTaskCustodyRecord,
    recipient_agent_id: str,
    checkpoint_ref: Mapping[str, Any],
    now: datetime,
) -> Optional[NewDurableOutboxEntry]:
    """Build a contract-valid ``task.steer(guidance)`` frame delivering ``from_checkpoint`` to the new holder.

    Uses the existing ``task.steer`` guidance attachment schema (``kind="document"`` with
    ``attachment_id="checkpoint_resume_<custody_token>"``) so taking-over workers receive the
    verified ``UA1_BLOBS`` checkpoint reference without any wire contract changes.
    """

    sha = str(checkpoint_ref.get("sha256") or "").strip()
    media_type = str(checkpoint_ref.get("media_type") or "").strip()
    size = checkpoint_ref.get("size")
    if not sha or not media_type or not isinstance(size, int) or isinstance(size, bool) or size < 0:
        return None
    clean_blob: dict[str, Any] = {
        "sha256": sha,
        "size": int(size),
        "media_type": media_type,
    }
    raw_name = checkpoint_ref.get("name")
    cp_name = str(raw_name).strip()[:255] if isinstance(raw_name, str) and raw_name.strip() else ""
    if cp_name:
        clean_blob["name"] = cp_name
    label = cp_name or sha[:12]
    token = max(1, int(rec.custody_token))
    steer_id = f"reassign_cp_{rec.task_id}_{token}"[:128]
    entry: NewDurableOutboxEntry = outbox.prepare_entry(
        kind="task.steer",
        team=team_id,
        body={
            "task_id": rec.task_id,
            "steer_id": steer_id,
            "action": {
                "type": "guidance",
                "source": "lead",
                "text": (
                    f"Reassigned task {rec.task_id}: resume from checkpoint {label} "
                    f"(sha256={sha})."
                ),
                "attachments": [
                    {
                        "attachment_id": f"checkpoint_resume_{token}",
                        "blob": clean_blob,
                        "kind": "document",
                        "caption": f"Resume checkpoint from prior holder ({label})"[:1000],
                    }
                ],
            },
        },
        audience={
            "installation": installation,
            "team": team_id,
            "target": "agent",
            "id": recipient_agent_id,
        },
        authority=live_authority_token(rec.authority_token, now),
        correlation={
            "task_id": rec.task_id,
            "holder": recipient_agent_id,
            "reason": "reassignment_checkpoint",
        },
    )
    return entry


class TeamCustodyService:
    """Authoritative custody and team-view coordinator inside ``team_services``."""

    def __init__(
        self,
        *,
        team_id: str,
        repository: TeamCustodyRepository,
        team_view: TeamViewTaskWriterHandle,
        outbox_fn: Callable[[], Optional[Protocol1DurableOutbox]],
        installation_fn: Callable[[], Optional[str]],
        blobs: Optional[BlobService] = None,
        people: Optional[PeopleDirectory] = None,
        stream_withdrawal: Optional[StreamWithdrawalService] = None,
        schedule_store: Any = None,
        edges_fn: Callable[[], tuple[str, ...]] = lambda: (),
        access_list_builder: Optional[Any] = None,
        allowed_topologies: Sequence[str] = ("hub_and_spoke",),
        clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
        logger: logging.Logger = _LOGGER,
    ) -> None:
        self._team_id = team_id
        self._repository = repository
        self._team_view = team_view
        self._outbox_fn = outbox_fn
        self._installation_fn = installation_fn
        self._blobs = blobs
        self._people = people
        self._stream_withdrawal = stream_withdrawal
        self._schedule_store = schedule_store
        self._edges_fn = edges_fn
        self._access_list_builder = access_list_builder
        self._clock = clock
        self._logger = logger
        self._holder_window_checker: Optional[
            Callable[[TeamTaskCustodyRecord, datetime], Awaitable[Optional[datetime]]]
        ] = None
        self._person_steering: Optional[Any] = None
        self._shared_work: Optional[Any] = None
        self._allowed_topologies: tuple[str, ...] = ("hub_and_spoke",)
        self.set_allowed_topologies(allowed_topologies)

    def set_allowed_topologies(self, allowed: Sequence[str]) -> None:
        """Configure team-allowed topologies (e.g. enabling ``nested`` worker delegation)."""

        cleaned = tuple(dict.fromkeys(str(t).strip() for t in allowed if str(t).strip()))
        self._allowed_topologies = cleaned or ("hub_and_spoke",)

    def set_person_steering(self, service: Any) -> None:
        """Attach ``PersonSteeringService`` so ``task.account`` copies update active steering holds."""

        self._person_steering = service

    def set_shared_work(self, service: Any) -> None:
        """Attach ``SharedWorkOperations`` so terminal/handback/moved transitions end claims and waits (C01, C02, C27)."""

        self._shared_work = service

    async def notify_shared_work_task_transition(
        self,
        record: TeamTaskCustodyRecord,
        *,
        is_terminal: bool,
    ) -> None:
        """Best-effort coordination cleanup when a task ends, stops, or is handed back."""

        sw = self._shared_work
        if sw is None:
            return
        try:
            if is_terminal and record.task_id == record.root_task_id:
                await asyncio.to_thread(
                    sw.on_request_ended,
                    request_id=record.request_id,
                    root_task_id=record.root_task_id,
                )
            else:
                await asyncio.to_thread(sw.on_task_wait_ended, task_id=record.task_id)
            await sw.flush_pending_wait_ends()
        except Exception:
            self._logger.warning(
                "Shared-work coordination cleanup after custody transition failed. "
                "event=team_custody_shared_work_cleanup_failed team=%s task_id=%s root_task_id=%s",
                self._team_id,
                record.task_id,
                record.root_task_id,
                exc_info=True,
            )

    async def notify_shared_work_task_moved(self, task_id: str) -> None:
        """Best-effort wait cancellation when custody moves a task to another holder (C02)."""

        sw = self._shared_work
        if sw is None or not task_id:
            return
        try:
            await asyncio.to_thread(sw.on_task_wait_ended, task_id=task_id)
            await sw.flush_pending_wait_ends()
        except Exception:
            self._logger.warning(
                "Shared-work wait cancellation after custody move failed. "
                "event=team_custody_shared_work_move_cleanup_failed team=%s task_id=%s",
                self._team_id,
                task_id,
                exc_info=True,
            )

    def set_holder_window_checker(
        self,
        checker: Callable[[TeamTaskCustodyRecord, datetime], Awaitable[Optional[datetime]]],
    ) -> None:
        """Share ``CustodyOperations``' live host-liveness and custody-window checker."""

        self._holder_window_checker = checker

    async def _holder_custody_window_open_until(
        self,
        row: TeamTaskCustodyRecord,
        *,
        now: datetime,
    ) -> Optional[datetime]:
        if self._holder_window_checker is not None:
            return await self._holder_window_checker(row, now)
        # Standalone fallback (e.g. without CustodyOperations): still uses the exact same
        # custody_window_open_until helper with claimed_at / stop_requested_at as baseline.
        baseline = row.claimed_at or row.updated_at
        if row.stop_requested_at is not None and row.stop_requested_at > baseline:
            baseline = row.stop_requested_at
        return await custody_window_open_until(
            row,
            team_id=self._team_id,
            installation=self._installation_fn(),
            records=None,
            trust=None,
            now=now,
            latest_host_issued_at=lambda _rt, _claimed: baseline,
            logger=self._logger,
        )

    @property
    def repository(self) -> TeamCustodyRepository:
        return self._repository

    @property
    def team_view(self) -> TeamViewTaskWriterHandle:
        return self._team_view

    async def _publish_entry_best_effort(self, entry: Optional[DurableOutboxEntry]) -> None:
        if entry is None:
            return
        outbox = self._outbox_fn()
        if outbox is None:
            return
        try:
            await outbox.publish_entry(entry.message_id)
        except Exception:
            outbox.signal_wakeup()
            self._logger.warning(
                "Deferred immediate publish of custody outbox frame; drainer will retry. "
                "event=team_custody_outbox_deferred team=%s kind=%s message_id=%s task_id=%s",
                self._team_id,
                entry.kind,
                entry.message_id,
                entry.task_id or "-",
                exc_info=True,
            )

    async def _sync_view_best_effort(self, record: Optional[TeamTaskCustodyRecord], now: datetime) -> None:
        if record is None:
            return
        try:
            await self._team_view.sync_record(record, now=now)
        except Exception:
            self._logger.warning(
                "Could not mirror custody state to UA1_TEAM_VIEW; upkeep will retry dirty row. "
                "event=team_custody_view_sync_deferred team=%s task_id=%s sequence=%d",
                self._team_id,
                record.task_id,
                record.team_view_sequence,
                exc_info=True,
            )

    def _require_outbox_and_installation(self) -> tuple[Protocol1DurableOutbox, str]:
        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            raise DeferDelivery(delay_seconds=0.25, reason="team_services_outbox_not_ready")
        return outbox, installation

    async def _reject_if_person_departed(
        self, person_ref: Optional[str], *, task_id: str, event: str
    ) -> None:
        """Refuse late task.request copies or claims for departed/inactive people (F27)."""

        if self._people is None or not person_ref:
            return
        person = await asyncio.to_thread(self._people.person_by_ref, person_ref)
        if person is not None and not person.active:
            self._logger.warning(
                "Refused protocol 1 task custody operation for a departed/inactive person. "
                "event=%s team=%s task_id=%s person_id=%s standing=%s",
                event,
                self._team_id,
                task_id or "-",
                person.person_id,
                person.describe(),
            )
            raise DeliveryRefused("task_closed", task_id=task_id or None)

    def _build_request_refused_edge_failure(
        self,
        rec: TeamTaskCustodyRecord,
        *,
        reason: str,
    ) -> NewDurableOutboxEntry:
        outbox, installation = self._require_outbox_and_installation()
        result_body: dict[str, Any] = {
            "task_id": rec.task_id,
            "sequence": 1,
            "outcome": {
                "state": "failed",
                "custody_token": max(1, int(rec.custody_token)),
                "failure": {
                    "category": "error",
                    "message": (
                        "This request could not be verified and was not started. "
                        "Please send it again; if this keeps happening, check that the gateway "
                        "and agent runtime are on matching versions."
                    ),
                },
            },
        }
        if rec.delivery_ref:
            result_body["delivery_ref"] = rec.delivery_ref
        if rec.conversation_id:
            result_body["conversation_id"] = rec.conversation_id
        return outbox.prepare_entry(
            kind="task.result",
            team=self._team_id,
            body=result_body,
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "edge",
                "id": rec.requester_id,
            },
            correlation={"task_id": rec.task_id, "reason": reason},
        )

    # -- Frame handlers --------------------------------------------------------------

    async def handle_task_request_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Record queued custody, mirror ``not_started`` to team view, and track root blobs."""

        now = self._clock()
        req = _extract_request_fields(
            self._team_id,
            delivery,
            now,
            allowed_topologies=self._allowed_topologies,
        )
        if req.sender_session_role == "worker" and req.requester_target == "agent":
            parent_row = (
                await asyncio.to_thread(self._repository.get, self._team_id, req.parent_task_id)
                if req.parent_task_id
                else None
            )
            if (
                parent_row is None
                or parent_row.state != STATE_CLAIMED
                or parent_row.holder_agent_id != req.sender_agent_id
            ):
                self._logger.warning(
                    "Refused nested worker task.request copy whose sender does not hold claimed parent custody. "
                    "event=team_custody_nested_parent_unheld team=%s task_id=%s parent_task_id=%s sender=%s",
                    self._team_id,
                    req.task_id,
                    req.parent_task_id or "-",
                    req.sender_agent_id or "-",
                )
                raise DeliveryRefused("edge_not_allowed", task_id=req.task_id)
            req_body = delivery.verified.body
            raw_limits = (
                wire_optional(req_body.work.delegation_limits)
                if isinstance(req_body, TaskRequestBody)
                else None
            )
            max_children = int(raw_limits.max_children) if raw_limits is not None else 0
            if max_children > 0 and req.parent_task_id:
                existing_root_rows = await asyncio.to_thread(
                    self._repository.list_by_root_tasks,
                    self._team_id,
                    [req.root_task_id],
                    open_only=True,
                )
                open_children = [
                    c
                    for c in existing_root_rows
                    if c.parent_task_id == req.parent_task_id and c.task_id != req.task_id
                ]
                if len(open_children) >= max_children:
                    self._logger.warning(
                        "Refused nested worker task.request copy exceeding delegation_limits.max_children. "
                        "event=team_custody_nested_max_children_exceeded team=%s task_id=%s parent_task_id=%s open=%d max=%d",
                        self._team_id,
                        req.task_id,
                        req.parent_task_id,
                        len(open_children),
                        max_children,
                    )
                    raise DeliveryRefused("edge_not_allowed", task_id=req.task_id)
        await self._reject_if_person_departed(
            req.person_ref,
            task_id=req.task_id,
            event="team_custody_departed_request_refused",
        )
        try:
            status, record, changed, early_refusal_outbox = await asyncio.to_thread(
                self._repository.record_task_request_copy_with_outbox,
                req,
                replay_admission=delivery.admission,
                build_edge_failure_outbox=lambda rec, reason: self._build_request_refused_edge_failure(
                    rec, reason=reason
                ),
            )
        except CustodyRequestRefused as exc:
            self._logger.warning(
                "Refused unauthorized task.request re-queue on work.team. "
                "event=team_custody_request_refused team=%s task_id=%s code=%s reason=%s",
                self._team_id,
                req.task_id or "-",
                exc.code,
                exc.reason,
            )
            raise DeliveryRefused(exc.code, task_id=req.task_id or None) from exc
        if status is ReplayStatus.NEW and self._blobs is not None:
            allowed_role = _allowed_holder_role_for_request_copy(delivery.verified)
            if (
                allowed_role is not None
                and req.task_id
                and req.task_id == req.root_task_id
                and req.request_id
                and delivery.verified.authority is not None
                and getattr(delivery.verified.authority.token.bound_to, "request_id", None)
            ):
                await self._blobs.record_request_task(
                    root_task_id=req.task_id,
                    request_id=req.request_id,
                    allowed_holder_role=allowed_role,
                    recorded_at=delivery.stored_at,
                )
        if changed and record is not None:
            await self._sync_view_best_effort(record, now)
            if record.state == STATE_WITHDRAWN:
                if self._stream_withdrawal is not None:
                    await self._stream_withdrawal.withdraw_task(req.task_id, record=record)
                if self._blobs is not None and record.task_id == record.root_task_id:
                    await self._blobs.mark_request_ended_for_task(
                        req.task_id,
                        ended_at=delivery.stored_at,
                        sender_is_lead=False,
                        sender_is_team_services=True,
                    )
                self._logger.info(
                    "Applied early stop tombstone to delayed task.request copy. "
                    "event=team_custody_request_withdrawn_by_early_stop team=%s task_id=%s",
                    self._team_id,
                    req.task_id,
                )
            elif record.state == STATE_REJECTED:
                await self._publish_entry_best_effort(early_refusal_outbox)
                if self._blobs is not None and record.task_id == record.root_task_id:
                    await self._blobs.mark_request_ended_for_task(
                        req.task_id,
                        ended_at=delivery.stored_at,
                        sender_is_lead=False,
                        sender_is_team_services=True,
                    )
                self._logger.warning(
                    "Applied early refusal to delayed task.request copy%s. "
                    "event=team_custody_request_rejected_by_early_refusal team=%s task_id=%s",
                    " and notified edge" if early_refusal_outbox is not None else "",
                    self._team_id,
                    req.task_id,
                )
        return status

    async def handle_task_request_refused(
        self,
        delivery: DurableDelivery,
        *,
        refused_message_id: str,
        reason: str,
        task_id: str,
    ) -> ReplayStatus:
        """Close open task custody when an eligible target or holder refuses a ``task.request``.

        Handles gateway-sent requests, gone-lead takeovers on claimed rows, and top-level
        agent-sent redispatches whose refusal was also delivered to ``team_services``.
        Records an early refusal when the ``task.request`` copy has not yet committed, and
        emits a failed ``task.result`` to ``work.edge.<edge>`` when ``requester_target == "edge"``.
        """

        verified = delivery.verified
        raw_sender = verified.frame.issuer.agent
        sender_agent_id = (
            raw_sender.strip()
            if isinstance(raw_sender, str) and raw_sender.strip()
            else None
        )
        certificate = verified.certificate
        session = verified.session
        sender_roles = frozenset(certificate.roles) if certificate is not None else frozenset()
        sender_agent_types = frozenset(certificate.agent_types) if certificate is not None else frozenset()
        sender_agent_type = str(session.agent_type) if session is not None and session.agent_type else None
        sender_session_role = str(session.agent_role) if session is not None and session.agent_role else None
        now = self._clock()
        self._require_outbox_and_installation()

        result = await asyncio.to_thread(
            self._repository.record_task_request_refused,
            team_id=self._team_id,
            task_id=task_id,
            refused_message_id=refused_message_id,
            sender_agent_id=sender_agent_id,
            sender_roles=sender_roles,
            sender_agent_types=sender_agent_types,
            sender_agent_type=sender_agent_type,
            sender_session_role=sender_session_role,
            now=now,
            reason=reason,
            replay_admission=delivery.admission,
            build_edge_failure_outbox=lambda rec: self._build_request_refused_edge_failure(
                rec, reason=reason
            ),
        )
        if result.refusal_reason == "early_refusal_recorded":
            self._logger.info(
                "Recorded early delivery.refused before task.request copy arrived. "
                "event=team_custody_early_refusal_recorded team=%s task_id=%s "
                "refused_message_id=%s sender=%s reason=%s",
                self._team_id,
                task_id,
                refused_message_id,
                sender_agent_id or "-",
                reason,
            )
            return result.replay_status
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
            await self._publish_entry_best_effort(result.outbox_entry)
            if self._blobs is not None and result.record.task_id == result.record.root_task_id:
                await self._blobs.mark_request_ended_for_task(
                    result.record.task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
            await self.notify_shared_work_task_transition(result.record, is_terminal=result.record.is_terminal)
            self._logger.warning(
                "Closed open task custody after target refusal%s. "
                "event=team_custody_request_refused_closed team=%s task_id=%s origin=%s "
                "requester_target=%s refused_message_id=%s sender=%s reason=%s",
                " and notified edge" if result.outbox_entry is not None else "",
                self._team_id,
                task_id,
                result.record.origin,
                result.record.requester_target,
                refused_message_id,
                sender_agent_id or "-",
                reason,
            )
        return result.replay_status

    async def handle_task_claimed(self, delivery: DurableDelivery) -> ReplayStatus:
        """Resolve a ``task.claimed`` frame and atomically enqueue ``custody.confirmed`` or ``custody.moved``."""

        verified = delivery.verified
        if not isinstance(verified.body, TaskClaimedBody):
            raise DeliveryRefused("task_unknown")
        task_id = str(verified.body.task_id or "")
        claimant_agent_id = str(verified.frame.issuer.agent or "").strip()
        if not task_id or not claimant_agent_id:
            raise DeliveryRefused("not_holder")

        certificate = verified.certificate
        session = verified.session
        claimant_roles = frozenset(certificate.roles) if certificate is not None else frozenset()
        claimant_agent_types = frozenset(certificate.agent_types) if certificate is not None else frozenset()
        claimant_agent_type = str(session.agent_type) if session is not None and session.agent_type else None
        claimant_session_role = str(session.agent_role) if session is not None and session.agent_role else None
        connection_class = str(certificate.connection_class) if certificate is not None else "connected"
        now = self._clock()
        window = custody_window_for_host(connection_class, now)

        outbox, installation = self._require_outbox_and_installation()
        audience = {
            "installation": installation,
            "team": self._team_id,
            "target": "agent",
            "id": claimant_agent_id,
        }

        def _build_confirmed(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            confirm_body: dict[str, Any] = {
                "task_id": rec.task_id,
                "custody_token": int(rec.custody_token),
                "sequence": int(rec.custody_sequence),
                "reason": "claimed",
                "custody_window": window,
            }
            if self._access_list_builder is not None:
                access_list = self._access_list_builder.build_for_custody_row(
                    rec,
                    sequence=max(1, int(rec.access_list_sequence)),
                    holder_certificate=certificate,
                    now=now,
                )
                if access_list is not None:
                    confirm_body["access_list"] = access_list
            return outbox.prepare_entry(
                kind="custody.confirmed",
                team=self._team_id,
                body=confirm_body,
                audience=audience,
                authority=live_authority_token(rec.authority_token, now),
                correlation={"task_id": rec.task_id, "holder": claimant_agent_id},
            )

        ledger_fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)

        def _build_confirmed_extra(rec: TeamTaskCustodyRecord) -> tuple[NewDurableOutboxEntry, ...]:
            # C07 / A2: Commit ledger.fact(custody_confirmed) for the delegating agent in the
            # exact same DB transaction as process_claim so the requester's WorkLedger learns
            # the confirmed holder without waking its model.
            extras: list[NewDurableOutboxEntry] = []
            if (
                rec.requester_target == "agent"
                and rec.requester_id
                and rec.requester_id != claimant_agent_id
            ):
                fact_entry = ledger_fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=rec.requester_id,
                    fact_id=normalize_fact_id(
                        "custody_confirmed",
                        rec.task_id,
                        str(rec.custody_token),
                        claimant_agent_id,
                    ),
                    task_id=rec.task_id,
                    fact=custody_confirmed_fact(
                        holder=claimant_agent_id,
                        custody_token=int(rec.custody_token),
                        custody_window=window,
                    ),
                )
                if fact_entry is not None:
                    extras.append(fact_entry)
            if rec.from_checkpoint is not None:
                cp_entry = build_reassignment_checkpoint_steer_outbox(
                    outbox,
                    installation=installation,
                    team_id=self._team_id,
                    rec=rec,
                    recipient_agent_id=claimant_agent_id,
                    checkpoint_ref=rec.from_checkpoint,
                    now=now,
                )
                if cp_entry is not None:
                    extras.append(cp_entry)
            return tuple(extras)

        def _build_pending_withdrawals(
            rec: TeamTaskCustodyRecord,
            access_request_ids: Sequence[str],
        ) -> Sequence[NewDurableOutboxEntry]:
            # C34: Deliver deferred access.decision(withdrawn, by='lead') atomically upon claim.
            out_entries: list[NewDurableOutboxEntry] = []
            for req_id in access_request_ids:
                out_entries.append(
                    outbox.prepare_entry(
                        kind="access.decision",
                        team=self._team_id,
                        body={
                            "request_id": req_id,
                            "task_id": rec.task_id,
                            "status": {"state": "withdrawn", "by": "lead"},
                        },
                        audience=audience,
                        correlation={
                            "request_id": req_id,
                            "task_id": rec.task_id,
                            "holder_agent_id": claimant_agent_id,
                        },
                    )
                )
            return out_entries

        def _build_moved(rec: TeamTaskCustodyRecord, reason: str) -> NewDurableOutboxEntry:
            moved_body: dict[str, Any] = {
                "task_id": rec.task_id,
                "custody_token": max(1, int(rec.custody_token)),
                "sequence": int(rec.custody_sequence),
                "reason": reason,
            }
            return outbox.prepare_entry(
                kind="custody.moved",
                team=self._team_id,
                body=moved_body,
                audience=audience,
                correlation={"task_id": rec.task_id, "claimant": claimant_agent_id, "reason": reason},
            )

        if self._people is not None:
            existing_row = await asyncio.to_thread(self._repository.get, self._team_id, task_id)
            if existing_row is not None and existing_row.person_ref:
                await self._reject_if_person_departed(
                    existing_row.person_ref,
                    task_id=task_id,
                    event="team_custody_departed_claim_refused",
                )

        claimant_session_id = (
            str(verified.frame.issuer.session).strip()
            if isinstance(getattr(verified.frame.issuer, "session", None), str)
            and str(verified.frame.issuer.session).strip()
            else None
        )
        outcome = await asyncio.to_thread(
            self._repository.process_claim,
            team_id=self._team_id,
            task_id=task_id,
            claimant_agent_id=claimant_agent_id,
            claimant_runtime_id=verified.frame.issuer.runtime,
            claimant_agent_type=claimant_agent_type,
            claimant_roles=claimant_roles,
            claimant_agent_types=claimant_agent_types,
            claimant_session_role=claimant_session_role,
            custody_window=window,
            now=now,
            claimant_session_id=claimant_session_id,
            clock_skew_seconds=CLOCK_SKEW_SECONDS,
            replay_admission=delivery.admission,
            build_confirmed_outbox=_build_confirmed,
            build_confirmed_extra_outbox=_build_confirmed_extra,
            build_pending_withdrawal_outbox=_build_pending_withdrawals,
            build_moved_outbox=_build_moved,
        )

        if outcome.decision == "missing":
            raise DeferDelivery(delay_seconds=EARLY_CLAIM_DEFER_SECONDS, reason=outcome.reason)
        if outcome.decision == "invalid_claimant":
            self._logger.warning(
                "Refused unauthorized task.claimed frame (Claims rule 2). "
                "event=team_custody_claim_refused team=%s task_id=%s claimant=%s reason=%s",
                self._team_id,
                task_id,
                claimant_agent_id,
                outcome.reason,
            )
            raise DeliveryRefused("not_holder")
        if outcome.decision in ("duplicate", "conflict"):
            return outcome.replay_status

        # F11 / F28(DI-7): Mirror custody state to UA1_TEAM_VIEW_<team> BEFORE publishing
        # custody.confirmed / custody.moved so the gateway sees the confirmed holder before
        # the agent can act on custody.confirmed and deliver results.
        if outcome.decision == "confirmed" and outcome.record is not None:
            await self._sync_view_best_effort(outcome.record, now)
            await self._publish_entry_best_effort(outcome.outbox_entry)
            for extra_entry in outcome.extra_outbox_entries:
                await self._publish_entry_best_effort(extra_entry)
            self._logger.info(
                "Confirmed task custody. event=team_custody_confirmed team=%s task_id=%s "
                "holder=%s custody_token=%d sequence=%d",
                self._team_id,
                task_id,
                claimant_agent_id,
                outcome.record.custody_token,
                outcome.record.custody_sequence,
            )
        elif outcome.decision == "already_holder" and outcome.record is not None:
            if outcome.record.team_view_dirty:
                await self._sync_view_best_effort(outcome.record, now)
            await self._publish_entry_best_effort(outcome.outbox_entry)
        elif outcome.decision == "withdrawn" and outcome.record is not None:
            await self._sync_view_best_effort(outcome.record, now)
            await self._publish_entry_best_effort(outcome.outbox_entry)
            if (
                outcome.record.is_terminal
                and self._blobs is not None
                and task_id
                and outcome.record.task_id == outcome.record.root_task_id
            ):
                await self._blobs.mark_request_ended_for_task(
                    task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
            self._logger.info(
                "Withdrew expired or stopped task copy on late claim. event=team_custody_claim_withdrawn "
                "team=%s task_id=%s claimant=%s",
                self._team_id,
                task_id,
                claimant_agent_id,
            )
        elif outcome.decision == "claimed_elsewhere" and outcome.record is not None:
            if outcome.record.team_view_dirty:
                await self._sync_view_best_effort(outcome.record, now)
            await self._publish_entry_best_effort(outcome.outbox_entry)
            if (
                outcome.record.is_terminal
                and self._blobs is not None
                and task_id
                and outcome.record.task_id == outcome.record.root_task_id
            ):
                await self._blobs.mark_request_ended_for_task(
                    task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
            self._logger.info(
                "Rejected racing claim for already-held task. event=team_custody_claimed_elsewhere "
                "team=%s task_id=%s claimant=%s holder=%s custody_token=%d",
                self._team_id,
                task_id,
                claimant_agent_id,
                outcome.record.holder_agent_id or "-",
                outcome.record.custody_token,
            )
        else:
            await self._publish_entry_best_effort(outcome.outbox_entry)
        return outcome.replay_status

    def _resolve_forward_edge_and_lead(
        self,
        subtask_rec: TeamTaskCustodyRecord,
        root_rec: TeamTaskCustodyRecord,
    ) -> tuple[Optional[str], Optional[str]]:
        """Return ``(edge_id, lead_agent_id)`` for a ``decisions_ahead`` forward (C35).

        For a delegated subtask under an edge-requested root, the target edge is
        ``root_rec.requester_id`` and the lead is ``root_rec.holder_agent_id``.
        For a lead-reporting ``schedule_run`` root (``requester_target == 'agent'``),
        the target edge comes from configured gateway edges and the lead is
        ``root_rec.requester_id`` (never ``holder_agent_id``, which is the run's worker).
        """

        if root_rec.requester_target == "edge" and root_rec.requester_id:
            lead_agent_id = root_rec.holder_agent_id or (
                subtask_rec.requester_id if subtask_rec.requester_target == "agent" else None
            )
            return root_rec.requester_id, lead_agent_id
        if root_rec.origin == "schedule_run" and root_rec.requester_target == "agent" and root_rec.requester_id:
            edges = tuple(dict.fromkeys(str(e).strip() for e in self._edges_fn() if str(e).strip()))
            if not edges:
                return None, None
            return edges[0], root_rec.requester_id
        return None, None

    async def handle_task_result_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder + custody_token, scrub stored authority token, update team view, and end blobs."""

        verified = delivery.verified
        if not isinstance(verified.body, TaskResultBody):
            raise DeliveryRefused("task_unknown")
        body = verified.body
        task_id = str(body.task_id or "")
        outcome = body.outcome
        outcome_state = str(outcome.state or "")
        raw_token = wire_optional(getattr(outcome, "custody_token", None))
        outcome_token = int(raw_token) if isinstance(raw_token, int) else None
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        sender_is_lead, sender_is_team_services = _task_result_sender_flags(verified)
        now = self._clock()

        def _build_forward_result_outbox(
            subtask_rec: TeamTaskCustodyRecord,
            root_rec: TeamTaskCustodyRecord,
        ) -> Sequence[NewDurableOutboxEntry]:
            decision = find_decision_ahead(
                parse_decisions_ahead(subtask_rec.decisions_ahead_json),
                DECISION_FORWARD_RESULT,
            )
            if decision is None:
                return ()
            edge_id, lead_agent_id = self._resolve_forward_edge_and_lead(subtask_rec, root_rec)
            if not edge_id:
                return ()
            outbox, installation = self._require_outbox_and_installation()
            try:
                forwarded_body = build_forwarded_root_task_result_body(
                    root_task_id=root_rec.task_id,
                    subtask_id=subtask_rec.task_id,
                    delivery_ref=root_rec.delivery_ref or "",
                    conversation_id=root_rec.conversation_id,
                    custody_token=max(1, int(root_rec.custody_token)),
                    sequence=max(1, int(root_rec.custody_sequence)) + 1,
                    subtask_outcome=wire_dump(outcome),
                )
            except ValueError as exc:
                self._logger.warning(
                    "Skipping forward_result_to_person because subtask outcome could not be forwarded cleanly; "
                    "leaving root open for team lead. event=team_custody_decision_ahead_forward_skipped "
                    "team=%s root_task_id=%s subtask_id=%s error=%s",
                    self._team_id,
                    root_rec.task_id,
                    subtask_rec.task_id,
                    exc,
                )
                return ()
            result_entry = outbox.prepare_entry(
                kind="task.result",
                team=self._team_id,
                body=forwarded_body,
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "edge",
                    "id": edge_id,
                },
                correlation={
                    "task_id": root_rec.task_id,
                    "forwarded_from_task_id": subtask_rec.task_id,
                    "decision_id": decision.decision_id,
                },
            )
            entries: list[NewDurableOutboxEntry] = [result_entry]
            if lead_agent_id:
                ledger_fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)
                fact_entry = ledger_fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id(
                        "decision_ahead_used",
                        root_rec.task_id,
                        decision.decision_id,
                        subtask_rec.task_id,
                    ),
                    task_id=root_rec.task_id,
                    fact=decision_ahead_used_fact(
                        decision_id=decision.decision_id,
                        produced_message_id=result_entry.message_id,
                    ),
                )
                if fact_entry is not None:
                    entries.append(fact_entry)
            return tuple(entries)

        raw_causation = getattr(verified.frame, "causation_id", None)
        primary_message_id = (
            raw_causation.strip()
            if isinstance(raw_causation, str) and raw_causation.strip()
            else str(verified.frame.message_id)
        )

        def _build_former_holder_moved(
            rec: TeamTaskCustodyRecord,
            former_holder: str,
            former_token: int,
            moved_seq: int,
        ) -> NewDurableOutboxEntry:
            outbox, installation = self._require_outbox_and_installation()
            reason = (
                "cancelled"
                if rec.state == STATE_CANCELLED
                else ("withdrawn" if rec.state == STATE_WITHDRAWN else "reassigned")
            )
            return outbox.prepare_entry(
                kind="custody.moved",
                team=self._team_id,
                body={
                    "task_id": rec.task_id,
                    "custody_token": max(1, int(former_token)),
                    "sequence": int(moved_seq),
                    "reason": reason,
                },
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "agent",
                    "id": former_holder,
                },
                correlation={
                    "task_id": rec.task_id,
                    "former_holder": former_holder,
                    "late_message_id": primary_message_id,
                    "reason": reason,
                },
            )

        def _build_late_work_fact(
            rec: TeamTaskCustodyRecord,
            late_rec: LateWorkRecord,
        ) -> Sequence[NewDurableOutboxEntry]:
            if (
                rec.requester_target != "agent"
                or not rec.requester_id
                or rec.requester_id == late_rec.former_holder_agent_id
            ):
                return ()
            outbox, installation = self._require_outbox_and_installation()
            ledger_fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)
            fact_entry = ledger_fact_pub.prepare_entry(
                outbox,
                installation=installation,
                recipient_agent_id=rec.requester_id,
                fact_id=normalize_fact_id("late_work", rec.task_id, late_rec.message_id),
                task_id=rec.task_id,
                fact=late_work_fact(
                    former_holder=late_rec.former_holder_agent_id,
                    message_id=late_rec.message_id,
                ),
            )
            return (fact_entry,) if fact_entry is not None else ()

        result = await asyncio.to_thread(
            self._repository.record_task_result_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            sender_is_team_services=sender_is_team_services,
            outcome_state=outcome_state,
            outcome_custody_token=outcome_token,
            now=now,
            replay_admission=delivery.admission,
            build_decision_ahead_forward_outbox=_build_forward_result_outbox,
            primary_message_id=primary_message_id,
            copy_message_id=verified.frame.message_id,
            result_body=wire_dump(body),
            build_former_holder_moved_outbox=_build_former_holder_moved,
            build_late_work_fact_outbox=_build_late_work_fact,
        )
        if result.late_work_recorded is not None:
            await self._publish_entry_best_effort(result.outbox_entry)
            for extra_entry in result.extra_outbox_entries:
                await self._publish_entry_best_effort(extra_entry)
            self._logger.info(
                "Stored late task.result from former holder without auto-adopting and notified requester. "
                "event=team_custody_late_work_recorded team=%s task_id=%s former_holder=%s "
                "message_id=%s outcome_state=%s",
                self._team_id,
                task_id,
                result.late_work_recorded.former_holder_agent_id,
                result.late_work_recorded.message_id,
                result.late_work_recorded.outcome_state,
            )
            return result.replay_status
        if result.refusal_code is not None:
            self._logger.warning(
                "Refused task.result copy on work.team due to holder/custody mismatch. "
                "event=team_custody_result_refused team=%s task_id=%s sender=%s code=%s reason=%s",
                self._team_id,
                task_id,
                sender_agent or "-",
                result.refusal_code,
                result.refusal_reason,
            )
            current_token = (
                int(result.record.custody_token)
                if result.record is not None and result.record.custody_token > 0
                else None
            )
            raise DeliveryRefused(
                result.refusal_code,
                task_id=task_id or None,
                current_custody_token=current_token,
            )

        if (
            result.replay_status is ReplayStatus.NEW
            and (result.applied or result.record is None)
            and self._blobs is not None
            and task_id
            and outcome_state in _TERMINAL_OUTCOME_STATES
        ):
            await self._blobs.mark_request_ended_for_task(
                task_id,
                ended_at=delivery.stored_at,
                sender_is_lead=sender_is_lead,
                sender_is_team_services=sender_is_team_services,
            )
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
            await self.notify_shared_work_task_transition(result.record, is_terminal=result.record.is_terminal)
        for extra_rec in result.extra_records:
            await self._sync_view_best_effort(extra_rec, now)
            await self.notify_shared_work_task_transition(extra_rec, is_terminal=extra_rec.is_terminal)
            if self._blobs is not None and extra_rec.task_id == extra_rec.root_task_id:
                await self._blobs.mark_request_ended_for_task(
                    extra_rec.task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
        for extra_entry in result.extra_outbox_entries:
            await self._publish_entry_best_effort(extra_entry)
        if result.extra_records:
            self._logger.info(
                "Forwarded subtask result directly to person edge via decisions_ahead and closed root custody. "
                "event=team_custody_decision_ahead_result_forwarded team=%s subtask_id=%s root_task_id=%s state=%s",
                self._team_id,
                task_id,
                result.extra_records[0].task_id,
                outcome_state,
            )
        return result.replay_status

    def _schedule_occurrence_handback_seed(
        self,
        task_id: str,
        sender_agent_id: Optional[str],
    ) -> Optional[ScheduleOccurrenceHandbackSeed]:
        """Resolve C02 schedule-occurrence seed when a locally-claimed scheduled run has no custody row."""

        if self._schedule_store is None or not task_id or not sender_agent_id:
            return None
        if self._repository.get(self._team_id, task_id) is not None:
            return None
        worker_records = getattr(self._schedule_store, "worker_records", None)
        if worker_records is None:
            return None
        occurrence = worker_records.for_task(task_id, self._team_id)
        if (
            occurrence is None
            or occurrence.agent_id != sender_agent_id
            or occurrence.finished_at_utc is not None
        ):
            return None

        origin = "schedule_run"
        person_ref: Optional[str] = None
        get_schedule = getattr(self._schedule_store, "get_scheduled_message", None)
        schedule = get_schedule(occurrence.schedule_id) if callable(get_schedule) else None
        if schedule is not None:
            from storage.schedule_permits import effective_system_schedule_kind
            from custom_messages.system_schedules import is_system_work_kind

            if is_system_work_kind(effective_system_schedule_kind(schedule)):
                origin = "system_work"

        if origin != "system_work" and self._people is not None and occurrence.owner_canonical_user_id:
            from custom_messages.contracts.access_v2 import PersonStanding

            person_rec = self._people.store.team_person(self._team_id, occurrence.owner_canonical_user_id)
            if person_rec is not None:
                if person_rec.standing != PersonStanding.ACTIVE:
                    return None
                raw_ref = str(getattr(person_rec, "person_ref", "") or "").strip()
                person_ref = raw_ref or None

        return ScheduleOccurrenceHandbackSeed(
            schedule_id=occurrence.schedule_id,
            origin=origin,
            target_id=occurrence.named_agent_type,
            person_ref=person_ref,
            created_at=occurrence.admitted_at_utc or occurrence.created_at_utc,
        )

    async def handle_task_handback_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder + C01 omitted-token guard on ``task.handback`` copies."""

        verified = delivery.verified
        if not isinstance(verified.body, TaskHandbackBody):
            raise DeliveryRefused("task_unknown")
        body = verified.body
        task_id = str(body.task_id or "")
        disposition = str(body.disposition or "")
        reason = str(wire_optional(body.reason) or "handback")
        raw_token = wire_optional(body.custody_token)
        handback_token = int(raw_token) if isinstance(raw_token, int) else None
        raw_handback_id = body.handback_id
        handback_id = (
            str(raw_handback_id).strip()
            if isinstance(raw_handback_id, str) and raw_handback_id.strip()
            else verified.frame.message_id
        )
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        cert = verified.certificate
        session = verified.session
        sender_roles = frozenset(cert.roles) if cert is not None else frozenset()
        sender_agent_types = frozenset(cert.agent_types) if cert is not None else frozenset()
        sender_agent_type = (
            str(session.agent_type)
            if session is not None and isinstance(getattr(session, "agent_type", None), str)
            else None
        )
        sender_session_role = (
            str(session.agent_role)
            if session is not None and isinstance(getattr(session, "agent_role", None), str)
            else None
        )
        now = self._clock()

        outbox = self._outbox_fn()
        installation = self._installation_fn()

        def _build_edge_failure(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            if outbox is None or not installation:
                raise DeferDelivery(delay_seconds=0.25, reason="team_services_outbox_not_ready")
            result_body: dict[str, Any] = {
                "task_id": rec.task_id,
                "sequence": 1,
                "outcome": {
                    "state": "failed",
                    "custody_token": max(1, int(rec.custody_token)),
                    "failure": {
                        "category": "error",
                        "message": f"Task custody handback before start ({reason}).",
                    },
                },
            }
            if rec.delivery_ref:
                result_body["delivery_ref"] = rec.delivery_ref
            if rec.conversation_id:
                result_body["conversation_id"] = rec.conversation_id
            return outbox.prepare_entry(
                kind="task.result",
                team=self._team_id,
                body=result_body,
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "edge",
                    "id": rec.requester_id,
                },
                correlation={"task_id": rec.task_id, "reason": reason},
            )

        schedule_seed = await asyncio.to_thread(
            self._schedule_occurrence_handback_seed,
            task_id,
            sender_agent,
        )
        result = await asyncio.to_thread(
            self._repository.record_task_handback_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            disposition=disposition,
            handback_custody_token=handback_token,
            now=now,
            reason=reason,
            handback_id=handback_id,
            sender_roles=sender_roles,
            sender_agent_types=sender_agent_types,
            sender_agent_type=sender_agent_type,
            sender_session_role=sender_session_role,
            schedule_occurrence_seed=schedule_seed,
            replay_admission=delivery.admission,
            build_edge_failure_outbox=_build_edge_failure,
        )
        if result.refusal_code is not None:
            self._logger.warning(
                "Refused task.handback copy on work.team. "
                "event=team_custody_handback_refused team=%s task_id=%s sender=%s code=%s reason=%s",
                self._team_id,
                task_id,
                sender_agent or "-",
                result.refusal_code,
                result.refusal_reason,
            )
            current_token = (
                int(result.record.custody_token)
                if result.record is not None and result.record.custody_token > 0
                else None
            )
            raise DeliveryRefused(
                result.refusal_code,
                task_id=task_id or None,
                current_custody_token=current_token,
            )

        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
            if result.record.state == STATE_WITHDRAWN and self._stream_withdrawal is not None:
                await self._stream_withdrawal.withdraw_task(task_id, record=result.record)
        await self._publish_entry_best_effort(result.outbox_entry)
        if result.applied and result.record is not None:
            self._logger.info(
                "Recorded task.handback custody transition. event=team_custody_handback "
                "team=%s task_id=%s disposition=%s state=%s",
                self._team_id,
                task_id,
                disposition,
                result.record.state,
            )
            if (
                result.record.is_terminal
                and self._blobs is not None
                and task_id
                and result.record.task_id == result.record.root_task_id
            ):
                await self._blobs.mark_request_ended_for_task(
                    task_id,
                    ended_at=delivery.stored_at,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
            await self.notify_shared_work_task_transition(result.record, is_terminal=result.record.is_terminal)
        return result.replay_status

    def build_forward_stop_entry(
        self,
        rec: TeamTaskCustodyRecord,
        *,
        stop_id: str,
        cascade: bool = True,
        reason: Optional[str] = None,
    ) -> NewDurableOutboxEntry:
        """Build a signed ``task.stop`` outbox entry for a claimed task's holder (shared by steering.decide)."""

        return self._build_forward_stop_entry(
            rec,
            stop_id=stop_id,
            cascade=cascade,
            reason=reason,
            defer_when_not_ready=False,
        )

    async def finalize_stop_result(
        self,
        result: CustodyStopResult,
        *,
        stop_id: str,
        now: datetime,
    ) -> None:
        """Run shared post-commit view sync, stream withdrawal, and logging for a committed stop."""

        await self._finalize_stop_result(result, stop_id=stop_id, now=now)

    def _build_forward_stop_entry(
        self,
        rec: TeamTaskCustodyRecord,
        *,
        stop_id: str,
        cascade: bool,
        reason: Optional[str],
        defer_when_not_ready: bool,
    ) -> NewDurableOutboxEntry:
        """Build the signed ``task.stop`` outbox entry forwarded to a claimed task's holder (C06)."""

        outbox = self._outbox_fn()
        installation = self._installation_fn()
        if outbox is None or not installation:
            if defer_when_not_ready:
                raise DeferDelivery(delay_seconds=0.25, reason="team_services_outbox_not_ready")
            raise RuntimeError("team_services outbox is not ready to emit task.stop")
        assert rec.holder_agent_id is not None
        fwd_id = forwarded_stop_id(stop_id, rec.holder_agent_id)
        stop_body: dict[str, Any] = {
            "task_id": rec.task_id,
            "stop_id": fwd_id,
            "cascade_to_subtasks": cascade,
        }
        if reason is not None:
            stop_body["reason"] = reason
        return outbox.prepare_entry(
            kind="task.stop",
            team=self._team_id,
            body=stop_body,
            audience={
                "installation": installation,
                "team": self._team_id,
                "target": "agent",
                "id": rec.holder_agent_id,
            },
            correlation={
                "task_id": rec.task_id,
                "stop_id": fwd_id,
                "origin_stop_id": stop_id,
                "holder": rec.holder_agent_id,
            },
        )

    async def _finalize_stop_result(
        self,
        result: CustodyStopResult,
        *,
        stop_id: str,
        now: datetime,
        blob_ended_at: Optional[datetime] = None,
    ) -> None:
        """Shared post-commit step for ``withdrawn`` and ``forwarded_to_holder`` stop results (C06)."""

        if result.action == "withdrawn" and result.record is not None:
            task_id = result.record.task_id
            await self._sync_view_best_effort(result.record, now)
            if self._stream_withdrawal is not None:
                await self._stream_withdrawal.withdraw_task(task_id, record=result.record)
            if self._blobs is not None and result.record.task_id == result.record.root_task_id:
                await self._blobs.mark_request_ended_for_task(
                    task_id,
                    ended_at=blob_ended_at or now,
                    sender_is_lead=False,
                    sender_is_team_services=True,
                )
            await self.notify_shared_work_task_transition(result.record, is_terminal=True)
            self._logger.info(
                "Withdrew unclaimed task on task.stop. event=team_custody_task_withdrawn "
                "team=%s task_id=%s stop_id=%s target=%s:%s",
                self._team_id,
                task_id,
                stop_id,
                result.record.target_kind,
                result.record.target_id,
            )
        elif result.action == "forwarded_to_holder" and result.record is not None:
            await self._publish_entry_best_effort(result.outbox_entry)
            self._logger.info(
                "Forwarded task.stop to active holder while keeping custody claimed for cancelled result. "
                "event=team_custody_stop_forwarded team=%s task_id=%s stop_id=%s holder=%s",
                self._team_id,
                result.record.task_id,
                stop_id,
                result.record.holder_agent_id or "-",
            )

    async def stop_task_from_service(
        self,
        task_id: str,
        *,
        stop_id: str,
        reason: Optional[str] = None,
        cascade_to_subtasks: bool = True,
        now: Optional[datetime] = None,
        scrub_authority: bool = False,
    ) -> CustodyStopResult:
        """Stop one task from a ``team_services`` command using the shared stop state machine (C06)."""

        moment = now or self._clock()

        def _build_forward_stop(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            return self._build_forward_stop_entry(
                rec,
                stop_id=stop_id,
                cascade=cascade_to_subtasks,
                reason=reason,
                defer_when_not_ready=False,
            )

        result = await asyncio.to_thread(
            self._repository.record_service_task_stop,
            team_id=self._team_id,
            task_id=task_id,
            stop_id=stop_id,
            now=moment,
            build_forward_stop_outbox=_build_forward_stop,
            scrub_authority=scrub_authority,
        )
        await self._finalize_stop_result(result, stop_id=stop_id, now=moment)
        return result

    async def handle_task_stop_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Process ``task.stop`` on ``work.team``: withdraw unclaimed work or forward to active holder (A1, C01, C06)."""

        verified = delivery.verified
        if not isinstance(verified.body, TaskStopBody):
            raise DeliveryRefused("task_unknown")
        body = verified.body
        task_id = str(body.task_id or "")
        stop_id = str(body.stop_id or "")
        reason_raw = wire_optional(body.reason)
        reason = str(reason_raw) if isinstance(reason_raw, str) and reason_raw else None
        cascade = bool(wire_optional(body.cascade_to_subtasks, True))
        if not task_id or not stop_id:
            raise DeliveryRefused("task_unknown")

        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        sender_is_lead, sender_is_team_services = _task_result_sender_flags(verified)
        authority_root_task_id: Optional[str] = None
        if verified.authority is not None:
            bound_to = getattr(verified.authority.token, "bound_to", None)
            if getattr(bound_to, "type", None) == "root_task":
                bound_id = str(getattr(bound_to, "id", "") or "").strip()
                if bound_id:
                    authority_root_task_id = bound_id
        now = self._clock()

        def _build_forward_stop(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            return self._build_forward_stop_entry(
                rec,
                stop_id=stop_id,
                cascade=cascade,
                reason=reason,
                defer_when_not_ready=True,
            )

        result = await asyncio.to_thread(
            self._repository.record_task_stop_copy,
            team_id=self._team_id,
            task_id=task_id,
            stop_id=stop_id,
            sender_agent_id=sender_agent,
            sender_is_team_services=sender_is_team_services,
            sender_is_lead=sender_is_lead,
            now=now,
            authority_root_task_id=authority_root_task_id,
            replay_admission=delivery.admission,
            build_forward_stop_outbox=_build_forward_stop,
        )
        if result.action == "refused":
            self._logger.warning(
                "Refused unauthorized task.stop copy on work.team. "
                "event=team_custody_stop_refused team=%s task_id=%s sender=%s code=%s reason=%s",
                self._team_id,
                task_id,
                sender_agent or "-",
                result.refusal_code or "not_holder",
                result.refusal_reason,
            )
            raise DeliveryRefused(result.refusal_code or "not_holder", task_id=task_id)

        if result.action == "early_stop_recorded":
            self._logger.info(
                "Recorded early task.stop tombstone ahead of delayed task.request copy. "
                "event=team_custody_early_stop_recorded team=%s task_id=%s stop_id=%s sender=%s",
                self._team_id,
                task_id,
                stop_id,
                sender_agent or "-",
            )
            return result.replay_status

        await self._finalize_stop_result(
            result,
            stop_id=stop_id,
            now=now,
            blob_ended_at=delivery.stored_at,
        )
        return result.replay_status

    async def handle_task_progress_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Enforce holder + custody_token on ``task.progress`` copies and mirror state to team view."""

        verified = delivery.verified
        if not isinstance(verified.body, TaskProgressBody):
            raise DeliveryRefused("task_unknown")
        body = verified.body
        task_id = str(body.task_id or "")
        raw_token = wire_optional(body.custody_token)
        token = int(raw_token) if isinstance(raw_token, int) else None
        progress_state = str(wire_optional(body.state) or "")
        status_text = str(body.status or "").strip()
        raw_steering_seen = wire_optional(body.steering_seen)
        steering_seen = (
            str(raw_steering_seen).strip()
            if isinstance(raw_steering_seen, str) and raw_steering_seen.strip()
            else None
        )
        raw_seq = body.sequence
        progress_seq = int(raw_seq) if isinstance(raw_seq, int) and raw_seq >= 1 else 1
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        now = self._clock()

        def _build_steering_seen_fact(
            subtask_rec: TeamTaskCustodyRecord,
            root_rec: TeamTaskCustodyRecord,
            seen_steer_id: str,
            holder_id: str,
        ) -> Optional[NewDurableOutboxEntry]:
            lead_agent_id = root_rec.holder_agent_id
            if not lead_agent_id:
                return None
            outbox, installation = self._require_outbox_and_installation()
            ledger_fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)
            return ledger_fact_pub.prepare_entry(
                outbox,
                installation=installation,
                recipient_agent_id=lead_agent_id,
                fact_id=normalize_fact_id(
                    "steering_seen",
                    root_rec.task_id,
                    subtask_rec.task_id,
                    seen_steer_id,
                    holder_id,
                ),
                task_id=root_rec.task_id,
                fact=steering_seen_fact(steer_id=seen_steer_id, holder=holder_id),
            )

        def _build_forward_progress_outbox(
            subtask_rec: TeamTaskCustodyRecord,
            root_rec: TeamTaskCustodyRecord,
        ) -> Sequence[NewDurableOutboxEntry]:
            if not status_text:
                return ()
            decision = find_decision_ahead(
                parse_decisions_ahead(subtask_rec.decisions_ahead_json),
                DECISION_FORWARD_PROGRESS,
            )
            if decision is None:
                return ()
            edge_id, lead_agent_id = self._resolve_forward_edge_and_lead(subtask_rec, root_rec)
            if not edge_id:
                return ()
            outbox, installation = self._require_outbox_and_installation()
            notice_id = normalize_fact_id("progress_notify", subtask_rec.task_id, str(progress_seq))
            notify_body = build_forwarded_progress_notify_body(
                notice_id=notice_id,
                delivery_ref=root_rec.delivery_ref or "",
                task_id=root_rec.task_id,
                status_text=status_text,
                conversation_id=root_rec.conversation_id,
            )
            notify_entry = outbox.prepare_entry(
                kind="person.notify",
                team=self._team_id,
                body=notify_body,
                audience={
                    "installation": installation,
                    "team": self._team_id,
                    "target": "edge",
                    "id": edge_id,
                },
                correlation={
                    "task_id": root_rec.task_id,
                    "subtask_id": subtask_rec.task_id,
                    "decision_id": decision.decision_id,
                },
            )
            entries: list[NewDurableOutboxEntry] = [notify_entry]
            if lead_agent_id:
                ledger_fact_pub = TeamLedgerFactPublisher(team_id=self._team_id, logger=self._logger)
                fact_entry = ledger_fact_pub.prepare_entry(
                    outbox,
                    installation=installation,
                    recipient_agent_id=lead_agent_id,
                    fact_id=normalize_fact_id(
                        "decision_ahead_used",
                        root_rec.task_id,
                        decision.decision_id,
                        subtask_rec.task_id,
                        str(progress_seq),
                    ),
                    task_id=root_rec.task_id,
                    fact=decision_ahead_used_fact(
                        decision_id=decision.decision_id,
                        produced_message_id=notify_entry.message_id,
                    ),
                )
                if fact_entry is not None:
                    entries.append(fact_entry)
            return tuple(entries)

        result = await asyncio.to_thread(
            self._repository.record_task_progress_or_account_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            custody_token=token,
            progress_state=progress_state,
            now=now,
            replay_admission=delivery.admission,
            require_custody_token=True,
            build_decision_ahead_progress_outbox=_build_forward_progress_outbox,
            steering_seen=steering_seen,
            build_steering_seen_fact=_build_steering_seen_fact if steering_seen else None,
        )
        if result.refusal_code is not None:
            current_token = (
                int(result.record.custody_token)
                if result.record is not None and result.record.custody_token > 0
                else None
            )
            raise DeliveryRefused(
                result.refusal_code,
                task_id=task_id or None,
                current_custody_token=current_token,
            )
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
        for extra_entry in result.extra_outbox_entries:
            await self._publish_entry_best_effort(extra_entry)
        if result.extra_outbox_entries:
            self._logger.info(
                "Forwarded subtask progress directly to person edge via decisions_ahead. "
                "event=team_custody_decision_ahead_progress_forwarded team=%s subtask_id=%s sequence=%d",
                self._team_id,
                task_id,
                progress_seq,
            )
        return result.replay_status

    async def handle_task_account_copy(self, delivery: DurableDelivery) -> ReplayStatus:
        """Atomically record ``task.account`` custody pause + steering account + lead wake (C18)."""

        verified = delivery.verified
        if not isinstance(verified.body, TaskAccountBody):
            raise DeliveryRefused("task_unknown")
        body = verified.body
        task_id = str(body.task_id or "")
        sender_agent = str(verified.frame.issuer.agent or "").strip() or None
        now = self._clock()
        steer_id = str(body.steer_id or "").strip()
        stage_type = str(body.stage.type or "").strip()
        steering_service = self._person_steering
        attach_steering = steering_service is not None and bool(steer_id) and bool(stage_type)

        result = await asyncio.to_thread(
            self._repository.record_task_progress_or_account_copy,
            team_id=self._team_id,
            task_id=task_id,
            sender_agent_id=sender_agent,
            custody_token=None,
            progress_state="paused",
            now=now,
            replay_admission=delivery.admission,
            account_steer_id=steer_id if attach_steering else None,
            account_stage_type=stage_type if attach_steering else None,
            account_body=wire_dump(body) if attach_steering else None,
            build_lead_steer_outbox=(
                steering_service.build_lead_guidance_for_session
                if attach_steering and steering_service is not None
                else None
            ),
        )
        if result.refusal_code is not None:
            raise DeliveryRefused(result.refusal_code)
        if result.applied and result.record is not None:
            await self._sync_view_best_effort(result.record, now)
        for extra_entry in result.extra_outbox_entries:
            await self._publish_entry_best_effort(extra_entry)
        acct_res = result.steering_account_result
        if acct_res is not None and acct_res.lead_triggered:
            self._logger.info(
                "All reachable held workers submitted safe_point accounts; triggered lead steering turn. "
                "event=team_steering_lead_woken_early team=%s person_steering_id=%s root_task_id=%s",
                self._team_id,
                acct_res.person_steering_id or "-",
                acct_res.root_task_id or "-",
            )
        return result.replay_status

    async def handle_delivery_receipt_cleanup(self, task_id: str, *, now: Optional[datetime] = None) -> None:
        """Delete an edge-bound task's terminal ``UA1_TEAM_VIEW_<team>`` entry once delivered."""

        if not task_id:
            return
        moment = now or self._clock()
        updated = await asyncio.to_thread(
            self._repository.mark_delivery_receipt,
            team_id=self._team_id,
            task_id=task_id,
            now=moment,
        )
        if updated is not None:
            await self._sync_view_best_effort(updated, moment)

    # -- Startup, upkeep, and person departure ---------------------------------------

    async def prepare(self) -> None:
        """Reconcile ``UA1_TEAM_VIEW_<team>`` task entries before serving requests (no-op if already reconciled, C18)."""

        if not self._team_view.startup_reconciled:
            await self._team_view.reconcile_startup(now=self._clock())

    async def expire_unsent_copies(self, *, now: Optional[datetime] = None) -> list[TeamTaskCustodyRecord]:
        """Sweep unclaimed expired ``task.request`` copies (Step 1 open point)."""

        moment = now or self._clock()
        expired = await asyncio.to_thread(
            self._repository.expire_unsent_copies,
            team_id=self._team_id,
            now=moment,
            clock_skew_seconds=CLOCK_SKEW_SECONDS,
        )
        for record in expired:
            self._logger.info(
                "Expired unclaimed task.request copy. event=team_custody_copy_expired_unsent "
                "team=%s task_id=%s root_task_id=%s requester=%s",
                self._team_id,
                record.task_id,
                record.root_task_id,
                record.requester_id,
            )
            if self._blobs is not None and record.task_id == record.root_task_id:
                try:
                    await self._blobs.mark_request_ended_for_task(
                        record.task_id,
                        ended_at=moment,
                        sender_is_lead=False,
                        sender_is_team_services=True,
                    )
                except Exception:
                    self._logger.warning(
                        "Could not end blob request for expired-unsent task copy. "
                        "event=team_custody_copy_expired_blob_failed team=%s task_id=%s",
                        self._team_id,
                        record.task_id,
                        exc_info=True,
                    )
            await self._sync_view_best_effort(record, moment)
            await self.notify_shared_work_task_transition(record, is_terminal=True)
        return expired

    async def sync_pending_team_view(self, *, now: Optional[datetime] = None) -> None:
        """Fast-path retry for startup reconciliation, dirty team-view rows, and due deletes (F11)."""

        moment = now or self._clock()
        if not self._team_view.startup_reconciled:
            await self._team_view.reconcile_startup(now=moment)
        await self._team_view.flush_dirty_and_expired(now=moment)

    async def close_finished_legacy_migrated_rows(
        self, *, now: Optional[datetime] = None
    ) -> list[TeamTaskCustodyRecord]:
        """Close migrated pre-0.10 custody rows whose tasks ended without a protocol 1 ``task.result`` (C28)."""

        moment = now or self._clock()
        closed = await asyncio.to_thread(
            self._repository.close_finished_legacy_migrated_rows,
            self._team_id,
            now=moment,
        )
        for record in closed:
            self._logger.info(
                "Closed migrated legacy custody row whose work ended without a protocol 1 result. "
                "event=team_custody_legacy_migrated_closed team=%s task_id=%s state=%s progress_state=%s",
                self._team_id,
                record.task_id,
                record.state,
                record.progress_state,
            )
            await self._sync_view_best_effort(record, moment)
            await self.notify_shared_work_task_transition(record, is_terminal=True)
        return closed

    async def sweep_dead_holder_stop_requested(
        self, *, now: Optional[datetime] = None, page_size: int = 100
    ) -> list[TeamTaskCustodyRecord]:
        """Close ``STATE_CLAIMED`` + ``stop_requested`` rows whose holder is dead, ended, or window-expired (C56)."""

        moment = now or self._clock()
        batch_size = max(1, int(page_size))
        outbox = self._outbox_fn()
        installation = self._installation_fn()
        closed: list[TeamTaskCustodyRecord] = []
        after_stop_requested_at: Optional[datetime] = None
        after_task_id: Optional[str] = None
        prev_cursor: Optional[tuple[datetime, str]] = None
        while True:
            candidates = await asyncio.to_thread(
                self._repository.list_claimed_stop_requested,
                self._team_id,
                limit=batch_size,
                after_stop_requested_at=after_stop_requested_at,
                after_task_id=after_task_id,
            )
            if not candidates:
                break
            for row in candidates:
                try:
                    window_end = await self._holder_custody_window_open_until(row, now=moment)
                    if window_end is not None:
                        continue

                    def _build_moved(
                        old_row: TeamTaskCustodyRecord,
                        old_holder: str,
                        old_token: int,
                        moved_seq: int,
                    ) -> NewDurableOutboxEntry:
                        assert outbox is not None and installation
                        return outbox.prepare_entry(
                            kind="custody.moved",
                            team=self._team_id,
                            body={
                                "task_id": old_row.task_id,
                                "custody_token": max(1, int(old_token)),
                                "sequence": int(moved_seq),
                                "reason": "cancelled",
                            },
                            audience={
                                "installation": installation,
                                "team": self._team_id,
                                "target": "agent",
                                "id": old_holder,
                            },
                            correlation={
                                "task_id": old_row.task_id,
                                "former_holder": old_holder,
                                "reason": "cancelled",
                            },
                        )

                    updated, moved_entry = await asyncio.to_thread(
                        self._repository.close_dead_holder_stop_requested,
                        team_id=self._team_id,
                        task_id=row.task_id,
                        expected_custody_token=int(row.custody_token),
                        expected_custody_sequence=int(row.custody_sequence),
                        now=moment,
                        build_moved_outbox=_build_moved if (outbox is not None and installation) else None,
                    )
                    if updated is None:
                        continue
                    closed.append(updated)
                    await self._publish_entry_best_effort(moved_entry)
                    if self._blobs is not None and updated.task_id == updated.root_task_id:
                        try:
                            await self._blobs.mark_request_ended_for_task(
                                updated.task_id,
                                ended_at=moment,
                                sender_is_lead=False,
                                sender_is_team_services=True,
                            )
                        except Exception:
                            self._logger.warning(
                                "Could not end blob request for dead-holder stopped task. "
                                "event=team_custody_dead_holder_stop_blob_failed team=%s task_id=%s",
                                self._team_id,
                                updated.task_id,
                                exc_info=True,
                            )
                    await self._sync_view_best_effort(updated, moment)
                    await self.notify_shared_work_task_transition(updated, is_terminal=True)
                    self._logger.info(
                        "Closed stop_requested custody row whose holder is no longer active. "
                        "event=team_custody_dead_holder_stop_closed team=%s task_id=%s prior_holder=%s",
                        self._team_id,
                        updated.task_id,
                        updated.prior_holder_agent_id or "-",
                    )
                except Exception:
                    self._logger.warning(
                        "Could not check or close stop_requested custody row during dead-holder sweep; continuing. "
                        "event=team_custody_dead_holder_stop_row_failed team_id=%s task_id=%s holder_agent_id=%s",
                        self._team_id,
                        row.task_id,
                        row.holder_agent_id or "-",
                        exc_info=True,
                    )
            last = candidates[-1]
            if len(candidates) < batch_size or last.stop_requested_at is None:
                break
            next_cursor = (last.stop_requested_at, last.task_id)
            if next_cursor == prev_cursor:
                break
            prev_cursor = next_cursor
            after_stop_requested_at, after_task_id = next_cursor
        return closed

    async def prune_terminal_pending_access_withdrawals(self, *, now: Optional[datetime] = None) -> int:
        """Prune orphaned pending access withdrawals whose task ended without a new claim (C39)."""

        _ = now
        pruned = await asyncio.to_thread(
            self._repository.prune_terminal_pending_access_withdrawals,
            self._team_id,
        )
        if pruned > 0:
            self._logger.info(
                "Pruned orphaned pending access withdrawals for terminal custody rows. "
                "event=team_pending_access_withdrawals_pruned team=%s pruned=%d",
                self._team_id,
                pruned,
            )
        return pruned

    async def purge_expired_late_work(self, *, now: Optional[datetime] = None) -> tuple[int, int]:
        """Prune expired late-work and former-holder rows past retention (A3, C05)."""

        moment = now or self._clock()
        late_pruned, former_pruned = await asyncio.to_thread(
            self._repository.purge_expired_late_work,
            team_id=self._team_id,
            now=moment,
        )
        if late_pruned > 0 or former_pruned > 0:
            self._logger.info(
                "Pruned expired late-work and former-holder custody rows. "
                "event=team_custody_late_work_pruned team=%s late_work=%d former_holders=%d",
                self._team_id,
                late_pruned,
                former_pruned,
            )
        return late_pruned, former_pruned

    async def maintain(self) -> None:
        """Upkeep pass: sweep expired copies, dead-holder stopped rows, legacy rows, pending withdrawals, late-work retention, and flush team view (C56, C39, C05)."""

        now = self._clock()
        steps = (
            ("expire_unsent_copies", self.expire_unsent_copies),
            ("sweep_dead_holder_stop_requested", self.sweep_dead_holder_stop_requested),
            ("close_finished_legacy_migrated_rows", self.close_finished_legacy_migrated_rows),
            ("prune_terminal_pending_access_withdrawals", self.prune_terminal_pending_access_withdrawals),
            ("purge_expired_late_work", self.purge_expired_late_work),
            ("sync_pending_team_view", self.sync_pending_team_view),
        )
        for step_name, step_fn in steps:
            try:
                await step_fn(now=now)
            except Exception:
                self._logger.warning(
                    "Team custody upkeep step failed; continuing remaining steps. "
                    "event=team_custody_maintain_step_failed team_id=%s step=%s",
                    self._team_id,
                    step_name,
                    exc_info=True,
                )

    async def depart_person(self, person_ref: str, *, now: Optional[datetime] = None) -> int:
        """Stop open tasks (emitting signed ``task.stop`` to claimed holders and withdrawing queued work) and remove ``UA1_TEAM_VIEW_<team>`` entries for a departed person (C01, C06)."""

        moment = now or self._clock()

        def _build_depart_stop(rec: TeamTaskCustodyRecord) -> NewDurableOutboxEntry:
            return self._build_forward_stop_entry(
                rec,
                stop_id=f"depart:{person_ref}:{rec.task_id}",
                cascade=True,
                reason="Person departed from the team.",
                defer_when_not_ready=False,
            )

        results = await asyncio.to_thread(
            self._repository.depart_person_tasks,
            team_id=self._team_id,
            person_ref=person_ref,
            now=moment,
            build_forward_stop_outbox=_build_depart_stop,
        )
        departed_request_ids: set[str] = set()
        for result in results:
            if result.record is not None and result.record.request_id:
                departed_request_ids.add(result.record.request_id)
            if result.action in ("withdrawn", "forwarded_to_holder"):
                task_id = result.record.task_id if result.record is not None else ""
                await self._finalize_stop_result(
                    result,
                    stop_id=f"depart:{person_ref}:{task_id}",
                    now=moment,
                )
            elif result.record is not None:
                await self._sync_view_best_effort(result.record, moment)
        depart_fn = getattr(self._team_view, "depart_person_entries", None)
        if callable(depart_fn):
            try:
                await depart_fn(
                    person_ref,
                    request_ids=departed_request_ids,
                    now=moment,
                )
            except Exception:
                self._logger.warning(
                    "Could not delete departed person's team_view request/objective entries; "
                    "next reconciliation will retry. event=team_custody_depart_view_cleanup_failed "
                    "team=%s",
                    self._team_id,
                    exc_info=True,
                )
        if results:
            self._logger.info(
                "Stopped and cleaned up departed person's task custody and team view entries. "
                "event=team_custody_person_departed team=%s tasks=%d withdrawn=%d forwarded=%d",
                self._team_id,
                len(results),
                sum(1 for r in results if r.action == "withdrawn"),
                sum(1 for r in results if r.action == "forwarded_to_holder"),
            )
        return len(results)


__all__ = [
    "CLOCK_SKEW_SECONDS",
    "CONNECTED_CUSTODY_WINDOW_SECONDS",
    "EARLY_CLAIM_DEFER_SECONDS",
    "INTERMITTENT_CUSTODY_WINDOW_DAYS",
    "TeamCustodyService",
    "custody_window_for_host",
    "forwarded_stop_id",
    "live_authority_token",
]
