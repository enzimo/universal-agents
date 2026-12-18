"""Durable per-task thread records written at task admission (11A.1).

Every admitted task receives a durable ``TaskThreadRecord`` persisted inside the host's
``RuntimeStateStore`` transaction (Decision 82 deferred-flush WAL barrier on agent hosts,
PostgreSQL compatible) together with indexed child delegation and question rows.
Non-named routing rules (``requester``, ``holder``, ``person``, ``team``) resolve
deterministically from this record across restarts with no name lookups, broadcasts,
or guessing fallbacks.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import logging
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

from custom_messages.enums import MessageMetaType
from storage.thread_record_sql import (
    LINK_STATUS_CLOSED,
    LINK_STATUS_OPEN,
    THREAD_STATUS_CLOSED,
    THREAD_STATUS_OPEN,
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
    ThreadAuthorityUpdate,
    ThreadDelegationHolderUpdate,
    ThreadRecordChanges,
    ThreadRoutingContext,
)

DEFAULT_THREAD_TOPOLOGY = "hub_and_spoke"
_TOPOLOGY_AUTHOR_ROLES = frozenset({"lead", "gateway", "edge_adapter", "scheduler", "team_services"})
_SERVICE_CERT_ROLES = ("gateway", "scheduler", "team_services", "edge_adapter")
_AGENT_HOST_CERT_ROLES = frozenset({"lead_host", "worker_host"})
if TYPE_CHECKING:
    from custom_messages.wire.frame import VerifiedFrame

_LOGGER = logging.getLogger(__name__)


class InvalidThreadRecordError(ValueError):
    """Raised when an incoming Protocol 1 request lacks required verified thread-record fields (C14)."""


class DisallowedTopologyError(InvalidThreadRecordError):
    """Raised when a request specifies an unknown, disallowed, or unauthorized topology (C11)."""

    def __init__(
        self,
        message: str,
        *,
        task_id: str,
        sender: str,
        requested_topology: str,
        allowed_topologies: tuple[str, ...],
    ) -> None:
        super().__init__(message)
        self.task_id = task_id
        self.sender = sender
        self.requested_topology = requested_topology
        self.allowed_topologies = allowed_topologies


def effective_step2_topology(
    topology: str,
    *,
    logger: Optional[logging.Logger] = None,
    task_id: Optional[str] = None,
) -> str:
    """Return the active topology enforced by Layer 1-3 guards (11A.2, 13F).

    All four contract topologies (``hub_and_spoke``, ``same_type_peers``, ``all_peers``,
    ``nested``) are active. Only an unknown or empty topology falls back safely to
    ``hub_and_spoke`` with a warning.
    """

    from custom_messages.wire.kinds import TOPOLOGIES

    cleaned = str(topology or "").strip()
    if cleaned in TOPOLOGIES:
        return cleaned
    (logger or _LOGGER).warning(
        "Thread record carried unknown topology %r; falling back to %r. "
        "event=unknown_topology_fallback_to_hub_and_spoke task_id=%s requested_topology=%s",
        topology,
        DEFAULT_THREAD_TOPOLOGY,
        task_id or "-",
        topology,
    )
    return DEFAULT_THREAD_TOPOLOGY


@dataclass(frozen=True)
class ResolvedTarget:
    """Typed destination target resolved strictly from a durable thread record."""

    target: str  # "agent" | "edge" | "team_services" | "pool"
    target_id: str
    delivery_ref: Optional[str] = None


@dataclass(frozen=True)
class TaskThreadRecord:
    """Hydrated per-task thread record with its indexed delegations and questions."""

    row: TaskThreadRecordRow
    delegations: tuple[TaskThreadDelegationRow, ...] = ()
    questions: tuple[TaskThreadQuestionRow, ...] = ()

    @property
    def team_id(self) -> str:
        return self.row.team_id

    @property
    def owner_agent_id(self) -> str:
        return self.row.owner_agent_id

    @property
    def task_id(self) -> str:
        return self.row.task_id

    @property
    def requester_target(self) -> str:
        return self.row.requester_target

    @property
    def requester_id(self) -> str:
        return self.row.requester_id

    @property
    def requester_role(self) -> str:
        return self.row.requester_role

    @property
    def person_ref(self) -> Optional[str]:
        return self.row.person_ref

    @property
    def delivery_ref(self) -> Optional[str]:
        return self.row.delivery_ref

    @property
    def delivery_edge(self) -> Optional[str]:
        return self.row.delivery_edge

    @property
    def root_task_id(self) -> str:
        return self.row.root_task_id

    @property
    def parent_task_id(self) -> Optional[str]:
        return self.row.parent_task_id

    @property
    def origin(self) -> str:
        return self.row.origin

    @property
    def topology(self) -> str:
        return self.row.topology

    @property
    def intent_version(self) -> int:
        return self.row.intent_version

    @property
    def root_request_ref_json(self) -> Optional[str]:
        return self.row.root_request_ref_json

    @property
    def conversation_id(self) -> Optional[str]:
        return self.row.conversation_id

    @property
    def status(self) -> str:
        return self.row.status

    @property
    def open_delegations(self) -> tuple[TaskThreadDelegationRow, ...]:
        return tuple(d for d in self.delegations if d.status == LINK_STATUS_OPEN)

    @property
    def open_questions(self) -> tuple[TaskThreadQuestionRow, ...]:
        return tuple(q for q in self.questions if q.status == LINK_STATUS_OPEN)

    @property
    def is_direct_person_given_work(self) -> bool:
        """Whether this task is direct top-level schedule_run or system_work (fixed rule 3)."""

        return self.row.parent_task_id is None and self.row.origin in {"schedule_run", "system_work"}

    def requester_route(self) -> ResolvedTarget:
        """Resolve the ``requester`` routing rule deterministically from this record."""

        if not self.row.requester_target or not self.row.requester_id:
            raise InvalidThreadRecordError(
                f"Thread record for task {self.row.task_id!r} has no verified requester route."
            )
        delivery_ref = self.row.delivery_ref if self.row.requester_target == "edge" else None
        return ResolvedTarget(
            target=self.row.requester_target,
            target_id=self.row.requester_id,
            delivery_ref=delivery_ref,
        )

    def person_route(self) -> ResolvedTarget:
        """Resolve the ``person`` routing rule deterministically from this record (no fallback guess, C14)."""

        edge = self.row.delivery_edge or (
            self.row.requester_id if self.row.requester_target == "edge" else None
        )
        if not edge:
            raise InvalidThreadRecordError(
                f"Thread record for task {self.row.task_id!r} has no verified gateway delivery edge."
            )
        return ResolvedTarget(
            target="edge",
            target_id=edge,
            delivery_ref=self.row.delivery_ref,
        )

    def delegation_holder(self, child_task_id: str) -> Optional[str]:
        """Current authoritative holder agent ID for a delegated subtask, if known."""

        for item in self.delegations:
            if item.child_task_id == child_task_id:
                return item.holder_agent_id or (
                    item.target_id if item.target_kind == "agent" else None
                )
        return None


def verified_sender_role_from_frame(verified: VerifiedFrame) -> str:
    """Derive verified sender role strictly from signed session or non-agent service certificates.

    Never guesses ``lead`` or ``worker`` from host certificate roles (``lead_host`` / ``worker_host``)
    because the lead host holds both roles and runs threaded workers (C02, C14). Any agent-host frame
    without a verified signed session returns ``"unknown"`` so Layer 3 defers and logs instead of guessing.
    """

    session = getattr(verified, "session", None)
    if session is not None:
        role = str(getattr(session, "agent_role", "") or "").strip()
        if role in {"lead", "worker"}:
            return role
    cert = getattr(verified, "certificate", None)
    cert_roles = frozenset(getattr(cert, "roles", ()) or ())
    if cert_roles & _AGENT_HOST_CERT_ROLES:
        # Agent-host frame without a verified session: never infer lead vs worker from host cert roles.
        return "unknown"
    for role in _SERVICE_CERT_ROLES:
        if role in cert_roles:
            return role
    return "unknown"


def _resolve_request_topology(
    work: Mapping[str, Any],
    *,
    task_id: str,
    sender: str,
    requester_role: str,
    allowed_topologies: Sequence[str],
) -> str:
    allowed = tuple(dict.fromkeys(str(t).strip() for t in allowed_topologies if str(t).strip()))
    if not allowed:
        allowed = (DEFAULT_THREAD_TOPOLOGY,)
    raw_value = work.get("topology")
    if raw_value is None:
        if DEFAULT_THREAD_TOPOLOGY not in allowed:
            raise DisallowedTopologyError(
                f"Default topology {DEFAULT_THREAD_TOPOLOGY!r} is not in allowed_topologies {allowed!r}.",
                task_id=task_id,
                sender=sender,
                requested_topology=DEFAULT_THREAD_TOPOLOGY,
                allowed_topologies=allowed,
            )
        return DEFAULT_THREAD_TOPOLOGY
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise DisallowedTopologyError(
            f"Request {task_id!r} carried an invalid work.topology value {raw_value!r}.",
            task_id=task_id,
            sender=sender,
            requested_topology=str(raw_value),
            allowed_topologies=allowed,
        )
    requested = raw_value.strip()
    from custom_messages.wire.kinds import TOPOLOGIES

    if requested not in TOPOLOGIES:
        raise DisallowedTopologyError(
            f"Request {task_id!r} carried unknown work.topology {requested!r}.",
            task_id=task_id,
            sender=sender,
            requested_topology=requested,
            allowed_topologies=allowed,
        )
    if requested not in allowed:
        raise DisallowedTopologyError(
            f"Request {task_id!r} requested topology {requested!r}, which is not allowed for this team ({allowed!r}).",
            task_id=task_id,
            sender=sender,
            requested_topology=requested,
            allowed_topologies=allowed,
        )
    nested_worker_ok = False
    if requested == "nested" and requester_role == "worker":
        raw_chain = work.get("nested_chain")
        if (
            isinstance(raw_chain, list)
            and raw_chain
            and isinstance(raw_chain[0], Mapping)
            and raw_chain[0].get("agent_role") == "lead"
            and isinstance(raw_chain[-1], Mapping)
            and str(raw_chain[-1].get("agent_id") or "").strip() == sender
        ):
            nested_worker_ok = True
    if requested != DEFAULT_THREAD_TOPOLOGY and requester_role not in _TOPOLOGY_AUTHOR_ROLES and not nested_worker_ok:
        raise DisallowedTopologyError(
            f"Request {task_id!r} from unauthorized sender role {requester_role!r} cannot select topology {requested!r}.",
            task_id=task_id,
            sender=sender,
            requested_topology=requested,
            allowed_topologies=allowed,
        )
    return requested


def build_thread_record_from_protocol1_request(
    verified: VerifiedFrame,
    decoded: Any,
    *,
    owner_agent_id: str,
    team_id: str,
    allowed_topologies: Sequence[str] = (DEFAULT_THREAD_TOPOLOGY,),
    now: Optional[str] = None,
) -> TaskThreadRecordRow:
    """Construct a durable ``TaskThreadRecordRow`` strictly from a verified Protocol 1 ``task.request``.

    Raises ``InvalidThreadRecordError`` if ``task_id``, ``reply_target``, ``reply_id``, or ``origin``
    is missing (zero guessing fallbacks, C14), and ``DisallowedTopologyError`` if ``work.topology``
    is unknown, outside ``allowed_topologies``, or set to a non-default topology by an unauthorized
    sender (C11).
    """

    ts = now or datetime.now(timezone.utc).isoformat()
    task_id = str(getattr(decoded, "task_id", "") or "").strip()
    if not task_id:
        raise InvalidThreadRecordError("Decoded protocol 1 task.request is missing task_id.")

    requester_target = str(getattr(decoded, "reply_target", "") or "").strip()
    requester_id = str(getattr(decoded, "reply_id", "") or "").strip()
    if not requester_target or not requester_id:
        raise InvalidThreadRecordError(
            f"Decoded protocol 1 task.request {task_id!r} is missing verified reply_target/reply_id."
        )

    origin = str(getattr(decoded, "origin", "") or "").strip()
    if not origin:
        raise InvalidThreadRecordError(
            f"Decoded protocol 1 task.request {task_id!r} is missing verified work.origin."
        )

    from custom_messages.wire.frame import wire_dump, wire_optional
    from custom_messages.wire.models import TaskRequestBody

    typed_body = verified.body
    typed_work = typed_body.work if isinstance(typed_body, TaskRequestBody) else None
    work: Mapping[str, Any] = wire_dump(typed_work) if typed_work is not None else {}

    requester_role = verified_sender_role_from_frame(verified)
    sender_id = str(
        wire_optional(getattr(verified.frame.issuer, "agent", None))
        or wire_optional(verified.frame.issuer.runtime)
        or "-"
    )
    topology = _resolve_request_topology(
        work,
        task_id=task_id,
        sender=sender_id,
        requester_role=requester_role,
        allowed_topologies=allowed_topologies,
    )

    raw_intent = wire_optional(typed_work.intent) if typed_work is not None else None
    intent_version = 0
    if raw_intent is not None:
        try:
            intent_version = max(0, int(raw_intent.version))
        except (TypeError, ValueError):
            intent_version = 0

    delivery_edge = requester_id if requester_target == "edge" else None

    authority = getattr(verified, "authority", None)
    token = getattr(authority, "token", None) if authority is not None else None
    bound_to = getattr(token, "bound_to", None) if token is not None else None
    authority_token_id = (
        str(token.token_id) if token is not None and getattr(token, "token_id", None) else None
    )
    authority_bound_type = (
        str(bound_to.type) if bound_to is not None and getattr(bound_to, "type", None) else None
    )
    authority_bound_id = (
        str(bound_to.id) if bound_to is not None and getattr(bound_to, "id", None) else None
    )
    authority_schedule_id = (
        str(token.schedule_id)
        if token is not None
        and isinstance(getattr(token, "schedule_id", None), str)
        and token.schedule_id
        else None
    )

    person_ref = getattr(decoded, "person_ref", None)
    if (
        not person_ref
        and token is not None
        and isinstance(getattr(token, "person", None), str)
        and token.person
    ):
        person_ref = str(token.person)

    return TaskThreadRecordRow(
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        task_id=task_id,
        requester_target=requester_target,
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref=str(person_ref) if person_ref else None,
        delivery_ref=str(decoded.delivery_ref) if getattr(decoded, "delivery_ref", None) else None,
        delivery_edge=delivery_edge,
        root_task_id=str(getattr(decoded, "root_task_id", None) or task_id),
        parent_task_id=str(decoded.parent_task_id) if getattr(decoded, "parent_task_id", None) else None,
        origin=origin,
        authority_token_id=authority_token_id,
        authority_bound_type=authority_bound_type,
        authority_bound_id=authority_bound_id,
        authority_schedule_id=authority_schedule_id,
        topology=topology,
        intent_version=intent_version,
        conversation_id=str(decoded.conversation_id) if getattr(decoded, "conversation_id", None) else None,
        status=THREAD_STATUS_OPEN,
        created_at=ts,
        updated_at=ts,
    )


def build_subtask_thread_changes(
    *,
    team_id: Optional[str],
    owner_agent_id: Optional[str],
    parent_task_id: str,
    subtask_id: str,
    header: Any,
    meta: Any,
    now: Optional[str] = None,
) -> Optional[ThreadRecordChanges]:
    """Build transactional thread-record changes when ``TaskManager.add_subtask`` records a delegation or escalation."""

    if not team_id or not owner_agent_id:
        return None
    ts = now or datetime.now(timezone.utc).isoformat()
    to_agent_id = str(getattr(header, "to_agent_id", "") or "").strip()
    to_named_agent_type = str(getattr(meta, "to_named_agent_type", "") or "").strip()
    if getattr(meta, "manager_escalation", None) is not None:
        if to_agent_id:
            esc_peer_target = "agent"
            esc_peer_id = to_agent_id
        elif to_named_agent_type:
            esc_peer_target = "pool"
            esc_peer_id = to_named_agent_type
        else:
            _LOGGER.warning(
                "Skipped thread question row for manager escalation with no resolved peer target. "
                "event=thread_escalation_missing_peer task_id=%s question_id=%s owner_agent_id=%s",
                parent_task_id,
                subtask_id,
                owner_agent_id,
            )
            return None
        return ThreadRecordChanges(
            upsert_questions=(
                TaskThreadQuestionRow(
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    question_id=subtask_id,
                    task_id=parent_task_id,
                    direction="outbound",
                    peer_target=esc_peer_target,
                    peer_id=esc_peer_id,
                    status=LINK_STATUS_OPEN,
                    opened_at=ts,
                    updated_at=ts,
                ),
            )
        )
    if to_named_agent_type:
        target_kind = "pool"
        target_id = to_named_agent_type
        holder_agent_id: Optional[str] = to_agent_id or None
    elif to_agent_id:
        target_kind = "agent"
        target_id = to_agent_id
        holder_agent_id = to_agent_id
    else:
        return None
    return ThreadRecordChanges(
        upsert_delegations=(
            TaskThreadDelegationRow(
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                child_task_id=subtask_id,
                parent_task_id=parent_task_id,
                target_kind=target_kind,
                target_id=target_id,
                holder_agent_id=holder_agent_id,
                status=LINK_STATUS_OPEN,
                opened_at=ts,
                updated_at=ts,
            ),
        )
    )


def build_task_query_thread_changes(
    *,
    team_id: Optional[str],
    owner_agent_id: Optional[str],
    parent_task_id: str,
    task_query: Any,
    parent_task_info: Any,
    agent_id: Optional[str] = None,
    direction: Optional[str] = None,
    now: Optional[str] = None,
) -> Optional[ThreadRecordChanges]:
    """Build transactional thread-record changes for ``TaskManager.add_task_query`` (open question / close on answer, C17)."""

    if not team_id or not owner_agent_id:
        return None
    question_id = str(getattr(task_query, "task_query_id", "") or "").strip()
    if not question_id:
        return None
    ts = now or datetime.now(timezone.utc).isoformat()
    query_type = getattr(task_query, "query_type", None)
    if query_type == MessageMetaType.RESPONSE:
        return ThreadRecordChanges(close_questions=((question_id, ts),))
    if query_type != MessageMetaType.REQUEST:
        return None

    cleaned_agent_id = str(agent_id or "").strip()
    if direction in {"inbound", "outbound"}:
        resolved_direction = direction
    elif cleaned_agent_id and cleaned_agent_id != owner_agent_id:
        resolved_direction = "inbound"
    else:
        resolved_direction = "outbound"

    if resolved_direction == "inbound":
        if not cleaned_agent_id or cleaned_agent_id == owner_agent_id:
            _LOGGER.warning(
                "Skipped inbound thread question row because asking peer agent_id is missing or self. "
                "event=thread_question_missing_inbound_peer task_id=%s question_id=%s owner_agent_id=%s agent_id=%s",
                parent_task_id,
                question_id,
                owner_agent_id,
                cleaned_agent_id or "-",
            )
            return None
        return ThreadRecordChanges(
            upsert_questions=(
                TaskThreadQuestionRow(
                    team_id=team_id,
                    owner_agent_id=owner_agent_id,
                    question_id=question_id,
                    task_id=parent_task_id,
                    direction="inbound",
                    peer_target="agent",
                    peer_id=cleaned_agent_id,
                    status=LINK_STATUS_OPEN,
                    opened_at=ts,
                    updated_at=ts,
                ),
            )
        )

    parent_header = getattr(parent_task_info, "header", None)
    parent_meta = getattr(parent_task_info, "meta", None)
    gw_ctx = getattr(parent_meta, "gateway_context", None)
    response_route = str(getattr(parent_header, "response_routing_key", "") or "").strip()
    from_agent_id = str(getattr(parent_header, "from_agent_id", "") or "").strip()
    if getattr(gw_ctx, "delivery_ref", None):
        peer_target = "edge"
        if response_route.startswith("edge:"):
            peer_id = response_route.removeprefix("edge:").strip()
        else:
            peer_id = response_route or from_agent_id
    else:
        peer_target = "agent"
        peer_id = from_agent_id or response_route
    if not peer_id or (peer_target == "agent" and peer_id == owner_agent_id):
        _LOGGER.warning(
            "Skipped outbound thread question row because parent task has no verified peer route (C17). "
            "event=thread_question_missing_outbound_peer task_id=%s question_id=%s owner_agent_id=%s peer_target=%s",
            parent_task_id,
            question_id,
            owner_agent_id,
            peer_target,
        )
        return None
    return ThreadRecordChanges(
        upsert_questions=(
            TaskThreadQuestionRow(
                team_id=team_id,
                owner_agent_id=owner_agent_id,
                question_id=question_id,
                task_id=parent_task_id,
                direction="outbound",
                peer_target=peer_target,
                peer_id=peer_id,
                status=LINK_STATUS_OPEN,
                opened_at=ts,
                updated_at=ts,
            ),
        )
    )


def build_custody_confirmed_authority_changes(
    *,
    task_id: str,
    task_context: Any,
    person_ref: Optional[str] = None,
    now: Optional[str] = None,
) -> Optional[ThreadRecordChanges]:
    """Build transactional authority-binding update when ``custody.confirmed`` attaches a pool token (Decision 43)."""

    if task_context is None and not person_ref:
        return None
    bound_to = getattr(task_context, "bound_to", None) if task_context is not None else None
    authority_token_id = (
        str(task_context.token_id)
        if task_context is not None and getattr(task_context, "token_id", None)
        else None
    )
    authority_bound_type = (
        str(bound_to.type) if bound_to is not None and getattr(bound_to, "type", None) else None
    )
    authority_bound_id = (
        str(bound_to.id) if bound_to is not None and getattr(bound_to, "id", None) else None
    )
    raw_schedule_id = getattr(task_context, "schedule_id", None) if task_context is not None else None
    authority_schedule_id = (
        str(raw_schedule_id).strip()
        if isinstance(raw_schedule_id, str) and raw_schedule_id.strip()
        else None
    )
    resolved_person_ref = (
        str(person_ref).strip()
        if isinstance(person_ref, str) and person_ref.strip()
        else (
            str(task_context.person).strip()
            if task_context is not None
            and isinstance(getattr(task_context, "person", None), str)
            and task_context.person.strip()
            else None
        )
    )
    if not any(
        (
            authority_token_id,
            authority_bound_type,
            authority_bound_id,
            authority_schedule_id,
            resolved_person_ref,
        )
    ):
        return None
    return ThreadRecordChanges(
        authority_updates=(
            ThreadAuthorityUpdate(
                task_id=task_id,
                authority_token_id=authority_token_id,
                authority_bound_type=authority_bound_type,
                authority_bound_id=authority_bound_id,
                authority_schedule_id=authority_schedule_id,
                person_ref=resolved_person_ref,
                updated_at=now,
            ),
        )
    )


class ThreadRecordStore:
    """Read-only + row-builder facade for one agent's per-task thread records (C12).

    All production mutations go through ``RuntimeStateStore.admit_protocol1_task_runtime``,
    ``RuntimeStateStore.save_task_runtime``, or ``RuntimeStateStore.commit_protocol1_replay_with_thread_changes``
    using ``ThreadRecordChanges`` so thread rows never commit out of transaction with the runtime snapshot.
    """

    def __init__(self, runtime_state_store: Any, *, team_id: str, owner_agent_id: str) -> None:
        self._store = runtime_state_store
        self._team_id = str(team_id)
        self._owner_agent_id = str(owner_agent_id)

    @property
    def team_id(self) -> str:
        return self._team_id

    @property
    def owner_agent_id(self) -> str:
        return self._owner_agent_id

    def set_owner_agent_id(self, owner_agent_id: str) -> None:
        self._owner_agent_id = str(owner_agent_id)

    def get(self, task_id: str) -> Optional[TaskThreadRecord]:
        row = self._store.get_task_thread_record(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            task_id=task_id,
        )
        if row is None:
            return None
        delegations = tuple(
            self._store.list_task_thread_delegations(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                parent_task_id=task_id,
            )
        )
        questions = tuple(
            self._store.list_task_thread_questions(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                task_id=task_id,
            )
        )
        return TaskThreadRecord(row=row, delegations=delegations, questions=questions)

    def require(self, task_id: str) -> TaskThreadRecord:
        record = self.get(task_id)
        if record is None:
            raise LookupError(
                f"No durable thread record for team={self._team_id!r} "
                f"owner={self._owner_agent_id!r} task_id={task_id!r}."
            )
        return record

    def list_records(self, *, status: Optional[str] = None) -> list[TaskThreadRecord]:
        rows = self._store.list_task_thread_records(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            status=status,
        )
        return [
            TaskThreadRecord(
                row=row,
                delegations=tuple(
                    self._store.list_task_thread_delegations(
                        team_id=self._team_id,
                        owner_agent_id=self._owner_agent_id,
                        parent_task_id=row.task_id,
                    )
                ),
                questions=tuple(
                    self._store.list_task_thread_questions(
                        team_id=self._team_id,
                        owner_agent_id=self._owner_agent_id,
                        task_id=row.task_id,
                    )
                ),
            )
            for row in rows
        ]

    def find_by_root_task_id(self, root_task_id: str) -> Optional[TaskThreadRecordRow]:
        """Return the owner's thread record row sharing ``root_task_id`` (active preferred)."""

        target = str(root_task_id or "").strip()
        if not target:
            return None
        rows = self._store.list_task_thread_records(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            status=None,
        )
        fallback: Optional[TaskThreadRecordRow] = None
        for row in rows:
            if not isinstance(row, TaskThreadRecordRow) or row.root_task_id != target:
                continue
            if row.status in {"open", "active"}:
                return row
            if fallback is None:
                fallback = row
        return fallback

    def get_delegation_by_child(self, child_task_id: str) -> Optional[TaskThreadDelegationRow]:
        row = self._store.get_task_thread_delegation_by_child(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            child_task_id=child_task_id,
        )
        return row if isinstance(row, TaskThreadDelegationRow) else None

    def get_question(self, question_id: str) -> Optional[TaskThreadQuestionRow]:
        row = self._store.get_task_thread_question(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            question_id=question_id,
        )
        return row if isinstance(row, TaskThreadQuestionRow) else None

    def get_routing_context(
        self,
        *,
        task_id: Optional[str] = None,
        question_id: Optional[str] = None,
    ) -> ThreadRoutingContext:
        """Fetch record, child delegation, question, and optional parent topology in one DB round trip (C22)."""

        getter = getattr(self._store, "get_task_thread_routing_context", None)
        if callable(getter):
            result = getter(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                task_id=task_id,
                question_id=question_id,
            )
            if isinstance(result, ThreadRoutingContext):
                return result
        record = (
            self._store.get_task_thread_record(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                task_id=task_id,
            )
            if task_id
            else None
        )
        delegation = self.get_delegation_by_child(task_id) if task_id else None
        question = self.get_question(question_id) if question_id else None
        parent_topology: Optional[str] = None
        if record is None and delegation is not None:
            parent_row = self._store.get_task_thread_record(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                task_id=delegation.parent_task_id,
            )
            if parent_row is not None:
                parent_topology = parent_row.topology
        return ThreadRoutingContext(
            record=record,
            delegation=delegation,
            question=question,
            parent_topology=parent_topology,
        )

    def get_root_request_ref_json(self, task_id: str) -> Optional[str]:
        """Return the persisted ``root_request_ref_json`` for ``task_id``, if any (F6)."""

        rec = self.get(task_id)
        return rec.root_request_ref_json if rec is not None else None

    def set_root_request_ref(self, task_id: str, root_request_ref_json: str) -> bool:
        """Persist ``root_request_ref_json`` onto an existing thread record row (F6)."""

        return bool(
            self._store.set_task_thread_root_request_ref(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                task_id=task_id,
                root_request_ref_json=root_request_ref_json,
            )
        )

    def build_delegation_row(
        self,
        *,
        parent_task_id: str,
        child_task_id: str,
        target_kind: str,
        target_id: str,
        holder_agent_id: Optional[str] = None,
        now: Optional[str] = None,
    ) -> TaskThreadDelegationRow:
        ts = now or datetime.now(timezone.utc).isoformat()
        resolved_holder = holder_agent_id or (target_id if target_kind == "agent" else None)
        return TaskThreadDelegationRow(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            child_task_id=child_task_id,
            parent_task_id=parent_task_id,
            target_kind=target_kind,
            target_id=target_id,
            holder_agent_id=resolved_holder,
            status=LINK_STATUS_OPEN,
            opened_at=ts,
            updated_at=ts,
        )

    def build_question_row(
        self,
        *,
        task_id: str,
        question_id: str,
        direction: str,
        peer_target: str,
        peer_id: str,
        now: Optional[str] = None,
    ) -> TaskThreadQuestionRow:
        ts = now or datetime.now(timezone.utc).isoformat()
        return TaskThreadQuestionRow(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            question_id=question_id,
            task_id=task_id,
            direction=direction,
            peer_target=peer_target,
            peer_id=peer_id,
            status=LINK_STATUS_OPEN,
            opened_at=ts,
            updated_at=ts,
        )


__all__ = [
    "DEFAULT_THREAD_TOPOLOGY",
    "DisallowedTopologyError",
    "InvalidThreadRecordError",
    "LINK_STATUS_CLOSED",
    "LINK_STATUS_OPEN",
    "ResolvedTarget",
    "THREAD_STATUS_CLOSED",
    "THREAD_STATUS_OPEN",
    "TaskThreadDelegationRow",
    "TaskThreadQuestionRow",
    "TaskThreadRecord",
    "TaskThreadRecordRow",
    "ThreadAuthorityUpdate",
    "ThreadDelegationHolderUpdate",
    "ThreadRecordChanges",
    "ThreadRecordStore",
    "ThreadRoutingContext",
    "build_custody_confirmed_authority_changes",
    "build_subtask_thread_changes",
    "build_task_query_thread_changes",
    "build_thread_record_from_protocol1_request",
    "effective_step2_topology",
    "verified_sender_role_from_frame",
]
