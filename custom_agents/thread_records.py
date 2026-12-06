"""Durable per-task thread records written at task admission (11A.1).

Every admitted task receives a durable ``TaskThreadRecord`` persisted in the host's
``RuntimeStateStore`` (SQLite ``synchronous=FULL`` / PostgreSQL) together with indexed
child delegation and question rows. Non-named routing rules (``requester``, ``holder``,
``person``, ``team``) resolve deterministically from this record across restarts with
no name lookups, broadcasts, or heuristics.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional

from custom_messages.wire.kinds import TOPOLOGIES
from custom_messages.wire.frame import VerifiedFrame
from storage.thread_record_sql import (
    LINK_STATUS_CLOSED,
    LINK_STATUS_OPEN,
    THREAD_STATUS_CLOSED,
    THREAD_STATUS_OPEN,
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
)

DEFAULT_THREAD_TOPOLOGY = "hub_and_spoke"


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
            raise ValueError(
                f"Thread record for task {self.row.task_id!r} has no verified requester route."
            )
        delivery_ref = self.row.delivery_ref if self.row.requester_target == "edge" else None
        return ResolvedTarget(
            target=self.row.requester_target,
            target_id=self.row.requester_id,
            delivery_ref=delivery_ref,
        )

    def person_route(self, *, fallback_edge: Optional[str] = None) -> ResolvedTarget:
        """Resolve the ``person`` routing rule deterministically from this record."""

        edge = self.row.delivery_edge or (
            self.row.requester_id if self.row.requester_target == "edge" else None
        ) or (fallback_edge.strip() if isinstance(fallback_edge, str) and fallback_edge.strip() else None)
        if not edge:
            raise ValueError(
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
    """Derive verified sender role strictly from signed session or host certificate roles.

    Never relies on host certificate roles alone for agent-signed frames because the lead
    host process holds both ``lead_host`` and ``worker_host`` roles and runs threaded workers.
    """

    session = getattr(verified, "session", None)
    if session is not None:
        role = str(getattr(session, "agent_role", "") or "").strip()
        if role in {"lead", "worker"}:
            return role
    cert = getattr(verified, "certificate", None)
    cert_roles = frozenset(getattr(cert, "roles", ()) or ())
    for role in ("gateway", "scheduler", "team_services", "edge_adapter"):
        if role in cert_roles:
            return role
    if "lead_host" in cert_roles and "worker_host" not in cert_roles:
        return "lead"
    if "worker_host" in cert_roles:
        return "worker"
    return "unknown"


def build_thread_record_from_protocol1_request(
    verified: VerifiedFrame,
    decoded: Any,
    *,
    owner_agent_id: str,
    team_id: str,
    default_topology: str = DEFAULT_THREAD_TOPOLOGY,
    now: Optional[str] = None,
) -> TaskThreadRecordRow:
    """Construct a durable ``TaskThreadRecordRow`` from a verified Protocol 1 ``task.request``."""

    ts = now or datetime.now(timezone.utc).isoformat()
    body = verified.raw.get("body")
    work = body.get("work") if isinstance(body, Mapping) else {}
    if not isinstance(work, Mapping):
        work = {}

    raw_topology = str(work.get("topology") or default_topology or DEFAULT_THREAD_TOPOLOGY).strip()
    topology = raw_topology if raw_topology in TOPOLOGIES else DEFAULT_THREAD_TOPOLOGY

    raw_intent = work.get("intent")
    intent_version = 0
    if isinstance(raw_intent, Mapping):
        try:
            intent_version = max(0, int(raw_intent.get("version", 0)))
        except (TypeError, ValueError):
            intent_version = 0

    requester_target = str(getattr(decoded, "reply_target", "") or "").strip()
    requester_id = str(getattr(decoded, "reply_id", "") or "").strip()
    if not requester_target or not requester_id:
        raw_reply_to = work.get("reply_to")
        reply_to: Mapping[str, Any] = raw_reply_to if isinstance(raw_reply_to, Mapping) else {}
        requester_target = str(reply_to.get("target") or "agent").strip()
        requester_id = str(
            reply_to.get("id")
            or getattr(verified.frame.issuer, "agent", None)
            or verified.frame.issuer.runtime
        ).strip()

    requester_role = verified_sender_role_from_frame(verified)
    if requester_target == "edge" and requester_role not in {"gateway", "edge_adapter"}:
        # Scheduled runs dispatched by scheduler/team_services with reply_to.target='edge'
        # still preserve their verified issuer role (scheduler/team_services/lead).
        pass

    delivery_edge = requester_id if requester_target == "edge" else None

    authority = getattr(verified, "authority", None)
    token = getattr(authority, "token", None) if authority is not None else None
    bound_to = getattr(token, "bound_to", None) if token is not None else None
    authority_token_id = str(token.token_id) if token is not None and getattr(token, "token_id", None) else None
    authority_bound_type = str(bound_to.type) if bound_to is not None and getattr(bound_to, "type", None) else None
    authority_bound_id = str(bound_to.id) if bound_to is not None and getattr(bound_to, "id", None) else None
    authority_schedule_id = (
        str(token.schedule_id)
        if token is not None and isinstance(getattr(token, "schedule_id", None), str) and token.schedule_id
        else None
    )

    person_ref = getattr(decoded, "person_ref", None)
    if not person_ref and token is not None and isinstance(getattr(token, "person", None), str) and token.person:
        person_ref = str(token.person)

    return TaskThreadRecordRow(
        team_id=team_id,
        owner_agent_id=owner_agent_id,
        task_id=str(decoded.task_id),
        requester_target=requester_target,
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref=str(person_ref) if person_ref else None,
        delivery_ref=str(decoded.delivery_ref) if getattr(decoded, "delivery_ref", None) else None,
        delivery_edge=delivery_edge,
        root_task_id=str(decoded.root_task_id or decoded.task_id),
        parent_task_id=str(decoded.parent_task_id) if getattr(decoded, "parent_task_id", None) else None,
        origin=str(decoded.origin or "person_request"),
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


class ThreadRecordStore:
    """High-level durable facade for one agent's per-task thread records."""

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

    def record_admission(self, row: TaskThreadRecordRow) -> TaskThreadRecord:
        self._store.upsert_task_thread_record(row)
        return self.require(row.task_id)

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

    def record_open_delegation(
        self,
        *,
        parent_task_id: str,
        child_task_id: str,
        target_kind: str,
        target_id: str,
        holder_agent_id: Optional[str] = None,
        now: Optional[str] = None,
    ) -> TaskThreadDelegationRow:
        row = self.build_delegation_row(
            parent_task_id=parent_task_id,
            child_task_id=child_task_id,
            target_kind=target_kind,
            target_id=target_id,
            holder_agent_id=holder_agent_id,
            now=now,
        )
        self._store.upsert_task_thread_delegation(row)
        return row

    def get_delegation_by_child(self, child_task_id: str) -> Optional[TaskThreadDelegationRow]:
        row = self._store.get_task_thread_delegation_by_child(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            child_task_id=child_task_id,
        )
        return row if isinstance(row, TaskThreadDelegationRow) else None

    def update_delegation_holder(
        self,
        child_task_id: str,
        holder_agent_id: Optional[str],
        *,
        now: Optional[str] = None,
    ) -> bool:
        return bool(
            self._store.update_task_thread_delegation_holder(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                child_task_id=child_task_id,
                holder_agent_id=holder_agent_id,
                now=now,
            )
        )

    def close_delegation(self, child_task_id: str, *, now: Optional[str] = None) -> bool:
        return bool(
            self._store.close_task_thread_delegation(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                child_task_id=child_task_id,
                now=now,
            )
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

    def record_open_question(
        self,
        *,
        task_id: str,
        question_id: str,
        direction: str,
        peer_target: str,
        peer_id: str,
        now: Optional[str] = None,
    ) -> TaskThreadQuestionRow:
        row = self.build_question_row(
            task_id=task_id,
            question_id=question_id,
            direction=direction,
            peer_target=peer_target,
            peer_id=peer_id,
            now=now,
        )
        self._store.upsert_task_thread_question(row)
        return row

    def get_question(self, question_id: str) -> Optional[TaskThreadQuestionRow]:
        row = self._store.get_task_thread_question(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            question_id=question_id,
        )
        return row if isinstance(row, TaskThreadQuestionRow) else None

    def close_question(self, question_id: str, *, now: Optional[str] = None) -> bool:
        return bool(
            self._store.close_task_thread_question(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                question_id=question_id,
                now=now,
            )
        )

    def close_record(self, task_id: str, *, now: Optional[str] = None) -> bool:
        return bool(
            self._store.close_task_thread_record(
                team_id=self._team_id,
                owner_agent_id=self._owner_agent_id,
                task_id=task_id,
                now=now,
            )
        )

    def delete_record(self, task_id: str) -> None:
        self._store.delete_task_thread_record(
            team_id=self._team_id,
            owner_agent_id=self._owner_agent_id,
            task_id=task_id,
        )


__all__ = [
    "DEFAULT_THREAD_TOPOLOGY",
    "LINK_STATUS_CLOSED",
    "LINK_STATUS_OPEN",
    "ResolvedTarget",
    "THREAD_STATUS_CLOSED",
    "THREAD_STATUS_OPEN",
    "TaskThreadDelegationRow",
    "TaskThreadQuestionRow",
    "TaskThreadRecord",
    "TaskThreadRecordRow",
    "ThreadRecordStore",
    "build_thread_record_from_protocol1_request",
    "verified_sender_role_from_frame",
]
