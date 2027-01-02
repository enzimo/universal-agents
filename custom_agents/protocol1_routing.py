"""Single table-driven Protocol 1 router and 3-layer topology guard (11A.1, 11A.2, A2).

Driven strictly by ``custom_messages.wire.kinds.KINDS``, ``TOPOLOGIES``,
``REQUESTER_KINDS``, ``custom_messages.wire.topology.edge_allowed``, and
``contracts/messages/v1/team-topologies.yaml`` (for ``contact_text``).

Three enforcement layers:
1. Model prompt / action exposure: ``render_topology_contact_paragraph(role, topology)``
   sourced from ``team-topologies.yaml``.
2. Sending-host publish gate: ``classify_outbound_publish`` + ``enforce_outbound_topology``
   called from the single checked publish gate on ``AgentProtocol1WorkBridge`` (C03).
3. Receiving-host admission check: ``enforce_inbound_topology_on_agent`` (inbox/pool/control),
   ``enforce_inbound_topology_on_gateway`` (edge queue), and ``check_task_probe_topology``
   (live_controls). Cold team-view caches refresh once and defer (``DeferDelivery``) rather
   than emitting terminal ``edge_not_allowed`` when facts are unavailable (C02, C14).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from functools import lru_cache
import inspect
import logging
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from custom_agents.nested_delegation import (
    PEER_TOPOLOGIES,
    validate_nested_delegation,
    validate_peer_exchange,
)
from storage.thread_record_sql import (
    TaskThreadDelegationRow,
    TaskThreadQuestionRow,
    TaskThreadRecordRow,
)
from storage.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    ResolvedTarget,
    TaskThreadRecord,
    ThreadRecordStore,
    effective_step2_topology,
    verified_sender_role_from_frame,
)
from storage.thread_record_sql import ThreadRoutingContext
from pydantic import MISSING

from ua_kernel.shared_work_text import is_top_level_scheduled_or_system_work
from ua_kernel.yaml_loading import load_yaml
from custom_messages.wire.frame import VerifiedFrame, wire_dump, wire_optional
from custom_messages.wire.kinds import KINDS, REQUESTER_KINDS, TOPOLOGIES
from custom_messages.wire.models import RecipientAdministrators, RecipientPerson, TaskRequestBody, WireModel
from custom_messages.wire.topology import DOWN, NOT_CHECKED, PERSON, edge_allowed
from storage.protocol1_durable_types import DeferDelivery, DeliveryRefused

_LOGGER = logging.getLogger(__name__)
_TEAM_TOPOLOGIES_YAML = (
    Path(__file__).resolve().parent.parent
    / "contracts"
    / "messages"
    / "v1"
    / "team-topologies.yaml"
)
_SERVICE_SENDER_ROLES = frozenset({"gateway", "scheduler", "team_services", "edge_adapter"})
_DIRECT_PERSON_OUTPUT_KINDS = frozenset({"task.result", "person.notify"})


def _is_upward_requester_kind(kind: str) -> bool:
    """Registry-driven check: kinds routed to the requester on edge ``up`` (excludes ``task.question``)."""

    spec = KINDS[kind]
    return spec.routing == "requester" and "up" in spec.topology_edges and kind != "task.question"


def _is_downward_control_kind(kind: str) -> bool:
    """Registry-driven check: holder-routed or down-only control kinds (``task.steer``, ``task.stop``, ``task.probe``, ``agent.*``)."""

    spec = KINDS[kind]
    return spec.routing == "holder" or spec.topology_edges == (DOWN,) or kind == "question.closed"


class TopologyEdgeNotAllowedError(PermissionError):
    """Raised by Layer 2 send-side enforcement before publishing a disallowed edge."""

    def __init__(
        self,
        message: str,
        *,
        kind: str,
        topology: str,
        sender_role: str,
        edge: str,
        task_id: Optional[str] = None,
        sender_id: Optional[str] = None,
        target: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.topology = topology
        self.sender_role = sender_role
        self.edge = edge
        self.task_id = task_id
        self.sender_id = sender_id
        self.target = target


@dataclass(frozen=True)
class RoutingDecision:
    """Result of classifying an outbound or inbound Protocol 1 frame against the contract registry."""

    kind: str
    routing_rule: str
    edge: str
    topology: str
    sender_role: str
    given_by_person: bool = False
    target: Optional[ResolvedTarget] = None
    validation_error: Optional[str] = None


@lru_cache(maxsize=1)
def load_topology_contact_texts() -> dict[str, dict[str, str]]:
    """Load ``contact_text`` paragraphs for every topology and role from ``team-topologies.yaml``."""

    raw = load_yaml(_TEAM_TOPOLOGIES_YAML.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Invalid team-topologies.yaml at {_TEAM_TOPOLOGIES_YAML}")
    raw_topologies = raw.get("topologies")
    if not isinstance(raw_topologies, Mapping):
        raise ValueError(f"team-topologies.yaml missing 'topologies' mapping at {_TEAM_TOPOLOGIES_YAML}")
    result: dict[str, dict[str, str]] = {}
    for topo_name, topo_cfg in raw_topologies.items():
        if not isinstance(topo_cfg, Mapping):
            continue
        contact_text = topo_cfg.get("contact_text")
        if not isinstance(contact_text, Mapping):
            continue
        result[str(topo_name)] = {
            str(role): str(text).strip()
            for role, text in contact_text.items()
            if isinstance(text, str) and text.strip()
        }
    return result


def render_topology_contact_paragraph(
    agent_role: str,
    *,
    topology: str = DEFAULT_THREAD_TOPOLOGY,
    allowed_topologies: Sequence[str] = (DEFAULT_THREAD_TOPOLOGY,),
    logger: Optional[logging.Logger] = None,
) -> str:
    """Render the Layer 1 generated contact-rules paragraph for an agent system prompt (11A.2)."""

    role = "lead" if str(agent_role or "").strip().lower() == "lead" else "worker"
    active_topology = effective_step2_topology(topology, logger=logger)
    texts = load_topology_contact_texts()
    role_map = texts.get(active_topology) or texts.get(DEFAULT_THREAD_TOPOLOGY) or {}
    paragraph = role_map.get(role)
    if not paragraph:
        raise KeyError(
            f"Missing contact_text for topology={active_topology!r} role={role!r} in {_TEAM_TOPOLOGIES_YAML}"
        )
    allowed_clean = tuple(dict.fromkeys(str(t).strip() for t in allowed_topologies if str(t).strip()))
    if role == "lead" and len(allowed_clean) > 1:
        allowed_list = ", ".join(allowed_clean)
        return (
            f"Team communication topology ({active_topology}; configured allowed: {allowed_list}): "
            f"{paragraph}"
        )
    return f"Team communication topology ({active_topology}): {paragraph}"


def resolve_rule_target(
    kind: str,
    *,
    thread_record: Optional[TaskThreadRecord] = None,
    child_task_id: Optional[str] = None,
    question_id: Optional[str] = None,
    explicit_target: Optional[str] = None,
    explicit_target_id: Optional[str] = None,
) -> ResolvedTarget:
    """Resolve destination strictly from ``KINDS[kind].routing_rule`` and durable thread record (11A.1)."""

    spec = KINDS[kind]
    rule = spec.routing
    if rule == "team":
        return ResolvedTarget(target="team_services", target_id="team_services")
    if rule == "person":
        if thread_record is None:
            raise ValueError(f"Routing rule 'person' for {kind!r} requires a durable TaskThreadRecord.")
        return thread_record.person_route()
    if rule == "requester":
        if thread_record is None:
            raise ValueError(f"Routing rule 'requester' for {kind!r} requires a durable TaskThreadRecord.")
        return thread_record.requester_route()
    if rule == "holder":
        if thread_record is not None and child_task_id:
            holder = thread_record.delegation_holder(child_task_id)
            if holder:
                return ResolvedTarget(target="agent", target_id=holder)
        if explicit_target and explicit_target_id:
            return ResolvedTarget(target=explicit_target, target_id=explicit_target_id)
        raise ValueError(
            f"Routing rule 'holder' for {kind!r} has no verified holder for child_task_id={child_task_id!r}."
        )
    if rule == "named":
        if explicit_target and explicit_target_id:
            return ResolvedTarget(target=explicit_target, target_id=explicit_target_id)
        if question_id and thread_record is not None:
            for q in thread_record.questions:
                if q.question_id == question_id:
                    return ResolvedTarget(target=q.peer_target, target_id=q.peer_id)
        raise ValueError(f"Routing rule 'named' for {kind!r} requires an explicit target and target_id.")
    if explicit_target and explicit_target_id:
        return ResolvedTarget(target=explicit_target, target_id=explicit_target_id)
    raise ValueError(f"Unsupported routing_rule {rule!r} for kind {kind!r}.")


def _extract_task_id_from_body(body: Mapping[str, Any], correlation: Optional[Mapping[str, Any]] = None) -> Optional[str]:
    for key in ("task_id", "source_task_id"):
        raw = body.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    if isinstance(correlation, Mapping):
        raw_corr = correlation.get("task_id")
        if isinstance(raw_corr, str) and raw_corr.strip():
            return raw_corr.strip()
    return None


def _extract_question_id_from_body(
    body: Mapping[str, Any], correlation: Optional[Mapping[str, Any]] = None
) -> Optional[str]:
    raw = body.get("question_id")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    if isinstance(correlation, Mapping):
        raw_corr = correlation.get("question_id")
        if isinstance(raw_corr, str) and raw_corr.strip():
            return raw_corr.strip()
    return None




def resolve_local_execution_task_id(
    task_id: Optional[str],
    *,
    task_info_lookup: Any = None,
) -> Optional[str]:
    """Map local plan-step or isolated-recovery task IDs back to their owning task ID (C34).

    Follows only local ``plan_step_task_links`` and ``recovery_links`` on the owning
    ``TaskManager`` (never delegation parent links), so an isolated plan-step or recovery
    turn is judged by the thread record and origin of the task it executes on behalf of.
    """

    if not task_id:
        return None
    owner = getattr(task_info_lookup, "__self__", None)
    plan_coord = getattr(owner, "plan_coordinator", None) if owner is not None else None
    if plan_coord is None:
        if owner is not None and not isinstance(owner, dict) and hasattr(owner, "task_state"):
            _LOGGER.warning(
                "TaskManager is missing plan_coordinator while resolving plan/recovery root_task_id; returning task_id. "
                "event=protocol1_routing_missing_plan_coordinator task_id=%s",
                task_id,
            )
        return task_id
    current = str(task_id).strip()
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        next_id: Optional[str] = None
        step_link = plan_coord.get_plan_step_task_link(current)
        candidate = (
            str(getattr(step_link, "root_task_id", "") or "").strip()
            if step_link is not None
            else ""
        )
        if candidate and candidate != current:
            next_id = candidate
        if next_id is None:
            rec_link = plan_coord.get_recovery_link(current)
            candidate = (
                str(getattr(rec_link, "original_task_id", "") or "").strip()
                if rec_link is not None
                else ""
            )
            if candidate and candidate != current:
                next_id = candidate
        if next_id is None:
            break
        current = next_id
    return current or task_id


def _authority_bound_to(token: Any) -> tuple[str, str]:
    """Extract ``(bound_to.type, bound_to.id)`` from an AuthorityTokenRecord or mapping."""

    if token is None:
        return "", ""
    bound = token.get("bound_to") if isinstance(token, Mapping) else getattr(token, "bound_to", None)
    if bound is None:
        return "", ""
    b_type = (
        str(bound.get("type") or "").strip()
        if isinstance(bound, Mapping)
        else str(getattr(bound, "type", "") or "").strip()
    )
    b_id = (
        str(bound.get("id") or "").strip()
        if isinstance(bound, Mapping)
        else str(getattr(bound, "id", "") or "").strip()
    )
    return b_type, b_id


def _is_direct_person_given_record(
    record: Optional[TaskThreadRecord | TaskThreadRecordRow],
    *,
    kind: str,
    task_info: Any = None,
    authority: Optional[Mapping[str, Any]] = None,
    schedule_run: Any = None,
    task_id: Optional[str] = None,
) -> bool:
    """Whether ``kind`` qualifies as direct person-given work output (fixed rule 3 / C04, C30, C33, C34)."""

    if kind not in _DIRECT_PERSON_OUTPUT_KINDS:
        return False
    if record is not None:
        if isinstance(record, TaskThreadRecord):
            return record.is_direct_person_given_work
        return is_top_level_scheduled_or_system_work(record.origin, record.parent_task_id)
    if task_info is not None:
        origin = str(getattr(task_info, "protocol1_origin", "") or "").strip().lower()
        parent_id = getattr(getattr(task_info, "task", None), "parent_task_id", None)
        if parent_id is not None or origin == "delegation":
            return False
        info_task_id = str(getattr(getattr(task_info, "task", None), "task_id", "") or "").strip() or (task_id or "")
        proto_root_id = str(getattr(task_info, "protocol1_root_task_id", "") or "").strip()
        if proto_root_id and info_task_id and proto_root_id != info_task_id:
            return False
        gw_ctx = getattr(getattr(task_info, "meta", None), "gateway_context", None)
        tc = getattr(gw_ctx, "task_context", None) if gw_ctx is not None else None
        tc_bound_type, tc_bound_id = _authority_bound_to(tc)
        if tc_bound_type == "root_task" and (not info_task_id or not tc_bound_id or tc_bound_id != info_task_id):
            return False
        if is_top_level_scheduled_or_system_work(origin, parent_id):
            return True
        sched_job = str(getattr(gw_ctx, "scheduled_job_id", "") or "").strip() if gw_ctx is not None else ""
        if sched_job:
            return True
    # Signed schedule-run authority token (root_task bound to this exact task_id with schedule_id,
    # or schedule permit) or trusted schedule_run context (e.g. a scheduled worker's cancellation
    # reply or coalesced-fire notice when its active thread record is absent/archived, C30/C33).
    if isinstance(authority, Mapping):
        raw_sched = str(authority.get("schedule_id") or "").strip()
        bound_type, bound_id = _authority_bound_to(authority)
        if bound_type == "schedule" and bound_id:
            return True
        if raw_sched and bound_type == "root_task" and bool(task_id) and bool(bound_id) and bound_id == task_id:
            return True
    if schedule_run is not None:
        raw_sr_sched = (
            str(schedule_run.get("schedule_id") or "").strip()
            if isinstance(schedule_run, Mapping)
            else str(getattr(schedule_run, "schedule_id", "") or "").strip()
        )
        if raw_sr_sched:
            return True
        permit = (
            schedule_run.get("permit")
            if isinstance(schedule_run, Mapping)
            else getattr(schedule_run, "permit", None)
        )
        if permit is not None:
            permit_sched = (
                str(permit.get("schedule_id") or "").strip()
                if isinstance(permit, Mapping)
                else str(getattr(permit, "schedule_id", "") or "").strip()
            )
            if permit_sched:
                return True
            p_type, p_id = _authority_bound_to(permit)
            if p_type == "schedule" and p_id:
                return True
    return False


def _topology_edge_permitted(
    kind: str,
    topology: str,
    sender_role: str,
    edge: str,
    *,
    given_by_person: bool = False,
) -> bool:
    """Check whether ``sender_role`` may send ``kind`` on ``edge`` in ``topology`` (C28).

    Delegates to ``custom_messages.wire.topology.edge_allowed`` and additionally permits a team
    lead's pre-Step-5 escalation replies (``task.claimed``, ``task.result``, ``task.question``,
    etc.) traveling ``down`` to a worker it serves when ``down`` is an allowed lead edge in the
    active topology.
    """

    if edge_allowed(kind, topology, sender_role, edge, given_by_person=given_by_person):
        return True
    if (
        sender_role == "lead"
        and edge == DOWN
        and DOWN in TOPOLOGIES.get(topology, {}).get("lead", ())
        and (_is_upward_requester_kind(kind) or kind == "task.question")
    ):
        return True
    return False


async def load_routing_context_async(
    thread_store: Optional[ThreadRecordStore],
    *,
    task_id: Optional[str] = None,
    question_id: Optional[str] = None,
) -> ThreadRoutingContext:
    """Load thread-record routing context in one batched DB call off the event loop (C22)."""

    if thread_store is None or (not task_id and not question_id):
        return ThreadRoutingContext()
    return await asyncio.to_thread(
        thread_store.get_routing_context,
        task_id=task_id,
        question_id=question_id,
    )


def _task_info_names_worker_target(task_info: Any, target_agent_id: str, sender_agent_id: str) -> bool:
    """Return True when ``task_info`` records ``target_agent_id`` as the worker for this task (C28)."""

    if task_info is None or not target_agent_id or target_agent_id == sender_agent_id:
        return False
    header = getattr(task_info, "header", None)
    for attr in ("from_agent_id", "response_routing_key"):
        val = str(getattr(header, attr, "") or "").strip() if header is not None else ""
        if val == target_agent_id:
            return True
    meta = getattr(task_info, "meta", None)
    esc = getattr(meta, "manager_escalation", None) if meta is not None else None
    if esc is not None:
        for attr in ("reply_worker_agent_id", "source_agent_id", "worker_agent_id"):
            val = str(getattr(esc, attr, "") or "").strip()
            if val == target_agent_id:
                return True
    return False


def _classify_agent_to_agent_edge(
    *,
    kind: str,
    direction_context: Literal["outbound", "inbound"],
    sender_role: str,
    sender_agent_id: str,
    target_agent_id: str,
    target_role: Optional[str],
    record: Optional[TaskThreadRecordRow],
    delegation: Optional[TaskThreadDelegationRow],
    question_row: Optional[TaskThreadQuestionRow],
    custody_requester_matches: bool = False,
    task_info: Any = None,
    topology: str = DEFAULT_THREAD_TOPOLOGY,
) -> str:
    """Single shared agent-to-agent edge classifier used by both Layer 2 and Layer 3 (C20, Phase 7).

    Having one classifier keeps send-side and receive-side rules identical:
    - In ``hub_and_spoke``, a worker sending an upward requester kind (``task.report``, ``task.result``,
      etc.) or ``task.question`` to its team lead (``target_role == 'lead'``) is ALWAYS ``'up'``,
      including for ``schedule_run`` and ``system_work`` tasks whose requester is ``edge``/``scheduler``.
    - Sending those same frames to another worker (``target_role == 'worker'``) is ``'sideways'``
      unless that worker is the verified requester/delegator of the task.
    - In ``nested``, a worker sending ``task.request`` to a non-lead worker travels ``'down'``.
    - In ``same_type_peers`` / ``all_peers``, worker-to-worker ``task.answer`` travels ``'sideways'``.
    """

    if sender_agent_id and target_agent_id and sender_agent_id == target_agent_id:
        return NOT_CHECKED

    if kind == "task.request":
        if sender_role == "lead":
            return DOWN
        if topology == "nested" and target_role != "lead":
            return DOWN
        return "sideways"

    if _is_upward_requester_kind(kind) or kind == "task.question":
        if sender_role == "lead":
            # A lead has no agent above it: replying to a worker (roster worker, delegation,
            # question peer, or the worker that requested an escalation task) travels 'down' (C28).
            if target_role == "lead":
                return "sideways"
            if target_role == "worker":
                return DOWN
            if delegation is not None or custody_requester_matches:
                return DOWN
            if question_row is not None and question_row.peer_id == target_agent_id:
                return DOWN
            if (
                record is not None
                and record.requester_target == "agent"
                and record.requester_id == target_agent_id
            ):
                return DOWN
            if _task_info_names_worker_target(task_info, target_agent_id, sender_agent_id):
                return DOWN
            # Target is not in the roster and no thread, delegation, question, or task_info row
            # explains it; refuse with a distinct edge label rather than guessing 'up' (C28).
            return "unknown_target"
        if target_role == "lead":
            return "up"
        if direction_context == "inbound":
            if delegation is not None or custody_requester_matches:
                return "up"
            return "sideways"
        # Outbound from worker to non-lead or unknown-role target:
        if target_role == "worker":
            return "sideways"
        if record is not None:
            if record.requester_target == "agent" and record.requester_id == target_agent_id:
                return "up"
            return "sideways"
        if custody_requester_matches:
            return "up"
        # Fail closed when neither roster role, thread record, nor verified admission/custody
        # requester confirms a lead/requester target (F5, C37).
        return "unknown_target"

    if kind == "task.answer":
        if direction_context == "outbound":
            if delegation is not None and (
                delegation.holder_agent_id == target_agent_id
                or delegation.target_id == target_agent_id
            ):
                return DOWN
            if (
                question_row is not None
                and question_row.direction == "inbound"
                and question_row.peer_id == target_agent_id
            ):
                if sender_role == "worker" and target_role == "worker" and topology in PEER_TOPOLOGIES:
                    return "sideways"
                if sender_role == "lead" and target_role == "lead" and topology == "all_peers":
                    return "sideways"
                return DOWN
            if (
                record is not None
                and record.requester_target == "agent"
                and record.requester_id == target_agent_id
            ):
                return "up"
            if sender_role == "lead":
                return "sideways" if (target_role == "lead" and topology == "all_peers") else DOWN
            return "sideways"
        # Inbound:
        if (
            record is not None
            and record.requester_target == "agent"
            and record.requester_id == sender_agent_id
        ):
            return DOWN
        if (
            question_row is not None
            and question_row.direction == "outbound"
            and question_row.peer_target == "agent"
            and question_row.peer_id == sender_agent_id
        ):
            if sender_role == "lead":
                return "sideways" if (target_role == "lead" and topology == "all_peers") else DOWN
            if topology in PEER_TOPOLOGIES:
                return "sideways"
            return "up"
        if sender_role == "lead":
            return "sideways" if (target_role == "lead" and topology == "all_peers") else DOWN
        return "sideways"

    if _is_downward_control_kind(kind):
        if sender_role == "lead":
            return DOWN
        if direction_context == "outbound":
            return DOWN if delegation is not None else "sideways"
        if (
            (
                record is not None
                and record.requester_target == "agent"
                and record.requester_id == sender_agent_id
            )
            or custody_requester_matches
        ):
            return DOWN
        return "sideways"

    return "sideways"


def resolve_open_peer_root_thread_record(
    thread_store: Optional[ThreadRecordStore],
    *,
    kind: str,
    peer_edge: Optional[Mapping[str, Any]],
) -> Optional[TaskThreadRecordRow]:
    """Return this agent's open/active thread record matching ``peer_edge.root_task_id`` for sideways peer traffic."""

    if thread_store is None or kind not in {"task.question", "task.answer"} or not isinstance(peer_edge, Mapping):
        return None
    claimed_root = str(peer_edge.get("root_task_id") or "").strip()
    if not claimed_root:
        return None
    row = thread_store.find_by_root_task_id(claimed_root)
    if row is None:
        return None
    status = str(getattr(row, "status", "") or "").strip().lower()
    return row if status in {"open", "active"} else None


def classify_outbound_publish(
    *,
    kind: str,
    sender_role: str,
    audience: Mapping[str, Any],
    body: Mapping[str, Any],
    sender_agent_id: str = "",
    correlation: Optional[Mapping[str, Any]] = None,
    thread_store: Optional[ThreadRecordStore] = None,
    routing_context: Optional[ThreadRoutingContext] = None,
    team_view_reader: Any = None,
    resolved_team_lead_id: Optional[str] = None,
    task_info_lookup: Any = None,
    custody_requester_matches: bool = False,
    team_id: Optional[str] = None,
    authority: Optional[Mapping[str, Any]] = None,
    schedule_run: Any = None,
) -> RoutingDecision:
    """Classify the topology edge for one outbound Protocol 1 frame at the Layer 2 publish gate (C03, C20)."""

    if kind not in KINDS:
        raise KeyError(f"Unknown protocol 1 kind {kind!r} in registry KINDS.")
    spec = KINDS[kind]
    if spec.topology_edges == (NOT_CHECKED,):
        return RoutingDecision(
            kind=kind,
            routing_rule=spec.routing,
            edge=NOT_CHECKED,
            topology=DEFAULT_THREAD_TOPOLOGY,
            sender_role=sender_role,
        )

    target = str(audience.get("target") or "").strip()
    target_id = str(audience.get("id") or "").strip()
    target_team = str(audience.get("team") or "").strip()
    raw_task_id = _extract_task_id_from_body(body, correlation)
    task_id = resolve_local_execution_task_id(raw_task_id, task_info_lookup=task_info_lookup)
    question_id = _extract_question_id_from_body(body, correlation)

    ctx = routing_context
    if ctx is None:
        if thread_store is not None and (task_id or question_id):
            ctx = thread_store.get_routing_context(task_id=task_id, question_id=question_id)
        else:
            ctx = ThreadRoutingContext()
    record = ctx.record
    delegation = ctx.delegation
    question_row = ctx.question
    if (
        record is None
        and thread_store is not None
        and kind in {"task.question", "task.answer"}
        and isinstance(body.get("peer_edge"), Mapping)
    ):
        record = resolve_open_peer_root_thread_record(
            thread_store,
            kind=kind,
            peer_edge=body.get("peer_edge"),
        )
    task_info = task_info_lookup(task_id) if (callable(task_info_lookup) and task_id) else None
    if task_info is None and raw_task_id and raw_task_id != task_id and callable(task_info_lookup):
        task_info = task_info_lookup(raw_task_id)

    topology = (
        record.topology
        if record is not None
        else (ctx.parent_topology or DEFAULT_THREAD_TOPOLOGY)
    )
    if record is None and ctx.parent_topology is None and kind == "task.request":
        raw_work = body.get("work")
        if isinstance(raw_work, Mapping):
            body_topo = str(raw_work.get("topology") or "").strip()
            if body_topo in TOPOLOGIES:
                topology = body_topo

    given_by_person = _is_direct_person_given_record(
        record,
        kind=kind,
        task_info=task_info,
        authority=authority,
        schedule_run=schedule_run,
        task_id=task_id,
    )

    # Outside-team or outside-installation edge adapter destination -> 'out'.
    if target == "team_services":
        edge = NOT_CHECKED
    elif team_id and target_team and target_team != team_id:
        edge = "out"
    elif target == "edge":
        edge = PERSON if PERSON in spec.topology_edges else "out"
    elif target == "pool":
        edge = DOWN
    elif target == "agent":
        target_role: Optional[str] = None
        if team_view_reader is not None and target_id:
            target_roster = _read_roster_entry(team_view_reader, target_id)
            raw_role = str(getattr(target_roster, "role", "") or "").strip().lower() if target_roster is not None else ""
            if raw_role in {"lead", "worker"}:
                target_role = raw_role
        if target_role is None and resolved_team_lead_id and target_id == resolved_team_lead_id:
            target_role = "lead"
        person_standin = False
        if sender_role == "lead" and target_role is None and kind == "task.question" and task_info is not None:
            from runtime_settings.message_routing import person_chat_route

            header_obj = getattr(task_info, "header", None)
            meta_obj = getattr(task_info, "meta", None)
            if header_obj is not None:
                configured_person_route = person_chat_route(
                    header_obj,
                    instance_config_path=None,
                    team_id=team_id,
                    requester_type=getattr(meta_obj, "requester_type", None),
                )
                if configured_person_route and configured_person_route == target_id:
                    person_standin = True
        if person_standin:
            edge = PERSON
        else:
            edge = _classify_agent_to_agent_edge(
                kind=kind,
                direction_context="outbound",
                sender_role=sender_role,
                sender_agent_id=sender_agent_id,
                target_agent_id=target_id,
                target_role=target_role,
                record=record,
                delegation=delegation,
                question_row=question_row,
                custody_requester_matches=custody_requester_matches,
                task_info=task_info,
                topology=topology,
            )
    else:
        edge = "sideways"

    validation_error: Optional[str] = None
    active_topo_for_validation = topology if topology in TOPOLOGIES else DEFAULT_THREAD_TOPOLOGY
    if (
        edge == "sideways"
        and kind in {"task.question", "task.answer"}
        and active_topo_for_validation in PEER_TOPOLOGIES
    ):
        validation_error = validate_peer_exchange(
            kind=kind,
            body=body,
            active_topology=active_topo_for_validation,
            sender_agent_id=sender_agent_id,
            target_agent_id=target_id,
            expected_root_task_id=record.root_task_id if record is not None else None,
            verified_sender_agent_type=(
                _read_roster_agent_type(team_view_reader, sender_agent_id)
                if team_view_reader is not None and sender_agent_id
                else None
            ),
            verified_target_agent_type=(
                _read_roster_agent_type(team_view_reader, target_id)
                if team_view_reader is not None and target_id
                else None
            ),
        )
    elif (
        edge == DOWN
        and kind == "task.request"
        and sender_role == "worker"
        and active_topo_for_validation == "nested"
    ):
        raw_work = body.get("work")
        if not isinstance(raw_work, Mapping):
            validation_error = "Nested worker task.request requires work object."
        else:
            target_agent_type = (
                _read_roster_agent_type(team_view_reader, target_id)
                if target == "agent" and team_view_reader is not None and target_id
                else (target_id if target == "pool" else None)
            )
            validation_error = validate_nested_delegation(
                raw_work,
                task_id=str(body.get("task_id") or "").strip(),
                issuer_agent=sender_agent_id,
                issuer_role=sender_role,
                target_kind=target,
                target_id=target_id,
                target_agent_type=target_agent_type,
            )

    return RoutingDecision(
        kind=kind,
        routing_rule=spec.routing,
        edge=edge,
        topology=topology,
        sender_role=sender_role,
        given_by_person=given_by_person,
        target=ResolvedTarget(target=target, target_id=target_id),
        validation_error=validation_error,
    )


def enforce_outbound_topology(
    decision: RoutingDecision,
    *,
    sender_id: Optional[str] = None,
    task_id: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> None:
    """Layer 2 send-side guard: refuse disallowed edges before touching the durable outbox (C03)."""

    if decision.edge == NOT_CHECKED or KINDS[decision.kind].topology_edges == (NOT_CHECKED,):
        return
    if decision.sender_role in _SERVICE_SENDER_ROLES:
        return
    active_topology = effective_step2_topology(decision.topology, logger=logger, task_id=task_id)
    allowed = _topology_edge_permitted(
        decision.kind,
        active_topology,
        decision.sender_role,
        decision.edge,
        given_by_person=decision.given_by_person,
    )
    if not allowed or decision.validation_error is not None:
        target_desc = (
            f"{decision.target.target}:{decision.target.target_id}"
            if decision.target is not None
            else "-"
        )
        (logger or _LOGGER).warning(
            "Outbound protocol 1 frame refused by Layer 2 topology guard. "
            "event=protocol1_outbound_topology_refused kind=%s topology=%s sender_role=%s "
            "sender_id=%s edge=%s given_by_person=%s task_id=%s target=%s reason=%s",
            decision.kind,
            active_topology,
            decision.sender_role,
            sender_id or "-",
            decision.edge,
            decision.given_by_person,
            task_id or "-",
            target_desc,
            decision.validation_error or "edge_not_allowed",
        )
        msg = (
            decision.validation_error
            if decision.validation_error is not None
            else (
                f"Topology {active_topology!r} does not allow {decision.sender_role!r} to send "
                f"{decision.kind!r} on edge {decision.edge!r} (target={target_desc})."
            )
        )
        raise TopologyEdgeNotAllowedError(
            msg,
            kind=decision.kind,
            topology=active_topology,
            sender_role=decision.sender_role,
            edge=decision.edge,
            task_id=task_id,
            sender_id=sender_id,
            target=target_desc,
        )


async def _resolve_verified_sender_role_with_refresh(
    verified: VerifiedFrame,
    *,
    team_view_reader: Any = None,
    logger: Optional[logging.Logger] = None,
) -> str:
    """Resolve verified agent role from signed session + TeamViewReader with cold-cache refresh (C02)."""

    role = verified_sender_role_from_frame(verified)
    if role in _SERVICE_SENDER_ROLES:
        return role
    sender_agent = getattr(verified.frame.issuer, "agent", None)
    sender_agent_id = str(sender_agent).strip() if isinstance(sender_agent, str) and sender_agent.strip() else ""
    roster_role: Optional[str] = None
    if sender_agent_id and team_view_reader is not None:
        entry = _read_roster_entry(team_view_reader, sender_agent_id)
        if entry is None:
            entry = await _refresh_roster_entry(team_view_reader, sender_agent_id, logger=logger)
        if entry is not None:
            raw_role = str(getattr(entry, "role", "") or "").strip()
            if raw_role in {"lead", "worker"}:
                roster_role = raw_role
    if role in {"lead", "worker"}:
        if roster_role is not None and roster_role != role:
            (logger or _LOGGER).warning(
                "Signed session role disagreed with verified team-view roster; using roster role. "
                "event=protocol1_sender_role_mismatch sender_agent_id=%s session_role=%s roster_role=%s",
                sender_agent_id,
                role,
                roster_role,
            )
            return roster_role
        return role
    if roster_role is not None:
        return roster_role
    return "unknown"


def _read_roster_entry(team_view_reader: Any, agent_id: str) -> Any:
    getter = getattr(team_view_reader, "roster_agent", None)
    if callable(getter):
        return getter(agent_id)
    snapshot_fn = getattr(team_view_reader, "snapshot", None)
    if callable(snapshot_fn):
        snap = snapshot_fn()
        roster = getattr(snap, "roster", None)
        if isinstance(roster, Mapping):
            return roster.get(agent_id)
    return None


def _read_roster_agent_type(team_view_reader: Any, agent_id: str) -> Optional[str]:
    entry = _read_roster_entry(team_view_reader, agent_id)
    if entry is None:
        return None
    raw = getattr(entry, "agent_type", None)
    if raw is None and isinstance(entry, Mapping):
        raw = entry.get("agent_type")
    cleaned = str(raw or "").strip()
    return cleaned or None


async def _refresh_roster_entry(
    team_view_reader: Any, agent_id: str, *, logger: Optional[logging.Logger] = None
) -> Any:
    lookup = getattr(team_view_reader, "lookup_roster_agent", None)
    if callable(lookup):
        try:
            result = lookup(agent_id, refresh=True)
            return await result if inspect.isawaitable(result) else result
        except Exception as exc:
            (logger or _LOGGER).warning(
                "Team view direct roster refresh failed; deferring topology check. "
                "event=protocol1_roster_refresh_failed agent_id=%s error=%s",
                agent_id,
                exc,
            )
            return None
    refresh = getattr(team_view_reader, "refresh", None)
    if callable(refresh):
        try:
            res = refresh()
            if inspect.isawaitable(res):
                await res
            return _read_roster_entry(team_view_reader, agent_id)
        except Exception as exc:
            (logger or _LOGGER).warning(
                "Team view refresh failed; deferring topology check. "
                "event=protocol1_team_view_refresh_failed agent_id=%s error=%s",
                agent_id,
                exc,
            )
            return None
    return None


async def enforce_inbound_topology_on_agent(
    *,
    verified: VerifiedFrame,
    kind: str,
    receiver_agent_id: str,
    receiver_role: str,
    thread_store: Optional[ThreadRecordStore] = None,
    team_view_reader: Any = None,
    team_custody_repo: Any = None,
    team_id: Optional[str] = None,
    task_id: Optional[str] = None,
    question_id: Optional[str] = None,
    allowed_topologies: Sequence[str] = (DEFAULT_THREAD_TOPOLOGY,),
    logger: Optional[logging.Logger] = None,
) -> Optional[RoutingDecision]:
    """Layer 3 receive-side topology guard on an agent's inbox/pool/control queue (11A.2, C02).

    Raises:
        DeferDelivery: when verified sender role cannot be determined yet (cold cache / missing session).
        DeliveryRefused('edge_not_allowed'): when verified facts show the edge is disallowed.
    """

    if kind not in KINDS or KINDS[kind].topology_edges == (NOT_CHECKED,):
        return None
    sender_role = await _resolve_verified_sender_role_with_refresh(
        verified,
        team_view_reader=team_view_reader,
        logger=logger,
    )
    if sender_role in _SERVICE_SENDER_ROLES:
        return None
    sender_agent = getattr(verified.frame.issuer, "agent", None)
    sender_agent_id = str(sender_agent).strip() if isinstance(sender_agent, str) and sender_agent.strip() else ""
    if sender_role == "unknown":
        (logger or _LOGGER).warning(
            "Deferring inbound protocol 1 frame because verified sender role is unavailable (C02/C14). "
            "event=protocol1_inbound_topology_deferred receiver_agent_id=%s sender_agent_id=%s "
            "kind=%s task_id=%s message_id=%s",
            receiver_agent_id,
            sender_agent_id or "-",
            kind,
            task_id or "-",
            verified.frame.message_id,
        )
        raise DeferDelivery(
            delay_seconds=0.5,
            reason=f"topology_sender_role_unavailable:{kind}:{sender_agent_id or 'unknown'}",
        )

    typed_body = verified.body
    raw_tid = wire_optional(getattr(typed_body, "task_id", MISSING)) if typed_body is not None else None
    raw_qid = wire_optional(getattr(typed_body, "question_id", MISSING)) if typed_body is not None else None
    resolved_task_id = task_id or (str(raw_tid).strip() if isinstance(raw_tid, str) and raw_tid.strip() else None)
    resolved_question_id = question_id or (str(raw_qid).strip() if isinstance(raw_qid, str) and raw_qid.strip() else None)

    ctx = await load_routing_context_async(
        thread_store,
        task_id=resolved_task_id,
        question_id=resolved_question_id,
    )
    record = ctx.record
    delegation = ctx.delegation
    question_row = ctx.question

    # For inbound peer task.question/task.answer, look up the receiver's own open thread record
    # sharing peer_edge.root_task_id so the verified, lead-chosen topology governs admission
    # without trusting an unverified sender claim or reopening closed requests.
    peer_root_record: Optional[TaskThreadRecordRow] = None
    raw_peer_edge = wire_optional(getattr(typed_body, "peer_edge", MISSING)) if typed_body is not None else None
    if (
        record is None
        and kind in {"task.question", "task.answer"}
        and raw_peer_edge is not None
        and thread_store is not None
    ):
        peer_root_record = await asyncio.to_thread(
            resolve_open_peer_root_thread_record,
            thread_store,
            kind=kind,
            peer_edge=wire_dump(raw_peer_edge),
        )

    effective_record = record or peer_root_record
    topology = (
        effective_record.topology
        if effective_record is not None
        else (ctx.parent_topology or DEFAULT_THREAD_TOPOLOGY)
    )
    allowed_set = frozenset(str(t).strip() for t in allowed_topologies if str(t).strip()) or frozenset(
        {DEFAULT_THREAD_TOPOLOGY}
    )
    if (
        effective_record is None
        and kind == "task.request"
        and sender_role == "worker"
        and "nested" in allowed_set
        and isinstance(typed_body, TaskRequestBody)
    ):
        req_topology = wire_optional(typed_body.work.topology)
        if isinstance(req_topology, str) and req_topology.strip() == "nested":
            topology = "nested"

    norm_receiver_role = (
        "lead" if str(receiver_role or "").strip().lower() in {"lead", "team_lead"} else "worker"
    )
    custody_requester_matches = False
    custody_row: Any = None
    if team_custody_repo is not None and team_id and resolved_task_id:
        need_upward_custody = (
            (_is_upward_requester_kind(kind) or kind == "task.question")
            and norm_receiver_role != "lead"
            and delegation is None
        )
        need_downward_custody = (
            _is_downward_control_kind(kind)
            and sender_role != "lead"
            and not (
                record is not None
                and record.requester_target == "agent"
                and record.requester_id == sender_agent_id
            )
        )
        if need_upward_custody or need_downward_custody:
            custody_row = await asyncio.to_thread(team_custody_repo.get, team_id, resolved_task_id)
            expected_req = receiver_agent_id if need_upward_custody else sender_agent_id
            if (
                custody_row is not None
                and custody_row.requester_target == "agent"
                and custody_row.requester_id == expected_req
            ):
                custody_requester_matches = True

    edge = _classify_agent_to_agent_edge(
        kind=kind,
        direction_context="inbound",
        sender_role=sender_role,
        sender_agent_id=sender_agent_id,
        target_agent_id=receiver_agent_id,
        target_role=norm_receiver_role,
        record=record,
        delegation=delegation,
        question_row=question_row,
        custody_requester_matches=custody_requester_matches,
        topology=topology,
    )

    active_topology = effective_step2_topology(topology, logger=logger, task_id=resolved_task_id)
    validation_error: Optional[str] = None
    if (
        edge == "sideways"
        and kind in {"task.question", "task.answer"}
        and active_topology in PEER_TOPOLOGIES
    ):
        if effective_record is None:
            validation_error = (
                "Receiver holds no thread record for peer_edge.root_task_id; refusing sideways peer frame."
            )
        else:
            peer_body: dict[str, Any] = {}
            if raw_peer_edge is not None:
                peer_body["peer_edge"] = wire_dump(raw_peer_edge)
            raw_can_answer = wire_optional(getattr(typed_body, "can_answer", MISSING)) if typed_body is not None else None
            if raw_can_answer is not None:
                peer_body["can_answer"] = raw_can_answer
            raw_purpose = wire_optional(getattr(typed_body, "purpose", MISSING)) if typed_body is not None else None
            if raw_purpose is not None:
                peer_body["purpose"] = wire_dump(raw_purpose)
            validation_error = validate_peer_exchange(
                kind=kind,
                body=peer_body,
                active_topology=active_topology,
                sender_agent_id=sender_agent_id,
                target_agent_id=receiver_agent_id,
                expected_root_task_id=effective_record.root_task_id,
                verified_sender_agent_type=(
                    _read_roster_agent_type(team_view_reader, sender_agent_id)
                    if team_view_reader is not None and sender_agent_id
                    else None
                ),
                verified_target_agent_type=(
                    _read_roster_agent_type(team_view_reader, receiver_agent_id)
                    if team_view_reader is not None and receiver_agent_id
                    else None
                ),
            )
            if (
                validation_error is None
                and kind == "task.question"
                and team_custody_repo is not None
                and team_id
            ):
                if not resolved_task_id:
                    validation_error = "Sideways peer task.question is missing asking task_id."
                else:
                    if custody_row is None:
                        custody_row = await asyncio.to_thread(
                            team_custody_repo.get, team_id, resolved_task_id
                        )
                    c_state = str(getattr(custody_row, "state", "") or "").strip().lower()
                    c_holder = str(getattr(custody_row, "holder_agent_id", "") or "").strip()
                    c_root = str(getattr(custody_row, "root_task_id", "") or "").strip()
                    if (
                        custody_row is None
                        or c_state != "claimed"
                        or c_holder != sender_agent_id
                        or c_root != effective_record.root_task_id
                    ):
                        validation_error = (
                            "Sender is not the current claimed custody holder for task_id under "
                            "peer_edge.root_task_id; refusing sideways peer task.question."
                        )
    elif (
        edge == DOWN
        and kind == "task.request"
        and sender_role == "worker"
        and active_topology == "nested"
    ):
        if "nested" not in allowed_set:
            validation_error = "Team configuration does not allow nested worker delegation."
        elif not isinstance(typed_body, TaskRequestBody):
            validation_error = "Nested worker task.request requires work object."
        else:
            audience_obj = getattr(verified.frame, "audience", None)
            aud_target = str(getattr(audience_obj, "target", "") or "agent").strip()
            aud_id = str(getattr(audience_obj, "id", "") or receiver_agent_id).strip()
            target_agent_type = (
                _read_roster_agent_type(team_view_reader, receiver_agent_id)
                if team_view_reader is not None and receiver_agent_id
                else (aud_id if aud_target == "pool" else None)
            )
            validation_error = validate_nested_delegation(
                wire_dump(typed_body.work),
                task_id=str(resolved_task_id or "").strip(),
                issuer_agent=sender_agent_id,
                issuer_role=sender_role,
                target_kind="agent",
                target_id=receiver_agent_id,
                target_agent_type=target_agent_type,
            )

    if (
        not _topology_edge_permitted(kind, active_topology, sender_role, edge, given_by_person=False)
        or validation_error is not None
    ):
        (logger or _LOGGER).warning(
            "Agent refused inbound protocol 1 frame because topology does not allow this edge (Layer 3). "
            "event=protocol1_inbound_topology_refused receiver_agent_id=%s receiver_role=%s "
            "sender_agent_id=%s sender_role=%s kind=%s edge=%s topology=%s task_id=%s message_id=%s reason=%s",
            receiver_agent_id,
            norm_receiver_role,
            sender_agent_id or "-",
            sender_role,
            kind,
            edge,
            active_topology,
            resolved_task_id or "-",
            verified.frame.message_id,
            validation_error or "edge_not_allowed",
        )
        raise DeliveryRefused("edge_not_allowed", task_id=resolved_task_id)

    return RoutingDecision(
        kind=kind,
        routing_rule=KINDS[kind].routing,
        edge=edge,
        topology=active_topology,
        sender_role=sender_role,
    )


async def enforce_inbound_topology_on_gateway(
    *,
    verified: VerifiedFrame,
    kind: str,
    task_id: Optional[str] = None,
    team_view_tasks: Any = None,
    is_gateway_request: Optional[Callable[[str], bool]] = None,
    is_registered_scheduled_target: Optional[Callable[[Optional[str], Optional[str]], bool]] = None,
    logger: Optional[logging.Logger] = None,
) -> Optional[RoutingDecision]:
    """Layer 3 receive-side topology guard at the gateway edge queue (11A.2, C02, C04).

    - Lead frames on edge ``person`` are validated against ``KINDS[kind].topology_edges``.
    - Worker frames on edge ``person`` are allowed ONLY for direct person-given work output
      (``task.result``, ``person.notify``) where verified team-view task metadata confirms a
      root task held directly by the sender (with direct KV refresh on cache miss, and
      ``DeferDelivery`` if a scheduled run's task entry has not arrived yet).
    - Disallowed worker -> person frames (e.g. delegated worker ``task.result``, ``person.notify``,
      ``task.question``, ``credential.form.request``, ``tool.setup.request``) are refused with
      ``DeliveryRefused('edge_not_allowed')``.
    """

    if kind not in KINDS or KINDS[kind].topology_edges == (NOT_CHECKED,):
        return None
    sender_role = await _resolve_verified_sender_role_with_refresh(
        verified,
        team_view_reader=team_view_tasks,
        logger=logger,
    )
    if sender_role in _SERVICE_SENDER_ROLES:
        return None
    sender_agent = getattr(verified.frame.issuer, "agent", None)
    sender_agent_id = str(sender_agent).strip() if isinstance(sender_agent, str) and sender_agent.strip() else ""
    if sender_role == "unknown":
        (logger or _LOGGER).warning(
            "Gateway deferred inbound protocol 1 frame because verified sender role is unavailable (C02/C14). "
            "event=gateway_inbound_topology_deferred sender_agent_id=%s kind=%s task_id=%s message_id=%s",
            sender_agent_id or "-",
            kind,
            task_id or "-",
            verified.frame.message_id,
        )
        raise DeferDelivery(
            delay_seconds=0.5,
            reason=f"gateway_topology_sender_role_unavailable:{kind}:{sender_agent_id or 'unknown'}",
        )

    typed_body = verified.body
    raw_tid = wire_optional(getattr(typed_body, "task_id", MISSING)) if typed_body is not None else None
    resolved_task_id = task_id or (str(raw_tid).strip() if isinstance(raw_tid, str) and raw_tid.strip() else None)

    given_by_person = False
    if sender_role == "worker" and kind in _DIRECT_PERSON_OUTPUT_KINDS:
        given_by_person = await _gateway_worker_given_by_person(
            verified=verified,
            body=typed_body,
            sender_agent_id=sender_agent_id,
            task_id=resolved_task_id,
            team_view_tasks=team_view_tasks,
            is_gateway_request=is_gateway_request,
            is_registered_scheduled_target=is_registered_scheduled_target,
            logger=logger,
        )

    active_topology = DEFAULT_THREAD_TOPOLOGY
    if not edge_allowed(kind, active_topology, sender_role, PERSON, given_by_person=given_by_person):
        (logger or _LOGGER).warning(
            "Gateway refused inbound protocol 1 frame because topology does not allow this edge (Layer 3). "
            "event=gateway_inbound_topology_refused sender_agent_id=%s sender_role=%s kind=%s "
            "edge=person given_by_person=%s topology=%s task_id=%s message_id=%s",
            sender_agent_id or "-",
            sender_role,
            kind,
            given_by_person,
            active_topology,
            resolved_task_id or "-",
            verified.frame.message_id,
        )
        raise DeliveryRefused("edge_not_allowed", task_id=resolved_task_id)

    return RoutingDecision(
        kind=kind,
        routing_rule=KINDS[kind].routing,
        edge=PERSON,
        topology=active_topology,
        sender_role=sender_role,
        given_by_person=given_by_person,
    )


async def _gateway_worker_given_by_person(
    *,
    verified: VerifiedFrame,
    body: Optional[WireModel],
    sender_agent_id: str,
    task_id: Optional[str],
    team_view_tasks: Any,
    is_gateway_request: Optional[Callable[[str], bool]] = None,
    is_registered_scheduled_target: Optional[Callable[[Optional[str], Optional[str]], bool]] = None,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Verify whether a worker's output to the gateway is direct person-given work (C02, C04)."""

    # Workers may never broadcast administrator notices, even during a scheduled run.
    recipient = wire_optional(getattr(body, "recipient", MISSING)) if body is not None else None
    if isinstance(recipient, RecipientAdministrators):
        return False

    authority = getattr(verified, "authority", None)
    token = getattr(authority, "token", None) if authority is not None else None
    raw_sched = getattr(token, "schedule_id", None) if token is not None else None
    has_schedule_id = isinstance(raw_sched, str) and bool(raw_sched.strip())
    bound_type, bound_id = _authority_bound_to(token)
    # F1: When body.task_id is omitted on person.notify, derive the lookup task id from a
    # root_task authority binding so delegated workers under a lead's scheduled run cannot
    # skip is_gateway_request or team_view_tasks holder/root verification.
    lookup_task_id = task_id or (bound_id if bound_type == "root_task" and bound_id else None)

    # A task registered as a gateway-originated interactive request is never a worker's direct scheduled run.
    if lookup_task_id and callable(is_gateway_request) and is_gateway_request(lookup_task_id):
        return False

    if isinstance(recipient, RecipientPerson):
        raw_dref = recipient.delivery_ref
    else:
        raw_dref = wire_optional(getattr(body, "delivery_ref", MISSING)) if body is not None else None
    delivery_ref = str(raw_dref or "").strip() or None
    raw_conv = wire_optional(getattr(body, "conversation_id", MISSING)) if body is not None else None
    conv_id = str(raw_conv).strip() if isinstance(raw_conv, str) and raw_conv.strip() else None
    targets_registered_schedule = bool(
        delivery_ref
        and callable(is_registered_scheduled_target)
        and is_registered_scheduled_target(delivery_ref, conv_id)
    )

    if team_view_tasks is not None and lookup_task_id:
        lookup = getattr(team_view_tasks, "lookup_task", None)
        tv_task = None
        if callable(lookup):
            res = lookup(lookup_task_id, refresh=True)
            tv_task = await res if inspect.isawaitable(res) else res
        if tv_task is not None:
            is_holder = str(getattr(tv_task, "holder", "") or "") == sender_agent_id
            requester = str(getattr(tv_task, "requester", "") or "").strip()
            requester_is_agent = _read_roster_entry(team_view_tasks, requester) is not None
            edge_id = str(getattr(getattr(verified.frame, "audience", None), "id", "") or "").strip()
            requester_is_edge_or_scheduler = bool(
                requester and (requester == edge_id or requester in {"scheduler", "gateway"})
            )
            # A real team_services custody task carries the authority token's request_id (distinct
            # from task_id) with number=1 and requester=<edge_id|scheduler|gateway>, whereas a
            # delegated subtask carries requester=<delegating_agent_id> and (when carrying an
            # authority token) bound_to.id == root_task_id != task_id.
            is_root = str(getattr(tv_task, "task_id", "")) == str(getattr(tv_task, "request_id", "")) or (
                int(getattr(tv_task, "number", 0) or 0) == 1 and requester_is_edge_or_scheduler
            )
            if bound_type and (bound_type != "root_task" or bound_id != lookup_task_id):
                is_root = False
            return bool(is_root and is_holder and not requester_is_agent)
        # If the frame already carries a verified authority token without a schedule_id, not bound
        # to a root_task, or bound to a different root task, it is definitely not a worker's direct
        # scheduled run — refuse immediately instead of deferring on cache miss (F1, C38).
        if verified.authority is not None and (
            not has_schedule_id or bound_type != "root_task" or bound_id != lookup_task_id
        ):
            return False
        if has_schedule_id or targets_registered_schedule:
            # C02: fast schedule run finished before UA1_TEAM_VIEW task entry caught up — defer cleanly!
            # (Note: task.result to edge carries no authority token on the wire, so a registered
            # scheduled delivery_ref is the cold-cache signal for task.result.)
            (logger or _LOGGER).info(
                "Gateway deferred worker output for scheduled run while team-view task entry is cold (C02). "
                "event=gateway_topology_task_view_cold sender_agent_id=%s task_id=%s schedule_id=%s "
                "registered_scheduled_target=%s",
                sender_agent_id,
                lookup_task_id,
                raw_sched or "-",
                targets_registered_schedule,
            )
            raise DeferDelivery(
                delay_seconds=0.5,
                reason=f"gateway_topology_task_view_cold:{lookup_task_id}",
            )
        return False

    # No team_view_tasks attached (or taskless frame): rely strictly on a signed root_task schedule
    # token matching task_id, or a registered gateway_scheduled_targets ref when team_view_tasks is
    # inactive. Refuse any taskless or non-root_task token without deferring (F1, C38).
    if has_schedule_id and task_id and bound_type == "root_task" and bound_id == task_id:
        return True
    if team_view_tasks is None and targets_registered_schedule:
        return True
    return False


def check_task_probe_topology(
    *,
    verified: VerifiedFrame,
    is_requester: bool,
    topology: str = DEFAULT_THREAD_TOPOLOGY,
    task_id: Optional[str] = None,
    logger: Optional[logging.Logger] = None,
) -> bool:
    """Layer 3 check for ``task.probe`` preserving ``REQUESTER_KINDS`` fixed rule 1 (11A.2)."""

    sender_role = verified_sender_role_from_frame(verified)
    if sender_role in _SERVICE_SENDER_ROLES:
        return True
    if sender_role == "unknown":
        return False
    active_topology = effective_step2_topology(topology, logger=logger, task_id=task_id)
    edge = DOWN if is_requester else "sideways"
    return edge_allowed("task.probe", active_topology, sender_role, edge, given_by_person=False)


__all__ = [
    "KINDS",
    "REQUESTER_KINDS",
    "RoutingDecision",
    "TOPOLOGIES",
    "TopologyEdgeNotAllowedError",
    "check_task_probe_topology",
    "classify_outbound_publish",
    "enforce_inbound_topology_on_agent",
    "enforce_inbound_topology_on_gateway",
    "enforce_outbound_topology",
    "load_routing_context_async",
    "load_topology_contact_texts",
    "render_topology_contact_paragraph",
    "resolve_open_peer_root_thread_record",
    "resolve_rule_target",
]
