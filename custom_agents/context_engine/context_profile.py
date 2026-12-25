"""Two-axis (interaction_class, domain_profile) context profile resolution and layer policy.

Separates runtime context assembly along two orthogonal axes:
- ``interaction_class``: derived deterministically from trusted agent, task, and
  message metadata (``human_lead``, ``lead_worker``, ``worker_peer``,
  ``system_automation``).
- ``domain_profile``: derived from explicit configuration/environment overrides,
  agent definitions, built-in specialist defaults, handoff packet hints, or
  objective linkage (``chat``, ``coding``, ``research``, ``objective``,
  ``operations``).

Design invariants:
- Structural precedence: after verified inbound peer-question turns
  (``worker_peer``), a non-lead worker executing a delegated ``Task`` ``REQUEST``
  with ``parent_task_id`` resolves to ``lead_worker`` regardless of inherited
  ``scheduled_job_id``, ``TIMER_REQUESTER``, ``system_work``/``schedule_run``
  origin, or target system agent type. Only top-level scheduled or maintenance
  runs resolve to ``system_automation``.
- TeamLead turns handling a worker's question or ``manager_escalation`` stay on
  the interaction class of the lead's parent task (``human_lead`` for a person's
  request, ``system_automation`` for a scheduled/system run) so the lead keeps
  the person's context and preferences, while the personal ``MemReviewAgent``
  gate independently rejects non-person turns.
- ``worker_peer`` applies solely to turns answering a peer's question; a
  resumed asking worker stays ``lead_worker`` so its cached Layers 1-2 stay
  byte-identical across the peer exchange.
- Personal ``usermem`` is always omitted for ``lead_worker``, ``worker_peer``,
  and internal/ownerless ``system_automation`` runs. Person-owned schedules
  (decided from ownership alone, independent of caching) preserve their
  dedicated schedule thread history and ``usermem`` while skipping personal
  ``MemReviewAgent``.
- Prompt caching is disabled (``disable_cache_for_run=True``) only when code
  that makes a single model call explicitly sets ``one_shot_flag=True``;
  multi-call scheduled runs and ``MemReviewAgent`` keep their 5-minute TTL.
- Only direct person-authored ``human_lead`` turns are eligible for personal
  ``MemReviewAgent`` review.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
import logging
from typing import Any, Mapping, Optional

from custom_messages.enums import MessageMetaType, RequesterType
from ua_kernel.context_profile_constants import (
    SYSTEM_AUTOMATION_DELIVERY_MODES as _SHARED_SYSTEM_DELIVERY_MODES,
    TEAM_LEAD_AGENT_TYPE as _SHARED_TEAM_LEAD_AGENT_TYPE,
    WORKER_CONVERSATION_PREFIX as _SHARED_WORKER_CONVERSATION_PREFIX,
)

_LOGGER = logging.getLogger(__name__)


class InteractionClass(StrEnum):
    """Topology axis describing who is talking to whom on a turn."""

    HUMAN_LEAD = "human_lead"
    LEAD_WORKER = "lead_worker"
    WORKER_PEER = "worker_peer"
    SYSTEM_AUTOMATION = "system_automation"


class DomainProfile(StrEnum):
    """Workload/domain axis governing compaction clarity watermarks and Layer-4 briefs."""

    CHAT = "chat"
    CODING = "coding"
    RESEARCH = "research"
    OBJECTIVE = "objective"
    OPERATIONS = "operations"


TEAM_LEAD_AGENT_TYPE: str = _SHARED_TEAM_LEAD_AGENT_TYPE
CODE_WRITING_AGENT_TYPE = "CodeWritingAgent"
WEB_RESEARCH_AGENT_TYPE = "WebResearchAgent"
MEM_REVIEW_AGENT_TYPE = "MemReviewAgent"
INTERNAL_IMPROVEMENT_AGENT_TYPE = "InternalImprovementAgent"
KNOWLEDGE_CURATOR_AGENT_TYPE = "KnowledgeCuratorAgent"

SYSTEM_MAINTENANCE_AGENT_TYPES: frozenset[str] = frozenset(
    {
        MEM_REVIEW_AGENT_TYPE,
        INTERNAL_IMPROVEMENT_AGENT_TYPE,
        KNOWLEDGE_CURATOR_AGENT_TYPE,
    }
)

DEFAULT_DOMAIN_BY_AGENT_TYPE: Mapping[str, str] = {
    CODE_WRITING_AGENT_TYPE: DomainProfile.CODING.value,
    WEB_RESEARCH_AGENT_TYPE: DomainProfile.RESEARCH.value,
    INTERNAL_IMPROVEMENT_AGENT_TYPE: DomainProfile.OPERATIONS.value,
    MEM_REVIEW_AGENT_TYPE: DomainProfile.OPERATIONS.value,
    KNOWLEDGE_CURATOR_AGENT_TYPE: DomainProfile.OPERATIONS.value,
}

VALID_INTERACTION_CLASSES: frozenset[str] = frozenset(item.value for item in InteractionClass)
VALID_DOMAIN_PROFILES: frozenset[str] = frozenset(item.value for item in DomainProfile)

WORKER_CONVERSATION_PREFIX: str = _SHARED_WORKER_CONVERSATION_PREFIX

_SYSTEM_REQUESTER_VALUES: frozenset[str] = frozenset(
    {
        RequesterType.TIMER_REQUESTER.value,
        "timer",
        "system",
        "scheduler",
    }
)
_AGENT_REQUESTER_VALUES: frozenset[str] = frozenset(
    {
        RequesterType.AGENT_REQUESTER.value,
        "agent",
    }
)
_SYSTEM_DELIVERY_MODES: frozenset[str] = frozenset(_SHARED_SYSTEM_DELIVERY_MODES)
_SYSTEM_ORIGINS: frozenset[str] = frozenset({"schedule_run", "system_work"})


@dataclass(frozen=True)
class ContextProfile:
    """Resolved two-axis context profile for a single turn."""

    interaction_class: InteractionClass
    domain_profile: DomainProfile
    person_owned_schedule: bool = False
    is_one_shot: bool = False


@dataclass(frozen=True)
class ContextProfilePolicy:
    """Deterministic layer, memory-review, and caching policy for a ContextProfile."""

    interaction_class: InteractionClass
    domain_profile: DomainProfile
    include_coremem: bool
    include_usermem: bool
    include_kb_catalog: bool
    include_conversation_history: bool
    include_working_brief: bool
    include_ambient_live_efforts: bool
    include_thread_references: bool
    include_handoff_packet: bool
    include_peer_ledger: bool
    include_system_run_deltas: bool
    include_coding_brief: bool
    include_research_brief: bool
    eligible_for_personal_memory_review: bool
    disable_cache_for_run: bool


def normalize_domain_profile(raw: Optional[str]) -> Optional[str]:
    """Normalize a raw domain/workload profile string, or return None if invalid/absent."""

    cleaned = str(raw or "").strip().lower()
    return cleaned if cleaned in VALID_DOMAIN_PROFILES else None


def make_worker_conversation_id(task_id: str) -> str:
    """Return a deterministic, isolated worker thread conversation ID for one delegated task."""

    clean_task_id = str(task_id or "").strip()
    if not clean_task_id:
        raise ValueError("make_worker_conversation_id requires a non-empty task_id.")
    digest = hashlib.sha256(clean_task_id.encode("utf-8")).hexdigest()[:24]
    return f"{WORKER_CONVERSATION_PREFIX}{digest}"


def is_worker_conversation_id(conversation_id: Optional[str]) -> bool:
    """Return True when ``conversation_id`` names an isolated worker thread."""

    return str(conversation_id or "").strip().startswith(WORKER_CONVERSATION_PREFIX)


def _normalize_requester_value(requester_type: Any) -> str:
    if requester_type is None:
        return ""
    raw = getattr(requester_type, "value", requester_type)
    return str(raw or "").strip().lower()


def _effective_is_team_lead(
    *,
    is_team_lead: Optional[bool],
    named_agent_type: Optional[str],
) -> bool:
    if is_team_lead is not None:
        return bool(is_team_lead)
    return str(named_agent_type or "").strip() == TEAM_LEAD_AGENT_TYPE


def is_peer_question_message(
    *,
    incoming_content: Any = None,
    incoming_meta: Any = None,
    peer_edge: Optional[Mapping[str, Any]] = None,
    is_peer_question_turn: bool = False,
) -> bool:
    """Return True strictly when handling a peer's inbound question (not a peer answer resuming work)."""

    if is_peer_question_turn:
        return True
    effective_peer_edge = peer_edge
    if effective_peer_edge is None and incoming_meta is not None:
        effective_peer_edge = getattr(incoming_meta, "peer_edge", None)
    if not isinstance(effective_peer_edge, Mapping):
        return False
    msg_class = getattr(incoming_content, "message_class", None)
    if msg_class == "TaskQuery":
        return getattr(incoming_content, "query_type", None) == MessageMetaType.REQUEST
    return bool(effective_peer_edge.get("answering_peer_question"))


def is_one_shot_system_run(*, one_shot_flag: bool = False) -> bool:
    """Return True strictly when a caller performing a single model call explicitly marks one_shot_flag.

    Multi-call scheduled runs, person-owned one-time schedules, deferred person
    requests, and multi-tool maintenance agents (including ``MemReviewAgent``)
    return False so they keep their configured prompt-caching policy.
    """

    return bool(one_shot_flag)


def _is_task_request_with_parent(
    *,
    parent_task_id: Optional[str],
    incoming_content: Any,
) -> bool:
    """Return True strictly for a Task REQUEST carrying a non-empty parent_task_id."""

    if incoming_content is not None:
        msg_class = getattr(incoming_content, "message_class", None)
        if msg_class == "Task":
            if getattr(incoming_content, "task_type", None) != MessageMetaType.REQUEST:
                return False
            raw_parent = str(parent_task_id or getattr(incoming_content, "parent_task_id", None) or "").strip()
            return bool(raw_parent)
        # Non-Task messages (e.g. TaskQuery) carry parent_task_id for the queried task, not delegation.
        return False
    return bool(str(parent_task_id or "").strip())


def _is_system_turn_metadata(
    *,
    is_memory_review_task: bool,
    clean_access_role: str,
    clean_type: str,
    clean_origin: str,
    req_value: str,
    clean_mode: str,
    clean_sched: str,
    has_schedule_run: bool,
) -> bool:
    return bool(
        is_memory_review_task
        or clean_access_role == "system"
        or clean_type in SYSTEM_MAINTENANCE_AGENT_TYPES
        or clean_origin in _SYSTEM_ORIGINS
        or req_value in _SYSTEM_REQUESTER_VALUES
        or clean_mode in _SYSTEM_DELIVERY_MODES
        or bool(clean_sched)
        or has_schedule_run
    )


def resolve_interaction_class(
    *,
    is_team_lead: Optional[bool] = None,
    named_agent_type: Optional[str] = None,
    access_role: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    requester_type: Any = None,
    protocol1_origin: Optional[str] = None,
    delivery_mode: Optional[str] = None,
    scheduled_job_id: Optional[str] = None,
    has_schedule_run: bool = False,
    conversation_id: Optional[str] = None,
    has_manager_escalation: bool = False,
    has_worker_handoff_packet: bool = False,
    is_memory_review_task: bool = False,
    is_peer_question_turn: bool = False,
    parent_interaction_class: Optional[InteractionClass] = None,
    incoming_content: Any = None,
    incoming_meta: Any = None,
    peer_edge: Optional[Mapping[str, Any]] = None,
) -> InteractionClass:
    """Deterministically derive InteractionClass from trusted agent/task/message metadata."""

    if is_peer_question_message(
        incoming_content=incoming_content,
        incoming_meta=incoming_meta,
        peer_edge=peer_edge,
        is_peer_question_turn=is_peer_question_turn,
    ):
        return InteractionClass.WORKER_PEER

    if incoming_meta is not None:
        if requester_type is None:
            requester_type = getattr(incoming_meta, "requester_type", None)
        if conversation_id is None:
            conversation_id = getattr(incoming_meta, "conversation_id", None)
        if not has_manager_escalation:
            has_manager_escalation = getattr(incoming_meta, "manager_escalation", None) is not None
        gw = getattr(incoming_meta, "gateway_context", None)
        if gw is not None:
            if delivery_mode is None:
                delivery_mode = getattr(gw, "delivery_mode", None)
            if scheduled_job_id is None:
                scheduled_job_id = getattr(gw, "scheduled_job_id", None)
            if not has_schedule_run:
                has_schedule_run = getattr(gw, "schedule_run", None) is not None

    if not has_worker_handoff_packet and incoming_content is not None:
        has_worker_handoff_packet = getattr(incoming_content, "worker_handoff_packet", None) is not None

    clean_type = str(named_agent_type or "").strip()
    clean_access_role = str(access_role or "").strip().lower()
    clean_origin = str(protocol1_origin or "").strip().lower()
    clean_mode = str(delivery_mode or "").strip().lower()
    clean_sched = str(scheduled_job_id or "").strip()
    req_value = _normalize_requester_value(requester_type)
    effective_lead = _effective_is_team_lead(is_team_lead=is_team_lead, named_agent_type=clean_type)

    is_system_turn = _is_system_turn_metadata(
        is_memory_review_task=is_memory_review_task,
        clean_access_role=clean_access_role,
        clean_type=clean_type,
        clean_origin=clean_origin,
        req_value=req_value,
        clean_mode=clean_mode,
        clean_sched=clean_sched,
        has_schedule_run=has_schedule_run,
    )

    if effective_lead:
        if (
            clean_origin == "delegation"
            and _is_task_request_with_parent(
                parent_task_id=parent_task_id, incoming_content=incoming_content
            )
            and not has_manager_escalation
        ):
            return InteractionClass.LEAD_WORKER
        if is_system_turn or parent_interaction_class is InteractionClass.SYSTEM_AUTOMATION:
            return InteractionClass.SYSTEM_AUTOMATION
        # TeamLead handling a worker question or manager_escalation must derive its class from
        # the stored parent task. If the caller omitted parent_interaction_class, fail closed
        # to system_automation (no personal layers) and log a warning instead of assuming human_lead.
        is_agent_originated = bool(
            has_manager_escalation
            or req_value in _AGENT_REQUESTER_VALUES
            or (
                incoming_content is not None
                and getattr(incoming_content, "message_class", None) == "TaskQuery"
                and getattr(incoming_content, "query_type", None) == MessageMetaType.REQUEST
            )
        )
        if is_agent_originated:
            if parent_interaction_class is not None:
                return parent_interaction_class
            tid = (
                getattr(incoming_content, "task_id", None)
                or getattr(incoming_content, "parent_task_id", None)
                or parent_task_id
                or "-"
            )
            _LOGGER.warning(
                "Lead turn from an agent requester or manager_escalation omitted parent_interaction_class; "
                "failing closed to system_automation without personal layers. "
                "event=lead_agent_turn_missing_parent_class task_id=%s",
                tid,
            )
            return InteractionClass.SYSTEM_AUTOMATION
        return InteractionClass.HUMAN_LEAD

    # Non-lead worker structural rule: a delegated Task REQUEST with parent_task_id (excluding
    # manager_escalation) is lead_worker even if delegated from a scheduled or ownerless run
    # or targeting a system agent type.
    if (
        _is_task_request_with_parent(parent_task_id=parent_task_id, incoming_content=incoming_content)
        and not has_manager_escalation
    ):
        return InteractionClass.LEAD_WORKER
    if (
        has_worker_handoff_packet
        or is_worker_conversation_id(conversation_id)
        or clean_origin == "delegation"
        or req_value in _AGENT_REQUESTER_VALUES
    ):
        return InteractionClass.LEAD_WORKER

    if is_system_turn:
        return InteractionClass.SYSTEM_AUTOMATION

    return InteractionClass.LEAD_WORKER


def resolve_domain_profile(
    configured_profile: Optional[str],
    *,
    named_agent_type: Optional[str] = None,
    is_team_lead: bool = False,
    explicit_override: bool = False,
    agent_definition_workload_profile: Optional[str] = None,
    handoff_domain_profile: Optional[str] = None,
    objective_id: Optional[str] = None,
    objective_work_session_id: Optional[str] = None,
) -> DomainProfile:
    """Resolve the effective DomainProfile with strict explicit-override precedence."""

    normalized_configured = normalize_domain_profile(configured_profile) or DomainProfile.CHAT.value
    if explicit_override:
        return DomainProfile(normalized_configured)
    if normalized_configured != DomainProfile.CHAT.value:
        return DomainProfile(normalized_configured)

    effective_lead = _effective_is_team_lead(
        is_team_lead=is_team_lead,
        named_agent_type=named_agent_type,
    )
    if not effective_lead:
        declared = normalize_domain_profile(agent_definition_workload_profile)
        if declared is not None:
            return DomainProfile(declared)
        clean_type = str(named_agent_type or "").strip()
        builtin_default = DEFAULT_DOMAIN_BY_AGENT_TYPE.get(clean_type)
        if builtin_default is not None:
            return DomainProfile(builtin_default)
        handoff_norm = normalize_domain_profile(handoff_domain_profile)
        if handoff_norm is not None:
            return DomainProfile(handoff_norm)

    if str(objective_id or "").strip() or str(objective_work_session_id or "").strip():
        return DomainProfile.OBJECTIVE

    return DomainProfile.CHAT


def resolve_context_profile(
    *,
    configured_profile: Optional[str] = None,
    explicit_override: bool = False,
    agent_definition_workload_profile: Optional[str] = None,
    is_team_lead: Optional[bool] = None,
    named_agent_type: Optional[str] = None,
    access_role: Optional[str] = None,
    verified_person: Optional[str] = None,
    incoming_content: Any = None,
    incoming_meta: Any = None,
    protocol1_origin: Optional[str] = None,
    is_memory_review_task: bool = False,
    is_peer_question_turn: bool = False,
    parent_interaction_class: Optional[InteractionClass] = None,
    peer_edge: Optional[Mapping[str, Any]] = None,
    one_shot_flag: bool = False,
) -> ContextProfile:
    """Resolve the full two-axis ContextProfile for one turn."""

    interaction_class = resolve_interaction_class(
        is_team_lead=is_team_lead,
        named_agent_type=named_agent_type,
        access_role=access_role,
        protocol1_origin=protocol1_origin,
        is_memory_review_task=is_memory_review_task,
        is_peer_question_turn=is_peer_question_turn,
        parent_interaction_class=parent_interaction_class,
        incoming_content=incoming_content,
        incoming_meta=incoming_meta,
        peer_edge=peer_edge,
    )

    handoff_packet = getattr(incoming_content, "worker_handoff_packet", None) if incoming_content is not None else None
    handoff_domain = getattr(handoff_packet, "domain_profile", None) if handoff_packet is not None else None
    objective_id = getattr(incoming_meta, "objective_id", None) if incoming_meta is not None else None
    if not objective_id and handoff_packet is not None:
        objective_id = getattr(handoff_packet, "objective_id", None)
    objective_session_id = (
        getattr(incoming_meta, "objective_work_session_id", None) if incoming_meta is not None else None
    )

    domain_profile = resolve_domain_profile(
        configured_profile,
        named_agent_type=named_agent_type,
        is_team_lead=bool(is_team_lead),
        explicit_override=explicit_override,
        agent_definition_workload_profile=agent_definition_workload_profile,
        handoff_domain_profile=handoff_domain,
        objective_id=objective_id,
        objective_work_session_id=objective_session_id,
    )

    clean_type = str(named_agent_type or "").strip()
    clean_access_role = str(access_role or "").strip().lower()
    clean_origin = str(protocol1_origin or "").strip().lower()

    one_shot = (
        interaction_class is InteractionClass.SYSTEM_AUTOMATION
        and is_one_shot_system_run(one_shot_flag=one_shot_flag)
    )
    # Decide person-owned schedule context strictly from verified ownership (independent of
    # caching or recurrence): internal maintenance agents, ownerless runs, and fail-closed
    # lead agent-originated turns missing parent_interaction_class use strict system_automation
    # (run deltas, no usermem), while person-owned schedules keep their dedicated schedule
    # thread history and usermem while skipping MemReviewAgent.
    missing_lead_parent_class = bool(
        _effective_is_team_lead(is_team_lead=is_team_lead, named_agent_type=clean_type)
        and parent_interaction_class is None
        and (
            (incoming_meta is not None and getattr(incoming_meta, "manager_escalation", None) is not None)
            or _normalize_requester_value(
                getattr(incoming_meta, "requester_type", None) if incoming_meta is not None else None
            )
            in _AGENT_REQUESTER_VALUES
            or (
                incoming_content is not None
                and getattr(incoming_content, "message_class", None) == "TaskQuery"
                and getattr(incoming_content, "query_type", None) == MessageMetaType.REQUEST
            )
        )
    )
    is_internal_or_ownerless = (
        is_memory_review_task
        or clean_access_role == "system"
        or clean_type in SYSTEM_MAINTENANCE_AGENT_TYPES
        or clean_origin == "system_work"
        or missing_lead_parent_class
        or not str(verified_person or "").strip()
    )
    person_owned_schedule = bool(
        interaction_class is InteractionClass.SYSTEM_AUTOMATION and not is_internal_or_ownerless
    )

    return ContextProfile(
        interaction_class=interaction_class,
        domain_profile=domain_profile,
        person_owned_schedule=person_owned_schedule,
        is_one_shot=one_shot,
    )


def policy_for_context_profile(profile: ContextProfile) -> ContextProfilePolicy:
    """Map a resolved ContextProfile to its deterministic layer, memory, and cache policy."""

    ic = profile.interaction_class
    dp = profile.domain_profile
    is_coding = dp is DomainProfile.CODING
    is_research = dp is DomainProfile.RESEARCH

    if ic is InteractionClass.HUMAN_LEAD:
        return ContextProfilePolicy(
            interaction_class=ic,
            domain_profile=dp,
            include_coremem=True,
            include_usermem=True,
            include_kb_catalog=True,
            include_conversation_history=True,
            include_working_brief=True,
            include_ambient_live_efforts=True,
            include_thread_references=True,
            include_handoff_packet=False,
            include_peer_ledger=False,
            include_system_run_deltas=False,
            include_coding_brief=is_coding,
            include_research_brief=is_research,
            eligible_for_personal_memory_review=True,
            disable_cache_for_run=False,
        )

    if ic is InteractionClass.LEAD_WORKER:
        return ContextProfilePolicy(
            interaction_class=ic,
            domain_profile=dp,
            include_coremem=True,
            include_usermem=False,
            include_kb_catalog=True,
            include_conversation_history=False,
            include_working_brief=False,
            include_ambient_live_efforts=False,
            include_thread_references=False,
            include_handoff_packet=True,
            include_peer_ledger=False,
            include_system_run_deltas=False,
            include_coding_brief=is_coding,
            include_research_brief=is_research,
            eligible_for_personal_memory_review=False,
            disable_cache_for_run=False,
        )

    if ic is InteractionClass.WORKER_PEER:
        return ContextProfilePolicy(
            interaction_class=ic,
            domain_profile=dp,
            include_coremem=False,
            include_usermem=False,
            include_kb_catalog=False,
            include_conversation_history=False,
            include_working_brief=False,
            include_ambient_live_efforts=False,
            include_thread_references=False,
            include_handoff_packet=False,
            include_peer_ledger=True,
            include_system_run_deltas=False,
            include_coding_brief=False,
            include_research_brief=False,
            eligible_for_personal_memory_review=False,
            disable_cache_for_run=False,
        )

    # SYSTEM_AUTOMATION
    if profile.person_owned_schedule:
        return ContextProfilePolicy(
            interaction_class=ic,
            domain_profile=dp,
            include_coremem=True,
            include_usermem=True,
            include_kb_catalog=True,
            include_conversation_history=True,
            include_working_brief=True,
            include_ambient_live_efforts=False,
            include_thread_references=False,
            include_handoff_packet=False,
            include_peer_ledger=False,
            include_system_run_deltas=False,
            include_coding_brief=is_coding,
            include_research_brief=is_research,
            eligible_for_personal_memory_review=False,
            disable_cache_for_run=profile.is_one_shot,
        )

    return ContextProfilePolicy(
        interaction_class=ic,
        domain_profile=dp,
        include_coremem=True,
        include_usermem=False,
        include_kb_catalog=True,
        include_conversation_history=False,
        include_working_brief=False,
        include_ambient_live_efforts=False,
        include_thread_references=False,
        include_handoff_packet=False,
        include_peer_ledger=False,
        include_system_run_deltas=True,
        include_coding_brief=is_coding,
        include_research_brief=is_research,
        eligible_for_personal_memory_review=False,
        disable_cache_for_run=profile.is_one_shot,
    )


def is_eligible_for_personal_memory_review(
    *,
    is_team_lead: Optional[bool] = None,
    named_agent_type: Optional[str] = None,
    access_role: Optional[str] = None,
    parent_task_id: Optional[str] = None,
    requester_type: Any = None,
    protocol1_origin: Optional[str] = None,
    delivery_mode: Optional[str] = None,
    scheduled_job_id: Optional[str] = None,
    has_schedule_run: bool = False,
    conversation_id: Optional[str] = None,
    has_manager_escalation: bool = False,
    has_worker_handoff_packet: bool = False,
    is_memory_review_task: bool = False,
    is_peer_question_turn: bool = False,
    incoming_content: Any = None,
    incoming_meta: Any = None,
    peer_edge: Optional[Mapping[str, Any]] = None,
) -> tuple[bool, str]:
    """Return ``(eligible, reason)`` for personal MemReviewAgent enqueueing.

    Only direct person-authored ``human_lead`` turns are eligible; worker
    questions, escalations, worker threads, ``lead_worker``, ``worker_peer``,
    and ``system_automation`` work all skip personal memory review.
    """

    eff_conv_id = conversation_id or (
        getattr(incoming_meta, "conversation_id", None) if incoming_meta is not None else None
    )
    if is_worker_conversation_id(eff_conv_id):
        return False, "worker_conversation_thread"

    eff_has_escalation = has_manager_escalation or (
        getattr(incoming_meta, "manager_escalation", None) is not None if incoming_meta is not None else False
    )
    if eff_has_escalation:
        return False, "manager_escalation_turn"

    eff_req_val = _normalize_requester_value(
        requester_type
        if requester_type is not None
        else (getattr(incoming_meta, "requester_type", None) if incoming_meta is not None else None)
    )
    if eff_req_val in _AGENT_REQUESTER_VALUES:
        return False, "agent_requester_turn"

    if incoming_content is not None and getattr(incoming_content, "message_class", None) == "TaskQuery":
        return False, "task_query_turn"
    if _is_task_request_with_parent(parent_task_id=parent_task_id, incoming_content=incoming_content):
        return False, "delegated_subtask_turn"

    ic = resolve_interaction_class(
        is_team_lead=is_team_lead,
        named_agent_type=named_agent_type,
        access_role=access_role,
        parent_task_id=parent_task_id,
        requester_type=requester_type,
        protocol1_origin=protocol1_origin,
        delivery_mode=delivery_mode,
        scheduled_job_id=scheduled_job_id,
        has_schedule_run=has_schedule_run,
        conversation_id=eff_conv_id,
        has_manager_escalation=eff_has_escalation,
        has_worker_handoff_packet=has_worker_handoff_packet,
        is_memory_review_task=is_memory_review_task,
        is_peer_question_turn=is_peer_question_turn,
        incoming_content=incoming_content,
        incoming_meta=incoming_meta,
        peer_edge=peer_edge,
    )
    if ic is InteractionClass.HUMAN_LEAD:
        return True, ic.value
    return False, f"non_human_lead:{ic.value}"


__all__ = [
    "CODE_WRITING_AGENT_TYPE",
    "ContextProfile",
    "ContextProfilePolicy",
    "DEFAULT_DOMAIN_BY_AGENT_TYPE",
    "DomainProfile",
    "INTERNAL_IMPROVEMENT_AGENT_TYPE",
    "InteractionClass",
    "KNOWLEDGE_CURATOR_AGENT_TYPE",
    "MEM_REVIEW_AGENT_TYPE",
    "SYSTEM_MAINTENANCE_AGENT_TYPES",
    "TEAM_LEAD_AGENT_TYPE",
    "VALID_DOMAIN_PROFILES",
    "VALID_INTERACTION_CLASSES",
    "WEB_RESEARCH_AGENT_TYPE",
    "WORKER_CONVERSATION_PREFIX",
    "is_eligible_for_personal_memory_review",
    "is_one_shot_system_run",
    "is_peer_question_message",
    "is_worker_conversation_id",
    "make_worker_conversation_id",
    "normalize_domain_profile",
    "policy_for_context_profile",
    "resolve_context_profile",
    "resolve_domain_profile",
    "resolve_interaction_class",
]
