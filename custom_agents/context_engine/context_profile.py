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
  (``worker_peer``), any delegated ``REQUEST`` carrying ``parent_task_id``
  (excluding worker-to-lead ``manager_escalation``) resolves to ``lead_worker``
  regardless of inherited ``scheduled_job_id``, ``TIMER_REQUESTER``, or
  ``system_work``/``schedule_run`` origin. Only top-level scheduled or
  maintenance runs resolve to ``system_automation``.
- ``worker_peer`` applies solely to turns answering a peer's question; a
  resumed asking worker stays ``lead_worker`` so its cached Layers 1-2 stay
  byte-identical across the peer exchange.
- Personal ``usermem`` is always omitted for ``lead_worker``, ``worker_peer``,
  and internal/ownerless ``system_automation`` runs. Person-owned recurring
  schedules preserve their dedicated schedule thread history and ``usermem``
  while skipping personal ``MemReviewAgent`` and keeping 5m prompt caching.
- Prompt caching is disabled (``disable_cache_for_run=True``) only for true
  single-call one-shot maintenance/summary/review runs, never for multi-call
  recurring schedules.
- Only ``human_lead`` turns are eligible for personal ``MemReviewAgent`` review.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib
from typing import Any, Mapping, Optional

from custom_messages.enums import MessageMetaType, RequesterType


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


TEAM_LEAD_AGENT_TYPE = "TeamArchitect"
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

WORKER_CONVERSATION_PREFIX = "worker_conv_"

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
_SYSTEM_DELIVERY_MODES: frozenset[str] = frozenset(
    {
        "cron",
        "heartbeat",
        "memory_review",
        "internal_improvement",
        "knowledge_curation",
        "proactive",
        "scheduled",
        "system",
    }
)
_ONE_SHOT_DELIVERY_MODES: frozenset[str] = frozenset({"memory_review", "deferred"})
_SYSTEM_ORIGINS: frozenset[str] = frozenset({"schedule_run", "system_work"})


@dataclass(frozen=True)
class ContextProfile:
    """Resolved two-axis context profile for a single turn."""

    interaction_class: InteractionClass
    domain_profile: DomainProfile
    person_owned_recurring_schedule: bool = False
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
    if is_team_lead is True:
        return True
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
    # Only a peer's inbound question (TaskQuery REQUEST) triggers worker_peer; a peer answer
    # (TaskQuery RESPONSE) resumes the asking worker's own lead_worker task without stripping context.
    msg_class = getattr(incoming_content, "message_class", None)
    if msg_class == "TaskQuery":
        return getattr(incoming_content, "query_type", None) == MessageMetaType.REQUEST
    return bool(effective_peer_edge.get("answering_peer_question"))


def is_one_shot_system_run(
    *,
    named_agent_type: Optional[str] = None,
    delivery_mode: Optional[str] = None,
    schedule_kind: Optional[str] = None,
    is_memory_review_task: bool = False,
    one_shot_flag: bool = False,
) -> bool:
    """Return True strictly for single-call one-shot maintenance/summary/review runs.

    Multi-call recurring schedules (``cron``) and multi-tool maintenance agents
    (``InternalImprovementAgent``, ``KnowledgeCuratorAgent``) return False so
    they preserve their 5-minute prompt cache TTL across inner tool turns.
    """

    if one_shot_flag or is_memory_review_task:
        return True
    clean_type = str(named_agent_type or "").strip()
    if clean_type == MEM_REVIEW_AGENT_TYPE:
        return True
    clean_mode = str(delivery_mode or "").strip().lower()
    if clean_mode in _ONE_SHOT_DELIVERY_MODES:
        return True
    clean_kind = str(schedule_kind or "").strip().lower()
    return clean_kind == "one_shot"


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

    clean_parent = str(parent_task_id or "").strip() or None
    if clean_parent is None and incoming_content is not None:
        raw_parent = getattr(incoming_content, "parent_task_id", None)
        if getattr(incoming_content, "message_class", None) == "Task":
            clean_parent = str(raw_parent or "").strip() or None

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

    # Structural rule: any delegated subtask (parent_task_id set, excluding worker->lead
    # escalations) is lead_worker even if delegated from a scheduled or ownerless lead run
    # or targeting a system agent type.
    if clean_parent is not None and not has_manager_escalation:
        return InteractionClass.LEAD_WORKER
    if (
        has_worker_handoff_packet
        or has_manager_escalation
        or is_worker_conversation_id(conversation_id)
        or clean_origin == "delegation"
        or req_value in _AGENT_REQUESTER_VALUES
    ):
        return InteractionClass.LEAD_WORKER

    # Top-level scheduled, maintenance, or ownerless automation runs.
    if (
        is_memory_review_task
        or clean_access_role == "system"
        or clean_type in SYSTEM_MAINTENANCE_AGENT_TYPES
        or clean_origin in _SYSTEM_ORIGINS
        or req_value in _SYSTEM_REQUESTER_VALUES
        or clean_mode in _SYSTEM_DELIVERY_MODES
        or bool(clean_sched)
        or has_schedule_run
    ):
        return InteractionClass.SYSTEM_AUTOMATION

    if not _effective_is_team_lead(is_team_lead=is_team_lead, named_agent_type=clean_type):
        return InteractionClass.LEAD_WORKER

    return InteractionClass.HUMAN_LEAD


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
    peer_edge: Optional[Mapping[str, Any]] = None,
    schedule_kind: Optional[str] = None,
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

    gw = getattr(incoming_meta, "gateway_context", None) if incoming_meta is not None else None
    delivery_mode = getattr(gw, "delivery_mode", None) if gw is not None else None
    scheduled_job_id = getattr(gw, "scheduled_job_id", None) if gw is not None else None
    has_schedule_run = bool(getattr(gw, "schedule_run", None) is not None) if gw is not None else False
    clean_type = str(named_agent_type or "").strip()
    clean_access_role = str(access_role or "").strip().lower()
    clean_origin = str(protocol1_origin or "").strip().lower()

    one_shot = (
        interaction_class is InteractionClass.SYSTEM_AUTOMATION
        and is_one_shot_system_run(
            named_agent_type=clean_type,
            delivery_mode=delivery_mode,
            schedule_kind=schedule_kind,
            is_memory_review_task=is_memory_review_task,
            one_shot_flag=one_shot_flag,
        )
    )
    # Person-owned recurring schedules (verified person, non-system maintenance agent,
    # non-ownerless origin, non-one-shot) keep their dedicated schedule thread history and usermem.
    is_internal_or_ownerless = (
        is_memory_review_task
        or clean_access_role == "system"
        or clean_type in SYSTEM_MAINTENANCE_AGENT_TYPES
        or clean_origin == "system_work"
        or not str(verified_person or "").strip()
    )
    is_recurring_schedule = bool(
        str(scheduled_job_id or "").strip()
        or has_schedule_run
        or clean_origin == "schedule_run"
        or str(delivery_mode or "").strip().lower() in {"cron", "scheduled"}
        or _normalize_requester_value(getattr(incoming_meta, "requester_type", None))
        in _SYSTEM_REQUESTER_VALUES
    )
    person_owned_recurring_schedule = bool(
        interaction_class is InteractionClass.SYSTEM_AUTOMATION
        and not is_internal_or_ownerless
        and not one_shot
        and is_recurring_schedule
    )

    return ContextProfile(
        interaction_class=interaction_class,
        domain_profile=domain_profile,
        person_owned_recurring_schedule=person_owned_recurring_schedule,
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
    if profile.person_owned_recurring_schedule:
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

    Only ``human_lead`` turns are eligible; all ``lead_worker``, ``worker_peer``,
    and ``system_automation`` work skips personal memory review.
    """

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
        conversation_id=conversation_id,
        has_manager_escalation=has_manager_escalation,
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
