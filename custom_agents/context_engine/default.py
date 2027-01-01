from __future__ import annotations

from datetime import datetime, timezone
import logging
import threading
import uuid
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional

if TYPE_CHECKING:
    from strands.agent.conversation_manager.conversation_manager import ConversationManager

from custom_agents.context_cache_diagnostics import (
    build_context_manifest,
    count_offloaded_tool_events,
    log_context_manifest,
    update_context_manifest_offloaded,
)
from custom_agents.context_engine.base import (
    AssembledContext,
    ContextAssemblyRequest,
    ContextBudgetExceededError,
    ContextCompactionReason,
    ContextEnginePlugin,
    ContextSection,
    TurnFinalizationRequest,
)
from custom_agents.context_engine.coding_brief import (
    build_coding_workspace_state,
    render_coding_workspace_brief,
)
from custom_agents.context_engine.config import merge_context_engine_config
from custom_agents.context_engine.context_profile import (
    ContextProfile,
    ContextProfilePolicy,
    InteractionClass,
    make_worker_conversation_id,
    policy_for_context_profile,
    resolve_context_profile,
    resolve_interaction_class,
)
from custom_agents.context_engine.kb_catalog import (
    KnowledgeCatalogConfig,
    load_knowledge_catalog_snapshot,
)
from custom_agents.context_engine.dream_context import (
    DEFAULT_DREAM_LAYER4_MAX_TOKENS,
    DreamTopicMapConfig,
    MIN_DREAM_LAYER4_HEADROOM_TOKENS,
    build_dream_layer4_context,
    collect_active_conversation_topic_ids,
    load_dream_topic_map_snapshot,
)
from custom_agents.context_engine.layer2_snapshot import (
    BankReadStatus,
    Layer2SnapshotManager,
    render_context_deltas,
)
from types import SimpleNamespace
from custom_agents.context_engine.ambiguity_router import (
    DEFAULT_AMBIGUITY_ROUTER_HINT_MAX_TOKENS,
    MIN_AMBIGUITY_ROUTER_HINT_HEADROOM_TOKENS,
    render_ambiguity_router_hint_with_taint,
)
from custom_agents.context_engine.live_efforts import (
    DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS,
    MIN_AMBIENT_LIVE_EFFORTS_HEADROOM_TOKENS,
    is_verified_human_to_lead_turn,
)
from custom_agents.turn_provenance import record_durable_task_taint
from custom_agents.context_engine.peer_exchange_ledger import (
    DEFAULT_PEER_EXCHANGE_LEDGER_MAX_TOKENS,
    PeerExchangeLedger,
)
from custom_agents.context_engine.research_brief import (
    DEFAULT_RESEARCH_BRIEF_MAX_TOKENS,
    MIN_RESEARCH_BRIEF_HEADROOM_TOKENS,
    build_research_sources_state,
    render_research_sources_brief,
)
from custom_agents.context_engine.system_run_deltas import (
    DEFAULT_SYSTEM_RUN_DELTAS_MAX_TOKENS,
    build_system_run_deltas,
)
from custom_agents.context_engine.worker_handoff import render_worker_handoff_packet
from custom_agents.context_engine.thread_references import (
    DEFAULT_THREAD_REFERENCES_MAX_TOKENS,
    MIN_THREAD_REFERENCES_HEADROOM_TOKENS,
    format_budget_omitted_notice,
    latest_answer_referenced_conversations,
    latest_recovery_interrupt_referenced_conversations,
)
from custom_agents.context_engine.native_history import (
    NativeHistoryConfig,
    NativeHistoryProjector,
    format_canonical_user_turn_text,
)
from custom_agents.context_engine.working_brief import (
    DEFAULT_WORKING_BRIEF_MAX_TOKENS,
    WorkingBriefManager,
)
from runtime_settings.memory_config import fact_summary_min_chars
from storage.pinned_memory_repository import COREMEM_BANK, USERMEM_BANK
from custom_agents._ports import CONVERSATION_ATTACHMENTS_PORT
from custom_agents._ports import FILTERED_TOOL_RESULT_CONTEXT_PORT
from ua_kernel.ports.conversation import CONVERSATION_ATTACHMENTS_SECTION
from ua_kernel.ports.conversation import CompactionResult
from custom_agents.instance_delivery_context import build_instance_delivery_context
from custom_agents.saved_output_retention import SavedOutputRetention
from custom_agents.prompt_context_sanitization import (
    CURRENT_REQUEST_ATTACHMENT_LIMIT,
    render_current_request_context,
    render_incoming_message_summary,
)
from custom_agents.verified_sender import (
    render_verified_sender_line,
    resolve_verified_sender,
)
from custom_agents.context_images import estimate_messages_media_tokens
from custom_agents.token_estimation import count_message_tokens, count_text_tokens, estimate_tokens
from ua_kernel.ports.agent_tools_runtime import WorkspaceArtifactStorageHandle
from custom_agents.workspace_prompt_context import build_workspace_turn_context
from ua_kernel.instance_layout import InstanceLayout, workspace_scope

from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType


def _no_tool_setup_context(_meta: MessageMeta) -> str:
    return ""


def _no_person_role_context(_meta: MessageMeta) -> str:
    return ""


def _no_team_view_context(_meta: MessageMeta) -> Any:
    return ""


def _no_work_ledger_digest(_request: ContextAssemblyRequest) -> Any:
    return ""


def _no_changed_records_context(_meta: MessageMeta) -> Any:
    return ""


def _no_shared_work_context(_meta: MessageMeta, _task_id: Optional[str] = None) -> Any:
    return ""


def _no_ambient_live_efforts(_request: ContextAssemblyRequest, _max_tokens: int) -> str:
    return ""


def _no_thread_reference_cards(_request: ContextAssemblyRequest, _max_tokens: int) -> str:
    return ""


def _default_verified_sender_line(
    _content: Any, _header: Any, _meta: Any, _task_id: Optional[str]
) -> str:
    return ""


@dataclass
class ContextEngineAdapters:
    build_request_time_context: Callable[[MessageMeta], str]
    build_request_conversation_context: Callable[[MessageMeta, Optional[str]], str]
    build_team_routing_prompt_context: Callable[[], str]
    # The person the turn verifiably works for (signed task context or schedule
    # run identity, custom_agents.access_runtime.verified_meta_person_id), or
    # None. The working-folder line names their folder, the same folder the
    # file tools use (custom_tools.workspace_scope); a person id in message
    # fields alone never chooses it.
    verified_person_of: Callable[[MessageMeta], Optional[str]]
    # TeamLead's line of the person's known tool setup states
    # (custom_agents.tool_setup_runtime.tool_setup_context); empty for others.
    build_tool_setup_context: Callable[[MessageMeta], str] = _no_tool_setup_context
    # TeamLead's line naming the verified person's team role, for guidance only
    # (custom_agents.person_role_context.person_role_context); empty for others.
    build_person_role_context: Callable[[MessageMeta], str] = _no_person_role_context
    # Person-scoped, change-only UA1_TEAM_VIEW_<team> digest
    # (custom_agents.team_view_reader.team_view_digest_for_agent); returns text or TeamViewDigestResult.
    build_team_view_context: Callable[[MessageMeta], Any] = _no_team_view_context
    # Every-turn bounded, person-scoped Your Work digest from WorkLedger (11A.4, A3, C01).
    # Returns text or WorkLedgerDigestResult whose commit callback runs only on post_invocation(error=None).
    build_work_ledger_digest: Callable[[ContextAssemblyRequest], Any] = _no_work_ledger_digest
    # Code-built verified sender line derived strictly from verified frame/thread/roster/people
    # facts (custom_agents.verified_sender.build_verified_sender_line_for_agent), never meta.from_agent_name.
    build_verified_sender_line: Callable[[Any, Any, Any, Optional[str]], str] = _default_verified_sender_line
    # Turn-start changed-record context line (R1d, custom_agents.changed_records_context):
    # returns text or ChangedRecordsContext(text, commit).
    build_changed_records_context: Callable[[MessageMeta], Any] = _no_changed_records_context
    # Turn-start shared-work count & 2-min claim-expiry reminder (§7.2, §7.4, custom_agents.shared_work_context):
    # returns text or SharedWorkContext(text, commit).
    build_shared_work_context: Callable[[MessageMeta, Optional[str]], Any] = _no_shared_work_context
    # Layer-4 Ambient Live-Efforts Index for verified-person human-to-TeamLead turns
    # (custom_agents.context_engine.live_efforts.build_ambient_live_efforts_for_agent).
    build_ambient_live_efforts: Callable[[ContextAssemblyRequest, int], str] = _no_ambient_live_efforts
    # Layer-5 Thread Reference Cards attached after Layer-3 history projection within remaining headroom
    # (custom_agents.context_engine.thread_references.build_thread_reference_cards_for_agent).
    build_thread_reference_cards: Callable[[ContextAssemblyRequest, int], str] = _no_thread_reference_cards


class DefaultContextEngine:
    """Default outer-loop context assembly and accounting engine."""

    def __init__(
        self,
        *,
        agent_id: str,
        logger: logging.Logger,
        task_manager: Any,
        conversation_store: Any,
        conversation_compactor: Any,
        system_prompt: str = "",
        context_window_tokens: Optional[int] = None,
        turn_context_window: Optional[Callable[[], Optional[int]]] = None,
        turn_model: Optional[Callable[[], Any]] = None,
        soft_context_ratio: float = 0.85,
        reserved_output_tokens: int = 4096,
        model: Any = None,
        hard_limit_behavior: str = "error",
        thread_window: Optional[dict[str, Any]] = None,
        task_runtime_timing: Optional[dict[str, Any]] = None,
        plugins: Optional[list[ContextEnginePlugin]] = None,
        inner_loop_context: Optional[dict[str, Any]] = None,
        workspace_dir: str = ".",
        instance_root: Optional[str] = None,
        is_team_lead: Optional[bool] = None,
        named_agent_type: Optional[str] = None,
        team_id: Optional[str] = None,
        workload_profile: str = "chat",
        explicit_workload_profile_override: bool = False,
        agent_definition_workload_profile: Optional[str] = None,
        access_role: Optional[str] = None,
        peer_exchange_ledger: Optional[PeerExchangeLedger] = None,
        artifact_repository: Any = None,
        instance_config_path: Optional[str] = None,
        adapters: ContextEngineAdapters,
        memory_plugin_manager: Any = None,
        saved_outputs: Optional[SavedOutputRetention] = None,
        layer2_snapshot_manager: Optional[Layer2SnapshotManager] = None,
        knowledge_catalog_config: Optional[KnowledgeCatalogConfig] = None,
        dream_topic_repository: Any = None,
        dream_recall_ranker: Any = None,
        dream_topic_map_config: Optional[DreamTopicMapConfig] = None,
    ) -> None:
        self.agent_id = agent_id
        self.logger = logger or logging.getLogger(__name__)
        self.task_manager = task_manager
        self.conversation_store = conversation_store
        self.conversation_compactor = conversation_compactor
        self.system_prompt = system_prompt or ""
        self.context_window_tokens = context_window_tokens
        # The window of the model the turn being assembled uses, when it is not
        # the team's (a person's own model, custom_agents.person_model_runtime).
        # Read per assembly: one engine serves turns that run at once.
        self.turn_context_window = turn_context_window
        self.turn_model = turn_model
        self.soft_context_ratio = self._bounded_ratio(soft_context_ratio, default=0.85)
        self.reserved_output_tokens = max(0, int(reserved_output_tokens or 0))
        self.model = model
        self.hard_limit_behavior = (hard_limit_behavior or "error").strip().lower()
        self.task_runtime_timing = dict(task_runtime_timing or {})
        self.inner_loop_context = FILTERED_TOOL_RESULT_CONTEXT_PORT.require().merge_inner_loop_context_config(
            inner_loop_context
        )
        self.workspace_dir = workspace_dir or "."
        self.instance_root = instance_root
        self._explicit_is_team_lead: Optional[bool] = is_team_lead
        self.is_team_lead = bool(is_team_lead)
        self.named_agent_type = (
            str(named_agent_type or "").strip()
            or str(getattr(memory_plugin_manager, "named_agent_type", "") or "").strip()
            or ("TeamArchitect" if self.is_team_lead else "Worker")
        )
        self.team_id = (
            str(team_id or "").strip()
            or str(getattr(memory_plugin_manager, "team_id", "") or "").strip()
            or None
        )
        self.workload_profile = str(workload_profile or "chat").strip().lower() or "chat"
        self.explicit_workload_profile_override = bool(explicit_workload_profile_override)
        self.agent_definition_workload_profile = (
            str(agent_definition_workload_profile or "").strip().lower() or None
        )
        self.access_role = str(access_role or "").strip().lower() or None
        self.peer_exchange_ledger = peer_exchange_ledger if peer_exchange_ledger is not None else PeerExchangeLedger()
        self.artifact_repository = artifact_repository
        self.instance_config_path = instance_config_path
        self.adapters = adapters
        self.memory_plugin_manager = memory_plugin_manager
        self.plugins = list(plugins or [])
        self.history_projector = NativeHistoryProjector(
            config=self._native_history_config(thread_window, saved_outputs),
            estimate_tokens_fn=self.estimate_tokens,
        )
        self.layer2_snapshot_manager = layer2_snapshot_manager or Layer2SnapshotManager(logger_=self.logger)
        self.knowledge_catalog_config = knowledge_catalog_config or KnowledgeCatalogConfig()
        self.dream_topic_repository = dream_topic_repository
        self.dream_recall_ranker = dream_recall_ranker
        self.dream_topic_map_config = dream_topic_map_config or DreamTopicMapConfig()
        self.working_brief_manager = WorkingBriefManager(
            max_tokens=DEFAULT_WORKING_BRIEF_MAX_TOKENS,
            estimate_tokens_fn=self.estimate_tokens,
            logger=self.logger,
        )
        # C21: Cache the assembled team-view digest per turn so provider-overflow retries
        # (recovery_attempt > 0) reuse the same digest instead of losing it after commit.
        self._team_view_retry_lock = threading.Lock()
        self._team_view_retry_cache: OrderedDict[tuple[Optional[str], Optional[str], Optional[str]], str] = (
            OrderedDict()
        )
        # C01 + C33 + C18: Retry-safe per-assembly cursor commits keyed by unique
        # assembly_token (never id(assembly), which can be reused after CancelledError GC).
        # Both WorkLedger and R1d changed-records cursors advance only in post_invocation(error=None).
        self._ledger_commit_lock = threading.Lock()
        self._pending_ledger_commits: OrderedDict[str, Optional[Callable[[], None]]] = OrderedDict()
        self._pending_changed_records_commits: OrderedDict[str, Optional[Callable[[], None]]] = OrderedDict()
        self._pending_shared_work_commits: OrderedDict[str, Optional[Callable[[], None]]] = OrderedDict()

    def _is_memory_review_task(self, incoming_meta: Any) -> bool:
        from custom_messages.contracts.runtime_v1 import MEM_REVIEW_AGENT_TYPE
        from custom_messages.system_schedules import MEMORY_REVIEW_DELIVERY_MODE

        incoming_gw = getattr(incoming_meta, "gateway_context", None)
        incoming_delivery_mode = str(getattr(incoming_gw, "delivery_mode", "") or "").strip().lower()
        return (
            str(self.named_agent_type or "").strip() == MEM_REVIEW_AGENT_TYPE
            or incoming_delivery_mode == MEMORY_REVIEW_DELIVERY_MODE
        )

    def _derive_parent_interaction_class(
        self,
        request: ContextAssemblyRequest,
    ) -> Optional[InteractionClass]:
        explicit_parent = str(getattr(request, "parent_interaction_class", "") or "").strip().lower()
        if explicit_parent:
            try:
                return InteractionClass(explicit_parent)
            except ValueError:
                self.logger.warning(
                    "Ignoring unknown explicit parent_interaction_class=%r. "
                    "event=context_engine_invalid_parent_interaction_class agent_id=%s",
                    explicit_parent,
                    self.agent_id,
                )
        if not self.is_team_lead:
            return None
        meta = request.incoming_meta
        content = request.incoming_content
        req_type = getattr(meta, "requester_type", None) if meta is not None else None
        req_val = str(getattr(req_type, "value", req_type) or "").strip().lower()
        esc = getattr(meta, "manager_escalation", None) if meta is not None else None
        is_agent_originated = bool(
            esc is not None
            or req_val == "agent"
            or (
                getattr(content, "message_class", None) == "TaskQuery"
                and getattr(content, "query_type", None) == MessageMetaType.REQUEST
            )
        )
        if not is_agent_originated or self.task_manager is None:
            return None
        get_task_info = getattr(self.task_manager, "get_task_info", None)
        if not callable(get_task_info):
            return None

        candidate_ids: list[str] = []
        token_root_ids: list[Optional[str]] = []
        for token_meta in (request.identity_meta, meta):
            gw = getattr(token_meta, "gateway_context", None) if token_meta is not None else None
            tok = getattr(gw, "task_context", None) if gw is not None else None
            bound = getattr(tok, "bound_to", None) if tok is not None else None
            bound_type = str(getattr(bound, "type", "") or "").strip()
            bound_id = str(getattr(bound, "id", "") or "").strip()
            if bound_type == "root_task" and bound_id and not bound_id.startswith(("schedule_permit:", "owner_permit:")):
                token_root_ids.append(bound_id)
        for raw_id in (
            getattr(esc, "source_task_id", None) if esc is not None else None,
            getattr(content, "parent_task_id", None),
            request.execution_task_id,
            *token_root_ids,
        ):
            clean = str(raw_id or "").strip()
            if clean and clean not in candidate_ids:
                candidate_ids.append(clean)

        self_task_id = str(getattr(content, "task_id", "") or "").strip()
        visited: set[str] = set()
        for start_id in candidate_ids:
            cur_id: Optional[str] = start_id
            hops = 0
            while cur_id and cur_id not in visited and hops < 8:
                visited.add(cur_id)
                hops += 1
                info = get_task_info(cur_id)
                if info is None:
                    break
                info_meta = getattr(info, "meta", None)
                info_task = getattr(info, "task", None)
                parent_id = str(getattr(info_task, "parent_task_id", "") or "").strip() or None
                is_same_escalation = (
                    cur_id == self_task_id
                    or getattr(info_meta, "manager_escalation", None) is not None
                )
                if not is_same_escalation and parent_id is None:
                    return resolve_interaction_class(
                        is_team_lead=True,
                        named_agent_type=self.named_agent_type,
                        access_role=self.access_role,
                        protocol1_origin=getattr(info, "protocol1_origin", None),
                        incoming_content=info_task,
                        incoming_meta=info_meta,
                    )
                cur_id = parent_id
        return None

    def _resolve_turn_profile_and_policy(
        self,
        request: ContextAssemblyRequest,
        *,
        is_memory_review_task: bool,
        verified_person: Optional[str],
    ) -> tuple[ContextProfile, ContextProfilePolicy]:
        get_task_info = (
            getattr(self.task_manager, "get_task_info", None)
            if self.task_manager is not None
            else None
        )
        task_info = (
            get_task_info(request.execution_task_id)
            if (callable(get_task_info) and request.execution_task_id)
            else None
        )
        protocol1_origin = getattr(task_info, "protocol1_origin", None) if task_info is not None else None
        parent_ic = self._derive_parent_interaction_class(request)
        effective_lead_flag: Optional[bool] = self._explicit_is_team_lead
        if effective_lead_flag is None:
            # Standalone DefaultContextEngine callers that omit is_team_lead default to direct
            # top-level conversation handling unless the request carries delegated/peer/system markers.
            content = request.incoming_content
            meta = request.incoming_meta
            req_type = getattr(meta, "requester_type", None) if meta is not None else None
            req_val = str(getattr(req_type, "value", req_type) or "").strip().lower()
            is_top_level_direct = (
                getattr(content, "message_class", None) == "Task"
                and getattr(content, "parent_task_id", None) is None
                and getattr(content, "worker_handoff_packet", None) is None
                and req_val in {"", "user_req", "user"}
                and getattr(meta, "peer_edge", None) is None
            )
            effective_lead_flag = True if is_top_level_direct else False
        profile = resolve_context_profile(
            configured_profile=self.workload_profile,
            explicit_override=self.explicit_workload_profile_override,
            agent_definition_workload_profile=self.agent_definition_workload_profile,
            is_team_lead=effective_lead_flag,
            named_agent_type=self.named_agent_type,
            access_role=self.access_role,
            verified_person=verified_person,
            incoming_content=request.incoming_content,
            incoming_meta=request.incoming_meta,
            protocol1_origin=protocol1_origin,
            is_memory_review_task=is_memory_review_task,
            parent_interaction_class=parent_ic,
            one_shot_flag=bool(getattr(request, "one_shot_flag", False)),
        )
        return profile, policy_for_context_profile(profile)

    def _resolve_worker_root_task_id(
        self,
        request: ContextAssemblyRequest,
        incoming_task: Optional[Task],
    ) -> Optional[str]:
        peer_edge = getattr(request.incoming_meta, "peer_edge", None)
        if isinstance(peer_edge, Mapping):
            peer_root = str(peer_edge.get("root_task_id") or "").strip()
            if peer_root:
                return peer_root
        pkt = getattr(incoming_task, "worker_handoff_packet", None) if incoming_task is not None else None
        if pkt is not None and getattr(pkt, "root_task_id", None):
            return str(pkt.root_task_id).strip()
        tid = request.execution_task_id or (incoming_task.task_id if incoming_task is not None else None)
        if tid and self.task_manager is not None:
            ops = getattr(self.task_manager, "runtime_operations_coordinator", None)
            if ops is not None and callable(getattr(ops, "resolve_root_task_id", None)):
                try:
                    resolved = ops.resolve_root_task_id(tid)
                    if isinstance(resolved, str) and resolved.strip():
                        return resolved.strip()
                except Exception as exc:  # noqa: BLE001
                    self.logger.debug("Ignoring root_task_id lookup failure for %s: %s", tid, exc)
        parent_id = getattr(incoming_task, "parent_task_id", None) if incoming_task is not None else None
        return str(parent_id or "").strip() or None

    def _render_superseding_intent_note(
        self,
        packet: Any,
        *,
        root_task_id: Optional[str],
        execution_task_id: Optional[str],
    ) -> str:
        """Emit a short Layer-4 superseding-intent note if live intent_version > packet.intent_version (without mutating Layer 2)."""

        if packet is None:
            return ""
        packet_version = int(getattr(packet, "intent_version", 0) or 0)
        live_version = 0
        live_text = ""

        store = getattr(self.task_manager, "runtime_state_store", None) if self.task_manager is not None else None
        team_id = self.team_id or getattr(self.task_manager, "team_id", None)
        owner_id = self.agent_id or getattr(self.task_manager, "agent_id", None)
        if (
            store is not None
            and team_id
            and owner_id
            and callable(getattr(store, "apply_work_ledger_changes", None))
        ):
            try:
                from custom_agents._ports import WORK_LEDGER_FACTORY_PORT

                if WORK_LEDGER_FACTORY_PORT.is_bound():
                    ledger = WORK_LEDGER_FACTORY_PORT.require().create_work_ledger(
                        repository=store,
                        team_id=str(team_id),
                        owner_agent_id=str(owner_id),
                    )
                    for candidate_tid in (root_task_id, execution_task_id):
                        if not candidate_tid:
                            continue
                        row = ledger.get_task(candidate_tid)
                        if row is not None and int(getattr(row, "intent_version", 0) or 0) > live_version:
                            live_version = int(row.intent_version)
                            live_text = str(getattr(row, "intent_text", "") or "").strip()
            except Exception as exc:  # noqa: BLE001
                self.logger.debug("Ignoring live intent lookup failure in WorkLedger: %s", exc)

        if live_version <= packet_version:
            return ""
        from custom_agents.turn_provenance import neutralize_fence_tags
        from custom_agents.turn_work_notes import redact_coding_text
        from custom_agents.verified_sender import sanitize_single_line_metadata
        from ua_kernel.redaction import redact_text

        safe_text = sanitize_single_line_metadata(
            neutralize_fence_tags(redact_coding_text(redact_text(live_text))),
            fallback="(updated intent recorded)",
            max_chars=240,
        )
        return (
            '<superseding_intent_note read_only="true">\n'
            f"Root intent updated from v{packet_version} to v{live_version}: {safe_text}\n"
            "</superseding_intent_note>"
        )

    def _render_worker_peer_contract_context(self, root_task_id: Optional[str]) -> str:
        """Render minimal shared root-task contract for a worker_peer turn (zero personal memory)."""

        if not root_task_id:
            return ""
        from custom_agents.turn_provenance import neutralize_fence_tags
        from custom_agents.turn_work_notes import redact_coding_text
        from custom_agents.verified_sender import sanitize_single_line_metadata
        from ua_kernel.redaction import redact_text

        contract_summary = ""
        non_goals: tuple[str, ...] = ()
        list_for_root = getattr(self.task_manager, "list_tasks_for_root", None) if self.task_manager is not None else None
        if callable(list_for_root):
            held_tasks = list(list_for_root(root_task_id, active_only=False) or ())
            # Prefer an active task carrying a WorkerHandoffPacketV1, then any task for this root.
            is_terminal = getattr(self.task_manager, "is_terminal_state", None)
            ordered = sorted(
                held_tasks,
                key=lambda info: (
                    1 if (callable(is_terminal) and is_terminal(getattr(info, "state", None))) else 0,
                ),
            )
            for info in ordered:
                task_obj = getattr(info, "task", None)
                pkt = getattr(task_obj, "worker_handoff_packet", None)
                if pkt is not None:
                    contract_summary = str(getattr(pkt, "contract_summary", "") or "").strip()
                    non_goals = tuple(getattr(pkt, "non_goals", ()) or ())
                    if contract_summary or non_goals:
                        break
        safe_root = sanitize_single_line_metadata(root_task_id, fallback="root", max_chars=96)
        lines = [f"Shared Root Task: {safe_root}"]
        if contract_summary:
            safe_contract = sanitize_single_line_metadata(
                neutralize_fence_tags(redact_coding_text(redact_text(contract_summary))),
                fallback="",
                max_chars=360,
            )
            if safe_contract:
                lines.append(f"Shared Contract: {safe_contract}")
        if non_goals:
            safe_ng = [
                sanitize_single_line_metadata(
                    neutralize_fence_tags(redact_coding_text(redact_text(ng))),
                    fallback="",
                    max_chars=120,
                )
                for ng in non_goals[:3]
            ]
            safe_ng = [item for item in safe_ng if item]
            if safe_ng:
                lines.append("Non-Goals: " + "; ".join(safe_ng))
        return "\n".join(lines)

    def assemble(self, request: ContextAssemblyRequest) -> AssembledContext:
        self._notify_plugins("ingest", request)
        sections: list[ContextSection] = []
        stable_parts: list[str] = []
        dynamic_parts: list[str] = []
        current_request_context = ""
        degraded_sections = set(request.degraded_sections or ())

        direct_media_tokens = self._estimate_direct_media_tokens(request.direct_media_blocks)
        # Layer 1: account for the agent-static system prompt even though it is passed separately.
        if self.system_prompt:
            sections.append(
                self._section(
                    name="system_prompt",
                    text=self.system_prompt,
                    priority=0,
                    pinned=True,
                    source="strands_agent.system_prompt",
                    volatility="stable",
                )
            )

        incoming_task = (
            request.incoming_content
            if isinstance(request.incoming_content, Task)
            and request.incoming_content.task_type == MessageMetaType.REQUEST
            else None
        )
        is_focused = bool(request.isolated_recovery_task or request.plan_step_task)
        if incoming_task is not None and is_focused and request.execution_task_id is None:
            raise ValueError("Focused task context requires its original execution task id.")

        is_memory_review_task = self._is_memory_review_task(request.incoming_meta)
        verified_person = self.adapters.verified_person_of(request.identity_meta)
        profile, policy = self._resolve_turn_profile_and_policy(
            request,
            is_memory_review_task=is_memory_review_task,
            verified_person=verified_person,
        )
        is_worker_peer_turn = profile.interaction_class is InteractionClass.WORKER_PEER
        raw_conversation_id = getattr(request.incoming_meta, "conversation_id", None)
        if is_memory_review_task or is_worker_peer_turn:
            conversation_id: Optional[str] = None
        elif profile.interaction_class is InteractionClass.LEAD_WORKER:
            worker_tid = str(
                request.execution_task_id
                or (incoming_task.task_id if incoming_task is not None else "")
                or ""
            ).strip()
            conversation_id = make_worker_conversation_id(worker_tid) if worker_tid else None
        elif profile.interaction_class is InteractionClass.SYSTEM_AUTOMATION and not profile.person_owned_schedule:
            conversation_id = None
        else:
            conversation_id = raw_conversation_id

        is_top_level_conversation = bool(
            incoming_task is not None
            and not is_focused
            and not is_memory_review_task
            and policy.include_conversation_history
            and incoming_task.parent_task_id is None
            and conversation_id
        )
        # Single epoch read per assemble() keeps Layer-2 snapshot/deltas and Layer-3 history aligned.
        effective_epoch: Optional[Mapping[str, Any]] = (
            self._load_latest_context_epoch(conversation_id)
            if not is_worker_peer_turn
            else None
        )

        # Layer 2: cache-stable team/person context and frozen coremem/usermem epoch snapshot.
        layer2_snapshot_sha256: Optional[str] = None
        layer2_snapshot_revision: Optional[int] = None
        layer2_delta_rev = 0
        layer2_deltas_text = ""
        reconciled_deltas: list[dict[str, Any]] = []
        working_brief_text = ""
        turn_memory_sections: list[ContextSection] = []
        superseding_intent_note = ""
        peer_root_task_id = self._resolve_worker_root_task_id(request, incoming_task)

        if is_worker_peer_turn:
            peer_contract_text = self._render_worker_peer_contract_context(peer_root_task_id)
            self._append_prompt_section(
                sections,
                stable_parts,
                name="worker_peer_contract",
                text=peer_contract_text,
                priority=20,
                pinned=True,
                source="DefaultContextEngine._render_worker_peer_contract_context",
                volatility="stable",
            )
        else:
            workspace_context = (
                ""
                if "workspace_user_context" in degraded_sections
                else build_workspace_turn_context(
                    scope=workspace_scope(self.workspace_dir, verified_person),
                    soul_file=InstanceLayout.at(self.instance_root).soul_path
                    if self.is_team_lead and self.instance_root
                    else None,
                )
            )
            delivery_context = (
                ""
                if "instance_delivery_context" in degraded_sections
                else build_instance_delivery_context(
                    instance_config_path=self.instance_config_path,
                    logger=self.logger,
                )
            )
            team_routing_context = self.adapters.build_team_routing_prompt_context()
            if team_routing_context:
                team_routing_context = f"Team Routing Context:\n{team_routing_context}"
            person_role_context = (
                self.adapters.build_person_role_context(request.incoming_meta)
                if policy.include_usermem
                else ""
            )

            pinned_repo = (
                getattr(self.memory_plugin_manager, "pinned_memory_repository", None)
                if self.memory_plugin_manager is not None
                else None
            )
            knowledge_repo = (
                getattr(self.memory_plugin_manager, "knowledge_repository", None)
                if self.memory_plugin_manager is not None
                else None
            )
            use_frozen_layer2 = bool(
                incoming_task is not None
                and not is_focused
                and (
                    (
                        (pinned_repo is not None or knowledge_repo is not None)
                        and getattr(self.memory_plugin_manager, "enabled", True)
                    )
                    or (
                        self.is_team_lead
                        and policy.include_usermem
                        and bool(verified_person)
                        and self.dream_topic_repository is not None
                    )
                )
            )

            if use_frozen_layer2:
                static_sections_map = {
                    "workspace_user_context": workspace_context,
                    "instance_delivery_context": delivery_context,
                    "team_routing_context": team_routing_context,
                    "person_role_context": person_role_context,
                }
                reconciled, effective_epoch, memory_warnings, kb_catalog_loaded = self._reconcile_frozen_layer2(
                    request=request,
                    conversation_id=conversation_id,
                    latest_epoch=effective_epoch,
                    verified_person=verified_person if policy.include_usermem else None,
                    static_sections=static_sections_map,
                    is_top_level=(
                        incoming_task is not None and incoming_task.parent_task_id is None
                    ),
                    is_focused=is_focused,
                    degraded_sections=degraded_sections,
                    allow_coremem=policy.include_coremem,
                    allow_usermem=policy.include_usermem,
                    allow_kb_catalog=policy.include_kb_catalog,
                )
                layer2_snapshot_sha256 = reconciled.snapshot_sha256
                layer2_snapshot_revision = int(reconciled.snapshot_revision)
                layer2_delta_rev = reconciled.delta_rev
                reconciled_deltas = list(reconciled.deltas)
                layer2_deltas_text = render_context_deltas(reconciled_deltas)
                if reconciled.snapshot_text:
                    stable_parts.append(reconciled.snapshot_text)
                    sections.append(
                        self._section(
                            name="layer2_frozen_snapshot",
                            text=reconciled.snapshot_text,
                            priority=20,
                            pinned=True,
                            source="Layer2SnapshotManager.reconcile",
                            volatility="stable",
                        )
                    )
                non_pinned_stable_sections, turn_memory_sections = self._hydrate_memory_tiers(
                    request=request,
                    incoming_task=incoming_task,
                    is_focused=is_focused,
                    degraded_sections=degraded_sections,
                    skip_pinned_banks=True,
                    skip_knowledge_recall=kb_catalog_loaded or not policy.include_kb_catalog,
                    allow_coremem=policy.include_coremem,
                    allow_usermem=policy.include_usermem,
                )
                for memory_section in non_pinned_stable_sections:
                    sections.append(memory_section)
                    stable_parts.append(memory_section.text)
                turn_memory_sections = [*memory_warnings, *turn_memory_sections]
            else:
                self._append_prompt_section(
                    sections,
                    stable_parts,
                    name="workspace_user_context",
                    text=workspace_context,
                    priority=20,
                    pinned=True,
                    source="workspace_prompt_context.build_workspace_turn_context",
                    volatility="stable",
                )
                self._append_prompt_section(
                    sections,
                    stable_parts,
                    name="instance_delivery_context",
                    text=delivery_context,
                    priority=22,
                    pinned=True,
                    source="instance_delivery_context.build_instance_delivery_context",
                    volatility="stable",
                )
                self._append_prompt_section(
                    sections,
                    stable_parts,
                    name="team_routing_context",
                    text=team_routing_context,
                    priority=24,
                    pinned=True,
                    source="UniversalAgent.build_team_routing_prompt_context",
                    volatility="stable",
                )
                self._append_prompt_section(
                    sections,
                    stable_parts,
                    name="person_role_context",
                    text=person_role_context,
                    priority=26,
                    pinned=True,
                    source="person_role_context.person_role_context",
                    volatility="stable",
                )
                stable_memory_sections, turn_memory_sections = self._hydrate_memory_tiers(
                    request=request,
                    incoming_task=incoming_task,
                    is_focused=is_focused,
                    degraded_sections=degraded_sections,
                    skip_knowledge_recall=not policy.include_kb_catalog,
                    allow_coremem=policy.include_coremem,
                    allow_usermem=policy.include_usermem,
                )
                for memory_section in stable_memory_sections:
                    sections.append(memory_section)
                    stable_parts.append(memory_section.text)

            # Layer-2 cache-stable WorkerHandoffPacketV1 for lead_worker turns.
            handoff_packet = (
                getattr(incoming_task, "worker_handoff_packet", None)
                if (policy.include_handoff_packet and incoming_task is not None)
                else None
            )
            if handoff_packet is not None:
                handoff_text = render_worker_handoff_packet(
                    handoff_packet,
                    estimate_tokens_fn=self.estimate_tokens,
                )
                self._append_prompt_section(
                    sections,
                    stable_parts,
                    name="worker_handoff_packet",
                    text=handoff_text,
                    priority=28,
                    pinned=True,
                    source="worker_handoff.render_worker_handoff_packet",
                    volatility="stable",
                )
                superseding_intent_note = self._render_superseding_intent_note(
                    handoff_packet,
                    root_task_id=peer_root_task_id or getattr(handoff_packet, "root_task_id", None),
                    execution_task_id=(
                        request.execution_task_id
                        or (incoming_task.task_id if incoming_task is not None else None)
                    ),
                )

        # Precompute Block 0 (canonical user turn for top-level conversations) and Layer 4/5 dynamic texts
        # before history budgeting so the Layer-3 budget reserves the exact token cost of every trailing section.
        earlier_turn_work = (
            self.task_manager.render_earlier_turn_work_markdown(request.execution_task_id)
            if incoming_task is not None
            else ""
        )
        conv_ctx_meta = request.incoming_meta
        if (
            conv_ctx_meta is not None
            and (
                profile.interaction_class is InteractionClass.LEAD_WORKER
                or is_worker_peer_turn
                or (
                    profile.interaction_class is InteractionClass.SYSTEM_AUTOMATION
                    and not profile.person_owned_schedule
                )
            )
        ):
            conv_ctx_meta = conv_ctx_meta.model_copy(
                update={
                    "conversation_id": conversation_id,
                    "followup_to_task_id": None,
                },
                deep=False,
            )
        verified_sender_line = self._resolve_verified_sender_line(
            request,
            meta_override=conv_ctx_meta,
        )
        incoming_message_context = self._render_incoming_message_context(
            request,
            verified_sender_line=verified_sender_line,
            meta_override=conv_ctx_meta,
        )
        current_user_block = ""
        if incoming_task is not None:
            if is_top_level_conversation:
                current_user_block = format_canonical_user_turn_text(
                    incoming_task.problem_statement or "",
                    task_id=incoming_task.task_id,
                    include_turn_ids=getattr(
                        getattr(self.history_projector, "config", None),
                        "include_turn_ids",
                        True,
                    ),
                )
            current_request_context = render_current_request_context(
                incoming_task,
                conv_ctx_meta,
                continuing=bool(earlier_turn_work),
                verified_sender_line=verified_sender_line,
                omit_request_body=bool(current_user_block),
            )

        request_time_context = self.adapters.build_request_time_context(request.incoming_meta)
        request_conversation_context = (
            ""
            if (is_focused or is_worker_peer_turn)
            else self.adapters.build_request_conversation_context(
                conv_ctx_meta,
                getattr(request.incoming_content, "problem_statement", None),
            )
        )
        tool_setup_text = "" if is_worker_peer_turn else self._tool_setup_context(request, degraded_sections)
        changed_records_text, changed_records_commit = (
            self._extract_text_and_commit(self.adapters.build_changed_records_context(request.identity_meta))
            if (not is_worker_peer_turn and "changed_records_context" not in degraded_sections)
            else ("", None)
        )
        shared_work_text, shared_work_commit = (
            self._extract_text_and_commit(
                self.adapters.build_shared_work_context(request.identity_meta, request.execution_task_id)
            )
            if (not is_worker_peer_turn and "shared_work_context" not in degraded_sections)
            else ("", None)
        )
        work_digest_text, work_ledger_commit = (
            self._extract_text_and_commit(self.adapters.build_work_ledger_digest(request))
            if (not is_worker_peer_turn and "work_ledger_digest" not in degraded_sections)
            else ("", None)
        )
        team_view_text, team_view_commit, team_view_turn_key, team_view_has_turn_key = (
            ("", None, (None, None, None), False)
            if is_worker_peer_turn
            else self._collect_team_view_context(request, degraded_sections)
        )
        attachment_inventory = (
            self._conversation_attachments_context(request, degraded_sections)
            if incoming_task is not None
            else ""
        )
        provider_prompt_suffix = str(request.provider_prompt_suffix or "")

        execution_digest = ""
        markdown_summary = ""
        task_clarifications_text = ""
        task_runtime_timing_context = ""
        if incoming_task is not None:
            if is_focused:
                task_clarifications_text = self.task_manager.render_task_query_history_markdown(
                    request.execution_task_id,
                    latest_only=True,
                )
            else:
                execution_digest = (
                    ""
                    if "execution_digest" in degraded_sections
                    else self.task_manager.render_execution_digest_markdown(
                        task_id=incoming_task.task_id,
                    )
                )
                markdown_summary = (
                    ""
                    if "task_history" in degraded_sections
                    else self.task_manager.summarize_task_history_markdown(
                        task_id=incoming_task.task_id,
                        include_execution_digest=False,
                    )
                )
                if markdown_summary:
                    markdown_summary = f"Task History:\n{markdown_summary}"
                task_runtime_timing_context = (
                    ""
                    if "task_runtime_timing" in degraded_sections
                    else self._render_task_runtime_timing_context(request)
                )

        # Layer 3: native alternating (user, assistant) conversation history and task history.
        omitted_count = 0
        history_messages: list[dict[str, Any]] = []
        visible_history_task_ids: tuple[str, ...] = ()
        history_preview = ""
        history_tokens = 0
        layer2_deltas_section_text = (
            f"[Context Deltas]\n{layer2_deltas_text}" if layer2_deltas_text else ""
        )
        brief_budget = DEFAULT_WORKING_BRIEF_MAX_TOKENS
        post_epoch_terminal_turns: list[dict[str, Any]] = []
        if incoming_task is not None and is_focused:
            self._append_prompt_section(
                sections,
                dynamic_parts,
                name="task_clarifications",
                text=task_clarifications_text,
                priority=64,
                pinned=True,
                source="TaskManager.render_task_query_history_markdown",
            )
            self._append_earlier_turn_work(sections, dynamic_parts, earlier_turn_work)
        elif incoming_task is not None:
            brief_budget = DEFAULT_WORKING_BRIEF_MAX_TOKENS
            if is_top_level_conversation and conversation_id:
                brief_budget, notice_reserve = self._post_history_reserves()
                post_history_reserve = brief_budget + notice_reserve
                stable_history_budget = self._stable_history_budget(
                    sections=sections,
                    post_history_reserve=post_history_reserve,
                )
                available_thread_tokens = self._available_thread_tokens(
                    sections=sections,
                    incoming_message_summary=incoming_message_context,
                    pending_pinned_texts=[
                        current_user_block,
                        layer2_deltas_section_text,
                        execution_digest,
                        markdown_summary,
                        earlier_turn_work,
                        *(section.text for section in turn_memory_sections),
                        request_time_context,
                        request_conversation_context,
                        tool_setup_text,
                        changed_records_text,
                        shared_work_text,
                        work_digest_text,
                        team_view_text,
                        attachment_inventory,
                        task_runtime_timing_context,
                        current_request_context,
                        provider_prompt_suffix,
                    ],
                    extra_reserved_tokens=post_history_reserve,
                )
                if available_thread_tokens is not None and direct_media_tokens > 0:
                    # Cap media's deduction to at most half the available history budget
                    # while keeping at least 4,096 tokens so summary and recent turns stay.
                    protected = min(available_thread_tokens, max(4096, available_thread_tokens // 2))
                    deducted = min(direct_media_tokens, max(0, available_thread_tokens - protected))
                    if deducted < direct_media_tokens:
                        self.logger.info(
                            "[%s] Capped direct media deduction from history budget so summary and recent turns "
                            "stay: event=direct_media_history_deduction_capped conversation_id=%s "
                            "direct_media_tokens=%s deducted_tokens=%s available_before=%s available_after=%s",
                            self.agent_id,
                            conversation_id,
                            direct_media_tokens,
                            deducted,
                            available_thread_tokens,
                            available_thread_tokens - deducted,
                        )
                    available_thread_tokens -= deducted
                projected = self.history_projector.project(
                    store=self.conversation_store,
                    conversation_id=conversation_id,
                    latest_epoch=effective_epoch,
                    exclude_task_id=incoming_task.task_id,
                    available_tokens=available_thread_tokens,
                    stable_budget_tokens=stable_history_budget,
                )
                omitted_count += max(0, int(projected.omitted_turn_count or 0))
                history_messages = list(projected.messages or [])
                projected_meta = getattr(projected, "metadata", None)
                visible_history_task_ids = tuple(
                    str(tid).strip()
                    for tid in (
                        (projected_meta.get("selected_task_ids") if isinstance(projected_meta, Mapping) else None)
                        or ()
                    )
                    if str(tid).strip()
                )
                post_epoch_terminal_turns = list(getattr(projected, "post_epoch_terminal_turns", None) or [])
                history_preview = projected.render_transcript_preview()
                history_tokens = max(0, int(projected.estimated_tokens or 0))
                if history_messages:
                    sections.append(
                        ContextSection(
                            name="conversation_history",
                            text=history_preview,
                            priority=50,
                            pinned=False,
                            source="NativeHistoryProjector.project",
                            char_count=len(history_preview),
                            estimated_tokens=history_tokens,
                            volatility="stable",
                        )
                    )
                if projected.omitted_notice:
                    self._append_prompt_section(
                        sections,
                        dynamic_parts,
                        name="history_omitted_notice",
                        text=projected.omitted_notice,
                        priority=72,
                        pinned=True,
                        source="NativeHistoryProjector.project",
                    )
                if projected.unfinished_notice:
                    self._append_prompt_section(
                        sections,
                        dynamic_parts,
                        name="unfinished_earlier_turns",
                        text=projected.unfinished_notice,
                        priority=73,
                        pinned=True,
                        source="NativeHistoryProjector.project",
                    )

            self._append_prompt_section(
                sections,
                dynamic_parts,
                name="execution_digest",
                text=execution_digest,
                priority=60,
                pinned=True,
                source="TaskManager.render_execution_digest_markdown",
            )
            self._append_prompt_section(
                sections,
                dynamic_parts,
                name="task_history",
                text=markdown_summary,
                priority=62,
                pinned=True,
                source="TaskManager.summarize_task_history_markdown",
            )
            self._append_earlier_turn_work(sections, dynamic_parts, earlier_turn_work)

        # Layer 4: bounded <context_delta> overrides, superseding-intent note, peer exchange ledger,
        # system run deltas, and (inserted below within remaining headroom) Active Working Brief.
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="superseding_intent_note",
            text=superseding_intent_note,
            priority=74,
            pinned=True,
            source="DefaultContextEngine._render_superseding_intent_note",
        )
        peer_exchange_ledger_text = ""
        if (
            self.peer_exchange_ledger is not None
            and peer_root_task_id
            and (
                policy.include_peer_ledger
                or (
                    profile.interaction_class is InteractionClass.LEAD_WORKER
                    and self.peer_exchange_ledger.has_entries(peer_root_task_id)
                )
            )
        ):
            peer_exchange_ledger_text = self.peer_exchange_ledger.render_peer_exchange_ledger(
                peer_root_task_id,
                max_tokens=DEFAULT_PEER_EXCHANGE_LEDGER_MAX_TOKENS,
                estimate_tokens_fn=self.estimate_tokens,
            )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="peer_exchange_ledger",
            text=peer_exchange_ledger_text,
            priority=74,
            pinned=True,
            source="PeerExchangeLedger.render_peer_exchange_ledger",
        )
        system_run_deltas_text = ""
        if (
            policy.include_system_run_deltas
            and not is_memory_review_task
            and not verified_person
            and raw_conversation_id
            and "system_run_deltas" not in degraded_sections
        ):
            system_run_deltas_text = build_system_run_deltas(
                self.conversation_store,
                raw_conversation_id,
                exclude_task_id=getattr(incoming_task, "task_id", None),
                max_tokens=DEFAULT_SYSTEM_RUN_DELTAS_MAX_TOKENS,
                estimate_tokens_fn=self.estimate_tokens,
            )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="system_run_deltas",
            text=system_run_deltas_text,
            priority=74,
            pinned=False,
            source="system_run_deltas.build_system_run_deltas",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="layer2_context_deltas",
            text=layer2_deltas_section_text,
            priority=75,
            pinned=True,
            source="Layer2SnapshotManager.render_context_deltas",
        )
        brief_section_insert_idx = len(sections)
        brief_dynamic_insert_idx = len(dynamic_parts)

        # Layer 5: trailing per-turn dynamic context, live digests, and the current request.
        for memory_section in turn_memory_sections:
            sections.append(memory_section)
            dynamic_parts.append(memory_section.text)

        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="request_time_context",
            text=request_time_context,
            priority=80,
            pinned=True,
            source="request_prompt_context.build_request_time_context",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="request_conversation_context",
            text=request_conversation_context,
            priority=81,
            pinned=True,
            source="request_prompt_context.build_request_conversation_context",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="tool_setup_context",
            text=tool_setup_text,
            priority=82,
            pinned=True,
            source="tool_setup_runtime.tool_setup_context",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="changed_records_context",
            text=changed_records_text,
            priority=83,
            pinned=True,
            source="changed_records_context.build_changed_records_context_for_agent",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="shared_work_context",
            text=shared_work_text,
            priority=84,
            pinned=True,
            source="shared_work_context.build_shared_work_context_for_agent",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="work_ledger_digest",
            text=work_digest_text,
            priority=85,
            pinned=True,
            source="work_ledger_digest.build_work_ledger_digest_for_agent",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="team_view_context",
            text=team_view_text,
            priority=86,
            pinned=False,
            source="team_view_reader.team_view_digest_for_agent",
        )
        # Pinned and not in the default overflow degrade list: bounded so earlier files outlast trimmed history.
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name=CONVERSATION_ATTACHMENTS_SECTION,
            text=attachment_inventory,
            priority=87,
            pinned=True,
            source="conversation_attachments.inventory_text",
        )
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="task_runtime_timing",
            text=task_runtime_timing_context,
            priority=88,
            pinned=True,
            source="TaskManager.render_task_runtime_timing_markdown",
        )
        # Layer-5 Thread Reference Cards insert here AFTER Layer-3 history projection
        # within remaining headroom so history_messages and Layers 1-3 stay byte-identical.
        ref_cards_section_insert_idx = len(sections)
        ref_cards_dynamic_insert_idx = len(dynamic_parts)
        self._append_prompt_section(
            sections,
            dynamic_parts,
            name="incoming_message",
            text=incoming_message_context,
            priority=100,
            pinned=True,
            source="prompt_context_sanitization.render_incoming_message_summary",
        )
        if current_user_block:
            sections.append(
                self._section(
                    name="current_user_block",
                    text=current_user_block,
                    priority=105,
                    pinned=True,
                    source="native_history.format_canonical_user_turn_text",
                )
            )
        if current_request_context:
            sections.append(
                self._section(
                    name="current_request",
                    text=current_request_context,
                    priority=110,
                    pinned=True,
                    source="prompt_context_sanitization.render_current_request_context",
                )
            )
        if provider_prompt_suffix:
            sections.append(
                self._section(
                    name="provider_prompt_suffix",
                    text=provider_prompt_suffix,
                    priority=120,
                    pinned=True,
                    source="ContextAssemblyRequest.provider_prompt_suffix",
                )
            )
        if direct_media_tokens > 0:
            sections.append(
                ContextSection(
                    name="direct_media_attachments",
                    text="",
                    priority=85,
                    pinned=True,
                    source="ContextAssemblyRequest.direct_media_blocks",
                    char_count=0,
                    estimated_tokens=direct_media_tokens,
                )
            )

        stable_prompt = self._build_prompt(stable_parts)
        dynamic_prompt = self._build_prompt(
            dynamic_parts,
            final_text=current_request_context,
            suffix_text=provider_prompt_suffix,
        )
        max_tokens = self._window()
        hard_limit = self._hard_limit_tokens()
        soft_limit = int(hard_limit * self.soft_context_ratio) if hard_limit else None
        estimated_tokens = self._estimate_layered_tokens(
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_prompt=dynamic_prompt,
            direct_media_tokens=direct_media_tokens,
        )

        # Build the optional Layer-4 Active Working Brief using only the headroom remaining below
        # hard_limit (reserving warning_headroom when already past soft_limit) so neither the
        # ordinary working brief nor the coding workspace block can push a turn over hard_limit
        # or crowd out the model-visible soft-limit warning.
        (
            dynamic_parts,
            dynamic_prompt,
            estimated_tokens,
            working_brief_text,
        ) = self._attach_layer4_working_brief(
            request=request,
            incoming_task=incoming_task,
            conversation_id=conversation_id,
            verified_person=verified_person,
            is_top_level_conversation=is_top_level_conversation,
            is_memory_review_task=is_memory_review_task,
            effective_epoch=effective_epoch,
            post_epoch_terminal_turns=post_epoch_terminal_turns,
            reconciled_deltas=reconciled_deltas,
            layer2_snapshot_sha256=layer2_snapshot_sha256,
            layer2_delta_rev=layer2_delta_rev,
            degraded_sections=degraded_sections,
            brief_budget=brief_budget,
            hard_limit=hard_limit,
            soft_limit=soft_limit,
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_parts=dynamic_parts,
            dynamic_prompt=dynamic_prompt,
            estimated_tokens=estimated_tokens,
            brief_dynamic_insert_idx=brief_dynamic_insert_idx,
            brief_section_insert_idx=brief_section_insert_idx,
            current_request_context=current_request_context,
            provider_prompt_suffix=provider_prompt_suffix,
            sections=sections,
            include_working_brief=policy.include_working_brief,
            include_coding_brief=policy.include_coding_brief,
        )
        (
            dynamic_parts,
            dynamic_prompt,
            estimated_tokens,
            research_sources_brief_text,
        ) = self._attach_layer4_research_brief(
            request=request,
            incoming_task=incoming_task,
            verified_person=verified_person,
            is_memory_review_task=is_memory_review_task,
            degraded_sections=degraded_sections,
            hard_limit=hard_limit,
            soft_limit=soft_limit,
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_parts=dynamic_parts,
            dynamic_prompt=dynamic_prompt,
            estimated_tokens=estimated_tokens,
            insert_dynamic_idx=brief_dynamic_insert_idx + (1 if working_brief_text else 0),
            insert_section_idx=brief_section_insert_idx + (1 if working_brief_text else 0),
            current_request_context=current_request_context,
            provider_prompt_suffix=provider_prompt_suffix,
            sections=sections,
            allow_research_brief=policy.include_research_brief,
        )
        prior_layer4_count = (1 if working_brief_text else 0) + (1 if research_sources_brief_text else 0)
        (
            dynamic_parts,
            dynamic_prompt,
            estimated_tokens,
            ambient_live_efforts_text,
        ) = self._attach_layer4_ambient_live_efforts(
            request=request,
            is_memory_review_task=is_memory_review_task,
            degraded_sections=degraded_sections,
            hard_limit=hard_limit,
            soft_limit=soft_limit,
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_parts=dynamic_parts,
            dynamic_prompt=dynamic_prompt,
            estimated_tokens=estimated_tokens,
            insert_dynamic_idx=brief_dynamic_insert_idx + prior_layer4_count,
            insert_section_idx=brief_section_insert_idx + prior_layer4_count,
            current_request_context=current_request_context,
            provider_prompt_suffix=provider_prompt_suffix,
            sections=sections,
            allow_ambient_live_efforts=policy.include_ambient_live_efforts,
        )
        prior_layer4_count = (
            (1 if working_brief_text else 0)
            + (1 if research_sources_brief_text else 0)
            + (1 if ambient_live_efforts_text else 0)
        )
        (
            dynamic_parts,
            dynamic_prompt,
            estimated_tokens,
            ambiguity_router_hint_text,
        ) = self._attach_layer4_ambiguity_router_hint(
            request=request,
            is_memory_review_task=is_memory_review_task,
            degraded_sections=degraded_sections,
            hard_limit=hard_limit,
            soft_limit=soft_limit,
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_parts=dynamic_parts,
            dynamic_prompt=dynamic_prompt,
            estimated_tokens=estimated_tokens,
            insert_dynamic_idx=brief_dynamic_insert_idx + prior_layer4_count,
            insert_section_idx=brief_section_insert_idx + prior_layer4_count,
            current_request_context=current_request_context,
            provider_prompt_suffix=provider_prompt_suffix,
            sections=sections,
            allow_ambiguity_router_hint=policy.include_ambient_live_efforts,
        )
        inserted_layer4_count = prior_layer4_count + (1 if ambiguity_router_hint_text else 0)
        (
            dynamic_parts,
            dynamic_prompt,
            estimated_tokens,
            dream_recall_cards_text,
        ) = self._attach_layer4_dream_recall(
            request=request,
            incoming_task=incoming_task,
            conversation_id=conversation_id,
            verified_person=verified_person,
            is_memory_review_task=is_memory_review_task,
            is_focused=is_focused,
            effective_epoch=effective_epoch,
            post_epoch_terminal_turns=post_epoch_terminal_turns,
            degraded_sections=degraded_sections,
            hard_limit=hard_limit,
            soft_limit=soft_limit,
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_parts=dynamic_parts,
            dynamic_prompt=dynamic_prompt,
            estimated_tokens=estimated_tokens,
            insert_dynamic_idx=brief_dynamic_insert_idx + inserted_layer4_count,
            insert_section_idx=brief_section_insert_idx + inserted_layer4_count,
            current_request_context=current_request_context,
            provider_prompt_suffix=provider_prompt_suffix,
            sections=sections,
            allow_dream_recall=policy.include_ambient_live_efforts,
        )
        inserted_layer4_count += 1 if dream_recall_cards_text else 0
        (
            dynamic_parts,
            dynamic_prompt,
            estimated_tokens,
            referenced_thread_cards_text,
        ) = self._attach_layer5_thread_references(
            request=request,
            is_memory_review_task=is_memory_review_task,
            hard_limit=hard_limit,
            soft_limit=soft_limit,
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_parts=dynamic_parts,
            dynamic_prompt=dynamic_prompt,
            estimated_tokens=estimated_tokens,
            insert_dynamic_idx=ref_cards_dynamic_insert_idx + inserted_layer4_count,
            insert_section_idx=ref_cards_section_insert_idx + inserted_layer4_count,
            current_request_context=current_request_context,
            provider_prompt_suffix=provider_prompt_suffix,
            sections=sections,
            allow_thread_references=policy.include_thread_references,
        )

        prompt = self._join_prompt_tiers(
            stable_prompt,
            self._join_prompt_tiers(
                history_preview,
                self._join_prompt_tiers(current_user_block, dynamic_prompt),
            ),
        )
        source_lengths = self._source_lengths(sections)
        fill_ratio = round(estimated_tokens / hard_limit, 4) if hard_limit else None
        warnings = []
        if soft_limit is not None and estimated_tokens >= soft_limit:
            warning = {
                "warning": "context_soft_limit_reached",
                "estimated_tokens": estimated_tokens,
                "soft_limit_tokens": soft_limit,
                "hard_limit_tokens": hard_limit,
                "max_context_tokens": max_tokens,
                "reserved_output_tokens": self.reserved_output_tokens,
            }
            warnings.append(warning)
            self.logger.warning(
                "[%s] Context soft budget reached: estimated_tokens=%s soft_limit_tokens=%s "
                "hard_limit_tokens=%s source_lengths=%s",
                self.agent_id,
                estimated_tokens,
                soft_limit,
                hard_limit,
                source_lengths,
            )
            warning_text = self._render_preflight_warning(
                warning=warning,
                source_lengths=source_lengths,
            )
            warning_dynamic_prompt = self._build_prompt(
                dynamic_parts + [warning_text],
                final_text=current_request_context,
                suffix_text=provider_prompt_suffix,
            )
            warning_prompt = self._join_prompt_tiers(
                stable_prompt,
                self._join_prompt_tiers(
                    history_preview,
                    self._join_prompt_tiers(current_user_block, warning_dynamic_prompt),
                ),
            )
            warning_estimated_tokens = self._estimate_layered_tokens(
                stable_prompt=stable_prompt,
                history_tokens=history_tokens,
                current_user_block=current_user_block,
                dynamic_prompt=warning_dynamic_prompt,
                direct_media_tokens=direct_media_tokens,
            )
            if hard_limit is None or warning_estimated_tokens <= hard_limit:
                self._append_prompt_section(
                    sections,
                    dynamic_parts,
                    name="context_preflight_warning",
                    text=warning_text,
                    priority=90,
                    pinned=True,
                    source="DefaultContextEngine.preflight_enforcement",
                )
                dynamic_prompt = warning_dynamic_prompt
                prompt = warning_prompt
                source_lengths = self._source_lengths(sections)
                estimated_tokens = warning_estimated_tokens
                fill_ratio = round(estimated_tokens / hard_limit, 4) if hard_limit else None
            else:
                omitted_count += 1
                warnings.append(
                    {
                        "warning": "context_soft_limit_warning_omitted",
                        "reason": "warning_section_would_exceed_hard_limit",
                        "estimated_tokens_with_warning": warning_estimated_tokens,
                    }
                )

        if hard_limit is not None and estimated_tokens > hard_limit:
            source_lengths = self._source_lengths(sections)
            estimated_without_direct_media = max(0, estimated_tokens - direct_media_tokens)
            if estimated_without_direct_media <= hard_limit:
                self.logger.warning(
                    "[%s] Estimated context exceeds hard input budget only because of direct media "
                    "estimates; sending request so the provider can decide: estimated_tokens=%s "
                    "estimated_tokens_without_direct_media=%s direct_media_tokens=%s "
                    "hard_limit_tokens=%s max_context_tokens=%s reserved_output_tokens=%s",
                    self.agent_id,
                    estimated_tokens,
                    estimated_without_direct_media,
                    direct_media_tokens,
                    hard_limit,
                    max_tokens,
                    self.reserved_output_tokens,
                )
                warnings.append(
                    {
                        "warning": "context_hard_limit_exceeded_by_media_estimate",
                        "estimated_tokens": estimated_tokens,
                        "estimated_tokens_without_direct_media": estimated_without_direct_media,
                        "direct_media_tokens": direct_media_tokens,
                        "hard_limit_tokens": hard_limit,
                    }
                )
            else:
                message = (
                    "Assembled context exceeds the hard input budget: "
                    f"estimated_tokens={estimated_tokens}, hard_limit_tokens={hard_limit}, "
                    f"max_context_tokens={max_tokens}, reserved_output_tokens={self.reserved_output_tokens}. "
                    "Reduce pinned context, lower retrieved history, or increase llm.context_window_tokens."
                )
                self.logger.error("[%s] %s", self.agent_id, message)
                if self.hard_limit_behavior in {"error", "recover_then_error"}:
                    raise ContextBudgetExceededError(
                        message,
                        estimated_tokens=estimated_tokens,
                        hard_limit_tokens=hard_limit,
                        max_context_tokens=max_tokens,
                        reserved_output_tokens=self.reserved_output_tokens,
                        source_lengths=source_lengths,
                    )
                warnings.append(
                    {
                        "warning": "context_hard_limit_exceeded",
                        "estimated_tokens": estimated_tokens,
                        "hard_limit_tokens": hard_limit,
                        "hard_limit_behavior": self.hard_limit_behavior,
                    }
                )

        assembly_token = uuid.uuid4().hex
        context_epoch_id = (
            effective_epoch.get("context_epoch_id")
            if isinstance(effective_epoch, Mapping)
            else None
        )
        recovery_attempt = int(request.recovery_attempt or 0)
        sorted_degraded = sorted(degraded_sections)
        manifest = build_context_manifest(
            assembly_token=assembly_token,
            context_epoch_id=context_epoch_id,
            recovery_attempt=recovery_attempt,
            sections=sections,
            estimated_total_tokens=estimated_tokens,
            max_context_tokens=max_tokens,
            soft_limit_tokens=soft_limit,
            hard_limit_tokens=hard_limit,
            stable_block_tokens=(
                count_text_tokens(self.model, stable_prompt) if stable_prompt else 0
            ),
            dynamic_block_tokens=(
                count_text_tokens(self.model, dynamic_prompt) if dynamic_prompt else 0
            ),
            omitted_count=omitted_count,
            degraded_sections=sorted_degraded,
            offloaded_count=0,
            interaction_class=profile.interaction_class.value,
            domain_profile=profile.domain_profile.value,
            disable_cache_for_run=policy.disable_cache_for_run,
        )
        assembly = AssembledContext(
            sections=sections,
            prompt=prompt,
            char_count=len(prompt) + len(self.system_prompt),
            estimated_tokens=estimated_tokens,
            source_lengths=source_lengths,
            warnings=warnings,
            max_context_tokens=max_tokens,
            soft_limit_tokens=soft_limit,
            hard_limit_tokens=hard_limit,
            reserved_output_tokens=self.reserved_output_tokens,
            context_fill_ratio=fill_ratio,
            context_epoch_id=context_epoch_id,
            recovery_attempt=recovery_attempt,
            degraded_sections=sorted_degraded,
            assembly_token=assembly_token,
            stable_prompt=stable_prompt,
            dynamic_prompt=dynamic_prompt,
            history_messages=history_messages,
            visible_history_task_ids=visible_history_task_ids,
            current_user_block=current_user_block,
            layer2_snapshot_sha256=layer2_snapshot_sha256,
            layer2_snapshot_revision=layer2_snapshot_revision,
            layer2_delta_rev=layer2_delta_rev,
            layer2_deltas_text=layer2_deltas_text,
            working_brief_text=working_brief_text,
            research_sources_brief_text=research_sources_brief_text,
            ambient_live_efforts_text=ambient_live_efforts_text,
            referenced_thread_cards_text=referenced_thread_cards_text,
            interaction_class=profile.interaction_class.value,
            domain_profile=profile.domain_profile.value,
            disable_cache_for_run=policy.disable_cache_for_run,
            effective_conversation_id=conversation_id,
            manifest=manifest,
        )
        for plugin in self.plugins:
            hook = getattr(plugin, "assemble", None)
            if not callable(hook):
                continue
            try:
                plugin_result = hook(request, assembly)
            except Exception as exc:
                self.logger.warning("[%s] Context plugin assemble hook failed: %s", self.agent_id, exc)
                continue
            if plugin_result is not None:
                assembly = plugin_result
        # C07 + C21: Advance the team-view digest cursor only after assembly succeeds, and
        # remember the rendered digest for this turn so provider-overflow retries keep it.
        if team_view_commit is not None:
            team_view_commit()
        if "team_view_context" not in degraded_sections and team_view_text and team_view_has_turn_key:
            with self._team_view_retry_lock:
                self._team_view_retry_cache[team_view_turn_key] = team_view_text
                self._team_view_retry_cache.move_to_end(team_view_turn_key)
                while len(self._team_view_retry_cache) > 64:
                    self._team_view_retry_cache.popitem(last=False)
        with self._ledger_commit_lock:
            self._pending_ledger_commits[assembly_token] = work_ledger_commit
            self._pending_ledger_commits.move_to_end(assembly_token)
            while len(self._pending_ledger_commits) > 64:
                self._pending_ledger_commits.popitem(last=False)
            self._pending_changed_records_commits[assembly_token] = changed_records_commit
            self._pending_changed_records_commits.move_to_end(assembly_token)
            while len(self._pending_changed_records_commits) > 64:
                self._pending_changed_records_commits.popitem(last=False)
            self._pending_shared_work_commits[assembly_token] = shared_work_commit
            self._pending_shared_work_commits.move_to_end(assembly_token)
            while len(self._pending_shared_work_commits) > 64:
                self._pending_shared_work_commits.popitem(last=False)
        return assembly

    def compact(
        self,
        reason: ContextCompactionReason,
        request: ContextAssemblyRequest | None = None,
    ) -> CompactionResult | None:
        for plugin in self.plugins:
            hook = getattr(plugin, "compact", None)
            if not callable(hook):
                continue
            try:
                result = hook(reason, request)
            except Exception as exc:
                self.logger.warning("[%s] Context plugin compact hook failed: %s", self.agent_id, exc)
                continue
            if result is not None:
                return result
        if self.conversation_store is None or self.conversation_compactor is None or request is None:
            return None
        if self._is_memory_review_task(request.incoming_meta):
            return None
        verified_person = self.adapters.verified_person_of(request.identity_meta)
        _profile, policy = self._resolve_turn_profile_and_policy(
            request,
            is_memory_review_task=False,
            verified_person=verified_person,
        )
        if not policy.include_conversation_history:
            return None
        conversation_id = getattr(request.incoming_meta, "conversation_id", None)
        if not conversation_id:
            return None
        return self.conversation_compactor.compact_if_needed(
            store=self.conversation_store,
            conversation_id=conversation_id,
            latest_request_text=getattr(request.incoming_content, "problem_statement", "") or "",
            exclude_task_id=getattr(request.incoming_content, "task_id", None),
            force=(reason == ContextCompactionReason.OVERFLOW_RECOVERY),
            trigger=str(reason),
        )

    def after_turn(self, request: TurnFinalizationRequest) -> None:
        if self.memory_plugin_manager is not None:
            self.memory_plugin_manager.after_turn(request)
            self.memory_plugin_manager.enqueue_review_jobs(request)
        self._notify_plugins("after_turn", request)

    def post_invocation(
        self,
        request: ContextAssemblyRequest,
        assembly: AssembledContext,
        **kwargs: Any,
    ) -> None:
        token = getattr(assembly, "assembly_token", "") or ""
        with self._ledger_commit_lock:
            pending_commit = self._pending_ledger_commits.pop(token, None) if token else None
            pending_changed_records = self._pending_changed_records_commits.pop(token, None) if token else None
            pending_shared_work = self._pending_shared_work_commits.pop(token, None) if token else None
        if pending_commit is not None and kwargs.get("error") is None:
            try:
                pending_commit()
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to advance WorkLedger digest cursor after turn completion. "
                    "event=work_ledger_digest_cursor_commit_failed error=%s",
                    self.agent_id,
                    exc,
                )
        if pending_changed_records is not None and kwargs.get("error") is None:
            try:
                pending_changed_records()
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to advance changed-records noticed cursor after turn completion. "
                    "event=changed_records_cursor_commit_failed error=%s",
                    self.agent_id,
                    exc,
                )
        if pending_shared_work is not None and kwargs.get("error") is None:
            try:
                pending_shared_work()
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to commit shared-work reminder state after turn completion. "
                    "event=shared_work_context_commit_failed error=%s",
                    self.agent_id,
                    exc,
                )
        manifest = getattr(assembly, "manifest", None)
        if manifest is not None:
            explicit_offloaded = kwargs.get("offloaded_count")
            offloaded_count = (
                int(explicit_offloaded)
                if explicit_offloaded is not None
                else count_offloaded_tool_events(kwargs.get("invocation_state"))
            )
            updated_manifest = update_context_manifest_offloaded(
                manifest,
                offloaded_count=offloaded_count,
            )
            assembly.manifest = updated_manifest
            log_context_manifest(
                updated_manifest,
                agent_id=self.agent_id,
                logger_=self.logger,
            )
        self._notify_plugins("post_invocation", request, assembly, **kwargs)

    def build_inner_loop_conversation_manager(
        self, storage: WorkspaceArtifactStorageHandle
    ) -> ConversationManager | None:
        """The inner-loop manager, saving results in ``storage`` (the per-call offloader's)."""

        if not self.inner_loop_context.get("enabled", True):
            return None
        return FILTERED_TOOL_RESULT_CONTEXT_PORT.require().create_filtered_tool_result_manager(
            config=self.inner_loop_context,
            storage=storage,
            logger_=self.logger,
            model=self.model,
            workload_profile=self.workload_profile,
        )

    def _post_history_reserves(self) -> tuple[int, int]:
        """Return (working_brief_budget, notices_and_warning_reserve) reserved ahead of history projection."""
        hard_limit = self._hard_limit_tokens()
        if not hard_limit:
            return DEFAULT_WORKING_BRIEF_MAX_TOKENS, 450
        soft_limit = max(1, int(hard_limit * self.soft_context_ratio))
        brief_budget = min(DEFAULT_WORKING_BRIEF_MAX_TOKENS, max(120, int(soft_limit * 0.15)))
        notice_reserve = min(550, max(80, int(soft_limit * 0.10)))
        return brief_budget, notice_reserve

    def _stable_history_budget(
        self,
        *,
        sections: list[ContextSection],
        post_history_reserve: int = 0,
    ) -> int | None:
        """Fixed Layer-3 history budget derived below soft_limit so variable Layer-5 sections never oscillate history."""
        hard_limit = self._hard_limit_tokens()
        if not hard_limit:
            return None
        soft_limit = max(1, int(hard_limit * self.soft_context_ratio))
        fixed_prefix_tokens = sum(section.estimated_tokens for section in sections)
        fixed_dynamic_reserve = min(4096, max(256, int(soft_limit * 0.25)))
        return max(0, soft_limit - fixed_prefix_tokens - max(0, int(post_history_reserve)) - fixed_dynamic_reserve)

    def _available_thread_tokens(
        self,
        *,
        sections: list[ContextSection],
        incoming_message_summary: str,
        pending_pinned_texts: list[str],
        extra_reserved_tokens: int = 0,
    ) -> int | None:
        max_tokens = self._window()
        if not max_tokens:
            return None
        hard_limit = self._hard_limit_tokens()
        if not hard_limit:
            return None
        soft_limit = max(1, int(hard_limit * self.soft_context_ratio))
        reserved = self.estimate_tokens(incoming_message_summary)
        reserved += sum(section.estimated_tokens for section in sections)
        reserved += sum(self.estimate_tokens(text) for text in pending_pinned_texts if text)
        reserved += max(0, int(extra_reserved_tokens))
        return max(0, soft_limit - reserved)

    def _conversation_attachments_context(self, request: ContextAssemblyRequest, degraded_sections: set[str]) -> str:
        """The list of earlier files the request's task may use (``conversation_attachments.inventory_text``).

        Read for the task the runtime runs (``execution_task_id``), with the
        conversation and person recorded at its admission, so the list follows
        the same rules as opening a file by id; a plan step or isolated
        recovery task reads it through the request it runs for
        (``TaskAttachments.for_task``). Files the current request lists
        itself are left out. Empty when overflow recovery drops the section
        (only when an operator names it in ``degrade_sections``).
        """

        if CONVERSATION_ATTACHMENTS_SECTION in degraded_sections:
            return ""
        task_id = request.execution_task_id
        task_info = self.task_manager.get_task_info(task_id) if task_id else None
        if task_info is None:
            self.logger.warning(
                "[%s] The task being prompted has no record, so its earlier files are not listed. "
                "event=conversation_attachments_task_missing task_id=%s",
                self.agent_id,
                task_id or "-",
            )
            return ""
        listed_now = list(getattr(request.incoming_content, "attachments", None) or [])
        return CONVERSATION_ATTACHMENTS_PORT.require().task_attachments_inventory(
            self.task_manager,
            task_info,
            self.conversation_store,
            is_team_lead=self.is_team_lead,
            exclude_ids=[attachment.attachment_id for attachment in listed_now[:CURRENT_REQUEST_ATTACHMENT_LIMIT]],
        )

    def _hydrate_memory_tiers(
        self,
        *,
        request: ContextAssemblyRequest,
        incoming_task: Optional[Task],
        is_focused: bool,
        degraded_sections: set[str],
        skip_pinned_banks: bool = False,
        skip_knowledge_recall: bool = False,
        allow_coremem: bool = True,
        allow_usermem: bool = True,
    ) -> tuple[list[ContextSection], list[ContextSection]]:
        """Split hydrated memory sections by each plugin's declared volatility tier."""

        if incoming_task is None or is_focused or self.memory_plugin_manager is None:
            return [], []
        stable_sections: list[ContextSection] = []
        turn_sections: list[ContextSection] = []
        if callable(getattr(self.memory_plugin_manager, "build_context", None)):
            hydrated_sections = self.memory_plugin_manager.hydrate(
                request,
                allow_personal_memory=allow_usermem,
            )
        else:
            hydrated_sections = self.memory_plugin_manager.hydrate(request)
        for memory_section in hydrated_sections:
            if skip_pinned_banks and memory_section.plugin_id in {COREMEM_BANK, USERMEM_BANK}:
                continue
            if not allow_coremem and memory_section.plugin_id == COREMEM_BANK:
                continue
            if not allow_usermem and memory_section.plugin_id in {USERMEM_BANK, "domain_topic_recall"}:
                continue
            if skip_knowledge_recall and memory_section.plugin_id == "knowledge_recall":
                continue
            if memory_section.degradable and (
                memory_section.name in degraded_sections
                or (memory_section.plugin_id and memory_section.plugin_id in degraded_sections)
            ):
                continue
            if getattr(memory_section, "volatility", "turn") == "stable":
                stable_sections.append(memory_section)
            else:
                turn_sections.append(memory_section)
        return stable_sections, turn_sections

    def _reconcile_frozen_layer2(
        self,
        *,
        request: ContextAssemblyRequest,
        conversation_id: Optional[str],
        latest_epoch: Optional[Mapping[str, Any]],
        verified_person: Optional[str],
        static_sections: Mapping[str, str],
        is_top_level: bool,
        is_focused: bool,
        degraded_sections: set[str],
        allow_coremem: bool = True,
        allow_usermem: bool = True,
        allow_kb_catalog: bool = True,
    ) -> tuple[Any, Optional[Mapping[str, Any]], list[ContextSection], bool]:
        """Reconcile Layer-2 static sections, pinned memory banks, and KB catalog via Layer2SnapshotManager."""

        mpm = self.memory_plugin_manager
        pinned_repo = getattr(mpm, "pinned_memory_repository", None)
        knowledge_repo = getattr(mpm, "knowledge_repository", None)
        mem_cfg = getattr(mpm, "config", None) or {}
        team_id = self.team_id or getattr(mpm, "team_id", None)
        core_cfg = mem_cfg.get(COREMEM_BANK) or {}
        user_cfg = mem_cfg.get(USERMEM_BANK) or {}
        core_enabled = bool(allow_coremem) and bool(core_cfg.get("enabled", True)) and bool(core_cfg.get("hydrate_into_context", True))
        user_enabled = bool(allow_usermem) and bool(user_cfg.get("enabled", True)) and bool(user_cfg.get("hydrate_into_context", True))
        kb_catalog_config_enabled = bool(
            allow_kb_catalog
            and self.knowledge_catalog_config.enabled
            and team_id
            and knowledge_repo is not None
            and callable(getattr(knowledge_repo, "count_catalog_topics", None))
            and callable(getattr(knowledge_repo, "list_catalog_entries", None))
        )
        kb_catalog_eligible = bool(
            kb_catalog_config_enabled
            and "kb_catalog" not in degraded_sections
            and "knowledge_recall" not in degraded_sections
        )
        kb_catalog_disabled_by_config = not kb_catalog_config_enabled
        warnings: list[ContextSection] = []
        warned_banks: set[str] = set()
        kb_catalog_loaded = False

        def _load_memory_banks() -> tuple[list[Any], list[Any], dict[str, BankReadStatus]]:
            now_utc = datetime.now(timezone.utc).isoformat()
            core_rows: list[Any] = []
            user_rows: list[Any] = []
            status: dict[str, BankReadStatus] = {}

            if core_enabled and team_id and COREMEM_BANK not in degraded_sections and pinned_repo is not None:
                try:
                    core_rows = list(pinned_repo.list_coremem(team_id=team_id, now_utc=now_utc) or [])
                    status[COREMEM_BANK] = "loaded"
                except Exception as exc:
                    status[COREMEM_BANK] = "error"
                    self.logger.warning(
                        "[%s] Failed to load coremem for Layer-2 snapshot reconciliation. "
                        "event=layer2_coremem_load_failed error=%s",
                        self.agent_id,
                        exc,
                    )
                    if COREMEM_BANK not in warned_banks:
                        warned_banks.add(COREMEM_BANK)
                        warnings.append(
                            self._section(
                                name="coremem_hydration_warning",
                                text="Memory hydration warning: coremem could not be loaded for this turn.",
                                priority=34,
                                pinned=True,
                                source="DefaultContextEngine._reconcile_frozen_layer2",
                            )
                        )
            else:
                status[COREMEM_BANK] = "skipped"

            if (
                user_enabled
                and verified_person
                and USERMEM_BANK not in degraded_sections
                and pinned_repo is not None
            ):
                try:
                    user_rows = list(
                        pinned_repo.list_usermem(canonical_user_id=verified_person, now_utc=now_utc) or []
                    )
                    status[USERMEM_BANK] = "loaded"
                except Exception as exc:
                    status[USERMEM_BANK] = "error"
                    self.logger.warning(
                        "[%s] Failed to load usermem for Layer-2 snapshot reconciliation. "
                        "event=layer2_usermem_load_failed error=%s",
                        self.agent_id,
                        exc,
                    )
                    if USERMEM_BANK not in warned_banks:
                        warned_banks.add(USERMEM_BANK)
                        warnings.append(
                            self._section(
                                name="usermem_hydration_warning",
                                text="Memory hydration warning: usermem could not be loaded for this turn.",
                                priority=36,
                                pinned=True,
                                source="DefaultContextEngine._reconcile_frozen_layer2",
                            )
                        )
            else:
                status[USERMEM_BANK] = "skipped"

            return core_rows, user_rows, status

        def _load_kb_catalog() -> tuple[Optional[dict[str, Any]], BankReadStatus]:
            nonlocal kb_catalog_loaded
            if not kb_catalog_eligible:
                return None, "skipped"
            try:
                catalog_doc = load_knowledge_catalog_snapshot(
                    knowledge_repository=knowledge_repo,
                    team_id=str(team_id),
                    verified_person=verified_person,
                    config=self.knowledge_catalog_config,
                    context_window_tokens=self._window(),
                    estimate_tokens_fn=self.estimate_tokens,
                )
                kb_catalog_loaded = True
                return catalog_doc, "loaded"
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to load Knowledge Catalog for Layer-2 snapshot reconciliation. "
                    "event=layer2_kb_catalog_load_failed error=%s",
                    self.agent_id,
                    exc,
                )
                if "kb_catalog" not in warned_banks:
                    warned_banks.add("kb_catalog")
                    warnings.append(
                        self._section(
                            name="kb_catalog_hydration_warning",
                            text="Knowledge catalog warning: the knowledge catalog could not be loaded for this turn.",
                            priority=37,
                            pinned=False,
                            source="DefaultContextEngine._reconcile_frozen_layer2",
                        )
                    )
                return None, "error"

        check_removed_kb_pages = None
        status_fn = (
            getattr(knowledge_repo, "get_pages_status_by_ids", None)
            if kb_catalog_eligible
            else None
        )
        if callable(status_fn):
            def _check_removed(page_ids: Sequence[str]) -> Mapping[str, tuple[str, str, str]]:
                raw_statuses = status_fn(
                    team_id=str(team_id),
                    page_ids=page_ids,
                )
                return {
                    str(pid): (str(info[0]), str(info[1]), str(info[2]))
                    for pid, info in dict(raw_statuses).items()
                }

            check_removed_kb_pages = _check_removed

        dream_repo = self.dream_topic_repository
        dream_map_eligible = bool(
            self.is_team_lead
            and allow_usermem
            and verified_person
            and team_id
            and dream_repo is not None
            and self.dream_topic_map_config.enabled
            and "dream_topic_map" not in degraded_sections
        )

        def _load_dream_topic_map(
            pinned_topic_ids: Sequence[str] = (),
        ) -> tuple[Optional[dict[str, Any]], BankReadStatus]:
            if not dream_map_eligible:
                return None, "skipped"
            try:
                map_doc = load_dream_topic_map_snapshot(
                    dream_repository=dream_repo,
                    team_id=str(team_id),
                    verified_person=verified_person,
                    config=self.dream_topic_map_config,
                    pinned_topic_ids=pinned_topic_ids,
                    estimate_tokens_fn=self.estimate_tokens,
                )
                return map_doc, "loaded"
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to load Dream Active Topic Map for Layer-2 snapshot reconciliation. "
                    "event=layer2_dream_topic_map_load_failed error=%s",
                    self.agent_id,
                    exc,
                )
                return None, "error"

        check_removed_dream_topics = None
        dream_status_fn = (
            getattr(dream_repo, "get_topic_statuses", None)
            if dream_map_eligible
            else None
        )
        if callable(dream_status_fn):
            def _check_removed_dream(topic_ids: Sequence[str]) -> Mapping[str, tuple[str, bool]]:
                raw_statuses = dream_status_fn(
                    team_id=str(team_id),
                    owner_scope_key=str(verified_person),
                    topic_ids=topic_ids,
                )
                return {
                    str(tid): (str(info[0]), bool(info[1]))
                    for tid, info in dict(raw_statuses).items()
                }

            check_removed_dream_topics = _check_removed_dream

        require_coremem = bool(core_enabled and team_id and pinned_repo is not None)
        require_usermem = bool(user_enabled and pinned_repo is not None)

        reconciled = self.layer2_snapshot_manager.reconcile(
            store=self.conversation_store,
            conversation_id=conversation_id,
            latest_epoch=latest_epoch,
            agent_type=self.named_agent_type,
            owner_canonical_user_id=verified_person,
            request_timezone=getattr(request.incoming_meta, "request_timezone", None),
            sections=static_sections,
            load_memory_banks=_load_memory_banks,
            load_kb_catalog=_load_kb_catalog if kb_catalog_eligible else None,
            check_removed_kb_pages=check_removed_kb_pages,
            kb_catalog_disabled=kb_catalog_disabled_by_config,
            load_dream_topic_map=_load_dream_topic_map if dream_map_eligible else None,
            check_removed_dream_topics=check_removed_dream_topics,
            require_coremem=require_coremem,
            require_usermem=require_usermem,
            min_summary_chars=fact_summary_min_chars(mem_cfg),
            context_window_tokens=self._window(),
            is_top_level=is_top_level,
            is_focused=is_focused,
            degraded_sections=sorted(degraded_sections),
        )
        # Skip duplicate volatile knowledge_recall whenever the frozen snapshot
        # already renders the KB catalog (including on overflow-degraded turns
        # where an unrelated section was degraded and the stored snapshot was reused).
        kb_catalog_active = kb_catalog_loaded or (
            not kb_catalog_disabled_by_config
            and kb_catalog_eligible
            and isinstance((reconciled.snapshot_doc or {}).get("kb_catalog"), Mapping)
        )
        refreshed_epoch = latest_epoch
        if (
            reconciled.persisted
            and reconciled.context_epoch_id
            and (
                not isinstance(latest_epoch, Mapping)
                or latest_epoch.get("context_epoch_id") != reconciled.context_epoch_id
            )
            and self.conversation_store is not None
            and callable(getattr(self.conversation_store, "get_context_epoch", None))
        ):
            try:
                fetched = self.conversation_store.get_context_epoch(reconciled.context_epoch_id)
                if isinstance(fetched, Mapping):
                    refreshed_epoch = fetched
            except Exception as exc:
                self.logger.warning(
                    "[%s] Failed to reload reconciled context epoch %s; using previous epoch row. error=%s",
                    self.agent_id,
                    reconciled.context_epoch_id,
                    exc,
                )
        return reconciled, refreshed_epoch, warnings, kb_catalog_active

    @staticmethod
    def _extract_text_and_commit(raw: Any) -> tuple[str, Optional[Callable[[], None]]]:
        if isinstance(raw, str):
            return raw, None
        if raw is None:
            return "", None
        text = str(getattr(raw, "text", "") or "")
        maybe_commit = getattr(raw, "commit", None)
        return text, (maybe_commit if callable(maybe_commit) else None)

    def _collect_team_view_context(
        self,
        request: ContextAssemblyRequest,
        degraded_sections: set[str],
    ) -> tuple[str, Optional[Callable[[], None]], tuple[Optional[str], Optional[str], Optional[str]], bool]:
        turn_key = (
            request.execution_task_id,
            getattr(request.incoming_header, "message_id", None),
            getattr(request.incoming_meta, "correlation_id", None),
        )
        has_turn_key = any(part is not None for part in turn_key)
        if "team_view_context" in degraded_sections:
            return "", None, turn_key, has_turn_key
        if int(request.recovery_attempt or 0) > 0 and has_turn_key:
            with self._team_view_retry_lock:
                cached_retry_digest = self._team_view_retry_cache.get(turn_key)
            if cached_retry_digest is not None:
                return cached_retry_digest, None, turn_key, has_turn_key
        text, commit = self._extract_text_and_commit(self.adapters.build_team_view_context(request.identity_meta))
        return text, commit, turn_key, has_turn_key

    def _tool_setup_context(self, request: ContextAssemblyRequest, degraded_sections: set[str]) -> str:
        """TeamLead's line of the person's known tool setup states (empty when degraded or for others)."""

        if "tool_setup_context" in degraded_sections:
            return ""
        return self.adapters.build_tool_setup_context(request.incoming_meta)

    def _append_earlier_turn_work(
        self, sections: list[ContextSection], prompt_parts: list[str], text: str
    ) -> None:
        """Pinned: without it a resumed turn starts its task over (turn_work_notes)."""

        self._append_prompt_section(
            sections,
            prompt_parts,
            name="earlier_turn_work",
            text=text,
            priority=66,
            pinned=True,
            source="TaskManager.render_earlier_turn_work_markdown",
        )

    def _append_prompt_section(
        self,
        sections: list[ContextSection],
        prompt_parts: list[str],
        *,
        name: str,
        text: str,
        priority: int,
        pinned: bool,
        source: str,
        volatility: Literal["stable", "turn"] = "turn",
    ) -> None:
        if not text:
            return
        sections.append(
            self._section(
                name=name,
                text=text,
                priority=priority,
                pinned=pinned,
                source=source,
                volatility=volatility,
            )
        )
        prompt_parts.append(text)

    def _section(
        self,
        *,
        name: str,
        text: str,
        priority: int,
        pinned: bool,
        source: str,
        volatility: Literal["stable", "turn"] = "turn",
    ) -> ContextSection:
        return ContextSection(
            name=name,
            text=text,
            priority=priority,
            pinned=pinned,
            source=source,
            char_count=len(text or ""),
            estimated_tokens=self.estimate_tokens(text),
            volatility=volatility,
        )

    def _resolve_verified_sender_line(
        self,
        request: ContextAssemblyRequest,
        *,
        meta_override: Optional[MessageMeta] = None,
    ) -> str:
        effective_meta = meta_override if meta_override is not None else request.incoming_meta
        custom_line = self.adapters.build_verified_sender_line(
            request.incoming_content,
            request.incoming_header,
            effective_meta,
            request.execution_task_id,
        )
        if custom_line:
            return custom_line
        verified_person_id = self.adapters.verified_person_of(request.identity_meta)
        return render_verified_sender_line(
            resolve_verified_sender(
                content=request.incoming_content,
                header=request.incoming_header,
                meta=effective_meta,
                receiver_agent_id=self.agent_id,
                receiver_is_lead=self.is_team_lead,
                verified_person_id=verified_person_id,
                task_id=request.execution_task_id,
            )
        )

    def _render_incoming_message_context(
        self,
        request: ContextAssemblyRequest,
        *,
        verified_sender_line: Optional[str] = None,
        meta_override: Optional[MessageMeta] = None,
    ) -> str:
        resolved_line = (
            verified_sender_line
            if verified_sender_line is not None
            else self._resolve_verified_sender_line(request)
        )
        ledger = None
        root_tid = None
        meta = request.incoming_meta
        if meta is not None and getattr(meta, "manager_escalation", None) is not None:
            store = getattr(self.task_manager, "runtime_state_store", None)
            team_id = getattr(self, "team_id", None) or getattr(self.task_manager, "team_id", None)
            agent_id = getattr(self, "agent_id", None) or getattr(self.task_manager, "agent_id", None)
            if (
                store is not None
                and hasattr(store, "apply_work_ledger_changes")
                and isinstance(team_id, str)
                and team_id.strip()
                and isinstance(agent_id, str)
                and agent_id.strip()
            ):
                from custom_agents._ports import WORK_LEDGER_FACTORY_PORT

                ledger = WORK_LEDGER_FACTORY_PORT.require().create_work_ledger(
                    repository=store,
                    team_id=team_id.strip(),
                    owner_agent_id=agent_id.strip(),
                )
            if self.task_manager is not None and request.execution_task_id:
                ops_coord = getattr(self.task_manager, "runtime_operations_coordinator", None)
                if ops_coord is None:
                    self.logger.warning(
                        "TaskManager is missing runtime_operations_coordinator while resolving root_task_id; using task_id. "
                        "event=context_engine_missing_runtime_operations_coordinator task_id=%s",
                        request.execution_task_id,
                    )
                else:
                    try:
                        candidate = ops_coord.resolve_root_task_id(request.execution_task_id)
                        if isinstance(candidate, str) and candidate.strip():
                            root_tid = candidate.strip()
                    except Exception:
                        root_tid = None
        return render_incoming_message_summary(
            content=request.incoming_content,
            header=request.incoming_header,
            meta=meta_override if meta_override is not None else request.incoming_meta,
            verified_sender_line=resolved_line,
            work_ledger=ledger,
            root_task_id=root_tid,
        )

    def _render_task_runtime_timing_context(self, request: ContextAssemblyRequest) -> str:
        config = self.task_runtime_timing
        if config.get("enabled", True) is False:
            return ""
        if not isinstance(request.incoming_content, Task):
            return ""
        renderer = getattr(self.task_manager, "render_task_runtime_timing_markdown", None)
        if not callable(renderer):
            return ""
        return renderer(
            request.incoming_content.task_id,
            include_message_created_at=bool(config.get("include_message_created_at", True)),
            include_handled_at=bool(config.get("include_handled_at", True)),
            include_processing_started_at=bool(config.get("include_processing_started_at", True)),
            include_processing_finished_at=bool(config.get("include_processing_finished_at", False)),
        )

    def _load_latest_context_epoch(self, conversation_id: Optional[str]) -> Optional[dict[str, Any]]:
        if not conversation_id or self.conversation_store is None:
            return None
        getter = getattr(self.conversation_store, "get_latest_context_epoch", None)
        if not callable(getter):
            return None
        try:
            epoch = getter(conversation_id)
        except Exception as exc:
            self.logger.warning(
                "[%s] Failed to load latest context epoch for conversation %s; continuing without epoch. error=%s",
                self.agent_id,
                conversation_id,
                exc,
            )
            return None
        return epoch if isinstance(epoch, dict) else None

    def _active_model(self) -> Any:
        override = self.turn_model() if self.turn_model is not None else None
        return override if override is not None else self.model

    def _estimate_direct_media_tokens(self, blocks: Sequence[Mapping[str, Any]]) -> int:
        if not blocks:
            return 0
        messages = [{"role": "user", "content": list(blocks)}]
        model = self._active_model()
        if callable(getattr(model, "count_tokens", None)):
            return count_message_tokens(model, messages)
        text_tokens = sum(
            estimate_tokens(b["text"]) for b in blocks if isinstance(b, Mapping) and isinstance(b.get("text"), str)
        )
        return text_tokens + estimate_messages_media_tokens(messages, model=model)

    @staticmethod
    def _direct_media_section_tokens(sections: Sequence[ContextSection]) -> int:
        return sum(s.estimated_tokens for s in sections if s.name == "direct_media_attachments")

    def _estimate_layered_tokens(
        self,
        *,
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_prompt: str,
        direct_media_tokens: int = 0,
    ) -> int:
        total = self.estimate_tokens(self.system_prompt) if self.system_prompt else 0
        if stable_prompt:
            total += self.estimate_tokens(stable_prompt)
        total += max(0, int(history_tokens or 0))
        if current_user_block:
            total += self.estimate_tokens(current_user_block)
        if dynamic_prompt:
            total += self.estimate_tokens(dynamic_prompt)
        total += max(0, int(direct_media_tokens or 0))
        return total

    def _build_prompt(
        self,
        prompt_parts: list[str],
        *,
        final_text: str = "",
        suffix_text: str = "",
    ) -> str:
        parts = [part for part in prompt_parts if part]
        if final_text:
            parts.append(final_text)
        if suffix_text:
            parts.append(suffix_text)
        return "\n\n".join(parts)

    @staticmethod
    def _join_prompt_tiers(stable_prompt: str, dynamic_prompt: str) -> str:
        return "\n\n".join(part for part in (stable_prompt, dynamic_prompt) if part)

    def _estimate_prompt_tokens(self, prompt: str) -> int:
        return self.estimate_tokens(prompt) + self.estimate_tokens(self.system_prompt)

    def _build_coding_workspace_block(
        self,
        *,
        request: ContextAssemblyRequest,
        incoming_task: Any,
        verified_person: Optional[str],
        coding_budget: int,
    ) -> str:
        """Build the Layer-4 coding workspace block defensively so corrupt workspace state never aborts assembly."""
        try:
            active_tid = request.execution_task_id or incoming_task.task_id
            active_task_obj = (
                self.task_manager.get_task(active_tid)
                if active_tid and callable(getattr(self.task_manager, "get_task", None))
                else incoming_task
            )
            coding_state = build_coding_workspace_state(
                scope=workspace_scope(self.workspace_dir, verified_person),
                task=active_task_obj or incoming_task,
                logger=self.logger,
            )
            coding_block, _ = render_coding_workspace_brief(
                coding_state,
                max_tokens=coding_budget,
                estimate_tokens_fn=self.estimate_tokens,
            )
            return coding_block
        except Exception as exc:  # noqa: BLE001 - optional Layer-4 brief must never crash context assembly
            self.logger.warning(
                "Failed to build Layer-4 coding workspace brief; omitting coding block for this turn. "
                "event=coding_brief_build_failed agent_id=%s task_id=%s error=%s",
                self.agent_id,
                getattr(incoming_task, "task_id", None),
                exc,
            )
            return ""

    def _attach_layer4_working_brief(
        self,
        *,
        request: ContextAssemblyRequest,
        incoming_task: Any,
        conversation_id: Optional[str],
        verified_person: Optional[str],
        is_top_level_conversation: bool,
        is_memory_review_task: bool,
        effective_epoch: Any,
        post_epoch_terminal_turns: Any,
        reconciled_deltas: Any,
        layer2_snapshot_sha256: Optional[str],
        layer2_delta_rev: int,
        degraded_sections: set[str],
        brief_budget: int,
        hard_limit: Optional[int],
        soft_limit: Optional[int],
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_parts: list[str],
        dynamic_prompt: str,
        estimated_tokens: int,
        brief_dynamic_insert_idx: int,
        brief_section_insert_idx: int,
        current_request_context: str,
        provider_prompt_suffix: str,
        sections: list[ContextSection],
        include_working_brief: bool = True,
        include_coding_brief: Optional[bool] = None,
    ) -> tuple[list[str], str, int, str]:
        """Build and attach the optional Layer-4 Active Working Brief and coding workspace block within budget."""
        warning_headroom = (
            180
            if (
                hard_limit is not None
                and soft_limit is not None
                and estimated_tokens >= soft_limit
            )
            else 0
        )
        base_brief_markdown = ""
        if include_working_brief and is_top_level_conversation and conversation_id and incoming_task is not None:
            effective_brief_budget = brief_budget
            if hard_limit is not None:
                remaining_for_brief = max(0, hard_limit - estimated_tokens - warning_headroom)
                effective_brief_budget = min(brief_budget, remaining_for_brief)
            if hard_limit is None or effective_brief_budget >= 40:
                lineage_key = str(request.execution_task_id or incoming_task.task_id or conversation_id)
                brief_result = self.working_brief_manager.build_and_persist(
                    store=self.conversation_store,
                    lineage_key=lineage_key,
                    owner_agent_id=self.agent_id,
                    task_id=str(incoming_task.task_id or lineage_key),
                    root_task_id=lineage_key,
                    conversation_id=conversation_id,
                    team_id=self.team_id,
                    owner_canonical_user_id=verified_person,
                    latest_epoch=effective_epoch,
                    post_epoch_turns=post_epoch_terminal_turns,
                    current_request_text=str(incoming_task.problem_statement or ""),
                    reconciled_deltas=reconciled_deltas,
                    context_epoch_id=(
                        str(effective_epoch.get("context_epoch_id") or "") or None
                        if isinstance(effective_epoch, Mapping)
                        else None
                    ),
                    base_snapshot_sha256=layer2_snapshot_sha256,
                    delta_rev=layer2_delta_rev,
                    saved_outputs=getattr(getattr(self.history_projector, "config", None), "saved_outputs", None),
                    max_tokens=effective_brief_budget,
                )
                if brief_result.emitted and brief_result.markdown:
                    base_brief_markdown = brief_result.markdown

        brief_markdown = base_brief_markdown
        brief_source = "WorkingBriefManager.build_and_persist"
        coding_enabled = (
            bool(include_coding_brief)
            if include_coding_brief is not None
            else self.workload_profile == "coding"
        )
        if (
            coding_enabled
            and incoming_task is not None
            and not is_memory_review_task
            and "coding_workspace_brief" not in degraded_sections
        ):
            coding_budget = min(240, brief_budget)
            if hard_limit is not None:
                existing_brief_tokens = self.estimate_tokens(base_brief_markdown) if base_brief_markdown else 0
                wrapper_tokens = 12
                remaining_for_coding = max(
                    0,
                    hard_limit - estimated_tokens - warning_headroom - existing_brief_tokens - wrapper_tokens,
                )
                coding_budget = min(coding_budget, remaining_for_coding)
            if hard_limit is None or coding_budget >= 60:
                coding_block = self._build_coding_workspace_block(
                    request=request,
                    incoming_task=incoming_task,
                    verified_person=verified_person,
                    coding_budget=coding_budget,
                )
                if coding_block:
                    if base_brief_markdown:
                        brief_markdown = f"{base_brief_markdown}\n{coding_block}"
                        brief_source = "WorkingBriefManager.build_and_persist+CodingWorkspaceBrief"
                    else:
                        brief_markdown = f"[Active Working Brief]\n{coding_block}"
                        brief_source = "CodingWorkspaceBrief"

        working_brief_text = ""
        if brief_markdown:
            brief_candidates: list[tuple[str, str]] = [(brief_markdown, brief_source)]
            if base_brief_markdown and brief_markdown != base_brief_markdown:
                brief_candidates.append((base_brief_markdown, "WorkingBriefManager.build_and_persist"))
            reserve_warning = 180 if (hard_limit is not None and soft_limit is not None) else 0
            for chosen_brief, chosen_source in brief_candidates:
                candidate_dynamic_parts = [
                    *dynamic_parts[:brief_dynamic_insert_idx],
                    chosen_brief,
                    *dynamic_parts[brief_dynamic_insert_idx:],
                ]
                candidate_dynamic_prompt = self._build_prompt(
                    candidate_dynamic_parts,
                    final_text=current_request_context,
                    suffix_text=provider_prompt_suffix,
                )
                candidate_estimated = self._estimate_layered_tokens(
                    stable_prompt=stable_prompt,
                    history_tokens=history_tokens,
                    current_user_block=current_user_block,
                    dynamic_prompt=candidate_dynamic_prompt,
                    direct_media_tokens=self._direct_media_section_tokens(sections),
                )
                effective_brief_ceiling = hard_limit
                if (
                    effective_brief_ceiling is not None
                    and soft_limit is not None
                    and candidate_estimated >= soft_limit
                ):
                    effective_brief_ceiling = effective_brief_ceiling - reserve_warning
                if effective_brief_ceiling is None or candidate_estimated <= effective_brief_ceiling:
                    dynamic_parts = candidate_dynamic_parts
                    dynamic_prompt = candidate_dynamic_prompt
                    estimated_tokens = candidate_estimated
                    working_brief_text = chosen_brief
                    sections.insert(
                        brief_section_insert_idx,
                        self._section(
                            name="active_working_brief",
                            text=working_brief_text,
                            priority=76,
                            pinned=True,
                            source=chosen_source,
                        ),
                    )
                    break

        return dynamic_parts, dynamic_prompt, estimated_tokens, working_brief_text

    def _attach_layer4_research_brief(
        self,
        *,
        request: ContextAssemblyRequest,
        incoming_task: Any,
        verified_person: Optional[str],
        is_memory_review_task: bool,
        degraded_sections: set[str],
        hard_limit: Optional[int],
        soft_limit: Optional[int],
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_parts: list[str],
        dynamic_prompt: str,
        estimated_tokens: int,
        insert_dynamic_idx: int,
        insert_section_idx: int,
        current_request_context: str,
        provider_prompt_suffix: str,
        sections: list[ContextSection],
        allow_research_brief: bool = False,
    ) -> tuple[list[str], str, int, str]:
        """Build and attach the optional Layer-4 Research Sources Brief within remaining headroom."""
        if (
            not allow_research_brief
            or incoming_task is None
            or is_memory_review_task
            or "research_sources_brief" in degraded_sections
        ):
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        reserve_warning = 180 if (hard_limit is not None and soft_limit is not None) else 0
        warning_headroom = (
            reserve_warning
            if (
                hard_limit is not None
                and soft_limit is not None
                and estimated_tokens >= soft_limit
            )
            else 0
        )
        effective_budget = DEFAULT_RESEARCH_BRIEF_MAX_TOKENS
        if hard_limit is not None:
            remaining = max(0, hard_limit - estimated_tokens - warning_headroom)
            effective_budget = min(effective_budget, remaining)
            if effective_budget < MIN_RESEARCH_BRIEF_HEADROOM_TOKENS:
                return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        try:
            active_tid = request.execution_task_id or getattr(incoming_task, "task_id", None)
            active_task_obj = (
                self.task_manager.get_task(active_tid)
                if active_tid and callable(getattr(self.task_manager, "get_task", None))
                else incoming_task
            )
            budget_parts: list[str] = []
            if active_tid and callable(getattr(self.task_manager, "count_recoverable_pauses", None)):
                pause_count = int(self.task_manager.count_recoverable_pauses(active_tid) or 0)
                if pause_count > 0:
                    budget_parts.append(f"recoverable pauses used: {pause_count}")
            if hard_limit is not None and estimated_tokens >= int(hard_limit * 0.7):
                budget_parts.append(f"context {estimated_tokens}/{hard_limit} tok")
            budget_summary = "; ".join(budget_parts) if budget_parts else None
            tool_results_dir = (
                InstanceLayout.at(self.instance_root).tool_results_dir
                if self.instance_root
                else None
            )
            state = build_research_sources_state(
                task=active_task_obj or incoming_task,
                task_manager=self.task_manager,
                artifact_repository=self.artifact_repository,
                team_id=self.team_id,
                verified_person=verified_person,
                scope=workspace_scope(self.workspace_dir, verified_person),
                tool_results_dir=tool_results_dir,
                runtime_budget_summary=budget_summary,
                logger=self.logger,
            )
            brief_text, _ = render_research_sources_brief(
                state,
                max_tokens=effective_budget,
                estimate_tokens_fn=self.estimate_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - optional Layer-4 brief must never crash assembly
            self.logger.warning(
                "Failed to build Layer-4 research sources brief; omitting research block for this turn. "
                "event=research_brief_build_failed agent_id=%s task_id=%s error=%s",
                self.agent_id,
                getattr(incoming_task, "task_id", None),
                exc,
            )
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        if not brief_text:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        candidate_dynamic_parts = [
            *dynamic_parts[:insert_dynamic_idx],
            brief_text,
            *dynamic_parts[insert_dynamic_idx:],
        ]
        candidate_dynamic_prompt = self._build_prompt(
            candidate_dynamic_parts,
            final_text=current_request_context,
            suffix_text=provider_prompt_suffix,
        )
        candidate_estimated = self._estimate_layered_tokens(
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_prompt=candidate_dynamic_prompt,
            direct_media_tokens=self._direct_media_section_tokens(sections),
        )
        effective_ceiling = hard_limit
        if (
            effective_ceiling is not None
            and soft_limit is not None
            and candidate_estimated >= soft_limit
        ):
            effective_ceiling = effective_ceiling - reserve_warning
        if effective_ceiling is not None and candidate_estimated > effective_ceiling:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        sections.insert(
            insert_section_idx,
            self._section(
                name="research_sources_brief",
                text=brief_text,
                priority=75,
                pinned=False,
                source="ResearchSourcesBrief",
            ),
        )
        return candidate_dynamic_parts, candidate_dynamic_prompt, candidate_estimated, brief_text

    def _attach_layer4_ambient_live_efforts(
        self,
        *,
        request: ContextAssemblyRequest,
        is_memory_review_task: bool,
        degraded_sections: set[str],
        hard_limit: Optional[int],
        soft_limit: Optional[int],
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_parts: list[str],
        dynamic_prompt: str,
        estimated_tokens: int,
        insert_dynamic_idx: int,
        insert_section_idx: int,
        current_request_context: str,
        provider_prompt_suffix: str,
        sections: list[ContextSection],
        allow_ambient_live_efforts: bool = True,
    ) -> tuple[list[str], str, int, str]:
        """Attach the optional Layer-4 Ambient Live-Efforts Index within remaining headroom."""
        if (
            not allow_ambient_live_efforts
            or not self.is_team_lead
            or is_memory_review_task
            or "ambient_live_efforts" in degraded_sections
        ):
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        reserve_warning = 180 if (hard_limit is not None and soft_limit is not None) else 0
        warning_headroom = (
            reserve_warning
            if (
                hard_limit is not None
                and soft_limit is not None
                and estimated_tokens >= soft_limit
            )
            else 0
        )
        effective_budget = DEFAULT_AMBIENT_LIVE_EFFORTS_MAX_TOKENS
        # Reserve enough headroom for a fixed Layer-5 omitted-references notice when
        # references are attached so optional Layer-4 never crowds it out.
        ref_notice_reserve = 48 if self._collect_turn_referenced_conversation_count(request) > 0 else 0
        if hard_limit is not None:
            remaining = max(0, hard_limit - estimated_tokens - warning_headroom - ref_notice_reserve)
            effective_budget = min(effective_budget, remaining)
            if effective_budget < MIN_AMBIENT_LIVE_EFFORTS_HEADROOM_TOKENS:
                return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        try:
            index_text = self.adapters.build_ambient_live_efforts(request, effective_budget)
        except Exception as exc:  # noqa: BLE001 - optional Layer-4 index must never crash a TeamLead turn
            self.logger.warning(
                "Optional Layer-4 ambient live-efforts assembly failed; omitting index for this turn. "
                "event=ambient_live_efforts_assembly_failed error=%s",
                exc,
                exc_info=True,
            )
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""
        if not index_text:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        candidate_dynamic_parts = [
            *dynamic_parts[:insert_dynamic_idx],
            index_text,
            *dynamic_parts[insert_dynamic_idx:],
        ]
        candidate_dynamic_prompt = self._build_prompt(
            candidate_dynamic_parts,
            final_text=current_request_context,
            suffix_text=provider_prompt_suffix,
        )
        candidate_estimated = self._estimate_layered_tokens(
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_prompt=candidate_dynamic_prompt,
            direct_media_tokens=self._direct_media_section_tokens(sections),
        )
        effective_ceiling = hard_limit
        if (
            effective_ceiling is not None
            and soft_limit is not None
            and candidate_estimated >= soft_limit
        ):
            effective_ceiling = effective_ceiling - reserve_warning
        if effective_ceiling is not None and candidate_estimated > effective_ceiling:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        sections.insert(
            insert_section_idx,
            self._section(
                name="ambient_live_efforts",
                text=index_text,
                priority=77,
                pinned=False,
                source="live_efforts.build_ambient_live_efforts_for_agent",
                volatility="turn",
            ),
        )
        return candidate_dynamic_parts, candidate_dynamic_prompt, candidate_estimated, index_text

    def _attach_layer4_ambiguity_router_hint(
        self,
        *,
        request: ContextAssemblyRequest,
        is_memory_review_task: bool,
        degraded_sections: set[str],
        hard_limit: Optional[int],
        soft_limit: Optional[int],
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_parts: list[str],
        dynamic_prompt: str,
        estimated_tokens: int,
        insert_dynamic_idx: int,
        insert_section_idx: int,
        current_request_context: str,
        provider_prompt_suffix: str,
        sections: list[ContextSection],
        allow_ambiguity_router_hint: bool = True,
    ) -> tuple[list[str], str, int, str]:
        """Attach optional Layer-4 <ambiguity_router_hint> AFTER Layer-3 projection within remaining headroom.

        Records monotonic durable taint ONLY when the hint actually fits and is rendered into
        dynamic_parts, so dropped or degraded hints never taint the turn.
        """
        route_result = request.ambiguity_route_result
        if (
            route_result is None
            or not allow_ambiguity_router_hint
            or not self.is_team_lead
            or is_memory_review_task
            or "ambiguity_router_hint" in degraded_sections
        ):
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        reserve_warning = 180 if (hard_limit is not None and soft_limit is not None) else 0
        warning_headroom = (
            reserve_warning
            if (
                hard_limit is not None
                and soft_limit is not None
                and estimated_tokens >= soft_limit
            )
            else 0
        )
        effective_budget = DEFAULT_AMBIGUITY_ROUTER_HINT_MAX_TOKENS
        ref_notice_reserve = 48 if self._collect_turn_referenced_conversation_count(request) > 0 else 0
        if hard_limit is not None:
            remaining = max(0, hard_limit - estimated_tokens - warning_headroom - ref_notice_reserve)
            effective_budget = min(effective_budget, remaining)
            if effective_budget < MIN_AMBIGUITY_ROUTER_HINT_HEADROOM_TOKENS:
                return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        hint_text, rendered_taint_sources = render_ambiguity_router_hint_with_taint(
            route_result,
            max_tokens=effective_budget,
            estimate_tokens_fn=self.estimate_tokens,
        )
        if not hint_text:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        candidate_dynamic_parts = [
            *dynamic_parts[:insert_dynamic_idx],
            hint_text,
            *dynamic_parts[insert_dynamic_idx:],
        ]
        candidate_dynamic_prompt = self._build_prompt(
            candidate_dynamic_parts,
            final_text=current_request_context,
            suffix_text=provider_prompt_suffix,
        )
        candidate_estimated = self._estimate_layered_tokens(
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_prompt=candidate_dynamic_prompt,
            direct_media_tokens=self._direct_media_section_tokens(sections),
        )
        effective_ceiling = hard_limit
        if (
            effective_ceiling is not None
            and soft_limit is not None
            and candidate_estimated >= soft_limit
        ):
            effective_ceiling = effective_ceiling - reserve_warning
        if effective_ceiling is not None and candidate_estimated > effective_ceiling:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        sections.insert(
            insert_section_idx,
            self._section(
                name="ambiguity_router_hint",
                text=hint_text,
                priority=78,
                pinned=False,
                source="ambiguity_router.render_ambiguity_router_hint_with_taint",
                volatility="turn",
            ),
        )
        # Monotonic taint propagation: record durable taint ONLY after the hint is actually rendered.
        if rendered_taint_sources:
            taint_task_id = (
                request.execution_task_id
                or getattr(route_result, "task_id", None)
                or getattr(request.incoming_content, "task_id", None)
            )
            if taint_task_id:
                record_durable_task_taint(
                    SimpleNamespace(
                        conversation_store=self.conversation_store,
                        task_manager=self.task_manager,
                        team_id=self.team_id,
                        logger=self.logger,
                    ),
                    tainted=True,
                    taint_sources=rendered_taint_sources,
                    task_id=taint_task_id,
                )
        return candidate_dynamic_parts, candidate_dynamic_prompt, candidate_estimated, hint_text

    def _attach_layer4_dream_recall(
        self,
        *,
        request: ContextAssemblyRequest,
        incoming_task: Optional[Task],
        conversation_id: Optional[str],
        verified_person: Optional[str],
        is_memory_review_task: bool,
        is_focused: bool,
        effective_epoch: Optional[Mapping[str, Any]],
        post_epoch_terminal_turns: Sequence[Mapping[str, Any]],
        degraded_sections: set[str],
        hard_limit: Optional[int],
        soft_limit: Optional[int],
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_parts: list[str],
        dynamic_prompt: str,
        estimated_tokens: int,
        insert_dynamic_idx: int,
        insert_section_idx: int,
        current_request_context: str,
        provider_prompt_suffix: str,
        sections: list[ContextSection],
        allow_dream_recall: bool = True,
    ) -> tuple[list[str], str, int, str]:
        """Attach Layer-4 Top-3 Dream micro-cards & narrow retraction tripwires within headroom.

        Records durable taint ONLY after confirming the rendered block fits inside the turn's
        context budget and is inserted into ``dynamic_parts``.
        """
        clean_person = str(verified_person or "").strip()
        clean_team = str(self.team_id or "").strip()
        if (
            not allow_dream_recall
            or not clean_team
            or incoming_task is None
            or is_memory_review_task
            or is_focused
            or "dream_recall_cards" in degraded_sections
            or self.dream_topic_repository is None
            or self.dream_recall_ranker is None
            or not is_verified_human_to_lead_turn(
                is_team_lead=self.is_team_lead,
                verified_person=clean_person,
                request=request,
                agent_id=self.agent_id,
            )
        ):
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        query_text = str(getattr(incoming_task, "problem_statement", "") or "").strip()
        if not query_text:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        reserve_warning = 180 if (hard_limit is not None and soft_limit is not None) else 0
        warning_headroom = (
            reserve_warning
            if (
                hard_limit is not None
                and soft_limit is not None
                and estimated_tokens >= soft_limit
            )
            else 0
        )
        effective_budget = DEFAULT_DREAM_LAYER4_MAX_TOKENS
        ref_notice_reserve = 48 if self._collect_turn_referenced_conversation_count(request) > 0 else 0
        if hard_limit is not None:
            remaining = max(0, hard_limit - estimated_tokens - warning_headroom - ref_notice_reserve)
            effective_budget = min(effective_budget, remaining)
            if effective_budget < MIN_DREAM_LAYER4_HEADROOM_TOKENS:
                return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        try:
            active_topic_ids = collect_active_conversation_topic_ids(
                dream_repository=self.dream_topic_repository,
                team_id=clean_team,
                verified_person=clean_person,
                conversation_id=conversation_id,
                latest_epoch=effective_epoch,
                post_epoch_turns=post_epoch_terminal_turns,
            )
            dream_result = build_dream_layer4_context(
                dream_repository=self.dream_topic_repository,
                dream_ranker=self.dream_recall_ranker,
                team_id=clean_team,
                verified_person=clean_person,
                query_text=query_text,
                active_topic_ids=active_topic_ids,
                max_tokens=effective_budget,
                estimate_tokens_fn=self.estimate_tokens,
            )
        except Exception as exc:  # noqa: BLE001 - optional Layer-4 recall must never fail a turn
            self.logger.warning(
                "Optional Layer-4 Dream topic recall failed; omitting recall cards for this turn. "
                "event=dream_layer4_recall_failed agent_id=%s error=%s",
                self.agent_id,
                exc,
            )
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        if not dream_result.text:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        candidate_dynamic_parts = [
            *dynamic_parts[:insert_dynamic_idx],
            dream_result.text,
            *dynamic_parts[insert_dynamic_idx:],
        ]
        candidate_dynamic_prompt = self._build_prompt(
            candidate_dynamic_parts,
            final_text=current_request_context,
            suffix_text=provider_prompt_suffix,
        )
        candidate_estimated = self._estimate_layered_tokens(
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_prompt=candidate_dynamic_prompt,
            direct_media_tokens=self._direct_media_section_tokens(sections),
        )
        effective_ceiling = hard_limit
        if (
            effective_ceiling is not None
            and soft_limit is not None
            and candidate_estimated >= soft_limit
        ):
            effective_ceiling = effective_ceiling - reserve_warning
        if effective_ceiling is not None and candidate_estimated > effective_ceiling:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        sections.insert(
            insert_section_idx,
            self._section(
                name="dream_recall_cards",
                text=dream_result.text,
                priority=78,
                pinned=False,
                source="dream_context.build_dream_layer4_context",
                volatility="turn",
            ),
        )
        if dream_result.taint_sources:
            taint_task_id = request.execution_task_id or getattr(incoming_task, "task_id", None)
            if taint_task_id:
                record_durable_task_taint(
                    SimpleNamespace(
                        conversation_store=self.conversation_store,
                        task_manager=self.task_manager,
                        team_id=self.team_id,
                        logger=self.logger,
                    ),
                    tainted=True,
                    taint_sources=dream_result.taint_sources,
                    task_id=taint_task_id,
                )
        return candidate_dynamic_parts, candidate_dynamic_prompt, candidate_estimated, dream_result.text

    def _collect_turn_referenced_conversation_count(self, request: ContextAssemblyRequest) -> int:
        seen: set[str] = set()
        incoming = request.incoming_content
        for ref in getattr(incoming, "referenced_conversations", None) or ():
            cid = str(getattr(ref, "conversation_id", "") or "").strip()
            if cid:
                seen.add(cid)
        task_id = request.execution_task_id or getattr(incoming, "task_id", None)
        for ref in (
            *latest_recovery_interrupt_referenced_conversations(self.task_manager, task_id),
            *latest_answer_referenced_conversations(self.task_manager, task_id),
        ):
            cid = str(
                ref.get("conversation_id", "")
                if isinstance(ref, Mapping)
                else getattr(ref, "conversation_id", "")
            ).strip()
            if cid:
                seen.add(cid)
        return len(seen)

    def _attach_layer5_thread_references(
        self,
        *,
        request: ContextAssemblyRequest,
        is_memory_review_task: bool,
        hard_limit: Optional[int],
        soft_limit: Optional[int],
        stable_prompt: str,
        history_tokens: int,
        current_user_block: str,
        dynamic_parts: list[str],
        dynamic_prompt: str,
        estimated_tokens: int,
        insert_dynamic_idx: int,
        insert_section_idx: int,
        current_request_context: str,
        provider_prompt_suffix: str,
        sections: list[ContextSection],
        allow_thread_references: bool = True,
    ) -> tuple[list[str], str, int, str]:
        """Attach Layer-5 Thread Reference Cards AFTER Layer-3 history projection within remaining headroom."""
        if not allow_thread_references or is_memory_review_task:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        ref_count = self._collect_turn_referenced_conversation_count(request)
        if ref_count <= 0:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        reserve_warning = 180 if (hard_limit is not None and soft_limit is not None) else 0
        warning_headroom = (
            reserve_warning
            if (
                hard_limit is not None
                and soft_limit is not None
                and estimated_tokens >= soft_limit
            )
            else 0
        )
        effective_budget = DEFAULT_THREAD_REFERENCES_MAX_TOKENS
        if hard_limit is not None:
            remaining = max(0, hard_limit - estimated_tokens - warning_headroom)
            effective_budget = min(effective_budget, max(MIN_THREAD_REFERENCES_HEADROOM_TOKENS, remaining))

        cards_text = self.adapters.build_thread_reference_cards(request, effective_budget)
        if not cards_text:
            return dynamic_parts, dynamic_prompt, estimated_tokens, ""

        candidate_dynamic_parts = [
            *dynamic_parts[:insert_dynamic_idx],
            cards_text,
            *dynamic_parts[insert_dynamic_idx:],
        ]
        candidate_dynamic_prompt = self._build_prompt(
            candidate_dynamic_parts,
            final_text=current_request_context,
            suffix_text=provider_prompt_suffix,
        )
        candidate_estimated = self._estimate_layered_tokens(
            stable_prompt=stable_prompt,
            history_tokens=history_tokens,
            current_user_block=current_user_block,
            dynamic_prompt=candidate_dynamic_prompt,
            direct_media_tokens=self._direct_media_section_tokens(sections),
        )
        effective_ceiling = hard_limit
        if (
            effective_ceiling is not None
            and soft_limit is not None
            and candidate_estimated >= soft_limit
        ):
            effective_ceiling = effective_ceiling - reserve_warning
        if effective_ceiling is not None and candidate_estimated > effective_ceiling:
            # Always keep a short fixed notice so the model knows threads were attached.
            notice_text = format_budget_omitted_notice(ref_count)
            fallback_text = notice_text if len(cards_text) > len(notice_text) else cards_text
            self.logger.warning(
                "Layer-5 thread reference cards exceeded remaining context headroom; keeping fixed notice. "
                "event=thread_reference_cards_budget_omitted ref_count=%d estimated=%d ceiling=%d",
                ref_count,
                candidate_estimated,
                effective_ceiling,
            )
            notice_parts = [
                *dynamic_parts[:insert_dynamic_idx],
                fallback_text,
                *dynamic_parts[insert_dynamic_idx:],
            ]
            notice_prompt = self._build_prompt(
                notice_parts,
                final_text=current_request_context,
                suffix_text=provider_prompt_suffix,
            )
            notice_est = self._estimate_layered_tokens(
                stable_prompt=stable_prompt,
                history_tokens=history_tokens,
                current_user_block=current_user_block,
                dynamic_prompt=notice_prompt,
                direct_media_tokens=self._direct_media_section_tokens(sections),
            )
            if hard_limit is not None and notice_est > hard_limit:
                self.logger.warning(
                    "Layer-5 omitted-references notice also exceeded hard context limit and was dropped. "
                    "event=thread_reference_cards_notice_dropped_hard_limit ref_count=%d notice_est=%d hard_limit=%d",
                    ref_count,
                    notice_est,
                    hard_limit,
                )
                return dynamic_parts, dynamic_prompt, estimated_tokens, ""
            cards_text = fallback_text
            candidate_dynamic_parts = notice_parts
            candidate_dynamic_prompt = notice_prompt
            candidate_estimated = notice_est

        sections.insert(
            insert_section_idx,
            self._section(
                name="referenced_thread_cards",
                text=cards_text,
                priority=89,
                pinned=False,
                source="thread_references.build_thread_reference_cards_for_agent",
                volatility="turn",
            ),
        )
        return candidate_dynamic_parts, candidate_dynamic_prompt, candidate_estimated, cards_text

    def _window(self) -> Optional[int]:
        """The context window of the model the current turn uses (``turn_context_window``), else the team's."""

        override = self.turn_context_window() if self.turn_context_window is not None else None
        return override or self.context_window_tokens

    def _hard_limit_tokens(self) -> int | None:
        window = self._window()
        if not window:
            return None
        return max(1, int(window) - self.reserved_output_tokens)

    def _source_lengths(self, sections: list[ContextSection]) -> list[dict[str, Any]]:
        return [
            {
                "name": section.name,
                "source": section.source,
                "chars": section.char_count,
                "estimated_tokens": section.estimated_tokens,
                "pinned": section.pinned,
                "plugin_id": section.plugin_id,
                "scope_kind": section.scope_kind,
                "degradable": section.degradable,
                "volatility": section.volatility,
            }
            for section in sections
        ]

    def _render_preflight_warning(
        self,
        *,
        warning: dict[str, Any],
        source_lengths: list[dict[str, Any]],
    ) -> str:
        largest = sorted(
            source_lengths,
            key=lambda item: int(item.get("estimated_tokens") or 0),
            reverse=True,
        )[:6]
        lines = [
            "Context Budget Warning:",
            f"- Estimated input tokens: {warning['estimated_tokens']}",
            f"- Soft input budget: {warning['soft_limit_tokens']}",
            f"- Hard input budget: {warning['hard_limit_tokens']}",
            f"- Reserved output tokens: {warning['reserved_output_tokens']}",
            "- Strategy: avoid broad retrieval; use targeted context recovery tools for omitted history.",
        ]
        if largest:
            lines.append("- Largest context sections:")
            lines.extend(
                f"  - {item['name']}: {item['estimated_tokens']} estimated tokens"
                for item in largest
            )
        return "\n".join(lines)

    def _native_history_config(
        self, config: Optional[dict[str, Any]], saved_outputs: Optional[SavedOutputRetention] = None
    ) -> NativeHistoryConfig:
        cfg = dict(config or {})
        defaults = NativeHistoryConfig()
        raw_max_turns = cfg.get("max_turns_to_load")
        max_turns = (
            int(raw_max_turns)
            if raw_max_turns is not None and int(raw_max_turns) > 0
            else None
        )
        return NativeHistoryConfig(
            max_turns_to_load=max_turns,
            omitted_notice_enabled=bool(
                cfg.get("omitted_notice_enabled", defaults.omitted_notice_enabled)
            ),
            include_turn_ids=bool(cfg.get("include_turn_ids", defaults.include_turn_ids)),
            retrieval_tool_hint=bool(cfg.get("retrieval_tool_hint", defaults.retrieval_tool_hint)),
            saved_outputs=saved_outputs,
        )

    def _notify_plugins(self, hook_name: str, *args: Any, **kwargs: Any) -> None:
        for plugin in self.plugins:
            hook = getattr(plugin, hook_name, None)
            if not callable(hook):
                continue
            try:
                hook(*args, **kwargs)
            except Exception as exc:
                self.logger.warning("[%s] Context plugin %s hook failed: %s", self.agent_id, hook_name, exc)

    def estimate_tokens(self, text: str) -> int:
        return count_text_tokens(self._active_model(), text)

    @staticmethod
    def _bounded_ratio(value: float, *, default: float) -> float:
        try:
            parsed = float(value)
        except (TypeError, ValueError):
            return default
        return min(1.0, max(0.01, parsed))


def context_engine_kwargs_from_config(config: Optional[dict[str, Any]]) -> dict[str, Any]:
    merged = merge_context_engine_config(config)
    return {
        "soft_context_ratio": merged.get("max_context_ratio", 0.85),
        "reserved_output_tokens": merged.get("reserved_output_tokens", 4096),
        "hard_limit_behavior": merged.get("hard_limit_behavior", "error"),
        "thread_window": merged.get("thread_window", {}),
        "task_runtime_timing": merged.get("task_runtime_timing", {}),
    }
