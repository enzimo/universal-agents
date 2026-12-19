"""Static conformance assertions assigning every concrete implementer to its handle Protocol (C53, C58).

Checked under ``mypy --strict`` by ``scripts/check_port_types.py`` so no handle
Protocol can ever drift away from its concrete class signatures or return types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from access_control.change_service_ports import ChangeServiceHandle
    from access_catalog.catalog import FunctionBinding, ToolCatalog
    from access_control.execution_control_port import (
        ActingAgentProtocol,
        ExecutionProfileRegistryHandle,
        ManagedExecutionControlHandle,
        SSHExecutionControlHandle,
    )
    from custom_agents._agent_service_ports import (
        LLMProfileHandle,
        PersonModelBundleHandle,
        RuntimeAccessHandle,
        TelemetryCaptureSettingsHandle,
    )
    from custom_agents._coordination_ports import (
        HeartbeatStoreHandle,
        PoolLimitHandle,
        WorkLedgerHandle,
    )
    from custom_agents.access_runtime import ActingAgent, RuntimeAccess
    from custom_agents.agent_host import AgentProcessHost
    from custom_agents.agent_state_store import AgentStateStore
    from custom_agents.context_debug_dump import ContextDebugDumpPlugin, ContextDumpPruneResult
    from custom_agents.conversation_attachments import LocatedUpload, UploadFolder
    from custom_agents.conversation_compaction.base import ConversationCompactor
    from custom_agents.conversation_store import ConversationStore
    from custom_agents.conversation_summary import ConversationSummaryGenerator
    from custom_agents.custody_loss import CustodyRelease
    from custom_agents.execution_control_service import ExecutionControlService
    from custom_agents.execution_lanes_runtime import ParallelLanes
    from custom_agents.heartbeat_store import HeartbeatStore
    from custom_agents.history_cleanup import HistoryCleanupService
    from custom_agents.lead_steering_runtime import LeadSteeringTurnCoordinator
    from custom_agents.lease_loss_wind_down import LeaseLossWindDown
    from custom_agents.liveness_observation import LivenessObservation
    from custom_agents.mcp_server_tools import MCPServerTools, ServerFailure, ServerFailures
    from custom_agents.memory_review_store import MemoryReviewStore
    from custom_agents.model_runtime_profile import RuntimeLLMProfile
    from custom_agents.person_model_runtime import PersonModelBundle
    from custom_agents.protocol1_control_work import Protocol1ControlCoordinator
    from custom_agents.protocol1_custody_runtime import Protocol1CustodyCoordinator
    from custom_agents.protocol1_reconnect_barrier import ReconnectControlBarrier
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_agents.runtime_restart_service import RuntimeRestartService
    from custom_agents.runtime_settings_service import RuntimeSettingsService
    from custom_agents.schedule_store import ScheduleStore
    from custom_agents.skill_catalog_runtime import SkillCatalogRuntimeState
    from custom_agents.strands_parts import StrandsParts
    from custom_agents.task_queue_notifications import QueuePressureNotifications
    from custom_agents.task_steering_runtime import StrandsInterruptedTurnSession
    from custom_agents.team_view_reader import TeamViewReader
    from custom_agents.telemetry_capture import TelemetryCaptureSettings
    from custom_agents.tool_result_offloader import TaskAwareWorkspaceStorage
    from custom_agents.work_ledger import WorkLedger
    from custom_agents.worker_pool_limits import PoolLimit
    from custom_agents.worker_steering_hold import WorkerHoldRegistry
    from custom_messages.records.knowledge import DeletedSavedAskPages
    from custom_tools.file_access import FileLocation
    from knowledge_base.service import KnowledgeService
    from protocol1_durable.durable_outbox import Protocol1DurableOutbox
    from runtime_hosting.profiles import ExecutionProfileRegistry
    from storage.protocol1_durable_types import DurableOutboxHandle
    from storage.task_activity_types import TaskActivityReaderHandle
    from team_services.blobs import BlobService
    from team_services.dead_letters import PersonDataDeleteReply, TeamPersonDepartureService
    from team_services.objectives import ObjectiveOperations
    from team_services.task_activity import TaskActivityReader
    from team_services.tasks import TeamTaskStopper
    from team_services.team_view import TeamViewTaskWriter
    from ua_kernel.ports.agent_state import (
        AgentProcessHostHandle,
        AgentProtocol1WorkBridgeHandle,
        AgentStateStoreHandle,
        ConversationCompactorHandle,
        ConversationStoreHandle,
        ConversationSummaryGeneratorHandle,
        CustodyReleaseHandle,
        InterruptedTurnSessionHandle,
        LeadSteeringCoordinatorHandle,
        LeaseLossWindDownHandle,
        LivenessObservationHandle,
        MemoryReviewStoreHandle,
        ParallelLanesHandle,
        Protocol1ControlCoordinatorHandle,
        Protocol1CustodyCoordinatorHandle,
        QueuePressureNotificationsHandle,
        ReconnectControlBarrierHandle,
        ScheduleStoreHandle,
        ServerFailuresHandle,
        SkillCatalogRuntimeStateHandle,
        WorkerHoldRegistryHandle,
    )
    from ua_kernel.ports.agent_tools_runtime import (
        McpServerLoaderHandle,
        ServerFailureProtocol,
        WorkspaceArtifactStorageHandle,
    )
    from ua_kernel.ports.conversation import (
        LocatedUploadProtocol,
        UploadFolderProtocol,
    )
    from ua_kernel.ports.folder_sandbox import FileWriteResultProtocol
    from ua_kernel.ports.knowledge import (
        DeletedSavedAskPagesProtocol,
        SavedAskPageDeleterHandle,
    )
    from ua_kernel.ports.observation import (
        ContextDebugDumpPluginProtocol,
        ContextDumpPruneResultProtocol,
        TeamViewReaderHandle,
    )
    from ua_kernel.ports.team_services import (
        BlobServiceHandle,
        HeartbeatStoreDepartureHandle,
        PersonDataDeleteReplyProtocol,
        PersonDepartureCleanupHandle,
        PersonStandingObjectivesHandle,
        PersonStandingStopperHandle,
        ScheduleStoreLookupHandle,
        TaskActivityReaderProtocol,
        TeamViewTaskWriterHandle,
    )
    from custom_agents._task_runtime_ports import (
        AgentStateStoreLivenessHandle,
        ObjectiveWorkSessionCoordinatorHandle,
        PendingReportRuntimeHandle,
        TaskOperationRuntimeHandle,
    )
    from custom_agents.objective_work_sessions import ObjectiveWorkSessionCoordinator
    from custom_agents.pending_report_runtime import PendingReportRuntime
    from custom_agents.task_operation_runtime import TaskOperationRuntime
    from custom_messages.contracts.tool_catalog_view import (
        FunctionBindingView,
        ToolCatalogView,
    )
    from ua_kernel.ports.turn_context import StrandsPartsHandle

    def _verify_handle_conformance(
        *,
        outbox: Protocol1DurableOutbox,
        blobs: BlobService,
        team_view: TeamViewTaskWriter,
        stopper: TeamTaskStopper,
        objectives: ObjectiveOperations,
        delete_reply: PersonDataDeleteReply,
        departure_svc: TeamPersonDepartureService,
        schedule_store: ScheduleStore,
        heartbeat_store: HeartbeatStore,
        activity_reader: TaskActivityReader,
        team_view_reader: TeamViewReader,
        debug_dump: ContextDebugDumpPlugin,
        dump_prune: ContextDumpPruneResult,
        upload_folder: UploadFolder,
        located_upload: LocatedUpload,
        file_location: FileLocation,
        history_cleanup: HistoryCleanupService,
        runtime_restart: RuntimeRestartService,
        runtime_settings: RuntimeSettingsService,
        agent_state_store: AgentStateStore,
        conversation_store: ConversationStore,
        conversation_compactor: ConversationCompactor,
        conversation_summary: ConversationSummaryGenerator,
        memory_review_store: MemoryReviewStore,
        parallel_lanes: ParallelLanes,
        interrupted_session: StrandsInterruptedTurnSession,
        lead_steering: LeadSteeringTurnCoordinator,
        worker_hold: WorkerHoldRegistry,
        server_failures: ServerFailures,
        skill_catalog_state: SkillCatalogRuntimeState,
        agent_host: AgentProcessHost,
        work_bridge: AgentProtocol1WorkBridge,
        custody_coord: Protocol1CustodyCoordinator,
        control_coord: Protocol1ControlCoordinator,
        reconnect_barrier: ReconnectControlBarrier,
        custody_release: CustodyRelease,
        queue_pressure: QueuePressureNotifications,
        lease_loss: LeaseLossWindDown,
        liveness_obs: LivenessObservation,
        acting_agent: ActingAgent,
        runtime_access: RuntimeAccess,
        telemetry_capture_settings: TelemetryCaptureSettings,
        person_model_bundle: PersonModelBundle,
        llm_profile: RuntimeLLMProfile,
        pool_limit: PoolLimit,
        work_ledger: WorkLedger,
        profile_registry: ExecutionProfileRegistry,
        exec_ctrl: ExecutionControlService,
        mcp_loader: MCPServerTools,
        mcp_failure: ServerFailure,
        workspace_storage: TaskAwareWorkspaceStorage,
        strands_parts: StrandsParts,
        tool_catalog: ToolCatalog,
        function_binding: FunctionBinding,
        pending_report_runtime: PendingReportRuntime,
        task_operation_runtime: TaskOperationRuntime,
        objective_work_coordinator: ObjectiveWorkSessionCoordinator,
        deleted_saved_ask_pages: DeletedSavedAskPages,
        knowledge_service: KnowledgeService,
    ) -> None:
        _outbox_h: DurableOutboxHandle = outbox
        _blobs_h: BlobServiceHandle = blobs
        _tv_h: TeamViewTaskWriterHandle = team_view
        _stop_h: PersonStandingStopperHandle = stopper
        _obj_h: PersonStandingObjectivesHandle = objectives
        _del_reply_h: PersonDataDeleteReplyProtocol = delete_reply
        _dep_h: PersonDepartureCleanupHandle = departure_svc
        _sched_lookup_h: ScheduleStoreLookupHandle = schedule_store
        _hb_h: HeartbeatStoreDepartureHandle = heartbeat_store
        _act_h: TaskActivityReaderHandle = activity_reader
        _act_p: TaskActivityReaderProtocol = activity_reader
        _tvr_h: TeamViewReaderHandle = team_view_reader
        _dump_h: ContextDebugDumpPluginProtocol = debug_dump
        _dump_prune_h: ContextDumpPruneResultProtocol = dump_prune
        _uf_h: UploadFolderProtocol = upload_folder
        _loc_h: LocatedUploadProtocol = located_upload
        _fw_h: FileWriteResultProtocol = file_location
        _hc_h: ChangeServiceHandle = history_cleanup
        _rr_h: ChangeServiceHandle = runtime_restart
        _rs_h: ChangeServiceHandle = runtime_settings
        _as_h: AgentStateStoreHandle = agent_state_store
        _asl_h: AgentStateStoreLivenessHandle = agent_state_store
        _ss_h: ScheduleStoreHandle = schedule_store
        _cs_h: ConversationStoreHandle = conversation_store
        _cc_h: ConversationCompactorHandle = conversation_compactor
        _csg_h: ConversationSummaryGeneratorHandle = conversation_summary
        _mrs_h: MemoryReviewStoreHandle = memory_review_store
        _pl_h: ParallelLanesHandle = parallel_lanes
        _its_h: InterruptedTurnSessionHandle = interrupted_session
        _lsc_h: LeadSteeringCoordinatorHandle = lead_steering
        _whr_h: WorkerHoldRegistryHandle = worker_hold
        _sf_h: ServerFailuresHandle = server_failures
        _scs_h: SkillCatalogRuntimeStateHandle = skill_catalog_state
        _ah_h: AgentProcessHostHandle = agent_host
        _wb_h: AgentProtocol1WorkBridgeHandle = work_bridge
        _pcc_h: Protocol1CustodyCoordinatorHandle = custody_coord
        _pctrl_h: Protocol1ControlCoordinatorHandle = control_coord
        _rcb_h: ReconnectControlBarrierHandle = reconnect_barrier
        _cr_h: CustodyReleaseHandle = custody_release
        _qpn_h: QueuePressureNotificationsHandle = queue_pressure
        _llwd_h: LeaseLossWindDownHandle = lease_loss
        _lo_h: LivenessObservationHandle = liveness_obs
        _aa_h: ActingAgentProtocol = acting_agent
        _ra_h: RuntimeAccessHandle = runtime_access
        _tcs_h: TelemetryCaptureSettingsHandle = telemetry_capture_settings
        _pmb_h: PersonModelBundleHandle = person_model_bundle
        _llmp_h: LLMProfileHandle = llm_profile
        _plim_h: PoolLimitHandle = pool_limit
        _wl_h: WorkLedgerHandle = work_ledger
        _hbs_h: HeartbeatStoreHandle = heartbeat_store
        _pr_h: ExecutionProfileRegistryHandle = profile_registry
        _mec_h: ManagedExecutionControlHandle = exec_ctrl
        _sec_h: SSHExecutionControlHandle = exec_ctrl
        _msl_h: McpServerLoaderHandle = mcp_loader
        _msf_h: ServerFailureProtocol = mcp_failure
        _was_h: WorkspaceArtifactStorageHandle = workspace_storage
        _sp_h: StrandsPartsHandle = strands_parts
        _tc_h: ToolCatalogView = tool_catalog
        _fb_h: FunctionBindingView = function_binding
        _prr_h: PendingReportRuntimeHandle = pending_report_runtime
        _tor_h: TaskOperationRuntimeHandle = task_operation_runtime
        _owc_h: ObjectiveWorkSessionCoordinatorHandle = objective_work_coordinator
        _dsap_h: DeletedSavedAskPagesProtocol = deleted_saved_ask_pages
        _sapd_h: SavedAskPageDeleterHandle = knowledge_service
        _ = (
            _outbox_h,
            _blobs_h,
            _tv_h,
            _stop_h,
            _obj_h,
            _del_reply_h,
            _dep_h,
            _sched_lookup_h,
            _hb_h,
            _act_h,
            _act_p,
            _tvr_h,
            _dump_h,
            _dump_prune_h,
            _uf_h,
            _loc_h,
            _fw_h,
            _hc_h,
            _rr_h,
            _rs_h,
            _as_h,
            _asl_h,
            _ss_h,
            _cs_h,
            _cc_h,
            _csg_h,
            _mrs_h,
            _pl_h,
            _its_h,
            _lsc_h,
            _whr_h,
            _sf_h,
            _scs_h,
            _ah_h,
            _wb_h,
            _pcc_h,
            _pctrl_h,
            _rcb_h,
            _cr_h,
            _qpn_h,
            _llwd_h,
            _lo_h,
            _aa_h,
            _ra_h,
            _tcs_h,
            _pmb_h,
            _llmp_h,
            _plim_h,
            _wl_h,
            _hbs_h,
            _pr_h,
            _mec_h,
            _sec_h,
            _msl_h,
            _msf_h,
            _was_h,
            _sp_h,
            _tc_h,
            _fb_h,
            _prr_h,
            _tor_h,
            _owc_h,
            _dsap_h,
            _sapd_h,
        )
