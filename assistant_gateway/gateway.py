"""NATS-backed user gateway for user interaction and manager-owned scheduling."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Optional

if TYPE_CHECKING:
    from assistant_gateway.team_view import GatewayTeamView, TeamLeadFollower

from assistant_gateway.access_commands import GatewayAccessCommands
from assistant_gateway.account_sharing import (
    GatewayAccountSharing,
    is_team_shared_credential_for_team,
)
from assistant_gateway.status_page import StatusPage
from assistant_gateway.execution_ssh import ExecutionSSHRevokeBroker, GatewayExecutionSSH
from assistant_gateway.file_retention import GatewayFileRetention
from assistant_gateway.inbound_attachments import resolve_inbound_attachment_cache_dir
from assistant_gateway.queue_capacity import build_queue_capacity
from assistant_gateway.storage_capacity import StorageCapacity, build_storage_capacity
from assistant_gateway.storage_usage import StorageUsageNotices, build_storage_usage_notices
from assistant_gateway.upload_retention import GatewayRowRetentionConfig, UploadRetention
from assistant_gateway.history_cleanup import GatewayHistoryCleanup
from assistant_gateway.application.knowledge_pages import GatewayKnowledgePages
from ua_kernel.knowledge.sensitive_content import SensitiveContentRules
from assistant_gateway.application.request_agents_service import GatewayRequestAgents
from assistant_gateway.access_inbox import (
    GatewayAccessInbox,
    build_gateway_access_inbox,
)
from assistant_gateway.access_setup import MembershipRoles, PersonChangeCheck
from assistant_gateway.access_workflows_page import create_access_workflow_page
from assistant_gateway.application.access_review_service import (
    GatewayAccessReviewControls,
)
from assistant_gateway.application.account_links import GatewayAccountLinks
from assistant_gateway.application.activity_notices import (
    GatewayActivityNoticeCoordinator,
    GatewayActivityNoticeRoutingApplication,
)
from assistant_gateway.application.automated_submission import (
    GatewayAutomatedSubmissionApplication,
    GatewayAutomatedSubmissionSettings,
)
from assistant_gateway.application.clarification import (
    GatewayClarificationApplication,
    GatewayClarificationCore,
    GatewayClarificationSettings,
)
from assistant_gateway.application.command_operations import (
    GatewayCommandOperationsApplication,
    GatewayCommandOperationsSettings,
)
from assistant_gateway.application.credential_handoff import ToolSetupHandoffs
from assistant_gateway.application.credential_workflow import (
    REQUEST_STATUS_WAITING_FOR_CREDENTIAL,
    REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT,
    GatewayCredentialWorkflow,
    GatewayCredentialWorkflowSettings,
)
from assistant_gateway.application.deferred_delivery import (
    GatewayDeferredDeliveryApplication,
    GatewayDeferredDeliverySettings,
)
from assistant_gateway.application.delivery_presentation import (
    GatewayDeliveryPresentation,
)
from assistant_gateway.application.delivery_projection import (
    GatewayDeliveryProjection,
    GatewayDeliveryProjectionSettings,
)
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.identity_service import (
    GatewayIdentityService,
    GatewayIdentitySettings,
)
from assistant_gateway.application.interactive_submission import (
    GatewayInteractiveSubmissionService,
    GatewayInteractiveSubmissionSettings,
)
from assistant_gateway.application.local_responses import (
    GatewayLocalResponseFactory,
    GatewayLocalResponseSettings,
)
from assistant_gateway.application.maintenance_schedules import (
    GatewayHeartbeatScheduleSettings,
    GatewayInternalImprovementScheduleSettings,
    GatewayMaintenanceScheduleApplication,
    GatewayMaintenanceScheduleSettings,
    GatewayPersonSystemScheduleDefinition,
    GatewaySpecialistScheduleSettings,
    GatewaySystemScheduleDefinition,
)
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.manager_transitions import (
    GatewayManagerTransitionApplication,
    GatewayManagerTransitionSettings,
)
from assistant_gateway.application.operational_control import (
    GatewayOperationalControlApplication,
    GatewayOperationalControlSettings,
)
from assistant_gateway.application.person_maintenance import (
    GatewayPersonMaintenanceSessions,
    GatewayPersonMaintenanceSettings,
)
from assistant_gateway.application.ports import (
    GatewayActivitySource,
    GatewayClock,
    GatewayEventOutput,
    GatewayIdGenerator,
    GatewayManagerRuntime,
    GatewayPrivateResourceAuthorizer,
    GatewaySecureBroker,
)
from assistant_gateway.application.proactive_delivery import (
    GatewayProactiveDeliveryApplication,
    GatewayProactiveDeliverySettings,
)
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestContextSettings,
)
from assistant_gateway.application.pending_questions import GatewayPendingQuestions
from assistant_gateway.application.request_service import (
    GatewayRequestService,
)
from assistant_gateway.application.response_coordinator import (
    GatewayResponseCoordinator,
    GatewayResponseCoordinatorSettings,
)
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.application.route_context import SignedInPerson
from assistant_gateway.application.runtime_application import (
    GatewayRuntimeApplicationSettings,
)
from assistant_gateway.application.schedule_management import (
    GatewayScheduleApplication,
    GatewayScheduleSettings,
)
from assistant_gateway.application.session_service import (
    GatewaySessionService,
)
from assistant_gateway.application.task_progress import (
    GatewayTaskProgressService,
    GatewayTaskProgressSettings,
)
from assistant_gateway.application.thread_guidance import (
    DEFAULT_GUIDANCE_STATUS_TIMEOUT_SECONDS,
    GatewayThreadGuidance,
    GatewayThreadGuidanceSettings,
)
from assistant_gateway.application.transcript_service import (
    GatewayTranscriptService,
    TranscriptRecordingGatewayEventOutput,
)
from assistant_gateway.application.unsolicited_delivery import (
    GatewayInboundMessageApplication,
    GatewayUnsolicitedDeliveryApplication,
    GatewayUnsolicitedDeliverySettings,
)
from assistant_gateway.application.website_runtime_application import (
    WebsiteRuntimeApplication,
)
from assistant_gateway.application.website_services import (
    WebsiteIdentityApplication,
    WebsiteIdentitySettings,
    WebsiteOperationsApplication,
    WebsiteSessionApplication,
    WebsiteTranscriptApplication,
)
from assistant_gateway.application.workspace_browser import WebsiteWorkspaceBrowser
from assistant_gateway.command_composition import build_gateway_command_application
from runtime_settings.instance_config import (
    DEFAULT_AVAILABLE_MESSAGE_TEMPLATE,
    DEFAULT_UNAVAILABLE_MESSAGE_TEMPLATE,
    GatewayInstanceConfig,
)
from assistant_gateway.config_delivery_attachments import (
    ConfigGatewayDeliveryAttachmentResolver,
)
from assistant_gateway.config_delivery_preferences import (
    ConfigGatewayDeliveryPreferences,
)
from assistant_gateway.config_manager_route import ConfigGatewayManagerRouteWriter
from assistant_gateway.config_ownership_bootstrap import (
    ConfigGatewayOwnershipBootstrap,
)
from assistant_gateway.http_activity_source import HttpGatewayActivitySource
from assistant_gateway.http_secure_broker import HttpGatewaySecureBroker
from assistant_gateway.onboarding_account_keys import OnboardingAccountKeyHandover
from assistant_gateway.installed_procedures import GatewayInstalledProcedures
from assistant_gateway.mcp_controls import GatewayMCPControls
from assistant_gateway.nats_manager_runtime import HANDLING_RETRY_DELAY_SECONDS, NatsGatewayManagerRuntime
from assistant_gateway.person_departure import GatewayTeamData, build_gateway_person_lifecycle
from assistant_gateway.pinned_memory_commands import RuntimePinnedMemoryCodec
from assistant_gateway.team_services_client import (
    AccessStorePersonReferences,
    MessageHostTeamServices,
    gateway_blob_store,
    gateway_delivery_refs,
    new_request_id,
)
from assistant_gateway.application.team_commands import (
    GatewayPersonReferences,
    GatewayTeamCommandService,
    GatewayTeamServices,
)
from ua_kernel.gateway_domain.repositories import (
    DeliveryRepository,
    IdentityRepository,
    RequestRepository,
    SessionRepository,
    ToolSetupRepository,
    TranscriptRepository,
)
from assistant_gateway.runtime_ports import (
    CallbackGatewayEventOutput,
    MembershipRoleIdentityAuthorizer,
    OwnershipPrivateResourceAuthorizer,
    SystemGatewayClock,
    SystemGatewayIdentitySecrets,
    UuidGatewayIdGenerator,
)
from assistant_gateway.store import (
    GatewayStateStore,
)
from assistant_gateway.team_presence import (
    GatewayTeamPresence,
    configured_agent_classes,
)
from assistant_gateway.website_auth import EnvironmentGatewayBootstrapTokenSource
from custom_agents.internal_improvement_runtime import (
    configured_review_interval_seconds,
    internal_improvement_schedule_id,
    internal_improvement_schedule_name,
)
from custom_agents.memory_review_runtime import (
    memory_review_settings,
    review_enabled,
)
from custom_messages.contracts.runtime_v1 import (
    DELIVERY_CHANNEL_DISCORD,
    DELIVERY_CHANNEL_PHOTON,
    DELIVERY_CHANNEL_SIGNAL,
    DELIVERY_CHANNEL_TELEGRAM,
    DELIVERY_CHANNEL_WHATSAPP,
)
from custom_messages.contracts.task_v1 import TaskQuery
from custom_messages.enums import (
    SystemScheduleKind,
)
from custom_messages.system_schedules import (
    COREMEM_AUDIT_SCHEDULE_NAME_PREFIX,
    KNOWLEDGE_CURATION_TEAM_SCHEDULE_NAME_PREFIX,
)
from id_generation import (
    HEARTBEAT_SCHEDULE_ID_PREFIX,
    HEARTBEAT_SOURCE_ID_PREFIX,
    KNOWLEDGE_CURATION_PERSON_ID_PREFIX,
    KNOWLEDGE_CURATION_TEAM_ID_PREFIX,
    MEMORY_REVIEW_CORE_ID_PREFIX,
    MEMORY_REVIEW_STALE_ID_PREFIX,
    MEMORY_REVIEW_USER_ID_PREFIX,
    operational_id,
)
from reply_routing_trace import (
    is_reply_routing_trace_enabled,
)
from storage.config import StorageSettings

logger = logging.getLogger(__name__)
__all__ = [
    "GatewayResponse",
    "REQUEST_STATUS_WAITING_FOR_CREDENTIAL",
    "REQUEST_STATUS_WAITING_FOR_CREDENTIAL_RESULT",
    "UserGateway",
]
MANAGER_CONTROL_TIMEOUT_SECONDS = 15.0
TASK_PROGRESS_STATUS_TIMEOUT_SECONDS = 3.0
ACTIVITY_NOTICE_POLL_SECONDS = 2.0


OutputSink = Callable[[str], Optional[Awaitable[None]] | None]
QueryHandler = Callable[[TaskQuery], Awaitable[str] | str]
EventSink = Callable[[GatewayDeliveryEvent], Optional[Awaitable[None]] | None]


# The stored task text of memory-review schedules; the manager replaces it with
# the run's review jobs when a schedule fires
# (custom_agents.scheduled_runtime.prepare_memory_review_schedule).
MEMORY_REVIEW_INSTRUCTION_FRAME = (
    "Memory review maintenance tick for schedule_id={schedule_id}. {instruction} "
    "The local MemReviewAgent handles this schedule internally "
    "and completes the saved memory-review jobs locally."
)


def _memory_review_schedules(config: GatewayInstanceConfig) -> GatewaySpecialistScheduleSettings:
    """Memory review's schedules: the team's core-facts audit and each active person's pair.

    The pair (personal facts and stale conversations) is installed once per
    active person and owned by them (application/maintenance_schedules.py).
    """

    memory_config = dict(config.agent.memory or {})
    review = memory_review_settings(memory_config)
    return GatewaySpecialistScheduleSettings(
        name="memory review",
        enabled=review_enabled(memory_config),
        instruction_frame=MEMORY_REVIEW_INSTRUCTION_FRAME,
        definitions=(
            GatewaySystemScheduleDefinition(
                schedule_id=operational_id(MEMORY_REVIEW_CORE_ID_PREFIX, config.instance_name),
                schedule_name=f"{COREMEM_AUDIT_SCHEDULE_NAME_PREFIX}{config.instance_name}",
                interval_seconds=int(review.get("coremem_audit_interval_seconds") or 86400),
                instruction="Review active coremem facts for validity, overlap, and conflicts.",
                system_schedule_kind=SystemScheduleKind.MEMORY_REVIEW_COREMEM,
            ),
        ),
        person_definitions=(
            GatewayPersonSystemScheduleDefinition(
                schedule_id_prefix=MEMORY_REVIEW_USER_ID_PREFIX,
                interval_seconds=int(review.get("usermem_audit_interval_seconds") or 86400),
                instruction="Review this person's active usermem facts for validity, overlap, and conflicts.",
                system_schedule_kind=SystemScheduleKind.MEMORY_REVIEW_USERMEM,
            ),
            GatewayPersonSystemScheduleDefinition(
                schedule_id_prefix=MEMORY_REVIEW_STALE_ID_PREFIX,
                interval_seconds=int(review.get("stale_conversation_review_interval_seconds") or 3600),
                instruction="Review this person's stale conversation threads that still have unreviewed turns.",
                system_schedule_kind=SystemScheduleKind.MEMORY_REVIEW_STALE_CONVERSATIONS,
            ),
        ),
    )


# The stored task text of knowledge curation schedules; the curator's runtime
# replaces it with what to review, or skips the run when there is nothing
# (custom_agents.knowledge_curation_runtime).
KNOWLEDGE_CURATION_INSTRUCTION_FRAME = (
    "Knowledge curation tick for schedule_id={schedule_id}. {instruction} "
    "The local KnowledgeCuratorAgent handles this schedule; the runtime fills in what to review."
)


def _knowledge_curation_schedules(config: GatewayInstanceConfig) -> GatewaySpecialistScheduleSettings:
    """KnowledgeCuratorAgent's schedules: the team run (for no person) and one run per active person.

    Settings: ``agent.knowledge.curation``; off when the knowledge base is off.
    """

    knowledge = config.agent.knowledge
    curation = knowledge.curation
    return GatewaySpecialistScheduleSettings(
        name="knowledge curation",
        enabled=knowledge.enabled and curation.enabled,
        instruction_frame=KNOWLEDGE_CURATION_INSTRUCTION_FRAME,
        definitions=(
            GatewaySystemScheduleDefinition(
                schedule_id=operational_id(KNOWLEDGE_CURATION_TEAM_ID_PREFIX, config.instance_name),
                schedule_name=f"{KNOWLEDGE_CURATION_TEAM_SCHEDULE_NAME_PREFIX}{config.instance_name}",
                interval_seconds=int(curation.team_interval_minutes) * 60,
                instruction="Tidy the team knowledge pages: notes, broken links, duplicates and pages agents fight over.",
                system_schedule_kind=SystemScheduleKind.KNOWLEDGE_CURATION_TEAM,
            ),
        ),
        person_definitions=(
            GatewayPersonSystemScheduleDefinition(
                schedule_id_prefix=KNOWLEDGE_CURATION_PERSON_ID_PREFIX,
                interval_seconds=int(curation.person_interval_minutes) * 60,
                instruction="Review the team knowledge changes proposed from this person's work.",
                system_schedule_kind=SystemScheduleKind.KNOWLEDGE_CURATION_PERSON,
            ),
        ),
    )


def _owner_display_name_resolver(
    identity_repository: IdentityRepository,
    config: GatewayInstanceConfig,
) -> Callable[[str], str | None]:
    """Build a display-name lookup for Ask redirect thread aliases."""

    def _resolve(person_id: str) -> str | None:
        user = identity_repository.get_gateway_user(person_id)
        if user is not None and user.display_name:
            return user.display_name
        if person_id == config.user.canonical_user_id and config.user.display_name:
            return config.user.display_name
        return None

    return _resolve


def _compose_transcript_runtime(
    *,
    state_store: GatewayStateStore,
    session_repository: SessionRepository,
    id_generator: GatewayIdGenerator,
    event_output: GatewayEventOutput,
    resolve_display_name: Callable[[str], str | None] | None = None,
    proactive_base_session_key: str = "",
    default_owner_canonical_user_id: str | None = None,
) -> tuple[TranscriptRepository, GatewayTranscriptService, GatewayEventOutput]:
    """Build the transcript repository, the transcript service and the event output.

    ``UserGateway.__init__`` calls this once. The returned event output saves
    each Web Chat event to the transcript first, then passes every event on to
    ``event_output`` for delivery. A Web Chat event that cannot be saved is not
    delivered.
    """

    repository = state_store.transcript_repository
    service = GatewayTranscriptService(
        repository=repository,
        unit_of_work_factory=state_store,
        session_repository=session_repository,
        id_generator=id_generator,
        resolve_display_name=resolve_display_name,
        proactive_base_session_key=proactive_base_session_key,
        default_owner_canonical_user_id=default_owner_canonical_user_id,
        logger=logger,
    )
    return (
        repository,
        service,
        TranscriptRecordingGatewayEventOutput(
            transcript=service,
            downstream=event_output,
        ),
    )


def _access_maintenance_tasks(
    config: GatewayInstanceConfig,
    *,
    access_inbox: GatewayAccessInbox,
    broker: Any,
    tool_setups: Any,
    credential_workflow: Any,
    status_page: Any,
    stop_event: asyncio.Event,
    resend_kept_results_at_start: bool,
) -> list[asyncio.Task[Any]]:
    """Access work at start: onboarding key hand-over, form recovery and the Inbox loop.

    The hand-over records the onboarding sharing choices and links the keys
    typed during onboarding (``assistant_gateway.onboarding_account_keys``); setup recovery
    tells tasks whose setup page was open when the gateway stopped that
    nobody watched it (``tool_setup.GatewayToolSetups.recover_unwatched``);
    with ``resend_kept_results_at_start`` (a gateway without a team view, which uses
    its saved route as it is), the setup results kept while no team lead could be
    reached are sent to the one known now
    (``tool_setup.GatewayToolSetups.resend_kept_results``); with a team view the lead
    follower sends them once the team's records name the lead (``TeamLeadFollower``);
    credential recovery resumes saved broker session watches without storing
    submitted fields or page URLs;
    the Inbox loop (authorization on) sends announcements and decision
    messages; the Status page loop tells administrators about new problems
    (``assistant_gateway.status_page``), from its first check after the
    hand-over, so a model key onboarding handed over is never reported
    missing. With authorization on, administrators
    also hear about blocks naming an operation an update removed, which now
    block their whole tool (``access_control.stale_blocks``).
    """

    handover = OnboardingAccountKeyHandover(
        instance_root=config.instance_root,
        team_id=config.manager.team_id,
        broker=broker,
        roles_of=lambda person_id: (person.roles if (person := access_inbox.person(person_id)) else None),
        send_notice=access_inbox.send_notice,
        store=access_inbox.access_store,
        catalog=access_inbox.catalog,
    )
    handover_task = asyncio.create_task(handover.run(stop_event), name="gateway_onboarding_key_handover")
    tasks = [
        handover_task,
        asyncio.create_task(tool_setups.recover_unwatched(), name="gateway_tool_setup_recovery"),
        asyncio.create_task(credential_workflow.recover_collections(), name="gateway_credential_collection_recovery"),
        # Its first check waits for the hand-over, which saves the model keys from onboarding.
        asyncio.create_task(
            status_page.run(stop_event, first_check_after=(handover_task,)), name="gateway_status_page_loop"
        ),
    ]
    if resend_kept_results_at_start:
        tasks.append(asyncio.create_task(tool_setups.resend_kept_results(), name="gateway_tool_setup_resend"))
    tasks.append(asyncio.create_task(access_inbox.run(stop_event), name="gateway_access_inbox_loop"))
    if config.authorization.enabled:
        tasks.append(
            asyncio.create_task(_report_stale_blocks(access_inbox, config.manager.team_id), name="gateway_stale_blocks")
        )
        tasks.append(
            asyncio.create_task(
                _report_folder_target_problems(access_inbox, config.manager.team_id),
                name="gateway_folder_target_problems",
            )
        )
    return tasks


def _history_cleanup(
    config: GatewayInstanceConfig, state_store: GatewayStateStore, access_inbox: GatewayAccessInbox
) -> GatewayHistoryCleanup:
    """The gateway's part of people's history clean-ups, in both authorization modes.

    Composed here so the host stays a composition root
    (``assistant_gateway.history_cleanup`` owns the behavior).
    """

    return GatewayHistoryCleanup(
        team_id=config.manager.team_id,
        storage=config.manager_storage_settings,
        state_store=state_store,
        uploads_dir=config.layout.uploads_dir,
        proactive_session_key=config.heartbeat.session_key,
        send_notice_once=access_inbox.send_notice_once,
    )


@dataclass(frozen=True)
class _StoredData:
    """The gateway's work on stored data: cleanup, warnings and their Settings page."""

    uploads: UploadRetention
    usage: StorageUsageNotices
    capacity: StorageCapacity
    settings: GatewayFileRetention


def _stored_data(
    config: GatewayInstanceConfig,
    *,
    state_store: GatewayStateStore,
    access_inbox: GatewayAccessInbox,
    person_changes: PersonChangeCheck,
) -> _StoredData:
    """The chat upload cleanup, the storage warnings and the Settings > Team > File Retention service.

    Uploads older than their retention are deleted at start and every few hours
    (``upload_retention``). People hear as their stored data grows
    (``storage_usage``, a daily check) and administrators before storage fills
    (``storage_capacity``, on the Status page). Administrators change the days,
    scratch retention and the storage warnings in Settings (``file_retention``),
    and the running cleanup and checks follow at once.
    """

    uploads = UploadRetention(
        records=state_store.delivery_repository,
        uploads_dir=resolve_inbound_attachment_cache_dir(config),
        retention_days=config.interactive_apps.internal_website.attachments.retention_days,
        attachment_copies_dir=config.layout.attachment_copies_dir,
        row_retention=GatewayRowRetentionConfig(
            storage_settings=config.state_storage_settings,
            record_path=config.layout.row_retention_record_path("gateway"),
            grace_state_path=config.layout.row_retention_record_path("manager"),
            audit_history_days=config.retention.audit_history_days,
        ),
    )
    usage = build_storage_usage_notices(
        config,
        chat=state_store,
        access_store=access_inbox.access_store,
        send_notice_once=access_inbox.send_notice_once,
    )
    capacity = build_storage_capacity(config)
    return _StoredData(
        uploads=uploads,
        usage=usage,
        capacity=capacity,
        settings=GatewayFileRetention(
            config_path=config.config_path,
            person_changes=person_changes,
            uploads=uploads,
            storage_usage=usage,
            storage_capacity=capacity,
        ),
    )


def _execution_ssh(
    config: GatewayInstanceConfig,
    *,
    person_changes: PersonChangeCheck,
    broker: GatewaySecureBroker | ExecutionSSHRevokeBroker | None,
) -> GatewayExecutionSSH:
    """Settings > Tasks > Brokered SSH: admin inspection and live revocation."""

    revoke_broker = broker if isinstance(broker, ExecutionSSHRevokeBroker) else None
    return GatewayExecutionSSH.from_gateway_config(
        config,
        person_changes=person_changes,
        broker=revoke_broker,
    )


async def _report_stale_blocks(access_inbox: GatewayAccessInbox, team_id: str) -> None:
    """Tell administrators once about each block on an operation the catalog no longer has."""

    from access_control.stale_blocks import report_stale_blocks

    try:
        await asyncio.to_thread(report_stale_blocks, access_inbox.catalog(), access_inbox.access_store(), team_id)
    except Exception:  # noqa: BLE001 - the blocks still apply to their whole tool; only the notice is missing
        logger.exception("Could not check blocks against the tool catalog. event=stale_block_check_failed team_id=%s", team_id)


async def _report_folder_target_problems(access_inbox: GatewayAccessInbox, team_id: str) -> None:
    """Tell administrators once about stored file-path grants and misspelled folder grants/blocks."""

    from access_control.folders import report_folder_target_problems

    try:
        roots = await asyncio.to_thread(access_inbox.folder_roots)
        if roots is None:
            return
        await asyncio.to_thread(report_folder_target_problems, roots, access_inbox.access_store(), team_id)
    except Exception:  # noqa: BLE001 - startup continues; enforcement still runs on every access check
        logger.exception(
            "Could not check stored folder grants and blocks against disk. "
            "event=folder_target_problem_check_failed team_id=%s",
            team_id,
        )


def _team_view(
    config: GatewayInstanceConfig, runtime: object, guidance: GatewayThreadGuidance,
    agent_trail: Callable[[Any], None],
) -> GatewayTeamView | None:
    """Who is live and who leads, from the team's records through the gateway's host (``assistant_gateway.team_view``).

    ``None`` without a host (command-line runs, or a gateway service on an instance the
    launcher never prepared): the saved route to the team lead is used as it is, and that is
    said once at start (``_follow_team_lead_at_start``). A change to the lead's record wakes
    held guidance, and every member's change tells the agent trail which requests it works for
    (``request_agents_service``); each observer is guarded on its own (``change_observers``).
    """

    message_host = getattr(runtime, "message_host", None)
    if message_host is None:
        return None

    from assistant_gateway.team_view import GatewayTeamView, change_observers

    observers = {"held_guidance": guidance.lead_reported, "agent_trail": agent_trail}
    view = GatewayTeamView(config.manager.team_id, on_change=change_observers(observers, logger), logger=logger)
    message_host.observe_team(view)
    return view


def _live_agent_reports(view: GatewayTeamView | None) -> list[Any]:
    """The live members' records for the agent trail (``team_view.live_agent_reports``); none without a view."""

    if view is None:
        return []
    from assistant_gateway.team_view import live_agent_reports

    return live_agent_reports(view)


def _agent_display_names(config: GatewayInstanceConfig) -> dict[str, str]:
    """Each defined agent type's display name, from the agent catalog (``team_presence.configured_agent_classes``)."""

    return {item["named_agent_type"]: item["display_name"] for item in configured_agent_classes(config)}


def _team_view_and_presence(
    config: GatewayInstanceConfig, runtime: object, guidance: GatewayThreadGuidance, requests: RequestRepository
) -> tuple[GatewayTeamView | None, GatewayTeamPresence, GatewayRequestAgents]:
    """The team view (``_team_view``), the Team page's projection of it, and Web Chat's agent trail
    (``request_agents_service``), which hears every member change and reads the live records; without a view the
    page lists no members and nobody is shown working. Composed here so the host stays a composition root."""

    def agent_trail(status: Any) -> None:
        from assistant_gateway.team_view import agent_report

        request_agents.observe(agent_report(status))

    view = _team_view(config, runtime, guidance, agent_trail)
    request_agents = GatewayRequestAgents(
        repository=requests,
        live_reports=lambda: _live_agent_reports(view),
        lead_agent_type=config.manager.named_agent_type,
        agent_names=lambda: _agent_display_names(config),
        logger=logger,
    )
    presence = GatewayTeamPresence(
        members=view.statuses if view is not None else tuple,
        want_details=view.want_details if view is not None else lambda: None,
        list_agent_classes=lambda: configured_agent_classes(config),
        logger=logger,
    )
    return view, presence, request_agents


def _team_lead_tasks(follower: TeamLeadFollower | None, stop_event: asyncio.Event) -> list[asyncio.Task[None]]:
    """The lead follower's background check (``TeamLeadFollower.run``), when the gateway has a team view."""

    if follower is None:
        return []
    return [asyncio.create_task(follower.run(stop_event), name="gateway_team_lead")]


def _bind_manager_client(gateway: "UserGateway", view: GatewayTeamView | None) -> TeamLeadFollower | None:
    """The manager client's inbound handlers, and the team lead follower that keeps its route in step with the
    team's records (``assistant_gateway.team_view.TeamLeadFollower``), when there is a team view."""

    gateway._manager_client.bind_inbound_handlers(
        on_unsolicited=gateway.inbound_messages.handle,
        on_manager_available=gateway.manager_transitions.handle_available,
        on_manager_unavailable=gateway.manager_transitions.handle_unavailable,
        # The records confirm the routed lead (no transition): the setup results kept for it are sent.
        on_lead_confirmed=gateway.manager_transitions.handle_lead_confirmed,
        # A setup, form or signup request left on a closed reply wait and given up on is refused to its task
        # (assistant_gateway.application.reply_leftovers).
        on_leftover_lost=gateway._response_coordinator.fail_lost_credential_request,
    )
    if view is None:
        return None

    from assistant_gateway.team_view import TeamLeadFollower

    return TeamLeadFollower(view, gateway._manager_client, gateway.manager_transitions, logger=logger)


async def _follow_team_lead_at_start(follower: TeamLeadFollower | None, manager_client: GatewayManagerClient) -> None:
    """At start: wait for the team lead in the records and set the route (``TeamLeadFollower.start``).

    It runs before the transitions start and before the chat apps set their hooks and turn
    notices on (``assistant_cli``), so a lead found now is routed to quietly.
    """

    if follower is None:
        logger.warning("The gateway cannot see the team's agents without its message host; it keeps its saved route "
                       "to the team lead as it is, and its Status page does not judge the team. "
                       "event=gateway_team_view_unavailable manager_id=%s", manager_client.manager_id)
        return
    await follower.start()
    if not follower.view.ready.is_set() and follower.view.refusal is None:
        # Kept setup results go only to a lead the records name: once they are read, the follower's
        # transition or confirmation sends them (TeamLeadFollower). Chats may still go to the saved route.
        logger.info("The setup results kept for the team lead wait until the team's records are read. "
                    "event=gateway_tool_setup_resend_deferred manager_id=%s", manager_client.manager_id)


def _team_commands(
    runtime: object,
    team_services: GatewayTeamServices | None,
    *,
    references: GatewayPersonReferences,
    timeout_seconds: float | None = None,
) -> GatewayTeamCommandService:
    """People's commands that the team services answer (protocol 1, svc.team); tests pass ``team_services``.
    ``references`` is the gateway's people copy writer, which makes a person's copy current
    before their command (assistant_gateway.people_directory_sync)."""

    def _record_team_services_reply() -> None:
        cache = getattr(getattr(runtime, "message_host", None), "team_view_tasks", None)
        recorder = getattr(cache, "record_team_services_seen", None)
        if callable(recorder):
            recorder()

    return GatewayTeamCommandService(
        team_services=team_services
        or MessageHostTeamServices(
            getattr(runtime, "message_host", None),
            timeout_seconds=(
                MANAGER_CONTROL_TIMEOUT_SECONDS
                if timeout_seconds is None
                else timeout_seconds
            ),
        ),
        references=references,
        request_ids=new_request_id,
        logger=logger,
        on_reply=_record_team_services_reply,
    )


def _person_team_data(
    runtime: object,
    team_services: GatewayTeamServices | None,
    *,
    references: GatewayPersonReferences,
) -> GatewayTeamData | None:
    """Departed-person team data deletion client when this gateway can reach protocol 1 team services."""

    if team_services is None and getattr(runtime, "message_host", None) is None:
        return None
    return GatewayTeamData(
        team_commands=_team_commands(runtime, team_services, references=references),
        references=references,
        logger_=logger,
    )


def _person_references(config: GatewayInstanceConfig) -> AccessStorePersonReferences:
    """People's opaque references, from the gateway's copy of the team's people."""

    return AccessStorePersonReferences(config.manager_storage_settings, config.manager.team_id)


def _knowledge_blobs(runtime: object, *, team: str) -> Any:
    """``UA1_BLOBS`` client over the gateway's protocol 1 host when available, else ``None``."""

    return gateway_blob_store(
        getattr(runtime, "message_host", None),
        timeout_seconds=MANAGER_CONTROL_TIMEOUT_SECONDS,
        team=team,
    )


def _build_delivery_projection(
    *,
    config: GatewayInstanceConfig,
    sessions: SessionRepository,
    session_service: GatewaySessionService,
    delivery: GatewayDeliveryService,
    presentation: GatewayDeliveryPresentation,
    attachments: ConfigGatewayDeliveryAttachmentResolver,
    delivery_preferences: ConfigGatewayDeliveryPreferences,
    delivery_refs: Any,
    users_enabled: bool,
    manager_id_provider: Callable[[], str | None],
    identity_repository: IdentityRepository | None = None,
    id_generator: GatewayIdGenerator | None = None,
    resolve_display_name: Callable[[str], str | None] | None = None,
) -> GatewayDeliveryProjection:
    """Compose ``GatewayDeliveryProjection`` and publish the owner's opaque default delivery_ref."""

    from assistant_gateway.protocol1_work import publish_owner_default_delivery_ref

    proactive_default_key = publish_owner_default_delivery_ref(
        config.layout,
        team_id=config.manager.team_id,
        owner_canonical_user_id=config.user.canonical_user_id,
        proactive_base_session_key=config.heartbeat.session_key,
        interactive_default_session_key=config.user.default_session_key,
        delivery_refs=delivery_refs,
        logger=logger,
    )

    def _resolve_default_target_session() -> Any:
        from assistant_gateway.application.session_service import GatewaySessionRoute

        if not proactive_default_key:
            return None
        owner = config.user.canonical_user_id
        target = delivery_preferences.current_proactive_target()
        if target.channel_name != "cli" and target.chat_id:
            route = GatewaySessionRoute(
                channel_name=target.channel_name,
                user_id=owner,
                chat_id=target.chat_id,
                thread_id=target.thread_id,
            )
        else:
            route = GatewaySessionRoute(
                channel_name="cli",
                user_id=owner,
                chat_id=f"cli:{config.instance_name}",
            )
        return session_service.resolve_session(
            requested_session_key=proactive_default_key,
            default_session_key=proactive_default_key,
            manager_agent_id=manager_id_provider(),
            owner_canonical_user_id=owner,
            default_owner_canonical_user_id=owner,
            route=route,
            enforce_owner_scope=users_enabled,
        )

    def _resolve_default_target_session_for_owner(owner_id: str) -> Any:
        from assistant_gateway.application.proactive_delivery import proactive_session_key
        from assistant_gateway.application.session_service import GatewaySessionRoute

        normalized_owner = str(owner_id or "").strip()
        if not normalized_owner:
            return _resolve_default_target_session()
        if identity_repository is not None:
            person = identity_repository.get_gateway_user(normalized_owner)
            if person is not None and person.default_channel_name and person.default_chat_id:
                session_key = proactive_session_key(
                    config.heartbeat.session_key,
                    owner=normalized_owner,
                    default_owner=config.user.canonical_user_id,
                )
                return session_service.resolve_session(
                    requested_session_key=session_key,
                    default_session_key=session_key,
                    manager_agent_id=manager_id_provider(),
                    owner_canonical_user_id=normalized_owner,
                    default_owner_canonical_user_id=normalized_owner,
                    route=GatewaySessionRoute(
                        channel_name=person.default_channel_name,
                        user_id=normalized_owner,
                        chat_id=person.default_chat_id,
                        thread_id=person.default_thread_id or None,
                    ),
                    enforce_owner_scope=users_enabled,
                )
        if normalized_owner == config.user.canonical_user_id:
            return _resolve_default_target_session()
        return None

    return GatewayDeliveryProjection(
        settings=GatewayDeliveryProjectionSettings(
            default_session_key=config.user.default_session_key,
            default_target_session_key=proactive_default_key,
            default_owner_canonical_user_id=config.user.canonical_user_id,
            proactive_base_session_key=config.heartbeat.session_key,
        ),
        sessions=sessions,
        delivery=delivery,
        presentation=presentation,
        attachments=attachments,
        delivery_refs=delivery_refs,
        resolve_default_target_session=_resolve_default_target_session,
        resolve_default_target_session_for_owner=_resolve_default_target_session_for_owner,
        notification_routing_mode=delivery_preferences.current_notification_routing_mode,
        id_generator=id_generator,
        resolve_display_name=resolve_display_name,
        logger=logger,
    )


def _resolve_admin_targets(
    *,
    config: GatewayInstanceConfig,
    session_repository: SessionRepository,
    identity_repository: IdentityRepository,
    delivery_refs: Any = None,
) -> tuple[Any, ...]:
    """Resolve one active chat session per active team administrator on this gateway (C33, C36)."""

    from ua_kernel.person_roles import is_administrator
    from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
    from custom_messages.contracts.access_v2 import PersonStanding
    from storage.access_repository import AccessRepository

    admin_ids: list[str] = []
    try:
        people = AccessRepository(config.manager_storage_settings).team_people(config.manager.team_id)
        for person in people:
            if person.standing == PersonStanding.ACTIVE and is_administrator(person.roles):
                admin_ids.append(person.person_id)
    except Exception:  # noqa: BLE001 - fail closed to no targets so C36/C39 records AdminNotifyNoTarget
        logger.warning(
            "Could not list team administrators from access store for protocol 1 notice routing. "
            "event=gateway_admin_targets_lookup_failed team=%s",
            config.manager.team_id,
            exc_info=True,
        )
    # Administrator standing is decided solely by access_control.people.is_administrator (C43).
    # Never fall back to config.user.canonical_user_id without verifying administrator roles.
    _ = identity_repository
    targets: list[ResolvedProtocol1Delivery] = []
    seen_sessions: set[str] = set()
    for admin_id in dict.fromkeys(admin_ids):
        sessions = session_repository.list_sessions(
            limit=20,
            status="active",
            owner_canonical_user_id=admin_id,
        )
        if not sessions:
            continue
        session = sessions[0]
        if session.session_key in seen_sessions:
            continue
        seen_sessions.add(session.session_key)
        resolved_ref = (
            delivery_refs.ref(session.session_key)
            if delivery_refs is not None and session.session_key
            else ""
        )
        targets.append(
            ResolvedProtocol1Delivery(
                session_key=session.session_key,
                session=session,
                delivery_ref=resolved_ref,
                conversation_id=session.conversation_id,
                correlation_id=None,
                scheduled_job_id=None,
                original_message_id=None,
                owner_canonical_user_id=admin_id,
                request_record=None,
            )
        )
    return tuple(targets)


def _gateway_protocol1_work_bridge(
    config: GatewayInstanceConfig,
    *,
    runtime: object,
    state_storage_settings: StorageSettings,
    projection: GatewayDeliveryProjection,
    requests: GatewayRequestService,
    manager_client: GatewayManagerClient,
    session_repository: SessionRepository,
    identity_repository: IdentityRepository,
    tool_setup_repository: Optional[ToolSetupRepository] = None,
    delivery_service: Optional[GatewayDeliveryService] = None,
) -> Any:
    """Build and attach ``GatewayProtocol1WorkBridge`` when this gateway runs a protocol 1 message host."""

    message_host = getattr(runtime, "message_host", None)
    if message_host is None:
        return None
    edge_ids_for_team = getattr(message_host, "edge_ids_for_team", None)
    if not callable(edge_ids_for_team):
        return None
    edge_ids = edge_ids_for_team(config.manager.team_id)

    from assistant_gateway.attachments import (
        gateway_staged_attachment_reader,
        stage_verified_blob_attachment,
    )
    from assistant_gateway.message_host import GatewayHostUnavailable
    from assistant_gateway.protocol1_work import (
        create_gateway_protocol1_work_bridge,
        jetstream_provider_for_message_host,
    )
    from assistant_gateway.team_view_tasks import GatewayTeamViewTasks
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger

    def _identity_provider() -> Any:
        host = getattr(message_host, "host", None)
        live = getattr(host, "live", None)
        identity = getattr(live, "identity", None) if live is not None else None
        if identity is None and host is not None:
            # Support test doubles that expose ``host.identity`` directly without ``host.live``.
            try:
                identity = getattr(host, "identity", None)
            except AssertionError:
                identity = None
        if identity is None or not getattr(message_host, "_joined", False):
            raise GatewayHostUnavailable("The gateway has not joined the installation yet.")
        return identity

    staged_reader = gateway_staged_attachment_reader(config)

    def _load_attachment_bytes(attachment: Any) -> bytes:
        record = (
            delivery_service.get_attachment(attachment.attachment_id)
            if delivery_service is not None
            else None
        )
        local_path = (
            record.local_path
            if record is not None and getattr(record, "local_path", None)
            else None
        )
        if not local_path:
            raise FileNotFoundError(
                f"Gateway has no local upload copy for attachment {attachment.attachment_id!r}."
            )
        expected_sha = (
            record.sha256
            if record is not None and getattr(record, "sha256", None)
            else attachment.sha256
        )
        return staged_reader.read_bytes(local_path, expected_sha)

    def _stage_outbound_blob(
        data: bytes,
        *,
        filename: Optional[str],
        content_type: Optional[str],
        kind: str,
        caption: Optional[str],
        person_id: Optional[str],
    ) -> Any:
        return stage_verified_blob_attachment(
            data,
            filename=filename,
            content_type=content_type,
            kind=kind,
            caption=caption,
            config=config,
            person_id=person_id,
        )

    scope = f"gateway:{message_host.runtime_id}:{config.manager.team_id}"
    team_view_tasks = GatewayTeamViewTasks(config.manager.team_id, logger=logger)
    bridge = create_gateway_protocol1_work_bridge(
        team_id=config.manager.team_id,
        edge_ids=edge_ids,
        outbox_repository=Protocol1DurableOutboxRepository(state_storage_settings),
        replay_ledger=Protocol1ReplayLedger(state_storage_settings, receiver_scope=scope),
        js=jetstream_provider_for_message_host(message_host),
        owner_scope=scope,
        projection=projection,
        requests=requests,
        manager_client=manager_client,
        identity_provider=_identity_provider,
        admin_targets_resolver=lambda: _resolve_admin_targets(
            config=config,
            session_repository=session_repository,
            identity_repository=identity_repository,
            delivery_refs=getattr(projection, "_delivery_refs", None),
        ),
        person_id_resolver=_person_references(config).person_id,
        tool_setup_repository=tool_setup_repository,
        team_view_tasks=team_view_tasks,
        blob_store=gateway_blob_store(
            message_host,
            timeout_seconds=30.0,
            team=config.manager.team_id,
        ),
        attachment_bytes_loader=_load_attachment_bytes,
        outbound_attachment_stager=_stage_outbound_blob,
        on_stopped=getattr(runtime, "record_stopped_receiver", None),
        on_started=getattr(runtime, "clear_stopped_receiver", None),
        is_closing=lambda: bool(getattr(runtime, "is_closing", False)),
        logger=logger,
    )
    message_host.observe_team_tasks(team_view_tasks)
    message_host.attach_work_bridge(bridge)
    return bridge


def _gateway_service_tasks(gateway: "UserGateway") -> list[asyncio.Task[Any]]:
    """Start optional background loops owned by the gateway's application services."""

    stop_event = gateway._stop_event
    tasks = [
        asyncio.create_task(
            gateway._maintenance_schedules.run(stop_event),
            name="gateway_maintenance_schedule_retry_loop",
        ),
        asyncio.create_task(
            gateway._deferred_delivery_application.run(stop_event),
            name="gateway_delivery_loop",
        ),
        asyncio.create_task(
            gateway.stored_data.uploads.run(stop_event),
            name="gateway_upload_retention_loop",
        ),
        asyncio.create_task(
            _history_cleanup(gateway.config, gateway.state_store, gateway.access_inbox).run(stop_event),
            name="gateway_history_cleanup_loop",
        ),
        asyncio.create_task(
            gateway.stored_data.usage.run(stop_event),
            name="gateway_storage_usage_loop",
        ),
        asyncio.create_task(
            gateway._person_lifecycle.run_pending_departure_refs_loop(stop_event),
            name="gateway_departure_refs_retry_loop",
        ),
    ]
    tasks.extend(
        _access_maintenance_tasks(
            gateway.config,
            access_inbox=gateway.access_inbox,
            broker=gateway._secure_broker,
            tool_setups=gateway._credential_workflow.tool_setups,
            credential_workflow=gateway._credential_workflow,
            status_page=gateway.application.status,
            stop_event=stop_event,
            # With a team view the lead follower sends them once the records name the lead.
            resend_kept_results_at_start=gateway._team_lead is None,
        )
    )
    if gateway._activity_notices.enabled:
        tasks.append(
            asyncio.create_task(
                gateway._activity_notices.run(stop_event),
                name="gateway_activity_plan_notice_loop",
            )
        )
    return tasks


def _manager_id_provider(gateway: Any, fallback: Optional[str]) -> Callable[[], Optional[str]]:
    def _current_manager_id() -> Optional[str]:
        manager_client = getattr(gateway, "_manager_client", None)
        if manager_client is not None and manager_client.manager_id:
            return str(manager_client.manager_id)
        return fallback

    return _current_manager_id


def _live_agent_check(team_view: Any) -> Optional[Callable[[str], bool]]:
    if team_view is None:
        return None
    return lambda agent_id: agent_id in team_view.live_ids()


class UserGateway:
    """User-facing NATS gateway with delivery and autonomy services."""

    def __init__(
        self,
        config: GatewayInstanceConfig,
        *,
        output_sink: Optional[OutputSink] = None,
        event_sink: Optional[EventSink] = None,
        state_store: Optional[GatewayStateStore] = None,
        state_storage_settings: Optional[StorageSettings] = None,
        clock: GatewayClock | None = None,
        id_generator: GatewayIdGenerator | None = None,
        manager_runtime: GatewayManagerRuntime | None = None,
        event_output: GatewayEventOutput | None = None,
        private_authorizer: GatewayPrivateResourceAuthorizer | None = None,
        secure_broker: GatewaySecureBroker | None = None,
        activity_source: GatewayActivitySource | None = None,
        team_services: GatewayTeamServices | None = None,
        token_signer: Any = None,
        protocol1_work_bridge: Any = None,
    ):
        self.config = config
        self._logger = logger
        self._clock = clock or SystemGatewayClock()
        self._id_generator = id_generator or UuidGatewayIdGenerator()
        resolved_manager_runtime = (
            manager_runtime or NatsGatewayManagerRuntime.from_gateway_config(config)
        )
        self._compat_event_output: CallbackGatewayEventOutput | None = None
        if event_output is None:
            self._compat_event_output = CallbackGatewayEventOutput(
                logger=logger,
                output_sink=output_sink,
                event_sink=event_sink,
            )
            self._event_output: GatewayEventOutput = self._compat_event_output
        else:
            self._event_output = event_output
        self._state_storage_settings = state_storage_settings or (
            state_store.storage_settings
            if state_store is not None
            else config.state_storage_settings
        )
        resolved_state_store = state_store or GatewayStateStore(
            self._state_storage_settings.sqlite_path or "",
            logger_=logger,
            storage_settings=self._state_storage_settings,
        )
        self.state_store = resolved_state_store
        self.identity_repository: IdentityRepository = (
            resolved_state_store.identity_repository
        )
        self.session_repository: SessionRepository = (
            resolved_state_store.session_repository
        )
        self.request_repository: RequestRepository = (
            resolved_state_store.request_repository
        )
        self.delivery_repository: DeliveryRepository = (
            resolved_state_store.delivery_repository
        )
        self.tool_setup_repository: ToolSetupRepository = (
            resolved_state_store.tool_setup_repository
        )
        (
            self.transcript_repository,
            self._transcript_service,
            self._event_output,
        ) = _compose_transcript_runtime(
            state_store=resolved_state_store,
            session_repository=self.session_repository,
            id_generator=self._id_generator,
            event_output=self._event_output,
            resolve_display_name=_owner_display_name_resolver(self.identity_repository, config),
            proactive_base_session_key=config.heartbeat.session_key,
            default_owner_canonical_user_id=config.user.canonical_user_id,
        )
        ownership_bootstrap = ConfigGatewayOwnershipBootstrap(
            config=config,
            state_store=self.state_store,
            storage_settings=self._state_storage_settings,
            identity_repository=self.identity_repository,
            clock=self._clock,
            logger=logger,
        )
        self._private_authorizer = (
            private_authorizer or OwnershipPrivateResourceAuthorizer()
        )
        self._session_service = GatewaySessionService(
            repository=self.session_repository,
            id_generator=self._id_generator,
            authorizer=self._private_authorizer,
            team_id=config.manager.team_id,
            logger=logger,
        )
        identity_users = config.gateway.users
        self._identity_secrets = SystemGatewayIdentitySecrets()
        self._identity_service = GatewayIdentityService(
            repository=self.identity_repository,
            unit_of_work_factory=self.state_store,
            authorizer=MembershipRoleIdentityAuthorizer(),
            secrets=self._identity_secrets,
            clock=self._clock,
            settings=GatewayIdentitySettings(
                enabled=identity_users.enabled,
                allow_newuser_registration=(identity_users.allow_newuser_registration),
                web_user_tokens_enabled=(identity_users.web_user_tokens_enabled),
                web_user_token_ttl_days=(identity_users.web_user_token_ttl_days),
                web_user_invite_ttl_seconds=(
                    identity_users.web_user_invite_ttl_seconds
                ),
                link_code_ttl_seconds=identity_users.link_code_ttl_seconds,
                default_timezone=config.user.timezone,
                team_id=config.gateway.team_id,
                web_chat_url=(
                    f"{config.internal_website_base_url.rstrip('/')}/webchat"
                ),
            ),
            people_directory=ownership_bootstrap.people_directory,
            ensure_default_identity=ownership_bootstrap.seed_default_user,
            logger=logger,
        )
        heartbeat_source_id = config.heartbeat.source_id or operational_id(
            HEARTBEAT_SOURCE_ID_PREFIX,
            config.instance_name,
        )
        heartbeat_schedule_id = config.heartbeat.schedule_id or operational_id(
            HEARTBEAT_SCHEDULE_ID_PREFIX,
            config.instance_name,
        )
        schedule_delivery_refs = gateway_delivery_refs(config)
        self._request_context_service = GatewayRequestContextService(
            settings=GatewayRequestContextSettings(
                instance_name=config.instance_name,
                team_id=config.manager.team_id,
                default_canonical_user_id=config.user.canonical_user_id,
                default_display_name=config.user.display_name,
                default_timezone=config.user.timezone,
                heartbeat_source_id=heartbeat_source_id,
                users_enabled=identity_users.enabled,
            ),
            identity=self._identity_service,
            token_signer=(
                token_signer
                if token_signer is not None
                else getattr(resolved_manager_runtime, "message_host", None)
            ),
            person_ref_resolver=ownership_bootstrap.people_directory.person_ref,
            delivery_refs=schedule_delivery_refs,
        )
        self._request_service = GatewayRequestService(
            repository=self.request_repository,
            unit_of_work_factory=self.state_store,
            logger=logger,
        )
        # Agent questions wait in line per chat and expire after the same
        # time the gateway waits for a request's reply.
        self._pending_questions = GatewayPendingQuestions(
            repository=self.request_repository,
            sessions=self.session_repository,
            event_output=self._event_output,
            clock=self._clock,
            timeout_seconds=float(config.manager.request_timeout_seconds),
            logger=logger,
        )
        self._delivery_service = GatewayDeliveryService(
            repository=self.delivery_repository,
            unit_of_work_factory=self.state_store,
        )
        # Seeds the first user and copies everyone's standing for the
        # scheduler before connect() can send a maintenance schedule.
        ownership_bootstrap.prepare_people()
        ownership_bootstrap.reconcile_legacy_ownership()

        self._background_tasks: list[asyncio.Task] = []
        self._stop_event = asyncio.Event()
        self._started = False
        self._delivery_preferences = ConfigGatewayDeliveryPreferences(
            config=config,
            logger=logger,
        )
        transition_settings = GatewayManagerTransitionSettings(
            assistant_display_name=config.assistant.display_name,
            unavailable_message_template=(
                config.assistant.unavailable_message_template
                or DEFAULT_UNAVAILABLE_MESSAGE_TEMPLATE
            ),
            available_message_template=(
                config.assistant.available_message_template
                or DEFAULT_AVAILABLE_MESSAGE_TEMPLATE
            ),
            unavailable_message_fallback=DEFAULT_UNAVAILABLE_MESSAGE_TEMPLATE,
            available_message_fallback=DEFAULT_AVAILABLE_MESSAGE_TEMPLATE,
            enabled_fallback_channels=tuple(
                channel
                for channel, enabled in (
                    (DELIVERY_CHANNEL_DISCORD, config.interactive_apps.discord.enabled),
                    (
                        DELIVERY_CHANNEL_TELEGRAM,
                        config.interactive_apps.telegram.enabled,
                    ),
                    (
                        DELIVERY_CHANNEL_WHATSAPP,
                        config.interactive_apps.whatsapp.enabled,
                    ),
                    (DELIVERY_CHANNEL_SIGNAL, config.interactive_apps.signal.enabled),
                    (DELIVERY_CHANNEL_PHOTON, config.interactive_apps.photon.enabled),
                )
                if enabled
            ),
            telegram_pause_polling=(
                config.interactive_apps.telegram.manager_offline_policy
                == "pause_telegram_polling"
            ),
        )
        self._delivery_presentation = GatewayDeliveryPresentation()
        self._delivery_attachments = ConfigGatewayDeliveryAttachmentResolver(
            config=config,
            logger=logger,
        )
        self._delivery_projection = _build_delivery_projection(
            config=config,
            sessions=self.session_repository,
            session_service=self._session_service,
            delivery=self._delivery_service,
            presentation=self._delivery_presentation,
            attachments=self._delivery_attachments,
            delivery_preferences=self._delivery_preferences,
            delivery_refs=schedule_delivery_refs,
            users_enabled=identity_users.enabled,
            manager_id_provider=_manager_id_provider(self, config.manager.manager_agent_id),
            identity_repository=self.identity_repository,
            id_generator=self._id_generator,
            resolve_display_name=_owner_display_name_resolver(self.identity_repository, config),
        )
        self._manager_client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(
                instance_name=config.instance_name,
                user_display_name=config.user.display_name,
                team_id=config.manager.team_id,
                manager_named_agent_type=config.manager.named_agent_type,
                response_route=config.manager.response_queue_name,
                initial_manager_id=config.manager.manager_agent_id,
                # A leftover reply is retried as the response receiver retries a message.
                leftover_attempts=int(config.transport.max_deliver or 1),
                leftover_retry_seconds=HANDLING_RETRY_DELAY_SECONDS,
            ),
            id_generator=self._id_generator,
            logger=logger,
            runtime=resolved_manager_runtime,
            write_manager_route=ConfigGatewayManagerRouteWriter(config),
            trace_enabled=lambda: is_reply_routing_trace_enabled(config.agent.debug),
        )
        self.protocol1_work_bridge = (
            protocol1_work_bridge
            if protocol1_work_bridge is not None
            else _gateway_protocol1_work_bridge(
                config,
                runtime=resolved_manager_runtime,
                state_storage_settings=self._state_storage_settings,
                projection=self._delivery_projection,
                requests=self._request_service,
                manager_client=self._manager_client,
                session_repository=self.session_repository,
                identity_repository=self.identity_repository,
                tool_setup_repository=self.tool_setup_repository,
                delivery_service=self._delivery_service,
            )
        )
        self.proactive_delivery = GatewayProactiveDeliveryApplication(
            settings=GatewayProactiveDeliverySettings(
                instance_name=config.instance_name,
                session_key=config.heartbeat.session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
                users_enabled=identity_users.enabled,
            ),
            targets=self._delivery_preferences,
            sessions=self._session_service,
            manager=self._manager_client,
            event_output=self._event_output,
            # Team schedules move to another administrator when the first user leaves.
            team_work_owner=self._identity_service.team_work_owner,
        )
        self._maintenance_schedules = GatewayMaintenanceScheduleApplication(
            settings=GatewayMaintenanceScheduleSettings(
                instance_name=config.instance_name,
                response_route=config.manager.response_queue_name,
                user_display_name=config.user.display_name,
                request_timezone=config.user.timezone,
                default_owner_canonical_user_id=config.user.canonical_user_id,
                heartbeat=GatewayHeartbeatScheduleSettings(
                    enabled=config.heartbeat.enabled,
                    source_id=heartbeat_source_id,
                    schedule_id=heartbeat_schedule_id,
                    interval_seconds=config.heartbeat.interval_seconds,
                ),
                specialist_schedules=(_memory_review_schedules(config), _knowledge_curation_schedules(config)),
                # The manager creates this schedule; the gateway refreshes its
                # person and roles (application/maintenance_schedules.py).
                internal_improvement=GatewayInternalImprovementScheduleSettings(
                    schedule_id=internal_improvement_schedule_id(config.manager.team_id),
                    schedule_name=internal_improvement_schedule_name(config.manager.team_id),
                    interval_seconds=int(
                        configured_review_interval_seconds(config.agent.schedule_maintenance)
                    ),
                ),
            ),
            proactive_sessions=self.proactive_delivery,
            person_sessions=GatewayPersonMaintenanceSessions(
                settings=GatewayPersonMaintenanceSettings(
                    team_id=config.gateway.team_id,
                    users_enabled=identity_users.enabled,
                    default_owner_canonical_user_id=config.user.canonical_user_id,
                ),
                identity=self.identity_repository,
                sessions=self._session_service,
                session_repository=self.session_repository,
                proactive_sessions=self.proactive_delivery,
                logger=logger,
            ),
            request_context=self._request_context_service,
            delivery=self._delivery_service,
            manager=self._manager_client,
            id_generator=self._id_generator,
            team_commands=(
                schedule_team_commands := _team_commands(
                    resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
                )
            ),
            delivery_refs=schedule_delivery_refs,
            logger=logger,
        )
        from storage.schedule_repository import create_schedule_repository

        self._schedule_application = GatewayScheduleApplication(
            settings=GatewayScheduleSettings(
                instance_name=config.instance_name,
                response_route=config.manager.response_queue_name,
                user_display_name=config.user.display_name,
                request_timezone=config.user.timezone,
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
                manager_unavailable_text=transition_settings.unavailable_notice(),
                team_id=config.manager.team_id,
            ),
            sessions=self._session_service,
            request_context=self._request_context_service,
            delivery=self._delivery_service,
            manager=self._manager_client,
            team_commands=schedule_team_commands,
            delivery_refs=schedule_delivery_refs,
            id_generator=self._id_generator,
            # The schedule, MCP and procedure controls share one check of who
            # may make platform changes directly (PersonChangeCheck).
            person_changes=(
                person_changes := PersonChangeCheck(config, MembershipRoles(self.identity_repository))
            ),
            kind_defaults_store=create_schedule_repository(config.manager_storage_settings),
            available_agent_types=lambda: sorted(
                {
                    *(
                        str(item.get("named_agent_type") or "").strip()
                        for item in configured_agent_classes(config)
                    ),
                    str(config.manager.named_agent_type or "").strip(),
                }
                - {""}
            ),
        )
        self._person_changes = person_changes
        self._deferred_delivery_application = GatewayDeferredDeliveryApplication(
            settings=GatewayDeferredDeliverySettings(
                instance_name=config.instance_name,
                response_route=config.manager.response_queue_name,
            ),
            delivery=self._delivery_service,
            sessions=self.session_repository,
            manager=self._manager_client,
            event_output=self._event_output,
            clock=self._clock,
            protocol1_work=self.protocol1_work_bridge,
            logger=logger,
        )
        self._unsolicited_delivery = GatewayUnsolicitedDeliveryApplication(
            settings=GatewayUnsolicitedDeliverySettings(
                requester_timezone=config.user.timezone,
            ),
            requests=self._request_service,
            questions=self._pending_questions,
            sessions=self.session_repository,
            projection=self._delivery_projection,
            presentation=self._delivery_presentation,
            delivery=self._delivery_service,
            policies=self._delivery_preferences,
            receipts=self._deferred_delivery_application,
            event_output=self._event_output,
            clock=self._clock,
            logger=logger,
            on_request_finished=lambda: self._thread_guidance.wake(),
        )
        self._local_responses = GatewayLocalResponseFactory(
            settings=GatewayLocalResponseSettings(
                instance_name=config.instance_name,
                response_route=config.manager.response_queue_name,
            ),
            id_generator=self._id_generator,
        )
        # A busy thread's later messages are guidance for its running request.
        self._thread_guidance = GatewayThreadGuidance(
            settings=GatewayThreadGuidanceSettings(),
            requests=self._request_service,
            sessions=self.session_repository,
            manager=self._manager_client,
            request_context=self._request_context_service,
            local_responses=self._local_responses,
            event_output=self._event_output,
            clock=self._clock,
            team_commands=_team_commands(
                resolved_manager_runtime,
                team_services,
                references=ownership_bootstrap.people_directory,
                timeout_seconds=DEFAULT_GUIDANCE_STATUS_TIMEOUT_SECONDS,
            ),
            protocol1_work=self.protocol1_work_bridge,
            before_send_steer=lambda conv_id, person_id: self.access_inbox.withdraw_open_change_reviews_for_conversation(
                conv_id, person_id=person_id
            ),
            transcripts=self.transcript_repository,
            logger=logger,
        )
        signed_in = SignedInPerson(sessions=self.session_repository, request_context=self._request_context_service)
        # Who is live and who leads, from the team's records (None without a message host), the Team page, and
        # Web Chat's agent trail: who worked and works on each person's request (request_agents_service).
        self._team_view, self.team_presence, self.request_agents = _team_view_and_presence(
            config, resolved_manager_runtime, self._thread_guidance, self.request_repository
        )
        # Approving an MCP server stores grants through the Inbox's access
        # service (created below; looked up when a person approves).
        self.mcp_controls = GatewayMCPControls(
            config,
            person_changes=person_changes,
            signed_in=signed_in,
            access_requests=lambda: self.access_inbox.requests(),
        )
        self.procedures = GatewayInstalledProcedures(config, person_changes=person_changes, signed_in=signed_in)
        # Access reviews and notices (Phase 4 access model); its loop runs
        # with authorization on (_access_maintenance_tasks).
        self.access_inbox = build_gateway_access_inbox(
            config,
            identity_repository=self.identity_repository,
            session_repository=self.session_repository,
            proactive_sessions=self.proactive_delivery,
            event_output=self._event_output,
            protocol1_work=self.protocol1_work_bridge,
            person_ref_resolver=ownership_bootstrap.people_directory.person_ref,
            session_by_delivery_ref=lambda ref: self._delivery_projection.peek_session_for_delivery_ref(
                delivery_ref=ref
            ),
            logger=logger,
        )
        # Upload cleanup, people's storage notices, storage on the Status page
        # and their Settings page (_stored_data).
        self.stored_data = _stored_data(
            config, state_store=self.state_store, access_inbox=self.access_inbox, person_changes=person_changes
        )
        team_view_cache = getattr(
            getattr(resolved_manager_runtime, "message_host", None), "team_view_tasks", None
        )
        self._task_progress_service = GatewayTaskProgressService(
            settings=GatewayTaskProgressSettings(
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
            ),
            sessions=self._session_service,
            request_context=self._request_context_service,
            manager=self._manager_client,
            id_generator=self._id_generator,
            local_responses=self._local_responses,
            team_commands=_team_commands(
                resolved_manager_runtime,
                team_services,
                references=ownership_bootstrap.people_directory,
                timeout_seconds=TASK_PROGRESS_STATUS_TIMEOUT_SECONDS,
            ),
            delivery_refs=schedule_delivery_refs,
            team_view_cache=team_view_cache,
            person_ref_resolver=ownership_bootstrap.people_directory.active_person_ref,
            logger=logger,
        )
        self._secure_broker = (
            secure_broker
            or HttpGatewaySecureBroker.from_gateway_config(
                config,
                logger=logger,
            )
        )

        # One account link opener serves agent requests and the /link command.
        self._account_links = GatewayAccountLinks(
            broker=self._secure_broker,
            team_id=config.manager.team_id,
            clock=self._clock,
            logger=logger,
        )
        self._credential_workflow = GatewayCredentialWorkflow(
            settings=GatewayCredentialWorkflowSettings(
                gateway_instance_name=config.instance_name,
                user_display_name=config.user.display_name,
                assistant_display_name=config.assistant.display_name,
                team_id=config.manager.team_id,
                response_route=config.manager.response_queue_name,
                request_timezone=config.user.timezone,
            ),
            broker=self._secure_broker,
            account_links=self._account_links,
            team_roles=self._request_context_service.team_roles,
            manager_client=self._manager_client,
            session_repository=self.session_repository,
            tool_setup_repository=resolved_state_store.tool_setup_repository,
            collection_repository=resolved_state_store.credential_collection_repository,
            setup_states=self.access_inbox.setup_states(),
            request_service=self._request_service,
            clock=self._clock,
            event_output=self._event_output,
            # With a team view the route is the lead follower's (TeamLeadFollower); without one, the saved route.
            kept_results_wait_for_records=self._team_view is not None,
            protocol1_work=self.protocol1_work_bridge,
            is_team_shared_credential=lambda req: is_team_shared_credential_for_team(
                catalog=self.access_inbox.catalog(),
                access_store=self.access_inbox.access_store(),
                team_id=config.manager.team_id,
                credential_key=req.credential_key,
                service_name=req.service_name,
            ),
            logger=logger,
        )
        # An approved access proposal opens its account link forms for the
        # approver; the waiting task resumes once they end.
        self.access_inbox.tool_setups = self._credential_workflow.tool_setups
        self._clarification_core = GatewayClarificationCore(
            settings=GatewayClarificationSettings(
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
                manager_unavailable_text=transition_settings.unavailable_notice(),
            ),
            requests=self._request_service,
            questions=self._pending_questions,
            sessions=self._session_service,
            session_repository=self.session_repository,
            request_context=self._request_context_service,
            manager=self._manager_client,
            id_generator=self._id_generator,
            team_commands=_team_commands(
                resolved_manager_runtime,
                team_services,
                references=ownership_bootstrap.people_directory,
                timeout_seconds=TASK_PROGRESS_STATUS_TIMEOUT_SECONDS,
            ),
            protocol1_work=self.protocol1_work_bridge,
            is_agent_live=_live_agent_check(self._team_view),
            logger=logger,
        )
        self._credential_handoffs = ToolSetupHandoffs(
            workflow=self._credential_workflow,
            requests=self._request_service,
            sessions=self.session_repository,
            transcript=self._transcript_service,
            delivery_refs=getattr(self._delivery_projection, "_delivery_refs", None),
        )
        self._response_coordinator = GatewayResponseCoordinator(
            settings=GatewayResponseCoordinatorSettings(
                gateway_instance_name=config.instance_name,
                user_display_name=config.user.display_name,
                response_route=config.manager.response_queue_name,
                request_timezone=config.user.timezone,
                request_timeout_seconds=(config.manager.request_timeout_seconds),
            ),
            manager_client=self._manager_client,
            request_service=self._request_service,
            session_repository=self.session_repository,
            credential_workflow=self._credential_workflow,
            credential_handoffs=self._credential_handoffs,
            questions=self._pending_questions,
            reply_to_task_query=self._clarification_core.reply_to_task_query,
            render_envelope=self._delivery_presentation.render_envelope,
            resolve_attachments=self._delivery_attachments.resolve,
            manager_unavailable_text=transition_settings.unavailable_notice,
            on_request_finished=self._thread_guidance.wake,
            logger=logger,
        )
        self._clarification_application = GatewayClarificationApplication(
            core=self._clarification_core,
            questions=self._pending_questions,
            manager=self._manager_client,
            responses=self._response_coordinator,
            local_responses=self._local_responses,
            logger=logger,
        )
        self._operational_controls = GatewayOperationalControlApplication(
            settings=GatewayOperationalControlSettings(
                response_route=config.manager.response_queue_name,
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
            ),
            sessions=self._session_service,
            request_context=self._request_context_service,
            requests=self._request_service,
            manager=self._manager_client,
            id_generator=self._id_generator,
            team_commands=_team_commands(
                resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
            ),
            local_responses=self._local_responses,
            private_authorizer=self._private_authorizer,
            delivery_refs=schedule_delivery_refs,
            blobs=_knowledge_blobs(resolved_manager_runtime, team=config.manager.team_id),
            team_view_cache=team_view_cache,
            person_ref_resolver=ownership_bootstrap.people_directory.active_person_ref,
            logger=logger,
        )
        self.manager_transitions = GatewayManagerTransitionApplication(
            settings=transition_settings,
            sessions=self.session_repository,
            targets=self._delivery_preferences,
            proactive_sessions=self.proactive_delivery,
            maintenance=self._maintenance_schedules,
            # Sent on every team-lead-available transition (tool_setup.resend_kept_results).
            kept_results=self._credential_workflow.tool_setups,
            wake_credential_results=self._credential_workflow.wake_kept_results,
            manager=self._manager_client,
            responses=self._response_coordinator,
            event_output=self._event_output,
            logger=logger,
        )
        self.inbound_messages = GatewayInboundMessageApplication(
            delivery=self._unsolicited_delivery,
            unmatched_credential_handler=(
                self._response_coordinator.handle_unmatched_credential_request
            ),
        )
        self._team_lead = _bind_manager_client(self, self._team_view)
        self._interactive_submission_service = GatewayInteractiveSubmissionService(
            settings=GatewayInteractiveSubmissionSettings(
                response_route=config.manager.response_queue_name,
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
            ),
            sessions=self._session_service,
            session_repository=self.session_repository,
            request_context=self._request_context_service,
            requests=self._request_service,
            manager=self._manager_client,
            responses=self._response_coordinator,
            guidance=self._thread_guidance,
            progress=self._task_progress_service,
            local_responses=self._local_responses,
            id_generator=self._id_generator,
            refresh_delivery_preferences=self._delivery_preferences.refresh,
            transcript=self._transcript_service,
            # A newly added person's first-time setup (assistant_gateway.personal_setup).
            personal_setup=self.access_inbox.personal_setup,
            request_sent=self.request_agents.request_sent,
            protocol1_work=self.protocol1_work_bridge,
            logger=logger,
        )
        self.automated_submission = GatewayAutomatedSubmissionApplication(
            settings=GatewayAutomatedSubmissionSettings(
                instance_name=config.instance_name,
                response_route=config.manager.response_queue_name,
                default_timezone=config.user.timezone,
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
            ),
            sessions=self._session_service,
            request_context=self._request_context_service,
            requests=self._request_service,
            manager=self._manager_client,
            clock=self._clock,
            id_generator=self._id_generator,
            refresh_delivery_preferences=self._delivery_preferences.refresh,
            protocol1_work=self.protocol1_work_bridge,
        )
        # Disabling, removing and restoring people (assistant_gateway.person_departure).
        self._person_lifecycle = build_gateway_person_lifecycle(
            config,
            identity=self._identity_service,
            state_store=self.state_store,
            broker=self._secure_broker,
            access_requests=self.access_inbox.requests,
            person_schedules=self._maintenance_schedules,
            clock=self._clock,
            personal_setup=self.access_inbox.personal_setup,
            team_commands=_team_commands(
                resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
            ),
            references=ownership_bootstrap.people_directory,
            person_id_lookup=_person_references(config).person_id,
            team_data=_person_team_data(
                resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
            ),
            logger=logger,
        )
        self._command_operations = GatewayCommandOperationsApplication(
            settings=GatewayCommandOperationsSettings(
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
                manager_agent_id=config.manager.manager_agent_id,
            ),
            identity=self._identity_service,
            request_context=self._request_context_service,
            sessions=self._session_service,
            submission=self._interactive_submission_service,
            team_commands=_team_commands(
                resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
            ),
            pinned_memory=RuntimePinnedMemoryCodec(),
            private_authorizer=self._private_authorizer,
            person_lifecycle=self._person_lifecycle,
        )
        # Whose account agents use for each service: the /accounts command and
        # the web chat's Settings > Accounts tab read the same rows.
        self.account_sharing = GatewayAccountSharing(
            store=self.access_inbox.access_store,
            catalog=self.access_inbox.catalog,
            team_id=config.manager.team_id,
            send_notice=self.access_inbox.send_notice,
            setup=self.access_inbox.personal_setup.steps,
            display_name=self.access_inbox.display_name,
        )
        self.command_application = build_gateway_command_application(
            config=config,
            operations=self._command_operations,
            session_repository=self.session_repository,
            request_repository=self.request_repository,
            private_authorizer=self._private_authorizer,
            operational_controls=self._operational_controls,
            link_results=self._credential_workflow.link_results,
            schedule_controls=self._schedule_application,
            mcp_controls=self.mcp_controls,
            secure_broker=self._secure_broker,
            account_links=self._account_links,
            access=GatewayAccessCommands(
                requests=self.access_inbox.requests,
                person=self.access_inbox.person,
                review_url=self.access_inbox.review_url,
                authorization_enabled=config.authorization.enabled,
                data_folders=self.access_inbox.data_folders,
                protected_locations=tuple(self.access_inbox.protected_locations),
                file_sharing=self.access_inbox.file_sharing,
            ),
            account_sharing=self.account_sharing,
        )
        website_identity = WebsiteIdentityApplication(
            identity=self._identity_service,
            bootstrap_tokens=EnvironmentGatewayBootstrapTokenSource(
                config.interactive_apps.internal_website.web_chat_token_env_var
            ),
            settings=WebsiteIdentitySettings(
                bootstrap_canonical_user_id=(
                    str(config.user.canonical_user_id or "").strip() or None
                ),
                bootstrap_display_name=(
                    str(config.user.display_name or "").strip() or None
                ),
            ),
        )
        website_team_commands = _team_commands(
            resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
        )
        from assistant_gateway.application.website_tasks import ThreadCoordinationCache

        def awaiting_reply_sessions() -> frozenset[str]:
            return self._request_service.session_keys_for(
                self._manager_client.pending_response_correlation_ids()
            )

        async def awaiting_reply_sessions_async() -> frozenset[str]:
            # Snapshot in-memory _response_queues on the event loop (C24), then
            # offload only the SQLite request lookup to a worker thread (F3).
            pending_ids = self._manager_client.pending_response_correlation_ids()
            if not pending_ids:
                return frozenset()
            return await asyncio.to_thread(
                self._request_service.session_keys_for,
                pending_ids,
            )

        self._activity_source = (
            activity_source or HttpGatewayActivitySource.from_gateway_config(config)
        )
        from assistant_gateway.application.web_chat_live_progress import (
            WebChatLiveProgressService,
        )

        website_sessions = WebsiteSessionApplication(
            sessions=self._session_service,
            session_repository=self.session_repository,
            delivery_repository=self.delivery_repository,
            request_context=self._request_context_service,
            private_authorizer=self._private_authorizer,
            manager_agent_id=config.manager.manager_agent_id,
            team_id=config.manager.team_id,
            # Sessions whose request still waits for the agent's reply.
            awaiting_reply_session_keys=awaiting_reply_sessions,
            proactive_session_key=config.heartbeat.session_key,
            clock=self._clock,
            request_repository=self.request_repository,
            request_agents=self.request_agents,
            thread_coordination=ThreadCoordinationCache(website_team_commands, logger=logger),
            waiting_approvals=self.access_inbox,
        )
        website_live_progress = WebChatLiveProgressService(
            session_repository=self.session_repository,
            request_repository=self.request_repository,
            private_authorizer=self._private_authorizer,
            team_id=config.manager.team_id,
            awaiting_reply_session_keys=awaiting_reply_sessions_async,
            activity_source=self._activity_source,
            task_progress=self._task_progress_service,
            logger=logger,
        )
        website_operations = WebsiteOperationsApplication(
            team=self.team_presence,
            mcp=self.mcp_controls,
            event_output=self._event_output,
            operational_controls=self._operational_controls,
            team_commands=website_team_commands,
            schedules=self._schedule_application,
            memory_operations=self._command_operations,
            workspace_browser=WebsiteWorkspaceBrowser(
                workspace_root=config.workspace_path,
                authorizer=self._private_authorizer,
                team_id=config.manager.team_id,
            ),
            sessions=website_sessions,
        )
        self.application = WebsiteRuntimeApplication(
            workflows=create_access_workflow_page(config, self.access_inbox),
            access_inbox=self.access_inbox,
            settings=GatewayRuntimeApplicationSettings(
                default_session_key=config.user.default_session_key,
                default_owner_canonical_user_id=config.user.canonical_user_id,
            ),
            sessions=self._session_service,
            session_repository=self.session_repository,
            delivery_repository=self.delivery_repository,
            request_context=self._request_context_service,
            manager=self._manager_client,
            commands=self.command_application,
            progress=self._task_progress_service,
            clarification=self._clarification_application,
            schedules=self._schedule_application,
            deferred_delivery=self._deferred_delivery_application,
            submission=self._interactive_submission_service,
            access_reviews=GatewayAccessReviewControls(
                request_context=self._request_context_service,
                decider=self.access_inbox,
                logger=logger,
            ),
            web_identity=website_identity,
            web_sessions=website_sessions,
            web_operations=website_operations,
            web_transcripts=WebsiteTranscriptApplication(
                credential_actions=self._credential_handoffs.pending_for_owner,
                transcript=self._transcript_service,
                session_repository=self.session_repository,
                private_authorizer=self._private_authorizer,
                team_id=config.manager.team_id,
            ),
            procedures=self.procedures,
            # Administrators' Status page; its notice loop starts with the access maintenance tasks.
            status=StatusPage(
                config=config,
                model_key_status=lambda: self._secure_broker.get_model_key_status(),
                send_notice_once=self.access_inbox.send_notice_once,
                stopped_receivers=resolved_manager_runtime.stopped_receivers,
                storage=self.stored_data.capacity,
                person_storage_totals=self.stored_data.usage.status_findings,
                jetstream_usage=resolved_manager_runtime.jetstream_usage,
                queues=build_queue_capacity(config, storage=self.stored_data.capacity),
                team_streams=lambda: resolved_manager_runtime.team_streams(config.manager.team_id),
                admin_notify_no_target_events=(
                    self.protocol1_work_bridge.admin_notify_no_target_events
                    if self.protocol1_work_bridge is not None
                    and hasattr(self.protocol1_work_bridge, "admin_notify_no_target_events")
                    else (lambda: ())
                ),
                # Without a team view (command-line runs) the gateway does not judge the team (review F11).
                **(
                    {"team_findings": self._team_view.team_findings, "agent_findings": self._team_view.agent_findings}
                    if self._team_view is not None
                    else {}
                ),
            ),
            # People's Knowledge page; the team services answer it (team_services.knowledge).
            knowledge=GatewayKnowledgePages(
                team_commands=_team_commands(
                    resolved_manager_runtime, team_services, references=ownership_bootstrap.people_directory
                ),
                # Naming editors only reads the people copy; commands make it current first.
                references=_person_references(config),
                display_name=self.access_inbox.display_name,
                enabled=config.agent.knowledge.enabled,
                blobs=_knowledge_blobs(resolved_manager_runtime, team=config.manager.team_id),
                write_limits=config.agent.knowledge.limits,
                sensitive_rules=SensitiveContentRules.from_patterns(
                    (pattern.name, pattern.pattern)
                    for pattern in config.agent.knowledge.sensitive_content.blocked_patterns
                ),
                team_id=config.manager.team_id,
            ),
            accounts=self.account_sharing,
            file_retention=self.stored_data.settings,
            execution_ssh=_execution_ssh(
                config,
                person_changes=person_changes,
                broker=self._secure_broker,
            ),
            live_progress=website_live_progress,
        )
        activity_notice_routing = GatewayActivityNoticeRoutingApplication(
            sessions=self.session_repository,
            proactive_sessions=self.proactive_delivery,
            event_output=self._event_output,
        )
        self._activity_notices = GatewayActivityNoticeCoordinator(
            source=self._activity_source,
            resolve_session=activity_notice_routing.resolve_session,
            emit_notice=activity_notice_routing.emit_notice,
            poll_interval_seconds=max(
                ACTIVITY_NOTICE_POLL_SECONDS,
                config.activity_collector.flush_interval_seconds,
            ),
            logger=logger,
        )

    def bind_event_sink(self, value: EventSink | None) -> None:
        """Bind the interactive adapter output during runtime composition."""

        if self._compat_event_output is None:
            raise RuntimeError(
                "event_sink cannot replace an explicitly configured GatewayEventOutput"
            )
        self._compat_event_output.event_sink = value

    async def connect(self, *, start_services: bool = True) -> None:
        if self._started:
            return
        await self._manager_client.connect()
        await _follow_team_lead_at_start(self._team_lead, self._manager_client)
        self._clarification_core.expire_stale_on_startup()
        self._started = True
        self._stop_event.clear()
        self.manager_transitions.start()
        # Message routing, not an optional service: held guidance must reach
        # its request (or the person must hear it did not) in every mode,
        # and chats must go to the team lead the records name.
        self._background_tasks = [
            asyncio.create_task(
                self._thread_guidance.run(self._stop_event),
                name="gateway_held_guidance_loop",
            ),
            *_team_lead_tasks(self._team_lead, self._stop_event),
            # Records which agents worked on each request; message routing's part of the agent trail.
            asyncio.create_task(self.request_agents.run(self._stop_event), name="gateway_request_agents"),
        ]

        if start_services:
            await self._maintenance_schedules.ensure_all()
            self._background_tasks.extend(_gateway_service_tasks(self))

    async def close(self) -> None:
        self._stop_event.set()
        for task in self._background_tasks:
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)
        self._background_tasks = []
        # Before the page watches stop: a leftover passed on later could open a
        # page that nothing watches (reply_leftovers).
        await self._manager_client.stop_leftover_passes()
        await self._credential_workflow.close()
        self._credential_handoffs.clear()
        await self._activity_notices.close()
        self.access_inbox.close()
        self._person_changes.close()
        await self._manager_client.close()
        self.manager_transitions.stop()
        self._started = False

    async def __aenter__(self) -> "UserGateway":
        await self.connect()
        return self

    async def __aexit__(self, _exc_type, _exc, _tb) -> None:
        await self.close()
