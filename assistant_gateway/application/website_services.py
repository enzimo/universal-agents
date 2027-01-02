"""Website-only identity, session, and operational application services."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Sequence, Set as AbstractSet
import time
from dataclasses import dataclass, replace
from typing import Literal, Protocol, cast

from typing_extensions import TypeIs

from assistant_gateway.application.gateway_application import (
    GatewayApplicationResponse,
    GatewayDeliveryEvent,
    GatewaySession,
)
from assistant_gateway.application.command_operations import (
    GatewayPinnedMemoryConflictError,
    GatewayPinnedMemoryOperationResult,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.identity_service import GatewayIdentityService
from assistant_gateway.application.operational_control import (
    GatewayContextDebugControlRequest,
    GatewayOperationalControlApplication,
)
from assistant_gateway.application.ports import (
    GatewayClock,
    GatewayEventOutput,
    GatewayPrivateResourceAuthorizer,
)
from assistant_gateway.application.private_resources import (
    PRIVATE_ACTION_READ,
    PRIVATE_ACTION_UPDATE,
    RESOURCE_GATEWAY_ATTACHMENT,
    RESOURCE_GATEWAY_SESSION,
)
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestRoute,
)
from assistant_gateway.application.schedule_management import GatewayScheduleApplication
from assistant_gateway.application.runtime_application import (
    gateway_response_view,
    gateway_session_view,
)
from assistant_gateway.application.saved_ask_redirect import (
    is_reserved_knowledge_ask_alias as _is_reserved_knowledge_ask_alias,
    knowledge_ask_alias_candidates as _knowledge_ask_alias_candidates,  # noqa: F401
    knowledge_ask_all_alias_candidates,
    knowledge_ask_thread_code as knowledge_ask_thread_code,
)
from assistant_gateway.application.session_service import (
    GatewaySessionRoute,
    GatewaySessionService,
)
from assistant_gateway.application.transient_presentation import PendingCredentialAction
from assistant_gateway.application.archived_thread_redirect import (
    resolve_web_chat_session_title,
)
from assistant_gateway.application.ask_conversation_pages import saved_knowledge_page_url
from assistant_gateway.application.transcript_service import (
    GatewayTranscriptService,
    summarize_knowledge_view,
)
from access_control.ownership import (
    PRIVATE_READ,
    RESOURCE_CONVERSATION,
    private_access,
)
from custom_messages.contracts.knowledge_view_v1 import KnowledgeView
from ua_kernel.gateway_domain.sessions import (
    LockSavedAskSessionOutcome,
    ParallelSettingOutcome,
    SavedAskSessionLockedError,
    SessionAliasAlreadyExistsError,
    ThreadHiddenAs,
)
from assistant_gateway.application.website_application import (
    KNOWLEDGE_ASK_THREAD_PREFIX,
    WEB_CHAT_THREAD_LIST_LIMIT,
    ArchivedThreadCursorError,
    AskSessionSaveTarget,
    AskSessionSnapshotV1,
    AskTranscriptAttachmentSnapshotV1,
    AskTranscriptMessageSnapshotV1,
    KnowledgeAskSessionResult,
    WebChatParallelSettingResult,
    WebChatSavedAskSessionV1,
    WebSavedAskSessionLockOutcome,
    WebSavedAskSessionLockResult,
    WebChatThreadAction,
    WebChatThreadPlacementResult,
    ActivatedWebEnrollmentTokenV1,
    WEB_CHAT_CHAT_ID,
    WebChatThreadCoordinationV1,
    WebChatThreadStatesV1,
    WebChatThreadWorkingV1,
    WebChatWorkingAgentV1,
    web_chat_threads_revision,
    GatewayAttachmentContent,
    GatewayGeneratedSiteSession,
    GatewayReservedSessionAliasError,
    GatewaySessionAliasConflict,
    GatewayWorkspaceFileContent,
    GatewayWorkspaceFileDownload,
    GatewayWebChatIdentity,
    IssuedWebEnrollmentTokenV1,
    WebHostedMCPServerListV1,
    WebHostedMCPServerListRequestV1,
    WebMCPConnectionDecisionRequestV1,
    WebMCPConnectionDecisionResultV1,
    WebMCPConnectionListRequestV1,
    WebMCPConnectionListV1,
    WebMCPLifecycleRequestV1,
    WebMCPLifecycleResultV1,
    WebMemoryListRequestV1,
    WebMemoryCreateRequestV1,
    WebMemoryListV1,
    WebMemoryConflictError,
    WebMemoryMutationRequestV1,
    WebMemoryMutationResultV1,
    WebMemoryV1,
    WebObjectiveControlRequestV1,
    WebObjectiveControlResultV1,
    WebObjectiveListV1,
    WebObjectiveV1,
    WebScheduleControlRequestV1,
    WebScheduleControlResultV1,
    WebScheduleKindDefaultControlRequestV1,
    WebScheduleKindDefaultControlResultV1,
    WebScheduleKindDefaultV1,
    WebScheduleListV1,
    WebScheduleV1,
    WebScheduleWorkerAssignmentV1,
    WebAppearanceV1,
    WebTeamMemberListV1,
    WebTranscriptAttachmentV1,
    WebTranscriptEventPageV1,
    WebTranscriptHistoryPageV1,
    WebTranscriptKnowledgeViewSummaryV1,
    WebTranscriptMessageV1,
    WebWorkspaceDirectoryV1,
    WebWorkspaceFileV1,
)
from assistant_gateway.application.workspace_browser import (
    GatewayWorkspaceAccess,
    WebsiteWorkspaceBrowser,
)
from assistant_gateway.application.request_agents_service import GatewayRequestAgents, agent_name
from assistant_gateway.application.web_chat_threads import (
    InvalidThreadPlacement,
    NeedsYouReason,
    ThreadListState,
    WaitingApproval,
    WebChatThread,
    snooze_wake_time,
    thread_list_state,
    web_chat_thread,
)
from ua_kernel.gateway_domain.sessions import SessionListRecord, SessionRecord, WebChatThreadRecord
from ua_kernel.gateway_domain.transcript import (
    TRANSCRIPT_ROLE_USER,
    TRANSCRIPT_SOURCE_ACCESS_REVIEW,
    TRANSCRIPT_SOURCE_CLIENT_REQUEST,
    TRANSCRIPT_SOURCE_GATEWAY_LOCAL_RESPONSE,
    GatewayTranscriptMessage,
)
from ua_kernel.gateway_domain.repositories import (
    DeliveryRepository,
    RequestRepository,
    SessionRepository,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE
from custom_messages.contracts.control_v1 import PINNED_MEMORY_SORT_NEWEST, PinnedMemoryCommandPayload, PinnedMemoryFactPayload
from custom_messages.enums import ScheduleManagementClass
from assistant_gateway.application.website_application import (
    WebTaskListRequestV1, WebTaskListV1, WebTaskControlRequestV1, WebTaskControlResultV1,
)
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.application.website_tasks import (
    ThreadCoordinationCache,
    control_tasks,
    list_tasks,
    web_task_claims,
    web_task_waiting_for,
)
from runtime_settings.appearance import DarkMetalAppearanceSettings, retired_dark_keys

LOGGER = logging.getLogger(__name__)
_ARCHIVED_THREAD_CURSOR_VERSION = 1
_ARCHIVED_THREAD_CURSOR_MAX_CHARS = 1000
_ARCHIVED_CURSOR_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


def _encode_archived_thread_cursor(*, updated_at: str, session_key: str) -> str:
    raw = json.dumps(
        {
            "kind": "archived_threads",
            "session_key": session_key,
            "updated_at": updated_at,
            "v": _ARCHIVED_THREAD_CURSOR_VERSION,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _decode_archived_thread_cursor(cursor: str | None) -> tuple[str, str] | None:
    if not cursor:
        return None
    text = str(cursor).strip()
    if not text or len(text) > _ARCHIVED_THREAD_CURSOR_MAX_CHARS:
        raise ArchivedThreadCursorError("Archived thread cursor is malformed.")
    try:
        padded = text + ("=" * (-len(text) % 4))
        payload = json.loads(
            base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        )
    except (ValueError, UnicodeError, json.JSONDecodeError) as exc:
        raise ArchivedThreadCursorError("Archived thread cursor is malformed.") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("v") != _ARCHIVED_THREAD_CURSOR_VERSION
        or payload.get("kind") != "archived_threads"
    ):
        raise ArchivedThreadCursorError("Archived thread cursor is unsupported.")
    updated_at = payload.get("updated_at")
    session_key = payload.get("session_key")
    if (
        not isinstance(updated_at, str)
        or not updated_at.strip()
        or _ARCHIVED_CURSOR_CONTROL_CHAR_RE.search(updated_at)
        or not isinstance(session_key, str)
        or not session_key.strip()
        or _ARCHIVED_CURSOR_CONTROL_CHAR_RE.search(session_key)
    ):
        raise ArchivedThreadCursorError("Archived thread cursor values are invalid.")
    try:
        updated_at.encode("utf-8")
        session_key.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ArchivedThreadCursorError("Archived thread cursor values are invalid.") from exc
    return updated_at, session_key
# A failure to read who works on a person's threads is logged at most this often per person (``_with_agents``).
AGENTS_FAILURE_LOG_SECONDS = 60.0
# A failure to read waiting approvals for a person's threads is logged at most this often per person.
APPROVALS_FAILURE_LOG_SECONDS = 60.0
_APPROVALS_FAILURE_LOG_MAX = 1024


class WebsiteWaitingApprovals(Protocol):
    """Waiting approvals the signed-in person may decide (``assistant_gateway.access_inbox``)."""

    def list_waiting_approvals_for_person(
        self,
        person_id: str,
        *,
        conversation_ids: AbstractSet[str] | None = None,
        announced_request_ids: Callable[[Sequence[str]], AbstractSet[str]] | None = None,
    ) -> Sequence[WaitingApproval]: ...


class GatewayBootstrapTokenSource(Protocol):
    """Read the current bootstrap browser credential at the infrastructure edge."""

    def read(self) -> str | None: ...


class WebsiteTeamPresence(Protocol):
    """Live team presence and defined agent classes (``assistant_gateway.team_presence``)."""

    def list_web_chat_team_members(self, *, presence_only: bool = False) -> WebTeamMemberListV1: ...


class WebsiteMCPControls(Protocol):
    """People's MCP connection and hosted-server controls (``assistant_gateway.mcp_controls``)."""

    def list_web_chat_mcp_connections(
        self,
        request: WebMCPConnectionListRequestV1,
    ) -> WebMCPConnectionListV1: ...

    def list_web_chat_hosted_mcp_servers(
        self,
        request: WebHostedMCPServerListRequestV1,
    ) -> WebHostedMCPServerListV1: ...

    def decide_web_chat_mcp_connection(
        self,
        request: WebMCPConnectionDecisionRequestV1,
    ) -> WebMCPConnectionDecisionResultV1: ...

    async def control_web_chat_mcp_lifecycle(
        self,
        request: WebMCPLifecycleRequestV1,
    ) -> WebMCPLifecycleResultV1: ...


class WebsitePinnedMemoryOperations(Protocol):
    """Manager-backed pinned-memory operations needed by Website Settings."""

    async def execute_pinned_memory_operation(
        self,
        *,
        command: PinnedMemoryCommandPayload,
        session_key: str,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: str | None,
        canonical_user_id: str,
    ) -> GatewayPinnedMemoryOperationResult: ...


@dataclass(frozen=True)
class WebsiteIdentitySettings:
    """Bootstrap identity shown when browser authentication uses the host token."""

    bootstrap_canonical_user_id: str | None
    bootstrap_display_name: str | None


class WebsiteIdentityApplication:
    """Own browser authentication and enrollment over the identity service."""

    def __init__(
        self,
        *,
        identity: GatewayIdentityService,
        bootstrap_tokens: GatewayBootstrapTokenSource,
        settings: WebsiteIdentitySettings,
    ) -> None:
        self._identity = identity
        self._bootstrap_tokens = bootstrap_tokens
        self._settings = settings

    def authenticate_web_chat_token(
        self,
        raw_token: str,
    ) -> GatewayWebChatIdentity | None:
        resolved_user = self._identity.resolve_web_token(raw_token)
        if resolved_user is not None:
            return GatewayWebChatIdentity(
                auth_kind="user",
                canonical_user_id=resolved_user.user.canonical_user_id,
                display_name=resolved_user.user.display_name,
                credential_kind="user_token",
            )
        invited_user = self._identity.consume_web_invite(raw_token)
        if invited_user is not None:
            return GatewayWebChatIdentity(
                auth_kind="user",
                canonical_user_id=invited_user.user.canonical_user_id,
                display_name=invited_user.user.display_name,
                credential_kind="invite",
                enrollment_required=True,
                enrollment_label=(invited_user.web_invite_label or "Initial browser"),
            )
        expected = str(self._bootstrap_tokens.read() or "").strip()
        if not expected or not hmac.compare_digest(
            str(raw_token or "").encode("utf-8"),
            expected.encode("utf-8"),
        ):
            return None
        return GatewayWebChatIdentity(
            auth_kind="bootstrap",
            canonical_user_id=self._settings.bootstrap_canonical_user_id,
            display_name=self._settings.bootstrap_display_name,
            credential_kind="bootstrap_token",
        )

    def authenticate_workspace_token(
        self,
        raw_token: str,
    ) -> GatewayWebChatIdentity | None:
        """Resolve a registered user's Web Chat token or detect a bootstrap token without burning invites."""

        resolved_pair = self._identity.resolve_web_token_with_id(raw_token)
        if resolved_pair is not None:
            resolved_user, token_id = resolved_pair
            normalized_token_id = str(token_id or "").strip()
            if not normalized_token_id:
                LOGGER.warning(
                    "Refusing workspace token authentication with empty token_id. "
                    "event=workspace_api_missing_source_token_id canonical_user_id=%s",
                    resolved_user.user.canonical_user_id,
                )
                return None
            return GatewayWebChatIdentity(
                auth_kind="user",
                canonical_user_id=resolved_user.user.canonical_user_id,
                display_name=resolved_user.user.display_name,
                credential_kind="user_token",
                source_token_id=normalized_token_id,
            )
        expected = str(self._bootstrap_tokens.read() or "").strip()
        if not expected or not hmac.compare_digest(
            str(raw_token or "").encode("utf-8"),
            expected.encode("utf-8"),
        ):
            return None
        return GatewayWebChatIdentity(
            auth_kind="bootstrap",
            canonical_user_id=self._settings.bootstrap_canonical_user_id,
            display_name=self._settings.bootstrap_display_name,
            credential_kind="bootstrap_token",
        )

    def is_workspace_token_active(
        self,
        canonical_user_id: str,
        source_token_id: str,
    ) -> bool:
        """Read-only check that both the user and issuing Web Chat token remain active."""

        normalized_token_id = str(source_token_id or "").strip()
        if not normalized_token_id:
            return False
        # GatewayIdentityService.is_web_user_token_active checks resolve_user_by_id
        # (active user + active team membership) and active unexpired token in one read-only pass.
        return bool(
            self._identity.is_web_user_token_active(
                canonical_user_id, normalized_token_id
            )
        )

    def issue_web_user_enrollment_token(
        self,
        *,
        canonical_user_id: str,
        label: str,
        pending_expires_at_utc: str,
        replacement_token_id: str | None = None,
    ) -> IssuedWebEnrollmentTokenV1 | None:
        issued = self._identity.issue_enrollment_token(
            canonical_user_id=canonical_user_id,
            label=label,
            pending_expires_at_utc=pending_expires_at_utc,
            replacement_token_id=replacement_token_id,
        )
        if issued is None:
            return None
        return IssuedWebEnrollmentTokenV1(
            raw_token=issued.raw_token,
            token_id=issued.record.token_id,
            label=issued.record.label,
        )

    def activate_web_user_enrollment_token(
        self,
        *,
        canonical_user_id: str,
        token_id: str,
    ) -> ActivatedWebEnrollmentTokenV1 | None:
        activated = self._identity.activate_enrollment_token(
            canonical_user_id=canonical_user_id,
            token_id=token_id,
        )
        if activated is None:
            return None
        return ActivatedWebEnrollmentTokenV1(
            token_id=activated.token_id,
            label=activated.label,
        )

    def get_web_chat_appearance(
        self,
        canonical_user_id: str,
    ) -> WebAppearanceV1 | None:
        appearance = self._identity.get_web_chat_appearance(canonical_user_id)
        if appearance is None:
            return None
        retired = retired_dark_keys(appearance.get("dark"))
        if retired:
            return self._drop_retired_dark_tuning(canonical_user_id, appearance, retired)
        return WebAppearanceV1.model_validate(appearance)

    def _drop_retired_dark_tuning(
        self,
        canonical_user_id: str,
        appearance: dict[str, object],
        retired: list[str],
    ) -> WebAppearanceV1:
        # Dark settings saved with settings that no longer exist were tuned
        # for a lighting that is gone. Replace only the dark part with the
        # defaults, keep the person's mode and light-theme choices, and save
        # the result so this happens once rather than on every page load.
        LOGGER.warning(
            "A saved Web Chat appearance held dark background settings that no longer "
            "exist; the dark part was reset to the defaults. "
            "event=web_chat_appearance_retired_dark_dropped canonical_user_id=%s settings=%s",
            canonical_user_id,
            ",".join(retired),
        )
        cleaned = dict(appearance)
        cleaned["dark"] = DarkMetalAppearanceSettings().model_dump(mode="json")
        return self.save_web_chat_appearance(
            canonical_user_id=canonical_user_id,
            appearance=WebAppearanceV1.model_validate(cleaned),
        )

    def save_web_chat_appearance(
        self,
        *,
        canonical_user_id: str,
        appearance: WebAppearanceV1,
    ) -> WebAppearanceV1:
        saved = self._identity.save_web_chat_appearance(
            canonical_user_id=canonical_user_id,
            appearance=appearance.model_dump(
                mode="json",
                exclude={"schema_version"},
            ),
        )
        return WebAppearanceV1.model_validate(saved)

    def reset_web_chat_appearance(self, canonical_user_id: str) -> bool:
        return self._identity.reset_web_chat_appearance(canonical_user_id)

    def revoke_pending_web_user_enrollment_token(
        self,
        *,
        canonical_user_id: str,
        token_id: str,
    ) -> bool:
        return self._identity.revoke_pending_enrollment_token(
            canonical_user_id=canonical_user_id,
            token_id=token_id,
        )

    def is_web_chat_user_active(self, canonical_user_id: str) -> bool:
        return self._identity.is_web_chat_user_active(canonical_user_id)


# The largest value both stores keep in an INTEGER column (64-bit signed).
_STORE_INTEGER_MAX = 2**63 - 1


def _valid_seen_sequence(value: object) -> TypeIs[int]:
    """Whether a page's last shown message sequence is a whole number the store can keep."""

    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= _STORE_INTEGER_MAX


class WebsiteSessionApplication:
    """Own browser session visibility, mutation, and attachment access."""

    def __init__(
        self,
        *,
        sessions: GatewaySessionService,
        session_repository: SessionRepository,
        delivery_repository: DeliveryRepository,
        request_context: GatewayRequestContextService,
        private_authorizer: GatewayPrivateResourceAuthorizer,
        manager_agent_id: str | None,
        team_id: str,
        awaiting_reply_session_keys: Callable[[], frozenset[str]],
        proactive_session_key: str,
        clock: GatewayClock,
        request_repository: RequestRepository | None = None,
        request_agents: GatewayRequestAgents | None = None,
        thread_coordination: ThreadCoordinationCache | None = None,
        waiting_approvals: WebsiteWaitingApprovals | None = None,
    ) -> None:
        self._sessions = sessions
        self._session_repository = session_repository
        self._delivery_repository = delivery_repository
        self._request_repository = request_repository
        self._request_context = request_context
        self._private_authorizer = private_authorizer
        self._manager_agent_id = manager_agent_id
        self._team_id = team_id
        # Sessions with a request whose agent reply the gateway still awaits
        # (in memory, so every open page sees the same work the sender does).
        self._awaiting_reply_session_keys = awaiting_reply_session_keys
        # The configured key of the team's proactive session (heartbeat.
        # session_key): its threads are listed as "Updates" (web_chat_threads).
        self._proactive_session_key = proactive_session_key
        # When snoozes wake (web_chat_threads.thread_list_state) and whether a
        # snooze time is in the future.
        self._clock = clock
        # Web Chat's agent trail: who works on each listed thread now, and the names the page shows
        # (request_agents_service). None where the gateway has no team view: rows then show their stored trail.
        self._request_agents = request_agents
        # Live coordination (waiting_for & live claims from tasks.inventory) per person (§7.8).
        self._thread_coordination = thread_coordination
        # Waiting approvals (access requests & change reviews) this person may decide.
        self._waiting_approvals = waiting_approvals
        # When a failure to read who works was last logged, per person (``_with_agents``).
        self._agents_failure_logged: dict[str, float] = {}
        # Rate-limited failure logging for waiting approval reads, guarded across poll worker threads.
        self._approvals_failure_logged: OrderedDict[str, float] = OrderedDict()
        self._approvals_failure_lock = threading.Lock()

    def _owner_allows(
        self,
        session: SessionRecord | SessionListRecord | WebChatThreadRecord,
        owner_canonical_user_id: str | None,
        *,
        action: str = PRIVATE_ACTION_READ,
        resource_type: str = RESOURCE_GATEWAY_SESSION,
        resource_id: str | None = None,
    ) -> bool:
        return self._private_authorizer.can_access(
            actor_canonical_user_id=owner_canonical_user_id,
            owner_canonical_user_id=session.owner_canonical_user_id,
            resource_type=resource_type,
            resource_id=resource_id or session.session_key,
            action=action,
            team_id=self._team_id,
        )

    def list_web_chat_threads(
        self,
        *,
        owner_canonical_user_id: str,
        limit: int = WEB_CHAT_THREAD_LIST_LIMIT,
        include_last_message: bool = False,
    ) -> list[WebChatThread]:
        """The person's Web Chat threads as the sidebar lists them (web_chat_threads).

        Only the sessions route asks for each thread's latest message; the
        live read every two seconds needs what the revision covers.
        """

        threads: list[WebChatThread] = []
        now = self._clock.now_utc()
        for record in self._session_repository.list_web_chat_threads(
            owner_canonical_user_id=owner_canonical_user_id,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            chat_id=WEB_CHAT_CHAT_ID,
            limit=limit,
            include_last_message=include_last_message,
        ):
            if not self._owner_allows(record, owner_canonical_user_id):
                continue
            thread = web_chat_thread(record, proactive_session_key=self._proactive_session_key, now=now)
            if thread is not None:
                threads.append(thread)
        threads = self._with_approvals(threads, owner_canonical_user_id)
        return self._with_agents(threads, owner_canonical_user_id)

    def list_archived_saved_ask_threads(
        self,
        *,
        owner_canonical_user_id: str,
        limit: int = WEB_CHAT_THREAD_LIST_LIMIT,
    ) -> list[WebChatThread]:
        """List a person's archived saved Ask conversation threads, newest first."""

        threads: list[WebChatThread] = []
        now = self._clock.now_utc()
        for record in self._session_repository.list_archived_saved_ask_threads(
            owner_canonical_user_id=owner_canonical_user_id,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            chat_id=WEB_CHAT_CHAT_ID,
            limit=limit,
        ):
            if not self._owner_allows(record, owner_canonical_user_id):
                continue
            thread = web_chat_thread(record, proactive_session_key=self._proactive_session_key, now=now)
            if thread is not None:
                threads.append(thread)
        return threads

    def list_archived_web_chat_threads(
        self,
        *,
        owner_canonical_user_id: str,
        limit: int = WEB_CHAT_THREAD_LIST_LIMIT,
        before_cursor: str | None = None,
        include_last_message: bool = True,
    ) -> tuple[list[WebChatThread], str | None]:
        """List a person's ordinary archived Web Chat threads newest first with keyset pagination."""

        bounded_limit = max(1, min(int(limit), WEB_CHAT_THREAD_LIST_LIMIT))
        decoded = _decode_archived_thread_cursor(before_cursor)
        cursor_updated_at = decoded[0] if decoded is not None else None
        cursor_session_key = decoded[1] if decoded is not None else None
        now = self._clock.now_utc()
        visible: list[WebChatThread] = []
        # Fetch a small lookahead so filtering empty delivery threads never causes a
        # short page or false end-of-list, while bounding DB reads to at most 2 queries.
        batch_size = min(bounded_limit + 3, WEB_CHAT_THREAD_LIST_LIMIT + 3)
        for _ in range(2):
            rows = self._session_repository.list_archived_web_chat_threads(
                owner_canonical_user_id=owner_canonical_user_id,
                channel_name=DELIVERY_CHANNEL_WEBSITE,
                chat_id=WEB_CHAT_CHAT_ID,
                limit=batch_size,
                before_updated_at=cursor_updated_at,
                before_session_key=cursor_session_key,
                include_last_message=include_last_message,
            )
            if not rows:
                break
            for record in rows:
                cursor_updated_at = record.updated_at
                cursor_session_key = record.session_key
                if not self._owner_allows(record, owner_canonical_user_id):
                    continue
                thread = web_chat_thread(
                    record, proactive_session_key=self._proactive_session_key, now=now
                )
                if thread is not None:
                    visible.append(thread)
                    if len(visible) > bounded_limit:
                        break
            if len(visible) > bounded_limit or len(rows) < batch_size:
                break
        has_more = len(visible) > bounded_limit
        page = visible[:bounded_limit]
        next_before = (
            _encode_archived_thread_cursor(
                updated_at=page[-1].updated_at,
                session_key=page[-1].session_key,
            )
            if has_more and page
            else None
        )
        return self._with_agents(page, owner_canonical_user_id), next_before

    def list_saved_ask_session_refs(
        self,
        *,
        owner_canonical_user_id: str,
        limit: int = 50,
    ) -> list[tuple[str, str]]:
        """Return ``(session_key, saved_knowledge_page)`` pairs for archived saved Ask threads."""

        return self._session_repository.list_saved_ask_session_refs(
            owner_canonical_user_id=owner_canonical_user_id,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            chat_id=WEB_CHAT_CHAT_ID,
            limit=limit,
        )

    def get_ask_session_for_save(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str | None = None,
    ) -> AskSessionSaveTarget:
        """Resolve an owner's Ask session and its current busy state for New conversation saving."""

        cleaned_key = str(session_key or "").strip()
        if cleaned_key:
            record = self._session_repository.resolve_session_reference(cleaned_key)
            if (
                record is None
                or record.channel_name != DELIVERY_CHANNEL_WEBSITE
                or record.chat_id != WEB_CHAT_CHAT_ID
                or not self._owner_allows(
                    record,
                    owner_canonical_user_id,
                    action=PRIVATE_ACTION_UPDATE,
                )
            ):
                return AskSessionSaveTarget(status="not_found")
            if (
                record.saved_knowledge_page is None
                and not _is_reserved_knowledge_ask_alias(record.session_alias or "")
            ):
                return AskSessionSaveTarget(status="not_ask_thread")
        else:
            record = self._find_owner_knowledge_ask_session(
                owner_canonical_user_id=owner_canonical_user_id,
                include_archived=False,
            )
            if record is None:
                record = self._find_owner_knowledge_ask_session(
                    owner_canonical_user_id=owner_canonical_user_id,
                    include_archived=True,
                )
            if record is None:
                return AskSessionSaveTarget(status="not_found")
        busy_reason: Literal["request_open", "delivery_pending"] | None = None
        delivery_available_after: str | None = None
        if record.saved_knowledge_page is None:
            if record.session_key in self._awaiting_reply_session_keys():
                busy_reason = "request_open"
            else:
                stored_busy = self._session_repository.get_session_busy_status(record.session_key)
                if stored_busy is not None and stored_busy.reason in {
                    "request_open",
                    "delivery_pending",
                }:
                    busy_reason = cast(
                        Literal["request_open", "delivery_pending"], stored_busy.reason
                    )
                    delivery_available_after = stored_busy.delivery_available_after
        return AskSessionSaveTarget(
            status="ok",
            session=AskSessionSnapshotV1(
                session_key=record.session_key,
                conversation_id=record.conversation_id,
                session_alias=record.session_alias,
                created_at=record.created_at,
                updated_at=record.updated_at,
                parallel_thread=record.parallel_thread,
                saved_knowledge_page=record.saved_knowledge_page,
                status=record.status,
            ),
            busy_reason=busy_reason,
            delivery_available_after=delivery_available_after,
        )

    @staticmethod
    def _pick_waiting_approval(
        announced: Sequence[WaitingApproval],
        by_conversation: Sequence[WaitingApproval],
    ) -> WaitingApproval | None:
        pool = announced if announced else by_conversation
        if not pool:
            return None
        for item in pool:
            if item.requester_agent_type:
                return item
        return pool[0]

    def _with_approvals(self, threads: list[WebChatThread], owner_canonical_user_id: str) -> list[WebChatThread]:
        """Mark threads with waiting approvals this person may decide (NeedsYouReason.APPROVAL).

        Matches by announced ``access_review`` transcript messages in the thread and/or matching
        ``conversation_id``. Candidate narrowing runs before Cedar (C01); any store/inbox error
        degrades safely with rate-limited warning logging so listing and 2s polling never fail.
        """

        source = self._waiting_approvals
        if source is None or not threads:
            return threads
        eligible_keys = [thread.session_key for thread in threads if thread.needs_you is None]
        if not eligible_keys:
            return threads
        conv_ids = frozenset(
            thread.conversation_id for thread in threads if thread.needs_you is None and thread.conversation_id
        )
        announced_by_session: dict[str, list[str]] = {}
        announced_loaded = False

        def lookup_announced(request_ids: Sequence[str]) -> frozenset[str]:
            nonlocal announced_loaded
            announced_loaded = True
            if not request_ids:
                return frozenset()
            finder = getattr(self._session_repository, "find_announced_access_review_sessions", None)
            if not callable(finder):
                return frozenset()
            pairs = finder(
                owner_canonical_user_id=owner_canonical_user_id,
                session_keys=eligible_keys,
                request_ids=request_ids,
            )
            matched_ids: set[str] = set()
            for session_key, req_id in pairs:
                announced_by_session.setdefault(session_key, []).append(req_id)
                matched_ids.add(req_id)
            return frozenset(matched_ids)

        try:
            approvals = tuple(
                source.list_waiting_approvals_for_person(
                    owner_canonical_user_id,
                    conversation_ids=conv_ids,
                    announced_request_ids=lookup_announced,
                )
            )
            if not approvals:
                return threads
            if not announced_loaded:
                lookup_announced([item.request_id for item in approvals if item.request_id])
        except Exception:
            self._log_approvals_failure(owner_canonical_user_id)
            return threads

        ordered = sorted(approvals, key=lambda item: (item.created_at_utc, item.request_id), reverse=True)
        by_request_id = {item.request_id: item for item in ordered if item.request_id}
        by_conversation: dict[str, list[WaitingApproval]] = {}
        for item in ordered:
            if item.conversation_id:
                by_conversation.setdefault(item.conversation_id, []).append(item)

        enriched: list[WebChatThread] = []
        for thread in threads:
            if thread.needs_you is not None:
                enriched.append(thread)
                continue
            announced_matches = [
                by_request_id[req_id]
                for req_id in announced_by_session.get(thread.session_key, ())
                if req_id in by_request_id
            ]
            conv_matches = by_conversation.get(thread.conversation_id, ()) if thread.conversation_id else ()
            matched = self._pick_waiting_approval(announced_matches, conv_matches)
            if matched is None:
                enriched.append(thread)
                continue
            enriched.append(
                replace(
                    thread,
                    needs_you=NeedsYouReason.APPROVAL,
                    needs_you_agent_type=matched.requester_agent_type,
                    needs_you_agent_lead=matched.requester_is_lead,
                )
            )
        return enriched

    def _log_approvals_failure(self, owner_canonical_user_id: str) -> None:
        now = time.monotonic()
        with self._approvals_failure_lock:
            last = self._approvals_failure_logged.get(owner_canonical_user_id)
            if last is not None and now - last < APPROVALS_FAILURE_LOG_SECONDS:
                return
            self._approvals_failure_logged[owner_canonical_user_id] = now
            self._approvals_failure_logged.move_to_end(owner_canonical_user_id)
            while len(self._approvals_failure_logged) > _APPROVALS_FAILURE_LOG_MAX:
                self._approvals_failure_logged.popitem(last=False)
        LOGGER.warning(
            "Could not read waiting approvals for a person's Web Chat threads; existing thread reasons are kept. "
            "event=web_chat_thread_approvals_unreadable person_id=%s",
            owner_canonical_user_id,
            exc_info=True,
        )

    def _with_agents(self, threads: list[WebChatThread], owner_canonical_user_id: str) -> list[WebChatThread]:
        """Each thread with who works on its running request now and its trail's agent names (agent trail).

        Only this reader's own listed threads are matched (``GatewayRequestAgents.working``), so the owner rule
        of the list holds for the agents too. The trail only decorates the list (plan review C15): if reading
        who works fails, the threads keep their stored trails with type names and nobody working, and the
        failure is logged at most once a minute per person, so the list and the live read never fail for it.
        """

        agents = self._request_agents
        try:
            working = (
                agents.working({thread.session_key: thread.running_task_id for thread in threads}) if agents else {}
            )
            catalog_names = agents.names if agents else None
        except Exception:
            self._log_agents_failure(owner_canonical_user_id)
            working, catalog_names = {}, None
        coord_by_session = (
            self._thread_coordination.lookup(owner_canonical_user_id, threads)
            if self._thread_coordination is not None
            else {}
        )
        shown = []
        for thread in threads:
            named = {(agent.agent_type, agent.lead) for agent in thread.trail.agents}
            named |= {(entry.agent.agent_type, entry.agent.lead) for entry in thread.trail.entries if entry.agent}
            if thread.needs_you_agent_type:
                named.add((thread.needs_you_agent_type, thread.needs_you_agent_lead))
            names = self._trail_names(sorted(named), catalog_names, owner_canonical_user_id)
            shown.append(
                replace(
                    thread,
                    working=working.get(thread.session_key, ()),
                    agent_names=names,
                    coordination=coord_by_session.get(thread.session_key),
                )
            )
        return shown

    def schedule_thread_coordination_refresh(
        self,
        *,
        owner_canonical_user_id: str,
        has_active: bool,
    ) -> None:
        """Kick off a non-blocking background coordination refresh when stale and active (C60)."""

        if self._thread_coordination is None or not has_active:
            return
        self._thread_coordination.schedule_refresh_if_stale(
            owner_canonical_user_id,
            has_active=has_active,
        )

    def _trail_names(
        self,
        named: list[tuple[str, bool]],
        catalog_names: Callable[[list[tuple[str, bool]]], dict[str, str]] | None,
        owner_canonical_user_id: str,
    ) -> dict[str, str]:
        if catalog_names is not None:
            try:
                return catalog_names(named)
            except Exception:
                self._log_agents_failure(owner_canonical_user_id)
        return {agent_type: agent_name(agent_type, lead, {}) for agent_type, lead in named}

    def _log_agents_failure(self, owner_canonical_user_id: str) -> None:
        now = time.monotonic()
        last = self._agents_failure_logged.get(owner_canonical_user_id)
        if last is not None and now - last < AGENTS_FAILURE_LOG_SECONDS:
            return
        self._agents_failure_logged[owner_canonical_user_id] = now
        LOGGER.warning(
            "Could not read who works on a person's Web Chat threads; the list shows the stored trails only. "
            "event=web_chat_thread_agents_unreadable person_id=%s",
            owner_canonical_user_id,
            exc_info=True,
        )

    def build_thread_states(
        self,
        *,
        owner_canonical_user_id: str,
        threads: list[WebChatThread],
        saved_ask_refs: Sequence[tuple[str, str]] = (),
    ) -> WebChatThreadStatesV1:
        """Build ``WebChatThreadStatesV1`` from already-listed threads using in-memory state only (C61)."""

        del owner_canonical_user_id
        awaiting = self._awaiting_reply_session_keys()
        saved_sessions: list[WebChatSavedAskSessionV1] = []
        for session_key, page_ref in saved_ask_refs:
            url = saved_knowledge_page_url(page_ref)
            if url:
                saved_sessions.append(
                    WebChatSavedAskSessionV1(
                        session_key=session_key,
                        saved_knowledge_page=page_ref,
                        saved_knowledge_url=url,
                    )
                )
        return WebChatThreadStatesV1(
            threads_revision=web_chat_threads_revision(threads, saved_ask_refs=saved_ask_refs),
            busy_session_keys=tuple(
                thread.session_key
                for thread in threads
                if thread.session_key in awaiting
            ),
            open_request_session_keys=tuple(
                thread.session_key for thread in threads if thread.has_open_request
            ),
            working=tuple(
                WebChatThreadWorkingV1(
                    session_key=thread.session_key,
                    agents=tuple(
                        WebChatWorkingAgentV1(agent_type=agent.agent_type, name=agent.name, lead=agent.lead)
                        for agent in thread.working
                    ),
                )
                for thread in threads
                if thread.working
            ),
            coordination=tuple(
                WebChatThreadCoordinationV1(
                    session_key=thread.session_key,
                    waiting_for=web_task_waiting_for(thread.coordination),
                    claims=web_task_claims(thread.coordination),
                    claims_total=thread.coordination.claims_total,
                )
                for thread in threads
                if thread.coordination is not None
                and (thread.coordination.waiting_for is not None or thread.coordination.claims)
            ),
            saved_ask_sessions=tuple(saved_sessions),
        )

    def web_chat_thread_states(
        self,
        *,
        owner_canonical_user_id: str,
    ) -> WebChatThreadStatesV1:
        threads = self.list_web_chat_threads(
            owner_canonical_user_id=owner_canonical_user_id,
        )
        saved_ask_refs = self.list_saved_ask_session_refs(
            owner_canonical_user_id=owner_canonical_user_id,
        )
        return self.build_thread_states(
            owner_canonical_user_id=owner_canonical_user_id,
            threads=threads,
            saved_ask_refs=saved_ask_refs,
        )

    def can_access_web_chat_session(
        self,
        *,
        session_key: str,
        owner_canonical_user_id: str | None,
        allow_missing: bool = False,
    ) -> bool:
        session = self._session_repository.resolve_session_reference(session_key)
        return (
            allow_missing
            if session is None
            else self._owner_allows(session, owner_canonical_user_id)
        )

    def can_reference_conversation(
        self,
        *,
        conversation_id: str,
        owner_canonical_user_id: str | None,
    ) -> bool:
        """Fail-closed ownership check for an explicit thread reference."""
        clean_cid = str(conversation_id or "").strip()
        clean_owner = str(owner_canonical_user_id or "").strip()
        if not clean_cid or not clean_owner:
            return False
        session = self._session_repository.get_session_by_conversation_id(clean_cid)
        if session is None:
            return False
        decision = private_access(
            person_id=clean_owner,
            owner_id=session.owner_canonical_user_id,
            resource_type=RESOURCE_CONVERSATION,
            resource_id=clean_cid,
            action=PRIVATE_READ,
        )
        if not decision.allowed:
            return False
        return self._private_authorizer.can_access(
            actor_canonical_user_id=clean_owner,
            owner_canonical_user_id=session.owner_canonical_user_id,
            resource_type=RESOURCE_CONVERSATION,
            resource_id=clean_cid,
            action=PRIVATE_READ,
            team_id=self._team_id,
        )

    def resolve_objective_root_thread(
        self,
        *,
        conversation_id: str | None = None,
        created_by_task_id: str | None = None,
        owner_canonical_user_id: str | None,
    ) -> tuple[str | None, str | None, str | None]:
        """Resolve an Objective's root thread for ``owner_canonical_user_id``.

        Returns ``(visible_conversation_id, web_chat_session_key, web_chat_session_status)``:
        - All three set when ``conversation_id`` (or, when that conversation has
          no gateway session such as a ``spawn_task`` Objective, the creating
          request resolved via ``created_by_task_id``) maps to an
          owner-accessible Web Chat session.
        - ``(conversation_id, None, None)`` when no accessible Web Chat session
          applies (for example a non-Web-Chat channel such as Telegram/Discord,
          an unknown conversation with no creating Web Chat request, or a
          creating request belonging to another person).
        - ``(None, None, None)`` when ``conversation_id`` belongs to another
          person (fail-closed).
        """
        clean_cid = str(conversation_id or "").strip() or None
        clean_task_id = str(created_by_task_id or "").strip() or None
        clean_owner = str(owner_canonical_user_id or "").strip()
        if not clean_owner or (clean_cid is None and clean_task_id is None):
            return None, None, None

        if clean_cid is not None:
            session = self._session_repository.get_session_by_conversation_id(clean_cid)
            if session is not None:
                decision = private_access(
                    person_id=clean_owner,
                    owner_id=session.owner_canonical_user_id,
                    resource_type=RESOURCE_CONVERSATION,
                    resource_id=clean_cid,
                    action=PRIVATE_READ,
                )
                if not decision.allowed or not self._owner_allows(
                    session,
                    clean_owner,
                    action=PRIVATE_ACTION_READ,
                ):
                    return None, None, None
                if (
                    session.channel_name == DELIVERY_CHANNEL_WEBSITE
                    and session.chat_id == WEB_CHAT_CHAT_ID
                ):
                    status = str(session.status or "").strip() or None
                    return clean_cid, session.session_key, status
                return clean_cid, None, None

            conv_row = self._session_repository.get_session_conversation(clean_cid)
            if conv_row is not None:
                decision = private_access(
                    person_id=clean_owner,
                    owner_id=conv_row.owner_canonical_user_id,
                    resource_type=RESOURCE_CONVERSATION,
                    resource_id=clean_cid,
                    action=PRIVATE_READ,
                )
                if not decision.allowed or not self._private_authorizer.can_access(
                    actor_canonical_user_id=clean_owner,
                    owner_canonical_user_id=conv_row.owner_canonical_user_id,
                    resource_type=RESOURCE_CONVERSATION,
                    resource_id=clean_cid,
                    action=PRIVATE_READ,
                    team_id=self._team_id,
                ):
                    return None, None, None

        if clean_task_id is not None and self._request_repository is not None:
            req = self._request_repository.get_request_by_task_id(clean_task_id)
            if req is not None:
                if req.owner_canonical_user_id:
                    req_decision = private_access(
                        person_id=clean_owner,
                        owner_id=req.owner_canonical_user_id,
                        resource_type=RESOURCE_GATEWAY_SESSION,
                        resource_id=req.session_key,
                        action=PRIVATE_READ,
                    )
                    if not req_decision.allowed:
                        return clean_cid, None, None
                req_session = self._session_repository.get_session(req.session_key)
                if req_session is not None:
                    session_decision = private_access(
                        person_id=clean_owner,
                        owner_id=req_session.owner_canonical_user_id,
                        resource_type=RESOURCE_GATEWAY_SESSION,
                        resource_id=req_session.session_key,
                        action=PRIVATE_READ,
                    )
                    if (
                        session_decision.allowed
                        and self._owner_allows(
                            req_session,
                            clean_owner,
                            action=PRIVATE_ACTION_READ,
                        )
                        and req_session.channel_name == DELIVERY_CHANNEL_WEBSITE
                        and req_session.chat_id == WEB_CHAT_CHAT_ID
                    ):
                        status = str(req_session.status or "").strip() or None
                        return clean_cid, req_session.session_key, status
        return clean_cid, None, None

    def archive_web_chat_session(
        self,
        *,
        session_key: str,
        owner_canonical_user_id: str | None,
    ) -> bool:
        session = self._session_repository.resolve_session_reference(session_key)
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._owner_allows(
                session,
                owner_canonical_user_id,
                action=PRIVATE_ACTION_UPDATE,
            )
        ):
            return False
        if session.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and stays archived.",
                saved_knowledge_page=session.saved_knowledge_page,
            )
        return bool(
            self._session_repository.set_session_status(session.session_key, "archived")
        )

    def restore_web_chat_session(
        self,
        *,
        session_key: str,
        owner_canonical_user_id: str | None,
    ) -> bool:
        session = self._session_repository.resolve_session_reference(session_key)
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._owner_allows(
                session,
                owner_canonical_user_id,
                action=PRIVATE_ACTION_UPDATE,
            )
        ):
            return False
        if session.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and stays archived.",
                saved_knowledge_page=session.saved_knowledge_page,
            )
        if session.status == "active":
            return True
        return bool(self._session_repository.restore_archived_session(session.session_key))

    def set_web_chat_session_parallel(
        self,
        *,
        session_key: str,
        conversation_id: str,
        parallel_thread: bool,
        owner_canonical_user_id: str | None,
    ) -> WebChatParallelSettingResult:
        """Save the Run concurrently switch of one of the person's Web Chat threads.

        The person decides per thread (owner, 2026-10-29): on, each request
        admitted in it may run beside the team lead's other work; off, it
        waits its turn. ``conversation_id`` is the conversation the page
        shows, so a stale page cannot change a conversation it no longer
        shows, and the repository refuses while a request is open there.
        Someone else's or a missing thread reads as not found.
        """

        session = self._session_repository.resolve_session_reference(session_key)
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._owner_allows(session, owner_canonical_user_id, action=PRIVATE_ACTION_UPDATE)
        ):
            outcome = ParallelSettingOutcome.NOT_FOUND
        else:
            if session.saved_knowledge_page is not None:
                raise SavedAskSessionLockedError(
                    "This Ask conversation was saved to a knowledge page and can no longer be changed.",
                    saved_knowledge_page=session.saved_knowledge_page,
                )
            outcome = self._session_repository.set_session_parallel(
                session.session_key,
                conversation_id=conversation_id,
                parallel_thread=parallel_thread,
            )
        LOGGER.info(
            "Web Chat Run concurrently change. event=web_chat_parallel_setting outcome=%s "
            "session_key=%s conversation_id=%s parallel_thread=%s",
            outcome.value,
            session.session_key if session is not None else session_key,
            conversation_id,
            parallel_thread,
        )
        return WebChatParallelSettingResult(outcome.value)

    def set_web_chat_thread_placement(
        self,
        *,
        session_key: str,
        action: WebChatThreadAction,
        owner_canonical_user_id: str | None,
        snooze_until: str | None = None,
        seen_sequence: int | None = None,
    ) -> WebChatThreadPlacementResult:
        """Pin, unpin, snooze, dismiss, restore or clear the Woke mark of one of the person's threads.

        Checked like rename and archive: a Web Chat thread on the website
        channel that the person may update; someone else's or a missing thread
        reads as not found. Snooze and dismiss take ``seen_sequence``, the last
        message the page showed, so a message the person never saw brings the
        thread back (``set_session_hidden``). The state is stored on the
        thread, so every device the person uses shows the same list.
        """

        session: SessionRecord | None = None
        try:
            session = self._session_repository.resolve_session_reference(session_key)
            if (
                session is None
                or session.channel_name != DELIVERY_CHANNEL_WEBSITE
                or session.chat_id != WEB_CHAT_CHAT_ID
                or not self._owner_allows(session, owner_canonical_user_id, action=PRIVATE_ACTION_UPDATE)
            ):
                result = WebChatThreadPlacementResult.NOT_FOUND
            elif session.saved_knowledge_page is not None:
                raise SavedAskSessionLockedError(
                    "This Ask conversation was saved to a knowledge page and can no longer be changed.",
                    saved_knowledge_page=session.saved_knowledge_page,
                )
            else:
                result = self._place_thread(session.session_key, action, snooze_until, seen_sequence)
        except (InvalidThreadPlacement, SavedAskSessionLockedError) as refused:
            LOGGER.info(
                "Web Chat thread placement refused. event=web_chat_thread_placement outcome=refused "
                "session_key=%s action=%s reason=%r",
                session.session_key if session is not None else session_key,
                action.value,
                str(refused),
            )
            raise
        except Exception:
            # The route answers 500; this line names the thread (as the page
            # sent it when the lookup itself failed) and the change.
            LOGGER.exception(
                "Web Chat thread placement failed. event=web_chat_thread_placement outcome=error "
                "session_key=%s action=%s",
                session.session_key if session is not None else session_key,
                action.value,
            )
            raise
        LOGGER.info(
            "Web Chat thread placement change. event=web_chat_thread_placement outcome=%s "
            "session_key=%s action=%s",
            result.value,
            session.session_key if session is not None else session_key,
            action.value,
        )
        return result

    def _place_thread(
        self,
        session_key: str,
        action: WebChatThreadAction,
        snooze_until: str | None,
        seen_sequence: int | None,
    ) -> WebChatThreadPlacementResult:
        repository = self._session_repository
        if action is WebChatThreadAction.CLEAR_WOKE:
            return self._clear_woke(session_key)
        if action is WebChatThreadAction.PIN or action is WebChatThreadAction.UNPIN:
            saved = repository.set_session_pinned(session_key, pinned=action is WebChatThreadAction.PIN)
        elif action is WebChatThreadAction.RESTORE:
            saved = repository.clear_session_hidden(session_key)
        else:
            seen = seen_sequence if _valid_seen_sequence(seen_sequence) else None
            if seen is None:
                raise InvalidThreadPlacement("Reload the chat and try again.")
            if action is WebChatThreadAction.SNOOZE:
                wake = snooze_wake_time(snooze_until, now=self._clock.now_utc())
                saved = repository.set_session_hidden(
                    session_key, hidden_as=ThreadHiddenAs.SNOOZED, hidden_until=wake, seen_sequence=seen
                )
            else:
                saved = repository.set_session_hidden(
                    session_key, hidden_as=ThreadHiddenAs.DISMISSED, hidden_until=None, seen_sequence=seen
                )
        return WebChatThreadPlacementResult.SAVED if saved else WebChatThreadPlacementResult.NOT_FOUND

    def _clear_woke(self, session_key: str) -> WebChatThreadPlacementResult:
        """Clear a Woke mark only if the thread is woke by the gateway's own rule, as stored now.

        The page asks when the person opens a thread its list showed as woke,
        but its list may be older than a snooze or dismiss saved on another
        device. The placement is read, judged by the list's own rule
        (``thread_list_state``) and cleared only while it is unchanged, so
        that newer choice is kept and the answer is ``UNCHANGED``.
        """

        repository = self._session_repository
        placement = repository.get_session_placement(session_key)
        if placement is None:
            return WebChatThreadPlacementResult.NOT_FOUND
        if thread_list_state(placement, now=self._clock.now_utc()) is not ThreadListState.WOKE:
            return WebChatThreadPlacementResult.UNCHANGED
        if repository.clear_session_hidden(session_key, only_if=placement):
            return WebChatThreadPlacementResult.SAVED
        return WebChatThreadPlacementResult.UNCHANGED

    def rename_web_chat_session(
        self,
        *,
        session_key: str,
        session_alias: str,
        owner_canonical_user_id: str | None,
    ) -> GatewaySession | None:
        session = self._session_repository.resolve_session_reference(session_key)
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._owner_allows(
                session,
                owner_canonical_user_id,
                action=PRIVATE_ACTION_UPDATE,
            )
        ):
            return None
        if session.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and can no longer be renamed.",
                saved_knowledge_page=session.saved_knowledge_page,
            )
        if (
            _is_reserved_knowledge_ask_alias(session_alias)
            and (session.session_alias or "").strip().lower() != session_alias.strip().lower()
        ):
            raise GatewayReservedSessionAliasError(session_alias)
        existing_alias = self._session_repository.get_session_by_alias(session_alias)
        if (
            existing_alias is not None
            and existing_alias.session_key != session.session_key
        ):
            raise GatewaySessionAliasConflict(session_alias)
        try:
            self._session_repository.set_session_alias(session.session_key, session_alias)
        except SessionAliasAlreadyExistsError as exc:
            raise GatewaySessionAliasConflict(session_alias) from exc
        updated = self._session_repository.get_session(session.session_key)
        if updated is None:
            raise RuntimeError("Renamed Website session could not be reloaded.")
        return gateway_session_view(updated)

    def _find_owner_knowledge_ask_session(
        self,
        *,
        owner_canonical_user_id: str,
        include_archived: bool,
    ) -> SessionRecord | None:
        record = self._session_repository.find_web_chat_session_by_alias_prefix(
            owner_canonical_user_id=owner_canonical_user_id,
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            chat_id=WEB_CHAT_CHAT_ID,
            alias_prefix=KNOWLEDGE_ASK_THREAD_PREFIX,
            include_archived=include_archived,
            exclude_saved_ask=True,
        )
        if record is None or not self._owner_allows(record, owner_canonical_user_id):
            return None
        return record

    def _adopt_existing_knowledge_ask_session(
        self,
        existing: SessionRecord,
        owner_canonical_user_id: str,
    ) -> KnowledgeAskSessionResult:
        if existing.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and cannot be reopened.",
                saved_knowledge_page=existing.saved_knowledge_page,
            )
        if existing.status != "active":
            if not self._owner_allows(existing, owner_canonical_user_id, action=PRIVATE_ACTION_UPDATE):
                raise PermissionError("You cannot reopen another person's Knowledge Ask thread.")
            self._session_repository.restore_archived_session(existing.session_key)
            reopened = self._session_repository.get_session(existing.session_key) or existing
            LOGGER.info(
                "Reopened archived Knowledge Ask thread. event=knowledge_ask_thread_reopened "
                "person_id=%s session_key=%s",
                owner_canonical_user_id,
                reopened.session_key,
            )
            return KnowledgeAskSessionResult(
                session=gateway_session_view(reopened),
                created=False,
                reopened=True,
            )
        return KnowledgeAskSessionResult(
            session=gateway_session_view(existing),
            created=False,
            reopened=False,
        )

    def find_knowledge_ask_session(
        self,
        *,
        owner_canonical_user_id: str,
    ) -> GatewaySession | None:
        """Find the signed-in person's active Knowledge Ask thread (read-only)."""

        existing = self._find_owner_knowledge_ask_session(
            owner_canonical_user_id=owner_canonical_user_id,
            include_archived=False,
        )
        if existing is None:
            return None
        return gateway_session_view(existing)

    def _allocate_knowledge_ask_session(
        self,
        *,
        owner_canonical_user_id: str,
        display_name: str | None,
        allow_reopen_archived: bool = True,
    ) -> KnowledgeAskSessionResult:
        route = GatewaySessionRoute(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=owner_canonical_user_id,
            chat_id=WEB_CHAT_CHAT_ID,
            thread_id=None,
        )
        candidate_aliases = knowledge_ask_all_alias_candidates(
            owner_canonical_user_id, display_name
        )
        for candidate in candidate_aliases:
            taken = self._session_repository.get_session_by_alias(candidate)
            if taken is not None:
                if (
                    taken.saved_knowledge_page is None
                    and taken.owner_canonical_user_id == owner_canonical_user_id
                    and taken.channel_name == DELIVERY_CHANNEL_WEBSITE
                    and taken.chat_id == WEB_CHAT_CHAT_ID
                    and (allow_reopen_archived or taken.status == "active")
                    and self._owner_allows(taken, owner_canonical_user_id)
                ):
                    return self._adopt_existing_knowledge_ask_session(taken, owner_canonical_user_id)
                continue
            try:
                created = self._sessions.start_new_session(
                    manager_agent_id=self._manager_agent_id,
                    owner_canonical_user_id=owner_canonical_user_id,
                    route=route,
                    session_alias=candidate,
                )
            except SessionAliasAlreadyExistsError:
                winner = self._find_owner_knowledge_ask_session(
                    owner_canonical_user_id=owner_canonical_user_id,
                    include_archived=allow_reopen_archived,
                )
                if winner is not None:
                    return self._adopt_existing_knowledge_ask_session(
                        winner, owner_canonical_user_id
                    )
                continue
            LOGGER.info(
                "Created Knowledge Ask thread. event=knowledge_ask_thread_created "
                "person_id=%s session_key=%s",
                owner_canonical_user_id,
                created.session_key,
            )
            return KnowledgeAskSessionResult(
                session=gateway_session_view(created),
                created=True,
                reopened=False,
            )
        raise GatewaySessionAliasConflict(KNOWLEDGE_ASK_THREAD_PREFIX)

    def find_or_create_knowledge_ask_session(
        self,
        *,
        owner_canonical_user_id: str,
        display_name: str | None = None,
        allow_reopen_archived: bool = True,
    ) -> KnowledgeAskSessionResult:
        """Find, optionally reopen if archived (unless locked as a saved page), or create the person's Knowledge Ask thread."""

        existing = self._find_owner_knowledge_ask_session(
            owner_canonical_user_id=owner_canonical_user_id,
            include_archived=allow_reopen_archived,
        )
        if existing is not None:
            return self._adopt_existing_knowledge_ask_session(existing, owner_canonical_user_id)
        return self._allocate_knowledge_ask_session(
            owner_canonical_user_id=owner_canonical_user_id,
            display_name=display_name,
            allow_reopen_archived=allow_reopen_archived,
        )

    def lock_saved_ask_session(
        self,
        *,
        session_key: str,
        saved_knowledge_page: str,
        expected_last_session_sequence: int,
        owner_canonical_user_id: str,
        display_name: str | None = None,
    ) -> WebSavedAskSessionLockResult:
        """Archive and permanently lock an owner's saved Ask thread, ensure a fresh Ask thread, and move scheduled targets."""

        session = self._session_repository.resolve_session_reference(session_key)
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._owner_allows(
                session,
                owner_canonical_user_id,
                action=PRIVATE_ACTION_UPDATE,
            )
        ):
            return WebSavedAskSessionLockResult(outcome=WebSavedAskSessionLockOutcome.NOT_FOUND)
        with self._session_repository.session_transaction():
            stored = self._session_repository.lock_saved_ask_session(
                session.session_key,
                saved_knowledge_page=saved_knowledge_page,
                expected_last_session_sequence=expected_last_session_sequence,
            )
            if stored.outcome not in {
                LockSavedAskSessionOutcome.LOCKED,
                LockSavedAskSessionOutcome.ALREADY_LOCKED,
            }:
                return WebSavedAskSessionLockResult(
                    outcome=WebSavedAskSessionLockOutcome(stored.outcome.value),
                    saved_knowledge_page=stored.saved_knowledge_page,
                    latest_session_sequence=stored.latest_session_sequence,
                    delivery_available_after=stored.delivery_available_after,
                )
            # Reuse find_or_create_knowledge_ask_session inside the same transaction so
            # concurrent tabs/retries never create duplicate Ask threads and every scheduled
            # target on the locked thread moves atomically onto the fresh unlocked Ask thread.
            fresh = self.find_or_create_knowledge_ask_session(
                owner_canonical_user_id=owner_canonical_user_id,
                display_name=display_name,
            )
            self._session_repository.reassign_scheduled_targets(
                session.session_key,
                fresh.session.session_key,
            )
        return WebSavedAskSessionLockResult(
            outcome=WebSavedAskSessionLockOutcome(stored.outcome.value),
            saved_knowledge_page=stored.saved_knowledge_page,
            latest_session_sequence=stored.latest_session_sequence,
            fresh_session=fresh.session,
        )

    def get_web_chat_attachment(
        self,
        *,
        attachment_id: str,
        owner_canonical_user_id: str | None,
        allow_missing_session: bool = False,
        require_web_chat_channel: bool = False,
    ) -> GatewayAttachmentContent | None:
        record = self._delivery_repository.get_attachment(attachment_id)
        if record is None:
            return None
        if (
            record.owner_canonical_user_id is not None
            and not self._private_authorizer.can_access(
                actor_canonical_user_id=owner_canonical_user_id,
                owner_canonical_user_id=record.owner_canonical_user_id,
                resource_type=RESOURCE_GATEWAY_ATTACHMENT,
                resource_id=record.attachment_id,
                action=PRIVATE_ACTION_READ,
                team_id=self._team_id,
            )
        ):
            return None
        session = self._session_repository.resolve_session_reference(record.session_key)
        if session is None:
            if not allow_missing_session or require_web_chat_channel:
                return None
        else:
            if require_web_chat_channel and (
                session.channel_name != DELIVERY_CHANNEL_WEBSITE
                or session.chat_id != WEB_CHAT_CHAT_ID
            ):
                return None
            if not self._owner_allows(
                session,
                owner_canonical_user_id,
                resource_type=RESOURCE_GATEWAY_ATTACHMENT,
                resource_id=record.attachment_id,
            ):
                return None
        return GatewayAttachmentContent(
            attachment_id=record.attachment_id,
            session_key=record.session_key,
            storage_reference=record.local_path,
            sha256=record.sha256,
            filename=record.filename,
            content_type=record.content_type,
            kind=record.kind,
        )

    def resolve_generated_site_session(
        self,
        *,
        site_id: str,
        client_id: str,
        requested_session_key: str,
        conversation_id: str | None,
        owner_canonical_user_id: str,
    ) -> GatewayGeneratedSiteSession:
        """The session a page's chat message goes to, for the page's signed-in owner.

        An existing session or conversation must belong to that person
        (``PermissionError`` otherwise) and a new session is created as
        theirs, so a page's chat never acts in someone else's thread.
        """

        if requested_session_key:
            return self._requested_site_session(
                site_id=site_id,
                client_id=client_id,
                requested_session_key=requested_session_key,
                conversation_id=conversation_id,
                owner=owner_canonical_user_id,
            )
        if conversation_id:
            mapped = self._session_repository.get_session_by_conversation_id(
                conversation_id
            )
            if mapped is not None:
                self._require_site_session_owner(mapped, owner_canonical_user_id)
                return GatewayGeneratedSiteSession(
                    session_key=mapped.session_key,
                    preserve_channel_binding=True,
                )
        session_key = f"{DELIVERY_CHANNEL_WEBSITE}:{site_id}:{client_id}"
        existing = self._session_repository.resolve_session_reference(session_key)
        if existing is not None:
            self._require_site_session_owner(existing, owner_canonical_user_id)
        return GatewayGeneratedSiteSession(
            session_key=session_key,
            preserve_channel_binding=False,
        )

    def _requested_site_session(
        self,
        *,
        site_id: str,
        client_id: str,
        requested_session_key: str,
        conversation_id: str | None,
        owner: str,
    ) -> GatewayGeneratedSiteSession:
        session = self._session_repository.resolve_session_reference(
            requested_session_key
        )
        created = session is None
        if session is None:
            session = self._sessions.resolve_session(
                requested_session_key=requested_session_key,
                default_session_key=requested_session_key,
                manager_agent_id=self._manager_agent_id,
                owner_canonical_user_id=owner,
                default_owner_canonical_user_id=owner,
                route=GatewaySessionRoute(
                    channel_name=DELIVERY_CHANNEL_WEBSITE,
                    user_id=client_id,
                    chat_id=site_id,
                    thread_id=site_id,
                ),
                enforce_owner_scope=True,
            )
        else:
            self._require_site_session_owner(session, owner)
        if (
            conversation_id
            and self._session_repository.get_session_conversation(conversation_id)
            is None
        ):
            self._session_repository.register_conversation_session(
                session_key=session.session_key,
                conversation_id=conversation_id,
                last_task_id=(
                    session.last_task_id
                    if session.conversation_id == conversation_id
                    else None
                ),
            )
        return GatewayGeneratedSiteSession(
            session_key=session.session_key,
            preserve_channel_binding=not created,
        )

    def _require_site_session_owner(
        self, session: SessionRecord, owner: str
    ) -> None:
        if not self._owner_allows(session, owner):
            raise PermissionError("Session not found.")

    def get_session_details(self, session_reference: str) -> GatewaySession | None:
        session = self._session_repository.resolve_session_reference(session_reference)
        return gateway_session_view(session) if session is not None else None

    def get_web_chat_session_title(self, session_reference: str) -> str | None:
        session = self._session_repository.resolve_session_reference(session_reference)
        if session is None:
            return None
        return resolve_web_chat_session_title(
            self._session_repository,
            session,
            proactive_base_session_key=self._proactive_session_key,
        )

    def ensure_web_chat_session(
        self,
        *,
        session_key: str,
        canonical_user_id: str,
    ) -> GatewaySession:
        route = GatewayRequestRoute(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=canonical_user_id,
            chat_id=WEB_CHAT_CHAT_ID,
            canonical_user_id=canonical_user_id,
        )
        session = self._sessions.resolve_session(
            requested_session_key=session_key,
            default_session_key=session_key,
            manager_agent_id=self._manager_agent_id,
            owner_canonical_user_id=self._request_context.canonical_user_id(route),
            default_owner_canonical_user_id=canonical_user_id,
            route=GatewaySessionRoute(
                channel_name=DELIVERY_CHANNEL_WEBSITE,
                user_id=canonical_user_id,
                chat_id=WEB_CHAT_CHAT_ID,
            ),
            enforce_owner_scope=self._request_context.users_enabled,
        )
        return gateway_session_view(session)


class WebsiteTranscriptApplication:
    """Owner-authorized Web Chat transcript application facet."""

    def __init__(
        self,
        *,
        transcript: GatewayTranscriptService,
        credential_actions: Callable[[str], tuple[PendingCredentialAction, ...]],
        session_repository: SessionRepository,
        private_authorizer: GatewayPrivateResourceAuthorizer,
        team_id: str,
    ) -> None:
        self._transcript = transcript
        self._credential_actions = credential_actions
        self._sessions = session_repository
        self._private_authorizer = private_authorizer
        self._team_id = team_id

    def list_credential_actions(
        self, *, owner_canonical_user_id: str
    ) -> tuple[PendingCredentialAction, ...]:
        return tuple(
            item
            for item in self._credential_actions(owner_canonical_user_id)
            if self._visible_session(item.session_key, owner_canonical_user_id) is not None
        )[:20]

    def snapshot_cursor(self) -> str:
        return self._transcript.snapshot_cursor()

    def event_cursor_for_sequence(
        self,
        event_sequence: int,
        *,
        reference_cursor: str | None = None,
    ) -> str:
        return self._transcript.event_cursor_for_sequence(
            event_sequence,
            reference_cursor=reference_cursor,
        )

    def cursor_sequence(self, cursor: str) -> int:
        return self._transcript.cursor_sequence(cursor)

    def list_messages(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        before_cursor: str | None,
        limit: int,
    ) -> WebTranscriptHistoryPageV1 | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        page = self._transcript.history_page(
            owner_canonical_user_id=owner_canonical_user_id,
            session_key=session.session_key,
            before_cursor=before_cursor,
            limit=limit,
        )
        return WebTranscriptHistoryPageV1(
            messages=tuple(self._message_view(message) for message in page.messages),
            before_cursor=page.before_cursor,
            has_more=page.has_more,
        )

    def list_all_messages(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
    ) -> tuple[AskTranscriptMessageSnapshotV1, ...] | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        messages = self._transcript.list_all_messages(
            owner_canonical_user_id=owner_canonical_user_id,
            session_key=session.session_key,
        )
        return tuple(
            AskTranscriptMessageSnapshotV1(
                message_id=msg.message_id,
                session_key=msg.session_key,
                conversation_id=msg.conversation_id,
                owner_canonical_user_id=msg.owner_canonical_user_id,
                session_sequence=msg.session_sequence,
                event_sequence=msg.event_sequence,
                role=cast(Literal["user", "assistant", "system"], msg.role),
                content=msg.content,
                message_type=msg.message_type,
                message_level=msg.message_level,
                correlation_id=msg.correlation_id,
                reply_to_message_id=msg.reply_to_message_id,
                attachments=tuple(
                    AskTranscriptAttachmentSnapshotV1(
                        attachment_id=att.attachment_id,
                        filename=att.filename,
                        content_type=att.content_type,
                        kind=att.kind,
                        size_bytes=att.size_bytes,
                        sha256=att.sha256,
                        caption=att.caption,
                    )
                    for att in msg.attachment_references
                ),
                knowledge_view_summary=(
                    WebTranscriptKnowledgeViewSummaryV1(
                        page=msg.knowledge_view_summary.page,
                        revision=msg.knowledge_view_summary.revision,
                        title=msg.knowledge_view_summary.title,
                        section_heading=msg.knowledge_view_summary.section_heading,
                        section_slug=msg.knowledge_view_summary.section_slug,
                        section_pinned=msg.knowledge_view_summary.section_pinned,
                        block_count=msg.knowledge_view_summary.block_count,
                        selection_char_count=msg.knowledge_view_summary.selection_char_count,
                    )
                    if msg.knowledge_view_summary is not None
                    else None
                ),
                created_at_utc=msg.created_at_utc,
            )
            for msg in messages
        )

    def count_turns(self, *, owner_canonical_user_id: str, session_key: str) -> int | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        return self._transcript.count_turns(
            owner_canonical_user_id=owner_canonical_user_id, session_key=session.session_key
        )

    def list_events(
        self,
        *,
        owner_canonical_user_id: str,
        after_cursor: str | None,
        limit: int,
    ) -> WebTranscriptEventPageV1:
        page = self._transcript.event_page(
            owner_canonical_user_id=owner_canonical_user_id,
            after_cursor=after_cursor,
            limit=limit,
        )
        return WebTranscriptEventPageV1(
            messages=tuple(self._message_view(message) for message in page.messages),
            next_cursor=page.next_cursor,
            has_more=page.has_more,
        )

    def record_local_exchange(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        conversation_id: str | None,
        client_request_id: str,
        user_text: str,
        response_text: str,
        response_message_type: str,
    ) -> tuple[WebTranscriptMessageV1, WebTranscriptMessageV1] | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        if session.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                saved_knowledge_page=session.saved_knowledge_page,
            )
        user_message, reply = self._transcript.append_local_exchange(
            session=session,
            route=self._route(owner_canonical_user_id, client_request_id),
            conversation_id=conversation_id or session.conversation_id,
            text=user_text,
            response_text=response_text,
            response_message_type=response_message_type,
        )
        return self._message_view(user_message), self._message_view(reply)

    def record_local_user_message(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        conversation_id: str | None,
        client_request_id: str,
        user_text: str,
        attachments: Sequence[UserTaskAttachment] = (),
    ) -> tuple[WebTranscriptMessageV1, bool] | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        if session.saved_knowledge_page is not None:
            raise SavedAskSessionLockedError(
                "This Ask conversation was saved to a knowledge page and can no longer receive messages.",
                saved_knowledge_page=session.saved_knowledge_page,
            )
        acceptance = self._transcript.accept_user_message_with_status(
            session=session,
            route=self._route(owner_canonical_user_id, client_request_id),
            conversation_id=conversation_id or session.conversation_id,
            text=user_text,
            attachments=tuple(attachments),
        )
        if acceptance is None:
            return None
        return self._message_view(acceptance.message), acceptance.created

    def record_knowledge_view_summary(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        message_id: str,
        knowledge_view: KnowledgeView,
    ) -> WebTranscriptMessageV1 | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        updated = self._transcript.set_knowledge_view_summary(
            session_key=session.session_key,
            message_id=message_id,
            knowledge_view_summary=summarize_knowledge_view(knowledge_view),
        )
        if updated is None:
            return None
        return self._message_view(updated)

    def record_local_response(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        client_request_id: str,
        response: GatewayApplicationResponse,
        finalize_request: Callable[[], None] | None = None,
        lock_request_correlation_id: str | None = None,
    ) -> WebTranscriptMessageV1 | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            if finalize_request is not None:
                finalize_request()
            return None
        route = self._route(owner_canonical_user_id, client_request_id)
        retry = self._transcript.find_retry_exchange(session=session, route=route)
        if retry is None:
            if finalize_request is not None:
                finalize_request()
            return None
        user_message, existing_reply = retry
        if existing_reply is not None:
            if finalize_request is not None:
                finalize_request()
            return self._message_view(existing_reply)
        reply = self._transcript.append_gateway_response(
            session=session,
            route=route,
            response=response,
            reply_to=user_message,
            source_kind=TRANSCRIPT_SOURCE_GATEWAY_LOCAL_RESPONSE,
            finalize_request=finalize_request,
            lock_request_correlation_id=lock_request_correlation_id,
        )
        return self._message_view(reply) if reply is not None else None

    def get_exchange(
        self,
        *,
        owner_canonical_user_id: str,
        session_key: str,
        client_request_id: str,
    ) -> tuple[WebTranscriptMessageV1, WebTranscriptMessageV1 | None] | None:
        session = self._visible_session(session_key, owner_canonical_user_id)
        if session is None:
            return None
        retry = self._transcript.find_retry_exchange(
            session=session,
            route=self._route(owner_canonical_user_id, client_request_id),
        )
        if retry is None:
            return None
        user_message, reply = retry
        return (
            self._message_view(user_message),
            self._message_view(reply) if reply is not None else None,
        )

    def _visible_session(
        self,
        session_key: str,
        owner_canonical_user_id: str,
    ) -> SessionRecord | None:
        session = self._sessions.resolve_session_reference(session_key)
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._private_authorizer.can_access(
                actor_canonical_user_id=owner_canonical_user_id,
                owner_canonical_user_id=session.owner_canonical_user_id,
                resource_type=RESOURCE_GATEWAY_SESSION,
                resource_id=session.session_key,
                action=PRIVATE_ACTION_READ,
                team_id=self._team_id,
            )
        ):
            return None
        return session

    @staticmethod
    def _route(
        owner_canonical_user_id: str,
        client_request_id: str,
    ) -> GatewayRequestRoute:
        return GatewayRequestRoute(
            channel_name=DELIVERY_CHANNEL_WEBSITE,
            user_id=owner_canonical_user_id,
            chat_id=WEB_CHAT_CHAT_ID,
            original_message_id=client_request_id,
            canonical_user_id=owner_canonical_user_id,
        )

    @staticmethod
    def _message_view(message: GatewayTranscriptMessage) -> WebTranscriptMessageV1:
        return WebTranscriptMessageV1(
            message_id=message.message_id,
            client_request_id=(
                message.source_id
                if message.role == TRANSCRIPT_ROLE_USER
                and message.source_kind == TRANSCRIPT_SOURCE_CLIENT_REQUEST
                else None
            ),
            access_request_id=(
                message.source_id if message.source_kind == TRANSCRIPT_SOURCE_ACCESS_REVIEW else None
            ),
            session_key=message.session_key,
            conversation_id=message.conversation_id,
            session_sequence=message.session_sequence,
            event_sequence=message.event_sequence,
            role=cast(
                Literal["user", "assistant", "system"],
                message.role,
            ),
            content=message.content,
            message_type=message.message_type,
            message_level=message.message_level,
            correlation_id=message.correlation_id,
            attachments=tuple(
                WebTranscriptAttachmentV1(
                    attachment_id=attachment.attachment_id,
                    filename=attachment.filename,
                    content_type=attachment.content_type,
                    kind=attachment.kind,
                    size_bytes=attachment.size_bytes,
                    caption=attachment.caption,
                    url=(f"/api/web-chat/attachments/{attachment.attachment_id}"),
                )
                for attachment in message.attachment_references
            ),
            knowledge_view_summary=(
                WebTranscriptKnowledgeViewSummaryV1(
                    page=message.knowledge_view_summary.page,
                    revision=message.knowledge_view_summary.revision,
                    title=message.knowledge_view_summary.title,
                    section_heading=message.knowledge_view_summary.section_heading,
                    section_slug=message.knowledge_view_summary.section_slug,
                    section_pinned=message.knowledge_view_summary.section_pinned,
                    block_count=message.knowledge_view_summary.block_count,
                    selection_char_count=message.knowledge_view_summary.selection_char_count,
                )
                if message.knowledge_view_summary is not None
                else None
            ),
            delivery_status=message.delivery_status,
            created_at_utc=message.created_at_utc,
        )


class WebsiteOperationsApplication:
    """Compose Website team, MCP, delivery, and debug-control capabilities."""

    def __init__(
        self,
        *,
        team: WebsiteTeamPresence,
        mcp: WebsiteMCPControls,
        event_output: GatewayEventOutput,
        operational_controls: GatewayOperationalControlApplication,
        team_commands: GatewayTeamCommandService,
        schedules: GatewayScheduleApplication,
        memory_operations: WebsitePinnedMemoryOperations,
        workspace_browser: WebsiteWorkspaceBrowser,
        sessions: WebsiteSessionApplication | None = None,
    ) -> None:
        self._team = team
        self._mcp = mcp
        self._event_output = event_output
        self._operational_controls = operational_controls
        # The Tasks page's lists and removals go to the team services (website_tasks).
        self._team_commands = team_commands
        self._schedules = schedules
        self._memory_operations = memory_operations
        self._workspace_browser = workspace_browser
        self._sessions = sessions

    def list_web_chat_team_members(self, *, presence_only: bool = False) -> WebTeamMemberListV1:
        return self._team.list_web_chat_team_members(presence_only=presence_only)

    def list_web_chat_workspace_directory(
        self,
        *,
        canonical_user_id: str,
        roles: tuple[str, ...],
        path: str,
    ) -> WebWorkspaceDirectoryV1:
        return self._workspace_browser.list_directory(
            access=GatewayWorkspaceAccess(
                canonical_user_id=canonical_user_id,
                roles=roles,
            ),
            path=path,
        )

    def inspect_web_chat_workspace_file(
        self,
        *,
        canonical_user_id: str,
        roles: tuple[str, ...],
        path: str,
    ) -> WebWorkspaceFileV1:
        return self._workspace_browser.inspect_file(
            access=GatewayWorkspaceAccess(
                canonical_user_id=canonical_user_id,
                roles=roles,
            ),
            path=path,
        )

    def read_web_chat_workspace_content(
        self,
        *,
        canonical_user_id: str,
        roles: tuple[str, ...],
        path: str,
    ) -> GatewayWorkspaceFileContent:
        return self._workspace_browser.read_file_content(
            access=GatewayWorkspaceAccess(
                canonical_user_id=canonical_user_id,
                roles=roles,
            ),
            path=path,
        )

    def open_web_chat_workspace_download(
        self,
        *,
        canonical_user_id: str,
        roles: tuple[str, ...],
        path: str,
    ) -> GatewayWorkspaceFileDownload:
        return self._workspace_browser.open_file_download(
            access=GatewayWorkspaceAccess(
                canonical_user_id=canonical_user_id,
                roles=roles,
            ),
            path=path,
        )

    async def list_web_chat_memories(
        self,
        request: WebMemoryListRequestV1,
    ) -> WebMemoryListV1:
        bank = self._memory_bank(request.scope)
        operation = await self._memory_operation(
            request.context,
            PinnedMemoryCommandPayload(
                bank=bank,
                action="list",
                sort=PINNED_MEMORY_SORT_NEWEST,
                range_start=request.offset + 1,
                range_end=request.offset + request.limit,
            ),
        )
        result = operation.result
        total = int(result.total or 0)
        return WebMemoryListV1(
            scope=request.scope,
            memories=tuple(
                self._memory_view(
                    scope=request.scope,
                    fact=fact,
                    available_actions=operation.available_actions,
                )
                for fact in result.facts
            ),
            offset=request.offset,
            limit=request.limit,
            total=total,
            has_more=request.offset + len(result.facts) < total,
            can_create=operation.can_create,
        )

    async def create_web_chat_memory(
        self, request: WebMemoryCreateRequestV1
    ) -> WebMemoryMutationResultV1:
        operation = await self._memory_operation(
            request.context,
            PinnedMemoryCommandPayload(
                bank=self._memory_bank(request.scope),
                action="create",
                fact_text=request.fact_text,
                tags=list(request.tags),
                invalid_after_utc=(
                    request.invalid_after_utc.isoformat()
                    if request.invalid_after_utc is not None
                    else "never"
                ),
            ),
        )
        fact = operation.result.fact
        if fact is None:
            raise RuntimeError("The manager did not return the created memory.")
        return WebMemoryMutationResultV1(
            scope=request.scope,
            memory_id=fact.memory_id,
            action="create",
            memory=self._memory_view(
                scope=request.scope,
                fact=fact,
                available_actions=operation.available_actions,
            ),
            event_id=operation.result.event_id,
        )

    async def mutate_web_chat_memory(
        self,
        request: WebMemoryMutationRequestV1,
    ) -> WebMemoryMutationResultV1:
        if request.action == "edit" and request.fact_text is None:
            raise ValueError("fact_text is required when editing a memory.")
        bank = self._memory_bank(request.scope)
        expiration = None
        if request.action == "edit":
            expiration = (
                request.invalid_after_utc.isoformat()
                if request.invalid_after_utc is not None
                else "never"
            )
        command = PinnedMemoryCommandPayload(
            bank=bank,
            action="replace" if request.action == "edit" else "delete",
            memory_id=request.memory_id,
            fact_text=request.fact_text,
            tags=list(request.tags) if request.tags is not None else None,
            invalid_after_utc=expiration,
            expected_record_digest=request.expected_record_digest,
        )
        operation = await self._memory_operation(request.context, command)
        result = operation.result
        memory = (
            self._memory_view(
                scope=request.scope,
                fact=result.fact,
                available_actions=operation.available_actions,
            )
            if result.fact is not None
            else None
        )
        return WebMemoryMutationResultV1(
            scope=request.scope,
            memory_id=request.memory_id,
            action=request.action,
            memory=memory,
            event_id=result.event_id,
            deleted=bool(result.deleted),
        )

    async def _memory_operation(
        self,
        context: GatewayRouteContextV1,
        command: PinnedMemoryCommandPayload,
    ) -> GatewayPinnedMemoryOperationResult:
        canonical_user_id = str(context.canonical_user_id or "").strip()
        if not canonical_user_id:
            raise PermissionError("Memory Settings require a registered user.")
        try:
            return await self._memory_operations.execute_pinned_memory_operation(
                command=command,
                session_key=context.session_key,
                channel_name=str(context.channel_name or DELIVERY_CHANNEL_WEBSITE),
                user_id=str(context.user_id or canonical_user_id),
                chat_id=str(context.chat_id or WEB_CHAT_CHAT_ID),
                thread_id=None,
                canonical_user_id=canonical_user_id,
            )
        except GatewayPinnedMemoryConflictError as exc:
            raise WebMemoryConflictError(str(exc)) from exc

    @staticmethod
    def _memory_bank(scope: str) -> Literal["coremem", "usermem"]:
        return "coremem" if scope == "team" else "usermem"

    @staticmethod
    def _memory_view(
        *,
        scope: Literal["personal", "team"],
        fact: PinnedMemoryFactPayload,
        available_actions: tuple[Literal["edit", "delete"], ...],
    ) -> WebMemoryV1:
        return WebMemoryV1(
            scope=scope,
            memory_id=fact.memory_id,
            fact_text=fact.fact_text,
            summary_text=fact.summary_text,
            tags=tuple(fact.tags),
            valid_from_utc=fact.valid_from_utc,
            invalid_after_utc=fact.invalid_after_utc,
            created_at_utc=fact.created_at_utc,
            updated_at_utc=fact.updated_at_utc,
            record_digest=fact.record_digest,
            available_actions=available_actions,
        )

    def list_web_chat_mcp_connections(
        self,
        request: WebMCPConnectionListRequestV1,
    ) -> WebMCPConnectionListV1:
        return self._mcp.list_web_chat_mcp_connections(request)

    def list_web_chat_hosted_mcp_servers(
        self,
        request: WebHostedMCPServerListRequestV1,
    ) -> WebHostedMCPServerListV1:
        return self._mcp.list_web_chat_hosted_mcp_servers(request)

    def decide_web_chat_mcp_connection(
        self,
        request: WebMCPConnectionDecisionRequestV1,
    ) -> WebMCPConnectionDecisionResultV1:
        return self._mcp.decide_web_chat_mcp_connection(request)

    async def control_web_chat_mcp_lifecycle(
        self,
        request: WebMCPLifecycleRequestV1,
    ) -> WebMCPLifecycleResultV1:
        return await self._mcp.control_web_chat_mcp_lifecycle(request)

    @staticmethod
    def _route(
        context: GatewayRouteContextV1,
    ) -> GatewayRequestRoute:
        return GatewayRequestRoute(
            channel_name=context.channel_name,
            user_id=context.user_id,
            chat_id=context.chat_id,
            canonical_user_id=context.canonical_user_id,
        )

    def _require_task_agent(self, agent_id: str) -> None:
        # Browser input selects only an observed member of this gateway's team.
        if not any(member.agent_id == agent_id for member in
                   self._team.list_web_chat_team_members(presence_only=True).members):
            raise ValueError("This agent is no longer available. Refresh Tasks.")

    async def list_web_chat_tasks(self, request: WebTaskListRequestV1) -> WebTaskListV1:
        self._require_task_agent(request.agent_id)
        return await list_tasks(self._team_commands, request)

    async def control_web_chat_tasks(self, request: WebTaskControlRequestV1) -> WebTaskControlResultV1:
        self._require_task_agent(request.agent_id)
        return await control_tasks(self._team_commands, request)

    def _resolve_root_threads_batch(
        self,
        root_keys: tuple[tuple[str | None, str | None], ...],
        owner_canonical_user_id: str | None,
        *,
        raise_on_error: bool = False,
    ) -> dict[tuple[str | None, str | None], tuple[str | None, str | None, str | None]]:
        if self._sessions is None or not root_keys:
            return {}
        resolved: dict[
            tuple[str | None, str | None], tuple[str | None, str | None, str | None]
        ] = {}
        for cid, created_by_task_id in root_keys:
            try:
                resolved[(cid, created_by_task_id)] = (
                    self._sessions.resolve_objective_root_thread(
                        conversation_id=cid,
                        created_by_task_id=created_by_task_id,
                        owner_canonical_user_id=owner_canonical_user_id,
                    )
                )
            except Exception:
                LOGGER.exception(
                    "Could not resolve Web Chat root session for Objective conversation. "
                    "event=web_objective_root_session_lookup_failed conversation_id=%s "
                    "created_by_task_id=%s",
                    cid,
                    created_by_task_id,
                )
                if raise_on_error:
                    raise
                # Fail closed: never expose an unchecked conversation_id when ownership could not be verified.
                resolved[(cid, created_by_task_id)] = (None, None, None)
        return resolved

    async def list_web_chat_objectives(
        self,
        context: GatewayRouteContextV1,
        *,
        fail_on_root_thread_lookup_error: bool = False,
    ) -> WebObjectiveListV1:
        objectives = await self._operational_controls.list_objectives(
            session_key=context.session_key,
            route=self._route(context),
            for_web=True,
        )
        unique_root_keys = tuple(
            dict.fromkeys(
                (item.root_conversation_id, item.created_by_task_id)
                for item in objectives
                if item.root_conversation_id or item.created_by_task_id
            )
        )
        resolved_roots: dict[
            tuple[str | None, str | None], tuple[str | None, str | None, str | None]
        ] = (
            await asyncio.to_thread(
                self._resolve_root_threads_batch,
                unique_root_keys,
                context.canonical_user_id,
                raise_on_error=fail_on_root_thread_lookup_error,
            )
            if self._sessions is not None and unique_root_keys
            else {}
        )
        encoded: list[WebObjectiveV1] = []
        for item in objectives:
            root_key = (item.root_conversation_id, item.created_by_task_id)
            if root_key in resolved_roots:
                visible_cid, root_session_key, root_session_status = resolved_roots[
                    root_key
                ]
            elif self._sessions is None:
                visible_cid = item.root_conversation_id
                root_session_key = None
                root_session_status = None
            else:
                visible_cid = None
                root_session_key = None
                root_session_status = None
            encoded.append(
                WebObjectiveV1.model_validate(
                    {
                        "objective_id": item.objective_id,
                        "record_digest": item.record_digest,
                        "title": item.title,
                        "desired_outcome": item.desired_outcome,
                        "status": item.status,
                        "horizon": item.horizon,
                        "priority": item.priority,
                        "progress_summary": item.progress_summary,
                        "current_focus": item.current_focus,
                        "current_plan_id": item.current_plan_id,
                        "plan_summary": item.plan_summary,
                        "subgoals": [
                            {
                                "step_id": sg.step_id,
                                "title": sg.title,
                                "status": sg.status,
                                "status_detail": sg.status_detail,
                                "result_summary": sg.result_summary,
                                "order_index": sg.order_index,
                                "depends_on_step_ids": list(sg.depends_on_step_ids),
                                "expected_start": sg.expected_start,
                                "expected_end": sg.expected_end,
                                "started_at": sg.started_at,
                                "ended_at": sg.ended_at,
                                "created_at": sg.created_at,
                                "updated_at": sg.updated_at,
                            }
                            for sg in item.subgoals
                        ],
                        "success_criteria": [
                            {
                                "criterion_id": crit.criterion_id,
                                "description": crit.description,
                                "status": crit.status,
                                "evidence_summary": crit.evidence_summary,
                                "updated_at": crit.updated_at,
                            }
                            for crit in item.success_criteria
                        ],
                        "schedule_ids": list(item.schedule_ids),
                        "heartbeat_item_ids": list(item.heartbeat_item_ids),
                        "work_policy_status": item.work_policy_status,
                        "created_at": item.created_at,
                        "satisfied_at": item.satisfied_at,
                        "root_conversation_id": visible_cid,
                        "root_session_key": root_session_key,
                        "root_session_status": root_session_status,
                        "target_date": item.target_date,
                        "next_scheduled_run": item.next_scheduled_run,
                        "needs": [
                            {
                                "need_id": need.need_id,
                                "from_objective_id": need.from_objective_id,
                                "what": need.what,
                                "needed_by": need.needed_by,
                                "state": need.state,
                                "updated_at": need.updated_at,
                                "target_missing": need.target_missing,
                            }
                            for need in item.needs
                        ],
                        "measurements": [
                            {
                                "measurement_id": meas.measurement_id,
                                "name": meas.name,
                                "unit": meas.unit,
                                "target": meas.target,
                                "better_direction": meas.better_direction,
                                "points": [
                                    {
                                        "date": pt.date,
                                        "value": pt.value,
                                        "note": pt.note,
                                    }
                                    for pt in meas.points
                                ],
                                "updated_at": meas.updated_at,
                            }
                            for meas in item.measurements
                        ],
                        "proposals": [
                            {
                                "proposal_id": prop.proposal_id,
                                "question": prop.question,
                                "options": [
                                    {
                                        "option_id": opt.option_id,
                                        "label": opt.label,
                                        "cost": opt.cost,
                                        "consequence": opt.consequence,
                                    }
                                    for opt in prop.options
                                ],
                                "recommended_option_id": prop.recommended_option_id,
                                "state": prop.state,
                                "chosen_option_id": prop.chosen_option_id,
                                "answer_summary": prop.answer_summary,
                                "created_at": prop.created_at,
                                "updated_at": prop.updated_at,
                            }
                            for prop in item.proposals
                        ],
                        "updated_at": item.updated_at,
                        "deletion_requested_at": item.deletion_requested_at,
                        "deleted_at": item.deleted_at,
                        "deletion_summary": item.deletion_summary,
                        "available_actions": list(item.available_actions),
                    }
                )
            )
        return WebObjectiveListV1(objectives=tuple(encoded))

    async def control_web_chat_objective(
        self,
        request: WebObjectiveControlRequestV1,
    ) -> WebObjectiveControlResultV1:
        result = await self._operational_controls.control_objective(
            action=request.action,
            objective_id=request.objective_id,
            expected_digest=request.expected_record_digest,
            session_key=request.context.session_key,
            route=self._route(request.context),
            reason="Authenticated Web Runtime Controls request.",
            for_web=True,
        )
        return WebObjectiveControlResultV1(
            objective_id=result.objective_id,
            action=result.action,
            status=result.status,
            success=result.success,
            message=result.message,
            cancellation_receipts=tuple(
                item.as_dict() for item in result.cancellation_receipts
            ),
        )

    async def list_web_chat_schedules(
        self,
        context: GatewayRouteContextV1,
    ) -> WebScheduleListV1:
        response = await self._schedules.list_with_worker_assignments(
            session_key=context.session_key,
            route=self._route(context),
            owner_wide=True,
        )
        if not response.success:
            raise RuntimeError(response.message or "Schedule inventory failed.")
        # Schedules the runtime manages offer controls only to people who may
        # change them (administrators with authorization on); checked once.
        may_change_system = self._schedules.may_change_system_schedules(self._route(context))
        projected: list[WebScheduleV1] = []
        for schedule in response.schedules:
            actions: tuple[
                Literal["pause", "resume", "disable", "remove", "switch_to_task", "switch_to_fixed_message"],
                ...,
            ] = (
                ("resume", "remove")
                if not schedule.enabled or schedule.paused_until or "paused_until" in schedule.invalid_time_fields
                else ("pause", "disable", "remove")
            )
            if schedule.management_class == ScheduleManagementClass.SYSTEM:
                if not may_change_system:
                    actions = ()
            else:
                toggle_action: Literal["switch_to_task", "switch_to_fixed_message"] = (
                    "switch_to_task"
                    if schedule.action_type == "fixed_message"
                    else "switch_to_fixed_message"
                )
                actions = (*actions, toggle_action)
            # The contract leaves out empty fields; the page names "no agent" as null.
            worker = {"agent_type": None, "agent_id": None, **schedule.worker}
            explanation = worker.get("not_running_explanation")
            if isinstance(explanation, dict):
                worker["not_running_explanation"] = explanation.get("text")
            projected.append(
                WebScheduleV1(
                    schedule_id=schedule.schedule_id,
                    record_digest=schedule.seen_version,
                    schedule_name=schedule.schedule_name,
                    objective_id=schedule.objective_id,
                    management_class=schedule.management_class.value,
                    action_type=schedule.action_type,
                    system_schedule_kind=(
                        (schedule.system_schedule_kind or "unclassified")
                        if schedule.management_class == ScheduleManagementClass.SYSTEM
                        else None
                    ),
                    enabled=schedule.enabled,
                    paused_until=schedule.paused_until,
                    next_fire_at=schedule.next_fire_at,
                    worker_assignment=WebScheduleWorkerAssignmentV1.model_validate(worker),
                    available_actions=actions,
                )
            )
        list_defaults_fn = getattr(self._schedules, "list_kind_defaults", None)
        if callable(list_defaults_fn):
            can_manage_defaults, raw_defaults = await asyncio.to_thread(
                list_defaults_fn, self._route(context)
            )
        else:
            can_manage_defaults, raw_defaults = False, ()
        available_types_fn = getattr(self._schedules, "available_kind_default_agent_types", None)
        available_agent_types: tuple[str, ...] = (
            tuple(await asyncio.to_thread(available_types_fn))
            if can_manage_defaults and callable(available_types_fn)
            else ()
        )
        kind_defaults = tuple(
            WebScheduleKindDefaultV1(
                schedule_kind=item.schedule_kind,
                target_agent_type=item.target_agent_type,
                set_by=item.set_by,
                set_at_utc=item.set_at_utc,
            )
            for item in raw_defaults
        )
        return WebScheduleListV1(
            schedules=tuple(projected),
            kind_defaults=kind_defaults,
            can_manage_kind_defaults=can_manage_defaults,
            available_agent_types=available_agent_types,
        )

    async def control_web_chat_schedule(
        self,
        request: WebScheduleControlRequestV1,
    ) -> WebScheduleControlResultV1:
        paused_until = request.paused_until
        if request.action == "pause" and paused_until is None:
            raise ValueError("Schedule pause requires paused_until.")
        method = getattr(self._schedules, request.action)
        kwargs: dict[str, object] = {
            "session_key": request.context.session_key,
            "route": self._route(request.context),
            "expected_record_digest": request.expected_record_digest,
        }
        if request.action == "pause":
            assert paused_until is not None
            kwargs["paused_until"] = paused_until.isoformat()
        success = await method(request.schedule_id, **kwargs)
        return WebScheduleControlResultV1(
            schedule_id=request.schedule_id,
            action=request.action,
            success=bool(success),
        )

    async def control_web_chat_schedule_kind_default(
        self,
        request: WebScheduleKindDefaultControlRequestV1,
    ) -> WebScheduleKindDefaultControlResultV1:
        route = self._route(request.context)
        if request.action == "set":
            if not request.target_agent_type or not request.target_agent_type.strip():
                raise ValueError("target_agent_type is required to set a schedule kind default.")
            updated = await asyncio.to_thread(
                self._schedules.set_kind_default,
                schedule_kind=request.schedule_kind,
                target_agent_type=request.target_agent_type.strip(),
                route=route,
            )
            return WebScheduleKindDefaultControlResultV1(
                action="set",
                schedule_kind=request.schedule_kind.strip().lower(),
                success=True,
                message="Schedule kind default saved. Existing schedules were not moved.",
                kind_defaults=tuple(
                    WebScheduleKindDefaultV1(
                        schedule_kind=item.schedule_kind,
                        target_agent_type=item.target_agent_type,
                        set_by=item.set_by,
                        set_at_utc=item.set_at_utc,
                    )
                    for item in updated
                ),
            )
        removed, updated = await asyncio.to_thread(
            self._schedules.remove_kind_default,
            schedule_kind=request.schedule_kind,
            route=route,
        )
        return WebScheduleKindDefaultControlResultV1(
            action="remove",
            schedule_kind=request.schedule_kind.strip().lower(),
            success=bool(removed),
            message=(
                "Schedule kind default removed. Existing schedules were not moved."
                if removed
                else "That schedule kind default was already removed."
            ),
            kind_defaults=tuple(
                WebScheduleKindDefaultV1(
                    schedule_kind=item.schedule_kind,
                    target_agent_type=item.target_agent_type,
                    set_by=item.set_by,
                    set_at_utc=item.set_at_utc,
                )
                for item in updated
            ),
        )

    async def emit_delivery_event(self, event: GatewayDeliveryEvent) -> bool:
        await self._event_output.emit(event)
        return True

    async def send_context_debug_dump_control(
        self,
        *,
        enabled: bool,
        mode: str,
        session_key: str,
        conversation_id: str | None,
        channel_name: str,
        user_id: str,
        chat_id: str,
        thread_id: str | None,
        canonical_user_id: str | None,
    ) -> GatewayApplicationResponse:
        response = await self._operational_controls.set_context_debug_dump(
            GatewayContextDebugControlRequest(
                enabled=enabled,
                mode=mode,
                session_key=session_key,
                conversation_id=conversation_id,
                route=GatewayRequestRoute(
                    channel_name=channel_name,
                    user_id=user_id,
                    chat_id=chat_id,
                    thread_id=thread_id,
                    canonical_user_id=canonical_user_id,
                ),
            )
        )
        return gateway_response_view(response)
