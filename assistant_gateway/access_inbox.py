"""The gateway's access Inbox: reviews of waiting access requests, and notices.

Agents store requests and notices in the access store (``access_control``);
the gateway is where people see and decide them:

- **Reviews.** Who decides follows ``AccessRequests.may_decide`` (decision
  D13): a request for work for a person who holds the access is decided only
  by that person; one they lack access for (``person_lacks_access``), system
  work, and staged changes go to whoever could give it (administrators for
  team targets), and a change's owner (a file sent into their folder) may
  decide it too. The person the task works for, and a person who asked,
  also see it. Each card lists every row to approve; grant rows carry a
  "Keep for later tasks" box (off: this task only). Deciding creates the
  grants with the reviewer's own authority, and changes the gateway applies
  at the decision (file deliveries, proposals) are applied then.
- **Announcements.** Each new waiting request is announced once in a chat:
  the task's own conversation when the person there can decide, otherwise the
  instance's proactive session when its owner can. Otherwise it waits in the
  Inbox. A staged change is announced with its one-line summary
  (``headline``); the Inbox keeps the full effect list. The announcement
  carries the request id and its review choices, so Telegram and Discord
  show them as buttons; a press decides here as the linked person
  (``assistant_gateway.application.access_reviews``). Web Chat records the
  request id on the transcript message and shows a card that reads the
  request (``review``) and decides through the same ``decide``. Other
  channels show the Inbox link.
- **One decision at a time.** A decision stores its grants and its outcome
  in one transaction (``AccessRequests.decide``), so pressing a button
  twice, or deciding in chat and on the web card at once, decides once: the
  second press finds the request decided, or is told someone is deciding it
  while a proposal or a sent file is being applied. Each maintenance pass
  ends grants that carry the approval id of a request that was not granted
  (``end_grants_without_granted_outcome``; only an older version left such
  grants).
- **Waking the agent.** After a decision the gateway sends a signed protocol 1
  ``access.resolved`` frame to ``work.team`` via its durable outbox (carrying an
  ``access_request`` authority token for the deciding person), and ``team_services``
  delivers ``access.decision`` to the waiting agent holder. When the transport is
  down the message is retried by the outbox drainer and the maintenance pass
  (``AccessRepository.unsent_resolutions``).
- **Notices** are silent (decision D3): listed here, read-marked per person,
  never pushed to a chat.

The Access page (``assistant_gateway.access_map``) is built here too, on the
same access service and membership lookup, so the gateway runs one Cedar
evaluator for people's decisions.

Nothing here trusts a person's roles from the browser: they come from active
team memberships in the gateway's identity store at each call.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Sequence, Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import quote

from access_catalog.catalog import CatalogSource, ToolCatalog
from access_control.cedar import CedarAccessClient
from access_control.decisions import UNCONFINED_EXECUTION_TOOL_ID, AccessService, HandDownRefused
from access_control.entities import PersonPrincipal, agent_role_resolver
from ua_kernel.person_roles import effective_roles, is_administrator
from access_control.tool_removals import parse_tool_removal_row_target
from access_control.inbox import StoredAccessInbox
from access_control.requests import (
    ACCESS_PROPOSAL_CHANGE,
    CUSTODY_MOVE_WITHDRAWAL_CODE,
    LEVEL_WORDS,
    SAVED_BEFORE_WORK_IDS,
    AccessRequests,
    ChangeApplier,
    before_work_ids,
    is_custody_move_withdrawal,
)
from assistant_gateway.tool_setup_guide import GatewaySetupGuide
from access_control.grant_entries import lasting_order
from assistant_gateway.access_choice_effects import ChoiceWords, chat_effect_lines, choice_effects, default_variant
from assistant_gateway.access_map import LIFETIME_WORDS as MAP_LIFETIME_WORDS, GatewayAccessMap
from assistant_gateway.access_setup import MembershipRoles
from assistant_gateway.knowledge_advance_approval import GatewayKnowledgeAdvanceApproval
from assistant_gateway.personal_setup import GatewayPersonalSetup, PersonalSetupSteps
from assistant_gateway.proposal_follow_ups import (
    PendingFollowUpLink,
    ProposalFollowUpTracker,
    form_key,
    parse_utc,
)
from assistant_gateway.application.access_reviews import (
    ACCESS_REVIEW_CHOICE_LABELS,
    CHANGE_REVIEW_CHOICES,
    CHANGE_REVIEW_CHOICE_LABELS,
    WEB_CHANGE_CHOICE_LABELS,
    WEB_PROPOSAL_CHOICE_LABELS,
    WEB_REVIEW_CHOICE_LABELS,
)
from assistant_gateway.application.account_links import (
    ACCOUNT_LINK_PURPOSE_ACCOUNT,
    ACCOUNT_LINK_PURPOSE_GATE,
    AccountLinkPurpose,
    AccountLinkForm,
    account_link_restart_command,
)
from assistant_gateway.application.access_inbox_ports import NoticeQuery
from assistant_gateway.application.gateway_application import GatewayDeliveryEvent
from assistant_gateway.application.ports import GatewayMessageServerReconnecting
from assistant_gateway.application.team_commands import PersonCopyNotCurrent
from assistant_gateway.application.tool_setup import PageEnding
from assistant_gateway.application.web_chat_threads import WaitingApproval
from ua_kernel.gateway_domain.message_types import ACCESS_REVIEW_MESSAGE_TYPE
from ua_kernel.gateway_domain.protocol1_ports import (
    AccessDecisionPersonRefMissing,
    GatewayAccessResolvedDispatch,
    GatewayProtocol1WorkPort,
    deterministic_access_decision_id,
)
from custom_messages.enums import ChangeRecordKind
from custom_messages.contracts.access_v2 import (
    AccessRequestKind,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestStatus,
    AccessRequestV1,
    AccessReviewChoice,
    GrantLifetime,
    LinkOwnerKind,
    LinkPurpose,
    ReviewItemV1,
    SubjectKind,
    ToolKind,
)
from secure_tools.broker_pages import card_view_url
from access_control.data_folders import DataFolderRegistry, folder_roots_provider, protected_locations
from access_control.folders import FolderRoots
from assistant_gateway.file_sharing import FILE_DELIVERY_KIND, GatewayFileSharing
from access_control.proposals import ACCESS_PROPOSAL_KIND, ProposalApplier
from access_control.tool_setup_states import ToolSetupStates
from mcp_control.registry import MCPConnectionStore, resolve_mcp_connection_paths
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.yaml_loading import load_yaml
from runtime_settings.services import web_service_urls
from id_generation import new_id
from storage.access_repository import AccessRepository
from storage.change_cases import ChangeCaseRecord, ChangeCaseStore
from storage.change_ledger import (
    MEASUREMENT_FIELD_PREFIX,
    MEASUREMENT_NAME_FIELD_PREFIX,
    PLAN_STEP_FIELD_PREFIX,
    PROPOSAL_FIELD_PREFIX,
    CaseState,
    split_measurement_point_field_key,
)
from storage.config import StorageSettings

MAINTENANCE_INTERVAL_SECONDS = 5.0
LIFETIME_WORDS = {
    "one_time": "one use, in this task",
    "task": "for this task",
    "until": "until a set time",
    "until_revoked": "until someone removes it",
}
UNCONFINED_ONE_TIME_WORDS = "one use (one call and all its commands), in this task"
UNCONFINED_ONE_TIME_EFFECT = "One use covers one tool call and all its commands."
_CHANGE_CHOICE_TO_STATUS: dict[str, str] = {
    "keep_current": "kept",
    "use_change": "used",
    "stop_request": "stopped",
    "withdrawn_by_message": "withdrawn",
}


def _request_lifetime_words(request: AccessRequestV1) -> str:
    if (
        request.lifetime is GrantLifetime.ONE_TIME
        and request.target.id.partition("#")[0] == UNCONFINED_EXECUTION_TOOL_ID
    ):
        return UNCONFINED_ONE_TIME_WORDS
    return LIFETIME_WORDS[request.lifetime.value]


@dataclass(frozen=True)
class GatewayAccessInboxSettings:
    team_id: str
    instance_name: str
    lead_agent_type: str
    inbox_url: str  # the web chat page; the Inbox view is ?view=inbox
    instance_root: Any
    storage_settings: StorageSettings
    cedar_binary: str | None
    # With authorization off the Access page shows only that it is off.
    authorization_enabled: bool
    # Where no data folder may reach (access_control.data_folders).
    protected_locations: tuple[Any, ...] = ()
    # Configured addresses of the instance's own services (the Crawl4AI web tool).
    service_urls: Any = None
    # Operational Inbox notice kinds muted by operator/TeamLead setting (gateway.inbox_muted_notice_kinds).
    inbox_muted_notice_kinds: tuple[str, ...] = ()
    config_path: Path | None = None


class GatewayAccessRequestsSource:
    """The gateway's access service, opened on first use, with the current tool catalog.

    Shared by the Inbox and the ``/access`` chat commands so the gateway runs
    one Cedar evaluator for people's access decisions.
    """

    def __init__(
        self,
        settings: GatewayAccessInboxSettings,
        *,
        person_roles_of: Callable[[str], tuple[str, ...] | None] | None = None,
    ) -> None:
        self._settings = settings
        self._person_roles_of = person_roles_of
        self._catalogs = CatalogSource(settings.instance_root, service_urls=settings.service_urls)
        self._store: AccessRepository | None = None
        self._service: AccessService | None = None
        self._closed = False
        self._service_lock = threading.Lock()
        # Changes the gateway applies when a person approves them (file
        # deliveries, access proposals); see access_control.requests.ChangeApplier.
        self.appliers: dict[str, ChangeApplier] = {}

    def store(self) -> AccessRepository:
        """The cached access store without refreshing the tool catalog or starting Cedar (C09)."""

        with self._service_lock:
            if self._closed:
                raise RuntimeError("Access requests source is closed.")
            if self._store is None:
                self._store = AccessRepository(self._settings.storage_settings)
            return self._store

    def requests(self) -> AccessRequests:
        with self._service_lock:
            if self._closed:
                raise RuntimeError("Access requests source is closed.")
            if self._service is None:
                if self._store is None:
                    self._store = AccessRepository(self._settings.storage_settings)
                store = self._store
                self._service = AccessService(
                    store=store,
                    catalog=self._catalogs.current(),
                    cedar=CedarAccessClient(binary=self._settings.cedar_binary),
                    team_id=self._settings.team_id,
                    agent_role_of=agent_role_resolver(self._settings.lead_agent_type),
                    lead_agent_type=self._settings.lead_agent_type,
                    folder_roots=folder_roots_provider(
                        self._settings.instance_root,
                        store,
                        self._settings.team_id,
                        protected=self._settings.protected_locations,
                    ),
                )
            service = self._service
            service.catalog = self._catalogs.current()
        return AccessRequests(
            service=service,
            inbox=StoredAccessInbox(service.store),
            lead_agent_type=self._settings.lead_agent_type,
            appliers=dict(self.appliers),
            person_roles_of=self._person_roles_of,
        )

    def folder_roots(self) -> FolderRoots | None:
        """Current folder roots for this instance, or None when no instance root is set."""

        provider = folder_roots_provider(
            self._settings.instance_root,
            AccessRepository(self._settings.storage_settings),
            self._settings.team_id,
            protected=self._settings.protected_locations,
        )
        return provider() if provider is not None else None

    @property
    def catalogs(self) -> CatalogSource:
        return self._catalogs

    def setup_states(self) -> ToolSetupStates:
        """People's last known tool setup states (access_control.tool_setup_states); both modes."""

        return ToolSetupStates(AccessRepository(self._settings.storage_settings))

    def data_folders(self) -> DataFolderRegistry:
        """The team's data folders (decision D16); works in both authorization modes."""

        return DataFolderRegistry(AccessRepository(self._settings.storage_settings), self._settings.team_id)

    def send_notice(self, notice: AccessNoticeV1) -> None:
        """Store a notice for the Inbox; works in both authorization modes (no access service needed)."""

        StoredAccessInbox(AccessRepository(self._settings.storage_settings)).send_notice(notice)

    def send_notice_once(self, notice: AccessNoticeV1) -> bool:
        """Store a notice unless one with its id exists; True when stored (the Status page's problem notices)."""

        return AccessRepository(self._settings.storage_settings).create_notice_if_absent(notice)

    def close(self) -> None:
        with self._service_lock:
            self._closed = True
            if self._service is not None:
                self._service.cedar.close()
                self._service = None


def access_review_url(inbox_url: str | None, request_id: str | None = None) -> str:
    """The web chat's Inbox view, opened at one request when given."""

    base = inbox_url or "/webchat"
    anchor = f"#access_request={quote(request_id, safe='')}" if request_id else ""
    return f"{base}?view=inbox{anchor}"


class GatewayAccessInbox:
    def __init__(
        self,
        *,
        settings: GatewayAccessInboxSettings,
        memberships: MembershipRoles,
        session_repository: Any,
        proactive_session: Callable[[], Any],
        emit_delivery_event: Callable[[GatewayDeliveryEvent], Awaitable[None]],
        protocol1_work: GatewayProtocol1WorkPort | None = None,
        person_ref_resolver: Callable[[str], str | None] | None = None,
        session_by_delivery_ref: Callable[[str], Any] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._memberships = memberships
        self._sessions = session_repository
        self._proactive_session = proactive_session
        self._emit = emit_delivery_event
        self._protocol1_work = protocol1_work
        self._person_ref_resolver = person_ref_resolver
        self._session_by_delivery_ref = session_by_delivery_ref
        self._logger = logger or logging.getLogger(__name__)
        self._source = GatewayAccessRequestsSource(
            settings,
            person_roles_of=lambda person_id: memberships.roles_of(person_id, settings.team_id),
        )
        self.file_sharing = GatewayFileSharing(
            requests=self.requests,
            person=self.person,
            workspaces_dir=InstanceLayout.at(settings.instance_root).workspaces_dir
            if settings.instance_root
            else Path("workspaces"),
            team_people=lambda: memberships.team_people(settings.team_id),
            display_name=memberships.display_name,
            authorization_enabled=settings.authorization_enabled,
        )
        self._source.appliers[FILE_DELIVERY_KIND] = self.file_sharing
        self.proposals = ProposalApplier(
            requests=self.requests,
            instance_root=Path(settings.instance_root) if settings.instance_root else Path("."),
            catalogs=self._source.catalogs,
            data_folders=self.data_folders,
            protected=tuple(settings.protected_locations),
            person=self.person,
            # Proposals install MCP servers from the instance's registry (plan 7d).
            mcp_store=self._mcp_store if settings.instance_root else None,
        )
        self._source.appliers[ACCESS_PROPOSAL_KIND] = self.proposals
        self._muted_cache_key: tuple[int, int] | None = None
        self._muted_cache_value: tuple[str, ...] = tuple(settings.inbox_muted_notice_kinds)
        self._muted_cache_lock = threading.Lock()
        # Set by the gateway: opens and watches the account link forms an
        # approved proposal asks for (assistant_gateway.application.tool_setup).
        self._tool_setups: Any = None
        # Approved proposals whose decision notice waits until their account
        # link forms end (or while decide() is opening links / sending), so
        # maintenance never races decide() or wakes TeamLead prematurely.
        # Memory only: after a restart the maintenance loop sends the notice.
        self._held_resolutions: set[str] = set()
        self._resolution_hold_counts: dict[str, int] = {}
        # Live proposal follow-up account-link forms and recent outcomes,
        # scoped strictly to the approving person.
        self._follow_ups = ProposalFollowUpTracker()
        # Cached store for R2 change reviews (works even when authorization is off).
        self._change_cases_lock = threading.Lock()
        self._change_cases_store: ChangeCaseStore | None = None
        # Per-card single-resolution claim guard: ensures the gateway sends at most one
        # access.resolved (decision OR withdrawn_by_message) per change-review card.
        self._change_resolution_lock = threading.Lock()
        self._claimed_change_resolutions: dict[str, str] = {}
        self._queued_change_resolutions: set[str] = set()
        self.access_map = GatewayAccessMap(
            requests=self.requests,
            person=self.person,
            display_name=memberships.display_name,
            lead_agent_type=settings.lead_agent_type,
            authorization_enabled=settings.authorization_enabled,
            file_sharing=self.file_sharing,
            data_folders=self.data_folders,
            protected_locations=tuple(settings.protected_locations),
            schedule_name=self._schedule_name,
        )
        # The Knowledge page's advance-approval switch (fn:knowledge_publish).
        self.knowledge_approval = GatewayKnowledgeAdvanceApproval(
            requests=self.requests,
            person=self.person,
            lead_agent_type=settings.lead_agent_type,
            authorization_enabled=settings.authorization_enabled,
        )

    def _muted_notice_kinds(self) -> tuple[str, ...]:
        """Current muted Inbox notice kinds, reloading instance_config.yaml on change so TeamLead updates apply immediately."""

        config_path = self._settings.config_path
        if config_path is None:
            return tuple(self._settings.inbox_muted_notice_kinds)
        try:
            stat = config_path.stat()
        except OSError:
            return tuple(self._settings.inbox_muted_notice_kinds)
        cache_key = (stat.st_mtime_ns, stat.st_size)
        with self._muted_cache_lock:
            if self._muted_cache_key == cache_key:
                return self._muted_cache_value
        try:
            from custom_messages.contracts.access_v2 import normalize_muted_inbox_notice_kinds

            raw = load_yaml(config_path.read_text(encoding="utf-8"))
            gateway_section = raw.get("gateway") if isinstance(raw, Mapping) else None
            raw_muted = (
                gateway_section.get("inbox_muted_notice_kinds")
                if isinstance(gateway_section, Mapping)
                else None
            )
            muted = tuple(normalize_muted_inbox_notice_kinds(raw_muted))
        except (OSError, ValueError) as exc:
            self._logger.warning(
                "Could not reload gateway.inbox_muted_notice_kinds from %s (%s); keeping previous muted list. "
                "event=inbox_muted_notice_kinds_reload_failed path=%s error=%s",
                config_path,
                exc,
                config_path,
                exc,
            )
            return self._muted_cache_value
        with self._muted_cache_lock:
            self._muted_cache_key = cache_key
            self._muted_cache_value = muted
            return muted

    @property
    def tool_setups(self) -> Any:
        return self._tool_setups

    @tool_setups.setter
    def tool_setups(self, service: Any) -> None:
        """The gateway's setup service; it reads step words and workflow links through a guide made here."""

        self._tool_setups = service
        if service is not None:
            service.guide = GatewaySetupGuide(
                catalogs=self._source.catalogs,
                storage_settings=self._settings.storage_settings,
                team_id=self._settings.team_id,
                site_url=self._settings.inbox_url,
            )

    # -- the access service -----------------------------------------------------

    def _schedule_name(self, schedule_id: str) -> str:
        """A scheduled job's readable name for the Access page ("" when it has none or is gone)."""

        from storage.schedule_repository import create_schedule_repository

        try:
            row = create_schedule_repository(self._settings.storage_settings, logger=self._logger).get_schedule_row(
                schedule_id
            )
        except Exception:  # noqa: BLE001 - the card shows the schedule's id instead
            self._logger.warning(
                "Could not read a schedule's name for the Access page. event=access_map_schedule_name_failed "
                "schedule_id=%s",
                schedule_id,
                exc_info=True,
            )
            return ""
        return str(row[2] or "") if row else ""

    def requests(self) -> AccessRequests:
        return self._source.requests()

    def change_cases(self) -> ChangeCaseStore | None:
        """Open the shared ``change_cases`` store (works even when authorization is disabled)."""

        with self._change_cases_lock:
            if self._change_cases_store is None:
                self._change_cases_store = ChangeCaseStore(self._settings.storage_settings)
            return self._change_cases_store

    def setup_states(self) -> ToolSetupStates:
        """People's last known tool setup states, for the gateway's setup pages."""

        return self._source.setup_states()

    def data_folders(self) -> DataFolderRegistry:
        return self._source.data_folders()

    def folder_roots(self) -> FolderRoots | None:
        return self._source.folder_roots()

    def send_notice(self, notice: AccessNoticeV1) -> None:
        self._source.send_notice(notice)

    def display_name(self, person_id: str) -> str:
        """The person's name as the gateway knows it; the id when there is none."""

        return self._memberships.display_name(person_id)

    def send_notice_once(self, notice: AccessNoticeV1) -> bool:
        return self._source.send_notice_once(notice)

    def access_store(self) -> AccessRepository:
        """The access store (both authorization modes), for trusted gateway work such as the onboarding hand-over."""

        return AccessRepository(self._settings.storage_settings)

    def catalog(self) -> ToolCatalog:
        """The current tool catalog (built-in tools, the instance's web API tools and MCP connections)."""

        return self._source.catalogs.current()

    @functools.cached_property
    def personal_setup(self) -> GatewayPersonalSetup:
        """A newly added person's first-time setup (``assistant_gateway.personal_setup``) on this access store.

        Built on first use: it needs the identity repository's event log,
        which only the gateway's own memberships carry.
        """

        return GatewayPersonalSetup(
            steps=PersonalSetupSteps(store=self.access_store, catalog=self.catalog, team_id=self._settings.team_id),
            events=self._memberships.user_events,
            emit=self._emit,
        )

    def _mcp_store(self) -> MCPConnectionStore:
        return MCPConnectionStore(resolve_mcp_connection_paths(self._settings.instance_root))

    @property
    def protected_locations(self) -> tuple[Any, ...]:
        return self._settings.protected_locations

    def close(self) -> None:
        self._source.close()

    def person(self, person_id: str) -> PersonPrincipal | None:
        roles = self._memberships.roles_of(person_id, self._settings.team_id)
        return PersonPrincipal(person_id, self._settings.team_id, roles) if roles else None

    @staticmethod
    def _can_decide(requests: AccessRequests, person: PersonPrincipal, request: AccessRequestV1) -> bool:
        return requests.may_decide(person, request)

    # -- presenting -------------------------------------------------------------

    def review_url(self, request_id: str | None = None) -> str:
        return access_review_url(self._settings.inbox_url, request_id)

    @staticmethod
    def title(requests: AccessRequests, request: AccessRequestV1) -> str:
        if request.change is not None:
            if request.requested_by_person_id:
                return request.change.title
            return f"{request.requester_agent_type} asks to make a change: {request.change.title}"
        words = LEVEL_WORDS[request.level]
        name = requests.target_name(request.target)
        recipient = requests.subject_name(request.subject)
        if recipient != request.requester_agent_type:
            return f"{request.requester_agent_type} asks to give {recipient} {words} access to {name}"
        return f"{request.requester_agent_type} asks for {words} access to {name}"

    @classmethod
    def headline(cls, requests: AccessRequests, request: AccessRequestV1) -> str:
        """One line for chat and the chat card: the change's trusted summary, or the access asked for.

        A staged change leads with the summary its staging service wrote from
        the plan (``ChangeProposalV1.summary``); the Inbox keeps the full
        effect list. A person's own request (a file delivery) names them in
        its summary already.
        """

        if request.change is not None:
            if request.requested_by_person_id:
                return request.change.summary
            return f"{request.requester_agent_type} asks for approval: {request.change.summary}"
        return f"{cls.title(requests, request)} ({_request_lifetime_words(request)})."

    def _decided_by_name(self, request: AccessRequestV1) -> str | None:
        decider = request.decided_by
        if decider is None:
            return None
        if decider.kind is SubjectKind.USER:
            return self._memberships.display_name(decider.id)
        return decider.id

    def _work_words(self, request: AccessRequestV1, viewer_id: str) -> str:
        if not request.person_id:
            return "work for nobody (system work)"
        if request.person_id == viewer_id:
            return "your work"
        return f"{self._memberships.display_name(request.person_id)}'s work"

    @staticmethod
    def _tool_removal_row_visible(requests: AccessRequests, viewer: PersonPrincipal, item: ReviewItemV1) -> bool:
        """Apply ``access_map.py`` privacy rules to ``tool_removal`` detail rows for non-administrators."""

        parsed = parse_tool_removal_row_target(item)
        if parsed is None:
            return True
        kind, record_id = parsed
        if kind == "link":
            link = requests.service.store.get_link(record_id)
            if link is None:
                return False
            return link.owner_kind is LinkOwnerKind.TEAM or link.owner_id == viewer.person_id
        grant = requests.service.store.get(record_id)
        if grant is None:
            return False
        if grant.subject.kind is SubjectKind.USER:
            return grant.subject.id == viewer.person_id
        return grant.for_person_id in {None, viewer.person_id}

    @classmethod
    def _visible_change_items(
        cls, requests: AccessRequests, request: AccessRequestV1, viewer: PersonPrincipal | None
    ) -> list[ReviewItemV1]:
        assert request.change is not None
        if viewer is None or is_administrator(viewer.roles):
            return list(request.change.items)
        return [
            item
            for item in request.change.items
            if item.section != "tool_removal" or cls._tool_removal_row_visible(requests, viewer, item)
        ]

    def review_rows(
        self, requests: AccessRequests, request: AccessRequestV1, *, viewer: PersonPrincipal | None = None
    ) -> list[dict[str, Any]]:
        """Each thing to approve, one row each; grant rows may be kept for later tasks.

        A staged change or proposal brings its own rows. An access request is
        one row; it is keepable when it is for a task and asks for longer than
        the task (without a task the access lasts as asked, with no box). For
        non-administrator viewers, ``tool_removal`` detail rows belonging to
        other people are omitted.
        """

        if request.change is not None:
            if request.change.items:
                return [
                    item.model_dump(mode="json")
                    for item in self._visible_change_items(requests, request, viewer)
                ]
            return [
                {"item_id": f"effect-{index}", "section": "access", "text": line, "flags": [], "keepable": False}
                for index, line in enumerate(request.change.effect)
            ]
        text = (
            f"{requests.subject_name(request.subject)}: {LEVEL_WORDS[request.level]} access to "
            f"{requests.target_name(request.target)}"
        )
        flags = ["full_access"] if request.level.value == "full" else []
        tool = requests.service.catalog.tools.get(request.target.id.partition("#")[0])
        if tool is not None and tool.kind is ToolKind.CODE:
            flags.append("runs_code")
        keepable = bool(request.work_id) and request.lifetime.value in {"until", "until_revoked"}
        # The team lead may be allowed to hand what it asks for on to workers.
        can_hand_on = request.requester_agent_type == self._settings.lead_agent_type
        return [
            {
                "item_id": "access",
                "section": "access",
                "text": text,
                "flags": flags,
                "keepable": keepable,
                "can_hand_on": can_hand_on,
            }
        ]

    @classmethod
    def effect_lines(
        cls, requests: AccessRequests, request: AccessRequestV1, *, viewer: PersonPrincipal | None = None
    ) -> list[str]:
        """What approving does: a change's effect, or what a code tool lets agents do.

        Code tools say it in their catalog description; for ``code:unconfined``
        that is running code with the runtime's own rights, so a person sees it
        before approving (decision D9). For non-administrator viewers,
        ``tool_removal`` detail lines belonging to other people are omitted.
        """

        if request.change is not None:
            if (
                viewer is not None
                and not is_administrator(viewer.roles)
                and request.change.items
                and any(item.section == "tool_removal" for item in request.change.items)
            ):
                return [item.text[:1000] for item in cls._visible_change_items(requests, request, viewer)[:40]]
            return list(request.change.effect)
        if before_work_ids(request):
            return [SAVED_BEFORE_WORK_IDS]
        lines = GatewayAccessInbox.entry_lines(requests, request)
        tool_id = request.target.id.partition("#")[0]
        tool = requests.service.catalog.tools.get(tool_id)
        if tool is not None and tool.kind is ToolKind.CODE and tool.description:
            lines.append(tool.description)
        if tool_id == UNCONFINED_EXECUTION_TOOL_ID and request.lifetime is GrantLifetime.ONE_TIME:
            lines.append(UNCONFINED_ONE_TIME_EFFECT)
        return lines

    @staticmethod
    def entry_lines(requests: AccessRequests, request: AccessRequestV1) -> list[str]:
        """What approving does to the agent's access on the same tool (one entry per tool).

        Said only while the request waits: afterwards the entry has changed.
        """

        if request.status is not AccessRequestStatus.WAITING:
            return []
        holder, replaced, kept = requests.access_beside(request)
        if holder is None:
            return []
        recipient = requests.subject_name(holder)
        tool = requests.target_name(request.target)
        lines = []
        if replaced:
            held = max(replaced, key=lasting_order)
            lines.append(
                f"{recipient} now has {LEVEL_WORDS[held.level]} access to {tool} "
                f"{MAP_LIFETIME_WORDS[held.lifetime]}. Approving replaces it."
            )
        if kept:
            held = max(kept, key=lasting_order)
            lines.append(
                f"{recipient} keeps its {LEVEL_WORDS[held.level]} access to {tool} "
                f"{MAP_LIFETIME_WORDS[held.lifetime]}; approving adds this beside it."
            )
        return lines

    @staticmethod
    def review_choices(request: AccessRequestV1, *, web: bool = False) -> list[AccessReviewChoice]:
        """What a person deciding this request may choose.

        The web card has a "Keep for later tasks" box, so it offers Approve,
        Approve reading only and Deny. Chat buttons have no box: "for this
        task" and "keep" are separate buttons there, and a change or proposal
        is approved as a whole.
        """

        more_than_read = request.level.value != "read"
        # F11: An action-digest-bound one-time request asks to run one exact action at request.level;
        # downgrading it to read-only via approve_read cannot authorize that action.
        can_downgrade_read = more_than_read and not (
            request.lifetime is GrantLifetime.ONE_TIME and bool(request.action_digest)
        )
        if before_work_ids(request):
            return [AccessReviewChoice.DENY]
        if request.change is not None:
            approve = AccessReviewChoice.APPROVE if web else AccessReviewChoice.APPROVE_ALL
            return [approve, AccessReviewChoice.DENY]
        if web:
            return [
                choice
                for choice in (AccessReviewChoice.APPROVE, AccessReviewChoice.APPROVE_READ, AccessReviewChoice.DENY)
                if can_downgrade_read or choice is not AccessReviewChoice.APPROVE_READ
            ]
        choices = [AccessReviewChoice.APPROVE_TASK] if request.work_id else []
        choices.append(AccessReviewChoice.APPROVE)
        if can_downgrade_read:
            choices.append(AccessReviewChoice.APPROVE_READ)
        return [*choices, AccessReviewChoice.DENY]

    @staticmethod
    def _web_labels(request: AccessRequestV1) -> dict[str, str]:
        if request.change is None:
            return WEB_REVIEW_CHOICE_LABELS
        return WEB_PROPOSAL_CHOICE_LABELS if request.change.kind == ACCESS_PROPOSAL_CHANGE else WEB_CHANGE_CHOICE_LABELS

    def choice_words(self, requests: AccessRequests, request: AccessRequestV1, viewer_id: str) -> ChoiceWords:
        """The names the effects of this request's choices are said with (``access_choice_effects``)."""

        mine = bool(request.person_id) and request.person_id == viewer_id
        name = self._memberships.display_name(request.person_id) if request.person_id else "this person"
        return ChoiceWords(
            lead=self._settings.lead_agent_type,
            tool=requests.target_name(request.target),
            whose="you" if mine else (name or "this person"),
            person_lacks_you=mine if request.person_lacks_access else None,
        )

    def keep_help(self, request: AccessRequestV1, viewer_id: str) -> str:
        """What the Keep for later tasks box does for this request ("access follows the work")."""

        whose = "you" if request.person_id and request.person_id == viewer_id else (
            self._memberships.display_name(request.person_id) if request.person_id else "this person"
        )
        lead = self._settings.lead_agent_type
        if request.requester_agent_type == lead:
            return f"Off: only for this task. On: {lead} keeps it whenever it works for {whose}, until it is removed."
        if request.schedule_id:
            return "Off: only for this run. On: this scheduled job keeps it for its later runs, until it is removed."
        return (
            f"Off: only for this task. On: {lead} keeps it for {whose} and gives it to {request.requester_agent_type} "
            "and its other workers in later tasks, until it is removed."
        )

    def review_view(
        self, requests: AccessRequests, request: AccessRequestV1, *, can_decide: bool, viewer_id: str = ""
    ) -> dict[str, Any]:
        choices = self.review_choices(request, web=True)
        labels = self._web_labels(request)
        viewer = self.person(viewer_id) if viewer_id else None
        rows = self.review_rows(requests, request, viewer=viewer)
        follow_ups = self._follow_ups.snapshot(
            request.request_id,
            viewer_id=viewer_id,
            now=requests.service.clock(),
        )
        return {
            "request_id": request.request_id,
            "kind": request.kind.value,
            "change_kind": request.change.kind if request.change is not None else None,
            "effect": self.effect_lines(requests, request, viewer=viewer),
            "rows": rows,
            # What each choice does, per state of the card's boxes (access_choice_effects).
            "choice_effects": choice_effects(request, self.choice_words(requests, request, viewer_id)),
            "choice_effects_default": default_variant(request),
            "keep_help": self.keep_help(request, viewer_id) if request.kind is AccessRequestKind.ACCESS else "",
            "kept_item_ids": list(request.kept_item_ids),
            "title": self.title(requests, request),
            "summary": self.headline(requests, request),
            "agent_type": request.requester_agent_type,
            "requested_by": self._memberships.display_name(request.requested_by_person_id)
            if request.requested_by_person_id
            else None,
            "for_whose_work": self._work_words(request, viewer_id),
            "working_for_you": bool(request.person_id) and request.person_id == viewer_id,
            "working_for_name": self._memberships.display_name(request.person_id) if request.person_id else "",
            "recipient": requests.subject_name(request.subject),
            "target": request.target.id,
            "target_name": requests.target_name(request.target),
            "level": request.level.value,
            "level_words": LEVEL_WORDS[request.level],
            "lifetime": request.lifetime.value,
            "lifetime_words": _request_lifetime_words(request),
            "expires_at_utc": request.expires_at_utc.isoformat() if request.expires_at_utc else None,
            "reason": request.reason,
            "working_for": request.person_id,
            "person_lacks_access": request.person_lacks_access,
            "task_id": request.task_id,
            "status": request.status.value,
            "withdrawal_reason": CUSTODY_MOVE_WITHDRAWAL_CODE if is_custody_move_withdrawal(request) else None,
            "created_at_utc": request.created_at_utc.isoformat(),
            # The stored decision, so a chat card shows it after a reload or a
            # decision made on another device.
            "decision": request.decision.value if request.decision is not None else None,
            "decided_by_name": self._decided_by_name(request),
            "decided_at_utc": request.decided_at_utc.isoformat() if request.decided_at_utc else None,
            # Why an approved request was refused when applied (status "refused").
            "apply_error": request.apply_error or None,
            "can_decide": can_decide,
            "choices": [{"choice": c.value, "label": labels[c.value]} for c in choices] if can_decide else [],
            "follow_up_links": follow_ups.links,
            "follow_up_outcomes": follow_ups.outcomes,
            "follow_up_settling": follow_ups.settling,
            "follow_up_settling_until_utc": follow_ups.settling_until_utc,
        }

    @staticmethod
    def notice_view(notice: AccessNoticeV1, read: bool) -> dict[str, Any]:
        return {
            "notice_id": notice.notice_id,
            "kind": notice.kind.value,
            "title": notice.title,
            "summary": notice.summary,
            "grant_id": notice.grant_id,
            "created_at_utc": notice.created_at_utc.isoformat(),
            "read": read,
        }

    def _waiting_change_review_views(self, person_id: str) -> list[dict[str, Any]]:
        cr_store = self.change_cases()
        if cr_store is None:
            return []
        cases = cr_store.list_open_reviews_for_person(self._settings.team_id, person_id)
        views: list[dict[str, Any]] = []
        with self._change_resolution_lock:
            claimed_map = dict(self._claimed_change_resolutions)
        for case in cases:
            if case.review_request_id and case.review_request_id in claimed_map:
                continue
            views.append(self.change_review_view(case, viewer_id=person_id))
        return views

    def change_review_view(self, case: ChangeCaseRecord, *, viewer_id: str = "") -> dict[str, Any]:
        """Build the Inbox / Web Chat card payload for a Protocol 1 change review."""

        with self._change_resolution_lock:
            claimed = self._claimed_change_resolutions.get(case.review_request_id) if case.review_request_id else None
            queued = bool(case.review_request_id and case.review_request_id in self._queued_change_resolutions)
        if case.state is CaseState.ASKED and claimed:
            status = "sending" if queued else _CHANGE_CHOICE_TO_STATUS.get(claimed, "withdrawn")
            decision: str | None = "withdrawn" if claimed == "withdrawn_by_message" else claimed
            can_decide = False
        else:
            status = "waiting" if case.state is CaseState.ASKED else case.state.value
            decision = case.decision or None
            can_decide = case.state is CaseState.ASKED and bool(viewer_id) and case.person_id == viewer_id

        withdrawal_reason: str | None = None
        if status == "withdrawn":
            if claimed == "withdrawn_by_message" or case.decided_by == "person_message":
                withdrawal_reason = "person_message"
            elif case.decided_by:
                withdrawal_reason = case.decided_by
            else:
                withdrawal_reason = "task_ended"

        is_objective_case = case.record_kind is ChangeRecordKind.OBJECTIVE
        item_label = (
            case.record_label
            or ("this objective" if is_objective_case else (case.record_key or "this item"))
        )
        question = (case.question or f"{item_label} changed since this request started.").strip()
        brief = case.brief_dict()
        raw_changes_val = brief.get("changes")
        raw_now = brief.get("now") if isinstance(brief.get("now"), Mapping) else {}
        raw_planned = brief.get("you_planned") if isinstance(brief.get("you_planned"), Mapping) else {}

        def _lookup_sample(field_key: str, primary: Mapping[str, Any], secondary: Mapping[str, Any]) -> str:
            for source in (primary, secondary):
                val = str(source.get(field_key) or "").strip()
                if val:
                    return val
                parsed = split_measurement_point_field_key(field_key)
                if parsed is not None:
                    val = str(source.get(parsed[0]) or "").strip()
                    if val:
                        return val
                if field_key.startswith(MEASUREMENT_FIELD_PREFIX):
                    for other_key, other_val in source.items():
                        other_parsed = split_measurement_point_field_key(str(other_key))
                        if other_parsed is not None and other_parsed[0] == field_key:
                            text = str(other_val or "").strip()
                            if text:
                                return text
            return ""

        def _lookup_measurement_display_by_norm_name(norm_name: str) -> str:
            if not norm_name:
                return ""
            for source in (raw_now, raw_planned):
                for other_key, other_val in source.items():
                    if not str(other_key).startswith(MEASUREMENT_FIELD_PREFIX):
                        continue
                    sample = str(other_val or "").strip()
                    if not sample:
                        continue
                    head = sample.split(" | ", 1)[0].strip()
                    base = head.rsplit(" (", 1)[0].strip() if head.endswith(")") and " (" in head else head
                    if (
                        " ".join(head.lower().split()) == norm_name
                        or " ".join(base.lower().split()) == norm_name
                    ):
                        return head
            return ""

        def _brief_field_label(field_key: str, *, value_override: str | None = None) -> str:
            text_key = str(field_key or "").strip()
            if text_key.startswith(MEASUREMENT_NAME_FIELD_PREFIX):
                norm_name = text_key[len(MEASUREMENT_NAME_FIELD_PREFIX) :].strip()
                display = _lookup_measurement_display_by_norm_name(norm_name) or norm_name
                if display:
                    if len(display) > 60:
                        display = display[:59].rstrip() + "…"
                    return f"measurement ({display})"
                return "measurement"
            for prefix, kind_word in (
                (MEASUREMENT_FIELD_PREFIX, "measurement"),
                (PROPOSAL_FIELD_PREFIX, "proposal"),
                (PLAN_STEP_FIELD_PREFIX, "plan step"),
            ):
                if text_key.startswith(prefix):
                    sample = (
                        str(value_override).strip()
                        if value_override is not None and str(value_override).strip()
                        else _lookup_sample(text_key, raw_now, raw_planned)
                    )
                    head = sample.split(" | ", 1)[0].strip() if sample else ""
                    parsed = (
                        split_measurement_point_field_key(text_key)
                        if prefix == MEASUREMENT_FIELD_PREFIX
                        else None
                    )
                    point_date = parsed[1] if parsed is not None else ""
                    if head:
                        if len(head) > 60:
                            head = head[:59].rstrip() + "…"
                        if point_date and value_override is None:
                            return f"{kind_word} ({head}, {point_date})"
                        return f"{kind_word} ({head})"
                    if point_date:
                        return f"{kind_word} ({point_date})"
                    return kind_word
            return text_key

        def _readable_field_labels(raw_fields: Any) -> list[str]:
            keys = [str(f).strip() for f in raw_fields if str(f).strip()]
            pairs = [(fk, _brief_field_label(fk)) for fk in keys]
            has_named_measurement = any(
                fk.startswith((MEASUREMENT_FIELD_PREFIX, MEASUREMENT_NAME_FIELD_PREFIX))
                and lbl.startswith("measurement (")
                for fk, lbl in pairs
            )
            seen_lower: set[str] = set()
            result: list[str] = []
            for fk, lbl in pairs:
                if (
                    has_named_measurement
                    and fk.startswith(MEASUREMENT_FIELD_PREFIX)
                    and lbl == "measurement"
                ):
                    continue
                dedup = lbl.lower()
                if dedup in seen_lower:
                    continue
                seen_lower.add(dedup)
                result.append(lbl)
            return result

        raw_changes: list[Any] = raw_changes_val if isinstance(raw_changes_val, list) else []
        change_lines: list[str] = []
        for entry in raw_changes[:5]:
            if isinstance(entry, Mapping):
                summary = str(entry.get("summary") or entry.get("description") or "").strip()
                who = str(entry.get("by") or entry.get("actor") or "").strip()
                when = str(entry.get("at") or "").strip()
                raw_fields = entry.get("fields")
                field_names = (
                    _readable_field_labels(raw_fields)
                    if isinstance(raw_fields, list)
                    else []
                )
                if summary:
                    change_lines.append(f"{summary} ({who})" if who else summary)
                elif who or field_names or when:
                    fields_part = ", ".join(field_names) if field_names else "record"
                    parts = [who or "another writer", f"changed {fields_part}"]
                    if when:
                        parts.append(f"at {when}")
                    change_lines.append(" ".join(parts))
        earlier = brief.get("earlier_changes_not_listed")
        if isinstance(earlier, int) and earlier > 0:
            change_lines.append(f"+{earlier} earlier {'change' if earlier == 1 else 'changes'} not listed")
        summary_text = "; ".join(change_lines)

        def _normalize_brief_text(key_str: str, raw_val: Any, *, empty_structured: str = "") -> str:
            value_str = str(raw_val)
            is_structured = key_str.startswith(
                (
                    MEASUREMENT_FIELD_PREFIX,
                    MEASUREMENT_NAME_FIELD_PREFIX,
                    PROPOSAL_FIELD_PREFIX,
                    PLAN_STEP_FIELD_PREFIX,
                )
            )
            if is_structured and " | " in value_str:
                head_part, rest_part = value_str.split(" | ", 1)
                if len(head_part.strip()) <= 60:
                    value_str = rest_part
            text = " ".join(value_str.split())
            if is_structured and not text and empty_structured:
                text = empty_structured
            return text

        def _excerpt_diff(text: str, other_text: str | None, *, max_chars: int) -> str:
            if len(text) <= max_chars:
                return text
            if other_text is not None and other_text != text:
                limit = min(len(text), len(other_text))
                first_diff = 0
                while first_diff < limit and text[first_diff] == other_text[first_diff]:
                    first_diff += 1
                if first_diff >= max_chars - 30:
                    start = max(0, first_diff - 24)
                    if start > 0:
                        space = text.find(" ", start, min(len(text), first_diff))
                        if space != -1 and first_diff - (space + 1) >= 10:
                            start = space + 1
                        avail = max_chars - 1
                        window = text[start:]
                        if len(window) > avail:
                            window = window[: avail - 1].rstrip() + "…"
                        return "…" + window
            return text[: max_chars - 1].rstrip() + "…"

        def _format_brief_values(
            raw: Any,
            *,
            compare_raw: Any = None,
            max_fields: int = 6,
            max_chars: int = 180,
            empty_structured: str = "",
            compare_empty_structured: str = "",
        ) -> str:
            if not isinstance(raw, Mapping) or not raw:
                return ""
            compare_map = compare_raw if isinstance(compare_raw, Mapping) else {}
            items: list[str] = []
            for key, value in list(raw.items())[:max_fields]:
                key_str = str(key)
                value_str = str(value)
                label = _brief_field_label(key_str, value_override=value_str if value_str.strip() else None)
                text = _normalize_brief_text(key_str, value_str, empty_structured=empty_structured)
                other_text: str | None = None
                if key_str in compare_map:
                    other_text = _normalize_brief_text(
                        key_str, compare_map[key_str], empty_structured=compare_empty_structured
                    )
                text = _excerpt_diff(text, other_text, max_chars=max_chars)
                items.append(f"{label}: {text}")
            if len(raw) > max_fields:
                items.append(f"+{len(raw) - max_fields} more")
            return "; ".join(items)

        now_text = _format_brief_values(
            brief.get("now"),
            compare_raw=brief.get("you_planned"),
            empty_structured="(none)",
            compare_empty_structured="(removed)",
        )
        planned_text = _format_brief_values(
            brief.get("you_planned"),
            compare_raw=brief.get("now"),
            empty_structured="(removed)",
            compare_empty_structured="(none)",
        )
        effects: list[str] = []
        if summary_text:
            effects.append(f"What changed: {summary_text}")
        if now_text:
            effects.append(f"Current values: {now_text}")
        if planned_text:
            effects.append(f"Planned change: {planned_text}")
        if now_text and planned_text and now_text == planned_text:
            effects.append(
                "Note: Current values and Planned change differ beyond the shown excerpt; read the full record."
            )
        if is_objective_case:
            if case.record_label:
                effects.append(f"Item: {item_label}")
        elif case.record_key and case.record_key != item_label:
            effects.append(f"Item: {item_label} ({case.record_key})")
        elif case.record_key:
            effects.append(f"Item: {case.record_key}")
        if case.planned_fields:
            readable_fields = _readable_field_labels(case.planned_fields)
            effects.append(f"Fields affected: {', '.join(readable_fields)}")
        if case.version_shown:
            effects.append(f"Current version: {case.version_shown}")

        mine = bool(case.person_id) and case.person_id == viewer_id
        person_name = self._memberships.display_name(case.person_id) if case.person_id else ""
        decided_by_name: str | None = None
        if case.decided_by and case.decided_by not in {"person_message", "task_ended", "expired", "system", "lead"}:
            decided_by_name = self._memberships.display_name(case.decided_by) or None

        agent_type = case.requester_agent_type or self._settings.lead_agent_type
        return {
            "request_id": case.review_request_id,
            "case_id": case.case_id,
            "kind": "change_review",
            "change_kind": case.record_kind.value,
            "effect": effects,
            "rows": [],
            "choice_effects": {},
            "choice_effects_default": "",
            "keep_help": "",
            "kept_item_ids": [],
            "title": f"Review change to {item_label}",
            "summary": question,
            "agent_type": agent_type,
            "requested_by": None,
            "for_whose_work": "your request" if mine else f"{person_name or 'this person'}'s request",
            "working_for_you": mine,
            "working_for_name": person_name,
            "recipient": agent_type,
            "target": case.record_key,
            "target_name": item_label,
            "level": "change_review",
            "level_words": "",
            "lifetime": "",
            "lifetime_words": "",
            "expires_at_utc": case.expires_at_utc or None,
            "reason": summary_text or question,
            "working_for": case.person_id,
            "person_lacks_access": False,
            "task_id": case.task_id,
            "status": status,
            "withdrawal_reason": withdrawal_reason,
            "created_at_utc": case.opened_at_utc,
            "decision": decision,
            "decided_by_name": decided_by_name,
            "decided_at_utc": case.decided_at_utc or None,
            "apply_error": None,
            "can_decide": can_decide,
            "choices": [
                {"choice": c, "label": CHANGE_REVIEW_CHOICE_LABELS[c]} for c in CHANGE_REVIEW_CHOICES
            ]
            if can_decide
            else [],
            "follow_up_links": [],
            "follow_up_outcomes": [],
            "follow_up_settling": False,
            "follow_up_settling_until_utc": None,
        }

    async def _send_change_review_resolution(
        self,
        case: ChangeCaseRecord,
        *,
        person_id: str,
        choice: str,
        note: str = "",
    ) -> str:
        """Send or durably queue ``access.resolved``; returns ``'published'``, ``'queued'``, or ``'failed'`` (C27)."""

        if self._protocol1_work is None:
            self._logger.warning(
                "Change review decision cannot be sent while protocol 1 work bridge is unavailable. "
                "event=change_review_resolution_unavailable request_id=%s case_id=%s",
                case.review_request_id,
                case.case_id,
            )
            return "failed"
        now = datetime.now(timezone.utc)
        decision_id = deterministic_access_decision_id(
            case.review_request_id,
            decided_at_utc=now,
            choice=choice,
            decided_by_id=person_id,
        )
        dispatch = GatewayAccessResolvedDispatch(
            request_id=case.review_request_id,
            decision_id=decision_id,
            choice=choice,
            person_ref_resolver=functools.partial(self._resolve_decider_person_ref, case.team_id, person_id),
            task_id=case.task_id or None,
            note=note or None,
            # Protocol 1 forbids access-only fields for change reviews.
            kept_item_ids=(),
            keep_hours=None,
            keep=None,
            hand_on=None,
        )
        try:
            result = await self._protocol1_work.send_access_resolved(dispatch)
        except Exception as exc:  # noqa: BLE001 - caller releases claim and surfaces refusal
            self._logger.warning(
                "Sending change review access.resolved failed. "
                "event=change_review_resolution_failed request_id=%s case_id=%s choice=%s error_type=%s error=%s",
                case.review_request_id,
                case.case_id,
                choice,
                type(exc).__name__,
                exc,
            )
            return "failed"
        if bool(getattr(result, "published", False)):
            return "published"
        entry = getattr(result, "entry", None)
        expired = bool(getattr(result, "expired", False)) or str(getattr(result, "status", "") or "") == "expired"
        if entry is not None and not expired:
            self._logger.warning(
                "Change review decision queued in durable outbox; drainer will deliver it when connected. "
                "event=change_review_resolution_deferred request_id=%s case_id=%s choice=%s status=%s reason=%s",
                case.review_request_id,
                case.case_id,
                choice,
                getattr(result, "status", None),
                getattr(result, "reason", None),
            )
            return "queued"
        return "failed"

    async def _decide_change_review(
        self,
        person_id: str,
        case: ChangeCaseRecord,
        choice: str,
        note: str,
    ) -> dict[str, Any]:
        person = self.person(person_id)
        if person is None:
            raise HandDownRefused("You are not an active member of this team.")
        if case.person_id != person_id:
            raise HandDownRefused("Only the person this request works for can decide how to handle this change.")
        clean_choice = str(choice or "").strip()
        if clean_choice not in CHANGE_REVIEW_CHOICES:
            raise HandDownRefused("Choose keep_current, use_change, or stop_request.")
        if case.state is not CaseState.ASKED:
            raise HandDownRefused("This change review is already closed.")
        req_id = case.review_request_id
        with self._change_resolution_lock:
            if req_id in self._claimed_change_resolutions:
                raise HandDownRefused("A decision for this change review has already been sent.")
            self._claimed_change_resolutions[req_id] = clean_choice
        outcome = await self._send_change_review_resolution(
            case,
            person_id=person_id,
            choice=clean_choice,
            note=str(note or "").strip()[:2000],
        )
        if outcome == "failed":
            with self._change_resolution_lock:
                if self._claimed_change_resolutions.get(req_id) == clean_choice:
                    self._claimed_change_resolutions.pop(req_id, None)
                self._queued_change_resolutions.discard(req_id)
            raise HandDownRefused("Could not send your decision to the team service; please try again.")
        with self._change_resolution_lock:
            if outcome == "queued":
                self._queued_change_resolutions.add(req_id)
            else:
                self._queued_change_resolutions.discard(req_id)
        return self.change_review_view(case, viewer_id=person_id)

    async def withdraw_open_change_reviews_for_conversation(
        self,
        conversation_id: str,
        *,
        person_id: str,
    ) -> int:
        """Withdraw open change reviews in this thread before forwarding a person's message (R2, C06)."""

        if not conversation_id or not person_id:
            return 0
        cr_store = self.change_cases()
        if cr_store is None:
            return 0
        open_cases = await asyncio.to_thread(
            cr_store.list_open_reviews_for_conversation,
            self._settings.team_id,
            conversation_id,
            person_id,
        )
        sent = 0
        for case in open_cases:
            req_id = case.review_request_id
            if not req_id:
                continue
            with self._change_resolution_lock:
                if req_id in self._claimed_change_resolutions:
                    continue
                self._claimed_change_resolutions[req_id] = "withdrawn_by_message"
            outcome = await self._send_change_review_resolution(
                case,
                person_id=person_id,
                choice="withdrawn_by_message",
            )
            if outcome in {"published", "queued"}:
                if outcome == "queued":
                    with self._change_resolution_lock:
                        self._queued_change_resolutions.add(req_id)
                sent += 1
            else:
                with self._change_resolution_lock:
                    if self._claimed_change_resolutions.get(req_id) == "withdrawn_by_message":
                        self._claimed_change_resolutions.pop(req_id, None)
                    self._queued_change_resolutions.discard(req_id)
        return sent

    def _change_review_announcement_session(self, case: ChangeCaseRecord) -> Any | None:
        """Return the active chat session owned by ``case.person_id`` where this change review should appear.

        R3 scheduled runs route strictly to the schedule's delivery chat (via ``delivery_ref``
        or explicit ``conversation_id``) and NEVER fall back to the instance proactive session,
        so schedules without a delivery chat stay Inbox-only.
        """

        candidates: list[Any] = []
        if case.conversation_id:
            candidates.append(self._sessions.get_session_by_conversation_id(case.conversation_id))
        if case.delivery_ref and self._session_by_delivery_ref is not None:
            try:
                candidates.append(self._session_by_delivery_ref(case.delivery_ref))
            except Exception:  # noqa: BLE001 - fall through cleanly to Inbox-only if lookup fails
                self._logger.warning(
                    "Could not resolve delivery_ref for change review announcement. "
                    "event=change_review_delivery_ref_lookup_failed request_id=%s case_id=%s",
                    case.review_request_id,
                    case.case_id,
                    exc_info=True,
                )
        if not case.schedule_id:
            candidates.append(self._proactive_session())
        for session in candidates:
            owner = str(getattr(session, "owner_canonical_user_id", "") or "") if session is not None else ""
            if not owner or getattr(session, "status", "") != "active":
                continue
            if owner == case.person_id:
                return session
        return None

    async def announce_change_review(self, case: ChangeCaseRecord) -> bool:
        """Announce a change review once in the requesting person's chat (or leave Inbox-only)."""

        session = await asyncio.to_thread(self._change_review_announcement_session, case)
        if session is None:
            self._logger.info(
                "No chat for this person to announce the change review; it waits in their Inbox. "
                "event=change_review_inbox_only request_id=%s case_id=%s",
                case.review_request_id,
                case.case_id,
            )
            return False
        url = self.review_url(case.review_request_id)
        item = case.record_label or case.record_key or "an item"
        question = (case.question or f"{item} changed since this request started.").strip()
        footer = (
            f"Choose how to proceed below, or review it in the Inbox: {url}"
            if case.schedule_id
            else f"Choose how to proceed below, or reply in this thread. Review it in the Inbox: {url}"
        )
        text = (
            f"Question about a change to {item}:\n"
            f"{question}\n"
            f"{footer}"
        )
        await self._emit(
            GatewayDeliveryEvent(
                text=text,
                session_key=session.session_key,
                channel_name=session.channel_name,
                user_id=session.user_id,
                chat_id=session.chat_id,
                thread_id=session.thread_id,
                conversation_id=session.conversation_id,
                scheduled_job_id=case.schedule_id or None,
                correlation_id=None,
                original_message_id=None,
                message_type=ACCESS_REVIEW_MESSAGE_TYPE,
                review_url=url,
                access_request_id=case.review_request_id,
                review_choices=CHANGE_REVIEW_CHOICES,
            )
        )
        return True

    # -- reading and deciding (called from web handlers) -------------------------

    def _waiting_reviews(self, requests: AccessRequests, person: PersonPrincipal) -> list[tuple[AccessRequestV1, bool]]:
        """Waiting requests the person may see, each with whether they may decide it."""

        visible = []
        for request in requests.service.store.list_requests(self._settings.team_id, status=AccessRequestStatus.WAITING):
            can_decide = self._can_decide(requests, person, request)
            if can_decide or person.person_id in {request.person_id, request.requested_by_person_id}:
                visible.append((request, can_decide))
        return visible

    def _open_unclaimed_change_cases(self, person_id: str) -> list[ChangeCaseRecord]:
        cr_store = self.change_cases()
        if cr_store is None:
            return []
        cases = cr_store.list_open_reviews_for_person(self._settings.team_id, person_id)
        if not cases:
            return []
        with self._change_resolution_lock:
            claimed = set(self._claimed_change_resolutions)
        return [
            case
            for case in cases
            if case.person_id == person_id and (not case.review_request_id or case.review_request_id not in claimed)
        ]

    def list_waiting_approvals_for_person(
        self,
        person_id: str,
        *,
        conversation_ids: AbstractSet[str] | None = None,
        announced_request_ids: Callable[[Sequence[str]], AbstractSet[str]] | None = None,
    ) -> tuple[WaitingApproval, ...]:
        """Waiting approvals this person may decide, narrowed to matching threads before calling Cedar (C01).

        Checks both ``AccessRequestV1`` (when authorization is enabled; filtered by
        ``AccessRequests.may_decide``) and unclaimed ``ChangeCaseRecord`` reviews for
        ``person_id``. Short-circuits with zero membership or Cedar calls when no waiting
        request exists or none matches the caller's listed threads.
        """

        if not person_id:
            return ()
        waiting_access: list[AccessRequestV1] = []
        if self._settings.authorization_enabled:
            waiting_access = self._source.store().list_requests(
                self._settings.team_id, status=AccessRequestStatus.WAITING
            )
        waiting_cases = self._open_unclaimed_change_cases(person_id)
        if not waiting_access and not waiting_cases:
            return ()

        if conversation_ids is not None or announced_request_ids is not None:
            convs = conversation_ids or frozenset()
            candidate_ids = [req.request_id for req in waiting_access]
            candidate_ids.extend(case.review_request_id for case in waiting_cases if case.review_request_id)
            announced = (
                announced_request_ids(candidate_ids)
                if announced_request_ids is not None and candidate_ids
                else frozenset()
            )
            waiting_access = [
                req
                for req in waiting_access
                if (req.conversation_id and req.conversation_id in convs) or req.request_id in announced
            ]
            waiting_cases = [
                case
                for case in waiting_cases
                if (case.conversation_id and case.conversation_id in convs)
                or (case.review_request_id and case.review_request_id in announced)
            ]
            if not waiting_access and not waiting_cases:
                return ()

        person = self.person(person_id)
        if person is None:
            return ()

        lead_type = self._settings.lead_agent_type
        approvals: list[WaitingApproval] = []
        if waiting_access:
            requests_obj = self.requests()
            for req in waiting_access:
                if not self._can_decide(requests_obj, person, req):
                    continue
                agent_type = req.requester_agent_type or None
                approvals.append(
                    WaitingApproval(
                        request_id=req.request_id,
                        conversation_id=req.conversation_id or None,
                        requester_agent_type=agent_type,
                        requester_is_lead=bool(agent_type and agent_type == lead_type),
                        created_at_utc=req.created_at_utc.isoformat(),
                    )
                )
        for case in waiting_cases:
            agent_type = case.requester_agent_type or None
            approvals.append(
                WaitingApproval(
                    request_id=case.review_request_id,
                    conversation_id=case.conversation_id or None,
                    requester_agent_type=agent_type,
                    requester_is_lead=bool(agent_type and agent_type == lead_type),
                    created_at_utc=case.opened_at_utc or "",
                )
            )
        approvals.sort(key=lambda item: (item.created_at_utc, item.request_id), reverse=True)
        return tuple(approvals)

    def _inbox(self, person_id: str, notices: NoticeQuery) -> dict[str, Any]:
        person = self.person(person_id)
        if person is None:
            return {"reviews": [], "notices": [], "notices_total": 0, "notices_all_total": 0, "unread_notices": 0}
        reviews: list[dict[str, Any]] = []
        if self._settings.authorization_enabled:
            requests = self.requests()
            reviews.extend(
                self.review_view(requests, request, can_decide=can_decide, viewer_id=person_id)
                for request, can_decide in self._waiting_reviews(requests, person)
            )
            store = requests.service.store
        else:
            store = self.access_store()
        reviews.extend(self._waiting_change_review_views(person_id))
        page = store.notice_page(
            self._settings.team_id,
            person_id=person_id,
            roles=_notice_roles(person),
            unread_only=notices.unread_only,
            offset=notices.offset,
            limit=notices.limit,
            muted_kinds=self._muted_notice_kinds(),
        )
        return {
            "reviews": reviews,
            "notices": [self.notice_view(notice, read) for notice, read in page.notices],
            "notices_offset": notices.offset,
            "notices_total": page.total,
            "notices_all_total": page.all_total,
            "unread_notices": page.unread,
        }

    async def inbox(self, person_id: str, notices: NoticeQuery = NoticeQuery()) -> dict[str, Any]:
        return await asyncio.to_thread(self._inbox, person_id, notices)

    def _counts(self, person_id: str) -> dict[str, int]:
        person = self.person(person_id)
        if person is None:
            return {"decidable_requests": 0, "unread_notices": 0}
        if self._settings.authorization_enabled:
            requests = self.requests()
            store = requests.service.store
            decidable = sum(1 for _request, can_decide in self._waiting_reviews(requests, person) if can_decide)
        else:
            store = self.access_store()
            decidable = 0
        decidable += len(self._waiting_change_review_views(person_id))
        unread = store.notice_page(
            self._settings.team_id, person_id=person_id, roles=_notice_roles(person),
            unread_only=True, offset=0, limit=0, muted_kinds=self._muted_notice_kinds(),
        ).unread
        return {"decidable_requests": decidable, "unread_notices": unread}

    async def counts(self, person_id: str) -> dict[str, int]:
        """What the Settings cog's badge counts: requests the person can decide and their unread notices."""

        return await asyncio.to_thread(self._counts, person_id)

    def _review(self, person_id: str, request_id: str) -> dict[str, Any] | None:
        person = self.person(person_id)
        if person is None:
            return None
        # R2 change reviews: strictly visible and decidable ONLY by the person the request works for.
        cr_store = self.change_cases()
        if cr_store is not None:
            cr_case = cr_store.get_by_review_request_id(self._settings.team_id, request_id)
            if cr_case is not None:
                if cr_case.person_id != person_id:
                    return None
                return self.change_review_view(cr_case, viewer_id=person_id)
        if not self._settings.authorization_enabled:
            return None
        requests = self.requests()
        request = requests.service.store.get_request(request_id)
        if request is None or request.team_id != self._settings.team_id:
            return None
        # Who may see one request: the Inbox's rule (whoever may decide it, the
        # person the task works for, and a person who asked), plus whoever
        # decided it, so their chat card keeps showing the outcome.
        decided_by = request.decided_by.id if request.decided_by is not None else None
        linked = person_id in {request.person_id, request.requested_by_person_id, decided_by}
        waiting = request.status is AccessRequestStatus.WAITING
        # The access service (one Cedar evaluator, one decision at a time) is
        # asked only when its answer matters: whether this person may decide a
        # waiting request, or may see one they have no link to. A chat reload
        # reads every card again, and asking for each decided card queued them
        # all behind one another (250 cards took 15 seconds).
        may_decide = self._can_decide(requests, person, request) if waiting or not linked else False
        if not linked and not may_decide:
            return None
        return self.review_view(requests, request, can_decide=may_decide and waiting, viewer_id=person_id)

    async def review(self, person_id: str, request_id: str) -> dict[str, Any] | None:
        """One request as this person may see it, in any status (the chat card); None when hidden or missing."""

        return await asyncio.to_thread(self._review, person_id, request_id)

    def _decide(
        self,
        person_id: str,
        request_id: str,
        choice: str,
        note: str,
        keep: bool | None,
        kept_item_ids: tuple[str, ...],
        keep_hours: int | None = None,
        hand_on: bool | None = None,
    ) -> tuple[AccessRequests, AccessRequestV1]:
        person = self.person(person_id)
        if person is None:
            raise HandDownRefused("You are not an active member of this team.")
        if not self._settings.authorization_enabled:
            raise HandDownRefused("Access control is off on this instance.")
        try:
            decision = AccessReviewChoice(str(choice or "").strip())
        except ValueError as exc:
            raise HandDownRefused("Choose approve, approve_read, approve_task, approve_all or deny.") from exc
        requests = self.requests()
        return requests, requests.decide(
            request_id,
            person,
            decision,
            note=str(note or "").strip()[:2000],
            keep=keep,
            kept_item_ids=kept_item_ids,
            keep_hours=keep_hours,
            hand_on=hand_on,
        )

    def _hold_resolution(self, request_id: str) -> None:
        self._resolution_hold_counts[request_id] = self._resolution_hold_counts.get(request_id, 0) + 1
        self._held_resolutions.add(request_id)

    def _release_resolution_hold(self, request_id: str) -> None:
        remaining = self._resolution_hold_counts.get(request_id, 0) - 1
        if remaining > 0:
            self._resolution_hold_counts[request_id] = remaining
        else:
            self._resolution_hold_counts.pop(request_id, None)
            self._held_resolutions.discard(request_id)

    async def decide(
        self,
        person_id: str,
        request_id: str,
        choice: str,
        note: str = "",
        *,
        keep: bool | None = None,
        kept_item_ids: tuple[str, ...] = (),
        keep_hours: int | None = None,
        hand_on: bool | None = None,
    ) -> dict[str, Any]:
        """Decide a waiting request as the person, then wake the waiting agent.

        ``keep`` is the web card's "Keep for later tasks" box for an access
        request, ``keep_hours`` how long kept access lasts (None: until
        removed), ``hand_on`` the "may hand it on" box on the team lead's own
        requests (None when there is no box, as in chat: yes), and
        ``kept_item_ids`` the rows ticked on a proposal.
        """

        cr_store = self.change_cases()
        if cr_store is not None:
            cr_case = await asyncio.to_thread(cr_store.get_by_review_request_id, self._settings.team_id, request_id)
            if cr_case is not None:
                return await self._decide_change_review(person_id, cr_case, choice, note)

        self._hold_resolution(request_id)
        try:
            requests, finished = await asyncio.to_thread(
                self._decide, person_id, request_id, choice, note, keep, tuple(kept_item_ids), keep_hours, hand_on
            )
            pending_links, forms = await self._open_account_links(person_id, finished)
            if pending_links:
                self._follow_ups.register(
                    finished.request_id,
                    approver_person_id=person_id,
                    links=pending_links,
                    now=requests.service.clock(),
                )
            if forms and self.tool_setups is not None:
                hold_resolution = finished.requester_agent_id is not None
                self._watch_proposal_links(
                    finished,
                    forms,
                    hold_resolution=hold_resolution,
                )
                if not hold_resolution:
                    await self.send_resolution(finished)
            else:
                await self.send_resolution(finished)
            return self.review_view(requests, finished, can_decide=False, viewer_id=person_id)
        finally:
            self._release_resolution_hold(request_id)

    def _watch_proposal_links(
        self,
        request: AccessRequestV1,
        forms: list[tuple[AccountLinkForm, str, str, AccountLinkPurpose]],
        *,
        hold_resolution: bool,
    ) -> None:
        """Watch an approved proposal's account link forms, dismissing each link as it ends.

        When ``hold_resolution`` is true (a task waits inside
        ``propose_access_change``), the decision notice is also held until
        every form ends so TeamLead resumes with the links already made.
        """

        if hold_resolution:
            self._hold_resolution(request.request_id)

        def on_form_ended(form: AccountLinkForm, tool_id: str, owner: str, ending: PageEnding) -> None:
            message = (ending.closing or ending.message).strip()
            self._follow_ups.record_ended(
                request.request_id,
                key=form_key(form, tool_id, owner),
                message=message,
                now=self.requests().service.clock(),
            )

        async def release() -> None:
            if not hold_resolution:
                return
            self._release_resolution_hold(request.request_id)
            current = await asyncio.to_thread(self.requests().service.store.get_request, request.request_id)
            await self.send_resolution(current or request)

        try:
            self.tool_setups.after_proposal_links(
                request_id=request.request_id,
                forms=forms,
                then=release,
                on_form_ended=on_form_ended,
            )
        except BaseException:
            if hold_resolution:
                self._release_resolution_hold(request.request_id)
            raise

    async def _open_account_links(
        self, person_id: str, request: AccessRequestV1
    ) -> tuple[list[PendingFollowUpLink], list[tuple[AccountLinkForm, str, str, AccountLinkPurpose]]]:
        """Credential forms an approved proposal asked for, opened for the approver.

        Returns the tracked follow-up entries for the card and the opened forms,
        which the gateway watches (``_watch_proposal_links``). The links are
        also left as a notice, so a decision made in chat can be finished from
        the Inbox. A form that cannot open is reported, never hidden: the tool
        is refused with account_link_missing until someone links it (``/link``
        opens the form again).
        """

        pending = self.proposals.account_links.pop(request.request_id, [])
        if not pending:
            return [], []
        person = self.person(person_id)
        pending_links: list[PendingFollowUpLink] = []
        forms: list[tuple[AccountLinkForm, str, str, AccountLinkPurpose]] = []
        lines: list[str] = []
        for item in pending:
            tool = self.requests().service.catalog.tools.get(item.tool_id)
            name = tool.display_name if tool else item.tool_id
            purpose: AccountLinkPurpose = (
                ACCOUNT_LINK_PURPOSE_GATE
                if item.link_purpose is LinkPurpose.GATE
                else ACCOUNT_LINK_PURPOSE_ACCOUNT
            )
            try:
                if self.tool_setups is None or person is None:
                    raise RuntimeError("account link forms are not available in this gateway")
                form = await self.tool_setups.open_proposal_link(
                    request_id=f"{request.request_id}:{item.tool_id}:{purpose}",
                    person_id=person_id,
                    person_roles=tuple(person.roles),
                    tool_id=item.tool_id,
                    owner=item.owner,
                    reason=item.purpose,
                    purpose=purpose,
                )
            except Exception as exc:  # noqa: BLE001 - the proposal stands; the form can be opened with /link
                self._logger.warning(
                    "Could not open a credential form after a proposal. event=proposal_account_link_failed "
                    "request_id=%s tool_id=%s purpose=%s error=%s",
                    request.request_id,
                    item.tool_id,
                    purpose,
                    exc,
                )
                retry_command = account_link_restart_command(item.tool_id, item.owner, purpose=purpose)
                lines.append(f"{name}: the form could not open ({exc}); use {retry_command}.")
                continue
            # Web Chat shows the form as a broker card (frame_url, its sandboxed card view);
            # url stays the full page for "Open in its own tab" and the other pages.
            label = (
                f"Choose the team gate credential for {name}"
                if purpose == ACCOUNT_LINK_PURPOSE_GATE
                else f"Choose the credential for {name}"
            )
            pending_links.append(
                PendingFollowUpLink(
                    key=form_key(form, item.tool_id, item.owner),
                    tool_id=item.tool_id,
                    tool_name=name,
                    label=label,
                    url=form.form_url,
                    frame_url=card_view_url(form.form_url),
                    expires_at_utc=parse_utc(form.expires_at_utc),
                )
            )
            forms.append((form, item.tool_id, item.owner, purpose))
            lines.append(f"{name}: {form.form_url}")
        await asyncio.to_thread(
            self.requests().inbox.send_notice,
            AccessNoticeV1(
                notice_id=new_id("access_notice"),
                team_id=self._settings.team_id,
                kind=AccessNoticeKind.ACCOUNT_LINK_NEEDED,
                recipient_person_id=person_id,
                title="Choose the credentials for the tools you approved",
                summary=" ".join(lines)[:4000],
                created_at_utc=self.requests().service.clock(),
            ),
        )
        return pending_links, forms

    async def decide_review(self, person_id: str, request_id: str, choice: str) -> str:
        """Decide from a chat button (``AccessReviewDecider``); the new status."""

        return str((await self.decide(person_id, request_id, choice))["status"])

    async def request_status(self, request_id: str) -> str | None:
        """The request's current status (or ``task_moved`` for a custody-move withdrawal), or None if absent."""

        def read() -> str | None:
            cr_store = self.change_cases()
            if cr_store is not None:
                cr_case = cr_store.get_by_review_request_id(self._settings.team_id, request_id)
                if cr_case is not None:
                    with self._change_resolution_lock:
                        claimed = self._claimed_change_resolutions.get(request_id)
                        queued = request_id in self._queued_change_resolutions
                    if cr_case.state is CaseState.ASKED and claimed:
                        return "sending" if queued else _CHANGE_CHOICE_TO_STATUS.get(claimed, "withdrawn")
                    return "waiting" if cr_case.state is CaseState.ASKED else cr_case.state.value
            if not self._settings.authorization_enabled:
                return None
            request = self.requests().service.store.get_request(request_id)
            if request is None or request.team_id != self._settings.team_id:
                return None
            if is_custody_move_withdrawal(request):
                return CUSTODY_MOVE_WITHDRAWAL_CODE
            return request.status.value

        return await asyncio.to_thread(read)

    async def request_apply_error(self, request_id: str) -> str | None:
        """Why an approved request was refused when applied, or None (no such request, or none recorded)."""

        def read() -> str | None:
            request = self.requests().service.store.get_request(request_id)
            if request is None or request.team_id != self._settings.team_id:
                return None
            return request.apply_error or None

        return await asyncio.to_thread(read)

    def _mark_notices_read(self, person_id: str, notice_ids: tuple[str, ...] | None) -> dict[str, int]:
        person = self.person(person_id)
        if person is None:
            return {"marked": 0, "unread_notices": 0}
        if self._settings.authorization_enabled:
            requests = self.requests()
            store = requests.service.store
            now = requests.service.clock()
        else:
            store = self.access_store()
            now = datetime.now(timezone.utc)
        roles = _notice_roles(person)
        muted_kinds = self._muted_notice_kinds()
        marked = store.mark_notices_read(
            self._settings.team_id, person_id=person_id, roles=roles, notice_ids=notice_ids,
            at=now, muted_kinds=muted_kinds,
        )
        unread = store.notice_page(
            self._settings.team_id, person_id=person_id, roles=roles, unread_only=True, offset=0, limit=0,
            muted_kinds=muted_kinds,
        ).unread
        return {"marked": marked, "unread_notices": unread}

    async def mark_notices_read(self, person_id: str, notice_ids: tuple[str, ...] | None) -> dict[str, int]:
        """Mark the person's notices read (these ids, or all when None); how many changed and how many stay unread."""

        return await asyncio.to_thread(self._mark_notices_read, person_id, notice_ids)

    def _revoke(self, person_id: str, grant_id: str) -> list[str]:
        person = self.person(person_id)
        if person is None:
            raise HandDownRefused("You are not an active member of this team.")
        if not self._settings.authorization_enabled:
            raise HandDownRefused("Access control is off on this instance.")
        return self.requests().service.revoke_by_person(person, grant_id)

    async def revoke_grant(self, person_id: str, grant_id: str) -> list[str]:
        """One-click revoke from a notice (the person's own authority decides)."""

        return await asyncio.to_thread(self._revoke, person_id, grant_id)

    # -- messages ---------------------------------------------------------------

    def _resolve_decider_person_ref(self, team_id: str, decider_id: str) -> str | None:
        """Resolve the deciding person's opaque ``person_ref`` for ``access_request`` authority signing.

        Prefers the live people-directory resolver (which keeps the access store's copy current
        and returns ``person_ref`` for active, disabled, and removed memberships) and falls back
        to ``AccessRepository.team_person`` so retries still succeed if the gateway membership row
        was deleted after the decision was made.
        """

        if self._person_ref_resolver is not None:
            ref = self._person_ref_resolver(decider_id)
            if ref:
                return ref
        stored = self.access_store().team_person(team_id, decider_id)
        return stored.person_ref if stored is not None and stored.person_ref else None

    async def _mark_resolution_sent_safe(self, request: AccessRequestV1, *, log_message: str) -> bool:
        try:
            await asyncio.to_thread(self.requests().service.store.mark_resolution_sent, request.request_id)
        except Exception as exc:  # noqa: BLE001 - decision is already saved; maintenance retries
            self._logger.error(
                "%s event=access_resolution_mark_sent_failed request_id=%s agent_id=%s error_type=%s error=%s",
                log_message,
                request.request_id,
                request.requester_agent_id or "-",
                type(exc).__name__,
                exc,
            )
            return False
        return True

    async def _dispatch_access_resolved_safe(
        self,
        request: AccessRequestV1,
        dispatch: GatewayAccessResolvedDispatch,
    ) -> bool:
        assert self._protocol1_work is not None
        try:
            result = await self._protocol1_work.send_access_resolved(dispatch)
        except PersonCopyNotCurrent:
            self._logger.warning(
                "Access decision saved while the people copy could not be refreshed; retried later. "
                "event=access_resolution_deferred request_id=%s agent_id=%s reason=person_copy_not_current",
                request.request_id,
                request.requester_agent_id,
            )
            return False
        except AccessDecisionPersonRefMissing:
            self._logger.warning(
                "Deciding person has no recorded person_ref; cannot sign access.resolved. "
                "event=access_resolution_person_ref_missing request_id=%s agent_id=%s",
                request.request_id,
                request.requester_agent_id,
            )
            return False
        except (GatewayMessageServerReconnecting, RuntimeError) as exc:
            self._logger.warning(
                "Access decision saved while the message host or server is unavailable; retried later. "
                "event=access_resolution_deferred request_id=%s agent_id=%s error=%s",
                request.request_id,
                request.requester_agent_id,
                exc,
            )
            return False
        except Exception as exc:  # noqa: BLE001 - decision is already saved; return committed view and retry
            self._logger.error(
                "Access decision saved but dispatching access.resolved failed; retried later. "
                "event=access_resolution_dispatch_failed request_id=%s agent_id=%s error_type=%s error=%s",
                request.request_id,
                request.requester_agent_id,
                type(exc).__name__,
                exc,
            )
            return False
        if not bool(getattr(result, "published", False)):
            self._logger.warning(
                "Access decision queued in durable outbox; retried when JetStream accepts it. "
                "event=access_resolution_deferred request_id=%s agent_id=%s status=%s reason=%s",
                request.request_id,
                request.requester_agent_id,
                getattr(result, "status", None),
                getattr(result, "reason", None),
            )
            return False
        return True

    async def send_resolution(
        self,
        request: AccessRequestV1,
    ) -> bool:
        """Send a signed protocol 1 ``access.resolved`` frame to ``work.team``; retried by maintenance."""

        if request.status is AccessRequestStatus.WITHDRAWN:
            return True
        if request.requester_agent_id is None:
            # A person asked (a file delivery); no agent waits for a message.
            return await self._mark_resolution_sent_safe(
                request,
                log_message="Could not mark person-asked access decision as sent; retried later.",
            )
        if self._protocol1_work is None:
            self._logger.warning(
                "Access decision saved while protocol 1 work bridge is unavailable; the agent is told later. "
                "event=access_resolution_deferred request_id=%s agent_id=%s reason=protocol1_work_unavailable",
                request.request_id,
                request.requester_agent_id,
            )
            return False
        decider = request.decided_by
        if decider is None or decider.kind is not SubjectKind.USER or not decider.id:
            self._logger.warning(
                "Access decision lacks a deciding person; cannot sign access.resolved. "
                "event=access_resolution_person_ref_missing request_id=%s agent_id=%s reason=missing_user_decider",
                request.request_id,
                request.requester_agent_id,
            )
            return False

        if request.decision is not None:
            choice = request.decision.value
        else:
            choice = "deny" if request.status is AccessRequestStatus.DENIED else "approve"
            self._logger.warning(
                "Decided access request lacked a recorded review choice; derived fallback choice from status. "
                "event=access_resolution_choice_derived request_id=%s status=%s choice=%s",
                request.request_id,
                request.status.value,
                choice,
            )
        decision_id = deterministic_access_decision_id(
            request.request_id,
            decided_at_utc=request.decided_at_utc,
            choice=choice,
            decided_by_id=decider.id,
        )
        # Resolve decider person_ref lazily inside send_access_resolved only when signing a new
        # outbox entry, so already-published rows still mark_resolution_sent during transient
        # PersonCopyNotCurrent errors (F9 / CON-6).
        dispatch = GatewayAccessResolvedDispatch(
            request_id=request.request_id,
            decision_id=decision_id,
            choice=choice,
            person_ref_resolver=functools.partial(self._resolve_decider_person_ref, request.team_id, decider.id),
            task_id=request.task_id,
            note=request.decision_note or None,
            kept_item_ids=tuple(request.kept_item_ids),
            keep_hours=request.keep_hours,
            keep=request.decision_keep,
            hand_on=request.decision_hand_on,
        )
        if not await self._dispatch_access_resolved_safe(request, dispatch):
            return False
        if not await self._mark_resolution_sent_safe(
            request,
            log_message="Sent protocol 1 access.resolved but failed to mark resolution sent; retried later.",
        ):
            return False
        self._logger.info(
            "Sent protocol 1 access.resolved to team services. "
            "event=access_resolution_sent request_id=%s agent_id=%s status=%s decision_id=%s",
            request.request_id,
            request.requester_agent_id,
            request.status.value,
            decision_id,
        )
        return True

    def _announcement_session(self, requests: AccessRequests, request: AccessRequestV1) -> Any | None:
        """Where to tell people: see the module docstring."""

        candidates = []
        if request.conversation_id:
            candidates.append(self._sessions.get_session_by_conversation_id(request.conversation_id))
        candidates.append(self._proactive_session())
        for session in candidates:
            owner = str(getattr(session, "owner_canonical_user_id", "") or "") if session is not None else ""
            if not owner or getattr(session, "status", "") != "active":
                continue
            person = self.person(owner)
            if person is not None and self._can_decide(requests, person, request):
                return session
        return None

    async def announce(self, request: AccessRequestV1) -> bool:
        requests = self.requests()
        session = await asyncio.to_thread(self._announcement_session, requests, request)
        if session is None:
            self._logger.info(
                "No chat to announce this access request in; it waits in the Inbox. "
                "event=access_review_inbox_only request_id=%s",
                request.request_id,
            )
            return False
        url = self.review_url(request.request_id)
        if request.change is not None:
            # One line from the change's trusted summary; the full effect list
            # stays in the Inbox (Web Chat shows it under the card's Details).
            text = (
                f"{self.headline(requests, request)}\n"
                f"The task waits for your decision. Details are in the Inbox: {url}"
            )
        else:
            lacks = " The person this task works for needs this access too." if request.person_lacks_access else ""
            about = "".join(f"{line}\n" for line in self.effect_lines(requests, request))
            # Chat buttons cannot show a hover or a card, so say what each one does.
            owner = str(getattr(session, "owner_canonical_user_id", "") or "")
            buttons = chat_effect_lines(
                request,
                self.choice_words(requests, request, owner),
                ACCESS_REVIEW_CHOICE_LABELS,
                [choice.value for choice in self.review_choices(request)],
            )
            what = ("What each button does:\n" + "".join(f"- {line}\n" for line in buttons)) if buttons else ""
            text = (
                f"{self.title(requests, request)} ({_request_lifetime_words(request)}).\n"
                f"{about}Why: {request.reason}{lacks}\n"
                f"{what}"
                f"The task waits for your decision. Review it in the Inbox: {url}"
            )
        await self._emit(
            GatewayDeliveryEvent(
                text=text,
                session_key=session.session_key,
                channel_name=session.channel_name,
                user_id=session.user_id,
                chat_id=session.chat_id,
                thread_id=session.thread_id,
                conversation_id=session.conversation_id,
                scheduled_job_id=None,
                correlation_id=None,
                original_message_id=None,
                message_type=ACCESS_REVIEW_MESSAGE_TYPE,
                review_url=url,
                access_request_id=request.request_id,
                review_choices=tuple(choice.value for choice in self.review_choices(request)),
            )
        )
        return True

    async def handle_wire_access_review(self, review_body: Mapping[str, Any]) -> bool:
        """Handle a verified protocol 1 ``access.review`` frame from ``team_services`` (A4, C04, C33).

        Atomically claims the request via ``claim_unannounced_request`` so wire
        ``access.review(open)`` and the background ``claim_unannounced`` maintenance
        poll never double-announce the same review card. Terminal/status states
        (``decided``, ``closed``, ``refused``) are logged; the store-driven Inbox
        view reflects the updated ``AccessRequestV1`` state directly on render.
        """

        request_id = str(review_body.get("request_id") or "").strip()
        state = review_body.get("state")
        if not request_id or not isinstance(state, Mapping):
            return False
        state_type = str(state.get("type") or "").strip()
        if state_type == "open":
            what = state.get("what")
            if isinstance(what, Mapping) and str(what.get("type") or "").strip() == "change_review":
                cr_store = self.change_cases()
                if cr_store is None:
                    return False
                claimed_case = await asyncio.to_thread(
                    cr_store.claim_unannounced_review,
                    self._settings.team_id,
                    request_id,
                    now=datetime.now(timezone.utc),
                )
                if claimed_case is None:
                    self._logger.debug(
                        "Skipping wire change-review announcement because it was already claimed or absent. "
                        "event=gateway_change_review_already_claimed team_id=%s request_id=%s",
                        self._settings.team_id,
                        request_id,
                    )
                    return False
                await self.announce_change_review(claimed_case)
                return True
            store = self.access_store()
            claimed = await asyncio.to_thread(
                store.claim_unannounced_request,
                self._settings.team_id,
                request_id,
            )
            if claimed is None:
                self._logger.debug(
                    "Skipping wire access.review announcement because request was already claimed or absent. "
                    "event=gateway_access_review_already_claimed team_id=%s request_id=%s",
                    self._settings.team_id,
                    request_id,
                )
                return False
            await self.announce(claimed)
            return True
        if state_type in {"decided", "closed", "refused"}:
            with self._change_resolution_lock:
                self._claimed_change_resolutions.pop(request_id, None)
                self._queued_change_resolutions.discard(request_id)
            self._logger.info(
                "Received wire access.review terminal/status update. "
                "event=gateway_access_review_state_received team_id=%s request_id=%s state=%s",
                self._settings.team_id,
                request_id,
                state_type,
            )
            return True
        return False

    async def run_once(self) -> None:
        if self._settings.authorization_enabled:
            requests = self.requests()
            store = requests.service.store
            self._follow_ups.prune(requests.service.clock())
            try:
                await asyncio.to_thread(requests.recover_decisions)
            except Exception:  # noqa: BLE001 - an unavailable store must not skip other Inbox work
                self._logger.exception(
                    "Could not list access decisions awaiting reconciliation. event=access_decision_recovery_scan_failed"
                )
            # A grant carrying the approval id of a request that was not granted
            # (only an older version stored grants before their outcome) does not
            # stay in force (AccessRepository.end_grants_without_granted_outcome).
            # A failure here must not skip the announcements and wake messages.
            try:
                await asyncio.to_thread(
                    store.end_grants_without_granted_outcome, self._settings.team_id, requests.service.clock()
                )
            except Exception:  # noqa: BLE001 - retried on the next pass
                self._logger.exception(
                    "Could not check for grants whose request was not granted. "
                    "event=grants_without_outcome_check_failed team_id=%s",
                    self._settings.team_id,
                )
            for request in await asyncio.to_thread(store.claim_unannounced, self._settings.team_id):
                try:
                    await self.announce(request)
                except Exception:  # noqa: BLE001 - the review stays in the Inbox
                    self._logger.exception(
                        "Could not announce an access request. event=access_review_announce_failed request_id=%s",
                        request.request_id,
                    )
            for request in await asyncio.to_thread(store.unsent_resolutions, self._settings.team_id):
                if request.request_id in self._held_resolutions:
                    continue
                try:
                    await self.send_resolution(request)
                except Exception:  # noqa: BLE001 - retried on the next pass
                    self._logger.exception(
                        "Could not tell an agent about its access decision. event=access_resolution_failed request_id=%s",
                        request.request_id,
                    )
        cr_store = self.change_cases()
        if cr_store is not None:
            unannounced_cases = await asyncio.to_thread(
                cr_store.claim_unannounced_reviews,
                self._settings.team_id,
                now=datetime.now(timezone.utc),
            )
            for case in unannounced_cases:
                try:
                    await self.announce_change_review(case)
                except Exception:  # noqa: BLE001 - the review stays in the Inbox
                    self._logger.exception(
                        "Could not announce a change review. event=change_review_announce_failed request_id=%s case_id=%s",
                        case.review_request_id,
                        case.case_id,
                    )

    async def run(self, stop_event: asyncio.Event, *, interval: float = MAINTENANCE_INTERVAL_SECONDS) -> None:
        while not stop_event.is_set():
            try:
                await self.run_once()
            except Exception:  # noqa: BLE001 - keep the loop alive; each pass logs its own failure
                self._logger.exception("Access Inbox maintenance failed. event=access_inbox_maintenance_failed")
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
            except asyncio.TimeoutError:
                continue


def _notice_roles(person: PersonPrincipal) -> tuple[str, ...]:
    return effective_roles(person.roles)


def _inbox_url(base_url: str | None) -> str:
    """The web chat page for Inbox links: absolute when the public origin is
    HTTPS or loopback HTTP, otherwise relative (the link still works inside
    the web chat)."""

    from urllib.parse import urlparse

    base = str(base_url or "").rstrip("/")
    parsed = urlparse(base)
    host = str(parsed.hostname or "").lower()
    loopback = host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost")
    if base and (parsed.scheme == "https" or (parsed.scheme == "http" and loopback)):
        return f"{base}/webchat"
    return "/webchat"


def access_inbox_settings(config: Any) -> GatewayAccessInboxSettings:
    return GatewayAccessInboxSettings(
        team_id=config.manager.team_id,
        instance_name=config.instance_name,
        lead_agent_type=config.manager.named_agent_type,
        inbox_url=_inbox_url(config.internal_website_base_url),
        instance_root=config.instance_root_path,
        storage_settings=config.manager_storage_settings,
        cedar_binary=config.authorization.cedar_binary_path,
        authorization_enabled=bool(config.authorization.enabled),
        protected_locations=protected_locations(
            config.instance_root_path,
            instance_config=config.instance_root_path / "instance_config.yaml",
            broker_credentials=getattr(config, "broker_credentials_path", None),
        ),
        service_urls=web_service_urls(config.web_services) if hasattr(config, "web_services") else None,
        inbox_muted_notice_kinds=tuple(
            getattr(getattr(config, "gateway", None), "inbox_muted_notice_kinds", ()) or ()
        ),
        config_path=(
            Path(config.config_path)
            if getattr(config, "config_path", None)
            else (Path(config.instance_root_path) / "instance_config.yaml")
        ),
    )


def build_gateway_access_inbox(
    config: Any,
    *,
    identity_repository: Any,
    session_repository: Any,
    proactive_sessions: Any,
    event_output: Any,
    protocol1_work: GatewayProtocol1WorkPort | None = None,
    person_ref_resolver: Callable[[str], str | None] | None = None,
    session_by_delivery_ref: Callable[[str], Any] | None = None,
    logger: logging.Logger | None = None,
) -> GatewayAccessInbox:
    inbox = GatewayAccessInbox(
        settings=access_inbox_settings(config),
        memberships=MembershipRoles(identity_repository),
        session_repository=session_repository,
        proactive_session=proactive_sessions.resolve_session,
        emit_delivery_event=event_output.emit,
        protocol1_work=protocol1_work,
        person_ref_resolver=person_ref_resolver,
        session_by_delivery_ref=session_by_delivery_ref,
        logger=logger,
    )
    if protocol1_work is not None:
        setter = getattr(protocol1_work, "set_access_review_handler", None)
        if callable(setter):
            setter(inbox.handle_wire_access_review)
    return inbox


__all__ = [
    "ACCESS_REVIEW_MESSAGE_TYPE",
    "GatewayAccessInbox",
    "GatewayAccessInboxSettings",
    "GatewayAccessRequestsSource",
    "access_inbox_settings",
    "access_review_url",
    "build_gateway_access_inbox",
]
