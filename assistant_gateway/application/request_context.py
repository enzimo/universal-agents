"""Identity and routing context for gateway request applications.

Interactive and autonomous request applications sign each new top-level request's
protocol 1 root-task authority token with ``root_task_id = task.task_id`` and
``request_id = access_control.ownership.request_context_id(task, conversation_id=...)``,
binding the token to the request's task id, text, canonical ``replied_message``,
conversation id, and attachments.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Callable, Protocol
from uuid import uuid4

from assistant_gateway.application.identity_service import (
    GatewayIdentityService,
    ResolvedGatewayUser,
)
from ua_kernel.person_roles import effective_roles
from ua_kernel.gateway_domain.sessions import SessionRecord
from custom_messages.contracts.routing_v1 import GatewayContext
from custom_messages.wire.authority_bindings import AuthorityTokenRecord

logger = logging.getLogger(__name__)

SIGNER_UNAVAILABLE_USER_MESSAGE = (
    "The team is still starting; please send that again in a moment."
)


class GatewayAuthorityTokenUnavailable(RuntimeError):
    """Raised when the gateway has a host signer configured but cannot sign a person's token."""


class GatewayTokenSigner(Protocol):
    """Protocol 1 gateway host capability that signs root-task authority tokens."""

    def sign_root_task_token(
        self,
        *,
        person_ref: str,
        root_task_id: str,
        request_id: str,
        team: str | None = None,
    ) -> AuthorityTokenRecord: ...


class GatewaySessionDeliveryRefs(Protocol):
    """Opaque delivery references of gateway sessions (``custom_transport.protocol1.delivery_refs``)."""

    def ref(self, session_key: str) -> str: ...


@dataclass(frozen=True)
class GatewayRequestContextSettings:
    """Stable identity and routing settings shared by request applications."""

    instance_name: str
    team_id: str
    default_canonical_user_id: str
    default_display_name: str
    default_timezone: str
    heartbeat_source_id: str | None
    users_enabled: bool


@dataclass(frozen=True)
class GatewayRequestRoute:
    """Authenticated external route associated with one gateway request."""

    channel_name: str | None = None
    user_id: str | None = None
    chat_id: str | None = None
    chat_scope: str | None = None
    thread_id: str | None = None
    original_message_id: str | None = None
    canonical_user_id: str | None = None
    # Only this person reads the chat (``ChannelInboundMessage.private_chat``).
    private_chat: bool = False


@dataclass(frozen=True)
class GatewayRequesterPresentation:
    """Trusted requester identity and presentation settings."""

    canonical_user_id: str | None
    display_name: str
    timezone: str


@dataclass(frozen=True)
class GatewayAdmissionDecision:
    """Admission outcome for one interactive external route."""

    allowed: bool
    rejection_code: str | None = None
    message: str | None = None
    canonical_user_id: str | None = None
    user_status: str | None = None



@dataclass(frozen=True)
class GatewayCommandPerson:
    """The signed-in person a gateway operation is for, for the gateway's own checks."""

    canonical_user_id: str
    team_id: str
    roles: tuple[str, ...]

class GatewayRequestContextService:
    """Own canonical identity and manager-facing request context construction."""

    def __init__(
        self,
        *,
        settings: GatewayRequestContextSettings,
        identity: GatewayIdentityService,
        token_signer: GatewayTokenSigner | None = None,
        person_ref_resolver: Callable[[str], str | None] | None = None,
        delivery_refs: GatewaySessionDeliveryRefs | None = None,
    ) -> None:
        self.settings = settings
        self._identity = identity
        self._token_signer = token_signer
        self._person_ref_resolver = person_ref_resolver
        self._delivery_refs = delivery_refs

    async def ensure_signer_ready(self, *, timeout: float = 5.0) -> None:
        """Wait briefly for a joining gateway host so startup requests receive signed authority tokens."""

        if self._token_signer is None:
            return
        ready = getattr(self._token_signer, "ready", None)
        if not callable(ready):
            return
        try:
            await ready(timeout)
        except Exception as exc:  # noqa: BLE001 - build_gateway_context degrades to unsigned (fail-closed at verifier)
            logger.warning(
                "Gateway protocol 1 host was not ready to sign an authority token; "
                "verifiers will refuse unsigned requests. event=gateway_authority_token_host_not_ready "
                "error=%s: %s",
                type(exc).__name__,
                exc,
            )

    @property
    def users_enabled(self) -> bool:
        return self.settings.users_enabled

    def chat_scope(self, route: GatewayRequestRoute) -> str:
        if route.chat_scope is not None:
            return str(route.chat_scope).strip()
        channel_name = str(route.channel_name or "").strip()
        if channel_name == "cli":
            return str(route.chat_id or f"cli:{self.settings.instance_name}").strip()
        return ""

    def console_route(self) -> GatewayRequestRoute:
        """Explicit route for the local operator console (the instance's own person)."""

        return GatewayRequestRoute(
            channel_name="cli",
            user_id=self.settings.default_canonical_user_id,
            chat_id=f"cli:{self.settings.instance_name}",
            canonical_user_id=self.settings.default_canonical_user_id,
        )

    def resolve_canonical_user(
        self,
        route: GatewayRequestRoute,
    ) -> ResolvedGatewayUser | None:
        if not self.settings.users_enabled:
            return None
        channel_name = str(route.channel_name or "").strip()
        external_user_id = str(route.user_id or "").strip()
        chat_scope = self.chat_scope(route)
        if not channel_name and not external_user_id:
            console = self.console_route()
            channel_name = str(console.channel_name or "")
            external_user_id = str(console.user_id or "")
            chat_scope = str(console.chat_id or "")
        if not channel_name or not external_user_id:
            return None
        return self._identity.resolve_canonical_user(
            channel_name=channel_name,
            external_user_id=external_user_id,
            chat_scope=chat_scope,
            seed_default_if_missing=channel_name == "cli",
        )

    def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
        requested = str(route.canonical_user_id or "").strip()
        if requested:
            return requested
        resolved = self.resolve_canonical_user(route)
        if resolved is not None:
            return resolved.user.canonical_user_id
        if not route.channel_name or route.channel_name == "cli":
            return self.settings.default_canonical_user_id
        return None

    def resolve_requesting_user(
        self,
        route: GatewayRequestRoute,
    ) -> ResolvedGatewayUser | None:
        channel_user = self.resolve_canonical_user(route)
        requested_user_id = str(route.canonical_user_id or "").strip()
        if not requested_user_id:
            return channel_user
        authenticated_user = self._identity.resolve_user_by_id(requested_user_id)
        if authenticated_user is None:
            return None
        if (
            channel_user is not None
            and channel_user.user.canonical_user_id != requested_user_id
        ):
            raise PermissionError(
                "The authenticated canonical user does not match the channel identity."
            )
        return authenticated_user

    def admit_interactive_route(
        self,
        route: GatewayRequestRoute,
    ) -> GatewayAdmissionDecision:
        if (
            not self.settings.users_enabled
            or route.canonical_user_id is not None
            or not route.channel_name
            or str(route.channel_name).strip() == "cli"
        ):
            return GatewayAdmissionDecision(allowed=True)
        _binding, bound_user = self._identity.lookup_bound_user(
            channel_name=route.channel_name,
            external_user_id=route.user_id,
            chat_scope=self.chat_scope(route),
        )
        if bound_user is not None and bound_user.status != "active":
            return GatewayAdmissionDecision(
                allowed=False,
                rejection_code="disabled_user",
                message=(
                    "This Universal Agents user is disabled. "
                    "Ask an admin to re-enable the user."
                ),
                canonical_user_id=bound_user.canonical_user_id,
                user_status=bound_user.status,
            )
        if bound_user is None:
            return GatewayAdmissionDecision(
                allowed=False,
                rejection_code="unregistered_user",
                message=(
                    "This channel identity is not linked to a Universal Agents user. "
                    "Ask an admin to add you or use an admin-provided /user link code."
                ),
            )
        # An active person who was removed from this team (or was never in
        # it) resolves to nobody (identity.resolve_user_by_id), so refuse
        # them here rather than let the request run without a person.
        if self._identity.resolve_user_by_id(bound_user.canonical_user_id) is None:
            return GatewayAdmissionDecision(
                allowed=False,
                rejection_code="not_team_member",
                message=(
                    "You are not a member of this team. Ask an owner or "
                    "administrator to add you again."
                ),
                canonical_user_id=bound_user.canonical_user_id,
                user_status=bound_user.status,
            )
        return GatewayAdmissionDecision(allowed=True)

    def requester_presentation(
        self,
        route: GatewayRequestRoute,
    ) -> GatewayRequesterPresentation:
        if self.settings.users_enabled:
            resolved = self.resolve_requesting_user(route)
            if resolved is not None:
                return GatewayRequesterPresentation(
                    canonical_user_id=resolved.user.canonical_user_id,
                    display_name=resolved.user.display_name,
                    timezone=(
                        resolved.user.timezone or self._identity.timezone_for_user(None)
                    ),
                )
        return GatewayRequesterPresentation(
            canonical_user_id=self.canonical_user_id(route),
            display_name=self.settings.default_display_name,
            timezone=self.settings.default_timezone,
        )

    def requester_presentation_for_session(
        self,
        session: SessionRecord,
        route: GatewayRequestRoute = GatewayRequestRoute(),
    ) -> GatewayRequesterPresentation:
        effective_canonical_user_id = (
            session.owner_canonical_user_id or route.canonical_user_id
        )
        presentation = self.requester_presentation(
            GatewayRequestRoute(
                channel_name=route.channel_name or session.channel_name,
                user_id=route.user_id or session.user_id,
                chat_id=route.chat_id or session.chat_id,
                chat_scope=route.chat_scope,
                thread_id=route.thread_id or session.thread_id,
                original_message_id=route.original_message_id,
                canonical_user_id=effective_canonical_user_id,
            )
        )
        return GatewayRequesterPresentation(
            canonical_user_id=effective_canonical_user_id,
            display_name=presentation.display_name,
            timezone=presentation.timezone,
        )

    def manager_principal(
        self,
        route: GatewayRequestRoute,
    ) -> "GatewayCommandPerson":
        """The signed-in person for the gateway's own checks, if an active team member.

        Raises PermissionError otherwise. Commands to the manager do not carry
        this: the manager reads the person and roles only from the signed
        context the command carries (``build_gateway_context``).
        """

        resolved = self.resolve_canonical_user(route)
        requested_user_id = str(route.canonical_user_id or "").strip()
        if resolved is None and requested_user_id:
            resolved = self._identity.resolve_user_by_id(requested_user_id)
        if resolved is None:
            raise PermissionError(
                "This operation requires an active registered canonical user."
            )
        if requested_user_id and resolved.user.canonical_user_id != requested_user_id:
            raise PermissionError(
                "The requested canonical user does not match the authenticated gateway user."
            )
        roles = list(self._active_team_roles(resolved))
        if not roles:
            raise PermissionError(
                "This operation requires active membership in the current team."
            )
        return GatewayCommandPerson(
            canonical_user_id=resolved.user.canonical_user_id,
            team_id=self.settings.team_id,
            roles=tuple(roles),
        )

    def team_roles(self, canonical_user_id: str | None) -> tuple[str, ...]:
        """The person's current active roles in this gateway's team.

        Read from the gateway identity service each time, so a role removed a
        moment ago is not vouched for. Signed task contexts and account link
        forms both rely on this.
        """

        if not canonical_user_id:
            return ()
        resolved = self._identity.resolve_user_by_id(canonical_user_id)
        if resolved is None:
            return ()
        return self._active_team_roles(resolved)

    def _active_team_roles(self, resolved: ResolvedGatewayUser) -> tuple[str, ...]:
        # An owner is also an administrator everywhere roles are checked.
        return effective_roles(
            membership.role
            for membership in resolved.memberships
            if membership.team_id == self.settings.team_id
            and membership.status == "active"
        )

    def build_gateway_context(
        self,
        *,
        session_key: str,
        delivery_mode: str,
        route: GatewayRequestRoute = GatewayRequestRoute(),
        manager_agent_id: str | None,
        scheduled_job_id: str | None = None,
        parallel_thread: bool = False,
        root_task_id: str | None = None,
        conversation_id: str | None = None,
        context_id: str | None = None,
    ) -> GatewayContext:
        """The gateway context for one message to the team.

        ``root_task_id``, ``conversation_id`` and ``context_id`` go into the
        signed context only for a message that brings a person's files to a
        task: the new request itself and each answer to a question, which names
        the task that asked (``clarification``). Guidance files arrive only
        through signed protocol 1 ``task.steer`` instead. ``context_id`` binds
        the context to that one message and its files
        (``access_control.ownership.request_context_id``,
        ``answer_context_id``). The lead keeps those files only when the
        context names that task and its conversation and has that id
        (``access_control.ownership.sent_files_access``).
        """

        canonical_user_id = self.canonical_user_id(route)
        # The protocol 1 root-task authority token is what enforcement points trust:
        # bound to the root task and request id, naming the person by opaque person_ref
        # only, signed with the gateway host's certificate key (never schedule_id).
        task_context: AuthorityTokenRecord | None = None
        if self._token_signer is not None and canonical_user_id:
            resolved_request_id = context_id or f"task_context_{uuid4().hex}"
            resolved_root_task_id = root_task_id or resolved_request_id
            person_ref = self._resolve_person_ref(canonical_user_id)
            if person_ref is None:
                logger.warning(
                    "Gateway could not sign a protocol 1 root-task authority token because no "
                    "opaque person reference was available; refusing to publish unsigned. "
                    "event=gateway_authority_token_unavailable team_id=%s delivery_mode=%s "
                    "request_id=%s root_task_id=%s person_id=%s",
                    self.settings.team_id,
                    delivery_mode,
                    resolved_request_id,
                    resolved_root_task_id,
                    canonical_user_id,
                )
                raise GatewayAuthorityTokenUnavailable(SIGNER_UNAVAILABLE_USER_MESSAGE)
            try:
                task_context = self._token_signer.sign_root_task_token(
                    person_ref=person_ref,
                    root_task_id=resolved_root_task_id,
                    request_id=resolved_request_id,
                    team=self.settings.team_id,
                )
            except Exception as exc:  # noqa: BLE001 - never publish an unsigned person request (C19)
                logger.warning(
                    "Gateway could not sign a protocol 1 root-task authority token; refusing to "
                    "publish unsigned. event=gateway_authority_token_unavailable "
                    "team_id=%s delivery_mode=%s request_id=%s root_task_id=%s person_id=%s "
                    "error=%s: %s",
                    self.settings.team_id,
                    delivery_mode,
                    resolved_request_id,
                    resolved_root_task_id,
                    canonical_user_id,
                    type(exc).__name__,
                    exc,
                )
                raise GatewayAuthorityTokenUnavailable(SIGNER_UNAVAILABLE_USER_MESSAGE) from exc
        delivery_ref = (
            self._delivery_refs.ref(session_key)
            if self._delivery_refs is not None and session_key
            else None
        )
        return GatewayContext(
            gateway_instance_name=self.settings.instance_name,
            delivery_ref=delivery_ref,
            canonical_user_id=canonical_user_id,
            delivery_mode=delivery_mode,
            scheduled_job_id=scheduled_job_id,
            schedule_owner_agent_id=manager_agent_id,
            heartbeat_source_id=self.settings.heartbeat_source_id,
            original_message_id=route.original_message_id,
            task_context=task_context,
            parallel_thread=parallel_thread,
            private_chat=True if route.private_chat else None,
        )

    def _resolve_person_ref(self, canonical_user_id: str) -> str | None:
        if self._person_ref_resolver is None:
            logger.warning(
                "Gateway has no person reference resolver configured for authority token signing; "
                "verifiers will refuse this task. event=gateway_person_ref_resolver_missing team_id=%s",
                self.settings.team_id,
            )
            return None
        try:
            person_ref = self._person_ref_resolver(canonical_user_id)
        except Exception as exc:  # noqa: BLE001 - fail closed when people copy cannot be updated
            logger.warning(
                "Could not resolve opaque person_ref for authority token signing; "
                "verifiers will refuse this task. event=gateway_person_ref_lookup_failed "
                "team_id=%s error=%s: %s",
                self.settings.team_id,
                type(exc).__name__,
                exc,
            )
            return None
        if not person_ref:
            logger.warning(
                "No opaque person_ref is stored in this team for the requesting user; "
                "verifiers will refuse this task. event=gateway_person_ref_missing team_id=%s",
                self.settings.team_id,
            )
            return None
        return person_ref
