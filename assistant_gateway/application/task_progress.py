"""Out-of-band task progress application over ``svc.team.tasks.progress``."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from assistant_gateway.application.local_responses import (
    GatewayLocalResponseFactory,
)
from assistant_gateway.application.manager_client import GatewayManagerClient
from assistant_gateway.application.ports import (
    GatewayDeliveryRefLookup,
    GatewayIdGenerator,
    GatewayMessageServerReconnecting,
)
from assistant_gateway.application.request_context import (
    GatewayAuthorityTokenUnavailable,
    GatewayRequestContextService,
    GatewayRequestRoute,
    SIGNER_UNAVAILABLE_USER_MESSAGE,
)
from assistant_gateway.application.response_models import GatewayResponse
from assistant_gateway.application.session_service import (
    GatewaySessionRoute,
    GatewaySessionService,
)
from assistant_gateway.application.team_commands import (
    GatewayTeamCommandService,
    TeamCommandRefused,
    TeamServicesNoAnswer,
)
from ua_kernel.team_services_errors import TeamServicesUnavailable
from ua_kernel.gateway_domain.message_types import TASK_PROGRESS_STATUS_MESSAGE_TYPE
from custom_messages.contracts.attachments_v1 import UserTaskAttachment

# The status reply while the gateway's connection to the message server is
# down; kept apart from the team-services-unavailable reply so a short reconnect
# is reported clearly.
TASK_STATUS_RECONNECTING_TEXT = (
    "Task status is temporarily unavailable while the gateway "
    "reconnects to the message server."
)


@dataclass(frozen=True)
class GatewayTaskProgressSettings:
    """Stable configuration required by progress-status requests."""

    default_session_key: str
    default_owner_canonical_user_id: str


@dataclass(frozen=True)
class GatewayTaskProgressRequest:
    """One authenticated request for the active conversation's progress."""

    session_key: str | None = None
    conversation_id: str | None = None
    route: GatewayRequestRoute = GatewayRequestRoute()


@dataclass(frozen=True)
class TaskProgressQueryResult:
    """Structured result of one ``tasks.progress`` query for live progress (C17)."""

    reply: dict[str, Any] | None
    failure_reason: str | None = None


class GatewayOfflineTaskStatusCache(Protocol):
    """Runtime-neutral read-only cache port for offline cached status (C09)."""

    def render_offline_task_progress(self, person_ref: str | None) -> str | None: ...


class GatewayTaskProgressService:
    """Resolve, request, validate, and render task-progress status via ``svc.team.tasks.progress``."""

    def __init__(
        self,
        *,
        settings: GatewayTaskProgressSettings,
        sessions: GatewaySessionService,
        request_context: GatewayRequestContextService,
        manager: GatewayManagerClient,
        id_generator: GatewayIdGenerator,
        local_responses: GatewayLocalResponseFactory,
        team_commands: GatewayTeamCommandService,
        delivery_refs: GatewayDeliveryRefLookup | None = None,
        team_view_cache: GatewayOfflineTaskStatusCache | None = None,
        person_ref_resolver: Callable[[str], str | None] | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        self._settings = settings
        self._sessions = sessions
        self._request_context = request_context
        self._manager = manager
        self._id_generator = id_generator
        self._local_responses = local_responses
        self._team_commands = team_commands
        self._delivery_refs = delivery_refs
        self._team_view_cache = team_view_cache
        self._person_ref_resolver = person_ref_resolver
        self._logger = logger or logging.getLogger(__name__)

    async def _offline_cached_text(self, canonical_user_id: str | None) -> str | None:
        if self._team_view_cache is None or not canonical_user_id:
            return None
        if self._person_ref_resolver is None:
            return None
        try:
            person_ref = await asyncio.to_thread(self._person_ref_resolver, canonical_user_id)
        except Exception:
            self._logger.warning(
                "Could not resolve active person_ref for offline task progress fallback. "
                "event=gateway_offline_task_progress_person_ref_failed",
                exc_info=True,
            )
            return None
        if not person_ref:
            return None
        return self._team_view_cache.render_offline_task_progress(person_ref)

    @staticmethod
    def is_progress_request(
        text: str,
        attachments: list[UserTaskAttachment] | None = None,
    ) -> bool:
        return str(text or "").strip() == "?" and not attachments

    @staticmethod
    def render(reply: Mapping[str, Any]) -> str:
        outcome = str(reply.get("outcome") or "")
        if outcome == "not_allowed":
            return "Task status is not available for this conversation."
        if outcome != "ok":
            return "Task status is temporarily unavailable."
        state = str(reply.get("state") or "")
        if state == "idle":
            return "No task is currently running for this conversation."
        if state != "active":
            return "Task status is temporarily unavailable."
        root_state = str(reply.get("root_state") or "in progress").replace("_", " ")
        lines = [f"Task status: {root_state}."]
        if reply.get("plan_phase"):
            lines.append(f"Current phase: {reply['plan_phase']}")
        children = [
            item for item in (reply.get("children") or ()) if isinstance(item, Mapping)
        ]
        if children:
            lines.append("Delegated work: " + _delegated_work_summary(children))
        if reply.get("last_activity"):
            lines.append(f"Latest update: {reply['last_activity']}")
        if reply.get("blocker"):
            lines.append(f"Waiting on: {reply['blocker']}")
        steering = reply.get("steering")
        if isinstance(steering, Mapping):
            steering_line = _steering_status_line(steering)
            if steering_line:
                lines.append(steering_line)
        return "\n".join(lines)

    async def request(self, request: GatewayTaskProgressRequest) -> GatewayResponse:
        route = request.route
        owner_canonical_user_id = self._request_context.canonical_user_id(route)
        session = self._sessions.resolve_session(
            requested_session_key=request.session_key,
            default_session_key=self._settings.default_session_key,
            manager_agent_id=self._manager.manager_id,
            owner_canonical_user_id=owner_canonical_user_id,
            default_owner_canonical_user_id=(
                self._settings.default_owner_canonical_user_id
            ),
            route=GatewaySessionRoute(
                channel_name=route.channel_name,
                user_id=route.user_id,
                chat_id=route.chat_id,
                thread_id=route.thread_id,
            ),
            enforce_owner_scope=self._request_context.users_enabled,
        )
        resolved_conversation_id = request.conversation_id or session.conversation_id
        resolved_route = GatewayRequestRoute(
            channel_name=route.channel_name or session.channel_name,
            user_id=route.user_id or session.user_id,
            chat_id=route.chat_id or session.chat_id,
            thread_id=route.thread_id or session.thread_id,
            original_message_id=route.original_message_id,
            canonical_user_id=(
                session.owner_canonical_user_id or route.canonical_user_id
            ),
        )
        principal = self._request_context.manager_principal(resolved_route)
        correlation_id = self._id_generator.new_correlation_id()
        if not resolved_conversation_id:
            return self._local_responses.create(
                text="No task is currently running for this conversation.",
                message_type=TASK_PROGRESS_STATUS_MESSAGE_TYPE,
                correlation_id=correlation_id,
                conversation_id=resolved_conversation_id,
            )
        body = self._progress_body(
            conversation_id=resolved_conversation_id,
            session_key=session.session_key,
        )
        try:
            reply = await self._team_commands.request(
                "tasks.progress",
                body,
                person_id=principal.canonical_user_id,
                attempts=1,
            )
        except GatewayAuthorityTokenUnavailable:
            return self._local_responses.create(
                text=SIGNER_UNAVAILABLE_USER_MESSAGE,
                message_type=TASK_PROGRESS_STATUS_MESSAGE_TYPE,
                correlation_id=correlation_id,
                conversation_id=resolved_conversation_id,
            )
        except GatewayMessageServerReconnecting:
            self._logger.warning(
                "Gateway task progress request skipped while the message server is reconnecting. "
                "event=gateway_task_progress_reconnecting session_key=%s conversation_id=%s",
                session.session_key,
                resolved_conversation_id,
            )
            cached_text = await self._offline_cached_text(principal.canonical_user_id)
            return self._local_responses.create(
                text=cached_text or TASK_STATUS_RECONNECTING_TEXT,
                message_type=TASK_PROGRESS_STATUS_MESSAGE_TYPE,
                correlation_id=correlation_id,
                conversation_id=resolved_conversation_id,
            )
        except (TeamServicesNoAnswer, TeamServicesUnavailable, TeamCommandRefused) as exc:
            self._logger.warning(
                "Gateway task progress request did not complete. "
                "event=gateway_task_progress_unavailable session_key=%s conversation_id=%s error=%s",
                session.session_key,
                resolved_conversation_id,
                exc,
            )
            cached_text = (
                None
                if isinstance(exc, TeamCommandRefused)
                else await self._offline_cached_text(principal.canonical_user_id)
            )
            return self._local_responses.create(
                text=cached_text
                or (
                    "Task status is temporarily unavailable. "
                    "The active task was not interrupted."
                ),
                message_type=TASK_PROGRESS_STATUS_MESSAGE_TYPE,
                correlation_id=correlation_id,
                conversation_id=resolved_conversation_id,
            )
        return self._local_responses.create(
            text=self.render(reply),
            message_type=TASK_PROGRESS_STATUS_MESSAGE_TYPE,
            correlation_id=correlation_id,
            conversation_id=resolved_conversation_id,
            task_id=str(reply["root_task_id"]) if reply.get("root_task_id") else None,
        )

    def _progress_body(
        self,
        *,
        conversation_id: str,
        session_key: str | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"conversation_id": conversation_id}
        if self._delivery_refs is not None and session_key:
            body["delivery_ref"] = self._delivery_refs.ref(session_key)
        return body

    async def query_conversation_progress(
        self,
        *,
        session_key: str,
        conversation_id: str,
        owner_canonical_user_id: str | None,
    ) -> TaskProgressQueryResult:
        """Query raw structured ``tasks.progress`` state for one owner-verified conversation."""

        if not conversation_id:
            return TaskProgressQueryResult(reply=None, failure_reason="missing_conversation_id")
        body = self._progress_body(
            conversation_id=conversation_id,
            session_key=session_key,
        )
        try:
            reply = await self._team_commands.request(
                "tasks.progress",
                body,
                person_id=owner_canonical_user_id,
                attempts=1,
            )
        except (
            GatewayAuthorityTokenUnavailable,
            GatewayMessageServerReconnecting,
            TeamServicesNoAnswer,
            TeamServicesUnavailable,
            TeamCommandRefused,
            TimeoutError,
        ) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            self._logger.debug(
                "Structured live task progress query did not complete. "
                "event=gateway_live_task_progress_unavailable session_key=%s conversation_id=%s error=%s",
                session_key,
                conversation_id,
                reason,
            )
            return TaskProgressQueryResult(reply=None, failure_reason=reason)
        if not isinstance(reply, Mapping):
            self._logger.debug(
                "Structured live task progress reply was not a mapping. "
                "event=gateway_live_task_progress_non_ok session_key=%s conversation_id=%s outcome=%s",
                session_key,
                conversation_id,
                "invalid",
            )
            return TaskProgressQueryResult(reply=None, failure_reason="invalid_reply")
        outcome = str(reply.get("outcome") or "")
        if outcome != "ok":
            reason = f"outcome={outcome or 'missing'}"
            self._logger.debug(
                "Structured live task progress reply returned non-ok outcome. "
                "event=gateway_live_task_progress_non_ok session_key=%s conversation_id=%s %s",
                session_key,
                conversation_id,
                reason,
            )
            return TaskProgressQueryResult(reply=None, failure_reason=reason)
        return TaskProgressQueryResult(reply=dict(reply), failure_reason=None)


_QUEUE_STATUS_WORDS = {
    "queued": "waiting for a free worker",
    "running": "running",
    "finished": "done",
    "failed": "failed",
    "cancelled": "stopped",
}


def _delegated_work_summary(children: Sequence[Mapping[str, Any]]) -> str:
    """Up to four delegated tasks one by one; more as counts ("9 done, 4 running")."""

    if len(children) <= 4:
        parts = []
        for child in children:
            role = str(child.get("agent_type") or "specialist")
            queue_status = child.get("queue_status")
            if queue_status:
                where = _QUEUE_STATUS_WORDS.get(str(queue_status), str(queue_status))
            else:
                where = str(child.get("state") or "in progress").replace("_", " ")
            parts.append(f"{role}: {where}")
        return "; ".join(parts)
    counts: dict[str, int] = {}
    for child in children:
        key = str(child.get("queue_status") or child.get("state") or "in_progress")
        counts[key] = counts.get(key, 0) + 1
    order = ["finished", "running", "queued", "failed", "cancelled"]
    rendered = [
        f"{counts[key]} {_QUEUE_STATUS_WORDS.get(key, key)}"
        for key in order + sorted(set(counts) - set(order))
        if counts.get(key)
    ]
    return f"{len(children)} tasks: " + ", ".join(rendered)


def _steering_status_line(steering: Mapping[str, Any]) -> str:
    """Render ``tasks.progress.reply.steering`` in plain language (Phase 4 Step 5, 11A.4)."""

    state = str(steering.get("state") or "")
    held = max(0, int(steering.get("held") or 0))
    reached = max(0, int(steering.get("reached") or 0))
    total = max(0, int(steering.get("total") or 0))
    if state == "with_lead":
        if held > 0:
            if total > 0:
                worker_word = "worker" if total == 1 else "workers"
                return (
                    f"Latest message: being reviewed by the team lead "
                    f"({held} of {total} {worker_word} paused)."
                )
            worker_word = "worker" if held == 1 else "workers"
            return (
                f"Latest message: being reviewed by the team lead "
                f"({held} {worker_word} paused)."
            )
        return "Latest message: with the team lead."
    if state == "passed_on":
        if total > 0:
            worker_word = "worker" if total == 1 else "workers"
            return (
                f"Latest message: passed on to workers "
                f"({reached} of {total} {worker_word} confirmed)."
            )
        return "Latest message: received by the team lead."
    if state == "timed_out":
        if total > 0:
            worker_word = "worker" if total == 1 else "workers"
            return (
                "Latest message warning: the team lead did not respond before the hold timed out, "
                f"so your message was sent directly to workers as written "
                f"({reached} of {total} {worker_word} confirmed)."
            )
        return (
            "Latest message warning: the team lead did not respond before the hold timed out, "
            "so your message was sent directly to workers as written."
        )
    return ""
