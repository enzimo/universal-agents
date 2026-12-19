"""Owner-scoped live TeamLead working/thinking and delegation progress for Web Chat."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping
import logging
import re
import time
from typing import Any, Literal, Protocol, runtime_checkable

from assistant_gateway.application.ports import (
    GatewayConversationProgressSource,
    GatewayPrivateResourceAuthorizer,
)
from assistant_gateway.application.private_resources import (
    PRIVATE_ACTION_READ,
    RESOURCE_GATEWAY_SESSION,
)
from assistant_gateway.application.task_progress import TaskProgressQueryResult
from assistant_gateway.application.website_application import (
    WEB_CHAT_CHAT_ID,
    WebChatLiveProgressStepV1,
    WebChatLiveProgressV1,
)
from ua_kernel.gateway_domain.repositories import RequestRepository, SessionRepository
from custom_messages.contracts.runtime_v1 import DELIVERY_CHANNEL_WEBSITE

LOGGER = logging.getLogger(__name__)

LIVE_PROGRESS_DEFAULT_CACHE_TTL_SECONDS = 2.0
LIVE_PROGRESS_MAX_STEPS = 30
LIVE_PROGRESS_THINKING_MAX_CHARS = 1600
_MAX_CACHE_ENTRIES = 512
_MAX_DELEGATION_ROOTS = 512
_MAX_LOGGED_MISMATCHES = 256
_OUTAGE_WARN_INTERVAL_SECONDS = 60.0
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_RESPONDED_QUEUE_STATUSES = frozenset({"finished", "failed", "cancelled"})
_ALLOWED_STEP_KINDS = frozenset({"thinking", "step", "delegation"})
_DELEGATION_ACTIVITY_TYPES = frozenset({"delegated", "waiting_on_agent"})


@runtime_checkable
class GatewayTaskProgressQuery(Protocol):
    """Structured read of ``tasks.progress`` for one owner-verified conversation."""

    async def query_conversation_progress(
        self,
        *,
        session_key: str,
        conversation_id: str,
        owner_canonical_user_id: str | None,
    ) -> TaskProgressQueryResult: ...


def _sanitize_text(value: Any, *, max_chars: int = 240) -> str:
    text = _CONTROL_CHARS_RE.sub(" ", str(value or ""))
    collapsed = " ".join(text.split())
    if not collapsed:
        return ""
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1].rstrip() + "…"


def _merge_thinking_summary(
    existing: str,
    incoming: str,
    *,
    max_chars: int = LIVE_PROGRESS_THINKING_MAX_CHARS,
) -> str:
    """Join consecutive streamed thinking chunks into one flowing block without dropping the tail."""

    left = existing.strip()
    right = incoming.strip()
    if not right:
        return left
    if not left or right == left:
        combined = right
    elif left.endswith(right) and len(right) >= 16:
        combined = left
    else:
        combined = f"{left} {right}"
    if len(combined) <= max_chars:
        return combined
    # Keep the latest thoughts when a single uninterrupted thinking run exceeds the cap.
    keep_len = max(1, max_chars - 2)
    tail = combined[-keep_len:]
    first_space = tail.find(" ")
    if 0 < first_space < keep_len // 2:
        tail = tail[first_space + 1 :]
    return f"… {tail.lstrip()}"


def _parse_collector_steps(raw_steps: Any) -> tuple[WebChatLiveProgressStepV1, ...]:
    if not isinstance(raw_steps, list):
        return ()
    parsed: list[WebChatLiveProgressStepV1] = []
    for index, item in enumerate(raw_steps):
        if not isinstance(item, Mapping):
            continue
        raw_kind = str(item.get("kind") or "step").strip().lower()
        kind: Literal["thinking", "step", "delegation"] = (
            raw_kind if raw_kind in _ALLOWED_STEP_KINDS else "step"  # type: ignore[assignment]
        )
        max_len = LIVE_PROGRESS_THINKING_MAX_CHARS if kind == "thinking" else 240
        summary = _sanitize_text(item.get("summary"), max_chars=max_len)
        if not summary:
            continue
        activity_type = _sanitize_text(item.get("activity_type") or "tool_phase", max_chars=80) or "tool_phase"
        stage = _sanitize_text(item.get("stage") or "running", max_chars=80) or "running"
        if (
            parsed
            and kind == "thinking"
            and parsed[-1].kind == "thinking"
        ):
            # Coalesce consecutive thinking chunks between tool/delegation phases into one
            # flowing block while keeping the earliest id and created_at so the UI updates in place.
            previous = parsed[-1]
            parsed[-1] = previous.model_copy(
                update={
                    "stage": stage,
                    "summary": _merge_thinking_summary(previous.summary, summary),
                }
            )
            continue
        if (
            parsed
            and activity_type == "waiting_on_agent"
            and parsed[-1].activity_type == "waiting_on_agent"
        ):
            # Defensively collapse consecutive waiting_on_agent duplicates while
            # keeping the earliest step id and created_at timestamp.
            continue
        step_id = _sanitize_text(item.get("id") or f"step-{index}", max_chars=240) or f"step-{index}"
        created_at = _sanitize_text(item.get("created_at"), max_chars=80) or None
        tool_name = _sanitize_text(item.get("tool_name"), max_chars=120) or None
        parsed.append(
            WebChatLiveProgressStepV1(
                id=step_id,
                kind=kind,
                activity_type=activity_type,
                stage=stage,
                summary=summary,
                created_at=created_at,
                tool_name=tool_name,
            )
        )
    return tuple(parsed[-LIVE_PROGRESS_MAX_STEPS:])


def _count_tasks_progress_children(reply: Mapping[str, Any]) -> tuple[int, int]:
    """Count delegated child tasks and responded children from ``tasks.progress.reply.children``.

    ``contracts/messages/v1/schemas/bodies/tasks.progress.reply.schema.json``
    omits ``parent_task_id`` on ``children[]``; in the active ``hub_and_spoke``
    topology every child in the root tree is a direct delegation from TeamLead.
    """

    children = [item for item in (reply.get("children") or ()) if isinstance(item, Mapping)]
    total = len(children)
    responded = sum(
        1
        for child in children
        if str(child.get("queue_status") or "").strip().lower() in _RESPONDED_QUEUE_STATUSES
    )
    return total, responded


def _fallback_steps_from_task_progress(
    reply: Mapping[str, Any],
    *,
    root_task_id: str | None,
) -> tuple[WebChatLiveProgressStepV1, ...]:
    """Synthesize concise TeamLead-only steps when ``activity_collector`` is unavailable."""

    if str(reply.get("state") or "") != "active":
        return ()
    prefix = root_task_id or str(reply.get("root_task_id") or "active")
    stage = _sanitize_text(reply.get("root_state") or "running", max_chars=80) or "running"
    updated_at = _sanitize_text(reply.get("last_activity_at"), max_chars=80) or None
    steps: list[WebChatLiveProgressStepV1] = []

    plan_phase = _sanitize_text(reply.get("plan_phase"), max_chars=240)
    if plan_phase:
        steps.append(
            WebChatLiveProgressStepV1(
                id=f"tp:{prefix}:plan",
                kind="step",
                activity_type="plan_updated",
                stage=stage,
                summary=plan_phase,
                created_at=updated_at,
            )
        )

    last_activity = _sanitize_text(reply.get("last_activity"), max_chars=240)
    if last_activity and last_activity != plan_phase:
        steps.append(
            WebChatLiveProgressStepV1(
                id=f"tp:{prefix}:activity",
                kind="step",
                activity_type="tool_phase",
                stage=stage,
                summary=last_activity,
                created_at=updated_at,
            )
        )

    blocker = _sanitize_text(reply.get("blocker"), max_chars=240)
    if blocker:
        steps.append(
            WebChatLiveProgressStepV1(
                id=f"tp:{prefix}:blocker",
                kind="delegation",
                activity_type="waiting_on_agent",
                stage="waiting",
                summary=f"Waiting on: {blocker}",
                created_at=updated_at,
            )
        )

    if not steps:
        label = stage.replace("_", " ")
        steps.append(
            WebChatLiveProgressStepV1(
                id=f"tp:{prefix}:state",
                kind="step",
                activity_type="task_started",
                stage=stage,
                summary=f"Working on your request ({label}).",
                created_at=updated_at,
            )
        )
    return tuple(steps)


class WebChatLiveProgressService:
    """Resolve owner-scoped live TeamLead progress with TTL caching, coalescing, and fallback."""

    def __init__(
        self,
        *,
        session_repository: SessionRepository,
        request_repository: RequestRepository,
        private_authorizer: GatewayPrivateResourceAuthorizer,
        team_id: str,
        awaiting_reply_session_keys: Callable[[], Awaitable[frozenset[str]]],
        activity_source: GatewayConversationProgressSource | None = None,
        task_progress: GatewayTaskProgressQuery | None = None,
        cache_ttl_seconds: float = LIVE_PROGRESS_DEFAULT_CACHE_TTL_SECONDS,
        monotonic: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
    ) -> None:
        self._sessions = session_repository
        self._requests = request_repository
        self._authorizer = private_authorizer
        self._team_id = team_id
        self._awaiting_reply_session_keys = awaiting_reply_session_keys
        self._activity_source = activity_source
        self._task_progress = task_progress
        self._cache_ttl_seconds = max(0.0, float(cache_ttl_seconds))
        self._monotonic = monotonic
        self._logger = logger or LOGGER
        # (owner, session_key) -> (cached_at, root_task_id, snapshot) (C04).
        self._cache: OrderedDict[
            tuple[str, str], tuple[float, str | None, WebChatLiveProgressV1]
        ] = OrderedDict()
        self._in_flight: dict[tuple[str, str, str | None], asyncio.Task[WebChatLiveProgressV1]] = {}
        # root_task_id -> None (delegation observed from collector, no tasks.progress yet)
        # or (delegated_total, delegated_responded) sticky from last tasks.progress answer (C03).
        self._delegation_roots: OrderedDict[str, tuple[int, int] | None] = OrderedDict()
        # Outage warning throttling per backend ("collector" / "tasks_progress") (C15).
        self._outage_warned_at: dict[str, float] = {}
        # (expected_root, reply_root) pairs already logged at info level (C14).
        self._logged_root_mismatches: OrderedDict[tuple[str, str], None] = OrderedDict()

    def _log_backend_failure(
        self,
        backend: str,
        *,
        event: str,
        message: str,
        session_key: str,
        conversation_id: str | None,
        root_task_id: str | None,
        error: object,
    ) -> None:
        now = self._monotonic()
        last_warned = self._outage_warned_at.get(backend)
        if last_warned is None or (now - last_warned) >= _OUTAGE_WARN_INTERVAL_SECONDS:
            self._outage_warned_at[backend] = now
            self._logger.warning(
                "%s event=%s session_key=%s conversation_id=%s top_level_task_id=%s error=%s",
                message,
                event,
                session_key,
                conversation_id or "-",
                root_task_id or "-",
                error,
            )
            return
        self._logger.debug(
            "%s event=%s session_key=%s conversation_id=%s top_level_task_id=%s error=%s",
            message,
            event,
            session_key,
            conversation_id or "-",
            root_task_id or "-",
            error,
        )

    def _log_backend_recovered(
        self,
        backend: str,
        *,
        event: str,
        message: str,
        session_key: str,
        conversation_id: str | None,
        root_task_id: str | None,
    ) -> None:
        if backend not in self._outage_warned_at:
            return
        self._outage_warned_at.pop(backend, None)
        self._logger.info(
            "%s event=%s session_key=%s conversation_id=%s top_level_task_id=%s",
            message,
            event,
            session_key,
            conversation_id or "-",
            root_task_id or "-",
        )

    def _log_root_mismatch(
        self,
        *,
        session_key: str,
        conversation_id: str | None,
        expected_root: str,
        reply_root: str,
    ) -> None:
        pair = (expected_root, reply_root)
        if pair in self._logged_root_mismatches:
            self._logged_root_mismatches.move_to_end(pair)
            self._logger.debug(
                "Ignored tasks.progress reply for a different root task in the same conversation. "
                "event=web_chat_live_progress_root_mismatch session_key=%s conversation_id=%s "
                "expected_root_task_id=%s reply_root_task_id=%s",
                session_key,
                conversation_id or "-",
                expected_root,
                reply_root,
            )
            return
        self._logged_root_mismatches[pair] = None
        while len(self._logged_root_mismatches) > _MAX_LOGGED_MISMATCHES:
            self._logged_root_mismatches.popitem(last=False)
        self._logger.info(
            "Ignored tasks.progress reply for a different root task in the same conversation. "
            "event=web_chat_live_progress_root_mismatch session_key=%s conversation_id=%s "
            "expected_root_task_id=%s reply_root_task_id=%s",
            session_key,
            conversation_id or "-",
            expected_root,
            reply_root,
        )

    def _remember_delegation_root(
        self, root_task_id: str, counts: tuple[int, int] | None
    ) -> None:
        if root_task_id in self._delegation_roots:
            existing = self._delegation_roots[root_task_id]
            # Never overwrite sticky tasks.progress counts with None.
            if counts is not None or existing is None:
                self._delegation_roots[root_task_id] = counts
            self._delegation_roots.move_to_end(root_task_id)
            return
        self._delegation_roots[root_task_id] = counts
        while len(self._delegation_roots) > _MAX_DELEGATION_ROOTS:
            self._delegation_roots.popitem(last=False)

    def _store_cache(
        self,
        key: tuple[str, str],
        root_task_id: str | None,
        snapshot: WebChatLiveProgressV1,
    ) -> None:
        if self._cache_ttl_seconds <= 0:
            return
        self._cache[key] = (self._monotonic(), root_task_id, snapshot)
        self._cache.move_to_end(key)
        while len(self._cache) > _MAX_CACHE_ENTRIES:
            self._cache.popitem(last=False)

    async def get_progress(
        self,
        *,
        session_key: str,
        owner_canonical_user_id: str,
    ) -> WebChatLiveProgressV1 | None:
        session = await asyncio.to_thread(
            self._sessions.resolve_session_reference, session_key
        )
        if (
            session is None
            or session.channel_name != DELIVERY_CHANNEL_WEBSITE
            or session.chat_id != WEB_CHAT_CHAT_ID
            or not self._authorizer.can_access(
                actor_canonical_user_id=owner_canonical_user_id,
                owner_canonical_user_id=session.owner_canonical_user_id,
                resource_type=RESOURCE_GATEWAY_SESSION,
                resource_id=session.session_key,
                action=PRIVATE_ACTION_READ,
                team_id=self._team_id,
            )
        ):
            return None

        running = await asyncio.to_thread(
            self._requests.get_running_request,
            session_key=session.session_key,
            conversation_id=session.conversation_id,
        )
        is_awaiting = False
        if running is None:
            # Only check awaiting-reply sessions when no running request row is found;
            # the async provider snapshots in-memory correlation ids on the event loop
            # and offloads only the store lookup (F3, C24).
            awaiting_keys = await self._awaiting_reply_session_keys()
            is_awaiting = session.session_key in awaiting_keys
        cache_key = (owner_canonical_user_id, session.session_key)
        if running is None and not is_awaiting:
            self._cache.pop(cache_key, None)
            return WebChatLiveProgressV1(
                active=False,
                session_key=session.session_key,
                conversation_id=session.conversation_id,
                top_level_task_id=None,
                stage=None,
                steps=(),
                delegated_total=0,
                delegated_responded=0,
                source="idle",
            )

        conversation_id = (
            (running.conversation_id if running is not None else None)
            or session.conversation_id
        )
        root_task_id = running.active_task_id if running is not None else None

        cached = self._cache.get(cache_key)
        if cached is not None:
            cached_at, cached_root, cached_snapshot = cached
            if (
                (self._monotonic() - cached_at) < self._cache_ttl_seconds
                and cached_root == root_task_id
            ):
                return cached_snapshot

        in_flight_key = (owner_canonical_user_id, session.session_key, root_task_id)
        existing_task = self._in_flight.get(in_flight_key)
        if existing_task is not None and not existing_task.done():
            return await asyncio.shield(existing_task)

        task = asyncio.create_task(
            self._fetch_active_progress(
                cache_key=cache_key,
                session_key=session.session_key,
                owner_canonical_user_id=owner_canonical_user_id,
                conversation_id=conversation_id,
                root_task_id=root_task_id,
            )
        )
        self._in_flight[in_flight_key] = task

        def _clear_in_flight(done_task: asyncio.Task[WebChatLiveProgressV1]) -> None:
            if self._in_flight.get(in_flight_key) is done_task:
                self._in_flight.pop(in_flight_key, None)
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    self._logger.debug(
                        "In-flight live progress task failed. "
                        "event=web_chat_live_progress_in_flight_failed session_key=%s error=%s",
                        session.session_key,
                        exc,
                    )

        task.add_done_callback(_clear_in_flight)
        return await asyncio.shield(task)

    async def _fetch_collector_progress(
        self,
        *,
        session_key: str,
        conversation_id: str | None,
        root_task_id: str | None,
    ) -> dict[str, Any] | None:
        # Always query the collector by running root_task_id, never conversation_id-only (C02).
        if not root_task_id or self._activity_source is None or not self._activity_source.enabled:
            return None
        try:
            payload = await self._activity_source.fetch_conversation_progress(
                top_level_task_id=root_task_id,
                conversation_id=conversation_id,
                limit=LIVE_PROGRESS_MAX_STEPS,
            )
        except Exception as exc:
            self._log_backend_failure(
                "collector",
                event="web_chat_live_progress_collector_unavailable",
                message="Activity collector conversation-progress lookup failed; falling back to tasks.progress.",
                session_key=session_key,
                conversation_id=conversation_id,
                root_task_id=root_task_id,
                error=exc,
            )
            return None
        if isinstance(payload, dict):
            self._log_backend_recovered(
                "collector",
                event="web_chat_live_progress_collector_recovered",
                message="Activity collector conversation-progress lookup recovered.",
                session_key=session_key,
                conversation_id=conversation_id,
                root_task_id=root_task_id,
            )
            return payload
        return None

    async def _fetch_active_progress(
        self,
        *,
        cache_key: tuple[str, str],
        session_key: str,
        owner_canonical_user_id: str,
        conversation_id: str | None,
        root_task_id: str | None,
    ) -> WebChatLiveProgressV1:
        collector_payload = await self._fetch_collector_progress(
            session_key=session_key,
            conversation_id=conversation_id,
            root_task_id=root_task_id,
        )

        collector_steps = (
            _parse_collector_steps(collector_payload.get("steps"))
            if collector_payload is not None
            else ()
        )
        collector_total = (
            max(0, int(collector_payload.get("delegated_total") or 0))
            if collector_payload is not None
            else 0
        )
        collector_responded = (
            min(
                collector_total,
                max(0, int(collector_payload.get("delegated_responded") or 0)),
            )
            if collector_payload is not None
            else 0
        )
        collector_stage = (
            _sanitize_text(collector_payload.get("stage"), max_chars=80) or None
            if collector_payload is not None
            else None
        )

        delegation_seen = collector_total > 0 or any(
            step.activity_type in _DELEGATION_ACTIVITY_TYPES for step in collector_steps
        )
        if root_task_id and delegation_seen:
            self._remember_delegation_root(root_task_id, None)

        # Call tasks.progress ONLY when collector is disabled/unavailable OR delegation
        # was seen for this root task (C03, C04).
        should_query_task_progress = bool(
            self._task_progress is not None
            and conversation_id
            and (
                collector_payload is None
                or (root_task_id is not None and root_task_id in self._delegation_roots)
            )
        )
        tp_reply: dict[str, Any] | None = None
        if should_query_task_progress and self._task_progress is not None and conversation_id:
            try:
                tp_result = await self._task_progress.query_conversation_progress(
                    session_key=session_key,
                    conversation_id=conversation_id,
                    owner_canonical_user_id=owner_canonical_user_id,
                )
            except Exception as exc:
                self._log_backend_failure(
                    "tasks_progress",
                    event="web_chat_live_progress_task_progress_unavailable",
                    message="tasks.progress lookup failed for Web Chat live progress.",
                    session_key=session_key,
                    conversation_id=conversation_id,
                    root_task_id=root_task_id,
                    error=f"{type(exc).__name__}: {exc}",
                )
                tp_reply = None
            else:
                tp_reply = tp_result.reply
                if tp_reply is None:
                    self._log_backend_failure(
                        "tasks_progress",
                        event="web_chat_live_progress_task_progress_unavailable",
                        message="tasks.progress lookup did not return an ok progress reply.",
                        session_key=session_key,
                        conversation_id=conversation_id,
                        root_task_id=root_task_id,
                        error=tp_result.failure_reason or "unavailable",
                    )
                else:
                    self._log_backend_recovered(
                        "tasks_progress",
                        event="web_chat_live_progress_task_progress_recovered",
                        message="tasks.progress lookup recovered for Web Chat live progress.",
                        session_key=session_key,
                        conversation_id=conversation_id,
                        root_task_id=root_task_id,
                    )

        # Ignore tasks.progress replies about another open root in the same conversation
        # (for example, a scheduled run posting into this thread or a winding-down stopped run) (C14).
        if tp_reply is not None and root_task_id:
            tp_root = str(tp_reply.get("root_task_id") or "").strip()
            if tp_root and tp_root != root_task_id:
                self._log_root_mismatch(
                    session_key=session_key,
                    conversation_id=conversation_id,
                    expected_root=root_task_id,
                    reply_root=tp_root,
                )
                tp_reply = None

        effective_root = root_task_id or (
            str(tp_reply.get("root_task_id") or "").strip() or None
            if tp_reply is not None
            else None
        )
        tp_active_counts: tuple[int, int] | None = None
        if tp_reply is not None and str(tp_reply.get("state") or "") == "active":
            tp_active_counts = _count_tasks_progress_children(tp_reply)
            if effective_root and (
                tp_active_counts[0] > 0 or effective_root in self._delegation_roots
            ):
                self._remember_delegation_root(effective_root, tp_active_counts)

        # Sticky delegation counts (C03): once tasks.progress has answered for this root,
        # a transient tasks.progress failure keeps the last authoritative counts instead
        # of flipping back to collector counts.
        sticky_counts = (
            self._delegation_roots.get(effective_root) if effective_root else None
        )
        if tp_active_counts is not None:
            delegated_total, delegated_responded = tp_active_counts
        elif sticky_counts is not None:
            delegated_total, delegated_responded = sticky_counts
        elif collector_payload is not None:
            delegated_total, delegated_responded = collector_total, collector_responded
        else:
            delegated_total, delegated_responded = 0, 0

        source: Literal["activity_collector", "tasks_progress", "merged", "unavailable"]
        if collector_payload is not None and tp_reply is not None:
            source = "merged"
            steps = collector_steps or _fallback_steps_from_task_progress(
                tp_reply, root_task_id=effective_root
            )
            stage = collector_stage or (
                _sanitize_text(tp_reply.get("root_state"), max_chars=80) or None
            )
        elif collector_payload is not None:
            source = "activity_collector"
            steps = collector_steps
            stage = collector_stage
        elif tp_reply is not None:
            source = "tasks_progress"
            steps = _fallback_steps_from_task_progress(
                tp_reply, root_task_id=effective_root
            )
            stage = _sanitize_text(tp_reply.get("root_state"), max_chars=80) or None
        else:
            source = "unavailable"
            steps = ()
            stage = None

        snapshot = WebChatLiveProgressV1(
            active=True,
            session_key=session_key,
            conversation_id=conversation_id,
            top_level_task_id=effective_root,
            stage=stage,
            steps=steps,
            delegated_total=delegated_total,
            delegated_responded=min(delegated_responded, delegated_total),
            source=source,
        )
        self._store_cache(cache_key, root_task_id, snapshot)
        return snapshot


__all__ = [
    "GatewayTaskProgressQuery",
    "LIVE_PROGRESS_DEFAULT_CACHE_TTL_SECONDS",
    "LIVE_PROGRESS_MAX_STEPS",
    "WebChatLiveProgressService",
]
