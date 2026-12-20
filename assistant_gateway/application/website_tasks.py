"""Typed browser task controls: an agent's queue and finished tasks, through the team services.

The Tasks page lists one agent's queue or the person's finished tasks and removes or
purges queued tasks. The gateway sends ``tasks.list``, ``tasks.list_finished``,
``tasks.remove`` and ``tasks.purge`` to the team services, which pass them on to the host
running the agent with the gateway's command token unchanged (README "Relays to an agent's
host"); the agent answers with today's task controls (``custom_agents.relayed_task_controls``).
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
import logging
import threading
import time
from typing import Any, Literal

from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.application.web_chat_threads import (
    ThreadClaim,
    ThreadCoordination,
    ThreadWaitingFor,
    WebChatThread,
)
from assistant_gateway.application.website_application import (
    WebTaskClaimV1,
    WebTaskControlRequestV1,
    WebTaskControlResultV1,
    WebTaskListRequestV1,
    WebTaskListV1,
    WebTaskV1,
    WebTaskWaitingForV1,
)
from custom_messages.contracts.common_v1 import contract_sha256

LOGGER = logging.getLogger(__name__)
REMOVAL_REASON = "Task removal requested in Settings by its authenticated owner."
QUEUE_CHANGED_TEXT = "The task queue changed. Refresh and review it before removing tasks."
_PAGE_LIMIT = 20
_INVENTORY_PAGE_LIMIT = 100
_MAX_INVENTORY_PAGES = 5
COORDINATION_CACHE_TTL_SECONDS = 4.0
COORDINATION_CACHE_MAX_PEOPLE = 256
COORDINATION_REFRESH_TIMEOUT_SECONDS = 2.0
COORDINATION_FAILURE_LOG_SECONDS = 60.0


def _person(request: WebTaskListRequestV1 | WebTaskControlRequestV1) -> str:
    person = str(request.context.canonical_user_id or "").strip()
    if not person:
        raise PermissionError("Sign in to see your tasks.")
    return person


def _refusal(reply: dict[str, Any], fallback: str) -> RuntimeError:
    return RuntimeError(str(reply.get("message") or fallback))


async def _page(team: GatewayTeamCommandService, kind: str, body: dict[str, Any], person: str) -> dict[str, Any]:
    reply = await team.request(kind, body, person_id=person)
    if reply.get("outcome") != "ok":
        raise _refusal(reply, "Tasks could not be loaded.")
    tasks = list(reply["tasks"])
    while len(tasks) < body["limit"] and reply.get("next_offset") is not None:
        offset = reply["next_offset"]
        if offset != body["offset"] + len(tasks):
            raise RuntimeError("The task page did not advance. Refresh and try again.")
        following = await team.request(kind, {**body, "offset": offset, "limit": body["limit"] - len(tasks)}, person_id=person)
        if following.get("outcome") != "ok":
            raise _refusal(following, "Tasks could not be loaded.")
        if kind == "tasks.list" and following["queue_digest"] != reply["queue_digest"]:
            raise RuntimeError(QUEUE_CHANGED_TEXT)
        if not following["tasks"]:
            raise RuntimeError("The task page did not advance. Refresh and try again.")
        tasks.extend(following["tasks"])
        reply = {**following, "tasks": tasks}
    return {**reply, "tasks": tasks}


def parse_root_coordination(root: Mapping[str, Any]) -> ThreadCoordination | None:
    """Parse ``waiting_for`` and ``claims`` from one ``tasks.inventory.reply`` root entry (§7.8)."""

    waiting_for: ThreadWaitingFor | None = None
    raw_wait = root.get("waiting_for")
    if isinstance(raw_wait, Mapping):
        raw_on = raw_wait.get("on")
        ends_by = str(raw_wait.get("ends_by") or "").strip()
        if isinstance(raw_on, Mapping) and ends_by:
            target_type = str(raw_on.get("type") or "").strip()
            if target_type == "request":
                waiting_for = ThreadWaitingFor(
                    type="request",
                    ends_by=ends_by,
                    title=str(raw_on.get("title") or "").strip() or None,
                    root_task_id=str(raw_on.get("root_task_id") or "").strip() or None,
                )
            elif target_type == "resource":
                waiting_for = ThreadWaitingFor(
                    type="resource",
                    ends_by=ends_by,
                    resource=str(raw_on.get("resource") or "").strip() or None,
                )

    parsed_claims: list[ThreadClaim] = []
    raw_claims = root.get("claims")
    if isinstance(raw_claims, list):
        for item in raw_claims:
            if not isinstance(item, Mapping):
                continue
            claim_id = str(item.get("claim_id") or "").strip()
            ends_at = str(item.get("ends_at") or "").strip()
            if not claim_id or not ends_at:
                continue
            raw_res = item.get("resources")
            resources = tuple(str(r).strip() for r in raw_res if str(r or "").strip()) if isinstance(raw_res, list) else ()
            parsed_claims.append(
                ThreadClaim(
                    claim_id=claim_id,
                    resources=resources,
                    ends_at=ends_at,
                    extensions_left=max(0, int(item.get("extensions_left") or 0)),
                    reason=str(item.get("reason") or "").strip(),
                )
            )

    claims_total = max(len(parsed_claims), int(root.get("claims_total") or 0))
    if waiting_for is None and not parsed_claims:
        return None
    return ThreadCoordination(
        waiting_for=waiting_for,
        claims=tuple(parsed_claims),
        claims_total=claims_total,
    )


def web_task_claims(coordination: ThreadCoordination | None) -> tuple[WebTaskClaimV1, ...]:
    """Convert ``ThreadCoordination`` claims to ``WebTaskClaimV1`` models (C62)."""

    if coordination is None:
        return ()
    return tuple(
        WebTaskClaimV1(
            claim_id=claim.claim_id,
            resources=claim.resources,
            ends_at=claim.ends_at,
            extensions_left=claim.extensions_left,
            reason=claim.reason,
        )
        for claim in coordination.claims
    )


def web_task_waiting_for(coordination: ThreadCoordination | None) -> WebTaskWaitingForV1 | None:
    """Convert ``ThreadCoordination.waiting_for`` to a ``WebTaskWaitingForV1`` model (C62)."""

    if coordination is None or coordination.waiting_for is None:
        return None
    wf = coordination.waiting_for
    target_type: Literal["request", "resource"]
    if wf.type == "request":
        target_type = "request"
    elif wf.type == "resource":
        target_type = "resource"
    else:
        return None
    return WebTaskWaitingForV1(
        type=target_type,
        ends_by=wf.ends_by,
        title=wf.title,
        root_task_id=wf.root_task_id,
        resource=wf.resource,
    )


async def fetch_inventory_coordination(
    team: GatewayTeamCommandService,
    *,
    person_id: str,
    target_root_ids: set[str] | None = None,
) -> tuple[dict[str, ThreadCoordination], dict[str, ThreadCoordination]]:
    """Read live ``waiting_for`` and ``claims`` per request from ``tasks.inventory`` (§7.8)."""

    by_root: dict[str, ThreadCoordination] = {}
    by_conversation: dict[str, ThreadCoordination] = {}
    seen_roots: set[str] = set()
    offset = 0
    for _ in range(_MAX_INVENTORY_PAGES):
        reply = await team.request(
            "tasks.inventory",
            {
                "offset": offset,
                "limit": _INVENTORY_PAGE_LIMIT,
                "child_offset": 0,
                "child_limit": 1,
            },
            person_id=person_id,
        )
        if not isinstance(reply, Mapping) or reply.get("outcome") != "ok":
            break
        roots = reply.get("roots") or ()
        if not roots:
            break
        for root in roots:
            if not isinstance(root, Mapping):
                continue
            root_id = str(root.get("root_task_id") or "").strip()
            if not root_id:
                continue
            seen_roots.add(root_id)
            coord = parse_root_coordination(root)
            if coord is None:
                continue
            by_root[root_id] = coord
            conv_id = str(root.get("conversation_id") or "").strip()
            if conv_id and conv_id not in by_conversation:
                by_conversation[conv_id] = coord
        if target_root_ids is not None and target_root_ids.issubset(seen_roots):
            break
        next_offset = reply.get("next_offset")
        if next_offset is None or int(next_offset) <= offset:
            break
        offset = int(next_offset)
    return by_root, by_conversation


class ThreadCoordinationCache:
    """Short-TTL per-person cache of ``tasks.inventory`` coordination state for Web Chat thread rows (§7.8).

    Synchronous thread-list reads consult this cache in memory (zero DB or network I/O).
    Async HTTP handlers call ``refresh_if_stale`` on the event loop only when the person
    actually has an open/running thread and the cached snapshot is older than the TTL.
    """

    def __init__(
        self,
        team_commands: GatewayTeamCommandService,
        *,
        ttl_seconds: float = COORDINATION_CACHE_TTL_SECONDS,
        timeout_seconds: float = COORDINATION_REFRESH_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        logger: logging.Logger | None = None,
    ) -> None:
        self._team_commands = team_commands
        self._ttl_seconds = max(0.1, float(ttl_seconds))
        self._timeout_seconds = max(0.2, float(timeout_seconds))
        self._clock = clock
        self._logger = logger or LOGGER
        self._lock = threading.Lock()
        self._entries: OrderedDict[
            str,
            tuple[float, dict[str, ThreadCoordination], dict[str, ThreadCoordination]],
        ] = OrderedDict()
        # Cooldown timestamp after a failed/timed-out refresh so failing team services never stall
        # or hammer every subsequent 2-second poll (C60).
        self._last_failed_at: OrderedDict[str, float] = OrderedDict()
        self._inflight: dict[str, asyncio.Task[None]] = {}
        self._failure_logged_at: dict[str, float] = {}

    def is_stale(self, person_id: str) -> bool:
        now = self._clock()
        with self._lock:
            failed_at = self._last_failed_at.get(person_id)
            if failed_at is not None and (now - failed_at) < self._ttl_seconds:
                return False
            entry = self._entries.get(person_id)
            if entry is None:
                return True
            return (now - entry[0]) >= self._ttl_seconds

    def lookup(
        self,
        person_id: str,
        threads: Sequence[WebChatThread],
    ) -> dict[str, ThreadCoordination]:
        """Match cached ``tasks.inventory`` coordination entries to ``threads`` (0ms in-memory)."""

        with self._lock:
            entry = self._entries.get(person_id)
            if entry is None:
                return {}
            _ts, by_root, by_conv = entry
            if not by_root and not by_conv:
                return {}
            by_root_copy = dict(by_root)
            by_conv_copy = dict(by_conv)

        matched: dict[str, ThreadCoordination] = {}
        for thread in threads:
            coord: ThreadCoordination | None = None
            if thread.running_task_id:
                coord = by_root_copy.get(thread.running_task_id)
            if coord is None and thread.has_open_request and thread.conversation_id:
                coord = by_conv_copy.get(thread.conversation_id)
            if coord is not None:
                matched[thread.session_key] = coord
        return matched

    def schedule_refresh_if_stale(self, person_id: str, *, has_active: bool) -> asyncio.Task[None] | None:
        """Start a deduplicated background refresh when stale and active without blocking the caller (C60)."""

        if not person_id or not has_active:
            return None
        if not self.is_stale(person_id):
            return None
        task = self._inflight.get(person_id)
        if task is None or task.done():
            task = asyncio.create_task(self._refresh(person_id))
            self._inflight[person_id] = task
        return task

    async def refresh_if_stale(self, person_id: str, *, has_active: bool) -> None:
        """Await one deduplicated refresh when stale and active (bounded by cooldown on failure, C60)."""

        task = self.schedule_refresh_if_stale(person_id, has_active=has_active)
        if task is None:
            return
        try:
            await asyncio.shield(task)
        except Exception as exc:
            LOGGER.debug("Background website tasks refresh failed for person=%s: %s", person_id, exc)

    async def _refresh(self, person_id: str) -> None:
        try:
            by_root, by_conv = await asyncio.wait_for(
                fetch_inventory_coordination(self._team_commands, person_id=person_id),
                timeout=self._timeout_seconds,
            )
            now = self._clock()
            with self._lock:
                self._last_failed_at.pop(person_id, None)
                self._entries[person_id] = (now, by_root, by_conv)
                self._entries.move_to_end(person_id)
                while len(self._entries) > COORDINATION_CACHE_MAX_PEOPLE:
                    self._entries.popitem(last=False)
        except Exception:
            now = self._clock()
            with self._lock:
                self._last_failed_at[person_id] = now
                self._last_failed_at.move_to_end(person_id)
                while len(self._last_failed_at) > COORDINATION_CACHE_MAX_PEOPLE:
                    self._last_failed_at.popitem(last=False)
            self._log_failure(person_id)
        finally:
            current = self._inflight.get(person_id)
            if current is asyncio.current_task():
                self._inflight.pop(person_id, None)

    def _log_failure(self, person_id: str) -> None:
        now = self._clock()
        last = self._failure_logged_at.get(person_id)
        if last is not None and (now - last) < COORDINATION_FAILURE_LOG_SECONDS:
            return
        self._failure_logged_at[person_id] = now
        self._logger.warning(
            "Could not refresh thread coordination state from tasks.inventory; "
            "rows keep their last known status. event=web_chat_thread_coordination_unreadable person_id=%s",
            person_id,
            exc_info=True,
        )


async def list_tasks(team: GatewayTeamCommandService, request: WebTaskListRequestV1) -> WebTaskListV1:
    body: dict[str, Any] = {"agent": request.agent_id, "offset": request.offset, "limit": min(request.limit, _PAGE_LIMIT)}
    person = _person(request)
    if request.view == "finished":
        reply = await _page(team, "tasks.list_finished", {**body, "limit": min(body["limit"], 10)}, person)
        if reply.get("outcome") != "ok":
            raise _refusal(reply, "Tasks could not be loaded.")
        tasks = tuple(
            WebTaskV1(
                root_task_id=row["task_id"], state=row["state"], problem_statement=row.get("problem_statement", ""),
                is_current=False, latest_activity_at=row.get("finished_at"), answer=row.get("answer", ""),
                owner_agent_id=row.get("owner_agent_id"), owner_agent_name=row.get("owner_agent_name"),
            )
            for row in reply["tasks"]
        )
        return WebTaskListV1(tasks=tasks, total=reply["total"], queued_count=0, current_count=0,
                             inventory_digest=contract_sha256({"finished_tasks": reply["tasks"]}))
    reply = await _page(team, "tasks.list", body, person)
    if reply.get("outcome") != "ok":
        raise _refusal(reply, "Tasks could not be loaded.")

    coordination_by_root: dict[str, ThreadCoordination] = {}
    task_ids = {str(row["task_id"]) for row in reply["tasks"] if row.get("task_id")}
    if task_ids:
        try:
            coordination_by_root, _ = await asyncio.wait_for(
                fetch_inventory_coordination(
                    team, person_id=person, target_root_ids=task_ids
                ),
                timeout=COORDINATION_REFRESH_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "Could not enrich active tasks with tasks.inventory coordination details. "
                "event=website_tasks_inventory_enrichment_failed person_id=%s agent_id=%s error=%s",
                person,
                request.agent_id,
                exc,
            )

    return WebTaskListV1(
        tasks=tuple(
            WebTaskV1(
                root_task_id=row["task_id"],
                state=row["state"],
                problem_statement=row.get("problem_statement", ""),
                is_current=row["is_current"],
                is_parallel=bool(row.get("is_parallel", False)),
                queue_position=row.get("queue_position"),
                latest_activity_at=row.get("last_updated_at"),
                latest_activity=row.get("latest_activity"),
                blocker=(row.get("blocker") or {}).get("text"),
                claims=web_task_claims(coordination_by_root.get(row["task_id"])),
                claims_total=(
                    coordination_by_root[row["task_id"]].claims_total
                    if row["task_id"] in coordination_by_root
                    else 0
                ),
                waiting_for=web_task_waiting_for(coordination_by_root.get(row["task_id"])),
            )
            for row in reply["tasks"]
        ),
        total=reply["total"],
        queued_count=reply["queued_count"],
        current_count=reply["current_count"],
        inventory_digest=reply["queue_digest"],
    )


async def control_tasks(team: GatewayTeamCommandService, request: WebTaskControlRequestV1) -> WebTaskControlResultV1:
    if request.action == "remove" and not request.task_id:
        raise ValueError("Choose a task to remove.")
    if not request.inventory_digest:
        return WebTaskControlResultV1(success=False, message=QUEUE_CHANGED_TEXT, cancellation_receipts=())
    body: dict[str, Any] = {"agent": request.agent_id, "seen_queue_digest": request.inventory_digest,
                            "reason": REMOVAL_REASON}
    if request.action == "remove":
        body["task_id"] = request.task_id
    kind = "tasks.remove" if request.action == "remove" else "tasks.purge"
    reply = await team.request(kind, body, person_id=_person(request))
    outcome = reply.get("outcome")
    if outcome == "queue_changed":
        return WebTaskControlResultV1(success=False, message=QUEUE_CHANGED_TEXT, cancellation_receipts=())
    if outcome != "ok":
        return WebTaskControlResultV1(success=False, message=str(reply.get("message") or "The tasks were not removed."),
                                      cancellation_receipts=())
    receipts = tuple(
        {"root_task_id": receipt["root_task_id"], "confirmed": receipt["state"] == "confirmed",
         "cancelled_task_count": receipt["cancelled_task_count"], "stop_signals_sent": receipt["stop_signals_sent"],
         "unconfirmed_worker_count": receipt["unconfirmed_worker_count"], "message": ""}
        for receipt in reply["receipts"]
    )
    confirmed = bool(reply["all_confirmed"])
    return WebTaskControlResultV1(success=confirmed, message=_removal_message(confirmed, int(reply["removed"])),
                                  cancellation_receipts=receipts)


def _removal_message(confirmed: bool, removed: int) -> str:
    """The agent's own words for a removal (``runtime_task_controls._cancellation_message``)."""

    if not confirmed:
        return "Some cancellations could not be confirmed. Refresh and inspect the results."
    if not removed:
        return "No queued tasks were removed. Current work was preserved."
    noun = "task" if removed == 1 else "tasks"
    return f"Removed {removed} {noun}. Cancellation history is retained; recurring schedules are unchanged."
