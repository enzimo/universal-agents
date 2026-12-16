"""Turn-start count line (§7.2), 2-minute claim-expiry reminder (§7.4), and exception-only
``task.result.coordination`` summaries (§7.9) for shared-work coordination (A3, CP12–CP13).

- **Count line (§7.2, §7.9):** one pinned line when the turn's verified person has other open
  requests (or, for the lead, when workers in this request are waiting for another request).
  Backed by a 60-second per-process cache per ``(team_id, person_id, request_id)``. System work
  and work for nobody always get an empty count line (§7.7).
- **2-minute expiry reminder (§7.4):** once per claim period, when an active claim held by THIS
  task (``task_id``, C50) has ``0 < (ends_at - now) <= 120s``, emits one reminder line naming the
  resources, UTC end time, and remaining extensions (tracked directly as ``extensions_left``, C49).
- **Exception-only ``task.result.coordination`` (§7.9):** builds the frozen wire ``coordination``
  array on delegated worker results ONLY when an exception occurred (waited for resource/request,
  wait refused, write refused, claim ran out after last extension, or note left), reconstructed
  solely from durable ``execution_history`` (C51). Ordinary claims that start and end cleanly add
  nothing.
- **Concurrency (C52):** async callers (``refresh_shared_work_count_cache`` and
  ``build_shared_work_context_for_agent_async``) read ``task_info`` through
  ``manager.operations_runtime.run`` and run storage queries in ``asyncio.to_thread`` so neither
  task state nor DB I/O blocks the event loop.
"""

from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import partial
from typing import Any, Optional

from custom_agents.agent_liveness import parse_utc
from custom_agents.agent_requests import ask_team
from custom_agents.change_writers import (
    resolve_coordination_root_task_id,
    verified_work_for_meta,
)
from custom_agents.shared_work_text import SHARED_WORK_WAIT_ENDED_EVENT
from custom_agents.task_authority import extract_authority_token_from_meta, match_root_task_authority
from custom_messages.enums import TaskHistoryImportance, TaskHistoryType
from id_generation import new_id
from ua_kernel.storage_backends import STORAGE_BACKEND_POSTGRES, STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings
from storage.coordination_repository import (
    CLAIM_MAX_EXTENSIONS,
    WORK_CLAIM_RESOURCES_TABLE,
    WORK_CLAIMS_TABLE,
    ClaimState,
    PersonWorkCount,
    count_person_work,
    format_storage_utc,
)
from storage.postgres_connection import connect_postgres
from storage.sql_dialect import POSTGRES, SQLITE, SqlDialect
from storage.sqlite_connection import connect_sqlite

logger = logging.getLogger(__name__)

SHARED_WORK_COUNT_CACHE_TTL_SECONDS = 60.0
CLAIM_EXPIRY_REMINDER_WINDOW_SECONDS = 120.0
MAX_COORDINATION_ITEMS_PER_EVENT = 8

COORDINATION_EXCEPTION_EVENT = "shared_work_coordination_exception"
SHARED_WORK_CLAIM_TRACKED_EVENT = "shared_work_claim_tracked"
SUBTASK_COORDINATION_SUMMARY_EVENT = "subtask_coordination_summary"

_MAX_CACHE_ENTRIES = 512
_MAX_REMINDED_ENTRIES = 512
_CONTROL_WS_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f]+")

_VALID_WAIT_REFUSAL_REASONS_RESOURCE = frozenset({"own_request", "loop", "holds_claim"})
_VALID_WAIT_REFUSAL_REASONS_REQUEST = frozenset({"own_request", "loop"})


@dataclass(frozen=True)
class SharedWorkContext:
    """Rendered turn-start shared-work context plus optional post-assembly commit callback."""

    text: str = ""
    commit: Optional[Callable[[], None]] = None


@dataclass(frozen=True)
class TrackedClaim:
    """Active or ended claim tracked for expiry reminders (§7.4) and ``claim_ran_out`` (§7.9).

    Stores ``extensions_left`` directly to match the frozen wire ``coordination_claim`` schema (C49).
    """

    claim_id: str
    resources: tuple[str, ...]
    ends_at: datetime
    extensions_left: int
    released: bool = False


@dataclass(frozen=True)
class _CountCacheEntry:
    counts: PersonWorkCount
    fetched_monotonic: float


_COUNT_CACHE_LOCK = threading.Lock()
_COUNT_CACHE: OrderedDict[tuple[str, str, str], _CountCacheEntry] = OrderedDict()


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def clamp_extensions_left(value: Any, *, default: int = CLAIM_MAX_EXTENSIONS) -> int:
    """Clamp wire ``extensions_left`` to ``0..CLAIM_MAX_EXTENSIONS`` (C49)."""

    if isinstance(value, int) and not isinstance(value, bool):
        return max(0, min(CLAIM_MAX_EXTENSIONS, value))
    return max(0, min(CLAIM_MAX_EXTENSIONS, default))


def clear_shared_work_count_cache() -> None:
    """Clear the process-wide 60-second count cache (tests / explicit reset)."""

    with _COUNT_CACHE_LOCK:
        _COUNT_CACHE.clear()


def _cache_get(
    key: tuple[str, str, str],
    *,
    monotonic_now: float,
    ttl_seconds: float = SHARED_WORK_COUNT_CACHE_TTL_SECONDS,
) -> Optional[PersonWorkCount]:
    with _COUNT_CACHE_LOCK:
        entry = _COUNT_CACHE.get(key)
        if entry is None:
            return None
        if (monotonic_now - entry.fetched_monotonic) >= ttl_seconds:
            _COUNT_CACHE.pop(key, None)
            return None
        _COUNT_CACHE.move_to_end(key)
        return entry.counts


def _cache_put(key: tuple[str, str, str], counts: PersonWorkCount, *, monotonic_now: float) -> None:
    with _COUNT_CACHE_LOCK:
        _COUNT_CACHE[key] = _CountCacheEntry(counts=counts, fetched_monotonic=monotonic_now)
        _COUNT_CACHE.move_to_end(key)
        while len(_COUNT_CACHE) > _MAX_CACHE_ENTRIES:
            _COUNT_CACHE.popitem(last=False)


def _dialect_for(settings: StorageSettings) -> SqlDialect:
    return POSTGRES if settings.backend == STORAGE_BACKEND_POSTGRES else SQLITE


def _connect(settings: StorageSettings) -> Any:
    if settings.backend == STORAGE_BACKEND_POSTGRES and settings.postgres_dsn:
        return connect_postgres(settings.postgres_dsn)
    if settings.backend == STORAGE_BACKEND_SQLITE and settings.sqlite_path:
        return connect_sqlite(settings.sqlite_path, logger=logger)
    return None


def _is_missing_table_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return "no such table" in text or "does not exist" in text or "no such column" in text


def _read_counts_from_storage(
    storage_settings: Optional[StorageSettings],
    *,
    team_id: str,
    person_id: str,
    request_id: str,
    now: datetime,
) -> Optional[PersonWorkCount]:
    if not storage_settings or not team_id or not person_id:
        return None
    if storage_settings.backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        return None
    if storage_settings.backend == STORAGE_BACKEND_SQLITE and not storage_settings.sqlite_path:
        return None
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES and not storage_settings.postgres_dsn:
        return None
    dialect = _dialect_for(storage_settings)
    try:
        with _connect(storage_settings) as conn:
            return count_person_work(
                conn,
                dialect,
                team_id=team_id,
                person_id=person_id,
                exclude_request_id=request_id,
                now=now,
            )
    except Exception as exc:  # noqa: BLE001
        if _is_missing_table_error(exc):
            return None
        logger.warning(
            "Could not read shared-work person count from storage. "
            "event=shared_work_count_read_failed team_id=%s request_id=%s",
            team_id,
            request_id,
            exc_info=True,
        )
        return None


def _read_active_claims_from_storage(
    storage_settings: Optional[StorageSettings],
    *,
    team_id: str,
    request_id: str,
    task_id: str,
    now: datetime,
) -> list[TrackedClaim]:
    """Read active claims held by THIS specific task (``task_id``) from local storage (C50).

    Never returns claims taken by other tasks in the same request, so a worker or lead is only
    reminded about claims it actually holds (§7.4).
    """

    if not storage_settings or not team_id or not task_id:
        return []
    if storage_settings.backend not in (STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_POSTGRES):
        return []
    if storage_settings.backend == STORAGE_BACKEND_SQLITE and not storage_settings.sqlite_path:
        return []
    if storage_settings.backend == STORAGE_BACKEND_POSTGRES and not storage_settings.postgres_dsn:
        return []
    dialect = _dialect_for(storage_settings)
    p = dialect.bind
    now_iso = format_storage_utc(now)
    try:
        with _connect(storage_settings) as conn:
            if request_id:
                rows = conn.execute(
                    f"""
                    SELECT claim_id, ends_at_utc, extensions_used
                    FROM {WORK_CLAIMS_TABLE}
                    WHERE team_id = {p} AND task_id = {p} AND request_id = {p}
                      AND state = {p} AND ends_at_utc > {p}
                    ORDER BY ends_at_utc ASC, claim_id ASC
                    """,
                    (team_id, task_id, request_id, ClaimState.ACTIVE.value, now_iso),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT claim_id, ends_at_utc, extensions_used
                    FROM {WORK_CLAIMS_TABLE}
                    WHERE team_id = {p} AND task_id = {p} AND state = {p} AND ends_at_utc > {p}
                    ORDER BY ends_at_utc ASC, claim_id ASC
                    """,
                    (team_id, task_id, ClaimState.ACTIVE.value, now_iso),
                ).fetchall()
            result: list[TrackedClaim] = []
            for row in rows:
                claim_id = str(row[0])
                ends_at = parse_utc(row[1])
                if ends_at is None:
                    continue
                res_rows = conn.execute(
                    f"""
                    SELECT resource_key FROM {WORK_CLAIM_RESOURCES_TABLE}
                    WHERE team_id = {p} AND claim_id = {p}
                    ORDER BY resource_key ASC
                    """,
                    (team_id, claim_id),
                ).fetchall()
                resources = tuple(str(r[0]) for r in res_rows if r and r[0])
                used = max(0, int(row[2] or 0))
                result.append(
                    TrackedClaim(
                        claim_id=claim_id,
                        resources=resources,
                        ends_at=ends_at,
                        extensions_left=clamp_extensions_left(CLAIM_MAX_EXTENSIONS - used),
                        released=False,
                    )
                )
            return result
    except Exception as exc:  # noqa: BLE001
        if _is_missing_table_error(exc):
            return []
        logger.warning(
            "Could not inspect active claims for expiry reminder. "
            "event=shared_work_claim_reminder_read_failed team_id=%s task_id=%s",
            team_id,
            task_id,
            exc_info=True,
        )
        return []


def _resolve_turn_identity(agent: Any, meta: Any, *, task_id: str = "") -> tuple[str, str, str, str]:
    """Return ``(team_id, person_id, request_id, active_task_id)`` from verified context only."""

    if agent is None or meta is None:
        return "", "", "", ""
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if not team_id:
        return "", "", "", ""
    resolved_root = resolve_coordination_root_task_id(agent, task_id=task_id or None)
    work = verified_work_for_meta(agent, meta, root_task_id=resolved_root)
    person_id = str(work.person_id or "").strip()
    request_id = str(work.coordination_id or work.request_id or work.work_id or "").strip()
    active_tid = str(task_id or "").strip() or resolved_root
    return team_id, person_id, request_id, active_tid


async def refresh_shared_work_count_cache(
    agent: Any,
    meta: Any,
    task_id: Optional[str] = "",
    *,
    now: Optional[datetime] = None,
    monotonic_now: Optional[float] = None,
    ttl_seconds: float = SHARED_WORK_COUNT_CACHE_TTL_SECONDS,
) -> Optional[PersonWorkCount]:
    """Ensure the 60s count cache has a fresh entry without blocking the event loop (C52)."""

    team_id, person_id, request_id, active_tid = _resolve_turn_identity(agent, meta, task_id=task_id or "")
    if not team_id or not person_id:
        return None
    mono = time.monotonic() if monotonic_now is None else float(monotonic_now)
    cache_key = (team_id, person_id, request_id)
    cached = _cache_get(cache_key, monotonic_now=mono, ttl_seconds=ttl_seconds)
    if cached is not None:
        return cached

    moment = (now or utc_now()).astimezone(timezone.utc)
    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)
    if isinstance(settings, StorageSettings):
        local_counts = await asyncio.to_thread(
            _read_counts_from_storage,
            settings,
            team_id=team_id,
            person_id=person_id,
            request_id=request_id,
            now=moment,
        )
        if local_counts is not None:
            _cache_put(cache_key, local_counts, monotonic_now=mono)
            return local_counts

    # Remote worker (no local coordination DB): ask svc.team once per 60s window.
    if not active_tid:
        return None
    has_team_transport = (
        getattr(agent, "_protocol1_work_bridge", None) is not None
        or getattr(agent, "_team_client", None) is not None
    )
    if not has_team_transport:
        return None
    token = extract_authority_token_from_meta(meta, allow_schedule_permit=False)
    root_id = resolve_coordination_root_task_id(agent, task_id=active_tid)
    matched = match_root_task_authority(token, expected_root_task_id=root_id or active_tid)
    if matched is None:
        return None
    try:
        reply = await ask_team(
            agent,
            "shared_work.count",
            {"task_id": active_tid},
            authority=matched,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "shared_work.count refresh failed; leaving count line empty for this turn. "
            "event=shared_work_count_rpc_failed team_id=%s task_id=%s error=%s",
            team_id,
            active_tid,
            exc,
        )
        return None
    if not isinstance(reply, Mapping) or reply.get("outcome") != "ok":
        return None
    counts = PersonWorkCount(
        other_requests=max(0, int(reply.get("other_requests") or 0)),
        scheduled_runs=max(0, int(reply.get("scheduled_runs") or 0)),
        holding_claims=max(0, int(reply.get("holding_claims") or 0)),
        waiting_in_this_request=max(0, int(reply.get("waiting_in_this_request") or 0)),
    )
    _cache_put(cache_key, counts, monotonic_now=mono)
    return counts


def render_shared_work_count_line(counts: PersonWorkCount, *, is_team_lead: bool) -> str:
    """Render the §7.2 / §7.9 single pinned count line, or ``""`` when all is quiet."""

    parts: list[str] = []
    if counts.other_requests > 0:
        req_phrase = "1 request" if counts.other_requests == 1 else f"{counts.other_requests} requests"
        details: list[str] = []
        if counts.scheduled_runs > 0:
            details.append(
                "1 is a scheduled run"
                if counts.scheduled_runs == 1
                else f"{counts.scheduled_runs} are scheduled runs"
            )
        if counts.holding_claims > 0:
            details.append(
                "1 holds claims"
                if counts.holding_claims == 1
                else f"{counts.holding_claims} hold claims"
            )
        detail_suffix = f" ({'; '.join(details)})" if details else ""
        parts.append(
            f"Other work for this person is running now: {req_phrase}{detail_suffix}. "
            'Before changing shared files or records, check them with `shared_work(action="check")`.'
        )
    if is_team_lead and counts.waiting_in_this_request > 0:
        if counts.waiting_in_this_request == 1:
            parts.append("1 of this request's workers is waiting for another request.")
        else:
            parts.append(
                f"{counts.waiting_in_this_request} of this request's workers are waiting for another request."
            )
    return " ".join(parts)


# -- 2-minute claim-expiry reminder (§7.4) & durable claim lifecycle tracking ----------------


def _reminded_claims_set(agent: Any) -> OrderedDict[tuple[str, str], None]:
    reminded: OrderedDict[tuple[str, str], None] | None = getattr(
        agent, "_shared_work_reminded_claims", None
    )
    if reminded is None:
        reminded = OrderedDict()
        agent._shared_work_reminded_claims = reminded
    return reminded


def _append_task_history_sync(
    agent: Any,
    *,
    task_id: str,
    summary: str,
    details: dict[str, Any],
    kind_label: str,
) -> None:
    tm = getattr(agent, "task_manager", None)
    if tm is None or not task_id or not hasattr(tm, "append_history_entry"):
        return
    ops = getattr(tm, "operations_runtime", None)
    try:
        if ops is not None and hasattr(ops, "run_sync"):
            ops.run_sync(
                partial(
                    tm.append_history_entry,
                    task_id,
                    summary,
                    entry_type=TaskHistoryType.TASK_EVENT,
                    importance=TaskHistoryImportance.LOW,
                    details=details,
                )
            )
        else:
            tm.append_history_entry(
                task_id,
                summary,
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.LOW,
                details=details,
            )
    except Exception:  # noqa: BLE001
        logger.warning(
            "Failed to persist shared-work tracking entry in task history. "
            "event=shared_work_history_append_failed task_id=%s kind=%s",
            task_id,
            kind_label,
            exc_info=True,
        )


async def _append_task_history_async(
    agent: Any,
    *,
    task_id: str,
    summary: str,
    details: dict[str, Any],
    kind_label: str,
) -> None:
    tm = getattr(agent, "task_manager", None)
    if tm is None or not task_id or not hasattr(tm, "append_history_entry"):
        return
    ops = getattr(tm, "operations_runtime", None)
    try:
        if ops is not None and hasattr(ops, "run"):
            await ops.run(
                partial(
                    tm.append_history_entry,
                    task_id,
                    summary,
                    entry_type=TaskHistoryType.TASK_EVENT,
                    importance=TaskHistoryImportance.LOW,
                    details=details,
                )
            )
        else:
            tm.append_history_entry(
                task_id,
                summary,
                entry_type=TaskHistoryType.TASK_EVENT,
                importance=TaskHistoryImportance.LOW,
                details=details,
            )
    except Exception:  # noqa: BLE001
        logger.warning(
            "Failed to persist shared-work tracking entry in task history. "
            "event=shared_work_history_append_failed task_id=%s kind=%s",
            task_id,
            kind_label,
            exc_info=True,
        )


async def record_claim_lifecycle(
    agent: Any,
    *,
    task_id: str,
    action: str,
    claim_id: str,
    resources: Sequence[str] = (),
    ends_at_iso: str = "",
    extensions_left: Optional[int] = None,
) -> None:
    """Persist a claim creation/grant/extension/release in durable task history (C49, C51)."""

    if not agent or not task_id or not claim_id:
        return
    clamped_left = clamp_extensions_left(extensions_left) if extensions_left is not None else None
    await _append_task_history_async(
        agent,
        task_id=task_id,
        summary=f"Shared-work claim {claim_id} ({action}).",
        details={
            "event": SHARED_WORK_CLAIM_TRACKED_EVENT,
            "action": action,
            "claim_id": claim_id,
            "resources": [str(r) for r in resources if r],
            "ends_at": ends_at_iso or None,
            "extensions_left": clamped_left,
        },
        kind_label=f"claim:{action}",
    )


def _tracked_claims_from_history(task_info: Any) -> dict[str, TrackedClaim]:
    """Reconstruct this task's claim lifecycle map solely from durable ``execution_history`` (C49, C51)."""

    claims: dict[str, TrackedClaim] = {}
    history = getattr(getattr(task_info, "task", None), "execution_history", None) or ()
    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        ev = details.get("event")
        if ev == SHARED_WORK_CLAIM_TRACKED_EVENT:
            cid = str(details.get("claim_id") or "")
            if not cid:
                continue
            act = str(details.get("action") or "")
            existing = claims.get(cid)
            raw_res = details.get("resources")
            res_tuple = (
                tuple(str(r) for r in raw_res if r)
                if isinstance(raw_res, Sequence) and not isinstance(raw_res, (str, bytes))
                else ()
            )
            if act == "release":
                if existing is not None:
                    claims[cid] = TrackedClaim(
                        claim_id=cid,
                        resources=existing.resources,
                        ends_at=existing.ends_at,
                        extensions_left=existing.extensions_left,
                        released=True,
                    )
                else:
                    claims[cid] = TrackedClaim(
                        claim_id=cid,
                        resources=res_tuple,
                        ends_at=utc_now(),
                        extensions_left=0,
                        released=True,
                    )
                continue
            parsed_ends = parse_utc(details.get("ends_at"))
            if parsed_ends is None:
                if existing is None:
                    continue
                parsed_ends = existing.ends_at
            left_raw = details.get("extensions_left")
            if isinstance(left_raw, int) and not isinstance(left_raw, bool):
                ext_left = clamp_extensions_left(left_raw)
            elif act == "extend" and existing is not None:
                ext_left = max(0, existing.extensions_left - 1)
            elif existing is not None:
                ext_left = existing.extensions_left
            else:
                ext_left = CLAIM_MAX_EXTENSIONS
            claims[cid] = TrackedClaim(
                claim_id=cid,
                resources=res_tuple or (existing.resources if existing is not None else ()),
                ends_at=parsed_ends,
                extensions_left=ext_left,
                released=False,
            )
        elif (
            ev == SHARED_WORK_WAIT_ENDED_EVENT
            and str(details.get("why") or "") == "claim_granted"
            and not bool(details.get("fallback"))
        ):
            cid = str(details.get("claim_id") or "")
            if not cid or cid in claims:
                continue
            on_obj = details.get("on")
            res_key = str(on_obj.get("resource") or "") if isinstance(on_obj, Mapping) else ""
            ends_at = parse_utc(details.get("claim_ends_at"))
            if ends_at is not None and res_key:
                claims[cid] = TrackedClaim(
                    claim_id=cid,
                    resources=(res_key,),
                    ends_at=ends_at,
                    extensions_left=CLAIM_MAX_EXTENSIONS,
                    released=False,
                )
    return claims


def _merge_holder_claims(
    task_info: Any,
    db_claims: Sequence[TrackedClaim],
) -> dict[str, TrackedClaim]:
    merged: dict[str, TrackedClaim] = {}
    if task_info is not None:
        merged.update(_tracked_claims_from_history(task_info))
    for db_claim in db_claims:
        existing = merged.get(db_claim.claim_id)
        if existing is None or not existing.released:
            merged[db_claim.claim_id] = db_claim
    return merged


def render_claim_expiry_reminder_line(claim: TrackedClaim, *, now: datetime) -> str:
    """Render the §7.4 2-minute expiry reminder for one active claim, or ``""`` if not due."""

    if claim.released or not claim.resources:
        return ""
    moment = now.astimezone(timezone.utc)
    remaining_s = (claim.ends_at.astimezone(timezone.utc) - moment).total_seconds()
    if remaining_s <= 0.0 or remaining_s > CLAIM_EXPIRY_REMINDER_WINDOW_SECONDS:
        return ""
    ends_hhmm = claim.ends_at.astimezone(timezone.utc).strftime("%H:%M UTC")
    shown = ", ".join(claim.resources[:3])
    if len(claim.resources) > 3:
        shown = f"{shown} (+{len(claim.resources) - 3} more)"
    ext_left = clamp_extensions_left(claim.extensions_left)
    if ext_left > 0:
        ext_phrase = "1 extension left" if ext_left == 1 else f"{ext_left} extensions left"
        return f"Your claim on {shown} ends at {ends_hhmm} ({ext_phrase}): extend it, release it, or leave a note."
    return f"Your claim on {shown} ends at {ends_hhmm} (0 extensions left): release it or leave a note."


def _assemble_shared_work_context(
    agent: Any,
    *,
    counts: Optional[PersonWorkCount],
    claims: Mapping[str, TrackedClaim],
    moment: datetime,
) -> SharedWorkContext:
    lines: list[str] = []
    if counts is not None:
        count_line = render_shared_work_count_line(
            counts,
            is_team_lead=bool(getattr(agent, "is_team_lead", False)),
        )
        if count_line:
            lines.append(count_line)

    reminded_keys_to_commit: list[tuple[str, str]] = []
    if claims:
        reminded = _reminded_claims_set(agent)
        for claim in sorted(claims.values(), key=lambda c: (c.ends_at, c.claim_id)):
            dedupe_key = (claim.claim_id, format_storage_utc(claim.ends_at))
            if dedupe_key in reminded:
                continue
            reminder = render_claim_expiry_reminder_line(claim, now=moment)
            if reminder:
                lines.append(reminder)
                reminded_keys_to_commit.append(dedupe_key)

    if not lines:
        return SharedWorkContext()

    commit_cb: Optional[Callable[[], None]] = None
    if reminded_keys_to_commit:

        def _commit() -> None:
            store = _reminded_claims_set(agent)
            for key in reminded_keys_to_commit:
                store[key] = None
                store.move_to_end(key)
            while len(store) > _MAX_REMINDED_ENTRIES:
                store.popitem(last=False)

        commit_cb = _commit

    return SharedWorkContext(text="\n".join(lines), commit=commit_cb)


def build_shared_work_context_for_agent(
    agent: Any,
    meta: Any,
    task_id: Optional[str] = "",
    *,
    now: Optional[datetime] = None,
    monotonic_now: Optional[float] = None,
    ttl_seconds: float = SHARED_WORK_COUNT_CACHE_TTL_SECONDS,
) -> SharedWorkContext:
    """Synchronous turn-start builder (invoked inside ``DefaultContextEngine.assemble`` on the ops lane)."""

    if agent is None or meta is None:
        return SharedWorkContext()
    team_id, person_id, request_id, active_tid = _resolve_turn_identity(agent, meta, task_id=task_id or "")
    if not team_id:
        return SharedWorkContext()
    moment = (now or utc_now()).astimezone(timezone.utc)
    mono = time.monotonic() if monotonic_now is None else float(monotonic_now)
    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)

    counts: Optional[PersonWorkCount] = None
    if person_id:
        cache_key = (team_id, person_id, request_id)
        counts = _cache_get(cache_key, monotonic_now=mono, ttl_seconds=ttl_seconds)
        if counts is None and isinstance(settings, StorageSettings):
            counts = _read_counts_from_storage(
                settings,
                team_id=team_id,
                person_id=person_id,
                request_id=request_id,
                now=moment,
            )
            if counts is not None:
                _cache_put(cache_key, counts, monotonic_now=mono)

    task_info = (
        tm.get_task_info(active_tid)
        if (tm is not None and active_tid and hasattr(tm, "get_task_info"))
        else None
    )
    db_claims = (
        _read_active_claims_from_storage(
            settings,
            team_id=team_id,
            request_id=request_id,
            task_id=active_tid,
            now=moment,
        )
        if (active_tid and isinstance(settings, StorageSettings))
        else []
    )
    claims = _merge_holder_claims(task_info, db_claims) if active_tid else {}
    return _assemble_shared_work_context(agent, counts=counts, claims=claims, moment=moment)


async def build_shared_work_context_for_agent_async(
    agent: Any,
    meta: Any,
    *,
    task_id: str = "",
    now: Optional[datetime] = None,
    monotonic_now: Optional[float] = None,
    ttl_seconds: float = SHARED_WORK_COUNT_CACHE_TTL_SECONDS,
) -> SharedWorkContext:
    """Async builder for resumed turns: reads task state on ``operations_runtime`` and DB in ``to_thread`` (C52)."""

    if agent is None or meta is None:
        return SharedWorkContext()
    team_id, person_id, request_id, active_tid = _resolve_turn_identity(agent, meta, task_id=task_id)
    if not team_id:
        return SharedWorkContext()
    moment = (now or utc_now()).astimezone(timezone.utc)
    mono = time.monotonic() if monotonic_now is None else float(monotonic_now)
    tm = getattr(agent, "task_manager", None)
    settings = getattr(tm, "storage_settings", None)

    counts: Optional[PersonWorkCount] = None
    if person_id:
        counts = await refresh_shared_work_count_cache(
            agent,
            meta,
            task_id=active_tid,
            now=moment,
            monotonic_now=mono,
            ttl_seconds=ttl_seconds,
        )

    task_info = None
    if tm is not None and active_tid and hasattr(tm, "get_task_info"):
        ops = getattr(tm, "operations_runtime", None)
        if ops is not None and hasattr(ops, "run"):
            task_info = await ops.run(tm.get_task_info, active_tid)
        else:
            task_info = tm.get_task_info(active_tid)

    db_claims: list[TrackedClaim] = []
    if active_tid and isinstance(settings, StorageSettings):
        db_claims = await asyncio.to_thread(
            _read_active_claims_from_storage,
            settings,
            team_id=team_id,
            request_id=request_id,
            task_id=active_tid,
            now=moment,
        )
    claims = _merge_holder_claims(task_info, db_claims) if active_tid else {}
    return _assemble_shared_work_context(agent, counts=counts, claims=claims, moment=moment)


# -- §7.9 exception-only task.result.coordination --------------------------------------------


async def record_coordination_wait_refused(
    agent: Any,
    *,
    task_id: str,
    target: Mapping[str, Any],
    reason: str,
) -> None:
    """Persist a refused ``shared_work(action="wait")`` for §7.9 ``task.result.coordination``."""

    on_kind = str(target.get("type") or "")
    clean_reason = str(reason or "").strip()
    if on_kind == "resource":
        res = str(target.get("resource") or "").strip()
        if not res or clean_reason not in _VALID_WAIT_REFUSAL_REASONS_RESOURCE:
            return
        payload = {"kind": "wait_refused", "on": "resource", "resource": res, "reason": clean_reason}
    elif on_kind == "request":
        other = str(target.get("root_task_id") or "").strip()
        if not other or clean_reason not in _VALID_WAIT_REFUSAL_REASONS_REQUEST:
            return
        payload = {
            "kind": "wait_refused",
            "on": "request",
            "other_root_task_id": other,
            "reason": clean_reason,
        }
    else:
        return
    await _append_task_history_async(
        agent,
        task_id=task_id,
        summary="Shared-work wait refused.",
        details={**payload, "event": COORDINATION_EXCEPTION_EVENT, "coord_event_id": new_id("sw_ev")},
        kind_label="wait_refused",
    )


async def record_coordination_note_left(agent: Any, *, task_id: str, resource: str) -> None:
    """Persist a ``shared_work(action="note")`` for §7.9 ``task.result.coordination``."""

    clean_res = str(resource or "").strip()
    if not clean_res:
        return
    await _append_task_history_async(
        agent,
        task_id=task_id,
        summary=f"Shared-work note left on {clean_res}.",
        details={
            "event": COORDINATION_EXCEPTION_EVENT,
            "coord_event_id": new_id("sw_ev"),
            "kind": "note_left",
            "resource": clean_res,
        },
        kind_label="note_left",
    )


def record_coordination_write_refused(agent: Any, *, task_id: str, resource: str) -> None:
    """Persist a ``record_busy`` write refusal for §7.9 ``task.result.coordination``."""

    clean_res = str(resource or "").strip()
    if not clean_res:
        return
    _append_task_history_sync(
        agent,
        task_id=task_id,
        summary=f"Write refused on claimed resource {clean_res}.",
        details={
            "event": COORDINATION_EXCEPTION_EVENT,
            "coord_event_id": new_id("sw_ev"),
            "kind": "write_refused",
            "resource": clean_res,
        },
        kind_label="write_refused",
    )


def _map_resource_wait_ended(why: str, *, fallback: bool) -> str:
    if not fallback and why == "claim_granted":
        return "claim_granted"
    if not fallback and why == "record_removed":
        return "record_removed"
    return "limit_reached"


def _map_request_wait_ended(why: str, *, fallback: bool) -> str:
    if not fallback and why == "request_ended":
        return "request_ended"
    return "limit_reached"


def build_task_result_coordination(
    agent: Any,
    task_id: str,
    *,
    task_info: Any = None,
    now: Optional[datetime] = None,
) -> list[dict[str, Any]]:
    """Build the §7.9 exception-only ``task.result.coordination`` list from durable history (C51).

    Returns an empty list when nothing exceptional happened (ordinary claims came and went
    cleanly), so callers omit ``coordination`` from the wire ``task.result`` body.
    """

    if not task_id:
        return []
    moment = (now or utc_now()).astimezone(timezone.utc)
    if task_info is None and agent is not None:
        tm = getattr(agent, "task_manager", None)
        if tm is not None and hasattr(tm, "get_task_info"):
            task_info = tm.get_task_info(task_id)
    if task_info is None:
        return []

    waited_res: list[dict[str, str]] = []
    waited_req: list[dict[str, str]] = []
    refusals: list[dict[str, str]] = []
    write_refused: list[str] = []
    claim_ran_out: list[str] = []
    note_left: list[str] = []

    seen_coord_ids: set[str] = set()
    seen_wait_ids: set[str] = set()

    history = getattr(getattr(task_info, "task", None), "execution_history", None) or ()
    for entry in history:
        details = getattr(entry, "details", None)
        if not isinstance(details, Mapping):
            continue
        ev = details.get("event")
        if ev == SHARED_WORK_WAIT_ENDED_EVENT:
            wid = str(details.get("wait_id") or "")
            if wid and wid in seen_wait_ids:
                continue
            if wid:
                seen_wait_ids.add(wid)
            on_obj = details.get("on")
            if not isinstance(on_obj, Mapping):
                continue
            why = str(details.get("why") or "timed_out")
            fb = bool(details.get("fallback"))
            on_type = str(on_obj.get("type") or "")
            if on_type == "resource":
                res = str(on_obj.get("resource") or "").strip()
                if res:
                    waited_res.append({"resource": res, "ended": _map_resource_wait_ended(why, fallback=fb)})
            elif on_type == "request":
                other = str(on_obj.get("root_task_id") or "").strip()
                if other:
                    waited_req.append(
                        {"other_root_task_id": other, "ended": _map_request_wait_ended(why, fallback=fb)}
                    )
            continue

        if ev != COORDINATION_EXCEPTION_EVENT:
            continue
        cid = str(details.get("coord_event_id") or "")
        if cid and cid in seen_coord_ids:
            continue
        if cid:
            seen_coord_ids.add(cid)
        kind = str(details.get("kind") or "")
        if kind == "wait_refused":
            on_kind = str(details.get("on") or "")
            reason = str(details.get("reason") or "")
            if on_kind == "resource":
                res = str(details.get("resource") or "").strip()
                if res and reason in _VALID_WAIT_REFUSAL_REASONS_RESOURCE:
                    refusals.append({"on": "resource", "resource": res, "reason": reason})
            elif on_kind == "request":
                other = str(details.get("other_root_task_id") or "").strip()
                if other and reason in _VALID_WAIT_REFUSAL_REASONS_REQUEST:
                    refusals.append({"on": "request", "other_root_task_id": other, "reason": reason})
        elif kind == "write_refused":
            res = str(details.get("resource") or "").strip()
            if res:
                write_refused.append(res)
        elif kind == "note_left":
            res = str(details.get("resource") or "").strip()
            if res:
                note_left.append(res)

    # Detect any claim of this task that reached 0 extensions left and expired before release (C49).
    for claim in _tracked_claims_from_history(task_info).values():
        if (
            not claim.released
            and claim.extensions_left == 0
            and claim.ends_at.astimezone(timezone.utc) <= moment
        ):
            for res in claim.resources:
                if res not in claim_ran_out:
                    claim_ran_out.append(res)

    events: list[dict[str, Any]] = []
    if waited_res:
        events.append(
            {
                "event": "waited_for_resource",
                "waits": waited_res[:MAX_COORDINATION_ITEMS_PER_EVENT],
                "total": len(waited_res),
            }
        )
    if waited_req:
        events.append(
            {
                "event": "waited_for_request",
                "waits": waited_req[:MAX_COORDINATION_ITEMS_PER_EVENT],
                "total": len(waited_req),
            }
        )
    if refusals:
        events.append(
            {
                "event": "wait_refused",
                "refusals": refusals[:MAX_COORDINATION_ITEMS_PER_EVENT],
                "total": len(refusals),
            }
        )
    if write_refused:
        unique_write_refused = list(dict.fromkeys(write_refused))
        events.append(
            {
                "event": "write_refused",
                "resources": unique_write_refused[:MAX_COORDINATION_ITEMS_PER_EVENT],
                "total": len(write_refused),
            }
        )
    if claim_ran_out:
        unique_ran_out = list(dict.fromkeys(claim_ran_out))
        events.append(
            {
                "event": "claim_ran_out",
                "resources": unique_ran_out[:MAX_COORDINATION_ITEMS_PER_EVENT],
                "total": len(claim_ran_out),
            }
        )
    if note_left:
        unique_notes = list(dict.fromkeys(note_left))
        events.append(
            {
                "event": "note_left",
                "resources": unique_notes[:MAX_COORDINATION_ITEMS_PER_EVENT],
                "total": len(note_left),
            }
        )

    if not events:
        return []

    from custom_messages.wire.models import TaskResultBody

    validated_body = TaskResultBody.model_validate(
        {
            "task_id": task_id,
            "sequence": 1,
            "coordination": events,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "ok"},
            },
        }
    )
    dumped = validated_body.model_dump(mode="json", exclude_none=True)
    return list(dumped.get("coordination") or ())


def extract_coordination_events_from_task(task: Any) -> list[dict[str, Any]]:
    """Read decoded §7.9 coordination events from a decoded ``Task``'s ``execution_history`` (C48)."""

    history = getattr(task, "execution_history", None) or ()
    for entry in reversed(history):
        details = getattr(entry, "details", None)
        if (
            isinstance(details, Mapping)
            and details.get("event") == SUBTASK_COORDINATION_SUMMARY_EVENT
            and isinstance(details.get("coordination"), list)
        ):
            return [dict(item) for item in details["coordination"] if isinstance(item, Mapping)]
    return []


def _clean_token(raw: Any) -> str:
    return _CONTROL_WS_RE.sub(" ", str(raw or "")).strip()


def render_coordination_events_line(events: Sequence[Mapping[str, Any]]) -> str:
    """Render ``task.result.coordination`` as one plain-language line for the lead (§7.9)."""

    if not events:
        return ""
    clauses: list[str] = []
    for item in events:
        if not isinstance(item, Mapping):
            continue
        kind = str(item.get("event") or "")
        total = int(item.get("total") or 0)
        if kind == "waited_for_resource":
            raw_waits = item.get("waits")
            waits = raw_waits if isinstance(raw_waits, list) else []
            parts = [
                f"{_clean_token(w.get('resource'))} ({_clean_token(w.get('ended')).replace('_', ' ')})"
                for w in waits
                if isinstance(w, Mapping)
            ]
            if parts:
                extra = f" (+{total - len(parts)} more)" if total > len(parts) else ""
                clauses.append(f"waited for {', '.join(parts)}{extra}")
        elif kind == "waited_for_request":
            raw_waits = item.get("waits")
            waits = raw_waits if isinstance(raw_waits, list) else []
            parts = [
                f"{_clean_token(w.get('other_root_task_id'))} ({_clean_token(w.get('ended')).replace('_', ' ')})"
                for w in waits
                if isinstance(w, Mapping)
            ]
            if parts:
                extra = f" (+{total - len(parts)} more)" if total > len(parts) else ""
                clauses.append(f"waited for request {', '.join(parts)}{extra}")
        elif kind == "wait_refused":
            raw_refusals = item.get("refusals")
            refusals = raw_refusals if isinstance(raw_refusals, list) else []
            parts = []
            for r in refusals:
                if not isinstance(r, Mapping):
                    continue
                target = (
                    _clean_token(r.get("resource"))
                    if r.get("on") == "resource"
                    else f"request {_clean_token(r.get('other_root_task_id'))}"
                )
                parts.append(f"{target} ({_clean_token(r.get('reason')).replace('_', ' ')})")
            if parts:
                extra = f" (+{total - len(parts)} more)" if total > len(parts) else ""
                clauses.append(f"wait refused on {', '.join(parts)}{extra}")
        elif kind == "write_refused":
            raw_resources = item.get("resources")
            resources = (
                [_clean_token(r) for r in raw_resources if _clean_token(r)]
                if isinstance(raw_resources, list)
                else []
            )
            if resources:
                extra = f" (+{total - len(resources)} more)" if total > len(resources) else ""
                clauses.append(f"write refused on {', '.join(resources)}{extra} (claimed by another request)")
        elif kind == "claim_ran_out":
            raw_resources = item.get("resources")
            resources = (
                [_clean_token(r) for r in raw_resources if _clean_token(r)]
                if isinstance(raw_resources, list)
                else []
            )
            if resources:
                extra = f" (+{total - len(resources)} more)" if total > len(resources) else ""
                clauses.append(f"claim ran out after last extension on {', '.join(resources)}{extra}")
        elif kind == "note_left":
            raw_resources = item.get("resources")
            resources = (
                [_clean_token(r) for r in raw_resources if _clean_token(r)]
                if isinstance(raw_resources, list)
                else []
            )
            if resources:
                extra = f" (+{total - len(resources)} more)" if total > len(resources) else ""
                clauses.append(f"left a note on {', '.join(resources)}{extra}")
    if not clauses:
        return ""
    return "; ".join(clauses) + "."


__all__ = [
    "CLAIM_EXPIRY_REMINDER_WINDOW_SECONDS",
    "COORDINATION_EXCEPTION_EVENT",
    "MAX_COORDINATION_ITEMS_PER_EVENT",
    "SHARED_WORK_CLAIM_TRACKED_EVENT",
    "SHARED_WORK_COUNT_CACHE_TTL_SECONDS",
    "SUBTASK_COORDINATION_SUMMARY_EVENT",
    "SharedWorkContext",
    "TrackedClaim",
    "build_shared_work_context_for_agent",
    "build_shared_work_context_for_agent_async",
    "build_task_result_coordination",
    "clamp_extensions_left",
    "clear_shared_work_count_cache",
    "extract_coordination_events_from_task",
    "record_claim_lifecycle",
    "record_coordination_note_left",
    "record_coordination_wait_refused",
    "record_coordination_write_refused",
    "refresh_shared_work_count_cache",
    "render_claim_expiry_reminder_line",
    "render_coordination_events_line",
    "render_shared_work_count_line",
]
