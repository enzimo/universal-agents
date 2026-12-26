"""Persisted stable ``agent_id`` management for configured agents (11A.6, B7).

Configured agents (TeamLead and configured startup workers) persist a stable
``agent_id`` in host storage (``agent_stable_identities`` in
``storage.runtime_state_repository``) within an owned partition so restarts keep
the exact same ``agent_id`` while ``team_services.sessions`` mints a fresh
``session_id`` on every launch.

Remaining takeover paths and why they stay (C10):
- **One-time upgrade:** existing instances upgrading from random per-launch IDs
  have no persisted stable identity row yet. When a prior persisted snapshot
  owner ID is contract-valid and already falls in an owned usable partition, it
  is seeded once; otherwise a new stable ID is persisted once and legacy
  gone-lead / same-role recovery adopts the last random ID's work.
- **Partition-loss reassignment (C01):** if another live host takes ``owned``
  ownership of a persisted ID's partition while this host was away, this module
  atomically retires the old identity row, stores a newly drawn ID in an owned
  usable partition, and records the old ID in ``_recovered_previous_agent_ids``
  so saved work and inbox drains transfer through the existing takeover path.
  Transient states (owned by this host awaiting credential renewal, unowned, or
  ``released``) never trigger reassignment: the host waits boundedly and keeps
  the persisted ID so ``sessions.open`` retries cleanly.
- **Ephemeral workers and retired configured slots:** dynamically launched pool,
  scheduled, and replacement workers (``protocol1.worker_launch is not None``) keep
  launch-time IDs, and configured slots removed from config are retired at
  startup so ``orphaned_work_takeover`` replaces permanently retired/gone agents.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Collection, Optional

from ua_kernel.agent_roles import HostRuntime

from custom_messages.contracts.schedule_worker_v1 import worker_digest
from storage.runtime_state_repository import (
    STABLE_IDENTITY_ACTIVE,
    StableAgentIdentityRow,
)

_LOGGER = logging.getLogger(__name__)
ROLE_LEAD = "lead"
ROLE_WORKER = "worker"
_DEFAULT_POLL_INTERVAL_SECONDS = 0.05
_NOT_IN_TOKEN = re.compile(r"[^A-Za-z0-9_-]")


def agent_host_runtime(label: str) -> str:
    """A startup agent process's host id, from its label (``Type`` or ``Type#<n>``): ``agent-Type-<hash>``."""

    # Labels use '#' for replicas; replacing it with '-' collided with real type names.
    digest = hashlib.sha256(label.encode()).hexdigest()[:16]
    readable = _NOT_IN_TOKEN.sub("_", label)[:40]
    return f"agent-{readable}-{digest}"


@dataclass(frozen=True)
class StableAgentIdResolution:
    """Outcome of resolving or persisting a configured agent's stable ``agent_id``."""

    agent_id: str
    identity_slot: str
    role: str
    action: str  # "reused" | "assigned" | "reassigned" | "kept_pending_partition"
    previous_agent_id: Optional[str] = None
    partition: Optional[int] = None


def lead_identity_slot(host_runtime: str) -> str:
    """Canonical stable-identity slot for a team's configured lead."""

    return f"{ROLE_LEAD}:{host_runtime}"


def worker_identity_slot(host_runtime: str, agent_type: str) -> str:
    """Canonical stable-identity slot for one configured startup worker."""

    return f"{ROLE_WORKER}:{host_runtime}:{agent_type}"


def stable_identity_slot(
    agent: Any,
    *,
    host_runtime: Optional[str] = None,
) -> Optional[tuple[str, str]]:
    """Return ``(identity_slot, role)`` for a configured agent, or ``None`` if ephemeral/pinned."""

    if "id" in getattr(agent, "model_fields_set", set()):
        return None
    if agent.protocol1.worker_launch is not None:
        return None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    agent_type = str(getattr(agent, "named_agent_type", "") or "").strip()
    if not team_id or not agent_type:
        return None
    runtime = str(host_runtime or "").strip()
    if getattr(agent, "is_team_lead", False):
        return lead_identity_slot(runtime or "team-lead"), ROLE_LEAD
    if not runtime:
        return None
    return worker_identity_slot(runtime, agent_type), ROLE_WORKER


def _runtime_state_store(agent: Any) -> Any:
    tm = getattr(agent, "task_manager", None)
    return getattr(tm, "runtime_state_store", None) if tm is not None else None


def _agent_partition(team_id: str, agent_id: str, partition_count: int) -> int:
    from custom_messages.wire.partitions import agent_partition

    return int(agent_partition(team_id, agent_id, partition_count))


def _is_valid_agent_id(candidate: str) -> bool:
    from custom_transport.protocol1.host_partitions import AGENT_ID_PATTERN

    return bool(candidate) and bool(AGENT_ID_PATTERN.fullmatch(candidate))


def _record_previous_agent_id(agent: Any, old_agent_id: str) -> None:
    if not old_agent_id:
        return
    existing = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    if old_agent_id not in existing:
        agent._recovered_previous_agent_ids = (*existing, old_agent_id)


def _partition_status(
    tracker: Any,
    partition: int,
    host_runtime: str,
) -> tuple[str, Optional[str]]:
    """Classify ``partition`` as ``usable``, ``lost`` (owned by another live host), ``unowned``, or ``pending`` (C01, C02)."""

    if partition in tracker.usable_partitions:
        return "usable", host_runtime
    get_record = getattr(tracker, "partition_record", None)
    record = get_record(partition) if callable(get_record) else None
    from custom_messages.wire.partitions import OWNED

    if record is None:
        return "unowned", None
    if record.state == OWNED and record.host != host_runtime:
        return "lost", str(record.host)
    return "pending", str(record.host)


def _is_unique_violation(exc: BaseException) -> bool:
    """Whether ``exc`` is a SQLite or PostgreSQL UNIQUE / PRIMARY KEY constraint violation (F5)."""

    if isinstance(exc, sqlite3.IntegrityError):
        err_name = str(getattr(exc, "sqlite_errorname", "") or "").upper()
        if err_name in {"SQLITE_CONSTRAINT_UNIQUE", "SQLITE_CONSTRAINT_PRIMARYKEY"}:
            return True
        if err_name:
            return False
        msg = str(exc).upper()
        return "UNIQUE CONSTRAINT FAILED" in msg or "PRIMARY KEY" in msg
    return getattr(exc, "sqlstate", None) == "23505"


async def _claim_first_stable_id(
    store: Any,
    host: Any,
    *,
    team_id: str,
    identity_slot: str,
    host_runtime: str,
    agent_type: str,
    role: str,
    candidate: str,
    seeded: Optional[str],
    tracker: Any,
    usable: frozenset[int],
    now_iso: str,
    logger: logging.Logger,
) -> tuple[StableAgentIdentityRow, str]:
    """Persist ``candidate``, falling back to a fresh starter draw if another host raced on the same seeded ID (C07)."""

    try:
        saved = await asyncio.to_thread(
            store.claim_or_get_stable_agent_identity,
            team_id=team_id,
            identity_slot=identity_slot,
            host_runtime=host_runtime,
            named_agent_type=agent_type,
            role=role,
            candidate_agent_id=candidate,
            now=now_iso,
        )
        return saved, candidate
    except Exception as exc:
        if seeded is None or candidate != seeded or not _is_unique_violation(exc) or tracker is None or not usable:
            raise
    used_ids = await asyncio.to_thread(_known_team_agent_ids, store, team_id)
    used_ids.add(seeded)
    fallback_candidate = _draw_unused_agent_id(host, exclude_ids=used_ids)
    logger.info(
        "Another host already claimed the upgrade-seeded agent ID; drawing a fresh stable ID in an owned partition. "
        "event=stable_agent_id_seed_conflict team=%s slot=%s conflicted_agent_id=%s new_agent_id=%s",
        team_id,
        identity_slot,
        seeded,
        fallback_candidate,
    )
    saved = await asyncio.to_thread(
        store.claim_or_get_stable_agent_identity,
        team_id=team_id,
        identity_slot=identity_slot,
        host_runtime=host_runtime,
        named_agent_type=agent_type,
        role=role,
        candidate_agent_id=fallback_candidate,
        now=now_iso,
    )
    return saved, fallback_candidate


def _known_team_agent_ids(store: Any, team_id: str) -> set[str]:
    list_fn = getattr(store, "list_stable_agent_identities", None)
    if not callable(list_fn):
        return set()
    return {row.agent_id for row in list_fn(team_id=team_id)}


def _seed_prior_agent_id_for_upgrade(
    store: Any,
    *,
    team_id: str,
    named_agent_type: str,
    usable: Collection[int],
    partition_count: int,
    used_ids: set[str],
    tracker: Any = None,
    host_runtime: str = "",
) -> Optional[str]:
    """Reuse a unique prior runtime owner ID during one-time upgrade when in an owned or unowned partition (C10, C02)."""

    peek_fn = getattr(store, "peek_task_runtime_by_role", None)
    if not callable(peek_fn):
        return None
    try:
        rows = peek_fn(team_id, named_agent_type)
    except Exception as exc:
        _LOGGER.debug("Ignoring peek_task_runtime_by_role error for team=%s type=%s: %s", team_id, named_agent_type, exc)
        return None
    candidates: list[str] = []
    for row in rows or ():
        owner_id = str(getattr(row, "owner_agent_id", "") or "").strip()
        if not _is_valid_agent_id(owner_id) or owner_id in used_ids:
            continue
        part = _agent_partition(team_id, owner_id, partition_count)
        in_usable = (not usable) or (part in usable)
        is_unowned = (
            tracker is not None
            and _partition_status(tracker, part, host_runtime)[0] == "unowned"
        )
        if not in_usable and not is_unowned:
            continue
        if owner_id not in candidates:
            candidates.append(owner_id)
    return candidates[0] if len(candidates) == 1 else None


def _draw_unused_agent_id(host: Any, *, exclude_ids: set[str]) -> str:
    tracker = getattr(host, "partitions", None)
    draw_fn = getattr(host, "draw_agent_id", None)
    if callable(draw_fn):
        for _ in range(32):
            candidate = str(draw_fn(prefix="agent"))
            if candidate not in exclude_ids:
                return candidate
    if tracker is not None and callable(getattr(tracker, "draw_agent_id", None)):
        return str(tracker.draw_agent_id(prefix="agent", exclude_ids=exclude_ids))
    raise RuntimeError("No partition-capable agent ID drawer is available on host.")


def lookup_persisted_stable_agent_id(
    *,
    store: Any,
    team_id: str,
    host_runtime: str,
    named_agent_type: str,
    is_team_lead: bool,
    usable_partitions: Optional[Collection[int]] = None,
    partition_count: Optional[int] = None,
) -> Optional[str]:
    """Synchronously read an existing active stable ``agent_id`` if valid in ``usable_partitions``."""

    if store is None or not team_id or not named_agent_type:
        return None
    slot = (
        lead_identity_slot(host_runtime or "team-lead")
        if is_team_lead
        else (worker_identity_slot(host_runtime, named_agent_type) if host_runtime else None)
    )
    if not slot:
        return None
    get_fn = getattr(store, "get_stable_agent_identity", None)
    if not callable(get_fn):
        return None
    row: Optional[StableAgentIdentityRow] = get_fn(team_id=team_id, identity_slot=slot)
    if row is None or row.status != STABLE_IDENTITY_ACTIVE:
        return None
    if usable_partitions is not None and partition_count is not None:
        if _agent_partition(team_id, row.agent_id, partition_count) not in usable_partitions:
            return None
    return row.agent_id


def _host_stopping(host: HostRuntime | Any) -> bool:
    stop = host.stop_event if hasattr(host, "stop_event") else None
    drain = host.drain_started_event if hasattr(host, "drain_started_event") else None
    return bool((stop is not None and stop.is_set()) or (drain is not None and drain.is_set()))


def get_persisted_active_stable_agent_id(
    agent: Any,
    *,
    host_runtime: Optional[str] = None,
) -> Optional[StableAgentIdentityRow]:
    """Read the persisted active stable identity row for ``agent`` without requiring partitions (C12)."""

    slot_info = stable_identity_slot(agent, host_runtime=host_runtime)
    if slot_info is None:
        return None
    store = _runtime_state_store(agent)
    if store is None:
        return None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if not team_id:
        return None
    get_fn = getattr(store, "get_stable_agent_identity", None)
    if not callable(get_fn):
        return None
    row: Optional[StableAgentIdentityRow] = get_fn(team_id=team_id, identity_slot=slot_info[0])
    if row is None or row.status != STABLE_IDENTITY_ACTIVE:
        return None
    return row


# How long the lead waits after replacement attempt n ended before attempt n+1,
# for n = 1 to 4; after the fifth it gives up (shared with orphaned_work_takeover, acyclic).
TAKEOVER_RETRY_DELAYS_SECONDS: tuple[float, ...] = (60.0, 300.0, 900.0, 3600.0)
MAX_TAKEOVER_ATTEMPTS: int = len(TAKEOVER_RETRY_DELAYS_SECONDS) + 1


def takeover_request_id(owner_agent_id: str, attempt: int) -> str:
    """Deterministic launch request id for replacement attempt ``attempt`` of ``owner_agent_id``."""

    return f"takeover:{owner_agent_id}:{attempt}"


def _takeover_launch_id(team_id: str, owner_person: str, owner_agent_id: str, attempt: int) -> str:
    """Deterministic ``AgentLaunchV1.launch_id`` matching ``agent_instantiation_service.launch_id_for``."""

    return "launch_" + worker_digest([team_id, owner_person, takeover_request_id(owner_agent_id, attempt)])[:32]


def _is_takeover_replacement_for_owner(
    agent: Any,
    *,
    team_id: str,
    owner_agent_id: str,
) -> bool:
    """Whether ``agent`` is a takeover replacement launched specifically for ``owner_agent_id`` (F1, C31).

    Pool, schedule, and manual launched workers keep their own ``started_at`` startup grace
    so an overnight restart never lets a pool or scheduled worker steal a restarting configured
    worker's saved work (C13, C16). Only a ``delegation`` replacement whose ``launch_id``
    matches ``orphaned_work_takeover``'s attempt for ``owner_agent_id`` (which already passed
    the lead's own grace check) bypasses the own-start grace.
    """

    launch = agent.protocol1.worker_launch
    if launch is None or getattr(launch, "source", None) != "delegation":
        return False
    launch_id = getattr(launch, "launch_id", None)
    owner_person = getattr(launch, "owner_canonical_user_id", None)
    if not launch_id or not owner_person or not team_id:
        return False
    for attempt in range(1, MAX_TAKEOVER_ATTEMPTS + 1):
        if launch_id == _takeover_launch_id(team_id, str(owner_person), owner_agent_id, attempt):
            return True
    return False


def is_restarting_active_stable_agent(
    agent: Any,
    owner_agent_id: str,
    *,
    updated_at: Optional[datetime] = None,
    last_seen: Optional[datetime] = None,
    now: Optional[datetime] = None,
    startup_recovery: bool = False,
) -> bool:
    """Shared deferral guard for active configured stable agents during restarts (C13, C16, F1, C31).

    Used by both ``orphaned_work_takeover`` and ``runtime_recovery`` (tasks and deferred
    messages) so an idle sibling or pool/schedule worker cannot steal a restarting configured
    agent's saved work — including after downtime longer than ``owner_gone_after``. The grace
    clock starts at the later of the owner's last proof of life and this agent's start time
    (``agent.started_at``), except for a ``delegation`` takeover replacement launched
    specifically for ``owner_agent_id`` (whose grace already elapsed before the lead launched
    it). Retired rows, IDs this agent just reassigned away from
    (``_recovered_previous_agent_ids``), and non-stable ephemeral workers remain eligible.
    """

    from custom_agents._ports import AGENT_LIVENESS_PORT
    from runtime_settings.timed_wait_rules import parse_utc

    liveness_port = AGENT_LIVENESS_PORT.require()

    if not owner_agent_id:
        return False
    previous_ids = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
    if owner_agent_id in previous_ids:
        return False
    store = _runtime_state_store(agent)
    lookup = getattr(store, "get_stable_agent_identity_by_agent_id", None) if store is not None else None
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if not callable(lookup) or not team_id:
        return False
    identity: Optional[StableAgentIdentityRow] = lookup(team_id=team_id, agent_id=owner_agent_id)
    if identity is None or identity.status != STABLE_IDENTITY_ACTIVE:
        return False
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    proof_times: list[datetime] = []
    if updated_at is not None:
        proof_times.append(updated_at.replace(tzinfo=timezone.utc) if updated_at.tzinfo is None else updated_at)
    if last_seen is not None:
        proof_times.append(last_seen.replace(tzinfo=timezone.utc) if last_seen.tzinfo is None else last_seen)
    else:
        status = liveness_port.lookup_owner_status(agent, owner_agent_id)
        parsed_seen = None if status is None else parse_utc(status.last_seen_at)
        if parsed_seen is not None:
            proof_times.append(parsed_seen)
    # Skip own-start grace ONLY for a takeover replacement launched specifically for this
    # owner (F1, C31); pool, schedule, manual, and configured startup workers retain grace.
    if not _is_takeover_replacement_for_owner(agent, team_id=team_id, owner_agent_id=owner_agent_id):
        agent_started_at = agent.started_at
        if isinstance(agent_started_at, datetime):
            started_utc = (
                agent_started_at.replace(tzinfo=timezone.utc)
                if agent_started_at.tzinfo is None
                else agent_started_at.astimezone(timezone.utc)
            )
            if started_utc <= moment:
                proof_times.append(started_utc)
        elif startup_recovery:
            # Startup recovery runs at process start; an active stable slot is always within its
            # post-restart grace even when the prior snapshot and heartbeat are hours old (C16).
            proof_times.append(moment)
    if not proof_times:
        return False
    latest_proof = max(proof_times)
    return (moment - latest_proof) < liveness_port.owner_gone_after(agent)


def _agent_exiting(should_exit: Any) -> bool:
    return isinstance(should_exit, asyncio.Event) and should_exit.is_set()


async def _wait_for_persisted_partition_resolution(
    tracker: Any,
    host: Any,
    *,
    team_id: str,
    identity_slot: str,
    agent_id: str,
    partition: int,
    host_runtime: str,
    log_interval: float,
    max_wait: Optional[float],
    poll_interval: float,
    logger: logging.Logger,
    should_exit: Optional[asyncio.Event] = None,
) -> tuple[str, Optional[str]]:
    """Wait while a persisted ID's partition is pending (or lost awaiting a usable target partition) (C01, C14, F2)."""

    start = time.monotonic()
    next_log = start
    status, owner = _partition_status(tracker, partition, host_runtime)
    while not _host_stopping(host) and not _agent_exiting(should_exit):
        if status == "usable":
            return status, owner
        if status == "lost" and tracker.usable_partitions:
            return status, owner
        if status == "unowned" and tracker.usable_partitions:
            return status, owner
        now_mono = time.monotonic()
        if max_wait is not None and (now_mono - start) >= max_wait:
            return status, owner
        if now_mono >= next_log:
            logger.info(
                "Persisted stable agent ID's partition is not decided yet; continuing to wait. "
                "event=stable_agent_id_waiting_partition team=%s slot=%s agent_id=%s partition=%d "
                "status=%s owner_host=%s",
                team_id,
                identity_slot,
                agent_id,
                partition,
                status,
                owner or "-",
            )
            next_log = now_mono + max(0.05, log_interval)
        sleep_for = poll_interval
        if max_wait is not None:
            sleep_for = min(sleep_for, max(0.005, max_wait - (now_mono - start)))
        if isinstance(should_exit, asyncio.Event):
            try:
                await asyncio.wait_for(should_exit.wait(), timeout=sleep_for)
            except asyncio.TimeoutError:
                pass
            if should_exit.is_set():
                return status, owner
        else:
            await asyncio.sleep(sleep_for)
        status, owner = _partition_status(tracker, partition, host_runtime)
    return status, owner


async def resolve_stable_agent_id(
    agent: Any,
    host: Any,
    *,
    wait_timeout: Optional[float] = None,
    log_interval: Optional[float] = None,
    poll_interval: float = _DEFAULT_POLL_INTERVAL_SECONDS,
    logger: logging.Logger = _LOGGER,
) -> Optional[StableAgentIdResolution]:
    """Resolve, persist once, or safely reassign a configured agent's stable ``agent_id`` (11A.6, C01, C10, C12, C14)."""

    host_runtime = str(getattr(getattr(host, "profile", None), "runtime", "") or "").strip()
    slot_info = stable_identity_slot(agent, host_runtime=host_runtime)
    if slot_info is None:
        return None
    identity_slot, role = slot_info
    store = _runtime_state_store(agent)
    if store is None:
        return None
    should_exit_raw = getattr(agent, "should_exit", None)
    should_exit = should_exit_raw if isinstance(should_exit_raw, asyncio.Event) else None
    if _agent_exiting(should_exit):
        return None
    team_id = str(getattr(agent, "team_id", "") or host.team)
    agent_type = str(getattr(agent, "named_agent_type", "") or "")
    tracker = getattr(host, "partitions", None)
    existing: Optional[StableAgentIdentityRow] = await asyncio.to_thread(
        store.get_stable_agent_identity,
        team_id=team_id,
        identity_slot=identity_slot,
    )

    if existing is not None:
        if tracker is None:
            return StableAgentIdResolution(
                agent_id=existing.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="kept_pending_partition",
            )
        count = int(tracker.partition_count_snapshot)
        part = _agent_partition(team_id, existing.agent_id, count)
        effective_log_interval = (
            float(getattr(host, "partition_wait_seconds", 10.0))
            if log_interval is None
            else float(log_interval)
        )
        status, owner_host = await _wait_for_persisted_partition_resolution(
            tracker,
            host,
            team_id=team_id,
            identity_slot=identity_slot,
            agent_id=existing.agent_id,
            partition=part,
            host_runtime=host_runtime,
            log_interval=effective_log_interval,
            max_wait=wait_timeout,
            poll_interval=poll_interval,
            logger=logger,
            should_exit=should_exit,
        )
        if _agent_exiting(should_exit):
            return None
        if status == "usable":
            return StableAgentIdResolution(
                agent_id=existing.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="reused",
                partition=part,
            )
        if status == "lost" and tracker.usable_partitions:
            used_ids = await asyncio.to_thread(_known_team_agent_ids, store, team_id)
            used_ids.add(existing.agent_id)
            new_agent_id = _draw_unused_agent_id(host, exclude_ids=used_ids)
            new_part = _agent_partition(team_id, new_agent_id, count)
            now_iso = datetime.now(timezone.utc).isoformat()
            retired_row, new_row = await asyncio.to_thread(
                store.reassign_stable_agent_identity,
                team_id=team_id,
                identity_slot=identity_slot,
                host_runtime=host_runtime,
                named_agent_type=agent_type,
                role=role,
                new_agent_id=new_agent_id,
                now=now_iso,
            )
            old_id = retired_row.agent_id if retired_row is not None else existing.agent_id
            _record_previous_agent_id(agent, old_id)
            logger.warning(
                "Persisted stable agent ID's partition is owned by another live host; retired old ID and assigned new ID. "
                "event=stable_agent_id_reassigned team=%s slot=%s old_agent_id=%s new_agent_id=%s "
                "old_partition=%d new_partition=%d new_owner_host=%s",
                team_id,
                identity_slot,
                old_id,
                new_row.agent_id,
                part,
                new_part,
                owner_host or "-",
            )
            return StableAgentIdResolution(
                agent_id=new_row.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="reassigned",
                previous_agent_id=old_id,
                partition=new_part,
            )
        if status == "unowned":
            logger.info(
                "Keeping persisted stable agent ID whose partition is currently unowned; sessions.open will claim it. "
                "event=stable_agent_id_kept_unowned_partition team=%s slot=%s agent_id=%s partition=%d",
                team_id,
                identity_slot,
                existing.agent_id,
                part,
            )
            return StableAgentIdResolution(
                agent_id=existing.agent_id,
                identity_slot=identity_slot,
                role=role,
                action="kept_pending_partition",
                partition=part,
            )
        logger.warning(
            "Keeping persisted stable agent ID while its partition remains pending; sessions.open will retry. "
            "event=stable_agent_id_kept_pending_partition team=%s slot=%s agent_id=%s partition=%d owner_host=%s",
            team_id,
            identity_slot,
            existing.agent_id,
            part,
            owner_host or "-",
        )
        return StableAgentIdResolution(
            agent_id=existing.agent_id,
            identity_slot=identity_slot,
            role=role,
            action="kept_pending_partition",
            partition=part,
        )

    # First-time (one-time) stable ID assignment for new or upgrading instances.
    used_ids = await asyncio.to_thread(_known_team_agent_ids, store, team_id)
    usable = frozenset(tracker.usable_partitions) if tracker is not None else frozenset()
    count = int(tracker.partition_count_snapshot) if tracker is not None else 0
    seeded = (
        await asyncio.to_thread(
            _seed_prior_agent_id_for_upgrade,
            store,
            team_id=team_id,
            named_agent_type=agent_type,
            usable=usable,
            partition_count=count,
            used_ids=used_ids,
            tracker=tracker,
            host_runtime=host_runtime,
        )
        if tracker is not None and usable
        else None
    )
    current_id = str(getattr(agent, "id", "") or "").strip()
    if seeded is not None:
        candidate = seeded
    elif (
        _is_valid_agent_id(current_id)
        and current_id not in used_ids
        and (not usable or _agent_partition(team_id, current_id, count) in usable)
    ):
        candidate = current_id
    elif tracker is not None and usable:
        candidate = _draw_unused_agent_id(host, exclude_ids=used_ids)
    else:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    saved, claimed_candidate = await _claim_first_stable_id(
        store,
        host,
        team_id=team_id,
        identity_slot=identity_slot,
        host_runtime=host_runtime,
        agent_type=agent_type,
        role=role,
        candidate=candidate,
        seeded=seeded,
        tracker=tracker,
        usable=usable,
        now_iso=now_iso,
        logger=logger,
    )
    part_out = _agent_partition(team_id, saved.agent_id, count) if tracker is not None and count > 0 else None
    action = "assigned" if saved.agent_id == claimed_candidate else "reused"
    logger.info(
        "Resolved configured agent stable ID. event=stable_agent_id_%s team=%s slot=%s "
        "agent_id=%s partition=%s seeded_from_upgrade=%s",
        action,
        team_id,
        identity_slot,
        saved.agent_id,
        part_out if part_out is not None else "-",
        seeded is not None and saved.agent_id == seeded,
    )
    return StableAgentIdResolution(
        agent_id=saved.agent_id,
        identity_slot=identity_slot,
        role=role,
        action=action,
        partition=part_out,
    )


def configured_startup_worker_slots(agent: Any) -> Optional[frozenset[str]]:
    """Compute configured startup worker stable-identity slots using the launcher's single source of truth (C10, C15)."""

    raw_config_path = getattr(agent, "instance_config_path", None)
    if not raw_config_path:
        return None
    config_path = Path(str(raw_config_path)).expanduser()
    if not config_path.exists():
        return None
    try:
        from runtime_settings.instance_config import GatewayInstanceConfig, configured_startup_agent_labels

        instance_config = GatewayInstanceConfig.load_for_process(config_path)
    except Exception:
        _LOGGER.debug(
            "Could not load instance config for startup worker slot reconciliation. "
            "event=stable_agent_id_slot_config_unreadable path=%s",
            config_path,
            exc_info=True,
        )
        return None

    labels = configured_startup_agent_labels(instance_config, logger=_LOGGER)
    return frozenset(worker_identity_slot(agent_host_runtime(label), agent_type) for label, agent_type in labels)


def retire_removed_configured_slots(
    agent: Any,
    *,
    active_slots: Optional[Collection[str]] = None,
    now: Optional[str] = None,
    logger: logging.Logger = _LOGGER,
) -> list[StableAgentIdentityRow]:
    """Retire persisted worker identity slots no longer present in configuration (C10)."""

    store = _runtime_state_store(agent)
    team_id = str(getattr(agent, "team_id", "") or "").strip()
    if store is None or not team_id:
        return []
    resolved_slots = (
        frozenset(active_slots)
        if active_slots is not None
        else configured_startup_worker_slots(agent)
    )
    if resolved_slots is None:
        return []
    retire_fn = getattr(store, "retire_unconfigured_stable_agent_identities", None)
    if not callable(retire_fn):
        return []
    retired = list(
        retire_fn(
            team_id=team_id,
            active_slots=sorted(resolved_slots),
            role=ROLE_WORKER,
            now=now,
        )
    )
    for row in retired:
        logger.info(
            "Retired stable agent identity for removed configured worker slot. "
            "event=stable_agent_id_retired_unconfigured team=%s slot=%s agent_id=%s agent_type=%s",
            team_id,
            row.identity_slot,
            row.agent_id,
            row.named_agent_type,
        )
    return retired


__all__ = [
    "ROLE_LEAD",
    "ROLE_WORKER",
    "StableAgentIdResolution",
    "agent_host_runtime",
    "configured_startup_worker_slots",
    "get_persisted_active_stable_agent_id",
    "is_restarting_active_stable_agent",
    "lead_identity_slot",
    "lookup_persisted_stable_agent_id",
    "resolve_stable_agent_id",
    "retire_removed_configured_slots",
    "stable_identity_slot",
    "worker_identity_slot",
]
