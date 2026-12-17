"""Start workers while delegated tasks wait; tell TeamArchitect when limits bite.

Delegated tasks wait in their worker type's shared queue until a free worker
takes one (ADR-019). This controller is trusted code, not a model. It runs in
the team host's startup loop (``schedule_worker_controller.local_schedule_runtime_loop``),
independent of TeamArchitect's model, current task and paused state. Every pass,
for each registered worker type, it reads:

- from NATS, the type's protocol 1 pool consumer on ``UA1_POOL_WORK_<team>``
  via ``CONSUMER.INFO`` only: tasks waiting, idle workers asking for work,
  tasks handed out but not yet admitted, and how long the oldest task waited
  (tracked across passes without ``STREAM.MSG.GET`` and combined with open
  queued records in ``DelegatedTaskRepository``);
- from launch records and this process's registry: workers running, starting,
  of unknown state (they hold capacity), draining or waiting out a model
  provider's limit;
- the type's pool size and the team's (``custom_agents.worker_pool_limits``).

and decides (``decide``):

- tasks waiting and no worker of the type: start one at once;
- tasks waiting, no idle worker asking, the oldest waited
  ``scale_up_wait_seconds``: start up to the pool size, the team limit and
  ``max_starts_per_pass``;
- a worker of the type is waiting out a provider limit: start none;
- the type's latest starts failed (``start_history``): wait
  ``start_failure_backoff_seconds`` after the last failure, twice as long for
  each further failure in a row, up to ``start_failure_max_backoff_seconds``
  (capped at ``START_FAILURE_MEMORY_SECONDS``; ``start_failure_memory`` widens
  the failure-history lookback past ``START_FAILURE_MEMORY`` when needed so
  consecutive failures at max backoff still count toward ``start_failed``
  incidents); then start exactly one, and none while that one is still starting
  (``_held_after_failed_starts``; a hung start, ``HUNG_START_MARGIN``, no
  longer holds);
- more workers than the pool size (TeamArchitect lowered it): idle ones leave
  now, busy ones stop asking for work and leave when they hold none.

Problems become incidents (``storage.worker_pool_repository``) that
``custom_agents.worker_pool_reviews`` turns into reviews for TeamArchitect and,
when they keep coming back, notices for administrators: a pool or the team at
``capacity_warning_ratio`` of its limit while tasks wait (``capacity``), a type
whose provider keeps refusing calls (``provider_limited``), and workers that
could not be started (``start_failed``: ``START_FAILURES_BEFORE_REVIEW`` starts
in a row failed while tasks wait, or as many refusals in a row before a start
was recorded, ``_note_refusal_before_record``; at once when the hourly start
limit refused a start).

A type whose protocol 1 pool consumer NATS refuses to inspect (a lasting refusal
code, not a timeout or a 503 answer) or whose consumer stays missing across
consecutive passes is left out of the pass's observations; it is shown in the
pool view (``pool_views``) and reported from the second unavailable pass in a
row (``_report_unavailable_queues``).

A start counts as failed when the worker never became ready for a reason that
says something about its type: it crashed, its startup timed out, or the
launcher refused it (its start record ends ``failed`` with the reason,
``custom_agents.agent_instantiation_service``). Starts the runtime ended (a
stop, restart cleanup), starts ended by an edit made while they started (a
schedule's policy, the definition, a limit, a schedule's own startup timeout)
and records an older release wrote without a reason or with its free error
text do not count (``counts_as_failed_start``). A start counts as
successful only once its worker is ready. Until 2026-11-19 an accepted start
counted as success at once, and the controller started a new worker every pass
while each one crashed at start (the work stream had reached its NATS consumer
limit). It made 60 starts in six minutes, and the hourly start limit then
refused every start. TeamArchitect saw only that refusal, not the crash. The
hourly-limit refusal is now logged when it begins and when it ends (a worker
started, or no tasks wait), and the review and the notice name the failure.

Pool workers serve every person's tasks; their starts are recorded for the
team's pool service identity (``pool_launch_owner``), and access stays decided
per call for each task's person.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from functools import partial
from typing import Any, Iterable, Optional

from ua_kernel.agent_roles import HostRuntime

from custom_agents.agent_instantiation_service import (
    LAUNCHER_REJECTED_START,
    WORKER_QUEUE_UNAVAILABLE,
    counts_as_failed_start,
    nats_refusal_in,
    queue_failure_reason,
    shown_reason,
)
from custom_agents.contract_drain_state import is_contract_draining
from custom_agents.worker_pool_limits import PoolLimit, team_limit, type_limit, worker_pool_repository
from custom_messages.contracts.runtime_v1 import TEAM_ARCHITECT_AGENT_TYPE
from custom_messages.contracts.schedule_worker_v1 import (
    AUTOMATIC_WORKER_CAPACITY_LIMIT,
    TEAM_WORKER_CAPACITY_LIMIT,
    WORKER_LAUNCH_RATE_LIMIT,
    AgentLaunchState,
    AgentLaunchV1,
)
from custom_transport.nats_adapter import ConsumerQueueState, protocol1_pool_queue_state
from id_generation import new_id
from runtime_settings.worker_pools import START_FAILURE_MEMORY, WorkerPoolsConfig
from storage.agent_launch_repository import ACTIVE_LAUNCH_STATES, AgentLaunchRepository
from storage.delegated_task_repository import DELEGATED_QUEUED, DelegatedTaskRepository
from storage.worker_pool_repository import (
    INCIDENT_CAPACITY,
    INCIDENT_PROVIDER_LIMITED,
    INCIDENT_START_FAILED,
    POOL_FAILED_STARTS,
    POOL_HUNG_STARTS,
    POOL_LAST_START_FAILURE,
    POOL_LAST_UNCOUNTED_END,
    POOL_QUEUE_UNAVAILABLE,
    POOL_UNCOUNTED_ENDS,
    TEAM_SCOPE,
)

logger = logging.getLogger(__name__)

POOL_LAUNCH_OWNER_PREFIX = "worker_pool:"
# Start refusals that only mean "the limit was reached meanwhile", not a fault.
_CAPACITY_REFUSALS = frozenset({AUTOMATIC_WORKER_CAPACITY_LIMIT, TEAM_WORKER_CAPACITY_LIMIT})


@dataclass(frozen=True)
class StartHistory:
    """How a worker type's latest starts ended, newest first, up to its last ready worker."""

    failures_in_row: int = 0
    last_failure_at: Optional[datetime] = None
    last_failure_reason: Optional[str] = None
    # A worker of the type became ready after the last failure.
    recovered: bool = False
    # Starts since the last ready worker that ended for a reason that does not
    # count (``counts_as_failed_start``), and the newest such reason (None for
    # a record an older release wrote without one or with its free error
    # text). Shown, so that an end which repeats is still visible although it
    # holds nothing back.
    uncounted_ends: int = 0
    last_uncounted_reason: Optional[str] = None
    # Starts of the type that never became ready and have not ended yet
    # (reserved, starting, or unknown without ready_at_utc), and among the
    # unknown ones those that have stayed so past ``hung_before``: hung, they
    # no longer hold the next start (``_unfinished_starts``).
    starts_in_progress: int = 0
    hung_starts: int = 0


def start_history(
    launches: Iterable[AgentLaunchV1],
    agent_type: str,
    *,
    since: Optional[datetime] = None,
    hung_before: Optional[datetime] = None,
) -> StartHistory:
    """Failed starts of ``agent_type`` since its last worker that became ready.

    Starts from every source count (pool, scheduled, manual): a type whose
    workers crash at start fails for all of them. Starts still in progress are
    skipped, and so are ends that say nothing about the type (restart cleanup,
    the runtime stopping, an edit during the start, a record without a reason
    or with an older release's free error text); a start that became ready
    ends the count.

    Starts whose record last changed before ``since`` are not read: for a
    failed start that is when it ended, not when it was made, so two starts
    that each hang for 30 minutes until their startup timeout still count as
    two in a row (review finding C17). The newest failure is the one that
    ended last. A worker of the type that became ready clears the failures
    before it (``_ended_since_ready``).
    """

    of_type = [
        record
        for record in launches
        if record.named_agent_type == agent_type and (since is None or record.updated_at_utc >= since)
    ]
    # Starts in progress and hung ones are read from the window too: a start
    # that became unknown over an hour ago is no longer named as hung (it
    # still takes its slot, shown as workers_unknown; review finding RC-4).
    in_progress, hung = _unfinished_starts(of_type, hung_before)
    ready = [record for record in of_type if record.ready_at_utc is not None]
    ended = _ended_since_ready(of_type, ready)
    failed = [record for record in ended if counts_as_failed_start(record.reason)]
    uncounted = [record for record in ended if not counts_as_failed_start(record.reason)]
    newest_failure = max(failed, key=lambda record: record.updated_at_utc, default=None)
    newest_uncounted = max(uncounted, key=lambda record: record.updated_at_utc, default=None)
    return StartHistory(
        failures_in_row=len(failed),
        last_failure_at=newest_failure.updated_at_utc if newest_failure else None,
        last_failure_reason=newest_failure.reason if newest_failure else None,
        recovered=bool(ready) and not failed,
        uncounted_ends=len(uncounted),
        # An older release's free error text is never shown (shown_reason).
        last_uncounted_reason=shown_reason(newest_uncounted.reason) if newest_uncounted else None,
        starts_in_progress=in_progress,
        hung_starts=hung,
    )


def _ended_since_ready(
    records: list[AgentLaunchV1], ready: list[AgentLaunchV1]
) -> list[AgentLaunchV1]:
    """Starts that failed after the type's last success: the ones a ready worker has not cleared.

    A failed start counts only when it ended after the latest readiness and
    its start was made after the newest start that became ready. The first
    keeps a newer start's crash from outliving older workers that became
    ready after it (review finding GEN-1, round 3). The second keeps a start
    that hung before a newer worker became ready, and was settled later
    (after its thread ended, or at a restart), from counting as a new failure.
    """

    latest_ready_at = max((record.ready_at_utc for record in ready if record.ready_at_utc), default=None)
    newest_ready_start = max((record.created_at_utc for record in ready), default=None)
    return [
        record
        for record in records
        if record.state == AgentLaunchState.FAILED
        and record.ready_at_utc is None
        and (latest_ready_at is None or record.updated_at_utc > latest_ready_at)
        and (newest_ready_start is None or record.created_at_utc > newest_ready_start)
    ]


# A start the launcher stopped (its startup timeout passed, or its start was
# revoked) or cannot check is "unknown". Unknown and never ready for longer
# than this, it is hung: it no longer holds the next start of its type, and the
# pool view and the start_failed and capacity texts name it. Longer than the default start
# lease (120 s), so a stopped start whose thread already ended settles before it
# is called hung; the saved lease is used when it is longer
# (WorkerPoolController.observe). An unknown record is never renewed, so its
# last change is when it became unknown. Before 2026-11-20 such a start held
# the type's starts for up to an hour without saying so (review finding RC-1).
# A hung start is named until an hour after it became unknown (start_history
# reads the hour's records), so a start lease close to an hour shortens or
# removes the time it is named; it still shows in workers_unknown.
# A fixed value (not a setting).
HUNG_START_MARGIN = timedelta(minutes=5)


def hung_cutoff(now: datetime, lease_seconds: float) -> datetime:
    """Unknown starts unchanged since before this are hung: ``HUNG_START_MARGIN``, or the lease when longer."""

    return now - max(HUNG_START_MARGIN, timedelta(seconds=lease_seconds))


def _unfinished_starts(
    records: Iterable[AgentLaunchV1], hung_before: Optional[datetime]
) -> tuple[int, int]:
    """(starts in progress, hung starts) among records that never became ready and have not ended.

    A start still reserved or starting always counts as in progress: the
    launcher stops it at its own startup timeout (a schedule's may be longer
    than its type's). Only an unknown one unchanged since before
    ``hung_before`` is hung.
    """

    in_progress = hung = 0
    for record in records:
        if record.state not in ACTIVE_LAUNCH_STATES or record.ready_at_utc is not None:
            continue
        if (
            hung_before is not None
            and record.state == AgentLaunchState.UNKNOWN
            and record.updated_at_utc < hung_before
        ):
            hung += 1
        else:
            in_progress += 1
    return in_progress, hung


def start_retry_seconds(
    failures_in_row: int,
    *,
    initial_seconds: float,
    max_seconds: float,
) -> float:
    """How long after the last failed start the next start of the type waits."""

    if failures_in_row <= 0:
        return 0.0
    # Bounded exponent: the wait reaches its maximum long before this.
    doubled = initial_seconds * 2 ** min(failures_in_row - 1, 30)
    return float(min(doubled, max_seconds))


def start_failure_memory(
    settings: WorkerPoolsConfig, *, lease_seconds: float = 0.0
) -> timedelta:
    """How far back ``start_history`` reads failed starts for ``settings``.

    At least ``START_FAILURE_MEMORY`` (one hour), widened when
    ``start_failure_max_backoff_seconds`` plus startup time would otherwise let
    an earlier failure expire before a retry fails or across consecutive
    max-backoff waits while a ``start_failed`` incident is open.
    """

    startup_margin = max(HUNG_START_MARGIN, timedelta(seconds=max(0.0, lease_seconds)))
    backoff_window = (
        timedelta(seconds=2 * settings.start_failure_max_backoff_seconds) + startup_margin
    )
    return max(START_FAILURE_MEMORY, backoff_window)


def start_retry_in(
    history: StartHistory,
    now: datetime,
    *,
    settings: WorkerPoolsConfig,
) -> float:
    """Seconds until the next start of the type may begin after its failed starts (0 when it may now)."""

    if history.last_failure_at is None:
        return 0.0
    since_failure = (now - history.last_failure_at).total_seconds()
    wait = start_retry_seconds(
        history.failures_in_row,
        initial_seconds=settings.start_failure_backoff_seconds,
        max_seconds=settings.start_failure_max_backoff_seconds,
    )
    return max(0.0, wait - since_failure)


# A start_failed incident (TeamArchitect's review and administrators' notice)
# opens once this many starts of a type failed in a row while tasks wait; the
# hourly start limit's refusal opens it at once. One failure only holds the
# next start for the wait and is logged (event=worker_start_failed): until
# 2026-11-20 one passing failure opened a review and an immediate notice, then
# a recovery notice (the lead's decision on review finding CRIT-2).
START_FAILURES_BEFORE_REVIEW = 2


def pool_launch_owner(team_id: str) -> str:
    """Whom a pool worker's start is recorded for: the team's pool, not a person."""

    return f"{POOL_LAUNCH_OWNER_PREFIX}{team_id}"


@dataclass(frozen=True)
class PoolObservation:
    """One worker type's queue and workers at one moment."""

    agent_type: str
    waiting: int
    asking: int
    unacknowledged: int
    oldest_wait_seconds: Optional[float]
    running: int
    starting: int
    unknown: int
    draining: int
    cooling_down: int
    limit: PoolLimit
    observed_at: datetime
    # Failed starts of the type since its last ready worker (``start_history``),
    # and how long the next start still waits.
    failed_starts_in_row: int = 0
    last_start_failure: Optional[str] = None
    start_retry_in_seconds: float = 0.0
    # A worker of the type became ready after its last failed start.
    start_recovered: bool = False
    # Starts of the type that never became ready and have not ended yet; after
    # failures, the next start waits for them (``_held_after_failed_starts``).
    starts_in_progress: int = 0
    # Starts that ended for a reason that does not count, and the newest one.
    uncounted_start_ends: int = 0
    last_uncounted_start_end: Optional[str] = None
    # Starts that are hung (``HUNG_START_MARGIN``); they still take a slot.
    hung_starts: int = 0

    @property
    def active(self) -> int:
        return self.running + self.starting + self.unknown

    def as_dict(self) -> dict[str, Any]:
        return {
            "agent_type": self.agent_type,
            "tasks_waiting": self.waiting,
            "idle_workers_asking": self.asking,
            "tasks_handed_out_not_admitted": self.unacknowledged,
            "oldest_wait_seconds": None
            if self.oldest_wait_seconds is None
            else round(self.oldest_wait_seconds, 1),
            "workers_running": self.running,
            "workers_starting": self.starting,
            "workers_unknown": self.unknown,
            "workers_draining": self.draining,
            "workers_waiting_out_provider_limit": self.cooling_down,
            "pool_size": self.limit.as_dict(),
            POOL_FAILED_STARTS: self.failed_starts_in_row,
            POOL_LAST_START_FAILURE: self.last_start_failure,
            "next_start_waits_seconds": round(self.start_retry_in_seconds, 1),
            POOL_UNCOUNTED_ENDS: self.uncounted_start_ends,
            POOL_LAST_UNCOUNTED_END: self.last_uncounted_start_end,
            POOL_HUNG_STARTS: self.hung_starts,
            "observed_at": self.observed_at.isoformat(),
        }


@dataclass(frozen=True)
class PoolDecision:
    """What one pass does for one worker type, and why (plain words)."""

    starts: int
    reason: str
    at_capacity: bool = False
    provider_blocked: bool = False
    surplus: int = 0


def capacity_threshold(limit: int, ratio: float) -> int:
    """Workers at which a limit counts as reached (95% of 4 is 4; of 32 is 31)."""

    return math.ceil(ratio * limit) if limit > 0 else 0


def decide(
    observation: PoolObservation,
    *,
    team_active: int,
    team_limit_value: int,
    settings: WorkerPoolsConfig,
) -> PoolDecision:
    """Pure decision for one worker type (see the module docstring)."""

    limit = observation.limit.effective
    surplus = max(0, observation.running - observation.draining - limit)
    if observation.waiting <= 0:
        return PoolDecision(0, "no tasks waiting", surplus=surplus)
    long_wait = (observation.oldest_wait_seconds or 0.0) >= settings.scale_up_wait_seconds
    at_capacity = long_wait and observation.active >= capacity_threshold(
        limit, settings.capacity_warning_ratio
    )
    if observation.cooling_down:
        return PoolDecision(
            0,
            "a worker of this type is waiting out the model provider's limit; more workers would make it worse",
            at_capacity=at_capacity,
            provider_blocked=True,
            surplus=surplus,
        )
    if not settings.enabled:
        return PoolDecision(0, "worker pools are turned off", at_capacity=at_capacity, surplus=surplus)
    held = _held_after_failed_starts(observation)
    if held is not None:
        return PoolDecision(0, held, at_capacity=at_capacity, surplus=surplus)
    room = min(limit - observation.active, team_limit_value - team_active)
    if room <= 0:
        reason = (
            "the team is at its worker limit"
            if team_limit_value - team_active <= 0
            else "the pool is at its size"
        )
        return PoolDecision(0, reason, at_capacity=long_wait, surplus=surplus)
    if observation.active == 0:
        return PoolDecision(1, "tasks wait and no worker of this type runs", at_capacity=at_capacity)
    if observation.asking == 0 and long_wait:
        wanted = max(0, observation.waiting - observation.starting)
        # After failed starts, one try at a time (review finding CONC-3).
        per_pass = 1 if observation.failed_starts_in_row else settings.max_starts_per_pass
        starts = min(wanted, room, per_pass)
        return PoolDecision(
            starts,
            "tasks waited with no free worker" + _hung_note(observation),
            at_capacity=at_capacity,
            surplus=surplus,
        )
    return PoolDecision(0, "workers are free or starting", at_capacity=at_capacity, surplus=surplus)


def _hung_note(observation: PoolObservation) -> str:
    """Names hung starts in a decision that starts workers past them, or "" (review finding RC-5).

    Only appended to the reason that starts workers: the at-size reasons are
    compared by value elsewhere (custom_agents.delegation_wake).
    """

    if not observation.hung_starts:
        return ""
    return f"; {observation.hung_starts} hung start(s) no longer hold the next one"


def _held_after_failed_starts(observation: PoolObservation) -> Optional[str]:
    """Why no start of a type is made after its failed starts, or None when one may be.

    While the wait after the last failure runs, none; once it ended, exactly
    one, and none while that one (or any start of the type that never became
    ready) is still in progress. Before 2026-11-20 the controller started up
    to ``max_starts_per_pass`` workers when the wait ended while a retry was
    still starting (review finding CONC-3).
    """

    if not observation.failed_starts_in_row:
        return None
    failed = (
        f"the last {observation.failed_starts_in_row} start(s) of this type failed "
        f"({observation.last_start_failure or 'no reason recorded'})"
    )
    if observation.start_retry_in_seconds > 0:
        return f"{failed}; the next start waits {math.ceil(observation.start_retry_in_seconds)} s"
    if observation.starts_in_progress:
        return f"{failed}; one more start is in progress, and the next waits until it is ready or fails"
    return None


def _report_start_history(observation: PoolObservation, incidents: Any) -> None:
    """Failed starts in a row while workers are needed keep a review open; a ready worker ends it.

    Seen on every pass while the count holds, the passes that retry included,
    so an accepted start never closes the incident: only a worker that became
    ready does (``start_recovered``).
    """

    if observation.start_recovered:
        incidents.start_succeeded(observation.agent_type)
    if observation.waiting and observation.failed_starts_in_row >= START_FAILURES_BEFORE_REVIEW:
        incidents.start_failed(
            observation, observation.last_start_failure or "a worker ended before it was ready"
        )


def _rate_limit_reason(observation: PoolObservation) -> str:
    """What a refusal by the hourly start limit says: the code and what ended the type's latest starts."""

    reason = WORKER_LAUNCH_RATE_LIMIT
    if observation.failed_starts_in_row:
        return (
            f"{reason}; the last {observation.failed_starts_in_row} start(s) failed: "
            f"{observation.last_start_failure or 'no reason recorded'}"
        )
    if observation.uncounted_start_ends:
        # Not failures of the type, but they used up the hourly limit too.
        return (
            f"{reason}; no start failed, {observation.uncounted_start_ends} start(s) ended "
            f"for a reason that does not count, the latest: "
            f"{observation.last_uncounted_start_end or 'no reason recorded'}"
        )
    return reason


# A NATS answer with status 503 ("JetStream system temporarily unavailable",
# code 10008, for example while a cluster elects a leader) is temporary like a
# timeout although it carries a code, so a queue it refuses is not reported
# (critique C10, round 3).
_NATS_TEMPORARILY_UNAVAILABLE = 503


def _lasting_queue_refusal(error: BaseException) -> bool:
    """Whether NATS refused a queue for a lasting reason: a NATS refusal code, and not a 503 answer."""

    return nats_refusal_in(error) is not None and getattr(error, "code", None) != _NATS_TEMPORARILY_UNAVAILABLE


def pool_views(observations: Iterable[PoolObservation], queue_failures: dict[str, str]) -> dict[str, Any]:
    """The pool view's entries: each observed type, and each type whose queue NATS refused to create."""

    views: dict[str, Any] = {observation.agent_type: observation.as_dict() for observation in observations}
    for agent_type, reason in queue_failures.items():
        views[agent_type] = {"agent_type": agent_type, POOL_QUEUE_UNAVAILABLE: reason}
    return views


@dataclass
class _Workers:
    running: set[str] = field(default_factory=set)
    starting: set[str] = field(default_factory=set)
    unknown: set[str] = field(default_factory=set)
    draining: set[str] = field(default_factory=set)
    cooling_down: set[str] = field(default_factory=set)


def _workers_by_type(launches: Any, local: Any) -> dict[str, _Workers]:
    found: dict[str, _Workers] = {}
    for record in launches:
        if record.state not in ACTIVE_LAUNCH_STATES:
            continue
        bucket = found.setdefault(record.named_agent_type, _Workers())
        if record.state == AgentLaunchState.READY:
            bucket.running.add(record.agent_id)
        elif record.state == AgentLaunchState.UNKNOWN:
            bucket.unknown.add(record.agent_id)
        else:
            bucket.starting.add(record.agent_id)
    for status in local:
        bucket = found.setdefault(status.named_agent_type, _Workers())
        bucket.starting.discard(status.self_id)
        bucket.unknown.discard(status.self_id)
        bucket.running.add(status.self_id)
        if status.draining:
            bucket.draining.add(status.self_id)
        if status.cooling_down:
            bucket.cooling_down.add(status.self_id)
    return found


# A protocol 1 pool consumer missing on a single pass may simply be awaiting
# InstallationAuthority provisioning or rejoin; once it stays missing across
# this many consecutive passes, mark it unavailable so TeamArchitect and
# administrators are alerted.
MISSING_CONSUMER_PASSES_BEFORE_UNAVAILABLE = 2


def _missing_consumer_reason(team_id: str, agent_type: str) -> str:
    """Human-readable queue-unavailable reason when a pool consumer is missing."""

    try:
        from custom_messages.wire.queues import pool_consumer, pool_stream_name
        from custom_transport.protocol1.contract_files import transport as contract_transport

        transport = contract_transport()
        stream_name = pool_stream_name(transport, team_id)
        consumer_name = pool_consumer(transport, team_id, agent_type).name
    except Exception:  # noqa: BLE001
        stream_name = f"UA1_POOL_WORK_{team_id}"
        consumer_name = f"pool~{team_id}~{agent_type}"
    return (
        f"{WORKER_QUEUE_UNAVAILABLE}: protocol 1 pool consumer {consumer_name} "
        f"is not provisioned on {stream_name}"
    )


def _oldest_queued_delegated_by_type(records: Iterable[Any]) -> dict[str, datetime]:
    """Oldest queued pool delegation timestamp per agent type from ``DelegatedTaskRepository``."""

    oldest: dict[str, datetime] = {}
    for record in records:
        if (
            getattr(record, "status", None) != DELEGATED_QUEUED
            or not getattr(record, "named_agent_type", None)
            or getattr(record, "target_agent_name", None)
        ):
            continue
        published = getattr(record, "published_at_utc", None)
        if published is None:
            continue
        if published.tzinfo is None:
            published = published.replace(tzinfo=timezone.utc)
        agent_type = str(record.named_agent_type)
        existing = oldest.get(agent_type)
        if existing is None or published < existing:
            oldest[agent_type] = published
    return oldest


class _HostNotJoinedError(RuntimeError):
    """Raised internally when a process's protocol 1 host is not connected yet."""


def _host_is_joined(host: HostRuntime | Any) -> bool:
    """Whether ``host`` has completed ``host.join`` and holds a live NATS connection.

    Matches ``AgentProcessHost.cannot_ask`` so startup passes before ``joined_event`` is set
    or while ``MessageHost.live`` is still ``None`` defer cleanly instead of querying
    unprovisioned consumers or invoking ``MessageHost.identity``'s ``live is not None`` assertion.
    """

    joined_event = host.joined_event if hasattr(host, "joined_event") else None
    if joined_event is not None and not joined_event.is_set():
        return False
    msg_host = getattr(host, "host", None) if hasattr(host, "host") else host
    if msg_host is None or getattr(msg_host, "nc", None) is None:
        return False
    if hasattr(msg_host, "live") and msg_host.live is None:
        return False
    return True


def _host_identity(msg_host: Any) -> Any:
    """Read a joined host's identity without invoking ``MessageHost.identity`` before ``live`` exists."""

    if msg_host is None:
        return None
    if hasattr(msg_host, "live"):
        live = msg_host.live
        return getattr(live, "identity", None) if live is not None else None
    return getattr(msg_host, "identity", None)


class WorkerPoolController:
    def __init__(self, agent: Any) -> None:
        self.agent = agent
        # The worker types of the current pass (set by observe), and those among
        # them whose protocol 1 pool consumer could not be inspected or stayed missing.
        self.registered_types: set[str] = set()
        self.queue_failures: dict[str, str] = {}
        self.runtime = agent.task_manager.operations_runtime
        self.team_id = str(agent.team_id)

    def _adapter(self) -> Any:
        return self.agent._ensure_nats_transport_adapter()

    def _protocol1_host(self) -> Any:
        from custom_agents.agent_requests import process_host

        host = getattr(self.agent, "_protocol1_host", None)
        if host is None:
            candidate = process_host()
            if candidate is not None and getattr(candidate, "team", None) == self.team_id:
                host = candidate
        return host

    def _wait_started_at(self) -> dict[str, datetime]:
        tracked = getattr(self.agent, "_pool_wait_started_at", None)
        if tracked is None:
            tracked = {}
            setattr(self.agent, "_pool_wait_started_at", tracked)
        return tracked

    def _missing_consumers_in_row(self) -> dict[str, int]:
        counts = getattr(self.agent, "_pool_missing_consumers_in_row", None)
        if counts is None:
            counts = {}
            setattr(self.agent, "_pool_missing_consumers_in_row", counts)
        return counts

    def _worker_types(self, limits: Any) -> list[str]:
        local_runtime = self.agent._local_team_runtime
        denied = set(limits.denied_agent_types)
        return sorted(
            agent_type
            for agent_type in local_runtime.agent_types()
            if agent_type != TEAM_ARCHITECT_AGENT_TYPE and agent_type not in denied
        )

    async def _fetch_pool_queue_state(
        self, host: Any, agent_type: str
    ) -> Optional[ConsumerQueueState]:
        if host is not None:
            from custom_agents.agent_requests import host_loop_runner
            from protocol1_durable.durable_outbox import jetstream_for_host

            runner = host_loop_runner(host)

            async def _read_on_host_loop() -> Optional[ConsumerQueueState]:
                if not _host_is_joined(host):
                    raise _HostNotJoinedError(f"protocol 1 host for team {self.team_id} has not joined yet")
                msg_host = getattr(host, "host", None) if hasattr(host, "host") else host
                js = jetstream_for_host(msg_host)
                return await protocol1_pool_queue_state(js, self.team_id, agent_type)

            if runner is not None:
                marshaled: Optional[ConsumerQueueState] = await runner(_read_on_host_loop())
                return marshaled
            return await _read_on_host_loop()

        adapter_state: Optional[ConsumerQueueState] = await self._adapter().protocol1_pool_queue_state(
            agent_type
        )
        return adapter_state

    async def _rejoin_if_uncertified_pool_type(self, host: Any, agent_type: str) -> bool:
        """If ``agent_type`` is missing from ``host``'s certificate, proactively rejoin once (C10)."""

        if not _host_is_joined(host):
            return False
        ensure_fn = getattr(host, "ensure_pool_type_granted", None)
        if not callable(ensure_fn):
            return False
        msg_host = getattr(host, "host", None) if hasattr(host, "host") else host
        identity = _host_identity(msg_host)
        certificate = getattr(identity, "certificate", None)
        certified = frozenset(getattr(certificate, "agent_types", ()) or ())
        if agent_type in certified:
            return False
        try:
            return bool(await ensure_fn(agent_type))
        except Exception:  # noqa: BLE001
            logger.debug(
                "Host rejoin check for missing pool consumer failed; continuing. "
                "event=worker_pool_rejoin_failed team_id=%s agent_type=%s",
                self.team_id,
                agent_type,
                exc_info=True,
            )
            return False

    async def _inspect_pool_queue(
        self, host: Any, agent_type: str
    ) -> Optional[ConsumerQueueState]:
        """Inspect ``agent_type``'s protocol 1 pool consumer via ``CONSUMER.INFO`` only."""

        try:
            state = await self._fetch_pool_queue_state(host, agent_type)
            if state is None and host is not None:
                if await self._rejoin_if_uncertified_pool_type(host, agent_type):
                    state = await self._fetch_pool_queue_state(host, agent_type)
        except _HostNotJoinedError:
            logger.debug(
                "Protocol 1 host disconnected before pool consumer inspection completed; retrying next pass. "
                "event=worker_pool_host_not_joined team_id=%s agent_type=%s",
                self.team_id,
                agent_type,
            )
            return None
        except ValueError as exc:
            logger.warning(
                "Skipping worker pool inspection for an agent type outside the protocol 1 contract. "
                "event=worker_pool_queue_invalid_type team_id=%s agent_type=%s error=%s",
                self.team_id,
                agent_type,
                exc,
            )
            return None
        except Exception as exc:
            logger.warning(
                "Could not inspect a worker type's protocol 1 pool queue; retrying next pass. "
                "event=worker_pool_queue_inspect_failed team_id=%s agent_type=%s",
                self.team_id,
                agent_type,
                exc_info=True,
            )
            # Only a lasting refusal by NATS (an error code, such as 10026 or 403)
            # is this type's problem and is reported (_report_unavailable_queues).
            # An error without a code (a timeout, a lost connection) or a 503 answer
            # is a temporary connection problem: logged here every pass, not reported.
            if _lasting_queue_refusal(exc):
                self.queue_failures[agent_type] = queue_failure_reason(exc)
            return None

        missing_counts = self._missing_consumers_in_row()
        if state is None:
            missing_counts[agent_type] = missing_counts.get(agent_type, 0) + 1
            logger.warning(
                "Protocol 1 worker pool consumer is not provisioned yet; retrying next pass. "
                "event=worker_pool_queue_missing team_id=%s agent_type=%s consecutive_misses=%d",
                self.team_id,
                agent_type,
                missing_counts[agent_type],
            )
            if missing_counts[agent_type] >= MISSING_CONSUMER_PASSES_BEFORE_UNAVAILABLE:
                self.queue_failures[agent_type] = _missing_consumer_reason(self.team_id, agent_type)
            return None

        missing_counts.pop(agent_type, None)
        return state

    def _oldest_wait_seconds(
        self,
        agent_type: str,
        state: ConsumerQueueState,
        *,
        now: datetime,
        oldest_queued_by_type: dict[str, datetime],
    ) -> Optional[float]:
        """Track backlog age across passes without ``STREAM.MSG.GET`` (C05)."""

        wait_started = self._wait_started_at()
        if state.waiting == 0 and state.unacknowledged == 0:
            wait_started.pop(agent_type, None)
            return None
        # Keep the first-seen timestamp until the queue empties so completing
        # one of N queued tasks never resets the backlog's wait age.
        first_seen = wait_started.setdefault(agent_type, now)
        queued_oldest = oldest_queued_by_type.get(agent_type)
        oldest_at = min(first_seen, queued_oldest) if queued_oldest is not None else first_seen
        return max(0.0, (now - oldest_at).total_seconds())

    async def observe(self, settings: WorkerPoolsConfig) -> tuple[list[PoolObservation], int, PoolLimit]:
        """Every registered worker type's queue and workers, plus the team's totals.

        Also sets ``registered_types``: the pass's worker types, observed or
        not (a queue that cannot be read this pass leaves its type out of the
        observations only).
        """

        # Read at call time, like the launcher does: the saved settings change
        # while the runtime runs.
        from custom_agents.agent_instantiation_service import current_worker_limits

        now = datetime.now(timezone.utc)
        # The agent goes inside the operation (partial), never as an argument: the
        # lane copies arguments, and the agent holds locks and running tasks.
        limits = await self.runtime.run(partial(current_worker_limits, self.agent))
        hung_before = hung_cutoff(now, limits.lease_seconds)
        storage_settings = self.agent.task_manager.storage_settings
        launches = await self.runtime.run(AgentLaunchRepository(storage_settings).list, self.team_id)
        open_delegated = await self.runtime.run(
            DelegatedTaskRepository(storage_settings).list_open_for_team, self.team_id
        )
        oldest_queued_by_type = _oldest_queued_delegated_by_type(open_delegated)
        local = self.agent._local_team_runtime.local_workers(self.team_id)
        workers = _workers_by_type(launches, local)
        team_active = sum(
            len(bucket.running | bucket.starting | bucket.unknown) for bucket in workers.values()
        )
        team = await self.runtime.run(partial(team_limit, self.agent, settings, now=now))
        self.registered_types = set(self._worker_types(limits))

        host = self._protocol1_host()
        if host is not None and not _host_is_joined(host):
            logger.debug(
                "Protocol 1 host has not joined yet; deferring pool queue observation. "
                "event=worker_pool_host_not_joined team_id=%s",
                self.team_id,
            )
            return [], team_active, team

        observations = []
        for agent_type in sorted(self.registered_types):
            state = await self._inspect_pool_queue(host, agent_type)
            if state is None:
                continue
            oldest_wait = self._oldest_wait_seconds(
                agent_type,
                state,
                now=now,
                oldest_queued_by_type=oldest_queued_by_type,
            )
            bucket = workers.get(agent_type, _Workers())
            failure_window = start_failure_memory(settings, lease_seconds=limits.lease_seconds)
            history = start_history(
                launches, agent_type, since=now - failure_window, hung_before=hung_before
            )
            observations.append(
                PoolObservation(
                    agent_type=agent_type,
                    waiting=state.waiting,
                    asking=state.asking,
                    unacknowledged=state.unacknowledged,
                    oldest_wait_seconds=oldest_wait,
                    running=len(bucket.running),
                    starting=len(bucket.starting),
                    unknown=len(bucket.unknown),
                    draining=len(bucket.draining),
                    cooling_down=len(bucket.cooling_down),
                    limit=await self.runtime.run(
                        partial(type_limit, self.agent, agent_type, settings, now=now)
                    ),
                    observed_at=now,
                    failed_starts_in_row=history.failures_in_row,
                    last_start_failure=history.last_failure_reason,
                    start_retry_in_seconds=start_retry_in(history, now, settings=settings),
                    start_recovered=history.recovered,
                    starts_in_progress=history.starts_in_progress,
                    uncounted_start_ends=history.uncounted_ends,
                    last_uncounted_start_end=history.last_uncounted_reason,
                    hung_starts=history.hung_starts,
                )
            )
        return observations, team_active, team

    async def reconcile(self) -> None:
        from custom_agents.worker_pool_reviews import WorkerPoolIncidents
        from custom_agents.worker_pool_settings import current_worker_pool_settings

        try:
            settings = current_worker_pool_settings(self.agent)
        except ValueError:
            logger.exception(
                "The worker pool settings are not valid; no workers are started until they "
                "are fixed. event=worker_pool_settings_invalid team_id=%s",
                self.team_id,
            )
            return
        observations, team_active, team = await self.observe(settings)
        incidents = WorkerPoolIncidents(self.agent, settings)
        self.agent._worker_pool_snapshot = {
            "observed_at": datetime.now(timezone.utc).isoformat(),
            "team": {"workers_active": team_active, "limit": team.as_dict()},
            "pools": pool_views(observations, self.queue_failures),
        }
        for observation in observations:
            decision = decide(
                observation,
                team_active=team_active,
                team_limit_value=team.effective,
                settings=settings,
            )
            self.agent._worker_pool_snapshot["pools"][observation.agent_type]["decision"] = asdict(decision)
            _report_start_history(observation, incidents)
            started = await self._start(observation, decision, incidents)
            team_active += started
            if decision.surplus:
                await self._drain(observation.agent_type, decision.surplus)
            await incidents.observe_type(observation, decision)
        self._report_unavailable_queues(incidents)
        self._forget_unregistered()
        await incidents.observe_team(observations, team_active=team_active, team=team)
        await incidents.observe_provider_limits(observations)
        await incidents.settle()
        await self.runtime.run(
            partial(
                worker_pool_repository(self.agent).prune,
                self.team_id,
                before=datetime.now(timezone.utc)
                - timedelta(hours=max(48.0, settings.recurring_incident_window_hours * 2)),
            )
        )

    async def _start(self, observation: PoolObservation, decision: PoolDecision, incidents: Any) -> int:
        if not observation.waiting:
            # No longer needed: a refusal episode of the type, if any, is over.
            self._rate_limit_ended(observation.agent_type, because="no tasks wait")
        started = 0
        refused_before_record: Optional[str] = None
        for _ in range(decision.starts):
            result = await self.runtime.run(partial(self._launch, observation.agent_type))
            if result.accepted:
                # Success is counted once the worker is ready (start_history),
                # not here: an accepted worker may still crash at start.
                started += 1
                self._rate_limit_ended(observation.agent_type, because="a worker started")
                logger.info(
                    "Started a worker for waiting delegated tasks. event=worker_pool_start "
                    "team_id=%s agent_type=%s launch_id=%s agent_id=%s waiting=%s reason=%s",
                    self.team_id,
                    observation.agent_type,
                    result.launch_id,
                    result.agent_id,
                    observation.waiting,
                    decision.reason,
                )
                continue
            if result.reason == WORKER_LAUNCH_RATE_LIMIT:
                self._rate_limited(observation, incidents)
                break
            if result.reason in _CAPACITY_REFUSALS:
                logger.info(
                    "A pool start found its limit reached. event=worker_pool_start_at_limit "
                    "team_id=%s agent_type=%s reason=%s",
                    self.team_id,
                    observation.agent_type,
                    result.reason,
                )
                break
            refused_before_record = self._refused(observation, result)
            break
        self._note_refusal_before_record(observation, refused_before_record, incidents)
        return started

    def _refused(self, observation: PoolObservation, result: Any) -> Optional[str]:
        """Log a launcher refusal of a pool start; its reason when it left no start record and counts, else None.

        A refusal that left a start record failed that record, which the next
        pass counts (``start_history``), so the two-in-a-row rule applies to it
        like to a crash. One refused before a record was reserved (for example
        the type's definition cannot be read) leaves nothing to count, so the
        controller counts it in memory (``_note_refusal_before_record``),
        unless its reason does not count (pools turned off meanwhile). A
        refusal without a reason is ``launcher_rejected_start``.
        """

        reason = str(result.reason or LAUNCHER_REJECTED_START)
        logger.error(
            "Could not start a worker for waiting delegated tasks. "
            "event=worker_pool_start_failed team_id=%s agent_type=%s status=%s reason=%s "
            "waiting=%s start_recorded=%s",
            self.team_id,
            observation.agent_type,
            result.status,
            reason,
            observation.waiting,
            result.created,
        )
        if not result.created and counts_as_failed_start(reason):
            return reason
        return None

    def _note_refusal_before_record(
        self, observation: PoolObservation, reason: Optional[str], incidents: Any
    ) -> None:
        """Count a type's refusals before a start record in a row; from the second on, report the problem.

        Nothing is recorded for such a refusal, so the count lives in memory
        (``_pool_refusals_in_row``). Any pass of the type without one (an
        accepted start, another refusal, or no start tried) ends the row. One
        refusal alone only logs: until 2026-11-20 it opened the review and an
        administrators' notice at once (review finding GEN-3, the lead's
        decision). Every refusal from the second on reports it again, so a
        lasting refusal keeps its problem open.
        """

        counts: dict[str, int] = self.agent._pool_refusals_in_row
        if reason is None:
            counts.pop(observation.agent_type, None)
            return
        counts[observation.agent_type] = counts.get(observation.agent_type, 0) + 1
        if counts[observation.agent_type] >= START_FAILURES_BEFORE_REVIEW:
            incidents.start_failed(observation, reason)

    def _report_unavailable_queues(self, incidents: Any) -> None:
        """Report registered types whose queue NATS refused to create, from the second pass in a row.

        Such a type is left out of the pass's observations, so no start is
        tried and nothing else would tell anyone (review finding GEN-3, round
        3). The row count is the one refusals before a start record use
        (``_note_refusal_before_record``); it resets once the type is observed
        again or is no longer registered.
        """

        counts: dict[str, int] = self.agent._pool_refusals_in_row
        for agent_type, reason in sorted(self.queue_failures.items()):
            counts[agent_type] = counts.get(agent_type, 0) + 1
            if counts[agent_type] >= START_FAILURES_BEFORE_REVIEW:
                incidents.queue_unavailable(agent_type, reason)

    def _forget_unregistered(self) -> None:
        """End the refusal episode, and drop tracked pool state, of types no longer registered.

        A type removed or denied while the hourly limit refused it would keep
        its mark for good, so its next episode's beginning was never logged
        (review finding RC-2). A registered type whose queue could not be read
        this pass keeps its mark and count: its episode has not ended.
        """

        registered = self.registered_types
        for agent_type in sorted(self.agent._pool_rate_limited_types - registered):
            self._rate_limit_ended(agent_type, because="no longer a worker type")
        for agent_type in set(self.agent._pool_refusals_in_row) - registered:
            del self.agent._pool_refusals_in_row[agent_type]
        wait_started = self._wait_started_at()
        for agent_type in set(wait_started) - registered:
            del wait_started[agent_type]
        missing_counts = self._missing_consumers_in_row()
        for agent_type in set(missing_counts) - registered:
            del missing_counts[agent_type]

    def _rate_limited(self, observation: PoolObservation, incidents: Any) -> None:
        """The hourly start limit refused a start: logged when it begins, reviewed at once with what ended the starts."""

        refused: set[str] = self.agent._pool_rate_limited_types
        if observation.agent_type not in refused:
            refused.add(observation.agent_type)
            logger.warning(
                "The hourly start limit refuses new workers of this type; the controller "
                "tries again each pass and logs when starts are allowed again. "
                "event=worker_pool_start_rate_limited team_id=%s agent_type=%s waiting=%s "
                "failed_starts_in_row=%s last_start_failure=%s starts_ended_not_counted=%s "
                "last_start_end_not_counted=%s",
                self.team_id,
                observation.agent_type,
                observation.waiting,
                observation.failed_starts_in_row,
                observation.last_start_failure,
                observation.uncounted_start_ends,
                observation.last_uncounted_start_end,
            )
        incidents.start_failed(observation, _rate_limit_reason(observation), hourly_start_limit=True)

    def _rate_limit_ended(self, agent_type: str, *, because: str) -> None:
        refused: set[str] = self.agent._pool_rate_limited_types
        if agent_type in refused:
            refused.discard(agent_type)
            logger.info(
                "The hourly start limit no longer holds back workers of this type. "
                "event=worker_pool_start_rate_limit_ended team_id=%s agent_type=%s because=%s",
                self.team_id,
                agent_type,
                because,
            )

    def _launch(self, agent_type: str) -> Any:
        from custom_agents.agent_instantiation_service import AgentInstantiationService

        service = AgentInstantiationService(self.agent)
        return service.launch(
            agent_type=agent_type,
            owner_id=pool_launch_owner(self.team_id),
            request_id=f"pool:{agent_type}:{new_id('pool_start')}",
            source="pool",
            idle_ttl_seconds=service.default_idle_ttl(agent_type),
            join_pending=False,
        )

    async def _drain(self, agent_type: str, surplus: int) -> None:
        runtime = self.agent._local_team_runtime
        candidates = [
            status
            for status in runtime.local_workers(self.team_id)
            if status.named_agent_type == agent_type and status.launched and not status.draining
        ]
        # Idle workers leave first; busy ones finish their work and then leave.
        candidates.sort(key=lambda status: (not status.idle, status.self_id))
        for status in candidates[:surplus]:
            if runtime.drain_worker(status.self_id):
                logger.warning(
                    "Asked a worker to leave because its pool is above its size. "
                    "event=worker_pool_drain_requested team_id=%s agent_type=%s agent_id=%s idle=%s",
                    self.team_id,
                    agent_type,
                    status.self_id,
                    status.idle,
                )


async def reconcile_worker_pools(agent: Any) -> None:
    """One controller pass; failures are logged and never stop the host loop."""

    if not getattr(agent, "is_team_lead", False) or agent._local_team_runtime is None:
        return
    if is_contract_draining(agent):
        return  # the process runs another message contract: it starts no workers (custom_agents.contract_drain)
    try:
        await WorkerPoolController(agent).reconcile()
    except Exception:
        logger.exception(
            "Worker pool controller pass failed; retrying next pass. "
            "event=worker_pool_pass_failed team_id=%s",
            agent.team_id,
        )


__all__ = [
    "INCIDENT_CAPACITY",
    "INCIDENT_PROVIDER_LIMITED",
    "INCIDENT_START_FAILED",
    "MISSING_CONSUMER_PASSES_BEFORE_UNAVAILABLE",
    "PoolDecision",
    "PoolObservation",
    "TEAM_SCOPE",
    "WorkerPoolController",
    "capacity_threshold",
    "decide",
    "pool_launch_owner",
    "protocol1_pool_queue_state",
    "reconcile_worker_pools",
]
