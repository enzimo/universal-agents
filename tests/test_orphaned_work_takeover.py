"""A dead agent's unfinished work is handed to a new agent of its type, and only a dead one's.

Real SQLite launch and snapshot stores with the scheduled-worker test lead (its
launcher records starts instead of running threads). Before 2026-10-04 such
work waited until some unrelated start of that type happened, and takeover
trusted a 30-second heartbeat alone. Startup agents and the one shared rule are
covered in tests/test_agent_liveness.py.
"""
# ruff: noqa: F811 -- imported pytest fixture is injected by name

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from custom_agents.agent_instantiation_service import launch_id_for
from custom_agents.agent_liveness import (
    LivenessPurpose,
    OwnerEvidence,
    gone_owner_ids,
    owner_liveness,
)
from custom_agents.agent_state_store import AgentStateStore
from custom_agents.orphaned_work_takeover import (
    MAX_TAKEOVER_ATTEMPTS,
    STEP_GIVE_UP,
    STEP_START,
    STEP_WAIT,
    TAKEOVER_RETRY_DELAYS_SECONDS,
    take_over_orphaned_work,
    takeover_request_id,
    takeover_step,
)
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.runtime_snapshot_v3 import (
    RuntimeSnapshotV3,
    TaskSnapshotRecord,
)
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState
from storage.agent_launch_repository import AgentLaunchRepository, LaunchCapacity
from tests.broker_access_support import signed_task_token, use_broker_authority_verifier
from tests.test_schedule_worker_service import lead  # noqa: F401
from tests.test_schedule_worker_transactions import make_launch

DEAD = "agent_dead_worker"
TEST = LivenessPurpose.STARTUP_TAKEOVER


def launch_record(lead, state: AgentLaunchState, agent_id: str = DEAD):
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    record, _ = repository.reserve(make_launch(agent_id=agent_id), LaunchCapacity.defaults(), join=False)
    starting = repository.update(record, state=AgentLaunchState.STARTING)
    if state == AgentLaunchState.STARTING:
        return starting
    return repository.update(starting, state=state)


def held_work(
    lead, owner: str = DEAD, state: ProgressState = ProgressState.WAITING, *, signed=False, task_id: str = "work-1"
):
    # One agent holds a task at a time (runtime_task_custody), so two holders need two task ids.
    if signed:
        use_broker_authority_verifier()
    task = Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement="Fetch candles")
    snapshot = RuntimeSnapshotV3(
        schema_version=3,
        tasks=[
            TaskSnapshotRecord(
                task_id=task_id, state=state, task=task,
                header=MessageHeader(response_routing_key="gateway"),
                meta=MessageMeta(gateway_context=GatewayContext(
                    canonical_user_id="owner",
                    task_context=signed_task_token("owner", team_id="team", root_task_id=task_id) if signed else None,
                )),
                owner_person_id="owner" if signed else None,
            )
        ],
    )
    lead.task_manager.runtime_state_store.save_task_runtime(
        expect_existing=False,
        owner_agent_id=owner, owner_agent_name=owner, team_id="team",
        owner_named_agent_type="Worker", runtime_state_json=snapshot.model_dump_json(),
    )


def test_a_launch_record_decides_whether_its_worker_is_gone(lead):
    assert owner_liveness(lead, "agent_without_launch", purpose=TEST).launch is None
    launch_record(lead, AgentLaunchState.FAILED)
    ended = owner_liveness(lead, DEAD, purpose=TEST)
    assert (ended.evidence, ended.gone) == (OwnerEvidence.LAUNCH_ENDED, True)
    launch_record(lead, AgentLaunchState.READY, agent_id="agent_alive")
    lead.protocol1.local_team_runtime.inspect_launch = lambda record: "ready"
    running = owner_liveness(lead, "agent_alive", purpose=TEST)
    assert (running.evidence, running.gone) == (OwnerEvidence.LAUNCH_ACTIVE, False)
    lead.protocol1.local_team_runtime.inspect_launch = lambda record: "absent"
    absent = owner_liveness(lead, "agent_alive", purpose=TEST)
    assert (absent.evidence, absent.gone) == (OwnerEvidence.LAUNCH_PROCESS_ABSENT, True)


@pytest.mark.asyncio
async def test_a_slow_worker_with_a_stale_heartbeat_keeps_its_work(lead):
    """Takeover used to trust a 30-second heartbeat alone."""
    launch_record(lead, AgentLaunchState.READY, agent_id="agent_slow")
    lead.protocol1.local_team_runtime.inspect_launch = lambda record: "ready"
    lead.stores.agent_state_store = None
    assert await gone_owner_ids(lead, ["agent_slow"], purpose=TEST) == []
    lead.protocol1.local_team_runtime.inspect_launch = lambda record: "absent"
    assert await gone_owner_ids(lead, ["agent_slow"], purpose=TEST) == ["agent_slow"]


@pytest.mark.asyncio
async def test_the_lead_starts_one_replacement_for_a_dead_workers_work(lead):
    launch_record(lead, AgentLaunchState.FAILED)
    held_work(lead)
    lead.is_team_lead = True
    lead.same_role_runtime_takeover_enabled = True
    lead.schedule_maintenance = {}
    assert await take_over_orphaned_work(lead, clock=1.0) == 1
    (started,) = [s for s in lead.starts if s.named_agent_type == "Worker"]
    assert started.owner_canonical_user_id == "owner"
    assert await take_over_orphaned_work(lead, clock=2.0) == 0  # paced
    assert await take_over_orphaned_work(lead, clock=100.0) == 0  # the same start, not a second one
    assert len([s for s in lead.starts if s.named_agent_type == "Worker"]) == 1


@pytest.mark.asyncio
async def test_a_live_or_finished_owner_gets_no_replacement(lead):
    launch_record(lead, AgentLaunchState.READY)
    lead.protocol1.local_team_runtime.inspect_launch = lambda record: "ready"
    held_work(lead)
    lead.is_team_lead = True
    lead.schedule_maintenance = {}
    assert await take_over_orphaned_work(lead, clock=1.0) == 0
    held_work(lead, state=ProgressState.COMPLETED)
    lead.protocol1.local_team_runtime.inspect_launch = lambda record: "absent"
    assert await take_over_orphaned_work(lead, clock=100.0) == 0
    assert not [s for s in lead.starts if s.named_agent_type == "Worker"]


# -- replacements that fail, are refused or join another start -----------------
# Review of 2026-11-20 (FAIL-2): the replacement's start id was fixed, so a
# replacement that crashed before it was ready was found again on every later
# pass and nothing else was started until its record was pruned (~30 days).

CRASH = "crashed_before_ready: BadRequestError (NATS 10026: maximum consumers limit reached)"


def _takeover_lead(lead):
    lead.is_team_lead = True
    lead.same_role_runtime_takeover_enabled = True
    lead.schedule_maintenance = {}
    return lead


def _worker_starts(lead):
    return [start for start in lead.starts if start.named_agent_type == "Worker"]


def _attempt(lead, attempt: int, owner: str = DEAD, person: str = "owner"):
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    return repository.get(launch_id_for("team", person, takeover_request_id(owner, attempt)), "team")


def _heartbeat(lead, agent_id: str, when: datetime) -> None:
    """A started worker's last heartbeat (it reports no process of its own)."""

    from custom_messages.contracts.control_v1 import AgentStatus, ControlType
    from custom_messages.contracts.control_v1 import MessageMetaType as MetaType

    AgentStateStore(storage_settings=lead.task_manager.storage_settings).upsert(
        AgentStatus(
            status_type=MetaType.RESPONSE, info_type=ControlType.STATUS_REQUEST_BASIC,
            named_agent_type="Worker", self_id=agent_id, is_paused=False, name=agent_id,
            team_id="team", agent_role="worker", is_exiting=False,
            last_seen_at=when.isoformat(), process_identity=None,
        )
    )


async def _run_series_to_give_up(lead, owner: str, start: datetime, clock: float) -> float:
    """Five replacements for ``owner``'s series, each crashing 5 s after its start; returns the clock."""

    for attempt, minute in enumerate([0, 2, 8, 24, 85], start=1):
        now = start + timedelta(minutes=minute)
        clock += 100.0
        assert await take_over_orphaned_work(lead, now=now, clock=clock) == 1
        _end(lead, attempt, owner=owner, now=now + timedelta(seconds=5))
    return clock


def _saved_at(lead, owner: str, when: datetime) -> None:
    """Set when the owner last saved its work (saves stamp the current time)."""
    with sqlite3.connect(lead.task_manager._db_path) as connection:
        changed = connection.execute(
            "UPDATE active_task_runtime SET updated_at = ? WHERE owner_agent_id = ?", (when.isoformat(), owner)
        ).rowcount
    assert changed == 1


def _end(
    lead,
    attempt: int,
    state: AgentLaunchState = AgentLaunchState.FAILED,
    reason: str | None = CRASH,
    owner: str = DEAD,
    now: datetime | None = None,
):
    AgentLaunchRepository(lead.task_manager.storage_settings).update(
        _attempt(lead, attempt, owner), state=state, reason=reason, now=now
    )


def _later(seconds: float) -> datetime:
    return datetime.now(timezone.utc) + timedelta(seconds=seconds)


def _lines(caplog, event: str) -> list[str]:
    return [record.getMessage() for record in caplog.records if f"event={event} " in record.getMessage()]


@pytest.mark.asyncio
async def test_the_lead_gives_up_after_the_last_attempt_and_says_so_once(lead, caplog):
    launch_record(lead, AgentLaunchState.FAILED)
    held_work(lead)
    _takeover_lead(lead)
    long_after = _later(timedelta(days=1).total_seconds())
    for attempt in range(1, MAX_TAKEOVER_ATTEMPTS + 1):
        assert await take_over_orphaned_work(lead, now=long_after, clock=100.0 * attempt) == 1
        _end(lead, attempt)
    with caplog.at_level(logging.ERROR):
        assert await take_over_orphaned_work(lead, now=long_after, clock=1000.0) == 0
        assert await take_over_orphaned_work(lead, now=long_after, clock=1100.0) == 0
    assert len(_worker_starts(lead)) == MAX_TAKEOVER_ATTEMPTS
    (gave_up,) = _lines(caplog, "orphaned_work_takeover_gave_up")
    assert (
        f"owner_agent_id={DEAD} agent_type=Worker task_ids=['work-1'] series_owner_agent_id={DEAD} "
        f"attempts={MAX_TAKEOVER_ATTEMPTS} last_reason={CRASH}"
    ) in gave_up


def _fail_running_replacements(lead, now: datetime) -> None:
    """Every replacement still starting crashes (``now``: when, for the delays)."""
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    for record in repository.list("team"):
        if record.state == AgentLaunchState.STARTING:
            repository.update(record, state=AgentLaunchState.FAILED, reason=CRASH, now=now)


@pytest.mark.asyncio
async def test_dead_workers_of_one_type_for_different_people_get_their_own_replacements(lead):
    other = "agent_dead_for_someone_else"
    launch_record(lead, AgentLaunchState.FAILED)
    repository = AgentLaunchRepository(lead.task_manager.storage_settings)
    record, _ = repository.reserve(
        make_launch(agent_id=other, owner_canonical_user_id="someone_else"), LaunchCapacity.defaults(), join=False
    )
    repository.update(repository.update(record, state=AgentLaunchState.STARTING), state=AgentLaunchState.FAILED)
    held_work(lead)
    held_work(lead, owner=other, task_id="work-2")
    _takeover_lead(lead)
    assert await take_over_orphaned_work(lead, clock=1.0) == 2
    assert _attempt(lead, 1) is not None and _attempt(lead, 1, other, person="someone_else") is not None


def _ended(attempt_ended_at: datetime, *, state=AgentLaunchState.FAILED, ran=timedelta(hours=1)):
    return make_launch(state=state, created_at_utc=attempt_ended_at - ran, updated_at_utc=attempt_ended_at, reason=CRASH)


def test_takeover_step_waits_each_delay_from_the_attempts_end_and_gives_up_after_the_last():
    end = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
    second = timedelta(seconds=1)
    first = takeover_step({}, end)
    assert (first.action, first.attempt, first.previous) == (STEP_START, 1, None)
    for attempt, delay in enumerate(TAKEOVER_RETRY_DELAYS_SECONDS, start=1):
        record = _ended(end)  # it ran an hour: the delay counts from its end
        due = end + timedelta(seconds=delay)
        waiting = takeover_step({attempt: record}, due - second)
        starting = takeover_step({attempt: record}, due)
        assert (waiting.action, waiting.attempt) == (STEP_WAIT, attempt)
        assert (starting.action, starting.attempt, starting.previous) == (STEP_START, attempt + 1, record)
    for state in (
        AgentLaunchState.RESERVED,
        AgentLaunchState.STARTING,
        AgentLaunchState.READY,
        AgentLaunchState.UNKNOWN,
    ):
        assert takeover_step({1: _ended(end, state=state)}, end + timedelta(days=30)).action == STEP_WAIT
    retired = takeover_step({2: _ended(end, state=AgentLaunchState.RETIRED)}, end + timedelta(minutes=5))
    assert (retired.action, retired.attempt) == (STEP_START, 3)
    # The highest attempt decides, whatever was pruned before it.
    assert takeover_step({1: _ended(end), 3: _ended(end)}, end + timedelta(days=1)).attempt == 4
    gave_up = takeover_step({MAX_TAKEOVER_ATTEMPTS: _ended(end)}, end + timedelta(days=30))
    assert (gave_up.action, gave_up.attempt) == (STEP_GIVE_UP, MAX_TAKEOVER_ATTEMPTS)
