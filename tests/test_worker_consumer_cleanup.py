"""Started workers' NATS consumers belong to their process; the team lead removes ones left before.

Incident (2026-11-19): every worker started from a start record kept its
mailbox and control consumer on the team's work stream after it exited,
because ``spawn_agent`` sets the worker's id and an agent with an id set was
treated as a configured, lasting route. After about 500 starts the stream
held NATS 2.15's default limit of 1,000 consumers, every new worker crashed
while creating its mailbox, and the pool controller restarted it until the
hourly start limit refused it.

Review of 2026-11-20: the first version removed only owners that still had a
start record, so leftovers whose record the 30-day retention had pruned stayed
for good and were counted as configured agents, and push-era consumers were
never listed.

These tests use the real start-record and status stores with the
scheduled-worker test lead (its launcher records starts instead of running
threads) and the real reconciler over a small in-memory JetStream double. The
live check against a NATS server is in ``tests/test_live_nats_replacement_semantics.py``.
"""
# ruff: noqa: F811 -- imported pytest fixture is injected by name

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import custom_agents.worker_consumer_cleanup as cleanup
from config_loader import Config
from custom_agents.agent_state_store import AgentStateStore
from custom_agents.strands_agent import _direct_consumer_scope
from custom_agents.worker_consumer_cleanup import (
    GONE_WORKER_REASON,
    SweepResult,
    remove_gone_worker_consumers,
    sweep_worker_consumers_at_start,
)
from custom_messages.contracts.control_v1 import AgentStatus, ControlType, MessageMetaType
from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
from custom_transport.base import AGENT_CONTROL_ROLE, AGENT_DIRECT_ROLE, ConsumerScope
from custom_transport.nats_consumer_reconciler import NatsConsumerReconciler
from custom_transport.nats_pull import CONSUMER_METADATA_SCHEMA, PUSH_CONSUMER_METADATA_SCHEMA
from custom_transport.subjects import NatsSubjectMapper
from storage.agent_launch_repository import AgentLaunchRepository
from tests.test_orphaned_work_takeover import launch_record
from tests.test_schedule_worker_service import lead  # noqa: F401

TEAM = "team"
MAPPER = NatsSubjectMapper(team_id=TEAM)
# A drawn start id, as ``AgentInstantiationService.launch`` draws them.
PRUNED_WORKER = "agent_" + "0123456789abcdef" * 2
# A startup agent's generated id (its consumers belong to its process).
STARTUP_AGENT = "agent_id_aaaaaaaaaaaa"


# -- which agents' consumers belong to their process ---------------------------


def test_a_started_worker_gets_process_consumers_although_its_id_is_set() -> None:
    assert _direct_consumer_scope(configured_fields={"id"}, started_worker=True) == ConsumerScope.PROCESS
    assert _direct_consumer_scope(configured_fields=set(), started_worker=True) == ConsumerScope.PROCESS


# -- listing and deleting agents' consumers ------------------------------------


class NotFoundError(Exception):
    """Named like nats-py's error for a consumer that no longer exists."""


class _JetStream:
    """A work stream's consumers; stream and account info count what is left after deletions."""

    def __init__(
        self, consumers, *, missing=(), stream_limit=-1, account_limit=-1, stream_missing=False, extra_consumers=0
    ) -> None:
        self.consumers = list(consumers)
        self.missing = set(missing)
        self.deleted: list[tuple[str, str]] = []
        self.stream_limit = stream_limit
        self.account_limit = account_limit
        self.stream_missing = stream_missing
        # Consumers of the stream that are not agents' (worker queues, other roles).
        self.extra_consumers = extra_consumers

    def _left(self) -> int:
        return len(self.consumers) - len(self.deleted) + self.extra_consumers

    async def consumers_info(self, stream_name, *, offset=0):
        listed = self.consumers if stream_name == MAPPER.work_stream_name() else []
        return listed[offset : offset + 256]

    async def delete_consumer(self, stream_name, consumer_name):
        if consumer_name in self.missing:
            raise NotFoundError("consumer not found")
        self.deleted.append((stream_name, consumer_name))

    async def stream_info(self, stream_name):
        if self.stream_missing:
            raise NotFoundError("stream not found")
        return SimpleNamespace(
            config=SimpleNamespace(max_consumers=self.stream_limit),
            state=SimpleNamespace(consumer_count=self._left()),
        )

    async def account_info(self):
        return SimpleNamespace(consumers=self._left(), limits=SimpleNamespace(max_consumers=self.account_limit))


def _name(owner: str, role: str) -> str:
    return MAPPER.durable_name(f"agent_{owner}_control" if role == AGENT_CONTROL_ROLE else f"agent_{owner}")


def _info(
    owner: str,
    role: str,
    *,
    scope: str = "route",
    team: str = TEAM,
    name: str | None = None,
    filter_subject: str | None = None,
    waiting: int = 0,
    held: int = 0,
    schema: str = CONSUMER_METADATA_SCHEMA,
    push_bound: bool | None = None,
):
    """A consumer as nats-py reports it; push-era ones have a deliver subject."""

    control = role == AGENT_CONTROL_ROLE
    push_era = schema == PUSH_CONSUMER_METADATA_SCHEMA
    return SimpleNamespace(
        name=name or _name(owner, role),
        created=datetime.now(timezone.utc) - timedelta(hours=2),
        config=SimpleNamespace(
            filter_subject=filter_subject
            or (MAPPER.agent_control_subject(owner) if control else MAPPER.agent_work_subject(owner)),
            deliver_subject=f"deliver.{owner}" if push_era else None,
            metadata={
                "ua.managed": "true",
                "ua.schema": schema,
                "ua.team_id": team,
                "ua.consumer_scope": scope,
                "ua.consumer_role": role,
                "ua.owner_agent_id": owner,
            },
        ),
        push_bound=push_bound,
        num_pending=2,
        num_ack_pending=held,
        num_waiting=waiting,
    )


@pytest.mark.asyncio
async def test_only_agents_own_mailbox_and_control_consumers_of_this_team_are_listed() -> None:
    pool = _info("lead", "named_worker", name=MAPPER.durable_name("workers_Research"))
    pool.config.filter_subject = MAPPER.named_type_work_subject("Research")
    jetstream = _JetStream(
        [
            _info("worker_a", AGENT_DIRECT_ROLE),
            _info("worker_a", AGENT_CONTROL_ROLE, scope="process"),
            _info("configured", AGENT_DIRECT_ROLE),
            _info("other_team_worker", AGENT_DIRECT_ROLE, team="team_other"),
            _info("renamed", AGENT_DIRECT_ROLE, name="someone_elses_consumer"),
            _info("refiltered", AGENT_CONTROL_ROLE, filter_subject=MAPPER.agent_work_subject("refiltered")),
            pool,
            # Push-delivery releases: listed with their schema; bound means a receiver is there.
            _info("pushed", AGENT_DIRECT_ROLE, schema=PUSH_CONSUMER_METADATA_SCHEMA),
            _info("pushed", AGENT_CONTROL_ROLE, schema=PUSH_CONSUMER_METADATA_SCHEMA, push_bound=True),
            _info("other_team_pushed", AGENT_DIRECT_ROLE, schema=PUSH_CONSUMER_METADATA_SCHEMA, team="team_other"),
            _info("unknown_schema", AGENT_DIRECT_ROLE, schema="consumer-lifecycle-v0"),
            _info("asking", AGENT_DIRECT_ROLE, waiting=1),
            _info("holding", AGENT_DIRECT_ROLE, held=1),
        ]
    )
    listed = await NatsConsumerReconciler(jetstream=jetstream, mapper=MAPPER).agent_consumers()
    v2, v1 = CONSUMER_METADATA_SCHEMA, PUSH_CONSUMER_METADATA_SCHEMA
    assert [(c.owner_agent_id, c.consumer_role, c.consumer_scope, c.schema, c.asking) for c in listed] == [
        ("worker_a", AGENT_DIRECT_ROLE, "route", v2, False),
        ("worker_a", AGENT_CONTROL_ROLE, "process", v2, False),
        ("configured", AGENT_DIRECT_ROLE, "route", v2, False),
        ("pushed", AGENT_DIRECT_ROLE, "route", v1, False),
        ("pushed", AGENT_CONTROL_ROLE, "route", v1, True),
        ("asking", AGENT_DIRECT_ROLE, "route", v2, True),
        ("holding", AGENT_DIRECT_ROLE, "route", v2, False),
    ]


# -- the offline script: lasting leftovers with the runtime stopped -----------
# Review of 2026-11-20 (DATA-4, CRIT-1): the documented fallback skipped every
# lasting consumer and every push-era one, so it removed none of the leftovers.


def _offline(consumers, **kwargs):
    jetstream = _JetStream(consumers)
    reconciler = NatsConsumerReconciler(jetstream=jetstream, mapper=MAPPER, stable_agent_ids={"stable_agent"})
    return jetstream, reconciler


def _reasons(result) -> dict[str, str]:
    return {d.consumer_name: d.reason for d in result.decisions}


@pytest.mark.asyncio
async def test_the_offline_scan_removes_lasting_leftovers_and_keeps_what_may_be_in_use() -> None:
    young = _info("young_worker", AGENT_DIRECT_ROLE)
    young.created = datetime.now(timezone.utc) - timedelta(minutes=5)
    lead_route = _info("lead", "team_lead", name=MAPPER.durable_name(f"lead_{TEAM}"))
    jetstream, reconciler = _offline(
        [
            # Died holding a message: num_ack_pending stays 1 for good (NATS 2.15.3).
            _info("dead_worker", AGENT_DIRECT_ROLE, held=1),
            _info("dead_worker", AGENT_CONTROL_ROLE),
            _info("push_worker", AGENT_DIRECT_ROLE, schema=PUSH_CONSUMER_METADATA_SCHEMA),
            _info("asking_worker", AGENT_DIRECT_ROLE, waiting=1),
            _info("bound_worker", AGENT_DIRECT_ROLE, schema=PUSH_CONSUMER_METADATA_SCHEMA, push_bound=True),
            _info("stable_agent", AGENT_DIRECT_ROLE),
            young,
            lead_route,
            # Not an agent's own consumer of this team: never a candidate.
            _info("unknown_schema", AGENT_DIRECT_ROLE, schema="consumer-lifecycle-v0"),
            _info("renamed", AGENT_DIRECT_ROLE, name="someone_elses_consumer"),
            _info("refiltered", AGENT_DIRECT_ROLE, filter_subject=MAPPER.agent_work_subject("someone_else")),
            _info("other_team_worker", AGENT_DIRECT_ROLE, team="team_other"),
        ]
    )
    result = await reconciler.reconcile(apply=True, minimum_age_seconds=3600.0)
    lasting, unmanaged = "abandoned_lasting_agent_consumer", "unmanaged_or_persistent"
    assert _reasons(result) == {
        _name("dead_worker", AGENT_DIRECT_ROLE): lasting,
        _name("dead_worker", AGENT_CONTROL_ROLE): lasting,
        _name("push_worker", AGENT_DIRECT_ROLE): lasting,
        _name("asking_worker", AGENT_DIRECT_ROLE): "live_subscription",
        _name("bound_worker", AGENT_DIRECT_ROLE): "live_subscription",
        _name("stable_agent", AGENT_DIRECT_ROLE): "configured_stable_agent",
        _name("young_worker", AGENT_DIRECT_ROLE): "younger_than_minimum_age",
        MAPPER.durable_name(f"lead_{TEAM}"): unmanaged,
        _name("unknown_schema", AGENT_DIRECT_ROLE): unmanaged,
        "someone_elses_consumer": unmanaged,
        _name("refiltered", AGENT_DIRECT_ROLE): unmanaged,
        _name("other_team_worker", AGENT_DIRECT_ROLE): unmanaged,
    }
    assert sorted(name for _stream, name in jetstream.deleted) == sorted(
        [
            _name("dead_worker", AGENT_DIRECT_ROLE),
            _name("dead_worker", AGENT_CONTROL_ROLE),
            _name("push_worker", AGENT_DIRECT_ROLE),
        ]
    )


def test_the_script_deletes_only_with_the_runtime_confirmed_stopped(monkeypatch) -> None:
    import scripts.reconcile_nats_consumers as script
    from custom_transport.nats_consumer_reconciler import KIND_LASTING_AGENT

    calls = []

    async def recorded(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            decisions=(), applied=kwargs["apply"], scanned_count=0, candidate_count=0, deleted_count=0,
            account_consumer_count=None, account_max_consumers=None, stream_capacity=None,
        )

    monkeypatch.setattr(script, "reconcile_nats_consumers", recorded)
    monkeypatch.setattr(script, "local_nats_enabled_from_env", lambda env, default: False)
    with pytest.raises(SystemExit):
        script.main(["--config", "c.yaml", "--remove-lasting-agent-leftovers"])
    assert calls == []
    for flags, apply, kinds in (
        ([], False, None),
        (["--remove-lasting-agent-leftovers", "--confirm-runtime-stopped"], True, frozenset({KIND_LASTING_AGENT})),
        (["--apply", "--confirm-runtime-stopped"], True, None),
    ):
        assert script.main(["--config", "c.yaml", *flags]) == 0
        assert (calls[-1]["apply"], calls[-1]["delete_kinds"]) == (apply, kinds)


# -- how full the work stream is ------------------------------------------------
# Review of 2026-11-20 (GEN-1, GEN-2): the start-up check compared the account's
# count with the account's limit, which NATS 2.15 leaves at -1 while it refuses a
# stream's 1,001st consumer, so it could never warn; and it read the count before
# its own deletions.


def _stream_info(limit=-1, count=0):
    return SimpleNamespace(config=SimpleNamespace(max_consumers=limit), state=SimpleNamespace(consumer_count=count))


def _account_info(limit=-1):
    return SimpleNamespace(consumers=0, limits=SimpleNamespace(max_consumers=limit))


# -- the team lead's removal ---------------------------------------------------


class _Adapter:
    """The adapter's calls, through the real reconciler over the in-memory JetStream."""

    def __init__(self, consumers, *, server_version=(2, 15), **jetstream) -> None:
        self.jetstream = _JetStream(consumers, **jetstream)
        self.reconciler = NatsConsumerReconciler(jetstream=self.jetstream, mapper=MAPPER, server_version=server_version)
        self.reasons: list[str] = []
        self.listings = 0
        self.capacity_reads = 0

    async def agent_consumers(self):
        self.listings += 1
        return await self.reconciler.agent_consumers()

    async def stream_consumer_capacity(self):
        self.capacity_reads += 1
        return await self.reconciler.stream_capacity()

    async def delete_agent_consumers(self, consumers, *, reason):
        self.reasons.append(reason)
        return await self.reconciler.delete_agent_consumers(consumers, reason=reason)

    @property
    def deleted(self) -> list[str]:
        return sorted(name for _stream, name in self.jetstream.deleted)


@pytest.fixture
def team(lead, monkeypatch):
    lead._agent_state_store = AgentStateStore(
        storage_settings=lead.task_manager.storage_settings, logger=logging.getLogger("test.cleanup")
    )
    lead.schedule_maintenance = {}
    lead._worker_consumer_sweep_at = None
    lead._stream_capacity_check_at = None
    # A start whose process is gone reads "absent"; every other one is running.
    absent = {"crashed_worker"}
    lead._local_team_runtime.inspect_launch = lambda record: (
        "absent" if record.agent_id in absent else "starting"
    )
    return lead


def _attach(team, adapter) -> _Adapter:
    team._ensure_nats_transport_adapter = lambda: adapter
    return adapter


def _configure_agent_id(monkeypatch, agent_id: str) -> None:
    """The saved configuration names ``agent.agent_id`` (``current_launch_config``)."""

    monkeypatch.setattr("config_loader._config", Config({"agent": {"agent_id": agent_id}}))


def _reports_in(team, agent_id: str) -> None:
    """A status row with a fresh heartbeat and no process: the heartbeat decides."""

    team._agent_state_store.upsert_if_newer(
        AgentStatus(
            status_type=MessageMetaType.RESPONSE, info_type=ControlType.STATUS_REQUEST_BASIC,
            named_agent_type="Research", self_id=agent_id, is_paused=False, name=agent_id,
            team_id=TEAM, agent_role="worker", is_exiting=False,
            last_seen_at=datetime.now(timezone.utc).isoformat(), process_identity=None,
        )
    )


def _prune_ended_records(team) -> None:
    """What the scheduled-worker controller does after ``retention_days``."""

    AgentLaunchRepository(team.task_manager.storage_settings).prune(
        TEAM, before=datetime.now(timezone.utc) + timedelta(days=1)
    )


@pytest.mark.asyncio
async def test_a_gone_worker_whose_start_record_was_pruned_loses_its_lasting_consumers(
    team, monkeypatch, caplog
) -> None:
    """Review of 2026-11-20 (probe test_probe_pruned_start_records.py): it was kept as configured."""

    _configure_agent_id(monkeypatch, "configured_agent")
    launch_record(team, AgentLaunchState.RETIRED, agent_id=PRUNED_WORKER)
    _prune_ended_records(team)
    launch_record(team, AgentLaunchState.RETIRED, agent_id="retired_worker")
    launch_record(team, AgentLaunchState.FAILED, agent_id="failed_worker")
    launch_record(team, AgentLaunchState.STARTING, agent_id="crashed_worker")
    launch_record(team, AgentLaunchState.READY, agent_id="busy_worker")
    launch_record(team, AgentLaunchState.READY, agent_id="live_worker")
    _reports_in(team, "reporting_agent")
    adapter = _attach(
        team,
        _Adapter(
            [
                _info(PRUNED_WORKER, AGENT_DIRECT_ROLE),
                _info(PRUNED_WORKER, AGENT_CONTROL_ROLE),
                _info("retired_worker", AGENT_DIRECT_ROLE),
                _info("retired_worker", AGENT_CONTROL_ROLE),
                _info("failed_worker", AGENT_DIRECT_ROLE),
                _info("crashed_worker", AGENT_CONTROL_ROLE),
                # Running, and asking for nothing while it works: kept.
                _info("busy_worker", AGENT_DIRECT_ROLE),
                _info("busy_worker", AGENT_CONTROL_ROLE),
                # No start record, but its heartbeat is fresh: the liveness rule keeps it.
                _info("reporting_agent", AGENT_DIRECT_ROLE),
                _info("reporting_agent", AGENT_CONTROL_ROLE),
                # Configured agents: no start record and no status row, kept anyway.
                _info("configured_agent", AGENT_DIRECT_ROLE),
                _info("lead", AGENT_CONTROL_ROLE),
                # Process-owned: kept without a start record (a startup agent that
                # has not written its status row yet) or while its record is
                # active; removed when its start record proves it gone.
                _info(STARTUP_AGENT, AGENT_DIRECT_ROLE, scope="process"),
                _info("live_worker", AGENT_DIRECT_ROLE, scope="process"),
                _info("failed_worker", AGENT_CONTROL_ROLE, scope="process"),
                _info("other_team_worker", AGENT_DIRECT_ROLE, team="team_other"),
            ]
        ),
    )

    with caplog.at_level(logging.INFO):
        result = await sweep_worker_consumers_at_start(team)

    assert adapter.deleted == sorted(
        [
            _name(PRUNED_WORKER, AGENT_DIRECT_ROLE),
            _name(PRUNED_WORKER, AGENT_CONTROL_ROLE),
            _name("retired_worker", AGENT_DIRECT_ROLE),
            _name("retired_worker", AGENT_CONTROL_ROLE),
            _name("failed_worker", AGENT_DIRECT_ROLE),
            _name("failed_worker", AGENT_CONTROL_ROLE),
            _name("crashed_worker", AGENT_CONTROL_ROLE),
        ]
    )
    assert adapter.reasons == [GONE_WORKER_REASON]
    kept_evidence = {"heartbeat_fresh": 1, "launch_active": 1}  # reporting_agent; busy_worker
    assert result == SweepResult(
        agent_consumers=15,
        lasting_consumers=12,
        configured_agents=2,
        kept_not_gone=2,
        gone_with_start_record=3,
        gone_without_start_record=1,
        deleted=7,
        kept_evidence=kept_evidence,
    )
    # The stream's count after the deletions (16 on it, one with another team's
    # metadata; 7 deleted) against NATS 2.15's default.
    assert (
        "event=worker_consumer_cleanup_done team_id=team sweep=start agent_consumers=15 lasting_consumers=12 "
        f"push_era_consumers=0 configured_agents=2 kept_listening=0 kept_not_gone=2 kept_evidence={kept_evidence} "
        "gone_with_start_record=3 gone_without_start_record=1 deleted=7 next_sweep_in_seconds=3600.0 "
        "stream_consumer_count=9 stream_consumer_limit=1000 stream_limit_source=nats_default nats_server_version=2.15"
    ) in caplog.text


@pytest.mark.asyncio
async def test_an_owner_asking_for_messages_keeps_its_consumers_whatever_its_records_say(team) -> None:
    """Only a live process holds a request open; held messages prove nothing."""

    launch_record(team, AgentLaunchState.FAILED, agent_id="misjudged")
    adapter = _attach(
        team,
        _Adapter(
            [
                _info("misjudged", AGENT_DIRECT_ROLE, waiting=1),
                _info("misjudged", AGENT_CONTROL_ROLE),
                # Died while holding a message: still gone.
                _info("died_holding", AGENT_DIRECT_ROLE, held=1),
            ]
        ),
    )
    result = await remove_gone_worker_consumers(team)
    assert adapter.deleted == [_name("died_holding", AGENT_DIRECT_ROLE)]
    assert (result.kept_listening, result.gone_without_start_record, result.kept_owners) == (1, 1, 1)


@pytest.mark.asyncio
async def test_nothing_is_deleted_when_the_configuration_cannot_be_read(team, monkeypatch) -> None:
    def unreadable(agent):
        raise ValueError("instance_config.yaml is malformed")

    monkeypatch.setattr(cleanup, "current_launch_config", unreadable)
    adapter = _attach(team, _Adapter([_info("retired_worker", AGENT_DIRECT_ROLE)]))
    with pytest.raises(ValueError, match="malformed"):
        await remove_gone_worker_consumers(team)
    assert adapter.deleted == []


# -- when the lead sweeps -------------------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(cleanup, "time", SimpleNamespace(monotonic=lambda: now[0]))
    return now


@pytest.mark.asyncio
async def test_the_lead_sweeps_once_before_its_own_consumers_and_before_any_worker_can_start(
    tmp_path, monkeypatch
) -> None:
    """Review of 2026-11-20 (FAIL-1, EVD-3): the sweep ran inside the pool controller.

    That was after the first scheduled starts and beside the startup takeover,
    and no test noticed its call being removed. The lead's schedule and
    scheduler loops are created at the end of ``_connect_nats``, after every
    subscription, so a sweep before the first subscription comes before them.
    """

    from tests.test_schedule_startup_delivery import SubscriptionProbeComplete, startup_probe

    order: list[str] = []

    async def sweep(agent):
        order.append("sweep")

    async def subscribe_route(**kwargs):
        order.append(f"subscribe {kwargs['consumer_role']}")
        raise SubscriptionProbeComplete()

    monkeypatch.setattr(cleanup, "sweep_worker_consumers_at_start", sweep)
    for is_team_lead, team_runtime, expected in (
        (True, object(), ["sweep", "subscribe agent_direct"]),
        (False, object(), ["subscribe agent_direct"]),
        (True, None, ["subscribe agent_direct"]),
    ):
        order.clear()
        agent = startup_probe(tmp_path)
        agent.is_team_lead = is_team_lead
        agent._local_team_runtime = team_runtime
        agent._ensure_nats_transport_adapter = lambda: SimpleNamespace(
            connect=AsyncMock(), subscribe_route=subscribe_route, subscribe_subject=AsyncMock()
        )
        with pytest.raises(SubscriptionProbeComplete):
            await agent._connect_nats()
        assert order == expected


# -- the lead's reads of how full its work stream is -----------------------------
