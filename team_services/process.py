"""The team services as a process the launcher supervises (``assistant_cli run-team-services``).

It runs as host ``team-services``: it joins the installation, waits for the team's
single-instance lock, and keeps the lock's lease from the moment it holds it. Before it
serves it signs with the host's newest certificate (every instance runs as this one host,
and the serving instance may have renewed their certificate while this one waited,
``MessageHost.take_newest_certificate``) and reads the current revocations record (a
standby may have waited longer than the one it read at start lasts). Then it serves the
team's address, writes its host record, and keeps its host upkeep (liveness, trust,
renewal), its own records' upkeep (``SessionService.maintain``: placements signed again
under the current certificate, forgotten sessions deleted) and the lock's lease until it
is stopped.

Stopping first stops taking requests and lets the ones being handled finish and be
answered (at most ``DRAIN_SECONDS``), so a change is never committed after the lock is
released. It releases the lock even when unsubscribing or writing the last host record
failed, so the next instance does not wait out the lease. Losing the lock (another
instance holds it, or its lease ran out without a successful renewal), also while it
prepares to serve, stops the process with exit code 1, so the launcher stops the team
rather than letting two instances serve; so does a NATS connection that closed for good.
A renewal that only failed, such as NATS not answering for a few seconds, is tried again
while the lease lasts and does not stop anything. An attempt to take the lock that failed
that way is tried again too, until it succeeds or the process is stopped
(``team_services.lock``).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import threading
from datetime import datetime
from typing import Any, Callable, Optional, Sequence

from nats.errors import BadSubscriptionError, ConnectionClosedError, ConnectionDrainingError

from access_catalog.catalog import CatalogSource
from access_control.cedar import CedarAccessClient
from access_control.data_folders import folder_roots_provider
from access_control.decisions import AccessService
from access_control.entities import agent_role_resolver
from access_control.people_directory import PeopleDirectory
from assistant_gateway.config import GatewayInstanceConfig
from custom_messages.wire.frame import Receiver
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_transport.nats_adapter import (
    NatsTransportAdapter,
    NatsTransportConfig,
    nats_transport_config_from_settings,
)
from custom_transport.protocol1.blobs import blob_store_handle
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, jetstream_for_host
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, TRUST_REFRESH_INTERVAL, MessageHost
from custom_transport.protocol1.joining import HostProfile
from custom_transport.protocol1.live import LiveHost
from custom_transport.unexpected_close import DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS, UnexpectedCloseSignal
from release_version import release_version
from runtime_settings.values import deep_merge_dicts
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.coordination_repository import create_coordination_repository
from runtime_settings.knowledge import knowledge_settings
from custom_agents.schedule_store import ScheduleStore
from custom_transport.protocol1.delivery_refs import DeliveryRefs
from storage.durable_owner_scope_repository import create_durable_owner_scope_repository
from storage.knowledge_repository import create_knowledge_repository
from storage.objective_repository import create_objective_repository
from storage.objective_work_repository import create_objective_work_repository
from storage.person_departure_repository import PersonDepartureRepository
from storage.pinned_memory_repository import create_pinned_memory_repository
from storage.plan_repository import create_plan_repository
from default_values import TRANSPORT_DEFAULTS
from installation_authority.expected_hosts import read_expected_hosts, validate_expected_host_edges
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from team_services.access_decisions import TeamAccessDecisionService
from team_services.access_lists import TaskAccessListBuilder, TaskAccessListNotifier
from team_services.access_requests import TeamAccessRequestService
from team_services.blobs import BlobOperations, BlobService
from team_services.block_list import TeamBlockListPublisher
from team_services.custody import TeamCustodyService
from team_services.custody_operations import CustodyOperations
from team_services.custody_renewal import CustodyWindowRenewalService
from team_services.dead_letters import (
    DeadLetterService,
    Protocol1AdminNoticeSender,
    TeamPersonDataOperations,
    TeamPersonDepartureService,
)
from team_services.stream_withdrawal import StreamWithdrawalService
from team_services.team_view import TeamViewWriter
from team_services.work_inbox import TeamWorkInbox
from team_services.lock import LockLost, SingleInstanceLock
from team_services.knowledge import KnowledgeOperations
from team_services.memory import MemoryOperations
from team_services.objectives import ObjectiveOperations
from team_services.partitions import (
    DEFAULT_EMPTY_REBALANCE_GRACE_SECONDS,
    DEFAULT_INITIAL_SPREAD_MAX_WAIT_SECONDS,
    DEFAULT_INITIAL_SPREAD_SETTLE_SECONDS,
    PartitionService,
)
from team_services.relays import Relays
from team_services.scheduler import FixedMessageScheduleRunner, SCHEDULER_ADDRESS, SchedulerOperations
from team_services.schedules import ScheduleInstallDefaults, ScheduleOperations, SystemScheduleCheck
from team_services.shared_work import SharedWorkOperations
from team_services.person_standing import PersonStandingOperations
from team_services.person_steering import PersonSteeringService
from team_services.steering_decisions import SteeringDecisionService
from team_services.task_activity import TaskActivityReader
from team_services.tasks import MidTurnSteeringFor, TaskOperations, TeamTaskStopper
from team_services.topics import TopicOperations
from custom_agents.conversation_store import ConversationStore
from custom_agents.heartbeat_store import HeartbeatStore
from id_generation import HEARTBEAT_SOURCE_ID_PREFIX, operational_id
from access_control.authority_verifier import AuthorityTokenVerifier
from assistant_gateway.runtime_config import lead_memory_config
from team_services.service import OperationFamily, TeamServices, Upkeep
from team_services.serving import mark_serving
from team_services.sessions import SessionService

TEAM_SERVICES_ROLES = ("team_services", "scheduler")
# How often the team services look after their own records (SessionService.maintain) and each family's.
MAINTENANCE_INTERVAL = TRUST_REFRESH_INTERVAL
# How long stopping waits for the requests being handled: the longest a team operation's request lasts
# (the registry's expiry_seconds for memory commands); a handler still running then is logged.
DRAIN_SECONDS = 30.0
_LOGGER = logging.getLogger("team_services")


def team_services_profile(team: str) -> HostProfile:
    return HostProfile(TEAM_SERVICES_RUNTIME, (team,), TEAM_SERVICES_ROLES,
                       software={"name": "universal-agents", "version": release_version()})


def transport_config(config: GatewayInstanceConfig) -> NatsTransportConfig:
    return nats_transport_config_from_settings(
        config.transport,
        name=f"{config.instance_name}-team-services",
        jetstream_enabled=False,
        reply_inbox_runtime=TEAM_SERVICES_RUNTIME,
    )


async def serve_team(host: MessageHost, team: str, stop: asyncio.Event,
                     families: Sequence[OperationFamily] = (),
                     *,
                     credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value,
                     credentials_enforced: bool = True,
                     initial_spread_settle_seconds: float = 0.0,
                     initial_spread_max_wait_seconds: float = 0.0,
                     empty_rebalance_grace_seconds: float = 0.0) -> None:
    """Serve while holding the team's lock, then close family resources after requests finish."""

    try:
        await _serve_team(
            host,
            team,
            stop,
            families,
            credential_lifetime_seconds=credential_lifetime_seconds,
            credentials_enforced=credentials_enforced,
            initial_spread_settle_seconds=initial_spread_settle_seconds,
            initial_spread_max_wait_seconds=initial_spread_max_wait_seconds,
            empty_rebalance_grace_seconds=empty_rebalance_grace_seconds,
        )
    finally:
        for family in families:
            if family.close is not None:
                try:
                    await asyncio.to_thread(family.close)
                except Exception:
                    host.logger.exception("A team operation family could not close. event=team_family_close_failed")


async def _serve_team(host: MessageHost, team: str, stop: asyncio.Event,
                      families: Sequence[OperationFamily],
                      *,
                      credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value,
                      credentials_enforced: bool = True,
                      initial_spread_settle_seconds: float = 0.0,
                      initial_spread_max_wait_seconds: float = 0.0,
                      empty_rebalance_grace_seconds: float = 0.0) -> None:
    """Hold the lock, serve the team's address and keep the host and the lock up until ``stop``.

    ``families`` are the handlers of people's commands (``team_operations``).
    """

    # Every instance writes the same host record, so it is written only by the one that holds the
    # lock and serves (plan 13B.4): a standby never looks like the serving instance, and the
    # record appearing means the team services answer.
    live = getattr(host, "live", None)
    if live is None:
        live = await host.start(report=False)
    lock = SingleInstanceLock.on_connection(host.nc, team, TEAM_SERVICES_RUNTIME, host.clock, host.logger)
    # Keep standby team_services certificates and short-lived NATS JWTs renewed while waiting
    # to acquire the lock, without publishing host liveness (CON-04/F-02).
    standby_stop = asyncio.Event()
    standby_upkeep: Optional[asyncio.Task[None]] = None
    keep_trust_up = getattr(host, "keep_trust_up", None)
    if callable(keep_trust_up):
        standby_upkeep = asyncio.create_task(
            keep_trust_up(standby_stop, sync_newest_certificate=True),
            name="team-services-standby-upkeep",
        )
    try:
        acquired = await lock.acquire(stop)
    finally:
        standby_stop.set()
        if standby_upkeep is not None:
            if not standby_upkeep.done():
                standby_upkeep.cancel()
            await asyncio.gather(standby_upkeep, return_exceptions=True)
    if not acquired:
        return
    # The lease is kept from now on, through the preparation before serving: a slow catch-up must not let
    # it run out while a standby waits (module docstring).
    keeper = asyncio.create_task(lock.keep(stop))
    try:
        await _serve_holding_lock(
            host,
            live,
            lock,
            keeper,
            team,
            stop,
            families,
            credential_lifetime_seconds=credential_lifetime_seconds,
            credentials_enforced=credentials_enforced,
            initial_spread_settle_seconds=initial_spread_settle_seconds,
            initial_spread_max_wait_seconds=initial_spread_max_wait_seconds,
            empty_rebalance_grace_seconds=empty_rebalance_grace_seconds,
        )
    finally:
        if not keeper.done():
            keeper.cancel()
        await asyncio.gather(keeper, return_exceptions=True)
        # Released whatever happened while serving or stopping, so the next instance (a restart of every
        # service) takes over at once instead of waiting out the lease; an error raised there is still raised.
        await lock.release()


async def _prepare(host: MessageHost) -> None:
    # All instances share one host certificate, and a standby may have waited long enough for the serving
    # instance to renew it, and for the revocations record it read at start to end.
    await host.take_newest_certificate()
    await host.refresh_trust()


async def _cancel_tasks(tasks: Sequence[Optional[asyncio.Task[None]]]) -> None:
    active = [task for task in tasks if task is not None]
    for task in active:
        task.cancel()
    if active:
        await asyncio.gather(*active, return_exceptions=True)


async def _serve_holding_lock(host: MessageHost, live: LiveHost, lock: SingleInstanceLock,
                              keeper: asyncio.Task[None], team: str, stop: asyncio.Event,
                              families: Sequence[OperationFamily],
                              *,
                              credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value,
                              credentials_enforced: bool = True,
                              initial_spread_settle_seconds: float = 0.0,
                              initial_spread_max_wait_seconds: float = 0.0,
                              empty_rebalance_grace_seconds: float = 0.0) -> None:
    preparing = asyncio.create_task(_prepare(host))
    await asyncio.wait({preparing, keeper}, return_when=asyncio.FIRST_COMPLETED)
    if keeper.done():
        # The lock was lost (or the process stopped) before serving: serve nothing.
        preparing.cancel()
        await asyncio.gather(preparing, return_exceptions=True)
        await keeper
        return
    await preparing
    assert host.records is not None  # start() made them
    sessions = SessionService(host.records, live.trust, live.identity.installation, host.clock, host.logger)
    host_layout = getattr(host, "layout", None)
    nats_revocations_path = (
        host_layout.trust_nats_revocations_path if host_layout is not None else None
    )
    nats_revocations_state_path = (
        host_layout.host_trust_dir(TEAM_SERVICES_RUNTIME) / "nats-revocations-reader-state.json"
        if host_layout is not None
        else None
    )
    partitions = PartitionService(
        host.records,
        live.trust,
        live.identity.installation,
        team,
        sessions._changing,
        host.clock,
        host.logger,
        credential_lifetime_seconds=credential_lifetime_seconds,
        credentials_enforced=credentials_enforced,
        nats_revocations_path=nats_revocations_path,
        nats_revocations_state_path=nats_revocations_state_path,
        initial_spread_settle_seconds=initial_spread_settle_seconds,
        initial_spread_max_wait_seconds=initial_spread_max_wait_seconds,
        empty_rebalance_grace_seconds=empty_rebalance_grace_seconds,
        held_partition_owners=getattr(sessions, "held_partition_owners", None),
    )
    sessions.ensure_partitions = partitions.ensure_unowned_assigned
    services = TeamServices(sessions, families)
    if services.prepare:
        # Finish family startup recovery (such as retrying pending blob deletes) while holding the lock
        # and before subscribing to svc.team so new registrations never race pre-crash deletes (C01).
        family_prepare = asyncio.create_task(_prepare_families(services.prepare, team, host.logger))
        await asyncio.wait({family_prepare, keeper}, return_when=asyncio.FIRST_COMPLETED)
        if keeper.done():
            family_prepare.cancel()
            await asyncio.gather(family_prepare, return_exceptions=True)
            await keeper
            return
        await family_prepare
    receiver = Receiver(live.identity.installation, team, "team_services", team, TEAM_SERVICES_RUNTIME)
    subscription = await live.serve("svc.team", receiver, services.handle,
                                    side_by_side_kinds=services.side_by_side)
    scheduler_subscription = None
    if services.served_at(SCHEDULER_ADDRESS):
        scheduler_subscription = await live.serve(
            SCHEDULER_ADDRESS,
            receiver,
            lambda verified: services.handle_address(SCHEDULER_ADDRESS, verified),
            side_by_side_kinds=services.side_by_side_at(SCHEDULER_ADDRESS),
        )
    await host.nc.flush()
    lost = False
    upkeep: Optional[asyncio.Task[None]] = None
    maintenance: Optional[asyncio.Task[None]] = None
    partition_task: Optional[asyncio.Task[None]] = None
    runner_tasks: list[asyncio.Task[None]] = []
    try:
        await host.publish_liveness("accepting")
        host.logger.info("The team services are serving. event=team_services_ready team=%s operations=%s", team,
                         ",".join(sorted(services.served)))
        # The launcher waits for this (team_services.serving): it comes with the host record, once they serve.
        mark_serving(host.layout, lock.instance, host.clock())
        upkeep = asyncio.create_task(host.keep_up(stop, drained=lambda: not lost))
        maintenance = asyncio.create_task(
            _maintain(sessions, (partitions.maintain, *services.upkeep), team, stop, host.logger)
        )
        partition_task = asyncio.create_task(partitions.run(stop))
        runner_tasks = [asyncio.create_task(runner(stop)) for runner in services.runners]
        await keeper
    except LockLost:
        lost = True  # another instance may serve now and write the record; this one writes no more
        # Stop background writers immediately before unsubscribing/draining so a deposed instance
        # cannot race the new lock holder during the up to 30s drain window (F9/FA-8/CR-7).
        stop.set()
        await _cancel_tasks((*runner_tasks, partition_task, maintenance, upkeep))
        runner_tasks = []
        partition_task = maintenance = upkeep = None
        raise
    finally:
        try:
            with contextlib.suppress(ConnectionClosedError, BadSubscriptionError, ConnectionDrainingError):
                await subscription.unsubscribe()
            if scheduler_subscription is not None:
                with contextlib.suppress(ConnectionClosedError, BadSubscriptionError, ConnectionDrainingError):
                    await scheduler_subscription.unsubscribe()
            # Requests already being handled finish and are answered before the lock is released: a change the
            # store commits after that could otherwise race the next instance, and its requester would see no answer.
            await _drain(live, host.logger)
        finally:
            # The upkeep ends and writes its last record (drained) even when unsubscribing failed, and before
            # the caller releases the lock, so it never overwrites the record of the instance that takes over.
            stop.set()
            await _cancel_tasks((*runner_tasks, partition_task, maintenance))
            if upkeep is not None:
                await upkeep


async def _drain(live: LiveHost, logger: logging.Logger) -> None:
    """Wait for the requests being handled, at most ``DRAIN_SECONDS``; what is still running then is logged."""

    try:
        await asyncio.wait_for(live.drain(), timeout=DRAIN_SECONDS)
    except asyncio.TimeoutError:
        logger.error("Requests were still being handled when the team services stopped serving. "
                     "event=team_services_drain_timed_out seconds=%s", DRAIN_SECONDS)


async def _prepare_families(steps: Sequence[Upkeep], team: str, logger: logging.Logger) -> None:
    """Run each operation family's startup preparation before serving ``svc.team``; failures are logged."""

    for step in steps:
        try:
            await step()
        except Exception:
            logger.exception(
                "A team operation family could not finish startup preparation; upkeep will retry. "
                "event=team_services_family_prepare_failed team=%s",
                team,
            )


async def _maintain(sessions: SessionService, upkeep: Sequence[Upkeep], team: str, stop: asyncio.Event,
                    logger: logging.Logger) -> None:
    """``SessionService.maintain`` and each family's upkeep now and every ``MAINTENANCE_INTERVAL`` until ``stop``;
    a failed pass is logged."""

    while not stop.is_set():
        for step in (lambda: sessions.maintain(team), *upkeep):
            try:
                await step()
            except Exception:
                logger.exception("The team services could not look after their records; trying again later. "
                                 "event=team_services_maintenance_failed team=%s", team)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=MAINTENANCE_INTERVAL.total_seconds())


def team_operations(
    config: GatewayInstanceConfig,
    clock: Callable[[], datetime],
    *,
    js: Any = None,
    host: Optional[MessageHost] = None,
) -> list[OperationFamily]:
    """The families of people's commands this process answers, on the team's database."""

    storage = config.manager_storage_settings
    access_repo = AccessRepository(storage)
    people = PeopleDirectory(access_repo, config.manager.team_id)
    memory_store = create_pinned_memory_repository(storage, logger=_LOGGER)
    memory = MemoryOperations(memory_store, people, lead_memory_config(config), clock, _LOGGER)
    # The team's knowledge settings: agent types cannot override them.
    settings = knowledge_settings(config.agent.knowledge)
    blob_service: Optional[BlobService] = None
    if js is not None:
        blob_service = BlobService(
            repository=BlobIndexRepository(storage),
            people=people,
            js=js,
            team_id=config.manager.team_id,
            retention_days=config.agent.blob_retention_days,
            clock=clock,
            logger=_LOGGER,
        )
    shared_cedar_lock = threading.Lock()
    shared_cedar_holder: list[Optional[CedarAccessClient]] = [None]

    def _get_shared_cedar() -> CedarAccessClient:
        with shared_cedar_lock:
            if shared_cedar_holder[0] is None:
                cedar_path = getattr(config.authorization, "cedar_binary_path", None)
                shared_cedar_holder[0] = CedarAccessClient(
                    binary=str(cedar_path) if cedar_path else None
                )
            return shared_cedar_holder[0]

    def _close_shared_cedar() -> None:
        with shared_cedar_lock:
            client = shared_cedar_holder[0]
            shared_cedar_holder[0] = None
        if client is not None:
            client.close()

    merge_access: Optional[AccessService] = None
    if config.authorization.enabled:
        merge_access = AccessService(
            store=access_repo,
            catalog=CatalogSource(config.instance_root).current(),
            cedar=_get_shared_cedar(),
            team_id=config.manager.team_id,
            agent_role_of=agent_role_resolver(config.manager.named_agent_type),
            lead_agent_type=config.manager.named_agent_type,
            folder_roots=folder_roots_provider(config.instance_root, access_repo, config.manager.team_id),
        )
    # With the knowledge base off no store is opened, and its commands are answered feature_off.
    knowledge_store = create_knowledge_repository(storage, logger=_LOGGER) if settings.enabled else None
    knowledge = KnowledgeOperations(
        knowledge_store,
        people,
        settings,
        clock,
        _LOGGER,
        personal_memory=memory_store,
        blobs=blob_service,
        access_service=merge_access,
        request_conflict_checks=config.agent.request_conflict_checks,
        send_notice_once=access_repo.create_notice_if_absent,
    )
    conversations = ConversationStore(db_path=storage.sqlite_path or "", storage_settings=storage, logger=_LOGGER,
                                      artifacts_dir=config.layout.conversation_artifacts_dir)
    topics = TopicOperations(conversations, people, clock, _LOGGER)
    schedule_store = ScheduleStore(storage_settings=storage, default_cron_timezone=config.user.timezone)
    custody_repo = TeamCustodyRepository(storage)
    scheduler: Optional[SchedulerOperations] = None
    if host is not None:
        scheduler = SchedulerOperations(
            schedule_store,
            people,
            config.manager.team_id,
            identity_fn=lambda: host.live.identity if host.live is not None else None,
            verifier_fn=lambda: (
                AuthorityTokenVerifier(host, people=access_repo, clock=clock)
                if host.live is not None
                else None
            ),
            heartbeat_store_fn=lambda: HeartbeatStore(
                db_path=storage.sqlite_path or "",
                logger_=_LOGGER,
                storage_settings=storage,
            ),
            clock=clock,
            logger=_LOGGER,
            custody_repository=custody_repo,
        )
    heartbeat_source_id = config.heartbeat.source_id or operational_id(
        HEARTBEAT_SOURCE_ID_PREFIX, config.instance_name
    )
    runtime_state_repo = create_runtime_state_repository(storage_settings=storage, logger=_LOGGER)
    system_schedule_check = SystemScheduleCheck(config, people)
    install_team_id = config.manager.team_id

    def _edge_for_gateway_runtime(runtime_id: str) -> Optional[str]:
        try:
            hosts = read_expected_hosts(config.layout.trust_expected_hosts_path)
            item = hosts.get(runtime_id)
            if item is not None:
                edges = item.edges.get(install_team_id, ())
                if edges:
                    if len(edges) > 1:
                        _LOGGER.warning(
                            "Gateway runtime serves multiple edges for team; selecting first edge for fixed_message schedule (C50). "
                            "event=team_services_gateway_multiple_edges_ambiguous team=%s runtime=%s edges=%s selected_edge=%s",
                            install_team_id,
                            runtime_id,
                            list(edges),
                            edges[0],
                        )
                    return str(edges[0])
            return None
        except Exception:
            _LOGGER.warning(
                "Could not resolve gateway edge for runtime from expected-hosts.json. "
                "event=team_services_gateway_edge_lookup_failed team=%s runtime=%s",
                install_team_id,
                runtime_id,
                exc_info=True,
            )
            return None

    schedules = ScheduleOperations(
        schedule_store,
        people,
        _delivery_refs(config),
        system_schedule_check,
        clock,
        _LOGGER,
        blobs=blob_service,
        on_schedule_installed=scheduler.issue_permit_for_schedule if scheduler is not None else None,
        conversations=conversations,
        install_defaults=ScheduleInstallDefaults(
            lead_agent_type=config.manager.named_agent_type,
            response_route=config.manager.response_queue_name,
            instance_name=config.instance_name,
            heartbeat_source_id=heartbeat_source_id,
            default_timezone=config.user.timezone,
        ),
        custody_repository=custody_repo,
        runtime_state_repository=runtime_state_repo,
        edge_for_gateway_runtime=_edge_for_gateway_runtime,
        request_conflict_checks=config.agent.request_conflict_checks,
    )
    families: list[OperationFamily] = [
        memory.family(),
        knowledge.family(),
        topics.family(),
        schedules.family(),
        OperationFamily(handlers={}, close=_close_shared_cedar),
    ]
    if blob_service is not None:
        families.append(BlobOperations(blob_service, people, _LOGGER).family())
    if host is not None:
        assert scheduler is not None
        families.append(scheduler.family())
        team_id = config.manager.team_id
        outbox_repo = Protocol1DurableOutboxRepository(storage)
        replay_ledger = Protocol1ReplayLedger(storage, receiver_scope=f"team~{team_id}")
        outbox_scope = f"team_services:{team_id}"

        def _gateway_edges() -> tuple[str, ...]:
            try:
                hosts = read_expected_hosts(config.layout.trust_expected_hosts_path)
                return validate_expected_host_edges(hosts, teams=(team_id,)).get(team_id, ())
            except Exception:
                _LOGGER.warning(
                    "Could not read configured gateway edges from expected-hosts.json. "
                    "event=team_services_gateway_edges_unreadable team=%s",
                    team_id,
                    exc_info=True,
                )
                return ()

        def _team_js_provider() -> Any:
            live = host.live
            return None if live is None else jetstream_for_host(live)

        def _team_identity_provider() -> Any:
            live = host.live
            if live is None:
                raise RuntimeError(f"Team services LiveHost for {team_id!r} is unavailable.")
            return live.identity

        def _on_team_outbox_expired(entry: Any) -> None:
            _LOGGER.error(
                "Team services protocol 1 durable outbox entry expired unsent. "
                "event=team_services_protocol1_outbox_expired team=%s kind=%s message_id=%s "
                "task_id=%s notice_id=%s reason=%s",
                team_id,
                entry.kind,
                entry.message_id,
                entry.task_id or "-",
                entry.correlation.get("notice_id", "-"),
                entry.last_error or "expired",
            )

        # Share ONE Protocol1DurableOutbox instance between TeamWorkInbox and Protocol1AdminNoticeSender
        # so _in_flight, _wakeup, and expiry reporting stay coordinated (F14, F17 / CON-3).
        shared_outbox = Protocol1DurableOutbox(
            outbox_repo,
            _team_js_provider,
            owner_scope=outbox_scope,
            identity_provider=_team_identity_provider,
            on_expired=_on_team_outbox_expired,
            clock=clock,
            logger=_LOGGER,
        )
        chat_sender = Protocol1AdminNoticeSender(
            team_id=team_id,
            live_fn=lambda: host.live,
            outbox_repository=outbox_repo,
            edges_fn=_gateway_edges,
            outbox=shared_outbox,
            owner_scope=outbox_scope,
            clock=clock,
            logger=_LOGGER,
        )
        if scheduler is not None:
            fixed_message_runner = FixedMessageScheduleRunner(
                store=schedule_store,
                team_id=team_id,
                outbox_fn=lambda: shared_outbox,
                installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
                edges_fn=_gateway_edges,
                people=people,
                clock=clock,
                logger=_LOGGER,
            )
            scheduler.set_fixed_message_runner(fixed_message_runner)
            schedules.set_on_fixed_message_changed(fixed_message_runner.wake)
        objective_repository = create_objective_repository(storage_settings=storage, logger=_LOGGER)
        team_view_writer = TeamViewWriter(
            team_id=team_id,
            records_fn=lambda: host.records,
            repository=custody_repo,
            host=host,
            objective_repository=objective_repository,
            schedule_store=schedule_store,
            people=people,
            allowed_topologies=tuple(config.agent.allowed_topologies),
            clock=clock,
            logger=_LOGGER,
        )
        if scheduler is not None:
            scheduler.set_on_run_signed(
                lambda task_id, holder_id, moment: team_view_writer.sync_scheduled_occurrence(
                    task_id=task_id,
                    holder_agent_id=holder_id,
                    state="in_progress",
                    since=moment,
                    now=moment,
                    from_run_sign=True,
                )
            )
        families.append(team_view_writer.family())
        stream_withdrawal = StreamWithdrawalService(
            team_id=team_id,
            nc_fn=lambda: host.nc if host.live is not None else None,
            partition_count_fn=lambda: (
                int(getattr(host.live.trust.store, "partition_count", DEFAULT_PARTITION_COUNT))
                if host.live is not None
                else DEFAULT_PARTITION_COUNT
            ),
            logger=_LOGGER,
        )
        access_requests_lock = threading.Lock()
        access_requests_holder: list[Any] = [None]
        access_catalog_holder: list[Any] = [None]

        def _get_access_catalog() -> Any:
            from runtime_settings.services import web_service_urls

            with access_requests_lock:
                if access_catalog_holder[0] is None:
                    service_urls = web_service_urls(config.web_services) if hasattr(config, "web_services") else None
                    access_catalog_holder[0] = CatalogSource(config.instance_root_path, service_urls=service_urls)
                return access_catalog_holder[0].current()

        def _get_access_requests_service() -> Any:
            if not getattr(config.authorization, "enabled", False):
                return None
            from access_control.inbox import StoredAccessInbox
            from access_control.requests import AccessRequests

            current_catalog = _get_access_catalog()
            with access_requests_lock:
                if access_requests_holder[0] is None:
                    service = AccessService(
                        store=access_repo,
                        catalog=current_catalog,
                        cedar=_get_shared_cedar(),
                        team_id=team_id,
                        agent_role_of=agent_role_resolver(config.manager.named_agent_type),
                        lead_agent_type=config.manager.named_agent_type,
                        folder_roots=folder_roots_provider(config.instance_root_path, access_repo, team_id),
                        clock=clock,
                    )
                    access_requests_holder[0] = AccessRequests(
                        service,
                        StoredAccessInbox(access_repo),
                        lead_agent_type=config.manager.named_agent_type,
                    )
                else:
                    # C33: Refresh the catalog on each request just like gateway & agent processes.
                    if access_requests_holder[0].service.catalog is not current_catalog:
                        access_requests_holder[0].service.catalog = current_catalog
                return access_requests_holder[0]

        def _get_shared_work_access_service() -> Optional[AccessService]:
            req_svc = _get_access_requests_service()
            return req_svc.service if req_svc is not None else None

        access_list_builder = TaskAccessListBuilder(
            team_id=team_id,
            access_service_fn=_get_shared_work_access_service,
            people=people,
            trust_fn=lambda: host.live.trust if host.live is not None else None,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            clock=clock,
            logger=_LOGGER,
        )
        access_list_notifier = TaskAccessListNotifier(
            team_id=team_id,
            custody_repository=custody_repo,
            builder=access_list_builder,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            clock=clock,
            logger=_LOGGER,
        )
        block_list_publisher = TeamBlockListPublisher(
            team_id=team_id,
            access_repository=access_repo,
            people=people,
            catalog_fn=_get_access_catalog,
            records_fn=lambda: host.records,
            agent_types_for_role=lambda role_name: (
                (config.manager.named_agent_type,) if role_name == "team_lead" else ()
            ),
            on_access_version_changed=access_list_notifier.notify_changed_tasks,
            clock=clock,
            logger=_LOGGER,
        )
        families.append(
            OperationFamily(
                handlers={},
                prepare=block_list_publisher.prepare,
                upkeep=block_list_publisher.maintain,
            )
        )
        custody_service = TeamCustodyService(
            team_id=team_id,
            repository=custody_repo,
            team_view=team_view_writer,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            blobs=blob_service,
            people=people,
            stream_withdrawal=stream_withdrawal,
            schedule_store=schedule_store,
            edges_fn=_gateway_edges,
            access_list_builder=access_list_builder,
            clock=clock,
            logger=_LOGGER,
        )
        custody_renewal = CustodyWindowRenewalService(
            team_id=team_id,
            custody_repository=custody_repo,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            trust_fn=lambda: host.live.trust if host.live is not None else None,
            records_fn=lambda: host.records,
            access_list_builder=access_list_builder,
            clock=clock,
            logger=_LOGGER,
        )
        custody_operations = CustodyOperations(
            team_id=team_id,
            custody_service=custody_service,
            people=people,
            records_fn=lambda: host.records,
            trust_fn=lambda: host.live.trust if host.live is not None else None,
            access_list_builder=access_list_builder,
            renewal_service=custody_renewal,
            clock=clock,
            logger=_LOGGER,
        )
        custody_service.set_holder_window_checker(custody_operations.holder_custody_window_open_until)
        families.append(custody_operations.family())
        plan_repository = create_plan_repository(storage_settings=storage, logger=_LOGGER)
        task_stopper = TeamTaskStopper(
            team_id=team_id,
            custody_repository=custody_repo,
            custody_service=custody_service,
            people=people,
            runtime_state_repository=runtime_state_repo,
            clock=clock,
            logger=_LOGGER,
        )
        person_steering = PersonSteeringService(
            team_id=team_id,
            repository=custody_repo,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            steering_account_wait_seconds=config.agent.steering_account_wait_seconds,
            steering_hold_seconds=config.agent.steering_hold_seconds,
            is_agent_reachable=team_view_writer.is_agent_reachable,
            team_view=team_view_writer,
            clock=clock,
            logger=_LOGGER,
        )
        custody_service.set_person_steering(person_steering)
        families.append(person_steering.family())
        steering_decisions = SteeringDecisionService(
            team_id=team_id,
            repository=custody_repo,
            custody_service=custody_service,
            person_steering=person_steering,
            team_view=team_view_writer,
            attachment_owned_by=blob_service.attachment_owned_by if blob_service is not None else None,
            clock=clock,
            logger=_LOGGER,
        )
        from storage.change_cases import ChangeCaseStore
        from team_services.change_reviews import TeamChangeReviewService, schedule_aware_expiry

        change_case_store = ChangeCaseStore(storage)
        change_reviews = TeamChangeReviewService(
            team_id=team_id,
            cases=change_case_store,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            replay_ledger=replay_ledger,
            blobs=blob_service,
            stopper=task_stopper,
            edges_fn=_gateway_edges,
            expiry_for_case=schedule_aware_expiry(schedule_store, logger=_LOGGER),
            clock=clock,
            logger=_LOGGER,
        )
        families.append(OperationFamily(handlers={}, upkeep=change_reviews._maintain))
        access_decisions = TeamAccessDecisionService(
            team_id=team_id,
            access_repository=access_repo,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            replay_ledger=replay_ledger,
            change_reviews=change_reviews,
            access_list_builder=access_list_builder,
            logger=_LOGGER,
        )
        access_requests = TeamAccessRequestService(
            team_id=team_id,
            requests_fn=_get_access_requests_service,
            people=people,
            custody_repository=custody_repo,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            replay_ledger=replay_ledger,
            authorization_enabled_fn=lambda: bool(getattr(config.authorization, "enabled", False)),
            change_reviews=change_reviews,
            access_list_builder=access_list_builder,
            clock=clock,
            logger=_LOGGER,
        )
        task_activity = TaskActivityReader(
            team_id=team_id,
            held_records=runtime_state_repo,
            access_requests=access_repo,
            clock=clock,
            logger=_LOGGER,
        )
        coordination_repo = create_coordination_repository(storage)

        shared_work_operations = SharedWorkOperations(
            coordination_repo,
            people,
            custody_repo,
            access_service_fn=_get_shared_work_access_service,
            activity=task_activity,
            outbox_fn=lambda: shared_outbox,
            installation_fn=lambda: host.live.identity.installation if host.live is not None else None,
            clock=clock,
            logger=_LOGGER,
        )
        custody_service.set_shared_work(shared_work_operations)
        families.append(shared_work_operations.family())
        task_operations = TaskOperations(
            team_id=team_id,
            custody_repository=custody_repo,
            custody_service=custody_service,
            stopper=task_stopper,
            people=people,
            schedule_store=schedule_store,
            plan_repository=plan_repository,
            activity=task_activity,
            steering=person_steering,
            steering_decisions=steering_decisions,
            mid_turn_steering_for=mid_turn_steering_settings(config),
            attachment_owned_by=blob_service.attachment_owned_by if blob_service is not None else None,
            lead_agent_type=config.manager.named_agent_type,
            team_view=team_view_writer,
            access_repository=access_repo,
            access_decisions=access_decisions,
            change_reviews=change_reviews,
            coordination_repository=coordination_repo,
            clock=clock,
            logger=_LOGGER,
        )
        families.append(task_operations.family())
        objective_work_repository = create_objective_work_repository(storage, logger=_LOGGER)
        durable_owner_scope_repository = create_durable_owner_scope_repository(
            storage_settings=storage, logger=_LOGGER
        )
        heartbeat_store = HeartbeatStore(
            db_path=storage.sqlite_path or "",
            logger_=_LOGGER,
            storage_settings=storage,
        )
        objective_operations = ObjectiveOperations(
            team_id=team_id,
            lead_agent_type=config.manager.named_agent_type,
            objective_repository=objective_repository,
            durable_owner_scope_repository=durable_owner_scope_repository,
            plan_repository=plan_repository,
            objective_work_repository=objective_work_repository,
            custody_repository=custody_repo,
            stopper=task_stopper,
            people=people,
            schedule_store=schedule_store,
            heartbeat_store=heartbeat_store,
            may_change_system_schedule=system_schedule_check,
            blobs=blob_service,
            team_view=team_view_writer,
            clock=clock,
            logger=_LOGGER,
        )
        families.append(objective_operations.family())
        work_inbox = TeamWorkInbox(
            team_id=team_id,
            live_fn=lambda: host.live,
            conversations=conversations,
            outbox_repository=outbox_repo,
            replay_ledger=replay_ledger,
            blobs=blob_service,
            custody=custody_service,
            person_steering=person_steering,
            access_decisions=access_decisions,
            access_requests=access_requests,
            outbox=shared_outbox,
            on_expired=_on_team_outbox_expired,
            refresh_trust_fn=host.refresh_trust,
            owner_scope=outbox_scope,
            clock=clock,
            logger=_LOGGER,
        )
        families.append(work_inbox.family())
        dead_letters = DeadLetterService(
            team_id=config.manager.team_id,
            live_fn=lambda: host.live,
            access_repository=access_repo,
            people=people,
            chat_sender=chat_sender,
            refresh_trust_fn=host.refresh_trust,
            clock=clock,
            logger=_LOGGER,
        )
        departure = TeamPersonDepartureService(
            team_id=config.manager.team_id,
            live_fn=lambda: host.live,
            people=people,
            blobs=blob_service,
            custody=custody_service,
            access_repository=access_repo,
            clock=clock,
            logger=_LOGGER,
        )
        families.append(
            TeamPersonDataOperations(
                dead_letters=dead_letters,
                departure=departure,
                people=people,
                logger=_LOGGER,
            ).family()
        )
        person_standing_operations = PersonStandingOperations(
            team_id=team_id,
            people=people,
            custody_repository=custody_repo,
            stopper=task_stopper,
            objectives=objective_operations,
            objective_repository=objective_repository,
            departure_repository=PersonDepartureRepository(storage),
            schedule_store=schedule_store,
            heartbeat_store=heartbeat_store,
            departure_service=departure,
            access_repository=access_repo,
            layout=config.layout,
            security_layer_mode=config.security_layer.mode,
            clock=clock,
            logger=_LOGGER,
        )
        families.append(person_standing_operations.family())
    return families


def mid_turn_steering_settings(config: GatewayInstanceConfig) -> MidTurnSteeringFor:
    """Each agent type's effective ``mid_turn_steering`` setting, as its agents read it.

    The team default (``agent.mid_turn_steering``, with the shipped defaults merged in by
    ``runtime_settings.agents``) with the type's own override from ``agent_types`` laid
    over it, as ``config_loader.resolve_agent_type_settings`` builds an agent's settings.
    ``tasks.steer`` answers ``feature_off`` from it before accepting guidance (Step 8 C03).
    """

    def _for(agent_type: Optional[str]) -> dict[str, Any]:
        base = dict(config.agent.mid_turn_steering or {})
        override = config.agent_types.get(agent_type or "") if agent_type else None
        own = getattr(getattr(override, "agent", None), "mid_turn_steering", None)
        return deep_merge_dicts(base, dict(own)) if own else base

    return _for


def _delivery_refs(config: GatewayInstanceConfig) -> DeliveryRefs | None:
    """The instance's delivery reference key, which the launcher creates; without it chat lists are refused."""

    try:
        return DeliveryRefs.load(config.layout, config.manager.team_id)
    except Exception:
        _LOGGER.warning("The delivery reference key cannot be read; a chat's own schedule list is refused until the "
                        "launcher creates it. event=team_services_delivery_ref_key_missing")
        return None


async def run_team_services(config: GatewayInstanceConfig) -> None:
    team = config.manager.team_id
    stop = asyncio.Event()
    # A connection that closes for good stops the services and exits with code 1. The lock's renewal
    # (LockConnectionClosed, event=team_services_nats_closed) notices too; whichever comes first ends it.
    unexpected_close = UnexpectedCloseSignal(force_exit_after_seconds=DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS)
    adapter = NatsTransportAdapter(config=transport_config(config), team_id=team, logger=_LOGGER,
                                   on_unexpected_close=unexpected_close.make_handler(
                                       _LOGGER, event="team_services_nats_close", stop=stop.set))
    from custom_transport.protocol1.nats_operator import has_host_nats_credentials

    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)
    if not has_host_nats_credentials(config.layout, TEAM_SERVICES_RUNTIME):
        _LOGGER.error(
            "Team services cannot start without operator-mode NATS credentials (bootstrap-nats.json "
            "or nats-credential.json); refusing unauthenticated NATS connection. "
            "event=team_services_start_refused reason=missing_nats_credentials runtime=%s",
            TEAM_SERVICES_RUNTIME,
        )
        raise SystemExit(1)
    try:
        host = MessageHost(
            config.layout,
            team_services_profile(team),
            nc=None,
            adapter=adapter,
            logger=_LOGGER,
        )
        await host.start(report=False)
        relays = Relays(host, team, config.manager.named_agent_type, _LOGGER)
        nc = getattr(host, "nc", None)
        js = blob_store_handle(nc) if nc is not None else None
        await serve_team(
            host,
            team,
            stop,
            [*team_operations(config, host.clock, js=js, host=host), relays.family()],
            credential_lifetime_seconds=config.transport.nats.credential_lifetime_seconds,
            initial_spread_settle_seconds=DEFAULT_INITIAL_SPREAD_SETTLE_SECONDS,
            initial_spread_max_wait_seconds=DEFAULT_INITIAL_SPREAD_MAX_WAIT_SECONDS,
            empty_rebalance_grace_seconds=DEFAULT_EMPTY_REBALANCE_GRACE_SECONDS,
        )
        # The handler logged why (event=team_services_nats_close).
        unexpected_close.exit_if_triggered()
    except LockLost as lost:
        # Exit code 1 for the launcher's supervisor, which stops the team (module docstring).
        _LOGGER.error("The team services stop. event=team_services_stopped reason=%s", lost)
        raise SystemExit(1) from None
    finally:
        unexpected_close.cancel_deadline()
        with contextlib.suppress(Exception):
            await adapter.close()
