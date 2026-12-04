"""Protocol 1 for live tests that run real agents in this process, as the launcher sets it up.

The installation authority, the team services and this process's message host (the team
lead's host, ``custom_agents.agent_host``) run on the shared live NATS server; agents this
test starts afterwards attach to the host on their own, as under the launcher
(``strands_main.py --host-runtime``). Use it as ``async with protocol1_team(...) as host``.

When it ends, also after a failure, it deletes the test's installation and team keys in the
protocol 1 buckets every run on the server shares (``_remove_what_the_team_left``). The streams
and buckets this process created for the team go at the end of the test, through the ``nats``
marker (``tests.live_nats_support``), so every caller must be marked ``nats``;
``protocol1_team`` fails at once without it.
"""

from __future__ import annotations

import asyncio
import contextlib
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, Iterable

import nats
from nats.js.errors import NotFoundError

from custom_agents.agent_host import AgentProcessHost, lead_host_profile
from custom_agents.agent_requests import configure_process_host
from custom_agents.live_controls import EVENT_HANDLERS, LIVE_CONTROL_HANDLERS
from custom_agents.relayed_task_controls import RELAYED_HANDLERS
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_transport.protocol1.bucket_reads import list_keys
from custom_transport.protocol1.host_keys import load_authority_keys, load_host_keys
from custom_transport.protocol1.host_runtime import MessageHost
from docker import message_hosts
from installation_authority.service import AUTHORITY_RUNTIME, InstallationAuthority
from live_nats_client import nats_connect_options, nats_transport_config_from_env
from runtime_settings.instance_layout import InstanceLayout
from team_services.process import TEAM_SERVICES_RUNTIME, serve_team, team_services_profile

# Through the tests package, as tests/conftest.py imports it: the recorder state lives in that
# module object, and a path-based import would load a second copy with none.
from tests.live_nats_support import require_stream_recorder
from tests.queue_limits_support import TEST_QUEUE_LIMITS


async def _connect(stack: AsyncExitStack, runtime: str):
    connection = await nats.connect(**nats_connect_options(nats_transport_config_from_env()),
                                    inbox_prefix=f"_INBOX.{runtime}".encode(), allow_reconnect=False)
    stack.push_async_callback(connection.close)
    return connection


async def _remove_what_the_team_left(nc, installation: str, team: str) -> None:
    """Delete this test's installation and team keys in the ``UA1_*`` buckets every run on the server shares.

    The buckets stay, and only the keys under this test's own installation and team ids go: no
    stream deletion can do that. The team's own buckets and streams are deleted by the ``nats``
    marker, which knows which of them this process created. Host records (``UA1_HOSTS``, keyed by
    host id alone, which other runs share) expire on their own within a minute.
    """

    jetstream = nc.jetstream()
    owned = {"UA1_CERTS": (f"host.{installation}.", f"revocations.{installation}", f"session.{installation}.{team}."),
             "UA1_AGENTS": (f"{team}.",), "UA1_PLACEMENT": (f"{team}.",),
             "UA1_LOCKS": (f"team_services.{team}",)}
    for name, filters in owned.items():
        with contextlib.suppress(NotFoundError):  # a bucket this run never created
            # The contract forbids purging bucket streams. Delete only this
            # test's keys with ordinary markers, which keep other teams intact.
            keys = await list_keys(jetstream, name)
            bucket = await jetstream.key_value(name)
            for key in keys:
                if any(key.startswith(prefix) if prefix.endswith(".") else key == prefix for prefix in filters):
                    await bucket.delete(key)


@asynccontextmanager
async def protocol1_team(tmp_path: Path, team_id: str, agent_types: Iterable[str], *,
                         session_limit: int = 8, enable_work: bool = False,
                         storage_settings: object | None = None) -> AsyncIterator[AgentProcessHost]:
    require_stream_recorder("protocol1_team")
    layout = InstanceLayout.at(tmp_path / "protocol1")
    lead_profile = lead_host_profile(team_id, agent_types, session_limit)
    services_profile = team_services_profile(team_id)
    stop = asyncio.Event()
    async with AsyncExitStack() as stack:
        hosts = {profile.runtime: message_hosts.expected_host(layout, profile)
                 for profile in (services_profile, lead_profile)}
        gateway_profile = None
        if enable_work:
            from custom_transport.protocol1.joining import HostProfile
            from release_version import release_version

            gateway_profile = HostProfile(
                "gateway",
                (team_id,),
                ("gateway",),
                software={"name": "universal-agents", "version": release_version()},
            )
            hosts[gateway_profile.runtime] = message_hosts.expected_host(
                layout, gateway_profile, edges={team_id: ("web",)}
            )
        installation = message_hosts.prepare_message_host_trust(layout, hosts, partitions=DEFAULT_PARTITION_COUNT)
        authority = InstallationAuthority(layout, load_authority_keys(layout), load_host_keys(layout, AUTHORITY_RUNTIME),
                                          partitions=DEFAULT_PARTITION_COUNT, queues=TEST_QUEUE_LIMITS)
        authority_nc = await _connect(stack, AUTHORITY_RUNTIME)
        await authority.start(authority_nc, teams=[team_id])
        placement_task: asyncio.Task | None = None
        services = MessageHost(layout, services_profile, await _connect(stack, TEAM_SERVICES_RUNTIME))
        families = ()
        if enable_work:
            import logging
            from nats.js.api import ConsumerConfig

            from custom_messages.wire.queues import edge_consumer, pool_consumer
            from custom_transport.protocol1.contract_files import transport as contract_transport
            from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, jetstream_for_host
            from custom_transport.protocol1.live import utc_now
            from storage import resolve_storage_settings
            from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
            from storage.protocol1_replay_ledger import Protocol1ReplayLedger
            from storage.team_custody_repository import TeamCustodyRepository
            from team_services.custody import TeamCustodyService
            from team_services.stream_withdrawal import StreamWithdrawalService
            from team_services.team_view import TeamViewTaskWriter
            from team_services.work_inbox import TeamWorkInbox

            placement_task = asyncio.create_task(authority.follow_placements(stop))
            ts_storage = storage_settings or resolve_storage_settings(
                {"backend": "sqlite", "sqlite": {"path": str(tmp_path / "team_services_work.db")}}
            )
            outbox_repo = Protocol1DurableOutboxRepository(ts_storage)
            replay_ledger = Protocol1ReplayLedger(ts_storage, receiver_scope=f"team~{team_id}")
            custody_repo = TeamCustodyRepository(ts_storage)
            logger = logging.getLogger("protocol1_team_support")
            outbox = Protocol1DurableOutbox(
                outbox_repo,
                lambda: None if services.live is None else jetstream_for_host(services.live),
                owner_scope=f"team_services:{team_id}",
                identity_provider=lambda: services.live.identity,  # type: ignore[union-attr]
                clock=utc_now,
                logger=logger,
            )
            team_view = TeamViewTaskWriter(
                team_id=team_id,
                records_fn=lambda: services.records,
                repository=custody_repo,
                clock=utc_now,
                logger=logger,
            )
            stream_withdrawal = StreamWithdrawalService(
                team_id=team_id,
                nc_fn=lambda: None if services.live is None else services.live.nc,
                logger=logger,
            )
            custody_service = TeamCustodyService(
                team_id=team_id,
                repository=custody_repo,
                team_view=team_view,
                outbox_fn=lambda: outbox,
                installation_fn=lambda: services.live.identity.installation if services.live is not None else None,
                stream_withdrawal=stream_withdrawal,
                clock=utc_now,
                logger=logger,
            )
            work_inbox = TeamWorkInbox(
                team_id=team_id,
                live_fn=lambda: services.live,
                conversations=None,
                outbox_repository=outbox_repo,
                replay_ledger=replay_ledger,
                custody=custody_service,
                outbox=outbox,
                refresh_trust_fn=services.refresh_trust,
                owner_scope=f"team_services:{team_id}",
                clock=utc_now,
                logger=logger,
            )
            families = (work_inbox.family(),)
            tr = contract_transport()
            auth_js = authority_nc.jetstream()
            edge_cons = edge_consumer(tr, team_id, "web")
            with contextlib.suppress(Exception):
                await auth_js.add_consumer(edge_cons.stream, config=ConsumerConfig(**edge_cons.config))
            for a_type in agent_types:
                if a_type != "TeamArchitect":
                    p_cons = pool_consumer(tr, team_id, a_type)
                    with contextlib.suppress(Exception):
                        await auth_js.add_consumer(p_cons.stream, config=ConsumerConfig(**p_cons.config))

        serving = asyncio.create_task(serve_team(services, team_id, stop, families=families, credentials_enforced=False))
        gateway_host: MessageHost | None = None
        if enable_work and gateway_profile is not None:
            gateway_host = MessageHost(layout, gateway_profile, await _connect(stack, gateway_profile.runtime))
            await gateway_host.start(report=False)
        host = AgentProcessHost(layout, lead_profile, team_id, handlers={**RELAYED_HANDLERS, **LIVE_CONTROL_HANDLERS},
                                event_handlers=dict(EVENT_HANDLERS))
        if gateway_host is not None:
            host._test_gateway_host = gateway_host  # type: ignore[attr-defined]
        configure_process_host(host)
        try:
            yield host
        finally:
            configure_process_host(None)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(host.stop(), timeout=10)
            stop.set()
            if placement_task is not None:
                placement_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await asyncio.wait_for(placement_task, timeout=10)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(serving, timeout=10)
            await _remove_what_the_team_left(authority_nc, installation, team_id)
