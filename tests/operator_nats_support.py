"""Reusable live operator-mode NATS 2.15.3 helper for Protocol 1 integration tests.

Starts a real operator-mode ``nats-server`` with generated operator/account signing keys,
mints real per-host ``bootstrap-nats.json`` credentials via ``prepare_message_host_trust``,
and runs ``InstallationAuthority`` with ``OperatorModeRevoker`` so production fail-closed
credential checks on gateways and agent hosts run authentically without weakening guards.
"""

from __future__ import annotations

import asyncio
import shutil
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator, Iterable, Mapping, Optional, Sequence

import pytest

from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.partitions import account_mappings
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.host_keys import load_authority_keys, load_host_keys
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from custom_transport.protocol1.joining import HostProfile
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    ensure_bundled_nats_operator_keys,
    sign_authority_user_jwt,
    sign_system_user_jwt,
)
from docker import message_hosts
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker
from installation_authority.service import AUTHORITY_RUNTIME, InstallationAuthority
from ua_kernel.instance_layout import InstanceLayout
from team_services.process import serve_team
from team_services.profile import team_services_profile
from tests.queue_limits_support import TEST_QUEUE_LIMITS
from tests.test_nats_operator_auth_and_rotation import _start_operator_nats, _stop_proc


@dataclass
class OperatorNatsCluster:
    """Running operator-mode NATS 2.15.3 server + InstallationAuthority for one test."""

    nats_url: str
    layout: InstanceLayout
    installation: str
    team: str
    op_keys: Any
    signing_keys: Any
    authority: InstallationAuthority
    auth_adapter: NatsTransportAdapter
    sys_adapter: NatsTransportAdapter
    partitions: int = DEFAULT_PARTITION_COUNT
    credential_lifetime_seconds: int = 300

    def build_adapter(
        self,
        runtime: str,
        *,
        jetstream: bool = True,
        team_id: Optional[str] = None,
    ) -> NatsTransportAdapter:
        """Create an operator-mode ``NatsTransportAdapter`` for ``runtime`` (connects via bootstrap join)."""

        return NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[self.nats_url],
                name=f"op-{runtime}",
                jetstream_enabled=jetstream,
                reply_inbox_runtime=runtime,
                reconnect_time_wait_seconds=0.05,
            ),
            team_id=team_id or self.team,
        )

    async def start_host(
        self,
        stack: AsyncExitStack,
        profile: HostProfile,
        *,
        jetstream: bool = True,
    ) -> tuple[MessageHost, NatsTransportAdapter]:
        """Start a ``MessageHost`` with real two-phase operator-mode bootstrap join."""

        adapter = self.build_adapter(profile.runtime, jetstream=jetstream)
        host = MessageHost(self.layout, profile, None, adapter=adapter)
        await host.start()
        stack.push_async_callback(adapter.close)
        return host, adapter

    async def start_team_services(
        self,
        stack: AsyncExitStack,
        *,
        families: Sequence[Any] = (),
        stop: Optional[asyncio.Event] = None,
        extra_serve_kwargs: Optional[Mapping[str, Any]] = None,
        wait_ready: bool = True,
    ) -> tuple[MessageHost, NatsTransportAdapter, asyncio.Task[None], asyncio.Event]:
        """Start ``team_services`` with real operator-mode NATS credentials and return ``(host, adapter, task, stop)``."""

        from tests.test_live_team_services import until_team_services_serve

        stop_ev = stop or asyncio.Event()
        ts_profile = team_services_profile(self.team)
        ts_adapter = self.build_adapter(TEAM_SERVICES_RUNTIME, jetstream=True)
        ts_host = MessageHost(self.layout, ts_profile, None, adapter=ts_adapter)
        kwargs: dict[str, Any] = {
            "credential_lifetime_seconds": self.credential_lifetime_seconds,
        }
        if extra_serve_kwargs:
            kwargs.update(extra_serve_kwargs)
        serving = asyncio.create_task(serve_team(ts_host, self.team, stop_ev, families, **kwargs))

        async def _cleanup() -> None:
            stop_ev.set()
            try:
                await asyncio.wait_for(serving, timeout=10.0)
            except BaseException:
                serving.cancel()
                await asyncio.gather(serving, return_exceptions=True)
            await ts_adapter.close()

        stack.push_async_callback(_cleanup)
        if wait_ready:
            await until_team_services_serve(ts_host, serving)
        return ts_host, ts_adapter, serving, stop_ev


@asynccontextmanager
async def operator_nats_installation(
    nats_dir: Path,
    layout: InstanceLayout,
    team: str,
    profiles: Iterable[HostProfile],
    *,
    partitions: int = DEFAULT_PARTITION_COUNT,
    credential_lifetime_seconds: int = 300,
    edges_by_runtime: Optional[Mapping[str, Mapping[str, tuple[str, ...]]]] = None,
) -> AsyncIterator[OperatorNatsCluster]:
    """Start a real operator-mode NATS 2.15.3 server, mint host credentials, and start ``InstallationAuthority``."""

    if shutil.which("nats-server") is None:
        pytest.fail("Live operator-mode NATS tests require the 'nats-server' binary on PATH.")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    hosts: dict[str, Any] = {}
    for profile in profiles:
        edges = None
        if edges_by_runtime and profile.runtime in edges_by_runtime:
            edges = edges_by_runtime[profile.runtime]
        elif "gateway" in profile.roles:
            edges = {t: (profile.runtime,) for t in profile.teams}
        hosts[profile.runtime] = message_hosts.expected_host(layout, profile, edges=edges)
    installation = message_hosts.prepare_message_host_trust(
        layout,
        hosts,
        partitions=partitions,
        credential_lifetime_seconds=credential_lifetime_seconds,
    )
    proc, nats_url, _port = _start_operator_nats(
        nats_dir,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=partitions,
    )
    try:
        async with AsyncExitStack() as stack:
            authority_keys = load_authority_keys(layout)
            auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
            auth_source = NatsJwtCredentialSource(
                refresh_fn=lambda: (
                    sign_authority_user_jwt(
                        signing_keys,
                        user_public_key=auth_host_keys.nats_public_key,
                        installation=installation,
                        teams=(team,),
                        lifetime_seconds=credential_lifetime_seconds,
                    )[0],
                    auth_host_keys.nats_signing_key(),
                )
            )
            sys_source = NatsJwtCredentialSource(
                refresh_fn=lambda: (
                    sign_system_user_jwt(op_keys, lifetime_seconds=credential_lifetime_seconds)[0],
                    op_keys.system_user_key,
                )
            )
            auth_adapter = NatsTransportAdapter(
                config=NatsTransportConfig(
                    servers=[nats_url],
                    name="op-authority",
                    jetstream_enabled=False,
                    credential_source=auth_source,
                    reply_inbox_runtime=AUTHORITY_RUNTIME,
                )
            )
            sys_adapter = NatsTransportAdapter(
                config=NatsTransportConfig(
                    servers=[nats_url],
                    name="op-sys",
                    jetstream_enabled=False,
                    credential_source=sys_source,
                    reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
                )
            )
            await auth_adapter.connect()
            stack.push_async_callback(auth_adapter.close)
            await sys_adapter.connect()
            stack.push_async_callback(sys_adapter.close)
            assert auth_adapter.nats_connection is not None and sys_adapter.nats_connection is not None

            revoker = OperatorModeRevoker(
                op_keys.operator_signing_key,
                AccountBaseClaims(
                    account_public_key=signing_keys.account_public_key,
                    signing_keys=(signing_keys.signing_public_key,),
                    mappings=account_mappings(partitions),
                ),
                sys_adapter.nats_connection,
            )
            authority = InstallationAuthority(
                layout,
                authority_keys,
                auth_host_keys,
                partitions=partitions,
                queues=TEST_QUEUE_LIMITS,
                nats_account_public_key=signing_keys.account_public_key,
                nats_account_signing_key=signing_keys.signing_key,
                revoker=revoker,
                credential_lifetime_seconds=credential_lifetime_seconds,
            )
            await authority.start(auth_adapter.nats_connection, teams=[team])
            stop_follow = asyncio.Event()
            follow_task = asyncio.create_task(authority.follow_placements(stop_follow))

            async def _stop_follow() -> None:
                stop_follow.set()
                await asyncio.gather(follow_task, return_exceptions=True)

            stack.push_async_callback(_stop_follow)
            yield OperatorNatsCluster(
                nats_url=nats_url,
                layout=layout,
                installation=installation,
                team=team,
                op_keys=op_keys,
                signing_keys=signing_keys,
                authority=authority,
                auth_adapter=auth_adapter,
                sys_adapter=sys_adapter,
                partitions=partitions,
                credential_lifetime_seconds=credential_lifetime_seconds,
            )
    finally:
        _stop_proc(proc)
