"""Live operator-mode NATS 2.15.3 E2E and least-privilege enforcement tests (Checkpoint 5).

Verifies against real isolated ``nats-server`` v2.15.3 processes running in strict operator mode:
1. Least-privilege JWT enforcement across all roles (joining_host, worker_host, lead_host,
   gateway, team_services, installation_authority, TrustReader, cli_inspector), proving real
   NATS refuses cross-role, cross-host, cross-partition, cross-inbox, stream-delete, and $SYS
   operations while allowing each role's legitimate traffic.
2. Full lifecycle: bundled operator-mode server -> InstallationAuthority with OperatorModeRevoker
   -> two-phase bootstrap join cutover -> active Protocol1DurableReceiver + Protocol1DurableOutbox
   surviving routine renewal rotation AND handover step-2 key rotation (K1 -> K2) -> cross-process
   signed revocation signal (trust/nats-revocations.json) -> PartitionService (credentials_enforced=True)
   promptly completing reassignment well under credential_lifetime_seconds + CLOCK_SKEW_SECONDS ->
   revoked key K1 rejected on reconnect.
3. External operator-mode server mode: assistant_cli nats external-account-setup writes
   nats-account-signing.json (0600) without nats-bundled-operator.json, InstallationAuthority runs
   with LifetimeWaitRevoker (supports_instant_revocation=False), and PartitionService waits the
   full credential_lifetime_seconds + CLOCK_SKEW_SECONDS before reassigning a released partition.
4. Live #192 F16 test: concurrent JetStream KV reads/writes/watches/locks succeed across repeated
   $SYS.REQ.CLAIMS.UPDATE account reloads without unhandled NoRespondersError.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
import threading
import time
from contextlib import AsyncExitStack
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import nats
import pytest

from assistant_cli import _nats_external_account_setup, build_parser
from assistant_gateway.message_host import GATEWAY_RUNTIME, gateway_profile
from custom_agents.agent_host import (
    LEAD_HOST_RUNTIME,
    AgentProcessHost,
    lead_host_profile,
    startup_agent_host_profile,
)
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentTurnExecutionState,
)
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS, PROTOCOL
from custom_messages.wire.partitions import (
    OWNED,
    RELEASED,
    account_mappings,
    agent_partition,
    partition_owner_key,
)
from custom_messages.wire.queues import QueueLimits, agent_consumers
from custom_messages.wire.trust import sign_state
from custom_transport.base import FetchPolicy
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_transport.protocol1.host_keys import (
    load_authority_keys,
    load_host_keys,
)
from custom_transport.protocol1.host_partitions import draw_agent_id
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.live import Receiver
from custom_transport.protocol1.nats_jwt import (
    SYSTEM_ACCOUNT_LIMITS,
    NatsSigningKey,
    encode_account_jwt,
    encode_operator_jwt,
)
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    account_signing_keys_path,
    bundled_operator_keys_path,
    ensure_bundled_nats_operator_keys,
    load_host_bootstrap_nats_credential,
    load_host_nats_credential,
    load_nats_account_signing_keys,
    load_trust_reader_nats_credential,
    load_trust_reader_nats_key,
    sign_authority_user_jwt,
    sign_cli_inspector_jwt,
    sign_system_user_jwt,
)
from custom_transport.protocol1.nats_revocations_signal import (
    NatsRevocationsSignalReader,
)
from custom_transport.protocol1.trust_reader import TrustReader
from docker import message_hosts
from docker.nats_service import contract_server_settings
from installation_authority.revocation import (
    AccountBaseClaims,
    LifetimeWaitRevoker,
    OperatorModeRevoker,
)
from installation_authority.service import InstallationAuthority
from protocol1_durable.durable_outbox import (
    Protocol1DurableOutbox,
    Protocol1DurableOutboxRepository,
)
from protocol1_durable.durable_receiver import (
    DurableConsumerSpec,
    Protocol1DurableReceiver,
)
from runtime_settings.instance_config import GatewayInstanceConfig
from runtime_settings.transport import QueueSettings
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from team_services.lock import SingleInstanceLock
from team_services.partitions import PartitionService
from team_services.process import serve_team
from team_services.profile import team_services_profile
from tests.own_nats_server import own_nats_server
from tests.test_live_message_contract import nats_server
from tests.test_nats_operator_auth_and_rotation import (
    _start_operator_nats,
    _stop_proc,
    needs_nats_server,
)
from ua_kernel.instance_layout import InstanceLayout

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats]

TEAM = "team_cp5"
PARTITIONS = 8
DEFINITION = "DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0"


def _queue_limits(partitions: int = PARTITIONS) -> QueueLimits:
    queues = QueueSettings(partitions=partitions)
    return QueueLimits(
        max_bytes=queues.max_bytes.model_dump(),
        max_messages_per_subject=queues.max_messages_per_subject,
        replicas=1,
    )


async def _wait_until(predicate, *, timeout: float = 15.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = predicate()
        if asyncio.iscoroutine(result):
            result = await result
        if result:
            return
        await asyncio.sleep(interval)
    result = predicate()
    if asyncio.iscoroutine(result):
        result = await result
    assert result


async def _connect_raw_with_errors(
    stack: AsyncExitStack,
    url: str,
    *,
    user_jwt: str,
    user_key: NatsSigningKey,
    inbox_prefix: str,
    name: str,
) -> tuple[Any, asyncio.Queue[Exception]]:
    errors: asyncio.Queue[Exception] = asyncio.Queue()
    source = NatsJwtCredentialSource(user_jwt, user_key)
    nc = await nats.connect(
        url,
        name=name,
        inbox_prefix=inbox_prefix.encode("utf-8"),
        user_jwt_cb=source.user_jwt_cb,
        signature_cb=source.signature_cb,
        error_cb=errors.put,
        allow_reconnect=False,
        connect_timeout=5,
    )
    stack.push_async_callback(nc.close)
    return nc, errors


async def _drain_errors(errors: asyncio.Queue[Exception]) -> None:
    while not errors.empty():
        errors.get_nowait()


async def _assert_permission_violation(
    nc: Any,
    errors: asyncio.Queue[Exception],
    *,
    action: str,
    subject: str,
) -> None:
    await _drain_errors(errors)
    if action == "publish":
        await nc.publish(subject, b"{}")
    elif action == "subscribe":
        await nc.subscribe(subject)
    else:
        raise ValueError(action)
    await nc.flush(timeout=5)
    err = await asyncio.wait_for(errors.get(), timeout=3.0)
    assert "permissions violation" in str(err).lower(), (
        f"Expected permissions violation on {action} {subject}, got {err!r}"
    )


def _build_host_adapter(nats_url: str, runtime: str, *, jetstream: bool = True) -> NatsTransportAdapter:
    return NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=[nats_url],
            name=f"cp5-{runtime}",
            jetstream_enabled=jetstream,
            reply_inbox_runtime=runtime,
            reconnect_time_wait_seconds=0.05,
        ),
        team_id=TEAM,
    )


async def _start_authority_pair(
    stack: AsyncExitStack,
    layout: InstanceLayout,
    nats_url: str,
    *,
    installation: str,
    op_keys: Any,
    signing_keys: Any,
    credential_lifetime_seconds: int = 300,
    clock=None,
) -> tuple[InstallationAuthority, NatsTransportAdapter, NatsTransportAdapter]:
    authority_keys = load_authority_keys(layout)
    auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
    auth_source = NatsJwtCredentialSource(
        refresh_fn=lambda: (
            sign_authority_user_jwt(
                signing_keys,
                user_public_key=auth_host_keys.nats_public_key,
                installation=installation,
                teams=(TEAM,),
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
            name="cp5-authority",
            jetstream_enabled=False,
            credential_source=auth_source,
            reply_inbox_runtime=AUTHORITY_RUNTIME,
        )
    )
    sys_adapter = NatsTransportAdapter(
        config=NatsTransportConfig(
            servers=[nats_url],
            name="cp5-sys",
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
            mappings=account_mappings(PARTITIONS),
        ),
        sys_adapter.nats_connection,
    )
    kwargs: dict[str, Any] = {}
    if clock is not None:
        kwargs["clock"] = clock
    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=PARTITIONS,
        queues=_queue_limits(PARTITIONS),
        nats_account_public_key=signing_keys.account_public_key,
        nats_account_signing_key=signing_keys.signing_key,
        revoker=revoker,
        credential_lifetime_seconds=credential_lifetime_seconds,
        **kwargs,
    )
    await authority.start(auth_adapter.nats_connection, teams=[TEAM])
    stop_follow = asyncio.Event()
    follow_task = asyncio.create_task(authority.follow_placements(stop_follow))

    async def _stop_follow() -> None:
        stop_follow.set()
        await asyncio.gather(follow_task, return_exceptions=True)

    stack.push_async_callback(_stop_follow)
    return authority, auth_adapter, sys_adapter


# -- 1. Multi-role least-privilege permission enforcement on real NATS 2.15.3 ----------------------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_least_privilege_all_roles(tmp_path: Path) -> None:
    """A3/A6: real NATS 2.15.3 enforces least-privilege permissions across every process role."""

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    worker_rt = "worker-host-1"
    worker_profile = startup_agent_host_profile(TEAM, worker_rt, "Researcher")
    lead_profile = lead_host_profile(TEAM, ("TeamArchitect", "Researcher"), 4)
    ts_profile = team_services_profile(TEAM)
    gw_profile = gateway_profile(TEAM)
    joiner_rt = "worker-joiner"
    joiner_profile = startup_agent_host_profile(TEAM, joiner_rt, "Researcher")

    hosts = {
        LEAD_HOST_RUNTIME: message_hosts.expected_host(layout, lead_profile),
        worker_rt: message_hosts.expected_host(layout, worker_profile),
        joiner_rt: message_hosts.expected_host(layout, joiner_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
        GATEWAY_RUNTIME: message_hosts.expected_host(layout, gw_profile, edges={TEAM: (GATEWAY_RUNTIME,)}),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _port = _start_operator_nats(
        tmp_path / "nats",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            _authority, auth_adapter, _sys_adapter = await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=op_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=300,
            )

            # Start lead-host, worker-host, and gateway first so PartitionService splits partitions
            # evenly between lead-host and worker-host on initial assignment!
            lead_adapter = _build_host_adapter(nats_url, LEAD_HOST_RUNTIME)
            lead_host = MessageHost(layout, lead_profile, None, adapter=lead_adapter)
            await lead_host.start()
            stack.push_async_callback(lead_adapter.close)

            worker_adapter = _build_host_adapter(nats_url, worker_rt)
            worker_host = MessageHost(layout, worker_profile, None, adapter=worker_adapter)
            await worker_host.start()
            stack.push_async_callback(worker_adapter.close)

            gw_adapter = _build_host_adapter(nats_url, GATEWAY_RUNTIME)
            gw_host = MessageHost(layout, gw_profile, None, adapter=gw_adapter)
            await gw_host.start()
            stack.push_async_callback(gw_adapter.close)

            # Start team-services using real two-phase join.
            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(serve_team(ts_host, TEAM, stop_ts, credential_lifetime_seconds=300))

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host.live is not None, timeout=15.0)

            # Wait for both lead_host and worker_host to own distinct partitions!
            async def _owned_partitions(host: MessageHost, rt: str) -> list[int]:
                assert host.records is not None
                out: list[int] = []
                for key in await host.records.keys("partition_owner", f"{TEAM}.partition.", team=TEAM):
                    rec = await host.records.read_report("partition_owner", key, now=host.clock())
                    if rec is not None and rec.record.body.state == OWNED and rec.record.body.host == rt:
                        out.append(int(rec.record.body.partition))
                return sorted(out)

            await _wait_until(
                lambda: _owned_partitions(worker_host, worker_rt),
                timeout=20.0,
            )
            worker_parts = await _owned_partitions(worker_host, worker_rt)
            lead_parts = await _owned_partitions(lead_host, LEAD_HOST_RUNTIME)
            assert worker_parts and lead_parts
            assert set(worker_parts).isdisjoint(set(lead_parts))
            worker_part = worker_parts[0]
            lead_part = lead_parts[0]

            # Renew both hosts requesting their owned partitions so their JWTs scope strictly to them!
            await worker_host.renew(partitions=worker_parts)
            await lead_host.renew(partitions=lead_parts)

            # --- Role 1: joining_host (bootstrap-nats.json) ---
            boot = load_host_bootstrap_nats_credential(layout, joiner_rt)
            joiner_nc, joiner_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=boot.jwt,
                user_key=boot.signing_key(),
                inbox_prefix=f"_INBOX.{joiner_rt}.join",
                name="probe-joining-host",
            )
            # Refused: non-join inbox, another host's join subject/inbox, svc.team, KV_UA1_CERTS, stream delete, $SYS
            await _assert_permission_violation(joiner_nc, joiner_errs, action="subscribe", subject=f"_INBOX.{joiner_rt}.regular")
            await _assert_permission_violation(joiner_nc, joiner_errs, action="publish", subject=f"ua.v1._install.{LEAD_HOST_RUNTIME}.svc")
            await _assert_permission_violation(joiner_nc, joiner_errs, action="subscribe", subject=f"_INBOX.{LEAD_HOST_RUNTIME}.join.x")
            await _assert_permission_violation(joiner_nc, joiner_errs, action="publish", subject=f"ua.v1.{TEAM}.{joiner_rt}.svc.team")
            await _assert_permission_violation(joiner_nc, joiner_errs, action="publish", subject="$JS.API.DIRECT.GET.KV_UA1_CERTS")
            await _assert_permission_violation(joiner_nc, joiner_errs, action="publish", subject=f"$JS.API.STREAM.DELETE.UA1_PART_{TEAM}~0")
            await _assert_permission_violation(joiner_nc, joiner_errs, action="publish", subject="$SYS.REQ.CLAIMS.UPDATE")

            # --- Role 2: worker_host (persisted scoped JWT) ---
            w_cred = load_host_nats_credential(layout, worker_rt)
            w_keys = load_host_keys(layout, worker_rt)
            w_nc, w_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=w_cred.jwt,
                user_key=w_keys.nats_signing_key(),
                inbox_prefix=f"_INBOX.{worker_rt}",
                name="probe-worker-host",
            )
            # Allowed: stream info on KV_UA1_PLACEMENT and consumer info on its own partition stream
            placement_info = await w_nc.jetstream().stream_info("KV_UA1_PLACEMENT")
            assert placement_info.config.name == "KV_UA1_PLACEMENT"
            await _drain_errors(w_errs)
            await w_nc.publish(f"$JS.API.CONSUMER.INFO.UA1_PART_{TEAM}~{worker_part}.agent~allowed", b"")
            await w_nc.flush(timeout=3)
            await asyncio.sleep(0.05)
            assert w_errs.empty(), f"Own partition consumer info was unexpectedly refused: {w_errs.get_nowait()}"
            # Refused: other hosts' inboxes, lead's partition stream consumer, spoofed sender, stream delete, $SYS
            await _assert_permission_violation(w_nc, w_errs, action="subscribe", subject=f"_INBOX.{GATEWAY_RUNTIME}.x")
            await _assert_permission_violation(w_nc, w_errs, action="subscribe", subject=f"_INBOX.{LEAD_HOST_RUNTIME}.x")
            await _assert_permission_violation(
                w_nc,
                w_errs,
                action="publish",
                subject=f"$JS.API.CONSUMER.MSG.NEXT.UA1_PART_{TEAM}~{lead_part}.agent~stolen",
            )
            await _assert_permission_violation(
                w_nc,
                w_errs,
                action="publish",
                subject=f"ua.v1._install.{LEAD_HOST_RUNTIME}.svc",
            )
            await _assert_permission_violation(
                w_nc,
                w_errs,
                action="publish",
                subject=f"ua.v1.{TEAM}.{LEAD_HOST_RUNTIME}.svc.team",
            )
            await _assert_permission_violation(
                w_nc,
                w_errs,
                action="publish",
                subject=f"$JS.API.STREAM.DELETE.UA1_PART_{TEAM}~{worker_part}",
            )
            await _assert_permission_violation(w_nc, w_errs, action="publish", subject="$SYS.REQ.CLAIMS.UPDATE")

            # --- Role 3: lead_host ---
            l_cred = load_host_nats_credential(layout, LEAD_HOST_RUNTIME)
            l_keys = load_host_keys(layout, LEAD_HOST_RUNTIME)
            l_nc, l_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=l_cred.jwt,
                user_key=l_keys.nats_signing_key(),
                inbox_prefix=f"_INBOX.{LEAD_HOST_RUNTIME}",
                name="probe-lead-host",
            )
            await _assert_permission_violation(l_nc, l_errs, action="subscribe", subject=f"_INBOX.{GATEWAY_RUNTIME}.x")
            await _assert_permission_violation(
                l_nc,
                l_errs,
                action="publish",
                subject=f"$JS.API.CONSUMER.MSG.NEXT.UA1_PART_{TEAM}~{worker_part}.agent~stolen",
            )
            await _assert_permission_violation(l_nc, l_errs, action="publish", subject="$KV.UA1_CERTS.forged")
            await _assert_permission_violation(l_nc, l_errs, action="publish", subject=f"ua.v1.{TEAM}.{GATEWAY_RUNTIME}.svc.team")
            await _assert_permission_violation(l_nc, l_errs, action="publish", subject=f"$JS.API.STREAM.DELETE.UA1_TEAM_WORK_{TEAM}")
            await _assert_permission_violation(l_nc, l_errs, action="publish", subject="$SYS.REQ.CLAIMS.UPDATE")

            # --- Role 4: gateway ---
            g_cred = load_host_nats_credential(layout, GATEWAY_RUNTIME)
            g_keys = load_host_keys(layout, GATEWAY_RUNTIME)
            g_nc, g_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=g_cred.jwt,
                user_key=g_keys.nats_signing_key(),
                inbox_prefix=f"_INBOX.{GATEWAY_RUNTIME}",
                name="probe-gateway",
            )
            await _assert_permission_violation(g_nc, g_errs, action="publish", subject=f"ua.v1.{TEAM}.{GATEWAY_RUNTIME}.svc.scheduler")
            await _assert_permission_violation(g_nc, g_errs, action="publish", subject="$JS.API.STREAM.DELETE.LEGACY_WORK")
            await _assert_permission_violation(g_nc, g_errs, action="subscribe", subject=f"_INBOX.{LEAD_HOST_RUNTIME}.x")
            await _assert_permission_violation(g_nc, g_errs, action="publish", subject="$SYS.REQ.CLAIMS.UPDATE")

            # --- Role 5: team_services ---
            ts_cred = load_host_nats_credential(layout, TEAM_SERVICES_RUNTIME)
            ts_keys = load_host_keys(layout, TEAM_SERVICES_RUNTIME)
            ts_probe_nc, ts_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=ts_cred.jwt,
                user_key=ts_keys.nats_signing_key(),
                inbox_prefix=f"_INBOX.{TEAM_SERVICES_RUNTIME}",
                name="probe-team-services",
            )
            await _assert_permission_violation(ts_probe_nc, ts_errs, action="publish", subject="$KV.UA1_CERTS.forged")
            await _assert_permission_violation(ts_probe_nc, ts_errs, action="publish", subject=f"$JS.API.STREAM.DELETE.UA1_TEAM_WORK_{TEAM}")
            await _assert_permission_violation(ts_probe_nc, ts_errs, action="publish", subject="$SYS.REQ.CLAIMS.UPDATE")

            # --- Role 6: installation_authority (installation account connection cannot touch $SYS.>) ---
            auth_keys_probe = load_host_keys(layout, AUTHORITY_RUNTIME)
            auth_jwt_probe, _ = sign_authority_user_jwt(
                signing_keys,
                user_public_key=auth_keys_probe.nats_public_key,
                installation=installation,
                teams=(TEAM,),
                lifetime_seconds=300,
            )
            a_nc, a_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=auth_jwt_probe,
                user_key=auth_keys_probe.nats_signing_key(),
                inbox_prefix=f"_INBOX.{AUTHORITY_RUNTIME}",
                name="probe-authority",
            )
            await _assert_permission_violation(a_nc, a_errs, action="publish", subject="$SYS.REQ.CLAIMS.UPDATE")
            await _assert_permission_violation(a_nc, a_errs, action="subscribe", subject=f"_INBOX.{LEAD_HOST_RUNTIME}.x")
            await _assert_permission_violation(a_nc, a_errs, action="publish", subject=f"ua.v1.{TEAM}.{AUTHORITY_RUNTIME}.svc.team")

            # --- Role 6b: $SYS revoker JWT (SEC-02: least privilege on $SYS account) ---
            sys_probe_jwt, _ = sign_system_user_jwt(
                op_keys,
                account_public_key=signing_keys.account_public_key,
                lifetime_seconds=300,
                sys_runtime=AUTHORITY_SYS_RUNTIME,
            )
            sys_probe_nc, sys_probe_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=sys_probe_jwt,
                user_key=op_keys.system_user_key,
                inbox_prefix=f"_INBOX.{AUTHORITY_SYS_RUNTIME}",
                name="probe-sys-revoker",
            )
            await _assert_permission_violation(sys_probe_nc, sys_probe_errs, action="publish", subject="$SYS.REQ.SERVER.PING.VARZ")
            await _assert_permission_violation(sys_probe_nc, sys_probe_errs, action="subscribe", subject="$SYS.>")
            await _assert_permission_violation(sys_probe_nc, sys_probe_errs, action="subscribe", subject="_INBOX.other.>")

            # --- Role 7: TrustReader (secure-tool-broker) ---
            reader_cred = load_trust_reader_nats_credential(layout, "secure-tool-broker")
            reader_key = load_trust_reader_nats_key(layout, "secure-tool-broker")
            r_nc, r_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=reader_cred.jwt,
                user_key=reader_key,
                inbox_prefix="_INBOX.secure-tool-broker",
                name="probe-trust-reader",
            )
            # Allowed: direct read of KV_UA1_CERTS
            reader_snap = await TrustReader.snapshot(layout, "secure-tool-broker", r_nc)
            assert reader_snap.store.certificates_of_runtime(installation, AUTHORITY_RUNTIME)
            # Refused: writes to KV_UA1_CERTS, svc.team, svc.authority, stream delete, gateway inbox
            await _assert_permission_violation(r_nc, r_errs, action="publish", subject="$KV.UA1_CERTS.forged")
            await _assert_permission_violation(r_nc, r_errs, action="publish", subject=f"ua.v1.{TEAM}.secure-tool-broker.svc.team")
            await _assert_permission_violation(r_nc, r_errs, action="publish", subject="$JS.API.STREAM.DELETE.KV_UA1_CERTS")
            await _assert_permission_violation(r_nc, r_errs, action="subscribe", subject=f"_INBOX.{GATEWAY_RUNTIME}.x")

            # --- Role 8: cli_inspector (C04 + C24) ---
            cli_rt = "cli-a1b2c3d4"
            cli_key = NatsSigningKey.generate("user")
            cli_jwt, _ = sign_cli_inspector_jwt(
                signing_keys,
                cli_runtime=cli_rt,
                user_public_key=cli_key.public_key,
                lifetime_seconds=300,
            )
            c_nc, c_errs = await _connect_raw_with_errors(
                stack,
                nats_url,
                user_jwt=cli_jwt,
                user_key=cli_key,
                inbox_prefix=f"_INBOX.{cli_rt}",
                name="probe-cli-inspector",
            )
            # Allowed: $JS.API.INFO and $JS.API.STREAM.LIST
            info_msg = await c_nc.request("$JS.API.INFO", b"", timeout=3.0)
            assert json.loads(info_msg.data)["streams"] > 0
            list_msg = await c_nc.request("$JS.API.STREAM.LIST", b"{}", timeout=3.0)
            assert "streams" in json.loads(list_msg.data)
            # Refused (C24): $JS.API.STREAM.NAMES, $JS.API.STREAM.INFO.*, stream delete, svc.team, gateway inbox
            await _assert_permission_violation(c_nc, c_errs, action="publish", subject="$JS.API.STREAM.NAMES")
            await _assert_permission_violation(c_nc, c_errs, action="publish", subject=f"$JS.API.STREAM.INFO.UA1_TEAM_WORK_{TEAM}")
            await _assert_permission_violation(c_nc, c_errs, action="publish", subject=f"$JS.API.STREAM.DELETE.UA1_TEAM_WORK_{TEAM}")
            await _assert_permission_violation(c_nc, c_errs, action="publish", subject=f"ua.v1.{TEAM}.{cli_rt}.svc.team")
            await _assert_permission_violation(c_nc, c_errs, action="subscribe", subject=f"_INBOX.{GATEWAY_RUNTIME}.x")
    finally:
        _stop_proc(proc)


# -- 2. Full lifecycle: bootstrap join, active receiver/outbox across renewal & handover step 2 ---


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_full_lifecycle_handover_step2_rotation_and_cross_process_signal(
    tmp_path: Path,
) -> None:
    """A3/A4/A6: active Protocol1DurableReceiver + Outbox stay alive across routine renewal AND
    handover step-2 key rotation (K1 -> K2); authority revokes K1 via $SYS and writes signed
    trust/nats-revocations.json; PartitionService (credentials_enforced=True, lifetime=60s)
    completes reassignment to worker-2 promptly (<15s instead of 68s) and K1 is refused on reconnect."""

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)

    w1_rt, w2_rt = "worker-host-1", "worker-host-2"
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    w2_profile = startup_agent_host_profile(TEAM, w2_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    gw_profile = gateway_profile(TEAM)

    hosts = {
        w1_rt: message_hosts.expected_host(layout, w1_profile),
        w2_rt: message_hosts.expected_host(layout, w2_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
        GATEWAY_RUNTIME: message_hosts.expected_host(layout, gw_profile, edges={TEAM: (GATEWAY_RUNTIME,)}),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=60
    )

    proc, nats_url, _port = _start_operator_nats(
        tmp_path / "nats",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            _authority, _auth_adapter, _sys_adapter = await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=op_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=60,
            )

            # Start team-services with production default credentials_enforced=True and lifetime=60s (wait=68s!).
            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(ts_host, TEAM, stop_ts, credential_lifetime_seconds=60, credentials_enforced=True)
            )

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host.live is not None, timeout=15.0)

            # Start gateway and worker-1 via two-phase bootstrap join cutover.
            gw_adapter = _build_host_adapter(nats_url, GATEWAY_RUNTIME)
            gw_host = MessageHost(layout, gw_profile, None, adapter=gw_adapter)
            await gw_host.start()
            stack.push_async_callback(gw_adapter.close)

            w1_adapter = _build_host_adapter(nats_url, w1_rt)
            w1_host = MessageHost(layout, w1_profile, None, adapter=w1_adapter)
            await w1_host.start()
            stack.push_async_callback(w1_adapter.close)

            async def _partitions_of(host: MessageHost, rt: str) -> list[int]:
                assert host.records is not None
                owned: list[int] = []
                for key in await host.records.keys("partition_owner", f"{TEAM}.partition.", team=TEAM):
                    rec = await host.records.read_report("partition_owner", key, now=host.clock())
                    if rec is not None and rec.record.body.state == OWNED and rec.record.body.host == rt:
                        owned.append(int(rec.record.body.partition))
                return sorted(owned)

            # worker-1 owns all 8 partitions initially.
            async def _w1_owns_all() -> bool:
                return len(await _partitions_of(w1_host, w1_rt)) == PARTITIONS

            await _wait_until(_w1_owns_all, timeout=15.0)
            w1_initial_parts = await _partitions_of(w1_host, w1_rt)
            assert len(w1_initial_parts) == PARTITIONS
            # Renew worker-1 requesting all 8 owned partitions so its JWT grants access to them.
            await w1_host.renew(partitions=w1_initial_parts)

            # Pick a partition that will STAY on worker-1 after worker-2 joins (deterministic hash/order:
            # PartitionService keeps the lower-numbered partitions on worker-1, e.g. partition 0).
            kept_part = 0
            agent_id = draw_agent_id(TEAM, [kept_part], prefix="researcher", partition_count=PARTITIONS)
            assert agent_partition(TEAM, agent_id, PARTITIONS) == kept_part
            assert w1_host.live is not None
            # Open a real agent session on worker-1 so authority creates the agent's durable consumer.
            opened = await w1_host.live.request(
                "sessions.open",
                {
                    "request_id": "open-cp5-1",
                    "agent": agent_id,
                    "agent_type": "Researcher",
                    "definition_sha256": DEFINITION,
                },
                {"installation": installation, "team": TEAM, "target": "team_services", "id": TEAM},
                team=TEAM,
                timeout=10,
            )
            assert opened.raw["body"]["outcome"] == "ok"
            sess_doc = opened.raw["body"]["session"]
            w1_host.live.trust.add(json.dumps(sess_doc).encode("utf-8"), now=w1_host.clock())
            w1_host.live.identity = w1_host.live.identity.with_session(agent_id, sess_doc["body"]["session"])

            # Wait for placed_consumers reconciler to create the durable control consumer on UA1_PART_<team>~0.
            control_qc = next(
                c for c in agent_consumers(contract_transport(), TEAM, agent_id, PARTITIONS)
                if c.name == f"control~{agent_id}"
            )
            w1_js = w1_adapter.nats_connection.jetstream()

            async def _consumer_exists() -> bool:
                try:
                    await w1_js.consumer_info(control_qc.stream, control_qc.name)
                    return True
                except Exception:
                    return False

            await _wait_until(_consumer_exists, timeout=15.0)

            # Set up active Protocol1DurableReceiver on worker-1 and Protocol1DurableOutbox on team-services!
            rx_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "rx.db")))
            outbox_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "outbox.db")))
            replay_ledger = Protocol1ReplayLedger(rx_storage, receiver_scope=f"agent:{agent_id}")
            outbox_repo = Protocol1DurableOutboxRepository(outbox_storage)
            ts_outbox = Protocol1DurableOutbox(
                outbox_repo,
                ts_adapter.nats_connection.jetstream(),
                owner_scope=f"team_services:{TEAM_SERVICES_RUNTIME}",
                identity_provider=lambda: ts_host.live.identity,  # type: ignore[union-attr]
                partitions=PARTITIONS,
            )
            drainer_stop = asyncio.Event()
            drainer_task = asyncio.create_task(ts_outbox.run_drainer(drainer_stop))

            async def _stop_drainer() -> None:
                drainer_stop.set()
                await asyncio.gather(drainer_task, return_exceptions=True)

            stack.push_async_callback(_stop_drainer)

            received_ids: list[str] = []
            rx_event = asyncio.Event()

            async def _on_delivery(delivery) -> ReplayStatus:
                received_ids.append(str(delivery.verified.raw["body"]["task_id"]))
                rx_event.set()
                return ReplayStatus.APPLIED

            receiver = Protocol1DurableReceiver(
                spec=DurableConsumerSpec.from_queue_consumer(
                    control_qc,
                    name=f"cp5:control:{agent_id}",
                    policy=FetchPolicy.CONTINUOUS,
                ),
                js=w1_js,
                live=w1_host.live,
                receiver=Receiver(installation, TEAM, "agent", agent_id, w1_rt, agent_role="worker"),
                handler=_on_delivery,
                replay_ledger=replay_ledger,
                dead_letter_setter=SimpleNamespace(set_aside=lambda *a, **kw: None),  # type: ignore[arg-type]
                is_closing=lambda: w1_adapter.is_closing,
            )
            await receiver.start()
            stack.push_async_callback(receiver.stop)

            async def _send_and_expect(task_id: str) -> None:
                rx_event.clear()
                result = await ts_outbox.enqueue_and_publish(
                    team=TEAM,
                    kind="wait.ended",
                    audience={
                        "installation": installation,
                        "team": TEAM,
                        "target": "agent",
                        "id": agent_id,
                    },
                    body={
                        "wait_id": f"wait-{task_id}",
                        "root_task_id": "task_root_cp5",
                        "task_id": task_id,
                        "ended": {"why": "record_removed"},
                    },
                )
                assert result.published is True, result
                await asyncio.wait_for(rx_event.wait(), timeout=15.0)
                assert task_id in received_ids

            # Baseline delivery BEFORE any credential rotation.
            w1_nc_obj = w1_adapter.nats_connection
            k1_public = w1_host.identity.keys.nats_public_key
            k1_seed = w1_host.identity.keys.nats_signing_key()
            k1_jwt = load_host_nats_credential(layout, w1_rt).jwt
            await _send_and_expect("before-rotation")

            # --- Routine renewal rotation in-place (same client object, active receiver & outbox) ---
            await asyncio.sleep(1.1)
            await w1_host.renew(partitions=w1_initial_parts)
            assert w1_adapter.nats_connection is w1_nc_obj
            await _send_and_expect("after-routine-renewal")

            # --- Start worker-2 -> triggers PartitionService rebalance -> RELEASED -> handover step 2 ---
            rebalance_start = time.monotonic()
            w2_adapter = _build_host_adapter(nats_url, w2_rt)
            w2_host = MessageHost(layout, w2_profile, None, adapter=w2_adapter)
            await w2_host.start()
            stack.push_async_callback(w2_adapter.close)

            # Wait for PartitionService to mark some partitions RELEASED, then worker-1 executes
            # handover step 2 (renewing for ONLY its remaining OWNED partitions, which automatically
            # triggers key rotation K1 -> K2), authority revokes K1 via $SYS and writes
            # trust/nats-revocations.json, and PartitionService promptly assigns to worker-2!
            async def _any_released_for_w1() -> bool:
                assert w1_host.records is not None
                for key in await w1_host.records.keys("partition_owner", f"{TEAM}.partition.", team=TEAM):
                    rec = await w1_host.records.read_report("partition_owner", key, now=w1_host.clock())
                    if rec is not None and rec.record.body.state == RELEASED and rec.record.body.host == w1_rt:
                        return True
                return False

            await _wait_until(_any_released_for_w1, timeout=15.0)
            w1_kept_parts = await _partitions_of(w1_host, w1_rt)
            assert w1_kept_parts and len(w1_kept_parts) < len(w1_initial_parts)
            # Handover step 2: asking for strictly fewer partitions automatically rotates K1 -> K2!
            await w1_host.renew(partitions=w1_kept_parts)
            k2_public = w1_host.identity.keys.nats_public_key
            assert k2_public != k1_public
            assert w1_adapter.nats_connection is w1_nc_obj

            # PartitionService must learn K1's confirmed revocation via trust/nats-revocations.json
            # and assign partitions to worker-2 WELL BEFORE the 68s lifetime+skew fallback!
            await _wait_until(lambda: _partitions_of(w2_host, w2_rt), timeout=15.0)
            elapsed = time.monotonic() - rebalance_start
            assert elapsed < 30.0, f"Handover took {elapsed:.1f}s; expected prompt completion via revocation signal"
            w2_parts = await _partitions_of(w2_host, w2_rt)
            w1_after_parts = await _partitions_of(w1_host, w1_rt)
            assert w2_parts and w1_after_parts
            assert set(w2_parts).isdisjoint(set(w1_after_parts))

            # Cross-process signal file on disk confirms K1 revoked.
            reader = NatsRevocationsSignalReader(
                layout.trust_nats_revocations_path,
                ts_host.live.trust.store,  # type: ignore[union-attr]
                installation,
            )
            assert reader.is_revoked(k1_public) is True

            # Old revoked key K1 is rejected by real NATS 2.15.3 on reconnect!
            k1_source = NatsJwtCredentialSource(k1_jwt, k1_seed)
            with pytest.raises(Exception):
                await nats.connect(
                    nats_url,
                    user_jwt_cb=k1_source.user_jwt_cb,
                    signature_cb=k1_source.signature_cb,
                    allow_reconnect=False,
                    connect_timeout=3,
                )

            # Active receiver on worker-1 STILL receives traffic on its retained partition over K2!
            assert kept_part in w1_after_parts
            await _send_and_expect("after-handover-key-rotation")
    finally:
        _stop_proc(proc)


# -- 3. External operator-mode NATS server + external-account-setup + LifetimeWaitRevoker ---------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_operator_mode_external_server_setup_and_lifetime_wait_fallback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A2/A4/A6: external operator-mode server (no bundled operator key in instance):
    assistant_cli nats external-account-setup writes 0600 nats-account-signing.json and renders
    exact account settings; InstallationAuthority runs with LifetimeWaitRevoker (supports_instant_revocation=False);
    PartitionService holds RELEASED partition until credential_lifetime_seconds + CLOCK_SKEW_SECONDS elapses."""

    # Simulate an operator's external NATS 2.15.3 server whose operator keys live OUTSIDE the instance.
    ext_dir = tmp_path / "external_nats_operator"
    ext_dir.mkdir()
    op = NatsSigningKey.generate("operator")
    op_signing = NatsSigningKey.generate("operator")
    sys_acc = NatsSigningKey.generate("account")
    sys_signing = NatsSigningKey.generate("account")
    inst_acc = NatsSigningKey.generate("account")
    inst_signing = NatsSigningKey.generate("account")
    mappings = account_mappings(PARTITIONS)

    op_jwt_path = ext_dir / "operator.jwt"
    op_jwt_path.write_text(
        encode_operator_jwt(op, "ext-op", system_account=sys_acc.public_key, signing_keys=[op_signing.public_key]),
        encoding="utf-8",
    )
    sys_jwt = encode_account_jwt(
        op_signing,
        sys_acc.public_key,
        "SYS",
        signing_keys=[sys_signing.public_key],
        limits=SYSTEM_ACCOUNT_LIMITS,
        issued_at=1,
    )
    inst_jwt = encode_account_jwt(
        op_signing,
        inst_acc.public_key,
        "UA_EXTERNAL",
        signing_keys=[inst_signing.public_key],
        mappings=mappings,
        issued_at=1,
    )
    jwt_dir = ext_dir / "jwt"
    jwt_dir.mkdir(mode=0o700)
    _js_cfg, control_line, _min_ver = contract_server_settings()
    conf_path = ext_dir / "nats.conf"
    conf_path.write_text(
        json.dumps(
            {
                "operator": str(op_jwt_path),
                "system_account": sys_acc.public_key,
                "resolver": {"type": "full", "dir": str(jwt_dir), "allow_delete": False},
                "resolver_preload": {sys_acc.public_key: sys_jwt, inst_acc.public_key: inst_jwt},
                "max_control_line": control_line,
                "jetstream": {"sync_interval": "always"},
            }
        ),
        encoding="utf-8",
    )

    # Operator runs `assistant_cli nats external-account-setup` with the account public key + signing seed.
    config = GatewayInstanceConfig.create(
        instance_name="ext-op-test",
        instance_root=str(tmp_path / "instance"),
        team_id=TEAM,
        timezone="UTC",
    )
    config.transport.queues.partitions = PARTITIONS
    config_path = config.save()
    seed_file = tmp_path / "ext_account_signing.seed"
    seed_file.write_text(inst_signing.seed() + "\n", encoding="utf-8")
    os.chmod(seed_file, 0o600)
    parser = build_parser()
    args = parser.parse_args(
        [
            "nats",
            "external-account-setup",
            "--config",
            str(config_path),
            "--account-public-key",
            inst_acc.public_key,
            "--signing-seed-file",
            str(seed_file),
        ]
    )
    _nats_external_account_setup(args)
    rendered_text = capsys.readouterr().out

    layout = config.layout
    assert account_signing_keys_path(layout).exists()
    assert stat.S_IMODE(os.lstat(account_signing_keys_path(layout)).st_mode) == 0o600
    assert not bundled_operator_keys_path(layout).exists()
    assert inst_acc.public_key in rendered_text
    assert inst_signing.public_key in rendered_text
    assert "sync_interval" in rendered_text and "always" in rendered_text
    assert f"partition({PARTITIONS},1,3)" in rendered_text

    signing_keys = load_nats_account_signing_keys(layout)
    w1_rt, w2_rt = "worker-ext-1", "worker-ext-2"
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    w2_profile = startup_agent_host_profile(TEAM, w2_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    hosts = {
        w1_rt: message_hosts.expected_host(layout, w1_profile),
        w2_rt: message_hosts.expected_host(layout, w2_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=60
    )

    with own_nats_server(nats_server(), ext_dir, "-c", str(conf_path)) as nats_url:
        async with AsyncExitStack() as stack:
            clock_now = [datetime.now(timezone.utc)]
            clock = lambda: clock_now[0]  # noqa: E731

            authority_keys = load_authority_keys(layout)
            auth_host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
            auth_source = NatsJwtCredentialSource(
                refresh_fn=lambda: (
                    sign_authority_user_jwt(
                        signing_keys,
                        user_public_key=auth_host_keys.nats_public_key,
                        installation=installation,
                        teams=(TEAM,),
                        lifetime_seconds=300,
                    )[0],
                    auth_host_keys.nats_signing_key(),
                )
            )
            auth_adapter = NatsTransportAdapter(
                config=NatsTransportConfig(
                    servers=[nats_url],
                    name="ext-authority",
                    jetstream_enabled=False,
                    credential_source=auth_source,
                    reply_inbox_runtime=AUTHORITY_RUNTIME,
                )
            )
            await auth_adapter.connect()
            stack.push_async_callback(auth_adapter.close)

            # External server mode: LifetimeWaitRevoker() (no bundled operator key!).
            authority = InstallationAuthority(
                layout,
                authority_keys,
                auth_host_keys,
                partitions=PARTITIONS,
                queues=_queue_limits(PARTITIONS),
                nats_account_public_key=signing_keys.account_public_key,
                nats_account_signing_key=signing_keys.signing_key,
                revoker=LifetimeWaitRevoker(),
                credential_lifetime_seconds=60,
                clock=clock,
            )
            await authority.start(auth_adapter.nats_connection, teams=[TEAM])

            # Signed revocation signal must explicitly declare supports_instant_revocation=False.
            raw_signal = json.loads(layout.trust_nats_revocations_path.read_text(encoding="utf-8"))
            assert raw_signal["supports_instant_revocation"] is False

            # Join team-services and worker-1 over the external operator-mode server.
            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter, clock=clock)
            await ts_host.start(report=False)
            stack.push_async_callback(ts_adapter.close)

            w1_adapter = _build_host_adapter(nats_url, w1_rt)
            w1_host = MessageHost(layout, w1_profile, None, adapter=w1_adapter, clock=clock)
            await w1_host.start()
            stack.push_async_callback(w1_adapter.close)

            assert ts_host.records is not None and ts_host.live is not None
            partitions = PartitionService(
                ts_host.records,
                ts_host.live.trust,
                installation,
                TEAM,
                asyncio.Lock(),
                clock,
                logging.getLogger("test.cp5.external"),
                credential_lifetime_seconds=60,
                credentials_enforced=True,
                nats_revocations_path=layout.trust_nats_revocations_path,
            )
            await partitions.reconcile()

            # Join worker-2 -> PartitionService marks half the partitions RELEASED.
            w2_adapter = _build_host_adapter(nats_url, w2_rt)
            w2_host = MessageHost(layout, w2_profile, None, adapter=w2_adapter, clock=clock)
            await w2_host.start()
            stack.push_async_callback(w2_adapter.close)
            await partitions.reconcile()

            # Even after worker-1 rotates its NATS key, external mode has NO instant revocation:
            # before credential_lifetime_seconds + CLOCK_SKEW_SECONDS (68s), released partitions MUST STAY RELEASED!
            await w1_host.renew(rotate_nats_key=True)
            clock_now[0] = clock_now[0] + timedelta(seconds=60 + CLOCK_SKEW_SECONDS - 2)
            await w1_host.publish_liveness()
            await w2_host.publish_liveness()
            await partitions.reconcile()

            async def _states() -> dict[str, int]:
                counts: dict[str, int] = {}
                for key in await ts_host.records.keys("partition_owner", f"{TEAM}.partition.", team=TEAM):  # type: ignore[union-attr]
                    rec = await ts_host.records.read_report("partition_owner", key, now=clock())  # type: ignore[union-attr]
                    if rec is not None:
                        tag = f"{rec.record.body.state}:{rec.record.body.host}"
                        counts[tag] = counts.get(tag, 0) + 1
                return counts

            before_expiry = await _states()
            assert before_expiry.get(f"{RELEASED}:{w1_rt}", 0) > 0
            assert before_expiry.get(f"{OWNED}:{w2_rt}", 0) == 0

            # Once credential_lifetime_seconds + CLOCK_SKEW_SECONDS elapses, PartitionService reassigns to worker-2!
            clock_now[0] = clock_now[0] + timedelta(seconds=5)
            await w1_host.publish_liveness()
            await w2_host.publish_liveness()
            await partitions.reconcile()
            after_expiry = await _states()
            assert after_expiry.get(f"{OWNED}:{w2_rt}", 0) >= 1


# -- 4. Live #192 F16 stress test: KV retry during repeated $SYS.REQ.CLAIMS.UPDATE reloads --------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_kv_no_responders_retry_during_repeated_claims_updates(tmp_path: Path) -> None:
    """A5/A6 (#192 F16): concurrent JetStream KV reads, writes, and locks survive 10 consecutive
    $SYS.REQ.CLAIMS.UPDATE account reloads on real NATS 2.15.3 with zero unhandled NoRespondersError."""

    layout = InstanceLayout.at(tmp_path / "instance")
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    ts_profile = team_services_profile(TEAM)
    hosts = {TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile)}
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _port = _start_operator_nats(
        tmp_path / "nats",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            _authority, _auth_adapter, sys_adapter = await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=op_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=300,
            )
            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            await ts_host.start(report=False)
            stack.push_async_callback(ts_adapter.close)
            assert ts_host.records is not None and ts_host.nc is not None

            revoker = OperatorModeRevoker(
                op_keys.operator_signing_key,
                AccountBaseClaims(
                    account_public_key=signing_keys.account_public_key,
                    signing_keys=(signing_keys.signing_public_key,),
                    mappings=account_mappings(PARTITIONS),
                ),
                sys_adapter.nats_connection,
            )

            lock = SingleInstanceLock.on_connection(
                ts_host.nc, TEAM, TEAM_SERVICES_RUNTIME, ts_host.clock, logging.getLogger("test.f16.lock")
            )
            stop = asyncio.Event()
            assert await lock.acquire(stop) is True
            stack.push_async_callback(lock.release)

            async def _push_reloads() -> None:
                for idx in range(10):
                    dummy_key = NatsSigningKey.generate("user").public_key
                    outcome = await revoker.revoke(dummy_key, revoke_until=int(time.time()) + 300)
                    assert outcome.revoked is True
                    await asyncio.sleep(0.02)

            async def _hammer_kv() -> int:
                assert ts_host.live is not None
                cert = ts_host.live.identity.certificate
                ops = 0
                for idx in range(25):
                    key = partition_owner_key(TEAM, idx % PARTITIONS, PARTITIONS)
                    now_ts = ts_host.clock()
                    document = {
                        "record": "partition_owner",
                        "protocol": PROTOCOL,
                        "key": key,
                        "writer": {
                            "type": "host",
                            "installation": cert.installation,
                            "runtime": cert.runtime,
                            "membership_epoch": cert.membership_epoch,
                            "key_id": cert.key_id,
                        },
                        "sequence": idx + 1,
                        "issued_at": format_timestamp(now_ts),
                        "body": {
                            "team": TEAM,
                            "partition": idx % PARTITIONS,
                            "state": OWNED,
                            "host": TEAM_SERVICES_RUNTIME,
                            "host_epoch": 1,
                            "assigned_at": format_timestamp(now_ts),
                            "reason": "rebalanced",
                        },
                    }
                    signed = sign_state(document, ts_host.live.identity.keys.application_key)
                    await ts_host.records.put("partition_owner", key, signed)
                    got = await ts_host.records.read_report("partition_owner", key, now=ts_host.clock())
                    assert got is not None and got.record.body.host == TEAM_SERVICES_RUNTIME
                    ops += 2
                return ops

            watch_stop = asyncio.Event()
            watched_keys: list[str] = []

            async def _watch_kv() -> None:
                assert ts_host.records is not None
                async for watched_key, _raw in ts_host.records.watch("partition_owner", f"{TEAM}.>"):
                    watched_keys.append(watched_key)
                    if watch_stop.is_set():
                        break

            async def _renew_lock_repeatedly() -> int:
                renewals = 0
                for _ in range(10):
                    await lock.renew()
                    renewals += 1
                    await asyncio.sleep(0.02)
                return renewals

            async def _list_keys_repeatedly() -> int:
                assert ts_host.records is not None
                listed = 0
                for _ in range(8):
                    await ts_host.records.keys("partition_owner", f"{TEAM}.")
                    listed += 1
                    await asyncio.sleep(0.025)
                return listed

            watch_task = asyncio.create_task(_watch_kv())
            try:
                _, ops_done, lock_renewals, key_listings = await asyncio.gather(
                    _push_reloads(),
                    _hammer_kv(),
                    _renew_lock_repeatedly(),
                    _list_keys_repeatedly(),
                )
            finally:
                watch_stop.set()
                watch_task.cancel()
                await asyncio.gather(watch_task, return_exceptions=True)
            assert ops_done == 50
            assert lock_renewals == 10
            assert key_listings == 8
            assert len(watched_keys) > 0
    finally:
        _stop_proc(proc)


# -- 5. Live F1 empirical proof: 2-thread key-rotating renew + authority cert renewal + stall ----


@needs_nats_server
@pytest.mark.asyncio
async def test_live_f1_key_rotating_renew_two_threads_with_cert_renewal_and_stall(
    tmp_path: Path,
) -> None:
    """Empirical F1 proof on real NATS 2.15.3 with two independent OS threads/event loops:
    1. InstallationAuthority runs on thread 1; MessageHost + NatsTransportAdapter + UnexpectedCloseSignal
       run on thread 2.
    2. Authority renews its own self-certificate immediately before MessageHost calls
       renew(rotate_nats_key=True), and a 60ms delay is injected right after join() returns
       before adapter.rotate_credentials() executes (guaranteeing -ERR 'User Authentication Revoked'
       arrives on K1 before rotate_credentials() runs).
    3. Proves: zero unexpected closes, K1 is revoked on NATS, nc remains the exact same Client
       serving traffic on K2.
    4. Proves: an unplanned revocation of K2 (outside planned_credential_rotation) DOES close nc
       and fire UnexpectedCloseSignal."""

    layout = InstanceLayout.at(tmp_path / "instance")
    operator_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    w1_rt = "worker-f1-1"
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    hosts = {w1_rt: message_hosts.expected_host(layout, w1_profile)}
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _ = _start_operator_nats(
        tmp_path / "nats",
        operator_keys=operator_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    auth_ready = threading.Event()
    auth_stop_thread = threading.Event()
    auth_errors: list[BaseException] = []
    auth_state: dict[str, Any] = {}

    def _run_authority_thread() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def _main() -> None:
            async with AsyncExitStack() as stack:
                authority, _auth_adapter, _sys_adapter = await _start_authority_pair(
                    stack,
                    layout,
                    nats_url,
                    installation=installation,
                    op_keys=operator_keys,
                    signing_keys=signing_keys,
                    credential_lifetime_seconds=300,
                )
                auth_state["loop"] = loop
                auth_state["authority"] = authority
                auth_state["revoker"] = authority._revoker
                auth_ready.set()
                while not auth_stop_thread.is_set():
                    await asyncio.sleep(0.05)

        try:
            loop.run_until_complete(_main())
        except BaseException as exc:  # pragma: no cover - surfaced on main thread
            auth_errors.append(exc)
            auth_ready.set()
        finally:
            loop.close()

    auth_thread = threading.Thread(target=_run_authority_thread, daemon=True)
    auth_thread.start()
    try:
        assert auth_ready.wait(timeout=15.0), "Authority thread did not start in time"
        assert not auth_errors, f"Authority thread error: {auth_errors!r}"

        unexpected_closes: list[str] = []
        unplanned_closed_event = asyncio.Event()

        def _on_unexpected_close(*args: Any) -> None:
            unexpected_closes.append(str(args))
            unplanned_closed_event.set()

        w1_adapter = _build_host_adapter(nats_url, w1_rt)
        w1_adapter.set_unexpected_close_handler(_on_unexpected_close)
        w1_host = MessageHost(layout, w1_profile, None, adapter=w1_adapter)
        try:
            await w1_host.start()
            nc_before = w1_adapter.nats_connection
            k1_public = w1_host.identity.keys.nats_public_key
            k1_seed = w1_host.identity.keys.nats_signing_key()
            k1_jwt = load_host_nats_credential(layout, w1_rt).jwt

            # Renew the authority's own self-certificate on thread 1 immediately before host.renew()
            # so MessageHost must refresh trust before sending key-rotating renew!
            auth_loop: asyncio.AbstractEventLoop = auth_state["loop"]
            authority_obj: InstallationAuthority = auth_state["authority"]
            renew_fut = asyncio.run_coroutine_threadsafe(
                authority_obj._renew_own_certificate(datetime.now(timezone.utc) + timedelta(seconds=2)),
                auth_loop,
            )
            renew_fut.result(timeout=10.0)

            # Inject a 60ms stall in MessageHost right after join() returns and BEFORE
            # adapter.rotate_credentials() runs, guaranteeing -ERR 'User Authentication Revoked'
            # hits the live K1 socket before rotate_credentials() swaps the credential source!
            orig_notify = w1_host._notify_credential_change

            async def _stalled_notify(*args: Any, **kwargs: Any) -> None:
                await asyncio.sleep(0.06)
                await orig_notify(*args, **kwargs)

            w1_host._notify_credential_change = _stalled_notify  # type: ignore[method-assign]

            await w1_host.renew(rotate_nats_key=True)

            k2_public = w1_host.identity.keys.nats_public_key
            assert k2_public != k1_public
            assert w1_adapter.nats_connection is nc_before
            assert w1_adapter.connected is True
            assert unexpected_closes == [], f"Planned key rotation triggered unexpected close: {unexpected_closes}"

            # Verify live JetStream/KV roundtrip still works on the exact same nc over K2!
            assert w1_host.records is not None
            await w1_host.records.keys("host", f"{w1_host.identity.certificate.installation}.")

            # Verify K1 is genuinely revoked on real NATS 2.15.3.
            k1_source = NatsJwtCredentialSource(k1_jwt, k1_seed)
            with pytest.raises(Exception):
                await nats.connect(
                    nats_url,
                    user_jwt_cb=k1_source.user_jwt_cb,
                    signature_cb=k1_source.signature_cb,
                    allow_reconnect=False,
                    connect_timeout=3,
                )

            # Now test an UNPLANNED revocation of K2 (outside planned_credential_rotation):
            # the real NATS server closes the connection and UnexpectedCloseSignal MUST fire!
            revoker_obj: OperatorModeRevoker = auth_state["revoker"]
            unplanned_fut = asyncio.run_coroutine_threadsafe(
                revoker_obj.revoke(k2_public, revoke_until=int(time.time()) + 300),
                auth_loop,
            )
            outcome = unplanned_fut.result(timeout=10.0)
            assert outcome.revoked is True
            await asyncio.wait_for(unplanned_closed_event.wait(), timeout=10.0)
            assert len(unexpected_closes) >= 1
        finally:
            await w1_adapter.close()
    finally:
        auth_stop_thread.set()
        auth_thread.join(timeout=10.0)
        _stop_proc(proc)


# -- 6. Live F10 (F5-04): AgentProcessHost + NatsTransportAdapter automatic handover rotation ----


@needs_nats_server
@pytest.mark.asyncio
async def test_live_f10_agent_process_host_rebalance_automatic_key_rotation(tmp_path: Path) -> None:
    """Empirical F10 (F5-04) proof on real NATS 2.15.3:
    Two real AgentProcessHost instances run with NatsTransportAdapter in operator mode.
    When worker-2 joins and PartitionService rebalances, worker-1's AgentProcessHost
    automatically executes handover step 2 (draining + host.renew(partitions=kept) -> K1->K2
    -> adapter.rotate_credentials()) WITHOUT any manual host.renew() call."""

    layout = InstanceLayout.at(tmp_path / "instance")
    operator_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    w1_rt, w2_rt = "worker-aph-1", "worker-aph-2"
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    w2_profile = startup_agent_host_profile(TEAM, w2_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    hosts = {
        w1_rt: message_hosts.expected_host(layout, w1_profile),
        w2_rt: message_hosts.expected_host(layout, w2_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _ = _start_operator_nats(
        tmp_path / "nats",
        operator_keys=operator_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=operator_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=300,
            )

            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(ts_host, TEAM, stop_ts, credential_lifetime_seconds=300, credentials_enforced=True)
            )

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host.live is not None, timeout=15.0)

            # Start real AgentProcessHost 1 with operator-mode NatsTransportAdapter.
            unexpected_closes: list[str] = []
            w1_adapter = _build_host_adapter(nats_url, w1_rt)
            w1_adapter.set_unexpected_close_handler(lambda *args: unexpected_closes.append(str(args)))
            aph1 = AgentProcessHost(
                layout,
                w1_profile,
                TEAM,
                adapter=w1_adapter,
                handover_seconds=0.3,
                partition_retry_seconds=0.2,
                drain_poll_seconds=0.1,
            )
            aph1.ensure_started(None, adapter=w1_adapter)

            async def _close_aph(aph: AgentProcessHost, ad: NatsTransportAdapter) -> None:
                await aph.stop()
                await ad.close()

            stack.push_async_callback(_close_aph, aph1, w1_adapter)
            await _wait_until(
                lambda: bool(
                    aph1.host
                    and aph1.host.live is not None
                    and aph1.partitions
                    and len(aph1.partitions.owned_by_host) == PARTITIONS
                ),
                timeout=15.0,
            )
            assert aph1.host is not None and aph1.host.identity is not None
            nc_before = w1_adapter.nats_connection
            k1_public = aph1.host.identity.keys.nats_public_key
            k1_seed = aph1.host.identity.keys.nats_signing_key()
            k1_jwt = load_host_nats_credential(layout, w1_rt).jwt

            # Start real AgentProcessHost 2: PartitionService rebalances, and aph1 automatically
            # drains & runs handover step 2 (rotating K1 -> K2 and calling adapter.rotate_credentials)!
            w2_adapter = _build_host_adapter(nats_url, w2_rt)
            aph2 = AgentProcessHost(
                layout,
                w2_profile,
                TEAM,
                adapter=w2_adapter,
                handover_seconds=0.3,
                partition_retry_seconds=0.2,
                drain_poll_seconds=0.1,
            )
            aph2.ensure_started(None, adapter=w2_adapter)
            stack.push_async_callback(_close_aph, aph2, w2_adapter)

            await _wait_until(
                lambda: bool(aph2.partitions and len(aph2.partitions.owned_by_host) > 0),
                timeout=20.0,
            )
            assert aph1.host is not None and aph1.host.identity is not None
            k2_public = aph1.host.identity.keys.nats_public_key
            assert k2_public != k1_public, "AgentProcessHost handover did not automatically rotate NATS key"
            assert w1_adapter.nats_connection is nc_before
            assert w1_adapter.connected is True
            assert unexpected_closes == []
            assert aph1.partitions is not None and aph2.partitions is not None
            w1_owned = aph1.partitions.owned_by_host
            w2_owned = aph2.partitions.owned_by_host
            assert w1_owned and w2_owned
            assert w1_owned.isdisjoint(w2_owned)

            # Confirm K1 is rejected by real NATS 2.15.3.
            k1_source = NatsJwtCredentialSource(k1_jwt, k1_seed)
            with pytest.raises(Exception):
                await nats.connect(
                    nats_url,
                    user_jwt_cb=k1_source.user_jwt_cb,
                    signature_cb=k1_source.signature_cb,
                    allow_reconnect=False,
                    connect_timeout=3,
                )
    finally:
        _stop_proc(proc)


@needs_nats_server
@pytest.mark.asyncio
async def test_live_f1_unowned_partition_claim_renews_scoped_jwt_before_serve_and_write_record(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Live F1 proof on real operator-mode NATS 2.15.3:
    When an agent whose ID hashes to a currently unowned partition attaches during startup settle,
    sessions.open claims that partition and _hold_session renews + rotates the host's scoped NATS JWT
    BEFORE subscribing to ctl.agent.<id>.<p> and writing $KV.UA1_AGENTS, producing zero NATS permissions
    violations and zero 5s _write_record stalls."""

    import logging
    from types import SimpleNamespace

    from custom_agents.agent_host import definition_sha256
    from custom_transport.protocol1.host_partitions import draw_agent_id

    layout = InstanceLayout.at(tmp_path / "instance-f1")
    operator_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    w1_rt = "worker-f1-claim"
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    hosts = {
        w1_rt: message_hosts.expected_host(layout, w1_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _ = _start_operator_nats(
        tmp_path / "nats-f1",
        operator_keys=operator_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=operator_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=300,
            )

            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(
                    ts_host,
                    TEAM,
                    stop_ts,
                    credential_lifetime_seconds=300,
                    credentials_enforced=True,
                    initial_spread_settle_seconds=4.0,
                    initial_spread_max_wait_seconds=15.0,
                )
            )

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host.live is not None, timeout=15.0)

            w1_adapter = _build_host_adapter(nats_url, w1_rt)
            aph1 = AgentProcessHost(
                layout,
                w1_profile,
                TEAM,
                adapter=w1_adapter,
                partition_retry_seconds=0.2,
            )
            aph1.ensure_started(None, adapter=w1_adapter)

            async def _close_aph(aph: AgentProcessHost, ad: NatsTransportAdapter) -> None:
                await aph.stop()
                await ad.close()

            stack.push_async_callback(_close_aph, aph1, w1_adapter)
            starter = await aph1.wait_for_usable_partition(timeout=15.0)
            assert len(starter) == 1
            starter_part = next(iter(starter))
            claim_part = next(p for p in range(PARTITIONS) if p != starter_part)
            claim_id = draw_agent_id(TEAM, [claim_part], PARTITIONS, prefix="claimf1")

            stand_in = SimpleNamespace(
                id=claim_id,
                name="Researcher-f1",
                named_agent_type="Researcher",
                team_id=TEAM,
                protocol1=AgentProtocol1Collaborators(),
                known_agents=SimpleNamespace(agent_map={}),
                runtime_housekeeping=AgentRuntimeHousekeepingState(),
                should_exit=asyncio.Event(),
                task_manager=None,
                logger=logging.getLogger("test.f1.stand_in"),
                turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()),
            )
            caplog.clear()
            t0 = asyncio.get_running_loop().time()
            with caplog.at_level(logging.ERROR):
                aph1.attach(
                    stand_in,
                    agent_type="Researcher",
                    definition=definition_sha256("ab" * 32),
                    adapter=w1_adapter,
                    state=("idle", True),
                )
                await _wait_until(
                    lambda: (
                        claim_id in aph1.agents
                        and aph1.agents[claim_id].session is not None
                        and aph1.agents[claim_id].subscription is not None
                        and aph1.agents[claim_id].written is not None
                    ),
                    timeout=10.0,
                )
            elapsed = asyncio.get_running_loop().time() - t0
            assert elapsed < 4.5, f"Expected fast serve+write without 5s stall, took {elapsed:.2f}s"
            assert aph1.host is not None
            assert claim_part in aph1.host.credential_partitions
            assert claim_part in aph1.usable_partitions()
            assert "Permissions Violation" not in caplog.text
            assert not any(r.levelno >= logging.ERROR for r in caplog.records), caplog.text
    finally:
        _stop_proc(proc)


@needs_nats_server
@pytest.mark.asyncio
async def test_live_f2_late_joiner_after_spread_gets_usable_partition_within_wait_despite_rebalance_grace(
    tmp_path: Path,
) -> None:
    """Live F2 proof on real operator-mode NATS 2.15.3:
    A worker joining 0.1s after the startup spread completes (when all partitions are freshly assigned
    and empty_rebalance_grace_seconds=10.0 is active) still receives a usable partition promptly,
    well within PARTITION_WAIT_SECONDS."""

    layout = InstanceLayout.at(tmp_path / "instance-f2")
    operator_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    w1_rt, w2_rt = "worker-f2-1", "worker-f2-2"
    w1_profile = startup_agent_host_profile(TEAM, w1_rt, "Researcher")
    w2_profile = startup_agent_host_profile(TEAM, w2_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    hosts = {
        w1_rt: message_hosts.expected_host(layout, w1_profile),
        w2_rt: message_hosts.expected_host(layout, w2_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _ = _start_operator_nats(
        tmp_path / "nats-f2",
        operator_keys=operator_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=operator_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=300,
            )

            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(
                    ts_host,
                    TEAM,
                    stop_ts,
                    credential_lifetime_seconds=300,
                    credentials_enforced=True,
                    initial_spread_settle_seconds=0.4,
                    initial_spread_max_wait_seconds=2.0,
                    empty_rebalance_grace_seconds=10.0,
                )
            )

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host.live is not None, timeout=15.0)

            async def _close_aph(aph: AgentProcessHost, ad: NatsTransportAdapter) -> None:
                await aph.stop()
                await ad.close()

            # Host 1 joins, settles (~0.4s), and owns ALL PARTITIONS freshly assigned (<0.2s ago).
            w1_adapter = _build_host_adapter(nats_url, w1_rt)
            aph1 = AgentProcessHost(
                layout,
                w1_profile,
                TEAM,
                adapter=w1_adapter,
                handover_seconds=0.5,
                partition_retry_seconds=0.2,
                drain_poll_seconds=0.1,
            )
            aph1.ensure_started(None, adapter=w1_adapter)
            stack.push_async_callback(_close_aph, aph1, w1_adapter)
            await _wait_until(
                lambda: len(aph1.usable_partitions()) == PARTITIONS,
                timeout=15.0,
            )

            # Host 2 joins 0.1s after spread completes, while all partitions on Host 1 are < 10s old!
            await asyncio.sleep(0.1)
            w2_adapter = _build_host_adapter(nats_url, w2_rt)
            aph2 = AgentProcessHost(
                layout,
                w2_profile,
                TEAM,
                adapter=w2_adapter,
                handover_seconds=0.5,
                partition_retry_seconds=0.2,
                drain_poll_seconds=0.1,
            )
            t0 = asyncio.get_running_loop().time()
            aph2.ensure_started(None, adapter=w2_adapter)
            stack.push_async_callback(_close_aph, aph2, w2_adapter)

            usable_2 = await aph2.wait_for_usable_partition(timeout=6.0)
            elapsed = asyncio.get_running_loop().time() - t0
            assert len(usable_2) >= 1, "Zero-partition late joiner was starved by empty_rebalance_grace_seconds"
            assert elapsed < 6.0, f"Late joiner took {elapsed:.2f}s (expected well within PARTITION_WAIT_SECONDS)"
            assert usable_2.isdisjoint(aph1.usable_partitions())
    finally:
        _stop_proc(proc)


@needs_nats_server
@pytest.mark.asyncio
async def test_live_gone_lead_partition_drain_gating_and_handover_stop_zero_permissions_violations(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Live operator-mode NATS 2.15.3 proof (A1/A2):
    - An active gone-lead consumer drain on partition 7 is stopped and unsubscribed BEFORE
      AgentProcessHost._execute_handover step-3 NATS key rotation when worker-2 joins and rebalances,
      producing zero NATS permissions violations and zero nats_pull_consumer_info_failed warnings.
    - A gone-lead ID on an unowned partition is skipped without touching JetStream, logged once at
      WARNING (event=agent_gone_lead_drain_skipped_unowned_partition), excluded from
      active_gone_agent_drains(), and produces zero NATS permissions violations.
    """

    import logging
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from custom_agents.agent_host import definition_sha256, lead_host_profile
    from custom_agents.protocol1_work import AgentProtocol1WorkBridge
    from custom_transport.protocol1.host_partitions import draw_agent_id
    from protocol1_durable.durable_outbox import Protocol1DurableOutbox
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger

    layout = InstanceLayout.at(tmp_path / "instance-gone-drain")
    operator_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    lead_rt, w2_rt = "lead", "worker-gd-2"
    lead_profile = lead_host_profile(TEAM, ("TeamArchitect", "Researcher"), 8)
    w2_profile = startup_agent_host_profile(TEAM, w2_rt, "Researcher")
    ts_profile = team_services_profile(TEAM)
    hosts = {
        lead_rt: message_hosts.expected_host(layout, lead_profile),
        w2_rt: message_hosts.expected_host(layout, w2_profile),
        TEAM_SERVICES_RUNTIME: message_hosts.expected_host(layout, ts_profile),
    }
    installation = message_hosts.prepare_message_host_trust(
        layout, hosts, partitions=PARTITIONS, credential_lifetime_seconds=300
    )

    proc, nats_url, _ = _start_operator_nats(
        tmp_path / "nats-gone-drain",
        operator_keys=operator_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    try:
        async with AsyncExitStack() as stack:
            authority, _auth_ad, _sys_ad = await _start_authority_pair(
                stack,
                layout,
                nats_url,
                installation=installation,
                op_keys=operator_keys,
                signing_keys=signing_keys,
                credential_lifetime_seconds=300,
            )

            ts_adapter = _build_host_adapter(nats_url, TEAM_SERVICES_RUNTIME, jetstream=False)
            ts_host = MessageHost(layout, ts_profile, None, adapter=ts_adapter)
            stop_ts = asyncio.Event()
            ts_task = asyncio.create_task(
                serve_team(
                    ts_host,
                    TEAM,
                    stop_ts,
                    credential_lifetime_seconds=300,
                    credentials_enforced=True,
                )
            )

            async def _stop_ts() -> None:
                stop_ts.set()
                await asyncio.gather(ts_task, return_exceptions=True)
                await ts_adapter.close()

            stack.push_async_callback(_stop_ts)
            await _wait_until(lambda: ts_host.live is not None, timeout=15.0)

            async def _close_aph(aph: AgentProcessHost, ad: NatsTransportAdapter) -> None:
                await aph.stop()
                await ad.close()

            lead_adapter = _build_host_adapter(nats_url, lead_rt)
            aph_lead = AgentProcessHost(
                layout,
                lead_profile,
                TEAM,
                adapter=lead_adapter,
                handover_seconds=1.5,
                partition_retry_seconds=0.2,
                drain_poll_seconds=0.1,
            )
            aph_lead.ensure_started(None, adapter=lead_adapter)
            stack.push_async_callback(_close_aph, aph_lead, lead_adapter)
            await _wait_until(
                lambda: len(aph_lead.usable_partitions()) == PARTITIONS,
                timeout=15.0,
            )
            assert aph_lead.host is not None and aph_lead.host.identity is not None
            k1_public = aph_lead.host.identity.keys.nats_public_key

            # Place live TeamLead on partition 0 (stays on lead host) and a gone prior lead on
            # partition 7 (highest partition, first to be handed over when worker-2 joins).
            lead_cur = draw_agent_id(TEAM, [0], PARTITIONS, prefix="leadcur")
            old_handover = draw_agent_id(TEAM, [7], PARTITIONS, prefix="oldho")
            old_unowned = draw_agent_id(TEAM, [7], PARTITIONS, prefix="oldun", exclude_ids={old_handover})

            # Provision real authority-owned durable consumers on real NATS 2.15.3.
            assert authority._topology is not None
            await authority._topology.ensure_agent_consumers(TEAM, lead_cur)
            await authority._topology.ensure_agent_consumers(TEAM, old_handover)
            await authority._topology.ensure_agent_consumers(TEAM, old_unowned)

            settings = StorageSettings(
                backend="sqlite",
                sqlite=SqliteStorageSettings(path=str(tmp_path / "live_gone.db")),
            )
            outbox_repo = Protocol1DurableOutboxRepository(settings)
            replay_ledger = Protocol1ReplayLedger(settings, receiver_scope=f"lead:{TEAM}")
            outbox = Protocol1DurableOutbox(
                outbox_repo,
                lambda: aph_lead.host.nc.jetstream() if aph_lead.host and aph_lead.host.nc else None,
                owner_scope=f"host:{TEAM}:{lead_rt}",
                identity_provider=lambda: aph_lead.host.identity,  # type: ignore[union-attr]
            )
            bridge = AgentProtocol1WorkBridge(
                team_id=TEAM,
                agent_id=lead_cur,
                outbox=outbox,
                replay_ledger=replay_ledger,
                identity_provider=lambda: aph_lead.host.identity,  # type: ignore[union-attr]
                on_task_request=AsyncMock(),
                gone_agent_ids=(old_handover,),
                drain_poll_interval=0.05,
                drain_quiescence_seconds=30.0,
                owns_outbox_drainer=False,
                logger=logging.getLogger("test.live.gone_drain"),
            )

            lead_agent = SimpleNamespace(
                id=lead_cur,
                name="TeamLead-live",
                named_agent_type="TeamArchitect",
                team_id=TEAM,
                is_team_lead=True,
                known_agents=SimpleNamespace(agent_map={}),
                protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
                logger=logging.getLogger("test.live.gone_drain.agent"),
                turn_execution=AgentTurnExecutionState(runtime_loop=asyncio.get_running_loop()),
            )

            caplog.clear()
            with caplog.at_level(logging.WARNING):
                aph_lead.attach(
                    lead_agent,
                    agent_type="TeamArchitect",
                    definition=definition_sha256("cd" * 32),
                    adapter=lead_adapter,
                    state=("idle", True),
                    work_bridge=bridge,
                )
                await _wait_until(
                    lambda: (
                        old_handover in bridge._gone_drain_handles
                        and bridge._gone_drain_handles[old_handover].in_drain
                    ),
                    timeout=15.0,
                )
                # Let real consumer_info + pull polling run while lead owns partition 7.
                await asyncio.sleep(0.2)

                # Start worker-2 -> PartitionService rebalances partition 7 (highest) from lead to worker-2.
                # Handover step 2 stops & unsubscribes old_handover BEFORE step-3 NATS key rotation!
                w2_adapter = _build_host_adapter(nats_url, w2_rt)
                aph_w2 = AgentProcessHost(
                    layout,
                    w2_profile,
                    TEAM,
                    adapter=w2_adapter,
                    handover_seconds=1.5,
                    partition_retry_seconds=0.2,
                    drain_poll_seconds=0.1,
                )
                aph_w2.ensure_started(None, adapter=w2_adapter)
                stack.push_async_callback(_close_aph, aph_w2, w2_adapter)

                await _wait_until(
                    lambda: (
                        aph_w2.partitions is not None
                        and 7 in aph_w2.partitions.owned_by_host
                        and 7 not in aph_lead.host.credential_partitions
                    ),
                    timeout=20.0,
                )
                assert aph_lead.host.identity.keys.nats_public_key != k1_public
                assert old_handover in bridge._deferred_unowned_gone_drains
                assert old_handover not in bridge.active_gone_agent_drains()
                assert lead_cur in aph_lead.agents and aph_lead.agents[lead_cur].session is not None

                # Request a gone-lead drain for old_unowned on partition 7 (now owned by worker-2):
                # must skip without touching JetStream, log once at WARNING, and allow pruning.
                bridge.request_gone_agent_drains((old_unowned,))
                await _wait_until(
                    lambda: old_unowned in bridge._deferred_unowned_gone_drains,
                    timeout=5.0,
                )
                await asyncio.sleep(0.2)
                assert old_unowned not in bridge.active_gone_agent_drains()

            skip_logs = [
                r
                for r in caplog.records
                if "event=agent_gone_lead_drain_skipped_unowned_partition" in r.getMessage()
                and f"old_agent_id={old_unowned}" in r.getMessage()
            ]
            assert len(skip_logs) == 1, caplog.text
            assert skip_logs[0].levelno == logging.WARNING
            assert "permissions violation" not in caplog.text.lower(), caplog.text
            assert "nats_pull_consumer_info_failed" not in caplog.text, caplog.text
            assert "agent_gone_lead_drain_failed" not in caplog.text, caplog.text
    finally:
        _stop_proc(proc)

