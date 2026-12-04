"""The installation authority as a process the launcher supervises (``assistant_cli run-installation-authority``).

It connects to NATS as host ``authority`` with its own short-lived operator-mode user JWT and
reply inbox, sets up the topology (every team's streams with the instance's ``transport.queues``
limits, and the buckets) and its records (``service.InstallationAuthority.start``), answers joins
and renewals with per-host scoped NATS user JWTs, keeps its records current
(``InstallationAuthority.keep_current``), rotates its own main and ``$SYS`` NATS JWTs plus local
``TrustReader`` credentials well before expiry (C05), and keeps each placed agent's consumers in
step with the placements (``InstallationAuthority.follow_placements``) until it is stopped.

On the bundled NATS server (``trust/authority/nats-bundled-operator.json`` present), it also
maintains a ``$SYS`` account connection for ``OperatorModeRevoker`` so host key revocations take
effect immediately via ``$SYS.REQ.CLAIMS.UPDATE`` and ``ACCOUNTZ`` confirmation. On an external
operator-mode server (only ``trust/authority/nats-account-signing.json`` present), it runs with
``LifetimeWaitRevoker`` (decision 100).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import time
from typing import Any, Optional

from assistant_gateway.config import GatewayInstanceConfig
from custom_messages.wire.partitions import account_mappings
from custom_messages.wire.queues import QueueLimits
from custom_transport.nats_adapter import (
    NatsJwtCredentialSource,
    NatsTransportAdapter,
    NatsTransportConfig,
)
from custom_transport.protocol1.bootstrap import BootstrapError, read_bundle
from custom_transport.protocol1.host_keys import KeyFileError, load_authority_keys, load_host_keys
from custom_transport.protocol1.joining import certificate_agent_types
from custom_transport.protocol1.nats_operator import (
    BundledNatsOperatorKeys,
    NatsAccountSigningKeys,
    load_bundled_nats_operator_keys,
    load_nats_account_signing_keys,
    refresh_due_trust_reader_credentials,
    sign_authority_user_jwt,
    sign_system_user_jwt,
    write_authority_nats_credential,
)
from custom_transport.unexpected_close import (
    DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS,
    UnexpectedCloseSignal,
)
from default_values import TRANSPORT_DEFAULTS
from installation_authority.refusals import AuthorityStartRefused
from installation_authority.revocation import (
    AccountBaseClaims,
    LifetimeWaitRevoker,
    NatsRevoker,
    OperatorModeRevoker,
)
from installation_authority.service import (
    AUTHORITY_RUNTIME,
    UPKEEP_INTERVAL,
    InstallationAuthority,
)

_LOGGER = logging.getLogger("installation_authority")


def transport_config(
    config: GatewayInstanceConfig,
    *,
    credential_source: Optional[NatsJwtCredentialSource] = None,
) -> NatsTransportConfig:
    """The authority's NATS connection: the instance's servers, JWT credential source, and reply inbox."""

    transport = config.transport
    servers = list(transport.nats_servers or ([transport.nats_url] if transport.nats_url else []))
    return NatsTransportConfig(
        servers=servers,
        name=f"{config.instance_name}-installation-authority",
        subject_prefix=transport.subject_prefix,
        # It uses protocol 1's streams and buckets only, not the team's old work streams.
        jetstream_enabled=False,
        credentials_file=transport.credentials_file,
        credential_source=credential_source,
        reply_inbox_runtime=AUTHORITY_RUNTIME,
    )


def system_transport_config(
    config: GatewayInstanceConfig,
    *,
    credential_source: NatsJwtCredentialSource,
) -> NatsTransportConfig:
    """The authority's bundled-server ``$SYS`` NATS connection for instant revocation."""

    transport = config.transport
    servers = list(transport.nats_servers or ([transport.nats_url] if transport.nats_url else []))
    return NatsTransportConfig(
        servers=servers,
        name=f"{config.instance_name}-installation-authority-sys",
        subject_prefix=transport.subject_prefix,
        jetstream_enabled=False,
        credential_source=credential_source,
    )


def credential_rotation_tick_seconds(credential_lifetime_seconds: int) -> float:
    """Cadence for authority self-JWT, ``$SYS`` JWT, and local TrustReader credential rotation (C05).

    Always <= 1/6 of ``credential_lifetime_seconds`` (floored at 1.0s) and capped at
    ``UPKEEP_INTERVAL`` so credentials always refresh well before 2/3 expiry even at the 60s
    minimum and in short-lifetime live tests.
    """

    return max(1.0, min(UPKEEP_INTERVAL.total_seconds(), float(credential_lifetime_seconds) / 6.0))


def catalog_agent_types(config: GatewayInstanceConfig) -> frozenset[str]:
    """The instance's agent types a certificate can name, read again at each join (``expected_hosts``)."""

    from custom_agents.agent_catalog import instance_agent_catalog

    catalog = instance_agent_catalog(str(config.instance_root_path), config.agent.agent_definition_paths)
    return certificate_agent_types(catalog.agent_types, _LOGGER)


def queue_limits(config: GatewayInstanceConfig) -> QueueLimits:
    """What sizes every team's streams: ``transport.queues`` and the operator's replica count."""

    queues = config.transport.queues
    return QueueLimits(
        max_bytes=queues.max_bytes.model_dump(),
        max_messages_per_subject=queues.max_messages_per_subject,
        replicas=config.transport.replicas,
    )


async def _credential_upkeep_loop(
    *,
    stop: asyncio.Event,
    layout: Any,
    account_signing_keys: NatsAccountSigningKeys,
    operator_keys: Optional[BundledNatsOperatorKeys],
    host_keys: Any,
    installation: str,
    teams: tuple[str, ...],
    credential_lifetime_seconds: int,
    main_adapter: NatsTransportAdapter,
    sys_adapter: Optional[NatsTransportAdapter],
    main_issued_at: list[float],
    sys_issued_at: list[float],
) -> None:
    """Proactively rotate authority, ``$SYS``, and local TrustReader NATS JWTs before 2/3 expiry (C05)."""

    tick = credential_rotation_tick_seconds(credential_lifetime_seconds)
    rotate_after = float(credential_lifetime_seconds) * (2.0 / 3.0)
    while not stop.is_set():
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=tick)
        if stop.is_set():
            break
        now_mono = time.monotonic()
        if now_mono - main_issued_at[0] >= rotate_after:
            try:
                stored = write_authority_nats_credential(
                    layout,
                    account_signing_keys,
                    user_public_key=host_keys.nats_public_key,
                    installation=installation,
                    teams=teams,
                    lifetime_seconds=credential_lifetime_seconds,
                )
                await main_adapter.rotate_credentials(stored.jwt, host_keys.nats_signing_key())
                main_issued_at[0] = time.monotonic()
            except Exception:
                _LOGGER.warning(
                    "Authority self-JWT rotation failed; retrying on next tick. "
                    "event=installation_authority_self_jwt_rotate_failed",
                    exc_info=True,
                )
        if operator_keys is not None and sys_adapter is not None and now_mono - sys_issued_at[0] >= rotate_after:
            try:
                sys_jwt, _ = sign_system_user_jwt(operator_keys, lifetime_seconds=credential_lifetime_seconds)
                await sys_adapter.rotate_credentials(sys_jwt, operator_keys.system_user_key)
                sys_issued_at[0] = time.monotonic()
            except Exception:
                _LOGGER.warning(
                    "Authority $SYS JWT rotation failed; retrying on next tick. "
                    "event=installation_authority_sys_jwt_rotate_failed",
                    exc_info=True,
                )
        try:
            refreshed = refresh_due_trust_reader_credentials(
                layout,
                account_signing_keys,
                lifetime_seconds=credential_lifetime_seconds,
            )
            if refreshed:
                _LOGGER.debug(
                    "Refreshed local trust-reader NATS credentials. "
                    "event=installation_authority_trust_readers_refreshed readers=%s",
                    ",".join(refreshed),
                )
        except Exception:
            _LOGGER.warning(
                "Refreshing local trust-reader NATS credentials failed; retrying on next tick. "
                "event=installation_authority_trust_readers_refresh_failed",
                exc_info=True,
            )


async def run_installation_authority(config: GatewayInstanceConfig) -> None:
    layout = config.layout
    nats_settings = getattr(config.transport, "nats", None)
    credential_lifetime_seconds = (
        int(nats_settings.credential_lifetime_seconds)
        if nats_settings is not None
        else int(TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value)
    )
    try:
        account_signing_keys = load_nats_account_signing_keys(layout)
        operator_keys = load_bundled_nats_operator_keys(layout)
        authority_keys = load_authority_keys(layout)
        host_keys = load_host_keys(layout, AUTHORITY_RUNTIME)
        bundle = read_bundle(layout.trust_bootstrap_path)
    except (BootstrapError, KeyFileError, FileNotFoundError, ValueError) as exc:
        _LOGGER.error(
            "The installation authority cannot start without valid NATS operator-mode keys and bootstrap bundle. "
            "event=installation_authority_start_refused reason=%s %s",
            type(exc).__name__,
            exc,
        )
        raise SystemExit(1) from None

    teams = (config.manager.team_id,)
    main_issued_at = [time.monotonic()]
    sys_issued_at = [time.monotonic()]

    def _mint_main_jwt() -> tuple[str, Any]:
        token, _ = sign_authority_user_jwt(
            account_signing_keys,
            user_public_key=host_keys.nats_public_key,
            installation=bundle.installation,
            teams=teams,
            lifetime_seconds=credential_lifetime_seconds,
        )
        main_issued_at[0] = time.monotonic()
        return token, host_keys.nats_signing_key()

    write_authority_nats_credential(
        layout,
        account_signing_keys,
        user_public_key=host_keys.nats_public_key,
        installation=bundle.installation,
        teams=teams,
        lifetime_seconds=credential_lifetime_seconds,
    )
    main_source = NatsJwtCredentialSource(refresh_fn=_mint_main_jwt)

    stop = asyncio.Event()
    # A connection that closes for good stops the authority at once and exits with code 1; its upkeep
    # check (AuthorityDisconnected) would otherwise notice only at the next minute's tick.
    unexpected_close = UnexpectedCloseSignal(force_exit_after_seconds=DEFAULT_UNEXPECTED_CLOSE_EXIT_GRACE_SECONDS)
    adapter = NatsTransportAdapter(
        config=transport_config(config, credential_source=main_source),
        team_id=config.manager.team_id,
        logger=_LOGGER,
        on_unexpected_close=unexpected_close.make_handler(
            _LOGGER, event="installation_authority_nats_close", stop=stop.set
        ),
    )

    sys_adapter: Optional[NatsTransportAdapter] = None
    if operator_keys is not None:
        def _mint_sys_jwt() -> tuple[str, Any]:
            token, _ = sign_system_user_jwt(
                operator_keys,
                lifetime_seconds=credential_lifetime_seconds,
            )
            sys_issued_at[0] = time.monotonic()
            return token, operator_keys.system_user_key

        sys_source = NatsJwtCredentialSource(refresh_fn=_mint_sys_jwt)
        sys_adapter = NatsTransportAdapter(
            config=system_transport_config(config, credential_source=sys_source),
            team_id=config.manager.team_id,
            logger=_LOGGER,
            on_unexpected_close=unexpected_close.make_handler(
                _LOGGER, event="installation_authority_sys_nats_close", stop=stop.set
            ),
        )

    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, stop.set)

    await adapter.connect()
    try:
        revoker: NatsRevoker = LifetimeWaitRevoker()
        if operator_keys is not None and sys_adapter is not None:
            await sys_adapter.connect()
            revoker = OperatorModeRevoker(
                operator_keys.operator_signing_key,
                AccountBaseClaims(
                    account_public_key=account_signing_keys.account_public_key,
                    signing_keys=(account_signing_keys.signing_public_key,),
                    mappings=account_mappings(config.transport.queues.partitions),
                ),
                sys_adapter.nats_connection,
            )
        authority = InstallationAuthority(
            layout,
            authority_keys,
            host_keys,
            partitions=config.transport.queues.partitions,
            queues=queue_limits(config),
            logger=_LOGGER,
            catalog_agent_types=lambda: catalog_agent_types(config),
            credential_lifetime_seconds=credential_lifetime_seconds,
            nats_account_public_key=account_signing_keys.account_public_key,
            nats_account_signing_key=account_signing_keys.signing_key,
            revoker=revoker,
        )
        tasks: list[asyncio.Task[Any]] = []
        try:
            try:
                await authority.start(adapter.nats_connection, teams=[config.manager.team_id])
            except AuthorityStartRefused as refused:
                _LOGGER.error(
                    "The installation authority cannot start. event=installation_authority_start_refused "
                    "reason=%s %s",
                    type(refused).__name__,
                    refused,
                )
                raise SystemExit(1) from None
            upkeep = asyncio.create_task(authority.keep_current())
            placements = asyncio.create_task(authority.follow_placements(stop))
            advisories = asyncio.create_task(authority.watch_delivery_advisories(stop))
            cred_upkeep = asyncio.create_task(
                _credential_upkeep_loop(
                    stop=stop,
                    layout=layout,
                    account_signing_keys=account_signing_keys,
                    operator_keys=operator_keys,
                    host_keys=host_keys,
                    installation=bundle.installation,
                    teams=teams,
                    credential_lifetime_seconds=credential_lifetime_seconds,
                    main_adapter=adapter,
                    sys_adapter=sys_adapter,
                    main_issued_at=main_issued_at,
                    sys_issued_at=sys_issued_at,
                )
            )
            stopping = asyncio.create_task(stop.wait())
            tasks = [upkeep, placements, advisories, cred_upkeep, stopping]
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            if upkeep.done():
                _LOGGER.error(
                    "The installation authority stopped keeping its records current and exits. "
                    "event=installation_authority_upkeep_stopped error=%s",
                    upkeep.exception(),
                )
                raise SystemExit(1)
            if placements.done() and not stop.is_set():
                # It opens failed watches again itself, so it ends early only on an error of its own.
                _LOGGER.error(
                    "The installation authority stopped following placements and exits. "
                    "event=installation_authority_placements_stopped error=%s",
                    placements.exception() if not placements.cancelled() else "cancelled",
                )
                raise SystemExit(1)
            if advisories.done() and not stop.is_set():
                _LOGGER.error(
                    "The installation authority stopped watching delivery advisories and exits. "
                    "event=installation_authority_advisories_stopped error=%s",
                    advisories.exception() if not advisories.cancelled() else "cancelled",
                )
                raise SystemExit(1)
            if cred_upkeep.done() and not stop.is_set():
                _LOGGER.error(
                    "The installation authority stopped rotating NATS credentials and exits. "
                    "event=installation_authority_cred_upkeep_stopped error=%s",
                    cred_upkeep.exception() if not cred_upkeep.cancelled() else "cancelled",
                )
                raise SystemExit(1)
            # The handler logged why (event=installation_authority_nats_close).
            unexpected_close.exit_if_triggered()
            _LOGGER.info("The installation authority is stopping. event=installation_authority_stopping")
        finally:
            for task in tasks:
                task.cancel()
            # The upkeep's own error was logged above; gathering keeps it from replacing the exit.
            await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        unexpected_close.cancel_deadline()
        if sys_adapter is not None:
            with contextlib.suppress(Exception):
                await sys_adapter.close()
        with contextlib.suppress(Exception):
            await adapter.close()
