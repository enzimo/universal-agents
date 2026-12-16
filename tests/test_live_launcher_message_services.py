"""The launcher's start and restart of the real installation authority and team services on a real NATS server.

docker.message_hosts.MessageServices with ``assistant_cli run-installation-authority`` and
``assistant_cli run-team-services`` as real processes: the launcher goes on only once the
team services serve, a clean stop releases the team's lock so a restart serves at once, and
after an unclean stop the launcher waits until the stopped instance's lease runs out.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
import time
from pathlib import Path

import nats
import pytest
from nats.js.errors import KeyNotFoundError

from runtime_settings.instance_config import GatewayInstanceConfig
from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt
from custom_transport.protocol1.nats_operator import (
    ensure_bundled_nats_operator_keys,
    load_nats_account_signing_keys,
)
from docker import message_hosts
from docker.launch_headless import terminate_process
from env_secrets import PROCESS_INSTALLATION_AUTHORITY, PROCESS_TEAM_SERVICES, environment_for
from ua_kernel.instance_layout import InstanceLayout
from team_services.lock import LEASE, LOCKS_BUCKET, lock_key
from team_services.profile import team_services_profile
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME
from team_services.serving import serving_process
from tests.test_nats_operator_auth_and_rotation import _start_operator_nats, _stop_proc, needs_nats_server

pytestmark = [pytest.mark.integration, pytest.mark.live, pytest.mark.nats, needs_nats_server]
TEAM = "team_one"
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def instance_config(tmp_path: Path) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="services-test",
        instance_root=str(tmp_path / "instance"),
        team_id=TEAM,
        timezone="UTC",
    )
    config.save()
    return config


@pytest.fixture
def broker(instance_config: GatewayInstanceConfig, tmp_path: Path):
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(instance_config.layout)
    proc, url, _port = _start_operator_nats(
        tmp_path / "nats",
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=instance_config.transport.queues.partitions,
    )
    try:
        yield url
    finally:
        _stop_proc(proc)


@pytest.fixture
def services(instance_config: GatewayInstanceConfig, broker: str):
    """What the launcher's main builds, for an instance whose NATS is ``broker``, listing the one host it starts."""

    config = instance_config
    env = {key: value for key, value in os.environ.items() if not key.startswith("NATS_")}
    env["NATS_URL"] = broker
    started = message_hosts.MessageServices(
        config.layout,
        lambda: {TEAM_SERVICES_RUNTIME: message_hosts.expected_host(config.layout, team_services_profile(TEAM))},
        lambda: GatewayInstanceConfig.load_for_process(config.config_path).transport,
        message_hosts.build_installation_authority_command(config.config_path, repo_root=REPO),
        environment_for(PROCESS_INSTALLATION_AUTHORITY, env),
        message_hosts.build_team_services_command(config.config_path, repo_root=REPO),
        environment_for(PROCESS_TEAM_SERVICES, env),
        cwd=REPO,
    )
    try:
        yield started
    finally:
        started.stop(terminate_process)


def lock_record(url: str, layout: InstanceLayout) -> dict | None:
    """The team services' lock as NATS holds it; ``None`` when no instance holds it."""

    async def read() -> dict | None:
        signing_keys = load_nats_account_signing_keys(layout)
        user_key = NatsSigningKey.generate("user")
        jwt = encode_user_jwt(
            signing_keys.signing_key,
            signing_keys.account_public_key,
            user_key.public_key,
            "lock-inspector",
            {"publish": [">"], "subscribe": [">"]},
            issued_at=int(time.time()),
            expires_at=int(time.time()) + 120,
        )
        connection = await nats.connect(url, **user_key.login_options(jwt), allow_reconnect=False)
        try:
            bucket = await connection.jetstream().key_value(LOCKS_BUCKET)
            try:
                entry = await bucket.get(lock_key(TEAM))
            except KeyNotFoundError:
                return None
            return json.loads(entry.value) if entry.value else None
        finally:
            await connection.close()

    return asyncio.run(read())


def assert_serving(services: message_hosts.MessageServices, url: str) -> dict:
    assert services.team_services is not None and services.team_services.poll() is None
    assert serving_process(services.layout) == services.team_services.pid
    held = lock_record(url, services.layout)
    assert held is not None and held["runtime"] == TEAM_SERVICES_RUNTIME
    return held


def test_a_clean_stop_releases_the_lock_so_a_restart_serves_at_once(services: message_hosts.MessageServices,
                                                                    broker: str) -> None:
    assert services.start() is True
    first = assert_serving(services, broker)

    services.stop(terminate_process)
    assert lock_record(broker, services.layout) is None, "a cleanly stopped instance releases the team's lock"

    started = time.monotonic()
    assert services.start() is True  # as a restart of everything does
    assert time.monotonic() - started < LEASE.total_seconds(), "the new instance did not wait out a lease"
    assert assert_serving(services, broker)["instance"] != first["instance"]


def test_after_an_unclean_stop_the_launcher_waits_until_the_stopped_instances_lease_runs_out(
    services: message_hosts.MessageServices, broker: str, caplog
) -> None:
    assert services.start() is True
    assert_serving(services, broker)
    assert services.team_services is not None
    services.team_services.send_signal(signal.SIGKILL)  # an unclean stop: the lock stays held until its lease ends
    services.team_services.wait(timeout=5)
    held = lock_record(broker, services.layout)
    assert held is not None
    lease_free_at = parse_timestamp(held["lease_ends_at"]).timestamp() + CLOCK_SKEW_SECONDS
    services.stop(terminate_process)

    with caplog.at_level(logging.INFO, logger="docker.message_hosts"):
        assert services.start() is True
    # The launcher went on only once the new instance served, which it can do only after the dead one's lease,
    # and said meanwhile what it waited for.
    assert time.time() >= lease_free_at
    assert "Still waiting for the team services" in caplog.text and "event=team_services_started" in caplog.text
    assert assert_serving(services, broker)["instance"] != held["instance"]
