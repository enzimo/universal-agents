"""What the launcher does for the message hosts before any service starts.

The message contract's hosts sign their messages with keys of their own, and an
installation authority vouches for them (``installation_authority``,
``custom_transport.protocol1``). Before it starts any host, the launcher:

1. keeps the installation's id, which the authority's key file holds, or picks a new
   random one when there is no key file: on the first start, and when the key was lost,
   since nothing the old key signed can be checked any more;
2. creates any missing key: the authority's, and each host's it starts;
3. writes the list of hosts the authority approves without asking anyone, with their
   public keys (``expected-hosts.json``), and the bootstrap bundle's authority keys and the
   installation's partition count (``transport.queues.partitions``), which every host's trust
   store takes from the bundle;
4. starts the installation authority once NATS and the team's message streams are ready,
   and waits until the bundle carries its certificate and a fresh revocations record, so
   every later host can join (a join that comes before the authority serves waits for it);
5. starts the team services and waits until they serve (``team_services.serving``), so the
   team lead, the startup agents and the gateway find them answering. After an unclean
   stop that takes until the dead instance's lease on the team's lock runs out (about 40
   seconds), and the launcher says every 10 seconds what it still waits for.

A process that is not ready in time, or whose wait ends any other way (Ctrl+C included),
is stopped and waited for, so nothing a failed start began is left running.
``MessageServices`` does steps 3 to 5 at launch and again on a restart of everything (the
configuration editor's restart): it writes the expected hosts and the partition count from
the saved configuration as it is then, so a raised limit takes effect, and the restarted
authority and team services read the saved settings again.

Keys are files only their owner can read; each process is given only its own folder
(``ua_kernel.instance_layout``). A process the launcher stops listing loses
automatic approval at its next join or renewal. The trust folder and the NATS data are
backed up together (user docs, "Message host trust").
"""

from __future__ import annotations

import logging
import secrets
import subprocess
import sys
import time
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Optional

from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS
from custom_transport.protocol1.bootstrap import BootstrapBundle, BootstrapError, read_bundle, write_bundle
from custom_transport.protocol1.delivery_refs import ensure_delivery_ref_key
from custom_transport.protocol1.prompt_cache_scope_key import ensure_prompt_cache_scope_key
from custom_transport.protocol1.host_keys import (
    AUTHORITY_KEY_FILENAME,
    KeyFileError,
    ensure_authority_keys,
    ensure_host_keys,
    load_authority_keys,
)
from custom_transport.protocol1.joining import HostProfile
from custom_transport.protocol1.nats_operator import (
    NatsAccountSigningKeys,
    account_signing_keys_path,
    ensure_trust_reader_nats_key,
    host_bootstrap_nats_path,
    load_host_bootstrap_nats_credential,
    load_nats_account_signing_keys,
    write_host_bootstrap_nats_credential,
    write_trust_reader_nats_credential,
)
from default_values import TRANSPORT_DEFAULTS
from installation_authority.expected_hosts import ExpectedHost, read_expected_hosts, write_expected_hosts
from installation_authority.service import AUTHORITY_RUNTIME
from ua_kernel.instance_layout import InstanceLayout
from runtime_settings.transport import TransportSettings
from team_services.lock import LEASE
from team_services.serving import forget_serving, serving_process

LOGGER = logging.getLogger(__name__)
# How long the authority may take to create one team's message streams when none exist yet,
# measured on nats-server 2.15.1 (a stream per partition at the default 96 partitions, four
# more, the buckets and two consumers; sync_interval always, store on a local disk): 1.8 s
# with one copy of each stream on one server; on three clustered servers sharing one disk,
# 3.7 s with one copy and 20.7 s with three (transport.replicas). Each allowance leaves room
# for a disk about 15 times slower; servers on separate machines add the network's part. A
# start that finds every stream reads them in 0.02 s.
STREAM_SETUP_SECONDS_PER_TEAM = 30.0
REPLICATED_STREAM_SETUP_SECONDS_PER_TEAM = 300.0
# How long the authority may take, besides the streams, to check the server's partition
# mapping and sign its records.
AUTHORITY_START_SECONDS = 60.0
# How often the launcher says what it still waits for.
WAIT_REPORT_SECONDS = 10.0
AUTHORITY_NAME = "installation authority"
TEAM_SERVICES_NAME = "team services"
_TEAM_SERVICES_WAIT = (f"they join and take the team's lock, which another instance's lease holds back, after an "
                       f"unclean stop for up to {LEASE.total_seconds() + CLOCK_SKEW_SECONDS:.0f} seconds (their log "
                       f"says event=team_services_standby while they wait)")


def _installation_id(layout: InstanceLayout) -> str:
    """The installation's id: kept by the authority's key, chosen at random when there is none.

    A bundle without its key is not reused: a new key under the old id could check none
    of the records the old key signed, so every host joins a new installation instead.
    """

    if (layout.trust_authority_dir / AUTHORITY_KEY_FILENAME).exists():
        return load_authority_keys(layout).installation
    installation = f"ua-{secrets.token_hex(6)}"
    try:
        previous: Optional[str] = read_bundle(layout.trust_bootstrap_path).installation
    except BootstrapError:
        previous = None
    if previous is not None:
        LOGGER.warning("The installation authority's key is missing; the instance starts a new installation and "
                       "every message host joins it again. event=installation_authority_key_missing previous=%s "
                       "installation=%s", previous, installation)
    return installation


SECURE_TOOL_BROKER_READER_ID = "secure-tool-broker"


def _has_fresh_bootstrap_credential(
    layout: InstanceLayout,
    runtime: str,
    entry: ExpectedHost,
    *,
    lifetime_seconds: int,
    now: datetime,
) -> bool:
    """Whether ``runtime`` already holds an unexpired, matching ``bootstrap-nats.json`` above 1/3 lifetime (SEC-06)."""

    if entry.bootstrap_nats_public_key is None:
        return False
    if not host_bootstrap_nats_path(layout, runtime).exists():
        return False
    try:
        boot = load_host_bootstrap_nats_credential(layout, runtime)
    except KeyFileError:
        return False
    if boot.nats_public_key != entry.bootstrap_nats_public_key:
        return False
    min_remaining = timedelta(seconds=max(5.0, float(lifetime_seconds) / 3.0))
    return boot.expires_at > now + min_remaining


def _mint_bootstrap_for_entry(
    layout: InstanceLayout,
    signing_keys: NatsAccountSigningKeys,
    runtime: str,
    entry: ExpectedHost,
    *,
    lifetime_seconds: int,
) -> ExpectedHost:
    boot = write_host_bootstrap_nats_credential(
        layout,
        signing_keys,
        runtime=runtime,
        lifetime_seconds=lifetime_seconds,
    )
    return replace(
        entry,
        bootstrap_nats_public_key=boot.nats_public_key,
        bootstrap_nats_expires_at=boot.expires_at,
    )


def _attach_bootstrap_credentials(
    layout: InstanceLayout,
    hosts: Mapping[str, ExpectedHost],
    *,
    lifetime_seconds: int,
    force_refresh: bool = False,
) -> dict[str, ExpectedHost]:
    """Mint ``bootstrap-nats.json`` for hosts lacking a fresh one (or all when ``force_refresh``) and bind into ``ExpectedHost``."""

    approved = dict(hosts)
    if not account_signing_keys_path(layout).exists():
        return approved
    signing_keys = load_nats_account_signing_keys(layout)
    now = datetime.now(timezone.utc)
    for runtime, host_entry in list(approved.items()):
        if not force_refresh and _has_fresh_bootstrap_credential(
            layout, runtime, host_entry, lifetime_seconds=lifetime_seconds, now=now
        ):
            continue
        approved[runtime] = _mint_bootstrap_for_entry(
            layout, signing_keys, runtime, host_entry, lifetime_seconds=lifetime_seconds
        )
    return approved


def refresh_host_bootstrap_credentials(
    layout: InstanceLayout,
    runtimes: Iterable[str],
    *,
    lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value,
    force: bool = False,
) -> bool:
    """Ensure fresh ``bootstrap-nats.json`` for ``runtimes`` and atomically update ``expected-hosts.json`` (C03/SEC-06).

    When ``force`` is ``False``, hosts that already hold a matching, unexpired ``bootstrap-nats.json``
    above 1/3 lifetime are left untouched so startup does not mint orphaned bootstrap keys.
    Returns ``True`` when ``expected-hosts.json`` was updated (no-op when operator signing keys or
    ``expected-hosts.json`` are absent).
    """

    if not account_signing_keys_path(layout).exists() or not layout.trust_expected_hosts_path.exists():
        return False
    signing_keys = load_nats_account_signing_keys(layout)
    expected = dict(read_expected_hosts(layout.trust_expected_hosts_path))
    now = datetime.now(timezone.utc)
    changed = False
    for runtime in runtimes:
        entry = expected.get(runtime)
        if entry is None:
            continue
        if not force and _has_fresh_bootstrap_credential(
            layout, runtime, entry, lifetime_seconds=lifetime_seconds, now=now
        ):
            continue
        expected[runtime] = _mint_bootstrap_for_entry(
            layout, signing_keys, runtime, entry, lifetime_seconds=lifetime_seconds
        )
        changed = True
    if changed:
        write_expected_hosts(layout.trust_expected_hosts_path, expected)
    return changed


def prepare_message_host_trust(
    layout: InstanceLayout,
    hosts: Mapping[str, ExpectedHost] | None = None,
    *,
    partitions: int,
    credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value,
    teams: Iterable[str] = (),
) -> str:
    """Keys, the expected hosts, and the bundle's authority keys and partition count; returns the installation id.

    ``partitions`` is the saved ``transport.queues.partitions``. The count is fixed when the
    installation is created; a changed setting is written as it is and logged, and the
    installation authority refuses to start when the team's streams were made with another.
    When NATS operator-mode account signing keys exist in ``trust/authority/``, this also prepares
    ``secure-tool-broker``'s read-only trust-reader credential and fresh ``bootstrap-nats.json``
    credentials bound into ``expected-hosts.json``.
    """

    del teams
    layout.trust_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    installation = _installation_id(layout)
    authority, created = ensure_authority_keys(layout, installation)
    if created:
        LOGGER.info("Created the installation authority's key. event=installation_authority_key_created installation=%s",
                    installation)
    ensure_host_keys(layout, AUTHORITY_RUNTIME)
    # The key of people's opaque delivery references, which the gateway and the team services share.
    if ensure_delivery_ref_key(layout):
        LOGGER.info("Created the delivery reference key. event=delivery_ref_key_created")
    # Dedicated HMAC key for opaque prompt-cache scope digests (separate from delivery_ref).
    if ensure_prompt_cache_scope_key(layout):
        LOGGER.info("Created the prompt cache scope key. event=prompt_cache_scope_key_created")
    approved = _attach_bootstrap_credentials(
        layout,
        dict(hosts or {}),
        lifetime_seconds=credential_lifetime_seconds,
        force_refresh=False,
    )
    if account_signing_keys_path(layout).exists():
        signing_keys = load_nats_account_signing_keys(layout)
        ensure_trust_reader_nats_key(layout, SECURE_TOOL_BROKER_READER_ID)
        write_trust_reader_nats_credential(
            layout,
            signing_keys,
            reader_id=SECURE_TOOL_BROKER_READER_ID,
            lifetime_seconds=credential_lifetime_seconds,
        )
    write_expected_hosts(layout.trust_expected_hosts_path, approved)
    keys = ((authority.key_id, authority.public_key_text),)
    try:
        existing: Optional[BootstrapBundle] = read_bundle(layout.trust_bootstrap_path)
    except BootstrapError as error:
        existing = None
        if layout.trust_bootstrap_path.exists():
            # A new bundle holds no records; the authority signs them again from its own folder.
            LOGGER.warning("The bootstrap bundle cannot be read and is written again. event=bootstrap_bundle_rewritten "
                           "reason=%s", error)
    # The records of another installation's bundle are not kept: its key signed none of them.
    kept = existing if existing is not None and existing.installation == installation else None
    if kept is not None and kept.partitions != partitions:
        # The bundle holds what the settings said at the last start attempt, which the
        # authority may have refused; the streams' own record is what decides.
        LOGGER.warning("The partition count in the saved settings differs from the one the last start wrote. The count "
                       "is fixed when the installation is created: the installation authority refuses to start when "
                       "the teams' message streams were made with another count. "
                       "event=partition_count_changed setting=transport.queues.partitions previous=%s count=%s",
                       kept.partitions, partitions)
    if kept is None or kept.authority_keys != keys or kept.partitions != partitions:
        write_bundle(layout.trust_bootstrap_path,
                     BootstrapBundle(installation, keys, kept.records if kept else (), partitions=partitions))
    return installation


def expected_host(
    layout: InstanceLayout,
    profile: HostProfile,
    *,
    agent_types_from_catalog: bool = False,
    edges: Optional[Mapping[str, tuple[str, ...]]] = None,
    bootstrap_nats_public_key: Optional[str] = None,
    bootstrap_nats_expires_at: Optional[datetime] = None,
) -> ExpectedHost:
    """The approval entry of a host the launcher starts, with its key made when missing.

    ``agent_types_from_catalog``: the host may also ask for every agent type in the instance's
    catalog as the authority reads it at the join (the team lead's process).
    ``edges``: per-team gateway routes/edges for a gateway host (decision 102).
    """

    keys, _ = ensure_host_keys(layout, profile.runtime)
    return ExpectedHost(
        profile.runtime,
        keys.key_id,
        keys.public_key_text,
        frozenset(profile.roles),
        frozenset(profile.teams),
        frozenset(profile.agent_types),
        profile.session_limit,
        agent_types_from_catalog=agent_types_from_catalog,
        edges=edges or {},
        bootstrap_nats_public_key=bootstrap_nats_public_key,
        bootstrap_nats_expires_at=bootstrap_nats_expires_at,
    )


def build_team_services_command(config_path: Path, *, repo_root: Path, python_executable: str | None = None) -> list[str]:
    return [python_executable or sys.executable, "-u", str(repo_root / "assistant_cli.py"),
            "run-team-services", "--config", str(config_path)]


def build_installation_authority_command(config_path: Path, *, repo_root: Path,
                                         python_executable: str | None = None) -> list[str]:
    return [python_executable or sys.executable, "-u", str(repo_root / "assistant_cli.py"),
            "run-installation-authority", "--config", str(config_path)]


def _revocations_sequence(layout: InstanceLayout) -> int:
    try:
        records = read_bundle(layout.trust_bootstrap_path).records
    except BootstrapError:
        return 0
    return max((int(record.get("sequence", 0)) for record in records if record.get("record") == "revocations"), default=0)


def _ready(layout: InstanceLayout, sequence_before: int) -> bool:
    try:
        records = read_bundle(layout.trust_bootstrap_path).records
    except BootstrapError:
        return False
    signed_now = any(record.get("record") == "revocations" and int(record.get("sequence", 0)) > sequence_before
                     for record in records)
    has_certificate = any(record.get("record") == "certificate" and record.get("body", {}).get("runtime") == AUTHORITY_RUNTIME
                          for record in records)
    return signed_now and has_certificate


def _never() -> bool:
    return False


def _stop(process: subprocess.Popen[bytes], name: str, *, timeout_seconds: float = 10.0) -> None:
    """Stop a process whose start failed: ask, wait, and kill it when it does not stop in time."""

    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        LOGGER.warning("The %s did not stop after %.0f seconds; killing it. event=message_service_killed process=%s",
                       name, timeout_seconds, name.replace(" ", "_"))
        process.kill()
        try:
            process.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            LOGGER.error(
                "The %s did not exit within 5 seconds of SIGKILL and may still be running. "
                "event=message_service_kill_failed process=%s pid=%s",
                name,
                name.replace(" ", "_"),
                process.pid,
            )


def _wait_until_ready(process: subprocess.Popen[bytes], ready: Callable[[], bool], *, name: str,
                      timeout_seconds: float, stop_requested: Callable[[], bool], waiting_for: str) -> bool:
    """Wait until ``ready``; ``False`` when the launcher stops first, leaving the process to its stop.

    Raises ``RuntimeError`` when the process exits or is not ready in time. The process is
    stopped (and waited for) whenever the wait ends with an error, Ctrl+C or a ``ready()``
    that cannot be read included, so a failed start never leaves it running unrecorded.
    """

    started = time.monotonic()
    report_at = started + WAIT_REPORT_SECONDS
    try:
        while not ready():
            if stop_requested():
                return False
            code = process.poll()
            if code is not None:
                raise RuntimeError(f"The {name} exited with code {code} before getting ready.")
            now = time.monotonic()
            if now >= started + timeout_seconds:
                raise RuntimeError(f"The {name} did not get ready within {timeout_seconds:.0f} seconds: {waiting_for}.")
            if now >= report_at:
                LOGGER.info("Still waiting for the %s: %s. event=message_service_waiting process=%s seconds=%.0f "
                            "timeout_seconds=%.0f", name, waiting_for, name.replace(" ", "_"), now - started,
                            timeout_seconds)
                report_at = now + WAIT_REPORT_SECONDS
            time.sleep(0.2)
    except BaseException:
        _stop(process, name)
        raise
    return True


def authority_ready_timeout(replicas: int) -> float:
    """How long the authority may take to get ready: the mapping check, the streams of the instance's one team
    (the launcher starts it for manager.team_id) with ``replicas`` copies each, and its records."""

    return AUTHORITY_START_SECONDS + (STREAM_SETUP_SECONDS_PER_TEAM if replicas <= 1
                                      else REPLICATED_STREAM_SETUP_SECONDS_PER_TEAM)


def team_services_ready_timeout(replicas: int) -> float:
    """How long the team services may take to serve: after an unclean stop, the dead instance's lease on the team's
    lock and the clock tolerance (team_services.lock), plus as long as the authority may take, for starting and
    joining."""

    return LEASE.total_seconds() + CLOCK_SKEW_SECONDS + authority_ready_timeout(replicas)


def start_installation_authority(layout: InstanceLayout, command: list[str], env: Mapping[str, str], *, cwd: Path,
                                 timeout_seconds: float,
                                 stop_requested: Callable[[], bool] = _never) -> subprocess.Popen[bytes]:
    """Start the authority and wait until it signed its records; raise ``RuntimeError`` if it does not.

    The authority is stopped when it is not ready in time and when the wait ends any other
    way (``_wait_until_ready``). When ``stop_requested`` says the launcher stops, this
    returns the authority still starting, for the launcher's own stop.
    """

    sequence_before = _revocations_sequence(layout)
    LOGGER.info("Starting the installation authority: %s", " ".join(command))
    process = subprocess.Popen(command, cwd=cwd, env=dict(env))
    if _wait_until_ready(process, lambda: _ready(layout, sequence_before), name=AUTHORITY_NAME,
                         timeout_seconds=timeout_seconds, stop_requested=stop_requested,
                         waiting_for="it checks the server's partition mapping, creates the team's message streams "
                                     "and signs its certificate and revocations"):
        LOGGER.info("The installation authority is ready. event=installation_authority_started")
    return process


def start_team_services(layout: InstanceLayout, command: list[str], env: Mapping[str, str], *, cwd: Path,
                        timeout_seconds: float,
                        stop_requested: Callable[[], bool] = _never) -> subprocess.Popen[bytes]:
    """Start the team services and wait until they serve; raise ``RuntimeError`` if they do not.

    They join, take the team's lock and serve on their own; the file they write then
    (``team_services.serving``) must name this process. When ``stop_requested`` says the
    launcher stops, this returns them still starting.
    """

    forget_serving(layout)
    LOGGER.info("Starting the team services: %s", " ".join(command))
    process = subprocess.Popen(command, cwd=cwd, env=dict(env))
    started = time.monotonic()
    if _wait_until_ready(process, lambda: serving_process(layout) == process.pid, name=TEAM_SERVICES_NAME,
                         timeout_seconds=timeout_seconds, stop_requested=stop_requested,
                         waiting_for=_TEAM_SERVICES_WAIT):
        LOGGER.info("The team services are serving. event=team_services_started seconds=%.1f",
                    time.monotonic() - started)
    return process


def _unchanged(env: Mapping[str, str], _process: str) -> dict[str, str]:
    return dict(env)


@dataclass
class MessageServices:
    """The installation authority and the team services, which every other message host needs.

    ``start`` writes the trust folder with ``hosts()``, the hosts the launcher starts as
    the saved configuration lists them now, and the saved partition count from
    ``transport()``, the saved transport settings, then starts the authority and the team
    services in that order, each once the one before is ready; how long it waits grows with
    ``transport.replicas``. A restart of everything stops the
    other processes, then ``stop`` stops the team services and the authority, and ``start``
    runs again with each environment's copies of saved settings recomputed
    (``environment``), before the other processes start again (plan 13B.2).
    """

    layout: InstanceLayout
    hosts: Callable[[], Mapping[str, ExpectedHost]]
    transport: Callable[[], TransportSettings]
    authority_command: list[str]
    authority_env: Mapping[str, str]
    team_services_command: list[str]
    team_services_env: Mapping[str, str]
    cwd: Path
    after_authority_ready: Optional[Callable[[], None]] = None
    authority: Optional[subprocess.Popen[bytes]] = None
    team_services: Optional[subprocess.Popen[bytes]] = None
    started_host_runtimes: tuple[str, ...] = ()
    started_credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value

    def start(self, environment: Callable[[Mapping[str, str], str], dict[str, str]] = _unchanged,
              stop_requested: Callable[[], bool] = _never) -> bool:
        """Start both, each ready before the next; ``False`` when the launcher stops first.

        Raises ``RuntimeError`` when one exits or is not ready in time, and ``OSError`` or
        ``ValueError`` when the trust folder or the saved configuration cannot be read.
        """

        transport = self.transport()
        hosts = self.hosts()
        lifetime_seconds = transport.nats.credential_lifetime_seconds
        self.started_host_runtimes = tuple(hosts.keys())
        self.started_credential_lifetime_seconds = lifetime_seconds
        prepare_message_host_trust(
            self.layout,
            hosts,
            partitions=transport.queues.partitions,
            credential_lifetime_seconds=lifetime_seconds,
        )
        self.authority = start_installation_authority(self.layout, self.authority_command,
                                                      environment(self.authority_env, AUTHORITY_NAME), cwd=self.cwd,
                                                      timeout_seconds=authority_ready_timeout(transport.replicas),
                                                      stop_requested=stop_requested)
        if stop_requested():
            return False
        if self.after_authority_ready is not None:
            self.after_authority_ready()
            if stop_requested():
                return False
            # One-shot upgrades (e.g. authority_tokens) may consume gateway/team-services bootstrap
            # credentials; re-mint fresh bootstrap credentials before starting supervised hosts.
            refresh_host_bootstrap_credentials(
                self.layout,
                tuple(hosts.keys()),
                lifetime_seconds=lifetime_seconds,
            )
        self.team_services = start_team_services(self.layout, self.team_services_command,
                                                 environment(self.team_services_env, TEAM_SERVICES_NAME),
                                                 cwd=self.cwd,
                                                 timeout_seconds=team_services_ready_timeout(transport.replicas),
                                                 stop_requested=stop_requested)
        return not stop_requested()

    def processes(self) -> tuple[tuple[str, subprocess.Popen[bytes]], ...]:
        return tuple((name, process) for name, process in ((AUTHORITY_NAME, self.authority),
                                                           (TEAM_SERVICES_NAME, self.team_services))
                     if process is not None)

    def stop(self, terminate: Callable[[subprocess.Popen[bytes], str], None]) -> None:
        """Stop the team services, then the authority; a clean stop releases the team's lock at once."""

        processes = self.processes()
        self.authority = self.team_services = None
        with ExitStack() as stops:  # every stop is tried; the last registered runs first
            for name, process in processes:
                stops.callback(terminate, process, name)
