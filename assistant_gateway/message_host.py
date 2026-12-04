"""The gateway as a protocol 1 host: it joins, keeps its upkeep, and sends people's commands.

The gateway asks the team services for a person's operations with a request that
carries a command token: bound to that one command, naming the person by their opaque
reference, signed with the gateway's own key (``custom_transport.protocol1``). The host
starts in the background when the gateway's NATS runtime connects, so the gateway's
other work never waits for the installation authority; a command waits until the host
has joined (``ready``).

Only the gateway service runs the host (``NatsGatewayManagerRuntime.for_gateway_service``:
``run-gateway``, or ``run-app``, which runs it with one interactive app in its place).
Command-line runs (``ask``, ``chat``, ``cron``, ``heartbeat``) open a gateway of their own,
but a second process joining as host ``gateway`` would load the gateway's key and, when
it ends, mark the running gateway's host record ``drained``; so they run none.

An instance whose launcher never prepared the message hosts' trust folder has no
bootstrap bundle: the gateway service then runs no host and logs
``gateway_host_not_prepared`` once. A gateway service started by hand on an instance the
launcher prepared joins like one the launcher started, as long as the launcher listed the
gateway as it runs (``trust/expected-hosts.json``).

Two answers to the join cannot change while the process runs, so the host stops asking
and a command says why at once: ``protocol_mismatch`` (README "Versions": while the label
is a pre-release, a gateway that runs another contract than the installation cannot
join until it runs the installation's release) and ``denied`` (the launcher listed
another key, team or connection for the gateway). A join that still waits for approval
(``pending``) or an authority that does not answer is tried again every 10 seconds; the
first failure is logged with its traceback, later ones in one line.

Stopping (``close``) cancels a host that is still joining, since a join can wait two
minutes for the authority and holds nothing yet; a host that has joined writes its first
record (``accepting``) only once it counts as joined, so stopping then lets it stop its
upkeep and write its last one (``drained``). A command still waiting for the join is
told at once that the host stopped. A failure on the way out is logged, never raised,
so the gateway still closes its NATS connection; a caller that is itself cancelled stays
cancelled.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from custom_messages.wire.authority_bindings import AUTHORITY_TOKEN_MAX_LIFETIME_SECONDS, AuthorityTokenRecord
from custom_messages.wire.frame import VerifiedFrame
from custom_messages.wire.kinds import CONTRACT_SHA256
from custom_transport.protocol1.authority_tokens import (
    command_binding_id,
    command_token,
    require_person_ref,
    root_task_token,
)
from custom_transport.protocol1.host_runtime import MessageHost
from custom_transport.protocol1.joining import HostProfile, JoinRefused
from installation_authority.expected_hosts import edge_conflict_for_host, read_expected_hosts
from release_version import release_version
from runtime_settings.instance_layout import InstanceLayout

GATEWAY_RUNTIME = "gateway"
GATEWAY_ROLE = "gateway"
# How long the host waits before it asks to join again after a join that may still succeed failed.
JOIN_RETRY_SECONDS = 10.0
# The join answer that may still turn into a certificate; every other refusal is final (module docstring).
_JOIN_PENDING = "pending"
# What a person's command says when the authority refused the join for good, by the join's outcome.
_FINAL_REFUSALS = {
    "protocol_mismatch": ("This gateway runs another message contract than the installation; install the "
                          "installation's release here and start it again."),
    "denied": ("The installation does not take this gateway as it runs: the launcher lists another key, team or "
               "connection for it. Start the instance with the launcher."),
}
_LOGGER = logging.getLogger(__name__)


class GatewayHostUnavailable(RuntimeError):
    """The gateway is not a protocol 1 host yet, or this process does not run one."""


def gateway_profile(
    team: str | Iterable[str],
    *,
    runtime: str = GATEWAY_RUNTIME,
) -> HostProfile:
    """Host profile for one gateway runtime serving ``team`` (one team id or several, decision 102)."""

    teams = (team,) if isinstance(team, str) else tuple(sorted(set(team)))
    if not teams:
        raise ValueError("a gateway profile must name at least one team")
    return HostProfile(
        runtime,
        teams,
        (GATEWAY_ROLE,),
        software={"name": "universal-agents", "version": release_version()},
    )


def _load_expected_host_edges(
    path: Path,
    runtime: str,
    teams: tuple[str, ...],
    logger: logging.Logger,
) -> dict[str, tuple[str, ...]]:
    """Load and validate this gateway's per-team edges through the authority's reader (C28, C32).

    Returns an empty mapping when ``expected-hosts.json`` or ``runtime`` is absent or when
    the authority's edge validator refuses the entry (invalid edge id, unserved team, missing
    team edge, or overlap with another host), so ``edge_ids_for_team`` fails plainly instead of
    binding edges the authority will refuse.
    """

    hosts = read_expected_hosts(path)
    expected = hosts.get(runtime)
    if expected is None:
        return {}
    conflict = edge_conflict_for_host(expected, hosts, served_teams=teams)
    if conflict is not None:
        logger.warning(
            "Expected-hosts edge configuration for gateway %s is invalid; refusing to bind those edges: %s "
            "event=gateway_expected_host_edges_invalid runtime=%s",
            runtime,
            conflict,
            runtime,
        )
        return {}
    allowed_teams = set(teams)
    return {
        team_name: tuple(edge_ids)
        for team_name, edge_ids in expected.edges.items()
        if team_name in allowed_teams and edge_ids
    }


def prepared_gateway_host(
    layout: InstanceLayout,
    team: str,
    logger: logging.Logger = _LOGGER,
    *,
    runtime: str = GATEWAY_RUNTIME,
    teams: Optional[Iterable[str]] = None,
    edges: Optional[Mapping[str, tuple[str, ...]]] = None,
) -> Optional[GatewayMessageHost]:
    """The gateway service's host when the launcher prepared this instance's message hosts, else ``None``.

    Without the launcher's bootstrap bundle the gateway cannot join, so it runs no host and
    says so once. When ``edges`` is omitted, reads the launcher's ``trust/expected-hosts.json``
    entry for ``runtime`` through ``installation_authority.expected_hosts`` rather than inventing
    a runtime-id fallback (C28, C32).
    """

    if not layout.trust_bootstrap_path.exists():
        logger.warning("The gateway does not run as a message host: this instance has no bootstrap bundle "
                       "(start it with the launcher). event=gateway_host_not_prepared path=%s",
                       layout.trust_bootstrap_path)
        return None
    team_tuple = tuple(sorted(set(teams))) if teams is not None else (team,)
    resolved_edges = (
        dict(edges)
        if edges is not None
        else _load_expected_host_edges(layout.trust_expected_hosts_path, runtime, team_tuple, logger)
    )
    return GatewayMessageHost(
        layout,
        team,
        logger,
        runtime_id=runtime,
        teams=team_tuple,
        edges=resolved_edges,
    )


@dataclass
class GatewayMessageHost:
    layout: InstanceLayout
    team: str
    logger: logging.Logger = _LOGGER
    host: Optional[MessageHost] = None
    # The contract this gateway runs: its code's, unless a test runs it on another.
    contract_sha256: str = CONTRACT_SHA256
    join_retry_seconds: float = JOIN_RETRY_SECONDS
    # Distinct runtime id and team/route subset when an installation runs several gateways (decision 102).
    runtime_id: str = GATEWAY_RUNTIME
    teams: tuple[str, ...] = ()
    edges: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    _ready: asyncio.Event = field(default_factory=asyncio.Event)
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: Optional[asyncio.Task[None]] = None
    # Who is live and who leads, read once joined (assistant_gateway.team_view).
    team_view: Optional[Any] = None
    # Open task custody entries in UA1_TEAM_VIEW_<team>, read once joined (assistant_gateway.team_view_tasks).
    team_view_tasks: Optional[Any] = None
    # Protocol 1 durable work bridge (edge queue receiver + outbox drainer), started once joined.
    work_bridge: Optional[Any] = None
    _joined: bool = False
    # Why it cannot join while this process runs (module docstring).
    _refusal: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.teams:
            self.teams = (self.team,)
        else:
            self.teams = tuple(sorted(set(self.teams)))
            if self.team not in self.teams:
                raise ValueError(f"gateway primary team {self.team!r} must be among its teams {self.teams!r}")
        if self.edges:
            outside = set(self.edges) - set(self.teams)
            if outside:
                raise ValueError(f"gateway edges name teams outside this gateway's teams: {sorted(outside)}")
            self.edges = {t: tuple(sorted(set(routes))) for t, routes in sorted(self.edges.items())}

    def observe_team(self, view: Any) -> None:
        """Read the team's agent records into ``view`` once joined (``GatewayTeamView.run``)."""

        self.team_view = view

    def observe_team_tasks(self, view: Any) -> None:
        """Read the team's ``UA1_TEAM_VIEW_<team>`` task entries into ``view`` once joined."""

        self.team_view_tasks = view

    def attach_work_bridge(self, bridge: Any) -> None:
        """Run the gateway's protocol 1 durable work bridge once joined (``bridge.run(host, stop)``)."""

        self.work_bridge = bridge

    def edge_ids_for_team(self, team: Optional[str] = None) -> tuple[str, ...]:
        """Configured protocol 1 edge ids owned by this gateway for ``team`` (decision 102)."""

        target_team = self.team if team is None else team
        if target_team not in self.teams:
            raise ValueError(f"gateway {self.runtime_id!r} does not serve team {target_team!r}")
        configured = tuple(self.edges.get(target_team, ()))
        if not configured:
            raise ValueError(
                f"gateway {self.runtime_id!r} has no configured protocol 1 edges for team {target_team!r}"
            )
        return configured

    def primary_edge_id(self, team: Optional[str] = None) -> str:
        """Primary protocol 1 reply edge id for ``team``."""

        return self.edge_ids_for_team(team)[0]

    @property
    def runtime(self) -> str:
        """The host id, which also names the reply inbox of the connection it runs on (``reply_inbox_runtime``)."""

        return self.runtime_id

    def has_operator_credentials(self) -> bool:
        """Whether this gateway host has operator-mode bootstrap or persisted NATS credentials (C03)."""

        from custom_transport.protocol1.nats_operator import (
            host_bootstrap_nats_path,
            host_nats_credential_path,
        )

        return (
            host_bootstrap_nats_path(self.layout, self.runtime_id).exists()
            or host_nats_credential_path(self.layout, self.runtime_id).exists()
        )

    async def wait_until_connected(self, *, timeout: float = 10.0) -> bool:
        """Wait up to ``timeout`` seconds for the initial join + operator-mode connect to finish."""

        try:
            await asyncio.wait_for(self._ready.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            return False
        return self._joined

    def start(self, nc: Any = None, *, adapter: Optional[Any] = None) -> None:
        """Join and keep the host up in the background; returns at once. After ``close`` it joins anew."""

        if self._task is not None and not self._task.done():
            self.logger.warning("The gateway's message host is already running; it is not started again. "
                                "event=gateway_host_already_started")
            return
        self._ready, self._stop = asyncio.Event(), asyncio.Event()
        self._joined, self._refusal = False, None
        if self.team_view is not None:
            self.team_view.joining()  # a refusal from an earlier start no longer holds
        self.host = MessageHost(
            self.layout,
            gateway_profile(self.teams, runtime=self.runtime_id),
            nc=nc,
            adapter=adapter,
            logger=self.logger,
            contract_sha256=self.contract_sha256,
        )
        task_name = "gateway_message_host" if self.runtime_id == GATEWAY_RUNTIME else f"gateway_message_host_{self.runtime_id}"
        self._task = asyncio.create_task(self._run(), name=task_name)

    async def _run(self) -> None:
        assert self.host is not None
        failures = 0
        while True:
            if self._stop.is_set():
                return
            try:
                # Its first record is written below, once it counts as joined (module docstring).
                await self.host.start(report=False)
                break
            except JoinRefused as refused:
                if refused.outcome != _JOIN_PENDING:
                    self._refuse(refused)
                    return
                failures += 1
                self._join_failed(failures, refused)
            except Exception as error:
                failures += 1
                self._join_failed(failures, error)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stop.wait(), timeout=self.join_retry_seconds)
        self._joined = True
        self._ready.set()
        try:
            await self.host.publish_liveness("accepting")
        except Exception:
            self.logger.exception("The gateway's first host record could not be written; the upkeep writes it again. "
                                  "event=gateway_host_first_record_failed")
        tasks: list[Any] = [self.host.keep_up(self._stop)]
        if self.team_view is not None:
            tasks.append(self.team_view.run(self.host, self._stop))
        if self.team_view_tasks is not None:
            tasks.append(self.team_view_tasks.run(self.host, self._stop))
        if self.work_bridge is not None:
            tasks.append(self._supervise_work_bridge(self.work_bridge))
        if len(tasks) == 1:
            await tasks[0]
            return
        await asyncio.gather(*tasks)

    async def _supervise_work_bridge(self, bridge: Any) -> None:
        """Keep the protocol 1 work bridge running across transient startup/runtime errors (F15)."""

        assert self.host is not None
        backoff = (1.0, 2.0, 5.0, 10.0, 30.0)
        attempt = 0
        while not self._stop.is_set():
            try:
                await bridge.run(self.host, self._stop)
                return
            except asyncio.CancelledError:
                raise
            except Exception:
                delay = backoff[min(attempt, len(backoff) - 1)]
                attempt += 1
                self.logger.exception(
                    "The gateway's protocol 1 work bridge stopped unexpectedly; restarting after backoff. "
                    "event=gateway_work_bridge_failed runtime=%s attempt=%d retry_in_seconds=%.1f",
                    self.runtime_id,
                    attempt,
                    delay,
                )
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._stop.wait(), timeout=delay)

    def _refuse(self, refused: JoinRefused) -> None:
        self._refusal = _FINAL_REFUSALS.get(
            refused.outcome, f"The installation refused this gateway's join ({refused.outcome}): {refused.message}")
        self.logger.error("The installation refused the gateway's join; it does not ask again until it starts again. "
                          "event=gateway_host_join_refused outcome=%s message=%s", refused.outcome, refused.message)
        if self.team_view is not None:
            # Nobody can see the team now: chats stop going to a lead nobody sees (team_view.TeamLeadFollower).
            self.team_view.refuse(refused.outcome, self._refusal)
        self._ready.set()

    def _join_failed(self, failures: int, error: BaseException) -> None:
        if failures == 1:
            self.logger.error("The gateway could not join as a message host; trying again every %s seconds. "
                              "event=gateway_host_join_failed attempt=1", self.join_retry_seconds, exc_info=error)
            return
        self.logger.warning("The gateway could not join as a message host; trying again. "
                            "event=gateway_host_join_failed attempt=%d error=%s", failures, error)

    async def ready(self, timeout: float) -> MessageHost:
        if self.host is None:
            raise GatewayHostUnavailable("The gateway's host has not started.")
        if self._stop.is_set():
            raise GatewayHostUnavailable("The gateway's host has stopped.")
        try:
            await asyncio.wait_for(self._ready.wait(), timeout=timeout)
        except asyncio.TimeoutError as error:
            raise GatewayHostUnavailable("The gateway has not joined the installation yet.") from error
        if self._refusal is not None:
            raise GatewayHostUnavailable(self._refusal)
        if not self._joined:  # woken by close()
            raise GatewayHostUnavailable("The gateway's host has stopped.")
        return self.host

    def sign_root_task_token(
        self,
        *,
        person_ref: str,
        root_task_id: str,
        request_id: str,
        team: Optional[str] = None,
        lifetime_seconds: int = AUTHORITY_TOKEN_MAX_LIFETIME_SECONDS,
    ) -> AuthorityTokenRecord:
        """Sign one protocol 1 root-task authority token with this gateway host's certificate key.

        Bound to ``root_task_id`` and ``request_id``, naming the person only by opaque ``person_ref``,
        with no ``schedule_id`` (only a scheduler certificate may name a schedule), and lasting at
        most ``authority_token_max_seconds``. Raises ``GatewayHostUnavailable`` before join or after
        stop/refusal.
        """

        require_person_ref(person_ref)
        target_team = self.team if team is None else team
        if target_team not in self.teams:
            raise ValueError(f"gateway {self.runtime_id!r} does not serve team {target_team!r}")
        if self._refusal is not None:
            raise GatewayHostUnavailable(self._refusal)
        if self._stop.is_set() or not self._joined or self.host is None or self.host.identity is None:
            raise GatewayHostUnavailable("The gateway has not joined the installation yet.")
        signed = root_task_token(
            self.host.identity,
            team=target_team,
            root_task_id=root_task_id,
            request_id=request_id,
            person_ref=person_ref,
            issued=self.host.clock(),
            lifetime_seconds=lifetime_seconds,
        )
        return AuthorityTokenRecord.model_validate(signed)

    async def command(
        self,
        kind: str,
        body: dict[str, Any],
        *,
        person_ref: str,
        team: Optional[str] = None,
        timeout: float = 30.0,
    ) -> VerifiedFrame:
        """Ask the team services for one person's operation and return its verified reply.

        The token is bound to the command id the contract names for ``kind``
        (``command_binding_id``: ``request_id`` for most, ``steer_id`` for ``tasks.steer``).
        ``team`` defaults to this gateway's primary team; multi-team gateways pass the target
        team explicitly.
        """

        # Before waiting for the join: either mistake is the caller's, and nothing is signed.
        command_id = command_binding_id(kind, body)
        require_person_ref(person_ref)
        target_team = self.team if team is None else team
        if target_team not in self.teams:
            raise ValueError(f"gateway {self.runtime_id!r} does not serve team {target_team!r}")
        host = await self.ready(timeout)
        assert host.live is not None
        token = command_token(host.identity, team=target_team, person_ref=person_ref, command_id=command_id,
                              issued=host.clock())
        audience = {"installation": host.identity.installation, "team": target_team, "target": "team_services",
                    "id": target_team}
        return await host.live.request(kind, body, audience, team=target_team, authority=token, timeout=timeout)

    async def request_team(
        self,
        kind: str,
        body: dict[str, Any],
        *,
        team: Optional[str] = None,
        timeout: float = 30.0,
    ) -> VerifiedFrame:
        """Send a host-authenticated request with no authority token to ``svc.team`` (e.g. ``blobs.register``)."""

        target_team = self.team if team is None else team
        if target_team not in self.teams:
            raise ValueError(f"gateway {self.runtime_id!r} does not serve team {target_team!r}")
        host = await self.ready(timeout)
        assert host.live is not None
        audience = {"installation": host.identity.installation, "team": target_team, "target": "team_services",
                    "id": target_team}
        return await host.live.request(kind, body, audience, team=target_team, timeout=timeout)

    async def blob_store_handle(self, *, timeout: float = 30.0) -> Any:
        """Return the ``OBJ_UA1_BLOBS`` handle once this host has joined the installation."""

        from custom_transport.protocol1.blobs import blob_store_handle

        host = await self.ready(timeout)
        return blob_store_handle(host.nc)

    async def close(self) -> None:
        """Stop the host (module docstring): raises only when the caller itself is cancelled."""

        self._stop.set()
        self._ready.set()  # a command still waiting for the join hears that the host stopped
        task, self._task = self._task, None
        if task is None:
            return
        if not self._joined:
            task.cancel()
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            task.cancel()  # the caller is being cancelled: leave nothing of the host running behind it
            raise
        if not task.cancelled() and task.exception() is not None:
            self.logger.error("The gateway's message host stopped with an error; the gateway closes its connection "
                              "anyway. event=gateway_host_stop_failed", exc_info=task.exception())
