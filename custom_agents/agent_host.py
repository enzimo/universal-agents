"""An agent process as a protocol 1 host: one certificate, a session for each agent it runs.

The launcher starts the team lead's process as host ``lead`` (roles ``lead_host`` and
``worker_host``: the lead and the workers it starts as threads) and each startup agent's
process as a bounded host id derived from its label (role ``worker_host``: its one agent), and lists them so
the installation authority approves them (``docker.message_hosts``). The process learns its
host id from ``strands_main.py --host-runtime``.

Why it is shaped this way:

- **One host per process, on the first agent's connection.** Every agent in the team lead's
  process has its own NATS connection on its own thread and event loop (thread workers run
  ``asyncio.run`` each). The host joins once, on the connection and loop of the first agent
  that attaches (the lead, or the startup agent), and keeps its upkeep there.
- **A session for each agent.** A request addressed to an agent is answered by that agent,
  signed with its session (README "Agent sessions"). Each agent asks for one when
  it connects (``sessions.open``) and closes it when it leaves (``sessions.close``). Agent
  ids are new at every start, so the host first closes the sessions its earlier run left
  behind, which would otherwise count against its session limit.
- **Never in the way of the agent.** Attaching returns at once; joining and opening
  sessions retry in the background until the installation authority and the team services
  answer. While an agent has no session, requests to it are simply not answered yet; the
  agent's own work, on today's queues, does not wait for any of this.
- **Every running agent holds a session.** A refused session is asked for again 5 seconds
  after the refusal and twice as long after each further one, up to every 5 minutes, for as
  long as the agent runs, one opening at a time. Each change of refusal is logged once
  (``event=agent_host_session_refused``), and so is the opening that finally succeeds.
  Meanwhile the host record lists the agent as an unhealthy component named
  ``<agent type>-<agent id>`` with why as its code (``REFUSAL_CODES``), which the gateway
  shows as a Status page finding; the wait for the first answer at start is not listed. A
  type the certificate lacks (``not_allowed``), such as a specialist the team created while
  the process runs, is looked up in the team's agent catalog again: when it is there, the
  host joins again for it (``MessageHost.rejoin``) and opens the session at once. A type
  no certificate can carry is never asked for and stays listed until the agent exits. A
  refused renewal opens a new session the same way.
- **Request ids.** Each opening that got an answer is followed by one with a new request
  id, and each renewal has its own (the session and the sequence of the record it renews),
  stable only across retries of that one request. Session operations keep no stored reply:
  repeating an open replaces its placement and session; repeating a close finishes its cleanup.
- **Only verified records.** The placements read at start, to close the sessions an
  earlier run left, are verified like every record (signed by the team services); one that does not verify counts as absent and is logged,
  and one bad key never keeps the agents from their sessions.
- **The agent's own loop does the work.** A request for a thread worker arrives on the
  host's loop and runs on the worker's loop (``run_coroutine_threadsafe``), where its task
  manager lives.
- **The team as each agent sees it.** After joining, the host reads the team's live agents
  from their records (``custom_transport.protocol1.team_agents``), once for the whole
  process, as one of its supervised steps that stops with the host, and keeps every
  attached agent's directory in step with it on the agent's own loop
  (``custom_agents.team_directory``). An agent that leaves for good while the process
  runs is handed to every other attached agent, once; exits from before the process started
  are not, and each agent checks its own waiting work against them once it has restored it
  (``report_restored_work``, which waits for the view: ``view_read``). It also receives the team's events
  (``skills.changed``) once and hands each to every agent it runs. Agents ask each other
  through it (``custom_agents.agent_requests``: ``ask_agent``, ``announce``): requests are
  signed with the asking agent's session.
- **Agent records.** State changes are coalesced within two seconds; an unchanged record
  is refreshed every minute and expires within three. Each agent has its own supervised
  refresh and exit jobs. A refused session repair cannot starve another agent's refresh.
  A record's key names the agent's partition (``<team>.<partition>.<agent>``, contract
  README "State records"), computed with the partition count of the host's trust store,
  which checks every agent record's key against the same count; a two-part key an earlier release wrote is left to
  expire within three minutes. Exits write `exiting`, close every session returned to the attachment, and conditionally
  remove its verified record. Under operator-mode NATS, stale-record and departure deletes are gated on
  ``host.credential_partitions`` so unowned partitions never hit permission-violation timeouts (deferring quietly at
  DEBUG while ownership is ours or unsettled, and letting the three-minute TTL expire records on partitions owned by
  another host, released, or rejected). Cancellation retains that work for upkeep.
- **The requests an agent works for.** The record names the people's requests its model
  turns run for (``requests``, ``custom_agents.working_requests``), and those reported since
  the last write, once, so a turn shorter than the two-second interval still reaches a
  record. Only ids the contract takes go in, at most ``AGENT_RECORD_REQUESTS_MAX``: an id it
  refuses would make the whole record unwritable and drop the agent from the team. A changed
  set rewrites the record but keeps ``since``, which says when the state began.
- **A process on another contract drains.** While the contract's label is a pre-release,
  hosts of one installation refuse a peer whose contract digest differs (contract README
  "Versions"). The host learns that its process runs another contract from the team
  services' host record, which it follows from its join on, or from ``protocol_mismatch``
  (``MessageHost.on_other_contract``). A join refused that way is not asked for again. The
  host then opens no session, asks for no refused one again, and drains every agent it runs
  on the agent's own loop (``custom_agents.contract_drain``): no new work, the running
  turns finish, and what was not finished goes back where this release has a way. Its
  record says ``draining``; its agents' sessions are still renewed, so requests about the
  tasks they hold still reach them. Once no agent holds anything, it closes their sessions
  (``exited``, removing their placements), its record says ``drained`` and it renews only to give its agents up
  (``MessageHost.finish_drain``). A process that never joined drains its agents the same
  way, with no record to write.
- **Gone-lead drains follow partition ownership.** Hosted ``AgentProtocol1WorkBridge``
  instances receive tracker access on start, receive partition/credential change notifications
  from ``_on_credential_changed``, ``_wake_partitions``, and post-ready ``_partition_coordinator``,
  and have active gone-lead drains on departing partitions stopped and unsubscribed before
  handover and shrinking-renewal NATS key rotation (with ``_is_renewal_paused`` preventing
  routine ``renew_if_due`` from dropping partitions ahead of the coordinator). During
  ``rejoin()``, adapter rotation precedes ``on_credential`` (the same brief window faced by
  own receivers), after which bridge notification stops active drains and waits in ``pending``
  until credentials re-grant.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import json
import logging
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Awaitable, Callable, Coroutine, Iterable, Mapping, Optional, Protocol

import rfc8785
from pydantic import TypeAdapter, ValidationError

from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.frame import wire_dump, wire_optional
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT, INSTALLATION_SCOPE, STATE_RECORDS
from custom_messages.wire.models import RecordId, WireModel
from custom_messages.wire.partitions import OWNED, agent_partition, agent_record_key, partition_owner_key
from custom_agents.contract_drain import drain_agent, holds_work
from custom_messages.contracts.worker_handback_v1 import (
    WIND_DOWN_LEASE_LOST,
    WIND_DOWN_OTHER_CONTRACT,
    WIND_DOWN_PARTITION_HANDOVER,
    WindDownCause,
)
from custom_messages.wire.frame import Receiver, VerifiedFrame
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.bucket_reads import reraise_if_cancelling
from custom_transport.protocol1.contract_files import transport as contract_transport
from custom_agents.stable_agent_identity import agent_host_runtime as agent_host_runtime
from custom_transport.protocol1.host_partitions import (
    PARTITION_COMPONENT_PREFIX,
    PARTITION_CREDENTIAL_TOO_LARGE_CODE,
    HostPartitionTracker,
    OwnedPartition,
)
from custom_transport.protocol1.host_runtime import HOST_COMPONENTS_MAX, MessageHost
from custom_messages.wire.ids import AGENT_TYPE
from custom_transport.protocol1.joining import AGENT_TYPE_PATTERN, HostProfile
from custom_transport.protocol1.live import RequestRefused, ServiceUnavailable, Unsupported
from custom_agents.agent_requests import draw_launch_agent_id as draw_launch_agent_id, process_host
from ua_kernel.agent_request_errors import AgentUnreachable, AskBlocked, SessionlessAgent
from custom_transport.protocol1.team_agents import TeamAgents
from release_version import release_version
from ua_kernel.agent_roles import Protocol1Collaborators
from ua_kernel.instance_layout import InstanceLayout


class _HostStateAgent(Protocol):
    """Minimal agent view read by host state reporting helpers."""

    @property
    def id(self) -> str: ...
    @property
    def protocol1(self) -> Protocol1Collaborators: ...


class _HostDefinitionAgent(Protocol):
    """Minimal agent view read to compute an agent's placement definition digest."""

    @property
    def named_agent_type(self) -> str | None: ...
    @property
    def protocol1(self) -> Protocol1Collaborators: ...

# The team lead's process: the lead and the workers it starts as threads.
LEAD_HOST_RUNTIME = "lead"
LEAD_HOST_ROLES = ("lead_host", "worker_host")
STARTUP_AGENT_HOST_ROLES = ("worker_host",)
_PARTITION_OWNING_ROLES = frozenset({"lead_host", "worker_host"})
_PARTITION_REFUSAL_ERROR_THRESHOLD = 5
AGENT_ADDRESS = "ctl.agent.{agent}"
# The team's events, received once per process and handed to every agent it runs.
SKILLS_EVENT_ADDRESS = "evt.skills_changed"
# How long a retry waits while the authority or the team services are not answering yet.
RETRY_SECONDS = (0.5, 1.0, 2.0, 5.0, 10.0)
# Bounded reply grace for idempotent session RPCs (sessions.open/close/renew) after an
# operator-mode NATS credential rotation reconnects the socket mid-flight.
SESSION_RPC_POST_ROTATION_GRACE_SECONDS = 1.0
# How long a refused session waits before it is asked for again: the first, doubling up to the last.
REFUSED_RETRY_SECONDS = (5.0, 300.0)
# Why an agent has no session, as its component's code in the host record says (module docstring).
# The gateway explains each on the Status page (``assistant_gateway.team_view``).
REFUSAL_CODES = {"not_allowed": "session_not_allowed", "already_placed": "session_already_placed",
                 "limit_reached": "session_limit_reached", "runtime_error": "session_runtime_error",
                 "partition_not_owned": "session_partition_not_owned"}
SESSION_REFUSED_CODE = "session_refused"  # an outcome this release does not know
# Its type is in the catalog, but the installation authority did not add it to this host's certificate.
TYPE_NOT_GRANTED_CODE = "session_type_not_granted"
# Its type's name does not fit a certificate (``joining.AGENT_TYPE_PATTERN``).
TYPE_NOT_CERTIFIABLE_CODE = "agent_type_not_certifiable"
# The agent's partition could not be included in this host's scoped NATS credential (C11).
PARTITION_CREDENTIAL_UNAVAILABLE_CODE = "partition_credential_unavailable"
# More agents without a session than a host record lists: the last component stands for the rest.
MORE_AGENTS_COMPONENT, MORE_AGENTS_CODE = "more-agents", "sessions_refused"
# Each code above in words, for people who see an agent without a session (a restart's review).
WITHOUT_SESSION_REASONS = {
    REFUSAL_CODES["not_allowed"]: "its type is not allowed on its host",
    REFUSAL_CODES["already_placed"]: "it is placed on another host",
    REFUSAL_CODES["limit_reached"]: "its host already runs as many agents as it may",
    REFUSAL_CODES["runtime_error"]: "the team services could not open its session",
    REFUSAL_CODES["partition_not_owned"]: "its partition is not owned by its host",
    PARTITION_CREDENTIAL_UNAVAILABLE_CODE: "its partition credential is not available on its host",
    SESSION_REFUSED_CODE: "its session was refused",
    TYPE_NOT_GRANTED_CODE: "its host was not granted its type",
    TYPE_NOT_CERTIFIABLE_CODE: "its type's name cannot have a session",
    MORE_AGENTS_CODE: "more agents without a session than its host lists by name",
}
_NOT_IN_TOKEN = re.compile(r"[^A-Za-z0-9_-]")
# Renew each agent's session daily; sessions last 7 days (team_services.sessions).
SESSION_RENEW_SECONDS = 24 * 3600.0
# An agent's record is written when its state changes, at most this often (README "State records").
AGENT_RECORD_INTERVAL_SECONDS = 2.0
# At most this many request ids in one record (contract: agent.schema.json ``requests`` maxItems).
AGENT_RECORD_REQUESTS_MAX = 16
_RECORD_ID = TypeAdapter(RecordId)
# Refresh unchanged records with current certificates and repair a removed record.
_AGENT_RECORD_TTL = STATE_RECORDS["agent"].ttl_seconds
assert _AGENT_RECORD_TTL is not None
AGENT_RECORD_LIFETIME = timedelta(seconds=_AGENT_RECORD_TTL)
AGENT_RECORD_REFRESH_SECONDS = _AGENT_RECORD_TTL / 3
AGENT_RECORD_CLEANUP_SECONDS = 10.0
# While the process drains, how often it checks whether its agents still hold work (module docstring).
DRAIN_POLL_SECONDS = 5.0
SESSION_CLEANUP_SECONDS = 10.0
# How long startup waits for this host's first usable owned partition before falling back.
PARTITION_WAIT_SECONDS = 10.0
# How long the partition coordinator waits before retrying a failed step-3 or credential renewal.
PARTITION_RETRY_SECONDS = 2.0
# Startup attach grace window before an absent non-stable agent's pending_sign outbox entry
# is declared unrecoverable (internal constant; not an operator configuration setting).
PENDING_SIGN_ATTACH_GRACE_SECONDS = 120.0
_MAX_DEPARTED_AGENT_IDS = 1024
_MAX_RECENT_DRAWS = 256
_LOGGER = logging.getLogger(__name__)


def _default_handover_seconds() -> float:
    return float(contract_transport()["partitions"]["handover_seconds"])
# The running checks of restored agents' delegated work (``report_restored_work``).
_DEPARTURE_CHECKS: set[asyncio.Task[None]] = set()

# What an agent answers on its address: the operation's kind, and the handler that runs on
# the agent's own loop with the agent and the verified request.
AgentHandler = Callable[[Any, VerifiedFrame], Coroutine[Any, Any, dict[str, Any]]]


def lead_host_profile(team: str, agent_types: Iterable[str], session_limit: int) -> HostProfile:
    """The team lead's process: the instance's agent types, and a session for the lead and each worker."""

    return HostProfile(LEAD_HOST_RUNTIME, (team,), LEAD_HOST_ROLES, agent_types=tuple(sorted(set(agent_types))),
                       session_limit=session_limit,
                       software={"name": "universal-agents", "version": release_version()})


def startup_agent_host_profile(team: str, runtime: str, agent_type: str) -> HostProfile:
    """One startup agent process: its one agent."""

    if not AGENT_TYPE_PATTERN.fullmatch(agent_type):
        raise ValueError(f"Startup agent type {agent_type!r} cannot have a message session. "
                         f"Use 1 to {AGENT_TYPE.cap} letters, digits, '-' or '_', starting with a letter or digit.")
    return HostProfile(runtime, (team,), STARTUP_AGENT_HOST_ROLES, agent_types=(agent_type,), session_limit=1,
                       software={"name": "universal-agents", "version": release_version()})


def refused_session_component(agent_type: str, agent_id: str) -> str:
    """The host record's component for an agent without a session: ``<agent type>-<agent id>``.

    It reads as it stands on the Status page, and is one token of at most 64 characters (the
    contract's ``token_id``): the type cut to the ``AGENT_TYPE.cap`` (25) characters a certificate
    allows, any other character written as ``_``.
    """

    name = f"{_NOT_IN_TOKEN.sub('_', agent_type)[:AGENT_TYPE.cap]}-{_NOT_IN_TOKEN.sub('_', agent_id)}"
    return (name if name[0].isalnum() else "agent" + name)[:64]


def session_renewal_id(session: str, sequence: int) -> str:
    """The request id of one renewal: the session and the sequence of the session record it renews.

    The next renewal renews a later sequence and so gets another id, while a retry of this
    one keeps it (module docstring). A digest keeps every id whole within the contract's 128
    characters, where cutting a long one could repeat another's.
    """

    digest = b64url(hashlib.sha256(rfc8785.dumps([session, sequence])).digest())
    return f"renew-{sequence}-{digest}"


def definition_sha256(launch_digest: str) -> str:
    """The contract's definition digest (unpadded base64url SHA-256) from the agent's launch digest.

    ``launch_digest`` is ``custom_agents.schedule_definition_identity.launch_definition_digest``: the
    hex SHA-256 of everything the agent runs with, as expanded by the code.
    """

    return base64.urlsafe_b64encode(bytes.fromhex(launch_digest)).rstrip(b"=").decode()


@dataclass(frozen=True)
class _Refusal:
    """Why the agent has no session, and since when."""

    code: str
    message: str
    since: datetime


@dataclass
class _HostedAgent:
    agent: Any
    agent_type: str
    definition: str
    display_name: str = ""
    session: Optional[str] = None
    subscription: Any = None
    subscription_failures: int = 0
    # Why its session was last refused, until one opens (module docstring).
    refusal: Optional[_Refusal] = None
    # Openings that got an answer: the next one has a new request id.
    openings: int = 0
    # A session is being opened for it now; never two at once.
    opening: bool = False
    # Its drain started (the process runs another contract); whether asking if it holds work failed already.
    draining: bool = False
    holds_work_failed: bool = False
    # Set when it leaves, so a wait to ask again ends at once.
    left: Optional[asyncio.Event] = None
    # The agent's state as last reported, and what its record last said (module docstring).
    state: str = "starting"
    accepting_work: bool = True
    since: Optional[datetime] = None
    # The people's requests its turns run for now, and every one reported since its last record was written
    # (``_record_requests``): a turn that starts and ends between two writes still reaches one record (C06).
    requests: tuple[str, ...] = ()
    requests_seen: dict[str, None] = field(default_factory=dict)
    written: Optional[tuple[str, bool, Optional[str], tuple[str, ...]]] = None
    written_at: float = float("-inf")
    record_sequence: int = 0
    write_due: Optional[asyncio.TimerHandle] = None
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    write_failures: int = 0
    # Closure belongs to one session; a replacement may arrive during an await.
    closing_sessions: set[str] = field(default_factory=set)
    closed_sessions: set[str] = field(default_factory=set)
    close_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    # Departure reason recorded by _close so late-opening sessions preserve "handed_over" (F8/CR-8).
    close_reason: Optional[str] = None
    # Protocol 1 durable work bridge (control~ + agent~ pull receivers + durable outbox drainer).
    work_bridge: Optional[Any] = None
    rebuild_work_bridge: Optional[Callable[[], Any]] = None
    work_task: Optional[asyncio.Task[Any]] = None
    # Resolved once initial sessions.open either succeeds, completes a pre-recovery C07 rename,
    # receives a non-partition_not_owned refusal, or exits (C09).
    identity_settled: Optional[concurrent.futures.Future[None]] = None
    identity_lock: threading.Lock = field(default_factory=threading.Lock)
    adopting_new_id: Optional[str] = None
    skipped_lost_rename_key: Optional[tuple[str, int, str]] = None

    def placement_key(self, team: str) -> str:
        return f"{team}.{self.agent.id}"


class DrainAgentFn(Protocol):
    """Typed contract for draining one hosted agent on its own event loop (C59)."""

    def __call__(
        self,
        agent: Any,
        reason: str,
        *,
        cause: WindDownCause = WIND_DOWN_OTHER_CONTRACT,
    ) -> Coroutine[Any, Any, None]: ...


@dataclass
class AgentProcessHost:
    """This process's host and the agents it runs (module docstring)."""

    layout: InstanceLayout
    profile: HostProfile
    team: str
    handlers: dict[str, AgentHandler] = field(default_factory=dict)
    logger: logging.Logger = _LOGGER
    host: Optional[MessageHost] = None
    adapter: Optional[Any] = None
    loop: Optional[asyncio.AbstractEventLoop] = None
    agents: dict[str, _HostedAgent] = field(default_factory=dict)
    # The agent types the team's catalog has now (the team lead's process reads it again on
    # each refusal for a type its certificate lacks); a startup agent's process has its own.
    catalog_types: Optional[Callable[[], Iterable[str]]] = None
    refused_retry_seconds: tuple[float, float] = REFUSED_RETRY_SECONDS
    # Drains one agent on its own loop, and says whether it still holds work, when this process runs another
    # contract than its installation (module docstring); tests give stand-ins.
    drain_agent: DrainAgentFn = drain_agent
    holds_work: Callable[[Any], Coroutine[Any, Any, bool]] = holds_work
    drain_poll_seconds: float = DRAIN_POLL_SECONDS
    _draining: Optional[asyncio.Task[None]] = None
    joined_event: Optional[asyncio.Event] = None
    # Set when the drain starts: an agent waiting for the join stops waiting then.
    drain_started_event: asyncio.Event = field(default_factory=asyncio.Event)
    stop_event: Optional[asyncio.Event] = None
    _task: Optional[asyncio.Task[None]] = None
    _pending_departures: dict[str, tuple[_HostedAgent, str]] = field(default_factory=dict)
    _record_cleanup_needed: bool = False
    _stale_refusals: set[tuple[str, str]] = field(default_factory=set)
    _record_jobs: dict[tuple[str, str], asyncio.Task[Any]] = field(default_factory=dict)
    _background: set[asyncio.Task[Any]] = field(default_factory=set)
    _pending_closes: dict[str, tuple[str, str]] = field(default_factory=dict)
    _cleanup_needed: bool = True
    _cleanup_wake: Optional[asyncio.Event] = None
    # The team's live agents (module docstring).
    team_agents: Optional[TeamAgents] = None
    # Verified 5-entry UA1_TEAM_VIEW_<team> watcher for turn digests and roster lookups.
    team_view_reader: Optional[Any] = None
    event_handlers: dict[str, AgentHandler] = field(default_factory=dict)
    # Partition ownership tracking, partition-scoped IDs, and handover steps 2-3 (A3, A4).
    partitions: Optional[HostPartitionTracker] = None
    handover_seconds: float = field(default_factory=_default_handover_seconds)
    partition_wait_seconds: float = PARTITION_WAIT_SECONDS
    partition_retry_seconds: float = PARTITION_RETRY_SECONDS
    _partition_wake: Optional[asyncio.Event] = None
    _credential_changed: Optional[asyncio.Event] = None
    _handover_active: bool = False
    _completed_handovers: dict[int, tuple[datetime, int]] = field(default_factory=dict)
    _last_reported_rejected: frozenset[int] = frozenset()
    _last_partition_refusal_snapshot: Optional[tuple[frozenset[int], frozenset[int], frozenset[int]]] = None
    _consecutive_partition_refusals: int = 0
    _draws_lock: threading.Lock = field(default_factory=threading.Lock)
    _recent_draws: dict[str, int] = field(default_factory=dict)
    # Stable host-scoped protocol 1 durable outbox shared by all agents on this process (F7 / F14).
    _work_outbox_lock: threading.Lock = field(default_factory=threading.Lock)
    _work_outbox: Optional[Any] = None
    _work_outbox_storage: Optional[Any] = None
    _work_outbox_on_expired: Optional[Callable[[Any], Awaitable[None]]] = None
    _work_outbox_task: Optional[asyncio.Task[Any]] = None
    _work_upkeep_task: Optional[asyncio.Task[Any]] = None
    work_upkeep_interval_seconds: float = 3600.0
    pending_sign_attach_grace_seconds: float = PENDING_SIGN_ATTACH_GRACE_SECONDS
    _stopping: bool = False
    _joined_at: Optional[datetime] = None
    _departed_agents_lock: threading.Lock = field(default_factory=threading.Lock)
    _departed_agent_ids: dict[str, None] = field(default_factory=dict)
    _stable_identity_repo: Optional[Any] = None
    _stable_identity_lookup_warned: bool = False

    # -- the agent's side (called on the agent's own loop) --------------------------------

    def has_operator_credentials(self) -> bool:
        """Whether this host process has operator-mode bootstrap or persisted NATS credentials (C03)."""

        from custom_transport.protocol1.nats_operator import has_host_nats_credentials

        return has_host_nats_credentials(self.layout, self.profile.runtime)

    async def wait_until_joined(self) -> bool:
        """Wait on ``self.loop`` until the host has joined (and connected its adapter), or stopped/drained."""

        if self.joined_event is None or self.stop_event is None:
            return False
        if self.joined_event.is_set():
            return True
        await _first_of(self.joined_event, self.stop_event, self.drain_started_event)
        return self.joined_event.is_set()

    def ensure_started(self, nc: Any = None, *, adapter: Optional[Any] = None) -> None:
        """Start the host on the first agent's connection (or operator-mode adapter) if not started yet."""

        if adapter is not None and self.adapter is None:
            self.adapter = adapter
        if self.loop is None:
            self.loop = asyncio.get_running_loop()
            self.joined_event, self.stop_event = asyncio.Event(), asyncio.Event()
            self._cleanup_wake = asyncio.Event()
            self._partition_wake = asyncio.Event()
            self._credential_changed = asyncio.Event()
            self.host = MessageHost(
                self.layout,
                self.profile,
                nc=nc,
                adapter=self.adapter,
                logger=self.logger,
                sessions_active=lambda: sum(1 for item in self.agents.values() if item.session),
                components=self._components,
                renewal_partitions=self._renewal_partitions,
                renewal_paused=self._is_renewal_paused,
                on_credential=self._on_credential_changed,
            )
            self.host.on_other_contract(self._other_contract)
            if self.adapter is not None and hasattr(self.adapter, "add_reconnect_callback"):
                self.adapter.add_reconnect_callback(self._arm_hosted_reconnect_barriers)
            self._task = self.loop.create_task(self._run(), name="agent_process_host")

    def attach(
        self,
        agent: Any,
        *,
        agent_type: str,
        definition: str,
        nc: Any = None,
        adapter: Optional[Any] = None,
        state: tuple[str, bool] = ("starting", True),
        work_bridge: Optional[Any] = None,
        rebuild_work_bridge: Optional[Callable[[], Any]] = None,
    ) -> None:
        """Start the host on the first agent's connection, and open this agent's session; returns at once."""

        self.ensure_started(nc, adapter=adapter)
        assert self.loop is not None
        with self._draws_lock:
            self._recent_draws.pop(str(agent.id), None)
        self._clear_departed_agent_id(str(agent.id))
        # C21: Bind host reference so stand-in watchdogs can consult live TeamAgents.left_for_good.
        try:
            agent.protocol1.agent_host = self
        except (AttributeError, TypeError):
            pass
        identity_settled: concurrent.futures.Future[None] = concurrent.futures.Future()
        identity_lock = threading.Lock()
        try:
            setattr(agent, "_protocol1_identity_settled", identity_settled)
            setattr(agent, "_protocol1_identity_lock", identity_lock)
        except (AttributeError, TypeError):
            pass
        hosted = _HostedAgent(
            agent,
            agent_type,
            definition,
            display_name=str(getattr(agent, "name", "") or "")[:80],
            state=state[0],
            accepting_work=state[1],
            work_bridge=work_bridge,
            rebuild_work_bridge=rebuild_work_bridge,
            identity_settled=identity_settled,
            identity_lock=identity_lock,
        )
        self.loop.call_soon_threadsafe(self._spawn, lambda: self._open(hosted), "open_session")

    def attach_work_bridge(self, agent_id: str, work_bridge: Any) -> None:
        """Attach (and start once the session is open) a protocol 1 durable work bridge for ``agent_id``."""

        if self.loop is None or self.loop.is_closed():
            return
        try:
            self.loop.call_soon_threadsafe(self._bind_work_bridge, str(agent_id), work_bridge)
        except RuntimeError:
            return

    def _bind_work_bridge(self, agent_id: str, work_bridge: Any) -> None:
        hosted = self.agents.get(agent_id)
        if hosted is None:
            return
        hosted.work_bridge = work_bridge
        self._start_work_bridge(hosted)

    def _work_bridge_accepting(self, hosted: _HostedAgent) -> bool:
        """Whether this host still permits ``hosted`` to pull new work from its protocol 1 inbox (C31, C45).

        Pausing stops execution, not admission (``custom_agents.task_admission_runtime``), so a
        paused agent keeps pulling its own protocol 1 inbox while ``accepting_work`` stays False in
        its published ``AgentRecord`` so worker pools do not dispatch delegated work to it.
        """
        from custom_agents.contract_drain_state import is_contract_draining
        from custom_agents.lease_loss_wind_down import is_winding_down

        if (
            hosted.draining
            or hosted.close_reason is not None
            or self._draining is not None
            or self.agents.get(str(hosted.agent.id)) is not hosted
            or hosted.state in {"starting", "exiting", "stopped"}
            or is_winding_down(hosted.agent)
            or is_contract_draining(hosted.agent)
        ):
            return False
        return bool(hosted.accepting_work) or hosted.state == "paused"

    def work_outbox_scope(self) -> str:
        """Stable host-scoped protocol 1 durable outbox ``owner_scope`` surviving agent restarts (F7)."""

        return f"host:{self.team}:{self.profile.runtime}"

    def ensure_work_outbox(
        self,
        storage_settings: Any,
        *,
        on_expired: Optional[Callable[[Any], Awaitable[None]]] = None,
    ) -> Any:
        """Return this host's single shared ``Protocol1DurableOutbox`` (thread-safe, F7 / F14)."""

        from custom_agents.agent_requests import host_loop_runner
        from protocol1_durable.durable_outbox import Protocol1DurableOutbox, jetstream_for_host
        from custom_transport.protocol1.identity import HostIdentity
        from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository

        with self._work_outbox_lock:
            if on_expired is not None and self._work_outbox_on_expired is None:
                self._work_outbox_on_expired = on_expired
            if self._work_outbox is not None:
                return self._work_outbox

            def _identity_provider() -> HostIdentity:
                msg_host = self.host
                identity = getattr(msg_host, "identity", None)
                if not isinstance(identity, HostIdentity):
                    raise RuntimeError(f"Agent process host {self.profile.runtime!r} has not joined yet.")
                return identity

            def _js_provider() -> Any:
                msg_host = self.host
                if msg_host is None or getattr(msg_host, "nc", None) is None:
                    return None
                return jetstream_for_host(msg_host)

            async def _dispatch_on_expired(entry: Any) -> None:
                callback = self._work_outbox_on_expired
                if callback is not None:
                    await callback(entry)
                else:
                    self.logger.error(
                        "Agent host protocol 1 durable outbox entry expired unsent. "
                        "event=agent_host_protocol1_outbox_expired runtime=%s team=%s kind=%s "
                        "message_id=%s task_id=%s",
                        self.profile.runtime,
                        self.team,
                        entry.kind,
                        entry.message_id,
                        entry.task_id or "-",
                    )

            def _can_sign(identity: HostIdentity, team: str, agent_id: Optional[str], moment: datetime) -> bool:
                # C19: Consult live.trust as the single source of truth so in-place sessions.renew
                # updates are visible immediately without relying on a stale snapshot.
                msg_host = self.host
                live = getattr(msg_host, "live", None)
                trust_store = getattr(live, "trust", None)
                return identity.can_sign_at(
                    team=team,
                    agent=agent_id,
                    moment=moment,
                    trust_store=trust_store,
                )

            outbox = Protocol1DurableOutbox(
                Protocol1DurableOutboxRepository(storage_settings),
                _js_provider,
                owner_scope=self.work_outbox_scope(),
                identity_provider=_identity_provider,
                can_sign=_can_sign,
                pending_sign_unrecoverable=self._pending_sign_unrecoverable,
                clock=self._host_clock,
                on_expired=_dispatch_on_expired,
                run_on_js_loop=host_loop_runner(self),
                logger=self.logger,
            )
            self._work_outbox = outbox
            self._work_outbox_storage = storage_settings
            if self.loop is not None and not self.loop.is_closed():
                try:
                    self.loop.call_soon_threadsafe(self._start_work_outbox_tasks)
                except RuntimeError:
                    pass
            return outbox

    def _host_clock(self) -> datetime:
        from custom_transport.protocol1.live import utc_now

        msg_host = self.host
        clock = getattr(msg_host, "clock", None)
        if callable(clock):
            return clock()
        return utc_now()

    def _record_departed_agent_id(self, agent_id: str) -> None:
        if not agent_id:
            return
        with self._departed_agents_lock:
            self._departed_agent_ids.pop(agent_id, None)
            self._departed_agent_ids[agent_id] = None
            while len(self._departed_agent_ids) > _MAX_DEPARTED_AGENT_IDS:
                self._departed_agent_ids.pop(next(iter(self._departed_agent_ids)))

    def _clear_departed_agent_id(self, agent_id: str) -> None:
        if not agent_id:
            return
        with self._departed_agents_lock:
            self._departed_agent_ids.pop(agent_id, None)

    def _is_departed_agent_id(self, agent_id: str) -> bool:
        with self._departed_agents_lock:
            return agent_id in self._departed_agent_ids

    def _is_agent_hosted_or_adopting(self, agent_id: str) -> bool:
        if agent_id in self.agents:
            return True
        for _ in range(2):
            try:
                hosted_values = list(self.agents.values())
                break
            except RuntimeError:
                continue
        else:
            return True  # Concurrent dict mutation: fail safe and wait for next tick.
        return any(getattr(hosted, "adopting_new_id", None) == agent_id for hosted in hosted_values)

    def _warn_stable_identity_lookup_once(
        self,
        *,
        team_id: str,
        agent_id: str,
        error_type: str,
        error: Any,
    ) -> None:
        if self._stable_identity_lookup_warned:
            return
        self._stable_identity_lookup_warned = True
        self.logger.warning(
            "Could not query stable agent identity for pending_sign check; keeping entries waiting. "
            "event=agent_host_stable_identity_lookup_failed runtime=%s team=%s agent=%s error_type=%s error=%s",
            self.profile.runtime,
            team_id,
            agent_id,
            error_type,
            error,
        )

    def _existing_stable_identity_store(self) -> Optional[Any]:
        """Reuse an already-open runtime-state store from any hosted agent when available (C07)."""

        try:
            hosted_values = list(self.agents.values())
        except RuntimeError:
            return None
        for hosted in hosted_values:
            tm = getattr(hosted.agent, "task_manager", None)
            store = getattr(tm, "runtime_state_store", None) if tm is not None else None
            if store is not None and callable(getattr(store, "get_stable_agent_identity_by_agent_id", None)):
                return store
        return None

    def _is_active_local_stable_agent(self, team_id: str, agent_id: str) -> Optional[bool]:
        """Return True if ``agent_id`` is an active persisted stable identity on this host, None on lookup error."""

        from storage.config import StorageSettings
        from storage.runtime_state_repository import STABLE_IDENTITY_ACTIVE, create_runtime_state_repository

        repo = self._stable_identity_repo
        if repo is None:
            repo = self._existing_stable_identity_store()
        if repo is None:
            storage = self._work_outbox_storage
            if not isinstance(storage, StorageSettings):
                self._warn_stable_identity_lookup_once(
                    team_id=team_id,
                    agent_id=agent_id,
                    error_type="unsupported_storage",
                    error=f"outbox storage {type(storage).__name__} is not StorageSettings",
                )
                return None
            try:
                repo = create_runtime_state_repository(storage, logger=self.logger)
                self._stable_identity_repo = repo
            except Exception as exc:  # noqa: BLE001 - fail closed on storage lookup errors
                self._warn_stable_identity_lookup_once(
                    team_id=team_id,
                    agent_id=agent_id,
                    error_type=type(exc).__name__,
                    error=exc,
                )
                return None
        try:
            row = repo.get_stable_agent_identity_by_agent_id(team_id=team_id, agent_id=agent_id)
        except Exception as exc:  # noqa: BLE001 - fail closed on storage lookup errors
            self._warn_stable_identity_lookup_once(
                team_id=team_id,
                agent_id=agent_id,
                error_type=type(exc).__name__,
                error=exc,
            )
            return None
        return bool(
            row is not None
            and row.status == STABLE_IDENTITY_ACTIVE
            and row.host_runtime == self.profile.runtime
        )

    def _pending_sign_unrecoverable(
        self,
        entry: Any,
        identity: Any,
        agent_id: Optional[str],
        now: datetime,
    ) -> Optional[str]:
        """Return a plain-language reason when an agent-signed ``pending_sign`` outbox row can never sign here."""

        if not agent_id:
            return None
        if (
            self._stopping
            or self.joined_event is None
            or not self.joined_event.is_set()
            or (self.stop_event is not None and self.stop_event.is_set())
            or self._draining is not None
            or self.drain_started_event.is_set()
        ):
            return None
        cert = identity.certificate
        if entry.team_id not in cert.teams and entry.team_id != INSTALLATION_SCOPE:
            return None
        if not cert.valid_at(now):
            return None
        if self._is_agent_hosted_or_adopting(agent_id):
            return None
        # Compute the cheap departed/grace candidate first so rows still inside startup grace never hit storage (C07).
        candidate_reason: Optional[str] = None
        if self._is_departed_agent_id(agent_id):
            candidate_reason = (
                f"Pending-sign agent {agent_id!r} departed or was reassigned on host "
                f"{self.profile.runtime!r}; entry cannot obtain a signing session."
            )
        elif self._joined_at is not None:
            grace = timedelta(seconds=max(0.0, float(self.pending_sign_attach_grace_seconds)))
            if (now - self._joined_at) >= grace and (now - entry.created_at_utc) >= grace:
                candidate_reason = (
                    f"Pending-sign agent {agent_id!r} is not hosted on {self.profile.runtime!r} "
                    f"after startup attach grace ({int(self.pending_sign_attach_grace_seconds)}s); "
                    "entry cannot obtain a signing session."
                )
        if candidate_reason is None:
            return None
        active_local_stable = self._is_active_local_stable_agent(entry.team_id, agent_id)
        if active_local_stable is None or active_local_stable:
            return None
        return candidate_reason

    def _start_work_outbox_tasks(self) -> None:
        if (
            self._work_outbox is None
            or self.stop_event is None
            or self.stop_event.is_set()
            or self.joined_event is None
            or not self.joined_event.is_set()
        ):
            return
        stop = self.stop_event
        outbox = self._work_outbox
        if self._work_outbox_task is None or self._work_outbox_task.done():
            self._work_outbox_task = self._spawn(
                lambda: outbox.run_drainer(stop),
                "work_outbox_drainer",
            )
        if self._work_upkeep_task is None or self._work_upkeep_task.done():
            self._work_upkeep_task = self._spawn(
                lambda: self._run_work_upkeep(stop),
                "work_outbox_upkeep",
            )

    async def _run_work_upkeep(self, stop: asyncio.Event) -> None:
        """Drain legacy ephemeral ``agent:<team>:*`` scopes (F7) and prune completed outbox/replay rows (F14)."""

        from protocol1_durable.durable_outbox import Protocol1DurableOutbox, jetstream_for_host
        from custom_transport.protocol1.live import utc_now
        from storage.protocol1_replay_ledger import Protocol1ReplayLedger

        while not stop.is_set():
            outbox = self._work_outbox
            storage = self._work_outbox_storage
            if outbox is not None:
                # 1. Drain any unsent entries left under legacy ephemeral agent:<team>:* scopes.
                if (
                    "lead_host" in self.profile.roles
                    and self.host is not None
                    and getattr(self.host, "nc", None) is not None
                ):
                    try:
                        legacy_scopes = await asyncio.to_thread(
                            outbox.repository.list_pending_owner_scopes,
                            f"agent:{self.team}:",
                        )
                        js = jetstream_for_host(self.host)
                        for legacy_scope in legacy_scopes:
                            if stop.is_set():
                                break
                            drainer = Protocol1DurableOutbox.for_draining(
                                outbox.repository,
                                js,
                                owner_scope=legacy_scope,
                                on_expired=self._work_outbox_on_expired,
                                logger=self.logger,
                            )
                            await drainer.drain_once()
                    except Exception:
                        self.logger.exception(
                            "Could not drain legacy per-agent protocol 1 outbox scopes; retrying next pass. "
                            "event=agent_host_legacy_outbox_drain_failed runtime=%s team=%s",
                            self.profile.runtime,
                            self.team,
                        )
                # 2. Prune completed outbox entries and expired replay-ledger rows.
                now = utc_now()
                try:
                    await asyncio.to_thread(
                        outbox.repository.prune_completed,
                        older_than_utc=now - timedelta(days=1),
                    )
                except Exception:
                    self.logger.exception(
                        "Could not prune completed protocol 1 outbox entries; retrying next pass. "
                        "event=agent_host_outbox_prune_failed runtime=%s team=%s",
                        self.profile.runtime,
                        self.team,
                    )
                if storage is not None:
                    agent_prefix = f"agent:{self.team}:"
                    scopes: set[str] = set()
                    if "lead_host" in self.profile.roles:
                        scopes.add(f"lead:{self.team}")
                    for hosted in list(self.agents.values()):
                        bridge = hosted.work_bridge
                        ledger = getattr(bridge, "_replay_ledger", None)
                        scope_name = getattr(ledger, "receiver_scope", None)
                        if (
                            isinstance(scope_name, str)
                            and scope_name
                            and not scope_name.startswith(agent_prefix)
                        ):
                            scopes.add(scope_name)
                    try:
                        # Reclaim expired rows for departed ephemeral workers and pre-F8 per-lead scopes (F14 / C77).
                        prefix_ledger = Protocol1ReplayLedger(
                            storage,
                            receiver_scope=f"agent:{self.team}:{self.profile.runtime}",
                        )
                        await asyncio.to_thread(prefix_ledger.prune_scope_prefix, agent_prefix, now_utc=now)
                    except Exception:
                        self.logger.exception(
                            "Could not prune expired agent-prefix protocol 1 replay-ledger entries; retrying next pass. "
                            "event=agent_host_replay_prefix_prune_failed runtime=%s prefix=%s",
                            self.profile.runtime,
                            agent_prefix,
                        )
                    for scope_name in sorted(scopes):
                        try:
                            ledger = Protocol1ReplayLedger(storage, receiver_scope=scope_name)
                            await asyncio.to_thread(ledger.prune, now_utc=now)
                        except Exception:
                            self.logger.exception(
                                "Could not prune expired protocol 1 replay-ledger entries; retrying next pass. "
                                "event=agent_host_replay_prune_failed runtime=%s scope=%s",
                                self.profile.runtime,
                                scope_name,
                            )
            try:
                await asyncio.wait_for(stop.wait(), timeout=max(1.0, float(self.work_upkeep_interval_seconds)))
            except asyncio.TimeoutError:
                pass

    def _start_work_bridge(self, hosted: _HostedAgent) -> None:
        if (
            hosted.work_bridge is None
            or hosted.work_task is not None
            or self.host is None
            or hosted.session is None
            or hosted.left is None
            or hosted.left.is_set()
        ):
            return
        host = self.host
        stop = hosted.left
        bridge = hosted.work_bridge

        async def _run_on_agent_loop(work: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
            return await self._on_agent_loop_result(hosted, work)

        hosted.work_task = self._spawn(
            lambda: bridge.run(
                host,
                stop,
                run_on_agent_loop=_run_on_agent_loop,
                host_accepting_work=lambda: self._work_bridge_accepting(hosted),
                partition_tracker_provider=lambda: self.partitions,
            ),
            f"work_bridge_{hosted.agent.id}",
        )

    def usable_partitions(self) -> frozenset[int]:
        """Thread-safe snapshot of partitions this host owns and may currently use for new agents."""

        if self.partitions is None:
            return frozenset()
        return self.partitions.usable_partitions

    def _partition_loads(self, count: int) -> dict[int, int]:
        loads: dict[int, int] = {}
        for agent_id in list(self.agents):
            p = agent_partition(self.team, agent_id, count)
            loads[p] = loads.get(p, 0) + 1
        with self._draws_lock:
            for agent_id, p in self._recent_draws.items():
                if agent_id not in self.agents:
                    loads[p] = loads.get(p, 0) + 1
        return loads

    def draw_agent_id(self, *, prefix: str = "agent", token_generator: Optional[Callable[[], str]] = None) -> str:
        """Thread-safe draw of a contract-valid (<= 32 char) agent ID inside a least-filled usable owned partition."""

        tracker = self.partitions
        if tracker is None:
            raise ValueError("partition tracker is not active on this host")
        count = tracker.partition_count_snapshot
        with self._draws_lock:
            loads: dict[int, int] = {}
            for agent_id in list(self.agents):
                p = agent_partition(self.team, agent_id, count)
                loads[p] = loads.get(p, 0) + 1
            for agent_id, p in self._recent_draws.items():
                if agent_id not in self.agents:
                    loads[p] = loads.get(p, 0) + 1
            excluded = set(self.agents) | set(self._recent_draws)
            drawn = tracker.draw_agent_id(
                prefix=prefix,
                partition_loads=loads,
                exclude_ids=excluded,
                token_generator=token_generator,
            )
            if len(self._recent_draws) >= _MAX_RECENT_DRAWS:
                oldest = next(iter(self._recent_draws))
                self._recent_draws.pop(oldest, None)
            self._recent_draws[drawn] = agent_partition(self.team, drawn, count)
            return drawn

    async def wait_for_usable_partition(self, *, timeout: Optional[float] = None) -> frozenset[int]:
        """Wait up to ``timeout`` seconds for this host to own at least one usable partition."""

        if self.loop is None or self.loop.is_closed():
            return frozenset()
        wait_seconds = self.partition_wait_seconds if timeout is None else float(timeout)

        async def _wait() -> frozenset[int]:
            assert self.joined_event is not None and self.stop_event is not None
            deadline = self.loop.time() + wait_seconds  # type: ignore[union-attr]
            rem = max(0.0, deadline - self.loop.time())  # type: ignore[union-attr]
            if not self.joined_event.is_set():
                try:
                    await asyncio.wait_for(_first_of(self.joined_event, self.drain_started_event, self.stop_event), timeout=rem)
                except asyncio.TimeoutError:
                    return frozenset()
            if not self.joined_event.is_set() or self.stop_event.is_set() or self.drain_started_event.is_set():
                return frozenset()
            tracker = self.partitions
            if tracker is None:
                return frozenset()
            # F12/CR-6: Wait for initial partition watch catch-up before returning usable partitions.
            if not tracker.ready.is_set():
                rem = max(0.0, deadline - self.loop.time())  # type: ignore[union-attr]
                if rem > 0:
                    try:
                        await asyncio.wait_for(_first_of(tracker.ready, self.drain_started_event, self.stop_event), timeout=rem)
                    except asyncio.TimeoutError:
                        return tracker.usable_partitions
                if self.stop_event.is_set() or self.drain_started_event.is_set():
                    return frozenset()
            if tracker.usable_partitions:
                return tracker.usable_partitions
            rem = max(0.0, deadline - self.loop.time())  # type: ignore[union-attr]
            if rem <= 0:
                return tracker.usable_partitions
            try:
                await asyncio.wait_for(_first_of(tracker.has_usable, self.drain_started_event, self.stop_event), timeout=rem)
            except asyncio.TimeoutError:
                pass
            return tracker.usable_partitions

        result: frozenset[int] = await self.run_on_host_loop(_wait())
        return result

    def report(self, agent_id: str, state: str, accepting_work: bool, requests: tuple[str, ...] = ()) -> None:
        """The agent's state now and the people's requests its turns run for, from any thread; its record follows
        (module docstring)."""

        if self.loop is None or self.loop.is_closed():
            return
        try:
            self.loop.call_soon_threadsafe(self._noted, agent_id, state, accepting_work, tuple(requests))
        except RuntimeError:  # the host's loop closed meanwhile
            return


    def detach(self, agent_id: str, *, failed: bool = False) -> Optional[concurrent.futures.Future[None]]:
        """Close this agent's session; the caller may wait on the returned future while its connection is up."""

        if self.loop is None or self.loop.is_closed():
            return None
        return asyncio.run_coroutine_threadsafe(self._close(agent_id, "failed" if failed else "exited"), self.loop)

    async def stop(self) -> None:
        """On the host's loop, when the process ends: close every session and stop the upkeep."""

        self._stopping = True
        try:
            for agent_id in list(self.agents):
                await self._close(agent_id, "exited")
            if self._work_outbox is not None:
                await self._work_outbox.wait_in_flight(timeout=5.0)
        finally:
            if self.stop_event is not None:
                self.stop_event.set()
            for task in list(self._background):
                task.cancel()
            await asyncio.gather(*self._background, return_exceptions=True)
            if self._task is not None:
                await asyncio.gather(self._task, return_exceptions=True)

    # -- the host's side (on the host's loop) --------------------------------------------

    def _spawn(self, work: Callable[[], Awaitable[Any]], what: str = "host_update") -> asyncio.Task[Any]:
        assert self.loop is not None
        task = self.loop.create_task(self._supervise(what, work), name=f"agent_host_{what}")
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _supervise(self, what: str, work: Callable[[], Awaitable[Any]]) -> None:
        """Retry a failed background step; cancellation of this task still stops it."""
        assert self.stop_event is not None
        attempt = 0
        while not self.stop_event.is_set():
            try:
                await work()
                return
            except asyncio.CancelledError:
                current = asyncio.current_task()
                assert current is not None
                if current.cancelling():
                    raise
                self.logger.warning("An agent host step was interrupted; trying again. "
                                    "event=agent_host_step_interrupted runtime=%s step=%s", self.profile.runtime, what)
            except Exception as error:
                reraise_if_cancelling(
                    error,
                    logger=self.logger,
                    event="agent_host_step_cancelled_with_error",
                    context=f"runtime={self.profile.runtime} step={what}",
                )
                self.logger.exception("An agent host step failed; trying again. "
                                      "event=agent_host_step_failed runtime=%s step=%s", self.profile.runtime, what)
            delay = RETRY_SECONDS[min(attempt, len(RETRY_SECONDS) - 1)]
            attempt += 1
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass

    async def _run_startup_cleanup_with_liveness(self) -> None:
        """Keep host liveness heartbeats running while startup cleanup finishes."""

        assert self.host is not None and self.stop_event is not None
        keep_liveness = getattr(self.host, "keep_liveness", None)
        if not callable(keep_liveness):
            await self._close_earlier_sessions()
            await self._remove_earlier_records()
            return
        cleanup_done = asyncio.Event()
        liveness_stop = asyncio.Event()
        stop_event = self.stop_event

        async def _relay_stop() -> None:
            await _first_of(stop_event, cleanup_done)
            liveness_stop.set()

        relay = asyncio.create_task(_relay_stop())
        liveness_task = asyncio.create_task(keep_liveness(liveness_stop))
        try:
            await self._close_earlier_sessions()
            if not stop_event.is_set():
                await self._remove_earlier_records()
        finally:
            cleanup_done.set()
            liveness_stop.set()
            if stop_event.is_set():
                liveness_task.cancel()
            relay.cancel()
            await asyncio.gather(liveness_task, relay, return_exceptions=True)

    async def _run(self) -> None:
        assert self.host is not None and self.joined_event is not None and self.stop_event is not None
        if not await self._retrying("join", self.host.start):
            return
        await self._run_startup_cleanup_with_liveness()
        # The team's view, partition ownership tracker, and team events run as supervised steps and stop with the host.
        team_agents = self.team_agents = TeamAgents(self.host, self.team, logger=self.logger)
        team_agents.listen(self._team_changed)
        stop = self.stop_event
        if self._partition_wake is None:
            self._partition_wake = asyncio.Event()
        if hasattr(self.host, "renewal_partitions"):
            self.host.renewal_partitions = self._renewal_partitions
        if hasattr(self.host, "renewal_paused"):
            self.host.renewal_paused = self._is_renewal_paused
        if hasattr(self.host, "on_credential"):
            self.host.on_credential = self._on_credential_changed
        if getattr(self.host, "records", None) is not None and hasattr(self.host.records, "watch"):
            tracker = self.partitions = HostPartitionTracker(self.host, self.team, logger=self.logger)
            tracker.on_change(self._wake_partitions)
            self._spawn(lambda: tracker.run(stop), "partition_watch")
            self._spawn(lambda: self._partition_coordinator(stop), "partition_coordinator")
            from custom_agents._ports import TEAM_VIEW_READER_FACTORY_PORT

            reader = self.team_view_reader = TEAM_VIEW_READER_FACTORY_PORT.require().create_team_view_reader(
                self.team, logger=self.logger
            )
            self._spawn(lambda: reader.run(self.host, stop), "team_view_reader")
        self._spawn(lambda: team_agents.run(stop), "team_view")
        self._spawn(self._serve_events, "team_events")
        self._joined_at = self._host_clock()
        self.joined_event.set()
        self.logger.info("This process joined as a protocol 1 host. event=agent_host_joined runtime=%s",
                         self.profile.runtime)
        self._start_work_outbox_tasks()
        renewals = self._spawn(self._renew_sessions, "renew_sessions")
        following = self._spawn(self.host.follow_contract, "follow_contract")
        cleanup = self._spawn(self._session_cleanup, "session_cleanup")
        records = self._spawn(self._record_upkeep, "record_upkeep")
        try:
            await self.host.keep_up(self.stop_event)
        finally:
            renewals.cancel()
            following.cancel()
            cleanup.cancel()
            records.cancel()
            if self._draining is not None:
                self._draining.cancel()
            tasks = [*self._background]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _retrying(self, what: str, step: Callable[[], Awaitable[Any]]) -> bool:
        """Run ``step`` until it succeeds or the host stops; False when it stopped first."""

        assert self.stop_event is not None
        attempt = 0
        while not self.stop_event.is_set():
            try:
                await step()
                return True
            except Exception as error:  # noqa: BLE001 - logged, and tried again
                if self.host is not None and self.host.installation_contract is not None:
                    return False  # another contract: asking again cannot change it (logged by the host)
                delay = RETRY_SECONDS[min(attempt, len(RETRY_SECONDS) - 1)]
                log = self.logger.info if isinstance(error, ServiceUnavailable) else self.logger.warning
                log("A protocol 1 host step did not succeed yet; trying again. event=agent_host_retry step=%s "
                    "runtime=%s retry_in_seconds=%s error=%s", what, self.profile.runtime, delay, error)
                attempt += 1
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=delay)
                except asyncio.TimeoutError:
                    pass
        return False

    async def _serve_events(self) -> None:
        assert self.host is not None and self.host.live is not None
        if not self.event_handlers:
            return
        receiver = Receiver(self.host.identity.installation, self.team, "team", self.team, self.profile.runtime)
        await self.host.live.serve(SKILLS_EVENT_ADDRESS, receiver, self._event)

    async def _event(self, verified: VerifiedFrame) -> dict[str, Any]:
        """A team event: every agent this process runs gets it, on its own loop."""

        handler = self.event_handlers.get(verified.frame.kind)
        if handler is None:
            raise Unsupported(verified.frame.kind)
        for hosted in list(self.agents.values()):
            self._on_agent_loop(hosted, lambda agent=hosted.agent: handler(agent, verified), what=verified.frame.kind)
        return {}

    def _team_changed(self, changed: frozenset[str]) -> None:
        """On the host's loop: every attached agent's directory takes the view, and hears who left for good.

        Each agent gets the whole view as a plain callback on its own loop, in the order the
        views were read, so a later view always wins (``custom_agents.team_directory``). An
        agent in ``changed`` that is not live and left for good (``TeamAgents.left_for_good``,
        heard once, possibly after it left) is handed to each other agent as a task of its
        own, which never touches the directory. The reader tells each exit once, so nothing
        here remembers which were handed on; exits from before the process started are not
        told, and each agent checks its own waiting work against them (``report_restored_work``).
        """

        from custom_agents.team_directory import agent_exited, sync_directory

        team_agents = self.team_agents
        assert team_agents is not None
        view = team_agents.live()
        left = [(departed, team_agents.departure_reason(agent_id) or "")
                for agent_id in sorted(changed)
                if agent_id not in view and team_agents.left_for_good(agent_id)
                and (departed := team_agents.departed_agent(agent_id)) is not None]
        for hosted in list(self.agents.values()):
            self._call_on_agent_loop(hosted, lambda agent=hosted.agent: sync_directory(agent, view),
                                     what="team_directory")
            for departed, reason in left:
                if departed.agent != str(hosted.agent.id):
                    self._on_agent_loop(hosted, lambda agent=hosted.agent, departed=departed, reason=reason:
                                        agent_exited(agent, departed, reason), what="team_exit")

    def _sync_directory(self, hosted: _HostedAgent) -> None:
        """A newly attached agent gets the whole current view."""

        from custom_agents.team_directory import sync_directory

        if self.team_agents is None or not self.team_agents.ready.is_set():
            return  # the view's first reading tells every attached agent
        live = self.team_agents.live()
        self._call_on_agent_loop(hosted, lambda: sync_directory(hosted.agent, live), what="team_directory")

    async def view_read(self) -> Optional[TeamAgents]:
        """The team's view once this process has read it; None when the host stops first or never joins.

        Callable from any agent's loop: it waits on the host's loop. Cancelling the caller
        cancels the wait there too (``run_coroutine_threadsafe`` passes it on).
        """

        if self.loop is None or self.loop.is_closed():
            return None

        async def wait() -> Optional[TeamAgents]:
            assert self.joined_event is not None and self.stop_event is not None
            await _first_of(self.joined_event, self.drain_started_event, self.stop_event)
            team_agents = self.team_agents
            if not self.joined_event.is_set() or self.stop_event.is_set() or team_agents is None:
                return None  # a process on another contract that never joined, or the host stopped
            await _first_of(team_agents.ready, self.stop_event)
            return None if self.stop_event.is_set() else team_agents

        return await self.run_on_host_loop(wait())

    @property
    def last_host_record_at(self) -> Optional[datetime]:
        """Timestamp of the newest verified ``UA1_HOSTS`` liveness record written by this host (C26)."""

        msg_host = self.host
        if msg_host is None:
            return None
        raw = getattr(msg_host, "last_host_record_at", None)
        return raw if isinstance(raw, datetime) else None

    def _arm_hosted_reconnect_barriers(self) -> None:
        """Arm every hosted agent's reconnect control-queue barrier on NATS reconnect (A4, C02)."""

        from custom_agents.protocol1_reconnect_barrier import get_reconnect_barrier

        for hosted in tuple(self.agents.values()):
            barrier = get_reconnect_barrier(hosted.agent, create=False)
            if barrier is not None:
                barrier.arm_on_reconnect(reason="nats_reconnected")

    @property
    def is_connected(self) -> bool:
        """Whether this host's NATS connection is currently connected."""

        msg_host = self.host
        if msg_host is None:
            return False
        nc = getattr(msg_host, "nc", None)
        if nc is None:
            return False
        return bool(getattr(nc, "is_connected", False))

    def _call_on_agent_loop(self, hosted: _HostedAgent, function: Callable[[], Any], *, what: str) -> None:
        """Run ``function`` on the agent's own loop as a plain callback: callbacks run in the order they are handed."""

        agent_loop = hosted.agent.turn_execution.runtime_loop

        def call() -> None:
            try:
                function()
            except Exception:
                self.logger.exception("An agent could not take a team update. event=agent_host_agent_update_failed "
                                      "runtime=%s agent=%s what=%s", self.profile.runtime, hosted.agent.id, what)

        if agent_loop is None or agent_loop is asyncio.get_running_loop():
            call()
        elif not agent_loop.is_closed():
            try:
                agent_loop.call_soon_threadsafe(call)
            except RuntimeError:  # its loop closed meanwhile: the agent has gone
                pass

    def _on_agent_loop(self, hosted: _HostedAgent, work: Callable[[], Awaitable[Any]], *, what: str) -> None:
        agent_loop = hosted.agent.turn_execution.runtime_loop

        def done(future: Any) -> None:
            if not future.cancelled() and future.exception() is not None:
                self.logger.error("An agent could not take a team update. event=agent_host_agent_update_failed "
                                  "runtime=%s agent=%s what=%s", self.profile.runtime, hosted.agent.id, what,
                                  exc_info=future.exception())

        if agent_loop is None or agent_loop is asyncio.get_running_loop():
            task = asyncio.get_running_loop().create_task(work())
            task.add_done_callback(done)
        elif not agent_loop.is_closed():
            asyncio.run_coroutine_threadsafe(work(), agent_loop).add_done_callback(done)

    # -- asking other agents (from an agent's own loop) ---------------------------------

    def _agent_audience(self, agent_id: str) -> dict[str, str]:
        assert self.host is not None
        return {"installation": self.host.identity.installation, "team": self.team, "target": "agent", "id": agent_id}

    async def run_on_host_loop(self, coroutine: Awaitable[Any]) -> Any:
        assert self.loop is not None
        if asyncio.get_running_loop() is self.loop:
            return await coroutine
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coroutine, self.loop))  # type: ignore[arg-type]

    def trust_state(self) -> Optional[tuple[Any, Any]]:
        """This process host's ``TrustStore`` and lock once started, or ``None``."""

        return self.host.trust_state() if self.host is not None else None

    async def fetch_token_issuer(self, token: Any) -> bool:
        """Fetch an authority token's issuer certificate on this process's host loop (safe from any worker thread)."""

        if self.host is None or self.loop is None or self.loop.is_closed():
            return False
        result = await self.run_on_host_loop(self.host.fetch_token_issuer(token))
        return bool(result)

    def cannot_ask(self, sender_agent: str) -> Optional[AskBlocked]:
        """Why this process cannot sign a request for ``sender_agent`` now, or None (``agent_requests.cannot_ask``).

        Read from any thread: it only reads the host's state. Waiting for the join or for the
        agent's session clears by itself; a process on another contract never joins or opens
        a session again, and a type no certificate can carry never gets one (module docstring).
        """

        if self._draining is not None or (self.host is not None and self.host.installation_contract is not None):
            return AskBlocked("this process runs another message contract than its installation and is draining",
                              clears=False)
        if self.host is None or self.host.live is None or self.joined_event is None or not self.joined_event.is_set():
            return AskBlocked("this process has not joined the team's messaging yet", clears=True)
        sender = self.agents.get(sender_agent)
        if sender is None:
            return AskBlocked(f"agent {sender_agent} is not attached to this process's host yet", clears=True)
        if sender.session is None:
            if sender.refusal is not None and sender.refusal.code == TYPE_NOT_CERTIFIABLE_CODE:
                return AskBlocked(f"agent {sender_agent} cannot have a session: {sender.refusal.message}",
                                  clears=False)
            return AskBlocked(f"agent {sender_agent} has no session yet", clears=True)
        return None

    async def agents_without_session(self) -> list[SessionlessAgent]:
        """The agents the team's live hosts list as running without a session (their records' components).

        Read on the host's loop, where the team's view is kept (``TeamAgents.host_components``);
        callable from any loop. Empty before the view is read.
        """

        async def read() -> list[SessionlessAgent]:
            if self.team_agents is None:
                return []
            return [SessionlessAgent(item.host, item.component, str(item.code), WITHOUT_SESSION_REASONS[str(item.code)])
                    for item in self.team_agents.host_components() if item.code in WITHOUT_SESSION_REASONS]

        return await self.run_on_host_loop(read())

    def _sender_session(self, sender_agent: str) -> None:
        blocked = self.cannot_ask(sender_agent)
        if blocked is not None:
            raise AgentUnreachable(blocked.reason, clears=blocked.clears)

    async def ask(self, kind: str, body: Mapping[str, Any], target_agent: str, *, sender_agent: str,
                  timeout: Optional[float] = None) -> dict[str, Any]:
        """A request to another agent, signed as ``sender_agent``; the reply's body.

        Raises ``AgentUnreachable`` when this process cannot send yet, and the live host's
        ``ServiceUnavailable`` (nobody answered) or ``RequestRefused``.
        """

        self._sender_session(sender_agent)
        assert self.host is not None and self.host.live is not None
        reply = await self.run_on_host_loop(self.host.live.request(kind, body, self._agent_audience(target_agent),
                                                                team=self.team, agent=sender_agent, timeout=timeout))
        return wire_dump(reply.require_body(WireModel))

    async def ask_scheduler(self, kind: str, body: Mapping[str, Any], *, sender_agent: str,
                            timeout: Optional[float] = None) -> dict[str, Any]:
        """A request to the team services' scheduler (``svc.scheduler``), signed as ``sender_agent``.

        Raises ``AgentUnreachable`` when this process cannot send yet, and the live host's
        ``ServiceUnavailable`` or ``RequestRefused``.
        """

        self._sender_session(sender_agent)
        assert self.host is not None and self.host.live is not None
        reply = await self.run_on_host_loop(self.host.live.request(kind, body, self._audience(),
                                                                team=self.team, agent=sender_agent, timeout=timeout))
        typed = reply.require_body(WireModel)
        dumped = wire_dump(typed)
        if wire_optional(getattr(typed, "authority", None)) is not None:
            # Preserve the exact received signed authority document so signature verification
            # tolerates unknown optional fields added by a newer minor contract version.
            return {**dumped, "authority": reply.signed_body_member("authority")}
        return dumped

    async def ask_team(
        self,
        kind: str,
        body: Mapping[str, Any],
        *,
        sender_agent: str,
        authority: Optional[Mapping[str, Any]] = None,
        timeout: Optional[float] = None,
    ) -> dict[str, Any]:
        """A request to the team services (``svc.team``), signed as ``sender_agent``, with optional ``authority``."""

        self._sender_session(sender_agent)
        assert self.host is not None and self.host.live is not None
        reply = await self.run_on_host_loop(
            self.host.live.request(
                kind,
                body,
                self._audience(),
                team=self.team,
                agent=sender_agent,
                authority=authority,
                timeout=timeout,
            )
        )
        return wire_dump(reply.require_body(WireModel))

    async def blob_store_handle(self) -> Any:
        """Return the ``OBJ_UA1_BLOBS`` handle once this process host has joined."""

        from custom_transport.protocol1.blobs import blob_store_handle

        if self.host is None or self.host.nc is None:
            raise AgentUnreachable("this process's message host has no NATS connection yet", clears=True)
        return blob_store_handle(self.host.nc)

    async def register_blob(self, body: Mapping[str, Any], *, timeout: Optional[float] = None) -> dict[str, Any]:
        """Send a host-authenticated ``blobs.register`` request to ``svc.team``."""

        if self.host is None or self.host.live is None or self.joined_event is None or not self.joined_event.is_set():
            raise AgentUnreachable("this process has not joined the team's messaging yet", clears=True)
        reply = await self.run_on_host_loop(
            self.host.live.request("blobs.register", body, self._audience(), team=self.team, timeout=timeout)
        )
        return wire_dump(reply.require_body(WireModel))

    async def announce(self, kind: str, body: Mapping[str, Any], *, sender_agent: str) -> None:
        """A team event, signed as ``sender_agent``."""

        self._sender_session(sender_agent)
        assert self.host is not None and self.host.live is not None
        audience = {"installation": self.host.identity.installation, "team": self.team, "target": "team",
                    "id": self.team}
        await self.run_on_host_loop(self.host.live.publish(kind, body, audience, team=self.team, agent=sender_agent))

    def _audience(self) -> dict[str, str]:
        assert self.host is not None
        return {"installation": self.host.identity.installation, "team": self.team, "target": "team_services",
                "id": self.team}

    async def _request(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        assert self.host is not None and self.host.live is not None
        reply = await self.host.live.request(
            kind,
            body,
            self._audience(),
            team=self.team,
            post_rotation_grace_seconds=SESSION_RPC_POST_ROTATION_GRACE_SECONDS,
        )
        return wire_dump(reply.require_body(WireModel))

    async def _own_placement_starts(self, now: datetime) -> Optional[dict[str, str]]:
        """Map ``agent_id -> placed_at`` for verified placements currently held by this host, or ``None`` if unavailable."""

        assert self.host is not None and self.host.records is not None
        read_report = getattr(self.host.records, "read_report", None)
        if not callable(read_report):
            return None
        prefix = f"{self.team}."
        try:
            placement_keys = await self.host.records.keys("placement", prefix, team=self.team)
        except Exception:
            self.logger.debug(
                "Could not list placements before stale-session cleanup; closing all prior sessions. "
                "event=agent_host_placement_listing_failed runtime=%s",
                self.profile.runtime,
                exc_info=True,
            )
            return None
        placed: dict[str, str] = {}
        for pkey in placement_keys:
            if pkey.count(".") != 1:
                continue
            try:
                stored = await read_report("placement", pkey, now=now)
            except FrameRefused:
                continue
            except Exception:
                self.logger.debug(
                    "Could not read a placement before stale-session cleanup; closing all prior sessions. "
                    "event=agent_host_placement_read_failed runtime=%s key=%s",
                    self.profile.runtime,
                    pkey,
                    exc_info=True,
                )
                return None
            if stored is None:
                continue
            body = stored.record.body
            if getattr(body, "host", None) == self.profile.runtime:
                placed[str(body.agent)] = str(body.placed_at)
        return placed

    async def _close_earlier_sessions(self) -> None:
        """Find earlier sessions by their verified records, never a placement's mutable KV revision."""
        assert self.host is not None and self.host.records is not None and self.host.live is not None
        prefix = f"session.{self.host.identity.installation}.{self.team}."
        self._cleanup_needed = False
        try:
            keys = await self.host.records.keys("agent_session", prefix)
        except Exception:
            self._cleanup_needed = True
            self.logger.exception("Earlier sessions could not be listed; trying again during upkeep. "
                                  "event=agent_host_session_listing_failed runtime=%s", self.profile.runtime)
            return
        own_placements = await self._own_placement_starts(self.host.clock())
        for key in keys:
            if self.stop_event is not None and self.stop_event.is_set():
                return
            try:
                await self._close_earlier_session(key, own_placements=own_placements)
            except FrameRefused as refused:
                self.logger.warning("A stored session does not verify and counts as absent. "
                                    "event=agent_host_record_refused runtime=%s record=agent_session key=%s code=%s at=%s",
                                    self.profile.runtime, key, refused.code, refused.at)
            except Exception:
                self._cleanup_needed = True
                self.logger.exception("An earlier session could not be read; trying again during upkeep. "
                                      "event=agent_host_stale_session_close_failed runtime=%s key=%s",
                                      self.profile.runtime, key)

    async def _close_earlier_session(
        self,
        key: str,
        *,
        own_placements: Optional[dict[str, str]] = None,
    ) -> None:
        assert self.host is not None and self.host.records is not None and self.host.live is not None
        now = self.host.clock()
        session_id = key.rsplit(".", 1)[-1]
        existing = self.host.live.trust.store.agent_session(self.host.identity.installation, self.team, session_id)
        existing_ends_at = getattr(existing, "ends_at", None)
        if not (isinstance(existing_ends_at, datetime) and existing_ends_at <= now):
            await self.host.records.take_trust_record("agent_session", key, now=now)
        session = self.host.live.trust.store.agent_session(self.host.identity.installation, self.team, session_id)
        if session is None or session.runtime != self.profile.runtime:
            return
        hosted = self.agents.get(session.agent)
        if hosted is not None:
            if hosted.session == session.session:
                # A stable agent ID keeps its current session open while closing any older session.
                return
            if hosted.session is None:
                # An opening can already be stored before its reply fills hosted.session;
                # re-arm cleanup so any genuinely older session for this agent is closed on upkeep (F8).
                self._cleanup_needed = True
                return
        ends_at = getattr(session, "ends_at", None)
        started_at = getattr(session, "started_at", None)
        if (
            own_placements is not None
            and isinstance(ends_at, datetime)
            and ends_at <= now
            and (
                not isinstance(started_at, datetime)
                or own_placements.get(session.agent) != format_timestamp(started_at)
            )
        ):
            # Already ended and no matching placement remains on this host; skip redundant close RPC.
            return
        # Close still-open prior sessions, or ended sessions whose placement removal previously failed.
        self._pending_closes[session.session] = (session.agent, "failed")
        await self._try_close(session.session)

    async def _try_close(self, session: str) -> None:
        pending = self._pending_closes.get(session)
        if pending is None:
            return
        agent_id, reason = pending
        try:
            reply = await self._request("sessions.close", {"request_id": f"close-{session}"[:128],
                                                          "session": session, "reason": reason})
            outcome = reply.get("outcome")
            if outcome not in {"ok", "not_found"}:
                raise RuntimeError(f"Session close was refused: {outcome}")
        except Exception:
            self.logger.warning("An agent session could not be closed; upkeep will try again. "
                                "event=agent_host_session_close_failed runtime=%s agent=%s session=%s",
                                self.profile.runtime, agent_id, session, exc_info=True)
            return
        self._pending_closes.pop(session, None)
        self.logger.info("An agent session close finished. event=agent_host_session_closed "
                         "runtime=%s agent=%s session=%s outcome=%s", self.profile.runtime, agent_id, session, outcome)

    async def _session_cleanup(self) -> None:
        assert self.stop_event is not None
        wake = self._cleanup_wake
        while not self.stop_event.is_set():
            if wake is not None:
                wake.clear()
            if self._cleanup_needed:
                await self._close_earlier_sessions()
            for session in list(self._pending_closes):
                await self._try_close(session)
            if self.stop_event.is_set():
                break
            if wake is not None and wake.is_set():
                continue
            try:
                if wake is not None:
                    await asyncio.wait_for(
                        _first_of(self.stop_event, wake),
                        timeout=SESSION_CLEANUP_SECONDS,
                    )
                else:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=SESSION_CLEANUP_SECONDS)
            except asyncio.TimeoutError:
                pass

    @staticmethod
    def _settle_identity(hosted: _HostedAgent) -> None:
        fut = hosted.identity_settled
        if fut is not None and not fut.done():
            fut.set_result(None)

    async def _open(self, hosted: _HostedAgent) -> None:
        assert self.joined_event is not None and self.host is not None
        agent_id = str(hosted.agent.id)
        if hosted.left is not None and hosted.left.is_set():
            self._settle_identity(hosted)
            return  # A supervised retry must never reattach an agent that left.
        if agent_id in self.agents and self.agents[agent_id] is not hosted:
            self._settle_identity(hosted)
            self.logger.debug("The agent is attached already; its session is kept or being opened. runtime=%s agent=%s",
                              self.profile.runtime, agent_id)
            return
        if hosted.left is None:
            hosted.left = asyncio.Event()
        self._clear_departed_agent_id(agent_id)
        self.agents[agent_id] = hosted
        if self._draining is None:
            waits = [asyncio.ensure_future(self.joined_event.wait()), asyncio.ensure_future(self.drain_started_event.wait())]
            try:
                await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for wait in waits:
                    wait.cancel()
        if self._draining is not None:
            # The process runs another contract: no new agent gets a session here (module docstring).
            self._settle_identity(hosted)
            await self._drain_one(hosted)
            return
        self._sync_directory(hosted)
        await self._hold_session(hosted)

    async def _release_unserved_session(self, hosted: _HostedAgent) -> None:
        """Close a session that opened before its partition credential was ready, keeping the agent attached (C11)."""

        assert self.host is not None
        session = hosted.session
        agent_id = str(hosted.agent.id)
        hosted.session = None
        if self.host.live is not None:
            self.host.live.identity = self.host.live.identity.without_session(agent_id)
        if session is None or session in hosted.closed_sessions:
            return
        if session not in hosted.closing_sessions:
            self._pending_closes[session] = (agent_id, "failed")
            hosted.closing_sessions.add(session)
        await self._try_close(session)
        if session not in self._pending_closes:
            hosted.closed_sessions.add(session)

    async def _hold_session(self, hosted: _HostedAgent) -> None:
        """Open the agent's session, asking again until it opens, the agent leaves or the host stops; then serve it."""

        assert self.host is not None
        if hosted.opening:
            return
        hosted.opening = True
        try:
            retry_delay = self.refused_retry_seconds[0]
            cred_failures = 0
            while self._attached(hosted):
                opened = await self._open_session(hosted)
                agent_id = str(hosted.agent.id)
                if not opened:
                    return
                if self._cleanup_needed and self._cleanup_wake is not None:
                    self._cleanup_wake.set()
                if self.agents.get(agent_id) is not hosted:  # the agent left while its session was opening
                    await self._close(agent_id, hosted.close_reason or "exited", hosted=hosted)
                    return
                cred_failure = await self._ensure_partition_credential_for_agent(hosted)
                if cred_failure is not None:
                    if self.agents.get(agent_id) is not hosted:
                        await self._close(agent_id, hosted.close_reason or "exited", hosted=hosted)
                        return
                    if not self._attached(hosted):
                        await self._release_unserved_session(hosted)
                        return
                    code, message, allow_immediate_retry = cred_failure
                    if allow_immediate_retry and cred_failures == 0:
                        wait_delay = 0.0
                    else:
                        if cred_failures > 0:
                            retry_delay = min(retry_delay * 2, self.refused_retry_seconds[1])
                        wait_delay = retry_delay
                    cred_failures += 1
                    self._refused(hosted, code, message, retry_in=wait_delay)
                    await self._release_unserved_session(hosted)
                    if wait_delay > 0.0:
                        await self._pause(hosted, wait_delay)
                    continue
                assert self.host.live is not None
                if hosted.subscription is None:
                    receiver = Receiver(self.host.identity.installation, self.team, "agent", agent_id, self.profile.runtime)
                    hosted.subscription = await self.host.live.serve(AGENT_ADDRESS, receiver, self._handler_for(hosted),
                                                                     agent=agent_id)
                if self.agents.get(agent_id) is not hosted:
                    # Detach may have completed while serve was subscribing. Close that new
                    # subscription too and never publish a record after the removal.
                    await self._close(agent_id, hosted.close_reason or "exited", hosted=hosted)
                    return
                hosted.written = None  # its record names the session it holds now
                await self._write_record(hosted)
                self._start_work_bridge(hosted)
                return
        finally:
            hosted.opening = False

    async def _refresh_partition_record_from_kv(self, partition: int) -> Optional[OwnedPartition]:
        """Actively read and verify ``partition``'s ownership record from ``UA1_PLACEMENT`` into ``self.partitions`` (F1, F3)."""

        host = self.host
        tracker = self.partitions
        if host is None or tracker is None:
            return None
        records = getattr(host, "records", None)
        raw_fn = getattr(records, "raw", None)
        if not callable(raw_fn):
            return tracker.partition_record(partition)
        key = partition_owner_key(self.team, partition, tracker.partition_count_snapshot)
        try:
            stored = await raw_fn("partition_owner", key)
            raw_bytes = None if stored is None else stored[1]
            await tracker.apply_event(key, raw_bytes)
        except Exception:
            self.logger.debug(
                "Could not refresh partition_owner record from KV; relying on watch. "
                "event=agent_host_partition_record_refresh_failed runtime=%s partition=%s",
                self.profile.runtime,
                partition,
                exc_info=True,
            )
        return tracker.partition_record(partition)

    def _partition_credential_ready(self, part: int) -> bool:
        """Whether ``part`` is owned and active on the host's already-rotated NATS credential (F1)."""

        host = self.host
        tracker = self.partitions
        if host is None or tracker is None:
            return True
        return (
            part in tracker.usable_partitions
            and part in frozenset(getattr(host, "credential_partitions", frozenset()))
        )

    async def _ensure_partition_credential_for_agent(
        self,
        hosted: _HostedAgent,
    ) -> Optional[tuple[str, str, bool]]:
        """Wait for the host's rotated NATS JWT to include this agent's partition before serving it (F1, C11, C13).

        Returns ``None`` when the credential is ready, or ``(refusal_code, message, allow_immediate_retry)``
        when waiting cannot succeed.
        """

        host = self.host
        tracker = self.partitions
        if host is None or tracker is None or not getattr(host, "credentials_issued", False):
            return None
        assert self.stop_event is not None
        agent_id = str(hosted.agent.id)
        part = agent_partition(self.team, agent_id, tracker.partition_count_snapshot)
        if self._partition_credential_ready(part):
            return None
        if self._credential_changed is None:
            self._credential_changed = asyncio.Event()

        while self._attached(hosted):
            if self._partition_credential_ready(part):
                return None
            if part in tracker.rejected_partitions:
                self.logger.warning(
                    "Partition %s was rejected as credential_too_large after sessions.open; "
                    "not subscribing or writing UA1_AGENTS for this agent. "
                    "event=agent_host_partition_credential_rejected_for_session runtime=%s agent=%s partition=%s",
                    part,
                    self.profile.runtime,
                    agent_id,
                    part,
                )
                return (
                    PARTITION_CREDENTIAL_UNAVAILABLE_CODE,
                    f"Partition {part} did not fit this host's NATS credential.",
                    False,
                )
            record = tracker.partition_record(part)
            if record is None or record.state != OWNED or record.host != self.profile.runtime:
                record = await self._refresh_partition_record_from_kv(part)
            if record is not None and record.state == OWNED and record.host != self.profile.runtime:
                self.logger.warning(
                    "Partition %s became owned by another host before this host's NATS credential rotated; "
                    "closing the unserved session and retrying. "
                    "event=agent_host_partition_owner_changed_before_credential "
                    "runtime=%s agent=%s partition=%s owner_host=%s",
                    part,
                    self.profile.runtime,
                    agent_id,
                    part,
                    record.host,
                )
                return (
                    REFUSAL_CODES["partition_not_owned"],
                    f"Partition {part} is now owned by host {record.host}.",
                    True,
                )
            if self._partition_wake is not None:
                self._partition_wake.set()
            self._credential_changed.clear()
            if self._partition_credential_ready(part):
                return None
            waiters: list[asyncio.Event] = [self._credential_changed, self.stop_event, self.drain_started_event]
            if hosted.left is not None:
                waiters.append(hosted.left)
            try:
                await asyncio.wait_for(_first_of(*waiters), timeout=0.25)
            except asyncio.TimeoutError:
                pass
        return (PARTITION_CREDENTIAL_UNAVAILABLE_CODE, "Host stopped or agent detached before credential rotated.", False)

    def _attached(self, hosted: _HostedAgent) -> bool:
        """Whether to keep asking for the agent's session: it is attached, the host runs and does not drain."""

        assert self.stop_event is not None
        return self.agents.get(str(hosted.agent.id)) is hosted and not self.stop_event.is_set() and self._draining is None

    async def _open_session(self, hosted: _HostedAgent) -> bool:
        """Ask for a session until one opens (True), or the agent leaves, the host stops or no certificate can name it."""

        assert self.host is not None
        refusals = unanswered = 0
        delay = self.refused_retry_seconds[0]
        try:
            while self._attached(hosted):
                agent_id = str(hosted.agent.id)
                if not AGENT_TYPE_PATTERN.fullmatch(hosted.agent_type):
                    self._refused(hosted, TYPE_NOT_CERTIFIABLE_CODE,
                                  f"Its type's name is longer than {AGENT_TYPE.cap} characters or has characters other than "
                                  "letters, digits, '-' and '_', so no host certificate can name it.", retry_in=None)
                    return False
                signed_with = self.host.identity.certificate
                try:
                    body = await self._request("sessions.open", {
                        "request_id": f"open-{agent_id}-{hosted.openings + 1}", "agent": agent_id,
                        "agent_type": hosted.agent_type, "definition_sha256": hosted.definition})
                except Exception as error:  # noqa: BLE001 - not answered yet (the gap at start): logged, and asked again
                    delay = RETRY_SECONDS[min(unanswered, len(RETRY_SECONDS) - 1)]
                    log = self.logger.info if isinstance(error, ServiceUnavailable) else self.logger.warning
                    log("A protocol 1 host step did not succeed yet; trying again. event=agent_host_retry step=session "
                        "runtime=%s agent=%s retry_in_seconds=%s error=%s", self.profile.runtime, agent_id, delay, error)
                    unanswered += 1
                    await self._pause(hosted, delay)
                    continue
                unanswered = 0
                hosted.openings += 1  # answered: the next opening is another request
                if body["outcome"] == "ok":
                    self._take_session(hosted, body["session"], refusals)
                    self._settle_identity(hosted)
                    return True
                if body.get("outcome") == "partition_not_owned":
                    if await self._recover_lost_partition_agent_id(hosted, body):
                        self._settle_identity(hosted)
                        refusals = 0
                        delay = self.refused_retry_seconds[0]
                        continue
                else:
                    self._settle_identity(hosted)
                refusal = await self._refusal(hosted, body, signed_with.agent_types)
                if refusal is None:
                    continue  # joined again for its type: open at once
                refusals += 1
                if refusals > 1:
                    delay = min(delay * 2, self.refused_retry_seconds[1])
                wait_delay = delay
                if (
                    body.get("outcome") == "partition_not_owned"
                    and hosted.identity_settled is not None
                    and not hosted.identity_settled.done()
                ):
                    wait_delay = min(delay, 0.25)
                self._refused(hosted, *refusal, retry_in=wait_delay)
                await self._pause(hosted, wait_delay)
            return False
        finally:
            self._settle_identity(hosted)

    @staticmethod
    def _can_rename_in_place(hosted: _HostedAgent) -> bool:
        """Whether ``hosted.agent`` has not yet built ID-keyed runtime state or loaded tasks (C09)."""

        agent = hosted.agent
        if getattr(agent, "_runtime_identity_frozen", False) or agent.protocol1.worker_ready:
            return False
        task_manager = getattr(agent, "task_manager", None)
        task_state = getattr(task_manager, "task_state", None)
        tasks = getattr(task_state, "tasks", None)
        return not bool(tasks)

    async def _adopt_agent_id_on_loop(self, hosted: _HostedAgent, new_agent_id: str) -> None:
        """Apply ``adopt_agent_id`` (or assign ``agent.id``) on the agent's own event loop when distinct (F3)."""

        def _apply() -> None:
            if not self._can_rename_in_place(hosted):
                raise RuntimeError("Agent runtime identity froze before in-place adoption could run")
            adopt = getattr(hosted.agent, "adopt_agent_id", None)
            if callable(adopt):
                adopt(new_agent_id)
            else:
                hosted.agent.id = new_agent_id

        agent_loop = hosted.agent.turn_execution.runtime_loop
        if agent_loop is None or agent_loop is asyncio.get_running_loop() or agent_loop.is_closed():
            _apply()
            return

        async def _run() -> None:
            _apply()

        await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_run(), agent_loop))

    def _rebind_reassigned_agent_bridge(self, hosted: _HostedAgent, new_id: str) -> None:
        if hosted.work_task is not None:
            return
        if hosted.rebuild_work_bridge is not None:
            rebuilt = hosted.rebuild_work_bridge()
            hosted.work_bridge = rebuilt
            hosted.agent.protocol1.work_bridge = rebuilt
        elif hosted.work_bridge is not None and hasattr(hosted.work_bridge, "agent_id"):
            hosted.work_bridge.agent_id = new_id

    def _try_begin_in_place_rename(
        self,
        hosted: _HostedAgent,
        *,
        old_id: str,
        part: int,
        owner_host: str,
    ) -> bool:
        """Atomically check ``_can_rename_in_place`` and mark ``_runtime_identity_renaming`` under ``identity_lock`` (F3)."""

        with hosted.identity_lock:
            if not self._can_rename_in_place(hosted):
                skip_key = (old_id, part, owner_host)
                if hosted.skipped_lost_rename_key != skip_key:
                    hosted.skipped_lost_rename_key = skip_key
                    self.logger.warning(
                        "Skipping in-place stable agent ID reassignment because runtime state or tasks are already "
                        "loaded under the current ID; restart the agent process so startup recovery reassigns it. "
                        "event=agent_host_lost_partition_rename_skipped_after_startup runtime=%s agent=%s "
                        "partition=%s owner_host=%s",
                        self.profile.runtime,
                        old_id,
                        part,
                        owner_host,
                    )
                return False
            try:
                setattr(hosted.agent, "_runtime_identity_renaming", True)
            except (AttributeError, TypeError):
                pass
            return True

    def _end_in_place_rename(self, hosted: _HostedAgent) -> None:
        with hosted.identity_lock:
            try:
                setattr(hosted.agent, "_runtime_identity_renaming", False)
            except (AttributeError, TypeError):
                pass

    async def _recover_lost_partition_agent_id(
        self,
        hosted: _HostedAgent,
        body: Mapping[str, Any],
    ) -> bool:
        """Reassign a configured stable agent ID whose kept unowned partition was claimed by another host (C07, C09, F3)."""

        tracker = self.partitions
        if tracker is None or not tracker.usable_partitions or not self._attached(hosted):
            return False
        old_id = str(hosted.agent.id)
        raw_part = body.get("partition")
        part = (
            int(raw_part)
            if type(raw_part) is int
            else agent_partition(self.team, old_id, tracker.partition_count_snapshot)
        )
        record = tracker.partition_record(part)
        if record is None or record.state != OWNED or record.host == self.profile.runtime:
            # Refresh directly from UA1_PLACEMENT so KV watch lag never delays lost-claim detection (F3).
            record = await self._refresh_partition_record_from_kv(part)
        if record is None or record.state != OWNED or record.host == self.profile.runtime:
            return False
        from custom_agents.stable_agent_identity import resolve_stable_agent_id, stable_identity_slot

        if stable_identity_slot(hosted.agent, host_runtime=self.profile.runtime) is None:
            return False
        if not self._try_begin_in_place_rename(hosted, old_id=old_id, part=part, owner_host=str(record.host)):
            return False
        try:
            try:
                resolution = await resolve_stable_agent_id(hosted.agent, self, wait_timeout=0.0, logger=self.logger)
            except Exception:
                self.logger.warning(
                    "Could not reassign a stable agent ID after losing its unowned partition claim; retrying open. "
                    "event=agent_host_lost_partition_reassign_failed runtime=%s agent=%s partition=%s owner_host=%s",
                    self.profile.runtime,
                    old_id,
                    part,
                    record.host,
                    exc_info=True,
                )
                return False
            if resolution is None or resolution.action != "reassigned":
                return False
            new_id = str(resolution.agent_id)
            if not new_id or new_id == old_id:
                return False
            return await self._apply_reassigned_agent_id(
                hosted,
                old_id=old_id,
                new_id=new_id,
                lost_partition=part,
                new_partition=resolution.partition,
                owner_host=str(record.host),
            )
        finally:
            self._end_in_place_rename(hosted)

    async def _apply_reassigned_agent_id(
        self,
        hosted: _HostedAgent,
        *,
        old_id: str,
        new_id: str,
        lost_partition: int,
        new_partition: Optional[int],
        owner_host: str,
    ) -> bool:
        """Adopt ``new_id`` on the agent loop, re-key ``self.agents``, and rebind any unstarted work bridge (C07, C09)."""

        hosted.adopting_new_id = new_id
        try:
            await self._adopt_agent_id_on_loop(hosted, new_id)
        except Exception:
            self.logger.warning(
                "Adopting reassigned stable agent ID failed; keeping existing session retry loop. "
                "event=agent_host_lost_partition_adopt_failed runtime=%s old_agent=%s new_agent=%s "
                "lost_partition=%s owner_host=%s",
                self.profile.runtime,
                old_id,
                new_id,
                lost_partition,
                owner_host,
                exc_info=True,
            )
            return False
        finally:
            hosted.adopting_new_id = None
        if (hosted.left is not None and hosted.left.is_set()) or self.agents.get(old_id) is not hosted:
            return False
        self.agents.pop(old_id, None)
        self.agents[new_id] = hosted
        self._record_departed_agent_id(old_id)
        self._clear_departed_agent_id(new_id)
        hosted.display_name = str(getattr(hosted.agent, "name", "") or "")[:80]
        self._rebind_reassigned_agent_bridge(hosted, new_id)
        hosted.openings = 0
        if hosted.refusal is not None:
            hosted.refusal = None
            self._components_changed()
        self.logger.warning(
            "Reassigned a stable agent ID after another host claimed its unowned partition; retrying sessions.open. "
            "event=agent_host_lost_partition_id_reassigned runtime=%s old_agent=%s new_agent=%s "
            "lost_partition=%s new_partition=%s owner_host=%s",
            self.profile.runtime,
            old_id,
            new_id,
            lost_partition,
            new_partition if new_partition is not None else "-",
            owner_host,
        )
        return True

    def _take_session(self, hosted: _HostedAgent, session: dict[str, Any], refusals: int) -> None:
        assert self.host is not None and self.host.live is not None
        agent_id = str(hosted.agent.id)
        self.host.live.trust.add(json.dumps(session).encode(), now=self.host.clock())
        hosted.session = str(session["body"]["session"])
        session_record = self.host.live.trust.agent_session(
            self.host.live.identity.installation,
            self.team,
            hosted.session,
        )
        self.host.live.identity = self.host.live.identity.with_session(
            agent_id,
            hosted.session,
            record=session_record,
        )
        bridge = hosted.agent.protocol1.work_bridge
        outbox = getattr(bridge, "_outbox", None)
        if outbox is not None and callable(getattr(outbox, "notify_identity_renewed", None)):
            outbox.notify_identity_renewed()
        elif outbox is not None and callable(getattr(outbox, "signal_wakeup", None)):
            outbox.signal_wakeup()
        if hosted.refusal is not None:
            hosted.refusal = None
            self._components_changed()
        self.logger.info("An agent has its protocol 1 session. event=agent_host_session_opened runtime=%s agent=%s "
                         "agent_type=%s session=%s refusals_before=%s", self.profile.runtime, agent_id, hosted.agent_type,
                         hosted.session, refusals)

    async def _refusal(self, hosted: _HostedAgent, body: dict[str, Any],
                       certified: frozenset[str]) -> Optional[tuple[str, str]]:
        """The refusal's code and message; None when the host joined again for the agent's type, to open at once.

        ``certified`` are the types of the certificate the refused request was signed with.
        """

        assert self.host is not None
        outcome = str(body.get("outcome"))
        message = str(body.get("message") or outcome)
        if outcome == "already_placed":
            message = f"{message} (host {body.get('host')})"
        elif outcome == "partition_not_owned":
            message = f"{message} (partition {body.get('partition')})"
        if outcome != "not_allowed" or hosted.agent_type in certified:
            return REFUSAL_CODES.get(outcome, SESSION_REFUSED_CODE), message
        try:
            catalog = frozenset(await asyncio.to_thread(self._catalog_types))
        except Exception:
            self.logger.exception("The team's agent catalog could not be read. event=agent_host_catalog_unreadable "
                                  "runtime=%s", self.profile.runtime)
            catalog = frozenset()
        if hosted.agent_type not in catalog:
            return REFUSAL_CODES["not_allowed"], f"{message} Its type is not in the team's agent catalog."
        try:
            rejoined = await self.host.rejoin([hosted.agent_type])
        except Exception as error:  # noqa: BLE001 - the authority did not answer: asked again later
            return TYPE_NOT_GRANTED_CODE, f"Joining again for agent type {hosted.agent_type} did not succeed: {error}"
        if hosted.agent_type in rejoined.granted:
            return None
        return TYPE_NOT_GRANTED_CODE, (rejoined.refusal
                                       or f"The installation authority did not grant agent type {hosted.agent_type}.")

    def _catalog_types(self) -> Iterable[str]:
        return self.catalog_types() if self.catalog_types is not None else self.profile.agent_types

    async def ensure_pool_type_granted(self, agent_type: str) -> bool:
        """Ensure ``agent_type`` is in this host's certificate and pool consumers via ``rejoin`` (C10).

        Safe to call from any event loop (runs on the host loop when called from an agent loop).
        Returns True when ``agent_type`` is already granted or was granted by ``rejoin``, False otherwise.
        """

        cleaned = str(agent_type or "").strip()
        if not cleaned or not AGENT_TYPE_PATTERN.fullmatch(cleaned):
            return False
        host_loop = self.loop
        if host_loop is None or host_loop.is_closed():
            return False

        async def _ensure_on_host_loop() -> bool:
            msg_host = self.host
            if (
                msg_host is None
                or self.joined_event is None
                or not self.joined_event.is_set()
                or (hasattr(msg_host, "live") and msg_host.live is None)
            ):
                return False
            identity = (
                getattr(msg_host.live, "identity", None)
                if hasattr(msg_host, "live")
                else getattr(msg_host, "identity", None)
            )
            if identity is None:
                return False
            certified = frozenset(getattr(identity.certificate, "agent_types", ()) or ())
            if cleaned in certified:
                return True
            try:
                catalog = frozenset(await asyncio.to_thread(self._catalog_types))
            except Exception:
                self.logger.exception(
                    "The team's agent catalog could not be read while checking pool type. "
                    "event=agent_host_catalog_unreadable runtime=%s agent_type=%s",
                    self.profile.runtime,
                    cleaned,
                )
                return False
            if cleaned not in catalog:
                return False
            try:
                rejoined = await msg_host.rejoin([cleaned])
            except Exception as error:  # noqa: BLE001
                self.logger.warning(
                    "Host rejoin for catalog pool type did not succeed yet. "
                    "event=agent_host_pool_rejoin_failed runtime=%s agent_type=%s error=%s",
                    self.profile.runtime,
                    cleaned,
                    error,
                )
                return False
            return cleaned in rejoined.granted

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is host_loop:
            return await _ensure_on_host_loop()
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(_ensure_on_host_loop(), host_loop))

    def _refused(self, hosted: _HostedAgent, code: str, message: str, *, retry_in: Optional[float]) -> None:
        """Note why the agent has no session: logged once per change, listed in the host record (module docstring)."""

        assert self.host is not None
        agent_id = str(hosted.agent.id)
        earlier = hosted.refusal
        if earlier is not None and earlier.code == code:
            self.logger.debug("An agent's session was refused again. runtime=%s agent=%s code=%s retry_in_seconds=%s",
                              self.profile.runtime, agent_id, code, retry_in)
            return
        hosted.refusal = _Refusal(code, message, earlier.since if earlier is not None else self.host.clock())
        then = ("its session is not asked for while it runs" if retry_in is None
                else "its session is asked for again until it opens")
        self.logger.error("An agent got no protocol 1 session, so requests to it are not answered; %s. "
                          "event=agent_host_session_refused runtime=%s agent=%s agent_type=%s code=%s message=%s "
                          "retry_in_seconds=%s", then, self.profile.runtime, agent_id, hosted.agent_type, code, message,
                          retry_in)
        self._components_changed()

    async def _pause(self, hosted: _HostedAgent, seconds: float) -> None:
        """Wait ``seconds``, or less when the agent leaves or the host stops."""

        assert self.stop_event is not None
        events = [self.stop_event] + ([hosted.left] if hosted.left is not None else [])
        waits = [asyncio.ensure_future(event.wait()) for event in events]
        try:
            await asyncio.wait(waits, timeout=seconds, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for wait in waits:
                wait.cancel()

    def _components(self) -> list[dict[str, str]]:
        """The host record's components: refused partitions (CR-4) and each agent without a session."""

        partition_components: list[dict[str, str]] = []
        if self.partitions is not None:
            for partition in sorted(self.partitions.rejected_partitions):
                partition_components.append(
                    {
                        "component": f"{PARTITION_COMPONENT_PREFIX}{partition}",
                        "state": "unhealthy",
                        "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE,
                    }
                )
        refused = sorted(((hosted.refusal, hosted) for hosted in self.agents.values() if hosted.refusal is not None),
                         key=lambda item: (item[0].since, str(item[1].agent.id)))
        agent_components = [{"component": refused_session_component(hosted.agent_type, str(hosted.agent.id)),
                             "state": "unhealthy", "code": refusal.code} for refusal, hosted in refused]
        room = max(0, HOST_COMPONENTS_MAX - len(partition_components))
        if len(agent_components) > room:
            if room >= 1:
                agent_components = agent_components[:room - 1] + [
                    {"component": MORE_AGENTS_COMPONENT, "state": "unhealthy", "code": MORE_AGENTS_CODE}]
            else:
                agent_components = []
        return (partition_components + agent_components)[:HOST_COMPONENTS_MAX]

    def _components_changed(self) -> None:
        """Write the host record again now, so the Status page follows (``MessageHost.report_now``)."""

        if self.host is not None and self.host.records is not None and self.stop_event is not None \
                and not self.stop_event.is_set():
            self._spawn(self.host.report_now, "report")

    def _handler_for(self, hosted: _HostedAgent) -> Callable[[VerifiedFrame], Awaitable[dict[str, Any]]]:
        async def handle(verified: VerifiedFrame) -> dict[str, Any]:
            if self.agents.get(str(hosted.agent.id)) is not hosted:
                raise ServiceUnavailable("the addressed agent has detached")
            handler = self.handlers.get(verified.frame.kind)
            if handler is None:
                raise Unsupported(verified.frame.kind)
            agent_loop = hosted.agent.turn_execution.runtime_loop
            if agent_loop is None or agent_loop is asyncio.get_running_loop():
                return await handler(hosted.agent, verified)
            return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(handler(hosted.agent, verified),
                                                                               agent_loop))

        return handle

    async def _close(self, agent_id: str, reason: str, *, hosted: Optional[_HostedAgent] = None) -> None:
        popped_old_key: Optional[str] = None
        if hosted is None:
            hosted = self.agents.pop(agent_id, None)
            if hosted is None:
                # Match an agent mid-rename whose detach arrived with its newly adopted ID (C09).
                for old_key, candidate in list(self.agents.items()):
                    if candidate.adopting_new_id == agent_id:
                        hosted = self.agents.pop(old_key, None)
                        popped_old_key = old_key
                        break
        self.agents.pop(agent_id, None)
        if hosted is not None:
            self._settle_identity(hosted)
            if (
                not self._stopping
                and (self.stop_event is None or not self.stop_event.is_set())
                and self._draining is None
                and not self.drain_started_event.is_set()
            ):
                self._record_departed_agent_id(agent_id)
                if popped_old_key is not None:
                    self._record_departed_agent_id(popped_old_key)
        if hosted is None or self.host is None or self.host.live is None:
            return
        self._pending_departures[agent_id] = (hosted, reason)
        hosted.close_reason = reason
        if reason == "handed_over":
            # F8/GEN-4/FA-7: Handing over an agent moves it to another host; do not mark state="exiting"
            # in UA1_AGENTS, which would cause peer TeamAgents to flag the agent left_for_good.
            hosted.accepting_work, hosted.since = False, self.host.clock()
        else:
            hosted.state, hosted.accepting_work, hosted.since = "exiting", False, self.host.clock()
        if hosted.write_due is not None:
            hosted.write_due.cancel()
            hosted.write_due = None
        if hosted.left is not None:
            hosted.left.set()  # a wait to ask for its session again ends at once
        if hosted.refusal is not None:
            self._components_changed()  # it is no longer listed
        # Readers learn it is leaving before its session ends (the lead fails what it was asked).
        try:
            await self._finish_departure(agent_id)
        finally:
            self.host.live.identity = self.host.live.identity.without_session(agent_id)

    async def _finish_departure(self, agent_id: str) -> None:
        """Finish an exit in order; cancellation leaves the complete job for upkeep."""

        assert self.host is not None and self.host.live is not None
        pending = self._pending_departures.get(agent_id)
        if pending is None:
            return
        hosted, reason = pending
        async with hosted.close_lock:
            try:
                while True:
                    session = hosted.session
                    if not await self._finish_session(hosted, session, reason):
                        return
                    if hosted.session == session:
                        break
                outcome = await self._remove_record(self._record_key(agent_id), agent_id)
                if outcome == "deferred":
                    return  # wait for credential_partitions to cover this partition; upkeep will retry
                if hosted.subscription is not None:
                    return  # its session is closed; upkeep still removes the address
            except Exception:
                self.logger.warning("An agent's exit did not finish; upkeep will try again. "
                                    "event=agent_record_exit_pending runtime=%s agent=%s", self.profile.runtime,
                                    agent_id, exc_info=True)
                return
            self._pending_departures.pop(agent_id, None)

    async def _finish_session(self, hosted: _HostedAgent, session: Optional[str], reason: str) -> bool:
        """Close the captured session, also when a replacement arrives during an await."""

        if hosted.work_task is not None:
            task = hosted.work_task
            hosted.work_task = None
            if not task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(task), timeout=5.0)
                except asyncio.TimeoutError:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                except Exception as exc:
                    _LOGGER.debug("Ignoring background host task error during stop: %s", exc)
        if hosted.subscription is not None:
            try:
                await hosted.subscription.unsubscribe()
                hosted.subscription = None
                hosted.subscription_failures = 0
            except Exception:
                hosted.subscription_failures += 1
                if hosted.subscription_failures == 1:
                    self.logger.warning("An agent's address could not be removed; its session still closes and "
                                        "upkeep will retry the address. event=agent_record_unsubscribe_pending "
                                        "runtime=%s agent=%s", self.profile.runtime, hosted.agent.id, exc_info=True)
        if session is None or session in hosted.closed_sessions:
            return True
        if session not in hosted.closing_sessions:
            if reason != "handed_over":
                await self._write_record(hosted)
            self._pending_closes[session] = (str(hosted.agent.id), reason)
            hosted.closing_sessions.add(session)
        await self._try_close(session)
        if session in self._pending_closes:
            return False
        hosted.closed_sessions.add(session)
        return True

    def _noted(self, agent_id: str, state: str, accepting_work: bool, requests: tuple[str, ...] = ()) -> None:
        hosted = self.agents.get(agent_id)
        if hosted is None or hosted.state == "exiting":
            return
        state_changed = (state, accepting_work) != (hosted.state, hosted.accepting_work)
        if not state_changed and requests == hosted.requests:
            return
        if state_changed:
            # ``since`` is when the state began (team_view orders lead candidates by it); requests do not move it.
            hosted.state, hosted.accepting_work = state, accepting_work
            hosted.since = self.host.clock() if self.host is not None else None
        hosted.requests = requests
        hosted.requests_seen.update(dict.fromkeys(requests))
        self._record_soon(hosted)

    def _record_requests(self, hosted: _HostedAgent) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """The ids the agent's next record names, and those it leaves out (plan review C11).

        The current turns' ids come first, then those reported since the last write. Only ids the contract
        takes (``RecordId``) go in, at most ``AGENT_RECORD_REQUESTS_MAX``: one the schema refuses would make the
        whole record unwritable, and the agent would drop out of the team. An exiting record names none.
        """

        if hosted.state == "exiting":
            return (), ()
        named = tuple(dict.fromkeys((*hosted.requests, *hosted.requests_seen)))
        fitting = []
        for item in named:
            try:
                fitting.append(_RECORD_ID.validate_python(item))
            except ValidationError:
                continue
        kept = tuple(fitting[:AGENT_RECORD_REQUESTS_MAX])
        return kept, tuple(item for item in named if item not in kept)

    def _record_soon(self, hosted: _HostedAgent) -> None:
        """Write the record now, or when the interval since the last write has passed."""

        assert self.loop is not None
        if hosted.session is None or hosted.write_due is not None:
            return  # the session's opening writes it, or a write is already due
        wait = hosted.written_at + AGENT_RECORD_INTERVAL_SECONDS - self.loop.time()
        if wait <= 0:
            self._spawn(lambda: self._write_record(hosted), "write_agent_record")
            return

        def due() -> None:
            hosted.write_due = None
            self._spawn(lambda: self._write_record(hosted), "write_agent_record")

        hosted.write_due = self.loop.call_later(wait, due)

    async def _write_record(self, hosted: _HostedAgent) -> None:
        """Sign and store the agent's record as its state is now; a failed write is tried again."""

        assert self.host is not None and self.host.records is not None and self.loop is not None
        async with hosted.write_lock:
            requests, left_out = self._record_requests(hosted)
            current = (hosted.state, hosted.accepting_work, hosted.session, requests)
            if hosted.session is None or hosted.session in hosted.closed_sessions:
                return
            attached = self.agents.get(str(hosted.agent.id))
            if attached is not None and attached is not hosted:
                return  # a replacement attachment owns this id now
            elapsed = self.loop.time() - hosted.written_at
            if current == hosted.written and elapsed < AGENT_RECORD_REFRESH_SECONDS:
                return
            if hosted.state != "exiting" and elapsed < AGENT_RECORD_INTERVAL_SECONDS:
                self._record_soon(hosted)
                return
            now = self.host.clock()
            # Above every earlier sequence for the key, also if the agent's id were ever used again.
            hosted.record_sequence = max(hosted.record_sequence + 1, int(now.timestamp() * 1000))
            body = self._record_body(hosted, requests, now)
            self._leave_out(hosted, left_out)
            key = self._record_key(str(hosted.agent.id))
            try:
                document = self.host.records.signed("agent", key, body, sequence=hosted.record_sequence, issued_at=now,
                                                    expires_at=now + AGENT_RECORD_LIFETIME)
                await self.host.records.put("agent", key, document)
            except Exception:
                self._record_failed(hosted)
                return
            if hosted.write_failures:
                self.logger.info("An agent's record can be written again. event=agent_record_write_recovered "
                                 "runtime=%s agent=%s failures=%s", self.profile.runtime, hosted.agent.id,
                                 hosted.write_failures)
                hosted.write_failures = 0
            hosted.written, hosted.written_at = current, self.loop.time()
            for item in requests:  # named once; a turn that ended is left out of the next record
                hosted.requests_seen.pop(item, None)
        if (hosted.state, hosted.accepting_work, hosted.session, self._record_requests(hosted)[0]) != current:
            self._record_soon(hosted)  # it changed while this one was written

    def _record_body(self, hosted: _HostedAgent, requests: tuple[str, ...], now: datetime) -> dict[str, Any]:
        """The agent record's body as the agent's state is now (contract: state/agent.schema.json)."""

        body: dict[str, Any] = {"team": self.team, "agent": str(hosted.agent.id), "agent_type": hosted.agent_type,
                                "session": hosted.session, "state": hosted.state,
                                "accepting_work": hosted.accepting_work,
                                "since": format_timestamp(hosted.since or now)}
        if hosted.display_name:
            body["display_name"] = hosted.display_name
        if requests:
            body["requests"] = list(requests)
        return body

    def _leave_out(self, hosted: _HostedAgent, left_out: tuple[str, ...]) -> None:
        """Log request ids the record cannot carry and forget them, so they never keep a record from being written."""

        if not left_out:
            return
        self.logger.warning("An agent's record leaves out request ids the contract cannot carry or past its "
                            "limit. event=agent_record_requests_left_out runtime=%s agent=%s left_out=%s "
                            "limit=%s", self.profile.runtime, hosted.agent.id, len(left_out),
                            AGENT_RECORD_REQUESTS_MAX)
        for item in left_out:
            hosted.requests_seen.pop(item, None)

    def _record_failed(self, hosted: _HostedAgent) -> None:
        assert self.loop is not None
        hosted.write_failures += 1
        if hosted.write_failures == 1:
            self.logger.warning("An agent's record could not be written; trying again. "
                                "event=agent_record_write_failed runtime=%s agent=%s state=%s",
                                self.profile.runtime, hosted.agent.id, hosted.state, exc_info=True)
        if hosted.state != "exiting" and hosted.write_due is None:
            delay = min(60.0, AGENT_RECORD_INTERVAL_SECONDS * 2 ** min(hosted.write_failures - 1, 5))
            hosted.write_due = self.loop.call_later(delay, lambda: self._retry_record(hosted))

    def _retry_record(self, hosted: _HostedAgent) -> None:
        hosted.write_due = None
        if str(hosted.agent.id) in self.agents:
            self._spawn(lambda: self._write_record(hosted), "write_agent_record")

    def _operator_credentials_enforced(self) -> bool:
        """Whether operator-mode NATS credentials scope ``UA1_AGENTS`` deletes to ``credential_partitions``."""

        host = self.host
        if host is None:
            return False
        return bool(getattr(host, "credentials_issued", False) or self.has_operator_credentials())

    def _agent_record_delete_partition_state(
        self,
        partition: int,
        *,
        operator_credentials_enforced: Optional[bool] = None,
    ) -> str:
        """Classify whether this host may delete a ``UA1_AGENTS`` record on ``partition``.

        Unlike ``custom_agents.protocol1_work.classify_gone_drain_partition``, which treats
        ``released_by_host`` as unowned before checking ``credential_partitions``, record deletes
        check ``credential_partitions`` first so handover step 2 (``_close(..., "handed_over")``)
        still deletes while the partition is both released and on the active NATS credential.

        Returns ``"granted"``, ``"defer"`` (wait for JWT rotation / tracker catch-up), or
        ``"skip"`` (let the 180s ``UA1_AGENTS`` TTL expire the record without retrying).
        """

        enforced = (
            self._operator_credentials_enforced()
            if operator_credentials_enforced is None
            else operator_credentials_enforced
        )
        if not enforced:
            return "granted"
        assert self.host is not None
        # MessageHost publishes credential_partitions before the NATS reconnect finishes,
        # so a delete during a rotation can still fail once; _record_upkeep retries it.
        credential_partitions = frozenset(getattr(self.host, "credential_partitions", frozenset()) or ())
        if partition in credential_partitions:
            return "granted"
        tracker = self.partitions
        if tracker is None:
            return "defer"
        ready_ev = getattr(tracker, "ready", None)
        if ready_ev is not None and not ready_ev.is_set():
            return "defer"
        if partition in frozenset(getattr(tracker, "rejected_partitions", ()) or ()):
            return "skip"
        if partition in frozenset(getattr(tracker, "released_by_host", ()) or ()):
            return "skip"
        if partition in frozenset(getattr(tracker, "owned_by_host", ()) or ()):
            return "defer"
        return "skip"

    async def _remove_record(
        self,
        key: str,
        agent_id: str,
        *,
        operator_credentials_enforced: Optional[bool] = None,
    ) -> str:
        assert self.host is not None and self.host.records is not None
        if agent_id in self.agents:
            return "absent"  # a new attachment using this id owns its record now
        stored = await self.host.records.read_report("agent", key, now=self.host.clock())
        if stored is None or stored.record.signer is None or stored.record.signer.runtime != self.profile.runtime:
            return "absent"
        assert self.host.live is not None
        part = agent_partition(self.team, agent_id, self.host.live.trust.store.partition_count)
        gate = self._agent_record_delete_partition_state(
            part, operator_credentials_enforced=operator_credentials_enforced
        )
        if gate == "defer":
            self.logger.debug(
                "Deferring UA1_AGENTS record delete until NATS credentials cover its partition. "
                "event=agent_record_remove_deferred runtime=%s agent=%s key=%s partition=%s",
                self.profile.runtime,
                agent_id,
                key,
                part,
            )
            return "deferred"
        if gate == "skip":
            self.logger.debug(
                "Skipping UA1_AGENTS record delete for an unowned partition; letting TTL expire it. "
                "event=agent_record_remove_skipped_unowned runtime=%s agent=%s key=%s partition=%s",
                self.profile.runtime,
                agent_id,
                key,
                part,
            )
            return "skipped_unowned"
        if not await self.host.records.delete("agent", key, last_revision=stored.revision):
            raise RuntimeError("the agent record changed during removal")
        return "removed"

    async def _record_upkeep(self) -> None:
        """Retry interrupted exits and startup cleanup, and refresh unchanged records."""

        assert self.stop_event is not None and self.loop is not None
        while not self.stop_event.is_set():
            for agent_id in list(self._pending_departures):
                self._start_record_job(("exit", agent_id), lambda agent_id=agent_id: self._finish_departure(agent_id))
            if self._record_cleanup_needed:
                self._start_record_job(("cleanup", ""), self._remove_earlier_records)
            for hosted in list(self.agents.values()):
                if self.loop.time() - hosted.written_at >= AGENT_RECORD_REFRESH_SECONDS and hosted.write_due is None:
                    self._start_record_job(("refresh", str(hosted.agent.id)),
                                           lambda hosted=hosted: self._refresh_record(hosted))
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=AGENT_RECORD_CLEANUP_SECONDS)
            except asyncio.TimeoutError:
                pass

    def _start_record_job(self, key: tuple[str, str], work: Callable[[], Awaitable[Any]]) -> None:
        """One job per agent and operation; a refused repair never holds another agent's refresh."""

        current = self._record_jobs.get(key)
        if current is not None and not current.done():
            return
        task = self._spawn(work, f"record_{key[0]}")
        self._record_jobs[key] = task

        def finished(done: asyncio.Task[Any]) -> None:
            if self._record_jobs.get(key) is done:
                self._record_jobs.pop(key, None)

        task.add_done_callback(finished)

    async def _refresh_record(self, hosted: _HostedAgent) -> None:
        """Repair a removed placement through the service that owns it, then refresh our report."""

        assert self.host is not None and self.host.records is not None
        if hosted.session is None or hosted.state == "exiting" or hosted.close_reason is not None:
            return
        try:
            placement = await self.host.records.read_report("placement", hosted.placement_key(self.team), now=self.host.clock())
            if placement is None:
                self.logger.warning("An attached agent's placement is missing; opening its session again. "
                                    "event=agent_record_placement_missing runtime=%s agent=%s",
                                    self.profile.runtime, hosted.agent.id)
                await self._hold_session(hosted)
            elif placement.record.body.host != self.profile.runtime:
                self.logger.warning("An attached agent is placed on another host; this host will not overwrite its record. "
                                    "event=agent_record_placement_changed runtime=%s agent=%s placed_host=%s",
                                    self.profile.runtime, hosted.agent.id, placement.record.body.host)
                return
            self._record_soon(hosted)
        except Exception:
            self.logger.warning("An agent's record upkeep did not finish; trying again during upkeep. "
                                "event=agent_record_refresh_failed runtime=%s agent=%s",
                                self.profile.runtime, hosted.agent.id, exc_info=True)

    def _record_key(self, agent_id: str) -> str:
        """An agent record's key, which names the agent's partition at the installation's count.

        The count comes from the trust store, which also checks every agent record's key
        against it, so the keys this host writes and the keys readers accept cannot differ.
        """

        assert self.host is not None and self.host.live is not None
        return agent_record_key(self.team, agent_id, self.host.live.trust.store.partition_count)

    async def _remove_earlier_records(self) -> None:
        """Remove the records of agents this host ran before it restarted (module docstring)."""

        assert self.host is not None and self.host.records is not None
        self._record_cleanup_needed = False
        enforced = self._operator_credentials_enforced()
        try:
            keys = await self.host.records.keys("agent", f"{self.team}.")
        except Exception:
            self._record_cleanup_needed = True
            self.logger.warning("Earlier agent records could not be listed; upkeep will try again. "
                                "event=agent_record_listing_failed runtime=%s", self.profile.runtime, exc_info=True)
            return
        assert self.host.live is not None
        partition_count = self.host.live.trust.store.partition_count
        for key in keys:
            agent_id = key.rsplit(".", 1)[-1]
            if key != self._record_key(agent_id) or agent_id in self.agents:
                continue  # a running agent's own, or no agent record key of this release: it expires on its own
            part = agent_partition(self.team, agent_id, partition_count)
            if self._agent_record_delete_partition_state(part, operator_credentials_enforced=enforced) == "skip":
                self.logger.debug(
                    "Skipping stale UA1_AGENTS record on an unowned partition; letting TTL expire it. "
                    "event=agent_record_remove_skipped_unowned runtime=%s agent=%s key=%s partition=%s",
                    self.profile.runtime,
                    agent_id,
                    key,
                    part,
                )
                continue
            try:
                await self._remove_earlier_record(key, agent_id, operator_credentials_enforced=enforced)
            except Exception:
                self._record_cleanup_needed = True
                # One record that cannot be read or removed never keeps the agents from their sessions.
                self.logger.exception("An earlier agent record could not be removed. "
                                      "event=agent_record_stale_remove_failed runtime=%s key=%s", self.profile.runtime, key)

    async def _remove_earlier_record(
        self,
        key: str,
        agent_id: str,
        *,
        operator_credentials_enforced: Optional[bool] = None,
    ) -> None:
        """Remove the record when it verifies as one this host wrote; one that does not verify is left and logged."""

        assert self.host is not None and self.host.records is not None
        try:
            stored = await self.host.records.read_report("agent", key, now=self.host.clock())
        except FrameRefused as refused:
            self._record_cleanup_needed = refused.code in {"unknown_key", "revocations_not_current"} or self._record_cleanup_needed
            if (key, refused.code) not in self._stale_refusals:
                self._stale_refusals.add((key, refused.code))
                self.logger.warning("A stored record does not verify and counts as absent. event=agent_host_record_refused "
                                    "runtime=%s record=agent key=%s code=%s at=%s", self.profile.runtime, key, refused.code,
                                    refused.at)
            return
        if stored is None or stored.record.signer is None or stored.record.signer.runtime != self.profile.runtime:
            return
        if agent_id in self.agents:
            return
        outcome = await self._remove_record(
            key, agent_id, operator_credentials_enforced=operator_credentials_enforced
        )
        if outcome == "deferred":
            self._record_cleanup_needed = True
            return
        if outcome != "removed":
            return
        self.logger.info("Removed an agent record an earlier run of this host left behind. "
                         "event=agent_record_stale_removed runtime=%s agent=%s", self.profile.runtime, agent_id)

    async def _renew_sessions(self) -> None:
        while True:
            await asyncio.sleep(SESSION_RENEW_SECONDS)
            for hosted in list(self.agents.values()):
                if hosted.session is not None:
                    await self._renew(hosted)

    async def _renew(self, hosted: _HostedAgent) -> None:
        """Renew the agent's session; a refused renewal opens a new session (module docstring)."""

        assert self.host is not None and self.host.live is not None and hosted.session is not None
        agent_id, session = str(hosted.agent.id), hosted.session
        key = f"session.{self.host.identity.installation}.{self.team}.{session}"
        held = self.host.live.trust.store.held_record("agent_session", key)
        try:
            body = await self._request("sessions.renew", {"request_id": session_renewal_id(session, held[0] if held else 0),
                                                          "session": session})
        except Exception:
            # Asked again at the next renewal, with the same id: it renews the same record.
            self.logger.exception("An agent's session could not be renewed. event=agent_host_session_renew_failed "
                                  "runtime=%s agent=%s", self.profile.runtime, agent_id)
            return
        if body["outcome"] == "ok":
            self.host.live.trust.add(json.dumps(body["session"]).encode(), now=self.host.clock())
            # C19: Keep HostIdentity.session_records synchronized with in-place renewals and wake pending-sign rows.
            renewed_record = self.host.live.trust.agent_session(
                self.host.live.identity.installation,
                self.team,
                session,
            )
            self.host.live.identity = self.host.live.identity.with_session(
                agent_id,
                session,
                record=renewed_record,
            )
            if self._work_outbox is not None and callable(getattr(self._work_outbox, "notify_identity_renewed", None)):
                self._work_outbox.notify_identity_renewed()
            bridge = hosted.agent.protocol1.work_bridge
            agent_outbox = getattr(bridge, "_outbox", None)
            if (
                agent_outbox is not None
                and agent_outbox is not self._work_outbox
                and callable(getattr(agent_outbox, "notify_identity_renewed", None))
            ):
                agent_outbox.notify_identity_renewed()
            return
        self.logger.warning("An agent's session was not renewed; the host opens a new one. "
                            "event=agent_host_session_renew_refused runtime=%s agent=%s session=%s outcome=%s message=%s",
                            self.profile.runtime, agent_id, session, body.get("outcome"), body.get("message"))
        if self.agents.get(agent_id) is hosted and self._draining is None:
            self._spawn(lambda: self._hold_session(hosted), "reopen_session")

    # -- partition handovers (steps 2 & 3) and credential sync (A4, CR-4) ----------------

    def _renewal_partitions(self) -> tuple[int, ...]:
        """Owned, non-rejected partitions this host should keep on routine certificate/credential renewals."""

        if self.partitions is None:
            return ()
        return tuple(sorted(self.partitions.owned_by_host - self.partitions.rejected_partitions))

    def _hosted_work_bridges(self) -> list[Any]:
        """Collect distinct protocol 1 work bridges attached to currently hosted agents."""

        bridges: list[Any] = []
        seen: set[int] = set()
        for hosted in list(self.agents.values()):
            for bridge in (hosted.work_bridge, hosted.agent.protocol1.work_bridge):
                if bridge is not None and id(bridge) not in seen:
                    seen.add(id(bridge))
                    bridges.append(bridge)
        return bridges

    def _notify_work_bridges_partition_state(
        self,
        credential_partitions: Optional[frozenset[int]] = None,
    ) -> None:
        """Notify hosted work bridges that credential partitions or tracker ownership changed."""

        for bridge in self._hosted_work_bridges():
            notify = getattr(bridge, "notify_credential_partitions_changed", None)
            if not callable(notify):
                continue
            try:
                notify(credential_partitions)
            except Exception:
                self.logger.warning(
                    "Could not notify a hosted work bridge of a partition ownership or credential change. "
                    "event=agent_host_bridge_partition_notify_failed runtime=%s",
                    self.profile.runtime,
                    exc_info=True,
                )

    async def _stop_hosted_gone_agent_drains(
        self,
        partitions: Iterable[int],
        *,
        deadline: Optional[datetime] = None,
    ) -> None:
        """Stop and await clean unsubscribe of gone-agent drains on ``partitions`` across all hosted bridges."""

        target = frozenset(int(p) for p in partitions)
        if not target:
            return
        for bridge in self._hosted_work_bridges():
            stop_fn = getattr(bridge, "stop_gone_agent_drains_for_partitions", None)
            if not callable(stop_fn):
                continue
            timeout: Optional[float] = None
            if deadline is not None and self.host is not None:
                timeout = max(0.5, (deadline - self.host.clock()).total_seconds())
            try:
                coro = stop_fn(target)
                if timeout is not None:
                    await asyncio.wait_for(coro, timeout=timeout)
                else:
                    await coro
            except asyncio.TimeoutError:
                self.logger.warning(
                    "Timed out waiting for gone-agent consumer drains to stop before partition handover rotation. "
                    "event=agent_host_stop_gone_drains_timed_out runtime=%s partitions=%s",
                    self.profile.runtime,
                    sorted(target),
                )
            except Exception:
                self.logger.warning(
                    "Could not stop gone-agent consumer drains before partition rotation. "
                    "event=agent_host_stop_gone_drains_failed runtime=%s partitions=%s",
                    self.profile.runtime,
                    sorted(target),
                    exc_info=True,
                )

    def _is_renewal_paused(self) -> bool:
        """Pause routine renewals while a handover, release, or partition shrink awaits coordinator completion."""

        if self._handover_active:
            return True
        if self.partitions is None:
            return False
        if any(
            self._completed_handovers.get(p) != (rec.assigned_at, rec.host_epoch)
            for p, rec in self.partitions.released_by_host.items()
        ):
            return True
        host = self.host
        if (
            host is not None
            and getattr(host, "credentials_issued", False)
            and self.partitions.ready.is_set()
        ):
            current = frozenset(getattr(host, "credential_partitions", frozenset()))
            desired = self.partitions.owned_by_host - self.partitions.rejected_partitions
            if current - desired:
                return True
        return False

    def _on_credential_changed(
        self,
        _connection: Mapping[str, Any],
        credential_partitions: frozenset[int],
        _rotated_nats_key: bool,
    ) -> None:
        """Refresh usable partitions on every join/rejoin/renewal credential change and wake coordinator on drift."""

        if self._work_outbox is not None and callable(getattr(self._work_outbox, "notify_identity_renewed", None)):
            self._work_outbox.notify_identity_renewed()
        if self._credential_changed is not None:
            self._credential_changed.set()
        tracker = self.partitions
        if tracker is not None:
            tracker.refresh_usable()
            desired = tracker.owned_by_host - tracker.rejected_partitions
            if desired != frozenset(credential_partitions) and self._partition_wake is not None:
                self._partition_wake.set()
        self._notify_work_bridges_partition_state(frozenset(credential_partitions))

    def _wake_partitions(self) -> None:
        if self._partition_wake is not None:
            self._partition_wake.set()
        # Write host liveness right away only when the rejected-partition component set actually changed.
        if self.partitions is not None:
            rejected = self.partitions.rejected_partitions
            if rejected != self._last_reported_rejected:
                self._last_reported_rejected = rejected
                self._components_changed()
        self._notify_work_bridges_partition_state()

    async def _partition_coordinator(self, stop: asyncio.Event) -> None:
        """Drive step 2-3 partition handovers and credential-partition sync sequentially."""

        assert self._partition_wake is not None
        if self.partitions is not None and not self.partitions.ready.is_set():
            await _first_of(self.partitions.ready, stop)
            if stop.is_set():
                return
            self._notify_work_bridges_partition_state()
        while not stop.is_set():
            self._partition_wake.clear()
            needs_retry = False
            try:
                needs_retry = await self._sync_partitions_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                needs_retry = True
                self.logger.exception(
                    "Partition ownership sync failed; trying again. event=agent_host_partition_sync_failed runtime=%s",
                    self.profile.runtime,
                )
            if self._partition_wake.is_set():
                continue
            if needs_retry:
                try:
                    await asyncio.wait_for(_first_of(self._partition_wake, stop), timeout=self.partition_retry_seconds)
                except asyncio.TimeoutError:
                    pass
            else:
                await _first_of(self._partition_wake, stop)

    async def _sync_partitions_once(self) -> bool:
        """Execute one partition handover or credential-sync pass; returns True if a retry is needed."""

        tracker = self.partitions
        host = self.host
        if tracker is None or host is None or host.live is None:
            return False

        released = tracker.released_by_host
        for partition in list(self._completed_handovers):
            current_rec = released.get(partition)
            if (
                current_rec is None
                or (current_rec.assigned_at, current_rec.host_epoch) != self._completed_handovers[partition]
            ):
                self._completed_handovers.pop(partition, None)

        pending_releases = {
            p: rec
            for p, rec in released.items()
            if self._completed_handovers.get(p) != (rec.assigned_at, rec.host_epoch)
        }
        if pending_releases:
            completed = await self._execute_handover(pending_releases)
            return not completed

        if not getattr(host, "credentials_issued", False):
            return False

        desired = tracker.owned_by_host - tracker.rejected_partitions
        current = frozenset(getattr(host, "credential_partitions", frozenset()))
        if self._draining is not None:
            # A5 / C05: While draining on another contract, allow ONLY partition-shrinking
            # renewals (partial give-ups dropping partitions); never add partitions while draining.
            desired = current & desired
            if desired == current:
                return False
            ok = await self._renew_for_partitions(desired, rotate_nats_key=True)
            return not ok
        if desired == current:
            tracker.refresh_usable()
            return False
        dropping = bool(current - desired)
        ok = await self._renew_for_partitions(desired, rotate_nats_key=dropping)
        return not ok

    def _agents_in_partitions(self, partitions: Iterable[int]) -> list[_HostedAgent]:
        target = frozenset(partitions)
        if not target:
            return []
        count = self.partitions.partition_count if self.partitions is not None else DEFAULT_PARTITION_COUNT
        return [
            hosted for agent_id, hosted in list(self.agents.items())
            if agent_partition(self.team, agent_id, count) in target
        ]

    def _handover_deadline(self, records: Iterable[OwnedPartition]) -> datetime:
        """Latest time step 2 may finish: handover_seconds minus a step-3 safety margin, or earlier if cert/conn ends first."""

        assert self.host is not None
        # F12/FA-6: Reserve a step-3 completion buffer so closing sessions and sending host.renew finish
        # before PartitionService escalates the host to host_lost at assigned_at + handover_seconds.
        handover_margin = min(30.0, self.handover_seconds / 6.0)
        effective_handover = max(0.0, self.handover_seconds - handover_margin)
        deadlines = [rec.assigned_at + timedelta(seconds=effective_handover) for rec in records]
        cert = self.host.identity.certificate
        cert_exp = getattr(cert, "expires_at", None)
        if isinstance(cert_exp, datetime):
            deadlines.append(cert_exp - timedelta(seconds=30))
        conn = getattr(self.host, "connection", None)
        if isinstance(conn, Mapping) and "expires_at" in conn:
            try:
                conn_exp = parse_timestamp(str(conn["expires_at"]))
                conn_start = getattr(self.host, "_connection_issued_at", None) or getattr(cert, "issued_at", None)
                if isinstance(conn_start, datetime) and conn_exp > conn_start:
                    margin = min(timedelta(seconds=30), max(timedelta(seconds=1), (conn_exp - conn_start) / 6))
                else:
                    margin = timedelta(seconds=30)
                deadlines.append(conn_exp - margin)
            except ValueError:
                pass
        return min(deadlines)

    def _still_pending_releases(
        self,
        pending_releases: Mapping[int, OwnedPartition],
    ) -> dict[int, OwnedPartition]:
        assert self.partitions is not None
        current_released = self.partitions.released_by_host
        return {
            p: rec
            for p, rec in pending_releases.items()
            if (current := current_released.get(p)) is not None
            and (current.assigned_at, current.host_epoch) == (rec.assigned_at, rec.host_epoch)
        }

    async def _execute_handover(self, pending_releases: Mapping[int, OwnedPartition]) -> bool:
        """Run handover step 2 (stop control, drain/handback, close as handed_over) and step 3 (renew + rotate key)."""

        assert self.host is not None and self.partitions is not None and self.stop_event is not None
        partitions_set = frozenset(pending_releases)
        deadline = self._handover_deadline(pending_releases.values())
        self._handover_active = True
        try:
            # Step 2: stop answering control addresses, stop gone-lead drains on released partitions,
            # and drain every agent in the released partition(s).
            reason = (
                f"Partition(s) {sorted(partitions_set)} are being handed over away from host {self.profile.runtime}."
            )
            drained_ids: set[str] = set()
            stopped_gone_partitions: set[int] = set()
            while not self.stop_event.is_set():
                still_pending = self._still_pending_releases(pending_releases)
                if not still_pending:
                    return True
                still_released = frozenset(still_pending)
                new_released = still_released - stopped_gone_partitions
                if new_released:
                    await self._stop_hosted_gone_agent_drains(new_released, deadline=deadline)
                    stopped_gone_partitions.update(new_released)
                in_part = self._agents_in_partitions(still_released)
                for hosted in in_part:
                    if hosted.subscription is not None:
                        try:
                            await hosted.subscription.unsubscribe()
                            hosted.subscription = None
                            hosted.subscription_failures = 0
                        except Exception:
                            self.logger.warning(
                                "Could not unsubscribe a handed-over agent's control address; retrying on close. "
                                "event=agent_host_handover_unsubscribe_failed runtime=%s agent=%s",
                                self.profile.runtime,
                                hosted.agent.id,
                                exc_info=True,
                            )
                    agent_id = str(hosted.agent.id)
                    if agent_id not in drained_ids:
                        try:
                            from custom_messages.contracts.worker_handback_v1 import (
                                WIND_DOWN_PARTITION_HANDOVER,
                            )

                            await self._drain_one(
                                hosted, reason, cause=WIND_DOWN_PARTITION_HANDOVER
                            )
                        except Exception:
                            self.logger.warning(
                                "Draining an agent for partition handover failed; continuing to deadline. "
                                "event=agent_host_handover_drain_failed runtime=%s agent=%s",
                                self.profile.runtime,
                                agent_id,
                                exc_info=True,
                            )
                        drained_ids.add(agent_id)
                holding = [hosted for hosted in in_part if await self._still_holds(hosted)]
                if not holding or self.host.clock() >= deadline:
                    break
                remaining = max(0.0, (deadline - self.host.clock()).total_seconds())
                if remaining <= 0.0:
                    break
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=min(self.drain_poll_seconds, remaining))
                except asyncio.TimeoutError:
                    pass

            if self.stop_event.is_set():
                return False

            still_pending = self._still_pending_releases(pending_releases)
            if not still_pending:
                return True
            still_released = frozenset(still_pending)

            # A5 / C08: Flush protocol 1 durable outboxes before closing handed-over sessions
            # so any task.handback / task.result emitted during step 2 is stored in JetStream.
            remaining_sec = max(0.5, (deadline - self.host.clock()).total_seconds())
            await self._drain_protocol1_outboxes(timeout_seconds=min(30.0, remaining_sec))

            # Close sessions of every agent in the still-released partition(s) as handed_over so placements survive step 4.
            closing_sessions: set[str] = set()
            for hosted in self._agents_in_partitions(still_released):
                if hosted.session is not None:
                    closing_sessions.add(hosted.session)
                await self._close(str(hosted.agent.id), "handed_over", hosted=hosted)
            while not self.stop_event.is_set() and any(s in self._pending_closes for s in closing_sessions):
                for session in list(closing_sessions):
                    if session in self._pending_closes:
                        await self._try_close(session)
                if not any(s in self._pending_closes for s in closing_sessions):
                    break
                if self.host.clock() >= deadline:
                    break
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=min(self.drain_poll_seconds, 0.5))
                except asyncio.TimeoutError:
                    pass

            if self.stop_event.is_set():
                return False

            # Step 3: under issued credentials, renew with a new NATS key omitting released partitions
            # (taking up any partitions gained during step 2, unless draining on another contract where
            # only partition-shrinking partial give-ups are allowed per C05). Under shared NATS login,
            # step 3 renews nothing.
            if getattr(self.host, "credentials_issued", False):
                desired = self.partitions.owned_by_host - self.partitions.rejected_partitions
                if self._draining is not None:
                    current = frozenset(getattr(self.host, "credential_partitions", frozenset()))
                    desired = current & desired
                ok = await self._renew_for_partitions(desired, rotate_nats_key=True, deadline=deadline)
                if not ok:
                    return False

            completed_now = self._still_pending_releases(still_pending)
            for p, rec in completed_now.items():
                self._completed_handovers[p] = (rec.assigned_at, rec.host_epoch)
            self.logger.info(
                "Finished partition handover steps 2-3. event=agent_host_partition_handover_done "
                "runtime=%s partitions=%s credentials_issued=%s",
                self.profile.runtime,
                sorted(still_released),
                bool(getattr(self.host, "credentials_issued", False)),
            )
            return True
        finally:
            self._handover_active = False

    def _reset_partition_refusal_tracking(self) -> None:
        self._last_partition_refusal_snapshot = None
        self._consecutive_partition_refusals = 0

    def _is_transient_partition_refusal(self, working: frozenset[int], refused: RequestRefused) -> bool:
        """Whether ``refused`` can be an ownership-changed race rather than a permanent structural refusal (C03)."""

        if refused.code != "invalid_body" or refused.at != "/body/partitions":
            return False
        if self.host is None or self.partitions is None:
            return False
        if getattr(self.host, "state", None) == "drained":
            return False
        identity = getattr(self.host, "identity", None)
        cert = getattr(identity, "certificate", None)
        if cert is None:
            return False
        roles = frozenset(getattr(cert, "roles", ()) or ())
        teams = tuple(getattr(cert, "teams", ()) or ())
        if not (roles & _PARTITION_OWNING_ROLES) or len(teams) != 1:
            return False
        count = self.partitions.partition_count_snapshot
        if not working or any(type(p) is not int or not 0 <= p < count for p in working):
            return False
        return True

    def _record_partition_ownership_race(self, working: frozenset[int], refused: RequestRefused) -> None:
        """Log a transient /body/partitions renewal race with bounded INFO -> WARNING -> ERROR escalation (A3, C03)."""

        assert self.partitions is not None
        snapshot = (
            working,
            self.partitions.owned_by_host,
            frozenset(self.partitions.released_by_host),
        )
        if snapshot == self._last_partition_refusal_snapshot:
            self._consecutive_partition_refusals += 1
        else:
            self._last_partition_refusal_snapshot = snapshot
            self._consecutive_partition_refusals = 1
        count = self._consecutive_partition_refusals
        if count == 1:
            self.logger.info(
                "Partition renewal was refused because partition ownership changed concurrently; "
                "retrying with updated ownership. event=agent_host_partition_renew_ownership_race "
                "runtime=%s partitions=%s consecutive=%s code=%s at=%s",
                self.profile.runtime,
                sorted(working),
                count,
                refused.code,
                refused.at,
            )
        elif count < _PARTITION_REFUSAL_ERROR_THRESHOLD:
            self.logger.warning(
                "Partition renewal was repeatedly refused for /body/partitions without a local ownership change; "
                "retrying. event=agent_host_partition_renew_ownership_race "
                "runtime=%s partitions=%s consecutive=%s code=%s at=%s",
                self.profile.runtime,
                sorted(working),
                count,
                refused.code,
                refused.at,
            )
        else:
            self.logger.error(
                "Partition renewal failed repeatedly for /body/partitions without a local ownership change; "
                "continuing to retry. event=agent_host_partition_renew_ownership_race "
                "runtime=%s partitions=%s consecutive=%s code=%s at=%s",
                self.profile.runtime,
                sorted(working),
                count,
                refused.code,
                refused.at,
                exc_info=refused,
            )

    async def _renew_for_partitions(
        self,
        desired: frozenset[int],
        *,
        rotate_nats_key: bool,
        deadline: Optional[datetime] = None,
    ) -> bool:
        """Renew the host's credential for ``desired`` partitions, stopping leaving gone-lead drains before key rotation."""

        assert self.host is not None and self.partitions is not None and self.stop_event is not None
        working = frozenset(desired)
        while not self.stop_event.is_set():
            current = frozenset(getattr(self.host, "credential_partitions", frozenset()))
            leaving = current - working
            if leaving:
                await self._stop_hosted_gone_agent_drains(leaving, deadline=deadline)
            step_rotate = rotate_nats_key or bool(leaving)
            try:
                outcome = await self.host.renew(partitions=sorted(working), rotate_nats_key=step_rotate)
            except RequestRefused as refused:
                if not self._is_transient_partition_refusal(working, refused):
                    raise
                self._record_partition_ownership_race(working, refused)
                return False
            if outcome.ok:
                self._reset_partition_refusal_tracking()
                self.partitions.refresh_usable()
                if self._credential_changed is not None:
                    self._credential_changed.set()
                return True
            if outcome.credential_too_large:
                newly_added = sorted(working - current)
                if newly_added:
                    drop = newly_added[-1]
                elif working:
                    drop = max(working)
                else:
                    self._reset_partition_refusal_tracking()
                    self.logger.error(
                        "Credential renewal exceeded max_credential_bytes even with no partitions; cannot shrink further. "
                        "event=agent_host_credential_too_large_empty runtime=%s message=%s",
                        self.profile.runtime,
                        outcome.message,
                    )
                    return False
                self.partitions.mark_rejected(drop)
                if self._credential_changed is not None:
                    self._credential_changed.set()
                self.logger.warning(
                    "Partition %s did not fit this host's NATS credential; marking it unhealthy and renewing without it. "
                    "event=agent_host_partition_credential_too_large runtime=%s partition=%s message=%s",
                    drop,
                    self.profile.runtime,
                    drop,
                    outcome.message,
                )
                working = working - {drop}
                continue
            self._reset_partition_refusal_tracking()
            return False
        return False

    def _collect_protocol1_outboxes(self) -> list[Any]:
        """Collect all protocol 1 durable outboxes owned by this host and its hosted agents."""

        outboxes: list[Any] = []
        seen: set[int] = set()
        if self._work_outbox is not None:
            seen.add(id(self._work_outbox))
            outboxes.append(self._work_outbox)
        for hosted in list(self.agents.values()):
            bridge = hosted.agent.protocol1.work_bridge
            outbox = getattr(bridge, "outbox", None)
            if outbox is not None and id(outbox) not in seen:
                seen.add(id(outbox))
                outboxes.append(outbox)
        return outboxes

    async def _drain_protocol1_outboxes(self, *, timeout_seconds: float = 30.0) -> bool:
        """Flush all protocol 1 durable outboxes in a bounded loop until empty or timeout (A5, C08).

        Returns ``True`` when every outbox reached zero pending entries (confirmed stored in
        JetStream), ``False`` if stopped or timed out with entries still pending.
        """

        outboxes = self._collect_protocol1_outboxes()
        if not outboxes:
            return True
        deadline = asyncio.get_running_loop().time() + max(0.1, float(timeout_seconds))
        stop_event = self.stop_event
        while True:
            for outbox in outboxes:
                drain_once = getattr(outbox, "drain_once", None)
                if callable(drain_once):
                    try:
                        await drain_once()
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - transient NATS error; retry until deadline
                        self.logger.warning(
                            "Protocol 1 outbox drain_once failed during contract drain; retrying until deadline. "
                            "event=agent_host_outbox_drain_retry runtime=%s error=%s",
                            self.profile.runtime,
                            exc,
                        )
                wait_in_flight = getattr(outbox, "wait_in_flight", None)
                if callable(wait_in_flight):
                    try:
                        await wait_in_flight(timeout=5.0)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        _LOGGER.debug("Ignoring outbox wait_in_flight error during drain: %s", exc)

            pending_total = 0
            for outbox in outboxes:
                backlog_fn = getattr(outbox, "pending_backlog", None)
                if callable(backlog_fn):
                    try:
                        backlog = await asyncio.to_thread(backlog_fn)
                        pending_total += int(getattr(backlog, "count", 0) or 0)
                    except Exception:  # noqa: BLE001
                        pending_total += 1
            if pending_total == 0:
                return True
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0.0 or (stop_event is not None and stop_event.is_set()):
                self.logger.warning(
                    "Protocol 1 durable outbox still has %d unsent entry/entries after drain wait; "
                    "proceeding with session close. event=agent_host_outbox_drain_timeout runtime=%s pending=%d",
                    pending_total,
                    self.profile.runtime,
                    pending_total,
                )
                return False
            wait_step = min(self.drain_poll_seconds, remaining, 0.25)
            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=wait_step)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(wait_step)

    # -- another contract (module docstring) ---------------------------------------------

    def _other_contract(self, theirs: str) -> None:
        """On the host's loop: the process runs another contract than the installation's ``theirs``; drain once."""

        if self._draining is None and self.loop is not None:
            self._draining = self._spawn(lambda: self._drain(theirs), "drain")
            self.drain_started_event.set()

    async def _drain(self, theirs: str) -> None:
        """Drain every agent, then give them up once none holds work (module docstring)."""

        assert self.host is not None and self.stop_event is not None
        joined = self.host.live is not None
        reason = (f"Its process runs another message contract ({self.host.contract_sha256}) than its installation "
                  f"({theirs}).")
        from custom_messages.contracts.worker_handback_v1 import WIND_DOWN_OTHER_CONTRACT

        for hosted in list(self.agents.values()):
            await self._drain_one(hosted, reason, cause=WIND_DOWN_OTHER_CONTRACT)
        # Stop taking work even when publishing the host's status fails.
        if joined:
            await self.host.drain()
        last_holding_warn_at: Optional[float] = None
        last_holding_agents: Optional[tuple[str, ...]] = None
        while not self.stop_event.is_set():
            holding = [str(hosted.agent.id) for hosted in list(self.agents.values()) if await self._still_holds(hosted)]
            if not holding:
                break
            now_mono = asyncio.get_running_loop().time()
            holding_key = tuple(sorted(holding))
            if (
                last_holding_warn_at is None
                or holding_key != last_holding_agents
                or (now_mono - last_holding_warn_at) >= 30.0
            ):
                last_holding_warn_at = now_mono
                last_holding_agents = holding_key
                self.logger.warning(
                    "Agents still hold work while the process drains; waiting before closing sessions (C50). "
                    "event=agent_host_drain_waiting_on_agents runtime=%s agents=%s",
                    self.profile.runtime,
                    ",".join(holding),
                )
            else:
                self.logger.debug("Agents still hold work while the process drains. runtime=%s agents=%s",
                                  self.profile.runtime, ",".join(holding))
            try:
                await asyncio.wait_for(self.stop_event.wait(), timeout=self.drain_poll_seconds)
            except asyncio.TimeoutError:
                pass
        if self.stop_event.is_set():
            return
        if not joined:
            self.logger.warning("The process drained; it never joined, so it holds no session. "
                                "event=agent_host_drained runtime=%s", self.profile.runtime)
            return
        # A5 / C08: Drain every protocol 1 durable outbox until empty (bounded) so all task.handback
        # and task.result frames are confirmed stored in JetStream before sessions close!
        await self._drain_protocol1_outboxes(timeout_seconds=30.0)
        for agent_id in list(self.agents):
            await self._close(agent_id, "exited")
        for session in list(self._pending_closes):
            await self._try_close(session)
        if self._pending_closes:
            raise RuntimeError("Session closes still need to finish before this host gives up its agents.")
        await self.host.finish_drain()
        self.logger.warning("The process drained and gave up its agents. event=agent_host_drained runtime=%s",
                            self.profile.runtime)

    async def _drain_one(
        self,
        hosted: _HostedAgent,
        reason: Optional[str] = None,
        *,
        cause: Optional[str] = None,
    ) -> None:
        """Start draining one agent on its own loop, once."""

        if hosted.draining:
            return
        assert self.host is not None
        reason = reason or (f"Its process runs another message contract ({self.host.contract_sha256}) than its "
                            f"installation ({self.host.installation_contract}).")
        drain_cause: WindDownCause
        if cause == WIND_DOWN_PARTITION_HANDOVER:
            drain_cause = WIND_DOWN_PARTITION_HANDOVER
        elif cause == WIND_DOWN_LEASE_LOST:
            drain_cause = WIND_DOWN_LEASE_LOST
        else:
            drain_cause = WIND_DOWN_OTHER_CONTRACT
        await self._on_agent_loop_result(
            hosted, lambda: self.drain_agent(hosted.agent, reason, cause=drain_cause)
        )
        hosted.draining = True

    async def _still_holds(self, hosted: _HostedAgent) -> bool:
        """Whether the agent holds work, asked on its own loop; an agent that cannot tell counts as holding it."""

        try:
            return bool(await self._on_agent_loop_result(hosted, lambda: self.holds_work(hosted.agent)))
        except (Exception, asyncio.CancelledError):
            current = asyncio.current_task()
            assert current is not None
            if current.cancelling():
                raise
            exited = hosted.agent.should_exit
            if exited is not None and exited.is_set():
                return False
            if not hosted.holds_work_failed:
                hosted.holds_work_failed = True
                self.logger.exception("Whether an agent still holds work could not be read; the process keeps it "
                                      "until it can. event=agent_host_holds_work_failed runtime=%s agent=%s",
                                      self.profile.runtime, hosted.agent.id)
            return True

    async def _on_agent_loop_result(self, hosted: _HostedAgent, work: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
        agent_loop = hosted.agent.turn_execution.runtime_loop
        if agent_loop is None or agent_loop is asyncio.get_running_loop():
            return await work()
        if agent_loop.is_closed() or not agent_loop.is_running():
            raise RuntimeError("The agent's event loop is no longer running.")
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(work(), agent_loop))


def agent_record_state(agent: _HostStateAgent) -> tuple[str, bool]:
    """The agent's state for its record: paused, busy or idle, and whether it accepts work.

    A worker winding down after a lost launch lease takes no work, nor does an agent whose
    process runs another message contract (``custom_agents.contract_drain``).
    """

    from custom_agents.contract_drain_state import is_contract_draining
    from custom_agents.lease_loss_wind_down import is_winding_down

    if getattr(agent, "paused", False):
        state = "paused"
    elif getattr(agent, "is_executing", False):
        state = "busy"
    else:
        state = "idle"
    if not agent.protocol1.worker_ready:
        return "starting", False
    return state, state != "paused" and not is_winding_down(agent) and not is_contract_draining(agent)


def report_agent_state(agent: _HostStateAgent) -> None:
    """Tell this process's host the agent's state and the people's requests its turns run for
    (``custom_agents.working_requests``); it writes the record when either changed."""

    from custom_agents.working_requests import working_request_ids

    host = process_host()
    if host is None or not callable(getattr(host, "report", None)):
        return
    try:
        requests = working_request_ids(agent)
    except Exception:  # the state is still reported, with no requests (plan review C01)
        requests = ()
        host.logger.warning("The requests an agent works for could not be read; its record leaves them out. "
                            "event=agent_state_requests_failed agent=%s", getattr(agent, "id", None), exc_info=True)
    try:
        host.report(str(agent.id), *agent_record_state(agent), requests)
    except Exception:
        host.logger.warning("An agent's state could not be reported to its host. event=agent_state_report_failed "
                            "agent=%s", getattr(agent, "id", None), exc_info=True)


def report_restored_work(agent: Any) -> Optional[asyncio.Task[None]]:
    """After the agent restored its saved work (``UniversalAgent._connect_nats``): check what it delegated by name.

    Starts one task on the agent's own loop and returns it at once: the task waits until
    this process has read the team's view (``AgentProcessHost.view_read``), then fails each
    of the agent's waiting by-name subtasks whose target left for good while it was down
    (``custom_agents.team_directory.check_departed_targets``). Started by the agent, it
    covers both orders: restored before the view is read, or after. Nothing without a host.
    """

    host = process_host()
    if not isinstance(host, AgentProcessHost):
        return None
    from custom_agents.team_directory import check_departed_targets

    async def check() -> None:
        team_agents = await host.view_read()
        if team_agents is not None:
            await check_departed_targets(agent, team_agents)

    def done(task: asyncio.Task[None]) -> None:
        _DEPARTURE_CHECKS.discard(task)
        if not task.cancelled() and task.exception() is not None:
            host.logger.error("An agent could not check its delegated work against agents that left while it was "
                              "down; that work is left to the subtask watchdog. event=team_exit_recovery_failed "
                              "agent=%s", getattr(agent, "id", None), exc_info=task.exception())

    task = asyncio.get_running_loop().create_task(check(), name=f"departed_targets_{getattr(agent, 'id', '')}")
    _DEPARTURE_CHECKS.add(task)  # held until it ends: a loop keeps only weak references to its tasks
    task.add_done_callback(done)
    return task


async def _first_of(*events: asyncio.Event) -> None:
    """Wait until any of ``events`` is set."""

    waits = [asyncio.ensure_future(event.wait()) for event in events]
    try:
        await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for wait in waits:
            wait.cancel()


def agent_definition_sha256(agent: _HostDefinitionAgent) -> str:
    """The agent's definition digest for its placement: the launch digest of its type's definition."""

    from runtime_settings.schedule_definition_rules import launch_definition_digest

    runtime = agent.protocol1.local_team_runtime
    definition = runtime.resolve_definition(agent.named_agent_type) if runtime is not None else None
    if not isinstance(definition, dict):
        # Every type the team runs has a definition; without one the placement names the type alone.
        definition = {"named_agent_type": agent.named_agent_type}
    return definition_sha256(launch_definition_digest(definition))


def _bind_adapter_connection(host: AgentProcessHost, adapter: Any) -> Any:
    """Attach ``adapter`` to ``host`` if unset and return its live NATS connection, or ``None`` if not yet connected."""

    if host.adapter is None:
        host.adapter = adapter
    try:
        return adapter.nats_connection
    except RuntimeError:
        return None


async def assign_partition_agent_id(agent: Any, adapter: Any) -> None:
    """Before subscribing or attaching a lead/startup agent, resolve its stable partition-scoped ID.

    Explicit operator-pinned IDs (``"id" in agent.model_fields_set``) and dynamically launched
    workers (``agent.protocol1.worker_launch is not None``, already drawn at launch time) keep their ID.
    Configured agents (TeamLead and configured startup workers) read their persisted active ID
    before waiting on partitions so slow partition startup never falls back to a random ID (C12).
    """

    host = process_host()
    if not isinstance(host, AgentProcessHost) or host.team != getattr(agent, "team_id", None):
        return
    if "id" in getattr(agent, "model_fields_set", set()) or agent.protocol1.worker_launch is not None:
        return
    nc = _bind_adapter_connection(host, adapter)
    if nc is not None:
        host.ensure_started(nc)
    else:
        host.ensure_started(None, adapter=adapter)

    from custom_agents.stable_agent_identity import (
        get_persisted_active_stable_agent_id,
        resolve_stable_agent_id,
    )

    host_runtime = str(getattr(getattr(host, "profile", None), "runtime", "") or "")
    persisted = await asyncio.to_thread(
        get_persisted_active_stable_agent_id,
        agent,
        host_runtime=host_runtime,
    )
    usable = await host.wait_for_usable_partition()

    resolution: Any = None
    if persisted is not None:
        # C12 + C17: Always adopt the persisted ID provisionally so a slow start never keeps a
        # random boot ID, and whenever the host has joined (or finishes joining) run
        # resolve_stable_agent_id even if wait_for_usable_partition() returned empty so
        # pending/lost partition classification and atomic reassignment (C01/C14) run before attach.
        if host.partitions is None and host.loop is not None and not host.loop.is_closed() and host.joined_event is not None:
            async def _wait_for_join() -> None:
                assert host.joined_event is not None and host.stop_event is not None
                if not host.joined_event.is_set() and not host.stop_event.is_set() and not host.drain_started_event.is_set():
                    await _first_of(host.joined_event, host.drain_started_event, host.stop_event)

            should_exit = agent.should_exit
            if isinstance(should_exit, asyncio.Event) and should_exit.is_set():
                return
            try:
                join_future = asyncio.run_coroutine_threadsafe(_wait_for_join(), host.loop)
                wrapped_join = asyncio.wrap_future(join_future)
                if isinstance(should_exit, asyncio.Event):
                    exit_task: asyncio.Task[Any] = asyncio.create_task(should_exit.wait())
                    wait_set: set[asyncio.Future[Any]] = {wrapped_join, exit_task}
                    try:
                        done, pending = await asyncio.wait(
                            wait_set,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                    finally:
                        if not exit_task.done():
                            exit_task.cancel()
                            try:
                                await exit_task
                            except asyncio.CancelledError:
                                pass
                    if should_exit.is_set() and wrapped_join not in done:
                        join_future.cancel()
                        for task in pending:
                            task.cancel()
                        return
                    if wrapped_join in done:
                        wrapped_join.result()
                else:
                    await wrapped_join
            except Exception:
                host.logger.warning(
                    "Could not wait for host join before stable agent ID resolution; keeping persisted ID. "
                    "event=stable_agent_id_join_wait_failed team=%s slot=%s persisted_agent_id=%s",
                    host.team,
                    persisted.identity_slot,
                    persisted.agent_id,
                    exc_info=True,
                )
            if isinstance(should_exit, asyncio.Event) and should_exit.is_set():
                return
        if host.partitions is None:
            new_agent_id = persisted.agent_id
            host.logger.info(
                "Adopted persisted stable agent ID before host partition tracker was ready. "
                "event=stable_agent_id_adopted_before_partitions team=%s slot=%s agent_id=%s",
                host.team,
                persisted.identity_slot,
                new_agent_id,
            )
        else:
            try:
                resolution = await resolve_stable_agent_id(agent, host, logger=host.logger)
            except Exception:
                host.logger.error(
                    "Failed to resolve persisted stable agent ID; refusing silent fallback to a random ID. "
                    "event=stable_agent_id_resolution_failed team=%s slot=%s persisted_agent_id=%s",
                    host.team,
                    persisted.identity_slot,
                    persisted.agent_id,
                    exc_info=True,
                )
                raise
            new_agent_id = resolution.agent_id if resolution is not None else persisted.agent_id
    else:
        if not usable or host.partitions is None:
            return
        try:
            resolution = await resolve_stable_agent_id(agent, host, logger=host.logger)
        except Exception:
            host.logger.warning(
                "Could not persist initial stable agent ID; falling back to partition-scoped draw. "
                "event=stable_agent_id_resolution_failed agent=%s",
                getattr(agent, "id", None),
                exc_info=True,
            )
            resolution = None
        if resolution is not None:
            new_agent_id = resolution.agent_id
        else:
            count = host.partitions.partition_count_snapshot
            current_id = str(getattr(agent, "id", "") or "")
            if current_id and agent_partition(host.team, current_id, count) in usable:
                return
            try:
                new_agent_id = host.draw_agent_id(prefix="agent")
            except Exception:
                host.logger.warning(
                    "Could not draw a partition-scoped startup agent ID; keeping initial ID. "
                    "event=agent_host_startup_id_fallback agent=%s",
                    getattr(agent, "id", None),
                    exc_info=True,
                )
                return
    pending_unowned_claim = bool(
        resolution is not None
        and resolution.partition is not None
        and resolution.partition not in usable
    )
    try:
        setattr(agent, "_protocol1_pending_unowned_claim", pending_unowned_claim)
    except (AttributeError, TypeError):
        pass
    if new_agent_id == str(getattr(agent, "id", "") or ""):
        return
    adopt = getattr(agent, "adopt_agent_id", None)
    if callable(adopt):
        adopt(new_agent_id)
    else:
        agent.id = new_agent_id


async def _await_future_or_exit(
    fut: concurrent.futures.Future[Any],
    should_exit: Any,
    timeout_seconds: float,
) -> None:
    if fut.done():
        return
    wrapped = asyncio.wrap_future(fut)
    if isinstance(should_exit, asyncio.Event):
        exit_task: asyncio.Task[Any] = asyncio.create_task(should_exit.wait())
        try:
            await asyncio.wait(
                {wrapped, exit_task},
                timeout=max(0.0, float(timeout_seconds)),
                return_when=asyncio.FIRST_COMPLETED,
            )
        finally:
            if not exit_task.done():
                exit_task.cancel()
                try:
                    await exit_task
                except asyncio.CancelledError:
                    pass
        return
    try:
        await asyncio.wait_for(wrapped, timeout=max(0.0, float(timeout_seconds)))
    except asyncio.TimeoutError:
        pass


async def _freeze_runtime_identity_atomically(agent: Any, *, rename_grace_seconds: float = 5.0) -> None:
    """Atomically set ``_runtime_identity_frozen=True`` without racing an in-progress C07 rename (F3)."""

    lock = getattr(agent, "_protocol1_identity_lock", None)
    should_exit = agent.should_exit
    deadline = asyncio.get_running_loop().time() + max(0.0, float(rename_grace_seconds))
    while True:
        if isinstance(lock, threading.Lock):
            with lock:
                renaming = bool(getattr(agent, "_runtime_identity_renaming", False))
                if not renaming:
                    setattr(agent, "_runtime_identity_frozen", True)
                    return
        else:
            setattr(agent, "_runtime_identity_frozen", True)
            return
        if isinstance(should_exit, asyncio.Event) and should_exit.is_set():
            return
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0.0:
            with lock:
                still_renaming = bool(getattr(agent, "_runtime_identity_renaming", False))
                setattr(agent, "_runtime_identity_frozen", True)
            if still_renaming:
                _LOGGER.warning(
                    "Forced runtime identity freeze while an in-place stable-ID rename was still active; "
                    "the pending rename will be rejected on the agent loop. "
                    "event=agent_runtime_identity_freeze_forced_during_rename agent=%s grace_seconds=%.2f",
                    getattr(agent, "id", None),
                    float(rename_grace_seconds),
                )
            return
        await asyncio.sleep(min(0.01, remaining))


async def wait_for_initial_identity_settlement(
    agent: Any,
    *,
    timeout_seconds: float = 6.0,
    freeze: bool = False,
) -> None:
    """Boundedly wait for an unowned-partition stable ID claim to settle before loading ID-keyed state (C09, F3)."""

    try:
        if bool(getattr(agent, "_protocol1_pending_unowned_claim", False)):
            fut = getattr(agent, "_protocol1_identity_settled", None)
            should_exit = agent.should_exit
            if (
                isinstance(fut, concurrent.futures.Future)
                and not fut.done()
                and not (isinstance(should_exit, asyncio.Event) and should_exit.is_set())
            ):
                await _await_future_or_exit(fut, should_exit, timeout_seconds)
    finally:
        try:
            setattr(agent, "_protocol1_pending_unowned_claim", False)
        except (AttributeError, TypeError):
            pass
    if freeze:
        await _freeze_runtime_identity_atomically(agent)


def attach_agent(agent: Any, adapter: Any) -> None:
    """After the agent's connection opens: join this process's host with it (returns at once)."""

    host = process_host()
    if not isinstance(host, AgentProcessHost):
        return
    try:
        work_bridge = agent.protocol1.work_bridge
        if work_bridge is None and getattr(agent, "task_manager", None) is not None and getattr(agent, "deferred_inbox", None) is not None:
            from custom_agents.contract_drain_state import is_contract_draining
            from custom_agents._ports import PENDING_WORK_RUNTIME_PORT
            from custom_agents.pool_intake import mailbox_has_room
            from custom_agents.protocol1_work import (
                build_agent_protocol1_work_bridge,
                default_reply_edge_for_team,
                dispatch_protocol1_outbound,
            )

            from custom_agents.lease_loss_wind_down import is_winding_down

            def _build_work_bridge() -> Any:
                gone_ids = tuple(getattr(agent, "_recovered_previous_agent_ids", ()) or ())
                return build_agent_protocol1_work_bridge(
                    agent,
                    host,
                    inbox_ready=lambda: (
                        not is_contract_draining(agent)
                        and not is_winding_down(agent)
                        and mailbox_has_room(agent)
                    ),
                    on_admitted=lambda: PENDING_WORK_RUNTIME_PORT.require().schedule_pending_work(agent),
                    gone_agent_ids=gone_ids if getattr(agent, "is_team_lead", False) else (),
                    on_stopped=getattr(adapter, "record_stopped_receiver", None),
                    on_started=getattr(adapter, "clear_stopped_receiver", None),
                    is_closing=lambda: bool(getattr(adapter, "is_closing", False)),
                )

            work_bridge = _build_work_bridge()
            agent.protocol1.work_bridge = work_bridge
            rebuild_bridge: Optional[Callable[[], Any]] = _build_work_bridge
            if not agent.protocol1.default_edge:
                agent.protocol1.default_edge = default_reply_edge_for_team(
                    host.layout, str(getattr(agent, "team_id", "") or host.team)
                )
            set_dispatcher = getattr(
                getattr(agent, "team_comms", None), "set_protocol1_outbound_dispatcher", None
            )
            if callable(set_dispatcher):
                set_dispatcher(
                    lambda env, route: dispatch_protocol1_outbound(
                        agent, envelope=env, routing_key=route
                    )
                )
        else:
            rebuild_bridge = None
        nc = _bind_adapter_connection(host, adapter)
        if nc is not None:
            host.attach(
                agent,
                agent_type=str(agent.named_agent_type),
                definition=agent_definition_sha256(agent),
                nc=nc,
                state=agent_record_state(agent),
                work_bridge=work_bridge,
                rebuild_work_bridge=rebuild_bridge,
            )
        else:
            host.attach(
                agent,
                agent_type=str(agent.named_agent_type),
                definition=agent_definition_sha256(agent),
                nc=None,
                adapter=adapter,
                state=agent_record_state(agent),
                work_bridge=work_bridge,
                rebuild_work_bridge=rebuild_bridge,
            )
    except Exception:
        host.logger.exception("An agent could not join this process's protocol 1 host. event=agent_host_attach_failed "
                              "agent=%s", getattr(agent, "id", None))


async def detach_agent(agent: Any, *, timeout_seconds: float = 5.0) -> None:
    """Before the agent's connection closes: close its session; the host's own agent stops the host."""

    host = process_host()
    if not isinstance(host, AgentProcessHost) or host.loop is None:
        return
    try:
        if host.loop is asyncio.get_running_loop():
            if agent.turn_execution.runtime_loop is host.loop:
                # The host's owning loop is shutting down; stop every hosted session before
                # adapter.close() closes the shared NATS connection underneath active receivers.
                await asyncio.wait_for(host.stop(), timeout=timeout_seconds)
            else:
                await asyncio.wait_for(host._close(str(agent.id), "exited"), timeout=timeout_seconds)
            return
        future = host.detach(str(agent.id))
        if future is not None:
            await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout_seconds)
    except Exception:
        host.logger.warning("An agent's protocol 1 session was not closed as it left; the host's next start closes it. "
                            "event=agent_host_detach_failed agent=%s", getattr(agent, "id", None), exc_info=True)


def process_host_for(runtime: str, layout: InstanceLayout, team: str, *, is_lead: bool, agent_type: str,
                     worker_pools: Any) -> AgentProcessHost:
    """This agent process's host, as the launcher listed it (``docker.message_hosts``).

    The team lead's host asks for the instance's agent types (the catalog this process
    loads, read again for a type a session was refused for) and a session for the lead and
    each worker; a startup agent's host for its one agent. Relayed people's commands are answered with ``custom_agents.relayed_task_controls``.
    """

    from custom_agents.agent_catalog import load_agent_catalog
    from custom_agents.live_controls import EVENT_HANDLERS, LIVE_CONTROL_HANDLERS
    from custom_agents.relayed_task_controls import RELAYED_HANDLERS
    from custom_transport.protocol1.joining import certificate_agent_types
    from installation_authority.expected_hosts import read_expected_hosts
    from runtime_settings.worker_pools import WorkerPoolsConfig

    catalog_types: Optional[Callable[[], Iterable[str]]] = None
    if is_lead:
        types = certificate_agent_types(load_agent_catalog().agent_types, _LOGGER)
        # The limit the launcher listed (the expected-hosts file names public keys only), so the join
        # never asks for more than was listed; computed the launcher's way when there is no entry yet.
        listed = read_expected_hosts(layout.trust_expected_hosts_path).get(runtime)
        limit = listed.session_limit if listed is not None else lead_session_limit(
            WorkerPoolsConfig.model_validate(dict(worker_pools or {})))
        profile = lead_host_profile(team, types, limit)
        # Read again when a type is refused: specialists created while the process runs.
        catalog_types = lambda: load_agent_catalog().agent_types  # noqa: E731
    else:
        profile = startup_agent_host_profile(team, runtime, agent_type)
    if profile.runtime != runtime:
        raise ValueError(f"the launcher named this host {runtime!r}, but its profile is {profile.runtime!r}")
    return AgentProcessHost(layout, profile, team, handlers={**RELAYED_HANDLERS, **LIVE_CONTROL_HANDLERS},
                            event_handlers=dict(EVENT_HANDLERS), catalog_types=catalog_types)


def lead_session_limit(pools: Any) -> int:
    """Sessions the team lead's host may hold: the lead and every worker the team may run."""

    return int(pools.max_total_workers_per_team) + 1

