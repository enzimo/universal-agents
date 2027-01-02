"""The installation authority's work: topology, certificates, revocations and the bootstrap bundle.

Rules from the message contract's README ("Installation traffic", "Trust over time",
"Stored outcomes") and the registry's write rules for ``certificate`` and ``revocations``:

- **Certificates** last 30 days and name what the join asked for, never more. A host
  that asks again with the keys its newest certificate holds, for the same grants, gets
  that certificate back while more than a third of its life is left; otherwise, when it
  asks for other grants, and on a renewal, it gets a new one with the next membership epoch
  that ``replaces`` the old one. A renewal's certificate replaces the certificate that
  signed the renewal. A host whose key is revoked gets none. A renewal whose profile gives
  up every agent (``HostProfile.giving_up``) gets a certificate that grants no agent types
  and no sessions. Every certificate states the profile it grants (``profile_sha256``).
- **The launcher's list decides.** Only a host the launcher listed in
  ``expected-hosts.json`` (runtime, key, connection class, deployment) gets a certificate,
  for no more than the list allows: at its join, and again at each renewal, so a host the
  list no longer covers cannot extend its old grants (``not_allowed``). A renewal that only
  gives up agents is answered without the list: it needs no approval to hold less.
- **Renewals are carried out once.** A renewal's answer is stored under its retry key (the
  host's runtime and its ``renew_id``) for 7 days, before the reply; a host whose reply was
  lost retries with the same id and gets the same certificate. A renewal that rotates to the
  key of the certificate that already replaced the signing one gets that certificate.
- **Another contract** (README "Versions"). While the label is a pre-release, a join or
  renewal that names another contract digest is read for that digest before the rest of
  its body (``verify_frame`` marks it ``other_contract``) and answered ``protocol_mismatch``,
  naming the digest the authority runs, so the host learns why rather than a refusal of a
  body another contract shaped. The one exception is a renewal that only gives up the
  host's agents: the host then hands its agents over, so it is answered when this
  revision can read it (its body fits this contract, names the certificate that signs it
  and keeps its keys). There are no worker pools yet, so there is nothing else to give up.
- **Kept current by the wall clock.** Every minute the authority checks its records by the
  wall clock, not by how long it slept (a laptop or a paused virtual machine sleeps): it
  signs the revocations record again once it is six hours old (it lasts 24 hours, with a
  sequence above every one before it and at least its issue time in milliseconds), renews
  its own certificate at two thirds of its life and signs with the new one from then on,
  and forgets old certificates once a day, deleting them from ``UA1_CERTS`` (revoked ones
  stay). A step that fails is tried again a minute later, except the forgetting, which
  notes the day it ran before it starts and so runs again the next day. When its NATS
  connection has closed for good it stops (``AuthorityDisconnected``), so its supervisor sees it.
- **Only its own records count.** Every record read back from ``UA1_CERTS`` is verified
  against the authority's own key as defense in depth alongside operator-mode permissions, so
  any of them can write ``UA1_CERTS``. The authority uses a record it reads there (the
  revocations record to sign again, a certificate to hand back) only when it verifies
  against the authority's own key; it never signs again what does not verify. It signs
  the next revocations record from the newest one it verified: the bucket's, the
  bootstrap bundle's, the copy it keeps (``ledger.IssueLedger``), the ones its trust
  store keeps (``trust-state.json``) or the one it signed last. When the bucket holds a record that does not verify and it has verified none, it
  does not start (``RevocationsUnverified``): an empty list would accept every revoked
  host again.
- **What it keeps itself.** The bucket can lose a key while the trust folder survives, so
  the authority keeps the highest epoch it issued per runtime, the renewals' answers and the
  newest revocations record in its own trust folder (``ledger.IssueLedger``). Each record
  is checked by its own trust store, then kept there, and only then written to the bucket,
  so nothing the authority would refuse itself is ever published.
- **The bootstrap bundle** carries the authority keys, the installation's partition
  count, the authority's own certificate and the newest revocations record, so a host can
  check a join reply before it has a certificate. The launcher writes the count from the
  saved settings; the authority refuses to start when its own setting differs, before it
  changes anything (``PartitionCountMismatch``). The authority writes its records into the
  bundle just before it serves, so every reply it signs comes from a certificate the
  bundle already holds; a host that joins in between waits for the authority to answer
  (``joining.join``).
- **Topology.** Before anything else changes, the authority creates and keeps current
  every team's work and dead-letter streams and their team consumers (``queues``), with the
  instance's byte limits, per-subject cap and replica count, and refuses to start when they
  cannot be (another partition count, a lowered cap that would drop messages, no room);
  then the key-value buckets, with the same replica count. Agents' consumers follow
  placements; nothing publishes to the streams yet.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence

import rfc8785
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from nats.js.errors import KeyNotFoundError
from pydantic import MISSING, ValidationError

from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.frame import (
    Receiver,
    VerifiedFrame,
    body_model,
    expected_idempotency_key,
    wire_dump,
    wire_optional,
)
from custom_messages.wire.kinds import (
    CLOCK_SKEW_SECONDS,
    CONTRACT_SHA256,
    INSTALLATION_SCOPE,
    KINDS,
    PROTOCOL,
    SINGLE_TEAM_ROLES,
)
from custom_messages.wire.models import (
    ExternalPeersDecideBody,
    ExternalPeersListBody,
    ExternalPeersProposeBody,
    ExternalPeersRecommendBody,
    ExternalPeersRevokeBody,
    FederationDecideBody,
    FederationInvitesCreateBody,
    FederationInvitesListBody,
    FederationInvitesRevokeBody,
    FederationListBody,
    FederationProposeBody,
    FederationRecommendBody,
    FederationRevokeBody,
    HostInvitesCreateBody,
    HostInvitesListBody,
    HostInvitesRevokeBody,
    HostJoinBody,
    HostJoinsDecideBody,
    HostJoinsListBody,
    HostJoinsRecommendBody,
    HostRenewBody,
    HostsRetireBody,
    TeamLinksListBody,
    TeamLinksRevokeBody,
    TeamLinksSetBody,
)
from custom_messages.wire.partitions import OWNED, RELEASED, check_partition_count
from custom_messages.wire.permissions import HostPlacement, roles_permissions
from custom_messages.wire.queues import QueueLimits
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import (
    CERTIFICATE,
    PARTITION_OWNER,
    PLACEMENT,
    AuthorityKey,
    HostCertificate,
    TrustStore,
    kept_for,
    sign_state,
)
from custom_messages.wire.values import parse_timestamp
from custom_transport.protocol1.bootstrap import BootstrapBundle, read_bundle, write_bundle
from custom_transport.protocol1.bucket_reads import list_keys, retry_kv_no_responders
from custom_transport.protocol1.contract_files import max_credential_bytes, role_permissions, transport
from custom_transport.protocol1.dead_letters import (
    DEFAULT_NEAR_EXPIRY_MARGIN_SECONDS,
    DeadLetterSetter,
    DeliveryAdvisoryWatch,
    NearExpiryMessage,
    SweepSummary,
    dlq_advisory_authority_consumer_name,
    sweep_exhausted_streams,
)
from custom_transport.protocol1.mapping_check import PartitionMappingError, check_partition_mapping
from custom_transport.protocol1.host_keys import AuthorityKeys, HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.joining import (
    AUTHORITY_RUNTIME as AUTHORITY_RUNTIME,
    AUTHORITY_SERVICE_ID,
    HostProfile,
    certificate_agent_types,
)
from custom_transport.protocol1.live import (
    LiveHost,
    ReplyWithAfterFlush,
    Unsupported,
    current_reply_subject,
    utc_now,
)
from custom_transport.protocol1.nats_jwt import NatsSigningKey, encode_user_jwt, user_credential_bytes
from custom_transport.protocol1.nats_revocations_signal import (
    SIGNAL_RESIGN_INTERVAL,
    NatsRevocationsSignalError,
    read_verified_nats_revocations_signal,
    write_nats_revocations_signal,
)
from custom_transport.protocol1.nkeys import public_key_bytes
from custom_transport.protocol1.state_records import StateRecords, require_record_key, rising_sequence
from custom_transport.protocol1.trust_state import PersistentTrustStore
from default_values import TRANSPORT_DEFAULTS
from installation_authority.expected_hosts import (
    ExpectedHost,
    edge_conflict_for_host,
    read_expected_hosts,
    validate_expected_host_edges,
)
from installation_authority.federation import (
    FederationStore,
    validate_federation_scope,
)
from installation_authority.joins import (
    DEFAULT_RETRY_AFTER_SECONDS,
    HostJoinStore,
    validate_scope_bounds,
)
from installation_authority.ledger import ISSUED_FILENAME, IssueLedger
from installation_authority.placements import PlacedConsumers, ReleasedPartitionWatcher
from installation_authority.queues import QueueTopology
from installation_authority.refusals import AuthorityStartRefused
from installation_authority.revocation import LifetimeWaitRevoker, NatsRevoker, RevocationOutcome
from release_version import release_version
from ua_kernel.instance_layout import InstanceLayout
from ua_kernel.protocol_features import (
    FEDERATION_INACTIVE_MESSAGE,
    REMOTE_HOSTS_INACTIVE_MESSAGE,
    federation_active,
    remote_hosts_active,
)

AUTHORITY_ROLE = "installation_authority"
CERTIFICATE_LIFETIME = timedelta(days=30)
# Plan 13B.3: certificates are renewed at two thirds of their life; the authority renews its own the same way.
CERTIFICATE_RENEWAL_SHARE = 2 / 3
REVOCATIONS_LIFETIME = timedelta(hours=24)
REVOCATIONS_RESIGN_INTERVAL = timedelta(hours=6)
# How often the authority checks its records by the wall clock, and so how soon a failed
# step is tried again and how late after waking from sleep a stale record is signed again.
UPKEEP_INTERVAL = timedelta(minutes=1)
# README "Forgetting": a receiver forgets at least daily.
FORGET_INTERVAL = timedelta(days=1)
# CRIT-1 sweep interval for each served team's UA1_TEAM_WORK_<team> stream (A4).
DLQ_SWEEP_INTERVAL = timedelta(minutes=5)
CERTIFICATES_BUCKET = "UA1_CERTS"
PLACEMENT_BUCKET = "UA1_PLACEMENT"
_PARTITION_OWNING_ROLES = frozenset({"lead_host", "worker_host"})
# revocations.schema.json entry reason enum (C13).
_REVOCATION_REASONS = frozenset({"compromised", "decommissioned", "quarantined"})
_RELEASED_WATCH_RETRY_SECONDS = 5.0
# common.schema.json "epoch".
MAX_EPOCH = 2**53 - 1
_INSTALLATION_ADDRESS = "_install.{sender}.svc"
# Retiring a host revokes its certificates and its NATS key. The authority's own are what it
# answers with: once revoked, nothing it signs would be accepted, after a restart either,
# because the revocation lists its key until its newest certificate ends.
_OWN_HOST_NOT_RETIRED = (
    f"The installation authority's own host ({AUTHORITY_RUNTIME!r}) cannot be retired: it signs every "
    "other host's certificate, so revoking it would stop the whole installation."
)
_LOGGER = logging.getLogger(__name__)


def certificate_key(installation: str, runtime: str, epoch: int) -> str:
    return f"host.{installation}.{runtime}.{epoch}"


def revocations_key(installation: str) -> str:
    return f"revocations.{installation}"


class RevocationsUnverified(AuthorityStartRefused):
    """The stored revocations record does not verify and the authority has verified none, so it cannot sign the next one."""


class AuthorityClockBehind(AuthorityStartRefused):
    """The newest revocations record was signed later than this machine's clock says it is now."""


class PartitionCountMismatch(AuthorityStartRefused):
    """The bootstrap bundle's partition count, which every host uses, is not the authority's setting."""


class PartitionMappingRefused(AuthorityStartRefused):
    """The NATS server does not map agents' addresses at the installation's partition count."""


class EdgeConfigurationError(AuthorityStartRefused):
    """Expected-hosts gateway edge configuration is missing, invalid, or overlaps another host."""


class AuthorityDisconnected(RuntimeError):
    """The authority's NATS connection closed for good, so it can no longer answer or keep its records current."""


@dataclass(frozen=True)
class CertificateRequest:
    """What a certificate grants: the host's keys and the grants decided for it."""

    runtime: str
    teams: tuple[str, ...]
    roles: tuple[str, ...]
    agent_types: tuple[str, ...]
    session_limit: int
    connection_class: str
    key_id: str
    public_key: str
    nats_public_key: str
    deployment: str = "local"
    tools: Optional[tuple[str, ...]] = None

    def profile_sha256(self) -> str:
        """The digest of the profile this certificate grants (README "Identifiers": the certificate states it)."""

        return HostProfile(self.runtime, self.teams, self.roles, self.agent_types, self.session_limit,
                           self.connection_class).digest()


class InstallationAuthority:
    """One installation's authority: it signs with ``authority`` and speaks as the host ``host_keys``."""

    def __init__(
        self,
        layout: InstanceLayout,
        authority: AuthorityKeys,
        host_keys: HostKeys,
        *,
        partitions: int,
        queues: QueueLimits,
        clock: Callable[[], datetime] = utc_now,
        logger: logging.Logger = _LOGGER,
        contract_sha256: str = CONTRACT_SHA256,
        catalog_agent_types: Callable[[], frozenset[str]] = frozenset,
        credential_lifetime_seconds: int = TRANSPORT_DEFAULTS.nats_credential_lifetime_seconds.value,
        nats_account_public_key: Optional[str] = None,
        nats_account_signing_key: Optional[NatsSigningKey] = None,
        revoker: Optional[NatsRevoker] = None,
        near_expiry_margin_seconds: float = DEFAULT_NEAR_EXPIRY_MARGIN_SECONDS,
    ) -> None:
        """``contract_sha256`` is the contract this authority runs: its code's, unless a test gives another.

        ``partitions`` is the installation's partition count (``transport.queues.partitions``),
        which the launcher also writes into the bootstrap bundle every host starts from.
        ``queues`` holds the streams' byte limits, the partition streams' per-subject cap and the
        operator's JetStream replica count (``transport.queues``, ``transport.replicas``), which
        the buckets use too. When ``nats_account_public_key`` and ``nats_account_signing_key``
        are provided (every production operator-mode instance), join and renewal replies carry a
        NATS user JWT ``connection`` credential ending after ``credential_lifetime_seconds``
        (capped at the certificate's end); unit tests without signing keys still enforce
        credential size limits.
        """

        if host_keys.runtime != AUTHORITY_RUNTIME:
            raise ValueError(f"the authority speaks as host {AUTHORITY_RUNTIME!r}")
        if (nats_account_signing_key is None) != (nats_account_public_key is None):
            raise ValueError("nats_account_public_key and nats_account_signing_key must be set together")
        if nats_account_signing_key is not None and nats_account_signing_key.role != "account":
            raise ValueError("nats_account_signing_key must be a NATS account signing key")
        self.partitions = check_partition_count(partitions)
        self.contract_sha256 = contract_sha256
        self.layout = layout
        self.authority = authority
        self.host_keys = host_keys
        self.clock = clock
        self.logger = logger
        # The instance's agent types, read at each join of a host listed with agent_types_from_catalog.
        self.catalog_agent_types = catalog_agent_types
        self.queues = queues
        self.credential_lifetime_seconds = int(credential_lifetime_seconds)
        self._nats_account_public_key = nats_account_public_key
        self._nats_account_signing_key = nats_account_signing_key
        self._revoker: NatsRevoker = revoker if revoker is not None else LifetimeWaitRevoker()
        self.live: Optional[LiveHost] = None
        self._nc: Any = None
        self._js: Any = None
        self._teams: tuple[str, ...] = ()
        self._started = False
        # The teams' streams, buckets and consumers on the authority's connection (set up at start).
        self._topology: Optional[QueueTopology] = None
        # Each placed agent's consumers, while ``follow_placements`` runs.
        self.placements: Optional[PlacedConsumers] = None
        self._own: dict[str, Any] = {}
        self._revocations: dict[str, Any] = {}
        self._lock = asyncio.Lock()
        # Serializes certificate issuance and NATS key revocation state transitions (F4/CR-1/DI-5).
        self._issue_lock = asyncio.Lock()
        # In-flight ReplyWithAfterFlush outgoing keys: banned from reissue in ledger, but held out
        # of upkeep / piggybacked CLAIMS.UPDATE pushes until their own reply flushes (F5/CR-2).
        self._pending_flush_revocations: dict[str, int] = {}
        # Whether startup re-sync of unexpired confirmed NATS key revocations succeeded (C01).
        self._startup_revocations_synced: bool = True
        # Monotonic sequence, freshness, and retry state for trust/nats-revocations.json (C07/SEC-03/CON-06).
        self._nats_revocations_signal_sequence: int = 0
        self._nats_revocations_signal_updated_at: Optional[datetime] = None
        self._nats_revocations_signal_dirty: bool = False
        # Monotonic (sequence, digest) replay protection for partition_owner records (F13/SEC-07).
        self._held_partition_owners: dict[str, tuple[int, str]] = {}
        self._forgotten_at: Optional[datetime] = None
        self._dlq_swept_at: Optional[datetime] = None
        self._logged_stranded_dlq: set[tuple[str, int]] = set()
        self._near_expiry_margin_seconds = max(0.0, float(near_expiry_margin_seconds))
        self._advisory_watches: dict[str, DeliveryAdvisoryWatch] = {}
        self._ledger = IssueLedger(layout.host_trust_dir(AUTHORITY_RUNTIME) / ISSUED_FILENAME, self.installation,
                                   logger=logger)
        self._joins = HostJoinStore.open(layout.trust_authority_dir, self.installation, logger=logger)
        self._federation = FederationStore(
            layout.trust_authority_dir / "federation.json",
            installation=self.installation,
            local_authority_public_key=self.authority.public_key_text,
        )
        # The authority host's trust store, opened first at start: it keeps the newest
        # revocations record across restarts and serves the live host afterwards.
        self._trust: Optional[PersistentTrustStore] = None

    @property
    def installation(self) -> str:
        return self.authority.installation

    # -- signed records --------------------------------------------------------------------------

    def certificate_record(self, request: CertificateRequest, *, epoch: int, revocation_epoch: int, issued: datetime,
                           replaces: Optional[str] = None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "certificate_id": f"cert.{request.runtime}.{epoch}",
            "installation": self.installation,
            "runtime": request.runtime,
            "teams": sorted(request.teams),
            "roles": sorted(request.roles),
            "membership_epoch": epoch,
            "revocation_epoch": revocation_epoch,
            "application_key": {"key_id": request.key_id, "public_key": request.public_key},
            "nats_public_key": request.nats_public_key,
            "agent_types": sorted(request.agent_types),
            "session_limit": request.session_limit,
            "connection_class": request.connection_class,
            "protocol": PROTOCOL,
            "deployment": request.deployment,
            "profile_sha256": request.profile_sha256(),
            "software": {"name": "universal-agents", "version": release_version()},
            "issued_at": format_timestamp(issued),
            "expires_at": format_timestamp(issued + CERTIFICATE_LIFETIME),
        }
        if request.tools is not None:
            body["tools"] = sorted(set(request.tools))
        if replaces is not None:
            body["replaces"] = replaces
        document = {"record": "certificate", "protocol": PROTOCOL,
                    "key": certificate_key(self.installation, request.runtime, epoch),
                    "writer": {"type": "authority", "installation": self.installation, "key_id": self.authority.key_id},
                    "sequence": 1, "issued_at": format_timestamp(issued), "body": body}
        return sign_state(document, self.authority.private_key)

    def revocations_record(self, *, sequence: int, revocation_epoch: int, entries: Iterable[Mapping[str, Any]],
                           issued: datetime) -> dict[str, Any]:
        document = {"record": "revocations", "protocol": PROTOCOL, "key": revocations_key(self.installation),
                    "writer": {"type": "authority", "installation": self.installation, "key_id": self.authority.key_id},
                    "sequence": sequence, "issued_at": format_timestamp(issued),
                    "body": {"installation": self.installation, "revocation_epoch": revocation_epoch,
                             "entries": [dict(entry) for entry in entries],
                             "expires_at": format_timestamp(issued + REVOCATIONS_LIFETIME)}}
        return sign_state(document, self.authority.private_key)

    # -- starting -------------------------------------------------------------------------------

    async def start(self, nc: Any, *, teams: Iterable[str]) -> None:
        """Set up the topology for ``teams``, the authority's own certificate and revocations, then answer joins.

        The bundle is written before the authority serves, so it holds the certificate
        of every reply; the launcher waits for it. Before anything changes, the bundle's
        partition count must be the authority's (``PartitionCountMismatch``) and the NATS
        server must map agents' addresses at that count (``PartitionMappingRefused``). The
        teams' streams come next, before the authority's own records change, so a start the
        streams refuse (``queues``) changes nothing else either.
        """

        bundle = self._bundle_with_own_count()
        expected_hosts = read_expected_hosts(self.layout.trust_expected_hosts_path)
        teams = sorted(set(teams))
        edges_by_team = self._validated_edges_by_team(expected_hosts, teams=teams)
        pools_by_team = self._initial_pools_by_team(expected_hosts, teams=teams)
        try:
            await check_partition_mapping(nc, sender=AUTHORITY_RUNTIME, count=self.partitions)
        except PartitionMappingError as error:
            raise PartitionMappingRefused(str(error)) from error
        self._nc = nc
        self._js = nc.jetstream()
        self._teams = tuple(teams)
        self._started = True
        await self.ensure_topology(teams, edges_by_team=edges_by_team, pools_by_team=pools_by_team)
        self._ledger = IssueLedger.open(self.layout.host_trust_dir(AUTHORITY_RUNTIME), self.installation,
                                        logger=self.logger)
        now = self.clock()
        self._sync_expected_bootstrap_keys(expected_hosts, now)
        trust = self._trust = PersistentTrustStore.open(bundle, self.layout.host_trust_dir(AUTHORITY_RUNTIME), now)
        trust.store.contract_sha256 = self.contract_sha256
        self._seed_nats_revocations_signal_sequence()
        revocations = await self._sign_revocations(now)
        self._own = await self._own_certificate(teams, int(revocations["body"]["revocation_epoch"]), now)
        certificate = self._held_certificate(self._own)
        self._publish_bundle()
        self.live = LiveHost(nc, HostIdentity(self.host_keys, certificate), trust, clock=self.clock, logger=self.logger)
        await self._take_issued_certificates(now)
        active_revocations = self._active_nats_revocations(now)
        if active_revocations:
            self._startup_revocations_synced = False
            try:
                await self._sync_active_nats_revocations(now)
            except Exception:
                self.logger.warning(
                    "Startup reconciliation of active NATS key revocations failed; upkeep will retry. "
                    "event=nats_revocation_startup_reconcile_failed installation=%s",
                    self.installation,
                    exc_info=True,
                )
        if self._unconfirmed_nats_revocations(now):
            try:
                await self._reconcile_nats_revocations(now)
            except Exception:
                self.logger.warning(
                    "Startup reconciliation of unconfirmed NATS key revocations failed; upkeep will retry. "
                    "event=nats_revocation_startup_reconcile_failed installation=%s",
                    self.installation,
                    exc_info=True,
                )
        async with self._issue_lock:
            self._write_nats_revocations_signal(now)
        await self.live.serve(_INSTALLATION_ADDRESS, Receiver(self.installation, INSTALLATION_SCOPE, "installation_service",
                                                              AUTHORITY_SERVICE_ID, AUTHORITY_RUNTIME), self._handle_live)
        await nc.flush()
        self.logger.info("The installation authority is serving. event=installation_authority_ready installation=%s "
                         "membership_epoch=%s teams=%s", self.installation, certificate.membership_epoch, ",".join(teams))

    def _bundle_with_own_count(self) -> BootstrapBundle:
        """The bootstrap bundle, when it holds this authority's partition count; refuse the start otherwise.

        The launcher writes the saved count into the bundle before it starts the authority, and
        every host computes agents' partitions with the bundle's count, so the two differ only
        when the settings changed while the instance started or the authority was started by
        hand. Streams and consumers made with one count and hosts working with another would
        put an agent's queues where its host does not read them.
        """

        bundle = read_bundle(self.layout.trust_bootstrap_path)
        if bundle.partitions != self.partitions:
            raise PartitionCountMismatch(
                f"The bootstrap bundle {self.layout.trust_bootstrap_path} holds partition count {bundle.partitions}, "
                f"but this authority's transport.queues.partitions is {self.partitions}. The launcher writes the setting "
                "into the bundle "
                "before it starts the authority; restart the instance so both use the saved setting.")
        return bundle

    def _validated_edges_by_team(
        self,
        expected_hosts: Mapping[str, ExpectedHost],
        *,
        teams: Iterable[str],
    ) -> dict[str, tuple[str, ...]]:
        """Validate all gateway edges in ``expected-hosts.json`` before changing anything on NATS (C06)."""

        try:
            return validate_expected_host_edges(expected_hosts, teams=teams)
        except ValueError as error:
            self.logger.error(
                "Installation authority start refused due to invalid gateway edge configuration. "
                "event=installation_authority_invalid_gateway_edges installation=%s error=%s",
                self.installation,
                error,
            )
            raise EdgeConfigurationError(f"{error} Nothing was changed.") from error

    def _initial_pools_by_team(
        self,
        expected_hosts: Mapping[str, ExpectedHost],
        *,
        teams: Iterable[str],
    ) -> dict[str, tuple[str, ...]]:
        """Collect initial worker pool types per team from expected lead/worker hosts."""

        served_teams = set(teams)
        collected: dict[str, set[str]] = {}
        for expected in expected_hosts.values():
            if not (set(expected.roles) & _PARTITION_OWNING_ROLES):
                continue
            allowed_types = certificate_agent_types(self._allowed_agent_types(expected), self.logger)
            if not allowed_types:
                continue
            for team in expected.teams:
                if team in served_teams:
                    collected.setdefault(team, set()).update(allowed_types)
        return {team: tuple(sorted(pools)) for team, pools in collected.items() if pools}

    async def _ensure_gateway_edges(self, expected: Optional[ExpectedHost], teams: Iterable[str]) -> None:
        """Ensure declared edge consumers exist for ``expected`` when it joins or renews (decision 102, C06)."""

        if self._topology is None or expected is None or not expected.edges:
            return
        for team in sorted(set(teams)):
            edges = expected.edges.get(team)
            if edges:
                await self._topology.ensure_edge_consumers(team, edges)

    async def _ensure_pool_consumers(
        self,
        roles: Iterable[str],
        teams: Iterable[str],
        agent_types: Iterable[str],
    ) -> None:
        """Ensure worker pool consumers exist for every valid granted agent type when a lead/worker host joins or renews."""

        if self._topology is None or not (set(roles) & _PARTITION_OWNING_ROLES):
            return
        pools = tuple(sorted(certificate_agent_types(agent_types, self.logger)))
        if not pools:
            return
        for team in sorted(set(teams)):
            await self._topology.ensure_pool_consumers(team, pools)

    async def ensure_topology(
        self,
        teams: Iterable[str],
        *,
        edges_by_team: Optional[Mapping[str, Iterable[str]]] = None,
        pools_by_team: Optional[Mapping[str, Iterable[str]]] = None,
    ) -> None:
        """Create what the contract's topology owner owns: every team's streams, the buckets, team consumers, declared edge consumers and pool consumers.

        One plan for all of them (``queues.QueueTopology``): its checks refuse a start before
        anything changes, and a stream whose settings already match is not sent to NATS.
        """

        self._topology = QueueTopology(self._nc, self._js, transport=transport(), limits=self.queues,
                                       partitions=self.partitions, logger=self.logger)
        await self._topology.ensure(teams, edges_by_team=edges_by_team, pools_by_team=pools_by_team)

    async def follow_placements(
        self,
        stop: asyncio.Event,
        *,
        unplaced_grace_seconds: Optional[float] = None,
    ) -> None:
        """Keep each placed agent's inbox and control consumers in step with its team's placements,
        and watch ``host_lost`` released partition ownership records to revoke cut-off hosts' NATS keys (C01)."""

        assert self._topology is not None and self._trust is not None and self.live is not None, "start() first"
        trust, live = self._trust, self.live
        records = StateRecords(self._js, lambda: live.identity, trust)
        placement_kwargs: dict[str, Any] = {}
        if unplaced_grace_seconds is not None:
            placement_kwargs["unplaced_grace_seconds"] = unplaced_grace_seconds
        self.placements = PlacedConsumers(
            records, self._topology, teams=self._teams, logger=self.logger,
            verify=lambda raw: trust.store.verify(raw, record=PLACEMENT, now=self.clock()),
            **placement_kwargs,
        )
        release_watcher = ReleasedPartitionWatcher(
            records,
            verify=lambda raw: trust.store.verify(raw, record=PARTITION_OWNER, now=self.clock()),
            verify_keyed=lambda key, raw: self._verify_partition_owner(key, raw, now=self.clock()),
            on_host_lost=lambda release: self.revoke_cut_off_host_nats_key(
                release.host,
                host_epoch=release.host_epoch,
                partition=release.partition,
                team=release.team,
                release_sequence=release.sequence,
                released_at=release.issued_at,
            ),
            teams=self._teams,
            logger=self.logger,
        )
        await asyncio.gather(
            self.placements.run(stop),
            release_watcher.run(stop),
        )

    def _verify_partition_owner(self, key: str, raw: bytes, *, now: datetime) -> Any:
        """Verify a ``partition_owner`` record with monotonic ``held`` replay protection (F13/SEC-07)."""

        assert self._trust is not None
        held = self._held_partition_owners.get(key)
        verified = self._trust.store.verify(raw, record=PARTITION_OWNER, now=now, held=held)
        require_record_key(verified, key)
        self._held_partition_owners[key] = (int(verified.document.sequence), str(verified.digest))
        return verified

    def _sync_expected_bootstrap_keys(
        self,
        expected_hosts: Mapping[str, ExpectedHost],
        now: datetime,
    ) -> None:
        """Record and persist every ``bootstrap_nats_public_key`` from ``expected-hosts.json`` (F10/SEC-05/DI-6)."""

        added = False
        for entry in expected_hosts.values():
            key = entry.bootstrap_nats_public_key
            if not key:
                continue
            try:
                public_key_bytes(key)
            except ValueError:
                self.logger.warning(
                    "Ignoring an invalid bootstrap_nats_public_key in expected-hosts.json. "
                    "event=authority_invalid_bootstrap_nats_key runtime=%s",
                    entry.runtime,
                )
                continue
            if not self._ledger.is_bootstrap_nats_key(key):
                self._ledger.record_bootstrap_nats_key(key)
                added = True
        if added:
            self._ledger.save(now)

    async def revoke_cut_off_host_nats_key(
        self,
        runtime: str,
        *,
        host_epoch: int,
        partition: int,
        team: Optional[str] = None,
        release_sequence: Optional[int] = None,
        released_at: Optional[datetime] = None,
        now: Optional[datetime] = None,
    ) -> list[RevocationOutcome]:
        """Revoke the NATS user key(s) of a cut-off host that could have held ``partition`` at ``host_epoch`` (C11, C12, C17, F4).

        Selects the certificate at ``host_epoch`` plus any other unexpired certificate that was
        issued with ``partition`` from an ownership record strictly older than ``release_sequence``
        (``owner_sequence < release_sequence``), or a post-``host_epoch`` certificate with unknown
        ledger partition history issued within ``CLOCK_SKEW_SECONDS`` of ``released_at``. Serialized
        against issuance under ``_issue_lock`` so concurrent renewals cannot slip past revocation.
        """

        ts = self.clock() if now is None else now
        to_revoke: list[tuple[str, int]] = []
        async with self._issue_lock:
            all_certs = await self._host_certificates_for_revocation(
                runtime, ts, min_epoch=1, include_epoch=host_epoch
            )
            skew = timedelta(seconds=CLOCK_SKEW_SECONDS)
            targeted: list[HostCertificate] = []
            for cert in all_certs:
                if team is not None and team not in cert.teams:
                    continue
                if cert.membership_epoch == host_epoch:
                    targeted.append(cert)
                else:
                    granted = self._ledger.certificate_partitions(cert.certificate_id)
                    if granted is not None:
                        owner_seq = granted.get(partition)
                        if owner_seq is None:
                            continue
                        if release_sequence is not None:
                            if owner_seq < release_sequence:
                                targeted.append(cert)
                        elif cert.membership_epoch < host_epoch or released_at is None or cert.issued_at <= released_at + skew:
                            targeted.append(cert)
                    elif cert.membership_epoch > host_epoch and released_at is not None and cert.issued_at <= released_at + skew:
                        targeted.append(cert)

            revoke_until_by_key = self._max_revoke_until_by_nats_key(all_certs, now=ts)
            target_keys = sorted({cert.nats_public_key for cert in targeted})
            recorded_any = False
            for nats_key in target_keys:
                try:
                    public_key_bytes(nats_key)
                except ValueError:
                    self.logger.warning(
                        "Skipping revocation of a corrupt NATS user key on a host certificate. "
                        "event=authority_corrupt_nats_key_skipped runtime=%s nats_key=%s",
                        runtime,
                        nats_key,
                    )
                    continue
                revoke_until = revoke_until_by_key[nats_key]
                if self._ledger.is_nats_revocation_confirmed(nats_key, min_revoke_until=revoke_until):
                    continue
                self._ledger.record_revoked_nats_key(nats_key, revoke_until)
                recorded_any = True
                to_revoke.append((nats_key, revoke_until))
            if recorded_any:
                self._ledger.save(ts)

        outcomes: list[RevocationOutcome] = []
        for nats_key, revoke_until in to_revoke:
            outcomes.append(
                await self._revoke_nats_key(
                    nats_key,
                    revoke_until=revoke_until,
                    now=ts,
                )
            )
        return outcomes

    # -- NATS key lifecycle and host retirement (A5, A7, CR-1, S1, C01, C09, C11-C14) -----------

    @property
    def supports_instant_revocation(self) -> bool:
        return self._revoker.supports_instant_revocation

    def is_nats_key_revocation_confirmed(
        self,
        nats_public_key: str,
        *,
        min_revoke_until: Optional[int] = None,
    ) -> bool:
        """Whether instant revocation of ``nats_public_key`` was confirmed on the NATS server (C01/C08/C12)."""

        return self._ledger.is_nats_revocation_confirmed(nats_public_key, min_revoke_until=min_revoke_until)

    def register_bootstrap_nats_key(self, nats_public_key: str, *, now: Optional[datetime] = None) -> None:
        """Record a bootstrap bundle's NATS user key so no join or renewal can ever reuse it (S1)."""

        public_key_bytes(nats_public_key)
        self._ledger.record_bootstrap_nats_key(nats_public_key)
        self._ledger.save(self.clock() if now is None else now)

    def _bound_revoke_until(self, nats_public_key: str, cert_max_ts: int, now: datetime) -> int:
        """Bound ``revoke_until`` to the NATS user JWT lifetime instead of the 30-day certificate end (F15/FA-9/SEC-08).

        When the ledger recorded ``recorded_jwt_exp`` for ``nats_public_key``, every
        JWT ever minted for that key has ``iat <= exp <= recorded_jwt_exp`` and NATS
        rejects every JWT whose ``iat <= revoke_until``. Returning
        ``min(cert_max_ts, recorded_jwt_exp)`` without clamping up to ``now`` prevents
        a 1-second wall-clock tick from invalidating an already-confirmed revocation
        while releasing multiple partitions. If a key's expiry is already more than
        ``CLOCK_SKEW_SECONDS`` in the past and its first push fails, upkeep's
        ``_unconfirmed_nats_revocations`` cutoff intentionally skips retrying it
        because NATS already rejects the expired JWT by ``exp``.

        When no JWT expiry is recorded in the ledger, a key already banned and
        confirmed in ``IssueLedger`` can never receive a new JWT (join, renewal, and
        stored-renewal retries all refuse ``is_nats_key_revoked``), so reusing its
        confirmed bound avoids per-second re-pushes without changing helper signatures.
        """

        recorded_jwt_exp = self._ledger.nats_key_jwt_expiry(nats_public_key)
        if recorded_jwt_exp is not None and recorded_jwt_exp > 0:
            return min(cert_max_ts, recorded_jwt_exp)
        # Banned keys cannot receive new JWTs, so an already-confirmed ban covers all prior iat values.
        existing = self._ledger.revoked_nats_keys.get(nats_public_key)
        if (
            existing is not None
            and existing > 0
            and self._ledger.is_nats_revocation_confirmed(nats_public_key)
        ):
            return existing
        now_ts = int(now.timestamp())
        return min(cert_max_ts, now_ts + self.credential_lifetime_seconds + CLOCK_SKEW_SECONDS)

    def _max_revoke_until_by_nats_key(
        self,
        certs: Iterable[HostCertificate],
        *,
        now: Optional[datetime] = None,
    ) -> dict[str, int]:
        """Bounded ``revoke_until`` unix timestamp per ``nats_public_key`` across ``certs`` (C12, F15)."""

        by_key: dict[str, int] = {}
        for cert in certs:
            exp_ts = int(cert.expires_at.timestamp())
            by_key[cert.nats_public_key] = max(by_key.get(cert.nats_public_key, 0), exp_ts)
        if now is None:
            return by_key
        return {k: self._bound_revoke_until(k, exp_ts, now) for k, exp_ts in by_key.items()}

    def _max_nats_key_revoke_until(
        self,
        runtime: str,
        nats_public_key: str,
        *,
        fallback_expires_at: datetime,
        now: datetime,
    ) -> int:
        """Bounded ``revoke_until`` unix timestamp across unexpired certificates of ``runtime`` holding ``nats_public_key`` (C12, F15)."""

        best = int(fallback_expires_at.timestamp())
        if self._trust is not None:
            for cert in self._trust.store.certificates_of_runtime(self.installation, runtime):
                if cert.nats_public_key == nats_public_key and cert.expires_at > now:
                    best = max(best, int(cert.expires_at.timestamp()))
        return self._bound_revoke_until(nats_public_key, best, now)

    def _active_nats_revocations(self, now: datetime) -> dict[str, int]:
        """All unexpired revoked NATS keys (confirmed and unconfirmed) in the ledger (C01)."""

        if not self.supports_instant_revocation:
            return {}
        cutoff = int(now.timestamp()) - CLOCK_SKEW_SECONDS
        return {
            key: revoke_until
            for key, revoke_until in self._ledger.revoked_nats_keys.items()
            if revoke_until >= cutoff and self._pending_flush_revocations.get(key, 0) == 0
        }

    async def _sync_active_nats_revocations(self, now: datetime) -> None:
        """Re-push all unexpired NATS key revocations on startup so a cleared jwt/ dir cannot un-revoke keys (C01)."""

        active = self._active_nats_revocations(now)
        if not active:
            async with self._issue_lock:
                self._startup_revocations_synced = True
                self._write_nats_revocations_signal(now)
            return
        valid_active: dict[str, int] = {}
        for key, revoke_until in active.items():
            try:
                public_key_bytes(key)
            except ValueError:
                self.logger.warning(
                    "Skipping startup sync of a corrupt NATS user key in ledger. "
                    "event=authority_corrupt_nats_key_skipped nats_key=%s",
                    key,
                )
                continue
            valid_active[key] = revoke_until
        if not valid_active:
            async with self._issue_lock:
                self._startup_revocations_synced = True
                self._write_nats_revocations_signal(now)
            return
        target_key = sorted(valid_active)[0]
        outcome = await self._revoke_nats_key(
            target_key,
            revoke_until=valid_active[target_key],
            now=now,
            mark_startup_synced=True,
        )
        if outcome.revoked:
            self._startup_revocations_synced = True

    def _unconfirmed_nats_revocations(self, now: datetime) -> dict[str, int]:
        """Revoked NATS keys within their JWT validity window whose server confirmation is pending (C14, F5)."""

        if not self.supports_instant_revocation:
            return {}
        cutoff = int(now.timestamp()) - CLOCK_SKEW_SECONDS
        return {
            key: revoke_until
            for key, revoke_until in self._ledger.revoked_nats_keys.items()
            if revoke_until >= cutoff
            and self._pending_flush_revocations.get(key, 0) == 0
            and not self._ledger.is_nats_revocation_confirmed(key, min_revoke_until=revoke_until)
        }

    def _defer_nats_key_revocation(
        self,
        nats_public_key: str,
        *,
        revoke_until: int,
        now: datetime,
        deferred: Optional[list[Callable[[], Awaitable[None]]]],
        immediate: list[tuple[str, int]],
    ) -> None:
        """Ban ``nats_public_key`` in the ledger immediately while withholding server push until after reply flush (F5).

        Caller holds ``self._issue_lock``. When ``deferred`` is supplied (``LiveHost._answer``), the key is
        tracked in ``_pending_flush_revocations`` so neither upkeep nor unrelated concurrent revocations can
        push it before ``ReplyWithAfterFlush`` flushes the reply; if ``deferred`` is ``None`` (direct
        ``handle()`` call), it is queued in ``immediate`` for the caller to push after releasing ``_issue_lock``.
        """

        try:
            public_key_bytes(nats_public_key)
        except ValueError:
            self.logger.warning(
                "Skipping revocation of a corrupt NATS user key. event=authority_corrupt_nats_key_skipped nats_key=%s",
                nats_public_key,
            )
            return
        ts = int(revoke_until)
        if self._ledger.is_nats_revocation_confirmed(nats_public_key, min_revoke_until=ts):
            return
        self._ledger.record_revoked_nats_key(nats_public_key, ts)
        self._ledger.save(now)
        if deferred is None:
            immediate.append((nats_public_key, ts))
            return
        self._pending_flush_revocations[nats_public_key] = self._pending_flush_revocations.get(nats_public_key, 0) + 1

        async def _after_flush() -> None:
            remaining = self._pending_flush_revocations.get(nats_public_key, 0) - 1
            if remaining > 0:
                self._pending_flush_revocations[nats_public_key] = remaining
            else:
                self._pending_flush_revocations.pop(nats_public_key, None)
            await self._revoke_nats_key(nats_public_key, revoke_until=ts, now=now)

        deferred.append(_after_flush)

    async def _reconcile_nats_revocations(self, now: datetime) -> None:
        """Retry pushing unconfirmed NATS key revocations to the server (C14)."""

        pending = self._unconfirmed_nats_revocations(now)
        if not pending:
            return
        for key in sorted(pending):
            revoke_until = pending[key]
            if self._pending_flush_revocations.get(key, 0) > 0:
                continue
            if self._ledger.is_nats_revocation_confirmed(key, min_revoke_until=revoke_until):
                continue
            try:
                public_key_bytes(key)
            except ValueError:
                self.logger.warning(
                    "Skipping reconciliation of a corrupt NATS user key in ledger. "
                    "event=authority_corrupt_nats_key_skipped nats_key=%s",
                    key,
                )
                continue
            outcome = await self._revoke_nats_key(key, revoke_until=revoke_until, now=now)
            if not outcome.revoked:
                break

    def _seed_nats_revocations_signal_sequence(self) -> None:
        """Seed the monotonic signal sequence from the issue ledger and any verified ``trust/nats-revocations.json`` (C07/SEC-03)."""

        self._nats_revocations_signal_sequence = max(
            self._nats_revocations_signal_sequence,
            self._ledger.nats_revocations_signal_sequence,
        )
        if self._trust is None:
            return
        path = self.layout.trust_nats_revocations_path
        try:
            existing = read_verified_nats_revocations_signal(path, self._trust, self.installation)
        except FileNotFoundError:
            return
        except NatsRevocationsSignalError as exc:
            self.logger.warning(
                "Existing NATS revocations signal file could not be verified on startup; advancing sequence from ledger/clock. "
                "event=nats_revocations_signal_seed_failed path=%s installation=%s error=%s",
                path,
                self.installation,
                exc,
            )
            return
        self._nats_revocations_signal_sequence = max(self._nats_revocations_signal_sequence, existing.sequence)

    def _write_nats_revocations_signal(self, now: datetime) -> None:
        """Sign and write ``trust/nats-revocations.json`` with a strictly rising sequence (caller holds ``_issue_lock``)."""

        self._nats_revocations_signal_sequence = rising_sequence(self._nats_revocations_signal_sequence, now)
        self._ledger.record_nats_revocations_signal_sequence(self._nats_revocations_signal_sequence)
        confirmed: dict[str, int] = {}
        if self.supports_instant_revocation and self._startup_revocations_synced:
            for key, confirmed_ts in self._ledger.confirmed_nats_revocations.items():
                if not self._ledger.is_nats_revocation_confirmed(key):
                    continue
                try:
                    public_key_bytes(key)
                except ValueError:
                    continue
                confirmed[key] = confirmed_ts
        try:
            self._ledger.save(now)
            write_nats_revocations_signal(
                self.layout.trust_nats_revocations_path,
                self.authority,
                sequence=self._nats_revocations_signal_sequence,
                supports_instant_revocation=self.supports_instant_revocation,
                confirmed_revocations=confirmed,
                now=now,
            )
        except OSError as exc:
            self._nats_revocations_signal_dirty = True
            self.logger.warning(
                "Could not write NATS revocations signal file; retrying on next upkeep tick. "
                "event=nats_revocations_signal_write_failed path=%s installation=%s error=%s",
                self.layout.trust_nats_revocations_path,
                self.installation,
                exc,
            )
            return
        self._nats_revocations_signal_dirty = False
        self._nats_revocations_signal_updated_at = now

    def _nats_revocations_signal_due(self, now: datetime) -> bool:
        if self._nats_revocations_signal_dirty or self._nats_revocations_signal_updated_at is None:
            return True
        return now - self._nats_revocations_signal_updated_at >= SIGNAL_RESIGN_INTERVAL

    async def _refresh_nats_revocations_signal_step(self, now: datetime) -> None:
        async with self._issue_lock:
            self._write_nats_revocations_signal(now)

    async def _revoke_nats_key(
        self,
        nats_public_key: str,
        *,
        revoke_until: int,
        now: datetime,
        mark_startup_synced: bool = False,
    ) -> RevocationOutcome:
        """Permanently ban ``nats_public_key`` in the ledger and push revocation to the server if supported."""

        public_key_bytes(nats_public_key)
        ts = int(revoke_until)
        async with self._issue_lock:
            self._ledger.record_revoked_nats_key(nats_public_key, ts)
            self._ledger.save(now)
            # Exclude keys whose replies have not flushed yet so unrelated revocations never piggyback them (F5).
            push_revocations = {
                k: v
                for k, v in self._ledger.revoked_nats_keys.items()
                if k == nats_public_key or self._pending_flush_revocations.get(k, 0) == 0
            }
        prune_before = int(now.timestamp()) - CLOCK_SKEW_SECONDS
        outcome = await self._revoker.revoke(
            nats_public_key,
            revoke_until=ts,
            all_revocations=push_revocations,
            prune_before=prune_before,
        )
        if outcome.revoked:
            async with self._issue_lock:
                for confirmed_key, confirmed_ts in outcome.confirmed_revocations.items():
                    self._ledger.record_confirmed_nats_revocation(confirmed_key, confirmed_ts)
                self._ledger.record_confirmed_nats_revocation(nats_public_key, outcome.revoked_at)
                if mark_startup_synced:
                    self._startup_revocations_synced = True
                elif not self._startup_revocations_synced:
                    confirmed_now = dict(outcome.confirmed_revocations)
                    confirmed_now[nats_public_key] = max(
                        confirmed_now.get(nats_public_key, 0), outcome.revoked_at
                    )
                    if all(
                        confirmed_now.get(k, 0) >= v
                        for k, v in self._active_nats_revocations(now).items()
                    ):
                        self._startup_revocations_synced = True
                self._ledger.save(now)
                self._write_nats_revocations_signal(now)
        return outcome

    async def _host_certificates_for_revocation(
        self,
        runtime: str,
        now: datetime,
        *,
        min_epoch: int = 1,
        include_epoch: Optional[int] = None,
    ) -> list[HostCertificate]:
        """Unexpired certificates issued to ``runtime`` at ``min_epoch`` or later."""

        found: dict[int, HostCertificate] = {}
        if self._trust is not None:
            for cert in self._trust.store.certificates_of_runtime(self.installation, runtime):
                if cert.membership_epoch >= min_epoch and cert.expires_at > now:
                    found[cert.membership_epoch] = cert
        if self._js is not None and self._trust is not None:
            latest = await self._latest_certificate(runtime, now)
            if latest is not None:
                try:
                    self._trust.add(_encoded(latest), now=now)
                except FrameRefused:
                    pass
                latest_cert = self._trust.store.host_certificate(
                    self.installation, runtime, int(latest["body"]["membership_epoch"])
                )
                if latest_cert is not None and latest_cert.membership_epoch >= min_epoch and latest_cert.expires_at > now:
                    found[latest_cert.membership_epoch] = latest_cert
            if include_epoch is not None and include_epoch >= min_epoch and include_epoch not in found:
                stored_epoch = await self._stored(
                    CERTIFICATE, certificate_key(self.installation, runtime, include_epoch), now
                )
                if stored_epoch is not None:
                    try:
                        self._trust.add(_encoded(stored_epoch), now=now)
                    except FrameRefused:
                        pass
                    epoch_cert = self._trust.store.host_certificate(self.installation, runtime, include_epoch)
                    if epoch_cert is not None and epoch_cert.expires_at > now:
                        found[epoch_cert.membership_epoch] = epoch_cert
        return [found[epoch] for epoch in sorted(found)]

    async def retire_host(
        self,
        runtime: str,
        *,
        reason: str = "decommissioned",
        now: Optional[datetime] = None,
    ) -> list[RevocationOutcome]:
        """Revoke a host's active certificate(s) in ``UA1_CERTS`` and revoke its NATS user key(s) (decision 100, C12, C13, C31)."""

        if reason not in _REVOCATION_REASONS:
            raise ValueError(f"revocation reason must be one of {sorted(_REVOCATION_REASONS)}, got {reason!r}")
        if runtime == AUTHORITY_RUNTIME:
            raise ValueError(_OWN_HOST_NOT_RETIRED)
        assert self._trust is not None, "start() first"
        ts = self.clock() if now is None else now
        to_revoke: list[tuple[str, int]] = []
        # Serialize certificate discovery, revocations publishing, and ledger updates against
        # answer_join / _renew under _issue_lock (lock order: _issue_lock -> _lock, C31/F4).
        async with self._issue_lock:
            certs = await self._host_certificates_for_revocation(runtime, ts, min_epoch=1)
            if certs:
                # revocations.schema.json: key_expires_at is the latest expires_at across every
                # certificate of this runtime with this key_id, or of the installation with this public key.
                max_key_expires: dict[str, datetime] = {}
                for cert in certs:
                    cert_pub_raw = cert.public_key.public_bytes_raw()
                    matching = [
                        *self._trust.store.certificates_of_runtime(self.installation, cert.runtime),
                        *self._trust.store.certificates_with_key(self.installation, cert.key_id),
                        *self._trust.store.certificates_with_public_key(self.installation, cert.public_key),
                    ]
                    latest_exp = cert.expires_at
                    for other in matching:
                        if (
                            (other.runtime == cert.runtime and other.key_id == cert.key_id)
                            or other.public_key.public_bytes_raw() == cert_pub_raw
                        ):
                            if other.expires_at > latest_exp:
                                latest_exp = other.expires_at
                    max_key_expires[cert.certificate_id] = latest_exp

                async with self._lock:
                    held = self._newest_revocations(await self._stored_data(revocations_key(self.installation)), ts)
                    entries = list(held["body"]["entries"]) if held else []
                    existing_ids = {str(e.get("certificate_id")) for e in entries}
                    added = False
                    for cert in certs:
                        if cert.certificate_id in existing_ids:
                            continue
                        entries.append(
                            {
                                "certificate_id": cert.certificate_id,
                                "runtime": cert.runtime,
                                "key_id": cert.key_id,
                                "key_expires_at": format_timestamp(max_key_expires[cert.certificate_id]),
                                "membership_epoch": cert.membership_epoch,
                                "revoked_at": format_timestamp(ts),
                                "reason": reason,
                            }
                        )
                        existing_ids.add(cert.certificate_id)
                        added = True
                    if added:
                        epoch = (int(held["body"]["revocation_epoch"]) if held else 1) + 1
                        sequence = max(int(held["sequence"]) + 1 if held else 1, int(ts.timestamp() * 1000))
                        record = self.revocations_record(
                            sequence=sequence,
                            revocation_epoch=epoch,
                            entries=entries,
                            issued=ts,
                        )
                        self._trust.add(_encoded(record), now=ts)
                        self._ledger.keep_revocations(record)
                        self._ledger.save(ts)
                        await self._put_cert_record(revocations_key(self.installation), _encoded(record))
                        self._revocations = record
                        if self._own:
                            self._publish_bundle()

            revoke_until_by_key = self._max_revoke_until_by_nats_key(certs, now=ts)
            recorded_any = False
            for nats_key, revoke_until in sorted(revoke_until_by_key.items()):
                try:
                    public_key_bytes(nats_key)
                except ValueError:
                    self.logger.warning(
                        "Skipping retirement NATS revocation for a corrupt NATS user key. "
                        "event=authority_corrupt_nats_key_skipped runtime=%s nats_key=%s",
                        runtime,
                        nats_key,
                    )
                    continue
                self._ledger.record_revoked_nats_key(nats_key, revoke_until)
                recorded_any = True
                to_revoke.append((nats_key, revoke_until))
            if recorded_any:
                self._ledger.save(ts)
        outcomes: list[RevocationOutcome] = []
        for nats_key, revoke_until in to_revoke:
            outcomes.append(
                await self._revoke_nats_key(
                    nats_key,
                    revoke_until=revoke_until,
                    now=ts,
                )
            )
        return outcomes

    async def _records(self) -> Any:
        return await retry_kv_no_responders(
            lambda: self._js.key_value(CERTIFICATES_BUCKET),
            bucket=CERTIFICATES_BUCKET,
            action="key_value",
            logger=self.logger,
        )

    async def _put_cert_record(self, key: str, data: bytes) -> None:
        bucket = await self._records()
        await retry_kv_no_responders(
            lambda: bucket.put(key, data),
            bucket=CERTIFICATES_BUCKET,
            action="put",
            key=key,
            logger=self.logger,
        )

    async def _stored_data(self, key: str) -> Optional[bytes]:
        bucket = await self._records()
        try:
            entry = await retry_kv_no_responders(
                lambda: bucket.get(key),
                bucket=CERTIFICATES_BUCKET,
                action="get",
                key=key,
                logger=self.logger,
            )
        except KeyNotFoundError:
            return None
        return entry.value or None

    async def _bucket_keys(self, prefix: str) -> list[str]:
        """Every key in UA1_CERTS that starts with ``prefix``, or an error (``bucket_reads.list_keys``).

        The authority creates the bucket before it reads it, so a missing bucket is an error too.
        """

        return await list_keys(self._js, CERTIFICATES_BUCKET, prefix)

    def _own_record(self, data: bytes, record: str, key: str, now: datetime) -> dict[str, Any]:
        """``data`` as a ``record`` under ``key`` that this authority signed; raises ``FrameRefused`` otherwise.

        It is checked as every receiver checks a trust record (``TrustStore.add``), by a
        store that trusts the authority's own key alone, so nothing another process wrote
        to the bucket is used or signed again.
        """

        own_key = AuthorityKey(self.installation, self.authority.key_id, self.authority.private_key.public_key())
        TrustStore(self.installation, [own_key], partition_count=self.partitions).add(data, now=now)
        document: dict[str, Any] = json.loads(data)
        if document["record"] != record or document["key"] != key:
            raise FrameRefused("invalid_body", f"a {document['record']} record of {document['key']} is stored under {key}",
                               at="/key")
        return document

    async def _stored(self, record: str, key: str, now: datetime) -> Optional[dict[str, Any]]:
        """The ``record`` this authority wrote under ``key``; ``None`` when absent or when it does not verify (logged)."""

        data = await self._stored_data(key)
        if data is None:
            return None
        try:
            return self._own_record(data, record, key, now)
        except FrameRefused as refused:
            self.logger.error("A stored record does not verify against the authority's key and is not used. "
                              "event=stored_record_refused key=%s code=%s at=%s", key, refused.code, refused.at)
            return None

    # -- revocations ------------------------------------------------------------------------------

    def _newest_revocations(self, stored: Optional[bytes], now: datetime) -> Optional[dict[str, Any]]:
        """The newest revocations record this authority signed: the one it signed last, its kept copy, the ones its
        trust store keeps, the bundle's or the bucket's (``stored``).

        Returns ``None`` only when there is no record at all, on the first start. Raises
        ``AuthorityClockBehind`` when its newest records were signed later than this
        machine's clock says it is, and ``RevocationsUnverified`` when the bucket holds a
        record that does not verify and none verified: signing an empty list would accept
        every revoked host again.
        """

        key = revocations_key(self.installation)
        held: list[Mapping[str, Any]] = [record for record in (self._revocations, self._ledger.revocations) if record]
        if self._trust is not None:
            held += self._trust.kept_revocations(self.installation)
        held += [record for record in read_bundle(self.layout.trust_bootstrap_path).records
                 if record.get("record") == "revocations"]
        verified: list[dict[str, Any]] = []
        ahead: list[Mapping[str, Any]] = []
        for candidate in held:
            self._sort_revocations(_encoded(candidate), now, verified, ahead, from_bucket=False)
        refused_stored = None if stored is None else self._sort_revocations(stored, now, verified, ahead,
                                                                             from_bucket=True)
        if verified:
            return max(verified, key=lambda record: int(record["sequence"]))
        if ahead:
            signed_at = max(str(record.get("issued_at", "")) for record in ahead)
            raise AuthorityClockBehind(
                f"The newest revocations record {key} was signed at {signed_at}, later than this machine's clock "
                f"({format_timestamp(now)}). Correct the clock; the authority starts once the clock has passed that "
                "time. Nothing needs to be deleted.")
        if refused_stored is not None:
            raise RevocationsUnverified(
                f"The stored revocations record {key} does not verify ({refused_stored.code}) and the authority holds no "
                "verified copy (its issue record, its trust state, the bootstrap bundle and the bucket), so it cannot "
                "tell which hosts "
                "are revoked and does not start. Restore the instance's trust folder from the backup taken with the "
                f"NATS data, or delete {key} from the {CERTIFICATES_BUCKET} bucket to start an empty list, which "
                "forgets every revocation.")
        return None

    def _sort_revocations(self, data: bytes, now: datetime, verified: list[dict[str, Any]],
                          ahead: list[Mapping[str, Any]], *, from_bucket: bool) -> Optional[FrameRefused]:
        """Add a revocations record to ``verified`` when this authority signed it, or to ``ahead`` when it is dated
        later than ``now``; return why it was refused, logged."""

        key = revocations_key(self.installation)
        try:
            verified.append(self._own_record(data, "revocations", key, now))
            return None
        except FrameRefused as refused:
            if refused.code == "not_yet_valid":
                ahead.append(json.loads(data))
            if from_bucket:
                self.logger.error("The stored revocations record does not verify against the authority's key and is "
                                  "not signed again. event=stored_revocations_refused key=%s code=%s at=%s held=%s",
                                  key, refused.code, refused.at, bool(verified))
            else:
                self.logger.warning("A held revocations record does not verify and is not used. "
                                    "event=held_revocations_refused key=%s code=%s at=%s", key, refused.code, refused.at)
            return refused

    async def _sign_revocations(self, now: datetime) -> dict[str, Any]:
        """The next revocations record: the newest verified one's entries, a higher sequence, and a day's life.

        Its own trust store takes it first and the issue record keeps it, then the bucket
        gets it: a record that would lower what the authority holds is never published.
        """

        async with self._lock:
            held = self._newest_revocations(await self._stored_data(revocations_key(self.installation)), now)
            entries = held["body"]["entries"] if held else []
            epoch = int(held["body"]["revocation_epoch"]) if held else 1
            sequence = max(int(held["sequence"]) + 1 if held else 1, int(now.timestamp() * 1000))
            record = self.revocations_record(sequence=sequence, revocation_epoch=epoch, entries=entries, issued=now)
            assert self._trust is not None, "start() opens the trust store first"
            try:
                kept = self._trust.add(_encoded(record), now=now)
            except FrameRefused as refused:
                kept, reason = False, refused.code
            else:
                reason = "older_than_held"
            if not kept:
                raise AuthorityStartRefused(
                    f"The authority's own trust store holds a newer revocations record than any copy it can read "
                    f"({reason}), so signing from those copies could lift a revocation. Restore the instance's trust "
                    "folder from the backup taken with the NATS data.")
            self._ledger.keep_revocations(record)
            self._ledger.save(now)
            await self._put_cert_record(revocations_key(self.installation), _encoded(record))
            self._revocations = record
            if self._own:
                self._publish_bundle()
            return record

    def _publish_bundle(self) -> BootstrapBundle:
        """Write the bundle with the authority's certificate and the newest revocations record."""

        bundle = read_bundle(self.layout.trust_bootstrap_path).with_records([self._own, self._revocations])
        write_bundle(self.layout.trust_bootstrap_path, bundle)
        return bundle

    # -- keeping current --------------------------------------------------------------------------

    async def keep_current(self, *, sleep: Callable[[float], Any] = asyncio.sleep) -> None:
        """Check the authority's records every minute by the wall clock, until its NATS connection closes for good."""

        while True:
            await sleep(UPKEEP_INTERVAL.total_seconds())
            await self.upkeep(self.clock())

    async def upkeep(self, now: datetime) -> None:
        """Sign what is due at ``now``: revocations six hours old, its own certificate at two thirds of its life,
        and the daily forgetting. A step that fails is logged and tried again at the next check; the forgetting,
        which notes the day it ran before it starts, the next day.

        Raises ``AuthorityDisconnected`` once the NATS client gave up reconnecting.
        """

        if self._nc is not None and self._nc.is_closed:
            raise AuthorityDisconnected("The installation authority's NATS connection closed and will not reconnect.")
        # When a failed step runs again: at the next check, or for the forgetting, which notes
        # the day it ran before it starts, once its interval has passed.
        next_check = f"in {int(UPKEEP_INTERVAL.total_seconds())} seconds"
        steps: tuple[tuple[bool, Callable[[datetime], Any], str, str], ...] = (
            (self._revocations_due(now), self._sign_revocations, "revocations_resign_failed", next_check),
            (self._own_certificate_due(now), self._renew_own_certificate, "authority_certificate_renewal_failed",
             next_check),
            (not self._startup_revocations_synced,
             self._sync_active_nats_revocations, "nats_revocation_startup_reconcile_failed", next_check),
            (bool(self._unconfirmed_nats_revocations(now)), self._reconcile_nats_revocations,
             "nats_revocation_reconcile_failed", next_check),
            (self._nats_revocations_signal_due(now), self._refresh_nats_revocations_signal_step,
             "nats_revocations_signal_refresh_failed", next_check),
            (self._forget_due(now), self.forget, "authority_forget_failed",
             f"in {int(FORGET_INTERVAL.total_seconds() // 3600)} hours"),
            (self._dlq_sweep_due(now), self._sweep_delivery_limits_step, "authority_dlq_sweep_failed", next_check),
            (self._pool_reconcile_due(), self._reconcile_catalog_pools_step,
             "authority_pool_reconcile_failed", next_check),
        )
        for due, step, event, again in steps:
            if not due:
                continue
            try:
                await step(now)
            except Exception:
                self.logger.exception("An authority upkeep step failed; it is tried again %s. event=%s installation=%s",
                                      again, event, self.installation)

    def _revocations_due(self, now: datetime) -> bool:
        if not self._revocations:
            return True
        kept = self._ledger.revocations
        if kept and int(kept.get("sequence", 0)) > int(self._revocations.get("sequence", 0)):
            # A record was signed and kept, but its write to UA1_CERTS failed (``retire_host``
            # keeps it before the write). Other hosts learn a revocation only from the bucket,
            # so it is signed and written again at this check, not six hours later.
            return True
        return now - parse_timestamp(self._revocations["issued_at"]) >= REVOCATIONS_RESIGN_INTERVAL

    def _own_certificate_due(self, now: datetime) -> bool:
        if not self._own:
            return False
        issued, expires = parse_timestamp(self._own["body"]["issued_at"]), parse_timestamp(self._own["body"]["expires_at"])
        return now - issued >= (expires - issued) * CERTIFICATE_RENEWAL_SHARE

    def _forget_due(self, now: datetime) -> bool:
        return self._forgotten_at is None or now - self._forgotten_at >= FORGET_INTERVAL

    def _dlq_sweep_due(self, now: datetime) -> bool:
        return bool(self._teams) and (
            self._dlq_swept_at is None or now - self._dlq_swept_at >= DLQ_SWEEP_INTERVAL
        )

    def _pool_reconcile_due(self) -> bool:
        return self._topology is not None and bool(self._teams)

    async def _reconcile_catalog_pools_step(self, now: datetime) -> None:
        """Ensure pool consumers for dynamically added catalog specialists (Step 7a, C10)."""

        _ = now
        if self._topology is None or not self._teams:
            return
        expected_hosts = read_expected_hosts(self.layout.trust_expected_hosts_path)
        catalog_hosts = {
            runtime: expected
            for runtime, expected in expected_hosts.items()
            if expected.agent_types_from_catalog and (set(expected.roles) & _PARTITION_OWNING_ROLES)
        }
        if not catalog_hosts:
            return
        pools_by_team = self._initial_pools_by_team(catalog_hosts, teams=self._teams)
        for team, pools in sorted(pools_by_team.items()):
            await self._topology.ensure_pool_consumers(team, pools)

    def dead_letter_setter(self) -> DeadLetterSetter:
        """Build a ``DeadLetterSetter`` for this authority (routes ``_install`` traffic to its first served team)."""

        assert self.live is not None, "start() first"
        return DeadLetterSetter(self.live, logger=self.logger)

    async def _sweep_delivery_limits_step(self, now: datetime) -> None:
        await self.sweep_delivery_limits()
        self._dlq_swept_at = now

    def _advisory_watch(self, team: str) -> DeliveryAdvisoryWatch:
        watch = self._advisory_watches.get(team)
        if watch is None:
            team_work_stream = f"UA1_TEAM_WORK_{team}"

            def _allowed(_live: LiveHost, stream: str = team_work_stream) -> tuple[str, ...]:
                return (stream,)

            watch = DeliveryAdvisoryWatch(
                team=team,
                consumer=dlq_advisory_authority_consumer_name(team),
                live_fn=lambda: self.live,
                allowed_streams_fn=_allowed,
                logger=self.logger,
            )
            self._advisory_watches[team] = watch
        return watch

    async def poll_delivery_advisories_once(self, *, stop: Optional[asyncio.Event] = None) -> int:
        """Pull captured ``MAX_DELIVERIES`` advisories for each served team's ``UA1_TEAM_WORK_<team>`` (F1)."""

        assert self.live is not None and self._nc is not None, "start() first"
        total = 0
        for team in self._teams:
            if stop is not None and stop.is_set():
                break
            total += await self._advisory_watch(team).poll_once(stop=stop)
        return total

    async def watch_delivery_advisories(self, stop: asyncio.Event) -> None:
        """Continuously watch ``adv_auth~<team>`` on ``UA1_DLQ_ADVISORY_<team>`` for every served team (F1)."""

        assert self.live is not None and self._nc is not None, "start() first"
        if not self._teams:
            await stop.wait()
            return
        await asyncio.gather(*(self._advisory_watch(team).run(stop) for team in self._teams))

    async def sweep_delivery_limits(self, *, stop: Optional[asyncio.Event] = None) -> SweepSummary:
        """Idle-cutoff backstop sweep and near-expiry log check over each served team's ``UA1_TEAM_WORK_<team>`` (A4, F1).

        Administrator Inbox notices for near-expiry messages (including ``UA1_TEAM_WORK_<team>``)
        are written by ``team_services.DeadLetterService`` so the installation authority stays
        free of any database connection (C26).
        """

        assert self.live is not None and self._nc is not None, "start() first"
        setter = self.dead_letter_setter()
        now = self.clock()
        streams_checked = 0
        streams_failed = 0
        consumers_checked = 0
        messages_swept = 0
        stopped_full = False
        duration_ms = 0.0
        near_expiry: list[NearExpiryMessage] = []
        for team in self._teams:
            if stop is not None and stop.is_set():
                break
            team_summary = await sweep_exhausted_streams(
                self._nc,
                (f"UA1_TEAM_WORK_{team}",),
                setter,
                team=team,
                stop=stop,
                logged_stranded=self._logged_stranded_dlq,
                now=now,
                near_expiry_margin_seconds=self._near_expiry_margin_seconds,
                logger=self.logger,
            )
            streams_checked += team_summary.streams_checked
            streams_failed += team_summary.streams_failed
            consumers_checked += team_summary.consumers_checked
            messages_swept += team_summary.messages_swept
            stopped_full = stopped_full or team_summary.stopped_full
            duration_ms += team_summary.duration_ms
            near_expiry.extend(team_summary.near_expiry)
        log_fn = (
            self.logger.warning
            if (messages_swept > 0 or stopped_full or streams_failed > 0 or near_expiry)
            else self.logger.debug
        )
        log_fn(
            "Completed installation authority dead-letter sweep pass. "
            "event=authority_dlq_sweep_pass installation=%s teams=%s streams_checked=%s "
            "streams_failed=%s consumers_checked=%s messages_swept=%s near_expiry=%s stopped_full=%s duration_ms=%.1f",
            self.installation,
            len(self._teams),
            streams_checked,
            streams_failed,
            consumers_checked,
            messages_swept,
            len(near_expiry),
            stopped_full,
            duration_ms,
        )
        return SweepSummary(
            streams_checked=streams_checked,
            consumers_checked=consumers_checked,
            messages_swept=messages_swept,
            stopped_full=stopped_full,
            duration_ms=duration_ms,
            streams_failed=streams_failed,
            near_expiry=tuple(near_expiry),
        )

    async def _renew_own_certificate(self, now: datetime) -> None:
        """Replace the authority's own certificate and sign with the new one from now on.

        It goes to ``UA1_CERTS`` before it signs anything: a host reads a certificate a frame
        names and it does not hold yet from there, a joining host too (``joining.join``,
        ``fetch_trust``), since its own copy of the bootstrap bundle, on another machine made
        when it was set up, never learns of the new one. The bundle on this machine is written
        again for hosts that start later. The old one still signs for the overlap (5
        minutes), so replies on their way stay valid.
        """

        assert self.live is not None, "start() first"
        async with self._issue_lock:
            current = self._own
            request = self._own_request(tuple(current["body"]["teams"]))
            record = await self._issue(request, replaces=str(current["body"]["certificate_id"]),
                                       after_epoch=int(current["body"]["membership_epoch"]),
                                       revocation_epoch=int(self._revocations["body"]["revocation_epoch"]), now=now)
            self._own = record
            self.live.identity = self.live.identity.with_certificate(self._held_certificate(record))
            self._publish_bundle()
        self.logger.info("The authority renewed its own certificate. event=authority_certificate_renewed "
                         "membership_epoch=%s expires_at=%s", record["body"]["membership_epoch"],
                         record["body"]["expires_at"])

    async def forget(self, now: datetime) -> int:
        """Forget old trust records, and delete the certificates receivers forget from ``UA1_CERTS``; return how many.

        README "Forgetting": writers delete a record once receivers forget it and keep revoked
        certificates. Epochs never come back: the issue record keeps the highest one issued.
        """

        assert self._trust is not None, "start() first"
        self._forgotten_at = now
        forgotten = self._trust.store.forget(now)
        kept = kept_for(CERTIFICATE)
        assert kept is not None
        bucket = await self._records()
        deleted = 0
        for key in await self._bucket_keys(f"host.{self.installation}."):
            data = await self._stored_data(key)
            if not data:
                continue
            try:
                raw_doc = json.loads(data)
                issued = parse_timestamp(str(raw_doc["issued_at"]))
            except (ValueError, KeyError, TypeError):
                continue  # not a record this authority could have written; it reads nothing from it
            if raw_doc.get("record") != CERTIFICATE or now - issued < kept:
                continue
            # Verify signature and key binding before deleting or mutating IssueLedger (F10/DI-6).
            try:
                document = self._own_record(data, CERTIFICATE, key, issued)
            except FrameRefused:
                continue
            body = document["body"]
            if self._listed(body):
                continue
            await retry_kv_no_responders(
                lambda: bucket.delete(key),
                bucket=CERTIFICATES_BUCKET,
                action="delete",
                key=key,
                logger=self.logger,
            )
            if isinstance(body, Mapping) and body.get("certificate_id"):
                self._ledger.forget_certificate_partitions(str(body["certificate_id"]))
            deleted += 1
        if deleted:
            self._ledger.save(now)
        self.logger.info("The authority forgot old trust records. event=authority_records_forgotten forgotten=%s "
                         "deleted=%s", forgotten, deleted)
        return deleted

    def _listed(self, body: Mapping[str, Any]) -> bool:
        """Whether the revocations record lists this certificate or its key."""

        key_id = body.get("application_key", {}).get("key_id") if isinstance(body.get("application_key"), dict) else None
        for entry in self._revocations.get("body", {}).get("entries", []):
            if entry.get("certificate_id") == body.get("certificate_id") or (
                    entry.get("runtime") == body.get("runtime") and entry.get("key_id") == key_id):
                return True
        return False

    # -- certificates -----------------------------------------------------------------------------

    async def _take_issued_certificates(self, now: datetime) -> None:
        """Hold every certificate this authority issued, so it recognises the hosts that renew with them."""

        assert self.live is not None
        for key in await self._bucket_keys(f"host.{self.installation}."):
            stored = await self._stored("certificate", key, now)
            if stored is None:
                continue
            try:
                self.live.trust.add(_encoded(stored), now=now)
            except FrameRefused as refused:
                # An ended or revoked certificate no longer counts; renewals with it are refused.
                self.logger.info("A stored certificate is not taken. event=stored_certificate_skipped key=%s code=%s",
                                 key, refused.code)

    async def _latest_certificate(self, runtime: str, now: datetime) -> Optional[dict[str, Any]]:
        """The stored certificate of ``runtime`` with the highest membership epoch that this authority signed.

        A key whose record does not verify is skipped and counts for nothing: anyone with
        Records in ``UA1_CERTS`` are verified against the authority's key before use.
        """

        prefix = f"host.{self.installation}.{runtime}."
        epochs = sorted((int(key.rsplit(".", 1)[1]) for key in await self._bucket_keys(prefix)
                         if key.rsplit(".", 1)[1].isdigit()), reverse=True)
        for epoch in epochs:
            stored = await self._stored("certificate", certificate_key(self.installation, runtime, epoch), now)
            if stored is not None:
                return stored
        return None

    def _newest_epoch(self, runtime: str, *records: Optional[Mapping[str, Any]]) -> int:
        """The highest membership epoch issued to ``runtime``: of ``records`` and of the issue record."""

        return max([self._ledger.highest_epoch(runtime),
                    *(int(record["body"]["membership_epoch"]) for record in records if record is not None)])

    def _reusable(self, stored: Optional[Mapping[str, Any]], key_id: str, public_key: str, nats_public_key: str,
                  now: datetime) -> bool:
        """Whether a host asking again can keep its newest certificate: same keys, and over a third of its life left.

        Only the newest certificate issued to the runtime is handed back: an older one was
        replaced, and the authority itself refuses it once the overlap has passed.
        """

        if stored is None:
            return False
        body = stored["body"]
        issued, expires = parse_timestamp(body["issued_at"]), parse_timestamp(body["expires_at"])
        return ((body["application_key"]["key_id"], body["application_key"]["public_key"]) == (key_id, public_key)
                and body["nats_public_key"] == nats_public_key
                and int(body["membership_epoch"]) >= self._ledger.highest_epoch(str(body["runtime"]))
                and expires - now > (expires - issued) / 3)

    def _own_request(self, teams: Iterable[str]) -> CertificateRequest:
        return CertificateRequest(runtime=AUTHORITY_RUNTIME, teams=tuple(sorted(teams)), roles=(AUTHORITY_ROLE,),
                                  agent_types=(), session_limit=0, connection_class="connected",
                                  key_id=self.host_keys.key_id, public_key=self.host_keys.public_key_text,
                                  nats_public_key=self.host_keys.nats_public_key)

    async def _own_certificate(self, teams: list[str], revocation_epoch: int, now: datetime) -> dict[str, Any]:
        """The authority's certificate at start: its newest one while reusable, or a new one.

        The newest is the bucket's or the bundle's: a bucket that lost it gets it back.
        """

        stored = await self._latest_certificate(AUTHORITY_RUNTIME, now)
        bundled = self._bundled_own_certificates(now)
        held = max([record for record in (stored, *bundled) if record is not None],
                   key=lambda record: int(record["body"]["membership_epoch"]), default=None)
        if self._reusable(held, self.host_keys.key_id, self.host_keys.public_key_text, self.host_keys.nats_public_key,
                          now) and held is not None and set(held["body"]["teams"]) == set(teams or held["body"]["teams"]):
            try:
                await self._store_certificate(held)
            except FrameRefused as refused:
                # Its trust store holds another certificate under that epoch (an older bundle):
                # a new epoch keeps every holder's copy unambiguous.
                self.logger.warning("The authority's newest certificate conflicts with one it holds; it gets a new "
                                    "one. event=authority_certificate_conflict key=%s code=%s", held["key"], refused.code)
            else:
                if held is not stored:
                    self.logger.warning("The bucket lacked the authority's certificate; it was written again from the "
                                        "bundle. event=authority_certificate_restored key=%s", held["key"])
                return held
        replaces = held["body"]["certificate_id"] if held and parse_timestamp(held["body"]["expires_at"]) > now else None
        return await self._issue(self._own_request(teams or (held["body"]["teams"] if held else ())),
                                 replaces=replaces, after_epoch=self._newest_epoch(AUTHORITY_RUNTIME, held),
                                 revocation_epoch=revocation_epoch, now=now)

    def _bundled_own_certificates(self, now: datetime) -> list[dict[str, Any]]:
        """The authority's own certificates in the bootstrap bundle that it signed and that have not ended."""

        bundled = []
        for record in read_bundle(self.layout.trust_bootstrap_path).records:
            body = record.get("body")
            if record.get("record") != CERTIFICATE or not isinstance(body, dict) or body.get("runtime") != AUTHORITY_RUNTIME:
                continue
            try:
                bundled.append(self._own_record(_encoded(record), CERTIFICATE, str(record.get("key")), now))
            except FrameRefused:
                continue  # an ended or foreign certificate in the bundle is not the authority's to reuse
        return bundled

    def _held_certificate(self, record: Mapping[str, Any]) -> HostCertificate:
        assert self._trust is not None
        body = record["body"]
        certificate = self._trust.store.host_certificate(self.installation, str(body["runtime"]),
                                                         int(body["membership_epoch"]))
        assert certificate is not None  # it verified against the authority's own key when it was taken
        return certificate

    async def _store_certificate(self, record: Mapping[str, Any]) -> None:
        """Write a certificate this authority signed to the bucket, unless the bucket holds exactly it."""

        assert self._trust is not None
        self._trust.add(_encoded(record), now=self.clock())
        key = str(record["key"])
        data = await self._stored_data(key)
        try:
            same = data is not None and json.loads(data) == dict(record)
        except ValueError:
            same = False
        if not same:
            await self._put_cert_record(key, _encoded(record))

    async def _issue(
        self,
        request: CertificateRequest,
        *,
        replaces: Optional[str],
        after_epoch: int,
        revocation_epoch: int,
        now: datetime,
        renewal: Optional[tuple[str, str]] = None,
        partitions: tuple[int, ...] = (),
        partition_sequences: Optional[Mapping[int, int]] = None,
        connection: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Sign a certificate at the epoch above ``after_epoch`` and every one issued, keep it, then publish it.

        Its own trust store takes it, the issue record keeps its epoch (and a renewal's
        answer under ``renewal``: retry key, body digest, partitions and connection credential),
        and only then the bucket gets it, so a lost reply or a lost bucket never makes an epoch
        name two certificates.
        """

        assert self._trust is not None, "start() opens the trust store first"
        epoch = max(after_epoch, self._ledger.highest_epoch(request.runtime)) + 1
        if epoch > MAX_EPOCH:
            raise ValueError(f"no membership epoch is left for {request.runtime}")
        record = self.certificate_record(request, epoch=epoch, revocation_epoch=revocation_epoch, issued=now,
                                         replaces=replaces)
        self._ledger.take_epoch(request.runtime, epoch)
        self._ledger.record_certificate_partitions(
            str(record["body"]["certificate_id"]),
            partition_sequences if partition_sequences is not None else {},
        )
        self._trust.add(_encoded(record), now=now)
        if renewal is not None:
            self._ledger.store_renewal(
                renewal[0],
                record,
                renewal[1],
                now,
                partitions=partitions,
                connection=connection,
            )
        self._ledger.save(now)
        await self._put_cert_record(certificate_key(self.installation, request.runtime, epoch), _encoded(record))
        self.logger.info("Issued a host certificate. event=host_certificate_issued runtime=%s membership_epoch=%s "
                         "key_id=%s replaces=%s", request.runtime, epoch, request.key_id, replaces)
        return record

    # -- partition ownership reads and credential sizing -----------------------------------------

    def _known_teams(self) -> Optional[frozenset[str]]:
        """Teams whose message streams exist on this authority (FA-6), or ``None`` before ``start``."""

        if self._started or self._teams:
            return frozenset(self._teams)
        return None

    async def _read_host_partition_ownership(
        self,
        runtime: str,
        teams: Iterable[str],
        now: datetime,
    ) -> tuple[dict[str, dict[int, int]], dict[str, dict[int, tuple[int, str]]]]:
        """Read verified ``partition_owner`` records for ``runtime`` across ``teams`` from ``UA1_PLACEMENT``.

        Returns ``(owned_by_team, released_by_team)`` where ``owned_by_team[team]`` maps each owned
        partition number to its verified ``partition_owner`` record sequence (C17), and
        ``released_by_team[team]`` maps each released partition number to ``(host_epoch, reason)``.
        Uses monotonic ``held`` replay protection (F13/SEC-07). Listing failures propagate fail-closed;
        records that fail signature, sequence, or key verification are logged and ignored.
        """

        if self._js is None or self._trust is None:
            return {}, {}
        owned: dict[str, dict[int, int]] = {}
        released: dict[str, dict[int, tuple[int, str]]] = {}
        bucket = await retry_kv_no_responders(
            lambda: self._js.key_value(PLACEMENT_BUCKET),
            bucket=PLACEMENT_BUCKET,
            action="key_value",
            logger=self.logger,
        )
        for team in sorted(set(teams)):
            keys = await list_keys(self._js, PLACEMENT_BUCKET, f"{team}.partition.")
            for key in keys:
                try:
                    entry = await retry_kv_no_responders(
                        lambda: bucket.get(key),
                        bucket=PLACEMENT_BUCKET,
                        action="get",
                        key=key,
                        logger=self.logger,
                    )
                except KeyNotFoundError:
                    continue
                if not entry.value:
                    continue
                try:
                    verified = self._verify_partition_owner(key, entry.value, now=now)
                    rec_body: Any = verified.body
                    if rec_body.team != team:
                        raise FrameRefused("invalid_body", "partition_owner team differs from key prefix",
                                           at="/body/team")
                except FrameRefused as refused:
                    self.logger.warning(
                        "A partition ownership record did not verify and is ignored during renewal. "
                        "event=authority_partition_owner_refused runtime=%s team=%s key=%s code=%s at=%s",
                        runtime,
                        team,
                        key,
                        refused.code,
                        refused.at,
                    )
                    continue
                if rec_body.host != runtime:
                    continue
                if rec_body.state == OWNED:
                    owned.setdefault(team, {})[int(rec_body.partition)] = int(verified.document.sequence)
                elif rec_body.state == RELEASED:
                    released.setdefault(team, {})[int(rec_body.partition)] = (
                        int(rec_body.host_epoch),
                        str(rec_body.reason),
                    )
        return owned, released

    def _validate_requested_partitions(
        self,
        certificate: HostCertificate,
        asked: Any,
        *,
        give_up: bool,
        owned_by_team: Mapping[str, Mapping[int, int]],
        released_by_team: Mapping[str, Mapping[int, Any]],
    ) -> tuple[int, ...]:
        """Validate ``host.renew`` ``partitions`` against verified ``owned`` records (A5)."""

        if asked is None:
            return ()
        if not isinstance(asked, list):
            raise FrameRefused("invalid_body", "partitions must be a list of partition numbers", at="/body/partitions")
        if not asked:
            return ()
        if len(set(asked)) != len(asked):
            raise FrameRefused("invalid_body", "partitions must not repeat a partition number", at="/body/partitions")
        for number in asked:
            if type(number) is not int or not 0 <= number < self.partitions:
                raise FrameRefused(
                    "invalid_body",
                    f"partition {number!r} is outside 0..{self.partitions - 1}",
                    at="/body/partitions",
                )
        if give_up:
            raise FrameRefused(
                "invalid_body",
                "a renewal giving up agents cannot ask for partitions",
                at="/body/partitions",
            )
        if not (certificate.roles & _PARTITION_OWNING_ROLES):
            raise FrameRefused(
                "invalid_body",
                "only lead_host or worker_host runtimes own partitions",
                at="/body/partitions",
            )
        if len(certificate.teams) != 1:
            raise FrameRefused(
                "invalid_body",
                "a partition-owning host must serve exactly one team",
                at="/body/partitions",
            )
        team = next(iter(certificate.teams))
        owned = owned_by_team.get(team, {})
        released = released_by_team.get(team, {})
        for number in asked:
            if number in released or number not in owned:
                raise FrameRefused(
                    "invalid_body",
                    f"host {certificate.runtime} does not hold an owned partition record for partition {number}",
                    at="/body/partitions",
                )
        return tuple(sorted(asked))

    def _prepare_connection_credential(
        self,
        *,
        runtime: str,
        teams: Sequence[str],
        roles: Sequence[str],
        agent_types: Sequence[str],
        nats_public_key: str,
        partitions: Sequence[int],
        expected: Optional[ExpectedHost],
        now: datetime,
        cert_expires_at: datetime,
    ) -> tuple[Optional[dict[str, Any]], int, int]:
        """Compute exact NATS user JWT byte size and optionally mint the signed ``connection`` credential.

        Always uses ``roles_permissions`` (S3 per-role partition filling) and ``max_credential_bytes``
        so team services and the authority always agree on credential fit.
        """

        sorted_teams = tuple(sorted(set(teams)))
        sorted_roles = tuple(sorted(set(roles)))
        sorted_pools = tuple(sorted(set(agent_types)))
        partitions_by_team: dict[str, tuple[int, ...]] = {}
        if partitions:
            sorted_parts = tuple(sorted(set(partitions)))
            for team in sorted_teams:
                partitions_by_team[team] = sorted_parts
        pools_by_team = {team: sorted_pools for team in sorted_teams} if sorted_pools else {}
        edges_by_team = (
            {team: expected.edges[team] for team in sorted_teams if team in expected.edges}
            if expected is not None and expected.edges
            else {}
        )
        placement = HostPlacement(
            runtime=runtime,
            teams=sorted_teams,
            partitions=partitions_by_team,
            pools=pools_by_team,
            edges=edges_by_team,
            installation=self.installation,
        )
        limit = max_credential_bytes()
        if self._nats_account_signing_key is not None and self._nats_account_public_key is not None:
            filled = roles_permissions(
                [role_permissions(role) for role in sorted_roles],
                placement,
                partition_count=self.partitions,
            )
            raw_expiry = min(now + timedelta(seconds=self.credential_lifetime_seconds), cert_expires_at)
            exp_ts = int(raw_expiry.timestamp())
            iat_ts = int(now.timestamp())
            token = encode_user_jwt(
                self._nats_account_signing_key,
                self._nats_account_public_key,
                nats_public_key,
                runtime,
                filled,
                issued_at=iat_ts,
                expires_at=exp_ts,
            )
            size_bytes = len(token.encode("ascii"))
            connection: Optional[dict[str, Any]] = {
                "type": "nats_user_jwt",
                "jwt": token,
                "expires_at": format_timestamp(datetime.fromtimestamp(exp_ts, tz=timezone.utc)),
            }
            return connection, size_bytes, limit

        public_key_bytes(nats_public_key)
        size_bytes = user_credential_bytes(
            sorted_roles,
            placement,
            partition_count=self.partitions,
            user_public_key=nats_public_key,
            account_public_key=self._nats_account_public_key,
        )
        return None, size_bytes, limit

    def _schedule_post_flush(
        self,
        deferred: Optional[list[Callable[[], Awaitable[None]]]],
        action: Callable[[], Awaitable[None]],
    ) -> Optional[Awaitable[None]]:
        if deferred is not None:
            deferred.append(action)
            return None
        return action()

    # -- answering ------------------------------------------------------------------------------

    async def _handle_live(self, verified: VerifiedFrame) -> dict[str, Any] | ReplyWithAfterFlush:
        """LiveHost request handler: flushes the reply before running any NATS key revocations (C01)."""

        deferred: list[Callable[[], Awaitable[None]]] = []
        body = await self._dispatch(verified, deferred=deferred)
        if not deferred:
            return body

        async def _after_flush() -> None:
            for action in deferred:
                await action()

        return ReplyWithAfterFlush(body=body, after_flush=_after_flush)

    async def handle(self, verified: VerifiedFrame) -> dict[str, Any]:
        return await self._dispatch(verified, deferred=None)

    async def _dispatch(
        self,
        verified: VerifiedFrame,
        *,
        deferred: Optional[list[Callable[[], Awaitable[None]]]],
    ) -> dict[str, Any]:
        if verified.other_contract:
            return await self.answer_other_contract(verified, deferred=deferred)
        if verified.frame.kind == "host.join":
            return await self.answer_join(verified, deferred=deferred)
        if verified.frame.kind == "host.renew":
            return await self.answer_renew(verified, deferred=deferred)
        if verified.frame.kind == "host_joins.list":
            return await self.answer_host_joins_list(verified)
        if verified.frame.kind == "host_joins.decide":
            return await self.answer_host_joins_decide(verified)
        if verified.frame.kind == "host_joins.recommend":
            return await self.answer_host_joins_recommend(verified)
        if verified.frame.kind == "host_invites.create":
            return await self.answer_host_invites_create(verified)
        if verified.frame.kind == "host_invites.list":
            return await self.answer_host_invites_list(verified)
        if verified.frame.kind == "host_invites.revoke":
            return await self.answer_host_invites_revoke(verified)
        if verified.frame.kind == "hosts.retire":
            return await self.answer_hosts_retire(verified)
        if verified.frame.kind.startswith(("federation.", "federation_invites.", "team_links.", "external_peers.")):
            return await self._handle_phase6_admin(verified)
        raise Unsupported(verified.frame.kind)

    def _approved_remote_expected(self, runtime: str) -> Optional[ExpectedHost]:
        """Convert an administrator-approved remote host record into an ``ExpectedHost``."""

        approved = self._joins.approved_host(runtime)
        if approved is None:
            return None
        if not remote_hosts_active():
            self.logger.warning(
                "Refusing approved remote host while Protocol 1.1 remote hosts are inactive. "
                "event=remote_host_admission_inactive runtime=%s",
                runtime,
            )
            return None
        scope = approved["scope"]
        return ExpectedHost(
            runtime=str(approved["runtime"]),
            key_id=str(approved["key_id"]),
            public_key=str(approved["public_key"]),
            roles=frozenset(scope["roles"]),
            teams=frozenset(scope["teams"]),
            agent_types=frozenset(scope["agent_types"]),
            session_limit=int(scope["session_limit"]),
            agent_types_from_catalog=False,
            connection_class=str(scope["connection_class"]),
            deployment=str(scope["deployment"]),
        )

    @staticmethod
    def _require_sender_role(verified: VerifiedFrame, required_role: str) -> Optional[dict[str, Any]]:
        cert = verified.certificate
        if cert is None or required_role not in cert.roles:
            return {
                "outcome": "not_allowed",
                "message": f"Only a {required_role} host may call {verified.frame.kind}.",
            }
        return None

    async def answer_host_joins_list(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "gateway")
        if refused is not None:
            return refused
        body = verified.require_body(HostJoinsListBody)
        states = None if body.states is MISSING else tuple(str(s) for s in body.states)
        limit = None if body.limit is MISSING else int(body.limit)
        async with self._issue_lock:
            joins = self._joins.list_joins(
                states=states or None,
                limit=limit,
                now=self.clock(),
            )
        return {"outcome": "ok", "joins": joins}

    async def answer_host_joins_decide(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "gateway")
        if refused is not None:
            return refused
        body = verified.require_body(HostJoinsDecideBody)
        if body.decision == "approve" and not remote_hosts_active():
            self.logger.warning(
                "Refusing host_joins.decide(approve) while Protocol 1.1 remote hosts are inactive. "
                "event=remote_host_admission_inactive join_id=%s",
                body.join_id,
            )
            return {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}
        approved_scope = None if body.approved_scope is MISSING else wire_dump(body.approved_scope)
        async with self._issue_lock:
            outcome, join_record, message = self._joins.decide_join(
                body.join_id,
                decision=body.decision,
                actor_person_id=body.actor_person_id,
                known_teams=self._known_teams(),
                now=self.clock(),
                approved_scope=approved_scope,
                note=wire_optional(body.note),
            )
        if outcome == "ok" and join_record is not None:
            return {"outcome": "ok", "join": join_record}
        return {"outcome": outcome, "message": message}

    async def answer_host_joins_recommend(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "lead_host")
        if refused is not None:
            return refused
        if not remote_hosts_active():
            return {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}
        body = verified.require_body(HostJoinsRecommendBody)
        async with self._issue_lock:
            outcome, join_record, message = self._joins.recommend_join(
                body.join_id,
                suggested_decision=body.suggested_decision,
                recommended_by_runtime=verified.frame.issuer.runtime,
                summary=body.summary,
                notes=wire_optional(body.notes),
                now=self.clock(),
            )
        if outcome == "ok" and join_record is not None:
            return {"outcome": "ok", "join": join_record}
        return {"outcome": outcome, "message": message}

    async def answer_host_invites_create(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "gateway")
        if refused is not None:
            return refused
        if not remote_hosts_active():
            self.logger.warning(
                "Refusing host_invites.create while Protocol 1.1 remote hosts are inactive. "
                "event=remote_host_admission_inactive"
            )
            return {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}
        body = verified.require_body(HostInvitesCreateBody)
        scope = wire_dump(body.scope)
        scope_err = validate_scope_bounds(scope, known_teams=self._known_teams())
        if scope_err is not None:
            return {"outcome": "invalid_scope", "message": scope_err}
        async with self._issue_lock:
            invite_record, secret = self._joins.create_invite(
                scope=scope,
                ttl_seconds=int(body.ttl_seconds),
                actor_person_id=body.actor_person_id,
                now=self.clock(),
                pinned_public_key_sha256=wire_optional(body.pinned_public_key_sha256),
                note=wire_optional(body.note),
            )
        return {"outcome": "ok", "invite": invite_record, "secret": secret}

    async def answer_host_invites_list(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "gateway")
        if refused is not None:
            return refused
        body = verified.require_body(HostInvitesListBody)
        states = None if body.states is MISSING else tuple(str(s) for s in body.states)
        limit = None if body.limit is MISSING else int(body.limit)
        async with self._issue_lock:
            invites = self._joins.list_invites(
                states=states or None,
                limit=limit,
                now=self.clock(),
            )
        return {"outcome": "ok", "invites": invites}

    async def answer_host_invites_revoke(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "gateway")
        if refused is not None:
            return refused
        body = verified.require_body(HostInvitesRevokeBody)
        async with self._issue_lock:
            outcome, invite_record = self._joins.revoke_invite(
                body.invite_id,
                actor_person_id=body.actor_person_id,
                now=self.clock(),
                note=wire_optional(body.note),
            )
        if outcome == "ok" and invite_record is not None:
            return {"outcome": "ok", "invite": invite_record}
        if outcome == "already_used":
            return {"outcome": "already_used", "message": "This invite has already been used."}
        return {"outcome": "not_found", "message": f"Host invite {body.invite_id!r} was not found."}

    async def answer_hosts_retire(self, verified: VerifiedFrame) -> dict[str, Any]:
        refused = self._require_sender_role(verified, "gateway")
        if refused is not None:
            return refused
        body = verified.require_body(HostsRetireBody)
        runtime = body.runtime
        if runtime == AUTHORITY_RUNTIME:
            self.logger.warning(
                "Refused to retire the installation authority's own host. "
                "event=authority_self_retire_refused installation=%s",
                self.installation,
            )
            return {"outcome": "not_allowed", "message": _OWN_HOST_NOT_RETIRED}
        raw_reason = str(wire_optional(body.reason, "") or "decommissioned").strip()
        revocation_reason = raw_reason if raw_reason in _REVOCATION_REASONS else "decommissioned"
        actor = body.actor_person_id
        now = self.clock()
        async with self._issue_lock:
            if self._joins.is_retired(runtime):
                return {"outcome": "already_retired", "message": f"Host {runtime!r} is already retired."}
            revoked_certs = await self._host_certificates_for_revocation(runtime, now)
            has_approved = self._joins.approved_host(runtime) is not None
            all_expected = read_expected_hosts(self.layout.trust_expected_hosts_path)
            if not revoked_certs and not has_approved and runtime not in all_expected:
                return {"outcome": "not_found", "message": f"Host {runtime!r} was not found."}
        if revoked_certs:
            await self.retire_host(runtime, reason=revocation_reason)
        async with self._issue_lock:
            self._joins.mark_host_retired(runtime, actor_person_id=actor, reason=raw_reason, now=now)
            rev_epoch = int((self._revocations.get("body") or {}).get("revocation_epoch", 1))
        return {
            "outcome": "ok",
            "runtime": runtime,
            "retired_at": format_timestamp(now),
            "revoked_certificate_ids": [str(cert.certificate_id) for cert in revoked_certs],
            "revocation_epoch": rev_epoch,
        }

    async def _publish_signed_agreement(
        self,
        pairing: Mapping[str, Any],
        *,
        now: datetime,
        revoked: bool = False,
    ) -> None:
        """Sign and store ``agreement.<peer>`` in ``UA1_CERTS`` (or immediately expire on revoke)."""

        peer = str(pairing["peer"])
        scope = pairing.get("approved_scope") or pairing["scope"]
        key = f"agreement.{peer}"
        seq = self._federation.next_sequence(key, now=now)
        issued_at = now
        if revoked:
            expires_at = now + timedelta(milliseconds=1)
        elif scope.get("expires_at"):
            expires_at = parse_timestamp(str(scope["expires_at"]))
        else:
            expires_at = now + timedelta(days=365)
        body: dict[str, Any] = {
            "agreement_id": str(pairing.get("agreement_id") or f"agr_{peer}_{seq}"),
            "installation": self.installation,
            "peer": peer,
            "authority_keys": [dict(k) for k in pairing["authority_keys"]],
            "teams": list(scope["teams"]),
            "kinds": list(scope["kinds"]),
            "quotas": dict(scope["quotas"]),
            "peer_endpoint": str(pairing["peer_endpoint"]),
            "issued_at": format_timestamp(issued_at),
            "expires_at": format_timestamp(expires_at),
        }
        if pairing.get("contract_sha256"):
            body["contract_sha256"] = str(pairing["contract_sha256"])
        if scope.get("peer_teams"):
            body["peer_teams"] = list(scope["peer_teams"])
        doc = {
            "record": "agreement",
            "protocol": PROTOCOL,
            "key": key,
            "writer": {
                "type": "authority",
                "installation": self.installation,
                "key_id": self.authority.key_id,
            },
            "sequence": seq,
            "issued_at": format_timestamp(issued_at),
            "body": body,
            "algorithm": "ed25519",
        }
        signed = sign_state(doc, self.authority.private_key)
        raw = json.dumps(signed, separators=(",", ":")).encode("utf-8")
        if self._js is not None:
            await self._put_cert_record(key, raw)

    async def _publish_signed_team_link(
        self,
        link: Mapping[str, Any],
        *,
        now: datetime,
        revoked: bool = False,
    ) -> None:
        """Sign and store ``team_link.<from_team>.<to_team>`` in ``UA1_CERTS``."""

        from_team = str(link["from_team"])
        to_team = str(link["to_team"])
        key = f"team_link.{from_team}.{to_team}"
        seq = self._federation.next_sequence(key, now=now)
        issued_at = now
        expires_at = now + timedelta(milliseconds=1) if revoked else parse_timestamp(str(link["expires_at"]))
        body: dict[str, Any] = {
            "link_id": str(link["link_id"]),
            "installation": self.installation,
            "from_team": from_team,
            "to_team": to_team,
            "kinds": list(link["kinds"]),
            "issued_at": format_timestamp(issued_at),
            "expires_at": format_timestamp(expires_at),
        }
        if link.get("quotas"):
            body["quotas"] = dict(link["quotas"])
        doc = {
            "record": "team_link",
            "protocol": PROTOCOL,
            "key": key,
            "writer": {
                "type": "authority",
                "installation": self.installation,
                "key_id": self.authority.key_id,
            },
            "sequence": seq,
            "issued_at": format_timestamp(issued_at),
            "body": body,
            "algorithm": "ed25519",
        }
        signed = sign_state(doc, self.authority.private_key)
        raw = json.dumps(signed, separators=(",", ":")).encode("utf-8")
        if self._js is not None:
            await self._put_cert_record(key, raw)

    def _require_any_sender_role(self, verified: VerifiedFrame, roles: tuple[str, ...]) -> Optional[dict[str, Any]]:
        cert = verified.certificate
        if cert is None or not (cert.roles & set(roles)):
            return {
                "outcome": "not_allowed",
                "message": f"Only {', '.join(roles)} hosts may call {verified.frame.kind}.",
            }
        return None

    async def _handle_phase6_admin(self, verified: VerifiedFrame) -> dict[str, Any]:
        kind = verified.frame.kind
        now = self.clock()

        if kind == "federation.list":
            refused = self._require_any_sender_role(verified, ("gateway", "lead_host"))
            if refused is not None:
                return refused
            fed_list = verified.require_body(FederationListBody)
            async with self._issue_lock:
                pairings = self._federation.list_pairings(
                    states=wire_optional(fed_list.states),
                    limit=None if fed_list.limit is MISSING else int(fed_list.limit),
                )
            return {"outcome": "ok", "pairings": pairings}

        if kind == "federation.propose":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            fed_prop = verified.require_body(FederationProposeBody)
            if not federation_active():
                self.logger.warning(
                    "Refusing federation.propose while Protocol 1.2 federation is inactive. "
                    "event=federation_admission_inactive peer=%s",
                    fed_prop.peer,
                )
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            async with self._issue_lock:
                outcome, pairing, msg = self._federation.propose_pairing(
                    peer=fed_prop.peer,
                    peer_endpoint=fed_prop.peer_endpoint,
                    authority_keys=[wire_dump(k) for k in fed_prop.authority_keys],
                    scope=wire_dump(fed_prop.scope),
                    now=now,
                    known_teams=self._known_teams(),
                    contract_sha256=wire_optional(fed_prop.contract_sha256),
                    invite=None if fed_prop.invite is MISSING else wire_dump(fed_prop.invite),
                    actor_person_id=wire_optional(fed_prop.actor_person_id),
                    note=wire_optional(fed_prop.note),
                )
            if outcome == "ok" and pairing is not None:
                if pairing["state"] == "active":
                    await self._publish_signed_agreement(pairing, now=now)
                return {"outcome": "ok", "pairing": pairing}
            return {"outcome": outcome, "message": msg}

        if kind == "federation.decide":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            fed_dec = verified.require_body(FederationDecideBody)
            if fed_dec.decision == "approve" and not federation_active():
                self.logger.warning(
                    "Refusing federation.decide(approve) while Protocol 1.2 federation is inactive. "
                    "event=federation_admission_inactive pairing_id=%s",
                    fed_dec.pairing_id,
                )
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            async with self._issue_lock:
                outcome, pairing, msg = self._federation.decide_pairing(
                    fed_dec.pairing_id,
                    decision=fed_dec.decision,
                    actor_person_id=fed_dec.actor_person_id,
                    now=now,
                    known_teams=self._known_teams(),
                    approved_scope=None if fed_dec.approved_scope is MISSING else wire_dump(fed_dec.approved_scope),
                    note=wire_optional(fed_dec.note),
                )
            if outcome == "ok" and pairing is not None:
                if pairing["state"] == "active":
                    await self._publish_signed_agreement(pairing, now=now)
                return {"outcome": "ok", "pairing": pairing}
            return {"outcome": outcome, "message": msg}

        if kind == "federation.recommend":
            refused = self._require_sender_role(verified, "lead_host")
            if refused is not None:
                return refused
            if not federation_active():
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            fed_rec = verified.require_body(FederationRecommendBody)
            async with self._issue_lock:
                outcome, pairing, msg = self._federation.recommend_pairing(
                    fed_rec.pairing_id,
                    suggested_decision=fed_rec.suggested_decision,
                    recommended_by_runtime=verified.frame.issuer.runtime,
                    summary=fed_rec.summary,
                    now=now,
                    notes=wire_optional(fed_rec.notes),
                )
            if outcome == "ok" and pairing is not None:
                return {"outcome": "ok", "pairing": pairing}
            return {"outcome": outcome, "message": msg}

        if kind == "federation.revoke":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            fed_rev = verified.require_body(FederationRevokeBody)
            peer = fed_rev.peer
            async with self._issue_lock:
                outcome, pairing, msg = self._federation.revoke_peer(
                    peer,
                    actor_person_id=fed_rev.actor_person_id,
                    now=now,
                    reason=wire_optional(fed_rev.reason),
                )
            if outcome == "ok" and pairing is not None:
                await self._publish_signed_agreement(pairing, now=now, revoked=True)
                return {"outcome": "ok", "peer": peer, "revoked_at": format_timestamp(now)}
            return {"outcome": outcome, "message": msg}

        if kind == "federation_invites.create":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            if not federation_active():
                self.logger.warning(
                    "Refusing federation_invites.create while Protocol 1.2 federation is inactive. "
                    "event=federation_admission_inactive"
                )
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            finv_create = verified.require_body(FederationInvitesCreateBody)
            scope = wire_dump(finv_create.scope)
            scope_err = validate_federation_scope(scope, known_teams=self._known_teams())
            if scope_err is not None:
                return {"outcome": "invalid_scope", "message": scope_err}
            async with self._issue_lock:
                inv, secret = self._federation.create_invite(
                    scope=scope,
                    ttl_seconds=int(finv_create.ttl_seconds),
                    actor_person_id=finv_create.actor_person_id,
                    now=now,
                    pinned_public_key_sha256=wire_optional(finv_create.pinned_public_key_sha256),
                    note=wire_optional(finv_create.note),
                )
            return {"outcome": "ok", "invite": inv, "secret": secret}

        if kind == "federation_invites.list":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            finv_list = verified.require_body(FederationInvitesListBody)
            async with self._issue_lock:
                invites = self._federation.list_invites(
                    states=wire_optional(finv_list.states),
                    limit=None if finv_list.limit is MISSING else int(finv_list.limit),
                    now=now,
                )
            return {"outcome": "ok", "invites": invites}

        if kind == "federation_invites.revoke":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            finv_rev = verified.require_body(FederationInvitesRevokeBody)
            async with self._issue_lock:
                outcome, inv, msg = self._federation.revoke_invite(
                    finv_rev.invite_id,
                    actor_person_id=finv_rev.actor_person_id,
                    now=now,
                    note=wire_optional(finv_rev.note),
                )
            if outcome == "ok" and inv is not None:
                return {"outcome": "ok", "invite": inv}
            return {"outcome": outcome, "message": msg}

        if kind == "team_links.set":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            tl_set = verified.require_body(TeamLinksSetBody)
            async with self._issue_lock:
                outcome, link, msg = self._federation.set_team_link(
                    from_team=tl_set.from_team,
                    to_team=tl_set.to_team,
                    kinds=list(tl_set.kinds),
                    ttl_seconds=int(tl_set.ttl_seconds),
                    actor_person_id=tl_set.actor_person_id,
                    now=now,
                    quotas=None if tl_set.quotas is MISSING else wire_dump(tl_set.quotas),
                    known_teams=self._known_teams(),
                    note=wire_optional(tl_set.note),
                )
            if outcome == "ok" and link is not None:
                await self._publish_signed_team_link(link, now=now)
                return {"outcome": "ok", "link": link}
            return {"outcome": outcome, "message": msg}

        if kind == "team_links.list":
            refused = self._require_any_sender_role(verified, ("gateway", "lead_host"))
            if refused is not None:
                return refused
            tl_list = verified.require_body(TeamLinksListBody)
            async with self._issue_lock:
                links = self._federation.list_team_links(
                    states=wire_optional(tl_list.states),
                    limit=None if tl_list.limit is MISSING else int(tl_list.limit),
                    now=now,
                )
            return {"outcome": "ok", "links": links}

        if kind == "team_links.revoke":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            tl_rev = verified.require_body(TeamLinksRevokeBody)
            async with self._issue_lock:
                outcome, link, msg = self._federation.revoke_team_link(
                    from_team=tl_rev.from_team,
                    to_team=tl_rev.to_team,
                    actor_person_id=tl_rev.actor_person_id,
                    now=now,
                    note=wire_optional(tl_rev.note),
                )
            if outcome == "ok" and link is not None:
                await self._publish_signed_team_link(link, now=now, revoked=True)
                return {"outcome": "ok", "link": link}
            return {"outcome": outcome, "message": msg}

        if kind == "external_peers.list":
            refused = self._require_any_sender_role(verified, ("gateway", "lead_host"))
            if refused is not None:
                return refused
            ep_list = verified.require_body(ExternalPeersListBody)
            async with self._issue_lock:
                peers = self._federation.list_external_peers(
                    states=wire_optional(ep_list.states),
                    limit=None if ep_list.limit is MISSING else int(ep_list.limit),
                )
            return {"outcome": "ok", "peers": peers}

        if kind == "external_peers.propose":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            ep_prop = verified.require_body(ExternalPeersProposeBody)
            if not federation_active():
                self.logger.warning(
                    "Refusing external_peers.propose while Protocol 1.2 federation is inactive. "
                    "event=federation_admission_inactive adapter_id=%s",
                    ep_prop.adapter_id,
                )
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            async with self._issue_lock:
                outcome, peer, msg = self._federation.propose_external_peer(
                    adapter_id=ep_prop.adapter_id,
                    protocol=ep_prop.protocol,
                    display_name=ep_prop.display_name,
                    agent_card_url=ep_prop.agent_card_url,
                    agent_card_sha256=ep_prop.agent_card_sha256,
                    direction=ep_prop.direction,
                    teams=list(ep_prop.teams),
                    now=now,
                    standing_tools=wire_optional(ep_prop.standing_tools),
                    known_teams=self._known_teams(),
                    note=wire_optional(ep_prop.note),
                )
            if outcome == "ok" and peer is not None:
                return {"outcome": "ok", "peer": peer}
            return {"outcome": outcome, "message": msg}

        if kind == "external_peers.decide":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            ep_dec = verified.require_body(ExternalPeersDecideBody)
            if ep_dec.decision == "approve" and not federation_active():
                self.logger.warning(
                    "Refusing external_peers.decide(approve) while Protocol 1.2 federation is inactive. "
                    "event=federation_admission_inactive peer_id=%s",
                    ep_dec.peer_id,
                )
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            async with self._issue_lock:
                outcome, peer, msg = self._federation.decide_external_peer(
                    ep_dec.peer_id,
                    decision=ep_dec.decision,
                    actor_person_id=ep_dec.actor_person_id,
                    now=now,
                    teams=wire_optional(ep_dec.teams),
                    standing_tools=wire_optional(ep_dec.standing_tools),
                    note=wire_optional(ep_dec.note),
                )
            if outcome == "ok" and peer is not None:
                return {"outcome": "ok", "peer": peer}
            return {"outcome": outcome, "message": msg}

        if kind == "external_peers.recommend":
            refused = self._require_sender_role(verified, "lead_host")
            if refused is not None:
                return refused
            if not federation_active():
                return {"outcome": "not_allowed", "message": FEDERATION_INACTIVE_MESSAGE}
            ep_rec = verified.require_body(ExternalPeersRecommendBody)
            async with self._issue_lock:
                outcome, peer, msg = self._federation.recommend_external_peer(
                    ep_rec.peer_id,
                    suggested_decision=ep_rec.suggested_decision,
                    recommended_by_runtime=verified.frame.issuer.runtime,
                    summary=ep_rec.summary,
                    now=now,
                    notes=wire_optional(ep_rec.notes),
                )
            if outcome == "ok" and peer is not None:
                return {"outcome": "ok", "peer": peer}
            return {"outcome": outcome, "message": msg}

        if kind == "external_peers.revoke":
            refused = self._require_sender_role(verified, "gateway")
            if refused is not None:
                return refused
            ep_rev = verified.require_body(ExternalPeersRevokeBody)
            async with self._issue_lock:
                outcome, peer, msg = self._federation.revoke_external_peer(
                    ep_rev.peer_id,
                    actor_person_id=ep_rev.actor_person_id,
                    now=now,
                    note=wire_optional(ep_rev.note),
                )
            if outcome == "ok" and peer is not None:
                return {"outcome": "ok", "peer": peer}
            return {"outcome": outcome, "message": msg}

        raise Unsupported(kind)

    def _protocol_mismatch(self) -> dict[str, Any]:
        """The answer to a host on another pre-release contract: the digest this authority runs, and what to install."""

        return {"outcome": "protocol_mismatch", "accepted": PROTOCOL, "accepted_contract_sha256": self.contract_sha256,
                "install": f"universal-agents {release_version()}",
                "message": "This host runs another pre-release contract than the installation; install the same release."}

    async def answer_other_contract(
        self,
        verified: VerifiedFrame,
        *,
        deferred: Optional[list[Callable[[], Awaitable[None]]]] = None,
    ) -> dict[str, Any]:
        """A join or renewal from a host on another contract: ``protocol_mismatch``, unless it is a full or partial give-up (A5, C05)."""

        runtime = verified.frame.issuer.runtime
        if verified.frame.kind == "host.renew":
            parsed_renew = self._parse_readable_give_up(verified)
            if parsed_renew is not None:
                return await self._renew(
                    verified,
                    parsed_body=parsed_renew,
                    give_up=False,
                    other_contract=True,
                    deferred=deferred,
                )
        self.logger.warning("A host on another contract was turned away. event=host_protocol_mismatch runtime=%s kind=%s "
                            "their_contract_sha256=%s contract_sha256=%s", runtime, verified.frame.kind,
                            verified.their_contract_sha256, self.contract_sha256)
        return self._protocol_mismatch()

    def _parse_readable_give_up(self, verified: VerifiedFrame) -> Optional[HostRenewBody]:
        """Validate an ``other_contract`` renewal body if it is a readable full or partial give-up candidate."""

        certificate = verified.certificate
        assert certificate is not None  # a renewal is signed by the certificate it renews
        raw_body = verified.raw.get("body")
        try:
            parsed = body_model("host.renew")[0].validate_python(raw_body)
        except ValidationError:
            return None
        if not isinstance(parsed, HostRenewBody):
            return None
        if not (
            verified.frame.idempotency_key == expected_idempotency_key(verified.raw, KINDS["host.renew"], False, None)
            and parsed.certificate_id == certificate.certificate_id
            and parsed.membership_epoch == certificate.membership_epoch
            and parsed.application_key_rotation is MISSING
        ):
            return None
        if not wire_optional(parsed.partitions, ()) and _gives_up(certificate, parsed.profile_sha256):
            return parsed
        if (
            certificate.roles & _PARTITION_OWNING_ROLES
            and parsed.profile_sha256 == _granted_profile(certificate).digest()
        ):
            return parsed
        return None

    async def answer_join(
        self,
        verified: VerifiedFrame,
        *,
        deferred: Optional[list[Callable[[], Awaitable[None]]]] = None,
    ) -> dict[str, Any]:
        join_body = verified.require_body(HostJoinBody)
        runtime = join_body.runtime
        key = {"key_id": join_body.application_key.key_id, "public_key": join_body.application_key.public_key}
        join_nats_key = _require_valid_nats_user_key(join_body.nats_public_key, at="/body/nats_public_key")
        now = self.clock()
        immediate_revocations: list[tuple[str, int]] = []
        async with self._issue_lock:
            all_expected = read_expected_hosts(self.layout.trust_expected_hosts_path)
            self._sync_expected_bootstrap_keys(all_expected, now)
            if self._joins.is_retired(runtime):
                return {
                    "outcome": "denied",
                    "reason": "host_retired",
                    "message": f"Host {runtime!r} has been retired by an administrator.",
                }
            expected = all_expected.get(runtime)
            effective_teams = list(join_body.teams)
            effective_roles = list(join_body.roles)
            effective_agent_types = list(join_body.agent_types)
            effective_session_limit = int(join_body.session_limit)
            raw_tools = wire_optional(join_body.tools)
            approved_remote_tools: Optional[tuple[str, ...]] = None
            raw_invite = wire_optional(join_body.invite)
            deployment = str(join_body.deployment or "local")
            if expected is None and (raw_invite is not None or deployment != "local"):
                if not remote_hosts_active():
                    self.logger.warning(
                        "Refusing remote host.join while Protocol 1.1 remote hosts are inactive. "
                        "event=remote_host_admission_inactive runtime=%s deployment=%s has_invite=%s",
                        runtime,
                        join_body.deployment,
                        raw_invite is not None,
                    )
                    return {
                        "outcome": "denied",
                        "reason": "not_approved",
                        "message": REMOTE_HOSTS_INACTIVE_MESSAGE,
                    }
                requested_scope: dict[str, Any] = {
                    "teams": list(join_body.teams),
                    "roles": list(join_body.roles),
                    "agent_types": list(join_body.agent_types),
                    "session_limit": int(join_body.session_limit),
                    "connection_class": str(join_body.connection_class),
                    "deployment": str(join_body.deployment),
                }
                if raw_tools is not None:
                    requested_scope["tools"] = list(raw_tools)
                software_payload = wire_dump(join_body.software) if join_body.software is not MISSING else None
                if raw_invite is not None:
                    inv_check = self._joins.verify_invite_for_join(
                        invite_id=str(raw_invite.invite_id),
                        secret=str(raw_invite.secret),
                        runtime=runtime,
                        public_key=str(key["public_key"]),
                        requested_scope=requested_scope,
                        now=now,
                    )
                    if inv_check.status in {"invite_invalid", "invite_expired", "invite_used"}:
                        return {
                            "outcome": "denied",
                            "reason": inv_check.status,
                            "message": inv_check.message,
                        }
                    assert inv_check.invite is not None
                    inv_id = str(inv_check.invite["invite_id"])
                    if inv_check.status == "ok_pinned":
                        self._joins.mark_invite_used(inv_id, runtime=runtime, public_key=str(key["public_key"]), now=now)
                        self._joins.record_approved_host(
                            runtime=runtime,
                            key_id=str(key["key_id"]),
                            public_key=str(key["public_key"]),
                            scope=requested_scope,
                            now=now,
                            invite_id=inv_id,
                            approved_by=str(inv_check.invite["created_by"]),
                        )
                        expected = self._approved_remote_expected(runtime)
                        if "tools" in requested_scope:
                            approved_remote_tools = tuple(requested_scope["tools"])
                    else:
                        pending = self._joins.open_or_reuse_pending_join(
                            join_id=str(join_body.join_id),
                            runtime=runtime,
                            application_key=key,
                            nats_public_key=join_nats_key,
                            requested_scope=requested_scope,
                            protocol=str(join_body.protocol),
                            contract_sha256=str(join_body.contract_sha256),
                            profile_sha256=str(join_body.profile_sha256),
                            software=software_payload,
                            now=now,
                            invite_id=inv_id,
                        )
                        self._joins.mark_invite_pending_confirm(
                            inv_id,
                            runtime=runtime,
                            public_key=str(key["public_key"]),
                            join_id=str(pending["join_id"]),
                        )
                        return {
                            "outcome": "pending",
                            "join_id": pending["join_id"],
                            "review_code": pending["review_code"],
                            "retry_after_seconds": DEFAULT_RETRY_AFTER_SECONDS,
                            "invite_id": inv_id,
                        }
                else:
                    existing_join = self._joins.find_join_for_presentation(
                        runtime=runtime,
                        key_id=str(key["key_id"]),
                        public_key=str(key["public_key"]),
                        now=now,
                    )
                    if existing_join is not None and existing_join["state"] == "approved":
                        expected = self._approved_remote_expected(runtime)
                        approved_scope = existing_join.get("approved_scope") or existing_join["requested"]
                        effective_teams = list(approved_scope["teams"])
                        effective_roles = list(approved_scope["roles"])
                        effective_agent_types = list(approved_scope["agent_types"])
                        effective_session_limit = int(approved_scope["session_limit"])
                        if "tools" in approved_scope and approved_scope["tools"] is not None:
                            approved_remote_tools = tuple(approved_scope["tools"])
                    elif existing_join is not None and existing_join["state"] == "denied":
                        return {
                            "outcome": "denied",
                            "reason": "not_approved",
                            "message": str(existing_join.get("decision_note") or "This host join request was denied."),
                        }
                    else:
                        bounds_err = validate_scope_bounds(requested_scope, known_teams=self._known_teams())
                        if bounds_err is not None:
                            reason = "team_not_allowed" if "team" in bounds_err.lower() else "role_not_allowed"
                            return {"outcome": "denied", "reason": reason, "message": bounds_err}
                        pending = self._joins.open_or_reuse_pending_join(
                            join_id=str(join_body.join_id),
                            runtime=runtime,
                            application_key=key,
                            nats_public_key=join_nats_key,
                            requested_scope=requested_scope,
                            protocol=str(join_body.protocol),
                            contract_sha256=str(join_body.contract_sha256),
                            profile_sha256=str(join_body.profile_sha256),
                            software=software_payload,
                            now=now,
                        )
                        return {
                            "outcome": "pending",
                            "join_id": pending["join_id"],
                            "review_code": pending["review_code"],
                            "retry_after_seconds": DEFAULT_RETRY_AFTER_SECONDS,
                        }
            elif expected is None:
                if not remote_hosts_active() and self._joins.approved_host(runtime) is not None:
                    self.logger.warning(
                        "Refusing approved remote host claiming local deployment while Protocol 1.1 remote hosts are inactive. "
                        "event=remote_host_admission_inactive runtime=%s",
                        runtime,
                    )
                    return {
                        "outcome": "denied",
                        "reason": "not_approved",
                        "message": REMOTE_HOSTS_INACTIVE_MESSAGE,
                    }
                expected = self._approved_remote_expected(runtime)
            if approved_remote_tools is None and raw_tools is not None:
                approved_remote_tools = tuple(str(t) for t in raw_tools)
            effective_request: dict[str, Any] = {
                "application_key": key,
                "teams": effective_teams,
                "roles": effective_roles,
                "agent_types": effective_agent_types,
                "session_limit": effective_session_limit,
                "connection_class": str(join_body.connection_class),
                "deployment": str(join_body.deployment),
            }
            # verify_frame already refused a join presenting a revoked key (README "Joining").
            bootstrap_key = expected.bootstrap_nats_public_key if expected is not None else None
            if self._ledger.is_nats_key_revoked(join_nats_key) or self._ledger.is_bootstrap_nats_key(join_nats_key):
                raise FrameRefused(
                    "invalid_body",
                    "this NATS user key is revoked or belongs to a bootstrap bundle and cannot be used",
                    at="/body/nats_public_key",
                )
            stored = await self._latest_certificate(runtime, now)
            allowed = self._allowed_agent_types(expected) | _held_agent_types(stored, key, now)
            denial = _denial(
                expected,
                effective_request,
                allowed,
                known_teams=self._known_teams(),
                all_expected=all_expected,
            )
            if denial is not None:
                edge_problem = (
                    edge_conflict_for_host(expected, all_expected, served_teams=effective_teams)
                    if expected is not None and denial == "not_approved"
                    else None
                )
                self.logger.warning("A join was refused. event=host_join_denied runtime=%s reason=%s key_id=%s "
                                    "connection_class=%s deployment=%s detail=%s", runtime, denial, key["key_id"],
                                    join_body.connection_class, join_body.deployment, edge_problem or "")
                return {
                    "outcome": "denied",
                    "reason": denial,
                    "message": (edge_problem[:500] if edge_problem else None)
                    or "This installation takes only the hosts its launcher starts, as the launcher lists them.",
                }

            stored_unexpired = stored is not None and parse_timestamp(str(stored["body"]["expires_at"])) > now
            stored_nats_key: Optional[str] = None
            has_host_lost = False
            if stored_unexpired and stored is not None:
                stored_body = stored["body"]
                stored_nats_key = str(stored_body["nats_public_key"])
                stored_epoch = int(stored_body["membership_epoch"])
                stored_cert_id = str(stored_body["certificate_id"])
                stored_parts = self._ledger.certificate_partitions(stored_cert_id)
                if set(effective_roles) & _PARTITION_OWNING_ROLES:
                    _, released_by_team = await self._read_host_partition_ownership(runtime, effective_teams, now)
                    has_host_lost = any(
                        reason == "host_lost" and rel_epoch >= stored_epoch
                        for team_rel in released_by_team.values()
                        for rel_epoch, reason in team_rel.values()
                    )
                narrowed_grants = (
                    bool(set(stored_body["teams"]) - set(effective_teams))
                    or bool(set(stored_body["roles"]) - set(effective_roles))
                    or bool(set(stored_body["agent_types"]) - set(effective_agent_types))
                )
                dropped_partitions = bool(stored_parts)
                if (narrowed_grants or dropped_partitions or has_host_lost) and join_nats_key == stored_nats_key:
                    raise FrameRefused(
                        "invalid_body",
                        "joining with narrower grants, dropped partitions, or after host_lost requires a new NATS user key",
                        at="/body/nats_public_key",
                    )

            reusable = (
                not has_host_lost
                and self._reusable(stored, key["key_id"], key["public_key"], join_nats_key, now)
                and stored is not None
                and _grants_exactly(stored["body"], effective_request)
            )
            cert_expires_at = (
                parse_timestamp(str(stored["body"]["expires_at"]))
                if reusable and stored is not None
                else now + CERTIFICATE_LIFETIME
            )
            connection, size_bytes, limit = self._prepare_connection_credential(
                runtime=runtime,
                teams=tuple(effective_teams),
                roles=tuple(effective_roles),
                agent_types=tuple(effective_agent_types),
                nats_public_key=join_nats_key,
                partitions=(),
                expected=expected,
                now=now,
                cert_expires_at=cert_expires_at,
            )
            if size_bytes > limit:
                self.logger.warning(
                    "A join was refused because its NATS credential exceeds max_credential_bytes. "
                    "event=host_join_credential_too_large runtime=%s size_bytes=%s max_bytes=%s",
                    runtime,
                    size_bytes,
                    limit,
                )
                return {
                    "outcome": "denied",
                    "reason": "credential_too_large",
                    "message": (
                        f"This host's NATS credential ({size_bytes} bytes) exceeds the {limit}-byte limit "
                        "(max_credential_bytes); assign fewer pools, teams, or routes."
                    ),
                }

            await self._ensure_gateway_edges(expected, tuple(effective_teams))
            join_pool_types = set(effective_agent_types)
            if expected is not None and expected.agent_types_from_catalog:
                join_pool_types.update(self._allowed_agent_types(expected))
            await self._ensure_pool_consumers(
                tuple(effective_roles),
                tuple(effective_teams),
                join_pool_types,
            )

            bootstrap_revoke_until: Optional[int] = None
            reply_subject = current_reply_subject()
            # Only revoke the expected bootstrap key when the join actually arrived on that
            # host's joining_host inbox (_INBOX.<runtime>.join.>), not when a host rejoined
            # over its existing main K1 connection (CON-02). Direct unit calls (reply_subject=None)
            # keep revoking it.
            used_bootstrap_channel = (
                reply_subject is None
                or reply_subject.startswith(f"_INBOX.{runtime}.join.")
            )
            if bootstrap_key and used_bootstrap_channel:
                if expected is not None and expected.bootstrap_nats_expires_at is not None:
                    bootstrap_revoke_until = int(expected.bootstrap_nats_expires_at.timestamp())
                else:
                    # Bound bootstrap revocation to the configured credential lifetime window (F15).
                    bootstrap_revoke_until = min(
                        int((now + CERTIFICATE_LIFETIME).timestamp()),
                        int(now.timestamp()) + self.credential_lifetime_seconds + CLOCK_SKEW_SECONDS,
                    )

            if connection is not None and "expires_at" in connection:
                self._ledger.record_nats_key_jwt_expiry(
                    join_nats_key,
                    int(parse_timestamp(str(connection["expires_at"])).timestamp()),
                )

            if reusable and stored is not None:
                if connection is not None:
                    self._ledger.save(now)
                reply: dict[str, Any] = {"outcome": "ok", "certificate": stored}
                if connection is not None:
                    reply["connection"] = connection
                if bootstrap_key and bootstrap_revoke_until is not None:
                    self._defer_nats_key_revocation(
                        bootstrap_key,
                        revoke_until=bootstrap_revoke_until,
                        now=now,
                        deferred=deferred,
                        immediate=immediate_revocations,
                    )
            else:
                request = CertificateRequest(runtime=runtime, teams=tuple(effective_teams), roles=tuple(effective_roles),
                                             agent_types=tuple(effective_agent_types), session_limit=effective_session_limit,
                                             connection_class=str(join_body.connection_class), key_id=key["key_id"],
                                             public_key=key["public_key"], nats_public_key=join_nats_key,
                                             deployment=str(join_body.deployment),
                                             tools=approved_remote_tools)
                if request.profile_sha256() != join_body.profile_sha256:
                    self.logger.info("A join's profile digest differs from the profile granted; the certificate states the "
                                     "granted one. event=host_join_profile_differs runtime=%s", runtime)
                replaces = stored["body"]["certificate_id"] if stored_unexpired and stored is not None else None
                record = await self._issue(request, replaces=replaces, after_epoch=self._newest_epoch(runtime, stored),
                                           revocation_epoch=int(self._revocations["body"]["revocation_epoch"]), now=now)
                reply = {"outcome": "ok", "certificate": record}
                if connection is not None:
                    reply["connection"] = connection
                if bootstrap_key and bootstrap_revoke_until is not None:
                    self._defer_nats_key_revocation(
                        bootstrap_key,
                        revoke_until=bootstrap_revoke_until,
                        now=now,
                        deferred=deferred,
                        immediate=immediate_revocations,
                    )
                # Revoke the previous certificate's NATS key whenever a new join replaces it (F1/SEC-06).
                if stored_unexpired and stored is not None and stored_nats_key and stored_nats_key != join_nats_key:
                    old_exp = self._max_nats_key_revoke_until(
                        runtime,
                        stored_nats_key,
                        fallback_expires_at=parse_timestamp(str(stored["body"]["expires_at"])),
                        now=now,
                    )
                    self._defer_nats_key_revocation(
                        stored_nats_key,
                        revoke_until=old_exp,
                        now=now,
                        deferred=deferred,
                        immediate=immediate_revocations,
                    )

        for nats_key, revoke_until in immediate_revocations:
            await self._revoke_nats_key(nats_key, revoke_until=revoke_until, now=now)
        return reply

    def _allowed_agent_types(self, expected: Optional[ExpectedHost]) -> frozenset[str]:
        """The agent types a listed host may ask for: its own, and the catalog's when it is listed that way."""

        if expected is None:
            return frozenset()
        if not expected.agent_types_from_catalog:
            return expected.agent_types
        try:
            return expected.agent_types | self.catalog_agent_types()
        except Exception:
            self.logger.exception("The agent catalog could not be read; only the listed agent types are allowed. "
                                  "event=authority_catalog_unreadable runtime=%s", expected.runtime)
            return expected.agent_types

    async def answer_renew(
        self,
        verified: VerifiedFrame,
        *,
        deferred: Optional[list[Callable[[], Awaitable[None]]]] = None,
    ) -> dict[str, Any]:
        certificate = verified.certificate
        assert certificate is not None  # a renewal is signed by the certificate it renews
        renew_body = verified.require_body(HostRenewBody)
        return await self._renew(
            verified,
            parsed_body=renew_body,
            give_up=_gives_up(certificate, renew_body.profile_sha256),
            deferred=deferred,
        )

    async def _answer_stored_renewal(
        self,
        stored: Any,
        retry_key: str,
        certificate: HostCertificate,
        expected: Optional[ExpectedHost],
        now: datetime,
        deferred: Optional[list[Callable[[], Awaitable[None]]]],
        immediate: list[tuple[str, int]],
    ) -> dict[str, Any]:
        """Answer a retried renewal from ``StoredRenewal``, enforcing revocation and ownership checks (C03, F3)."""

        cert_body = stored.certificate["body"]
        stored_nats_key = str(cert_body["nats_public_key"])
        cert_expires = parse_timestamp(str(cert_body["expires_at"]))
        held_cert = (
            self._trust.store.host_certificate(
                self.installation, str(cert_body["runtime"]), int(cert_body["membership_epoch"])
            )
            if self._trust is not None
            else None
        )
        # Always check certificate and NATS key revocation unconditionally before returning any stored reply (F3).
        if (
            self._ledger.is_nats_key_revoked(stored_nats_key)
            or self._listed(cert_body)
            or (held_cert is not None and self._trust is not None and self._trust.store.revoked(held_cert))
        ):
            return {
                "outcome": "revoked",
                "revocation_epoch": int(self._revocations["body"]["revocation_epoch"]),
                "message": "The renewed certificate or its NATS user key has since been revoked.",
            }
        if cert_expires <= now:
            return {
                "outcome": "not_allowed",
                "message": "The stored renewal certificate has expired; join again.",
            }

        await self._store_certificate(stored.certificate)
        if held_cert is None and self._trust is not None:
            held_cert = self._trust.store.host_certificate(
                self.installation, str(cert_body["runtime"]), int(cert_body["membership_epoch"])
            )
        reply: dict[str, Any] = {"outcome": "ok", "certificate": dict(stored.certificate)}

        if self._nats_account_signing_key is not None and self._nats_account_public_key is not None:
            min_remaining = timedelta(seconds=min(60, max(1, self.credential_lifetime_seconds // 3)))
            stored_conn = stored.connection
            needs_refresh = True
            if stored_conn is not None:
                try:
                    conn_exp = parse_timestamp(str(stored_conn["expires_at"]))
                    needs_refresh = (conn_exp - now) <= min_remaining
                except (KeyError, ValueError):
                    needs_refresh = True
            if not needs_refresh and stored_conn is not None:
                reply["connection"] = dict(stored_conn)
            else:
                # Re-verify expected-hosts authorization and UA1_PLACEMENT ownership before minting a fresh JWT (F3).
                known_teams = self._known_teams()
                stored_roles = frozenset(cert_body["roles"])
                stored_teams = frozenset(cert_body["teams"])
                stored_agents = frozenset(cert_body["agent_types"])
                stored_give_up = (
                    not stored_agents
                    and int(cert_body["session_limit"]) == 0
                    and (bool(certificate.agent_types) or certificate.session_limit > 0)
                )
                if stored_give_up:
                    if _serves_too_many_teams(stored_roles, stored_teams):
                        refusal: Optional[str] = _MULTI_TEAM_RENEWAL
                    elif known_teams is not None and not stored_teams <= known_teams:
                        refusal = "This certificate names a team without message streams on this installation (team_not_allowed)."
                    else:
                        refusal = None
                elif held_cert is not None:
                    refusal = _renewal_refusal(
                        expected,
                        held_cert,
                        cert_body["application_key"],
                        self._allowed_agent_types(expected) | (
                            held_cert.agent_types if expected is not None and expected.agent_types_from_catalog
                            else frozenset()
                        ),
                        known_teams=known_teams,
                    )
                else:
                    refusal = "The stored renewal certificate could not be verified; join again."
                if refusal is not None:
                    return {"outcome": "not_allowed", "message": refusal}

                if stored.partitions:
                    if not (stored_roles & _PARTITION_OWNING_ROLES) or len(stored_teams) != 1:
                        return {
                            "outcome": "not_allowed",
                            "message": "Stored renewal partitions are no longer valid for this host; send a new renewal.",
                        }
                    owned_by_team, released_by_team = await self._read_host_partition_ownership(
                        str(cert_body["runtime"]), stored_teams, now
                    )
                    team = next(iter(stored_teams))
                    team_owned = owned_by_team.get(team, {})
                    team_released = released_by_team.get(team, {})
                    if any(p not in team_owned or p in team_released for p in stored.partitions):
                        return {
                            "outcome": "not_allowed",
                            "message": "One or more partitions in this stored renewal are no longer owned by this host; send a new renewal.",
                        }

                fresh_conn, size_bytes, limit = self._prepare_connection_credential(
                    runtime=str(cert_body["runtime"]),
                    teams=tuple(cert_body["teams"]),
                    roles=tuple(cert_body["roles"]),
                    agent_types=tuple(cert_body["agent_types"]),
                    nats_public_key=stored_nats_key,
                    partitions=stored.partitions,
                    expected=expected,
                    now=now,
                    cert_expires_at=cert_expires,
                )
                if size_bytes > limit:
                    return {
                        "outcome": "not_allowed",
                        "message": (
                            f"This host's NATS credential ({size_bytes} bytes) exceeds the {limit}-byte limit "
                            "(max_credential_bytes)."
                        ),
                    }
                if fresh_conn is not None:
                    if "expires_at" in fresh_conn:
                        self._ledger.record_nats_key_jwt_expiry(
                            stored_nats_key,
                            int(parse_timestamp(str(fresh_conn["expires_at"])).timestamp()),
                        )
                    self._ledger.store_renewal(
                        retry_key,
                        stored.certificate,
                        stored.body_sha256,
                        stored.stored_at,
                        partitions=stored.partitions,
                        connection=fresh_conn,
                    )
                    self._ledger.save(now)
                    reply["connection"] = fresh_conn

        # Persist and defer old NATS key revocation on rotation retries just like _renew (F3/DI-1, F5/CR-2).
        if stored_nats_key != certificate.nats_public_key:
            old_key = certificate.nats_public_key
            old_exp = self._max_nats_key_revoke_until(
                certificate.runtime,
                old_key,
                fallback_expires_at=certificate.expires_at,
                now=now,
            )
            self._defer_nats_key_revocation(
                old_key,
                revoke_until=old_exp,
                now=now,
                deferred=deferred,
                immediate=immediate,
            )
        return reply

    async def _renew(
        self,
        verified: VerifiedFrame,
        *,
        give_up: bool,
        parsed_body: Optional[HostRenewBody] = None,
        other_contract: bool = False,
        deferred: Optional[list[Callable[[], Awaitable[None]]]] = None,
    ) -> dict[str, Any]:
        """The renewed certificate: the grants of the one that signed the renewal, or none of its agents when it gives
        them up; the stored answer when the renewal was already carried out."""

        renew_body = parsed_body if parsed_body is not None else verified.require_body(HostRenewBody)
        certificate = verified.certificate
        assert certificate is not None and self.live is not None  # a renewal is signed by the certificate it renews
        if renew_body.new_nats_public_key is not MISSING:
            _require_valid_nats_user_key(renew_body.new_nats_public_key, at="/body/new_nats_public_key")
        now = self.clock()
        immediate_revocations: list[tuple[str, int]] = []

        async with self._issue_lock:
            all_expected = read_expected_hosts(self.layout.trust_expected_hosts_path)
            self._sync_expected_bootstrap_keys(all_expected, now)
            expected = all_expected.get(certificate.runtime)
            if (
                expected is None
                and not remote_hosts_active()
                and self._joins.approved_host(certificate.runtime) is not None
            ):
                self.logger.warning(
                    "Refusing renewal for previously approved remote host while Protocol 1.1 remote hosts are inactive. "
                    "event=remote_host_admission_inactive runtime=%s",
                    certificate.runtime,
                )
                return {"outcome": "not_allowed", "message": REMOTE_HOSTS_INACTIVE_MESSAGE}
            if expected is None:
                expected = self._approved_remote_expected(certificate.runtime)

            retry_key, body_sha256 = verified.frame.idempotency_key, _body_sha256(wire_dump(renew_body))
            stored = self._ledger.renewal(retry_key, now)
            if stored is not None:
                if stored.body_sha256 != body_sha256:
                    # README "Stored outcomes": a sender defect; the stored answer stands.
                    self.logger.warning("A renewal repeated its retry key with another body; the stored answer is given. "
                                        "event=host_renewal_retry_other_body runtime=%s stored_body_sha256=%s "
                                        "body_sha256=%s", certificate.runtime, stored.body_sha256, body_sha256)
                reply = await self._answer_stored_renewal(
                    stored, retry_key, certificate, expected, now, deferred, immediate_revocations
                )
            elif self._trust is not None and self._trust.store.revoked(certificate):
                reply = {
                    "outcome": "revoked",
                    "revocation_epoch": int(self._revocations["body"]["revocation_epoch"]),
                    "message": "This certificate has been revoked.",
                }
            else:
                reply = await self._renew_new_locked(
                    renew_body,
                    certificate,
                    expected,
                    all_expected=all_expected,
                    retry_key=retry_key,
                    body_sha256=body_sha256,
                    give_up=give_up,
                    other_contract=other_contract,
                    their_contract_sha256=getattr(verified, "their_contract_sha256", None),
                    now=now,
                    deferred=deferred,
                    immediate=immediate_revocations,
                )

        for nats_key, revoke_until in immediate_revocations:
            await self._revoke_nats_key(nats_key, revoke_until=revoke_until, now=now)
        return reply

    async def _renew_new_locked(
        self,
        renew_body: HostRenewBody,
        certificate: HostCertificate,
        expected: Optional[ExpectedHost],
        *,
        all_expected: Optional[Mapping[str, ExpectedHost]] = None,
        retry_key: str,
        body_sha256: str,
        give_up: bool,
        other_contract: bool = False,
        their_contract_sha256: Optional[str] = None,
        now: datetime,
        deferred: Optional[list[Callable[[], Awaitable[None]]]],
        immediate: list[tuple[str, int]],
    ) -> dict[str, Any]:
        """Issue a new renewal certificate while holding ``self._issue_lock`` (F1, F4, F5, F7, F15, A5/C05)."""

        raw_partitions = wire_optional(renew_body.partitions)
        full_give_up = give_up or (
            other_contract and not raw_partitions and _gives_up(certificate, renew_body.profile_sha256)
        )
        partial_give_up = other_contract and not full_give_up

        rotation = wire_optional(renew_body.application_key_rotation)
        supplied_new_nats = wire_optional(renew_body.new_nats_public_key)
        rot_key = (
            {"key_id": rotation.key.key_id, "public_key": rotation.key.public_key}
            if rotation is not None
            else None
        )
        if rot_key is not None:
            expected_nats_key = str(supplied_new_nats) if supplied_new_nats is not None else certificate.nats_public_key
            issued = await self._rotation_already_issued(
                certificate,
                rot_key,
                now,
                expected_nats_key=expected_nats_key,
            )
            if issued is not None:
                return {"outcome": "ok", "certificate": issued}

        key = rot_key if rot_key is not None else {"key_id": certificate.key_id, "public_key": _public_text(certificate)}
        known_teams = self._known_teams()
        if full_give_up:
            # A full give-up retains zero grants, so only the one-team rule and known-teams check apply (FA-6).
            if _serves_too_many_teams(certificate.roles, certificate.teams):
                refusal: Optional[str] = _MULTI_TEAM_RENEWAL
            elif known_teams is not None and not certificate.teams <= known_teams:
                refusal = "This certificate names a team without message streams on this installation (team_not_allowed)."
            else:
                refusal = None
        else:
            # Ordinary renewals AND partial give-ups retain agent types, session limits, roles,
            # and remaining partitions for a full 30-day certificate lifetime + new NATS credential,
            # so the launcher's expected-hosts list must still cover them (C49).
            refusal = _renewal_refusal(
                expected,
                certificate,
                key,
                self._allowed_agent_types(expected) | (
                    certificate.agent_types if expected is not None and expected.agent_types_from_catalog
                    else frozenset()
                ),
                known_teams=known_teams,
                all_expected=all_expected,
            )
        if refusal is not None:
            self.logger.warning("A renewal was refused: the launcher's list or the one-team rule does not cover it. "
                                "event=host_renewal_not_allowed runtime=%s membership_epoch=%s teams=%s reason=%s",
                                certificate.runtime, certificate.membership_epoch, sorted(certificate.teams), refusal)
            return {"outcome": "not_allowed", "message": refusal}

        # Only partition-owning roles can hold or release partition ownership records (C15).
        if certificate.roles & _PARTITION_OWNING_ROLES:
            owned_by_team, released_by_team = await self._read_host_partition_ownership(
                certificate.runtime, certificate.teams, now
            )
        else:
            owned_by_team, released_by_team = {}, {}

        # F1 / C05: Compare previously granted partitions against requested/released partitions BEFORE
        # accepting a partial give-up from another contract, so routine renewals or partition additions
        # from another contract are rejected with protocol_mismatch.
        prev_recorded = self._ledger.certificate_partitions(certificate.certificate_id)
        released_matching = {
            p
            for team_rel in released_by_team.values()
            for p, (rel_host_epoch, _rel_reason) in team_rel.items()
            if certificate.membership_epoch <= rel_host_epoch
            or prev_recorded is None
            or p in prev_recorded
        }
        dropped_partitions: frozenset[int] = frozenset()
        if partial_give_up:
            if raw_partitions is not None and not isinstance(raw_partitions, list):
                return self._protocol_mismatch()
            req_set = frozenset(raw_partitions or ())
            if prev_recorded is not None:
                prev_set = frozenset(prev_recorded)
                added_partitions = req_set - prev_set
                dropped_partitions = prev_set - req_set
                valid_partial = (not added_partitions) and (
                    bool(dropped_partitions) or bool(released_matching)
                )
            else:
                dropped_partitions = frozenset(released_matching)
                valid_partial = bool(released_matching)
            if not valid_partial:
                self.logger.warning(
                    "A host on another contract sent a renewal that did not drop any partition or pool; turning away. "
                    "event=host_protocol_mismatch runtime=%s kind=host.renew their_contract_sha256=%s "
                    "contract_sha256=%s requested_partitions=%s",
                    certificate.runtime,
                    their_contract_sha256,
                    self.contract_sha256,
                    sorted(req_set),
                )
                return self._protocol_mismatch()
        granted_partitions = self._validate_requested_partitions(
            certificate,
            raw_partitions,
            give_up=full_give_up,
            owned_by_team=owned_by_team,
            released_by_team=released_by_team,
        )

        if supplied_new_nats is not None:
            new_key_str = _require_valid_nats_user_key(str(supplied_new_nats), at="/body/new_nats_public_key")
            if self._ledger.is_nats_key_revoked(new_key_str) or self._ledger.is_bootstrap_nats_key(new_key_str):
                raise FrameRefused(
                    "invalid_body",
                    "this NATS user key is revoked or belongs to a bootstrap bundle and cannot be used",
                    at="/body/new_nats_public_key",
                )

        if prev_recorded is None:
            dropping_partition = bool(released_matching)
        else:
            dropping_partition = bool(frozenset(prev_recorded) - frozenset(granted_partitions)) or bool(released_matching)
        dropping_pool = full_give_up and bool(certificate.agent_types)
        current_key_unusable = (
            self._ledger.is_nats_key_revoked(certificate.nats_public_key)
            or self._ledger.is_bootstrap_nats_key(certificate.nats_public_key)
        )
        if dropping_partition or dropping_pool or current_key_unusable:
            if not supplied_new_nats or str(supplied_new_nats) == certificate.nats_public_key:
                raise FrameRefused(
                    "invalid_body",
                    "a renewal giving up a partition or pool, or renewing after NATS key revocation, requires a new NATS user key",
                    at="/body/new_nats_public_key",
                )
        target_nats_key = str(supplied_new_nats) if supplied_new_nats else certificate.nats_public_key
        _require_valid_nats_user_key(
            target_nats_key,
            at="/body/new_nats_public_key" if supplied_new_nats else "/body/certificate_id",
        )

        if full_give_up:
            self.logger.warning(
                "A host on another contract gave up its agents; its renewal is answered. "
                "event=host_renewal_gave_up_agents runtime=%s their_contract_sha256=%s contract_sha256=%s",
                certificate.runtime,
                their_contract_sha256,
                self.contract_sha256,
            )
        elif partial_give_up:
            self.logger.warning(
                "A host on another contract gave up released partition(s); its partial give-up renewal is answered (C05). "
                "event=host_renewal_partial_give_up runtime=%s their_contract_sha256=%s contract_sha256=%s "
                "remaining_partitions=%s dropped_partitions=%s",
                certificate.runtime,
                their_contract_sha256,
                self.contract_sha256,
                list(granted_partitions),
                sorted(dropped_partitions),
            )

        agent_types = () if full_give_up else tuple(sorted(certificate.agent_types))
        connection, size_bytes, limit = self._prepare_connection_credential(
            runtime=certificate.runtime,
            teams=tuple(sorted(certificate.teams)),
            roles=tuple(sorted(certificate.roles)),
            agent_types=agent_types,
            nats_public_key=target_nats_key,
            partitions=granted_partitions,
            expected=expected,
            now=now,
            cert_expires_at=now + CERTIFICATE_LIFETIME,
        )
        if size_bytes > limit:
            self.logger.warning(
                "A renewal was refused because its NATS credential exceeds max_credential_bytes. "
                "event=host_renewal_credential_too_large runtime=%s size_bytes=%s max_bytes=%s partitions=%s",
                certificate.runtime,
                size_bytes,
                limit,
                list(granted_partitions),
            )
            return {
                "outcome": "not_allowed",
                "message": (
                    f"This host's NATS credential ({size_bytes} bytes) exceeds the {limit}-byte limit "
                    "(max_credential_bytes); renew with fewer partitions, pools, teams, or routes."
                ),
            }

        if not full_give_up and not partial_give_up:
            await self._ensure_gateway_edges(expected, tuple(sorted(certificate.teams)))
            renew_pool_types = set(agent_types)
            if expected is not None and expected.agent_types_from_catalog:
                renew_pool_types.update(self._allowed_agent_types(expected))
            await self._ensure_pool_consumers(
                certificate.roles,
                tuple(sorted(certificate.teams)),
                renew_pool_types,
            )

        cert_tools = getattr(certificate, "tools", None)
        kept_tools = tuple(sorted(cert_tools)) if cert_tools is not None else None
        request = CertificateRequest(runtime=certificate.runtime, teams=tuple(sorted(certificate.teams)),
                                     roles=tuple(sorted(certificate.roles)), agent_types=agent_types,
                                     session_limit=0 if full_give_up else certificate.session_limit,
                                     connection_class=certificate.connection_class,
                                     key_id=key["key_id"], public_key=key["public_key"],
                                     nats_public_key=target_nats_key,
                                     deployment=expected.deployment if expected is not None else "local",
                                     tools=kept_tools)
        if request.profile_sha256() != renew_body.profile_sha256:
            self.logger.info("A renewal asked for another profile than the one it keeps; the certificate states the "
                             "granted one. event=host_renewal_profile_differs runtime=%s", certificate.runtime)
        latest = await self._latest_certificate(certificate.runtime, now)

        # F4 pre-commit re-verification: catch concurrent partition releases that landed during async reads.
        if self._ledger.is_nats_key_revoked(target_nats_key) or (
            self._trust is not None and self._trust.store.revoked(certificate)
        ):
            return {
                "outcome": "revoked",
                "revocation_epoch": int(self._revocations["body"]["revocation_epoch"]),
                "message": "This certificate or its NATS user key was revoked during renewal.",
            }
        if granted_partitions:
            re_owned, re_released = await self._read_host_partition_ownership(
                certificate.runtime, certificate.teams, now
            )
            team = next(iter(certificate.teams))
            team_owned = re_owned.get(team, {})
            team_released = re_released.get(team, {})
            if any(p not in team_owned or p in team_released for p in granted_partitions):
                raise FrameRefused(
                    "invalid_body",
                    "partition ownership changed during renewal; retry with currently owned partitions",
                    at="/body/partitions",
                )
            owned_by_team = re_owned

        granted_partition_sequences: dict[int, int] = {}
        if granted_partitions:
            team = next(iter(certificate.teams))
            team_owned = owned_by_team.get(team, {})
            granted_partition_sequences = {p: team_owned[p] for p in granted_partitions}
        if connection is not None and "expires_at" in connection:
            self._ledger.record_nats_key_jwt_expiry(
                target_nats_key,
                int(parse_timestamp(str(connection["expires_at"])).timestamp()),
            )
        record = await self._issue(
            request,
            replaces=certificate.certificate_id,
            after_epoch=max(certificate.membership_epoch, self._newest_epoch(certificate.runtime, latest)),
            revocation_epoch=int(self._revocations["body"]["revocation_epoch"]),
            now=now,
            renewal=(retry_key, body_sha256),
            partitions=granted_partitions,
            partition_sequences=granted_partition_sequences,
            connection=connection,
        )

        # F4 + C32 post-write Dekker check (SEC-03): if PartitionService changed ownership concurrently
        # with UA1_CERTS.put(record), drop the aborted StoredRenewal so retries cannot receive the
        # unreturned JWT, revoke any freshly minted replacement key K2 immediately, and preserve the
        # host's live key K1 across connected handover releases (only defer-revoking K1 post-flush
        # when a partition was released as host_lost or moved/deleted outside a connected handover).
        if granted_partitions:
            post_owned, post_released = await self._read_host_partition_ownership(
                certificate.runtime, certificate.teams, now
            )
            team = next(iter(certificate.teams))
            post_team_owned = post_owned.get(team, {})
            post_team_released = post_released.get(team, {})
            changed_partitions = [
                p for p in granted_partitions
                if p not in post_team_owned or p in post_team_released
            ]
            if changed_partitions:
                self._ledger.forget_renewal(retry_key)
                self._ledger.record_aborted_certificate(
                    str(record["body"]["certificate_id"]),
                    int(parse_timestamp(str(record["body"]["expires_at"])).timestamp()),
                )
                non_connected_change = any(
                    p not in post_team_released or post_team_released[p][1] == "host_lost"
                    for p in changed_partitions
                )
                if target_nats_key != certificate.nats_public_key:
                    target_exp = self._max_nats_key_revoke_until(
                        certificate.runtime,
                        target_nats_key,
                        fallback_expires_at=now + CERTIFICATE_LIFETIME,
                        now=now,
                    )
                    self._ledger.record_revoked_nats_key(target_nats_key, target_exp)
                    immediate.append((target_nats_key, target_exp))
                if non_connected_change:
                    old_key = certificate.nats_public_key
                    old_exp = self._max_nats_key_revoke_until(
                        certificate.runtime,
                        old_key,
                        fallback_expires_at=certificate.expires_at,
                        now=now,
                    )
                    self._defer_nats_key_revocation(
                        old_key,
                        revoke_until=old_exp,
                        now=now,
                        deferred=deferred,
                        immediate=immediate,
                    )
                self._ledger.save(now)
                return {
                    "outcome": "not_allowed",
                    "message": "Partition ownership changed concurrently during renewal; retry with current partitions.",
                }

        reply: dict[str, Any] = {"outcome": "ok", "certificate": record}
        if connection is not None:
            reply["connection"] = connection

        if target_nats_key != certificate.nats_public_key:
            old_key = certificate.nats_public_key
            old_exp = self._max_nats_key_revoke_until(
                certificate.runtime,
                old_key,
                fallback_expires_at=certificate.expires_at,
                now=now,
            )
            self._defer_nats_key_revocation(
                old_key,
                revoke_until=old_exp,
                now=now,
                deferred=deferred,
                immediate=immediate,
            )
        return reply

    async def _rotation_already_issued(
        self,
        certificate: HostCertificate,
        key: Mapping[str, Any],
        now: datetime,
        *,
        expected_nats_key: Optional[str] = None,
    ) -> Optional[dict[str, Any]]:
        """The certificate that already replaced ``certificate`` with the rotated ``key``, as stored; ``None`` otherwise.

        README "Application key rotation": a retry after a lost reply names that key, and the
        authority answers it with that certificate. Skips revoked keys, Dekker-aborted certificates,
        and certificates whose NATS user key differs from ``expected_nats_key`` (C32, C35).
        """

        assert self._trust is not None
        for other in self._trust.store.certificates_with_key(certificate.installation, str(key.get("key_id"))):
            if (other.runtime, other.replaces) != (certificate.runtime, certificate.certificate_id) \
                    or _public_text(other) != key.get("public_key") \
                    or self._ledger.is_nats_key_revoked(other.nats_public_key) \
                    or self._ledger.is_aborted_certificate(other.certificate_id) \
                    or (expected_nats_key is not None and other.nats_public_key != expected_nats_key):
                continue
            stored = await self._stored(CERTIFICATE, certificate_key(self.installation, other.runtime,
                                                                     other.membership_epoch), now)
            if stored is not None:
                self.logger.info("A rotation retry gets the certificate already issued. event=host_rotation_retried "
                                 "runtime=%s membership_epoch=%s", other.runtime, other.membership_epoch)
                return stored
        return None


def _require_valid_nats_user_key(nats_public_key: str, *, at: str) -> str:
    """Validate that ``nats_public_key`` is a CRC-valid NATS user NKey (prefix ``U``) (F7/SEC-02)."""

    try:
        public_key_bytes(nats_public_key)
    except ValueError as error:
        raise FrameRefused("invalid_body", f"invalid NATS user public key: {error}", at=at) from error
    return nats_public_key


def _encoded(record: Mapping[str, Any]) -> bytes:
    return json.dumps(record).encode()


def _body_sha256(body: Mapping[str, Any]) -> str:
    return b64url(hashlib.sha256(rfc8785.dumps(dict(body))).digest())


def _granted_profile(certificate: HostCertificate) -> HostProfile:
    return HostProfile(
        certificate.runtime,
        tuple(certificate.teams),
        tuple(certificate.roles),
        tuple(certificate.agent_types),
        certificate.session_limit,
        certificate.connection_class,
    )


def _gives_up(certificate: HostCertificate, profile_sha256: str) -> bool:
    """Whether a renewal asks for the certificate's profile without any agent (``HostProfile.giving_up``)."""

    return profile_sha256 == _granted_profile(certificate).giving_up().digest()


def _public_text(certificate: HostCertificate) -> str:
    return b64url(certificate.public_key.public_bytes(Encoding.Raw, PublicFormat.Raw))


def _held_agent_types(stored: Optional[Mapping[str, Any]], key: Mapping[str, Any], now: datetime) -> frozenset[str]:
    """The agent types the host's current certificate grants, when the join presents that certificate's key.

    A join from the host that holds them keeps them, as a renewal does (module docstring): a
    type removed from the catalog leaves its running agents running, and the host asks for its
    certificate's types again with every new one, so a removed type would otherwise make every
    later join of that host refused.
    """

    if stored is None:
        return frozenset()
    body = stored["body"]
    if (body["application_key"]["key_id"], body["application_key"]["public_key"]) != (key["key_id"], key["public_key"]):
        return frozenset()
    if parse_timestamp(body["expires_at"]) <= now:
        return frozenset()
    return frozenset(body["agent_types"])


_MULTI_TEAM_RENEWAL = ("This certificate names more than one team for a role that serves one team; the host must "
                       "join again, once for each team.")


def _serves_too_many_teams(roles: Iterable[str], teams: Iterable[str]) -> bool:
    """Whether a certificate with these roles and teams breaks the one-team rule (transport.yaml single_team_roles).

    Every role but the gateway and the authority serves one team per runtime (owner decision of
    2026-11-17). The authority grants such a role only with one team at join, and refuses to renew
    a certificate that names more, such as one issued before the rule or from a hand-edited
    expected-hosts entry; hosts refuse a reply that carries one.
    """

    return bool(set(roles) & set(SINGLE_TEAM_ROLES)) and len(set(teams)) > 1


def _denial(
    expected: Any,
    body: Mapping[str, Any],
    agent_types: frozenset[str],
    *,
    known_teams: Optional[frozenset[str]] = None,
    all_expected: Optional[Mapping[str, ExpectedHost]] = None,
) -> Optional[str]:
    """Why a join is refused, as the reply's reason, or ``None`` when the launcher listed exactly this host.

    ``agent_types`` are the types the host may ask for: those it is listed for or the catalog has
    (``_allowed_agent_types``), and those its current certificate grants (``_held_agent_types``).
    ``known_teams`` are the teams whose message streams exist on this authority (FA-6).
    """

    if expected is None:
        return "not_approved"
    key = body["application_key"]
    if (expected.key_id, expected.public_key) != (key["key_id"], key["public_key"]):
        return "key_mismatch"
    asked_teams = set(body["teams"])
    if not asked_teams <= expected.teams:
        return "team_not_allowed"
    if known_teams is not None and not asked_teams <= known_teams:
        return "team_not_allowed"
    if _serves_too_many_teams(body["roles"], body["teams"]):
        return "team_not_allowed"
    edges = getattr(expected, "edges", None) or {}
    if edges and not set(edges) <= expected.teams:
        return "team_not_allowed"
    if not set(body["roles"]) <= expected.roles or not set(body["agent_types"]) <= agent_types:
        return "role_not_allowed"
    if int(body["session_limit"]) > expected.session_limit:
        return "over_limit"
    # README "Connection class and tools": an administrator approves the connection class;
    # here the launcher's list does, and the deployment it starts the host in.
    if (body["connection_class"], body["deployment"]) != (expected.connection_class, expected.deployment):
        return "not_approved"
    if edge_conflict_for_host(expected, all_expected or {expected.runtime: expected}, served_teams=asked_teams) is not None:
        return "not_approved"
    return None


def _renewal_refusal(
    expected: Optional[ExpectedHost],
    certificate: HostCertificate,
    key: Mapping[str, Any],
    agent_types: frozenset[str],
    *,
    known_teams: Optional[frozenset[str]] = None,
    all_expected: Optional[Mapping[str, ExpectedHost]] = None,
) -> Optional[str]:
    """Why the launcher's list no longer covers a renewal, as the reply's message; ``None`` when it does.

    A renewal keeps the grants of the certificate it replaces (README "Renewing"), so they
    are checked against the list as a join's are: a host the list no longer covers must
    join again, for what the list now allows. So must a host whose certificate names more
    than one team for a role that serves one team (``_serves_too_many_teams``) or names a
    team without message streams (FA-6).
    """

    if _serves_too_many_teams(certificate.roles, certificate.teams):
        return _MULTI_TEAM_RENEWAL
    if known_teams is not None and not certificate.teams <= known_teams:
        return "This certificate names a team without message streams on this installation (team_not_allowed)."
    if expected is None:
        return "The launcher no longer lists this host; it must join again."
    if expected.edges and not set(expected.edges) <= expected.teams:
        return "The launcher lists gateway routes for a team this host is not allowed to serve."
    if (expected.key_id, expected.public_key) != (key.get("key_id"), key.get("public_key")):
        return "The launcher lists another key for this host; it must join again with that key."
    if not (certificate.teams <= expected.teams and certificate.roles <= expected.roles
            and certificate.agent_types <= agent_types and certificate.session_limit <= expected.session_limit
            and certificate.connection_class == expected.connection_class):
        return "The launcher now lists fewer grants than this certificate holds; the host must join again."
    edge_problem = edge_conflict_for_host(
        expected,
        all_expected or {expected.runtime: expected},
        served_teams=certificate.teams,
    )
    if edge_problem is not None:
        return edge_problem[:500]
    return None


def _grants_exactly(certificate: Mapping[str, Any], asked: Mapping[str, Any]) -> bool:
    """Whether a stored certificate grants just what a join now asks for, so it may be handed back.

    A join asking for more (a new specialist type for the team lead's host) or for less
    gets a new certificate with the next membership epoch, which replaces the old one.
    """

    return (set(certificate["teams"]) == set(asked["teams"]) and set(certificate["roles"]) == set(asked["roles"])
            and set(certificate["agent_types"]) == set(asked["agent_types"])
            and int(certificate["session_limit"]) == int(asked["session_limit"])
            and certificate["connection_class"] == asked["connection_class"]
            and certificate["deployment"] == asked["deployment"])
