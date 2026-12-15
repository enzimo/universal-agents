"""What a receiver trusts: its installation's authority keys and the signed records that chain to them.

Identity in protocol 1 (contracts/messages/v1/README.md, "Who sent it"):

- Each installation has authority keys. A receiver is given its own installation's
  keys when it joins; another installation's keys come only from a federation
  agreement that the receiver's own authority signed.
- An authority signs host certificates (a host's key, teams, roles, agent types and
  validity), the list of revoked certificates and keys, and agreements.
- The team services sign agent session certificates: this agent runs on this host
  from one time to another. Hosts sign frames for the agents they run; there are
  no per-agent private keys, because agents in one process could not keep keys
  from each other.

``TrustStore.add`` verifies one signed state record and keeps it. Load agreements
first, then certificates, then revocations, then sessions: a record's signer must
already be known. A record with a sequence no higher than the one held for its key
is ignored; the same sequence with other content is refused as ``replayed``.
Lookups return only verified records. Revocation is checked when a
frame is verified, so a revocation that arrives later still stops every frame that
was not yet admitted. Revoking a certificate revokes its key: every certificate of the
same runtime with the same key id counts as revoked.

The revocations record expires within a day, and the authority signs it again at least
every 6 hours. A receiver whose record for an installation is missing or expired cannot
know what was revoked lately, so it refuses that installation's hosts' frames and
reports, except its own installation authority's (``revocations_current``). A newer
record may list fewer entries, once their certificates can no longer sign anything. A
host keeps the newest record it verified and adds it first after a restart, so an older
copy read back from the bucket is ignored like any lower sequence.

``TrustStore.verify`` reads a state report (host liveness, agent state, placement,
team view, block list): reports are not kept, and are checked on every read against the
reader's clock, minimum epochs and the record it already holds for the key. ``fresh``
tells whether a verified block list is recent enough for tools that need a fresh one.

A renewed certificate (a renewal or a key rotation) has a higher membership epoch
than the one it ``replaces``, so both stay in the store and queued frames still find
the certificate valid when they were issued. The replaced certificate signs new
frames only until ``CERTIFICATE_OVERLAP_SECONDS`` after its replacement was issued.

``TrustStore.forget`` drops the certificates, sessions and agreements nothing can
still need, so a long-running receiver's store does not grow without a bound; each
record type ends within its ``max_lifetime_seconds`` of being written, which bounds
when that is. ``TrustStore.held`` counts what the store holds, for health checks.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from typing import Any, Iterable, Mapping, NamedTuple, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from nacl.bindings import crypto_core_ed25519_is_valid_point
from pydantic import MISSING, ValidationError

from custom_messages.wire.canonical import CanonicalJsonError, parse
from custom_messages.wire.encoding import b64url, b64url_decode, body_digest, signed_bytes
from custom_messages.wire.kinds import (
    BETWEEN_INSTALLATIONS,
    CERTIFICATE_OVERLAP_SECONDS,
    CLOCK_SKEW_SECONDS,
    CONTRACT_SHA256,
    INSTALLATION_SCOPE,
    KINDS,
    MAX_FRAME_BYTES,
    PEER_SENDER_SLOT,
    PROTOCOL,
    REPLAY_LEDGER_RETENTION_SECONDS,
    STATE_RECORDS,
    STATE_SHAPE,
    STATE_SIGNING_DOMAIN,
)
from custom_messages.wire.models import State, StateWriterAuthority, StateWriterHost
from custom_messages.wire.partitions import agent_record_key, check_partition_count, partition_owner_key
from custom_messages.wire.refusals import FrameRefused, refused_by
from custom_messages.wire.spec import StateSpec, newer_minor, prune
from custom_messages.wire.values import parse_timestamp

logger = logging.getLogger(__name__)

# The form of a contract digest (common.schema.json, contract_sha256).
_CONTRACT_DIGEST = re.compile(r"[0-9a-f]{64}")
# Access control kinds stay inside one installation and can never be authorized by a federation agreement.
_INSTALLATION_LOCAL_ACCESS_KINDS = frozenset({
    "access.decision",
    "access.resolved",
    "access.request",
    "access.review",
})

SKEW = timedelta(seconds=CLOCK_SKEW_SECONDS)
OVERLAP = timedelta(seconds=CERTIFICATE_OVERLAP_SECONDS)
# Longer than any frame lasts (transport.yaml replay_ledger_retention_seconds): once a
# trust record has ended this long ago, every frame it vouched for has expired.
RETENTION = timedelta(seconds=REPLAY_LEDGER_RETENTION_SECONDS)
# A session a certificate signed may be written as late as the certificate's end and
# vouch for frames this much longer, so certificates are forgotten this much later.
SESSION_REACH = timedelta(seconds=STATE_RECORDS["agent_session"].max_lifetime_seconds or 0) + SKEW
# Runtime ids that would read as another installation's sender slot (x-<installation>)
# or a system id such as the installation scope (_install); transport.yaml defines both.
RESERVED_RUNTIME_PREFIXES = (PEER_SENDER_SLOT.split("{", 1)[0], INSTALLATION_SCOPE[:1])


# Where each trust record's body says when it ends; the record's own expiry, when it
# has one, must say the same, so the record has one validity window.
BODY_END = {
    "certificate": "expires_at",
    "agent_session": "ends_at",
    "agreement": "expires_at",
    "team_link": "expires_at",
    "revocations": "expires_at",
}
# Record names (registry state_records). The first five vouch for keys, agents, and links and are
# kept by the trust store; the others report state and are verified when read.
CERTIFICATE, REVOCATIONS, AGENT_SESSION, AGREEMENT, TEAM_LINK = (
    "certificate",
    "revocations",
    "agent_session",
    "agreement",
    "team_link",
)
HOST, AGENT, PLACEMENT, TEAM_VIEW, BLOCK_LIST = "host", "agent", "placement", "team_view", "block_list"
PARTITION_OWNER = "partition_owner"
TRUST_RECORDS = frozenset({CERTIFICATE, REVOCATIONS, AGENT_SESSION, AGREEMENT, TEAM_LINK})
WRITER_AUTHORITY = "authority"
# The installation authority's host role: it issues certificates and the revocations
# record, so its installation traffic (join and renewal replies) is accepted without a
# current record, and a host whose record expired can still renew and reconnect.
AUTHORITY_HOST_ROLE = "installation_authority"


def kept_for(record: str) -> Optional[timedelta]:
    """How long after its newest version was written a receiver keeps a trust record; ``None`` for never.

    README "Trust over time", "Forgetting": the record's ``max_lifetime_seconds`` plus the
    replay retention and the clock tolerance, and for a certificate an agent session's
    reach more. The revocations record is never forgotten. ``TrustStore.forget`` uses
    this, and so do writers, which delete a record from ``UA1_CERTS`` once receivers forget it.
    """

    lifetime = STATE_RECORDS[record].max_lifetime_seconds
    if record == REVOCATIONS or lifetime is None:
        return None
    return timedelta(seconds=lifetime) + RETENTION + SKEW + (SESSION_REACH if record == CERTIFICATE else timedelta())


def within(start: datetime, end: datetime, moment: datetime) -> bool:
    """Whether ``moment`` falls in [start, end), allowing the clock tolerance at both ends.

    Differences, not sums, so times near the end of year 9999 cannot overflow.
    """

    return start - moment <= SKEW and moment - end < SKEW


def fresh(record: "VerifiedRecord", now: datetime) -> bool:
    """Whether a verified state report was written at most its record's ``fresh_seconds`` before ``now``.

    The age counts from the document's ``issued_at`` by the reader's clock, allowing the
    clock tolerance. A host runs a ``fresh_check`` tool only with a block list that is
    fresh (README, "Access on remote hosts"). A record without ``fresh_seconds`` never is.
    """

    seconds = STATE_RECORDS[record.document.record].fresh_seconds
    return seconds is not None and now - parse_timestamp(record.document.issued_at) <= timedelta(seconds=seconds) + SKEW


def state_signing_bytes(document: Mapping[str, Any]) -> bytes:
    return signed_bytes(STATE_SIGNING_DOMAIN, document)


def sign_state(document: Mapping[str, Any], private_key: Ed25519PrivateKey) -> dict[str, Any]:
    """Return ``document`` with its body digest and signature filled in."""

    signed = {key: value for key, value in document.items() if key not in {"signature", "body_digest"}}
    signed["algorithm"] = "ed25519"
    signed["body_digest"] = body_digest(signed["body"])
    signed["signature"] = b64url(private_key.sign(state_signing_bytes(signed)))
    return signed


def ed25519_public_key(text: str) -> Ed25519PublicKey:
    """A public key that someone else chose, which a signature can bind to its holder.

    Key generation always gives the canonical encoding of a point of Ed25519's
    prime-order subgroup other than the identity. Under a small-order point a forged
    signature verifies for every message, so any other point is refused with
    ``ValueError`` (libsodium's ``crypto_core_ed25519_is_valid_point``), as is any
    spelling but the one base64url spelling of the key's bytes.
    """

    data = b64url_decode(text)
    if len(data) != 32 or not crypto_core_ed25519_is_valid_point(data):
        raise ValueError("not an Ed25519 public key of the prime-order subgroup")
    return Ed25519PublicKey.from_public_bytes(data)


def _public_key(text: str, at: str) -> Ed25519PublicKey:
    """A trust record's public key (``ed25519_public_key``); any other value is ``invalid_body``."""

    try:
        return ed25519_public_key(text)
    except ValueError as error:
        raise FrameRefused("invalid_body", "not a usable Ed25519 public key in its canonical spelling", at=at) from error


@dataclass(frozen=True)
class AuthorityKey:
    """One of an installation's authority keys, given to a receiver as a starting point of trust."""

    installation: str
    key_id: str
    public_key: Ed25519PublicKey


@dataclass(frozen=True)
class HostCertificate:
    certificate_id: str
    installation: str
    runtime: str
    teams: frozenset[str]
    roles: frozenset[str]
    agent_types: frozenset[str]
    membership_epoch: int
    revocation_epoch: int
    key_id: str
    public_key: Ed25519PublicKey
    nats_public_key: str
    session_limit: int
    issued_at: datetime
    expires_at: datetime
    # connected or intermittent: decides the kind of custody window its holders get.
    connection_class: str
    # The tools the host may run, or None when the certificate names no list: such a host
    # reads the access store, which only the installation's main machine can.
    tools: Optional[frozenset[str]]
    replaces: Optional[str] = None
    # When a certificate replacing this one was issued; it then signs new frames for
    # OVERLAP more (differences, not sums, so times near year 9999 cannot overflow).
    replaced_at: Optional[datetime] = None

    def valid_at(self, moment: datetime) -> bool:
        return within(self.issued_at, self.expires_at, moment) and (
            self.replaced_at is None or moment - self.replaced_at < OVERLAP + SKEW)


@dataclass(frozen=True)
class AgentSession:
    session: str
    installation: str
    team: str
    agent: str
    agent_type: str
    agent_role: str
    runtime: str
    placement_revision: int
    started_at: datetime
    ends_at: datetime
    signer: HostCertificate

    def covers(self, moment: datetime) -> bool:
        return within(self.started_at, self.ends_at, moment)


@dataclass(frozen=True)
class FederationQuotas:
    messages_per_hour: int
    max_queued_bytes: int
    max_dead_letter_copies: int


@dataclass(frozen=True)
class Agreement:
    agreement_id: str
    peer: str
    authority_keys: Mapping[str, Ed25519PublicKey]
    teams: frozenset[str]
    kinds: frozenset[str]
    issued_at: datetime
    expires_at: datetime
    contract_sha256: Optional[str] = None
    quotas: Optional[FederationQuotas] = None
    peer_teams: frozenset[str] = frozenset()
    peer_endpoint: Optional[str] = None

    def covers(self, moment: datetime) -> bool:
        return within(self.issued_at, self.expires_at, moment)


@dataclass(frozen=True)
class TeamLink:
    link_id: str
    from_team: str
    to_team: str
    kinds: frozenset[str]
    issued_at: datetime
    expires_at: datetime
    quotas: Optional[FederationQuotas] = None

    def covers(self, moment: datetime) -> bool:
        return within(self.issued_at, self.expires_at, moment)


@dataclass(frozen=True)
class VerifiedRecord:
    """A state record whose signature, signer and record rules were checked.

    ``other_contract`` marks a host record whose host runs another pre-release contract
    (README, "Versions"): its signature, writer and times were checked, but its body was
    not read, so ``body`` is None and ``their_contract_sha256`` names that contract.
    """

    document: State
    body: Any
    signer: Optional[HostCertificate]  # None when an authority key signed it
    digest: str
    other_contract: bool = False
    their_contract_sha256: Optional[str] = None


@dataclass(frozen=True)
class _RevokedEntry:
    """One listed certificate: revoking it revokes its key, so the entry stays until every certificate with that key ended."""

    certificate_id: str
    runtime: str
    key_id: str
    # When the last certificate with this key ends (README, "Trust over time").
    key_expires_at: datetime

    def needed_at(self, moment: datetime) -> bool:
        """Whether a frame its key signed could still be accepted at ``moment``, so the entry may not leave yet."""

        return moment - self.key_expires_at < RETENTION + SKEW


@dataclass(frozen=True)
class _Revocations:
    revocation_epoch: int
    entries: frozenset[_RevokedEntry]
    issued_at: datetime
    expires_at: datetime
    # Looked up for every frame, so worked out once from the entries.
    certificate_ids: frozenset[str] = field(init=False)
    # (runtime, key id) of every listed certificate: revoking a certificate revokes its key.
    keys: frozenset[tuple[str, str]] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "certificate_ids", frozenset(entry.certificate_id for entry in self.entries))
        object.__setattr__(self, "keys", frozenset((entry.runtime, entry.key_id) for entry in self.entries))


class _Held(NamedTuple):
    """The newest version the store holds of one trust record (its type and key)."""

    sequence: int
    digest: str
    # When the latest version held was written, which decides when the record is forgotten.
    issued_at: datetime
    # The record's key in its lookup: certificates, revocations, sessions or agreements.
    entry: Any


class TrustStore:
    """One receiver's view of who may sign what. Not shared between installations."""

    def __init__(self, installation: str, authority_keys: Iterable[AuthorityKey], *, partition_count: int,
                 contract_sha256: str = CONTRACT_SHA256) -> None:
        """``contract_sha256`` is the contract this receiver runs; by default the one its code was generated from.

        ``partition_count`` is the installation's (``transport.queues.partitions``), which agent
        records' and partition ownership records' keys follow (README, "Partitions"). Hosts
        take it from the bootstrap bundle (``custom_transport.protocol1.bootstrap``); it has no
        default, so no store guesses a count the installation does not use.
        """

        self.installation = installation
        self.contract_sha256 = contract_sha256
        self.partition_count = check_partition_count(partition_count)
        self._anchors: dict[str, Ed25519PublicKey] = {}
        for key in authority_keys:
            if key.installation != installation:
                raise ValueError("another installation's authority keys come only from an agreement")
            self._anchors[key.key_id] = key.public_key
        self._sequences: dict[tuple[str, str], _Held] = {}
        self._certificates: dict[tuple[str, str, int], HostCertificate] = {}
        self._revocations: dict[str, _Revocations] = {}
        self._sessions: dict[tuple[str, str, str], AgentSession] = {}
        self._agreements: dict[str, Agreement] = {}
        self._team_links: dict[tuple[str, str], TeamLink] = {}
        self._minimums: dict[tuple[str, Optional[str]], tuple[int, int]] = {}
        # (installation, runtime, replaced certificate id) -> when the earliest replacement was issued.
        self._replacements: dict[tuple[str, str, str], datetime] = {}
        # The latest time ``forget`` was given: records it would forget are not added again.
        self._forgotten_at: Optional[datetime] = None
        # Public keys of listed certificates, by installation; rebuilt after certificates or revocations change.
        self._revoked_public_keys: dict[str, frozenset[bytes]] = {}

    # -- lookups ---------------------------------------------------------------------------------

    def host_certificate(self, installation: str, runtime: str, membership_epoch: int) -> Optional[HostCertificate]:
        certificate = self._certificates.get((installation, runtime, membership_epoch))
        return None if certificate is None else self._with_replacement(certificate)

    def _with_replacement(self, certificate: HostCertificate) -> HostCertificate:
        replaced_at = self._replacements.get((certificate.installation, certificate.runtime, certificate.certificate_id))
        return certificate if replaced_at is None else replace(certificate, replaced_at=replaced_at)

    def held_record(self, record: str, key: str) -> Optional[tuple[int, str]]:
        """The sequence and digest of the newest trust record held under ``key``, if any.

        A host's liveness record names its certificate by this digest (README, "State records").
        """

        held = self._sequences.get((record, key))
        return None if held is None else (held.sequence, held.digest)

    def agent_session(self, installation: str, team: str, session: str) -> Optional[AgentSession]:
        return self._sessions.get((installation, team, session))

    def agent_sessions_of_agent(self, installation: str, team: str, agent: str) -> list[AgentSession]:
        """Every held session of ``agent`` on ``team`` in ``installation``, ordered by ``started_at``."""

        return sorted(
            (
                session
                for session in self._sessions.values()
                if session.installation == installation
                and session.team == team
                and session.agent == agent
            ),
            key=lambda session: session.started_at,
        )

    def agreement(self, peer: str) -> Optional[Agreement]:
        return self._agreements.get(peer)

    def team_link(self, from_team: str, to_team: str) -> Optional[TeamLink]:
        return self._team_links.get((from_team, to_team))

    def certificates_with_key(self, installation: str, key_id: str) -> list[HostCertificate]:
        """Every held certificate of the installation that names this key id."""

        return [self._with_replacement(certificate) for certificate in self._certificates.values()
                if certificate.installation == installation and certificate.key_id == key_id]

    def certificates_of_runtime(self, installation: str, runtime: str) -> list[HostCertificate]:
        """Every held certificate of ``runtime`` in ``installation``, ordered by membership epoch."""

        return sorted(
            (self._with_replacement(certificate) for certificate in self._certificates.values()
             if certificate.installation == installation and certificate.runtime == runtime),
            key=lambda certificate: certificate.membership_epoch,
        )

    def names_authority_key(self, installation: str, key_id: str) -> bool:
        """Whether ``key_id`` is one of the installation's authority keys: this one's own, or a peer's from its agreement."""

        if installation == self.installation:
            return key_id in self._anchors
        agreement = self._agreements.get(installation)
        return agreement is not None and key_id in agreement.authority_keys

    def revoked(self, certificate: HostCertificate) -> bool:
        """Whether its installation's revocations list the certificate or its key.

        Its key is revoked when a listed certificate of its runtime has its key id, or
        when a listed certificate the store holds has its public key under any key id
        or runtime: a key id is only a label, so a new label does not free a revoked key.
        """

        return (self._listed(certificate.installation, certificate.certificate_id, certificate.runtime, certificate.key_id)
                or self.public_key_revoked(certificate.installation, certificate.public_key))

    def public_key_revoked(self, installation: str, public_key: Ed25519PublicKey) -> bool:
        """Whether a listed certificate of the installation that the store holds has this public key."""

        keys = self._revoked_public_keys.get(installation)
        if keys is None:
            keys = self._revoked_public_keys[installation] = frozenset(
                other.public_key.public_bytes_raw() for other in self._certificates.values()
                if other.installation == installation
                and self._listed(other.installation, other.certificate_id, other.runtime, other.key_id))
        return public_key.public_bytes_raw() in keys

    def certificates_with_public_key(self, installation: str, public_key: Ed25519PublicKey) -> list[HostCertificate]:
        """Every held certificate of the installation that holds this public key, under any key id."""

        raw = public_key.public_bytes_raw()
        return [self._with_replacement(certificate) for certificate in self._certificates.values()
                if certificate.installation == installation and certificate.public_key.public_bytes_raw() == raw]

    def key_revoked(self, installation: str, runtime: str, key_id: str) -> bool:
        """Whether a listed certificate of this runtime had this key, so every certificate with it is revoked."""

        revocations = self._revocations.get(installation)
        return revocations is not None and (runtime, key_id) in revocations.keys

    def _listed(self, installation: str, certificate_id: str, runtime: str, key_id: str) -> bool:
        revocations = self._revocations.get(installation)
        return revocations is not None and (
            certificate_id in revocations.certificate_ids or (runtime, key_id) in revocations.keys)

    def revocations_current(self, installation: str, now: datetime) -> bool:
        """Whether the store holds the installation's revocations record and it is current at ``now``, within the tolerance."""

        revocations = self._revocations.get(installation)
        return revocations is not None and within(revocations.issued_at, revocations.expires_at, now)

    def require_current_revocations(self, certificate: HostCertificate, now: datetime, at: str, *,
                                    installation_traffic: bool = False) -> None:
        """Refuse a host's frame or report as ``revocations_not_current`` unless the record of its installation is current.

        The one exception is installation traffic (``installation_traffic``: join and
        renewal replies, in the installation scope) from the receiver's own installation
        authority: it writes the record, and a host whose record expired needs those
        replies to renew. The authority's other frames and reports need a current record
        like anyone's. The refusal is temporary: the receiver waits for a current record
        and sets nothing aside for it (README, "Who sent it").
        """

        if (installation_traffic and certificate.installation == self.installation
                and AUTHORITY_HOST_ROLE in certificate.roles):
            return
        if not self.revocations_current(certificate.installation, now):
            raise FrameRefused("revocations_not_current",
                               f"no current revocations record of installation {certificate.installation}", at=at)

    def require_epochs(self, installation: str, runtime: Optional[str] = None, *,
                       membership: int = 0, revocation: int = 0) -> None:
        """Refuse certificates below these epochs, for one runtime or (``runtime=None``) a whole installation."""

        held = self._minimums.get((installation, runtime), (0, 0))
        self._minimums[(installation, runtime)] = (max(held[0], membership), max(held[1], revocation))

    def minimum_epochs(self, installation: str, runtime: str) -> tuple[int, int]:
        whole = self._minimums.get((installation, None), (0, 0))
        one = self._minimums.get((installation, runtime), (0, 0))
        return max(whole[0], one[0]), max(whole[1], one[1])

    # -- adding records ---------------------------------------------------------------------------

    def verify(self, data: bytes | bytearray | memoryview, *, record: str, now: datetime,
               held: Optional[tuple[int, str]] = None) -> VerifiedRecord:
        """Verify one state report (host liveness, agent state, placement, team view, block list) as a reader reads it.

        Reports are used as soon as they are read, like requests, so besides the
        signer's certificate and the record's rules (README, "State records"):
        - only hosts of this installation write them (``wrong_issuer``);
        - the writer's certificate meets the receiver's minimum epochs (``epoch_too_old``);
        - the record has not expired and is not dated ahead of ``now`` beyond the
          clock tolerance (``expired``, ``not_yet_valid``);
        - ``held`` is the sequence and digest of the record the reader holds for the
          same key, if any: an older record, or other content under that sequence, is
          refused (``replayed``), so a stored copy written back is never read as newer.
        Trust records are kept with ``add`` instead.
        """

        if now.tzinfo is None:
            raise ValueError("now must name its time zone")
        if record in TRUST_RECORDS or record not in STATE_RECORDS:
            raise ValueError(f"verify reads state reports; {record} records are kept with add")
        return self._checked(self._parsed(data), reading=(record, now, held))

    @staticmethod
    def _parsed(data: bytes | bytearray | memoryview) -> dict[str, Any]:
        data = bytes(data)
        if len(data) > MAX_FRAME_BYTES:
            raise FrameRefused("too_large", f"{len(data)} bytes")
        try:
            return parse(data)
        except CanonicalJsonError as error:
            raise FrameRefused("malformed", str(error).splitlines()[0]) from error

    def issued_certificate(self, raw: Mapping[str, Any]) -> HostCertificate:
        """Verify a certificate record carried in a join or renewal reply, without keeping it.

        ``raw`` is the record's JSON object as received inside the frame, which its
        signature covers. The receiver keeps it afterwards with ``add``.
        """

        if raw.get("record") != CERTIFICATE:
            raise FrameRefused("invalid_body", "a join or renewal returns a certificate record", at="/record")
        record = self._checked(raw)
        return self._certificate(record.document, record.body)

    def _checked(self, raw: Mapping[str, Any],
                 reading: Optional[tuple[str, datetime, Optional[tuple[int, str]]]] = None, *,
                 now: Optional[datetime] = None) -> VerifiedRecord:
        """Check a parsed record in the registry's refusal order (README, "State records").

        ``reading`` is the record type the reader reads, its clock and its held record for
        a state report (``verify``), or None for a trust record (``add``, which gives its
        clock as ``now``, or a join or renewal reply's certificate, which has none). A record of
        another type than the one read is refused as ``malformed``: whoever can write to
        a bucket chooses what it holds. A record from a newer minor loses the
        unknown optional fields this version does not know before strict validation; its
        signature still covers them (README, "Versions").
        """

        newer = newer_minor(raw, PROTOCOL)
        try:
            document = State.model_validate(prune(raw, STATE_SHAPE) if newer else raw)
        except ValidationError as error:
            raise refused_by("malformed", error) from error
        spec = STATE_RECORDS[document.record]
        report = document.record not in TRUST_RECORDS
        if reading is not None and document.record != reading[0]:
            raise FrameRefused("malformed", f"a {reading[0]} record was read, not a {document.record} record", at="/record")
        if reading is None and report:
            raise FrameRefused("malformed", f"{document.record} records report state; readers verify them, the trust store "
                               "keeps only trust records", at="/record")
        issued_at = parse_timestamp(document.issued_at)
        public_key, signer = self._signer(document, spec, issued_at)
        try:
            public_key.verify(b64url_decode(document.signature), state_signing_bytes(raw))
        except (InvalidSignature, ValueError) as error:
            raise FrameRefused("bad_signature", at="/signature") from error
        if body_digest(raw["body"]) != document.body_digest:
            raise FrameRefused("bad_digest", at="/body_digest")
        digest = b64url(hashlib.sha256(state_signing_bytes(raw)).digest())
        if report:
            assert signer is not None and reading is not None  # state reports are host-signed (registry signer: host)
            self._check_report_writer(signer, reading[1])
        if signer is not None and not signer.roles & set(spec.signer_roles):
            raise FrameRefused("wrong_issuer", f"only {', '.join(spec.signer_roles)} hosts sign {document.record} records",
                               at="/writer")
        if report:
            assert signer is not None and reading is not None
            self._check_report_scope(raw, document, signer)
            self._check_report_time(document, digest, *reading[1:])
        elif now is not None and issued_at - now > SKEW:
            # The longest lifetime counts from when a record was written, so that time has come.
            raise FrameRefused("not_yet_valid", "a trust record is not dated ahead of the receiver's clock", at="/issued_at")
        if report and document.record == HOST:
            theirs = self.other_contract(raw.get("body"))
            if theirs is not None:
                # Authentic, but shaped by another contract: the reader decides what it means.
                assert signer is not None
                self._check_own_record_of_another_contract(document, raw, signer)
                # A different body schema cannot remove this protocol's signed
                # lifetime limit. Otherwise a stopped host could remain live forever.
                self._check_record_dates(document, spec, None, issued_at)
                return VerifiedRecord(document=document, body=None, signer=signer, digest=digest,
                                      other_contract=True, their_contract_sha256=theirs)
        try:
            body = spec.body_model.validate_python(prune(raw["body"], spec.body_shape) if newer else raw["body"])
        except ValidationError as error:
            raise refused_by("invalid_body", error, prefix="/body") from error
        self._check_record_dates(document, spec, body, issued_at)
        if report:
            assert signer is not None
            self._check_state_report(document, body, signer)
        return VerifiedRecord(document=document, body=body, signer=signer, digest=digest)

    def other_contract(self, body: Any) -> Optional[str]:
        """The contract digest a host record's, join's or renewal's body names, read before the rest of it,
        when it is not this receiver's own.

        While the label is a pre-release, two contracts can share it and shape these bodies
        differently, so a receiver reads the digest on its own before the rest of the body
        (README, "Versions"): ``verify`` for a host record, ``verify_frame`` for a join or
        renewal. A reader of host records sends that host no new work, places no agent on it
        and logs both digests; it still counts the host's custody windows from these records.
        A body without a well-formed digest is read strictly, and refused there.
        """

        if not PROTOCOL.endswith("-pre"):
            return None
        theirs = body.get("contract_sha256") if isinstance(body, Mapping) else None
        if isinstance(theirs, str) and _CONTRACT_DIGEST.fullmatch(theirs) and theirs != self.contract_sha256:
            return theirs
        return None

    def _check_report_writer(self, signer: HostCertificate, now: datetime) -> None:
        """A state report is used as soon as it is read, so its writer's certificate is not revoked and meets the minimum epochs.

        The reader also needs a current revocations record of the writer's installation.
        A kept trust record's signer is checked whenever the record is used instead, so a
        later revocation still counts.
        """

        if self.revoked(signer):
            raise FrameRefused("revoked", "the writer's certificate is revoked", at="/writer/key_id")
        self.require_current_revocations(signer, now, at="/writer/installation")
        membership, revocation = self.minimum_epochs(signer.installation, signer.runtime)
        if signer.membership_epoch < membership or signer.revocation_epoch < revocation:
            raise FrameRefused("epoch_too_old", "the writer's certificate is below the receiver's minimum epochs",
                               at="/writer/membership_epoch")

    def _check_report_scope(self, raw: Mapping[str, Any], document: State, signer: HostCertificate) -> None:
        """Hosts of this installation write reports, of teams their certificate serves.

        The team comes from the key (team view) or the body's team as received, before
        the body schema: a missing team fails here.
        """

        if signer.installation != self.installation:
            # Agreements carry durable work only; another installation reports no state here.
            raise FrameRefused("wrong_issuer", "only hosts of this installation write state reports", at="/writer/installation")
        if document.record == HOST:
            return
        team = document.key.split(".", 1)[0] if document.record == TEAM_VIEW else raw["body"].get("team")
        if not isinstance(team, str) or team not in signer.teams:
            raise FrameRefused("wrong_team", "the writer's certificate does not serve the record's team",
                               at="/key" if document.record == TEAM_VIEW else "/body/team")

    @staticmethod
    def _check_report_time(document: State, digest: str, now: datetime, held: Optional[tuple[int, str]]) -> None:
        """Not expired, not dated ahead, and not older than the record the reader holds for the key."""

        if document.expires_at is not MISSING and now - parse_timestamp(document.expires_at) >= SKEW:
            raise FrameRefused("expired", at="/expires_at")
        if parse_timestamp(document.issued_at) - now > SKEW:
            raise FrameRefused("not_yet_valid", at="/issued_at")
        if held is not None and (document.sequence < held[0] or (document.sequence == held[0] and digest != held[1])):
            raise FrameRefused("replayed", "an older record than the one the reader holds, or other content under its sequence",
                               at="/sequence")

    @staticmethod
    def _check_record_dates(document: State, spec: StateSpec, body: Any, issued_at: datetime) -> None:
        """A record expires after it is written, within its bucket's lifetime, and when its body says it ends."""

        if document.expires_at is not MISSING and parse_timestamp(document.expires_at) <= issued_at:
            raise FrameRefused("invalid_body", "a record cannot expire before it is written", at="/expires_at")
        if spec.ttl_seconds is not None and (document.expires_at is MISSING or parse_timestamp(document.expires_at) - issued_at
                                             > timedelta(seconds=spec.ttl_seconds)):
            raise FrameRefused("invalid_body", f"a {document.record} record expires within its bucket's {spec.ttl_seconds} seconds",
                               at="/expires_at")
        end = BODY_END.get(document.record)
        if end is not None and document.expires_at is not MISSING and document.expires_at != getattr(body, end):
            raise FrameRefused("invalid_body", f"the record expires when its body's {end} says", at="/expires_at")
        lifetime = spec.max_lifetime_seconds
        if lifetime is None:
            return
        # A trust record says in its body when it ends; a state report that ends (the block
        # list) says it in its own expiry, which it must then state.
        if end is not None:
            ends, at = str(getattr(body, end)), f"/body/{end}"
        elif document.expires_at is MISSING:
            raise FrameRefused("invalid_body", f"a {document.record} record states when it expires", at="/expires_at")
        else:
            ends, at = document.expires_at, "/expires_at"
        if parse_timestamp(ends) - issued_at > timedelta(seconds=lifetime):
            raise FrameRefused("invalid_body", f"a {document.record} record ends within {lifetime} seconds of being written",
                               at=at)

    def add(self, data: bytes | bytearray | memoryview, *, now: datetime) -> bool:
        """Verify one trust record and keep it; return False when a newer one is already held.

        ``now`` is the receiver's clock: a record dated ahead of it by more than the clock
        tolerance is refused (``not_yet_valid``). ``add`` also returns False, keeping
        nothing, for a record ``forget`` would forget when the store holds none for its
        key: a forgotten record, or an older version of it, cannot come back.
        """

        if now.tzinfo is None:
            raise ValueError("now must name its time zone")
        record = self._checked(self._parsed(data), now=now)
        document = record.document
        slot = (document.record, document.key)
        issued_at = parse_timestamp(document.issued_at)
        held = self._sequences.get(slot)
        held_sequence, held_digest = (held.sequence, held.digest) if held else (0, "")
        if held_sequence == document.sequence and held_digest != record.digest:
            raise FrameRefused("replayed", "the writer used this sequence for other content", at="/sequence")
        revoked = document.record == CERTIFICATE and (self._listed(
            record.body.installation, record.body.certificate_id, record.body.runtime, record.body.application_key.key_id)
            or self.public_key_revoked(record.body.installation, _public_key(record.body.application_key.public_key,
                                                                             "/body/application_key/public_key")))
        if held_sequence >= document.sequence or (held is None and not revoked and self._forgettable(document.record, issued_at)):
            return False
        keeper = {CERTIFICATE: self._keep_certificate, REVOCATIONS: self._keep_revocations,
                  AGENT_SESSION: self._keep_session, AGREEMENT: self._keep_agreement,
                  TEAM_LINK: self._keep_team_link}[document.record]
        entry = keeper(document, record.body, record.signer)
        self._revoked_public_keys.clear()
        latest = issued_at if held is None else max(issued_at, held.issued_at)
        self._sequences[slot] = _Held(document.sequence, record.digest, latest, entry)
        return True

    # -- forgetting -------------------------------------------------------------------------------

    def forget(self, now: datetime) -> int:
        """Forget the trust records nothing can still need; return how many (README, "Trust over time").

        A certificate, agent session or agreement is forgotten once its newest version
        was written longer ago than its record's ``max_lifetime_seconds`` plus the replay
        retention and the clock tolerance: every version of it has ended, and every
        frame it vouched for has expired. A certificate is kept an agent session's
        lifetime longer, for sessions it signed. ``add`` then ignores records this would
        forget. The revocations record and the certificates it lists are kept, so a revoked
        key stays refused while it is listed; the contract bounds both. A receiver calls this at least
        daily. A clock that jumped ahead forgets records still in use until the receiver
        restarts, with a correct clock and a new store.
        """

        if now.tzinfo is None:
            raise ValueError("now must name its time zone")
        self._forgotten_at = now if self._forgotten_at is None else max(self._forgotten_at, now)
        forgotten = [slot for slot, held in self._sequences.items()
                     if self._forgettable(slot[0], held.issued_at) and not self._revoked_certificate(slot[0], held.entry)]
        lookups: dict[str, dict[Any, Any]] = {CERTIFICATE: self._certificates, AGENT_SESSION: self._sessions,
                                              AGREEMENT: self._agreements, TEAM_LINK: self._team_links}
        for slot in forgotten:
            del lookups[slot[0]][self._sequences.pop(slot).entry]
        self._revoked_public_keys.clear()
        # A replacement still shortens the replaced certificate's overlap while either is held.
        needed = {(certificate.installation, certificate.runtime, certificate.certificate_id)
                  for certificate in self._certificates.values()}
        needed |= {(certificate.installation, certificate.runtime, certificate.replaces)
                   for certificate in self._certificates.values() if certificate.replaces is not None}
        self._replacements = {slot: issued_at for slot, issued_at in self._replacements.items() if slot in needed}
        return len(forgotten)

    def held(self) -> dict[str, int]:
        """How many trust records the store holds, by record type: for health checks that warn before memory runs short."""

        return dict(Counter(record for record, _key in self._sequences))

    def _forgettable(self, record: str, issued_at: datetime) -> bool:
        """Whether ``forget`` forgets a record whose newest version was written at ``issued_at``, unless revoked.

        Never the revocations record: an expired one still names revoked keys, and only a
        newer one replaces it.
        """

        kept = kept_for(record)
        if kept is None or self._forgotten_at is None:
            return False
        return self._forgotten_at - issued_at >= kept

    def _revoked_certificate(self, record: str, entry: Any) -> bool:
        if record != CERTIFICATE:
            return False
        return self.revoked(self._certificates[entry])

    def _signer(self, document: State, spec: StateSpec, issued_at: datetime) -> tuple[Ed25519PublicKey, Optional[HostCertificate]]:
        """The key that must have signed the record, from an authority key or the writer's certificate."""

        writer = document.writer
        if spec.signer == WRITER_AUTHORITY:
            if not isinstance(writer, StateWriterAuthority):
                raise FrameRefused("wrong_issuer", f"an authority signs {document.record} records", at="/writer/type")
            return self._authority_key(writer.installation, writer.key_id, document.record), None
        if not isinstance(writer, StateWriterHost):
            raise FrameRefused("wrong_issuer", f"a host signs {document.record} records", at="/writer/type")
        certificate = self.host_certificate(writer.installation, writer.runtime, writer.membership_epoch)
        if certificate is None or certificate.key_id != writer.key_id or not certificate.valid_at(issued_at):
            raise FrameRefused("unknown_key", "no certificate for the writer valid when the record was written",
                               at="/writer/key_id")
        return certificate.public_key, certificate

    def authority_anchor_key(self, key_id: str) -> Optional[Ed25519PublicKey]:
        """The trusted public key for ``key_id`` of this installation's authority, or ``None`` if unknown."""

        return self._anchors.get(key_id)

    def _authority_key(self, installation: str, key_id: str, record: str) -> Ed25519PublicKey:
        if installation == self.installation:
            key = self._anchors.get(key_id)
        elif record in (AGREEMENT, TEAM_LINK):
            raise FrameRefused(
                "wrong_issuer",
                "only this installation's authority records agreements and team links",
                at="/writer/installation",
            )
        else:
            agreement = self._agreements.get(installation)
            key = agreement.authority_keys.get(key_id) if agreement else None
        if key is None:
            raise FrameRefused("unknown_key", f"{key_id} is not an authority key of {installation}", at="/writer/key_id")
        return key

    @staticmethod
    def _expect_key(document: State, expected: str) -> None:
        if document.key != expected:
            raise FrameRefused("invalid_body", f"a {document.record} record belongs under key {expected}", at="/key")

    @staticmethod
    def _same_installation(document: State, installation: str) -> None:
        if installation != document.writer.installation:
            raise FrameRefused("wrong_issuer", "an installation vouches only for its own hosts and agents",
                               at="/body/installation")

    def _check_state_report(self, document: State, body: Any, signer: HostCertificate) -> None:
        """A report's key and body rules: a host's own liveness, the keys of agents, placements and partition owners
        (README, "State records"), the team view's key form."""

        if document.record == HOST:
            self._check_host_record(document, body, signer)
            return
        if document.record == TEAM_VIEW:
            parts = document.key.split(".")
            if len(parts) != 3 or parts[1] != body.entry:
                raise FrameRefused("invalid_body", "a team view key is <team>.<entry>.<id>", at="/key")
        elif document.record == BLOCK_LIST:
            self._check_block_list(document, body)
        elif document.record == AGENT:
            # The key names the agent's partition, so the host that owns it alone may write it.
            self._expect_key(document, agent_record_key(body.team, body.agent, self.partition_count))
        elif document.record == PARTITION_OWNER:
            if body.partition >= self.partition_count:
                raise FrameRefused("invalid_body", f"the installation has {self.partition_count} partitions",
                                   at="/body/partition")
            self._expect_key(document, partition_owner_key(body.team, body.partition, self.partition_count))
        else:
            self._expect_key(document, f"{body.team}.{body.agent}")

    def _check_block_list(self, document: State, body: Any) -> None:
        """One list per team, under the team's key; no block or person appears twice."""

        self._expect_key(document, body.team)
        for field_name, ids in (("blocks", [block.block_id for block in body.blocks]),
                                ("people", [entry.person for entry in body.people])):
            if len(set(ids)) != len(ids):
                raise FrameRefused("invalid_body", f"a block list names an entry of {field_name} twice", at=f"/body/{field_name}")

    def _check_own_record_of_another_contract(self, document: State, raw: Mapping[str, Any],
                                              signer: HostCertificate) -> None:
        """A host still writes only its own liveness (``_check_host_record``), also on another contract.

        The body is not read, so the key and the body's runtime, as received, must name the
        signer; otherwise any host could say another, the team services included, runs
        another contract and make readers drain it.
        """

        self._expect_key(document, signer.runtime)
        body = raw.get("body")
        if not isinstance(body, Mapping) or body.get("runtime") != signer.runtime:
            raise FrameRefused("invalid_body", "a host writes only its own liveness record", at="/body/runtime")

    def _check_host_record(self, document: State, body: Any, signer: HostCertificate) -> None:
        """A host writes only its own liveness, naming the certificate it signs with and no more sessions than it allows.

        The certificate ref's digest is the one ``add`` recorded for that certificate
        record: SHA-256 of its signing bytes (README, "State records").
        """

        self._expect_key(document, body.runtime)
        if body.runtime != signer.runtime:
            raise FrameRefused("invalid_body", "a host writes only its own liveness record", at="/body/runtime")
        held = self._sequences.get((CERTIFICATE, f"host.{signer.installation}.{signer.runtime}.{signer.membership_epoch}"))
        named = body.certificate
        for field_name, expected in (("certificate_id", signer.certificate_id), ("membership_epoch", signer.membership_epoch),
                                     ("sha256", held.digest if held else None)):
            if getattr(named, field_name) != expected:
                raise FrameRefused("invalid_body", "a host record names the certificate it is signed with",
                                   at=f"/body/certificate/{field_name}")
        if body.session_limit > signer.session_limit:
            raise FrameRefused("invalid_body", "a host runs at most the sessions its certificate allows", at="/body/session_limit")
        if body.sessions_active > body.session_limit:
            raise FrameRefused("invalid_body", "a host runs no more sessions than its limit", at="/body/sessions_active")

    def _certificate(self, document: State, body: Any) -> HostCertificate:
        """The certificate a verified certificate record states, after its own rules."""

        self._same_installation(document, body.installation)
        if body.runtime.startswith(RESERVED_RUNTIME_PREFIXES):
            raise FrameRefused("invalid_body", "runtime ids starting with x- or _ are reserved", at="/body/runtime")
        self._expect_key(document, f"host.{body.installation}.{body.runtime}.{body.membership_epoch}")
        issued_at, expires_at = parse_timestamp(body.issued_at), parse_timestamp(body.expires_at)
        if expires_at <= issued_at:
            raise FrameRefused("invalid_body", "a certificate must end after it starts", at="/body/expires_at")
        public_key = _public_key(body.application_key.public_key, "/body/application_key/public_key")
        tools = None if body.tools is MISSING else frozenset(body.tools)
        if tools is not None and len(tools) != len(body.tools):
            raise FrameRefused("invalid_body", "a certificate names each tool once", at="/body/tools")
        return HostCertificate(
            certificate_id=body.certificate_id, installation=body.installation, runtime=body.runtime,
            teams=frozenset(body.teams), roles=frozenset(body.roles), agent_types=frozenset(body.agent_types),
            membership_epoch=body.membership_epoch, revocation_epoch=body.revocation_epoch,
            key_id=body.application_key.key_id,
            public_key=public_key,
            nats_public_key=body.nats_public_key, session_limit=body.session_limit, issued_at=issued_at, expires_at=expires_at,
            connection_class=body.connection_class, tools=tools,
            replaces=None if body.replaces is MISSING else body.replaces,
        )

    def _keep_certificate(self, document: State, body: Any, _signer: Optional[HostCertificate]) -> tuple[str, str, int]:
        certificate = self._certificate(document, body)
        held = [other for other in self._certificates.values()
                if (other.installation, other.runtime) == (certificate.installation, certificate.runtime)]
        # A renewal keeps the old certificate for queued work, so it needs its own key
        # (host.<installation>.<runtime>.<membership_epoch>): its epoch is higher.
        for other in held:
            replaced, replacing = ((other, certificate) if certificate.replaces == other.certificate_id
                                   else (certificate, other) if other.replaces == certificate.certificate_id else (None, None))
            if replaced is not None and replacing is not None and replacing.membership_epoch <= replaced.membership_epoch:
                raise FrameRefused("invalid_body", "a renewed certificate has a higher membership epoch than the one it replaces",
                                   at="/body/membership_epoch")
        if certificate.replaces is not None:
            slot = (certificate.installation, certificate.runtime, certificate.replaces)
            earlier = self._replacements.get(slot)
            self._replacements[slot] = certificate.issued_at if earlier is None else min(earlier, certificate.issued_at)
        entry = (certificate.installation, certificate.runtime, certificate.membership_epoch)
        self._certificates[entry] = certificate
        return entry

    def _keep_revocations(self, document: State, body: Any, _signer: Optional[HostCertificate]) -> str:
        """Keep a newer revocations record. It may list fewer entries: one leaves once nothing its key signed can be accepted.

        An entry the newer record leaves out before its ``key_expires_at`` plus the replay
        retention and the clock tolerance is kept, with a warning: a certificate with that
        key could otherwise sign again (README, "Trust over time").
        """

        self._same_installation(document, body.installation)
        self._expect_key(document, f"revocations.{body.installation}")
        held = self._revocations.get(body.installation)
        if held is not None and body.revocation_epoch < held.revocation_epoch:
            raise FrameRefused("invalid_body", "the revocation epoch only grows", at="/body/revocation_epoch")
        issued_at = parse_timestamp(document.issued_at)
        entries = {_RevokedEntry(entry.certificate_id, entry.runtime, entry.key_id, parse_timestamp(entry.key_expires_at))
                   for entry in body.entries}
        listed = {(entry.certificate_id, entry.runtime, entry.key_id) for entry in entries}
        early = {entry for entry in (held.entries if held else ())
                 if (entry.certificate_id, entry.runtime, entry.key_id) not in listed and entry.needed_at(issued_at)}
        for entry in sorted(early, key=lambda item: item.certificate_id):
            logger.warning("revocations record %s of %s left out entry %s (runtime %s, key %s) before its key's certificates "
                           "can sign nothing; keeping it until %s plus the replay retention",
                           document.sequence, body.installation, entry.certificate_id, entry.runtime, entry.key_id,
                           entry.key_expires_at.isoformat())
        self._revocations[body.installation] = _Revocations(
            revocation_epoch=body.revocation_epoch, entries=frozenset(entries | early),
            issued_at=issued_at, expires_at=parse_timestamp(body.expires_at))
        return str(body.installation)

    def _keep_session(self, document: State, body: Any, signer: Optional[HostCertificate]) -> tuple[str, str, str]:
        session = self._session(document, body, signer)
        entry = (session.installation, session.team, session.session)
        self._sessions[entry] = session
        return entry

    def _session(self, document: State, body: Any, signer: Optional[HostCertificate]) -> AgentSession:
        """A checked session record: signed by a team services host of its own team, under its own key."""

        assert signer is not None  # sessions are host-signed (registry signer: host)
        self._same_installation(document, body.installation)
        if body.team not in signer.teams:
            raise FrameRefused("wrong_issuer", "the team services certificate does not serve the session's team",
                               at="/body/team")
        self._expect_key(document, f"session.{body.installation}.{body.team}.{body.session}")
        started_at, ends_at = parse_timestamp(body.started_at), parse_timestamp(body.ends_at)
        if ends_at <= started_at:
            raise FrameRefused("invalid_body", "a session must end after it starts", at="/body/ends_at")
        return AgentSession(
            session=body.session, installation=body.installation, team=body.team, agent=body.agent,
            agent_type=body.agent_type, agent_role=body.agent_role, runtime=body.runtime,
            placement_revision=body.placement_revision, started_at=started_at, ends_at=ends_at, signer=signer,
        )

    def issued_session(self, raw: Mapping[str, Any]) -> AgentSession:
        """Verify a session record carried in a sessions.open or sessions.renew reply, without keeping it.

        ``raw`` is the record's JSON object as received inside the frame, which its
        signature covers. The host that asked keeps it afterwards with ``add``, so it can
        sign frames for the agent.
        """

        if raw.get("record") != AGENT_SESSION:
            raise FrameRefused("invalid_body", "a session reply returns an agent session record", at="/record")
        record = self._checked(raw)
        return self._session(record.document, record.body, record.signer)

    def _keep_agreement(self, document: State, body: Any, _signer: Optional[HostCertificate]) -> str:
        if body.installation != self.installation or body.peer == self.installation:
            raise FrameRefused("wrong_issuer", "an agreement names this installation and another one", at="/body/peer")
        self._expect_key(document, f"agreement.{body.peer}")
        for index, kind in enumerate(body.kinds):
            spec = KINDS.get(kind)
            if (spec is not None and spec.delivery_class not in BETWEEN_INSTALLATIONS) or (
                kind in _INSTALLATION_LOCAL_ACCESS_KINDS
            ):
                raise FrameRefused("invalid_body", f"{kind} cannot travel between installations", at=f"/body/kinds/{index}")
        issued_at, expires_at = parse_timestamp(body.issued_at), parse_timestamp(body.expires_at)
        if expires_at <= issued_at:
            raise FrameRefused("invalid_body", "an agreement must end after it starts", at="/body/expires_at")
        raw_quotas = body.quotas
        quotas = (
            FederationQuotas(
                messages_per_hour=int(raw_quotas.messages_per_hour),
                max_queued_bytes=int(raw_quotas.max_queued_bytes),
                max_dead_letter_copies=int(raw_quotas.max_dead_letter_copies),
            )
            if raw_quotas is not MISSING and raw_quotas is not None
            else None
        )
        raw_peer_teams = body.peer_teams
        peer_teams = frozenset(raw_peer_teams) if raw_peer_teams is not MISSING and raw_peer_teams is not None else frozenset()
        contract_sha256 = None if body.contract_sha256 is MISSING else body.contract_sha256
        peer_endpoint = None if body.peer_endpoint is MISSING else body.peer_endpoint
        self._agreements[body.peer] = Agreement(
            agreement_id=body.agreement_id, peer=body.peer,
            authority_keys={key.key_id: _public_key(key.public_key, f"/body/authority_keys/{index}/public_key")
                            for index, key in enumerate(body.authority_keys)},
            teams=frozenset(body.teams), kinds=frozenset(body.kinds), issued_at=issued_at, expires_at=expires_at,
            contract_sha256=contract_sha256, quotas=quotas, peer_teams=peer_teams, peer_endpoint=peer_endpoint,
        )
        return str(body.peer)

    def _keep_team_link(self, document: State, body: Any, _signer: Optional[HostCertificate]) -> tuple[str, str]:
        if body.installation != self.installation:
            raise FrameRefused("wrong_issuer", "a team link names this installation", at="/body/installation")
        if body.from_team == body.to_team:
            raise FrameRefused("invalid_body", "a team link must connect two distinct teams", at="/body/to_team")
        self._expect_key(document, f"team_link.{body.from_team}.{body.to_team}")
        for index, kind in enumerate(body.kinds):
            spec = KINDS.get(kind)
            if (spec is not None and spec.delivery_class not in BETWEEN_INSTALLATIONS) or (
                kind in _INSTALLATION_LOCAL_ACCESS_KINDS
            ):
                raise FrameRefused("invalid_body", f"{kind} cannot travel between teams", at=f"/body/kinds/{index}")
        issued_at, expires_at = parse_timestamp(body.issued_at), parse_timestamp(body.expires_at)
        if expires_at <= issued_at:
            raise FrameRefused("invalid_body", "a team link must end after it starts", at="/body/expires_at")
        raw_quotas = body.quotas
        quotas = (
            FederationQuotas(
                messages_per_hour=int(raw_quotas.messages_per_hour),
                max_queued_bytes=int(raw_quotas.max_queued_bytes),
                max_dead_letter_copies=int(raw_quotas.max_dead_letter_copies),
            )
            if raw_quotas is not MISSING and raw_quotas is not None
            else None
        )
        key = (str(body.from_team), str(body.to_team))
        self._team_links[key] = TeamLink(
            link_id=body.link_id,
            from_team=str(body.from_team),
            to_team=str(body.to_team),
            kinds=frozenset(body.kinds),
            issued_at=issued_at,
            expires_at=expires_at,
            quotas=quotas,
        )
        return key
