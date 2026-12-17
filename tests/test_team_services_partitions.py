"""Deterministic unit tests for team services partition ownership, CR-2 lock, and four-step handovers (A1, A2, A4)."""

from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Mapping, Optional

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from nats.js.errors import KeyWrongLastSequenceError

from custom_messages.contracts.runtime_v1 import MANAGER_AGENT_TYPE
from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS, CONTRACT_SHA256, PROTOCOL
from custom_messages.wire.models import SessionsOpenReplyAdapter
from custom_messages.wire.partitions import OWNED, RELEASED, agent_partition, partition_owner_key
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.bootstrap import BootstrapBundle
from custom_transport.protocol1.host_keys import AuthorityKeys, HostKeys
from custom_transport.protocol1.identity import HostIdentity
from custom_transport.protocol1.nats_revocations_signal import write_nats_revocations_signal
from custom_transport.protocol1.state_records import StateRecords, StoredRecord, require_record_key, rising_sequence
from custom_transport.protocol1.trust_state import PersistentTrustStore
from team_services.partitions import (
    PARTITION_CREDENTIAL_TOO_LARGE_CODE,
    PARTITION_OWNER,
    PartitionService,
)
from team_services.sessions import PLACEMENT, SessionService, placement_key

INSTALLATION = "install_part_test"
TEAM = "team_alpha"
PARTITIONS = 8
DEFINITION_SHA = "DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0"


@dataclass
class _Entry:
    revision: int
    value: bytes


class _MemoryStateRecords:
    """In-memory signed state record store with real CAS revisions and real TrustStore verification."""

    def __init__(self, identity_fn: Any, trust: PersistentTrustStore) -> None:
        self._identity = identity_fn
        self._trust = trust
        self._buckets: dict[str, dict[str, _Entry]] = {}
        self._rev = 0
        self.before_put_hook: Optional[Any] = None
        self.before_keys_hook: Optional[Any] = None
        self.watched: list[tuple[str, str]] = []

    def _bucket_name(self, record: str) -> str:
        return StateRecords._bucket_name(record, team=TEAM)

    def _bucket(self, record: str) -> dict[str, _Entry]:
        return self._buckets.setdefault(self._bucket_name(record), {})

    def writer(self) -> HostIdentity:
        return self._identity()

    def signed(
        self,
        record: str,
        key: str,
        body: Mapping[str, Any],
        *,
        sequence: int,
        issued_at: datetime,
        expires_at: Optional[datetime] = None,
    ) -> dict[str, Any]:
        identity = self._identity()
        cert = identity.certificate
        doc: dict[str, Any] = {
            "record": record,
            "protocol": PROTOCOL,
            "key": key,
            "writer": {
                "type": "host",
                "installation": cert.installation,
                "runtime": cert.runtime,
                "membership_epoch": cert.membership_epoch,
                "key_id": identity.keys.key_id,
            },
            "sequence": sequence,
            "issued_at": format_timestamp(issued_at),
            "body": dict(body),
        }
        if expires_at is not None:
            doc["expires_at"] = format_timestamp(expires_at)
        return sign_state(doc, identity.keys.application_key)

    async def put(
        self,
        record: str,
        key: str,
        document: Mapping[str, Any],
        *,
        last_revision: Optional[int] = None,
    ) -> int:
        if self.before_put_hook is not None:
            await self.before_put_hook(record, key, document)
        bucket = self._bucket(record)
        existing = bucket.get(key)
        current_rev = 0 if existing is None else existing.revision
        if last_revision is not None and current_rev != last_revision:
            raise KeyWrongLastSequenceError(f"expected revision {last_revision}, got {current_rev}")
        self._rev += 1
        data = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        bucket[key] = _Entry(self._rev, data)
        return self._rev

    async def delete(self, record: str, key: str, *, last_revision: int) -> bool:
        bucket = self._bucket(record)
        existing = bucket.get(key)
        if existing is None or existing.revision != last_revision:
            return False
        del bucket[key]
        return True

    async def raw(self, record: str, key: str) -> Optional[tuple[int, bytes]]:
        entry = self._bucket(record).get(key)
        return None if entry is None else (entry.revision, entry.value)

    async def revision(self, record: str, key: str) -> int:
        entry = self._bucket(record).get(key)
        return 0 if entry is None else entry.revision

    async def keys(self, record: str, prefix: str, *, team: Optional[str] = None) -> list[str]:
        if self.before_keys_hook is not None:
            await self.before_keys_hook(record, prefix)
        return sorted(k for k in self._bucket(record) if k.startswith(prefix))

    async def read_report(self, record: str, key: str, *, now: datetime, held: Optional[tuple[int, str]] = None) -> Optional[StoredRecord]:
        entry = self._bucket(record).get(key)
        if entry is None:
            return None
        verified = self._trust.store.verify(entry.value, record=record, now=now, held=held)
        require_record_key(verified, key)
        return StoredRecord(entry.revision, verified)

    async def take_trust_record(self, record: str, key: str, *, now: datetime) -> bool:
        entry = self._bucket(record).get(key)
        if entry is None:
            return False
        doc = json.loads(entry.value)
        if doc.get("key") != key:
            raise FrameRefused("invalid_body", "stored under another key", at="/key")
        return self._trust.add(entry.value, now=now)

    async def watch(self, record: str, keys: str = ">", *, team: Optional[str] = None,
                    caught_up: Optional[asyncio.Event] = None) -> AsyncIterator[tuple[str, Optional[bytes]]]:
        self.watched.append((record, keys))
        if caught_up is not None:
            caught_up.set()
        if False:
            yield ("", None)


class _ClusterFixture:
    """Real cryptographic cluster fixture (authority, team_services, and host identities) over in-memory KV."""

    def __init__(self, tmp_path: Path, *, partitions: int = PARTITIONS) -> None:
        self.now = datetime(2026, 11, 24, 10, 0, tzinfo=timezone.utc)
        self.partitions = partitions
        self.auth_priv = Ed25519PrivateKey.generate()
        self.auth_pub = b64url(self.auth_priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
        self.auth_key_id = "auth-key-1"
        self.authority_keys = AuthorityKeys(INSTALLATION, self.auth_key_id, self.auth_priv)
        self.nats_revocations_path = tmp_path / "trust" / "nats-revocations.json"
        self._nats_revocations_signal_seq = 0
        self._confirmed_nats_revocations: dict[str, int] = {}
        bundle = BootstrapBundle(INSTALLATION, ((self.auth_key_id, self.auth_pub),), partitions=partitions)
        self.trust = PersistentTrustStore.open(bundle, tmp_path / "trust", self.now)
        self.host_keys: dict[str, HostKeys] = {}
        self.host_epochs: dict[str, int] = {}
        self.host_certs: dict[str, dict[str, Any]] = {}
        self.liveness_seq: dict[str, int] = {}
        self.revocation_seq = 0
        self.revocation_epoch = 0
        self.revoked_entries: list[dict[str, Any]] = []

        self.ts_identity: Optional[HostIdentity] = None
        self.records = _MemoryStateRecords(lambda: self.ts_identity, self.trust)
        self._publish_revocations()
        self.ts_identity = self.issue_host(
            "team-services",
            roles=("team_services",),
            agent_types=(),
            session_limit=0,
        )

    def clock(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now += timedelta(seconds=seconds)
        return self.now

    def confirm_nats_revocation(
        self,
        *nats_keys: str,
        supports_instant_revocation: bool = True,
    ) -> None:
        """Sign and write ``nats-revocations.json`` with ``nats_keys`` confirmed revoked."""

        for key in nats_keys:
            self._confirmed_nats_revocations[key] = max(
                self._confirmed_nats_revocations.get(key, 0),
                int(self.now.timestamp()) + 86400,
            )
        self._nats_revocations_signal_seq = rising_sequence(self._nats_revocations_signal_seq, self.now)
        write_nats_revocations_signal(
            self.nats_revocations_path,
            self.authority_keys,
            sequence=self._nats_revocations_signal_seq,
            supports_instant_revocation=supports_instant_revocation,
            confirmed_revocations=self._confirmed_nats_revocations,
            now=self.now,
        )

    def _publish_revocations(self, *, add_to_trust: bool = True) -> None:
        self.revocation_seq += 1
        self.revocation_epoch += 1
        key = f"revocations.{INSTALLATION}"
        doc = sign_state(
            {
                "record": "revocations",
                "protocol": PROTOCOL,
                "key": key,
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": self.auth_key_id},
                "sequence": self.revocation_seq,
                "issued_at": format_timestamp(self.now),
                "expires_at": format_timestamp(self.now + timedelta(hours=24)),
                "body": {
                    "installation": INSTALLATION,
                    "revocation_epoch": self.revocation_epoch,
                    "expires_at": format_timestamp(self.now + timedelta(hours=24)),
                    "entries": list(self.revoked_entries),
                },
            },
            self.auth_priv,
        )
        raw = json.dumps(doc).encode()
        if add_to_trust:
            self.trust.add(raw, now=self.now)
        self.records._bucket("revocations")[key] = _Entry(self.revocation_seq, raw)

    def revoke_host(self, runtime: str, *, add_to_trust: bool = True) -> None:
        cert_doc = self.host_certs[runtime]
        body = cert_doc["body"]
        self.revoked_entries.append(
            {
                "certificate_id": body["certificate_id"],
                "runtime": runtime,
                "key_id": body["application_key"]["key_id"],
                "membership_epoch": body["membership_epoch"],
                "revoked_at": format_timestamp(self.now),
                "key_expires_at": body["expires_at"],
                "reason": "decommissioned",
            }
        )
        self._publish_revocations(add_to_trust=add_to_trust)

    def issue_host(
        self,
        runtime: str,
        *,
        roles: tuple[str, ...] = ("worker_host",),
        teams: tuple[str, ...] = (TEAM,),
        agent_types: tuple[str, ...] = ("researcher",),
        session_limit: int = 8,
        connection_class: str = "connected",
        new_nats_key: bool = False,
        cert_lifetime_days: int = 30,
        issued_at_offset_seconds: float = 0.0,
        add_to_trust: bool = True,
    ) -> HostIdentity:
        if runtime not in self.host_keys:
            app_priv = Ed25519PrivateKey.generate()
            self.host_keys[runtime] = HostKeys(
                runtime=runtime,
                key_id=f"key-{runtime}",
                application_key=app_priv,
                nats_seed=secrets.token_bytes(32),
            )
        elif new_nats_key:
            old = self.host_keys[runtime]
            self.host_keys[runtime] = HostKeys(
                runtime=runtime,
                key_id=old.key_id,
                application_key=old.application_key,
                nats_seed=secrets.token_bytes(32),
            )
        keys = self.host_keys[runtime]
        epoch = self.host_epochs.get(runtime, 0) + 1
        self.host_epochs[runtime] = epoch
        prev = self.host_certs.get(runtime)
        cert_id = f"cert.{runtime}.{epoch}"
        issued = self.now + timedelta(seconds=issued_at_offset_seconds)
        expires = issued + timedelta(days=cert_lifetime_days)
        body: dict[str, Any] = {
            "certificate_id": cert_id,
            "installation": INSTALLATION,
            "runtime": runtime,
            "membership_epoch": epoch,
            "revocation_epoch": self.revocation_epoch,
            "teams": list(teams),
            "roles": list(roles),
            "agent_types": list(agent_types),
            "session_limit": session_limit,
            "connection_class": connection_class,
            "protocol": PROTOCOL,
            "deployment": "local",
            "application_key": {
                "key_id": keys.key_id,
                "public_key": keys.public_key_text,
            },
            "nats_public_key": keys.nats_public_key,
            "profile_sha256": DEFINITION_SHA,
            "issued_at": format_timestamp(issued),
            "expires_at": format_timestamp(expires),
        }
        if prev is not None:
            body["replaces"] = prev["body"]["certificate_id"]
        key = f"host.{INSTALLATION}.{runtime}.{epoch}"
        doc = sign_state(
            {
                "record": "certificate",
                "protocol": PROTOCOL,
                "key": key,
                "writer": {"type": "authority", "installation": INSTALLATION, "key_id": self.auth_key_id},
                "sequence": epoch,
                "issued_at": format_timestamp(issued),
                "expires_at": format_timestamp(expires),
                "body": body,
            },
            self.auth_priv,
        )
        raw = json.dumps(doc).encode()
        if add_to_trust:
            self.trust.add(raw, now=self.now)
        self.records._bucket("certificate")[key] = _Entry(epoch, raw)
        self.host_certs[runtime] = doc
        cert = self.trust.store.host_certificate(INSTALLATION, runtime, epoch)
        if not add_to_trust:
            # Verify against a throwaway check only when not adding to the service trust store.
            return HostIdentity(keys, cert)  # type: ignore[arg-type]
        assert cert is not None
        ident = HostIdentity(keys, cert)
        if runtime == "team-services":
            self.ts_identity = ident
        return ident

    def write_liveness(
        self,
        runtime: str,
        *,
        state: str = "accepting",
        components: list[dict[str, str]] = (),  # type: ignore[assignment]
        contract_sha256: str = CONTRACT_SHA256,
        ttl_seconds: int = 30,
    ) -> None:
        epoch = self.host_epochs[runtime]
        cert = self.trust.store.host_certificate(INSTALLATION, runtime, epoch)
        assert cert is not None
        held = self.trust.store.held_record("certificate", f"host.{INSTALLATION}.{runtime}.{epoch}")
        assert held is not None
        keys = self.host_keys[runtime]
        seq = self.liveness_seq.get(runtime, 0) + 1
        self.liveness_seq[runtime] = seq
        body: dict[str, Any] = {
            "runtime": runtime,
            "certificate": {
                "certificate_id": cert.certificate_id,
                "membership_epoch": cert.membership_epoch,
                "sha256": held[1],
            },
            "session_limit": cert.session_limit,
            "sessions_active": 0,
            "protocol": PROTOCOL,
            "contract_sha256": contract_sha256,
            "state": state,
            "health": "healthy" if not components else "degraded",
            "components": list(components),
            "placement_labels": [],
            "outbox_depth": 0,
            "revocation_epoch_seen": cert.revocation_epoch,
            "started_at": format_timestamp(self.now),
            "heartbeat_at": format_timestamp(self.now),
        }
        doc = sign_state(
            {
                "record": "host",
                "protocol": PROTOCOL,
                "key": runtime,
                "writer": {
                    "type": "host",
                    "installation": INSTALLATION,
                    "runtime": runtime,
                    "membership_epoch": cert.membership_epoch,
                    "key_id": keys.key_id,
                },
                "sequence": seq,
                "issued_at": format_timestamp(self.now),
                "expires_at": format_timestamp(self.now + timedelta(seconds=ttl_seconds)),
                "body": body,
            },
            keys.application_key,
        )
        self.records._rev += 1
        self.records._bucket("host")[runtime] = _Entry(self.records._rev, json.dumps(doc).encode())

    def remove_liveness(self, runtime: str) -> None:
        self.records._bucket("host").pop(runtime, None)

    def make_services(
        self,
        *,
        credentials_enforced: bool = False,
        credential_lifetime_seconds: int = 3600,
        handover_seconds: int = 600,
        instant_revocation: bool = False,
        cut_off_grace_seconds: float = 30.0,
        reconcile_interval_seconds: float = 5.0,
        initial_spread_settle_seconds: float = 0.0,
        initial_spread_max_wait_seconds: float = 0.0,
        empty_rebalance_grace_seconds: float = 0.0,
        max_credential_bytes: Optional[int] = None,
        wire_ensure_partitions: bool = False,
    ) -> tuple[SessionService, PartitionService]:
        if instant_revocation and not self.nats_revocations_path.exists():
            self.confirm_nats_revocation(supports_instant_revocation=True)
        elif not instant_revocation and credentials_enforced and not self.nats_revocations_path.exists():
            self.confirm_nats_revocation(supports_instant_revocation=False)
        sessions = SessionService(self.records, self.trust, INSTALLATION, self.clock)  # type: ignore[arg-type]
        partitions = PartitionService(
            self.records,  # type: ignore[arg-type]
            self.trust,
            INSTALLATION,
            TEAM,
            sessions._changing,
            self.clock,
            credentials_enforced=credentials_enforced,
            credential_lifetime_seconds=credential_lifetime_seconds,
            handover_seconds=handover_seconds,
            nats_revocations_path=self.nats_revocations_path if credentials_enforced else None,
            cut_off_grace_seconds=cut_off_grace_seconds,
            reconcile_interval_seconds=reconcile_interval_seconds,
            initial_spread_settle_seconds=initial_spread_settle_seconds,
            initial_spread_max_wait_seconds=initial_spread_max_wait_seconds,
            empty_rebalance_grace_seconds=empty_rebalance_grace_seconds,
            max_credential_bytes=max_credential_bytes,
            held_partition_owners=sessions.held_partition_owners,
        )
        if wire_ensure_partitions:
            sessions.ensure_partitions = partitions.ensure_unowned_assigned
        return sessions, partitions

    def open_frame(self, runtime: str, agent: str, agent_type: str = "researcher") -> Any:
        from tests.team_services_support import make_test_verified_frame

        cert = self.trust.store.host_certificate(INSTALLATION, runtime, self.host_epochs[runtime])
        assert cert is not None
        return make_test_verified_frame(
            "sessions.open",
            {"request_id": f"open-{agent}", "agent": agent, "agent_type": agent_type, "definition_sha256": DEFINITION_SHA},
            certificate=cert,
            frame=SimpleNamespace(kind="sessions.open", issuer=SimpleNamespace(team=TEAM, runtime=runtime)),
        )

    def close_frame(self, runtime: str, session_id: str, reason: str = "handed_over") -> Any:
        from tests.team_services_support import make_test_verified_frame

        cert = self.trust.store.host_certificate(INSTALLATION, runtime, self.host_epochs[runtime])
        assert cert is not None
        return make_test_verified_frame(
            "sessions.close",
            {"request_id": f"close-{session_id}", "session": session_id, "reason": reason},
            certificate=cert,
            frame=SimpleNamespace(kind="sessions.close", issuer=SimpleNamespace(team=TEAM, runtime=runtime)),
        )

    def agent_in_partition(self, target_partition: int, prefix: str = "ag") -> str:
        for idx in range(5000):
            candidate = f"{prefix}-{idx}"
            if agent_partition(TEAM, candidate, self.partitions) == target_partition:
                return candidate
        raise AssertionError(f"could not find agent id in partition {target_partition}")

    async def owners(self) -> dict[int, tuple[str, str]]:
        """Map partition -> (state, host) for verified records in UA1_PLACEMENT."""

        result: dict[int, tuple[str, str]] = {}
        for p in range(self.partitions):
            key = partition_owner_key(TEAM, p, self.partitions)
            stored = await self.records.read_report(PARTITION_OWNER, key, now=self.now)
            if stored is not None:
                result[p] = (str(stored.record.body.state), str(stored.record.body.host))
        return result


@pytest.mark.asyncio
async def test_balanced_initial_assignment_ignores_non_owning_roles_and_persists_across_renewals(tmp_path: Path) -> None:
    """A1: assigns 0..N-1 balanced across live lead/worker hosts, ignores gateways, persists across renewals."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("lead-host", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE, "researcher"))
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("gateway", roles=("gateway",), agent_types=(), session_limit=0)
    cluster.write_liveness("lead-host")
    cluster.write_liveness("worker-1")
    cluster.write_liveness("gateway")

    _sessions, partitions = cluster.make_services()
    await partitions.reconcile()

    owners = await cluster.owners()
    assert set(owners) == set(range(PARTITIONS))
    assert all(state == OWNED for state, _host in owners.values())
    assert sum(1 for _s, h in owners.values() if h == "lead-host") == PARTITIONS // 2
    assert sum(1 for _s, h in owners.values() if h == "worker-1") == PARTITIONS // 2
    assert all(h != "gateway" for _s, h in owners.values())

    # Renewing worker-1 to a higher membership epoch keeps its exact partitions without moving them.
    before = dict(owners)
    cluster.advance(10)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("lead-host")
    cluster.write_liveness("worker-1")
    await partitions.reconcile()
    assert await cluster.owners() == before


@pytest.mark.asyncio
async def test_credential_fit_check_limits_partitions_assigned_to_host(tmp_path: Path) -> None:
    """A1: PartitionService verifies credential fit via fits_credential_limit before writing owned."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-tight", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-tight")

    # Compute exact credential size with 2 partitions so a 3rd partition would not fit.
    from custom_messages.wire.permissions import HostPlacement
    from custom_transport.protocol1.nats_jwt import user_credential_bytes

    cert = cluster.trust.store.host_certificate(INSTALLATION, "worker-tight", 1)
    assert cert is not None
    size_for_2 = user_credential_bytes(
        ("worker_host",),
        HostPlacement(
            runtime="worker-tight",
            teams=(TEAM,),
            partitions={TEAM: (0, 1)},
            pools={TEAM: ("researcher",)},
            installation=INSTALLATION,
        ),
        partition_count=PARTITIONS,
    )
    _sessions, partitions = cluster.make_services(max_credential_bytes=size_for_2)
    await partitions.reconcile()

    owners = await cluster.owners()
    # Exactly 2 partitions fit; the remaining 6 stay unowned rather than exceeding the credential limit.
    assert len(owners) == 2
    assert all(state == OWNED and host == "worker-tight" for state, host in owners.values())


@pytest.mark.asyncio
async def test_rebalancing_moves_only_empty_partitions_and_never_silently_moves_occupied_ones(tmp_path: Path) -> None:
    """A1: newly joined host gets empty partitions balanced; partitions holding placed agents never move silently."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), session_limit=16)
    cluster.write_liveness("worker-1")

    sessions, partitions = cluster.make_services()
    await partitions.reconcile()
    assert all(h == "worker-1" for _s, h in (await cluster.owners()).values())

    # Place an agent in partitions 0..5 (leaving only 6 and 7 empty).
    for p in range(6):
        agent_id = cluster.agent_in_partition(p, prefix=f"res{p}")
        reply = await sessions.open(cluster.open_frame("worker-1", agent_id))
        assert reply["outcome"] == "ok"

    # Second host joins. Only empty partitions (6 and 7) may be rebalanced; 0..5 stay on worker-1.
    cluster.advance(5)
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",), session_limit=16)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()

    owners = await cluster.owners()
    for p in range(6):
        assert owners[p] == (OWNED, "worker-1")
    assert owners[6] == (OWNED, "worker-2")
    assert owners[7] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_shared_lock_serializes_concurrent_release_and_sessions_open_cr2(tmp_path: Path) -> None:
    """A2 / CR-2: PartitionService.release_partition and SessionService.open share the exact same lock."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    sessions, partitions = cluster.make_services(credentials_enforced=True)
    await partitions.reconcile()
    owners = await cluster.owners()
    p_w1 = next(p for p, (_s, h) in owners.items() if h == "worker-1")
    agent_id = cluster.agent_in_partition(p_w1)

    release_writing = asyncio.Event()
    allow_finish = asyncio.Event()

    async def pause_on_release(record: str, key: str, document: Mapping[str, Any]) -> None:
        if record == PARTITION_OWNER and document["body"]["state"] == RELEASED:
            release_writing.set()
            await allow_finish.wait()

    cluster.records.before_put_hook = pause_on_release
    release_task = asyncio.create_task(partitions.release_partition(p_w1, reason="operator", target_host="worker-2"))
    await release_writing.wait()

    # sessions.open starts while release_partition holds the shared lock mid-write.
    open_task = asyncio.create_task(sessions.open(cluster.open_frame("worker-1", agent_id)))
    await asyncio.sleep(0.02)
    assert not open_task.done()

    allow_finish.set()
    assert await release_task is True
    reply = await open_task
    SessionsOpenReplyAdapter.validate_python(reply)
    assert reply["outcome"] == "partition_not_owned"
    assert reply["partition"] == p_w1
    # Placement must not exist in UA1_PLACEMENT.
    assert await cluster.records.raw(PLACEMENT, placement_key(TEAM, agent_id)) is None


@pytest.mark.asyncio
async def test_four_step_connected_handover_with_instant_revocation_and_group_move(tmp_path: Path) -> None:
    """A4: connected handover enforces no overlapping release, waits for step-3 new NATS key + revocation, moves agents as a group."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("lead-1", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE, "researcher"))
    cluster.issue_host("lead-2", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE, "researcher"))
    cluster.write_liveness("lead-1")
    cluster.write_liveness("lead-2")

    sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=3600,
        instant_revocation=True,
    )
    await partitions.reconcile()
    owners = await cluster.owners()
    lead1_parts = sorted(p for p, (_s, h) in owners.items() if h == "lead-1")
    p_move, p_second = lead1_parts[0], lead1_parts[1]

    # Place BOTH a lead agent and a worker agent in p_move on lead-1.
    lead_agent = cluster.agent_in_partition(p_move, prefix="lead")
    worker_agent = cluster.agent_in_partition(p_move, prefix="wrk")
    lead_open = await sessions.open(cluster.open_frame("lead-1", lead_agent, MANAGER_AGENT_TYPE))
    worker_open = await sessions.open(cluster.open_frame("lead-1", worker_agent, "researcher"))
    assert lead_open["outcome"] == "ok" and worker_open["outcome"] == "ok"
    old_nats_key = cluster.host_keys["lead-1"].nats_public_key

    # Step 1: release p_move; overlapping release on lead-1 must be refused.
    assert await partitions.release_partition(p_move, reason="operator", target_host="lead-2") is True
    assert await partitions.release_partition(p_second, reason="operator", target_host="lead-2") is False
    assert (await cluster.owners())[p_move] == (RELEASED, "lead-1")

    # Before step 3 renewal, reconcile keeps p_move in released state.
    cluster.advance(5)
    cluster.write_liveness("lead-1")
    cluster.write_liveness("lead-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (RELEASED, "lead-1")

    # Step 2: lead-1 closes worker session as handed_over (leave lead session open to verify step 4 ends it too).
    closed_w = await sessions.close(cluster.close_frame("lead-1", worker_open["session"]["body"]["session"], "handed_over"))
    assert closed_w["outcome"] == "ok"

    # Step 3: lead-1 renews with a new NATS key, but revocation not confirmed yet -> still waiting!
    cluster.advance(5)
    cluster.issue_host("lead-1", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE, "researcher"), new_nats_key=True)
    cluster.write_liveness("lead-1")
    cluster.write_liveness("lead-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (RELEASED, "lead-1")

    # Authority confirms revocation of old_nats_key -> Step 4 proceeds immediately!
    cluster.confirm_nats_revocation(old_nats_key)
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (OWNED, "lead-2")

    # Both agents in p_move moved as a group to lead-2 with handed_over=True so orphan cleanup preserves them.
    for ag in (lead_agent, worker_agent):
        pl = await cluster.records.read_report(PLACEMENT, placement_key(TEAM, ag), now=cluster.now)
        assert pl is not None
        assert pl.record.body.host == "lead-2"
        assert pl.record.body.previous_host == "lead-1"
        assert pl.record.body.handed_over is True

    # Running SessionService.maintain must NOT delete the moved placements as orphans!
    await sessions.maintain(TEAM)
    assert await cluster.records.read_report(PLACEMENT, placement_key(TEAM, worker_agent), now=cluster.now) is not None

    # And lead-2 can immediately open the moved lead agent's session (old lead session on lead-1 was ended in step 4)!
    reopened_lead = await sessions.open(cluster.open_frame("lead-2", lead_agent, MANAGER_AGENT_TYPE))
    assert reopened_lead["outcome"] == "ok"
    assert reopened_lead["session"]["body"]["agent_role"] == "lead"


@pytest.mark.asyncio
async def test_external_server_lifetime_wait_fallback_waits_for_lifetime_plus_clock_skew(tmp_path: Path) -> None:
    """A4 / A7: without instant revocation, step 4 waits credential_lifetime_seconds + CLOCK_SKEW_SECONDS after step 3."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    lifetime = 120
    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=lifetime,
        instant_revocation=False,  # external server: no operator revocation
    )
    await partitions.reconcile()
    p_move = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    assert await partitions.release_partition(p_move, reason="operator", target_host="worker-2") is True

    # Step 3 renewal with new NATS key at t0 + 10s.
    cluster.advance(10)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (RELEASED, "worker-1")

    # 1 second before lifetime + CLOCK_SKEW_SECONDS -> still released!
    cluster.advance(lifetime + CLOCK_SKEW_SECONDS - 1)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (RELEASED, "worker-1")

    # At lifetime + CLOCK_SKEW_SECONDS -> reassigned to worker-2!
    cluster.advance(1)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_shared_login_handover_waits_for_handed_over_or_deadline_and_recovers_after_restart(tmp_path: Path) -> None:
    """A4: under shared NATS login, step 4 waits for handed_over closes (or handover_seconds) and survives restart."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    sessions, partitions = cluster.make_services(credentials_enforced=False, handover_seconds=60)
    await partitions.reconcile()
    p_move = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    ag = cluster.agent_in_partition(p_move)
    opened = await sessions.open(cluster.open_frame("worker-1", ag))
    assert opened["outcome"] == "ok"

    assert await partitions.release_partition(p_move, reason="operator", target_host="worker-2") is True
    # Still not handed over -> stays released.
    cluster.advance(10)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (RELEASED, "worker-1")

    # Simulate team services restart (brand new PartitionService with empty in-memory _planned_targets).
    _sessions2, partitions_restarted = cluster.make_services(credentials_enforced=False, handover_seconds=60)
    # After handover_seconds elapses (even without handed_over close), restarted service finishes step 4!
    cluster.advance(50)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions_restarted.reconcile()
    assert (await cluster.owners())[p_move] == (OWNED, "worker-2")
    pl = await cluster.records.read_report(PLACEMENT, placement_key(TEAM, ag), now=cluster.now)
    assert pl is not None and pl.record.body.host == "worker-2"


@pytest.mark.asyncio
async def test_cut_off_and_retired_hosts_release_all_partitions_while_intermittent_stays_owned(tmp_path: Path) -> None:
    """A4: cut-off connected hosts and retired hosts release all partitions at once; intermittent hosts do not."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-conn", roles=("worker_host",), agent_types=("researcher",), connection_class="connected")
    cluster.issue_host("worker-edge", roles=("worker_host",), agent_types=("researcher",), connection_class="intermittent")
    cluster.issue_host("worker-live", roles=("worker_host",), agent_types=("researcher",), connection_class="connected")
    cluster.write_liveness("worker-conn")
    cluster.write_liveness("worker-edge")
    cluster.write_liveness("worker-live")

    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        instant_revocation=True,
    )
    await partitions.reconcile()
    initial = await cluster.owners()
    conn_parts = sorted(p for p, (_s, h) in initial.items() if h == "worker-conn")
    edge_parts = sorted(p for p, (_s, h) in initial.items() if h == "worker-edge")
    assert len(conn_parts) >= 2 and len(edge_parts) >= 2
    conn_k1 = cluster.host_keys["worker-conn"].nats_public_key

    # Both worker-conn and worker-edge go offline (liveness expires past TTL + clock skew).
    cluster.remove_liveness("worker-conn")
    cluster.remove_liveness("worker-edge")
    cluster.advance(30 + CLOCK_SKEW_SECONDS + 2)
    cluster.write_liveness("worker-live")
    await partitions.reconcile()

    after_drop = await cluster.owners()
    # worker-conn (connected) had ALL its partitions released at once!
    for p in conn_parts:
        assert after_drop[p] == (RELEASED, "worker-conn")
    # worker-edge (intermittent) kept ALL its partitions owned!
    for p in edge_parts:
        assert after_drop[p] == (OWNED, "worker-edge")

    # Fast recovery: worker-conn's old key K1 is revoked AND worker-conn immediately rejoins with fresh K2
    # within 2 seconds (< CLOCK_SKEW_SECONDS). Step 4 must NOT stall waiting for K2!
    cluster.confirm_nats_revocation(conn_k1)
    cluster.advance(2)
    cluster.issue_host("worker-conn", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.write_liveness("worker-live")
    await partitions.reconcile()
    after_revoke = await cluster.owners()
    for p in conn_parts:
        assert after_revoke[p] == (OWNED, "worker-live")

    # Retiring worker-edge (revoking its certificate) releases ALL its partitions immediately even though intermittent.
    cluster.revoke_host("worker-edge")
    cluster.advance(1)
    cluster.write_liveness("worker-live")
    await partitions.reconcile()
    after_retire = await cluster.owners()
    for p in edge_parts:
        assert after_retire[p] == (RELEASED, "worker-edge")


@pytest.mark.asyncio
async def test_credential_too_large_refusal_recovery_reassigns_or_leaves_unowned(tmp_path: Path) -> None:
    """A4 / CR-4: host reporting partition-<p> credential_too_large triggers reassignment (preferring previous_host) or unowned."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    p_w1 = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")

    # Move p_w1 to worker-2 so previous_host is worker-1.
    assert await partitions.release_partition(p_w1, reason="operator", target_host="worker-2") is True
    await partitions.reconcile()
    assert (await cluster.owners())[p_w1] == (OWNED, "worker-2")

    # worker-2 reports unhealthy partition-<p_w1> with code=partition_credential_too_large.
    cluster.advance(2)
    cluster.write_liveness("worker-1")
    cluster.write_liveness(
        "worker-2",
        components=[
            {
                "component": f"partition-{p_w1}",
                "state": "unhealthy",
                "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE,
            }
        ],
    )
    await partitions.reconcile()
    # Recovered back to previous_host (worker-1)!
    assert (await cluster.owners())[p_w1] == (OWNED, "worker-1")

    # Now BOTH hosts report refusing p_w1 -> no host can fit it, so team services leave p_w1 unowned!
    cluster.advance(2)
    refuse = [{"component": f"partition-{p_w1}", "state": "unhealthy", "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE}]
    cluster.write_liveness("worker-1", components=refuse)
    cluster.write_liveness("worker-2", components=refuse)
    await partitions.reconcile()
    assert p_w1 not in await cluster.owners()


@pytest.mark.asyncio
async def test_draining_and_other_contract_host_releases_partitions_and_maintain_resigns_records(
    tmp_path: Path, prerelease_protocol,
) -> None:
    """A4 / README: draining or other-contract host gives up partitions; maintain re-signs under renewed team_services cert."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    w1_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    assert w1_parts

    # worker-1 switches to another contract -> team services drain its partitions to worker-2.
    cluster.advance(2)
    cluster.write_liveness("worker-1", contract_sha256="f" * 64)
    cluster.write_liveness("worker-2")
    for _ in range(len(w1_parts) + 1):
        await partitions.reconcile()
    assert all(h == "worker-2" for _s, h in (await cluster.owners()).values())

    # Team services renew their certificate to epoch 2 -> maintain() re-signs every partition_owner under epoch 2.
    cluster.advance(10)
    cluster.issue_host("team-services", roles=("team_services",), agent_types=(), session_limit=0)
    await partitions.maintain()
    for p in range(PARTITIONS):
        rec = await cluster.records.read_report(PARTITION_OWNER, partition_owner_key(TEAM, p, PARTITIONS), now=cluster.now)
        assert rec is not None and rec.record.signer is not None
        assert rec.record.signer.membership_epoch == 2


@pytest.mark.asyncio
async def test_stranded_placements_after_step4_crash_or_cas_failure_reconcile_on_next_pass(tmp_path: Path) -> None:
    """C18: a crash or placement CAS failure after writing owned never permanently strands agents on old_host."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("lead-1", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE, "researcher"))
    cluster.issue_host("lead-2", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE, "researcher"))
    cluster.write_liveness("lead-1")
    cluster.write_liveness("lead-2")

    sessions, partitions = cluster.make_services(credentials_enforced=False, handover_seconds=30)
    await partitions.reconcile()
    p_move = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "lead-1")

    lead_agent = cluster.agent_in_partition(p_move, prefix="lead")
    worker_agent = cluster.agent_in_partition(p_move, prefix="wrk")
    lead_open = await sessions.open(cluster.open_frame("lead-1", lead_agent, MANAGER_AGENT_TYPE))
    worker_open = await sessions.open(cluster.open_frame("lead-1", worker_agent, "researcher"))
    assert lead_open["outcome"] == "ok" and worker_open["outcome"] == "ok"

    assert await partitions.release_partition(p_move, reason="operator", target_host="lead-2") is True
    cluster.advance(31)
    cluster.write_liveness("lead-1")
    cluster.write_liveness("lead-2")

    # Simulate crash right after writing partition_owner=owned for lead-2, before moving any placement.
    async def fail_on_placement_move(record: str, key: str, document: Mapping[str, Any]) -> None:
        if record == PLACEMENT and document["body"]["host"] == "lead-2":
            raise RuntimeError("simulated crash mid step-4 group move")

    cluster.records.before_put_hook = fail_on_placement_move
    with pytest.raises(RuntimeError, match="simulated crash"):
        await partitions.reconcile()
    cluster.records.before_put_hook = None

    # Partition is owned by lead-2 while both agents are still stranded on lead-1.
    assert (await cluster.owners())[p_move] == (OWNED, "lead-2")
    for ag in (lead_agent, worker_agent):
        pl = await cluster.records.read_report(PLACEMENT, placement_key(TEAM, ag), now=cluster.now)
        assert pl is not None and pl.record.body.host == "lead-1"

    # Now also inject a CAS conflict on the first placement move in a restarted PartitionService.
    first_cas_failed = False

    async def cas_conflict_once(record: str, key: str, document: Mapping[str, Any]) -> None:
        nonlocal first_cas_failed
        if record == PLACEMENT and document["body"]["host"] == "lead-2" and not first_cas_failed:
            first_cas_failed = True
            raise KeyWrongLastSequenceError("simulated placement CAS conflict")

    cluster.records.before_put_hook = cas_conflict_once
    _sessions2, partitions_restarted = cluster.make_services(credentials_enforced=False, handover_seconds=30)
    await partitions_restarted.reconcile()
    cluster.records.before_put_hook = None
    assert first_cas_failed

    # One agent moved, the conflicted one is still stranded; next reconcile moves the remaining agent too.
    await partitions_restarted.reconcile()
    for ag in (lead_agent, worker_agent):
        pl = await cluster.records.read_report(PLACEMENT, placement_key(TEAM, ag), now=cluster.now)
        assert pl is not None
        assert pl.record.body.host == "lead-2"
        assert pl.record.body.previous_host == "lead-1"
        assert pl.record.body.handed_over is True

    # Lead session on lead-1 was ended, so lead-2 can immediately reopen the team lead.
    reopened = await sessions.open(cluster.open_frame("lead-2", lead_agent, MANAGER_AGENT_TYPE))
    assert reopened["outcome"] == "ok"
    assert reopened["session"]["body"]["agent_role"] == "lead"


@pytest.mark.asyncio
async def test_maintain_resigning_released_record_preserves_handover_and_lifetime_timers(tmp_path: Path) -> None:
    """C19 (1): maintain() re-signing a released record must not shift deadlines or sweep step-3 renewal into old_certs."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    lifetime = 120
    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=lifetime,
        handover_seconds=600,
        instant_revocation=False,
    )
    await partitions.reconcile()
    p_move = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    assert await partitions.release_partition(p_move, reason="operator", target_host="worker-2") is True

    # Step 3 completes at t0 + 10s.
    cluster.advance(10)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (RELEASED, "worker-1")

    # Team services renew at t0 + 50s and maintain() re-signs the released record with document.issued_at = t0 + 50s.
    cluster.advance(40)
    cluster.issue_host("team-services", roles=("team_services",), agent_types=(), session_limit=0)
    await partitions.maintain()

    # Advance to t0 + 10s + lifetime + CLOCK_SKEW_SECONDS: step 4 completes cleanly (not delayed or escalated to host_lost).
    cluster.advance(lifetime + CLOCK_SKEW_SECONDS - 40)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p_move] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_clock_skew_pre_release_renewal_cannot_satisfy_step3_and_certs_listing_fails_closed(tmp_path: Path) -> None:
    """C19 (2, 3): authority clock skew cannot let a pre-release cert satisfy step 3, and UA1_CERTS listing fails closed."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), cert_lifetime_days=1)
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",), cert_lifetime_days=30)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=3600,
        instant_revocation=True,
    )
    await partitions.reconcile()
    w1_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    p1, p2 = w1_parts[0], w1_parts[1]
    k1 = cluster.host_keys["worker-1"].nats_public_key

    # Hand over p1: worker-1 renews to epoch 2 (K2) with authority clock 3s ahead of team services (within CLOCK_SKEW_SECONDS).
    assert await partitions.release_partition(p1, reason="operator", target_host="worker-2") is True
    cluster.issue_host(
        "worker-1",
        roles=("worker_host",),
        agent_types=("researcher",),
        new_nats_key=True,
        cert_lifetime_days=30,
        issued_at_offset_seconds=3.0,
    )
    k2 = cluster.host_keys["worker-1"].nats_public_key
    cluster.confirm_nats_revocation(k1)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p1] == (OWNED, "worker-2")
    # p2 still carries host_epoch=1 from initial assignment while worker-1's active cert is epoch 2 (K2, issued_at > now).
    assert (await cluster.owners())[p2] == (OWNED, "worker-1")

    # Release p2 while K2 is still live and unrevoked (and issued_at is 10s ahead of team services' clock).
    assert await partitions.release_partition(p2, reason="operator", target_host="worker-2") is True
    await partitions.reconcile()
    assert (await cluster.owners())[p2] == (RELEASED, "worker-1")

    # Simulate UA1_CERTS listing error: must fail closed (raise) rather than fall back to a partial cache.
    async def fail_cert_keys(record: str, prefix: str) -> None:
        if record == "certificate":
            raise RuntimeError("NATS UA1_CERTS listing timed out")

    cluster.records.before_keys_hook = fail_cert_keys
    with pytest.raises(RuntimeError, match="UA1_CERTS listing timed out"):
        await partitions.reconcile()
    cluster.records.before_keys_hook = None
    assert (await cluster.owners())[p2] == (RELEASED, "worker-1")

    # Genuine step 3 renewal to epoch 3 (K3) + revoking K2 completes step 4 cleanly.
    cluster.advance(15)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.confirm_nats_revocation(k2)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p2] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_unowned_occupied_partition_from_cr4_refusal_checks_requirements_and_moves_placements(tmp_path: Path) -> None:
    """C20: an occupied partition left unowned by CR-4 refusal recovery is only assigned to a compatible host and moves placements."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("lead-1", roles=("lead_host",), agent_types=(MANAGER_AGENT_TYPE,), session_limit=4)
    cluster.issue_host("lead-2", roles=("lead_host",), agent_types=(MANAGER_AGENT_TYPE,), session_limit=4)
    cluster.write_liveness("lead-1")
    cluster.write_liveness("lead-2")

    sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    p_lead = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "lead-1")
    lead_agent = cluster.agent_in_partition(p_lead, prefix="lead")
    opened = await sessions.open(cluster.open_frame("lead-1", lead_agent, MANAGER_AGENT_TYPE))
    assert opened["outcome"] == "ok"

    # Hand over p_lead from lead-1 to lead-2 -> lead_agent placement is now on lead-2 with handed_over=True.
    closed = await sessions.close(cluster.close_frame("lead-1", opened["session"]["body"]["session"], "handed_over"))
    assert closed["outcome"] == "ok"
    assert await partitions.release_partition(p_lead, reason="operator", target_host="lead-2") is True
    await partitions.reconcile()
    assert (await cluster.owners())[p_lead] == (OWNED, "lead-2")

    # lead-1 leaves (liveness expires past TTL + clock skew); worker-only (lacks lead_host and MANAGER_AGENT_TYPE) joins; lead-2 refuses p_lead as credential_too_large.
    cluster.advance(30 + CLOCK_SKEW_SECONDS + 2)
    cluster.remove_liveness("lead-1")
    cluster.issue_host("worker-only", roles=("worker_host",), agent_types=("researcher",), session_limit=8)
    cluster.write_liveness("worker-only")
    cluster.write_liveness(
        "lead-2",
        components=[{"component": f"partition-{p_lead}", "state": "unhealthy", "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE}],
    )
    await partitions.reconcile()

    # p_lead MUST remain unowned (not assigned as an empty partition to worker-only!).
    assert p_lead not in await cluster.owners()

    # Now a compatible lead-3 joins -> p_lead is assigned to lead-3 and lead_agent's placement moves to lead-3!
    cluster.advance(5)
    cluster.issue_host("lead-3", roles=("lead_host",), agent_types=(MANAGER_AGENT_TYPE,), session_limit=4)
    cluster.write_liveness("worker-only")
    cluster.write_liveness(
        "lead-2",
        components=[{"component": f"partition-{p_lead}", "state": "unhealthy", "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE}],
    )
    cluster.write_liveness("lead-3")
    await partitions.reconcile()

    assert (await cluster.owners())[p_lead] == (OWNED, "lead-3")
    pl = await cluster.records.read_report(PLACEMENT, placement_key(TEAM, lead_agent), now=cluster.now)
    assert pl is not None and pl.record.body.host == "lead-3" and pl.record.body.handed_over is True
    reopened = await sessions.open(cluster.open_frame("lead-3", lead_agent, MANAGER_AGENT_TYPE))
    assert reopened["outcome"] == "ok"


@pytest.mark.asyncio
async def test_revocations_bucket_refresh_and_watch_releases_retired_intermittent_host_immediately(tmp_path: Path) -> None:
    """C21: PartitionService watches revocations.<installation> and refreshes it on reconcile so retired hosts release immediately."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-edge", roles=("worker_host",), agent_types=("researcher",), connection_class="intermittent")
    cluster.issue_host("worker-live", roles=("worker_host",), agent_types=("researcher",), connection_class="connected")
    cluster.write_liveness("worker-edge")
    cluster.write_liveness("worker-live")

    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    edge_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-edge")
    assert edge_parts

    # Verify PartitionService.run() watches revocations.<installation> even when credentials_enforced=False.
    stop = asyncio.Event()
    runner = asyncio.create_task(partitions.run(stop))
    await asyncio.sleep(0.02)
    stop.set()
    await runner
    assert ("revocations", f"revocations.{INSTALLATION}") in cluster.records.watched

    # Authority writes a new revocations record ONLY to the KV bucket (not pushed into team services' trust store directly).
    cluster.advance(2)
    cluster.remove_liveness("worker-edge")
    cluster.write_liveness("worker-live")
    cluster.revoke_host("worker-edge", add_to_trust=False)

    # Next reconcile refreshes revocations.<installation> and immediately reassigns worker-edge's partitions to worker-live.
    await partitions.reconcile()
    owners = await cluster.owners()
    for p in edge_parts:
        assert owners[p] == (OWNED, "worker-live")


@pytest.mark.asyncio
async def test_host_lost_escalation_does_not_reassign_back_to_unrecovered_stalled_host(tmp_path: Path) -> None:
    """C22: host_lost escalation never reassigns back to an unrecovered host at its old epoch and prefers healthy peers."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        handover_seconds=60,
        instant_revocation=True,
    )
    await partitions.reconcile()
    w1_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    p_stall = w1_parts[0]
    k1 = cluster.host_keys["worker-1"].nats_public_key

    # Start connected handover on p_stall; worker-1 stalls past handover_seconds while still writing liveness at epoch 1.
    assert await partitions.release_partition(p_stall, reason="operator", target_host="worker-2") is True
    cluster.advance(65)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    # All of worker-1's partitions are escalated to host_lost.
    for p in w1_parts:
        assert (await cluster.owners())[p] == (RELEASED, "worker-1")

    # Authority revokes K1; worker-1 is still writing liveness at epoch 1 with owned_count=0.
    # Even with worker-2 offline (liveness expired past TTL + clock skew), worker-1 must NOT get
    # partitions back while still at epoch 1!
    cluster.confirm_nats_revocation(k1)
    cluster.remove_liveness("worker-2")
    cluster.advance(30 + CLOCK_SKEW_SECONDS + 2)
    cluster.write_liveness("worker-1")
    await partitions.reconcile()
    for p in w1_parts:
        assert (await cluster.owners())[p] == (RELEASED, "worker-1")

    # When worker-2 is healthy again, all of worker-1's partitions go to worker-2 (never back to stalled worker-1).
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    for p in w1_parts:
        assert (await cluster.owners())[p] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_watch_hosts_ignores_steady_state_heartbeats_and_draining_moves_all_empty_in_one_pass(tmp_path: Path) -> None:
    """C23: _watch_hosts ignores non-team/non-owning hosts and unchanged heartbeats; draining moves all empty partitions in one pass."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("gateway", roles=("gateway",), agent_types=(), session_limit=0)
    cluster.issue_host("other-team-worker", roles=("worker_host",), teams=("team_beta",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    cluster.write_liveness("gateway")
    cluster.write_liveness("other-team-worker")

    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()

    seen: dict[str, tuple[str, int, bool, frozenset[int]]] = {}
    gw_raw = (await cluster.records.raw("host", "gateway"))[1]  # type: ignore[index]
    other_raw = (await cluster.records.raw("host", "other-team-worker"))[1]  # type: ignore[index]
    w1_raw = (await cluster.records.raw("host", "worker-1"))[1]  # type: ignore[index]

    # Gateway and other-team worker heartbeats are ignored completely.
    assert partitions._host_watch_event_relevant("gateway", gw_raw, seen) is False
    assert partitions._host_watch_event_relevant("other-team-worker", other_raw, seen) is False

    # First heartbeat for worker-1 wakes; repeated steady-state heartbeat does NOT wake.
    assert partitions._host_watch_event_relevant("worker-1", w1_raw, seen) is True
    cluster.advance(10)
    cluster.write_liveness("worker-1", state="accepting")
    w1_hb2 = (await cluster.records.raw("host", "worker-1"))[1]  # type: ignore[index]
    assert partitions._host_watch_event_relevant("worker-1", w1_hb2, seen) is False

    # Transitioning worker-1 to draining DOES wake, and one reconcile() moves ALL empty partitions of worker-1 to worker-2!
    cluster.advance(2)
    cluster.write_liveness("worker-1", state="draining")
    cluster.write_liveness("worker-2", state="accepting")
    w1_drain = (await cluster.records.raw("host", "worker-1"))[1]  # type: ignore[index]
    assert partitions._host_watch_event_relevant("worker-1", w1_drain, seen) is True

    await partitions.reconcile()
    assert all(state == OWNED and host == "worker-2" for state, host in (await cluster.owners()).values())


@pytest.mark.asyncio
async def test_post_restart_host_lost_fallback_handles_clock_skew_pre_release_renewal(tmp_path: Path) -> None:
    """C24: after a team-services restart, host_lost fails closed for pre-release renewals issued within CLOCK_SKEW_SECONDS."""

    cluster = _ClusterFixture(tmp_path)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=3600,
        cut_off_grace_seconds=1.0,
        instant_revocation=True,
    )
    await partitions.reconcile()
    w1_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    p1, p2 = w1_parts[0], w1_parts[1]
    k1 = cluster.host_keys["worker-1"].nats_public_key

    # Hand over p1: worker-1 renews to epoch 2 (K2, still holding p2) with authority clock 5s ahead of team services
    # (within CLOCK_SKEW_SECONDS) while K1 is revoked.
    assert await partitions.release_partition(p1, reason="operator", target_host="worker-2") is True
    cluster.issue_host(
        "worker-1",
        roles=("worker_host",),
        agent_types=("researcher",),
        new_nats_key=True,
        issued_at_offset_seconds=5.0,
    )
    k2 = cluster.host_keys["worker-1"].nats_public_key
    cluster.confirm_nats_revocation(k1)
    # Give worker-1 a short 1s liveness TTL so its liveness genuinely expires before K2's skewed issued_at (t0+5s).
    cluster.write_liveness("worker-1", ttl_seconds=1)
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p1] == (OWNED, "worker-2")
    assert (await cluster.owners())[p2] == (OWNED, "worker-1")

    # worker-1 goes host_lost at t0 + 10s (after its 1s liveness + 8s skew genuinely expires); issue a skewed
    # pre-release epoch 3 cert at t0 + 13s (within released_at + skew) to test post-restart fail-closed!
    cluster.remove_liveness("worker-1")
    cluster.advance(10)
    cluster.issue_host(
        "worker-1",
        roles=("worker_host",),
        agent_types=("researcher",),
        new_nats_key=True,
        issued_at_offset_seconds=3.0,
    )
    k3 = cluster.host_keys["worker-1"].nats_public_key
    cluster.write_liveness("worker-2")
    await partitions.reconcile()  # releases p2 as host_lost at t0 + 10s
    assert (await cluster.owners())[p2] == (RELEASED, "worker-1")

    # Team services RESTART (losing in-memory _release_pre_epochs) while K3 is STILL unrevoked!
    cluster.confirm_nats_revocation(k2)
    _sessions2, restarted = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=3600,
        cut_off_grace_seconds=1.0,
        instant_revocation=True,
    )
    await restarted.reconcile()
    # Must NOT reassign p2 while K3 (issued at t0+13s <= released_at + skew) is still unrevoked!
    assert (await cluster.owners())[p2] == (RELEASED, "worker-1")

    # Also verify _complete_release_locked post-restart does not fall back to worker-1's skewed pre-release epoch 3
    # under credentials_enforced=True when worker-2 is absent before credential_lifetime_seconds + skew elapses.
    cluster.remove_liveness("worker-2")
    cluster.write_liveness("worker-1")  # still at pre-release epoch 3 (issued_at <= released_at + skew)
    await restarted.reconcile()
    assert (await cluster.owners())[p2] == (RELEASED, "worker-1")

    # Once K3 IS revoked and worker-2 is back (with worker-1 still gone), step 4 completes cleanly.
    cluster.remove_liveness("worker-1")
    cluster.confirm_nats_revocation(k3)
    cluster.write_liveness("worker-2")
    await restarted.reconcile()
    assert (await cluster.owners())[p2] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_forged_host_liveness_record_cannot_immediately_evict_live_host_partitions(tmp_path: Path) -> None:
    """Under shared NATS login, an attacker overwriting UA1_HOSTS/<victim> with a forged record
    must not strip <victim>'s partitions while its last verified liveness record has not expired."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    w1_parts = {p for p, (state, h) in (await cluster.owners()).items() if state == OWNED and h == "worker-1"}
    assert len(w1_parts) == 2

    # Attacker overwrites worker-1's key in UA1_HOSTS with a forged/invalid record.
    cluster.records._rev += 1
    cluster.records._bucket("host")["worker-1"] = _Entry(cluster.records._rev, b'{"record": "host", "bad": true}')
    await partitions.reconcile()
    # worker-1's last verified liveness record has not expired yet, so it keeps its partitions.
    owners_after_forgery = await cluster.owners()
    for p in w1_parts:
        assert owners_after_forgery[p] == (OWNED, "worker-1")

    # Once worker-1's last verified liveness record genuinely expires past clock skew, it is treated as lost.
    cluster.advance(100)
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    owners_after_expiry = await cluster.owners()
    assert all(state == OWNED and h == "worker-2" for state, h in owners_after_expiry.values())


@pytest.mark.asyncio
async def test_forged_expired_host_record_from_another_host_cannot_bypass_liveness_cache(tmp_path: Path) -> None:
    """Under shared NATS login, another host writing an expired host record signed with its own
    certificate under UA1_HOSTS/<victim> triggers FrameRefused('expired') before key ownership is
    checked; PartitionService must still preserve <victim>'s cached liveness strictly while
    now < prev_expires + CLOCK_SKEW_SECONDS and drop it once now == prev_expires + CLOCK_SKEW_SECONDS
    or the cached certificate is revoked."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host(
        "worker-2",
        roles=("worker_host",),
        agent_types=("researcher",),
        issued_at_offset_seconds=-(CLOCK_SKEW_SECONDS + 60),
    )
    cluster.write_liveness("worker-1", ttl_seconds=30)
    cluster.write_liveness("worker-2", ttl_seconds=30)
    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    w1_parts = {p for p, (state, h) in (await cluster.owners()).items() if state == OWNED and h == "worker-1"}
    assert len(w1_parts) == 2

    # worker-2 signs a host record for key "worker-1" with a past expires_at so TrustStore raises
    # FrameRefused("expired") before checking document.key == signer.runtime.
    w2_epoch = cluster.host_epochs["worker-2"]
    w2_cert = cluster.trust.store.host_certificate(INSTALLATION, "worker-2", w2_epoch)
    assert w2_cert is not None
    w2_held = cluster.trust.store.held_record("certificate", f"host.{INSTALLATION}.worker-2.{w2_epoch}")
    assert w2_held is not None
    w2_keys = cluster.host_keys["worker-2"]
    past_issued = cluster.now - timedelta(seconds=CLOCK_SKEW_SECONDS + 40)
    past_expires = cluster.now - timedelta(seconds=CLOCK_SKEW_SECONDS + 10)
    forged_expired = sign_state(
        {
            "record": "host",
            "protocol": PROTOCOL,
            "key": "worker-1",
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": "worker-2",
                "membership_epoch": w2_cert.membership_epoch,
                "key_id": w2_keys.key_id,
            },
            "sequence": 99,
            "issued_at": format_timestamp(past_issued),
            "expires_at": format_timestamp(past_expires),
            "body": {
                "runtime": "worker-1",
                "certificate": {
                    "certificate_id": w2_cert.certificate_id,
                    "membership_epoch": w2_cert.membership_epoch,
                    "sha256": w2_held[1],
                },
                "session_limit": w2_cert.session_limit,
                "sessions_active": 0,
                "protocol": PROTOCOL,
                "contract_sha256": CONTRACT_SHA256,
                "state": "accepting",
                "health": "healthy",
                "components": [],
                "placement_labels": [],
                "outbox_depth": 0,
                "revocation_epoch_seen": w2_cert.revocation_epoch,
                "started_at": format_timestamp(past_issued),
                "heartbeat_at": format_timestamp(past_issued),
            },
        },
        w2_keys.application_key,
    )
    cluster.records._rev += 1
    cluster.records._bucket("host")["worker-1"] = _Entry(cluster.records._rev, json.dumps(forged_expired).encode())

    # Confirm the forged record indeed fails verification with code="expired".
    with pytest.raises(FrameRefused) as exc_info:
        await cluster.records.read_report("host", "worker-1", now=cluster.now)
    assert exc_info.value.code == "expired"

    # Before worker-1's real expiry + clock skew, worker-1 keeps its partitions.
    await partitions.reconcile()
    owners_after_forgery = await cluster.owners()
    for p in w1_parts:
        assert owners_after_forgery[p] == (OWNED, "worker-1")

    # At the exact TrustStore expiry boundary (now == prev_expires + CLOCK_SKEW_SECONDS),
    # worker-1's cached liveness expires without delay and its partitions move to worker-2.
    cluster.advance(30 + CLOCK_SKEW_SECONDS)
    cluster.write_liveness("worker-2", ttl_seconds=30)
    await partitions.reconcile()
    owners_at_boundary = await cluster.owners()
    assert all(state == OWNED and h == "worker-2" for state, h in owners_at_boundary.values())
    assert "worker-1" not in partitions._last_verified_hosts


@pytest.mark.asyncio
async def test_revoked_host_is_not_retained_in_liveness_cache_on_refused_record(tmp_path: Path) -> None:
    """If a host's cached certificate is revoked while a refused/expired record sits under its key,
    PartitionService drops the cached liveness entry immediately."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1", ttl_seconds=30)
    cluster.write_liveness("worker-2", ttl_seconds=30)
    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()

    cluster.revoke_host("worker-1")
    cluster.records._rev += 1
    cluster.records._bucket("host")["worker-1"] = _Entry(cluster.records._rev, b'{"record": "host", "bad": true}')
    await partitions.reconcile()
    assert "worker-1" not in partitions._last_verified_hosts
    assert all(state == OWNED and h == "worker-2" for state, h in (await cluster.owners()).values())


@pytest.mark.asyncio
async def test_other_contract_host_releases_empty_partitions_but_keeps_occupied_until_agents_close(
    tmp_path: Path, prerelease_protocol,
) -> None:
    """A host running another contract drains its own agents and keeps them reachable on
    ctl.agent.<agent> while held work finishes; PartitionService releases its empty partitions
    immediately but leaves occupied ones until its agents close."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()

    w1_parts = sorted(p for p, (state, h) in (await cluster.owners()).items() if state == OWNED and h == "worker-1")
    assert len(w1_parts) == 2
    occupied_p, empty_p = w1_parts[0], w1_parts[1]
    aid = cluster.agent_in_partition(occupied_p)
    opened = await sessions.open(cluster.open_frame("worker-1", aid, "researcher"))
    assert opened["outcome"] == "ok"

    # worker-1 switches to another contract digest (other_contract=True).
    cluster.write_liveness("worker-1", contract_sha256="2" * 64)
    await partitions.reconcile()
    owners_draining = await cluster.owners()
    assert owners_draining[empty_p] == (OWNED, "worker-2")
    assert owners_draining[occupied_p] == (OWNED, "worker-1")

    # Once worker-1's agent finishes and closes its session, occupied_p becomes empty and moves to worker-2.
    session_id = opened["session"]["body"]["session"]
    closed = await sessions.close(cluster.close_frame("worker-1", session_id, reason="exited"))
    assert closed["outcome"] == "ok"
    await partitions.reconcile()
    assert (await cluster.owners())[occupied_p] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_f2_single_host_recovers_after_drained_restart_and_host_lost_under_shared_login(
    tmp_path: Path,
) -> None:
    """F2/GEN-2/FA-2/DI-3: Single-host restarts (drained) and >38s liveness blips (host_lost) recover cleanly."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("lead", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE,))
    cluster.write_liveness("lead")
    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()
    assert all(v == (OWNED, "lead") for v in (await cluster.owners()).values())

    # 1. Clean restart (<30s): lead writes state="drained" -> partition 0 released -> lead returns "accepting".
    cluster.advance(2)
    cluster.write_liveness("lead", state="drained")
    await partitions.reconcile()
    assert (await cluster.owners())[0] == (RELEASED, "lead")
    cluster.advance(3)
    cluster.write_liveness("lead", state="accepting")
    await partitions.reconcile()
    assert all(v == (OWNED, "lead") for v in (await cluster.owners()).values())

    # 2. >38s liveness blip (host_lost): all partitions released -> lead resumes heartbeating at epoch 1.
    cluster.remove_liveness("lead")
    cluster.advance(45)
    await partitions.reconcile()
    assert all(v == (RELEASED, "lead") for v in (await cluster.owners()).values())
    cluster.advance(2)
    cluster.write_liveness("lead", state="accepting")
    await partitions.reconcile()
    assert all(v == (OWNED, "lead") for v in (await cluster.owners()).values())

    # 3. Enforced credentials + team-services restart + rejoin within 8s recovers once lifetime+skew passes.
    _s2, enforced = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=120,
        instant_revocation=True,
    )
    await enforced.reconcile()
    k1 = cluster.host_keys["lead"].nats_public_key
    cluster.remove_liveness("lead")
    cluster.advance(45)
    await enforced.reconcile()
    assert all(v == (RELEASED, "lead") for v in (await cluster.owners()).values())
    cluster.confirm_nats_revocation(k1)
    cluster.advance(2)
    cluster.issue_host("lead", roles=("lead_host", "worker_host"), agent_types=(MANAGER_AGENT_TYPE,), new_nats_key=True)
    cluster.write_liveness("lead", state="accepting")
    # Team services restarts (losing _release_pre_epochs) while lead rejoined within CLOCK_SKEW_SECONDS.
    _s3, restarted = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=120,
        instant_revocation=True,
    )
    await restarted.reconcile()
    assert all(v == (RELEASED, "lead") for v in (await cluster.owners()).values())
    cluster.advance(120 + CLOCK_SKEW_SECONDS + 1)
    cluster.write_liveness("lead", state="accepting")
    await restarted.reconcile()
    assert all(v == (OWNED, "lead") for v in (await cluster.owners()).values())


@pytest.mark.asyncio
async def test_f4_host_lost_waits_for_concurrent_pre_release_renewal_key(tmp_path: Path) -> None:
    """F4/DI-2: Even when _release_pre_epochs is populated, host_lost waits for any cert issued <= released_at."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=900,
        instant_revocation=True,
    )
    await partitions.reconcile()
    p0 = next(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    k1 = cluster.host_keys["worker-1"].nats_public_key

    # Release worker-1 as host_lost at t0 (populating _release_pre_epochs=1), then a concurrent epoch-2 cert
    # with issued_at == t0 (K2 unrevoked) lands in UA1_CERTS while K1 is already revoked.
    await partitions.release_cut_off_host("worker-1", reason="host_lost")
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    k2 = cluster.host_keys["worker-1"].nats_public_key
    cluster.confirm_nats_revocation(k1)
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[p0] == (RELEASED, "worker-1")

    # Once K2 is confirmed revoked, step 4 completes immediately.
    cluster.confirm_nats_revocation(k2)
    await partitions.reconcile()
    assert (await cluster.owners())[p0] == (OWNED, "worker-2")


@pytest.mark.asyncio
async def test_f6_cr4_enforced_routes_through_handover_stops_ping_pong_and_keeps_monotonic_sequence(
    tmp_path: Path,
) -> None:
    """F6/SEC-01/GEN-5/FA-4/DI-4: Under enforced credentials, CR-4 routes through released+revocation, remembers
    refusal capacity to stop delete/reassign ping-pong, and preserves monotonic sequence across deletes."""

    cluster = _ClusterFixture(tmp_path, partitions=2)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    _sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=900,
        instant_revocation=True,
    )
    await partitions.reconcile()
    assert (await cluster.owners()) == {0: (OWNED, "worker-1"), 1: (OWNED, "worker-1")}
    k1 = cluster.host_keys["worker-1"].nats_public_key

    # worker-1 reports partition-1 credential_too_large: under enforced credentials, must enter RELEASED (NOT deleted).
    cluster.advance(1)
    cluster.write_liveness(
        "worker-1",
        components=[{"component": "partition-1", "state": "unhealthy", "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE}],
    )
    await partitions.reconcile()
    assert (await cluster.owners())[1] == (RELEASED, "worker-1")
    key1 = partition_owner_key(TEAM, 1, 2)
    seq_before_delete = partitions._held_partition_owners[key1][0]

    # worker-1 completes step 3 (rotates to K2) and K1 is revoked -> step 4 deletes partition-1 (no fitting peer).
    cluster.advance(1)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.confirm_nats_revocation(k1)
    cluster.write_liveness("worker-1")  # refusal cleared after deletion (simulating HostPartitionTracker._prune_rejected)
    await partitions.reconcile()
    assert 1 not in await cluster.owners()

    # Subsequent reconcile with healthy worker-1 must NOT ping-pong partition-1 back to worker-1!
    await partitions.reconcile()
    assert 1 not in await cluster.owners()

    # When worker-2 joins at the EXACT same millisecond, recreated partition-1 has sequence > seq_before_delete!
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[1] == (OWNED, "worker-2")
    assert partitions._held_partition_owners[key1][0] > seq_before_delete


@pytest.mark.asyncio
async def test_f11_other_contract_draining_host_not_escalated_while_draining_occupied_partitions(
    tmp_path: Path, prerelease_protocol,
) -> None:
    """F11/FA-5/CR-4: Under credentials_enforced=True, an other_contract host draining occupied partitions
    does not have empty partitions released early (which would fail step 3 with protocol_mismatch -> host_lost)."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    sessions, partitions = cluster.make_services(credentials_enforced=True, handover_seconds=30)
    await partitions.reconcile()
    w1_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
    occ_p, empty_p = w1_parts[0], w1_parts[1]
    aid = cluster.agent_in_partition(occ_p)
    opened = await sessions.open(cluster.open_frame("worker-1", aid, "researcher"))
    assert opened["outcome"] == "ok"

    cluster.write_liveness("worker-1", contract_sha256="2" * 64)
    await partitions.reconcile()
    assert (await cluster.owners())[occ_p] == (OWNED, "worker-1")
    assert (await cluster.owners())[empty_p] == (OWNED, "worker-1")

    # Even past handover_seconds while still draining, occupied partition is never escalated to host_lost.
    cluster.advance(35)
    cluster.write_liveness("worker-1", contract_sha256="2" * 64)
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    assert (await cluster.owners())[occ_p] == (OWNED, "worker-1")


@pytest.mark.asyncio
async def test_f13_partition_owner_replay_rejected_and_ua1_hosts_delete_retained_until_expiry(
    tmp_path: Path,
) -> None:
    """F13/SEC-07: Replayed partition_owner records are rejected by PartitionService and SessionService, and
    deleting UA1_HOSTS.<runtime> under shared login does not evict a live host before its expiry + skew."""

    cluster = _ClusterFixture(tmp_path, partitions=2)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    sessions, partitions = cluster.make_services(credentials_enforced=False)
    # Share held_partition_owners as team_services/process.py does.
    partitions._held_partition_owners = sessions.held_partition_owners
    await partitions.reconcile()

    # Snapshot older owned(worker-1) bytes for partition 0, move partition 0 to worker-2, then replay old bytes.
    key0 = partition_owner_key(TEAM, 0, 2)
    old_entry = cluster.records._bucket(PARTITION_OWNER)[key0]
    assert await partitions.release_partition(0, reason="operator", target_host="worker-2") is True
    await partitions.reconcile()
    assert (await cluster.owners())[0] == (OWNED, "worker-2")

    cluster.records._bucket(PARTITION_OWNER)[key0] = old_entry
    ownership_after_replay, _ = await partitions._read_ownership(cluster.now)
    assert 0 not in ownership_after_replay
    assert await sessions._partition_owner(TEAM, 0) is None

    # Deleting UA1_HOSTS/worker-2 while its verified liveness hasn't expired keeps worker-2 live until expiry + skew.
    cluster.remove_liveness("worker-2")
    cluster.advance(5)
    live_after_delete = await partitions._read_live_hosts(cluster.now)
    assert "worker-2" in live_after_delete
    cluster.advance(30 + CLOCK_SKEW_SECONDS)
    live_after_expiry = await partitions._read_live_hosts(cluster.now)
    assert "worker-2" not in live_after_expiry


@pytest.mark.asyncio
async def test_c33_post_restart_fast_step3_not_escalated_and_dekker_swept_epoch_persisted(tmp_path: Path) -> None:
    """C33/F4:
    1. _start_connected_handover_locked CAS-persists post_release_epoch into RELEASED.host_epoch across restarts;
    2. After a team_services restart, a fast step-3 renewal (issued_at <= released_at + skew) is NOT rejected
       or escalated to host_lost; it safely falls back to the credential lifetime + skew wait (both under
       LifetimeWaitRevoker and OperatorModeRevoker), while issued_at > released_at + skew still completes instantly."""

    # --- Part 1: Dekker sweep persists swept host_epoch across team_services restart ---
    cluster1 = _ClusterFixture(tmp_path / "sweep", partitions=2)
    cluster1.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster1.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster1.write_liveness("worker-1")
    cluster1.write_liveness("worker-2")
    _s1, parts1 = cluster1.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=300,
        handover_seconds=60,
        instant_revocation=True,
    )
    await parts1.reconcile()
    p0 = next(p for p, (_s, h) in (await cluster1.owners()).items() if h == "worker-1")
    k1 = cluster1.host_keys["worker-1"].nats_public_key

    # Simulate a pre-release rotating renewal landing right as RELEASED(host_epoch=1) is written!
    injected = False

    async def inject_concurrent_cert(record: str, _key: str, document: Mapping[str, Any]) -> None:
        nonlocal injected
        if record == PARTITION_OWNER and document["body"]["state"] == RELEASED and not injected:
            injected = True
            cluster1.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)

    cluster1.records.before_put_hook = inject_concurrent_cert
    assert await parts1.release_partition(p0, reason="operator", target_host="worker-2") is True
    cluster1.records.before_put_hook = None
    assert injected is True

    # The RELEASED record's durable host_epoch was CAS-updated to 2!
    rec_after = await cluster1.records.read_report(
        PARTITION_OWNER, partition_owner_key(TEAM, p0, 2), now=cluster1.now
    )
    assert rec_after is not None and int(rec_after.record.body.host_epoch) == 2

    # Even after team_services restarts, epoch 2 is durable in rec.host_epoch so epoch 2 cannot pose as step 3.
    k2 = cluster1.host_keys["worker-1"].nats_public_key
    cluster1.confirm_nats_revocation(k1)
    _s1b, restarted1 = cluster1.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=300,
        handover_seconds=60,
        instant_revocation=True,
    )
    cluster1.advance(10)
    cluster1.write_liveness("worker-1")
    cluster1.write_liveness("worker-2")
    await restarted1.reconcile()
    assert (await cluster1.owners())[p0] == (RELEASED, "worker-1")

    # Genuine step-3 renewal to epoch 3 (> released_at + skew) + K2 revoked completes immediately after restart.
    cluster1.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster1.confirm_nats_revocation(k2)
    cluster1.write_liveness("worker-1")
    cluster1.write_liveness("worker-2")
    await restarted1.reconcile()
    assert (await cluster1.owners())[p0] == (OWNED, "worker-2")

    # --- Part 2: Fast step-3 renewal (50ms) + team_services restart must NOT escalate to host_lost ---
    cluster2 = _ClusterFixture(tmp_path / "fast-step3", partitions=4)
    cluster2.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster2.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster2.write_liveness("worker-1")
    cluster2.write_liveness("worker-2")
    lifetime = 300
    _s2, parts2 = cluster2.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=lifetime,
        handover_seconds=60,
        instant_revocation=True,
    )
    await parts2.reconcile()
    w1_parts = sorted(p for p, (_s, h) in (await cluster2.owners()).items() if h == "worker-1")
    p_move, p_keep = w1_parts[0], w1_parts[1]
    k1_2 = cluster2.host_keys["worker-1"].nats_public_key

    assert await parts2.release_partition(p_move, reason="operator", target_host="worker-2") is True
    # Fast step-3 renewal within 1 second (<= CLOCK_SKEW_SECONDS) and old key revoked.
    cluster2.advance(1)
    cluster2.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster2.confirm_nats_revocation(k1_2)

    # Team services restarts 70s later (> handover_seconds=60s!) under OperatorModeRevoker.
    cluster2.advance(70)
    cluster2.write_liveness("worker-1")
    cluster2.write_liveness("worker-2")
    _s2b, restarted2 = cluster2.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=lifetime,
        handover_seconds=60,
        instant_revocation=True,
    )
    await restarted2.reconcile()
    # Must NOT take instant fast path (because recorded_epoch is None and issued_at <= released_at + skew),
    # AND must NOT escalate worker-1 to host_lost (p_keep stays OWNED and p_move stays reason="operator")!
    owners_mid = await cluster2.owners()
    assert owners_mid[p_move] == (RELEASED, "worker-1")
    assert owners_mid[p_keep] == (OWNED, "worker-1")
    rec_mid = await cluster2.records.read_report(
        PARTITION_OWNER, partition_owner_key(TEAM, p_move, 4), now=cluster2.now
    )
    assert rec_mid is not None and rec_mid.record.body.reason == "operator"

    # Once lifetime + CLOCK_SKEW_SECONDS elapses from step-3 issued_at, step 4 completes cleanly.
    cluster2.advance(lifetime + CLOCK_SKEW_SECONDS - 70)
    cluster2.write_liveness("worker-1")
    cluster2.write_liveness("worker-2")
    await restarted2.reconcile()
    owners_done = await cluster2.owners()
    assert owners_done[p_move] == (OWNED, "worker-2")
    assert owners_done[p_keep] == (OWNED, "worker-1")


@pytest.mark.asyncio
async def test_c34_cr4_refusal_release_recovers_after_team_services_restart(tmp_path: Path) -> None:
    """C34/F6: A CR-4 refusal release does not wedge in state=released when team_services restarts
    before step 4 (losing _refused_release_partitions while HostPartitionTracker._prune_rejected cleared
    refused_partitions), and unassignable rebalanced releases clear raw_revisions cleanly."""

    from custom_messages.wire.permissions import HostPlacement
    from custom_transport.protocol1.nats_jwt import user_credential_bytes

    # Case 1: CR-4 refusal under credentials_enforced=True where old_host genuinely cannot fit 2 partitions;
    # team_services restarts before step 4 -> partition is deleted (unowned, NOT wedged in RELEASED).
    cluster = _ClusterFixture(tmp_path / "cr4-restart", partitions=2)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    one_part_bytes = user_credential_bytes(
        ("worker_host",),
        HostPlacement(
            runtime="worker-1",
            teams=(TEAM,),
            partitions={TEAM: (0,)},
            pools={TEAM: ("researcher",)},
            installation=INSTALLATION,
        ),
        partition_count=2,
        user_public_key=cluster.host_keys["worker-1"].nats_public_key,
    )
    two_part_bytes = user_credential_bytes(
        ("worker_host",),
        HostPlacement(
            runtime="worker-1",
            teams=(TEAM,),
            partitions={TEAM: (0, 1)},
            pools={TEAM: ("researcher",)},
            installation=INSTALLATION,
        ),
        partition_count=2,
        user_public_key=cluster.host_keys["worker-1"].nats_public_key,
    )
    tight_limit = (one_part_bytes + two_part_bytes) // 2
    assert one_part_bytes <= tight_limit < two_part_bytes

    # Initially assign both partitions under a larger limit, then simulate tight limit & CR-4 refusal.
    _s1, parts = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=300,
        instant_revocation=True,
    )
    await parts.reconcile()
    assert (await cluster.owners()) == {0: (OWNED, "worker-1"), 1: (OWNED, "worker-1")}
    k1 = cluster.host_keys["worker-1"].nats_public_key

    cluster.advance(1)
    cluster.write_liveness(
        "worker-1",
        components=[{"component": "partition-1", "state": "unhealthy", "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE}],
    )
    await parts.reconcile()
    assert (await cluster.owners())[1] == (RELEASED, "worker-1")

    # worker-1 clears refused_partitions on seeing RELEASED (_prune_rejected) and finishes step 3 past skew.
    cluster.advance(CLOCK_SKEW_SECONDS + 2)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.confirm_nats_revocation(k1)
    cluster.write_liveness("worker-1")  # No refused components!

    # Team services restarts before step 4 (losing _refused_release_partitions and _refused_capacity).
    _s2, restarted = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=300,
        instant_revocation=True,
        max_credential_bytes=tight_limit,
    )
    await restarted.reconcile()
    owners_after = await cluster.owners()
    assert owners_after == {0: (OWNED, "worker-1")}  # Partition 1 deleted (unowned), NOT wedged in RELEASED!

    # Case 2: Rebalanced release where target vanished before step 4 and old_host DOES fit -> deleted with
    # raw_revisions[p] = 0 and immediately reassigned to old_host in the same reconcile() pass!
    cluster2 = _ClusterFixture(tmp_path / "rebal-restart", partitions=2)
    cluster2.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster2.write_liveness("worker-1")
    _s3, parts3 = cluster2.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=300,
        instant_revocation=True,
    )
    await parts3.reconcile()
    k1_2 = cluster2.host_keys["worker-1"].nats_public_key
    cluster2.advance(1)
    cluster2.write_liveness(
        "worker-1",
        components=[{"component": "partition-1", "state": "unhealthy", "code": PARTITION_CREDENTIAL_TOO_LARGE_CODE}],
    )
    await parts3.reconcile()
    assert (await cluster2.owners())[1] == (RELEASED, "worker-1")

    cluster2.advance(CLOCK_SKEW_SECONDS + 2)
    cluster2.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster2.confirm_nats_revocation(k1_2)
    cluster2.write_liveness("worker-1")
    _s4, restarted2 = cluster2.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=300,
        instant_revocation=True,
    )
    await restarted2.reconcile()
    # Deleted RELEASED with raw_revisions[1] = 0 and immediately assigned cleanly in the same reconcile!
    assert (await cluster2.owners()) == {0: (OWNED, "worker-1"), 1: (OWNED, "worker-1")}


@pytest.mark.asyncio
async def test_startup_settle_window_spreads_staggered_hosts_without_handovers_and_honors_requester(
    tmp_path: Path,
) -> None:
    """A1 + C01: Staggered startup assigns 1 starter partition per joining host immediately,
    sessions.open claims only the requested unowned partition for the asking host even when it loses
    the runtime-name tie, occupied unowned partitions assign immediately, and settle expiry spreads
    all remaining partitions evenly in one pass with 0 released handovers."""

    cluster = _ClusterFixture(tmp_path / "staggered", partitions=12)
    sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        instant_revocation=True,
        initial_spread_settle_seconds=5.0,
        initial_spread_max_wait_seconds=30.0,
        wire_ensure_partitions=True,
    )

    released_writes: list[int] = []
    orig_put = cluster.records.put

    async def _track_puts(record: str, key: str, document: Mapping[str, Any], *, last_revision: Optional[int] = None) -> int:
        if record == PARTITION_OWNER and document["body"]["state"] == RELEASED:
            released_writes.append(int(document["body"]["partition"]))
        return await orig_put(record, key, document, last_revision=last_revision)

    cluster.records.put = _track_puts  # type: ignore[method-assign]

    # t=0: No hosts yet -> window has not started.
    await partitions.reconcile()
    assert await cluster.owners() == {}
    assert partitions._active_spread_deadline() is None

    # t=2: agent-a joins -> immediately gets 1 starter partition (0); remaining 11 stay unowned.
    cluster.advance(2)
    cluster.issue_host("agent-a", roles=("worker_host",), agent_types=("researcher",), session_limit=8)
    cluster.write_liveness("agent-a")
    await partitions.reconcile()
    assert await cluster.owners() == {0: (OWNED, "agent-a")}

    # t=5: agent-z joins (extends quiet window to t=10) -> immediately gets 1 starter partition (1).
    cluster.advance(3)
    cluster.issue_host("agent-z", roles=("worker_host",), agent_types=("researcher",), session_limit=8)
    cluster.write_liveness("agent-a")
    cluster.write_liveness("agent-z")
    await partitions.reconcile()
    assert await cluster.owners() == {0: (OWNED, "agent-a"), 1: (OWNED, "agent-z")}

    # t=6: agent-z (loses lexicographic tie against agent-a) opens a session in unowned partition 9.
    # C01: ensure_partitions assigns ONLY partition 9, and assigns it to agent-z so sessions.open succeeds.
    cluster.advance(1)
    agent_p9 = cluster.agent_in_partition(9, prefix="claimz")
    reply = await sessions.open(cluster.open_frame("agent-z", agent_p9))
    assert reply["outcome"] == "ok"
    assert await cluster.owners() == {0: (OWNED, "agent-a"), 1: (OWNED, "agent-z"), 9: (OWNED, "agent-z")}

    # t=7: agent-m joins (extends quiet window to t=12) -> immediately gets 1 starter partition (2).
    cluster.advance(1)
    cluster.issue_host("agent-m", roles=("worker_host",), agent_types=("researcher",), session_limit=8)
    cluster.write_liveness("agent-a")
    cluster.write_liveness("agent-m")
    cluster.write_liveness("agent-z")
    await partitions.reconcile()
    assert await cluster.owners() == {
        0: (OWNED, "agent-a"),
        1: (OWNED, "agent-z"),
        2: (OWNED, "agent-m"),
        9: (OWNED, "agent-z"),
    }

    # t=11 (still inside quiet window): still settling, no rebalance handovers.
    cluster.advance(4)
    await partitions.reconcile()
    assert len(await cluster.owners()) == 4
    assert released_writes == []

    # t=12 (quiet window expires): all remaining 8 partitions spread evenly in one pass -> 4 each, 0 handovers.
    cluster.advance(1)
    await partitions.reconcile()
    owners = await cluster.owners()
    assert len(owners) == 12
    assert all(state == OWNED for state, _host in owners.values())
    counts = {h: sum(1 for _s, owner in owners.values() if owner == h) for h in ("agent-a", "agent-m", "agent-z")}
    assert counts == {"agent-a": 4, "agent-m": 4, "agent-z": 4}
    assert owners[9] == (OWNED, "agent-z")
    assert released_writes == []


@pytest.mark.asyncio
async def test_startup_settle_max_wait_cap_single_host_and_established_cluster_restart(
    tmp_path: Path,
) -> None:
    """A1 + A2: max_wait caps continuous host joins, single-host settles cleanly, and restarting on an
    already-owned cluster skips startup settle immediately."""

    # 1. Continuous staggered joins capped by max_wait=6s (settle=4s).
    cluster = _ClusterFixture(tmp_path / "maxwait", partitions=6)
    _s, partitions = cluster.make_services(
        credentials_enforced=False,
        initial_spread_settle_seconds=4.0,
        initial_spread_max_wait_seconds=6.0,
    )
    for idx in range(3):
        runtime = f"worker-{idx + 1}"
        cluster.issue_host(runtime, roles=("worker_host",), agent_types=("researcher",))
        cluster.write_liveness(runtime)
        await partitions.reconcile()
        assert len(await cluster.owners()) == idx + 1
        cluster.advance(2.5)  # total elapsed at loop end: 0, 2.5, 5.0 (then 7.5 > max_wait=6.0)

    # At t=7.5 (> max_wait=6.0 despite last join at t=5.0 + settle=4.0 = 9.0), remaining partitions spread.
    await partitions.reconcile()
    owners = await cluster.owners()
    assert len(owners) == 6
    assert {h: sum(1 for _s, owner in owners.values() if owner == h) for h in ("worker-1", "worker-2", "worker-3")} == {
        "worker-1": 2,
        "worker-2": 2,
        "worker-3": 2,
    }

    # 2. Restarting PartitionService on an already-owned cluster marks settled immediately.
    _s2, restarted = cluster.make_services(
        credentials_enforced=False,
        initial_spread_settle_seconds=5.0,
        initial_spread_max_wait_seconds=30.0,
    )
    await restarted.reconcile()
    assert restarted._spread_settled is True
    assert restarted._active_spread_deadline() is None

    # 3. Single-host deployment with settle > 0 gets 1 starter partition immediately, then all on expiry.
    single = _ClusterFixture(tmp_path / "single", partitions=4)
    single.issue_host("solo-1", roles=("worker_host",), agent_types=("researcher",))
    single.write_liveness("solo-1")
    _s3, solo_parts = single.make_services(
        credentials_enforced=False,
        initial_spread_settle_seconds=5.0,
        initial_spread_max_wait_seconds=30.0,
    )
    await solo_parts.reconcile()
    assert await single.owners() == {0: (OWNED, "solo-1")}
    single.advance(5.0)
    await solo_parts.reconcile()
    assert await single.owners() == {p: (OWNED, "solo-1") for p in range(4)}


@pytest.mark.asyncio
async def test_reverse_empty_rebalance_recent_grace_and_no_overlapping_release_invariant(
    tmp_path: Path,
) -> None:
    """A2 + C04 + F2: A zero-partition late joiner receives its first empty partition immediately
    (highest partition downward) even during empty_rebalance_grace_seconds; once it owns >= 1 partition,
    remaining recent empty partitions defer until grace expiry (scheduling _rebalance_grace_wakeup_at),
    then release highest-downward strictly one connected handover at a time per host."""

    cluster = _ClusterFixture(tmp_path / "rev-rebalance", partitions=6)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    _s, partitions = cluster.make_services(
        credentials_enforced=True,
        instant_revocation=True,
        reconcile_interval_seconds=60.0,
        empty_rebalance_grace_seconds=10.0,
    )
    await partitions.reconcile()
    assert await cluster.owners() == {p: (OWNED, "worker-1") for p in range(6)}

    # Late joiner arrives 3s after initial assignment (< 10s grace) with 0 partitions:
    # F2 guarantees zero-partition receivers immediately get the highest empty partition (5),
    # strictly 1 connected release at a time, preserving partition 0 on worker-1.
    cluster.advance(3)
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    owners = await cluster.owners()
    released = [p for p, (state, _host) in owners.items() if state == RELEASED]
    assert released == [5]
    assert owners[0] == (OWNED, "worker-1")

    # Another reconcile while partition 5 is still RELEASED must NOT start a second overlapping release.
    await partitions.reconcile()
    owners_still = await cluster.owners()
    assert [p for p, (state, _host) in owners_still.items() if state == RELEASED] == [5]

    # Complete step 3 for partition 5 at t=4s -> moves to worker-2!
    # Now worker-2 owns 1 partition (no longer zero-owned), so remaining recent empty partitions (0..4)
    # are deferred until t=10s grace expiry, and _rebalance_grace_wakeup_at schedules wakeup in ~6s (not 60s!).
    old_key = cluster.host_keys["worker-1"].nats_public_key
    cluster.advance(1)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
    cluster.confirm_nats_revocation(old_key)
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    await partitions.reconcile()
    owners_after_first = await cluster.owners()
    assert owners_after_first[5] == (OWNED, "worker-2")
    assert [p for p, (state, _host) in owners_after_first.items() if state == RELEASED] == []
    assert partitions._rebalance_grace_wakeup_at is not None
    assert 5.5 <= partitions._next_reconcile_timeout() <= 6.5

    # Once grace expires (t=10s+): next rebalance starts partition 4 (highest remaining) and clears wakeup!
    cluster.advance(7)
    await partitions.reconcile()
    owners_after_grace = await cluster.owners()
    assert owners_after_grace[5] == (OWNED, "worker-2")
    assert [p for p, (state, _host) in owners_after_grace.items() if state == RELEASED] == [4]
    assert partitions._rebalance_grace_wakeup_at is None


@pytest.mark.asyncio
async def test_reconcile_loop_wakes_at_settle_deadline_and_stops_promptly(tmp_path: Path) -> None:
    """C06 + Constraint: PartitionService.run wakes at the settle deadline even when reconcile_interval_seconds
    is 60s, and setting stop while settling exits immediately without waiting for either timer."""

    cluster = _ClusterFixture(tmp_path / "loop-wake", partitions=4)
    base_now = cluster.now
    base_mono = asyncio.get_running_loop().time()
    cluster.clock = lambda: base_now + timedelta(seconds=asyncio.get_running_loop().time() - base_mono)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    _s, partitions = cluster.make_services(
        credentials_enforced=False,
        reconcile_interval_seconds=60.0,
        initial_spread_settle_seconds=0.2,
        initial_spread_max_wait_seconds=1.0,
    )
    stop = asyncio.Event()
    run_task = asyncio.create_task(partitions.run(stop))
    try:
        deadline = asyncio.get_running_loop().time() + 2.0
        while len(await cluster.owners()) < 4:
            if asyncio.get_running_loop().time() >= deadline:
                raise AssertionError(f"Expected all 4 partitions assigned after 0.2s settle, got {await cluster.owners()}")
            await asyncio.sleep(0.02)
        owners = await cluster.owners()
        assert len(owners) == 4
        assert sum(1 for _s, h in owners.values() if h == "worker-1") == 2
        assert sum(1 for _s, h in owners.values() if h == "worker-2") == 2
    finally:
        stop.set()
        await asyncio.wait_for(run_task, timeout=2.0)

    # Verify stop exits immediately during an active long settle window (no stall on settle or reconcile_interval).
    cluster2 = _ClusterFixture(tmp_path / "loop-stop", partitions=4)
    base_now2 = cluster2.now
    base_mono2 = asyncio.get_running_loop().time()
    cluster2.clock = lambda: base_now2 + timedelta(seconds=asyncio.get_running_loop().time() - base_mono2)
    cluster2.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster2.write_liveness("worker-1")
    _s2, partitions2 = cluster2.make_services(
        credentials_enforced=False,
        reconcile_interval_seconds=60.0,
        initial_spread_settle_seconds=30.0,
        initial_spread_max_wait_seconds=60.0,
    )
    stop2 = asyncio.Event()
    run_task2 = asyncio.create_task(partitions2.run(stop2))
    await asyncio.sleep(0.05)
    assert len(await cluster2.owners()) == 1
    t0 = asyncio.get_running_loop().time()
    stop2.set()
    await asyncio.wait_for(run_task2, timeout=1.0)
    assert (asyncio.get_running_loop().time() - t0) < 0.5


@pytest.mark.asyncio
async def test_c08_settle_window_closes_when_only_occupied_unowned_partitions_remain(tmp_path: Path) -> None:
    """C08: When every empty unowned partition is assigned during settle and only occupied unowned
    partitions remain (waiting for a compatible host), the settle window closes so _next_reconcile_timeout
    never spins at 0.0."""

    cluster = _ClusterFixture(tmp_path / "c08-occupied", partitions=2)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")

    # Seed an occupied placement in partition 1 requiring a lead_host/TeamArchitect that is not yet online.
    lead_agent = cluster.agent_in_partition(1, prefix="leadc08")
    p_key = placement_key(TEAM, lead_agent)
    doc = cluster.records.signed(
        PLACEMENT,
        p_key,
        {
            "team": TEAM,
            "agent": lead_agent,
            "agent_type": MANAGER_AGENT_TYPE,
            "host": "lead-gone",
            "host_epoch": 1,
            "definition_sha256": DEFINITION_SHA,
            "placed_at": format_timestamp(cluster.now),
            "reason": "initial",
            "handed_over": True,
        },
        sequence=1,
        issued_at=cluster.now,
    )
    await cluster.records.put(PLACEMENT, p_key, doc)

    _s, partitions = cluster.make_services(
        credentials_enforced=False,
        reconcile_interval_seconds=12.0,
        initial_spread_settle_seconds=5.0,
        initial_spread_max_wait_seconds=30.0,
    )
    # First reconcile starts settle and assigns starter partition 0 (the only empty partition) to worker-1.
    await partitions.reconcile()
    assert await cluster.owners() == {0: (OWNED, "worker-1")}

    # Next reconcile past the settle deadline: no empty unowned partitions remain, only occupied partition 1.
    cluster.advance(10.0)
    await partitions.reconcile()
    assert partitions._spread_settled is True
    assert partitions._active_spread_deadline() is None
    assert partitions._next_reconcile_timeout() == 12.0


@pytest.mark.asyncio
async def test_host_lost_release_logs_one_summary_warning_per_host_and_handles_partial_failure_c01(
    tmp_path: Path, caplog
) -> None:
    """C01: _release_host_all_locked logs per-partition details at DEBUG and one summary WARNING per lost host
    with distinct host_epochs, including already-put partitions if a later cert reload raises."""

    import logging

    cluster = _ClusterFixture(tmp_path / "c01-summary", partitions=4)
    cluster.issue_host("worker-lost", roles=("worker_host",), agent_types=("researcher",))
    # Seed partitions 0,1 at host_epoch=1 and partitions 2,3 at host_epoch=2 for worker-lost.
    for partition, epoch in ((0, 1), (1, 1), (2, 2), (3, 2)):
        key = partition_owner_key(TEAM, partition)
        doc = cluster.records.signed(
            PARTITION_OWNER,
            key,
            {
                "team": TEAM,
                "partition": partition,
                "state": OWNED,
                "host": "worker-lost",
                "host_epoch": epoch,
                "assigned_at": format_timestamp(cluster.now),
                "reason": "initial",
            },
            sequence=1,
            issued_at=cluster.now,
        )
        await cluster.records.put(PARTITION_OWNER, key, doc)

    _sessions, partitions = cluster.make_services(credentials_enforced=False)

    # Zero-partition host produces no summary warning.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        assert await partitions.release_cut_off_host("worker-none", reason="host_lost") == []
    assert not [r for r in caplog.records if "partitions_released_host_lost" in r.getMessage()]

    # Releasing 4 partitions emits 1 summary WARNING with count, partitions, and distinct host_epochs, plus 4 DEBUG lines.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        released = await partitions.release_cut_off_host("worker-lost", reason="host_lost")
    assert released == [0, 1, 2, 3]
    summary_warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "event=partitions_released_host_lost" in r.getMessage()
    ]
    assert len(summary_warnings) == 1
    summary_msg = summary_warnings[0].getMessage()
    assert f"team={TEAM}" in summary_msg
    assert "host=worker-lost" in summary_msg
    assert "count=4" in summary_msg
    assert "partitions=0,1,2,3" in summary_msg
    assert "host_epochs=1,2" in summary_msg
    assert "reason=host_lost" in summary_msg

    per_partition_warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "event=partition_released_host_lost" in r.getMessage()
    ]
    assert per_partition_warnings == []
    per_partition_debugs = [
        r for r in caplog.records
        if r.levelno == logging.DEBUG and "event=partition_released_host_lost" in r.getMessage()
    ]
    assert len(per_partition_debugs) == 4

    # Re-calling when already RELEASED emits no duplicate summary warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert await partitions.release_cut_off_host("worker-lost", reason="host_lost") == []
    assert not [r for r in caplog.records if "partitions_released_host_lost" in r.getMessage()]

    # Partial failure after records.put succeeds: _load_host_certificates raises post-put on partition 0,
    # and the finally block still logs the summary WARNING containing partition 0 and its host_epoch.
    cluster2 = _ClusterFixture(tmp_path / "c01-partial", partitions=2)
    cluster2.issue_host("worker-partial", roles=("worker_host",), agent_types=("researcher",))
    for partition in (0, 1):
        key = partition_owner_key(TEAM, partition)
        doc = cluster2.records.signed(
            PARTITION_OWNER,
            key,
            {
                "team": TEAM,
                "partition": partition,
                "state": OWNED,
                "host": "worker-partial",
                "host_epoch": 3,
                "assigned_at": format_timestamp(cluster2.now),
                "reason": "initial",
            },
            sequence=1,
            issued_at=cluster2.now,
        )
        await cluster2.records.put(PARTITION_OWNER, key, doc)

    _s2, partitions2 = cluster2.make_services(credentials_enforced=False)
    real_load_certs = partitions2._load_host_certificates
    load_calls = 0

    async def fail_after_first_put(runtime: str, now: datetime) -> list[Any]:
        nonlocal load_calls
        load_calls += 1
        if load_calls == 2:
            raise RuntimeError("certificate reload failed after put")
        return await real_load_certs(runtime, now)

    partitions2._load_host_certificates = fail_after_first_put  # type: ignore[method-assign]
    caplog.clear()
    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="certificate reload failed after put"):
        await partitions2.release_cut_off_host("worker-partial", reason="host_lost")
    partial_warnings = [
        r for r in caplog.records
        if r.levelno == logging.WARNING and "event=partitions_released_host_lost" in r.getMessage()
    ]
    assert len(partial_warnings) == 1
    partial_msg = partial_warnings[0].getMessage()
    assert "host=worker-partial" in partial_msg
    assert "count=1" in partial_msg
    assert "partitions=0" in partial_msg
    assert "host_epochs=3" in partial_msg
    assert (await cluster2.owners())[0] == (RELEASED, "worker-partial")


@pytest.mark.asyncio
async def test_partition_maintain_emits_debug_per_key_and_one_info_summary(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: PartitionService.maintain logs per-key at DEBUG, emits one INFO summary when count > 0 (also on partial failure), and zero INFO when count == 0."""

    import logging

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    _sessions, partitions = cluster.make_services(credentials_enforced=False)
    await partitions.reconcile()

    # Renew team-services cert to epoch 2, then run maintain() -> 4 partition owners re-signed from epoch 1 -> 2.
    cluster.ts_identity = cluster.issue_host("team-services", roles=("team_services",), agent_types=(), session_limit=0)
    with caplog.at_level(logging.DEBUG, logger="team_services.partitions"):
        await partitions.maintain()
    info_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug_msgs = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(info_msgs) == 1
    assert "event=partition_owners_signed_again" in info_msgs[0]
    assert "count=4" in info_msgs[0]
    assert "previous_epochs=1" in info_msgs[0]
    assert "membership_epoch=2" in info_msgs[0]
    assert sum(1 for m in debug_msgs if "event=partition_owner_signed_again" in m) == 4

    # Running maintain() again at epoch 2 -> zero re-signs, zero INFO lines.
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="team_services.partitions"):
        await partitions.maintain()
    assert [r for r in caplog.records if r.levelno == logging.INFO] == []

    # Renew team-services cert to epoch 3, fail put on the 3rd partition -> finally still logs INFO summary with count=2.
    cluster.ts_identity = cluster.issue_host("team-services", roles=("team_services",), agent_types=(), session_limit=0)
    puts_seen = 0

    async def fail_on_third_put(_record: str, _key: str, _doc: Any) -> None:
        nonlocal puts_seen
        puts_seen += 1
        if puts_seen == 3:
            raise RuntimeError("transient kv failure during maintain")

    cluster.records.before_put_hook = fail_on_third_put
    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger="team_services.partitions"):
        with pytest.raises(RuntimeError, match="transient kv failure during maintain"):
            await partitions.maintain()
    cluster.records.before_put_hook = None
    partial_infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(partial_infos) == 1
    assert "event=partition_owners_signed_again" in partial_infos[0]
    assert "count=2" in partial_infos[0]
    assert "previous_epochs=2" in partial_infos[0]
    assert "membership_epoch=3" in partial_infos[0]


@pytest.mark.asyncio
async def test_reconcile_loop_logs_single_timeout_as_concise_warning_and_escalates_repeated_or_other_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A3: _reconcile_loop logs a single transient timeout as WARNING without traceback, resets on success, and escalates consecutive timeouts (>= 2) or non-timeout errors to ERROR with traceback."""

    import logging
    from nats.errors import TimeoutError as NatsTimeoutError

    cluster = _ClusterFixture(tmp_path, partitions=2)
    _sessions, partitions = cluster.make_services(credentials_enforced=False, reconcile_interval_seconds=0.01)

    outcomes: list[Any] = [
        NatsTimeoutError(),      # 1st failure (single transient timeout) -> concise WARNING, no traceback
        None,                    # success -> resets consecutive_failures to 0
        asyncio.TimeoutError(),  # 1st failure after reset -> concise WARNING, no traceback
        NatsTimeoutError(),      # 2nd consecutive timeout -> ERROR with traceback
        None,                    # success -> resets consecutive_failures to 0
        RuntimeError("boom"),    # non-timeout error on 1st failure -> ERROR with traceback
    ]
    stop = asyncio.Event()
    calls = 0

    async def scripted_reconcile() -> None:
        nonlocal calls
        if calls >= len(outcomes):
            stop.set()
            return
        outcome = outcomes[calls]
        calls += 1
        if calls >= len(outcomes):
            stop.set()
        if isinstance(outcome, BaseException):
            raise outcome

    partitions.reconcile = scripted_reconcile  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="team_services.partitions"):
        await asyncio.wait_for(partitions._reconcile_loop(stop), timeout=5.0)

    warn_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    err_records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(warn_records) == 2
    for rec in warn_records:
        assert "event=partition_reconcile_timeout" in rec.getMessage()
        assert "consecutive_failures=1" in rec.getMessage()
        assert rec.exc_info is None

    assert len(err_records) == 2
    assert "event=partition_reconcile_failed" in err_records[0].getMessage()
    assert "consecutive_failures=2" in err_records[0].getMessage()
    assert err_records[0].exc_info is not None
    assert "event=partition_reconcile_failed" in err_records[1].getMessage()
    assert "consecutive_failures=1" in err_records[1].getMessage()
    assert err_records[1].exc_info is not None

    # C09: initial reconcile timeout in run() logs concise WARNING and carries count=1 into _reconcile_loop
    # so a consecutive loop timeout escalates immediately to ERROR with traceback (consecutive_failures=2).
    caplog.clear()
    cluster2 = _ClusterFixture(tmp_path / "c09-run", partitions=2)
    _s2, partitions2 = cluster2.make_services(credentials_enforced=False, reconcile_interval_seconds=0.01)
    stop2 = asyncio.Event()
    run_calls = 0

    async def two_timeouts() -> None:
        nonlocal run_calls
        run_calls += 1
        if run_calls >= 2:
            stop2.set()
        raise NatsTimeoutError()

    partitions2.reconcile = two_timeouts  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="team_services.partitions"):
        await asyncio.wait_for(partitions2.run(stop2), timeout=5.0)
    run_warns = [r for r in caplog.records if r.levelno == logging.WARNING and "partition_reconcile_timeout" in r.getMessage()]
    run_errs = [r for r in caplog.records if r.levelno == logging.ERROR and "partition_reconcile_failed" in r.getMessage()]
    assert len(run_warns) == 1 and "consecutive_failures=1" in run_warns[0].getMessage() and run_warns[0].exc_info is None
    assert len(run_errs) == 1 and "consecutive_failures=2" in run_errs[0].getMessage() and run_errs[0].exc_info is not None
