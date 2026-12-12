"""Unit and live tests for Checkpoint 3: cross-process signed NATS revocations signal (A4, C07)
and bounded JetStream KV 503 No Responders retry during account reloads (A5, #192 F16).
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import stat
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from nats.errors import AuthorizationError, ConnectionClosedError, NoRespondersError, TimeoutError as NatsTimeoutError
from nats.js.errors import (
    BadRequestError,
    KeyNotFoundError,
    KeyWrongLastSequenceError,
    NoStreamResponseError,
    ServiceUnavailableError,
)

from custom_messages.wire.encoding import b64url, format_timestamp
from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS
from custom_messages.wire.partitions import OWNED, RELEASED, account_mappings
from custom_messages.wire.queues import QueueLimits
from custom_transport.nats_adapter import NatsJwtCredentialSource, NatsTransportAdapter, NatsTransportConfig
from custom_transport.protocol1 import host_keys
from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
from custom_transport.protocol1.bucket_reads import (
    is_transient_kv_no_responders,
    is_transient_kv_timeout,
    list_keys,
    retry_kv_no_responders,
)
from custom_transport.protocol1.host_keys import AuthorityKeys
from custom_transport.protocol1.host_runtime import TEAM_SERVICES_RUNTIME, MessageHost
from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
from custom_transport.protocol1.nats_jwt import NatsSigningKey
from custom_transport.protocol1.nats_operator import (
    AUTHORITY_SYS_RUNTIME,
    ensure_bundled_nats_operator_keys,
    sign_authority_user_jwt,
    sign_system_user_jwt,
    write_host_bootstrap_nats_credential,
)
from custom_transport.protocol1.nats_revocations_signal import (
    DEFAULT_SIGNAL_RETENTION_SECONDS,
    NatsRevocationsSignalError,
    NatsRevocationsSignalReader,
    read_verified_nats_revocations_signal,
    write_nats_revocations_signal,
)
from custom_transport.protocol1.state_records import StateRecords
from custom_transport.protocol1.trust_state import PersistentTrustStore
from installation_authority.expected_hosts import ExpectedHost, write_expected_hosts
from installation_authority.revocation import AccountBaseClaims, OperatorModeRevoker, RevocationOutcome
from installation_authority.service import InstallationAuthority
from runtime_settings.instance_layout import InstanceLayout
from runtime_settings.transport import QueueSettings
from team_services.lock import SingleInstanceLock
from team_services.partitions import PartitionService
from team_services.process import team_services_profile
from tests.test_nats_operator_auth_and_rotation import _start_operator_nats, _stop_proc, needs_nats_server
from tests.test_team_services_partitions import _ClusterFixture

INSTALLATION = "install_cp3_test"
TEAM = "team_cp3"
PARTITIONS = 4
_QUEUES = QueueSettings(partitions=PARTITIONS)
QUEUE_LIMITS = QueueLimits(
    max_bytes=_QUEUES.max_bytes.model_dump(),
    max_messages_per_subject=_QUEUES.max_messages_per_subject,
    replicas=1,
)


def _fresh_user_key() -> str:
    return NatsSigningKey.generate("user").public_key


def _current_time() -> datetime:
    """Real wall-clock time, to the second.

    Signal readers check a signal's lifetime against the real clock, so a test that
    signs a signal must sign it "now"; a fixed date makes the test fail once that
    date is more than one signal lifetime in the past.
    """

    return datetime.now(timezone.utc).replace(microsecond=0)


def _make_trust_fixture(tmp_path: Path) -> tuple[AuthorityKeys, PersistentTrustStore, datetime]:
    now = _current_time()
    priv = Ed25519PrivateKey.generate()
    pub = b64url(priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    authority = AuthorityKeys(INSTALLATION, "auth-key-cp3", priv)
    bundle = BootstrapBundle(INSTALLATION, ((authority.key_id, pub),), partitions=PARTITIONS)
    trust = PersistentTrustStore.open(bundle, tmp_path / "trust", now)
    return authority, trust, now


# -- Cross-process signed NATS revocations signal tests ------------------------------------------


def test_nats_revocations_signal_roundtrip_permissions_and_pruning(tmp_path: Path) -> None:
    authority, trust, now = _make_trust_fixture(tmp_path)
    path = tmp_path / "trust" / "nats-revocations.json"
    k_live = _fresh_user_key()
    k_past_jwt_but_within_cert = _fresh_user_key()
    k_beyond_retention = _fresh_user_key()
    live_ts = int(now.timestamp()) + 300
    # Expired JWT (> 908s ago) but still inside the 30-day certificate retention horizon (C18): MUST be retained!
    past_jwt_ts = int(now.timestamp()) - 3600
    # Beyond 30-day certificate retention horizon: pruned.
    beyond_retention_ts = int(now.timestamp()) - DEFAULT_SIGNAL_RETENTION_SECONDS - 1

    write_nats_revocations_signal(
        path,
        authority,
        sequence=10,
        supports_instant_revocation=True,
        confirmed_revocations={
            k_live: live_ts,
            k_past_jwt_but_within_cert: past_jwt_ts,
            k_beyond_retention: beyond_retention_ts,
        },
        now=now,
    )

    assert stat.S_IMODE(os.lstat(path).st_mode) == 0o600
    verified = read_verified_nats_revocations_signal(path, trust, INSTALLATION)
    assert verified.installation == INSTALLATION
    assert verified.key_id == authority.key_id
    assert verified.sequence == 10
    assert verified.supports_instant_revocation is True
    assert dict(verified.confirmed_revocations) == {
        k_live: live_ts,
        k_past_jwt_but_within_cert: past_jwt_ts,
    }

    reader = NatsRevocationsSignalReader(path, trust, INSTALLATION)
    assert reader.is_revoked(k_live) is True
    assert reader.is_revoked(k_past_jwt_but_within_cert) is True
    assert reader.is_revoked(k_beyond_retention) is False
    assert reader.changed() is False


@pytest.mark.asyncio
async def test_c18_signal_retains_prior_epoch_keys_past_jwt_expiry_for_second_handover(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C18: after K1's short JWT expires (>908s), K1 remains in trust/nats-revocations.json so a second
    handover (K2 -> K3) on the same host still completes promptly while epoch 1's 30-day cert is active."""

    cluster = _ClusterFixture(tmp_path, partitions=4)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")

    lifetime = 900
    confirmed: dict[str, int] = {}
    seq = 0

    def _write_signal() -> None:
        nonlocal seq
        seq = max(seq + 1, int(cluster.now.timestamp() * 1000))
        write_nats_revocations_signal(
            cluster.nats_revocations_path,
            cluster.authority_keys,
            sequence=seq,
            supports_instant_revocation=True,
            confirmed_revocations=confirmed,
            now=cluster.now,
        )

    _write_signal()
    sessions, partitions = cluster.make_services(
        credentials_enforced=True,
        credential_lifetime_seconds=lifetime,
        instant_revocation=True,
    )
    await partitions.reconcile()
    initial_owners = await cluster.owners()
    w1_parts = sorted(p for p, (_s, h) in initial_owners.items() if h == "worker-1")
    w2_parts = sorted(p for p, (_s, h) in initial_owners.items() if h == "worker-2")
    assert len(w1_parts) == 2 and len(w2_parts) == 2
    p1, p2 = w1_parts[0], w1_parts[1]
    k1 = cluster.host_keys["worker-1"].nats_public_key

    # Occupy worker-2's initial partitions so handover 1 does not trigger an empty-partition rebalance
    # off worker-2 (this fixture does not simulate the rebalance source's step-3 key rotation).
    for part in w2_parts:
        reply = await sessions.open(cluster.open_frame("worker-2", cluster.agent_in_partition(part)))
        assert reply["outcome"] == "ok"

    # Handover 1: worker-1 rotates K1 -> K2; K1 is revoked with realistic short JWT-bounded revoke_until = t0 + 900.
    with caplog.at_level(logging.WARNING, logger="team_services.partitions"):
        assert await partitions.release_partition(p1, reason="operator", target_host="worker-2") is True
        cluster.advance(5)
        cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
        k2 = cluster.host_keys["worker-1"].nats_public_key
        confirmed[k1] = int(cluster.now.timestamp()) + lifetime
        _write_signal()
        cluster.write_liveness("worker-1")
        cluster.write_liveness("worker-2")
        await partitions.reconcile()
        owners_after_h1 = await cluster.owners()
        assert owners_after_h1[p1] == (OWNED, "worker-2")
        assert owners_after_h1[p2] == (OWNED, "worker-1")
        # Pin C05: no partition was placed into RELEASED with reason="rebalanced" after handover 1.
        for p in range(4):
            stored = await cluster.records.read_report(
                "partition_owner", f"team_alpha.partition.{p}", now=cluster.now
            )
            assert stored is not None
            assert not (stored.record.body.state == RELEASED and stored.record.body.reason == "rebalanced")

        # Advance well past K1's JWT expiry + CLOCK_SKEW_SECONDS (e.g. +1800s), while epoch 1's 30-day cert is still active!
        cluster.advance(lifetime + CLOCK_SKEW_SECONDS + 900)
        cluster.write_liveness("worker-1")
        cluster.write_liveness("worker-2")

        # Handover 2: worker-1 releases p2, rotates K2 -> K3, and authority revokes K2 and rewrites signal.
        assert await partitions.release_partition(p2, reason="operator", target_host="worker-2") is True
        cluster.advance(5)
        cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
        confirmed[k2] = int(cluster.now.timestamp()) + lifetime
        _write_signal()
        cluster.write_liveness("worker-1")
        cluster.write_liveness("worker-2")

        # K1 MUST still be present in the freshly written signal so handover 2 completes promptly without stalling 908s!
        verified = read_verified_nats_revocations_signal(
            cluster.nats_revocations_path, cluster.trust, cluster.authority_keys.installation
        )
        assert k1 in verified.confirmed_revocations and k2 in verified.confirmed_revocations
        await partitions.reconcile()
        final_owners = await cluster.owners()
        assert final_owners[p1] == (OWNED, "worker-2")
        assert final_owners[p2] == (OWNED, "worker-2")
    assert "event=partitions_released_host_lost" not in caplog.text
    assert "host_lost" not in caplog.text


@pytest.mark.asyncio
async def test_c19_startup_revocations_synced_recovers_on_expiry_upkeep_and_live_revoke(tmp_path: Path) -> None:
    """C19: after a failed startup re-sync, _startup_revocations_synced recovers both (1) via upkeep() after
    startup keys expire, and (2) immediately when a live _revoke_nats_key() confirms all active keys."""

    from datetime import timedelta

    layout = InstanceLayout.at(tmp_path / "instance-1")
    authority_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    auth_host_keys, _ = host_keys.ensure_host_keys(layout, AUTHORITY_RUNTIME)
    now = [datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)]
    bundle = BootstrapBundle(INSTALLATION, ((authority_keys.key_id, authority_keys.public_key_text),), partitions=PARTITIONS)
    trust = PersistentTrustStore.open(bundle, layout.host_trust_dir(AUTHORITY_RUNTIME), now[0])

    k1 = _fresh_user_key()
    k2 = _fresh_user_key()

    class _CumulativeRevoker:
        def __init__(self) -> None:
            self.fail = False

        @property
        def supports_instant_revocation(self) -> bool:
            return True

        async def revoke(
            self,
            nats_public_key: str,
            *,
            revoke_until: int,
            all_revocations: Any = None,
            prune_before: Any = None,
        ) -> RevocationOutcome:
            if self.fail:
                return RevocationOutcome(revoked=False, revoked_at=revoke_until, detail="simulated outage")
            confirmed_map = {str(k): int(v) for k, v in (all_revocations or {}).items()}
            confirmed_map[nats_public_key] = max(confirmed_map.get(nats_public_key, 0), int(revoke_until))
            return RevocationOutcome(revoked=True, revoked_at=revoke_until, confirmed_revocations=confirmed_map)

    # Path 1: startup sync fails on k1; before upkeep runs, k1 expires -> upkeep() MUST clear the latch and rewrite signal!
    revoker1 = _CumulativeRevoker()
    auth1 = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=PARTITIONS,
        queues=QUEUE_LIMITS,
        clock=lambda: now[0],
        revoker=revoker1,
    )
    auth1._trust = trust
    k1_ts = int(now[0].timestamp()) + 30
    auth1._ledger.record_confirmed_nats_revocation(k1, k1_ts)
    auth1._startup_revocations_synced = False
    async with auth1._issue_lock:
        auth1._write_nats_revocations_signal(now[0])
    sig_before = read_verified_nats_revocations_signal(layout.trust_nats_revocations_path, trust, INSTALLATION)
    assert dict(sig_before.confirmed_revocations) == {}

    # Advance past k1_ts + CLOCK_SKEW_SECONDS so _active_nats_revocations becomes empty, then call upkeep()!
    now[0] = now[0] + timedelta(seconds=60)
    # Prevent unrelated upkeep steps (revocations/own/forget/dlq/pools) from needing NATS.
    auth1._revocations = {"issued_at": format_timestamp(now[0])}
    auth1._forgotten_at = now[0]
    auth1._dlq_swept_at = now[0]
    await auth1.upkeep(now[0])
    assert auth1._startup_revocations_synced is True
    sig_after_upkeep = read_verified_nats_revocations_signal(layout.trust_nats_revocations_path, trust, INSTALLATION)
    assert sig_after_upkeep.sequence > sig_before.sequence
    assert dict(sig_after_upkeep.confirmed_revocations) == {k1: k1_ts}

    # Path 2: startup sync failed on k1 (still unexpired); live handover revokes k2 (pushing k1+k2) ->
    # _startup_revocations_synced flips True immediately and signal contains both k1 and k2!
    layout2 = InstanceLayout.at(tmp_path / "instance-2")
    auth_keys2, _ = host_keys.ensure_authority_keys(layout2, INSTALLATION)
    auth_host_keys2, _ = host_keys.ensure_host_keys(layout2, AUTHORITY_RUNTIME)
    now2 = datetime(2026, 12, 4, 13, 0, tzinfo=timezone.utc)
    bundle2 = BootstrapBundle(INSTALLATION, ((auth_keys2.key_id, auth_keys2.public_key_text),), partitions=PARTITIONS)
    trust2 = PersistentTrustStore.open(bundle2, layout2.host_trust_dir(AUTHORITY_RUNTIME), now2)
    revoker2 = _CumulativeRevoker()
    auth2 = InstallationAuthority(
        layout2,
        auth_keys2,
        auth_host_keys2,
        partitions=PARTITIONS,
        queues=QUEUE_LIMITS,
        clock=lambda: now2,
        revoker=revoker2,
    )
    auth2._trust = trust2
    k1_ts2 = int(now2.timestamp()) + 300
    k2_ts2 = int(now2.timestamp()) + 300
    auth2._ledger.record_confirmed_nats_revocation(k1, k1_ts2)
    auth2._startup_revocations_synced = False
    async with auth2._issue_lock:
        auth2._write_nats_revocations_signal(now2)
    assert dict(read_verified_nats_revocations_signal(layout2.trust_nats_revocations_path, trust2, INSTALLATION).confirmed_revocations) == {}

    outcome = await auth2._revoke_nats_key(k2, revoke_until=k2_ts2, now=now2)
    assert outcome.revoked is True
    assert auth2._startup_revocations_synced is True
    sig2 = read_verified_nats_revocations_signal(layout2.trust_nats_revocations_path, trust2, INSTALLATION)
    assert dict(sig2.confirmed_revocations) == {k1: k1_ts2, k2: k2_ts2}


def test_nats_revocations_signal_fails_closed_on_tamper_mode_symlink_wrong_install_and_external(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    authority, trust, now = _make_trust_fixture(tmp_path)
    path = tmp_path / "trust" / "nats-revocations.json"
    k1 = _fresh_user_key()
    k2 = _fresh_user_key()
    ts = int(now.timestamp()) + 300

    # Missing file -> fail closed with throttled warning.
    reader = NatsRevocationsSignalReader(path, trust, INSTALLATION, warning_throttle_seconds=60.0)
    with caplog.at_level(logging.WARNING):
        assert reader.is_revoked(k1) is False
        assert reader.is_revoked(k1) is False
    assert sum(1 for r in caplog.records if "nats_revocations_signal_missing" in r.message) == 1

    # Valid write -> reader recovers and reports k1 revoked.
    write_nats_revocations_signal(
        path,
        authority,
        sequence=100,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    assert reader.changed() is True
    assert reader.is_revoked(k1) is True

    # Non-0600 permissions -> rejected and fails closed.
    os.chmod(path, 0o644)
    assert reader.is_revoked(k1) is False
    with pytest.raises(NatsRevocationsSignalError):
        read_verified_nats_revocations_signal(path, trust, INSTALLATION)
    os.chmod(path, 0o600)
    assert reader.is_revoked(k1) is True

    # Tampered JSON payload (adding k2 without valid signature) -> rejected and fails closed.
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["confirmed_revocations"][k2] = ts
    path.write_text(json.dumps(raw), encoding="utf-8")
    os.chmod(path, 0o600)
    assert reader.is_revoked(k1) is False
    assert reader.is_revoked(k2) is False
    with pytest.raises(NatsRevocationsSignalError, match="signature"):
        read_verified_nats_revocations_signal(path, trust, INSTALLATION)

    # Symlink -> rejected and fails closed.
    real_target = tmp_path / "other.json"
    write_nats_revocations_signal(
        real_target,
        authority,
        sequence=101,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    path.unlink()
    os.symlink(real_target, path)
    assert reader.is_revoked(k1) is False
    path.unlink()

    # Wrong installation signed with unknown authority -> rejected.
    other_auth = AuthorityKeys("other_install", "auth-other", Ed25519PrivateKey.generate())
    write_nats_revocations_signal(
        path,
        other_auth,
        sequence=102,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    assert reader.is_revoked(k1) is False

    # External server mode (supports_instant_revocation=False) -> valid file, always False.
    write_nats_revocations_signal(
        path,
        authority,
        sequence=103,
        supports_instant_revocation=False,
        confirmed_revocations={k1: ts},
        now=now,
    )
    verified = read_verified_nats_revocations_signal(path, trust, INSTALLATION)
    assert verified.supports_instant_revocation is False
    assert dict(verified.confirmed_revocations) == {}
    assert reader.is_revoked(k1) is False


def test_nats_revocations_signal_rejects_sequence_rollback_and_same_seq_conflict(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    authority, trust, now = _make_trust_fixture(tmp_path)
    path = tmp_path / "trust" / "nats-revocations.json"
    k1 = _fresh_user_key()
    k2 = _fresh_user_key()
    ts = int(now.timestamp()) + 300

    # Create an older valid snapshot (seq=50) and a newer one (seq=200).
    old_snapshot = tmp_path / "old-seq-50.json"
    write_nats_revocations_signal(
        old_snapshot,
        authority,
        sequence=50,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    write_nats_revocations_signal(
        path,
        authority,
        sequence=200,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )

    reader = NatsRevocationsSignalReader(path, trust, INSTALLATION, warning_throttle_seconds=0.0)
    assert reader.is_revoked(k1) is True

    # Replay older signed file (seq=50 < 200) -> rollback rejected, fails closed!
    with caplog.at_level(logging.WARNING):
        path.write_bytes(old_snapshot.read_bytes())
        os.chmod(path, 0o600)
        assert reader.is_revoked(k1) is False
    assert any("nats_revocations_signal_rollback" in r.message for r in caplog.records)

    # Write conflicting payload at same highest sequence (seq=200 with k2 instead of k1) -> fails closed!
    write_nats_revocations_signal(
        path,
        authority,
        sequence=200,
        supports_instant_revocation=True,
        confirmed_revocations={k2: ts},
        now=now,
    )
    assert reader.is_revoked(k2) is False

    # Advance to seq=201 -> reader recovers cleanly.
    write_nats_revocations_signal(
        path,
        authority,
        sequence=201,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts, k2: ts},
        now=now,
    )
    assert reader.changed() is True
    assert reader.is_revoked(k1) is True
    assert reader.is_revoked(k2) is True


@pytest.mark.asyncio
async def test_partition_service_defaults_credentials_enforced_and_watcher_wakes_promptly(tmp_path: Path) -> None:
    """PartitionService defaults to credentials_enforced=True and _watch_nats_revocations completes handover promptly."""

    cluster = _ClusterFixture(tmp_path, partitions=2)
    cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",))
    cluster.issue_host("worker-2", roles=("worker_host",), agent_types=("researcher",))
    cluster.write_liveness("worker-1")
    cluster.write_liveness("worker-2")
    cluster.confirm_nats_revocation(supports_instant_revocation=True)

    # Instantiate PartitionService directly with defaults (verifying credentials_enforced defaults to True
    # and no is_nats_key_revoked parameter exists).
    sessions = SimpleNamespace(_changing=asyncio.Lock())
    partitions = PartitionService(
        cluster.records,  # type: ignore[arg-type]
        cluster.trust,
        cluster.authority_keys.installation,
        "team_alpha",
        sessions._changing,
        cluster.clock,
        credential_lifetime_seconds=3600,
        nats_revocations_path=cluster.nats_revocations_path,
        reconcile_interval_seconds=60.0,  # Long interval proves _watch_nats_revocations woke reconcile!
    )
    assert partitions.credentials_enforced is True

    stop = asyncio.Event()
    run_task = asyncio.create_task(partitions.run(stop))
    try:
        # Wait for initial reconcile to assign all partitions.
        deadline = asyncio.get_running_loop().time() + 3.0
        while len(await cluster.owners()) < 2:
            assert asyncio.get_running_loop().time() < deadline
            await asyncio.sleep(0.05)

        w1_parts = sorted(p for p, (_s, h) in (await cluster.owners()).items() if h == "worker-1")
        p_move = w1_parts[0]
        k1 = cluster.host_keys["worker-1"].nats_public_key

        assert await partitions.release_partition(p_move, reason="operator", target_host="worker-2") is True
        assert partitions._has_pending_releases is True
        cluster.advance(5)
        cluster.issue_host("worker-1", roles=("worker_host",), agent_types=("researcher",), new_nats_key=True)
        # Keep worker-1 draining after p_move finishes so empty-partition rebalancing does not immediately
        # open a second RELEASED handover on worker-2.
        cluster.write_liveness("worker-1", state="draining")
        cluster.write_liveness("worker-2")

        # Without revocation signal update, handover waits.
        await partitions.reconcile()
        assert (await cluster.owners())[p_move] == (RELEASED, "worker-1")

        # Write cross-process signed revocation signal: _watch_nats_revocations wakes reconcile well before 60s!
        cluster.confirm_nats_revocation(k1)
        deadline = asyncio.get_running_loop().time() + 2.0
        while (await cluster.owners()).get(p_move) != (OWNED, "worker-2"):
            assert asyncio.get_running_loop().time() < deadline, "PartitionService watcher did not wake on signal update"
            await asyncio.sleep(0.05)
        # All partitions are now OWNED on worker-2, so _has_pending_releases returns to False.
        assert partitions._has_pending_releases is False
    finally:
        stop.set()
        await run_task


def test_c07_authority_seeds_revocations_signal_sequence_across_restart_and_fails_closed_when_unsynced(
    tmp_path: Path,
) -> None:
    """C07: InstallationAuthority seeds sequence from existing verified signal on restart and advances monotonically."""

    layout = InstanceLayout.at(tmp_path / "instance")
    authority_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    auth_host_keys, _ = host_keys.ensure_host_keys(layout, AUTHORITY_RUNTIME)
    now = _current_time()
    pub = b64url(authority_keys.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    bundle = BootstrapBundle(INSTALLATION, ((authority_keys.key_id, pub),), partitions=PARTITIONS)
    trust = PersistentTrustStore.open(bundle, layout.host_trust_dir(AUTHORITY_RUNTIME), now)

    k1 = _fresh_user_key()
    ts = int(now.timestamp()) + 300
    # Pre-existing signal with a sequence HIGHER than int(now.timestamp() * 1000) (simulating slight clock step back).
    prior_seq = int(now.timestamp() * 1000) + 50_000
    write_nats_revocations_signal(
        layout.trust_nats_revocations_path,
        authority_keys,
        sequence=prior_seq,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    reader = NatsRevocationsSignalReader(layout.trust_nats_revocations_path, trust, INSTALLATION)
    assert reader.is_revoked(k1) is True

    class _InstantRevoker:
        @property
        def supports_instant_revocation(self) -> bool:
            return True

        async def revoke(self, nats_public_key: str, *, revoke_until: int, all_revocations: Any = None, prune_before: Any = None) -> RevocationOutcome:
            return RevocationOutcome(revoked=True, revoked_at=revoke_until, confirmed_revocations={nats_public_key: revoke_until})

    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=PARTITIONS,
        queues=QUEUE_LIMITS,
        clock=lambda: now,
        revoker=_InstantRevoker(),
    )
    authority._trust = trust
    authority._ledger.record_confirmed_nats_revocation(k1, ts)
    authority._seed_nats_revocations_signal_sequence()
    assert authority._nats_revocations_signal_sequence == prior_seq

    # If startup re-sync failed (_startup_revocations_synced=False), signal must publish empty confirmed map (fail-closed)
    # while STILL advancing sequence above prior_seq!
    authority._startup_revocations_synced = False
    authority._write_nats_revocations_signal(now)
    sig_unsynced = read_verified_nats_revocations_signal(layout.trust_nats_revocations_path, trust, INSTALLATION)
    assert sig_unsynced.sequence == prior_seq + 1
    assert dict(sig_unsynced.confirmed_revocations) == {}
    assert reader.is_revoked(k1) is False

    # Once startup re-sync succeeds, next write advances to prior_seq + 2 and restores confirmed revocation.
    authority._startup_revocations_synced = True
    authority._write_nats_revocations_signal(now)
    sig_synced = read_verified_nats_revocations_signal(layout.trust_nats_revocations_path, trust, INSTALLATION)
    assert sig_synced.sequence == prior_seq + 2
    assert dict(sig_synced.confirmed_revocations) == {k1: ts}
    assert reader.is_revoked(k1) is True


# -- #192 F16 bounded JetStream KV 503 No Responders retry tests ---------------------------------


def test_is_transient_kv_no_responders_classification() -> None:
    assert is_transient_kv_no_responders(NoRespondersError()) is True
    assert is_transient_kv_no_responders(NoStreamResponseError()) is True
    assert is_transient_kv_no_responders(ServiceUnavailableError()) is True

    # Real JetStream 503 API errors with server err_code, CAS errors, missing keys, auth, closed conn: NEVER retried.
    assert is_transient_kv_no_responders(ServiceUnavailableError(code=503, err_code=10008, description="no js")) is False
    assert is_transient_kv_no_responders(KeyNotFoundError()) is False
    assert is_transient_kv_no_responders(KeyWrongLastSequenceError()) is False
    assert is_transient_kv_no_responders(BadRequestError(code=400, err_code=10071, description="wrong last seq")) is False
    assert is_transient_kv_no_responders(AuthorizationError("denied")) is False
    assert is_transient_kv_no_responders(ConnectionClosedError()) is False


@pytest.mark.asyncio
async def test_retry_kv_no_responders_succeeds_and_exhausts_with_structured_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = 0

    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise NoRespondersError()
        if calls == 2:
            raise ServiceUnavailableError()
        if calls == 3:
            raise NoStreamResponseError()
        return "ok"

    with caplog.at_level(logging.WARNING):
        result = await retry_kv_no_responders(
            flaky,
            bucket="UA1_HOSTS",
            action="get",
            key="worker-1",
            attempts=4,
            base_delay_seconds=0.001,
            max_delay_seconds=0.002,
        )
    assert result == "ok"
    assert calls == 4
    retry_logs = [r.message for r in caplog.records if "protocol1_kv_no_responders_retry" in r.message]
    assert len(retry_logs) == 3

    # Exhaustion raises original exception and emits exhausted log.
    caplog.clear()
    exhaust_calls = 0

    async def always_fail() -> str:
        nonlocal exhaust_calls
        exhaust_calls += 1
        raise NoStreamResponseError()

    with caplog.at_level(logging.WARNING), pytest.raises(NoStreamResponseError):
        await retry_kv_no_responders(
            always_fail,
            bucket="UA1_PLACEMENT",
            action="put",
            key="team.partition.0",
            attempts=3,
            base_delay_seconds=0.001,
            max_delay_seconds=0.002,
        )
    assert exhaust_calls == 3
    assert any("protocol1_kv_no_responders_exhausted" in r.message for r in caplog.records)


@pytest.mark.asyncio
async def test_state_records_lock_and_bucket_reads_retry_transient_no_responders(tmp_path: Path) -> None:
    """StateRecords, SingleInstanceLock, and bucket_reads recover from transient 503 No Responders."""

    _authority, trust, now = _make_trust_fixture(tmp_path)
    counts = {"key_value": 0, "put": 0, "get": 0, "create": 0, "update": 0, "delete": 0, "subscribe": 0, "api": 0}

    class _FlakyBucket:
        async def put(self, key: str, data: bytes) -> int:
            counts["put"] += 1
            if counts["put"] == 1:
                raise NoStreamResponseError()
            return 7

        async def create(self, key: str, data: bytes) -> int:
            counts["create"] += 1
            if counts["create"] == 1:
                raise NoStreamResponseError()
            return 1

        async def update(self, key: str, data: bytes, last: int) -> int:
            counts["update"] += 1
            if counts["update"] == 1:
                raise NoStreamResponseError()
            return last + 1

        async def get(self, key: str) -> Any:
            counts["get"] += 1
            if counts["get"] == 1:
                raise NoRespondersError()
            return SimpleNamespace(revision=7, value=b'{"ok":true}')

        async def delete(self, key: str, last: int) -> None:
            counts["delete"] += 1
            if counts["delete"] == 1:
                raise NoStreamResponseError()

    class _FlakySub:
        async def unsubscribe(self) -> None:
            return None

    class _FlakyJS:
        _prefix = "$JS.API"
        _timeout = 5.0

        async def key_value(self, name: str) -> Any:
            counts["key_value"] += 1
            if counts["key_value"] == 1:
                raise ServiceUnavailableError()
            return _FlakyBucket()

        async def subscribe(self, *args: Any, **kwargs: Any) -> Any:
            counts["subscribe"] += 1
            if counts["subscribe"] == 1:
                raise ServiceUnavailableError()
            return _FlakySub()

        async def _api_request(self, subject: str, payload: bytes, timeout: float = 5.0) -> dict[str, Any]:
            counts["api"] += 1
            if counts["api"] == 1:
                raise ServiceUnavailableError()
            return {"state": {"subjects": {}}, "total": 0}

    js = _FlakyJS()
    records = StateRecords(js, lambda: None, trust)  # type: ignore[arg-type]
    assert await records.put("host", "worker-1", {"dummy": 1}) == 7
    assert await records.revision("host", "worker-1") == 7
    assert await records.delete("host", "worker-1", last_revision=7) is True
    assert await list_keys(js, "UA1_HOSTS") == []

    lock = SingleInstanceLock(js, TEAM, TEAM_SERVICES_RUNTIME, lambda: now)
    assert await lock.try_acquire() is None
    assert lock.revision == 1
    await lock.renew()
    assert lock.revision == 2
    await lock.release()

    assert counts["key_value"] >= 2
    assert counts["put"] == 2
    assert counts["get"] == 2
    assert counts["create"] == 2
    assert counts["update"] == 2
    assert counts["delete"] >= 2
    assert counts["subscribe"] == 2
    assert counts["api"] == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout_exc", [NatsTimeoutError(), asyncio.TimeoutError()])
async def test_state_records_kv_write_mutations_never_retry_timeout_error(
    tmp_path: Path,
    timeout_exc: Exception,
) -> None:
    """A3: KV write mutations (put, create, update, delete) never retry TimeoutError."""

    assert is_transient_kv_timeout(timeout_exc) is True
    assert is_transient_kv_timeout(ConnectionClosedError()) is False
    assert is_transient_kv_timeout(NoRespondersError()) is False

    _authority, trust, _now = _make_trust_fixture(tmp_path)
    counts = {"put": 0, "create": 0, "update": 0, "delete": 0}

    class _TimeoutWriteBucket:
        async def put(self, key: str, data: bytes) -> int:
            counts["put"] += 1
            raise timeout_exc

        async def create(self, key: str, data: bytes) -> int:
            counts["create"] += 1
            raise timeout_exc

        async def update(self, key: str, data: bytes, last: int) -> int:
            counts["update"] += 1
            raise timeout_exc

        async def delete(self, key: str, last: int) -> None:
            counts["delete"] += 1
            raise timeout_exc

    class _TimeoutJS:
        async def key_value(self, name: str) -> Any:
            return _TimeoutWriteBucket()

    records = StateRecords(_TimeoutJS(), lambda: None, trust)  # type: ignore[arg-type]
    with pytest.raises(type(timeout_exc)):
        await records.put("host", "worker-1", {"dummy": 1})
    with pytest.raises(type(timeout_exc)):
        await records.put("host", "worker-1", {"dummy": 1}, last_revision=0)
    with pytest.raises(type(timeout_exc)):
        await records.put("host", "worker-1", {"dummy": 1}, last_revision=3)
    with pytest.raises(type(timeout_exc)):
        await records.delete("host", "worker-1", last_revision=3)

    assert counts == {"put": 1, "create": 1, "update": 1, "delete": 1}


# -- Live operator-mode NATS 2.15.3 test ---------------------------------------------------------


@needs_nats_server
@pytest.mark.asyncio
async def test_live_kv_operations_survive_concurrent_claims_update_reloads_and_signal_persists(
    tmp_path: Path,
) -> None:
    """Live NATS 2.15.3: concurrent KV reads/writes survive repeated $SYS.REQ.CLAIMS.UPDATE reloads (#192 F16)
    and InstallationAuthority writes a valid cross-process signed trust/nats-revocations.json."""

    layout = InstanceLayout.at(tmp_path / "instance")
    service_root = tmp_path / "nats-service"
    op_keys, signing_keys, _ = ensure_bundled_nats_operator_keys(layout)
    authority_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    auth_host_keys, _ = host_keys.ensure_host_keys(layout, AUTHORITY_RUNTIME)
    svc_host_keys, _ = host_keys.ensure_host_keys(layout, TEAM_SERVICES_RUNTIME)

    write_bundle(
        layout.trust_bootstrap_path,
        BootstrapBundle(INSTALLATION, ((authority_keys.key_id, authority_keys.public_key_text),), partitions=PARTITIONS),
    )

    svc_profile = team_services_profile(TEAM)
    boot_cred = write_host_bootstrap_nats_credential(
        layout,
        signing_keys,
        runtime=svc_profile.runtime,
        lifetime_seconds=300,
    )
    write_expected_hosts(
        layout.trust_expected_hosts_path,
        {
            svc_profile.runtime: ExpectedHost(
                runtime=svc_profile.runtime,
                key_id=svc_host_keys.key_id,
                public_key=svc_host_keys.public_key_text,
                teams=frozenset({TEAM}),
                roles=frozenset(svc_profile.roles),
                bootstrap_nats_public_key=boot_cred.nats_public_key,
                bootstrap_nats_expires_at=boot_cred.expires_at,
            )
        },
    )

    proc, nats_url, _port = _start_operator_nats(
        service_root,
        operator_keys=op_keys,
        account_signing_keys=signing_keys,
        partitions=PARTITIONS,
    )
    auth_adapter: NatsTransportAdapter | None = None
    sys_adapter: NatsTransportAdapter | None = None
    svc_adapter: NatsTransportAdapter | None = None
    try:
        auth_source = NatsJwtCredentialSource(
            refresh_fn=lambda: (
                sign_authority_user_jwt(
                    signing_keys,
                    user_public_key=auth_host_keys.nats_public_key,
                    installation=INSTALLATION,
                    teams=(TEAM,),
                    lifetime_seconds=300,
                )[0],
                auth_host_keys.nats_signing_key(),
            )
        )
        sys_source = NatsJwtCredentialSource(
            refresh_fn=lambda: (
                sign_system_user_jwt(op_keys, lifetime_seconds=300)[0],
                op_keys.system_user_key,
            )
        )
        auth_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp3-authority",
                jetstream_enabled=False,
                credential_source=auth_source,
                reply_inbox_runtime=AUTHORITY_RUNTIME,
            )
        )
        sys_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp3-sys",
                jetstream_enabled=False,
                credential_source=sys_source,
                reply_inbox_runtime=AUTHORITY_SYS_RUNTIME,
            )
        )
        await auth_adapter.connect()
        await sys_adapter.connect()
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
        authority = InstallationAuthority(
            layout,
            authority_keys,
            auth_host_keys,
            partitions=PARTITIONS,
            queues=QUEUE_LIMITS,
            nats_account_public_key=signing_keys.account_public_key,
            nats_account_signing_key=signing_keys.signing_key,
            revoker=revoker,
            credential_lifetime_seconds=300,
        )
        await authority.start(auth_adapter.nats_connection, teams=[TEAM])
        assert layout.trust_nats_revocations_path.exists()

        svc_adapter = NatsTransportAdapter(
            config=NatsTransportConfig(
                servers=[nats_url],
                name="cp3-team-services",
                jetstream_enabled=False,
                reply_inbox_runtime=TEAM_SERVICES_RUNTIME,
            )
        )
        svc_host = MessageHost(layout, svc_profile, None, adapter=svc_adapter)
        live = await svc_host.start()
        assert svc_host.records is not None and svc_adapter.nats_connection is not None
        reader = NatsRevocationsSignalReader(
            layout.trust_nats_revocations_path,
            live.trust,
            INSTALLATION,
        )

        # Concurrently hammer KV reads/writes/locks while firing 6 consecutive $SYS.REQ.CLAIMS.UPDATE reloads.
        revoked_keys = [_fresh_user_key() for _ in range(6)]
        now_ts = int(datetime.now(timezone.utc).timestamp()) + 300
        done_reloads = asyncio.Event()

        async def _push_reloads() -> None:
            try:
                for key in revoked_keys:
                    outcome = await authority._revoke_nats_key(
                        key,
                        revoke_until=now_ts,
                        now=datetime.now(timezone.utc),
                    )
                    assert outcome.revoked is True
                    await asyncio.sleep(0.02)
            finally:
                done_reloads.set()

        async def _hammer_kv() -> int:
            ops = 0
            lock = SingleInstanceLock.on_connection(
                svc_adapter.nats_connection, TEAM, TEAM_SERVICES_RUNTIME, svc_host.clock
            )
            assert await lock.try_acquire() is None
            try:
                while not done_reloads.is_set() or ops < 10:
                    await svc_host.publish_liveness("accepting")
                    assert await svc_host.records.read_report("host", TEAM_SERVICES_RUNTIME, now=svc_host.clock()) is not None
                    assert TEAM_SERVICES_RUNTIME in await svc_host.records.keys("host", "")
                    await lock.renew()
                    ops += 1
            finally:
                await lock.release()
            return ops

        reload_task = asyncio.create_task(_push_reloads())
        ops_done = await _hammer_kv()
        await reload_task
        assert ops_done >= 10

        # Verify every revoked key is now visible through the signed cross-process signal file!
        for key in revoked_keys:
            assert reader.is_revoked(key) is True
    finally:
        for ad in (svc_adapter, auth_adapter, sys_adapter):
            if ad is not None:
                await ad.close()
        _stop_proc(proc)


def test_f8_revocations_signal_expiry_skew_floor_and_persistent_rollback_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F8 (SEC-03, CON-06):
    1. Expired signal (now >= expires_at) fails closed; future updated_at > now + skew fails closed.
    2. revoke_until <= 0 is rejected.
    3. is_revoked(..., min_revoke_until=...) enforces the timestamp floor.
    4. NatsRevocationsSignalReader persists highest_sequence across restarts via state_path.
    5. InstallationAuthority persists signal sequence in IssueLedger across restarts (even if signal
       file is removed) and retries writing the signal in upkeep() after a transient OSError."""

    from datetime import timedelta
    from installation_authority.ledger import IssueLedger
    from custom_transport.protocol1.nats_revocations_signal import DEFAULT_SIGNAL_LIFETIME_SECONDS
    from custom_messages.wire.kinds import CLOCK_SKEW_SECONDS

    layout = InstanceLayout.at(tmp_path / "instance")
    authority_keys, _ = host_keys.ensure_authority_keys(layout, INSTALLATION)
    auth_host_keys, _ = host_keys.ensure_host_keys(layout, AUTHORITY_RUNTIME)
    now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
    pub = b64url(authority_keys.private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw))
    bundle = BootstrapBundle(INSTALLATION, ((authority_keys.key_id, pub),), partitions=PARTITIONS)
    trust = PersistentTrustStore.open(bundle, layout.host_trust_dir(AUTHORITY_RUNTIME), now)
    signal_path = layout.trust_nats_revocations_path
    state_path = tmp_path / "reader_seq_state.json"
    k1 = _fresh_user_key()
    ts = int(now.timestamp()) + 300

    # 1. revoke_until <= 0 rejected at write time.
    with pytest.raises(ValueError, match="positive integer"):
        write_nats_revocations_signal(
            signal_path,
            authority_keys,
            sequence=10,
            supports_instant_revocation=True,
            confirmed_revocations={k1: 0},
            now=now,
        )

    # 2. Valid signal -> verified at `now`, enforces `min_revoke_until`, fails closed once expired or skewed.
    write_nats_revocations_signal(
        signal_path,
        authority_keys,
        sequence=50,
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    clock_now = [now]
    reader = NatsRevocationsSignalReader(
        signal_path, trust, INSTALLATION, clock=lambda: clock_now[0], state_path=state_path
    )
    assert reader.is_revoked(k1, min_revoke_until=ts) is True
    assert reader.is_revoked(k1, min_revoke_until=ts + 1) is False

    # Past expires_at -> fail closed!
    clock_now[0] = now + timedelta(seconds=DEFAULT_SIGNAL_LIFETIME_SECONDS + 1)
    assert reader.is_revoked(k1) is False

    # Future updated_at beyond CLOCK_SKEW_SECONDS -> fail closed!
    clock_now[0] = now - timedelta(seconds=CLOCK_SKEW_SECONDS + 5)
    assert reader.is_revoked(k1) is False

    # 3. Persistent rollback guard across reader restart via state_path!
    clock_now[0] = now
    write_nats_revocations_signal(
        signal_path,
        authority_keys,
        sequence=49,  # Older than persisted 50!
        supports_instant_revocation=True,
        confirmed_revocations={k1: ts},
        now=now,
    )
    restarted_reader = NatsRevocationsSignalReader(
        signal_path, trust, INSTALLATION, clock=lambda: clock_now[0], state_path=state_path
    )
    assert restarted_reader.is_revoked(k1) is False

    # 4. Authority persists signal sequence in IssueLedger across restart & retries after OSError in upkeep().
    authority = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=PARTITIONS,
        queues=QUEUE_LIMITS,
        clock=lambda: now,
    )
    authority._trust = trust
    authority._ledger = IssueLedger.open(layout.host_trust_dir(AUTHORITY_RUNTIME), INSTALLATION)
    authority._startup_revocations_synced = True
    base_seq = int(now.timestamp() * 1000) + 500
    authority._nats_revocations_signal_sequence = base_seq
    authority._write_nats_revocations_signal(now)
    assert authority._nats_revocations_signal_dirty is False
    assert authority._nats_revocations_signal_sequence == base_seq + 1

    # Delete signal file on disk, recreate authority from same ledger: sequence must seed >= base_seq + 1!
    signal_path.unlink()
    authority2 = InstallationAuthority(
        layout,
        authority_keys,
        auth_host_keys,
        partitions=PARTITIONS,
        queues=QUEUE_LIMITS,
        clock=lambda: now,
    )
    authority2._trust = trust
    authority2._ledger = IssueLedger.open(layout.host_trust_dir(AUTHORITY_RUNTIME), INSTALLATION)
    authority2._seed_nats_revocations_signal_sequence()
    assert authority2._nats_revocations_signal_sequence >= base_seq + 1

    # Transient OSError during _write_nats_revocations_signal marks dirty; retry succeeds!
    import installation_authority.service as auth_svc

    orig_write = auth_svc.write_nats_revocations_signal
    fail_once = [True]

    def _flaky_write(*args: Any, **kwargs: Any) -> Any:
        if fail_once[0]:
            fail_once[0] = False
            raise OSError("disk full")
        return orig_write(*args, **kwargs)

    monkeypatch.setattr(auth_svc, "write_nats_revocations_signal", _flaky_write)
    authority2._startup_revocations_synced = True
    authority2._write_nats_revocations_signal(now)
    assert authority2._nats_revocations_signal_dirty is True
    assert authority2._nats_revocations_signal_due(now) is True
    # Next write succeeds and clears dirty!
    authority2._write_nats_revocations_signal(now)
    assert authority2._nats_revocations_signal_dirty is False
    assert signal_path.exists()
