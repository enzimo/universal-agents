"""Tests for the protocol 1 persistent durable outbox (C02).

Covers:
- sign-once persistence before publish and exact saved bytes unchanged on retry;
- copy-before-primary ordering for ``task.request`` and ``task.result`` (copy must be
  acked by ``UA1_TEAM_WORK_<team>`` before primary publishes; crash/retry skips already-acked copy);
- JetStream ``10077`` (``stream_full``) and transport error capped exponential backoff
  (``1s -> 2s -> 5s -> 10s -> 30s -> 60s``) and structured warning logging;
- frame expiry and authority-token expiry without re-signing in place, ``event=protocol1_outbox_expired``,
  and crash-safe retry of unreported expiry callbacks;
- drain-only outbox with no ``HostIdentity`` or signing key;
- frame and header byte limit refusals (``MAX_FRAME_BYTES``, ``MAX_HEADER_BYTES``, ``tracestate``);
- fault-injecting duplicate-window test (C02): attempt 1 stored by JetStream then times out before ack,
  clock advances past NATS's 120 s duplicate window, sender renews its host certificate to a new
  ``membership_epoch``, attempt 2 retries exact saved bytes unchanged, and a real ``verify_frame``
  receiver with the renewed ``TrustStore`` + replay ledger verifies it against the issue-time
  certificate and recognises it as a duplicate rather than ``replayed`` or a double admission;
- real PostgreSQL store verification when ``LIVE_TEST_POSTGRES_DSN`` is configured.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import pytest
from nats.errors import TimeoutError as NatsTimeoutError
from nats.js.errors import APIError

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import (
    HEADER_ID,
    HEADER_KIND,
    HEADER_MSG_ID,
    Receiver,
    ReplayKey,
    sign_authority_token,
    verify_frame,
)
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.durable_outbox import (
    JS_ERR_STREAM_FULL,
    OUTBOX_BACKOFF_SECONDS,
    PERIODIC_WARNING_INTERVAL_SECONDS,
    REASON_EXPIRED,
    REASON_PENDING_SIGN,
    REASON_STREAM_FULL,
    REASON_TRANSPORT_ERROR,
    REASON_UNEXPECTED_ERROR,
    DurableFrameTooLarge,
    DurableHeadersTooLarge,
    DurableOutboxError,
    Protocol1DurableOutbox,
    stream_name_for_subject,
)
from custom_transport.protocol1.host_keys import HostKeys
from custom_transport.protocol1.identity import HostIdentity
from storage.config import PostgresStorageSettings, SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import (
    STATUS_EXPIRED,
    STATUS_PENDING_SIGN,
    STATUS_PUBLISHED,
    STATUS_RETRY_SCHEDULED,
    DurableOutboxEntry,
    Protocol1DurableOutboxRepository,
)
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayAdmission, ReplayStatus
from tests import message_contract_support as fixtures
from tests.test_protocol1_trust_kernel import example_identity

INSTALLATION = "install_example"
TEAM = "team_example"
BASE_TIME = datetime(2026, 10, 22, 4, 30, 0, tzinfo=timezone.utc)
VALID_EXAMPLES = Path(__file__).resolve().parents[1] / "contracts" / "messages" / "v1" / "examples" / "valid"


def _load_example_body(kind: str, filename: str) -> dict[str, Any]:
    doc = json.loads((VALID_EXAMPLES / kind / filename).read_text(encoding="utf-8"))
    return dict(doc["body"])


def _signed_root_authority(
    gateway_identity: HostIdentity,
    *,
    root_task_id: str,
    issued_at: datetime,
    lifetime_seconds: int = 3600,
) -> dict[str, Any]:
    unsigned = {
        "token_id": "01928f3a-7b2c-7213-8000-000000000213",
        "issuer": {
            "installation": INSTALLATION,
            "runtime": gateway_identity.runtime,
            "membership_epoch": gateway_identity.certificate.membership_epoch,
            "key_id": gateway_identity.keys.key_id,
        },
        "audience": {
            "installation": INSTALLATION,
            "team": TEAM,
        },
        "person": "person_7c1",
        "bound_to": {
            "type": "root_task",
            "id": root_task_id,
            "request_id": "message_context_aed7c50ed538b4b85d1fc0867c3757ce1f9fd787ac3f9154e0aa3440a4909dff",
        },
        "issued_at": format_timestamp(issued_at),
        "expires_at": format_timestamp(issued_at + timedelta(seconds=lifetime_seconds)),
    }
    return sign_authority_token(unsigned, gateway_identity.keys.application_key)


class FakeClock:
    def __init__(self, start: datetime = BASE_TIME) -> None:
        self.now = start

    def __call__(self) -> datetime:
        return self.now

    def advance(self, seconds: float) -> datetime:
        self.now = self.now + timedelta(seconds=seconds)
        return self.now


class FaultyJetStream:
    """In-memory JetStream stand-in supporting scripted failures and lost-ack fault injection."""

    def __init__(self) -> None:
        self.attempts: list[tuple[str, bytes, dict[str, str]]] = []
        self.stored: list[tuple[str, bytes, dict[str, str]]] = []
        # Optional script: list of (subject_substring_or_empty, exception, store_before_raising).
        self.script: list[tuple[str, Exception, bool]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        *,
        timeout: float = 5.0,
        headers: dict[str, str] | None = None,
    ) -> SimpleNamespace:
        hdrs = dict(headers or {})
        self.attempts.append((subject, payload, hdrs))
        for idx, (needle, exc, store_first) in enumerate(self.script):
            if not needle or needle in subject:
                self.script.pop(idx)
                if store_first:
                    self.stored.append((subject, payload, hdrs))
                raise exc
        self.stored.append((subject, payload, hdrs))
        return SimpleNamespace(stream="TEST", seq=len(self.stored))


def _sqlite_repo(tmp_path: Path, name: str = "outbox.db") -> Protocol1DurableOutboxRepository:
    return Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))
    )


def _gateway_identity() -> HostIdentity:
    return example_identity("gateway-1", "test-gateway-key-1", 1)


def _lead_identity() -> HostIdentity:
    return example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})


def test_copy_before_primary_and_real_frame_verification(tmp_path: Path) -> None:
    """task.request signs both primary and copy once, publishes copy to work.team before primary, and both verify."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    gateway = _gateway_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"gateway:{TEAM}:gateway-1",
        identity_provider=lambda: gateway,
        clock=clock,
        partitions=8,
    )
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

    result = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.request",
            team=TEAM,
            body=body,
            audience=audience,
            authority=authority,
        )
    )
    assert result.published is True
    assert result.status == STATUS_PUBLISHED
    assert result.entry.copy_published_at_utc is not None
    assert result.entry.primary_published_at_utc is not None

    # Order: copy to work.team FIRST, then primary to work.agent.lead.
    assert len(js.stored) == 2
    copy_subj, copy_bytes, copy_hdrs = js.stored[0]
    prim_subj, prim_bytes, prim_hdrs = js.stored[1]
    assert copy_subj == f"ua.v1.{TEAM}.gateway-1.work.team"
    assert prim_subj == f"ua.v1.{TEAM}.gateway-1.work.agent.lead"
    assert copy_hdrs[HEADER_KIND] == "task.request"
    assert prim_hdrs[HEADER_KIND] == "task.request"
    assert copy_hdrs[HEADER_ID] != prim_hdrs[HEADER_ID]
    assert copy_hdrs[HEADER_MSG_ID] != prim_hdrs[HEADER_MSG_ID]

    # Verify BOTH frames with the real protocol 1 verifier and TrustStore.
    store = fixtures.trust_store()
    copy_verified = verify_frame(
        copy_bytes,
        receiver=Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1"),
        trust=store,
        now=clock.now + timedelta(seconds=1),
        stored_at=clock.now + timedelta(seconds=1),
        arrived_on=copy_subj,
        headers=copy_hdrs,
        replay=lambda _: None,
    )
    prim_verified = verify_frame(
        prim_bytes,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead"),
        trust=store,
        now=clock.now + timedelta(seconds=1),
        stored_at=clock.now + timedelta(seconds=1),
        arrived_on=prim_subj,
        headers=prim_hdrs,
        replay=lambda _: None,
    )
    assert copy_verified.body.task_id == body["task_id"]
    assert prim_verified.body.task_id == body["task_id"]


def test_copy_failure_blocks_primary_and_primary_retry_skips_acked_copy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """If work.team returns 10077, primary is NOT sent; once copy acks and primary fails, retry sends only primary."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    gateway = _gateway_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"gateway:{TEAM}:gateway-1",
        identity_provider=lambda: gateway,
        clock=clock,
    )
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

    # Script: copy fails with 10077 first, then copy succeeds and primary fails with 10077.
    full_err = APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="maximum bytes exceeded")
    js.script.append(("work.team", full_err, False))
    js.script.append(("work.agent.lead", full_err, False))

    with caplog.at_level(logging.WARNING):
        res1 = asyncio.run(
            outbox.enqueue_and_publish(
                kind="task.request", team=TEAM, body=body, audience=audience, authority=authority
            )
        )
    assert res1.status == STATUS_RETRY_SCHEDULED
    assert res1.reason == REASON_STREAM_FULL
    assert res1.entry.copy_published_at_utc is None
    assert len(js.attempts) == 1 and "work.team" in js.attempts[0][0]
    assert "event=protocol1_outbox_publish_deferred reason=stream_full" in caplog.text

    # Before backoff (1s) elapses, drain_once does not retry yet.
    assert asyncio.run(outbox.drain_once()) == 0

    # Advance 1s -> copy now succeeds and is persisted, primary hits 10077.
    clock.advance(1.0)
    assert asyncio.run(outbox.drain_once()) == 1
    mid = repo.get(res1.entry.message_id)
    assert mid is not None
    assert mid.copy_published_at_utc is not None
    assert mid.primary_published_at_utc is None
    assert mid.status == STATUS_RETRY_SCHEDULED
    assert mid.attempt_count == 2
    assert len(js.stored) == 1 and "work.team" in js.stored[0][0]

    # Advance 2s (second backoff step) -> drained by a drain-only outbox with NO signing identity!
    clock.advance(2.0)
    drainer = Protocol1DurableOutbox.for_draining(repo, js, owner_scope=f"gateway:{TEAM}:gateway-1", clock=clock)
    assert asyncio.run(drainer.drain_once()) == 1
    done = repo.get(res1.entry.message_id)
    assert done is not None and done.status == STATUS_PUBLISHED
    # Copy was NOT re-published; total attempts = copy fail + copy ok + primary fail + primary ok = 4.
    assert [subj.rsplit(".", 1)[-1] for subj, _, _ in js.attempts] == ["team", "team", "lead", "lead"]
    # Primary bytes on attempt 4 are byte-for-byte identical to attempt 3.
    assert js.attempts[2][1] == js.attempts[3][1]
    assert js.attempts[2][2] == js.attempts[3][2]


def test_backoff_schedule_caps_at_60_seconds_for_10077_and_transport_errors(tmp_path: Path) -> None:
    """Backoff follows 1 -> 2 -> 5 -> 10 -> 30 -> 60s and caps at 60s."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    lead = _lead_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead,
        clock=clock,
    )
    body = _load_example_body("person.notify", "administrators.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    full_err = APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="stream full")

    # 7 failures: 6 steps + 1 capped at 60s, mixing 10077 and TimeoutError.
    for idx in range(7):
        exc: Exception = full_err if idx < 5 else NatsTimeoutError()
        js.script.append(("", exc, False))

    res = asyncio.run(
        outbox.enqueue_and_publish(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")
    )
    observed_delays = [(res.entry.next_attempt_at_utc - clock.now).total_seconds()]
    assert res.reason == REASON_STREAM_FULL

    for idx in range(1, 7):
        clock.advance(observed_delays[-1])
        res = asyncio.run(outbox.publish_entry(res.entry.message_id))
        observed_delays.append((res.entry.next_attempt_at_utc - clock.now).total_seconds())
        expected_reason = REASON_STREAM_FULL if idx < 5 else REASON_TRANSPORT_ERROR
        assert res.reason == expected_reason

    assert observed_delays == [*OUTBOX_BACKOFF_SECONDS, 60.0]

    # Finally succeeds with exact saved bytes unchanged from attempt 1.
    clock.advance(60.0)
    final = asyncio.run(outbox.publish_entry(res.entry.message_id))
    assert final.published is True
    assert all(payload == js.attempts[0][1] for _, payload, _ in js.attempts)
    assert all(hdrs == js.attempts[0][2] for _, _, hdrs in js.attempts)


def test_frame_and_authority_token_expiry_report_once_and_never_resign(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expired frames or expired authority tokens mark expired without re-signing and retry unreported callbacks."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    gateway = _gateway_identity()

    reported: list[str] = []
    fail_callback = {"once": True}

    async def on_expired(entry: DurableOutboxEntry) -> None:
        if fail_callback["once"]:
            fail_callback["once"] = False
            raise RuntimeError("transient notification failure")
        reported.append(entry.message_id)

    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"gateway:{TEAM}:gateway-1",
        identity_provider=lambda: gateway,
        clock=clock,
        on_expired=on_expired,
    )
    body = _load_example_body("task.request", "for-person.json")
    # Authority token expires in 60s while frame itself lasts 3600s -> effective expiry is 60s.
    authority = _signed_root_authority(
        gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now, lifetime_seconds=60
    )
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

    entry = outbox.enqueue(
        kind="task.request",
        team=TEAM,
        body=body,
        audience=audience,
        authority=authority,
        lifetime_seconds=3600,
        correlation={"conversation_id": "conv_exp"},
    )
    assert entry.effective_expires_at_utc == clock.now + timedelta(seconds=60)

    # Advance past authority expiry before publishing -> must NOT publish or re-sign.
    clock.advance(61.0)
    with caplog.at_level(logging.ERROR):
        res = asyncio.run(outbox.publish_entry(entry.message_id))

    assert res.expired is True
    assert res.status == STATUS_EXPIRED
    assert res.reason == REASON_EXPIRED
    assert js.attempts == [], "expired entry must never be published or re-signed"
    assert "event=protocol1_outbox_expired" in caplog.text
    assert f"message_id={entry.message_id}" in caplog.text
    assert "token_expired=true" in caplog.text
    # First callback raised -> failure_reported_at_utc stays None so next drain retries reporting.
    stored = repo.get(entry.message_id)
    assert stored is not None and stored.failure_reported_at_utc is None
    assert reported == []

    # Next drain retries the unreported expiry callback once its 1s backoff elapses and marks it reported.
    assert asyncio.run(outbox.drain_once()) == 0
    clock.advance(OUTBOX_BACKOFF_SECONDS[0])
    assert asyncio.run(outbox.drain_once()) == 1
    assert reported == [entry.message_id]
    stored_after = repo.get(entry.message_id)
    assert stored_after is not None and stored_after.failure_reported_at_utc is not None
    # Subsequent drain does not re-report.
    assert asyncio.run(outbox.drain_once()) == 0
    assert reported == [entry.message_id]


def test_c02_fault_injected_retry_past_duplicate_window_and_cert_renewal_is_recognised_as_duplicate(
    tmp_path: Path,
) -> None:
    """C02: Attempt 1 stored in JetStream then ack lost (timeout); after >120s AND host certificate renewal,
    retry sends exact saved bytes unchanged; receiver verifies against issue-time cert and recognises duplicate."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock(BASE_TIME)
    js = FaultyJetStream()

    store = fixtures.trust_store()
    old_cert = store.host_certificate(INSTALLATION, "gateway-1", 1)
    assert old_cert is not None
    gateway_keys = HostKeys(
        runtime="gateway-1",
        key_id="test-gateway-key-1",
        application_key=fixtures.private_key("test-gateway-key-1"),
        nats_seed=bytes(32),
    )
    # Mutable current identity: will switch to a renewed epoch-2 certificate before retry!
    current_identity = {"id": HostIdentity(gateway_keys, old_cert)}

    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"gateway:{TEAM}:gateway-1",
        identity_provider=lambda: current_identity["id"],
        clock=clock,
    )
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(
        current_identity["id"],
        root_task_id=body["work"]["root_task_id"],
        issued_at=clock.now,
        lifetime_seconds=3600,
    )
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

    # Fault injection: copy succeeds, primary is STORED in JetStream on attempt 1, then ack times out!
    js.script.append(("work.agent.lead", NatsTimeoutError(), True))

    res1 = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.request", team=TEAM, body=body, audience=audience, authority=authority
        )
    )
    assert res1.status == STATUS_RETRY_SCHEDULED
    assert res1.reason == REASON_TRANSPORT_ERROR
    assert len(js.stored) == 2  # copy + primary were both actually stored by JetStream!
    first_primary_subj, first_primary_bytes, first_primary_hdrs = js.stored[1]

    # Lead receives and admits attempt 1, recording its (ReplayKey -> frame_digest) in the replay ledger.
    lead_receiver = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
    replay_ledger: dict[ReplayKey, str] = {}
    stored_at_1 = clock.now + timedelta(seconds=1)
    admitted_1 = verify_frame(
        first_primary_bytes,
        receiver=lead_receiver,
        trust=store,
        now=stored_at_1,
        stored_at=stored_at_1,
        arrived_on=first_primary_subj,
        headers=first_primary_hdrs,
        replay=replay_ledger.get,
    )
    replay_ledger[admitted_1.replay_key] = admitted_1.frame_digest

    # Advance 180 seconds (past NATS's 120s duplicate window) AND renew gateway-1 to membership_epoch=2!
    clock.advance(180.0)
    gw_cert_path = VALID_EXAMPLES.parent / "trust" / "certificates" / "gateway-1.json"
    base_cert_doc = json.loads(gw_cert_path.read_text(encoding="utf-8"))
    renewed_cert_body = {
        **base_cert_doc["body"],
        "certificate_id": "cert_gateway_2",
        "membership_epoch": 2,
        "replaces": base_cert_doc["body"]["certificate_id"],
        "issued_at": format_timestamp(clock.now),
        "expires_at": format_timestamp(clock.now + timedelta(days=7)),
    }
    signed_renewed = sign_state(
        {
            "record": "certificate",
            "protocol": "1.0-pre",
            "key": f"host.{INSTALLATION}.gateway-1.2",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "test-authority-key-1"},
            "sequence": 2,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=7)),
            "body": renewed_cert_body,
        },
        fixtures.private_key("test-authority-key-1"),
    )
    store.add(json.dumps(signed_renewed).encode("utf-8"), now=clock.now)
    renewed_cert = store.host_certificate(INSTALLATION, "gateway-1", 2)
    assert renewed_cert is not None
    current_identity["id"] = HostIdentity(gateway_keys, renewed_cert)

    # Attempt 2 drains past the 120s window while gateway-1 holds epoch 2.
    assert asyncio.run(outbox.drain_once()) == 1
    assert len(js.stored) == 3  # NATS stored the redelivery because >120s passed
    retry_subj, retry_bytes, retry_hdrs = js.stored[2]

    # Exact saved bytes, headers, message_id, idempotency_key, and epoch=1 signature are unchanged!
    assert retry_subj == first_primary_subj
    assert retry_bytes == first_primary_bytes
    assert retry_hdrs == first_primary_hdrs

    # Receiver verifies retry against issue-time cert (epoch 1) and recognises exact duplicate via replay ledger!
    stored_at_2 = clock.now + timedelta(seconds=1)
    admitted_2 = verify_frame(
        retry_bytes,
        receiver=lead_receiver,
        trust=store,
        now=stored_at_2,
        stored_at=stored_at_2,
        arrived_on=retry_subj,
        headers=retry_hdrs,
        replay=replay_ledger.get,
    )
    assert admitted_2.replay_key == admitted_1.replay_key
    assert admitted_2.frame_digest == admitted_1.frame_digest
    assert replay_ledger.get(admitted_2.replay_key) == admitted_2.frame_digest


def test_outbox_size_header_and_kind_guardrails_and_prune(tmp_path: Path) -> None:
    """Outbox refuses non-durable kinds, oversized frames/headers, drain-only enqueue, and prunes old rows."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    gateway = _gateway_identity()
    lead = _lead_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"gateway:{TEAM}:gateway-1",
        identity_provider=lambda: gateway,
        clock=clock,
    )
    drainer = Protocol1DurableOutbox.for_draining(repo, js, owner_scope=f"gateway:{TEAM}:gateway-1", clock=clock)

    with pytest.raises(DurableOutboxError, match="drain-only"):
        drainer.enqueue(
            kind="delivery.receipt",
            team=TEAM,
            body={"receipt_id": "rcpt_1", "delivered_at": format_timestamp(clock.now), "status": "delivered"},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        )

    with pytest.raises(DurableOutboxError, match="not a durable"):
        outbox.enqueue(
            kind="sessions.open",
            team=TEAM,
            body={},
            audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        )

    body = _load_example_body("person.notify", "administrators.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    lead_outbox = Protocol1DurableOutbox(
        repo, js, owner_scope=f"host:{TEAM}:lead-host-1", identity_provider=lambda: lead, clock=clock
    )
    with pytest.raises(DurableHeadersTooLarge, match="tracestate"):
        lead_outbox.enqueue(
            kind="person.notify",
            team=TEAM,
            body=body,
            audience=audience,
            agent="lead",
            tracestate="a" * 513,
        )

    # Oversized frame check using a valid body padded past patched MAX_FRAME_BYTES.
    big_body = dict(body, text="x" * 1024)
    # Patch MAX_FRAME_BYTES locally to verify DurableFrameTooLarge triggers cleanly.
    import custom_transport.protocol1.durable_outbox as outbox_mod

    orig_max = outbox_mod.MAX_FRAME_BYTES
    try:
        outbox_mod.MAX_FRAME_BYTES = 128  # type: ignore[misc]
        with pytest.raises(DurableFrameTooLarge):
            lead_outbox.enqueue(
                kind="person.notify", team=TEAM, body=big_body, audience=audience, agent="lead"
            )
    finally:
        outbox_mod.MAX_FRAME_BYTES = orig_max  # type: ignore[misc]

    # Stream-name helper and prune_completed.
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.edge.web") == f"UA1_EDGE_WORK_{TEAM}"
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.team") == f"UA1_TEAM_WORK_{TEAM}"
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.pool.workers") == f"UA1_POOL_WORK_{TEAM}"
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.agent.lead", partitions=4).startswith(f"UA1_PART_{TEAM}~")

    res = asyncio.run(
        lead_outbox.enqueue_and_publish(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")
    )
    assert res.published is True
    assert repo.prune_completed(older_than_utc=clock.now - timedelta(seconds=1)) == 0
    assert repo.prune_completed(older_than_utc=clock.now + timedelta(seconds=1)) == 1
    assert repo.get(res.entry.message_id) is None


def test_task_result_copy_before_primary_and_run_drainer_recovers_from_db_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """task.result publishes its work.team copy before work.edge.<edge>, and run_drainer survives unexpected errors."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    lead = _lead_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead,
        clock=clock,
    )
    body = _load_example_body("task.result", "completed.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    entry = outbox.enqueue(kind="task.result", team=TEAM, body=body, audience=audience, agent="lead")
    assert entry.has_copy is True
    assert entry.copy_subject == f"ua.v1.{TEAM}.lead-host-1.work.team"
    assert entry.primary_subject == f"ua.v1.{TEAM}.lead-host-1.work.edge.gateway"

    # Inject an unexpected RuntimeError on the first drain_once call; run_drainer must log and continue to drain.
    real_drain_once = outbox.drain_once
    stop = asyncio.Event()
    calls = {"n": 0}

    async def flaky_drain(*, limit: int = 100) -> int:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated transient storage error")
        handled = await real_drain_once(limit=limit)
        if handled:
            stop.set()
        return handled

    monkeypatch.setattr(outbox, "drain_once", flaky_drain)
    with caplog.at_level(logging.ERROR):
        asyncio.run(asyncio.wait_for(outbox.run_drainer(stop, poll_interval_seconds=0.01), timeout=5.0))

    assert calls["n"] >= 2
    assert "event=protocol1_outbox_drain_error" in caplog.text
    assert [subj for subj, _, _ in js.stored] == [
        f"ua.v1.{TEAM}.lead-host-1.work.team",
        f"ua.v1.{TEAM}.lead-host-1.work.edge.gateway",
    ]
    done = repo.get(entry.message_id)
    assert done is not None and done.status == STATUS_PUBLISHED


def test_c14_unclassified_publish_error_is_contained_and_later_entries_still_publish(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C14: one entry raising ValueError logs ERROR, backs off, and never blocks later entries in the same drain."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    lead = _lead_identity()
    bad_ids: set[str] = set()
    published_ids: list[str] = []

    class _SelectiveValueErrorJS:
        async def publish(
            self,
            subject: str,
            payload: bytes,
            *,
            headers: dict[str, str] | None = None,
            timeout: float | None = None,
        ) -> Any:
            msg_id = (headers or {}).get(HEADER_ID, "")
            if msg_id in bad_ids:
                raise ValueError("simulated bad header rejected by client")
            published_ids.append(msg_id)
            return SimpleNamespace(stream="UA1_EDGE_WORK_team_alpha", seq=len(published_ids))

    outbox = Protocol1DurableOutbox(
        repo,
        _SelectiveValueErrorJS(),
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead,
        clock=clock,
    )
    body = _load_example_body("person.notify", "agent.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    first = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")
    clock.advance(0.1)
    second = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")
    clock.advance(0.1)
    third = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")
    bad_ids.add(first.message_id)

    with caplog.at_level(logging.ERROR):
        handled = asyncio.run(outbox.drain_once())

    assert handled == 3
    assert published_ids == [second.message_id, third.message_id]
    assert "event=protocol1_outbox_publish_failed" in caplog.text
    assert first.message_id in caplog.text
    assert "error_type=ValueError" in caplog.text
    first_row = repo.get(first.message_id)
    assert first_row is not None
    assert first_row.status == STATUS_RETRY_SCHEDULED
    assert first_row.last_error_code == REASON_UNEXPECTED_ERROR
    assert first_row.attempt_count == 1
    assert repo.count_pending(outbox.owner_scope) == 1

    # A fourth newly enqueued entry arrives at the front of list_due ahead of the backed-off first entry.
    clock.advance(0.2)
    fourth = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")
    due_now = repo.list_due(outbox.owner_scope, now_utc=clock.now)
    assert [e.message_id for e in due_now] == [fourth.message_id]


def test_c15_failing_expiry_report_backs_off_skips_same_pass_and_serializes_concurrent_calls(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C15: failing on_expired backs off without per-poll spam, does not double-run in one drain, and is _in_flight guarded."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    lead = _lead_identity()
    calls: list[str] = []
    fail_reporter = {"fail": True}

    def flaky_reporter(entry: Any) -> None:
        calls.append(entry.message_id)
        if fail_reporter["fail"]:
            raise RuntimeError("drain-only process cannot sign person.notify")

    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead,
        clock=clock,
        on_expired=flaky_reporter,
    )
    body = _load_example_body("person.notify", "agent.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    entry = outbox.enqueue(
        kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead", lifetime_seconds=10
    )

    # Expire the entry; drain 1 must invoke reporter ONCE (not twice via second loop) and schedule +1s backoff.
    clock.advance(11.0)
    with caplog.at_level(logging.ERROR):
        asyncio.run(outbox.drain_once())
    assert len(calls) == 1
    row = repo.get(entry.message_id)
    assert row is not None
    assert row.status == STATUS_EXPIRED
    assert row.failure_reported_at_utc is None
    assert row.report_attempt_count == 1
    assert row.next_report_at_utc == clock.now + timedelta(seconds=OUTBOX_BACKOFF_SECONDS[0])

    # Before the 1s backoff expires, another drain does not call the reporter at all.
    clock.advance(0.5)
    asyncio.run(outbox.drain_once())
    assert len(calls) == 1

    # After 1s (attempt 2 -> +2s backoff), another drain calls it once, then stays silent at +1s.
    clock.advance(0.5)
    asyncio.run(outbox.drain_once())
    assert len(calls) == 2
    clock.advance(1.0)
    asyncio.run(outbox.drain_once())
    assert len(calls) == 2

    # Concurrent publish_entry + drain_once on the same expired entry reports only once (C15 _in_flight guard).
    clock.advance(2.0)
    fail_reporter["fail"] = False
    started = asyncio.Event()
    release = asyncio.Event()
    concurrent_calls: list[str] = []

    async def slow_reporter(expired_entry: Any) -> None:
        concurrent_calls.append(expired_entry.message_id)
        started.set()
        await release.wait()

    concurrent_outbox = Protocol1DurableOutbox.for_draining(
        repo,
        js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        clock=clock,
        on_expired=slow_reporter,
    )

    async def run_concurrent() -> None:
        t1 = asyncio.create_task(concurrent_outbox.publish_entry(entry.message_id))
        await started.wait()
        t2 = asyncio.create_task(concurrent_outbox.drain_once())
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(t1, t2)

    asyncio.run(run_concurrent())
    assert concurrent_calls == [entry.message_id]
    final_row = repo.get(entry.message_id)
    assert final_row is not None and final_row.failure_reported_at_utc is not None


def test_c16_periodic_warning_continues_past_sixth_attempt_and_backlog_reports_oldest_age(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C16: a stuck entry still logs periodic WARNINGs past attempt 6 with attempt and age, and pending_backlog reports oldest timestamp."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    lead = _lead_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead,
        clock=clock,
        periodic_warning_interval_seconds=PERIODIC_WARNING_INTERVAL_SECONDS,
    )
    body = _load_example_body("person.notify", "agent.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    created_at = clock.now
    entry = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, agent="lead")

    backlog = outbox.pending_backlog()
    assert backlog.pending_count == 1
    assert backlog.oldest_created_at_utc == created_at

    # Exhaust attempts 1..6 (all 6 log warnings).
    for expected_delay in OUTBOX_BACKOFF_SECONDS:
        js.script.append(("work.edge.gateway", APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="full"), False))
        asyncio.run(outbox.publish_entry(entry.message_id))
        clock.advance(expected_delay)

    # Attempt 7 right after attempt 6 is within the 10-minute periodic window: no warning logged.
    caplog.clear()
    js.script.append(("work.edge.gateway", APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="full"), False))
    with caplog.at_level(logging.WARNING):
        asyncio.run(outbox.publish_entry(entry.message_id))
    assert "event=protocol1_outbox_publish_deferred" not in caplog.text

    # Advance past the 10-minute periodic interval: attempt 8 MUST emit a WARNING with attempt=8 and age_seconds.
    clock.advance(PERIODIC_WARNING_INTERVAL_SECONDS)
    caplog.clear()
    js.script.append(("work.edge.gateway", APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="full"), False))
    with caplog.at_level(logging.WARNING):
        asyncio.run(outbox.publish_entry(entry.message_id))
    assert "event=protocol1_outbox_publish_deferred" in caplog.text
    assert "attempt=8" in caplog.text
    assert "age_seconds=" in caplog.text


def test_f7_cross_thread_in_flight_coordination_no_premature_false_and_single_on_expired(tmp_path: Path) -> None:
    """F7 / CON-2: cross-thread worker enqueue_and_publish + drainer never returns premature published=False or double-runs on_expired."""
    import threading
    import time

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    gateway = _gateway_identity()

    publish_started = threading.Event()
    release_publish = threading.Event()
    publish_calls: list[str] = []

    class _SlowJs:
        async def publish(self, subject: str, payload: bytes, headers: dict[str, str], timeout: float = 5.0) -> None:
            _ = (payload, headers, timeout)
            publish_calls.append(subject)
            publish_started.set()
            await asyncio.to_thread(release_publish.wait, 5.0)

    host_loop = asyncio.new_event_loop()
    host_thread = threading.Thread(target=host_loop.run_forever, daemon=True)
    host_thread.start()

    async def _run_on_host_loop(coro: Any) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, host_loop)
        return await asyncio.wrap_future(fut)

    try:
        outbox = Protocol1DurableOutbox(
            repo,
            _SlowJs(),
            owner_scope=f"host:{TEAM}:lead",
            identity_provider=lambda: gateway,
            clock=clock,
            run_on_js_loop=_run_on_host_loop,
        )
        body = _load_example_body("person.notify", "code.json")
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}

        worker_result: dict[str, Any] = {}

        def _worker() -> None:
            worker_result["res"] = asyncio.run(
                outbox.enqueue_and_publish(kind="person.notify", team=TEAM, body=body, audience=audience)
            )

        t_worker = threading.Thread(target=_worker)
        t_worker.start()
        assert publish_started.wait(timeout=3.0)

        # Concurrently run drain_once on host loop while worker publish is in flight: drainer must skip it.
        drained = asyncio.run_coroutine_threadsafe(outbox.drain_once(), host_loop).result(timeout=3.0)
        assert drained == 0

        # Also a second concurrent publish_entry on another thread waits for the real outcome rather than returning published=False.
        entry_id = repo.list_due(f"host:{TEAM}:lead", now_utc=clock.now)[0].message_id
        waiter_result: dict[str, Any] = {}

        def _waiter() -> None:
            waiter_result["res"] = asyncio.run(outbox.publish_entry(entry_id))

        t_waiter = threading.Thread(target=_waiter)
        t_waiter.start()
        time.sleep(0.05)
        release_publish.set()
        t_worker.join(timeout=5.0)
        t_waiter.join(timeout=5.0)

        assert worker_result["res"].published is True
        assert waiter_result["res"].published is True
        assert len(publish_calls) == 1

        # Part B: Concurrent publish_entry across two threads on an expired entry invokes on_expired ONCE.
        expired_calls: list[str] = []
        exp_started = threading.Event()
        exp_release = threading.Event()

        async def _slow_on_expired(entry: Any) -> None:
            expired_calls.append(entry.message_id)
            exp_started.set()
            await asyncio.to_thread(exp_release.wait, 5.0)

        outbox_exp = Protocol1DurableOutbox(
            repo,
            _SlowJs(),
            owner_scope=f"host:{TEAM}:lead",
            identity_provider=lambda: gateway,
            on_expired=_slow_on_expired,
            clock=clock,
        )
        exp_entry = outbox_exp.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience)
        clock.advance(10 * 86400)

        t1 = threading.Thread(target=lambda: asyncio.run(outbox_exp.publish_entry(exp_entry.message_id)))
        t2 = threading.Thread(target=lambda: asyncio.run(outbox_exp.publish_entry(exp_entry.message_id)))
        t1.start()
        assert exp_started.wait(timeout=3.0)
        t2.start()
        time.sleep(0.05)
        exp_release.set()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        assert expired_calls == [exp_entry.message_id]
    finally:
        host_loop.call_soon_threadsafe(host_loop.stop)
        host_thread.join(timeout=3.0)
        host_loop.close()


def test_f14_and_f17_on_expired_none_avoids_hot_loop_prunes_and_deduplicates_unsent(tmp_path: Path) -> None:
    """F14 / F17: on_expired=None marks reported so drain_once does not spin and prune_completed deletes it; deduplicate_unsent reuses row; list_pending_owner_scopes finds legacy scopes."""

    repo = _sqlite_repo(tmp_path)
    clock = FakeClock()
    js = FaultyJetStream()
    gateway = _gateway_identity()
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=f"agent:{TEAM}:old_worker",
        identity_provider=lambda: gateway,
        on_expired=None,
        clock=clock,
    )
    body = _load_example_body("person.notify", "code.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}

    # F17: deduplicate_unsent=True reuses existing unsent entry instead of creating duplicate message_ids.
    e1 = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, deduplicate_unsent=True)
    e2 = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, deduplicate_unsent=True)
    assert e1.message_id == e2.message_id
    assert repo.list_pending_owner_scopes(f"agent:{TEAM}:") == [f"agent:{TEAM}:old_worker"]

    # F14: Advance past expiry with on_expired=None -> marks failure_reported_at_utc, next drain_once returns 0, prune_completed deletes it.
    clock.advance(10 * 86400)
    assert asyncio.run(outbox.drain_once()) == 1
    assert asyncio.run(outbox.drain_once()) == 0
    assert asyncio.run(outbox.drain_once()) == 0
    stored = repo.get(e1.message_id)
    assert stored is not None
    assert stored.status == STATUS_EXPIRED
    assert stored.failure_reported_at_utc is not None
    assert repo.list_pending_owner_scopes(f"agent:{TEAM}:") == []
    assert repo.prune_completed(older_than_utc=clock.now + timedelta(seconds=1)) == 1


def test_outbox_idempotency_index_and_lookup_helpers(tmp_path: Path) -> None:
    """C06 / C07: idempotency index exists and lookup helpers distinguish active vs published entries."""

    import sqlite3

    db_path = tmp_path / "outbox_idem.db"
    repo = Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(db_path)))
    )
    with sqlite3.connect(db_path) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'protocol1_durable_outbox'"
            ).fetchall()
        }
    assert "idx_protocol1_durable_outbox_idem" in indexes

    clock = FakeClock()
    js = FaultyJetStream()
    gateway = _gateway_identity()
    scope = f"gateway:{TEAM}:gateway-1"
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=scope,
        identity_provider=lambda: gateway,
        clock=clock,
    )
    body = _load_example_body("access.resolved", "full.json")
    authority = sign_authority_token(
        {
            "token_id": "01928f3a-7b2c-7213-8000-000000000299",
            "issuer": {
                "installation": INSTALLATION,
                "runtime": gateway.runtime,
                "membership_epoch": gateway.certificate.membership_epoch,
                "key_id": gateway.keys.key_id,
            },
            "audience": {"installation": INSTALLATION, "team": TEAM},
            "person": "p-AbCdEfGhIjKlMnOpQrStUv",
            "bound_to": {"type": "access_request", "id": body["request_id"]},
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(hours=1)),
        },
        gateway.keys.application_key,
    )
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}

    # First publish fails -> retry_scheduled -> active lookup finds it, published lookup returns None.
    js.script.append(("work.team", APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="full"), False))
    res1 = asyncio.run(
        outbox.enqueue_and_publish(
            kind="access.resolved",
            team=TEAM,
            body=body,
            audience=audience,
            authority=authority,
            deduplicate_unsent=True,
        )
    )
    assert res1.status == STATUS_RETRY_SCHEDULED
    idem_key = res1.entry.primary_idempotency_key
    active = repo.find_active_by_idempotency_key(scope, kind="access.resolved", idempotency_key=idem_key)
    assert active is not None and active.message_id == res1.entry.message_id
    assert repo.find_published_by_idempotency_key(scope, kind="access.resolved", idempotency_key=idem_key) is None
    assert repo.find_active_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key) is None

    # After drainer publishes it -> active lookup returns None, published lookup returns the entry.
    clock.advance(1.0)
    assert asyncio.run(outbox.drain_once()) == 1
    assert repo.find_active_by_idempotency_key(scope, kind="access.resolved", idempotency_key=idem_key) is None
    published = repo.find_published_by_idempotency_key(scope, kind="access.resolved", idempotency_key=idem_key)
    assert published is not None and published.message_id == res1.entry.message_id
    assert published.status == STATUS_PUBLISHED
    existing = repo.find_existing_by_idempotency_key(scope, kind="access.resolved", idempotency_key=idem_key)
    assert existing is not None and existing.message_id == res1.entry.message_id

    # F10 (CON-5): Transactional deduplication against 'published' inside enqueue() prevents
    # a second outbox row when a concurrent drainer publishes E1 between pre-check and enqueue!
    from custom_transport.protocol1.durable_outbox import IdempotentOutboxEntry

    second_candidate = outbox.prepare_entry(
        kind="access.resolved",
        team=TEAM,
        body=body,
        audience=audience,
        authority=authority,
    )
    assert second_candidate.message_id != res1.entry.message_id
    deduped = repo.enqueue(second_candidate, deduplicate_unsent=True, deduplicate_published=True)
    assert deduped.message_id == res1.entry.message_id
    assert deduped.status == STATUS_PUBLISHED

    # F10 (ARC-2 / CON-5): publish_or_enqueue_idempotent never calls build_entry when published,
    # and if an entry flips to 'published' during build_entry (simulated TOCTOU race), it returns
    # the published entry without inserting or publishing a duplicate frame.
    build_calls = 0

    def _never_called() -> IdempotentOutboxEntry:
        nonlocal build_calls
        build_calls += 1
        return IdempotentOutboxEntry(team=TEAM, body=body, audience=audience, authority=authority)

    res_already = asyncio.run(
        outbox.publish_or_enqueue_idempotent(
            kind="access.resolved",
            idempotency_key=idem_key,
            build_entry=_never_called,
        )
    )
    assert res_already.published is True
    assert res_already.entry.message_id == res1.entry.message_id
    assert build_calls == 0

    # Simulate TOCTOU race: pre-check returns None (via a fresh key), and while build_entry runs,
    # a concurrent writer inserts & publishes the entry before repo.enqueue runs.
    body_race = dict(body, decision_id="dec:toctou_race_1")
    idem_race = outbox.prepare_entry(
        kind="access.resolved",
        team=TEAM,
        body=body_race,
        audience=audience,
        authority=authority,
    ).primary_idempotency_key
    pub_count_before = len(js.stored)
    winner_id_holder: list[str] = []

    async def _build_with_concurrent_publish() -> IdempotentOutboxEntry:
        winner = await outbox.enqueue_and_publish(
            kind="access.resolved",
            team=TEAM,
            body=body_race,
            audience=audience,
            authority=authority,
        )
        assert winner.published is True
        winner_id_holder.append(winner.entry.message_id)
        return IdempotentOutboxEntry(team=TEAM, body=body_race, audience=audience, authority=authority)

    race_res = asyncio.run(
        outbox.publish_or_enqueue_idempotent(
            kind="access.resolved",
            idempotency_key=idem_race,
            build_entry=_build_with_concurrent_publish,
        )
    )
    assert race_res.published is True
    assert race_res.entry.message_id == winner_id_holder[0]
    assert len(js.stored) == pub_count_before + 1, "TOCTOU loser must NOT publish a second frame"


@pytest.mark.postgres
def test_protocol1_durable_outbox_repository_postgres() -> None:
    """Verify Protocol1DurableOutboxRepository full lifecycle on a real PostgreSQL server."""

    base_dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not base_dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN is not set")

    import psycopg

    schema = f"p1_outbox_{uuid4().hex[:12]}"
    with psycopg.connect(base_dsn, autocommit=True) as admin:
        admin.execute(f'CREATE SCHEMA "{schema}"')
    sep = "&" if "?" in base_dsn else "?"
    dsn = f"{base_dsn}{sep}options=-csearch_path%3D{schema}"

    try:
        repo = Protocol1DurableOutboxRepository(
            StorageSettings(backend="postgres", postgres=PostgresStorageSettings(dsn=dsn))
        )
        # F12 (TST-5): verify idx_protocol1_durable_outbox_idem exists on PostgreSQL.
        with psycopg.connect(dsn) as pg_conn:
            pg_indexes = {
                row[0]
                for row in pg_conn.execute(
                    "SELECT indexname FROM pg_indexes WHERE schemaname = %s AND tablename = 'protocol1_durable_outbox'",
                    (schema,),
                ).fetchall()
            }
        assert "idx_protocol1_durable_outbox_idem" in pg_indexes

        clock = FakeClock()
        js = FaultyJetStream()
        gateway = _gateway_identity()
        scope = f"gateway:{TEAM}:gateway-pg"
        outbox = Protocol1DurableOutbox(
            repo,
            js,
            owner_scope=scope,
            identity_provider=lambda: gateway,
            clock=clock,
        )
        body = _load_example_body("task.request", "for-person.json")
        authority = _signed_root_authority(gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}

        js.script.append(("work.agent.lead", APIError(code=500, err_code=JS_ERR_STREAM_FULL, description="full"), False))
        res1 = asyncio.run(
            outbox.enqueue_and_publish(
                kind="task.request", team=TEAM, body=body, audience=audience, authority=authority
            )
        )
        assert res1.status == STATUS_RETRY_SCHEDULED
        assert res1.entry.copy_published_at_utc is not None
        assert repo.count_pending(scope) == 1

        # F12 (TST-5): exercise find_active_by_idempotency_key / find_published_by_idempotency_key /
        # find_existing_by_idempotency_key and transactional published deduplication on PostgreSQL.
        idem_key = res1.entry.primary_idempotency_key
        active_pg = repo.find_active_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key)
        assert active_pg is not None and active_pg.message_id == res1.entry.message_id
        assert repo.find_published_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key) is None
        existing_pg = repo.find_existing_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key)
        assert existing_pg is not None and existing_pg.message_id == res1.entry.message_id

        clock.advance(1.0)
        assert asyncio.run(outbox.drain_once()) == 1
        assert repo.count_pending(scope) == 0
        done = repo.get(res1.entry.message_id)
        assert done is not None and done.status == STATUS_PUBLISHED
        assert repo.find_active_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key) is None
        pub_pg = repo.find_published_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key)
        assert pub_pg is not None and pub_pg.message_id == res1.entry.message_id
        existing_pub_pg = repo.find_existing_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key)
        assert existing_pub_pg is not None and existing_pub_pg.message_id == res1.entry.message_id
        assert repo.prune_completed(older_than_utc=clock.now + timedelta(seconds=1)) == 1
    finally:
        with psycopg.connect(base_dsn, autocommit=True) as admin:
            admin.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')


def test_c01_pending_sign_after_cert_and_session_expiry_signs_once_on_renewal_and_verifies(
    tmp_path: Path,
) -> None:
    """Lead ruling C01: Entry created after cert/session expiry stays pending_sign, is skipped by
    for_draining, is signed once atomically (copy + primary) with fixed message_id and
    idempotency_key after renewal, and passes real verify_frame on both copy and primary."""

    repo = _sqlite_repo(tmp_path, "c01_pending_sign.db")
    store = fixtures.trust_store()
    old_cert = store.host_certificate(INSTALLATION, "lead-host-1", 3)
    assert old_cert is not None
    old_session = store.agent_session(INSTALLATION, TEAM, "s-lead-1")
    assert old_session is not None
    lead_keys = HostKeys(
        runtime="lead-host-1",
        key_id="test-lead-key-1",
        application_key=fixtures.private_key("test-lead-key-1"),
        nats_seed=bytes(32),
    )
    # Start clock AFTER old_cert and old_session have both expired (simulated multi-day cut-off).
    expired_now = max(old_cert.expires_at, old_session.ends_at) + timedelta(hours=2)
    clock = FakeClock(expired_now)
    js = FaultyJetStream()

    current_identity = {
        "id": HostIdentity(
            lead_keys,
            old_cert,
            sessions={"lead": old_session.session},
            session_records={"lead": old_session},
        )
    }
    scope = f"host:{TEAM}:lead-host-1"
    outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=scope,
        identity_provider=lambda: current_identity["id"],
        clock=clock,
    )

    body = _load_example_body("task.result", "completed.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
    res_pending = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body=body,
            audience=audience,
            agent="lead",
        )
    )
    assert res_pending.published is False
    assert res_pending.status == STATUS_PENDING_SIGN
    assert res_pending.reason == REASON_PENDING_SIGN
    assert js.stored == []
    fixed_msg_id = res_pending.entry.message_id
    fixed_copy_id = res_pending.entry.copy_message_id
    fixed_idem = res_pending.entry.primary_idempotency_key
    assert fixed_copy_id is not None
    assert res_pending.entry.primary_frame_text == ""
    assert res_pending.entry.pending_sign_payload is not None
    assert repo.count_pending(scope) == 1

    # Drain-only outbox (for_draining, identity_provider=None) MUST skip pending_sign entries without failing.
    drainer = Protocol1DurableOutbox.for_draining(repo, js, owner_scope=scope, clock=clock)
    clock.advance(0.5)
    assert asyncio.run(drainer.drain_once()) == 0
    direct_drainer_res = asyncio.run(drainer.publish_entry(fixed_msg_id))
    assert direct_drainer_res.status == STATUS_PENDING_SIGN
    assert direct_drainer_res.published is False
    assert js.stored == []

    # Renew host certificate (membership_epoch=4) AND open a renewed agent session covering clock.now.
    lead_cert_path = VALID_EXAMPLES.parent / "trust" / "certificates" / "lead-host-1.json"
    base_cert_doc = json.loads(lead_cert_path.read_text(encoding="utf-8"))
    renewed_cert_body = {
        **base_cert_doc["body"],
        "certificate_id": "cert_lead_host_4",
        "membership_epoch": 4,
        "replaces": base_cert_doc["body"]["certificate_id"],
        "issued_at": format_timestamp(clock.now),
        "expires_at": format_timestamp(clock.now + timedelta(days=7)),
    }
    signed_renewed_cert = sign_state(
        {
            "record": "certificate",
            "protocol": "1.0-pre",
            "key": f"host.{INSTALLATION}.lead-host-1.4",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "test-authority-key-1"},
            "sequence": 4,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=7)),
            "body": renewed_cert_body,
        },
        fixtures.private_key("test-authority-key-1"),
    )
    store.add(json.dumps(signed_renewed_cert).encode("utf-8"), now=clock.now)
    renewed_cert = store.host_certificate(INSTALLATION, "lead-host-1", 4)
    assert renewed_cert is not None

    # Renew team_services cert to membership_epoch=3 so it can sign the new agent session state record at clock.now.
    ts_cert_path = VALID_EXAMPLES.parent / "trust" / "certificates" / "team-services-1.json"
    base_ts_doc = json.loads(ts_cert_path.read_text(encoding="utf-8"))
    renewed_ts_body = {
        **base_ts_doc["body"],
        "certificate_id": "cert_ts_3",
        "membership_epoch": 3,
        "replaces": base_ts_doc["body"]["certificate_id"],
        "issued_at": format_timestamp(clock.now),
        "expires_at": format_timestamp(clock.now + timedelta(days=7)),
    }
    signed_ts_cert = sign_state(
        {
            "record": "certificate",
            "protocol": "1.0-pre",
            "key": f"host.{INSTALLATION}.team-services-1.3",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "test-authority-key-1"},
            "sequence": 3,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=7)),
            "body": renewed_ts_body,
        },
        fixtures.private_key("test-authority-key-1"),
    )
    store.add(json.dumps(signed_ts_cert).encode("utf-8"), now=clock.now)

    lead_sess_path = VALID_EXAMPLES.parent / "trust" / "sessions" / "lead.json"
    base_sess_doc = json.loads(lead_sess_path.read_text(encoding="utf-8"))
    renewed_sess_body = {
        **base_sess_doc["body"],
        "session": "s-lead-2",
        "placement_revision": 2,
        "started_at": format_timestamp(clock.now),
        "ends_at": format_timestamp(clock.now + timedelta(days=1)),
    }
    signed_renewed_sess = sign_state(
        {
            "record": base_sess_doc["record"],
            "protocol": "1.0-pre",
            "key": base_sess_doc["key"].replace("s-lead-1", "s-lead-2"),
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": "team-services-1",
                "membership_epoch": 3,
                "key_id": "test-services-key-1",
            },
            "sequence": 2,
            "issued_at": format_timestamp(clock.now),
            "expires_at": format_timestamp(clock.now + timedelta(days=1)),
            "body": renewed_sess_body,
        },
        fixtures.private_key("test-services-key-1"),
    )
    store.add(json.dumps(signed_renewed_sess).encode("utf-8"), now=clock.now)
    renewed_sess = store.agent_session(INSTALLATION, TEAM, "s-lead-2")
    assert renewed_sess is not None

    # Refresh revocations state record at clock.now so verify_frame accepts traffic after renewal.
    signed_revocations = sign_state(
        {
            "record": "revocations",
            "protocol": "1.0-pre",
            "key": f"revocations.{INSTALLATION}",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "test-authority-key-1"},
            "sequence": 2,
            "issued_at": format_timestamp(clock.now),
            "body": {
                "installation": INSTALLATION,
                "revocation_epoch": 1,
                "entries": [],
                "expires_at": format_timestamp(clock.now + timedelta(days=1)),
            },
        },
        fixtures.private_key("test-authority-key-1"),
    )
    store.add(json.dumps(signed_revocations).encode("utf-8"), now=clock.now)

    current_identity["id"] = current_identity["id"].with_certificate(renewed_cert).with_session(
        "lead",
        renewed_sess.session,
        record=renewed_sess,
    )

    # Notify renewal -> immediately makes pending_sign due -> drain signs once atomically and publishes copy then primary!
    assert outbox.notify_identity_renewed() == 1
    assert asyncio.run(outbox.drain_once()) == 1
    assert len(js.stored) == 2

    copy_subj, copy_bytes, copy_hdrs = js.stored[0]
    prim_subj, prim_bytes, prim_hdrs = js.stored[1]
    assert copy_subj == f"ua.v1.{TEAM}.lead-host-1.work.team"
    assert prim_subj == f"ua.v1.{TEAM}.lead-host-1.work.edge.gateway"
    copy_doc = json.loads(copy_bytes.decode("utf-8"))
    prim_doc = json.loads(prim_bytes.decode("utf-8"))
    assert prim_doc["message_id"] == fixed_msg_id
    assert prim_doc["idempotency_key"] == fixed_idem
    assert copy_doc["message_id"] == fixed_copy_id
    assert copy_doc["causation_id"] == fixed_msg_id

    # Real verify_frame verifies BOTH copy and primary against the renewed TrustStore!
    ts_receiver = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
    edge_receiver = Receiver(INSTALLATION, TEAM, "edge", "gateway", "gateway-1")
    verified_copy = verify_frame(
        copy_bytes,
        receiver=ts_receiver,
        trust=store,
        now=clock.now + timedelta(seconds=1),
        stored_at=clock.now + timedelta(seconds=1),
        arrived_on=copy_subj,
        headers=copy_hdrs,
        replay=lambda _key: None,
    )
    verified_prim = verify_frame(
        prim_bytes,
        receiver=edge_receiver,
        trust=store,
        now=clock.now + timedelta(seconds=1),
        stored_at=clock.now + timedelta(seconds=1),
        arrived_on=prim_subj,
        headers=prim_hdrs,
        replay=lambda _key: None,
    )
    assert verified_copy.frame.causation_id == fixed_msg_id
    assert verified_prim.frame.message_id == fixed_msg_id

    # Finalized row has cleared pending_sign_payload and cannot be overwritten by finalize_pending_sign.
    stored_row = repo.get(fixed_msg_id)
    assert stored_row is not None
    assert stored_row.status == STATUS_PUBLISHED
    assert stored_row.pending_sign_payload is None
    saved_bytes_before = stored_row.primary_frame_text
    repo.finalize_pending_sign(
        fixed_msg_id,
        primary_subject=stored_row.primary_subject,
        primary_headers=stored_row.primary_headers,
        primary_frame_text='{"tampered":true}',
        primary_idempotency_key=fixed_idem,
        expires_at_utc=stored_row.expires_at_utc,
        effective_expires_at_utc=stored_row.effective_expires_at_utc,
        signed_at_utc=clock.now,
    )
    stored_after = repo.get(fixed_msg_id)
    assert stored_after is not None and stored_after.primary_frame_text == saved_bytes_before


def test_c01_replay_ledger_unchanged_retry_deduplicates_and_tampered_content_conflicts(tmp_path: Path) -> None:
    """Lead ruling C01: Already-signed entry retries unchanged and deduplicates; tampered content under
    the same ReplayKey still returns ReplayStatus.CONFLICT ('replayed')."""

    ledger = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "replay.db"))),
        receiver_scope="edge:gateway",
    )
    now = BASE_TIME
    rk = ReplayKey(
        installation=INSTALLATION,
        runtime="lead-host-1",
        membership_epoch=3,
        message_id="01928f3a-7b2c-7213-8000-000000000999",
    )
    admission_1 = ReplayAdmission(
        receiver_scope="edge:gateway",
        installation=rk.installation,
        runtime=rk.runtime,
        membership_epoch=rk.membership_epoch,
        message_id=rk.message_id,
        kind="task.result",
        frame_digest="digest_original_abc",
        idempotency_key="task.result:idem_c01",
        admitted_at_utc=now,
        keep_until_utc=now + timedelta(days=7),
    )
    assert ledger.record_standalone(admission_1) is ReplayStatus.NEW
    # Exact unchanged retry -> DUPLICATE.
    assert ledger.record_standalone(admission_1) is ReplayStatus.DUPLICATE
    # Different content (tampered digest) under same ReplayKey -> CONFLICT ('replayed').
    tampered = ReplayAdmission(
        receiver_scope="edge:gateway",
        installation=rk.installation,
        runtime=rk.runtime,
        membership_epoch=rk.membership_epoch,
        message_id=rk.message_id,
        kind="task.result",
        frame_digest="digest_tampered_xyz",
        idempotency_key="task.result:idem_c01",
        admitted_at_utc=now + timedelta(seconds=5),
        keep_until_utc=now + timedelta(days=7),
    )
    assert ledger.record_standalone(tampered) is ReplayStatus.CONFLICT
