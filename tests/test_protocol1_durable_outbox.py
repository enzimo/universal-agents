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
from custom_messages.wire.refusals import FrameRefused
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.identity import HostIdentity, IdentityError
from protocol1_durable.durable_outbox import (
    JS_ERR_STREAM_FULL,
    MAX_TRACESTATE_CHARS,
    OUTBOX_BACKOFF_SECONDS,
    PERIODIC_WARNING_INTERVAL_SECONDS,
    REASON_EXPIRED,
    REASON_PENDING_SIGN,
    REASON_PENDING_SIGN_UNRECOVERABLE,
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
from custom_messages.wire.kinds import PROTOCOL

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


_LEAD_AUDIENCE = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"}
_EDGE_AUDIENCE = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "gateway"}
_TEAM_AUDIENCE = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
_GW_SCOPE = f"gateway:{TEAM}:gateway-1"
_LEAD_SCOPE = f"host:{TEAM}:lead-host-1"
_TS_RECEIVER = Receiver(INSTALLATION, TEAM, "team_services", TEAM, "team-services-1")
_LEAD_RECEIVER = Receiver(INSTALLATION, TEAM, "agent", "lead", "lead-host-1", agent_role="lead")
_EDGE_RECEIVER = Receiver(INSTALLATION, TEAM, "edge", "gateway", "gateway-1")


def _sqlite_repo(tmp_path: Path, name: str = "outbox.db") -> Protocol1DurableOutboxRepository:
    return Protocol1DurableOutboxRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / name)))
    )


def _gateway_identity() -> HostIdentity:
    return example_identity("gateway-1", "test-gateway-key-1", 1)


def _lead_identity() -> HostIdentity:
    return example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})


def _host_keys(runtime: str, key_id: str) -> HostKeys:
    return HostKeys(
        runtime=runtime,
        key_id=key_id,
        application_key=fixtures.private_key(key_id),
        nats_seed=bytes(32),
    )


def _lead_store_bundle(store: Any, *, with_session: bool = True) -> tuple[Any, Any, HostIdentity]:
    cert = store.host_certificate(INSTALLATION, "lead-host-1", 3)
    assert cert is not None
    session = store.agent_session(INSTALLATION, TEAM, "s-lead-1") if with_session else None
    if with_session:
        assert session is not None
    keys = _host_keys("lead-host-1", "test-lead-key-1")
    identity = HostIdentity(
        keys,
        cert,
        sessions={"lead": session.session} if session is not None else {},
        session_records={"lead": session} if session is not None else {},
    )
    return cert, session, identity


def _renew_host_cert(store: Any, runtime: str, *, cert_id: str, epoch: int, now: datetime, days: int = 7) -> Any:
    base_doc = json.loads(
        (VALID_EXAMPLES.parent / "trust" / "certificates" / f"{runtime}.json").read_text(encoding="utf-8")
    )
    signed = sign_state(
        {
            "record": "certificate",
            "protocol": PROTOCOL,
            "key": f"host.{INSTALLATION}.{runtime}.{epoch}",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "test-authority-key-1"},
            "sequence": epoch,
            "issued_at": format_timestamp(now),
            "expires_at": format_timestamp(now + timedelta(days=days)),
            "body": {
                **base_doc["body"],
                "certificate_id": cert_id,
                "membership_epoch": epoch,
                "replaces": base_doc["body"]["certificate_id"],
                "issued_at": format_timestamp(now),
                "expires_at": format_timestamp(now + timedelta(days=days)),
            },
        },
        fixtures.private_key("test-authority-key-1"),
    )
    store.add(json.dumps(signed).encode("utf-8"), now=now)
    cert = store.host_certificate(INSTALLATION, runtime, epoch)
    assert cert is not None
    return cert


def _add_revocations(
    store: Any, *, now: datetime, sequence: int = 2, valid_delta: timedelta = timedelta(days=1)
) -> None:
    signed = sign_state(
        {
            "record": "revocations",
            "protocol": PROTOCOL,
            "key": f"revocations.{INSTALLATION}",
            "writer": {"type": "authority", "installation": INSTALLATION, "key_id": "test-authority-key-1"},
            "sequence": sequence,
            "issued_at": format_timestamp(now),
            "body": {
                "installation": INSTALLATION,
                "revocation_epoch": 1,
                "entries": [],
                "expires_at": format_timestamp(now + valid_delta),
            },
        },
        fixtures.private_key("test-authority-key-1"),
    )
    store.add(json.dumps(signed).encode("utf-8"), now=now)


def _add_lead_session(
    store: Any,
    *,
    session_id: str,
    writer_epoch: int,
    sequence: int,
    issued_at: datetime,
    started_at: datetime,
    ends_at: datetime,
    placement_revision: int | None = None,
) -> Any:
    base_doc = json.loads((VALID_EXAMPLES.parent / "trust" / "sessions" / "lead.json").read_text(encoding="utf-8"))
    body = {
        **base_doc["body"],
        "session": session_id,
        "started_at": format_timestamp(started_at),
        "ends_at": format_timestamp(ends_at),
    }
    if placement_revision is not None:
        body["placement_revision"] = placement_revision
    signed = sign_state(
        {
            "record": base_doc["record"],
            "protocol": PROTOCOL,
            "key": base_doc["key"].replace("s-lead-1", session_id),
            "writer": {
                "type": "host",
                "installation": INSTALLATION,
                "runtime": "team-services-1",
                "membership_epoch": writer_epoch,
                "key_id": "test-services-key-1",
            },
            "sequence": sequence,
            "issued_at": format_timestamp(issued_at),
            "expires_at": format_timestamp(ends_at),
            "body": body,
        },
        fixtures.private_key("test-services-key-1"),
    )
    store.add(json.dumps(signed).encode("utf-8"), now=issued_at)
    sess = store.agent_session(INSTALLATION, TEAM, session_id)
    assert sess is not None
    return sess


def _verify_wire(
    frame_bytes: bytes,
    subject: str,
    headers: dict[str, str],
    *,
    receiver: Receiver,
    store: Any,
    at: datetime,
    replay: Any = None,
) -> Any:
    return verify_frame(
        frame_bytes,
        receiver=receiver,
        trust=store,
        now=at,
        stored_at=at,
        arrived_on=subject,
        headers=headers,
        replay=replay if replay is not None else (lambda _k: None),
    )


def _stream_full_error(description: str = "full") -> APIError:
    return APIError(code=500, err_code=JS_ERR_STREAM_FULL, description=description)


def _make_outbox(
    repo: Protocol1DurableOutboxRepository,
    js: Any,
    clock: FakeClock,
    *,
    identity: Any,
    scope: str = _LEAD_SCOPE,
    **kwargs: Any,
) -> Protocol1DurableOutbox:
    provider = identity if callable(identity) else (lambda: identity)
    return Protocol1DurableOutbox(repo, js, owner_scope=scope, identity_provider=provider, clock=clock, **kwargs)


def test_copy_before_primary_and_real_frame_verification(tmp_path: Path) -> None:
    """task.request signs both primary and copy once, publishes copy to work.team before primary, and both verify."""

    repo, clock, js, gateway = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream(), _gateway_identity()
    outbox = _make_outbox(repo, js, clock, identity=gateway, scope=_GW_SCOPE, partitions=8)
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)

    result = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.request", team=TEAM, body=body, audience=_LEAD_AUDIENCE, authority=authority
        )
    )
    assert result.published is True and result.status == STATUS_PUBLISHED
    assert result.entry.copy_published_at_utc is not None and result.entry.primary_published_at_utc is not None

    # Order: copy to work.team FIRST, then primary to work.agent.lead.
    assert len(js.stored) == 2
    copy_subj, copy_bytes, copy_hdrs = js.stored[0]
    prim_subj, prim_bytes, prim_hdrs = js.stored[1]
    assert copy_subj == f"ua.v1.{TEAM}.gateway-1.work.team"
    assert prim_subj == f"ua.v1.{TEAM}.gateway-1.work.agent.lead"
    assert copy_hdrs[HEADER_KIND] == "task.request" and prim_hdrs[HEADER_KIND] == "task.request"
    assert copy_hdrs[HEADER_ID] != prim_hdrs[HEADER_ID] and copy_hdrs[HEADER_MSG_ID] != prim_hdrs[HEADER_MSG_ID]

    # Verify BOTH frames with the real protocol 1 verifier and TrustStore.
    store = fixtures.trust_store()
    at = clock.now + timedelta(seconds=1)
    assert (
        _verify_wire(copy_bytes, copy_subj, copy_hdrs, receiver=_TS_RECEIVER, store=store, at=at).body.task_id
        == body["task_id"]
    )
    assert (
        _verify_wire(prim_bytes, prim_subj, prim_hdrs, receiver=_LEAD_RECEIVER, store=store, at=at).body.task_id
        == body["task_id"]
    )


def test_copy_failure_blocks_primary_and_primary_retry_skips_acked_copy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """If work.team returns 10077, primary is NOT sent; once copy acks and primary fails, retry sends only primary."""

    repo, clock, js, gateway = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream(), _gateway_identity()
    outbox = _make_outbox(repo, js, clock, identity=gateway, scope=_GW_SCOPE)
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)

    # Script: copy fails with 10077 first, then copy succeeds and primary fails with 10077.
    full_err = _stream_full_error("maximum bytes exceeded")
    js.script.extend([("work.team", full_err, False), ("work.agent.lead", full_err, False)])

    with caplog.at_level(logging.WARNING):
        res1 = asyncio.run(
            outbox.enqueue_and_publish(
                kind="task.request", team=TEAM, body=body, audience=_LEAD_AUDIENCE, authority=authority
            )
        )
    assert res1.status == STATUS_RETRY_SCHEDULED and res1.reason == REASON_STREAM_FULL
    assert res1.entry.copy_published_at_utc is None
    assert len(js.attempts) == 1 and "work.team" in js.attempts[0][0]
    assert "event=protocol1_outbox_publish_deferred reason=stream_full" in caplog.text

    # Before backoff (1s) elapses, drain_once does not retry; after 1s copy succeeds and primary hits 10077.
    assert asyncio.run(outbox.drain_once()) == 0
    clock.advance(1.0)
    assert asyncio.run(outbox.drain_once()) == 1
    mid = repo.get(res1.entry.message_id)
    assert mid is not None and mid.copy_published_at_utc is not None and mid.primary_published_at_utc is None
    assert mid.status == STATUS_RETRY_SCHEDULED and mid.attempt_count == 2
    assert len(js.stored) == 1 and "work.team" in js.stored[0][0]

    # Advance 2s (second backoff step) -> drained by a drain-only outbox with NO signing identity; copy is not re-sent.
    clock.advance(2.0)
    drainer = Protocol1DurableOutbox.for_draining(repo, js, owner_scope=_GW_SCOPE, clock=clock)
    assert asyncio.run(drainer.drain_once()) == 1
    done = repo.get(res1.entry.message_id)
    assert done is not None and done.status == STATUS_PUBLISHED
    # Copy was NOT re-published; primary bytes on attempt 4 are byte-for-byte identical to attempt 3.
    assert [subj.rsplit(".", 1)[-1] for subj, _, _ in js.attempts] == ["team", "team", "lead", "lead"]
    assert js.attempts[2][1] == js.attempts[3][1] and js.attempts[2][2] == js.attempts[3][2]


def test_backoff_schedule_caps_at_60_seconds_for_10077_and_transport_errors(tmp_path: Path) -> None:
    """Backoff follows 1 -> 2 -> 5 -> 10 -> 30 -> 60s and caps at 60s."""

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream()
    outbox = _make_outbox(repo, js, clock, identity=_lead_identity())
    body = _load_example_body("person.notify", "administrators.json")
    full_err = _stream_full_error("stream full")

    # 7 failures: 6 backoff steps + 1 capped at 60s, mixing 10077 and TimeoutError.
    for idx in range(7):
        js.script.append(("", full_err if idx < 5 else NatsTimeoutError(), False))

    res = asyncio.run(
        outbox.enqueue_and_publish(kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
    )
    observed_delays = [(res.entry.next_attempt_at_utc - clock.now).total_seconds()]
    assert res.reason == REASON_STREAM_FULL

    for idx in range(1, 7):
        clock.advance(observed_delays[-1])
        res = asyncio.run(outbox.publish_entry(res.entry.message_id))
        observed_delays.append((res.entry.next_attempt_at_utc - clock.now).total_seconds())
        assert res.reason == (REASON_STREAM_FULL if idx < 5 else REASON_TRANSPORT_ERROR)

    assert observed_delays == [*OUTBOX_BACKOFF_SECONDS, 60.0]

    # Finally succeeds with exact saved bytes unchanged from attempt 1.
    clock.advance(60.0)
    assert asyncio.run(outbox.publish_entry(res.entry.message_id)).published is True
    assert all(payload == js.attempts[0][1] for _, payload, _ in js.attempts)
    assert all(hdrs == js.attempts[0][2] for _, _, hdrs in js.attempts)


def test_frame_and_authority_token_expiry_report_once_and_never_resign(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Expired frames or expired authority tokens mark expired without re-signing and retry unreported callbacks."""

    repo, clock, js, gateway = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream(), _gateway_identity()
    reported: list[str] = []
    fail_callback = {"once": True}

    async def on_expired(entry: DurableOutboxEntry) -> None:
        if fail_callback["once"]:
            fail_callback["once"] = False
            raise RuntimeError("transient notification failure")
        reported.append(entry.message_id)

    outbox = _make_outbox(repo, js, clock, identity=gateway, scope=_GW_SCOPE, on_expired=on_expired)
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(
        gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now, lifetime_seconds=60
    )
    entry = outbox.enqueue(
        kind="task.request",
        team=TEAM,
        body=body,
        audience=_LEAD_AUDIENCE,
        authority=authority,
        lifetime_seconds=3600,
        correlation={"conversation_id": "conv_exp"},
    )
    # Authority token expires in 60s while frame itself lasts 3600s -> effective expiry is 60s.
    assert entry.effective_expires_at_utc == clock.now + timedelta(seconds=60)

    # Advance past authority expiry before publishing -> must NOT publish or re-sign; first callback raises so report
    # retries.
    clock.advance(61.0)
    with caplog.at_level(logging.ERROR):
        res = asyncio.run(outbox.publish_entry(entry.message_id))

    assert res.expired is True and res.status == STATUS_EXPIRED and res.reason == REASON_EXPIRED
    assert js.attempts == [], "expired entry must never be published or re-signed"
    assert "event=protocol1_outbox_expired" in caplog.text
    assert f"message_id={entry.message_id}" in caplog.text and "token_expired=true" in caplog.text
    stored = repo.get(entry.message_id)
    assert stored is not None and stored.failure_reported_at_utc is None and reported == []

    # Next drain retries the unreported expiry callback once its 1s backoff elapses and marks it reported; later drain
    # is a no-op.
    assert asyncio.run(outbox.drain_once()) == 0
    clock.advance(OUTBOX_BACKOFF_SECONDS[0])
    assert asyncio.run(outbox.drain_once()) == 1
    assert reported == [entry.message_id]
    stored_after = repo.get(entry.message_id)
    assert stored_after is not None and stored_after.failure_reported_at_utc is not None
    assert asyncio.run(outbox.drain_once()) == 0 and reported == [entry.message_id]


def test_c02_fault_injected_retry_past_duplicate_window_and_cert_renewal_is_recognised_as_duplicate(
    tmp_path: Path,
) -> None:
    """C02: Attempt 1 stored in JetStream then ack lost (timeout); after >120s AND host certificate renewal,
    retry sends exact saved bytes unchanged; receiver verifies against issue-time cert and recognises duplicate."""

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(BASE_TIME), FaultyJetStream()
    store = fixtures.trust_store()
    old_cert = store.host_certificate(INSTALLATION, "gateway-1", 1)
    assert old_cert is not None
    gateway_keys = _host_keys("gateway-1", "test-gateway-key-1")
    # Mutable current identity: will switch to a renewed epoch-2 certificate before retry.
    current_identity = {"id": HostIdentity(gateway_keys, old_cert)}
    outbox = _make_outbox(repo, js, clock, identity=lambda: current_identity["id"], scope=_GW_SCOPE)
    body = _load_example_body("task.request", "for-person.json")
    authority = _signed_root_authority(
        current_identity["id"], root_task_id=body["work"]["root_task_id"], issued_at=clock.now, lifetime_seconds=3600
    )

    # Fault injection: copy succeeds, primary is STORED in JetStream on attempt 1, then ack times out.
    js.script.append(("work.agent.lead", NatsTimeoutError(), True))
    res1 = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.request", team=TEAM, body=body, audience=_LEAD_AUDIENCE, authority=authority
        )
    )
    assert res1.status == STATUS_RETRY_SCHEDULED and res1.reason == REASON_TRANSPORT_ERROR and len(js.stored) == 2
    first_primary_subj, first_primary_bytes, first_primary_hdrs = js.stored[1]

    # Lead receives and admits attempt 1, recording its (ReplayKey -> frame_digest) in the replay ledger.
    replay_ledger: dict[ReplayKey, str] = {}
    admitted_1 = _verify_wire(
        first_primary_bytes,
        first_primary_subj,
        first_primary_hdrs,
        receiver=_LEAD_RECEIVER,
        store=store,
        at=clock.now + timedelta(seconds=1),
        replay=replay_ledger.get,
    )
    replay_ledger[admitted_1.replay_key] = admitted_1.frame_digest

    # Advance 180s (past NATS's 120s duplicate window) AND renew gateway-1 to membership_epoch=2.
    clock.advance(180.0)
    renewed_cert = _renew_host_cert(store, "gateway-1", cert_id="cert_gateway_2", epoch=2, now=clock.now)
    current_identity["id"] = HostIdentity(gateway_keys, renewed_cert)

    # Attempt 2 drains past the 120s window while gateway-1 holds epoch 2; exact saved epoch-1 bytes stay unchanged.
    assert asyncio.run(outbox.drain_once()) == 1 and len(js.stored) == 3
    retry_subj, retry_bytes, retry_hdrs = js.stored[2]
    assert (retry_subj, retry_bytes, retry_hdrs) == (first_primary_subj, first_primary_bytes, first_primary_hdrs)

    # Receiver verifies retry against issue-time cert (epoch 1) and recognises exact duplicate via replay ledger.
    admitted_2 = _verify_wire(
        retry_bytes,
        retry_subj,
        retry_hdrs,
        receiver=_LEAD_RECEIVER,
        store=store,
        at=clock.now + timedelta(seconds=1),
        replay=replay_ledger.get,
    )
    assert admitted_2.replay_key == admitted_1.replay_key and admitted_2.frame_digest == admitted_1.frame_digest
    assert replay_ledger.get(admitted_2.replay_key) == admitted_2.frame_digest


def test_outbox_size_header_and_kind_guardrails_and_prune(tmp_path: Path) -> None:
    """Outbox refuses non-durable kinds, oversized frames/headers, drain-only enqueue, and prunes old rows."""

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream()
    outbox = _make_outbox(repo, js, clock, identity=_gateway_identity(), scope=_GW_SCOPE)
    drainer = Protocol1DurableOutbox.for_draining(repo, js, owner_scope=_GW_SCOPE, clock=clock)

    with pytest.raises(DurableOutboxError, match="drain-only"):
        drainer.enqueue(
            kind="delivery.receipt",
            team=TEAM,
            body={"receipt_id": "rcpt_1", "delivered_at": format_timestamp(clock.now), "status": "delivered"},
            audience=_TEAM_AUDIENCE,
        )
    with pytest.raises(DurableOutboxError, match="not a durable"):
        outbox.enqueue(kind="sessions.open", team=TEAM, body={}, audience=_TEAM_AUDIENCE)

    body = _load_example_body("person.notify", "administrators.json")
    lead_outbox = _make_outbox(repo, js, clock, identity=_lead_identity())
    with pytest.raises(DurableHeadersTooLarge, match="tracestate"):
        lead_outbox.enqueue(
            kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead", tracestate="a" * 513
        )

    # Patch MAX_FRAME_BYTES locally to verify DurableFrameTooLarge triggers cleanly.
    import protocol1_durable.durable_outbox as outbox_mod

    orig_max = outbox_mod.MAX_FRAME_BYTES
    try:
        outbox_mod.MAX_FRAME_BYTES = 128  # type: ignore[misc]
        with pytest.raises(DurableFrameTooLarge):
            lead_outbox.enqueue(
                kind="person.notify", team=TEAM, body=dict(body, text="x" * 1024), audience=_EDGE_AUDIENCE, agent="lead"
            )
    finally:
        outbox_mod.MAX_FRAME_BYTES = orig_max  # type: ignore[misc]

    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.edge.web") == f"UA1_EDGE_WORK_{TEAM}"
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.team") == f"UA1_TEAM_WORK_{TEAM}"
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.pool.workers") == f"UA1_POOL_WORK_{TEAM}"
    assert stream_name_for_subject(f"ua.v1.{TEAM}.gw.work.agent.lead", partitions=4).startswith(f"UA1_PART_{TEAM}~")

    res = asyncio.run(
        lead_outbox.enqueue_and_publish(
            kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead"
        )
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

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream()
    outbox = _make_outbox(repo, js, clock, identity=_lead_identity())
    body = _load_example_body("task.result", "completed.json")
    entry = outbox.enqueue(kind="task.result", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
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

    assert calls["n"] >= 2 and "event=protocol1_outbox_drain_error" in caplog.text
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

    repo, clock = _sqlite_repo(tmp_path), FakeClock()
    bad_ids: set[str] = set()
    published_ids: list[str] = []

    class _SelectiveValueErrorJS:
        async def publish(
            self, subject: str, payload: bytes, *, headers: dict[str, str] | None = None, timeout: float | None = None
        ) -> Any:
            msg_id = (headers or {}).get(HEADER_ID, "")
            if msg_id in bad_ids:
                raise ValueError("simulated bad header rejected by client")
            published_ids.append(msg_id)
            return SimpleNamespace(stream="UA1_EDGE_WORK_team_alpha", seq=len(published_ids))

    outbox = _make_outbox(repo, _SelectiveValueErrorJS(), clock, identity=_lead_identity())
    body = _load_example_body("person.notify", "agent.json")
    first = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
    clock.advance(0.1)
    second = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
    clock.advance(0.1)
    third = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
    bad_ids.add(first.message_id)

    with caplog.at_level(logging.ERROR):
        assert asyncio.run(outbox.drain_once()) == 3
    assert published_ids == [second.message_id, third.message_id]
    assert "event=protocol1_outbox_publish_failed" in caplog.text
    assert first.message_id in caplog.text and "error_type=ValueError" in caplog.text
    first_row = repo.get(first.message_id)
    assert first_row is not None and first_row.status == STATUS_RETRY_SCHEDULED
    assert first_row.last_error_code == REASON_UNEXPECTED_ERROR and first_row.attempt_count == 1
    assert repo.count_pending(outbox.owner_scope) == 1

    # A fourth newly enqueued entry arrives at the front of list_due ahead of the backed-off first entry.
    clock.advance(0.2)
    fourth = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
    assert [e.message_id for e in repo.list_due(outbox.owner_scope, now_utc=clock.now)] == [fourth.message_id]


def test_c15_failing_expiry_report_backs_off_skips_same_pass_and_serializes_concurrent_calls(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C15: failing on_expired backs off without per-poll spam, does not double-run in one drain, and is _in_flight guarded."""

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream()
    calls: list[str] = []
    fail_reporter = {"fail": True}

    def flaky_reporter(entry: Any) -> None:
        calls.append(entry.message_id)
        if fail_reporter["fail"]:
            raise RuntimeError("drain-only process cannot sign person.notify")

    outbox = _make_outbox(repo, js, clock, identity=_lead_identity(), on_expired=flaky_reporter)
    body = _load_example_body("person.notify", "agent.json")
    entry = outbox.enqueue(
        kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead", lifetime_seconds=10
    )

    # Expire the entry; drain 1 must invoke reporter ONCE (not twice via second loop) and schedule +1s backoff.
    clock.advance(11.0)
    with caplog.at_level(logging.ERROR):
        asyncio.run(outbox.drain_once())
    assert len(calls) == 1
    row = repo.get(entry.message_id)
    assert row is not None and row.status == STATUS_EXPIRED and row.failure_reported_at_utc is None
    assert row.report_attempt_count == 1
    assert row.next_report_at_utc == clock.now + timedelta(seconds=OUTBOX_BACKOFF_SECONDS[0])

    # Before 1s backoff expires, drain does not call reporter; at +1s (attempt 2 -> +2s backoff) calls once, then
    # stays silent at +1s.
    clock.advance(0.5)
    asyncio.run(outbox.drain_once())
    assert len(calls) == 1
    clock.advance(0.5)
    asyncio.run(outbox.drain_once())
    assert len(calls) == 2
    clock.advance(1.0)
    asyncio.run(outbox.drain_once())
    assert len(calls) == 2

    # Concurrent publish_entry + drain_once on the same expired entry reports only once (C15 _in_flight guard).
    clock.advance(2.0)
    fail_reporter["fail"] = False
    started, release = asyncio.Event(), asyncio.Event()
    concurrent_calls: list[str] = []

    async def slow_reporter(expired_entry: Any) -> None:
        concurrent_calls.append(expired_entry.message_id)
        started.set()
        await release.wait()

    concurrent_outbox = Protocol1DurableOutbox.for_draining(
        repo, js, owner_scope=_LEAD_SCOPE, clock=clock, on_expired=slow_reporter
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

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream()
    outbox = _make_outbox(
        repo, js, clock, identity=_lead_identity(), periodic_warning_interval_seconds=PERIODIC_WARNING_INTERVAL_SECONDS
    )
    body = _load_example_body("person.notify", "agent.json")
    created_at = clock.now
    entry = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")

    backlog = outbox.pending_backlog()
    assert backlog.pending_count == 1 and backlog.oldest_created_at_utc == created_at

    # Exhaust attempts 1..6 (all 6 log warnings); attempt 7 inside the 10-minute periodic window stays quiet.
    for expected_delay in OUTBOX_BACKOFF_SECONDS:
        js.script.append(("work.edge.gateway", _stream_full_error(), False))
        asyncio.run(outbox.publish_entry(entry.message_id))
        clock.advance(expected_delay)

    caplog.clear()
    js.script.append(("work.edge.gateway", _stream_full_error(), False))
    with caplog.at_level(logging.WARNING):
        asyncio.run(outbox.publish_entry(entry.message_id))
    assert "event=protocol1_outbox_publish_deferred" not in caplog.text

    # Advance past the 10-minute periodic interval: attempt 8 MUST emit a WARNING with attempt=8 and age_seconds.
    clock.advance(PERIODIC_WARNING_INTERVAL_SECONDS)
    caplog.clear()
    js.script.append(("work.edge.gateway", _stream_full_error(), False))
    with caplog.at_level(logging.WARNING):
        asyncio.run(outbox.publish_entry(entry.message_id))
    assert "event=protocol1_outbox_publish_deferred" in caplog.text
    assert "attempt=8" in caplog.text and "age_seconds=" in caplog.text


def test_f7_cross_thread_in_flight_coordination_no_premature_false_and_single_on_expired(tmp_path: Path) -> None:
    """F7 / CON-2: cross-thread worker enqueue_and_publish + drainer never returns premature published=False or double-runs on_expired."""
    import threading
    import time

    repo, clock, gateway = _sqlite_repo(tmp_path), FakeClock(), _gateway_identity()
    publish_started, release_publish = threading.Event(), threading.Event()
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
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(coro, host_loop))

    try:
        scope = f"host:{TEAM}:lead"
        outbox = _make_outbox(repo, _SlowJs(), clock, identity=gateway, scope=scope, run_on_js_loop=_run_on_host_loop)
        body = _load_example_body("person.notify", "code.json")
        audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}

        worker_result: dict[str, Any] = {}
        t_worker = threading.Thread(
            target=lambda: worker_result.__setitem__(
                "res",
                asyncio.run(outbox.enqueue_and_publish(kind="person.notify", team=TEAM, body=body, audience=audience)),
            )
        )
        t_worker.start()
        assert publish_started.wait(timeout=3.0)
        # Concurrently run drain_once on host loop while worker publish is in flight: drainer skips it,
        # and a second publish_entry on another thread waits for the real outcome rather than returning published=False.
        assert asyncio.run_coroutine_threadsafe(outbox.drain_once(), host_loop).result(timeout=3.0) == 0

        entry_id = repo.list_due(scope, now_utc=clock.now)[0].message_id
        waiter_result: dict[str, Any] = {}
        t_waiter = threading.Thread(
            target=lambda: waiter_result.__setitem__("res", asyncio.run(outbox.publish_entry(entry_id)))
        )
        t_waiter.start()
        time.sleep(0.05)
        release_publish.set()
        t_worker.join(timeout=5.0)
        t_waiter.join(timeout=5.0)
        assert worker_result["res"].published is True and waiter_result["res"].published is True
        assert len(publish_calls) == 1

        # Part B: Concurrent publish_entry across two threads on an expired entry invokes on_expired ONCE.
        expired_calls: list[str] = []
        exp_started, exp_release = threading.Event(), threading.Event()

        async def _slow_on_expired(entry: Any) -> None:
            expired_calls.append(entry.message_id)
            exp_started.set()
            await asyncio.to_thread(exp_release.wait, 5.0)

        outbox_exp = _make_outbox(repo, _SlowJs(), clock, identity=gateway, scope=scope, on_expired=_slow_on_expired)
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

    repo, clock, js = _sqlite_repo(tmp_path), FakeClock(), FaultyJetStream()
    outbox = _make_outbox(
        repo, js, clock, identity=_gateway_identity(), scope=f"agent:{TEAM}:old_worker", on_expired=None
    )
    body = _load_example_body("person.notify", "code.json")
    audience = {"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"}

    # F17: deduplicate_unsent=True reuses existing unsent entry instead of creating duplicate message_ids.
    e1 = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, deduplicate_unsent=True)
    e2 = outbox.enqueue(kind="person.notify", team=TEAM, body=body, audience=audience, deduplicate_unsent=True)
    assert e1.message_id == e2.message_id
    assert repo.list_pending_owner_scopes(f"agent:{TEAM}:") == [f"agent:{TEAM}:old_worker"]

    # F14: Advance past expiry with on_expired=None -> marks failure_reported_at_utc, next drain_once returns 0, prune
    # deletes it.
    clock.advance(10 * 86400)
    assert asyncio.run(outbox.drain_once()) == 1
    assert asyncio.run(outbox.drain_once()) == 0
    assert asyncio.run(outbox.drain_once()) == 0
    stored = repo.get(e1.message_id)
    assert stored is not None and stored.status == STATUS_EXPIRED and stored.failure_reported_at_utc is not None
    assert repo.list_pending_owner_scopes(f"agent:{TEAM}:") == []
    assert repo.prune_completed(older_than_utc=clock.now + timedelta(seconds=1)) == 1


def test_outbox_idempotency_index_and_lookup_helpers(tmp_path: Path) -> None:
    """C06 / C07: idempotency index exists and lookup helpers distinguish active vs published entries."""

    import sqlite3
    from storage.protocol1_durable_types import IdempotentOutboxEntry

    db_path = tmp_path / "outbox_idem.db"
    repo = _sqlite_repo(tmp_path, "outbox_idem.db")
    with sqlite3.connect(db_path) as conn:
        indexes = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'protocol1_durable_outbox'"
            ).fetchall()
        }
    assert "idx_protocol1_durable_outbox_idem" in indexes

    clock, js, gateway = FakeClock(), FaultyJetStream(), _gateway_identity()
    outbox = _make_outbox(repo, js, clock, identity=gateway, scope=_GW_SCOPE)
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

    # First publish fails -> retry_scheduled -> active lookup finds it, published lookup returns None.
    js.script.append(("work.team", _stream_full_error(), False))
    res1 = asyncio.run(
        outbox.enqueue_and_publish(
            kind="access.resolved",
            team=TEAM,
            body=body,
            audience=_TEAM_AUDIENCE,
            authority=authority,
            deduplicate_unsent=True,
        )
    )
    assert res1.status == STATUS_RETRY_SCHEDULED
    idem_key = res1.entry.primary_idempotency_key
    active = repo.find_active_by_idempotency_key(_GW_SCOPE, kind="access.resolved", idempotency_key=idem_key)
    assert active is not None and active.message_id == res1.entry.message_id
    assert repo.find_published_by_idempotency_key(_GW_SCOPE, kind="access.resolved", idempotency_key=idem_key) is None
    assert repo.find_active_by_idempotency_key(_GW_SCOPE, kind="task.request", idempotency_key=idem_key) is None

    # After drainer publishes it -> active lookup returns None, published lookup returns the entry.
    clock.advance(1.0)
    assert asyncio.run(outbox.drain_once()) == 1
    assert repo.find_active_by_idempotency_key(_GW_SCOPE, kind="access.resolved", idempotency_key=idem_key) is None
    published = repo.find_published_by_idempotency_key(_GW_SCOPE, kind="access.resolved", idempotency_key=idem_key)
    assert (
        published is not None and published.message_id == res1.entry.message_id and published.status == STATUS_PUBLISHED
    )
    existing = repo.find_existing_by_idempotency_key(_GW_SCOPE, kind="access.resolved", idempotency_key=idem_key)
    assert existing is not None and existing.message_id == res1.entry.message_id

    # F10 (CON-5): Transactional deduplication against 'published' inside enqueue() prevents a second row
    # when a concurrent drainer publishes E1 between pre-check and enqueue.
    second_candidate = outbox.prepare_entry(
        kind="access.resolved", team=TEAM, body=body, audience=_TEAM_AUDIENCE, authority=authority
    )
    assert second_candidate.message_id != res1.entry.message_id
    deduped = repo.enqueue(second_candidate, deduplicate_unsent=True, deduplicate_published=True)
    assert deduped.message_id == res1.entry.message_id and deduped.status == STATUS_PUBLISHED

    # F10 (ARC-2 / CON-5): publish_or_enqueue_idempotent never calls build_entry when already published.
    build_calls = 0

    def _never_called() -> IdempotentOutboxEntry:
        nonlocal build_calls
        build_calls += 1
        return IdempotentOutboxEntry(team=TEAM, body=body, audience=_TEAM_AUDIENCE, authority=authority)

    res_already = asyncio.run(
        outbox.publish_or_enqueue_idempotent(
            kind="access.resolved", idempotency_key=idem_key, build_entry=_never_called
        )
    )
    assert res_already.published is True and res_already.entry.message_id == res1.entry.message_id and build_calls == 0

    # Simulate TOCTOU race: pre-check returns None (fresh key), and while build_entry runs,
    # a concurrent writer inserts & publishes the entry before repo.enqueue runs.
    body_race = dict(body, decision_id="dec:toctou_race_1")
    idem_race = outbox.prepare_entry(
        kind="access.resolved", team=TEAM, body=body_race, audience=_TEAM_AUDIENCE, authority=authority
    ).primary_idempotency_key
    pub_count_before = len(js.stored)
    winner_id_holder: list[str] = []

    async def _build_with_concurrent_publish() -> IdempotentOutboxEntry:
        winner = await outbox.enqueue_and_publish(
            kind="access.resolved", team=TEAM, body=body_race, audience=_TEAM_AUDIENCE, authority=authority
        )
        assert winner.published is True
        winner_id_holder.append(winner.entry.message_id)
        return IdempotentOutboxEntry(team=TEAM, body=body_race, audience=_TEAM_AUDIENCE, authority=authority)

    race_res = asyncio.run(
        outbox.publish_or_enqueue_idempotent(
            kind="access.resolved", idempotency_key=idem_race, build_entry=_build_with_concurrent_publish
        )
    )
    assert race_res.published is True and race_res.entry.message_id == winner_id_holder[0]
    assert len(js.stored) == pub_count_before + 1, "TOCTOU loser must NOT publish a second frame"


@pytest.mark.live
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
        # F12 (TST-5): verify idx_protocol1_durable_outbox_idem and idempotency lookups on PostgreSQL.
        with psycopg.connect(dsn) as pg_conn:
            pg_indexes = {
                row[0]
                for row in pg_conn.execute(
                    "SELECT indexname FROM pg_indexes WHERE schemaname = %s AND tablename = 'protocol1_durable_outbox'",
                    (schema,),
                ).fetchall()
            }
        assert "idx_protocol1_durable_outbox_idem" in pg_indexes

        clock, js, gateway = FakeClock(), FaultyJetStream(), _gateway_identity()
        scope = f"gateway:{TEAM}:gateway-pg"
        outbox = _make_outbox(repo, js, clock, identity=gateway, scope=scope)
        body = _load_example_body("task.request", "for-person.json")
        authority = _signed_root_authority(gateway, root_task_id=body["work"]["root_task_id"], issued_at=clock.now)

        js.script.append(("work.agent.lead", _stream_full_error(), False))
        res1 = asyncio.run(
            outbox.enqueue_and_publish(
                kind="task.request", team=TEAM, body=body, audience=_LEAD_AUDIENCE, authority=authority
            )
        )
        assert res1.status == STATUS_RETRY_SCHEDULED and res1.entry.copy_published_at_utc is not None
        assert repo.count_pending(scope) == 1

        idem_key = res1.entry.primary_idempotency_key
        active_pg = repo.find_active_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key)
        assert active_pg is not None and active_pg.message_id == res1.entry.message_id
        assert repo.find_published_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key) is None
        existing_pg = repo.find_existing_by_idempotency_key(scope, kind="task.request", idempotency_key=idem_key)
        assert existing_pg is not None and existing_pg.message_id == res1.entry.message_id

        clock.advance(1.0)
        assert asyncio.run(outbox.drain_once()) == 1 and repo.count_pending(scope) == 0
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
    old_cert, old_session, initial_identity = _lead_store_bundle(store)
    # Start clock AFTER old_cert and old_session have both expired (simulated multi-day cut-off).
    clock = FakeClock(max(old_cert.expires_at, old_session.ends_at) + timedelta(hours=2))
    js = FaultyJetStream()
    current_identity = {"id": initial_identity}
    outbox = _make_outbox(repo, js, clock, identity=lambda: current_identity["id"])

    body = _load_example_body("task.result", "completed.json")
    res_pending = asyncio.run(
        outbox.enqueue_and_publish(kind="task.result", team=TEAM, body=body, audience=_EDGE_AUDIENCE, agent="lead")
    )
    assert (
        res_pending.published is False
        and res_pending.status == STATUS_PENDING_SIGN
        and res_pending.reason == REASON_PENDING_SIGN
    )
    assert js.stored == []
    fixed_msg_id, fixed_copy_id, fixed_idem = (
        res_pending.entry.message_id,
        res_pending.entry.copy_message_id,
        res_pending.entry.primary_idempotency_key,
    )
    assert fixed_copy_id is not None and res_pending.entry.primary_frame_text == ""
    assert res_pending.entry.pending_sign_payload is not None and repo.count_pending(_LEAD_SCOPE) == 1

    # Drain-only outbox (for_draining, identity_provider=None) MUST skip pending_sign entries without failing.
    drainer = Protocol1DurableOutbox.for_draining(repo, js, owner_scope=_LEAD_SCOPE, clock=clock)
    clock.advance(0.5)
    assert asyncio.run(drainer.drain_once()) == 0
    direct_drainer_res = asyncio.run(drainer.publish_entry(fixed_msg_id))
    assert (
        direct_drainer_res.status == STATUS_PENDING_SIGN and direct_drainer_res.published is False and js.stored == []
    )

    # Renew host cert (epoch 4), team_services cert (epoch 3, to sign new session), session, and revocations at
    # clock.now.
    renewed_cert = _renew_host_cert(store, "lead-host-1", cert_id="cert_lead_host_4", epoch=4, now=clock.now)
    _renew_host_cert(store, "team-services-1", cert_id="cert_ts_3", epoch=3, now=clock.now)
    renewed_sess = _add_lead_session(
        store,
        session_id="s-lead-2",
        writer_epoch=3,
        sequence=2,
        issued_at=clock.now,
        started_at=clock.now,
        ends_at=clock.now + timedelta(days=1),
        placement_revision=2,
    )
    _add_revocations(store, now=clock.now, sequence=2)
    current_identity["id"] = (
        current_identity["id"]
        .with_certificate(renewed_cert)
        .with_session("lead", renewed_sess.session, record=renewed_sess)
    )

    # Notify renewal -> immediately makes pending_sign due -> drain signs once atomically and publishes copy then
    # primary.
    assert outbox.notify_identity_renewed() == 1
    assert asyncio.run(outbox.drain_once()) == 1 and len(js.stored) == 2

    copy_subj, copy_bytes, copy_hdrs = js.stored[0]
    prim_subj, prim_bytes, prim_hdrs = js.stored[1]
    assert copy_subj == f"ua.v1.{TEAM}.lead-host-1.work.team"
    assert prim_subj == f"ua.v1.{TEAM}.lead-host-1.work.edge.gateway"
    copy_doc, prim_doc = json.loads(copy_bytes.decode("utf-8")), json.loads(prim_bytes.decode("utf-8"))
    assert prim_doc["message_id"] == fixed_msg_id and prim_doc["idempotency_key"] == fixed_idem
    assert copy_doc["message_id"] == fixed_copy_id and copy_doc["causation_id"] == fixed_msg_id

    # Real verify_frame verifies BOTH copy and primary; finalized row clears pending_sign_payload and resists overwrite.
    at = clock.now + timedelta(seconds=1)
    assert (
        _verify_wire(copy_bytes, copy_subj, copy_hdrs, receiver=_TS_RECEIVER, store=store, at=at).frame.causation_id
        == fixed_msg_id
    )
    assert (
        _verify_wire(prim_bytes, prim_subj, prim_hdrs, receiver=_EDGE_RECEIVER, store=store, at=at).frame.message_id
        == fixed_msg_id
    )

    stored_row = repo.get(fixed_msg_id)
    assert stored_row is not None and stored_row.status == STATUS_PUBLISHED and stored_row.pending_sign_payload is None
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
    """Lead ruling C01 + C22: Sign real frame at day 6.9 under original cert+session, advance past day 7
    and renew both cert (epoch 4) and session, then verify exact saved bytes twice through real
    verify_frame + Protocol1ReplayLedger (NEW then DUPLICATE), while tampered body under the same
    message_id is refused as 'replayed' (CONFLICT)."""

    from protocol1_durable.durable_outbox import sign_durable_frame

    store = fixtures.trust_store()
    old_cert, old_session, old_identity = _lead_store_bundle(store)
    # Day 6.9: just before old_session ends (valid under old_cert + old_session); then advance past expiry and renew.
    day_6_9 = min(old_cert.expires_at, old_session.ends_at) - timedelta(hours=2)
    body = _load_example_body("task.result", "completed.json")
    signed_day69 = sign_durable_frame(
        identity=old_identity,
        kind="task.result",
        team=TEAM,
        body=body,
        audience=_EDGE_AUDIENCE,
        issued_at=day_6_9,
        agent="lead",
    )

    # Keep within frame expiry (7d from day_6_9) if old_cert lasted longer than old_session.
    after_renewal = max(old_cert.expires_at, old_session.ends_at) + timedelta(hours=1)
    if after_renewal >= signed_day69.expires_at_utc:
        after_renewal = old_session.ends_at + timedelta(hours=1)
    _renew_host_cert(store, "lead-host-1", cert_id="cert_lead_host_4", epoch=4, now=after_renewal)
    _add_revocations(store, now=after_renewal, sequence=2)

    ledger = Protocol1ReplayLedger(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "replay_c22.db"))),
        receiver_scope="edge:gateway",
    )

    # Delivery 1 of exact day-6.9 saved bytes after renewal -> verifies against issue-time cert+session -> NEW.
    verified_1 = _verify_wire(
        signed_day69.frame_bytes,
        signed_day69.subject,
        signed_day69.headers,
        receiver=_EDGE_RECEIVER,
        store=store,
        at=after_renewal,
        replay=ledger.lookup,
    )
    adm_1 = ReplayAdmission.from_verified("edge:gateway", verified_1, now=after_renewal)
    assert ledger.record_standalone(adm_1) is ReplayStatus.NEW

    # Delivery 2 of exact day-6.9 saved bytes -> verifies and deduplicates -> DUPLICATE.
    t2 = after_renewal + timedelta(seconds=10)
    verified_2 = _verify_wire(
        signed_day69.frame_bytes,
        signed_day69.subject,
        signed_day69.headers,
        receiver=_EDGE_RECEIVER,
        store=store,
        at=t2,
        replay=ledger.lookup,
    )
    assert (
        ledger.record_standalone(ReplayAdmission.from_verified("edge:gateway", verified_2, now=t2))
        is ReplayStatus.DUPLICATE
    )

    # Tampered body under the SAME message_id & epoch -> refused by verify_frame as 'replayed' (and ledger CONFLICT).
    tampered_frame = sign_durable_frame(
        identity=old_identity,
        kind="task.result",
        team=TEAM,
        body=dict(body, summary="Tampered summary content"),
        audience=_EDGE_AUDIENCE,
        issued_at=day_6_9,
        agent="lead",
        message_id=signed_day69.message_id,
    )
    with pytest.raises(FrameRefused) as exc_info:
        _verify_wire(
            tampered_frame.frame_bytes,
            tampered_frame.subject,
            tampered_frame.headers,
            receiver=_EDGE_RECEIVER,
            store=store,
            at=after_renewal + timedelta(seconds=20),
            replay=ledger.lookup,
        )
    assert exc_info.value.code == "replayed"
    tampered_adm = ReplayAdmission(
        receiver_scope="edge:gateway",
        installation=adm_1.installation,
        runtime=adm_1.runtime,
        membership_epoch=adm_1.membership_epoch,
        message_id=adm_1.message_id,
        kind=adm_1.kind,
        frame_digest="tampered_digest_different",
        idempotency_key=adm_1.idempotency_key,
        admitted_at_utc=after_renewal + timedelta(seconds=20),
        keep_until_utc=adm_1.keep_until_utc,
    )
    assert ledger.record_standalone(tampered_adm) is ReplayStatus.CONFLICT


def test_c19_in_place_session_renewal_signs_immediately_and_unblocks_pending_sign(tmp_path: Path) -> None:
    """C19: In-place sessions.renew (same session id, later ends_at) updates live trust and signs
    immediately past original ends_at, and also unblocks any pending_sign row created while lapsed."""

    from custom_transport.protocol1.trust_state import PersistentTrustStore

    repo = _sqlite_repo(tmp_path, "c19_renew.db")
    store = fixtures.trust_store()
    cert, orig_session, stale_snapshot_identity = _lead_store_bundle(store)
    day_6 = orig_session.ends_at - timedelta(days=1)
    day_8 = orig_session.ends_at + timedelta(days=1)
    assert cert.valid_at(day_8)

    persistent_trust = PersistentTrustStore(store, tmp_path / "trust-state.json")
    clock, js = FakeClock(day_8), FaultyJetStream()
    outbox = _make_outbox(
        repo,
        js,
        clock,
        identity=stale_snapshot_identity,
        can_sign=lambda ident, t, a, m: ident.can_sign_at(team=t, agent=a, moment=m, trust_store=persistent_trust),
    )

    # Case 1: Before any renewal, day 8 really IS expired -> pending_sign (stale_snapshot_identity holds day-0 session).
    body_lapsed = _load_example_body("task.result", "completed.json")
    res_lapsed = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.result", team=TEAM, body=body_lapsed, audience=_EDGE_AUDIENCE, agent="lead"
        )
    )
    assert res_lapsed.status == STATUS_PENDING_SIGN and js.stored == []

    # Renew s-lead-1 IN PLACE (same session id, ends_at = day 6 + 7d); can_sign consults trust_store despite stale
    # snapshot.
    _add_lead_session(
        store,
        session_id="s-lead-1",
        writer_epoch=2,
        sequence=2,
        issued_at=day_6,
        started_at=orig_session.started_at,
        ends_at=day_6 + timedelta(days=7),
    )
    _add_revocations(store, now=day_8, sequence=12, valid_delta=timedelta(hours=12))
    assert outbox.notify_identity_renewed() == 1
    assert asyncio.run(outbox.drain_once()) == 1 and len(js.stored) == 2

    # Case 2: New frame enqueued at day 8 after in-place renewal signs AT ONCE (never pending_sign) and verifies.
    res_fresh = asyncio.run(
        outbox.enqueue_and_publish(
            kind="task.result",
            team=TEAM,
            body=dict(body_lapsed, task_id="task_sub_day8", sequence=2),
            audience=_EDGE_AUDIENCE,
            agent="lead",
        )
    )
    assert res_fresh.published is True and res_fresh.status == STATUS_PUBLISHED
    prim_subj, prim_bytes, prim_hdrs = js.stored[-1]
    verified = _verify_wire(
        prim_bytes, prim_subj, prim_hdrs, receiver=_EDGE_RECEIVER, store=store, at=day_8 + timedelta(seconds=1)
    )
    assert verified.frame.message_id == res_fresh.entry.message_id


def test_c20_wrong_team_raises_and_expired_pending_sign_runs_failure_handler(tmp_path: Path) -> None:
    """C20: Wrong team still raises IdentityError immediately; an expired pending_sign task.result
    exposes its body via body_dict() so handle_agent_outbox_expired records failure and notifies person."""

    from custom_agents.agent_runtime_state import AgentTurnExecutionState
    from custom_agents.protocol1_work import handle_agent_outbox_expired
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType, ProgressState, RequesterType

    repo = _sqlite_repo(tmp_path, "c20.db")
    old_cert, old_session, expired_identity = _lead_store_bundle(fixtures.trust_store())
    expired_now = max(old_cert.expires_at, old_session.ends_at) + timedelta(hours=2)
    clock, js = FakeClock(expired_now), FaultyJetStream()
    outbox = _make_outbox(repo, js, clock, identity=expired_identity)

    # Wrong team must raise IdentityError immediately rather than silently entering pending_sign.
    body = _load_example_body("task.result", "completed.json")
    body["delivery_ref"] = "dr_c20_delivery_ref_0001"
    with pytest.raises(IdentityError, match="does not serve team"):
        outbox.enqueue(kind="task.result", team="wrong_team", body=body, audience=_EDGE_AUDIENCE, agent="lead")

    # Omit delivery_ref from correlation so handle_agent_outbox_expired MUST read it from body_dict().
    entry = outbox.enqueue(
        kind="task.result",
        team=TEAM,
        body=body,
        audience=_EDGE_AUDIENCE,
        agent="lead",
        lifetime_seconds=30,
        correlation={"agent_id": "lead", "reply_edge": "gateway"},
    )
    assert entry.status == STATUS_PENDING_SIGN and entry.primary_frame_text == "" and entry.body_dict() == body

    tm = TaskManager(db_path=str(tmp_path / "c20_tm.db"))
    tm.set_owner_identity("lead", "lead", TEAM, "TeamArchitect")
    tm.add_task(
        Task(task_id=body["task_id"], task_type=MessageMetaType.REQUEST, problem_statement="Task"),
        MessageHeader(from_agent_id="gateway", response_routing_key="gateway_reply"),
        MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        owner_person_id="alice",
    )
    tm.update_main_task_state(body["task_id"], ProgressState.IN_PROGRESS, format_timestamp(expired_now))
    fake_agent = SimpleNamespace(
        id="lead",
        name="lead",
        team_id=TEAM,
        task_manager=tm,
        turn_execution=AgentTurnExecutionState(),
    )

    clock.advance(60.0)
    expired_res = asyncio.run(outbox.publish_entry(entry.message_id))
    assert (
        expired_res.expired is True and expired_res.status == STATUS_EXPIRED and expired_res.entry.body_dict() == body
    )

    notify_outbox = _make_outbox(
        _sqlite_repo(tmp_path, "c20_notify.db"), js, FakeClock(BASE_TIME), identity=_lead_identity()
    )
    asyncio.run(
        handle_agent_outbox_expired(
            expired_res.entry,
            team_id=TEAM,
            outbox_provider=lambda: notify_outbox,
            agent_lookup=lambda _aid: fake_agent,
        )
    )
    assert asyncio.run(notify_outbox.drain_once()) == 1
    history = tm.get_task_history_entries(body["task_id"], limit=None)
    assert any("expired before reaching the gateway" in str(h.summary) for h in history)
    assert any(json.loads(payload.decode("utf-8")).get("kind") == "person.notify" for _, payload, _ in js.stored)


def test_pending_sign_unrecoverable_callback_expires_once_and_retries_report_cleanly(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A1: pending_sign_unrecoverable expires orphaned pending_sign rows once via _expire_entry/on_expired."""

    repo, clock, js = _sqlite_repo(tmp_path, "unrecoverable.db"), FakeClock(BASE_TIME), FaultyJetStream()
    _, _, no_session_identity = _lead_store_bundle(fixtures.trust_store(), with_session=False)
    unrecoverable_reason: list[str | None] = [None]
    expired_calls: list[DurableOutboxEntry] = []
    fail_first_report = [True]

    async def _on_expired(entry: DurableOutboxEntry) -> None:
        expired_calls.append(entry)
        if fail_first_report[0]:
            fail_first_report[0] = False
            raise RuntimeError("transient expiry report failure")

    outbox = _make_outbox(
        repo,
        js,
        clock,
        identity=no_session_identity,
        pending_sign_unrecoverable=lambda _entry, _ident, _agent, _now: unrecoverable_reason[0],
        on_expired=_on_expired,
    )
    entry = outbox.enqueue(
        kind="person.notify",
        team=TEAM,
        body=_load_example_body("person.notify", "agent.json"),
        audience=_EDGE_AUDIENCE,
        agent="retired-agent-1",
        correlation={"agent_id": "retired-agent-1", "reply_edge": "gateway"},
    )
    assert entry.status == STATUS_PENDING_SIGN

    # While callback returns None, entry stays pending_sign and defers with backoff.
    with caplog.at_level(logging.INFO):
        assert asyncio.run(outbox.drain_once()) == 1
    still_pending = repo.get(entry.message_id)
    assert (
        still_pending is not None and still_pending.status == STATUS_PENDING_SIGN and still_pending.attempt_count == 1
    )
    assert expired_calls == [] and "event=protocol1_outbox_pending_sign_deferred" in caplog.text

    # Once callback flags it unrecoverable, it expires immediately via _expire_entry and invokes on_expired.
    caplog.clear()
    clock.advance(2.0)
    unrecoverable_reason[0] = "Pending-sign agent 'retired-agent-1' is not hosted on 'lead-host-1'."
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(outbox.drain_once()) == 1
    after_expire = repo.get(entry.message_id)
    assert after_expire is not None and after_expire.status == STATUS_EXPIRED
    assert after_expire.last_error_code == REASON_PENDING_SIGN_UNRECOVERABLE
    assert expired_calls[0].last_error == unrecoverable_reason[0]
    assert (
        after_expire.failure_reported_at_utc is None
        and after_expire.report_attempt_count == 1
        and len(expired_calls) == 1
    )
    assert "event=protocol1_outbox_expired" in caplog.text
    assert "event=protocol1_outbox_pending_sign_deferred" not in caplog.text and js.stored == []

    # Next drain retries only the unreported expiry callback, then settles cleanly with 0 further work.
    caplog.clear()
    clock.advance(2.0)
    assert asyncio.run(outbox.drain_once()) == 1
    settled = repo.get(entry.message_id)
    assert settled is not None and settled.status == STATUS_EXPIRED and settled.failure_reported_at_utc is not None
    assert len(expired_calls) == 2 and "event=protocol1_outbox_pending_sign_deferred" not in caplog.text
    clock.advance(600.0)
    assert asyncio.run(outbox.drain_once()) == 0


def test_unrecoverable_pending_sign_real_handle_agent_outbox_expired_settles_without_looping(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C02: real handle_agent_outbox_expired terminates cleanly for owner-less unrecoverable pending_sign entries."""

    from custom_agents.protocol1_work import handle_agent_outbox_expired

    repo, clock, js = _sqlite_repo(tmp_path, "c02_unrecoverable.db"), FakeClock(BASE_TIME), FaultyJetStream()
    _, _, sessionless_identity = _lead_store_bundle(fixtures.trust_store(), with_session=False)
    holder: list[Protocol1DurableOutbox] = []

    async def _on_expired(entry: DurableOutboxEntry) -> None:
        await handle_agent_outbox_expired(
            entry, team_id=TEAM, outbox_provider=lambda: holder[0], agent_lookup=lambda _aid: None
        )

    outbox = _make_outbox(
        repo,
        js,
        clock,
        identity=sessionless_identity,
        pending_sign_unrecoverable=lambda _e, _i, _a, _n: "Unrecoverable orphaned pending_sign agent.",
        on_expired=_on_expired,
    )
    holder.append(outbox)

    agent_aud = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker-99"}
    gw = _gateway_identity()
    notify_body = _load_example_body("person.notify", "agent.json")
    result_body = dict(_load_example_body("task.result", "completed.json"), delivery_ref="dr_c02_result_ref_0001")
    task_req_body = _load_example_body("task.request", "delegation.json")
    setup_body = _load_example_body("tool.setup.request", "full.json")
    form_body = _load_example_body("credential.form.request", "collect.json")

    entries = [
        outbox.enqueue(kind="person.notify", team=TEAM, body=notify_body, audience=_EDGE_AUDIENCE, agent="gone-1"),
        outbox.enqueue(
            kind="task.result",
            team=TEAM,
            body=result_body,
            audience=_EDGE_AUDIENCE,
            agent="gone-2",
            correlation={"agent_id": "gone-2", "reply_edge": "gateway"},
        ),
        outbox.enqueue(
            kind="task.request",
            team=TEAM,
            body=task_req_body,
            audience=agent_aud,
            agent="gone-3",
            correlation={"agent_id": "gone-3", "parent_task_id": task_req_body["work"]["parent_task_id"]},
        ),
        outbox.enqueue(
            kind="tool.setup.request",
            team=TEAM,
            body=setup_body,
            audience=_EDGE_AUDIENCE,
            agent="gone-4",
            authority=_signed_root_authority(gw, root_task_id=setup_body["root_task_id"], issued_at=clock.now),
            correlation={
                "agent_id": "gone-4",
                "reply_edge": "gateway",
                "setup_request_id": setup_body["setup_request_id"],
            },
        ),
        outbox.enqueue(
            kind="credential.form.request",
            team=TEAM,
            body=form_body,
            audience=_EDGE_AUDIENCE,
            agent="gone-5",
            authority=_signed_root_authority(gw, root_task_id=form_body["root_task_id"], issued_at=clock.now),
            correlation={"agent_id": "gone-5", "reply_edge": "gateway", "form_id": form_body["form_id"]},
        ),
    ]

    with caplog.at_level(logging.WARNING):
        assert asyncio.run(outbox.drain_once()) == 5
    for entry in entries:
        row = repo.get(entry.message_id)
        assert row is not None and row.status == STATUS_EXPIRED
        assert row.last_error_code == REASON_PENDING_SIGN_UNRECOVERABLE
        assert row.failure_reported_at_utc is not None and row.report_attempt_count == 0
    assert "event=protocol1_outbox_expiry_report_failed" not in caplog.text
    assert "event=agent_protocol1_outbox_expired_owner_absent" in caplog.text
    assert "event=agent_protocol1_outbox_expired_no_live_signer" in caplog.text
    clock.advance(600.0)
    assert asyncio.run(outbox.drain_once()) == 0

    # When a live signer session IS open on the host, an unrecoverable task.result still enqueues person.notify.
    live_outbox_holder: list[Protocol1DurableOutbox] = []

    async def _on_expired_live(entry: DurableOutboxEntry) -> None:
        await handle_agent_outbox_expired(
            entry, team_id=TEAM, outbox_provider=lambda: live_outbox_holder[0], agent_lookup=lambda _aid: None
        )

    live_outbox = _make_outbox(
        _sqlite_repo(tmp_path, "c02_live_signer.db"),
        js,
        FakeClock(BASE_TIME),
        identity=_lead_identity(),
        pending_sign_unrecoverable=lambda _e, _i, agent, _n: (
            "Orphaned worker agent." if agent == "gone-worker" else None
        ),
        on_expired=_on_expired_live,
    )
    live_outbox_holder.append(live_outbox)
    e_worker_result = live_outbox.enqueue(
        kind="task.result",
        team=TEAM,
        body=result_body,
        audience=_EDGE_AUDIENCE,
        agent="gone-worker",
        correlation={"agent_id": "gone-worker", "reply_edge": "gateway"},
    )
    assert asyncio.run(live_outbox.drain_once()) == 1
    assert asyncio.run(live_outbox.drain_once()) == 1
    worker_row = live_outbox.repository.get(e_worker_result.message_id)
    assert worker_row is not None and worker_row.status == STATUS_EXPIRED and worker_row.failure_reported_at_utc is not None
    assert any(json.loads(payload.decode("utf-8")).get("kind") == "person.notify" for _, payload, _ in js.stored)


def test_pending_sign_eagerly_rejects_oversized_headers_and_backs_off_finalization_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Pending-sign entries validate header limits at enqueue time and back off finalization errors instead of hot-looping."""

    repo = _sqlite_repo(tmp_path, "pending_sign_backoff.db")
    _, _, sessionless_identity = _lead_store_bundle(fixtures.trust_store(), with_session=False)
    clock, js = FakeClock(BASE_TIME), FaultyJetStream()

    # 1. Oversized tracestate is rejected eagerly even when the entry would enter pending_sign.
    outbox_pending = _make_outbox(repo, js, clock, identity=sessionless_identity)
    body = _load_example_body("person.notify", "agent.json")
    with pytest.raises(DurableHeadersTooLarge):
        outbox_pending.enqueue(
            kind="person.notify",
            team=TEAM,
            body=body,
            audience=_EDGE_AUDIENCE,
            agent="lead",
            tracestate="k=" + ("x" * (MAX_TRACESTATE_CHARS + 1)),
        )
    assert repo.count_pending(_LEAD_SCOPE) == 0

    # 2. A transient error during pending_sign finalization backs off with keep_pending_sign=True
    #    so drain_once() does not hot-loop, then recovers once the error clears.
    entry = outbox_pending.enqueue(
        kind="person.notify",
        team=TEAM,
        body=body,
        audience=_EDGE_AUDIENCE,
        agent="lead",
    )
    assert entry.status == STATUS_PENDING_SIGN

    renewed_identity = _lead_identity()
    fail_provider = [True]

    def _flaky_identity() -> HostIdentity:
        if fail_provider[0]:
            raise RuntimeError("transient identity store unavailable")
        return renewed_identity

    flaky_outbox = Protocol1DurableOutbox(
        repo,
        js,
        owner_scope=_LEAD_SCOPE,
        identity_provider=_flaky_identity,
        clock=clock,
        partitions=8,
    )
    with caplog.at_level(logging.ERROR):
        first_res = asyncio.run(flaky_outbox.publish_entry(entry.message_id))
    assert first_res.status == STATUS_PENDING_SIGN
    assert first_res.published is False and first_res.expired is False
    assert first_res.reason == REASON_UNEXPECTED_ERROR
    assert "event=protocol1_outbox_pending_sign_failed" in caplog.text

    backed_off = repo.get(entry.message_id)
    assert backed_off is not None
    assert backed_off.status == STATUS_PENDING_SIGN
    assert backed_off.attempt_count == 1
    assert backed_off.last_error_code == REASON_UNEXPECTED_ERROR
    assert backed_off.next_attempt_at_utc > clock.now

    # Immediate drain_once() skips the backed-off row (no hot loop).
    assert asyncio.run(flaky_outbox.drain_once()) == 0

    # After backoff elapses and the provider recovers, drain_once() finalizes and publishes cleanly.
    fail_provider[0] = False
    clock.advance(2.0)
    assert asyncio.run(flaky_outbox.drain_once()) == 1
    published = repo.get(entry.message_id)
    assert published is not None and published.status == STATUS_PUBLISHED
    assert len(js.stored) == 1
