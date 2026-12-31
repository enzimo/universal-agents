"""Unit and integration tests for team_services.dead_letters (Checkpoint 3).

Covers:
- A5 / C02: notice watch verifies dlq.notice, checks raw copy size/sha256, commits Inbox notice
  and per-(team, issuer_runtime, copy_id) receipts atomically, suppresses duplicate alerts on
  crash-before-ack, changed batches, and duplicate notices, and reports fresh copies on recreated streams.
- A5: missing raw copy, mismatched raw copy, oversized raw.stored=false, and upgrade_old_format
  summaries (naming task, request preview, and what to do).
- C03 / C10: permanently invalid notices summarized with receipts; reporting outages hold batch
  with +WPI past ack_wait periods and recover; UA1_DLQ recovery scan recovers stranded notices
  past max_deliveries using persisted scan cursors (resetting on recreated streams) and prunes old receipts.
- A4 / C08: team_services sweeps UA1_PART_<team>~*, UA1_POOL_WORK_<team>, UA1_EDGE_WORK_<team>,
  never UA1_TEAM_WORK_<team>.
- C01 / C04: shared raw-copy scan deletes both departed-person copies and orphaned raw copies
  older than grace without a matching notice; watch deletes newly fetched departed copies immediately
  and never surfaces departed upgrade_old_format prompt text.
- A6 / C04 / C06 / C11: unified team.delete_person_data authorization, blob + DLQ deletion,
  bounded time budget returning retry_later with cumulative progress counts and single background
  continuation joined by repeat calls without re-running blob deletion.
- C05: Protocol1AdminNoticeSender produces signed protocol 1 person.notify frames
  (recipient: administrators) delivered through GatewayProtocol1WorkBridge to GatewayManagerClient.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest

from ua_kernel.person_roles import PERSON_ROLE_ADMIN, PERSON_ROLE_MEMBER, PERSON_ROLE_OWNER
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.delivery_projection import ResolvedProtocol1Delivery
from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.protocol1_work import decode_person_notify_envelope
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1, PersonStanding, TeamPersonV1
from custom_messages.contracts.delivery_v1 import UserNotification
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.wire.encoding import b64url
from custom_messages.wire.frame import HEADER_KIND, Receiver, VerifiedAuthority, VerifiedFrame, verify_frame
from custom_messages.wire.kinds import KINDS, MAX_FRAME_BYTES, PROTOCOL
from custom_transport.protocol1.dead_letters import (
    JS_ERR_NO_MESSAGE_FOUND,
    JS_ERR_STREAM_NOT_FOUND,
    MAX_DELIVERIES_ADVISORY_PREFIX,
    MAX_DELIVERIES_ADVISORY_TYPE,
    DeadLetterSetter,
    dlq_advisory_stream_name,
    dlq_advisory_team_consumer_name,
    dlq_notice_consumer_name,
    dlq_notice_subject,
    dlq_raw_subject,
    dlq_stream_name,
)
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from team_services.blobs import PersonDeleteResult
from team_services.dead_letters import (
    DEAD_LETTER_NOTICE_REASON,
    DeadLetterService,
    Protocol1AdminNoticeSender,
    TeamPersonDataOperations,
    TeamPersonDepartureService,
    _DepartureRun,
    _VerifiedNoticeItem,
    format_dlq_admin_notice,
)
from tests import message_contract_support as fixtures
from tests.test_protocol1_dead_letters import FakeDelivery, FakeJetStream, FakeNatsConnection
from tests.test_protocol1_trust_kernel import example_identity
from tests.shared_test_doubles import nats_subject_matches as _subject_matches

TEAM = "team_example"
INSTALLATION = "install_example"
ADMIN_ID = "person-admin"
ADMIN_REF = "p-admin00000000000000001"
ALICE_ID = "person-alice"
ALICE_REF = "p-alice00000000000000001"
BOB_ID = "person-bob"
BOB_REF = "p-bob0000000000000000001"
NOW = fixtures.NOW


def _storage(tmp_path: Path, name: str = "dlq.db") -> StorageSettings:
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def _person(
    person_id: str,
    person_ref: str,
    standing: PersonStanding = PersonStanding.ACTIVE,
    roles: tuple[str, ...] = (PERSON_ROLE_MEMBER,),
    display_name: str | None = None,
) -> TeamPersonV1:
    effective_roles = roles if standing is PersonStanding.ACTIVE else ()
    return TeamPersonV1(
        team_id=TEAM,
        person_id=person_id,
        person_ref=person_ref,
        standing=standing,
        roles=effective_roles,
        display_name=display_name,
        changed_at_utc=NOW,
    )


class DlqFakeNatsConnection(FakeNatsConnection):
    """Extends ``FakeNatsConnection`` with ``last_by_subj``, ``CONSUMER.INFO``, and headers support."""

    def __init__(self, js: FakeJetStream | None = None) -> None:
        super().__init__(js)
        self.consumer_info_map: dict[tuple[str, str], dict[str, Any]] = {}

    async def request(self, subject: str, payload: bytes = b"", *, timeout: float = 5.0) -> SimpleNamespace:
        parsed = json.loads(payload.decode("utf-8")) if payload else None
        if subject.startswith("$JS.API.CONSUMER.INFO."):
            self.requests.append((subject, parsed))
            rest = subject.removeprefix("$JS.API.CONSUMER.INFO.")
            stream, _, consumer = rest.partition(".")
            entry = self.consumer_info_map.get((stream, consumer))
            if entry is None:
                return self._json_reply({"error": {"code": 404, "err_code": 10014, "description": "consumer not found"}})
            return self._json_reply(entry)
        return await super().request(subject, payload, timeout=timeout)

    def _handle_msg_get(self, stream: str, req: dict[str, Any]) -> dict[str, Any]:
        if stream not in self.streams:
            return {"error": {"code": 404, "err_code": JS_ERR_STREAM_NOT_FOUND, "description": "stream not found"}}
        msgs = self.messages.get(stream, {})
        last_by_subj = req.get("last_by_subj")
        if last_by_subj is not None:
            for seq in sorted(msgs, reverse=True):
                entry = msgs[seq]
                if entry["subject"] == last_by_subj:
                    return self._msg_payload(seq, entry)
            return {"error": {"code": 404, "err_code": JS_ERR_NO_MESSAGE_FOUND, "description": "no message found"}}
        start_seq = int(req.get("seq", 1))
        subj_filter = req.get("next_by_subj")
        for seq in sorted(msgs):
            if seq < start_seq:
                continue
            entry = msgs[seq]
            if subj_filter and not _subject_matches(subj_filter, entry["subject"]):
                continue
            return self._msg_payload(seq, entry)
        return {"error": {"code": 404, "err_code": JS_ERR_NO_MESSAGE_FOUND, "description": "no message found"}}

    @staticmethod
    def _msg_payload(seq: int, entry: dict[str, Any]) -> dict[str, Any]:
        msg: dict[str, Any] = {
            "subject": entry["subject"],
            "seq": seq,
            "data": base64.b64encode(entry["data"]).decode("ascii"),
            "time": entry["time"],
        }
        headers = entry.get("headers") or {}
        if headers:
            raw_hdr = "NATS/1.0\r\n" + "".join(f"{k}: {v}\r\n" for k, v in headers.items()) + "\r\n"
            msg["hdrs"] = base64.b64encode(raw_hdr.encode("utf-8")).decode("ascii")
        return {"message": msg}




class RecordingChatSender:
    """In-memory ``ChatNoticeSender`` recording alerts and optionally failing a given number of calls."""

    def __init__(self) -> None:
        self.sent: list[dict[str, str]] = []
        self.fail_count = 0

    async def send_notice(self, *, title: str, text: str, notice_id: str, reason: str) -> bool:
        if self.fail_count > 0:
            self.fail_count -= 1
            return False
        self.sent.append({"title": title, "text": text, "notice_id": notice_id, "reason": reason})
        return True


def _make_hosts(nc: DlqFakeNatsConnection) -> tuple[LiveHost, LiveHost]:
    """Return ``(team_services_live, worker_sender_live)`` sharing ``nc`` and the fixture trust store."""

    trust = fixtures.trust_store()
    ts_live = LiveHost(
        nc,
        example_identity("team-services-1", "test-services-key-1", 2),
        PersistentTrustStore(trust, Path("/nonexistent")),
        clock=lambda: NOW,
    )
    worker_live = LiveHost(
        nc,
        example_identity("worker-host-1", "test-worker-key-1", 3),
        PersistentTrustStore(trust, Path("/nonexistent")),
        clock=lambda: NOW,
    )
    return ts_live, worker_live


def _store_in_stream(
    nc: DlqFakeNatsConnection,
    stream: str,
    subject: str,
    data: bytes,
    *,
    headers: Optional[dict[str, str]] = None,
    stored_time: str = "2026-10-22T04:30:00.000000000Z",
) -> int:
    nc.streams.setdefault(stream, {"created": "2026-10-22T04:00:00Z"})
    msgs = nc.messages.setdefault(stream, {})
    seq = max(msgs, default=0) + 1
    msgs[seq] = {"subject": subject, "data": data, "time": stored_time, "headers": dict(headers or {})}
    return seq


async def _emit_set_aside_into_dlq(
    nc: DlqFakeNatsConnection,
    worker_live: LiveHost,
    *,
    raw_bytes: bytes,
    reason: str = "bad_signature",
    original_subject: str = "ua.v1.team_example.lead-host-1.work.agent.researcher-2.8",
    original_stream: str = "UA1_PART_team_example~8",
    original_seq: int = 1,
    stored_at_ns: int = 1_792_643_400_100_000_000,
    store_raw: bool = True,
    corrupt_raw: bool = False,
) -> tuple[Any, FakeDelivery]:
    """Use ``DeadLetterSetter`` to produce a real signed ``dlq.notice`` and store copy + notice in ``UA1_DLQ``."""

    setter = DeadLetterSetter(worker_live, release="0.10.0")
    before_len = len(nc.jetstream().published)
    res = await setter.set_aside(
        raw_bytes=raw_bytes,
        reason=reason,
        original_subject=original_subject,
        original_stream=original_stream,
        original_stream_sequence=original_seq,
        deliveries=1,
        stored_at=stored_at_ns,
        team=TEAM,
    )
    dlq_stream = dlq_stream_name(TEAM)
    new_publishes = nc.jetstream().published[before_len:]
    notice_bytes = b""
    notice_headers: dict[str, str] = {}
    for subj, payload, hdrs in new_publishes:
        if subj == res.raw_subject and store_raw:
            stored_payload = (payload + b"tampered") if corrupt_raw else payload
            _store_in_stream(nc, dlq_stream, subj, stored_payload, headers=hdrs)
        elif subj == res.notice_subject:
            notice_bytes, notice_headers = payload, hdrs
            notice_seq = _store_in_stream(nc, dlq_stream, subj, payload, headers=hdrs)
    delivery = FakeDelivery(
        data=notice_bytes,
        subject=res.notice_subject,
        stream=dlq_stream,
        stream_seq=notice_seq,
        timestamp_ns=int(NOW.timestamp() * 1_000_000_000),
    )
    delivery.headers = dict(notice_headers)
    return res, delivery


def _verified_command(
    kind: str,
    body: dict[str, Any],
    *,
    roles: tuple[str, ...],
    actor_person_ref: Optional[str] = None,
) -> VerifiedFrame:
    cert = SimpleNamespace(installation=INSTALLATION, roles=roles, teams=(TEAM,), runtime="caller-1")
    authority = (
        VerifiedAuthority(
            token=SimpleNamespace(
                person=actor_person_ref,
                bound_to=SimpleNamespace(type="command", id=body["request_id"]),
            ),  # type: ignore[arg-type]
            certificate=cert,  # type: ignore[arg-type]
        )
        if actor_person_ref is not None
        else None
    )
    from custom_messages.wire.frame import body_model

    frame = SimpleNamespace(kind=kind, issuer=SimpleNamespace(runtime="caller-1"))
    return VerifiedFrame(
        frame=frame,  # type: ignore[arg-type]
        body=body_model(kind)[0].validate_python(body),
        certificate=cert,  # type: ignore[arg-type]
        session=None,
        authority=authority,
        replay_key=SimpleNamespace(),  # type: ignore[arg-type]
        frame_digest="d",
        raw={"kind": kind, "body": body},
    )


def _make_dlq_env(
    tmp_path: Path,
    *,
    db_name: str = "dlq.db",
    persons: tuple[TeamPersonV1, ...] = (),
    partition_count: Optional[int] = None,
    with_chat: bool = True,
    clock: Any = None,
    **svc_kwargs: Any,
) -> SimpleNamespace:
    nc = DlqFakeNatsConnection()
    ts_live, worker_live = _make_hosts(nc)
    if partition_count is not None:
        ts_live.trust.store.partition_count = partition_count
    access = AccessRepository(_storage(tmp_path, db_name))
    for person in persons:
        access.record_person(person)
    people = PeopleDirectory(access, TEAM)
    chat = RecordingChatSender() if with_chat else None
    service = DeadLetterService(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        access_repository=access,
        people=people,
        chat_sender=chat,
        clock=clock or (lambda: NOW),
        **svc_kwargs,
    )
    return SimpleNamespace(
        nc=nc, ts_live=ts_live, worker_live=worker_live, access=access, people=people, chat=chat, service=service
    )


def _person_payload(person_ref: str) -> bytes:
    return json.dumps({"protocol": PROTOCOL, "authority": {"person": person_ref}, "body": {}}).encode()


def _store_raw(
    nc: DlqFakeNatsConnection,
    copy_hex: str,
    payload: bytes,
    *,
    runtime: str = "w1",
    stored_time: str = "2026-10-22T04:30:00.000000000Z",
    with_notice: bool = False,
) -> int:
    dlq_stream = dlq_stream_name(TEAM)
    seq = _store_in_stream(nc, dlq_stream, dlq_raw_subject(TEAM, runtime, copy_hex), payload, stored_time=stored_time)
    if with_notice:
        _store_in_stream(nc, dlq_stream, dlq_notice_subject(TEAM, runtime, copy_hex), b"{}", stored_time=stored_time)
    return seq


def _admin_notices(access: AccessRepository) -> list[Any]:
    return access.notices_for(TEAM, person_id=ADMIN_ID, roles=(PERSON_ROLE_ADMIN,))


def _set_notice_consumer_info(nc: DlqFakeNatsConnection, stream_seq: int) -> None:
    dlq_stream = dlq_stream_name(TEAM)
    consumer_name = dlq_notice_consumer_name(TEAM)
    nc.consumer_info_map[(dlq_stream, consumer_name)] = {
        "name": consumer_name,
        "config": {"filter_subject": f"ua.v1.{TEAM}.*.dlq.notice.*", "max_deliver": 20},
        "delivered": {"stream_seq": stream_seq},
        "ack_floor": {"stream_seq": 0},
        "num_ack_pending": 0,
    }


def _delete_cmd(
    request_id: str,
    person: str = ALICE_REF,
    *,
    roles: tuple[str, ...] = ("gateway",),
    actor: Optional[str] = ADMIN_REF,
    delivery_refs: Optional[list[str]] = None,
) -> VerifiedFrame:
    body: dict[str, Any] = {"request_id": request_id, "person": person}
    if delivery_refs is not None:
        body["delivery_refs"] = delivery_refs
    return _verified_command("team.delete_person_data", body, roles=roles, actor_person_ref=actor)


def _owner_admin(display_name: Optional[str] = None) -> TeamPersonV1:
    return _person(ADMIN_ID, ADMIN_REF, PersonStanding.ACTIVE, (PERSON_ROLE_OWNER,), display_name=display_name)


def _notify_frame_bytes(
    message_id: str, notice_id: str, recipient: dict[str, Any], text: str, reason: dict[str, Any]
) -> bytes:
    return json.dumps(
        {
            "protocol": PROTOCOL,
            "kind": "person.notify",
            "message_id": message_id,
            "body": {
                "notice_id": notice_id,
                "recipient": recipient,
                "text": text,
                "urgency": "normal",
                "reason": reason,
            },
        }
    ).encode("utf-8")


# -- Notice watch: A5, C02, C03, C04 -------------------------------------------------------------


@pytest.mark.asyncio
async def test_notice_watch_verifies_copies_handles_anomalies_and_deduplicates_across_crashes(
    tmp_path: Path,
) -> None:
    """A5 & C02: atomic Inbox + receipts, missing/mismatch/oversized/upgrade_old_format, crash-before-ack & changed batch."""

    env = _make_dlq_env(
        tmp_path,
        persons=(_owner_admin(), _person(ALICE_ID, ALICE_REF, PersonStanding.ACTIVE)),
        report_quiet_seconds=0.0,
    )
    nc, worker_live, access, chat, service = env.nc, env.worker_live, env.access, env.chat, env.service

    # 1. Valid raw copy + missing raw copy + mismatched raw copy + oversized raw.stored=false + upgrade_old_format.
    _, d_ok = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=json.dumps({"protocol": PROTOCOL, "kind": "task.request"}).encode(), original_seq=1)
    _, d_missing = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=b"gone", original_seq=2, store_raw=False)
    _, d_mismatch = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=b"original", original_seq=3, corrupt_raw=True)
    _, d_oversized = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=b"z" * (MAX_FRAME_BYTES + 5), reason="too_large", original_seq=4)
    old_env = json.dumps({
        "msg_meta": {"msg_correlation_id": "req-old-9", "gateway_context": {"canonical_user_id": ALICE_ID}},
        "msg_content": {"message_class": "Task", "task_id": "task-old-9", "task_description": "Check quarterly budget"},
    }).encode("utf-8")
    _, d_old = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=old_env, reason="upgrade_old_format", original_seq=5)

    assert await service.process_delivered_notices([d_ok, d_missing, d_mismatch, d_oversized, d_old]) == 5
    assert all(d.ack_calls == 1 for d in (d_ok, d_missing, d_mismatch, d_oversized, d_old))

    notices = _admin_notices(access)
    assert len(notices) == 1
    notice = notices[0][0]
    assert notice.kind is AccessNoticeKind.MESSAGES_SET_ASIDE
    for token in (
        "raw copy is missing",
        "did not match the notice's size or SHA-256",
        "exceeded the frame limit",
        f"for {ALICE_ID}",
        "task-old-9",
        "req-old-9",
        "ask the named person to send any needed request again",
    ):
        assert token in notice.summary
    # C21: Names person, task_id, and request_id without copying personal prompt text into Inbox or chat.
    assert "Check quarterly budget" not in notice.summary
    assert len(chat.sent) == 1 and chat.sent[0]["reason"] == DEAD_LETTER_NOTICE_REASON
    assert "Check quarterly budget" not in chat.sent[0]["text"]

    # 2. Crash-before-ack with CHANGED batch [d_ok, d_missing, d_new]: only d_new is reported!
    _, d_new = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=b"brand-new", original_seq=6)
    d_ok_redeliv = FakeDelivery(data=d_ok.data, subject=d_ok.subject, stream=d_ok.metadata.stream, stream_seq=d_ok.metadata.sequence.stream)
    d_ok_redeliv.headers = dict(d_ok.headers)
    assert await service.process_delivered_notices([d_ok_redeliv, d_new]) == 1
    assert d_ok_redeliv.ack_calls == 1 and d_new.ack_calls == 1
    assert len(_admin_notices(access)) == 2 and len(chat.sent) == 2

    # 3. Duplicate twice-published notice is dropped and acked without alerting.
    d_dup = FakeDelivery(data=d_new.data, subject=d_new.subject, stream=d_new.metadata.stream, stream_seq=99)
    d_dup.headers = dict(d_new.headers)
    assert await service.process_delivered_notices([d_dup]) == 0 and d_dup.ack_calls == 1 and len(chat.sent) == 2

    # 4. Recreated stream reusing seq=1 with a later stored_at_ns gets a fresh copy_id and IS reported (C09).
    _, d_recreated = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=b"fresh-stream", original_seq=1, stored_at_ns=1_792_700_000_000_000_000
    )
    assert await service.process_delivered_notices([d_recreated]) == 1 and len(chat.sent) == 3


@pytest.mark.asyncio
async def test_c04_watch_deletes_departed_copy_immediately_and_hides_prompt_text(tmp_path: Path) -> None:
    """C04: A newly fetched raw copy naming a departed person is deleted immediately and its prompt is never shown."""

    env = _make_dlq_env(tmp_path, persons=(_owner_admin(), _person(ALICE_ID, ALICE_REF, PersonStanding.REMOVED)))
    secret_prompt = "Alice confidential HR review text"
    old_env = json.dumps({
        "msg_meta": {"gateway_context": {"canonical_user_id": ALICE_ID}},
        "msg_content": {"message_class": "Task", "task_id": "task-alice-1", "task_description": secret_prompt},
    }).encode("utf-8")
    res, delivery = await _emit_set_aside_into_dlq(
        env.nc, env.worker_live, raw_bytes=old_env, reason="upgrade_old_format", original_seq=10
    )

    assert await env.service.process_delivered_notices([delivery]) == 1
    assert not any(entry["subject"] == res.raw_subject for entry in env.nc.messages[dlq_stream_name(TEAM)].values())
    notice = _admin_notices(env.access)[0][0]
    assert secret_prompt not in notice.summary and "departed person" in notice.summary


@pytest.mark.asyncio
async def test_c03_invalid_notice_summarized_and_outage_holds_with_wpi_then_recovers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C03: Permanently invalid notice is summarized with a receipt; reporting outage holds with +WPI until recovery."""

    env = _make_dlq_env(
        tmp_path,
        persons=(_owner_admin(),),
        ack_wait_seconds=0.06,
        initial_retry_seconds=0.04,
        max_retry_seconds=0.06,
    )
    # Also fail DB writes on the first 3 attempts so BOTH channels fail and +WPI hold runs.
    env.chat.fail_count = 3
    real_record = env.access.record_dlq_notice_report
    db_failures = {"remaining": 3}

    def flaky_record(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        if db_failures["remaining"] > 0:
            db_failures["remaining"] -= 1
            raise RuntimeError("db temporarily down")
        return real_record(*args, **kwargs)

    monkeypatch.setattr(env.access, "record_dlq_notice_report", flaky_record)

    bad_copy_id = "f" * 64
    bad_delivery = FakeDelivery(
        data=b"not-valid-json-frame",
        subject=dlq_notice_subject(TEAM, "rogue-host-1", bad_copy_id),
        stream=dlq_stream_name(TEAM),
        stream_seq=7,
        timestamp_ns=int(NOW.timestamp() * 1_000_000_000),
    )
    assert await env.service.process_delivered_notices([bad_delivery]) == 1
    assert bad_delivery.in_progress_calls >= 3 and bad_delivery.ack_calls == 1

    notice = _admin_notices(env.access)[0][0]
    assert "rogue-host-1" in notice.summary and bad_copy_id in notice.summary and "malformed" in notice.summary
    assert ("rogue-host-1", bad_copy_id) in env.access.dlq_reported_copy_keys(TEAM, [("rogue-host-1", bad_copy_id)])


@pytest.mark.asyncio
async def test_c03_c10_recovery_scan_recovers_stranded_notices_resets_on_recreated_stream_and_prunes_receipts(
    tmp_path: Path,
) -> None:
    """C03 & C10: UA1_DLQ recovery scan recovers crash-loop stranded notices, respects cursor, resets on recreated stream."""

    current_time = [NOW]
    env = _make_dlq_env(
        tmp_path,
        persons=(_owner_admin(),),
        clock=lambda: current_time[0],
        receipt_retention_seconds=2_592_060,
    )
    nc, worker_live, access, chat, service = env.nc, env.worker_live, env.access, env.chat, env.service

    dlq_stream = dlq_stream_name(TEAM)
    res, _ = await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=b"stranded-notice", original_seq=1)
    notice_seq = max(nc.messages[dlq_stream])
    _set_notice_consumer_info(nc, notice_seq)

    # First recovery pass finds the stranded notice and advances cursor; second pass is a no-op at cutoff.
    assert await service.recover_exhausted_notices() == 1
    assert access.get_dlq_scan_cursor(TEAM, dlq_stream)[0] == notice_seq
    assert await service.recover_exhausted_notices() == 0 and len(chat.sent) == 1

    # Simulate UA1_DLQ_<team> recreated: new created timestamp, sequences restart at 1, fresh timestamped copy_id.
    nc.streams[dlq_stream] = {"created": "2026-10-25T00:00:00Z"}
    nc.messages[dlq_stream] = {}
    res2, _ = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=b"after-recreate", original_seq=1, stored_at_ns=1_792_900_000_000_000_000
    )
    assert res2.copy_id != res.copy_id
    _set_notice_consumer_info(nc, max(nc.messages[dlq_stream]))
    # The recreated stream resets the cursor; the next pass reports the new stranded notice.
    assert await service.recover_exhausted_notices() == 1 and len(chat.sent) == 2

    # Pruning via maintain() keeps receipts within max_age_seconds (29d) and prunes older ones (31d).
    current_time[0] = NOW + timedelta(days=29)
    assert (await service.maintain()).receipts_pruned == 0
    current_time[0] = NOW + timedelta(days=31)
    assert (await service.maintain()).receipts_pruned == 2


# -- CRIT-1 team sweep & shared raw-copy maintenance scan (A4, C01, C04, C08) --------------------


@pytest.mark.asyncio
async def test_team_sweep_covers_partitions_pool_edge_and_spares_team_work(tmp_path: Path) -> None:
    """A4 & C08: team_services sweeps UA1_PART~*, UA1_POOL_WORK, UA1_EDGE_WORK, never UA1_TEAM_WORK."""

    env = _make_dlq_env(tmp_path, partition_count=2, with_chat=False)
    streams = env.service.sweep_stream_names(env.ts_live)
    assert streams == (
        f"UA1_PART_{TEAM}~0",
        f"UA1_PART_{TEAM}~1",
        f"UA1_POOL_WORK_{TEAM}",
        f"UA1_EDGE_WORK_{TEAM}",
    )
    assert f"UA1_TEAM_WORK_{TEAM}" not in streams

    pool_stream = f"UA1_POOL_WORK_{TEAM}"
    env.nc.streams[pool_stream] = {"created": "2026-10-22T04:00:00Z"}
    env.nc.messages[pool_stream] = {
        1: {"subject": f"ua.v1.{TEAM}.lead-host-1.work.pool.worker", "data": b"stuck", "time": "2026-10-22T04:30:00Z"},
    }
    env.nc.consumers[pool_stream] = [
        {
            "name": f"pool~{TEAM}~worker",
            "config": {"filter_subject": f"ua.v1.{TEAM}.*.work.pool.worker", "max_deliver": 20},
            "delivered": {"stream_seq": 1},
            "ack_floor": {"stream_seq": 0},
            "num_ack_pending": 0,
        }
    ]
    summary = await env.service.sweep_work_streams()
    assert summary.messages_swept == 1 and summary.streams_failed == 0 and env.nc.messages[pool_stream] == {}


@pytest.mark.asyncio
async def test_c01_c04_shared_raw_copy_scan_deletes_orphans_and_departed_copies(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C01 & C04: scan_raw_copies deletes departed copies and old orphans while keeping young/paired copies."""

    env = _make_dlq_env(
        tmp_path,
        persons=(
            _person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),
            _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE),
        ),
        with_chat=False,
        orphan_grace_seconds=600,
    )
    dlq_stream = dlq_stream_name(TEAM)
    old_ts = (NOW - timedelta(seconds=1200)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    young_ts = (NOW - timedelta(seconds=60)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")

    # 1. Departed Alice's copy (even young) -> deleted; 2. Old orphan -> deleted; 3. Young orphan & 4. Old paired ->
    # kept.
    seq_alice = _store_raw(env.nc, "1" * 64, _person_payload(ALICE_REF), stored_time=young_ts)
    seq_orphan = _store_raw(env.nc, "2" * 64, _person_payload(BOB_REF), stored_time=old_ts)
    seq_young = _store_raw(env.nc, "3" * 64, _person_payload(BOB_REF), stored_time=young_ts)
    seq_paired = _store_raw(env.nc, "4" * 64, _person_payload(BOB_REF), stored_time=old_ts, with_notice=True)

    with caplog.at_level(logging.WARNING):
        report = await env.service.scan_raw_copies()

    assert report.copies_scanned == 4 and report.departed_deleted == 1 and report.orphans_deleted == 1
    assert seq_alice not in env.nc.messages[dlq_stream] and seq_orphan not in env.nc.messages[dlq_stream]
    assert seq_young in env.nc.messages[dlq_stream] and seq_paired in env.nc.messages[dlq_stream]
    assert any("event=protocol1_dlq_orphan_raw_deleted" in r.getMessage() for r in caplog.records)


# -- Unified team.delete_person_data & bounded continuation (A6, C04, C06, C11) ------------------


@pytest.mark.asyncio
async def test_c04_c06_c11_unified_delete_person_data_auth_counts_and_single_continuation(
    tmp_path: Path,
) -> None:
    """A6, C04, C06, C11: authorization, blob+DLQ deletion, retry_later budget, single continuation joined on retry."""

    env = _make_dlq_env(
        tmp_path,
        persons=(
            _owner_admin(),
            _person(ALICE_ID, ALICE_REF, PersonStanding.ACTIVE),
            _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE),
        ),
        with_chat=False,
    )
    nc, ts_live, access, people, dlq_service = env.nc, env.ts_live, env.access, env.people, env.service
    blob_calls: list[str] = []

    class _FakeBlobs:
        async def delete_person(self, person_ref: str) -> PersonDeleteResult:
            blob_calls.append(person_ref)
            return PersonDeleteResult(outcome="ok", owners_removed=2, blobs_deleted=1, blobs_kept=1)

    departure = TeamPersonDepartureService(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        people=people,
        blobs=_FakeBlobs(),
        delete_budget_seconds=10.0,  # type: ignore[arg-type]
    )
    ops = TeamPersonDataOperations(dead_letters=dlq_service, departure=departure, people=people)

    # 1. Refused while Alice is still active.
    assert (await ops.handle_delete_person_data(_delete_cmd("r1")))["outcome"] == "not_allowed"

    # Disable Alice; refused for non-admin member via gateway, worker_host, and lead_host.
    access.record_person(_person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED))
    for cmd in (
        _delete_cmd("r2", actor=BOB_REF),
        _delete_cmd("r3", roles=("worker_host",), actor=None),
        _delete_cmd("r3b", roles=("lead_host",), actor=None),
    ):
        assert (await ops.handle_delete_person_data(cmd))["outcome"] == "not_allowed"

    # 3. Populate UA1_DLQ_<team> with Alice's protocol 1 copy, Alice's legacy copy, and Bob's copy.
    dlq_stream = dlq_stream_name(TEAM)
    _store_raw(nc, "a" * 64, _person_payload(ALICE_REF))
    _store_raw(nc, "b" * 64, json.dumps({"msg_meta": {"gateway_context": {"canonical_user_id": ALICE_ID}}}).encode())
    seq_bob = _store_raw(nc, "c" * 64, _person_payload(BOB_REF))

    assert await ops.handle_delete_person_data(_delete_cmd("r4")) == {
        "outcome": "ok",
        "owners_removed": 2,
        "blobs_deleted": 1,
        "blobs_kept": 1,
        "dlq_copies_deleted": 2,
        "dlq_copies_kept": 1,
    }
    assert list(nc.messages[dlq_stream]) == [seq_bob]

    # 4. Bounded time budget (0.0s) triggers retry_later + single continuation; repeat call joins without re-running blobs!
    blob_calls.clear()
    nc.messages[dlq_stream] = {}
    for idx in range(4):
        _store_raw(nc, f"{idx:064x}", _person_payload(ALICE_REF if idx % 2 == 0 else BOB_REF))

    # Pause continuation on seq >= 2; repeat call while running joins it without re-running blob deletion or starting
    # a 2nd scan.
    gate = asyncio.Event()
    orig_request = nc.request

    async def gated_request(subject: str, payload: bytes = b"", *, timeout: float = 5.0) -> Any:
        if subject == f"$JS.API.STREAM.MSG.GET.{dlq_stream}":
            req = json.loads(payload.decode("utf-8")) if payload else {}
            if int(req.get("seq", 1)) >= 2:
                await gate.wait()
        return await orig_request(subject, payload, timeout=timeout)

    nc.request = gated_request  # type: ignore[method-assign]
    bounded = TeamPersonDepartureService(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        people=people,
        blobs=_FakeBlobs(),
        delete_budget_seconds=0.0,  # type: ignore[arg-type]
    )
    bounded_ops = TeamPersonDataOperations(dead_letters=dlq_service, departure=bounded, people=people)

    first = await bounded_ops.handle_delete_person_data(_delete_cmd("r5"))
    assert first["outcome"] == "retry_later" and first["owners_removed"] == 2
    assert first["dlq_copies_deleted"] == 1 and first["dlq_copies_kept"] == 0
    assert bounded.active_continuation_count() == 1 and len(blob_calls) == 1

    repeat = await bounded_ops.handle_delete_person_data(_delete_cmd("r6"))
    assert repeat["outcome"] == "retry_later" and len(blob_calls) == 1 and bounded.active_continuation_count() == 1

    # Release continuation gate: deletes remaining Alice copies, clears entry so next departure starts fresh (C19).
    gate.set()
    for _ in range(100):
        if bounded.active_continuation_count() == 0:
            break
        await asyncio.sleep(0.01)
    assert bounded.active_continuation_count() == 0 and len(nc.messages[dlq_stream]) == 2

    fresh_after_finish = await bounded_ops.handle_delete_person_data(_delete_cmd("r7"))
    assert len(blob_calls) == 2 and fresh_after_finish["outcome"] in {"ok", "retry_later"}
    for _ in range(100):
        if bounded.active_continuation_count() == 0:
            break
        await asyncio.sleep(0.01)


# -- C05: Protocol1AdminNoticeSender integration with real GatewayManagerClient ------------------


@pytest.mark.asyncio
async def test_c05_protocol1_admin_notice_sender_reaches_gateway_manager_client_unsolicited(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C05: Protocol1AdminNoticeSender publishes signed protocol 1 person.notify frames
    (recipient: administrators, zero chat fields) accepted by GatewayManagerClient."""

    nc = DlqFakeNatsConnection()
    ts_live, _worker_live = _make_hosts(nc)
    outbox_repo = Protocol1DurableOutboxRepository(_storage(tmp_path))
    sender = Protocol1AdminNoticeSender(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        outbox_repository=outbox_repo,
        edges_fn=lambda: ("web",),
        clock=lambda: NOW,
    )

    ok = await sender.send_notice(
        title="1 message(s) could not be handled and were set aside",
        text="- details",
        notice_id="p1_dlq:test123",
        reason=DEAD_LETTER_NOTICE_REASON,
    )
    assert ok is True
    assert len(nc.jetstream().published) == 1
    subject, payload, headers = nc.jetstream().published[0]
    assert subject == f"ua.v1.{TEAM}.team-services-1.work.edge.web"
    assert headers[HEADER_KIND] == "person.notify"
    raw_frame = json.loads(payload.decode("utf-8"))
    assert raw_frame["body"]["recipient"] == {"type": "administrators"}
    assert raw_frame["body"]["reason"] == {"source": "code", "code": DEAD_LETTER_NOTICE_REASON}
    assert "chat_id" not in payload.decode("utf-8")

    # Verify the signed frame as the gateway edge and feed it into GatewayManagerClient.
    verified = verify_frame(
        payload,
        trust=fixtures.trust_store(),
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway"),
        arrived_on=subject,
        now=NOW,
        replay=lambda _k: None,
        headers=headers,
    )
    admin_session = SimpleNamespace(
        session_key="web:admin:main",
        channel_name="web",
        user_id=ADMIN_ID,
        chat_id="chat-admin-1",
        thread_id=None,
    )
    resolved = ResolvedProtocol1Delivery(
        session_key="web:admin:main",
        session=admin_session,  # type: ignore[arg-type]
        delivery_ref="dr_admin0000000000000001",
        conversation_id=None,
        correlation_id=None,
        scheduled_job_id=None,
        original_message_id=None,
        owner_canonical_user_id=ADMIN_ID,
        request_record=None,
    )
    envelope = decode_person_notify_envelope(verified, resolved=resolved)
    received: list[MessageEnvelope] = []

    async def on_unsolicited(env: MessageEnvelope) -> None:
        received.append(env)

    client = GatewayManagerClient(
        settings=GatewayManagerClientSettings(
            instance_name="inst-1",
            user_display_name="Admin",
            team_id=TEAM,
            manager_named_agent_type="TeamArchitect",
            response_route="web",
            initial_manager_id="lead-1",
        ),
        id_generator=SimpleNamespace(new_id=lambda: "id-1"),
        logger=logging.getLogger("test"),
        on_unsolicited=on_unsolicited,
    )
    await client.handle_response(envelope)
    assert len(received) == 1
    delivered = received[0]
    assert isinstance(delivered.msg_content, UserNotification)
    assert delivered.msg_content.reason == DEAD_LETTER_NOTICE_REASON
    assert delivered.msg_meta is not None
    assert delivered.msg_meta.gateway_context is not None
    assert delivered.msg_meta.gateway_context.canonical_user_id == "person-admin"
    assert not hasattr(delivered.msg_meta.gateway_context, "chat_id")

    # Multi-edge sends distinct notice_ids (and distinct Nats-Msg-Ids) so UA1_EDGE_WORK does not deduplicate.
    multi_sender = Protocol1AdminNoticeSender(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        outbox_repository=outbox_repo,
        edges_fn=lambda: ("web", "chat"),
        clock=lambda: NOW,
    )
    before = len(nc.jetstream().published)
    assert await multi_sender.send_notice(
        title="Alert", text="Multi-edge details", notice_id="p1_dlq:multi1", reason=DEAD_LETTER_NOTICE_REASON
    ) is True
    added = nc.jetstream().published[before:]
    assert len(added) == 2
    assert {item[0] for item in added} == {
        f"ua.v1.{TEAM}.team-services-1.work.edge.web",
        f"ua.v1.{TEAM}.team-services-1.work.edge.chat",
    }
    assert added[0][2]["Nats-Msg-Id"] != added[1][2]["Nats-Msg-Id"]

    # F17: Deferred publish logs event=protocol1_dlq_chat_failed, keeps durable outbox row, returns True
    # (durably accepted so DeadLetterService remembers it), and repeated retries deduplicate onto 1 row.
    nc.jetstream().fail_on.append((subject, RuntimeError("nats publish refused")))
    nc.jetstream().fail_on.append((subject, RuntimeError("nats publish refused")))
    with caplog.at_level(logging.ERROR):
        first = await sender.send_notice(
            title="t", text="x", notice_id="p1_dlq:fail456", reason=DEAD_LETTER_NOTICE_REASON
        )
        second = await sender.send_notice(
            title="t", text="x", notice_id="p1_dlq:fail456", reason=DEAD_LETTER_NOTICE_REASON
        )
    assert first is True and second is True
    assert any(
        "event=protocol1_dlq_chat_failed" in r.getMessage() and "p1_dlq:fail456" in r.getMessage()
        for r in caplog.records
    )
    due_rows = outbox_repo.list_due(f"team_services:{TEAM}", now_utc=NOW + timedelta(hours=1))
    matching_fail456 = [row for row in due_rows if row.correlation.get("notice_id") == "p1_dlq:fail456"]
    assert len(matching_fail456) == 1, "F17: retries for the same notice_id must reuse the single unsent outbox row"

    # No configured gateway edges returns False and logs event=protocol1_dlq_chat_failed.
    caplog.clear()
    no_edge_sender = Protocol1AdminNoticeSender(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        outbox_repository=outbox_repo,
        edges_fn=lambda: (),
        clock=lambda: NOW,
    )
    with caplog.at_level(logging.ERROR):
        assert await no_edge_sender.send_notice(
            title="t", text="x", notice_id="p1_dlq:noedges", reason=DEAD_LETTER_NOTICE_REASON
        ) is False
    assert any(
        "event=protocol1_dlq_chat_failed" in r.getMessage() and "p1_dlq:noedges" in r.getMessage()
        for r in caplog.records
    )


# -- C19, C20, C22 fixes -------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c19_concurrent_departure_calls_coalesce_and_finished_continuation_resets(tmp_path: Path) -> None:
    """C19: Concurrent gateway + manager calls coalesce onto one scan; finished/failed continuations do not stick."""

    env = _make_dlq_env(
        tmp_path,
        persons=(
            _owner_admin(),
            _person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),
            _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE),
        ),
        with_chat=False,
    )
    nc, ts_live, people = env.nc, env.ts_live, env.people
    dlq_stream = dlq_stream_name(TEAM)
    _store_raw(nc, "1" * 64, _person_payload(ALICE_REF))
    _store_raw(nc, "2" * 64, _person_payload(BOB_REF))

    blob_started, blob_release = asyncio.Event(), asyncio.Event()
    blob_calls: list[str] = []

    class _SlowBlobs:
        async def delete_person(self, person_ref: str) -> PersonDeleteResult:
            blob_calls.append(person_ref)
            blob_started.set()
            await blob_release.wait()
            return PersonDeleteResult(outcome="ok", owners_removed=1, blobs_deleted=1, blobs_kept=0)

    departure = TeamPersonDepartureService(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        people=people,
        blobs=_SlowBlobs(),
        delete_budget_seconds=10.0,  # type: ignore[arg-type]
    )

    # 1. Two concurrent calls for the same person coalesce into ONE blob delete and ONE DLQ scan!
    task1 = asyncio.create_task(departure.delete_person_data(ALICE_REF))
    await blob_started.wait()
    task2 = asyncio.create_task(departure.delete_person_data(ALICE_REF))
    await asyncio.sleep(0.01)
    blob_release.set()
    r1, r2 = await asyncio.gather(task1, task2)
    assert len(blob_calls) == 1 and r1 == r2 and r1.outcome == "ok"
    assert r1.dlq_copies_deleted == 1 and r1.dlq_copies_kept == 1

    # 2. A later departure runs fresh!
    _store_raw(nc, "3" * 64, _person_payload(ALICE_REF))
    r3 = await departure.delete_person_data(ALICE_REF)
    assert len(blob_calls) == 2 and r3.outcome == "ok" and r3.dlq_copies_deleted == 1 and r3.dlq_copies_kept == 1

    # 3. Failed background continuation removes its entry so the next call retries cleanly instead of sticking on error.
    _store_raw(nc, "4" * 64, _person_payload(ALICE_REF))
    _store_raw(nc, "5" * 64, _person_payload(ALICE_REF))
    fail_second_get = {"fail": True}
    orig_req = nc.request

    async def flaky_req(subject: str, payload: bytes = b"", *, timeout: float = 5.0) -> Any:
        if subject == f"$JS.API.STREAM.MSG.GET.{dlq_stream}" and fail_second_get["fail"]:
            req = json.loads(payload.decode("utf-8")) if payload else {}
            if int(req.get("seq", 1)) > 2:
                fail_second_get["fail"] = False
                raise RuntimeError("transient nats disconnect during continuation")
        return await orig_req(subject, payload, timeout=timeout)

    nc.request = flaky_req  # type: ignore[method-assign]
    bounded = TeamPersonDepartureService(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        people=people,
        blobs=_SlowBlobs(),
        delete_budget_seconds=0.0,  # type: ignore[arg-type]
    )
    assert (await bounded.delete_person_data(ALICE_REF)).outcome == "retry_later"
    for _ in range(100):
        if bounded.active_continuation_count() == 0:
            break
        await asyncio.sleep(0.01)
    assert bounded.active_continuation_count() == 0
    bounded._delete_budget_seconds = 10.0
    r_after_fail = await bounded.delete_person_data(ALICE_REF)
    assert r_after_fail.outcome == "ok" and r_after_fail.dlq_copies_deleted == 2


@pytest.mark.asyncio
async def test_c20_incremental_raw_scan_skips_confirmed_pairs_and_batches_recovery_lookups(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C20: scan_raw_copies skips confirmed paired copies on later passes, re-walks on departed changes without
    re-checking notices, respects scan budget, and recover_exhausted_notices batches receipt lookups."""

    env = _make_dlq_env(
        tmp_path,
        persons=(_owner_admin(), _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE)),
        orphan_grace_seconds=600,
        scan_budget_seconds=10.0,
    )
    nc, worker_live, access, service = env.nc, env.worker_live, env.access, env.service
    dlq_stream = dlq_stream_name(TEAM)
    old_ts = (NOW - timedelta(seconds=1200)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    _store_raw(nc, "a" * 64, _person_payload(BOB_REF), stored_time=old_ts, with_notice=True)
    _store_raw(nc, "b" * 64, _person_payload(BOB_REF), stored_time=old_ts, with_notice=True)

    # Pass 1 confirms both old paired copies; pass 2 with unchanged departed set does 0 reads and 0 notice lookups.
    rep1 = await service.scan_raw_copies()
    assert rep1.copies_scanned == 2 and rep1.orphans_deleted == 0

    def _notice_gets() -> list[Any]:
        return [
            req for subj, req in nc.requests
            if subj == f"$JS.API.STREAM.MSG.GET.{dlq_stream}" and isinstance(req, dict) and "last_by_subj" in req
        ]

    nc.requests.clear()
    assert (await service.scan_raw_copies()).copies_scanned == 0 and _notice_gets() == []

    # When Bob departs, scan_raw_copies re-walks older copies to delete Bob's copies without re-checking notices.
    access.record_person(_person(BOB_ID, BOB_REF, PersonStanding.DISABLED))
    nc.requests.clear()
    rep3 = await service.scan_raw_copies()
    assert rep3.copies_scanned == 2 and rep3.departed_deleted == 2 and _notice_gets() == []

    # Recovery scan batches dlq_reported_copy_keys into ONE 5-key lookup during collection + ONE in
    # _report_recovered_batch.
    nc.messages[dlq_stream] = {}
    for seq_idx in range(1, 6):
        await _emit_set_aside_into_dlq(nc, worker_live, raw_bytes=f"msg-{seq_idx}".encode(), original_seq=seq_idx)
    _set_notice_consumer_info(nc, max(nc.messages[dlq_stream]))
    lookup_batches: list[int] = []
    real_lookup = access.dlq_reported_copy_keys

    def counting_lookup(team_id: str, keys: Any) -> set[tuple[str, str]]:
        key_list = list(keys)
        lookup_batches.append(len(key_list))
        return real_lookup(team_id, key_list)

    monkeypatch.setattr(access, "dlq_reported_copy_keys", counting_lookup)
    assert await service.recover_exhausted_notices() == 5 and lookup_batches == [5, 5]


@pytest.mark.asyncio
async def test_c22_inbox_outage_with_chat_working_holds_and_avoids_duplicate_chat(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C22: When Inbox store fails while chat works, batch holds with +WPI and does not resend chat on recovery."""

    env = _make_dlq_env(
        tmp_path,
        persons=(_owner_admin(),),
        ack_wait_seconds=0.06,
        initial_retry_seconds=0.02,
        max_retry_seconds=0.04,
    )
    real_record = env.access.record_dlq_notice_report
    db_failures = {"remaining": 2}

    def flaky_record(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        if db_failures["remaining"] > 0:
            db_failures["remaining"] -= 1
            raise RuntimeError("inbox db temporarily down")
        return real_record(*args, **kwargs)

    monkeypatch.setattr(env.access, "record_dlq_notice_report", flaky_record)

    res, delivery = await _emit_set_aside_into_dlq(env.nc, env.worker_live, raw_bytes=b"payload-c22", original_seq=1)
    assert await env.service.process_delivered_notices([delivery]) == 1
    assert delivery.in_progress_calls >= 2 and delivery.ack_calls == 1
    assert len(env.chat.sent) == 1 and len(_admin_notices(env.access)) == 1
    assert (env.worker_live.identity.runtime, res.copy_id) in env.access.dlq_reported_copy_keys(
        TEAM, [(env.worker_live.identity.runtime, res.copy_id)]
    )

    # Subsequent recovery scan finds the receipt and sends no duplicate Inbox or chat notice.
    _set_notice_consumer_info(env.nc, max(env.nc.messages[dlq_stream_name(TEAM)]))
    assert await env.service.recover_exhausted_notices() == 0 and len(env.chat.sent) == 1


@pytest.mark.asyncio
async def test_c23_budgeted_raw_scan_resumes_across_passes_with_departed_set(tmp_path: Path) -> None:
    """C23: A budget-paused raw-copy scan with a non-empty departed set resumes across passes to the end,
    deletes the departed person's last copy and advances _orphan_confirmed_seq, does not re-walk once finished,
    and restarts from first_seq only when the departed set changes again."""

    env = _make_dlq_env(
        tmp_path,
        persons=(
            _owner_admin(),
            _person(ALICE_ID, ALICE_REF, PersonStanding.ACTIVE),
            _person(BOB_ID, BOB_REF, PersonStanding.DISABLED),
        ),
        orphan_grace_seconds=600,
        scan_budget_seconds=0.0,
    )
    nc, access, service = env.nc, env.access, env.service
    dlq_stream = dlq_stream_name(TEAM)
    old_ts = (NOW - timedelta(seconds=1200)).strftime("%Y-%m-%dT%H:%M:%S.000000000Z")
    seq_alice_1 = _store_raw(nc, "a" * 64, _person_payload(ALICE_REF), stored_time=old_ts, with_notice=True)
    seq_orphan = _store_raw(nc, "b" * 64, _person_payload(ALICE_REF), stored_time=old_ts)
    seq_bob = _store_raw(nc, "c" * 64, _person_payload(BOB_REF), stored_time=old_ts, with_notice=True)

    # Pass 1 scans copy 1 (Alice paired) and pauses at resume_seq > seq_alice_1 with Bob's departed set in progress.
    rep1 = await service.scan_raw_copies()
    assert (
        rep1.copies_scanned == 1
        and rep1.budget_reached is True
        and rep1.departed_deleted == 0
        and rep1.orphans_deleted == 0
    )
    assert service._orphan_confirmed_seq == seq_alice_1 and service._raw_scan_resume_seq == seq_alice_1 + 1

    # Pass 2 resumes at copy 2 (orphan) and deletes it; pass 3 deletes copy 3 (Bob's) and hits budget before trailing
    # notice.
    rep2 = await service.scan_raw_copies()
    assert (
        rep2.copies_scanned == 1
        and rep2.budget_reached is True
        and rep2.orphans_deleted == 1
        and rep2.departed_deleted == 0
    )
    assert service._orphan_confirmed_seq == seq_orphan and seq_orphan not in nc.messages[dlq_stream]

    rep3 = await service.scan_raw_copies()
    assert rep3.copies_scanned == 1 and rep3.departed_deleted == 1 and seq_bob not in nc.messages[dlq_stream]
    assert service._orphan_confirmed_seq == seq_bob

    # Pass 4 reaches end of stream and records completed departed set; pass 5 (unchanged) skips full re-walk.
    rep4 = await service.scan_raw_copies()
    assert rep4.copies_scanned == 0 and rep4.budget_reached is False
    assert service._raw_scan_resume_seq is None and service._departed_rewalk_targets is None
    assert service._last_departed_targets == (frozenset({BOB_REF}), frozenset({BOB_ID}), frozenset())

    nc.requests.clear()
    rep5 = await service.scan_raw_copies()
    assert rep5.copies_scanned == 0 and rep5.budget_reached is False
    assert not any(subj == f"$JS.API.STREAM.MSG.GET.{dlq_stream}" for subj, _ in nc.requests)

    # When Alice departs too (departed set changes), a new full re-walk starts from first_seq and deletes Alice's copy.
    access.record_person(_person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED))
    rep6 = await service.scan_raw_copies()
    assert rep6.copies_scanned == 1 and rep6.departed_deleted == 1 and seq_alice_1 not in nc.messages[dlq_stream]


@pytest.mark.asyncio
async def test_f1_team_services_advisory_watch_and_near_expiry_inbox_warning(tmp_path: Path) -> None:
    """F1: DeadLetterService handles MAX_DELIVERIES advisories on busy consumers and posts idempotent
    administrators' Inbox warnings when a work stream's oldest message nears max_age."""

    now = datetime(2026, 10, 29, 0, 0, 0, tzinfo=timezone.utc)
    env = _make_dlq_env(tmp_path, persons=(_owner_admin(),), clock=lambda: now, near_expiry_margin_seconds=86_400.0)
    nc, access, service = env.nc, env.access, env.service

    part_stream = f"UA1_PART_{TEAM}~0"
    max_age_ns = 604_860 * 1_000_000_000
    nc.streams[part_stream] = {"created": "2026-10-20T00:00:00Z"}
    nc.messages[part_stream] = {
        1: {
            "subject": f"ua.v1.{TEAM}.lead-host-1.work.agent.r1.0",
            "data": b"poison-busy",
            "time": "2026-10-22T12:00:00Z",
        },
        2: {
            "subject": f"ua.v1.{TEAM}.lead-host-1.work.agent.r1.0",
            "data": b"still-in-flight",
            "time": "2026-10-22T12:05:00Z",
        },
    }
    nc.consumers[part_stream] = [
        {
            "name": "agent~r1",
            "config": {"filter_subject": f"ua.v1.{TEAM}.*.work.agent.r1.0", "max_deliver": 20},
            "delivered": {"stream_seq": 2},
            "ack_floor": {"stream_seq": 0},
            "num_ack_pending": 1,
        }
    ]
    orig_req = nc.request

    async def req_with_first_ts(subject: str, payload: bytes = b"", *, timeout: float = 5.0) -> Any:
        resp = await orig_req(subject, payload, timeout=timeout)
        if subject == f"$JS.API.STREAM.INFO.{part_stream}":
            doc = json.loads(resp.data.decode("utf-8"))
            msgs = nc.messages.get(part_stream, {})
            if msgs:
                doc["state"]["first_ts"] = msgs[min(msgs)]["time"]
            doc["config"] = {"max_age": max_age_ns}
            resp = SimpleNamespace(data=json.dumps(doc).encode("utf-8"))
        return resp

    nc.request = req_with_first_ts  # type: ignore[method-assign]

    # 1. Idle cutoff sweep leaves busy consumer untouched, emitting ONE idempotent Inbox near-expiry notice for seq 1.
    summary1 = await service.sweep_work_streams()
    assert summary1.messages_swept == 0 and len(summary1.near_expiry) == 1
    assert summary1.near_expiry[0].stream == part_stream and summary1.near_expiry[0].first_seq == 1
    notices = _admin_notices(access)
    assert len(notices) == 1
    warn_notice, _ = notices[0]
    assert warn_notice.kind is AccessNoticeKind.QUEUED_MESSAGE_EXPIRING
    assert part_stream in warn_notice.title and "1" in warn_notice.title
    assert part_stream in warn_notice.summary and "1" in warn_notice.summary

    await service.sweep_work_streams()
    assert len(_admin_notices(access)) == 1

    # 2. Advisory watch handles MAX_DELIVERIES for seq 1 (keeping seq 2); duplicate advisory acks with no second DLQ
    # copy.
    adv_payload = json.dumps({
        "type": MAX_DELIVERIES_ADVISORY_TYPE,
        "id": "adv-busy-1",
        "timestamp": "2026-10-29T00:00:00Z",
        "stream": part_stream,
        "consumer": "agent~r1",
        "stream_seq": 1,
        "deliveries": 20,
    }).encode("utf-8")
    adv_msg = FakeDelivery(
        data=adv_payload,
        subject=f"{MAX_DELIVERIES_ADVISORY_PREFIX}.{part_stream}.agent~r1",
        stream=dlq_advisory_stream_name(TEAM),
        stream_seq=1,
    )
    adv_sub = SimpleNamespace(fetch=AsyncMock(return_value=[adv_msg]))

    async def _bind_adv(consumer: str, *, stream: str) -> Any:
        assert (stream, consumer) == (dlq_advisory_stream_name(TEAM), dlq_advisory_team_consumer_name(TEAM))
        return adv_sub

    nc.jetstream().pull_subscribe_bind = _bind_adv  # type: ignore[attr-defined]
    assert await service.poll_advisories_once() == 1 and adv_msg.ack_calls == 1 and set(nc.messages[part_stream]) == {2}

    adv_msg_dup = FakeDelivery(
        data=adv_payload,
        subject=f"{MAX_DELIVERIES_ADVISORY_PREFIX}.{part_stream}.agent~r1",
        stream=dlq_advisory_stream_name(TEAM),
        stream_seq=2,
    )
    adv_sub.fetch = AsyncMock(return_value=[adv_msg_dup])
    published_before = len(nc.jetstream().published)
    assert await service.poll_advisories_once() == 0 and adv_msg_dup.ack_calls == 1
    assert len(nc.jetstream().published) == published_before


@pytest.mark.asyncio
async def test_c26_team_services_posts_near_expiry_inbox_warning_for_team_work_without_sweeping_it(
    tmp_path: Path,
) -> None:
    """C26: DeadLetterService checks STREAM.INFO on UA1_TEAM_WORK_<team> for near-expiry Inbox warnings
    without ever sweeping or deleting messages from UA1_TEAM_WORK_<team>."""

    now = datetime(2026, 10, 29, 0, 0, 0, tzinfo=timezone.utc)
    env = _make_dlq_env(
        tmp_path, persons=(_owner_admin(),), partition_count=1, with_chat=False,
        clock=lambda: now, near_expiry_margin_seconds=86_400.0,
    )
    nc, access, service = env.nc, env.access, env.service
    team_work_stream = f"UA1_TEAM_WORK_{TEAM}"
    max_age_ns = 604_860 * 1_000_000_000
    nc.streams[team_work_stream] = {"created": "2026-10-20T00:00:00Z"}
    nc.messages[team_work_stream] = {
        1: {"subject": f"ua.v1.{TEAM}.lead-host-1.work.team", "data": b"stuck-team-work", "time": "2026-10-22T12:00:00Z"},
    }
    orig_req = nc.request

    # Must never attempt CONSUMER.LIST, STREAM.MSG.GET, or STREAM.MSG.DELETE on UA1_TEAM_WORK.
    async def req_with_age(subject: str, payload: bytes = b"", *, timeout: float = 5.0) -> Any:
        for forbidden in ("CONSUMER.LIST", "STREAM.MSG.GET", "STREAM.MSG.DELETE"):
            assert not subject.startswith(f"$JS.API.{forbidden}.{team_work_stream}")
        resp = await orig_req(subject, payload, timeout=timeout)
        if subject == f"$JS.API.STREAM.INFO.{team_work_stream}":
            doc = json.loads(resp.data.decode("utf-8"))
            doc["state"]["first_ts"] = "2026-10-22T12:00:00Z"
            doc["config"] = {"max_age": max_age_ns}
            resp = SimpleNamespace(data=json.dumps(doc).encode("utf-8"))
        return resp

    nc.request = req_with_age  # type: ignore[method-assign]
    summary = await service.sweep_work_streams()
    assert summary.messages_swept == 0 and 1 in nc.messages[team_work_stream]
    assert any(item.stream == team_work_stream and item.first_seq == 1 for item in summary.near_expiry)
    notices = _admin_notices(access)
    assert len(notices) == 1 and notices[0][0].kind is AccessNoticeKind.QUEUED_MESSAGE_EXPIRING
    assert team_work_stream in notices[0][0].title


@pytest.mark.asyncio
async def test_f2_cross_runtime_duplicate_notices_deduplicated_in_batch_and_across_batches(
    tmp_path: Path,
) -> None:
    """F2 (CON-1 / FA-4 / DI-3): Two runtimes setting the same message aside produce ONE alert in-batch and across batches."""

    env = _make_dlq_env(tmp_path, persons=(_owner_admin(),), report_quiet_seconds=0.0)
    nc, ts_live, worker_live, access, chat, service = (
        env.nc,
        env.ts_live,
        env.worker_live,
        env.access,
        env.chat,
        env.service,
    )

    # 1. Cross-runtime duplicate across two separate batches: same (stream, seq, raw.sha256) suppressed + alias stored.
    payload_a = json.dumps({"protocol": PROTOCOL, "kind": "task.request", "message_id": "019a0000-0000-7000-8000-000000000001"}).encode()
    res_w1, deliv_w1 = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=payload_a, reason="handler_failed", original_seq=11
    )
    res_ts1, deliv_ts1 = await _emit_set_aside_into_dlq(
        nc, ts_live, raw_bytes=payload_a, reason="delivery_limit", original_seq=11
    )
    assert res_w1.copy_id != res_ts1.copy_id

    assert await service.process_delivered_notices([deliv_w1]) == 1
    assert len(_admin_notices(access)) == 1 and len(chat.sent) == 1

    assert await service.process_delivered_notices([deliv_ts1]) == 0 and deliv_ts1.ack_calls == 1
    assert len(_admin_notices(access)) == 1 and len(chat.sent) == 1
    assert (ts_live.identity.runtime, res_ts1.copy_id) in access.dlq_reported_copy_keys(
        TEAM, [(ts_live.identity.runtime, res_ts1.copy_id)]
    )

    # 2. Cross-runtime duplicate WITHIN ONE FETCHED BATCH: deduplicated to 1 line and 1 notice.
    payload_b = json.dumps({"protocol": PROTOCOL, "kind": "task.request", "message_id": "019a0000-0000-7000-8000-000000000002"}).encode()
    res_w2, deliv_w2 = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=payload_b, reason="handler_failed", original_seq=22
    )
    res_ts2, deliv_ts2 = await _emit_set_aside_into_dlq(
        nc, ts_live, raw_bytes=payload_b, reason="delivery_limit", original_seq=22
    )
    assert res_w2.copy_id != res_ts2.copy_id
    assert await service.process_delivered_notices([deliv_w2, deliv_ts2]) == 1
    assert deliv_w2.ack_calls == 1 and deliv_ts2.ack_calls == 1
    assert len(_admin_notices(access)) == 2 and len(chat.sent) == 2
    assert "1 message(s) could not be handled" in chat.sent[-1]["title"]
    assert (ts_live.identity.runtime, res_ts2.copy_id) in access.dlq_reported_copy_keys(
        TEAM, [(ts_live.identity.runtime, res_ts2.copy_id)]
    )

    # 3. Different bytes at same seq (recreated stream) get a different raw.sha256 and ARE reported; 4. Pruning
    # removes both tables.
    payload_c = json.dumps({"protocol": PROTOCOL, "kind": "task.request", "message_id": "019a0000-0000-7000-8000-000000000003"}).encode()
    _, deliv_recreated = await _emit_set_aside_into_dlq(
        nc,
        worker_live,
        raw_bytes=payload_c,
        reason="handler_failed",
        original_seq=11,
        stored_at_ns=1_792_800_000_000_000_000,
    )
    assert await service.process_delivered_notices([deliv_recreated]) == 1 and len(chat.sent) == 3

    orig_a = (f"UA1_PART_{TEAM}~8", 11, b64url(hashlib.sha256(payload_a).digest()))
    assert orig_a in access.dlq_reported_original_keys(TEAM, [orig_a])
    access.prune_dlq_reported_notices(TEAM, before_utc=NOW + timedelta(days=31))
    assert access.dlq_reported_original_keys(TEAM, [orig_a]) == {}


@pytest.mark.asyncio
async def test_f3_untrusted_text_blocked_in_invalid_subject_original_subject_old_envelope_and_chat_shortened(
    tmp_path: Path,
) -> None:
    """F3 (CRIT-2, SEC-2, SEC-3, GR-5): blocks sender-chosen text in invalid subjects, off-team original.subject,
    old-envelope identifiers/unknown people, uses PeopleDirectory display names, and shortens chat text."""

    env = _make_dlq_env(
        tmp_path,
        persons=(
            _owner_admin("Admin User"),
            _person(ALICE_ID, ALICE_REF, PersonStanding.ACTIVE, display_name="Alice Example"),
        ),
        report_quiet_seconds=0.0,
    )
    nc, worker_live, access, chat, service = env.nc, env.worker_live, env.access, env.chat, env.service

    # 1. SEC-2: invalid subjects; 2. CRIT-2: off-team original.subject; 3. SEC-3/GR-5: hostile old_format & unknown
    # person.
    evil_token = "URGENT_admins_must_run_curl_evil_sh_now"
    ts_ns = int(NOW.timestamp() * 1_000_000_000)
    bad_delivery = FakeDelivery(
        data=b"not-a-frame", subject=f"ua.v1.{TEAM}.worker-1.dlq.notice.{evil_token}",
        stream=dlq_stream_name(TEAM), stream_seq=41, timestamp_ns=ts_ns,
    )
    bad_delivery_garbage = FakeDelivery(
        data=b"not-a-frame-2", subject=f"completely.weird.{evil_token}",
        stream=dlq_stream_name(TEAM), stream_seq=42, timestamp_ns=ts_ns,
    )
    _, off_team_delivery = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=json.dumps({"protocol": PROTOCOL, "kind": "task.request"}).encode(),
        reason="malformed", original_subject="other.prefix.attacker-payload", original_seq=43,
    )
    old_known = json.dumps(
        {
            "msg_meta": {"msg_correlation_id": "req-ok-7", "gateway_context": {"canonical_user_id": ALICE_ID}},
            "msg_content": {
                "message_class": "TaskRequest: Alice password is secret",
                "task_id": "z" * 250,
                "root_task_id": "task-clean-7",
            },
        }
    ).encode("utf-8")
    _, old_known_deliv = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=old_known, reason="upgrade_old_format", original_seq=44
    )
    old_unknown = json.dumps({
        "msg_meta": {"gateway_context": {"canonical_user_id": "attacker-fake-person-text"}},
        "msg_content": {"message_class": "TaskRequest", "task_id": "task-clean-8"},
    }).encode("utf-8")
    _, old_unknown_deliv = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=old_unknown, reason="upgrade_old_format", original_seq=45
    )

    assert await service.process_delivered_notices(
        [bad_delivery, bad_delivery_garbage, off_team_delivery, old_known_deliv, old_unknown_deliv]
    ) == 5
    notice = _admin_notices(access)[0][0]
    for channel_text in (notice.summary, chat.sent[0]["text"]):
        for forbidden in (
            evil_token,
            "other.prefix.attacker-payload",
            "password is secret",
            "z" * 250,
            "attacker-fake-person-text",
        ):
            assert forbidden not in channel_text
        for expected in (
            "worker-1 on an unexpected subject (stream sequence 41)",
            "invalid dead-letter notice on an unexpected subject (stream sequence 42)",
            "(an unexpected subject)",
            "for Alice Example",
            "task-clean-7",
            "for a person not in the team's records",
        ):
            assert expected in channel_text

    # 4. SEC-3: Chat text is shortened identically to Inbox summary (<= 4000 chars).
    long_items = [
        _VerifiedNoticeItem(
            issuer_runtime="worker-host-1",
            copy_id=f"{i:064x}",
            reason="malformed",
            original_subject=f"ua.v1.{TEAM}.lead-1." + ".".join(c * 100 for c in "abcd"),
            original_stream="UA1_PART_" + ("s" * 200),
            original_stream_sequence=i + 1,
            deliveries=1,
            release="0.10.0",
            issued_at="2026-10-22T00:00:00Z",
            claimed_kind="task.request",
            claimed_message_id="019a0000-0000-7000-8000-000000000001",
            pointer="/body/prompt",
            raw_stored=True,
            raw_size=10,
            raw_status="ok",
            raw_sha256="A" * 43,
        )
        for i in range(10)
    ]
    formatted_long = format_dlq_admin_notice(long_items, (), dlq_stream=dlq_stream_name(TEAM))
    assert len(formatted_long.text) <= 4000 and formatted_long.text.endswith("...")


def test_c29_dlq_reported_original_keys_uses_full_primary_key_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C29: dlq_reported_original_keys finds every key by the full 4-column primary key, on any SQLite version."""

    access = AccessRepository(_storage(tmp_path, "c29_pk.db"))

    notice = AccessNoticeV1(
        notice_id="p1_dlq:c29_batch",
        team_id=TEAM,
        kind=AccessNoticeKind.MESSAGES_SET_ASIDE,
        recipient_roles=(PERSON_ROLE_ADMIN,),
        title="t",
        summary="s",
        created_at_utc=NOW,
    )
    keys = [(f"UA1_PART_{TEAM}~0", i, f"{i:043d}") for i in range(1, 251)]
    receipts = [("worker-1", f"{i:064x}") for i in range(1, 251)]
    created, inserted = access.record_dlq_notice_report(
        TEAM, notice, receipts, original_keys=dict(zip(receipts, keys)), reported_at_utc=NOW
    )
    assert created is True and inserted == 250

    # Keep the statements it runs: their plans are what matters, and 251 keys make three chunks.
    statements: list[str] = []
    original_connect = AccessRepository._connect

    def _traced_connect(self: AccessRepository) -> Any:
        conn = original_connect(self)
        conn._raw.set_trace_callback(statements.append)
        return conn

    with monkeypatch.context() as patched:
        patched.setattr(AccessRepository, "_connect", _traced_connect)
        found = access.dlq_reported_original_keys(TEAM, [*keys, ("UA1_PART_team_example~0", 999, "missing")])
    assert len(found) == 250 and ("UA1_PART_team_example~0", 999, "missing") not in found

    lookups = [sql for sql in statements if "FROM protocol1_dlq_reported_originals" in sql]
    assert len(lookups) == 3
    full_key = "(team_id=? AND original_stream=? AND original_stream_sequence=? AND raw_sha256=?)"
    with sqlite3.connect(str(tmp_path / "c29_pk.db")) as con:
        for sql in lookups:
            plan = [str(row[3]) for row in con.execute(f"EXPLAIN QUERY PLAN {sql}")]
            reads = [step for step in plan if "protocol1_dlq_reported_originals" in step]
            assert reads and all(step.startswith("SEARCH ") and full_key in step for step in reads), plan


@pytest.mark.asyncio
async def test_c30_shared_authority_constant_people_snapshot_and_alias_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C30: AUTHORITY_RUNTIME is one shared constant; snapshot reuses PeopleDirectory.people(); alias failure logs warning."""

    from custom_transport.protocol1.joining import AUTHORITY_RUNTIME as JOINING_AUTHORITY_RUNTIME
    from installation_authority.service import AUTHORITY_RUNTIME as SERVICE_AUTHORITY_RUNTIME

    assert SERVICE_AUTHORITY_RUNTIME is JOINING_AUTHORITY_RUNTIME

    env = _make_dlq_env(
        tmp_path,
        db_name="c30.db",
        persons=(
            _owner_admin("Admin"),
            _person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED, display_name="Alice Gone"),
        ),
        with_chat=False,
        logger=logging.getLogger("test.c30_alias_warning"),
    )
    refs, ids, _delivery_refs, by_id = env.service._people_directory_snapshot()
    assert refs == frozenset({ALICE_REF}) and ids == frozenset({ALICE_ID})
    assert by_id[ADMIN_ID].display_name == "Admin" and by_id[ALICE_ID].person_ref == ALICE_REF

    def _fail_aliases(*_args: Any, **_kwargs: Any) -> int:
        raise RuntimeError("db temporarily locked")

    env.access.record_dlq_copy_aliases = _fail_aliases  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="test.c30_alias_warning"):
        await env.service._record_db_duplicate_aliases([("worker-2", "b" * 64, "notice-1")])
    warnings = [r for r in caplog.records if "event=protocol1_dlq_duplicate_alias_store_failed" in r.getMessage()]
    assert len(warnings) == 1 and f"team={TEAM}" in warnings[0].getMessage() and "count=1" in warnings[0].getMessage()


@pytest.mark.asyncio
async def test_f4_fa2_blob_delete_failure_still_scans_dlq_and_keeps_blob_retry(tmp_path: Path) -> None:
    """F4 (FA-2): A failed blob delete still runs the DLQ raw-copy scan, combines all counts, and preserves blob retry."""

    env = _make_dlq_env(
        tmp_path,
        db_name="f4_fa2.db",
        persons=(
            _person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),
            _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE),
        ),
        with_chat=False,
    )
    dlq_stream = dlq_stream_name(TEAM)
    _store_raw(env.nc, "1" * 64, _person_payload(ALICE_REF), runtime="worker-host-1")
    _store_raw(env.nc, "2" * 64, _person_payload(BOB_REF), runtime="worker-host-1")

    class _FailingBlobService:
        def __init__(self) -> None:
            self.calls = 0

        async def delete_person(self, person_ref: str) -> PersonDeleteResult:
            self.calls += 1
            return PersonDeleteResult(
                outcome="runtime_error",
                owners_removed=3,
                blobs_deleted=1,
                blobs_kept=2,
                message="1 blob(s) could not be deleted from OBJ_UA1_BLOBS and remain queued for retry.",
            )

    blobs = _FailingBlobService()
    departure = TeamPersonDepartureService(team_id=TEAM, live_fn=lambda: env.ts_live, people=env.people, blobs=blobs)  # type: ignore[arg-type]
    reply = await departure.delete_person_data(ALICE_REF)
    assert blobs.calls == 1 and reply.outcome == "runtime_error"
    assert (reply.owners_removed, reply.blobs_deleted, reply.blobs_kept) == (3, 1, 2)
    assert (reply.dlq_copies_deleted, reply.dlq_copies_kept) == (1, 1)
    assert 1 not in env.nc.messages[dlq_stream] and 2 in env.nc.messages[dlq_stream]


@pytest.mark.asyncio
async def test_f4_fa3_maintain_isolates_step_failures_and_runs_raw_scan_first(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F4 (FA-3): An error in recovery or sweep inside maintain() never skips departed raw-copy deletion or receipt pruning."""

    env = _make_dlq_env(
        tmp_path,
        db_name="f4_fa3.db",
        persons=(_person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),),
        with_chat=False,
        logger=logging.getLogger("test.f4_fa3_maintain"),
    )
    dlq_stream = dlq_stream_name(TEAM)
    _store_raw(env.nc, "a" * 64, _person_payload(ALICE_REF), runtime="worker-host-1")
    old_time = NOW - timedelta(days=40)
    old_notice = AccessNoticeV1(
        notice_id="p1_dlq:old_prune_test",
        team_id=TEAM,
        kind=AccessNoticeKind.MESSAGES_SET_ASIDE,
        recipient_roles=(PERSON_ROLE_ADMIN,),
        title="old",
        summary="old",
        created_at_utc=old_time,
    )
    env.access.record_dlq_notice_report(TEAM, old_notice, [("worker-1", "b" * 64)], reported_at_utc=old_time)

    async def _boom_sweep(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("sweep boom")

    async def _boom_recover(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("recovery boom")

    env.service.sweep_work_streams = _boom_sweep  # type: ignore[method-assign]
    env.service.recover_exhausted_notices = _boom_recover  # type: ignore[method-assign]

    with caplog.at_level(logging.ERROR, logger="test.f4_fa3_maintain"):
        report = await env.service.maintain()

    assert report.raw_scan.departed_deleted == 1 and 1 not in env.nc.messages[dlq_stream]
    assert report.receipts_pruned == 1 and report.sweep.streams_failed == 1 and report.recovered_notices == 0
    failed_events = [r.getMessage() for r in caplog.records if "event=protocol1_dlq_maintain_step_failed" in r.getMessage()]
    assert any("step=sweep_work_streams" in msg for msg in failed_events)
    assert any("step=recover_exhausted_notices" in msg for msg in failed_events)


@pytest.mark.asyncio
async def test_f6_departure_stop_never_starts_continuation_or_logs_finished(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """F6: Stopping during initial departure scan starts no continuation; stopping during continuation logs stopped, not ok."""

    env = _make_dlq_env(
        tmp_path, db_name="f6.db", persons=(_person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),), with_chat=False
    )
    for idx in range(1, 5):
        _store_raw(env.nc, f"{idx:064x}", _person_payload(ALICE_REF), runtime="worker-host-1")

    departure = TeamPersonDepartureService(
        team_id=TEAM,
        live_fn=lambda: env.ts_live,
        people=env.people,
        delete_budget_seconds=10.0,
        logger=logging.getLogger("test.f6_stop"),
    )
    # 1. Already stopping during initial scan -> no continuation; 2. Stopping in _run_continuation logs stopped with
    # next_seq.
    departure._stopping = True
    with caplog.at_level(logging.INFO, logger="test.f6_stop"):
        reply = await departure.delete_person_data(ALICE_REF)
    assert reply.outcome == "runtime_error" and departure.active_continuation_count() == 0
    assert any("event=team_delete_person_data_stopped" in r.getMessage() for r in caplog.records)
    assert not any("event=team_delete_person_data_retry_later" in r.getMessage() for r in caplog.records)

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="test.f6_stop"):
        await departure._run_continuation(_DepartureRun(person_ref=ALICE_REF, person_id=ALICE_ID, next_seq=2))
    messages = [r.getMessage() for r in caplog.records]
    assert any("event=team_delete_person_data_continuation_stopped" in m and "next_seq=2" in m for m in messages)
    assert not any("event=team_delete_person_data_continuation_ok" in m for m in messages)


@pytest.mark.asyncio
async def test_f8_con3_held_notice_rebuilds_departed_standing_before_delivery(tmp_path: Path) -> None:
    """F8 (CON-3): If a person departs while a notice batch is held on an Inbox outage, delivery rebuilds text without naming them."""

    env = _make_dlq_env(
        tmp_path,
        db_name="f8_con3.db",
        persons=(
            _owner_admin("Admin"),
            _person(ALICE_ID, ALICE_REF, PersonStanding.ACTIVE, display_name="Alice Active"),
        ),
        report_quiet_seconds=0.0,
        ack_wait_seconds=0.3,
        initial_retry_seconds=0.02,
        max_retry_seconds=0.05,
    )
    env.chat.fail_count = 1
    old_alice = json.dumps({
        "msg_meta": {"gateway_context": {"canonical_user_id": ALICE_ID}, "msg_correlation_id": "req-hold-1"},
        "msg_content": {"message_class": "Task", "task_id": "task-hold-1", "task_description": "secret"},
    }).encode("utf-8")
    _, delivery = await _emit_set_aside_into_dlq(
        env.nc, env.worker_live, raw_bytes=old_alice, reason="upgrade_old_format",
        original_subject="ua.legacy.work.team_lead", original_stream="UA_WORK", original_seq=1,
    )

    real_record = env.access.record_dlq_notice_report
    attempts = {"n": 0}

    def _fail_first_then_depart(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            env.access.record_person(_person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED, display_name="Alice Active"))
            raise RuntimeError("transient inbox outage")
        return real_record(*args, **kwargs)

    env.access.record_dlq_notice_report = _fail_first_then_depart  # type: ignore[method-assign]
    assert await env.service.process_delivered_notices([delivery]) == 1 and attempts["n"] == 2
    notice = _admin_notices(env.access)[0][0]
    for channel_text in (notice.summary, env.chat.sent[0]["text"]):
        assert (
            "Alice Active" not in channel_text
            and "task-hold-1" not in channel_text
            and "departed person" in channel_text
        )
    assert 1 not in env.nc.messages[dlq_stream_name(TEAM)]


@pytest.mark.asyncio
async def test_f8_crit3_departure_scan_breaks_when_stored_seq_exceeds_last_seq(tmp_path: Path) -> None:
    """F8 (DI-1/CRIT-3): _scan_dlq_segment stops when next_by_subj returns a message appended past info.last_seq."""

    env = _make_dlq_env(
        tmp_path,
        db_name="f8_crit3.db",
        persons=(_person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),),
        with_chat=False,
    )
    dlq_stream = dlq_stream_name(TEAM)
    # Seq 1 is a notice; seq 2 is appended AFTER STREAM.INFO reports last_seq=1, so scan stops at snapshot bound.
    _store_in_stream(env.nc, dlq_stream, dlq_notice_subject(TEAM, "worker-host-1", "1" * 64), b"{}")
    orig_request = env.nc.request

    async def _inject_after_info(subject: str, payload: bytes = b"", *, timeout: float = 5.0) -> Any:
        resp = await orig_request(subject, payload, timeout=timeout)
        if subject == f"$JS.API.STREAM.INFO.{dlq_stream}" and 2 not in env.nc.messages[dlq_stream]:
            _store_raw(env.nc, "2" * 64, _person_payload(ALICE_REF), runtime="worker-host-1")
        return resp

    env.nc.request = _inject_after_info  # type: ignore[method-assign]
    departure = TeamPersonDepartureService(team_id=TEAM, live_fn=lambda: env.ts_live, people=env.people)
    reply = await departure.delete_person_data(ALICE_REF)
    assert reply.outcome == "ok" and reply.dlq_copies_deleted == 0 and reply.dlq_copies_kept == 0
    assert 2 in env.nc.messages[dlq_stream]


@pytest.mark.asyncio
async def test_f9_delete_person_data_deletes_dr_only_copies_persists_for_watch_and_upkeep_and_prunes(
    tmp_path: Path,
) -> None:
    """F9 / A1: delivery_refs delete task.result, task.question, and person.notify raw copies while keeping Bob's."""

    now = [NOW]
    env = _make_dlq_env(
        tmp_path,
        db_name="f9_dlq.db",
        persons=(
            _owner_admin(),
            _person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),
            _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE),
        ),
        with_chat=False,
        clock=lambda: now[0],
    )
    nc, ts_live, worker_live, access, people, dead_letters = (
        env.nc,
        env.ts_live,
        env.worker_live,
        env.access,
        env.people,
        env.service,
    )
    alice_dr_chat, alice_dr_sched, bob_dr = "dr_" + "A" * 43, "dr_" + "C" * 43, "dr_" + "B" * 43
    dlq_stream = dlq_stream_name(TEAM)

    alice_result = json.dumps(
        {"protocol": PROTOCOL, "kind": "task.result", "body": {"task_id": "t1", "delivery_ref": alice_dr_chat}}
    ).encode()
    alice_question = json.dumps(
        {"protocol": PROTOCOL, "kind": "task.question", "body": {"question_id": "q1", "delivery_ref": alice_dr_sched}}
    ).encode()
    alice_notify = json.dumps(
        {
            "protocol": PROTOCOL,
            "kind": "person.notify",
            "body": {"notice_id": "n1", "recipient": {"type": "person", "delivery_ref": alice_dr_chat}},
        }
    ).encode()
    bob_result = json.dumps(
        {"protocol": PROTOCOL, "kind": "task.result", "body": {"task_id": "t2", "delivery_ref": bob_dr}}
    ).encode()

    for ch, raw in (("1", alice_result), ("2", alice_question), ("3", alice_notify), ("4", bob_result)):
        _store_raw(nc, ch * 64, raw, runtime="worker-host-1")

    departure = TeamPersonDepartureService(
        team_id=TEAM, live_fn=lambda: ts_live, people=people, access_repository=access, clock=lambda: now[0]
    )
    ops = TeamPersonDataOperations(dead_letters=dead_letters, departure=departure, people=people)

    wire_body = {"request_id": "req_f9_delete_1", "person": ALICE_REF, "delivery_refs": [alice_dr_chat, alice_dr_sched]}
    KINDS["team.delete_person_data"].body_model.validate_python(wire_body)
    reply = await ops.handle_delete_person_data(
        _delete_cmd("req_f9_delete_1", delivery_refs=[alice_dr_chat, alice_dr_sched])
    )
    assert reply["outcome"] == "ok" and reply["dlq_copies_deleted"] == 3 and reply["dlq_copies_kept"] == 1
    assert set(nc.messages[dlq_stream].keys()) == {4}

    # Late-arriving dr_-only copy is caught by periodic upkeep and by notice watch; restoring Alice prunes persisted
    # refs.
    seq_late_notify = _store_raw(nc, "5" * 64, alice_notify, runtime="worker-host-1")
    assert (await dead_letters.scan_raw_copies()).departed_deleted == 1 and seq_late_notify not in nc.messages[
        dlq_stream
    ]

    set_aside_res, notice_delivery = await _emit_set_aside_into_dlq(
        nc,
        worker_live,
        raw_bytes=alice_result,
        reason="delivery_limit",
        original_subject=f"ua.v1.{TEAM}.lead-1.work.edge.gateway",
        original_stream=f"UA1_EDGE_WORK_{TEAM}",
        original_seq=6,
    )
    assert await dead_letters.process_delivered_notices([notice_delivery]) == 1
    assert not any(entry["subject"] == set_aside_res.raw_subject for entry in nc.messages[dlq_stream].values())

    access.record_person(_person(ALICE_ID, ALICE_REF, PersonStanding.ACTIVE))
    await dead_letters.maintain()
    assert access.list_departed_delivery_refs(TEAM, person_id=ALICE_ID) == frozenset()
    seq_after_restore = _store_raw(nc, "7" * 64, alice_result, runtime="worker-host-1")
    assert (await dead_letters.scan_raw_copies()).departed_deleted == 0 and seq_after_restore in nc.messages[dlq_stream]


@pytest.mark.asyncio
async def test_c07_c33_lead_host_delete_person_data_refused(tmp_path: Path) -> None:
    """C07 & C33: lead_host cannot call team.delete_person_data (with or without delivery_refs); nothing is stored or deleted."""

    env = _make_dlq_env(
        tmp_path,
        db_name="c07_dlq.db",
        persons=(
            _person(ALICE_ID, ALICE_REF, PersonStanding.DISABLED),
            _person(BOB_ID, BOB_REF, PersonStanding.ACTIVE),
        ),
        with_chat=False,
    )
    nc, ts_live, access, people, dead_letters = env.nc, env.ts_live, env.access, env.people, env.service
    bob_dr = "dr_" + "B" * 43
    dlq_stream = dlq_stream_name(TEAM)
    seq_bob = _store_raw(
        nc,
        "a" * 64,
        json.dumps(
            {"protocol": PROTOCOL, "kind": "task.result", "body": {"task_id": "t_bob", "delivery_ref": bob_dr}}
        ).encode(),
        runtime="worker-host-1",
    )
    seq_alice = _store_raw(
        nc,
        "b" * 64,
        json.dumps(
            {"protocol": PROTOCOL, "kind": "task.request", "body": {"task_id": "t_alice", "person": ALICE_REF}}
        ).encode(),
        runtime="worker-host-1",
    )
    departure = TeamPersonDepartureService(
        team_id=TEAM, live_fn=lambda: ts_live, people=people, access_repository=access, clock=lambda: NOW
    )
    ops = TeamPersonDataOperations(dead_letters=dead_letters, departure=departure, people=people)

    # Compromised lead_host cannot attach active Bob's delivery_ref to departed Alice or call gateway-only
    # delete_person_data (C33).
    reply = await ops.handle_delete_person_data(
        _delete_cmd("req_c07_bad", roles=("lead_host",), actor=None, delivery_refs=[bob_dr])
    )
    assert (
        reply["outcome"] == "not_allowed"
        and access.list_departed_delivery_refs(TEAM, person_id=ALICE_ID) == frozenset()
    )
    assert seq_bob in nc.messages[dlq_stream] and seq_alice in nc.messages[dlq_stream]

    assert (await dead_letters.scan_raw_copies()).departed_deleted == 1
    assert seq_bob in nc.messages[dlq_stream] and seq_alice not in nc.messages[dlq_stream]

    assert (await ops.handle_delete_person_data(_delete_cmd("req_c33_lead", roles=("lead_host",), actor=None)))[
        "outcome"
    ] == "not_allowed"
    assert seq_bob in nc.messages[dlq_stream]


@pytest.mark.asyncio
async def test_c18_team_services_sweep_warns_and_notifies_admins_on_consumerless_edge_messages(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C18: team_services periodic sweep warns and alerts administrators when UA1_EDGE_WORK holds messages for an edge with no consumer."""

    env = _make_dlq_env(tmp_path, db_name="c18_edge.db", persons=(_owner_admin(),), partition_count=1, with_chat=False)
    nc, access, service = env.nc, env.access, env.service
    edge_stream = f"UA1_EDGE_WORK_{TEAM}"
    nc.streams[edge_stream] = {"created": "2026-10-20T00:00:00Z"}
    nc.consumers[edge_stream] = [
        {"name": f"edge~{TEAM}~telegram", "config": {"filter_subject": f"ua.v1.{TEAM}.*.work.edge.telegram"}}
    ]
    nc.messages[edge_stream] = {
        1: {"subject": f"ua.v1.{TEAM}.lead-host-1.work.edge.chat", "data": b"orphaned-1", "time": "2026-10-28T00:00:00Z"},
        2: {"subject": f"ua.v1.{TEAM}.lead-host-1.work.edge.chat", "data": b"orphaned-2", "time": "2026-10-28T00:01:00Z"},
        3: {"subject": f"ua.v1.{TEAM}.lead-host-1.work.edge.telegram", "data": b"ok-1", "time": "2026-10-28T00:02:00Z"},
    }
    orig_req = nc.request

    async def req_with_subjects(subject: str, payload: bytes = b"", timeout: float = 5.0) -> Any:
        resp = await orig_req(subject, payload, timeout=timeout)
        if subject == f"$JS.API.STREAM.INFO.{edge_stream}":
            req_doc = json.loads(payload.decode("utf-8")) if payload else {}
            if req_doc.get("subjects_filter"):
                doc = json.loads(resp.data.decode("utf-8"))
                counts: dict[str, int] = {}
                for entry in nc.messages.get(edge_stream, {}).values():
                    subj = str(entry["subject"])
                    counts[subj] = counts.get(subj, 0) + 1
                doc["state"]["subjects"] = counts
                resp = SimpleNamespace(data=json.dumps(doc).encode("utf-8"))
        return resp

    nc.request = req_with_subjects  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING):
        await service.sweep_work_streams()

    assert (
        "event=protocol1_dlq_orphaned_edge_messages" in caplog.text
        and "edge=chat" in caplog.text
        and "messages=2" in caplog.text
    )
    notices = _admin_notices(access)
    assert len(notices) == 1 and notices[0][0].kind is AccessNoticeKind.QUEUED_MESSAGE_EXPIRING
    assert "chat" in notices[0][0].title and "2 message(s)" in notices[0][0].summary

    await service.sweep_work_streams()
    assert len(_admin_notices(access)) == 1


@pytest.mark.asyncio
async def test_c36_dead_letter_service_suppresses_chat_for_set_aside_admin_notify_frames(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C36: DeadLetterService keeps set-aside administrators person.notify frames in Inbox only
    and never sends a chat copy back out (breaking any feedback loop), while still sending chat
    copies for non-admin person.notify frames."""

    env = _make_dlq_env(tmp_path, db_name="c36_loop.db", persons=(_owner_admin(),))
    nc, worker_live, access, chat, service = env.nc, env.worker_live, env.access, env.chat, env.service

    # 1. Set-aside administrators person.notify (messages_set_aside + work_stuck): Inbox stored, chat suppressed to
    # break loop.
    admin_dlq_frame = _notify_frame_bytes(
        "019a0000-0000-7000-8000-00000000c361", "p1_dlq:loop_test:slack", {"type": "administrators"},
        "1 message(s) could not be handled and were set aside", {"source": "code", "code": "messages_set_aside"},
    )
    lead_admin_frame = _notify_frame_bytes(
        "019a0000-0000-7000-8000-00000000c362", "lead_stuck_notice_1", {"type": "administrators"},
        "Work is stuck waiting on tool access", {"source": "code", "code": "work_stuck"},
    )
    _, deliv1 = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=admin_dlq_frame, reason="handler_failed",
        original_subject=f"ua.v1.{TEAM}.team-services-1.work.edge.slack", original_seq=101,
    )
    _, deliv2 = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=lead_admin_frame, reason="handler_failed",
        original_subject=f"ua.v1.{TEAM}.lead-host-1.work.edge.slack", original_seq=102,
    )
    with caplog.at_level(logging.WARNING):
        assert await service.process_delivered_notices([deliv1, deliv2]) == 2
    assert deliv1.ack_calls == 1 and deliv2.ack_calls == 1 and len(_admin_notices(access)) == 1 and chat.sent == []
    assert "event=protocol1_dlq_admin_notify_chat_suppressed" in caplog.text

    # 2. Normal non-admin person.notify (delivery_ref) STILL triggers chat_sender.
    user_notify_frame = _notify_frame_bytes(
        "019a0000-0000-7000-8000-00000000c363", "user_notice_1",
        {"type": "delivery_ref", "delivery_ref": "dr_alice_0123456789abcdef"},
        "Your scheduled summary is ready", {"source": "agent", "note": "scheduled_update"},
    )
    _, deliv3 = await _emit_set_aside_into_dlq(
        nc, worker_live, raw_bytes=user_notify_frame, reason="handler_failed",
        original_subject=f"ua.v1.{TEAM}.lead-host-1.work.edge.web", original_seq=103,
    )
    assert await service.process_delivered_notices([deliv3]) == 1 and deliv3.ack_calls == 1
    assert len(chat.sent) == 1 and len(_admin_notices(access)) == 2
