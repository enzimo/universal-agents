"""Tests for team_services.work_inbox (team~<team> on UA1_TEAM_WORK_<team>).

Covers:
- Protocol 1 delivery.receipt from GatewayProtocol1WorkBridge -> TeamWorkInbox -> ConversationStore
  atomically with replay ledger (C03), proving parity row 12 (pending timer turns become visible in
  get_recent_turns(..., include_pending_delivery=False) once delivered), exact duplicate ack,
  conflicting-digest set-aside, and unmatched turn warning + clean ack.
- Protocol 1 task.request copy + terminal task.result copy updating BlobService request retention
  expiry to ended_at + blob_retention_days (A5).
- Protocol 1 delivery.refused logging and replay recording on work.team.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from access_control.people import PERSON_ROLE_MEMBER
from access_control.people_directory import PeopleDirectory
from assistant_gateway.protocol1_work import GatewayDeliveryReceiptDispatch
from custom_agents.conversation_store import ConversationStore
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.enums import RequesterType
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import sign_frame
from custom_transport.protocol1.authority_tokens import root_task_token
from custom_transport.protocol1.blobs import BlobOwner, sha256_unpadded
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from custom_transport.protocol1.durable_outbox import (
    Protocol1DurableOutbox,
    sign_durable_frame,
)
from custom_transport.protocol1.live import LiveHost
from custom_transport.protocol1.trust_state import PersistentTrustStore
from storage.access_repository import AccessRepository
from storage.blob_index_repository import BlobIndexRepository
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from team_services.blobs import BlobService
from team_services.work_inbox import TeamWorkInbox, team_work_consumer
from tests.test_gateway_protocol1_work import _setup_gateway_stack
from tests.test_protocol1_blobs import FakeJetStream as FakeBlobJetStream
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _FakeClock,
    _FakeDlqNatsConnection,
    _FakeJetStreamMsg,
    _build_trust_and_hosts,
)
from tests.test_protocol1_trust_kernel import example_identity

PERSON_REF_ALICE = "p-alice00000000000000001"


def _make_team_services_live(trust: Any, nc: Any, clock: _FakeClock) -> tuple[Any, LiveHost]:
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    ts_live = LiveHost(
        nc,
        ts_id,
        PersistentTrustStore(trust, Path("/nonexistent")),
        clock=clock,
    )
    return ts_id, ts_live


def test_delivery_receipt_roundtrip_updates_conversation_turn_atomically_parity_row_12(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """delivery.receipt from gateway -> TeamWorkInbox updates ConversationStore atomically with replay
    ledger so later prompts see the delivered timer turn (parity row 12), deduplicates retries, and
    sets aside conflicting digests."""

    clock = _FakeClock()
    env = _setup_gateway_stack(tmp_path, clock, edge_ids=("web",))
    trust = env["trust"]
    gw_bridge = env["bridge"]
    gw_js: _BindOnlyFakeJetStream = env["js"]

    ts_db = str(tmp_path / "team_services.db")
    ts_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=ts_db))
    conversations = ConversationStore(
        db_path=ts_db,
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=ts_storage,
    )
    conversations.ensure_thread(
        conversation_id="conv_timer_1",
        team_id=TEAM,
        owner_agent_id="lead",
        owner_agent_name="TeamLead",
        requester_name="Timer",
        requester_id="timer",
        root_task_id="task_timer_1",
        owner_canonical_user_id="alice",
    )
    conversations.append_turn(
        conversation_id="conv_timer_1",
        task_id="task_timer_1",
        followup_to_task_id=None,
        owner_agent_id="lead",
        owner_canonical_user_id="alice",
        requester_name="Timer",
        requester_id="timer",
        requester_type=RequesterType.TIMER_REQUESTER.value,
        correlation_id="corr_timer_1",
        delivery_mode="cron",
        delivery_state="pending_delivery",
        problem_text="Morning check",
        task_status="completed",
    )
    # Parity row 12: before delivery.receipt, pending timer turn is hidden from prompt rendering.
    assert conversations.get_recent_turns("conv_timer_1", include_pending_delivery=False) == []

    # Gateway sends signed protocol 1 delivery.receipt to work.team.
    res = asyncio.run(
        gw_bridge.send_delivery_receipt(
            GatewayDeliveryReceiptDispatch(
                receipt_id="deliv_rcpt_timer_1",
                delivered_message_id="0193748a-0000-7000-8000-000000000001",
                task_id="task_timer_1",
                conversation_id="conv_timer_1",
                via="digest",
                schedule_id="sched_morning",
            )
        )
    )
    assert res.published is True
    subj, payload, hdrs = gw_js.published[-1]

    # TeamWorkInbox receives and admits it atomically on ConversationStore's DB.
    ts_js = _BindOnlyFakeJetStream()
    ts_nc = _FakeDlqNatsConnection()
    ts_id, ts_live = _make_team_services_live(trust, ts_nc, clock)
    ts_outbox_repo = Protocol1DurableOutboxRepository(ts_storage)
    ts_replay = Protocol1ReplayLedger(ts_storage, receiver_scope=f"team~{TEAM}")
    ts_outbox = Protocol1DurableOutbox(
        ts_outbox_repo,
        ts_js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=clock,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=ts_outbox_repo,
        replay_ledger=ts_replay,
        clock=clock,
    )
    assert team_work_consumer(TEAM).name == f"team~{TEAM}"
    rx = inbox.build_receiver(live=ts_live, js=ts_js, outbox=ts_outbox)

    msg = _FakeJetStreamMsg(
        subject=subj,
        data=payload,
        headers=hdrs,
        stream=rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(rx._handle_message(msg))
    assert msg.is_acked

    # Turn is now delivered via digest and visible to subsequent prompts (parity row 12).
    visible = conversations.get_recent_turns("conv_timer_1", include_pending_delivery=False)
    assert len(visible) == 1
    assert visible[0]["task_id"] == "task_timer_1"
    assert visible[0]["delivery_state"] == "delivered"
    assert visible[0]["delivery_via"] == "digest"
    assert visible[0]["delivered_at"]

    # Exact redelivery is acknowledged as DUPLICATE without re-applying.
    dup_msg = _FakeJetStreamMsg(
        subject=subj,
        data=payload,
        headers=hdrs,
        stream=rx.spec.stream,
        seq=1,
        timestamp=clock.now,
    )
    asyncio.run(rx._handle_message(dup_msg))
    assert dup_msg.is_acked

    # Conflicting frame reusing the exact same message_id with different body is refused as replayed -> DLQ.
    original_frame = json.loads(payload.decode("utf-8"))
    conflict_dict = dict(original_frame)
    conflict_dict.pop("signature", None)
    conflict_body = dict(original_frame["body"])
    conflict_body["via"] = "immediate"
    conflict_dict["body"] = conflict_body
    signed_conflict = sign_frame(conflict_dict, env["gw_id"].keys.application_key)
    conflict_bytes = json.dumps(signed_conflict, separators=(",", ":"), sort_keys=True).encode("utf-8")
    conflict_headers = dict(hdrs)
    conflict_msg = _FakeJetStreamMsg(
        subject=subj,
        data=conflict_bytes,
        headers=conflict_headers,
        stream=rx.spec.stream,
        seq=2,
        timestamp=clock.now,
    )
    asyncio.run(rx._handle_message(conflict_msg))
    assert conflict_msg.is_acked
    dlq_notices = [p for p in ts_nc.dlq_publishes if ".dlq.notice." in p[0]]
    assert len(dlq_notices) == 1
    assert json.loads(dlq_notices[0][1].decode("utf-8"))["body"]["reason"] == "replayed"

    # Unmatched turn logs warning, records replay cleanly, and acks (never burns retries).
    res_unmatched = asyncio.run(
        gw_bridge.send_delivery_receipt(
            GatewayDeliveryReceiptDispatch(
                receipt_id="deliv_rcpt_missing_1",
                delivered_message_id="0193748a-0000-7000-8000-000000000002",
                task_id="task_unknown_999",
                conversation_id="conv_unknown_999",
                via="immediate",
            )
        )
    )
    assert res_unmatched.published is True
    u_subj, u_payload, u_hdrs = gw_js.published[-1]
    u_msg = _FakeJetStreamMsg(
        subject=u_subj,
        data=u_payload,
        headers=u_hdrs,
        stream=rx.spec.stream,
        seq=3,
        timestamp=clock.now,
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(rx._handle_message(u_msg))
    assert u_msg.is_acked
    assert "event=team_work_delivery_receipt_unmatched" in caplog.text


def test_work_inbox_task_copies_start_blob_retention_on_terminal_result_and_handles_refused(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """task.request copy + terminal task.result copy on work.team update BlobService request expiry
    to ended_at + retention_days (A5); delivery.refused is logged and recorded cleanly."""

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)

    ts_db = str(tmp_path / "team_services_blobs.db")
    ts_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=ts_db))
    access_repo = AccessRepository(ts_storage)
    access_repo.record_person(
        TeamPersonV1(
            person_id="alice",
            team_id=TEAM,
            display_name="Alice",
            roles=[PERSON_ROLE_MEMBER],
            standing=PersonStanding.ACTIVE,
            person_ref=PERSON_REF_ALICE,
            changed_at_utc=format_timestamp(clock.now),
        )
    )
    people = PeopleDirectory(access_repo, TEAM)
    blob_js = FakeBlobJetStream()
    blob_repo = BlobIndexRepository(ts_storage)
    blobs = BlobService(
        repository=blob_repo,
        people=people,
        js=blob_js,
        team_id=TEAM,
        retention_days=7,
        clock=clock,
    )
    conversations = ConversationStore(
        db_path=ts_db,
        artifacts_dir=tmp_path / "conv_artifacts",
        storage_settings=ts_storage,
    )

    # Upload and register a request blob at t0.
    t0 = clock.now
    owner = BlobOwner(request_id="req_blob_1", person_ref=PERSON_REF_ALICE)
    ref = asyncio.run(blobs.put_and_register(b"attachment bytes", owner, media_type="text/plain", name="a.txt"))
    sha = ref["sha256"]
    assert sha == sha256_unpadded(b"attachment bytes")
    initial_owners = blob_repo.list_owners(TEAM, sha)
    assert len(initial_owners) == 1
    assert initial_owners[0].expires_at_utc == t0 + timedelta(days=7)

    ts_js = _BindOnlyFakeJetStream()
    ts_nc = _FakeDlqNatsConnection()
    ts_id, ts_live = _make_team_services_live(trust, ts_nc, clock)
    ts_outbox_repo = Protocol1DurableOutboxRepository(ts_storage)
    ts_replay = Protocol1ReplayLedger(ts_storage, receiver_scope=f"team~{TEAM}")
    ts_outbox = Protocol1DurableOutbox(
        ts_outbox_repo,
        ts_js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=clock,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=ts_outbox_repo,
        replay_ledger=ts_replay,
        blobs=blobs,
        clock=clock,
    )
    rx = inbox.build_receiver(
        live=ts_live,
        js=ts_js,
        outbox=ts_outbox,
        dead_letter_setter=DeadLetterSetter(ts_live),
    )

    # 1. Deliver task.request copy to work.team (maps root_task_id -> request_id).
    auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_blob_1",
        request_id="req_blob_1",
        issued=t0,
    )
    req_copy = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body={
            "task_id": "task_blob_1",
            "work": {
                "origin": "person_request",
                "reply_to": {"target": "edge", "id": "web"},
                "root_task_id": "task_blob_1",
                "delivery_ref": "dr_alice_0123456789abcdef",
                "delivery_mode": "interactive",
                "topology": "hub_and_spoke",
            },
            "instructions": "Process attachment",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        authority=auth,
        issued_at=t0,
    )
    m_req = _FakeJetStreamMsg(
        subject=req_copy.subject,
        data=req_copy.frame_bytes,
        headers=req_copy.headers,
        stream=rx.spec.stream,
        seq=1,
        timestamp=t0,
    )
    asyncio.run(rx._handle_message(m_req))
    assert m_req.is_acked

    # 2. Request finishes 2 hours later; deliver terminal task.result copy to work.team.
    clock.advance(7200)
    t1 = clock.now
    res_copy = sign_durable_frame(
        identity=lead_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "task_blob_1",
            "sequence": 1,
            "delivery_ref": "dr_alice_0123456789abcdef",
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Done"},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        agent="lead",
        issued_at=t1,
    )
    m_res = _FakeJetStreamMsg(
        subject=res_copy.subject,
        data=res_copy.frame_bytes,
        headers=res_copy.headers,
        stream=rx.spec.stream,
        seq=2,
        timestamp=t1,
    )
    asyncio.run(rx._handle_message(m_res))
    assert m_res.is_acked

    # Expiry is now t1 + 7 days (not t0 + 7 days).
    updated_owners = blob_repo.list_owners(TEAM, sha)
    assert len(updated_owners) == 1
    assert updated_owners[0].expires_at_utc == t1 + timedelta(days=7)

    # 3. delivery.refused on work.team is logged and recorded in replay ledger (while revocations are current).
    refused_frame = sign_durable_frame(
        identity=gw_id,
        kind="delivery.refused",
        team=TEAM,
        body={
            "refused_message_id": "0193748a-0000-7000-8000-000000000099",
            "refused_kind": "task.result",
            "reason": "task_unknown",
            "task_id": "task_missing_99",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        issued_at=t1,
    )
    m_ref = _FakeJetStreamMsg(
        subject=refused_frame.subject,
        data=refused_frame.frame_bytes,
        headers=refused_frame.headers,
        stream=rx.spec.stream,
        seq=3,
        timestamp=t1,
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(rx._handle_message(m_ref))
    assert m_ref.is_acked
    assert "event=team_services_delivery_refused" in caplog.text

    # 4. At t0 + 7 days + 1s (before t1 + 7 days), blob is still kept; past t1 + 7 days, it expires and is deleted!
    clock.now = t0 + timedelta(days=7, seconds=1)
    removed_early, deleted_early = asyncio.run(blobs.expire_blobs())
    assert removed_early == 0 and deleted_early == 0

    clock.now = t1 + timedelta(days=7, seconds=1)
    removed_late, deleted_late = asyncio.run(blobs.expire_blobs())
    assert removed_late == 1 and deleted_late == 1
    assert not blob_repo.has_owners(TEAM, sha)


def test_c37_blob_request_end_trust_no_guessing_atomic_rollback_and_pruning(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C37:
    1. A worker-signed terminal task.result copy for a gateway root task cannot move blob expiry
       or delete the mapping.
    2. A terminal task.result copy with no mapping (even if task_id equals a request_id) changes
       nothing and logs event=blob_request_end_unmapped.
    3. A failure injected into expiry update rolls back the transaction (mapping and replay row
       stay intact), and redelivery succeeds and moves expiry to ended_at + retention_days.
    4. Unended root-task mapping rows are pruned on the same schedule as expired owners."""

    clock = _FakeClock()
    trust, gw_id, lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    worker_id = example_identity(
        "worker-host-1",
        "test-worker-key-1",
        3,
        sessions={"researcher-2": "s-researcher-2-1"},
    )

    ts_db = str(tmp_path / "team_services_c37.db")
    ts_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=ts_db))
    access_repo = AccessRepository(ts_storage)
    access_repo.record_person(
        TeamPersonV1(
            person_id="alice",
            team_id=TEAM,
            display_name="Alice",
            roles=[PERSON_ROLE_MEMBER],
            standing=PersonStanding.ACTIVE,
            person_ref=PERSON_REF_ALICE,
            changed_at_utc=format_timestamp(clock.now),
        )
    )
    people = PeopleDirectory(access_repo, TEAM)
    blob_js = FakeBlobJetStream()
    blob_repo = BlobIndexRepository(ts_storage)
    blobs = BlobService(
        repository=blob_repo,
        people=people,
        js=blob_js,
        team_id=TEAM,
        retention_days=7,
        clock=clock,
    )
    conversations = ConversationStore(
        db_path=ts_db,
        artifacts_dir=tmp_path / "conv_c37",
        storage_settings=ts_storage,
    )

    t0 = clock.now
    owner1 = BlobOwner(request_id="req_c37_1", person_ref=PERSON_REF_ALICE)
    ref1 = asyncio.run(blobs.put_and_register(b"c37 payload one", owner1, media_type="text/plain", name="one.txt"))
    sha1 = ref1["sha256"]
    owner_unmapped = BlobOwner(request_id="req_c37_unmapped", person_ref=PERSON_REF_ALICE)
    ref_unmapped = asyncio.run(
        blobs.put_and_register(b"c37 unmapped payload", owner_unmapped, media_type="text/plain", name="u.txt")
    )
    sha_unmapped = ref_unmapped["sha256"]

    ts_js = _BindOnlyFakeJetStream()
    ts_nc = _FakeDlqNatsConnection()
    ts_id, ts_live = _make_team_services_live(trust, ts_nc, clock)
    ts_outbox_repo = Protocol1DurableOutboxRepository(ts_storage)
    ts_replay = Protocol1ReplayLedger(ts_storage, receiver_scope=f"team~{TEAM}")
    ts_outbox = Protocol1DurableOutbox(
        ts_outbox_repo,
        ts_js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        clock=clock,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=ts_outbox_repo,
        replay_ledger=ts_replay,
        blobs=blobs,
        clock=clock,
    )
    rx = inbox.build_receiver(
        live=ts_live,
        js=ts_js,
        outbox=ts_outbox,
        dead_letter_setter=DeadLetterSetter(ts_live),
    )

    # Record gateway root task mapping: task_c37_root -> req_c37_1 (allowed_holder_role='lead').
    auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref=PERSON_REF_ALICE,
        root_task_id="task_c37_root",
        request_id="req_c37_1",
        issued=t0,
    )
    req_copy = sign_durable_frame(
        identity=gw_id,
        kind="task.request",
        team=TEAM,
        body={
            "task_id": "task_c37_root",
            "work": {
                "origin": "person_request",
                "reply_to": {"target": "edge", "id": "web"},
                "root_task_id": "task_c37_root",
                "delivery_ref": "dr_alice_0123456789abcdef",
                "delivery_mode": "interactive",
                "topology": "hub_and_spoke",
            },
            "instructions": "Work on attachment",
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        authority=auth,
        issued_at=t0,
    )
    m_req = _FakeJetStreamMsg(
        subject=req_copy.subject,
        data=req_copy.frame_bytes,
        headers=req_copy.headers,
        stream=rx.spec.stream,
        seq=1,
        timestamp=t0,
    )
    asyncio.run(rx._handle_message(m_req))
    assert m_req.is_acked
    assert blob_repo.has_request_task(TEAM, "task_c37_root")

    # 1. Worker-signed terminal task.result copy for task_c37_root leaves expiry and mapping untouched!
    clock.advance(3600)
    t_worker = clock.now
    worker_res = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "task_c37_root",
            "sequence": 1,
            "delivery_ref": "dr_alice_0123456789abcdef",
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Spoofed end"},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        agent="researcher-2",
        issued_at=t_worker,
    )
    m_worker = _FakeJetStreamMsg(
        subject=worker_res.subject,
        data=worker_res.frame_bytes,
        headers=worker_res.headers,
        stream=rx.spec.stream,
        seq=2,
        timestamp=t_worker,
    )
    with caplog.at_level(logging.WARNING):
        asyncio.run(rx._handle_message(m_worker))
    assert m_worker.is_acked
    assert "event=blob_request_end_unauthorized_sender" in caplog.text
    assert blob_repo.list_owners(TEAM, sha1)[0].expires_at_utc == t0 + timedelta(days=7)
    assert blob_repo.has_request_task(TEAM, "task_c37_root")

    # 2. Unmapped task.result copy (even with task_id matching request_id!) changes nothing and logs.
    unmapped_res = sign_durable_frame(
        identity=lead_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "req_c37_unmapped",
            "sequence": 1,
            "delivery_ref": "dr_alice_0123456789abcdef",
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Subtask done"},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        agent="lead",
        issued_at=t_worker,
    )
    m_unmapped = _FakeJetStreamMsg(
        subject=unmapped_res.subject,
        data=unmapped_res.frame_bytes,
        headers=unmapped_res.headers,
        stream=rx.spec.stream,
        seq=3,
        timestamp=t_worker,
    )
    with caplog.at_level(logging.INFO):
        asyncio.run(rx._handle_message(m_unmapped))
    assert m_unmapped.is_acked
    assert "event=blob_request_end_unmapped" in caplog.text
    assert blob_repo.list_owners(TEAM, sha_unmapped)[0].expires_at_utc == t0 + timedelta(days=7)

    # 3. Failure injected into expiry update rolls back mapping deletion and replay; redelivery succeeds!
    clock.advance(3600)
    t_lead = clock.now
    lead_res = sign_durable_frame(
        identity=lead_id,
        kind="task.result",
        team=TEAM,
        body={
            "task_id": "task_c37_root",
            "sequence": 1,
            "delivery_ref": "dr_alice_0123456789abcdef",
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Real lead answer"},
            },
        },
        audience={"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM},
        agent="lead",
        issued_at=t_lead,
    )

    orig_update = blob_repo._update_request_expiry_in_tx
    injected = {"failed": False}

    def _fail_once(conn: Any, team_id: str, request_id: str, expires_at_utc: Any) -> int:
        if not injected["failed"]:
            injected["failed"] = True
            raise RuntimeError("transient db write error during expiry update")
        return orig_update(conn, team_id, request_id, expires_at_utc)

    blob_repo._update_request_expiry_in_tx = _fail_once  # type: ignore[method-assign]
    attempt1 = _FakeJetStreamMsg(
        subject=lead_res.subject,
        data=lead_res.frame_bytes,
        headers=lead_res.headers,
        stream=rx.spec.stream,
        seq=4,
        timestamp=t_lead,
    )
    with pytest.raises(RuntimeError, match="transient db write error"):
        asyncio.run(rx._handle_message(attempt1))
    assert not attempt1.is_acked
    assert blob_repo.has_request_task(TEAM, "task_c37_root")
    assert blob_repo.list_owners(TEAM, sha1)[0].expires_at_utc == t0 + timedelta(days=7)

    # Redelivery of the exact same frame now commits expiry update, deletes mapping, and records replay.
    attempt2 = _FakeJetStreamMsg(
        subject=lead_res.subject,
        data=lead_res.frame_bytes,
        headers=lead_res.headers,
        stream=rx.spec.stream,
        seq=4,
        timestamp=t_lead,
    )
    asyncio.run(rx._handle_message(attempt2))
    assert attempt2.is_acked
    assert not blob_repo.has_request_task(TEAM, "task_c37_root")
    assert blob_repo.list_owners(TEAM, sha1)[0].expires_at_utc == t_lead + timedelta(days=7)

    # 4. Unended root task mapping row is pruned when owners expire on schedule.
    asyncio.run(
        blobs.record_request_task(
            root_task_id="task_c37_never_ended",
            request_id="req_c37_unmapped",
            allowed_holder_role="lead",
            recorded_at=t0,
        )
    )
    assert blob_repo.has_request_task(TEAM, "task_c37_never_ended")
    # Before retention expires, mapping stays (owner row still active).
    clock.now = t0 + timedelta(days=6)
    asyncio.run(blobs.expire_blobs())
    assert blob_repo.has_request_task(TEAM, "task_c37_never_ended")
    # Once retention passes, owner expires AND stale mapping row is pruned in the same expire_blobs pass.
    clock.now = t0 + timedelta(days=7, seconds=1)
    asyncio.run(blobs.expire_blobs())
    assert not blob_repo.has_owners(TEAM, sha_unmapped)
    assert not blob_repo.has_request_task(TEAM, "task_c37_never_ended")


def test_c38_scheduler_request_copy_records_no_mapping_and_refuses_any_agent_role(
    tmp_path: Path,
) -> None:
    """C38: scheduler task.request copies record no request-task mapping in step 6a (blobs keep upload-time
    expiry and workers cannot shorten retention), and BlobIndexRepository refuses any_agent."""

    from datetime import datetime, timezone
    from types import SimpleNamespace
    from team_services.work_inbox import _allowed_holder_role_for_request_copy

    scheduler_verified = SimpleNamespace(certificate=SimpleNamespace(roles=("scheduler",)))
    gateway_verified = SimpleNamespace(certificate=SimpleNamespace(roles=("gateway",)))
    worker_verified = SimpleNamespace(certificate=SimpleNamespace(roles=("worker_host",)))

    assert _allowed_holder_role_for_request_copy(scheduler_verified) is None
    assert _allowed_holder_role_for_request_copy(worker_verified) is None
    assert _allowed_holder_role_for_request_copy(gateway_verified) == "lead"

    repo = BlobIndexRepository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c38.db")))
    )
    with pytest.raises(ValueError, match="invalid allowed_holder_role"):
        repo.record_request_task(
            TEAM,
            root_task_id="task_sched_1",
            request_id="req_sched_1",
            allowed_holder_role="any_agent",  # type: ignore[arg-type]
            recorded_at_utc=datetime(2026, 11, 29, 4, 0, tzinfo=timezone.utc),
        )
    assert not repo.has_request_task(TEAM, "task_sched_1")


def test_f14_f15_f17_team_work_inbox_retries_bind_shares_outbox_and_prunes(tmp_path: Path) -> None:
    """F14/F15/F17: TeamWorkInbox retries transient bind errors, shares one outbox with Protocol1AdminNoticeSender, and prunes completed outbox/replay rows in maintain()."""
    from nats.js.errors import NotFoundError
    from storage.protocol1_replay_ledger import ReplayAdmission
    from team_services.dead_letters import DEAD_LETTER_NOTICE_REASON, Protocol1AdminNoticeSender

    clock = _FakeClock()
    trust, _gw_id, _lead_id, _nc, _gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    ts_db = str(tmp_path / "team_services_f15.db")
    ts_storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=ts_db))
    conversations = ConversationStore(
        db_path=ts_db,
        artifacts_dir=tmp_path / "conv_f15",
        storage_settings=ts_storage,
    )
    ts_nc = _FakeDlqNatsConnection()
    ts_id, ts_live = _make_team_services_live(trust, ts_nc, clock)
    outbox_repo = Protocol1DurableOutboxRepository(ts_storage)
    replay_ledger = Protocol1ReplayLedger(ts_storage, receiver_scope=f"team~{TEAM}")

    bind_attempts = {"count": 0}

    class _FlakyBindJs(_BindOnlyFakeJetStream):
        async def pull_subscribe_bind(self, durable: str, stream: str) -> Any:
            bind_attempts["count"] += 1
            if bind_attempts["count"] < 3:
                raise NotFoundError()
            return await super().pull_subscribe_bind(durable=durable, stream=stream)

    flaky_js = _FlakyBindJs()
    ts_nc.jetstream = lambda: flaky_js  # type: ignore[method-assign]

    expired_seen: list[str] = []
    shared_outbox = Protocol1DurableOutbox(
        outbox_repo,
        lambda: flaky_js,
        owner_scope=f"team_services:{TEAM}",
        identity_provider=lambda: ts_id,
        on_expired=lambda entry: expired_seen.append(entry.message_id),
        clock=clock,
    )
    sender = Protocol1AdminNoticeSender(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        outbox_repository=outbox_repo,
        edges_fn=lambda: ("web",),
        outbox=shared_outbox,
        owner_scope=f"team_services:{TEAM}",
        clock=clock,
    )
    inbox = TeamWorkInbox(
        team_id=TEAM,
        live_fn=lambda: ts_live,
        conversations=conversations,
        outbox_repository=outbox_repo,
        replay_ledger=replay_ledger,
        outbox=shared_outbox,
        owner_scope=f"team_services:{TEAM}",
        bind_retry_seconds=(0.01, 0.01),
        clock=clock,
    )
    assert inbox.family().upkeep is not None

    async def _scenario() -> None:
        stop = asyncio.Event()
        runner = asyncio.create_task(inbox.run(stop))
        # Wait until flaky bind succeeds on attempt 3.
        for _ in range(100):
            if bind_attempts["count"] >= 3:
                break
            await asyncio.sleep(0.01)
        assert bind_attempts["count"] >= 3

        # Shared outbox publishes an admin notice through the exact same outbox instance.
        assert await sender.send_notice(
            title="Notice", text="Details", notice_id="p1_dlq:shared_1", reason=DEAD_LETTER_NOTICE_REASON
        ) is True
        assert sender._get_outbox() is inbox._outbox

        # Record an expired replay entry and advance clock past outbox retention, then run maintain().
        replay_ledger.record_standalone(
            ReplayAdmission(
                receiver_scope=f"team~{TEAM}",
                installation=INSTALLATION,
                runtime="gw-1",
                membership_epoch=1,
                message_id="019a0000-0000-7000-8000-00000000f140",
                kind="delivery.receipt",
                frame_digest="R" * 43,
                idempotency_key="delivery.receipt:f14",
                admitted_at_utc=clock.now,
                keep_until_utc=clock.now + timedelta(hours=1),
            )
        )
        clock.now = clock.now + timedelta(days=2)
        await inbox.maintain()
        assert replay_ledger.lookup(
            ReplayAdmission(
                receiver_scope=f"team~{TEAM}",
                installation=INSTALLATION,
                runtime="gw-1",
                membership_epoch=1,
                message_id="019a0000-0000-7000-8000-00000000f140",
                kind="delivery.receipt",
                frame_digest="R" * 43,
                idempotency_key="delivery.receipt:f14",
                admitted_at_utc=clock.now,
                keep_until_utc=clock.now,
            ).replay_key
        ) is None
        assert outbox_repo.count_pending(f"team_services:{TEAM}") == 0

        stop.set()
        await asyncio.wait_for(runner, timeout=5.0)

    asyncio.run(_scenario())
