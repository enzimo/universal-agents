"""Unit tests for Step 7a Checkpoint 1: contract tweaks, standing-permit guard, DeferDelivery, and pool consumers."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest
from nats.js.api import ConsumerConfig
from nats.js.errors import NotFoundError

from assistant_gateway.protocol1_work import build_task_request_body
from custom_messages.wire.authority_bindings import schedule_permit_binding_id
from custom_messages.wire.canonical import canonical_bytes
from custom_messages.wire.frame import (
    FrameRefused,
    Receiver,
    expected_idempotency_key,
    format_timestamp,
    sign_authority_token,
    sign_frame,
    verify_frame,
)
from custom_messages.wire.kinds import KINDS, PROTOCOL
from custom_messages.wire.queues import (
    QueueLimits,
    consumer_pool,
    pool_consumer,
    pool_stream_name,
)
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.dead_letters import DeadLetterSetter
from protocol1_durable.durable_outbox import sign_durable_frame
from protocol1_durable.durable_receiver import DurableConsumerSpec, Protocol1DurableReceiver
from storage.protocol1_durable_types import DeferDelivery, DurableDelivery
from installation_authority.expected_hosts import ExpectedHost
from installation_authority.queues import QueueTopology
from installation_authority.service import InstallationAuthority
from ua_kernel.instance_layout import InstanceLayout
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
from tests.message_contract_support import CONTRACT, EXAMPLES, NOW, private_key, trust_store
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _BindOnlyFakeJetStream,
    _build_trust_and_hosts,
    _FakeClock,
    _FakeJetStreamMsg,
    _load_example_body,
    _wait_until,
)

TRANSPORT = json.loads((CONTRACT / "generated" / "transport.json").read_text(encoding="utf-8"))
LEAD_PERMS = json.loads((CONTRACT / "generated" / "permissions" / "lead_host.json").read_text(encoding="utf-8"))
MIB = 1024 * 1024
LIMITS = QueueLimits(
    max_bytes={
        "partition": 16 * MIB,
        "pool": 128 * MIB,
        "edge": 64 * MIB,
        "team_services": 256 * MIB,
        "dead_letter": 32 * MIB,
        "blobs": 512 * MIB,
    },
    max_messages_per_subject=8,
    replicas=1,
)


def _no_replay(_key: Any) -> Optional[str]:
    return None


def _example(rel_path: str) -> dict[str, Any]:
    return json.loads((EXAMPLES / rel_path).read_text(encoding="utf-8"))


def _sign_lead_frame(
    *,
    kind: str,
    subject: str,
    audience: dict[str, Any],
    body: dict[str, Any],
    authority: Optional[dict[str, Any]] = None,
    message_id: str = "019a09f6-4b10-7000-8000-0000000007a1",
) -> bytes:
    doc: dict[str, Any] = {
        "protocol": PROTOCOL,
        "kind": kind,
        "message_id": message_id,
        "issued_at": format_timestamp(NOW),
        "expires_at": "2026-10-22T04:30:30.000Z",
        "issuer": {
            "installation": "install_example",
            "team": "team_example",
            "runtime": "lead-host-1",
            "membership_epoch": 3,
            "revocation_epoch": 1,
            "key_id": "test-lead-key-1",
            "agent": "lead",
            "session": "s-lead-1",
        },
        "audience": audience,
        "subject": subject,
        "body": body,
    }
    doc["idempotency_key"] = expected_idempotency_key(doc, KINDS[kind], False, None)
    if authority is not None:
        doc["authority"] = authority
    signed = sign_frame(doc, private_key("test-lead-key-1"))
    return canonical_bytes(signed)


def test_task_request_target_and_gateway_builder() -> None:
    """C09 / tweak #1: task.request accepts body.target (agent|pool|edge) and gateway populates it."""

    store = trust_store()
    raw_example = _example("valid/task.request/for-person.json")
    for target in (
        {"kind": "agent", "id": "lead"},
        {"kind": "pool", "id": "researcher"},
        {"kind": "edge", "id": "web_edge_1"},
    ):
        doc = json.loads(json.dumps(raw_example))
        doc.pop("signature", None)
        doc.pop("body_digest", None)
        doc["body"]["target"] = target
        signed = sign_frame(doc, private_key("test-gateway-key-1"))
        verified = verify_frame(
            canonical_bytes(signed),
            trust=store,
            receiver=Receiver("install_example", "team_example", "agent", "lead", "lead-host-1", agent_role="lead"),
            arrived_on=signed["subject"],
            now=NOW,
            replay=_no_replay,
        )
        assert verified.raw["body"]["target"] == target

    gw_body = build_task_request_body(
        task_id="task_gw_1",
        instructions="Check status",
        delivery_ref="del_1",
        reply_edge="web",
        target_agent_id="lead",
    )
    assert gw_body["target"] == {"kind": "agent", "id": "lead"}


def test_task_handback_custody_token_optional_only_for_not_started() -> None:
    """Tweak #2: task.handback allows omitted custody_token for not_started and refuses it for interrupted."""

    store = trust_store()
    raw_example = _example("valid/task.handback/full.json")

    not_started = json.loads(json.dumps(raw_example))
    not_started.pop("signature", None)
    not_started.pop("body_digest", None)
    not_started["body"]["disposition"] = "not_started"
    not_started["body"].pop("custody_token", None)
    not_started["body"]["actions"] = []
    signed_ok = sign_frame(not_started, private_key("test-worker-key-1"))
    verified = verify_frame(
        canonical_bytes(signed_ok),
        trust=store,
        receiver=Receiver("install_example", "team_example", "agent", "lead", "lead-host-1", agent_role="lead"),
        arrived_on=signed_ok["subject"],
        now=NOW,
        replay=_no_replay,
    )
    assert verified.raw["body"]["disposition"] == "not_started"
    assert "custody_token" not in verified.raw["body"]

    interrupted = json.loads(json.dumps(raw_example))
    interrupted.pop("signature", None)
    interrupted.pop("body_digest", None)
    interrupted["body"]["disposition"] = "interrupted"
    interrupted["body"].pop("custody_token", None)
    signed_bad = sign_frame(interrupted, private_key("test-worker-key-1"))
    with pytest.raises(FrameRefused) as exc:
        verify_frame(
            canonical_bytes(signed_bad),
            trust=store,
            receiver=Receiver("install_example", "team_example", "agent", "lead", "lead-host-1", agent_role="lead"),
            arrived_on=signed_bad["subject"],
            now=NOW,
            replay=_no_replay,
        )
    assert exc.value.code == "invalid_body"
    assert exc.value.at == "/body/custody_token"


def test_team_view_task_requester_accepts_token_id() -> None:
    """Tweak #3: team_view task entry accepts gateway edge / runtime token_id up to 64 chars as requester."""

    store = trust_store()
    long_edge_requester = "gateway_edge_" + ("a" * 51)
    assert len(long_edge_requester) == 64
    record = {
        "record": "team_view",
        "protocol": PROTOCOL,
        "key": "team_example.task.abcd1234",
        "writer": {
            "type": "host",
            "installation": "install_example",
            "runtime": "team-services-1",
            "membership_epoch": 2,
            "key_id": "test-services-key-1",
        },
        "sequence": 1,
        "issued_at": format_timestamp(NOW),
        "body": {
            "entry": "task",
            "task_id": "task_root_1",
            "request_id": "req_root_1",
            "number": 1,
            "requester": long_edge_requester,
            "state": "not_started",
            "since": format_timestamp(NOW),
        },
    }
    signed = sign_state(record, private_key("test-services-key-1"))
    verified = store.verify(canonical_bytes(signed), record="team_view", now=NOW)
    assert verified.body.requester == long_edge_requester


def test_run_context_sign_lead_host_and_claim_purpose_rules() -> None:
    """C04 / tweak #4: lead_host can send run_context.sign and body_rules enforce claim_token/claim_purpose."""

    assert "ua.v1.{team}.{self}.svc.scheduler" in LEAD_PERMS["publish"]
    store = trust_store()
    receiver = Receiver("install_example", "team_example", "team_services", "team_example", "scheduler-1")
    audience = {"installation": "install_example", "team": "team_example", "target": "team_services", "id": "team_example"}
    subject = "ua.v1.team_example.lead-host-1.svc.scheduler"

    # Valid lead_memory_review with root_task_id and no claim_token
    ok_bytes = _sign_lead_frame(
        kind="run_context.sign",
        subject=subject,
        audience=audience,
        body={
            "request_id": "req_mem_1",
            "schedule_id": "sched_mem_1",
            "claim_purpose": "lead_memory_review",
            "root_task_id": "task_mem_1",
            "scheduled_job_id": "sched_mem_1",
            "conversation_id": "conv_1",
        },
    )
    verified = verify_frame(ok_bytes, trust=store, receiver=receiver, arrived_on=subject, now=NOW, replay=_no_replay)
    assert verified.raw["body"]["claim_purpose"] == "lead_memory_review"
    assert verified.raw["body"]["root_task_id"] == "task_mem_1"

    # Missing both claim_token and claim_purpose -> refused
    missing_both = _sign_lead_frame(
        kind="run_context.sign",
        subject=subject,
        audience=audience,
        body={
            "request_id": "req_mem_2",
            "schedule_id": "sched_mem_1",
            "scheduled_job_id": "sched_mem_1",
            "conversation_id": "conv_1",
        },
    )
    with pytest.raises(FrameRefused) as exc_both:
        verify_frame(missing_both, trust=store, receiver=receiver, arrived_on=subject, now=NOW, replay=_no_replay)
    assert exc_both.value.code == "invalid_body"

    # claim_purpose == 'claim' without claim_token -> refused
    claim_no_token = _sign_lead_frame(
        kind="run_context.sign",
        subject=subject,
        audience=audience,
        body={
            "request_id": "req_mem_3",
            "schedule_id": "sched_mem_1",
            "claim_purpose": "claim",
            "scheduled_job_id": "sched_mem_1",
            "conversation_id": "conv_1",
        },
    )
    with pytest.raises(FrameRefused) as exc_claim:
        verify_frame(claim_no_token, trust=store, receiver=receiver, arrived_on=subject, now=NOW, replay=_no_replay)
    assert exc_claim.value.code == "invalid_body"
    assert exc_claim.value.at == "/body/claim_token"

    # lead_owner_escalation with claim_token -> refused
    non_claim_with_token = _sign_lead_frame(
        kind="run_context.sign",
        subject=subject,
        audience=audience,
        body={
            "request_id": "req_mem_4",
            "schedule_id": "sched_maint_1",
            "claim_purpose": "lead_owner_escalation",
            "claim_token": "tok_should_not_be_here",
            "scheduled_job_id": "sched_maint_1",
            "conversation_id": "conv_1",
        },
    )
    with pytest.raises(FrameRefused) as exc_forbid:
        verify_frame(
            non_claim_with_token,
            trust=store,
            receiver=receiver,
            arrived_on=subject,
            now=NOW,
            replay=_no_replay,
        )
    assert exc_forbid.value.code == "invalid_body"
    assert exc_forbid.value.at == "/body/claim_token"


@pytest.mark.parametrize(
    "permit_id",
    [
        schedule_permit_binding_id("sched_1", owner_permit=False),
        schedule_permit_binding_id("sched_1", owner_permit=False, unvouched=True),
        schedule_permit_binding_id("sched_1", owner_permit=True),
    ],
)
def test_verify_frame_refuses_schedule_permit_on_non_install_kinds(permit_id: str) -> None:
    """Open point #3: standing schedule permits are refused in verify_frame on every kind except schedules.install."""

    store = trust_store()
    permit_token = sign_authority_token(
        {
            "token_id": "019a09f6-4b10-7000-8000-0000000007b1",
            "issued_at": "2026-10-22T04:29:00.000Z",
            "expires_at": "2026-10-29T04:29:00.000Z",
            "issuer": {
                "installation": "install_example",
                "runtime": "scheduler-1",
                "membership_epoch": 1,
                "key_id": "test-scheduler-key-1",
            },
            "audience": {"installation": "install_example", "team": "team_example"},
            "person": "person_1",
            "schedule_id": "sched_1",
            "bound_to": {"type": "root_task", "id": permit_id, "request_id": "schedule_run_1"},
        },
        private_key("test-scheduler-key-1"),
    )

    # 1. Refused on task.request even if /body/work/root_task_id matches the permit_id
    req_example = _example("valid/task.request/delegation-for-person.json")
    req_doc = json.loads(json.dumps(req_example))
    req_doc.pop("signature", None)
    req_doc.pop("body_digest", None)
    req_doc["body"]["work"]["root_task_id"] = permit_id
    req_doc["authority"] = permit_token
    req_doc["idempotency_key"] = expected_idempotency_key(req_doc, KINDS["task.request"], False, None)
    signed_req = sign_frame(req_doc, private_key("test-lead-key-1"))
    with pytest.raises(FrameRefused) as exc_req:
        verify_frame(
            canonical_bytes(signed_req),
            trust=store,
            receiver=Receiver("install_example", "team_example", "agent", "researcher-2", "worker-host-1"),
            arrived_on=signed_req["subject"],
            now=NOW,
            replay=_no_replay,
        )
    assert exc_req.value.code == "bad_authority"
    assert exc_req.value.at == "/authority/bound_to/id"

    # 1b. Refused on task.request when a schedule permit prefix appears in bound_to.request_id (C12)
    req_id_permit_token = sign_authority_token(
        {
            "token_id": "019a09f6-4b10-7000-8000-0000000007b2",
            "issued_at": "2026-10-22T04:29:00.000Z",
            "expires_at": "2026-10-29T04:29:00.000Z",
            "issuer": {
                "installation": "install_example",
                "runtime": "scheduler-1",
                "membership_epoch": 1,
                "key_id": "test-scheduler-key-1",
            },
            "audience": {"installation": "install_example", "team": "team_example"},
            "person": "person_1",
            "schedule_id": "sched_1",
            "bound_to": {"type": "root_task", "id": "task_real_1", "request_id": permit_id},
        },
        private_key("test-scheduler-key-1"),
    )
    req_doc_2 = json.loads(json.dumps(req_example))
    req_doc_2.pop("signature", None)
    req_doc_2.pop("body_digest", None)
    req_doc_2["body"]["work"]["root_task_id"] = "task_real_1"
    req_doc_2["authority"] = req_id_permit_token
    req_doc_2["idempotency_key"] = expected_idempotency_key(req_doc_2, KINDS["task.request"], False, None)
    signed_req_2 = sign_frame(req_doc_2, private_key("test-lead-key-1"))
    with pytest.raises(FrameRefused) as exc_req_2:
        verify_frame(
            canonical_bytes(signed_req_2),
            trust=store,
            receiver=Receiver("install_example", "team_example", "agent", "researcher-2", "worker-host-1"),
            arrived_on=signed_req_2["subject"],
            now=NOW,
            replay=_no_replay,
        )
    assert exc_req_2.value.code == "bad_authority"
    assert exc_req_2.value.at == "/authority/bound_to/request_id"

    # 2. Still accepted by verify_frame on schedules.install (where F18 handler checks holder)
    install_example = _example("valid/schedules.install/once.json")
    install_doc = json.loads(json.dumps(install_example))
    install_doc.pop("signature", None)
    install_doc.pop("body_digest", None)
    install_doc["issuer"] = {
        "installation": "install_example",
        "team": "team_example",
        "runtime": "lead-host-1",
        "membership_epoch": 3,
        "revocation_epoch": 1,
        "key_id": "test-lead-key-1",
        "agent": "lead",
        "session": "s-lead-1",
    }
    install_doc["subject"] = "ua.v1.team_example.lead-host-1.svc.team"
    install_doc["authority"] = permit_token
    install_doc["idempotency_key"] = expected_idempotency_key(install_doc, KINDS["schedules.install"], False, None)
    signed_install = sign_frame(install_doc, private_key("test-lead-key-1"))
    verified = verify_frame(
        canonical_bytes(signed_install),
        trust=store,
        receiver=Receiver("install_example", "team_example", "team_services", "team_example", "team-services-1"),
        arrived_on=signed_install["subject"],
        now=NOW,
        replay=_no_replay,
    )
    assert verified.authority is not None
    assert verified.authority.token.bound_to.id == permit_id


def test_durable_receiver_defer_delivery_short_nak_and_exhaustion(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """C06: DeferDelivery performs a quiet short-delay NAK and sets aside as delivery_limit at max_deliver."""

    clock = _FakeClock()
    _trust, gw_id, lead_id, nc, gw_live, _lead_live = _build_trust_and_hosts(tmp_path, clock, partition_count=8)
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "defer.db")))
    ledger = Protocol1ReplayLedger(settings, receiver_scope=f"gateway:{TEAM}")
    js = _BindOnlyFakeJetStream()
    setter = DeadLetterSetter(gw_live, initial_retry_seconds=0.02, max_retry_seconds=0.05)
    spec = DurableConsumerSpec(
        name=f"p1:edge:{TEAM}:web",
        stream=f"UA1_EDGE_WORK_{TEAM}",
        consumer=f"edge~{TEAM}~web",
        ack_wait_seconds=10.0,
        max_deliver=3,
    )
    delivered: list[str] = []
    mode = {"action": "defer"}

    async def handler(delivery: DurableDelivery) -> ReplayStatus:
        if mode["action"] == "defer":
            raise DeferDelivery(0.15, reason="awaiting_task_request_copy")
        delivered.append(delivery.verified.frame.message_id)
        return ReplayStatus.NEW

    receiver = Protocol1DurableReceiver(
        spec=spec,
        js=js,
        live=gw_live,
        receiver=Receiver(INSTALLATION, TEAM, "edge", "web", "gateway-1"),
        replay_ledger=ledger,
        handler=handler,
        dead_letter_setter=setter,
        wpi_interval_seconds=0.5,
    )

    def make_msg(seq: int, *, num_delivered: int = 1) -> tuple[Any, _FakeJetStreamMsg]:
        body = _load_example_body("person.notify", "agent.json")
        body["text"] = f"defer-{seq}"
        signed = sign_durable_frame(
            identity=lead_id,
            kind="person.notify",
            team=TEAM,
            body=body,
            audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
            issued_at=clock.now,
            agent="lead",
        )
        msg = _FakeJetStreamMsg(
            subject=signed.subject,
            data=signed.frame_bytes,
            headers=signed.headers,
            stream=spec.stream,
            seq=seq,
            num_delivered=num_delivered,
            timestamp=clock.now,
        )
        return signed, msg

    async def scenario() -> None:
        await receiver.start()
        _, msg1 = make_msg(1, num_delivered=1)
        await js.queue.put(msg1)
        await _wait_until(lambda: msg1.nak_calls == [0.15])
        assert msg1.ack_calls == 0
        assert nc.dlq_publishes == []

        # Final delivery hitting DeferDelivery sets aside cleanly as delivery_limit
        _, msg2 = make_msg(2, num_delivered=3)
        await js.queue.put(msg2)
        await _wait_until(lambda: msg2.ack_calls == 1)
        notices = [
            json.loads(raw.decode("utf-8"))
            for subj, raw, _ in nc.dlq_publishes
            if ".dlq.notice." in subj
        ]
        assert len(notices) == 1
        assert notices[0]["body"]["reason"] == "delivery_limit"

        # Loop remains alive for normal delivery
        mode["action"] = "ok"
        signed3, msg3 = make_msg(3, num_delivered=1)
        await js.queue.put(msg3)
        await _wait_until(lambda: msg3.ack_calls == 1)
        assert delivered == [signed3.message_id]
        await receiver.stop()

    with caplog.at_level(logging.INFO):
        asyncio.run(scenario())
    # No unhandled-exception ERROR logs during normal DeferDelivery retries
    assert not any(rec.levelno >= logging.ERROR for rec in caplog.records)


def test_pool_consumer_helpers_and_topology_provisioning(tmp_path: Path) -> None:
    """Step 7a pool consumer helpers and QueueTopology/InstallationAuthority provisioning."""

    assert pool_stream_name(TRANSPORT, "team_a") == "UA1_POOL_WORK_team_a"
    qc = pool_consumer(TRANSPORT, "team_a", "researcher")
    assert qc.stream == "UA1_POOL_WORK_team_a"
    assert qc.name == "pool~team_a~researcher"
    assert qc.config["filter_subject"] == "ua.v1.team_a.*.work.pool.researcher"
    ConsumerConfig(**qc.config).as_dict()
    assert consumer_pool(TRANSPORT, "team_a", "pool~team_a~researcher") == "researcher"
    assert consumer_pool(TRANSPORT, "team_b", "pool~team_a~researcher") is None
    assert consumer_pool(TRANSPORT, "team_a", "agent~researcher") is None
    with pytest.raises(ValueError):
        pool_consumer(TRANSPORT, "team_a", "bad.pool")

    created_consumers: list[tuple[str, str, str]] = []

    class _FakeJS:
        async def consumer_info(self, stream: str, name: str) -> Any:
            raise NotFoundError()

        async def add_consumer(self, stream: str, config: ConsumerConfig) -> None:
            created_consumers.append((stream, str(config.name), str(config.filter_subject)))

    topology = QueueTopology(None, _FakeJS(), transport=TRANSPORT, limits=LIMITS, partitions=8)
    asyncio.run(topology.ensure_pool_consumers("team_a", ["researcher", "coder", "researcher"]))
    assert created_consumers == [
        ("UA1_POOL_WORK_team_a", "pool~team_a~coder", "ua.v1.team_a.*.work.pool.coder"),
        ("UA1_POOL_WORK_team_a", "pool~team_a~researcher", "ua.v1.team_a.*.work.pool.researcher"),
    ]

    # InstallationAuthority._initial_pools_by_team collects worker/lead agent types + catalog
    layout = InstanceLayout(tmp_path)
    dummy_auth = SimpleNamespace(installation="inst-1", key_id="k1", private_key=None, public_key_text="")
    dummy_host = SimpleNamespace(runtime="authority")
    authority = InstallationAuthority(
        layout,
        dummy_auth,  # type: ignore[arg-type]
        dummy_host,  # type: ignore[arg-type]
        partitions=8,
        queues=LIMITS,
        catalog_agent_types=lambda: frozenset({"coder", "analyst"}),
    )
    expected = {
        "lead-1": ExpectedHost(
            runtime="lead-1",
            key_id="lead-k1",
            public_key="lead-pk1",
            teams=frozenset({"team_a"}),
            roles=frozenset({"lead_host", "worker_host"}),
            agent_types=frozenset({"researcher"}),
            agent_types_from_catalog=True,
        ),
        "gw-1": ExpectedHost(
            runtime="gw-1",
            key_id="gw-k1",
            public_key="gw-pk1",
            teams=frozenset({"team_a"}),
            roles=frozenset({"gateway"}),
            agent_types=frozenset({"should_ignore"}),
        ),
    }
    assert authority._initial_pools_by_team(expected, teams=("team_a",)) == {
        "team_a": ("analyst", "coder", "researcher")
    }

    # C10: invalid agent types in expected-hosts.json are filtered cleanly by certificate_agent_types
    expected_with_bad = {
        "lead-bad": ExpectedHost(
            runtime="lead-bad",
            key_id="lead-k2",
            public_key="lead-pk2",
            teams=frozenset({"team_a"}),
            roles=frozenset({"lead_host"}),
            agent_types=frozenset({"researcher", "bad.type", "has space"}),
            agent_types_from_catalog=False,
        )
    }
    assert authority._initial_pools_by_team(expected_with_bad, teams=("team_a",)) == {
        "team_a": ("researcher",)
    }


def test_queue_topology_ensure_and_authority_join_renew_upkeep_pool_consumers(tmp_path: Path) -> None:
    """C10 + C11: QueueTopology.ensure, answer_join, answer_renew, and upkeep pool consumer provisioning."""

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from custom_messages.wire.encoding import b64url
    from custom_transport.protocol1.bootstrap import BootstrapBundle, write_bundle
    from custom_transport.protocol1.joining import AUTHORITY_RUNTIME
    from custom_transport.protocol1.nats_jwt import NatsSigningKey
    from custom_transport.protocol1.trust_state import PersistentTrustStore
    from installation_authority.expected_hosts import write_expected_hosts
    from tests.test_installation_authority_rules import authority_at, certificate, join_body

    # 1. QueueTopology.ensure(..., pools_by_team=...) creates pool consumers alongside team consumers
    ensured_consumers: list[tuple[str, str, str]] = []

    class _EnsureFakeJS:
        async def stream_info(self, name: str) -> Any:
            raise NotFoundError()

        async def add_stream(self, config: Any) -> None:
            _ = config

        async def key_value(self, bucket: str) -> Any:
            raise NotFoundError()

        async def create_key_value(self, config: Any) -> None:
            _ = config

        async def consumer_info(self, stream: str, name: str) -> Any:
            raise NotFoundError()

        async def add_consumer(self, stream: str, config: ConsumerConfig) -> None:
            ensured_consumers.append((stream, str(config.name), str(config.filter_subject)))

    class _EnsureFakeNC:
        async def request(self, subject: str, payload: bytes = b"", timeout: float = 5.0) -> Any:
            _ = (subject, payload, timeout)
            info = {
                "limits": {"max_streams": -1, "max_consumers": -1, "max_storage": -1, "max_memory": -1},
                "streams": 0,
                "consumers": 0,
                "storage": 0,
                "memory": 0,
                "api": {"total": 0, "errors": 0},
            }
            return SimpleNamespace(data=json.dumps(info).encode("utf-8"))

    topology = QueueTopology(_EnsureFakeNC(), _EnsureFakeJS(), transport=TRANSPORT, limits=LIMITS, partitions=8)
    asyncio.run(topology.ensure(["team_a"], pools_by_team={"team_a": ("researcher", "specialist_1")}))
    pool_ensured = [item for item in ensured_consumers if item[0] == "UA1_POOL_WORK_team_a"]
    assert pool_ensured == [
        ("UA1_POOL_WORK_team_a", "pool~team_a~researcher", "ua.v1.team_a.*.work.pool.researcher"),
        ("UA1_POOL_WORK_team_a", "pool~team_a~specialist_1", "ua.v1.team_a.*.work.pool.specialist_1"),
    ]

    # 2. Authority answer_join / answer_renew / upkeep hooks
    catalog_types: set[str] = {"researcher"}
    authority = authority_at(tmp_path)
    authority.catalog_agent_types = lambda: frozenset(catalog_types)
    recorded_pools: list[tuple[str, tuple[str, ...]]] = []

    class _SpyTopology:
        async def ensure_edge_consumers(self, team: str, edges: Any) -> None:
            _ = (team, edges)

        async def ensure_pool_consumers(self, team: str, pools: Any) -> None:
            recorded_pools.append((team, tuple(sorted(pools))))

    authority._topology = _SpyTopology()  # type: ignore[assignment]
    authority._teams = ("team_one",)
    authority._revocations = {"issued_at": format_timestamp(NOW), "body": {"revocation_epoch": 1}}
    bundle = BootstrapBundle(
        authority.installation,
        ((authority.authority.key_id, authority.authority.public_key_text),),
        partitions=authority.partitions,
    )
    write_bundle(authority.layout.trust_bootstrap_path, bundle)
    authority._trust = PersistentTrustStore.open(
        bundle, authority.layout.host_trust_dir(AUTHORITY_RUNTIME), NOW
    )
    authority.clock = lambda: NOW

    class _MemBucket:
        def __init__(self) -> None:
            self.values: dict[str, bytes] = {}

        async def put(self, key: str, value: bytes) -> int:
            self.values[key] = value
            return len(self.values)

    mem_bucket = _MemBucket()

    async def _no_stored(_runtime: str, _now: Any) -> Any:
        return None

    async def _records_bucket() -> Any:
        return mem_bucket

    authority._latest_certificate = _no_stored  # type: ignore[method-assign]
    authority._records = _records_bucket  # type: ignore[method-assign]
    authority.live = SimpleNamespace()  # type: ignore[assignment]

    lead_pub = b64url(Ed25519PrivateKey.generate().public_key().public_bytes_raw())
    gw_pub = b64url(Ed25519PrivateKey.generate().public_key().public_bytes_raw())
    lead_expected = ExpectedHost(
        runtime="lead-host-1",
        key_id="lead.key1",
        public_key=lead_pub,
        roles=frozenset({"lead_host", "worker_host"}),
        teams=frozenset({"team_one"}),
        agent_types=frozenset({"researcher"}),
        session_limit=4,
        agent_types_from_catalog=True,
    )
    gw_expected = ExpectedHost(
        runtime="gw-host-1",
        key_id="gw.key1",
        public_key=gw_pub,
        roles=frozenset({"gateway"}),
        teams=frozenset({"team_one"}),
        agent_types=frozenset(),
        session_limit=0,
        edges={"team_one": ("web",)},
    )
    write_expected_hosts(
        authority.layout.trust_expected_hosts_path,
        {lead_expected.runtime: lead_expected, gw_expected.runtime: gw_expected},
    )

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame
    from custom_messages.wire.models import ApplicationKey, HostJoinBody, HostRenewBody

    def _join_vf(raw_body: dict[str, Any], key: str) -> VerifiedFrame:
        full = dict(raw_body)
        if isinstance(full.get("application_key"), dict):
            full["application_key"] = ApplicationKey.model_construct(**full["application_key"])
        return VerifiedFrame(
            frame=SimpleNamespace(kind="host.join", idempotency_key=key),  # type: ignore[arg-type]
            body=HostJoinBody.model_construct(**full),
            certificate=None,
            session=None,
            authority=None,
            replay_key=ReplayKey("install_one", full["runtime"], 1, key),
            frame_digest="d",
            raw={"body": raw_body},
        )

    def _renew_vf(cert: Any, raw_body: dict[str, Any], key: str) -> VerifiedFrame:
        return VerifiedFrame(
            frame=SimpleNamespace(kind="host.renew", idempotency_key=key),  # type: ignore[arg-type]
            body=HostRenewBody.model_construct(**raw_body),
            certificate=cert,
            session=None,
            authority=None,
            replay_key=ReplayKey("install_one", cert.runtime, int(cert.membership_epoch), key),
            frame_digest="d",
            raw={"body": raw_body},
        )

    # 2a. Gateway join does NOT provision any pool consumers
    gw_nats = NatsSigningKey.generate("user").public_key
    gw_join = _join_vf(
        join_body(
            runtime="gw-host-1",
            application_key={"key_id": "gw.key1", "public_key": gw_pub},
            roles=["gateway"],
            teams=["team_one"],
            agent_types=[],
            session_limit=0,
            nats_public_key=gw_nats,
            profile_sha256="",
        ),
        "join-gw-1",
    )
    gw_reply = asyncio.run(authority.answer_join(gw_join))
    assert gw_reply["outcome"] == "ok"
    assert recorded_pools == []

    # 2b. Lead/worker join provisions pool consumers for granted + catalog types
    lead_nats = NatsSigningKey.generate("user").public_key
    lead_join = _join_vf(
        join_body(
            runtime="lead-host-1",
            application_key={"key_id": "lead.key1", "public_key": lead_pub},
            roles=["lead_host", "worker_host"],
            teams=["team_one"],
            agent_types=["researcher"],
            session_limit=4,
            nats_public_key=lead_nats,
            profile_sha256="",
        ),
        "join-lead-1",
    )
    lead_reply = asyncio.run(authority.answer_join(lead_join))
    assert lead_reply["outcome"] == "ok"
    assert recorded_pools == [("team_one", ("researcher",))]

    # 2c. Dynamic specialist added to catalog: non-give-up host.renew provisions it even if old cert lacks it
    recorded_pools.clear()
    catalog_types.add("dynamic_specialist")
    lead_cert_pub = Ed25519PrivateKey.generate().public_key()
    lead_expected_renew = ExpectedHost(
        runtime="lead-host-1",
        key_id="lead.key1",
        public_key=b64url(lead_cert_pub.public_bytes_raw()),
        roles=frozenset({"lead_host", "worker_host"}),
        teams=frozenset({"team_one"}),
        agent_types=frozenset({"researcher"}),
        session_limit=4,
        agent_types_from_catalog=True,
    )
    write_expected_hosts(
        authority.layout.trust_expected_hosts_path,
        {lead_expected_renew.runtime: lead_expected_renew, gw_expected.runtime: gw_expected},
    )
    from datetime import timedelta

    held = certificate(
        installation=authority.installation,
        runtime="lead-host-1",
        expires_at=NOW + timedelta(days=30),
        key_id="lead.key1",
        public_key=lead_cert_pub,
        roles=frozenset({"lead_host", "worker_host"}),
        teams=frozenset({"team_one"}),
        agent_types=frozenset({"researcher"}),
        session_limit=4,
        certificate_id="cert.lead.1",
        membership_epoch=1,
        nats_public_key=lead_nats,
    )
    verified_renew = _renew_vf(held, {"profile_sha256": ""}, "renew-lead-1")
    renew_reply = asyncio.run(authority.answer_renew(verified_renew))
    assert renew_reply["outcome"] == "ok"
    assert recorded_pools == [("team_one", ("dynamic_specialist", "researcher"))]

    # 2d. give_up=True renewal (HostProfile.giving_up().digest()) skips pool consumer provisioning
    from custom_transport.protocol1.joining import HostProfile

    recorded_pools.clear()
    give_up_nats = NatsSigningKey.generate("user").public_key
    give_up_digest = HostProfile(
        held.runtime,
        tuple(held.teams),
        tuple(held.roles),
        tuple(held.agent_types),
        held.session_limit,
        held.connection_class,
    ).giving_up().digest()
    verified_give_up = _renew_vf(
        held,
        {"profile_sha256": give_up_digest, "new_nats_public_key": give_up_nats},
        "renew-lead-giveup",
    )
    give_up_reply = asyncio.run(authority.answer_renew(verified_give_up))
    assert give_up_reply["outcome"] == "ok"
    assert recorded_pools == []

    # 2e. Authority upkeep() reconciles newly added catalog specialists without waiting for host renew/rejoin
    catalog_types.add("upkeep_specialist")
    authority._revocations = {"issued_at": format_timestamp(NOW)}
    authority._own = None
    authority._forgotten_at = NOW
    authority._dlq_swept_at = NOW
    asyncio.run(authority.upkeep(NOW))
    assert recorded_pools == [("team_one", ("dynamic_specialist", "researcher", "upkeep_specialist"))]
