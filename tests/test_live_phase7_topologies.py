"""Live NATS JetStream integration tests for Phase 7 topologies (Step 7.3).

Verifies ``same_type_peers``, ``all_peers``, and ``nested`` end-to-end over a real
``nats-server`` with JetStream pull consumers, Protocol 1.3 frame signing and
verification, Layer 2/3 topology enforcement, ``TeamCustodyService`` nested custody
admission, and ``PeerExchangeRecorder`` metadata-only ``colleague_exchange`` ledger facts.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
from tests.live_nats_support import find_nats_server_binary
from typing import Any, Optional

import nats
from nats.js.api import AckPolicy, ConsumerConfig, DeliverPolicy, StreamConfig
import pytest

from custom_agents.nested_delegation import (
    extend_nested_chain,
    needs_top_lead_escalation,
    top_lead_from_nested_chain,
)
from custom_agents.protocol1_routing import (
    TopologyEdgeNotAllowedError,
    classify_outbound_publish,
    enforce_inbound_topology_on_agent,
    enforce_inbound_topology_on_gateway,
    enforce_outbound_topology,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from storage.thread_record_sql import TaskThreadRecordRow
from storage.thread_records import ThreadRecordStore
from storage.thread_record_sql import ThreadRecordChanges
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import FrameRefused, Receiver, verify_frame
from custom_messages.wire.kinds import PROTOCOL
from custom_messages.wire.trust import sign_state
from protocol1_durable.durable_outbox import (
    Protocol1DurableOutbox,
    sign_durable_frame,
)
from storage.protocol1_durable_types import DeliveryRefused, DurableDelivery
from ua_kernel.storage_backends import STORAGE_BACKEND_SQLITE
from storage.config import StorageSettings, resolve_storage_settings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import ReplayAdmission, ReplayStatus
from storage.team_custody_repository import TeamCustodyRepository
from team_services.custody import TeamCustodyService
from team_services.peer_exchanges import PeerExchangeRecorder
from tests import message_contract_support as fixtures
from tests.own_nats_server import own_nats_server
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_protocol1_trust_kernel import example_identity

NOW = fixtures.NOW
NATS_SERVER = find_nats_server_binary()


@dataclass
class _RosterEntry:
    agent_id: str
    role: str
    agent_type: str


class _FakeTeamView:
    def __init__(self, entries: list[_RosterEntry]) -> None:
        self._roster = {e.agent_id: e for e in entries}

    def roster_agent(self, agent_id: str) -> Optional[_RosterEntry]:
        return self._roster.get(agent_id)


class _StubTeamViewWriter:
    async def sync_record(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def publish_task(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    async def delete_task(self, *_args: Any, **_kwargs: Any) -> None:
        return None


def _sqlite_settings(tmp_path: Path, name: str) -> StorageSettings:
    return resolve_storage_settings(
        {"backend": STORAGE_BACKEND_SQLITE, STORAGE_BACKEND_SQLITE: {"path": str(tmp_path / name)}}
    )


def _seed_thread(
    store: RuntimeStateStore,
    *,
    owner_agent_id: str,
    task_id: str,
    root_task_id: str,
    topology: str,
    requester_id: str = "lead_1",
    requester_role: str = "lead",
    parent_task_id: Optional[str] = None,
) -> None:
    now_iso = format_timestamp(NOW)
    row = TaskThreadRecordRow(
        team_id=TEAM,
        owner_agent_id=owner_agent_id,
        task_id=task_id,
        requester_target="agent",
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref="p-alice11111111111111111",
        delivery_ref="dr_phase7_live_0123456789",
        delivery_edge="web",
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        origin="delegation",
        authority_token_id=None,
        authority_bound_type=None,
        authority_bound_id=None,
        authority_schedule_id=None,
        topology=topology,
        intent_version=1,
        conversation_id="conv-p7-live",
        status="open",
        created_at=now_iso,
        updated_at=now_iso,
    )
    store.save_task_runtime(
        owner_agent_id=owner_agent_id,
        owner_agent_name=owner_agent_id,
        team_id=TEAM,
        owner_named_agent_type="Researcher",
        runtime_state_json=RuntimeSnapshotV3(schema_version=3).model_dump_json(),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(upsert_records=(row,)),
    )


def _build_trust_fixture() -> dict[str, Any]:
    trust = fixtures.trust_store()
    trust.partition_count = 8
    ts_id = example_identity("team-services-1", "test-services-key-1", 2)
    lead_id = example_identity("lead-host-1", "test-lead-key-1", 3)
    w_host = example_identity("worker-host-1", "test-worker-key-1", 3)

    def _open_session(host_id: Any, *, agent_id: str, role: str, agent_type: str, session_id: str) -> Any:
        rec = sign_state(
            {
                "record": "agent_session",
                "protocol": PROTOCOL,
                "key": f"session.{INSTALLATION}.{TEAM}.{session_id}",
                "writer": {
                    "type": "host",
                    "installation": INSTALLATION,
                    "runtime": ts_id.certificate.runtime,
                    "membership_epoch": ts_id.certificate.membership_epoch,
                    "key_id": ts_id.keys.key_id,
                },
                "sequence": 1,
                "issued_at": format_timestamp(NOW),
                "expires_at": format_timestamp(NOW + timedelta(days=7)),
                "body": {
                    "session": session_id,
                    "installation": INSTALLATION,
                    "team": TEAM,
                    "agent": agent_id,
                    "agent_type": agent_type,
                    "agent_role": role,
                    "runtime": host_id.certificate.runtime,
                    "placement_revision": 1,
                    "started_at": format_timestamp(NOW),
                    "ends_at": format_timestamp(NOW + timedelta(days=7)),
                },
            },
            ts_id.keys.application_key,
        )
        trust.add(json.dumps(rec, separators=(",", ":")).encode("utf-8"), now=NOW)
        return host_id.with_session(agent_id, session_id)

    lead_type = next(iter(sorted(lead_id.certificate.agent_types)))
    worker_types = sorted(w_host.certificate.agent_types)
    w_type_a = worker_types[0]
    w_type_b = "surveyor" if w_type_a != "surveyor" else "researcher"

    return {
        "trust": trust,
        "ts": ts_id,
        "lead": _open_session(lead_id, agent_id="lead_1", role="lead", agent_type=lead_type, session_id="s-lead-live"),
        "worker_a": _open_session(w_host, agent_id="worker_a", role="worker", agent_type=w_type_a, session_id="s-wa-live"),
        "worker_b": _open_session(w_host, agent_id="worker_b", role="worker", agent_type=w_type_a, session_id="s-wb-live"),
        "worker_c": _open_session(w_host, agent_id="worker_c", role="worker", agent_type=w_type_b, session_id="s-wc-live"),
        "lead_type": lead_type,
        "w_type_a": w_type_a,
        "w_type_b": w_type_b,
    }


async def _publish_and_pull(
    js: Any,
    *,
    stream: str,
    consumer_name: str,
    filter_subject: str,
    signed: Any,
) -> tuple[str, bytes]:
    await js.publish(signed.subject, signed.frame_bytes)
    sub = await js.pull_subscribe(
        filter_subject,
        durable=consumer_name,
        stream=stream,
        config=ConsumerConfig(
            durable_name=consumer_name,
            ack_policy=AckPolicy.EXPLICIT,
            deliver_policy=DeliverPolicy.ALL,
            filter_subject=filter_subject,
        ),
    )
    msgs = await sub.fetch(1, timeout=3.0)
    assert len(msgs) == 1
    msg = msgs[0]
    await msg.ack()
    return msg.subject, bytes(msg.data)


@pytest.mark.skipif(not NATS_SERVER, reason="nats-server executable not available")
@pytest.mark.asyncio
async def test_live_nats_same_type_peers_all_peers_and_nested_topologies(tmp_path: Path) -> None:
    assert NATS_SERVER is not None
    fixture = _build_trust_fixture()
    w_type_a = fixture["w_type_a"]
    w_type_b = fixture["w_type_b"]
    roster = _FakeTeamView(
        [
            _RosterEntry("lead_1", "lead", fixture["lead_type"]),
            _RosterEntry("worker_a", "worker", w_type_a),
            _RosterEntry("worker_b", "worker", w_type_a),
            _RosterEntry("worker_c", "worker", w_type_b),
        ]
    )

    nats_dir = tmp_path / "nats"
    nats_dir.mkdir(parents=True, exist_ok=True)
    with own_nats_server(NATS_SERVER, nats_dir, partitions=None) as nats_url:
        nc = await nats.connect(nats_url)
        try:
            js = nc.jetstream()
            stream_name = "UA1_T_PHASE7_WORK"
            await js.add_stream(StreamConfig(name=stream_name, subjects=[f"ua.v1.{TEAM}.>"]))

            # ------------------------------------------------------------------
            # 1. same_type_peers over live NATS + colleague_exchange ledger.fact
            # ------------------------------------------------------------------
            store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "live_p7.db"))
            _seed_thread(store, owner_agent_id="worker_a", task_id="t-st-a", root_task_id="root-st", topology="same_type_peers")
            _seed_thread(store, owner_agent_id="worker_b", task_id="t-st-b", root_task_id="root-st", topology="same_type_peers")
            store_a = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_a")
            store_b = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_b")

            q_body = {
                "question_id": "q-live-st-1",
                "task_id": "t-st-a",
                "sequence": 1,
                "text": "Share verified EMEA totals?",
                "can_answer": "peer",
                "purpose": {"type": "coordination", "needs_task_id": "t-st-b"},
                "peer_edge": {
                    "topology": "same_type_peers",
                    "root_task_id": "root-st",
                    "sender_agent_type": w_type_a,
                    "target_agent_type": w_type_a,
                    "finding_refs": [
                        {
                            "sha256": "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE",
                            "size": 256,
                            "media_type": "application/json",
                        }
                    ],
                },
            }
            aud_b = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_b"}
            dec_q = classify_outbound_publish(
                kind="task.question",
                sender_role="worker",
                sender_agent_id="worker_a",
                audience=aud_b,
                body=q_body,
                thread_store=store_a,
                team_view_reader=roster,
                team_id=TEAM,
            )
            enforce_outbound_topology(dec_q, sender_id="worker_a", task_id="t-st-a")

            signed_q = sign_durable_frame(
                identity=fixture["worker_a"],
                agent="worker_a",
                kind="task.question",
                team=TEAM,
                audience=aud_b,
                body=q_body,
                issued_at=NOW,
            )
            arrived_subj, arrived_bytes = await _publish_and_pull(
                js,
                stream=stream_name,
                consumer_name="live_wb_q",
                filter_subject=f"ua.v1.{TEAM}.*.work.agent.worker_b",
                signed=signed_q,
            )
            verified_q = verify_frame(
                arrived_bytes,
                arrived_on=arrived_subj,
                receiver=Receiver(
                    installation=INSTALLATION,
                    team=TEAM,
                    target="agent",
                    id="worker_b",
                    runtime="worker-host-1",
                    agent_role="worker",
                ),
                trust=fixture["trust"],
                replay=lambda _k: None,
                now=NOW,
            )
            in_q = await enforce_inbound_topology_on_agent(
                verified=verified_q,
                kind="task.question",
                receiver_agent_id="worker_b",
                receiver_role="worker",
                thread_store=store_b,
                team_view_reader=roster,
                team_id=TEAM,
            )
            assert in_q is not None and in_q.edge == "sideways" and in_q.topology == "same_type_peers"

            # Peer answer back over NATS
            a_body = {
                "question_id": "q-live-st-1",
                "task_id": "t-st-a",
                "text": "EMEA totals verified.",
                "passed_on": {"from": "peer", "original_message_id": verified_q.frame.message_id},
                "peer_edge": {
                    "topology": "same_type_peers",
                    "root_task_id": "root-st",
                    "sender_agent_type": w_type_a,
                    "target_agent_type": w_type_a,
                },
            }
            aud_a = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_a"}
            signed_a = sign_durable_frame(
                identity=fixture["worker_b"],
                agent="worker_b",
                kind="task.answer",
                team=TEAM,
                audience=aud_a,
                body=a_body,
                issued_at=NOW,
            )
            ans_subj, ans_bytes = await _publish_and_pull(
                js,
                stream=stream_name,
                consumer_name="live_wa_a",
                filter_subject=f"ua.v1.{TEAM}.*.work.agent.worker_a",
                signed=signed_a,
            )
            verified_a = verify_frame(
                ans_bytes,
                arrived_on=ans_subj,
                receiver=Receiver(
                    installation=INSTALLATION,
                    team=TEAM,
                    target="agent",
                    id="worker_a",
                    runtime="worker-host-1",
                    agent_role="worker",
                ),
                trust=fixture["trust"],
                replay=lambda _k: None,
                now=NOW,
            )
            in_a = await enforce_inbound_topology_on_agent(
                verified=verified_a,
                kind="task.answer",
                receiver_agent_id="worker_a",
                receiver_role="worker",
                thread_store=store_a,
                team_view_reader=roster,
                team_id=TEAM,
            )
            assert in_a is not None and in_a.edge == "sideways"

            # Metadata-only colleague_exchange ledger.fact delivered to team lead over NATS
            recorder = PeerExchangeRecorder(clock=lambda: NOW)
            _, fact_asked = recorder.record_exchange(
                question_id="q-live-st-1",
                root_task_id="root-st",
                task_id="t-st-a",
                asker="worker_a",
                answerer="worker_b",
                topology="same_type_peers",
                state="asked",
            )
            aud_lead = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead_1"}
            signed_fact = sign_durable_frame(
                identity=fixture["ts"],
                kind="ledger.fact",
                team=TEAM,
                audience=aud_lead,
                body=fact_asked,
                issued_at=NOW,
            )
            fact_subj, fact_bytes = await _publish_and_pull(
                js,
                stream=stream_name,
                consumer_name="live_lead_fact",
                filter_subject=signed_fact.subject,
                signed=signed_fact,
            )
            verified_fact = verify_frame(
                fact_bytes,
                arrived_on=fact_subj,
                receiver=Receiver(
                    installation=INSTALLATION,
                    team=TEAM,
                    target="agent",
                    id="lead_1",
                    runtime="lead-host-1",
                    agent_role="lead",
                ),
                trust=fixture["trust"],
                replay=lambda _k: None,
                now=NOW,
            )
            assert verified_fact.raw["body"]["fact"] == {
                "type": "colleague_exchange",
                "question_id": "q-live-st-1",
                "asker": "worker_a",
                "answerer": "worker_b",
                "state": "asked",
            }

            # Cross-type refused under same_type_peers
            aud_c = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_c"}
            bad_cross = classify_outbound_publish(
                kind="task.question",
                sender_role="worker",
                sender_agent_id="worker_a",
                audience=aud_c,
                body={
                    **q_body,
                    "peer_edge": {
                        "topology": "same_type_peers",
                        "root_task_id": "root-st",
                        "sender_agent_type": w_type_a,
                        "target_agent_type": w_type_b,
                    },
                },
                thread_store=store_a,
                team_view_reader=roster,
                team_id=TEAM,
            )
            with pytest.raises(TopologyEdgeNotAllowedError):
                enforce_outbound_topology(bad_cross, sender_id="worker_a", task_id="t-st-a")

            # ------------------------------------------------------------------
            # 2. all_peers cross-type exchange over live NATS
            # ------------------------------------------------------------------
            _seed_thread(store, owner_agent_id="worker_a", task_id="t-ap-a", root_task_id="root-ap", topology="all_peers")
            _seed_thread(store, owner_agent_id="worker_c", task_id="t-ap-c", root_task_id="root-ap", topology="all_peers")
            store_c = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_c")
            ap_q = {
                "question_id": "q-live-ap-1",
                "task_id": "t-ap-a",
                "sequence": 1,
                "text": "Surveyor: share section 3 sample size?",
                "can_answer": "peer",
                "purpose": {"type": "input", "allow_free_text": True},
                "peer_edge": {
                    "topology": "all_peers",
                    "root_task_id": "root-ap",
                    "sender_agent_type": w_type_a,
                    "target_agent_type": w_type_b,
                },
            }
            signed_ap = sign_durable_frame(
                identity=fixture["worker_a"],
                agent="worker_a",
                kind="task.question",
                team=TEAM,
                audience=aud_c,
                body=ap_q,
                issued_at=NOW,
            )
            ap_subj, ap_bytes = await _publish_and_pull(
                js,
                stream=stream_name,
                consumer_name="live_wc_ap",
                filter_subject=f"ua.v1.{TEAM}.*.work.agent.worker_c",
                signed=signed_ap,
            )
            verified_ap = verify_frame(
                ap_bytes,
                arrived_on=ap_subj,
                receiver=Receiver(
                    installation=INSTALLATION,
                    team=TEAM,
                    target="agent",
                    id="worker_c",
                    runtime="worker-host-1",
                    agent_role="worker",
                ),
                trust=fixture["trust"],
                replay=lambda _k: None,
                now=NOW,
            )
            in_ap = await enforce_inbound_topology_on_agent(
                verified=verified_ap,
                kind="task.question",
                receiver_agent_id="worker_c",
                receiver_role="worker",
                thread_store=store_c,
                team_view_reader=roster,
                team_id=TEAM,
            )
            assert in_ap is not None and in_ap.topology == "all_peers"

            # ------------------------------------------------------------------
            # 3. nested 2-level delegation + TeamCustodyService + escalation over NATS
            # ------------------------------------------------------------------
            custody_settings = _sqlite_settings(tmp_path, "live_custody.db")
            custody_repo = TeamCustodyRepository(custody_settings)
            outbox_repo = Protocol1DurableOutboxRepository(custody_settings)
            ts_outbox = Protocol1DurableOutbox(
                outbox_repo,
                js,
                owner_scope="team_services",
                identity_provider=lambda: fixture["ts"],
                clock=lambda: NOW,
            )
            svc = TeamCustodyService(
                team_id=TEAM,
                repository=custody_repo,
                team_view=_StubTeamViewWriter(),  # type: ignore[arg-type]
                outbox_fn=lambda: ts_outbox,
                installation_fn=lambda: INSTALLATION,
                clock=lambda: NOW,
                allowed_topologies=("hub_and_spoke", "nested"),
            )
            ts_aud = {"installation": INSTALLATION, "team": TEAM, "target": "team_services", "id": TEAM}
            ts_recv = Receiver(
                installation=INSTALLATION,
                team=TEAM,
                target="team_services",
                id=TEAM,
                runtime="team-services-1",
            )
            chain1 = extend_nested_chain(
                None,
                parent_task_id="root-n-live",
                parent_agent_id="lead_1",
                parent_agent_type=fixture["lead_type"],
                parent_agent_role="lead",
            )
            chain2 = extend_nested_chain(
                chain1,
                parent_task_id="sub-n-a",
                parent_agent_id="worker_a",
                parent_agent_type=w_type_a,
                parent_agent_role="worker",
            )
            assert top_lead_from_nested_chain(chain2) == "lead_1"

            # Lead publishes sub-n-a copy to team_services over NATS
            sub_a_body = {
                "task_id": "sub-n-a",
                "target": {"kind": "agent", "id": "worker_a"},
                "instructions": "Coordinate pricing survey.",
                "work": {
                    "origin": "delegation",
                    "reply_to": {"target": "agent", "id": "lead_1"},
                    "root_task_id": "root-n-live",
                    "parent_task_id": "root-n-live",
                    "topology": "nested",
                    "delegation_limits": {"max_depth": 2, "max_children": 1, "allowed_agent_types": [w_type_a]},
                    "nested_chain": chain1,
                },
            }
            signed_lead_copy = sign_durable_frame(
                identity=fixture["lead"],
                agent="lead_1",
                kind="task.request",
                team=TEAM,
                audience=ts_aud,
                body=sub_a_body,
                issued_at=NOW,
            )
            await js.publish(signed_lead_copy.subject, signed_lead_copy.frame_bytes)

            # worker_a claims sub-n-a over NATS
            signed_claim = sign_durable_frame(
                identity=fixture["worker_a"],
                agent="worker_a",
                kind="task.claimed",
                team=TEAM,
                audience=ts_aud,
                body={"task_id": "sub-n-a", "claim_id": "claim-live-a", "recovered": False},
                issued_at=NOW,
            )
            await js.publish(signed_claim.subject, signed_claim.frame_bytes)

            # worker_a delegates sub-n-c (depth 2) to worker_b and sends copy to team_services
            sub_c_body = {
                "task_id": "sub-n-c",
                "target": {"kind": "agent", "id": "worker_b"},
                "instructions": "Collect pricing sample.",
                "work": {
                    "origin": "delegation",
                    "reply_to": {"target": "agent", "id": "worker_a"},
                    "root_task_id": "root-n-live",
                    "parent_task_id": "sub-n-a",
                    "topology": "nested",
                    "delegation_limits": {"max_depth": 2, "max_children": 1, "allowed_agent_types": [w_type_a]},
                    "nested_chain": chain2,
                },
            }
            signed_sub_c_copy = sign_durable_frame(
                identity=fixture["worker_a"],
                agent="worker_a",
                kind="task.request",
                team=TEAM,
                audience=ts_aud,
                body=sub_c_body,
                issued_at=NOW,
            )
            await js.publish(signed_sub_c_copy.subject, signed_sub_c_copy.frame_bytes)

            # Second child sub-n-c2 exceeds max_children=1
            signed_sub_c2_copy = sign_durable_frame(
                identity=fixture["worker_a"],
                agent="worker_a",
                kind="task.request",
                team=TEAM,
                audience=ts_aud,
                body={**sub_c_body, "task_id": "sub-n-c2"},
                issued_at=NOW,
            )
            await js.publish(signed_sub_c2_copy.subject, signed_sub_c2_copy.frame_bytes)

            # Team services pulls all 4 frames in order from work.team
            ts_sub = await js.pull_subscribe(
                f"ua.v1.{TEAM}.*.work.team",
                durable="live_ts_nested",
                stream=stream_name,
                config=ConsumerConfig(
                    durable_name="live_ts_nested",
                    ack_policy=AckPolicy.EXPLICIT,
                    deliver_policy=DeliverPolicy.ALL,
                    filter_subject=f"ua.v1.{TEAM}.*.work.team",
                ),
            )
            ts_msgs = await ts_sub.fetch(4, timeout=3.0)
            assert len(ts_msgs) == 4
            for m in ts_msgs:
                await m.ack()

            v_lead_copy = verify_frame(ts_msgs[0].data, arrived_on=ts_msgs[0].subject, receiver=ts_recv, trust=fixture["trust"], replay=lambda _k: None, now=NOW)
            v_claim = verify_frame(ts_msgs[1].data, arrived_on=ts_msgs[1].subject, receiver=ts_recv, trust=fixture["trust"], replay=lambda _k: None, now=NOW)
            v_sub_c = verify_frame(ts_msgs[2].data, arrived_on=ts_msgs[2].subject, receiver=ts_recv, trust=fixture["trust"], replay=lambda _k: None, now=NOW)
            v_sub_c2 = verify_frame(ts_msgs[3].data, arrived_on=ts_msgs[3].subject, receiver=ts_recv, trust=fixture["trust"], replay=lambda _k: None, now=NOW)

            assert await svc.handle_task_request_copy(
                DurableDelivery(verified=v_lead_copy, admission=ReplayAdmission.from_verified("team_services", v_lead_copy, now=NOW), message=None, stored_at=NOW, arrived_on=ts_msgs[0].subject)
            ) == ReplayStatus.NEW
            assert await svc.handle_task_claimed(
                DurableDelivery(verified=v_claim, admission=ReplayAdmission.from_verified("team_services", v_claim, now=NOW), message=None, stored_at=NOW, arrived_on=ts_msgs[1].subject)
            ) == ReplayStatus.NEW
            assert await svc.handle_task_request_copy(
                DurableDelivery(verified=v_sub_c, admission=ReplayAdmission.from_verified("team_services", v_sub_c, now=NOW), message=None, stored_at=NOW, arrived_on=ts_msgs[2].subject)
            ) == ReplayStatus.NEW
            assert custody_repo.get(TEAM, "sub-n-c") is not None

            with pytest.raises(DeliveryRefused) as over_limit:
                await svc.handle_task_request_copy(
                    DurableDelivery(verified=v_sub_c2, admission=ReplayAdmission.from_verified("team_services", v_sub_c2, now=NOW), message=None, stored_at=NOW, arrived_on=ts_msgs[3].subject)
                )
            assert over_limit.value.reason == "edge_not_allowed"

            # Escalation from worker_b to top lead succeeds, while direct worker -> gateway is refused
            esc_q = {
                "question_id": "q-live-esc-1",
                "task_id": "sub-n-c",
                "sequence": 1,
                "text": "Need customer approval on pricing tier.",
                "can_answer": "person",
                "purpose": {"type": "input", "allow_free_text": True},
            }
            assert needs_top_lead_escalation(esc_q) is True
            signed_esc = sign_durable_frame(
                identity=fixture["worker_b"],
                agent="worker_b",
                kind="task.question",
                team=TEAM,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": top_lead_from_nested_chain(chain2)},
                body=esc_q,
                issued_at=NOW,
            )
            esc_subj, esc_bytes = await _publish_and_pull(
                js,
                stream=stream_name,
                consumer_name="live_lead_esc",
                filter_subject=f"ua.v1.{TEAM}.worker-host-1.work.agent.lead_1",
                signed=signed_esc,
            )
            v_esc = verify_frame(
                esc_bytes,
                arrived_on=esc_subj,
                receiver=Receiver(installation=INSTALLATION, team=TEAM, target="agent", id="lead_1", runtime="lead-host-1", agent_role="lead"),
                trust=fixture["trust"],
                replay=lambda _k: None,
                now=NOW,
            )
            in_esc = await enforce_inbound_topology_on_agent(
                verified=v_esc,
                kind="task.question",
                receiver_agent_id="lead_1",
                receiver_role="lead",
                team_view_reader=roster,
                team_id=TEAM,
            )
            assert in_esc is not None and in_esc.edge == "up"

            signed_direct_edge = sign_durable_frame(
                identity=fixture["worker_b"],
                agent="worker_b",
                kind="task.question",
                team=TEAM,
                audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
                body=esc_q,
                issued_at=NOW,
            )
            v_direct_edge = verify_frame(
                signed_direct_edge.frame_bytes,
                arrived_on=signed_direct_edge.subject,
                receiver=Receiver(installation=INSTALLATION, team=TEAM, target="edge", id="web", runtime="gateway-1"),
                trust=fixture["trust"],
                replay=lambda _k: None,
                now=NOW,
            )
            with pytest.raises(DeliveryRefused) as gw_refused:
                await enforce_inbound_topology_on_gateway(
                    verified=v_direct_edge,
                    kind="task.question",
                    team_view_tasks=roster,
                )
            assert gw_refused.value.reason == "edge_not_allowed"

            # Protocol 1.3 wire check refuses depth-3 nested request when max_depth=2
            depth3_chain = extend_nested_chain(
                chain2,
                parent_task_id="sub-n-c",
                parent_agent_id="worker_b",
                parent_agent_type=w_type_a,
                parent_agent_role="worker",
            )
            signed_too_deep = sign_durable_frame(
                identity=fixture["worker_b"],
                agent="worker_b",
                kind="task.request",
                team=TEAM,
                audience=aud_c,
                body={
                    **sub_c_body,
                    "task_id": "sub-n-d",
                    "target": {"kind": "agent", "id": "worker_c"},
                    "work": {
                        **sub_c_body["work"],
                        "reply_to": {"target": "agent", "id": "worker_b"},
                        "parent_task_id": "sub-n-c",
                        "nested_chain": depth3_chain,
                    },
                },
                issued_at=NOW,
            )
            with pytest.raises(FrameRefused) as deep_err:
                verify_frame(
                    signed_too_deep.frame_bytes,
                    arrived_on=signed_too_deep.subject,
                    receiver=Receiver(installation=INSTALLATION, team=TEAM, target="agent", id="worker_c", runtime="worker-host-1", agent_role="worker"),
                    trust=fixture["trust"],
                    replay=lambda _k: None,
                    now=NOW,
                )
            assert (deep_err.value.code, deep_err.value.at) == ("invalid_body", "/body/work/nested_chain")
        finally:
            await nc.close()
