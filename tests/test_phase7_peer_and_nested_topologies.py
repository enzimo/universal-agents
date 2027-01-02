"""Phase 7 Step 7.2 tests: peer (same_type_peers, all_peers) and nested topologies."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
import json
from pathlib import Path
from typing import Any, Optional

import pytest

from custom_agents.nested_delegation import (
    DelegationLimits,
    extend_nested_chain,
    narrow_delegation_limits,
    needs_top_lead_escalation,
    top_lead_from_nested_chain,
    validate_child_limits,
    validate_nested_delegation,
)
from custom_agents.protocol1_routing import (
    TopologyEdgeNotAllowedError,
    classify_outbound_publish,
    enforce_inbound_topology_on_agent,
    enforce_inbound_topology_on_gateway,
    enforce_outbound_topology,
    load_topology_contact_texts,
    render_topology_contact_paragraph,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from storage.thread_record_sql import TaskThreadRecordRow
from storage.thread_records import ThreadRecordStore, effective_step2_topology
from storage.thread_record_sql import ThreadRecordChanges
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, body_model, verify_frame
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
from tests.test_protocol1_durable_receiver import INSTALLATION, TEAM
from tests.test_protocol1_trust_kernel import example_identity

NOW = fixtures.NOW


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
    requester_target: str = "agent",
    requester_id: str = "lead_1",
    requester_role: str = "lead",
    parent_task_id: Optional[str] = None,
    origin: str = "delegation",
) -> None:
    now_iso = format_timestamp(NOW)
    row = TaskThreadRecordRow(
        team_id=TEAM,
        owner_agent_id=owner_agent_id,
        task_id=task_id,
        requester_target=requester_target,
        requester_id=requester_id,
        requester_role=requester_role,
        person_ref="p-alice11111111111111111",
        delivery_ref="dr_phase7_test_0123456789",
        delivery_edge="web",
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        origin=origin,
        authority_token_id=None,
        authority_bound_type=None,
        authority_bound_id=None,
        authority_schedule_id=None,
        topology=topology,
        intent_version=1,
        conversation_id="conv-p7",
        status="open",
        created_at=now_iso,
        updated_at=now_iso,
    )
    snap_json = RuntimeSnapshotV3(schema_version=3).model_dump_json()
    store.save_task_runtime(
        owner_agent_id=owner_agent_id,
        owner_agent_name=owner_agent_id,
        team_id=TEAM,
        owner_named_agent_type="Researcher",
        runtime_state_json=snap_json,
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
    w_type_b = worker_types[1] if len(worker_types) > 1 else worker_types[0]

    lead_sess = _open_session(lead_id, agent_id="lead_1", role="lead", agent_type=lead_type, session_id="s-lead-p7")
    w1_sess = _open_session(w_host, agent_id="worker_a", role="worker", agent_type=w_type_a, session_id="s-w-a-p7")
    w2_sess = _open_session(w_host, agent_id="worker_b", role="worker", agent_type=w_type_a, session_id="s-w-b-p7")
    w3_sess = _open_session(w_host, agent_id="worker_c", role="worker", agent_type=w_type_b, session_id="s-w-c-p7")
    return {
        "trust": trust,
        "ts": ts_id,
        "lead": lead_sess,
        "worker_a": w1_sess,
        "worker_b": w2_sess,
        "worker_c": w3_sess,
        "lead_type": lead_type,
        "w_type_a": w_type_a,
        "w_type_b": w_type_b,
    }


def _sign_and_verify(
    fixture: dict[str, Any],
    *,
    identity: Any,
    agent: str,
    kind: str,
    audience: dict[str, Any],
    body: dict[str, Any],
    receiver: Receiver,
    receiver_scope: str = "agent",
) -> tuple[Any, Any]:
    signed = sign_durable_frame(
        identity=identity,
        agent=agent,
        kind=kind,
        team=TEAM,
        audience=audience,
        body=body,
        issued_at=NOW,
    )
    verified = verify_frame(
        signed.frame_bytes,
        arrived_on=signed.subject,
        receiver=receiver,
        trust=fixture["trust"],
        replay=lambda _k: None,
        now=NOW,
    )
    return signed, verified


def test_layer1_contact_text_renders_all_four_active_topologies(caplog: pytest.LogCaptureFixture) -> None:
    texts = load_topology_contact_texts()
    for topo in ("hub_and_spoke", "same_type_peers", "all_peers", "nested"):
        assert effective_step2_topology(topo) == topo
        for role in ("lead", "worker"):
            rendered = render_topology_contact_paragraph(role, topology=topo)
            assert topo in rendered
            assert texts[topo][role] in rendered

    with caplog.at_level("WARNING"):
        assert effective_step2_topology("not_a_topology") == "hub_and_spoke"
    assert "unknown_topology_fallback_to_hub_and_spoke" in caplog.text


@pytest.mark.asyncio
async def test_same_type_peers_layer2_and_layer3_allow_same_type_and_refuse_cross_type_and_wrong_root(
    tmp_path: Path,
) -> None:
    fixture = _build_trust_fixture()
    w_type_a = fixture["w_type_a"]
    other_type = "surveyor" if w_type_a != "surveyor" else "researcher"
    roster = _FakeTeamView(
        [
            _RosterEntry("lead_1", "lead", fixture["lead_type"]),
            _RosterEntry("worker_a", "worker", w_type_a),
            _RosterEntry("worker_b", "worker", w_type_a),
            _RosterEntry("worker_c", "worker", other_type),
        ]
    )
    store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "peers.db"))
    _seed_thread(store, owner_agent_id="worker_a", task_id="task-a", root_task_id="root-1", topology="same_type_peers")
    _seed_thread(store, owner_agent_id="worker_b", task_id="task-b", root_task_id="root-1", topology="same_type_peers")
    _seed_thread(store, owner_agent_id="worker_c", task_id="task-c", root_task_id="root-1", topology="same_type_peers")

    store_a = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_a")
    store_b = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_b")

    valid_q = {
        "question_id": "q-peer-1",
        "task_id": "task-a",
        "sequence": 1,
        "text": "Share verified findings from section B?",
        "can_answer": "peer",
        "purpose": {"type": "coordination", "needs_task_id": "task-b"},
        "peer_edge": {
            "topology": "same_type_peers",
            "root_task_id": "root-1",
            "sender_agent_type": w_type_a,
            "target_agent_type": w_type_a,
            "finding_refs": [
                {
                    "sha256": "AQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQE",
                    "size": 512,
                    "media_type": "application/json",
                }
            ],
        },
    }
    aud_b = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_b"}

    # Layer 2 allows same-type peer question on matching root_task_id
    dec = classify_outbound_publish(
        kind="task.question",
        sender_role="worker",
        sender_agent_id="worker_a",
        audience=aud_b,
        body=valid_q,
        thread_store=store_a,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert dec.edge == "sideways"
    assert dec.validation_error is None
    enforce_outbound_topology(dec, sender_id="worker_a", task_id="task-a")

    # Layer 3 admits verified signed Protocol 1.3 peer question on Worker B
    _, verified_q = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.question",
        audience=aud_b,
        body=valid_q,
        receiver=Receiver(
            installation=INSTALLATION,
            team=TEAM,
            target="agent",
            id="worker_b",
            runtime="worker-host-1",
            agent_role="worker",
        ),
    )
    in_dec = await enforce_inbound_topology_on_agent(
        verified=verified_q,
        kind="task.question",
        receiver_agent_id="worker_b",
        receiver_role="worker",
        thread_store=store_b,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert in_dec is not None
    assert in_dec.edge == "sideways"
    assert in_dec.topology == "same_type_peers"

    # Peer task.answer back to Worker A succeeds at Layer 2 and Layer 3
    valid_a = {
        "question_id": "q-peer-1",
        "task_id": "task-a",
        "text": "Verified; see attached finding reference.",
        "passed_on": {
            "from": "peer",
            "original_message_id": verified_q.frame.message_id,
        },
        "peer_edge": {
            "topology": "same_type_peers",
            "root_task_id": "root-1",
            "sender_agent_type": w_type_a,
            "target_agent_type": w_type_a,
        },
    }
    aud_a = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_a"}
    ans_dec = classify_outbound_publish(
        kind="task.answer",
        sender_role="worker",
        sender_agent_id="worker_b",
        audience=aud_a,
        body={**valid_a, "task_id": "task-b"},
        thread_store=store_b,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert ans_dec.edge == "sideways"
    assert ans_dec.validation_error is None
    enforce_outbound_topology(ans_dec, sender_id="worker_b", task_id="task-b")

    _, verified_a = _sign_and_verify(
        fixture,
        identity=fixture["worker_b"],
        agent="worker_b",
        kind="task.answer",
        audience=aud_a,
        body=valid_a,
        receiver=Receiver(
            installation=INSTALLATION,
            team=TEAM,
            target="agent",
            id="worker_a",
            runtime="worker-host-1",
            agent_role="worker",
        ),
    )
    in_ans = await enforce_inbound_topology_on_agent(
        verified=verified_a,
        kind="task.answer",
        receiver_agent_id="worker_a",
        receiver_role="worker",
        thread_store=store_a,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert in_ans is not None
    assert in_ans.edge == "sideways"

    # Cross-type refused at Layer 2 under same_type_peers
    aud_c = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_c"}
    cross_dec = classify_outbound_publish(
        kind="task.question",
        sender_role="worker",
        sender_agent_id="worker_a",
        audience=aud_c,
        body={
            **valid_q,
            "peer_edge": {
                "topology": "same_type_peers",
                "root_task_id": "root-1",
                "sender_agent_type": w_type_a,
                "target_agent_type": other_type,
            },
        },
        thread_store=store_a,
        team_view_reader=roster,
        team_id=TEAM,
    )
    with pytest.raises(TopologyEdgeNotAllowedError, match="same_type_peers forbids cross-type"):
        enforce_outbound_topology(cross_dec, sender_id="worker_a", task_id="task-a")

    # Sideways budget question refused at Layer 2
    budget_dec = classify_outbound_publish(
        kind="task.question",
        sender_role="worker",
        sender_agent_id="worker_a",
        audience=aud_b,
        body={**valid_q, "purpose": {"type": "budget", "limit": "usd_5"}},
        thread_store=store_a,
        team_view_reader=roster,
        team_id=TEAM,
    )
    with pytest.raises(TopologyEdgeNotAllowedError, match="input or coordination"):
        enforce_outbound_topology(budget_dec, sender_id="worker_a", task_id="task-a")

    # Wrong root_task_id refused at Layer 3 (receiver has no record for root-other)
    wrong_root_q = {
        **valid_q,
        "peer_edge": {**valid_q["peer_edge"], "root_task_id": "root-other"},
    }
    _, verified_wrong_root = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.question",
        audience=aud_b,
        body=wrong_root_q,
        receiver=Receiver(
            installation=INSTALLATION,
            team=TEAM,
            target="agent",
            id="worker_b",
            runtime="worker-host-1",
            agent_role="worker",
        ),
    )
    with pytest.raises(DeliveryRefused) as exc_info:
        await enforce_inbound_topology_on_agent(
            verified=verified_wrong_root,
            kind="task.question",
            receiver_agent_id="worker_b",
            receiver_role="worker",
            thread_store=store_b,
            team_view_reader=roster,
            team_id=TEAM,
        )
    assert exc_info.value.reason == "edge_not_allowed"

    # Fixed rule: worker -> person remains refused at gateway even under peer topologies
    _, verified_person_q = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.question",
        audience={"installation": INSTALLATION, "team": TEAM, "target": "edge", "id": "web"},
        body={
            "question_id": "q-direct-person",
            "task_id": "task-a",
            "sequence": 1,
            "text": "Bypass lead?",
            "can_answer": "person",
            "purpose": {"type": "input", "allow_free_text": True},
        },
        receiver=Receiver(
            installation=INSTALLATION,
            team=TEAM,
            target="edge",
            id="web",
            runtime="gateway-1",
        ),
        receiver_scope="edge",
    )
    with pytest.raises(DeliveryRefused) as gw_exc:
        await enforce_inbound_topology_on_gateway(
            verified=verified_person_q,
            kind="task.question",
            team_view_tasks=roster,
        )
    assert gw_exc.value.reason == "edge_not_allowed"


@pytest.mark.asyncio
async def test_all_peers_allows_cross_type_peer_exchange_and_records_metadata_only_ledger_facts(
    tmp_path: Path,
) -> None:
    fixture = _build_trust_fixture()
    w_type_a = fixture["w_type_a"]
    other_type = "surveyor" if w_type_a != "surveyor" else "researcher"
    roster = _FakeTeamView(
        [
            _RosterEntry("lead_1", "lead", fixture["lead_type"]),
            _RosterEntry("worker_a", "worker", w_type_a),
            _RosterEntry("worker_b", "worker", other_type),
        ]
    )
    store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "all_peers.db"))
    _seed_thread(store, owner_agent_id="worker_a", task_id="task-a", root_task_id="root-2", topology="all_peers")
    _seed_thread(store, owner_agent_id="worker_b", task_id="task-b", root_task_id="root-2", topology="all_peers")

    store_a = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_a")
    store_b = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_b")

    cross_q = {
        "question_id": "q-all-peers-1",
        "task_id": "task-a",
        "sequence": 1,
        "text": "Please confirm survey row count for section 3.",
        "can_answer": "peer",
        "purpose": {"type": "input", "allow_free_text": True},
        "peer_edge": {
            "topology": "all_peers",
            "root_task_id": "root-2",
            "sender_agent_type": w_type_a,
            "target_agent_type": other_type,
        },
    }
    aud_b = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_b"}

    dec = classify_outbound_publish(
        kind="task.question",
        sender_role="worker",
        sender_agent_id="worker_a",
        audience=aud_b,
        body=cross_q,
        thread_store=store_a,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert dec.edge == "sideways"
    assert dec.validation_error is None
    enforce_outbound_topology(dec, sender_id="worker_a", task_id="task-a")

    _, verified = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.question",
        audience=aud_b,
        body=cross_q,
        receiver=Receiver(
            installation=INSTALLATION,
            team=TEAM,
            target="agent",
            id="worker_b",
            runtime="worker-host-1",
            agent_role="worker",
        ),
    )
    in_dec = await enforce_inbound_topology_on_agent(
        verified=verified,
        kind="task.question",
        receiver_agent_id="worker_b",
        receiver_role="worker",
        thread_store=store_b,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert in_dec is not None
    assert in_dec.topology == "all_peers"

    # PeerExchangeRecorder emits valid metadata-only colleague_exchange ledger.fact frames
    recorder = PeerExchangeRecorder(clock=lambda: NOW)
    rec, fact_asked = recorder.record_exchange(
        question_id="q-all-peers-1",
        root_task_id="root-2",
        task_id="task-a",
        asker="worker_a",
        answerer="worker_b",
        topology="all_peers",
        state="asked",
    )
    assert rec.state == "asked"
    adapter, _ = body_model("ledger.fact")
    adapter.validate_python(fact_asked)
    assert fact_asked["fact"] == {
        "type": "colleague_exchange",
        "question_id": "q-all-peers-1",
        "asker": "worker_a",
        "answerer": "worker_b",
        "state": "asked",
    }
    assert "question" not in fact_asked["fact"]
    assert "answer" not in fact_asked["fact"]

    rec2, fact_answered = recorder.record_exchange(
        question_id="q-all-peers-1",
        root_task_id="root-2",
        task_id="task-a",
        asker="worker_a",
        answerer="worker_b",
        topology="all_peers",
        state="answered",
    )
    assert rec2.state == "answered"
    adapter.validate_python(fact_answered)
    assert len(recorder.for_root_task("root-2")) == 1


def test_nested_delegation_limits_chain_and_escalation_rules() -> None:
    parent_limits = DelegationLimits(max_depth=3, max_children=4, allowed_agent_types=("researcher", "surveyor"))
    narrowed = narrow_delegation_limits(
        parent_limits,
        requested_max_depth=2,
        requested_max_children=2,
        requested_allowed_types=("surveyor",),
    )
    assert narrowed == DelegationLimits(max_depth=2, max_children=2, allowed_agent_types=("surveyor",))
    assert validate_child_limits(parent_limits, narrowed) is None

    # Widening checks fail closed
    assert validate_child_limits(parent_limits, DelegationLimits(max_depth=4, max_children=2, allowed_agent_types=("surveyor",))) is not None
    assert validate_child_limits(parent_limits, DelegationLimits(max_depth=2, max_children=5, allowed_agent_types=("surveyor",))) is not None
    assert validate_child_limits(parent_limits, DelegationLimits(max_depth=2, max_children=2, allowed_agent_types=None)) is not None
    assert validate_child_limits(parent_limits, DelegationLimits(max_depth=2, max_children=2, allowed_agent_types=("coder",))) is not None

    # Build a 2-level chain: lead_1 -> worker_a -> worker_b
    depth1_chain = extend_nested_chain(
        None,
        parent_task_id="root-nested",
        parent_agent_id="lead_1",
        parent_agent_type="team_lead",
        parent_agent_role="lead",
    )
    depth2_chain = extend_nested_chain(
        depth1_chain,
        parent_task_id="sub-a",
        parent_agent_id="worker_a",
        parent_agent_type="researcher",
        parent_agent_role="worker",
    )
    assert top_lead_from_nested_chain(depth2_chain) == "lead_1"

    work_ok = {
        "origin": "delegation",
        "root_task_id": "root-nested",
        "parent_task_id": "sub-a",
        "topology": "nested",
        "delegation_limits": {"max_depth": 2, "max_children": 2, "allowed_agent_types": ["surveyor"]},
        "nested_chain": depth2_chain,
    }
    assert (
        validate_nested_delegation(
            work_ok,
            task_id="sub-b",
            issuer_agent="worker_a",
            issuer_role="worker",
            target_kind="agent",
            target_id="worker_b",
            target_agent_type="surveyor",
            parent_limits=parent_limits,
            active_children_count=1,
        )
        is None
    )

    # Refusals: cycle, max_depth, max_children, disallowed_type
    assert (
        validate_nested_delegation(
            work_ok,
            task_id="sub-b",
            issuer_agent="worker_a",
            issuer_role="worker",
            target_kind="agent",
            target_id="lead_1",
            target_agent_type="team_lead",
        )
        is not None
    )
    assert (
        validate_nested_delegation(
            {**work_ok, "delegation_limits": {"max_depth": 1, "max_children": 2}},
            task_id="sub-b",
            issuer_agent="worker_a",
            issuer_role="worker",
            target_kind="agent",
            target_id="worker_b",
            target_agent_type="surveyor",
        )
        is not None
    )
    assert (
        validate_nested_delegation(
            work_ok,
            task_id="sub-b",
            issuer_agent="worker_a",
            issuer_role="worker",
            target_kind="agent",
            target_id="worker_b",
            target_agent_type="surveyor",
            active_children_count=2,
        )
        is not None
    )
    assert (
        validate_nested_delegation(
            work_ok,
            task_id="sub-b",
            issuer_agent="worker_a",
            issuer_role="worker",
            target_kind="agent",
            target_id="worker_b",
            target_agent_type="coder",
        )
        is not None
    )

    # Person-involving escalation detection
    assert needs_top_lead_escalation({"can_answer": "person", "purpose": {"type": "input"}}) is True
    assert needs_top_lead_escalation({"can_answer": "lead", "purpose": {"type": "budget", "limit": "x"}}) is True
    assert needs_top_lead_escalation({"can_answer": "lead", "purpose": {"type": "coordination"}}) is False

    # Strict integer parsing rejects booleans and floats in DelegationLimits.from_mapping
    assert DelegationLimits.from_mapping({"max_depth": True, "max_children": 2}) is None
    assert DelegationLimits.from_mapping({"max_depth": 2, "max_children": False}) is None
    assert DelegationLimits.from_mapping({"max_depth": 1.5, "max_children": 2}) is None

    # Narrower child delegation_limits.max_depth is enforced even when parent_limits allows deeper chains
    assert (
        validate_nested_delegation(
            {**work_ok, "delegation_limits": {"max_depth": 1, "max_children": 2, "allowed_agent_types": ["surveyor"]}},
            task_id="sub-b",
            issuer_agent="worker_a",
            issuer_role="worker",
            target_kind="agent",
            target_id="worker_b",
            target_agent_type="surveyor",
            parent_limits=parent_limits,
            active_children_count=0,
        )
        is not None
    )


@pytest.mark.asyncio
async def test_nested_layer2_layer3_and_team_custody_admission_and_refusals(tmp_path: Path) -> None:
    fixture = _build_trust_fixture()
    w_type_a = fixture["w_type_a"]
    w_type_b = "surveyor" if w_type_a != "surveyor" else "researcher"
    roster = _FakeTeamView(
        [
            _RosterEntry("lead_1", "lead", fixture["lead_type"]),
            _RosterEntry("worker_a", "worker", w_type_a),
            _RosterEntry("worker_b", "worker", w_type_b),
        ]
    )
    store = RuntimeStateStore(storage_settings=_sqlite_settings(tmp_path, "nested.db"))
    _seed_thread(
        store,
        owner_agent_id="worker_a",
        task_id="sub-a",
        root_task_id="root-n1",
        parent_task_id="root-n1",
        topology="nested",
    )
    store_a = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_a")
    store_b = ThreadRecordStore(store, team_id=TEAM, owner_agent_id="worker_b")

    chain = [
        {"task_id": "root-n1", "agent_id": "lead_1", "agent_type": fixture["lead_type"], "agent_role": "lead"},
        {"task_id": "sub-a", "agent_id": "worker_a", "agent_type": w_type_a, "agent_role": "worker"},
    ]
    nested_req_body = {
        "task_id": "sub-b",
        "target": {"kind": "agent", "id": "worker_b"},
        "instructions": "Collect pricing figures.",
        "work": {
            "origin": "delegation",
            "reply_to": {"target": "agent", "id": "worker_a"},
            "root_task_id": "root-n1",
            "parent_task_id": "sub-a",
            "topology": "nested",
            "delegation_limits": {"max_depth": 2, "max_children": 1, "allowed_agent_types": [w_type_b]},
            "nested_chain": chain,
        },
    }
    aud_b = {"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "worker_b"}

    # Layer 2 allows worker_a -> worker_b downward nested task.request
    dec = classify_outbound_publish(
        kind="task.request",
        sender_role="worker",
        sender_agent_id="worker_a",
        audience=aud_b,
        body=nested_req_body,
        thread_store=store_a,
        team_view_reader=roster,
        team_id=TEAM,
    )
    assert dec.edge == "down"
    assert dec.validation_error is None
    enforce_outbound_topology(dec, sender_id="worker_a", task_id="sub-b")

    # Layer 3 admits when team allows nested, and refuses when team is hub_and_spoke-only
    _, verified_req = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.request",
        audience=aud_b,
        body=nested_req_body,
        receiver=Receiver(
            installation=INSTALLATION,
            team=TEAM,
            target="agent",
            id="worker_b",
            runtime="worker-host-1",
            agent_role="worker",
        ),
    )
    in_dec = await enforce_inbound_topology_on_agent(
        verified=verified_req,
        kind="task.request",
        receiver_agent_id="worker_b",
        receiver_role="worker",
        thread_store=store_b,
        team_view_reader=roster,
        team_id=TEAM,
        allowed_topologies=("hub_and_spoke", "nested"),
    )
    assert in_dec is not None
    assert in_dec.edge == "down"
    assert in_dec.topology == "nested"

    with pytest.raises(DeliveryRefused) as hub_exc:
        await enforce_inbound_topology_on_agent(
            verified=verified_req,
            kind="task.request",
            receiver_agent_id="worker_b",
            receiver_role="worker",
            thread_store=store_b,
            team_view_reader=roster,
            team_id=TEAM,
            allowed_topologies=("hub_and_spoke",),
        )
    assert hub_exc.value.reason == "edge_not_allowed"

    # TeamCustodyService nested admission & enforcement
    class _StubTeamViewWriter:
        async def sync_record(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        async def publish_task(self, *_args: Any, **_kwargs: Any) -> None:
            return None

        async def delete_task(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    custody_settings = _sqlite_settings(tmp_path, "custody.db")
    custody_repo = TeamCustodyRepository(custody_settings)
    outbox_repo = Protocol1DurableOutboxRepository(custody_settings)
    ts_outbox = Protocol1DurableOutbox(
        outbox_repo,
        None,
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
    signed_lead, lead_copy = _sign_and_verify(
        fixture,
        identity=fixture["lead"],
        agent="lead_1",
        kind="task.request",
        audience=ts_aud,
        body={
            "task_id": "sub-a",
            "target": {"kind": "agent", "id": "worker_a"},
            "instructions": "Run research branch.",
            "work": {
                "origin": "delegation",
                "reply_to": {"target": "agent", "id": "lead_1"},
                "root_task_id": "root-n1",
                "parent_task_id": "root-n1",
                "topology": "nested",
                "delegation_limits": {"max_depth": 2, "max_children": 1, "allowed_agent_types": [w_type_b]},
                "nested_chain": [chain[0]],
            },
        },
        receiver=ts_recv,
        receiver_scope="team",
    )
    admission_a = ReplayAdmission.from_verified("team_services", lead_copy, now=NOW)
    assert (
        await svc.handle_task_request_copy(
            DurableDelivery(
                verified=lead_copy,
                admission=admission_a,
                message=None,
                stored_at=NOW,
                arrived_on=signed_lead.subject,
            )
        )
        == ReplayStatus.NEW
    )

    # Before worker_a claims sub-a, nested child copy is refused (parent unheld)
    signed_b, nested_copy = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.request",
        audience=ts_aud,
        body=nested_req_body,
        receiver=ts_recv,
        receiver_scope="team",
    )
    admission_b = ReplayAdmission.from_verified("team_services", nested_copy, now=NOW)
    with pytest.raises(DeliveryRefused) as unheld_exc:
        await svc.handle_task_request_copy(
            DurableDelivery(
                verified=nested_copy,
                admission=admission_b,
                message=None,
                stored_at=NOW,
                arrived_on=signed_b.subject,
            )
        )
    assert unheld_exc.value.reason == "edge_not_allowed"

    # Once worker_a holds claimed custody on sub-a, nested child sub-b is admitted
    signed_claim, claim_verified = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.claimed",
        audience=ts_aud,
        body={"task_id": "sub-a", "claim_id": "claim-sub-a-1", "recovered": False},
        receiver=ts_recv,
        receiver_scope="team",
    )
    assert (
        await svc.handle_task_claimed(
            DurableDelivery(
                verified=claim_verified,
                admission=ReplayAdmission.from_verified("team_services", claim_verified, now=NOW),
                message=None,
                stored_at=NOW,
                arrived_on=signed_claim.subject,
            )
        )
        == ReplayStatus.NEW
    )
    assert (
        await svc.handle_task_request_copy(
            DurableDelivery(
                verified=nested_copy,
                admission=admission_b,
                message=None,
                stored_at=NOW,
                arrived_on=signed_b.subject,
            )
        )
        == ReplayStatus.NEW
    )
    sub_b_row = custody_repo.get(TEAM, "sub-b")
    assert sub_b_row is not None
    assert sub_b_row.parent_task_id == "sub-a"
    assert sub_b_row.requester_id == "worker_a"

    # Second nested child sub-b2 exceeds max_children=1 and is refused!
    signed_b2, nested_copy_2 = _sign_and_verify(
        fixture,
        identity=fixture["worker_a"],
        agent="worker_a",
        kind="task.request",
        audience=ts_aud,
        body={**nested_req_body, "task_id": "sub-b2"},
        receiver=ts_recv,
        receiver_scope="team",
    )
    with pytest.raises(DeliveryRefused) as max_exc:
        await svc.handle_task_request_copy(
            DurableDelivery(
                verified=nested_copy_2,
                admission=ReplayAdmission.from_verified("team_services", nested_copy_2, now=NOW),
                message=None,
                stored_at=NOW,
                arrived_on=signed_b2.subject,
            )
        )
    assert max_exc.value.reason == "edge_not_allowed"
