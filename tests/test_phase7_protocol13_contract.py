"""Phase 7 Step 7.1 contract tests for Protocol 1.3 topology extensions."""

from __future__ import annotations

import json
from pathlib import Path
import yaml

import pytest

from custom_messages.wire import kinds
from custom_messages.wire.frame import FrameRefused
from tests import message_contract_support as fixtures

CONTRACT = Path(__file__).resolve().parents[1] / "contracts" / "messages" / "v1"


def test_protocol_13_promotes_phase7_topologies_to_active() -> None:
    major, minor = (int(part) for part in kinds.PROTOCOL.split(".", 1))
    assert (major, minor) >= (1, 3)
    topologies_doc = yaml.safe_load((CONTRACT / "team-topologies.yaml").read_text(encoding="utf-8"))
    topos = topologies_doc["topologies"]
    assert topos["hub_and_spoke"]["status"] == "default"
    for name in ("same_type_peers", "all_peers", "nested"):
        assert topos[name]["status"] == "active"
        assert name in kinds.TOPOLOGIES


def test_nested_task_request_example_validates_and_enforces_rules() -> None:
    frame = fixtures.example_frame("task.request", "nested")
    verified = fixtures.verify(json.dumps(frame).encode(), frame)
    assert verified.body is not None
    assert verified.body.work.topology == "nested"
    assert verified.body.work.delegation_limits.max_depth == 3
    assert len(verified.body.work.nested_chain) == 2

    # Duplicate allowed_agent_types refused.
    dup = json.loads(json.dumps(frame))
    dup["body"]["work"]["delegation_limits"]["allowed_agent_types"] = ["surveyor", "surveyor"]
    with pytest.raises(FrameRefused) as err:
        fixtures.verify(fixtures.resign(dup), dup)
    assert (err.value.code, err.value.at) == ("invalid_body", "/body/work/delegation_limits/allowed_agent_types")

    # Task id cycle refused.
    cycle = json.loads(json.dumps(frame))
    cycle["body"]["work"]["nested_chain"][1]["task_id"] = cycle["body"]["task_id"]
    with pytest.raises(FrameRefused) as err2:
        fixtures.verify(fixtures.resign(cycle), cycle)
    assert (err2.value.code, err2.value.at) == ("invalid_body", "/body/work/nested_chain/1/task_id")


def test_peer_question_and_answer_examples_validate_and_enforce_rules() -> None:
    q = fixtures.example_frame("task.question", "peer-same-type")
    vq = fixtures.verify(json.dumps(q).encode(), q)
    assert vq.body is not None
    assert vq.body.can_answer == "peer"
    assert vq.body.peer_edge.topology == "same_type_peers"

    # Duplicate finding_refs refused.
    dup_ref = json.loads(json.dumps(q))
    dup_ref["body"]["peer_edge"]["finding_refs"].append(dict(dup_ref["body"]["peer_edge"]["finding_refs"][0]))
    with pytest.raises(FrameRefused) as err:
        fixtures.verify(fixtures.resign(dup_ref), dup_ref)
    assert (err.value.code, err.value.at) == ("invalid_body", "/body/peer_edge/finding_refs")

    # peer_edge with can_answer='lead' refused.
    wrong_ca = json.loads(json.dumps(q))
    wrong_ca["body"]["can_answer"] = "lead"
    with pytest.raises(FrameRefused) as err2:
        fixtures.verify(fixtures.resign(wrong_ca), wrong_ca)
    assert (err2.value.code, err2.value.at) == ("invalid_body", "/body/can_answer")

    # Valid peer task.answer under all_peers (different agent types allowed).
    a = fixtures.example_frame("task.answer", "peer")
    va = fixtures.verify(json.dumps(a).encode(), a)
    assert va.body is not None
    assert va.body.peer_edge.topology == "all_peers"
    assert va.body.passed_on.from_ == "peer"

    # task.answer with same_type_peers mismatch refused.
    bad_a = json.loads(json.dumps(a))
    bad_a["body"]["peer_edge"]["topology"] = "same_type_peers"
    with pytest.raises(FrameRefused) as err3:
        fixtures.verify(fixtures.resign(bad_a), bad_a)
    assert (err3.value.code, err3.value.at) == ("invalid_body", "/body/peer_edge/target_agent_type")
