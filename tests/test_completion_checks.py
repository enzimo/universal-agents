"""Unit, wire contract, delegation intake, snapshot, and handback tests for completion checks (Protocol 1.9)."""

from __future__ import annotations

import asyncio
from copy import deepcopy
import json
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from access_control import ownership as ownership_mod
from custom_agents.protocol1_delegation import (
    build_delegated_task_request_body,
    decode_task_result_body_to_envelope,
)
from custom_agents.protocol1_work import build_task_result_body, decode_task_request_envelope
from custom_agents.runtime_snapshot_codec import capture_task, restore_snapshot_state, SnapshotSource
from custom_agents.structured_llm_messages import (
    CompatibleModelAgentTurnDecision,
    CompatibleWorkerTurnDecision,
    DelegateTaskAction,
    FireworksModelAgentTurnDecision,
    ModelAgentTurnDecision,
    ModelWorkerTurnDecision,
    StructuredTaskPayload,
)
from custom_agents.task_manager import TaskManager
from custom_agents.turn_action_outbox_runtime import (
    _comms_message_from_turn_action,
    _validate_manager_mediated_worker_delegation,
)
from custom_messages.contracts.completion_checks_v1 import (
    CHECK_KIND_FILE_NONEMPTY,
    CHECK_KIND_JSON_FILE,
    COMPLETION_CHECKS_FORWARD_RESULT_CONFLICT,
    MAX_COMPLETION_CHECKS,
    OUTCOME_FAILED,
    OUTCOME_NOT_CHECKED,
    OUTCOME_PASSED,
    CompletionCheckOutcomeV1,
    CompletionCheckValidationError,
    FileNonemptyCheckV1,
    JsonFileCheckV1,
    UnsupportedCompletionCheckV1,
    decode_completion_checks_from_wire,
    encode_completion_checks,
    make_completion_check_outcome,
    outcome_from_mapping,
    validate_lead_completion_checks,
)
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handback_v1 import (
    HANDBACK_DELEGATION_ONLY_FIELDS,
    HANDBACK_REQUEST_FIELDS,
    HandedBackTaskV1,
    WorkerHandbackRecord,
    WorkerLeaseLossEvidenceV1,
)
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire import kinds, spec as wire_spec
from custom_messages.wire.frame import FrameRefused, wire_dump, wire_optional
from storage.task_records import TaskInfo
from tests import message_contract_support as mc_fixtures


def test_validate_lead_completion_checks_accepts_supported_kinds_and_omits_none() -> None:
    assert validate_lead_completion_checks(None) is None

    checks = validate_lead_completion_checks(
        [
            {"id": "report_written", "kind": "file_nonempty", "path": " reports/summary.md "},
            {
                "id": "metrics_json",
                "kind": "json_file",
                "path": "reports/metrics.json",
                "required_keys": ["total", "categories"],
            },
            {"id": "any_json", "kind": "json_file", "path": "reports/raw.json"},
        ]
    )
    assert checks is not None
    assert len(checks) == 3
    assert checks[0] == FileNonemptyCheckV1(id="report_written", path="reports/summary.md")
    assert checks[1] == JsonFileCheckV1(
        id="metrics_json", path="reports/metrics.json", required_keys=("total", "categories")
    )
    assert checks[2] == JsonFileCheckV1(id="any_json", path="reports/raw.json")

    encoded = encode_completion_checks(checks)
    assert encoded == [
        {"id": "report_written", "kind": "file_nonempty", "path": "reports/summary.md"},
        {
            "id": "metrics_json",
            "kind": "json_file",
            "path": "reports/metrics.json",
            "required_keys": ["total", "categories"],
        },
        {"id": "any_json", "kind": "json_file", "path": "reports/raw.json"},
    ]
    assert "required_keys" not in encoded[2]
    assert decode_completion_checks_from_wire(encoded) == list(checks)
    assert encode_completion_checks(
        [UnsupportedCompletionCheckV1(id="future", kind="regex_match", reason="Not supported.")]
    ) == [{"id": "future", "kind": "regex_match"}]


@pytest.mark.parametrize(
    ("raw", "expected_fragment"),
    [
        ("not-a-list", "list of check objects"),
        ([], "non-empty list of check objects"),
        (
            [{"id": f"c{i}", "kind": "file_nonempty", "path": f"f{i}.txt"} for i in range(MAX_COMPLETION_CHECKS + 1)],
            f"At most {MAX_COMPLETION_CHECKS}",
        ),
        (
            [
                {"id": "dup", "kind": "file_nonempty", "path": "a.txt"},
                {"id": "dup", "kind": "file_nonempty", "path": "b.txt"},
            ],
            "Duplicate completion check id 'dup'",
        ),
        ([{"id": "-bad", "kind": "file_nonempty", "path": "a.txt"}], "pattern"),
        ([{"id": "c1", "kind": "regex_match", "path": "a.txt"}], "Unsupported completion check kind"),
        ([{"id": "c1", "kind": "command_passed", "path": "a.txt"}], "Unsupported completion check kind"),
        ([{"id": "c1", "kind": "file_nonempty", "path": "   "}], "path"),
        ([{"id": "c1", "kind": "file_nonempty", "path": "a\nb.txt"}], "control characters"),
        (
            [{"id": "c1", "kind": "file_nonempty", "path": "a.txt", "required_keys": ["k"]}],
            "Extra inputs are not permitted",
        ),
        (
            [{"id": "c1", "kind": "json_file", "path": "a.json", "required_keys": ["k", "k"]}],
            "duplicate required_keys",
        ),
        (
            [{"id": "c1", "kind": "json_file", "path": "a.json", "required_keys": [""]}],
            "non-empty string",
        ),
    ],
)
def test_validate_lead_completion_checks_refuses_invalid_inputs_with_actionable_reasons(
    raw: object, expected_fragment: str
) -> None:
    with pytest.raises(CompletionCheckValidationError, match=expected_fragment):
        validate_lead_completion_checks(raw)


def test_completion_check_outcome_contract_and_wire_helpers() -> None:
    passed = make_completion_check_outcome("c1", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED)
    failed = make_completion_check_outcome("c2", CHECK_KIND_JSON_FILE, OUTCOME_FAILED, reason="Invalid JSON.")
    not_checked = make_completion_check_outcome(
        "c3",
        CHECK_KIND_FILE_NONEMPTY,
        OUTCOME_NOT_CHECKED,
        reason="  " + ("x" * 600),
    )
    assert passed.reason is None
    assert failed.reason == "Invalid JSON."
    assert not_checked.reason is not None and len(not_checked.reason) == 500

    with pytest.raises(ValidationError):
        CompletionCheckOutcomeV1(id="c2", kind=CHECK_KIND_JSON_FILE, outcome=OUTCOME_FAILED)

    with pytest.raises(ValidationError):
        CompletionCheckOutcomeV1(id="c3", kind=CHECK_KIND_FILE_NONEMPTY, outcome=OUTCOME_NOT_CHECKED)

    encoded = [o.model_dump(mode="json", exclude_none=True) for o in (passed, failed, not_checked)]
    assert [outcome_from_mapping(item) for item in encoded] == [passed, failed, not_checked]

    # Missing, blank, or control-char reasons from another implementation decode safely without raising.
    decoded_repaired = [
        outcome_from_mapping(item)
        for item in (
            {"id": "c1", "kind": "file_nonempty", "outcome": "not_checked"},
            {"id": "c2", "kind": "file_nonempty", "outcome": "failed"},
            {"id": "c3", "kind": "file_nonempty", "outcome": "failed", "reason": "   "},
            {"id": "c4", "kind": "json_file", "outcome": "failed", "reason": "Bad\x1b[31m\nJSON"},
        )
    ]
    assert decoded_repaired[0].reason == "No reason reported."
    assert decoded_repaired[1].reason == "No reason reported."
    assert decoded_repaired[2].reason == "No reason reported."
    assert decoded_repaired[3].reason == "Bad [31m JSON"


def test_protocol_19_task_request_and_result_verify_and_round_trip_completion_checks() -> None:
    assert kinds.PROTOCOL == "1.9"

    req_frame = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    verified_req = mc_fixtures.verify(mc_fixtures.resign(req_frame), req_frame)
    raw_req_checks = wire_optional(verified_req.body.completion_checks)
    assert raw_req_checks is not None
    decoded_checks = decode_completion_checks_from_wire([wire_dump(c) for c in raw_req_checks])
    assert decoded_checks == [
        FileNonemptyCheckV1(id="report_written", path="reports/summary.md"),
        JsonFileCheckV1(id="metrics_json", path="reports/metrics.json", required_keys=("total", "categories")),
        FileNonemptyCheckV1(id="extra_notes", path="reports/notes.md"),
    ]

    res_frame = mc_fixtures.example_frame("task.result", "partial-with-completion-checks")
    verified_res = mc_fixtures.verify(mc_fixtures.resign(res_frame), res_frame)
    raw_res_outcomes = wire_optional(verified_res.body.completion_checks)
    assert raw_res_outcomes is not None
    decoded_outcomes = tuple(outcome_from_mapping(wire_dump(o)) for o in raw_res_outcomes)
    assert decoded_outcomes == (
        CompletionCheckOutcomeV1(id="report_written", kind="file_nonempty", outcome="passed"),
        CompletionCheckOutcomeV1(
            id="metrics_json",
            kind="json_file",
            outcome="failed",
            reason="Missing required top-level key: categories.",
        ),
        CompletionCheckOutcomeV1(
            id="extra_notes",
            kind="file_nonempty",
            outcome="not_checked",
            reason="Worker does not have access to check this file.",
        ),
    )


@pytest.mark.parametrize("origin", ["person_request", "schedule_run", "system_work", "other_team", "outside_agent"])
def test_protocol_19_forbids_completion_checks_on_every_non_delegation_origin(origin: str) -> None:
    req = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    if origin == "person_request":
        req = mc_fixtures.example_frame("task.request", "for-person")
        req["body"]["completion_checks"] = [{"id": "c1", "kind": "file_nonempty", "path": "reports/summary.md"}]
    elif origin == "schedule_run":
        req = mc_fixtures.example_frame("task.request", "scheduled-run")
        req["body"]["completion_checks"] = [{"id": "c1", "kind": "file_nonempty", "path": "reports/summary.md"}]
    else:
        req["body"]["work"]["origin"] = origin
        if origin == "system_work":
            req["body"]["work"].pop("parent_task_id", None)
    with pytest.raises(FrameRefused) as exc_info:
        mc_fixtures.verify(mc_fixtures.resign(req), req)
    assert (exc_info.value.code, exc_info.value.at) == ("invalid_body", "/body/completion_checks")


def test_protocol_19_refuses_duplicate_completion_check_ids() -> None:
    dup_req = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    dup_req["body"]["completion_checks"][1]["id"] = dup_req["body"]["completion_checks"][0]["id"]
    with pytest.raises(FrameRefused) as exc_dup_req:
        mc_fixtures.verify(mc_fixtures.resign(dup_req), dup_req)
    assert (exc_dup_req.value.code, exc_dup_req.value.at) == ("invalid_body", "/body/completion_checks")

    dup_res = mc_fixtures.example_frame("task.result", "partial-with-completion-checks")
    dup_res["body"]["completion_checks"][1]["id"] = dup_res["body"]["completion_checks"][0]["id"]
    with pytest.raises(FrameRefused) as exc_dup_res:
        mc_fixtures.verify(mc_fixtures.resign(dup_res), dup_res)
    assert (exc_dup_res.value.code, exc_dup_res.value.at) == ("invalid_body", "/body/completion_checks")


def test_mixed_version_110_unknown_kind_and_fields_admitted_on_19_worker_and_lead() -> None:
    req_110 = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    req_110["protocol"] = "1.10"
    req_110["body"]["completion_checks"] = [
        {"id": "future_regex", "kind": "regex_match", "path": "reports/summary.md", "pattern": "^OK$"},
        {"id": "report_written", "kind": "file_nonempty", "path": "reports/summary.md"},
    ]
    verified_req = mc_fixtures.verify(mc_fixtures.resign(req_110), req_110)
    raw_110_checks = wire_optional(verified_req.body.completion_checks)
    assert raw_110_checks is not None
    decoded = decode_completion_checks_from_wire([wire_dump(c) for c in raw_110_checks])
    assert len(decoded) == 2
    assert isinstance(decoded[0], UnsupportedCompletionCheckV1)
    assert decoded[0].id == "future_regex"
    assert decoded[0].kind == "regex_match"
    assert "does not support check kind 'regex_match'" in decoded[0].reason
    assert decoded[1] == FileNonemptyCheckV1(id="report_written", path="reports/summary.md")

    res_110 = mc_fixtures.example_frame("task.result", "partial-with-completion-checks")
    res_110["protocol"] = "1.10"
    res_110["body"]["completion_checks"][0]["duration_ms"] = 42
    verified_res = mc_fixtures.verify(mc_fixtures.resign(res_110), res_110)
    raw_110_outcomes = wire_optional(verified_res.body.completion_checks)
    assert raw_110_outcomes is not None
    outcomes = [outcome_from_mapping(wire_dump(o)) for o in raw_110_outcomes]
    assert outcomes[0] == CompletionCheckOutcomeV1(id="report_written", kind="file_nonempty", outcome="passed")


def test_mixed_version_18_and_19_interoperate_in_both_directions() -> None:
    req_18 = mc_fixtures.example_frame("task.request", "delegation")
    req_18["protocol"] = "1.8"
    verified_req_18 = mc_fixtures.verify(mc_fixtures.resign(req_18), req_18)
    assert wire_optional(verified_req_18.body.completion_checks) is None

    res_18 = mc_fixtures.example_frame("task.result", "completed")
    res_18["protocol"] = "1.8"
    verified_res_18 = mc_fixtures.verify(mc_fixtures.resign(res_18), res_18)
    assert wire_optional(verified_res_18.body.completion_checks) is None

    req_19 = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    assert wire_spec.newer_minor(req_19, "1.8") is True
    req_18_shape = deepcopy(kinds.KINDS["task.request"].body_shape)
    req_18_shape["properties"].pop("completion_checks", None)
    pruned_req_body = wire_spec.prune(req_19["body"], req_18_shape)
    assert "completion_checks" not in pruned_req_body
    assert pruned_req_body["task_id"] == req_19["body"]["task_id"]

    res_19 = mc_fixtures.example_frame("task.result", "partial-with-completion-checks")
    assert wire_spec.newer_minor(res_19, "1.8") is True
    res_18_shape = deepcopy(kinds.KINDS["task.result"].body_shape)
    res_18_shape["properties"].pop("completion_checks", None)
    pruned_res_body = wire_spec.prune(res_19["body"], res_18_shape)
    assert "completion_checks" not in pruned_res_body
    assert pruned_res_body["task_id"] == res_19["body"]["task_id"]
    assert json.loads(json.dumps(pruned_res_body))["outcome"]["state"] == "partial"


@pytest.mark.parametrize(
    "model_cls",
    [ModelAgentTurnDecision, FireworksModelAgentTurnDecision, CompatibleModelAgentTurnDecision],
)
def test_lead_turn_decision_accepts_valid_checks_and_refuses_invalid_or_forward_result(model_cls: type) -> None:
    valid_payload = {
        "selected_message_type": "AgentTurnDecision",
        "actions": [
            {
                "action_type": "delegate_task",
                "task": {"problem_statement": "Write summary report."},
                "target_named_agent_type": "CodeWritingAgent",
                "completion_checks": [
                    {"id": "report", "kind": "file_nonempty", "path": "reports/summary.md"},
                    {"id": "metrics", "kind": "json_file", "path": "reports/metrics.json", "required_keys": ["total"]},
                ],
            }
        ],
    }
    decision = model_cls.model_validate(valid_payload).to_runtime_decision()
    action = decision.actions[0]
    assert isinstance(action, DelegateTaskAction)
    assert action.completion_checks == [
        FileNonemptyCheckV1(id="report", path="reports/summary.md"),
        JsonFileCheckV1(id="metrics", path="reports/metrics.json", required_keys=("total",)),
    ]

    # Cannot combine completion_checks with forward_result_to_person.
    conflict_payload = deepcopy(valid_payload)
    conflict_payload["actions"][0]["decisions_ahead"] = ["forward_result_to_person"]
    with pytest.raises(ValidationError, match="Cannot combine completion_checks with forward_result_to_person"):
        model_cls.model_validate(conflict_payload)

    # Invalid check is refused when delegating with an actionable reason.
    bad_payload = deepcopy(valid_payload)
    bad_payload["actions"][0]["completion_checks"] = [
        {"id": "bad_kind", "kind": "command_passed", "path": "reports/summary.md"}
    ]
    with pytest.raises(ValidationError, match="Unsupported completion check kind"):
        model_cls.model_validate(bad_payload)


def test_worker_turn_decision_forbids_completion_checks_and_outbox_intake_preserves_them() -> None:
    for worker_cls in (ModelWorkerTurnDecision, CompatibleWorkerTurnDecision):
        assert "completion_checks" not in json.dumps(worker_cls.model_json_schema())
        with pytest.raises(ValidationError):
            worker_cls.model_validate(
                {
                    "selected_message_type": "AgentTurnDecision",
                    "actions": [
                        {
                            "action_type": "delegate_task",
                            "task": {"problem_statement": "Escalate."},
                            "target_named_agent_type": "TeamArchitect",
                            "completion_checks": [{"id": "c1", "kind": "file_nonempty", "path": "a.txt"}],
                        }
                    ],
                }
            )

    action_with_checks = DelegateTaskAction(
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Build report."),
        target_named_agent_type="CodeWritingAgent",
        completion_checks=[FileNonemptyCheckV1(id="c1", path="out.md")],
    )
    worker_stub = SimpleNamespace(id="worker_1", named_agent_type="CodeWritingAgent")
    with pytest.raises(RuntimeError, match="Only TeamArchitect"):
        _validate_manager_mediated_worker_delegation(worker_stub, action_with_checks)

    lead_stub = SimpleNamespace(id="lead_1", named_agent_type="TeamArchitect", logger=SimpleNamespace(info=lambda *a, **k: None))
    comms = _comms_message_from_turn_action(lead_stub, action_with_checks)
    assert comms is not None and isinstance(comms.msg_content, Task)
    assert comms.msg_content.completion_checks == [FileNonemptyCheckV1(id="c1", path="out.md")]

    # Delegation without checks keeps completion_checks=None.
    plain_action = DelegateTaskAction(
        task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Build report."),
        target_named_agent_type="CodeWritingAgent",
    )
    plain_comms = _comms_message_from_turn_action(lead_stub, plain_action)
    assert plain_comms is not None and isinstance(plain_comms.msg_content, Task)
    assert plain_comms.msg_content.completion_checks is None

    # Runtime DelegateTaskAction also forbids combining checks with forward_result_to_person.
    with pytest.raises(ValidationError, match=COMPLETION_CHECKS_FORWARD_RESULT_CONFLICT):
        DelegateTaskAction(
            task=StructuredTaskPayload(task_type=MessageMetaType.REQUEST, problem_statement="Build report."),
            target_named_agent_type="CodeWritingAgent",
            decisions_ahead=[{"decision_id": "dec_1", "kind": "forward_result_to_person"}],
            completion_checks=[FileNonemptyCheckV1(id="c1", path="out.md")],
        )


def test_wire_request_and_result_envelope_codecs_with_and_without_completion_checks() -> None:
    checks = (FileNonemptyCheckV1(id="c1", path="out.md"),)
    req_body = build_delegated_task_request_body(
        task_id="sub_1",
        target_kind="pool",
        target_id="CodeWritingAgent",
        instructions="Write out.md",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
        origin="delegation",
        completion_checks=checks,
    )
    assert req_body["completion_checks"] == [{"id": "c1", "kind": "file_nonempty", "path": "out.md"}]

    plain_body = build_delegated_task_request_body(
        task_id="sub_2",
        target_kind="pool",
        target_id="CodeWritingAgent",
        instructions="No checks",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead_1",
        origin="delegation",
    )
    assert "completion_checks" not in plain_body

    with pytest.raises(ValueError, match="origin 'delegation'"):
        build_delegated_task_request_body(
            task_id="sched_1",
            target_kind="pool",
            target_id="CodeWritingAgent",
            instructions="Scheduled",
            root_task_id="sched_1",
            reply_target="agent",
            reply_id="lead_1",
            origin="schedule_run",
            completion_checks=checks,
        )

    # Decode task.request with and without completion_checks via decode_task_request_envelope.
    with_checks_frame = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    verified_with = mc_fixtures.verify(mc_fixtures.resign(with_checks_frame), with_checks_frame)
    decoded_with = decode_task_request_envelope(verified_with, receiver_agent_id="worker_1")
    assert decoded_with.envelope.msg_content.completion_checks == [
        FileNonemptyCheckV1(id="report_written", path="reports/summary.md"),
        JsonFileCheckV1(id="metrics_json", path="reports/metrics.json", required_keys=("total", "categories")),
        FileNonemptyCheckV1(id="extra_notes", path="reports/notes.md"),
    ]

    without_checks_frame = mc_fixtures.example_frame("task.request", "delegation")
    verified_without = mc_fixtures.verify(mc_fixtures.resign(without_checks_frame), without_checks_frame)
    decoded_without = decode_task_request_envelope(verified_without, receiver_agent_id="worker_1")
    assert decoded_without.envelope.msg_content.completion_checks is None

    # Encode & decode task.result with and without completion_checks.
    outcomes = [
        make_completion_check_outcome("c1", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
        make_completion_check_outcome("c2", CHECK_KIND_JSON_FILE, OUTCOME_FAILED, reason="Invalid JSON."),
    ]
    res_task = Task(
        task_id="sub_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.RESPONSE,
        task_state=[(ProgressState.PARTIAL, "2026-10-22T04:30:00.000Z")],
        answer="Partial answer.",
        completion_check_outcomes=outcomes,
    )
    res_body = build_task_result_body(
        task=res_task,
        delivery_ref=None,
        require_delivery_ref=False,
        missing="Check c2 failed.",
    )
    assert res_body["completion_checks"] == [
        {"id": "c1", "kind": "file_nonempty", "outcome": "passed"},
        {"id": "c2", "kind": "json_file", "outcome": "failed", "reason": "Invalid JSON."},
    ]

    plain_res_body = build_task_result_body(
        task=res_task.model_copy(update={"completion_check_outcomes": None}),
        delivery_ref=None,
        require_delivery_ref=False,
        missing="Partial.",
    )
    assert "completion_checks" not in plain_res_body

    res_frame_with = mc_fixtures.example_frame("task.result", "partial-with-completion-checks")
    verified_res_with = mc_fixtures.verify(mc_fixtures.resign(res_frame_with), res_frame_with)
    decoded_res_with = decode_task_result_body_to_envelope(
        verified_res_with.body,
        message_id=verified_res_with.frame.message_id,
        idempotency_key=verified_res_with.frame.idempotency_key,
        sender_agent_id="worker_1",
        sender_runtime_id="host_1",
        receiver_agent_id="lead_1",
        issued_at=verified_res_with.frame.issued_at,
    )
    assert len(decoded_res_with.completion_check_outcomes) == 3
    assert decoded_res_with.envelope.msg_content.completion_check_outcomes == list(
        decoded_res_with.completion_check_outcomes
    )

    res_frame_without = mc_fixtures.example_frame("task.result", "completed")
    verified_res_without = mc_fixtures.verify(mc_fixtures.resign(res_frame_without), res_frame_without)
    decoded_res_without = decode_task_result_body_to_envelope(
        verified_res_without.body,
        message_id=verified_res_without.frame.message_id,
        idempotency_key=verified_res_without.frame.idempotency_key,
        sender_agent_id="worker_1",
        sender_runtime_id="host_1",
        receiver_agent_id="lead_1",
        issued_at=verified_res_without.frame.issued_at,
    )
    assert decoded_res_without.completion_check_outcomes == ()
    assert decoded_res_without.envelope.msg_content.completion_check_outcomes is None


def test_handback_and_snapshot_preserve_completion_checks_for_next_worker() -> None:
    """Hand-backs and runtime snapshots carry completion_checks so a replacement worker sees and answers them."""
    assert "completion_checks" in HANDBACK_DELEGATION_ONLY_FIELDS
    assert "completion_checks" in HANDBACK_REQUEST_FIELDS
    assert "completion_checks" not in ownership_mod._ALLOWED_REQUEST_FIELDS

    header = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature="")
    meta = MessageMeta(from_agent_name="Lead")
    checks = [
        FileNonemptyCheckV1(id="report", path="reports/summary.md"),
        UnsupportedCompletionCheckV1(
            id="future", kind="future_check", reason="This worker does not support check kind 'future_check'."
        ),
    ]
    task = Task(
        task_id="sub_hb_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Write report.",
        completion_checks=checks,
    )

    # Snapshot round-trip preserves checks (including UnsupportedCompletionCheckV1.reason).
    snap = RuntimeSnapshotV3(
        schema_version=3,
        tasks=[capture_task(TaskInfo(task, header, meta, owner_person_id=None))],
    )
    restored = restore_snapshot_state(
        [SnapshotSource(owner_agent_id="worker_1", updated_at=None, snapshot=snap)],
        cancelled=set(),
        plans_enabled=False,
        objectives_enabled=False,
        logger=SimpleNamespace(warning=lambda *a, **k: None, debug=lambda *a, **k: None),
    )
    assert restored.task_state.tasks["sub_hb_1"].task.completion_checks == checks

    # Handback record preserves completion_checks verbatim.
    hb_record = WorkerHandbackRecord(
        handback_id="hb_1",
        team_id="team",
        worker_agent_id="worker_1",
        worker_named_agent_type="CodeWritingAgent",
        handed_back=HandedBackTaskV1(
            task_id="sub_hb_1",
            task=task,
            header=header,
            meta=meta,
            prior_state=ProgressState.IN_PROGRESS,
            disposition="interrupted",
        ),
        evidence=WorkerLeaseLossEvidenceV1(
            launch_id="launch_1",
            lease_expires_at_utc="2027-01-01T00:00:00+00:00",
            lease_lost_at_utc="2027-01-01T00:00:01+00:00",
            reason="launch_lease_lost",
        ),
    )
    reloaded = WorkerHandbackRecord.model_validate_json(hb_record.model_dump_json())
    assert reloaded.handed_back.task.completion_checks == checks


def test_task_completion_checks_omitted_from_schema_and_dropped_on_schedule() -> None:
    """Saved Task preserves checks/outcomes while omitting them from JSON schema; ScheduledMessage drops both."""
    schema_props = Task.model_json_schema().get("properties", {})
    assert "completion_checks" not in schema_props
    assert "completion_check_outcomes" not in schema_props

    plain = Task(task_id="t_plain", task_type=MessageMetaType.REQUEST, problem_statement="Hi")
    plain_json = json.loads(plain.model_dump_json())
    assert "completion_checks" not in plain_json
    assert "completion_check_outcomes" not in plain_json

    checked = Task(
        task_id="t_checked",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Hi",
        completion_checks=[FileNonemptyCheckV1(id="c1", path="out.md")],
        completion_check_outcomes=[make_completion_check_outcome("c1", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED)],
    )
    roundtripped = Task.model_validate_json(checked.model_dump_json())
    assert roundtripped.completion_checks == checked.completion_checks
    assert roundtripped.completion_check_outcomes == checked.completion_check_outcomes

    sched = ScheduledMessage(
        schedule_id="sched_1",
        target_agent_id="worker_1",
        payload=checked,
        interval_ms=60_000,
    )
    assert sched.payload.completion_checks is None
    assert sched.payload.completion_check_outcomes is None


def test_delegate_task_action_reaches_published_wire_frame_and_skips_non_delegation_origin(tmp_path, caplog) -> None:
    """DelegateTaskAction -> _comms_message_from_turn_action -> send_delegated_task_request publishes checks."""
    from custom_agents.protocol1_work import create_agent_protocol1_work_bridge
    from custom_transport.protocol1.authority_tokens import root_task_token
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
    from storage.protocol1_replay_ledger import Protocol1ReplayLedger, ReplayStatus
    from tests.test_step7a_custody_runtime_and_bridge import NOW, TEAM, _FakeClock, _FakeJetStream, _build_identities

    clock = _FakeClock(NOW)
    env = _build_identities(tmp_path / "trust", clock)
    gw_id = env["gw"]
    lead_id = env["lead"]
    lead_agent = env["lead_agent"]
    worker_type = env["worker_agent_type"]

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "wire.db")))
    lead_js = _FakeJetStream()
    lead_bridge = create_agent_protocol1_work_bridge(
        team_id=TEAM,
        agent_id=lead_agent,
        agent_role="lead",
        outbox_repository=Protocol1DurableOutboxRepository(storage),
        replay_ledger=Protocol1ReplayLedger(storage, receiver_scope=f"lead:{TEAM}"),
        js=lead_js,
        owner_scope=f"host:{TEAM}:lead-host-1",
        identity_provider=lambda: lead_id,
        on_task_request=lambda _d, _a: asyncio.sleep(0, result=ReplayStatus.NEW),
        clock=clock,
    )

    decision = ModelAgentTurnDecision.model_validate(
        {
            "selected_message_type": "AgentTurnDecision",
            "actions": [
                {
                    "action_type": "delegate_task",
                    "target_named_agent_type": worker_type,
                    "task": {"problem_statement": "Produce summary.json."},
                    "completion_checks": [
                        {"id": "out", "kind": "file_nonempty", "path": "summary.json"},
                    ],
                }
            ],
        }
    ).to_runtime_decision()
    action = decision.actions[0]
    assert isinstance(action, DelegateTaskAction)
    lead_stub = SimpleNamespace(
        id=lead_agent,
        name="TeamLead",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        logger=SimpleNamespace(warning=lambda *a, **k: None),
        task_manager=SimpleNamespace(get_task_info=lambda _tid: None),
        runtime_housekeeping=SimpleNamespace(agent_id_by_name={}),
    )
    comms = _comms_message_from_turn_action(lead_stub, action)
    assert comms is not None and isinstance(comms.msg_content, Task)
    subtask = comms.msg_content.model_copy(update={"parent_task_id": "task_root_wire"})

    root_auth = root_task_token(
        gw_id,
        team=TEAM,
        person_ref="p-alice11111111111111111",
        root_task_id="task_root_wire",
        request_id="req_root_wire",
        issued=clock.now,
    )
    pub = asyncio.run(
        lead_bridge.send_delegated_task_request(
            task=subtask,
            target_kind="pool",
            target_id=worker_type,
            root_task_id="task_root_wire",
            authority=root_auth,
            conversation_id="conv_wire",
        )
    )
    assert pub.published is True
    assert len(lead_js.published) == 2
    copy_json = json.loads(lead_js.published[0][1].decode("utf-8"))
    prim_json = json.loads(lead_js.published[1][1].decode("utf-8"))
    expected_wire_checks = [{"id": "out", "kind": "file_nonempty", "path": "summary.json"}]
    assert copy_json["body"]["completion_checks"] == expected_wire_checks
    assert prim_json["body"]["completion_checks"] == expected_wire_checks

    # Non-delegation origin (e.g. system_work without authority) sends without checks and logs a warning.
    lead_js.published.clear()
    subtask_sys = subtask.model_copy(update={"task_id": "sub_sys_wire"})
    with caplog.at_level("WARNING"):
        pub_sys = asyncio.run(
            lead_bridge.send_delegated_task_request(
                task=subtask_sys,
                target_kind="pool",
                target_id=worker_type,
                root_task_id="task_root_wire",
                origin="system_work",
                authority=None,
                conversation_id="conv_wire",
            )
        )
    assert pub_sys.published is True
    prim_sys_json = json.loads(lead_js.published[1][1].decode("utf-8"))
    assert "completion_checks" not in prim_sys_json["body"]
    assert any(
        "completion_checks_omitted_non_delegation_origin" in rec.message
        and "sub_sys_wire" in rec.message
        and "system_work" in rec.message
        for rec in caplog.records
    )


def test_file_checks_evaluator_file_nonempty_json_file_limits_security_and_logging(
    tmp_path, monkeypatch, caplog
) -> None:
    """file_nonempty and json_file go through file_access with relative paths, size/time limits, and safe logs."""
    import time
    from custom_agents.completion_checks_evaluator import evaluate_completion_checks
    from custom_tools import file_access as fa_mod
    from tests.broker_access_support import forget_task_context_keys, use_broker_authority_verifier
    from tests.task_work_support import set_agent_ref
    from tests.test_workspace_scope_policy import task_agent
    from ua_kernel.instance_layout import InstanceLayout

    forget_task_context_keys()
    use_broker_authority_verifier()
    try:
        layout = InstanceLayout.at(tmp_path / "inst")
        layout.ensure_directories()
        layout.person_dir("alice").mkdir(parents=True, exist_ok=True)
        layout.person_dir("bob").mkdir(parents=True, exist_ok=True)
        layout.soul_path.write_text("SECRET_SOUL_CONTENT", encoding="utf-8")
        (layout.person_dir("bob") / "secret.json").write_text('{"secret":"BOB_SECRET"}', encoding="utf-8")

        agent = task_agent(layout, "alice")
        set_agent_ref(agent)
        alice_dir = layout.person_dir("alice")
        (alice_dir / "reports").mkdir(parents=True, exist_ok=True)
        (alice_dir / "reports" / "ok.txt").write_text("SECRET_FILE_BODY_SHOULD_NOT_LOG", encoding="utf-8")
        (alice_dir / "reports" / "empty.txt").write_text("", encoding="utf-8")
        (alice_dir / "reports" / "dir_not_file").mkdir()
        (alice_dir / "reports" / "good.json").write_text('{"status":"ok","count":3,"extra":true}', encoding="utf-8")
        (alice_dir / "reports" / "missing_key.json").write_text('{"status":"ok"}', encoding="utf-8")
        (alice_dir / "reports" / "array.json").write_text("[1, 2, 3]", encoding="utf-8")
        (alice_dir / "reports" / "bad.json").write_text("{not valid json", encoding="utf-8")
        (alice_dir / "reports" / "nan.json").write_text('{"x": NaN}', encoding="utf-8")
        (alice_dir / "reports" / "bin.json").write_bytes(b"\xff\xfe\xfd")
        (alice_dir / "reports" / "big.json").write_text('{"pad":"' + ("x" * 2048) + '"}', encoding="utf-8")
        (alice_dir / "reports" / "link_to_soul.txt").symlink_to(layout.soul_path)
        (alice_dir / "reports" / "link_to_bob.json").symlink_to(layout.person_dir("bob") / "secret.json")
        (alice_dir / "reports" / "hardlink_src.txt").write_text("shared", encoding="utf-8")
        (alice_dir / "reports" / "hardlink_copy.txt").hardlink_to(alice_dir / "reports" / "hardlink_src.txt")

        checks = [
            FileNonemptyCheckV1(id="f_ok", path="reports/ok.txt"),
            FileNonemptyCheckV1(id="f_empty", path="reports/empty.txt"),
            FileNonemptyCheckV1(id="f_missing", path="reports/no_such.txt"),
            FileNonemptyCheckV1(id="f_dir", path="reports/dir_not_file"),
            FileNonemptyCheckV1(id="f_soul_link", path="reports/link_to_soul.txt"),
            FileNonemptyCheckV1(id="f_hardlink", path="reports/hardlink_copy.txt"),
            FileNonemptyCheckV1(id="f_outside", path="/etc/passwd"),
            JsonFileCheckV1(id="j_ok", path="reports/good.json", required_keys=("status", "count")),
            JsonFileCheckV1(id="j_missing_key", path="reports/missing_key.json", required_keys=("status", "count")),
            JsonFileCheckV1(id="j_array_keys", path="reports/array.json", required_keys=("a",)),
            JsonFileCheckV1(id="j_array_nokeys", path="reports/array.json"),
            JsonFileCheckV1(id="j_bad", path="reports/bad.json"),
            JsonFileCheckV1(id="j_nan", path="reports/nan.json"),
            JsonFileCheckV1(id="j_bin", path="reports/bin.json"),
            JsonFileCheckV1(id="j_big", path="reports/big.json"),
            JsonFileCheckV1(id="j_bob_link", path="reports/link_to_bob.json"),
            UnsupportedCompletionCheckV1(id="u_future", kind="future_check", reason="This worker does not support check kind 'future_check'."),
        ]
        with caplog.at_level("INFO"):
            outcomes = evaluate_completion_checks(checks, agent=agent, task_id="task_eval_1", max_json_bytes=512)
        by_id = {o.id: o for o in outcomes}

        assert by_id["f_ok"].outcome == OUTCOME_PASSED and by_id["f_ok"].reason is None
        assert by_id["f_empty"].outcome == OUTCOME_FAILED and "empty" in (by_id["f_empty"].reason or "").lower()
        assert by_id["f_missing"].outcome == OUTCOME_FAILED and "not exist" in (by_id["f_missing"].reason or "").lower()
        assert by_id["f_dir"].outcome == OUTCOME_FAILED and "regular file" in (by_id["f_dir"].reason or "").lower()
        assert by_id["f_soul_link"].outcome == OUTCOME_NOT_CHECKED
        assert "outside the folders" in (by_id["f_soul_link"].reason or "").lower()
        assert by_id["f_hardlink"].outcome == OUTCOME_NOT_CHECKED
        assert "give the real file" in (by_id["f_hardlink"].reason or "").lower()
        assert by_id["f_outside"].outcome == OUTCOME_NOT_CHECKED
        assert "outside the folders" in (by_id["f_outside"].reason or "").lower()
        assert by_id["j_ok"].outcome == OUTCOME_PASSED
        assert by_id["j_missing_key"].outcome == OUTCOME_FAILED and "count" in (by_id["j_missing_key"].reason or "")
        assert by_id["j_array_keys"].outcome == OUTCOME_FAILED and "object" in (by_id["j_array_keys"].reason or "").lower()
        assert by_id["j_array_nokeys"].outcome == OUTCOME_PASSED
        assert by_id["j_bad"].outcome == OUTCOME_FAILED and "valid JSON" in (by_id["j_bad"].reason or "")
        assert by_id["j_nan"].outcome == OUTCOME_FAILED and "valid JSON" in (by_id["j_nan"].reason or "")
        assert by_id["j_bin"].outcome == OUTCOME_FAILED and "UTF-8" in (by_id["j_bin"].reason or "")
        assert by_id["j_big"].outcome == OUTCOME_NOT_CHECKED and "512-byte" in (by_id["j_big"].reason or "")
        assert by_id["j_bob_link"].outcome == OUTCOME_NOT_CHECKED
        assert "outside the folders" in (by_id["j_bob_link"].reason or "").lower()
        assert by_id["u_future"].outcome == OUTCOME_NOT_CHECKED and "future_check" in (by_id["u_future"].reason or "")

        # Structured logs show task_id, check_id, kind, outcome and NEVER file content.
        eval_logs = [rec.message for rec in caplog.records if "event=completion_check_evaluated" in rec.message]
        assert len(eval_logs) == len(checks)
        assert any("task_id=task_eval_1" in msg and "check_id=f_ok" in msg and "kind=file_nonempty" in msg and "outcome=passed" in msg for msg in eval_logs)
        joined_logs = "\n".join(eval_logs)
        assert "SECRET_FILE_BODY_SHOULD_NOT_LOG" not in joined_logs
        assert "SECRET_SOUL_CONTENT" not in joined_logs
        assert "BOB_SECRET" not in joined_logs

        # Simulated link_not_followed race during open returns the link reason.
        from ua_kernel.ports.folder_sandbox import PathPolicyError

        def _link_race(*_args, **_kwargs):
            raise PathPolicyError("link swapped", reason_code="link_not_followed")

        monkeypatch.setattr(fa_mod, "inspect_regular_file", _link_race)
        link_race = evaluate_completion_checks(
            [FileNonemptyCheckV1(id="f_link_race", path="reports/ok.txt")],
            agent=agent,
            task_id="task_eval_link",
        )
        assert link_race[0].outcome == OUTCOME_NOT_CHECKED
        assert "give the real file" in (link_race[0].reason or "").lower()

        # Time limit: a stalled file_access call returns not_checked without hanging.
        def _slow_inspect(*_args, **_kwargs):
            time.sleep(0.5)
            raise AssertionError("should have timed out")

        monkeypatch.setattr(fa_mod, "inspect_regular_file", _slow_inspect)
        timed = evaluate_completion_checks(
            [FileNonemptyCheckV1(id="f_slow", path="reports/ok.txt")],
            agent=agent,
            task_id="task_eval_slow",
            time_limit_seconds=0.05,
        )
        assert timed[0].outcome == OUTCOME_NOT_CHECKED
        assert "timed out" in (timed[0].reason or "").lower()
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.needs_cedar
def test_file_checks_evaluator_never_spends_one_time_folder_grant(tmp_path) -> None:
    """One-time folder grant stays unspent (uses_remaining=1) and yields not_checked; lasting grant passes."""
    from access_control.folders import FOLDER_ROOT_DATA
    from custom_agents import folder_access
    from custom_agents.access_runtime import runtime_access, task_access
    from custom_agents.completion_checks_evaluator import ONE_TIME_ACCESS_ONLY_REASON, evaluate_completion_checks
    from custom_messages.contracts.access_v2 import AccessLevel, GrantLifetime, SubjectKind, SubjectRefV1, TargetKind, TargetRefV1
    from tests.broker_access_support import forget_task_context_keys, use_broker_authority_verifier
    from tests.cedar_test_support import CEDAR_BINARY
    from tests.task_work_support import set_agent_ref
    from tests.test_folder_access_cache import OWNER, _grant, _register_data_folder
    from tests.test_workspace_scope_policy import TEAM, task_agent
    from ua_kernel.instance_layout import InstanceLayout

    forget_task_context_keys()
    use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / "inst_cedar")
    layout.ensure_directories()

    agent = task_agent(layout, "alice")
    agent.authorization_config = {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)}
    agent.named_agent_type = "CodeWritingAgent"
    set_agent_ref(agent)
    folder_access.forget_kept_answers()
    service = runtime_access(agent).service
    assert service is not None
    data_dir = _register_data_folder(layout, tmp_path, service, "shared")
    target_file = data_dir / "result.json"
    target_file.write_text('{"ok": true}', encoding="utf-8")
    try:
        folder_target = TargetRefV1(kind=TargetKind.FOLDER, id=f"{FOLDER_ROOT_DATA}/shared")
        agent_subj = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/CodeWritingAgent")
        person_subj = SubjectRefV1(kind=SubjectKind.USER, id="alice")

        # 1. No grant at all -> not_checked (denied).
        checks = [
            FileNonemptyCheckV1(id="c_file", path=str(target_file)),
            JsonFileCheckV1(id="c_json", path=str(target_file), required_keys=("ok",)),
        ]
        denied_outcomes = evaluate_completion_checks(checks, agent=agent, task_id="task-1")
        assert all(o.outcome == OUTCOME_NOT_CHECKED for o in denied_outcomes)

        # 2. Person has lasting read; agent has ONLY a one-time read grant (uses_remaining=1).
        principal, _person, _tid = task_access(agent, runtime_access(agent))
        service.grant_by_person(OWNER, _grant(subject=person_subj, target=folder_target, level=AccessLevel.READ))
        one_time = service.grant_by_person(
            OWNER,
            _grant(
                subject=agent_subj,
                target=folder_target,
                level=AccessLevel.READ,
                lifetime=GrantLifetime.ONE_TIME,
                task_id=principal.work_id,
                uses_remaining=1,
                for_person_id="alice",
            ),
        )
        folder_access.forget_kept_answers()
        ot_outcomes = evaluate_completion_checks(checks, agent=agent, task_id="task-1")
        assert all(o.outcome == OUTCOME_NOT_CHECKED and o.reason == ONE_TIME_ACCESS_ONLY_REASON for o in ot_outcomes)
        # Critical invariant: one-time grant was NOT spent.
        assert service.store.get(one_time.grant_id).uses_remaining == 1

        # 3. Add a reusable task-scoped agent grant alongside the unspent one-time grant -> checks pass AND one-time stays at 1.
        service.grant_by_person(
            OWNER,
            _grant(
                subject=agent_subj,
                target=folder_target,
                level=AccessLevel.READ,
                lifetime=GrantLifetime.TASK,
                task_id=principal.work_id,
                for_person_id="alice",
            ),
        )
        folder_access.forget_kept_answers()
        ok_outcomes = evaluate_completion_checks(checks, agent=agent, task_id="task-1")
        assert all(o.outcome == OUTCOME_PASSED for o in ok_outcomes)
        assert service.store.get(one_time.grant_id).uses_remaining == 1
    finally:
        set_agent_ref(None)
        forget_task_context_keys()
        service.cedar.close()


def test_worker_completion_checks_prompt_section_and_context_rendering() -> None:
    """Upfront worker criteria text shows exact check kinds, paths, required keys, and unsupported kinds."""
    from custom_agents.completion_checks_runtime import render_worker_completion_checks_section

    text = render_worker_completion_checks_section(
        [
            FileNonemptyCheckV1(id="report", path="reports/summary.md"),
            JsonFileCheckV1(id="metrics", path="reports/metrics.json", required_keys=("total", "count")),
            UnsupportedCompletionCheckV1(id="future", kind="future_check", reason="unsupported"),
        ]
    )
    assert "`report` (`file_nonempty`): `reports/summary.md` must exist and be non-empty." in text
    assert "`metrics` (`json_file`): `reports/metrics.json` must be valid JSON with top-level keys: total, count." in text
    assert "`future` (`future_check`): unsupported by this worker (will be reported as not checked)." in text
    assert "Relative paths resolve from this task's default working folder." in text


@pytest.mark.asyncio
async def test_worker_checks_send_partial_once_reuse_saved_replay_handle_tool_limit_open_question_and_ended_task(
    tmp_path, monkeypatch, caplog
) -> None:
    """Failed checks never hold back: sends once as PARTIAL; replay reuses saved outcomes; survives tool-limit pause, open question, restart/takeover; drops if task ended during eval."""
    import threading
    from custom_agents.agent_runtime_state import (
        AgentRuntimeHousekeepingState,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
    )
    from custom_agents.completion_checks_evaluator import evaluate_completion_checks
    from custom_agents.structured_llm_messages import StructuredAgentTurnDecision, TaskResponseAction
    from custom_agents.strands_agent import _TURN_ACTION_ADAPTER
    from custom_agents.turn_action_outbox_runtime import (
        _execute_turn_action_with_recovery,
        _execute_turn_decision_outbox,
        reconstruct_retry_incoming_context,
    )
    from ua_kernel.turn_errors import TurnActionRecoveryScheduled
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.contracts.task_v1 import TaskQuery
    from custom_messages.enums import RequesterType, TaskQueryReason
    from custom_tools.runtime_context import task_work
    from storage.task_runtime_state import TurnStartNotes
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.task_work_support import set_agent_ref
    from ua_kernel.instance_layout import InstanceLayout

    forget_task_context_keys()
    use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / "inst_outbox")
    layout.ensure_directories()
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    alice_dir = layout.person_dir("alice")
    alice_dir.mkdir(parents=True, exist_ok=True)
    (alice_dir / "reports").mkdir()
    (alice_dir / "reports" / "summary.md").write_text("Summary body.\n", encoding="utf-8")

    db_path = str(tmp_path / "worker_outbox.db")
    tm = TaskManager(db_path=db_path)
    tm.set_owner_identity("worker_1", "Worker", "team-files", "CodeWritingAgent")
    token = signed_task_token("alice", team_id="team-files", roles=("member",))
    req_hdr = MessageHeader(
        from_agent_id="lead_1",
        from_routing_path="/team/team-files/agent/lead_1",
        to_routing_path="/team/team-files/agent/worker_1",
        response_routing_key="lead_1",
        agent_signature="",
    )
    req_meta = MessageMeta(
        from_agent_name="Lead",
        requester_type=RequesterType.AGENT_REQUESTER,
        gateway_context=GatewayContext(canonical_user_id="alice", task_context=token),
    )

    sent_envelopes: list[Any] = []
    fail_next_publish = {"flag": False}

    async def _fake_send_outbound(_agent: Any, *, message: Any, **_kw: Any) -> int:
        if fail_next_publish["flag"]:
            fail_next_publish["flag"] = False
            raise ConnectionError("transient publish failure")
        sent_envelopes.append(message)
        return len(sent_envelopes)

    async def _identity_defaults(content: Any, _incoming: Any) -> Any:
        return content

    async def _none_async(*_a: Any, **_kw: Any) -> None:
        return None

    def _make_worker(task_manager: TaskManager) -> Any:
        coord = SimpleNamespace(
            begin_batch=lambda **_kw: SimpleNamespace(lease_id="lease_1"),
            update_batch_action_index=lambda *_a, **_kw: None,
            interrupt_if_requested=lambda *_a, **_kw: None,
            complete_batch=lambda *, root_task_id, batch_id, **_kw: (
                task_manager.runtime_operations_coordinator.project_task_state_after_batch(
                    root_task_id, batch_id=batch_id, reason="batch_complete"
                )
            ),
        )
        return SimpleNamespace(
            id="worker_1",
            name="Worker",
            team_id="team-files",
            is_team_lead=False,
            named_agent_type="CodeWritingAgent",
            named_agent_type_queue_map={},
            instance_layout=layout,
            instance_config_path=layout.root / "config.yaml",
            task_manager=task_manager,
            authorization_config={"enabled": False},
            data_folders=(),
            debug=None,
            stores=SimpleNamespace(
                conversation_store=None,
                conversation_compactor=None,
                conversation_artifact_offloader=None,
                conversation_summary_generator=None,
            ),
            protocol1=SimpleNamespace(work_bridge=None, custody_coordinator=None),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
            strands_runtime=AgentStrandsRuntimeState(),
            turn_execution=AgentTurnExecutionState(),
            emit_activity_event=lambda **_kw: None,
            _ensure_turn_action_source_task=_none_async,
            get_runtime_coordinator=lambda: coord,
            _history_task_id_for_content=lambda inc: getattr(inc, "task_id", None),
            _apply_runtime_content_defaults=_identity_defaults,
            _validate_task_turn_llm_output=lambda **_kw: None,
            _validate_outbound_request_routing=lambda **_kw: None,
            _suppress_post_activation_plan_bypass=_none_async,
            _raise_if_stop_requested=lambda _tid: None,
            notify_context_after_turn=_none_async,
            _complete_task_and_schedule_aar_review=_none_async,
            should_exit=threading.Event(),
            pending_work=SimpleNamespace(timers=set(), wake_event=asyncio.Event()),
            _turn_action_outbox_int=lambda _k, default: default,
            _turn_action_outbox_float=lambda _k, default: default,
            logger=SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
                debug=lambda *a, **k: None,
                exception=lambda *a, **k: None,
            ),
        )

    worker = _make_worker(tm)
    set_agent_ref(worker)
    monkeypatch.setattr("custom_agents.protocol1_work.send_agent_outbound", _fake_send_outbound)

    main_thread = threading.get_ident()
    eval_calls: list[tuple[str, int]] = []
    real_eval = evaluate_completion_checks

    def _spy_eval(checks, *, agent, task_id, **kw):
        eval_calls.append((task_id, threading.get_ident()))
        return real_eval(checks, agent=agent, task_id=task_id, **kw)

    monkeypatch.setattr("custom_agents.completion_checks_evaluator.evaluate_completion_checks", _spy_eval)

    checks = [
        FileNonemptyCheckV1(id="report", path="reports/summary.md"),
        JsonFileCheckV1(id="metrics", path="reports/metrics.json", required_keys=("total",)),
    ]

    try:
        # 1. Failed check + crash/retry before publish through real outbox recovery: evaluates ONCE off the
        # event loop, saves outcomes on the outbox record, schedules recovery, and on restart replays through
        # _TURN_ACTION_ADAPTER + reconstruct_retry_incoming_context + _execute_turn_action_with_recovery
        # without re-evaluating even after the file is fixed on disk.
        t_replay = Task(
            task_id="sub_replay_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write summary and metrics.",
            completion_checks=checks,
        )
        tm.add_task(t_replay, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_replay_1", ProgressState.IN_PROGRESS, "2026-10-22T04:30:00Z")
        decision_replay = StructuredAgentTurnDecision(
            actions=[
                TaskResponseAction(
                    task=StructuredTaskPayload(
                        task_id="sub_replay_1",
                        parent_task_id="root_1",
                        task_type=MessageMetaType.RESPONSE,
                        answer="All done!",
                    )
                )
            ]
        )
        fail_next_publish["flag"] = True
        with pytest.raises(TurnActionRecoveryScheduled):
            with task_work("sub_replay_1"):
                await _execute_turn_decision_outbox(
                    worker,
                    decision=decision_replay,
                    incoming_content=t_replay,
                    incoming_header=req_hdr,
                    incoming_meta=req_meta,
                )
        assert len(eval_calls) == 1
        assert eval_calls[0][1] != main_thread
        assert sent_envelopes == []

        # Create metrics.json on disk and restart the worker from SQLite before replaying via real recovery.
        (alice_dir / "reports" / "metrics.json").write_text('{"total": 99}', encoding="utf-8")
        restarted_tm = TaskManager(db_path=db_path)
        restarted_tm.set_owner_identity("worker_1", "Worker", "team-files", "CodeWritingAgent")
        restarted_tm.runtime_snapshot_coordinator.restore_runtime_state()
        restarted_worker = _make_worker(restarted_tm)
        set_agent_ref(restarted_worker)
        restored_recs = list(restarted_tm.execution_state.turn_action_outbox.values())
        assert len(restored_recs) == 1
        rec_replay = restored_recs[0]
        assert rec_replay.status == "retry_scheduled"
        assert "completion_check_outcomes" in (rec_replay.side_effects or {})
        restored_source = restarted_tm.get_task_info(rec_replay.source_task_id)
        assert restored_source is not None and restored_source.task.completion_checks == checks
        rehydrated_act = _TURN_ACTION_ADAPTER.validate_python(dict(rec_replay.payload_json["action"]))
        retry_content, retry_hdr, retry_meta = await reconstruct_retry_incoming_context(
            restarted_worker, rec_replay, restored_source
        )
        with task_work(rec_replay.source_task_id):
            out_replay = await _execute_turn_action_with_recovery(
                restarted_worker,
                batch_id=rec_replay.batch_id,
                record_id=rec_replay.action_id,
                action=rehydrated_act,
                incoming_content=retry_content,
                incoming_header=retry_hdr,
                incoming_meta=retry_meta,
            )
        # Evaluator was NOT called a second time; saved failed outcome was sent once as PARTIAL.
        assert len(eval_calls) == 1
        assert len(sent_envelopes) == 1
        sent_partial = sent_envelopes[0].msg_content
        assert out_replay.task_type == MessageMetaType.RESPONSE
        assert sent_partial.task_state[-1][0] == ProgressState.PARTIAL
        assert sent_partial.errors and "metrics" in sent_partial.errors[0]
        by_id = {o.id: o for o in (sent_partial.completion_check_outcomes or ())}
        assert by_id["report"].outcome == OUTCOME_PASSED
        assert by_id["metrics"].outcome == OUTCOME_FAILED
        wire_partial = build_task_result_body(task=sent_partial, delivery_ref=None, require_delivery_ref=False)
        assert wire_partial["outcome"]["state"] == "partial"
        assert "metrics" in wire_partial["outcome"]["missing"]
        assert len(wire_partial["completion_checks"]) == 2

        # 2. All checks pass -> sent once as COMPLETED with passed outcomes.
        set_agent_ref(worker)
        t_pass = Task(
            task_id="sub_pass_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write summary and metrics.",
            completion_checks=checks,
        )
        tm.add_task(t_pass, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_pass_1", ProgressState.IN_PROGRESS, "2026-10-22T04:31:00Z")
        decision_pass = StructuredAgentTurnDecision(
            actions=[
                TaskResponseAction(
                    task=StructuredTaskPayload(
                        task_id="sub_pass_1",
                        parent_task_id="root_1",
                        task_type=MessageMetaType.RESPONSE,
                        answer="Finished.",
                    )
                )
            ]
        )
        with task_work("sub_pass_1"):
            await _execute_turn_decision_outbox(
                worker,
                decision=decision_pass,
                incoming_content=t_pass,
                incoming_header=req_hdr,
                incoming_meta=req_meta,
            )
        assert len(sent_envelopes) == 2
        sent_ok = sent_envelopes[1].msg_content
        assert not sent_ok.errors
        assert all(o.outcome == OUTCOME_PASSED for o in (sent_ok.completion_check_outcomes or ()))

        # 3. Tool-limit pause via real _execute_turn_decision_outbox with start_notes -> sends PARTIAL at once.
        t_limit = Task(
            task_id="sub_limit_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write missing file.",
            completion_checks=[FileNonemptyCheckV1(id="missing_out", path="reports/never_created.md")],
        )
        tm.add_task(t_limit, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_limit_1", ProgressState.IN_PROGRESS, "2026-10-22T04:32:00Z")
        tm.record_partial_tool_call_limit("sub_limit_1", 2)
        start_notes = TurnStartNotes(task_id="sub_limit_1", partial_tool_call_limit=2)
        decision_limit = StructuredAgentTurnDecision(
            actions=[
                TaskResponseAction(
                    task=StructuredTaskPayload(
                        task_id="sub_limit_1",
                        parent_task_id="root_1",
                        task_type=MessageMetaType.RESPONSE,
                        answer="Best partial result.",
                    )
                )
            ]
        )
        with task_work("sub_limit_1"):
            await _execute_turn_decision_outbox(
                worker,
                decision=decision_limit,
                incoming_content=t_limit,
                incoming_header=req_hdr,
                incoming_meta=req_meta,
                start_notes=start_notes,
            )
        assert len(sent_envelopes) == 3
        sent_limit = sent_envelopes[2].msg_content
        assert sent_limit.task_state[-1][0] == ProgressState.PARTIAL
        assert sent_limit.errors and "missing_out" in sent_limit.errors[0]
        assert "sub_limit_1" not in list(tm.task_state.task_queue)

        # 4. Open question while answering with a failed check -> sends PARTIAL at once (does not stall waiting).
        t_q = Task(
            task_id="sub_q_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write missing file.",
            completion_checks=[FileNonemptyCheckV1(id="missing_out", path="reports/never_created.md")],
        )
        tm.add_task(t_q, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_q_1", ProgressState.IN_PROGRESS, "2026-10-22T04:33:00Z")
        tm.add_task_query(
            "sub_q_1",
            TaskQuery(
                task_query_id="q_open_1",
                parent_task_id="sub_q_1",
                query_type=MessageMetaType.REQUEST,
                query_reason=TaskQueryReason.CLARIFICATION,
                message="Need clarification?",
            ),
            agent_name="Worker",
            agent_id="worker_1",
        )
        assert tm.is_waiting_on_task_query("sub_q_1") is True
        decision_q = StructuredAgentTurnDecision(
            actions=[
                TaskResponseAction(
                    task=StructuredTaskPayload(
                        task_id="sub_q_1",
                        parent_task_id="root_1",
                        task_type=MessageMetaType.RESPONSE,
                        answer="Answering anyway.",
                    )
                )
            ]
        )
        with task_work("sub_q_1"):
            await _execute_turn_decision_outbox(
                worker,
                decision=decision_q,
                incoming_content=t_q,
                incoming_header=req_hdr,
                incoming_meta=req_meta,
            )
        assert len(sent_envelopes) == 4
        assert sent_envelopes[3].msg_content.task_state[-1][0] == ProgressState.PARTIAL

        # 5. Task fails & is archived while checks run -> nothing is sent and a warning logs task_id.
        t_ended = Task(
            task_id="sub_ended_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write missing file.",
            completion_checks=[FileNonemptyCheckV1(id="missing_out", path="reports/never_created.md")],
        )
        tm.add_task(t_ended, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_ended_1", ProgressState.IN_PROGRESS, "2026-10-22T04:34:00Z")

        def _eval_while_task_fails(chks, *, agent, task_id, **kw):
            tm.fail_task(task_id, "Task failed during check evaluation.", "2026-10-22T04:34:01Z")
            return real_eval(chks, agent=agent, task_id=task_id, **kw)

        monkeypatch.setattr(
            "custom_agents.completion_checks_evaluator.evaluate_completion_checks",
            _eval_while_task_fails,
        )
        decision_ended = StructuredAgentTurnDecision(
            actions=[
                TaskResponseAction(
                    task=StructuredTaskPayload(
                        task_id="sub_ended_1",
                        parent_task_id="root_1",
                        task_type=MessageMetaType.RESPONSE,
                        answer="Late reply.",
                    )
                )
            ]
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            with task_work("sub_ended_1"):
                await _execute_turn_decision_outbox(
                    worker,
                    decision=decision_ended,
                    incoming_content=t_ended,
                    incoming_header=req_hdr,
                    incoming_meta=req_meta,
                )
        assert len(sent_envelopes) == 4  # nothing new was sent!
        assert any(
            "completion_checks_response_dropped_task_ended" in r.message and "sub_ended_1" in r.message
            for r in caplog.records
        )

        # 6. Worker reports a failure (answer with errors) -> checks do not run and no outcomes are sent.
        t_fail = Task(
            task_id="sub_fail_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write summary.",
            completion_checks=checks,
        )
        tm.add_task(t_fail, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_fail_1", ProgressState.IN_PROGRESS, "2026-10-22T04:34:30Z")
        eval_calls_before_fail = len(eval_calls)
        monkeypatch.setattr("custom_agents.completion_checks_evaluator.evaluate_completion_checks", _spy_eval)
        decision_fail = StructuredAgentTurnDecision(
            actions=[
                TaskResponseAction(
                    task=StructuredTaskPayload(
                        task_id="sub_fail_1",
                        parent_task_id="root_1",
                        task_type=MessageMetaType.RESPONSE,
                        answer="Could not finish.",
                        errors=["Upstream source unavailable."],
                    )
                )
            ]
        )
        with task_work("sub_fail_1"):
            await _execute_turn_decision_outbox(
                worker,
                decision=decision_fail,
                incoming_content=t_fail,
                incoming_header=req_hdr,
                incoming_meta=req_meta,
            )
        assert len(eval_calls) == eval_calls_before_fail
        assert len(sent_envelopes) == 5
        assert sent_envelopes[4].msg_content.completion_check_outcomes is None
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_lead_comparison_history_summary_ledger_isolation_and_passed_on_result(
    tmp_path, monkeypatch
) -> None:
    """Lead compares outcomes once on arrival, keeps failed checks first in history, derives not_checked for local failures, leaves paused empty, keeps WorkLedger clean, and preserves partial on forward_subtask."""
    from custom_agents.completion_checks_runtime import (
        compare_completion_check_outcomes,
        completion_checks_text,
    )
    from custom_agents.subtask_watchdog_runtime import fail_subtask_and_reconcile_parent
    from custom_agents.task_message_runtime import _handle_task_response
    from custom_agents.work_ledger import LABEL_KIND_SUBTASK, WorkLedger
    from custom_agents.work_ledger_digest import build_work_ledger_digest
    from custom_agents.work_ledger_effects import LedgerEffectContext, _handle_delegated_resolved
    from custom_agents.worker_mediation import resolve_forwarded_subtask_answer
    from custom_messages.contracts.task_v1 import TaskAnswer
    from storage.work_ledger_sql import WorkLedgerChanges, WorkLedgerLabelAllocation, WorkLedgerTaskUpsert
    from storage.work_ledger_types import LedgerVisibilityScope

    expected = [
        FileNonemptyCheckV1(id="report", path="reports/summary.md"),
        JsonFileCheckV1(id="metrics", path="reports/metrics.json", required_keys=("total",)),
    ]
    expected_keys = [(c.id, c.kind) for c in expected]

    # 1. Comparison: keeps matches, drops unrequested ids, turns wrong kind and missing into not_checked.
    compared = compare_completion_check_outcomes(
        expected_keys,
        [
            make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
            make_completion_check_outcome("metrics", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),  # wrong kind
            make_completion_check_outcome("injected_extra", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
        ],
    )
    assert [o.id for o in compared] == ["report", "metrics"]
    assert compared[0].outcome == OUTCOME_PASSED
    assert compared[1].outcome == OUTCOME_NOT_CHECKED
    assert compared[1].reason == "No outcome came with the result."

    compared_missing = compare_completion_check_outcomes(expected_keys, ())
    assert all(
        o.outcome == OUTCOME_NOT_CHECKED and o.reason == "No outcome came with the result."
        for o in compared_missing
    )

    passed_text = completion_checks_text(
        SimpleNamespace(
            completion_check_outcomes=[
                make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
                make_completion_check_outcome("metrics", CHECK_KIND_JSON_FILE, OUTCOME_PASSED),
            ]
        )
    )
    assert "the file exists and is not empty" in passed_text
    assert "the file is valid JSON" in passed_text
    assert "work is right" not in passed_text.lower()

    # 2. Lead _handle_task_response compares outcomes, renders shared text in summary and history,
    # ignores passed claims from failed/cancelled/forwarded results, and leaves paused subtasks empty.
    lead_tm = TaskManager(db_path=str(tmp_path / "lead.db"))
    lead_tm.set_owner_identity("lead_1", "TeamArchitect", "team", "TeamArchitect")
    lead_hdr = MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", agent_signature="")
    lead_meta = MessageMeta(from_agent_name="User")
    parent = Task(task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Prepare report.")
    lead_tm.add_task(parent, lead_hdr, lead_meta, owner_person_id="alice")
    lead_tm.update_main_task_state("root_1", ProgressState.WAITING, "2026-10-22T04:30:00Z")

    sub_hdr = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature="")
    sub_meta = MessageMeta(from_agent_name="TeamArchitect", to_agent_name="worker_1")

    def _add_sub(sid: str, chks: list[Any]) -> None:
        lead_tm.add_subtask(
            "root_1",
            Task(task_id=sid, parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Work.", completion_checks=chks),
            sub_hdr,
            sub_meta,
        )

    _add_sub("sub_1", expected)
    _add_sub("sub_ok", expected)
    _add_sub("sub_fail_claim", expected)
    _add_sub("sub_fwd_claim", expected)
    _add_sub("sub_paused", expected)
    _add_sub("sub_local_fail", expected)
    _add_sub("sub_local_cancel", expected)

    resumed_parents: list[str] = []

    async def _resume(parent_id: str) -> None:
        resumed_parents.append(parent_id)

    lead_agent = SimpleNamespace(
        id="lead_1",
        name="TeamArchitect",
        team_id="team",
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        task_manager=lead_tm,
        stores=SimpleNamespace(conversation_store=None),
        runtime_housekeeping=SimpleNamespace(agent_id_by_name={"worker_1": "worker_1"}),
        protocol1=SimpleNamespace(work_bridge=None),
        get_runtime_coordinator=lambda: SimpleNamespace(
            defer_envelope_if_blocked=lambda **kw: False,
            defer_subtask_failure_if_blocked=lambda **kw: False,
            replay_event_id=None,
        ),
        _recoverable_trigger_from_task_history=lambda _t: None,
        _runtime_budget_trigger_enabled=lambda _tr: True,
        _runtime_budget_policy_mode=lambda: "user_guided",
        _max_user_guided_pauses_per_task=lambda: 3,
        resolved_max_tool_calls_per_task=lambda: 10,
        _friendly_budget_reason=lambda **_kw: "Paused",
        _send_runtime_pause_query=lambda **_kw: asyncio.sleep(0),
        resume_parent_task_if_ready=_resume,
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None, debug=lambda *a, **k: None),
    )
    resp_hdr = MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1", agent_signature="")
    resp_meta = MessageMeta(from_agent_name="worker_1")

    # Partial result with failed check + extra unrequested passed check.
    await _handle_task_response(
        lead_agent,
        Task(
            task_id="sub_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.PARTIAL, "2026-10-22T04:35:00Z")],
            answer="All completion checks passed!",
            errors=["Completion checks failed: metrics (json_file): File is not valid JSON."],
            completion_check_outcomes=[
                make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
                make_completion_check_outcome("metrics", CHECK_KIND_JSON_FILE, OUTCOME_FAILED, reason="File is not valid JSON."),
                make_completion_check_outcome("extra", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
            ],
        ),
        resp_hdr,
        resp_meta,
        from_runtime_mailbox=True,
    )
    sub_info = lead_tm.get_task_info("sub_1")
    assert sub_info is not None and sub_info.state == ProgressState.PARTIAL
    assert [o.id for o in (sub_info.task.completion_check_outcomes or ())] == ["report", "metrics"]

    # Completed result bubbles Completion checks into parent history.
    await _handle_task_response(
        lead_agent,
        Task(
            task_id="sub_ok",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.COMPLETED, "2026-10-22T04:35:05Z")],
            answer="Done cleanly.",
            completion_check_outcomes=[
                make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
                make_completion_check_outcome("metrics", CHECK_KIND_JSON_FILE, OUTCOME_PASSED),
            ],
        ),
        resp_hdr,
        resp_meta,
        from_runtime_mailbox=True,
    )
    parent_entries = lead_tm.get_task_history_entries("root_1", limit=None)
    completed_entry = next(e for e in parent_entries if "sub_ok completed." in e.summary)
    assert "Completion checks:" in completed_entry.summary
    assert "`report` (file_nonempty) passed" in completed_entry.summary

    partial_entry = next(e for e in parent_entries if "sub_1 finished partially." in e.summary)
    assert partial_entry.summary.index("`metrics`") < partial_entry.summary.index("`report`")
    assert "Missing:" not in partial_entry.summary
    assert "completion_checks" not in (partial_entry.details or {})

    # Failed result claiming passed -> all not_checked.
    await _handle_task_response(
        lead_agent,
        Task(
            task_id="sub_fail_claim",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.FAILED, "2026-10-22T04:35:10Z")],
            errors=["Worker crashed"],
            completion_check_outcomes=[
                make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
            ],
        ),
        resp_hdr,
        resp_meta,
        from_runtime_mailbox=True,
    )
    fail_claim_info = lead_tm.get_task_info("sub_fail_claim")
    assert fail_claim_info is not None
    assert all(o.outcome == OUTCOME_NOT_CHECKED for o in (fail_claim_info.task.completion_check_outcomes or ()))

    # Forwarded answer claiming passed -> all not_checked.
    await _handle_task_response(
        lead_agent,
        Task(
            task_id="sub_fwd_claim",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.COMPLETED, "2026-10-22T04:35:15Z")],
            answer=TaskAnswer(answer="Forwarded", forwarded_from_task_id="other_sub"),
            completion_check_outcomes=[
                make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED),
            ],
        ),
        resp_hdr,
        resp_meta,
        from_runtime_mailbox=True,
    )
    fwd_claim_info = lead_tm.get_task_info("sub_fwd_claim")
    assert fwd_claim_info is not None
    assert all(o.outcome == OUTCOME_NOT_CHECKED for o in (fwd_claim_info.task.completion_check_outcomes or ()))

    # Paused subtask stores no outcomes and renders none in summary yet.
    await _handle_task_response(
        lead_agent,
        Task(
            task_id="sub_paused",
            parent_task_id="root_1",
            task_type=MessageMetaType.RESPONSE,
            task_state=[(ProgressState.PAUSED, "2026-10-22T04:35:20Z")],
        ),
        resp_hdr,
        resp_meta,
        from_runtime_mailbox=True,
    )
    paused_info = lead_tm.get_task_info("sub_paused")
    assert paused_info is not None and paused_info.state == ProgressState.PAUSED
    assert paused_info.task.completion_check_outcomes is None

    # Local lead-side failure and local stop store no outcomes, yet summary derives not_checked on render.
    await fail_subtask_and_reconcile_parent(
        lead_agent,
        parent_task_id="root_1",
        subtask_info=lead_tm.get_task_info("sub_local_fail"),
        error_message="Worker lost.",
        resume_parent=True,
    )
    assert lead_tm.get_task_info("sub_local_fail").task.completion_check_outcomes is None
    assert lead_tm.runtime_operations_coordinator.try_transition_task_state(
        "sub_local_cancel",
        allowed_from={ProgressState.ACCEPTED, ProgressState.IN_PROGRESS, ProgressState.WAITING},
        to_state=ProgressState.CANCELLED,
        timestamp="2026-10-22T04:35:25Z",
        reason="Stopped by lead",
        source="cancel_delegated_task",
    )
    assert lead_tm.get_task_info("sub_local_cancel").task.completion_check_outcomes is None

    summary_md = lead_tm.summarize_task_history_markdown("root_1")
    assert "`report` (file_nonempty) passed (the file exists and is not empty)" in summary_md
    assert "`metrics` (json_file) failed: File is not valid JSON." in summary_md
    assert "extra" not in summary_md
    sections = {block.splitlines()[0]: block for block in summary_md.split("\n- **")[1:]}
    assert "Completion checks:" not in next(v for k, v in sections.items() if k.startswith("sub_paused**"))
    assert "not checked: No outcome came with the result." in next(v for k, v in sections.items() if k.startswith("sub_local_fail**"))
    assert "not checked: No outcome came with the result." in next(v for k, v in sections.items() if k.startswith("sub_local_cancel**"))

    # 3. Eight checks with 7 passed and last failed -> failed check appears first in compact history, never truncated away.
    eight_outcomes = [
        *[make_completion_check_outcome(f"chapter-section-{i}", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED) for i in range(1, 8)],
        make_completion_check_outcome("metrics", CHECK_KIND_JSON_FILE, OUTCOME_FAILED, reason="File is not valid JSON."),
    ]
    from custom_agents.task_state_transitions import bubble_partial_subtask_history

    bubble_partial_subtask_history(
        lead_tm,
        "root_1",
        SimpleNamespace(
            task=Task(
                task_id="sub_eight_long_id",
                parent_task_id="root_1",
                task_type=MessageMetaType.RESPONSE,
                errors=["Completion checks failed: metrics (json_file): File is not valid JSON."],
                completion_check_outcomes=eight_outcomes,
            ),
            meta=SimpleNamespace(to_agent_name="worker_1"),
        ),
    )
    compact_hist = lead_tm.build_compact_history("root_1", max_entries=20)
    assert "`metrics` (json_file) failed: File is not valid JSON." in compact_hist
    assert "Subtask sub_eight_long_id finished partially. Completion checks:" in compact_hist

    # Partial subtask whose outcomes are all not_checked keeps the worker's failed-checks missing text.
    bubble_partial_subtask_history(
        lead_tm,
        "root_1",
        SimpleNamespace(
            task=Task(
                task_id="sub_unchecked_partial",
                parent_task_id="root_1",
                task_type=MessageMetaType.RESPONSE,
                errors=["Completion checks failed: metrics (json_file): File is not valid JSON."],
                completion_check_outcomes=[
                    make_completion_check_outcome(
                        "metrics",
                        CHECK_KIND_JSON_FILE,
                        OUTCOME_NOT_CHECKED,
                        reason="No outcome came with the result.",
                    )
                ],
            ),
            meta=SimpleNamespace(to_agent_name="worker_1"),
        ),
    )
    root_history_lines = [e.summary for e in lead_tm.get_task_history_entries("root_1", limit=None)]
    unchecked_line = next(line for line in root_history_lines if "sub_unchecked_partial" in line)
    assert "Missing: Completion checks failed: metrics (json_file): File is not valid JSON." in unchecked_line
    assert "Completion checks: `metrics` (json_file) not checked: No outcome came with the result." in unchecked_line

    # 4. WorkLedger keeps what it held before (no completion_checks or completion_check_outcomes copied; digest ignores damaged rows).
    changes = _handle_delegated_resolved(
        LedgerEffectContext(
            kind="task.result",
            effect="delegated_resolved",
            event_id="ev_res_1",
            task_id="root_1",
            message_id="msg_res_1",
            now="2026-10-22T04:35:00Z",
            body={
                "task_id": "sub_1",
                "outcome": {
                    "state": "partial",
                    "answer": {"form": "text", "text": "Partial work."},
                    "missing": "Completion checks failed: metrics (json_file): File is not valid JSON.",
                },
                "completion_checks": [
                    {"id": "report", "kind": "file_nonempty", "outcome": "passed"},
                    {"id": "metrics", "kind": "json_file", "outcome": "failed", "reason": "File is not valid JSON."},
                ],
            },
        )
    )
    ledger = WorkLedger(repository=lead_tm.runtime_state_store, team_id="team", owner_agent_id="lead_1")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root_1", root_task_id="root_1", person_ref="alice", state="open", intent_text="Prepare report.", now="2026-10-22T04:30:00Z"
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root_1", label_kind=LABEL_KIND_SUBTASK, record_id="sub_1", state="open", summary="Write summary and metrics.", metadata={}, now="2026-10-22T04:30:00Z"
                ),
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_legacy_damaged",
                    state="resolved",
                    summary="Legacy damaged metadata",
                    metadata={"completion_checks": ["bad"], "completion_check_outcomes": [{"outcome": "corrupted"}]},
                    now="2026-10-22T04:30:00Z",
                ),
            ),
        )
    )
    ledger.apply_changes(changes)
    row_1 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub_1", task_id="root_1")
    assert row_1 is not None
    assert "completion_checks" not in row_1.metadata
    assert "completion_check_outcomes" not in row_1.metadata
    digest = build_work_ledger_digest(
        ledger,
        scope=LedgerVisibilityScope(verified_person_ref="alice", is_team_lead=True, current_task_id="root_1", current_root_task_id="root_1"),
        execution_task_id="root_1",
    )
    assert "checks:" not in digest.text

    # Forwarded subtask preserves partial state and failed-check missing reason.
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _a: "alice")
    lead_with_ledger = SimpleNamespace(
        id="lead_1",
        team_id="team",
        is_team_lead=True,
        task_manager=lead_tm,
        work_ledger=ledger,
        protocol1=SimpleNamespace(work_bridge=SimpleNamespace(_work_ledger=lambda: ledger)),
    )
    fwd_ans, fwd_state, fwd_missing = resolve_forwarded_subtask_answer(
        lead_with_ledger, subtask_label="S1", current_task_id="root_1"
    )
    assert fwd_state == "partial"
    assert fwd_missing == "Completion checks failed: metrics (json_file): File is not valid JSON."
    assert fwd_ans.forwarded_from_task_id == "sub_1"


@pytest.mark.parametrize(
    "auth_enabled",
    [
        pytest.param(False, id="auth_off"),
        pytest.param(True, id="auth_on", marks=pytest.mark.needs_cedar),
    ],
)
def test_missing_file_in_new_person_or_non_directory_parent_fails(tmp_path, auth_enabled: bool) -> None:
    """Missing files fail when a new person's folder does not exist yet or a parent path is a file."""
    from custom_agents import folder_access
    from custom_agents.access_runtime import runtime_access
    from custom_agents.completion_checks_evaluator import evaluate_completion_checks
    from tests.broker_access_support import forget_task_context_keys, use_broker_authority_verifier
    from tests.cedar_test_support import CEDAR_BINARY
    from tests.task_work_support import set_agent_ref
    from tests.test_workspace_scope_policy import task_agent
    from ua_kernel.instance_layout import InstanceLayout

    auth_cfg = {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)} if auth_enabled else {"enabled": False}
    checks = [
        FileNonemptyCheckV1(id="c_report", path="reports/summary.md"),
        JsonFileCheckV1(id="c_metrics", path="reports/metrics.json", required_keys=("total",)),
    ]

    # 1. New person whose folder does not exist yet reports failed.
    forget_task_context_keys()
    use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / f"inst_new_{auth_enabled}")
    layout.ensure_directories()
    assert not layout.person_dir("new_user").exists()
    agent = task_agent(layout, "new_user")
    agent.named_agent_type = "CodeWritingAgent"
    agent.authorization_config = auth_cfg
    set_agent_ref(agent)
    folder_access.forget_kept_answers()
    service = runtime_access(agent).service if auth_enabled else None
    try:
        outcomes = evaluate_completion_checks(checks, agent=agent, task_id=f"t_new_{auth_enabled}")
        assert [(o.id, o.outcome, o.reason) for o in outcomes] == [
            ("c_report", OUTCOME_FAILED, "File does not exist."),
            ("c_metrics", OUTCOME_FAILED, "File does not exist."),
        ]
    finally:
        if service is not None:
            service.cedar.close()
        set_agent_ref(None)
        forget_task_context_keys()

    # 2. Path whose parent is a regular file reports failed.
    forget_task_context_keys()
    use_broker_authority_verifier()
    layout_parent = InstanceLayout.at(tmp_path / f"inst_parent_{auth_enabled}")
    layout_parent.ensure_directories()
    alice_dir = layout_parent.person_dir("alice")
    alice_dir.mkdir(parents=True, exist_ok=True)
    (alice_dir / "plain.txt").write_text("content", encoding="utf-8")
    agent_parent = task_agent(layout_parent, "alice")
    agent_parent.named_agent_type = "CodeWritingAgent"
    agent_parent.authorization_config = auth_cfg
    set_agent_ref(agent_parent)
    folder_access.forget_kept_answers()
    service_parent = runtime_access(agent_parent).service if auth_enabled else None
    try:
        parent_outcomes = evaluate_completion_checks(
            [FileNonemptyCheckV1(id="c_parent_file", path="plain.txt/child.txt")],
            agent=agent_parent,
            task_id=f"t_parent_{auth_enabled}",
        )
        assert [(o.id, o.outcome, o.reason) for o in parent_outcomes] == [
            ("c_parent_file", OUTCOME_FAILED, "File does not exist."),
        ]
    finally:
        if service_parent is not None:
            service_parent.cedar.close()
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.needs_cedar
def test_missing_file_in_absent_or_dangling_data_folder_fails(tmp_path) -> None:
    """Missing files fail for granted data folders whose root does not exist or is a dangling symlink."""
    from datetime import datetime, timezone
    from custom_agents import folder_access
    from custom_agents.access_runtime import runtime_access
    from custom_agents.completion_checks_evaluator import evaluate_completion_checks
    from custom_messages.contracts.access_v2 import (
        AccessLevel,
        DataFolderRecordV1,
        SubjectKind,
        SubjectRefV1,
        TargetKind,
        TargetRefV1,
    )
    from tests.broker_access_support import forget_task_context_keys, use_broker_authority_verifier
    from tests.cedar_test_support import CEDAR_BINARY
    from tests.task_work_support import set_agent_ref
    from tests.test_folder_access_cache import OWNER, _grant
    from tests.test_workspace_scope_policy import TEAM, task_agent
    from ua_kernel.instance_layout import InstanceLayout

    forget_task_context_keys()
    use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / "inst_data_missing")
    layout.ensure_directories()
    layout.person_dir("alice").mkdir(parents=True, exist_ok=True)
    missing_data_dir = tmp_path / "not_created_data_folder"
    dangling_root = tmp_path / "dangling_data_root"
    dangling_root.symlink_to(tmp_path / "absent_symlink_target")

    agent = task_agent(layout, "alice")
    agent.named_agent_type = "CodeWritingAgent"
    agent.authorization_config = {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)}
    set_agent_ref(agent)
    folder_access.forget_kept_answers()
    service = runtime_access(agent).service
    assert service is not None
    try:
        agent_subj = SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id=f"{TEAM}/CodeWritingAgent")
        person_subj = SubjectRefV1(kind=SubjectKind.USER, id="alice")
        for name, folder_path in (("reports", missing_data_dir), ("broken", dangling_root)):
            service.store.register_data_folder(
                DataFolderRecordV1(
                    record_id=f"df_{name}",
                    team_id=TEAM,
                    name=name,
                    path=str(folder_path),
                    writable=False,
                    registered_by=SubjectRefV1(kind=SubjectKind.USER, id=OWNER.person_id),
                    created_at_utc=datetime.now(timezone.utc),
                )
            )
            target = TargetRefV1(kind=TargetKind.FOLDER, id=f"data/{name}")
            service.grant_by_person(OWNER, _grant(subject=person_subj, target=target, level=AccessLevel.READ))
            service.grant_by_person(OWNER, _grant(subject=agent_subj, target=target, level=AccessLevel.READ))
        outcomes = evaluate_completion_checks(
            [
                FileNonemptyCheckV1(id="c_data_missing", path=str(missing_data_dir / "sub" / "out.txt")),
                FileNonemptyCheckV1(id="c_dangling_abs", path=str(dangling_root / "out.txt")),
                FileNonemptyCheckV1(id="c_dangling_rel", path="data/broken/out.txt"),
            ],
            agent=agent,
            task_id="t_data_missing",
        )
        assert [(o.id, o.outcome, o.reason) for o in outcomes] == [
            ("c_data_missing", OUTCOME_FAILED, "File does not exist."),
            ("c_dangling_abs", OUTCOME_FAILED, "File does not exist."),
            ("c_dangling_rel", OUTCOME_FAILED, "File does not exist."),
        ]
    finally:
        service.cedar.close()
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.parametrize(
    "auth_enabled",
    [
        pytest.param(False, id="auth_off"),
        pytest.param(True, id="auth_on", marks=pytest.mark.needs_cedar),
    ],
)
def test_unverified_task_person_returns_not_checked(tmp_path, auth_enabled: bool) -> None:
    """When a task carries a person token that cannot be verified, checks report not_checked with auth off or on."""
    from datetime import timedelta
    from custom_agents.access_runtime import runtime_access
    from custom_agents.completion_checks_evaluator import evaluate_completion_checks
    from tests.broker_access_support import forget_task_context_keys, use_broker_authority_verifier
    from tests.cedar_test_support import CEDAR_BINARY
    from tests.task_work_support import set_agent_ref
    from tests.test_workspace_scope_policy import task_agent
    from ua_kernel.instance_layout import InstanceLayout

    checks = [
        FileNonemptyCheckV1(id="alice_has_it", path="reports/only_alice.md"),
        FileNonemptyCheckV1(id="agents_stale", path="reports/stale.md"),
    ]
    forget_task_context_keys()
    verifier = use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / f"inst_id_{auth_enabled}")
    layout.ensure_directories()
    agent = task_agent(layout, "alice")
    agent.named_agent_type = "CodeWritingAgent"
    agent.authorization_config = (
        {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)} if auth_enabled else {"enabled": False}
    )
    set_agent_ref(agent)
    (layout.person_dir("alice") / "reports").mkdir(parents=True)
    (layout.person_dir("alice") / "reports" / "only_alice.md").write_text("ok", encoding="utf-8")
    (layout.workspaces_dir / "agents" / "reports").mkdir(parents=True)
    (layout.workspaces_dir / "agents" / "reports" / "stale.md").write_text("old", encoding="utf-8")
    service = runtime_access(agent).service if auth_enabled else None
    old_clock = verifier._clock
    try:
        verified = evaluate_completion_checks(checks, agent=agent, task_id="t_id_ok")
        assert [o.outcome for o in verified] == [OUTCOME_PASSED, OUTCOME_FAILED]
        verifier._clock = lambda: old_clock() + timedelta(hours=26)
        unverified = evaluate_completion_checks(checks, agent=agent, task_id="t_id_bad")
        assert [(o.id, o.outcome, o.reason) for o in unverified] == [
            ("alice_has_it", OUTCOME_NOT_CHECKED, "Task person could not be verified."),
            ("agents_stale", OUTCOME_NOT_CHECKED, "Task person could not be verified."),
        ]
    finally:
        if service is not None:
            service.cedar.close()
        verifier._clock = old_clock
        set_agent_ref(None)
        forget_task_context_keys()


def test_json_long_int_deep_nesting_and_evaluator_error_warning_logs(
    tmp_path, monkeypatch, caplog
) -> None:
    """Arbitrary-length JSON integers pass, excessive nesting is not_checked, and unexpected errors log safe warnings."""
    import errno
    import sqlite3
    from custom_agents import folder_access
    from custom_agents.completion_checks_evaluator import evaluate_completion_checks
    from tests.broker_access_support import forget_task_context_keys, use_broker_authority_verifier
    from tests.task_work_support import set_agent_ref
    from tests.test_workspace_scope_policy import task_agent
    from ua_kernel.instance_layout import InstanceLayout

    forget_task_context_keys()
    use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / "inst_json_err")
    layout.ensure_directories()
    alice_dir = layout.person_dir("alice")
    (alice_dir / "r").mkdir(parents=True)
    (alice_dir / "r" / "bigint.json").write_text('{"total": ' + "7" * 5000 + "}", encoding="utf-8")
    (alice_dir / "r" / "deep.json").write_text("[" * 200000 + "]" * 200000, encoding="utf-8")
    (alice_dir / "r" / "secret_name.txt").write_text("SECRET_BODY_CONTENT", encoding="utf-8")

    agent = task_agent(layout, "alice")
    agent.named_agent_type = "CodeWritingAgent"
    set_agent_ref(agent)
    try:
        outcomes = evaluate_completion_checks(
            [
                JsonFileCheckV1(id="c_bigint", path="r/bigint.json", required_keys=("total",)),
                JsonFileCheckV1(id="c_deep", path="r/deep.json"),
            ],
            agent=agent,
            task_id="t_json_limits",
        )
        assert outcomes[0].outcome == OUTCOME_PASSED
        assert outcomes[1].outcome == OUTCOME_NOT_CHECKED
        assert "nesting" in (outcomes[1].reason or "").lower()

        # Unexpected exception (locked access store) logs warning with task_id, check_id, kind, error_type, no path/content.
        agent.authorization_config = {"enabled": True, "cedar_binary_path": "/nonexistent/cedar"}
        monkeypatch.setattr(folder_access, "runtime_access", lambda *_a, **_k: (_ for _ in ()).throw(sqlite3.OperationalError("database is locked")))
        caplog.clear()
        with caplog.at_level("WARNING"):
            locked_out = evaluate_completion_checks(
                [FileNonemptyCheckV1(id="c_locked", path="r/secret_name.txt")],
                agent=agent,
                task_id="t_locked",
            )
        assert locked_out[0].outcome == OUTCOME_NOT_CHECKED
        warn_msgs = [r.getMessage() for r in caplog.records if "event=completion_check_error" in r.getMessage()]
        assert any(
            "task_id=t_locked" in m and "check_id=c_locked" in m and "kind=file_nonempty" in m and "error_type=OperationalError" in m
            for m in warn_msgs
        )
        assert all("secret_name" not in m and "SECRET_BODY_CONTENT" not in m for m in warn_msgs)

        # OSError during file read logs warning with errno, without path or content.
        agent.authorization_config = {"enabled": False}
        from custom_agents._ports import SANDBOX_WORKSPACE_IO_PORT

        real_io = SANDBOX_WORKSPACE_IO_PORT.require()
        monkeypatch.setattr(
            real_io,
            "file_inspect_regular",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError(errno.EIO, "I/O error on r/secret_name.txt")),
        )
        caplog.clear()
        with caplog.at_level("WARNING"):
            io_out = evaluate_completion_checks(
                [FileNonemptyCheckV1(id="c_io", path="r/secret_name.txt")],
                agent=agent,
                task_id="t_io",
            )
        assert io_out[0].outcome == OUTCOME_NOT_CHECKED
        io_warns = [r.getMessage() for r in caplog.records if "event=completion_check_error" in r.getMessage()]
        assert any(
            "task_id=t_io" in m and "check_id=c_io" in m and "kind=file_nonempty" in m and "error_type=OSError" in m and f"errno={errno.EIO}" in m
            for m in io_warns
        )
        assert all("secret_name" not in m and "SECRET_BODY_CONTENT" not in m for m in io_warns)
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_dropped_answer_when_task_ends_during_checks_leaves_task_turn_and_archive_untouched(
    tmp_path, monkeypatch
) -> None:
    """When a worker task fails or cancels while checks run, the dropped reply never touches task state, errors, turn, or archive."""
    from custom_agents.agent_runtime_state import (
        AgentRuntimeHousekeepingState,
        AgentStrandsRuntimeState,
        AgentTurnExecutionState,
    )
    from custom_agents.structured_llm_messages import StructuredAgentTurnDecision, TaskResponseAction
    from custom_agents.task_message_runtime import apply_task_processing_result
    from custom_agents.turn_action_outbox_runtime import _execute_turn_decision_outbox
    from custom_messages.contracts.control_v1 import NoOpMessage
    from custom_messages.contracts.routing_v1 import GatewayContext
    from custom_messages.enums import RequesterType
    from custom_messages.records.task_results import TaskResultUpdate
    from custom_tools.runtime_context import task_work
    from tests.broker_access_support import (
        forget_task_context_keys,
        signed_task_token,
        use_broker_authority_verifier,
    )
    from tests.task_work_support import set_agent_ref
    from ua_kernel.instance_layout import InstanceLayout
    import custom_agents.completion_checks_evaluator as eval_mod

    forget_task_context_keys()
    use_broker_authority_verifier()
    layout = InstanceLayout.at(tmp_path / "inst_drop_ended")
    layout.ensure_directories()
    monkeypatch.setenv("TEAM_INSTANCE_ROOT", str(layout.root))
    monkeypatch.setenv("AGENT_WORKSPACE_DIR", str(layout.workspaces_dir))
    tm = TaskManager(db_path=str(tmp_path / "worker_drop.db"))
    tm.set_owner_identity("worker_1", "Worker", "team-files", "CodeWritingAgent")
    token = signed_task_token("alice", team_id="team-files", roles=("member",))
    req_hdr = MessageHeader(
        from_agent_id="lead_1",
        from_routing_path="/team/team-files/agent/lead_1",
        to_routing_path="/team/team-files/agent/worker_1",
        response_routing_key="lead_1",
        agent_signature="",
    )
    req_meta = MessageMeta(
        from_agent_name="Lead",
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=True,
        gateway_context=GatewayContext(canonical_user_id="alice", task_context=token),
    )

    finalize_calls: list[Any] = []
    notify_calls: list[Any] = []
    complete_calls: list[Any] = []

    async def _identity_defaults(content: Any, _incoming: Any) -> Any:
        return content

    async def _none_async(*_a: Any, **_kw: Any) -> None:
        return None

    async def _spy_finalize(**kw: Any) -> None:
        finalize_calls.append(kw)

    async def _spy_notify(**kw: Any) -> None:
        notify_calls.append(kw)

    async def _spy_complete(tid: str, ts: str) -> None:
        complete_calls.append((tid, ts))

    monkeypatch.setattr("custom_agents.task_message_runtime.finalize_conversation_turn", _spy_finalize)

    coord = SimpleNamespace(
        begin_batch=lambda **_kw: SimpleNamespace(lease_id="lease_1"),
        update_batch_action_index=lambda *_a, **_kw: None,
        interrupt_if_requested=lambda *_a, **_kw: None,
        complete_batch=lambda *, root_task_id, batch_id, **_kw: (
            tm.runtime_operations_coordinator.project_task_state_after_batch(
                root_task_id, batch_id=batch_id, reason="batch_complete"
            )
        ),
    )
    worker = SimpleNamespace(
        id="worker_1",
        name="Worker",
        team_id="team-files",
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        named_agent_type_queue_map={},
        instance_layout=layout,
        instance_config_path=layout.root / "config.yaml",
        task_manager=tm,
        authorization_config={"enabled": False},
        data_folders=(),
        debug=None,
        stores=SimpleNamespace(
            conversation_store=None,
            conversation_compactor=None,
            conversation_artifact_offloader=None,
            conversation_summary_generator=None,
        ),
        protocol1=SimpleNamespace(work_bridge=None, custody_coordinator=None),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        strands_runtime=AgentStrandsRuntimeState(),
        turn_execution=AgentTurnExecutionState(),
        emit_activity_event=lambda **_kw: None,
        _ensure_turn_action_source_task=_none_async,
        get_runtime_coordinator=lambda: coord,
        _history_task_id_for_content=lambda inc: getattr(inc, "task_id", None),
        _apply_runtime_content_defaults=_identity_defaults,
        _validate_task_turn_llm_output=lambda **_kw: None,
        _validate_outbound_request_routing=lambda **_kw: None,
        _suppress_post_activation_plan_bypass=_none_async,
        _raise_if_stop_requested=lambda _tid: None,
        notify_context_after_turn=_spy_notify,
        _complete_task_and_schedule_aar_review=_spy_complete,
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None, debug=lambda *a, **k: None),
    )
    set_agent_ref(worker)
    real_eval = eval_mod.evaluate_completion_checks
    try:
        for mode, tid, expected_state, orig_error in (
            ("fail", "sub_drop_fail", ProgressState.FAILED, "Original failure reason"),
            ("cancel", "sub_drop_cancel", ProgressState.CANCELLED, "Stopped by requester."),
        ):
            t = Task(
                task_id=tid,
                parent_task_id="root_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Write file.",
                completion_checks=[FileNonemptyCheckV1(id="c1", path="missing.txt")],
            )
            tm.add_task(t, req_hdr, req_meta, owner_person_id="alice", protocol1_custody=True, awaiting_custody=False)
            tm.update_main_task_state(tid, ProgressState.IN_PROGRESS, "2026-10-22T04:30:00Z")
            tm.update_task_result(tid, TaskResultUpdate(errors=[orig_error]))

            def _end_during_eval(chks, *, agent, task_id, _mode=mode, _err=orig_error, **kw):
                if _mode == "fail":
                    tm.fail_task(task_id, _err, "2026-10-22T04:30:01Z", defer_archive_until_notified=True, requester_notified=False)
                else:
                    tm.cancel_task(task_id, _err, "2026-10-22T04:30:01Z", requester_notified=False)
                return real_eval(chks, agent=agent, task_id=task_id, **kw)

            monkeypatch.setattr(eval_mod, "evaluate_completion_checks", _end_during_eval)
            decision = StructuredAgentTurnDecision(
                actions=[
                    TaskResponseAction(
                        task=StructuredTaskPayload(
                            task_id=tid,
                            parent_task_id="root_1",
                            task_type=MessageMetaType.RESPONSE,
                            answer="Draft answer that must never stick!",
                        )
                    )
                ]
            )
            with task_work(tid):
                result = await _execute_turn_decision_outbox(
                    worker, decision=decision, incoming_content=t, incoming_header=req_hdr, incoming_meta=req_meta
                )
                assert isinstance(result, NoOpMessage)
                info_before = tm.get_task_info(tid)
                assert info_before is not None and info_before.state == expected_state
                await apply_task_processing_result(worker, tid, info_before, result)
            info_after = tm.get_task_info(tid)
            assert info_after is not None
            assert info_after.state == expected_state
            assert info_after.task.answer is None
            assert info_after.task.errors == [orig_error]
            assert info_after.task.completion_check_outcomes is None
            assert finalize_calls == []
            assert notify_calls == []
            assert complete_calls == []
            # Archive the deferred terminal task through real terminalization and confirm clean archive.
            tm.mark_terminal_requester_notified(tid, clear_awaiting_custody=True)
            tm.finish_task_terminalization(tid, spaced_pass=False, defer_archive_until_notified=False)
            archived = tm.get_task_from_db(tid)
            assert archived is not None
            assert archived["status"] == expected_state.value
            assert archived["main_task"].answer is None
            assert archived["main_task"].errors == [orig_error]
    finally:
        set_agent_ref(None)
        forget_task_context_keys()


@pytest.mark.asyncio
async def test_damaged_or_empty_saved_outcomes_re_evaluate_and_prepared_crash_recovers(
    tmp_path, caplog
) -> None:
    """Damaged/empty saved outbox outcomes log a warning and re-evaluate; saving moves status to dispatching for crash recovery."""
    from custom_agents.completion_checks_runtime import apply_worker_completion_checks
    from custom_agents.structured_llm_messages import TaskResponseAction

    db_path = str(tmp_path / "worker_dmg.db")
    tm = TaskManager(db_path=db_path)
    tm.set_owner_identity("worker_1", "Worker", "team-files", "CodeWritingAgent")
    hdr = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature="")
    meta = MessageMeta(from_agent_name="Lead")
    checks = [FileNonemptyCheckV1(id="c1", path="out.md")]
    t = Task(task_id="sub_dmg_1", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Work", completion_checks=checks)
    tm.add_task(t, hdr, meta, owner_person_id="alice")
    tm.update_main_task_state("sub_dmg_1", ProgressState.IN_PROGRESS, "2026-10-22T04:30:00Z")
    act = TaskResponseAction(task=StructuredTaskPayload(task_id="sub_dmg_1", parent_task_id="root_1", task_type=MessageMetaType.RESPONSE, answer="Done"))
    batch = tm.runtime_operations_coordinator.create_turn_action_batch("sub_dmg_1", [{"action_type": "task_response", "action": act.model_dump(mode="json")}])
    assert batch is not None
    rec = tm.runtime_operations_coordinator.list_turn_action_records(batch.batch_id)[0]

    # Empty or corrupted saved side_effects must trigger re-evaluation with a warning log.
    for bad_value in ([], [{"id": "c1", "kind": "file_nonempty", "outcome": "bogus"}], [{"id": "other", "kind": "file_nonempty", "outcome": "passed"}]):
        tm.runtime_operations_coordinator.mark_turn_action_record(
            rec.action_id, status="prepared", phase="validate", side_effects={"completion_check_outcomes": bad_value}
        )
        eval_calls = {"n": 0}

        def _eval(chks, **kw):
            eval_calls["n"] += 1
            return (make_completion_check_outcome("c1", CHECK_KIND_FILE_NONEMPTY, OUTCOME_FAILED, reason="File is empty."),)

        caplog.clear()
        with caplog.at_level("WARNING"):
            out, dropped = await apply_worker_completion_checks(
                SimpleNamespace(task_manager=tm),
                incoming_content=t,
                content=act.task.to_task(),
                record=tm.runtime_operations_coordinator.get_turn_action_record(rec.action_id),
                is_completed=True,
                evaluate_fn=_eval,
            )
        assert not dropped
        assert eval_calls["n"] == 1
        assert out.task_state[-1][0] == ProgressState.PARTIAL
        assert any("event=completion_checks_saved_outcomes_invalid" in r.getMessage() and "task_id=sub_dmg_1" in r.getMessage() for r in caplog.records)

    # Simulate crash immediately after apply_worker_completion_checks saved outcomes (still phase='validate').
    tm_after = TaskManager(db_path=db_path)
    tm_after.set_owner_identity("worker_1", "Worker", "team-files", "CodeWritingAgent")
    tm_after.runtime_snapshot_coordinator.restore_runtime_state()
    recovered = tm_after.runtime_operations_coordinator.get_turn_action_record(rec.action_id)
    assert recovered is not None
    assert recovered.status == "retry_scheduled"
    assert len(tm_after.runtime_operations_coordinator.due_turn_action_retry_records()) == 1


@pytest.mark.asyncio
async def test_adopt_late_work_preserves_completion_checks_outcomes(tmp_path) -> None:
    """Adopting a late completed or partial worker result keeps its completion_checks on the requester's task.result."""
    from datetime import datetime, timezone
    from custom_messages.wire.models import CustodyDecideBodyDecisionAdoptLateWork, TaskResultBody
    from storage.command_outcomes import CommandOutcome
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.team_custody_repository import NewDurableOutboxEntry, NewTaskCustodyRequest, TeamCustodyRepository
    from team_services.custody_operations import CustodyOperations, _SenderContext

    repo = TeamCustodyRepository(StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "custody.db"))))
    now = datetime(2026, 10, 22, 4, 30, 0, tzinfo=timezone.utc)
    repo.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id="team", task_id="sub_late_1", root_task_id="root_1", parent_task_id="root_1",
            request_id="req_1", task_number=1, origin="delegation", requester_id="lead_1",
            requester_target="agent", target_kind="pool", target_id="CodeWritingAgent",
            dispatch_message_id="msg_req_1", authority_token=None, person_ref="alice",
            schedule_id=None, objective_id=None, copy_expires_at=None, now=now,
            delivery_ref=None, conversation_id="conv_1",
        )
    )
    repo.process_claim(
        team_id="team", task_id="sub_late_1", claimant_agent_id="worker_1", claimant_runtime_id="rt_1",
        claimant_agent_type="CodeWritingAgent", claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"CodeWritingAgent"}), claimant_session_role="worker",
        custody_window={"type": "host_record", "until": "2026-10-22T05:00:00Z"}, now=now,
    )
    repo.record_task_handback_copy(
        team_id="team", task_id="sub_late_1", sender_agent_id="worker_1", disposition="interrupted",
        reason="restarted", handback_custody_token=1, handback_id="hb_1", now=now,
    )
    repo.process_claim(
        team_id="team", task_id="sub_late_1", claimant_agent_id="worker_2", claimant_runtime_id="rt_2",
        claimant_agent_type="CodeWritingAgent", claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({"CodeWritingAgent"}), claimant_session_role="worker",
        custody_window={"type": "host_record", "until": "2026-10-22T05:00:00Z"}, now=now,
    )
    late_checks = [
        {"id": "report", "kind": "file_nonempty", "outcome": "passed"},
        {"id": "metrics", "kind": "json_file", "outcome": "failed", "reason": "File is not valid JSON."},
    ]
    repo.record_task_result_copy(
        team_id="team", task_id="sub_late_1", sender_agent_id="worker_1", sender_is_team_services=False,
        outcome_state="partial", outcome_custody_token=1,
        result_body={
            "task_id": "sub_late_1", "sequence": 1,
            "outcome": {"state": "partial", "custody_token": 1, "answer": {"form": "text", "text": "Late result."}, "missing": "Completion checks failed: metrics"},
            "completion_checks": late_checks,
        },
        primary_message_id="01928f3a-7b2c-7708-8000-000000000708",
        copy_message_id="01928f3a-7b2c-7708-8000-000000000709",
        now=now,
    )

    captured: list[dict[str, Any]] = []

    def _prep(**kw):
        captured.append(kw)
        idx = len(captured)
        return NewDurableOutboxEntry(
            message_id=f"01928f3a-7b2c-7708-8000-{idx:012d}", owner_scope="team_services:team",
            team_id=kw["team"], kind=kw["kind"], primary_subject=f"ua.v1.team.inbox.{kw['audience']['id']}",
            primary_headers={}, primary_frame_text=json.dumps({"body": kw["body"]}),
            primary_idempotency_key=f"idem_{idx}", created_at_utc=now, expires_at_utc=now, effective_expires_at_utc=now,
        )

    outbox_stub = SimpleNamespace(prepare_entry=_prep)
    custody_stub = SimpleNamespace(
        repository=repo, _outbox_fn=lambda: outbox_stub, _installation_fn=lambda: "inst1",
        build_forward_stop_entry=lambda old_row, *, stop_id, cascade, reason: _prep(
            kind="task.stop", team="team", body={"task_id": old_row.task_id, "stop_id": stop_id, "reason": reason},
            audience={"installation": "inst1", "team": "team", "target": "agent", "id": old_row.holder_agent_id or "worker_2"},
        ),
        _sync_view_best_effort=lambda *_a, **_kw: asyncio.sleep(0),
        _publish_entry_best_effort=lambda *_a, **_kw: asyncio.sleep(0),
        _blobs=None,
    )
    ops = CustodyOperations(
        team_id="team", custody_service=custody_stub, people=None,
        records_fn=lambda: None, trust_fn=lambda: None, clock=lambda: now,
    )
    row = repo.get("team", "sub_late_1")
    reply = await ops._handle_adopt_late_work(
        verified=SimpleNamespace(frame=SimpleNamespace(message_id="cmd_1", idempotency_key="cmd_idem_1", issuer=SimpleNamespace(agent="lead_1", runtime="lead_rt")), authority=None),
        sender=_SenderContext(agent_id="lead_1", is_gateway=False, is_lead=True, is_worker=False, agent_type="TeamArchitect"),
        row=row, task_id="sub_late_1", seen_custody_token=row.custody_token,
        decision=CustodyDecideBodyDecisionAdoptLateWork(type="adopt_late_work", late_message_id="01928f3a-7b2c-7708-8000-000000000708", stop_current=True),
        outcome=CommandOutcome(team_id="team", retry_key="cmd_idem_1", person_id="lead_1", kind="custody.decide", body_digest="a" * 64, now=now, reply_for=lambda _r: {"outcome": "applied", "message": "ok"}),
        now=now,
    )
    assert reply["outcome"] == "applied"
    emitted = [e["body"] for e in captured if e["kind"] == "task.result"]
    assert len(emitted) == 1
    assert emitted[0]["completion_checks"] == late_checks
    TaskResultBody.model_validate(emitted[0])


@pytest.mark.parametrize("state", ["failed", "cancelled", "paused", "yielded", "rejected"])
def test_protocol_19_forbids_completion_checks_on_non_completed_or_partial_result(state: str) -> None:
    """Wire contract refuses completion_checks on failed, cancelled, paused, yielded, and rejected task.result frames."""
    frame = mc_fixtures.example_frame("task.result", state)
    frame["body"]["completion_checks"] = [{"id": "report", "kind": "file_nonempty", "outcome": "passed"}]
    with pytest.raises(FrameRefused) as exc_info:
        mc_fixtures.verify(mc_fixtures.resign(frame), frame)
    assert exc_info.value.code == "invalid_body"


def test_forward_result_to_person_and_forwarded_result_refused_on_builder_and_decoders() -> None:
    """Builder and decoder refuse completion_checks with forward_result_to_person; result decoder drops checks on forwarded answers."""
    from custom_agents.protocol1_delegation import decode_task_result_body_to_envelope
    from custom_agents.protocol1_work import TaskRequestBindingError, decode_task_request_envelope
    from custom_messages.wire.models import TaskResultBody

    with pytest.raises(ValueError, match="forward_result_to_person"):
        build_delegated_task_request_body(
            task_id="sub_both", target_kind="pool", target_id="CodeWritingAgent", instructions="Do work",
            root_task_id="root_1", parent_task_id="root_1", reply_target="agent", reply_id="lead_1",
            origin="delegation", decisions_ahead=[{"decision_id": "dec_1", "kind": "forward_result_to_person"}],
            completion_checks=[FileNonemptyCheckV1(id="c1", path="out.md")],
        )

    req = mc_fixtures.example_frame("task.request", "delegation-with-completion-checks")
    req["body"]["work"]["decisions_ahead"] = [{"decision_id": "dec_1", "kind": "forward_result_to_person"}]
    verified_req = mc_fixtures.verify(mc_fixtures.resign(req), req)
    with pytest.raises(TaskRequestBindingError, match="forward_result_to_person"):
        decode_task_request_envelope(verified_req, receiver_agent_id="worker_1")

    res = mc_fixtures.example_frame("task.result", "completed")
    res["body"]["outcome"]["answer"]["forwarded_from_task_id"] = "other_sub_1"
    res["body"]["completion_checks"] = [{"id": "report", "kind": "file_nonempty", "outcome": "passed"}]
    verified_res = mc_fixtures.verify(mc_fixtures.resign(res), res)
    decoded = decode_task_result_body_to_envelope(
        TaskResultBody.model_validate(verified_res.body),
        message_id=verified_res.frame.message_id,
        idempotency_key=verified_res.frame.idempotency_key,
        sender_agent_id="worker_1",
        sender_runtime_id="rt_1",
        receiver_agent_id="lead_1",
        issued_at="2026-10-22T04:35:00Z",
    )
    assert decoded.envelope.msg_content.answer.forwarded_from_task_id == "other_sub_1"
    assert decoded.completion_check_outcomes == ()
    assert decoded.envelope.msg_content.completion_check_outcomes is None


@pytest.mark.asyncio
async def test_context_engine_and_subtask_creation_transport_wiring(tmp_path) -> None:
    """Real callers wire DefaultContextEngine prompt section, clear outcomes in _create_subtask_request, and clear outcomes in task_request_transport_copy."""
    import logging
    from custom_agents.context_engine.base import ContextAssemblyRequest
    from custom_agents.context_engine.default import ContextEngineAdapters, DefaultContextEngine
    from custom_agents.delegation_runtime import _create_subtask_request
    from custom_agents.task_transport import task_request_transport_copy
    from custom_messages.enums import RequesterType

    checks = [FileNonemptyCheckV1(id="report", path="reports/summary.md")]
    seeded_outcomes = [make_completion_check_outcome("report", CHECK_KIND_FILE_NONEMPTY, OUTCOME_PASSED)]

    # 1. DefaultContextEngine injects completion_checks on delegated worker turn, not on peer-question turn.
    tm = TaskManager(db_path=str(tmp_path / "wire_ce.db"))
    tm.set_owner_identity("worker_1", "Worker", "team", "CodeWritingAgent")
    hdr = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature="")
    meta = MessageMeta(from_agent_name="TeamArchitect", requester_type=RequesterType.AGENT_REQUESTER)
    delegated = Task(task_id="sub_ce_1", parent_task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Write report.", completion_checks=checks)
    tm.add_task(delegated, hdr, meta, owner_person_id="alice")
    engine = DefaultContextEngine(
        agent_id="worker_1", logger=logging.getLogger("test.ce"), task_manager=tm,
        conversation_store=None, conversation_compactor=None,
        adapters=ContextEngineAdapters(
            build_request_time_context=lambda _m: "", build_request_conversation_context=lambda _m, _p=None: "",
            build_team_routing_prompt_context=lambda: "", verified_person_of=lambda _m: None,
        ),
        is_team_lead=False, model=SimpleNamespace(count_tokens=lambda msgs, **_kw: max(1, len(str(msgs)) // 4)),
    )
    assembly = engine.assemble(
        ContextAssemblyRequest(incoming_content=delegated, incoming_header=hdr, incoming_meta=meta, identity_meta=meta, execution_task_id="sub_ce_1", incoming_message_json="{}")
    )
    assert "completion_checks" in [s.name for s in assembly.sections]
    peer_meta = meta.model_copy(update={"peer_edge": {"answering_peer_question": True}})
    peer_assembly = engine.assemble(
        ContextAssemblyRequest(incoming_content=delegated, incoming_header=hdr, incoming_meta=peer_meta, identity_meta=peer_meta, execution_task_id="sub_ce_1", incoming_message_json="{}")
    )
    assert "completion_checks" not in [s.name for s in peer_assembly.sections]

    # 2. task_request_transport_copy clears any completion_check_outcomes while preserving completion_checks.
    dirty_task = delegated.model_copy(update={"completion_check_outcomes": seeded_outcomes})
    copied = task_request_transport_copy(dirty_task)
    assert copied.completion_checks == checks
    assert copied.completion_check_outcomes is None

    # 3. _create_subtask_request clears completion_check_outcomes on outbound subtask creation.
    from custom_agents.agent_runtime_state import (
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentStoreRegistry,
    )
    from custom_messages.contracts.envelope_v1 import CommsMessage
    from custom_tools.runtime_context import task_work

    lead_tm = TaskManager(db_path=str(tmp_path / "wire_lead.db"))
    lead_tm.set_owner_identity("lead_1", "TeamArchitect", "team", "TeamArchitect")
    lead_hdr = MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", agent_signature="")
    lead_meta = MessageMeta(from_agent_name="User")
    lead_tm.add_task(Task(task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Parent"), lead_hdr, lead_meta, owner_person_id="alice")
    lead_agent = SimpleNamespace(
        id="lead_1", name="TeamArchitect", team_id="team", is_team_lead=True,
        named_agent_type="TeamArchitect", named_agent_type_queue_map={"CodeWritingAgent": "team_CodeWritingAgent"},
        task_manager=lead_tm,
        stores=AgentStoreRegistry(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        protocol1=AgentProtocol1Collaborators(),
        _validate_outbound_request_routing=lambda **_kw: None,
        logger=logging.getLogger("test.lead"),
    )
    created_sub = Task(
        task_id="sub_new_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Write report.",
        completion_checks=checks,
        completion_check_outcomes=seeded_outcomes,
    )
    with task_work("root_1"):
        created_info = await _create_subtask_request(
            lead_agent,
            CommsMessage(msg_content=created_sub, msg_meta=MessageMeta(to_named_agent_type="CodeWritingAgent")),
            attachment_ids=[],
        )
    assert created_info is not None
    assert created_info.task.completion_checks == checks
    assert created_info.task.completion_check_outcomes is None
    stored_sub = lead_tm.get_task_info(created_info.task.task_id)
    assert stored_sub is not None and stored_sub.task.completion_check_outcomes is None
