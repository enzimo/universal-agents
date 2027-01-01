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
    from custom_agents.turn_action_outbox_runtime import (
        _execute_turn_action_record,
        _execute_turn_decision_outbox,
    )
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
            logger=SimpleNamespace(
                info=lambda *a, **k: None,
                warning=lambda *a, **k: None,
                error=lambda *a, **k: None,
                debug=lambda *a, **k: None,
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
        # 1. Failed check + crash/retry before publish: evaluates ONCE off the event loop, saves outcomes on
        # the outbox record, and on restart replay reuses the saved outcomes even if the file is fixed later!
        t_replay = Task(
            task_id="sub_replay_1",
            parent_task_id="root_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write summary and metrics.",
            completion_checks=checks,
        )
        tm.add_task(t_replay, req_hdr, req_meta, owner_person_id="alice")
        tm.update_main_task_state("sub_replay_1", ProgressState.IN_PROGRESS, "2026-10-22T04:30:00Z")
        batch = tm.runtime_operations_coordinator.create_turn_action_batch(
            "sub_replay_1", [{"action_type": "task_response", "payload": {}}]
        )
        assert batch is not None
        replay_records = tm.runtime_operations_coordinator.list_turn_action_records(batch.batch_id)
        assert len(replay_records) == 1
        replay_action_id = replay_records[0].action_id
        act_replay = TaskResponseAction(
            task=StructuredTaskPayload(
                task_id="sub_replay_1",
                parent_task_id="root_1",
                task_type=MessageMetaType.RESPONSE,
                answer="All done!",
            )
        )
        fail_next_publish["flag"] = True
        with pytest.raises(ConnectionError, match="transient publish failure"):
            with task_work("sub_replay_1"):
                await _execute_turn_action_record(
                    worker,
                    record_id=replay_action_id,
                    action=act_replay,
                    incoming_content=t_replay,
                    incoming_header=req_hdr,
                    incoming_meta=req_meta,
                )
        assert len(eval_calls) == 1
        assert eval_calls[0][1] != main_thread
        assert sent_envelopes == []

        # Now create metrics.json on disk and restart the worker from SQLite before replaying the same action.
        (alice_dir / "reports" / "metrics.json").write_text('{"total": 99}', encoding="utf-8")
        restarted_tm = TaskManager(db_path=db_path)
        restarted_tm.set_owner_identity("worker_1", "Worker", "team-files", "CodeWritingAgent")
        restarted_tm.runtime_snapshot_coordinator.restore_runtime_state()
        restarted_worker = _make_worker(restarted_tm)
        set_agent_ref(restarted_worker)
        with task_work("sub_replay_1"):
            out_replay = await _execute_turn_action_record(
                restarted_worker,
                record_id=replay_action_id,
                action=act_replay,
                incoming_content=t_replay,
                incoming_header=req_hdr,
                incoming_meta=req_meta,
            )
        # Evaluator was NOT called a second time; saved failed outcome was sent once as PARTIAL!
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
async def test_lead_comparison_digest_history_summary_and_passed_on_result(
    tmp_path, monkeypatch
) -> None:
    """Lead compares outcomes against its requested list, renders one shared summary/history line and compact digest ids, and preserves partial on forward_subtask."""
    from custom_agents.completion_checks_runtime import (
        compare_completion_check_outcomes,
        completion_checks_text,
    )
    from custom_agents.task_message_runtime import _handle_task_response
    from custom_agents.work_ledger import LABEL_KIND_SUBTASK, WorkLedger
    from custom_agents.work_ledger_digest import _format_label_line
    from custom_agents.work_ledger_effects import LedgerEffectContext, _handle_delegated_resolved
    from custom_agents.worker_mediation import resolve_forwarded_subtask_answer
    from storage.work_ledger_sql import WorkLedgerChanges, WorkLedgerLabelAllocation, WorkLedgerTaskUpsert

    expected = [
        FileNonemptyCheckV1(id="report", path="reports/summary.md"),
        JsonFileCheckV1(id="metrics", path="reports/metrics.json", required_keys=("total",)),
    ]
    expected_keys = [(c.id, c.kind) for c in expected]

    # 1. Comparison: keeps matches, drops unrequested ids, turns wrong kind and missing (older worker or failed task) into not_checked.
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

    # Older worker or worker reporting a failure sends no outcomes -> every check is not_checked with neutral reason.
    compared_missing = compare_completion_check_outcomes(expected_keys, ())
    assert all(
        o.outcome == OUTCOME_NOT_CHECKED and o.reason == "No outcome came with the result."
        for o in compared_missing
    )

    # Passed wording states only what code verified (never 'the work is right').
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

    # 2. Lead _handle_task_response compares outcomes, drops unrequested ids, renders shared text in summary
    # and history without duplicating failed-check text under Missing, and omits unused details['completion_checks'].
    lead_tm = TaskManager(db_path=str(tmp_path / "lead.db"))
    lead_tm.set_owner_identity("lead_1", "TeamArchitect", "team", "TeamArchitect")
    lead_hdr = MessageHeader(from_agent_id="gateway", to_routing_path="lead_1", agent_signature="")
    lead_meta = MessageMeta(from_agent_name="User")
    parent = Task(task_id="root_1", task_type=MessageMetaType.REQUEST, problem_statement="Prepare report.")
    lead_tm.add_task(parent, lead_hdr, lead_meta, owner_person_id="alice")
    lead_tm.update_main_task_state("root_1", ProgressState.WAITING, "2026-10-22T04:30:00Z")

    sub = Task(
        task_id="sub_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Write summary and metrics.",
        completion_checks=expected,
    )
    sub_hdr = MessageHeader(from_agent_id="lead_1", to_routing_path="worker_1", agent_signature="")
    sub_meta = MessageMeta(from_agent_name="TeamArchitect", to_agent_name="worker_1")
    lead_tm.add_subtask("root_1", sub, sub_hdr, sub_meta)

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
            replay_event_id=None,
        ),
        resume_parent_task_if_ready=_resume,
        logger=SimpleNamespace(
            info=lambda *a, **k: None,
            warning=lambda *a, **k: None,
            error=lambda *a, **k: None,
            debug=lambda *a, **k: None,
        ),
    )
    worker_resp = Task(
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
    )
    resp_hdr = MessageHeader(from_agent_id="worker_1", to_routing_path="lead_1", agent_signature="")
    resp_meta = MessageMeta(from_agent_name="worker_1")
    await _handle_task_response(lead_agent, worker_resp, resp_hdr, resp_meta, from_runtime_mailbox=True)

    sub_info = lead_tm.get_task_info("sub_1")
    assert sub_info is not None and sub_info.state == ProgressState.PARTIAL
    assert [o.id for o in (sub_info.task.completion_check_outcomes or ())] == ["report", "metrics"]
    assert resumed_parents == ["root_1"]

    summary_md = lead_tm.summarize_task_history_markdown("root_1")
    assert "Completion checks:" in summary_md
    assert "`report` (file_nonempty) passed (the file exists and is not empty)" in summary_md
    assert "`metrics` (json_file) failed: File is not valid JSON." in summary_md
    assert "extra" not in summary_md

    parent_entries = lead_tm.get_task_history_entries("root_1", limit=None)
    partial_entry = next(e for e in parent_entries if "finished partially" in e.summary)
    assert "`report` (file_nonempty) passed (the file exists and is not empty)" in partial_entry.summary
    assert "`metrics` (json_file) failed: File is not valid JSON." in partial_entry.summary
    # Failed check reason appears once (under Completion checks, not duplicated under Missing).
    assert "Missing:" not in partial_entry.summary
    assert "completion_checks" not in (partial_entry.details or {})

    # 3. WorkLedger effects + digest (8 checks with last failed, older worker, wrong kind, failed without reason) + forward_subtask.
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
    eight_meta = [
        *[{"id": f"section-{i}", "kind": "file_nonempty"} for i in range(7)],
        {"id": "metrics", "kind": "json_file"},
    ]
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root_1",
                    root_task_id="root_1",
                    person_ref="alice",
                    state="open",
                    intent_text="Prepare report.",
                    now="2026-10-22T04:30:00Z",
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_1",
                    state="open",
                    summary="Write summary and metrics.",
                    metadata={"completion_checks": [{"id": "report", "kind": "file_nonempty"}, {"id": "metrics", "kind": "json_file"}]},
                    now="2026-10-22T04:30:00Z",
                ),
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_8",
                    state="open",
                    summary="Eight checks with last failed.",
                    metadata={"completion_checks": eight_meta},
                    now="2026-10-22T04:30:00Z",
                ),
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_18",
                    state="open",
                    summary="Older worker.",
                    metadata={"completion_checks": [{"id": "report", "kind": "file_nonempty"}]},
                    now="2026-10-22T04:30:00Z",
                ),
                WorkLedgerLabelAllocation(
                    task_id="root_1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub_edge",
                    state="open",
                    summary="Wrong kind and failed without reason.",
                    metadata={
                        "completion_checks": [
                            {"id": "report", "kind": "file_nonempty"},
                            {"id": "metrics", "kind": "json_file"},
                        ]
                    },
                    now="2026-10-22T04:30:00Z",
                ),
            ),
        )
    )
    ledger.apply_changes(changes)
    ledger.apply_changes(
        _handle_delegated_resolved(
            LedgerEffectContext(
                kind="task.result",
                effect="delegated_resolved",
                event_id="ev_res_8",
                task_id="root_1",
                message_id="msg_res_8",
                now="2026-10-22T04:35:00Z",
                body={
                    "task_id": "sub_8",
                    "outcome": {"state": "partial", "answer": {"form": "text", "text": "Done."}, "missing": "metrics failed"},
                    "completion_checks": [
                        *[{"id": f"section-{i}", "kind": "file_nonempty", "outcome": "passed"} for i in range(7)],
                        {"id": "metrics", "kind": "json_file", "outcome": "failed", "reason": "File is not valid JSON."},
                    ],
                },
            )
        )
    )
    ledger.apply_changes(
        _handle_delegated_resolved(
            LedgerEffectContext(
                kind="task.result",
                effect="delegated_resolved",
                event_id="ev_res_18",
                task_id="root_1",
                message_id="msg_res_18",
                now="2026-10-22T04:35:00Z",
                body={"task_id": "sub_18", "outcome": {"state": "completed", "answer": {"form": "text", "text": "Done."}}},
            )
        )
    )
    ledger.apply_changes(
        _handle_delegated_resolved(
            LedgerEffectContext(
                kind="task.result",
                effect="delegated_resolved",
                event_id="ev_res_edge",
                task_id="root_1",
                message_id="msg_res_edge",
                now="2026-10-22T04:35:00Z",
                body={
                    "task_id": "sub_edge",
                    "outcome": {"state": "partial", "answer": {"form": "text", "text": "Done."}, "missing": "metrics failed"},
                    "completion_checks": [
                        {"id": "report", "kind": "json_file", "outcome": "passed"},  # wrong kind
                        {"id": "metrics", "kind": "json_file", "outcome": "failed"},  # no reason
                        {"id": "extra", "kind": "file_nonempty", "outcome": "passed"},  # unrequested
                    ],
                },
            )
        )
    )

    row_8 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub_8", task_id="root_1")
    assert row_8 is not None
    digest_line_8 = _format_label_line(row_8, task_label_map={"root_1": "T1"}, current_task_id="root_1")
    assert "checks: failed: metrics; 7 passed" in digest_line_8

    row_18 = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub_18", task_id="root_1")
    assert row_18 is not None
    digest_line_18 = _format_label_line(row_18, task_label_map={"root_1": "T1"}, current_task_id="root_1")
    assert "checks: not checked: report" in digest_line_18

    row_edge = ledger.get_label_by_record_id(label_kind=LABEL_KIND_SUBTASK, record_id="sub_edge", task_id="root_1")
    assert row_edge is not None
    digest_line_edge = _format_label_line(row_edge, task_label_map={"root_1": "T1"}, current_task_id="root_1")
    assert "checks: failed: metrics; not checked: report" in digest_line_edge
    assert "extra" not in digest_line_edge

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
