"""Phase 4 Step 5 (CP5): Protocol 1 steering & intent codecs and senders.

Covers:
- ``build_task_account_body`` for ``immediate`` and ``safe_point`` stages (tool_id
  sanitization, held_actions, assumptions, checkpoint, note bounds, schema validation);
- ``build_delegated_task_request_body`` & ``decode_task_request_envelope`` round-tripping
  ``work.intent`` (implicit v0, explicit v>=1, C06 2000-char cap);
- ``build_task_result_body`` & ``decode_delegated_task_result`` round-tripping
  ``intent_version`` and ``steering_seen``;
- ``AgentProtocol1WorkBridge`` senders: ``send_task_account`` (copy-first to ``work.team``
  + primary to ``work.control.<requester>`` + idempotent retry reuse),
  ``send_task_progress(..., steering_seen=...)``,
  ``send_delegated_task_request(..., intent_version=..., intent_text=...)``,
  ``send_delegated_task_result(..., intent_version=..., steering_seen=...)``, and
  ``send_task_result(..., intent_version=..., steering_seen=...)``.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from custom_agents.protocol1_delegation import (
    NOTE_TEXT_MAX,
    build_delegated_task_request_body,
    build_task_account_body,
    decode_delegated_task_result,
    decode_task_account,
    sanitize_wire_tool_id,
)
from custom_agents.protocol1_work import (
    AgentProtocol1WorkBridge,
    build_task_result_body,
    decode_task_request_envelope,
)
from custom_agents.thread_records import (
    DEFAULT_THREAD_TOPOLOGY,
    TaskThreadRecordRow,
    ThreadRecordChanges,
)
from custom_messages.contracts.redispatch_v1 import DispatchedActionNoteV1
from custom_messages.contracts.runtime_snapshot_v3 import RuntimeSnapshotV3
from custom_messages.contracts.task_v1 import Task, TaskAnswer
from custom_messages.enums import MessageMetaType, ProgressState
from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.frame import Receiver, body_model, verify_frame
from custom_messages.wire.kinds import KINDS
from custom_transport.protocol1.durable_outbox import Protocol1DurableOutbox, sign_durable_frame
from storage.config import SqliteStorageSettings, StorageSettings
from storage.protocol1_durable_repository import Protocol1DurableOutboxRepository
from storage.protocol1_replay_ledger import Protocol1ReplayLedger
from storage.runtime_state_repository import create_runtime_state_repository
from tests.test_protocol1_durable_receiver import (
    INSTALLATION,
    TEAM,
    _FakeClock,
)
from tests.test_protocol1_trust_kernel import example_identity
from tests import message_contract_support as fixtures


def _identities() -> tuple[Any, Any, Any]:
    store = fixtures.trust_store()
    store.partition_count = 8
    lead_id = example_identity("lead-host-1", "test-lead-key-1", 3, sessions={"lead": "s-lead-1"})
    worker_id = example_identity(
        "worker-host-1", "test-worker-key-1", 3, sessions={"researcher-2": "s-researcher-2-1"}
    )
    return store, lead_id, worker_id


class _RecordingJS:
    def __init__(self) -> None:
        self.published: list[tuple[str, dict[str, Any]]] = []

    async def publish(
        self,
        subject: str,
        payload: bytes,
        headers: Optional[dict[str, str]] = None,
        **_kwargs: Any,
    ) -> Any:
        _ = headers
        self.published.append((subject, json.loads(payload.decode("utf-8"))))
        return SimpleNamespace(stream="UA1_TEST", seq=len(self.published))


def test_build_task_account_body_immediate_and_safe_point_schema_valid() -> None:
    """CP5: build_task_account_body produces schema-valid immediate and safe_point bodies."""

    assert sanitize_wire_tool_id("fn:web_search") == "fn:web_search"
    assert sanitize_wire_tool_id("send_email") == "fn:send_email"
    assert sanitize_wire_tool_id("HTTP:Fetch/API") == "http:fetch_api"
    assert sanitize_wire_tool_id("unknown:My Tool!") == "fn:unknown_my_tool_"

    checkpoint = {
        "sha256": "A" * 43,
        "size": 512,
        "media_type": "application/json",
        "name": "checkpoint.json",
    }
    immediate = build_task_account_body(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=1,
        stage_type="immediate",
        current_step="Running US data aggregation",
        checkpoint=checkpoint,
        tools_in_progress=["python_repl", "fn:python_repl", "http:fetch_prices"],
        held_actions=[
            DispatchedActionNoteV1(
                action_id="act_1",
                action_type="Send Email",
                status="held_back",
                summary="Holding draft email to client",
            ),
            {
                "action_id": "act_2",
                "action_type": "write_file",
                "state": "dispatched",
                "summary": "Wrote draft.md",
            },
        ],
        assumptions=[
            {"assumption_id": "asm_q3", "text": "Using Q3 numbers", "affects": ["charts", "summary"]},
            {"text": "Ignoring empty id fallback"},
            {"assumption_id": "empty_text", "text": "   "},
        ],
    )
    KINDS["task.account"].body_model.validate_python(immediate)
    assert immediate["stage"]["type"] == "immediate"
    assert immediate["stage"]["tools_in_progress"] == ["fn:python_repl", "http:fetch_prices"]
    assert len(immediate["stage"]["held_actions"]) == 2
    assert immediate["stage"]["held_actions"][0]["state"] == "held"
    assert immediate["stage"]["held_actions"][1]["state"] == "sent"
    assert len(immediate["stage"]["assumptions"]) == 2
    assert immediate["stage"]["checkpoint"] == checkpoint

    safe_point = build_task_account_body(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=2,
        stage_type="safe_point",
        note="x" * (NOTE_TEXT_MAX + 300),
    )
    KINDS["task.account"].body_model.validate_python(safe_point)
    assert safe_point["stage"]["type"] == "safe_point"
    assert len(safe_point["stage"]["note"]) == NOTE_TEXT_MAX

    blank_safe = build_task_account_body(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=3,
        stage_type="safe_point",
        note="   ",
    )
    KINDS["task.account"].body_model.validate_python(blank_safe)
    assert blank_safe["stage"]["note"]

    with pytest.raises(ValueError, match="Unsupported task.account stage_type"):
        build_task_account_body(
            task_id="sub_1",
            steer_id="hold:ps_1:sub_1",
            sequence=4,
            stage_type="invalid",  # type: ignore[arg-type]
        )


def test_c24_held_actions_dispatching_and_invalid_action_id(caplog: pytest.LogCaptureFixture) -> None:
    """C24: 'dispatching' and unknown action statuses map to 'outcome_unknown', and invalid action_ids drop with a warning."""

    caplog.set_level("WARNING")
    body = build_task_account_body(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=1,
        stage_type="immediate",
        held_actions=[
            DispatchedActionNoteV1(
                action_id="act_dispatching",
                action_type="send_email",
                status="dispatching",
                summary="Email dispatch in flight",
            ),
            DispatchedActionNoteV1(
                action_id="act_mystery",
                action_type="send_email",
                status="unrecognized_status",
                summary="Mystery status",
            ),
            {
                "action_id": "act_map_dispatching",
                "action_type": "http_post",
                "status": "dispatching",
                "summary": "POST in flight",
            },
            DispatchedActionNoteV1(
                action_id="invalid id with spaces and !@#",
                action_type="send_email",
                status="held_back",
                summary="Should be dropped cleanly",
            ),
            {
                "action_id": "x" * 200,
                "action_type": "write_file",
                "status": "held",
                "summary": "Overlong id should be dropped cleanly",
            },
        ],
    )
    KINDS["task.account"].body_model.validate_python(body)
    encoded = body["stage"]["held_actions"]
    assert [(a["action_id"], a["state"]) for a in encoded] == [
        ("act_dispatching", "outcome_unknown"),
        ("act_mystery", "outcome_unknown"),
        ("act_map_dispatching", "outcome_unknown"),
    ]
    assert "protocol1_held_action_invalid_id" in caplog.text


def test_work_intent_and_task_result_intent_version_steering_seen_roundtrip(tmp_path: Path) -> None:
    """CP5 + C06: work.intent (capped at 2000 chars) and task.result(intent_version, steering_seen) round-trip cleanly."""

    _ = tmp_path
    clock = _FakeClock()
    store, lead_id, worker_id = _identities()

    oversized_intent = "Focus on Q4 US revenue. " * 200
    assert len(oversized_intent) > NOTE_TEXT_MAX

    req_body = build_delegated_task_request_body(
        task_id="sub_1",
        target_kind="agent",
        target_id="researcher-2",
        instructions="Build the Q4 US summary table.",
        root_task_id="root_1",
        parent_task_id="root_1",
        reply_target="agent",
        reply_id="lead",
        intent_version=0,
        intent_text=oversized_intent,
    )
    body_model("task.request")[0].validate_python(req_body)
    assert req_body["work"]["intent"]["version"] == 0
    assert len(req_body["work"]["intent"]["text"]) <= NOTE_TEXT_MAX

    signed_req = sign_durable_frame(
        identity=lead_id,
        kind="task.request",
        team=TEAM,
        body=req_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "researcher-2"},
        issued_at=clock.now,
        agent="lead",
    )
    verified_req = verify_frame(
        signed_req.frame_text.encode("utf-8"),
        trust=store,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "researcher-2", worker_id.runtime),
        arrived_on=signed_req.subject,
        now=clock.now,
        replay=lambda _key: None,
    )
    decoded_req = decode_task_request_envelope(verified_req, receiver_agent_id="researcher-2")
    assert decoded_req.intent_version == 0
    assert decoded_req.intent_text == req_body["work"]["intent"]["text"]
    assert decoded_req.envelope.msg_meta is not None
    assert decoded_req.envelope.msg_meta.request_intent_version == 0
    assert decoded_req.envelope.msg_meta.request_intent_text == req_body["work"]["intent"]["text"]

    # Round-trip task.result with intent_version + steering_seen.
    task = Task(
        task_id="sub_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, "2026-12-06T12:00:00Z")],
        answer=TaskAnswer(answer="Done with Q4 US summary."),
    )
    result_body = build_task_result_body(
        task=task,
        delivery_ref=None,
        custody_version=2,
        sequence=1,
        require_delivery_ref=False,
        intent_version=3,
        steering_seen="decide:ps_1:sub_1",
    )
    body_model("task.result")[0].validate_python(result_body)
    assert result_body["intent_version"] == 3
    assert result_body["steering_seen"] == "decide:ps_1:sub_1"

    signed_res = sign_durable_frame(
        identity=worker_id,
        kind="task.result",
        team=TEAM,
        body=result_body,
        audience={"installation": INSTALLATION, "team": TEAM, "target": "agent", "id": "lead"},
        issued_at=clock.now + timedelta(seconds=5),
        agent="researcher-2",
    )
    verified_res = verify_frame(
        signed_res.frame_text.encode("utf-8"),
        trust=store,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", lead_id.runtime),
        arrived_on=signed_res.subject,
        now=clock.now + timedelta(seconds=5),
        replay=lambda _key: None,
    )
    decoded_res = decode_delegated_task_result(verified_res, receiver_agent_id="lead")
    assert decoded_res.intent_version == 3
    assert decoded_res.steering_seen == "decide:ps_1:sub_1"


@pytest.mark.asyncio
async def test_bridge_send_task_account_progress_delegation_and_result_fields(tmp_path: Path) -> None:
    """CP5: bridge senders emit signed copy-first task.account (idempotent), task.progress(steering_seen), work.intent, and task.result tags."""

    clock = _FakeClock()
    store, lead_id, worker_id = _identities()
    settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "worker.db")))
    outbox_repo = Protocol1DurableOutboxRepository(settings)
    replay = Protocol1ReplayLedger(settings, receiver_scope="agent:researcher-2")
    worker_runtime_repo = create_runtime_state_repository(storage_settings=settings)
    now_iso = format_timestamp(clock.now)
    worker_runtime_repo.save_task_runtime(
        owner_agent_id="researcher-2",
        owner_agent_name="researcher-2",
        team_id=TEAM,
        owner_named_agent_type="Researcher",
        runtime_state_json=RuntimeSnapshotV3(schema_version=3).model_dump_json(),
        expect_existing=False,
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id=TEAM,
                    owner_agent_id="researcher-2",
                    task_id="sub_1",
                    requester_target="agent",
                    requester_id="lead",
                    requester_role="lead",
                    person_ref="p-alice11111111111111111",
                    delivery_ref=None,
                    delivery_edge=None,
                    root_task_id="root_1",
                    parent_task_id="root_1",
                    origin="delegation",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology=DEFAULT_THREAD_TOPOLOGY,
                    intent_version=1,
                    conversation_id="conv_1",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )
    js = _RecordingJS()
    outbox = Protocol1DurableOutbox(
        outbox_repo,
        js,
        owner_scope="agent:researcher-2",
        identity_provider=lambda: worker_id,
        clock=lambda: clock.now,
    )
    async def _noop_request(_req: Any, _admission: Any) -> Any:
        return None

    bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="researcher-2",
        outbox=outbox,
        replay_ledger=replay,
        identity_provider=lambda: worker_id,
        on_task_request=_noop_request,
        runtime_state_store=worker_runtime_repo,
        agent_role="worker",
        clock=clock,
    )

    # 1. send_task_account emits copy-first to work.team + primary to work.control.lead, and is idempotent on retry!
    first = await bridge.send_task_account(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=1,
        stage_type="immediate",
        reply_target="agent",
        reply_id="lead",
        current_step="Drafting chart",
        tools_in_progress=["python_repl"],
    )
    assert first.published is True
    assert len(js.published) == 2
    assert ".work.team" in js.published[0][0]
    assert ".work.control.lead" in js.published[1][0]
    primary_msg = js.published[1][1]
    assert primary_msg["kind"] == "task.account"
    verified_acct = verify_frame(
        json.dumps(primary_msg).encode("utf-8"),
        trust=store,
        receiver=Receiver(INSTALLATION, TEAM, "agent", "lead", lead_id.runtime),
        arrived_on=js.published[1][0],
        now=clock.now,
        replay=lambda _key: None,
    )
    decoded_acct = decode_task_account(verified_acct)
    assert decoded_acct.task_id == "sub_1"
    assert decoded_acct.steer_id == "hold:ps_1:sub_1"
    assert decoded_acct.stage_type == "immediate"
    assert decoded_acct.stage["tools_in_progress"] == ["fn:python_repl"]

    # Idempotent retry with the same (task_id, steer_id, stage_type) reuses the exact same outbox entry!
    retry = await bridge.send_task_account(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=2,
        stage_type="immediate",
        reply_target="agent",
        reply_id="lead",
        current_step="Different step should not conflict",
    )
    assert retry.entry.message_id == first.entry.message_id

    # safe_point has a distinct idempotency key from immediate.
    js.published.clear()
    sp = await bridge.send_task_account(
        task_id="sub_1",
        steer_id="hold:ps_1:sub_1",
        sequence=2,
        stage_type="safe_point",
        reply_target="agent",
        reply_id="lead",
        note="Stopped cleanly before sending email.",
    )
    assert sp.published is True
    assert sp.entry.message_id != first.entry.message_id
    assert js.published[1][1]["body"]["stage"] == {
        "type": "safe_point",
        "note": "Stopped cleanly before sending email.",
    }

    # C25: send_task_account refuses non-agent reply targets rather than inventing a team_services audience.
    with pytest.raises(ValueError, match="reply_target=='agent'"):
        await bridge.send_task_account(
            task_id="sub_1",
            steer_id="hold:ps_1:sub_1",
            sequence=3,
            stage_type="immediate",
            reply_target="edge",
            reply_id="edge-1",
        )
    with pytest.raises(ValueError, match="reply_target=='agent'"):
        await bridge.send_task_account(
            task_id="sub_1",
            steer_id="hold:ps_1:sub_1",
            sequence=3,
            stage_type="immediate",
            reply_target="agent",
            reply_id="   ",
        )

    # 2. send_task_progress carries steering_seen on both copy and primary.
    js.published.clear()
    prog = await bridge.send_task_progress(
        task_id="sub_1",
        custody_token=1,
        sequence=1,
        state="working",
        reply_target="agent",
        reply_id="lead",
        summary="Applied steering",
        steering_seen="decide:ps_1:sub_1",
    )
    assert prog.published is True
    assert js.published[0][1]["body"]["steering_seen"] == "decide:ps_1:sub_1"
    assert js.published[1][1]["body"]["steering_seen"] == "decide:ps_1:sub_1"

    # 3. send_delegated_task_result carries intent_version and steering_seen.
    js.published.clear()
    done_task = Task(
        task_id="sub_1",
        parent_task_id="root_1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, "2026-12-06T12:00:00Z")],
        answer=TaskAnswer(answer="Finished under intent v2."),
    )
    res_pub = await bridge.send_delegated_task_result(
        task=done_task,
        requester_agent_id="lead",
        custody_version=1,
        sequence=1,
        intent_version=2,
        steering_seen="decide:ps_1:sub_1",
    )
    assert res_pub.published is True
    assert js.published[1][1]["body"]["intent_version"] == 2
    assert js.published[1][1]["body"]["steering_seen"] == "decide:ps_1:sub_1"

    # 4. send_delegated_task_request (from lead) carries work.intent!
    lead_settings = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "lead.db")))
    lead_js = _RecordingJS()
    lead_outbox = Protocol1DurableOutbox(
        Protocol1DurableOutboxRepository(lead_settings),
        lead_js,
        owner_scope="agent:lead",
        identity_provider=lambda: lead_id,
        clock=lambda: clock.now,
    )
    lead_bridge = AgentProtocol1WorkBridge(
        team_id=TEAM,
        agent_id="lead",
        outbox=lead_outbox,
        replay_ledger=Protocol1ReplayLedger(lead_settings, receiver_scope="agent:lead"),
        identity_provider=lambda: lead_id,
        on_task_request=_noop_request,
        agent_role="lead",
        clock=clock,
    )
    sub_task = Task(
        task_id="sub_2",
        parent_task_id="root_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Analyze Q4 US bookings",
    )
    deleg = await lead_bridge.send_delegated_task_request(
        task=sub_task,
        target_kind="agent",
        target_id="researcher-2",
        root_task_id="root_1",
        intent_version=2,
        intent_text="Produce Q4 US bookings report only.",
    )
    assert deleg.published is True
    assert lead_js.published[1][1]["body"]["work"]["intent"] == {
        "version": 2,
        "text": "Produce Q4 US bookings report only.",
    }
