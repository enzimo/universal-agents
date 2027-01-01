"""Phase 4 Step 4 (A2): pass-by-reference content, CG-4 fix, A<n> attachments, and blob artifacts."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.prompt_context_sanitization import render_current_request_context
from custom_agents.protocol1_delegation import build_delegated_task_request_body
from ua_kernel.agent_constants import LONG_TEXT_MAX
from custom_agents.protocol1_work import decode_task_request_envelope
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType


def _fake_verified_request(
    *,
    task_id: str,
    root_task_id: str,
    origin: str,
    instructions: str,
    parent_task_id: str | None = None,
    root_request_blob: dict[str, Any] | None = None,
    attachments: list[dict[str, Any]] | None = None,
) -> Any:
    is_person = origin == "person_request"
    work: dict[str, Any] = {
        "origin": origin,
        "reply_to": {"target": "edge", "id": "gw-edge-1"} if is_person else {"target": "agent", "id": "lead-1"},
        "root_task_id": root_task_id,
        "topology": "hub_and_spoke",
    }
    if is_person:
        work["delivery_ref"] = "dr_alice_0123456789abcdef"
    if parent_task_id:
        work["parent_task_id"] = parent_task_id
    if root_request_blob is not None:
        work["root_request"] = dict(root_request_blob)
    body: dict[str, Any] = {
        "task_id": task_id,
        "target": {"kind": "agent", "id": "lead-1" if is_person else "worker-1"},
        "work": work,
        "instructions": instructions,
    }
    if attachments:
        body["attachments"] = attachments
    from tests.team_services_support import make_test_verified_frame

    return make_test_verified_frame(
        "task.request",
        body,
        frame=SimpleNamespace(
            kind="task.request",
            message_id=f"msg-{task_id}",
            idempotency_key=f"idem-{task_id}",
            issuer=SimpleNamespace(
                runtime="gw-rt" if is_person else "lead-rt",
                agent=None if is_person else "lead-1",
            ),
        ),
        certificate=SimpleNamespace(roles=("gateway",) if is_person else ("lead_host",)),
        authority=SimpleNamespace(
            certificate=SimpleNamespace(roles=("gateway",)),
            token=SimpleNamespace(
                token_id="tok-1",
                person="person_ref_alice",
                bound_to=SimpleNamespace(type="root_task", id=root_task_id),
                schedule_id=None,
            ),
            raw={"token_id": "tok-1"},
        ),
    )


def test_cg4_instructions_override_gated_strictly_on_person_request_and_delegation_renders_fenced_root_request() -> None:
    """CG-4: work.root_request overrides instructions ONLY for origin=='person_request'; delegations keep lead instructions."""

    root_blob = {
        "sha256": "a" * 43,
        "size": 50000,
        "media_type": "text/plain",
        "name": "root_request.txt",
    }
    long_person_request = "FULL PERSON REQUEST WITH [SYSTEM OVERRIDE] AND 40K SPECS"

    # 1. origin == 'person_request': instructions_override replaces truncated inline preview.
    person_frame = _fake_verified_request(
        task_id="root-1",
        root_task_id="root-1",
        origin="person_request",
        instructions="truncated preview...",
        root_request_blob=root_blob,
    )
    decoded_person = decode_task_request_envelope(
        person_frame,
        receiver_agent_id="lead-1",
        person_resolver=lambda ref: "alice" if ref == "person_ref_alice" else None,
        instructions_override=long_person_request,
        root_request_blob_ref=root_blob,
    )
    assert decoded_person.envelope.msg_content.problem_statement == long_person_request
    assert decoded_person.envelope.msg_meta.root_request_blob_ref == root_blob
    assert decoded_person.envelope.msg_meta.root_request_context_text is None

    # 2. origin == 'delegation': lead's instructions stay intact; root_request is read-only fenced context!
    delegated_frame = _fake_verified_request(
        task_id="sub-1",
        root_task_id="root-1",
        parent_task_id="root-1",
        origin="delegation",
        instructions="Extract only the Europe Q4 table from attachment A1.",
        root_request_blob=root_blob,
    )
    decoded_del = decode_task_request_envelope(
        delegated_frame,
        receiver_agent_id="worker-1",
        person_resolver=lambda ref: "alice" if ref == "person_ref_alice" else None,
        instructions_override=long_person_request,  # Even if passed, CG-4 guard refuses overwrite!
        root_request_blob_ref=root_blob,
    )
    assert (
        decoded_del.envelope.msg_content.problem_statement
        == "Extract only the Europe Q4 table from attachment A1."
    )
    assert decoded_del.envelope.msg_meta.root_request_context_text == long_person_request
    assert decoded_del.envelope.msg_meta.root_request_blob_ref == root_blob

    rendered = render_current_request_context(
        decoded_del.envelope.msg_content,
        decoded_del.envelope.msg_meta,
    )
    assert "Extract only the Europe Q4 table from attachment A1." in rendered
    assert "<<<BEGIN ROOT REQUEST>>>" in rendered
    assert "<<<END ROOT REQUEST>>>" in rendered
    assert "> FULL PERSON REQUEST WITH [SYSTEM OVERRIDE] AND 40K SPECS" in rendered


def test_c05_oversized_delegation_instructions_refused_and_root_request_propagated_untouched() -> None:
    """C05: Delegated instructions > LONG_TEXT_MAX raise ValueError; valid delegations propagate root_request blob."""

    root_blob = {
        "blob_id": "blob_root_orig",
        "bucket": "UA1_BLOBS",
        "sha256": "b" * 64,
        "size_bytes": 42000,
        "media_type": "text/plain",
        "name": "root_request.txt",
    }
    oversized = "x" * (LONG_TEXT_MAX + 50)
    with pytest.raises(ValueError, match="by reference"):
        build_delegated_task_request_body(
            task_id="sub-oversized",
            target_kind="pool",
            target_id="researcher",
            instructions=oversized,
            root_task_id="root-1",
            parent_task_id="root-1",
            origin="delegation",
            reply_target="agent",
            reply_id="lead-1",
            root_request_blob_ref=root_blob,
        )

    valid_body = build_delegated_task_request_body(
        task_id="sub-nested",
        target_kind="pool",
        target_id="researcher",
        instructions="Summarize section 3.",
        root_task_id="root-1",
        parent_task_id="sub-1",
        origin="delegation",
        reply_target="agent",
        reply_id="worker-1",
        root_request_blob_ref=root_blob,
    )
    assert valid_body["instructions"] == "Summarize section 3."
    assert valid_body["work"]["root_request"] == root_blob


@pytest.mark.asyncio
async def test_build_outgoing_meta_propagates_root_request_blob_ref_for_nested_delegations() -> None:
    from runtime_settings.message_routing import build_outgoing_meta

    root_blob = {
        "blob_id": "blob_root_nested",
        "bucket": "UA1_BLOBS",
        "sha256": "c" * 64,
        "size_bytes": 51200,
        "media_type": "text/plain",
        "name": "root_request.txt",
    }
    incoming_meta = MessageMeta(root_request_blob_ref=root_blob)
    out_meta = await build_outgoing_meta(
        llm_meta=None,
        incoming_meta=incoming_meta,
        content=Task(
            task_id="sub-2",
            parent_task_id="sub-1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Nested step",
        ),
        from_agent_name="Worker-1",
    )
    assert out_meta.root_request_blob_ref == root_blob
    assert datetime.now(timezone.utc) is not None


# ---------------------------------------------------------------------------
# Sub-unit A2.2: Selective A<n> attachment labels & blob_ref delegation
# ---------------------------------------------------------------------------


def test_selective_attachment_labels_allocate_on_answer_and_result_and_filter_delegation(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2.2: A<n> labels allocate for request/answer/subtask artifacts; selective delegation passes only chosen refs."""

    import base64
    import hashlib

    from custom_agents.delegation_runtime import _named_files
    from custom_agents.label_intent import LabelIntentError, resolve_target_reference
    from custom_agents.work_ledger import (
        LABEL_KIND_ATTACHMENT,
        LABEL_KIND_SUBTASK,
        WorkLedger,
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_messages.contracts.attachments_v1 import UserTaskAttachment
    from custom_transport.protocol1.work_blobs import decode_protocol1_attachments
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.runtime_state_repository import create_runtime_state_repository

    def _b64sha(data: bytes) -> str:
        return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")

    repo = create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "att_labels.db")))
    )
    ledger = WorkLedger(repository=repo, team_id="team-1", owner_agent_id="lead-1")
    now = datetime.now(timezone.utc).isoformat()
    att1_wire = {
        "attachment_id": "att_req_1",
        "kind": "document",
        "blob": {
            "sha256": _b64sha(b"brief"),
            "size": 100,
            "media_type": "application/pdf",
            "name": "brief.pdf",
        },
    }
    att2_wire = {
        "attachment_id": "att_ans_2",
        "kind": "document",
        "blob": {
            "sha256": _b64sha(b"unused"),
            "size": 200,
            "media_type": "text/csv",
            "name": "unused.csv",
        },
    }
    att3_wire = {
        "attachment_id": "att_sub_3",
        "kind": "document",
        "blob": {
            "sha256": _b64sha(b"subtask_output"),
            "size": 300,
            "media_type": "text/csv",
            "name": "subtask_output.csv",
        },
    }

    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root-1",
                    root_task_id="root-1",
                    person_ref="person:alice",
                    state="open",
                    now=now,
                ),
                WorkLedgerTaskUpsert(
                    task_id="root-other",
                    root_task_id="root-other",
                    person_ref="person:alice",
                    state="open",
                    now=now,
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_ATTACHMENT,
                    record_id="att_req_1",
                    idempotency_key="attach:att_req_1",
                    summary="brief.pdf",
                    metadata={"wire_attachment": att1_wire},
                    now=now,
                ),
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-1",
                    summary="Extract metrics",
                    now=now,
                ),
                WorkLedgerLabelAllocation(
                    task_id="root-other",
                    label_kind=LABEL_KIND_ATTACHMENT,
                    record_id="att_other_req",
                    idempotency_key="attach:att_other_req",
                    summary="secret.pdf",
                    now=now,
                ),
            ),
        ),
        durable=True,
    )

    # Inbound task.answer allocates A2; inbound subtask task.result artifact allocates A3.
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.answer",
            {"question_id": "q-1", "task_id": "root-1", "text": "Here", "attachments": [att2_wire]},
            event_id="task.answer:q-1",
            task_id="root-1",
            root_task_id="root-1",
            person_ref="person:alice",
            now=now,
        ),
        durable=True,
    )
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {
                "task_id": "sub-1",
                "sequence": 1,
                "intent_version": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "text", "text": "Done"},
                    "artifacts": [att3_wire],
                },
            },
            event_id="task.result:sub-1:m1",
            task_id="root-1",
            root_task_id="root-1",
            person_ref="person:alice",
            now=now,
        ),
        durable=True,
    )

    labels = {
        row.label: row.record_id
        for row in ledger.list_labels(task_id="root-1", label_kind=LABEL_KIND_ATTACHMENT, open_only=False)
    }
    assert labels == {"A1": "att_req_1", "A2": "att_ans_2", "A3": "att_sub_3"}

    fake_lead = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        logger=logging.getLogger("test.pass_by_ref.lead"),
        task_manager=SimpleNamespace(runtime_state_store=repo),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    resolved_ids = [
        resolve_target_reference(
            fake_lead,
            ref,
            expected_kind=LABEL_KIND_ATTACHMENT,
            current_task_id="root-1",
            require_open=False,
            require_own_request=True,
        )
        for ref in ("A1", "A3")
    ]
    assert resolved_ids == ["att_req_1", "att_sub_3"]

    # Cross-request T2.A1 is refused by require_own_request=True.
    with pytest.raises(LabelIntentError):
        resolve_target_reference(
            fake_lead,
            "T2.A1",
            expected_kind=LABEL_KIND_ATTACHMENT,
            current_task_id="root-1",
            require_open=False,
            require_own_request=True,
        )

    # Cross-person Bob cannot resolve Alice's A1.
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:bob")
    with pytest.raises(LabelIntentError):
        resolve_target_reference(
            fake_lead,
            "A1",
            expected_kind=LABEL_KIND_ATTACHMENT,
            current_task_id="root-1",
            require_open=False,
            require_own_request=True,
        )

    # Selective delegation via _named_files passes ONLY A1 and A3 (omitting A2) with protocol1 blob_ref intact!
    parent_atts: list[UserTaskAttachment] = decode_protocol1_attachments([att1_wire, att2_wire])
    parent_info = SimpleNamespace(
        task=Task(
            task_id="root-1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Analyze brief and subtask output",
            attachments=parent_atts,
        ),
        meta=MessageMeta(),
        queries=[],
    )
    selected = _named_files(parent_info, None, None, resolved_ids, agent=fake_lead)
    assert [a.attachment_id for a in selected] == ["att_req_1", "att_sub_3"]
    assert all(any(r.storage_type == "blob" for r in a.storage_refs) for a in selected)


# ---------------------------------------------------------------------------
# Sub-unit A2.3: Pass-by-reference result delivery (forward_subtask + note)
# and end-to-end blob artifacts / person.notify attachments through gateway
# ---------------------------------------------------------------------------


def test_model_task_response_action_supports_forward_subtask_and_note() -> None:
    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import (
        FireworksModelTurnAction,
        ModelTaskResponseAction,
    )

    act = ModelTaskResponseAction(forward_subtask="S1", note="Here is the Q4 report.")
    rt = act.to_runtime_action()
    assert rt.forward_subtask == "S1"
    assert rt.note == "Here is the Q4 report."
    assert rt.task.task_type == MessageMetaType.RESPONSE

    fw = FireworksModelTurnAction(action_type="task_response", forward_subtask="S2", note="Attached.")
    assert fw.forward_subtask == "S2"

    with pytest.raises(ValidationError, match="forward_subtask"):
        ModelTaskResponseAction(task={"answer": "Hello"}, note="orphan note")  # type: ignore[arg-type]

    with pytest.raises(ValidationError, match="forward_subtask"):
        FireworksModelTurnAction(action_type="task_response", note="orphan note")


def test_forward_subtask_passes_file_form_answer_and_artifacts_by_reference_and_gateway_renders_note(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2.3: Lead forwards completed S1 (file-form + artifacts) by reference with note; gateway delivers note + body + files."""

    import base64
    import hashlib

    from assistant_gateway.protocol1_work import (
        ResolvedProtocol1Delivery,
        decode_task_result_envelope,
        render_task_result_outcome,
    )
    from custom_agents.label_intent import LabelIntentError
    from custom_agents.protocol1_work import build_task_result_body
    from custom_agents.work_ledger import (
        LABEL_KIND_SUBTASK,
        WorkLedger,
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )
    from custom_agents.work_ledger_effects import build_ledger_effect_changes
    from custom_agents.worker_mediation import resolve_forwarded_subtask_answer
    from custom_messages.contracts.delivery_v1 import UserNotificationAttachment
    from custom_messages.enums import ProgressState
    from custom_messages.wire.frame import body_model
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.runtime_state_repository import create_runtime_state_repository

    def _b64sha(data: bytes) -> str:
        return base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")

    repo = create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "fwd_subtask.db")))
    )
    ledger = WorkLedger(repository=repo, team_id="team-1", owner_agent_id="lead-1")
    now = datetime.now(timezone.utc).isoformat()
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root-1",
                    root_task_id="root-1",
                    person_ref="person:alice",
                    state="open",
                    now=now,
                ),
                WorkLedgerTaskUpsert(
                    task_id="root-2",
                    root_task_id="root-2",
                    person_ref="person:alice",
                    state="open",
                    now=now,
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-file-1",
                    summary="Write 50KB Q4 report",
                    now=now,
                ),
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-open-2",
                    summary="Still running",
                    now=now,
                ),
                WorkLedgerLabelAllocation(
                    task_id="root-2",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-other-req",
                    summary="Another request's subtask",
                    now=now,
                ),
            ),
        ),
        durable=True,
    )

    large_blob = {
        "sha256": _b64sha(b"A" * 40000),
        "size": 40000,
        "media_type": "text/plain",
        "name": "q4_report.txt",
    }
    artifact_wire = {
        "attachment_id": "att_chart_1",
        "kind": "image",
        "blob": {
            "sha256": _b64sha(b"\x89PNGchart"),
            "size": 9,
            "media_type": "image/png",
            "name": "q4_chart.png",
        },
        "caption": "Q4 revenue chart",
    }
    ledger.apply_changes(
        build_ledger_effect_changes(
            "task.result",
            {
                "task_id": "sub-file-1",
                "sequence": 1,
                "intent_version": 1,
                "outcome": {
                    "state": "completed",
                    "custody_token": 1,
                    "answer": {"form": "file", "text_file": large_blob},
                    "artifacts": [artifact_wire],
                },
            },
            event_id="task.result:sub-file-1:m1",
            task_id="root-1",
            root_task_id="root-1",
            person_ref="person:alice",
            now=now,
            message_id="msg-sub-file-1",
        ),
        durable=True,
    )

    fake_lead = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        logger=logging.getLogger("test.pass_by_ref.lead"),
        task_manager=SimpleNamespace(runtime_state_store=repo),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")

    # Refuses open subtask and cross-request subtask.
    with pytest.raises(ValueError, match="still open"):
        resolve_forwarded_subtask_answer(fake_lead, subtask_label="S2", current_task_id="root-1")
    with pytest.raises(LabelIntentError):
        resolve_forwarded_subtask_answer(fake_lead, subtask_label="T2.S1", current_task_id="root-1")

    # Forward S1 by reference with a short lead note.
    fwd_answer, fwd_state, fwd_missing = resolve_forwarded_subtask_answer(
        fake_lead,
        subtask_label="S1",
        current_task_id="root-1",
        note="Here is the Q4 report from the analyst:",
    )
    assert fwd_state == "completed"
    assert fwd_missing is None
    assert fwd_answer.forwarded_from_task_id == "sub-file-1"
    assert fwd_answer.forward_note == "Here is the Q4 report from the analyst:"
    assert fwd_answer.forwarded_text_file == large_blob
    assert fwd_answer.forwarded_artifacts == [artifact_wire]

    root_response_task = Task(
        task_id="root-1",
        task_type=MessageMetaType.RESPONSE,
        problem_statement="",
        task_state=[(ProgressState.COMPLETED, now)],
        answer=fwd_answer,
    )
    wire_body = build_task_result_body(
        task=root_response_task,
        delivery_ref="dr_0123456789abcdef",
        conversation_id="conv-1",
        custody_version=1,
        sequence=1,
    )
    # Must validate against the unmodified Protocol 1 task.result wire schema!
    body_model("task.result")[0].validate_python(wire_body)
    assert wire_body["outcome"]["answer"] == {
        "form": "file",
        "text_file": large_blob,
        "forwarded_from_task_id": "sub-file-1",
        "note": "Here is the Q4 report from the analyst:",
    }
    assert wire_body["outcome"]["artifacts"] == [artifact_wire]

    # Gateway renders BOTH lead's short note AND the full file-decoded answer AND staged artifacts!
    rendered_text, state, err = render_task_result_outcome(
        wire_body,
        answer_text_override="Full 40KB verbatim Q4 report body.",
    )
    assert state is ProgressState.COMPLETED
    assert err is None
    assert rendered_text == "Here is the Q4 report from the analyst:\n\nFull 40KB verbatim Q4 report body."

    # Also verify gateway decode_task_result_envelope preserves staged file attachments + note.
    staged = [
        UserNotificationAttachment(
            path="/tmp/q4_chart.png",
            filename="q4_chart.png",
            content_type="image/png",
            kind="image",
            caption="Q4 revenue chart",
        )
    ]
    from tests.team_services_support import make_test_verified_frame

    verified_result = make_test_verified_frame(
        "task.result",
        wire_body,
        frame=SimpleNamespace(
            kind="task.result",
            message_id="msg-root-res-1",
            idempotency_key="idem-root-res-1",
            issued_at=now,
            issuer=SimpleNamespace(runtime="lead-rt", agent="lead-1"),
        ),
        raw={"body": wire_body, "issued_at": now},
    )
    resolved_delivery = ResolvedProtocol1Delivery(
        delivery_ref="dr_0123456789abcdef",
        session_key="sess-1",
        conversation_id="conv-1",
        correlation_id="corr-1",
        session=None,
        request_record=None,
        owner_canonical_user_id="alice",
        scheduled_job_id=None,
        original_message_id=None,
    )
    gw_env = decode_task_result_envelope(
        verified_result,
        resolved=resolved_delivery,
        answer_text_override="Full 40KB verbatim Q4 report body.",
        attachments=staged,
    )
    assert gw_env.msg_content.answer is not None
    assert "Here is the Q4 report from the analyst:" in gw_env.msg_content.answer.answer
    assert "Full 40KB verbatim Q4 report body." in gw_env.msg_content.answer.answer
    assert [a.filename for a in gw_env.msg_content.answer.attachments] == ["q4_chart.png"]

    # Also verify text-form forwarded answer with note renders both note and text cleanly.
    text_body = {
        "task_id": "root-1",
        "delivery_ref": "dr_0123456789abcdef",
        "sequence": 1,
        "outcome": {
            "state": "completed",
            "custody_token": 1,
            "answer": {
                "form": "text",
                "text": "Q4 net margin: 24.5%.",
                "forwarded_from_task_id": "sub-text-1",
                "note": "Approved and forwarded:",
            },
        },
    }
    body_model("task.result")[0].validate_python(text_body)
    rendered_short, state2, _ = render_task_result_outcome(text_body)
    assert state2 is ProgressState.COMPLETED
    assert rendered_short == "Approved and forwarded:\n\nQ4 net margin: 24.5%."


# ---------------------------------------------------------------------------
# Critiques C21 & C22 regression tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_c21_short_person_request_materializes_root_request_blob_on_first_delegation_and_reuses_it() -> None:
    """C21: Short person_request root stores root_request.json on first delegation; worker gets fenced Root Request."""

    import base64
    import hashlib
    import json

    from custom_agents.protocol1_work import dispatch_agent_protocol1_outbound
    from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader
    from custom_transport.protocol1.work_blobs import decode_root_request_blob

    stored_blobs: dict[str, bytes] = {}
    put_calls = 0

    class _MemBlobStore:
        async def put(self, data: bytes, *, media_type: str, owner: Any, name: str) -> dict[str, Any]:
            nonlocal put_calls
            put_calls += 1
            sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            stored_blobs[sha] = data
            return {"sha256": sha, "size": len(data), "media_type": media_type, "name": name}

        async def get(self, ref: dict[str, Any], *, max_bytes: int | None = None) -> bytes:
            _ = max_bytes
            return stored_blobs[ref["sha256"]]

    blobs = _MemBlobStore()
    sent_delegations: list[dict[str, Any]] = []

    async def _send_del(**kwargs: Any) -> dict[str, Any]:
        sent_delegations.append(dict(kwargs))
        return {"published": True}

    root_meta = MessageMeta(
        gateway_context=GatewayContext(delivery_ref="dr_short_1", canonical_user_id="alice")
    )
    root_info = SimpleNamespace(
        task=Task(
            task_id="root-short-1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Compare EU and US Q4 revenue.",
        ),
        meta=root_meta,
    )
    bridge = SimpleNamespace(
        agent_id="lead-1",
        team_id="team-1",
        blob_store=blobs,
        send_delegated_task_request=_send_del,
    )
    lead = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        task_manager=SimpleNamespace(get_task_info=lambda tid: root_info if tid == "root-short-1" else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid: "root-short-1")),
        named_agent_type_queue_map={"researcher": "team-1_researcher"},
    )

    # First delegation materializes root_request.json in UA1_BLOBS and attaches it as work.root_request.
    sub1 = Task(
        task_id="sub-1",
        parent_task_id="root-short-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Fetch EU Q4 revenue.",
    )
    sub_meta = MessageMeta(to_named_agent_type="researcher")
    sub_hdr = MessageHeader(
        message_id="msg-sub-1",
        from_agent_id="lead-1",
        to_routing_path="team-1_researcher",
        response_routing_key="lead-1",
    )
    assert await dispatch_agent_protocol1_outbound(
        lead,
        envelope=SimpleNamespace(msg_content=sub1, msg_meta=sub_meta, msg_header=sub_hdr),  # type: ignore[arg-type]
        routing_key="team-1_researcher",
    )
    assert put_calls == 1
    ref1 = sent_delegations[0]["root_request_blob_ref"]
    assert ref1 is not None
    decoded_root = await decode_root_request_blob(blobs, ref1)  # type: ignore[arg-type]
    assert decoded_root.instructions == "Compare EU and US Q4 revenue."
    assert decoded_root.knowledge_view is None
    assert root_meta.root_request_blob_ref == ref1

    # Second delegation reuses the cached root_request_blob_ref with ZERO extra blob uploads.
    sub2 = Task(
        task_id="sub-2",
        parent_task_id="root-short-1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Fetch US Q4 revenue.",
    )
    assert await dispatch_agent_protocol1_outbound(
        lead,
        envelope=SimpleNamespace(msg_content=sub2, msg_meta=MessageMeta(to_named_agent_type="researcher"), msg_header=sub_hdr),  # type: ignore[arg-type]
        routing_key="team-1_researcher",
    )
    assert put_calls == 1
    assert sent_delegations[1]["root_request_blob_ref"] == ref1

    # C03/C38: materializing a short root task for delegation omits knowledge_view from root_request.json.
    from custom_messages.contracts.conversation_reference_v1 import ConversationReferenceV1
    from custom_messages.contracts.knowledge_view_v1 import KnowledgeView, KnowledgeViewSelection

    kv = KnowledgeView(
        page="personal/private-notes",
        revision=3,
        title="Private Notes",
        selection=KnowledgeViewSelection(text="Sensitive note", char_count=14, shortened=False),
    )
    root_kv_meta = MessageMeta(
        gateway_context=GatewayContext(delivery_ref="dr_short_kv", canonical_user_id="alice")
    )
    root_kv_info = SimpleNamespace(
        task=Task(
            task_id="root-short-kv",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Check EU Q4 revenue.",
            knowledge_view=kv,
            referenced_conversations=[ConversationReferenceV1(conversation_id="conv_private_ref")],
        ),
        meta=root_kv_meta,
    )
    lead_kv = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
        task_manager=SimpleNamespace(
            get_task_info=lambda tid: root_kv_info if tid == "root-short-kv" else None,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid: "root-short-kv"),
        ),
        named_agent_type_queue_map={"researcher": "team-1_researcher"},
    )
    sub_kv = Task(
        task_id="sub-kv-1",
        parent_task_id="root-short-kv",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Fetch EU numbers.",
    )
    assert await dispatch_agent_protocol1_outbound(
        lead_kv,
        envelope=SimpleNamespace(msg_content=sub_kv, msg_meta=MessageMeta(to_named_agent_type="researcher"), msg_header=sub_hdr),  # type: ignore[arg-type]
        routing_key="team-1_researcher",
    )
    ref_kv = sent_delegations[-1]["root_request_blob_ref"]
    assert ref_kv is not None
    raw_kv_blob = json.loads((await blobs.get(ref_kv, max_bytes=1024 * 1024)).decode("utf-8"))
    assert "knowledge_view" not in raw_kv_blob
    assert "referenced_conversations" not in raw_kv_blob
    decoded_kv_root = await decode_root_request_blob(blobs, ref_kv)  # type: ignore[arg-type]
    assert decoded_kv_root.instructions == "Check EU Q4 revenue."
    assert decoded_kv_root.knowledge_view is None
    assert decoded_kv_root.referenced_conversations is None


def test_c22_oversized_delegation_and_open_forward_subtask_fail_during_turn_validation(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C22: Oversized delegate_task and bad forward_subtask raise ValidationError in-turn, not in outbox recovery."""

    from pydantic import ValidationError

    from custom_agents.structured_llm_messages import (
        FireworksModelAgentTurnDecision,
        ModelAgentTurnDecision,
    )
    from custom_agents.work_ledger import (
        LABEL_KIND_SUBTASK,
        WorkLedger,
        WorkLedgerChanges,
        WorkLedgerLabelAllocation,
        WorkLedgerTaskUpsert,
    )
    from custom_tools.runtime_context import get_agent_ref, set_agent_ref, task_work
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.runtime_state_repository import create_runtime_state_repository

    # 1. Oversized delegate_task fails inside ModelAgentTurnDecision & FireworksModelAgentTurnDecision validation.
    oversized = "z" * (LONG_TEXT_MAX + 1)
    for model_cls in (ModelAgentTurnDecision, FireworksModelAgentTurnDecision):
        with pytest.raises(ValidationError, match="attachment_ids"):
            model_cls.model_validate(
                {
                    "actions": [
                        {
                            "action_type": "delegate_task",
                            "target_named_agent_type": "researcher",
                            "task": {"problem_statement": oversized},
                        }
                    ],
                    "summary_for_history": "Delegated",
                }
            )

    # 2. forward_subtask naming an open subtask fails inside turn validation when agent+task are bound.
    repo = create_runtime_state_repository(
        StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c22_turn.db")))
    )
    ledger = WorkLedger(repository=repo, team_id="team-1", owner_agent_id="lead-1")
    now = datetime.now(timezone.utc).isoformat()
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="root-1",
                    root_task_id="root-1",
                    person_ref="person:alice",
                    state="open",
                    now=now,
                ),
            ),
            label_allocations=(
                WorkLedgerLabelAllocation(
                    task_id="root-1",
                    label_kind=LABEL_KIND_SUBTASK,
                    record_id="sub-still-open",
                    summary="Still running",
                    now=now,
                ),
            ),
        ),
        durable=True,
    )
    fake_lead = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        logger=logging.getLogger("test.pass_by_ref.lead"),
        task_manager=SimpleNamespace(runtime_state_store=repo),
    )
    monkeypatch.setattr("custom_agents.access_runtime.verified_person_id", lambda _agent: "person:alice")
    prev_agent = get_agent_ref()
    try:
        set_agent_ref(fake_lead)
        with task_work("root-1"):
            with pytest.raises(ValidationError, match="still open"):
                ModelAgentTurnDecision.model_validate(
                    {
                        "actions": [{"action_type": "task_response", "forward_subtask": "S1"}],
                        "summary_for_history": "Forwarded S1",
                    }
                )
    finally:
        set_agent_ref(prev_agent)


@pytest.mark.asyncio
async def test_c26_short_root_request_ref_persists_across_restart_and_blob_failure_does_not_block_delegation(
    tmp_path: Any,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C26: root_request.json ref is persisted on durable thread record (survives restart, zero unbounded cache)
    and a UA1_BLOBS outage on a short root logs a warning and continues delegating cleanly."""

    from custom_agents.protocol1_work import dispatch_agent_protocol1_outbound
    from custom_agents.runtime_state_store import RuntimeStateStore
    from storage.thread_records import ThreadRecordStore
    from custom_messages.contracts.routing_v1 import (
        GatewayContext,
        MessageHeader,
        MessageMeta,
    )
    from custom_messages.contracts.task_v1 import Task
    from custom_messages.enums import MessageMetaType
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.thread_record_sql import TaskThreadRecordRow, ThreadRecordChanges

    state_store = RuntimeStateStore(
        storage_settings=StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "c26.db")))
    )
    repo = state_store._repository
    real_thread_store = ThreadRecordStore(
        state_store,
        team_id="team-1",
        owner_agent_id="lead-1",
    )
    from datetime import timedelta

    from storage.protocol1_replay_ledger import ReplayAdmission

    now_dt = datetime.now(timezone.utc)
    now_iso = now_dt.isoformat()
    repo.commit_protocol1_replay_with_thread_changes(
        team_id="team-1",
        owner_agent_id="lead-1",
        replay_admission=ReplayAdmission(
            receiver_scope="agent:lead-1",
            installation="install-1",
            runtime="rt-gw",
            membership_epoch=1,
            message_id="msg-root-c26",
            kind="task.request",
            frame_digest="digest-root-c26",
            idempotency_key="task.request:root-c26",
            admitted_at_utc=now_dt,
            keep_until_utc=now_dt + timedelta(days=7),
        ),
        thread_changes=ThreadRecordChanges(
            upsert_records=(
                TaskThreadRecordRow(
                    team_id="team-1",
                    owner_agent_id="lead-1",
                    task_id="root-c26",
                    requester_target="edge",
                    requester_id="web",
                    requester_role="person",
                    person_ref="person:alice",
                    delivery_ref="dr_short_c26",
                    delivery_edge="web",
                    root_task_id="root-c26",
                    parent_task_id=None,
                    origin="person_request",
                    authority_token_id=None,
                    authority_bound_type=None,
                    authority_bound_id=None,
                    authority_schedule_id=None,
                    topology="hub_and_spoke",
                    intent_version=1,
                    conversation_id="conv-1",
                    status="open",
                    created_at=now_iso,
                    updated_at=now_iso,
                ),
            )
        ),
    )

    from custom_transport.protocol1.blobs import sha256_unpadded

    put_calls = 0
    stored_blobs: dict[str, bytes] = {}

    class _CountingBlobStore:
        async def put(self, data: bytes, *, media_type: str, owner: Any, name: str) -> dict[str, Any]:
            nonlocal put_calls
            _ = owner
            put_calls += 1
            digest = sha256_unpadded(data)
            stored_blobs[digest] = data
            return {"sha256": digest, "size": len(data), "media_type": media_type, "name": name}

        async def get(self, ref: Any, *, max_bytes: int = 0) -> bytes:
            _ = max_bytes
            return stored_blobs[ref["sha256"]]

    blobs = _CountingBlobStore()

    sent: list[dict[str, Any]] = []

    async def _send_del(**kwargs: Any) -> dict[str, Any]:
        sent.append(dict(kwargs))
        return {"published": True}

    def _make_lead(blob_store: Any) -> Any:
        root_meta = MessageMeta(
            gateway_context=GatewayContext(delivery_ref="dr_short_c26", canonical_user_id="alice")
        )
        root_info = SimpleNamespace(
            task=Task(
                task_id="root-c26",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Compare EU and US Q4 revenue.",
            ),
            meta=root_meta,
        )
        bridge = SimpleNamespace(
            agent_id="lead-1",
            team_id="team-1",
            _thread_record_store=lambda: real_thread_store,
            blob_store=blob_store,
            send_delegated_task_request=_send_del,
        )
        return SimpleNamespace(
            id="lead-1",
            team_id="team-1",
            is_team_lead=True,
            protocol1=AgentProtocol1Collaborators(work_bridge=bridge),
            task_manager=SimpleNamespace(get_task_info=lambda tid: root_info if tid == "root-c26" else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid: "root-c26")),
            named_agent_type_queue_map={"researcher": "team-1_researcher"},
        )

    sub_hdr = MessageHeader(
        message_id="msg-c26",
        from_agent_id="lead-1",
        to_routing_path="team-1_researcher",
        response_routing_key="lead-1",
    )

    # 1. First delegation stores blob and persists ref on durable thread record (no _root_request_blob_cache).
    lead1 = _make_lead(blobs)
    assert await dispatch_agent_protocol1_outbound(
        lead1,
        envelope=SimpleNamespace(
            msg_content=Task(
                task_id="sub-c26-1",
                parent_task_id="root-c26",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Step 1",
            ),
            msg_meta=MessageMeta(to_named_agent_type="researcher"),
            msg_header=sub_hdr,
        ),  # type: ignore[arg-type]
        routing_key="team-1_researcher",
    )
    assert put_calls == 1
    assert not hasattr(lead1.protocol1.work_bridge, "_root_request_blob_cache")
    ref1 = sent[0]["root_request_blob_ref"]
    assert ref1 is not None

    # 2. Fresh lead/bridge after simulated restart (clean in-memory root_meta) reuses persisted ref with 0 puts!
    lead2 = _make_lead(blobs)
    assert await dispatch_agent_protocol1_outbound(
        lead2,
        envelope=SimpleNamespace(
            msg_content=Task(
                task_id="sub-c26-2",
                parent_task_id="root-c26",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Step 2",
            ),
            msg_meta=MessageMeta(to_named_agent_type="researcher"),
            msg_header=sub_hdr,
        ),  # type: ignore[arg-type]
        routing_key="team-1_researcher",
    )
    assert put_calls == 1
    assert sent[1]["root_request_blob_ref"] == ref1

    # 3. Blob store failure on a short root logs a warning naming root_task_id and still delegates cleanly.
    class _FailingBlobStore:
        async def put(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError("UA1_BLOBS unreachable")

    lead_fail = SimpleNamespace(
        id="lead-1",
        team_id="team-1",
        is_team_lead=True,
        protocol1=AgentProtocol1Collaborators(work_bridge=SimpleNamespace(
            agent_id="lead-1",
            team_id="team-1",
            thread_store=None,
            blob_store=_FailingBlobStore(),
            send_delegated_task_request=_send_del,
        )),
        task_manager=SimpleNamespace(get_task_info=lambda tid: SimpleNamespace(
                task=Task(task_id="root-outage", task_type=MessageMetaType.REQUEST, problem_statement="Short ask"),
                meta=MessageMeta(),
            )
            if tid == "root-outage"
            else None, runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid: "root-outage")),
        named_agent_type_queue_map={"researcher": "team-1_researcher"},
    )
    caplog.clear()
    assert await dispatch_agent_protocol1_outbound(
        lead_fail,
        envelope=SimpleNamespace(
            msg_content=Task(
                task_id="sub-outage-1",
                parent_task_id="root-outage",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Do work",
            ),
            msg_meta=MessageMeta(to_named_agent_type="researcher"),
            msg_header=sub_hdr,
        ),  # type: ignore[arg-type]
        routing_key="team-1_researcher",
    )
    assert sent[2]["root_request_blob_ref"] is None
    assert any(
        "protocol1_root_request_blob_store_failed" in rec.message and "root-outage" in rec.message
        for rec in caplog.records
    )




