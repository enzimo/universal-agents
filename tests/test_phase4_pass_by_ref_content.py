"""Phase 4 Step 4 (A2): pass-by-reference content, CG-4 fix, A<n> attachments, and blob artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest

from custom_agents.prompt_context_sanitization import render_current_request_context
from custom_agents.protocol1_delegation import LONG_TEXT_MAX, build_delegated_task_request_body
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
        work["delivery_ref"] = "dref-alice-1"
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
    return SimpleNamespace(
        frame=SimpleNamespace(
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
        raw={"body": body},
    )


def test_cg4_instructions_override_gated_strictly_on_person_request_and_delegation_renders_fenced_root_request() -> None:
    """CG-4: work.root_request overrides instructions ONLY for origin=='person_request'; delegations keep lead instructions."""

    root_blob = {
        "blob_id": "blob_root_1",
        "bucket": "UA1_BLOBS",
        "sha256": "a" * 64,
        "size_bytes": 50000,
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
    from custom_agents.message_routing import build_outgoing_meta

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

    import base64
    import hashlib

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

