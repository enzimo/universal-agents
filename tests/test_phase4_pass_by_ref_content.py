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
