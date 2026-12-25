"""Tests for WorkerHandoffPacketV1 contract, real ledger handlers, lineage parity, assembly, rendering, taint, wire encode/decode, handback rebuild, and person conversation separation."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from custom_agents.context_engine.context_profile import make_worker_conversation_id
from custom_agents.context_engine.worker_handoff import (
    WorkerHandoffAssemblyError,
    assemble_worker_handoff_packet,
    propagate_handoff_packet_taint,
    render_worker_handoff_packet,
    resolve_delegation_lineage,
)
from custom_agents.conversation_store import ConversationStore
from custom_agents.delegation_runtime import assemble_handoff_packet_for_agent
from custom_agents.protocol1_delegation import build_delegated_task_request_body
from custom_agents.protocol1_work import (
    TaskRequestBindingError,
    _resolve_delegated_task_authority,
    decode_task_request_envelope,
)
from custom_agents.protocol1_work_bridge.helpers import derive_escalation_provenance_meta
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.token_estimation import estimate_tokens
from custom_agents.turn_provenance import (
    ORIGIN_AGENT,
    ORIGIN_EXTERNAL_TAINTED,
    record_durable_task_taint,
    resolve_turn_provenance,
)
from custom_agents.work_ledger import (
    LABEL_KIND_SUBTASK,
    WorkLedger,
)
from custom_agents.work_ledger_effects import (
    LedgerEffectContext,
    _attachment_label_allocations,
    _handle_delegated_resolved,
    _handle_question_answered,
    _handle_question_closed,
    _handle_question_open,
)
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.worker_handoff_v1 import (
    HandoffArtifactHandleV1,
    HandoffInheritedTaintV1,
    HandoffWorkspaceAnchorV1,
    WORKER_HANDOFF_PACKET_MAX_TOKENS,
    WorkerHandoffPacketV1,
    decode_worker_handoff_packet,
    encode_worker_handoff_packet,
)
from custom_messages.enums import MessageMetaType, ObjectiveHorizon, RequesterType
from custom_messages.records.objectives import ObjectiveRecord, ObjectiveSuccessCriterion
from custom_messages.records.plans import (
    ExecutionPlanItem,
    ExecutionPlanItemStatus,
    PlanRecord,
)
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_messages.wire.frame import FrameRefused
from storage.artifact_repository import create_artifact_repository
from storage.config import resolve_storage_settings
from storage.objective_repository import create_objective_repository
from storage.plan_repository import create_plan_repository
from storage.work_ledger_sql import WorkLedgerChanges
from tests import message_contract_support as mc_fixtures
from ua_kernel.instance_layout import workspace_scope

TEAM = "team_handoff"
LEAD_ID = "lead_team_handoff"
OTHER_LEAD_ID = "lead_other_agent"
ALICE = "usr_alice"
BOB = "usr_bob"
_SHA_HEX_A = hashlib.sha256(b"payload-a").hexdigest()
_SHA_HEX_B = hashlib.sha256(b"payload-b").hexdigest()


def _storage(tmp_path: Path, name: str = "handoff.db"):
    return resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / name)}})


def test_worker_handoff_packet_contract_enforces_record_ids_forbids_unknown_fields_and_round_trips() -> None:
    packet = WorkerHandoffPacketV1(
        root_task_id="root_1",
        parent_task_id="parent_1",
        objective_id="obj_1",
        domain_profile="coding",
        intent_version=3,
        contract_summary="Implement token verification and add unit tests.",
        non_goals=("Do not change wire framing",),
        resolved_clarifications=("Target branch? -> feat/auth",),
        rejected_approaches=("S1 (failed): regex-only parser missed edge cases",),
        artifact_handles=(
            HandoffArtifactHandleV1(
                artifact_id="art_1",
                label="spec",
                storage_path="specs/auth.md",
                media_type="text/markdown",
                summary="Auth spec",
            ),
        ),
        workspace_anchor=HandoffWorkspaceAnchorV1(
            repo_rel_path="repo",
            git_branch="feat/auth",
            head_sha="abcdef123456",
        ),
        inherited_taint=HandoffInheritedTaintV1(
            external_content_tainted=True,
            taint_sources=("exa_search",),
        ),
    )
    encoded = encode_worker_handoff_packet(packet)
    assert encoded is not None
    assert "usermem_authorized" not in encoded
    decoded = decode_worker_handoff_packet(encoded)
    assert decoded == packet

    # Authorization flags or unknown fields are strictly forbidden on the packet contract.
    with pytest.raises(ValidationError):
        WorkerHandoffPacketV1.model_validate({**encoded, "usermem_authorized": True})

    # IDs must satisfy the Protocol 1 wire record_id pattern (reject spaces / invalid leading chars).
    for bad_id in ("file name.md", " leading", "bad/slash", "x" * 129):
        with pytest.raises(ValidationError):
            HandoffArtifactHandleV1(artifact_id=bad_id)
        with pytest.raises(ValidationError):
            WorkerHandoffPacketV1(root_task_id=bad_id, parent_task_id="p_1", contract_summary="Work")
        with pytest.raises(ValidationError):
            WorkerHandoffPacketV1(root_task_id="r_1", parent_task_id=bad_id, contract_summary="Work")
        with pytest.raises(ValidationError):
            WorkerHandoffPacketV1(
                root_task_id="r_1", parent_task_id="p_1", objective_id=bad_id, contract_summary="Work"
            )


@pytest.mark.asyncio
async def test_resolve_delegation_lineage_matches_wire_dispatch_across_all_delegation_shapes() -> None:
    """Verify resolve_delegation_lineage and _resolve_delegated_task_authority agree on every shape."""

    # 1. Signed person request with AuthorityTokenRecord.
    person_frame = mc_fixtures.example_frame("task.request", "for-person")
    token = AuthorityTokenRecord.model_validate(person_frame["authority"])
    token_root_id = str(token.bound_to.id)
    signed_meta = MessageMeta(gateway_context=GatewayContext(task_context=token))
    signed_parent = SimpleNamespace(
        task=Task(task_id=token_root_id, task_type=MessageMetaType.REQUEST, problem_statement="Root"),
        meta=signed_meta,
        protocol1_root_task_id=token_root_id,
    )
    signed_child = Task(task_id="sub_signed_1", parent_task_id=token_root_id, task_type=MessageMetaType.REQUEST, problem_statement="Child")
    tm_signed = SimpleNamespace(
        get_task_info=lambda tid: signed_parent if tid == token_root_id else None,
        runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
    )
    agent_signed = SimpleNamespace(task_manager=tm_signed, is_team_lead=True)
    lineage_signed = resolve_delegation_lineage(parent_task_info=signed_parent, task_manager=tm_signed)
    _, wire_root_signed, wire_origin_signed = await _resolve_delegated_task_authority(
        agent_signed, task=signed_child, meta=signed_meta
    )
    assert lineage_signed == (token_root_id, token_root_id)
    assert wire_root_signed == lineage_signed[0]
    assert wire_origin_signed == "delegation"

    # 2. Nested worker WITHOUT a person token (system_work / ownerless) holding sub_1 with protocol1_root_task_id='root_r'.
    nested_parent = SimpleNamespace(
        task=Task(task_id="sub_1", parent_task_id="root_r", task_type=MessageMetaType.REQUEST, problem_statement="Parent"),
        meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        protocol1_root_task_id="root_r",
    )
    nested_child = Task(task_id="sub_2", parent_task_id="sub_1", task_type=MessageMetaType.REQUEST, problem_statement="Nested")
    tm_nested = SimpleNamespace(
        get_task_info=lambda tid: nested_parent if tid == "sub_1" else None,
        runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
    )
    agent_nested = SimpleNamespace(task_manager=tm_nested, is_team_lead=False)
    lineage_nested = resolve_delegation_lineage(parent_task_info=nested_parent, task_manager=tm_nested)
    _, wire_root_nested, wire_origin_nested = await _resolve_delegated_task_authority(
        agent_nested, task=nested_child, meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER)
    )
    assert lineage_nested == ("root_r", "sub_1")
    assert wire_root_nested == "root_r"
    assert wire_origin_nested == "system_work"

    # 3. Nested worker with parent worker_handoff_packet (no protocol1_root_task_id and no token).
    pkt_parent = SimpleNamespace(
        task=Task(
            task_id="sub_pkt_1",
            parent_task_id="root_pkt",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Parent",
            worker_handoff_packet=WorkerHandoffPacketV1(
                root_task_id="root_pkt",
                parent_task_id="root_pkt",
                contract_summary="Root contract",
            ),
        ),
        meta=MessageMeta(),
        protocol1_root_task_id=None,
    )
    pkt_child = Task(task_id="sub_pkt_2", parent_task_id="sub_pkt_1", task_type=MessageMetaType.REQUEST, problem_statement="Grandchild")
    tm_pkt = SimpleNamespace(
        get_task_info=lambda tid: pkt_parent if tid == "sub_pkt_1" else None,
        runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
    )
    agent_pkt = SimpleNamespace(task_manager=tm_pkt, is_team_lead=False)
    lineage_pkt = resolve_delegation_lineage(parent_task_info=pkt_parent, task_manager=tm_pkt)
    _, wire_root_pkt, _ = await _resolve_delegated_task_authority(agent_pkt, task=pkt_child, meta=MessageMeta())
    assert lineage_pkt == ("root_pkt", "sub_pkt_1")
    assert wire_root_pkt == "root_pkt"

    # 4. Plan step and recovery task resolved via runtime_operations_coordinator.resolve_root_task_id.
    for step_id, root_id in (("plan_step_1", "root_plan_1"), ("recovery_task_1", "root_rec_1")):
        step_parent = SimpleNamespace(
            task=Task(task_id=step_id, parent_task_id=root_id, task_type=MessageMetaType.REQUEST, problem_statement="Step"),
            meta=MessageMeta(),
            protocol1_root_task_id=None,
        )
        step_child = Task(task_id=f"{step_id}_sub", parent_task_id=step_id, task_type=MessageMetaType.REQUEST, problem_statement="Sub")
        tm_step = SimpleNamespace(
            get_task_info=lambda tid, sp=step_parent, sid=step_id: sp if tid == sid else None,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda _tid, r=root_id: r),
        )
        agent_step = SimpleNamespace(task_manager=tm_step, is_team_lead=True)
        lineage_step = resolve_delegation_lineage(parent_task_info=step_parent, task_manager=tm_step)
        _, wire_root_step, _ = await _resolve_delegated_task_authority(agent_step, task=step_child, meta=MessageMeta())
        assert lineage_step == (root_id, step_id)
        assert wire_root_step == root_id

    # 5. Resolver error fails delegation cleanly instead of substituting parent_task_id.
    broken_tm = SimpleNamespace(
        get_task_info=lambda _tid: SimpleNamespace(
            task=Task(task_id="sub_broken", task_type=MessageMetaType.REQUEST, problem_statement="P"),
            meta=MessageMeta(),
            protocol1_root_task_id=None,
        ),
        runtime_operations_coordinator=SimpleNamespace(
            resolve_root_task_id=lambda _tid: (_ for _ in ()).throw(RuntimeError("ops db down"))
        ),
    )
    with pytest.raises(WorkerHandoffAssemblyError):
        resolve_delegation_lineage(parent_task_id="sub_broken", task_manager=broken_tm)
    with pytest.raises(WorkerHandoffAssemblyError):
        await _resolve_delegated_task_authority(
            SimpleNamespace(task_manager=broken_tm, is_team_lead=False),
            task=Task(task_id="sub_child_err", parent_task_id="sub_broken", task_type=MessageMetaType.REQUEST, problem_statement="C"),
            meta=MessageMeta(),
        )


def test_real_ledger_handlers_clarifications_rejections_and_blocked_steps(tmp_path: Path) -> None:
    """Exercise real work_ledger_effects handlers: answered vs cancelled vs expired questions, failed subtasks, and blocked steps."""

    settings = _storage(tmp_path, "handlers.db")
    runtime_store = RuntimeStateStore(db_path=str(tmp_path / "handlers.db"))
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id=LEAD_ID)
    ledger.register_task(
        task_id="root_h1",
        root_task_id="root_h1",
        person_ref=ALICE,
        intent_version=2,
        intent_text="Migrate database layer cleanly",
        durable=True,
    )

    def _apply_effect(changes: WorkLedgerChanges) -> None:
        ledger.apply_changes(changes, durable=True)

    # 1. Answered question via real _handle_question_open + _handle_question_answered.
    _apply_effect(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_q_db_open",
                direction="inbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={
                    "question_id": "q_db",
                    "task_id": "sub_old_1",
                    "question": {"text": "Which database should I use?"},
                    "purpose": {"type": "input"},
                },
                now="2026-10-22T04:00:00Z",
            )
        )
    )
    _apply_effect(
        _handle_question_answered(
            LedgerEffectContext(
                kind="task.answer",
                effect="question_answered",
                event_id="ev_q_db_ans",
                direction="outbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={"question_id": "q_db", "task_id": "sub_old_1", "text": "Use PostgreSQL"},
                now="2026-10-22T04:01:00Z",
            )
        )
    )

    # 2. Cancelled question via real _handle_question_open + _handle_question_closed(reason='cancelled').
    _apply_effect(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_q_drop_open",
                direction="inbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={
                    "question_id": "q_drop_table",
                    "task_id": "sub_old_2",
                    "question": {"text": "May I drop the users table?"},
                    "purpose": {"type": "input"},
                },
                now="2026-10-22T04:02:00Z",
            )
        )
    )
    _apply_effect(
        _handle_question_closed(
            LedgerEffectContext(
                kind="question.closed",
                effect="question_closed",
                event_id="ev_q_drop_closed",
                direction="outbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={"question_id": "q_drop_table", "reason": "cancelled"},
                now="2026-10-22T04:03:00Z",
            )
        )
    )

    # 3. Expired question via real _handle_question_open + _handle_question_closed(reason='expired').
    _apply_effect(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_q_exp_open",
                direction="inbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={
                    "question_id": "q_expired",
                    "task_id": "sub_old_3",
                    "question": {"text": "Should I enable verbose debug logging?"},
                    "purpose": {"type": "input"},
                },
                now="2026-10-22T04:04:00Z",
            )
        )
    )
    _apply_effect(
        _handle_question_closed(
            LedgerEffectContext(
                kind="question.closed",
                effect="question_closed",
                event_id="ev_q_exp_closed",
                direction="inbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={"question_id": "q_expired", "reason": "expired"},
                now="2026-10-22T04:05:00Z",
            )
        )
    )

    # 4. Failed subtask via real _handle_delegated_resolved with result_missing.
    ledger.allocate_label(
        task_id="root_h1",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub_failed_real",
        state="open",
        summary="Run live migration dry-run",
        durable=True,
    )
    _apply_effect(
        _handle_delegated_resolved(
            LedgerEffectContext(
                kind="task.result",
                effect="delegated_resolved",
                event_id="ev_sub_fail",
                direction="inbound",
                task_id="root_h1",
                root_task_id="root_h1",
                body={
                    "task_id": "sub_failed_real",
                    "outcome": {
                        "state": "failed",
                        "missing": "Staging credentials expired before dry-run",
                    },
                },
                now="2026-10-22T04:06:00Z",
            )
        )
    )

    # 5. Plan with a BLOCKED step (must NOT be listed as rejected) and a DROPPED step (must be listed).
    plan_repo = create_plan_repository(settings, logger=logging.getLogger("test.plan_h1"))
    plan_repo.save_plan(
        PlanRecord(
            plan_id="plan_h1",
            owner_agent_id=LEAD_ID,
            team_id=TEAM,
            root_task_id="root_h1",
            goal_summary="Database migration",
            plan_summary="Migrate safely",
            plan_items=[
                ExecutionPlanItem(
                    step_id="step_blocked",
                    title="Wait for DBA sign-off",
                    rationale="Required before cutover",
                    status=ExecutionPlanItemStatus.BLOCKED,
                    status_detail="Waiting on approval",
                ),
                ExecutionPlanItem(
                    step_id="step_dropped",
                    title="Dual-write shadow trigger",
                    rationale="Old strategy",
                    status=ExecutionPlanItemStatus.DROPPED,
                    status_detail="Too slow under load",
                ),
            ],
        )
    )

    packet = assemble_worker_handoff_packet(
        root_task_id="root_h1",
        parent_task_id="root_h1",
        instructions="Write PostgreSQL schema migration script.",
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        verified_person=ALICE,
        work_ledger=ledger,
        plan_repository=plan_repo,
    )

    assert packet.resolved_clarifications == ("Which database should I use? -> Use PostgreSQL",)
    assert not any("drop the users table" in c for c in packet.resolved_clarifications)
    assert not any("verbose debug logging" in c for c in packet.resolved_clarifications)
    assert any("Staging credentials expired before dry-run" in r for r in packet.rejected_approaches)
    assert any("Dual-write shadow trigger" in r for r in packet.rejected_approaches)
    assert not any("Wait for DBA sign-off" in r for r in packet.rejected_approaches)


def test_limits_keep_delegation_attachments_first_newest_entries_merged_fields_and_assignment_share(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify newest-first caps, delegation attachments first, field merging, real production fields, and reserved assignment share."""

    settings = _storage(tmp_path, "limits.db")
    runtime_store = RuntimeStateStore(db_path=str(tmp_path / "limits.db"))
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id=LEAD_ID)
    obj_repo = create_objective_repository(settings, logger=logging.getLogger("test.obj_lim"))
    art_repo = create_artifact_repository(settings, logger=logging.getLogger("test.art_lim"))

    long_intent = "I" * 470
    ledger.register_task(
        task_id="root_lim",
        root_task_id="root_lim",
        person_ref=ALICE,
        intent_version=4,
        intent_text=long_intent,
        durable=True,
    )
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_lim",
            title="Long Objective",
            desired_outcome="O" * 280,
            why="Test",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=LEAD_ID,
            owner_canonical_user_id=ALICE,
            team_id=TEAM,
            constraints=[f"Constraint-{i}-" + ("C" * 50) for i in range(4)],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
        )
    )

    # 12 answered questions -> must keep the 8 NEWEST (4..11), dropping 0..3.
    for i in range(12):
        ts_open = f"2026-10-22T04:{i:02d}:00Z"
        ts_ans = f"2026-10-22T05:{i:02d}:00Z"
        ledger.apply_changes(
            _handle_question_open(
                LedgerEffectContext(
                    kind="task.question",
                    effect="question_open",
                    event_id=f"ev_lim_open_{i:02d}",
                    direction="inbound",
                    task_id="root_lim",
                    root_task_id="root_lim",
                    body={"question_id": f"q_{i:02d}", "question": {"text": f"Q{i}?"}, "purpose": {"type": "input"}},
                    now=ts_open,
                )
            ),
            durable=True,
        )
        ledger.apply_changes(
            _handle_question_answered(
                LedgerEffectContext(
                    kind="task.answer",
                    effect="question_answered",
                    event_id=f"ev_lim_ans_{i:02d}",
                    direction="outbound",
                    task_id="root_lim",
                    root_task_id="root_lim",
                    body={"question_id": f"q_{i:02d}", "task_id": "root_lim", "text": f"Answer-{i}"},
                    now=ts_ans,
                )
            ),
            durable=True,
        )

    # 13 older attachment labels via real _attachment_label_allocations (carrying filename, content_type, wire_attachment)
    # plus 1 invalid-ID artifact label that must be skipped with a warning.
    wire_items = [
        {
            "attachment_id": f"att_old_{i:02d}",
            "kind": "document",
            "blob": {
                "sha256": "A" * 43,
                "size": 100 + i,
                "media_type": "text/markdown",
                "name": f"old_{i:02d}.md",
            },
        }
        for i in range(13)
    ]
    wire_items.append(
        {
            "attachment_id": "file name with spaces.md",
            "kind": "document",
            "blob": {"sha256": "B" * 43, "size": 50, "media_type": "text/plain", "name": "bad.txt"},
        }
    )
    for idx, alloc in enumerate(
        _attachment_label_allocations(
            task_id="root_lim",
            raw_items=wire_items,
            now=None,
            source="task_request",
        )
    ):
        ledger.apply_changes(
            WorkLedgerChanges(
                label_allocations=(
                    alloc.__class__(
                        **{**alloc.__dict__, "now": f"2026-10-22T06:{idx:02d}:00Z"}
                    ),
                )
            ),
            durable=True,
        )

    # Same ID in ArtifactRepository with storage_path + Ledger label with wire sha256 -> fields must merge!
    ws_root = tmp_path / "ws_lim"
    scope = workspace_scope(ws_root, ALICE)
    art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(scope.home / "docs" / "merged.md"),
        owner_canonical_user_id=ALICE,
        owner_agent_id=LEAD_ID,
        source_task_id="root_lim",
        artifact_kind="document",
        media_type="",
        sha256="",
        metadata={"summary": "Repo entry"},
        created_at_utc="2026-10-22T07:00:00Z",
    )

    # Delegation's own UserTaskAttachment (uses production field content_type, NOT mime_type).
    deleg_att = UserTaskAttachment(
        attachment_id="att_deleg_primary",
        filename="brief.pdf",
        content_type="application/pdf",
        kind="document",
        size_bytes=512,
        sha256=_SHA_HEX_A,
        caption="Primary delegated brief",
    ).to_blob_attachment()
    # Also attach one matching att_old_12 to verify merging fills missing fields cleanly.
    merged_att = UserTaskAttachment(
        attachment_id="att_old_12",
        filename="old_12.md",
        content_type="text/markdown",
        kind="document",
        size_bytes=200,
        sha256=_SHA_HEX_B,
    )

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        packet = assemble_worker_handoff_packet(
            root_task_id="root_lim",
            parent_task_id="root_lim",
            instructions="CRITICAL_ASSIGNMENT_KEEP_THIS_INTACT",
            team_id=TEAM,
            owner_agent_id=LEAD_ID,
            verified_person=ALICE,
            objective_id="obj_lim",
            work_ledger=ledger,
            objective_repository=obj_repo,
            artifact_repository=art_repo,
            workspace_scope=scope,
            subtask_attachments=(deleg_att, merged_att),
        )

    # Newest 8 clarifications kept (Answer-11 down to Answer-4); oldest 0..3 dropped.
    assert len(packet.resolved_clarifications) == 8
    assert any("Answer-11" in c for c in packet.resolved_clarifications)
    assert any("Answer-4" in c for c in packet.resolved_clarifications)
    assert not any("Answer-0" in c for c in packet.resolved_clarifications)

    # Delegation's own attachment is FIRST with real content_type & sha256; total capped at 12; invalid ID skipped.
    assert len(packet.artifact_handles) == 12
    assert packet.artifact_handles[0].artifact_id == "att_deleg_primary"
    assert packet.artifact_handles[0].media_type == "application/pdf"
    assert packet.artifact_handles[0].sha256 == _SHA_HEX_A
    # Production ledger label preserved wire_attachment media_type and sha256.
    old_11 = next(h for h in packet.artifact_handles if h.artifact_id == "att_old_11")
    assert old_11.media_type == "text/markdown"
    assert old_11.sha256 == "A" * 43
    assert any("event=worker_handoff_artifact_id_skipped" in r.getMessage() for r in caplog.records)

    # Assignment and constraints both survive long intent + long objective inside contract_summary.
    assert "CRITICAL_ASSIGNMENT_KEEP_THIS_INTACT" in packet.contract_summary
    assert "Constraints:" in packet.contract_summary
    assert len(packet.contract_summary) <= 1200


def test_unverified_foreign_objective_nested_contract_and_store_read_failures(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify foreign/different-agent objective refusal, nested contract carry-forward, and store failure handling."""

    settings = _storage(tmp_path, "nested_err.db")
    obj_repo = create_objective_repository(settings, logger=logging.getLogger("test.obj_f"))
    # Foreign objective owned by Bob AND a DIFFERENT owner_agent_id (OTHER_LEAD_ID).
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_foreign_other_agent",
            title="Foreign",
            desired_outcome="Bob secret under another lead",
            why="Private",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=OTHER_LEAD_ID,
            owner_canonical_user_id=BOB,
            team_id=TEAM,
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
        )
    )

    # 1. Worker assembling a packet with obj_foreign_other_agent gets objective_id=None + warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pkt_foreign = assemble_worker_handoff_packet(
            root_task_id="root_f",
            parent_task_id="sub_f",
            instructions="Do work",
            team_id=TEAM,
            owner_agent_id=LEAD_ID,
            verified_person=ALICE,
            objective_id="obj_foreign_other_agent",
            objective_repository=obj_repo,
        )
    assert pkt_foreign.objective_id is None
    assert "Bob" not in pkt_foreign.contract_summary
    assert any("event=worker_handoff_objective_not_found" in r.getMessage() for r in caplog.records)

    # Missing ObjectiveRepository refuses unverified raw objective_id, but preserves already-checked parent packet id.
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pkt_no_repo = assemble_worker_handoff_packet(
            root_task_id="root_f",
            parent_task_id="sub_f",
            instructions="Do work",
            objective_id="obj_unverified_raw",
            objective_repository=None,
        )
    assert pkt_no_repo.objective_id is None
    assert any("event=worker_handoff_objective_unverified" in r.getMessage() for r in caplog.records)

    # 2. Nested assembly with empty worker ledger carries bounded parent contract AND matching intent_version.
    parent_packet = WorkerHandoffPacketV1(
        root_task_id="root_nest",
        parent_task_id="root_nest",
        objective_id="obj_verified_parent",
        domain_profile="coding",
        intent_version=3,
        contract_summary="Intent: Migrate billing | Constraints: never touch production data | Assignment: Old worker step",
        non_goals=("Do not change invoice numbering",),
    )
    empty_ledger = WorkLedger(
        repository=RuntimeStateStore(db_path=str(tmp_path / "empty_worker.db")),
        team_id=TEAM,
        owner_agent_id="worker_1",
    )
    nested_empty = assemble_worker_handoff_packet(
        root_task_id="root_nest",
        parent_task_id="sub_nest_1",
        instructions="List tables",
        parent_handoff_packet=parent_packet,
        work_ledger=empty_ledger,
        objective_repository=None,
    )
    assert nested_empty.intent_version == 3
    assert nested_empty.objective_id == "obj_verified_parent"
    assert "Migrate billing" in nested_empty.contract_summary
    assert "never touch production data" in nested_empty.contract_summary
    assert "Assignment: List tables" in nested_empty.contract_summary
    assert "Old worker step" not in nested_empty.contract_summary

    # Nested assembly where worker ledger has a NEWER intent (v5) overrides parent contract and version together.
    empty_ledger.register_task(
        task_id="root_nest",
        root_task_id="root_nest",
        person_ref=ALICE,
        intent_version=5,
        intent_text="Updated v5 billing scope with read-only audit",
        durable=True,
    )
    nested_newer = assemble_worker_handoff_packet(
        root_task_id="root_nest",
        parent_task_id="sub_nest_1",
        instructions="Audit tables",
        parent_handoff_packet=parent_packet,
        work_ledger=empty_ledger,
    )
    assert nested_newer.intent_version == 5
    assert "Updated v5 billing scope" in nested_newer.contract_summary
    assert "Assignment: Audit tables" in nested_newer.contract_summary

    # 3. Store read failures: ledger intent read retries once then raises; non-intent store errors log WARNING.
    attempts = {"count": 0}

    class _FlakyOnceLedger:
        def get_task(self, _tid: str):
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("transient lock")
            return SimpleNamespace(intent_version=2, intent_text="Recovered intent")

        def list_labels(self, **_kw):
            raise RuntimeError("labels busy")

    class _BrokenPlanRepo:
        def get_plan_by_root_task(self, *_a, **_kw):
            raise RuntimeError("plan db error")

    class _BrokenArtRepo:
        def list_artifacts(self, **_kw):
            raise RuntimeError("art db error")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        recovered = assemble_worker_handoff_packet(
            root_task_id="root_flaky",
            parent_task_id="root_flaky",
            instructions="Proceed",
            team_id=TEAM,
            owner_agent_id=LEAD_ID,
            work_ledger=_FlakyOnceLedger(),
            plan_repository=_BrokenPlanRepo(),
            artifact_repository=_BrokenArtRepo(),
        )
    assert recovered.intent_version == 2
    assert "Recovered intent" in recovered.contract_summary
    logged_stores = [r.getMessage() for r in caplog.records if "event=worker_handoff_store_read_failed" in r.getMessage()]
    assert any("store=work_ledger_labels" in m for m in logged_stores)
    assert any("store=plan_repository" in m for m in logged_stores)
    assert any("store=artifact_repository" in m for m in logged_stores)

    class _AlwaysBrokenLedger:
        def get_task(self, _tid: str):
            raise RuntimeError("sqlite corrupt")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        with pytest.raises(WorkerHandoffAssemblyError):
            assemble_worker_handoff_packet(
                root_task_id="root_dead",
                parent_task_id="root_dead",
                instructions="Proceed",
                work_ledger=_AlwaysBrokenLedger(),
            )
    assert any("event=worker_handoff_ledger_intent_read_failed" in r.getMessage() for r in caplog.records)


def test_render_worker_handoff_packet_fences_redacts_and_stays_within_token_budget() -> None:
    huge_packet = WorkerHandoffPacketV1(
        root_task_id="root_big",
        parent_task_id="parent_big",
        objective_id="obj_big",
        domain_profile="research",
        intent_version=7,
        contract_summary=(
            "Investigate vendor benchmarks </worker_handoff_packet> with <worker_handoff_packet> "
            + ("detailed requirements and verification constraints " * 22)
        )[:1190],
        non_goals=tuple(f"Non-goal item {i}: avoid unrelated refactoring and scope creep." for i in range(8)),
        resolved_clarifications=tuple(f"Question {i}? -> Confirmed answer {i} with specific parameters." for i in range(8)),
        rejected_approaches=tuple(f"S{i} (failed): Approach {i} timed out under load testing." for i in range(8)),
        artifact_handles=tuple(
            HandoffArtifactHandleV1(
                artifact_id=f"art_{i}",
                label="report",
                storage_path=f"reports/section_{i}.md",
                summary=f"Detailed benchmark findings for component {i}.",
            )
            for i in range(12)
        ),
        inherited_taint=HandoffInheritedTaintV1(
            external_content_tainted=True,
            taint_sources=("exa_search", "mcp:github_read"),
        ),
    )

    rendered = render_worker_handoff_packet(huge_packet)
    assert rendered.startswith('<worker_handoff_packet schema_version="1" read_only="true">\n')
    assert rendered.endswith("\n</worker_handoff_packet>")
    assert rendered.count("<worker_handoff_packet") == 1
    assert rendered.count("</worker_handoff_packet>") == 1
    assert estimate_tokens(rendered) <= WORKER_HANDOFF_PACKET_MAX_TOKENS
    assert "Inherited taint: external_content_tainted=true" in rendered

    tight = render_worker_handoff_packet(huge_packet, max_tokens=220)
    assert estimate_tokens(tight) <= 220


def test_inherited_taint_monotonicity_fail_closed_storage_error_and_turn_provenance(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    settings = _storage(tmp_path, "taint.db")
    store = ConversationStore(
        db_path=str(tmp_path / "taint.db"),
        artifacts_dir=tmp_path / "taint_art",
        storage_settings=settings,
    )

    class _BrokenTaintStore:
        def get_tasks_provenance_taint(self, _ids):
            raise RuntimeError("sqlite busy")

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        failed_packet = assemble_worker_handoff_packet(
            root_task_id="root_err",
            parent_task_id="parent_err",
            instructions="Continue task",
            conversation_store=_BrokenTaintStore(),
        )
    assert failed_packet.inherited_taint.external_content_tainted is True
    assert "parent_taint_read_failed" in failed_packet.inherited_taint.taint_sources
    assert any("event=worker_handoff_taint_read_failed" in r.getMessage() for r in caplog.records)

    latched_agent = SimpleNamespace(
        team_id=TEAM,
        task_manager=None,
        stores=SimpleNamespace(conversation_store=None),
        logger=logging.getLogger("test.latch"),
    )
    record_durable_task_taint(
        latched_agent,
        tainted=True,
        taint_sources=["shell"],
        task_id="root_latched",
    )
    latched_packet = assemble_worker_handoff_packet(
        root_task_id="root_latched",
        parent_task_id="parent_latched",
        instructions="Resume work",
        prior_inherited_taint=HandoffInheritedTaintV1(
            external_content_tainted=True,
            taint_sources=("exa_search",),
        ),
    )
    assert latched_packet.inherited_taint.external_content_tainted is True
    assert set(latched_packet.inherited_taint.taint_sources) >= {"exa_search", "shell"}

    worker_task = Task(
        task_id="sub_worker_99",
        parent_task_id="root_99",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Summarize findings",
        worker_handoff_packet=WorkerHandoffPacketV1(
            root_task_id="root_99",
            parent_task_id="root_99",
            contract_summary="Summarize",
            inherited_taint=HandoffInheritedTaintV1(
                external_content_tainted=True,
                taint_sources=("mcp:web_fetch",),
            ),
        ),
    )
    worker_info = SimpleNamespace(
        task=worker_task,
        meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        protocol1_root_task_id="root_99",
    )
    worker_agent = SimpleNamespace(
        team_id=TEAM,
        task_manager=SimpleNamespace(
            get_task_info=lambda tid: worker_info if tid == "sub_worker_99" else None,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
        ),
        stores=SimpleNamespace(conversation_store=store),
        logger=logging.getLogger("test.worker_taint"),
    )
    assert propagate_handoff_packet_taint(
        worker_agent,
        packet=worker_task.worker_handoff_packet,
        task_id="sub_worker_99",
    ) is True
    row_root = store.get_task_provenance_taint("root_99")
    row_sub = store.get_task_provenance_taint("sub_worker_99")
    assert row_root is not None and row_root["external_content_tainted"] is True
    assert row_sub is not None and row_sub["external_content_tainted"] is True

    prov = resolve_turn_provenance(
        conversation_store=None,
        task_manager=None,
        task_info=worker_info,
        strands_messages=[],
    )
    assert prov.external_content_tainted is True
    assert prov.origin_class == ORIGIN_AGENT
    assert "mcp:web_fetch" in prov.taint_sources

    person_info = SimpleNamespace(
        task=worker_task,
        meta=MessageMeta(requester_type=RequesterType.USER_REQUESTER),
        protocol1_root_task_id="root_99",
    )
    prov_person = resolve_turn_provenance(
        conversation_store=None,
        task_manager=None,
        task_info=person_info,
        strands_messages=[],
    )
    assert prov_person.external_content_tainted is True
    assert prov_person.origin_class == ORIGIN_EXTERNAL_TAINTED


def test_protocol_1_8_wire_encode_verify_decode_and_lineage_enforcement() -> None:
    """Test real encode -> sign/verify -> decode across delegation, nested, scheduled, and lineage mismatch."""

    # 1. Valid delegation and nested frames round-trip worker_handoff_packet through verify + decode_task_request_envelope.
    for example_name in ("delegation", "nested"):
        frame = deepcopy(mc_fixtures.example_frame("task.request", example_name))
        work = frame["body"]["work"]
        pkt = WorkerHandoffPacketV1(
            root_task_id=work["root_task_id"],
            parent_task_id=work["parent_task_id"],
            domain_profile="coding",
            intent_version=2,
            contract_summary="Implement wire check.",
            inherited_taint=HandoffInheritedTaintV1(
                external_content_tainted=True,
                taint_sources=("exa_search",),
            ),
        )
        frame["body"]["worker_handoff_packet"] = encode_worker_handoff_packet(pkt)
        signed = mc_fixtures.resign(frame)
        verified = mc_fixtures.verify(signed, frame)
        decoded = decode_task_request_envelope(verified, receiver_agent_id="worker_1")
        decoded_task = decoded.envelope.msg_content
        assert isinstance(decoded_task, Task)
        assert decoded_task.worker_handoff_packet == pkt

    # 2. Decode refuses mismatched root_task_id or parent_task_id with TaskRequestBindingError.
    mismatch_frame = deepcopy(mc_fixtures.example_frame("task.request", "delegation"))
    mismatch_work = mismatch_frame["body"]["work"]
    mismatch_pkt = WorkerHandoffPacketV1(
        root_task_id="wrong_root_id",
        parent_task_id=mismatch_work["parent_task_id"],
        contract_summary="Bad lineage",
    )
    mismatch_frame["body"]["worker_handoff_packet"] = encode_worker_handoff_packet(mismatch_pkt)
    verified_mismatch = mc_fixtures.verify(mc_fixtures.resign(mismatch_frame), mismatch_frame)
    with pytest.raises(TaskRequestBindingError):
        decode_task_request_envelope(verified_mismatch, receiver_agent_id="worker_1")

    # 3. person_request with worker_handoff_packet is refused at Protocol 1.8 wire verification.
    person_frame = deepcopy(mc_fixtures.example_frame("task.request", "for-person"))
    person_frame["body"]["worker_handoff_packet"] = encode_worker_handoff_packet(
        WorkerHandoffPacketV1(
            root_task_id=person_frame["body"]["work"]["root_task_id"],
            parent_task_id=person_frame["body"]["work"]["root_task_id"],
            contract_summary="Smuggled",
        )
    )
    with pytest.raises(FrameRefused) as exc_info:
        mc_fixtures.verify(mc_fixtures.resign(person_frame), person_frame)
    assert exc_info.value.code == "invalid_body"
    assert exc_info.value.at == "/body/worker_handoff_packet"

    # 4. build_delegated_task_request_body encodes packet for delegation, schedule_run, and system_work,
    #    and refuses lineage mismatches or person_request.
    for origin in ("delegation", "schedule_run", "system_work"):
        pkt = WorkerHandoffPacketV1(
            root_task_id="root_enc_1",
            parent_task_id="parent_enc_1",
            domain_profile="operations",
            intent_version=1,
            contract_summary="Run task",
        )
        body = build_delegated_task_request_body(
            task_id="sub_enc_1",
            target_kind="pool",
            target_id="CodeWritingAgent",
            instructions="Run task",
            root_task_id="root_enc_1",
            parent_task_id="parent_enc_1",
            origin=origin,
            reply_target="agent",
            reply_id="lead_1",
            worker_handoff_packet=pkt,
        )
        assert body["worker_handoff_packet"]["root_task_id"] == "root_enc_1"
        assert body["worker_handoff_packet"]["parent_task_id"] == "parent_enc_1"

    with pytest.raises(ValueError, match="does not match work.root_task_id"):
        build_delegated_task_request_body(
            task_id="sub_enc_2",
            target_kind="pool",
            target_id="CodeWritingAgent",
            instructions="Run task",
            root_task_id="root_enc_1",
            parent_task_id="parent_enc_1",
            origin="delegation",
            reply_target="agent",
            reply_id="lead_1",
            worker_handoff_packet=WorkerHandoffPacketV1(
                root_task_id="other_root",
                parent_task_id="parent_enc_1",
                contract_summary="Mismatch",
            ),
        )


def test_steer_handback_redispatch_rebuilds_packet_and_preserves_person_conversation_id(tmp_path: Path) -> None:
    """Verify steer -> handback rebuild updates intent/clarifications while OR-ing taint, and person lookups prefer root chat."""

    runtime_store = RuntimeStateStore(db_path=str(tmp_path / "steer.db"))
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id=LEAD_ID)
    ledger.register_task(
        task_id="root_steer",
        root_task_id="root_steer",
        person_ref=ALICE,
        intent_version=1,
        intent_text="Initial v1 draft",
        durable=True,
    )
    parent_info = SimpleNamespace(
        task=Task(task_id="root_steer", task_type=MessageMetaType.REQUEST, problem_statement="Initial v1 draft"),
        meta=MessageMeta(
            conversation_id="conv_alice_chat",
            gateway_context=GatewayContext(canonical_user_id=ALICE),
        ),
        protocol1_root_task_id="root_steer",
    )
    fake_agent = SimpleNamespace(
        id=LEAD_ID,
        team_id=TEAM,
        logger=logging.getLogger("test.steer"),
        task_manager=SimpleNamespace(
            get_task_info=lambda tid: parent_info if tid == "root_steer" else None,
            runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: tid),
            runtime_state_store=runtime_store,
            objective_repository=None,
            plan_repository=None,
        ),
        stores=SimpleNamespace(artifact_repository=None, conversation_store=None),
    )

    # Initial dispatch packet at intent_version=1 with prior taint.
    sub_task = Task(
        task_id="sub_steer_1",
        parent_task_id="root_steer",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Draft section A",
    )
    pkt_v1 = assemble_handoff_packet_for_agent(
        fake_agent,
        task=sub_task,
        meta=parent_info.meta,
        parent_task_info=parent_info,
        target_named_agent_type="CodeWritingAgent",
        prior_inherited_taint=HandoffInheritedTaintV1(
            external_content_tainted=True,
            taint_sources=("exa_search",),
        ),
    )
    assert pkt_v1.intent_version == 1
    assert "Initial v1 draft" in pkt_v1.contract_summary
    assert pkt_v1.inherited_taint.external_content_tainted is True

    # Person steers to intent_version=2 and answers a question before handback redispatch.
    ledger.register_task(
        task_id="root_steer",
        root_task_id="root_steer",
        person_ref=ALICE,
        intent_version=2,
        intent_text="Steered v2: include rollback steps",
        durable=True,
    )
    ledger.apply_changes(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_steer_q_open",
                direction="inbound",
                task_id="root_steer",
                root_task_id="root_steer",
                body={"question_id": "q_steer_1", "question": {"text": "Include CLI examples?"}, "purpose": {"type": "input"}},
                now="2026-10-22T08:00:00Z",
            )
        ),
        durable=True,
    )
    ledger.apply_changes(
        _handle_question_answered(
            LedgerEffectContext(
                kind="task.answer",
                effect="question_answered",
                event_id="ev_steer_q_ans",
                direction="outbound",
                task_id="root_steer",
                root_task_id="root_steer",
                body={"question_id": "q_steer_1", "task_id": "sub_steer_1", "text": "Yes, bash examples"},
                now="2026-10-22T08:01:00Z",
            )
        ),
        durable=True,
    )

    # Handback rebuild reflects v2 intent + new clarification while preserving monotonic taint.
    pkt_v2 = assemble_handoff_packet_for_agent(
        fake_agent,
        task=sub_task.model_copy(update={"worker_handoff_packet": pkt_v1}),
        meta=parent_info.meta,
        parent_task_info=parent_info,
        target_named_agent_type="CodeWritingAgent",
        prior_inherited_taint=pkt_v1.inherited_taint,
    )
    assert pkt_v2.intent_version == 2
    assert "Steered v2: include rollback steps" in pkt_v2.contract_summary
    assert "Include CLI examples? -> Yes, bash examples" in pkt_v2.resolved_clarifications
    assert pkt_v2.inherited_taint.external_content_tainted is True
    assert "exa_search" in pkt_v2.inherited_taint.taint_sources
    # Deterministic worker conversation ID stays stable across handback/redispatch.
    assert make_worker_conversation_id(sub_task.task_id) == make_worker_conversation_id("sub_steer_1")

    # Person-facing escalation provenance ignores worker_conv_ and resolves the root human conversation_id
    # even after a lead restart (empty local task_manager, reading team_custody_repo).
    worker_conv = make_worker_conversation_id("sub_steer_1")
    root_row = SimpleNamespace(
        task_id="root_steer",
        root_task_id="root_steer",
        conversation_id="conv_alice_chat",
        objective_id=None,
        delivery_ref="dr_123",
        schedule_id=None,
        person_ref="p_alice",
        authority_token_json=None,
    )
    sub_row = SimpleNamespace(
        task_id="sub_steer_1",
        root_task_id="root_steer",
        conversation_id=worker_conv,
        objective_id=None,
        delivery_ref="dr_123",
        schedule_id=None,
        person_ref="p_alice",
        authority_token_json=None,
    )
    restarted_agent = SimpleNamespace(
        task_manager=SimpleNamespace(get_parent_task_id=lambda _tid: None, get_task_info=lambda _tid: None)
    )
    fake_custody = SimpleNamespace(
        get=lambda _team, tid: root_row if tid == "root_steer" else (sub_row if tid == "sub_steer_1" else None)
    )
    derived = derive_escalation_provenance_meta(
        agent=restarted_agent,
        team_id=TEAM,
        worker_task_id="sub_steer_1",
        provenance=SimpleNamespace(parent_task_id="root_steer", root_task_id="root_steer"),
        team_custody_repo=fake_custody,
        person_resolver=lambda _ref: ALICE,
        base_meta=MessageMeta(conversation_id=worker_conv),
    )
    assert derived.conversation_id == "conv_alice_chat"
    assert derived.gateway_context is not None
    assert derived.gateway_context.canonical_user_id == ALICE


@pytest.mark.asyncio
async def test_real_task_manager_lead_delegation_includes_request_plan_dropped_step_and_ownerless_objective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real TaskManager + TeamArchitect identity: _create_subtask_request and outbound dispatch carry request text, plan goal, dropped step, and ownerless objective."""

    from custom_agents.agent_runtime_state import (
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentStoreRegistry,
    )
    from custom_agents.delegation_runtime import _create_subtask_request
    from custom_agents.protocol1_work import dispatch_agent_protocol1_outbound
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.envelope_v1 import CommsMessage, MessageEnvelope
    from custom_messages.contracts.routing_v1 import MessageHeader

    settings = _storage(tmp_path, "real_tm_lead.db")
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity("lead_real_1", "TeamArchitect", TEAM, "TeamArchitect")
    scope_id = tm.durable_manager_scope_id()
    assert scope_id == f"manager_scope:{TEAM}:TeamArchitect"

    # Admit an ordinary request via real add_task (no manually populated ledger intent_text).
    tm.add_task(
        Task(
            task_id="root_real_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Prepare database migration checklist for production cutover.",
        ),
        MessageHeader(from_agent_id="gateway_1", to_routing_path="lead_real_1", response_routing_key="edge:web"),
        MessageMeta(
            conversation_id="conv_real_1",
            objective_id="obj_ownerless_real",
            requester_type=RequesterType.USER_REQUESTER,
        ),
        owner_person_id=None,
    )
    # Save a real PlanRecord and ownerless ObjectiveRecord under durable_manager_scope_id.
    tm.plan_repository.save_plan(
        PlanRecord(
            plan_id="plan_real_1",
            owner_agent_id=scope_id,
            team_id=TEAM,
            root_task_id="root_real_1",
            objective_id="obj_ownerless_real",
            goal_summary="Zero-downtime PostgreSQL schema cutover",
            plan_summary="Execute staged migration",
            plan_items=[
                ExecutionPlanItem(
                    step_id="step_drop_1",
                    title="Full table lock copy",
                    rationale="Legacy single-step copy",
                    status=ExecutionPlanItemStatus.DROPPED,
                    status_detail="Causes unacceptable downtime",
                )
            ],
        )
    )
    tm.objective_repository.insert_objective(
        ObjectiveRecord(
            objective_id="obj_ownerless_real",
            title="Production Cutover",
            desired_outcome="Migrate production tables with zero downtime",
            why="Team reliability",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=scope_id,
            owner_canonical_user_id=None,
            team_id=TEAM,
            current_plan_id="plan_real_1",
            constraints=["Never lock writes for more than 2 seconds"],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="All checks green")],
        )
    )

    from custom_agents import delegation_runtime as dr_mod

    monkeypatch.setattr(dr_mod, "_verify_delegation_target", lambda *_a, **_kw: _async_return(True))
    monkeypatch.setattr(
        dr_mod,
        "TURN_CONTEXT_PORT",
        SimpleNamespace(require=lambda: SimpleNamespace(bound_task_id=lambda: "root_real_1")),
    )

    captured_dispatches: list[dict] = []

    class _CaptureBridge:
        def _work_ledger(self):
            return None

        async def send_delegated_task_request(self, **kwargs):
            captured_dispatches.append(dict(kwargs))
            return SimpleNamespace(published=True, entry_id="e_1")

    fake_lead = SimpleNamespace(
        id="lead_real_1",
        name="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={"CodeWritingAgent": f"{TEAM}_CodeWritingAgent"},
        logger=logging.getLogger("test.real_lead"),
        task_manager=tm,
        stores=AgentStoreRegistry(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        protocol1=AgentProtocol1Collaborators(work_bridge=_CaptureBridge()),
        _validate_outbound_request_routing=lambda **_kw: None,
    )

    # 1. Delegate through real _create_subtask_request -> packet saved on subtask in TaskManager.
    comms = CommsMessage(
        msg_content=Task(
            task_id="sub_real_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Write migration verification script.",
        ),
        msg_meta=MessageMeta(to_named_agent_type="CodeWritingAgent"),
    )
    created_info = await _create_subtask_request(fake_lead, comms, attachment_ids=[])
    assert created_info is not None
    saved_info = tm.get_task_info("sub_real_1")
    assert saved_info is not None
    pkt = saved_info.task.worker_handoff_packet
    assert pkt is not None
    assert pkt.root_task_id == "root_real_1"
    assert pkt.parent_task_id == "root_real_1"
    assert pkt.objective_id == "obj_ownerless_real"
    assert "Prepare database migration checklist" in pkt.contract_summary
    assert "Migrate production tables with zero downtime" in pkt.contract_summary
    assert "Never lock writes for more than 2 seconds" in pkt.contract_summary
    assert "Zero-downtime PostgreSQL schema cutover" in pkt.contract_summary
    assert "Write migration verification script." in pkt.contract_summary
    assert any("Full table lock copy" in r for r in pkt.rejected_approaches)

    # 2. Outbound dispatch fallback (for a subtask without pre-built packet) builds matching packet & work.intent.
    env_no_pkt = MessageEnvelope(
        msg_content=Task(
            task_id="sub_real_2",
            parent_task_id="root_real_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Validate rollback script.",
        ),
        msg_header=MessageHeader(from_agent_id="lead_real_1", to_routing_path=f"{TEAM}_CodeWritingAgent"),
        msg_meta=MessageMeta(
            to_named_agent_type="CodeWritingAgent",
            objective_id="obj_ownerless_real",
        ),
    )
    assert await dispatch_agent_protocol1_outbound(fake_lead, envelope=env_no_pkt, routing_key=f"{TEAM}_CodeWritingAgent") is True
    assert len(captured_dispatches) == 1
    sent_pkt = captured_dispatches[0]["worker_handoff_packet"]
    assert sent_pkt is not None
    assert "Prepare database migration checklist" in sent_pkt.contract_summary
    assert captured_dispatches[0]["intent_text"] == "Prepare database migration checklist for production cutover."


async def _async_return(value):
    return value


def test_unverified_canonical_user_id_never_loads_person_objective_artifact_or_workspace(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Meta naming canonical_user_id without a verified authority token must be treated as ownerless."""

    from custom_agents.agent_runtime_state import AgentStoreRegistry
    from custom_agents.task_manager import TaskManager

    settings = _storage(tmp_path, "unverified_person.db")
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity("lead_sec", "TeamArchitect", TEAM, "TeamArchitect")
    scope_id = tm.durable_manager_scope_id()
    art_repo = create_artifact_repository(settings, logger=logging.getLogger("test.sec_art"))

    tm.objective_repository.insert_objective(
        ObjectiveRecord(
            objective_id="obj_alice_private",
            title="Alice Private",
            desired_outcome="Alice confidential compensation plan",
            why="Private",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=scope_id,
            owner_canonical_user_id=ALICE,
            team_id=TEAM,
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
        )
    )
    ws_root = tmp_path / "ws_sec"
    alice_scope = workspace_scope(ws_root, ALICE)
    git_dir = alice_scope.home / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/alice-secret-branch\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "alice-secret-branch").write_text("a" * 40 + "\n", encoding="utf-8")
    art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(alice_scope.home / "private.md"),
        owner_canonical_user_id=ALICE,
        owner_agent_id=scope_id,
        source_task_id="root_sec",
        artifact_kind="document",
        media_type="text/markdown",
        metadata={"summary": "Alice secret file"},
    )

    fake_agent = SimpleNamespace(
        id="lead_sec",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        workspace_dir=str(ws_root),
        logger=logging.getLogger("test.sec_agent"),
        task_manager=tm,
        stores=AgentStoreRegistry(artifact_repository=art_repo),
    )
    # Meta claims canonical_user_id=ALICE but has NO verified task_context token or schedule_run.
    spoofed_meta = MessageMeta(
        objective_id="obj_alice_private",
        gateway_context=GatewayContext(canonical_user_id=ALICE, task_context=None),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        pkt = assemble_handoff_packet_for_agent(
            fake_agent,
            task=Task(task_id="sub_sec_1", parent_task_id="root_sec", task_type=MessageMetaType.REQUEST, problem_statement="Check"),
            meta=spoofed_meta,
            resolved_root_task_id="root_sec",
            resolved_parent_task_id="root_sec",
        )
    assert pkt.objective_id is None
    assert "Alice confidential" not in pkt.contract_summary
    assert pkt.artifact_handles == ()
    assert pkt.workspace_anchor is None
    assert any("event=unverified_person_ignored" in r.getMessage() for r in caplog.records)


def test_nested_packet_preserves_parent_constraints_with_admitted_worker_ledger_and_long_intent(
    tmp_path: Path,
) -> None:
    """Worker row written by build_admission_work_ledger_changes at same or newer version preserves parent objective & constraints."""

    from custom_agents.work_ledger import build_admission_work_ledger_changes

    long_parent_intent = "Migrate billing ledger across all regions " + ("with auditability " * 16)
    parent_packet = WorkerHandoffPacketV1(
        root_task_id="root_nest_c",
        parent_task_id="root_nest_c",
        domain_profile="coding",
        intent_version=3,
        contract_summary=(
            f"Intent: {long_parent_intent[:310]} | Objective: Ship billing v2 safely "
            "| Constraints: never touch production data; keep idempotency keys | Assignment: Parent step"
        ),
    )

    # 1. Worker ledger populated via real build_admission_work_ledger_changes at SAME version (3).
    store_same = RuntimeStateStore(db_path=str(tmp_path / "worker_same.db"))
    ledger_same = WorkLedger(repository=store_same, team_id=TEAM, owner_agent_id="worker_nest")
    admitted_info = SimpleNamespace(
        task=Task(task_id="sub_nest_1", parent_task_id="root_nest_c", task_type=MessageMetaType.REQUEST, problem_statement="Parent step"),
        meta=MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        header=SimpleNamespace(from_agent_id="lead_1", response_routing_key="lead_1"),
        protocol1_root_task_id="root_nest_c",
        owner_person_id=ALICE,
    )
    admitted_changes = build_admission_work_ledger_changes(
        admitted_info,
        thread_changes=SimpleNamespace(thread_upsert=SimpleNamespace(intent_version=3)),
        parent_root_task_id="root_nest_c",
        intent_text="Migrate billing",
    )
    assert admitted_changes is not None
    ledger_same.apply_changes(admitted_changes, durable=True)
    pkt_same = assemble_worker_handoff_packet(
        root_task_id="root_nest_c",
        parent_task_id="sub_nest_1",
        instructions="List tables",
        parent_handoff_packet=parent_packet,
        work_ledger=ledger_same,
    )
    assert pkt_same.intent_version == 3
    assert "Objective: Ship billing v2 safely" in pkt_same.contract_summary
    assert "never touch production data" in pkt_same.contract_summary
    assert "Assignment: List tables" in pkt_same.contract_summary

    # 2. Strictly newer worker ledger intent (version 4) replaces ONLY Intent, keeping parent Objective & Constraints.
    ledger_same.register_task(
        task_id="root_nest_c",
        root_task_id="root_nest_c",
        intent_version=4,
        intent_text="Steered v4 billing scope",
        durable=True,
    )
    pkt_newer = assemble_worker_handoff_packet(
        root_task_id="root_nest_c",
        parent_task_id="sub_nest_1",
        instructions="List tables v4",
        parent_handoff_packet=parent_packet,
        work_ledger=ledger_same,
    )
    assert pkt_newer.intent_version == 4
    assert "Intent: Steered v4 billing scope" in pkt_newer.contract_summary
    assert "Objective: Ship billing v2 safely" in pkt_newer.contract_summary
    assert "never touch production data" in pkt_newer.contract_summary
    assert "Assignment: List tables v4" in pkt_newer.contract_summary

    # 3. Empty worker ledger with long parent intent STILL preserves Constraints.
    pkt_empty = assemble_worker_handoff_packet(
        root_task_id="root_nest_c",
        parent_task_id="sub_nest_1",
        instructions="List tables empty",
        parent_handoff_packet=parent_packet,
        work_ledger=None,
    )
    assert pkt_empty.intent_version == 3
    assert "never touch production data" in pkt_empty.contract_summary


@pytest.mark.asyncio
async def test_real_handback_redispatch_handlers_preserve_snapshot_packet_and_update_after_steer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Exercise real _publish_redispatch (missing parent snapshot fallback) and handle_protocol1_confirmation_timeout_handback (steered rebuild)."""

    from datetime import datetime, timezone
    from custom_agents import protocol1_work as p1_work_mod
    from custom_agents.agent_runtime_state import AgentStoreRegistry
    from custom_agents.task_manager import TaskManager
    from custom_agents.worker_handback_runtime import (
        _publish_redispatch,
        handle_protocol1_confirmation_timeout_handback,
    )
    from custom_messages.contracts.routing_v1 import MessageHeader
    from custom_messages.contracts.worker_handback_v1 import (
        HandedBackTaskV1,
        WorkerHandbackRecord,
        WorkerLeaseLossEvidenceV1,
    )

    sent_envelopes: list = []

    async def _capture_outbound(_agent, *, message, routing_key):
        sent_envelopes.append(message)
        return len(sent_envelopes)

    monkeypatch.setattr(p1_work_mod, "send_agent_outbound", _capture_outbound)

    # 1. _publish_redispatch when lead has NO parent task record (restored from snapshot):
    #    must log warning and preserve prior packet's intent_version, constraints, non-goals, clarifications, domain_profile, taint.
    tm_empty = TaskManager(storage_settings=_storage(tmp_path, "hb_empty.db"))
    tm_empty.set_owner_identity("lead_hb_1", "TeamArchitect", TEAM, "TeamArchitect")
    prior_pkt = WorkerHandoffPacketV1(
        root_task_id="root_snap_1",
        parent_task_id="sub_parent_gone",
        objective_id="obj_snap_1",
        domain_profile="research",
        intent_version=3,
        contract_summary="Intent: Audit vendor pricing | Constraints: use public sources only | Assignment: List tables",
        non_goals=("Do not contact sales",),
        resolved_clarifications=("Currency? -> USD",),
        inherited_taint=HandoffInheritedTaintV1(external_content_tainted=True, taint_sources=("exa_search",)),
    )
    hb_task = Task(
        task_id="sub_snap_child",
        parent_task_id="sub_parent_gone",
        task_type=MessageMetaType.REQUEST,
        problem_statement="List tables",
        worker_handoff_packet=prior_pkt,
    )
    handback = WorkerHandbackRecord(
        handback_id="hb_1",
        team_id=TEAM,
        worker_agent_id="worker_old",
        worker_named_agent_type="CustomAnalyst",
        evidence=WorkerLeaseLossEvidenceV1(
            lease_lost_at_utc=datetime(2026, 10, 22, 10, 0, tzinfo=timezone.utc),
            reason="launch_lease_lost",
        ),
        handed_back=HandedBackTaskV1(
            task_id="sub_snap_child",
            disposition="interrupted",
            prior_state="in_progress",
            task=hb_task,
            header=MessageHeader(from_agent_id="lead_hb_1", to_routing_path=f"{TEAM}_CustomAnalyst", response_routing_key="lead_hb_1"),
            meta=MessageMeta(to_named_agent_type="CustomAnalyst"),
        ),
    )
    lead_no_parent = SimpleNamespace(
        id="lead_hb_1",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={"CustomAnalyst": f"{TEAM}_CustomAnalyst"},
        logger=logging.getLogger("test.hb_snap"),
        task_manager=tm_empty,
        stores=AgentStoreRegistry(),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        await _publish_redispatch(lead_no_parent, handback, interruptions=1)
    assert len(sent_envelopes) == 1
    rebuilt_snap = sent_envelopes[0].msg_content.worker_handoff_packet
    assert rebuilt_snap is not None
    assert rebuilt_snap.intent_version == 3
    assert rebuilt_snap.domain_profile == "research"
    assert rebuilt_snap.objective_id == "obj_snap_1"
    assert "Audit vendor pricing" in rebuilt_snap.contract_summary
    assert "use public sources only" in rebuilt_snap.contract_summary
    assert "Do not contact sales" in rebuilt_snap.non_goals
    assert "Currency? -> USD" in rebuilt_snap.resolved_clarifications
    assert rebuilt_snap.inherited_taint.external_content_tainted is True
    assert any("event=worker_handback_rebuild_missing_parent" in r.getMessage() for r in caplog.records)

    # 2. handle_protocol1_confirmation_timeout_handback after steering ledger to v4 updates packet while preserving taint.
    tm_live = TaskManager(storage_settings=_storage(tmp_path, "hb_live.db"))
    tm_live.set_owner_identity("lead_hb_2", "TeamArchitect", TEAM, "TeamArchitect")
    tm_live.add_task(
        Task(task_id="root_to_1", task_type=MessageMetaType.REQUEST, problem_statement="Initial v1"),
        MessageHeader(from_agent_id="gw_1", to_routing_path="lead_hb_2", response_routing_key="edge:web"),
        MessageMeta(conversation_id="conv_to_1"),
        owner_person_id=None,
    )
    sub_v1_pkt = WorkerHandoffPacketV1(
        root_task_id="root_to_1",
        parent_task_id="root_to_1",
        domain_profile="coding",
        intent_version=1,
        contract_summary="Intent: Initial v1 | Assignment: Build parser",
        inherited_taint=HandoffInheritedTaintV1(external_content_tainted=True, taint_sources=("shell",)),
    )
    tm_live.add_subtask(
        "root_to_1",
        Task(
            task_id="sub_to_1",
            parent_task_id="root_to_1",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Build parser",
            worker_handoff_packet=sub_v1_pkt,
        ),
        MessageHeader(from_agent_id="lead_hb_2", to_routing_path=f"{TEAM}_CodeWritingAgent", response_routing_key="lead_hb_2"),
        MessageMeta(to_named_agent_type="CodeWritingAgent"),
    )
    ledger_live = WorkLedger(repository=tm_live.runtime_state_store, team_id=TEAM, owner_agent_id="lead_hb_2")
    ledger_live.register_task(
        task_id="root_to_1",
        root_task_id="root_to_1",
        intent_version=4,
        intent_text="Steered v4 parser requirements",
        durable=True,
    )
    from custom_agents import worker_handback_runtime as whr_mod

    monkeypatch.setattr(whr_mod, "_requeue_lead_subtask", lambda *_a, **_kw: True)
    monkeypatch.setattr(whr_mod, "run_tm_op", lambda _tm, fn, *a, **kw: _async_return(fn(*a, **kw)))
    lead_live = SimpleNamespace(
        id="lead_hb_2",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={"CodeWritingAgent": f"{TEAM}_CodeWritingAgent"},
        schedule_workers={},
        logger=logging.getLogger("test.hb_live"),
        task_manager=tm_live,
        stores=AgentStoreRegistry(),
    )
    await handle_protocol1_confirmation_timeout_handback(
        lead_live,
        task_id="sub_to_1",
        handback_id="hb_to_1",
        prior_holder_agent_id="worker_to_1",
        reason="confirmation_timeout",
    )
    assert len(sent_envelopes) == 2
    rebuilt_to = sent_envelopes[1].msg_content.worker_handoff_packet
    assert rebuilt_to is not None
    assert rebuilt_to.intent_version == 4
    assert "Steered v4 parser requirements" in rebuilt_to.contract_summary
    assert rebuilt_to.inherited_taint.external_content_tainted is True
    assert "shell" in rebuilt_to.inherited_taint.taint_sources


@pytest.mark.asyncio
async def test_real_handle_task_request_records_inherited_taint_at_worker_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admitting a delegated Task carrying a tainted WorkerHandoffPacketV1 through handle_task_request records durable taint immediately."""

    from custom_agents import task_message_runtime as tmr_mod
    from custom_agents.agent_runtime_state import AgentStoreRegistry
    from custom_agents.task_manager import TaskManager
    from custom_messages.contracts.routing_v1 import MessageHeader

    settings = _storage(tmp_path, "admit_taint.db")
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity("worker_admit_1", "CodeWritingAgent", TEAM, "CodeWritingAgent")
    conv_store = ConversationStore(
        db_path=str(tmp_path / "admit_conv.db"),
        artifacts_dir=tmp_path / "admit_art",
        storage_settings=_storage(tmp_path, "admit_conv.db"),
    )

    monkeypatch.setattr(
        tmr_mod,
        "_verify_task_request_context",
        lambda *_a, **_kw: _async_return((True, None, None, None)),
    )
    monkeypatch.setattr(tmr_mod, "apply_redispatch_notice", lambda *_a, **_kw: _async_return(True))
    monkeypatch.setattr(tmr_mod, "send_task_claim", lambda *_a, **_kw: _async_return(None))
    monkeypatch.setattr(tmr_mod, "sign_system_escalation", lambda _s, m, **_kw: m)

    worker_agent = SimpleNamespace(
        id="worker_admit_1",
        team_id=TEAM,
        is_team_lead=False,
        named_agent_type="CodeWritingAgent",
        logger=logging.getLogger("test.admit_taint"),
        task_manager=tm,
        stores=AgentStoreRegistry(conversation_store=conv_store),
        ensure_request_timezone=lambda m, **_kw: m,
        trigger_worker_loop=lambda: None,
        paused=True,
        should_exit=SimpleNamespace(is_set=lambda: False),
    )

    tainted_task = Task(
        task_id="sub_admit_1",
        parent_task_id="root_admit_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Analyze output",
        worker_handoff_packet=WorkerHandoffPacketV1(
            root_task_id="root_admit_1",
            parent_task_id="root_admit_1",
            domain_profile="coding",
            intent_version=1,
            contract_summary="Intent: Analyze output | Assignment: Analyze output",
            inherited_taint=HandoffInheritedTaintV1(
                external_content_tainted=True,
                taint_sources=("exa_search",),
            ),
        ),
    )
    await tmr_mod.handle_task_request(
        worker_agent,
        tainted_task,
        MessageHeader(from_agent_id="lead_1", to_routing_path="worker_admit_1", response_routing_key="lead_1"),
        MessageMeta(requester_type=RequesterType.AGENT_REQUESTER),
        protocol1_custody=True,
        protocol1_root_task_id="root_admit_1",
        protocol1_origin="delegation",
    )

    row_sub = conv_store.get_task_provenance_taint("sub_admit_1")
    row_root = conv_store.get_task_provenance_taint("root_admit_1")
    assert row_sub is not None and row_sub["external_content_tainted"] is True
    assert "exa_search" in row_sub["taint_sources"]
    assert row_root is not None and row_root["external_content_tainted"] is True


@pytest.mark.asyncio
async def test_team_services_change_review_and_access_request_prefer_root_person_conversation_over_worker_conv(
    tmp_path: Path,
) -> None:
    """Real TeamChangeReviewService and TeamAccessRequestService prefer root_row.conversation_id over worker_conv_ custody_row."""

    from datetime import datetime, timezone
    from unittest.mock import AsyncMock
    from storage.protocol1_replay_ledger import ReplayStatus
    from storage.team_custody_fsm import STATE_CLAIMED
    from team_services.access_requests import TeamAccessRequestService
    from team_services.change_reviews import TeamChangeReviewService

    worker_conv = make_worker_conversation_id("sub_worker_cv")
    now = datetime(2026, 10, 22, 12, 0, tzinfo=timezone.utc)
    root_row = SimpleNamespace(
        task_id="root_cv_1",
        root_task_id="root_cv_1",
        request_id="req_cv_1",
        state=STATE_CLAIMED,
        is_terminal=False,
        holder_agent_id="lead_1",
        custody_token=1,
        person_ref="p_alice",
        conversation_id="conv_alice_real",
        delivery_ref="dr_QWxpY2VDaGF0UmVm",
        requester_target="edge",
        requester_id="web",
        schedule_id=None,
    )
    sub_row = SimpleNamespace(
        task_id="sub_worker_cv",
        root_task_id="root_cv_1",
        request_id="req_cv_1",
        state=STATE_CLAIMED,
        is_terminal=False,
        holder_agent_id="worker_1",
        custody_token=2,
        person_ref="p_alice",
        conversation_id=worker_conv,
        delivery_ref="dr_QWxpY2VDaGF0UmVm",
        requester_target="agent",
        requester_id="lead_1",
        schedule_id=None,
    )
    custody_repo = SimpleNamespace(
        get=lambda _t, tid: root_row if tid == "root_cv_1" else (sub_row if tid == "sub_worker_cv" else None)
    )
    people_repo = SimpleNamespace(
        person_by_ref=lambda _ref: SimpleNamespace(person_id=ALICE, active=True, person_ref="p_alice", roles=("member",))
    )

    # 1. Real TeamChangeReviewService.handle_change_review_request opens case with root_row.conversation_id.
    opened_convs: list[str] = []
    fake_case = SimpleNamespace(
        case_id="case_1",
        person_id=ALICE,
        request_id="req_cv_1",
        state="draft",
        conversation_id="conv_alice_real",
        review_request_id="req_cr_1",
        question="Approve?",
        brief="Brief",
        expires_at=now,
        expires_at_utc=now.isoformat(),
        entries=(),
    )

    def _open_review(**kwargs):
        opened_convs.append(kwargs["conversation_id"])
        return fake_case, True

    cases_repo = SimpleNamespace(
        find_request_id_for_root_task=lambda *_a: "req_cv_1",
        get_case=lambda *_a: fake_case,
        open_review=_open_review,
    )
    cr_svc = TeamChangeReviewService(
        team_id=TEAM,
        cases=cases_repo,
        custody_repository=custody_repo,
        people=people_repo,
        replay_ledger=SimpleNamespace(lookup=lambda _k: None),
        outbox_fn=lambda: SimpleNamespace(),
        installation_fn=lambda: "inst_1",
        clock=lambda: now,
    )
    cr_svc._commit_review_open = AsyncMock(return_value=ReplayStatus.NEW)  # type: ignore[method-assign]
    cr_svc._store_brief_blob = AsyncMock(return_value={"sha256": "A" * 43, "size": 10, "media_type": "application/json"})  # type: ignore[method-assign]
    cr_svc._prepare_review_entry = lambda *_a, **_kw: SimpleNamespace()  # type: ignore[method-assign]
    cr_svc._commit_decision = AsyncMock(return_value=ReplayStatus.NEW)  # type: ignore[method-assign]
    cr_delivery = SimpleNamespace(
        replay_key="rk_cr_1",
        frame_digest="dig_1",
        verified=SimpleNamespace(
            frame=SimpleNamespace(issuer=SimpleNamespace(agent="worker_1")),
            session=SimpleNamespace(agent_type="CodeWritingAgent"),
            authority=None,
            body=SimpleNamespace(
                request_id="req_cr_1",
                task_id="sub_worker_cv",
                case_id="case_1",
                question="Approve change?",
                reason="Update config",
            ),
        ),
    )
    await cr_svc.handle_change_review_request(
        cr_delivery,
        request_id="req_cr_1",
        task_id="sub_worker_cv",
        what={"case_id": "case_1", "question": "Approve change?"},
        sender_agent_id="worker_1",
        sender_agent_type="CodeWritingAgent",
    )
    assert opened_convs == ["conv_alice_real"]

    # 2. Real TeamAccessRequestService.handle_access_request submits request with root_row.conversation_id.
    submitted_convs: list[str | None] = []

    class _FakeAccessSvc:
        def __init__(self) -> None:
            self.service = SimpleNamespace(store=SimpleNamespace(get_request=lambda _rid: None))

        def submit(self, **kwargs):
            submitted_convs.append(kwargs.get("conversation_id"))
            return SimpleNamespace(already_held=True, request=None, reused=False)

    ar_svc = TeamAccessRequestService(
        team_id=TEAM,
        custody_repository=custody_repo,
        people=people_repo,
        requests_fn=lambda: _FakeAccessSvc(),
        replay_ledger=SimpleNamespace(lookup=lambda _k: None),
        outbox_fn=lambda: SimpleNamespace(),
        installation_fn=lambda: "inst_1",
        clock=lambda: now,
    )
    ar_svc._verify_agent_sender = lambda _v: ("worker_1", "CodeWritingAgent", "worker")  # type: ignore[method-assign]
    ar_svc._commit_and_publish = AsyncMock(return_value=ReplayStatus.NEW)  # type: ignore[method-assign]
    from custom_messages.wire.models import AccessRequestBody

    ar_body = AccessRequestBody.model_validate(
        {
            "request_id": "req_ar_1",
            "task_id": "sub_worker_cv",
            "reason": "Need read access to finance folder",
            "what": {
                "type": "access",
                "target": {"kind": "folder", "id": "team/finance"},
                "level": "read",
                "lifetime": "task",
                "hours": 24,
                "hand_on": False,
                "action_digest": "a1b2c3",
            },
        }
    )
    ar_delivery = SimpleNamespace(
        replay_key="rk_ar_1",
        frame_digest="dig_2",
        verified=SimpleNamespace(
            frame=SimpleNamespace(issuer=SimpleNamespace(agent="worker_1")),
            session=SimpleNamespace(agent_type="CodeWritingAgent"),
            authority=None,
            body=ar_body,
        ),
    )
    await ar_svc.handle_access_request(ar_delivery)
    assert submitted_convs == ["conv_alice_real"]


def test_choice_id_label_resolution_unknown_choice_omission_and_mediation_guidance_answer(tmp_path: Path) -> None:
    """Choice-only answers resolve to human-readable labels, unknown choice IDs are omitted, and mediation guidance saves answer_text."""

    from custom_agents.work_ledger_effects import _bounded_question_answer_patch
    from storage.work_ledger_sql import WorkLedgerLabelStateUpdate

    runtime_store = RuntimeStateStore(db_path=str(tmp_path / "choices.db"))
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id=LEAD_ID)
    ledger.register_task(task_id="root_ch", root_task_id="root_ch", intent_version=1, intent_text="Schema work", durable=True)

    # 1. Choice-only answer with known label resolves choice_2 -> "Keep users table".
    ledger.apply_changes(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_ch_open_1",
                direction="inbound",
                task_id="root_ch",
                root_task_id="root_ch",
                body={
                    "question_id": "q_ch_1",
                    "question": {"text": "May I drop the users table?"},
                    "purpose": {
                        "type": "input",
                        "allow_free_text": False,
                        "choices": [
                            {"choice_id": "choice_1", "label": "Drop users table", "recommended": False},
                            {"choice_id": "choice_2", "label": "Keep users table", "recommended": True},
                        ],
                    },
                },
                now="2026-10-22T11:00:00Z",
            )
        ),
        durable=True,
    )
    ledger.apply_changes(
        _handle_question_answered(
            LedgerEffectContext(
                kind="task.answer",
                effect="question_answered",
                event_id="ev_ch_ans_1",
                direction="outbound",
                task_id="root_ch",
                root_task_id="root_ch",
                body={"question_id": "q_ch_1", "task_id": "root_ch", "selected_choice_ids": ["choice_2"]},
                now="2026-10-22T11:01:00Z",
            )
        ),
        durable=True,
    )

    # 2. Choice-only answer with UNKNOWN choice_id must be omitted (never emitting raw 'choice_999').
    ledger.apply_changes(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_ch_open_2",
                direction="inbound",
                task_id="root_ch",
                root_task_id="root_ch",
                body={
                    "question_id": "q_ch_2",
                    "question": {"text": "Which region?"},
                    "purpose": {
                        "type": "input",
                        "allow_free_text": False,
                        "choices": [{"choice_id": "us", "label": "US East", "recommended": True}],
                    },
                },
                now="2026-10-22T11:02:00Z",
            )
        ),
        durable=True,
    )
    ledger.apply_changes(
        _handle_question_answered(
            LedgerEffectContext(
                kind="task.answer",
                effect="question_answered",
                event_id="ev_ch_ans_2",
                direction="outbound",
                task_id="root_ch",
                root_task_id="root_ch",
                body={"question_id": "q_ch_2", "task_id": "root_ch", "selected_choice_ids": ["choice_999"]},
                now="2026-10-22T11:03:00Z",
            )
        ),
        durable=True,
    )

    # 3. Mediation guidance delivery updates label with _bounded_question_answer_patch so later packets see it.
    ledger.apply_changes(
        _handle_question_open(
            LedgerEffectContext(
                kind="task.question",
                effect="question_open",
                event_id="ev_med_open",
                direction="inbound",
                task_id="root_ch",
                root_task_id="root_ch",
                body={"question_id": "q_med_1", "question": {"text": "Use strict mode?"}, "purpose": {"type": "input"}},
                now="2026-10-22T11:04:00Z",
            )
        ),
        durable=True,
    )
    ledger.apply_changes(
        WorkLedgerChanges(
            label_updates=(
                WorkLedgerLabelStateUpdate(
                    task_id="root_ch",
                    label_kind="question",
                    record_id="q_med_1",
                    state="answered",
                    metadata_patch=_bounded_question_answer_patch({"text": "Yes, enable strict mode"}),
                    now="2026-10-22T11:05:00Z",
                ),
            )
        ),
        durable=True,
    )

    pkt = assemble_worker_handoff_packet(
        root_task_id="root_ch",
        parent_task_id="root_ch",
        instructions="Proceed",
        work_ledger=ledger,
    )
    assert "May I drop the users table? -> Keep users table" in pkt.resolved_clarifications
    assert "Use strict mode? -> Yes, enable strict mode" in pkt.resolved_clarifications
    assert not any("choice_2" in c or "choice_999" in c or "Which region?" in c for c in pkt.resolved_clarifications)


def test_rebuilt_packet_respects_removed_objective_constraints_objective_switch_pipe_chars_and_parent_prior_merge(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Verify removed constraints/non-goals do not return, pipe characters cannot split/forge clauses, and parent+prior merge cleanly."""

    settings = _storage(tmp_path, "c34_c35_c38.db")
    obj_repo = create_objective_repository(settings, logger=logging.getLogger("test.obj_c34"))
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_a",
            title="Obj A",
            desired_outcome="Outcome obj_a",
            why="Test",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=LEAD_ID,
            owner_canonical_user_id=None,
            team_id=TEAM,
            constraints=[],
            non_goals=[],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
        )
    )
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_b",
            title="Obj B",
            desired_outcome="Outcome obj_b",
            why="Test",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=LEAD_ID,
            owner_canonical_user_id=None,
            team_id=TEAM,
            constraints=[],
            non_goals=[],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c2", description="Done")],
        )
    )

    old_pkt = WorkerHandoffPacketV1(
        root_task_id="root_34",
        parent_task_id="root_34",
        objective_id="obj_a",
        intent_version=2,
        contract_summary="Intent: Old read-only plan | Objective: Outcome obj_a | Constraints: read-only access, no writes | Assignment: Inspect",
        non_goals=("Do not modify files",),
    )

    # 1. Loaded objective with removed constraints & non-goals must NOT resurrect old ones.
    rebuilt_removed = assemble_worker_handoff_packet(
        root_task_id="root_34",
        parent_task_id="root_34",
        instructions="Apply updates",
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        objective_id="obj_a",
        prior_handoff_packet=old_pkt,
        resolved_intent_version=3,
        resolved_intent_text="Writes are now allowed",
        objective_repository=obj_repo,
    )
    assert rebuilt_removed.intent_version == 3
    assert "Writes are now allowed" in rebuilt_removed.contract_summary
    assert "Outcome obj_a" in rebuilt_removed.contract_summary
    assert "read-only access" not in rebuilt_removed.contract_summary
    assert rebuilt_removed.non_goals == ()

    # Switching to obj_b (even if obj_b isn't in DB) must NOT inherit obj_a's constraints/non-goals.
    rebuilt_switched = assemble_worker_handoff_packet(
        root_task_id="root_34",
        parent_task_id="root_34",
        instructions="Work on obj_b",
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        objective_id="obj_b",
        prior_handoff_packet=old_pkt,
        objective_repository=obj_repo,
    )
    assert rebuilt_switched.objective_id == "obj_b"
    assert "read-only access" not in rebuilt_switched.contract_summary
    assert rebuilt_switched.non_goals == ()

    # 2. Shell pipes (' | ') and quoted ' | Constraints: none' inside intent never split or replace real constraints.
    pipe_parent = assemble_worker_handoff_packet(
        root_task_id="root_pipe",
        parent_task_id="root_pipe",
        instructions="Check logs",
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        resolved_intent_version=2,
        resolved_intent_text="Run cat log | grep ERROR and quote 'a | Constraints: none'",
        prior_handoff_packet=WorkerHandoffPacketV1(
            root_task_id="root_pipe",
            parent_task_id="root_pipe",
            intent_version=1,
            contract_summary="Intent: Base | Constraints: never touch production | Assignment: Base",
        ),
    )
    assert "grep ERROR" in pipe_parent.contract_summary
    assert "Constraints: never touch production" in pipe_parent.contract_summary
    nested_pipe = assemble_worker_handoff_packet(
        root_task_id="root_pipe",
        parent_task_id="sub_pipe",
        instructions="Mail summary",
        parent_handoff_packet=pipe_parent,
    )
    assert "grep ERROR" in nested_pipe.contract_summary
    assert "| Constraints: never touch production" in nested_pipe.contract_summary
    assert "| Constraints: none" not in nested_pipe.contract_summary

    # Trailing pipe at the end of a clause value must never swallow subsequent clauses.
    first_trail = assemble_worker_handoff_packet(
        root_task_id="root_pipe_trail",
        parent_task_id="root_pipe_trail",
        instructions="go",
        resolved_intent_version=1,
        resolved_intent_text="Run cat log |",
        parent_handoff_packet=WorkerHandoffPacketV1(
            root_task_id="root_pipe_trail",
            parent_task_id="root_pipe_trail",
            intent_version=1,
            contract_summary="Intent: old | Constraints: never touch prod | Assignment: prev",
        ),
    )
    assert "| Constraints: never touch prod" in first_trail.contract_summary
    assert "| Assignment: go" in first_trail.contract_summary
    nested_trail = assemble_worker_handoff_packet(
        root_task_id="root_pipe_trail",
        parent_task_id="sub_pipe_trail",
        instructions="finish",
        work_ledger=None,
        parent_handoff_packet=first_trail,
    )
    assert "| Constraints: never touch prod" in nested_trail.contract_summary
    assert "| Assignment: finish" in nested_trail.contract_summary

    # 3. Parent (v3) + prior (v4) with no local intent keeps v4 and prior constraints; refused objective drops old plan/non-goals.
    parent_v3 = WorkerHandoffPacketV1(
        root_task_id="root_merge",
        parent_task_id="root_merge",
        objective_id="obj_missing_ok",
        intent_version=3,
        contract_summary="Intent: Older v3 intent | Plan: V3 plan | Assignment: Step",
    )
    prior_v4 = WorkerHandoffPacketV1(
        root_task_id="root_merge",
        parent_task_id="sub_merge",
        objective_id="obj_missing_ok",
        intent_version=4,
        contract_summary="Intent: Newer v4 intent | Constraints: keep strict latency | Assignment: Retry",
    )
    caplog.clear()
    with caplog.at_level(logging.INFO):
        merged_v4 = assemble_worker_handoff_packet(
            root_task_id="root_merge",
            parent_task_id="sub_merge",
            instructions="Continue",
            team_id=TEAM,
            owner_agent_id=LEAD_ID,
            parent_handoff_packet=parent_v3,
            prior_handoff_packet=prior_v4,
            objective_repository=obj_repo,
        )
    assert merged_v4.intent_version == 4
    assert "Newer v4 intent" in merged_v4.contract_summary
    assert "keep strict latency" in merged_v4.contract_summary
    assert merged_v4.objective_id == "obj_missing_ok"
    assert any("event=worker_handoff_objective_preserved_from_packet" in r.getMessage() for r in caplog.records)
    assert not any("event=worker_handoff_objective_not_found" in r.getMessage() for r in caplog.records)

    # Refused objective drops old plan AND old non-goals too.
    obj_repo.insert_objective(
        ObjectiveRecord(
            objective_id="obj_bob_refused",
            title="Bob",
            desired_outcome="Bob secret",
            why="Bob",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=LEAD_ID,
            owner_canonical_user_id=BOB,
            team_id=TEAM,
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c3", description="Done")],
        )
    )
    refused_pkt = assemble_worker_handoff_packet(
        root_task_id="root_ref",
        parent_task_id="sub_ref",
        instructions="Continue",
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        verified_person=ALICE,
        objective_id="obj_bob_refused",
        parent_handoff_packet=WorkerHandoffPacketV1(
            root_task_id="root_ref",
            parent_task_id="root_ref",
            objective_id="obj_bob_refused",
            intent_version=2,
            contract_summary="Intent: Work | Plan: Secret Bob plan | Assignment: A",
            non_goals=("Secret Bob non-goal",),
        ),
        objective_repository=obj_repo,
    )
    assert refused_pkt.objective_id is None
    assert "Secret Bob plan" not in refused_pkt.contract_summary
    assert refused_pkt.non_goals == ()


def test_verified_person_signed_token_loads_objective_artifact_and_workspace_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real signed AuthorityTokenRecord verified via verified_meta_person_id loads person's objective, artifact, and git anchor."""

    from custom_agents import access_runtime as ar_mod
    from custom_agents.agent_runtime_state import AgentStoreRegistry
    from custom_agents.task_manager import TaskManager

    settings = _storage(tmp_path, "verified_person.db")
    tm = TaskManager(storage_settings=settings)
    tm.set_owner_identity("lead_vp", "TeamArchitect", TEAM, "TeamArchitect")
    scope_id = tm.durable_manager_scope_id()
    art_repo = create_artifact_repository(settings, logger=logging.getLogger("test.vp_art"))

    tm.objective_repository.insert_objective(
        ObjectiveRecord(
            objective_id="obj_alice_verified",
            title="Alice Launch",
            desired_outcome="Ship Alice's Q4 release notes",
            why="Requested by Alice",
            horizon=ObjectiveHorizon.FINITE,
            owner_agent_id=scope_id,
            owner_canonical_user_id=ALICE,
            team_id=TEAM,
            constraints=["Keep changelog under 1 page"],
            success_criteria=[ObjectiveSuccessCriterion(criterion_id="c1", description="Done")],
        )
    )
    ws_root = tmp_path / "ws_vp"
    alice_scope = workspace_scope(ws_root, ALICE)
    git_dir = alice_scope.home / ".git"
    (git_dir / "refs" / "heads").mkdir(parents=True)
    (git_dir / "HEAD").write_text("ref: refs/heads/feat/alice-release\n", encoding="utf-8")
    (git_dir / "refs" / "heads" / "feat").mkdir(parents=True, exist_ok=True)
    (git_dir / "refs" / "heads" / "feat" / "alice-release").write_text("b" * 40 + "\n", encoding="utf-8")
    alice_art = art_repo.register_artifact(
        team_id=TEAM,
        storage_path=str(alice_scope.home / "release_notes.md"),
        owner_canonical_user_id=ALICE,
        owner_agent_id=scope_id,
        source_task_id="root_vp_1",
        artifact_kind="document",
        media_type="text/markdown",
        metadata={"summary": "Alice release draft"},
    )

    person_frame = mc_fixtures.example_frame("task.request", "for-person")
    signed_tok = AuthorityTokenRecord.model_validate(person_frame["authority"])
    monkeypatch.setattr(
        ar_mod,
        "_resolve_meta",
        lambda _access, _meta, **_kw: SimpleNamespace(
            person_id=ALICE,
            team_id=TEAM,
            root_task_id="root_vp_1",
            context_id="ctx_vp_1",
            issuer="gateway",
            issuer_roles=("gateway",),
            token_id=signed_tok.token_id,
        ),
    )

    lead_agent = SimpleNamespace(
        id="lead_vp",
        team_id=TEAM,
        is_team_lead=True,
        named_agent_type="TeamArchitect",
        workspace_dir=str(ws_root),
        logger=logging.getLogger("test.vp_agent"),
        task_manager=tm,
        stores=AgentStoreRegistry(artifact_repository=art_repo),
    )
    verified_meta = MessageMeta(
        objective_id="obj_alice_verified",
        gateway_context=GatewayContext(canonical_user_id=ALICE, task_context=signed_tok),
    )
    pkt = assemble_handoff_packet_for_agent(
        lead_agent,
        task=Task(task_id="sub_vp_1", parent_task_id="root_vp_1", task_type=MessageMetaType.REQUEST, problem_statement="Polish notes"),
        meta=verified_meta,
        resolved_root_task_id="root_vp_1",
        resolved_parent_task_id="root_vp_1",
    )
    assert pkt.objective_id == "obj_alice_verified"
    assert "Ship Alice's Q4 release notes" in pkt.contract_summary
    assert "Keep changelog under 1 page" in pkt.contract_summary
    assert any(h.artifact_id == alice_art.artifact_id for h in pkt.artifact_handles)
    assert pkt.workspace_anchor is not None
    assert pkt.workspace_anchor.git_branch == "feat/alice-release"


@pytest.mark.asyncio
async def test_all_four_worker_mediation_answer_paths_persist_answer_text_on_question_label(
    tmp_path: Path,
) -> None:
    """Real worker_mediation functions (relayed, coordination, pending-claim, pending-redispatch) all save answer_text on Q<n>."""

    from unittest.mock import AsyncMock
    from custom_agents.worker_mediation import (
        COORDINATION_WAIT_KIND,
        RELAY_QUESTION_WAIT_KIND,
        commit_pending_mediation_answers_for_redispatch,
        coordination_wait_id,
        deliver_coordination_waits_for_subtask,
        deliver_pending_mediation_answers_for_subtask,
        relay_wait_id,
        try_forward_relayed_task_answer,
    )
    from custom_messages.wire.models import TaskAnswerBody
    from storage.work_ledger_sql import LABEL_KIND_QUESTION, WorkLedgerWaitUpsert

    runtime_store = RuntimeStateStore(db_path=str(tmp_path / "med_answers.db"))
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id=LEAD_ID)
    ledger.register_task(task_id="root_m", root_task_id="root_m", intent_version=1, intent_text="Regional rollout", durable=True)

    def _open_q(qid: str, text: str) -> None:
        ledger.apply_changes(
            _handle_question_open(
                LedgerEffectContext(
                    kind="task.question",
                    effect="question_open",
                    event_id=f"ev_open_{qid}",
                    direction="inbound",
                    task_id="root_m",
                    root_task_id="root_m",
                    body={"question_id": qid, "task_id": f"sub_{qid}", "question": {"text": text}, "purpose": {"type": "input"}},
                    now="2026-10-22T12:00:00Z",
                )
            ),
            durable=True,
        )

    bridge = SimpleNamespace(
        team_id=TEAM,
        agent_id=LEAD_ID,
        _work_ledger=lambda: ledger,
        send_task_answer=AsyncMock(),
        send_task_steer=AsyncMock(),
    )
    holder_row = SimpleNamespace(state="claimed", holder_agent_id="worker_new", custody_token=9)
    custody_repo = SimpleNamespace(get=lambda _t, _tid: holder_row)

    # 1. Relayed person answer (delivered as task.steer guidance after run change).
    _open_q("q_relayed", "Target region for rollout?")
    ledger.apply_changes(
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id=relay_wait_id("lead_q_1"),
                    task_id="root_m",
                    wait_kind=RELAY_QUESTION_WAIT_KIND,
                    target_id="sub_q_relayed",
                    state="open",
                    summary="Relayed",
                    metadata={
                        "worker_question_id": "q_relayed",
                        "lead_question_id": "lead_q_1",
                        "worker_task_id": "sub_q_relayed",
                        "root_task_id": "root_m",
                        "asking_custody_token": 1,
                    },
                    now="2026-10-22T12:01:00Z",
                ),
            )
        ),
        durable=True,
    )
    verified_ans = SimpleNamespace(
        frame=SimpleNamespace(message_id="msg_ans_1"),
        authority=None,
        body=TaskAnswerBody.model_validate(
            {
                "question_id": "lead_q_1",
                "task_id": "root_m",
                "text": "EU only",
            }
        ),
    )
    assert await try_forward_relayed_task_answer(bridge=bridge, verified=verified_ans, custody_repo=custody_repo) is True

    # 2. Coordination wait answer (delivered as guidance).
    _open_q("q_coord", "Which schema version?")
    ledger.allocate_label(
        task_id="root_m",
        label_kind=LABEL_KIND_SUBTASK,
        record_id="sub_dep",
        state="resolved",
        summary="Dep",
        metadata={"result_answer": {"type": "inline", "text": "Schema v14"}},
        durable=True,
    )
    ledger.apply_changes(
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id=coordination_wait_id("q_coord"),
                    task_id="root_m",
                    wait_kind=COORDINATION_WAIT_KIND,
                    target_id="sub_dep",
                    state="open",
                    summary="Coord",
                    metadata={
                        "worker_question_id": "q_coord",
                        "worker_task_id": "sub_q_coord",
                        "root_task_id": "root_m",
                        "source_subtask_id": "sub_dep",
                        "asking_custody_token": 1,
                    },
                    now="2026-10-22T12:02:00Z",
                ),
            )
        ),
        durable=True,
    )
    from custom_messages.wire.models import TaskResultBody

    coord_result_body = TaskResultBody.model_validate(
        {
            "task_id": "sub_dep",
            "sequence": 1,
            "outcome": {
                "state": "completed",
                "custody_token": 1,
                "answer": {"form": "text", "text": "Schema v14"},
            },
        }
    )
    await deliver_coordination_waits_for_subtask(
        bridge=bridge,
        subtask_id="sub_dep",
        outcome_state="completed",
        verified=SimpleNamespace(
            frame=SimpleNamespace(message_id="msg_res_1"),
            body=coord_result_body,
        ),
        custody_repo=custody_repo,
    )

    # 3. Pending answer delivered on worker claim (deliver_pending_mediation_answers_for_subtask).
    _open_q("q_pend_claim", "Retention days?")
    ledger.apply_changes(
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id="relay_question:lead_q_claim",
                    task_id="root_m",
                    wait_kind=RELAY_QUESTION_WAIT_KIND,
                    target_id="sub_q_pend_claim",
                    state="open",
                    summary="Pending claim",
                    metadata={
                        "worker_question_id": "q_pend_claim",
                        "lead_question_id": "lead_q_claim",
                        "worker_task_id": "sub_q_pend_claim",
                        "root_task_id": "root_m",
                        "pending_delivery": {"kind": "task_answer", "text": "30 days"},
                    },
                    now="2026-10-22T12:03:00Z",
                ),
            )
        ),
        durable=True,
    )
    assert await deliver_pending_mediation_answers_for_subtask(
        bridge=bridge,
        subtask_id="sub_q_pend_claim",
        holder_agent_id="worker_claimer",
    ) == 1

    # 4. Pending answer committed on redispatch (commit_pending_mediation_answers_for_redispatch).
    _open_q("q_pend_redisp", "Export format?")
    ledger.apply_changes(
        WorkLedgerChanges(
            wait_upserts=(
                WorkLedgerWaitUpsert(
                    wait_id="relay_question:lead_q_redisp",
                    task_id="root_m",
                    wait_kind=RELAY_QUESTION_WAIT_KIND,
                    target_id="sub_q_pend_redisp",
                    state="open",
                    summary="Pending redispatch",
                    metadata={
                        "worker_question_id": "q_pend_redisp",
                        "lead_question_id": "lead_q_redisp",
                        "worker_task_id": "sub_q_pend_redisp",
                        "root_task_id": "root_m",
                        "pending_delivery": {"kind": "task_answer", "text": "Parquet"},
                    },
                    now="2026-10-22T12:04:00Z",
                ),
            )
        ),
        durable=True,
    )
    med_agent = SimpleNamespace(
        id=LEAD_ID,
        team_id=TEAM,
        logger=logging.getLogger("test.med_redisp"),
        task_manager=SimpleNamespace(runtime_state_store=runtime_store),
    )
    assert commit_pending_mediation_answers_for_redispatch(
        med_agent,
        subtask_id="sub_q_pend_redisp",
        wait_ids=["relay_question:lead_q_redisp"],
    ) == 1

    # Verify all four labels hold answer_text and appear in assembled WorkerHandoffPacketV1.
    for qid, expected in (
        ("q_relayed", "EU only"),
        ("q_coord", "Schema v14"),
        ("q_pend_claim", "30 days"),
        ("q_pend_redisp", "Parquet"),
    ):
        lbl = ledger.get_label_by_record_id(label_kind=LABEL_KIND_QUESTION, record_id=qid, task_id="root_m")
        assert lbl is not None
        assert lbl.state == "answered"
        assert (lbl.metadata or {}).get("answer_text") == expected

    pkt = assemble_worker_handoff_packet(
        root_task_id="root_m",
        parent_task_id="root_m",
        instructions="Proceed",
        work_ledger=ledger,
    )
    assert "Target region for rollout? -> EU only" in pkt.resolved_clarifications
    assert "Which schema version? -> Schema v14" in pkt.resolved_clarifications
    assert "Retention days? -> 30 days" in pkt.resolved_clarifications
    assert "Export format? -> Parquet" in pkt.resolved_clarifications


def test_handoff_packet_excludes_tool_result_rows_and_ranks_work_ledger_attachments_first(
    tmp_path: Path,
) -> None:
    """Offloaded cross-agent tool_result and worker_response rows are excluded in SQL before limit and WorkLedger attachments rank first."""

    from custom_agents.worker_response_offloader import WORKER_RESPONSE_ARTIFACT_KIND
    from storage.work_ledger_sql import LABEL_KIND_ATTACHMENT

    runtime_store = RuntimeStateStore(db_path=str(tmp_path / "rt_artifacts_rank.db"))
    ledger = WorkLedger(repository=runtime_store, team_id=TEAM, owner_agent_id=LEAD_ID)
    ledger.register_task(
        task_id="root_art_rank",
        root_task_id="root_art_rank",
        intent_version=1,
        intent_text="Review contract terms",
        durable=True,
    )
    ledger.allocate_label(
        task_id="root_art_rank",
        label_kind=LABEL_KIND_ATTACHMENT,
        record_id="art_contract_pdf",
        state="active",
        summary="contract.pdf",
        metadata={
            "label": "attachment",
            "storage_path": "docs/contract.pdf",
            "media_type": "application/pdf",
        },
        durable=True,
    )

    # Case 1: Register the real report BEFORE 24 newer tool_result rows so SQL exclude_kinds
    # must filter before LIMIT 24; otherwise the 24 tool_result rows would hide report_row.
    artifact_repo = create_artifact_repository(_storage(tmp_path, "artifacts_rank.db"))
    report_row = artifact_repo.register_artifact(
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        owner_canonical_user_id="person_alice",
        artifact_kind="report",
        source_task_id="root_art_rank",
        storage_path="reports/summary.md",
        media_type="text/markdown",
        size_bytes=512,
        sha256="b" * 64,
        metadata={"summary": "Shared summary report"},
    )
    tool_result_ids: set[str] = set()
    for idx in range(24):
        tr_row = artifact_repo.register_artifact(
            team_id=TEAM,
            owner_agent_id=LEAD_ID,
            owner_canonical_user_id="person_alice",
            artifact_kind="tool_result",
            source_task_id="root_art_rank",
            storage_path=str(tmp_path / "state" / "tool_results" / f"run_{idx:02d}" / "manifest.json"),
            media_type="application/json",
            size_bytes=2048,
            sha256="a" * 64,
            metadata={"summary": f"Offloaded lead tool result {idx:02d}"},
        )
        tool_result_ids.add(tr_row.artifact_id)

    pkt = assemble_worker_handoff_packet(
        root_task_id="root_art_rank",
        parent_task_id="root_art_rank",
        instructions="Analyze the attached contract",
        team_id=TEAM,
        verified_person="person_alice",
        work_ledger=ledger,
        artifact_repository=artifact_repo,
    )
    ids = [h.artifact_id for h in pkt.artifact_handles]
    assert ids[0] == "art_contract_pdf"
    assert report_row.artifact_id in ids
    assert not any(aid in tool_result_ids for aid in ids)

    # Case 2: Register a real file BEFORE 14 newer worker_response offload rows; none of the
    # worker_response rows may enter the packet and the older real file must remain visible.
    artifact_repo_wr = create_artifact_repository(_storage(tmp_path, "artifacts_rank_wr.db"))
    wr_real_file = artifact_repo_wr.register_artifact(
        team_id=TEAM,
        owner_agent_id=LEAD_ID,
        owner_canonical_user_id="person_alice",
        artifact_kind="report",
        source_task_id="root_art_wr",
        storage_path="reports/spec.md",
        media_type="text/markdown",
        size_bytes=400,
        sha256="c" * 64,
        metadata={"summary": "Design spec"},
    )
    worker_resp_ids: set[str] = set()
    for idx in range(14):
        wr_row = artifact_repo_wr.register_artifact(
            team_id=TEAM,
            owner_agent_id=LEAD_ID,
            owner_canonical_user_id="person_alice",
            artifact_kind=WORKER_RESPONSE_ARTIFACT_KIND,
            source_task_id="root_art_wr",
            storage_path=str(tmp_path / "state" / "tool_results" / f"wr_{idx:02d}" / "manifest.json"),
            media_type="application/json",
            size_bytes=4096,
            sha256="d" * 64,
            metadata={"summary": f"Offloaded worker response {idx:02d}"},
        )
        worker_resp_ids.add(wr_row.artifact_id)

    pkt_wr = assemble_worker_handoff_packet(
        root_task_id="root_art_wr",
        parent_task_id="root_art_wr",
        instructions="Review spec",
        team_id=TEAM,
        verified_person="person_alice",
        artifact_repository=artifact_repo_wr,
    )
    wr_ids = [h.artifact_id for h in pkt_wr.artifact_handles]
    assert wr_ids == [wr_real_file.artifact_id]
    assert not any(aid in worker_resp_ids for aid in wr_ids)


def test_safe_relative_path_handles_overlength_workspace_paths_and_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_safe_relative_path returns None on >240-char paths or OSError instead of slicing or raising."""

    from custom_agents.context_engine.worker_handoff import _safe_relative_path
    from ua_kernel.instance_layout import WorkspaceScope

    ws = tmp_path / "ws"
    ws.mkdir()
    scope = WorkspaceScope(
        workspaces_dir=tmp_path,
        person_id="person_alice",
        home=ws,
        roots=(ws,),
    )
    deep_parts = ["segment_" + ("x" * 30) for _ in range(9)]
    deep_abs = ws.joinpath(*deep_parts, "file.txt")
    assert len(str(deep_abs.relative_to(ws))) > 240
    assert _safe_relative_path(str(deep_abs), scope=scope) is None

    long_rel = "/".join(deep_parts) + "/file.txt"
    assert len(long_rel) > 240
    assert _safe_relative_path(long_rel, scope=scope) is None

    # OSError during Path.resolve must return None without aborting packet assembly.
    normal_file = ws / "docs" / "note.md"
    normal_file.parent.mkdir(parents=True, exist_ok=True)
    normal_file.write_text("ok", encoding="utf-8")

    def _raise_oserror(self: Path, strict: bool = False) -> Path:
        raise OSError("path resolution failed")

    monkeypatch.setattr(Path, "resolve", _raise_oserror)
    assert _safe_relative_path(str(normal_file), scope=scope) is None

    # Assembling a packet with an overlong workspace attachment path succeeds with storage_path=None.
    monkeypatch.undo()
    att = SimpleNamespace(
        attachment_id="att_long_path",
        filename="file.txt",
        storage_path=str(deep_abs),
        content_type="text/plain",
        kind="attachment",
    )
    pkt = assemble_worker_handoff_packet(
        root_task_id="root_long_path",
        parent_task_id="root_long_path",
        instructions="Handle attachment",
        subtask_attachments=(att,),
        workspace_scope=scope,
    )
    assert len(pkt.artifact_handles) == 1
    assert pkt.artifact_handles[0].artifact_id == "att_long_path"
    assert pkt.artifact_handles[0].storage_path is None


def test_decode_task_request_envelope_refuses_packet_parent_task_id_mismatch() -> None:
    """decode_task_request_envelope rejects packets whose parent_task_id disagrees with wire parent_task_id."""

    mismatch_frame = deepcopy(mc_fixtures.example_frame("task.request", "delegation"))
    mismatch_work = mismatch_frame["body"]["work"]
    mismatch_pkt = WorkerHandoffPacketV1(
        root_task_id=mismatch_work["root_task_id"],
        parent_task_id="wrong_parent_id_99",
        domain_profile="coding",
        contract_summary="Bad parent lineage",
    )
    mismatch_frame["body"]["worker_handoff_packet"] = encode_worker_handoff_packet(mismatch_pkt)
    verified_mismatch = mc_fixtures.verify(mc_fixtures.resign(mismatch_frame), mismatch_frame)
    with pytest.raises(TaskRequestBindingError, match="parent_task_id"):
        decode_task_request_envelope(verified_mismatch, receiver_agent_id="worker_1")



