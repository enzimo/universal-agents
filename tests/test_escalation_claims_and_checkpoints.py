"""Regression tests for synthetic manager_escalation claims, async task_info lookup, and checkpoint blob owners."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

import pytest

from custom_agents.agent_runtime_state import AgentProtocol1Collaborators
from custom_agents.delegated_work_runtime import send_rejection_claim, send_task_claim
from custom_agents.pending_report_runtime import (
    _blob_owner_for_task,
    run_holder_cutoff_pass,
)
from custom_agents.runtime_state_store import RuntimeStateStore
from custom_agents.task_operation_runtime import TaskOperationRuntime
from custom_agents.work_ledger import WorkLedger
from custom_messages.contracts.access_v2 import ScheduleRunIdentityV1
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    ManagerEscalationContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ProgressState, RequesterType
from custom_messages.wire.authority_bindings import AuthorityTokenRecord
from custom_transport.protocol1.blobs import BlobOwner
from storage.work_ledger_sql import WorkLedgerChanges, WorkLedgerTaskUpsert


def _escalation_meta(worker_id: str = "worker_1", source_task_id: str = "task_sched_occ_1") -> MessageMeta:
    return MessageMeta(
        from_agent_name=worker_id,
        requester_type=RequesterType.AGENT_REQUESTER,
        is_response_requested=True,
        manager_escalation=ManagerEscalationContext(
            escalation_id="task_esc_1",
            escalation_type="manager_review",
            source_task_id=source_task_id,
            source_agent_id=worker_id,
            source_agent_name=worker_id,
            source_named_agent_type="KnowledgeCuratorAgent",
            original_requester="worker_schedule",
            reply_question_id="task_esc_1",
            reply_worker_agent_id=worker_id,
            reply_worker_task_id=source_task_id,
        ),
    )


@pytest.mark.asyncio
async def test_send_task_claim_and_rejection_claim_skip_manager_escalation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Synthetic lead turns from task.question/task.report have no task.request custody row and must never emit task.claimed."""

    send_outbound = AsyncMock()
    monkeypatch.setattr("custom_agents.protocol1_work.send_agent_outbound", send_outbound)

    ops = TaskOperationRuntime()
    agent = SimpleNamespace(
        id="lead_1",
        name="Lead",
        team_id="team_ua",
        named_agent_type="TeamArchitect",
        logger=SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        task_manager=SimpleNamespace(
            operations_runtime=ops,
            get_task_info=lambda _tid: None,
        ),
    )
    header = MessageHeader(
        from_agent_id="worker_1",
        to_routing_path="lead_1",
        response_routing_key="worker_1",
        agent_signature="",
    )
    meta = _escalation_meta()
    task = Task(
        task_id="task_esc_1",
        parent_task_id="task_sched_occ_1",
        task_type=MessageMetaType.REQUEST,
        problem_statement="Escalation",
    )

    sent = await send_task_claim(
        agent,
        task_id=task.task_id,
        parent_task_id=task.parent_task_id,
        header=header,
        meta=meta,
        required=True,
    )
    assert sent is False

    await send_rejection_claim(
        agent,
        task=task,
        header=header,
        meta=meta,
        routing_key="worker_1",
    )
    send_outbound.assert_not_awaited()


class _FakeBlobStore:
    def __init__(self) -> None:
        self.owners: list[BlobOwner] = []

    async def put(
        self,
        data: bytes,
        *,
        media_type: str = "application/octet-stream",
        owner: BlobOwner,
        name: Optional[str] = None,
    ) -> dict[str, Any]:
        self.owners.append(owner)
        return {"sha256": "a" * 43, "size": len(data), "media_type": media_type, "name": name or "ckpt.json"}


class _OwningLoopTaskManager:
    """TaskManager stub whose get_task_info enforces TaskOperationRuntime owning-loop semantics."""

    def __init__(self, infos: dict[str, Any]) -> None:
        self.operations_runtime = TaskOperationRuntime()
        self._infos = infos

    def get_task_info(self, task_id: str) -> Any:
        if not self.operations_runtime.inside_operation():
            return self.operations_runtime.run_sync(self.get_task_info, task_id)
        return self._infos.get(task_id)


def _sample_authority_token(person_ref: str, root_task_id: str) -> AuthorityTokenRecord:
    return AuthorityTokenRecord.model_validate(
        {
            "token_id": "0194f000-0000-7000-8000-000000000001",
            "person": person_ref,
            "bound_to": {"type": "root_task", "id": root_task_id, "request_id": f"req_{root_task_id}"},
            "issued_at": "2026-12-16T00:00:00.000Z",
            "expires_at": "2026-12-16T01:00:00.000Z",
            "issuer": {
                "installation": "inst_1",
                "runtime": "gateway",
                "membership_epoch": 1,
                "key_id": "gateway.key1",
            },
            "audience": {"installation": "inst_1", "team": "team_ua"},
            "algorithm": "ed25519",
            "signature": "A" * 86,
        }
    )


@pytest.mark.asyncio
async def test_run_holder_cutoff_pass_awaits_task_info_skips_escalation_and_uses_opaque_person_ref(
    tmp_path: Path,
) -> None:
    """run_holder_cutoff_pass must:
    1. Fetch task_info via operations_runtime.run on the owning event loop (never raising/swallowing).
    2. Skip synthetic manager_escalation turns so they never emit task.progress.
    3. Use the verified opaque Protocol 1 person_ref (not canonical person_id) for UA1_BLOBS checkpoint uploads.
    """

    now = datetime(2026, 12, 16, 4, 30, 0, tzinfo=timezone.utc)
    repo = RuntimeStateStore(db_path=str(tmp_path / "ledger.db"))
    ledger = WorkLedger(repository=repo, team_id="team_ua", owner_agent_id="lead_1")
    ledger.apply_changes(
        WorkLedgerChanges(
            task_upserts=(
                WorkLedgerTaskUpsert(
                    task_id="task_esc_1",
                    root_task_id="task_sched_occ_1",
                    parent_task_id="task_sched_occ_1",
                    requester_target="agent",
                    requester_id="worker_1",
                    person_ref=None,
                    state="open",
                    now=now - timedelta(minutes=10),
                ),
                WorkLedgerTaskUpsert(
                    task_id="task_real_1",
                    root_task_id="task_real_1",
                    requester_target="edge",
                    requester_id="gateway",
                    # WorkLedgerTaskRow.person_ref intentionally stores canonical owner_person_id (C15).
                    person_ref="Alexei",
                    state="open",
                    now=now - timedelta(minutes=10),
                ),
            ),
        )
    )

    real_token = _sample_authority_token("pr_opaque_alexei_123", "task_real_1")
    infos = {
        "task_esc_1": SimpleNamespace(
            task=Task(
                task_id="task_esc_1",
                parent_task_id="task_sched_occ_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Escalation",
            ),
            meta=_escalation_meta(),
            state=ProgressState.IN_PROGRESS,
            awaiting_custody=False,
            custody_token=0,
        ),
        "task_real_1": SimpleNamespace(
            task=Task(
                task_id="task_real_1",
                task_type=MessageMetaType.REQUEST,
                problem_statement="Real user request",
            ),
            meta=MessageMeta(
                gateway_context=GatewayContext(
                    canonical_user_id="Alexei",
                    delivery_ref="dr_1",
                    task_context=real_token,
                )
            ),
            state=ProgressState.IN_PROGRESS,
            awaiting_custody=False,
            custody_token=1,
        ),
    }

    tm = _OwningLoopTaskManager(infos)
    # Bind the owning event loop (the exact condition that broke synchronous get_task_info).
    tm.operations_runtime.loop = asyncio.get_running_loop()

    blobs = _FakeBlobStore()
    sent_progress: list[dict[str, Any]] = []

    async def _send_task_progress(**kwargs: Any) -> None:
        sent_progress.append(kwargs)

    agent = SimpleNamespace(
        id="lead_1",
        team_id="team_ua",
        task_manager=tm,
        _work_ledger=ledger,
        protocol1=AgentProtocol1Collaborators(work_bridge=SimpleNamespace(
            _blob_store=blobs,
            send_task_progress=_send_task_progress,
        )),
        checkpoint_interval_seconds=60,
    )

    result = await run_holder_cutoff_pass(agent, now=now)
    assert result["checkpoints_emitted"] == 1
    assert [call["task_id"] for call in sent_progress] == ["task_real_1"]
    assert len(blobs.owners) == 1
    assert blobs.owners[0] == BlobOwner(request_id="task_real_1", person_ref="pr_opaque_alexei_123")


@pytest.mark.asyncio
async def test_blob_owner_resolves_opaque_person_ref_from_schedule_permit_and_directory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_blob_owner_for_task resolves opaque person_ref from schedule_run.permit or PeopleDirectory."""

    task = SimpleNamespace(
        task_id="task_1",
        root_task_id="task_1",
        person_ref="Alexei",
        owner_agent_id="worker_1",
    )
    permit = _sample_authority_token("pr_from_permit_999", "schedule_permit:sched_1")
    schedule_run = ScheduleRunIdentityV1(
        permit=permit,
        context_id="schedule_run_abc",
        started_at_utc=datetime(2026, 12, 16, 4, 0, 0, tzinfo=timezone.utc),
    )
    owner_from_permit = await _blob_owner_for_task(
        SimpleNamespace(id="worker_1"),
        task,
        authority=None,
        schedule_run=schedule_run,
    )
    assert owner_from_permit == BlobOwner(request_id="task_1", person_ref="pr_from_permit_999")

    # Without token or permit, map canonical person_id via AccessService.store.team_person().
    fake_store = SimpleNamespace(
        team_person=lambda tid, pid: (
            SimpleNamespace(person_ref="pr_from_dir_777") if (tid == "team_ua" and pid == "Alexei") else None
        ),
        team_person_by_ref=lambda _tid, _ref: None,
    )
    monkeypatch.setattr(
        "custom_agents.access_runtime.runtime_access",
        lambda _agent: SimpleNamespace(team_id="team_ua", service=SimpleNamespace(store=fake_store)),
    )
    owner_from_dir = await _blob_owner_for_task(
        SimpleNamespace(id="worker_1"),
        task,
        authority=None,
        schedule_run=None,
    )
    assert owner_from_dir == BlobOwner(request_id="task_1", person_ref="pr_from_dir_777")

    # Unknown person_id when PeopleDirectory is active falls back safely to agent_id owner.
    unknown_task = SimpleNamespace(
        task_id="task_2",
        root_task_id="task_2",
        person_ref="GhostPerson",
        owner_agent_id="worker_1",
    )
    owner_fallback = await _blob_owner_for_task(
        SimpleNamespace(id="worker_1"),
        unknown_task,
        authority=None,
        schedule_run=None,
    )
    assert owner_fallback == BlobOwner(agent_id="worker_1")
