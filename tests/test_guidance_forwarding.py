"""Phase 4 Step 5 (A6) non-forwarding contract and delegated-subtask holder resolution.

Replaces the obsolete 0.9.5 blind auto-forwarding bypass tests (``_forward_proactive_guidance_to_pending_subtasks``
was deleted in Phase 4 Step 5):

- ``apply_person_task_steer`` records the person's guidance and files on the lead's root task
  and sends ZERO direct ``task.steer`` copies to delegated subtasks (``team_services`` holds
  active workers and only delivers per-subtask actions from the lead's ``decide_steering``).
- ``delegated_work_runtime.current_holders`` still resolves subtask holders accurately across
  lead restarts, pre-claim admissions, and worker takeovers (SQLite, and PostgreSQL when
  ``LIVE_TEST_POSTGRES_DSN`` is set).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import pytest

import custom_agents.task_steering_runtime as task_steering_runtime
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
)
from custom_agents.delegated_work_runtime import (
    current_holders,
    delegated_tasks,
    record_publication,
)
from custom_agents.task_manager import TaskManager
from custom_agents.task_steering_runtime import apply_person_task_steer
from custom_messages.contracts.attachments_v1 import UserTaskAttachment
from custom_messages.contracts.replied_message_v1 import RepliedMessage
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.team_custody_repository import NewTaskCustodyRequest, TeamCustodyRepository
from tests.knowledge_support import BACKENDS, knowledge_storage

TEAM = "team_guidance"
GATEWAY = "team_guidance_gateway_response"
LEAD = "lead_now"
PARENT, CHILD = "task_parent", "task_child"
WORKER_TYPE = "WebResearchAgent"


class RecordingComms:
    def __init__(self) -> None:
        self.steers: list[dict[str, Any]] = []

    async def send_task_steer(self, **kwargs: Any) -> None:
        self.steers.append(dict(kwargs))


@pytest.fixture(params=BACKENDS)
def storage(request, tmp_path: Path):
    with knowledge_storage(request.param, tmp_path) as settings:
        yield settings


def _lead(storage, *, directory: Optional[dict[str, str]] = None, asked_by_name: Optional[str] = None) -> Any:
    manager = TaskManager(storage_settings=storage)
    manager.set_owner_identity(LEAD, "Lead", TEAM, "TeamArchitect")
    manager.add_task(
        Task(task_id=PARENT, task_type=MessageMetaType.REQUEST, problem_statement="Find soup recipes."),
        MessageHeader(from_agent_id=GATEWAY),
        MessageMeta(msg_correlation_id="corr_parent"),
        owner_person_id=None,
    )
    manager.add_subtask(
        PARENT,
        Task(task_id=CHILD, parent_task_id=PARENT, task_type=MessageMetaType.REQUEST, problem_statement="Research."),
        MessageHeader(from_agent_id=LEAD, to_routing_path=f"{TEAM}_{WORKER_TYPE}"),
        MessageMeta(msg_correlation_id="corr_parent", to_named_agent_type=WORKER_TYPE, to_agent_name=asked_by_name),
    )
    comms = RecordingComms()
    return SimpleNamespace(
        id=LEAD,
        name="Lead",
        named_agent_type="TeamArchitect",
        team_id=TEAM,
        is_team_lead=True,
        paused=True,
        mid_turn_steering={"enabled": True},
        task_manager=manager,
        turn_execution=AgentTurnExecutionState(
            pending_proactive_task_steering={},
            processed_task_steering_ids=set(),
        ),
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name=dict(directory or {})),
        named_agent_type_queue_map={WORKER_TYPE: f"{TEAM}_{WORKER_TYPE}"},
        team_comms=comms,
        protocol1=AgentProtocol1Collaborators(work_bridge=comms),
        stores=AgentStoreRegistry(),
        logger=logging.getLogger("test.guidance.lead"),
    )


def _published_by(
    lead: Any,
    requester_id: str,
    *,
    asked_by_name: Optional[str] = None,
    subtask_id: str = CHILD,
) -> Any:
    publisher = SimpleNamespace(id=requester_id, team_id=TEAM, task_manager=lead.task_manager)
    record_publication(
        publisher,
        subtask_id=subtask_id,
        parent_task_id=PARENT,
        named_agent_type=WORKER_TYPE,
        target_agent_name=asked_by_name,
        publish_sequence=7,
    )
    return publisher


def _claim_recorded(publisher: Any, worker_id: str) -> None:
    delegated_tasks(publisher).record_claim(
        team_id=TEAM,
        task_id=CHILD,
        worker_agent_id=worker_id,
        worker_agent_name=worker_id,
        claimed_at=datetime.now(timezone.utc),
    )


def _admitted_by(storage, worker_id: str, subtask_id: str = CHILD) -> None:
    worker = TaskManager(storage_settings=storage)
    worker.set_owner_identity(worker_id, worker_id, TEAM, WORKER_TYPE)
    assert worker.add_task(
        Task(task_id=subtask_id, parent_task_id=PARENT, task_type=MessageMetaType.REQUEST),
        MessageHeader(from_agent_id=LEAD),
        MessageMeta(),
        owner_person_id=None,
    )
    now = datetime.now(timezone.utc)
    repo = TeamCustodyRepository(storage)
    if repo.get(TEAM, subtask_id) is None:
        repo.record_task_request_copy(
            NewTaskCustodyRequest(
                team_id=TEAM,
                task_id=subtask_id,
                root_task_id=PARENT,
                parent_task_id=PARENT,
                request_id=f"req_{subtask_id}",
                task_number=1,
                origin="delegation",
                requester_id=LEAD,
                requester_target="agent",
                target_kind="pool",
                target_id=WORKER_TYPE,
                dispatch_message_id=f"msg_{subtask_id}",
                authority_token=None,
                person_ref=None,
                schedule_id=None,
                objective_id=None,
                copy_expires_at=now + timedelta(hours=1),
                now=now,
                sender_roles=frozenset({"lead_host"}),
                sender_agent_id=LEAD,
                sender_session_role="lead",
            )
        )
    repo.process_claim(
        team_id=TEAM,
        task_id=subtask_id,
        claimant_agent_id=worker_id,
        claimant_runtime_id=f"rt_{worker_id}",
        claimant_agent_type=WORKER_TYPE,
        claimant_roles=frozenset({"worker_host"}),
        claimant_agent_types=frozenset({WORKER_TYPE}),
        claimant_session_role="worker",
        claimant_session_id=f"sess_{worker_id}",
        custody_window={"renewed_by": "host_record", "seconds": 300},
        now=now,
    )


@pytest.mark.asyncio
async def test_person_guidance_never_blindly_forwards_to_delegated_subtasks(storage) -> None:
    """A6: apply_person_task_steer saves guidance + files on the root and sends zero worker steers."""

    assert not hasattr(task_steering_runtime, "_forward_proactive_guidance_to_pending_subtasks")
    assert not hasattr(task_steering_runtime, "_pass_on_person_guidance")

    lead = _lead(storage)
    _published_by(lead, LEAD)
    _admitted_by(storage, "worker_1")
    kept_att = UserTaskAttachment(
        attachment_id="att_person_1",
        filename="menu.pdf",
        content_type="application/pdf",
        kind="document",
        size_bytes=512,
        sha256="b" * 64,
    )

    async def _keep_one(*_args: Any, **_kwargs: Any) -> list[UserTaskAttachment]:
        return [kept_att]

    decoded = SimpleNamespace(
        steer_id="corr_guidance_no_bypass",
        guidance_text="Only vegetarian soups.",
        attachments=({"attachment_id": "att_person_1"},),
        replied_message=RepliedMessage(author="assistant", text="Soup recipes found: 3."),
    )
    first = await apply_person_task_steer(
        lead,
        task_info=lead.task_manager.get_task_info(PARENT),
        decoded=decoded,
        keep_files=_keep_one,
    )
    assert first == "guidance_applied"
    assert lead.team_comms.steers == []
    assert [item.guidance_text for item in lead.turn_execution.pending_proactive_task_steering[PARENT]] == [
        "Only vegetarian soups."
    ]

    # Duplicate delivery (including after in-memory seen cleared as on restart) stays idempotent.
    lead.turn_execution.processed_task_steering_ids.clear()
    second = await apply_person_task_steer(
        lead,
        task_info=lead.task_manager.get_task_info(PARENT),
        decoded=decoded,
        keep_files=_keep_one,
    )
    assert second == "duplicate_guidance"
    assert lead.team_comms.steers == []


def test_current_holders_resolves_across_restart_pre_claim_and_takeover(storage) -> None:
    """delegated_work_runtime.current_holders resolves holders from custody & delegated-task records."""

    lead = _lead(storage)
    _claim_recorded(_published_by(lead, "lead_before_restart"), "worker_old")
    assert current_holders(lead, PARENT, [CHILD]) == {CHILD: "worker_old"}

    # Custody takeover supersedes stale delegated-task claim records.
    _admitted_by(storage, "worker_took_over")
    assert current_holders(lead, PARENT, [CHILD]) == {CHILD: "worker_took_over"}
