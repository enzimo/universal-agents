"""Shared agent and team-custody seeding helpers for custody + access cleanup tests."""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence
from uuid import uuid4

from ua_kernel.agent_constants import AGENT_ROLE_TEAM_LEAD, AGENT_ROLE_WORKER
from custom_agents import access_runtime
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentStrandsRuntimeState,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType
from storage.config import resolve_storage_settings
from storage.team_custody_fsm import STATE_QUEUED
from storage.team_custody_repository import TeamCustodyRepository
from tests.broker_access_support import signed_task_token
from tests.protocol1_custody_support import claim_custody_record, make_new_custody_request


def make_custody_agent(
    db_path: Path,
    *,
    agent_id: str,
    team_id: str,
    person_id: str,
    roles: Sequence[str],
    cedar_binary: Path,
    agent_type: str = "WebResearchAgent",
    lead: bool = False,
    task_id: str | None = None,
    awaiting_custody: bool = False,
    problem_statement: str = "test",
    logger_name: str = "test.custody_access",
) -> tuple[Any, TaskManager, Any]:
    """Create a minimal agent + real ``TaskManager`` with Protocol-1 custody and access cleanup hooks."""

    tm = TaskManager(db_path=str(db_path))
    tm.set_owner_identity(agent_id, agent_type, team_id, agent_type)
    token = signed_task_token(
        person_id,
        team_id=team_id,
        roles=tuple(roles),
        root_task_id=task_id or "task-default",
    )
    if task_id is not None:
        tm.add_task(
            Task(task_id=task_id, task_type=MessageMetaType.REQUEST, problem_statement=problem_statement),
            MessageHeader(from_agent_id="lead-1", to_routing_path=agent_id, agent_signature=""),
            MessageMeta(
                from_agent_name="lead-1",
                to_named_agent_type=agent_type,
                gateway_context=GatewayContext(
                    task_context=token,
                    delivery_ref="dr_" + "A" * 43,
                    canonical_user_id=person_id,
                ),
            ),
            owner_person_id=person_id,
            protocol1_custody=True,
            protocol1_root_task_id=task_id,
            protocol1_origin="delegation",
            awaiting_custody=awaiting_custody,
            custody_token=1,
            custody_sequence=1,
        )
    agent = SimpleNamespace(
        id=agent_id,
        name=agent_type,
        named_agent_type=agent_type,
        team_id=team_id,
        is_team_lead=lead,
        access_role=AGENT_ROLE_TEAM_LEAD if lead else AGENT_ROLE_WORKER,
        authorization_config={"enabled": True, "cedar_binary_path": str(cedar_binary)},
        task_manager=tm,
        instance_root=None,
        turn_execution=AgentTurnExecutionState(interrupted_turn_sessions={}),
        stores=AgentStoreRegistry(),
        pending_work=AgentPendingWorkState(),
        strands_runtime=AgentStrandsRuntimeState(),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        logger=logging.getLogger(logger_name),
        paused=True,
        should_exit=SimpleNamespace(is_set=lambda: False),
    )
    access_runtime.register_task_access_cleanup(agent)
    return agent, tm, token


def seed_custody_row(
    target: Path | TeamCustodyRepository,
    *,
    team_id: str,
    person_id: str,
    now: datetime,
    task_id: str,
    holder_agent_id: str | None = None,
    agent_type: str = "WebResearchAgent",
    stop_requested: bool = False,
    state: str | None = None,
) -> TeamCustodyRepository:
    """Seed one ``team_services_task_custody`` row, optionally claiming, overriding state, or marking stop_requested."""

    if isinstance(target, TeamCustodyRepository):
        custody_repo = target
        db_path: Path | None = None
    else:
        db_path = target
        storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(db_path)}})
        custody_repo = TeamCustodyRepository(storage)
    custody_repo.record_task_request_copy(
        make_new_custody_request(
            task_id,
            team_id=team_id,
            root_task_id=task_id,
            parent_task_id=None,
            request_id=f"req_{task_id}",
            requester_id="lead-1",
            target_id=agent_type,
            dispatch_message_id=str(uuid4()),
            person_ref=person_id,
            copy_expires_at=now + timedelta(days=7),
            now=now,
        )
    )
    if holder_agent_id is not None:
        claim = claim_custody_record(
            custody_repo,
            task_id,
            holder_agent_id,
            team_id=team_id,
            claimant_agent_type=agent_type,
            now=now,
            claimant_session_id="s-worker-1",
        )
        assert claim.decision == "confirmed"
    if state is not None and state != STATE_QUEUED:
        assert db_path is not None, "state override requires sqlite db_path"
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                "UPDATE team_services_task_custody SET state=? WHERE team_id=? AND task_id=?",
                (state, team_id, task_id),
            )
            conn.commit()
    if stop_requested:
        custody_repo.record_service_task_stop(team_id=team_id, task_id=task_id, stop_id=f"stop_{task_id}", now=now)
    return custody_repo


__all__ = ["make_custody_agent", "seed_custody_row"]
