"""Who an agent's change is for, from verified identity only (custom_agents.change_writers)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from ua_kernel.identity_defaults import ISSUER_GATEWAY
from custom_agents import access_runtime
from custom_agents.change_writers import agent_change_writer, verified_work
from storage.change_ledger import ChangeWriter, ChangeWriterKind


def _agent(context: Any, *, checks: bool = True) -> SimpleNamespace:
    agent = SimpleNamespace(_request_conflict_checks=checks)
    agent.context = context
    return agent


@pytest.fixture(autouse=True)
def _verified(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(access_runtime, "verified_task_context", lambda agent: agent.context)


def test_a_context_the_gateway_signed_for_a_person_is_their_request() -> None:
    context = SimpleNamespace(
        issuer=ISSUER_GATEWAY,
        issuer_roles=(ISSUER_GATEWAY,),
        schedule_id=None,
        person_id="alice",
        context_id="ctx_1",
    )

    work = verified_work(_agent(context))

    assert (work.person_id, work.work_id, work.request_id) == ("alice", "ctx_1", "ctx_1")
    assert agent_change_writer(_agent(context, checks=False)) == ChangeWriter(
        ChangeWriterKind.REQUEST, request_id="ctx_1", person_id="alice", checked=False
    )


def test_a_scheduler_signed_context_is_scheduled_work_and_no_context_is_system_upkeep() -> None:
    scheduled = SimpleNamespace(
        issuer="scheduler",
        issuer_roles=("scheduler",),
        schedule_id="sched_1",
        person_id="alice",
        context_id="ctx_run",
    )

    assert agent_change_writer(_agent(scheduled)) == ChangeWriter(
        ChangeWriterKind.SCHEDULED, request_id="ctx_run", person_id="alice"
    )
    assert agent_change_writer(_agent(None)) == ChangeWriter(ChangeWriterKind.SYSTEM)
    # A gateway context with no person is work for nobody, never a request,
    # while keeping its verified context_id for shared-work claim isolation (C01, C18).
    unowned = SimpleNamespace(
        issuer=ISSUER_GATEWAY,
        issuer_roles=(ISSUER_GATEWAY,),
        schedule_id=None,
        person_id="",
        context_id="ctx_2",
    )
    assert agent_change_writer(_agent(unowned)) == ChangeWriter(
        ChangeWriterKind.SYSTEM, coordination_request_id="ctx_2"
    )


def test_no_context_system_agent_derives_coordination_identity_from_active_task_root() -> None:
    from custom_agents.change_writers import coordination_identity
    from custom_tools.runtime_context import task_work

    root_info = SimpleNamespace(protocol1_root_task_id=None, task=SimpleNamespace(parent_task_id=None))
    child_info = SimpleNamespace(protocol1_root_task_id="task_sys_root_1", task=SimpleNamespace(parent_task_id="task_sys_root_1"))
    task_mgr = SimpleNamespace(
        get_task_info=lambda tid: {"task_sys_root_1": root_info, "task_sys_child_1": child_info}.get(tid)
    )
    agent = _agent(None)
    agent.task_manager = task_mgr

    assert coordination_identity(None, "task_sys_root_1") == "task_sys_root_1"
    with task_work("task_sys_child_1"):
        work = verified_work(agent)
        writer = agent_change_writer(agent)
    assert work.person_id == ""
    assert work.request_id == ""
    assert work.coordination_id == "task_sys_root_1"
    assert writer == ChangeWriter(ChangeWriterKind.SYSTEM, coordination_request_id="task_sys_root_1")
    assert writer.effective_coordination_id == "task_sys_root_1"


def test_c24_worker_held_grandchild_never_substitutes_missing_parent_for_root() -> None:
    """C24: A worker process holds a grandchild whose parent is absent locally; never return the parent id."""

    from custom_agents.change_writers import resolve_coordination_root_task_id
    from custom_tools.runtime_context import task_work

    # 1. Without protocol1_root_task_id, signed token bound_to.id supplies the true root.
    bound = SimpleNamespace(id="task_true_root_1", request_id="req_true_1")
    grandchild_with_token = SimpleNamespace(
        protocol1_root_task_id=None,
        task=SimpleNamespace(task_id="task_grandchild_1", parent_task_id="task_missing_parent_1"),
        meta=SimpleNamespace(gateway_context=SimpleNamespace(task_context=SimpleNamespace(bound_to=bound))),
    )
    local_only_mgr = SimpleNamespace(
        get_task_info=lambda tid: {"task_grandchild_1": grandchild_with_token}.get(tid)
    )
    agent = _agent(None)
    agent.task_manager = local_only_mgr
    with task_work("task_grandchild_1"):
        assert resolve_coordination_root_task_id(agent) == "task_true_root_1"

    # 2. Without protocol1_root_task_id or signed token, runtime_operations_coordinator.resolve_root_task_id wins.
    grandchild_plain = SimpleNamespace(
        protocol1_root_task_id=None,
        task=SimpleNamespace(task_id="task_grandchild_2", parent_task_id="task_missing_parent_2"),
        meta=None,
    )
    mgr_with_resolver = SimpleNamespace(get_task_info=lambda tid: {"task_grandchild_2": grandchild_plain}.get(tid), runtime_operations_coordinator=SimpleNamespace(resolve_root_task_id=lambda tid: "task_true_root_2" if tid == "task_grandchild_2" else None))
    agent2 = _agent(None)
    agent2.task_manager = mgr_with_resolver
    with task_work("task_grandchild_2"):
        assert resolve_coordination_root_task_id(agent2) == "task_true_root_2"

    # 3. Without any root metadata or resolver (C26), returns the active task id directly.
    mgr_no_resolver = SimpleNamespace(
        get_task_info=lambda tid: {"task_grandchild_2": grandchild_plain}.get(tid)
    )
    agent3 = _agent(None)
    agent3.task_manager = mgr_no_resolver
    with task_work("task_grandchild_2"):
        resolved = resolve_coordination_root_task_id(agent3)
    assert resolved == "task_grandchild_2"
    assert resolved != "task_missing_parent_2"
