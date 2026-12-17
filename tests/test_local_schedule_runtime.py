"""Local catalog defaults, explicit upgrade and worker selection using real stores."""
# ruff: noqa: F811 -- imported pytest fixture is injected by name

from types import SimpleNamespace

import pytest

from config_loader import get_config
from custom_agents.local_schedule_policy import install_schedule_default
from custom_agents.local_schedule_upgrade import (
    apply_local_schedule_upgrade,
)
from custom_agents.schedule_worker_controller import ScheduleWorkerController
from custom_messages.enums import ScheduleManagementClass, SystemScheduleKind
from tests.system_schedule_kind_support import (
    CURATOR_AGENT_TYPE,
    PERSON_KIND,
    STAND_IN_KIND,
    use_kind,
)
from tests.test_schedule_worker_service import (  # noqa: F401
    configure,
    lead,
    worker_definition,
)
from tests.tool_result_support import tool_json


def ship(lead, name: str = "Worker") -> None:
    """Make an agent type one that ships with the code."""
    lead.definitions[name] = worker_definition(name, source="release")


def memory_timer(lead):
    ship(lead, "MemReviewAgent")
    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    schedule.enabled = True
    schedule.management_class = ScheduleManagementClass.SYSTEM
    schedule.system_schedule_kind = SystemScheduleKind.MEMORY_REVIEW_COREMEM
    schedule.schedule_name = "memory_review:coremem:instance"
    schedule.claim_named_agent_type = "TeamArchitect"
    lead.stores.schedule_store.add(schedule)
    return schedule


def curator_timer(lead, *, claim: str = CURATOR_AGENT_TYPE):
    """The owner's timer of a new per-person kind (tests/system_schedule_kind_support.py)."""
    ship(lead, CURATOR_AGENT_TYPE)
    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    schedule.enabled = True
    schedule.management_class = ScheduleManagementClass.SYSTEM
    schedule.system_schedule_kind = STAND_IN_KIND
    schedule.schedule_name = "knowledge_review:person:instance:owner"
    schedule.claim_named_agent_type = claim
    lead.stores.schedule_store.add(schedule)
    return schedule


def test_a_new_per_person_kind_runs_on_its_own_on_demand_worker(lead, tmp_path, monkeypatch):
    """A new row in the system schedule table gets the default startup policy
    for its own agent type and accepts only that type as its worker, as memory
    review does, with no code change."""


    from custom_agents.person_schedule_controls import (
        schedule_worker_assignment as _schedule_worker_assignment,
    )
    from custom_agents.system_schedule_changes import SystemScheduleChangeService
    from custom_tools.providers.schedule_workers import configure_scheduled_worker
    from tests.change_approval_support import agreement
    from tests.task_work_support import set_agent_ref

    use_kind(monkeypatch, PERSON_KIND)
    lead.instance_root = str(tmp_path)
    schedule = curator_timer(lead)

    assert install_schedule_default(lead, schedule)
    binding = lead.stores.schedule_store.worker_records.get_binding("job", team_id="team")
    assert (binding.target_agent_type, binding.authority_mode) == (CURATOR_AGENT_TYPE, "runtime_default")
    assignment = _schedule_worker_assignment(lead.stores.schedule_store, schedule, "owner")
    assert (assignment.review_agent_type, assignment.upgrade_required) == (CURATOR_AGENT_TYPE, False)

    set_agent_ref(lead)
    refused = configure_scheduled_worker("job", "Worker", binding.revision, worker_policy_json='{"enabled": true}')
    assert refused["status"] == "error"
    assert "knowledge_review_requires_KnowledgeCuratorAgent" in tool_json(refused)["error"]
    staged = tool_json(
        configure_scheduled_worker(
            "job",
            CURATOR_AGENT_TYPE,
            binding.revision,
            worker_policy_json='{"enabled": true, "rules": {"claim_wait_seconds": 5}}',
        )
    )
    assert staged["status"] == "approval_required"
    applied = SystemScheduleChangeService(lead).apply(staged["change_id"], agreement())
    assert applied["configured"] is True
    saved = lead.stores.schedule_store.worker_records.get_binding("job", team_id="team")
    assert (saved.target_agent_type, saved.policy.rules) == (CURATOR_AGENT_TYPE, {"claim_wait_seconds": 5})


@pytest.mark.asyncio
async def test_current_deny_stops_default_start(lead):
    ship(lead)
    lead.stores.schedule_store.set_enabled("job", True)
    install_schedule_default(lead, lead.stores.schedule_store.get_scheduled_message("job"))
    get_config().get("agent.schedule_workers")["denied_agent_types"] = ["Worker"]
    await ScheduleWorkerController(lead).reconcile()
    assert not lead.starts
    assert (
        lead.stores.schedule_store.worker_records.get_binding(
            "job", team_id="team"
        ).blocked_reason
        == "agent_type_disallowed"
    )


@pytest.mark.asyncio
async def test_default_revoked_during_start_cannot_become_ready(lead):
    from custom_agents.agent_instantiation_service import update_runtime_launch
    from custom_messages.contracts.schedule_worker_v1 import AgentLaunchState
    from storage.agent_launch_repository import LaunchConflict

    ship(lead)
    lead.stores.schedule_store.set_enabled("job", True)
    install_schedule_default(lead, lead.stores.schedule_store.get_scheduled_message("job"))
    await ScheduleWorkerController(lead).reconcile()
    launch = lead.starts[0]
    from custom_agents.agent_runtime_state import AgentProtocol1Collaborators

    worker = SimpleNamespace(
        **{
            **vars(lead),
            "id": launch.agent_id,
            "protocol1": AgentProtocol1Collaborators(
                local_team_runtime=lead.protocol1.local_team_runtime,
                worker_launch=launch,
            ),
        }
    )
    get_config().get("agent.schedule_workers")["default_startup_policy_enabled"] = False
    with pytest.raises(LaunchConflict, match="revoked_before_readiness"):
        update_runtime_launch(worker, state=AgentLaunchState.READY)


def test_system_worker_binding_cannot_bypass_exact_schedule_permission(lead):
    from storage.schedule_permits import schedule_control_state_digest
    from storage.schedule_worker_repository import ScheduleWorkerConflict

    memory_timer(lead)
    apply_local_schedule_upgrade(lead)
    binding = lead.stores.schedule_store.worker_records.get_binding("job", team_id="team")
    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    with pytest.raises(
        (PermissionError, ValueError, ScheduleWorkerConflict),
        match="System-managed schedule",
    ):
        lead.stores.schedule_store.worker_records.configure(
            binding.model_copy(update={"revision": 2}),
            schedule,
            expected_revision=1,
            expected_control_digest=schedule_control_state_digest(schedule),
        )
    assert (
        lead.stores.schedule_store.worker_records.get_binding("job", team_id="team").revision
        == 1
    )


def test_upgrade_local_schedules_script_stand_in_plans_and_applies(lead, tmp_path):
    """scripts/upgrade_local_schedules.py builds a valid stand-in for plan + apply_with_backup (F2)."""
    from datetime import datetime, timezone

    from custom_agents.local_schedule_upgrade import plan_local_schedule_upgrade
    from scripts.upgrade_local_schedules import apply_with_backup, build_upgrade_agent, read_upgrade_state

    memory_timer(lead)
    storage = lead.task_manager.storage_settings
    backup, read_only_store = read_upgrade_state(storage, "team")
    agent = build_upgrade_agent(
        team_id="team",
        store=read_only_store,
        schedule_workers=get_config().get("agent.schedule_workers") or {},
        catalog=lead.definitions,
    )
    planned = plan_local_schedule_upgrade(agent)
    assert len(planned) == 1
    assert planned[0]["action"] == "upgrade"
    assert planned[0]["target_agent_type"] == "MemReviewAgent"

    backup_path = tmp_path / "upgrade_backup.json"
    now = datetime.now(timezone.utc)
    applied, _review = apply_with_backup(
        agent,
        storage,
        backup,
        str(backup_path),
        set(),
        cutoff=now,
        now=now,
    )
    assert backup_path.is_file()
    assert len(applied) == 1
    assert applied[0]["action"] == "upgraded"
    assert agent.stores.schedule_store.worker_records.get_binding("job", team_id="team") is not None
