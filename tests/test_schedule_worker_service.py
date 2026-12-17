"""Worker policy and controller behavior with real stores and a fake host adapter.

The lead's task carries a gateway-signed context for the schedule's owner, as
every task a person asks for does; schedule tools act only for that person.
"""

import asyncio
import logging
from datetime import timedelta
from types import SimpleNamespace

import pytest

from config_loader import Config
from custom_agents.agent_instantiation_service import (
    AgentInstantiationService,
)
from custom_agents.agent_runtime_state import (
    AgentPendingWorkState,
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentStoreRegistry,
    AgentTurnExecutionState,
    AgentWorkerPoolState,
)
from custom_agents.schedule_changes import WorkerConfigurationRequestV1
from custom_agents.schedule_store import ScheduleStore
from custom_agents.schedule_worker_controller import ScheduleWorkerController
from custom_agents.schedule_worker_service import ScheduleWorkerService
from custom_agents.system_schedule_changes import configure_worker
from custom_agents.task_manager import TaskManager
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.schedule_worker_v1 import (
    AgentLaunchResultV1,
    ScheduleCapabilityRequirementsV1,
    ScheduleWorkerPolicySpecV1,
    utc_now,
)
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import (
    MessageMetaType,
    ProgressState,
    ScheduleManagementClass,
)
from tests.broker_access_support import signed_task_token
from tests.change_approval_support import CEDAR_BINARY, needs_cedar, use_signed_contexts
from tests.task_work_support import bind_task


def owner_context(person_id: str = "owner", team_id: str = "team") -> GatewayContext:
    """The gateway context of a task the person asked for, signed by the gateway."""

    return GatewayContext(
        canonical_user_id=person_id,
        task_context=signed_task_token(person_id, team_id=team_id, roles=("owner",)),
    )


def worker_definition(
    name: str, *, source: str = "team", prompt: str = "Read report", tools=()
) -> dict:
    """A catalog-shaped runtime definition, as load_agent_type_map returns it."""
    root = "/app/ua_definitions/agent_bundles" if source == "release" else "/data/control/agent_bundles"
    return {
        "named_agent_type": name,
        "role": "worker",
        "goal": prompt,
        "tools": list(tools),
        "agent_definition_source": source,
        "agent_definition_source_path": f"{root}/{name}/agent.yaml",
        "declared_definition": {
            "role": "worker",
            "own_prompt": prompt,
            "include_shared_prompt": False,
            "backstory": "hub_and_spoke",
            "default_tools": ["fn:publishing"],
            "skills_enabled": True,
        },
    }


def edit_declared(lead, name: str, **declared) -> None:
    """Simulate someone editing what a team definition file declares."""
    definition = lead.definitions[name]
    changed = {**definition["declared_definition"], **declared}
    lead.definitions[name] = {
        **definition,
        "goal": changed["own_prompt"],
        "declared_definition": changed,
    }


def change_code_expansion(lead, name: str, *, tools=(), shared_prompt: str = "") -> None:
    """Simulate a release that changes a tool set's members or the shared prompt only."""
    definition = lead.definitions[name]
    lead.definitions[name] = {
        **definition,
        "goal": f"{shared_prompt}\n\n{definition['declared_definition']['own_prompt']}",
        "tools": [*definition["tools"], *tools],
    }


@pytest.fixture
def lead(tmp_path, monkeypatch):
    import custom_tools.registry  # noqa: F401

    use_signed_contexts(monkeypatch)

    config = Config(
        {
            "agent": {
                "schedule_workers": {"eligible_agent_types": ["Worker", "Replacement"]}
            }
        }
    )
    monkeypatch.setattr("config_loader._config", config)
    manager = TaskManager(db_path=str(tmp_path / "runtime.db"))
    manager.set_owner_identity(
        agent_id="lead",
        agent_name="lead",
        team_id="team",
        named_agent_type="TeamArchitect",
    )
    manager.add_task(
        Task(
            task_id="request",
            task_type=MessageMetaType.REQUEST,
            problem_statement="Schedule a report",
        ),
        MessageHeader(),
        MessageMeta(gateway_context=owner_context()),
        owner_person_id="owner",
    )
    manager.update_main_task_state(
        "request", ProgressState.IN_PROGRESS, utc_now().isoformat()
    )
    bind_task("request")  # the lead's direct calls work for this task (tests.task_work_support)
    definitions = {
        name: worker_definition(name) for name in ("Worker", "Replacement")
    }
    starts = []

    def spawn(agent_type, team_id, *, launch, **kwargs):
        starts.append(launch)
        return AgentLaunchResultV1(
            status="starting", agent_id=launch.agent_id, launch_id=launch.launch_id
        )

    agent = SimpleNamespace(
        id="lead",
        name="lead",
        named_agent_type="TeamArchitect",
        team_id="team",
        is_team_lead=True,
        workspace_dir=str(tmp_path),
        team_composition_path=None,
        instance_config_path=None,
        mcp_profiles={},
        authorization_config={"enabled": False},
        task_manager=manager,
        logger=logging.getLogger(__name__),
        started_at=utc_now(),
        should_exit=asyncio.Event(),
        pending_work=AgentPendingWorkState(scheduler_wake=asyncio.Event()),
        turn_execution=AgentTurnExecutionState(),
        worker_pool_state=AgentWorkerPoolState(),
        runtime_housekeeping=AgentRuntimeHousekeepingState(),
        schedule_workers={},
        protocol1=AgentProtocol1Collaborators(local_team_runtime=SimpleNamespace(
            agent_types=lambda: tuple(definitions),
            local_workers=lambda team_id: (),
            resolve_definition=definitions.get,
            spawn_agent=spawn,
            inspect_launch=lambda record: "starting",
            stop_launch=lambda record, *, reason: False,
        )),
        starts=starts,
        definitions=definitions,
        stores=AgentStoreRegistry(schedule_store=ScheduleStore(storage_settings=manager.storage_settings)),
    )
    schedule = ScheduledMessage(
        schedule_id="job",
        management_class=ScheduleManagementClass.USER,
        payload=Task(
            task_type=MessageMetaType.REQUEST, problem_statement="Read report"
        ),
        payload_meta=MessageMeta(
            gateway_context=GatewayContext(canonical_user_id="owner")
        ),
        claim_team_id="team",
        claim_named_agent_type="Worker",
        interval_ms=60_000,
        enabled=False,
        next_fire_at=(utc_now() - timedelta(minutes=2)).isoformat(),
    )
    agent.stores.schedule_store.add(schedule)
    return agent


def configure(lead, **changes):
    fields = dict(
        target_agent_type="Worker",
        expected_revision=0,
        activate_schedule=True,
        policy=ScheduleWorkerPolicySpecV1(),
        capabilities=ScheduleCapabilityRequirementsV1(),
    )
    return configure_worker(
        lead, WorkerConfigurationRequestV1(schedule_id="job", **{**fields, **changes})
    )


def test_unbound_worker_inspection_preserves_owner_isolation(lead):
    from custom_agents.schedule_worker_inspection import inspect_schedule_worker

    schedule = lead.stores.schedule_store.get_scheduled_message("job")
    schedule.payload_meta.gateway_context.canonical_user_id = "different-owner"
    lead.stores.schedule_store.add(schedule)
    with pytest.raises(PermissionError, match="schedule_not_found_in_owner_scope"):
        inspect_schedule_worker(lead, "job")


def _requirements(tool_id: str, operation: str) -> ScheduleCapabilityRequirementsV1:
    return ScheduleCapabilityRequirementsV1.model_validate(
        {"requirements": [{"capability_id": tool_id, "operation": operation}], "runtime_discovery": False}
    )


@pytest.mark.parametrize("change", ["owner", "unsigned", "team", "system", "exact"])
def test_configuration_rejects_wrong_authority_and_unsafe_targets(lead, change):
    # Whether the agent may configure workers at all is decided per call by
    # the access hook (configure_scheduled_worker, fn:schedules full); here
    # only the owner check and the schedule's own limits apply.
    context = lead.task_manager.get_task_info("request").meta.gateway_context
    if change == "owner":
        context.task_context = owner_context("other").task_context
    elif change == "unsigned":
        context.task_context = None
    elif change == "team":
        lead.team_id = "other_team"
    else:
        schedule = lead.stores.schedule_store.get_scheduled_message("job")
        schedule.management_class = (
            ScheduleManagementClass.SYSTEM
            if change == "system"
            else ScheduleManagementClass.USER
        )
        schedule.claim_agent_id = "exact-worker" if change == "exact" else None
        lead.stores.schedule_store.add(schedule)
    with pytest.raises((PermissionError, ValueError)):
        configure(lead)


@pytest.mark.asyncio
async def test_controller_starts_once_and_rechecks_later_revocation(lead, monkeypatch):
    configure(lead)
    controller = ScheduleWorkerController(lead)
    await controller.reconcile()
    await controller.reconcile()
    assert len(lead.starts) == 1
    monkeypatch.setattr(
        "config_loader._config",
        Config(
            {
                "agent": {
                    "schedule_workers": {
                        "eligible_agent_types": ["Worker"],
                        "denied_agent_types": ["Worker"],
                    }
                }
            }
        ),
    )
    await controller.reconcile()
    assert len(lead.starts) == 1
    assert (
        lead.stores.schedule_store.worker_records.get_binding(
            "job", team_id="team"
        ).blocked_reason
        == "agent_type_disallowed"
    )
    manual = AgentInstantiationService(lead).launch(
        agent_type="Worker", owner_id="owner", request_id="manual"
    )
    assert not manual.accepted and manual.reason == "agent_type_disallowed"


def enable_access(lead, *, starter_profile: str | None) -> None:
    """Authorization on, with real Cedar and the access store in the task database."""

    from access_control.entities import PersonPrincipal
    from access_control.starter_profiles import apply_starter_profile
    from custom_agents import access_runtime
    from custom_agents.agent_catalog import load_agent_catalog

    shipped = load_agent_catalog(include_configured=False).agent_types["ResearchComparisonAgent"]
    lead.definitions["Worker"]["tools"] = list(shipped.tools)
    lead.authorization_config = {"enabled": True, "cedar_binary_path": str(CEDAR_BINARY)}
    access_runtime._runtime_access.cache_clear()
    if starter_profile:
        service = access_runtime.runtime_access(lead).service
        apply_starter_profile(
            service,
            PersonPrincipal("owner", "team", ("owner",)),
            starter_profile,
            lead_agent_type="TeamArchitect",
        )


WEB_SEARCH = ScheduleCapabilityRequirementsV1.model_validate(
    {"requirements": [{"capability_id": "fn:web_research", "operation": "exa_search"}]}
)
# Publishing is in the standard tool set: the owner holds it, a worker type
# needs a grant for the owner's work, and the trusted profile covers it.
PUBLISH = ScheduleCapabilityRequirementsV1.model_validate(
    {"requirements": [{"capability_id": "fn:publishing", "operation": "publish_single_page_site"}]}
)


@needs_cedar
def test_each_schedule_gets_its_own_access_that_follows_its_requirements(lead):
    from access_control.entities import AgentPrincipal, PersonPrincipal
    from custom_agents import access_runtime
    from custom_messages.contracts.access_v2 import GrantStatus

    enable_access(lead, starter_profile="trusted")
    configure(lead, capabilities=PUBLISH)
    handed = ScheduleWorkerService(lead).authorize_access("job", expected_revision=1)
    first = handed["given"][0]["grant_id"]
    service = access_runtime.runtime_access(lead).service
    owner = PersonPrincipal("owner", "team", ("owner",))
    publish = service.catalog.resolve_function("publish_single_page_site", {})

    def may_publish(schedule_id):
        worker = AgentPrincipal("worker-1", "Worker", "worker", "team", schedule_id=schedule_id)
        return service.decide(agent=worker, person=owner, resolution=publish, task_id="run-1").allowed

    assert may_publish("job")
    assert not may_publish("other-job"), "another schedule of the same worker type does not share it"
    assert not may_publish(None)

    # Setup again after the requirement is dropped: the schedule's access ends.
    configure(lead, expected_revision=1, capabilities=WEB_SEARCH)
    dropped = ScheduleWorkerService(lead).authorize_access("job", expected_revision=2)
    assert first in dropped["ended"] and not may_publish("job")

    # Deleting the schedule ends what it still had.
    configure(lead, expected_revision=2, capabilities=PUBLISH)
    again = ScheduleWorkerService(lead).authorize_access("job", expected_revision=3)
    second = again["given"][0]["grant_id"]
    assert service.store.get(second).status is GrantStatus.ACTIVE
    assert lead.stores.schedule_store.remove("job")
    assert service.store.get(second).status is GrantStatus.REVOKED
    [ended] = [event for event in service.store.events("team", grant_id=second) if event.kind == "grant_revoked"]
    assert ended.detail == {"ended_with_schedule": "job"}


@pytest.mark.asyncio
async def test_enabling_authorization_blocks_stale_agreement_launcher(
    lead, monkeypatch
):
    configure(lead)
    monkeypatch.setattr(
        "config_loader._config",
        Config(
            {
                "agent": {"schedule_workers": {"eligible_agent_types": ["Worker"]}},
                "authorization": {"enabled": True},
            }
        ),
    )
    await ScheduleWorkerController(lead).reconcile()
    assert lead.starts == []
    assert (
        lead.stores.schedule_store.worker_records.get_binding(
            "job", team_id="team"
        ).blocked_reason
        == "launcher_authorization_mode_changed_restart_required"
    )
