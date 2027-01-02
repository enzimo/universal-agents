"""Trusted default local startup policy and narrowly recognized system timers.

The default policy is a standing permission to start the specialist types that
ship with the code, not to invoke their tools. Shipped types change only with a
deploy, which is the operator's approval, so the rule is evaluated against the
current catalog instead of a saved snapshot. Team-written types need an explicit
eligible_agent_types entry and lead-configured policy.

The only system timers an on-demand local worker runs are the kinds the system
schedule table marks ``local_worker`` (``custom_messages.system_schedules``,
today memory review): ``local_system_timer_spec`` finds their row.
"""

import logging
from typing import Any, Protocol

from custom_agents.agent_instantiation_service import default_type_allowed
from ua_kernel.agent_roles import AgentStores, Protocol1Collaborators
from runtime_settings.schedule_definition_rules import authored_definition_digest, build_definition_record
from access_control.schedule_execution_identity import (
    build_execution_record,
    execution_digest,
)
from storage.schedule_ids import (
    supports_local_worker,
)
from storage.schedule_permits import (
    ScheduleMutationAuthorityMode,
    build_schedule_mutation_permit,
    schedule_control_state_digest,
)
from access_control.schedule_ownership import owner_canonical_user_id_for_schedule
from custom_messages.contracts.schedule_worker_v1 import (
    ScheduleWorkerBindingV1,
    ScheduleWorkerPolicySpecV1,
)

# Who saved a default startup policy: the team's trusted local schedule
# runtime, never an agent or a person.
LOCAL_SCHEDULE_RUNTIME = "local_schedule_runtime"


def local_schedule_service_id(team_id: str) -> str:
    return f"{LOCAL_SCHEDULE_RUNTIME}:{team_id}"


class _LocalSchedulePolicyAgent(Protocol):
    """Minimal agent view required to install default local schedule startup policies."""

    @property
    def team_id(self) -> str | None: ...
    @property
    def logger(self) -> logging.Logger: ...
    @property
    def stores(self) -> AgentStores: ...
    @property
    def protocol1(self) -> Protocol1Collaborators: ...


def install_schedule_default(
    agent: _LocalSchedulePolicyAgent,
    schedule: Any,
    *,
    require_unclaimed: bool = False,
    previous_schedule: Any = None,
) -> bool:
    records = agent.stores.schedule_store.worker_records
    if not supports_local_worker(schedule) or schedule.claim_agent_id:
        return False
    if records.get_binding(schedule.schedule_id, team_id=agent.team_id) is not None:
        return False
    owner = owner_canonical_user_id_for_schedule(schedule)
    definition = agent.protocol1.local_team_runtime.resolve_definition(
        schedule.claim_named_agent_type
    )
    team_id = agent.team_id
    if not team_id or not owner or schedule.claim_team_id != team_id or definition is None:
        return False
    if not default_type_allowed(agent, schedule.claim_named_agent_type, definition):
        return False
    digest = authored_definition_digest(definition)
    binding = ScheduleWorkerBindingV1(
        schedule_id=schedule.schedule_id,
        team_id=team_id,
        owner_canonical_user_id=owner,
        target_agent_type=schedule.claim_named_agent_type,
        definition_digest=digest,
        execution_digest=execution_digest(schedule, digest),
        revision=1,
        policy=ScheduleWorkerPolicySpecV1(),
        actor_principal_id=local_schedule_service_id(team_id),
        authority_mode="runtime_default",
    )
    previous = previous_schedule or schedule
    permit = build_schedule_mutation_permit(
        schedule=previous,
        operation="update",
        authority_mode=ScheduleMutationAuthorityMode.TRUSTED_RUNTIME,
        actor_principal_id=binding.actor_principal_id,
        owner_canonical_user_id=owner,
        team_id=team_id,
        candidate=schedule,
    )
    records.configure(
        binding,
        schedule,
        expected_revision=0,
        expected_control_digest=schedule_control_state_digest(previous),
        system_mutation_permit=permit,
        require_unclaimed=require_unclaimed,
        definition_record=build_definition_record(
            definition,
            schedule_id=schedule.schedule_id,
            team_id=team_id,
            policy_revision=binding.revision,
        ),
        execution_record=build_execution_record(
            schedule,
            schedule_id=schedule.schedule_id,
            team_id=team_id,
            policy_revision=binding.revision,
            definition_digest=digest,
        ),
    )
    agent.logger.info(
        "Configured default local schedule startup. event=local_schedule_default_configured schedule_id=%s team_id=%s agent_type=%s",
        schedule.schedule_id,
        agent.team_id,
        schedule.claim_named_agent_type,
    )
    return True
