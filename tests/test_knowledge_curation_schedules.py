"""KnowledgeCuratorAgent's schedules: installed by the gateway, prepared (or skipped) on the curator, signed right."""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace


from access_control.task_identity import ScheduleRunLookup, resolve_task_identity
from tests.broker_access_support import broker_authority_verifier
from assistant_gateway.gateway import _knowledge_curation_schedules
from custom_agents.scheduled_run_contexts import sign_system_run_async
from custom_agents.scheduled_runtime import _runs_for_nobody
from tests.scheduled_run_support import bind_test_scheduler
from custom_messages.contracts.routing_v1 import MessageMeta
from custom_messages.enums import ScheduleManagementClass, SystemScheduleKind
from custom_messages.system_schedules import is_person_system_schedule, person_system_schedule_id
from id_generation import KNOWLEDGE_CURATION_PERSON_ID_PREFIX, KNOWLEDGE_CURATION_TEAM_ID_PREFIX, operational_id
from runtime_settings.knowledge import KnowledgeCurationSettings, KnowledgeSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.config import resolve_storage_settings
from tests import test_person_memory_review_schedules as _gateway_schedules
from tests.test_person_memory_review_schedules import ACTIVE, INSTANCE, OLIVE, TEAM, _deliver, _gateway, _stored
from custom_agents.agent_runtime_state import AgentStoreRegistry

# The gateway schedule tests' fixture: a gateway state store with people and a manager's schedule store.
world = _gateway_schedules.world


def _config(**curation: object) -> SimpleNamespace:
    knowledge = KnowledgeSettings(curation=KnowledgeCurationSettings(**curation))
    return SimpleNamespace(agent=SimpleNamespace(knowledge=knowledge), instance_name=INSTANCE)


def _person_id(person: str) -> str:
    return person_system_schedule_id(KNOWLEDGE_CURATION_PERSON_ID_PREFIX, INSTANCE, person)


TEAM_ID = operational_id(KNOWLEDGE_CURATION_TEAM_ID_PREFIX, INSTANCE)


def test_the_gateway_installs_a_run_per_person_and_one_team_run(world) -> None:
    asyncio.run(_gateway(world, more_schedules=(_knowledge_curation_schedules(_config()),)).ensure_all())
    _deliver(world)
    stored = _stored(world)

    verifier = broker_authority_verifier()
    schedule_store = world.manager.stores.schedule_store
    for person in ACTIVE:
        schedule_id = _person_id(person)
        schedule = stored[schedule_id]
        assert schedule.system_schedule_kind == SystemScheduleKind.KNOWLEDGE_CURATION_PERSON
        assert schedule.claim_named_agent_type == "KnowledgeCuratorAgent"
        assert schedule_store.is_owner_vouched(schedule_id) is True
        permit_token = schedule_store.run_permit(schedule_id)
        assert permit_token is not None
        assert verifier.verify_schedule_permit(permit_token, team_id=TEAM).person_id == person
        assert is_person_system_schedule(schedule)
    team = stored[TEAM_ID]
    assert (team.management_class, team.system_schedule_kind) == (
        ScheduleManagementClass.SYSTEM,
        SystemScheduleKind.KNOWLEDGE_CURATION_TEAM,
    )
    assert team.payload_meta.gateway_context.canonical_user_id == OLIVE and not is_person_system_schedule(team)
    assert team.interval_ms == 1440 * 60 * 1000


def _curator(tmp_path):
    settings = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(tmp_path / "knowledge.db")}})
    return SimpleNamespace(
        team_id=TEAM,
        id="curator_1",
        stores=AgentStoreRegistry(knowledge_repository=create_knowledge_repository(settings)),
    )


def test_the_team_run_is_signed_for_no_person_and_a_person_run_is_not_changed(world, monkeypatch) -> None:
    asyncio.run(_gateway(world, more_schedules=(_knowledge_curation_schedules(_config()),)).ensure_all())
    _deliver(world)
    stored = _stored(world)
    assert _runs_for_nobody(stored[TEAM_ID]) and not _runs_for_nobody(stored[_person_id(ACTIVE[0])])

    sched = bind_test_scheduler(monkeypatch, store=world.manager.stores.schedule_store, team_id=TEAM)
    sched.scheduler.renew_permits()
    meta = MessageMeta.model_validate(stored[TEAM_ID].payload_meta.model_dump())
    agent = SimpleNamespace(
        team_id=TEAM,
        id="curator_1",
        stores=AgentStoreRegistry(schedule_store=world.manager.stores.schedule_store),
        logger=logging.getLogger("test"),
    )
    assert asyncio.run(sign_system_run_async(agent, meta, schedule_id=TEAM_ID))
    lookup = ScheduleRunLookup.from_storage(
        resolve_storage_settings(
            {"backend": "sqlite", "sqlite": {"path": str(world.manager.stores.schedule_store._repository._db_path)}}
        )
    )
    context = resolve_task_identity(
        verifier=sched.verifier,
        team_id=TEAM,
        task_context=meta.gateway_context.task_context,
        schedule_run=meta.gateway_context.schedule_run,
        schedule_runs=lookup,
    )
    assert context.person_id is None and meta.gateway_context.canonical_user_id is None
