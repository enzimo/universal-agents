"""Disabling, removing and restoring a person: their work, records and held data.

Real SQLite gateway, access, task, schedule, conversation and memory stores,
real Cedar decisions for shares, the real identity service and person
lifecycle on the gateway side, and the real manager handler
(``custom_agents.person_departure_runtime``) reached in process with a
gateway-signed context. Covers:

- disable stops work and deletes schedules but keeps data; enable reinstalls
  memory review;
- remove deletes what is listed at once and holds the folder, personal memory
  and conversations; a link planted in the folder is moved as a link, never
  followed;
- restore within the window; purge after it; adding back afterwards starts fresh;
- both purges (the maintenance run's and the gateway's, when it removes
  someone again after an expired hold) delete the held conversation artifact
  files with their records, and so does the deletion of rows held after the
  purge;
- team schedules move to another administrator;
- after-action report reviews stay with their person: the review schedule is
  deleted, never moved, and removal deletes the report records;
- a repeat changes nothing more;
- the safety net at manager start;
- a command that is not from the gateway for an administrator is refused.
"""

from __future__ import annotations

from tests.memory_support import SYSTEM_MEMORY_WRITER
import asyncio
import json
import logging
import os
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from access_catalog.catalog import load_catalog
from ua_kernel import safe_open
from access_control.cedar import CedarAccessClient
from access_control.decisions import AccessService
from access_control.entities import PersonPrincipal, agent_role_resolver
from access_control.requests import AccessRequests
from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.identity_service import GatewayIdentityService, GatewayIdentitySettings
from assistant_gateway.application.person_lifecycle import (
    GatewayPersonLifecycle,
    GatewayPersonLifecycleSettings,
    PersonStandingResult,
)
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.file_sharing import GatewayFileSharing
from assistant_gateway.people_directory_sync import PeopleDirectorySync
from assistant_gateway.person_departure import GatewayPersonDeparture, GatewayTeamPersonWork
from assistant_gateway.runtime_ports import MembershipRoleIdentityAuthorizer
from assistant_gateway.store import GatewayStateStore
from custom_agents.conversation_store import ConversationStore
from custom_agents.heartbeat_store import HeartbeatStore
from custom_agents.memory_review_store import MemoryReviewStore
from custom_agents.person_departure_runtime import (
    DepartureDependencies,
    purge_expired_holds_with_deps,
    settle_departed_people_with_deps,
)
from custom_agents.schedule_store import ScheduleStore
from custom_agents.task_manager import TaskManager
from custom_agents.task_records import ReportedWorkIdentity
from custom_messages.contracts.access_v2 import (
    AccessLevel,
    AccessNoticeKind,
    AccessNoticeV1,
    AccessRequestStatus,
    AccessRequestV1,
    GrantStatus,
    GrantV1,
    PersonStanding,
    SubjectKind,
    SubjectRefV1,
    TargetKind,
    TargetRefV1,
)
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import AfterActionReport, Task
from custom_messages.enums import (
    MessageMetaType,
    ObjectiveHorizon,
    ObjectiveStatus,
    ProgressState,
    ScheduleManagementClass,
    SystemScheduleKind,
)
from custom_messages.wire.frame import COMMAND_BINDING
from ua_kernel.instance_layout import InstanceLayout, person_folder_name
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings
from storage.durable_owner_scope_repository import create_durable_owner_scope_repository
from storage.objective_repository import create_objective_repository
from storage.objective_work_repository import create_objective_work_repository
from storage.person_departure_repository import PersonDepartureRepository
from storage.runtime_state_repository import create_runtime_state_repository
from storage.team_custody_repository import TeamCustodyRepository
from team_services.objectives import ObjectiveOperations
from team_services.person_standing import PersonStandingOperations
from team_services.tasks import TeamTaskStopper
from custom_messages.records.knowledge import KnowledgeActor
from knowledge_base.service import DraftInput, KnowledgeService
from ua_kernel.knowledge.vocabulary import ActorKind
from runtime_settings.knowledge import KnowledgeSettings
from storage.knowledge_repository import create_knowledge_repository
from storage.pinned_memory_repository import create_pinned_memory_repository
from tests.broker_access_support import (
    forget_task_context_keys,
    store_account_link,
    use_broker_authority_verifier,
)
from custom_messages.wire.kinds import PROTOCOL

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target" / "debug" / "ua-cedar-authorizer"
TEAM = "team_departure"
LEAD = "TeamArchitect"
OLIVE, OTTO, ADAM, MIA = "olive", "otto", "adam", "mia"
ROLES = {OLIVE: "owner", OTTO: "owner", ADAM: "admin", MIA: "member"}
# The current hour, not a fixed date: the gateway reads this clock to set how
# long a removed person's data is held, while the manager's purge
# (settle_departed_people_safely) reads the real time, so a fixed start made the
# hold look expired once its seven days had passed on the calendar.
START = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

pytestmark = pytest.mark.skipif(not BINARY.is_file(), reason="build ua-cedar-authorizer first (cargo build)")


class _Clock:
    def __init__(self) -> None:
        self.now = START

    def now_utc(self) -> datetime:
        return self.now


class _Secrets:
    def hash_secret(self, raw_secret: str) -> str:
        return f"hashed:{raw_secret}"

    def new_web_user_token(self) -> str:
        return "uauser_x"

    def new_web_user_invite(self) -> str:
        return "uainvite_x"

    def new_link_code(self) -> str:
        return "LINKCODE1"


class _Comms:
    def __init__(self) -> None:
        self.messages: list[Any] = []

    async def send_message(self, *, message: Any, routing_key: str) -> None:
        self.messages.append(message)


@dataclass
class _Inbox:
    finished: list[AccessRequestV1] = field(default_factory=list)

    def open_review(self, request: AccessRequestV1) -> None:
        return None

    def send_notice(self, notice: AccessNoticeV1) -> None:
        return None

    def request_finished(self, request: AccessRequestV1) -> None:
        self.finished.append(request)


def _verified_standing_frame(
    body: dict[str, Any],
    *,
    actor_person_ref: str | None,
    roles: tuple[str, ...] = ("gateway",),
    binding: str = COMMAND_BINDING,
) -> Any:
    cert = SimpleNamespace(installation="install_test", runtime="gateway-1", teams=(TEAM,), roles=roles)
    frame = SimpleNamespace(
        kind="people.set_standing",
        issuer=SimpleNamespace(installation="install_test", team=TEAM, runtime="gateway-1"),
    )
    authority = None
    if actor_person_ref is not None:
        token = SimpleNamespace(
            bound_to=SimpleNamespace(type=binding, id=str(body["request_id"])),
            person=actor_person_ref,
        )
        authority = SimpleNamespace(token=token, certificate=cert)
    from custom_messages.contracts.common_v1 import contract_sha256

    return SimpleNamespace(
        frame=frame,
        raw={
            "body": dict(body),
            "idempotency_key": f"people.set_standing:{body['request_id']}",
            "body_digest": contract_sha256(dict(body)),
        },
        certificate=cert,
        authority=authority,
    )


class _ManagerInProcess:
    """In-process ``GatewayPersonWork`` delivering ``people.set_standing`` to the real ``PersonStandingOperations``."""

    def __init__(self, ops: PersonStandingOperations, people: PeopleDirectory) -> None:
        self.ops = ops
        self.people = people
        self.available = True
        self._seq = 0
        self._work = GatewayTeamPersonWork(
            team_commands=GatewayTeamCommandService(
                team_services=self,  # type: ignore[arg-type]
                references=people,  # type: ignore[arg-type]
                request_ids=self._next_id,
            ),
            references=people,  # type: ignore[arg-type]
            person_id_lookup=lambda ref: (
                found.person_id if (found := people.person_by_ref(ref)) is not None else None
            ),
        )

    def _next_id(self) -> str:
        self._seq += 1
        return f"01950000-0000-7000-8000-{self._seq:012d}"

    async def command(
        self,
        kind: str,
        body: dict[str, Any],
        *,
        person_ref: str,
        request_id: str,
        timeout: Any = None,
        attempts: int | None = None,
    ) -> dict[str, Any]:
        del timeout, attempts
        assert kind == "people.set_standing"
        if not self.available:
            raise RuntimeError("The manager is not available.")
        frame = _verified_standing_frame(body, actor_person_ref=person_ref)
        return await self.ops.handle(frame)

    async def set_standing(
        self,
        person_id: str,
        *,
        expected_standing: PersonStanding,
        actor_person_id: str,
    ) -> PersonStandingResult:
        if not self.available:
            raise RuntimeError("The manager is not available.")
        return await self._work.set_standing(
            person_id,
            expected_standing=expected_standing,
            actor_person_id=actor_person_id,
        )


class _Broker:
    available = True

    def __init__(self) -> None:
        self.deletions: list[Any] = []
        # What the broker reports beyond the linked credentials (secure_tool_broker.departed_person_credentials).
        self.sign_ins: dict[str, Any] = {"sign_ins_deleted": ["github", "x"], "folder": "deleted"}

    async def delete_person_credentials(self, request: Any) -> dict[str, Any]:
        self.deletions.append(request)
        return {"deleted": list(request.credential_keys), "failed": [], **self.sign_ins}


class _PersonSchedules:
    def __init__(self) -> None:
        self.installed: list[str] = []

    async def ensure_person_schedules(self, person_id: str) -> None:
        self.installed.append(person_id)


@dataclass
class World:
    tmp: Path
    clock: _Clock
    layout: InstanceLayout
    gateway: GatewayStateStore
    access: AccessRepository
    departures: PersonDepartureRepository
    identity: GatewayIdentityService
    lifecycle: GatewayPersonLifecycle
    manager: _ManagerInProcess
    broker: _Broker
    person_schedules: _PersonSchedules
    standing_ops: PersonStandingOperations
    custody: TeamCustodyRepository
    tasks: TaskManager
    schedules: ScheduleStore
    conversations: ConversationStore
    sharing: GatewayFileSharing
    service: AccessService

    @property
    def departure_deps(self) -> DepartureDependencies:
        return self.standing_ops._dependencies()

    def actor(self, person_id: str):
        return self.identity.resolve_user_by_id(person_id)

    def run(self, coroutine):
        return asyncio.run(coroutine)

    def disable(self, actor: str, target: str) -> str:
        return self.run(self.lifecycle.set_enabled(actor=self.actor(actor), target=target, enabled=False, channel_name=None, chat_scope=""))

    def enable(self, actor: str, target: str) -> str:
        return self.run(self.lifecycle.set_enabled(actor=self.actor(actor), target=target, enabled=True, channel_name=None, chat_scope=""))

    def remove(self, actor: str, target: str) -> str:
        return self.run(self.lifecycle.remove(actor=self.actor(actor), target=target, channel_name=None, chat_scope=""))

    def restore(self, actor: str, target: str) -> str:
        return self.run(self.lifecycle.restore(actor=self.actor(actor), target=target, channel_name=None, chat_scope=""))


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    forget_task_context_keys()
    monkeypatch.delenv("SECURITY_LAYER_MODE", raising=False)
    clock = _Clock()
    layout = InstanceLayout.at(tmp_path / "instance")
    layout.ensure_directories()
    storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(layout.task_database_path)}})
    gateway = GatewayStateStore(str(tmp_path / "gateway_state.db"))
    with gateway.identity_unit_of_work() as unit_of_work:
        for person_id, role in ROLES.items():
            unit_of_work.identity.create_gateway_user(canonical_user_id=person_id, display_name=person_id.title(), timezone="UTC")
            unit_of_work.identity.create_team_membership(canonical_user_id=person_id, team_id=TEAM, role=role)
            unit_of_work.identity.create_channel_binding(
                canonical_user_id=person_id, channel_name="telegram", external_user_id=f"tg_{person_id}"
            )
        unit_of_work.commit()
    access = AccessRepository(storage)
    directory = PeopleDirectorySync(identity=gateway.identity_repository, open_store=lambda: access, team_id=TEAM, clock=clock)
    directory.sync_all()
    use_broker_authority_verifier(people=access)
    identity = GatewayIdentityService(
        repository=gateway.identity_repository,
        unit_of_work_factory=gateway,
        authorizer=MembershipRoleIdentityAuthorizer(),
        secrets=_Secrets(),
        clock=clock,
        settings=GatewayIdentitySettings(
            enabled=True,
            allow_newuser_registration=True,
            web_user_tokens_enabled=True,
            web_user_token_ttl_days=0,
            web_user_invite_ttl_seconds=900,
            link_code_ttl_seconds=600,
            default_timezone="UTC",
            team_id=TEAM,
            web_chat_url="https://agents.example.test/webchat",
        ),
        people_directory=directory,
    )
    service = AccessService(
        store=access,
        catalog=load_catalog(None),
        cedar=CedarAccessClient(binary=str(BINARY)),
        team_id=TEAM,
        agent_role_of=agent_role_resolver(LEAD),
    )
    inbox = _Inbox()
    requests = lambda: AccessRequests(service=service, inbox=inbox, lead_agent_type=LEAD)  # noqa: E731
    people = {person_id: PersonPrincipal(person_id, TEAM, (role,)) for person_id, role in ROLES.items()}
    sharing = GatewayFileSharing(
        requests=requests,
        person=people.get,
        workspaces_dir=layout.workspaces_dir,
        team_people=lambda: [(person_id, person_id.title()) for person_id in ROLES],
        display_name=lambda person_id: person_id.title(),
        authorization_enabled=True,
    )
    tasks = TaskManager(storage_settings=storage, logger=logging.getLogger("test.departure.tasks"))
    tasks.set_owner_identity("manager_1", "Manager", TEAM, LEAD)
    schedules = ScheduleStore(storage_settings=storage)
    heartbeats = HeartbeatStore(db_path=str(layout.task_database_path), storage_settings=storage)
    conversations = ConversationStore(db_path=str(layout.task_database_path), storage_settings=storage, artifacts_dir=layout.conversation_artifacts_dir)
    people_dir = PeopleDirectory(access, TEAM)
    custody = TeamCustodyRepository(storage)
    from team_services.custody import TeamCustodyService

    custody_service = TeamCustodyService(
        team_id=TEAM,
        repository=custody,
        team_view=SimpleNamespace(sync_task=AsyncMock(), delete_task=AsyncMock()),
        outbox_fn=lambda: None,
        installation_fn=lambda: "install_test",
        people=people_dir,
        clock=clock.now_utc,
    )
    runtime_repo = create_runtime_state_repository(storage)
    stopper = TeamTaskStopper(
        team_id=TEAM,
        custody_repository=custody,
        custody_service=custody_service,
        runtime_state_repository=runtime_repo,
        people=people_dir,
        clock=clock.now_utc,
    )
    from storage.plan_repository import create_plan_repository

    obj_repo = create_objective_repository(storage_settings=storage)
    plan_repo = create_plan_repository(storage_settings=storage)
    work_repo = create_objective_work_repository(storage)
    scope_repo = create_durable_owner_scope_repository(storage_settings=storage)
    objective_ops = ObjectiveOperations(
        team_id=TEAM,
        people=people_dir,
        objective_repository=obj_repo,
        plan_repository=plan_repo,
        custody_repository=custody,
        objective_work_repository=work_repo,
        durable_owner_scope_repository=scope_repo,
        schedule_store=schedules,
        heartbeat_store=heartbeats,
        stopper=stopper,
        blobs=None,
        lead_agent_type=LEAD,
        clock=clock.now_utc,
    )
    departures = PersonDepartureRepository(storage)
    standing_ops = PersonStandingOperations(
        team_id=TEAM,
        people=people_dir,
        custody_repository=custody,
        stopper=stopper,
        objectives=objective_ops,
        objective_repository=obj_repo,
        departure_repository=departures,
        schedule_store=schedules,
        heartbeat_store=heartbeats,
        departure_service=None,
        access_repository=access,
        layout=layout,
        security_layer_mode="broker",
        clock=clock.now_utc,
    )
    manager = _ManagerInProcess(standing_ops, people_dir)
    from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key

    ensure_delivery_ref_key(layout)
    delivery_refs = DeliveryRefs.load(layout, TEAM)
    records = GatewayPersonDeparture(
        state_store=gateway,
        access=lambda: access,
        requests=requests,
        departures=lambda: departures,
        layout=layout,
        team_id=TEAM,
        clock=clock,
        delivery_refs=delivery_refs,
    )
    broker = _Broker()
    person_schedules = _PersonSchedules()
    lifecycle = GatewayPersonLifecycle(
        settings=GatewayPersonLifecycleSettings(team_id=TEAM, removed_data_retention_days=7),
        identity=identity,
        records=records,
        work=manager,
        broker=broker,  # type: ignore[arg-type]
        person_schedules=person_schedules,
        clock=clock,
    )
    yield World(
        tmp_path, clock, layout, gateway, access, departures, identity, lifecycle, manager, broker, person_schedules,
        standing_ops, custody, tasks, schedules, conversations, sharing, service,
    )
    service.cedar.close()
    forget_task_context_keys()


# -- what a person has ------------------------------------------------------------------


def _context(person_id: str) -> GatewayContext:
    return GatewayContext(canonical_user_id=person_id, session_key=f"session_{person_id}")


def _schedule(schedule_id: str, owner: str, *, kind: SystemScheduleKind | None = None) -> ScheduledMessage:
    return ScheduledMessage(
        schedule_id=schedule_id,
        schedule_name=f"name of {schedule_id}",
        management_class=ScheduleManagementClass.SYSTEM if kind else ScheduleManagementClass.USER,
        system_schedule_kind=kind,
        claim_team_id=TEAM,
        payload=Task(task_type=MessageMetaType.REQUEST, problem_statement="Do it."),
        payload_header=MessageHeader(from_agent_id="gateway", to_routing_path="manager_1"),
        payload_meta=MessageMeta(gateway_context=_context(owner)),
        interval_ms=86_400_000,
    )


def _give_work(world: World, person_id: str) -> dict[str, str]:
    """A running task tree, an objective, schedules, memory, a conversation, a folder, access records."""

    root = Task(task_id=f"task_{person_id}", task_type=MessageMetaType.REQUEST, problem_statement="Work.")
    assert world.tasks.add_task(root, MessageHeader(from_agent_id="gateway"), MessageMeta(conversation_id=f"conv_{person_id}", gateway_context=_context(person_id)), owner_person_id=person_id)
    world.tasks.update_main_task_state(root.task_id, ProgressState.IN_PROGRESS, START.isoformat())
    person_rec = world.access.team_person(TEAM, person_id)
    assert person_rec is not None
    from storage.team_custody_repository import NewTaskCustodyRequest

    world.custody.record_task_request_copy(
        NewTaskCustodyRequest(
            team_id=TEAM,
            task_id=root.task_id,
            root_task_id=root.task_id,
            parent_task_id=None,
            request_id=f"req_{person_id}",
            task_number=1,
            origin="person_request",
            requester_id="web",
            requester_target="edge",
            target_kind="agent",
            target_id="manager_1",
            dispatch_message_id=f"msg_{person_id}",
            authority_token={"token_id": f"tok_{person_id}"},
            person_ref=person_rec.person_ref,
            schedule_id=None,
            objective_id=None,
            delivery_ref=None,
            conversation_id=f"conv_{person_id}",
            copy_expires_at=START + timedelta(hours=1),
            now=START,
        )
    )
    objective = world.tasks.objective_coordinator.create_objective(
        task_id=root.task_id, title="Keep going", desired_outcome="Done", why="Needed", horizon=ObjectiveHorizon.RECURRING
    )
    assert objective is not None and objective.owner_canonical_user_id == person_id
    world.tasks.objective_coordinator.update_objective_status(objective.objective_id, ObjectiveStatus.ACTIVE, summary="Started.")
    world.schedules.add(_schedule(f"sched_{person_id}", person_id))
    world.schedules.add(_schedule(f"sched_{person_id}_usermem", person_id, kind=SystemScheduleKind.MEMORY_REVIEW_USERMEM))
    create_pinned_memory_repository(world.tasks.storage_settings).create_usermem(
        writer=SYSTEM_MEMORY_WRITER,
        canonical_user_id=person_id, fact_text=f"{person_id} likes tea.", capacity=50
    )
    world.conversations.ensure_thread(
        conversation_id=f"conv_{person_id}", team_id=TEAM, owner_agent_id="manager_1", owner_agent_name="Manager",
        requester_name=person_id, requester_id=person_id, root_task_id=root.task_id, owner_canonical_user_id=person_id,
    )
    world.conversations.append_turn(
        conversation_id=f"conv_{person_id}", task_id=root.task_id, followup_to_task_id=None, owner_agent_id="manager_1",
        requester_name=person_id, requester_id=person_id, correlation_id=None, problem_text="Hello.",
        owner_canonical_user_id=person_id,
    )
    _give_knowledge(world, person_id)
    MemoryReviewStore(storage_settings=world.tasks.storage_settings).enqueue_review_job(
        owner_team_id=TEAM, owner_named_agent_type="MemReviewAgent", task_id=root.task_id,
        conversation_id=f"conv_{person_id}", turn_index=0, source_payload={"canonical_user_id": person_id},
    )
    home = world.layout.person_dir(person_id)
    (home / "python_envs" / "tools" / ".venv").mkdir(parents=True)
    (home / "notes.md").write_text("mine", encoding="utf-8")
    world.gateway.create_session(
        session_key=f"session_{person_id}", conversation_id=f"conv_{person_id}", manager_agent_id="manager_1",
        owner_canonical_user_id=person_id,
    )
    share = world.sharing.share(person_id, "notes.md", "Olive", "read")
    for_work = world.access.create(
        GrantV1(
            grant_id=f"grant_{person_id}_work", team_id=TEAM,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="internet"), level=AccessLevel.READ,
            granted_by=SubjectRefV1(kind=SubjectKind.USER, id=person_id), created_at_utc=START, for_person_id=person_id,
        )
    )
    link = store_account_link(world.access, "cli:gh", f"{person_id}_github", owner_id=person_id, team_id=TEAM)
    world.access.create_request(
        AccessRequestV1(
            request_id=f"request_{person_id}", team_id=TEAM, requester_agent_id="agent_web",
            requester_agent_type="WebResearchAgent", person_id=person_id,
            subject=SubjectRefV1(kind=SubjectKind.AGENT_TYPE, id="WebResearchAgent"),
            target=TargetRefV1(kind=TargetKind.TOOL, id="internet"), level=AccessLevel.READ,
            reason="Look something up.", task_id=root.task_id, created_at_utc=START,
        )
    )
    world.access.create_notice(
        AccessNoticeV1(
            notice_id=f"notice_{person_id}", team_id=TEAM, kind=AccessNoticeKind.SHARED,
            recipient_person_id=person_id, title="Hello", summary="Something.", created_at_utc=START,
        )
    )
    world.access.record_profile_choice(TEAM, person_id, "standard", source="test", at=START)
    return {"task": root.task_id, "objective": objective.objective_id, "share": share.grant_id,
            "for_work": for_work.grant_id, "link": link.link_id}


def _knowledge(world: World) -> KnowledgeService:
    return KnowledgeService(create_knowledge_repository(world.tasks.storage_settings), settings=KnowledgeSettings())


def _knowledge_actor(person_id: str = "") -> KnowledgeActor:
    return KnowledgeActor(kind=ActorKind.AGENT, actor_id=f"agent_for_{person_id or 'nobody'}", team_id=TEAM,
                          work_person_id=person_id, task_id=f"task_{person_id}",
                          work_id=f"ctx_{person_id}", request_id=f"ctx_{person_id}" if person_id else "")


def _give_knowledge(world: World, person_id: str) -> None:
    """A personal page with a merged page's name leading to it, a pending team contribution, and a team page."""

    from storage.change_ledger import ChangeRequestStore

    knowledge = _knowledge(world)
    actor = _knowledge_actor(person_id)
    ChangeRequestStore(world.tasks.storage_settings).open(
        team_id=TEAM,
        request_id=actor.work_id,
        person_id=person_id,
        root_task_id=actor.task_id,
        now=START,
    )
    tea = knowledge.write(actor, "personal/tea", DraftInput(title="Tea", body=f"{person_id} keeps green tea notes.")).page
    more = knowledge.write(actor, "personal/tea-notes", DraftInput(title="Tea notes", body="Sencha first.")).page
    knowledge.merge(
        actor, "personal/tea-notes", "personal/tea", DraftInput(body=f"{person_id} keeps green tea notes. Sencha first."),
        base_revision=tea.revision, source_revision=more.revision,
    )
    knowledge.write(actor, f"team/idea-{person_id}", DraftInput(title="Idea", body="A team idea."))
    knowledge.write(_knowledge_actor(), "team/handbook", DraftInput(title="Handbook", body="How the team works."))


def _rows(world: World, table: str, where: str, *params: str) -> int:
    with sqlite3.connect(world.layout.task_database_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0]


def _usermem(world: World, person_id: str) -> list:
    return create_pinned_memory_repository(world.tasks.storage_settings).list_usermem(canonical_user_id=person_id)


def _status(world: World, grant_id: str) -> GrantStatus:
    grant = world.access.get(grant_id)
    assert grant is not None
    return grant.status


# -- disable and enable -------------------------------------------------------------------


def test_disable_stops_work_and_deletes_schedules_but_keeps_data(world: World) -> None:
    ids = _give_work(world, MIA)

    reply = world.disable(ADAM, MIA)

    assert reply.startswith("Disabled Mia (mia). They cannot use the team")
    assert "Stopped: 1 running or queued task(s) and 1 objective(s) (stopped; kept, paused). Deleted: 2 schedule(s)." in reply
    assert "Withdrawn: 1 waiting access request(s)." in reply and "Not done" not in reply
    # Work ended.
    assert world.tasks.is_execution_cancelled(ids["task"])
    assert world.schedules.get_scheduled_message(f"sched_{MIA}") is None
    assert world.schedules.get_scheduled_message(f"sched_{MIA}_usermem") is None
    assert world.tasks.objective_coordinator.get_objective(ids["objective"]).status is ObjectiveStatus.PAUSED
    assert world.access.get_request(f"request_{MIA}").status is AccessRequestStatus.WITHDRAWN
    # Data kept.
    assert _usermem(world, MIA) and world.conversations.get_thread(f"conv_{MIA}") is not None
    assert (world.layout.person_dir(MIA) / "notes.md").is_file()
    assert _status(world, ids["share"]) is GrantStatus.ACTIVE and _status(world, ids["for_work"]) is GrantStatus.ACTIVE
    assert world.access.get_link(ids["link"]).status.value == "active"
    assert world.departures.hold_of(TEAM, MIA) is None and world.person_schedules.installed == []
    # Sign-ins are kept: disabling never asks the broker to delete anything.
    assert "linked accounts and sign-ins" in reply and world.broker.deletions == []


# -- remove, restore, purge ---------------------------------------------------------------


def test_remove_deletes_at_once_and_holds_the_folder_memory_and_conversations(world: World) -> None:
    ids = _give_work(world, MIA)
    outside = world.tmp / "outside.txt"
    outside.write_text("not hers", encoding="utf-8")
    os.symlink(outside, world.layout.person_dir(MIA) / "planted")

    reply = world.remove(ADAM, MIA)

    assert reply.startswith("Removed Mia (mia) from the team.")
    assert f"Held until {START + timedelta(days=7):%Y-%m-%d %H:%M} UTC, then deleted: their folder, personal memory, own knowledge pages and conversations." in reply
    assert "/user restore mia" in reply and "Not done" not in reply
    assert "Deleted by the broker: their GitHub and X sign-in(s) and their private credentials folder." in reply
    # Deleted at once: gateway records, access, credentials, manager records.
    assert world.gateway.get_session(f"session_{MIA}") is None
    assert _status(world, ids["share"]) is GrantStatus.REVOKED and _status(world, ids["for_work"]) is GrantStatus.REVOKED
    assert world.access.get_link(ids["link"]).status.value == "revoked"
    assert [request.credential_keys for request in world.broker.deletions] == [(f"{MIA}_github",)]
    assert world.access.get_request(f"request_{MIA}") is None
    assert world.access.notices_for(TEAM, person_id=MIA, roles=()) == []
    assert world.access.profile_choice(TEAM, MIA) is None
    assert world.tasks.objective_coordinator.get_objective(ids["objective"]) is None
    assert _rows(world, "memory_review_jobs", "1=1") == 0
    assert _rows(world, "completed_tasks", "owner_canonical_user_id = ?", MIA) == 0
    # Held: out of the tables agents read, and the folder out of workspaces/.
    assert _usermem(world, MIA) == [] and world.conversations.get_thread(f"conv_{MIA}") is None
    assert world.departures.held_row_count(TEAM, MIA) > 0
    knowledge = _knowledge(world)
    assert knowledge.search(_knowledge_actor(MIA), query="green tea") == []
    assert knowledge.list_contributions(_knowledge_actor(MIA)) == []
    assert _rows(world, "knowledge_write_events", "work_person_id = ?", MIA) == 0
    assert _rows(world, "knowledge_redirects", "owner_person_id = ?", MIA) == 0
    assert [hit.page.reference() for hit in knowledge.search(_knowledge_actor(), query="handbook")] == ["team/handbook"]
    held = world.layout.held_people_dir / person_folder_name(MIA)
    assert not world.layout.person_dir(MIA).exists() and (held / "notes.md").is_file()
    # The planted link moved as a link; the file it points at was not touched.
    assert (held / "planted").is_symlink() and outside.read_text(encoding="utf-8") == "not hers"
    # Kept: the audit record.
    assert any(event.kind == "grant_revoked" for event in world.access.events(TEAM))


def test_restore_within_the_window_brings_the_held_data_back(world: World) -> None:
    _give_work(world, MIA)
    world.remove(ADAM, MIA)
    world.clock.now = START + timedelta(days=3)

    reply = world.restore(ADAM, MIA)

    assert reply.startswith("Added Mia (mia) back to the team as a member.")
    assert "Restored their folder." in reply and "record(s) of their personal memory, own knowledge pages and conversations" in reply
    assert "do not come back" in reply and "they sign in again with /link" in reply
    assert world.identity.resolve_user_by_id(MIA) is not None
    assert (world.layout.person_dir(MIA) / "notes.md").is_file()
    assert _usermem(world, MIA) and world.conversations.get_thread(f"conv_{MIA}") is not None
    knowledge = _knowledge(world)
    assert [hit.page.reference() for hit in knowledge.search(_knowledge_actor(MIA), query="green tea")] == ["personal/tea"]
    assert knowledge.read(_knowledge_actor(MIA), "personal/tea-notes").page.slug == "tea", "the merged name came back"
    assert [c.slug for c in knowledge.list_contributions(_knowledge_actor(MIA))] == [f"idea-{MIA}"]
    assert world.departures.held_row_count(TEAM, MIA) == 0
    assert world.person_schedules.installed == [MIA]
    assert world.schedules.get_scheduled_message(f"sched_{MIA}") is None  # schedules do not return
    assert "was not removed from the team" in world.restore(ADAM, MIA)


def test_after_the_window_restore_explains_and_a_maintenance_run_purges(world: World) -> None:
    _give_work(world, MIA)
    outside = world.tmp / "outside.txt"
    outside.write_text("not hers", encoding="utf-8")
    os.symlink(outside, world.layout.person_dir(MIA) / "planted")
    world.remove(ADAM, MIA)
    world.clock.now = START + timedelta(days=8)

    reply = world.restore(ADAM, MIA)
    purged = purge_expired_holds_with_deps(world.departure_deps, now=world.clock.now)

    assert f"held until {START + timedelta(days=7):%Y-%m-%d %H:%M} UTC; they can no longer be restored" in reply and "starts fresh" in reply
    assert world.identity.team_standing(MIA) is PersonStanding.REMOVED  # nothing changed
    assert purged == 1
    assert not (world.layout.held_people_dir / person_folder_name(MIA)).exists()
    assert outside.read_text(encoding="utf-8") == "not hers"  # the purge removed the link, not its target
    assert world.departures.held_row_count(TEAM, MIA) == 0
    assert world.departures.hold_of(TEAM, MIA).purged_at is not None
    assert purge_expired_holds_with_deps(world.departure_deps, now=world.clock.now) == 0
    # Adding her back now starts fresh.
    added = world.run(
        world.lifecycle.after_added(
            world.actor(ADAM),
            world.identity.register_user_for_channel(
                actor=world.actor(ADAM), display_name="Mia", channel_name="telegram", external_user_id="tg_mia",
                chat_scope="", thread_id=None,
            ),
        )
    )
    assert added.startswith("Added Mia (mia) back") and "Restored" not in added
    assert not world.layout.person_dir(MIA).exists() and _usermem(world, MIA) == []


def _give_artifact(world: World, person_id: str) -> Path:
    """A long tool output offloaded from the person's conversation: a record and its file."""

    artifact = world.conversations.offload_large_text(
        conversation_id=f"conv_{person_id}",
        task_id=f"task_{person_id}",
        artifact_type="tool_output",
        raw_text="long tool output " * 50,
        summary_text="tool output summary",
    )
    path = Path(artifact["storage_path"])
    assert path.is_file()
    return path


def test_team_schedules_move_to_another_administrator(world: World) -> None:
    world.schedules.add(_schedule("sched_team_maintenance", OLIVE, kind=SystemScheduleKind.INTERNAL_IMPROVEMENT))
    world.schedules.add(_schedule("sched_olive_usermem", OLIVE, kind=SystemScheduleKind.MEMORY_REVIEW_USERMEM))

    reply = world.remove(OTTO, OLIVE)

    moved = world.schedules.get_scheduled_message("sched_team_maintenance")
    assert moved is not None and moved.payload_meta.gateway_context.canonical_user_id == OTTO
    assert moved.payload_meta.gateway_context.delivery_ref is None  # not the departed person's chat
    assert not hasattr(moved.payload_meta.gateway_context, "session_key")
    assert world.schedules.get_scheduled_message("sched_olive_usermem") is None  # her own memory review
    assert "The team schedules they owned now run for otto: name of sched_team_maintenance." in reply
    notices = [notice for notice, _read in world.access.notices_for(TEAM, person_id=ADAM, roles=("admin",))]
    assert any("now belong to otto" in notice.title for notice in notices)
    # The gateway's refresh chooses the same person for the team's schedules.
    assert world.identity.team_work_owner(OLIVE) == OTTO


def _turn(world: World, conversation_id: str, person_id: str, task_id: str) -> None:
    """A finished turn of the person in the conversation, which is made for them when missing."""

    world.conversations.ensure_thread(
        conversation_id=conversation_id, team_id=TEAM, owner_agent_id="manager_1", owner_agent_name=LEAD,
        requester_name="gateway", requester_id="gateway", root_task_id=task_id, owner_canonical_user_id=person_id,
    )
    world.conversations.append_turn(
        conversation_id=conversation_id, task_id=task_id, followup_to_task_id=None, owner_agent_id="manager_1",
        requester_name="gateway", requester_id="gateway", correlation_id=None, problem_text="Private question.",
        owner_canonical_user_id=person_id,
    )


def _turn_ids(world: World, conversation_id: str) -> list[str]:
    turns = world.conversations.get_conversation_turns(conversation_id=conversation_id, start_turn=1, limit=20)
    return [turn["task_id"] for turn in turns]


def test_moved_team_work_continues_in_new_conversations_and_a_restore_keeps_hers(world: World, caplog) -> None:
    """A conversation belongs to one person (``custom_agents.conversation_runtime``): what moves to another
    administrator continues in new conversations, so a restore puts the person's own back unmixed."""

    audit = _schedule("sched_team_audit", OLIVE, kind=SystemScheduleKind.MEMORY_REVIEW_COREMEM)
    audit.payload_meta.conversation_id = "conv_olive_proactive"
    world.schedules.add(audit)
    launcher = _schedule("sched_heartbeat", OLIVE, kind=SystemScheduleKind.HEARTBEAT_LAUNCHER)
    launcher.schedule_name = "heartbeat:main"
    launcher.payload_meta.gateway_context.heartbeat_source_id = "hb_main"
    world.schedules.add(launcher)
    heartbeat = HeartbeatStore(storage_settings=world.tasks.storage_settings)
    heartbeat.ensure_source(source_id="hb_main")
    item = heartbeat.add_item(source_id="hb_main", title="Inbox", instruction="Summarize my inbox.", conversation_id="conv_item")
    _turn(world, "conv_olive_proactive", OLIVE, "olive_audit")
    _turn(world, "conv_item", OLIVE, "olive_item_run")

    world.remove(OTTO, OLIVE)

    moved = world.schedules.get_scheduled_message("sched_team_audit")
    assert moved.payload_meta.gateway_context.canonical_user_id == OTTO
    assert moved.payload_meta.conversation_id not in (None, "conv_olive_proactive")
    assert heartbeat.get_item(item.heartbeat_item_id).conversation_id not in (None, "conv_item")
    assert world.conversations.get_thread("conv_olive_proactive") is None  # held with her records
    # Otto's runs start the new conversations as his.
    for conversation_id, task_id in (
        (moved.payload_meta.conversation_id, "otto_audit"),
        (heartbeat.get_item(item.heartbeat_item_id).conversation_id, "otto_item_run"),
    ):
        _turn(world, conversation_id, OTTO, task_id)

    with caplog.at_level(logging.WARNING):
        world.restore(OTTO, OLIVE)

    assert "person_held_row_conflict" not in caplog.text
    for conversation_id, task_id in (("conv_olive_proactive", "olive_audit"), ("conv_item", "olive_item_run")):
        assert world.conversations.get_thread(conversation_id)["owner_canonical_user_id"] == OLIVE
        assert _turn_ids(world, conversation_id) == [task_id]
    assert _turn_ids(world, moved.payload_meta.conversation_id) == ["otto_audit"]


def _report_on_finished_work(world: World, person_id: str) -> None:
    """A finished task whose specialist reported back afterwards, about this person's work."""

    parent = Task(task_id=f"task_aar_{person_id}", task_type=MessageMetaType.REQUEST, problem_statement="Research.")
    assert world.tasks.add_task(parent, MessageHeader(from_agent_id="gateway"), MessageMeta(), owner_person_id=None)
    world.tasks.update_main_task_state(parent.task_id, ProgressState.IN_PROGRESS, START.isoformat())
    world.tasks.complete_task(parent.task_id, START.isoformat())
    recorded = world.tasks.after_action_report_coordinator.record_after_action_report(
        AfterActionReport(report_id=f"aar_{person_id}", parent_task_id=parent.task_id, summary="A lesson."),
        identity=ReportedWorkIdentity(person_id=person_id),
        timestamp=(START + timedelta(seconds=5)).isoformat(),
    )
    assert recorded is not None and recorded.batch is not None
    world.schedules.add(_schedule(f"sched_aar_{person_id}", person_id, kind=SystemScheduleKind.AFTER_ACTION_REPORT_REVIEW))


# -- the manager's side on its own ----------------------------------------------------------


def test_the_safety_net_at_manager_start_ends_work_the_manager_missed(world: World) -> None:
    ids = _give_work(world, MIA)
    world.manager.available = False

    reply = world.remove(ADAM, MIA)

    assert "Team services has not confirmed yet" in reply
    assert not world.tasks.is_execution_cancelled(ids["task"]) and _usermem(world, MIA)
    world.run(settle_departed_people_with_deps(world.departure_deps))
    assert world.tasks.is_execution_cancelled(ids["task"])
    assert world.schedules.get_scheduled_message(f"sched_{MIA}") is None
    assert _usermem(world, MIA) == [] and world.departures.held_row_count(TEAM, MIA) > 0


def test_a_command_not_from_the_gateway_for_an_administrator_is_refused(world: World) -> None:
    ids = _give_work(world, MIA)
    world.gateway.remove_team_membership(canonical_user_id=MIA, team_id=TEAM)
    world.identity._people_directory.record(MIA)  # the copy says removed; only the command is in question
    with world.gateway.identity_unit_of_work() as uow:
        uow.identity.create_gateway_user(canonical_user_id="member_nora", display_name="Nora", timezone="UTC")
        uow.identity.create_team_membership(canonical_user_id="member_nora", team_id=TEAM, role="member")
        uow.commit()
    world.identity._people_directory.record("member_nora")
    mia_ref = world.access.team_person(TEAM, MIA).person_ref
    adam_ref = world.access.team_person(TEAM, ADAM).person_ref
    nora_ref = world.access.team_person(TEAM, "member_nora").person_ref

    unsigned = world.run(
        world.standing_ops.handle(
            _verified_standing_frame(
                {"request_id": "req_unsigned", "person": mia_ref, "expected_standing": "removed"},
                actor_person_ref=None,
            )
        )
    )
    by_scheduler = world.run(
        world.standing_ops.handle(
            _verified_standing_frame(
                {"request_id": "req_scheduler", "person": mia_ref, "expected_standing": "removed"},
                actor_person_ref=adam_ref,
                roles=("scheduler",),
            )
        )
    )
    by_member = world.run(
        world.standing_ops.handle(
            _verified_standing_frame(
                {"request_id": "req_member", "person": mia_ref, "expected_standing": "removed"},
                actor_person_ref=nora_ref,
                roles=("gateway",),
            )
        )
    )

    assert unsigned["outcome"] in {"not_allowed", "administrator_required"}
    assert by_scheduler["outcome"] in {"not_allowed", "administrator_required"}
    assert by_member["outcome"] == "administrator_required"
    assert not world.tasks.is_execution_cancelled(ids["task"])
    assert world.schedules.get_scheduled_message(f"sched_{MIA}") is not None


# -- pieces ----------------------------------------------------------------------------------


def test_a_link_in_place_of_the_folder_is_not_moved(tmp_path: Path) -> None:
    root = tmp_path / "root"
    (root / "workspaces" / "users").mkdir(parents=True)
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", root / "workspaces" / "users" / "mia")

    with pytest.raises(safe_open.UnsafePath) as refused:
        safe_open.move_directory(root, ("workspaces", "users", "mia"), root, ("state", "held_people", "mia"))

    assert refused.value.reason == safe_open.REASON_LINK and (tmp_path / "elsewhere").is_dir()


def test_removal_deletes_the_persons_records_under_objective_lifecycle_lock(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Objective deletion runs one Objective at a time under objective_lifecycle_lock (C23)."""
    from contextlib import contextmanager

    ids = _give_work(world, MIA)
    locked_objectives: list[str] = []
    deleted_objectives: list[tuple[str, list[str]]] = []
    real_lock = world.standing_ops._objective_repository.objective_lifecycle_lock
    real_delete_obj = PersonDepartureRepository.delete_objective_records

    @contextmanager
    def _track_lock(team_id: str, objective_id: str, *args: Any, **kwargs: Any):
        locked_objectives.append(objective_id)
        try:
            with real_lock(team_id, objective_id, *args, **kwargs):
                yield
        finally:
            locked_objectives.remove(objective_id)

    def _track_delete(self, objective_id: str, **kwargs: Any):
        deleted_objectives.append((objective_id, list(locked_objectives)))
        return real_delete_obj(self, objective_id, **kwargs)

    monkeypatch.setattr(world.standing_ops._objective_repository, "objective_lifecycle_lock", _track_lock)
    monkeypatch.setattr(PersonDepartureRepository, "delete_objective_records", _track_delete)

    world.remove(ADAM, MIA)

    assert deleted_objectives == [(ids["objective"], [ids["objective"]])]
    assert world.tasks.objective_coordinator.get_objective(ids["objective"]) is None


def test_c01_f9_removed_computes_and_persists_delivery_refs_before_forget_and_retries_cleanly(world: World) -> None:
    """C01 / F9: _removed() computes delivery_refs before forget() deletes sessions, persists them in
    the gateway store until team_services confirms, and deletes dr_-only copies on retry."""

    from assistant_gateway.application.person_lifecycle import (
        PersonTeamDataDeletionResult,
    )
    from custom_transport.protocol1.dead_letters import raw_copy_names_person
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    drefs = DeliveryRefs(TEAM, b"test-delivery-ref-secret-key-32b")
    chat_session_key = "telegram:chat-mia-1"
    sched_session_key = "telegram:chat-mia-sched-2"
    other_session_key = "telegram:chat-olive-1"

    # Seed both a regular session and a scheduled target owned by Mia (with distinct session keys).
    world.gateway.upsert_session(
        session_key=chat_session_key,
        channel_name="telegram",
        user_id="tg_mia",
        chat_id="chat-mia-1",
        conversation_id="conv_mia_1",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=MIA,
    )
    world.gateway.upsert_scheduled_target(
        scheduled_job_id="sched_mia_target_1",
        session_key=sched_session_key,
        conversation_id="conv_sched_mia_1",
        owner_canonical_user_id=MIA,
    )
    world.gateway.upsert_session(
        session_key=other_session_key,
        channel_name="telegram",
        user_id="tg_olive",
        chat_id="chat-olive-1",
        conversation_id="conv_olive_1",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=OLIVE,
    )

    expected_mia_refs = tuple(sorted({drefs.ref(chat_session_key), drefs.ref(sched_session_key)}))
    olive_ref = drefs.ref(other_session_key)

    # Simulated UA1_DLQ raw copies naming Mia/Olive ONLY by delivery_ref (no authority token or person_ref).
    dlq_copies = {
        "mia_result": json.dumps(
            {"protocol": PROTOCOL, "kind": "task.result", "body": {"task_id": "t1", "delivery_ref": drefs.ref(chat_session_key)}}
        ).encode(),
        "mia_question": json.dumps(
            {"protocol": PROTOCOL, "kind": "task.question", "body": {"question_id": "q1", "delivery_ref": drefs.ref(sched_session_key)}}
        ).encode(),
        "mia_notify": json.dumps(
            {"protocol": PROTOCOL, "kind": "person.notify", "body": {"notice_id": "n1", "recipient": {"type": "person", "delivery_ref": drefs.ref(chat_session_key)}}}
        ).encode(),
        "olive_result": json.dumps(
            {"protocol": PROTOCOL, "kind": "task.result", "body": {"task_id": "t2", "delivery_ref": olive_ref}}
        ).encode(),
    }

    calls: list[tuple[str, tuple[str, ...]]] = []
    fail_first = {"should_fail": True}

    class _FakeTeamData:
        def clear_refusal_state(self, person_id: str | None = None) -> None:
            _ = person_id

        async def delete_person_data(
            self, person_id: str, *, actor_person_id: str, delivery_refs: tuple[str, ...] = ()
        ) -> PersonTeamDataDeletionResult:
            calls.append((person_id, tuple(delivery_refs)))
            if fail_first["should_fail"]:
                fail_first["should_fail"] = False
                return PersonTeamDataDeletionResult(problem="team_services temporarily unavailable")
            deleted = 0
            kept = 0
            for name in list(dlq_copies):
                if raw_copy_names_person(dlq_copies[name], delivery_refs=delivery_refs):
                    del dlq_copies[name]
                    deleted += 1
                else:
                    kept += 1
            return PersonTeamDataDeletionResult(dlq_copies_deleted=deleted, dlq_copies_kept=kept)

    # Wire DeliveryRefs and FakeTeamData onto the real GatewayPersonDeparture + GatewayPersonLifecycle.
    world.lifecycle._records._delivery_refs = drefs  # type: ignore[attr-defined]
    world.lifecycle._team_data = _FakeTeamData()

    # 1. Run full _removed() path where forget() runs BEFORE _delete_team_data().
    reply1 = world.remove(ADAM, MIA)
    assert "team_services temporarily unavailable" in reply1
    # Mia's sessions and scheduled targets are now GONE from gateway state...
    assert world.gateway.list_person_session_keys(MIA) == ()
    # ...yet the first delete_person_data call received BOTH computed delivery_refs...
    assert calls == [(MIA, expected_mia_refs)]
    # ...and because the first send failed, the refs remain persisted in the gateway's own store!
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == expected_mia_refs
    assert set(dlq_copies) == {"mia_result", "mia_question", "mia_notify", "olive_result"}

    # 2. Retry /user remove mia after sessions are already gone: persisted refs are sent and delete Mia's copies!
    reply2 = world.remove(ADAM, MIA)
    assert "team_services temporarily unavailable" not in reply2
    assert calls == [(MIA, expected_mia_refs), (MIA, expected_mia_refs)]
    assert set(dlq_copies) == {"olive_result"}, "all three dr_-only copies for Mia deleted; Olive's kept"
    # Once team_services confirmed, pending departure refs are cleared from the gateway store.
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == ()

    # 3. Disabling Olive (without deleting sessions) also passes her computed delivery_ref.
    world.disable(OTTO, OLIVE)
    assert calls[-1] == (OLIVE, (olive_ref,))


def test_c08_disable_persists_delivery_refs_and_gateway_upkeep_retries(world: World) -> None:
    """C08: Disabling a person while team services fail persists delivery_refs independent of a hold row,
    and gateway upkeep retries and deletes dr_-only copies; re-enabling clears pending refs."""

    from assistant_gateway.application.person_lifecycle import (
        PersonTeamDataDeletionResult,
    )
    from custom_transport.protocol1.dead_letters import raw_copy_names_person
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    drefs = DeliveryRefs(TEAM, b"test-delivery-ref-secret-key-32b")
    olive_session = "telegram:chat-olive-disable"
    mia_session = "telegram:chat-mia-reenable"

    world.gateway.upsert_session(
        session_key=olive_session,
        channel_name="telegram",
        user_id="tg_olive",
        chat_id="chat-olive-disable",
        conversation_id="conv_olive_d",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=OLIVE,
    )
    world.gateway.upsert_session(
        session_key=mia_session,
        channel_name="telegram",
        user_id="tg_mia",
        chat_id="chat-mia-reenable",
        conversation_id="conv_mia_r",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=MIA,
    )
    olive_ref = drefs.ref(olive_session)
    mia_ref = drefs.ref(mia_session)

    dlq_copies = {
        "olive_notify": json.dumps(
            {
                "protocol": PROTOCOL,
                "kind": "person.notify",
                "body": {"notice_id": "n1", "recipient": {"type": "person", "delivery_ref": olive_ref}},
            }
        ).encode(),
        "mia_result": json.dumps(
            {"protocol": PROTOCOL, "kind": "task.result", "body": {"task_id": "t_m", "delivery_ref": mia_ref}}
        ).encode(),
    }

    available = {"ok": False}
    calls: list[tuple[str, str, tuple[str, ...]]] = []

    class _FakeTeamData:
        def clear_refusal_state(self, person_id: str | None = None) -> None:
            _ = person_id

        async def delete_person_data(
            self, person_id: str, *, actor_person_id: str, delivery_refs: tuple[str, ...] = ()
        ) -> PersonTeamDataDeletionResult:
            calls.append((person_id, actor_person_id, tuple(delivery_refs)))
            if not available["ok"]:
                return PersonTeamDataDeletionResult(problem="team_services temporarily unavailable")
            deleted = 0
            for name in list(dlq_copies):
                if raw_copy_names_person(dlq_copies[name], delivery_refs=delivery_refs):
                    del dlq_copies[name]
                    deleted += 1
            return PersonTeamDataDeletionResult(dlq_copies_deleted=deleted)

    world.lifecycle._records._delivery_refs = drefs  # type: ignore[attr-defined]
    world.lifecycle._team_data = _FakeTeamData()

    # Disable Olive while team services are down: no hold row exists, yet gateway persists her ref.
    reply_olive = world.disable(OTTO, OLIVE)
    assert "team_services temporarily unavailable" in reply_olive
    assert world.departures.hold_of(TEAM, OLIVE) is None
    assert world.gateway.get_pending_departure_refs(TEAM, OLIVE) == (olive_ref,)
    assert "olive_notify" in dlq_copies

    # Disable Mia while team services are down, then re-enable Mia before upkeep runs.
    world.disable(ADAM, MIA)
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == (mia_ref,)
    world.enable(ADAM, MIA)
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == ()

    # Team services recover: gateway startup/upkeep retry deletes Olive's dr_-only copy and clears her row;
    # Mia was re-enabled so Mia's copy stays untouched.
    available["ok"] = True
    cleared = asyncio.run(world.lifecycle.retry_pending_departure_refs())
    assert cleared == 1
    assert world.gateway.get_pending_departure_refs(TEAM, OLIVE) == ()
    assert set(dlq_copies) == {"mia_result"}
    assert calls[-1] == (OLIVE, OTTO, (olive_ref,))


def test_c08_remove_when_hold_raises_still_persists_delivery_refs(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """C08: If _hold raises during removal, delivery_refs are still persisted before forget() deletes sessions."""

    from assistant_gateway.application.person_lifecycle import (
        PersonTeamDataDeletionResult,
    )
    from custom_transport.protocol1.dead_letters import raw_copy_names_person
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    drefs = DeliveryRefs(TEAM, b"test-delivery-ref-secret-key-32b")
    mia_session = "telegram:chat-mia-hold-fail"
    world.gateway.upsert_session(
        session_key=mia_session,
        channel_name="telegram",
        user_id="tg_mia",
        chat_id="chat-mia-hold-fail",
        conversation_id="conv_mia_hf",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=MIA,
    )
    mia_ref = drefs.ref(mia_session)
    dlq_copies = {
        "mia_question": json.dumps(
            {"protocol": PROTOCOL, "kind": "task.question", "body": {"question_id": "q1", "delivery_ref": mia_ref}}
        ).encode(),
    }

    available = {"ok": False}

    class _FakeTeamData:
        def clear_refusal_state(self, person_id: str | None = None) -> None:
            _ = person_id

        async def delete_person_data(
            self, person_id: str, *, actor_person_id: str, delivery_refs: tuple[str, ...] = ()
        ) -> PersonTeamDataDeletionResult:
            if not available["ok"]:
                return PersonTeamDataDeletionResult(problem="team_services down")
            deleted = 0
            for name in list(dlq_copies):
                if raw_copy_names_person(dlq_copies[name], delivery_refs=delivery_refs):
                    del dlq_copies[name]
                    deleted += 1
            return PersonTeamDataDeletionResult(dlq_copies_deleted=deleted)

    world.lifecycle._records._delivery_refs = drefs  # type: ignore[attr-defined]
    world.lifecycle._team_data = _FakeTeamData()

    def _failing_hold(person_id: str, *, until: datetime) -> Any:
        raise RuntimeError("simulated hold write failure")

    monkeypatch.setattr(world.lifecycle._records, "hold", _failing_hold)

    reply1 = world.remove(ADAM, MIA)
    assert "could not be put on hold" in reply1
    assert "team_services down" in reply1
    assert world.departures.hold_of(TEAM, MIA) is None
    assert world.gateway.list_person_session_keys(MIA) == ()
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == (mia_ref,)

    # When team services recover, retrying deletes the dr_-only copy even though sessions and hold row are absent.
    available["ok"] = True
    cleared = asyncio.run(world.lifecycle.retry_pending_departure_refs())
    assert cleared == 1
    assert dlq_copies == {}
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == ()


def test_c09_delivery_refs_batched_past_schema_limit_and_missing_key_logged(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C09: GatewayTeamData batches >1,000 refs without dropping any, constant matches schema, and missing key logs error."""

    from assistant_gateway.person_departure import GatewayTeamData, _load_delivery_refs
    from custom_transport.protocol1.delivery_refs import MAX_DELIVERY_REFS_PER_REQUEST

    schema_path = Path(__file__).resolve().parents[1] / "contracts/messages/v1/schemas/bodies/team.delete_person_data.schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    assert MAX_DELIVERY_REFS_PER_REQUEST == schema["properties"]["delivery_refs"]["maxItems"]

    # 2,050 unique delivery_refs -> 3 batches (1000, 1000, 50), none dropped.
    refs = [f"dr_{i:043d}" for i in range(2050)]
    sent_batches: list[list[str]] = []

    class _FakeTeamCommands:
        def __init__(self, fail_on_call: int | None = None) -> None:
            self._fail_on_call = fail_on_call
            self._count = 0

        async def request(self, kind: str, body: dict[str, Any], *, person_id: str) -> dict[str, Any]:
            assert kind == "team.delete_person_data"
            self._count += 1
            batch = list(body.get("delivery_refs", []))
            sent_batches.append(batch)
            if self._fail_on_call == self._count:
                return {"outcome": "runtime_error", "message": "batch failed"}
            return {"outcome": "ok", "dlq_copies_deleted": len(batch), "dlq_copies_kept": 2}

    class _FakeRefs:
        def person_ref(self, person_id: str) -> str | None:
            return "pr_" + "1" * 22

    team_data = GatewayTeamData(team_commands=_FakeTeamCommands(), references=_FakeRefs())  # type: ignore[arg-type]
    result = asyncio.run(team_data.delete_person_data(MIA, actor_person_id=ADAM, delivery_refs=refs))
    assert result.problem is None
    assert [len(b) for b in sent_batches] == [1000, 1000, 50]
    assert [r for b in sent_batches for r in b] == refs
    assert result.dlq_copies_deleted == 2050

    # Partial failure on batch 2 returns a problem so pending refs stay for retry.
    sent_batches.clear()
    failing_data = GatewayTeamData(team_commands=_FakeTeamCommands(fail_on_call=2), references=_FakeRefs())  # type: ignore[arg-type]
    failed = asyncio.run(failing_data.delete_person_data(MIA, actor_person_id=ADAM, delivery_refs=refs))
    assert failed.problem is not None
    assert "batch failed" in failed.problem
    assert len(sent_batches) == 2

    # Missing delivery-ref key file logs an ERROR anomaly instead of silently returning None.
    class _FakeConfig:
        class layout:
            trust_delivery_ref_key_path = tmp_path / "missing-delivery-ref-key.json"

        class gateway:
            team_id = TEAM

    test_logger = logging.getLogger("test.c09.missing_key")
    with caplog.at_level(logging.ERROR, logger="test.c09.missing_key"):
        loaded = _load_delivery_refs(_FakeConfig(), test_logger)  # type: ignore[arg-type]
    assert loaded is None
    assert "event=person_departure_delivery_ref_key_missing" in caplog.text


def test_c10_demoted_actor_falls_back_to_active_admin_and_refusal_backs_off(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C10: Retry requires an active administrator, falls back when original actor is demoted, skips when
    no active administrator exists, and backs off on not_allowed refusals instead of retrying at full rate."""

    from assistant_gateway.application.person_lifecycle import (
        PersonTeamDataDeletionResult,
        PersonTeamDataRetryDisposition,
    )
    from custom_transport.protocol1.dead_letters import raw_copy_names_person
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    drefs = DeliveryRefs(TEAM, b"test-delivery-ref-secret-key-32b")
    olive_session = "telegram:chat-olive-c10"
    mia_session = "telegram:chat-mia-c10"
    world.gateway.upsert_session(
        session_key=olive_session,
        channel_name="telegram",
        user_id="tg_olive",
        chat_id="chat-olive-c10",
        conversation_id="conv_olive_c10",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=OLIVE,
    )
    world.gateway.upsert_session(
        session_key=mia_session,
        channel_name="telegram",
        user_id="tg_mia",
        chat_id="chat-mia-c10",
        conversation_id="conv_mia_c10",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=MIA,
    )
    olive_ref = drefs.ref(olive_session)
    mia_ref = drefs.ref(mia_session)
    dlq_copies = {
        "olive_notify": json.dumps(
            {"protocol": PROTOCOL, "kind": "person.notify", "body": {"notice_id": "n1", "recipient": {"type": "person", "delivery_ref": olive_ref}}}
        ).encode(),
    }

    mode = {"state": "down"}
    calls: list[tuple[str, str, tuple[str, ...]]] = []

    class _FakeTeamData:
        def clear_refusal_state(self, person_id: str | None = None) -> None:
            _ = person_id

        async def delete_person_data(
            self, person_id: str, *, actor_person_id: str, delivery_refs: tuple[str, ...] = ()
        ) -> PersonTeamDataDeletionResult:
            calls.append((person_id, actor_person_id, tuple(delivery_refs)))
            if mode["state"] == "down":
                return PersonTeamDataDeletionResult(problem="team_services unavailable")
            if mode["state"] == "refused":
                return PersonTeamDataDeletionResult(
                    problem="Only an administrator may delete a departed person's team data.",
                    retry_disposition=PersonTeamDataRetryDisposition.REFUSED_BACKOFF,
                )
            if mode["state"] == "unconfirmed":
                return PersonTeamDataDeletionResult(
                    problem="Their temporary blob storage and set-aside message copies could not be cleared yet (invalid_body).",
                    retry_disposition=PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
                )
            deleted = 0
            for name in list(dlq_copies):
                if raw_copy_names_person(dlq_copies[name], delivery_refs=delivery_refs):
                    del dlq_copies[name]
                    deleted += 1
            return PersonTeamDataDeletionResult(dlq_copies_deleted=deleted)

    world.lifecycle._records._delivery_refs = drefs  # type: ignore[attr-defined]
    world.lifecycle._team_data = _FakeTeamData()

    # 1. Admin ADAM disables MIA while team_services is down -> persisted with actor=ADAM.
    world.disable(ADAM, MIA)
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == (mia_ref,)

    # 2. ADAM is demoted to member (stays ACTIVE). Retry must NOT sign as ADAM; it falls back to active owner OLIVE.
    world.gateway.change_team_membership_role(canonical_user_id=ADAM, team_id=TEAM, role="member")
    mode["state"] = "ok"
    cleared = asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=100.0))
    assert cleared == 1
    assert calls[-1] == (MIA, OLIVE, (mia_ref,))
    assert world.gateway.get_pending_departure_refs(TEAM, MIA) == ()

    # 3. Owner OTTO disables OLIVE while down -> persisted. Then simulate no active administrator available.
    mode["state"] = "down"
    world.disable(OTTO, OLIVE)
    assert world.gateway.get_pending_departure_refs(TEAM, OLIVE) == (olive_ref,)
    calls.clear()
    monkeypatch.setattr(world.identity, "team_administrator", lambda preferred=None: None)
    with caplog.at_level(logging.ERROR):
        cleared_none = asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=200.0, refused_backoff_seconds=300.0))
    assert cleared_none == 0
    assert calls == [], "must not send when no active administrator qualifies"
    assert "event=person_delivery_refs_retry_no_administrator" in caplog.text

    # 4. When team_services returns a signed not_allowed refusal (REFUSED_BACKOFF), log ERROR and back off.
    monkeypatch.undo()
    world.lifecycle._departure_retry_backoff.clear()
    mode["state"] = "refused"
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=300.0, refused_backoff_seconds=300.0)) == 0
        # Immediate retry within backoff window is skipped (not hammered every 60s).
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=360.0, refused_backoff_seconds=300.0)) == 0
    assert len(calls) == 1
    refused_recs = [rec for rec in caplog.records if "event=person_delivery_refs_retry_refused" in rec.getMessage()]
    assert len(refused_recs) == 1 and refused_recs[0].levelno == logging.ERROR

    # 5. When an unsigned UA-Refused header arrives (UNCONFIRMED_BACKOFF), log WARNING unconfirmed and back off.
    world.lifecycle._departure_retry_backoff.clear()
    calls.clear()
    mode["state"] = "unconfirmed"
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=500.0, refused_backoff_seconds=300.0)) == 0
        # Immediate retry within backoff window is skipped (bounded retry, not every 60s).
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=560.0, refused_backoff_seconds=300.0)) == 0
    assert len(calls) == 1
    unconfirmed_recs = [
        rec for rec in caplog.records if "event=person_delivery_refs_retry_unconfirmed" in rec.getMessage()
    ]
    assert len(unconfirmed_recs) == 1 and unconfirmed_recs[0].levelno == logging.WARNING
    assert "event=person_delivery_refs_retry_refused" not in caplog.text

    # Once backoff expires, retry runs again and clears when accepted.
    mode["state"] = "ok"
    assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=801.0, refused_backoff_seconds=300.0)) == 1
    assert len(calls) == 2
    assert dlq_copies == {}
    assert world.gateway.get_pending_departure_refs(TEAM, OLIVE) == ()


def test_c10_retry_loop_survives_unexpected_exception_and_continues(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C10: A transient DB error in team_standing or the retry iteration does not kill run_pending_departure_refs_loop."""

    from assistant_gateway.application.person_lifecycle import PersonTeamDataDeletionResult
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    drefs = DeliveryRefs(TEAM, b"test-delivery-ref-secret-key-32b")
    olive_session = "telegram:chat-olive-loop"
    world.gateway.upsert_session(
        session_key=olive_session,
        channel_name="telegram",
        user_id="tg_olive",
        chat_id="chat-olive-loop",
        conversation_id="conv_olive_loop",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=OLIVE,
    )
    olive_ref = drefs.ref(olive_session)
    available = {"ok": False}

    class _FakeTeamData:
        def clear_refusal_state(self, person_id: str | None = None) -> None:
            _ = person_id

        async def delete_person_data(
            self, person_id: str, *, actor_person_id: str, delivery_refs: tuple[str, ...] = ()
        ) -> PersonTeamDataDeletionResult:
            if not available["ok"]:
                return PersonTeamDataDeletionResult(problem="down")
            return PersonTeamDataDeletionResult(dlq_copies_deleted=1)

    world.lifecycle._records._delivery_refs = drefs  # type: ignore[attr-defined]
    world.lifecycle._team_data = _FakeTeamData()
    world.disable(OTTO, OLIVE)
    assert world.gateway.get_pending_departure_refs(TEAM, OLIVE) == (olive_ref,)

    # Simulate: tick 1 raises out of retry_pending_departure_refs (e.g. unexpected outer error),
    # tick 2 raises inside team_standing (per-row DB error), tick 3 succeeds and clears the row.
    real_retry = world.lifecycle.retry_pending_departure_refs
    real_standing = world.identity.team_standing
    tick = {"n": 0}
    stop_event = asyncio.Event()

    async def flaky_retry(*args: Any, **kwargs: Any) -> int:
        tick["n"] += 1
        if tick["n"] == 1:
            raise RuntimeError("simulated outer loop db glitch")
        if tick["n"] == 3:
            available["ok"] = True
        cleared = await real_retry(*args, **kwargs)
        if cleared:
            stop_event.set()
        return cleared

    standing_calls = {"n": 0}

    def flaky_standing(person_id: str) -> Any:
        standing_calls["n"] += 1
        if standing_calls["n"] == 1:
            raise RuntimeError("simulated team_standing db glitch")
        return real_standing(person_id)

    monkeypatch.setattr(world.lifecycle, "retry_pending_departure_refs", flaky_retry)
    monkeypatch.setattr(world.identity, "team_standing", flaky_standing)

    async def run_loop() -> None:
        await asyncio.wait_for(
            world.lifecycle.run_pending_departure_refs_loop(
                stop_event,
                retry_interval_seconds=0.01,
                idle_interval_seconds=0.02,
            ),
            timeout=5.0,
        )

    with caplog.at_level(logging.ERROR):
        asyncio.run(run_loop())

    assert tick["n"] >= 3
    assert "event=person_delivery_refs_loop_error" in caplog.text
    assert "event=person_delivery_refs_retry_failed" in caplog.text
    assert world.gateway.get_pending_departure_refs(TEAM, OLIVE) == ()


def test_c13_gateway_team_data_maps_signed_refusals_unsigned_headers_and_transient_errors(
    world: World,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """C13 + C03 + C07 + C08: GatewayTeamData maps signed not_allowed replies to REFUSED_BACKOFF
    (ERROR), non-transient unsigned TeamCommandRefused headers (anything outside
    TRANSIENT_REFUSAL_CODES, e.g. invalid_body/not_allowed/wrong_sender/unsupported/unknown_key/
    bad_authority) to UNCONFIRMED_BACKOFF (WARNING, never refused), transient unsigned codes
    (handler_failed, revocations_not_current) and TeamServicesUnavailable to RETRY (WARNING), and
    person_lifecycle backs off on unsigned invalid_body without hammering every 60s."""

    from assistant_gateway.application.person_lifecycle import PersonTeamDataRetryDisposition
    from assistant_gateway.application.team_commands import TeamCommandRefused, TeamServicesUnavailable
    from assistant_gateway.person_departure import GatewayTeamData
    from custom_transport.protocol1.delivery_refs import DeliveryRefs

    class _FakeRefs:
        def person_ref(self, person_id: str) -> str:
            return f"person_ref_{person_id}"

    class _FakeTeamCommands:
        def __init__(self, behavior: Any) -> None:
            self._behavior = behavior
            self.calls = 0

        async def request(self, kind: str, payload: dict[str, Any], *, person_id: str) -> dict[str, Any]:
            assert kind == "team.delete_person_data"
            self.calls += 1
            if isinstance(self._behavior, BaseException):
                raise self._behavior
            return dict(self._behavior)

    cases: list[tuple[str, Any, PersonTeamDataRetryDisposition, int, str]] = [
        (
            "reply_not_allowed",
            {"outcome": "not_allowed", "message": "administrator required"},
            PersonTeamDataRetryDisposition.REFUSED_BACKOFF,
            logging.ERROR,
            "event=person_team_data_delete_refused",
        ),
        (
            "exc_not_allowed",
            TeamCommandRefused("team.delete_person_data", "not_allowed"),
            PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            logging.WARNING,
            "event=person_team_data_delete_unconfirmed",
        ),
        (
            "exc_invalid_body",
            TeamCommandRefused("team.delete_person_data", "invalid_body"),
            PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            logging.WARNING,
            "event=person_team_data_delete_unconfirmed",
        ),
        (
            "exc_wrong_sender",
            TeamCommandRefused("team.delete_person_data", "wrong_sender"),
            PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            logging.WARNING,
            "event=person_team_data_delete_unconfirmed",
        ),
        (
            "exc_unsupported",
            TeamCommandRefused("team.delete_person_data", "unsupported"),
            PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            logging.WARNING,
            "event=person_team_data_delete_unconfirmed",
        ),
        (
            "exc_unknown_key",
            TeamCommandRefused("team.delete_person_data", "unknown_key"),
            PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            logging.WARNING,
            "event=person_team_data_delete_unconfirmed",
        ),
        (
            "exc_bad_authority",
            TeamCommandRefused("team.delete_person_data", "bad_authority"),
            PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF,
            logging.WARNING,
            "event=person_team_data_delete_unconfirmed",
        ),
        (
            "exc_handler_failed",
            TeamCommandRefused("team.delete_person_data", "handler_failed"),
            PersonTeamDataRetryDisposition.RETRY,
            logging.WARNING,
            "event=person_team_data_delete_unavailable",
        ),
        (
            "exc_revocations_not_current",
            TeamCommandRefused("team.delete_person_data", "revocations_not_current"),
            PersonTeamDataRetryDisposition.RETRY,
            logging.WARNING,
            "event=person_team_data_delete_unavailable",
        ),
        (
            "exc_unavailable",
            TeamServicesUnavailable("no responders"),
            PersonTeamDataRetryDisposition.RETRY,
            logging.WARNING,
            "event=person_team_data_delete_unavailable",
        ),
    ]

    for label, behavior, expected_disposition, expected_level, expected_event in cases:
        caplog.clear()
        test_logger = logging.getLogger(f"test.c13.{label}")
        team_data = GatewayTeamData(
            team_commands=_FakeTeamCommands(behavior),  # type: ignore[arg-type]
            references=_FakeRefs(),  # type: ignore[arg-type]
            logger_=test_logger,
        )
        with caplog.at_level(logging.WARNING, logger=test_logger.name):
            result = asyncio.run(
                team_data.delete_person_data(
                    MIA,
                    actor_person_id=ADAM,
                    delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",),
                )
            )
        assert result.problem is not None, label
        assert result.retry_disposition is expected_disposition, label
        assert expected_event in caplog.text, (label, caplog.text)
        matching = [rec for rec in caplog.records if expected_event in rec.getMessage()]
        assert matching and matching[0].levelno == expected_level, (label, matching)

    # F1: Repeated non-transient unsigned refusals escalate to ERROR at refusal_alert_after (3),
    # and clear on a signed reply (ok or signed not_allowed).
    f1_logger = logging.getLogger("test.c13.f1_repeated")
    f1_cmds = _FakeTeamCommands(TeamCommandRefused("team.delete_person_data", "unknown_key"))
    f1_team_data = GatewayTeamData(
        team_commands=f1_cmds,  # type: ignore[arg-type]
        references=_FakeRefs(),  # type: ignore[arg-type]
        logger_=f1_logger,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=f1_logger.name):
        for expected_idx in (1, 2):
            res = asyncio.run(
                f1_team_data.delete_person_data(
                    MIA, actor_person_id=ADAM, delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)
                )
            )
            assert res.retry_disposition is PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF
            assert f"consecutive_refusals={expected_idx}" in caplog.text
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        res3 = asyncio.run(
            f1_team_data.delete_person_data(
                MIA, actor_person_id=ADAM, delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)
            )
        )
        assert res3.retry_disposition is PersonTeamDataRetryDisposition.UNCONFIRMED_BACKOFF
        err_recs = [
            r for r in caplog.records
            if r.levelno == logging.ERROR and "event=person_team_data_delete_repeated_refusal" in r.getMessage()
        ]
        assert len(err_recs) == 1
        assert "consecutive_refusals=3" in err_recs[0].getMessage()

    # Signed reply clears the unconfirmed counter so a future unsigned refusal starts back at WARNING.
    f1_cmds._behavior = {"outcome": "ok", "owners_removed": 0, "blobs_deleted": 0, "blobs_kept": 0, "dlq_copies_deleted": 0, "dlq_copies_kept": 0}
    ok_res = asyncio.run(
        f1_team_data.delete_person_data(
            MIA, actor_person_id=ADAM, delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)
        )
    )
    assert ok_res.problem is None
    f1_cmds._behavior = TeamCommandRefused("team.delete_person_data", "unknown_key")
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=f1_logger.name):
        asyncio.run(
            f1_team_data.delete_person_data(
                MIA, actor_person_id=ADAM, delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)
            )
        )
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert "event=person_team_data_delete_unconfirmed" in caplog.text
    assert "consecutive_refusals=1" in caplog.text

    # F2 + C15: Transient unsigned refusals stay on plain RETRY cadence and log ERROR once at
    # threshold (10), WARNING for 11..15, and ERROR again at 20 (periodic reminder every 10).
    f2_logger = logging.getLogger("test.c13.f2_transient")
    f2_cmds = _FakeTeamCommands(TeamCommandRefused("team.delete_person_data", "handler_failed"))
    f2_team_data = GatewayTeamData(
        team_commands=f2_cmds,  # type: ignore[arg-type]
        references=_FakeRefs(),  # type: ignore[arg-type]
        logger_=f2_logger,
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=f2_logger.name):
        for _ in range(15):
            res_t = asyncio.run(
                f2_team_data.delete_person_data(
                    MIA, actor_person_id=ADAM, delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)
                )
            )
            assert res_t.retry_disposition is PersonTeamDataRetryDisposition.RETRY
        t_errs = [
            r for r in caplog.records
            if r.levelno == logging.ERROR and "event=person_team_data_delete_repeated_transient_refusal" in r.getMessage()
        ]
        assert len(t_errs) == 1
        assert "consecutive_refusals=10" in t_errs[0].getMessage()
        t_warns = [
            r for r in caplog.records
            if r.levelno == logging.WARNING and "event=person_team_data_delete_unavailable" in r.getMessage()
        ]
        assert len(t_warns) == 14
        for _ in range(5):
            asyncio.run(
                f2_team_data.delete_person_data(
                    MIA, actor_person_id=ADAM, delivery_refs=("dr_aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",)
                )
            )
        t_errs = [
            r for r in caplog.records
            if r.levelno == logging.ERROR and "event=person_team_data_delete_repeated_transient_refusal" in r.getMessage()
        ]
        assert len(t_errs) == 2
        assert "consecutive_refusals=20" in t_errs[1].getMessage()

    # End-to-end through GatewayTeamData -> GatewayPersonLifecycle.retry_pending_departure_refs:
    # unsigned invalid_body warns below threshold, backs off, escalates to ERROR at threshold (3),
    # and clears on signed reply or person restoration.
    drefs = DeliveryRefs(TEAM, b"test-delivery-ref-secret-key-32b")
    mia_session = "telegram:chat-mia-c13-e2e"
    world.gateway.upsert_session(
        session_key=mia_session,
        channel_name="telegram",
        user_id="tg_mia_c13",
        chat_id="chat-mia-c13-e2e",
        conversation_id="conv_mia_c13",
        last_task_id=None,
        manager_agent_id=LEAD,
        owner_canonical_user_id=MIA,
    )
    world.lifecycle._records._delivery_refs = drefs  # type: ignore[attr-defined]
    fake_cmds = _FakeTeamCommands(TeamCommandRefused("team.delete_person_data", "invalid_body"))
    world.lifecycle._team_data = GatewayTeamData(
        team_commands=fake_cmds,  # type: ignore[arg-type]
        references=_FakeRefs(),  # type: ignore[arg-type]
    )
    # Call 1 (during disable): consecutive_refusals=1 -> WARNING.
    world.disable(ADAM, MIA)
    fake_cmds.calls = 0
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # Call 2 (retry 1): consecutive_refusals=2 -> WARNING + backoff (300s).
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1000.0, refused_backoff_seconds=300.0)) == 0
        # Inside backoff window: skipped (not retried at 60s).
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1060.0, refused_backoff_seconds=300.0)) == 0
    assert fake_cmds.calls == 1
    assert "event=person_team_data_delete_unconfirmed" in caplog.text
    assert "event=person_delivery_refs_retry_unconfirmed" in caplog.text
    assert "event=person_team_data_delete_refused" not in caplog.text
    assert "event=person_delivery_refs_retry_refused" not in caplog.text
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]

    # Call 3 (retry 2 after 300s backoff): consecutive_refusals=3 -> single ERROR alert from
    # GatewayTeamData while lifecycle logs its backoff at WARNING (C16).
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1301.0, refused_backoff_seconds=300.0)) == 0
    assert fake_cmds.calls == 2
    err_recs = [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(err_recs) == 1
    assert "event=person_team_data_delete_repeated_refusal" in err_recs[0].getMessage()
    assert any(
        r.levelno == logging.WARNING and "event=person_delivery_refs_retry_unconfirmed" in r.getMessage()
        for r in caplog.records
    )

    # C16: If another gateway process confirms all pending rows so retry_pending_departure_refs
    # sees no pending rows, GatewayTeamData's refusal counters clear too.
    saved_refs = world.gateway.get_pending_departure_refs(TEAM, MIA)
    assert saved_refs
    world.gateway.clear_pending_departure_refs(TEAM, MIA)
    assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1400.0, refused_backoff_seconds=300.0)) == 0
    assert MIA not in world.lifecycle._team_data._unsigned_refusal_counts  # type: ignore[union-attr]
    assert MIA not in world.lifecycle._departure_retry_backoff
    # Re-seed pending refs and drive back up to 3 so we can verify signed reply & restoration resets.
    world.gateway.record_pending_departure_refs(TEAM, MIA, saved_refs, actor_person_id=ADAM)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        # First refusal after clear starts back at WARNING (consecutive_refusals=1), not ERROR.
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1500.0, refused_backoff_seconds=300.0)) == 0
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert "consecutive_refusals=1" in caplog.text

    # After 300s backoff expires, a signed not_allowed reply backs off, logs ERROR refused events, and clears GatewayTeamData's counter.
    fake_cmds._behavior = {"outcome": "not_allowed", "message": "administrator required"}
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1801.0, refused_backoff_seconds=300.0)) == 0
        assert asyncio.run(world.lifecycle.retry_pending_departure_refs(now_monotonic=1900.0, refused_backoff_seconds=300.0)) == 0
    assert fake_cmds.calls == 4
    assert "event=person_team_data_delete_refused" in caplog.text
    assert "event=person_delivery_refs_retry_refused" in caplog.text
    assert MIA not in world.lifecycle._team_data._unsigned_refusal_counts  # type: ignore[union-attr]

    # Restoring the person clears pending refs, lifecycle backoff, and GatewayTeamData's refusal counter.
    fake_cmds._behavior = TeamCommandRefused("team.delete_person_data", "invalid_body")
    asyncio.run(
        world.lifecycle.set_enabled(
            actor=world.actor(ADAM),
            target=MIA,
            enabled=True,
            channel_name="telegram",
            chat_scope="chat",
        )
    )
    assert MIA not in world.lifecycle._departure_retry_backoff
    assert MIA not in world.lifecycle._team_data._unsigned_refusal_counts  # type: ignore[union-attr]


def test_f18_pending_departure_refs_concurrent_record_and_exact_ref_clear(tmp_path: Path) -> None:
    """F18 / CON-4: concurrent record_pending_departure_refs loses zero refs, and confirming old refs keeps concurrently recorded new refs."""
    import threading
    from assistant_gateway.store import GatewayStateStore

    store = GatewayStateStore(str(tmp_path / "f18_refs.db"))
    barrier = threading.Barrier(2)
    errors: list[Exception] = []

    def _writer(ref_prefix: str) -> None:
        barrier.wait(timeout=10)
        try:
            for i in range(15):
                store.record_pending_departure_refs(
                    TEAM,
                    MIA,
                    (f"{ref_prefix}_{i}",),
                    actor_person_id=ADAM,
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    t1 = threading.Thread(target=_writer, args=("dr_t1",))
    t2 = threading.Thread(target=_writer, args=("dr_t2",))
    t1.start()
    t2.start()
    t1.join(timeout=30)
    t2.join(timeout=30)
    assert errors == []
    stored = set(store.get_pending_departure_refs(TEAM, MIA))
    expected = {f"dr_t1_{i}" for i in range(15)} | {f"dr_t2_{i}" for i in range(15)}
    assert stored == expected

    # Confirming only the t1 batch must preserve all concurrently added t2 refs.
    remaining = store.clear_pending_departure_refs(
        TEAM,
        MIA,
        deleted_refs=tuple(f"dr_t1_{i}" for i in range(15)),
    )
    assert set(remaining) == {f"dr_t2_{i}" for i in range(15)}
    assert set(store.get_pending_departure_refs(TEAM, MIA)) == {f"dr_t2_{i}" for i in range(15)}

    # Confirming the remaining t2 batch deletes the row cleanly.
    assert store.clear_pending_departure_refs(
        TEAM,
        MIA,
        deleted_refs=tuple(f"dr_t2_{i}" for i in range(15)),
    ) == ()
    assert store.get_pending_departure_refs(TEAM, MIA) == ()


def test_f19_departure_collects_request_question_session_keys_and_refuses_forget_without_key(
    world: World, tmp_path: Path
) -> None:
    """F19 / DI-6: list_person_session_keys includes gateway_requests & gateway_questions, and forget() refuses to delete sessions when delivery-ref.key.json is unavailable."""
    from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
    from ua_kernel.instance_layout import InstanceLayout

    _give_work(world, MIA)
    # Record a request and a question under distinct historical session keys whose gateway_sessions rows no longer exist.
    world.gateway.record_request(
        correlation_id="corr_f19_req",
        session_key="web:mia:hist_req",
        request_kind="interactive",
        request_text="historical request",
        conversation_id="conv_f19_req",
        followup_to_task_id=None,
        owner_canonical_user_id=MIA,
    )
    world.gateway.add_pending_query(
        session_key="web:mia:hist_q",
        correlation_id="corr_f19_q",
        task_query_id="q_f19_1",
        parent_task_id="task_f19_1",
        conversation_id="conv_f19_q",
        query_text="historical question",
        owner_canonical_user_id=MIA,
    )
    keys = set(world.gateway.list_person_session_keys(MIA))
    assert "web:mia:hist_req" in keys
    assert "web:mia:hist_q" in keys

    # Construct GatewayPersonDeparture pointing at a layout with NO delivery-ref.key.json.
    missing_key_layout = InstanceLayout(tmp_path / "missing_key_inst")
    records_no_key = GatewayPersonDeparture(
        state_store=world.gateway,
        access=lambda: world.access,
        requests=lambda: None,  # type: ignore[arg-type,return-value]
        departures=lambda: world.departures,
        layout=missing_key_layout,
        team_id=TEAM,
        clock=world.clock,
        delivery_refs=None,
    )
    with pytest.raises(RuntimeError, match="delivery-ref.key.json is unavailable"):
        records_no_key.forget(MIA, actor_id=ADAM)
    # Sessions must still be intact!
    assert "web:mia:hist_req" in set(world.gateway.list_person_session_keys(MIA))
    assert "web:mia:hist_q" in set(world.gateway.list_person_session_keys(MIA))

    # Once delivery-ref.key.json is restored on disk, forget() lazily loads it, persists all delivery_refs, and deletes sessions.
    ensure_delivery_ref_key(missing_key_layout)
    restored_key = DeliveryRefs.load(missing_key_layout, TEAM)
    expected_refs = {restored_key.ref(sk) for sk in keys}
    forgotten = records_no_key.forget(MIA, actor_id=ADAM)
    assert expected_refs.issubset(set(forgotten.delivery_refs))
    assert expected_refs.issubset(set(world.gateway.get_pending_departure_refs(TEAM, MIA)))
    assert world.gateway.list_person_session_keys(MIA) == ()


@pytest.mark.live
@pytest.mark.postgres
def test_f18_pending_departure_refs_concurrent_record_and_exact_clear_postgres() -> None:
    """F18 / CON-4 on real PostgreSQL: concurrent record_pending_departure_refs loses zero refs and exact-ref clear keeps concurrent additions."""
    import os
    import threading
    from uuid import uuid4
    from psycopg.conninfo import make_conninfo
    from storage.config import resolve_storage_settings
    from storage.gateway_state_repository import create_gateway_state_repository
    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN required")
    schema = f"f18_refs_{uuid4().hex[:12]}"
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        settings = resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
        repo = create_gateway_state_repository(settings)
        barrier = threading.Barrier(2)
        errors: list[Exception] = []

        def _writer(prefix: str) -> None:
            barrier.wait(timeout=15)
            try:
                for i in range(10):
                    repo.record_pending_departure_refs(TEAM, MIA, (f"{prefix}_{i}",), actor_person_id=ADAM)
            except Exception as exc:  # noqa: BLE001
                errors.append(exc)

        t1 = threading.Thread(target=_writer, args=("dr_pg_a",))
        t2 = threading.Thread(target=_writer, args=("dr_pg_b",))
        t1.start()
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)
        assert errors == []
        expected_a = {f"dr_pg_a_{i}" for i in range(10)}
        expected_b = {f"dr_pg_b_{i}" for i in range(10)}
        assert set(repo.get_pending_departure_refs(TEAM, MIA)) == expected_a | expected_b
        remaining = repo.clear_pending_departure_refs(TEAM, MIA, deleted_refs=tuple(expected_a))
        assert set(remaining) == expected_b
        assert set(repo.get_pending_departure_refs(TEAM, MIA)) == expected_b
        assert repo.clear_pending_departure_refs(TEAM, MIA, deleted_refs=tuple(expected_b)) == ()
        assert repo.get_pending_departure_refs(TEAM, MIA) == ()
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_restore_during_nats_reconnect_reports_unconfirmed_and_sweep_restores_held_records(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """F1: restoring a person while NATS is reconnecting warns the admin and the next sweep restores held records."""

    from assistant_gateway.application.ports import GatewayMessageServerReconnecting

    _give_work(world, MIA)
    world.remove(ADAM, MIA)
    assert world.departures.held_row_count(TEAM, MIA) > 0

    async def _refuse(*_args: Any, **_kwargs: Any) -> Any:
        raise GatewayMessageServerReconnecting()

    monkeypatch.setattr(world.manager, "set_standing", _refuse)
    world.clock.now = START + timedelta(days=3)

    reply = world.restore(ADAM, MIA)

    assert reply.startswith("Added Mia (mia) back to the team as a member.")
    assert "Restored their folder." in reply
    assert "not back yet" in reply
    assert "next startup or periodic upkeep sweep" in reply
    assert world.access.team_person(TEAM, MIA).standing is PersonStanding.ACTIVE
    hold = world.departures.hold_of(TEAM, MIA)
    assert hold is not None and hold.restored_at is not None and hold.purged_at is None
    assert world.departures.held_row_count(TEAM, MIA) > 0

    sweep = world.run(settle_departed_people_with_deps(world.departure_deps))

    assert sweep.problems == []
    assert world.departures.held_row_count(TEAM, MIA) == 0
    assert _usermem(world, MIA)
    assert world.conversations.get_thread(f"conv_{MIA}") is not None
    knowledge = _knowledge(world)
    assert [hit.page.reference() for hit in knowledge.search(_knowledge_actor(MIA), query="green tea")] == ["personal/tea"]
    # Repeat sweep is a clean no-op once the held rows are back.
    second = world.run(settle_departed_people_with_deps(world.departure_deps))
    assert second.problems == []


@pytest.mark.postgres
def test_item3_pg_advisory_lease_held_detects_terminated_closed_and_unlocked_backend_postgres(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Item 3 / C05 on real PostgreSQL: is_pg_advisory_lease_held verifies pg_locks (positive & negative keys),
    keeps the lock connection idle, and returns False on pg_terminate_backend, close(), or unlock."""

    import logging
    import os
    from uuid import uuid4
    from psycopg.conninfo import make_conninfo
    from storage.config import resolve_storage_settings
    from storage.db_locks import (
        acquire_pg_advisory_lease,
        is_pg_advisory_lease_held,
        pg_advisory_key,
        release_pg_advisory_lease,
    )
    from storage.person_departure_repository import PersonDepartureRepository
    from storage.postgres_connection import connect_postgres

    dsn = os.environ.get("LIVE_TEST_POSTGRES_DSN", "").strip()
    if not dsn:
        pytest.skip("LIVE_TEST_POSTGRES_DSN required")

    # Find one positive and one negative signed int64 advisory key so both MSB=0 and MSB=1 are verified.
    pos_key_name = next(f"pos_{i}" for i in range(200) if pg_advisory_key("item3", f"pos_{i}") > 0)
    neg_key_name = next(f"neg_{i}" for i in range(200) if pg_advisory_key("item3", f"neg_{i}") < 0)

    test_logger = logging.getLogger("test.item3.pg_locks")

    # 1. Positive and negative keys both report held=True and keep connection state == 'idle'.
    for key_name in (pos_key_name, neg_key_name):
        lease = acquire_pg_advisory_lease(
            lambda: connect_postgres(dsn),
            namespace="item3",
            lock_key=key_name,
            owner_prefix="item3",
            timeout_seconds=2.0,
            timeout_exc_cls=TimeoutError,
            timeout_message="timeout",
        )
        try:
            assert lease.conn.closed is False
            assert is_pg_advisory_lease_held(lease, logger=test_logger) is True
            pid_row = lease.conn.execute("SELECT pg_backend_pid()").fetchone()
            lease.conn.commit()
            assert pid_row is not None
            backend_pid = int(pid_row[0])
            with connect_postgres(dsn) as observer:
                state_row = observer.execute(
                    "SELECT state FROM pg_stat_activity WHERE pid = %s",
                    (backend_pid,),
                ).fetchone()
            assert state_row is not None and state_row[0] == "idle"
        finally:
            release_pg_advisory_lease(lease, logger=test_logger, event_name="test_item3_release")
        assert is_pg_advisory_lease_held(lease, logger=test_logger) is False

    # 2. Explicit unlock on the same connection causes pg_locks check to return False.
    unlock_lease = acquire_pg_advisory_lease(
        lambda: connect_postgres(dsn),
        namespace="item3",
        lock_key=f"unlock_{uuid4().hex[:8]}",
        owner_prefix="item3",
        timeout_seconds=2.0,
        timeout_exc_cls=TimeoutError,
        timeout_message="timeout",
    )
    try:
        assert is_pg_advisory_lease_held(unlock_lease, logger=test_logger) is True
        unlock_lease.conn.execute("SELECT pg_advisory_unlock(%s)", (unlock_lease.advisory_key,))
        unlock_lease.conn.commit()
        assert is_pg_advisory_lease_held(unlock_lease, logger=test_logger) is False
    finally:
        release_pg_advisory_lease(unlock_lease, logger=test_logger, event_name="test_item3_unlock")

    # 3. Client-side close() flips PostgresConnection.closed to True and returns False.
    close_lease = acquire_pg_advisory_lease(
        lambda: connect_postgres(dsn),
        namespace="item3",
        lock_key=f"close_{uuid4().hex[:8]}",
        owner_prefix="item3",
        timeout_seconds=2.0,
        timeout_exc_cls=TimeoutError,
        timeout_message="timeout",
    )
    try:
        assert is_pg_advisory_lease_held(close_lease, logger=test_logger) is True
        close_lease.conn.close()
        assert close_lease.conn.closed is True
        assert is_pg_advisory_lease_held(close_lease, logger=test_logger) is False
    finally:
        release_pg_advisory_lease(close_lease, logger=test_logger, event_name="test_item3_close")

    # 4. Server-side pg_terminate_backend on a real PersonDepartureRepository lock returns False and logs warning (C05).
    schema = f"item3_lock_{uuid4().hex[:12]}"
    with connect_postgres(dsn) as conn:
        conn.execute(f"CREATE SCHEMA {schema}")
    try:
        settings = resolve_storage_settings(
            {"backend": "postgres", "postgres": {"dsn": make_conninfo(dsn, options=f"-csearch_path={schema}")}}
        )
        dep_repo = PersonDepartureRepository(settings)
        with dep_repo.person_departure_lock(TEAM, MIA) as lease:
            assert dep_repo.is_person_departure_lease_held(lease) is True
            assert lease._pg_lease is not None
            pid_row = lease._pg_lease.conn.execute("SELECT pg_backend_pid()").fetchone()
            lease._pg_lease.conn.commit()
            assert pid_row is not None
            lock_pid = int(pid_row[0])
            with connect_postgres(dsn) as killer:
                killer.execute("SELECT pg_terminate_backend(%s)", (lock_pid,))
                killer.commit()
            with caplog.at_level(logging.WARNING, logger="storage.db_locks"):
                assert dep_repo.is_person_departure_lease_held(lease) is False
            assert "event=pg_advisory_lease_check_failed" in caplog.text
            assert lease.lock_key in caplog.text
    finally:
        with connect_postgres(dsn) as conn:
            conn.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")


def test_item4_restore_type_error_inside_identity_rolls_back_without_retrying_without_callback(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 4 / C01: TypeError raised inside identity.restore_user rolls the held folder back,
    leaves restored_at unset and person REMOVED, and never retries restore() without callback."""

    _give_work(world, MIA)
    world.remove(ADAM, MIA)
    held_dir = world.layout.held_people_dir / person_folder_name(MIA)
    assert held_dir.is_dir() and not world.layout.person_dir(MIA).exists()

    restore_calls: list[bool] = []
    orig_records_restore = world.lifecycle._records.restore

    def _spy_restore(person_id: str, *, on_folder_restored: Any = None) -> Any:
        restore_calls.append(on_folder_restored is not None)
        return orig_records_restore(person_id, on_folder_restored=on_folder_restored)

    def _boom_restore_user(**_kwargs: Any) -> Any:
        raise TypeError("simulated bug inside identity.restore_user")

    monkeypatch.setattr(world.lifecycle._records, "restore", _spy_restore)
    monkeypatch.setattr(world.identity, "restore_user", _boom_restore_user)

    reply = world.restore(ADAM, MIA)

    assert "Nothing was restored; Mia is still removed." in reply
    # restore() was called ONCE with the callback and NEVER retried without it.
    assert restore_calls == [True]
    # Folder rolled back to held_people, restored_at remains None, standing remains REMOVED.
    assert held_dir.is_dir() and not world.layout.person_dir(MIA).exists()
    hold = world.departures.hold_of(TEAM, MIA)
    assert hold is not None and hold.restored_at is None
    assert world.access.team_person(TEAM, MIA).standing is PersonStanding.REMOVED


def test_c01_confirm_delivery_refs_type_error_does_not_clear_unconfirmed_refs(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """C01: TypeError raised inside confirm_delivery_refs_deleted(deleted_refs=['r1']) must NOT
    retry with deleted_refs=None and wipe unconfirmed ref 'r2'."""

    world.gateway.record_pending_departure_refs(TEAM, MIA, ("r1", "r2"), actor_person_id=ADAM)
    assert set(world.gateway.get_pending_departure_refs(TEAM, MIA)) == {"r1", "r2"}

    calls: list[Any] = []
    orig_confirm = world.lifecycle._records.confirm_delivery_refs_deleted

    def _flaky_confirm(person_id: str, *, deleted_refs: Any = None) -> tuple[str, ...]:
        calls.append(tuple(deleted_refs) if deleted_refs is not None else None)
        if deleted_refs is not None:
            raise TypeError("simulated TypeError inside store with partial deleted_refs")
        return orig_confirm(person_id, deleted_refs=deleted_refs)

    monkeypatch.setattr(world.lifecycle._records, "confirm_delivery_refs_deleted", _flaky_confirm)

    world.lifecycle._confirm_delivery_refs_deleted(MIA, deleted_refs=("r1",))

    # Must NOT fall back to deleted_refs=None!
    assert calls == [("r1",)]
    assert set(world.gateway.get_pending_departure_refs(TEAM, MIA)) == {"r1", "r2"}


def test_item7_person_lifecycle_replies_name_team_services_not_manager(world: World) -> None:
    """Item 7: removal summary and error replies refer to 'team services', never 'manager'."""

    from assistant_gateway.application.person_lifecycle import _Reply

    _give_work(world, MIA)
    reply = world.remove(ADAM, MIA)

    assert "Deleted by team services:" in reply
    assert "Deleted by the manager:" not in reply

    err_reply = _Reply(problems=["Something failed."]).text()
    assert "see the gateway and team services logs" in err_reply
    assert "manager logs" not in err_reply
