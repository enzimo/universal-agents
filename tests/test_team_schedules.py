"""People's schedule commands at the team services (team_services.schedules), and through the gateway.

Real SQLite stores (and PostgreSQL with ``LIVE_TEST_POSTGRES_DSN``); frames are stand-ins with the contract's retry keys
(tests/team_services_support.py), and every body and reply is checked against the
contract's models. tests/test_live_team_memory.py covers signing and verifying over NATS.

The person comes only from the command token's reference and sees and changes only the
schedules they own; a chat's list names the chat by its delivery reference; a change names
the version the person listed and is checked with the store's permit in its write
transaction; a system schedule changes only for people the access rule allows; a retried
change gets its stored reply and is carried out once.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator
from uuid import uuid4

import pytest

from access_control.people_directory import PeopleDirectory
from assistant_gateway.application.commands.context import GatewayActorContext
from assistant_gateway.application.commands.manager_control import ManagerControlCommandRequest
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.identity_service import GatewayIdentityService, GatewayIdentitySettings
from assistant_gateway.application.manager_control_command_service import (
    SCHEDULE_CONTROL_UNVERIFIED_TEXT,
    GatewayManagerControlCommandService,
)
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestContextSettings,
    GatewayRequestRoute,
)
from assistant_gateway.application.route_context import GatewayRouteContextV1
from assistant_gateway.application.runtime_application import (
    GatewayRuntimeApplication,
    GatewayRuntimeApplicationSettings,
)
from assistant_gateway.application.schedule_management import (
    GatewayScheduleApplication,
    GatewayScheduleSettings,
    ScheduleControlRefused,
)
from assistant_gateway.application.session_service import GatewaySessionRoute, GatewaySessionService
from assistant_gateway.application.team_commands import GatewayTeamCommandService
from assistant_gateway.application.website_application import WebScheduleControlRequestV1
from assistant_gateway.application.website_services import WebsiteOperationsApplication
from assistant_gateway.domain.sessions import SessionRecord
from assistant_gateway.runtime_ports import (
    MembershipRoleIdentityAuthorizer,
    OwnershipPrivateResourceAuthorizer,
    UuidGatewayIdGenerator,
)
from assistant_gateway.store import GatewayStateStore
from assistant_gateway.team_services_client import AccessStorePersonReferences
from custom_agents.person_schedule_controls import apply_person_schedule_change
from custom_agents.schedule_store import ScheduleStore, schedule_record_digest
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.routing_v1 import GatewayContext, MessageMeta
from custom_messages.contracts.schedule_v1 import ScheduledMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.enums import MessageMetaType, ScheduleManagementClass, SystemScheduleKind
from custom_transport.protocol1.delivery_refs import DeliveryRefs, ensure_delivery_ref_key
from runtime_settings.instance_layout import InstanceLayout
from team_services.people import CommandPerson
from team_services.schedules import ScheduleOperations
from tests.people_directory_support import access_store_at
from tests.team_services_support import checked_reply, stand_in_frame
from tests.test_message_contract import body_schema_file, validator
from tests.test_pinned_memory_stale_edits import BACKENDS
from tests.test_pinned_memory_stale_edits import _storage as backend_storage

TEAM = "team_schedules"
PEOPLE = {"ada": ("member",), "bo": ("member",), "olu": ("admin",)}
LATER = "2030-01-01T00:00:00.000Z"


def reference_of(person: str) -> str:
    return f"p-{person:_<22}"[:24]


class _Ids:
    def new_correlation_id(self) -> str:
        return f"cmd-{uuid4().hex}"


class _InProcess:
    """The gateway's team services port, answered by the schedule handlers in process."""

    def __init__(self, operations: ScheduleOperations) -> None:
        self.operations = operations
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    async def command(self, kind: str, body: dict, *, person_ref: str, request_id: str) -> dict:
        self.calls.append((kind, person_ref, dict(body)))
        return checked_reply(kind, self.operations.answer(
            stand_in_frame(TEAM, kind, body, person_ref=person_ref, request_id=request_id)))


class Team:
    def __init__(self, tmp_path: Path, storage: Any) -> None:
        self.access = access_store_at(tmp_path)
        now = datetime.now(timezone.utc)
        for person, roles in PEOPLE.items():
            self.access.record_person(TeamPersonV1(team_id=TEAM, person_id=person, person_ref=reference_of(person),
                                                   standing=PersonStanding.ACTIVE, roles=roles, changed_at_utc=now))
        self.store = ScheduleStore(storage_settings=storage)
        self.refs = DeliveryRefs(TEAM, b"k" * 32)
        # Administrators may change system schedules (the real rule: test_gateway_system_schedule_controls).
        self.may_change_system: Callable[[CommandPerson], bool] = lambda person: "admin" in person.roles
        self.operations = ScheduleOperations(self.store, PeopleDirectory(self.access, TEAM), self.refs,
                                             lambda person: self.may_change_system(person), lambda: datetime.now(timezone.utc),
                                             logging.getLogger("test.team_schedules"))

    def add(self, schedule_id: str, owner: str, *, session_key: str = "session_ada_a", system: bool = False) -> ScheduledMessage:
        self.store.add(ScheduledMessage(
            schedule_id=schedule_id,
            schedule_name=f"heartbeat:{schedule_id}" if system else f"name of {schedule_id}",
            management_class=ScheduleManagementClass.SYSTEM if system else ScheduleManagementClass.USER,
            system_schedule_kind=SystemScheduleKind.HEARTBEAT_LAUNCHER if system else None,
            claim_team_id=TEAM,
            payload=Task(task_type=MessageMetaType.REQUEST, problem_statement=f"Check   the\nfeed for {schedule_id}"),
            payload_meta=MessageMeta(gateway_context=GatewayContext(canonical_user_id=owner, session_key=session_key)),
            interval_ms=60_000,
        ))
        schedule = self.store.get_scheduled_message(schedule_id)
        assert schedule is not None
        return schedule

    def version(self, schedule_id: str) -> str:
        schedule = self.store.get_scheduled_message(schedule_id)
        assert schedule is not None
        return schedule_record_digest(schedule)

    def ask(self, kind: str, body: dict, *, person: str = "ada", request_id: str = "cmd-1") -> dict:
        frame = stand_in_frame(TEAM, kind, {"request_id": request_id, **body}, person_ref=reference_of(person),
                               request_id=request_id)
        return checked_reply(kind, self.operations.answer(frame))

    def listed(self, *, person: str = "ada", request_id: str = "cmd-list", **body: Any) -> dict:
        return self.ask("schedules.list", {"offset": 0, "limit": 50, **body}, person=person, request_id=request_id)


@pytest.fixture(params=BACKENDS)
def team(request, tmp_path: Path) -> Iterator[Team]:
    """On SQLite, and on PostgreSQL with ``LIVE_TEST_POSTGRES_DSN`` (its own schema per test)."""

    with backend_storage(request.param, tmp_path) as storage:
        yield Team(tmp_path, storage)


def test_a_person_lists_their_own_schedules_and_a_chat_only_its_own(team: Team) -> None:
    team.add("sched_a", "ada", session_key="session_ada_a")
    team.add("sched_b", "ada", session_key="session_ada_b")
    team.add("sched_bo", "bo", session_key="session_bo")

    everything = team.listed()
    chat_a = team.listed(delivery_ref=team.refs.ref("session_ada_a"), request_id="cmd-chat")
    bos_chat = team.listed(delivery_ref=team.refs.ref("session_bo"), request_id="cmd-other")
    first_page = team.listed(limit=1, request_id="cmd-page")

    assert [row["schedule_id"] for row in everything["schedules"]] == ["sched_a", "sched_b"]
    assert everything["total"] == 2 and "next_offset" not in everything
    row = everything["schedules"][0]
    assert row["timing"] == {"kind": "interval", "interval_ms": 60_000}
    assert (row["name"], row["instruction_preview"]) == ("name of sched_a", "Check the feed for sched_a")
    assert row["seen_version"] == team.version("sched_a")
    assert [row["schedule_id"] for row in chat_a["schedules"]] == ["sched_a"]
    # Another person's chat lists nothing of theirs for Ada.
    assert bos_chat == {"outcome": "ok", "schedules": [], "total": 0}
    assert (len(first_page["schedules"]), first_page["next_offset"]) == (1, 1)


def test_listed_rows_name_their_action_and_every_reply_meets_the_contracts_schema(team: Team) -> None:
    """Each schedules.list row says what a run does (``action``, required by the contract); every stored
    schedule runs a task. The list and change replies pass the contract's JSON Schemas as well as its models."""

    team.add("sched_a", "ada")
    team.add("hb_sched_team", "ada", system=True)

    listed = team.listed()
    paused = team.ask("schedules.pause", {"schedule_id": "sched_a", "seen_version": team.version("sched_a"),
                                          "paused_until": LATER}, request_id="cmd-2")
    stale = team.ask("schedules.resume", {"schedule_id": "sched_a", "seen_version": "b" * 64}, request_id="cmd-3")
    refused = team.ask("schedules.remove", {"schedule_id": "hb_sched_team", "seen_version": team.version("hb_sched_team")},
                       request_id="cmd-4")
    missing = team.ask("schedules.disable", {"schedule_id": "sched_none", "seen_version": "b" * 64}, request_id="cmd-5")

    assert [(row["schedule_id"], row["action"]) for row in listed["schedules"]] == [
        ("hb_sched_team", {"type": "task"}), ("sched_a", {"type": "task"})]
    replies = {"schedules.list": [listed], "schedules.pause": [paused], "schedules.resume": [stale],
               "schedules.remove": [refused], "schedules.disable": [missing]}
    for kind, bodies in replies.items():
        for body in bodies:
            validator(body_schema_file(f"{kind}.reply")).validate(body)
    assert [paused["outcome"], stale["outcome"], refused["outcome"], missing["outcome"]] == [
        "ok", "changed_since_read", "not_allowed", "not_found"]


def test_a_person_the_team_does_not_know_gets_nothing(team: Team) -> None:
    team.add("sched_a", "ada")
    frame = stand_in_frame(TEAM, "schedules.list", {"request_id": "cmd-x", "offset": 0, "limit": 50},
                           person_ref="p-Nobody_______________x", request_id="cmd-x")

    reply = checked_reply("schedules.list", team.operations.answer(frame))

    assert reply["outcome"] == "not_allowed"


def test_another_persons_schedule_is_not_found_and_unchanged(team: Team) -> None:
    team.add("sched_bo", "bo", session_key="session_bo")

    reply = team.ask("schedules.disable", {"schedule_id": "sched_bo", "seen_version": team.version("sched_bo")})

    assert reply["outcome"] == "not_found"
    assert team.store.get_scheduled_message("sched_bo").enabled is True


def test_a_change_names_the_listed_version_and_returns_the_new_one(team: Team) -> None:
    team.add("sched_a", "ada")
    listed = team.version("sched_a")

    paused = team.ask("schedules.pause", {"schedule_id": "sched_a", "seen_version": listed, "paused_until": LATER})
    stale = team.ask("schedules.resume", {"schedule_id": "sched_a", "seen_version": listed}, request_id="cmd-2")
    resumed = team.ask("schedules.resume", {"schedule_id": "sched_a", "seen_version": paused["version"]["seen_version"]},
                       request_id="cmd-3")

    saved = team.store.get_scheduled_message("sched_a")
    assert paused["outcome"] == "ok" and paused["state"] == "paused"
    assert stale["outcome"] == "changed_since_read"
    assert resumed["outcome"] == "ok" and saved.paused_until is None
    # The version a change returns is the one the next list shows.
    assert resumed["version"] == {"state": "available", "seen_version": team.version("sched_a")}


def test_a_member_cannot_change_a_system_schedule_and_an_administrator_must_name_its_version(team: Team) -> None:
    team.add("hb_sched_team", "ada", system=True)
    team.add("hb_sched_olu", "olu", system=True)
    current = team.version("hb_sched_team")

    refused = team.ask("schedules.remove", {"schedule_id": "hb_sched_team", "seen_version": current})
    listed = team.listed()

    assert refused["outcome"] == "not_allowed"
    assert team.store.get_scheduled_message("hb_sched_team") is not None
    # The member still sees their system schedule, with its kind.
    assert listed["schedules"][0]["system_schedule_kind"] == "heartbeat_launcher"

    stale = team.ask("schedules.remove", {"schedule_id": "hb_sched_olu", "seen_version": "b" * 64}, person="olu",
                     request_id="cmd-2")
    removed = team.ask("schedules.remove", {"schedule_id": "hb_sched_olu", "seen_version": team.version("hb_sched_olu")},
                       person="olu", request_id="cmd-3")

    assert stale == {"outcome": "changed_since_read", "current_version": stale["current_version"],
                     "message": "The schedule changed since you listed it. Refresh and try again."}
    assert removed == {"outcome": "ok", "state": "removed", "schedule_id": "hb_sched_olu"}
    assert team.store.get_scheduled_message("hb_sched_olu") is None


def test_a_change_made_while_the_permission_is_decided_is_caught_in_the_write(team: Team) -> None:
    schedule = team.add("hb_sched_olu", "olu", system=True)
    listed = team.version("hb_sched_olu")

    def decided_after_a_pause(person: CommandPerson) -> bool:
        # Something else pauses the schedule after the team services read it.
        assert apply_person_schedule_change(team.store, "pause", schedule, person_id="olu", team_id=TEAM,
                                            expected_record_digest=None, paused_until=LATER)
        return True

    team.may_change_system = decided_after_a_pause
    reply = team.ask("schedules.remove", {"schedule_id": "hb_sched_olu", "seen_version": listed}, person="olu")

    assert reply["outcome"] == "changed_since_read"
    assert reply["current_version"] == team.version("hb_sched_olu")
    assert team.store.get_scheduled_message("hb_sched_olu").paused_until == LATER


def test_a_failed_decision_changes_nothing_and_is_not_kept_for_retries(team: Team, caplog) -> None:
    team.add("hb_sched_olu", "olu", system=True)
    listed = team.version("hb_sched_olu")
    body = {"schedule_id": "hb_sched_olu", "seen_version": listed}

    def failing(person: CommandPerson) -> bool:
        raise RuntimeError("Permission evaluator failed")

    team.may_change_system = failing
    with caplog.at_level(logging.ERROR):
        failed = team.ask("schedules.remove", body, person="olu", request_id="cmd-retry")
    team.may_change_system = lambda person: True
    retried = team.ask("schedules.remove", body, person="olu", request_id="cmd-retry")

    assert failed["outcome"] == "runtime_error"
    assert "event=team_schedule_change_failed" in caplog.text
    assert retried["outcome"] == "ok"
    assert team.store.get_scheduled_message("hb_sched_olu") is None


def test_a_retried_change_gets_its_stored_reply_and_is_carried_out_once(team: Team, caplog) -> None:
    team.add("sched_a", "ada")
    listed = team.version("sched_a")
    pause = {"schedule_id": "sched_a", "seen_version": listed, "paused_until": LATER}

    first = team.ask("schedules.pause", pause, request_id="cmd-pause")
    team.ask("schedules.resume", {"schedule_id": "sched_a", "seen_version": first["version"]["seen_version"]},
             request_id="cmd-resume")
    again = team.ask("schedules.pause", pause, request_id="cmd-pause")
    removed = team.ask("schedules.remove", {"schedule_id": "sched_a", "seen_version": team.version("sched_a")},
                       request_id="cmd-remove")
    removed_again = team.ask("schedules.remove", {"schedule_id": "sched_a", "seen_version": "c" * 64},
                             request_id="cmd-remove")

    # The retry is answered from the stored reply: the later resume stands.
    assert again == first
    assert removed_again == removed == {"outcome": "ok", "state": "removed", "schedule_id": "sched_a"}
    assert "event=operation_outcome_body_mismatch" in caplog.text


def test_a_refusal_is_kept_for_retries(team: Team) -> None:
    team.add("hb_sched_team", "ada", system=True)
    body = {"schedule_id": "hb_sched_team", "seen_version": team.version("hb_sched_team")}

    refused = team.ask("schedules.disable", body, request_id="cmd-disable")
    team.may_change_system = lambda person: True
    again = team.ask("schedules.disable", body, request_id="cmd-disable")

    assert again == refused and refused["outcome"] == "not_allowed"
    assert team.store.get_scheduled_message("hb_sched_team").enabled is True


# -- through the gateway --------------------------------------------------------------


@pytest.mark.asyncio
async def test_the_gateway_lists_one_chats_schedules_by_its_reference(team: Team, tmp_path: Path) -> None:
    stack = _RealGatewayStack(team, tmp_path)
    route_a = stack.telegram_route("ada", chat_id="41")
    route_b = stack.telegram_route("ada", chat_id="42")
    session_a = stack.open_session(route_a)
    session_b = stack.open_session(route_b)
    team.add("sched_a", "ada", session_key=session_a.session_key)
    team.add("sched_b", "ada", session_key=session_b.session_key)

    chat_b = await stack.schedules.list(session_key=session_b.session_key, route=route_b)
    everywhere = await stack.schedules.list(session_key=session_b.session_key, route=route_b, owner_wide=True)

    assert [(item.schedule_id, item.session_key) for item in chat_b] == [("sched_b", session_b.session_key)]
    assert [item.schedule_id for item in everywhere] == ["sched_a", "sched_b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/pause schedule {id} 2030-01-01T00:00:00+00:00", "/disable schedule {id}"])
async def test_chat_schedule_commands_reach_the_stores_version_check(
    team: Team, tmp_path: Path, command: str
) -> None:
    """Chat and CLI commands name only the schedule: the gateway acts on its current listed version."""

    stack = _RealGatewayStack(team, tmp_path)
    ada_session = stack.open_session(stack.telegram_route("ada"))
    schedule = team.add("sched_chat_control", "ada", session_key=ada_session.session_key)

    result = await stack.chat_commands.execute(ManagerControlCommandRequest(
        command=command.format(id=schedule.schedule_id),
        current_session_key=ada_session.session_key,
        actor=stack.telegram_actor("ada"),
    ))

    saved = team.store.get_scheduled_message(schedule.schedule_id)
    if command.startswith("/pause"):
        assert result.text == f"Schedule {schedule.schedule_id} paused."
        assert saved.paused_until is not None and saved.paused_until.startswith("2030-01-01T00:00:00")
    else:
        assert result.text == f"Schedule {schedule.schedule_id} disabled."
        assert saved.enabled is False


class _RealGatewayStack:
    """Real gateway session, identity, request-context, ownership and schedule services over Team."""

    def __init__(
        self,
        team: Team,
        tmp_path: Path,
        *,
        default_owner: str = "ada",
        users_enabled: bool = True,
        default_timezone: str = "UTC",
    ) -> None:
        self.team = team
        self.default_owner = default_owner
        tmp_path.mkdir(parents=True, exist_ok=True)
        self.store = GatewayStateStore(str(tmp_path / "gateway.db"))
        timezones = {"ada": "UTC", "bo": "America/New_York", "olu": "UTC"}
        with self.store.identity_unit_of_work() as uow:
            for person, roles in PEOPLE.items():
                uow.identity.create_gateway_user(
                    canonical_user_id=person,
                    display_name=person.title(),
                    timezone=timezones[person],
                )
                for role in roles:
                    uow.identity.create_team_membership(
                        canonical_user_id=person, team_id=TEAM, role=role, status="active",
                    )
                uow.identity.create_channel_binding(
                    canonical_user_id=person, channel_name="telegram", external_user_id=f"tg_{person}",
                )
            uow.identity.create_channel_binding(
                canonical_user_id=default_owner,
                channel_name="cli",
                external_user_id=default_owner,
                chat_scope="cli:team_schedules",
            )
            uow.commit()
        self.identity = GatewayIdentityService(
            repository=self.store.identity_repository,
            unit_of_work_factory=self.store,
            authorizer=MembershipRoleIdentityAuthorizer(),
            secrets=SimpleNamespace(hash_secret=lambda raw: f"hashed:{raw}"),  # type: ignore[arg-type]
            clock=SimpleNamespace(now_utc=lambda: datetime(2026, 11, 26, tzinfo=timezone.utc)),  # type: ignore[arg-type]
            settings=GatewayIdentitySettings(
                enabled=users_enabled,
                allow_newuser_registration=True,
                web_user_tokens_enabled=True,
                web_user_token_ttl_days=7,
                web_user_invite_ttl_seconds=900,
                link_code_ttl_seconds=600,
                default_timezone=default_timezone,
                team_id=TEAM,
                web_chat_url="https://agents.example.test/webchat",
            ),
            people_directory=SimpleNamespace(record=lambda _person: True),  # type: ignore[arg-type]
        )
        self.request_context = GatewayRequestContextService(
            settings=GatewayRequestContextSettings(
                instance_name="team_schedules",
                team_id=TEAM,
                default_canonical_user_id=default_owner,
                default_display_name=default_owner.title(),
                default_timezone=default_timezone,
                heartbeat_source_id=None,
                users_enabled=users_enabled,
            ),
            identity=self.identity,
        )
        self.sessions = GatewaySessionService(
            repository=self.store.session_repository,
            id_generator=UuidGatewayIdGenerator(),
            authorizer=OwnershipPrivateResourceAuthorizer(),
            team_id=TEAM,
        )
        self.transport = _InProcess(team.operations)
        references = AccessStorePersonReferences(team.access.settings, TEAM)
        self.schedules = GatewayScheduleApplication(
            settings=GatewayScheduleSettings(
                instance_name="team_schedules",
                response_route="gateway",
                user_display_name=default_owner.title(),
                request_timezone=default_timezone,
                default_session_key="session_default",
                default_owner_canonical_user_id=default_owner,
                manager_unavailable_text="unavailable",
            ),
            sessions=self.sessions,
            request_context=self.request_context,
            delivery=GatewayDeliveryService(
                repository=self.store.delivery_repository,
                unit_of_work_factory=self.store,
            ),
            manager=SimpleNamespace(manager_id="manager_1"),  # type: ignore[arg-type]
            team_commands=GatewayTeamCommandService(
                team_services=self.transport,
                references=references,
                request_ids=_Ids().new_correlation_id,
            ),
            id_generator=UuidGatewayIdGenerator(),
            delivery_refs=team.refs,
        )
        self.website = WebsiteOperationsApplication(
            team=None,  # type: ignore[arg-type]
            mcp=None,  # type: ignore[arg-type]
            event_output=None,  # type: ignore[arg-type]
            operational_controls=None,  # type: ignore[arg-type]
            schedules=self.schedules,
            memory_operations=None,  # type: ignore[arg-type]
            workspace_browser=None,  # type: ignore[arg-type]
            team_commands=None,  # type: ignore[arg-type]
        )
        self.chat_commands = GatewayManagerControlCommandService(
            SimpleNamespace(), schedules=self.schedules,  # type: ignore[arg-type]
        )
        self.runtime_app = GatewayRuntimeApplication(
            settings=GatewayRuntimeApplicationSettings(
                default_session_key="session_default",
                default_owner_canonical_user_id=default_owner,
            ),
            sessions=self.sessions,
            session_repository=self.store.session_repository,
            delivery_repository=self.store.delivery_repository,
            request_context=self.request_context,
            manager=SimpleNamespace(manager_id="manager_1"),  # type: ignore[arg-type]
            commands=None,  # type: ignore[arg-type]
            progress=None,  # type: ignore[arg-type]
            clarification=None,  # type: ignore[arg-type]
            schedules=self.schedules,
            deferred_delivery=None,  # type: ignore[arg-type]
            submission=None,  # type: ignore[arg-type]
            access_reviews=None,  # type: ignore[arg-type]
        )

    def open_session(self, route: GatewayRequestRoute) -> SessionRecord:
        """Create or retrieve a person's real session through GatewaySessionService."""

        owner = self.request_context.canonical_user_id(route)
        return self.sessions.resolve_session(
            requested_session_key=None,
            default_session_key="session_default",
            manager_agent_id="manager_1",
            owner_canonical_user_id=owner,
            default_owner_canonical_user_id=self.default_owner,
            route=GatewaySessionRoute(
                channel_name=route.channel_name,
                user_id=route.user_id,
                chat_id=route.chat_id,
                thread_id=route.thread_id,
            ),
            enforce_owner_scope=self.request_context.users_enabled,
        )

    def web_route(self, person: str) -> GatewayRequestRoute:
        return GatewayRequestRoute(
            channel_name="website", user_id=person, chat_id="web-chat", canonical_user_id=person,
        )

    def web_context(self, person: str, session_key: str) -> GatewayRouteContextV1:
        """Match website_handlers/access.py::_permission_api_context."""

        return GatewayRouteContextV1(
            session_key=session_key,
            channel_name="website",
            user_id=person,
            chat_id="web-chat",
            canonical_user_id=person,
        )

    def telegram_route(
        self,
        person: str,
        *,
        include_canonical: bool = True,
        chat_id: str | None = None,
    ) -> GatewayRequestRoute:
        return GatewayRequestRoute(
            channel_name="telegram",
            user_id=f"tg_{person}",
            chat_id=chat_id if chat_id is not None else f"chat_{person}",
            canonical_user_id=person if include_canonical else None,
        )

    def telegram_actor(
        self,
        person: str,
        *,
        include_canonical: bool = True,
        chat_id: str | None = None,
    ) -> GatewayActorContext:
        return GatewayActorContext(
            channel_name="telegram",
            user_id=f"tg_{person}",
            chat_id=chat_id if chat_id is not None else f"chat_{person}",
            canonical_user_id=person if include_canonical else None,
        )


@pytest.mark.asyncio
async def test_second_person_controls_own_schedules_through_web_chat(team: Team, tmp_path: Path) -> None:
    stack = _RealGatewayStack(team, tmp_path)
    ada_session = stack.open_session(stack.web_route("ada"))
    bo_session = stack.open_session(stack.web_route("bo"))
    team.add("sched_ada", "ada", session_key=ada_session.session_key)
    team.add("sched_bo", "bo", session_key=bo_session.session_key)
    bo_context = stack.web_context("bo", bo_session.session_key)

    listed = await stack.website.list_web_chat_schedules(bo_context)
    assert [item.schedule_id for item in listed.schedules] == ["sched_bo"]
    stack.transport.calls.clear()

    pause_res = await stack.website.control_web_chat_schedule(
        WebScheduleControlRequestV1(
            context=bo_context,
            schedule_id="sched_bo",
            action="pause",
            expected_record_digest=team.version("sched_bo"),
            paused_until=datetime(2030, 1, 1, 0, 0, tzinfo=timezone.utc),
        )
    )
    assert pause_res.success is True
    assert team.store.get_scheduled_message("sched_bo").paused_until == LATER

    resume_res = await stack.website.control_web_chat_schedule(
        WebScheduleControlRequestV1(
            context=bo_context,
            schedule_id="sched_bo",
            action="resume",
            expected_record_digest=team.version("sched_bo"),
        )
    )
    assert resume_res.success is True
    assert team.store.get_scheduled_message("sched_bo").paused_until is None

    disable_res = await stack.website.control_web_chat_schedule(
        WebScheduleControlRequestV1(
            context=bo_context,
            schedule_id="sched_bo",
            action="disable",
            expected_record_digest=team.version("sched_bo"),
        )
    )
    assert disable_res.success is True
    assert team.store.get_scheduled_message("sched_bo").enabled is False

    remove_res = await stack.website.control_web_chat_schedule(
        WebScheduleControlRequestV1(
            context=bo_context,
            schedule_id="sched_bo",
            action="remove",
            expected_record_digest=team.version("sched_bo"),
        )
    )
    assert remove_res.success is True
    assert team.store.get_scheduled_message("sched_bo") is None
    assert [(kind, ref) for kind, ref, _body in stack.transport.calls] == [
        ("schedules.pause", reference_of("bo")),
        ("schedules.resume", reference_of("bo")),
        ("schedules.disable", reference_of("bo")),
        ("schedules.remove", reference_of("bo")),
    ]


@pytest.mark.asyncio
async def test_second_person_controls_own_schedules_through_chat_commands(team: Team, tmp_path: Path) -> None:
    stack = _RealGatewayStack(team, tmp_path)
    stack.open_session(stack.telegram_route("ada"))
    bo_session = stack.open_session(stack.telegram_route("bo"))
    team.add("sched_bo", "bo", session_key=bo_session.session_key)
    bo_actor = stack.telegram_actor("bo")

    paused = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/pause schedule sched_bo 2030-01-01T00:00:00+00:00",
            current_session_key=bo_session.session_key,
            actor=bo_actor,
        )
    )
    assert paused.text == "Schedule sched_bo paused."
    assert team.store.get_scheduled_message("sched_bo").paused_until == LATER

    resumed = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/resume schedule sched_bo",
            current_session_key=bo_session.session_key,
            actor=bo_actor,
        )
    )
    assert resumed.text == "Schedule sched_bo resumed."
    assert team.store.get_scheduled_message("sched_bo").paused_until is None

    disabled = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/disable schedule sched_bo",
            current_session_key=bo_session.session_key,
            actor=bo_actor,
        )
    )
    assert disabled.text == "Schedule sched_bo disabled."
    assert team.store.get_scheduled_message("sched_bo").enabled is False

    removed = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/delete schedule sched_bo",
            current_session_key=bo_session.session_key,
            actor=bo_actor,
        )
    )
    assert removed.text == "Schedule sched_bo removed."
    assert team.store.get_scheduled_message("sched_bo") is None
    assert all(ref == reference_of("bo") for _kind, ref, _body in stack.transport.calls)
    assert [kind for kind, _ref, _body in stack.transport.calls if kind != "schedules.list"] == [
        "schedules.pause", "schedules.resume", "schedules.disable", "schedules.remove",
    ]


@pytest.mark.asyncio
async def test_chat_command_without_session_key_signs_for_caller_not_default_person(team: Team, tmp_path: Path) -> None:
    stack = _RealGatewayStack(team, tmp_path)
    team.add("sched_ada", "ada")
    team.add("sched_bo", "bo", session_key="session_bo_offline")
    bo_actor = stack.telegram_actor("bo", include_canonical=False)

    paused = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/pause schedule sched_bo 2030-01-01T00:00:00+00:00",
            current_session_key=None,
            actor=bo_actor,
        )
    )
    assert paused.text == "Schedule sched_bo paused."
    assert team.store.get_scheduled_message("sched_bo").paused_until == LATER

    resumed = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/resume schedule sched_bo",
            current_session_key=None,
            actor=bo_actor,
        )
    )
    assert resumed.text == "Schedule sched_bo resumed."
    assert team.store.get_scheduled_message("sched_bo").paused_until is None

    disabled = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/disable schedule sched_bo",
            current_session_key=None,
            actor=bo_actor,
        )
    )
    assert disabled.text == "Schedule sched_bo disabled."
    assert team.store.get_scheduled_message("sched_bo").enabled is False

    removed = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/delete schedule sched_bo",
            current_session_key=None,
            actor=bo_actor,
        )
    )
    assert removed.text == "Schedule sched_bo removed."
    assert team.store.get_scheduled_message("sched_bo") is None
    assert all(ref == reference_of("bo") for _kind, ref, _body in stack.transport.calls)


@pytest.mark.asyncio
async def test_second_person_cannot_change_first_persons_schedule(team: Team, tmp_path: Path, caplog) -> None:
    stack = _RealGatewayStack(team, tmp_path)
    ada_web = stack.open_session(stack.web_route("ada"))
    bo_web = stack.open_session(stack.web_route("bo"))
    bo_tg = stack.open_session(stack.telegram_route("bo"))
    team.add("sched_ada", "ada", session_key=ada_web.session_key)
    ada_digest = team.version("sched_ada")

    # Web Chat with Bo's own session: command goes out as Bo, refused as not_found.
    with pytest.raises(ScheduleControlRefused) as refused:
        await stack.website.control_web_chat_schedule(
            WebScheduleControlRequestV1(
                context=stack.web_context("bo", bo_web.session_key),
                schedule_id="sched_ada",
                action="disable",
                expected_record_digest=ada_digest,
            )
        )
    assert refused.value.outcome == "not_found"
    assert [(kind, ref) for kind, ref, _body in stack.transport.calls] == [
        ("schedules.disable", reference_of("bo")),
    ]
    stack.transport.calls.clear()

    # Web Chat with Ada's session key supplied by Bo: refused at session ownership check.
    with pytest.raises(PermissionError, match="Session not found"):
        await stack.website.control_web_chat_schedule(
            WebScheduleControlRequestV1(
                context=stack.web_context("bo", ada_web.session_key),
                schedule_id="sched_ada",
                action="remove",
                expected_record_digest=ada_digest,
            )
        )
    assert stack.transport.calls == []

    # Chat commands (with Bo's session and with no session key): refused and no change command sent.
    for session_key in (bo_tg.session_key, None):
        result = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command="/disable schedule sched_ada",
                current_session_key=session_key,
                actor=stack.telegram_actor("bo"),
            )
        )
        assert "not found" in result.text.lower()
    assert all(kind == "schedules.list" and ref == reference_of("bo") for kind, ref, _body in stack.transport.calls)
    stack.transport.calls.clear()

    # Chat command from Bo (linked and active) naming Ada's session: the session owner check
    # refuses it, Bo gets the reply that names this cause, and nothing reaches the manager.
    with caplog.at_level(logging.WARNING, logger="assistant_gateway.application.manager_control_command_service"):
        foreign_session = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command="/disable schedule sched_ada",
                current_session_key=ada_web.session_key,
                actor=stack.telegram_actor("bo"),
            )
        )
    refusals = [r.getMessage() for r in caplog.records if "schedule_control_refused_unverified" in r.getMessage()]
    assert len(refusals) == 1 and "reason=Session not found." in refusals[0]
    assert foreign_session.text == SCHEDULE_CONTROL_UNVERIFIED_TEXT
    assert "belongs to another person" in foreign_session.text
    assert stack.transport.calls == []

    saved = team.store.get_scheduled_message("sched_ada")
    assert saved is not None
    assert saved.enabled is True
    assert saved.paused_until is None


@pytest.mark.asyncio
async def test_second_person_local_pause_time_uses_their_own_timezone(team: Team, tmp_path: Path) -> None:
    """A pause time without a UTC offset uses the sender's time zone both with and without a session key."""

    stack = _RealGatewayStack(team, tmp_path, default_owner="ada")
    bo_session = stack.open_session(stack.telegram_route("bo"))
    team.add("sched_bo", "bo", session_key=bo_session.session_key)
    bo_actor = stack.telegram_actor("bo", include_canonical=False)

    # Bo's configured time zone is America/New_York (UTC-5 in January); Ada's default is UTC.
    with_session = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/pause schedule sched_bo 2030-01-01T09:30:00",
            current_session_key=bo_session.session_key,
            actor=bo_actor,
        )
    )
    assert with_session.text == "Schedule sched_bo paused."
    assert team.store.get_scheduled_message("sched_bo").paused_until == "2030-01-01T14:30:00.000Z"

    resumed = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/resume schedule sched_bo",
            current_session_key=bo_session.session_key,
            actor=bo_actor,
        )
    )
    assert resumed.text == "Schedule sched_bo resumed."
    assert team.store.get_scheduled_message("sched_bo").paused_until is None

    without_session = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/pause schedule sched_bo 2030-01-01T09:30:00",
            current_session_key=None,
            actor=bo_actor,
        )
    )
    assert without_session.text == "Schedule sched_bo paused."
    assert team.store.get_scheduled_message("sched_bo").paused_until == "2030-01-01T14:30:00.000Z"
    assert all(ref == reference_of("bo") for _kind, ref, _body in stack.transport.calls)


@pytest.mark.asyncio
async def test_cli_schedule_wrappers_sign_for_instances_person_without_session_key(team: Team, tmp_path: Path) -> None:
    """The CLI's cron-* and heartbeat-* wrappers pass the explicit console route with no session key or digest."""

    stack = _RealGatewayStack(team, tmp_path / "user", default_owner="ada")
    team.add("sched_cli_ada", "ada", session_key="session_cli_ada")
    team.add("sched_cli_bo", "bo", session_key="session_cli_bo")

    assert await stack.runtime_app.pause_scheduled_job("sched_cli_ada", paused_until=LATER) is True
    assert team.store.get_scheduled_message("sched_cli_ada").paused_until == LATER
    assert await stack.runtime_app.resume_scheduled_job("sched_cli_ada") is True
    assert team.store.get_scheduled_message("sched_cli_ada").paused_until is None
    assert await stack.runtime_app.disable_scheduled_job("sched_cli_ada") is True
    assert team.store.get_scheduled_message("sched_cli_ada").enabled is False
    assert await stack.runtime_app.remove_scheduled_job("sched_cli_ada") is True
    assert team.store.get_scheduled_message("sched_cli_ada") is None

    # Every list (to look up seen_version without a digest) and every change went out signed for Ada.
    assert all(ref == reference_of("ada") for _kind, ref, _body in stack.transport.calls)
    assert [kind for kind, _ref, _body in stack.transport.calls if kind != "schedules.list"] == [
        "schedules.pause", "schedules.resume", "schedules.disable", "schedules.remove",
    ]
    # Bo's schedule was not affected.
    assert team.store.get_scheduled_message("sched_cli_bo") is not None

    # Heartbeat system schedules: an administrator as the instance's person pauses, resumes, and disables
    # with no digest; a member as the instance's person is refused with the schedule unchanged.
    admin_stack = _RealGatewayStack(team, tmp_path / "admin", default_owner="olu")
    team.add("hb_sched_olu", "olu", session_key="session_cli_olu", system=True)
    assert await admin_stack.runtime_app.pause_scheduled_job("hb_sched_olu", paused_until=LATER) is True
    assert team.store.get_scheduled_message("hb_sched_olu").paused_until == LATER
    assert await admin_stack.runtime_app.resume_scheduled_job("hb_sched_olu") is True
    assert team.store.get_scheduled_message("hb_sched_olu").paused_until is None
    assert await admin_stack.runtime_app.disable_scheduled_job("hb_sched_olu") is True
    assert team.store.get_scheduled_message("hb_sched_olu").enabled is False
    assert all(ref == reference_of("olu") for _kind, ref, _body in admin_stack.transport.calls)

    member_stack = _RealGatewayStack(team, tmp_path / "member", default_owner="ada")
    team.add("hb_sched_ada", "ada", session_key="session_cli_ada_hb", system=True)
    with pytest.raises(ScheduleControlRefused) as pause_refused:
        await member_stack.runtime_app.pause_scheduled_job("hb_sched_ada", paused_until=LATER)
    assert pause_refused.value.outcome == "not_allowed"
    with pytest.raises(ScheduleControlRefused) as resume_refused:
        await member_stack.runtime_app.resume_scheduled_job("hb_sched_ada")
    assert resume_refused.value.outcome == "not_allowed"
    with pytest.raises(ScheduleControlRefused) as disable_refused:
        await member_stack.runtime_app.disable_scheduled_job("hb_sched_ada")
    assert disable_refused.value.outcome == "not_allowed"
    hb_ada = team.store.get_scheduled_message("hb_sched_ada")
    assert hb_ada is not None and hb_ada.enabled is True and hb_ada.paused_until is None
    assert all(ref == reference_of("ada") for _kind, ref, _body in member_stack.transport.calls)


@pytest.mark.asyncio
async def test_schedule_change_without_session_key_refuses_unidentified_routes(team: Team, tmp_path: Path) -> None:
    """No-session-key changes require a route naming an explicit verified caller and never fall back to the default person."""

    stack = _RealGatewayStack(team, tmp_path, default_owner="ada")
    with stack.store.identity_unit_of_work() as uow:
        uow.identity.create_gateway_user(
            canonical_user_id="dan",
            display_name="Dan",
            timezone="UTC",
            status="disabled",
        )
        uow.identity.create_team_membership(
            canonical_user_id="dan", team_id=TEAM, role="member", status="active",
        )
        uow.identity.create_channel_binding(
            canonical_user_id="dan", channel_name="telegram", external_user_id="tg_dan",
        )
        uow.identity.create_gateway_user(
            canonical_user_id="eve",
            display_name="Eve",
            timezone="UTC",
            status="active",
        )
        uow.identity.create_channel_binding(
            canonical_user_id="eve", channel_name="telegram", external_user_id="tg_eve",
        )
        uow.commit()
    team.add("sched_ada", "ada")
    team.add("sched_bo", "bo", session_key="session_bo_direct")

    for bad_route in (
        GatewayRequestRoute(),
        GatewayRequestRoute(canonical_user_id="bo"),
        GatewayRequestRoute(channel_name="telegram"),
        GatewayRequestRoute(user_id="tg_bo"),
        # Channel identity bound to Ada paired with another person's canonical id.
        GatewayRequestRoute(channel_name="telegram", user_id="tg_ada", canonical_user_id="bo"),
        # Unbound channel user with no canonical id.
        GatewayRequestRoute(channel_name="telegram", user_id="tg_stranger"),
        # Unbound console user with users enabled must stay refused.
        GatewayRequestRoute(channel_name="cli", user_id="stranger", chat_id="cli:team_schedules"),
        # Disabled user.
        GatewayRequestRoute(channel_name="telegram", user_id="tg_dan"),
        # Active user without active membership in this team.
        GatewayRequestRoute(channel_name="telegram", user_id="tg_eve"),
    ):
        with pytest.raises(PermissionError):
            await stack.schedules.disable("sched_ada", route=bad_route, session_key=None)
    assert stack.transport.calls == []
    assert team.store.get_scheduled_message("sched_ada").enabled is True

    # A verified channel route without session_key, chat_id or digest signs for Bo directly without touching sessions.
    bo_chatless_route = GatewayRequestRoute(channel_name="telegram", user_id="tg_bo")
    assert await stack.schedules.disable("sched_bo", route=bo_chatless_route, session_key=None) is True
    assert team.store.get_scheduled_message("sched_bo").enabled is False
    assert [(kind, ref) for kind, ref, _body in stack.transport.calls] == [
        ("schedules.list", reference_of("bo")),
        ("schedules.disable", reference_of("bo")),
    ]


@pytest.mark.asyncio
async def test_schedule_controls_with_gateway_users_disabled(team: Team, tmp_path: Path, caplog) -> None:
    """With gateway.users.enabled=false, console, CLI wrappers and Web Chat work; chat-app routes stay refused."""

    stack = _RealGatewayStack(
        team, tmp_path, default_owner="ada", users_enabled=False, default_timezone="America/New_York",
    )
    terminal_route = GatewayRequestRoute(
        channel_name="cli", user_id="ada", chat_id="cli:team_schedules", canonical_user_id=None,
    )
    terminal_actor = GatewayActorContext(
        channel_name="cli", user_id="ada", chat_id="cli:team_schedules", canonical_user_id=None,
    )
    terminal_session = stack.open_session(terminal_route)

    # Terminal actor (no canonical id) with its session key and without a session key:
    # pause with a local time (interpreted in the instance's America/New_York default zone),
    # resume, disable, and remove, each signed for the instance's person.
    for suffix, session_key in (("with_session", terminal_session.session_key), ("no_session", None)):
        sched_id = f"sched_term_{suffix}"
        team.add(sched_id, "ada", session_key=terminal_session.session_key)
        stack.transport.calls.clear()

        paused = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command=f"/pause schedule {sched_id} 2030-01-01T09:30:00",
                current_session_key=session_key,
                actor=terminal_actor,
            )
        )
        assert paused.text == f"Schedule {sched_id} paused."
        assert team.store.get_scheduled_message(sched_id).paused_until == "2030-01-01T14:30:00.000Z"

        resumed = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command=f"/resume schedule {sched_id}",
                current_session_key=session_key,
                actor=terminal_actor,
            )
        )
        assert resumed.text == f"Schedule {sched_id} resumed."
        assert team.store.get_scheduled_message(sched_id).paused_until is None

        disabled = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command=f"/disable schedule {sched_id}",
                current_session_key=session_key,
                actor=terminal_actor,
            )
        )
        assert disabled.text == f"Schedule {sched_id} disabled."
        assert team.store.get_scheduled_message(sched_id).enabled is False

        removed = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command=f"/delete schedule {sched_id}",
                current_session_key=session_key,
                actor=terminal_actor,
            )
        )
        assert removed.text == f"Schedule {sched_id} removed."
        assert team.store.get_scheduled_message(sched_id) is None
        assert all(ref == reference_of("ada") for _kind, ref, _body in stack.transport.calls)
        assert [kind for kind, _ref, _body in stack.transport.calls if kind != "schedules.list"] == [
            "schedules.pause", "schedules.resume", "schedules.disable", "schedules.remove",
        ]

    # Command-line wrapper still signs for the instance's person.
    team.add("sched_cli_off", "ada", session_key=terminal_session.session_key)
    stack.transport.calls.clear()
    assert await stack.runtime_app.disable_scheduled_job("sched_cli_off") is True
    assert team.store.get_scheduled_message("sched_cli_off").enabled is False
    assert [(kind, ref) for kind, ref, _body in stack.transport.calls] == [
        ("schedules.list", reference_of("ada")),
        ("schedules.disable", reference_of("ada")),
    ]

    # Web Chat still signs for its signed-in person.
    ada_web = stack.open_session(stack.web_route("ada"))
    team.add("sched_web_off", "ada", session_key=ada_web.session_key)
    stack.transport.calls.clear()
    web_res = await stack.website.control_web_chat_schedule(
        WebScheduleControlRequestV1(
            context=stack.web_context("ada", ada_web.session_key),
            schedule_id="sched_web_off",
            action="disable",
            expected_record_digest=team.version("sched_web_off"),
        )
    )
    assert web_res.success is True
    assert team.store.get_scheduled_message("sched_web_off").enabled is False
    assert [(kind, ref) for kind, ref, _body in stack.transport.calls] == [
        ("schedules.disable", reference_of("ada")),
    ]

    # Normal users-off chat-app actor (no canonical id, no owned session): refused with zero commands sent.
    team.add("sched_tg_off", "ada", session_key="session_tg_leftover")
    bo_tg_no_canonical = stack.telegram_actor("bo", include_canonical=False)
    bo_tg_session = stack.open_session(stack.telegram_route("bo", include_canonical=False))
    assert bo_tg_session.owner_canonical_user_id is None
    stack.transport.calls.clear()
    caplog.set_level(logging.WARNING, logger="assistant_gateway.application.manager_control_command_service")
    for session_key in (None, bo_tg_session.session_key):
        refused_reply = await stack.chat_commands.execute(
            ManagerControlCommandRequest(
                command="/disable schedule sched_tg_off",
                current_session_key=session_key,
                actor=bo_tg_no_canonical,
            )
        )
        assert refused_reply.text == SCHEDULE_CONTROL_UNVERIFIED_TEXT
        assert refused_reply.session_key == session_key
    assert stack.transport.calls == []
    refusal_logs = [
        record.getMessage() for record in caplog.records
        if "event=schedule_control_refused_unverified" in record.getMessage()
    ]
    assert len(refusal_logs) == 2
    assert all("channel_name=telegram user_id=tg_bo chat_id=chat_bo" in line for line in refusal_logs)

    # Leftover chat-app session that still has an owner from an earlier users-on period:
    # the change path refuses with no change command sent.
    leftover_tg_session = stack.sessions.resolve_session(
        requested_session_key="session_tg_leftover",
        default_session_key="session_default",
        manager_agent_id="manager_1",
        owner_canonical_user_id="ada",
        default_owner_canonical_user_id="ada",
        route=GatewaySessionRoute(channel_name="telegram", user_id="tg_ada", chat_id="chat_ada"),
        enforce_owner_scope=True,
    )
    assert leftover_tg_session.owner_canonical_user_id == "ada"

    ada_tg_no_canonical = stack.telegram_actor("ada", include_canonical=False)
    ada_tg_route_no_canonical = stack.telegram_route("ada", include_canonical=False)
    stack.transport.calls.clear()
    with pytest.raises(PermissionError):
        await stack.schedules.disable(
            "sched_tg_off",
            route=ada_tg_route_no_canonical,
            session_key=leftover_tg_session.session_key,
            expected_record_digest=team.version("sched_tg_off"),
        )
    assert stack.transport.calls == []

    leftover_reply = await stack.chat_commands.execute(
        ManagerControlCommandRequest(
            command="/disable schedule sched_tg_off",
            current_session_key=leftover_tg_session.session_key,
            actor=ada_tg_no_canonical,
        )
    )
    assert leftover_reply.text == SCHEDULE_CONTROL_UNVERIFIED_TEXT
    assert all(kind == "schedules.list" for kind, _ref, _body in stack.transport.calls)
    assert team.store.get_scheduled_message("sched_tg_off").enabled is True

    # A verified caller naming a leftover session owned by someone else: with users off the
    # session is not owner-checked, so the change must be signed for the caller (Bo, from the
    # verified Web Chat route), never for the session's owner (Ada).
    team.add("sched_bo_off", "bo", session_key=leftover_tg_session.session_key)
    stack.transport.calls.clear()
    assert await stack.schedules.disable(
        "sched_bo_off",
        route=stack.web_route("bo"),
        session_key=leftover_tg_session.session_key,
        expected_record_digest=team.version("sched_bo_off"),
    ) is True
    assert team.store.get_scheduled_message("sched_bo_off").enabled is False
    assert [(kind, ref) for kind, ref, _body in stack.transport.calls] == [
        ("schedules.disable", reference_of("bo")),
    ]


# -- delivery references -------------------------------------------------------------


def test_delivery_references_are_keyed_per_instance_and_team(tmp_path: Path) -> None:
    layout = InstanceLayout.at(tmp_path)

    assert ensure_delivery_ref_key(layout) is True
    assert ensure_delivery_ref_key(layout) is False
    refs = DeliveryRefs.load(layout, TEAM)
    other_instance = InstanceLayout.at(tmp_path / "other")
    ensure_delivery_ref_key(other_instance)

    reference = refs.ref("session_ada_a")
    assert re.fullmatch(r"dr_[A-Za-z0-9_-]{43}", reference)
    assert DeliveryRefs.load(layout, TEAM).ref("session_ada_a") == reference
    assert refs.ref("session_ada_b") != reference
    assert DeliveryRefs.load(layout, "another_team").ref("session_ada_a") != reference
    assert DeliveryRefs.load(other_instance, TEAM).ref("session_ada_a") != reference
