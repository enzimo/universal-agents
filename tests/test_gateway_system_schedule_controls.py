"""Who may change schedules the runtime manages (access plan 4c-4).

One rule, ``PersonChangeCheck``: the people who could approve a
``system_schedule`` change in the Inbox, so administrators with authorization
on; any active member with it off. The gateway uses it to offer controls; the
team services decide each change with it, with the person's current roles from
the people copy (``team_services.schedules.SystemScheduleCheck``, applied only to
schedules the runtime manages: tests/test_team_schedules.py). Commands carry no
authority of their own.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from assistant_gateway.access_setup import PersonChangeCheck
from assistant_gateway.application.delivery_service import GatewayDeliveryService
from assistant_gateway.application.identity_service import GatewayIdentityService, GatewayIdentitySettings
from assistant_gateway.application.schedule_management import (
    GatewayScheduleApplication,
    GatewayScheduleSettings,
)
from assistant_gateway.application.request_context import (
    GatewayRequestContextService,
    GatewayRequestContextSettings,
    GatewayRequestRoute,
)
from assistant_gateway.application.session_service import GatewaySessionService
from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.runtime_ports import (
    MembershipRoleIdentityAuthorizer,
    OwnershipPrivateResourceAuthorizer,
    UuidGatewayIdGenerator,
)
from assistant_gateway.store import GatewayStateStore
from access_control.people_directory import PeopleDirectory
from custom_messages.contracts.access_v2 import PersonStanding, TeamPersonV1
from custom_messages.contracts.schedule_v1 import SYSTEM_SCHEDULE_CHANGE_KIND
from custom_messages.wire.frame import body_model
from team_services.people import CommandPerson
from team_services.schedules import SystemScheduleCheck
from tests.change_approval_support import CEDAR_BINARY, needs_cedar
from tests.people_directory_support import access_store_at

TEAM = "team_gateway_sched"
PERSON = "user_carol"


class _Memberships:
    def __init__(self, roles: tuple[str, ...]) -> None:
        self.roles = roles

    def roles_of(self, person_id: str, team_id: str) -> tuple[str, ...] | None:
        return self.roles if person_id == PERSON and team_id == TEAM else None


class _TeamCommands:
    """The gateway's team commands port, recording each command's kind and body."""

    def __init__(self) -> None:
        self.commands: list[tuple[str, dict[str, Any]]] = []

    async def request(self, kind: str, body: dict[str, Any], *, person_id: str) -> dict[str, Any]:
        assert person_id == PERSON
        body_model(kind)[0].validate_python({"request_id": "cmd-1", **body})
        self.commands.append((kind, body))
        if kind == "schedules.list":
            return {"outcome": "ok", "schedules": [], "total": 0}
        return {"outcome": "ok", "state": "removed", "schedule_id": body["schedule_id"]}


def _config(tmp_path: Path, *, authorization_enabled: bool) -> GatewayInstanceConfig:
    root = tmp_path / "instance"
    config = GatewayInstanceConfig.create(
        instance_name="gateway-schedules",
        instance_root=str(root),
        team_id=TEAM,
        timezone="UTC",
        manager_storage_sqlite_path="runtime/task_history.db",
    )
    config.authorization.enabled = authorization_enabled
    config.authorization.cedar_binary_path = str(CEDAR_BINARY)
    return config


def _application(
    tmp_path: Path,
    check: PersonChangeCheck | None,
    roles: tuple[str, ...],
) -> tuple[GatewayScheduleApplication, _TeamCommands]:
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    with store.identity_unit_of_work() as uow:
        uow.identity.create_gateway_user(
            canonical_user_id=PERSON,
            display_name="Carol",
            timezone="UTC",
        )
        for role in roles:
            uow.identity.create_team_membership(
                canonical_user_id=PERSON, team_id=TEAM, role=role, status="active",
            )
        uow.identity.create_channel_binding(
            canonical_user_id=PERSON,
            channel_name="cli",
            external_user_id=PERSON,
            chat_scope="cli:gateway-schedules",
        )
        uow.commit()
    identity = GatewayIdentityService(
        repository=store.identity_repository,
        unit_of_work_factory=store,
        authorizer=MembershipRoleIdentityAuthorizer(),
        secrets=SimpleNamespace(hash_secret=lambda raw: f"hashed:{raw}"),  # type: ignore[arg-type]
        clock=SimpleNamespace(now_utc=lambda: datetime(2026, 9, 25, tzinfo=timezone.utc)),  # type: ignore[arg-type]
        settings=GatewayIdentitySettings(
            enabled=True,
            allow_newuser_registration=True,
            web_user_tokens_enabled=True,
            web_user_token_ttl_days=7,
            web_user_invite_ttl_seconds=900,
            link_code_ttl_seconds=600,
            default_timezone="UTC",
            team_id=TEAM,
            web_chat_url="https://agents.example.test/webchat",
        ),
        people_directory=SimpleNamespace(record=lambda _person: True),  # type: ignore[arg-type]
    )
    request_context = GatewayRequestContextService(
        settings=GatewayRequestContextSettings(
            instance_name="gateway-schedules",
            team_id=TEAM,
            default_canonical_user_id=PERSON,
            default_display_name="Carol",
            default_timezone="UTC",
            heartbeat_source_id=None,
            users_enabled=True,
        ),
        identity=identity,
    )
    sessions = GatewaySessionService(
        repository=store.session_repository,
        id_generator=UuidGatewayIdGenerator(),
        authorizer=OwnershipPrivateResourceAuthorizer(),
        team_id=TEAM,
    )
    commands = _TeamCommands()
    application = GatewayScheduleApplication(
        settings=GatewayScheduleSettings(
            instance_name="gateway-schedules",
            response_route="gateway",
            user_display_name="Carol",
            request_timezone="UTC",
            default_session_key="session_carol",
            default_owner_canonical_user_id=PERSON,
            manager_unavailable_text="unavailable",
        ),
        sessions=sessions,
        request_context=request_context,
        delivery=GatewayDeliveryService(
            repository=store.delivery_repository,
            unit_of_work_factory=store,
        ),
        manager=SimpleNamespace(manager_id="manager"),  # type: ignore[arg-type]
        team_commands=commands,  # type: ignore[arg-type]
        id_generator=UuidGatewayIdGenerator(),
        person_changes=check,
    )
    return application, commands


@needs_cedar
@pytest.mark.asyncio
@pytest.mark.parametrize(("roles", "allowed"), [(("member",), False), (("admin",), True)])
async def test_only_an_administrator_may_change_system_schedules_with_authorization_on(
    tmp_path: Path, roles: tuple[str, ...], allowed: bool
) -> None:
    check = PersonChangeCheck(_config(tmp_path, authorization_enabled=True), _Memberships(roles))
    try:
        assert check.may_change(PERSON, SYSTEM_SCHEDULE_CHANGE_KIND) is allowed
        application, commands = _application(tmp_path, check, roles)
        carol_route = GatewayRequestRoute(channel_name="website", user_id=PERSON, chat_id="web-chat", canonical_user_id=PERSON)
        assert application.may_change_system_schedules(GatewayRequestRoute()) is allowed
        assert application.may_change_system_schedules(carol_route) is allowed

        await application.pause("hb_sched_team", paused_until="2026-09-26T00:00:00+00:00",
                                route=carol_route, expected_record_digest="a" * 64)
        await application.list(owner_wide=True)
    finally:
        check.close()

    # Commands carry no authority (their bodies are checked against the contract above):
    # the team services decide with the token's person
    # (test_the_team_services_decide_system_schedule_changes_from_current_roles).
    (pause, pause_body), (listing, _) = commands.commands
    assert (pause, listing) == ("schedules.pause", "schedules.list")
    assert pause_body == {"schedule_id": "hb_sched_team", "seen_version": "a" * 64,
                          "paused_until": "2026-09-26T00:00:00.000Z"}


@pytest.mark.asyncio
async def test_any_member_may_change_system_schedules_with_authorization_off(tmp_path: Path) -> None:
    check = PersonChangeCheck(_config(tmp_path, authorization_enabled=False), _Memberships(("member",)))
    application, commands = _application(tmp_path, check, ("member",))

    carol_route = GatewayRequestRoute(channel_name="website", user_id=PERSON, chat_id="web-chat", canonical_user_id=PERSON)
    await application.remove("hb_sched_team", route=carol_route, expected_record_digest="a" * 64)

    assert commands.commands[0][0] == "schedules.remove"


def _team_services_check(tmp_path: Path, roles: tuple[str, ...], *, authorization_enabled: bool) -> SystemScheduleCheck:
    from datetime import datetime, timezone

    config = _config(tmp_path, authorization_enabled=authorization_enabled)
    access = access_store_at(tmp_path)
    access.record_person(TeamPersonV1(team_id=TEAM, person_id=PERSON, person_ref="p-CarolCarolCarolCarolCa",
                                      standing=PersonStanding.ACTIVE, roles=roles,
                                      changed_at_utc=datetime.now(timezone.utc)))
    return SystemScheduleCheck(config, PeopleDirectory(access, TEAM))


@needs_cedar
@pytest.mark.parametrize(("roles", "allowed"), [(("member",), False), (("admin",), True)])
def test_the_team_services_decide_system_schedule_changes_from_current_roles(
    tmp_path: Path, roles: tuple[str, ...], allowed: bool
) -> None:
    check = _team_services_check(tmp_path, roles, authorization_enabled=True)
    try:
        # The command's roles do not count: the people copy's current roles do.
        assert check(CommandPerson(person_id=PERSON, team_id=TEAM, roles=("owner",))) is allowed
    finally:
        check.close()


def test_with_authorization_off_any_active_member_may_change_system_schedules(tmp_path: Path) -> None:
    check = _team_services_check(tmp_path, ("member",), authorization_enabled=False)

    assert check(CommandPerson(person_id=PERSON, team_id=TEAM, roles=("member",))) is True
    assert check(CommandPerson(person_id="user_unknown", team_id=TEAM, roles=("member",))) is False
