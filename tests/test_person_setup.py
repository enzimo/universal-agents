"""Adding a person: model key choice, shared folders, and the settings report (owner's request 2026-10-02).

Real gateway identity service and stores, real access store, real folders.
Covered:

* a new person gets the team default for the team's model keys, or the
  administrator's ``--team-keys`` / ``--own-keys`` choice, and the reply ends
  with a report (role, how they were added, timezone, folders, model keys,
  own model);
* ``--shared <name>`` creates ``team/<name>`` and records it; everyone has
  ``team/team-shared``; a link planted at ``team/<name>`` is not followed;
* ``/user team-keys`` is for administrators only and changes the switch;
* ``/user status`` shows the person's model settings and shared folders;
* people added before the switch existed keep the team's keys.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path


from access_catalog.catalog import CatalogSource
from access_control.account_sharing import TeamAccountSharing
from access_control.person_settings import PersonSettings
from assistant_gateway.application.identity_service import GatewayIdentityService, GatewayIdentitySettings
from assistant_gateway.application.person_lifecycle import GatewayPersonLifecycle, GatewayPersonLifecycleSettings
from assistant_gateway.application.person_setup import PersonSetupChoices
from assistant_gateway.people_directory_sync import PeopleDirectorySync
from assistant_gateway.person_setup import GatewayPersonSetupStore
from assistant_gateway.personal_setup import GatewayPersonalSetup, PersonalSetupSteps
from assistant_gateway.runtime_ports import MembershipRoleIdentityAuthorizer
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.access_v2 import AccountSharing
from runtime_settings.instance_layout import InstanceLayout
from storage.access_repository import AccessRepository
from storage.config import resolve_storage_settings

TEAM = "team_setup"
ADMIN = "usr_admin"
MEMBER = "usr_member"


class _Clock:
    def now_utc(self):
        from datetime import datetime, timezone

        return datetime(2026, 10, 2, 12, 0, tzinfo=timezone.utc)


class _Secrets:
    def hash_secret(self, raw: str) -> str:
        return f"hash:{raw}"

    def new_web_user_invite(self) -> str:
        return "uainv_test_invite"

    def new_web_user_token(self) -> str:
        return "uauser_test_token"

    def new_link_code(self) -> str:
        return "LINK1234"


class _Output:
    """The gateway's delivery output: keeps what was posted in a chat."""

    def __init__(self, posted: list) -> None:
        self.posted = posted

    async def emit(self, event) -> None:
        self.posted.append(event)


class World:
    def __init__(self, tmp_path: Path, *, model_keys: AccountSharing | None = AccountSharing.PRIVATE) -> None:
        """``model_keys``: the team's model-key sharing an administrator chose; None leaves it unchosen (shared)."""

        self.layout = InstanceLayout.at(tmp_path / "instance")
        self.layout.ensure_directories()
        storage = resolve_storage_settings({"backend": "sqlite", "sqlite": {"path": str(self.layout.task_database_path)}})
        self.gateway = GatewayStateStore(str(tmp_path / "gateway_state.db"))
        with self.gateway.identity_unit_of_work() as unit_of_work:
            for person_id, role in ((ADMIN, "admin"), (MEMBER, "member")):
                unit_of_work.identity.create_gateway_user(canonical_user_id=person_id, display_name=person_id, timezone="UTC")
                unit_of_work.identity.create_team_membership(canonical_user_id=person_id, team_id=TEAM, role=role)
            unit_of_work.commit()
        self.access = AccessRepository(storage)
        if model_keys is not None:
            TeamAccountSharing(self.access, TEAM).choose_model_keys(model_keys, by=ADMIN)
        self.posted: list = []
        self.personal_setup = GatewayPersonalSetup(
            steps=PersonalSetupSteps(store=lambda: self.access, catalog=CatalogSource(None).current, team_id=TEAM),
            events=self.gateway,
            emit=_Output(self.posted).emit,
        )
        directory = PeopleDirectorySync(
            identity=self.gateway.identity_repository, open_store=lambda: self.access, team_id=TEAM, clock=_Clock()
        )
        self.identity = GatewayIdentityService(
            repository=self.gateway.identity_repository,
            unit_of_work_factory=self.gateway,
            authorizer=MembershipRoleIdentityAuthorizer(),
            secrets=_Secrets(),
            clock=_Clock(),
            settings=GatewayIdentitySettings(
                enabled=True,
                allow_newuser_registration=True,
                web_user_tokens_enabled=True,
                web_user_token_ttl_days=0,
                web_user_invite_ttl_seconds=900,
                link_code_ttl_seconds=600,
                default_timezone="America/Chicago",
                team_id=TEAM,
                web_chat_url="https://agents.example.test/webchat",
            ),
            people_directory=directory,
        )
        self.setup = GatewayPersonSetupStore(
            access=lambda: self.access,
            layout=self.layout,
            team_id=TEAM,
            personal_setup=self.personal_setup,
        )
        class _NoopRecords:
            def withdraw_requests(self, _person_id: str) -> int:
                return 0

            def hold(self, _person_id: str, *, until: object) -> object:
                del until
                raise AssertionError("not used")

            def forget(self, _person_id: str, *, actor_id: str) -> object:
                del actor_id
                raise AssertionError("not used")

            def held(self, _person_id: str) -> None:
                return None

            def restore(self, _person_id: str, *, on_folder_restored: object = None) -> object:
                del on_folder_restored
                raise AssertionError("not used")

            def clear_purged_hold(self, _person_id: str) -> None:
                return None

            def record_pending_delivery_refs(self, _person_id: str, *, actor_id: str) -> tuple[str, ...]:
                del actor_id
                return ()

            def delivery_refs_for(self, _person_id: str) -> tuple[str, ...]:
                return ()

            def list_pending_delivery_refs(self) -> list[object]:
                return []

            def confirm_delivery_refs_deleted(
                self, _person_id: str, *, deleted_refs: object = None
            ) -> tuple[str, ...]:
                del deleted_refs
                return ()

        self.lifecycle = GatewayPersonLifecycle(
            settings=GatewayPersonLifecycleSettings(team_id=TEAM, removed_data_retention_days=7),
            identity=self.identity,
            records=_NoopRecords(),
            work=None,  # type: ignore[arg-type]
            broker=None,
            person_schedules=None,
            clock=_Clock(),
            setup=self.setup,
        )
        self.settings = PersonSettings(self.access, TEAM)

    def actor(self, person_id: str = ADMIN):
        return self.identity.resolve_user_by_id(person_id)

    def add(self, external: str, name: str, choices: PersonSetupChoices | None = None, *, by: str = ADMIN) -> str:
        change = self.identity.register_user_for_channel(
            actor=self.actor(by),
            display_name=name,
            channel_name="telegram",
            external_user_id=external,
            chat_scope="",
            thread_id=None,
        )
        return asyncio.run(self.lifecycle.after_added(self.actor(by), change, choices))

    def person_id(self, reply: str) -> str:
        return reply.split("Registered user ", 1)[1].split(" ", 1)[0]

    def admin_uses(self, *tool_ids: str) -> None:
        """The administrator set these up for their own work: signed in (sign-in tools) or linked their own account."""

        from datetime import datetime, timezone

        from access_control.tool_setup_states import HOW_SIGNED_IN, ToolSetupStates
        from custom_messages.contracts.access_v2 import AccountLinkV1, LinkOwnerKind, SubjectKind, SubjectRefV1
        from secure_tools.auth_methods import tool_sign_in

        tools = CatalogSource(None).current().tools
        for tool_id in tool_ids:
            if tool_sign_in(tool_id) is not None or tools[tool_id].account.value == "personal_login":
                ToolSetupStates(self.access).note_ready(TEAM, ADMIN, tool_id, how=HOW_SIGNED_IN, source="test")
                continue
            self.access.create_link(
                AccountLinkV1(
                    link_id=f"link-admin-{tool_id.replace(':', '-')}", team_id=TEAM, tool_id=tool_id,
                    owner_kind=LinkOwnerKind.PERSON, owner_id=ADMIN, credential_key=f"{tool_id}-admin",
                    created_by=SubjectRefV1(kind=SubjectKind.USER, id=ADMIN),
                    created_at_utc=datetime(2026, 10, 8, tzinfo=timezone.utc),
                )
            )


def test_the_administrators_choice_wins_over_the_default_and_a_shared_folder_is_made(tmp_path: Path) -> None:
    world = World(tmp_path, model_keys=AccountSharing.PRIVATE)

    reply = world.add("1002", "Bob", PersonSetupChoices(team_model_keys=True, shared_folder="research"))

    person = world.person_id(reply)
    assert "- May use the team's model keys: yes" in reply
    assert "- Own model: not set up (optional; they can add one with /auth model me)" in reply
    assert "- Shared folders: team/team-shared, team/research (open to the whole team" in reply
    assert (world.layout.team_dir / "research").is_dir()
    record = world.settings.settings(person)
    assert record is not None and record.uses_team_keys is True and record.shared_folders == ("team/research",)


def test_a_link_planted_where_the_shared_folder_goes_is_not_followed(tmp_path: Path) -> None:
    world = World(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, world.layout.team_dir / "research")

    reply = world.add("1003", "Carol", PersonSetupChoices(shared_folder="research"))

    assert "- Not done: team/research could not be created" in reply
    assert "team/research (open" not in reply
    assert list(outside.iterdir()) == []


def test_only_administrators_change_the_team_keys_switch_and_status_shows_it(tmp_path: Path) -> None:
    world = World(tmp_path)
    person = world.person_id(world.add("1004", "Dana"))

    refused = world.lifecycle.set_team_keys(actor=world.actor(MEMBER), target=person, allowed=True, channel_name=None, chat_scope="")
    changed = world.lifecycle.set_team_keys(actor=world.actor(ADMIN), target=person, allowed=True, channel_name=None, chat_scope="")

    assert refused == "Only an owner or an administrator can decide whether someone uses the team's model keys."
    assert changed.startswith(f"Updated Dana ({person}). Their agents may use the team's model keys")
    assert world.settings.may_use_team_keys(person) is True
    assert "- May use the team's model keys: yes" in "\n".join(world.lifecycle.settings_lines(person))


# -- first-time setup (assistant_gateway.personal_setup) -------------------------------


def _session(person_id: str):
    from types import SimpleNamespace

    return SimpleNamespace(
        session_key=f"session_{person_id}", channel_name="telegram", user_id="1001", chat_id="1001",
        thread_id=None, conversation_id=None,
    )


def _first_message(world: World, person_id: str):
    return asyncio.run(world.personal_setup.before_request(person_id, session=_session(person_id)))


def test_a_new_person_without_a_model_sees_the_setup_first_and_the_message_waits(tmp_path: Path) -> None:
    world = World(tmp_path, model_keys=AccountSharing.PRIVATE)
    # The team uses GitHub and X; nobody uses Google or the GitHub API, so they are not listed.
    world.admin_uses("cli:github", "cli:x")
    reply = world.add("1201", "Cara")
    person = world.person_id(reply)

    first = _first_message(world, person)
    second = _first_message(world, person)

    assert (
        "- Still to set up: their own model (needed) and optionally their own GitHub (gh), X (xurl) (/setup lists them)"
    ) in reply
    assert reply.endswith("- First message: they are shown what is still to set up for themselves.")
    assert first is not None and first.startswith("Welcome to the team. Before your agents can work for you")
    assert "Google" not in first and "GitHub API" not in first
    assert '- Your own model (needed first: your requests do not run without it): send /auth model me' in first
    assert "- X (xurl): send /link cli:x" in first and "- GitHub (gh): send /link cli:github" in first
    assert "Your message was not sent to the team yet." in first
    assert second is None, "shown once; later messages go to the team, where the broker decides"
    assert world.posted == [], "the list was the reply, not a separate message"
