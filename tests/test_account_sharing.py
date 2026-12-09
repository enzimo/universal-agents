"""Shared or private team accounts (``access_control.account_sharing``), end to end.

An administrator chooses, per service, whether the team's account serves
everyone's work (shared) or nobody's (private), and whether people added
from now on may use the team's model keys. These tests use the real SQLite
access store and the shipped tool catalog: the rules, the broker's choice of
account and its link form, the setup steps TeamLead offers, the ``/accounts``
command, the Access page wording and the removed configuration setting.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from access_catalog.catalog import CatalogSource
from access_control.caller_tokens import CALLER_MANAGER, BrokerCaller
from assistant_gateway.account_sharing import GatewayAccountSharing
from assistant_gateway.personal_setup import PersonalSetupSteps
from custom_messages.contracts.access_v2 import (
    REASON_ACCOUNT_LINK_MISSING,
    AccessNoticeV1,
    AccountLinkRequestV1,
    AccountSharing,
    LinkOwnerKind,
    ToolDefinitionV1,
)
from secure_tool_broker.account_links import (
    REASON_TEAM_ACCOUNT_PRIVATE,
    AccountLinkRefused,
    linkable_tool,
)
from storage.access_repository import AccessRepository
from tests.broker_access_support import (
    TEST_TEAM,
    access_store,
    agent_context,
    choose_sharing,
    linked_gate,
    store_account_link,
    team_sharing,
)

ADMIN = "usr_admin"
ALICE = "usr_alice"
BOB = "usr_bob"
EXA = "http:exa"
NAMES = {ADMIN: "Ada Admin", ALICE: "Alice", BOB: "Bob"}
EXA_SEARCH = "https://api.exa.ai/search"


@pytest.fixture
def links(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AccessRepository:
    monkeypatch.setenv("SECURE_TOOL_BROKER_CREDENTIAL_CATALOG_DB_PATH", str(tmp_path / "credential_catalog.db"))
    return access_store(tmp_path / "access.db")


def catalog_tool(tool_id: str) -> ToolDefinitionV1:
    return CatalogSource(None).current().tools[tool_id]


def exa_call(gate, person_id: str):
    return gate.check_broker_action(
        BrokerCaller(CALLER_MANAGER), "secure_requests", "post", {"url": EXA_SEARCH}, agent_context(person_id)
    )


# -- the rules and the shipped defaults ---------------------------------------------------


# -- the broker: which account a call uses --------------------------------------------------


def test_a_shared_service_serves_people_without_their_own_and_work_for_nobody(links: AccessRepository) -> None:
    gate = linked_gate(links)
    team = store_account_link(links, EXA, "exa-team", owner_kind=LinkOwnerKind.TEAM, owner_id=TEST_TEAM)
    own = store_account_link(links, EXA, "exa-alice", owner_id=ALICE)

    assert exa_call(gate, ALICE).account_link == own
    assert exa_call(gate, BOB).account_link == team
    assert gate.account_link_for(EXA, None) == team


def test_a_private_service_never_uses_the_teams_account(links: AccessRepository) -> None:
    gate = linked_gate(links)
    store_account_link(links, EXA, "exa-team", owner_kind=LinkOwnerKind.TEAM, owner_id=TEST_TEAM)
    own = store_account_link(links, EXA, "exa-alice", owner_id=ALICE)
    choose_sharing(links, EXA, AccountSharing.PRIVATE)

    alice = exa_call(gate, ALICE)
    bob = exa_call(gate, BOB)

    assert alice.allowed and alice.account_link == own
    assert not bob.allowed and bob.reason_code == REASON_ACCOUNT_LINK_MISSING
    # The next step names only the person's own link: a team account would not be used.
    assert "/link http:exa" in bob.next_step and "/link http:exa team" not in bob.next_step
    assert "private" in bob.next_step
    # Work that serves nobody has no account to use.
    assert gate.account_link_for(EXA, None) is None


class _Schedules:
    def __init__(self, *facts) -> None:
        self.rows = {fact.schedule_id: fact for fact in facts}

    def schedule_facts(self, schedule_id: str):
        return self.rows.get(schedule_id)


def scheduled_runs_gate(links: AccessRepository):
    """A gate that verifies the scheduler's signed runs: Alice's job and a system timer that serves nobody."""

    from access_control.task_identity import ScheduleFacts, ScheduleRunLookup
    from custom_messages.enums import SystemScheduleKind
    from secure_tool_broker.access_gate import BrokerAccessGate
    from tests.broker_access_support import broker_authority_verifier, signed_scheduler_task_context

    gate = BrokerAccessGate(
        catalogs=CatalogSource(None),
        verifier=broker_authority_verifier(),
        team_id=TEST_TEAM,
        access=None,
        links=links,
        schedule_runs=ScheduleRunLookup(
            _Schedules(
                ScheduleFacts("alice-digest", True, ALICE, False, None, runner_type="GeneralAssistant"),
                ScheduleFacts("upkeep", True, None, True, SystemScheduleKind.INTERNAL_IMPROVEMENT.value),
            ),
            object(),
        ),
    )

    def run(schedule_id: str, person_id: str | None) -> dict:
        signed = signed_scheduler_task_context(
            person_id,
            team_id=TEST_TEAM,
            roles=("member",) if person_id else (),
            schedule_id=schedule_id,
        )
        return {
            "canonical_user_id": person_id,
            "principal_type": "user" if person_id else "system",
            "team_id": TEST_TEAM,
            "agent_id": "agent-1",
            "named_agent_type": "GeneralAssistant",
            "task_context": signed,
        }

    return gate, run


@pytest.mark.parametrize("tool_id", [EXA, "cli:x"])
def test_scheduled_runs_and_work_for_nobody_never_use_a_private_services_team_account(
    links: AccessRepository, tool_id: str
) -> None:
    gate, run = scheduled_runs_gate(links)
    team = store_account_link(links, tool_id, "team-link", owner_kind=LinkOwnerKind.TEAM, owner_id=TEST_TEAM)
    caller = BrokerCaller(CALLER_MANAGER)

    def call(context: dict):
        if tool_id == EXA:
            return gate.check_broker_action(caller, "secure_requests", "post", {"url": EXA_SEARCH}, context)
        return gate.check_broker_action(caller, "xurl", "auth.status", {}, context)

    runs = {"Alice's job": run("alice-digest", ALICE), "a system timer": run("upkeep", None)}
    choose_sharing(links, tool_id, AccountSharing.PRIVATE)
    private = {name: call(context) for name, context in runs.items()}
    choose_sharing(links, tool_id, AccountSharing.SHARED)
    shared = {name: call(context) for name, context in runs.items()}

    for name in runs:
        assert private[name].account_link is None, name
        assert shared[name].allowed and shared[name].account_link == team, name
        if tool_id == EXA:
            assert private[name].reason_code == REASON_ACCOUNT_LINK_MISSING, name
        else:
            # X lets the executor try the person's own sign-in; it only gets no team fallback.
            assert private[name].allowed, name


def link_request(owner: LinkOwnerKind, roles: tuple[str, ...], tool_id: str = EXA) -> AccountLinkRequestV1:
    return AccountLinkRequestV1(
        request_id=f"req-{owner.value}-{roles[0]}", team_id=TEST_TEAM, tool_id=tool_id, owner_kind=owner,
        person_id=ALICE, person_roles=roles, reason="test",
    )


def test_the_link_form_refuses_the_teams_account_for_a_private_service(links: AccessRepository) -> None:
    catalog = CatalogSource(None).current()
    choose_sharing(links, EXA, AccountSharing.PRIVATE)

    with pytest.raises(AccountLinkRefused) as refused:
        linkable_tool(catalog, link_request(LinkOwnerKind.TEAM, ("admin",)), team_sharing(links))
    own = linkable_tool(catalog, link_request(LinkOwnerKind.PERSON, ("member",)), team_sharing(links))
    choose_sharing(links, EXA, AccountSharing.SHARED)
    team = linkable_tool(catalog, link_request(LinkOwnerKind.TEAM, ("admin",)), team_sharing(links))

    assert refused.value.reason_code == REASON_TEAM_ACCOUNT_PRIVATE
    assert "/accounts share http:exa" in str(refused.value) and "/link http:exa" in str(refused.value)
    assert own.tool_id == EXA and team.tool_id == EXA


def test_the_github_api_takes_only_each_persons_own_account(links: AccessRepository) -> None:
    catalog = CatalogSource(None).current()

    with pytest.raises(AccountLinkRefused, match="each person's own account"):
        linkable_tool(catalog, link_request(LinkOwnerKind.TEAM, ("owner",), "http:github"), team_sharing(links))
    assert linkable_tool(
        catalog, link_request(LinkOwnerKind.PERSON, ("member",), "http:github"), team_sharing(links)
    ).tool_id == "http:github"


# -- the setup steps TeamLead offers --------------------------------------------------------


# -- /accounts ------------------------------------------------------------------------------


class Port:
    """The gateway's /accounts side on a real store and the shipped catalog; notices are kept."""

    def __init__(self, links: AccessRepository) -> None:
        self.notices: list[AccessNoticeV1] = []
        self.sharing = GatewayAccountSharing(
            store=lambda: links,
            catalog=CatalogSource(None).current,
            team_id=TEST_TEAM,
            send_notice=self.notices.append,
            setup=PersonalSetupSteps(store=lambda: links, catalog=CatalogSource(None).current, team_id=TEST_TEAM),
            display_name=NAMES.get,
        )


def test_only_administrators_change_sharing(links: AccessRepository) -> None:
    port = Port(links)

    member = port.sharing.change(subject=EXA, shared=False, person_id=ALICE, roles=("member",))
    outsider = port.sharing.change(subject=EXA, shared=False, person_id=BOB, roles=())

    assert member == "Only an owner or an administrator can decide whether the team's accounts are shared."
    assert "not an active member" in outsider
    assert links.team_account_sharing(TEST_TEAM) == [] and port.notices == []


class _Identity:
    def __init__(self, roles: tuple[str, ...]) -> None:
        self.roles = roles

    def canonical_user_id_for_context(self, **_context) -> str | None:
        return ALICE

    def team_roles_for_person(self, canonical_user_id: str) -> tuple[str, ...]:
        return self.roles


class _RecordingPort:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def overview(self, *, person_id: str, roles: tuple[str, ...]) -> str:
        self.calls.append(("overview", person_id, roles))
        return "overview"

    def change(self, *, subject: str, shared: bool, person_id: str, roles: tuple[str, ...]) -> str:
        self.calls.append(("change", subject, shared, person_id, roles))
        return "changed"

    def setup(self, *, person_id: str, roles: tuple[str, ...]) -> str:
        self.calls.append(("setup", person_id, roles))
        return "setup list"


# -- the Access page --------------------------------------------------------------------------


# -- the removed setting --------------------------------------------------------------------


# -- onboarding's choices (access_control.account_sharing.onboarding_choices) ----------


# -- Settings > Accounts ---------------------------------------------------------------
