"""Keys typed during onboarding become the team's linked accounts at gateway start.

Onboarding writes the Exa and Brave keys to a private hand-over file (never to
team.env); at start the gateway sends them on the broker's gateway-only route
for the person who onboarded; the broker stores them in the team's credential
collection and links them, and the gateway deletes the file and tells
administrators. A key that could not be linked stays in the file.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from pathlib import Path

import pytest

from assistant_gateway.http_secure_broker import HttpGatewaySecureBroker
from assistant_gateway.onboarding_account_keys import (
    OnboardingAccountKeyHandover,
    keys_from_answers,
    read_handover,
    write_handover,
)
from custom_messages.contracts.access_v2 import AccessNoticeKind, AccessNoticeV1, LinkOwnerKind, LinkPurpose
from runtime_settings.instance_layout import InstanceLayout
from secure_tool_broker.credential_catalog import load_catalog
from secure_tool_broker.credential_catalog_store import CredentialOwnerScope
from secure_tool_broker.model_key_page import model_key_reports, team_model_key_store
from access_catalog.catalog import CatalogSource
from access_control.account_sharing import TeamAccountSharing
from custom_messages.contracts.access_v2 import AccountSharing
from tests.broker_access_support import TEST_TEAM, caller_token
from tests.broker_web_support import build_gate, fake_sealbox, isolate_credentials, start_broker, work_for

EXA_KEY = "typed-exa-key-value"
BRAVE_KEY = "typed-brave-key-value"
NOW = datetime(2026, 9, 26, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def instance(tmp_path: Path) -> Path:
    root = tmp_path / "instance"
    InstanceLayout.at(root).ensure_directories()
    return root


@pytest.fixture
def broker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    isolate_credentials(tmp_path, monkeypatch)
    # One model key store and report record per broker process; each test is a
    # fresh broker, so its routes must not keep an earlier test's store.
    team_model_key_store.cache_clear()
    model_key_reports.cache_clear()
    held = fake_sealbox(monkeypatch)
    running, stop = start_broker(build_gate(tmp_path), monkeypatch)
    running.sealbox = held  # type: ignore[attr-defined]
    yield running
    stop()


def _gateway_broker(running) -> HttpGatewaySecureBroker:
    from access_control.caller_tokens import CALLER_GATEWAY

    return HttpGatewaySecureBroker(
        internal_base_url=running.base_url, public_base_url=running.base_url, token=caller_token(CALLER_GATEWAY)
    )


def _handover(instance: Path, running, *, roles, notices: list, retry_delays=(0.0,)) -> OnboardingAccountKeyHandover:
    return OnboardingAccountKeyHandover(
        instance_root=instance,
        team_id=TEST_TEAM,
        broker=_gateway_broker(running),
        roles_of=lambda person_id: roles if person_id == "owner-1" else None,
        send_notice=notices.append,
        # The gateway and the broker open the same access store.
        store=lambda: running.gate.links,
        catalog=lambda: running.gate.catalog,
        now=lambda: NOW,
        retry_delays=retry_delays,
    )


def test_the_hand_over_file_is_private_and_merges_new_keys(instance: Path) -> None:
    write_handover(instance, team_id=TEST_TEAM, person_id="owner-1", keys={"http:exa": "first"})
    path = write_handover(
        instance, team_id=TEST_TEAM, person_id="owner-1", keys=keys_from_answers({"brave_search_api_key": " b "})
    )

    assert path == InstanceLayout.at(instance).onboarding_account_keys_path
    assert (path.stat().st_mode & 0o777) == 0o600
    assert InstanceLayout.at(instance).workspaces_dir not in path.parents, "agents cannot reach it"
    handover = read_handover(instance)
    assert handover is not None and handover.keys == {"http:exa": "first", "http:brave-search": "b"}
    assert "first" not in repr(handover), "values stay out of repr and logs"
    assert write_handover(instance, team_id=TEST_TEAM, person_id="owner-1", keys={}) is None


@pytest.mark.asyncio
async def test_gateway_start_links_the_keys_for_the_team_and_deletes_the_file(
    instance: Path, broker, monkeypatch, caplog
) -> None:
    write_handover(instance, team_id=TEST_TEAM, person_id="owner-1", keys={"http:exa": EXA_KEY, "http:brave-search": BRAVE_KEY})
    notices: list[AccessNoticeV1] = []
    caplog.set_level(logging.DEBUG)

    await _handover(instance, broker, roles=("owner",), notices=notices).run(asyncio.Event())

    assert not InstanceLayout.at(instance).onboarding_account_keys_path.exists()
    for tool_id in ("http:exa", "http:brave-search"):
        link = broker.gate.links.active_link(
            TEST_TEAM, tool_id, LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.ACCOUNT
        )
        assert link is not None and link.created_by.id == "owner-1"
    assert set(load_catalog(scope=CredentialOwnerScope.team(TEST_TEAM)).credentials) == {
        "http-exa-team",
        "http-brave-search-team",
    }
    assert sorted(broker.sealbox.values()) == sorted([EXA_KEY, BRAVE_KEY]), "the values are only in the store"
    [notice] = notices
    assert notice.kind is AccessNoticeKind.ONBOARDING_KEYS_LINKED and notice.recipient_roles == ("admin",)
    assert notice.title == "Exa and Brave keys from onboarding were linked for the team"
    assert "event=onboarding_keys_linked" in caplog.text
    for secret in (EXA_KEY, BRAVE_KEY):
        assert secret not in caplog.text and secret not in notice.summary

    # The linked key is what a later Exa search carries.
    from custom_tools.exa_tools import exa_search

    work_for(monkeypatch, "user-1")
    broker.answer_with({"results": []})
    assert exa_search(query="after onboarding")["status"] == "success"
    assert next(v for k, v in broker.sent[-1].headers.items() if k.lower() == "x-api-key") == EXA_KEY


@pytest.mark.asyncio
async def test_keys_stay_in_the_file_when_the_person_is_not_an_administrator(instance: Path, broker, caplog) -> None:
    write_handover(instance, team_id=TEST_TEAM, person_id="owner-1", keys={"http:exa": EXA_KEY})
    notices: list = []

    await _handover(instance, broker, roles=("member",), notices=notices).run(asyncio.Event())

    handover = read_handover(instance)
    assert handover is not None and handover.keys == {"http:exa": EXA_KEY}, "kept for the next start"
    assert (
        broker.gate.links.active_link(TEST_TEAM, "http:exa", LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.ACCOUNT)
        is None
    )
    assert notices == []
    assert "event=onboarding_key_not_linked tool_id=http:exa reason_code=account_link_team_admin_required" in caplog.text
    assert EXA_KEY not in caplog.text


@pytest.mark.asyncio
async def test_onboarding_model_keys_become_the_teams_keys_only_for_an_administrator(instance: Path, broker, caplog) -> None:
    from custom_messages.contracts.access_v2 import OnboardingModelKeyV1
    from custom_messages.endpoints import EndpointKind

    model_key = OnboardingModelKeyV1(
        address="https://openrouter.ai/api/v1", kind=EndpointKind.OPENAI_COMPATIBLE, model_id="deepseek/x", value="sk-onboarding-key-001"
    )
    write_handover(instance, team_id=TEST_TEAM, person_id="owner-1", keys={}, model_keys=[model_key])

    member_notices: list = []
    await _handover(instance, broker, roles=("member",), notices=member_notices).run(asyncio.Event())

    waiting = read_handover(instance)
    assert waiting is not None and set(waiting.model_keys) == {"https://openrouter.ai"}, "kept for the next start"
    assert team_model_key_store(TEST_TEAM).entries() == ()

    notices: list = []
    await _handover(instance, broker, roles=("owner",), notices=notices).run(asyncio.Event())

    stored = team_model_key_store(TEST_TEAM).get("https://openrouter.ai")
    assert stored is not None and stored.key == "sk-onboarding-key-001" and stored.tested_model_id == "deepseek/x"
    assert not InstanceLayout.at(instance).onboarding_account_keys_path.exists()
    [notice] = notices
    assert "openrouter.ai" in notice.title and "/auth model" in notice.summary
    assert "sk-onboarding-key-001" not in caplog.text


# -- the sharing choices made on the Secrets page (access_control.account_sharing) ---------


def _tool(tool_id: str):
    return CatalogSource(None).current().tools[tool_id]


@pytest.mark.asyncio
async def test_a_private_service_key_becomes_the_administrators_own_and_serves_only_their_work(
    instance: Path, broker, monkeypatch, caplog
) -> None:
    write_handover(
        instance,
        team_id=TEST_TEAM,
        person_id="owner-1",
        keys={"http:exa": EXA_KEY, "http:brave-search": BRAVE_KEY},
        sharing={"http:exa": AccountSharing.PRIVATE, "model_keys": AccountSharing.PRIVATE},
    )
    notices: list[AccessNoticeV1] = []
    caplog.set_level(logging.DEBUG)

    await _handover(instance, broker, roles=("owner",), notices=notices).run(asyncio.Event())

    sharing = TeamAccountSharing(broker.gate.links, TEST_TEAM)
    assert sharing.for_tool(_tool("http:exa")) is AccountSharing.PRIVATE
    assert sharing.model_keys() is AccountSharing.PRIVATE
    links = broker.gate.links
    own = links.active_link(TEST_TEAM, "http:exa", LinkOwnerKind.PERSON, "owner-1", purpose=LinkPurpose.ACCOUNT)
    assert (
        own is not None
        and links.active_link(TEST_TEAM, "http:exa", LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.ACCOUNT) is None
    )
    assert (
        links.active_link(TEST_TEAM, "http:brave-search", LinkOwnerKind.TEAM, TEST_TEAM, purpose=LinkPurpose.ACCOUNT)
        is not None
    )
    assert "http-exa-personal" in load_catalog(scope=CredentialOwnerScope.user("owner-1")).credentials
    assert not InstanceLayout.at(instance).onboarding_account_keys_path.exists()
    team_notice, own_notice = notices
    assert team_notice.recipient_roles == ("admin",) and team_notice.title.startswith("Brave key from onboarding")
    assert own_notice.recipient_person_id == "owner-1"
    assert own_notice.title == "Exa key from onboarding was saved as your own"
    assert "event=onboarding_sharing_recorded" in caplog.text and "event=onboarding_keys_linked_own" in caplog.text
    assert EXA_KEY not in caplog.text and EXA_KEY not in own_notice.summary

    # The administrator's searches carry their key; someone else's have no Exa account.
    from custom_tools.exa_tools import exa_search

    work_for(monkeypatch, "owner-1")
    broker.answer_with({"results": []})
    assert exa_search(query="mine")["status"] == "success"
    assert next(v for k, v in broker.sent[-1].headers.items() if k.lower() == "x-api-key") == EXA_KEY
    sent = len(broker.sent)
    work_for(monkeypatch, "user-1")
    refused = exa_search(query="theirs")
    assert refused["status"] == "error" and "/link http:exa" in str(refused)
    assert len(broker.sent) == sent, "nothing reached Exa for the other person"


# -- the first Status check after onboarding (assistant_gateway.status_page) --------------


class _SlowLinking:
    """The gateway's broker client; linking takes as long as the real hand-over (0.1-1.1 s were measured)."""

    def __init__(self, client: HttpGatewaySecureBroker, seconds: float, events: list[str]) -> None:
        self._client = client
        self._seconds = seconds
        self._events = events

    def __getattr__(self, name: str):
        return getattr(self._client, name)

    async def link_onboarding_account_keys(self, request):
        await asyncio.sleep(self._seconds)
        try:
            return await self._client.link_onboarding_account_keys(request)
        finally:
            self._events.append("hand-over sent")


async def _first_start_with_a_model_key(instance: Path, running, *, roles: tuple[str, ...]):
    """The gateway's start-up access work after onboarding left a model key; returns the events and stored notices."""

    from types import SimpleNamespace

    from assistant_gateway import gateway as gateway_module
    from assistant_gateway.config import GatewayInstanceConfig
    from assistant_gateway.status_page import StatusPage
    from custom_messages.contracts.access_v2 import OnboardingModelKeyV1
    from custom_messages.contracts.control_v1 import AgentStatus
    from custom_messages.enums import MessageMetaType
    from custom_messages.endpoints import EndpointKind
    from storage.access_repository import AccessRepository

    address ="https://openrouter.ai/api/v1"
    config = GatewayInstanceConfig.create(
        instance_name="first-start", instance_root=str(instance), team_id=TEST_TEAM, timezone="UTC"
    )
    config.llm.provider, config.llm.model_id, config.llm.litellm_api_base = "litellm", "deepseek/x", address
    config.authorization.enabled = False
    model_key = OnboardingModelKeyV1(
        address=address, kind=EndpointKind.OPENAI_COMPATIBLE, model_id="deepseek/x", value="sk-onboarding-key-001"
    )
    write_handover(instance, team_id=TEST_TEAM, person_id="owner-1", keys={}, model_keys=[model_key])
    client = _gateway_broker(running)
    events: list[str] = []

    async def model_key_status() -> dict:
        saved = team_model_key_store(TEST_TEAM).get("https://openrouter.ai") is not None
        events.append(f"checked, key {'saved' if saved else 'not saved'}")
        return await client.get_model_key_status()

    lead = AgentStatus(
        self_id="lead-1", team_id=TEST_TEAM, named_agent_type="TeamArchitect", name="Nova", is_paused=False,
        agent_role="lead", is_team_lead=True, status_type=MessageMetaType.RESPONSE,
    )
    notices = AccessRepository(config.manager_storage_settings)
    page = StatusPage(
        config=config, model_key_status=model_key_status, agent_statuses=lambda: [lead],
        send_notice_once=notices.create_notice_if_absent,
    )

    async def nothing_to_recover() -> int:
        return 0

    inbox = SimpleNamespace(
        person=lambda person_id: SimpleNamespace(roles=roles) if person_id == "owner-1" else None,
        send_notice=lambda notice: None,
        access_store=lambda: running.gate.links,
        catalog=lambda: running.gate.catalog,
    )
    idle = SimpleNamespace(
        recover_unwatched=nothing_to_recover,
        resend_kept_results=nothing_to_recover,
        recover_collections=nothing_to_recover,
    )
    stop = asyncio.Event()
    # The gateway's start-up access work, started as the gateway starts it.
    tasks = gateway_module._access_maintenance_tasks(
        SimpleNamespace(instance_root=str(instance), manager=config.manager, authorization=config.authorization),
        access_inbox=inbox,
        broker=_SlowLinking(client, 0.3, events),
        tool_setups=idle,
        credential_workflow=idle,
        status_page=page,
        stop_event=stop,
    )
    try:

        async def first_check() -> None:
            while not any(event.startswith("checked") for event in events):
                await asyncio.sleep(0.01)

        await asyncio.wait_for(first_check(), timeout=20)
    finally:
        stop.set()
        await asyncio.gather(*tasks, return_exceptions=True)
    stored = notices.notices_for(TEST_TEAM, person_id="owner-1", roles=("admin",))
    return events, [notice for notice, _read in stored]
