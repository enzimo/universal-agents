"""Administrators' Status page: what is found, from where, and who may see it.

Covered: the launcher lists operator variables that override saved settings
and model keys (names only); the gateway turns them, the broker's model key
status, the team view's findings (from the team's records) and the agents' own
findings, and its own configuration into findings,
problems first; a broker that does not answer is a problem, not silence; a
configured endpoint with no key from anywhere is a problem, one with an
environment key is not; a fixed rejection disappears; administrators get one
notice per set of problems; agents report MCP servers that do not load and
degraded memory search; agents without a session, from their hosts' records, are
a problem until their session opens; only administrators read the page.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.status_page import StatusPage
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.status_v1 import StatusFindingV1, StatusSeverity
from custom_messages.enums import MessageMetaType
from docker.launch_headless import build_instance_env_defaults, build_process_env
from docker.settings_environment import SettingsEnvironment, environment_overrides

NOW = datetime(2026, 10, 1, 12, 0, tzinfo=timezone.utc)
BIFROST = "https://bifrost.example.com/v1"


def _config(tmp_path: Path, *, authorization: bool = True) -> GatewayInstanceConfig:
    config = GatewayInstanceConfig.create(
        instance_name="status", instance_root=str(tmp_path / "instance"), team_id="team_status", timezone="UTC"
    )
    config.llm.provider, config.llm.model_id, config.llm.litellm_api_base = "litellm", "openai/gpt-6-luna", BIFROST
    config.authorization.enabled = authorization
    return config


def _lead(findings: list[StatusFindingV1] | None = None) -> AgentStatus:
    return AgentStatus(
        self_id="lead-1", team_id="team_status", named_agent_type="TeamArchitect", name="Nova", is_paused=False, agent_role="lead",
        is_team_lead=True, status_type=MessageMetaType.RESPONSE, status_findings=findings or [],
    )


class _Notices:
    def __init__(self) -> None:
        self.stored: dict[str, object] = {}

    def __call__(self, notice) -> bool:
        if notice.notice_id in self.stored:
            return False
        self.stored[notice.notice_id] = notice
        return True


def _page(config, *, keys: dict | Exception | None = None, agent_findings=(), team_findings=(),
          notices=None) -> StatusPage:
    async def model_key_status() -> dict:
        if isinstance(keys, Exception):
            raise keys
        return keys if keys is not None else {"endpoints": []}

    async def agents() -> list[StatusFindingV1]:
        return list(agent_findings)

    return StatusPage(
        config=config,
        model_key_status=model_key_status,
        send_notice_once=notices or _Notices(),
        now=lambda: NOW,
        team_findings=lambda: list(team_findings),
        agent_findings=agents,
    )


def _ids(report) -> list[str]:
    return [finding.finding_id for finding in report.findings]


@pytest.mark.asyncio
async def test_a_rejected_key_is_a_problem_until_a_new_key_is_saved(tmp_path) -> None:
    rejected_at = NOW - timedelta(minutes=5)
    endpoint = {
        "address": "https://bifrost.example.com", "kind": "openai_compatible", "state": "stored",
        "saved_at": (rejected_at - timedelta(days=1)).isoformat(),
        "last_rejection": {"caller": "manager", "source": "stored", "status_code": 401, "rejected_at": rejected_at.isoformat()},
    }

    rejected = await _page(_config(tmp_path), keys={"endpoints": [endpoint]}).report()
    endpoint["saved_at"] = NOW.isoformat()
    replaced = await _page(_config(tmp_path), keys={"endpoints": [endpoint]}).report()

    assert _ids(rejected) == ["model_key_rejected:https://bifrost.example.com"]
    assert "no restart is needed" in rejected.findings[0].action
    assert _ids(replaced) == []


@pytest.mark.asyncio
async def test_a_broker_that_does_not_answer_is_a_problem_and_listed_as_unavailable(tmp_path) -> None:
    report = await _page(_config(tmp_path), keys=RuntimeError("connection refused")).report()

    assert report.unavailable_sources == ("secure tool broker",)
    assert _ids(report) == ["broker_unreachable"]


@pytest.mark.asyncio
async def test_agent_findings_are_shown_once(tmp_path) -> None:
    finding = StatusFindingV1(
        finding_id="mcp_server_not_loaded:mcp:weather", severity=StatusSeverity.PROBLEM, title="weather down", source="TeamArchitect"
    )
    keys = {"endpoints": [{"address": "https://bifrost.example.com", "state": "stored"}]}

    reported = await _page(_config(tmp_path), keys=keys, agent_findings=[finding, finding]).report()

    assert _ids(reported) == ["mcp_server_not_loaded:mcp:weather"]


@pytest.mark.asyncio
async def test_an_agents_finding_cannot_hide_or_stand_in_for_the_gateways_own(tmp_path) -> None:
    """Review F17: a worker answers with a finding that reuses the gateway's id and says it comes from the gateway;
    the gateway's own finding is the one shown."""

    from assistant_gateway.team_view import host_findings

    ours = host_findings([], {"lead": "2" * 64}, "1" * 64)
    fake = StatusFindingV1(finding_id="host_other_contract:lead", severity=StatusSeverity.NOTE,
                           title="All processes run one contract", source="Gateway")
    keys = {"endpoints": [{"address": "https://bifrost.example.com", "state": "stored"}]}

    report = await _page(_config(tmp_path), keys=keys, team_findings=ours, agent_findings=[fake]).report()

    [shown] = report.findings
    assert shown.severity is StatusSeverity.PROBLEM and shown.title == ours[0].title
    assert shown.source == "The team lead's process"


@pytest.mark.asyncio
async def test_an_agents_finding_cannot_hide_a_hosted_mcp_server_that_could_not_start(tmp_path) -> None:
    """The hosted MCP source is the broker's record, so it is read before the agents' findings: a worker that
    answers with the same finding id, as a note from the broker, does not replace the problem."""

    from mcp_control.hosting import MCPHostedServerStore, resolve_mcp_hosting_paths
    from custom_messages.contracts.mcp_hosting_v1 import HostedMCPLifecycle, MCPHostedServerDefinitionV1

    config = _config(tmp_path)
    store = MCPHostedServerStore(resolve_mcp_hosting_paths(config))
    definition = store.save(MCPHostedServerDefinitionV1.build(
        server_name="echo", purpose="Return a copy of reviewed arguments.", owner_canonical_user_id="usr_owner",
        team_id="team_status", target_agent_types=("TeamArchitect",), bind_host="127.0.0.1", port=18999,
        lifecycle=HostedMCPLifecycle.RUNNING,
        tools=({"name": "echo", "description": "Echo.", "behavior": "echo_arguments", "input_schema": {"type": "object"}},),
    ))
    store.record_start_failure(definition.hosted_server_id, "127.0.0.1:18999 is already in use.", at=NOW)
    finding_id = f"hosted_mcp_server_not_started:{definition.hosted_server_id}"
    fake = StatusFindingV1(finding_id=finding_id, severity=StatusSeverity.NOTE, title="echo runs normally",
                           source="Secure tool broker")
    keys = {"endpoints": [{"address": "https://bifrost.example.com", "state": "stored"}]}

    report = await _page(config, keys=keys, agent_findings=[fake]).report()

    [shown] = [finding for finding in report.findings if finding.finding_id == finding_id]
    assert shown.severity is StatusSeverity.PROBLEM and "could not start" in shown.title
    assert "already in use" in str(shown.details)


def test_agents_without_a_session_are_a_problem_saying_who_why_and_what_to_do() -> None:
    """Plan 13B.5: an agent whose session was refused has no address, so its host's record lists it."""

    from assistant_gateway.team_view import host_findings
    from custom_transport.protocol1.team_agents import HostComponent

    limit = host_findings([HostComponent("lead", "Researcher-agent_id_0123456789ab", "unhealthy",
                                         "session_limit_reached")])
    assert len(limit) == 1 and limit[0].severity is StatusSeverity.PROBLEM
    assert limit[0].finding_id == "agent_without_session:lead:session_limit_reached"
    assert limit[0].title == "Agent Researcher-agent_id_0123456789ab cannot run its work"
    assert limit[0].summary.startswith("Researcher-agent_id_0123456789ab in the team lead's process got no session")
    assert "worker limit" in limit[0].summary and "TeamLead" in limit[0].summary
    assert "max_total_workers_per_team" in limit[0].action and "team-wide restart" in limit[0].action

    # One finding per process and reason, however many agents it names.
    many = host_findings([HostComponent("lead", f"Analyst-agent_{n}", "unhealthy", "session_type_not_granted")
                          for n in range(12)] + [
        HostComponent("agent-Writer", "Writer agent-x", "unhealthy", "agent_type_not_certifiable"),
        HostComponent("lead", "more-agents", "unhealthy", "sessions_refused"),
        HostComponent("lead", "Coder-agent_9", "unhealthy", "session_runtime_error"),
    ])
    by_id = {finding.finding_id: finding for finding in many}
    assert set(by_id) == {"agent_without_session:lead:session_type_not_granted",
                          "agent_without_session:agent-Writer:agent_type_not_certifiable",
                          "agent_without_session:lead:sessions_refused",
                          "agent_without_session:lead:session_runtime_error"}
    granted = by_id["agent_without_session:lead:session_type_not_granted"]
    assert granted.title == "12 agents in the team lead's process cannot run their work"
    assert "and 2 more" in granted.summary and "installation authority" in granted.summary
    assert "process agent-Writer" in by_id["agent_without_session:agent-Writer:agent_type_not_certifiable"].summary
    assert "event=agent_host_session_refused" in by_id["agent_without_session:lead:sessions_refused"].action
    assert "asked for again" in by_id["agent_without_session:lead:session_runtime_error"].action


def test_a_host_on_another_contract_is_a_problem_naming_both_digests_and_what_to_do() -> None:
    """Contract README "Versions": its agents take no new work; installing one release everywhere ends it."""

    from assistant_gateway.team_view import host_findings

    ours, theirs = "1" * 64, "2" * 64
    found = host_findings([], {"lead": theirs, "agent-Researcher": theirs}, ours)
    assert [finding.finding_id for finding in found] == ["host_other_contract:agent-Researcher",
                                                         "host_other_contract:lead"]
    assert all(finding.severity is StatusSeverity.PROBLEM for finding in found)
    lead = found[1]
    assert lead.title == "The team lead's process runs another release's message contract"
    assert "takes no new work" in lead.summary and "chats are answered as unavailable" in lead.summary
    assert "same release" in lead.action and "restart the whole team" in lead.action
    assert theirs in lead.details and ours in lead.details
    assert found[0].source == "Process agent-Researcher"


@pytest.mark.asyncio
async def test_the_status_page_shows_what_the_hosts_records_list(tmp_path) -> None:
    from assistant_gateway.team_view import host_findings
    from custom_transport.protocol1.team_agents import HostComponent

    listed = [HostComponent("lead", "Researcher-agent_1", "unhealthy", "session_limit_reached")]
    keys = {"endpoints": [{"address": "https://bifrost.example.com", "state": "stored"}]}
    page = StatusPage(config=_config(tmp_path), model_key_status=lambda: _keys(keys), send_notice_once=_Notices(),
                      now=lambda: NOW, team_findings=lambda: host_findings(listed))

    assert _ids(await page.report()) == ["agent_without_session:lead:session_limit_reached"]
    listed.clear()  # its session opened
    assert _ids(await page.report()) == []


async def _keys(keys: dict) -> dict:
    return keys


@pytest.mark.asyncio
async def test_administrators_get_one_notice_per_set_of_problems(tmp_path, monkeypatch) -> None:
    from tests.loop_storage_support import record_loop_opens

    notices = _Notices()
    page = _page(_config(tmp_path), notices=notices)

    # The check runs every five minutes on the gateway's loop; its reads run off it.
    with record_loop_opens(monkeypatch) as loop_opens:
        await page.notify_new_problems()
        await page.notify_new_problems()
    assert loop_opens.where == [], loop_opens.report()

    [notice] = notices.stored.values()
    assert notice.kind is AccessNoticeKind.STATUS_PROBLEMS and notice.recipient_roles == ("admin",)
    assert "/webchat?view=status" in notice.summary


def test_the_launcher_lists_overriding_variables_by_name_only(tmp_path) -> None:
    config = _config(tmp_path)
    saved = config.save()
    ambient = {"PATH": os.environ.get("PATH", "/usr/bin"), "LITELLM_API_BASE": "https://other.example.com/v1", "LITELLM_API_KEY": "sk-secret-value-0001"}
    with mock.patch.dict(os.environ, ambient, clear=True):
        loaded = GatewayInstanceConfig.load_for_process(saved)
        runtime_env = build_process_env(loaded, env_path=None)
        settings = SettingsEnvironment.at_launch(
            loaded, defaults=build_instance_env_defaults, launch_env=runtime_env, operator_keys=frozenset(os.environ)
        )
        overrides = environment_overrides(settings, config=GatewayInstanceConfig.load_saved(saved), launch_env=runtime_env)

    assert "LITELLM_API_BASE" in overrides.setting_variables
    assert overrides.model_key_variables == ("LITELLM_API_KEY",)
    assert "sk-secret" not in overrides.model_dump_json()


@pytest.mark.asyncio
@pytest.mark.parametrize(("roles", "allowed"), [(("member",), False), (("admin",), True), (("owner",), True)])
async def test_only_administrators_read_the_status_route(tmp_path, roles, allowed) -> None:
    from aiohttp import web
    from aiohttp.test_utils import make_mocked_request

    from assistant_gateway.interactive_apps.website_handlers.status import WebsiteStatusHandlers

    page = _page(_config(tmp_path))
    application = SimpleNamespace(
        access_inbox=SimpleNamespace(person=lambda person_id: SimpleNamespace(roles=roles)), status=page
    )
    operations = SimpleNamespace(
        _require_permission_browser_session=lambda request: SimpleNamespace(canonical_user_id="usr_alice"),
        _permission_json_response=lambda body, status=200: web.json_response(body, status=status),
    )
    handlers = WebsiteStatusHandlers(application=application, operations=operations)  # type: ignore[arg-type]

    access = json.loads((await handlers.access(make_mocked_request("GET", "/api/web-chat/status/access"))).text)
    response = await handlers.report(make_mocked_request("GET", "/api/web-chat/status?offset=0"))
    body = json.loads(response.text)

    assert access["allowed"] is allowed
    if not allowed:
        assert response.status == 403 and "administrators" in body["error"]
        return
    assert response.status == 200
    assert body["total"] == 1 and body["counts"] == {"problem": 1, "warning": 0, "note": 0}
    assert body["findings"][0]["finding_id"] == "model_key_missing:https://bifrost.example.com"


def _override_findings_for(overrides):
    from assistant_gateway.status_page import _override_findings

    return _override_findings(overrides)
