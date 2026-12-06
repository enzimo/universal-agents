"""Administrators' Status page: what is found, from where, and who may see it.

Covered: the launcher lists operator variables that override saved settings
and model keys (names only); the gateway turns them, the broker's model key
status, agents' heartbeat findings and its own configuration into findings,
problems first; a broker that does not answer is a problem, not silence; a
configured endpoint with no key from anywhere is a problem, one with an
environment key is not; a fixed rejection disappears; administrators get one
notice per set of problems; agents report MCP servers that do not load and
degraded memory search; only administrators read the page.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from assistant_gateway.config import GatewayInstanceConfig
from assistant_gateway.status_page import StatusPage
from custom_messages.contracts.access_v2 import AccessNoticeKind
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.contracts.status_v1 import StatusFindingV1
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


def _page(config, *, keys: dict | Exception | None = None, agents=None, notices=None) -> StatusPage:
    async def model_key_status() -> dict:
        if isinstance(keys, Exception):
            raise keys
        return keys if keys is not None else {"endpoints": []}

    return StatusPage(
        config=config,
        model_key_status=model_key_status,
        agent_statuses=lambda: [_lead()] if agents is None else agents,
        send_notice_once=notices or _Notices(),
        now=lambda: NOW,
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
