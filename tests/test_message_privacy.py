"""Private runtime details stay out of model inputs and outbound task replies."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import test_activity_collector
from aiohttp import encode_basic_auth, web
from aiohttp.test_utils import TestClient, TestServer
from test_gateway_website_app import (
    InternalWebsiteInteractiveApp,
    _config,
    _FakeGateway,
)

from assistant_gateway.http_activity_source import HttpGatewayActivitySource
from custom_agents.agent_runtime_state import (
    AgentProtocol1Collaborators,
    AgentRuntimeHousekeepingState,
    AgentWorkerPoolState,
)
from custom_agents.instance_delivery_context import render_delivery_settings_context
from custom_agents.prompt_context_sanitization import render_incoming_message_summary
from custom_messages.contracts.routing_v1 import (
    GatewayContext,
    MessageHeader,
    MessageMeta,
)
from custom_messages.contracts.task_v1 import Task, TaskHistoryEntry
from custom_messages.enums import MessageMetaType
from tests.telemetry_support import RunningTelemetryCollector

collector_config = test_activity_collector.collector_config


@pytest.mark.asyncio
async def test_agent_status_requires_sign_in_before_contacting_collector(tmp_path):
    config = _config(tmp_path)
    config.interactive_apps.internal_website.web_chat_enabled = True
    website = InternalWebsiteInteractiveApp(
        config, gateway=_FakeGateway(), bridge=SimpleNamespace()
    )
    async with TestClient(TestServer(website.build_app())) as client:
        response = await client.get("/api/agents/status")
        assert response.status == 401


@pytest.mark.asyncio
async def test_collector_rejects_tokens_in_urls_and_supports_header_auth(
    collector_config,
):
    async with RunningTelemetryCollector(collector_config) as collector:
        client = collector.client
        assert client is not None
        response = await client.get("/api/user/team-summary?token=user-token")
        assert response.status == 401
        response = await client.get("/user")
        assert response.status == 401
        assert response.headers["WWW-Authenticate"].startswith("Basic ")
        response = await client.get(
            "/user", headers={"Authorization": encode_basic_auth("token", "user-token")}
        )
        assert response.status == 200
        assert 'searchParams.set("token"' not in await response.text()
        response = await client.get(
            "/api/user/team-summary", headers={"Authorization": "Bearer user-token"}
        )
        assert response.status == 200
        response = await client.get(
            "/api/admin/agents",
            headers={"Authorization": encode_basic_auth("token", "user-token")},
        )
        assert response.status == 401


@pytest.mark.asyncio
async def test_gateway_activity_polling_never_puts_token_in_url():
    requests = []

    async def recent(request):
        requests.append((str(request.rel_url), request.headers.get("Authorization")))
        return web.json_response({"recent_activity": [{"summary": "Ready"}]})

    app = web.Application()
    app.router.add_get("/api/user/recent-activity", recent)
    async with TestClient(TestServer(app)) as server:
        source = HttpGatewayActivitySource(
            base_url=str(server.make_url("/")).rstrip("/"),
            token="user-token",
            connect_timeout_seconds=1,
            request_timeout_seconds=1,
        )
        try:
            assert await source.fetch_recent_activity() == [{"summary": "Ready"}]
        finally:
            await source.close()
    assert requests == [("/api/user/recent-activity", "Bearer user-token")]


def test_delivery_prompts_do_not_disclose_channel_addresses(tmp_path):
    config = _config(tmp_path)
    config.delivery.default_target.channel_name = "telegram"
    config.delivery.default_target.chat_id = "private-chat-id"
    config.delivery.default_target.thread_id = "private-thread-id"
    rendered = render_delivery_settings_context(config.delivery)
    assert "Default delivery channel:" not in rendered
    assert "telegram" not in rendered
    assert "private-chat-id" not in rendered
    assert "private-thread-id" not in rendered
    summary = render_incoming_message_summary(
        content=Task(task_type=MessageMetaType.REQUEST),
        header=None,
        meta=MessageMeta(
            gateway_context=GatewayContext(
                gateway_instance_name="private-instance",
                delivery_ref="dr_opaque_ref_for_test",
                delivery_mode="interactive",
                original_message_id="private-message",
            )
        ),
    )
    assert "delivery_mode=interactive" in summary
    assert "channel=" not in summary
    assert "private-" not in summary


@pytest.mark.asyncio
@pytest.mark.parametrize("paused", [False, True])
async def test_generated_failure_replies_do_not_copy_private_history(
    monkeypatch, paused
):
    import custom_agents.strands_agent as module
    from custom_messages.enums import RecoverablePauseTrigger

    agent = SimpleNamespace(
        id="lead",
        name="Lead",
        team_id="team_test",
        named_agent_type="TeamArchitect",
        named_agent_type_queue_map={},
        runtime_housekeeping=AgentRuntimeHousekeepingState(agent_id_by_name={}),
        logger=logging.getLogger("test.reply.privacy"),
        _record_runtime_repair_anomaly=lambda *args, **kwargs: None,
        _extract_team_id_from_routing_value=lambda _: None,
        team_comms=SimpleNamespace(send_message=AsyncMock()),
        protocol1=AgentProtocol1Collaborators(),
        worker_pool_state=AgentWorkerPoolState(),
    )
    monkeypatch.setattr(
        module, "build_outgoing_meta", AsyncMock(return_value=MessageMeta())
    )
    monkeypatch.setattr(
        module,
        "construct_header",
        AsyncMock(return_value=MessageHeader(from_agent_id="lead", agent_signature="")),
    )
    monkeypatch.setattr(
        module, "resolve_outgoing_routing", AsyncMock(return_value="gateway")
    )
    task = Task(
        task_id="task_1",
        task_type=MessageMetaType.REQUEST,
        task_plan="Private runtime plan",
        execution_history=[
            TaskHistoryEntry(
                summary="Private unrelated history",
                details={"chat_id": "private-chat-id"},
            )
        ],
    )
    args = dict(
        task_request=task,
        msg_header=MessageHeader(from_agent_id="gateway", agent_signature=""),
        msg_meta=MessageMeta(),
        error_message="The provider refused this request.",
    )
    if paused:
        await module.UniversalAgent._send_paused_subtask_response(
            agent, **args, trigger=RecoverablePauseTrigger.PROVIDER_OVERLOADED
        )
    else:
        await module.UniversalAgent.send_task_error_response(agent, **args)
    reply = agent.team_comms.send_message.await_args.kwargs["message"].msg_content
    assert not reply.task_plan
    assert "Private" not in reply.model_dump_json()
    assert "private-chat-id" not in reply.model_dump_json()
    assert "provider refused" in reply.answer
