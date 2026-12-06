"""Real model probes preserve results and keep keys out of process arguments."""

from __future__ import annotations

import asyncio
import json

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from assistant_gateway.onboarding_web.provider_process import ProviderCheck, ProviderChecks
from assistant_gateway.onboarding_web.server import OnboardingWebService, OnboardingWebSettings


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [200, 401])
async def test_provider_process_returns_the_shared_checks_result_without_exposing_keys(monkeypatch, status) -> None:
    key = "test-private-provider-key"
    requests: list[dict] = []
    children: list[asyncio.subprocess.Process] = []
    start_process = asyncio.create_subprocess_exec

    async def record_process(*args, **kwargs):
        assert all(key not in argument for argument in args)
        process = await start_process(*args, **kwargs)
        children.append(process)
        return process

    async def provider(request):
        assert request.headers["Authorization"] == f"Bearer {key}"
        requests.append(await request.json())
        body = {"choices": [{"message": {"content": "connected"}}]} if status == 200 else {"error": {"message": f"Refused {key}"}}
        return web.Response(text=json.dumps(body), content_type="application/json", status=status)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", record_process)
    app = web.Application()
    app.router.add_post("/v1/chat/completions", provider)
    checks = ProviderChecks()
    async with TestServer(app) as server:
        result = await checks.run(
            provider="OpenAI Compatible", endpoint=str(server.make_url("/v1")), token=key,
            model="test-model", reasoning_effort="medium",
        )
    await checks.close(app)

    assert result.ok is (status == 200)
    assert result.sample == ("connected" if status == 200 else "")
    assert key not in result.message
    assert len(requests) == 1 and requests[0]["reasoning_effort"] == "medium"
    assert children and all(child.returncode == 0 for child in children)


@pytest.mark.asyncio
async def test_invalid_provider_input_is_refused_without_logging_submitted_values(tmp_path, caplog) -> None:
    key = "test-private-provider-key"
    service = OnboardingWebService(OnboardingWebSettings(instance_root=str(tmp_path / "instance")))
    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post("/api/provider-test", json={
            "provider": "OpenAI Compatible", "endpoint": "https://example.test/v1", "model": "test-model",
            "token": key, "reasoning_summary": {"invalid": key},
        })
        body = await response.text()

    assert response.status == 400
    assert key not in body
    assert key not in caplog.text
    assert "invalid fields" in body


def test_provider_check_repr_does_not_contain_keys() -> None:
    check = ProviderCheck(
        provider="OpenAI Compatible", endpoint="https://example.test", token="private-provider-token",
        model="test-model", xai_oauth={"access_token": "private-sign-in-token"},
    )

    assert "private-provider-token" not in repr(check)
    assert "private-sign-in-token" not in repr(check)
