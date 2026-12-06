from __future__ import annotations


import asyncio
import json
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer

from assistant_gateway.onboarding_web.server import (
    OnboardingWebService,
    OnboardingWebSettings,
)
from custom_agents.xai_oauth_auth import XAIDeviceAuthorization


def _authorization() -> XAIDeviceAuthorization:
    return XAIDeviceAuthorization(
        device_code="server-only-device-code",
        user_code="ABCD-EFGH",
        verification_uri="https://auth.x.ai/activate",
        verification_uri_complete="https://auth.x.ai/activate?user_code=ABCD-EFGH",
        expires_in=900,
        interval=1,
        token_endpoint="https://auth.x.ai/oauth2/token",
        device_authorization_endpoint="https://auth.x.ai/oauth2/device/code",
        requested_at_epoch_seconds=1_900_000_000.0,
    )


@pytest.mark.asyncio
async def test_browser_device_flow_never_returns_tokens(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(
        "assistant_gateway.onboarding_web.server.request_xai_device_authorization",
        lambda *args, **kwargs: _authorization(),
    )
    monkeypatch.setattr(
        "assistant_gateway.onboarding_web.server.poll_xai_device_token",
        lambda *args, **kwargs: {
            "access_token": "browser-must-never-see-access-token",
            "refresh_token": "browser-must-never-see-refresh-token",
            "expires_in": 900,
        },
    )
    instance_root = tmp_path / "instance"
    service = OnboardingWebService(
        OnboardingWebSettings(
            host="127.0.0.1",
            port=18090,
            instance_root=str(instance_root),
            restart_on_complete=False,
        )
    )

    async with TestClient(TestServer(service.build_app())) as client:
        start_response = await client.post(
            "/api/xai-oauth/device-login",
            json={"xai_oauth": {"base_url": "https://api.x.ai/v1"}},
        )
        start_payload = await start_response.json()
        login_id = start_payload["login_id"]
        status_payload = start_payload
        for _ in range(50):
            status_response = await client.get(
                f"/api/xai-oauth/device-login/{login_id}"
            )
            status_payload = await status_response.json()
            if status_payload["status"] != "pending":
                break
            await asyncio.sleep(0.01)

    serialized_responses = json.dumps([start_payload, status_payload])
    assert start_response.status == 202
    assert start_response.headers["Cache-Control"] == "no-store"
    assert status_response.headers["Cache-Control"] == "no-store"
    assert start_payload["verification_uri_complete"].startswith("https://auth.x.ai/")
    assert "device_code" not in start_payload
    assert "browser-must-never-see" not in serialized_responses
    assert "auth_store_path" not in status_payload
    assert status_payload["status"] == "complete"
    auth_store = instance_root / "auth" / "xai_oauth_auth.json"
    stored = json.loads(auth_store.read_text(encoding="utf-8"))
    assert stored["tokens"]["access_token"] == "browser-must-never-see-access-token"


@pytest.mark.asyncio
async def test_browser_device_flow_rejects_store_outside_instance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request_called = False

    def fail_if_called(*args: object, **kwargs: object) -> XAIDeviceAuthorization:
        nonlocal request_called
        request_called = True
        return _authorization()

    monkeypatch.setattr(
        "assistant_gateway.onboarding_web.server.request_xai_device_authorization",
        fail_if_called,
    )
    service = OnboardingWebService(
        OnboardingWebSettings(
            instance_root=str(tmp_path / "instance"), restart_on_complete=False
        )
    )

    async with TestClient(TestServer(service.build_app())) as client:
        response = await client.post(
            "/api/xai-oauth/device-login",
            json={
                "xai_oauth": {
                    "base_url": "https://api.x.ai/v1",
                    "auth_store_path": str(tmp_path / "outside" / "xai.json"),
                }
            },
        )
        payload = await response.json()

    assert response.status == 502
    assert payload["code"] == "xai_oauth_store_outside_instance"
    assert request_called is False
