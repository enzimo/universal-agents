"""Unit tests for runtime_hosting.aiohttp hosting helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from aiohttp import web
import pytest

from runtime_hosting.aiohttp import format_listen_url, start_aiohttp_site


def test_format_listen_url_handles_ipv4_ipv6_and_empty_host() -> None:
    assert format_listen_url("127.0.0.1", 8080) == "http://127.0.0.1:8080"
    assert format_listen_url("::1", 8443, scheme="https") == "https://[::1]:8443"
    assert format_listen_url("[::1]", 8443, scheme="https") == "https://[::1]:8443"
    assert format_listen_url("   ", 9000) == "http://127.0.0.1:9000"


@pytest.mark.asyncio
async def test_start_aiohttp_site_cleans_up_runner_when_site_start_fails() -> None:
    events: list[str] = []

    class _FakeRunner:
        def __init__(self, app: Any, **kwargs: Any) -> None:
            self.app = app
            self.kwargs = kwargs

        async def setup(self) -> None:
            events.append("setup")

        async def cleanup(self) -> None:
            events.append("cleanup")

    class _FailingSite:
        def __init__(self, runner: Any, *, host: str, port: int) -> None:
            self.runner = runner
            self.host = host
            self.port = port

        async def start(self) -> None:
            events.append("start")
            raise OSError("address already in use")

    fake_web = SimpleNamespace(AppRunner=_FakeRunner, TCPSite=_FailingSite)

    with pytest.raises(OSError, match="address already in use"):
        await start_aiohttp_site(object(), host="127.0.0.1", port=18080, web_module=fake_web)

    assert events == ["setup", "start", "cleanup"]


@pytest.mark.asyncio
async def test_start_aiohttp_site_resolves_ephemeral_port_zero() -> None:
    app = web.Application()
    hosted = await start_aiohttp_site(app, host="127.0.0.1", port=0, access_log=None)
    try:
        assert hosted.port > 0
        assert hosted.base_url == f"http://127.0.0.1:{hosted.port}"
    finally:
        await hosted.stop()
