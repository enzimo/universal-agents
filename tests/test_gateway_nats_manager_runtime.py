"""Unit tests for the slimmed NatsGatewayManagerRuntime (protocol 1 host + JetStream inspection)."""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.nats_manager_runtime import NatsGatewayManagerRuntime
from custom_transport.dead_letters import StoppedReceiver
from custom_transport.nats_adapter import JetStreamStreamList


class _CaptureNatsAdapter:
    def __init__(self) -> None:
        self.connected = False
        self.connect_count = 0
        self.close_count = 0
        self.usage_calls = 0
        self.stream_calls: list[str | None] = []
        self.unexpected_close_handler = None
        self.recorded_stopped: list[tuple[str, BaseException | None]] = []

    def set_unexpected_close_handler(self, handler) -> None:
        self.unexpected_close_handler = handler

    async def connect(self) -> None:
        self.connect_count += 1
        self.connected = True

    async def close(self) -> None:
        self.close_count += 1
        self.connected = False

    def record_stopped_receiver(self, subscription: str, exc: BaseException | None) -> None:
        self.recorded_stopped.append((subscription, exc))

    def stopped_receivers(self) -> tuple[StoppedReceiver, ...]:
        return tuple(
            StoppedReceiver(
                subscription=sub,
                stopped_at=datetime.now(timezone.utc),
                error_type=type(exc).__name__ if exc is not None else None,
            )
            for sub, exc in self.recorded_stopped
        )

    async def jetstream_account_usage(self):
        self.usage_calls += 1
        return SimpleNamespace(storage_bytes=128)

    async def jetstream_streams(self, *, subject: str | None = None) -> JetStreamStreamList:
        self.stream_calls.append(subject)
        return JetStreamStreamList(
            streams=[SimpleNamespace(name=f"STREAM_{len(self.stream_calls)}")],
            missing=(),
        )


def _config(tmp_path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="runtime_test",
        instance_root=str(tmp_path / "instance"),
        team_id="team_test",
        timezone="America/Chicago",
        manager_agent_id="manager_1",
    )


@pytest.mark.asyncio
async def test_nats_manager_runtime_connects_and_closes_without_legacy_wrapper(tmp_path) -> None:
    adapter = _CaptureNatsAdapter()
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
    )
    assert not hasattr(runtime, "prepare_topology")
    assert not hasattr(runtime, "publish_durable")

    await runtime.connect()
    assert runtime.connected is True
    assert adapter.connect_count == 1

    # Connecting twice is a no-op.
    await runtime.connect()
    assert adapter.connect_count == 1

    await runtime.close()
    assert runtime.connected is False
    assert adapter.close_count == 1


@pytest.mark.asyncio
async def test_nats_manager_runtime_connected_tracks_live_adapter_while_preserving_started_lifecycle(
    tmp_path,
) -> None:
    adapter = _CaptureNatsAdapter()
    seen: list[object] = []
    handler = lambda exc: seen.append(exc)  # noqa: E731
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        adapter=adapter,  # type: ignore[arg-type]
        on_unexpected_close=handler,
    )
    assert adapter.unexpected_close_handler is handler
    assert runtime.connected is False

    await runtime.connect()
    assert runtime.connected is True

    # Transient NATS reconnect flips live connected False, without pretending
    # the runtime was never started or that JetStream is disabled.
    adapter.connected = False
    assert runtime.connected is False
    usage = await runtime.jetstream_usage()
    assert usage is not None and adapter.usage_calls == 1
    streams = await runtime.team_streams("team_test")
    assert streams is not None and len(adapter.stream_calls) >= 1

    # Calling connect() again while started stays a no-op.
    await runtime.connect()
    assert adapter.connect_count == 1

    # After reconnect completes, live connected returns True.
    adapter.connected = True
    assert runtime.connected is True

    await runtime.close()
    assert runtime.connected is False
    assert await runtime.jetstream_usage() is None
    assert await runtime.team_streams("team_test") is None


def test_nats_manager_runtime_forwards_on_unexpected_close_and_stopped_receivers(tmp_path) -> None:
    handler = lambda _exc: None  # noqa: E731
    runtime = NatsGatewayManagerRuntime.from_gateway_config(
        _config(tmp_path),
        on_unexpected_close=handler,
    )
    assert runtime._adapter._on_unexpected_close is handler
    assert runtime._adapter.team_id == "team_test"

    runtime.record_stopped_receiver("p1:edge:team_test:web", RuntimeError("lost"))
    stopped = runtime.stopped_receivers()
    assert len(stopped) == 1
    assert stopped[0].subscription == "p1:edge:team_test:web"
    assert stopped[0].error_type == "RuntimeError"

    service_runtime = NatsGatewayManagerRuntime.for_gateway_service(
        _config(tmp_path),
        on_unexpected_close=handler,
    )
    assert service_runtime._adapter._on_unexpected_close is handler
