"""Regression tests for the transport, collector, secure_tools, and runtime_wiring audit."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from activity_collector.binary import inject_collector_postgres_dsn
from custom_transport.base import FetchPolicy
from custom_transport.jetstream_account import request_account_info
from custom_transport.nats_adapter import (
    NatsTransportAdapter,
    NatsTransportConfig,
    _ConnectionLifecycle,
)
from custom_transport.nats_pull import PullRunner
from custom_transport.tls_policy import (
    render_federation_peer_export_subjects,
    render_hub_tls_leafnode_block,
    render_remote_leaf_server_config,
)
from custom_transport.unexpected_close import UnexpectedCloseSignal
from runtime_wiring.lower_stack import _BrokerCredentialResolutionAdapter
from secure_tools.basic_providers import GitHubProvider
from secure_tools.broker_pages import policy_origin
from secure_tools.hub_providers import FileParams
from secure_tools.installed_clis import InstalledCliProvider
from ua_kernel.storage_backends import (
    ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV,
    STORAGE_BACKEND_POSTGRES,
)


class _FakeMessage:
    def __init__(self, name: str, *, num_delivered: int = 1) -> None:
        self.name = name
        self.metadata = SimpleNamespace(num_delivered=num_delivered)
        self.is_acked = False
        self.nak_delays: list[float | None] = []
        self.termed = False

    async def nak(self, delay: float | None = None) -> None:
        self.nak_delays.append(delay)
        self.is_acked = True

    async def term(self) -> None:
        self.termed = True
        self.is_acked = True


class _FakeSubscription:
    def __init__(self, batches: list[list[_FakeMessage]], *, buffered: list[_FakeMessage] | None = None) -> None:
        self.batches = list(batches)
        self.buffered = list(buffered or [])
        self.fetches = 0
        self.unsubscribed = False

    @property
    def pending_msgs(self) -> int:
        return len(self.buffered)

    async def fetch(self, batch: int, timeout: float) -> list[_FakeMessage]:
        del batch
        if self.buffered:
            return [self.buffered.pop(0)]
        self.fetches += 1
        if self.batches:
            return self.batches.pop(0)
        await asyncio.sleep(timeout)
        raise TimeoutError()

    async def unsubscribe(self) -> None:
        self.unsubscribed = True


class _BindJetStream:
    def __init__(self, subscription: _FakeSubscription) -> None:
        self._subscription = subscription

    async def pull_subscribe_bind(self, *, durable: str, stream: str) -> _FakeSubscription:
        del durable, stream
        return self._subscription


@pytest.mark.asyncio
async def test_pull_runner_survives_raising_on_handler_error_and_falls_back_to_return_or_end() -> None:
    msg_fail = _FakeMessage("bad", num_delivered=1)
    msg_ok = _FakeMessage("good", num_delivered=1)
    sub = _FakeSubscription([[msg_fail], [msg_ok]])
    handled: list[str] = []
    done = asyncio.Event()
    stopped: list[tuple[str, BaseException | None]] = []

    async def callback(msg: _FakeMessage) -> None:
        if msg.name == "bad":
            raise RuntimeError("handler boom")
        handled.append(msg.name)
        done.set()

    async def broken_error_handler(msg: _FakeMessage, exc: Exception) -> str:
        del msg, exc
        raise OSError("dead-letter store unavailable")

    runner = PullRunner(
        name="sub-1",
        jetstream=_BindJetStream(sub),
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull"),
        on_stopped=lambda name, err: stopped.append((name, err)),
        on_handler_error=broken_error_handler,
    )
    await runner.start()
    try:
        await asyncio.wait_for(done.wait(), timeout=2.0)
    finally:
        await runner.unsubscribe()

    assert handled == ["good"]
    assert msg_fail.nak_delays, "fallback return_or_end must nak the failed message"
    assert stopped == []


@pytest.mark.asyncio
async def test_pull_runner_stops_cleanly_when_on_handler_error_raises_connection_closed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from nats.errors import ConnectionClosedError

    msg = _FakeMessage("bad", num_delivered=1)
    sub = _FakeSubscription([[msg]])
    stopped: list[tuple[str, BaseException | None]] = []
    stopped_event = asyncio.Event()

    async def callback(_msg: _FakeMessage) -> None:
        raise RuntimeError("handler boom")

    async def closing_error_handler(_msg: _FakeMessage, _exc: Exception) -> str:
        raise ConnectionClosedError()

    def on_stopped(name: str, err: BaseException | None) -> None:
        stopped.append((name, err))
        stopped_event.set()

    runner = PullRunner(
        name="sub-closed",
        jetstream=_BindJetStream(sub),
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: True,
        callback=callback,
        is_closing=lambda: False,
        logger=logging.getLogger("test.pull"),
        on_stopped=on_stopped,
        on_handler_error=closing_error_handler,
    )
    with caplog.at_level(logging.WARNING, logger="test.pull"):
        await runner.start()
        await asyncio.wait_for(stopped_event.wait(), timeout=2.0)
        await runner.unsubscribe()

    assert len(stopped) == 1
    assert isinstance(stopped[0][1], ConnectionClosedError)
    assert isinstance(runner._connection_closed_error, ConnectionClosedError)
    assert "nats_pull_connection_closed" in caplog.text
    assert "nats_pull_loop_stopped" not in caplog.text


@pytest.mark.asyncio
async def test_pull_runner_pauses_fetch_when_draining_and_handles_raising_is_draining() -> None:
    msg = _FakeMessage("m1")
    sub = _FakeSubscription([[msg]])
    handled: list[str] = []
    draining = True

    runner = PullRunner(
        name="sub-drain",
        jetstream=_BindJetStream(sub),
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=None,
        callback=lambda m: _record_async(handled, m.name),
        is_closing=lambda: False,
        is_draining=lambda: draining,
        logger=logging.getLogger("test.pull"),
    )
    await runner.start()
    await asyncio.sleep(0.15)
    try:
        # While draining, PullRunner must not spin calling fetch() and nak().
        assert sub.fetches == 0
        assert msg.nak_delays == []
        assert handled == []
    finally:
        await runner.unsubscribe()

    # A raising is_draining callback must fail closed (treat as draining) and not crash _deliver.
    msg2 = _FakeMessage("m2")
    sub2 = _FakeSubscription([])
    runner2 = PullRunner(
        name="sub-drain-err",
        jetstream=_BindJetStream(sub2),
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=None,
        callback=lambda m: _record_async(handled, m.name),
        is_closing=lambda: False,
        is_draining=lambda: (_ for _ in ()).throw(RuntimeError("drain check failed")),
        logger=logging.getLogger("test.pull"),
    )
    await runner2._deliver(msg2)
    assert msg2.nak_delays == [None]
    assert handled == []


async def _record_async(target: list[str], value: str) -> None:
    target.append(value)


@pytest.mark.asyncio
async def test_pull_runner_unsubscribe_returns_buffered_messages() -> None:
    buffered_one = _FakeMessage("buf-1")
    buffered_two = _FakeMessage("buf-2")
    sub = _FakeSubscription([], buffered=[buffered_one, buffered_two])

    runner = PullRunner(
        name="sub-unsub",
        jetstream=_BindJetStream(sub),
        stream_name="S",
        consumer_config=SimpleNamespace(durable_name="d", max_deliver=5),
        policy=FetchPolicy.CONTINUOUS,
        ready=lambda: False,
        callback=lambda _m: asyncio.sleep(0),
        is_closing=lambda: False,
        is_connected=lambda: True,
        is_closed=lambda: False,
        logger=logging.getLogger("test.pull"),
    )
    runner._subscription = sub

    await runner.unsubscribe()

    assert sub.unsubscribed is True
    assert buffered_one.nak_delays == [None]
    assert buffered_two.nak_delays == [None]
    assert runner._subscription is None


@pytest.mark.asyncio
async def test_nats_adapter_ignores_stale_lifecycle_callbacks_after_reconnect() -> None:
    unexpected_closes: list[BaseException | None] = []
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], jetstream_enabled=False),
        on_unexpected_close=lambda err: unexpected_closes.append(err),
    )

    class _HealthyClient:
        is_connected = True
        is_closed = False
        is_reconnecting = False
        is_connecting = False
        last_error = None
        options: dict[str, Any] = {"allow_reconnect": True}

        def __init__(self) -> None:
            self.closed = False

        async def close(self) -> None:
            self.closed = True
            self.is_closed = True

    stale = _ConnectionLifecycle(reconnecting=True, auth_refusals_since_connected=1)
    stale_wait = asyncio.Event()
    stale.reconnect_event = stale_wait
    current = _ConnectionLifecycle()
    healthy_nc = _HealthyClient()
    adapter._lifecycle = current
    adapter._nc = healthy_nc

    from nats.errors import AuthorizationError

    await adapter._handle_nats_error(stale, AuthorizationError())
    await adapter._handle_nats_disconnected(stale)
    await adapter._handle_nats_closed(stale)
    await asyncio.sleep(0)

    assert stale_wait.is_set(), "closed_cb should still wake any waiter on the stale lifecycle"
    assert healthy_nc.closed is False
    assert healthy_nc.options["allow_reconnect"] is True
    assert current.aborting is False
    assert current.reconnecting is False
    assert unexpected_closes == []


@pytest.mark.asyncio
async def test_nats_adapter_connect_closes_previous_client_without_leaking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import nats.aio.client as nats_client_mod

    created: list[Any] = []

    class _FakeClient:
        def __init__(self) -> None:
            self.is_connected = False
            self.is_closed = False
            self.is_reconnecting = False
            self.is_connecting = False
            self.closed = False
            self.options: dict[str, Any] = {"allow_reconnect": True}
            created.append(self)

        async def connect(self, **_kwargs: Any) -> None:
            self.is_connected = True

        async def close(self) -> None:
            self.closed = True
            self.is_closed = True
            self.is_connected = False

    monkeypatch.setattr(nats_client_mod, "Client", _FakeClient)
    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], jetstream_enabled=False)
    )
    await adapter.connect()
    await adapter.connect()

    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].closed is False
    assert adapter._nc is created[1]


@pytest.mark.asyncio
async def test_jetstream_account_and_streams_reject_malformed_json_and_keep_missing_disjoint() -> None:
    class _FakeNc:
        def __init__(self, payloads: list[bytes]) -> None:
            self._payloads = list(payloads)

        async def request(self, subject: str, payload: bytes, timeout: float) -> Any:
            del subject, payload, timeout
            return SimpleNamespace(data=self._payloads.pop(0))

    # Non-dict JSON reply and non-dict error field must raise ValueError, not TypeError/AttributeError.
    with pytest.raises(ValueError):
        await request_account_info(_FakeNc([b"null"]))
    with pytest.raises(ValueError):
        await request_account_info(_FakeNc([b'{"error": "bad-shape"}']))

    adapter = NatsTransportAdapter(
        config=NatsTransportConfig(servers=["nats://127.0.0.1:4222"], jetstream_enabled=True)
    )
    adapter._js = object()

    adapter._nc = _FakeNc([b"[]"])
    with pytest.raises(ValueError):
        await adapter.jetstream_streams(subject="ua.v1.>")

    adapter._nc = _FakeNc([b'{"error": "bad-shape"}'])
    with pytest.raises(ValueError):
        await adapter.jetstream_streams(subject="ua.v1.>")

    # Stream measured on page 1 and reported missing on page 2 must not appear in both sets.
    page1 = json.dumps(
        {
            "total": 3,
            "streams": [
                {"config": {"name": "S1", "max_bytes": 100}, "state": {"bytes": 10, "messages": 1}},
                {"config": {"name": "S2", "max_bytes": 200}, "state": {"bytes": 20, "messages": 2}},
            ],
            "missing": [],
        }
    ).encode()
    page2 = json.dumps(
        {
            "total": 3,
            "streams": [],
            "missing": ["S2"],
        }
    ).encode()
    adapter._nc = _FakeNc([page1, page2])
    listed = await adapter.jetstream_streams(subject="ua.v1.>")
    assert [s.name for s in listed.streams] == ["S1"]
    assert listed.missing == ("S2",)

    # Unbounded pagination where server reports enormous total with repeating names must abort.
    class _EndlessNc:
        async def request(self, subject: str, payload: bytes, timeout: float) -> Any:
            del subject, payload, timeout
            return SimpleNamespace(
                data=json.dumps(
                    {
                        "total": 999_999,
                        "streams": [
                            {"config": {"name": "LOOP", "max_bytes": 100}, "state": {"bytes": 1, "messages": 1}}
                        ],
                    }
                ).encode()
            )

    adapter._nc = _EndlessNc()
    with pytest.raises(ValueError, match="pagination"):
        await adapter.jetstream_streams(subject="ua.v1.>")


def test_tls_policy_rejects_subject_token_injection_and_formats_ipv6_listen(tmp_path: Path) -> None:
    ca_file = tmp_path / "ca.pem"
    cert_file = tmp_path / "server.pem"
    key_file = tmp_path / "server.key"

    for bad_peer in ("", "*", ">", "peer.evil", "peer name", "peer\nfoo"):
        with pytest.raises(ValueError):
            render_federation_peer_export_subjects(peer_installation=bad_peer, allowed_teams=["team_a"])

    for bad_team in ("", "*", ">", "team.a", "team a", "team\tb"):
        with pytest.raises(ValueError):
            render_federation_peer_export_subjects(peer_installation="inst_peer", allowed_teams=[bad_team])

    for bad_domain in ("hub.evil", "*", ">", "hub domain"):
        with pytest.raises(ValueError):
            render_remote_leaf_server_config(
                hub_leaf_url="tls://hub.example.test:7422",
                ca_file=ca_file,
                hub_jetstream_domain=bad_domain,
            )

    for bad_port in (0, -1, 65536, True):
        with pytest.raises(ValueError):
            render_remote_leaf_server_config(
                hub_leaf_url="tls://hub.example.test:7422",
                ca_file=ca_file,
                listen_port=bad_port,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError):
            render_hub_tls_leafnode_block(
                cert_file=cert_file,
                key_file=key_file,
                leaf_listen_port=bad_port,  # type: ignore[arg-type]
            )

    leaf_cfg = render_remote_leaf_server_config(
        hub_leaf_url="tls://hub.example.test:7422",
        ca_file=ca_file,
        listen_host="::1",
        listen_port=4222,
    )
    assert 'listen: "[::1]:4222"' in leaf_cfg

    hub_cfg = render_hub_tls_leafnode_block(
        cert_file=cert_file,
        key_file=key_file,
        leaf_listen_host="::1",
        leaf_listen_port=7422,
    )
    assert 'listen: "[::1]:7422"' in hub_cfg


def test_unexpected_close_cancel_deadline_before_arm_never_fires_force_exit() -> None:
    forced: list[int] = []
    signal = UnexpectedCloseSignal(
        force_exit_after_seconds=0.05,
        force_exit_fn=forced.append,
    )
    # Simulate cleanup cancelling the deadline before _arm_deadline runs.
    signal.cancel_deadline()
    signal._arm_deadline(logging.getLogger("test.close"), "test_forced", "")

    import time

    time.sleep(0.12)
    assert forced == []


@pytest.mark.parametrize(
    "filename",
    [
        "subdir/.git/config",
        "a/b/.git/hooks/post-checkout",
        "subdir/.cache/huggingface/token",
    ],
)
def test_hub_provider_rejects_nested_git_and_cache_paths(filename: str) -> None:
    with pytest.raises(ValueError):
        FileParams.model_validate(
            {
                "repo_id": "org/repo",
                "revision": "a" * 40,
                "filename": filename,
            }
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://example.com:0",
        "https://:@example.com",
        "https://@example.com",
        "https://a..b",
        "https://-bad.example.com",
        "https://bad-.example.com",
    ],
)
def test_broker_pages_policy_origin_rejects_zero_port_empty_userinfo_and_malformed_host(
    bad_url: str,
) -> None:
    assert policy_origin(bad_url) is None


def test_secure_tools_providers_reject_non_mapping_params_with_value_error() -> None:
    installed = InstalledCliProvider(name="demo", tool=None, policy=None)
    for bad_params in (None, "status", ["status"], 123):
        with pytest.raises(ValueError):
            installed.validate("exec", bad_params)  # type: ignore[arg-type]

    github = GitHubProvider()
    for bad_params in ("bad", [["k", "v"]], ["ab"], 42):
        with pytest.raises(ValueError):
            github.validate("auth.status", bad_params)  # type: ignore[arg-type]


def test_lower_stack_resolve_ssh_secret_field_fails_closed_on_unknown_scope_kind() -> None:
    adapter = _BrokerCredentialResolutionAdapter()
    for bad_kind in ("", "USER", "person", "admin", "unknown"):
        with pytest.raises(ValueError, match="owner_scope_kind"):
            adapter.resolve_ssh_secret_field(
                "ssh_key",
                "private_key",
                owner_scope_kind=bad_kind,
                owner_id="alice",
                team_id="team_1",
            )


def test_activity_collector_inject_postgres_dsn_replaces_whitespace_env_value() -> None:
    class _FakeConfig:
        activity_collector = SimpleNamespace(storage=SimpleNamespace(backend=STORAGE_BACKEND_POSTGRES))

        def resolve_activity_collector_storage_settings(self, *, env: Any) -> Any:
            del env
            return SimpleNamespace(postgres_dsn="postgresql://collector@127.0.0.1:5432/telemetry")

    collector_env = {ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV: "   "}
    result = inject_collector_postgres_dsn(_FakeConfig(), collector_env, source_env={})
    assert result[ACTIVITY_COLLECTOR_POSTGRES_DSN_ENV] == "postgresql://collector@127.0.0.1:5432/telemetry"
