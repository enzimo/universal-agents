from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from assistant_gateway.application.manager_client import (
    GatewayManagerClient,
    GatewayManagerClientSettings,
)
from assistant_gateway.application.reply_leftovers import ArrivalRoute
from assistant_gateway.team_view import GatewayTeamView, TeamLeadFollower
from custom_messages.contracts.control_v1 import ManagerRuntimeWorkCommand, SystemStatusMessage
from custom_messages.contracts.task_v1 import Task
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import MessageHeader, MessageMeta
from custom_messages.enums import MessageMetaType
from custom_messages.wire.encoding import format_timestamp
from custom_transport.protocol1.host_runtime import LIVENESS_INTERVAL, MessageHost
from custom_transport.protocol1.team_agents import TeamAgents, _Held

LEAD_HOST = "lead-host"


def _lead_session(start):
    return SimpleNamespace(agent="lead_1", runtime=LEAD_HOST, agent_type="TeamArchitect", agent_role="lead",
                           covers=lambda now: now < start + timedelta(hours=1), ends_at=start + timedelta(hours=1))


class _FixedIds:
    def new_correlation_id(self) -> str:
        return "corr_id_manager"

    def new_local_correlation_id(self) -> str:
        return "local_corr_manager"

    def new_scheduled_job_id(self) -> str:
        return "cron_manager"

    def new_session_key(self) -> str:
        return "session_manager"

    def new_conversation_id(self) -> str:
        return "conversation_id_manager"


class _FakeManagerRuntime:
    def __init__(self) -> None:
        self.connected = False
        self.closed = False
        self.connect_calls = 0
        self.on_response = None
        self.on_operational = None
        self.durable: list[tuple[MessageEnvelope, str]] = []
        self.operational: list[tuple[MessageEnvelope, str]] = []
        self.put_calls: list[dict[str, object]] = []
        self.operational_publish_hook = None
        self.durable_publish_hook = None

    async def connect(self, *, on_response, on_operational) -> None:
        self.connect_calls += 1
        self.connected = True
        self.on_response = on_response
        self.on_operational = on_operational

    async def close(self) -> None:
        self.connected = False
        self.closed = True

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.durable.append((envelope, routing_key))
        if self.durable_publish_hook is not None:
            await self.durable_publish_hook(envelope, routing_key)

    async def publish_operational(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        self.operational.append((envelope, routing_key))
        if self.operational_publish_hook is not None:
            await self.operational_publish_hook(envelope)

    def stopped_receivers(self) -> tuple:
        return ()

    async def jetstream_usage(self) -> None:
        return None

    async def team_streams(self, team: str) -> None:
        return None

    async def put_object(self, **kwargs) -> object:
        self.put_calls.append(dict(kwargs))
        return object()


def _settings(*, manager_id: str | None = "manager_1") -> GatewayManagerClientSettings:
    return GatewayManagerClientSettings(
        instance_name="test_instance",
        user_display_name="Test User",
        team_id="team_test",
        manager_named_agent_type="TeamArchitect",
        response_route="team_test_gateway_response",
        initial_manager_id=manager_id,
    )


def _system_envelope(correlation_id: str) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=SystemStatusMessage(system_status="ok"),
        msg_header=MessageHeader(from_agent_id="manager_1"),
        msg_meta=MessageMeta(msg_correlation_id=correlation_id),
    )


def _late_control_response(correlation_id: str) -> MessageEnvelope:
    return MessageEnvelope(
        msg_content=ManagerRuntimeWorkCommand(
            command_id="manager_runtime_response",
            command_type=MessageMetaType.RESPONSE,
            action="cancel",
            scope="user",
            success=True,
            message="cancelled",
        ),
        msg_header=MessageHeader(from_agent_id="manager_1"),
        msg_meta=MessageMeta(
            msg_correlation_id=correlation_id,
            conversation_id="conversation_memory",
        ),
    )


def _client(
    runtime: _FakeManagerRuntime,
    *,
    settings: GatewayManagerClientSettings | None = None,
    unsolicited: list[MessageEnvelope] | None = None,
    route_writes: list[str | None] | None = None,
    available: list | None = None,
    unavailable: list | None = None,
) -> GatewayManagerClient:
    async def on_unsolicited(envelope: MessageEnvelope) -> None:
        if unsolicited is not None:
            unsolicited.append(envelope)

    return GatewayManagerClient(
        settings=settings or _settings(),
        id_generator=_FixedIds(),
        logger=logging.getLogger("test.gateway.manager_client"),
        runtime=runtime,
        on_unsolicited=on_unsolicited,
        write_manager_route=(
            (lambda manager_id: route_writes.append(manager_id))
            if route_writes is not None
            else None
        ),
        on_manager_available=(
            (lambda transition: available.append(transition))
            if available is not None
            else None
        ),
        on_manager_unavailable=(
            (lambda transition: unavailable.append(transition))
            if unavailable is not None
            else None
        ),
    )


@pytest.mark.asyncio
async def test_manager_client_drops_late_manager_control_response(
    caplog,
) -> None:
    unsolicited: list[MessageEnvelope] = []
    client = _client(_FakeManagerRuntime(), unsolicited=unsolicited)

    with caplog.at_level(
        logging.WARNING,
        logger="test.gateway.manager_client",
    ):
        await client.handle_response(_late_control_response("corr_control_expired"))

    assert unsolicited == []
    assert "event=gateway_unmatched_manager_control_response_dropped" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("task_id", [None, "task_one"])
async def test_manager_client_rejects_duplicate_correlation_registration(task_id) -> None:
    client = _client(_FakeManagerRuntime())
    client.register_response_channel("corr_duplicate", task_id=task_id)

    with pytest.raises(RuntimeError, match="already registered"):
        client.register_response_channel("corr_duplicate", task_id=task_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("channel", ["response", "operational"])
async def test_task_reply_waits_share_a_correlation_without_consuming_sibling_replies(channel) -> None:
    unsolicited = []
    client = _client(_FakeManagerRuntime(), unsolicited=unsolicited)
    receive = getattr(client, f"handle_{channel}")

    def reply(task_id):
        return MessageEnvelope(
            msg_content=Task(task_id=task_id, task_type=MessageMetaType.RESPONSE, answer="Done"),
            msg_header=MessageHeader(from_agent_id="manager_1"),
            msg_meta=MessageMeta(msg_correlation_id="corr_shared"),
        )

    async with client.response_channel("corr_shared", task_id="task_one") as first:
        async with client.response_channel("corr_shared", task_id="task_two") as second:
            assert client.pending_response_ids == ("corr_shared",)
            await receive(reply("task_two"))
            assert (await second.get()).msg_content.task_id == "task_two"
            assert first.empty()
            await receive(reply("task_other"))
            assert first.empty() and second.empty()
            assert len(unsolicited) == (1 if channel == "response" else 0)
            # A service-wide availability notice must release every wait,
            # even though only one correlation is exposed to the watcher.
            await client.queue_response("corr_shared", _system_envelope("corr_shared"), route=ArrivalRoute.GATEWAY)
            assert (await first.get()).msg_content.system_status == "ok"
            assert (await second.get()).msg_content.system_status == "ok"
        assert client.has_pending_response("corr_shared")
    assert client.pending_response_ids == ()


@pytest.mark.asyncio
async def test_pending_response_ids_follow_the_open_reply_waits() -> None:
    client = _client(_FakeManagerRuntime())
    async with client.response_channel("corr_waiting"):
        assert client.pending_response_correlation_ids() == ("corr_waiting",)
    assert client.pending_response_correlation_ids() == ()


@pytest.mark.asyncio
async def test_runtime_backed_publish_requires_explicit_connection() -> None:
    runtime = _FakeManagerRuntime()
    client = _client(runtime)

    with pytest.raises(RuntimeError, match="Gateway is not connected"):
        await client.publish_durable(
            _system_envelope("corr_not_connected"),
            routing_key="manager_1",
        )

    assert runtime.durable == []


@pytest.mark.asyncio
async def test_set_lead_routes_chats_and_says_whether_the_lead_became_available() -> None:
    """The lead follower's route set (assistant_gateway.team_view.TeamLeadFollower)."""

    route_writes: list[str | None] = []
    available: list = []
    client = _client(_FakeManagerRuntime(), settings=_settings(manager_id=None), route_writes=route_writes,
                     available=available)
    await client.set_lead("lead_1", source="agent_records")
    await client.set_lead("lead_1", source="agent_records")
    await client.set_lead("lead_2", source="agent_records")

    assert route_writes == ["lead_1", "lead_2"] and client.manager_id == "lead_2"
    assert [(item.manager_id, item.became_available) for item in available] == [("lead_1", True), ("lead_2", False)]


@pytest.mark.asyncio
async def test_an_unavailable_lead_that_finishes_its_tasks_keeps_the_waiting_replies() -> None:
    unavailable: list = []
    client = _client(_FakeManagerRuntime(), settings=_settings(manager_id="lead_1"), unavailable=unavailable)
    await client.mark_manager_unavailable(expected_manager_id="lead_1", reason="another contract",
                                          source="agent_records", kept_replies=frozenset({"corr_1"}))
    assert client.manager_id is None and [item.kept_replies for item in unavailable] == [frozenset({"corr_1"})]


@pytest.mark.asyncio
async def test_a_saved_route_is_named_by_the_records_only_when_the_follower_says_so() -> None:
    """Review finding F1: kept setup results go only to a lead the team's records named (``lead_from_records``). A
    route saved by the previous run is not one; set_lead, confirm_lead and the start note set it, before any handler
    runs; an unavailable route and unread records clear it."""

    seen_by_handlers: list[tuple[str, bool]] = []
    client: GatewayManagerClient

    def recorder(kind: str):
        return lambda transition: seen_by_handlers.append((kind, client.lead_from_records))

    client = GatewayManagerClient(
        settings=_settings(manager_id="lead_saved"), id_generator=_FixedIds(),
        logger=logging.getLogger("test.gateway.manager_client"), runtime=_FakeManagerRuntime(),
        on_manager_available=recorder("available"), on_manager_unavailable=recorder("unavailable"),
        on_lead_confirmed=recorder("confirmed"))
    assert not client.lead_from_records

    await client.note_lead_from_records("lead_other")  # Not the routed lead.
    assert not client.lead_from_records
    await client.note_lead_from_records("lead_saved")
    assert client.lead_from_records and seen_by_handlers == []  # The start note sends nothing.

    await client.forget_lead_from_records()  # Records unread: the route stays, unnamed.
    assert not client.lead_from_records and client.manager_id == "lead_saved"
    await client.confirm_lead("lead_saved", source="agent_records")
    await client.mark_manager_unavailable(expected_manager_id="lead_saved", reason="it left", source="agent_records")
    assert not client.lead_from_records
    await client.set_lead("lead_new", source="agent_records")
    assert client.lead_from_records
    assert seen_by_handlers == [("confirmed", True), ("unavailable", False), ("available", True)]


@pytest.mark.asyncio
async def test_a_route_that_cannot_be_saved_still_changes_and_its_transition_runs(caplog) -> None:
    """Critique C03: the route in memory rules while the gateway runs; a failed save must not skip the transition,
    or the lead follower would see nothing left to repair."""

    available: list = []
    unavailable: list = []

    def read_only(manager_id: str | None) -> None:
        raise OSError("read-only file system")

    client = GatewayManagerClient(
        settings=_settings(manager_id=None), id_generator=_FixedIds(), logger=logging.getLogger("test.gateway.manager_client"),
        runtime=_FakeManagerRuntime(), write_manager_route=read_only,
        on_manager_available=available.append, on_manager_unavailable=unavailable.append)
    await client.set_lead("lead_1", source="agent_records")
    await client.mark_manager_unavailable(expected_manager_id="lead_1", reason="it left", source="agent_records")

    assert [item.manager_id for item in available] == ["lead_1"] and [item.manager_id for item in unavailable] == [
        "lead_1"]
    assert client.manager_id is None
    assert "event=gateway_manager_route_save_failed manager_id=lead_1 error_type=OSError" in caplog.text


class _Waiting:
    async def fail_waiting(self, correlation_ids) -> None:
        pass


def _following(client: GatewayManagerClient, agents: TeamAgents) -> TeamLeadFollower:
    """The gateway's lead follower over a team view whose reader is ``agents``, already read."""

    view = GatewayTeamView("team_test")
    view._agents = agents
    agents.listen(view._changed)
    agents.ready.set()
    view.ready.set()
    return TeamLeadFollower(view, client, _Waiting())


@pytest.mark.asyncio
async def test_the_gateway_reads_its_team_with_a_five_second_check(monkeypatch) -> None:
    """Review F20: the 30-35 s bound below rests on the reader the gateway builds checking every 5 seconds."""

    from assistant_gateway import team_view

    built: list[TeamAgents] = []

    class _Built(TeamAgents):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            built.append(self)

        async def run(self, stop) -> None:
            await stop.wait()

    monkeypatch.setattr(team_view, "TeamAgents", _Built)
    stop = asyncio.Event()
    running = asyncio.create_task(GatewayTeamView("team_test").run(object(), stop))
    await asyncio.sleep(0.01)
    stop.set()
    await asyncio.wait_for(running, timeout=2)
    assert [reader._recheck_seconds for reader in built] == [5.0]
    assert LIVENESS_INTERVAL == timedelta(seconds=10)  # how often a host writes its liveness record


@pytest.mark.asyncio
@pytest.mark.parametrize("check_phase", [0.0, 2.5, 4.999])
async def test_a_lead_whose_host_stops_writing_is_reported_unavailable_within_35_seconds(check_phase: float) -> None:
    """The lead's host crashes right after a liveness write; the gateway marks the lead unavailable in time.

    The host's own upkeep code writes the liveness records (``MessageHost.publish_liveness``, every
    10 seconds, as the test above pins) on a fake clock, the team's live view checks every 5 seconds
    (``TeamAgents._rebuild``, at any phase against the writes), and the gateway's lead follower
    compares the route with the view on each change. As with the presence heartbeat, the lead is
    unavailable about 30 seconds after its host stopped: its record's 30 seconds plus at most one
    5-second check. The periods and the bound are written out here, not read from the code's
    constants, so a slower check or a longer record fails this test.
    """

    write_every, check_every = timedelta(seconds=10), timedelta(seconds=5)
    start = datetime(2026, 11, 5, 9, 0, tzinfo=timezone.utc)
    now = [start]
    team_host = SimpleNamespace(clock=lambda: now[0], identity=SimpleNamespace(installation="install_test"),
                                live=SimpleNamespace(trust=SimpleNamespace(store=SimpleNamespace(
                                    agent_session=lambda *args: _lead_session(start)))))
    agents = TeamAgents(team_host, "team_test")
    agents._agents["lead_1"] = _Held(1, "agent", SimpleNamespace(
        document=SimpleNamespace(expires_at=format_timestamp(start + timedelta(hours=1))),
        signer=SimpleNamespace(runtime=LEAD_HOST),
        body=SimpleNamespace(state="idle", session="session_lead", agent_type="TeamArchitect",
                             display_name="TeamLead", accepting_work=True, since=format_timestamp(start))))
    agents._placements["lead_1"] = _Held(1, "placement", SimpleNamespace(body=SimpleNamespace(host=LEAD_HOST,
                                                                                              host_epoch=1, agent_type="TeamArchitect")))

    class _HostRecords:
        """The lead host's writes, as the gateway's watch of ``UA1_HOSTS`` takes them in."""

        def signed(self, record, key, body, *, sequence, issued_at, expires_at):
            return {"sequence": sequence, "expires_at": format_timestamp(expires_at)}

        async def put(self, record, key, document):
            agents._hosts[key] = _Held(document["sequence"], "host", SimpleNamespace(
                document=SimpleNamespace(expires_at=document["expires_at"]),
                body=SimpleNamespace(certificate=SimpleNamespace(membership_epoch=1)),
                signer=SimpleNamespace(runtime=LEAD_HOST, membership_epoch=1), other_contract=False,
                their_contract_sha256=None))
            agents._rebuild()

    lead_host = MessageHost(layout=None, profile=SimpleNamespace(runtime=LEAD_HOST), nc=None, clock=lambda: now[0])
    lead_host.records = _HostRecords()
    lead_host.liveness_body = lambda state: {"state": state}

    unavailable: list = []
    client = _client(_FakeManagerRuntime(), settings=_settings(manager_id=None), unavailable=unavailable)
    follower = _following(client, agents)

    async def advance_to(moment: datetime) -> None:
        """Move the clock on, running the view's 5-second checks that fall in between, each followed by the
        follower's check against the route (as ``TeamLeadFollower.run`` does on the view's change)."""

        nonlocal next_check
        while next_check <= moment:
            now[0] = next_check
            agents._rebuild()
            await follower._check(at_start=False)
            next_check += check_every
        now[0] = moment

    next_check = start + timedelta(seconds=check_phase)
    # The host is up and writes every 10 seconds for a minute: the lead stays available throughout.
    for write in range(7):
        await advance_to(start + write * write_every)
        await lead_host.publish_liveness("accepting")
        await follower._check(at_start=False)
    last_write = now[0]
    assert client.manager_id == "lead_1" and unavailable == []

    # The host crashes right after that write. Nothing else is written; only the checks run.
    reported_at = None
    while reported_at is None and now[0] < last_write + timedelta(minutes=2):
        await advance_to(now[0] + timedelta(seconds=0.5))
        if unavailable:
            reported_at = now[0]
    assert reported_at is not None and [item.manager_id for item in unavailable] == ["lead_1"]
    assert client.manager_id is None
    gone_after = (reported_at - last_write).total_seconds()
    assert 30.0 <= gone_after <= 35.0


@pytest.mark.asyncio
async def test_a_lead_whose_host_runs_another_contract_takes_no_chats() -> None:
    """Contract README "Versions": readers send a host on another contract no new work, and a person's chat is
    new work for the team lead, so the gateway counts that lead unavailable. It stays on the Team page, not
    accepting work, so commands about the tasks it holds still reach it, and people's waiting replies are kept."""

    start = datetime(2026, 11, 6, 9, 0, tzinfo=timezone.utc)
    store = SimpleNamespace(contract_sha256="1" * 64, agent_session=lambda *args: _lead_session(start))
    agents = TeamAgents(SimpleNamespace(clock=lambda: start, identity=SimpleNamespace(installation="install_test"),
                                       live=SimpleNamespace(trust=SimpleNamespace(store=store))),
                        "team_test")
    agents._agents["lead_1"] = _Held(1, "agent", SimpleNamespace(
        document=SimpleNamespace(expires_at=format_timestamp(start + timedelta(hours=1))),
        signer=SimpleNamespace(runtime=LEAD_HOST),
        body=SimpleNamespace(state="idle", session="session_lead", agent_type="TeamArchitect",
                             display_name="TeamLead", accepting_work=True, since=format_timestamp(start))))
    agents._placements["lead_1"] = _Held(1, "placement", SimpleNamespace(body=SimpleNamespace(host=LEAD_HOST,
                                                                                              host_epoch=1, agent_type="TeamArchitect")))

    def host_record(theirs):
        return _Held(1, "host", SimpleNamespace(
            document=SimpleNamespace(expires_at=format_timestamp(start + timedelta(seconds=20))),
            body=None if theirs else SimpleNamespace(certificate=SimpleNamespace(membership_epoch=1)),
            signer=SimpleNamespace(runtime=LEAD_HOST, membership_epoch=1, teams=frozenset({"team_test"})),
            other_contract=theirs is not None, their_contract_sha256=theirs))

    unavailable: list = []
    client = _client(_FakeManagerRuntime(), settings=_settings(manager_id=None), unavailable=unavailable)
    follower = _following(client, agents)

    agents._hosts[LEAD_HOST] = host_record(None)
    agents._rebuild()
    await follower._check(at_start=False)
    assert client.manager_id == "lead_1" and unavailable == []

    client.register_response_channel("corr_1")
    agents._hosts[LEAD_HOST] = host_record("2" * 64)
    agents._rebuild()
    await follower._check(at_start=False)
    assert [(item.manager_id, item.kept_replies) for item in unavailable] == [("lead_1", frozenset({"corr_1"}))]
    assert client.manager_id is None and agents.agent("lead_1").other_contract == "2" * 64


@pytest.mark.asyncio
async def test_manager_client_connects_before_object_transfer_and_closes() -> None:
    runtime = _FakeManagerRuntime()
    client = _client(runtime)

    await client.put_object(
        bucket="attachments",
        object_name="att/file.txt",
        path="/tmp/file.txt",
        ttl_seconds=60,
        max_bytes=1024,
        headers={"content-type": "text/plain"},
    )
    await client.close()

    assert runtime.put_calls == [
        {
            "bucket": "attachments",
            "object_name": "att/file.txt",
            "path": "/tmp/file.txt",
            "ttl_seconds": 60,
            "max_bytes": 1024,
            "headers": {"content-type": "text/plain"},
        }
    ]
    assert runtime.closed is True


@pytest.mark.asyncio
async def test_manager_client_handles_transient_reconnect_without_false_not_connected() -> None:
    from custom_transport.base import TransportReconnectingError

    runtime = _FakeManagerRuntime()
    client = _client(runtime)

    # Unstarted gateway still raises "Gateway is not connected."
    with pytest.raises(RuntimeError, match="Gateway is not connected"):
        await client.publish_durable(_system_envelope("c0"), routing_key="manager_1")
    with pytest.raises(RuntimeError, match="Gateway is not connected"):
        await client.publish_operational(_system_envelope("c0_op"))

    await client.connect()
    assert client.connected is True
    assert runtime.connect_calls == 1

    # Simulate a transient NATS reconnect while the gateway stays started.
    runtime.connected = False
    assert client.connected is False

    # Cannot swap out a started runtime during a reconnect.
    with pytest.raises(RuntimeError, match="Cannot replace a connected gateway manager runtime"):
        client.set_runtime(_FakeManagerRuntime(), use_for_outbound=True)

    # put_object must not re-invoke connect() during a transient reconnect.
    await client.put_object(
        bucket="attachments",
        object_name="att/reconnect.txt",
        path="/tmp/reconnect.txt",
    )
    assert runtime.connect_calls == 1

    # Publishes reach the transport (which waits out a blip or raises TransportReconnectingError).
    async def raise_reconnecting(*_args):
        raise TransportReconnectingError()

    runtime.durable_publish_hook = raise_reconnecting
    runtime.operational_publish_hook = raise_reconnecting
    with pytest.raises(TransportReconnectingError, match="reconnecting"):
        await client.publish_durable(_system_envelope("c1"), routing_key="manager_1")
    with pytest.raises(TransportReconnectingError, match="reconnecting"):
        await client.publish_operational(_system_envelope("c2"))

    # After close(), gateway returns to "Gateway is not connected."
    await client.close()
    with pytest.raises(RuntimeError, match="Gateway is not connected"):
        await client.publish_durable(_system_envelope("c3"), routing_key="manager_1")


@pytest.mark.asyncio
async def test_task_progress_distinguishes_offline_lead_from_reconnecting_message_server() -> None:
    from assistant_gateway.application.local_responses import (
        GatewayLocalResponseFactory,
        GatewayLocalResponseSettings,
    )
    from assistant_gateway.application.request_context import GatewayRequestRoute
    from assistant_gateway.application.task_progress import (
        GatewayTaskProgressRequest,
        GatewayTaskProgressService,
        GatewayTaskProgressSettings,
    )
    from custom_transport.base import TransportReconnectingError

    runtime = _FakeManagerRuntime()
    client = _client(runtime, settings=_settings(manager_id=None))
    session = SimpleNamespace(
        session_key="sess_1",
        conversation_id="conv_1",
        channel_name="web",
        user_id="u1",
        chat_id="c1",
        thread_id=None,
        owner_canonical_user_id="u1",
    )
    service = GatewayTaskProgressService(
        settings=GatewayTaskProgressSettings(
            instance_name="inst",
            response_route="gateway",
            request_timezone="UTC",
            manager_named_agent_type="TeamArchitect",
            default_session_key="sess_1",
            default_owner_canonical_user_id="u1",
            timeout_seconds=1.0,
        ),
        manager=client,
        sessions=SimpleNamespace(resolve_session=lambda **_kw: session),
        request_context=SimpleNamespace(
            users_enabled=False,
            canonical_user_id=lambda _route: "u1",
            manager_principal=lambda _route: SimpleNamespace(canonical_user_id="u1"),
            build_gateway_context=lambda **_kw: None,
        ),
        local_responses=GatewayLocalResponseFactory(
            settings=GatewayLocalResponseSettings(
                instance_name="inst",
                response_route="gateway",
            ),
            id_generator=_FixedIds(),
        ),
        id_generator=_FixedIds(),
        logger=logging.getLogger("test.task_progress.reconnect"),
    )
    request = GatewayTaskProgressRequest(
        route=GatewayRequestRoute(channel_name="web", user_id="u1", chat_id="c1"),
    )

    # 1. No known manager -> team lead offline.
    offline_reply = await service.request(request)
    assert "team lead is offline" in offline_reply.text

    # 2. Manager is known, gateway is reconnecting -> reconnecting message.
    await client.set_lead("lead_1", source="agent_records")
    runtime.connected = False
    reconnecting_reply = await service.request(request)
    assert "reconnects to the message server" in reconnecting_reply.text
    assert "offline" not in reconnecting_reply.text

    # 3. Connected at check time, then publish_operational raises TransportReconnectingError.
    await client.connect()

    async def fail_reconnecting(_env):
        raise TransportReconnectingError()

    runtime.operational_publish_hook = fail_reconnecting
    reconnecting_publish_reply = await service.request(request)
    assert "reconnects to the message server" in reconnecting_publish_reply.text


@pytest.mark.asyncio
async def test_interactive_submission_releases_request_on_transport_reconnecting_error() -> None:
    from assistant_gateway.application.interactive_submission import (
        GatewayInteractiveSubmissionService,
    )
    from custom_transport.base import TransportReconnectingError

    finished: list[str] = []

    class _StubSubmission:
        _logger = logging.getLogger("test.interactive.reconnecting")
        _requests = SimpleNamespace(finish=lambda corr: finished.append(corr))

        def __init__(self, exc: Exception) -> None:
            async def fail_publish(*_args, **_kwargs):
                raise exc

            self._manager = SimpleNamespace(publish_durable=fail_publish)

    envelope = _system_envelope("corr_reconn")

    # TransportReconnectingError: message was never sent, so thread request is released.
    stub_reconnecting = _StubSubmission(TransportReconnectingError())
    with pytest.raises(TransportReconnectingError, match="reconnecting"):
        await GatewayInteractiveSubmissionService._publish_request(
            stub_reconnecting,  # type: ignore[arg-type]
            envelope,
            routing_key="lead_1",
            correlation_id="corr_reconn",
        )
    assert finished == ["corr_reconn"]

    # Generic publish error: broker might have received it, so request stays held.
    stub_generic = _StubSubmission(RuntimeError("ack lost"))
    with pytest.raises(RuntimeError, match="ack lost"):
        await GatewayInteractiveSubmissionService._publish_request(
            stub_generic,  # type: ignore[arg-type]
            envelope,
            routing_key="lead_1",
            correlation_id="corr_generic",
        )
    assert finished == ["corr_reconn"]


@pytest.mark.asyncio
async def test_web_chat_message_returns_503_when_transport_is_reconnecting() -> None:
    from aiohttp import web

    from assistant_gateway.interactive_apps.website_handlers.conversation import (
        WebsiteConversationHandlers,
    )
    from custom_transport.base import TransportReconnectingError

    handlers = WebsiteConversationHandlers(
        application=SimpleNamespace(
            is_task_progress_status_request=lambda _text: False,
            waiting_question_id=lambda _session_key: asyncio.sleep(0, result=None),
        ),  # type: ignore[arg-type]
        config=SimpleNamespace(),  # type: ignore[arg-type]
        logger=logging.getLogger("test.web_chat.reconnecting"),
        runtime=None,
    )
    handlers.operations = SimpleNamespace(
        _require_web_chat_session=lambda _req: SimpleNamespace(canonical_user_id="user_1"),
        _required_web_chat_owner=lambda _sess: "user_1",
    )  # type: ignore[assignment]

    async def fake_payload(_req):
        return (
            {
                "session_key": "sess_1",
                "client_request_id": "req_1",
                "message": "hello",
            },
            [],
        )

    async def fake_early(**_kw):
        return None

    async def fake_submit(**_kw):
        raise TransportReconnectingError()

    handlers._web_chat_payload_and_uploads = fake_payload  # type: ignore[method-assign]
    handlers._senders_web_chat_session = lambda _payload, **_kw: (  # type: ignore[method-assign]
        "sess_1",
        SimpleNamespace(session_key="sess_1", conversation_id="conv_1"),
    )
    handlers._web_chat_early_response = fake_early  # type: ignore[method-assign]
    handlers._submit_web_chat_turn = fake_submit  # type: ignore[method-assign]

    with pytest.raises(web.HTTPServiceUnavailable) as exc_info:
        await handlers._handle_web_chat_message(SimpleNamespace())  # type: ignore[arg-type]
    assert exc_info.value.status == 503
    assert "message server is reconnecting" in (exc_info.value.text or "").lower()
