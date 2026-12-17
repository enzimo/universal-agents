from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from assistant_gateway.bootstrap import bootstrap_instance
from assistant_gateway.application.thread_guidance import NOT_STARTED_TEXT, UNCONFIRMED_TEXT
from ua_kernel.gateway_domain.request_state import RUN_STATE_RUNNING
from runtime_settings.instance_config import GatewayInstanceConfig
from assistant_gateway.gateway import (
    UserGateway,
)
from assistant_gateway.store import GatewayStateStore
from custom_messages.contracts.envelope_v1 import MessageEnvelope


def _config(tmp_path: Path) -> GatewayInstanceConfig:
    return GatewayInstanceConfig.create(
        instance_name="steering_test",
        instance_root=str(tmp_path),
        team_id="team_steering",
        timezone="UTC",
        manager_agent_id="manager_agent_1",
        response_queue_name="team_steering_gateway",
        heartbeat_enabled=False,
        quiet_hours_enabled=False,
    )


async def _send_task_steering(
    gateway: UserGateway,
    text: str,
    *,
    session_key: str,
    target_task_id: str,
    canonical_user_id: str | None = None,
):
    session = gateway.session_repository.get_session(session_key)
    assert session is not None
    gateway.state_store.record_request(
        correlation_id="corr_running",
        session_key=session_key,
        request_kind="interactive",
        request_text="Prepare the report",
        conversation_id=session.conversation_id,
        followup_to_task_id=None,
        active_task_id=target_task_id,
        run_state=RUN_STATE_RUNNING,
    )
    return await gateway.application.send_user_message(
        text, session_key=session_key, canonical_user_id=canonical_user_id
    )


class _SteeringTeamServices:
    """In-process ``svc.team.tasks.steer`` stub that accepts every steer request."""

    def __init__(self) -> None:
        self.steers: list[tuple[dict[str, object], str, str]] = []

    async def command(
        self,
        kind: str,
        body: dict[str, object],
        *,
        person_ref: str,
        request_id: str,
        timeout: object = None,
        attempts: int | None = None,
    ) -> dict[str, object]:
        del timeout, attempts
        assert kind == "tasks.steer"
        self.steers.append((dict(body), person_ref, request_id))
        return {"outcome": "ok", "steer_id": body["steer_id"], "state": "accepted"}


class _NotStartedTeamServices:
    """In-process ``svc.team.tasks.steer`` stub that reports ``not_started``."""

    def __init__(self) -> None:
        self.steers: list[tuple[dict[str, object], str, str]] = []

    async def command(
        self,
        kind: str,
        body: dict[str, object],
        *,
        person_ref: str,
        request_id: str,
        timeout: object = None,
        attempts: int | None = None,
    ) -> dict[str, object]:
        del timeout, attempts
        assert kind == "tasks.steer"
        self.steers.append((dict(body), person_ref, request_id))
        return {"outcome": "not_started", "message": "Target task has not started yet."}


class _CaptureDurableTransport:
    def __init__(self) -> None:
        self.durable: list[MessageEnvelope] = []

    async def publish_durable(
        self,
        envelope: MessageEnvelope,
        *,
        routing_key: str,
    ) -> None:
        del routing_key
        self.durable.append(envelope)


@pytest.mark.asyncio
async def test_gateway_task_steering_sends_session_owners_person_ref(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.user.display_name = "Riley"
    config.gateway.users.enabled = True
    config.save()
    bootstrap_instance(config)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    team_services = _SteeringTeamServices()
    gateway = UserGateway(
        config,
        state_store=store,
        team_services=team_services,
    )
    alice = store.create_gateway_user(
        display_name="Alice",
        timezone="America/Chicago",
    )
    store.create_team_membership(
        canonical_user_id=alice.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )
    gateway._identity_service._people_directory.record(alice.canonical_user_id)
    session = store.create_session(
        session_key="website:web-chat:alice",
        conversation_id="conversation_alice",
        manager_agent_id=config.manager.manager_agent_id,
        channel_name="website",
        user_id=alice.canonical_user_id,
        chat_id="web-chat",
        owner_canonical_user_id=alice.canonical_user_id,
    )

    response = await _send_task_steering(
        gateway,
        "include Alice's constraint",
        session_key=session.session_key,
        target_task_id="task_active",
        canonical_user_id=alice.canonical_user_id,
    )

    assert response.text == "👍"
    assert len(team_services.steers) == 1
    body, person_ref, request_id = team_services.steers[0]
    assert body["task_id"] == "task_active"
    assert body["text"] == "include Alice's constraint"
    assert body["steer_id"] == request_id
    alice_ref = gateway._identity_service._people_directory.person_ref(alice.canonical_user_id)
    assert person_ref == alice_ref


@pytest.mark.asyncio
async def test_guidance_for_a_task_the_lead_has_not_admitted_is_held_without_new_work(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    config.gateway.users.enabled = True
    config.save()
    bootstrap_instance(config)
    store = GatewayStateStore(str(tmp_path / "gateway.db"))
    transport = _CaptureDurableTransport()
    team_services = _NotStartedTeamServices()
    gateway = UserGateway(
        config,
        state_store=store,
        team_services=team_services,
    )
    user = store.create_gateway_user(
        display_name="Web User",
        timezone="UTC",
    )
    store.create_team_membership(
        canonical_user_id=user.canonical_user_id,
        team_id=config.gateway.team_id,
        role="member",
    )
    gateway._identity_service._people_directory.record(user.canonical_user_id)
    session = store.create_session(
        session_key="website:web-chat:stale-steering",
        conversation_id="conversation_stale_steering",
        manager_agent_id=config.manager.manager_agent_id,
        channel_name="website",
        user_id=user.canonical_user_id,
        chat_id="web-chat",
        owner_canonical_user_id=user.canonical_user_id,
    )
    gateway.state_store.record_request(
        correlation_id="corr_stale_active_task",
        session_key=session.session_key,
        request_kind="interactive",
        request_text="Long-running request",
        conversation_id=session.conversation_id,
        followup_to_task_id="task_previous",
        active_task_id="task_waiting_for_admission",
        run_state=RUN_STATE_RUNNING,
        status="pending",
    )

    response = await gateway.application.send_user_message(
        "restart yourself",
        session_key=session.session_key,
        channel_name="website",
        user_id=user.canonical_user_id,
        chat_id="web-chat",
        original_message_id="web_restart_request",
        canonical_user_id=user.canonical_user_id,
    )

    assert response.message_type == "task_steering"
    assert response.text == NOT_STARTED_TEXT
    assert len(team_services.steers) == 1
    assert transport.durable == []
    running = gateway.state_store.get_request("corr_stale_active_task")
    assert running.run_state == RUN_STATE_RUNNING
    guidance = gateway.state_store.get_request(response.correlation_id)
    assert guidance.request_kind == "task_steering"
    assert guidance.status == "held"
    held = gateway.request_repository.get_held_guidance(response.correlation_id)
    assert held.target_correlation_id == running.correlation_id
    history = gateway._transcript_service.history_page(
        owner_canonical_user_id=session.owner_canonical_user_id,
        session_key=session.session_key,
        before_cursor=None,
    )
    assert [message.content for message in history.messages] == [
        "restart yourself",
        NOT_STARTED_TEXT,
    ]


@pytest.mark.asyncio
async def test_uncertain_request_publication_keeps_later_messages_on_that_request(
    tmp_path: Path,
) -> None:
    from tests.protocol1_work_support import attach_gateway_protocol1_work

    team_services = _SteeringTeamServices()
    gateway = UserGateway(_config(tmp_path), team_services=team_services)
    attach_gateway_protocol1_work(gateway)
    attempts = 0

    async def fail_send_task_request(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        # The broker may have saved the message before this error.
        raise RuntimeError("Publication acknowledgment was lost")

    gateway.protocol1_work_bridge.send_task_request = fail_send_task_request  # type: ignore[method-assign]
    session = gateway.application.start_new_session()

    with pytest.raises(RuntimeError, match="acknowledgment was lost"):
        await gateway.application.send_user_message(
            "Prepare the report", session_key=session.session_key
        )
    running = gateway._request_service.running_request(
        session_key=session.session_key, conversation_id=session.conversation_id
    )
    assert running is not None
    response = await gateway.application.send_user_message(
        "Use June figures", session_key=session.session_key
    )

    assert response.message_type == "task_steering"
    assert attempts == 1
    body, _person_ref, _req_id = team_services.steers[0]
    assert body["task_id"] == running.active_task_id
    assert body["text"] == "Use June figures"


@pytest.mark.asyncio
async def test_newer_guidance_waits_for_an_older_in_flight_publication(tmp_path: Path) -> None:
    class DelayedFirstGuidance(_SteeringTeamServices):
        def __init__(self):
            super().__init__()
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def command(self, kind, body, *, person_ref, request_id, timeout=None, attempts=None):
            if body.get("text") == "First guidance":
                self.entered.set()
                await self.release.wait()
            return await super().command(
                kind, body, person_ref=person_ref, request_id=request_id, timeout=timeout, attempts=attempts
            )

    team_services = DelayedFirstGuidance()
    gateway = UserGateway(_config(tmp_path), team_services=team_services)
    session = gateway.application.start_new_session()
    first = asyncio.create_task(_send_task_steering(
        gateway, "First guidance", session_key=session.session_key, target_task_id="task_running"
    ))
    try:
        async with asyncio.timeout(10):
            await team_services.entered.wait()
            second = await gateway.application.send_user_message(
                "Second guidance", session_key=session.session_key
            )
            assert team_services.steers == []
            # The timer must obey the same ordering as a direct send.
            await gateway._thread_guidance.retry_held()
            assert team_services.steers == []
            team_services.release.set()
            await first
            await gateway._thread_guidance.retry_held()
    finally:
        team_services.release.set()
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)

    assert [body["text"] for body, _p, _r in team_services.steers] == [
        "First guidance", "Second guidance"
    ]
    assert gateway.request_repository.get_held_guidance(second.correlation_id) is None


@pytest.mark.asyncio
async def test_a_pending_answer_keeps_the_guidance_and_the_later_messages_behind_it(tmp_path: Path) -> None:
    """When team services answers retry_later, the gateway keeps the message and keeps later messages behind it."""

    class PendingTwice(_SteeringTeamServices):
        def __init__(self):
            super().__init__()
            self.pending_left = {"First guidance": 2}

        async def command(self, kind, body, *, person_ref, request_id, timeout=None, attempts=None):
            text = str(body.get("text") or "")
            if not self.pending_left.get(text):
                return await super().command(
                    kind, body, person_ref=person_ref, request_id=request_id, timeout=timeout, attempts=attempts
                )
            self.pending_left[text] -= 1
            self.steers.append((dict(body), person_ref, request_id))
            return {
                "outcome": "retry_later",
                "message": "The guidance could not be passed on yet.",
            }

    team_services = PendingTwice()
    gateway = UserGateway(_config(tmp_path), team_services=team_services)
    session = gateway.application.start_new_session()

    first = await _send_task_steering(
        gateway, "First guidance", session_key=session.session_key, target_task_id="task_running"
    )
    assert first.text == UNCONFIRMED_TEXT
    assert gateway.request_repository.get_held_guidance(first.correlation_id) is not None

    # A later message: the held one goes first, is answered retry_later again, and keeps it back.
    second = await gateway.application.send_user_message("Second guidance", session_key=session.session_key)
    assert second.text == UNCONFIRMED_TEXT
    assert [body["text"] for body, _p, _r in team_services.steers] == ["First guidance"] * 2

    # The retry timer's next send is accepted; then the later message goes.
    await gateway._thread_guidance.retry_held()

    assert [body["text"] for body, _p, _r in team_services.steers] == [
        "First guidance", "First guidance", "First guidance", "Second guidance"
    ]
    assert gateway.request_repository.get_held_guidance(first.correlation_id) is None
    assert gateway.request_repository.get_held_guidance(second.correlation_id) is None


@pytest.mark.asyncio
async def test_unconfirmed_older_guidance_keeps_its_order_after_gateway_restart(tmp_path: Path) -> None:
    config = _config(tmp_path)
    path = str(tmp_path / "gateway.db")
    first_team_services = _NotStartedTeamServices()
    first_gateway = UserGateway(config, state_store=GatewayStateStore(path), team_services=first_team_services)
    session = first_gateway.application.start_new_session()
    first = await _send_task_steering(
        first_gateway, "First guidance", session_key=session.session_key, target_task_id="task_running"
    )
    assert first_gateway.request_repository.get_held_guidance(first.correlation_id) is not None

    next_team_services = _NotStartedTeamServices()
    next_gateway = UserGateway(config, state_store=GatewayStateStore(path), team_services=next_team_services)
    second = await next_gateway.application.send_user_message("Second guidance", session_key=session.session_key)
    await next_gateway._thread_guidance.retry_held()

    assert next_team_services.steers
    assert all(body["text"] == "First guidance" for body, _p, _r in next_team_services.steers)
    assert next_gateway.request_repository.get_held_guidance(second.correlation_id) is not None


@pytest.mark.asyncio
async def test_held_guidance_retry_logs_info_on_first_and_transitions_debug_on_unchanged_and_cleans_up(
    tmp_path: Path, caplog
) -> None:
    """Publish and held logs emit INFO on first attempt and reason changes, DEBUG on unchanged retries, and clean up."""

    import logging
    from assistant_gateway.application.team_commands import TeamCommandRefused

    class _ScriptedTeamServices:
        def __init__(self, responses: list[object]) -> None:
            self._responses = list(responses)
            self.calls = 0

        async def command(self, kind, body, *, person_ref, request_id, timeout=None, attempts=None):
            del kind, person_ref, request_id, timeout, attempts
            self.calls += 1
            nxt = self._responses.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            if nxt == "accepted":
                return {"outcome": "ok", "steer_id": body["steer_id"], "state": "accepted"}
            return nxt

    scripted = _ScriptedTeamServices(
        [
            {"outcome": "not_started", "message": "not started yet"},
            {"outcome": "not_started", "message": "still not started"},
            {"outcome": "retry_later", "message": "unconfirmed"},
            {"outcome": "retry_later", "message": "still unconfirmed"},
            {"outcome": "retry_later", "message": "still unconfirmed"},
            {"outcome": "not_started", "message": "back to not started"},
            TeamCommandRefused("temporary error", code="handler_failed"),
            "accepted",
        ]
    )
    gateway = UserGateway(_config(tmp_path), team_services=scripted)
    tg = gateway._thread_guidance
    session = gateway.application.start_new_session()

    def _events(level: int) -> list[str]:
        found: list[str] = []
        for rec in caplog.records:
            if rec.levelno != level:
                continue
            msg = rec.getMessage()
            for name in (
                "gateway_task_steering_publish",
                "gateway_guidance_held",
                "gateway_guidance_settled",
                "gateway_held_guidance_send_failed",
            ):
                if f"event={name}" in msg:
                    found.append(name)
        return found

    # 1. First attempt -> not_started: both publish and held logged at INFO.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        first = await _send_task_steering(
            gateway, "Focus on step 2", session_key=session.session_key, target_task_id="task_running"
        )
    corr = first.correlation_id
    assert corr in tg._log_state
    assert _events(logging.INFO) == ["gateway_task_steering_publish", "gateway_guidance_held"]
    assert _events(logging.DEBUG) == []

    # 2. Unchanged retry (still not_started): both publish and held demoted to DEBUG.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.INFO) == []
    assert _events(logging.DEBUG) == ["gateway_task_steering_publish", "gateway_guidance_held"]

    # 3. Transition not_started -> unconfirmed: held logs at INFO (publish ran before reply so DEBUG).
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.INFO) == ["gateway_guidance_held"]
    assert _events(logging.DEBUG) == ["gateway_task_steering_publish"]

    # 4. Retry immediately after reason transition (still unconfirmed): publish logs at INFO once, held at DEBUG.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.INFO) == ["gateway_task_steering_publish"]
    assert _events(logging.DEBUG) == ["gateway_guidance_held"]

    # 5. Subsequent unchanged unconfirmed retry: both demoted to DEBUG.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.INFO) == []
    assert _events(logging.DEBUG) == ["gateway_task_steering_publish", "gateway_guidance_held"]

    # 6. Transition back unconfirmed -> not_started: held logs at INFO.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.INFO) == ["gateway_guidance_held"]
    assert _events(logging.DEBUG) == ["gateway_task_steering_publish"]

    # 7. Transient unsigned refusal keeps WARNING alert unchanged and logs held transition at INFO.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.WARNING) == ["gateway_held_guidance_send_failed"]
    assert _events(logging.INFO) == ["gateway_task_steering_publish", "gateway_guidance_held"]

    # 8. Accepted -> settled logs INFO and cleans up per-correlation log state.
    caplog.clear()
    with caplog.at_level(logging.DEBUG):
        await tg.retry_held()
    assert _events(logging.INFO) == ["gateway_task_steering_publish", "gateway_guidance_settled"]
    assert corr not in tg._log_state

    # 9. Stale log-state entries for guidance rows that disappear before retry_held() are pruned.
    scripted2 = _ScriptedTeamServices([{"outcome": "not_started", "message": "waiting"}])
    gateway2 = UserGateway(_config(tmp_path / "stale"), team_services=scripted2)
    session2 = gateway2.application.start_new_session()
    held_resp = await _send_task_steering(
        gateway2, "Stale guidance", session_key=session2.session_key, target_task_id="task_stale"
    )
    stale_corr = held_resp.correlation_id
    assert stale_corr in gateway2._thread_guidance._log_state
    gateway2.request_repository.release_held_guidance(stale_corr, status="accepted")
    await gateway2._thread_guidance.retry_held()
    assert stale_corr not in gateway2._thread_guidance._log_state
