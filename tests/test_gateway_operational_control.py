from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from assistant_gateway.application.local_responses import (
    GatewayLocalResponseFactory,
    GatewayLocalResponseSettings,
)
from assistant_gateway.application.operational_control import (
    GatewayCancellationReceiptView,
    GatewayObjectiveControlResult,
    GatewayOperationalControlApplication,
    GatewayOperationalControlSettings,
    GatewayStopControlRequest,
    _append_cancellation_receipts,
    _render_objective_control_chat_text,
)
from assistant_gateway.application.request_context import (
    GatewayCommandPerson,
    GatewayRequesterPresentation,
    GatewayRequestRoute,
)
from assistant_gateway.application.team_commands import TeamServicesNoAnswer
from ua_kernel.team_services_errors import TeamServicesUnavailable
from ua_kernel.gateway_domain.sessions import SessionRecord
from custom_messages.contracts.control_v1 import SystemStatusMessage
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta


class _FixedIds:
    def new_correlation_id(self) -> str:
        return "corr_control"


class _FakeSessions:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        self.session = SessionRecord(
            session_key="session_control",
            session_alias=None,
            conversation_id="conv_control",
            last_task_id="task_previous",
            manager_agent_id="manager_1",
            channel_name="website",
            user_id="browser_user",
            chat_id="web-chat",
            thread_id="thread_1",
            status="active",
            created_at="2026-08-17T00:00:00+00:00",
            updated_at="2026-08-17T00:00:00+00:00",
            owner_canonical_user_id="usr_owner",
        )

    def resolve_session(self, **kwargs) -> SessionRecord:
        self.calls.append(kwargs)
        return self.session


class _FakeRequestContext:
    users_enabled = True

    def canonical_user_id(self, route: GatewayRequestRoute) -> str | None:
        return route.canonical_user_id or "usr_resolved"

    def requester_presentation_for_session(
        self,
        _session: SessionRecord,
        _route: GatewayRequestRoute,
    ) -> GatewayRequesterPresentation:
        return GatewayRequesterPresentation(
            canonical_user_id="usr_owner",
            display_name="Owner",
            timezone="America/Chicago",
        )

    def manager_principal(
        self,
        route: GatewayRequestRoute,
    ) -> GatewayCommandPerson:
        return GatewayCommandPerson(
            canonical_user_id=route.canonical_user_id or "usr_owner",
            team_id="test_team",
            roles=("member",),
        )

    def build_gateway_context(
        self,
        *,
        session_key: str,
        delivery_mode: str,
        route: GatewayRequestRoute,
        manager_agent_id: str | None,
        scheduled_job_id: str | None = None,
    ) -> GatewayContext:
        return GatewayContext(
            gateway_instance_name="test",
            session_key=session_key,
            channel_name=route.channel_name,
            user_id=route.user_id,
            canonical_user_id=route.canonical_user_id,
            chat_id=route.chat_id,
            thread_id=route.thread_id,
            delivery_mode=delivery_mode,
            scheduled_job_id=scheduled_job_id,
            schedule_owner_agent_id=manager_agent_id,
        )


class _FakeRequests:
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []
        self.statuses = []

    def record(self, **kwargs) -> None:
        self.records.append(kwargs)

    def update_status(self, correlation_id, status):
        self.statuses.append((correlation_id, status))


class _FakeManager:
    def __init__(self, manager_id: str | None = "manager_1") -> None:
        self.manager_id = manager_id
        self.open_channels: set[str] = set()
        self.published: list[MessageEnvelope] = []

    @asynccontextmanager
    async def response_channel(self, correlation_id: str):
        self.open_channels.add(correlation_id)
        try:
            yield SimpleNamespace()
        finally:
            self.open_channels.remove(correlation_id)


class _FakeResponses:
    def __init__(self) -> None:
        self.target = ("task_active", "corr_active")
        self.target_requests: list[dict[str, object]] = []
        self.unavailable: list[str] = []
        self.awaited: list[dict[str, object]] = []

    async def resolve_target(self, **kwargs):
        self.target_requests.append(kwargs)
        return self.target

    async def queue_manager_unavailable(self, correlation_id: str) -> None:
        self.unavailable.append(correlation_id)

    async def await_terminal_response(self, **kwargs):
        self.awaited.append(kwargs)
        envelope = MessageEnvelope(
            msg_content=SystemStatusMessage(system_status="control applied"),
            msg_meta=MessageMeta(msg_correlation_id="corr_control"),
            msg_header=MessageHeader(from_agent_id="manager_1"),
        )
        return SimpleNamespace(
            correlation_id="corr_control",
            conversation_id="conv_control",
            task_id=None,
            message_type="system_status",
            text="control applied",
            raw_envelope=envelope,
            attachments=(),
        )


class _FakeTeamCommands:
    def __init__(self) -> None:
        self.requests: list[tuple[str, dict[str, object], str]] = []

    async def request(
        self,
        kind: str,
        body: dict[str, object],
        *,
        person_id: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        self.requests.append((kind, dict(body), person_id))
        if kind == "tasks.inventory":
            return {
                "outcome": "ok",
                "roots": [
                    {
                        "root_task_id": "task_active",
                        "state": "in_progress",
                        "conversation_id": "conv_control",
                        "children": [],
                    }
                ],
                "schedules": [],
            }
        return {"outcome": "ok"}


class _UnavailableTeamCommands:
    async def request(self, *_args: object, **_kwargs: object) -> dict[str, object]:
        raise TeamServicesUnavailable("team services unavailable")


def _application(
    *,
    manager_id: str | None = "manager_1",
) -> tuple[
    GatewayOperationalControlApplication,
    _FakeSessions,
    _FakeRequests,
    _FakeManager,
    _FakeResponses,
]:
    sessions = _FakeSessions()
    requests = _FakeRequests()
    manager = _FakeManager(manager_id)
    responses = _FakeResponses()
    team_commands = _FakeTeamCommands()
    application = GatewayOperationalControlApplication(
        settings=GatewayOperationalControlSettings(
            response_route="gateway_response",
            default_session_key="default",
            default_owner_canonical_user_id="usr_default",
        ),
        sessions=sessions,  # type: ignore[arg-type]
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        requests=requests,  # type: ignore[arg-type]
        manager=manager,  # type: ignore[arg-type]
        id_generator=_FixedIds(),  # type: ignore[arg-type]
        team_commands=team_commands,  # type: ignore[arg-type]
        local_responses=GatewayLocalResponseFactory(
            settings=GatewayLocalResponseSettings(
                instance_name="test",
                response_route="gateway_response",
            ),
            id_generator=_FixedIds(),  # type: ignore[arg-type]
        ),
    )
    return application, sessions, requests, manager, responses


@pytest.mark.asyncio
async def test_stop_control_owns_targeting_persistence_and_operational_exchange() -> None:
    application, sessions, requests, manager, responses = _application()

    response = await application.stop(
        GatewayStopControlRequest(
            session_key="session_control",
            route=GatewayRequestRoute(
                channel_name="website",
                user_id="browser_user",
                chat_id="web-chat",
                thread_id="thread_1",
                canonical_user_id="usr_owner",
            ),
        )
    )

    assert response.text.startswith("Active work:\n- task_active: in progress")
    assert manager.open_channels == set()
    assert sessions.calls[0]["owner_canonical_user_id"] == "usr_owner"
    assert sessions.calls[0]["enforce_owner_scope"] is True
    assert responses.target_requests == []
    assert requests.records == [
        {
            "correlation_id": "corr_control",
            "session_key": "session_control",
            "request_kind": "interactive_control",
            "request_text": "/stop",
            "conversation_id": "conv_control",
            "followup_to_task_id": None,
        }
    ]
    assert manager.published == []
    team_commands = application._team_commands
    assert len(team_commands.requests) == 1
    kind, body, person_id = team_commands.requests[0]
    assert kind == "tasks.inventory"
    assert body["offset"] == 0
    assert body["limit"] == 100
    assert person_id == "usr_owner"


@pytest.mark.asyncio
async def test_operational_control_reports_team_services_unavailable_cleanly() -> None:
    application, _sessions, requests, manager, _responses = _application()
    application._team_commands = _UnavailableTeamCommands()  # type: ignore[assignment]

    response = await application.stop(
        GatewayStopControlRequest(session_key="session_control")
    )

    assert "team services unavailable" in response.text.lower()
    assert manager.open_channels == set()
    assert requests.statuses == [("corr_control", "failed")]


@pytest.mark.asyncio
async def test_control_timeout_reports_unconfirmed_outcome_without_claiming_disconnect():
    from unittest.mock import AsyncMock

    application, _sessions, requests, manager, responses = _application()
    application._team_commands = SimpleNamespace(
        request=AsyncMock(side_effect=TeamServicesNoAnswer("timed out"))
    )
    result = await application.stop(GatewayStopControlRequest(
        session_key="session_control", action="cancel", scope="user"))
    assert "not confirmed" in result.text
    assert "may still be processing" in result.text
    assert "reconnect" not in result.text
    assert responses.unavailable == []
    assert manager.manager_id == "manager_1"
    assert requests.statuses == [("corr_control", "timed_out")]


def test_cancellation_render_exposes_missing_restart_barrier_and_c11_counts() -> None:
    lines: list[str] = []
    _append_cancellation_receipts(
        lines,
        (
            GatewayCancellationReceiptView(
                root_task_id="task_degraded",
                confirmed=False,
                cancelled_task_count=1,
                stop_signals_sent=2,
                unconfirmed_worker_count=2,
                state="unconfirmed",
                message=(
                    "Execution graph cancelled locally, but its restart barrier "
                    "could not be persisted."
                ),
            ),
        ),
    )
    rendered = "\n".join(lines)

    assert "task_degraded: not confirmed" in rendered
    assert "1 task(s) withdrawn, 2 active task(s) awaiting stop confirmation" in rendered
    assert "restart barrier could not be persisted" in rendered


def test_c32_refused_control_with_current_status_omits_status_change_and_delete_says_was_deleted() -> None:
    """C32: action_unavailable with current_status never prints 'is now', and completed delete says 'was deleted.'."""
    refused_reply = {"outcome": "action_unavailable", "current_status": "satisfied"}
    refused_result = GatewayObjectiveControlResult(
        objective_id="obj-1",
        action="pause",
        status="satisfied",
        success=False,
        message="Objective obj-1 is satisfied, so it can't be paused. Nothing was changed.",
    )
    refused_rendered = _render_objective_control_chat_text(refused_result, refused_reply)
    assert refused_rendered == "Objective obj-1 is satisfied, so it can't be paused. Nothing was changed."
    assert "is now" not in refused_rendered

    deleted_reply = {"outcome": "ok", "status": "deleted"}
    deleted_result = GatewayObjectiveControlResult(
        objective_id="obj-1",
        action="delete",
        status="deleted",
        success=True,
        message="Objective obj-1 was deleted.",
    )
    deleted_rendered = _render_objective_control_chat_text(deleted_result, deleted_reply)
    assert deleted_rendered == "Objective obj-1 was deleted."
    assert "is now" not in deleted_rendered


@pytest.mark.asyncio
async def test_item8_objective_control_chat_finds_objective_past_first_100_without_hydrating_blobs() -> None:
    """Item 8: /pause objective <id> pages objectives.list via next_offset past the first 100
    without hydrating unrelated details_file blobs, stops once found, and reports not-found cleanly."""

    class _PagedObjectivesTeamCommands:
        def __init__(self) -> None:
            self.requests: list[tuple[str, dict[str, object], str]] = []

        async def request(
            self,
            kind: str,
            body: dict[str, object],
            *,
            person_id: str,
            **_kwargs: object,
        ) -> dict[str, object]:
            self.requests.append((kind, dict(body), person_id))
            if kind == "objectives.list":
                offset = int(body.get("offset") or 0)
                if offset == 0:
                    return {
                        "outcome": "ok",
                        "objectives": [
                            {
                                "objective_id": f"obj_{i:03d}",
                                "seen_version": f"ver_{i:03d}",
                                "title": f"Closed {i}",
                                "status": "satisfied",
                                "details_file": {"blob_id": f"blob_{i:03d}"},
                            }
                            for i in range(100)
                        ],
                        "next_offset": 100,
                    }
                if offset == 100:
                    return {
                        "outcome": "ok",
                        "objectives": [
                            {
                                "objective_id": f"obj_{i:03d}",
                                "seen_version": f"ver_{i:03d}",
                                "title": f"Objective {i}",
                                "status": "active",
                                "details_file": {"blob_id": f"blob_{i:03d}"},
                            }
                            for i in range(100, 120)
                        ],
                        "next_offset": 120,
                    }
                return {"outcome": "ok", "objectives": [], "next_offset": None}
            if kind == "objectives.pause":
                return {
                    "outcome": "ok",
                    "status": "paused",
                    "seen_version": "ver_105_paused",
                }
            raise AssertionError(f"unexpected command {kind}")

    class _ExplodingBlobs:
        async def get(self, _ref: object) -> bytes:
            raise AssertionError("blob hydration should not be called during objective_id lookup")

    application, _sessions, _requests, _manager, _responses = _application()
    paged_commands = _PagedObjectivesTeamCommands()
    application._team_commands = paged_commands  # type: ignore[assignment]
    application._blobs = _ExplodingBlobs()

    # 1. Objective past index 100 (on page 2) is found, pauses with its exact seen_version,
    #    stops paging early (never fetches offset=120), and never hydrates details_file blobs.
    response = await application.stop(
        GatewayStopControlRequest(
            session_key="session_control",
            action="pause_objective",
            scope="objective",
            target_objective_id="obj_105",
            command_text="/pause objective obj_105",
        )
    )
    assert "Objective obj_105 is now paused." in response.text
    list_offsets = [body["offset"] for kind, body, _pid in paged_commands.requests if kind == "objectives.list"]
    assert list_offsets == [0, 100]
    pause_calls = [(body, pid) for kind, body, pid in paged_commands.requests if kind == "objectives.pause"]
    assert len(pause_calls) == 1
    assert pause_calls[0][0]["objective_id"] == "obj_105"
    assert pause_calls[0][0]["seen_version"] == "ver_105"

    # 2. Missing Objective pages through all pages until next_offset is None and reports not-found.
    paged_commands.requests.clear()
    missing_response = await application.stop(
        GatewayStopControlRequest(
            session_key="session_control",
            action="pause_objective",
            scope="objective",
            target_objective_id="obj_does_not_exist",
            command_text="/pause objective obj_does_not_exist",
        )
    )
    assert "No Objective obj_does_not_exist was found for you" in missing_response.text
    missing_offsets = [body["offset"] for kind, body, _pid in paged_commands.requests if kind == "objectives.list"]
    assert missing_offsets == [0, 100, 120]


@pytest.mark.asyncio
async def test_f1_objective_lookup_raises_unavailable_on_stalled_cursor_and_page_cap(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """F1: _find_objective_digest never falsely reports 'not found' when next_offset stalls or hits page cap."""

    import logging
    from assistant_gateway.application import operational_control

    # 1. Non-advancing cursor (next_offset <= offset) -> warning response, NOT 'not found'.
    class _StalledCursorCommands:
        async def request(self, kind: str, body: dict[str, object], **_kwargs: object) -> dict[str, object]:
            assert kind == "objectives.list"
            return {
                "outcome": "ok",
                "objectives": [{"objective_id": "obj_other", "seen_version": "v1"}],
                "next_offset": int(body.get("offset") or 0),
            }

    app_stalled, _sessions, reqs_stalled, _mgr, _resp = _application()
    app_stalled._team_commands = _StalledCursorCommands()  # type: ignore[assignment]
    with caplog.at_level(logging.WARNING):
        res_stalled = await app_stalled.stop(
            GatewayStopControlRequest(
                session_key="session_control",
                action="pause_objective",
                scope="objective",
                target_objective_id="obj_target",
                command_text="/pause objective obj_target",
            )
        )
    assert res_stalled.message_level == "warning"
    assert "non-advancing page cursor" in res_stalled.text
    assert "No Objective" not in res_stalled.text
    assert reqs_stalled.statuses == [("corr_control", "failed")]
    assert "event=gateway_objective_lookup_stalled_cursor" in caplog.text

    # 2. Page-cap exhaustion while next_offset is still non-None -> warning response, NOT 'not found'.
    monkeypatch.setattr(operational_control, "_MAX_OBJECTIVES_LIST_PAGES", 2)

    class _EndlessPagesCommands:
        def __init__(self) -> None:
            self.offsets: list[int] = []

        async def request(self, kind: str, body: dict[str, object], **_kwargs: object) -> dict[str, object]:
            assert kind == "objectives.list"
            offset = int(body.get("offset") or 0)
            self.offsets.append(offset)
            return {
                "outcome": "ok",
                "objectives": [{"objective_id": f"obj_p{offset}", "seen_version": f"v{offset}"}],
                "next_offset": offset + 1,
            }

    app_cap, _sessions2, reqs_cap, _mgr2, _resp2 = _application()
    endless = _EndlessPagesCommands()
    app_cap._team_commands = endless  # type: ignore[assignment]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res_cap = await app_cap.stop(
            GatewayStopControlRequest(
                session_key="session_control",
                action="pause_objective",
                scope="objective",
                target_objective_id="obj_beyond_cap",
                command_text="/pause objective obj_beyond_cap",
            )
        )
    assert endless.offsets == [0, 1]
    assert res_cap.message_level == "warning"
    assert "exceeded 2 pages" in res_cap.text
    assert "No Objective" not in res_cap.text
    assert reqs_cap.statuses == [("corr_control", "failed")]
    assert "event=gateway_objective_lookup_page_cap_reached" in caplog.text

    # 3. Non-integer next_offset cursor (C12) -> warning response, NOT 'not found' or unhandled ValueError.
    class _InvalidCursorCommands:
        async def request(self, kind: str, body: dict[str, object], **_kwargs: object) -> dict[str, object]:
            del body
            assert kind == "objectives.list"
            return {
                "outcome": "ok",
                "objectives": [{"objective_id": "obj_other", "seen_version": "v1"}],
                "next_offset": "abc",
            }

    app_invalid, _sessions3, reqs_invalid, _mgr3, _resp3 = _application()
    app_invalid._team_commands = _InvalidCursorCommands()  # type: ignore[assignment]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        res_invalid = await app_invalid.stop(
            GatewayStopControlRequest(
                session_key="session_control",
                action="pause_objective",
                scope="objective",
                target_objective_id="obj_bad_cursor",
                command_text="/pause objective obj_bad_cursor",
            )
        )
    assert res_invalid.message_level == "warning"
    assert "invalid page cursor" in res_invalid.text
    assert "No Objective" not in res_invalid.text
    assert reqs_invalid.statuses == [("corr_control", "failed")]
    assert "event=gateway_objective_lookup_invalid_cursor" in caplog.text
