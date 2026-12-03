from __future__ import annotations

from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from assistant_gateway.application.local_responses import (
    GatewayLocalResponseFactory,
    GatewayLocalResponseSettings,
)
from assistant_gateway.application.objective_control_text import objective_control_text
from assistant_gateway.application.operational_control import (
    GatewayCancellationReceiptView,
    GatewayObjectiveControlResult,
    GatewayOperationalControlApplication,
    GatewayOperationalControlSettings,
    GatewayStopControlRequest,
    _append_cancellation_receipts,
    _render_inventory_text,
    _render_objective_control_chat_text,
)
from assistant_gateway.application.request_context import (
    GatewayCommandPerson,
    GatewayRequesterPresentation,
    GatewayRequestRoute,
)
from assistant_gateway.application.team_commands import (
    TeamServicesNoAnswer,
    TeamServicesUnavailable,
)
from assistant_gateway.domain.sessions import SessionRecord
from custom_messages.contracts.control_v1 import SystemStatusMessage
from custom_messages.contracts.envelope_v1 import MessageEnvelope
from custom_messages.contracts.routing_v1 import GatewayContext, MessageHeader, MessageMeta
from custom_messages.enums import ObjectiveStatus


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

    async def publish_operational(self, envelope: MessageEnvelope) -> None:
        self.published.append(envelope)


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
            manager_named_agent_type="TeamArchitect",
            default_session_key="default",
            default_owner_canonical_user_id="usr_default",
        ),
        sessions=sessions,  # type: ignore[arg-type]
        request_context=_FakeRequestContext(),  # type: ignore[arg-type]
        requests=requests,  # type: ignore[arg-type]
        manager=manager,  # type: ignore[arg-type]
        responses=responses,  # type: ignore[arg-type]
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


@pytest.mark.parametrize(
    ("item_count", "objective_ids", "expected"),
    [
        (5, ["objective_a", "objective_a"], "5 scheduled items and 1 scheduled objective"),
    ],
)
def test_scheduled_work_summary_is_compact(item_count, objective_ids, expected) -> None:
    schedules = [
        {
            "schedule_id": f"schedule_{index}",
            "schedule_name": "A job name that belongs in the dashboard",
            "objective_id": objective_id,
        }
        for index, objective_id in enumerate([None] * item_count + objective_ids)
    ]

    rendered = _render_inventory_text([], schedules, review_url="/webchat?view=objectives")

    assert f"Scheduled work: {expected}." in rendered
    assert "Future scheduled work is separate and was not stopped." in rendered
    assert "[Review schedules and objectives](/webchat?view=objectives)" in rendered
    assert "A job name" not in rendered
    assert "schedule_" not in rendered
    assert len(rendered.splitlines()) <= 5
    channel_text = _render_inventory_text([], schedules)
    assert "/schedules" in channel_text
    assert "/webchat" not in channel_text


def test_a_refused_objective_control_is_explained_and_not_reported_as_done() -> None:
    """A refusal changed nothing: no "is now" line, and the reason in plain words."""
    reply = {
        "outcome": "action_unavailable",
        "current_status": "satisfied",
        "message": "Objective is satisfied.",
    }
    result = GatewayObjectiveControlResult(
        objective_id="objective_1",
        action="resume",
        status="unknown",
        success=False,
        message="Objective is satisfied.",
    )

    rendered = _render_objective_control_chat_text(result, reply)

    assert rendered.splitlines()[0] == (
        "Objective objective_1 is satisfied, so it can't be resumed. Nothing was changed."
    )
    assert "is now" not in rendered
    assert "action_unavailable" not in rendered


@pytest.mark.parametrize(
    ("action", "reply", "status", "expected"),
    [
        (
            "pause",
            {
                "outcome": "ok",
                "status": "paused",
                "incomplete": [
                    {"part": "schedule", "id": "sched_1"},
                    {"part": "policy", "id": "policy_1"},
                ],
            },
            ObjectiveStatus.PAUSED.value,
            "Not every part finished: schedule sched_1, work-session setting policy_1. "
            "Send /pause objective objective_1 again to retry.",
        ),
        (
            "delete",
            {
                "outcome": "ok",
                "status": "deleting",
                "incomplete": [
                    {"part": "task", "id": "task_1"},
                    {"part": "objective", "id": "objective_1"},
                ],
            },
            ObjectiveStatus.DELETING.value,
            "Objective objective_1 is still being deleted; these did not finish: task task_1 (its "
            "stop was not confirmed), recording which links it changed. Send /delete objective "
            "objective_1 again to retry.",
        ),
        (
            "pause",
            {
                "outcome": "changed_since_read",
            },
            "unknown",
            "Objective objective_1 has changed since the version this request was based on, so "
            "nothing was done. Check /objectives and try again.",
        ),
    ],
)
def test_objective_control_outcomes_are_worded_for_people(action, reply, status, expected) -> None:
    result = GatewayObjectiveControlResult(
        objective_id="objective_1",
        action=action,
        status=status,
        success=False,
        message="",
    )

    rendered = _render_objective_control_chat_text(result, reply)

    assert expected in rendered.splitlines()
    assert "Control incomplete:" not in rendered


def test_the_web_page_shows_a_finished_objective_control_in_words() -> None:
    reply = {"outcome": "ok", "status": "paused"}
    assert objective_control_text("pause", "objective_1", reply) == "Objective objective_1 is now paused."


def test_the_status_line_matches_what_the_control_did() -> None:
    """An unfinished deletion reads "being deleted"; an unfinished pause promises nothing."""
    deleting_reply = {
        "outcome": "ok",
        "status": "deleting",
        "incomplete": [{"part": "schedule", "id": "sched_1"}],
    }
    deleting = GatewayObjectiveControlResult(
        objective_id="objective_1",
        action="delete",
        status=ObjectiveStatus.DELETING.value,
        success=False,
        message="",
    )
    pause_reply = {
        "outcome": "ok",
        "status": "paused",
        "incomplete": [{"part": "schedule", "id": "sched_1"}],
    }
    unfinished_pause = GatewayObjectiveControlResult(
        objective_id="objective_1",
        action="pause",
        status=ObjectiveStatus.PAUSED.value,
        success=False,
        message="",
    )

    deleting_text = _render_objective_control_chat_text(deleting, deleting_reply)
    pause_text = _render_objective_control_chat_text(unfinished_pause, pause_reply)

    assert deleting_text.splitlines()[0] == "Objective objective_1 is now being deleted."
    assert "deleting" not in deleting_text
    assert pause_text.splitlines()[0] == "Objective objective_1 is now paused."
    assert "Future managed runs are paused" not in pause_text


def test_a_pause_sent_for_a_deleted_objective_reports_only_the_deletion() -> None:
    reply = {"outcome": "action_unavailable", "current_status": "deleted"}
    result = GatewayObjectiveControlResult(
        objective_id="objective_1",
        action="pause",
        status="deleted",
        success=False,
        message="",
    )

    rendered = _render_objective_control_chat_text(result, reply)

    assert rendered.splitlines()[0] == "Objective objective_1 was already deleted."
    assert "is now" not in rendered
    assert "Future managed runs are paused" not in rendered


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


@pytest.mark.parametrize(
    ("action", "reply", "expected"),
    [
        (
            "pause",
            {"outcome": "ok", "incomplete": [{"part": "schedule", "id": "sched_1"}]},
            "Not every part finished: schedule sched_1. In chat, send /pause objective objective_1 to retry.",
        ),
        (
            "abandon",
            {"outcome": "ok", "incomplete": [{"part": "heartbeat", "id": "hb_1"}]},
            "Not every part finished: heartbeat item hb_1. In chat, send /abandon objective objective_1 to retry.",
        ),
        (
            "delete",
            {"outcome": "ok", "incomplete": [{"part": "schedule", "id": "sched_1"}]},
            "Objective objective_1 is still being deleted; these did not finish: schedule sched_1. "
            "Choose Delete again to retry.",
        ),
        (
            "pause",
            {"outcome": "changed_since_read"},
            "Objective objective_1 has changed since the version this request was based on, so "
            "nothing was done. Refresh the page and try again.",
        ),
    ],
)
def test_the_web_page_words_the_next_step_for_the_page(action, reply, expected) -> None:
    """The page has no Pause or Abandon button for those Objectives, so their retry goes through chat."""
    assert objective_control_text(action, "objective_1", reply, for_web=True) == expected
