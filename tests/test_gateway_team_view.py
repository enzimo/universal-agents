"""The gateway's team view (assistant_gateway.team_view) with a stand-in for the team's record reader.

The reader (``custom_transport.protocol1.team_agents.TeamAgents``) has its own tests; here a
stand-in gives the view exactly the members, departures and failures each case needs, and a
stand-in host answers ``agent.status``.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional
from unittest.mock import AsyncMock

import pytest

from assistant_gateway import team_view
from assistant_gateway.application.manager_client import GatewayManagerClient, GatewayManagerClientSettings
from assistant_gateway.application.reply_leftovers import ArrivalRoute
from assistant_gateway.team_view import GatewayTeamView, TeamLeadFollower
from custom_messages.contracts.control_v1 import AgentStatus
from custom_messages.wire.frame import ReplayKey, VerifiedFrame
from custom_messages.wire.models import AgentStatusReplyOk, ReplyErrorNotAllowed
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.live import ServiceUnavailable
from custom_transport.protocol1.team_agents import READER_STOPPED, TeamAgent
from tests.test_gateway_manager_transitions import transition_service

TEAM = "team_test"


def member(agent_id: str, *, lead: bool = False, state: str = "idle", name: Optional[str] = None,
           other_contract: Optional[str] = None, minute: int = 0) -> TeamAgent:
    return TeamAgent(agent=agent_id, agent_type="TeamArchitect" if lead else "Researcher",
                     display_name=name if name is not None else agent_id, state=state, accepting_work=True,
                     since=datetime(2026, 11, 11, 9, minute, tzinfo=timezone.utc), host="lead",
                     session=f"s-{agent_id}", is_lead=lead, other_contract=other_contract)


class Reader:
    """Stands in for TeamAgents: one instance per test, built by the view through ``team_view.TeamAgents``."""

    def __init__(self) -> None:
        self.ready = asyncio.Event()
        self.catches_up = True
        # The members a run finds when it catches up (a restarted reader reads the buckets again).
        self.found: tuple[TeamAgent, ...] = ()
        self.fail_runs = 0
        self.runs = 0
        self.crash = asyncio.Event()
        self._listeners: list[Callable[[frozenset[str]], None]] = []
        self._view: dict[str, TeamAgent] = {}
        self._departures: dict[str, str] = {}
        self.components: list = []

    def __call__(self, host: Any, team: str, **_: Any) -> "Reader":
        return self

    def listen(self, listener: Callable[[frozenset[str]], None]) -> None:
        self._listeners.append(listener)

    def live(self) -> Mapping[str, TeamAgent]:
        return dict(self._view)

    def agent(self, agent_id: str) -> Optional[TeamAgent]:
        return self._view.get(agent_id)

    def lead(self) -> Optional[TeamAgent]:
        leads = [item for item in self._view.values() if item.is_lead]
        return leads[0] if len(leads) == 1 else None

    def departure_reason(self, agent_id: str) -> Optional[str]:
        return self._departures.get(agent_id)

    def host_components(self) -> list:
        return list(self.components)

    def other_contract_hosts(self) -> dict:
        return {}

    def publish(self, *members: TeamAgent, reasons: Optional[dict[str, str]] = None) -> None:
        """The view as the reader would publish it next: these members, the others gone for ``reasons``."""

        view = {item.agent: item for item in members}
        changed = frozenset(agent for agent in set(view) | set(self._view) if view.get(agent) != self._view.get(agent))
        self._departures.update(reasons or {})
        for agent in view:
            self._departures.pop(agent, None)
        self._view = view
        for listener in self._listeners:
            listener(changed)

    async def run(self, stop: asyncio.Event) -> None:
        """As TeamAgents.run: catches up (unless told not to), and on its way out clears readiness and publishes
        an empty view with every member's reason READER_STOPPED."""

        self.runs += 1
        if self.runs <= self.fail_runs:
            raise RuntimeError("the reader failed")
        try:
            if self.catches_up:
                if self.found:
                    self.publish(*self.found)
                self.ready.set()
            crash = asyncio.create_task(self.crash.wait())
            stopping = asyncio.create_task(stop.wait())
            await asyncio.wait({crash, stopping}, return_when=asyncio.FIRST_COMPLETED)
            crash.cancel()
            stopping.cancel()
            if self.crash.is_set() and not stop.is_set():
                self.crash.clear()
                raise RuntimeError("the reader crashed")
        finally:
            self.ready.clear()
            self.publish(reasons={agent: READER_STOPPED for agent in self._view})


class Host:
    """Stands in for the gateway's joined MessageHost: ``agent.status`` answers by agent id."""

    def __init__(self, answers: Optional[dict[str, Any]] = None) -> None:
        self.identity = SimpleNamespace(installation="install_test")
        self.answers = answers or {}
        self.asked: list[str] = []
        self.live = SimpleNamespace(request=self._request,
                                    trust=SimpleNamespace(store=SimpleNamespace(contract_sha256="1" * 64)))

    async def _request(self, kind: str, body: dict, audience: dict, *, team: str, timeout: float) -> Any:
        agent_id = audience["id"]
        self.asked.append(agent_id)
        answer = self.answers.get(agent_id, {"outcome": "ok"})
        if answer == "hang":
            await asyncio.Event().wait()
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, dict) and answer.get("outcome") == "ok":
            from custom_messages.wire.models import AgentStatusReplyOkFindingsItem

            body_fields = {"outcome": "ok", "has_capacity": None, **answer}
            if isinstance(body_fields.get("findings"), list):
                body_fields["findings"] = [
                    AgentStatusReplyOkFindingsItem.model_construct(**item)
                    if isinstance(item, dict)
                    else item
                    for item in body_fields["findings"]
                ]
            typed_body = AgentStatusReplyOk.model_construct(**body_fields)
        else:
            typed_body = ReplyErrorNotAllowed.model_construct(**(answer if isinstance(answer, dict) else {}))
        return VerifiedFrame(
            frame=SimpleNamespace(kind=kind),  # type: ignore[arg-type]
            body=typed_body,
            certificate=None,
            session=None,
            authority=None,
            replay_key=ReplayKey("install_test", "host_1", 1, f"status-{agent_id}"),
            frame_digest="d",
            raw={"body": answer},
        )


async def until(condition: Callable[[], bool], timeout: float = 2.0) -> None:
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


class Running:
    """A view running on a stand-in reader and host, stopped at the end of the test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, reader: Reader, host: Host, **options: Any) -> None:
        monkeypatch.setattr(team_view, "TeamAgents", reader)
        self.reader, self.host = reader, host
        self.statuses: list[AgentStatus] = []
        options.setdefault("restart_seconds", (0.01, 0.05))
        self.view = GatewayTeamView(TEAM, on_change=self.statuses.append, **options)
        self.stop = asyncio.Event()
        self.task: Optional[asyncio.Task] = None

    async def __aenter__(self) -> "Running":
        self.task = asyncio.create_task(self.view.run(self.host, self.stop))
        return self

    async def __aexit__(self, *_: Any) -> None:
        self.stop.set()
        assert self.task is not None
        await asyncio.wait_for(self.task, timeout=2)


@pytest.mark.asyncio
async def test_the_view_stops_when_the_gateway_stops_even_before_the_records_were_read(monkeypatch) -> None:
    """Review F2: a reader that never catches up (a watch that keeps failing) must not hold the gateway's close."""

    reader = Reader()
    reader.catches_up = False
    async with Running(monkeypatch, reader, Host()) as running:
        await asyncio.sleep(0.05)
        assert not running.view.ready.is_set()
    assert running.task is not None and running.task.done()


@pytest.mark.asyncio
async def test_one_agents_failed_answer_is_logged_and_the_others_count(monkeypatch, caplog) -> None:
    """Review F1: a reply that fails verification ends neither the round nor the asking."""

    reader = Reader()
    host = Host({"worker_bad": FrameRefused("not_yet_valid", at="/issued_at"),
                 "worker_quiet": ServiceUnavailable("agent.status", "ctl.agent.worker_quiet", "no_answer_in_time"),
                 "worker_ok": {"outcome": "ok", "skills": ["grill-me"]}})
    with caplog.at_level(logging.INFO, logger="assistant_gateway.team_view"):
        async with Running(monkeypatch, reader, host, details_fresh_seconds=0) as running:
            await until(running.view.ready.is_set)
            reader.publish(member("worker_bad"), member("worker_ok"), member("worker_quiet"))
            await running.view.refresh_details()
            await running.view.refresh_details()  # later asks go on
            assert host.asked.count("worker_bad") == 2 and host.asked.count("worker_ok") == 2
            shown = {status.self_id: status for status in running.view.statuses()}
            assert shown["worker_ok"].available_skills == ["grill-me"] and shown["worker_bad"].available_skills == []
    assert "event=gateway_agent_status_failed agent=worker_bad error_type=FrameRefused" in caplog.text
    assert "event=gateway_agent_status_unanswered agent=worker_quiet" in caplog.text


@pytest.mark.asyncio
async def test_a_part_of_the_view_that_fails_is_logged_and_started_again(monkeypatch, caplog) -> None:
    reader = Reader()
    reader.fail_runs = 1
    with caplog.at_level(logging.INFO, logger="assistant_gateway.team_view"):
        async with Running(monkeypatch, reader, Host()) as running:
            await until(lambda: running.view.ready.is_set())
    assert reader.runs == 2
    assert "event=gateway_team_view_task_failed task=gateway_team_agents error_type=RuntimeError" in caplog.text


@pytest.mark.asyncio
async def test_a_part_of_the_view_that_ends_early_is_logged_and_started_again(monkeypatch, caplog) -> None:
    reader = Reader()
    calls: list[str] = []

    async def ends_at_once(stop: asyncio.Event) -> None:
        calls.append("details")

    async with Running(monkeypatch, reader, Host()) as running:
        running.view._answer_details_wanted = ends_at_once
        await until(lambda: len(calls) >= 2)
    assert "event=gateway_team_view_task_ended task=gateway_team_details" in caplog.text


@pytest.mark.asyncio
async def test_a_departure_is_logged_with_its_reason(monkeypatch, caplog) -> None:
    """Review F15: the gateway says why a member left."""

    reader = Reader()
    with caplog.at_level(logging.INFO, logger="assistant_gateway.team_view"):
        async with Running(monkeypatch, reader, Host()) as running:
            await until(lambda: running.view.ready.is_set())
            reader.publish(member("lead_1", lead=True), member("worker_1"))
            reader.publish(member("lead_1", lead=True), reasons={"worker_1": "host_unavailable"})
            await until(lambda: any(status.self_id == "worker_1" and status.is_exiting for status in running.statuses))
    assert "event=gateway_team_member_left agent=worker_1 lead=False reason=host_unavailable" in caplog.text


@pytest.mark.asyncio
async def test_a_reader_that_stops_and_starts_again_is_no_departure(monkeypatch) -> None:
    """Nobody left when only the reader stopped: no member is shown leaving (the lead's route: the follower tests)."""

    reader = Reader()
    async with Running(monkeypatch, reader, Host()) as running:
        await until(lambda: running.view.ready.is_set())
        reader.publish(member("lead_1", lead=True), member("worker_1"))
        reader.found = (member("lead_1", lead=True), member("worker_1"))
        reader.crash.set()
        await until(lambda: reader.runs == 2 and running.view.ready.is_set())
        assert [status.self_id for status in running.statuses] == ["lead_1", "worker_1"] * 2
        assert not any(status.is_exiting for status in running.statuses)


# -- the Team page and details on demand -----------------------------------------------------------------


def _presence(view: GatewayTeamView):
    from assistant_gateway.team_presence import GatewayTeamPresence

    return GatewayTeamPresence(members=view.statuses, want_details=view.want_details, list_agent_classes=list)


def _shown(view: GatewayTeamView) -> dict[str, AgentStatus]:
    return {status.self_id: status for status in view.statuses()}


@pytest.mark.asyncio
async def test_nothing_asks_the_agents_until_a_page_needs_their_details(monkeypatch) -> None:
    """Decision 69 (review F6): agent.status is asked when the Team tab is opened or refreshed, once in the fresh
    window, and never by the two-second live update, the activity mesh or Tasks."""

    reader = Reader()
    host = Host({"worker_1": {"outcome": "ok", "skills": ["grill-me"]}})
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("lead_1", lead=True), member("worker_1"))
        presence = _presence(running.view)
        await asyncio.sleep(0.2)
        for _ in range(5):
            presence.list_web_chat_team_members(presence_only=True)
        await asyncio.sleep(0.1)
        assert host.asked == []

        presence.list_web_chat_team_members()  # the Team tab opens
        await until(lambda: sorted(host.asked) == ["lead_1", "worker_1"])
        await until(lambda: _shown(running.view)["worker_1"].available_skills == ["grill-me"])
        presence.list_web_chat_team_members()  # Refresh, within the fresh window
        await asyncio.sleep(0.1)
        assert sorted(host.asked) == ["lead_1", "worker_1"]


@pytest.mark.asyncio
async def test_a_page_handlers_thread_can_ask_for_details(monkeypatch) -> None:
    reader = Reader()
    host = Host()
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1"))
        await asyncio.to_thread(running.view.want_details)
        await until(lambda: host.asked == ["worker_1"])


@pytest.mark.asyncio
async def test_a_record_change_shows_at_once_and_keeps_the_answered_skills_and_findings(monkeypatch) -> None:
    """Review F21 (mutations M26, M15, M7): a busy record shows without any ask, and what the last answer said
    (skills, the agent's own findings) stays with the member across record changes."""

    finding = {"finding_id": "mcp_unreachable:docs", "severity": "problem", "title": "An MCP server does not answer"}
    reader = Reader()
    host = Host({"worker_1": {"outcome": "ok", "skills": ["grill-me"], "findings": [finding]}})
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1"))
        await running.view.refresh_details()
        reader.publish(member("worker_1", state="busy"))
        shown = _shown(running.view)["worker_1"]
        assert shown.is_executing and host.asked == ["worker_1"]
        assert shown.available_skills == ["grill-me"]
        assert [item.finding_id for item in shown.status_findings] == ["mcp_unreachable:docs"]


@pytest.mark.asyncio
async def test_an_answered_capacity_counts_only_while_the_record_is_unchanged(monkeypatch) -> None:
    """Review F8 (and M8): asked while busy, the agent said it could start nothing more; once its record says idle
    it is Available at once. While the record is the one it was asked under, the answer counts."""

    from assistant_gateway.team_presence import _status_label

    reader = Reader()
    host = Host({"worker_1": {"outcome": "ok", "has_capacity": False}})
    async with Running(monkeypatch, reader, host, details_fresh_seconds=0) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1", state="busy"))
        await running.view.refresh_details()
        reader.publish(member("worker_1"))
        assert _status_label(_shown(running.view)["worker_1"])["key"] == "available"

        await running.view.refresh_details()  # asked while idle, it says it has no room (its lane is held)
        assert _status_label(_shown(running.view)["worker_1"])["key"] == "busy"


@pytest.mark.asyncio
async def test_a_member_that_left_is_shown_exiting_for_a_minute_then_forgotten(monkeypatch) -> None:
    """Review F21 (M22) and critique C04: a leaving member is shown, then dropped with its details."""

    now = [datetime(2026, 11, 11, 9, 0, tzinfo=timezone.utc)]
    reader = Reader()
    host = Host({"worker_1": {"outcome": "ok", "skills": ["grill-me"]}})
    async with Running(monkeypatch, reader, host, clock=lambda: now[0]) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("lead_1", lead=True), member("worker_1"))
        await running.view.refresh_details()
        reader.publish(member("lead_1", lead=True), reasons={"worker_1": "exiting"})
        assert _shown(running.view)["worker_1"].is_exiting
        now[0] += timedelta(seconds=61)
        assert "worker_1" not in _shown(running.view)
        reader.publish(member("lead_1", lead=True, state="busy"))
        assert "worker_1" not in running.view._details and "worker_1" not in running.view._departed


@pytest.mark.asyncio
async def test_a_member_that_does_not_answer_stays_listed(monkeypatch) -> None:
    """Review F7: the records count the lead live, so it is listed whether or not it answers agent.status."""

    from assistant_gateway.team_presence import _status_label

    now = [datetime(2026, 11, 11, 9, 0, tzinfo=timezone.utc)]
    reader = Reader()
    host = Host({"lead_1": ServiceUnavailable("agent.status", "ctl.agent.lead_1", "no_answer_in_time")})
    async with Running(monkeypatch, reader, host, clock=lambda: now[0], details_fresh_seconds=0) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("lead_1", lead=True))
        for _ in range(3):
            await running.view.refresh_details()
            now[0] += timedelta(minutes=1)
        shown = _shown(running.view)["lead_1"]
        assert _status_label(shown)["key"] == "available" and shown.is_team_lead
        assert shown.last_seen_at == now[0].isoformat()


@pytest.mark.asyncio
async def test_agents_on_another_contract_are_not_asked_and_take_no_new_work(monkeypatch) -> None:
    """Review F22: they cannot answer in this contract, and the Team page says they are not accepting work."""

    reader = Reader()
    host = Host()
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1", other_contract="2" * 64), member("worker_2"))
        await running.view.refresh_details()
        assert host.asked == ["worker_2"]
        members = {item.agent_id: item for item in _presence(running.view).list_web_chat_team_members(
            presence_only=True).members}
        assert (members["worker_1"].status.key, members["worker_1"].status.label) == ("not_accepting",
                                                                                       "Not accepting work")
        assert members["worker_2"].status.key == "available"


@pytest.mark.asyncio
async def test_a_blank_display_name_shows_as_the_agents_id(monkeypatch) -> None:
    """Review F18: a name of spaces no longer makes the whole team list invalid."""

    reader = Reader()
    async with Running(monkeypatch, reader, Host()) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1", name="   "), member("worker_2"))
        members = _presence(running.view).list_web_chat_team_members(presence_only=True).members
        assert sorted(item.name for item in members) == ["Agent_worker_1", "worker_2"]


@pytest.mark.asyncio
async def test_a_reader_that_starts_again_shows_nobody_leaving(monkeypatch) -> None:
    """Critique C05(b): the reader's own stop is no departure, so nobody is shown as exiting."""

    reader = Reader()
    async with Running(monkeypatch, reader, Host()) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("lead_1", lead=True), member("worker_1"))
        reader.crash.set()
        await until(lambda: reader.runs == 2 and running.view.ready.is_set())
        assert not any(status.is_exiting for status in running.view.statuses())
        reader.found = (member("lead_1", lead=True), member("worker_1"))
        reader.crash.set()
        await until(lambda: reader.runs == 3 and running.view.ready.is_set())
        assert sorted(_shown(running.view)) == ["lead_1", "worker_1"]
        assert not any(status.is_exiting for status in running.view.statuses())


@pytest.mark.asyncio
async def test_an_unreadable_finding_in_an_answer_is_logged_and_left_out(monkeypatch, caplog) -> None:
    reader = Reader()
    host = Host({"worker_1": {"outcome": "ok", "findings": [{"finding_id": "x"}]}})
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1"))
        await running.view.refresh_details()
        assert _shown(running.view)["worker_1"].status_findings == []
    assert "event=gateway_agent_finding_invalid agent=worker_1" in caplog.text


# -- the Status page's sources ---------------------------------------------------------------------------


def _finding_ids(findings) -> list[str]:
    return [finding.finding_id for finding in findings]


@pytest.mark.asyncio
async def test_whether_the_lead_runs_comes_from_the_records(monkeypatch) -> None:
    """Review F7 and critique C05(a): any live lead record counts, also two of them; answers play no part."""

    reader = Reader()
    host = Host({"lead_1": ServiceUnavailable("agent.status", "ctl.agent.lead_1", "no_answer_in_time")})
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        assert _finding_ids(running.view.team_findings()) == ["team_lead_not_reporting"]
        reader.publish(member("lead_1", lead=True))
        await running.view.agent_findings()  # it does not answer
        assert running.view.team_findings() == []
        reader.publish(member("lead_1", lead=True), member("lead_2", lead=True, minute=5))
        assert running.view.team_findings() == []
        reader.publish(member("lead_1", lead=True, other_contract="2" * 64))
        assert running.view.team_findings() == []  # its host's own finding says what to do


@pytest.mark.asyncio
async def test_the_status_page_says_when_the_gateway_cannot_see_the_team(monkeypatch) -> None:
    """Review F4: a refused join is a problem saying why and what to do; records not read for longer than the start
    limit are one too, so silence never looks like health. Before the limit, nothing is said yet."""

    now = [datetime(2026, 11, 11, 9, 0, tzinfo=timezone.utc)]
    reader = Reader()
    reader.catches_up = False
    async with Running(monkeypatch, reader, Host(), clock=lambda: now[0]) as running:
        assert running.view.team_findings() == []
        now[0] += timedelta(seconds=16)
        [unread] = running.view.team_findings()
        assert unread.finding_id == "team_view_not_read" and "event=gateway_host_join_failed" in unread.action

        running.view.refuse("protocol_mismatch", "Install the installation's release here and start it again.")
        [refused] = running.view.team_findings()
        assert (refused.finding_id, refused.title) == ("team_view_refused", "The gateway cannot see the team")
        assert "chats are answered as unavailable" in refused.summary
        assert refused.action == "Install the installation's release here and start it again."
        assert "protocol_mismatch" in refused.details


@pytest.mark.asyncio
async def test_an_agents_findings_name_the_agent_its_record_names(monkeypatch) -> None:
    """Review F17: the source of an agent's finding comes from its record, never from its answer."""

    finding = {"finding_id": "mcp_unreachable:docs", "severity": "problem", "title": "An MCP server does not answer",
               "source": "Gateway"}
    reader = Reader()
    host = Host({"worker_1": {"outcome": "ok", "findings": [finding]}})
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_1", name="Researcher-1"))
        [shown] = await running.view.agent_findings()
        assert (shown.finding_id, shown.source) == ("mcp_unreachable:docs", "Researcher-1")


@pytest.mark.asyncio
async def test_an_agent_that_does_not_answer_does_not_hold_the_status_page(monkeypatch) -> None:
    """Critique C04: the page waits at most about one ask, with the answers that came; the round goes on."""

    monkeypatch.setattr(team_view, "FINDINGS_WAIT_SECONDS", 0.2)
    finding = {"finding_id": "memory_search_degraded", "severity": "warning", "title": "Memory search is slow"}
    reader = Reader()
    host = Host({"worker_hang": "hang", "worker_ok": {"outcome": "ok", "findings": [finding]}})
    async with Running(monkeypatch, reader, host) as running:
        await until(running.view.ready.is_set)
        reader.publish(member("worker_hang"), member("worker_ok"))
        started = asyncio.get_running_loop().time()
        found = await asyncio.wait_for(running.view.agent_findings(), timeout=2)  # fails, not hangs, if it waits on
        assert asyncio.get_running_loop().time() - started < 1.0
        assert _finding_ids(found) == ["memory_search_degraded"]


@pytest.mark.asyncio
async def test_a_page_that_wants_details_before_the_records_are_read_gets_them(monkeypatch) -> None:
    """Critique C09: a want that comes while the gateway is still starting waits for the records."""

    reader = Reader()
    reader.catches_up = False
    host = Host()
    running = Running(monkeypatch, reader, host)
    running.view.want_details()  # before the view even runs
    async with running:
        running.view.want_details()
        await asyncio.sleep(0.05)
        reader.publish(member("worker_1"))
        reader.ready.set()
        await until(lambda: host.asked == ["worker_1"])


# -- the lead follower (TeamLeadFollower) ---------------------------------------------------------------


class Waiting:
    """Stands in for the transitions' fail_waiting: the replies it was asked to fail."""

    def __init__(self) -> None:
        self.failed: list[list[str]] = []

    async def fail_waiting(self, correlation_ids) -> None:
        self.failed.append(list(correlation_ids))


class Following:
    """A running view, the real manager client holding the route, and the follower between them."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, reader: Reader, *, saved: Optional[str] = None) -> None:
        self.running = Running(monkeypatch, reader, Host())
        self.reader, self.view = reader, self.running.view
        self.writes: list[Optional[str]] = []
        self.available: list = []
        self.unavailable: list = []
        # Confirmations of the routed lead (GatewayManagerClient.confirm_lead), which are not transitions.
        self.confirmed: list = []
        self.client = GatewayManagerClient(
            settings=GatewayManagerClientSettings(instance_name="test", user_display_name="Test", team_id=TEAM,
                                                  manager_named_agent_type="TeamArchitect",
                                                  response_route="test_gateway_response", initial_manager_id=saved),
            id_generator=SimpleNamespace(),
            logger=logging.getLogger("test.gateway.lead_follower"), write_manager_route=self.writes.append,
            on_manager_available=self.available.append, on_manager_unavailable=self.unavailable.append,
            on_lead_confirmed=self.confirmed.append)
        self.waiting = Waiting()
        self.follower = TeamLeadFollower(self.view, self.client, self.waiting, check_seconds=0.02)
        self.stop = asyncio.Event()
        self.task: Optional[asyncio.Task] = None

    async def __aenter__(self) -> "Following":
        await self.running.__aenter__()
        return self

    def follow(self) -> None:
        """After ``start``: the gateway's background check (UserGateway.connect)."""

        self.task = asyncio.create_task(self.follower.run(self.stop))

    async def __aexit__(self, *_: Any) -> None:
        self.stop.set()
        if self.task is not None:
            await asyncio.wait_for(self.task, timeout=2)
        await self.running.__aexit__()

    def use_transition_service(self) -> list[str]:
        """Hand the client's unavailable transitions, and the follower's own failures of kept replies, to a real
        transition service, as the gateway does (``UserGateway``); returns the replies it fails, in order."""

        service, failed = transition_service(self.client)

        async def unavailable(transition) -> None:
            self.unavailable.append(transition)
            await service.handle_unavailable(transition)

        self.client.bind_inbound_handlers(on_unsolicited=AsyncMock(), on_manager_available=self.available.append,
                                          on_manager_unavailable=unavailable, on_lead_confirmed=self.confirmed.append,
                                          on_leftover_lost=AsyncMock())
        self.follower = TeamLeadFollower(self.view, self.client, service, check_seconds=0.02)
        return failed

    def transitions(self) -> list[tuple[str, str, Any]]:
        """Unavailable transitions with the replies they keep, then available ones with ``became_available``."""

        return ([("unavailable", item.manager_id, tuple(sorted(item.kept_replies))) for item in self.unavailable]
                + [("available", item.manager_id, item.became_available) for item in self.available])


@pytest.mark.asyncio
async def test_a_lead_that_writes_its_record_during_the_start_wait_is_followed_quietly(monkeypatch) -> None:
    """Review F5: at a normal team start the gateway reads the records before the lead has written its own. The start
    waits for the lead instead of marking the saved route unavailable and the lead available again."""

    reader = Reader()
    async with Following(monkeypatch, reader, saved="lead_from_last_run") as following:
        starting = asyncio.create_task(following.follower.start(limit=5))
        await until(lambda: following.view.ready.is_set())
        await asyncio.sleep(0.05)
        assert not starting.done()
        reader.publish(member("lead_1", lead=True))
        await asyncio.wait_for(starting, timeout=1)
        assert following.client.manager_id == "lead_1" and following.writes == ["lead_1"]
        assert following.unavailable == [] and [item.became_available for item in following.available] == [False]


@pytest.mark.asyncio
async def test_records_without_a_lead_at_the_start_limit_clear_the_saved_route_once(monkeypatch) -> None:
    reader = Reader()
    async with Following(monkeypatch, reader, saved="lead_from_last_run") as following:
        await following.follower.start(limit=0.1)
        assert following.writes == [None] and following.transitions() == [("unavailable", "lead_from_last_run", ())]
        following.follow()
        reader.publish(member("lead_1", lead=True))
        await until(lambda: following.client.manager_id == "lead_1")
        assert following.transitions()[-1] == ("available", "lead_1", True)  # it was missing: the recovery notice


@pytest.mark.asyncio
@pytest.mark.parametrize("lead", [None, "lead_new"])
async def test_records_read_after_the_start_limit_still_correct_a_dead_route(monkeypatch, caplog, lead) -> None:
    """Review F3: the records are read only after the start's wait; the saved route of the previous run is dead."""

    reader = Reader()
    reader.catches_up = False
    async with Following(monkeypatch, reader, saved="lead_from_last_run") as following:
        await following.follower.start(limit=0.05)
        assert following.writes == [] and "event=gateway_team_view_not_ready" in caplog.text
        assert "follows them" not in caplog.text
        following.follow()
        if lead is not None:
            reader.publish(member(lead, lead=True))
        reader.ready.set()  # the reader catches up late
        expected = [("unavailable", "lead_from_last_run", ())] + ([("available", lead, True)] if lead else [])
        await until(lambda: following.transitions() == expected)
        await asyncio.sleep(0.1)
        assert following.transitions() == expected and following.client.manager_id == lead


@pytest.mark.asyncio
async def test_a_lead_whose_record_is_older_than_the_unavailable_mark_is_still_followed(monkeypatch) -> None:
    """Review F12: after the wall clock stepped back, a lead's arrival carried an older time than the unavailable
    mark and was dropped as stale. The lead path compares no times now (the manager client keeps no clock); a
    record dated an hour before the mark is followed."""

    reader = Reader()
    async with Following(monkeypatch, reader, saved="lead_from_last_run") as following:
        await following.follower.start(limit=0.05)
        following.follow()
        assert following.client.manager_id is None
        older = member("lead_1", lead=True)
        reader.publish(TeamAgent(**{**older.__dict__, "since": older.since - timedelta(hours=1)}))
        await until(lambda: following.client.manager_id == "lead_1")


@pytest.mark.asyncio
async def test_two_leads_at_the_first_reading_never_leave_the_route_cleared(monkeypatch, caplog) -> None:
    """Review F13: a crashed run's lead record beside the new one. The new one (its record changed last) is followed."""

    reader = Reader()
    reader.publish(member("lead_old_run", lead=True, minute=1), member("lead_new", lead=True, minute=7))
    async with Following(monkeypatch, reader, saved="lead_from_last_run") as following:
        await following.follower.start(limit=1)
        assert following.writes == ["lead_new"] and following.unavailable == []
    assert caplog.text.count("event=gateway_multiple_leads leads=lead_new,lead_old_run kept=lead_new") == 1


@pytest.mark.asyncio
async def test_a_second_lead_never_takes_the_chats_over(monkeypatch, caplog) -> None:
    """Review F14: a second lead-role session; the route stays on the current lead while it is live."""

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    async with Following(monkeypatch, reader) as following:
        await following.follower.start(limit=1)
        following.follow()
        for minute, state in enumerate(("idle", "busy", "idle", "busy"), start=10):
            reader.publish(member("lead_1", lead=True, state=state),
                           member("lead_2", lead=True, state=state, minute=minute))
            await asyncio.sleep(0.05)
        assert following.client.manager_id == "lead_1" and following.writes == ["lead_1"]
    assert caplog.text.count("event=gateway_multiple_leads leads=lead_1,lead_2 kept=lead_1") == 1


@pytest.mark.asyncio
async def test_a_lead_on_another_contract_keeps_the_waiting_replies_until_it_leaves(monkeypatch) -> None:
    """Review F16 and critique C01: no new chats, but people's waiting replies stay while it finishes its tasks; a
    reply that arrives is delivered, and those still waiting when it leaves are failed then."""

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    async with Following(monkeypatch, reader) as following:
        await following.follower.start(limit=1)
        following.follow()
        answered = following.client.register_response_channel("corr_answered")
        following.client.register_response_channel("corr_waiting")

        reader.publish(member("lead_1", lead=True, other_contract="2" * 64))
        await until(lambda: following.unavailable != [])
        assert following.transitions() == [("unavailable", "lead_1", ("corr_answered", "corr_waiting")),
                                           ("available", "lead_1", True)]
        assert following.client.manager_id is None
        await asyncio.sleep(0.1)
        assert following.waiting.failed == []

        reply = SimpleNamespace(msg_content=None)
        assert await following.client.queue_response("corr_answered", reply, route=ArrivalRoute.RESPONSE)
        # The person got the lead's answer: read, then the wait closes, as a real waiter does (a message still
        # queued when a wait closes is passed on, reply_leftovers).
        assert answered.get_nowait() is reply
        following.client.unregister_response_channel("corr_answered")

        reader.publish(reasons={"lead_1": "exiting"})
        await until(lambda: following.waiting.failed != [])
        assert following.waiting.failed == [["corr_waiting"]]
        assert len(following.unavailable) == 1  # no second notice


@pytest.mark.asyncio
async def test_each_draining_lead_keeps_only_its_own_waiting_replies(monkeypatch):
    reader = Reader()
    first = member("lead_1", lead=True)
    second = member("lead_2", lead=True)
    reader.publish(first)
    async with Following(monkeypatch, reader) as following:
        await following.follower.start(limit=1)
        following.follow()
        following.client.register_response_channel("reply_first")
        draining_first = member("lead_1", lead=True, other_contract="2" * 64)
        reader.publish(draining_first, second)
        await until(lambda: following.client.manager_id == "lead_2")
        following.client.register_response_channel("reply_second")
        draining_second = member("lead_2", lead=True, other_contract="2" * 64)
        reader.publish(draining_first, draining_second)
        await until(lambda: following.client.manager_id is None)
        reader.publish(draining_second, reasons={"lead_1": "exiting"})
        await until(lambda: following.waiting.failed != [])
        assert following.waiting.failed == [["reply_first"]]
        reader.publish(reasons={"lead_2": "exiting"})
        await until(lambda: len(following.waiting.failed) == 2)
        assert following.waiting.failed == [["reply_first"], ["reply_second"]]


@pytest.mark.asyncio
async def test_a_lead_that_leaves_normally_fails_only_its_own_replies_while_another_still_drains(monkeypatch):
    """Review R1 and critique C03, through the real transition service: lead_1 drains on another contract and keeps
    reply_first; the routed lead_2 gets reply_second and leaves the records. reply_second is failed then, and
    reply_first only when lead_1 leaves, each once."""

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    async with Following(monkeypatch, reader) as following:
        failed = following.use_transition_service()
        await following.follower.start(limit=1)
        following.follow()
        following.client.register_response_channel("reply_first")
        draining_first = member("lead_1", lead=True, other_contract="2" * 64)
        reader.publish(draining_first, member("lead_2", lead=True))
        await until(lambda: following.client.manager_id == "lead_2")
        following.client.register_response_channel("reply_second")
        assert failed == []

        reader.publish(draining_first, reasons={"lead_2": "exiting"})
        await until(lambda: failed != [])
        await asyncio.sleep(0.1)
        assert failed == ["reply_second"] and following.client.manager_id is None

        reader.publish(reasons={"lead_1": "exiting"})
        await until(lambda: len(failed) == 2)
        await asyncio.sleep(0.1)
        assert failed == ["reply_second", "reply_first"]
        assert [item.manager_id for item in following.unavailable] == ["lead_1", "lead_2"]


@pytest.mark.asyncio
async def test_a_refused_join_clears_the_route_whenever_it_comes_until_the_host_joins_again(monkeypatch) -> None:
    """Review F4 and critique C02: a final refusal after the start limit still stops chats to a lead nobody sees."""

    reader = Reader()
    reader.catches_up = False
    async with Following(monkeypatch, reader, saved="lead_from_last_run") as following:
        await following.follower.start(limit=0.05)
        following.follow()
        assert following.client.manager_id == "lead_from_last_run"
        following.view.refuse("protocol_mismatch", "This gateway runs another message contract than the installation.")
        await until(lambda: following.client.manager_id is None)
        assert following.transitions() == [("unavailable", "lead_from_last_run", ())]

        following.view.joining()
        reader.publish(member("lead_1", lead=True))
        reader.ready.set()
        await until(lambda: following.client.manager_id == "lead_1")
        assert following.view.refusal is None


@pytest.mark.asyncio
async def test_read_records_confirm_the_routed_lead_once_per_stretch_and_never_at_start(monkeypatch) -> None:
    """Lead ruling on C02, amended after critique C05: records that name the lead chats already go to confirm it
    (``confirm_lead``, no transition) so kept setup results are sent; once per stretch of read records, never for
    the start decision (the gateway starts its transitions after it), and not after a set_lead, whose own available
    transition sends them."""

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    async with Following(monkeypatch, reader, saved="lead_1") as following:
        await following.follower.start(limit=1)
        assert following.confirmed == [] and following.transitions() == []
        # Review finding F1: the start decision from read records notes that they name the lead, without a send.
        assert following.client.lead_from_records
        following.follow()
        await until(lambda: following.confirmed != [])
        await asyncio.sleep(0.1)  # Several more checks, every 0.02 seconds.
        assert [(item.manager_id, item.became_available) for item in following.confirmed] == [("lead_1", False)]
        assert following.transitions() == []

        # A refused join clears the route; joining again sets it, and that transition sends the kept results.
        following.view.refuse("protocol_mismatch", "This gateway runs another message contract than the installation.")
        await until(lambda: following.client.manager_id is None)
        assert not following.client.lead_from_records
        following.view.joining()
        await until(lambda: following.client.manager_id == "lead_1")
        await asyncio.sleep(0.1)
        assert following.client.lead_from_records
        assert len(following.confirmed) == 1
        assert following.transitions() == [("unavailable", "lead_1", ()), ("available", "lead_1", True)]

        # Records that stop being read and come back naming the same lead confirm it again.
        reader.found = (member("lead_1", lead=True),)
        reader.crash.set()
        await until(lambda: reader.runs == 2 and following.view.ready.is_set())
        await until(lambda: len(following.confirmed) == 2)
        assert following.client.manager_id == "lead_1" and len(following.transitions()) == 2


@pytest.mark.asyncio
async def test_a_saved_route_counts_as_named_by_the_records_only_once_they_are_read(monkeypatch) -> None:
    """Review finding F1: records not read at start keep the saved route (chats may still reach it) but do not name
    its lead, so kept setup results wait; records read later that name it confirm it."""

    reader = Reader()
    reader.catches_up = False
    async with Following(monkeypatch, reader, saved="lead_1") as following:
        await following.follower.start(limit=0.05)
        following.follow()
        await asyncio.sleep(0.1)
        assert following.client.manager_id == "lead_1" and not following.client.lead_from_records
        assert following.confirmed == []

        reader.publish(member("lead_1", lead=True))
        reader.ready.set()
        await until(lambda: following.confirmed != [])
        assert following.client.lead_from_records and following.transitions() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("lead_stays", [False, True])
async def test_a_lead_that_leaves_while_the_reader_starts_again_is_seen_gone(monkeypatch, lead_stays) -> None:
    """Critique C07: the restarted reader's view no longer has the lead and nothing names its departure; the check
    against the records still marks it unavailable, once. A restart that finds the lead again changes nothing."""

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    async with Following(monkeypatch, reader) as following:
        await following.follower.start(limit=1)
        following.follow()
        reader.found = (member("lead_1", lead=True),) if lead_stays else ()
        reader.crash.set()
        await until(lambda: reader.runs == 2 and following.view.ready.is_set())
        await asyncio.sleep(0.1)
        expected = [("available", "lead_1", True)] + ([] if lead_stays else [("unavailable", "lead_1", ())])
        assert sorted(following.transitions()) == sorted(expected)



# -- the gateway's own start-up and wiring (UserGateway) ------------------------------------------------


class GatewayHost:
    """Stands in for GatewayMessageHost: once 'joined' it runs the gateway's team view on a stand-in host, or it
    reports a refused join to the view as the real one does."""

    def __init__(self, refusal: Optional[tuple[str, str]] = None) -> None:
        self.team_view: Optional[GatewayTeamView] = None
        self.refusal = refusal
        self.stop = asyncio.Event()
        self.task: Optional[asyncio.Task] = None

    def observe_team(self, view: GatewayTeamView) -> None:
        self.team_view = view

    def start(self) -> None:
        assert self.team_view is not None
        self.team_view.joining()
        if self.refusal is not None:
            self.team_view.refuse(*self.refusal)
            return
        self.stop = asyncio.Event()
        self.task = asyncio.create_task(self.team_view.run(Host(), self.stop))

    async def close(self) -> None:
        self.stop.set()
        if self.task is not None:
            await asyncio.wait_for(self.task, timeout=2)


def _bound_handlers(gateway) -> SimpleNamespace:
    """The manager client's handlers as UserGateway bound them, for recorders that wrap them."""

    client = gateway._manager_client
    return SimpleNamespace(on_unsolicited=client._on_unsolicited, on_manager_available=client._on_manager_available,
                           on_manager_unavailable=client._on_manager_unavailable,
                           on_lead_confirmed=client._on_lead_confirmed, on_leftover_lost=client._on_leftover_lost)


def _gateway(tmp_path, monkeypatch, reader: Reader, *, saved: Optional[str] = "manager_1234",
             refusal: Optional[tuple[str, str]] = None, start_limit: float = 5.0):
    """A UserGateway whose runtime has a message host, as the gateway service's has
    (``NatsGatewayManagerRuntime.for_gateway_service``); its transitions are recorded as the manager client
    hands them on."""

    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_phase1 import _build_test_config, _FakeGatewayManagerRuntime

    class HostedRuntime(_FakeGatewayManagerRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.connected = False
            self.message_host = GatewayHost(refusal)

        async def connect(self, **_kwargs: Any) -> None:
            self.connected = True
            self.message_host.start()

        async def close(self) -> None:
            await self.message_host.close()
            self.connected = False

    monkeypatch.setattr(team_view, "TeamAgents", reader)
    monkeypatch.setattr(team_view, "LEAD_START_SECONDS", start_limit)
    config = _build_test_config(tmp_path)
    config.manager.manager_agent_id = saved
    delivered: list = []
    gateway = UserGateway(config, output_sink=None, event_sink=delivered.append,
                          state_store=GatewayStateStore(str(tmp_path / "state.db")), manager_runtime=HostedRuntime())
    from tests.protocol1_work_support import attach_gateway_protocol1_work

    attach_gateway_protocol1_work(gateway)
    seen: list[tuple] = []
    hooks: list[str] = []
    confirmed: list[str] = []
    # The recorders call the handlers the gateway itself bound (_bind_manager_client), so a wrong binding fails
    # these tests (review finding F2).
    bound = _bound_handlers(gateway)

    async def available(transition) -> None:
        seen.append(("available", transition.manager_id, transition.became_available))
        await bound.on_manager_available(transition)

    async def unavailable(transition) -> None:
        seen.append(("unavailable", transition.manager_id))
        await bound.on_manager_unavailable(transition)

    async def lead_confirmed(transition) -> None:
        confirmed.append(transition.manager_id)  # Not a transition: kept apart from ``seen``.
        await bound.on_lead_confirmed(transition)

    gateway._manager_client.bind_inbound_handlers(
        on_unsolicited=bound.on_unsolicited, on_manager_available=available, on_manager_unavailable=unavailable,
        on_lead_confirmed=lead_confirmed, on_leftover_lost=bound.on_leftover_lost)
    gateway.manager_transitions.set_hooks(on_manager_unavailable=lambda: hooks.append("pause"),
                                          on_manager_available=lambda: hooks.append("resume"))
    gateway._maintenance_schedules.ensure_all = AsyncMock()
    return gateway, SimpleNamespace(seen=seen, hooks=hooks, delivered=delivered, confirmed=confirmed)


async def _publish_when_read(reader: Reader, *members: TeamAgent) -> None:
    """The lead writes its record a moment after the gateway has read the team's records (a normal start)."""

    await until(reader.ready.is_set)
    await asyncio.sleep(0.05)
    reader.publish(*members)


def test_the_gateway_binds_each_manager_client_handler_to_its_owner(tmp_path, monkeypatch) -> None:
    """Review finding F2: the recorders in these tests wrap the handlers the gateway bound; this pins what they are,
    so a handler bound to the wrong owner (a confirmation running a whole available transition, for example)
    fails here."""

    gateway, _ = _gateway(tmp_path, monkeypatch, Reader())
    client = gateway._manager_client
    # _gateway put recorders in place; bind again as UserGateway does to read its own choice.
    from assistant_gateway import gateway as gateway_module

    gateway_module._bind_manager_client(gateway, gateway._team_view)
    assert client._on_unsolicited == gateway.inbound_messages.handle
    assert client._on_manager_available == gateway.manager_transitions.handle_available
    assert client._on_manager_unavailable == gateway.manager_transitions.handle_unavailable
    assert client._on_lead_confirmed == gateway.manager_transitions.handle_lead_confirmed
    assert client._on_leftover_lost == gateway._response_coordinator.fail_lost_credential_request


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", ["lead_from_last_run", None])
async def test_a_normal_team_start_routes_to_the_lead_with_no_unavailable_notice_or_pause(tmp_path, monkeypatch,
                                                                                          saved) -> None:
    """Review F5 through the gateway's own start: the hooks and notices are already set, and still nothing fires
    (the follower decides before the transitions start); the route is the lead's when connect returns, which is
    what assistant_cli reads to decide whether to pause Telegram polling."""

    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved=saved)
    gateway.manager_transitions.enable_notices()
    arriving = asyncio.create_task(_publish_when_read(reader, member("lead_1", lead=True)))
    await gateway.connect(start_services=False)
    try:
        await arriving
        assert gateway.config.manager.manager_agent_id == "lead_1"
        assert recorded.seen == [("available", "lead_1", saved is None)]
        assert recorded.hooks == [] and recorded.delivered == []
        assert "gateway_team_lead" in {task.get_name() for task in gateway._background_tasks}
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_a_start_with_no_lead_in_the_records_clears_the_saved_route_once(tmp_path, monkeypatch) -> None:
    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, start_limit=0.1)
    await gateway.connect(start_services=False)
    try:
        assert gateway.config.manager.manager_agent_id is None
        assert recorded.seen == [("unavailable", "manager_1234")]
        reply = await gateway.application.send_user_message("Are you there?")
        assert reply.message_type == "system_status"

        # assistant_cli turns notices on after connect; the lead's later arrival is a real recovery.
        gateway.manager_transitions.enable_notices()
        reader.publish(member("lead_1", lead=True))
        await until(lambda: gateway.config.manager.manager_agent_id == "lead_1")
        assert recorded.seen[-1] == ("available", "lead_1", True) and "resume" in recorded.hooks
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_records_read_after_the_start_limit_correct_the_saved_route(tmp_path, monkeypatch, caplog) -> None:
    """Review F3 through the gateway: the view is ready after the start's wait, with no lead."""

    reader = Reader()
    reader.catches_up = False
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, start_limit=0.1)
    with caplog.at_level(logging.WARNING, logger="assistant_gateway.gateway"):
        await gateway.connect(start_services=False)
    try:
        assert gateway.config.manager.manager_agent_id == "manager_1234" and recorded.seen == []
        assert "event=gateway_team_view_not_ready" in caplog.text
        reader.ready.set()
        await until(lambda: gateway.config.manager.manager_agent_id is None)
        assert recorded.seen == [("unavailable", "manager_1234")]
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_a_refused_join_stops_chats_to_a_lead_nobody_can_see(tmp_path, monkeypatch) -> None:
    """Review F4: the installation refused the gateway's join for good."""

    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader,
                                 refusal=("denied", "The installation does not take this gateway as it runs."))
    await asyncio.wait_for(gateway.connect(start_services=False), timeout=2)
    try:
        assert gateway.config.manager.manager_agent_id is None
        assert recorded.seen == [("unavailable", "manager_1234")]
        reply = await gateway.application.send_user_message("Are you there?")
        assert reply.message_type == "system_status"
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_a_change_to_the_leads_record_wakes_held_guidance(tmp_path, monkeypatch) -> None:
    """Held guidance is sent again when the lead's record changes, as the lead's heartbeat used to wake it."""

    class Wake(asyncio.Event):
        def __init__(self) -> None:
            super().__init__()
            self.times = 0

        def set(self) -> None:
            self.times += 1
            super().set()

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    gateway, _ = _gateway(tmp_path, monkeypatch, reader, saved="lead_1")
    gateway._thread_guidance._wake = wake = Wake()
    await gateway.connect(start_services=False)
    try:
        before = wake.times
        reader.publish(member("lead_1", lead=True, state="busy"))
        reader.publish(member("lead_1", lead=True, state="busy"), member("worker_1"))  # not the lead: no wake
        assert wake.times == before + 1
    finally:
        await gateway.close()


def _report_ids(report) -> list[str]:
    return [finding.finding_id for finding in report.findings]


@pytest.mark.asyncio
async def test_a_gateway_without_a_team_view_does_not_judge_the_team_lead(tmp_path, caplog) -> None:
    """Review F11: a command-line gateway has no message host, so no records; it cannot tell whether the lead runs
    and must not tell administrators it does not."""

    from assistant_gateway.gateway import UserGateway
    from assistant_gateway.store import GatewayStateStore
    from tests.test_gateway_phase1 import _build_test_config, _FakeGatewayManagerRuntime

    gateway = UserGateway(_build_test_config(tmp_path), output_sink=None,
                          state_store=GatewayStateStore(str(tmp_path / "state.db")),
                          manager_runtime=_FakeGatewayManagerRuntime())
    sent: list = []
    gateway.application.status._send_notice_once = lambda notice: sent.append(notice) or True
    with caplog.at_level(logging.WARNING, logger="assistant_gateway.gateway"):
        await gateway.connect(start_services=False)
    try:
        assert "team_lead_not_reporting" not in _report_ids(await gateway.application.status.report())
        await gateway.application.status.notify_new_problems()
        assert not any("TeamLead" in notice.summary for notice in sent)
        assert caplog.text.count("event=gateway_team_view_unavailable") == 1
        assert "does not judge the team" in caplog.text
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_the_gateways_status_page_reads_the_team_from_its_records(tmp_path, monkeypatch) -> None:
    """Review F9 (mutation M10): the gateway's own Status page gets the team view's findings: a running lead is no
    problem (F5), and what the hosts' records list is shown."""

    from custom_transport.protocol1.team_agents import HostComponent

    reader = Reader()
    reader.publish(member("lead_1", lead=True))
    reader.components = [HostComponent("lead", "Researcher-agent_2", "unhealthy", "session_limit_reached")]
    gateway, _ = _gateway(tmp_path, monkeypatch, reader, saved="lead_1")
    await gateway.connect(start_services=False)
    try:
        found = _report_ids(await gateway.application.status.report())
        assert "agent_without_session:lead:session_limit_reached" in found
        assert "team_lead_not_reporting" not in found
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_a_refused_join_is_on_the_gateways_status_page(tmp_path, monkeypatch) -> None:
    """Review F4: the Status page says the gateway cannot see the team, why, and what to do."""

    reader = Reader()
    gateway, _ = _gateway(tmp_path, monkeypatch, reader,
                          refusal=("denied", "The installation does not take this gateway as it runs."))
    await gateway.connect(start_services=False)
    try:
        report = await gateway.application.status.report()
        [refused] = [finding for finding in report.findings if finding.finding_id == "team_view_refused"]
        assert refused.action == "The installation does not take this gateway as it runs."
        assert "team_lead_not_reporting" not in _report_ids(report)
    finally:
        await gateway.close()



# -- setup results kept for the team lead (#163 on release/0.10; lead ruling on C02, critiques C01 and C05) ----

KEPT = "tool_setup_req_kept"


def _keep_setup_results(gateway, *page_ids: str) -> None:
    """Setup pages that ended while no team lead could be reached: their results are kept, unsent (#163)."""

    from tests.test_gateway_account_links import _waiting_task
    from tests.test_gateway_tool_setup import _kept_result_row

    if gateway.state_store.get_session("session_link") is None:
        _waiting_task(gateway, owner=gateway.config.user.canonical_user_id)
    for page_id in page_ids:
        _kept_result_row(gateway, page_id)


def _sent_setup_results(gateway) -> list[tuple[str, str, str]]:
    """Each protocol 1 tool.setup.result published: its page, target lead, and Nats-Msg-Id."""

    from tests.protocol1_work_support import decode_captured_tool_setup_result, gateway_protocol1_harness

    assert gateway._manager_client._runtime.durable == []
    return [
        (
            decode_captured_tool_setup_result(frame).setup_request_id,
            str(frame.frame["audience"]["id"]),
            str(frame.idempotency_key or ""),
        )
        for frame in gateway_protocol1_harness(gateway).js.tool_setup_results()
    ]


def _sent_once_to(lead: str, *page_ids: str) -> list[tuple[str, str, str]]:
    from custom_messages.wire.frame import idempotency_key as wire_idempotency_key

    return [(page_id, lead, wire_idempotency_key("tool.setup.result", page_id, lead)) for page_id in page_ids]


def _quick_checks(gateway) -> None:
    """The follower's regular check and the view's reader restart, shortened from 5 seconds for the test."""

    gateway._team_lead._check_seconds = 0.05
    gateway._team_view._restart_seconds = (0.01, 0.05)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved", "seen"),
    [("lead_from_last_run", [("available", "lead_1", False)]), ("lead_1", [])],
    ids=["full_team_restart", "gateway_restart_lead_alive"],
)
async def test_kept_setup_results_go_once_to_the_lead_the_records_name_after_the_gateway_starts(
    tmp_path, monkeypatch, saved, seen
) -> None:
    """Critiques C01 and C05, lead ruling on C02 (b), through UserGateway.connect with its start services.

    A full team restart: results kept while the team was down, and the lead has a new id; the follower routes to
    it at start, before the transitions run. A gateway restart: the saved lead is still live. Either way the first
    regular check confirms the lead and the kept result goes to it once, under a message id naming it; nothing goes
    to the previous run's id, and there is no start-up send of its own (no team view would need one).
    """

    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved=saved)
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    arriving = asyncio.create_task(_publish_when_read(reader, member("lead_1", lead=True)))
    await gateway.connect(start_services=True)
    try:
        await arriving
        assert gateway.config.manager.manager_agent_id == "lead_1"
        assert "gateway_tool_setup_resend" not in {task.get_name() for task in gateway._background_tasks}
        await until(lambda: _sent_setup_results(gateway) != [])
        await asyncio.sleep(0.3)  # Several more regular checks.
        assert _sent_setup_results(gateway) == _sent_once_to("lead_1", KEPT)
        assert gateway.state_store.tool_setup_repository.get_tool_setup(KEPT).result_state == "sent"
        assert recorded.seen == seen and recorded.confirmed == ["lead_1"]
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_kept_setup_results_wait_for_records_read_after_the_start_wait_then_go_to_the_saved_lead(
    tmp_path, monkeypatch, caplog
) -> None:
    """Lead ruling on C02 (a): the saved lead is still live, but the team's records are read only after the start
    wait. Nothing is sent while the records are unread (logged); once they name the saved lead, the kept result
    goes to it once, with no unavailable or available transition."""

    reader = Reader()
    reader.catches_up = False
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved="lead_1", start_limit=0.1)
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    with caplog.at_level(logging.INFO, logger="assistant_gateway.gateway"):
        await gateway.connect(start_services=False)
    try:
        assert "event=gateway_tool_setup_resend_deferred manager_id=lead_1" in caplog.text
        await asyncio.sleep(0.2)
        assert _sent_setup_results(gateway) == []

        reader.publish(member("lead_1", lead=True))
        reader.ready.set()
        await until(lambda: _sent_setup_results(gateway) != [])
        await asyncio.sleep(0.3)
        assert _sent_setup_results(gateway) == _sent_once_to("lead_1", KEPT)
        assert recorded.seen == [] and recorded.confirmed == ["lead_1"]
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_records_that_come_back_with_the_same_lead_send_only_what_is_still_kept(tmp_path, monkeypatch) -> None:
    """Lead ruling on C02 (c): the records stop being read and come back naming the same lead. The lead is
    confirmed again, and only a result kept meanwhile is sent; the one already sent is not sent again."""

    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved="lead_1")
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    arriving = asyncio.create_task(_publish_when_read(reader, member("lead_1", lead=True)))
    await gateway.connect(start_services=False)
    try:
        await arriving
        await until(lambda: _sent_setup_results(gateway) == _sent_once_to("lead_1", KEPT))

        _keep_setup_results(gateway, "tool_setup_req_kept_later")
        reader.found = (member("lead_1", lead=True),)
        reader.crash.set()
        await until(lambda: len(recorded.confirmed) == 2)
        await asyncio.sleep(0.3)
        assert _sent_setup_results(gateway) == _sent_once_to("lead_1", KEPT, "tool_setup_req_kept_later")
        assert recorded.seen == [] and recorded.confirmed == ["lead_1", "lead_1"]
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_a_lead_change_after_the_start_sends_a_kept_result_once_to_the_new_lead(tmp_path, monkeypatch) -> None:
    """Critique C06, A3: the records replace lead_1 with lead_2 after the start. The real follower marks lead_1
    unavailable and sets lead_2; that available transition sends the kept result once, under a message id naming
    lead_2, and lead_2 is not confirmed on top of it. A third lead sends nothing more."""

    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved="lead_1")
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    arriving = asyncio.create_task(_publish_when_read(reader, member("lead_1", lead=True)))
    await gateway.connect(start_services=False)
    try:
        await arriving
        await until(lambda: _sent_setup_results(gateway) == _sent_once_to("lead_1", KEPT))

        _keep_setup_results(gateway, "tool_setup_req_kept_later")
        reader.publish(member("lead_2", lead=True), reasons={"lead_1": "exiting"})
        await until(lambda: gateway._manager_client.manager_id == "lead_2")
        await asyncio.sleep(0.3)  # Several more regular checks.
        assert _sent_setup_results(gateway) == (
            _sent_once_to("lead_1", KEPT) + _sent_once_to("lead_2", "tool_setup_req_kept_later")
        )
        assert recorded.seen == [("unavailable", "lead_1"), ("available", "lead_2", True)]
        assert recorded.confirmed == ["lead_1"]

        reader.publish(member("lead_3", lead=True), reasons={"lead_2": "exiting"})
        await until(lambda: gateway._manager_client.manager_id == "lead_3")
        await asyncio.sleep(0.3)
        assert len(_sent_setup_results(gateway)) == 2, "each kept result is sent once"
        assert recorded.confirmed == ["lead_1"]
    finally:
        await gateway.close()


OPEN_PAGE = "tool_setup_req_open"


@pytest.mark.asyncio
async def test_a_page_ended_before_the_records_are_read_keeps_its_result_for_the_lead_they_name(
    tmp_path, monkeypatch, caplog
) -> None:
    """Review finding F1: a full team restart with a result kept while the team was down and a page still open when
    the gateway stopped, and the team's records are not read within the start wait. Start recovery ends the page,
    and neither result goes to the previous run's lead: both stay kept until the records name the new lead, which
    gets each once."""

    from tests.test_gateway_tool_setup import _waiting_record

    reader = Reader()
    reader.catches_up = False
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved="lead_from_last_run", start_limit=0.1)
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    _waiting_record(gateway, "cli:github", "sign_in", "person", setup_request_id=OPEN_PAGE)
    setups = gateway.state_store.tool_setup_repository
    caplog.set_level(logging.INFO)  # Start recovery runs in the background after connect returns.
    await gateway.connect(start_services=True)
    try:
        await until(lambda: setups.get_tool_setup(OPEN_PAGE).status != "waiting")  # start recovery ended it
        await asyncio.sleep(0.2)
        assert _sent_setup_results(gateway) == []
        assert [setups.get_tool_setup(page).result_state for page in (KEPT, OPEN_PAGE)] == ["unsent", "unsent"]
        assert "event=gateway_tool_setup_resend_waits_for_records" in caplog.text
        assert f"event=gateway_tool_setup_result_kept setup_request_id={OPEN_PAGE}" in caplog.text
        assert "reason=lead_not_from_records" in caplog.text

        reader.publish(member("lead_1", lead=True))
        reader.ready.set()
        await until(lambda: len(_sent_setup_results(gateway)) == 2)
        await asyncio.sleep(0.3)
        assert sorted(_sent_setup_results(gateway)) == sorted(_sent_once_to("lead_1", KEPT, OPEN_PAGE))
        assert recorded.seen == [("unavailable", "lead_from_last_run"), ("available", "lead_1", True)]
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_a_page_ended_at_start_goes_to_the_lead_the_read_records_name(tmp_path, monkeypatch) -> None:
    """Review finding F1: when the records are read in time and name the saved lead, the start decision notes it
    without sending, so the page start recovery ends sends its result (and the one kept before) to that lead at
    once; the follower's first regular check then sends nothing more."""

    from tests.test_gateway_tool_setup import _waiting_record

    reader = Reader()
    gateway, recorded = _gateway(tmp_path, monkeypatch, reader, saved="lead_1")
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    _waiting_record(gateway, "cli:github", "sign_in", "person", setup_request_id=OPEN_PAGE)
    arriving = asyncio.create_task(_publish_when_read(reader, member("lead_1", lead=True)))
    await gateway.connect(start_services=True)
    try:
        await arriving
        await until(lambda: len(_sent_setup_results(gateway)) == 2)
        await until(lambda: recorded.confirmed == ["lead_1"])
        await asyncio.sleep(0.3)
        assert sorted(_sent_setup_results(gateway)) == sorted(_sent_once_to("lead_1", KEPT, OPEN_PAGE))
        assert recorded.seen == []
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_with_no_team_lead_routed_a_kept_result_waits_as_no_route(tmp_path, monkeypatch, caplog) -> None:
    """Critique C09: on a gateway with a team view, records that were read but name no lead leave no route at all.
    A kept result then reaches the publisher and is logged as no_route, not as waiting for the records, and it goes
    once the records name a lead."""

    reader = Reader()
    gateway, _ = _gateway(tmp_path, monkeypatch, reader, saved=None, start_limit=0.1)
    _quick_checks(gateway)
    _keep_setup_results(gateway, KEPT)
    caplog.set_level(logging.INFO)
    await gateway.connect(start_services=False)
    try:
        assert gateway._team_view.ready.is_set() and gateway._manager_client.manager_id is None
        sending = await gateway._credential_workflow.tool_setups.resend_kept_results()
        assert sending.reason == "no_route" and sending.sent == 0
        assert "event=gateway_secure_result_not_sent reason=no_route" in caplog.text
        assert "event=gateway_tool_setup_resend_waits_for_records" not in caplog.text

        reader.publish(member("lead_1", lead=True))
        await until(lambda: _sent_setup_results(gateway) == _sent_once_to("lead_1", KEPT))
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_an_observer_that_fails_leaves_the_others_and_the_lead_follower_their_change(monkeypatch, caplog) -> None:
    """Plan review C02: the agent trail's observer raising must not cost held guidance its wake-up, the other
    members their notice, or the lead follower its ``changed``."""

    reader = Reader()
    woken: list[str] = []

    def broken(status: AgentStatus) -> None:
        raise RuntimeError("agent trail queue unavailable")

    observe = team_view.change_observers({"agent_trail": broken, "held_guidance": lambda s: woken.append(s.self_id)})
    async with Running(monkeypatch, reader, Host()) as running:
        running.view._on_change = observe
        await until(running.view.ready.is_set)
        running.view.changed.clear()
        with caplog.at_level(logging.WARNING):
            reader.publish(member("lead_1", lead=True), member("worker_1"))
        assert sorted(woken) == ["lead_1", "worker_1"]
        assert running.view.changed.is_set()
    assert caplog.text.count("event=gateway_team_observer_failed observer=agent_trail") == 2


def test_a_members_report_carries_its_records_requests_and_a_departed_member_none() -> None:
    from dataclasses import replace

    working = replace(member("worker_1", state="busy"), requests=("task_1",))
    status = team_view.record_status(working, TEAM)
    assert team_view.agent_report(status).requests == ("task_1",)
    left = team_view.record_status(working, TEAM, exiting=True)
    assert team_view.agent_report(left).requests == () and team_view.agent_report(left).exiting
