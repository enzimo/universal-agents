"""Every running agent holds a session (custom_agents.agent_host; plan 13B.5).

The process's host and the team services are stand-ins here: each test scripts the team
services' answers to ``sessions.open`` and ``sessions.renew`` and checks what the host asks,
how often, what it logs and what its host record lists. tests/test_live_agent_hosts.py
runs the same on a real NATS server with the real authority and team services.
"""

from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Optional

import pytest

from custom_agents import agent_host
from custom_agents.agent_host import (
    MORE_AGENTS_CODE,
    MORE_AGENTS_COMPONENT,
    AgentProcessHost,
    _HostedAgent,
    refused_session_component,
    session_renewal_id,
)
from custom_messages.wire.kinds import DEFAULT_PARTITION_COUNT
from custom_messages.wire.models import HostStateComponentsItem
from custom_messages.wire.partitions import agent_partition, agent_record_key
from custom_messages.wire.refusals import FrameRefused
from custom_transport.protocol1.host_runtime import Rejoined
from custom_transport.protocol1.joining import HostProfile
from custom_transport.protocol1.live import ServiceUnavailable
from custom_transport.protocol1.state_records import StoredRecord

TEAM = "team_one"
NOW = datetime(2026, 11, 6, 9, 0, tzinfo=timezone.utc)
DEFINITION = "DQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0NDQ0"
RECORD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:@-]{0,127}")
TOKEN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


class _Identity:
    def __init__(self, agent_types: Iterable[str], sessions: Optional[dict[str, str]] = None) -> None:
        self.certificate = SimpleNamespace(agent_types=frozenset(agent_types), installation="install_one")
        self.installation = "install_one"
        self.sessions = dict(sessions or {})

    def with_session(self, agent: str, session: str, *, record: Any = None) -> "_Identity":
        del record
        return _Identity(self.certificate.agent_types, {**self.sessions, agent: session})

    def without_session(self, agent: str) -> "_Identity":
        return _Identity(self.certificate.agent_types, {k: v for k, v in self.sessions.items() if k != agent})


class _Trust:
    def __init__(self) -> None:
        self.added: list[bytes] = []
        self.sequence = 1
        self.store = SimpleNamespace(held_record=lambda record, key: (self.sequence, "digest"),
                                     partition_count=DEFAULT_PARTITION_COUNT)

    def add(self, data: bytes, *, now: datetime) -> bool:
        self.added.append(data)
        return True

    def agent_session(self, installation: str, team: str, session: str) -> None:
        del installation, team, session
        return None


class _Subscription:
    async def unsubscribe(self) -> None:
        return None


class _Live:
    def __init__(self, agent_types: Iterable[str]) -> None:
        self.identity = _Identity(agent_types)
        self.trust = _Trust()
        self.served: list[str] = []

    async def serve(self, address: str, receiver: Any, handler: Any, *, agent: Optional[str] = None) -> _Subscription:
        self.served.append(str(agent))
        return _Subscription()


class _Records:
    """Stands in for ``StateRecords``: keeps the agent records written and removed."""

    def __init__(self) -> None:
        self.written: list[dict[str, Any]] = []
        self.removed: list[str] = []
        self.values: dict[str, dict[str, Any]] = {}

    def signed(self, record: str, key: str, body: dict[str, Any], *, sequence: int, issued_at: datetime,
               expires_at: Optional[datetime] = None) -> dict:
        return {"record": record, "key": key, "body": body}

    async def put(self, record: str, key: str, document: dict[str, Any]) -> int:
        self.written.append(document)
        self.values[key] = document
        return 1

    async def read_report(self, record: str, key: str, *, now: datetime):
        if key not in self.values:
            return None
        return StoredRecord(1, SimpleNamespace(signer=SimpleNamespace(runtime="lead")))

    async def delete(self, record: str, key: str, *, last_revision: int) -> bool:
        self.removed.append(key)
        self.values.pop(key, None)
        return True


class _Host:
    """Stands in for ``MessageHost``: joined, with a certificate naming ``agent_types``."""

    def __init__(self, agent_types: Iterable[str], *, grant: bool = True) -> None:
        self.live = _Live(agent_types)
        self.records: Any = _Records()
        self.rejoined: list[list[str]] = []
        self.grant = grant
        self.reports = 0

    @property
    def identity(self) -> _Identity:
        return self.live.identity

    def clock(self) -> datetime:
        return NOW

    async def rejoin(self, agent_types: Iterable[str]) -> Rejoined:
        asked = list(agent_types)
        self.rejoined.append(asked)
        current = self.live.identity.certificate
        if not self.grant:
            return Rejoined(current, frozenset(), refused=frozenset(asked), refusal="denied: not listed")
        identity = _Identity(current.agent_types | set(asked), self.live.identity.sessions)
        self.live.identity = identity
        return Rejoined(identity.certificate, frozenset(asked))

    async def report_now(self) -> None:
        self.reports += 1


def _session(agent: str, name: str) -> dict[str, Any]:
    return {"record": "agent_session", "body": {"session": name, "agent": agent}}


class _Answers:
    """The team services' answers in order; each request's kind and body are kept."""

    def __init__(self, process: AgentProcessHost, answers: list[Any]) -> None:
        self.process = process
        self.answers = list(answers)
        self.asked: list[tuple[str, dict[str, Any]]] = []
        self.components_when_asked: list[list[dict[str, str]]] = []

    async def __call__(self, kind: str, body: dict[str, Any]) -> dict[str, Any]:
        self.asked.append((kind, body))
        self.components_when_asked.append(self.process._components())
        answer = self.answers.pop(0) if self.answers else {"outcome": "limit_reached", "message": "full"}
        if isinstance(answer, Exception):
            raise answer
        if callable(answer):
            return answer(body)
        return answer

    def ids(self, kind: str = "sessions.open") -> list[str]:
        return [body["request_id"] for asked, body in self.asked if asked == kind]


def _process(agent_types: Iterable[str] = ("Researcher",), *, catalog: Optional[Callable[[], Iterable[str]]] = None,
             grant: bool = True, retry: tuple[float, float] = (5.0, 300.0)) -> tuple[AgentProcessHost, list[float]]:
    profile = HostProfile("lead", (TEAM,), ("lead_host", "worker_host"), tuple(agent_types), 4)
    process = AgentProcessHost(None, profile, TEAM, catalog_types=catalog, refused_retry_seconds=retry)  # type: ignore[arg-type]
    process.host = _Host(agent_types, grant=grant)  # type: ignore[assignment]
    process.loop = asyncio.get_running_loop()
    process.joined_event, process.stop_event = asyncio.Event(), asyncio.Event()
    process.joined_event.set()
    pauses: list[float] = []

    async def pause(hosted: _HostedAgent, seconds: float) -> None:
        pauses.append(seconds)
        await asyncio.sleep(0)

    process._pause = pause  # type: ignore[method-assign]
    return process, pauses


def _hosted(agent_id: str, agent_type: str = "Researcher") -> _HostedAgent:
    from custom_agents.agent_runtime_state import (
        AgentProtocol1Collaborators,
        AgentRuntimeHousekeepingState,
        AgentTurnExecutionState,
        AgentWorkerPoolState,
    )

    return _HostedAgent(
        SimpleNamespace(
            id=agent_id,
            named_agent_type=agent_type,
            should_exit=asyncio.Event(),
            turn_execution=AgentTurnExecutionState(),
            protocol1=AgentProtocol1Collaborators(worker_ready=True),
            worker_pool_state=AgentWorkerPoolState(),
            runtime_housekeeping=AgentRuntimeHousekeepingState(),
        ),
        agent_type,
        DEFINITION,
    )


def _events(caplog: pytest.LogCaptureFixture, event: str) -> list[str]:
    return [record.getMessage() for record in caplog.records if f"event={event} " in record.getMessage()]


@pytest.mark.asyncio
async def test_a_supervised_opening_retry_cannot_reattach_an_agent_that_left(monkeypatch) -> None:
    from custom_agents import agent_host

    monkeypatch.setattr(agent_host, "RETRY_SECONDS", (0.02,))
    process, _ = _process()
    answers = _Answers(process, [{"outcome": "ok", "session": _session("departed", "s-departed-1")},
                                 {"outcome": "ok"}])
    process._request = answers
    failed = asyncio.Event()

    async def fail_to_serve(*_args, **_kwargs):
        failed.set()
        raise ConnectionError("subscription interrupted")

    process.host.live.serve = fail_to_serve
    hosted = _hosted("departed")
    opening = process._spawn(lambda: process._open(hosted), "open_session")
    try:
        await asyncio.wait_for(failed.wait(), 1)
        await process._close("departed", "exited")
        await asyncio.wait_for(opening, 1)
        assert hosted.left.is_set()
        assert not process.agents and not process._pending_closes
        assert len(answers.ids()) == 1
        assert len(answers.ids("sessions.close")) == 1
    finally:
        await process.stop()


@pytest.mark.asyncio
async def test_a_refused_session_is_asked_for_again_until_it_opens_and_each_change_is_logged_once(caplog) -> None:
    process, pauses = _process()
    answers = _Answers(process, [
        {"outcome": "limit_reached", "message": "full"}, {"outcome": "limit_reached", "message": "full"},
        {"outcome": "limit_reached", "message": "full"}, {"outcome": "limit_reached", "message": "full"},
        {"outcome": "runtime_error", "message": "The placement changed at the same time; ask again."},
        lambda body: {"outcome": "ok", "session": _session("a1", "s-a1-9")},
    ])
    process._request = answers  # type: ignore[method-assign]

    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._open(_hosted("a1"))
        await asyncio.sleep(0)  # the host record's writes run

    hosted = process.agents["a1"]
    assert hosted.session == "s-a1-9" and process.host.identity.sessions == {"a1": "s-a1-9"}  # type: ignore[union-attr]
    assert process.host.live.served == ["a1"]  # type: ignore[union-attr]
    # 5 seconds after the first refusal, twice as long after each further one, never more than 5 minutes.
    assert pauses == [5.0, 10.0, 20.0, 40.0, 80.0]
    # Every opening that got an answer is followed by another request, with its own id.
    assert answers.ids() == [f"open-a1-{n}" for n in range(1, 7)]
    refused = _events(caplog, "agent_host_session_refused")
    assert len(refused) == 2
    assert "code=session_limit_reached" in refused[0] and "code=session_runtime_error" in refused[1]
    opened = _events(caplog, "agent_host_session_opened")
    assert len(opened) == 1 and "refusals_before=5" in opened[0]
    # The host record listed the agent while it had no session, and lists nothing once it opened.
    assert answers.components_when_asked[0] == []
    assert answers.components_when_asked[1] == [{"component": "Researcher-a1", "state": "unhealthy",
                                                 "code": "session_limit_reached"}]
    assert answers.components_when_asked[5][0]["code"] == "session_runtime_error"
    assert process._components() == [] and hosted.refusal is None
    assert process.host.reports == 3  # type: ignore[union-attr]  # listed, its code changed, gone


@pytest.mark.asyncio
async def test_the_wait_between_refusals_stops_growing_at_five_minutes() -> None:
    process, pauses = _process()
    answers = _Answers(process, [{"outcome": "already_placed", "host": "agent-Researcher"}] * 9 + [
        lambda body: {"outcome": "ok", "session": _session("a1", "s-a1-3")}])
    process._request = answers  # type: ignore[method-assign]
    await process._open(_hosted("a1"))
    assert pauses == [5.0, 10.0, 20.0, 40.0, 80.0, 160.0, 300.0, 300.0, 300.0]


@pytest.mark.asyncio
async def test_an_opening_nobody_answered_yet_keeps_its_request_id_and_is_no_finding(caplog) -> None:
    process, pauses = _process()
    unanswered = ServiceUnavailable("sessions.open", "svc.team", "no responders")
    answers = _Answers(process, [unanswered, unanswered, lambda body: {"outcome": "ok", "session": _session("a1", "s-1")}])
    process._request = answers  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO, logger=agent_host.__name__):
        await process._open(_hosted("a1"))
    assert answers.ids() == ["open-a1-1"] * 3
    assert pauses == [0.5, 1.0]
    assert answers.components_when_asked == [[], [], []] and not _events(caplog, "agent_host_session_refused")


@pytest.mark.asyncio
async def test_a_type_the_certificate_lacks_is_joined_again_for_when_the_catalog_has_it(caplog) -> None:
    catalog = {"TeamArchitect"}
    process, pauses = _process(("TeamArchitect",), catalog=lambda: set(catalog))

    def opened_if_certified(body: dict[str, Any]) -> dict[str, Any]:
        if body["agent_type"] not in process.host.identity.certificate.agent_types:  # type: ignore[union-attr]
            return {"outcome": "not_allowed", "message": "This host's certificate does not allow agent type Analyst."}
        return {"outcome": "ok", "session": _session("x1", "s-x1-4")}

    answers = _Answers(process, [opened_if_certified] * 4)
    process._request = answers  # type: ignore[method-assign]

    async def specialist_created_while_refused(hosted: _HostedAgent, seconds: float) -> None:
        pauses.append(seconds)
        catalog.add("Analyst")  # the team creates the specialist; no restart

    process._pause = specialist_created_while_refused  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO, logger=agent_host.__name__):
        await process._open(_hosted("x1", "Analyst"))

    # Not in the catalog yet: refused, and asked again. Then in it: joined again, and opened at once.
    assert pauses == [5.0]
    assert process.host.rejoined == [["Analyst"]]  # type: ignore[union-attr]
    assert answers.ids() == ["open-x1-1", "open-x1-2", "open-x1-3"]
    assert answers.components_when_asked[1][0]["code"] == "session_not_allowed"
    assert process.agents["x1"].session == "s-x1-4" and process._components() == []
    assert len(_events(caplog, "agent_host_session_refused")) == 1


@pytest.mark.asyncio
async def test_a_type_the_authority_does_not_grant_is_listed_and_asked_for_again() -> None:
    process, pauses = _process(("TeamArchitect",), catalog=lambda: {"TeamArchitect", "Analyst"}, grant=False)
    answers = _Answers(process, [{"outcome": "not_allowed", "message": "no"}] * 2 + [
        lambda body: {"outcome": "ok", "session": _session("x1", "s-x1-5")}])
    process._request = answers  # type: ignore[method-assign]
    await process._open(_hosted("x1", "Analyst"))
    assert process.host.rejoined == [["Analyst"], ["Analyst"]]  # type: ignore[union-attr]
    assert pauses == [5.0, 10.0]
    assert answers.components_when_asked[1] == [{"component": "Analyst-x1", "state": "unhealthy",
                                                 "code": "session_type_not_granted"}]


@pytest.mark.asyncio
async def test_a_type_no_certificate_can_name_is_listed_and_never_asked_for(caplog) -> None:
    process, pauses = _process()
    answers = _Answers(process, [])
    process._request = answers  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO, logger=agent_host.__name__):
        await process._open(_hosted("y1", "Market research specialist"))
    assert answers.asked == [] and pauses == []
    assert process._components() == [{"component": "Market_research_specialis-y1", "state": "unhealthy",
                                      "code": "agent_type_not_certifiable"}]
    refused = _events(caplog, "agent_host_session_refused")
    assert len(refused) == 1 and "not asked for" in refused[0]
    # It leaves: the host record no longer lists it.
    await process._close("y1", "exited")
    assert process._components() == []


def test_25_char_agent_type_is_certifiable_and_26_char_is_refused(caplog) -> None:
    from custom_transport.protocol1.joining import certificate_agent_types

    fits = "BackgroundOperationsAgent"  # 25 chars
    over = "BackgroundOperationsAgents"  # 26 chars
    with caplog.at_level(logging.WARNING, logger="test.cert"):
        allowed = certificate_agent_types([fits, over], logging.getLogger("test.cert"))
    assert allowed == frozenset({fits})
    assert f"agent_type={over}" in caplog.text

    profile = agent_host.startup_agent_host_profile("team_one", "agent-boa", fits)
    assert profile.agent_types == (fits,)
    with pytest.raises(ValueError, match="Use 1 to 25 letters"):
        agent_host.startup_agent_host_profile("team_one", "agent-over", over)


@pytest.mark.asyncio
async def test_asking_again_stops_at_once_when_the_agent_leaves() -> None:
    process, _ = _process()
    del process._pause  # the real wait: 5 seconds unless the agent leaves first
    answers = _Answers(process, [])
    process._request = answers  # type: ignore[method-assign]
    opening = asyncio.create_task(process._open(_hosted("a1")))
    while not answers.asked:
        await asyncio.sleep(0.01)
    await asyncio.sleep(0.01)
    await process._close("a1", "exited")
    await asyncio.wait_for(opening, timeout=1)
    assert len(answers.asked) == 1 and process._components() == []


@pytest.mark.asyncio
async def test_an_agent_has_one_opening_at_a_time() -> None:
    process, _ = _process()
    release = asyncio.Event()

    async def slow_ok(kind: str, body: dict[str, Any]) -> dict[str, Any]:
        asked.append(body["request_id"])
        await release.wait()
        return {"outcome": "ok", "session": _session("a1", "s-a1-1")}

    asked: list[str] = []
    process._request = slow_ok  # type: ignore[method-assign]
    hosted = _hosted("a1")
    first = asyncio.create_task(process._open(hosted))
    await asyncio.sleep(0.01)
    await process._open(_hosted("a1"))  # attached again: the one opening goes on
    await process._hold_session(hosted)  # a refused renewal while it opens: nothing more
    release.set()
    await first
    assert asked == ["open-a1-1"] and process.host.live.served == ["a1"]  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_more_agents_without_a_session_than_a_host_record_lists() -> None:
    process, _ = _process()
    for n in range(20):
        hosted = _hosted(f"agent_id_{n:012d}")
        process.agents[str(hosted.agent.id)] = hosted
        hosted.refusal = agent_host._Refusal("session_limit_reached", "full", NOW.replace(second=n))
    components = process._components()
    assert len(components) == 16
    assert components[0]["component"] == "Researcher-agent_id_000000000000"
    assert components[-1] == {"component": MORE_AGENTS_COMPONENT, "state": "unhealthy", "code": MORE_AGENTS_CODE}
    for item in components:
        HostStateComponentsItem.model_validate(item)


def test_a_refused_agents_component_names_its_type_and_id_as_one_token() -> None:
    assert refused_session_component("Researcher", "agent_id_0123456789ab") == "Researcher-agent_id_0123456789ab"
    for agent_type, agent_id in [("Market research specialist", "agent_id_0123456789ab"), ("_x", "a"),
                                 ("T" * 24, "A" * 32), ("Ünïcode type!", "b")]:
        name = refused_session_component(agent_type, agent_id)
        assert TOKEN_ID.fullmatch(name), name
        assert name.endswith(agent_id)


@pytest.mark.asyncio
async def test_each_renewal_has_its_own_id_and_a_retry_keeps_it() -> None:
    """A repeated request id gets the first renewal's stored answer back (README "Stored outcomes")."""

    process, _ = _process()
    hosted = _hosted("a1")
    hosted.session = "s-a1-1"
    process.agents["a1"] = hosted
    trust = process.host.live.trust  # type: ignore[union-attr]

    def renewed(body: dict[str, Any]) -> dict[str, Any]:
        trust.sequence += 1  # the host keeps the renewed record
        return {"outcome": "ok", "session": _session("a1", "s-a1-1")}

    answers = _Answers(process, [ServiceUnavailable("sessions.renew", "svc.team", "no answer in time"), renewed, renewed])
    process._request = answers  # type: ignore[method-assign]
    for _ in range(3):
        await process._renew(hosted)
    first, retried, second = answers.ids("sessions.renew")
    assert first == retried != second
    assert first == session_renewal_id("s-a1-1", 1) and second == session_renewal_id("s-a1-1", 2)
    longest = session_renewal_id("s-" + "a" * 32 + "-" + "9" * 16, 2 ** 53 - 1)
    assert RECORD_ID.fullmatch(longest) and len(longest) <= 128


@pytest.mark.asyncio
async def test_a_refused_renewal_opens_a_new_session(caplog) -> None:
    process, _ = _process()
    hosted = _hosted("a1")
    hosted.session, hosted.left = "s-a1-1", asyncio.Event()
    process.agents["a1"] = hosted
    answers = _Answers(process, [{"outcome": "not_allowed", "message": "Session s-a1-1 has ended; open a new one."},
                                 lambda body: {"outcome": "ok", "session": _session("a1", "s-a1-2")}])
    process._request = answers  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger=agent_host.__name__):
        await process._renew(hosted)
        for _ in range(5):
            await asyncio.sleep(0)
    assert [kind for kind, _ in answers.asked] == ["sessions.renew", "sessions.open"]
    assert hosted.session == "s-a1-2" and process.host.identity.sessions == {"a1": "s-a1-2"}  # type: ignore[union-attr]
    assert _events(caplog, "agent_host_session_renew_refused")


@pytest.mark.asyncio
async def test_cleanup_uses_verified_sessions_even_after_the_placement_revision_changed(caplog) -> None:
    process, _ = _process()
    sessions = {
        "s-old_1-7": SimpleNamespace(runtime="lead", agent="old_1", session="s-old_1-7"),
        "elsewhere": SimpleNamespace(runtime="agent-x", agent="elsewhere", session="elsewhere"),
        "live": SimpleNamespace(runtime="lead", agent="a1", session="live"),
    }
    current = _hosted("a1")
    current.session = "live"
    process.agents["a1"] = current

    async def keys(record, prefix):
        return [prefix + key for key in ["forged", "broken", "removed", *sessions]]

    async def take(record, key, *, now):
        name = key.rsplit(".", 1)[-1]
        if name == "forged":
            raise FrameRefused("wrong_issuer", at="/writer")
        if name == "broken":
            raise RuntimeError("nats: timeout")

    process.host.records = SimpleNamespace(keys=keys, take_trust_record=take)
    process.host.live.trust.store.agent_session = lambda installation, team, session: sessions.get(session)
    answers = _Answers(process, [{"outcome": "ok"}])
    process._request = answers
    with caplog.at_level(logging.WARNING):
        await process._close_earlier_sessions()
    assert answers.asked == [("sessions.close", {"request_id": "close-s-old_1-7", "session": "s-old_1-7", "reason": "failed"})]
    assert process._cleanup_needed
    assert "code=wrong_issuer" in caplog.text
    assert "event=agent_host_stale_session_close_failed" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_close_is_retried_while_the_host_keeps_running(caplog) -> None:
    process, _ = _process()
    hosted = _hosted("a1")
    hosted.session = "s-a1-1"
    process.agents["a1"] = hosted
    answers = _Answers(process, [RuntimeError("nats: timeout"), {"outcome": "ok"}])
    process._request = answers
    with caplog.at_level(logging.WARNING):
        await process._close("a1", "exited")
    assert "a1" not in process.agents and "s-a1-1" in process._pending_closes
    await process._try_close("s-a1-1")
    assert not process._pending_closes
    assert answers.ids("sessions.close") == ["close-s-a1-1", "close-s-a1-1"]
    assert "upkeep will try again" in caplog.text


@pytest.mark.asyncio
async def test_refusal_backoff_keeps_running_after_four_days() -> None:
    process, pauses = _process()
    answers = _Answers(process, [{"outcome": "limit_reached"}] * 1100 + [{"outcome": "ok", "session": _session("a1", "s-1")}])
    process._request = answers
    await process._open(_hosted("a1"))
    assert len(pauses) == 1100 and max(pauses) == 300
    assert process.agents["a1"].session == "s-1"


def test_startup_host_ids_are_bounded_and_distinguish_replica_labels():
    from custom_agents.agent_host import agent_host_runtime, startup_agent_host_profile

    labels = ["Writer#2", "Writer-2", "A" * 64, "A" * 63 + "B"]
    runtimes = [agent_host_runtime(label) for label in labels]
    assert len(set(runtimes)) == len(labels)
    assert all(TOKEN_ID.fullmatch(runtime) for runtime in runtimes)
    with pytest.raises(ValueError, match="cannot have a message session"):
        startup_agent_host_profile(TEAM, runtimes[2], "A" * 64)


def test_production_host_factory_uses_the_launchers_limit_and_the_current_catalog(tmp_path, monkeypatch):
    from custom_agents import agent_catalog
    from custom_agents.agent_host import process_host_for, startup_agent_host_profile
    from docker.message_hosts import expected_host
    from installation_authority.expected_hosts import write_expected_hosts
    from ua_kernel.instance_layout import InstanceLayout

    layout = InstanceLayout.at(tmp_path / "instance")
    catalog = {"TeamArchitect", "Researcher"}
    monkeypatch.setattr(agent_catalog, "load_agent_catalog", lambda: SimpleNamespace(agent_types=set(catalog)))
    profile = HostProfile("lead", (TEAM,), ("lead_host", "worker_host"), (), 7)
    write_expected_hosts(layout.trust_expected_hosts_path, {"lead": expected_host(layout, profile, agent_types_from_catalog=True)})
    lead = process_host_for("lead", layout, TEAM, is_lead=True, agent_type="TeamArchitect", worker_pools={})
    assert lead.profile.session_limit == 7 and set(lead.profile.agent_types) == catalog
    assert {"tasks.list", "tasks.list_finished", "tasks.remove", "tasks.purge", "debug.dump", "agent.status",
            "agent.pause", "agent.resume", "agent.exit", "task.probe"} == lead.handlers.keys()
    assert {"skills.changed"} == lead.event_handlers.keys()
    catalog.add("Analyst")
    assert set(lead._catalog_types()) == catalog
    worker = process_host_for("agent-test", layout, TEAM, is_lead=False, agent_type="Researcher", worker_pools={})
    assert worker.profile == startup_agent_host_profile(TEAM, "agent-test", "Researcher")


@pytest.mark.asyncio
async def test_a_start_removes_only_the_earlier_agent_records_that_verify_as_its_own(caplog) -> None:
    process, _ = _process()
    mine = SimpleNamespace(signer=SimpleNamespace(runtime="lead"))
    theirs = SimpleNamespace(signer=SimpleNamespace(runtime="agent-Researcher"))
    stored: dict[str, Any] = {
        agent_record_key(TEAM, "forged"): FrameRefused("bad_signature", at="/signature"),
        agent_record_key(TEAM, "removed"): None,
        agent_record_key(TEAM, "broken"): RuntimeError("nats: timeout"),
        agent_record_key(TEAM, "old_1"): StoredRecord(4, mine),  # type: ignore[arg-type]
        agent_record_key(TEAM, "other_host"): StoredRecord(2, theirs),  # type: ignore[arg-type]
    }
    records = process.host.records  # type: ignore[union-attr]

    async def keys(record: str, prefix: str) -> list[str]:
        # Another team's key, an earlier release's two-part key and a key under another partition
        # are no records of this host's agents: they are never read, and expire on their own.
        wrong_partition = f"{TEAM}.{(agent_partition(TEAM, 'old_2') + 1) % DEFAULT_PARTITION_COUNT}.old_2"
        return [*stored, "other_team.z", f"{TEAM}.old_1", wrong_partition]

    async def read_report(record: str, key: str, *, now: datetime) -> Optional[StoredRecord]:
        assert record == "agent"
        found = stored[key]
        if isinstance(found, Exception):
            raise found
        return found

    records.keys, records.read_report = keys, read_report
    with caplog.at_level(logging.WARNING, logger=agent_host.__name__):
        await process._remove_earlier_records()
    assert records.removed == [agent_record_key(TEAM, "old_1")]
    assert "event=agent_host_record_refused" in caplog.text and f"key={agent_record_key(TEAM, 'forged')}" in caplog.text
    assert "event=agent_record_stale_remove_failed" in caplog.text


def _make_pending_sign_host_env(tmp_path: Any) -> SimpleNamespace:
    """Isolated fixture for AgentProcessHost._pending_sign_unrecoverable tests (A1, C01, C06, C07, C08)."""

    import json as _json
    from datetime import timedelta
    from pathlib import Path

    from custom_transport.protocol1.host_keys import HostKeys
    from custom_transport.protocol1.identity import HostIdentity
    from storage.config import SqliteStorageSettings, StorageSettings
    from storage.runtime_state_repository import create_runtime_state_repository
    from tests import message_contract_support as fixtures
    from ua_kernel.instance_layout import InstanceLayout

    installation = "install_example"
    team = "team_example"
    base_time = datetime(2026, 10, 22, 4, 30, 0, tzinfo=timezone.utc)
    now = [base_time]

    store = fixtures.trust_store()
    lead_cert = store.host_certificate(installation, "lead-host-1", 3)
    assert lead_cert is not None
    lead_keys = HostKeys(
        runtime="lead-host-1",
        key_id="test-lead-key-1",
        application_key=fixtures.private_key("test-lead-key-1"),
        nats_seed=bytes(32),
    )
    valid_identity = HostIdentity(lead_keys, lead_cert, sessions={}, session_records={})

    storage = StorageSettings(backend="sqlite", sqlite=SqliteStorageSettings(path=str(tmp_path / "host.db")))
    runtime_repo = create_runtime_state_repository(storage)

    class _FakeMsgHost:
        def __init__(self) -> None:
            self.identity = valid_identity
            self.nc = SimpleNamespace(jetstream=lambda: SimpleNamespace())
            self.live = SimpleNamespace(identity=valid_identity, trust=store)

        def clock(self) -> datetime:
            return now[0]

    msg_host = _FakeMsgHost()
    host = AgentProcessHost(
        layout=InstanceLayout.at(tmp_path / "inst"),
        profile=HostProfile("lead-host-1", (team,), ("lead_host", "worker_host"), ("TeamArchitect", "Researcher"), 4),
        team=team,
        host=msg_host,  # type: ignore[arg-type]
        loop=asyncio.get_running_loop(),
        joined_event=asyncio.Event(),
        stop_event=asyncio.Event(),
    )
    host._joined_at = now[0]
    host.joined_event.set()

    expired_seen: list[str] = []

    async def _record_expired(entry: Any) -> None:
        expired_seen.append(entry.message_id)

    outbox = host.ensure_work_outbox(storage, on_expired=_record_expired)

    valid_notice = (
        Path(__file__).resolve().parents[1]
        / "contracts"
        / "messages"
        / "v1"
        / "examples"
        / "valid"
        / "person.notify"
        / "agent.json"
    )
    notice_body = dict(_json.loads(valid_notice.read_text(encoding="utf-8"))["body"])
    edge_aud = {"installation": installation, "team": team, "target": "edge", "id": "gateway"}

    def _enqueue(agent_id: Optional[str], created_offset: float = 0.0) -> Any:
        saved_now = now[0]
        now[0] = base_time + timedelta(seconds=created_offset)
        try:
            return outbox.enqueue(
                kind="person.notify",
                team=team,
                body=notice_body,
                audience=edge_aud,
                agent=agent_id,
            )
        finally:
            now[0] = saved_now

    return SimpleNamespace(
        team=team,
        base_time=base_time,
        now=now,
        lead_cert=lead_cert,
        valid_identity=valid_identity,
        runtime_repo=runtime_repo,
        host=host,
        outbox=outbox,
        expired_seen=expired_seen,
        enqueue=_enqueue,
    )


@pytest.mark.asyncio
async def test_pending_sign_unrecoverable_waits_for_host_signed_attached_grace_cert_and_drain(tmp_path) -> None:
    """A1 + C07: host-signed, attached, adopting, within-grace, expired-cert, and draining rows keep waiting without touching storage."""

    from datetime import timedelta

    env = _make_pending_sign_host_env(tmp_path)
    host = env.host
    lookup_calls = 0

    class _CountingRepo:
        def get_stable_agent_identity_by_agent_id(self, **_kw: Any) -> Any:
            nonlocal lookup_calls
            lookup_calls += 1
            return None

    host._stable_identity_repo = _CountingRepo()
    hosted_waiting = _hosted("attached-waiting")
    hosted_renaming = _hosted("renaming-old")
    hosted_renaming.adopting_new_id = "adopting-new"
    host.agents["attached-waiting"] = hosted_waiting
    host.agents["renaming-old"] = hosted_renaming

    e_old = env.enqueue("prior-boot-unknown", created_offset=-600.0)
    e_fresh = env.enqueue("fresh-unknown", created_offset=10.0)
    e_attached = env.enqueue("attached-waiting", created_offset=-600.0)
    e_adopting = env.enqueue("adopting-new", created_offset=-600.0)

    # Host-signed entry (agent=None) always waits.
    assert host._pending_sign_unrecoverable(e_old, env.valid_identity, None, env.base_time + timedelta(seconds=600)) is None
    # Within host uptime grace (30s < 120s) -> waits without querying storage (C07).
    assert host._pending_sign_unrecoverable(e_old, env.valid_identity, "prior-boot-unknown", env.base_time + timedelta(seconds=30)) is None
    # Past host uptime grace (125s) but entry age is 115s < 120s -> waits without querying storage (C07).
    assert host._pending_sign_unrecoverable(e_fresh, env.valid_identity, "fresh-unknown", env.base_time + timedelta(seconds=125)) is None
    # Expired host certificate -> waits.
    assert host._pending_sign_unrecoverable(e_old, env.valid_identity, "prior-boot-unknown", env.lead_cert.expires_at + timedelta(hours=1)) is None
    # Draining host -> waits.
    host.drain_started_event.set()
    assert host._pending_sign_unrecoverable(e_old, env.valid_identity, "prior-boot-unknown", env.base_time + timedelta(seconds=300)) is None
    host.drain_started_event.clear()
    # Attached agent and agent mid-rename adopting_new_id -> wait.
    assert host._pending_sign_unrecoverable(e_attached, env.valid_identity, "attached-waiting", env.base_time + timedelta(seconds=300)) is None
    assert host._pending_sign_unrecoverable(e_adopting, env.valid_identity, "adopting-new", env.base_time + timedelta(seconds=300)) is None
    assert lookup_calls == 0  # C07: none of the non-expiring waits touched the runtime-state DB.


@pytest.mark.asyncio
async def test_pending_sign_unrecoverable_respects_stable_identities_and_fails_closed_on_errors(
    tmp_path, caplog
) -> None:
    """C01 + C06: active local stable IDs stay pending past grace; retired/unknown/other-host expire once; lookup/storage errors fail closed."""

    from datetime import timedelta

    from protocol1_durable.durable_outbox import REASON_PENDING_SIGN_UNRECOVERABLE
    from storage.protocol1_durable_repository import STATUS_EXPIRED, STATUS_PENDING_SIGN

    env = _make_pending_sign_host_env(tmp_path)
    host, outbox = env.host, env.outbox

    env.runtime_repo.claim_or_get_stable_agent_identity(
        team_id=env.team,
        identity_slot="lead:lead-host-1",
        host_runtime="lead-host-1",
        named_agent_type="TeamArchitect",
        role="lead",
        candidate_agent_id="stable-local-lead",
    )
    env.runtime_repo.claim_or_get_stable_agent_identity(
        team_id=env.team,
        identity_slot="worker:lead-host-1:Researcher",
        host_runtime="lead-host-1",
        named_agent_type="Researcher",
        role="worker",
        candidate_agent_id="stable-retired-old",
    )
    env.runtime_repo.retire_stable_agent_identity(team_id=env.team, identity_slot="worker:lead-host-1:Researcher")
    env.runtime_repo.claim_or_get_stable_agent_identity(
        team_id=env.team,
        identity_slot="worker:other-host:Analyst",
        host_runtime="other-host",
        named_agent_type="Analyst",
        role="worker",
        candidate_agent_id="stable-other-host",
    )

    e_unknown = env.enqueue("prior-boot-unknown", created_offset=-600.0)
    e_stable_local = env.enqueue("stable-local-lead", created_offset=-600.0)
    e_stable_retired = env.enqueue("stable-retired-old", created_offset=-600.0)
    e_stable_other = env.enqueue("stable-other-host", created_offset=-600.0)
    env.now[0] = env.base_time + timedelta(seconds=300)

    # Unsupported storage fails closed and logs once (C06).
    orig_storage = host._work_outbox_storage
    host._work_outbox_storage = object()
    with caplog.at_level(logging.WARNING, logger=agent_host.__name__):
        assert host._pending_sign_unrecoverable(e_unknown, env.valid_identity, "prior-boot-unknown", env.now[0]) is None
        assert host._pending_sign_unrecoverable(e_unknown, env.valid_identity, "prior-boot-unknown", env.now[0]) is None
    assert sum(1 for r in caplog.records if "error_type=unsupported_storage" in r.message) == 1
    host._work_outbox_storage = orig_storage
    host._stable_identity_lookup_warned = False
    caplog.clear()

    # Broken repository fails closed and logs once (C01).
    class _BrokenRepo:
        def get_stable_agent_identity_by_agent_id(self, **_kw: Any) -> Any:
            raise RuntimeError("sqlite busy")

    host._stable_identity_repo = _BrokenRepo()
    with caplog.at_level(logging.WARNING, logger=agent_host.__name__):
        assert host._pending_sign_unrecoverable(e_unknown, env.valid_identity, "prior-boot-unknown", env.now[0]) is None
        assert host._pending_sign_unrecoverable(e_unknown, env.valid_identity, "prior-boot-unknown", env.now[0]) is None
    assert sum(1 for r in caplog.records if "event=agent_host_stable_identity_lookup_failed" in r.message) == 1
    host._stable_identity_repo = None

    # Real lookup: retired, unknown, and other-host expire cleanly once; active local stable ID keeps waiting.
    await outbox.drain_once()
    for exp_entry in (e_unknown, e_stable_retired, e_stable_other):
        row = outbox.get_entry(exp_entry.message_id)
        assert row is not None
        assert row.status == STATUS_EXPIRED
        assert row.last_error_code == REASON_PENDING_SIGN_UNRECOVERABLE
        assert row.failure_reported_at_utc is not None
        assert exp_entry.message_id in env.expired_seen
    kept_row = outbox.get_entry(e_stable_local.message_id)
    assert kept_row is not None and kept_row.status == STATUS_PENDING_SIGN


@pytest.mark.asyncio
async def test_pending_sign_unrecoverable_expires_departed_ephemeral_but_protects_detached_stable_agent(
    tmp_path,
) -> None:
    """A1 + C01: departed ephemeral worker expires immediately without 120s wait, while detached active local stable agent keeps waiting."""

    from storage.protocol1_durable_repository import STATUS_EXPIRED, STATUS_PENDING_SIGN

    env = _make_pending_sign_host_env(tmp_path)
    host, outbox = env.host, env.outbox

    env.runtime_repo.claim_or_get_stable_agent_identity(
        team_id=env.team,
        identity_slot="lead:lead-host-1",
        host_runtime="lead-host-1",
        named_agent_type="TeamArchitect",
        role="lead",
        candidate_agent_id="stable-local-lead",
    )

    host.agents["ephemeral-w1"] = _hosted("ephemeral-w1")
    host.agents["stable-local-lead"] = _hosted("stable-local-lead")
    e_ephemeral = env.enqueue("ephemeral-w1", created_offset=0.0)
    e_stable = env.enqueue("stable-local-lead", created_offset=0.0)

    await host._close("ephemeral-w1", "exited")
    await host._close("stable-local-lead", "exited")

    assert host._pending_sign_unrecoverable(e_ephemeral, env.valid_identity, "ephemeral-w1", env.now[0]) is not None
    assert host._pending_sign_unrecoverable(e_stable, env.valid_identity, "stable-local-lead", env.now[0]) is None

    await outbox.drain_once()
    ephem_row = outbox.get_entry(e_ephemeral.message_id)
    stable_row = outbox.get_entry(e_stable.message_id)
    assert ephem_row is not None and ephem_row.status == STATUS_EXPIRED
    assert stable_row is not None and stable_row.status == STATUS_PENDING_SIGN


@pytest.mark.asyncio
async def test_pending_sign_unrecoverable_protects_rows_during_stop_mid_close_drain_tick(tmp_path) -> None:
    """C01(a): stop() sets _stopping before closing agents so a drain tick between awaited closes never expires rows."""

    from storage.protocol1_durable_repository import STATUS_PENDING_SIGN

    env = _make_pending_sign_host_env(tmp_path)
    host, outbox = env.host, env.outbox

    host.agents["ephemeral-mid-stop"] = _hosted("ephemeral-mid-stop")
    e_mid_stop = env.enqueue("ephemeral-mid-stop", created_offset=-600.0)
    orig_close = host._close
    tick_ran = False

    async def _close_with_drain_tick(agent_id: str, reason: str, *, hosted: Any = None) -> None:
        nonlocal tick_ran
        await orig_close(agent_id, reason, hosted=hosted)
        if agent_id == "ephemeral-mid-stop":
            assert host.stop_event is not None and not host.stop_event.is_set()
            await outbox.drain_once()
            tick_ran = True

    host._close = _close_with_drain_tick  # type: ignore[method-assign]
    await host.stop()
    assert tick_ran is True
    mid_stop_row = outbox.get_entry(e_mid_stop.message_id)
    assert mid_stop_row is not None
    assert mid_stop_row.status == STATUS_PENDING_SIGN


@pytest.mark.asyncio
async def test_pending_sign_unrecoverable_reuses_hosted_agent_runtime_state_store(tmp_path) -> None:
    """C11: _is_active_local_stable_agent reuses a hosted agent's runtime_state_store without opening a second repository."""

    from datetime import timedelta

    from storage.runtime_state_repository import STABLE_IDENTITY_ACTIVE

    env = _make_pending_sign_host_env(tmp_path)
    host = env.host
    calls: list[tuple[str, str]] = []

    class _CountingStore:
        def get_stable_agent_identity_by_agent_id(self, *, team_id: str, agent_id: str) -> Any:
            calls.append((team_id, agent_id))
            return SimpleNamespace(status=STABLE_IDENTITY_ACTIVE, host_runtime=host.profile.runtime)

    hosted = _hosted("live-agent")
    hosted.agent.task_manager = SimpleNamespace(runtime_state_store=_CountingStore())
    host.agents["live-agent"] = hosted

    e_absent = env.enqueue("absent-stable-agent", created_offset=-600.0)
    assert host._stable_identity_repo is None
    assert (
        host._pending_sign_unrecoverable(
            e_absent,
            env.valid_identity,
            "absent-stable-agent",
            env.base_time + timedelta(seconds=300),
        )
        is None
    )
    assert calls == [(env.team, "absent-stable-agent")]
    assert host._stable_identity_repo is None


def _make_stale_record_tracker(
    *,
    ready: bool = True,
    owned: Iterable[int] = (),
    released: Iterable[int] = (),
    rejected: Iterable[int] = (),
) -> SimpleNamespace:
    ready_ev = asyncio.Event()
    if ready:
        ready_ev.set()
    return SimpleNamespace(
        ready=ready_ev,
        owned_by_host=frozenset(owned),
        released_by_host={p: SimpleNamespace(partition=p) for p in released},
        rejected_partitions=frozenset(rejected),
    )


@pytest.mark.asyncio
async def test_stale_record_delete_defers_quietly_until_credential_partitions_covers_partition(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: Under operator-mode NATS, stale deletes defer at DEBUG while ownership is unsettled or ours, then delete once covered."""

    process, _ = _process()
    monkeypatch.setattr(process, "has_operator_credentials", lambda: True)
    process.host.credential_partitions = frozenset()  # type: ignore[attr-defined]

    agent_id = "agent_stale_defer"
    key = agent_record_key(TEAM, agent_id)
    part = agent_partition(TEAM, agent_id, DEFAULT_PARTITION_COUNT)
    mine = StoredRecord(5, SimpleNamespace(signer=SimpleNamespace(runtime="lead")))  # type: ignore[arg-type]

    records = process.host.records  # type: ignore[union-attr]
    delete_calls: list[str] = []

    async def keys(record: str, prefix: str) -> list[str]:
        return [key]

    async def read_report(record: str, k: str, *, now: datetime) -> Optional[StoredRecord]:
        return mine if k == key else None

    async def delete(record: str, k: str, *, last_revision: int) -> bool:
        delete_calls.append(k)
        return True

    records.keys, records.read_report, records.delete = keys, read_report, delete

    # 1. Startup before HostPartitionTracker exists -> defer quietly at DEBUG, re-arm cleanup.
    process.partitions = None
    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._remove_earlier_records()
    assert delete_calls == []
    assert process._record_cleanup_needed is True
    assert "event=agent_record_remove_deferred" in caplog.text
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)

    # 2. Tracker exists but not ready yet -> still defer quietly.
    caplog.clear()
    process.partitions = _make_stale_record_tracker(ready=False)  # type: ignore[assignment]
    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._remove_earlier_records()
    assert delete_calls == []
    assert process._record_cleanup_needed is True
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)

    # 3. Tracker ready and partition owned by us (awaiting JWT rotation) -> still defer quietly.
    caplog.clear()
    process.partitions = _make_stale_record_tracker(ready=True, owned={part})  # type: ignore[assignment]
    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._remove_earlier_records()
    assert delete_calls == []
    assert process._record_cleanup_needed is True
    assert "event=agent_record_remove_deferred" in caplog.text
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)

    # 4. Credential rotation adds part -> retry deletes cleanly and clears _record_cleanup_needed.
    caplog.clear()
    process.host.credential_partitions = frozenset({part})  # type: ignore[attr-defined]
    with caplog.at_level(logging.INFO, logger=agent_host.__name__):
        await process._remove_earlier_records()
    assert delete_calls == [key]
    assert process._record_cleanup_needed is False
    assert "event=agent_record_stale_removed" in caplog.text
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["other_host_or_unowned", "released", "rejected"])
async def test_stale_record_delete_stops_retrying_and_skips_reads_on_unowned_partition(
    case: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2 + C04: Unowned, released (off-credential), or rejected partitions skip before read_report and stop retrying."""

    process, _ = _process()
    monkeypatch.setattr(process, "has_operator_credentials", lambda: True)
    process.host.credential_partitions = frozenset()  # type: ignore[attr-defined]

    agent_id = f"agent_stale_{case}"
    key = agent_record_key(TEAM, agent_id)
    part = agent_partition(TEAM, agent_id, DEFAULT_PARTITION_COUNT)
    other_part = (part + 1) % DEFAULT_PARTITION_COUNT

    if case == "other_host_or_unowned":
        process.partitions = _make_stale_record_tracker(ready=True, owned={other_part})  # type: ignore[assignment]
    elif case == "released":
        process.partitions = _make_stale_record_tracker(ready=True, released={part})  # type: ignore[assignment]
    else:
        process.partitions = _make_stale_record_tracker(ready=True, owned={part}, rejected={part})  # type: ignore[assignment]

    records = process.host.records  # type: ignore[union-attr]
    read_calls: list[str] = []
    delete_calls: list[str] = []

    async def keys(record: str, prefix: str) -> list[str]:
        return [key]

    async def read_report(record: str, k: str, *, now: datetime) -> Optional[StoredRecord]:
        read_calls.append(k)
        return StoredRecord(5, SimpleNamespace(signer=SimpleNamespace(runtime="lead")))  # type: ignore[arg-type]

    async def delete(record: str, k: str, *, last_revision: int) -> bool:
        delete_calls.append(k)
        return True

    records.keys, records.read_report, records.delete = keys, read_report, delete

    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._remove_earlier_records()
    assert read_calls == []
    assert delete_calls == []
    assert process._record_cleanup_needed is False
    assert "event=agent_record_remove_skipped_unowned" in caplog.text
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)


@pytest.mark.asyncio
async def test_stale_record_delete_allows_handover_step2_when_released_but_still_on_credential(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """C04: Partition in both credential_partitions and released_by_host stays granted for handover step 2 deletes."""

    process, _ = _process()
    monkeypatch.setattr(process, "has_operator_credentials", lambda: True)

    agent_id = "agent_handover_step2"
    key = agent_record_key(TEAM, agent_id)
    part = agent_partition(TEAM, agent_id, DEFAULT_PARTITION_COUNT)
    process.host.credential_partitions = frozenset({part})  # type: ignore[attr-defined]
    process.partitions = _make_stale_record_tracker(ready=True, released={part})  # type: ignore[assignment]
    process.host.records.values[key] = {"record": "agent", "key": key}  # type: ignore[union-attr]

    outcome = await process._remove_record(key, agent_id)
    assert outcome == "removed"
    assert process.host.records.removed == [key]  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_stale_record_remove_record_and_finish_departure_gate_on_credential_partitions(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A2: Direct _remove_record and _finish_departure defer on owned/unsettled and clear on unowned without calling records.delete."""

    process, _ = _process()
    monkeypatch.setattr(process, "has_operator_credentials", lambda: True)
    process.host.credential_partitions = frozenset()  # type: ignore[attr-defined]

    # Case 1: Departing agent on our partition awaiting rotation -> _finish_departure keeps pending quietly, then completes once rotated.
    agent_owned = "agent_depart_owned"
    key_owned = agent_record_key(TEAM, agent_owned)
    part_owned = agent_partition(TEAM, agent_owned, DEFAULT_PARTITION_COUNT)
    process.partitions = _make_stale_record_tracker(ready=True, owned={part_owned})  # type: ignore[assignment]
    process.host.records.values[key_owned] = {"record": "agent", "key": key_owned}  # type: ignore[union-attr]
    hosted_owned = _hosted(agent_owned)
    process._pending_departures[agent_owned] = (hosted_owned, "exited")

    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._finish_departure(agent_owned)
    assert process.host.records.removed == []  # type: ignore[union-attr]
    assert agent_owned in process._pending_departures
    assert "event=agent_record_exit_pending" not in caplog.text
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)

    process.host.credential_partitions = frozenset({part_owned})  # type: ignore[attr-defined]
    await process._finish_departure(agent_owned)
    assert process.host.records.removed == [key_owned]  # type: ignore[union-attr]
    assert agent_owned not in process._pending_departures

    # Case 2: Departing agent on another host's partition -> _remove_record skips without delete and _finish_departure clears pending.
    agent_unowned = "agent_depart_unowned"
    key_unowned = agent_record_key(TEAM, agent_unowned)
    part_unowned = agent_partition(TEAM, agent_unowned, DEFAULT_PARTITION_COUNT)
    other_part = (part_unowned + 1) % DEFAULT_PARTITION_COUNT
    process.host.credential_partitions = frozenset({other_part})  # type: ignore[attr-defined]
    process.partitions = _make_stale_record_tracker(ready=True, owned={other_part})  # type: ignore[assignment]
    process.host.records.values[key_unowned] = {"record": "agent", "key": key_unowned}  # type: ignore[union-attr]
    hosted_unowned = _hosted(agent_unowned)
    process._pending_departures[agent_unowned] = (hosted_unowned, "exited")

    caplog.clear()
    with caplog.at_level(logging.DEBUG, logger=agent_host.__name__):
        await process._finish_departure(agent_unowned)
    assert key_unowned not in process.host.records.removed  # type: ignore[union-attr]
    assert agent_unowned not in process._pending_departures
    assert "event=agent_record_remove_skipped_unowned" in caplog.text
    assert all(rec.levelno < logging.WARNING for rec in caplog.records)

    # Case 3 (C06): Deferred departure stops retrying once the 180s TTL expires the record, even while off-credential.
    agent_expired = "agent_depart_ttl_expired"
    key_expired = agent_record_key(TEAM, agent_expired)
    part_expired = agent_partition(TEAM, agent_expired, DEFAULT_PARTITION_COUNT)
    process.host.credential_partitions = frozenset()  # type: ignore[attr-defined]
    process.partitions = _make_stale_record_tracker(ready=True, owned={part_expired})  # type: ignore[assignment]
    process.host.records.values[key_expired] = {"record": "agent", "key": key_expired}  # type: ignore[union-attr]
    process._pending_departures[agent_expired] = (_hosted(agent_expired), "exited")

    await process._finish_departure(agent_expired)
    assert agent_expired in process._pending_departures
    process.host.records.values.pop(key_expired, None)  # type: ignore[union-attr]
    await process._finish_departure(agent_expired)
    assert agent_expired not in process._pending_departures
    assert key_expired not in process.host.records.removed  # type: ignore[union-attr]


@pytest.mark.asyncio
async def test_stale_record_delete_runs_normally_when_operator_credentials_not_enforced() -> None:
    """A2: Without operator credentials enforced, stale deletes proceed even if credential_partitions is empty."""

    process, _ = _process()
    assert process.has_operator_credentials() is False
    process.host.credentials_issued = False  # type: ignore[attr-defined]
    process.host.credential_partitions = frozenset()  # type: ignore[attr-defined]
    process.partitions = _make_stale_record_tracker(ready=True, owned=())  # type: ignore[assignment]

    agent_id = "agent_non_operator"
    key = agent_record_key(TEAM, agent_id)
    process.host.records.values[key] = {"record": "agent", "key": key}  # type: ignore[union-attr]

    async def keys(record: str, prefix: str) -> list[str]:
        return [key]

    process.host.records.keys = keys  # type: ignore[union-attr]
    await process._remove_earlier_records()
    assert process.host.records.removed == [key]  # type: ignore[union-attr]
    assert process._record_cleanup_needed is False


@pytest.mark.asyncio
async def test_ask_scheduler_preserves_raw_signed_authority_and_handles_no_authority_replies() -> None:
    """ask_scheduler returns the raw signed authority mapping unchanged so newer-minor fields verify."""

    from custom_messages.wire.frame import ReplayKey, VerifiedFrame
    from custom_messages.wire.models import (
        AuthorityToken,
        RunContextSignReplyClaimNotHeld,
        RunContextSignReplyOk,
    )

    process, _ = _process()
    process.host.installation_contract = None  # type: ignore[attr-defined]
    hosted = _hosted("worker_1")
    hosted.session = "s-worker-1"
    process.agents["worker_1"] = hosted
    process.host.live.identity = process.host.live.identity.with_session("worker_1", "s-worker-1")  # type: ignore[union-attr]

    raw_authority = {
        "token_id": "019a57f1-0000-7000-8000-000000000001",
        "issuer": {
            "installation": "install_one",
            "runtime": "svc-1",
            "membership_epoch": 1,
            "key_id": "key-1",
        },
        "audience": {"installation": "install_one", "team": TEAM},
        "bound_to": {"type": "root_task", "id": "task_1", "request_id": "req_1"},
        "schedule_id": "sched_1",
        "issued_at": "2026-11-06T09:00:00.000Z",
        "expires_at": "2026-11-06T10:00:00.000Z",
        "algorithm": "ed25519",
        "signature": "A" * 86,
        "future_minor_field": "kept-for-signature-verification",
    }
    pruned_authority = AuthorityToken.model_validate(
        {k: v for k, v in raw_authority.items() if k != "future_minor_field"}
    )

    def _reply_frame(body_model: Any, raw_body: dict[str, Any]) -> VerifiedFrame:
        return VerifiedFrame(
            frame=SimpleNamespace(kind="run_context.sign.reply"),  # type: ignore[arg-type]
            body=body_model,
            certificate=None,
            session=None,
            authority=None,
            replay_key=ReplayKey("install_one", "svc-1", 1, "msg-1"),
            frame_digest="digest-1",
            raw={"kind": "run_context.sign.reply", "body": raw_body},
        )

    replies = iter(
        [
            _reply_frame(
                RunContextSignReplyOk(outcome="ok", system_work=False, authority=pruned_authority),
                {"outcome": "ok", "system_work": False, "authority": raw_authority},
            ),
            _reply_frame(
                RunContextSignReplyClaimNotHeld(outcome="claim_not_held", message="expired"),
                {"outcome": "claim_not_held", "message": "expired"},
            ),
        ]
    )

    async def fake_request(kind: str, body: Any, audience: Any, **kwargs: Any) -> VerifiedFrame:
        del kind, body, audience, kwargs
        return next(replies)

    process.host.live.request = fake_request  # type: ignore[attr-defined]

    signed = await process.ask_scheduler("run_context.sign", {"request_id": "r1"}, sender_agent="worker_1")
    assert signed["outcome"] == "ok"
    assert signed["system_work"] is False
    assert signed["authority"] == raw_authority

    refused = await process.ask_scheduler("run_context.sign", {"request_id": "r2"}, sender_agent="worker_1")
    assert refused == {"outcome": "claim_not_held", "message": "expired"}
    assert "authority" not in refused


@pytest.mark.asyncio
async def test_startup_cleanup_keeps_liveness_running_during_slow_session_cleanup() -> None:
    process, _ = _process()
    process.stop_event = asyncio.Event()
    heartbeat_seen = asyncio.Event()
    liveness_stopped = asyncio.Event()
    heartbeats = 0

    async def keep_liveness(stop: asyncio.Event) -> None:
        nonlocal heartbeats
        while not stop.is_set():
            heartbeats += 1
            heartbeat_seen.set()
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.01)
            except asyncio.TimeoutError:
                pass
        liveness_stopped.set()

    async def slow_close_earlier_sessions() -> None:
        await asyncio.wait_for(heartbeat_seen.wait(), timeout=2.0)

    async def remove_earlier_records() -> None:
        return None

    process.host.keep_liveness = keep_liveness  # type: ignore[attr-defined]
    process._close_earlier_sessions = slow_close_earlier_sessions  # type: ignore[method-assign]
    process._remove_earlier_records = remove_earlier_records  # type: ignore[method-assign]

    await process._run_startup_cleanup_with_liveness()
    assert heartbeats >= 1
    assert liveness_stopped.is_set()


@pytest.mark.asyncio
async def test_cleanup_skips_already_ended_sessions_without_matching_placement() -> None:
    from datetime import timedelta

    from custom_messages.wire.encoding import format_timestamp

    process, _ = _process()
    now = datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc)
    process.host.clock = lambda: now  # type: ignore[attr-defined]

    started_ended_no_placement = now - timedelta(hours=2)
    started_ended_stale_placement = now - timedelta(hours=1)
    started_ended_superseded = now - timedelta(hours=3)
    started_newer_placement = now - timedelta(minutes=20)
    started_still_open = now - timedelta(minutes=10)

    sessions = {
        "s-ended-clean": SimpleNamespace(
            runtime="lead",
            agent="old_clean",
            session="s-ended-clean",
            started_at=started_ended_no_placement,
            ends_at=now - timedelta(hours=1),
        ),
        "s-ended-stale-placement": SimpleNamespace(
            runtime="lead",
            agent="stale_placed",
            session="s-ended-stale-placement",
            started_at=started_ended_stale_placement,
            ends_at=now - timedelta(minutes=30),
        ),
        "s-ended-superseded": SimpleNamespace(
            runtime="lead",
            agent="stable_lead",
            session="s-ended-superseded",
            started_at=started_ended_superseded,
            ends_at=now - timedelta(hours=2),
        ),
        "s-still-open": SimpleNamespace(
            runtime="lead",
            agent="open_agent",
            session="s-still-open",
            started_at=started_still_open,
            ends_at=now + timedelta(minutes=50),
        ),
    }
    placements = {
        f"{TEAM}.stale_placed": SimpleNamespace(
            record=SimpleNamespace(
                body=SimpleNamespace(
                    agent="stale_placed",
                    host="lead",
                    placed_at=format_timestamp(started_ended_stale_placement),
                )
            )
        ),
        f"{TEAM}.stable_lead": SimpleNamespace(
            record=SimpleNamespace(
                body=SimpleNamespace(
                    agent="stable_lead",
                    host="lead",
                    placed_at=format_timestamp(started_newer_placement),
                )
            )
        ),
    }
    taken_session_keys: list[str] = []

    async def keys(record, prefix, *, team=None):
        if record == "agent_session":
            return [prefix + sid for sid in sessions]
        if record == "placement":
            return [*placements, f"{TEAM}.partition.3"]
        return []

    async def take(record, key, *, now):
        taken_session_keys.append(key.rsplit(".", 1)[-1])
        return True

    async def read_report(record, key, *, now):
        assert record == "placement"
        return placements.get(key)

    process.host.records = SimpleNamespace(keys=keys, take_trust_record=take, read_report=read_report)  # type: ignore[assignment]
    process.host.live.trust.store.agent_session = lambda installation, team, sid: sessions.get(sid)  # type: ignore[union-attr]
    answers = _Answers(process, [{"outcome": "ok"}, {"outcome": "ok"}])
    process._request = answers  # type: ignore[method-assign]

    await process._close_earlier_sessions()

    # Only the ended session with a matching leftover placement and the still-open session are closed.
    assert [body["session"] for _, body in answers.asked] == ["s-ended-stale-placement", "s-still-open"]
    # Already-cached ended sessions are not re-fetched from UA1_CERTS; still-open sessions are refreshed.
    assert taken_session_keys == ["s-still-open"]
