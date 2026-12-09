"""Reader recovery and identity checks using real signatures and the contract trust store."""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace

import pytest

from custom_messages.wire.encoding import format_timestamp
from custom_messages.wire.partitions import agent_partition, agent_record_key
from custom_messages.wire.trust import sign_state
from custom_transport.protocol1.team_agents import TeamAgents
from tests.message_contract_support import EXAMPLES, NOW, private_key, trust_store

TEAM, INSTALL = "team_example", "install_example"
KEY = f"{TEAM}.lead"  # the lead's placement
AGENT_KEY = agent_record_key(TEAM, "lead")  # its agent record, which names its partition


def _example(name):
    document = json.loads((EXAMPLES / "state" / "valid" / name).read_bytes())
    return document


def _signed(document):
    return json.dumps(sign_state(document, private_key(document["writer"]["key_id"]))).encode()


def _agent(*, sequence=100, state="idle", **body):
    document = _example("agent/lead-busy.json")
    document["sequence"] = sequence
    document["body"].update(state=state, accepting_work=state != "paused", display_name="Team lead", **body)
    return document


class _Records:
    def __init__(self, store):
        self.store = store
        self.values = {record: {} for record in ("agent", "placement", "host", "agent_session")}
        self.queues = {record: asyncio.Queue() for record in self.values}
        self.trust_failure = None
        self.opened = {record: 0 for record in self.values}

    async def watch(self, record, keys, *, caught_up):
        self.opened[record] += 1
        for key, raw in list(self.values[record].items()):
            yield key, raw
        caught_up.set()
        while True:
            item = await self.queues[record].get()
            try:
                if isinstance(item, Exception):
                    raise item
                yield item
            finally:
                self.queues[record].task_done()

    async def take_trust_record(self, record, key, *, now):
        if self.trust_failure is not None:
            error, self.trust_failure = self.trust_failure, None
            raise error
        raw = self.values[record].get(key)
        return False if raw is None else self.store.add(raw, now=now)

    async def feed(self, record, key, raw):
        if raw is None:
            self.values[record].pop(key, None)
        else:
            self.values[record][key] = raw
        await self.queues[record].put((key, raw))
        await asyncio.wait_for(self.queues[record].join(), 2)


async def _until(check):
    async with asyncio.timeout(2):
        while not check():
            await asyncio.sleep(0.005)


def _reader_host(records, store):
    async def fetch(raw):
        return False

    return SimpleNamespace(identity=SimpleNamespace(installation=INSTALL), clock=lambda: NOW,
                           live=SimpleNamespace(trust=SimpleNamespace(store=store)), records=records, fetch_trust=fetch)


@asynccontextmanager
async def _reading(*, store=None, closed_before_start=False, preload=None, on_reader=None):
    """A running reader. By default the lead is live; ``preload`` (record -> key -> raw) is what the
    buckets held before it started, and then nothing more is written. ``on_reader`` gets the reader
    before it starts, to listen from its first reading on."""

    store = store or trust_store()
    records = _Records(store)
    if closed_before_start:
        preload = {"agent_session": dict([_closed_lead_session()])}
    for record, values in (preload or {}).items():
        records.values[record].update(values)

    host = _reader_host(records, store)
    reader = TeamAgents(host, TEAM, recheck_seconds=0.02)
    if on_reader is not None:
        on_reader(reader)
    stop = asyncio.Event()
    task = asyncio.create_task(reader.run(stop))
    try:
        await asyncio.wait_for(reader.ready.wait(), 2)
        if preload is None:
            await records.feed("placement", KEY, _signed(_example("placement/lead.json")))
            await records.feed("host", "lead-host-1", _signed(_example("host/lead-host.json")))
            await records.feed("agent", AGENT_KEY, _signed(_agent()))
            await _until(lambda: reader.lead() is not None)
        yield reader, records, host
    finally:
        stop.set()
        await asyncio.wait_for(task, 2)
    assert not reader.running and not reader.ready.is_set() and not reader.live()


@pytest.mark.asyncio
async def test_copied_records_cannot_relabel_an_agent_or_extend_another_hosts_liveness(caplog):
    async with _reading() as (reader, records, host):
        await records.feed("agent", agent_record_key(TEAM, "other"), _signed(_agent()))
        assert reader.agent("other") is None
        await records.feed("host", "other-host", _signed(_example("host/lead-host.json")))
        assert "other-host" not in reader._hosts
        assert "code=invalid_body at=/key" in caplog.text
        host.clock = lambda: NOW + timedelta(minutes=1)
        await _until(lambda: reader.agent("lead") is None)
        assert reader.departure_reason("lead") == "host_unavailable"


@pytest.mark.asyncio
async def test_only_the_agents_own_partition_key_can_remove_or_replace_its_record(caplog):
    # A host owning another partition may write any key of it, including <team>.<its partition>.lead.
    foreign = f"{TEAM}.{(agent_partition(TEAM, 'lead') + 1) % 96}.lead"
    async with _reading() as (reader, records, host):
        await records.feed("agent", foreign, None)
        await records.feed("agent", foreign, None)
        await records.feed("agent", foreign, _signed(_agent(sequence=101, state="paused")))
        assert reader.lead() is not None and reader.agent("lead").state == "idle"
        assert reader.departure_reason("lead") is None
        assert caplog.text.count(f"key={foreign} code=invalid_body at=/key") == 1
        await records.feed("agent", AGENT_KEY, None)
        assert reader.lead() is None and reader.departure_reason("lead") == "record_removed"


@pytest.mark.asyncio
async def test_the_reader_names_agent_keys_with_its_trust_stores_partition_count():
    store = trust_store(partition_count=7)
    own = agent_record_key(TEAM, "lead", 7)
    assert own != AGENT_KEY
    async with _reading(store=store, preload={}) as (reader, records, host):
        await records.feed("placement", KEY, _signed(_example("placement/lead.json")))
        await records.feed("host", "lead-host-1", _signed(_example("host/lead-host.json")))
        lead = _agent()
        lead["key"] = own
        await records.feed("agent", own, _signed(lead))
        await _until(lambda: reader.lead() is not None)
        await records.feed("agent", AGENT_KEY, None)  # the default count's key is not this installation's
        assert reader.lead() is not None
        await records.feed("agent", own, None)
        assert reader.lead() is None


@pytest.mark.asyncio
async def test_another_signing_host_cannot_poison_the_sequence_or_publish_an_exit(caplog):
    async with _reading() as (reader, records, host):
        poison = _agent(sequence=9007199254740991, state="exiting")
        poison["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
        await records.feed("agent", AGENT_KEY, _signed(poison))
        assert reader.lead() is not None
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, state="paused")))
        assert reader.agent("lead").state == "paused"
        assert not reader.agent("lead").takes_work
        assert "code=wrong_issuer" in caplog.text


@pytest.mark.asyncio
async def test_deleting_a_key_does_not_reset_replay_protection_and_same_sequence_conflicts_are_logged(caplog):
    async with _reading() as (reader, records, host):
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, state="paused")))
        for raw in (_signed(_agent()), _signed(_agent(sequence=101, state="idle")),
                    _signed(_agent(sequence=101, state="paused"))):
            await records.feed("agent", AGENT_KEY, None)
            await records.feed("agent", AGENT_KEY, raw)
            assert reader.agent("lead") is None
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=102)))
        assert reader.lead() is not None
        assert "code=replayed at=/sequence" in caplog.text


@pytest.mark.asyncio
async def test_session_role_is_bound_to_its_agent_host_type_and_current_lifetime():
    async with _reading() as (reader, records, host):
        original = reader.lead()
        # The same host may run workers. It still cannot reuse its lead's session
        # under another id, even after the reader has recognized the genuine lead.
        placement = _example("placement/lead.json")
        placement["key"] = f"{TEAM}.impostor"
        placement["body"]["agent"] = "impostor"
        await records.feed("placement", placement["key"], _signed(placement))
        impostor = _agent(agent="impostor")
        impostor["key"] = agent_record_key(TEAM, "impostor")
        await records.feed("agent", impostor["key"], _signed(impostor))
        assert reader.lead() == original and reader.agent("impostor") is None
        changed = _agent(sequence=101, agent_type="researcher")
        await records.feed("agent", AGENT_KEY, _signed(changed))
        assert reader.of_type("researcher") == []

        session_path = EXAMPLES / "trust" / "sessions" / "lead.json"
        session = json.loads(session_path.read_bytes())
        session["sequence"] += 1
        session["body"]["ends_at"] = format_timestamp(NOW - timedelta(seconds=1))
        await records.feed("agent_session", session["key"], _signed(session))
        await _until(lambda: reader.lead() is None)
        # Its session ended: the team services record the end when its host closes it, so it left for good.
        assert reader.departure_reason("lead") == "session_closed" and reader.left_for_good("lead")


@pytest.mark.asyncio
async def test_a_trust_timeout_retries_without_a_new_agent_write_and_failed_watches_reopen(caplog):
    async with _reading() as (reader, records, host):
        changes = []
        reader.listen(changes.append)
        original = host.live.trust.store.verify
        failure = True

        def verify(*args, **kwargs):
            nonlocal failure
            if failure:
                failure = False
                raise TimeoutError("certificate read timed out")
            return original(*args, **kwargs)

        host.live.trust.store.verify = verify
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, state="busy")))
        await _until(lambda: reader.agent("lead").state == "busy")
        assert reader.running and reader.ready.is_set()
        await records.queues["agent"].put(ConnectionError("watch connection lost"))
        await records.queues["agent"].join()
        await _until(lambda: reader.agent("lead") is not None)
        assert reader.agent("lead").state == "busy"
        assert changes and "event=team_agents_watch_failed" in caplog.text


@pytest.mark.asyncio
async def test_missing_session_is_retried_and_duplicate_names_do_not_pick_an_arbitrary_agent():
    async with _reading(store=trust_store(remove=["sessions/researcher-2.json"])) as (reader, records, host):
        placement = _example("placement/lead.json")
        placement["key"] = f"{TEAM}.researcher-2"
        placement["body"].update(agent="researcher-2", agent_type="researcher", host="worker-host-1")
        await records.feed("placement", placement["key"], _signed(placement))
        document = _agent(agent="researcher-2", agent_type="researcher", session="s-researcher-2-1")
        document["key"] = agent_record_key(TEAM, "researcher-2")
        document["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
        # Give the worker host a genuine liveness record by re-signing its own
        # certificate reference, rather than faking a verified record.
        host_record = _example("host/lead-host.json")
        host_record["key"] = "worker-host-1"
        host_record["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
        certificate = host.live.trust.store.host_certificate(INSTALL, "worker-host-1", 3)
        held = host.live.trust.store.held_record("certificate", f"host.{INSTALL}.worker-host-1.3")
        host_record["body"].update(runtime="worker-host-1", certificate={"certificate_id": certificate.certificate_id,
            "membership_epoch": 3, "sha256": held[1]}, session_limit=certificate.session_limit)
        await records.feed("host", "worker-host-1", _signed(host_record))
        records.trust_failure = TimeoutError("session lookup timed out")
        await records.feed("agent", document["key"], _signed(document))
        assert reader.agent("researcher-2") is None
        session = json.loads((EXAMPLES / "trust" / "sessions" / "researcher-2.json").read_bytes())
        records.values["agent_session"][session["key"]] = _signed(session)
        await _until(lambda: reader.agent("researcher-2") is not None)
        assert reader.named("Team lead") is None
        assert reader.lead().agent == "lead"


@pytest.mark.asyncio
async def test_agent_record_expiry_is_checked_even_while_the_host_keeps_heartbeating():
    async with _reading() as (reader, records, host):
        # The host refreshes its own record, but its agent's writer has stalled.
        later = NOW + timedelta(minutes=3)
        heartbeat = _example("host/lead-host.json")
        heartbeat.update(sequence=1000, issued_at=format_timestamp(later),
                         expires_at=format_timestamp(later + timedelta(seconds=30)))
        heartbeat["body"]["heartbeat_at"] = heartbeat["issued_at"]
        host.clock = lambda: later
        await records.feed("host", "lead-host-1", _signed(heartbeat))
        await _until(lambda: reader.agent("lead") is None)
        assert reader.departure_reason("lead") == "record_expired"


@pytest.mark.asyncio
async def test_reading_a_trust_record_under_another_bucket_key_cannot_mutate_trust():
    from custom_messages.wire.refusals import FrameRefused
    from custom_transport.protocol1.state_records import StateRecords

    document = json.loads((EXAMPLES / "trust" / "sessions" / "lead.json").read_bytes())
    changes = []

    async def get(key):
        return SimpleNamespace(value=_signed(document), revision=1)

    async def bucket(name):
        return SimpleNamespace(get=get)

    records = StateRecords(SimpleNamespace(key_value=bucket), lambda: None,
                           SimpleNamespace(add=lambda *args, **kwargs: changes.append(True)))
    with pytest.raises(FrameRefused, match="invalid_body"):
        await records.take_trust_record("agent_session", "session.install_example.team_example.another", now=NOW)
    assert changes == []


@pytest.mark.asyncio
async def test_a_copied_host_record_cannot_announce_a_different_installation_contract():
    from custom_transport.protocol1.host_runtime import MessageHost

    store = trust_store()
    document = _example("host/lead-host.json")
    document["body"]["contract_sha256"] = "f" * 64
    announced = []

    async def watch(*args):
        yield "team-services-1", _signed(document)

    host = SimpleNamespace(records=SimpleNamespace(watch=watch), live=SimpleNamespace(trust=SimpleNamespace(store=store)),
                           clock=lambda: NOW, _contract_record_refused=None, profile=SimpleNamespace(runtime="reader"),
                           logger=logging.getLogger(__name__),
                           learned_other_contract=lambda *args: announced.append(args))
    await MessageHost._contract_record(host, "team-services-1", _signed(document), "team-services-1")
    assert announced == [] and host._contract_record_refused == "invalid_body"


@pytest.mark.parametrize("expires", [None, "2026-10-22T04:31:00.000Z"])
def test_a_host_on_another_contract_still_has_to_expire_within_thirty_seconds(expires, prerelease_protocol):
    from custom_messages.wire.refusals import FrameRefused

    document = _example("host/lead-host.json")
    document["body"]["contract_sha256"] = "f" * 64
    if expires is None:
        document.pop("expires_at")
    else:
        document["expires_at"] = expires
    with pytest.raises(FrameRefused, match="invalid_body") as refused:
        trust_store().verify(_signed(document), record="host", now=NOW)
    assert refused.value.at == "/expires_at"


def test_a_host_on_another_contract_cannot_sign_another_hosts_identity(prerelease_protocol):
    from custom_messages.wire.refusals import FrameRefused

    document = _example("host/lead-host.json")
    document["body"].update(runtime="team-services-1", contract_sha256="f" * 64)
    document["key"] = "team-services-1"
    with pytest.raises(FrameRefused, match="invalid_body") as refused:
        trust_store().verify(_signed(document), record="host", now=NOW)
    assert refused.value.at == "/key"



# -- leaving for good, also when the evidence comes late (A11) ------------------------------------


def _closed_lead_session():
    session = json.loads((EXAMPLES / "trust" / "sessions" / "lead.json").read_bytes())
    session["sequence"] += 1
    session["body"]["ends_at"] = format_timestamp(NOW - timedelta(seconds=1))
    return session["key"], _signed(session)


def _heard(reader, changes):
    """What a listener hears: the ids that changed, and which of them left for good, read in the callback."""

    def heard(changed):
        changes.append((changed, frozenset(agent for agent in changed
                                           if reader.agent(agent) is None and reader.left_for_good(agent))))

    reader.listen(heard)


@pytest.mark.asyncio
async def test_a_fresh_reader_recognises_an_exit_before_it_started():
    async with _reading(closed_before_start=True) as (reader, records, host):
        assert not reader.live()
        assert reader.left_for_good("lead")
        departed = reader.departed_agent("lead")
        assert (departed.agent, departed.host, departed.session) == ("lead", "lead-host-1", "s-lead-1")
        changes = []
        _heard(reader, changes)
        # Re-reading the same signed evidence never announces the exit twice.
        await records.feed("agent_session", *_closed_lead_session())
        await asyncio.sleep(0.1)
        assert changes == []


@pytest.mark.asyncio
async def test_an_exit_seen_only_as_the_records_deletion_is_known_from_the_closed_session():
    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        last = reader.agent("lead")
        # A reader that was disconnected while the agent exited sees only the deletion.
        await records.feed("agent", AGENT_KEY, None)
        assert reader.agent("lead") is None and reader.departure_reason("lead") == "record_removed"
        assert not reader.left_for_good("lead")
        await records.feed("agent_session", *_closed_lead_session())

        await _until(lambda: reader.left_for_good("lead"))
        assert reader.departure_reason("lead") == "session_closed" and reader.departed_agent("lead") == last
        await asyncio.sleep(0.1)  # several more checks
        assert [exited for _, exited in changes if "lead" in exited] == [frozenset({"lead"})], "heard once"


@pytest.mark.asyncio
async def test_an_exit_whose_placement_deletion_is_read_first_is_still_recognised():
    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        await records.feed("placement", KEY, None)
        assert reader.departure_reason("lead") == "placement_removed" and not reader.left_for_good("lead")
        # The exiting record arrives after the placement went, so it is not accepted; the session's end is.
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, state="exiting")))
        await records.feed("agent_session", *_closed_lead_session())

        await _until(lambda: reader.left_for_good("lead"))
        await asyncio.sleep(0.1)
        assert [exited for _, exited in changes if "lead" in exited] == [frozenset({"lead"})]


@pytest.mark.asyncio
async def test_an_exit_while_the_record_watch_reopens_is_recognised():
    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        records.values["agent"].pop(AGENT_KEY)  # it exited and its record went while the watch was down
        await records.queues["agent"].put(ConnectionError("watch connection lost"))
        await records.queues["agent"].join()
        await _until(lambda: reader.agent("lead") is None)
        await records.feed("agent_session", *_closed_lead_session())

        await _until(lambda: reader.left_for_good("lead"))
        assert reader.agent("lead") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("record", ["agent", "placement", "host"])
async def test_a_reopened_watch_is_no_departure(record, caplog):
    """A watch that fails and reopens keeps the records it held until the new watch has caught up, so the
    lead never leaves the view: the gateway would otherwise mark a healthy lead unavailable (review F15)."""

    async with _reading() as (reader, records, host):
        changes = []
        reader.listen(changes.append)
        await records.queues[record].put(ConnectionError("watch connection lost"))
        await records.queues[record].join()
        await _until(lambda: records.opened[record] == 2)
        await asyncio.sleep(0.1)  # several 0.02 s checks after the new watch caught up

        assert reader.agent("lead") is not None and reader.departure_reason("lead") is None
        assert not any("lead" in changed for changed in changes)
        assert "event=team_agents_watch_failed" in caplog.text


@pytest.mark.asyncio
async def test_a_failed_take_over_is_logged_and_the_bucket_still_counts_as_read(caplog):
    """Nothing awaits the take-over task, so its own failure is logged there, and readiness never waits on it."""

    host = SimpleNamespace(identity=SimpleNamespace(installation=INSTALL), clock=lambda: NOW)
    reader = TeamAgents(host, TEAM)

    def fails(*args):
        raise RuntimeError("removal failed")

    reader._remove = fails
    attempt_caught_up, caught_up = asyncio.Event(), asyncio.Event()
    attempt_caught_up.set()
    await reader._take_over("agent", {"lead": object()}, {"lead"}, set(), attempt_caught_up, caught_up)

    assert caught_up.is_set()
    assert "event=team_agents_take_over_failed team=team_example record=agent" in caplog.text


@pytest.mark.asyncio
async def test_an_exiting_record_after_the_agent_went_quiet_is_heard_once():
    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        # Its host stops reporting; the agent drops out but has not left for good.
        later = NOW + timedelta(seconds=31)
        host.clock = lambda: later
        await _until(lambda: reader.agent("lead") is None)
        assert reader.departure_reason("lead") == "host_unavailable" and not reader.left_for_good("lead")
        # Its host is back and writes that the agent is exiting, still placed there.
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, state="exiting")))

        await _until(lambda: reader.left_for_good("lead"))
        assert reader.departure_reason("lead") == "exiting"
        await asyncio.sleep(0.1)
        assert [exited for _, exited in changes if "lead" in exited] == [frozenset({"lead"})]


@pytest.mark.asyncio
async def test_an_agent_whose_host_only_stopped_reporting_has_not_left_for_good():
    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        later = NOW + timedelta(seconds=31)
        host.clock = lambda: later
        await _until(lambda: reader.agent("lead") is None)
        await asyncio.sleep(0.1)

        assert reader.departure_reason("lead") == "host_unavailable" and not reader.left_for_good("lead")
        assert not any(exited for _, exited in changes)


@pytest.mark.asyncio
async def test_a_forged_exit_from_another_host_is_not_an_exit():
    """SEC-1: an exiting record signed by a host other than the agent's placement host changes nothing."""

    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        forged = _agent(sequence=101, state="exiting")
        forged["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
        await records.feed("agent", AGENT_KEY, _signed(forged))
        await asyncio.sleep(0.1)

        assert reader.lead() is not None and not reader.left_for_good("lead") and changes == []


# -- which session's end counts as the end of a run (F1, A1) --------------------------------------
# One run of an agent can hold more than one session: a refused renewal, a missing placement or a
# lost sessions.open reply opens another, each with a later placed_at. Only the newest one's end
# says the run ended, and only while nothing else the reader holds says it goes on.


def _lead_session(session_id, *, revision, started, ends, sequence=1, issued=None):
    """The lead's session example signed again as ``session_id``, a session of the same agent run."""

    session = json.loads((EXAMPLES / "trust" / "sessions" / "lead.json").read_bytes())
    session.update(key=f"session.{INSTALL}.{TEAM}.{session_id}", sequence=sequence,
                   issued_at=format_timestamp(issued or started))
    session["body"].update(session=session_id, placement_revision=revision, started_at=format_timestamp(started),
                           ends_at=format_timestamp(ends))
    return session["key"], _signed(session)


def _current_lead_session():
    """``s-lead-1`` as the example has it: open until the next day."""

    session = json.loads((EXAMPLES / "trust" / "sessions" / "lead.json").read_bytes())
    return session["key"], _signed(session)


def _superseded_lead_session(*, ended=True):
    """``s-lead-0``: the run's earlier session, opened an hour before ``s-lead-1`` and never renewed."""

    started = NOW - timedelta(minutes=90)
    return _lead_session("s-lead-0", revision=6, started=started,
                         ends=NOW - timedelta(seconds=1) if ended else NOW + timedelta(hours=1))


def _placed():
    return {KEY: _signed(_example("placement/lead.json"))}


@pytest.mark.asyncio
async def test_an_earlier_session_running_out_is_not_the_exit_of_an_agent_out_of_view_for_long():
    """The host stops reporting for twelve minutes, so the agent's last view entry is no longer kept."""

    async with _reading() as (reader, records, host):
        changes = []
        _heard(reader, changes)
        await records.feed("agent_session", *_current_lead_session())
        await records.feed("agent_session", *_superseded_lead_session())
        assert len(reader._sessions) == 2
        host.clock = lambda: NOW + timedelta(seconds=31)
        await _until(lambda: reader.agent("lead") is None)
        host.clock = lambda: NOW + timedelta(minutes=12)
        await _until(lambda: reader.departed_agent("lead") is None)
        await asyncio.sleep(0.1)  # several more checks

        assert reader.departure_reason("lead") == "host_unavailable" and not reader.left_for_good("lead")
        assert not any(exited for _, exited in changes)


@pytest.mark.asyncio
async def test_a_fresh_reader_without_the_host_record_does_not_count_an_earlier_session_as_the_exit():
    preload = {"agent_session": dict([_current_lead_session(), _superseded_lead_session()]),
               "placement": _placed(), "agent": {AGENT_KEY: _signed(_agent())}}
    async with _reading(preload=preload) as (reader, records, host):
        assert reader.agent("lead") is None  # its host's record has not arrived
        await asyncio.sleep(0.1)
        assert not reader.left_for_good("lead") and reader.departed_agent("lead") is None

        await records.feed("host", "lead-host-1", _signed(_example("host/lead-host.json")))
        await _until(lambda: reader.lead() is not None)


@pytest.mark.asyncio
async def test_the_newest_session_alone_says_the_run_goes_on():
    """Nothing else is held for the agent: the open later session decides."""

    preload = {"agent_session": dict([_current_lead_session(), _superseded_lead_session()])}
    async with _reading(preload=preload) as (reader, records, host):
        await asyncio.sleep(0.1)
        assert not reader.left_for_good("lead")


@pytest.mark.asyncio
async def test_a_closed_newest_session_counts_once_the_agent_is_no_longer_placed():
    """A held placement (a newer placement, or one a handover keeps) says the agent may still run."""

    preload = {"agent_session": dict([_closed_lead_session()]), "placement": _placed()}
    async with _reading(preload=preload) as (reader, records, host):
        changes = []
        _heard(reader, changes)
        await asyncio.sleep(0.1)
        assert not reader.left_for_good("lead")

        await records.feed("placement", KEY, None)
        await _until(lambda: reader.left_for_good("lead"))
        assert reader.departure_reason("lead") == "session_closed"
        await asyncio.sleep(0.1)
        assert [exited for _, exited in changes if "lead" in exited] == [frozenset({"lead"})]


@pytest.mark.asyncio
@pytest.mark.parametrize(("sessions", "record_session", "exits"), [
    # Its record names the closed newest session: after a crash the record can outlive its expiry in a
    # running reader (expiry gives no deletion), and the restarted host's close is the evidence.
    ("closed newest", "s-lead-1", True),
    # Its host crashed after opening s-lead-1 but before rewriting the record, which still names s-lead-0;
    # the restart closed both. A record naming an older known session is stale.
    ("both closed", "s-lead-0", True),
    # Its record names a session this reader does not hold: it may be newer than any it knows.
    ("only the earlier one", "s-lead-1", False),
])
async def test_a_held_record_keeps_the_agent_only_while_it_names_a_session_the_reader_does_not_know(
        sessions, record_session, exits):
    held = {"closed newest": [_closed_lead_session()],
            "both closed": [_superseded_lead_session(), _closed_lead_session()],
            "only the earlier one": [_superseded_lead_session()]}[sessions]
    preload = {"agent_session": dict(held), "placement": _placed(),
               "agent": {AGENT_KEY: _signed(_agent(session=record_session))}}
    async with _reading(preload=preload) as (reader, records, host):
        await _until(lambda: "lead" in reader._agents)
        assert not reader.left_for_good("lead")  # still placed

        await records.feed("placement", KEY, None)
        if exits:
            await _until(lambda: reader.left_for_good("lead"))
        else:
            await asyncio.sleep(0.1)
            assert not reader.left_for_good("lead") and "lead" in reader._agents


@pytest.mark.asyncio
async def test_an_agent_that_left_the_view_under_an_earlier_session_has_not_left_for_good_when_a_later_one_exists():
    """The departure path: the session its last record named ends, but the run already has a later session."""

    preload = {"agent_session": dict([_superseded_lead_session(ended=False)])}
    async with _reading(preload=preload) as (reader, records, host):
        await records.feed("placement", KEY, _placed()[KEY])
        await records.feed("host", "lead-host-1", _signed(_example("host/lead-host.json")))
        await records.feed("agent", AGENT_KEY, _signed(_agent(session="s-lead-0")))
        await _until(lambda: reader.lead() is not None)
        changes = []
        _heard(reader, changes)

        await records.feed("agent_session", *_current_lead_session())
        await records.feed("agent_session", *_lead_session(
            "s-lead-0", revision=6, started=NOW - timedelta(minutes=90), ends=NOW - timedelta(seconds=1), sequence=2,
            issued=NOW - timedelta(seconds=1)))
        await _until(lambda: reader.agent("lead") is None)
        await asyncio.sleep(0.1)
        assert not reader.left_for_good("lead") and not any(exited for _, exited in changes)

        # The host rewrites the record with the session it holds now.
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, session="s-lead-1")))
        await _until(lambda: reader.lead() is not None)


@pytest.mark.asyncio
async def test_deleting_an_agents_last_session_record_forgets_its_departure():
    """F3: what the reader keeps about departures is bounded by how long session records are kept.

    The team services delete records in the order they were last signed, so the run's earlier
    session goes first; while the closed newest one is held, the exit is kept and not heard again.
    """

    superseded, closed = _superseded_lead_session(), _closed_lead_session()
    async with _reading(preload={"agent_session": dict([superseded, closed])}) as (reader, records, host):
        assert reader.left_for_good("lead")
        changes = []
        _heard(reader, changes)

        await records.feed("agent_session", superseded[0], None)
        await asyncio.sleep(0.1)  # several more checks
        assert reader.left_for_good("lead") and changes == []

        await records.feed("agent_session", closed[0], None)
        assert reader.departure_reason("lead") is None and reader.departed_agent("lead") is None
        assert not reader.left_for_good("lead")


# -- exits found at the first reading are recorded, not told (F3, A3; C02) ---------------------------


def _closed_session_of(agent):
    """A closed session of another agent run, as weeks of pool workers leave behind."""

    session = json.loads((EXAMPLES / "trust" / "sessions" / "lead.json").read_bytes())
    session_id = f"s-{agent}-1"
    session.update(key=f"session.{INSTALL}.{TEAM}.{session_id}", sequence=2,
                   issued_at=format_timestamp(NOW - timedelta(seconds=1)))
    session["body"].update(session=session_id, agent=agent, ends_at=format_timestamp(NOW - timedelta(seconds=1)))
    return session["key"], _signed(session)


@pytest.mark.asyncio
async def test_a_start_with_many_retained_exits_tells_nobody_and_reads_each_agents_work_once(caplog, monkeypatch):
    """A3: no 'left for good' line and no read per retained exit; one read when the agent restored its work."""

    from custom_agents import agent_requests
    from custom_agents.agent_host import report_restored_work
    from tests.test_agent_host_sessions import _hosted, _process
    from tests.test_team_directory import directory_owner, subtask

    process, _ = _process()
    owner = directory_owner(pending=[subtask("sub_1", "worker_quiet")])  # nothing waits for an agent that left
    reads = []
    pending = owner.task_manager.get_pending_subtasks
    owner.task_manager.get_pending_subtasks = lambda: reads.append(True) or pending()
    hosted = _hosted(owner.id)
    hosted.agent = owner
    process.agents[owner.id] = hosted
    monkeypatch.setattr(agent_requests, "_PROCESS_HOST", process)
    heard = []

    def attach(reader):
        process.team_agents = reader
        reader.listen(heard.append)
        reader.listen(process._team_changed)

    retained = dict(_closed_session_of(f"worker_{index}") for index in range(40))
    with caplog.at_level(logging.INFO):
        async with _reading(preload={"agent_session": retained}, on_reader=attach) as (reader, records, host):
            assert all(reader.left_for_good(f"worker_{index}") for index in range(40))
            await asyncio.wait_for(report_restored_work(owner), 2)
            await asyncio.sleep(0.1)  # several more checks
            assert heard == []

    assert len(reads) == 1
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING] == []
    [counted] = [record.getMessage() for record in caplog.records
                 if "event=team_agents_unseen_exits " in record.getMessage()]
    assert "count=40" in counted and "event=team_agents_unseen_exit " not in caplog.text


@pytest.mark.asyncio
async def test_an_exit_while_the_readers_run_was_restarting_is_told():
    """C02: an error ends the reader's run and the host's supervisor runs it again; an exit meanwhile is told."""

    store = trust_store()
    records = _Records(store)
    reader = TeamAgents(_reader_host(records, store), TEAM, recheck_seconds=0.02)
    changes = []
    _heard(reader, changes)
    stop = asyncio.Event()
    first = asyncio.create_task(reader.run(stop))
    await asyncio.wait_for(reader.ready.wait(), 2)
    await records.feed("placement", KEY, _signed(_example("placement/lead.json")))
    await records.feed("host", "lead-host-1", _signed(_example("host/lead-host.json")))
    await records.feed("agent", AGENT_KEY, _signed(_agent()))
    await _until(lambda: reader.lead() is not None)

    checks = reader._retry_pending

    async def broken():
        raise RuntimeError("a check failed")

    reader._retry_pending = broken
    with pytest.raises(RuntimeError):
        await asyncio.wait_for(first, 2)
    reader._retry_pending = checks
    # Meanwhile the lead exits. The buckets keep delete markers, which a new watch gives as deletions.
    records.values["agent"][AGENT_KEY] = None
    records.values["placement"][KEY] = None
    records.values["agent_session"].update([_closed_lead_session()])

    second = asyncio.create_task(reader.run(stop))
    try:
        await _until(lambda: reader.left_for_good("lead"))
        await asyncio.sleep(0.1)
        assert [exited for _, exited in changes if "lead" in exited] == [frozenset({"lead"})], "heard once"
    finally:
        stop.set()
        await asyncio.wait_for(second, 2)


def _worker_host_record(host):
    host_record = _example("host/lead-host.json")
    host_record["key"] = "worker-host-1"
    host_record["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
    certificate = host.live.trust.store.host_certificate(INSTALL, "worker-host-1", 3)
    held = host.live.trust.store.held_record("certificate", f"host.{INSTALL}.worker-host-1.3")
    host_record["body"].update(runtime="worker-host-1", certificate={"certificate_id": certificate.certificate_id,
                               "membership_epoch": 3, "sha256": held[1]}, session_limit=certificate.session_limit)
    return _signed(host_record)


@pytest.mark.asyncio
async def test_a_record_naming_the_leads_session_from_another_host_does_not_make_an_agent_lead(caplog):
    """SEC-1: a worker host's record that names the lead's session is refused; the lead stays the lead."""

    async with _reading() as (reader, records, host):
        await records.feed("host", "worker-host-1", _worker_host_record(host))
        placement = _example("placement/lead.json")
        placement["key"] = f"{TEAM}.impostor"
        placement["body"].update(agent="impostor", agent_type="researcher", host="worker-host-1")
        await records.feed("placement", placement["key"], _signed(placement))
        impostor = _agent(agent="impostor", agent_type="researcher", session="s-lead-1")
        impostor["key"] = agent_record_key(TEAM, "impostor")
        impostor["writer"].update(runtime="worker-host-1", key_id="test-worker-key-1")
        await records.feed("agent", impostor["key"], _signed(impostor))
        await asyncio.sleep(0.1)

        assert reader.agent("impostor") is None
        assert reader.lead().agent == "lead" and [item.agent for item in reader.live().values() if item.is_lead] == ["lead"]
        assert "code=wrong_issuer" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("meanwhile", ["newer", "deleted"])
async def test_a_retry_waiting_for_trust_never_overwrites_a_newer_record_or_revives_a_deleted_one(meanwhile):
    """EVID-5: a refused record retried while its certificate is fetched is dropped once the key has moved on."""

    from custom_messages.wire.refusals import FrameRefused

    async with _reading() as (reader, records, host):
        store = host.live.trust.store
        stale = _signed(_agent(sequence=101, state="paused"))
        original, fetched, release = store.verify, [], asyncio.Event()

        def verify(raw, **kwargs):
            if raw == stale and not release.is_set():
                raise FrameRefused("unknown_key", at="/writer/key_id")
            return original(raw, **kwargs)

        async def fetch(raw):
            fetched.append(raw)
            if len(fetched) > 1:  # the retry at a later check waits while its certificate is read
                await release.wait()
            return True

        store.verify, host.fetch_trust = verify, fetch
        await records.feed("agent", AGENT_KEY, stale)
        await _until(lambda: len(fetched) > 1)  # the retry is waiting now
        if meanwhile == "newer":
            await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=102, state="busy")))
            assert reader.agent("lead").state == "busy"
        else:
            await records.feed("agent", AGENT_KEY, None)
            assert reader.agent("lead") is None
        release.set()
        await asyncio.sleep(0.1)

        if meanwhile == "newer":
            assert reader.agent("lead").state == "busy" and reader._agents["lead"].sequence == 102
        else:
            assert reader.agent("lead") is None and "lead" not in reader._agents


@pytest.mark.asyncio
async def test_the_requests_an_agent_record_names_reach_the_view_in_order_and_once():
    """Web Chat's agent trail: a record's ``requests`` (root task ids from verified gateway-signed contexts) are
    read as they are signed, each once; a record without them names none."""

    async with _reading() as (reader, records, host):
        assert reader.lead().requests == ()
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=101, state="busy",
                                                               requests=["task_b", "task_a", "task_b"])))
        await _until(lambda: reader.lead() is not None and reader.lead().requests == ("task_b", "task_a"))
        await records.feed("agent", AGENT_KEY, _signed(_agent(sequence=102, state="idle")))
        await _until(lambda: reader.lead() is not None and reader.lead().requests == ())
